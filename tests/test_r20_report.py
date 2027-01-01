"""第 20 輪 Q-052：你補報一處程式沒列出來的傷。全部用畫的卡和編的資料。執行：python -m pytest -q tests/test_r20_report.py"""
import copy
import csv
import io
import json

import numpy as np
import pytest

import test_web
from tcg_grader import grade, scan, store
import synth
from test_app import PPM, SCENE, call, jpeg, run_scan, server  # noqa: F401  （server 是 fixture）
from test_web import JS, fn, needs_node, run_async


@pytest.fixture(scope="module")
def back(server):  # noqa: F811
    """算好的一張畫出來的背面，乾淨的：(網址, id)。每個測試自己收回自己補報的。"""
    rng = np.random.default_rng(3)
    tex, al, _ = synth.make_texture([3.0, 3.0, 3.0, 3.0], synth.BACK, rng)
    sid, st = run_scan(server, {"back": jpeg(synth.render(tex, al, rng, scene=SCENE, ppm=PPM, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008))})
    assert st["state"] == "done" and not st["result"]["faces"]["back"]["candidates"], st
    return server, sid


def add(back, x, y, kind, face="back"):
    return call(back[0], "/api/scan/%s/report" % back[1], {"face": face, "x_mm": x, "y_mm": y, "kind": kind})


def drop(back, cid):
    return call(back[0], "/api/scan/%s/unreport" % back[1], {"face": "back", "id": cid})


def mine(r):
    return [c for c in r["faces"]["back"]["candidates"] if c.get("reported")]


def stored(back):
    return json.loads((store.path(back[1]) / "result.json").read_text())


# ---------------------------------------------------------------- 補報、收回、擋掉的

def test_add_and_remove_gives_the_same_result_back(back):
    before, crops = stored(back), sorted(p.name for p in (store.path(back[1]) / "crop").glob("*"))
    code, j = add(back, 20, 1.5, "scratch")
    assert code == 200, j
    r = j["result"]
    c, = mine(r)
    assert (c["zone"], c["where"], c["kind"], c["class"], c["source"], c["reported"]["kind"]) == ("border", "top", "scratch", "damage", "owner", "scratch")
    assert r["labels"]["back"][c["id"]] == "damage" and c["id"] in [x["id"] for x in r["verdict"]["decisive"]]
    assert r["verdict"]["state"] == "no10" and r["verdict"]["psa_condition"]["cap"] == 7 and "你補報的刮痕" in json.dumps(r["verdict"], ensure_ascii=False)
    assert call(back[0], "/api/scan/%s/crop/%s" % (back[1], c["crop"]), raw=True)[1][:2] == b"\xff\xd8"      # 和別的記號一樣有放大圖
    assert stored(back)["labels"] == r["labels"]
    code, j = drop(back, c["id"])
    assert code == 200 and "card_merge" in j
    assert stored(back) == before and sorted(p.name for p in (store.path(back[1]) / "crop").glob("*")) == crops


def test_cancelling_is_damage_takes_the_report_back(back):
    before = stored(back)
    c, = mine(add(back, 20, 1.5, "dent")[1]["result"])
    lab = lambda v: call(back[0], "/api/scan/%s/label" % back[1], {"face": "back", "id": c["id"], "value": v})
    r = lab("not")[1]["result"]                                              # 改說不是：留著、不算傷
    assert mine(r) and not any(x["id"] == c["id"] for x in r["verdict"]["decisive"])
    lab("damage")
    assert not mine(lab(None)[1]["result"]) and stored(back) == before


@pytest.mark.parametrize("change,code,word", [
    ({"x_mm": -3}, 400, "卡片外面"), ({"y_mm": 95}, 400, "卡片外面"), ({"x_mm": "20"}, 400, "不對"), ({"x_mm": None}, 400, "不對"), ({"y_mm": True}, 400, "不對"),
    ({"x_mm": 1e400}, 400, "不對"), ({"kind": "nick"}, 400, "沒有這一種"), ({"kind": ["white"]}, 400, "不對"), ({"kind": None}, 400, "不對"),
    ({"face": "front"}, 400, "沒有判"), ({"face": "side"}, 400, "哪一面")])
def test_bad_reports_are_refused_and_nothing_changes(back, change, code, word):
    before = stored(back)
    got, j = call(back[0], "/api/scan/%s/report" % back[1], dict({"face": "back", "x_mm": 20, "y_mm": 1.5, "kind": "scratch"}, **change))
    assert (got, word in j["error"]) == (code, True), j
    assert stored(back) == before


def test_no_scan_no_id_and_machine_marks(back):
    assert call(back[0], "/api/scan/20200101-000000-0000/report", {"face": "back", "x_mm": 9, "y_mm": 9, "kind": "white"})[0] == 404
    assert drop(back, "mine-white-x001-y001")[0] == 404 and drop(back, None)[0] == 400
    assert not any(c.get("reported") for c in stored(back)["faces"]["back"]["candidates"])
    for c in stored(back)["faces"]["back"]["candidates"]:                    # 程式列的不能用收回拿掉
        assert drop(back, c["id"])[0] == 404


def test_same_place_twice_and_too_many(back):
    before = stored(back)
    ids = [mine(add(back, 8 + 5 * i, 45, "dent")[1]["result"])[-1]["id"] for i in range(scan.MAX_REPORTS)]
    assert "已經補報了 8 個" in add(back, 30, 60, "dent")[1]["error"]
    drop(back, ids.pop())
    assert "已經補報過" in add(back, 8.2, 45.1, "dent")[1]["error"]
    crop = next(c["crop"] for c in mine(stored(back)) if c["id"] == ids[0])
    assert (store.path(back[1]) / "crop" / crop).exists()                    # 擋掉的那一次不會把原本那一張圖刪掉
    assert "已經補報過" in add(back, 8, 45, "dent")[1]["error"] and (store.path(back[1]) / "crop" / crop).exists()
    for i in ids:
        drop(back, i)
    assert stored(back) == before


@pytest.mark.parametrize("d,word", [({"ok": False}, "沒有判"), (None, "沒有判"), ({"ok": True, "in_slab": True}, "評級盒"), ({"ok": True, "damage_checked": False}, "糊")])
def test_faces_that_cannot_be_judged_do_not_take_reports(d, word):
    assert word in scan.report_ask(d)


def test_a_machine_mark_at_the_place_is_pointed_out(monkeypatch, back):
    r = stored(back)
    c = dict(id="b-1", zone="border", kind="scratch", kind_zh="刮痕", source="photo", sources=["photo"], score=3.0, rank=1, x_mm=30.0, y_mm=1.5, w_mm=1.0, h_mm=0.4,
             size_mm=1.0, area_mm2=0.2, contrast=8.0, print_expected=0.0, glare=False, anomaly_strength=5.0)
    c["class"] = "damage"
    grade.explain(c)
    try:
        store.update(back[1], lambda q: q["faces"]["back"]["candidates"].append(c))
        code, j = add(back, 30.1, 1.6, "scratch")
        assert code == 400 and "程式在這裡已經列了" in j["error"] and "是傷" in j["error"]
    finally:
        store.save(back[1], r)


# ---------------------------------------------------------------- 審查以後補的：和程式自己列的記號比、兩筆撞在一起、重算

def machine(x, y, kind, size=0.4, cls="unsure", zone="border", **kw):
    """程式列的一筆（damage 的欄位），x、y 是中心。"""
    c = dict(id="%s-x%03d-y%03d" % (zone, x * 10, y * 10), zone=zone, kind=kind, source="photo", sources=["photo"], score=3.0, rank=1, x_mm=x, y_mm=y, w_mm=size, h_mm=0.4,
             size_mm=size, area_mm2=0.2, contrast=8.0, print_expected=0.0, glare=False, anomaly_strength=5.0, **kw)
    c["class"] = cls
    return grade.explain(c)


def sealed(r, face="back", **labels):
    """編一份結果來判：只有這一面的這幾個標記。回傳 (上限, 預測最高)。"""
    r["labels"] = {face: labels}
    grade.rejudge(r)
    return r["verdict"]["psa_condition"]["cap_text"], r["verdict"]["predicted"].get("high")


@pytest.mark.parametrize("x,y", [(20.0, 0.5), (20.0, 0.8), (62.4, 45.0), (3.6, 0.6), (30.0, 87.3)])
def test_a_white_dot_inside_the_rim_counts_like_the_dot_the_machine_lists_there(back, x, y):
    """照片的程式只把最外 0.4 mm 的白叫磨白，再裡面是邊框上的白點：同一個地方補報，不能因為離切邊近就變成比較輕的磨白。"""
    r = stored(back)
    r["faces"]["back"]["candidates"] = [machine(x, y, "white speck")]
    want = sealed(r, **{r["faces"]["back"]["candidates"][0]["id"]: "damage"})
    c, = mine(add(back, x, y, "white")[1]["result"])
    got = stored(back)["verdict"]
    drop(back, c["id"])
    assert (c["kind"], c["zone"]) == ("white speck", "border") and (got["psa_condition"]["cap_text"], got["predicted"].get("high")) == want and want[0] == "7"


def test_the_zone_of_a_place():
    d = {"zones": {"border_mm": {"left": 3.0, "right": None, "top": 3.0, "bottom": 3.0}}}
    z = lambda x, y, white=False: scan._report_zone(d, x, y, white)
    assert [z(3.9, 3.9), z(3.9, 4.1), z(0.7, 40), z(0.9, 40), z(2.7, 40), z(2.9, 40), z(61.0, 40)] == ["corner", "surface", "edge", "border", "border", "surface", "surface"]
    assert [z(0.3, 4.4, True), z(0.3, 4.6, True), z(0.5, 40, True), z(62.7, 40, True), z(62.5, 40, True)] == ["corner", "edge", "border", "edge", "surface"]


@pytest.mark.parametrize("ask", ["damage", "not"])
def test_a_report_in_a_corner_you_judged_never_makes_it_milder(back, ask):
    """你自己判過這個角有白邊（沒有大小，上限 8）：再補報同一個角的白，你的答案照舊算，不會變成 8–9。"""
    r = stored(back)
    clean = copy.deepcopy(r)
    r["faces"]["back"]["zones"]["corners"]["TL"]["judged_fraction"] = 0.1               # 程式沒看清楚的角，才輪到你判
    r["faces"]["back"].pop("unchecked", None)
    before = sealed(r, **{"corner:TL": ask})
    try:
        store.save(back[1], r)
        v = add(back, 0.6, 0.6, "white")[1]["result"]
        c, = mine(v)
        after = v["verdict"]["psa_condition"]["cap_text"]
        assert (before[0], after) == (("8", "8") if ask == "damage" else (None, "8–9")) and (before[1] is None or v["verdict"]["predicted"]["high"] <= before[1])
        assert grade.corner_ask(v["faces"]["back"], v["labels"]["back"], "TL") is None  # 程式還是沒看清楚：不說「程式已經找到」
    finally:
        for c in mine(stored(back)):
            drop(back, c["id"])
        store.save(back[1], clean)


def test_a_report_is_not_the_machine_seeing_that_corner(back):
    d = copy.deepcopy(stored(back)["faces"]["back"])
    d["zones"]["corners"]["TL"].update(whitened_mm=0.3, outer_unjudged_fraction=0.9)
    c = dict(machine(0.6, 0.6, "whitening", cls="damage", zone="corner"), where="TL")
    see = lambda *cs: [u["where"] for u in grade.unchecked(dict(d, candidates=list(cs))) if u["where"] == "TL"]
    assert see() == ["TL"] and see(c) == [] and see(dict(c, reported={"kind": "white"})) == ["TL"]


@pytest.mark.parametrize("o,kind,at,taken", [
    (machine(30, 1.5, "white speck"), "white", (30.1, 1.6), True), (machine(30, 1.5, "whitening", cls="damage"), "white", (30.1, 1.6), True),
    (machine(30, 1.5, "stain / dent"), "stain", (30.1, 1.6), True), (machine(30, 1.5, "scratch-like line", cls="unsure"), "scratch", (30.1, 1.6), True),
    (machine(30, 1.5, "whitening", size=20.0, cls="damage"), "white", (38, 1.5), True),                       # 長長一條的中間
    (machine(30, 1.5, "white speck"), "scratch", (30.1, 1.6), False), (machine(30, 1.5, "white speck"), "white", (33, 1.5), False)])
def test_a_place_the_machine_already_lists_is_refused_whatever_its_class(back, o, kind, at, taken):
    r = stored(back)
    try:
        store.update(back[1], lambda q: q["faces"]["back"]["candidates"].append(o))
        code, j = add(back, *at, kind)
        assert code == (400 if taken else 200), j
        if taken:
            assert j["id"] == o["id"] and "按「是傷」" in j["error"] and not list((store.path(back[1]) / "crop").glob("*mine*"))
    finally:
        for c in mine(stored(back)):
            drop(back, c["id"])
        store.save(back[1], r)


def test_the_same_report_sent_twice_keeps_the_picture(back, monkeypatch):
    """兩個一樣的請求同時到：後到的被擋掉，不能把先到的那一張放大圖刪了。滿了也一樣照鎖裡的算。"""
    before, real = stored(back), scan._reported

    def other_first(*a):
        c = real(*a)
        monkeypatch.setattr(scan, "_reported", real)
        scan.report(back[1], "back", "scratch", 20, 1.5)
        return c
    monkeypatch.setattr(scan, "_reported", other_first)
    assert "已經補報過" in add(back, 20, 1.5, "scratch")[1]["error"]
    c, = mine(stored(back))
    assert (store.path(back[1]) / "crop" / c["crop"]).exists()
    drop(back, c["id"])
    assert stored(back) == before

    def fill_first(*a):
        c = real(*a)
        store.update(back[1], lambda q: q["faces"]["back"]["candidates"].extend(dict(machine(5 + i, 50, "scratch"), reported={"kind": "scratch"}) for i in range(scan.MAX_REPORTS)))
        return c
    monkeypatch.setattr(scan, "_reported", fill_first)
    try:
        assert "已經補報了 8 個" in add(back, 20, 1.5, "scratch")[1]["error"] and not list((store.path(back[1]) / "crop").glob("*mine*"))
    finally:
        store.save(back[1], before)


def test_cancelling_another_answer_goes_back_to_is_damage(back):
    before = stored(back)
    c, = mine(add(back, 20, 1.5, "white")[1]["result"])
    lab = lambda v: call(back[0], "/api/scan/%s/label" % back[1], {"face": "back", "id": c["id"], "value": v})[1]["result"]
    for v in ("print", "not", "faint"):
        lab(v)
        r = lab(None)
        assert mine(r) and r["labels"]["back"][c["id"]] == "damage", v
    assert not mine(lab(None)) and stored(back) == before


def again(back, r, *found, **kw):
    """重新計算的那一步：程式這次列了 found，你補報的從 r 搬過來。"""
    new = copy.deepcopy(r)
    new["faces"]["back"]["candidates"] = list(found)
    new.update(kw)
    scan._carry_reports(store.path(back[1]), r, new)
    return new


def test_a_machine_mark_found_later_at_the_same_place_is_not_asked_again(back):
    before = stored(back)
    try:
        r = add(back, 20, 1.5, "scratch")[1]["result"]
        c, = mine(r)
        o = machine(20.1, 1.5, "scratch-like line", size=1.0, cls="damage")
        new = grade.rejudge(again(back, r, o))
        assert new["labels"]["back"] == {c["id"]: "damage", o["id"]: "damage"} and mine(new)[0]["reported"]["also"] == o["id"]
        assert all(b["confirmed"] for b in new["verdict"]["blockers"]) and "要你看放大圖" not in json.dumps(new["verdict"]["reasons"], ensure_ascii=False) and len(grade.sites([("back", x) for x in new["faces"]["back"]["candidates"]])) == 1
        moved = machine(20.3, 1.5, "scratch-like line", size=1.0, cls="damage")                     # 再算一次，程式那一個的 id 換了；再一次沒列出來
        third = again(back, new, moved)
        assert third["labels"]["back"] == {c["id"]: "damage", moved["id"]: "damage"}
        assert again(back, third)["labels"]["back"] == {c["id"]: "damage"}
        said = copy.deepcopy(r)
        said["labels"]["back"][o["id"]] = "not"                                                     # 你自己答過程式那一個：照你的
        assert again(back, said, o)["labels"]["back"][o["id"]] == "not"
        store.save(back[1], new)                                                                    # 收回補報：跟著標的那一個「是傷」也拿掉
        assert drop(back, c["id"])[1]["result"]["labels"] == {}
    finally:
        store.save(back[1], before)


def test_a_recompute_in_a_holder_or_without_a_picture_keeps_the_report(back):
    before = stored(back)
    r = add(back, 20, 1.5, "scratch")[1]["result"]
    assert mine(again(back, r, slab={"why": "x"}))[0]["class"] == "slab_ref"
    new = copy.deepcopy(r)
    new["faces"]["back"]["candidates"] = []
    scan._carry_reports(store.path(back[1]) / "nothing", r, new)
    c, = mine(new)
    assert "crop" not in c and c["size_unknown"] and c["reported"]["kind"] == "scratch" and new["labels"]["back"][c["id"]] == "damage"
    drop(back, mine(r)[0]["id"])
    assert stored(back) == before


def test_only_the_rim_and_the_border_are_measured(back, monkeypatch):
    monkeypatch.setattr(scan.damage, "measure_near", lambda m, x, y, rim: {"x_mm": x, "y_mm": y, "w_mm": 1.1, "h_mm": 0.5, "size_mm": 1.1, "width_mm": 0.5, "area_mm2": 0.3, "contrast": 9.0})
    d = stored(back)["faces"]["back"]
    got = [scan._reported(store.path(back[1]), "back", d, "scratch", x, y, 1, "") for x, y in ((20, 1.5), (30, 40))]
    for c in got:
        (store.path(back[1]) / "crop" / c["crop"]).unlink()
    assert [(c["zone"], c["size_mm"], c.get("size_unknown")) for c in got] == [("border", 1.1, None), ("surface", scan.SMALLEST_MM, True)]


def test_a_mark_among_small_print_is_not_measured():
    ppm, n = 20.0, 400
    def maps(*blobs):
        z = np.zeros((n, n))
        for x, y in blobs:                                                                          # 0.5 mm 見方，和版權那一行的字母一樣大
            i, j = int((y + scan.damage.MARGIN_MM) * ppm), int((x + scan.damage.MARGIN_MM) * ppm)
            z[i - 5:i + 5, j - 5:j + 5] = 9.0
        return dict(ppm=ppm, z=z, r=z, depth=np.full((n, n), 5.0))
    one = scan.damage.measure_near(maps((8, 8)), 8.1, 8.0, False)
    assert one and abs(one["w_mm"] - 0.45) < 0.1
    assert scan.damage.measure_near(maps((8, 8), (7.2, 8), (8.8, 8)), 8.1, 8.0, False) is None


def test_comparing_two_scans_leaves_reports_out(back):
    """和上一次比：補報的不是照片上量到的，不能說成「這次多了一處」。"""
    import shutil
    other = "20990101-000000-0001"
    r = add(back, 20, 1.5, "scratch")[1]["result"]
    try:
        shutil.copytree(store.path(back[1]), store.path(back[1]).parent / other)
        store.save(other, dict(stored(back), id=other))
        with_it = scan.compare(other, back[1])["compare"]["faces"]["back"]
        assert not with_it["items"], with_it["items"]
    finally:
        shutil.rmtree(store.path(back[1]).parent / other, ignore_errors=True)
        drop(back, mine(r)[0]["id"])


# ---------------------------------------------------------------- 種類 × 區 → 上限（grade.psa_condition、rules/psa_condition.yaml）

WHERE = {"corner": (0.6, 0.6), "edge": (62.9, 45.0), "border": (20.0, 1.5), "surface": (30.0, 40.0)}
CAPS = {("white", "corner"): "8–9", ("white", "edge"): "8–9", ("white", "border"): "7", ("white", "surface"): "7"}
CAPS.update({(k, z): t for k, t in (("scratch", "7"), ("dent", "7"), ("crease", "≤5"), ("stain", None)) for z in WHERE})


@pytest.mark.parametrize("kind,zone", list(CAPS))
def test_cap_per_kind_and_zone_is_what_is_damage_gives(back, kind, zone):
    before = stored(back)
    r = add(back, *WHERE[zone], kind)[1]["result"]
    c, = mine(r)
    v = r["verdict"]
    assert (c["zone"], v["state"], v["psa_condition"]["cap_text"]) == (zone, "no10", CAPS[kind, zone])
    twin = copy.deepcopy(r)                                                  # 同一個記號換成程式列的、你按「是傷」：上限、預測一模一樣
    t, = mine(twin)
    for k in ("reported", "size_unknown"):
        t.pop(k, None)
    t.update(source="photo", sources=["photo"])
    grade.rejudge(twin)
    assert twin["verdict"]["psa_condition"]["cap_text"] == v["psa_condition"]["cap_text"] and twin["verdict"]["predicted"] == v["predicted"]
    if c.get("size_unknown"):                                                # 量不到大小：說清楚，不編長度
        assert "0.2 × 0.2" not in json.dumps(v, ensure_ascii=False) and (kind != "white" or zone not in ("corner", "edge") or "大小沒有量到" in v["psa_condition"]["basis"][0])
    drop(back, c["id"])
    assert stored(back) == before


# ---------------------------------------------------------------- 重算、合起來、匯出

def test_survives_a_recompute_and_shows_in_the_card_and_the_csv(back):
    before = stored(back)
    r0 = add(back, 20, 1.5, "scratch")[1]["result"]
    r1 = scan.run(back[1])
    (a,), (b,) = mine(r0), mine(r1)
    assert {k: v for k, v in a.items() if k != "rank"} == {k: v for k, v in b.items() if k != "rank"} and r1["labels"] == r0["labels"]
    assert r1["verdict"]["psa_condition"] == r0["verdict"]["psa_condition"] and (store.path(back[1]) / "crop" / b["crop"]).exists()
    m = grade.card_merge([(back[1], r1)])
    s = next(s for s in m["sites"] if s["face"] == "back" and s["kind"] == "scratch" and s["status"] == "decisive")
    assert s["reported"] is True and "你補報的" in s["text"]
    other = dict(copy.deepcopy(before), id="20200102-000000-0001")                # 另一次掃描在那裡什麼都沒看到：照樣算（和你按「是傷」一樣）
    s = next(s for s in grade.card_merge([(back[1], r1), (other["id"], other)])["sites"] if s.get("reported"))
    assert s["status"] == "decisive" and s["seen_in"] == [back[1]]
    row, = csv.DictReader(io.StringIO(store.export_csv().lstrip("﻿")))
    assert row["back_n_reported"] == "1" and row["back_n_label_damage"] == "1" and row["back_n_damage_border"] == str(before["features"]["back_n_damage_border"])
    drop(back, b["id"])
    after = stored(back)
    skip = ("seconds", "finished", "created", "version")
    assert after["verdict"] == before["verdict"] and {k: v for k, v in after["features"].items() if k not in skip} == {k: v for k, v in before["features"].items() if k not in skip}
    assert "n_reported" not in store.export_csv()


def test_a_report_never_counts_as_the_machine_looking(back):
    # 程式量到的個數不變；AI 複判問得到它（排在前面，存的分數照舊是 0）
    r = add(back, 1.0, 1.0, "white")[1]["result"]
    c, = mine(r)
    assert grade.features(r)["back_n_damage_corner"] == stored(back)["features"]["back_n_damage_corner"]
    assert scan.ai_candidates(r["faces"]["back"])[-1]["score"] == float("inf") and c["score"] == 0
    drop(back, c["id"])


# ---------------------------------------------------------------- 頁面

DOM = """
class El { constructor(tag, a, kids) { this.tag = tag; this.attrs = a || {}; this.kids = []; this.on = {}; this.style = {setProperty() {}, removeProperty() {}}; this.dataset = {}; this.hidden = false;
    this.classList = {toggle() {}, add() {}, remove() {}, contains: () => false}; this.clientWidth = 325; this.clientHeight = 450; this.append(...kids); }
  append(...k) { for (const x of k.flat(4)) if (x != null && x !== false) { this.kids.push(x); if (typeof x === 'object') x.parentNode = this; } }
  replaceChildren(...k) { this.kids = []; this.append(...k); } get children() { return this.kids; }
  replaceWith(n) { const p = this.parentNode; p.kids[p.kids.indexOf(this)] = n; n.parentNode = p; }
  addEventListener(t, f) { this.on[t] = f; } setAttribute(k, v) { this.attrs[k] = v; } getContext() { return {}; } setPointerCapture() {}
  getBoundingClientRect() { return {left: 0, top: 0, width: 325, height: 450, right: 325, bottom: 450}; }
  set textContent(v) { this.kids = [String(v)]; } }
h = (tag, a, ...kids) => new El(tag, a, kids); svg = (tag, a) => new El(tag, a, []);
"""
STUBS = """
const window = {innerHeight: 800, scrollY: 0}, document = {querySelectorAll: () => [], querySelector: () => null};
const W_MM = 63, H_MM = 88, VB_W = 65, VB_H = 90, LOUPE = 100, DRAG_GAIN = 1, FACE = {front: '正面', back: '背面'}, VIEW = {original: '原圖'};
const S = {r: null, face: 'back', view: 'original', marks: true, sel: null, ex: null, adj: null, rep: null, lightSubs: new Set()};
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), reduced = () => true, imgUrl = () => 'x', loadImg = () => {}, cardClip = () => '', pinLayout = (l) => Object.fromEntries(l.map((c) => [c.id, [c.x_mm, c.y_mm]])), adjLayer = () => {};
const pinsLayer = () => svg('g', {}), cornerStatus = () => null, cropCorners = () => null, loadPack = () => ({subs: new Set()}), foldedDust = () => new Set(), labelsOf = (r, f) => (r.labels || {})[f] || {};
const put = (el, ...k) => el.replaceChildren(...k), errBox = (e) => h('div', {class: 'err'}, e.error);
let SHEET = null, TOAST = '', SENT = [], REFUSE = null, THERE = null;
const toast = (t) => { TOAST = t; }, closeSheet = () => { SHEET = null; }, stopTour = () => {}, openSheet = (k) => { SHEET = k; };
const show = (r) => { S.r = r; };
const R = (cands) => ({id: 's1', labels: {back: {}}, verdict: {reasons: []}, faces: {back: {ok: true, located: true, views: ['original'], outline: [[0, 0], [63, 0], [63, 88], [0, 88]], candidates: cands}}});
const api = async (path, body) => { SENT.push([path, body]); if (THERE) throw {error: '已經列了', id: THERE}; if (REFUSE) throw {error: REFUSE}; return {result: R(path.endsWith('/report') ? [{id: 'm0'}, {id: 'mine-1', reported: {kind: body.kind}, x_mm: 20, y_mm: 1.5, w_mm: 1, h_mm: 1}] : [{id: 'm0'}])}; };
const tick = async () => { for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0)); };
const btns = (n) => find(n, (x) => x.tag === 'button').map(txt);
const press = async (n, word) => { find(n, (x) => x.tag === 'button' && txt(x).includes(word))[0].attrs.onclick(); await tick(); };
"""


@needs_node
def test_page_flow_enter_tap_move_choose_and_remove(monkeypatch):
    body = DOM + """
      S.r = R([{id: 'm0', x_mm: 20, y_mm: 1.5, w_mm: 1, h_mm: 1}]);
      let foot, node, box; S.drawFoot = () => { foot = S.rep ? repTools(S.r) : null; };
      S.drawHero = () => { S.drawFoot(); S.ex = exhibitBox(S.r, 'back'); node = S.ex.node; box = S.ex.box; };
      const tap = (px, py) => { const e = {pointerId: 1, clientX: px, clientY: py}; box.on.pointerdown(e); box.on.pointerup(e); };
      const ring = () => find(node, (x) => x.tag === 'circle' && x.attrs.class === 'reticle').map((c) => [Math.round(c.attrs.cx * 10) / 10, Math.round(c.attrs.cy * 10) / 10]);
      const entry = txt(repEntry(S.r, 'back'));
      const none = [{in_slab: true}, {damage_checked: false}, {ok: false}].map((o) => repEntry({faces: {back: Object.assign({}, S.r.faces.back, o)}}, 'back'));
      S.drawHero(); await tick(); tap(105, 12.5); const normal = SHEET; SHEET = null;                    // 平常：點記號開它的抽屜
      repEntry(S.r, 'back').attrs.onclick(); await tick();
      const start = [btns(foot), txt(foot), ring()];
      tap(1, 200 + 300); const out = [S.rep.x, TOAST];                                                    // 卡片外面
      tap(105, 12.5); const first = [btns(foot), ring(), SHEET];                                          // 325 px 寬 = 5 px/mm：(20, 1.5) mm；放大到 4 倍
      tap(105 + 40, 12.5); const moved = ring();                                                          // 放大 4 倍以後往右 40 px = 2 mm
      REFUSE = '這裡已經有了'; await press(foot, '刮痕'); const refused = [txt(foot), !!S.rep]; REFUSE = null;
      THERE = 'm0'; await press(foot, '刮痕'); const there = [SHEET, TOAST]; THERE = null; SHEET = null;          // 程式已經列了一個：直接打開它
      SENT = []; press(foot, '刮痕'); await press(foot, '刮痕'); const twice = SENT.length;                       // 手指連按兩下：只送一次
      const sent = SENT.slice(-1)[0], after = [S.rep, SHEET, btns(foot || h('i'))];
      await dropReport({face: 'back', id: 'mine-1'}); const gone = [SENT.slice(-1)[0], SHEET, S.r.faces.back.candidates.length];
      S.rep = {face: 'back', x: 1, y: 1}; S.drawHero(); await press(foot, '取消'); const cancelled = S.rep;
      S.rep = {face: 'back', x: 1, y: 1}; setFace('front'); const turned = [S.rep, S.face];                         // 換面：離開補報
      return {there, twice, turned, entry, none, normal, start, out, first, moved, refused, sent, after, gone, cancelled};"""
    # FAKE_DOM 的 h、svg 換成有事件和位置的 El（exhibitBox 要用）
    monkeypatch.setattr(test_web, "FAKE_DOM", test_web.FAKE_DOM.replace("const h = ", "let h = ").replace("const svg = ", "let svg = "))
    o = run_async(["overlay", "exhibitBox", "REP_KINDS", "canReport", "repEntry", "repTools", "dropReport", "setFace"], body, STUBS)
    assert o["there"] == [{"face": "back", "id": "m0"}, "已經列了"] and o["twice"] == 1 and o["turned"] == [None, "front"]
    assert "!S.adj && !S.rep && !(S.sel" in fn("exhibitBox")                                                 # 補報的時候不拖光：看的是照片
    assert "補報傷痕" in o["entry"] and o["none"] == [None] * 3
    assert o["normal"] == {"face": "back", "id": "m0"}
    assert o["start"][0] == ["取消"] and "點一下卡片" in o["start"][1] and o["start"][2] == []
    assert o["out"][0] is None and "卡片外面" in o["out"][1]
    assert o["first"] == [["白點・磨白", "刮痕", "壓痕", "摺痕", "污漬", "取消"], [[20, 1.5]], None]          # 補報時點到記號不會打開它
    assert o["moved"] == [[22, 1.5]]
    assert "這裡已經有了" in o["refused"][0] and o["refused"][1] is True                                    # 伺服器不收：留在這裡，可以再點
    assert o["sent"][0] == "/api/scan/s1/report" and {k: round(v, 3) if k != "face" and k != "kind" else v for k, v in o["sent"][1].items()} == {"face": "back", "x_mm": 22, "y_mm": 1.5, "kind": "scratch"}
    assert o["after"][0] is None and o["after"][1] == {"face": "back", "id": "mine-1"}
    assert o["gone"] == [["/api/scan/s1/unreport", {"face": "back", "id": "mine-1"}], None, 1] and o["cancelled"] is None


@needs_node
def test_lists_say_who_reported_it():
    assert "mine.some((c) => c.kind === 'whitening') && mine.every((c) => c.reported)) return h('td', {class: 'found'}, glyph('dmg'), h('span', {}, '你補報的'))" in fn("ledger")
    assert "owner: '你補報的'" in JS and "你補報的" in fn("siteWhat") and "收回這個補報" in fn("openSheet")
    body = "return [candWord({reported: {}, class: 'damage'}, 'damage'), candWord({class: 'damage'}, 'damage')];"
    assert run_async(["candWord"], body) == ["你補報的", "你標了是傷"]


@needs_node
def test_a_reported_corner_is_shown_as_yours_not_as_checked_clean():
    body = """
      const Z = () => ({whitened_mm: 0, judged_fraction: 1, outer_unjudged_fraction: 0}), four = (ks) => Object.fromEntries(ks.map((k) => [k, Z()]));
      const c = {id: 'm', zone: 'corner', where: 'TL', kind: 'whitening', kind_zh: '白邊／磨白', class: 'damage', score: 0, reported: {kind: 'white'}};
      const d = {ok: true, located: true, candidates: [c], zones: {corners: four(['TL', 'TR', 'BR', 'BL']), edges: four(['left', 'right', 'top', 'bottom'])}};
      const r = {faces: {back: d}, labels: {back: {m: 'damage'}}, verdict: {decisive: [{face: 'back', id: 'm'}]}}, a = cornerStatus(d, r, 'back');
      return [a.TL.k, a.TL.text, a.TR.k];"""
    k, text, other = run_async(["CORNER", "FOIL_WHY", "STRONG", "askOf", "skipOf", "zoneSkip", "zoneScore", "isSure", "cornerStatus"], body, "const S = {r: null}, fix = (v, n) => Number(v).toFixed(n), pct = (v) => v, verdictOf = (r) => r.verdict;")
    assert (k, text, other) == ("dmg", "左上角：你補報的白邊／磨白（算傷）", "ok")


@needs_node
def test_taking_a_report_back_from_the_card_page_says_so():
    stubs = """
let SENT = [], TOAST = '', LAB = 'damage', MINE = true; const RES = {}, drawer = {hidden: false}, S1 = {face: 'back', seen_in: ['a'], ids: {a: ['p1']}};
const R = (lab) => ({id: 'a', faces: {back: {candidates: lab ? [Object.assign({id: 'p1', x_mm: 1, y_mm: 1}, MINE ? {reported: {}} : {})] : []}}, labels: {back: lab ? {p1: lab} : {}}});
const resultOf = async () => (RES.a = R(LAB)), api = async (p, b) => { SENT.push(b.value); return {result: R(LAB === 'print' ? 'damage' : b.value)}; }, toast = (t) => { TOAST = t; };
const reloadCard = async () => null, markDrawer = () => {}, hideDrawer = () => {}, labelsOf = (r, f) => (r.labels || {})[f] || {}, matchCand = () => null;
const cand = (r, f, id) => r.faces[f].candidates.find((c) => c.id === id);
"""
    body = """
      const out = []; for (const [lab, mine, v] of [['damage', true, 'damage'], ['damage', false, 'damage'], ['print', true, 'print'], ['damage', true, 'not']]) { LAB = lab; MINE = mine; await labelSite({id: 'c1'}, S1, v); out.push(TOAST); }
      return [out, SENT];"""
    said, sent = run_async(["LAB_WORD", "OVER_WORD", "siteCands", "siteLabelIds", "keepRes", "labelSite"], body, stubs)
    assert said[:3] == ["收回了你補報的", "取消了", "取消了"] and said[3].startswith("記下了") and sent == [None, None, None, "not"]
