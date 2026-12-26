"""第 12 輪：「看不出來」蓋不過儀器確定的（R12-1）、看不出來的地方自己一種樣子（R12-2，Python 這一邊）、
你答過的那一次不是「看過、沒看到」（R12-3）、認不出版本時講查了什麼（R12-4）、置中「大約」兩個方向（R12-5）。
頁面那一邊在 test_web.py 的「第 12 輪」那一段。"""
import itertools
import json

import pytest

from test_identity import db, offline  # noqa: F401（db 是 fixture，offline 自動套用：不連網）
from test_qa_verdict import cand, cen, face, result
from tcg_grader import grade, reference, scan

PRED = ("text", "low", "high", "grade", "worst", "worst_text", "basis")


def _labelled(r, face_, cid, value):
    """POST /api/scan/<id>/label 走的那一條（scan.label → _set_label → 重算），不寫硬碟。"""
    scan._set_label(r, face_, cid, value)
    r["verdict"] = grade.verdict(r)
    return r


def _one(kind, k=1, ppm=24.0):
    """一次掃描，正面右上角一個候選。kind：decisive（照片的角磨白 9.0）、nick（照片的切邊小缺口 6.0）、sweep（只有掃光看到 9.0）、weak（照片 2.5）。"""
    if kind == "decisive":
        c = cand("w%d" % k, 62.0, 1.0, 9.0, where="TR")
    elif kind == "nick":
        c = cand("w%d" % k, 63.0, 40.0, 6.0, where="right", zone="edge", kind="edge nick")
    elif kind == "sweep":
        c = cand("w%d" % k, 62.0, 1.0, 9.0, where="TR", source="sweep", sources=["sweep"])
    else:
        c = cand("w%d" % k, 62.0, 1.0, 2.5, where="TR")
    f = face(cands=[c], ppm=ppm)
    f["zones"]["corners"]["TR"]["whitened_mm"] = 0.3
    return result("20990101-00000%d-aa0%d" % (k, k), {"front": f, "back": face(ppm=ppm)})


def _verdict_core(v):
    return {"state": v["state"], "predicted": {k: v["predicted"][k] for k in PRED}, "psa_condition": v["psa_condition"],
            "decisive": v["decisive"], "sites": v["sites"], "blockers": [b["id"] for b in v["blockers"]], "headline": v["headline"]}


def _merged_core(m):
    return {"predicted": {k: m["predicted"][k] for k in PRED}, "counts": {k: v for k, v in m["counts"].items() if k != "faint"},
            "sites": [(s["key"], s["status"]) for s in m["sites"]]}


# ---------------------------------------------------------------- R12-1：照片上量得很清楚的，「看不出來」記下來、照沒標算

@pytest.mark.parametrize("kind", ["decisive", "nick"])
def test_r12_1_faint_on_a_photo_decisive_mark_counts_exactly_like_no_label(kind):
    none, faint, nott = _one(kind), _labelled(_one(kind), "front", "w1", "faint"), _labelled(_one(kind), "front", "w1", "not")
    assert grade._decisive(none["faces"]["front"]["candidates"][0], None)                 # 不用你的答案就是確定的
    # 一次掃描：判定、預測、卡況上限、確定的證據都和沒標一樣；「不是」照舊拿掉
    assert _verdict_core(faint["verdict"]) == _verdict_core(none["verdict"])
    assert faint["caps"] == none["caps"] and faint["labels"] == {"front": {"w1": "faint"}}   # 標記記下來了
    assert faint["verdict"]["faint_kept"] == [{"face": "front", "id": "w1", "text": grade.FAINT_KEPT_TEXT}]
    assert none["verdict"]["faint_kept"] == [] and nott["verdict"]["faint_kept"] == []
    assert none["verdict"]["sure_alone"] == faint["verdict"]["sure_alone"] == [{"face": "front", "id": "w1"}]
    assert "w1" not in [b["id"] for b in nott["verdict"]["blockers"]] and nott["verdict"]["predicted"]["text"] != none["verdict"]["predicted"]["text"]
    # 整張卡：一樣
    m0, mf, mn = (grade.card_merge([(r["id"], r)]) for r in (none, faint, nott))
    assert _merged_core(mf) == _merged_core(m0)
    (site,) = [s for s in mf["sites"] if s["seen_in"] == [faint["id"]] and s["status"] == "decisive"]
    assert site["faint_kept"] is True and site["sure_alone"] is True and site["text"].endswith(grade.FAINT_KEPT_TEXT)
    (fs,) = mf["faint_sites"]
    assert fs["counted"] is True and fs["sure"] is True and fs["text"] == grade.FAINT_SITE_SURE_TEXT
    assert "不算傷" not in fs["text"] and "照樣算進去" in fs["text"]
    assert not any(s["status"] == "faint" for s in mf["sites"])
    assert _merged_core(mn) != _merged_core(m0) and mn["not_sites"] and not mn["faint_sites"]


def test_r12_1_the_label_is_still_accepted_and_can_be_undone():
    r = _labelled(_one("decisive"), "front", "w1", "faint")
    assert r["labels"]["front"]["w1"] == "faint"
    _labelled(r, "front", "w1", None)
    assert r["labels"]["front"] == {} and r["verdict"]["faint_kept"] == []


@pytest.mark.parametrize("kind", ["sweep", "weak"])
def test_r12_1_faint_on_a_mark_that_is_not_decisive_keeps_the_round_10_arithmetic(kind):
    none, faint, nott = _one(kind), _labelled(_one(kind), "front", "w1", "faint"), _labelled(_one(kind), "front", "w1", "not")
    assert not grade._decisive(none["faces"]["front"]["candidates"][0], None)
    assert faint["verdict"]["faint_kept"] == []
    assert {k: faint["verdict"]["predicted"][k] for k in PRED} == {k: nott["verdict"]["predicted"][k] for k in PRED}
    assert "w1" not in [b["id"] for b in faint["verdict"]["blockers"] + faint["verdict"]["weak"]]
    mf, mn = grade.card_merge([(faint["id"], faint)]), grade.card_merge([(nott["id"], nott)])
    assert {k: mf["predicted"][k] for k in PRED} == {k: mn["predicted"][k] for k in PRED}
    assert {k: v for k, v in mf["counts"].items() if k != "faint"} == {k: v for k, v in mn["counts"].items() if k != "faint"}
    (fs,) = mf["faint_sites"]
    assert fs["counted"] is False and fs["sure"] is False and fs["text"] == grade.FAINT_SITE_TEXT


# ---------------------------------------------------------------- R12-2：看不出來的那一處自己一種狀態，角不寫成「看過，沒有磨白」

@pytest.mark.parametrize("kind", ["sweep", "weak"])
def test_r12_2_a_faint_corner_is_its_own_status_never_clean(kind):
    r = _labelled(_one(kind), "front", "w1", "faint")
    m = grade.card_merge([(r["id"], r)])
    at = [s for s in m["sites"] if s["face"] == "front" and s["zone"] == "corner" and s["where"] == "TR"]
    assert [s["status"] for s in at] == ["faint"], at
    (s,) = at
    assert "沒有磨白" not in s["text"] and s["text"] == grade.FAINT_SITE_TEXT
    assert all(w in s["text"] for w in ("程式在這裡量到一點東西", "肉眼看不出來", "不算傷", "也不能說沒有"))
    assert len({x["key"] for x in m["sites"]}) == len(m["sites"])
    # 別的角照舊是「看過，沒有磨白」
    assert [x["status"] for x in m["sites"] if x["face"] == "front" and x["zone"] == "corner" and x["where"] == "TL"] == ["clean"]


# ---------------------------------------------------------------- R12-3：你答過的那一次不是「程式看過、沒看到」；和掃描的先後無關

def _three(have=(True, True, True), ppm=(24.0, 24.0, 24.0), score=(9.0, 9.0, 9.0)):
    rs = []
    for k in (1, 2, 3):
        cs = [cand("t%d" % k, 1.2, 1.1, score[k - 1], where="TL")] if have[k - 1] else []
        f = face(cands=cs, ppm=ppm[k - 1])
        f["zones"]["corners"]["TL"]["whitened_mm"] = 0.3 if have[k - 1] else 0.0
        rs.append(result("20990101-00000%d-aa0%d" % (k, k), {"front": face(ppm=ppm[k - 1]), "back": f}))
    return rs


def _tl(m):
    return [(s["status"], s["text"]) for s in m["sites"] if s["key"] == "back-TL"]


def _merge(rs, perm):
    return grade.card_merge([(rs[i]["id"], rs[i]) for i in perm])


ORDERS = list(itertools.permutations(range(3)))


def test_r12_3_unlabelled_three_scans_are_decisive_in_every_order():
    rs = _three()
    out = {json.dumps([_tl(m), m["predicted"]["text"]], ensure_ascii=False) for m in (_merge(rs, p) for p in ORDERS)}
    assert len(out) == 1 and json.loads(out.pop())[0] == [["decisive", "3 次掃描裡有 3 次看得很清楚"]]


@pytest.mark.parametrize("value", ["faint", "not"])
@pytest.mark.parametrize("on", [(0,), (1,), (2,), (0, 1, 2)])
def test_r12_3_a_label_on_some_scans_never_reads_as_a_non_detection_and_order_does_not_matter(value, on):
    rs = _three()
    p0 = _merge(_three(), (0, 1, 2))["predicted"]
    for k in on:
        _labelled(rs[k], "back", "t%d" % (k + 1), value)
    ms = [_merge(rs, p) for p in ORDERS]
    keys = {json.dumps([_tl(m), {k: m["predicted"][k] for k in PRED}, m["counts"], [(x["key"], x["counted"], x["text"]) for x in m["faint_sites"] + m["not_sites"]]],
                       ensure_ascii=False) for m in ms}
    assert len(keys) == 1, keys                                                          # 六種先後都一樣
    m = ms[0]
    if value == "not" and len(on) == 3:                                                  # 每一次都說不是：拿掉（和以前一樣）
        assert [st for st, _ in _tl(m)] == ["excluded"] and [n["key"] for n in m["not_sites"]] == ["not-back-TL"] and m["not_sites"][0]["counted"] is False
        return
    (st, text), = _tl(m)
    assert st == "decisive" and {k: m["predicted"][k] for k in PRED} == {k: p0[k] for k in PRED}
    assert "卻沒看到" not in text and "兩次不一致" not in text
    if value == "faint":                                                                 # R12-1：照片上量得很清楚，看不出來照樣算
        assert text == "3 次掃描裡有 3 次看得很清楚；" + grade.FAINT_KEPT_TEXT
        (fs,) = m["faint_sites"]
        assert fs["counted"] and fs["sure"] and fs["text"] == grade.FAINT_SITE_SURE_TEXT
    else:                                                                                # 一次說不是：另外兩次沒答的照樣算，講明
        assert text == "3 次掃描裡有 2 次看得很清楚；在這裡量到東西的 3 次掃描裡，你在 1 次按了「不是」，其他 2 次沒有按；這一處照沒按的那 2 次算進去"
        site = next(s for s in m["sites"] if s["key"] == "back-TL")
        assert site["answered_in"] == [rs[on[0]]["id"]] and rs[on[0]]["id"] not in site["not_seen_in"] + site["unseen_in"]
        (ns,) = m["not_sites"]
        assert ns["counted"] is True and ns["text"] == grade.NOT_SITE_KEPT_TEXT


def test_r12_3_a_faint_answer_on_a_weak_sighting_is_not_a_non_detection_either():
    # 第一次只是很弱的角磨白（2.5，不是確定的）、你按了看不出來；另外兩次清楚看到：照樣確定，哪個先後都一樣，講明你答了
    rs = _three(score=(2.5, 9.0, 9.0))
    _labelled(rs[0], "back", "t1", "faint")
    out = {json.dumps([_tl(m), m["predicted"]["text"]], ensure_ascii=False) for m in (_merge(rs, p) for p in ORDERS)}
    assert len(out) == 1
    (st, text), = json.loads(out.pop())[0]
    assert st == "decisive" and text == "3 次掃描裡有 2 次看得很清楚；在這裡量到東西的 3 次掃描裡，你在 1 次按了「看不出來」，其他 2 次沒有按；這一處照沒按的那 2 次算進去"


def test_r12_3_a_true_non_detection_still_demotes_like_before():
    # 前兩次看到，第三次一樣清楚、判了那個角、沒有候選也沒有標記：照舊降成疑似，照舊那一句
    rs = _three(have=(True, True, False))
    m = _merge(rs, (0, 1, 2))
    (st, text), = _tl(m)
    assert st == "suspect"
    assert text == "第 1 次（01/01 00:00）、第 2 次（01/01 00:00）看到（24 px/mm），但第 3 次（01/01 00:00）在同一個地方看得一樣清楚（24 px/mm 以上）卻沒看到：兩次不一致，先當成疑似"
    # 同一個第三次，那裡其實有候選、你按了「不是」：不是「沒看到」
    rs2 = _three()
    _labelled(rs2[2], "back", "t3", "not")
    assert _tl(_merge(rs2, (0, 1, 2)))[0][0] == "decisive"


def test_r12_3_the_sharper_branch_still_demotes_and_an_answered_sharper_scan_does_not():
    # 只有第二次看到（24 px/mm）；第一次更清楚（40 px/mm）、判了那個角、沒有候選：照舊降成疑似
    rs = _three(have=(False, True, False), ppm=(40.0, 24.0, 10.0))
    (st, text), = _tl(_merge(rs, (0, 1, 2)))
    assert st == "suspect"
    assert text == "只有第 2 次（01/01 00:00）看到（24 px/mm），更清楚的第 1 次（01/01 00:00）（40 px/mm）在同一個地方看過卻沒看到：兩次不一致，先當成疑似"
    # 第一次那裡有候選、你按了「不是」（或看不出來，那一筆不是確定的）：不算「看過卻沒看到」
    for value, score in (("not", 9.0), ("faint", 2.5)):
        rs = _three(have=(True, True, False), ppm=(40.0, 24.0, 10.0), score=(score, 9.0, 9.0))
        _labelled(rs[0], "back", "t1", value)
        (st, text), = _tl(_merge(rs, (0, 1, 2)))
        assert st == "decisive" and "卻沒看到" not in text, (value, text)


# ---------------------------------------------------------------- R12-4：認不出版本時講查了什麼

def test_r12_4_unread_name_or_number_is_not_called_not_found(db, monkeypatch):
    monkeypatch.setattr(reference, "ONLINE", True)
    no_name = scan.card_identity({"name": None, "number": "217/187"}, {"verified": False, "misread": False, "number": "217/187"}, "217/187")
    no_number = scan.card_identity({"name": "Umbreon ex"}, {}, None)
    assert no_name["unknown_why"] == "unread" and no_number["unknown_why"] == "unread"
    assert no_name["confirmed_by"] is None and no_number["name"] == "Umbreon ex"


def test_r12_4_read_but_not_in_the_english_database(db, monkeypatch):
    monkeypatch.setattr(reference, "ONLINE", True)
    assert reference._lookup("Umbreon ex", "217/187") is None                           # 資料庫沒有這個編號（假的回應：空的清單）
    got = scan.card_identity({"name": "Umbreon ex", "number": "217/187"}, {"verified": False, "misread": False, "number": "217/187"}, "217/187")
    assert got["unknown_why"] is None and got["confirmed_by"] is None
    assert db and all(u.startswith("https://api.tcgdex.net/v2/en/") for u in db)        # 只查了英文的資料庫，沒有別的語言、沒有別的網址
    monkeypatch.setattr(reference, "ONLINE", False)
    assert scan.card_identity({"name": "Umbreon ex", "number": "217/187"}, {}, "217/187")["unknown_why"] == "offline"
    assert scan.card_identity({"name": None, "number": "217/187"}, {}, "217/187")["unknown_why"] == "offline"


# ---------------------------------------------------------------- R12-5：置中的「大約」兩個方向都講

def test_r12_5_the_approximate_sentence_says_both_directions():
    t = grade.CEN_APPROX_TEXT
    assert "大約" in t and "超過門檻一點" in t and "偶爾不降分" in t and "在門檻內" in t and "偶爾也會降分" in t and "很少見" in t
    assert not any(w in t for w in ("會過", "通過", "保證", "可以拿", "有機會拿"))


@pytest.mark.parametrize("left", [55.0, 45.0])
def test_r12_5_a_front_reading_exactly_at_55_45_with_a_small_error_shows_it(left):
    r = result("20990101-000001-aa01", {"front": face(centering=cen(left, sigma=0.1)), "back": face()})
    p = r["verdict"]["predicted"]
    assert grade.CEN_APPROX_TEXT in p["basis"] and p["text"] == "9–10"                   # 數字和條件不變，只換那一句


# ================================================================ 第 12 輪審查以後的修復：每一條先重現（修之前這些會失敗）

def _labs(labs, score=(9.0, 9.0, 9.0), have=(True, True, True)):
    rs = _three(have=have, score=score)
    for k, v in enumerate(labs):
        if v:
            _labelled(rs[k], "back", "t%d" % (k + 1), v)
    return rs


def _all_orders(rs):
    """六種先後的 back-TL 和「不是」「看不出來」那幾列；一定要都一樣，回傳那一個。"""
    out = {json.dumps([_tl(m), [(x["key"], x["counted"], x.get("sure"), x["text"]) for x in m["not_sites"] + m["faint_sites"]]], ensure_ascii=False)
           for m in (grade.card_merge([(rs[i]["id"], rs[i]) for i in p]) for p in itertools.permutations(range(len(rs))))}
    assert len(out) == 1, out
    return json.loads(out.pop())


def test_r12_fix_the_answered_sentence_names_what_the_counted_scans_carry():
    # 審查 F1／P-2／F4：「其他 N 次沒有按」以前是掃描總數減你答的；看得到的那一次自己按了「是傷」、照樣算的「看不出來」時是錯的
    (tl, rows) = _all_orders(_labs(("damage", "not", None)))
    assert tl == [["decisive", "你確認是傷；在這裡量到東西的 3 次掃描裡，你在 1 次按了「不是」，其他 2 次裡 1 次按了「是傷」、1 次沒有按；這一處照這 2 次算進去"]]
    (tl, rows) = _all_orders(_labs(("damage", "not", "not")))
    assert tl == [["decisive", "你確認是傷；在這裡量到東西的 3 次掃描裡，你在 2 次按了「不是」，其他 1 次按了「是傷」；這一處照這 1 次算進去"]]
    assert "沒有按" not in tl[0][1]
    (tl, rows) = _all_orders(_labs(("faint", "not", None)))                             # 照樣算的「看不出來」＋「不是」
    assert tl == [["decisive", "3 次掃描裡有 2 次看得很清楚；在這裡量到東西的 3 次掃描裡，你在 1 次按了「不是」，其他 2 次裡 1 次按了「看不出來」、1 次沒有按；"
                               "這一處照這 2 次算進去；" + grade.FAINT_KEPT_TEXT]]


def test_r12_fix_the_answered_sentence_counts_only_scans_that_measured_something_here():
    # 「不是」＋一次在那裡沒有候選（真的沒看到，照舊降成疑似）：沒看到的那一次不算「沒有按」
    rs = _labs((None, "not", None), have=(True, True, False))
    (st, text), = _tl(_merge(rs, (0, 1, 2)))
    assert st == "suspect" and "卻沒看到" in text
    assert text.endswith("；在這裡量到東西的 2 次掃描裡，你在 1 次按了「不是」，其他 1 次沒有按；這一處照沒按的那 1 次算進去")
    # 多一次只拍了正面的掃描（背面沒有判）：不算在「其他幾次」裡
    rs = _labs(("not", None, None)) + [result("20990101-000004-aa04", {"front": face()})]
    (tl, rows) = _all_orders(rs)
    assert tl == [["decisive", "4 次掃描裡有 2 次看得很清楚；在這裡量到東西的 3 次掃描裡，你在 1 次按了「不是」，其他 2 次沒有按；這一處照沒按的那 2 次算進去"]]


def test_r12_fix_the_answered_sentence_is_also_on_a_suspect_site():
    (tl, rows) = _all_orders(_labs((None, "not", None), score=(2.5, 9.0, 2.5)))
    assert tl == [["suspect", "很淡（分數不到 3）；在這裡量到東西的 3 次掃描裡，你在 1 次按了「不是」，其他 2 次沒有按；這一處照沒按的那 2 次算進去"]]


def test_r12_fix_an_answered_unlisted_mark_next_to_a_confirmed_sweep_mark_is_not_a_non_detection():
    # 審查 F5（M11）：你在沒列出來的記號（unlisted）上按了「不是」，別次同一處你按了「是傷」：那一次不是「看過、沒看到」
    c1 = cand("s1", 30.0, 40.0, 9.0, where="left", zone="border", kind="pressure mark / dent", source="sweep", sources=["sweep"])
    r1 = _labelled(result("20990101-000001-aa01", {"front": face(), "back": face(cands=[c1])}), "back", "s1", "damage")
    f2 = face()
    f2["sweep"]["quality"]["rejected"] = [{"id": "u2", "x_mm": 30.1, "y_mm": 40.0, "w_mm": 1.0, "h_mm": 1.0, "zone": "border", "where": "left",
                                           "kind": "pressure mark / dent", "strength": 2.0, "relief_check": {"verdict": "doubt"}}]
    r2 = result("20990101-000002-aa02", {"front": face(), "back": f2})
    assert [u["id"] for u in grade.unlisted(f2)] == ["u2"]
    _labelled(r2, "back", "u2", "not")
    m = grade.card_merge([(r1["id"], r1), (r2["id"], r2)])
    (s,) = [s for s in m["sites"] if s["zone"] != "corner"]
    assert s["status"] == "decisive" and s["not_seen_in"] == [] and s["answered_in"] == [r2["id"]]
    assert s["text"] == "你確認是傷；在這裡量到東西的 2 次掃描裡，你在 1 次按了「不是」，其他 1 次按了「是傷」；這一處照這 1 次算進去"
    assert "沒看到" not in s["text"]


def _nick(k, lab):
    c = cand("t%d" % k, 0.4, 40.0, 6.0, where="left", zone="edge", kind="edge nick")
    r = result("20990101-00000%d-aa0%d" % (k, k), {"front": face(), "back": face(cands=[c])})
    return _labelled(r, "back", "t%d" % k, lab) if lab else r


@pytest.mark.parametrize("labs", [("print", "faint"), ("faint", "print")])
def test_r12_fix_an_overruled_faint_on_a_site_marked_print_does_not_say_it_is_counted(labs):
    # 審查 F2：切邊的小缺口照片上是確定的，也可以標印刷瑕疵。一次標印刷瑕疵、一次按看不出來：那一處是印刷瑕疵、不算；不能說「照樣算進去」
    a, b = _nick(1, labs[0]), _nick(2, labs[1])
    assert grade.printable(a["faces"]["back"]["candidates"][0]) and grade._decisive(b["faces"]["back"]["candidates"][0], None)
    m = grade.card_merge([(a["id"], a), (b["id"], b)])
    ref = grade.card_merge([(x["id"], x) for x in (_nick(1, labs[0] if labs[0] == "print" else None), _nick(2, labs[1] if labs[1] == "print" else None))])
    assert m["predicted"]["text"] == ref["predicted"]["text"] == "9–10"
    (s,) = [s for s in m["sites"] if s["zone"] != "corner"]
    assert s["status"] == "print" and s["text"] == "你標了%s：不是磨損，不算傷" % grade.PRINT_ZH
    assert s["faint_kept"] is False and s["sure_alone"] is False and "照樣算進去" not in s["text"]
    (fs,) = m["faint_sites"]
    assert fs["counted"] is False and fs["sure"] is False and fs["text"] == grade.FAINT_SITE_TEXT and "照樣算進去" not in fs["text"]


def test_r12_fix_the_sure_texts_are_pinned_word_for_word():
    # 審查 F5（M29）：只和常數比，常數改成「那幾次不算」也照樣過
    assert grade.FAINT_KEPT_TEXT == "你按了「看不出來」，但這一處照片上量得很清楚，不靠肉眼判斷，所以照樣算進去，和沒按一樣"
    assert grade.FAINT_SITE_SURE_TEXT == grade.FAINT_KEPT_TEXT + "。再按一次「看不出來」就把這個紀錄拿掉"
    m = grade.card_merge([(r["id"], r) for r in [_labelled(_one("decisive"), "front", "w1", "faint")]])
    (fs,) = m["faint_sites"]
    assert fs["text"] == "你按了「看不出來」，但這一處照片上量得很清楚，不靠肉眼判斷，所以照樣算進去，和沒按一樣。再按一次「看不出來」就把這個紀錄拿掉"
    assert "那幾次不算" not in fs["text"] and "不算傷" not in fs["text"]


def test_r12_fix_a_not_answer_keeps_its_own_row_beside_an_overruled_faint_row():
    # 審查 F6：一次按了看不出來（照片上量得很清楚、照樣算）、另一次在同一個角按了「不是」：「不是」那一列照樣列出來，取消得掉
    (tl, rows) = _all_orders(_labs(("faint", "not", None)))
    assert [r[:3] for r in rows] == [["not-back-TL", True, False], ["faint-back-TL", True, True]]
    assert rows[0][3] == grade.NOT_SITE_KEPT_TEXT
    # 不算的「看不出來」（很弱的那一筆）和「不是」在同一處：照第 10 輪，只列「看不出來」那一列
    (tl, rows) = _all_orders(_labs(("faint", "not", None), score=(2.5, 9.0, 9.0)))
    assert [r[0] for r in rows] == ["faint-back-TL"]


@pytest.mark.parametrize("value,score", [("not", 9.0), ("faint", 2.5)])
def test_r12_fix_scan_vs_card_does_not_say_an_answered_scan_did_not_see_it(value, score):
    # 審查 F3／F1（資料）：你答了的那一次，和整張卡比的那一句以前說「這次沒看到」
    rs = _labs((value, None, None), score=(score, 9.0, 9.0))
    m = grade.card_merge([(r["id"], r) for r in rs])
    got = grade.scan_vs_card(m, rs[0]["id"], rs[0])
    assert got["differs"] is True
    assert "背面左上角的白邊／磨白這次程式量到了、你按了「%s」；別次看得很清楚，整張卡照算" % {"not": "不是", "faint": "看不出來"}[value] in got["text"]
    assert "這次沒看到" not in got["text"]
    # 真的沒看到的那一次照舊
    rs = _three(have=(False, True, True))
    m = grade.card_merge([(r["id"], r) for r in rs])
    assert "這次沒看到" in grade.scan_vs_card(m, rs[0]["id"], rs[0])["text"]


def test_r12_fix_the_per_scan_corner_summary_has_its_own_faint_state():
    # 審查 F3（資料）：cards._corner_status（卡片頁每一次的那一行、前後對照、線索）以前把不算的「看不出來」寫成 ok（沒有磨白）
    from tcg_grader import cards
    tr = lambda kind, lab: cards._corner_status(_labelled(_one(kind), "front", "w1", lab) if lab else _one(kind), False)["front"]["TR"]["k"]
    assert tr("weak", "faint") == "faint" and tr("sweep", "faint") == "faint"
    assert tr("decisive", "faint") == "dmg"                                              # R12-1：照片上量得很清楚，照樣算
    assert tr("weak", None) == "weak" and tr("weak", "not") == "excluded" and tr("decisive", None) == "dmg"
    a = {"corners": cards._corner_status(_one("decisive"), False)}
    b = {"corners": cards._corner_status(_labelled(_one("sweep"), "front", "w1", "faint"), False)}
    assert cards.clue(a, b)["kind"] == "none"                                            # 有磨白 → 你看不出來：不說「這次沒看到」


@pytest.mark.parametrize("left", [55.0, 45.0])
def test_r12_fix_the_55_45_sentence_also_shows_on_the_card(left):
    # 審查 F7（資料）：整張卡那一邊也釘住
    rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(centering=cen(left, sigma=0.1)), "back": face()}) for k in (1, 2)]
    for m in (grade.card_merge([(rs[0]["id"], rs[0])]), grade.card_merge([(r["id"], r) for r in rs])):
        assert grade.CEN_APPROX_TEXT in m["predicted"]["basis"] and m["predicted"]["text"] == "9–10"


def _chain(idn, slab=None):
    """reference.official → scan.card_name → scan.card_identity（一次掃描認卡走的那一條），照片是一張編的、對不上任何官方圖。"""
    from test_identity import _art, _shot
    memo = {"img": _shot(_art(9))}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(reference, "_memo", lambda rgb, loc: memo)
        pic = reference.official(None, None, idn)
    card = dict({k: idn.get(k) for k in ("name", "number", "set_hint", "confidence")}, official=pic)
    return pic, scan.card_identity(scan.card_name(card, slab, None), pic, card.get("number"))


def test_r12_fix_a_name_read_only_from_the_slab_label_was_not_searched(db, monkeypatch):
    # 審查 F2（資料）／P-7：卡面沒讀到卡名、只有標籤上讀到：reference.official 沒有拿去查，不能說「查了、找不到」
    from test_identity import _idn
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(scan, "label_name", lambda sl, ocr: "Madeup Mon")
    pic, ident = _chain(_idn(None, "999/217"), slab={"cert": "123456789"})
    assert db == [] and pic["lookup"] == "skipped" and ident["name"] == "Madeup Mon" and ident["unknown_why"] == "unread"
    pic, ident = _chain(_idn("Madeup Mon", "999/217"))                                  # 兩個都讀到、資料庫沒有：查了、找不到
    assert pic["lookup"] == "done" and ident["unknown_why"] is None and db and all(u.startswith("https://api.tcgdex.net/v2/en/") for u in db)


def test_r12_fix_a_lookup_that_could_not_reach_the_database_is_offline(db, monkeypatch):
    from test_identity import _idn
    monkeypatch.setattr(reference, "ONLINE", True)

    def down(url):
        raise OSError("network down")
    monkeypatch.setattr(reference, "_http", down)
    pic, ident = _chain(_idn("Madeup Mon", "999/217"))
    assert pic["lookup"] == "failed" and ident["unknown_why"] == "offline"
