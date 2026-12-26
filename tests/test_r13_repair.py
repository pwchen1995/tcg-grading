"""第 13 輪修復：四組審查重現得到的問題。每一個都是修之前會失敗的（或故意改壞程式時會失敗的）。全部用手做的結果和合成影像。"""
import copy
import itertools

import cv2
import numpy as np
import pytest

import test_r12_labels as R
import test_r13_measure as M
import test_r13_qa as Q
from tcg_grader import blacklabel, card, cards, damage, glint, grade, reference, scan, slab, sweep
from test_qa_verdict import cand, face, result

_offline, corner_wear = M._offline, M.corner_wear                      # fixture


def scan_(k, front=(), back=(), ppm=24.0, labels=None, rejected=(), sweep_=True, **quality):
    f = face(ppm=ppm, sweep=sweep_)
    f["candidates"] = [dict(c, sources=c.get("sources") or [c["source"]]) for c in front]      # 不經過 grade.merge：挨著的兩筆照樣兩筆
    if sweep_:
        f["sweep"]["quality"].update(rejected=list(rejected), **quality)
    r = result("20990101-00000%d-aa0%d" % (k, k), {"front": f, "back": face(cands=back, ppm=ppm, sweep=sweep_)})
    if labels:
        r["labels"] = {"front": labels}
        r["verdict"] = grade.verdict(r)
    return r


def merge(*rs):
    return grade.card_merge([(r["id"], r) for r in rs])


def corner(k, kind="plain", score=9.0, lab=None, ppm=24.0, **more):
    """右上角的白：plain 照片上清楚、glint 掃光說可能是反光、clean 沒有。"""
    c = [] if kind == "clean" else [cand("w%d" % k, 62.0, 1.0, score, **more, **({"glint_check": M.FLAG} if kind == "glint" else {}))]
    return scan_(k, c, ppm=ppm, labels={"w%d" % k: lab} if lab else None)


def nick(cid="n1", score=6.0, **more):
    return dict(cand(cid, 30.0, 87.9, score, where="bottom", zone="edge", kind="edge nick", w_mm=0.3, h_mm=0.3, size_mm=0.3), **more)


def site(m, key="front-TR"):
    (s,) = [s for s in m["sites"] if s["key"] == key]
    return s


def dent(cid, y=80.0, x=1.0, **more):
    return cand(cid, x, y, 9.0, where="left", zone="border", kind="crease", source="sweep", **more)


def doubt(cid, y=80.0, **rc):
    """掃光分不出來的一筆（quality.rejected 的形狀）。"""
    return dict(cand(cid, 1.0, y, 9.0, where="left", zone="border", kind="crease", source="sweep"), strength=9.0,
                relief_check=dict({"verdict": "doubt", "shade": None, "rim": 0.0, "moves": 0.2}, **rc))


# ---------------------------------------------------------------- O1：影子不替別次的傷作證

SHADED = {"沒列出來的，旁邊有影子": lambda: ([M._shade("s1")], [doubt("d1", 81.0)]),
          "以前的證據圖有、這次沒有的，旁邊有影子": lambda: ([M._shade("s1")], [dict(doubt("d1", 81.0, verdict="drop"), lost=True)]),
          "列成分不出來的，旁邊有影子": lambda: ([M._shade("s1"), dict(doubt("d1", 81.5), **{"class": "unsure"})], []),
          "沒列出來的，自己貼著卡邊": lambda: ([], [doubt("d1", rim=sweep.RIM_SHARE)]),
          "沒列出來的，自己會動": lambda: ([], [doubt("d1", moves=sweep.MOVE_MM + 0.01)])}


@pytest.mark.parametrize("what", SHADED)
def test_o1_shade_in_one_scan_never_confirms_a_dent_of_another(what):
    listed, rejected = SHADED[what]()
    a, b = scan_(1, listed, rejected=rejected), scan_(2, [dent("c2")])
    (s,) = [s for s in merge(a, b)["sites"] if "c2" in s["ids"].get(b["id"], [])]
    assert s["status"] == "suspect" and s["doubt_in"] == [] and s["seen_in"] == [b["id"]], s["text"]
    again = [scan_(k, listed, rejected=rejected) for k in (1, 2, 3)]                 # 只有影子：看幾次都不列疑似
    assert merge(*again)["counts"]["suspect"] == 0 and merge(*again)["predicted"]["text"] == merge(scan_(4))["predicted"]["text"]


def test_o1_a_doubt_that_stays_put_still_counts_as_one_look():
    a = scan_(1, rejected=[doubt("d1", rim=0.49, moves=sweep.MOVE_MM)])
    (s,) = [s for s in merge(a, scan_(2, [dent("c2")]))["sites"] if s["ids"]]
    assert s["status"] == "decisive" and s["doubt_in"] == [a["id"]]


def test_o1_the_sentence_about_unlisted_marks_does_not_promise_to_count_shade(monkeypatch):
    q = {"rejected": [doubt("d1", 81.0), doubt("d2", 20.0), doubt("d3", 40.0, rim=1.0)]}
    text = grade.unlisted_text(q, [M._shade("s1")])
    assert text.startswith("另有 1 個記號" + grade.DOUBT_WHY) and "另有 2 個記號像是影子或反光，分不出是不是壓痕，沒有列出來：不算傷，也不算檢查過。" in text
    assert grade.unlisted_text({"rejected": [doubt("d3", rim=1.0)]}) == "另有 1 個記號像是影子或反光，分不出是不是壓痕，沒有列出來：不算傷，也不算檢查過。"
    stains = [M._shade("s1"), dict(doubt("e1", 81.5), **{"class": "unsure"}), dict(doubt("e2", 20.0), **{"class": "unsure"})]
    q = dict(q, swept_fraction=0.9, foil_fraction=0.0, checkable_fraction=0.5, warnings=[], frames_used=40, seen_text="x")
    monkeypatch.setattr(sweep, "analyse", lambda *a, **k: {"quality": q, "stains": stains})
    out, res = scan._sweep("x.mov", np.zeros((4, 4, 3), np.float32), {"corners": None}, "front")
    s, near, free = res["stains"]
    assert out["quality"]["unlisted_text"] == text and "doubt_text" not in s
    assert near["doubt_text"] == grade.DOUBT_WHY and "doubt_merge_text" not in near and free["doubt_merge_text"] == grade.DOUBT_MERGE


# ---------------------------------------------------------------- O2、O7：反光的檢查

def _lin_stack(img, loc, exposure=1.0, veil=0.0, light=0.0, shift=0.0, n=glint.MIN_DARK):
    """合成的掃光：線性光裡乘曝光、加霧（veil）；light：一塊會移動的光（只加在前面幾格）。shift：每一格往右下歪多少 mm。"""
    st, out = M._stack(img, loc, n)
    f = glint._srgb(glint._lin(st.astype(np.float32) / 255) * exposure + veil)
    st = (f * 255 + 0.5).astype(np.uint8)
    if shift:
        st = np.stack([cv2.warpAffine(s, np.float32([[1, 0, shift * sweep.PPM], [0, 1, shift * sweep.PPM]]), s.shape[1::-1], borderMode=cv2.BORDER_REPLICATE) for s in st])
    return st, out


def _check(stack, strip, cid):
    return glint.check(*stack, strip, sweep.PPM, sweep.MARGIN_MM)[cid]


@pytest.mark.parametrize("exposure,veil", [(0.3, 0.05), (0.15, 0.03), (0.15, 0.06)])
def test_o2_real_wear_in_a_dim_hazy_video_is_not_called_a_glint(corner_wear, exposure, veil):
    img, clean, loc, strip, cid = corner_wear
    g = _check(_lin_stack(img, loc, exposure, veil), strip, cid)
    assert g["expected"] > g["floor"] and g["seen"] > damage.DE_WHITE and not g["flagged"], g
    assert _check(_lin_stack(clean, loc, exposure, veil), strip, cid)["flagged"]                  # 沒有白的卡角：一樣標得出來


def test_o2_white_the_video_still_shows_is_not_a_glint(corner_wear):
    img, clean, loc, strip, cid = corner_wear
    lin = lambda a: glint._lin(np.clip(a, 0, 1))
    part = glint._srgb(lin(clean) + (lin(img) - lin(clean)).clip(0) * 0.15).astype(np.float32)
    g = _check(M._stack(part, loc), strip, cid)
    assert g["ratio"] < glint.SEEN_MAX and g["expected"] > g["floor"] and g["seen"] > max(g["floor"], damage.DE_WHITE) and not g["flagged"], g


def test_o7_the_limits_of_the_glint_check_stay_between_what_was_measured():
    assert 0.20 < glint.SEEN_MAX < 0.58 and 23 < glint.MIN_DARK <= 25 and glint.DARK_Y == sweep.DARK_GLARE
    # 23 格時真的磨白還有一次被標成反光；真的反光只留一半的格是 25 格（第 13b 輪 Q-034）
    assert 0.04 <= glint.BLUR_MM <= 0.13                                       # 在這個範圍裡，反光和真磨白的比例都量過、都在 SEEN_MAX 的兩邊


def test_o7_a_video_without_the_power_to_answer_never_flags(corner_wear):
    """461a 左上角的樣子：量到的不到應該量到的 40%，可是乾淨的卡邊本來就比應該量到的高。"""
    img, clean, loc, strip, cid = corner_wear
    clean = clean.copy()
    noisy, out = M._stack(clean, loc)
    keep = {**strip, "lab": strip["ref"][None] + (strip["lab"] - strip["ref"][None]) * 0.05}
    y, x = np.mgrid[:noisy.shape[1], :noisy.shape[2]] / sweep.PPM - sweep.MARGIN_MM
    rim = (np.minimum.reduce([x, y, 63 - x, 88 - y]) < 0.3) & ~((x > 45) & (y > 70)) & (np.minimum.reduce([x, y, 63 - x, 88 - y]) > -0.1)
    noisy[:, rim] = np.clip(noisy[:, rim].astype(int) + 60, 0, 255)
    g = _check((noisy, out), keep, cid)
    assert g["ratio"] < glint.SEEN_MAX and g["expected"] <= g["floor"] and not g["flagged"], g


def test_o7_a_corner_out_of_the_frame_is_not_looked_at(corner_wear):
    _, clean, loc, strip, cid = corner_wear
    stack, out = M._stack(clean, loc)
    out[glint.MIN_DARK - 1:, int((87 + sweep.MARGIN_MM) * sweep.PPM):, :] = True
    assert _check((stack, out), strip, cid) == {"frames": glint.MIN_DARK - 1, "flagged": False, "hint": glint.TOO_FEW % (glint.MIN_DARK - 1)}


def test_o7_a_small_alignment_error_does_not_hide_real_wear(corner_wear):
    img, _, loc, strip, cid = corner_wear
    straight, off = _check(_lin_stack(img, loc), strip, cid), _check(_lin_stack(img, loc, shift=0.2), strip, cid)
    assert not off["flagged"] and off["ratio"] > 0.7 * straight["ratio"], (straight, off)


def test_o7_a_pale_background_gives_no_answer():
    """背景和白紙一個顏色：混色和白分不開（SEP_MIN），沒有一格能用。"""
    img, loc = M.make(wear=("BR", 1.2), bg=0.95)
    clean, _ = M.make(bg=0.95)
    dark, l2 = M.make(wear=("BR", 1.2))
    strip = {}
    res = damage.detect(dark, l2, strip=strip)
    cid = next(c["id"] for c in res["candidates"] if c["where"] == "BR")
    assert not _check(M._stack(clean, loc), strip, cid)["flagged"]


def test_o7_a_mark_is_looked_for_a_little_along_the_edge(corner_wear):
    """影片對齊差 0.35 mm、白只有一小段：沿邊找一找還是看得到。"""
    img, _, loc, strip, cid = corner_wear
    mark = strip["marks"][cid]
    cols = np.nonzero(mark.any(0))[0]
    mid = cols[len(cols) // 2]
    w = int(round(0.15 / strip["step"]))
    one = np.zeros_like(mark)
    one[:, mid - w:mid + w + 1] = mark[:, mid - w:mid + w + 1]
    lab = np.where(one[..., None], strip["lab"], strip["ref"][None])
    s = dict(strip, marks={cid: one}, lab=lab)
    stack, out = M._stack(M.make()[0], loc)
    k = int(round(0.35 / strip["step"]))                                       # 影片裡的白在沿邊 0.35 mm 外的地方
    for c in range(mid + k - w, mid + k + w + 1):
        for d in np.arange(0, 0.35, 0.03):
            x, y = strip["x"][c] + d * strip["nx"][c], strip["y"][c] + d * strip["ny"][c]
            stack[:, int((y + sweep.MARGIN_MM) * sweep.PPM), int((x + sweep.MARGIN_MM) * sweep.PPM)] = 235
    g = _check((stack, out), s, cid)
    assert g["ratio"] > glint.SEEN_MAX and not g["flagged"], g


def test_o7_glitter_in_the_border_and_marks_across_the_start_of_the_strip(corner_wear):
    img, clean, loc, strip, cid = corner_wear
    stack, out = M._stack(clean, loc)
    dots = stack.copy()
    y, x = np.mgrid[:stack.shape[1], :stack.shape[2]]
    near = (x / sweep.PPM - sweep.MARGIN_MM > 55) & (y / sweep.PPM - sweep.MARGIN_MM > 80)
    dots[:, near & (np.random.default_rng(0).random(near.shape) < 0.08)] = 255
    assert _check((dots, out), strip, cid) == {"frames": 0, "flagged": False, "hint": glint.TOO_FEW % 0}                  # 閃亮的顆粒：沒有一格能看
    k = len(strip["x"]) - int(np.median(np.nonzero(strip["marks"][cid].any(0))[0]))
    turned = {n: np.roll(v, k, 1 if v.ndim > 1 and n != "ref" else 0) if isinstance(v, np.ndarray) and n != "d" else v for n, v in strip.items() if n != "marks"}
    turned["marks"] = {cid: np.roll(strip["marks"][cid], k, 1)}
    for st in (M._stack(img, loc), (stack, out)):
        a, b = _check(st, strip, cid), _check(st, turned, cid)
        assert a["flagged"] == b["flagged"] and b["ratio"] == pytest.approx(a["ratio"], abs=0.1), (a, b)
    assert not _check((stack, out), dict(strip, white=np.ones_like(strip["white"])), cid)["flagged"]   # 沒有一段乾淨的卡邊可以比：不標


def test_o7_white_is_measured_in_the_same_unit_on_any_background_and_pasted_on_the_edge_of_the_frame():
    ref, bg = np.float32([0.1, 0.2, 0.5]), np.float32([0.45, 0.5, 0.65])
    strip_ = lambda edge: np.where((np.arange(len(glint.D)) >= edge)[:, None, None], ref, bg).astype(np.float32).repeat(200, 1)
    f = strip_(10)
    white = f.copy()
    white[10:19, 90:110] = 1.0
    ex, sep, _ = glint._excess(white)
    assert sep[100] < 0.7 and ex[100] == pytest.approx(np.linalg.norm(glint._lab(np.ones((1, 1, 3), np.float32)) - glint._lab(ref[None, None])), rel=0.1)
    mark = np.zeros((len(glint.D), 200), np.float32)
    mark[10:14] = 1.0
    at = lambda edge: np.nonzero(np.abs(glint._paste(strip_(edge), np.arange(200), mark, np.full((len(glint.D), 200, 3), 30.0, np.float32)) - strip_(edge)).sum((1, 2)) > 60)[0]
    assert np.array_equal(at(14), at(10) + 4)


# ---------------------------------------------------------------- L1、L2、L3、L6：分不出是不是反光的角

def test_l1_an_undecided_mark_lowers_the_range_like_a_faint_one():
    low = lambda r: (r["verdict"]["predicted"]["low"], merge(r)["predicted"]["low"])
    strong, faint, clean = corner(1, "glint"), corner(1, "glint", 2.5), corner(1, "clean")
    assert low(strong) == low(faint) and low(strong)[0] < low(clean)[0] == 10
    for p in (strong["verdict"]["predicted"], merge(strong)["predicted"]):
        assert p["high"] == 10 and p["grade"] is None
        assert any("正面右上角照片上看得到" in b and "可能是切邊的反光：不算確定的證據" in b for b in p["basis"]) and not any("太淡" in b for b in p["basis"])
    art = scan_(1, [nick(art_unknown=True)])
    assert low(art)[0] < 10 and any("可能是印刷：不算確定的證據" in b for b in art["verdict"]["predicted"]["basis"])
    assert low(scan_(1, [nick()]))[0] <= low(art)[0]


@pytest.mark.parametrize("make", [lambda lab: corner(1, "glint", lab=lab), lambda lab: corner(1, "glint", 2.5, lab=lab),
                                  lambda lab: scan_(1, [nick(art_unknown=True)], labels={"n1": lab} if lab else None)])
def test_l1_saying_it_is_nothing_never_lowers_the_reading(make):
    before, after = make(None), make("not")
    for a, b in ((before["verdict"], after["verdict"]), (merge(before), merge(after))):
        assert b["predicted"]["low"] >= a["predicted"]["low"] and b["predicted"]["high"] >= a["predicted"]["high"]


def test_l1_the_floor_sentence_goes_away_when_only_a_ceiling_is_given():
    r = scan_(1, [cand("w1", 62.0, 1.0, 9.0, glint_check=M.FLAG), nick("n1", 9.0)])
    r["faces"]["front"]["zones"]["corners"]["TL"]["judged_fraction"] = 0.0
    p = grade.verdict(r)["predicted"]
    assert p["ceiling"] and not any("下限" in b for b in p["basis"]) and any("可能是切邊的反光：不算確定的證據，上限不變" in b for b in p["basis"])


def test_l1_a_corner_already_worn_for_certain_is_not_counted_twice():
    two = scan_(1, [cand("a", 62.5, 0.5, 5.0, w_mm=.4, h_mm=.4), cand("b", 58.0, 1.0, 9.0, w_mm=.4, h_mm=.4, glint_check=M.FLAG)])
    one = scan_(1, [cand("a", 62.5, 0.5, 5.0, w_mm=.4, h_mm=.4)])
    assert two["verdict"]["predicted"]["text"] == one["verdict"]["predicted"]["text"]
    assert two["verdict"]["sites"] == one["verdict"]["sites"] and "另有" not in two["verdict"]["headline"]          # L10：同一個角一處
    assert merge(two)["counts"] == merge(one)["counts"] and merge(two)["predicted"]["text"] == merge(one)["predicted"]["text"]


def test_l2_two_clear_sightings_are_not_called_unclear():
    s = site(merge(corner(1, "glint"), corner(2, "glint")))
    assert s["text"] == "看到 2 次；" + grade.GLINT_TEXT
    assert site(merge(corner(1, "glint")))["text"] == grade.GLINT_TEXT                                               # P6：看幾次都一樣，不說「只有 1 次看到，還要確認」
    n = lambda k: scan_(k, [nick("n%d" % k, art_unknown=True)])
    (s,) = [s for s in merge(n(1), n(2))["sites"] if s["ids"]]
    assert s["text"] == "看到 2 次；" + grade.NICK_ART_TEXT


def test_l3_a_doubtful_second_sighting_does_not_undo_the_sharper_scan():
    """更清楚的那一次看過、沒有：只有一次真的看到時降成疑似。多一次「可能是反光」的不能把它升回確定的（不管先後）。"""
    kinds = [("clean", 40.0), ("glint", 24.0), ("plain", 24.0)]
    base = merge(corner(1, "clean", ppm=40.0), corner(2, "plain"))
    assert site(base)["status"] == "suspect"
    got = {o: site(merge(*[corner(k + 1, kinds[i][0], ppm=kinds[i][1]) for k, i in enumerate(o)]))["status"] for o in itertools.permutations(range(3)) if o.index(0) < o.index(2)}
    assert set(got.values()) == {"suspect"}, got


def test_l6_a_certain_mark_says_when_another_scan_called_it_a_reflection():
    for order in itertools.permutations(("glint", "plain", "glint")):
        s = site(merge(*[corner(k + 1, kind) for k, kind in enumerate(order)]))
        assert s["status"] == "decisive" and "其中 2 次的掃光影片在光沒照到這裡時看不到這塊白，可能是切邊的反光" in s["text"], order
    assert "反光" not in site(merge(corner(1), corner(2)))["text"]


# ---------------------------------------------------------------- L4、L5、L7、L10、O9：影子那幾段

@pytest.mark.parametrize("other,checked", [
    ({}, True), ({"coverage": {"cell_mm": 4.0, "looked": [[True] * 16] * 22}}, True),
    ({"coverage": {"cell_mm": 4.0, "looked": [[False] + [True] * 15] * 22}}, False), ({"coverage": {"cell_mm": 4.0, "looked": [[None] + [True] * 15] * 22}}, False),
    ({"swept_fraction": 0.3, "foil_fraction": 0.0}, False), ({"rejected": [doubt("d2")]}, False)])
def test_l4_another_scan_only_counts_when_its_sweep_really_looked_there(other, checked):
    a, b = scan_(1, [M._shade("s1")]), scan_(2, **other)
    (s,) = merge(a, b)["shade"]
    assert s["checked_in"] == ([b["id"]] if checked else [])
    assert s["text"].endswith("；別次掃描的掃光照到這裡，沒有看到這種影子" if checked else "那裡的壓痕當成沒有檢查") and "有檢查到" not in s["text"]
    assert merge(a, scan_(2, sweep_=False))["shade"][0]["checked_in"] == []


def test_l4_the_cell_is_the_one_under_the_mark():
    look = [[True] * 16 for _ in range(22)]
    look[20][0] = False                                                          # y 80–84、x 0–4
    q = {"coverage": {"cell_mm": 4.0, "looked": look}}
    assert merge(scan_(1, [M._shade("s1")]), scan_(2, **q))["shade"][0]["checked_in"] == []
    assert merge(scan_(1, [M._shade("s1", y=70.0)]), scan_(2, **q))["shade"][0]["checked_in"] != []


def test_l5_front_and_back_are_never_one_place():
    front, back = M._shade("s1", x=0.6, zone="edge"), dict(M._shade("b1", x=62.4, zone="edge"), where="right")
    m = merge(scan_(1, [front], [back]))
    assert [(s["face"], s["where"]) for s in m["shade"]] == [("front", "left"), ("back", "right")]
    m = merge(scan_(1, [front]), scan_(2, (), [back]))
    assert [(s["face"], len(s["scans"])) for s in m["shade"]] == [("front", 1), ("back", 1)]


def test_l7_the_black_label_check_names_the_places_no_sweep_could_check():
    un = lambda m: [c["unchecked"] for c in m["blacklabel"]["companies"]]
    rs = [scan_(k, [M._shade("s%d" % k)]) for k in (1, 2, 3)]
    m = merge(*rs)
    if not m["blacklabel"].get("companies"):
        pytest.fail("第二段沒有跑：%s" % m["blacklabel"])
    assert all(m["shade"][0]["text"] in u for u in un(m))
    assert not any("影子" in t for u in un(merge(*rs, scan_(4))) for t in u)


def test_l10_the_scan_and_the_card_count_the_same_pieces_of_shade():
    r = scan_(1, [M._shade("s1", y=80.0), M._shade("s2", y=81.5), M._shade("s3", y=20.0)])
    (t,) = [x for x in r["verdict"]["reasons"] if "影子" in x["text"]]
    assert "有 2 段" in t["text"] and len(merge(r)["shade"]) == 2 and t["ids"] == ["s1", "s2", "s3"]
    assert "有 2 段" in " ".join(r["verdict"]["notes"])


def test_o9_shade_in_the_middle_of_the_card_is_not_called_the_edge():
    c = dict(M._shade("s1", x=30.0, y=40.0), zone="surface", where="left")
    t = grade.shade_text([("front", c)])
    assert t.startswith("正面卡面有 1 段") and "卡邊" not in t + sweep.KIND_SHADE + sweep.SHADE_TEXT["moves"] and "卡邊" in sweep.SHADE_TEXT["rim"]


def test_o10_the_sweep_says_the_outermost_half_millimetre_is_not_checked():
    t = grade._sweep_did("front", face(), 0.9)
    assert "圖案上面的、最外圈 %.1f mm 的沒有檢查" % sweep.EDGE_SAFE_MM in t


def test_l11_a_corner_answered_both_ways_names_both():
    rs = [corner(1, "glint", lab="not"), corner(2, "glint", lab="faint")]
    (s,) = [s for s in merge(*rs)["sites"] if s["key"] == "front-TR"]
    assert s["status"] == "faint" and s["said_not_in"] == [rs[0]["id"]] and grade.SAID_NOT_TEXT % 1 in s["text"]


def test_l12_the_near_limit_of_the_inner_line_is_not_lost_to_rounding():
    s = lambda gap, cover=0.5: {"width_mm": 3.2, "candidates": [[round(3.2 + gap, 3), 0.0, cover]]}
    assert [blacklabel._inside(s(g)) for g in (0.13, 0.14, 0.15, 0.5, 0.51)] == [0.0, 0.14, 0.15, 0.5, 0.0]
    assert blacklabel._inside(s(0.3, 0.30)) == 0.3 and blacklabel._inside(s(0.3, 0.29)) == 0.0


# ---------------------------------------------------------------- P1、P5、P6、P7

@pytest.mark.parametrize("carried", [False, True])
def test_p1_still_there_after_cleaning_never_turns_shade_into_damage(carried):
    marks = [M._shade("s1"), nick("n1", **{"class": "unsure", "edge_unsure": True}), cand("t1", 20.0, 3.0, 5.0, where="top", zone="border", kind="speck", **{"class": "stain"})]
    r = scan_(1, () if carried else marks)
    r["compare"] = {"faces": {"front": {"items": [{"status": "still", "class": c["class"], "new": None if carried else c["id"], "carry": c if carried else None} for c in marks]}}}
    scan._cleaned(r, "front", False)
    assert r["labels"]["front"] == {"t1": "damage"} and r["compare"]["confirmed"]["front"] == ["t1"]
    assert [d["id"] for d in grade.verdict(r)["decisive"]] == ["t1"]
    assert {c["id"] for c in r["faces"]["front"]["candidates"]} == ({"t1"} if carried else {"s1", "n1", "t1"})


def test_p5_one_number_for_the_foil():
    q = {"swept_fraction": 0.3, "foil_fraction": 0.6083, "checkable_fraction": 0.119, "not_lit": []}
    assert "另外 %.0f%% 是會變色的閃膜" % (100 * q["foil_fraction"]) in sweep.seen_text(q) and "61%" in sweep.seen_text(q) and "11%" in sweep.seen_text(q)


def test_p6_the_reason_says_what_else_it_may_be():
    v = scan_(1, [cand("w1", 62.0, 1.0, 9.0, glint_check=M.FLAG), nick("n1", art_unknown=True), cand("e1", 62.9, 40.0, 5.0, where="right", zone="edge")])["verdict"]
    t = next(x["text"] for x in v["reasons"] if "疑似傷痕" in x["text"])
    assert "（可能是切邊的反光）" in t and "（可能是印刷）" in t and t.count("（可能") == 2


def test_p7_the_first_screen_sentence_leaves_the_shade_to_its_own_list():
    r = scan_(1, [M._shade("s1"), cand("w1", 62.0, 1.0, 9.0, glint_check=M.FLAG)])
    assert any("影子" in x["text"] for x in r["verdict"]["reasons"]) and "影子" not in r["verdict"]["reason"] and "疑似傷痕" in r["verdict"]["reason"]
    assert "影子" in scan_(1, [M._shade("s1")])["verdict"]["reason"]              # 只有這一個原因：照講
    r["faces"]["back"]["damage_checked"] = False                                  # 照片不足的那一條路
    v = grade.verdict(r)
    assert v["state"] == "insufficient" and "影子" not in v["reason"] and "影子" not in v["predicted"]["none_text"]


# ---------------------------------------------------------------- GEO：外框、哪一種卡、哪一種卡背

IDN = {"face": None, "name": None, "number": None, "upside_down": False, "confidence": 0.0, "back_design": None}
BACKED = [({}, False), ({"name": "Somebody"}, False), ({"number": "150/217"}, False), ({"back_design": "onepiece", "face": "back"}, False), ({"back_design": "unknown"}, False),
          ({"name": "Somebody", "number": "150/217"}, True), ({"back_design": "pokemon-ja"}, True), ({"back_design": "pokemon-en"}, True)]


@pytest.mark.parametrize("read,ok", BACKED)
def test_geo1_an_outline_only_loose_lines_found_needs_a_card_inside_it(monkeypatch, read, ok):
    img, corners, _ = M.photo("holes", "back", tilt=6.0, rot=1.0)
    monkeypatch.setattr(scan, "_identify", lambda rgb, loc: dict(IDN, **read))
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: None)
    assert scan._locate_upright(img, None)[1]["loose_only"] is False                    # 照平常的路找得到的：不看認不認得出來
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([], []))
    if ok:
        loc = scan._locate_upright(img, None)[1]
        assert loc["loose_only"] is True and M.corner_err_mm(loc, corners) < 0.1
    else:
        with pytest.raises(ValueError, match="找不到卡片"):
            scan._locate_upright(img, None)


def test_geo1_a_second_photo_found_only_that_way_is_not_used(monkeypatch):
    img, _, _ = M.photo("holes", "back", tilt=6.0, rot=1.0)
    monkeypatch.setattr(scan, "_open", lambda p: (img, None))
    monkeypatch.setattr(scan.damage, "_turned", lambda *a: False)
    first = card.locate(img)
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([], []))
    second, why = scan._second_still("x", img, first)
    assert second is None and "找不到卡片" in why


T = M._t


def _is(i, *want):
    assert (i["face"], i["game"], i["back_design"]) == want, i


@pytest.mark.parametrize("turned", [False, True])
def test_geo2_only_the_words_one_piece_make_a_one_piece_back(monkeypatch, turned):
    f = lambda ls: M._flip(ls) if turned else ls
    i = M._identify(monkeypatch, f(M.EN + [T("Pokemon Trading Card Game", 20, 86, 20, 1)]))
    _is(i, "front", "pokemon-en", None)
    assert (i["name"], i["number"], i["upside_down"]) == ("Sylveon", "150/217", turned)
    i = M._identify(monkeypatch, f(M.EN + [T("ONE PIECE", 20, 40, 20, 3)]))                     # 讀得到編號的是正面，上面印了什麼都一樣
    _is(i, "front", "pokemon-en", None)
    for other in ("DRAGON BALL SUPER", "DIGIMON", "Yu-Gi-Oh"):
        i = M._identify(monkeypatch, f([T(other, 10, 40, 45, 8), T("CARD GAME", 20, 50, 25, 4)]))
        _is(i, None, None, None)
        assert i["upside_down"] is turned                                                       # 方向照樣看得出來


@pytest.mark.parametrize("low,number,game", [("OP13-O12 L", None, "ja"), ("46986414", None, "ja"), ("E 123/184 CSR", "123/184", "pokemon-ja")])
def test_geo3_a_japanese_card_without_a_pokemon_number_is_not_called_pokemon(monkeypatch, low, number, game):
    ja = [T("ブラックマジシャン", 5, 4, 45, 5), T("このカードはしょうかんできないモンスターである", 5, 65, 50), T(low, 3, 84), T("a" * 30, 5, 50)]
    i = M._identify(monkeypatch, ja, ja)
    assert (i["game"], i["number"]) == (game, number) and reference.other_game(i)
    ident = scan.card_identity({"name": i["name"], "number": number, "game": game}, {"verified": False, "lookup": "skipped"}, number)
    assert ident["unknown_why"] == "game"


def test_geo3_no_official_picture_note_does_not_name_a_game(monkeypatch):
    monkeypatch.setattr(reference, "identify", lambda rgb, loc: dict(IDN, face="front", name="ブラック", game="ja"))
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc, c={"img": None}: c)
    assert reference.compare(None, None)["notes"] == ["沒有可以比的參考：這張日文卡的資料庫還沒有接上，沒有官方圖"]


BLUE = (0.1, 0.2, 0.5)


def _blue(red_up=None):
    img = np.full((1760, 1260, 3), BLUE, np.float32)
    return img if red_up is None else M._ball(img, red_up)


@pytest.mark.parametrize("turned", [False, True])
def test_geo5_without_the_back_model_the_words_are_still_read(monkeypatch, turned):
    monkeypatch.setattr(reference, "back_model", lambda: None)
    real = M._identify

    def go(lines, img):
        monkeypatch.setattr(reference, "_memo", lambda rgb, loc: {"img": img})
        monkeypatch.setattr(reference, "_ocr", lambda img, languages=None: [dict(t) for t in lines])
        return reference.identify(None, None)
    words = [T("ONE PIECE", 9.7, 60, 44, 7.8), T("CARD GAME", 19, 69, 26, 3.3)]
    i = go(M._flip(words) if turned else words, _blue(red_up=turned))                          # 球的位置剛好相反：照字，不照顏色
    _is(i, "back", "onepiece", "onepiece")
    assert i["upside_down"] is turned
    logos = [T("PoKsal", 7, 9, 49, 16.6, conf=0.3)]
    i = go(logos, _blue(red_up=not turned))
    _is(i, "back", None, "unknown")
    assert i["upside_down"] is turned
    i = go([], _blue(red_up=False))                                                             # 沒有商標：不拿那兩塊顏色當球
    _is(i, "back", None, "unknown")
    assert i["upside_down"] is False
    i = go(M._flip(M.EN) if turned else M.EN, _blue())                                          # 藍邊的正面
    _is(i, "front", "pokemon-en", None)


def test_geo10_two_opposed_logos_without_a_clear_ball_keep_the_photo(monkeypatch):
    logos = [T("PoKsal", 7, 9, 49, 16.6, conf=0.3), T("POKeNON", 6, 62, 52, 18.7, reads=-1)]
    for img in (_blue(), np.where(np.arange(1760)[:, None, None] < 880, np.float32(BLUE), np.float32((0.1, 0.25, 0.5))).repeat(1260, 1).astype(np.float32),
                np.full((1760, 1260, 3), (0.7, 0.1, 0.1), np.float32)):
        assert M._identify(monkeypatch, logos, img=img)["upside_down"] is False
    assert M._identify(monkeypatch, logos, img=_blue(red_up=False))["upside_down"] is True


def test_geo12_an_id_is_not_cut_out_of_a_longer_word():
    get = lambda text: (reference._parse_onepiece([T(text, 46, 83)]) or (None,) * 5)[1:5:3]
    assert [get(t) for t in ("TOP10-100", "LAST01-001", "STEP-001", "SPOP13-012B", "SP OP13-012 R", "R OP13-012")] == [
        (None, None), (None, None), (None, None), ("OP13-012", "SP"), ("OP13-012", "SP"), ("OP13-012", None)]


def test_geo6_no_request_leaves_for_other_games(monkeypatch):
    asked = []
    monkeypatch.setattr(reference, "_http", lambda url: asked.append(url) or b"[]")
    monkeypatch.setattr(reference, "ONLINE", True)
    for k, game in enumerate(("onepiece", "pokemon-ja", "ja")):
        monkeypatch.setattr(reference, "_memo", lambda rgb, loc, c={"img": None}: c)
        monkeypatch.setattr(reference, "_missed", set())
        out = reference.official(None, None, {"face": "front", "name": "Somebody", "number": "OP99-12%d" % k, "set_hint": "OP99", "game": game})
        assert asked == [] and out["lookup"] == "skipped" and out["verified"] is False
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc, c={"img": None}: c)
    try:                                                                                        # 對照：英文的真的會去問
        reference.official(None, None, {"face": "front", "name": "Somebody", "number": "150/217", "set_hint": "ASC", "game": "pokemon-en"})
    except Exception:
        pass
    assert asked


@pytest.mark.parametrize("read,unknown", [({"name": "MAGIC"}, True), ({"name": "Somebody", "number": "150/217"}, False)])
def test_geo8_a_name_alone_in_the_back_slot_is_not_a_front(tmp_path, monkeypatch, read, unknown):
    asked = []
    monkeypatch.setattr(scan.reference, "official", lambda *a: asked.append(1) or None)
    d, added, _ = M._analyse(monkeypatch, tmp_path, dict({"face": "front", "back_design": None}, **read))
    assert any("看起來是正面" in w for w in d["warnings"]) is not unknown and bool(asked) is not unknown and not added
    assert d["identify"]["back_design"] == ("unknown" if unknown else None) and d["identify"]["face"] == (None if unknown else "front")
    assert (d["reference"]["notes"] == [scan.UNKNOWN_BACK_TEXT]) is unknown
    if unknown:
        assert d["identify"]["name"] is None


def test_geo4_loose_lines_only_replace_a_result_they_clearly_beat(monkeypatch):
    """換過去的條件一條一條改壞：邊不清楚、寬高比差 3%、比現在的小、現在的在評級盒裡、只好不到 1 個百分點，都不換。"""
    img, corners, t = M.photo("holes", "back", tilt=6.0, rot=1.0)
    q = M.mm_to_px(corners, [[0, 0], [63 - t["r"], 0], [63 - t["r"], 88], [0, 88]])
    now = card.fit_outer_edges(img, q, (0.6, 0.4))
    good = card.fit_outer_edges(img, corners)
    fits = {}
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([("x", "now")], [M.mm_to_px(corners, [[-9, -9], [72, -9], [72, 97], [-9, 97]])]))
    monkeypatch.setattr(card, "_fit_checked", lambda rgb, quad, s, f: fits[quad])
    monkeypatch.setattr(card, "_ring_uniform", lambda rgb, fit: True)
    monkeypatch.setattr(card, "_slab_card_inside", lambda *a: None)
    monkeypatch.setattr(slab, "card_rects", lambda rgb, merge=slab.MERGE_PX: ["loose"])
    in_slab = []
    monkeypatch.setattr(card, "_in_slab", lambda rgb, quad: bool(in_slab))

    def took(loose, current=now):
        fits.update(now=current, loose=loose)
        loc = card.locate(img)
        assert loc["loose_only"] is False
        return loc["method"] == "lines", loc
    ok, loc = took(good)
    assert ok and loc["silhouette_ratio"] is None                                  # 遮罩連手一起抓的剪影不拿來比
    weak = (good[0], {s: dict(v, contrast=v["contrast"] * (0.01 if s == "left" else 1.0)) for s, v in good[1].items()}, good[2])
    assert not took(weak)[0]
    wide = lambda w: (M.mm_to_px(corners, [[0, 0], [w, 0], [w, 88], [0, 88]]), good[1], good[2])
    assert not took(wide(63 * 1.03))[0] and not took(now, now)[0]
    small = (M.mm_to_px(corners, [[8, 11], [55, 11], [55, 77], [8, 77]]), good[1], good[2])
    assert not took(small)[0]
    assert not took(wide(63 * 1.018), wide(63 * 0.98))[0] and took(wide(63.0), wide(63 * 0.98))[0]
    in_slab.append(1)
    assert not took(good)[0]


def test_geo9_the_loose_merge_is_the_measured_one_and_the_slab_search_keeps_its_own(monkeypatch):
    assert (slab.MERGE_PX, slab.MERGE_LOOSE_PX) == (2.0, 6.0)
    asked, real = set(), slab._rects_at
    monkeypatch.setattr(slab, "_rects_at", lambda seg, ang, theta, merge=slab.MERGE_PX: asked.add((round(theta) // 45, merge)) or real(seg, ang, theta, merge))
    slab.card_rects(M.photo("holes", "back", tilt=6.0, rot=1.0)[0], slab.MERGE_LOOSE_PX)
    assert len(asked) == 2 and {m for _, m in asked} == {slab.MERGE_LOOSE_PX}                   # 直的、橫的兩個方向都用鬆的


def test_geo7_only_an_edge_nick_is_doubted_when_the_side_is(monkeypatch):
    """外緣不確定的那一邊：小缺口改列分不出來；同一個角磨白照樣是傷。角上的小缺口看它兩邊。"""
    img, loc = M.make(wear=("BR", 1.2))
    moved = dict(loc, edges=dict(loc["edges"], bottom=dict(loc["edges"]["bottom"], shadow_unsure_mm=1.0)))
    (c,) = [c for c in damage.detect(img, moved)["candidates"] if c["where"] == "BR"]
    assert (c["kind"], c["class"]) == ("whitening", "damage") and grade._decisive(c, None) == "corner"
    real = damage._ring_whitening
    corner_nick = {"zone": "corner", "where": "BR", "kind": "edge nick", "x_mm": 61.5, "y_mm": 87.0, "w_mm": .3, "h_mm": .3, "size_mm": .3, "score": 6.0, "glare": False, "print_expected": 0.0}

    def ring(*a):
        (r, *_), stats = real(*a)
        return [dict(r, **corner_nick)], stats
    monkeypatch.setattr(damage, "_ring_whitening", ring)
    for side, cls in (("top", "damage"), ("bottom", "unsure"), ("right", "unsure")):
        moved = dict(loc, edges=dict(loc["edges"], **{side: dict(loc["edges"][side], shadow_unsure_mm=1.0)}))
        res = damage.detect(img, moved)
        got = [c["class"] for c in res["candidates"] + res["stains"] if c["where"] == "BR" and c["kind"] == "edge nick"]
        assert got == [cls], side


def test_geo7_an_unknown_back_never_reaches_the_back_model(tmp_path, monkeypatch):
    d, added, _ = M._analyse(monkeypatch, tmp_path, {"face": "back", "back_design": "unknown"})
    assert added == [] and d["back_model"]["added"] is False and "認不出是哪一種" in d["back_model"]["why"]


@pytest.mark.parametrize("full_art,source,unknown", [(True, None, True), (True, "official", False), (False, None, False)])
def test_geo7_a_nick_is_only_a_suspect_on_full_art_without_a_picture(tmp_path, monkeypatch, full_art, source, unknown):
    nick_, wear, real = nick(), cand("w1", 62.0, 1.0, 9.0), damage.detect

    def detect(rgb, loc, face=None, strip=None):
        out = real(rgb, loc, face, strip=strip)
        out["candidates"], out["summary"]["full_art"] = [dict(nick_), dict(wear)], full_art
        return out
    monkeypatch.setattr(scan.damage, "detect", detect)
    M._analyse(monkeypatch, tmp_path, {"face": "back", "back_design": "onepiece"})
    ref = {"source": source, "name": None} if source else None
    monkeypatch.setattr(scan.reference, "compare", lambda *a, **k: {"reference": ref, "align": None, "candidates": [], "unjudged": [], "zones": [], "notes": []})
    p = next(tmp_path.glob("*/upload/back.jpg"))
    d = scan.analyse_face(p, "back", None, p.parent.parent)
    got = {c["id"]: c for c in d["candidates"]}
    assert bool(got["n1"].get("art_unknown")) is unknown and "art_unknown" not in got["w1"]
    assert grade._decisive(got["n1"], None) == (None if unknown else "nick") and grade._decisive(got["w1"], None) == "corner"


@pytest.mark.parametrize("idn,game,mark", [({"name": "孫", "number": "OP13-012", "game": "onepiece", "mark": "SP"}, "onepiece", "SP"), ({"name": "Somebody", "number": "150/217", "game": "pokemon-en"}, "pokemon-en", None)])
def test_geo7_the_scan_and_its_summary_carry_the_game_and_the_mark(tmp_path, monkeypatch, idn, game, mark):
    monkeypatch.setattr(scan.store, "ROOT", tmp_path)
    sid = scan.store.new_id()
    for f in ("front", "back"):
        (scan.store.path(sid) / "upload" / (f + ".jpg")).write_bytes(b"x")
    monkeypatch.setattr(scan, "analyse_face", lambda photo, f, *a, **k: dict(face(), identify=dict(IDN, face=f, confidence=0.9, **(idn if f == "front" else {}))))
    r = scan.run(sid)
    assert (r["card"]["game"], r["card"]["mark"]) == (game, mark)
    m = cards.summarize(sid, r)
    assert (m["game"], m["mark"]) == (game, mark)


# ---------------------------------------------------------------- O6、O8：接起來

def test_o6_the_sweep_checks_the_photo_corner_against_the_video(monkeypatch):
    """照片上有白、影片的每一格都沒有：sweep.analyse 自己把它標出來。scan 把帶子傳進去。"""
    import test_sweep as S
    rng = np.random.default_rng(5)
    clean = S.make_card(rng)
    worn = clean.copy()
    yy, xx = np.mgrid[:worn.shape[0], :worn.shape[1]] / sweep.PPM - sweep.MARGIN_MM
    depth = np.minimum.reduce([xx, yy, 63 - xx, 88 - yy])
    worn[(depth >= 0) & (depth < 0.35) & (np.hypot(xx - 62, yy - 87) < 1.5)] = (235, 235, 230)
    flat = lambda c: S.render_sweep(c, np.zeros((S.H, S.W), np.float32), [(-200.0, -200.0)], rng, grain=0.0)[0]
    photo, corners = S.to_camera(flat(worn), np.random.default_rng(1), size=(2300, 1700), ppm=24.0, tilt=0.0)
    rgb = photo.astype(np.float32) / 255
    loc = card.locate(rgb)
    strip = {}
    res = damage.detect(rgb, loc, strip=strip)
    cid = next(c["id"] for c in res["candidates"] if c["where"] == "BR" and c["kind"] == "whitening")
    frames = [S.to_camera(f, rng)[0] for f in S.render_sweep(clean, np.zeros((S.H, S.W), np.float32), S.sweep_path(56), rng)]
    seen, real = [], sweep.analyse
    monkeypatch.setattr(sweep, "analyse", lambda path, reference=None, face=None, strip=None: seen.append(strip) or real(frames, reference, face, strip))
    out, sw = scan._sweep("x.mov", rgb, loc, "back", strip)
    assert seen[0] is strip and sw["glint"][cid]["flagged"] is True, sw["glint"]
    assert real(frames, {"image": photo, "corners": loc["corners"]}, "back")["glint"] == {}


@pytest.mark.parametrize("shade", ["rim", "moves", None])
def test_o6_a_candidate_that_looks_like_shade_is_listed_as_not_checked(monkeypatch, shade):
    import test_sweep as S
    rng = np.random.default_rng(5)
    card_ = S.make_card(rng)
    frames = S.render_sweep(card_, S.scratch(30.0, 1.5, 5.0, 8.0, 10.0), S.sweep_path(12), rng)
    monkeypatch.setattr(sweep, "_rim_share", lambda *a: 1.0 if shade == "rim" else 0.0)
    monkeypatch.setattr(sweep, "_moves", lambda *a: 1.0 if shade == "moves" else 0.0)
    j = S.detect(frames, card_)
    assert bool(S.hit(j["candidates"], 30.0, 1.5, 1.0)) is (shade is None)
    dark = [c for c in j["stains"] if c["kind"] == sweep.KIND_SHADE]
    assert bool(dark) is bool(shade) and all(c["class"] == "unsure" and c["class_text"] == sweep.SHADE_TEXT[shade] for c in dark)
    if shade:
        assert S.hit(dark, 30.0, 1.5, 1.0)
        photo, corners = S.to_camera(S.render_sweep(card_, np.zeros((S.H, S.W), np.float32), [(-200.0, -200.0)], rng, grain=0.0)[0], np.random.default_rng(1), size=(2300, 1700), ppm=24.0, tilt=0.0)
        res = sweep.analyse([S.to_camera(f, rng)[0] for f in frames], {"image": photo, "corners": corners}, "back")
        got = [c["id"] for c in res["stains"] if c["kind"] == sweep.KIND_SHADE]
        assert got and not set(got) & set(res["quality"]["doubtful"])


def test_o8_a_mark_along_the_top_is_measured_the_same_way():
    p, f, o = M._ridge(np.linspace(0.4, 2.9, 24))
    turn = lambda a: a.transpose(0, 2, 1)
    lying = M.SLICE[::-1]
    assert sweep._moves(lying, turn(p), turn(f), turn(o)) == pytest.approx(sweep._moves(M.SLICE, p, f, o)) and sweep._moves(lying, turn(p), turn(f), turn(o)) > sweep.MOVE_MM
    h, w = sweep._size()[::-1]
    mask, z = np.zeros((h, w), bool), np.zeros((h, w), np.float32)
    mask[24:-24, 24:-24] = True
    z[24:26, :] = 9
    assert sweep._rim_share((slice(24, 40), slice(200, 360)), np.ones((16, 160), bool), z, mask) == 1.0


def test_o8_only_frames_that_show_a_line_say_where_it_is():
    assert sweep.MOVE_FRAMES == 6
    p, f, o = M._ridge([1.6] * 24)
    flat = p.copy()
    flat[12:] = np.random.default_rng(0).uniform(0.5, 0.6, flat[12:].shape)              # 一半的格看不出線：不拿雜訊的最大值當位置
    assert sweep._moves(M.SLICE, flat, f, o) < 0.1
    blocked, q = p.copy(), o.copy()                                                    # 被擋住的地方比線還亮：不看那裡
    blocked[12:, :, :int((0.9 + sweep.MARGIN_MM) * sweep.PPM / sweep.QUARTER)] = 9.0
    q[12:, :, :int((0.9 + sweep.MARGIN_MM) * sweep.PPM / sweep.QUARTER)] = True
    assert sweep._moves(M.SLICE, blocked, f, q) < 0.1
    a, _, _ = M._ridge(np.linspace(0.4, 2.9, 24))                                      # 八段裡一段在動：取中位數，不是最大的
    one = p.copy()
    one[:, 64:68] = a[:, 64:68]
    assert sweep._moves(M.SLICE, one, f, o) < 0.1


def test_o8_a_dent_and_a_piece_of_shade_at_one_place_stay_two_items():
    s, d = dict(M._shade("s1"), sources=["sweep"]), dict(dent("c1"), **{"class": "unsure"})
    d["kind"] = sweep.KIND_UNSURE
    assert {c["id"] for c in grade.merge([[s], [d]])} == {"s1", "c1"}


# ---------------------------------------------------------------- GEO-7：讀字的那幾個界

def test_geo7_what_counts_as_a_logo_an_id_and_a_name(monkeypatch):
    img = M._ball(np.full((1760, 1260, 3), (0.75, 0.6, 0.2), np.float32), False)
    flat = [T("BIG WORDS", 6, 10, 50, 8, conf=0.9)]                                            # 一般的大字高 8 mm：不是商標，不看球
    assert M._identify(monkeypatch, flat, img=img)["upside_down"] is False
    grey = M._ball(np.full((1760, 1260, 3), 0.5, np.float32), False)                           # 只讀到一個方向的商標、又不是卡背的邊框色：不看球
    assert M._identify(monkeypatch, [T("PoKsal", 7, 9, 49, 16.6, conf=0.3)], img=grey)["upside_down"] is False
    kana = [T("カ" * 12, 5, 50), T("E 123/184 CSR", 8, 82.7)]                                  # 12 個假名就是日文卡
    assert M._identify(monkeypatch, [T("E 123/184 CSR", 8, 82.7)], kana)["game"] == "pokemon-ja"
    lines = [T("SOMEBODY ELSE", 19, 77, 25, 3.6), T("mention of OP13-012 in the text", 5, 55, 40), T("STRAY TITLE", 5, 45, 50, 9)]
    assert reference._parse_onepiece(lines) is None                                             # 編號只看下緣（78 mm 以下）
    for y in (79.0, 84.0):
        assert reference._parse_onepiece(lines + [T("OP99-123", 46, y, 11, 1.7)])[:2] == ("SOMEBODY ELSE", "OP99-123")   # 名字只看 70–82 mm 那一條，不是最大的字


def test_geo7_a_number_with_a_clear_slash_is_read_first(monkeypatch):
    f = lambda *ts: reference._parse_front([T(t, 8, 83 + i) for i, t in enumerate(ts)])[1]
    assert f("2341184", "150/217") == "150/217"


def test_geo7_the_back_model_is_never_started_or_continued_without_its_files(tmp_path, monkeypatch):
    img, loc = M.make()
    asked = []
    monkeypatch.setattr(reference, "_save_model", lambda *a: asked.append(a))
    monkeypatch.setattr(reference, "_align", lambda *a, **k: pytest.fail("沒有檔案還拿來對"))
    for model, meta in ((None, [{"hash": "x", "card": "a"}]), ({"target": 0}, [])):
        monkeypatch.setattr(reference, "back_model", lambda m=model: m)
        monkeypatch.setattr(reference, "_load_samples", lambda m=meta: ({}, m))
        assert reference.update_back_model(img, loc, "made-up")["added"] is False
    assert not asked


@pytest.mark.parametrize("idn,text", [({"face": "back", "back_design": "onepiece", "game": "onepiece"}, "back"), ({"face": "back", "back_design": "pokemon-ja", "game": "pokemon-ja"}, "back"),
                                      ({"face": "front", "name": "Somebody", "number": "OP99-123", "game": "onepiece"}, "game")])
def test_geo7_other_backs_and_games_are_never_compared_with_an_english_picture(monkeypatch, idn, text):
    monkeypatch.setattr(reference, "identify", lambda rgb, loc: dict(IDN, **idn))
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc, c={"img": _blue()}: c)
    monkeypatch.setattr(reference, "_ref_of", lambda e: pytest.fail("拿了英文的圖"))
    monkeypatch.setattr(reference, "reference_for", lambda *a: pytest.fail("查了英文的資料"))
    (note,) = reference.compare(None, None)["notes"]
    assert (note == reference.BACK_NO_REF_TEXT) is (text == "back") and ("海賊王卡" in note) is (text == "game")


# ---------------------------------------------------------------- L8：摘要、整張卡

def _status(cands_, labels=None, **zone):
    r = scan_(1, cands_, labels=labels)
    r["faces"]["front"]["zones"]["corners"]["TR"].update(zone)
    r["verdict"] = grade.verdict(r)
    return cards._corner_status(r, False)["front"]["TR"]


def test_l8_the_scan_summary_of_one_corner():
    sure, glare = cand("a", 62.5, 0.5, 5.0, w_mm=.3, h_mm=.3), cand("b", 58.0, 1.0, 9.0, w_mm=.3, h_mm=.3, glint_check=M.FLAG)
    for pair, score in (((sure, glare), 5.0), ((glare, sure), 5.0), ((dict(sure, score=9.5), dict(glare, score=6.0)), 9.5)):
        s = _status(pair)
        assert (s["k"], s["score"]) == ("dmg", score), s                                          # 有一個確定的：照確定的，不管可能是反光的那個分數多高
    art = cand("n", 62.0, 1.0, 9.0, art_unknown=True)
    assert _status([art])["why"] == "art" and _status([glare])["why"] == "glint"
    n = cand("n", 62.0, 1.0, 9.0, kind="edge nick")
    assert _status([n], {"n": "not"}) == {"k": "excluded", "by": "not"}                               # 小缺口按了「不是」：也講是你說的
    assert _status([sure], {"a": "not"}, judged_fraction=0.0)["k"] == "unk"                     # 沒檢查到的角按了「不是」：還是沒檢查
    assert _status([dict(sure, kind="crease")], {"a": "not"}) == {"k": "ok"}                    # 角上的摺痕不是磨白


def test_l8_a_crease_you_said_no_to_is_not_a_corner_measurement():
    rs = [scan_(k, [cand("a", 61.0, 3.0, 5.0, kind="crease")], labels={"a": "not"}) for k in (1, 2)]
    assert site(merge(*rs)).get("said_not_in") == []


def test_l8_a_face_with_one_reading_counts_on_both_sides_of_the_split():
    a, b = scan_(1), scan_(2)
    for r, front in ((a, Q.T.cen_w(left=Q.T.share_w(58.0))), (b, {"ok": False})):               # 正面只有一次的讀數（最多 PSA 9）、背面兩次都正
        r["faces"]["front"]["centering"], r["faces"]["back"]["centering"] = front, Q.T.cen_w(left=Q.T.share_w(50.0))
    m = merge(a, b)
    assert m["centring"]["psa_text"] and m["centring"]["split_text"] is None                     # 兩邊都算正面那一次，不會自己變成「不一樣」


def test_l8_a_corner_said_no_twice_in_one_scan_is_listed_once():
    rs = [scan_(k, [cand("a", 62.0, 1.0, 5.0)], labels={"a": "not", "corner:TR": "not"}) for k in (1, 2)]
    for r in rs:
        r["faces"]["front"]["zones"]["corners"]["TR"]["judged_fraction"] = 0.0
    s = site(merge(*rs))
    assert s["said_not_in"] == [r["id"] for r in rs] and s["not_seen_in"] == [] and s.get("owner_not_in", []) == []


# ---------------------------------------------------------------- P4：頁面

RUN = """
const auto = async (f) => { for (let i = 0; i < 300; i++) { try { return await f(); } catch (e) { const m = /^([\\w$]+) is not defined/.exec(e.message); if (!m) throw e; globalThis[m[1]] = () => null; } } };
"""
W, TB = Q.W, Q.T


def js(names, body, stubs):
    return W.run_async(names, RUN[1:] + body, stubs)


def _dump(*rs):
    import json
    return ", ".join(json.dumps(r, ensure_ascii=False, default=str) for r in rs)


@W.needs_node
def test_p4_the_sheet_says_why_a_mark_is_undecided_and_shade_offers_no_print_help():
    gl, sh_ = Q._undecided(1, "glint"), Q._shade(1)
    gl["faces"]["front"]["candidates"][0].update(class_text=grade.GLINT_TEXT, w_mm=1.0, h_mm=1.0)
    sh_["faces"]["front"]["candidates"][0].update(class_text=sweep.SHADE_TEXT["rim"], w_mm=1.0, h_mm=1.0)
    for r in (gl, sh_):
        r["verdict"].setdefault("prints", [])
    a, b = js(W.SHEET_NAMES, """return [%s].map((r) => { S.r = r; S.face = 'front'; openSheet({face: 'front', id: 'w1'}); return {t: txt(sh), help: find(sh, (x) => /pick-help/.test(cls(x))).length}; });""" % _dump(gl, sh_), W.SHEET_STUBS)
    assert grade.GLINT_TEXT in a["t"] and a["help"] >= 1 and b["help"] == 0 and sweep.SHADE_TEXT["rim"] in b["t"]


@W.needs_node
def test_p4_the_damage_section_counts_undecided_marks_apart():
    r = Q._undecided(1, "glint")
    stubs = W.GRADED_STUBS.replace("const cand = () => null, findRow = () => null, ", "const cand = (r, f, id) => r.faces[f].candidates.find((c) => c.id === id), findRow = (r, f, c) => h('button', {class: 'frow'}, c.id), ")
    assert stubs != W.GRADED_STUBS
    sh_ = Q._shade(1)
    sh_["faces"]["front"]["located"] = True
    a, lim, text = js(W.GRADED_NAMES + ["SHADE_RE"], "return auto(() => [txt({kids: [listSections(%s)].flat(4)}), (() => { const s = limitsSection(%s); return find(s, (x) => (x.attrs || {}).id === 'sec-shade').map(txt); })(), txt(limitsSection(%s))]);" % (_dump(r), _dump(sh_), _dump(sh_)), stubs)
    assert "影子或反光" in text and "反光或閃膜擋住的地方不是永遠看不到" not in text                      # 影子不是反光擋住：拖光也看不到
    assert "0 明顯・1 可能不是傷・0 很弱" in a and lim == ["w1"]


@W.needs_node
def test_p4_a_corner_with_a_sure_mark_and_a_glint_stays_red_and_the_strip_counts_glints():
    both = scan_(1, [cand("a", 62.5, 0.5, 5.0, w_mm=.3, h_mm=.3), cand("b", 58.0, 1.0, 9.0, w_mm=.3, h_mm=.3, glint_check=M.FLAG)])
    only = Q._undecided(1, "glint")
    out = js(W.R12_SCAN_NAMES, """return [%s].map((r) => { const s = cornerStatus(r.faces.front, r, 'front').TR; return {k: s.k, undec: s.undec, head: txt(find(cornerStrip(r, 'front'), (x) => cls(x) === 'cs-head')[0])}; });""" % _dump(both, only), W.R12_SCAN_STUBS)
    assert (out[0]["k"], out[0]["undec"]) == ("dmg", None) and "可能是反光" not in out[0]["head"]
    assert out[1]["k"] == "weak" and "1 個角可能是反光（還沒確認）" in out[1]["head"]


@W.needs_node
def test_p4_an_old_result_with_a_strong_mark_next_to_a_glint_is_not_undecided():
    """舊的結果沒有「確定的」那份清單：同一格另外有一個分數夠高、沒有疑問的，照樣是紅的。"""
    c = lambda score, **m: dict({"class": "damage", "zone": "corner", "where": "TR", "score": score}, **m)
    d = {"candidates": [c(9.0, glint_check=M.FLAG), c(5.0)]}
    out = js(["zoneUndec"], "const labOf = () => null; return [%s].map((d) => zoneUndec(d, 'corner', 'TR', null, 'front'));" % _dump(d, {"candidates": d["candidates"][:1]}), "const STRONG = 3;\n")
    assert out == [None, "glint"]


@W.needs_node
def test_p4_the_tour_does_not_call_shade_a_suspect():
    gl, sh_ = Q._undecided(1, "glint"), Q._shade(1)
    stubs = W.R12_SCAN_STUBS + "const UI = {}; const tourBar = () => new Proxy(UI, {get: (o, k) => o[k] || (o[k] = Object.assign(h('i', {}), {children: []}))});\n"
    body = "globalThis.numText = (t) => t; return auto(() => [%s].map((r) => { const c = r.faces.front.candidates[0]; S.r = r; S.ex = null; S.tour = {i: 0, stops: [{kind: 'mark', face: 'front', id: c.id, c}], more: 0}; try { renderTour(); } catch (e) { if (/is not defined/.test(e.message)) throw e; UI.err = h('i', {}, e.message); } return Object.values(UI).map(txt).join('|'); }));" % _dump(gl, sh_)
    a, b = js(["renderTour", "candGlyph", "isStrong"] + W.R12_SCAN_NAMES, body, stubs)
    assert "疑似" in a and "可能是反光，還沒確認" in a and "疑似" not in b and "這一段的壓痕沒有檢查" in b, (a, b)


CARD_PAGE = Q.CARD_HEAD + "const txts = (n) => txt({kids: [n].flat(6)});\n"


@W.needs_node
def test_p4_the_card_drawer_says_per_scan_what_shade_and_a_no_mean():
    r1, r2, r3 = Q._shade(1), Q._clean_scan("weak", 2), Q._clean_scan("weak", 3)
    r3["faces"]["front"]["sweep"] = None
    m = merge(r1, r2, r3)
    m["shade"][0]["checked_in"] = [r2["id"]]
    alone = copy.deepcopy(m)
    alone["shade"][0]["checked_in"] = []
    _, no = Q._corner("decisive", 2)
    body = CARD_PAGE + """const [m, alone, no] = [%s], card = (m) => { const c = mk(m); c.scan_list.forEach((x) => { x.faces = ['front', 'back']; }); return c; };
      const s = no.sites.find((x) => x.key === 'front-TR');
      return {two: (await drawerOut(card(m), shadeSites(m)[0])).text, seen2: seenLine(card(m), shadeSites(m)[0]), seen1: seenLine(card(alone), shadeSites(alone)[0]), no: (await drawerOut(card(no), s)).text};""" % _dump(m, alone, no)
    o = js(["shadeSites", "seenLine"] + Q.NAMES, body, Q.MK)
    assert "壓痕沒有檢查" in o["two"] and "沒有看到這種影子" in o["two"] and "沒有檢查到" in o["two"] and "看到了" not in o["two"], o["two"]
    assert "別次沒有看到這種影子" in o["seen2"] and "別次" not in o["seen1"] and "你按了「不是」" in o["no"] and "看過，沒有" in o["no"]
    assert not any(w in o["no"] for w in ("看到了", "這次沒看清楚"))                             # 按了「不是」的那兩次：寫你按的，不寫沒看清楚


@W.needs_node
def test_p4_shade_is_drawn_as_unchecked_on_the_card_and_the_comparison_names_the_reason():
    m = merge(Q._shade(1))
    c = {"id": "c", "merged": m, "scan_list": [{"id": "a", "created": "1", "usable": True, "faces": ["front"], "corners": {"front": {"TR": {"k": "weak", "why": "glint", "score": 9.0}, "TL": {"k": "weak", "score": 2.0}}}},
                                               {"id": "b", "created": "2", "usable": True, "faces": ["front"], "corners": {"front": {"TR": {"k": "ok"}, "TL": {"k": "ok"}}}}]}
    body = CARD_PAGE + "Object.assign(globalThis, {V: {wipeFace: 'front'}, clamp: (v, a, b) => Math.min(b, Math.max(a, v)), W_MM: 63, H_MM: 88, VB_W: 65, VB_H: 90}); const c = %s; return auto(() => [marksLayer(c, 'front').kids.map(cls), txts(wipeBox(c, c.scan_list))]);" % _dump(c)
    marks, wipe = js(["marksLayer", "wipeBox", "shadeSites"] + Q.NAMES, body, Q.MK)
    assert "mk-unseen" in marks and "mk-shade" not in marks and "可能是反光 9" in wipe and "可能是反光 2" not in wipe, (marks, wipe)


@W.needs_node
def test_p4_the_split_reading_is_said_beside_the_grade_and_in_the_why_drawer():
    m = Q._merged([Q.W5[58], Q.W5[58], Q.W5[53]], (0, 0, 0), (24, 26, 40))
    body = CARD_PAGE + """const m = %s, c = Object.assign(mk(m), {why: [], estimate: {}, name: 'x'}); let OUT = [];
      globalThis.V = {face: 'front'}; globalThis.S = {}; globalThis.scansOf = (c) => c.scan_list; globalThis.numText = (t) => t;
      globalThis.openDrawer = (k, ...kids) => { OUT = kids; }; globalThis.put = (el, ...kids) => { OUT = OUT.concat(kids); }; globalThis.document = {querySelector: () => h('div', {}), body: h('div', {})};
      globalThis.mergedCounts = () => ({}); globalThis.siteGroups = () => ({fold: []}); globalThis.faceSure = () => ({}); globalThis.phraseOf = () => '';
      const see = async (f) => { OUT = []; let why = ''; try { await auto(f); } catch (e) { why = e.message; } return [txts(OUT), why]; };
      return [await see(() => whyDrawer(c)), await see(() => drawPreview(c))];""" % _dump(m)
    why, pv = js(["whyDrawer", "drawPreview"], body, "")
    assert m["centring"]["split_text"] and m["centring"]["split_text"] in why[0], why
    assert m["centring"]["split_text"] in pv[0], pv


@W.needs_node
def test_p4_an_english_card_has_no_row_for_the_game_and_an_unknown_japanese_one_says_so():
    body = """const flat = (n) => (n == null ? '' : typeof n === 'string' ? n : Array.isArray(n) ? n.map(flat).join('') : flat(n.kids));
      return ['pokemon-en', 'ja'].map((g) => flat(identityBox({name: 'A', identity: {name: 'A', number: '1/2', confirmed_by: null, unknown_why: 'game'}, scan_list: [{id: 'a', created: '1', game: g}]})));"""
    en, ja = W.run_js(["identityBox"], body, "const h = (tag, attrs, ...kids) => ({kids}); const numText = (t) => t;")
    assert "哪一種卡" not in en and "日文的卡，看不出是哪一種" in ja


@W.needs_node
def test_p1_the_page_does_not_offer_to_relabel_shade_after_cleaning():
    src = W.src("SHADE_RE")
    assert all(W.run_js(["SHADE_RE"], "return SHADE_RE.test(%s);" % _dump(t), "") for t in (grade.shade_text([("front", M._shade("s1"))]), sweep.KIND_SHADE)) and src


def test_l8_a_side_no_scan_measured_by_itself_gives_no_step_term():
    m = Q._merged([Q.T.cen_w(left=Q.T.share_w(52.4), bad="right")] * 3, (1, 1, 1))
    assert m["centring"]["front"]["systematic"]["step"]["lr"] == 0.0
