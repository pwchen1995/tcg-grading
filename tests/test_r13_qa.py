"""第 13 輪 B 部分：QA 的 Q-028（手動框不能讓選線的差消失）、Q-029（分數用哪一次的置中）、Q-030（裡面還有一條線）和第 12 輪留下的「不是」的角。
全部用手做的結果，不跑管線、不讀 out/ 或 refs/。"""
import copy
import json

import pytest

import test_blacklabel as T
import test_r12_labels as R
import test_web as W
from tcg_grader import blacklabel as bl
from tcg_grader import cards, centering, grade, sweep

NOTE = "印刷框的界線有 0.30 mm 寬，比照片的模糊（0.15 mm）寬很多：邊框在哪裡結束有 ±0.06 mm 的不確定"


def _merged(cs, manual, ppm=None, widths=None):
    """每次一組正面置中；manual[i] = 這一次卡主重拉過框（widths = 拉出來的寬度，沒給就和自動的一樣）。"""
    rs = []
    for i, (c, man) in enumerate(zip(cs, manual)):
        f = T.face(copy.deepcopy(c), ppm=(ppm or [30.0] * len(cs))[i])
        if man:
            f["centering_manual"] = grade._from_widths(widths or {s: c["sides"][s]["width_mm"] for s in grade.SIDES}, grade.MANUAL_SIGMA_MM)
        rs.append(T.result(i + 1, f, T.face()))
    return grade.card_merge([(r["id"], r) for r in copy.deepcopy(rs)])


# ---------------------------------------------------------------- Q-028

@pytest.mark.parametrize("kw", [{"near": {"right": 0.13}}, {"thin": {"right": 0.13}}, {"notes": {"right": [NOTE]}}])
def test_q028_redrawing_the_frame_does_not_remove_the_line_choice_error(kw):
    c = T.cen_w(left=T.share_w(52.4), **kw)
    ms = [_merged([c] * 3, x) for x in ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1))]
    assert len({round(m["centring"]["front"]["half_lr"], 9) for m in ms}) == 1
    assert all(bl.call(m["centring"]["front"], 51.0) == ("unknown", "close") and T.row(m, k)["state"] == "unsure" for m in ms for k in ("BGS", "TAG"))


def test_q028_a_manual_frame_without_a_second_line_can_still_be_out():
    m = _merged([T.cen_w(left=T.share_w(52.4))] * 3, (1, 1, 1))
    assert bl.call(m["centring"]["front"], 51.0) == ("outside", None) and T.row(m, "BGS")["state"] == "out"


def test_q028_a_manual_scan_whose_automatic_side_was_not_found_does_not_dilute_the_step_note():
    noted, lost = T.cen_w(left=T.share_w(52.4), notes={"right": [NOTE]}), T.cen_w(left=T.share_w(52.4), bad="right")
    m = _merged([noted, lost, lost], (0, 1, 1))
    assert m["centring"]["front"]["n"] == 3
    assert m["centring"]["front"]["systematic"]["step"]["lr"] == pytest.approx(_merged([noted] * 3, (0, 0, 0))["centring"]["front"]["systematic"]["step"]["lr"])


# ---------------------------------------------------------------- Q-030

def _inner(support, gap=0.38):
    c = T.cen_w(left=T.share_w(52.4))
    c["sides"]["right"]["candidates"] = [[3.2, 0.0, 0.51], [3.2 + gap, 0.0, support]]
    return c


def test_q030_a_strong_line_just_inside_the_chosen_one_is_a_line_choice_error_too():
    assert bl.MIN_COVER is centering.MIN_COVER and bl.NEAR_MM is centering.NEAR_MM      # 沒有新的數字
    m = _merged([_inner(0.86)] * 3, (0, 0, 0))
    assert T.row(m, "BGS")["state"] == "unsure" and "含框線取哪一條的差" in m["centring"]["front"]["text"]
    assert T.row(_merged([_inner(0.24)] * 3, (0, 0, 0)), "BGS")["state"] == "out"         # 太弱的不算
    assert T.row(_merged([_inner(0.86, 0.6)] * 3, (0, 0, 0)), "BGS")["state"] == "out"    # 離太遠：投票自己分得開


@pytest.mark.parametrize("picked", [3.2, 3.58])
def test_q030_the_inner_line_still_counts_after_the_frame_is_redrawn_on_either_line(picked):
    c = _inner(0.86)
    w = dict({s: c["sides"][s]["width_mm"] for s in grade.SIDES}, right=picked)
    assert _merged([c] * 3, (1, 1, 1), widths=w)["centring"]["front"]["systematic"]["line"]["lr"] > 1.0


@pytest.mark.parametrize("wide", [0.35, 0.42])
def test_q030_a_wide_dark_outline_measured_at_its_outer_edge_carries_the_line_term(wide, monkeypatch):
    import test_centering as C                                       # 同一張合成的卡，描邊寬一點
    border, dark, inside, _ = C.BANDS["darker"]
    monkeypatch.setitem(C.BANDS, "wide%g" % wide, (border, dark, inside, wide))
    img, loc, truth, _ = C.banded("wide%g" % wide, "r", 1.6)
    v = centering.measure_side(img, loc, "right")
    assert abs(v["width_mm"] - truth["r"]) < 0.1 and v["near_line_mm"] is None and v["thin_line_mm"] is None    # 量到外緣，centering 自己沒有記
    assert bl._inside(v) == pytest.approx(wide, abs=0.1)
    assert bl._inside(centering.measure_side(img, loc, "left")) == 0.0                                     # 沒有描邊的一邊不受影響


# ---------------------------------------------------------------- Q-029

W5 = {v: T.cen_w(left=6.4 * v / 100, right=6.4 * (100 - v) / 100) for v in (53, 58)}


@pytest.mark.parametrize("vals,ppm,text,split", [((58, 58, 53), (24, 26, 40), "10", True), ((53, 58, 58), (40, 24, 26), "10", True),
                                                 ((58, 58, 53), (40, 26, 24), "9", False), ((53, 53, 53), (24, 26, 40), "10", False)])
def test_q029_the_card_says_which_scan_psa_used_and_when_the_combined_reading_grades_differently(vals, ppm, text, split):
    m = _merged([W5[v] for v in vals], (0, 0, 0), ppm)
    c, best = m["centring"], max(range(3), key=lambda i: ppm[i])
    assert m["predicted"]["text"] == text                                                 # 分數的規則沒有改：只用最清楚的那一次
    assert "正面用第 %d 次（" % (best + 1) in c["psa_text"] and "左右 %d.0/%d.0" % (vals[best], 100 - vals[best]) in c["psa_text"]
    assert "不是好幾次合起來的" in c["psa_text"] and (c["split_text"] is not None) is split
    if split:
        assert c["split_text"] == "幾次掃描合起來的置中最多 PSA 9，分數用的那一次最多 PSA 10，兩個不一樣：置中這一項還不能當成好幾次掃描都支持"


def test_q029_one_scan_or_a_slab_says_nothing():
    m = _merged([W5[53]], (0,))
    assert m["centring"]["psa_text"] is None and m["centring"]["split_text"] is None
    rs = [T.result(i, T.face(), T.face(), slab=True) for i in (1, 2)]
    c = grade.card_merge([(r["id"], r) for r in rs])["centring"]
    assert c["psa_text"] is None and c["split_text"] is None


# ---------------------------------------------------------------- 第 12 輪留下的：你按了「不是」的角

def _clean_scan(kind, k):
    r = R._one(kind, k)
    r["faces"]["front"]["candidates"], r["faces"]["front"]["zones"]["corners"]["TR"]["whitened_mm"] = [], 0.0
    r["verdict"] = grade.verdict(r)
    return r


def _corner(kind, n_not, n_all=3):
    rs = [R._labelled(R._one(kind, k), "front", "w%d" % k, "not") for k in range(1, n_not + 1)] + [_clean_scan(kind, k) for k in range(n_not + 1, n_all + 1)]
    return rs, grade.card_merge([(r["id"], r) for r in rs])


@pytest.mark.parametrize("kind", ["decisive", "sweep", "weak"])
@pytest.mark.parametrize("n_not", [1, 2, 3])
def test_left_a_corner_you_said_not_on_is_never_counted_as_looked_and_clean(kind, n_not):
    rs, m = _corner(kind, n_not)
    (s,) = [x for x in m["sites"] if x["key"] == "front-TR"]
    assert "%d 次掃描程式在這裡量到東西，你按了「不是」：照你說的不算傷" % n_not in s["text"]
    assert ("%d 次掃描看過，沒有磨白" % (3 - n_not) in s["text"]) is (n_not < 3) and "3 次掃描看過" not in s["text"]
    assert s["said_not_in"] == [r["id"] for r in rs[:n_not]] and s["not_seen_in"] == [r["id"] for r in rs[n_not:]]
    assert s["status"] == "excluded" and m["counts"]["unseen"] == 0 and m["predicted"]["text"] == "10"     # 數字都不變


def test_left_saying_not_does_not_make_an_unchecked_corner_checked():
    rs = [R._one("sweep", k) for k in (1, 2)]
    for r in rs:
        r["faces"]["front"]["zones"]["corners"]["TR"]["judged_fraction"] = 0.0
        R._labelled(r, "front", "w%s" % r["id"][-1], "not")
    m = grade.card_merge([(r["id"], r) for r in rs])
    (s,) = [x for x in m["sites"] if x["key"] == "front-TR"]
    assert s["status"] == "unseen" and m["counts"]["unseen"] == 1 and len(s["said_not_in"]) == 2 and "你按了「不是」" in s["text"]


def test_left_one_scan_summary_says_it_was_you():
    r = R._labelled(R._one("decisive", 1), "front", "w1", "not")
    st = cards._corner_status(r, False)["front"]
    assert st["TR"] == {"k": "excluded", "by": "not"} and st["TL"] == {"k": "ok"}
    assert cards._corner_status(R._one("decisive", 1), False)["front"]["TR"]["k"] == "dmg"              # 沒按：照舊


# ---------------------------------------------------------------- R13-1、R13-4：可能是反光／印刷的角，摘要不寫成確定的磨白

def test_r13_1_an_undecided_corner_is_not_a_worn_corner_in_the_scan_summary_or_on_the_card():
    r = R._one("decisive", 1)
    r["faces"]["front"]["candidates"][0]["glint_check"] = {"seen": 6.5, "expected": 32.9, "floor": 16.9, "ratio": 0.2, "frames": 50, "flagged": True}
    r["verdict"] = grade.verdict(r)
    assert cards._corner_status(r, False)["front"]["TR"] | {"text": 0} == {"k": "weak", "score": 9.0, "text": 0, "why": "glint"}
    m = grade.card_merge([(r["id"], r)])
    (s,) = [x for x in m["sites"] if x["key"] == "front-TR"]
    assert (s["status"], s["undecided"]) == ("suspect", "glint") and grade.GLINT_TEXT in s["text"]
    R._labelled(r, "front", "w1", "damage")                                              # 你說是傷：照算
    assert cards._corner_status(r, False)["front"]["TR"]["k"] == "dmg"
    assert next(x for x in grade.card_merge([(r["id"], r)])["sites"] if x["key"] == "front-TR")["undecided"] is None


# ================================================================ 頁面（R13-P）：在 node 裡跑頁面上的函式，資料是真的 grade.verdict／card_merge 算的

GLINT = {"seen": 6.5, "expected": 32.9, "floor": 16.9, "ratio": 0.2, "frames": 50, "flagged": True}


def _undecided(k, why):
    r = R._one("decisive", k)
    c = r["faces"]["front"]["candidates"][0]
    c.update({"glint_check": GLINT} if why == "glint" else {"art_unknown": True})
    r["verdict"] = grade.verdict(r)
    return r


def _shade(k):
    """一次掃描，正面左下角一個掃光看到的卡邊影子。"""
    r = _clean_scan("weak", k)
    r["faces"]["front"]["candidates"] = [T.cand("w%d" % k, 0.8, 80.0, 3.1, where="left", zone="edge", kind=sweep.KIND_SHADE, source="sweep", sources=["sweep"],
                                               kind_zh=sweep.KIND_SHADE, where_zh="左邊", relief_check={"verdict": "doubt", "shade": "rim"})]
    r["faces"]["front"]["candidates"][0]["class"] = "unsure"
    r["verdict"] = grade.verdict(r)
    return r


@W.needs_node
@pytest.mark.parametrize("why,word", [("glint", "可能是反光"), ("art", "可能是印刷")])
def test_page_an_undecided_mark_is_never_drawn_as_a_sure_one(why, word):
    r = _undecided(1, why)
    lab = R._labelled(_undecided(1, why), "front", "w1", "damage")
    body = """
      const one = (r) => { const cs = cornerStatus(r.faces.front, r, 'front').TR, c = r.faces.front.candidates[0], lab = labOf(r, 'front', c);
        const strip = cornerStrip(r, 'front'), tile = find(strip, (x) => /\\bctile\\b/.test(cls(x)) && /右上角/.test((x.attrs || {})['aria-label'] || ''))[0];
        const led = find({kids: [ledger(r)].flat(4)}, (x) => x.tag === 'td');
        return {k: cs.k, text: cs.text, gly: candGlyph(c, lab), word: candWord(c, lab), strong: isStrong(r, 'front', c), tile: txt(tile), red: led.filter((x) => cls(x) === 'found').length, led: led.map(txt).join('|')}; };
      return [%s].map(one);""" % ", ".join(json.dumps(x, ensure_ascii=False) for x in (r, lab))
    a, b = W.run_async(["candGlyph", "candWord", "isStrong"] + W.R12_SCAN_NAMES, body, W.R12_SCAN_STUBS)
    assert (a["k"], a["gly"], a["word"], a["strong"], a["red"]) == ("weak", "weak", word, False, 0)
    assert word in a["text"] and word in a["tile"] and word in a["led"] and "疑似磨白" not in a["text"]
    assert (b["k"], b["gly"], b["strong"]) == ("dmg", "dmg", True) and word not in b["text"] + b["tile"]          # 你按了「是傷」：照傷畫


@W.needs_node
def test_page_the_shade_of_the_card_edge_is_drawn_as_not_checked():
    r = _shade(1)
    r["faces"]["front"]["candidates"][0].update(class_text=sweep.SHADE_TEXT["rim"], w_mm=1.0, h_mm=1.0)
    out = W.run_async(W.SHEET_NAMES, """const r = %s; S.r = r; S.face = 'front'; openSheet({face: 'front', id: 'w1'});
      const c = r.faces.front.candidates[0]; return {t: txt(sh), bar: find(sh, (x) => /scorebar/.test(cls(x))).length, g: candGlyph(c, null), w: candWord(c, null), n: verdictOf(r).shade.length,
        old: verdictOf({verdict: {state: 'clean'}, faces: {}}).shade};""" % json.dumps(r, ensure_ascii=False), W.SHEET_STUBS)
    assert out["g"] == "unk" and out["w"] == "壓痕沒有檢查" and out["n"] == 1 and out["bar"] == 0 and out["old"] == []
    assert sweep.SHADE_TEXT["rim"] in out["t"] and "這一段的壓痕當成沒有檢查：不算傷，也不算檢查過" in out["t"]
    assert not any(w in out["t"] for w in ("清潔", "擦", "undefined", "NaN", "[object"))
    assert "vv.shade.map(" in W.fn("limitsSection") and "!SHADE_RE.test(" in W.fn("heroNotes")


MK = W.R12_MK_STUBS.replace("const siteWhat = (c, s) => s.kind || '傷';\n", "")          # 真的 siteWhat
MK_ = ["siteWhat", "UNK_WORD", "?SLAB_UNSEEN", "?SLAB_EDGE_SHORT", "?ownOnly"]
NAMES = [n for n in MK_ if n not in W.R12_MK_NAMES] + W.R12_MK_NAMES
CARD_HEAD = "const mk = (m, extra) => Object.assign({id: 'c', scan_list: (m.scans_used || []).map((id) => ({id, created: id, usable: true, corners: {}})), merged: m}, extra || {});\n"


def _card_json(m):
    return json.dumps(m, ensure_ascii=False, default=str)


@W.needs_node
def test_page_the_corner_you_said_not_on_says_so_and_opens_the_place_where_it_can_be_undone():
    _, m = _corner("decisive", 2)
    _, old = _corner("decisive", 2)
    for s in old["sites"]:                                                    # 舊的伺服器：沒有新的欄位
        for k in ("said_not_in", "undecided"):
            s.pop(k, None)
    body = CARD_HEAD + """
      const one = (m) => { const s = m.sites.find((x) => x.key === 'front-TR'), said = saidSite(m, s);
        return {tile: cornerMarks(mk(m), 'front').TR, seen: seenLine(mk(m), s), what: siteWhat(mk(m), s), said: said && {label: said.label, ids: said.label_ids}}; };
      return [one(%s), one(%s)];""" % (_card_json(m), _card_json(old))
    new, was = W.run_async(["cornerMarks", "seenLine", "saidSite"] + NAMES, body, MK)
    assert new["tile"]["what"] == "你說不是" and new["tile"]["k"] == "excluded" and new["tile"]["site"]["label_ids"]          # 有標記的那一處：打開取消得掉
    assert new["seen"] == "1 次掃描看過，都沒有・2 次掃描程式量到東西，你按了「不是」" and new["what"] == "程式量到東西，你說不是（不算傷）"
    assert new["said"]["ids"] and was["said"] is None and was["tile"]["what"] != "你說不是"
    assert not any(w in json.dumps([new, was], ensure_ascii=False) for w in ("undefined", "NaN"))


@W.needs_node
def test_page_every_scan_said_not_never_prints_zero_looks():
    _, m = _corner("sweep", 3)
    body = CARD_HEAD + "const m = %s; return seenLine(mk(m), m.sites.find((x) => x.key === 'front-TR'));" % _card_json(m)
    assert W.run_async(["seenLine"] + NAMES, body, MK) == "3 次掃描程式量到東西，你按了「不是」"


@W.needs_node
@pytest.mark.parametrize("why,word", [("glint", "可能是反光"), ("art", "可能是印刷")])
def test_page_the_card_tile_of_an_undecided_corner(why, word):
    r = _undecided(1, why)
    m = grade.card_merge([(r["id"], r)])
    t = W.run_async(["cornerMarks"] + NAMES, CARD_HEAD + "const m = %s; return [cornerMarks(mk(m), 'front').TR, siteWhat(mk(m), m.sites.find((x) => x.key === 'front-TR'))];" % _card_json(m), MK)
    assert t[0]["what"] == word and t[0]["k"] == "weak" and t[1].startswith(word + "（照片上是")


@W.needs_node
def test_page_shade_places_of_the_card_are_listed_as_not_checked_and_missing_on_an_old_server():
    r1, r2 = _shade(1), _clean_scan("weak", 2)
    m = grade.card_merge([(r["id"], r) for r in (r1, r2)])
    assert len(m["shade"]) == 1
    body = CARD_HEAD + """const m = %s, l = shadeSites(m), d = await drawerOut(mk(m), l[0]);
      return {n: l.length, st: l[0].status, what: siteWhat(mk(m), l[0]), seen: seenLine(mk(m), l[0]), btns: d.btns, text: d.text, old: [shadeSites({}), shadeSites(null), shadeSites({through_slab: true, shade: m.shade})]};""" % _card_json(m)
    o = W.run_async(["shadeSites", "seenLine"] + NAMES, body, MK)
    assert o["n"] == 1 and o["st"] == "shade" and "分不出是不是壓痕" in o["what"] and "沒有檢查到壓痕" in o["seen"]
    assert "壓痕沒有檢查" in o["text"] and o["old"] == [[], [], []] and not any(w in o["text"] for w in ("undefined", "NaN", "[object"))
    assert "shades.map((s) => siteRow(c, s, null, false))" in W.fn("marksTab")


@W.needs_node
def test_page_one_scan_corner_words_for_not_and_undecided():
    body = """
      const st = (o) => Object.assign({TL: {k: 'ok'}, TR: {k: 'ok'}, BR: {k: 'ok'}, BL: {k: 'ok'}}, o);
      return [cornerSum('front', st({TR: {k: 'ok', by: 'not'}}), false), cornerSum('front', st({TR: {k: 'weak', why: 'glint'}, TL: {k: 'dmg'}}), false), cornerSum('front', st({TR: {k: 'weak', why: 'art'}}), false),
              cornerWord({k: 'ok', by: 'not'}), cornerWord({k: 'weak', why: 'glint'}), cornerSum('front', st({}), false)];"""
    stubs = "const FACE = {front: '正面', back: '背面'}, CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};"
    no, gl, art, w1, w2, clean = W.run_js(["CWORD", "UNK_WORD", "SLAB_EDGE_SHORT", "cornerWord", "cornerSum"], body, stubs)
    assert "右上角程式量到東西，你說不是" in no and not no.startswith("正面：沒有磨白")
    assert gl.startswith("正面：左上角磨白") and "右上角可能是反光，沒有確認" in gl and "右上角可能是印刷，沒有確認" in art and not art.startswith("正面：沒有磨白")
    assert (w1, w2, clean) == ("你說不是", "可能是反光", "正面：沒有磨白")


@W.needs_node
def test_page_the_centring_says_which_scan_the_grade_used_and_the_split_is_not_folded():
    m = _merged([W5[58], W5[58], W5[53]], (0, 0, 0), (24, 26, 40))
    body = "const f = (m) => { const n = cardCentring({merged: m}); return n ? find(n, (x) => x.tag === 'li').map(txt) : null; }; const m = %s, old = JSON.parse(JSON.stringify(m)); delete old.centring.psa_text; delete old.centring.split_text; return [f(m), f(old)];" % _card_json(m)
    new, old = W.run_async(W.BL_NAMES, body, W.BL_STUBS)
    assert new[-2:] == [m["centring"]["psa_text"], m["centring"]["split_text"]] and new[:-2] == old
    pv, wd = W.fn("drawPreview"), W.fn("whyDrawer")
    assert "side.push(h('p', {class: 'worst'}, numText(split)))" in pv and "numText(m.centring.split_text)" in wd


@W.needs_node
@pytest.mark.parametrize("game,mark,name", [("pokemon-ja", None, "ポケモンのカードex"), ("onepiece", "SP", "モンキー・D・ルフィ")])
def test_page_identity_of_a_non_english_card(game, mark, name):
    body = """const flat = (n) => (n == null ? '' : typeof n === 'string' ? n : Array.isArray(n) ? n.map(flat).join('') : flat(n.kids));
      const id = {name: %s, number: '001/100', confirmed_by: null, unknown_why: 'game'};
      const c = (l) => ({name: id.name, identity: id, scan_list: l});
      return [flat(identityBox(c([{id: 'a', created: '1', game: %s, mark: %s}, {id: 'b', created: '2'}]))), flat(identityBox(c([{id: 'a', created: '1'}]))), flat(identityBox({identity: id}))];""" % (
        json.dumps(name), json.dumps(game), json.dumps(mark))
    new, old, bare = W.run_js(["identityBox"], body, "const h = (tag, attrs, ...kids) => ({kids}); const numText = (t) => t;")
    assert name in new and "001/100" in new and "沒有用資料庫核對版本" in new and "只查英文" not in new
    assert ("日文寶可夢" if game == "pokemon-ja" else "海賊王（One Piece）") in new and ("SP" in new) is bool(mark)
    for t in (new, old, bare):
        assert "undefined" not in t and "null" not in t and "哪一種卡" not in old + bare


def test_page_new_words_promise_nothing_and_name_no_tool():
    new = "".join(W.src(n) for n in ("UNDEC_WORD", "GAME_WORD", "ID_UNKNOWN", "saidSite", "shadeSites", "zoneUndec")) + "".join(
        (grade.CEN_USED_TEXT, grade.CEN_SPLIT_TEXT, grade.SAID_NOT_TEXT))
    assert not any(w in new for w in ("會過", "通過", "保證", "可以拿", "有機會拿", "放大鏡", "手電筒", "檯燈"))


@W.needs_node
def test_no_care_advice_for_the_shade_of_the_card_edge_or_an_undecided_corner():
    # 重新掃過的資料在頁面上看到的：卡邊的影子寫「可以處理：用吹的」，可能是反光的角寫「磨掉的白變不回來」
    from tcg_grader import care
    sh, gl = _shade(1), _undecided(1, "glint")
    c = sh["faces"]["front"]["candidates"][0]
    assert care.advise(c) is None and care.advise({k: v for k, v in c.items() if k != "relief_check"}) is not None
    assert "w1" not in [i for g in care.summary(sh) for i in g["ids"]]
    gl["care"] = {"advise": {"front": {"w1": {"status": "no", "plain": "x"}}}}
    lab = R._labelled(copy.deepcopy(gl), "front", "w1", "damage")
    stubs = "const careChip = () => null, careDetail = () => null, labelsOf = (r, f) => ((r.labels || {})[f]) || {};"
    body = "return [%s].map((r) => !!careLine(r, 'front', r.faces.front.candidates[0]));" % ", ".join(json.dumps(x, ensure_ascii=False) for x in (gl, lab))
    assert W.run_async(["careLine"], body, stubs) == [False, True]


@W.needs_node
def test_page_the_one_scan_note_does_not_say_an_undecided_mark_becomes_sure():
    mt = W.fn("marksTab")
    assert "寫「可能是反光」「可能是印刷」的不會，看到幾次都一樣" in mt and "x.status === 'suspect' && x.undecided" in mt
    rs = [_undecided(k, "glint") for k in (1, 2, 3)]
    m = grade.card_merge([(r["id"], r) for r in rs])                        # 伺服器真的是這樣：三次都看到還是疑似
    assert next(x for x in m["sites"] if x["key"] == "front-TR")["status"] == "suspect" and m["counts"]["decisive"] == 0


@W.needs_node
@pytest.mark.parametrize("design,shown", [("onepiece", True), ("pokemon-ja", True), ("unknown", True), ("pokemon-en", False), (None, False)])
def test_page_a_back_without_a_reference_is_listed_as_not_checked(design, shown):
    from tcg_grader import reference
    r = _clean_scan("weak", 1)
    r["faces"]["back"].update(identify={"back_design": design} if design else None, reference={"notes": [reference.BACK_NO_REF_TEXT]})
    t = W.run_async(W.GRADED_NAMES, "return txt(limitsSection(%s));" % json.dumps(r, ensure_ascii=False), W.GRADED_STUBS)
    assert ("背面：" + reference.BACK_NO_REF_TEXT in t) is shown and "undefined" not in t
