"""第 13b 輪 B 部分：QA 的 Q-031（重複看到的白不一定是磨白）、Q-035（影子按了「是傷」照原本的種類）、Q-036（讀到的卡不一樣、看不出是哪一種卡）、
Q-028、Q-029 剩下的，和「不是」的角自己一種狀態。全部用手做的結果，不跑管線、不讀 out/ 或 refs/、不連網。"""
import copy
import json

import numpy as np
import pytest

import test_blacklabel as T
import test_cards as C
import test_r12_labels as R
import test_r13_measure as M
import test_r13_qa as Q
import test_web as W
from tcg_grader import blacklabel as bl
from tcg_grader import cards, grade, reference, scan, sweep

root = C.root                                                   # 收藏的資料夾換成暫存的（test_cards 的 fixture）
BAD = ("undefined", "NaN", "null", "[object")
FORBIDDEN = ("會過", "通過", "保證", "可以拿", "有機會拿", "放大鏡", "手電筒", "檯燈")


def _merge(rs):
    return grade.card_merge([(r["id"], r) for r in copy.deepcopy(rs)])


def _dump(*xs):
    return ", ".join(json.dumps(x, ensure_ascii=False, default=str) for x in xs)


# ---------------------------------------------------------------- Q-031：重複看到的白，只有排除得了印刷的位置才算數

BORDER = {"top": 2.9, "bottom": 2.9, "left": 3.0, "right": 3.0}


def _white(i, where="surface", zone="surface", x=30.0, y=40.0, kind="whitening", score=3.6, face="front", source=None, full_art=True, mm=None, sweep_=True, **more):
    """一次掃描，一處白色。source = 對上的官方圖（或卡背的基準）；mm = 量到的印刷邊框。"""
    f = T.face(cands=[T.cand("w%d" % i, x + 0.1 * i, y, score, where=where, zone=zone, kind=kind, **more)], full_art=full_art, sweep=sweep_)
    f["reference"], f["zones"]["border_mm"] = {"source": source}, mm or {}
    return T.result(i, *((f, T.face()) if face == "front" else (T.face(), f)))


def _site(m):
    (s,) = [s for s in m["sites"] if s["seen_in"]]
    return s


def test_q031_printed_white_text_seen_twice_stays_a_suspect():
    m = _merge([_white(1), _white(2)])
    s = _site(m)
    assert (s["status"], s["promoted"], s["undecided"], m["counts"]["decisive"], m["counts"]["suspect"]) == ("suspect", False, "art", 0, 1)
    assert s["text"] == "2 次掃描都在同一個位置看到白色，但這張卡的圖印到邊、又沒有官方圖可以比對：分不出是印刷還是磨白，先列為疑似"
    assert not m["predicted"].get("cap") and _site(_merge([_white(1), _white(2), _white(3)]))["status"] == "suspect"      # 看到幾次都一樣


def test_q031_real_border_whitening_seen_twice_is_confirmed():
    pair = [_white(i, "right", "border", 62.0, 40.0, full_art=False, mm=BORDER) for i in (1, 2)]
    s = _site(_merge(pair))
    assert (s["status"], s["promoted"], s["text"]) == ("decisive", True, "2 次掃描都在同一個位置看到")


@pytest.mark.parametrize("kw,ok", [
    (dict(source="tcgdex"), True),                                                                       # 對上了官方圖
    (dict(source="back-model", face="back", full_art=False), True),                                       # 對上了卡背的基準
    (dict(face="back", full_art=False), False),                                                          # 卡背沒有基準、在圖案裡
    (dict(full_art=False, mm=BORDER), False),                                                            # 有邊框的卡，可是在圖案裡
    (dict(where="right", zone="border", x=62.0, full_art=False, mm=dict(BORDER, right=None)), False),     # 這一邊沒有量到邊框
    (dict(where="TR", zone="corner", x=62.0, y=1.0, kind="scratch-like line", contrast=9.0, full_art=False, mm=BORDER), True),
    (dict(where="TR", zone="corner", x=62.0, y=1.0, kind="scratch-like line", contrast=9.0, full_art=False, mm=dict(BORDER, top=None)), False),   # 角要相鄰的兩邊
    (dict(kind="scratch-like line", contrast=9.0), False), (dict(kind="scratch-like line", contrast=-9.0), True),            # 白色的細線、暗的細線
    (dict(kind="pressure mark / dent", source_="sweep"), True)])                                          # 掃光看到的形狀：印刷沒有凹凸
def test_q031_where_print_is_excluded(kw, ok):
    kw = dict(kw)
    more = {"source": kw.pop("source_")} if "source_" in kw else {}
    rs = [_white(i, **kw) for i in (1, 2)]
    for r in rs if more else ():
        c = next(c for f in grade.FACES for c in r["faces"][f]["candidates"])
        c.update(source="sweep", sources=["sweep"])
    s = _site(_merge(rs))
    assert (s["status"] == "decisive" and s["promoted"]) is ok, s
    if not ok:
        assert "分不出是印刷還是磨白，先列為疑似" in s["text"] and "印刷" in s["text"] and not any(w in s["text"] for w in FORBIDDEN)
        assert ("卡背的基準" in s["text"]) is (kw.get("face") == "back")


def test_q031_one_scan_is_unchanged_and_one_matched_look_is_enough():
    s = _site(_merge([_white(1)]))
    assert (s["status"], s["undecided"], s["text"]) == ("suspect", None, "只有 1 次看到，還要確認")
    assert _site(_merge([_white(1), _white(2, source="tcgdex")]))["status"] == "decisive"                 # 有一次對上官方圖、那裡還是看到白


def test_q031_a_spot_you_confirmed_still_counts():
    rs = [_white(1), _white(2)]
    R._labelled(rs[0], "front", "w1", "damage")
    assert _site(_merge(rs))["status"] == "decisive"


# ---------------------------------------------------------------- Q-035：影子那一類按了「是傷」：原本的種類和它的上限

def _shade(k, was="crease"):
    r = Q._clean_scan("weak", k)
    c = T.cand("w%d" % k, 0.8, 80.0, 3.1, where="left", zone="edge", kind=sweep.KIND_SHADE, source="sweep", sources=["sweep"], kind_zh=sweep.KIND_SHADE,
               where_zh="左邊", relief_check={"verdict": "doubt", "shade": "rim"}, w_mm=1.0, h_mm=4.0, **({"kind_was": was} if was else {}))
    c["class"] = "unsure"
    r["faces"]["front"]["candidates"] = [c]
    r["verdict"] = grade.verdict(r)
    return r


def _yes(k, was="crease"):
    return R._labelled(_shade(k, was), "front", "w%d" % k, "damage")


@pytest.mark.parametrize("was,cap", [("crease", 5), ("pressure mark / dent", 7), ("pressure mark / line", 7)])
def test_q035_your_yes_restores_the_kind_and_its_cap_on_one_scan_and_on_the_card(was, cap):
    r, zh = _yes(1, was), grade.KIND_ZH[was]
    v, say = r["verdict"], "你確認這是傷：照原本量到的種類（%s）計算" % grade.KIND_ZH[was]
    assert v["psa_condition"]["cap"] == cap
    assert v["owner_kinds"] == [{"face": "front", "id": "w1", "kind_zh": zh, "text": say}]
    assert any("照原本量到的種類計算" in x["text"] and zh in x["text"] for x in v["reasons"])
    for rs in ([r], [r, _shade(2, was)], [r, Q._clean_scan("weak", 2)]):
        m = _merge(rs)
        s = _site(m)
        assert (s["status"], s["kind"]) == ("decisive", was) and s["text"].startswith(say)
        assert m["predicted"]["text"] == v["predicted"]["text"]
    assert r["faces"]["front"]["candidates"][0]["kind"] == sweep.KIND_SHADE                                # 存的候選不改：取消就回到影子


def test_q035_without_your_yes_or_on_an_old_result_nothing_changes():
    a, old = _shade(1), _yes(1, None)
    assert a["verdict"]["owner_kinds"] == [] and a["verdict"]["psa_condition"]["cap"] in (None, 10)
    assert old["verdict"]["owner_kinds"] == [] and old["verdict"]["psa_condition"]["cap"] == 7             # 舊的結果沒有 kind_was：照舊
    assert R._labelled(_shade(1), "front", "w1", "not")["verdict"]["owner_kinds"] == []


def test_q035_the_detector_keeps_the_kind_it_had(monkeypatch):
    import inspect
    src = inspect.getsource(sweep)
    assert src.index('c["kind_was"] = c["kind"]') < src.index('c["class"], c["kind"] = "unsure", KIND_SHADE')


# ---------------------------------------------------------------- Q-036 (1)：幾次掃描讀到的卡不一樣

OP_CARD = {"name": "Somebody", "number": "OP99-123", "set_hint": "OP99", "confidence": 1.0, "game": "onepiece", "mark": "SP"}
MISREAD = {"name": "Sornebody", "number": "123/280", "set_hint": None, "confidence": 0.5, "game": None, "mark": None}


def _read(root, sid, card):
    C.mk(root, sid, name=card["name"], number=card["number"], low=8, high=10, text="8–10")
    p = root / sid / "result.json"
    r = json.loads(p.read_text())
    r["card"] = dict(card)
    p.write_text(json.dumps(r, ensure_ascii=False))
    cards._CACHE.pop(sid, None)
    return sid


def _card_of(root, a, b):
    """T["a"] 讀到 a、T["b"] 讀到 b，歸在同一張卡。"""
    sa, sb = _read(root, C.T["a"], a), _read(root, C.T["b"], b)
    cards.overview()
    if sb not in cards.card_page("c001")["scans"]:
        cards.assign(sb, {"card": "c001"})
    return cards.card_page("c001")


@pytest.mark.parametrize("swap", [False, True])
def test_q036_the_read_with_the_higher_confidence_wins_in_both_orders(root, swap):
    c = _card_of(root, *((MISREAD, OP_CARD) if swap else (OP_CARD, MISREAD)))
    k = c["card_read"]
    assert (k["game"], k["mark"], k["unknown"], c["sub"], c["name"]) == ("onepiece", "SP", False, "OP99-123", "Somebody")
    assert k["conflict"]["text"] == "兩次掃描讀到的卡不一樣（海賊王卡 OP99-123／看不出是哪一種卡 123/280），請核對。目前先用 海賊王卡 OP99-123"
    assert {(x["game"], x["number"], x["confidence"]) for x in k["conflict"]["reads"]} == {("onepiece", "OP99-123", 1.0), (None, "123/280", 0.5)}


@pytest.mark.parametrize("swap", [False, True])
def test_q036_equal_confidence_keeps_the_earlier_scan(root, swap):
    en = dict(MISREAD, game="pokemon-en", confidence=1.0)
    a, b = (en, OP_CARD) if swap else (OP_CARD, en)
    c = _card_of(root, a, b)
    assert (c["card_read"]["game"], c["sub"]) == (a["game"], a["number"]) and c["card_read"]["conflict"]["used"] == C.T["a"]


def test_q036_no_conflict_when_a_read_is_missing_or_the_same(root):
    lost = dict(MISREAD, number=None)
    c = _card_of(root, OP_CARD, lost)
    assert c["card_read"] == {"game": "onepiece", "mark": "SP", "unknown": False, "conflict": None}
    zero = dict(MISREAD, number="007/100", confidence=1.0)
    assert cards._card_read([dict(cards.scan_summary(_read(root, C.T["c"], x)), id=i, created=i) for i, x in (("1", zero), ("2", dict(zero, number="7/100")))])["conflict"] is None
    ja = dict(MISREAD, game="ja"), dict(MISREAD, game="pokemon-ja")
    k = cards._card_read([dict(cards.scan_summary(_read(root, C.T["c"], x)), id=i, created=i) for i, x in zip("12", ja)])
    assert k["conflict"] is None and k["game"] == "pokemon-ja"


def test_q036_old_results_without_the_kind_field_say_nothing(root):
    old = {"name": "Somebody", "number": "123/280"}
    c = _card_of(root, old, dict(old))
    assert c["card_read"] == {"game": None, "mark": None, "unknown": False, "conflict": None}


# ---------------------------------------------------------------- Q-036 (2)：看不出是哪一種卡，不當成英文寶可夢

NO_WORD = [M._t("Somebody Else", 5, 3, 25, 4), M._t("Whenever this one attacks, draw a card for each of them.", 5, 60, 50), M._t("XX 150/217", 3, 84)]


def test_q036_a_number_alone_is_not_an_english_pokemon_card(monkeypatch):
    i = M._identify(monkeypatch, NO_WORD)
    assert (i["name"], i["number"], i["game"]) == ("Somebody Else", "150/217", None)
    for word in ("Pokémon", "pokemon", "POKÊMON"):
        assert M._identify(monkeypatch, NO_WORD + [M._t("1 of your %s" % word, 5, 70)])["game"] == "pokemon-en", word


def test_q036_an_unknown_kind_is_not_looked_up(monkeypatch):
    asked = []
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "_http", lambda url: asked.append(url))
    monkeypatch.setattr(reference, "fetch_card", lambda *a: asked.append(a))
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc: {"img": np.zeros((8, 8, 3), np.float32)})
    monkeypatch.setattr(reference, "_index", lambda: {})
    idn = {"face": "front", "name": "Sylveon", "number": "150/217", "game": None}
    assert reference.official(None, None, idn) == {"verified": False, "misread": False, "number": "150/217", "lookup": "skipped"}
    assert asked == [] and idn["game"] is None


def test_q036_the_name_is_not_matched_to_the_english_names(monkeypatch):
    monkeypatch.setattr(reference, "official_entry", lambda number, readings: {"id": "tst-1", "name": "Official Mon", "number": number})
    card = {"name": "Officia1 Mon", "number": "150/217", "game": None}
    assert scan.card_name(dict(card), None)["name"] == "Officia1 Mon"
    ident = scan.card_identity(dict(card), {"verified": False, "lookup": "skipped"}, None)
    assert (ident["confirmed_by"], ident["unknown_why"]) == (None, "kind")


# ---------------------------------------------------------------- 「不是」的角：自己一種，不是「看過、沒有」

def test_a_corner_you_said_not_on_is_excluded_not_clean():
    rs, m = Q._corner("decisive", 2)
    assert next(x for x in m["sites"] if x["key"] == "front-TR")["status"] == "excluded" and m["counts"]["decisive"] == 0
    b = m["blacklabel"]
    assert b["ran"]
    for c in b["companies"]:
        line = next(x for x in c["basis"] if "本程式從照片看過正反面的角" in x)
        assert "（正面右上角除外：那裡沒有傷是你說的，不是本程式看過沒有）" in line and "正面左上角" not in line
        assert "正面右上角：那裡沒有傷是你說的，本程式沒有確認過" in c["unchecked"]
    _, clean = Q._corner("decisive", 0)
    assert all("除外" not in x for c in clean["blacklabel"]["companies"] for x in c["basis"])


def test_an_excluded_corner_is_not_a_corner_that_got_better():
    a = {"corners": cards._corner_status(R._one("decisive", 1), False)}
    b = {"corners": cards._corner_status(R._labelled(R._one("decisive", 2), "front", "w2", "not"), False)}
    assert b["corners"]["front"]["TR"] == {"k": "excluded", "by": "not"} and cards.clue(a, b)["kind"] == "none"


def test_the_card_line_about_clean_corners_leaves_out_the_one_you_answered(root):
    sid = C.mk(root, C.T["a"], low=8, high=9, text="8–9")
    line = lambda: [w for w in cards.card_page("c001")["why"] if "看得到的角都沒有磨白" in w]
    cards.overview()
    assert line() == ["看得到的角都沒有磨白"]
    p = root / sid / "result.json"
    r = json.loads(p.read_text())
    r["faces"]["back"]["candidates"] = [T.cand("w", 62.0, 1.0, 8.0)]
    r["labels"] = {"back": {"w": "not"}}
    p.write_text(json.dumps(r, ensure_ascii=False))
    cards._CACHE.pop(sid, None)
    assert line() == ["看得到的角都沒有磨白（背面右上角除外：程式量到東西，你說不是）"]


# ---------------------------------------------------------------- Q-028：手動和自動混在一起、讀數不一樣

def _w(right):
    return T.cen_w(left=T.share_w(52.4), right=right, thin={"right": 0.13}, notes={"right": [Q.NOTE]})


@pytest.mark.parametrize("manual", [(0, 0, 1), (0, 1, 1), (1, 1, 1)])
def test_q028_mixed_manual_and_automatic_frames_with_different_readings(manual):
    cs, hand = [_w(3.10), _w(3.20), _w(3.30)], (3.02, 3.15, 3.42)
    rs = []
    for i, (c, man) in enumerate(zip(cs, manual)):
        f = T.face(copy.deepcopy(c))
        if man:
            f["centering_manual"] = grade._from_widths(dict({s: c["sides"][s]["width_mm"] for s in grade.SIDES}, right=hand[i]), grade.MANUAL_SIGMA_MM)
        rs.append(T.result(i + 1, f, T.face()))
    cf, auto = _merge(rs)["centring"]["front"], Q._merged(cs, (0, 0, 0))["centring"]["front"]
    want = np.median([hand[i] if man else cs[i]["sides"]["right"]["width_mm"] for i, man in enumerate(manual)])
    assert cf["n"] == 3 and cf["widths_mm"]["right"] == pytest.approx(want)                                 # 讀數用你拉的
    left = cs[0]["sides"]["left"]["width_mm"]
    move = lambda r, d: abs(bl._share(left, r + d) - bl._share(left, r))
    assert cf["systematic"]["line"]["lr"] == pytest.approx(max(move(want, 0.13), move(want, -0.13)), abs=1e-3)      # 選線的差照新的讀數算，沒有消失
    assert cf["systematic"]["step"]["lr"] == pytest.approx(auto["systematic"]["step"]["lr"], rel=0.05) and cf["systematic"]["step"]["lr"] > 0
    assert cf["sd_lr"] != pytest.approx(auto["sd_lr"]) and cf["half_lr"] == pytest.approx(cf["random_lr"] + cf["systematic"]["line"]["lr"] + cf["systematic"]["step"]["lr"])


# ---------------------------------------------------------------- Q-029：兩個讀數並排

def test_q029_both_readings_are_given_side_by_side_only_when_the_grade_differs():
    m = Q._merged([Q.W5[58], Q.W5[58], Q.W5[53]], (0, 0, 0), (24, 26, 40))
    s = m["centring"]["split"]
    assert (s["used"]["grade"], s["combined"]["grade"]) == ("10", "9")
    assert "正面 左右 53.0/47.0" in s["used"]["text"] and "正面 左右 58.0/42.0" in s["combined"]["text"] and "背面" in s["used"]["text"]
    assert Q._merged([Q.W5[53]] * 3, (0, 0, 0))["centring"]["split"] is None and Q._merged([Q.W5[53]], (0,))["centring"]["split"] is None


# ================================================================ 頁面

@W.needs_node
def test_page_excluded_corner_on_the_card_and_in_one_scan():
    _, m = Q._corner("decisive", 2)
    old = copy.deepcopy(m)
    for s in old["sites"]:
        s["status"] = "clean" if s["status"] == "excluded" else s["status"]                                 # 舊的伺服器
    body = Q.CARD_HEAD + """const go = async (m) => { const c = mk(m), s = m.sites.find((x) => x.key === 'front-TR'), t = cornerMarks(c, 'front').TR, d = await drawerOut(c, t.site);
        return {k: t.k, what: t.what, line: siteWhat(c, s), seen: seenLine(c, s), text: d.text}; }; const out = []; for (const m of [%s]) out.push(await go(m)); return out;""" % _dump(m, old)
    new, was = W.run_async(["seenLine"] + Q.NAMES, body, Q.MK)
    assert new == was and (new["k"], new["what"], new["line"]) == ("excluded", "你說不是", "程式量到東西，你說不是（不算傷）")
    assert "2 次掃描程式量到東西，你按了「不是」" in new["seen"] and not any(w in json.dumps(new, ensure_ascii=False) for w in BAD)
    stubs = "const FACE = {front: '正面', back: '背面'}, CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};"
    st = "{TL: {k: 'ok'}, TR: {k: 'excluded', by: 'not'}, BR: {k: 'ok'}, BL: {k: 'ok'}}"
    line, word = W.run_js(["CWORD", "UNK_WORD", "SLAB_EDGE_SHORT", "cornerWord", "cornerSum"], "return [cornerSum('front', %s, false), cornerWord({k: 'excluded', by: 'not'})];" % st, stubs)
    assert "右上角程式量到東西，你說不是" in line and "：沒有磨白" not in line and word == "你說不是"


@W.needs_node
def test_page_the_kind_your_yes_restored_and_the_short_video_hint():
    r = _yes(1)
    r["faces"]["front"]["candidates"][0].update(class_text=sweep.SHADE_TEXT["rim"])
    old = copy.deepcopy(r)
    del old["verdict"]["owner_kinds"], old["faces"]["front"]["candidates"][0]["kind_was"]
    hint = R._one("decisive", 1)
    from tcg_grader import glint
    hint["faces"]["front"]["candidates"][0]["glint_check"] = {"frames": 12, "flagged": False, "hint": glint.TOO_FEW % 12}
    a, b, c = W.run_async(W.SHEET_NAMES, """return [%s].map((r) => { S.r = r; S.face = 'front'; openSheet({face: 'front', id: 'w1'}); return txt(sh); });""" % _dump(r, old, hint), W.SHEET_STUBS)
    assert "你確認這是傷：照原本量到的種類（摺痕或長壓痕）計算" in a and "照原本量到的種類" not in b
    assert sweep.SHADE_TEXT["rim"] not in a and sweep.SHADE_TEXT["rim"] in b                                 # 你說是傷了：不再寫「當成沒有檢查」
    assert glint.TOO_FEW % 12 in c and not any(w in a + b + c for w in BAD)


@W.needs_node
def test_page_the_card_kind_comes_from_the_card_and_a_conflict_is_one_line(root):
    c = _card_of(root, OP_CARD, MISREAD)
    slim = {k: c.get(k) for k in ("id", "name", "name_by", "card_read", "scan_list")}
    slim["identity"] = {"name": c["name"], "number": c["sub"], "confirmed_by": None, "unknown_why": "game"}
    unknown = dict(slim, card_read={"game": None, "mark": None, "unknown": True, "conflict": None}, identity=dict(slim["identity"], unknown_why="kind"))
    old = {k: v for k, v in slim.items() if k != "card_read"}
    body = """const flat = (n) => (n == null ? '' : typeof n === 'string' ? n : Array.isArray(n) ? n.map(flat).join('') : flat(n.kids)), cs = [%s];
      return [cs.map((c) => flat(identityBox(c))), cs.map((c) => flat(conflictLine(c))), flat(conflictLine(Object.assign({}, cs[0], {card_read: {conflict: Object.assign({}, cs[0].card_read.conflict, {answered: true})}})))];""" % _dump(slim, unknown, old)
    ident, line, mine = W.run_js(["identityBox", "conflictLine"], body, "const icon = () => null, h = (tag, attrs, ...kids) => ({kids}); const numText = (t) => t;")
    assert "海賊王（One Piece）" in ident[0] and "看不出是哪一種卡" in ident[1] and "沒有拿去查" in ident[1] and "海賊王" in ident[2]
    assert c["card_read"]["conflict"]["text"] in line[0] and line[1:] == ["", ""] and mine == ""
    assert not any(w in "".join(ident + line) for w in BAD)
    assert "conflictLine(c)" in W.fn("drawPreview") and "|| 'pokemon-en'" not in W.JS


@W.needs_node
def test_page_the_foil_dent_sentence_is_not_a_glare_note():
    foil = "正面有 79% 是會變色的閃膜（或被手指擋住），掃光在那裡判不了壓痕；反光真的掃過、不是閃膜的只有約 19%（要 90%）：這一面的壓痕、指甲痕當成沒有檢查（有印刷圖案的地方也判不了，兩樣都扣掉，判得了的約 1%）"
    few = "正面左邊有 1 段，影片在那裡的格數不夠，分不出是影子還是壓痕：先當成沒有檢查，請再掃一次光"
    short = "正面有 79% 是閃膜，反光真的掃過、不是閃膜的只有約 19%（要 90%）"
    assert W.run_js(["SHADE_RE"], "return %s.map((t) => SHADE_RE.test(t));" % json.dumps([foil, short, few, "正面右邊反光擋住了，沒有檢查"]), "") == [True, True, True, False]
    assert "判不了壓痕" in W.fn("heroNotes")


def test_new_words_promise_nothing_and_name_no_tool():
    new = "".join((grade.PRINT_REPEAT_TEXT, grade.OWNER_KIND_TEXT)) + "".join(W.src(n) for n in ("GAME_NONE", "ID_UNKNOWN", "conflictLine"))
    assert not any(w in new for w in FORBIDDEN)
