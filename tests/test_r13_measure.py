"""第 13 輪 A：角上的反光（R13-1）、卡邊的影子（R13-2）、方向照字往哪邊讀（R13-3）、手拿著拍的外框（R13-4）、別種遊戲和語言（R13-5）。
全部用合成的影像和手寫的文字行，不用真實照片。"""
import cv2
import numpy as np
import pytest

from tcg_grader import card, centering, damage, glint, grade, reference, scan, slab, store, sweep
from test_app import jpeg, synthetic_back
from test_damage import make
from test_locate import corner_err_mm, mm_to_px, photo
from test_qa_verdict import cand, face, result


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    monkeypatch.setattr(reference, "ONLINE", False)
    monkeypatch.setattr(reference, "REFS", tmp_path / "refs")
    monkeypatch.setattr(reference, "_photo_cache", {})


# ---------------------------------------------------------------- R13-1：照片上角的白，拿掃光影片裡光沒照到的格對質

def _stack(img, loc, n=glint.MIN_DARK):
    """照片 → 掃光那樣的格（卡片座標，外面留 MARGIN_MM）。"""
    h, w = sweep._size()[::-1]
    k = np.diag([sweep.PPM, sweep.PPM, 1.0])
    k[:2, 2] = sweep.MARGIN_MM * sweep.PPM
    f = cv2.warpPerspective(img, k @ loc["H"], (w, h), flags=cv2.INTER_AREA)
    u8 = (np.clip(cv2.GaussianBlur(f, (0, 0), 1.2), 0, 1) * 255).astype(np.uint8)
    return np.stack([u8] * n), np.zeros((n, h, w), bool)


@pytest.fixture(scope="module")
def corner_wear():
    img, loc = make(wear=("BR", 1.2))
    clean, _ = make()
    strip = {}
    res = damage.detect(img, loc, strip=strip)
    cid = next(c["id"] for c in res["candidates"] if c["where"] == "BR" and c["kind"] == "whitening")
    return img, clean, loc, strip, cid


def test_r13_1_white_paper_is_seen_without_light_and_a_glint_is_not(corner_wear):
    img, clean, loc, strip, cid = corner_wear
    paper = glint.check(*_stack(img, loc), strip, sweep.PPM, sweep.MARGIN_MM)[cid]
    shine = glint.check(*_stack(clean, loc), strip, sweep.PPM, sweep.MARGIN_MM)[cid]
    assert paper["expected"] > paper["floor"] and not paper["flagged"] and paper["ratio"] > 0.6, paper
    assert shine["expected"] > shine["floor"] and shine["flagged"] and shine["ratio"] < glint.SEEN_MAX, shine
    assert set(shine) == {"seen", "expected", "floor", "ratio", "frames", "flagged"} and shine["frames"] == glint.MIN_DARK


def test_r13_1_too_few_dark_frames_or_no_power_never_flags(corner_wear):
    img, clean, loc, strip, cid = corner_wear
    few = glint.check(*_stack(clean, loc, glint.MIN_DARK - 1), strip, sweep.PPM, sweep.MARGIN_MM)[cid]
    assert few == {"frames": glint.MIN_DARK - 1, "flagged": False, "hint": glint.TOO_FEW % (glint.MIN_DARK - 1)}
    # 光一直照在那個角：沒有一格是「光沒照到」
    stack, out = _stack(clean, loc, 30)
    y, x = np.mgrid[:stack.shape[1], :stack.shape[2]] / sweep.PPM - sweep.MARGIN_MM
    lit = stack.copy()
    lit[8:, (x > 50) & (y > 75)] = np.clip(lit[8:, (x > 50) & (y > 75)].astype(int) + 90, 0, 255)
    assert not glint.check(lit, out, strip, sweep.PPM, sweep.MARGIN_MM)[cid]["flagged"]
    # 很淡的白：影片本來就看不出來（應該量到的比乾淨的卡邊還低）
    faint = dict(strip, lab=strip["ref"][None] + (strip["lab"] - strip["ref"][None]) * 0.002)
    weak = glint.check(*_stack(clean, loc), faint, sweep.PPM, sweep.MARGIN_MM)[cid]
    assert weak["expected"] <= weak["floor"] and not weak["flagged"], weak


def test_r13_1_the_strip_does_not_change_the_stored_result(corner_wear):
    img, _, loc, strip, cid = corner_wear
    a, b = damage.detect(img, loc), damage.detect(img, loc, strip={})
    assert repr(a) == repr(b) and cid in strip["marks"]
    assert not any(isinstance(v, np.ndarray) for c in a["candidates"] + a["stains"] for v in c.values())


FLAG = {"seen": 6.5, "expected": 32.9, "floor": 16.9, "ratio": 0.2, "frames": 50, "flagged": True}


def _corner(flagged, k=1, score=9.0, **more):
    c = cand("w%d" % k, 62.0, 1.0, score, where="TR", **more)
    if flagged is not None:
        c["glint_check"] = dict(FLAG, flagged=flagged)
    return result("20990101-00000%d-aa0%d" % (k, k), {"front": face(cands=[c]), "back": face()})


def test_r13_1_a_flagged_corner_is_a_suspect_and_the_owner_still_decides():
    for flagged in (None, False):
        assert _corner(flagged)["verdict"]["state"] == "no10"
    r = _corner(True)
    assert r["faces"]["front"]["candidates"][0]["class"] == "damage"
    assert r["verdict"]["state"] == "check" and not r["verdict"]["decisive"] and [b["id"] for b in r["verdict"]["blockers"]] == ["w1"]
    c = r["faces"]["front"]["candidates"][0]
    assert grade._decisive(c, "damage") == "confirmed" and grade._decisive(c, None) is None
    assert not grade.faint_overruled(c, "faint")                               # 「看不出來」這時候有用
    for value, blockers in (("faint", 0), ("not", 0), ("damage", 1)):
        r = _corner(True)
        scan._set_label(r, "front", "w1", value)
        v = grade.verdict(r)
        assert len(v["blockers"]) == blockers and bool(v["decisive"]) == (value == "damage"), value


def test_r13_1_two_scans_of_the_same_glint_never_become_certain():
    both = [_corner(True, 1), _corner(True, 2)]
    m = grade.card_merge([(r["id"], r) for r in both])
    (s,) = [s for s in m["sites"] if s["key"] == "front-TR"]
    assert s["status"] == "suspect" and not s["promoted"] and s["text"].endswith(grade.GLINT_TEXT)
    one = [_corner(True, 1), _corner(False, 2)]                                 # 有一次沒有被懷疑：那一次照樣是確定的
    m = grade.card_merge([(r["id"], r) for r in one])
    assert [s["status"] for s in m["sites"] if s["key"] == "front-TR"] == ["decisive"]


def test_r13_1_merge_never_hides_a_certain_mark_under_a_flagged_one():
    a = dict(cand("a", 62.0, 1.0, 9.0), glint_check=FLAG)
    assert {c["id"] for c in grade.merge([[a, cand("b", 62.2, 1.0, 5.0)]])} == {"a", "b"}


# ---------------------------------------------------------------- R13-2：卡邊的影子不是摺痕

def _ridge(pos):
    """左邊一條直的亮線，第 k 格在 x = pos[k] mm。"""
    n, h, w = len(pos), *[v // sweep.QUARTER for v in sweep._size()[::-1]]
    p = np.full((n, h, w), 0.5, np.float32)
    for k, x in enumerate(pos):
        p[k, 64:96, int(round((x + sweep.MARGIN_MM) * sweep.PPM / sweep.QUARTER - 0.5))] = 4.0
    return p, np.ones(p.shape, bool), np.zeros(p.shape, bool)


SLICE = (slice(256, 384), slice(int((1.2 + sweep.MARGIN_MM) * sweep.PPM), int((2.1 + sweep.MARGIN_MM) * sweep.PPM)))


def test_r13_2_a_fixed_ridge_does_not_move_and_shade_does():
    assert sweep._moves(SLICE, *_ridge([1.6] * 24)) < 0.1
    assert sweep._moves(SLICE, *_ridge(np.linspace(0.4, 2.9, 24))) > sweep.MOVE_MM
    assert sweep._moves(SLICE, *_ridge([1.6] * (sweep.MOVE_FRAMES - 1))) is None


def test_r13_2_rim_share_counts_evidence_against_the_judged_limit():
    h, w = sweep._size()[::-1]
    mask, z = np.zeros((h, w), bool), np.zeros((h, w), np.float32)
    mask[24:-24, 24:-24] = True
    sl, region = (slice(200, 360), slice(24, 40)), np.ones((160, 16), bool)
    z[:, 24:26] = 9
    assert sweep._rim_share(sl, region, z, mask) == 1.0
    z[:] = 0
    z[:, 32] = 9
    assert sweep._rim_share(sl, region, z, mask) == 0.0


@pytest.mark.parametrize("rim,moves,shade", [(0.0, 0.32, None), (0.49, 0.6, None), (0.5, 0.0, "rim"), (0.0, 0.61, "moves"), (None, None, "frames")])
def test_r13_2_only_a_candidate_that_would_be_kept_becomes_shade(monkeypatch, rim, moves, shade):
    import test_sweep
    monkeypatch.setattr(sweep, "_rim_share", lambda *a: rim)
    monkeypatch.setattr(sweep, "_moves", lambda *a: moves)
    real = sweep._relief_check
    h = {"mask": np.ones((60, 60), bool)}
    monkeypatch.setattr(sweep, "_relief_check", lambda found, rel: real(found, dict(rel, zs=np.zeros((60, 60)), scales=[dict(rel["scales"][0], **h)])))
    keep, doubt, gone, chk = test_sweep.relief_case("dent")
    assert (len(keep), len(doubt), len(gone)) == ((0, 1, 0) if shade else (1, 0, 0))
    assert chk["shade"] == shade and chk["verdict"] == ("doubt" if shade else "keep") and chk["moves"] == moves
    if shade:
        assert test_sweep.relief_case("persistent")[3]["shade"] is None        # 本來就留不下來的照舊


def _shade(cid, kind="moves", x=1.0, y=80.0, **more):
    return dict(cand(cid, x, y, 9.0, where="left", zone="border", kind=sweep.KIND_SHADE, source="sweep"), **{
        "class": "unsure", "class_text": sweep.SHADE_TEXT[kind], "relief_check": {"verdict": "doubt", "shade": kind}, **more})


def test_r13_2_shade_is_said_as_not_checked_and_never_as_a_stain():
    r = result("20990101-000001-aa01", {"front": face(cands=[_shade("s1")]), "back": face()})
    v = r["verdict"]
    assert not v["blockers"] and not v["stains"] and not v["dust"] and [s["id"] for s in v["shade"]] == ["s1"]
    said = [x["text"] for x in v["reasons"] if x["ids"] == ["s1"]]
    assert said == ["正面左邊有 1 段亮暗像是影子或反光，掃光分不出是不是壓痕：那裡的壓痕當成沒有檢查"]
    assert v["state"] == "check" and "清潔" not in " ".join(x["text"] for x in v["reasons"])


def test_r13_2_two_scans_of_shade_are_not_a_suspect_but_the_owner_can_say_damage():
    rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(cands=[_shade("s%d" % k)]), "back": face()}) for k in (1, 2, 3)]
    clear = result("20990101-000004-aa04", {"front": face(), "back": face()})
    m = grade.card_merge([(r["id"], r) for r in rs + [clear]])
    assert not [s for s in m["sites"] if s["ids"]] and m["counts"]["suspect"] == 0
    (s,) = m["shade"]
    assert s["scans"] == [r["id"] for r in rs] and s["checked_in"] == [clear["id"]] and "沒有檢查" in s["text"]
    scan._set_label(rs[0], "front", "s1", "damage")
    m = grade.card_merge([(r["id"], r) for r in rs + [clear]])
    assert [s["status"] for s in m["sites"] if s["ids"]] == ["decisive"]


def test_r13_2_a_dent_seen_once_is_not_contradicted_by_a_scan_with_shade_there():
    dent = cand("d1", 1.0, 80.0, 9.0, where="left", zone="border", kind="pressure mark / dent", source="sweep")
    a = result("20990101-000001-aa01", {"front": face(cands=[dent]), "back": face()})
    b = result("20990101-000002-aa02", {"front": face(cands=[_shade("s2")]), "back": face()})
    m = grade.card_merge([(r["id"], r) for r in (a, b)])
    (s,) = [s for s in m["sites"] if s["ids"]]
    assert s["not_seen_in"] == [] and s["unseen_in"] == [b["id"]] and s["status"] == "suspect"


def test_r13_2_foil_faces_lead_with_what_was_checked_for_dents(monkeypatch):
    q = {"swept_fraction": 0.374, "foil_fraction": 0.616, "checkable_fraction": 0.119, "not_lit": []}
    text = "反光掃過、沒有印刷圖案、判得了壓痕的約佔卡面 11%；另外 62% 是會變色的閃膜（或被手指擋住），掃光判不了壓痕"
    assert sweep.seen_text(q) == text
    assert sweep.seen_text(dict(q, foil_fraction=0.01)) == "反光掃過卡面的 37%"
    q.update(warnings=[], frames_used=40, seen_text=text)
    monkeypatch.setattr(sweep, "analyse", lambda *a, **k: {"quality": q})
    out, _ = scan._sweep("x.mov", np.zeros((4, 4, 3), np.float32), {"corners": None}, "front")
    assert out["swept_text"] == text                                           # 判得了壓痕的比例不講第二次


# ---------------------------------------------------------------- R13-3：方向照字往哪邊讀

def _t(text, x, y, w=20.0, h=2.0, reads=1, conf=1.0):
    return {"text": text, "box_mm": [x, y, w, h], "confidence": conf, "reads": reads}


def _flip(lines):
    return [dict(t, box_mm=[63 - t["box_mm"][0] - t["box_mm"][2], 88 - t["box_mm"][1] - t["box_mm"][3]] + t["box_mm"][2:], reads=-t["reads"]) for t in lines]


OP = [_t("2000", 42, 2.3, 12, 4.6), _t("COUNTER +1000", 3, 31, 2.4, 16, reads=0),
      _t("On Play Look at 4 cards from the top of your deck; reveal", 5, 55, 52), _t("rest at the bottom of your deck in any order.", 5, 64, 40),
      _t("CHARACTER", 25, 73.5, 13, 2.3), _t("Somebody Else", 19, 77, 25, 3.6), _t("Somewhere", 27, 81.9, 8, 2.1), _t("SP OP99-123 R", 46, 83, 11, 1.7)]
EN = [_t("Sylveon", 5, 3, 25, 4), _t("Whenever this Pokemon attacks, draw a card for each of them.", 5, 60, 50), _t("ASC EN 150/217", 3, 84)]
JA = [_t("ミミミミミ", 11, 3, 22, 5, conf=0.3), _t("この番、自分のポケモンにのせるダメカンをトラッシュする", 5, 60, 53), _t("s8b", 4, 83, 2.8, 1.7), _t("E 123/184 CSR", 8, 82.7, 12, 2.5)]
JA_EN = [_t("120", 52, 66, 5, 3), _t("Mus.Somebody Someone", 4, 80, 10, 1.5), _t("VMAXJU-JU", 25, 80, 10, 1.7),
         _t("2021 Pokemon/Nintendo/Creatures/GAME FREAK", 19, 86, 24, 1.0), _t("E 1231184 CSR", 8, 82.7, 12, 2.5)]


def _identify(monkeypatch, en, ja=None, img=None):
    """手寫的文字行 → reference.identify（沒有對上背面模型）。"""
    img = np.full((1760, 1260, 3), 0.5, np.float32) if img is None else img
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc: {"img": img})
    monkeypatch.setattr(reference, "back_model", lambda: {"target": None})
    monkeypatch.setattr(reference, "_align", lambda *a, **k: None)
    monkeypatch.setattr(reference, "_ocr", lambda img, languages=None: [dict(t) for t in ((ja if ja is not None else en) if languages else en)])
    return reference.identify(None, None)


@pytest.mark.parametrize("en,ja,game,name,number,hint", [
    (OP, None, "onepiece", "Somebody Else", "OP99-123", "OP99"), (EN, None, "pokemon-en", "Sylveon", "150/217", "ASC"),
    (JA_EN, JA, "pokemon-ja", "ミミミミミ", "123/184", "s8b")])
def test_r13_3_both_ways_up_read_the_same_card(monkeypatch, en, ja, game, name, number, hint):
    up = _identify(monkeypatch, en, ja)
    down = _identify(monkeypatch, _flip(en), ja and _flip(ja))
    assert up["upside_down"] is False and down["upside_down"] is True
    for i in (up, down):
        assert (i["face"], i["game"], i["name"], i["number"], i["set_hint"], i["back_design"]) == ("front", game, name, number, hint, None), i
    assert up["mark"] == ("SP" if game == "onepiece" else None)


def test_r13_3_the_text_direction_needs_enough_letters():
    a = lambda n, reads=1: _t("a" * n, 5, 40, reads=reads)
    assert reference._text_turned([a(27)]) is False and reference._text_turned([a(27, -1)]) is True
    assert reference._text_turned([a(26)]) is None and reference._text_turned([a(40), a(14, -1)]) is None
    assert reference._text_turned([a(99, 0)]) is None                           # 直排的不算
    assert reference._text_turned([_t("ONE PIECE", 9, 60, 44, 8, reads=-1), _t("CARD GAME", 19, 68, 26, 3, reads=-1)]) is True
    assert reference._text_turned([_t("ONE PIECE", 9, 60, 44, 8, conf=0.3)]) is None


def test_r13_3_one_piece_ids_and_the_misread_slash():
    for text, want, mark in (("SP OP13-012 R", "OP13-012", "SP"), ("SPOP13-012B", "OP13-012", "SP"), ("ST01-001 C", "ST01-001", None),
                             ("EB01-006", "EB01-006", None), ("PRB01-001", "PRB01-001", None), ("P-001", "P-001", None)):
        name, number, hint, conf, m = reference._parse_onepiece([_t("Somebody", 19, 77, 25, 3.6), _t(text, 46, 83)])
        assert (name, number, m) == ("Somebody", want, mark), text
    for text in ("ASC EN 150/217", "XY04", "SWSH-0123", "MEP EN 110", "HP-001"):
        assert reference._parse_onepiece([_t(text, 3, 84)]) is None, text
    f = lambda text: reference._parse_front([_t(text, 8, 83)])[1]
    assert [f("E 234%s184 CSR" % s) for s in "1Il|"] == ["234/184"] * 4
    assert f("E 234184 CSR") is None and f("12341184") is None and f("234/184") == "234/184"


def test_r13_3_english_promo_code_is_not_a_japanese_set(monkeypatch):
    promo = [_t("Sylveon", 5, 3, 25, 4), _t("Whenever this Pokemon attacks, draw a card", 5, 60, 50), _t("XY04", 40, 84)]
    few = promo + [_t("カカカカカカカカカ", 5, 50)]                               # 9 個假名：一樣照英文的讀
    i = _identify(monkeypatch, promo, few)
    assert (i["game"], i["number"], i["set_hint"]) == ("pokemon-en", "XY04", "XY promo")


def _ball(img, red_up):
    p = img.shape[1] / 63
    a, b = ((0.75, 0.1, 0.1), (0.9, 0.9, 0.9)) if red_up else ((0.9, 0.9, 0.9), (0.75, 0.1, 0.1))
    img[int(26 * p):int(44 * p), int(20 * p):int(43 * p)] = a
    img[int(44 * p):int(62 * p), int(20 * p):int(43 * p)] = b
    return img


@pytest.mark.parametrize("turned", [False, True])
def test_r13_3_backs_that_are_not_the_english_pokemon_back(monkeypatch, turned):
    gold = _ball(np.full((1760, 1260, 3), (0.75, 0.6, 0.2), np.float32), not turned)
    logos = [_t("PoKsal", 7, 9, 49, 16.6, reads=1, conf=0.3), _t("POKeNON", 6, 62, 52, 18.7, reads=-1)]
    i = _identify(monkeypatch, logos, img=gold)
    assert (i["face"], i["game"], i["back_design"], i["upside_down"]) == ("back", "pokemon-ja", "pokemon-ja", turned)
    assert _identify(monkeypatch, logos[:1], img=gold)["upside_down"] is turned             # 花體字倒著也會讀成正的、或只讀到一個：照球的紅色那一半
    blue = _ball(np.full((1760, 1260, 3), (0.1, 0.2, 0.5), np.float32), not turned)
    i = _identify(monkeypatch, logos, img=blue)                                # 對不上模型的藍色卡背：方向照球，哪一種不猜
    assert (i["face"], i["back_design"], i["upside_down"]) == (None, None, turned)
    words = [_t("ONE PIECE", 9.7, 60, 44, 7.8), _t("CARD GAME", 19, 69, 26, 3.3)]
    i = _identify(monkeypatch, _flip(words) if turned else words)
    assert (i["face"], i["game"], i["back_design"], i["upside_down"]) == ("back", "onepiece", "onepiece", turned)
    i = _identify(monkeypatch, [])                                             # 什麼都讀不到：不猜、照拍的樣子
    assert (i["face"], i["back_design"], i["upside_down"]) == (None, None, False)


def test_r13_3_a_card_without_name_or_number_is_turned_once(monkeypatch):
    """字是倒的就轉，不用讀到卡名或編號；轉過以後第二次不會再說倒的。"""
    img, corners, _ = photo("holes")
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: None)
    calls = []

    def fake(rgb, loc):
        calls.append(rgb)
        return {"face": None, "name": None, "number": None, "upside_down": len(calls) == 1, "confidence": 0.0, "back_design": None}
    monkeypatch.setattr(scan, "_identify", fake)
    rgb, loc, idn, turned = scan._locate_upright(img, None)
    assert turned is True and len(calls) == 2 and np.array_equal(calls[1], calls[0][::-1, ::-1]) and idn["upside_down"] is False


def test_r13_3_other_games_are_never_looked_up_in_the_english_database(monkeypatch):
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc: {"img": None})
    monkeypatch.setattr(reference, "_http", lambda url: (_ for _ in ()).throw(AssertionError(url)))
    monkeypatch.setattr(reference, "ONLINE", True)
    for game in ("onepiece", "pokemon-ja"):
        idn = {"face": "front", "name": "Somebody", "number": "OP99-123", "set_hint": "OP99", "game": game}
        assert reference.official(None, None, idn)["verified"] is False
    ident = scan.card_identity({"name": "Somebody Else", "number": "OP99-123", "game": "onepiece"}, {"verified": False, "lookup": "skipped"}, "OP99-123")
    assert ident["unknown_why"] == "game" and ident["name"] == "Somebody Else" and ident["number"] == "OP99-123"


# ---------------------------------------------------------------- R13-4：找到卡片

def test_r13_4_loose_lines_find_a_hand_held_card():
    """手拿著拍，卡片邊斜 1 度左右（傾斜 + 透視）：2 px 併不起來，MERGE_LOOSE_PX 找得到；評級盒照舊用 2 px。"""
    img, corners, _ = photo("holes", "back", tilt=6.0, rot=1.0)
    gap = lambda qs: min((np.abs(card._gaps(corners, q)).max() for q in qs), default=99)
    assert gap(slab.card_rects(img, slab.MERGE_LOOSE_PX)) < 1.0 and slab.MERGE_PX == 2.0


def test_r13_4_locate_without_any_coarse_candidate(monkeypatch):
    img, corners, _ = photo("holes", "back", tilt=6.0, rot=1.0)
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([], []))
    assert corner_err_mm(card.locate(img), corners) < 0.1


def test_r13_4_a_side_stopped_on_the_printed_frame_is_repaired(monkeypatch):
    """唯一的候選右邊停在印刷框上（寬高比 -5%）：改用直線找到的外緣。"""
    img, corners, t = photo("holes", "back", tilt=6.0, rot=1.0)
    q = mm_to_px(corners, [[0, 0], [63 - t["r"], 0], [63 - t["r"], 88], [0, 88]])
    fit = card.fit_outer_edges(img, q, (0.6, 0.4))
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([("x", q)], []))
    monkeypatch.setattr(card, "_fit_checked", lambda rgb, quad, s, f, o=card._fit_checked: fit if quad is q else o(rgb, quad, s, f))
    assert corner_err_mm(card.locate(img), corners) < 0.1


@pytest.mark.parametrize("order", [("inner", "outer"), ("outer", "inner")])
def test_r13_4_a_black_strip_on_a_black_mat_keeps_the_better_shape(monkeypatch, order):
    """滿版卡下緣一條黑底、放在黑墊上：外面那個線內像背景，但寬高比對；裡面那個矮了 1.8 mm。先後都要取外面的。"""
    img, corners, _ = photo("holes")
    img = img.copy()
    cv2.fillPoly(img, [np.round(mm_to_px(corners, [[0, 86.2], [63, 86.2], [63, 87.9], [0, 87.9]])).astype(np.int32)], (0.05, 0.05, 0.05))
    inner = mm_to_px(corners, [[0, 0], [63, 0], [63, 86.2], [0, 86.2]])
    a, b = card.fit_outer_edges(img, corners), card.fit_outer_edges(img, inner, card.REFINE_MM[1:])
    fits = {"inner": b, "outer": (corners, a[1], a[2])}
    assert card._on_background(img, fits["outer"], fits["inner"])
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([(k, k) for k in order], []))
    monkeypatch.setattr(card, "_fit_checked", lambda rgb, quad, s, f_px: fits[quad])
    assert card.locate(img)["method"] == "outer"


def test_r13_4_a_nick_on_a_side_whose_position_is_in_doubt_is_unsure():
    img, loc = make(speck=(5.0, 87.85, 0.45), blur=2.0)
    near = lambda c: abs(c["x_mm"] - 5.0) < 0.8 and abs(c["y_mm"] - 87.8) < 0.8
    for side, cls in (("top", "damage"), ("bottom", "unsure")):
        moved = dict(loc, edges=dict(loc["edges"], **{side: dict(loc["edges"][side], shadow_unsure_mm=1.0)}))
        res = damage.detect(img, moved)
        (c,) = [c for c in res["candidates"] + res["stains"] if near(c)]
        assert (c["kind"], c["class"]) == ("edge nick", cls), side
        assert (c["class_text"] == damage.NICK_SHADOW_TEXT) == (side == "bottom") and grade._decisive(dict(c, score=6.0), None) == ("nick" if side == "top" else None)


def test_r13_4_a_nick_on_full_art_without_a_picture_is_a_suspect():
    n = dict(cand("n1", 5.0, 87.9, 6.0, where="bottom", zone="edge", kind="edge nick"), sources=["photo"])
    assert grade._decisive(n, None) == "nick"
    art = dict(n, art_unknown=True)
    assert grade._decisive(art, None) is None and grade._decisive(art, "damage") == "confirmed"
    rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(cands=[art]), "back": face()}) for k in (1, 2)]
    m = grade.card_merge([(r["id"], r) for r in rs])
    (s,) = [s for s in m["sites"] if s["ids"]]
    assert s["status"] == "suspect" and s["text"].endswith(grade.NICK_ART_TEXT)  # 印刷的白點每一次都在同一個地方


# ---------------------------------------------------------------- R13-5：別種卡背

def _analyse(monkeypatch, tmp_path, idn, detail=None):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    for sub in ("img", "crop"):
        (store.path(sid) / sub).mkdir(exist_ok=True)
    p = store.path(sid) / "upload" / "back.jpg"
    p.write_bytes(jpeg(synthetic_back()))
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: None)
    monkeypatch.setattr(scan, "_identify", lambda rgb, loc: dict({"upside_down": False, "confidence": 0.5}, **idn))
    monkeypatch.setattr(scan.reference, "compare", lambda rgb, loc, ppm=None: {
        "reference": None, "align": None, "candidates": [], "unjudged": [], "zones": [], "notes": ["沒有可以比的參考：認不出是哪一張卡"]})
    added, asked = [], []
    monkeypatch.setattr(scan.reference, "update_back_model", lambda rgb, loc, cid: added.append(cid) or {"added": True})
    real = centering.measure
    monkeypatch.setattr(scan.centering, "measure", lambda rgb, loc, face=None: asked.append(face) or real(rgb, loc, face=face))
    return scan.analyse_face(p, "back", None, store.path(sid), card_id="made-up-1"), added, asked


@pytest.mark.parametrize("face_,design", [("back", "onepiece"), ("back", "pokemon-ja"), (None, None), ("back", "pokemon-en")])
def test_r13_5_only_the_english_pokemon_back_uses_the_english_pokemon_rules(tmp_path, monkeypatch, face_, design):
    d, added, asked = _analyse(monkeypatch, tmp_path, {"face": face_, "back_design": design})
    en = design == "pokemon-en"
    assert d["ok"] and bool(added) == en and asked == ["back" if en else None], d.get("back_model")
    assert d["identify"]["back_design"] == (design or "unknown")
    if design == "pokemon-ja":
        assert d["centering"].get("soft") or not d["centering"]["ok"]      # 第 14 輪 1c：漸層的邊框照顏色變化的中間量（以前不量）；這張合成的背面不是漸層
    else:
        assert d["centering"]["ok"]
    if design is None:
        assert d["reference"]["notes"] == [scan.UNKNOWN_BACK_TEXT]


def test_r13_5_a_missing_back_model_is_never_started_from_a_photo(tmp_path, monkeypatch):
    img, loc = make()
    for name in ("BACK_MODEL", "BACK_SAMPLES"):
        monkeypatch.setattr(reference, name, tmp_path / (name + ".npz"))
    monkeypatch.setattr(reference, "DATA", tmp_path)
    reference._model_cache.clear()
    out = reference.update_back_model(img, loc, "card-a")
    reference._model_cache.clear()
    assert out["added"] is False and "英文寶可夢" in out["why"] and not list(tmp_path.glob("*.npz"))


# ---------------------------------------------------------------- 接起來：scan.analyse_face

def test_r13_1_and_4_the_scan_stores_the_glint_check_and_the_full_art_nick(tmp_path, monkeypatch):
    glinted = dict(cand("corner-TR-x620-y010", 62.0, 1.0, 9.0), zone="corner")
    nick = cand("edge-bottom-x050-y879", 5.0, 87.9, 6.0, where="bottom", zone="edge", kind="edge nick")
    real, asked = damage.detect, []

    def detect(rgb, loc, face=None, strip=None):
        out = real(rgb, loc, face, strip=strip)
        out["candidates"] = [dict(glinted), dict(nick)]
        out["summary"]["full_art"] = True
        return out
    monkeypatch.setattr(scan.damage, "detect", detect)
    monkeypatch.setattr(scan, "_sweep_views", lambda *a: [])

    def fake_sweep(path, rgb, loc, face, strip=None):
        asked.append(set(strip))
        return {"ok": True, "warnings": [], "quality": {}}, {"candidates": [], "stains": [], "glint": {glinted["id"]: FLAG}}
    monkeypatch.setattr(scan, "_sweep", fake_sweep)
    _analyse(monkeypatch, tmp_path, {"face": "back", "back_design": "onepiece"})
    assert not asked                                                            # 沒有掃光影片：不對質，和以前一樣
    p = next(tmp_path.glob("*/upload/back.jpg"))
    (p.parent / "back_sweep.mov").write_bytes(b"")
    d = scan.analyse_face(p, "back", p.parent / "back_sweep.mov", p.parent.parent)
    got = {c["id"]: c for c in d["candidates"]}
    assert "marks" in asked[0] and got[glinted["id"]]["glint_check"] == FLAG and got[glinted["id"]]["class_text"] == grade.GLINT_TEXT
    assert got[nick["id"]]["art_unknown"] is True and got[nick["id"]]["class_text"] == grade.NICK_ART_TEXT and got[nick["id"]]["class"] == "damage"
    assert not any(grade._decisive(c, None) for c in got.values())
