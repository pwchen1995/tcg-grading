"""第 14 輪：角和切邊（自己藏掉自己的磨白、掃光影片在切邊多看到的白、官方圖只當提示、滿版卡的寫法）、只給你看的置中、壓痕沒檢查的寫法、讀到不同卡時用哪一次。
全部用合成的圖和手做的結果；真照片的驗收在本機腳本。執行：python -m pytest -q tests/test_r14_judge.py"""
import copy
import itertools
import json

import cv2
import numpy as np
import pytest

import test_cards as C
import test_r13b_qa as B
from test_app import full_art, judge
from test_damage import make
from test_qa_verdict import cand, cen, face, result
from tcg_grader import blacklabel, cards, damage, grade, reference, rim, scan, sweep

root = C.root
FORBIDDEN = ("會過", "通過", "保證", "可以拿", "有機會拿", "放大鏡", "手電筒", "檯燈", "換背景")


# ---------------------------------------------------------------- 2：磨得深的角把自己的門檻墊高、藏掉自己

def test_a_deep_white_corner_does_not_hide_itself():
    img, loc = make(wear=("TR", 6.0), wear_mm=(0.0, 0.9))
    d = damage.detect(img, loc)
    got = [c for c in d["candidates"] + d["stains"] if c["where"] == "TR" and c["kind"] == "whitening"]
    assert got, "磨到 0.9 mm 深的角要找得到"
    assert [c["class_text"] for c in got if c.get("own_spark")] == [damage.OWN_SPARK_TEXT] and got[0]["class"] == "unsure"   # 只靠這一條才看得到的：印刷也會這樣，列「分不出來」


def test_the_spark_level_skips_only_the_white_that_reaches_the_cut():
    d = np.arange(-0.2, 1.4, 0.05)
    srow = (d >= damage.SPARK_ROWS_MM[0]) & (d <= damage.SPARK_ROWS_MM[1])
    res, sig = np.zeros((len(d), 400), np.float32), np.ones((len(d), 400), np.float32)
    res[(d >= 0) & (d < 1.2), 100:140] = 40                       # 一路連到切邊的磨白
    res[srow, 300:310] = 40                                       # 裡面的反光亮點：沒有連到切邊
    top = damage._spark(res, sig, d, srow, 5, np.ones(400, bool))
    assert top[110:130].max() == 0 and top[300:310].min() == 40
    assert damage._spark(res, sig, d, srow, 5, np.zeros(400, bool))[110:130].min() == 40                   # 這一段沒有量到印刷框（滿版、評級盒）：照舊
    res[d >= 0, 100:140] = 40                                     # 一路白到帶子最裡面：是印刷（圖案、反光），不是磨白
    assert damage._spark(res, sig, d, srow, 5, np.ones(400, bool))[110:130].min() == 40


def test_a_dot_near_the_cut_that_does_not_touch_it_is_not_the_cuts_own_white():
    d = np.arange(-0.2, 1.4, 0.05)
    srow = (d >= damage.SPARK_ROWS_MM[0]) & (d <= damage.SPARK_ROWS_MM[1])
    res, sig = np.zeros((len(d), 400), np.float32), np.ones((len(d), 400), np.float32)
    res[(d > 0.12) & (d < 1.2), 100:110] = 40
    assert damage._spark(res, sig, d, srow, 5, np.ones(400, bool))[100:110].min() == 40


def test_a_round_white_too_big_for_a_nick_stays_damage_on_a_side_in_doubt():
    img, loc = make(speck=(30.0, 87.8, 0.6), blur=2.0)
    for side, cls in (("top", "damage"), ("bottom", "damage")):   # 切邊那一邊有陰影：小缺口才降成分不出來，磨掉一大塊的照舊算傷
        moved = dict(loc, edges=dict(loc["edges"], **{side: dict(loc["edges"][side], shadow_unsure_mm=1.0)}))
        res = damage.detect(img, moved)
        got = [(c["kind"], c["class"]) for c in res["candidates"] + res["stains"] if abs(c["x_mm"] - 30) < 1 and c["zone"] == "edge"]
        assert got == [("whitening", cls)], side


# ---------------------------------------------------------------- 2：掃光影片裡沒有反光的切邊（rim.find）

@pytest.fixture(scope="module")
def flat():
    """合成的背面：照片的外緣帶子（strip），和一格轉正的影像（sweep 的座標）。"""
    img, loc = make()
    strip = {}
    damage.detect(img, loc, strip=strip)
    m, p = sweep.MARGIN_MM, sweep.PPM
    to = np.float32([[m, m], [m + 63, m], [m + 63, m + 88], [m, m + 88]]) * p
    A = cv2.getPerspectiveTransform(np.asarray(loc["corners"], np.float32), to)
    u8 = img if img.dtype == np.uint8 else (np.clip(img, 0, 1) * 255).astype(np.uint8)
    w, h = sweep._size()
    return strip, cv2.warpPerspective(u8, A, (w, h), flags=cv2.INTER_AREA)


def _find(flat, chips=(), only=slice(None), print_=None, n=24):
    """n 格掃光：每一格一道亮帶掃過去；chips = [(x, y, 寬, 高) mm] 畫白的，only = 哪幾格有。"""
    strip, base = flat
    p, m = sweep.PPM, sweep.MARGIN_MM
    drawn = base.copy()
    for x, y, w, h in chips:
        drawn[int((y + m) * p):int((y + h + m) * p), int((x + m) * p):int((x + w + m) * p)] = 235
    stack = []
    on = set(range(n)[only])
    for k in range(n):
        f = (drawn if k in on else base).astype(np.float32)
        c = int((k + 0.5) / n * base.shape[1])
        f[:, max(0, c - 40):c + 40] += 90                          # 反光
        stack.append(np.clip(f, 0, 255).astype(np.uint8))
    out = [np.zeros(base.shape[:2], bool)] * n
    return rim.find(stack, out, dict(strip, print=print_), p, m)


CHIP = (0.0, 40.0, 0.25, 1.0)                                     # 左邊、上起 40 mm


def test_a_clean_edge_gives_no_marks_and_a_chip_is_found_in_the_light_free_frames(flat):
    assert _find(flat) == []
    got = _find(flat, [CHIP])
    assert [(g["where"], g["zone"], g["halves"], g["explained"]) for g in got] == [("left", "edge", True, None)]
    assert abs(got[0]["y_mm"] - 40.5) < 0.6 and got[0]["score"] >= rim.MIN_SCORE


def test_a_white_seen_only_in_a_few_frames_is_light_not_a_mark(flat):
    assert _find(flat, [CHIP], only=slice(0, 4)) == []


def test_the_picture_explains_a_white_it_also_prints_and_nothing_else(flat):
    """官方圖在同一個位置也印了白的：explained 到 PRINT_SHARE；官方圖那裡沒有印白的：記號照樣在，解釋不了。兩張圖往內一點的花紋都和卡片一樣（花紋對得上才算數）。"""
    k, (strip, base) = reference.WORK_PPM, flat
    p, m = sweep.PPM, sweep.MARGIN_MM
    base = base.copy()
    plain = np.zeros((int(88 * k), int(63 * k), 3), np.uint8)
    plain[:] = [int(v) for v in np.median(base[300:-300, int((m + 1) * p)], 0)]
    for img, q, o in ((base, p, m), (plain, k, 0.0)):              # 往內 0.6–1.3 mm：每 2 mm 一塊比較亮的印刷
        for y in np.arange(20.3, 60, 2.0):
            a = np.s_[int((y + o) * q):int((y + 0.9 + o) * q), int((0.6 + o) * q):int((1.3 + o) * q)]
            img[a] = np.clip(img[a].astype(int) + 25, 0, 255)
    printed = plain.copy()
    x, y, w, h = CHIP
    printed[int(y * k):int((y + h) * k), :int(w * k) + 1] = 235
    a, b = (_find((strip, base), [CHIP], print_=q)[0] for q in (plain, printed))
    assert (a["where"], b["where"]) == ("left", "left") and a["explained"] < rim.PRINT_SHARE <= b["explained"], (a, b)


# ---------------------------------------------------------------- 2：scan._rim：只多列「分不出來」

def _m(x=0.2, y=40.0, where="left", halves=True, explained=None, score=3.0):
    return {"x_mm": x, "y_mm": y, "w_mm": 0.3, "h_mm": 1.0, "zone": "corner" if len(where) == 2 else "edge", "where": where, "score": score, "halves": halves, "explained": explained}


def _c(cls, **more):
    return dict(cand("c1", 0.2, 40.0, 5.0, where="left", zone="edge"), **{"class": cls}, **more)


def test_strip_marks_are_only_ever_unsure_and_never_repeat_what_the_photo_lists():
    got = scan._rim([_m(), _m(y=70.0)], [_c("damage")], [], "front")
    assert [(g["id"], g["class"], g["print"], g["y_mm"]) for g in got] == [("rim-front-1", "unsure", False, 70.0)]
    assert got[0]["text"] == grade.RIM_TEXT and "左邊" in got[0]["where_zh"]


def test_a_lit_edge_throw_away_comes_back_only_when_both_halves_show_it():
    lit = [_c("unsure", lit_edge=True)]
    assert scan._rim([_m(halves=False)], [], lit, "back") == []
    assert len(scan._rim([_m(halves=True)], [], lit, "back")) == 1


def test_the_picture_folds_a_mark_and_never_deletes_or_downgrades_one():
    far = scan._rim([_m(explained=0.9)], [], [], "front")
    assert len(far) == 1 and far[0]["print"] and far[0]["text"] == grade.PRINT_TEXT
    sure, unsure = _c("damage"), _c("unsure")
    for c in (sure, unsure):
        before = dict(c)
        assert scan._rim([_m(explained=0.9)], [c], [], "front") == []
        assert {k: c[k] for k in ("class", "score", "id")} == {k: before[k] for k in ("class", "score", "id")}
    assert "maybe_print" not in sure and unsure["maybe_print"] and unsure["class_text"] == grade.PRINT_TEXT


def test_strip_marks_change_no_reading():
    f = {"front": face(), "back": face()}
    a = result("20990101-000001-aa01", copy.deepcopy(f))["verdict"]
    f["back"]["rim"] = scan._rim([_m(score=9.0), _m(y=70.0, score=12.0)], [], [], "back")
    assert result("20990101-000001-aa01", f)["verdict"] == a


def test_a_possible_print_is_folded_on_the_card_and_keeps_its_place_in_the_list():
    def merged(**more):
        rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(cands=[_c("unsure", **more)]), "back": face()}) for k in (1, 2)]
        return grade.card_merge([(r["id"], r) for r in rs])
    a, b = merged(), merged(maybe_print=True)
    site = lambda m: next(s for s in m["sites"] if s["face"] == "front" and s["where"] == "left")
    assert site(a)["fold"] is None and (site(b)["fold"], site(b)["fold_text"]) == ("print", grade.PRINT_TEXT)
    assert a["predicted"]["text"] == b["predicted"]["text"]


# ---------------------------------------------------------------- F-7：滿版卡的正面從來不說乾淨

def test_a_frameless_front_says_looked_but_not_clean_everywhere():
    v = judge({"front": full_art(blocked=()), "back": face()})["verdict"]
    said = "\n".join([v["headline"]] + v["notes"] + v["predicted"]["basis"] + [v["predicted"]["unsupported_text"]])
    assert "沒有記號不代表乾淨" in v["headline"] and grade.FOIL_TEXT in said and "還不會判滿版" not in said
    assert v["predicted"]["unsupported_text"] == "正面的邊和角沒有算進去：沒有記號不代表乾淨"
    assert {u["why"] for u in grade.unchecked(full_art(blocked=()))} == {"foil"}
    for t in (grade.FOIL_TEXT, grade.FOIL_SHORT, grade.RIM_TEXT, grade.PRINT_TEXT, said):
        assert not any(w in t for w in FORBIDDEN), t


def test_a_measured_centring_does_not_turn_the_edges_into_checked():
    f = dict(face(), full_art=True)                                 # 置中兩個方向都量到、算進分數
    assert f["centering"]["ok"] and {u["why"] for u in grade.unchecked(f)} == {"foil"}


# ---------------------------------------------------------------- F-3：只給你看的置中

def _axes(use, pct=71.0):
    one = lambda t: {"pct": pct, "sigma": 1.0, "mm": 0.5, "sigma_mm": 0.05, "border_mm": 2.5, "source": "picture", "use": use, "why": None, "limits": {}, "check": None, "text": t}
    return {"ok": False, "reason": "沒有印刷框", "sides": {}, "axes": {"lr": one("左右：大約 71/29，不算進分數"), "tb": one("上下：大約 71/29，不算進分數")}}


def test_a_show_only_reading_changes_no_grade_and_the_stamp_still_says_open():
    none = {"ok": False, "reason": "沒有印刷框", "sides": {}}
    a, b = ({"front": dict(face(centering=c), full_art=True), "back": face()} for c in (none, _axes("show")))
    va, vb = (result("20990101-000001-aa01", x) for x in (a, b))
    assert va["caps"]["companies"] == vb["caps"]["companies"] and "front" in vb["caps"]["assumed"]
    for k in ("low", "high", "text", "worst"):
        assert va["verdict"]["predicted"][k] == vb["verdict"]["predicted"][k], k
    m = grade.card_merge([(vb["id"], vb)])
    assert m["centring"]["front"]["text"].startswith("正面的置中還沒有確定。左右：") and "不會改變分數" in m["centring"]["front"]["text"]


# ---------------------------------------------------------------- L-1：壓痕沒檢查、讀數含 10：一律「最多 10」

@pytest.mark.parametrize("sweeps", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("left", [50.0, 54.8])
def test_a_reading_with_10_and_dents_not_checked_is_always_at_most_10(sweeps, left):
    v = result("20990101-000001-aa01", {"front": face(sweep=sweeps[0], centering=cen(left)), "back": face(sweep=sweeps[1])})
    assert v["verdict"]["predicted"]["high"] == 10 and v["verdict"]["predicted"]["text"] == "最多 10"
    assert grade.card_merge([(v["id"], v)])["predicted"]["text"] == "最多 10"


def test_dents_checked_on_both_faces_keep_the_range():
    v = result("20990101-000001-aa01", {"front": face(centering=cen(54.8)), "back": face()})
    assert v["verdict"]["predicted"]["text"] == "9–10"


# ---------------------------------------------------------------- L-4：章旁邊的短句

def test_the_short_dent_line_names_the_face_the_share_and_the_limit():
    f = face()
    f["sweep"] = {"ok": True, "frames_used": 64, "quality": {"frames_used": 64, "swept_fraction": 0.5, "checkable_fraction": 0.19}}
    v = result("20990101-000001-aa01", {"front": f, "back": face()})
    m = grade.card_merge([(v["id"], v)])
    assert m["unchecked_short"].startswith("壓痕沒檢查：反光掃到、不是閃膜的要 90%，正面約 ") and "%" in m["unchecked_short"]
    assert len(m["unchecked_short"]) <= 45 < len(m["unchecked_text"])
    ok = result("20990101-000001-aa01", {"front": face(), "back": face()})
    assert grade.card_merge([(ok["id"], ok)])["unchecked_short"] is None
    assert grade.dent_short_text(["back"], {"back": face(sweep=False)}) == "壓痕沒檢查：背面沒有掃光影片"


# ---------------------------------------------------------------- L-3：讀到的卡不一樣時用哪一次

def _s(i, number, game, conf, official=None):
    return {"id": str(i), "created": str(i), "number_read": number, "game": game, "read_confidence": conf, "official_id": official, "name": "x"}


def test_the_read_order_is_picture_then_known_game_then_agreement_then_confidence_then_time():
    best = lambda *r: cards._best_read(list(r))["id"]
    assert best(_s(1, "1/99", "onepiece", 1.0), _s(2, "2/99", "pokemon-en", 0.1, "x-2")) == "2"           # 對得上官方圖的，贏過可信度
    assert best(_s(1, "1/99", None, 1.0), _s(2, "1/99", None, 1.0), _s(3, "2/99", "onepiece", 0.3)) == "3"   # 看得出是哪一種，贏過兩次一樣的
    assert best(_s(1, "1/99", "onepiece", 1.0), _s(2, "2/99", "onepiece", 0.4), _s(3, "2/99", "onepiece", 0.5)) == "3"   # 兩次一樣的，贏過單獨一次可信度高的
    assert best(_s(1, "1/99", "onepiece", 0.4), _s(2, "2/99", "onepiece", 0.5)) == "2"
    assert best(_s(1, "1/99", "onepiece", 0.5), _s(2, "2/99", "onepiece", 0.5)) == "1"


def test_a_read_without_a_number_backs_no_number():
    """QA Q-038：兩次讀到對的編號（各 0.9）、一次錯的（1.0）、一次漏讀（0.8）。漏讀的和兩邊都合得來，不能讓錯的那一次也算「兩次一樣」。"""
    rows = [("1/99", 0.9), ("1/99", 0.9), ("2/99", 1.0), (None, 0.8)]
    for order in itertools.permutations(range(4)):                      # 掃描的先後怎麼換都一樣
        reads = [_s(k + 1, rows[i][0], "onepiece", rows[i][1]) for k, i in enumerate(order)]
        assert cards._best_read(reads)["number_read"] == "1/99", order
        assert cards._card_read(reads)["conflict"]                      # 還是請你核對
    rows = [("1/99", 0.9), ("1/99", 0.9), ("2/99", 1.0), (None, 0.95), (None, 0.95)]   # 漏讀兩次：兩次漏讀不算「讀到一樣的」
    for order in itertools.permutations(range(5)):
        reads = [_s(k + 1, rows[i][0], "onepiece", rows[i][1]) for k, i in enumerate(order)]
        assert cards._best_read(reads)["number_read"] == "1/99", order
    best = lambda *r: cards._best_read(list(r))["id"]
    assert best(_s(1, "1/99", "onepiece", 0.5), _s(2, None, "onepiece", 0.4), _s(3, "2/99", "onepiece", 0.9)) == "3"   # 一次讀到、一次漏讀：不算兩次一樣，照可信度
    assert best(_s(1, None, "onepiece", 0.9), _s(2, "1/99", "onepiece", 0.5), _s(3, "1/99", "onepiece", 0.4)) == "2"   # 漏讀的可信度再高，也輸給兩次實際讀到一樣的
    assert best(_s(1, None, "ja", 0.0), _s(2, None, "ja", 0.0), _s(3, "1/184", "pokemon-ja", 1.0)) == "3"              # 兩次漏讀不能把唯一讀到的編號擠掉
    assert best(_s(1, None, "ja", 0.0), _s(2, None, "ja", 0.0), _s(3, "1/184", "pokemon-ja", 0.0)) == "3"              # 可信度一樣：有讀到編號的那一次（就算比較晚掃）
    assert best(_s(1, "1/184", "pokemon-ja", 1.0), _s(2, "2/184", "pokemon-ja", 0.3), _s(3, None, "ja", 0.0), _s(4, None, "ja", 0.0)) == "1"


def test_a_missed_number_still_backs_the_game_and_an_unknown_game_backs_none():
    best = lambda *r: cards._best_read(list(r))["id"]
    # 漏讀編號的那一次還是看出了卡種：同一種卡看出兩次，贏過別種卡單獨一次可信度高的
    assert best(_s(1, "1/99", "onepiece", 0.5), _s(2, None, "onepiece", 0.5), _s(3, "2/99", "pokemon-en", 1.0)) == "1"
    # 看不出卡種的那一次和兩種都合得來：不能讓只出現一次的那一種也算「兩次」
    assert best(_s(1, "1/99", "onepiece", 0.9), _s(2, "1/99", "onepiece", 0.9), _s(3, "1/99", "pokemon-en", 1.0), _s(4, "1/99", None, 0.8)) == "1"
    for order in itertools.permutations(range(4)):
        rows = [("onepiece", 0.9), ("onepiece", 0.9), ("pokemon-en", 1.0), (None, 0.8)]
        reads = [_s(k + 1, "1/99", rows[i][0], rows[i][1]) for k, i in enumerate(order)]
        assert cards._best_read(reads)["game"] == "onepiece", order


def test_the_game_seen_twice_goes_before_the_number_read_twice():
    """順序是定好的：卡種看出兩次 > 編號讀到兩次（卡種都認錯的話，編號是別的系列的，沒有用）。兩種卡不一樣一定會請你核對。"""
    reads = [_s(1, "1/99", "onepiece", 0.9), _s(2, "1/99", None, 0.9), _s(3, "2/99", "pokemon-en", 0.3), _s(4, None, "pokemon-en", 0.3)]
    for order in itertools.permutations(reads):
        assert cards._best_read(list(order))["id"] == "3"
    assert cards._card_read(reads)["conflict"]


def test_two_missed_reads_do_not_take_the_number_off_the_card():
    """審查抓到的：一次讀到編號、兩次漏讀（日文卡漏讀時可信度是 0）。卡片上的編號不能不見。"""
    def read(i, number, game, conf):
        return dict(_s(i, number, game, conf), name_read="n", name_key=cards.norm_name("n"), sub_read=number or "", identity=None, kind_unknown=False, mark=None)
    for order in itertools.permutations([("1/184", "pokemon-ja", 1.0), (None, "ja", 0.0), (None, "ja", 0.0)]):
        reads = [read(k + 1, *r) for k, r in enumerate(order)]
        c = {"name": "?", "sub": "", "scans": [r["id"] for r in reads], "read_pick": None}
        cards._refresh_name(c, {r["id"]: r for r in reads})
        assert c["sub"] == "1/184", order


def test_a_picture_matched_read_wins_over_confidence_on_the_card(root):
    low, high = dict(B.MISREAD, game="pokemon-en", confidence=0.3, official_id="tst-123", verified=True), B.OP_CARD
    c = B._card_of(root, high, low)
    assert (c["card_read"]["game"], c["sub"]) == ("pokemon-en", "123/280") and c["card_read"]["conflict"]["used"] == C.T["b"]


def _local_official(monkeypatch, share, number="150/217"):
    """refs/ 裡有 150/217 這張官方圖，照片對得到 share；記下有沒有去猜編號、上網。"""
    asked = []
    entry = {"id": "tst-150", "name": "Official Mon", "number": "150/217", "file": "x.png"}
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "_http", lambda url: asked.append(url))
    monkeypatch.setattr(reference, "fetch_card", lambda *a: asked.append(a))
    monkeypatch.setattr(reference, "_guesses", lambda n: asked.append(("guess", n)) or ["151/217"])
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc, c={"img": np.zeros((8, 8, 3), np.float32)}: c)
    monkeypatch.setattr(reference, "_index", lambda: {"k": entry})
    monkeypatch.setattr(reference, "_ref_of", lambda e: {"target": {"patches": [0] * 100}})
    monkeypatch.setattr(reference, "_align", lambda img, t: {"patches": int(100 * share)})
    return asked


def test_the_game_becomes_pokemon_en_when_the_official_picture_matches(monkeypatch):
    asked = _local_official(monkeypatch, 0.9)
    idn = {"face": "front", "name": "Official Mon", "number": "150/217", "game": None}
    got = reference.official(None, None, idn)
    assert got["verified"] and got["id"] == "tst-150" and idn["game"] == "pokemon-en" and asked == []


def test_an_unknown_game_never_tries_neighbouring_numbers(monkeypatch):
    asked = _local_official(monkeypatch, 0.0)
    idn = {"face": "front", "name": None, "number": "150/217", "game": None}
    assert reference.official(None, None, idn)["verified"] is False and asked == [] and idn["game"] is None
    asked = _local_official(monkeypatch, 0.0)                      # 對照：知道是英文寶可夢的會猜
    reference.official(None, None, {"face": "front", "name": None, "number": "150/217", "game": "pokemon-en"})
    assert ("guess", "150/217") in asked
