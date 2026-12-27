"""第 14b 輪：沒有核對過的線不算進分數（G-1）、英文特典卡的第二個圖源（G-2）、卡名認錯（G-3）、第 14 輪沒有測試守住的地方（G-4）、標記的說明（G-5）。
全部用合成的圖和假的抓取（資料庫的卡名、編號、系列是公開的）；不連網。執行：python -m pytest -q tests/test_r14b.py"""
import copy
import json
import threading
import urllib.parse
from pathlib import Path

import cv2
import numpy as np
import pytest

import synth
from test_damage import make
from test_identity import _art, _shot
from test_r13_measure import _analyse
from test_r14_measure import CDN, TEX, art, axes_cen, bare, fake_moves, frame, front, gradient, http_error, moved, picture, shoot, web  # noqa: F401  （web 是 fixture）
from test_qa_verdict import cen, face, result
from tcg_grader import blacklabel, card, cards, centering, damage, frameless, grade, reference, rim, scan

BARE_TB = {"top": (0, 0), "bottom": (0, 0)}


# ---------------------------------------------------------------- G-1：沒有整圈的框、也沒有官方圖核對：只給人看

def test_a_line_on_one_axis_counts_only_when_the_picture_agrees(tmp_path):
    tex = frame(art(), (2.4, 2.6, 2.5, 2.5), BARE_TB)
    img, loc = shoot(tex)
    c = front(img, loc)
    r = c["axes"]["lr"]
    assert (r["use"], r["why"]) == ("show", "unchecked") and grade.cap_axes(c) == [] and abs(r["pct"] - 48.0) < 0.6
    assert "找到線" in r["text"] and "沒有能用的官方圖可以核對" in r["text"] and "不會改變分數" in r["text"] and "48." in r["text"] and "只露出一段印刷框" not in r["text"]
    r = front(img, loc, [picture(tmp_path / "same.png", tex)])["axes"]["lr"]
    assert (r["use"], r["why"]) == ("cap", None)


def test_four_lines_with_a_width_no_frame_has_are_not_a_whole_frame():
    """四邊都「找到」線，可是上下加起來 8 mm（真的印刷框 4.6–5.5）：公開的日文卡這樣讀成 70/30，真的是 50。左右也不算：整圈的框不成立。"""
    img, loc = shoot(frame(art(), (2.4, 2.6, 5.6, 2.4)))
    assert centering.measure(img, loc)["ok"]                                              # 前提：以前算「整條印刷框」
    c = front(img, loc)
    assert grade.cap_axes(c) == [] and {r["why"] for r in c["axes"].values()} == {"unchecked"} and not c["ok"]


@pytest.mark.parametrize("widths,whole", [((2.5, 2.5, 2.85, 2.85), True), ((2.5, 2.5, 2.5, 1.5), False), ((2.51, 2.57, 2.54, 1.05), False)], ids=["0.7", "1.0", "mewtwo"])
def test_the_width_limit_sits_between_the_measured_true_and_false_frames(widths, whole):
    """真的整圈框左＋右和上＋下最多差 0.73 mm，假的從 0.99 起。第三個是 Mewtwo V 072/078 量到的四邊：下邊停在版權小字上，讀成 71/29，真的 50。"""
    c = front(*shoot(frame(art(), widths)))
    assert (grade.cap_axes(c) == ["lr", "tb"]) is whole and (whole or {r["why"] for r in c["axes"].values()} == {"unchecked"})


def test_an_unchecked_line_never_calls_the_direction_risky(monkeypatch):
    """線可能根本不是框（讀成 71/29 的 Mewtwo 其實是正中間）：不寫「要當成有風險」。那個方向的外緣不可靠時也一樣，也不能變回「露出一段印刷框」。"""
    img, loc = shoot(frame(art(), (2.51, 2.57, 2.54, 1.05)))
    r = front(img, loc)["axes"]["tb"]
    assert r["limits"]["60"] == "outside" and r["why"] == "unchecked" and not r["check"] and "有風險" not in r["text"]
    fake_moves(monkeypatch, tb={"bottom": 0.1})
    r = front(img, loc)["axes"]["tb"]
    assert r["use"] == "show" and r["sigma_mm"] == 0.25 and not r["check"] and "有風險" not in r["text"] and "沒有能用的官方圖可以核對" in r["text"]
    assert frameless.record("tb", 1.2, 0.05, 2.5, "picture", "show")["check"]             # 和官方圖比出來的照舊提醒


def test_the_psa_sentence_leaves_out_a_front_that_counts_nowhere():
    """正面沒有一個方向算進分數：不寫「每個方向用各次掃描的中間值」（那個中間值沒有用在 PSA 分數裡）。"""
    def text(a, b):
        rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(centering=axes_cen(*x)), "back": face()}) for k, x in ((1, a), (2, b))]
        return grade.card_merge([(r["id"], r) for r in rs])["centring"]["psa_text"]
    show = ((48.5, "show", "frame"), (0, "none", None))
    assert "背面用" in text(show, show) and "中間值" not in text(show, show) and "每一面" not in text(show, show)
    assert "正面沒有一次量到整圈印刷框" in text(((48.5, "cap", "partial"), (0, "none", None)), show)


# ---------------------------------------------------------------- 外緣擬合跑掉（第 14b 輪審查 F3）

def test_an_outline_far_bigger_than_the_photo_is_dropped(monkeypatch):
    """相鄰的兩邊快要平行，交點跑到很遠：搜尋半徑跟著變成幾百萬像素，算不完。一開始就這麼大、或擬合一輪以後變這麼大，都不要這個候選。"""
    img, loc = shoot(frame(art(), (2.5, 2.5, 2.5, 2.5)))
    quad, points, cross, radii = np.array(loc["corners"], float), card._edge_points, card._intersect, []
    assert card.fit_outer_edges(img, quad) is not None

    def sample(rgb, q, i, ts, radius, bow):
        radii.append(radius)
        assert radius < 3000, "照跑掉的外緣取樣：半徑 %d px" % radius
        return points(rgb, q, i, ts, radius, bow)
    monkeypatch.setattr(card, "_edge_points", sample)
    far = quad.copy()
    far[1] = (271081.0, -7808091.0)                                              # 量到的那一次
    assert card.fit_outer_edges(img, far) is None and radii == []
    monkeypatch.setattr(card, "_intersect", lambda a, b: cross(a, b) * 50)
    assert card.fit_outer_edges(img, quad) is None and len(radii) == 4
    assert card.fit_outer_edges(img, quad, card.REFINE_MM[:1]) is None            # 最後一輪才變大的也不回傳


def test_a_whole_frame_still_counts_without_a_picture():
    img, loc = shoot(frame(art(), (2.9, 2.3, 2.5, 2.8)))
    c, m = front(img, loc), centering.measure(img, loc)
    assert c["ok"] and grade.cap_axes(c) == ["lr", "tb"] and (c["left_pct"], c["lr_sigma"], c["tb_sigma"]) == (m["left_pct"], m["lr_sigma"], m["tb_sigma"])


# ---------------------------------------------------------------- G-2：TCGdex 沒有圖的英文特典卡

PROMO = {"id": "mep-110", "name": "Umbreon ex", "number": "MEP 110", "file": None, "set_id": "mep", "set_code": "MEP", "printed": "110", "rarity": "Promo"}
EN = {"game": "pokemon-en", "name": "Umbreonex", "number": "MEP 110", "set_hint": None}


def _refs(*entries):
    reference.REFS.mkdir(parents=True, exist_ok=True)
    (reference.REFS / "index.json").write_text(json.dumps({reference._key(e["name"], e["number"]): e for e in entries}))


def test_an_english_promo_without_a_picture_asks_the_second_source_once(web):  # noqa: F811
    calls, pages, png = web
    _refs(PROMO)
    pages["cards/MEP/110"] = ('<img class="card shadow" src="%stpci/MEP/MEP_110_R_EN_LG.png">' % CDN).encode()
    pages["MEP_110_R_EN_LG.png"] = png
    got, why = reference.pictures(None, None, EN)
    assert why is None and [e["path"].name for e in got] == ["limitless_MEP_110_R_EN_LG.png"] and not got[0]["sample"]
    assert calls == ["https://limitlesstcg.com/cards/MEP/110", CDN + "tpci/MEP/MEP_110_R_EN_LG.png"]     # 只有系列和編號
    assert reference.pictures(None, None, EN)[0] == got and len(calls) == 2                  # 存起來了
    assert reference.entry_by_id("mep-110")["file"] is None                                  # 認卡、傷痕比對用的那一份不動


@pytest.mark.parametrize("change", [{"file": "mep-110.jpg"}, {"rarity": "Rare"}, {"set_code": None}, {"name": "Pikachu"}])
def test_other_english_cards_never_ask_the_second_source(web, change):  # noqa: F811
    calls, _, _ = web
    _refs(dict(PROMO, **change))
    assert reference.pictures(None, None, EN) == ([], "no_picture") and calls == []


def test_a_refusal_of_the_second_source_is_final_for_the_scan(web):  # noqa: F811
    calls, pages, _ = web
    _refs(PROMO)
    pages["cards/MEP/110"] = http_error(429)
    assert reference.pictures(None, None, EN) == ([], "lookup_failed") and len(calls) == 1 and not (reference.REFS / "limitless.json").exists()


# ---------------------------------------------------------------- G-6：頁面有、圖一張都拿不到

def test_a_page_whose_pictures_are_all_missing_is_not_remembered(web):  # noqa: F811
    calls, pages, png = web
    op = {"game": "onepiece", "number": "OP13-012"}
    pages["cards/OP13-012"] = ('<img class="card x" src="%sone-piece/OP13/OP13-012_EN.webp">' % CDN).encode()
    assert reference.pictures(None, None, op) == ([], "lookup_failed") and not (reference.REFS / "limitless.json").exists()
    pages["OP13-012_EN.webp"] = png
    assert len(reference.pictures(None, None, op)[0]) == 1


def test_a_cropped_picture_does_not_ask_for_another_scan():
    """裁過的圖存在 refs/ 裡，再掃一次也是同一張：不叫人再掃。"""
    assert "再掃" not in frameless.NO_WHY["cropped"] and "再掃" in frameless.NO_WHY["lookup_failed"]


# ---------------------------------------------------------------- G-3：卡名讀錯、總張數讀對

CARDS = {  # 公開的資料庫資料，只留用得到的欄位
    "xy12-36": {"id": "xy12-36", "localId": "36", "name": "Raichu", "rarity": "Rare", "image": "https://img.invalid/xy12/36", "set": {"id": "xy12", "name": "Evolutions", "cardCount": {"official": 108}}},
    "30th-036": {"id": "30th-036", "localId": "036", "name": "Pikachu", "rarity": "Common", "image": "https://img.invalid/30th/036", "set": {"id": "30th", "name": "30th Celebration", "cardCount": {"official": 128}}},
    "30th-038": {"id": "30th-038", "localId": "038", "name": "Pikachu", "rarity": "Common", "image": "https://img.invalid/30th/038", "set": {"id": "30th", "name": "30th Celebration", "cardCount": {"official": 128}}}}
SETS = {"xy12": ("Evolutions", "EVO", 108), "30th": ("30th Celebration", "30C", 128), "A1": ("Pocket", None, 128)}
ART = {"xy12-36": 1, "30th-036": 2, "30th-038": 3}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """假的 TCGdex：cards、sets（網址、欄位和真的一樣）；asked = 每一個要求；fail = {要求的結尾: 例外}。照片是 30th-036。"""
    w = {"cards": copy.deepcopy(CARDS), "sets": dict(SETS), "asked": [], "fail": {}, "memo": {"img": _shot(_art(2))}}
    monkeypatch.setattr(reference, "REFS", tmp_path / "refs")
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "_missed", set())
    monkeypatch.setattr(reference, "_setlist_asked", [False], raising=False)
    monkeypatch.setattr(reference, "_guess_fetched", [0])
    monkeypatch.setattr(reference, "_memo", lambda *a: w["memo"])
    reference._ref_cache.clear()

    def http(url):
        tail = urllib.parse.unquote(url.replace("https://api.tcgdex.net/v2/en/", "").replace("https://img.invalid/", ""))
        w["asked"].append(tail)
        err = next((e for k, e in w["fail"].items() if tail.endswith(k)), None)
        if err:
            raise err
        if tail.startswith("cards?localId="):
            n = tail.split("=")[1].lstrip("0")
            return json.dumps([{k: c[k] for k in ("id", "localId", "name", "image") if k in c} for c in w["cards"].values() if c["localId"].lstrip("0") == n]).encode()
        if tail == "sets":
            return json.dumps([{"id": k, "name": v[0], "cardCount": {"official": v[2]}} for k, v in w["sets"].items()]).encode()
        if tail.startswith("sets/") and tail[5:] in w["sets"]:
            n, code, k = w["sets"][tail[5:]]
            return json.dumps({"id": tail[5:], "name": n, "abbreviation": {"official": code}, "releaseDate": "2026-09-16", "cardCount": {"official": k}}).encode()
        if tail.startswith("cards/") and tail[6:] in w["cards"]:
            return json.dumps(w["cards"][tail[6:]]).encode()
        if tail.endswith("/high.jpg"):
            return cv2.imencode(".jpg", _art(ART.get(tail[:-9].replace("/", "-"), 9)))[1].tobytes()
        raise http_error(404)
    monkeypatch.setattr(reference, "_http", http)
    yield w
    reference._ref_cache.clear()


def _read(name="rachu", number="036/128", hint="30C"):
    return {"face": "front", "name": name, "number": number, "set_hint": hint, "game": "pokemon-en"}


def _card(w, idn):
    """official → card_name → card_identity，和 scan.run 一樣的順序。"""
    w["memo"].pop("official", None)
    pic = reference.official(None, None, idn)
    info = scan.card_name({**idn, "official": pic}, None)
    return pic, info, scan.card_identity(info, pic, idn["number"])


def _stored():
    f = reference.REFS / "index.json"
    return sorted(e["id"] for e in json.loads(f.read_text()).values()) if f.exists() else []


def test_the_right_total_and_a_misread_name_find_the_card_by_its_picture(world):
    """卡名讀成「rachu」：以前拿到 36/108 的 Raichu（只差一個字母）。總張數 128 只有一個系列。"""
    pic, info, ident = _card(world, _read())
    assert pic["verified"] and (info["name"], info["number"], info["official_id"], info["verified"]) == ("Pikachu", "036/128", "30th-036", True)
    assert (ident["set_name"], ident["set_code"], ident["number"], ident["confirmed_by"]) == ("30th Celebration", "30C", "036/128", "picture")
    assert _stored() == ["30th-036"]
    asked = world["asked"]
    assert asked.count("sets") == 1 and all("rachu" not in a.lower() for a in asked) and len(asked) <= 1 + 1 + 1 + 3 + 6 + 1
    n = len(asked)
    assert _card(world, _read())[1]["name"] == "Pikachu" and len(asked) == n       # 第二次掃描：用存下來的，不再查


def test_a_card_from_a_set_with_another_total_is_never_taken(world):
    del world["cards"]["30th-036"]                                              # 資料庫也沒有對的那一張
    pic, info, ident = _card(world, _read())
    assert not pic["verified"] and info["name"] == "rachu" and "official_id" not in info and ident["confirmed_by"] is None and _stored() == []
    assert reference.fetch_reference("Raichu", "36/108")["id"] == "xy12-36"       # 總張數對的照舊
    assert reference.fetch_card("xy12", "36", "36/128") is None


def test_a_card_found_by_number_whose_picture_does_not_match_gives_no_name(world):
    world["memo"]["img"] = _shot(_art(9))
    pic, info, ident = _card(world, _read())
    assert not pic["verified"] and info["name"] == "rachu" and ident["confirmed_by"] is None
    assert _stored() == [] and not (reference.REFS / "30th-036.jpg").exists()       # 不留：留著的話，以後就不會再去找對的那一張
    world["memo"]["img"] = _shot(_art(2))                                           # 重拍一張清楚的：再查一次，對得上
    assert _card(world, _read())[1]["name"] == "Pikachu" and _stored() == ["30th-036"]


def test_a_neighbour_with_the_same_name_is_not_verified_by_its_number(world):
    """編號差一個數字（038 讀成 036 的那種），同系列、同名的另一張 Pikachu：圖對不上就不算確認過；換掉常看錯的數字以後圖對得上的才算。"""
    world["memo"]["img"] = _shot(_art(9))                                         # 照片是第三張：兩張都不是
    pic, info, ident = _card(world, _read(name="Pikachu", number="038/128"))
    assert not pic["verified"] and not info.get("verified") and ident["confirmed_by"] is None


def test_the_set_code_decides_between_sets_with_the_same_total_and_too_many_sets_are_given_up(world):
    del world["cards"]["xy12-36"]
    world["sets"]["old"] = ("Old Set", "OLD", 128)
    world["cards"]["old-36"] = dict(CARDS["30th-036"], id="old-36", localId="36", name="Oddish", image="https://img.invalid/old/36", set={"id": "old", "name": "Old Set", "cardCount": {"official": 128}})
    got = reference.fetch_by_total("rachu", "036/128", "30c")
    assert [e["id"] for e in got] == ["30th-036"] and "cards/old-036" not in world["asked"]
    del world["asked"][:]
    pic, _, _ = _card(world, _read(hint=None))                                     # 代號沒讀到：兩張都和照片比
    assert pic["id"] == "30th-036"
    world["sets"].update({"s%d" % i: ("S", None, 77) for i in range(4)})
    (reference.REFS / "setlist.json").unlink()
    reference._setlist_asked[0] = False
    del world["asked"][:]
    assert reference.fetch_by_total("rachu", "036/77") == [] and world["asked"] == ["sets"]


def _second_set(world, name="Oddish", first=True, **card_):
    """另一個也是 128 張的系列，同一個編號（清單裡排在前面或後面）。"""
    old = {"old": ("Old Set", "OLD", 128)}
    world["sets"] = {**old, **world["sets"]} if first else {**world["sets"], **old}
    world["cards"]["old-036"] = {**CARDS["30th-036"], "id": "old-036", "name": name, "image": "https://img.invalid/old/036", "set": {"id": "old", "name": "Old Set", "cardCount": {"official": 128}}, **card_}


@pytest.mark.parametrize("hint", [None, "3OC"], ids=["no code", "a code no set has"])
def test_every_set_with_the_total_is_compared_with_the_photo(world, hint):
    """對的那一張排在第二個系列：代號沒讀到、或讀錯成沒有的代號，都要兩張比過；對不上的那一張不留。"""
    _second_set(world)
    pic, info, ident = _card(world, _read(hint=hint))
    assert pic["id"] == "30th-036" and info["name"] == "Pikachu" and ident["set_code"] == "30C" and _stored() == ["30th-036"]


def test_a_refused_second_picture_leaves_nothing_behind_and_the_next_scan_asks_again(world):
    _second_set(world)
    world["fail"]["30th/036/high.jpg"] = http_error(429)
    assert not _card(world, _read(hint=None))[0]["verified"] and _stored() == [] and not (reference.REFS / "old-036.jpg").exists()
    world["fail"].clear()
    reference._missed.clear()                                                    # 伺服器重開
    assert _card(world, _read(hint=None))[1]["official_id"] == "30th-036"


def test_a_misread_set_code_does_not_block_the_right_card_later(world):
    _second_set(world)
    assert not _card(world, _read(hint="OLD"))[0]["verified"] and _stored() == []
    assert _card(world, _read(hint="30C"))[1]["official_id"] == "30th-036"


def test_two_sets_with_the_same_name_number_and_total_are_both_kept_until_the_picture_decides(world, monkeypatch):
    _second_set(world, name="Pikachu")
    monkeypatch.setitem(ART, "old-036", 2)                                        # 照片是第一個系列的那一張
    monkeypatch.setitem(ART, "30th-036", 3)
    pic, info, ident = _card(world, _read(hint=None))
    assert info["official_id"] == "old-036" and ident["set_code"] == "OLD" and _stored() == ["old-036"] and not (reference.REFS / "30th-036.jpg").exists()
    n = len(world["asked"])
    assert _card(world, _read(hint=None))[1]["official_id"] == "old-036" and len(world["asked"]) == n


def test_with_a_printed_total_a_card_is_never_picked_from_the_first_eight_by_total_alone(world):
    """同一個編號有很多張、沒有一張卡名像：以前從前八張裡挑總張數一樣的（挑到別的系列就存起來，對的那一張再也不會查）。"""
    _second_set(world)
    del world["cards"]["xy12-36"]
    del world["asked"][:]
    assert reference.fetch_reference("Zzyzx", "036/128") is None and [a.split("=")[0] for a in world["asked"]] == ["cards?localId"]
    assert _card(world, _read(name="Zzyzx", hint="30C"))[1]["official_id"] == "30th-036"


def test_a_card_without_a_picture_needs_a_similar_name(world):
    """資料庫有這張、沒有圖：沒有照片可以比，卡名不像的不存。"""
    del world["cards"]["xy12-36"], world["cards"]["30th-036"]["image"]
    assert reference.fetch_by_total("Oddish", "036/128") == [] and _stored() == []
    assert _card(world, _read(name="Oddish"))[1]["name"] == "Oddish" and _stored() == []
    reference._missed.clear()
    assert _card(world, _read(name="Pikachv"))[1]["name"] == "Pikachu" and _stored() == ["30th-036"]


def test_the_total_is_checked_again_on_the_card_itself(world):
    """系列清單說 128，那張卡自己寫的是 130：不要。"""
    world["cards"]["30th-036"]["set"]["cardCount"]["official"] = 130
    assert reference.fetch_by_total("rachu", "036/128") == [] and _stored() == []


def test_a_known_total_is_preferred_to_an_unknown_one(world):
    world["cards"]["zz-036"] = dict(CARDS["30th-036"], id="zz-036", image="https://img.invalid/zz/036", set={"id": "zz", "name": "Z"})
    assert reference.fetch_reference("Pikachu", "036/128")["id"] == "30th-036"


def test_a_reprint_with_the_same_art_and_another_total_is_not_taken_from_the_collection(world):
    """收藏裡同一張圖的再版（36/108），卡上印 036/128：圖對得上也不算（G-3(a)）。"""
    e = {"id": "old-36", "name": "Pikachu", "number": "36/108", "file": "old-36.jpg", "set_id": "old", "set_code": "OLD", "set_name": "Old Set", "printed": "36/108"}
    _refs(e)
    cv2.imwrite(str(reference.REFS / "old-36.jpg"), _art(2))
    world["fail"]["cards?localId=036"] = http_error(429)
    assert not reference.official(None, None, _read(name="Pikachu"), hints=[e])["verified"]
    world["memo"].pop("official")
    assert reference.official(None, None, _read(name="Pikachu", number="36/108"), hints=[e])["verified"]    # 前提：總張數一樣的話圖對得上


def test_the_number_is_asked_as_printed_then_without_zeros(world):
    world["cards"]["30th-36"] = dict(world["cards"].pop("30th-036"), id="30th-36", localId="36", image="https://img.invalid/30th/036")
    assert [e["id"] for e in reference.fetch_by_total("rachu", "036/128")] == ["30th-36"]
    assert [a for a in world["asked"] if a.startswith("cards/")] == ["cards/30th-036", "cards/30th-36"]


def test_the_set_list_is_kept_on_disk_and_fetched_again_at_most_once_per_run(world, monkeypatch):
    reference.fetch_by_total("rachu", "036/128")
    reference.fetch_by_total("x", "037/128")
    assert world["asked"].count("sets") == 1 and "A1" not in json.loads((reference.REFS / "setlist.json").read_text())   # 手機遊戲的系列不算
    monkeypatch.setattr(reference, "_setlist_asked", [False])                    # 伺服器重開
    for n in ("1/555", "2/556", "3/557"):
        assert reference.fetch_by_total("x", n) == []
    assert world["asked"].count("sets") == 2


@pytest.mark.parametrize("where", ["cards?localId=036", "sets", "cards/30th-036", "36/high.jpg"])
@pytest.mark.parametrize("error", [http_error(403), http_error(429), TimeoutError("t")], ids=["403", "429", "timeout"])
def test_a_refusal_anywhere_stops_the_lookup_and_stores_nothing(world, where, error):
    world["fail"][where] = error
    pic, info, ident = _card(world, _read())
    assert not pic["verified"] and pic["lookup"] == "failed" and info["name"] == "rachu" and ident["unknown_why"] == "offline" and _stored() == []
    assert world["asked"][-1].endswith(where)                                     # 被拒絕以後這一次不再要別的


def test_set_facts_that_were_refused_are_not_asked_again_in_the_same_scan(world):
    world["fail"]["sets/30th"] = http_error(429)
    pic, info, _ = _card(world, _read(name="Pikachu"))
    assert pic["verified"] and info["name"] == "Pikachu" and world["asked"].count("sets/30th") == 1


def test_a_refused_set_detail_ends_the_scan_and_is_asked_again_in_the_next(world):
    """系列資料那一個要求被拒絕也算被拒絕：照片對不上時，不再猜別的編號、不再要別的系列的圖。"""
    world["memo"]["img"] = _shot(_art(9))
    world["fail"]["sets/30th"] = http_error(429)
    pic, _, _ = _card(world, _read(name="Pikachu"))
    assert not pic["verified"] and world["asked"][-1] == "sets/30th" and world["asked"].count("sets/30th") == 1
    world["fail"].clear()
    world["memo"]["img"] = _shot(_art(2))
    assert _card(world, _read(name="Pikachu"))[2]["set_code"] == "30C"               # 下一次掃描：補得到


def test_a_refused_set_detail_stops_the_other_sets_too(world):
    _second_set(world)
    world["memo"]["img"] = _shot(_art(5))
    world["fail"]["sets/old"] = http_error(429)
    _card(world, _read(hint=None))
    assert world["asked"][-1] == "sets/old" and "30th/036/high.jpg" not in world["asked"] and _stored() == []


def test_a_refused_set_detail_while_guessing_ends_the_guessing(world):
    """編號讀錯一個數字，猜到同系列的另一張、要系列資料時被拒絕：不再猜下一個。"""
    world["cards"]["30th-086"] = dict(CARDS["30th-036"], id="30th-086", localId="086", image="https://img.invalid/30th/086")
    _refs({"id": "30th-036", "name": "Pikachu", "number": "036/128", "file": "a.jpg", "printed": "036/128", "set_id": "30th"})
    cv2.imwrite(str(reference.REFS / "a.jpg"), _art(5))
    world["memo"]["img"] = _shot(_art(7))
    world["fail"]["sets/30th"] = http_error(429)
    _card(world, _read(name="Pikachu"))
    assert world["asked"][-1] == "sets/30th" and world["asked"].count("sets/30th") == 1


def test_a_card_stored_before_this_scan_is_kept_when_the_photo_does_not_match(world):
    """只清掉這一次照編號查來的；以前就在 refs/ 裡的，照片對不上、卡名不像也留著（可能是這張照片拍得不好）。"""
    _refs({"id": "30th-036", "name": "Pikachu", "number": "036/128", "file": "a.jpg", "printed": "036/128", "set_id": "30th"})
    cv2.imwrite(str(reference.REFS / "a.jpg"), _art(5))
    world["memo"]["img"] = _shot(_art(9))
    assert not _card(world, _read(name="Oddish"))[0]["verified"] and _stored() == ["30th-036"] and (reference.REFS / "a.jpg").exists()


def test_an_answer_that_is_not_a_picture_leaves_no_file(world, monkeypatch):
    http = reference._http
    monkeypatch.setattr(reference, "_http", lambda u: http(u) and b"<html>" if u.endswith("high.jpg") else http(u))
    assert not _card(world, _read())[0]["verified"] and _stored() == [] and not list(reference.REFS.glob("*.jpg"))


def test_reading_the_index_while_a_wrong_entry_is_removed_never_sees_half_a_file(world):
    wrong = {"id": "xy12-36", "name": "Raichu", "number": "036/128", "file": None, "printed": "36/108"}
    keep = [dict(PROMO, id="p-%d" % i, name="P%d" % i) for i in range(40)]
    bad = []

    def read():
        try:
            assert len(reference._index()) == len(keep)
        except Exception as e:
            bad.append(repr(e))
    for _ in range(100):
        _refs(wrong, *keep)
        ts = [threading.Thread(target=read) for _ in range(4)]
        [x.start() for x in ts]
        [x.join() for x in ts]
    assert bad == [] and [f.name for f in reference.REFS.iterdir()] == ["index.json"]


def test_removing_a_wrong_entry_keeps_a_picture_another_entry_uses(world):
    right = {"id": "xy12-36", "name": "Raichu", "number": "36/108", "file": "xy12-36.jpg", "printed": "36/108"}
    _refs(right, dict(right, number="036/128"))
    (reference.REFS / "xy12-36.jpg").write_bytes(b"x")
    assert [e["number"] for e in reference._index().values()] == ["36/108"] and (reference.REFS / "xy12-36.jpg").exists()


def test_the_tests_never_run_on_the_real_refs():
    """conftest：沒有自己換 REFS 的測試，用的是一份複本。"""
    assert reference.REFS.resolve() != Path(reference.__file__).resolve().parent.parent / "refs"


def test_a_stored_card_with_another_total_is_removed_with_its_picture_when_met(world):
    """以前存錯的一筆：key 是「raichu|036/128」，印在卡上的是 36/108。別的筆不動。"""
    wrong = {"id": "xy12-36", "name": "Raichu", "number": "036/128", "file": "xy12-36.jpg", "set_id": "xy12", "set_code": "EVO", "printed": "36/108"}
    keep = [{"id": "me02.5-238", "name": "Team Rocket's Mimikyu", "number": "238/217", "file": "k.jpg", "printed": "238/217"},
            {"id": "xyp-XY04", "name": "Sylveon", "number": "XY04", "file": "s.jpg", "printed": "XY04"}, {"id": "old-1", "name": "Old", "number": "1/99", "file": "o.jpg"}, PROMO]
    _refs(wrong, *keep)
    for e in [wrong] + keep[:3]:
        (reference.REFS / e["file"]).write_bytes(b"x")
    assert reference.official_entry("036/128", ["rachu"]) is None and reference.entry_by_id("xy12-36") is None
    assert _stored() == sorted(e["id"] for e in keep) and not (reference.REFS / "xy12-36.jpg").exists() and all((reference.REFS / e["file"]).exists() for e in keep[:3])
    pic, info, _ = _card(world, _read())
    assert info["name"] == "Pikachu" and pic["id"] == "30th-036"


def test_a_name_taken_from_the_removed_card_does_not_come_back_through_another_scan(world, monkeypatch):
    old = {"card": {"name": "Raichu", "number": "036/128", "name_by": "official", "official_id": "xy12-36"}}
    monkeypatch.setattr(scan.store, "all_ids", lambda: ["a", "b"])
    monkeypatch.setattr(scan.store, "load", lambda sid: old)
    world["fail"]["cards?localId=036"] = http_error(429)
    idn = _read()
    info = scan.card_name({**idn, "official": reference.official(None, None, idn)}, None, "b")
    assert info["name"] == "rachu"


# ---------------------------------------------------------------- G-4：第 14 輪最後檢查時改壞了也沒有測試發現的地方

@pytest.mark.parametrize("ax,mm,word", [("lr", 0.2, "右"), ("lr", -0.2, "左"), ("tb", 0.2, "下"), ("tb", -0.2, "上")])
def test_the_direction_word_follows_the_sign(ax, mm, word):
    r = frameless.record(ax, mm, 0.16, 2.5, "picture", "show")
    assert "印刷偏%s 0.20 mm" % word in r["text"]
    assert (r["pct"] > 50) is (mm > 0)


def _strips(monkeypatch, tmp_path, slab_info):
    """整條 analyse_face 走一次（掃光那一步是假的），回傳 (那一面, 掃光拿到的 strip["rim"])。"""
    seen = []
    monkeypatch.setattr(scan, "_sweep_views", lambda *a: [])

    def sweep(path, rgb, loc, face, strip=None):
        seen.append(strip["rim"])
        return {"ok": True, "warnings": [], "quality": {}}, {"candidates": [], "stains": [], "glint": {}, "rim": [
            {"x_mm": 0.2, "y_mm": 40.0, "w_mm": 0.3, "h_mm": 1.0, "zone": "edge", "where": "left", "score": 3.0, "halves": True, "explained": None}]}
    monkeypatch.setattr(scan, "_sweep", sweep)
    _analyse(monkeypatch, tmp_path, {"face": "back", "back_design": "onepiece"})
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: slab_info)
    p = next(tmp_path.glob("*/upload/back.jpg"))
    (p.parent / "back_sweep.mov").write_bytes(b"")
    return scan.analyse_face(p, "back", p.parent / "back_sweep.mov", p.parent.parent), seen


def test_the_scan_lists_the_strip_marks_of_a_raw_card(monkeypatch, tmp_path):
    d, seen = _strips(monkeypatch, tmp_path, None)
    assert d["ok"] and seen == [True] and [m["id"] for m in d["rim"]] == ["rim-back-1"]


def test_the_scan_never_looks_for_strip_marks_through_a_slab(monkeypatch, tmp_path):
    d, seen = _strips(monkeypatch, tmp_path, {"in_slab": True, "grader": "PSA", "grade": 10, "cert": "123456789", "why": "x", "geometry_confidence": 0.9})
    assert d["in_slab"] and seen == [False] and "rim" not in d


@pytest.mark.parametrize("share,inliers,ok", [(0.41, 251, True), (0.39, 900, False), (0.90, 249, False)])
def test_a_weak_match_with_the_picture_is_refused(tmp_path, monkeypatch, share, inliers, ok):
    img, loc = bare()
    e = [picture(tmp_path / "p.png", art())]
    real = reference._align

    def align(im, t):
        al = real(im, t)
        return dict(al, patches=int(np.ceil(share * len(t["patches"]))) if ok else int(share * len(t["patches"])), inliers=inliers)
    monkeypatch.setattr(reference, "_align", align)
    c = front(img, loc, e)
    assert (c["picture"]["why"], {r["use"] for r in c["axes"].values()}) == ((None, {"show"}) if ok else ("no_match", {"none"}))


def test_a_counted_reading_stays_ahead_of_a_shown_one_of_a_higher_rung():
    a, b = axes_cen((46, "cap", "partial"), (50, "cap", "picture_frame"))["axes"], axes_cen((60, "show", "frame"), (60, "show", "frame"))["axes"]
    for pair in ([a, b], [b, a]):
        m = frameless.merge(pair)
        assert [(m[x]["pct"], m[x]["use"], m[x]["source"]) for x in ("lr", "tb")] == [(46, "cap", "partial"), (50, "cap", "picture_frame")]


def test_printings_of_one_number_that_disagree_give_no_reading(tmp_path):
    """同一個圖、框偏得不一樣的兩個版本：兩張都對得上照片，讀出來會差 0.5 mm，所以都不拿來用。"""
    img, loc = bare()
    a, b = picture(tmp_path / "a.png", art()), picture(tmp_path / "b.png", moved(art(), 0.5, 0.0))
    assert abs(front(img, loc, [a])["axes"]["lr"]["mm"] - front(img, loc, [b])["axes"]["lr"]["mm"]) > 0.4
    c = front(img, loc, [a, b])
    assert c["picture"]["why"] == "several" and all(r["use"] == "none" and r["pct"] is None for r in c["axes"].values())


def test_an_unreliable_side_keeps_an_error_of_a_quarter_millimetre(monkeypatch):
    img, loc = shoot(frame(art(), (2.9, 2.3, 2.5, 2.8)))
    fake_moves(monkeypatch, tb={"bottom": 0.1})
    assert front(img, loc)["axes"]["tb"]["sigma_mm"] == 0.25


def _zoomed(k):
    h, w = art().shape[:2]
    return cv2.warpAffine(art(), np.array([[k, 0, (1 - k) * w / 2], [0, k, (1 - k) * h / 2]]), (w, h), borderMode=cv2.BORDER_REFLECT)


def test_a_picture_scaled_evenly_gives_no_reading_and_with_a_moving_side_blames_the_outline(tmp_path, monkeypatch):
    img, loc = bare()
    e = [picture(tmp_path / "z.png", _zoomed(0.96))]
    assert {(r["use"], r["why"]) for r in front(img, loc, e)["axes"].values()} == {("none", "scale")}
    fake_moves(monkeypatch, tb={"bottom": 0.4})
    assert {r["why"] for r in front(img, loc, e)["axes"].values()} == {"outline"}


def test_one_piece_shares_use_the_width_of_its_own_frame(tmp_path):
    img, loc = bare()
    r = front(img, loc, [picture(tmp_path / "op.png", art())], "onepiece")["axes"]["lr"]
    assert r["border_mm"] == 2.77 and r["pct"] == pytest.approx(50 + 50 * r["mm"] / 2.77)


def test_the_watermark_band_of_a_sample_picture_is_not_compared(tmp_path):
    e = picture(tmp_path / "s.png", art())
    y = lambda sample: np.array([p[1] for p in frameless.load_picture(e["path"], sample)["target"]["patches"]]) / reference.WORK_PPM
    inside = lambda v: int(((v > 37) & (v < 50.5)).sum())
    assert inside(y(False)) > 20
    frameless._pics.clear()
    assert inside(y(True)) == 0


def test_a_side_needs_eight_patches_and_follows_the_bent_edge(monkeypatch):
    n = np.linspace(10, 78, 8)
    b = np.c_[np.tile([2.0, 3.0], 4), n]
    M = np.tile(np.eye(2), (8, 1, 1))
    gain = lambda k, loc: frameless._side_gain(b[:k], b[:k] + [0.1, 0], np.ones(k), M[:k], loc, "left")
    assert gain(8, {}) == pytest.approx(0.1) and gain(7, {}) is None
    monkeypatch.setattr(card, "edge_offset", lambda loc, side, at: np.full(len(at), 0.2))
    assert gain(8, {"edge_curve": 1}) == pytest.approx(0.3)


def test_no_frame_lines_are_drawn_when_one_axis_came_from_a_picture(monkeypatch, tmp_path):
    drawn = []
    monkeypatch.setattr(scan, "_frame_quad", lambda c: drawn.append(1) or [])
    c = axes_cen((50.5, "cap", "partial"), (50.5, "cap", "picture_frame"))
    assert c["ok"]
    monkeypatch.setattr(scan.frameless, "back", lambda *a: copy.deepcopy(c))
    d, _, _ = _analyse(monkeypatch, tmp_path, {"face": "back", "back_design": "onepiece"})
    assert d["ok"] and drawn == [] and "frame_quad" not in d


def test_a_piece_whose_colour_fades_towards_the_line_is_not_a_frame():
    """印刷框外面是單一顏色：從切邊到線顏色慢慢變的（25 mm 一段，左右都有）是圖案。"""
    tex = frame(art(), (2.2, 2.8, 2.5, 2.5), {**BARE_TB, "left": (30, 55), "right": (30, 55)})
    assert centering.partial_axis(*shoot(tex), "lr") is not None
    a, z, w = int(30 * TEX), int(55 * TEX), tex.shape[1]
    for span, k in ((np.s_[a:z, :int(2.2 * TEX)], 1), (np.s_[a:z, w - int(2.8 * TEX):], -1)):
        tex[span] = np.array([0.93, 0.80, 0.20]) * np.linspace(0.55, 1, tex[span].shape[1])[::k][None, :, None]
    assert centering.partial_axis(*shoot(tex), "lr") is None


def test_a_fading_border_overexposed_over_half_its_length_is_refused():
    """上邊有 40 mm 過曝：剩下不到六成看得清楚，不讀。"""
    c = frameless.back(*shoot(np.clip(synth.add_band(gradient((3.6, 3.0, 3.5, 3.4)), 6, 0, 46, 8, gain=2.6), 0, 1)), "pokemon-ja")
    assert c["axes"]["tb"]["use"] == "none"


def _strip_mark(score, col=5):
    return {"r": np.array([16, 17]), "c": np.array([col, col + 1]), "deep": 0.1, "score": score, "ex": 30.0}


def _found(monkeypatch, marks, dark=()):
    """rim.find 只看「列不列」那一步：記號是手做的，dark = 每一格都看不到的位置（沿邊第幾個取樣）。"""
    n, step = 40, rim.STEP
    strip = {"x": np.full(n, 0.0), "y": 40 + np.arange(n) * step, "nx": np.ones(n), "ny": np.zeros(n), "step": step, "zone": np.array(["left"] * n), "print": None}
    p, m = 10, 2.0
    out = np.zeros((920, 670), bool)
    for k in dark:
        out[int((40 + k * step + m) * p)] = True
    monkeypatch.setattr(rim, "_marks", lambda F: (marks, F, 0, 0.1))
    return len(rim.find([np.zeros((920, 670, 3), np.uint8)] * 4, [out] * 4, strip, p, m))


def test_strip_marks_under_the_limit_or_where_no_frame_could_see_are_not_listed(monkeypatch):
    assert _found(monkeypatch, [_strip_mark(1.6)]) == 1 and _found(monkeypatch, [_strip_mark(1.4)]) == 0
    assert _found(monkeypatch, [_strip_mark(1.6)], dark=range(40)) == 0 and _found(monkeypatch, [_strip_mark(1.6)], dark=range(30, 40)) == 1


def test_a_white_that_does_not_reach_the_cut_is_not_an_edge_mark():
    D = rim.D
    Q = np.full((len(D), 3000, 3), 0.03, np.float32) + np.random.default_rng(0).normal(0, 0.0005, (len(D), 3000, 3)).astype(np.float32)

    def n(a, b):
        q = Q.copy()
        q[(D >= a) & (D <= b), 500:520] = 0.9
        return len(rim._find(q, 0.05, rim.BANDS[1]))
    assert n(0, 0.3) == 1 and n(0.25, 0.6) == 0


@pytest.mark.parametrize("share,printed", [(0.49, False), (0.5, True), (None, False)])
def test_a_strip_mark_is_called_print_only_when_the_picture_explains_half(share, printed):
    m = {"x_mm": 0.2, "y_mm": 40.0, "w_mm": 0.3, "h_mm": 1.0, "zone": "edge", "where": "left", "score": 3.0, "halves": True, "explained": share}
    assert scan._rim([m], [], [], "front")[0]["print"] is printed


def test_the_calibration_record_keeps_a_face_with_only_one_direction():
    r = result("20990101-000001-aa01", {"front": face(centering=axes_cen((46, "cap", "partial"), (52, "show", "picture"))), "back": face()})
    got = cards._local_record(r, None, {"grade": 9})["centring"]["front"]
    assert got["axes"]["lr"]["pct"] == pytest.approx(46)


def test_a_fading_back_keeps_its_own_error_in_the_combined_centring():
    c = dict(cen(), soft=True, lr_sigma=0.9, tb_sigma=1.5)
    got = blacklabel.card_centring([("s", {"faces": {"front": face(), "back": face(centering=c)}})], {})["back"]
    assert (got["s_lr"], got["s_tb"]) == (0.9, 1.5)


# ---------------------------------------------------------------- G-5：「一路白到切邊」只給新找到的

def test_a_lit_edge_the_old_rule_also_saw_keeps_its_old_label(monkeypatch):
    """切邊上一路細細的亮線（lit_edge，不判）：第 14 輪以前就看得到同一條，標記照舊，不寫「一路白到切邊」。"""
    def line(tex, rng):
        tex = tex.copy()
        tex[int(40 * TEX):int(45 * TEX), -int(0.13 * TEX):] = 0.95
        return tex
    monkeypatch.setattr(damage, "LIT_THICK_MM", 9.0)                              # 直邊的白都當成亮線
    d = damage.detect(*make(ops=(line,)))
    lit = [c for c in d["unjudged"] if c.get("lit_edge") and c["where"] == "right"]
    assert len(lit) == 1 and not lit[0].get("own_spark") and (lit[0]["class"], lit[0]["class_text"]) == ("damage", "傷痕"), lit
