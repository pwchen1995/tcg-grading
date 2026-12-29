"""認卡靠圖（第 7d 輪）：照片的印刷對得上官方圖才算。只用編的圖、不連網，乾淨的 checkout 也會跑（不需要 photos/、Vision）。"""
import json

import cv2
import numpy as np
import pytest

from tcg_grader import reference


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def no_network(url):
        raise AssertionError("測試不可以連網：" + url)
    monkeypatch.setattr(reference, "_http", no_network)
    monkeypatch.setattr(reference, "ONLINE", False)


# ---------------------------------------------------------------- 認卡靠圖：照片的印刷對得上官方圖才算（第 7d 輪）

def _art(seed):
    """一張編的官方圖（600 × 825，和 TCGdex 一樣大）：每個 seed 的線條、色塊不一樣。"""
    rng = np.random.default_rng(seed)
    img = np.full((825, 600, 3), 235, np.uint8)
    for _ in range(160):
        p = tuple(int(v) for v in rng.integers(0, [600, 825]))
        q = tuple(int(v) for v in rng.integers(0, [600, 825]))
        col = tuple(int(v) for v in rng.integers(0, 200, 3))
        (cv2.line(img, p, q, col, int(rng.integers(1, 4))) if rng.random() < 0.6 else
         cv2.circle(img, p, int(rng.integers(5, 40)), col, -1))
    return img


def _shot(art):
    """App 拍的轉正照片（WORK_PPM，float RGB）：亮一點、糊一點、有雜訊，印刷和官方圖一樣。"""
    img = cv2.resize(cv2.cvtColor(art, cv2.COLOR_BGR2RGB), reference._size(), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    img = cv2.GaussianBlur(img * 0.9 + 0.06, (0, 0), 0.8) + np.random.default_rng(1).normal(0, 0.01, img.shape).astype(np.float32)
    return img.clip(0, 1)


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    """refs/ 換成編的三張官方圖（同一個系列 tst，總張數 100）：138、188（不同的圖），另一個系列的 X1。照片是 138。"""
    monkeypatch.setattr(reference, "REFS", tmp_path)
    for m in (reference._ref_cache, reference._photo_cache):
        m.clear()
    monkeypatch.setattr(reference, "_missed", set())
    arts = {"tst-138": _art(1), "tst-188": _art(2), "oth-X1": _art(3)}
    idx = {}
    for cid, name, num in (("tst-138", "Madeup Mon", "138/100"), ("tst-188", "Other Mon", "188/100"), ("oth-X1", "Third Mon", "X1")):
        cv2.imwrite(str(tmp_path / (cid + ".jpg")), arts[cid])
        idx[reference._key(name, num)] = {"id": cid, "name": name, "number": num, "source": "TCGdex", "url": "u", "file": cid + ".jpg", "size": [600, 825]}
    (tmp_path / "index.json").write_text(json.dumps(idx))
    memo = {"img": _shot(arts["tst-138"])}
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc: memo)
    yield idx, memo, arts
    for m in (reference._ref_cache, reference._photo_cache):
        m.clear()


def _idn(name, number):
    return {"face": "front", "name": name, "number": number}


def test_identity_by_picture_accepts_the_right_card_and_keeps_its_official_name(made_up):
    got = reference.official(None, None, _idn("Madeop Mcn", "138/100"))                 # 卡名讀錯（相似度不到 NAME_MATCH）也認得出來
    assert got["verified"] and (got["id"], got["name"], got["number"], got["by"]) == ("tst-138", "Madeup Mon", "138/100", "number")
    assert got["share"] >= reference.MATCH_SHARE


def test_identity_by_picture_refuses_a_card_whose_print_does_not_align(made_up):
    idx, memo, arts = made_up
    other = idx[reference._key("Other Mon", "188/100")]
    got = reference.official(None, None, _idn("Third Mon", "X1"), hints=[other])          # 照片是 138：X1、188 的圖都對不上
    assert got == {"verified": False, "misread": True, "number": "X1", "lookup": "done"}
    memo.pop("official")
    memo["img"] = _shot(_art(9))                                                         # refs/ 裡沒有的卡，讀到 138
    got = reference.official(None, None, _idn("Madeup Mon", "138/100"), hints=[other])
    assert got == {"verified": False, "misread": True, "number": "138/100", "lookup": "done"} and "official_ref" not in memo


def test_misread_number_recovers_through_the_collection(made_up):
    idx, memo, arts = made_up
    right = idx[reference._key("Madeup Mon", "138/100")]
    got = reference.official(None, None, _idn("Madeup Mcn", "188/100"), hints=[idx[reference._key("Third Mon", "X1")], right])
    assert got["verified"] and got["id"] == "tst-138" and got["by"] == "hint" and got["number"] == "138/100"


def test_misread_number_recovers_through_a_confusable_digit_without_network(made_up, monkeypatch):
    got = reference.official(None, None, _idn("Madeup Mcn", "188/100"))                # ONLINE 關著：只用 refs/ 已經有的 138
    assert got["verified"] and got["id"] == "tst-138" and got["by"] == "digit"


def test_confusable_digit_downloads_have_a_hard_limit(made_up, monkeypatch):
    idx, memo, arts = made_up
    memo["img"] = _shot(_art(9))                                                         # 一張 refs/ 裡沒有的卡
    asked = []

    def fetch(set_id, local, number):
        asked.append((set_id, local, number))
        return None
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "fetch_card", fetch)
    got = reference.official(None, None, _idn("Other Mon", "188/100"))
    assert not got["verified"] and got["misread"]
    assert len(reference._guesses("188/100")) > reference.MAX_GUESS_FETCH and len(asked) == reference.MAX_GUESS_FETCH
    assert all(s == "tst" and n.endswith("/100") for s, _, n in asked)                  # 同一個系列、同樣的總張數；138 已經在 refs/，不用下載
    assert ("tst", "138", "138/100") not in asked


def test_fetch_card_sends_only_the_set_and_number(made_up, monkeypatch):
    seen = []

    def fake(url):
        seen.append(url)
        if len(seen) == 1:
            return json.dumps({"id": "tst-168", "localId": "168", "name": "Made Mon", "image": "https://example.invalid/t/168"}).encode()
        return cv2.imencode(".jpg", _art(4))[1].tobytes()
    monkeypatch.setattr(reference, "_http", fake)
    e = reference.fetch_card("tst", "168", "168/100")
    assert seen[:2] == [reference.TCGDEX + "/tst-168", "https://example.invalid/t/168/high.jpg"]
    assert all(u in (reference.TCGDEX + "/tst-168", reference.TCGDEX_SETS + "/tst") for u in seen[2:])   # 第 10 輪：身分（系列資料）也只送 id
    assert e["id"] == "tst-168" and reference.entry_by_id("tst-168")["number"] == "168/100"


def test_compare_never_uses_an_official_image_that_does_not_align_and_blames_the_number(made_up, monkeypatch):
    idx, memo, arts = made_up
    memo["img"] = _shot(_art(9))
    monkeypatch.setattr(reference, "identify", lambda rgb, loc: _idn("Madeup Mon", "138/100"))
    out = reference.compare(None, None)
    assert out["reference"] is None and out["align"] is None
    assert out["notes"] == ["沒有可以比的參考：對不上編號 138/100 的官方圖，編號可能讀錯了"]
    assert "反光" not in out["notes"][0]


def test_a_same_art_reprint_in_the_collection_needs_the_read_number_or_name_to_agree(made_up):
    idx, memo, arts = made_up
    cv2.imwrite(str(reference.REFS / "rep-999.jpg"), arts["tst-138"])                   # 同一張圖的再版：編號、卡名都不一樣
    reprint = {"id": "rep-999", "name": "Reprint Mon", "number": "999/500", "source": "TCGdex", "url": "u", "file": "rep-999.jpg", "size": [600, 825]}
    got = reference.official(None, None, _idn("Madeup Mon", "455/100"), hints=[reprint])   # 讀到的編號、卡名都對不上再版
    assert got == {"verified": False, "misread": False, "number": "455/100", "lookup": "done"}
    memo.pop("official")
    got = reference.official(None, None, _idn("Reprint Mcn", "455/100"), hints=[reprint])  # 卡名像：照舊認
    assert got["verified"] and got["id"] == "rep-999" and got["by"] == "hint"
    memo.pop("official")
    got = reference.official(None, None, _idn("Xyz", "989/500"), hints=[reprint])          # 編號只差一個常看錯的數字（8 ↔ 9 不算，0 ↔ 8 算）
    assert not got["verified"]
    memo.pop("official")
    got = reference.official(None, None, _idn("Xyz", "999/500"), hints=[reprint])
    assert got["verified"] and got["by"] == "hint"


@pytest.mark.parametrize("share, ok", [(0.39, False), (0.41, True)])
def test_a_wrong_card_just_under_the_match_share_is_refused(made_up, monkeypatch, share, ok):
    monkeypatch.setattr(reference, "_align", lambda img, target: {"patches": int(round(share * len(target["patches"])))})
    got = reference.official(None, None, _idn("Madeup Mon", "138/100"))
    assert got["verified"] is ok


def test_confusable_digits_are_exactly_the_measured_ones():
    assert reference._guesses("288/217") == ["238/217", "268/217", "208/217", "283/217", "286/217", "280/217"]
    assert reference._guesses("MEP 110") == ["MEP 710", "MEP 170", "MEP 118"]


def test_guess_downloads_stop_at_four_and_a_failed_guess_is_not_asked_again(made_up, monkeypatch):
    idx, memo, arts = made_up
    memo["img"] = _shot(_art(9))
    asked = []
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "fetch_card", lambda set_id, local, number: asked.append(number))
    reference.official(None, None, _idn("Other Mon", "188/100"))
    first = list(asked)
    assert len(first) == 4
    memo.pop("official")
    reference.official(None, None, _idn("Other Mon", "188/100"))
    assert asked[4:] and not set(asked[4:]) & set(first)


def test_fetch_card_refuses_a_card_whose_number_is_not_the_one_asked(made_up, monkeypatch):
    monkeypatch.setattr(reference, "_http", lambda url: json.dumps(
        {"id": "tst-168", "localId": "169", "name": "Made Mon", "image": "https://example.invalid/t/169"}).encode())
    assert reference.fetch_card("tst", "168", "168/100") is None and reference.entry_by_id("tst-168") is None


def test_prepared_official_images_kept_in_memory_are_capped(made_up, monkeypatch):
    idx, memo, arts = made_up
    monkeypatch.setattr(reference, "REF_CACHE", 2)
    for e in idx.values():
        reference._ref_of(e)
    assert len(reference._ref_cache) == 2


def test_compare_does_not_state_its_own_blind_area_next_to_the_mask(made_up, monkeypatch):
    # 第 7e 輪 P-4：同一頁上 damage 的遮罩說 42% 看不出小白點，參考比對又說「反光／閃膜區共 36 mm²，這些地方判不了」：
    # 判不了的地方只講一個數字（glare_percent，參考比對信得過時它的反光區已經合進去）
    from tcg_grader import card
    idx, memo, arts = made_up
    img = _shot(arts["tst-138"])
    h, w = img.shape[:2]
    img[h // 3:h // 2, w // 3:w // 2] = 1.0                                             # 一大片過曝：官方圖沒有的閃膜／反光區
    memo["img"] = img
    loc = {"edge_curve": {s: {"pos_mm": [0.0, 100.0], "offset_mm": [0.0, 0.0]} for s in ("top", "bottom", "left", "right")},
           "corner_curve": {c: {"angle_deg": [0.0, 90.0], "radius_mm": [card.CORNER_R_MM] * 2} for c in ("TL", "TR", "BR", "BL")}, "px_per_mm": 20.0}
    monkeypatch.setattr(reference, "identify", lambda rgb, loc: _idn("Madeup Mon", "138/100"))
    out = reference.compare(None, loc)
    assert out["reference"]["source"] == "TCGdex" and any(z["kind"] == "holo" for z in out["zones"])   # 反光區照樣標（信得過時合進遮罩）
    assert not any("判不了" in n or "mm²" in n for n in out["notes"]), out["notes"]
    assert out["reference"]["file"] == "tst-138.jpg"      # 第 16 輪：只有檔名，會送到手機


# ---------------------------------------------------------------- 卡的身分：正式卡名、系列、編號（第 10 輪 N-001）
# 資料庫的回應是 tests/data/identity/ 裡從 TCGdex 存下來、只留用到的欄位的 JSON；_http 換成讀這些檔（不連網）。

import urllib.parse
from pathlib import Path

from tcg_grader import cards, scan, store

DB = Path(__file__).parent / "data" / "identity"


@pytest.fixture
def db(tmp_path, monkeypatch):
    """refs/ 換成空的暫存資料夾；_http 讀 tests/data/identity/ 的檔，沒有的當成 404。回傳送出去的網址清單。"""
    monkeypatch.setattr(reference, "REFS", tmp_path / "refs")
    for m in (reference._ref_cache, reference._photo_cache):
        m.clear()
    monkeypatch.setattr(reference, "_missed", set())
    monkeypatch.setattr(reference, "_setlist_asked", [False])
    seen = []

    def fake(url):
        seen.append(url)
        tail = urllib.parse.unquote(url.rsplit("/", 1)[1])
        if url.endswith("/high.jpg"):
            return cv2.imencode(".jpg", _art(5))[1].tobytes()
        if url == reference.TCGDEX_SETS:                                                 # 第 14b 輪 G-3：系列清單（這裡沒有總張數對的系列）
            return b"[]"
        if url.startswith(reference.TCGDEX_SETS + "/"):
            f = DB / ("set-%s.json" % tail)
        elif "?" in url:
            f = DB / ("list-%s.json" % urllib.parse.parse_qs(url.split("?", 1)[1])["localId"][0])
        else:
            f = DB / ("card-%s.json" % tail)
        if not f.exists() and "?" in url:
            return b"[]"                                                                 # 這個編號沒有任何卡：空的清單
        if not f.exists():
            raise OSError("404 " + url)
        return f.read_bytes()
    monkeypatch.setattr(reference, "_http", fake)
    yield seen
    for m in (reference._ref_cache, reference._photo_cache):
        m.clear()


def test_a_database_card_without_a_picture_still_gives_its_identity(db):
    # MEP 110：TCGdex 有這張卡的資料、沒有圖。以前整筆被丟掉，所以 Umbreon ex 一直沒有身分
    e = reference.fetch_reference("Umbreon ex", "MEP 110")
    assert e["id"] == "mep-110" and e["file"] is None and e["url"] is None
    assert (e["set_name"], e["set_code"], e["printed"], e["rarity"]) == ("MEP Black Star Promos", "MEP", "110", "Promo")
    assert e["year"] is None                                                             # promo 系列開始的年份（2025）不是這張卡的
    ident = reference.card_identity(reference.entry_by_id("mep-110"), "number+name", "MEP 110")
    assert ident["confirmed_by"] == "number+name" and ident["source_id"] == "mep-110" and ident["source"] == "TCGdex"
    full = reference.with_note(ident)
    assert full["year"] == 2026 and full["note_short"] == "30 週年紀念 promo" and "Night 盒" in full["note"] and len(full["note_sources"]) >= 2
    # 沒有圖的筆不會弄壞比對：沒有參考圖、不去猜看錯的數字、不說編號讀錯
    assert reference._ref_of(e) is None
    memo = {"img": _shot(_art(9))}
    db.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(reference, "_memo", lambda rgb, loc: memo)
        mp.setattr(reference, "identify", lambda rgb, loc: _idn("Umbreon ex", "MEP 110"))
        mp.setattr(reference, "ONLINE", True)
        assert reference.official(None, None, _idn("Umbreon ex", "MEP 110")) == {"verified": False, "misread": False, "number": "MEP 110", "lookup": "done"}
        out = reference.compare(None, None)
    assert db == [] and out["reference"] is None and out["notes"] == ["沒有可以比的參考：認不出是哪一張卡，或這張卡沒有官方圖"]


def test_a_set_card_gets_set_name_printed_code_number_and_rarity(db):
    e = reference.fetch_card("me02.5", "238", "238/217")
    ident = reference.card_identity(e, "picture", "238/217")
    assert (ident["name"], ident["set_name"], ident["set_code"], ident["number"], ident["rarity"], ident["year"]) == \
        ("Team Rocket's Mimikyu", "Ascended Heroes", "ASC", "238/217", "Illustration Rare", 2026)
    assert ident["source_url"] == reference.TCGDEX + "/me02.5-238"
    sets = [u for u in db if u.startswith(reference.TCGDEX_SETS)]
    assert sets == [reference.TCGDEX_SETS + "/me02.5"]
    db.clear()
    reference.fetch_card("me02.5", "288", "288/217")                                     # 同一個系列的第二張：系列不用再查
    assert not [u for u in db if u.startswith(reference.TCGDEX_SETS)]


def test_printed_set_codes_map_to_set_ids_from_the_cache_only(db):
    for sid, local, number in (("me02.5", "238", "238/217"), ("xyp", "XY04", "XY04")):
        reference.fetch_card(sid, local, number)
    reference.fetch_reference("Umbreon ex", "MEP 110")
    db.clear()
    assert reference.set_id_for("ASC") == "me02.5" and reference.set_id_for("mep") == "mep" and reference.set_id_for("XYP") == "xyp"
    assert reference.set_id_for("ZZZ") is None and reference.set_id_for(None) is None and db == []


def test_a_card_the_database_does_not_have_keeps_the_reading_and_invents_nothing(db):
    assert reference.fetch_reference("Madeup Mon", "MEP 999") is None
    got = scan.card_identity({"name": "Madeup Mon", "number": "MEP 999"}, {"verified": False, "misread": False, "number": "MEP 999"}, "MEP 999")
    assert got == reference.unknown_identity("Madeup Mon", "MEP 999", "offline")          # 修復輪 R3-5：測試裡沒連網，頁面講「這次沒有連上資料庫查」
    assert got["confirmed_by"] is None and got["set_name"] is None and got["year"] is None and got["source_id"] is None
    assert reference.short_label(reference.with_note(got)) == "MEP 999"


def test_tcg_pocket_cards_are_dropped(db):
    e = reference.fetch_reference("Umbreon ex", "112")                                   # A4-112 是 Pocket 的數位卡，ex10-112 是實體卡
    assert e["id"] == "ex10-112"
    assert all("A4-112" not in u for u in db)
    assert reference.fetch_reference("Meowscarada", "MEP 110") is None                   # B2a-110 沒有圖、卡名一樣，也是 Pocket


def test_an_image_less_card_needs_the_name_and_the_read_code(db):
    assert reference.fetch_reference("Umbreon VMAX", "MEP 110") is None                  # 沒有圖可以比：只有一張也要卡名像
    reference.fetch_reference("Umbreon ex", "MEP 110")
    e = reference.entry_by_id("mep-110")
    assert reference.card_identity(e, "number+name", "SVP 110") is None                  # 讀到的系列代號不一樣
    assert reference.card_identity(e, "number+name", "110/118") is None                  # 卡上沒有印總張數
    assert reference.card_identity(e, "number+name", "MEP 111") is None


def test_the_picture_confirms_the_artwork_and_the_number_decides_the_printing(db):
    e = reference.fetch_card("me02.5", "238", "238/217")
    assert reference.card_identity(e, "picture", "288/217")["confirmed_by"] == "picture"   # 只差一個常看錯的數字（2bb3 讀成 288）
    assert reference.card_identity(e, "picture", "455/217") is None                      # 同一張圖、編號不一樣：版本不能確定
    assert reference.card_identity(e, "picture", "238/218") is None
    assert reference.card_identity(e, "picture", None) is None


def test_a_misread_number_that_is_a_real_other_card_is_not_taken(db):
    # 2bb3 的編號讀成 288/217，那是真的一張卡（Fezandipiti ex）：卡名不像，有圖可以比，所以不能當成「編號和卡名找到的」
    fez = reference.fetch_card("me02.5", "288", "288/217")
    assert reference.official_entry("288/217", ["Team Rodkstte Mimikyu"]) is None
    got = scan.card_identity({"name": "Team Rodkstte Mimikyu", "number": "288/217", "official_id": fez["id"], "verified": False},
                             {"verified": False, "misread": True, "number": "288/217"}, "288/217")
    assert got["confirmed_by"] is None and got["source_id"] is None
    right = reference.fetch_card("me02.5", "238", "238/217")
    got = scan.card_identity({"name": "Team Rocket's Mimikyu", "number": "238/217", "official_id": right["id"], "verified": True},
                             {"verified": True, "id": right["id"], "name": right["name"], "number": "238/217", "by": "hint"}, "288/217")
    assert got["confirmed_by"] == "picture" and got["number"] == "238/217"


def test_a_failed_lookup_never_blanks_a_stored_identity(db, monkeypatch):
    reference.fetch_reference("Umbreon ex", "MEP 110")
    stored = reference.card_identity(reference.entry_by_id("mep-110"), "number+name", "MEP 110")
    monkeypatch.setattr(reference, "REFS", reference.REFS.parent / "empty")              # 新的 refs/ 是空的、又沒有網路
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "_http", lambda url: (_ for _ in ()).throw(OSError("離線")))
    reference._missed.clear()
    assert reference._lookup("Umbreon ex", "MEP 110") is None                            # 查的時候網路斷了
    got = scan.card_identity({"name": "Umbreon ex", "number": "MEP 110"}, {"verified": False, "misread": False, "number": "MEP 110"},
                             "MEP 110", was=stored)
    assert got == stored


def test_an_old_index_entry_is_completed_online_and_kept_when_offline(db, monkeypatch):
    reference.REFS.mkdir(parents=True)
    old = {"id": "xyp-XY04", "name": "Sylveon", "number": "XY04", "source": "TCGdex", "url": "u", "file": "xyp-XY04.jpg", "size": [600, 825]}
    (reference.REFS / "index.json").write_text(json.dumps({"sylveon|xy04": old}))
    got = reference.card_identity(reference.entry_by_id("xyp-XY04"), "picture", "XY04")   # ONLINE 關著：不連網，用手上有的
    assert db == [] and got["confirmed_by"] == "picture" and got["set_name"] is None and got["number"] == "XY04"
    monkeypatch.setattr(reference, "ONLINE", True)
    real = reference._http
    monkeypatch.setattr(reference, "_http", lambda url: (_ for _ in ()).throw(OSError("離線")))
    assert reference.card_identity(reference.entry_by_id("xyp-XY04"), "picture", "XY04")["set_name"] is None
    assert reference.entry_by_id("xyp-XY04") == old                                      # 查不到：index 那一筆原樣留著
    monkeypatch.setattr(reference, "_http", real)
    got = reference.card_identity(reference.entry_by_id("xyp-XY04"), "picture", "XY04")
    assert (got["set_name"], got["set_code"], got["number"], got["rarity"], got["year"]) == ("XY Black Star Promos", "XYP", "XY04", "Promo", None)
    assert reference.entry_by_id("xyp-XY04")["file"] == "xyp-XY04.jpg" and reference.entry_by_id("xyp-XY04")["set_name"] == "XY Black Star Promos"
    assert all(u in (reference.TCGDEX + "/xyp-XY04", reference.TCGDEX_SETS + "/xyp") for u in db)


def test_no_network_when_online_is_off(db, monkeypatch):
    monkeypatch.setattr(reference, "_http", lambda url: (_ for _ in ()).throw(AssertionError("不可以連網：" + url)))
    assert reference._lookup("Umbreon ex", "MEP 110") is None
    got = scan.card_identity({"name": "Umbreon ex", "number": "MEP 110"}, None, "MEP 110")
    assert got["confirmed_by"] is None


def test_short_labels_for_the_three_real_cards_and_a_long_set_name(db):
    reference.fetch_reference("Umbreon ex", "MEP 110")
    reference.fetch_card("me02.5", "238", "238/217")
    reference.fetch_card("xyp", "XY04", "XY04")
    lab = lambda cid, by, read: reference.short_label(reference.with_note(reference.card_identity(reference.entry_by_id(cid), by, read)))
    assert lab("xyp-XY04", "picture", "XY04") == "XY04 · XY Black Star Promos"           # 編號自己帶字頭：不再加代號 XYP
    assert lab("mep-110", "number+name", "MEP 110") == "MEP 110 · 30 週年紀念 promo"
    assert lab("me02.5-238", "picture", "238/217") == "ASC 238/217 · Ascended Heroes"
    long = dict(reference.unknown_identity("X", "12/99"), confirmed_by="picture", set_code="ABC", set_name="A Very Long Expansion Name Indeed")
    got = reference.short_label(long)
    assert len(got) == reference.LABEL_MAX and got.endswith("…") and got.startswith("ABC 12/99 · A Very")
    assert reference.short_label(None) == "" and reference.short_label(reference.unknown_identity("X", None)) == ""


def test_the_card_record_carries_identity_and_an_owner_name_survives_a_rescan(tmp_path, monkeypatch, db):
    root = tmp_path / "scans"
    root.mkdir()
    monkeypatch.setattr(store, "ROOT", root)
    cards._CACHE.clear()
    cards._MERGE.clear()
    reference.fetch_reference("Umbreon ex", "MEP 110")
    nn = reference.card_identity(reference.entry_by_id("mep-110"), "number+name", "MEP 110")
    unknown = reference.unknown_identity("Umbreon ex", "MEP 110")

    def mk(sid, ident):
        (root / sid / "upload").mkdir(parents=True, exist_ok=True)
        card_ = {"name": "Umbreon ex", "number": "MEP 110", **({"identity": ident} if ident else {})}
        (root / sid / "result.json").write_text(json.dumps({"id": sid, "created": cards._id_time(sid), "status": "done", "card": card_,
                                                            "faces": {}, "verdict": {"state": "insufficient"}}, ensure_ascii=False))
        cards._CACHE.pop(sid, None)
    mk("20261201-065240-0a01", None)                                                     # 舊的結果沒有身分：顯示讀到的編號
    c = cards.overview()["cards"][0]
    assert c["identity"] is None and c["label_short"] == "MEP 110"
    mk("20261201-135751-0b02", nn)
    mk("20261201-165209-0c03", unknown)                                                  # 最近一次查不到：資料庫找到的那次照樣算
    for sid in ("20261201-135751-0b02", "20261201-165209-0c03"):
        if sid not in cards.card_page(c["id"])["scans"]:
            cards.assign(sid, {"card": c["id"]})
    over = cards.overview()["cards"]
    c = next(x for x in over if "20261201-135751-0b02" in x["scans"])
    page = cards.card_page(c["id"])
    for got in (c, page):
        assert got["identity"]["confirmed_by"] == "number+name" and got["identity"]["note_short"] == "30 週年紀念 promo"
        assert got["label_short"] == "MEP 110 · 30 週年紀念 promo"
        assert set(got["identity"]) == {"name", "set_id", "set_name", "set_code", "number", "rarity", "year", "source", "source_id",
                                        "source_url", "confirmed_by", "note", "note_short", "note_sources", "unknown_why", "year_by"}   # 修復輪 R3-5、R3-3 加的兩欄
    cards.update_card(c["id"], {"name": "我的月亮伊布", "sub": ""})
    mk("20261201-135751-0b02", nn)                                                       # 重算一次：你填的卡名不會被蓋掉
    got = cards.card_page(c["id"])
    assert got["name"] == "我的月亮伊布" and got["name_by"] == "user" and got["identity"]["confirmed_by"] == "number+name"
    cards.update_card(c["id"], {"sub": "自己寫的號碼"})
    assert cards.card_page(c["id"])["label_short"] == "自己寫的號碼"
    mk("20261201-135751-0b02", unknown)                                                  # 資料庫沒有確定的身分：用你填的
    got = cards.card_page(c["id"])
    assert got["identity"]["confirmed_by"] == "owner" and got["identity"]["name"] == "我的月亮伊布"
    cards._CACHE.clear()
    cards._MERGE.clear()
