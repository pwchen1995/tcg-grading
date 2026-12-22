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
    assert got == {"verified": False, "misread": True, "number": "X1"}
    memo.pop("official")
    memo["img"] = _shot(_art(9))                                                         # refs/ 裡沒有的卡，讀到 138
    got = reference.official(None, None, _idn("Madeup Mon", "138/100"), hints=[other])
    assert got == {"verified": False, "misread": True, "number": "138/100"} and "official_ref" not in memo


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
    assert seen == [reference.TCGDEX + "/tst-168", "https://example.invalid/t/168/high.jpg"]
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
    assert got == {"verified": False, "misread": False, "number": "455/100"}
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
