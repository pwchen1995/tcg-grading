"""參考比對（背面模型、官方圖）。全部離線：只用 photos/ 的真實照片、tcg_grader/data 的模型和 refs/ 裡已經下載的圖。"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tcg_grader import card, reference
from tcg_grader.imageio import load_rgb

ROOT = Path(__file__).parent.parent
PHOTOS = {"pikachu_front": "pikachu_front.JPG", "pikachu_back": "pikachu_back.JPG", "sylveon_front": "sylveon_front.jpg",
          "sylveon_back": "sylveon_back.jpg", "back_landscape": "back_landscape.jpg"}
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("Vision") is None or not (ROOT / "photos" / "pikachu_back.JPG").exists() or not reference.BACK_MODEL.exists(),
    reason="需要 Apple Vision、photos/ 的照片和背面模型")
_cache = {}


def photo(name):
    if name not in _cache:
        rgb = load_rgb(ROOT / "photos" / PHOTOS[name])
        _cache[name] = (rgb, card.locate(rgb))
    return _cache[name]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def no_network(url):
        raise AssertionError("測試不可以連網：" + url)
    monkeypatch.setattr(reference, "_http", no_network)
    monkeypatch.setattr(reference, "ONLINE", False)
    monkeypatch.setattr(reference, "EXPECT_ON", True)


def test_number_parsing():
    assert reference._number("XYOA") == ("XY04", "XY promo")          # 斜體的 04 被讀成 OA（真實照片實測）
    assert reference._number("J 30CEH) 150/128") == ("150/128", "/128")
    assert reference._number("SWSH045") == ("SWSH045", "SWSH promo")
    assert reference._number("Illus. kantaro") is None


def test_identify_backs_and_orientation():
    for name, turned in (("pikachu_back", False), ("sylveon_back", False), ("back_landscape", True)):
        got = reference.identify(*photo(name))
        assert got["face"] == "back" and got["upside_down"] == turned, (name, got)
        assert got["confidence"] > 0.8


def test_identify_fronts():
    got = reference.identify(*photo("sylveon_front"))
    assert (got["face"], got["name"], got["number"]) == ("front", "Sylveon", "XY04")
    got = reference.identify(*photo("pikachu_front"))
    assert (got["face"], got["name"], got["number"]) == ("front", "Pikachu ex", "150/128")
    assert any("Zip-Zap" in t["text"] for t in got["text_lines"])


def test_upside_down_front_is_reported():
    rgb, _ = photo("sylveon_front")
    turned = np.ascontiguousarray(rgb[::-1, ::-1])
    got = reference.identify(turned, card.locate(turned))
    assert (got["name"], got["number"], got["upside_down"]) == ("Sylveon", "XY04", True)


def test_alignment_recovers_a_known_print_shift():
    """把轉正的背面照片平移 0.8 / −0.5 mm、轉 0.4 度再對齊：量到的印刷位置要跟著動，誤差 0.05 mm 以內。"""
    rgb, loc = photo("pikachu_back")
    img = reference._work(rgb, loc)
    target = reference.back_model()["target"]
    base = reference._align(img, target)
    h, w = img.shape[:2]
    A = cv2.getRotationMatrix2D((w / 2, h / 2), 0.4, 1.0)
    A[:, 2] += (0.8 * reference.WORK_PPM, -0.5 * reference.WORK_PPM)
    moved = reference._align(cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), target)
    assert moved is not None and moved["residual_mm"] < 0.05
    pts = np.array([[10.0, 12.0], [50.0, 20.0], [30.0, 70.0]])                       # 模型上的三個點
    before = reference._poly(base["to_photo"], pts[:, 0], pts[:, 1]) * reference.WORK_PPM
    expect = before @ A[:, :2].T + A[:, 2]
    after = reference._poly(moved["to_photo"], pts[:, 0], pts[:, 1]) * reference.WORK_PPM
    assert np.abs(after - expect).max() / reference.WORK_PPM < 0.05


def test_print_expectation_is_off_by_default(monkeypatch):
    monkeypatch.setattr(reference, "EXPECT_ON", False)           # damage.py 還只看中心點：先不給它這張圖
    assert reference.print_expectation(*photo("sylveon_back"), 30.0) is None


def test_print_expectation_back():
    rgb, loc = photo("sylveon_back")
    pe = reference.print_expectation(rgb, loc, 30.0, "back")
    assert pe.shape == card.rectify(rgb, loc, 30.0)[0].shape[:2] and pe.dtype == np.float32
    assert 0.0 <= pe.min() and pe.max() <= 1.0
    p = 30
    assert pe[20 * p:70 * p, int(0.8 * p):int(2.2 * p)].mean() < 0.05               # 左邊的藍色邊框：沒有印刷
    assert pe[13 * p:23 * p, 10 * p:55 * p].mean() > 0.3                             # 上面的商標：一堆描邊
    assert reference.print_expectation(rgb, loc, 30.0, "front") is None              # 說是正面，但它是背面：沒有參考


def test_print_expectation_front_uses_cached_reference():
    rgb, loc = photo("sylveon_front")
    pe = reference.print_expectation(rgb, loc, 40.0)
    assert pe.shape == card.rectify(rgb, loc, 40.0)[0].shape[:2]
    p = pe.shape[1] / 63.0
    assert pe[int(30 * p):int(70 * p), int(1.0 * p):int(2.5 * p)].mean() < 0.05     # 黃色邊框
    assert pe[int(56.5 * p):int(59 * p), int(8 * p):int(50 * p)].mean() > 0.6       # 「Your opponent's Active Pokémon…」這一行字（含字和字之間的空白）


def test_unknown_front_gives_none_without_network():
    assert reference.reference_for("Not A Real Card", "999/999") is None


def test_compare_finds_injected_speck_and_reports_glare():
    rgb, loc = photo("sylveon_back")
    out = reference.compare(rgb, loc)
    assert out["face"] == "back" and out["align"]["residual_mm"] < 0.05
    glare = [z for z in out["zones"] if z["kind"] == "glare"]                       # 右邊中段的反光區（卡主確認是反光）
    assert glare and 55 < glare[0]["x_mm"] < 63 and 25 < glare[0]["y_mm"] < 47
    assert not [c for c in out["candidates"] if c["zone"] == "surface"]
    hurt = rgb.copy()
    x, y = card.to_image(loc["Hinv"], 14.0, 64.0)                                   # 左下的藍色漩渦上（L* 約 40），一個 0.3 mm 的白點
    cv2.circle(hurt, (int(round(float(x))), int(round(float(y)))), int(0.15 * loc["px_per_mm"]), (0.95, 0.95, 0.95), -1)
    found = reference.compare(hurt, loc)["candidates"]
    near = [c for c in found if abs(c["x_mm"] - 14.0) < 0.5 and abs(c["y_mm"] - 64.0) < 0.5]
    assert near and near[0]["zone"] == "surface" and near[0]["source"] == "back-model", [c["id"] for c in found]
    for key in ("id", "x_mm", "y_mm", "w_mm", "h_mm", "zone", "kind", "strength", "size_mm", "confidence", "why",
                "anomaly_strength", "print_expected", "glare"):
        assert key in near[0]


def test_update_back_model(tmp_path, monkeypatch):
    rgb, loc = photo("pikachu_back")
    shipped = (reference.BACK_MODEL, reference.BACK_SAMPLES)
    before = [f.read_bytes() for f in shipped]
    # 一律在暫存的複本上試：定位只要差 0.02 mm，照片的指紋就不一樣，直接對出貨的模型呼叫會把測試照片寫進去
    monkeypatch.setattr(reference, "BACK_MODEL", tmp_path / "copy_m.npz")
    monkeypatch.setattr(reference, "BACK_SAMPLES", tmp_path / "copy_s.npz")
    monkeypatch.setattr(reference, "DATA", tmp_path)
    for f, data in zip((reference.BACK_MODEL, reference.BACK_SAMPLES), before):
        f.write_bytes(data)
    reference._model_cache.clear()
    assert reference.update_back_model(rgb, loc)["added"] is False                  # 已經在出貨的模型裡：不重複加
    samples, meta = reference._load_samples()
    monkeypatch.setattr(reference, "BACK_MODEL", tmp_path / "m.npz")
    monkeypatch.setattr(reference, "BACK_SAMPLES", tmp_path / "s.npz")
    reference._model_cache.clear()
    first = reference.update_back_model(rgb, loc, "card-a")                         # 第 13 輪 R13-5：模型不見了不拿一張照片重新開始（別種卡背也可能是藍的）
    assert first["added"] is False and "不見了" in first["why"] and not reference.BACK_MODEL.exists()
    mine = reference.hashlib.sha1(np.ascontiguousarray((reference._work(rgb, loc)[::8, ::8] * 255).astype(np.uint8))).hexdigest()[:16]
    keep = [k for k, m in enumerate(meta) if m["hash"] != mine]
    reference._save_model({k: v[keep] for k, v in samples.items()}, [meta[k] for k in keep])   # 出貨的模型拿掉這一張
    again = reference.update_back_model(rgb, loc, "card-a")
    assert len(keep) == len(meta) - 1 and again["added"] and again["samples"] == len(meta) and again["residual_mm"] < 0.1
    model = reference.back_model()
    assert model["hp_med"].shape == reference._size()[::-1] and len(model["meta"]["samples"]) == len(meta)
    front = photo("sylveon_front")
    assert reference.update_back_model(*front)["added"] is False                    # 正面對不上，不會混進模型
    reference._model_cache.clear()
    reference._photo_cache.clear()


# ---------------------------------------------------------------- 第 6 輪：卡名的規則標記、底線的系列代號和編號（不用照片）

def _line(text, x, y, h=2.0, conf=0.9):
    return {"text": text, "box_mm": [x, y, 20.0, h], "confidence": conf}


def test_card_name_suffix_is_written_one_way():
    # 滿版卡的 ex 圖形：同一張 Umbreon ex 兩次拍攝讀成「Umbreonex」「UmbreonCX」，要變成同一個卡名
    for raw in ("Umbreonex", "UmbreonCX", "Umbreon ex", "Umbreon eX/", "Umbreon Cx", "UmbreoneX Zip"):
        assert reference._clean_name(raw) == "Umbreon ex", raw
    assert reference._clean_name("Mewtwo-EX") == "Mewtwo EX"               # 大寫 EX 是另一個年代的卡：只拆開，不改成 ex
    assert reference._clean_name("Mewtwo EX") == "Mewtwo EX"
    assert reference._clean_name("PikachuVMAX") == "Pikachu VMAX"
    assert reference._clean_name("CharizardVSTAR") == "Charizard VSTAR"
    assert reference._clean_name("EeveeGX") == "Eevee GX"
    assert reference._clean_name("PikachuV") == "Pikachu V"
    for same in ("Sylveon", "Vulpix", "Eevee", "Pokédex", "Dragonite V-UNION", "Team Rockett Mimnikyu", "Pikachu ex"):
        assert reference._clean_name(same) == same, same                     # 沒有標記的名字不動，也不補字


def test_both_umbreon_reads_give_the_same_card():
    a = reference._parse_front([_line("Umbreonex", 5, 3, 4), _line("J) MEP EN", 3, 84),
                                _line("·110 Kuocked Out, your opponent takes 2 Prize cards", 22, 84.3)])
    b = reference._parse_front([_line("UmbreonCX", 5, 3, 4), _line("JMEPEN 110 is Knocked Out,your opponent takes 4 Prize cards", 3, 84)])
    assert a[:3] == b[:3] == ("Umbreon ex", "MEP 110", "MEP")
    assert a[3] == 0.9                                                        # 卡名和編號都讀到：可信度不是 0


def test_bottom_line_keeps_the_old_numbers_and_reads_the_set_code():
    assert reference._parse_front([_line("Sylveon", 5, 3, 4), _line("02013 Pokemon illus. 3ban Graphics XYOA", 3, 84)])[1:3] == ("XY04", "XY promo")
    assert reference._parse_front([_line("Pikachu eX/", 5, 3, 4), _line("J 30CEH) 150/128 Is Knocked Out", 3, 84)])[:3] == ("Pikachu ex", "150/128", "/128")
    assert reference._parse_front([_line("Mimikyu", 5, 3, 4), _line("DASC EN 238/217", 3, 84)])[1:3] == ("238/217", "ASC")   # 規則標記 D 黏在代號前面
    assert reference._parse_front([_line("Mimikyu", 5, 3, 4), _line("ASC EN", 3, 84), _line("238/217", 15, 84)])[1:3] == ("238/217", "ASC")
    assert reference._parse_front([_line("Mimikyu", 5, 3, 4), _line("Illus. somebody", 3, 84)])[1] is None


def test_set_code_number_finds_the_tcgdex_local_id(monkeypatch, tmp_path):
    # 「MEP 110」的 localId 是 110：查官方圖時只比編號（不連網：假的回應，圖那一步故意失敗）
    monkeypatch.setattr(reference, "REFS", tmp_path)    # 第 10 輪驗收：不讀真的 refs/（裡面存了 mep-110 以後，這個測試就不會走到拿圖那一步）
    seen = []
    def fake(url):
        seen.append(url)
        if len(seen) == 1:
            return b'[{"id": "made-up-110", "localId": "110", "image": "https://example.invalid/card"}]'
        raise OSError("離線")
    monkeypatch.setattr(reference, "_http", fake)
    with pytest.raises(OSError):
        reference.fetch_reference("Umbreon ex", "MEP 110")
    assert len(seen) == 2 and seen[1] == "https://example.invalid/card/high.jpg"     # 編號對上了，才會去拿圖


def test_two_letter_set_codes_before_en_are_kept():
    # S6：第 6 輪把系列代號改成 3–5 個字，兩個字的代號（「SV EN」）就讀不到了；修「DASC → ASC」不需要那樣改
    assert reference._parse_front([_line("Pikachu", 5, 3, 4), _line("SV EN 050/198", 3, 84)])[1:3] == ("050/198", "SV")
    assert reference._parse_front([_line("Mimikyu", 5, 3, 4), _line("DASC EN 238/217", 3, 84)])[1:3] == ("238/217", "ASC")
    assert reference._parse_front([_line("Umbreonex", 5, 3, 4), _line("JMEPEN 110 is Knocked Out", 3, 84)])[1:3] == ("MEP 110", "MEP")


def test_fetch_by_number_picks_the_card_whose_official_name_is_like_the_reading(monkeypatch):
    # 卡面的花字讀錯（「Team Rockets Minnikyu」）時用卡名查不到官方圖：改用編號查（一樣只查一次清單），同編號的卡裡取官方卡名像的那一張。
    # 假的回應；圖那一步故意失敗（不連網）
    seen = []
    listing = [{"id": "made-a-238", "localId": "238", "name": "Team Rocket's Giovanni", "image": "https://example.invalid/a"},
               {"id": "made-b-238", "localId": "238", "name": "Team Rocket's Mimikyu", "image": "https://example.invalid/b"},
               {"id": "made-c-SM238", "localId": "SM238", "name": "Glaceon", "image": "https://example.invalid/c"}]

    def fake(url):
        seen.append(url)
        if len(seen) == 1:
            return json.dumps(listing).encode()
        if len(seen) == 2:                                             # 第 14b 輪 G-3：只剩一張也要核對系列的正式張數
            return json.dumps(dict(listing[1], set={"id": "made-b", "cardCount": {"official": 217}})).encode()
        raise OSError("離線")
    monkeypatch.setattr(reference, "_http", fake)
    with pytest.raises(OSError):
        reference.fetch_reference("Team Rockets Minnikyu", "238/217")
    assert "localId=238" in seen[0] and "Minnikyu" not in seen[0]     # 只送編號
    assert seen[1:3] == [reference.TCGDEX + "/made-b-238", "https://example.invalid/b/high.jpg"]


def test_official_entry_matches_by_number_and_similar_name(monkeypatch):
    idx = {"team rocket's mimikyu|238/217": {"name": "Team Rocket's Mimikyu", "number": "238/217"},
           "umbreon ex|mep 110": {"name": "Umbreon ex", "number": "MEP 110"},
           "umbreon vmax|mep 110": {"name": "Umbreon VMAX", "number": "MEP 110"}}
    monkeypatch.setattr(reference, "_index", lambda: idx)
    assert reference.official_entry("238/217", ["Team Rockets Minnikyu"])["name"] == "Team Rocket's Mimikyu"
    assert reference.official_entry("238/217", ["&m Rocket's Mimikyu", None])["name"] == "Team Rocket's Mimikyu"
    assert reference.official_entry("238/217", ["Team Rocket's Giovanni"]) is None      # 編號一樣、卡名不像（0.70）：不是這張
    assert reference.official_entry("239/217", ["Team Rocket's Mimikyu"]) is None      # 編號不一樣
    assert reference.official_entry("MEP 110", ["UmbreonCX"])["name"] == "Umbreon ex"  # Umbreon VMAX 只有 0.80
