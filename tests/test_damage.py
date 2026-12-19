"""傷痕偵測：小張的合成卡片。乾淨的卡不該報傷痕；畫上去的角磨白要在對的角找到、大小差不多；結果每次都一樣。"""
import cv2
import numpy as np
import pytest

import synth
from tcg_grader import card, damage

PPM = 24.0
SCENE = (2900, 2300)        # 卡片 2130 × 1525 px，四周留夠（synth.render 會把卡片中心隨機移動約 100 px）


def make(wear=None, speck=None, seed=3, bg=None, shadow=None):
    """wear = (角, 沿著邊的長度 mm)：在卡片貼圖的那個角畫一圈 0.3 mm 寬的白邊。speck = (x_mm, y_mm, 直徑 mm) 白點。

    bg = 背景的灰階亮度 0–1（預設是深色 0.05）。shadow = (深度, 邊界寬 mm)：一道邊界清楚的陰影斜斜蓋過卡片。
    """
    rng = np.random.default_rng(seed)
    tex, al, _ = synth.make_texture([3.0, 3.0, 3.0, 3.0], synth.BACK, rng)
    t = synth.TEX_PPM
    if shadow:
        tex = synth.add_shadow(tex, depth=shadow[0], ramp_mm=shadow[1])
    if wear:
        name, length = wear
        depth = cv2.distanceTransform((al > 0.5).astype(np.uint8), cv2.DIST_L2, 5) / t
        yy, xx = np.mgrid[:tex.shape[0], :tex.shape[1]] / float(t)
        tip = 3.0 * (1 - 0.7071)
        cx, cy = {"TL": (tip, tip), "TR": (63 - tip, tip), "BR": (63 - tip, 88 - tip), "BL": (tip, 88 - tip)}[name]
        tex[(depth < 0.3) & (np.hypot(xx - cx, yy - cy) < length / 2)] = (0.92, 0.92, 0.90)
    if speck:
        cv2.circle(tex, (int(speck[0] * t), int(speck[1] * t)), max(1, int(speck[2] * t / 2)), (0.92, 0.92, 0.90), -1)
    back = None if bg is None else np.full(SCENE + (3,), bg, np.float32)
    img = synth.render(tex, al, rng, scene=SCENE, ppm=PPM, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008, bg=back)
    return img, card.locate(img)


@pytest.fixture(scope="module")
def clean():
    img, loc = make()
    return img, loc, damage.detect(img, loc)


def test_clean_card_has_no_damage(clean):
    res = clean[2]
    assert len(res["candidates"]) == 0, [c["id"] for c in res["candidates"]]
    assert len(res["stains"]) <= 1
    assert all(z["whitened_mm"] == 0 for z in res["zones"]["corners"].values())
    assert "沒有找到" in res["summary"]["verdict"]


def test_result_shape(clean):
    res = clean[2]
    assert set(res) == {"candidates", "stains", "unjudged", "zones", "summary"}
    assert set(res["zones"]["corners"]) == set(damage.CORNERS)
    assert np.array(res["zones"]["glare_grid"]).shape == (88, 63)
    for side, w in res["zones"]["border_mm"].items():
        assert abs(w - 3.0) < 0.3, (side, w)


@pytest.mark.parametrize("corner", ["TL", "BR"])
def test_corner_whitening_found_at_right_corner(corner):
    img, loc = make(wear=(corner, 2.0))
    res = damage.detect(img, loc)
    top = res["candidates"][0]
    assert top["zone"] == "corner" and top["where"] == corner and top["kind"] == "whitening"
    assert top["class"] == "damage" and top["print_expected"] == 0 and not top["glare"]
    assert abs(top["size_mm"] - 2.0) < 0.6, top["size_mm"]          # 畫了 2.0 mm 長
    assert res["zones"]["corners"][corner]["whitened_mm"] > 1.2
    others = [c for c in damage.CORNERS if c != corner]
    assert all(res["zones"]["corners"][c]["whitened_mm"] == 0 for c in others)
    for key in ("id", "x_mm", "y_mm", "w_mm", "h_mm", "anomaly_strength", "score", "strength", "size_mm",
                "contrast", "confidence", "area_mm2"):
        assert key in top


def test_border_speck_is_listed_separately_not_as_damage():
    img, loc = make(speck=(30.0, 1.5, 0.4))
    res = damage.detect(img, loc)
    hits = [c for c in res["stains"] if abs(c["x_mm"] - 30.0) < 0.5 and abs(c["y_mm"] - 1.5) < 0.5]
    assert len(hits) == 1 and hits[0]["class"] == "unsure" and hits[0]["zone"] == "border"
    assert abs(hits[0]["size_mm"] - 0.4) < 0.25
    assert not any(abs(c["x_mm"] - 30.0) < 0.5 and abs(c["y_mm"] - 1.5) < 0.5 for c in res["candidates"])
    assert "清潔後重拍" in res["summary"]["verdict"]


def test_deterministic(clean):
    img, loc, res = clean
    again = damage.detect(img, loc)
    assert again == res


def test_two_shots_count_a_mark_seen_in_either():
    a_img, a_loc = make(wear=("TL", 2.0))
    b_img, b_loc = make()                                           # 同一張卡（同一個種子），沒有畫磨白
    b_img = np.ascontiguousarray(b_img[::-1, ::-1])                 # 第二張把卡片轉 180 度拍
    b_loc = card.locate(b_img)
    res = damage.detect_pair(b_img, b_loc, a_img, a_loc)            # 以乾淨的那張當第一張
    assert res["turned"]
    top = res["candidates"][0]
    assert top["where"] == "BR" and top["shots"] == ["B"]           # 第二張的左上角 = 第一張的右下角
    assert top["x_mm"] > 58 and top["y_mm"] > 83


def test_corner_whitening_on_a_light_background():
    """淺灰背景：外緣那一圈是邊框色和背景色的混合，本來整圈都不判（磨白的角一個都找不到，還說沒問題）。"""
    img, loc = make(wear=("TL", 2.0), bg=0.6)
    res = damage.detect(img, loc)
    top = res["candidates"][0]
    assert top["zone"] == "corner" and top["where"] == "TL" and top["kind"] == "whitening"
    assert res["zones"]["corners"]["TL"]["whitened_mm"] > 1.2
    assert all(z["outer_unjudged_fraction"] < 0.5 for z in res["zones"]["corners"].values())
    img, loc = make(bg=0.6)                                         # 同一個背景、沒有磨白：不能報
    res = damage.detect(img, loc)
    assert not res["candidates"], [c["id"] for c in res["candidates"]]
    assert all(z["whitened_mm"] == 0 for z in res["zones"]["corners"].values())


def test_white_background_is_reported_as_not_checked():
    """白紙背景：白邊和背景同一個顏色，分不開。要說「沒檢查」，不能說 0.0 mm。"""
    img, loc = make(wear=("TL", 2.0), bg=0.93)
    res = damage.detect(img, loc)
    assert res["zones"]["corners"]["TL"]["outer_unjudged_fraction"] > 0.5
    assert res["zones"]["edges"]["top"]["outer_unjudged_fraction"] > 0.5


def test_shadow_boundary_is_not_a_pressure_mark():
    img, loc = make(shadow=(0.4, 0.5))
    res = damage.detect(img, loc)
    marks = [c["id"] for c in res["candidates"] + res["stains"] if c.get("scale") == "coarse"]
    assert not marks, marks
    assert any("陰影" in n for n in res["summary"]["notes"])


def test_pair_zones_take_the_better_shot():
    z = lambda w, j, o: {"whitened_mm": w, "judged_fraction": j, "outer_unjudged_fraction": o}
    a = {"TL": z(0.0, 0.07, 0.0), "TR": z(1.0, 1.0, 0.0), "BR": z(0.0, 1.0, 1.0), "BL": z(0.0, 1.0, 0.0)}
    b = {"TL": z(0.0, 1.0, 0.2), "TR": z(0.0, 1.0, 0.0), "BR": z(2.5, 1.0, 0.0), "BL": z(0.0, 0.0, 0.0)}
    out = damage._pair_zones(a, b, turned=True)                     # 第二張轉了 180 度：它的 BR 是第一張的 TL
    assert out["TL"]["whitened_mm"] == 2.5 and out["TL"]["judged_fraction"] == 1.0
    assert out["BR"]["outer_unjudged_fraction"] == 0.2 and out["TR"]["judged_fraction"] == 1.0


def test_same_place_needs_similar_size():
    c = lambda x, y, w, h: {"x_mm": x, "y_mm": y, "w_mm": w, "h_mm": h}
    assert damage.same_place(c(10, 1, 1.0, 0.3), c(10.4, 1.1, 0.8, 0.3), 0.6)
    assert not damage.same_place(c(31, 0.1, 40.0, 0.2), c(32, 0.6, 3.6, 0.4), 0.6)   # 整條白邊 vs 指甲壓痕
