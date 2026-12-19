"""card.locate / rectify / card_mask 和 quality.check 的測試。執行：python -m pytest -q tests"""
import functools
import importlib.util

import cv2
import numpy as np
import pytest

import synth
from tcg_grader import card, quality, vision

SCENE, PPM = (3200, 2400), 32.0
WIDTHS = (3.0, 2.6, 3.3, 2.9)
needs_vision = pytest.mark.skipif(importlib.util.find_spec("Vision") is None, reason="沒有 Apple Vision（只有 macOS 有）")
NO_VISION = {"rects": [], "mask": None, "scale": 1.0, "offset": 0.0}


@functools.lru_cache(maxsize=None)
def photo(bg=None, style="front", scene=SCENE, ppm=PPM, tilt=0.0, rot=3.0, bow=0.0, widths=WIDTHS, bg_k=None, blur=1.5):
    """合成照片。回傳 (影像, 真正的四個角 TL,TR,BR,BL, 邊框寬度真值)。bg_k：背景 = 邊框顏色 × bg_k。"""
    rng = np.random.default_rng(1)
    st = synth.FRONT if style == "front" else synth.BACK
    tex, al, truth = synth.make_texture(list(widths), st, rng)
    corners = synth.tilted_corners(scene, ppm, tilt, 30.0, rot)
    back = synth.background(bg, scene, ppm, rng) if bg else None
    if bg_k:
        back = np.empty(scene + (3,), np.float32)
        back[:] = np.clip(np.array(st["border"]) * bg_k, 0, 1)
    img = synth.render(tex, al, rng, scene=scene, ppm=ppm, corners=corners, bg=back, bow_mm=bow,
                       blur=blur, noise=0.02, jpeg=85)
    return img, card._order(corners), truth


def corner_err_mm(loc, corners):
    return np.linalg.norm(loc["corners"] - corners, axis=1).max() / loc["px_per_mm"]


def mm_to_px(corners, pts_mm):
    """卡片 mm 座標 → 影像 px（用真正的四個角）。"""
    H = cv2.getPerspectiveTransform(card.MM_CORNERS.astype(np.float32), corners.astype(np.float32))
    return cv2.perspectiveTransform(np.array([pts_mm], np.float32), H)[0].astype(float)


@needs_vision
@pytest.mark.parametrize("bg", ["wood", "holes"])
@pytest.mark.parametrize("style", ["front", "back"])
def test_any_background(bg, style):
    """淺色木紋 + 陰影、深色有亮洞的背景：外緣誤差 < 0.05 mm。"""
    img, corners, _ = photo(bg, style)
    loc = card.locate(img)
    assert loc["method"] in ("vision_mask", "vision_rect")
    assert loc["rotated"] == 0
    assert corner_err_mm(loc, corners) < 0.05


@needs_vision
def test_card_fills_frame():
    """卡片幾乎佔滿畫面（最近的角離畫面邊緣 0.5 mm）也要找到外緣，不能只抓到印刷框。"""
    img, corners, _ = photo("wood")
    x0, y0 = (corners.min(0) - 0.5 * PPM).astype(int)
    x1, y1 = (corners.max(0) + 0.5 * PPM).astype(int)
    loc = card.locate(np.ascontiguousarray(img[y0:y1, x0:x1]))
    assert corner_err_mm(loc, corners - [x0, y0]) < 0.05


def test_landscape():
    """橫放：回傳直式順序的角點，rotated = 90，卡片的上邊在照片左邊。"""
    img, corners, _ = photo(scene=(2400, 3200), rot=92.0)
    loc = card.locate(img)
    assert loc["rotated"] == 90
    assert corner_err_mm(loc, corners) < 0.05
    top = (loc["corners"][0] + loc["corners"][1]) / 2
    assert top[0] < loc["corners"][:, 0].mean()


def test_without_vision(monkeypatch):
    """沒有 Apple Vision：深色背景照樣找得到（Otsu）；淺色背景找不到要明講，不能亂給結果。"""
    monkeypatch.setattr(vision, "detect", lambda rgb, pad=0.0: NO_VISION)
    img, corners, _ = photo()
    loc = card.locate(img)
    assert loc["method"] == "otsu"
    assert corner_err_mm(loc, corners) < 0.05
    with pytest.raises(ValueError):
        card.locate(photo("wood")[0])


@pytest.mark.parametrize("widths", [WIDTHS, (1.3, 1.6, 1.4, 1.2)])
@pytest.mark.parametrize("start", ["frame", "top_right_on_frame"])
def test_never_stops_on_print_frame(monkeypatch, widths, start):
    """粗定位落在印刷框上（四邊，或只有上邊和右邊）：剪影在外面，結果要回到卡片外緣。"""
    img, corners, t = photo(widths=widths)
    quad = {"frame": [[t["l"], t["t"]], [63 - t["r"], t["t"]], [63 - t["r"], 88 - t["b"]], [t["l"], 88 - t["b"]]],
            "top_right_on_frame": [[0, t["t"]], [63 - t["r"], t["t"]], [63 - t["r"], 88], [0, 88]]}[start]
    silhouette = mm_to_px(corners, [[-0.4, 0.3], [63.3, -0.3], [62.7, 88.4], [0.3, 87.6]])   # 粗的剪影，誤差 0.4 mm
    monkeypatch.setattr(card, "_candidates", lambda rgb: ([("test", mm_to_px(corners, quad))], [silhouette]))
    assert corner_err_mm(card.locate(img), corners) < 0.05


def test_outermost_candidate_wins(monkeypatch):
    """兩個候選都擬合得出來（一個在印刷框、一個在外緣）：取外面的那個，和順序無關。"""
    img, corners, t = photo()
    frame = mm_to_px(corners, [[t["l"], t["t"]], [63 - t["r"], t["t"]], [63 - t["r"], 88 - t["b"]], [t["l"], 88 - t["b"]]])
    monkeypatch.setattr(card, "_candidates", lambda rgb: ([("inner", frame), ("outer", corners)], []))
    loc = card.locate(img)
    assert loc["method"] == "outer"
    assert corner_err_mm(loc, corners) < 0.05


@pytest.mark.parametrize("bow", [0.5, -0.5])
def test_bowed_edges(bow):
    """左右兩邊中段彎 0.5 mm：四個角還是準的，edge_curve / bow_mm 量得到彎曲，可信度降為「中」。"""
    img, corners, _ = photo(bow=bow)
    loc = card.locate(img)
    assert corner_err_mm(loc, corners) < 0.1
    for side in ("left", "right"):
        assert abs(loc["bow_mm"][side] - bow) < 0.08
        assert abs(card.edge_offset(loc, side, 44.0) - bow) < 0.08
    assert abs(loc["bow_mm"]["top"]) < 0.1
    assert {"bow"} <= {w["code"] for w in loc["warnings"]}
    assert loc["confidence"] == "中"


def test_tilt_estimate():
    """手機歪 12 度：用 EXIF 焦距估得出來；沒有 EXIF 時用 25 mm 並且說明。"""
    img, corners, _ = photo(tilt=12.0)
    loc = card.locate(img, {"f35": 25.0})
    assert abs(loc["tilt_deg"] - 12.0) < 0.3
    assert loc["f35_from_exif"] and abs(loc["aspect_err"]) < 0.005
    assert corner_err_mm(loc, corners) < 0.05
    loc = card.locate(img)
    assert not loc["f35_from_exif"] and loc["f35"] == card.DEFAULT_F35
    assert "no_focal" in {w["code"] for w in loc["warnings"]}


def test_rectify_and_mask():
    """rectify：x_px = (x_mm + margin) × ppm、不放大；card_mask：只有卡片輪廓內是 True。"""
    img, _, _ = photo(bow=0.5)
    loc = card.locate(img)
    out, ppm = card.rectify(img, loc, ppm=20, margin_mm=2.0)
    assert ppm == 20 and out.shape == (round(92 * 20) + 1, round(67 * 20) + 1, 3) and out.dtype == np.float32
    assert card.rectify(img, loc, ppm=1000)[1] == loc["px_per_mm"]          # 不超過照片本身的解析度
    mask = card.card_mask(loc, ppm, margin_mm=2.0)
    assert mask.shape == out.shape[:2]

    def at(x_mm, y_mm):
        return int(round((y_mm + 2.0) * ppm)), int(round((x_mm + 2.0) * ppm))
    assert mask[at(31.5, 44)] and mask[at(1.0, 44)] and mask[at(31.5, 0.3)]
    assert not mask[at(31.5, -0.3)] and not mask[at(0.3, 0.3)] and not mask[at(62.7, 87.7)]   # 卡外、圓角外
    assert mask[at(63.3, 44)] and not mask[at(63.8, 44)]                    # 右邊中段往外彎 0.5 mm
    assert not mask[at(63.3, 6)]                                            # 靠近角的地方沒有彎那麼多
    v = out.max(axis=2)
    assert v[mask].mean() > 0.5 and v[~mask].mean() < 0.15                  # 遮罩內是卡片，遮罩外是深色背景
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert np.median(v[edge]) > 0.25                                        # 輪廓上的像素大多還是卡片，不是背景


def test_deterministic():
    img, _, _ = photo("wood" if importlib.util.find_spec("Vision") else None)
    a, b = card.locate(img), card.locate(img)
    assert np.array_equal(a["corners"], b["corners"])
    assert a["edge_curve"] == b["edge_curve"] and a["corner_curve"] == b["corner_curve"]


def test_quality_confidence():
    img, _, _ = photo(blur=1.0)
    loc = card.locate(img, {"f35": 25.0})
    q = quality.check(img, loc)
    assert q["pass"] and q["confidence"] == "高" and q["confidence_reasons"] == []

    # 解析度 24 px/mm：照量，可信度「中」
    low, _, _ = photo(ppm=24.0, blur=1.0)
    q = quality.check(low, card.locate(low))
    assert q["pass"] and q["confidence"] == "中" and "解析度" in q["confidence_reasons"][0]

    # 手機歪 25 度：不量
    tilted, _, _ = photo(tilt=25.0)
    q = quality.check(tilted, card.locate(tilted))
    assert not q["pass"] and q["confidence"] == "低" and any("歪" in f for f in q["fail"])

    # 整條左邊離畫面邊緣只有 1 mm：不量。只有一個角靠近（卡片轉 3 度）沒關係
    def moved(loc, left_mm):
        return dict(loc, corners=loc["corners"] - [loc["corners"][:, 0].min() - left_mm * PPM, 0])
    straight, _, _ = photo(rot=0.0, blur=1.0)
    q = quality.check(straight, moved(card.locate(straight), 1.0))
    assert not q["pass"] and "畫面邊緣" in q["fail"][0]
    assert quality.check(img, moved(loc, 0.2))["pass"]
    assert quality.check(img, moved(loc, -5.0))["fail"][0] == "卡片超出畫面"


def test_quality_is_about_edge_contrast_not_darkness():
    """淺色背景不扣分；邊框和背景顏色接近（色差 < 8）才降可信度。"""
    if importlib.util.find_spec("Vision"):
        img, _, _ = photo("wood", blur=1.0)
        q = quality.check(img, card.locate(img, {"f35": 25.0}))
        assert q["pass"] and q["confidence"] == "高"
    img, corners, _ = photo(style="back", bg_k=0.9, blur=1.0)
    loc = card.locate(img, {"f35": 25.0})
    q = quality.check(img, loc)
    assert corner_err_mm(loc, corners) < 0.15
    assert q["pass"] and q["confidence"] == "中" and "顏色很接近" in "".join(q["confidence_reasons"])
