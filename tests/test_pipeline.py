"""執行：python -m pytest -q tests"""
import numpy as np
import pytest

from synth import BACK, FRONT, make_texture, ratios, render
from tcg_grader import card, centering, quality, rules

CONDITIONS = {
    "48mp": dict(ppm=60, blur=1.2, noise=0.01, jpeg=92),
    "12mp_shading": dict(ppm=32, blur=1.5, noise=0.02, jpeg=80, shading=0.3, persp=0.04, scene=(4032, 3024)),
    "blurry": dict(ppm=60, blur=3.0, noise=0.02, jpeg=90, shading=0.15),
}


@pytest.mark.parametrize("cond", CONDITIONS)
@pytest.mark.parametrize("style", [FRONT, BACK], ids=["front", "back"])
def test_centering_accuracy(cond, style):
    rng = np.random.default_rng(42)
    tex, al, truth = make_texture(rng.uniform(2.4, 3.8, 4), style, rng)
    img = render(tex, al, rng, rot_deg=4.0, **CONDITIONS[cond])
    loc = card.locate(img)
    assert quality.check(img, loc)["pass"]
    c = centering.measure(img, loc)
    lr, tb = ratios(truth)
    assert c["ok"]
    assert abs(c["lr"] - lr) < 0.2
    assert abs(c["tb"] - tb) < 0.2


def test_repeatability():
    """同一張卡，5 種不同拍攝角度，比例的標準差 < 0.1%。"""
    rng = np.random.default_rng(7)
    tex, al, truth = make_texture([3.0, 2.6, 3.3, 2.9], FRONT, rng)
    lrs = []
    for k in range(5):
        img = render(tex, al, np.random.default_rng(k), rot_deg=-5 + 2.5 * k, **CONDITIONS["48mp"])
        lrs.append(centering.measure(img, card.locate(img))["lr"])
    assert np.std(lrs) < 0.1


def _c(worst, best=None, s=0.0):
    return {"worst": worst, "best": worst if best is None else best, "worst_sigma": s, "best_sigma": s}


def test_rules():
    r = rules.load()
    caps = rules.centering_caps(r, _c(54.0, 50.5), _c(70.0))
    assert caps["PSA"]["grade"] == "10"
    assert caps["BGS"]["grade"] == "9"          # 背面 70 > 60
    assert caps["CGC"]["grade"] == "10 Gem Mint"
    assert caps["TAG"]["grade"] == "9"          # TCG 背面 70 > 65
    caps = rules.centering_caps(r, _c(56.0), _c(60.0))
    assert caps["PSA"]["grade"] == "9"
    caps = rules.centering_caps(r, _c(54.8, s=0.2), _c(60.0))
    assert caps["PSA"]["borderline"]           # 54.8 + 2×0.2 > 55


@pytest.fixture(scope="module")
def located():
    rng = np.random.default_rng(11)
    tex, al, _ = make_texture([3.0, 3.0, 3.0, 3.0], BACK, rng)
    img = render(tex, al, rng, scene=(2900, 2300), ppm=24.0, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008)
    return img, card.locate(img)


def test_print_frame_mistaken_for_the_card_is_refused(located):
    """卡片太靠近照片邊緣時，外緣會落到印刷框上（面積只剩卡片輪廓的 0.79–0.85）：不能照量。"""
    img, loc = located
    assert loc["silhouette_ratio"] is None or 0.95 < loc["silhouette_ratio"] < 1.06
    assert quality.check(img, dict(loc, silhouette_ratio=1.0))["pass"]
    q = quality.check(img, dict(loc, silhouette_ratio=0.82))
    assert not q["pass"] and any("印刷框" in f for f in q["fail"])


def test_bowed_card_shot_at_an_angle_lowers_confidence_and_widens_the_error(located):
    img, loc = located
    flat = centering.measure(img, loc)
    bent = dict(loc, bow_mm={"top": 0.0, "right": 0.7, "bottom": 0.0, "left": -0.7}, tilt_deg=15.0)
    q = quality.check(img, bent)
    assert q["confidence"] == "低" and any("彎" in r for r in q["confidence_reasons"])
    wide = centering.measure(img, bent)
    assert wide["lr_sigma"] > 1.3 and wide["tb_sigma"] > 1.3 and flat["lr_sigma"] < 0.5      # 0.13 × 0.7 mm × 15 度 = 1.4 個百分點
    off = centering.measure(img, dict(loc, aspect_err=-0.012))      # 寬高比差 1.2%：有一邊偏了約 0.4 mm，不知道是哪一邊
    assert off["lr_sigma"] > 2.0 and off["left_pct"] == flat["left_pct"]


def test_close_outer_line_is_found_with_a_narrow_window():
    """邊框（L 30）→ 弱台階 → 0.25 mm 的細線（L 42）→ 強台階 → 插圖（L 70）：邊框在外面那個台階就結束了。"""
    pos = np.arange(5.0, 58.0, centering.POS_STEP_MM)
    offs = np.arange(0.3, 9.0, centering.STEP_MM)
    lab = np.zeros((len(pos), len(offs), 3), np.float32)
    lab[..., 0] = np.where(offs < 2.0, 30.0, np.where(offs < 2.25, 42.0, 70.0))[None, :]
    outer, width = centering._outer_step(lab, pos, offs, 2.25, 0.0)
    assert outer == pytest.approx(2.0, abs=0.03)
    lab[..., 0] = np.where(offs < 2.25, 30.0, 70.0)[None, :]        # 只有一個台階：不能亂找
    outer, width = centering._outer_step(lab, pos, offs, 2.25, 0.0)
    assert outer is None and width < 0.2
