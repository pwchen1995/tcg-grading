"""centering.measure 的測試：閃點邊框、陰影、彎曲的卡片、滿版卡。執行：python -m pytest -q tests"""
import functools

import numpy as np
import pytest

import synth
from tcg_grader import card, centering

SCENE, PPM = (3200, 2400), 32.0
WIDTHS = (3.0, 2.6, 3.3, 2.9)          # 左、右、上、下 mm
SILVER = {"border": (0.60, 0.60, 0.64), "kind": "front"}


@functools.lru_cache(maxsize=None)
def measured(case):
    """合成一張照片並量測。回傳 (centering 結果, 邊框寬度真值, 定位結果, 照片)。"""
    rng = np.random.default_rng(3)
    style = {"sparkle": SILVER, "back_shadow": synth.BACK, "fullart": synth.FRONT}.get(case, synth.FRONT)
    widths = {"fullart": (0, 0, 0, 0), "offcenter": (1.3, 4.3, 1.5, 5.0)}.get(case, WIDTHS)
    tex, al, truth = synth.make_texture(list(widths), style, rng)
    if case == "sparkle":
        tex = synth.add_sparkle(tex, truth, rng)
    if case in ("shadow", "back_shadow"):
        tex = synth.add_shadow(tex)
    bow = {"bow_out": 0.5, "bow_in": -0.5}.get(case, 0.0)
    corners = synth.tilted_corners(SCENE, PPM, 5.0, 30.0, 2.0)
    img = synth.render(tex, al, rng, scene=SCENE, ppm=PPM, corners=corners, bow_mm=bow, blur=1.5, noise=0.02, jpeg=85)
    loc = card.locate(img)
    return centering.measure(img, loc, face="back" if case == "back_shadow" else None), truth, loc, img


def pct_err(c, truth):
    left = truth["l"] / (truth["l"] + truth["r"]) * 100
    top = truth["t"] / (truth["t"] + truth["b"]) * 100
    return abs(c["left_pct"] - left), abs(c["top_pct"] - top)


@pytest.mark.parametrize("case", ["plain", "sparkle", "shadow", "back_shadow", "offcenter"])
def test_frame_found(case):
    """閃點邊框、邊框上的明暗漸層和斜向陰影、很偏的卡（邊框 1.3 mm 對 4.3 mm）：四邊都找到印刷框，置中誤差 < 0.3 個百分點。"""
    c, truth, _, _ = measured(case)
    assert c["ok"], c.get("reason")
    assert max(pct_err(c, truth)) < 0.3
    for s, k in zip(("left", "right", "top", "bottom"), "lrtb"):
        assert abs(c["sides"][s]["width_mm"] - truth[k]) < 0.06
        assert c["sides"][s]["coverage"] > 0.6


@pytest.mark.parametrize("case", ["bow_out", "bow_in"])
def test_bowed_card(case):
    """左右邊彎 0.5 mm：寬度從真實外緣量，置中誤差 < 0.3；從直線量誤差會大很多。"""
    c, truth, loc, img = measured(case)
    assert abs(loc["bow_mm"]["left"]) > 0.3 and abs(loc["bow_mm"]["right"]) > 0.3
    assert c["ok"], c.get("reason")
    assert max(pct_err(c, truth)) < 0.3
    flat = dict(loc, edge_curve={s: dict(v, offset_mm=[0.0] * len(v["pos_mm"])) for s, v in loc["edge_curve"].items()})
    assert pct_err(centering.measure(img, flat), truth)[0] > 0.25      # 不用真實外緣就會錯（實測 0.36 和 0.70）


def test_unfolded_percentages():
    c, truth, _, _ = measured("plain")
    assert abs(c["left_pct"] + c["right_pct"] - 100) < 1e-9 and abs(c["top_pct"] + c["bottom_pct"] - 100) < 1e-9
    assert abs(max(c["left_pct"], c["right_pct"]) - c["lr"]) < 1e-9
    assert abs(max(c["top_pct"], c["bottom_pct"]) - c["tb"]) < 1e-9
    assert c["left_pct"] > 50 > c["right_pct"]          # 左 3.0 > 右 2.6
    assert c["top_pct"] > 50 > c["bottom_pct"]          # 上 3.3 > 下 2.9
    assert all(c["sides"][s]["confidence"] in ("高", "中", "低") for s in card.SIDES)
    assert all(0.015 < c["sigmas"][s] < 0.1 for s in card.SIDES)


def test_full_art_has_no_frame():
    """沒有邊框的滿版卡：回報找不到印刷框，不給數字。"""
    c, _, _, _ = measured("fullart")
    assert not c["ok"]
    assert "找不到印刷框" in c["reason"]
    assert "left_pct" not in c


def test_back_sum_check():
    """face="back"：邊框總寬不在 Pokémon 背面的範圍時只警告，不改數字。"""
    c, truth, _, _ = measured("back_shadow")
    assert c["ok"] and c["warnings"]                     # 合成背面的邊框 3.0 + 2.6 = 5.6 mm，比真的背面窄
    assert abs(c["sides"]["left"]["width_mm"] - truth["l"]) < 0.06


def test_deterministic():
    """同一張照片量兩次，結果完全一樣。"""
    c, _, loc, img = measured("sparkle")
    again = centering.measure(img, loc)
    assert again["left_pct"] == c["left_pct"] and again["top_pct"] == c["top_pct"]
    assert all(again["sides"][s]["points"] == c["sides"][s]["points"] for s in card.SIDES)
