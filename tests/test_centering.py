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


# ---------------------------------------------------------------- 印刷框外圈的窄條：描邊歸邊框，還是邊框已經結束（第 11 輪）

BANDS = {                               # (邊框, 窄條, 內側, 窄條寬 mm)
    "darker": ((0.12, 0.25, 0.62), (0.05, 0.10, 0.30), (0.30, 0.45, 0.75), 0.20),     # 深藍邊框外再一條更深的描邊（Sylveon 背面右邊的情況）
    "mid": ((0.18, 0.18, 0.18), (0.40, 0.40, 0.40), (0.75, 0.75, 0.75), 0.25),        # 邊框和內側中間的另一種顏色
    "lighter": ((0.93, 0.80, 0.20), (1.00, 1.00, 0.97), (0.20, 0.20, 0.25), 0.25),    # 淺色（黃）邊框外再一條更亮的白線，內側深
    "slight": ((0.18, 0.18, 0.18), (0.30, 0.30, 0.30), (0.75, 0.75, 0.75), 0.25),     # 只比深色邊框亮一點點（t 約 0.24，靠近 BAND_T）
}


@functools.lru_cache(maxsize=None)
def banded(kind, sides, blur):
    """單色邊框 + 印刷框外圈一條窄條（只在 sides 這幾邊）+ 單色內側。回傳 (照片, 定位, 外緣真值, 窄條寬)。

    外緣真值 = 邊框到窄條外緣的寬度；窄條內緣 = 外緣真值 + 窄條寬。
    """
    border, band, inside, bw = BANDS[kind]
    rng = np.random.default_rng(7)
    tex, al, truth = synth.make_texture([3.0, 2.6, 3.3, 2.9], {"border": border, "kind": "back"}, rng)
    P = synth.TEX_PPM
    px = {k: int(round(v * P)) for k, v in truth.items()}
    y0, y1, x0, x1 = px["t"], tex.shape[0] - px["b"], px["l"], tex.shape[1] - px["r"]
    tex[:] = border
    tex[y0:y1, x0:x1] = inside + rng.normal(0, 0.01, (y1 - y0, x1 - x0, 3)).astype(np.float32)
    b = int(round(bw * P))
    for s, sl in (("l", np.s_[y0:y1, x0:x0 + b]), ("r", np.s_[y0:y1, x1 - b:x1]),
                  ("t", np.s_[y0:y0 + b, x0:x1]), ("b", np.s_[y1 - b:y1, x0:x1])):
        if s in sides:
            tex[sl] = band
    corners = synth.tilted_corners(SCENE, PPM, 5.0, 30.0, 2.0)
    img = synth.render(np.clip(tex, 0, 1), al, rng, scene=SCENE, ppm=PPM, corners=corners, blur=blur, noise=0.02, jpeg=85)
    return img, card.locate(img), truth, b / P


KEY = {"left": "l", "right": "r", "top": "t", "bottom": "b"}
THIN_TOL = 0.1                          # 描邊寬是兩個台階峰的距離：0.02 mm 一格，模糊會把兩個峰再推開一點（0.20 mm 的描邊量到 0.22–0.28）


@pytest.mark.parametrize("blur", [1.2, 2.5])
def test_darker_band_counts_as_border(blur):
    """深色邊框外再一條更深的描邊：邊框量到主台階（描邊的內緣），thin_line_mm 記下描邊寬，不算「兩條線取外面」。
    改之前在這張圖上取的是描邊外緣（2.61 mm，near_line 0.22–0.24），每張照片取哪條不固定。"""
    img, loc, truth, bw = banded("darker", "r", blur)
    v = centering.measure_side(img, loc, "right")
    assert v["ok"] and abs(v["width_mm"] - (truth["r"] + bw)) < 0.06
    assert v["near_line_mm"] is None and v["thin_line_mm"] == pytest.approx(bw, abs=THIN_TOL)
    assert any("描邊" in n for n in v["notes"]) and not any("取外面那條" in n for n in v["notes"])
    left = centering.measure_side(img, loc, "left")                    # 沒有描邊的一邊不受影響
    assert left["thin_line_mm"] is None and left["near_line_mm"] is None and abs(left["width_mm"] - truth["l"]) < 0.06


@pytest.mark.parametrize("blur", [1.2, 2.5])
def test_darker_band_on_all_sides(blur):
    img, loc, truth, bw = banded("darker", "lrtb", blur)
    c = centering.measure(img, loc)
    assert c["ok"], c.get("reason")
    for s in card.SIDES:
        v = c["sides"][s]
        assert abs(v["width_mm"] - (truth[KEY[s]] + bw)) < 0.06, s
        assert v["near_line_mm"] is None, s
        assert v["thin_line_mm"] == pytest.approx(bw, abs=THIN_TOL), s


def test_intermediate_band_keeps_the_outer_step():
    """窄條是邊框和內側中間的顏色：邊框在外面那個台階就結束了（原本的做法不變）。"""
    img, loc, truth, bw = banded("mid", "r", 1.2)
    v = centering.measure_side(img, loc, "right")
    assert v["ok"] and abs(v["width_mm"] - truth["r"]) < 0.06
    assert v["near_line_mm"] is not None and v["thin_line_mm"] is None
    assert any("取外面那條" in n for n in v["notes"])


def test_band_only_slightly_lighter_than_a_dark_border_keeps_the_outer_step():
    """修復輪 R1-4：窄條只比邊框亮一點（t 約 0.24，還是過渡色那一邊）：照樣取外面那個台階。
    BAND_T 從 0 往上移（例如 0.3）這一張就會改取主台階：門檻釘在 0 附近。"""
    img, loc, truth, bw = banded("slight", "r", 1.2)
    t = []
    band_t = centering._band_t
    centering._band_t = lambda *a: t.append(band_t(*a)) or t[-1]
    try:
        v = centering.measure_side(img, loc, "right")
    finally:
        centering._band_t = band_t
    assert len(t) == 1 and 0.0 < t[0] < 0.3
    assert v["ok"] and abs(v["width_mm"] - truth["r"]) < 0.06
    assert v["near_line_mm"] is not None and v["thin_line_mm"] is None


def test_lighter_line_on_a_light_border_counts_as_border():
    """淺色邊框外再一條更亮的線、內側深：亮度在邊框「外面」（離內側更遠），一樣算邊框。"""
    img, loc, truth, bw = banded("lighter", "r", 1.2)
    v = centering.measure_side(img, loc, "right")
    assert v["ok"] and abs(v["width_mm"] - (truth["r"] + bw)) < 0.06
    assert v["near_line_mm"] is None and v["thin_line_mm"] == pytest.approx(bw, abs=THIN_TOL)


def test_band_rule_does_not_depend_on_orientation():
    """同一張照片轉 180 度：描邊換到左邊，左右兩邊的寬度和轉之前的右、左一樣，規則一樣觸發。"""
    img, loc, truth, bw = banded("darker", "r", 1.2)
    turned = np.ascontiguousarray(img[::-1, ::-1])
    a, b = centering.measure(img, loc), centering.measure(turned, card.locate(turned))
    assert a["ok"] and b["ok"]
    for s, t in (("left", "right"), ("right", "left"), ("top", "bottom"), ("bottom", "top")):
        assert abs(b["sides"][s]["width_mm"] - a["sides"][t]["width_mm"]) < 0.03, s
    assert b["sides"]["left"]["thin_line_mm"] == pytest.approx(a["sides"]["right"]["thin_line_mm"], abs=0.03)
    assert b["sides"]["right"]["thin_line_mm"] is None


def test_weak_outer_step_falls_back_cleanly(monkeypatch):
    """外面那個台階定不出位置、退回主台階時：不留「取外面那條」的註記、near_line_mm 和放大的不確定度，
    結果和一開始就沒看到外面那個台階完全一樣。"""
    img, loc, _, _ = banded("mid", "r", 1.2)
    refine, calls = centering._refine, []

    def weak_outer(m, pos, offs, a, b, thr):                        # 第一次（定外面那個台階）找不到點
        calls.append(a)
        return np.zeros((0, 2)) if len(calls) == 1 else refine(m, pos, offs, a, b, thr)

    monkeypatch.setattr(centering, "_refine", weak_outer)
    v = centering.measure_side(img, loc, "right")
    assert len(calls) == 2 and calls[0] < calls[1]                  # 真的走到退回的那條路
    monkeypatch.setattr(centering, "_refine", refine)
    step = centering._outer_step
    monkeypatch.setattr(centering, "_outer_step", lambda *a: (None, step(*a)[1]))
    plain = centering.measure_side(img, loc, "right")
    assert v["near_line_mm"] is None and v["thin_line_mm"] is None
    assert not any("取外面那條" in n for n in v["notes"])
    for k in ("width_mm", "sigma_mm", "notes", "ok", "points"):
        assert v[k] == plain[k], k
