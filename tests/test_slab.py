"""評級盒（slab）：卡片裝在透明硬殼裡拍。tcg_grader/slab.py 和 card.locate 的評級盒路線。執行：python -m pytest -q tests/test_slab.py

合成照片：synth.py 畫卡片，這裡在桌面上先畫評級盒（透明塑膠讓桌面變霧、外緣、標籤、凹槽稜線、卡片和凹槽之間的暗縫），
卡片疊上去以後再加一道斜的反光（蓋過塑膠和卡片）。尺寸照真實的 PSA 盒子：卡片四周到盒子外緣左右各 9 mm、
下面 10 mm、上面 47 mm（標籤在卡片上面 13–33 mm）；凹槽稜線在卡片外面 1.2 mm，是比塑膠亮一點的細線（真實照片：縫 L* 37、稜線 58、旁邊的塑膠 54）。
"""
import functools
import importlib.util

import cv2
import numpy as np
import pytest

import synth
from tcg_grader import card, quality, slab

needs_vision = pytest.mark.skipif(importlib.util.find_spec("Vision") is None, reason="沒有 Apple Vision（只有 macOS 有）")
SCENE, PPM = (4000, 3000), 24.0
WIDTHS = (3.0, 2.6, 3.3, 2.9)


def mm_to_px(corners, pts_mm):
    H = cv2.getPerspectiveTransform(card.MM_CORNERS.astype(np.float32), np.asarray(corners, np.float32))
    return cv2.perspectiveTransform(np.array([pts_mm], np.float32), H)[0]


def _box(c, x0, y0, x1, y1):
    return np.round(mm_to_px(c, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * 16).astype(np.int32)


def draw_slab(back, c, ppm):
    """在背景 back 上畫評級盒（c = 卡片四個角，TL, TR, BR, BL）。回傳新的背景。"""
    img = back.copy()
    body = np.zeros(img.shape[:2], np.float32)
    cv2.fillPoly(body, [_box(c, -9, -47, 72, 98)], 1.0, cv2.LINE_AA, shift=4)
    img = img * (1 - 0.18 * body[..., None]) + 0.18 * body[..., None] * np.float32([0.92, 0.92, 0.94])   # 塑膠：桌面變霧
    w = max(1, int(round(0.4 * ppm)))
    cv2.polylines(img, [_box(c, -9, -47, 72, 98)], True, (0.95, 0.95, 0.97), w, cv2.LINE_AA, shift=4)  # 盒子外緣
    cv2.polylines(img, [_box(c, -8.4, -46.4, 71.4, 97.4)], True, (0.30, 0.28, 0.27), w, cv2.LINE_AA, shift=4)
    cv2.fillPoly(img, [_box(c, -6, -33, 69, -13)], (0.80, 0.12, 0.12), cv2.LINE_AA, shift=4)          # 標籤（紅框白底黑字）
    cv2.fillPoly(img, [_box(c, -4.5, -31.5, 67.5, -14.5)], (0.95, 0.95, 0.93), cv2.LINE_AA, shift=4)
    for k, y in enumerate((-29.0, -25.5, -22.0, -18.5)):
        cv2.fillPoly(img, [_box(c, -2.5, y, 30 + 6 * (k % 2), y + 2.0)], (0.08, 0.08, 0.08), cv2.LINE_AA, shift=4)
        cv2.fillPoly(img, [_box(c, 46, y, 62, y + 2.0)], (0.08, 0.08, 0.08), cv2.LINE_AA, shift=4)
    cv2.polylines(img, [_box(c, -4.5, -5, 67.5, 93)], True, (0.55, 0.52, 0.50), w, cv2.LINE_AA, shift=4)   # 凹槽外側的台階
    gap = np.zeros(img.shape[:2], np.float32)                                                           # 卡片和凹槽之間的暗縫
    cv2.fillPoly(gap, [_box(c, -1.2, -1.2, 64.2, 89.2)], 1.0, cv2.LINE_AA, shift=4)
    img = img * (1 - 0.35 * gap[..., None])
    ridge = np.zeros(img.shape[:2], np.float32)                                                         # 凹槽稜線：比塑膠亮一點的細線
    cv2.polylines(ridge, [_box(c, -1.2, -1.2, 64.2, 89.2)], True, 1.0, max(1, int(round(0.25 * ppm))), cv2.LINE_AA, shift=4)
    return np.clip(img + 0.10 * ridge[..., None], 0, 1)   # 真實照片（out/scans/20261219-224913-9be7 正面右邊）：縫 L* 37、稜線 58、塑膠 54


def reflections(img, c, ppm, rng):
    """兩道斜的柔和反光，蓋過塑膠和卡片（亮度 +0.10–0.16）。"""
    h, w = img.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    cx, cy = np.mean(c, 0)
    out = img.copy()
    for k in range(2):
        a = np.deg2rad(rng.uniform(30, 60))
        d = (x - cx) * np.cos(a) + (y - cy) * np.sin(a) - rng.uniform(-30, 30) * ppm
        out += rng.uniform(0.10, 0.16) * np.exp(-(d / (rng.uniform(3, 6) * ppm)) ** 2)[..., None]
    return np.clip(out, 0, 1)


@functools.lru_cache(maxsize=None)
def slab_photo(bg="wood", style="front", rot=3.0, seed=1, shift=(0.0, 0.0)):
    """評級盒照片。回傳 (影像, 真正的四個角 TL, TR, BR, BL)。rot = 卡片在畫面裡轉幾度（93 = 橫放）。
    shift = 卡片在凹槽裡偏了多少 mm（盒子往反方向畫）：凹槽每邊比卡片寬 1.2 mm，偏 0.9 mm 時一邊的縫只剩 0.3 mm。"""
    rng = np.random.default_rng(seed)
    st = synth.FRONT if style == "front" else synth.BACK
    tex, al, _ = synth.make_texture(list(WIDTHS), st, rng)
    scene = SCENE if abs(rot) < 45 else SCENE[::-1]
    raw = synth.tilted_corners(scene, PPM, 2.0, 30.0, rot)
    up = (raw[0] + raw[1] - raw[2] - raw[3]) / 2
    raw = raw - up / np.linalg.norm(up) * 20 * PPM          # 盒子往卡片的上面多長 47 mm：卡片往「下」移，整個盒子才在畫面裡
    corners = card._order(raw)
    back = synth.background(bg, scene, PPM, rng) if bg == "wood" else np.full(scene + (3,), 0.06, np.float32)
    back = draw_slab(back, mm_to_px(raw, np.array([[0, 0], [63, 0], [63, 88], [0, 88]], float) - shift) if any(shift) else raw, PPM)
                                                           # raw 的順序就是貼圖的 TL, TR, BR, BL
    img = synth.render(tex, al, rng, scene=scene, ppm=PPM, corners=raw, bg=back, blur=1.5, noise=0.02, jpeg=85)
    return reflections(img, raw, PPM, rng), corners


def bare_photo(bg="wood", style="front"):
    rng = np.random.default_rng(1)
    tex, al, _ = synth.make_texture(list(WIDTHS), synth.FRONT if style == "front" else synth.BACK, rng)
    raw = synth.tilted_corners(SCENE, PPM, 0.0, 30.0, 3.0)
    back = synth.background(bg, SCENE, PPM, rng)
    img = synth.render(tex, al, rng, scene=SCENE, ppm=PPM, corners=raw, bg=back, blur=1.5, noise=0.02, jpeg=85)
    return img, card._order(raw)


def corner_err_mm(loc, corners):
    return np.linalg.norm(loc["corners"] - corners, axis=1).max() / loc["px_per_mm"]


@needs_vision
@pytest.mark.parametrize("bg", ["wood", "dark"])
@pytest.mark.parametrize("style", ["front", "back"])
@pytest.mark.parametrize("rot", [3.0, 93.0])
def test_card_in_slab_is_located_at_its_cut_edge(bg, style, rot):
    """隔著評級盒：外緣落在卡片切邊上（不是凹槽稜線、盒子、印刷框），誤差 < 0.1 mm，而且說卡片在評級盒裡。"""
    img, corners = slab_photo(bg, style, rot)
    loc = card.locate(img, {"f35": 25.0})
    assert corner_err_mm(loc, corners) < 0.1
    assert loc["slab"]["in_slab"]
    assert loc["silhouette_ratio"] is None                 # 盒子裡的前景遮罩是盒子：不拿來比
    assert any(w["code"] == "slab" for w in loc["warnings"])
    q = quality.check(img, loc)
    assert not any("輪廓小" in f for f in q["fail"])
    assert quality.SLAB_NOTE in q["warn"]                   # 提醒：塑膠上的痕跡會被當成卡上的


@needs_vision
@pytest.mark.parametrize("bg", ["wood", "holes"])
def test_bare_card_is_not_a_slab(bg):
    img, corners = bare_photo(bg)
    loc = card.locate(img)
    assert corner_err_mm(loc, corners) < 0.05
    assert not loc["slab"]["in_slab"]
    assert loc["silhouette_ratio"] is not None
    assert quality.SLAB_NOTE not in quality.check(img, loc)["warn"]


@needs_vision
@pytest.mark.parametrize("style", ["front", "back"])
def test_card_on_a_book_is_not_a_slab(style):
    """tests/test_locate.py 的「卡片放在一本深色的書上」：照樣找得到卡片，而且不是評級盒（書的邊離卡片很遠，也沒有凹槽稜線）。"""
    scene, ppm = (5600, 4200), 20.0
    rng = np.random.default_rng(1)
    tex, al, _ = synth.make_texture(list(WIDTHS), synth.FRONT if style == "front" else synth.BACK, rng)
    raw = synth.tilted_corners(scene, ppm, 0.0, 30.0, 3.0)
    corners = card._order(raw)
    back = synth.background("wood", scene, ppm, rng)
    book = mm_to_px(corners, [[-25, -40], [95, -40], [95, 160], [-25, 160]])
    cv2.fillPoly(back, [np.round(book).astype(np.int32)], (0.07, 0.07, 0.08))
    img = synth.render(tex, al, rng, scene=scene, ppm=ppm, corners=raw, bg=back, blur=1.5, noise=0.02, jpeg=85)
    loc = card.locate(img, {"f35": 25.0})
    assert corner_err_mm(loc, corners) < 0.1
    assert not loc["slab"]["in_slab"]


def _lines(*texts):
    return [{"text": t, "confidence": 0.9} for t in texts]


@pytest.mark.parametrize("texts,grader,grade_text,grade,cert", [
    (("2026 POKEMON ASC EN", "TEAM ROCKET'S MIMIKYU", "ILLUSTRATION RARE", "PA", "#238", "GEM MT", "10", "123456789"),
     None, "GEM MT 10", 10.0, "123456789"),                                 # 這次真實照片正面的標籤，Vision 讀到的原文
    (("PSA", "1999 POKEMON GAME", "CHARIZARD-HOLO", "MINT 9", "12345678"), "PSA", "MINT 9", 9.0, "12345678"),
    (("2023 POKEMON SV", "PIKACHU", "NM-MT 8", "87654321", "PSA"), "PSA", "NM-MT 8", 8.0, "87654321"),
    (("BECKETT", "GEM MINT 9.5", "0012345678"), "BGS", "GEM MINT 9.5", 9.5, "0012345678"),
    (("PSA", "PSA", "123456789"), "PSA", None, None, "123456789"),          # 背面的標籤：只有公司和證書編號
    (("2023 POKEMON SVP EN", "CHARIZARD EX", "#056", "GEM MT", "10", "12345678"), None, "GEM MT 10", 10.0, "12345678"),
    (("PSA", "2023 POKEMON", "MEW EX", "#151", "GEM MT 10", "87654321"), "PSA", "GEM MT 10", 10.0, "87654321"),
    (("2019 POKEMON SM", "PIKACHU & ZEKROM GX TAG TEAM", "PA", "GEM MT", "10", "11112222"), None, "GEM MT 10", 10.0, "11112222"),
    (("2024 POKEMON", "MASTER BALL ACE SPEC", "PA", "MINT", "9", "33334444"), None, "MINT 9", 9.0, "33334444"),
    (("PSA", "1999 POKEMON", "CHARIZARD", "EX", "5", "44445555"), "PSA", "EX 5", 5.0, "44445555"),   # 真的 EX 5：整行只有 EX
    (("TAG", "GEM MINT 10", "0012345678"), "TAG", "GEM MINT 10", 10.0, "0012345678"),
    (("PSA", "CHARIZARD EX", "VG-EX", "4", "55556666"), "PSA", "VG-EX 4", 4.0, "55556666"),   # 卡名的 EX 比 VG-EX 排前面也不能取
])
def test_label_parser_reads_grades(texts, grader, grade_text, grade, cert):
    got = slab.parse_label(_lines(*texts))
    assert got is not None
    assert (got["grader"], got["grade_text"], got["grade"], got["cert"]) == (grader, grade_text, grade, cert)
    assert 0 < got["confidence"] <= 1
    assert got["label_text"] == "\n".join(texts)


def test_label_parser_reads_grade_on_the_next_line_by_position():
    lines = [{"text": "GEM MT", "confidence": 0.9, "box": [0.7, 0.3, 0.2, 0.1]},
             {"text": "9", "confidence": 0.9, "box": [0.1, 0.8, 0.05, 0.1]},           # 遠的單獨數字（不是分數）
             {"text": "10", "confidence": 0.9, "box": [0.75, 0.42, 0.05, 0.1]},
             {"text": "PSA 123456789", "confidence": 0.9, "box": [0.6, 0.6, 0.3, 0.1]}]
    assert slab.parse_label(lines)["grade_text"] == "GEM MT 10"


@pytest.mark.parametrize("texts", [
    ("Pikachu EX", "HP 120", "Thunder 9"),                                   # 卡片上的字
    ("Choose 1 of your opponent's Active Pokemon", "HP 60"),
    ("MINT 9",),                                                             # 只有分數，沒有公司也沒有證書編號
    ("2026 POKEMON ASC EN", "#238"),
    (),
])
def test_label_parser_rejects_non_labels(texts):
    assert slab.parse_label(_lines(*texts)) is None


# ---------------------------------------------------------------- 直線路線（_from_lines、_slab_card_inside）：一般的粗定位都是盒子的時候

def _no_coarse(monkeypatch):
    """前景遮罩、Vision 矩形、Otsu 全都不是卡片（真實照片正面就是這樣）：只剩直線路線。"""
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([], []))


@needs_vision
@pytest.mark.parametrize("bg,style,rot,shift", [
    ("wood", "front", 3.0, (0.0, 0.0)),
    ("dark", "back", 93.0, (0.0, 0.0)),
    ("wood", "front", 3.0, (0.9, 0.0)),      # 卡片偏在凹槽一邊：那一邊的縫只剩 0.3 mm
    ("wood", "back", 93.0, (-0.9, 0.9)),
])
def test_slab_found_by_lines_when_coarse_candidates_are_the_slab(monkeypatch, bg, style, rot, shift):
    img, corners = slab_photo(bg, style, rot, shift=shift)
    _no_coarse(monkeypatch)
    loc = card.locate(img, {"f35": 25.0})
    assert loc["method"] == "lines"
    assert corner_err_mm(loc, corners) < 0.1
    assert loc["slab"]["in_slab"]


@needs_vision
@pytest.mark.parametrize("style,rot", [("front", 3.0), ("back", 93.0)])
def test_slab_outline_that_happens_to_be_card_shaped_is_replaced_by_the_card(monkeypatch, style, rot):
    """真實照片正面轉 90 度：唯一合格的候選是盒子兩側 + 標籤下緣 + 盒子底邊圍成的矩形（81 × 111 mm，寬高比和 63:88 差 2%）。
    選出來以後要在它裡面找到卡片。"""
    img, corners = slab_photo("wood", style, rot)
    outline = mm_to_px(corners, [[-9, -13], [72, -13], [72, 98], [-9, 98]]).astype(np.float64)
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([("vision_mask", outline)], [outline]))
    loc = card.locate(img, {"f35": 25.0})
    assert loc["method"] == "lines"
    assert corner_err_mm(loc, corners) < 0.1
    assert loc["slab"]["in_slab"]
    assert loc["silhouette_ratio"] is None


@needs_vision
def test_card_candidate_beats_a_card_shaped_slab_outline(monkeypatch):
    """卡片和「盒子兩側 + 標籤下緣 + 盒子底邊」都合格時，選擇的時候就取卡片（_slab_inside），不用等事後再找一次。"""
    img, corners = slab_photo("wood", "front", 3.0)
    outline = mm_to_px(corners, [[-9, -13], [72, -13], [72, 98], [-9, 98]]).astype(np.float64)
    near = mm_to_px(corners, [[0.5, 0.5], [62.5, 0.5], [62.5, 87.5], [0.5, 87.5]]).astype(np.float64)
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([("vision_rect", near), ("vision_mask", outline)], []))
    monkeypatch.setattr(card, "_slab_card_inside", lambda *a: None)
    loc = card.locate(img, {"f35": 25.0})
    assert corner_err_mm(loc, corners) < 0.1


@needs_vision
@pytest.mark.parametrize("sides", ["four", "two"])
def test_well_shaped_silhouette_does_not_push_the_card_out_to_the_ridge(monkeypatch, sides):
    """前景遮罩剛好是凹槽（卡片外 1.2 mm，卡片形狀）：剪影防呆會把邊往外推到凹槽稜線上。
    四邊都推、每邊都不到 3 mm、外面看得到評級盒的結構時不推（_fit_checked 的 SLAB_WELL_MM）；
    只推兩邊時，推出去的那兩邊線內是縫、不是邊框，也不推（_same_border）。"""
    img, corners = slab_photo("wood", "front", 3.0)
    near = mm_to_px(corners, [[0.5, 0.5], [62.5, 0.5], [62.5, 87.5], [0.5, 87.5]]).astype(np.float64)
    x1, y1 = (64.2, 89.2) if sides == "four" else (63.0, 88.0)
    well = mm_to_px(corners, [[-1.2, -1.2], [x1, -1.2], [x1, y1], [-1.2, y1]]).astype(np.float64)
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([("vision_rect", near)], [well]))
    loc = card.locate(img, {"f35": 25.0})
    assert loc["method"] == "vision_rect"
    assert corner_err_mm(loc, corners) < 0.1


@needs_vision
@pytest.mark.parametrize("order", ["outer_first", "card_first"])
def test_card_beats_a_bigger_candidate_on_the_well_ridge(monkeypatch, order):
    """新 app 的評級盒照片（手機裁到盒子附近）：前景遮罩、Vision 矩形擬合出一個有一兩邊停在凹槽稜線上（切邊外 0.3–1.8 mm）的四邊形，
    比卡片大 1% 以上；以前「取最外面的」會選它，結果不在評級盒裡、剪影（整個盒子）比例 0.61，正面整個不判。
    裡面那個在評級盒裡、外面那個不在、而且每一邊都在 3 mm（凹槽稜線的範圍）以內：取裡面那個（_in_well）。和候選的順序無關。"""
    img, corners = slab_photo("wood", "front", 3.0)
    near = mm_to_px(corners, [[0.5, 0.5], [62.5, 0.5], [62.5, 87.5], [0.5, 87.5]]).astype(np.float64)
    outer = mm_to_px(corners, [[-1.2, -1.2], [64.2, -1.2], [63.0, 88.0], [0.0, 88.0]]).astype(np.float64)
    cands = [("vision_mask", outer), ("vision_rect", near)]
    if order == "card_first":
        cands = cands[::-1]
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: (cands, []))
    monkeypatch.setattr(card, "_slab_card_inside", lambda *a: None)
    fit_checked = card._fit_checked

    def fake(rgb, quad, silhouettes, f_px):                 # 合成的稜線太淡，擬合會自己跳回切邊：外面那個用小的搜尋半徑，停在稜線上
        return card.fit_outer_edges(rgb, quad, (0.6, 0.4)) if quad is outer else fit_checked(rgb, quad, silhouettes, f_px)
    monkeypatch.setattr(card, "_fit_checked", fake)
    monkeypatch.setattr(card, "_on_background", lambda *a: False)  # 真實照片的縫和邊框只差 15，_on_background（25）抓不到；合成的縫比較暗
    on_ridge = card.fit_outer_edges(img, outer, (0.6, 0.4))
    assert min(card._gaps(corners.astype(float), on_ridge[0])[:2]) > 1.0   # 前提：外面那個真的停在稜線上、比卡片大
    loc = card.locate(img, {"f35": 25.0})
    assert corner_err_mm(loc, corners) < 0.1
    assert loc["slab"]["in_slab"]


# ---------------------------------------------------------------- 真實照片（out/scans 沒有這次掃描時跳過）

REAL = "out/scans/20261219-224913-9be7/upload/"
# 轉 0 度的結果，畫在只有卡片的裁切上看過：四邊都在切邊上（out/lab/slab/repair/front_top_0v180.jpg、front_bot_2clusters.jpg）
REAL_CORNERS = {"front": [[2410.88, 3155.04], [3713.51, 3167.86], [3693.12, 4977.64], [2397.94, 4965.34]],
                "back": [[2389.04, 3154.96], [3639.95, 3165.4], [3611.7, 4898.75], [2385.43, 4888.99]]}


def _unrotate(pts, shape0, k):
    """np.rot90(影像, k) 上的點 → 原圖座標。"""
    shapes = [shape0[:2]]
    for _ in range(k):
        shapes.append(shapes[-1][::-1])
    for j in range(k, 0, -1):
        pts = np.c_[shapes[j - 1][1] - 1 - pts[:, 1], pts[:, 0]]
    return card._order(pts)


@needs_vision
@pytest.mark.parametrize("face,k", [("front", 0), ("front", 1), ("front", 2), ("front", 3), ("back", 0), ("back", 1)])
def test_real_psa_slab_photo_at_any_rotation(face, k):
    """第一張 PSA 10（整個盒子拍進來、卡片 20 px/mm）。照片轉 90 度時，正面以前會選到盒子本身（26.5 px/mm）或找不到卡片；
    轉 180 度時有一個角停在標籤邊上，差 1.2 mm。"""
    import os
    from tcg_grader import scan
    path = os.path.join(os.path.dirname(__file__), "..", REAL, face + ".heic")
    if not os.path.exists(path):
        pytest.skip("沒有這次掃描的照片")
    rgb, exif = scan._open(path)
    loc = card.locate(np.ascontiguousarray(np.rot90(rgb, k)), exif)
    got = _unrotate(loc["corners"], rgb.shape, k)
    # 0.15 mm：標籤那一邊只有六成找得到清楚的邊界（凹槽稜線在外面 0.75 mm），轉不同角度時那一邊的兩個角會差到 0.12 mm
    assert np.abs(got - REAL_CORNERS[face]).max() / loc["px_per_mm"] < 0.15
    assert loc["slab"]["in_slab"]


REAL2 = "out/scans/20261220-133320-7651/upload/"
# 新 app 拍的同一個評級盒（手機裁到盒子附近，22 px/mm）。四個角畫在只有卡片的裁切上看過：四邊都在切邊上（out/build/wf7/slab/）
REAL2_CORNERS = {"front": [[466.8, 1052.1], [1856.6, 1052.7], [1858.1, 2997.9], [450.9, 2997.5]],
                 "back": [[452.94, 1055.88], [1830.9, 1045.46], [1839.14, 2972.02], [464.68, 2976.65]]}


@needs_vision
@pytest.mark.parametrize("face", ["front", "back"])
def test_real_psa_slab_photo_cropped_by_the_app(face):
    """以前正面抓到一個上邊停在凹槽稜線上（切邊外 1.9 mm）、右邊斜著跨過切邊的四邊形，不在評級盒裡，剪影比例 0.61，正面整個不判。"""
    import os
    from tcg_grader import scan
    path = os.path.join(os.path.dirname(__file__), "..", REAL2, face + ".heic")
    if not os.path.exists(path):
        pytest.skip("沒有這次掃描的照片")
    rgb, exif = scan._open(path)
    loc = card.locate(rgb, exif)
    assert np.abs(loc["corners"] - REAL2_CORNERS[face]).max() / loc["px_per_mm"] < 0.15
    assert loc["slab"]["in_slab"]
    assert loc["silhouette_ratio"] is None
    assert not any("輪廓小" in f for f in quality.check(rgb, loc)["fail"])


# ---------------------------------------------------------------- slab.geometry 本身

GPPM, GOX, GOY = 20.0, 40.0, 70.0


def _geo_scene(ridge=0.05, ridge_mm=1.2, ridge_sides=4, wall=0.0, wall_mm=9.0, band=0.0, seed=0):
    """木頭一樣有雜訊的背景、一張灰色的卡（不歪不斜），外面畫：凹槽稜線（ridge_sides 邊，離切邊 ridge_mm）、兩個長邊外面 wall_mm
    的盒子邊、上面 13 和 33 mm 的標籤上下緣。強度是比背景亮多少（0–1）。回傳 (影像, geometry 要的 loc)。
    背景雜訊本身的峰大約 1.3 倍，0.01 的線大約 1.65 倍，0.015 以上 2.3 倍以上。"""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(0.6 + 0.03 * rng.standard_normal((int(230 * GPPM), int(150 * GPPM))).astype(np.float32), (0, 0), 1.0)

    def px(x, y):
        return int(round((GOX + x) * GPPM)), int(round((GOY + y) * GPPM))

    def line(p, q, a):
        cv2.line(img, px(*p), px(*q), 0.6 + a, max(1, int(0.2 * GPPM)), cv2.LINE_AA)

    r = ridge_mm
    for p, q in [((-r, -r), (63 + r, -r)), ((63 + r, -r), (63 + r, 88 + r)),
                 ((63 + r, 88 + r), (-r, 88 + r)), ((-r, 88 + r), (-r, -r))][:ridge_sides if ridge else 0]:
        line(p, q, ridge)
    if wall:
        line((-wall_mm, -50), (-wall_mm, 100), wall)
        line((63 + wall_mm, -50), (63 + wall_mm, 100), wall)
    if band:
        line((-10, -13), (73, -13), band)
        line((-10, -33), (73, -33), band)
    cv2.rectangle(img, px(0, 0), px(63, 88), 0.3, -1)
    c = np.array([px(0, 0), px(63, 0), px(63, 88), px(0, 88)], float)
    return np.repeat(img[..., None], 3, 2).clip(0, 1), {"Hinv": np.linalg.inv(card.homography(c)), "px_per_mm": GPPM}


@pytest.mark.parametrize("kw,in_slab", [
    (dict(wall=0.05), True),                                   # 四邊稜線 + 兩側盒子的邊
    (dict(ridge_sides=3, band=0.05), True),                    # 三邊稜線 + 標籤
    (dict(ridge_sides=2, wall=0.05, band=0.05), True),         # 卡片偏在一個角：兩邊稜線 + 盒子的邊 + 標籤
    (dict(), False),                                           # 只有四邊稜線（卡套四邊封口、桌墊的框）
    (dict(ridge_sides=3, wall=0.05, wall_mm=7.0), False),      # 卡套（上面開口）裝在硬卡夾裡：沒有標籤要四邊都有稜線
    (dict(wall=0.05, wall_mm=20.0), False),                    # 20 mm 外的直線不是盒子的邊（書、桌墊）
    (dict(ridge=0.01, wall=0.05), False),                      # 只有 1.65 倍的淡線不算稜線
    (dict(ridge=0.0, wall=0.05, band=0.05), False),            # 沒有稜線：盒子的邊、標籤都有也不算
    (dict(ridge_mm=0.5, wall=0.05), False),                    # 切邊外 0.5 mm 的線是切邊本身模糊的尾巴，不是稜線
])
def test_slab_geometry_rules(kw, in_slab):
    rgb, loc = _geo_scene(**kw)
    assert slab.geometry(rgb, loc)["in_slab"] == in_slab


def test_slab_geometry_confidence_counts_ridges():
    rgb, loc = _geo_scene(ridge_sides=2, wall=0.05, band=0.05)
    assert slab.geometry(rgb, loc)["confidence"] == 0.8      # 0.2 × 2 邊稜線 + 0.2 盒子的邊 + 0.2 標籤


# ---------------------------------------------------------------- 卡套、硬卡夾不是評級盒

def _holder_photo(style, bg, sleeve=True):
    """卡套（66 × 93 mm、上面開口）裝在硬卡夾（外面 77 × 103 mm）裡（審查用的合成照片同一套畫法）。"""
    rng = np.random.default_rng(2)
    tex, al, _ = synth.make_texture(list(WIDTHS), synth.FRONT if style == "front" else synth.BACK, rng)
    raw = synth.tilted_corners(SCENE, PPM, 2.0, 30.0, 3.0)
    corners = card._order(raw)
    back = synth.background("wood", SCENE, PPM, rng) if bg == "wood" else np.full(SCENE + (3,), 0.06, np.float32)

    def haze(img, box, a):
        m = np.zeros(img.shape[:2], np.float32)
        cv2.fillPoly(m, [_box(raw, *box)], 1.0, cv2.LINE_AA, shift=4)
        return img * (1 - a * m[..., None]) + a * m[..., None] * np.float32([0.92, 0.92, 0.94])

    w = max(1, int(round(0.4 * PPM)))
    back = haze(back, (-6, -11, 71, 92), 0.18)
    cv2.polylines(back, [_box(raw, -6, -11, 71, 92)], True, (0.95, 0.95, 0.97), w, cv2.LINE_AA, shift=4)
    cv2.polylines(back, [_box(raw, -4.5, -9.5, 69.5, 90.5)], True, (0.40, 0.38, 0.37), max(1, w // 2), cv2.LINE_AA, shift=4)
    if sleeve:
        back = haze(back, (-1.5, -5, 64.5, 89.5), 0.10)
        r = np.zeros(back.shape[:2], np.float32)
        cv2.polylines(r, [_box(raw, -1.5, -5, 64.5, 89.5)], True, 1.0, max(1, int(0.2 * PPM)), cv2.LINE_AA, shift=4)
        back = np.clip(back + 0.12 * r[..., None], 0, 1)
    img = synth.render(tex, al, rng, scene=SCENE, ppm=PPM, corners=raw, bg=back, blur=1.5, noise=0.02, jpeg=85)
    return img, corners


@needs_vision
@pytest.mark.parametrize("style,bg", [("back", "wood"), ("front", "dark")])
def test_sleeve_in_toploader_is_not_a_slab(style, bg):
    """卡套的邊在卡片外 1.5 mm（三邊，上面開口）、硬卡夾的兩側在 6–8 mm：以前被當成評級盒。
    （定位本身：硬卡夾的矩形有時會被當成卡片，這是本來就有的問題，見報告；這裡只檢查不會說是評級盒）"""
    img, corners = _holder_photo(style, bg)
    loc = card.locate(img, {"f35": 25.0})
    assert not loc["slab"]["in_slab"]
    assert quality.SLAB_NOTE not in quality.check(img, loc)["warn"]


def test_label_from_the_other_face_fills_missing_grader():
    """這張 PSA 10 正面讀不到 PSA 字樣（logo 讀成 PA），背面讀得到：合起來是 PSA。兩面證書編號不同時不補。"""
    front = slab.parse_label(_lines("2026 POKEMON ASC EN", "PA", "#238", "GEM MT", "10", "123456789"))
    back = slab.parse_label(_lines("PSA", "123456789"))
    got = slab.merge_labels(front, back)
    assert (got["grader"], got["grade_text"], got["cert"]) == ("PSA", "GEM MT 10", "123456789")
    other = slab.parse_label(_lines("PSA", "99999999"))
    assert slab.merge_labels(front, other)["grader"] is None and slab.merge_labels(front, other)["cert_conflict"]
    assert slab.merge_labels(None, back) == back


# ---------------------------------------------------------------- 卡名（scan.card_name）：官方資料 > 標籤 > 卡面，讀壞的字不顯示

from tcg_grader import reference, scan, store   # noqa: E402

LINES2 = ["TNLIVION ASC EN", "&M ROCKET'S MIMIKYU", "ILLUSTRATION RARE"]     # 新 app 拍的同一個評級盒：標籤第一個字讀壞了
LINES1 = ["PETFGA", "2026 POKEMON ASC EN", "TEAM ROCKET'S MIMIKYU", "ILLUSTRATION RARE"]


def _sl(lines, cert="123456789"):
    return {"cert": cert, "faces": {"front": {"card_line": list(lines)}, "back": {"card_line": []}}}


@pytest.fixture
def no_refs(monkeypatch):
    monkeypatch.setattr(reference, "_index", lambda: {})
    monkeypatch.setattr(store, "all_ids", lambda: [])


def test_plausible_name():
    for ok in ("Team Rocket's Mimikyu", "Pikachu & Zekrom GX", "Farfetch'd", "Mr. Mime", "Porygon-Z", "Porygon2", "Type: Null",
               "Nidoran♀", "Flabébé", "Umbreon ex"):
        assert scan.plausible_name(ok), ok
    for bad in ("&m Rocket's Mimikyu", "#238 Mimikyu", "Mim|kyu", "", None, "ab", "238/217"):
        assert not scan.plausible_name(bad), bad


def test_label_word_misread_is_filled_from_the_card_face():
    """標籤那一行第一個字讀成「&M」（以前卡名就顯示「&m Rocket's Mimikyu」）：那個字用卡面同一個位置讀到的字，其他字照標籤（印的比較好讀）。"""
    assert scan.label_name(_sl(LINES2), "Team Rockets Minnikyu") == "Team Rocket's Mimikyu"
    assert scan.label_name(_sl(LINES1), "Team Rockett Mimnikyu") == "Team Rocket's Mimikyu"
    assert scan.label_name(_sl(["AM ROCKET'S MIMIKYU"]), "Team Rockett Mimiksyu") == "Team Rocket's Mimikyu"   # 開頭被吃掉的字
    assert scan.label_name(_sl(["&M ROCKET'S MIMIKYU"]), "Rockets Minnikyu") == "Rockets Minnikyu"   # 字數不一樣：不拼，用卡面的
    assert scan.label_name(_sl(["&M ROCKET'S MIMIKYU"]), "Rocket|s Minnikyu") is None             # 兩邊都不像卡名：不顯示


def test_card_name_prefers_the_official_record(monkeypatch):
    """refs/ 裡有這個編號的官方資料、官方卡名和讀到的像：用官方卡名，讀到的原文留著。同編號的別張卡（不像）不會被選到。"""
    idx = {"team rocket's mimikyu|238/217": {"name": "Team Rocket's Mimikyu", "number": "238/217", "file": "x.jpg"},
           "team rocket's giovanni|238/182": {"name": "Team Rocket's Giovanni", "number": "238/182", "file": "y.jpg"}}
    monkeypatch.setattr(reference, "_index", lambda: idx)
    monkeypatch.setattr(store, "all_ids", lambda: [])
    got = scan.card_name({"name": "Team Rockets Minnikyu", "number": "238/217", "set_hint": "ASC"}, _sl(LINES2), "s2")
    assert (got["name"], got["name_by"], got["name_ocr"]) == ("Team Rocket's Mimikyu", "official", "Team Rockets Minnikyu")
    assert got["number"] == "238/217"
    raw = scan.card_name({"name": "Team Rockets Minnikyu", "number": "238/217"}, None, "s3")          # 沒有評級盒也一樣
    assert raw["name"] == "Team Rocket's Mimikyu"


def test_card_name_agrees_with_another_scan_of_the_same_slab(monkeypatch):
    """沒有官方資料（離線、沒下載過）：和同一個評級盒（同證書編號）的另一次掃描認出的卡名一樣的那個讀法優先，寫法也照那一次。"""
    monkeypatch.setattr(reference, "_index", lambda: {})
    other = {"card": {"name": "Team Rocket's Mimikyu", "number": "238/217"}, "slab": {"cert": "123456789"}}
    monkeypatch.setattr(store, "all_ids", lambda: ["s1", "s2"])
    monkeypatch.setattr(store, "load", lambda sid: other if sid == "s1" else None)
    got = scan.card_name({"name": "Team Rockets Minnikyu", "number": "238/217"}, _sl(["&M ROCKET'S MIMIKYU XX"]), "s2")
    assert got["name"] == "Team Rocket's Mimikyu" and got["name_by"] == "other_scan"   # 標籤拼不起來（字數不同）、卡面讀錯：靠另一次掃描
    stranger = {"card": {"name": "Team Rocket's Mimikyu"}, "slab": {"cert": "987654321"}}
    monkeypatch.setattr(store, "load", lambda sid: stranger if sid == "s1" else None)
    got = scan.card_name({"name": "Team Rockets Minnikyu", "number": "238/217"}, _sl(["&M ROCKET'S MIMIKYU XX"]), "s2")
    assert got.get("name") == "Team Rockets Minnikyu"               # 別的證書（別的盒子）不算同一張


def test_card_name_never_shows_garbled_text(no_refs):
    got = scan.card_name({"name": "Mim|kyu", "number": None}, None, "s1")
    assert got["name"] is None
    assert scan.card_name({"name": "Sylveon", "number": "XY04"}, None, "s1") == {"name": "Sylveon", "number": "XY04"}
