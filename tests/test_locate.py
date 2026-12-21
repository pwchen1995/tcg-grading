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
STYLES = {"front": synth.FRONT, "back": synth.BACK,
          "grey": {"border": (0.25, 0.25, 0.27), "kind": "front"}}   # 深灰邊框：在淺色桌面上，邊框本身就「像陰影」


@functools.lru_cache(maxsize=None)
def photo(bg=None, style="front", scene=SCENE, ppm=PPM, tilt=0.0, rot=3.0, bow=0.0, widths=WIDTHS, bg_k=None, blur=1.5,
          table=None, shadow=None, pp=(0.0, 0.0)):
    """合成照片。回傳 (影像, 真正的四個角 TL,TR,BR,BL, 邊框寬度真值)。bg_k：背景 = 邊框顏色 × bg_k。
    table：灰色桌面的亮度；shadow：貼邊陰影往 (右, 下) 平移幾 mm（見 synth.contact_shadow）；pp：鏡頭光軸偏離畫面中心幾 px。
    style："front"（黃邊框）、"back"（藍邊框）、"grey"（深灰邊框）。"""
    rng = np.random.default_rng(1)
    st = STYLES[style]
    tex, al, truth = synth.make_texture(list(widths), st, rng)
    corners = synth.tilted_corners(scene, ppm, tilt, 30.0, rot, pp=pp)
    back = synth.background(bg, scene, ppm, rng) if bg else None
    if bg_k:
        back = np.empty(scene + (3,), np.float32)
        back[:] = np.clip(np.array(st["border"]) * bg_k, 0, 1)
    if table:
        back = np.full(scene + (3,), table, np.float32)
    if shadow:
        back = synth.contact_shadow(back, al, corners, shadow)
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
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([("test", mm_to_px(corners, quad))], [silhouette]))
    assert corner_err_mm(card.locate(img), corners) < 0.05


def test_outermost_candidate_wins(monkeypatch):
    """兩個候選都擬合得出來（一個在印刷框、一個在外緣）：取外面的那個，和順序無關。"""
    img, corners, t = photo()
    frame = mm_to_px(corners, [[t["l"], t["t"]], [63 - t["r"], t["t"]], [63 - t["r"], 88 - t["b"]], [t["l"], 88 - t["b"]]])
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([("inner", frame), ("outer", corners)], []))
    loc = card.locate(img)
    assert loc["method"] == "outer"
    assert corner_err_mm(loc, corners) < 0.05


@pytest.mark.parametrize("order", [("inner", "outer"), ("outer", "inner")])
@pytest.mark.parametrize("style", ["front", "back"])
def test_straight_edge_outside_the_card_is_background(monkeypatch, style, order):
    """卡片左右兩邊外面 1 mm 還有一條直的邊（桌墊、另一張紙、卡片外面留的一圈舊背景），有一個候選擬合在那條邊上：
    那一圈不是邊框的顏色，外緣要留在卡片上，和候選的順序無關。（真實案例：out/build/extra/card_front_pad.jpg）"""
    rng = np.random.default_rng(1)
    tex, al, t = synth.make_texture(list(WIDTHS), STYLES[style], rng)
    raw = synth.tilted_corners(SCENE, PPM, 0.0, 30.0, 3.0)
    corners = card._order(raw)
    ring = [[-1, 0], [64, 0], [64, 88], [-1, 88]]
    back = np.full(SCENE + (3,), 0.19, np.float32)
    cv2.fillPoly(back, [np.round(mm_to_px(corners, ring)).astype(np.int32)], (0.03, 0.03, 0.03))
    img = synth.render(tex, al, rng, scene=SCENE, ppm=PPM, corners=raw, bg=back, blur=1.5, noise=0.02, jpeg=85)
    fits = {"inner": card.fit_outer_edges(img, corners),
            "outer": card.fit_outer_edges(img, mm_to_px(corners, ring), card.REFINE_MM[1:])}   # 小的搜尋半徑：停在那條邊上
    assert corner_err_mm({"corners": fits["outer"][0], "px_per_mm": PPM}, mm_to_px(corners, ring)) < 0.1
    monkeypatch.setattr(card, "_candidates", lambda rgb, f_px: ([(k, k) for k in order], []))
    monkeypatch.setattr(card, "_fit_checked", lambda rgb, quad, silhouettes, f_px: fits[quad])
    loc = card.locate(img)
    assert loc["method"] == "inner"
    assert corner_err_mm(loc, corners) < 0.05
    # 反過來不能誤判：一個候選在印刷框、一個在外緣時，外緣線內就是邊框，不是背景
    frame = [[t["l"], t["t"]], [63 - t["r"], t["t"]], [63 - t["r"], 88 - t["b"]], [t["l"], 88 - t["b"]]]
    on_frame = card.fit_outer_edges(img, mm_to_px(corners, frame), card.REFINE_MM[1:])
    assert not card._on_background(img, fits["inner"], on_frame)


@needs_vision
@pytest.mark.parametrize("style,table,shadow", [
    ("front", 0.33, (0.0, 2.0)), ("front", 0.33, (-0.7, 1.5)), ("front", 0.75, (-0.7, 1.5)),
    ("back", 0.33, (0.0, 2.0)), ("back", 0.33, (-0.7, 1.5)), ("back", 0.33, (2.0, 2.0)),
    ("front", 0.33, (0.0, 0.5)), ("back", 0.33, (1.0, 1.0))])
def test_contact_shadow(style, table, shadow):
    """卡片平放在灰色桌面，一邊或相鄰兩邊貼著 0.5–2 mm 的陰影：外緣要落在卡片邊，不能落在陰影的外圈。

    陰影 2 mm 的三組（外緣偏 2.1 mm）和淺色桌面那一組（找不到卡片）在修正前會錯；其他四組修正前就是對的，留著防止改壞。
    """
    img, corners, _ = photo(style=style, table=table, shadow=shadow)
    loc = card.locate(img, {"f35": 25.0})
    assert corner_err_mm(loc, corners) < 0.05
    assert loc["confidence"] == "高" and quality.check(img, loc)["pass"]


@needs_vision
@pytest.mark.parametrize("style", ["front", "back"])
def test_card_lying_on_a_bigger_object(style):
    """卡片放在一本深色的書上（120 × 200 mm，比例 0.60，不是卡片的形狀），書放在淺色木紋桌上：
    前景遮罩抓到的是書，不是卡片。外緣要落在卡片上，也不可以拿書當剪影說「外框比卡片的輪廓小」。
    （真實案例：out/scans/20261219-170005-4173、20261219-170119-2651，修正前三張找不到卡片、一張剪影比例 0.18）"""
    scene, ppm = (5600, 4200), 20.0
    rng = np.random.default_rng(1)
    tex, al, _ = synth.make_texture(list(WIDTHS), STYLES[style], rng)
    raw = synth.tilted_corners(scene, ppm, 0.0, 30.0, 3.0)
    corners = card._order(raw)
    back = synth.background("wood", scene, ppm, rng)
    book = mm_to_px(corners, [[-25, -40], [95, -40], [95, 160], [-25, 160]])   # 卡片不在書的正中間
    cv2.fillPoly(back, [np.round(book).astype(np.int32)], (0.07, 0.07, 0.08))
    img = synth.render(tex, al, rng, scene=scene, ppm=ppm, corners=raw, bg=back, blur=1.5, noise=0.02, jpeg=85)
    loc = card.locate(img, {"f35": 25.0})
    assert corner_err_mm(loc, corners) < 0.1
    assert loc["silhouette_ratio"] is not None and loc["silhouette_ratio"] >= quality.MIN_SILHOUETTE   # 剪影是卡片本身
    assert not any("輪廓小" in f for f in quality.check(img, loc)["fail"])


@needs_vision
@pytest.mark.parametrize("style,widths", [
    ("grey", WIDTHS), ("grey", (2.0, 3.2, 2.1, 3.3)),      # 第二組：左邊和上邊的邊框比 SHADOW_MM 窄，另外兩邊比較寬
    ("back", WIDTHS), ("front", WIDTHS)])
def test_dark_border_is_not_a_shadow(style, widths):
    """淺色桌面、沒有陰影：比桌面暗的邊框不可以被當成陰影（外緣不可以跑到印刷框上）。"""
    img, corners, _ = photo(style=style, widths=widths, table=0.75)
    loc = card.locate(img, {"f35": 25.0})
    assert corner_err_mm(loc, corners) < 0.05
    assert not any("shadow" in k for e in loc["edges"].values() for k in e)


def test_lens_axis_off_centre():
    """歪 6.3 度拍、鏡頭光軸偏離照片中心 0.2 倍焦距（iPhone 近拍）：外緣是對的，寬高比卻會差 2% 左右。

    這不是「有一邊沒有落在卡片外緣」：四邊都是乾淨的單一邊界時，不可以因此把可信度降成「低」、把置中的誤差範圍放大（修正前會）。
    只有超廣角微距的照片（EXIF 說的）才這樣算；不知道是哪顆鏡頭拍的，寬高比的檢查照舊。
    """
    f_px = 25.0 / card.DIAG35 * np.hypot(*SCENE)
    img, corners, _ = photo(tilt=6.3, pp=(0.0, -0.2 * f_px))
    loc = card.locate(img, {"f35": 25.0, "ultra_wide": True})
    assert corner_err_mm(loc, corners) < 0.05
    assert loc["confidence"] == "高"                                        # 行為本身先驗（修正前判「低」）
    assert abs(loc["aspect_err"]) < card.ASPECT_OK
    assert "aspect" not in {w["code"] for w in loc["warnings"]}
    assert abs(loc["aspect_raw"]) > 0.015                                   # 真的有這個假的寬高比誤差
    assert max(loc["second_step"].values()) < card.STEP2_MAX
    plain = card.locate(img, {"f35": 25.0})
    assert plain["aspect_err"] == plain["aspect_raw"] and plain["confidence"] == "低"


def test_ultra_wide_from_exif():
    """EXIF：焦距是鏡頭規格裡最短的那顆、手機有好幾顆鏡頭 → 超廣角微距。真實照片都是 2.22 mm（規格 2.22–16.89 mm）。"""
    from PIL import Image
    def exif(f, spec):
        e = Image.Exif()
        e.get_ifd(0x8769).update({0x920A: f, 0xA432: spec, 0xA405: 25})
        return e
    assert card.ultra_wide(exif(2.22, (2.22, 16.89, 1.78, 2.8)))
    assert not card.ultra_wide(exif(6.76, (2.22, 16.89, 1.78, 2.8)))       # 主鏡頭
    assert not card.ultra_wide(exif(4.2, (4.2, 4.2, 1.8, 1.8)))            # 只有一顆鏡頭
    assert not card.ultra_wide(Image.Exif()) and not card.ultra_wide(None) and not card.ultra_wide({"f35": 25.0})


@needs_vision
def test_lens_allowance_needs_clean_edges():
    """深灰邊框、灰桌面、下邊 2 mm 的陰影、歪 4 度：分不出陰影和邊框，下邊落在陰影外圈（偏 2.1 mm）。

    這時下邊裡面還有第二個邊界，寬高比的誤差不可以算給鏡頭：可信度要是「低」，不能給一個有把握的錯數字。
    """
    img, corners, _ = photo(style="grey", table=0.33, shadow=(0.0, 2.0), tilt=4.0)
    loc = card.locate(img, {"f35": 25.0, "ultra_wide": True})
    if corner_err_mm(loc, corners) > 0.3:
        assert loc["second_step"]["bottom"] >= card.STEP2_MAX
        assert loc["confidence"] == "低" and quality.check(img, loc)["confidence"] == "低"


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
    bows = [w["text"] for w in loc["warnings"] if w["code"] == "bow"]
    assert bows and all(t.endswith("（卡片本身有一點彎）") and "鏡頭" not in t for t in bows)   # 第 7d 輪：真實照片是卡片自己的彎（正反面方向相反）


def test_aspect_warning_names_the_edge_when_only_one_looks_wrong():
    stats = {s: {"found": 1.0} for s in card.SIDES}
    clean = {s: 0.1 for s in card.SIDES}
    one = card.aspect_text(-0.026, dict(clean, bottom=0.4), stats)
    assert one.startswith("卡片寬高比和 63:88 差 -2.6%：下邊量到的可能不是卡片的外緣") and "上下的置中" in one
    side = card.aspect_text(0.03, clean, dict(stats, left={"found": 0.5}))
    assert "左邊量到的可能不是卡片的外緣" in side and "左右的置中" in side
    pair = card.aspect_text(-0.026, dict(clean, top=0.85, bottom=0.8), stats)      # 2bb3 正面量到的：上下兩邊都有第二個邊界
    assert "上邊和下邊量到的可能不是卡片的外緣" in pair and "上下的置中" in pair and "四個角" in pair
    many = card.aspect_text(-0.026, dict(clean, top=0.4, left=0.4), stats)
    assert "分不出是哪一邊" in many and "置中" in many
    assert "分不出是哪一邊" in card.aspect_text(-0.026, clean, stats)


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
