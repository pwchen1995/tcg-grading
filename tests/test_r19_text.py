"""第 19 輪：印在邊框上的字（英文卡下邊的版權那一行）不是傷；字旁邊、壓到字的刮痕和切邊的磨白照樣要報。

合成卡片：黃框正面（黑字）和藍框背面（白字），四條邊各印一行字。有官方圖 = 同一張貼圖縮到 600 × 825（和 TCGdex 的圖一樣大）；沒有官方圖 = 只看照片。
"""
import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import synth
from tcg_grader import card, damage, reference

T = synth.TEX_PPM
PPM, SCENE = 24.0, (2900, 2300)
SIDES = ("top", "right", "bottom", "left")
LINE = "©2022 Pokemon / Nintendo / Cre"
INK = {"front": (0.1, 0.1, 0.1), "back": (0.95, 0.95, 0.93)}
STYLE = {"front": synth.FRONT, "back": synth.BACK}


def at(side, along, deep):
    """沿著邊 along mm、離切邊 deep mm → 卡片座標。"""
    return {"top": (along, deep), "bottom": (along, 88 - deep), "left": (deep, along), "right": (63 - deep, along)}[side]


def printed(side, color, start=16.0, deep=1.5, em=0.75):
    """一行字，中線離切邊 deep mm（實物：b678 的版權行 em 約 0.9 mm，這裡畫小一點）。"""
    font = ImageFont.load_default(em * T)
    w, h = int(font.getlength(LINE)) + 8, int(em * T * 1.4)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((4, 0), LINE, 255, font=font)
    a = np.asarray(im, np.float32) / 255
    a = {"left": np.rot90(a), "right": np.rot90(a, -1)}.get(side, a)

    def op(tex):
        cx, cy = at(side, start + w / T / 2, deep)
        x, y = int(cx * T) - a.shape[1] // 2, int(cy * T) - a.shape[0] // 2
        box = tex[y:y + a.shape[0], x:x + a.shape[1]]
        box[:] = box * (1 - a[..., None]) + np.array(color, np.float32) * a[..., None]
    return op


def stroke(side, a0, d0, a1, d1, color, w=0.15):
    p, q = at(side, a0, d0), at(side, a1, d1)
    return lambda tex: cv2.line(tex, (int(p[0] * T), int(p[1] * T)), (int(q[0] * T), int(q[1] * T)), color, int(w * T), cv2.LINE_AA)


def texture(face, ops):
    rng = np.random.default_rng(3)
    tex, al, _ = synth.make_texture([3.0] * 4, STYLE[face], rng)
    for op in ops:
        op(tex)
    return tex, al, rng


def judge(monkeypatch, face, text=(), marks=(), official=False, off=False, ppm=PPM, blur=1.0, pic=None):
    """回傳邊框和外緣上的全部候選。official：官方圖上只有 text（或 pic），沒有 marks。off：關掉第 19 輪的規則（證明這些字本來會被報）。"""
    tex, al, rng = texture(face, list(text) + list(marks))
    img = synth.render(tex, al, rng, scene=tuple(int(v * ppm / PPM) for v in SCENE), ppm=ppm, rot_deg=2.0, persp=0.005, blur=blur, noise=0.008)
    with monkeypatch.context() as mp:
        if official:
            pic = cv2.resize(texture(face, text if pic is None else pic)[0], (600, 825), interpolation=cv2.INTER_AREA)
            pic = cv2.resize(pic, reference._size(), interpolation=cv2.INTER_CUBIC).clip(0, 1).astype(np.float32)
            pts = np.random.default_rng(0).uniform(0, 60, (50, 2))
            al_ = {"to_target": reference._fit_poly(pts, pts, np.ones(50)), "local": None}
            ref = {"L": cv2.cvtColor(pic, cv2.COLOR_RGB2Lab)[..., 0]}
            mp.setattr(reference, "identify", lambda *a: {"face": "front"})
            mp.setattr(reference, "_aligned", lambda *a: (None, ref, al_))
            mp.setattr(reference, "print_expectation", lambda *a: None)
        else:
            mp.setattr(reference, "print_expectation", lambda *a: None)
            mp.setattr(reference, "print_ink", lambda *a: None)
        if off:
            mp.setattr(damage, "_border_ink", lambda p, band, hot, *a: np.zeros(hot.shape, bool))
        res = damage.detect(img, card.locate(img))
    return [c for c in res["candidates"] + res["stains"] if c["zone"] != "surface"], res


def lines_on(cands, side):
    return [c for c in cands if c["where"] == side and c["kind"] == "scratch-like line"]


def four(face):
    return [printed(s, INK[face]) for s in SIDES]


@pytest.mark.parametrize("face", ["front", "back"])
def test_text_on_a_plain_border_is_never_a_mark(monkeypatch, face):
    before, _ = judge(monkeypatch, face, four(face), off=True)
    assert all(lines_on(before, s) for s in SIDES)                                      # 沒有這條規則時，四條邊的字都被當成刮痕
    for official in (True, False):
        got, _ = judge(monkeypatch, face, four(face), official=official)
        assert got == [], (official, [c["id"] for c in got])


@pytest.mark.parametrize("face", ["front", "back"])
@pytest.mark.parametrize("official", [True, False])
@pytest.mark.parametrize("name, path", [("字旁邊、平行", (18, 2.15, 22, 2.15)), ("從字裡面劃到空的邊框", (21, 2.4, 24.5, 0.6)),
                                        ("橫著劃過字", (18, 1.5, 26, 1.52))])
def test_a_scratch_by_or_across_the_text_is_still_reported(monkeypatch, face, official, name, path):
    """和字同一個顏色的刮痕（最難的一種）。分類和同一條刮痕畫在沒有字的邊框上一樣；只有藍框的白字例外：一整行白字讓那一段邊框
    看起來像有一片白霧（_band_glare，第 19 輪以前就這樣），白霧裡的線本來就列「分不出來」。"""
    marks = [stroke(s, *path, INK[face]) for s in SIDES]
    alone, _ = judge(monkeypatch, face, (), marks)
    got, _ = judge(monkeypatch, face, four(face), marks, official=official)
    for s in SIDES:
        hit, was = lines_on(got, s), lines_on(alone, s)
        assert hit and was, (name, s, [c["id"] for c in got])
        assert max(c["size_mm"] for c in hit) >= 0.4 * was[0]["size_mm"]
        assert all(c["class"] == "damage" or c.get("in_band_veil") for c in was + hit), (name, s)


@pytest.mark.parametrize("official", [True, False])
def test_whitening_at_the_cut_under_the_text_is_unchanged(monkeypatch, official):
    marks = [stroke("bottom", 20, 0.1, 24, 0.1, (0.92, 0.92, 0.90), 0.3)]
    was, a = judge(monkeypatch, "back", four("back"), marks, off=True)
    got, b = judge(monkeypatch, "back", four("back"), marks, official=official)
    edge = lambda cs: [c for c in cs if c["zone"] == "edge"]
    assert got == edge(was) and any(c["class"] == "damage" and c["kind"] == "whitening" for c in got)        # 字不見了，磨白一點都沒變
    assert b["zones"]["edges"] == a["zones"]["edges"] and a["zones"]["edges"]["bottom"]["whitened_mm"] > 1


def test_marks_on_a_card_without_text_do_not_change(monkeypatch):
    """沒有字的卡：和關掉這條規則時一模一樣。排成一行的五段短刮痕、一排灰塵也不是字。"""
    dashes = [stroke("left", 20 + 2 * i, 1.5, 21.2 + 2 * i, 1.5, INK["front"]) for i in range(5)]
    rng = np.random.default_rng(1)
    dust = [stroke("right", u, d, u + 0.02, d, INK["front"], 0.25) for u, d in zip(np.arange(20, 40, 0.8), rng.uniform(0.7, 2.4, 25))]
    marks = dashes + dust + [stroke("bottom", 30, 1.0, 33, 2.0, INK["front"]), stroke("top", 40, 1.2, 43, 1.2, (0.92, 0.92, 0.90))]
    was, _ = judge(monkeypatch, "front", (), marks, off=True)
    got, _ = judge(monkeypatch, "front", (), marks)
    assert got == was and all(any(c["where"] == s for c in got) for s in SIDES)


def test_a_line_the_official_picture_does_not_have_is_a_mark(monkeypatch):
    """官方圖最可信：官方圖的邊框是空的，那裡的東西就不是印刷，長得像字也一樣。"""
    got, _ = judge(monkeypatch, "front", (), [printed("left", INK["front"])], official=True)
    assert lines_on(got, "left")


def test_the_outline_of_the_official_picture_is_not_ink(monkeypatch):
    """官方圖的圓角外面是黑的：那一圈明暗不是墨，不能拿來蓋掉角上的白。"""
    tex, al, _ = texture("front", ())
    pic = cv2.resize(tex * al[..., None], reference._size(), interpolation=cv2.INTER_AREA).astype(np.float32)
    pts = np.random.default_rng(0).uniform(0, 60, (50, 2))
    al_ = {"to_target": reference._fit_poly(pts, pts, np.ones(50)), "local": None}
    monkeypatch.setattr(reference, "identify", lambda *a: {"face": "front"})
    monkeypatch.setattr(reference, "_aligned", lambda *a: (None, {"L": cv2.cvtColor(pic, cv2.COLOR_RGB2Lab)[..., 0]}, al_))
    ink = reference.print_ink(None, {"px_per_mm": 20.0}, 20.0, "front")
    ring = np.ones(ink.shape, bool)
    ring[50:-50, 50:-50] = False                                                        # 最外面 2.5 mm：印刷框（3 mm）外面
    assert np.abs(ink[ring]).max() < damage.INK_MIN_L
    assert reference.print_ink(None, {"px_per_mm": 20.0}, 20.0, "back") is None


def dot(side, along, deep, color, r):
    x, y = at(side, along, deep)
    return lambda tex: cv2.circle(tex, (int(x * T), int(y * T)), int(r * T), color, -1, cv2.LINE_AA)


GREY = (0.35, 0.35, 0.35)
PAPER, PALE = (0.92, 0.92, 0.90), (0.80, 0.80, 0.78)      # 紙白；和黃框差不多亮、只是沒有顏色的白


@pytest.mark.parametrize("official", [True, False])
@pytest.mark.parametrize("color, ppm", [(GREY, 24.0), (GREY, 37.0), (INK["front"], 37.0)])
def test_a_scratch_along_the_text_does_not_have_to_be_as_dark_as_the_letters(monkeypatch, official, color, ppm):
    """第 19 輪審查 R1：在 b678 的版權行上畫 2–8 mm 的刮痕全部不見，因為和附近最黑的字母比。現在看字和字中間是不是也是滿的。"""
    text, marks = [printed("bottom", INK["front"])], [stroke("bottom", 19, 1.45, 24, 1.55, color, 0.12)]
    got, _ = judge(monkeypatch, "front", text, marks, official=official, ppm=ppm)
    assert any(c["class"] == "damage" and c["size_mm"] >= 2 for c in lines_on(got, "bottom")), [c["id"] for c in got]
    clean, _ = judge(monkeypatch, "front", text, official=official, ppm=ppm)
    assert clean == []


@pytest.mark.parametrize("official", [True, False])
def test_a_slanted_scratch_through_the_text_keeps_its_length(monkeypatch, official):
    """斜 10 度穿過整行字的刮痕：只找水平的線會漏掉（有官方圖只剩 0.4 mm 的小點，沒有圖什麼都不剩）。"""
    text, marks = [printed("bottom", INK["front"])], [stroke("bottom", 20, 1.15, 24, 1.85, INK["front"], 0.15)]
    got, _ = judge(monkeypatch, "front", text, marks, official=official)
    assert any(c["class"] == "damage" and 3 <= c["size_mm"] <= 6 for c in lines_on(got, "bottom")), [c["id"] for c in got]


@pytest.mark.parametrize("face", ["front", "back"])
def test_a_row_of_solid_marks_is_not_text(monkeypatch, face):
    """R2、R3：一排圓點、一排短直線、粗虛線都是一樣高、排成一行，可是每一粒都是實心的，不是字。"""
    ink = INK[face]
    marks = [dot("left", 20 + i, 1.5, ink, 0.2) for i in range(12)] + [dot("top", 20 + 1.2 * i, 1.0, PAPER, 0.25) for i in range(12)]
    marks += [stroke("right", 20 + i, 1.2, 20.02 + i, 1.8, ink) for i in range(12)]
    marks += [stroke("bottom", 20 + i, 1.5, 20.6 + i, 1.5, ink, 0.35) for i in range(12)]
    was, _ = judge(monkeypatch, face, (), marks, off=True)
    got, _ = judge(monkeypatch, face, (), marks)
    assert got == was and all(sum(c["where"] == s for c in was) >= 12 for s in ("left", "top", "right"))
    assert any(c["where"] == "bottom" for c in was)


def hooks(n, pitch=1.0, jitter=0.0):
    """一排 n 個 0.6 mm 高的「c」（有凹，像字母）：(筆畫, 深度)，24 px/mm。"""
    im = np.zeros((int(3 * PPM), int((n + 1) * pitch * PPM)), np.uint8)
    for i in range(n):
        y = 1.5 + jitter * (-1) ** i
        cv2.ellipse(im, (int((i + 0.8) * pitch * PPM), int(y * PPM)), (6, 6), 0, 45, 315, 1, 2)
    return im > 0, im.astype(np.float32) * 40


@pytest.mark.parametrize("n, pitch, jitter, text", [(12, 1.0, 0.0, True), (8, 1.0, 0.0, False), (14, 2.6, 0.0, False), (14, 0.9, 0.35, False)])
def test_what_makes_a_row_of_letters(n, pitch, jitter, text):
    """十個以上、一個接一個、離切邊一樣遠，少一樣都不是字。"""
    assert damage._text_rows(*hooks(n, pitch, jitter), PPM).any() == text


@pytest.mark.parametrize("official", [True, False])
def test_a_white_chip_in_the_black_text_is_still_reported(monkeypatch, official):
    """明暗和字相反的不是墨：露出紙的白點，和邊框差不多亮、只是沒有顏色的也一樣。"""
    text = [printed("bottom", INK["front"])]
    for color in (PAPER, PALE):
        got, _ = judge(monkeypatch, "front", text, [dot("bottom", 25, 1.5, color, 0.25)], official=official)
        assert any(c["contrast"] > 0 and abs(c["x_mm"] - 25) < 0.5 for c in got), (color, [c["id"] for c in got])


def test_soft_text_is_not_a_pressure_mark(monkeypatch):
    """R4：字糊掉時細尺度抓不到，以前粗尺度把它當成壓痕或污漬。官方圖有墨的地方，粗尺度也不看。"""
    text = [printed("bottom", INK["front"])]
    was, _ = judge(monkeypatch, "front", text, official=True, off=True, ppm=18.0, blur=1.3)
    got, _ = judge(monkeypatch, "front", text, official=True, ppm=18.0, blur=1.3)
    assert any(c.get("scale") == "coarse" for c in was) and got == []


def test_a_picture_that_is_not_this_card_hides_nothing(monkeypatch):
    """R7：官方圖貼錯（照片上看不到它的字），那裡的東西照樣報。"""
    marks = [dot("left", 18 + 1.5 * i, 1.5, INK["front"], 0.2) for i in range(6)]
    got, _ = judge(monkeypatch, "front", (), marks, official=True, pic=[printed("left", INK["front"])])
    assert sum(c["where"] == "left" for c in got) == 6


def test_foil_and_full_art_borders_are_left_alone(monkeypatch):
    """閃膜邊框和滿版卡的「邊框」本來就不判：亮點湊成的「字」不找。"""
    calls, real = [], damage._border_ink
    monkeypatch.setattr(damage, "_border_ink", lambda *a: calls.append(a) or real(*a))
    judge(monkeypatch, "front", [printed("bottom", INK["front"])])
    p, band, *rest = calls[0]
    assert real(p, band, *rest).any()
    assert not real(dict(p, full_art=True), band, *rest).any()
    assert not real(dict(p, mask_parts={"foil": band}), band, *rest).any()


def test_a_stain_over_the_text_is_still_reported(monkeypatch):
    """比字高的一塊污漬壓在字上：露在字外面的那一段看得到，不能跟著字一起拿掉。"""
    text = [printed("bottom", INK["front"])]
    for r in (0.8, 1.0):
        got, _ = judge(monkeypatch, "front", text, [dot("bottom", 22, 1.5, INK["front"], r)], official=True)
        assert any(abs(c["x_mm"] - 22) <= c["w_mm"] / 2 + 0.5 for c in got), r
