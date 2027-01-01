"""第 20 輪 Q-044：一排點、一條虛線不是印刷框。全部用畫的卡。執行：python -m pytest -q tests/test_r20_frame.py"""
import cv2
import numpy as np
import pytest

import synth
from test_r14_measure import PPM, SCENE, TEX, art, frame, front, moved, picture, shoot
from test_r15 import fake_moves
from tcg_grader import card, centering, frameless, grade, quality

INK = (0.15, 0.12, 0.10)


def strip(at=(1.7, 4.4), pitch=2.65, dot=0.17, ink=INK):
    """左邊的邊框裡一條點狀的碼：細點鋪滿，兩側每 pitch mm 一個大一點的點；圖的左邊不是直的（版型照公開的 e-Card：點狀條離切邊 1.6–2.0 mm、寬 2.7 mm，
    圖從 6 mm 左右開始）。上下是 2.2、2.4 mm 的框，右邊 2.3。"""
    tex, h = frame(art(), (5.8, 2.3, 2.2, 2.4)), int(0.05 * TEX)
    H = tex.shape[0]
    for y in range(int(2.2 * TEX), H - int(2.4 * TEX)):                      # 圖的左邊彎進彎出
        tex[y, :int((7.0 + 1.2 * np.sin(y / TEX / 4)) * TEX)] = tex[0, 0]
    x0, x1 = (int(v * TEX) for v in at)
    on = np.random.default_rng(3).random((H // h + 1, (x1 - x0) // h + 1)) < 0.5
    on = np.kron(on, np.ones((h, h), bool))[:H, :x1 - x0]
    on[:int(4 * TEX)] = on[int(84 * TEX):] = False
    tex[:, x0:x1][on] = tex[:, x0:x1][on] * 0.7
    for y in np.arange(4, 84, pitch):
        for x in (x0 + int(0.1 * TEX), x1 - int(0.1 * TEX)):
            cv2.circle(tex, (x, int(y * TEX)), int(dot * TEX), ink, -1)
    return tex


def bars(pitch, on, widths=(6.0, 2.6, 2.5, 2.5)):
    """單色的邊框上、離切邊 2.5 mm 一排橫條：每 pitch mm 一條，條的高度佔 on。"""
    tex = frame(art(), widths)
    a, b = int(2.5 * TEX), int(4.5 * TEX)
    tex[:, a:b] = np.where(((np.arange(len(tex)) / TEX) % pitch < pitch * on)[:, None, None], INK, tex[:, a:b])
    return tex


def whole(img, loc):
    """前提：找線的停在那一排點上，四條線看起來像整圈框，左＋右也沒有超過 7 mm：以前就這樣算進分數。"""
    m = centering.measure(img, loc)
    return frameless._whole_frame(m) and m["lr_sum_mm"] < frameless.UNEVEN_MM


def test_a_dotted_strip_is_shown_but_not_counted():
    img, loc = shoot(strip())
    assert whole(img, loc)
    c = front(img, loc)
    lr, tb = c["axes"]["lr"], c["axes"]["tb"]
    assert grade.cap_axes(c) == [] and not c["ok"], c["axes"]
    assert (lr["use"], lr["why"], lr["check"]) == ("show", "dotted", False) and lr["pct"] and "一點一點" in lr["text"] and "不會改變分數" in lr["text"]
    assert (tb["use"], tb["why"]) == ("show", "unchecked")                   # 左邊不是框，就不是整圈框：沒有官方圖核對的另一個方向也不算
    assert "一點一點" in grade.unsettled_text("front", c)


@pytest.mark.parametrize("pitch,on", [(0.8, 0.5), (1.2, 0.5), (2.0, 0.5), (2.0, 0.7), (3.0, 0.7), (5.0, 0.7)])
def test_a_dashed_line_is_not_a_frame(pitch, on):
    img, loc = shoot(bars(pitch, on))
    assert whole(img, loc)
    c = front(img, loc)
    assert grade.cap_axes(c) == [] and c["axes"]["lr"]["why"] == "dotted", c["axes"]["lr"]


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_every_side_is_looked_at(side):
    """四邊的任何一邊是虛線：那個方向不算，另一個方向也不再是整圈框。"""
    if side in ("left", "right"):
        tex = bars(3.0, 0.7)
    else:                                                                    # 上邊：圖從 6 mm 開始，2.5 mm 一排直條
        tex, a, b = frame(art(), (2.5, 2.5, 6.0, 2.6)), int(2.5 * TEX), int(4.5 * TEX)
        tex[a:b] = np.where(((np.arange(tex.shape[1]) / TEX) % 3.0 < 2.1)[None, :, None], INK, tex[a:b])
    img, loc = shoot({"right": tex[:, ::-1], "bottom": tex[::-1]}.get(side, tex).copy())
    c, ax = front(img, loc), "lr" if side in ("left", "right") else "tb"
    assert frameless._whole_frame(centering.measure(img, loc))
    assert {k: r["why"] for k, r in c["axes"].items()} == {"lr": "unchecked", "tb": "unchecked", ax: "dotted"} and grade.cap_axes(c) == []


def test_a_far_off_dotted_reading_is_not_a_warning():
    far = lambda why: frameless.record("lr", 1.5, 0.05, 2.5, "frame", "show", why)["check"]
    assert far("dotted") is False and far("scale") is True                   # 可能根本不是框：不拿它叫人當成有風險


def test_a_reading_taken_from_the_picture_does_not_ask_the_line(tmp_path, monkeypatch):
    """照片裡沒有框、官方圖左右有框：算進分數的是官方圖的框，照片裡那條線本來就沒有用到，是不是一排點不相干。"""
    img, loc = shoot(moved(art(), 0.25, 0.0))
    pics = [picture(tmp_path / "p.png", frame(art(), (2.5,) * 4, {"top": (0, 0), "bottom": (0, 0)}))]
    before = front(img, loc, pics)
    monkeypatch.setattr(frameless, "_dotted", lambda *a: True)
    assert (before["axes"]["lr"]["source"], before["axes"]["lr"]["use"]) == ("picture_frame", "cap") and front(img, loc, pics) == before


def test_the_same_bar_without_gaps_counts():
    """對照：同一條、中間不斷：是連續的線，照算。"""
    c = front(*shoot(bars(5.0, 1.0)))
    assert grade.cap_axes(c) == ["lr", "tb"]


@pytest.mark.parametrize("seed", range(6))
def test_a_real_frame_still_counts_whatever_is_inside(seed):
    c = front(*shoot(frame(art(seed), (2.9, 2.2, 2.4, 2.6)), seed=seed))
    assert c["ok"] and grade.cap_axes(c) == ["lr", "tb"], c["axes"]


def test_a_dotted_side_does_not_count_even_when_the_picture_is_close(tmp_path):
    """官方圖說左右剛好差不多：點狀條離切邊多遠不是邊框多寬，還是不算。上下是真的框，官方圖對得上：照算。"""
    tex = strip()
    img, loc = shoot(tex)
    assert whole(img, loc)
    c = front(img, loc, [picture(tmp_path / "p.png", tex)])
    assert "other" in c["axes"]["lr"] and c["axes"]["lr"]["use"] == "show"
    assert grade.cap_axes(c) == ["tb"]


def pale_frame():
    """淡的框：邊框和裡面差約 8 ΔE。"""
    tex, a = np.full_like(art(), (0.80, 0.76, 0.70)), int(2.5 * TEX)
    tex[:a] = tex[-a:] = tex[:, :a] = tex[:, -a:] = (0.86, 0.80, 0.68)
    return tex


def softly(tex, blur):
    """和 shoot 一樣，可以再糊一點。"""
    _, alpha, _ = synth.make_texture([0, 0, 0, 0], synth.FRONT, np.random.default_rng(0))
    img = synth.render(tex, alpha, np.random.default_rng(1), scene=SCENE, ppm=PPM, corners=synth.tilted_corners(SCENE, PPM, 4.0, 30.0, 2.0), blur=blur, noise=0.004, jpeg=95)
    return img, card.locate(img)


def blur_mm(loc):
    return float(np.median([e["edge_width_px"] for e in loc["edges"].values()])) / loc["px_per_mm"]


@pytest.mark.parametrize("blur", [1.2, 0.08 * PPM, 0.1 * PPM, 0.11 * PPM])
def test_a_true_pale_frame_counts_in_a_blurry_photo(blur):
    """淡的框、糊的照片（外緣 0.20–0.30 mm）：線還是連續的，照算，數字和清楚的那張一樣（AD-1：以前只因為又淡又糊就不算）。"""
    img, loc = softly(pale_frame(), blur)
    assert blur < 2 or quality.LOW_EDGE_WIDTH_MM < blur_mm(loc) < quality.MAX_EDGE_WIDTH_MM
    c = front(img, loc)
    assert grade.cap_axes(c) == ["lr", "tb"] and all(abs(r["pct"] - 50) < 1 for r in c["axes"].values()), c["axes"]


def test_a_blurry_photo_of_a_pale_strip_is_still_seen_as_dots():
    """點糊掉以後忽強忽弱變小，清楚照片的界抓不到：糊的照片裡淡的線用低的界。"""
    weak = strip(dot=0.11, ink=tuple(float(v) * 0.35 for v in strip()[0, 0]))
    img, loc = softly(weak, 0.1 * PPM)
    q = centering.measure(img, loc)["sides"]["left"]
    v = frameless._dots(img, loc, "left", q)
    assert whole(img, loc) and blur_mm(loc) > quality.LOW_EDGE_WIDTH_MM and q["step_de"] < frameless.PALE_DE
    assert all(x < lim for x, (_, lim, _) in zip(v, frameless.DOTS))         # 前提：清楚照片的界漏掉它
    c = front(img, loc)
    assert grade.cap_axes(c) == [] and c["axes"]["lr"]["why"] == "dotted" and "太糊" in c["axes"]["lr"]["text"]


def test_the_reason_stays_when_an_outline_side_is_not_reliable(monkeypatch):
    img, loc = shoot(strip())
    fake_moves(monkeypatch, lr={"left": 0.3})
    r = front(img, loc)["axes"]["lr"]
    assert (r["use"], r["why"]) == ("show", "dotted") and "一點一點" in r["text"]
