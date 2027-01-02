"""第 14 輪：沒有（完整）印刷框的卡怎麼量置中。每個方向自己的記錄、外緣檢查、一段印刷框、漸層背面、和官方圖比、幾次掃描合起來。
全部用合成的圖（真照片的驗收在本機腳本）；官方圖的下載用假的抓取。執行：python -m pytest -q tests/test_r14_measure.py"""
import copy
import functools
import io
import json
import urllib.error

import cv2
import numpy as np
import pytest

import synth
from tcg_grader import blacklabel, card, centering, frameless, grade, reference, scan
from test_cards import T, cards, rc, real, root  # noqa: F401  （root 是 fixture）
from test_qa_verdict import cen, face, result

SCENE, PPM, TEX = (2700, 2100), 25.0, synth.TEX_PPM
W, H = int(synth.W_MM * TEX), int(synth.H_MM * TEX)


# ---------------------------------------------------------------- 合成卡

def art(seed=7):
    """整張都是圖的印刷（63 × 88 mm）：平滑的底色 + 各種大小的色塊、短線。"""
    rng = np.random.default_rng(seed)
    tex = cv2.resize(rng.random((H // 200 + 2, W // 200 + 2, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    for _ in range(900):
        c = tuple(float(v) for v in rng.random(3))
        x, y = int(rng.uniform(0, W)), int(rng.uniform(0, H))
        k = rng.integers(3)
        if k == 0:
            cv2.circle(tex, (x, y), int(rng.uniform(4, 120)), c, -1)
        elif k == 1:
            cv2.rectangle(tex, (x, y), (x + int(rng.uniform(4, 200)), y + int(rng.uniform(4, 60))), c, -1)
        else:
            cv2.line(tex, (x, y), (x + int(rng.uniform(-300, 300)), y + int(rng.uniform(-300, 300))), c, int(rng.uniform(2, 8)))
    return np.clip(tex, 0, 1)


def moved(tex, dx, dy, sx=1.0):
    """印刷往右 dx、往下 dy mm，左右放大 sx 倍（以中心）。"""
    A = np.array([[sx, 0, dx * TEX + (1 - sx) * W / 2], [0, 1, dy * TEX]], np.float64)
    return cv2.warpAffine(tex, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def frame(tex, widths, gap=()):
    """畫上單色邊框（左、右、上、下 mm）。gap = 哪幾邊的框只露出一段：{邊: (起, 迄) mm}，其他地方還是圖。"""
    out, (l, r, t, b) = tex.copy(), [int(round(v * TEX)) for v in widths]
    spans = {s: (0, 88) for s in card.SIDES}
    spans.update(gap)
    for s, (a, z) in spans.items():
        a, z = int(a * TEX), int(z * TEX)
        k = {"left": np.s_[a:z, :l], "right": np.s_[a:z, W - r:], "top": np.s_[:t, a:z], "bottom": np.s_[H - b:, a:z]}[s]
        out[k] = (0.93, 0.80, 0.20)
    return out


def shoot(tex, seed=1, bg=None, corners=None):
    _, alpha, _ = synth.make_texture([0, 0, 0, 0], synth.FRONT, np.random.default_rng(0))
    corners = synth.tilted_corners(SCENE, PPM, 4.0, 30.0, 2.0) if corners is None else corners
    img = synth.render(tex, alpha, np.random.default_rng(seed), scene=SCENE, ppm=PPM, corners=corners, blur=1.2, noise=0.01, jpeg=90, bg=bg)
    return img, card.locate(img)


@functools.lru_cache(maxsize=None)
def bare(dx=0.3, dy=-0.2):
    return shoot(moved(art(), dx, dy))


def picture(path, tex, crop=0.0, rgba=True):
    """官方圖檔：734 × 1024 px，圓角外面透明（rgba）或白色。crop = 四邊各裁掉幾 mm（圓角外面就沒有了）。"""
    if crop:
        c = int(crop * TEX)
        im = cv2.resize(tex[c:H - c, c:W - c], (734, 1024), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(path), (im[..., ::-1] * 255).astype(np.uint8))
        return {"id": path.stem, "path": path, "sample": False}
    _, alpha, _ = synth.make_texture([0, 0, 0, 0], synth.FRONT, np.random.default_rng(0))
    im, a = (cv2.resize(v, (734, 1024), interpolation=cv2.INTER_AREA) for v in (tex, alpha))
    bgr = (np.clip(im[..., ::-1], 0, 1) * 255).astype(np.uint8)
    out = np.dstack([bgr, (a * 255).astype(np.uint8)]) if rgba else (bgr * a[..., None] + 255 * (1 - a[..., None])).astype(np.uint8)
    cv2.imwrite(str(path), out)
    return {"id": path.stem, "path": path, "sample": False}


def front(img, loc, entries=(), game="pokemon-en", lookup=None):
    return frameless.front(img, loc, None, game, entries, lookup)


# ---------------------------------------------------------------- L-5

@pytest.mark.parametrize("h,seed", [(200, 0), (220, 2), (230, 2), (250, 0), (260, 1), (310, 1)])
def test_l5_a_very_small_photo_is_card_not_found_like_any_other(h, seed):
    """卡片只有 1.8–2.8 px/mm 的小照片：以前有些會死在 numpy 的 "argmax of an empty sequence"（_step_edge、_shadow_band）。"""
    tex, alpha, _ = synth.make_texture((2.5, 2.5, 2.5, 2.5), synth.FRONT, np.random.default_rng(seed))
    scene = (h, int(h * 0.75))
    img = synth.render(tex, alpha, np.random.default_rng(seed), scene=scene, ppm=1, blur=0.5, corners=synth.tilted_corners(scene, h / 88 * 0.8, 3, 30, 2))
    with pytest.raises(ValueError) as e:
        card.locate(img)
    assert str(e.value) == card.NOT_FOUND_TEXT


# ---------------------------------------------------------------- 每個方向的記錄

def test_a_framed_card_reads_exactly_what_measure_reads_and_both_axes_count():
    img, loc = shoot(frame(art(), (2.9, 2.3, 2.5, 2.8)))
    c, m = front(img, loc), centering.measure(img, loc)
    for k in ("lr", "tb", "left_pct", "top_pct", "lr_sigma", "tb_sigma", "worst", "best", "worst_sigma", "best_sigma", "confidence"):
        assert c[k] == m[k], k
    assert c["ok"] and [c["axes"][a]["use"] for a in ("lr", "tb")] == ["cap", "cap"] and c["flip"]["ok"] and c["flip"]["failed"] == []
    assert c["axes"]["lr"]["source"] == "frame" and c["axes"]["lr"]["pct"] == m["left_pct"] and c["axes"]["lr"]["mm"] == pytest.approx(0.3, abs=0.03)


def test_no_frame_and_no_picture_gives_no_reading_with_the_reason():
    img, loc = bare()
    for why in ("no_picture", "lookup_failed"):
        c = front(img, loc, lookup=why)
        assert not c["ok"] and not grade.measured(c) and "worst" not in c
        for ax in ("lr", "tb"):
            assert c["axes"][ax]["use"] == "none" and c["axes"][ax]["why"] == why and frameless.NO_WHY[why] in c["reason"]


# ---------------------------------------------------------------- 一段印刷框

@pytest.mark.parametrize("length,found", [(5.5, False), (10.0, True), (24.0, True)])
def test_a_piece_of_frame_on_both_sides_is_read_when_it_is_long_enough(length, found):
    """8 mm 是門檻：5.5 mm 的一段不算，10 mm、20 mm 的算，讀數和真的差不到 1.6 個百分點。"""
    gap = {"left": (30, 30 + length), "right": (45, 45 + length), "top": (0, 0), "bottom": (0, 0)}
    img, loc = shoot(frame(art(), (2.2, 2.8, 2.5, 2.5), gap))
    c = front(img, loc)
    r = c["axes"]["lr"]
    if not found:
        assert r["use"] == "none"
        return
    assert (r["source"], r["use"], r["why"]) == ("partial", "show", "unchecked") and abs(r["pct"] - 44.0) < 1.6       # 第 14b 輪 G-1：沒有官方圖核對，只給人看
    assert r["sigma"] == pytest.approx(0.8 if length > 20 else 1.2)
    assert c["axes"]["tb"]["use"] == "none" and not c["ok"]                       # 上下沒有框：這一面還沒有量完


def test_a_piece_on_one_side_only_is_not_a_reading():
    img, loc = shoot(frame(art(), (2.2, 2.8, 2.5, 2.5), {"left": (30, 55), "right": (0, 0), "top": (0, 0), "bottom": (0, 0)}))
    assert centering.partial_axis(img, loc, "lr") is None


# ---------------------------------------------------------------- 和官方圖比

@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (0.3, -0.2), (-1.0, 0.6)])
def test_a_matching_picture_gives_the_print_shift_and_is_only_shown(tmp_path, dx, dy):
    img, loc = bare(dx, dy)
    c = front(img, loc, [picture(tmp_path / "right.png", art())])
    lr, tb = c["axes"]["lr"], c["axes"]["tb"]
    assert abs(lr["mm"] - dx) < 0.05 and abs(tb["mm"] - dy) < 0.05
    assert {lr["use"], tb["use"]} == {"show"} and lr["source"] == "picture" and not grade.measured(c)
    assert (lr["sigma_mm"], tb["sigma_mm"]) == (0.16, 0.19) and lr["pct"] == pytest.approx(50 + 50 * lr["mm"] / 2.5)
    assert "本程式的估計，不是 PSA 的量法，不會改變分數" in lr["text"]
    assert lr["check"] is (dx == -1.0)                                           # 30/70：超過 60/40 兩個標準差，只加一句


def test_a_picture_with_its_own_frame_counts(tmp_path):
    """照片裡沒有框、官方圖左右有框：量得到，算進上限（上下照樣只給人看）。"""
    tex = frame(art(), (2.5, 2.5, 2.5, 2.5), {"top": (0, 0), "bottom": (0, 0)})
    img, loc = shoot(moved(art(), 0.25, 0.0))
    c = front(img, loc, [picture(tmp_path / "framed.png", tex)])
    r = c["axes"]["lr"]
    assert (r["source"], r["use"]) == ("picture_frame", "cap") and abs(r["mm"] - 0.25) < 0.08 and r["sigma_mm"] == 0.04
    assert c["axes"]["tb"]["source"] == "picture" and c["axes"]["tb"]["use"] == "show"


def test_another_printing_a_cropped_and_a_mirrored_picture_are_refused(tmp_path):
    img, loc = bare()
    other = art(8)
    other[: H // 10] = art()[: H // 10]                                          # 另一個版本：只有一小條一樣
    for name, e, why in (("other", picture(tmp_path / "other.png", other), "no_match"),
                         ("cropped", picture(tmp_path / "cropped.png", frame(art(), (4, 4, 4, 4)), crop=2.0), "cropped"),
                         ("mirrored", picture(tmp_path / "mirrored.png", art()[:, ::-1]), "no_match")):
        c = front(img, loc, [e])
        assert c["picture"]["why"] == why, name
        assert {r["use"] for r in c["axes"].values()} == {"none"} and frameless.NO_WHY[why] in c["reason"]


def test_a_cropped_picture_whose_corners_look_uncropped_still_gives_no_reading(tmp_path):
    """圖裁掉 2 mm、角落看不出來：印刷的比例對不上，一樣不給讀數。"""
    img, loc = bare()
    assert {r["use"] for r in front(img, loc, [picture(tmp_path / "c.png", art(), crop=2.0)])["axes"].values()} == {"none"}


def test_two_printings_that_both_fit_are_refused(tmp_path):
    img, loc = bare()
    a, b = picture(tmp_path / "a.png", art()), picture(tmp_path / "b.png", np.clip(art() * 0.97, 0, 1))
    assert front(img, loc, [a, b])["picture"]["why"] == "several"                # 沒有一張是第二名的兩倍：講明是分不出版本，不是對不上
    wrong = picture(tmp_path / "c.png", art(8))
    assert front(img, loc, [wrong, a])["picture"]["id"] == "a"


def test_a_picture_stretched_against_the_card_withholds_the_front(tmp_path):
    """印刷比例和官方圖差 4%：外緣（或圖）不對，不給讀數。外緣鏡射以後沒有動，不說成外緣不可靠。"""
    img, loc = bare()
    c = front(img, loc, [picture(tmp_path / "wide.png", moved(art(), 0, 0, 0.96))])
    assert c["flip"]["ok"] and {r["why"] for r in c["axes"].values()} == {"scale"} and {r["use"] for r in c["axes"].values()} == {"none"}
    assert "對不上" in c["reason"] and "外緣不可靠" not in c["reason"]


def test_a_mirrored_copy_reads_the_mirrored_shift(tmp_path):
    img, loc = bare()
    tex = moved(art(), 0.3, -0.2)[:, ::-1]
    m, mloc = shoot(tex)
    a = front(img, loc, [picture(tmp_path / "n.png", art())])["axes"]
    b = front(m, mloc, [picture(tmp_path / "f.png", art()[:, ::-1])])["axes"]
    assert abs(a["lr"]["mm"] + b["lr"]["mm"]) < 0.05 and abs(a["tb"]["mm"] - b["tb"]["mm"]) < 0.05


def test_soft_transparent_rim_is_not_read_as_the_card_edge(tmp_path):
    """圖檔左邊有一欄全空、右邊有一欄半透明：卡片是不透明的那一塊。"""
    e = picture(tmp_path / "rim.png", art())
    im = cv2.imread(str(e["path"]), cv2.IMREAD_UNCHANGED)
    im = cv2.copyMakeBorder(im, 0, 0, 3, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    cv2.imwrite(str(e["path"]), im)
    x0, _, x1, _ = frameless._bounds(im)
    assert abs(x0 - 3) < 0.2 and abs(x1 - 737) < 0.2
    img, loc = bare()
    assert abs(front(img, loc, [e])["axes"]["lr"]["mm"] - 0.3) < 0.05


# ---------------------------------------------------------------- 外緣檢查

def fake_moves(monkeypatch, lr=None, tb=None):
    zero = dict.fromkeys(card.SIDES, 0.0)
    monkeypatch.setattr(card, "flip_moves", lambda *a: [dict(zero, **(lr or {})), dict(zero, **(tb or {}))])


def test_the_outline_of_a_clean_photo_does_not_move_when_mirrored():
    img, loc = bare()
    for m in card.flip_moves(img, None, loc):
        assert m is not None and max(abs(v) for v in m.values()) <= card.FLIP_MM, m


def test_one_side_that_moves_makes_that_axis_shown_only(monkeypatch):
    img, loc = shoot(frame(art(), (2.9, 2.3, 2.5, 2.8)))
    clean = front(img, loc)
    fake_moves(monkeypatch, tb={"bottom": 0.4})                                  # 一邊差 0.4 mm
    c = front(img, loc)
    assert c["flip"]["failed"] == ["bottom"] and not c["ok"] and grade.cap_axes(c) == ["lr"]
    assert c["axes"]["lr"]["pct"] == clean["left_pct"] and c["axes"]["tb"]["use"] == "show" and c["axes"]["tb"]["why"] == "outline_side"
    assert c["axes"]["tb"]["sigma_mm"] >= frameless.SIDE_FAIL_MM and c["axes"]["tb"]["pct"] == pytest.approx(clean["top_pct"])
    fake_moves(monkeypatch, tb={"bottom": 0.04})                                 # 0.05 mm 以內不算
    assert front(img, loc)["ok"]


def test_two_sides_that_move_withhold_the_front_and_do_not_call_it_frameless(monkeypatch):
    img, loc = shoot(frame(art(), (2.9, 2.3, 2.5, 2.8)))
    fake_moves(monkeypatch, tb={"bottom": 0.4, "left": -0.2})
    c = front(img, loc)
    assert not c["ok"] and {r["use"] for r in c["axes"].values()} == {"none"} and "外緣不可靠" in c["reason"] and "找不到印刷框" not in c["reason"]
    monkeypatch.setattr(card, "flip_moves", lambda *a: [None, None])             # 鏡射以後根本找不到卡片
    assert {r["why"] for r in front(img, loc)["axes"].values()} == {"outline"}


def test_the_picture_scale_picks_between_two_outlines(tmp_path, monkeypatch):
    """下邊抓得太裡面 1.1 mm：官方圖的比例對不上這個外緣，對得上鏡射那個，讀數跟著移過去。"""
    img, loc = bare(0.0, 0.0)
    short = dict(loc)                                                             # 假裝下邊的切邊在 1.1 mm 裡面：整張卡重新對到 63 × 88
    q = np.array([[0, 0], [63, 0], [63, 86.9], [0, 86.9]], np.float32)
    A = cv2.getPerspectiveTransform(q, np.array([[0, 0], [63, 0], [63, 88], [0, 88]], np.float32)).astype(np.float64)
    short["H"] = A @ loc["H"]
    short["Hinv"] = np.linalg.inv(short["H"])
    e = [picture(tmp_path / "p.png", art())]
    fake_moves(monkeypatch, tb={"bottom": 1.1 * 88 / 86.9})
    c = front(img, short, e)
    assert c["flip"]["failed"] == ["bottom"]
    r = c["axes"]["tb"]
    assert (r["use"], r["why"]) == ("show", "outline_side") and abs(r["mm"]) < 0.1, r


# ---------------------------------------------------------------- 漸層的背面

def gradient(widths, soft=0.5):
    """金色慢慢變成藍色的背面，中間（一半的地方）離切邊 widths mm。"""
    y, x = np.mgrid[:H, :W].astype(np.float32) / TEX
    l, r, t, b = widths
    d = np.minimum.reduce([x - l, 63 - x - r, y - t, 88 - y - b])
    k = (1 / (1 + np.exp(-d / soft)))[..., None]
    return (np.array([0.80, 0.68, 0.25]) * (1 - k) + np.array([0.12, 0.2, 0.5]) * k).astype(np.float32)


def test_a_back_whose_border_fades_reads_the_middle_of_the_change():
    img, loc = shoot(gradient((3.6, 3.0, 3.5, 3.4)))
    c = frameless.back(img, loc, "pokemon-ja")
    assert c["ok"] and c["soft"] and {r["source"] for r in c["axes"].values()} == {"soft"} and {r["use"] for r in c["axes"].values()} == {"cap"}
    assert abs(c["left_pct"] - 54.5) < 1.0 and abs(c["top_pct"] - 50.7) < 1.5
    assert c["lr_sigma"] == pytest.approx(0.9) and c["tb_sigma"] == pytest.approx(1.5)


def test_a_back_with_clear_lines_and_a_recognised_english_back_never_use_the_soft_reader(monkeypatch):
    monkeypatch.setattr(centering, "soft_back", lambda *a: pytest.fail("soft reader used"))
    tex, _, _ = synth.make_texture((2.8, 3.4, 3.4, 3.8), synth.BACK, np.random.default_rng(3))
    img, loc = shoot(tex)
    assert frameless.back(img, loc, None)["left_pct"] == centering.measure(img, loc)["left_pct"]
    img, loc = shoot(gradient((3.6, 3.0, 3.5, 3.4), 0.9))
    monkeypatch.setattr(centering, "measure", lambda *a, **k: {"ok": False, "reason": "x", "sides": {s: {"ok": False, "candidates": []} for s in card.SIDES}})
    assert not frameless.back(img, loc, "pokemon-en")["ok"]


def test_an_overexposed_fading_border_is_refused():
    img, loc = shoot(np.clip(synth.add_band(gradient((3.6, 3.0, 3.5, 3.4)), 0, 0, 63, 8, gain=2.6), 0, 1))
    c = frameless.back(img, loc, "pokemon-ja")
    assert not c["ok"] and c["axes"]["tb"]["use"] == "none"


# ---------------------------------------------------------------- 兩條線、誤差

def test_the_two_lines_say_inside_outside_or_cannot_tell():
    lim = lambda mm, s, use="cap": frameless.record("lr", mm, s, 2.5, "picture", use)
    assert lim(0.0, 0.05)["limits"] == {"55": "inside", "60": "inside"}
    assert lim(0.24, 0.05)["limits"] == {"55": "unknown", "60": "inside"}
    assert lim(0.42, 0.05)["limits"] == {"55": "outside", "60": "unknown"}
    assert lim(0.70, 0.05)["limits"]["60"] == "outside" and not lim(0.70, 0.05)["check"] and lim(0.70, 0.05, "show")["check"]
    r = frameless.record("lr", 0.4, 0.16, None, "picture", "show")               # 不知道邊框多寬的卡：只給 mm
    assert r["pct"] is None and r["limits"] is None and "0.40 mm" in r["text"] and "%" not in r["text"]


# ---------------------------------------------------------------- 上限和章

def axes_cen(lr, tb):
    """手做的 centering：lr、tb 各是 (佔比, 用途, 來源)。"""
    border, out = 2.5, {}
    for ax, (pct, use, source) in (("lr", lr), ("tb", tb)):
        out[ax] = frameless.none(ax, "no_picture") if use == "none" else frameless.record(ax, (pct - 50) * border / 50, 0.03, border, source, use)
    return frameless.settle({"sides": {s: {"ok": False, "candidates": []} for s in card.SIDES}}, out)


def test_a_shown_reading_never_reaches_the_cap_and_one_counted_axis_does():
    ok = face(centering=cen())
    base = grade.caps({"front": face(centering=axes_cen((0, "none", None), (0, "none", None))), "back": ok})
    far = grade.caps({"front": face(centering=axes_cen((80, "show", "picture"), (80, "show", "picture"))), "back": ok})
    assert far == base and far["measured"] == ["back"] and far["assumed"] == ["front"]
    one = grade.caps({"front": face(centering=axes_cen((63, "cap", "partial"), (80, "show", "picture"))), "back": ok})
    full = grade.caps({"front": face(centering=cen(left=63.0, sigma=0.6)), "back": ok})
    assert one["companies"]["PSA"]["grade"] == full["companies"]["PSA"]["grade"] == "8"
    assert one["measured"] == ["back", "front"] and one["assumed"] == ["front"]


@pytest.mark.parametrize("lr", [(50.5, "show", "picture"), (80, "show", "picture"), (50.5, "cap", "partial"), (0, "none", None)])
def test_a_card_whose_centring_is_not_settled_is_never_clear(lr):
    v = result("s01", {"front": face(centering=axes_cen(lr, (51, "show", "picture"))), "back": face()})["verdict"]
    assert (v["state"], v["code"]) == ("check", "insufficient") and "正面的置中還沒有確定" in v["headline"] + v["reason"]
    e = v["estimate"]                                                                                   # 第 23 輪：照樣給分數，但信心低、說出沒量到，不會是單獨的 10
    assert e["confidence"] == "低" and e["low"] < 10 and any("正面的置中沒有量到" in t for t in e["unchecked"])
    fa = dict(face(centering=axes_cen(lr, (51, "show", "picture"))), full_art=True)
    v = result("s02", {"front": fa, "back": face()})["verdict"]
    assert v["state"] == "check" and v["predicted"]["low"] != 10


def test_the_shown_reading_does_not_change_the_grade_range():
    out = []
    for lr in ((50.5, "show", "picture"), (80, "show", "picture"), (0, "none", None)):
        p = result("s01", {"front": face(centering=axes_cen(lr, (51, "show", "picture"))), "back": face()})["verdict"]["predicted"]
        out.append((p["text"], p["low"], p["high"]))
    assert len(set(out)) == 1, out


@pytest.mark.parametrize("c", [cen(), axes_cen((46, "cap", "partial"), (50, "show", "picture")), axes_cen((46, "cap", "partial"), (50, "cap", "picture_frame"))])
def test_a_full_art_face_never_counts_its_corners_and_edges_as_checked(c):
    """第 0 節：邊和角沒有判的理由只看 full_art，置中量到了也一樣。"""
    u = grade.unchecked(dict(face(centering=c), full_art=True))
    assert {x["why"] for x in u} == {"foil"} and len(u) == 8
    assert not [x for x in grade.unchecked(face(centering=c)) if x["why"] == "foil"]


def test_results_made_before_this_round_read_the_same():
    old = {"ok": False, "reason": "找不到印刷框", "sides": {}}
    assert grade.cap_axes(old) == [] and grade.cap_reading(old) is None and grade.unsettled_text("front", old) is None
    assert grade.cap_axes(cen()) == ["lr", "tb"] and grade.cap_reading(cen())["worst"] == 50.0
    v = result("s01", {"front": dict(face(centering=old), full_art=True), "back": face()})["verdict"]
    assert "還不會量" in v["notes"][0]


def test_a_slab_widens_both_kinds_of_reading_and_keeps_the_numbers():
    c = axes_cen((46, "cap", "partial"), (52, "show", "picture"))
    w = scan._widen(copy.deepcopy(c))
    for ax in ("lr", "tb"):
        assert w["axes"][ax]["pct"] == c["axes"][ax]["pct"] and w["axes"][ax]["sigma"] > c["axes"][ax]["sigma"]
        assert w["axes"][ax]["sigma"] == pytest.approx(50 * w["axes"][ax]["sigma_mm"] / 2.5)
    both = axes_cen((46, "cap", "partial"), (52, "cap", "picture_frame"))
    w = scan._widen(copy.deepcopy(both))
    assert both["sides"]["left"]["width_mm"] == pytest.approx(2.3) and w["lr"] == both["lr"] and w["axes"]["lr"]["sigma"] == w["lr_sigma"] > both["lr_sigma"]


# ---------------------------------------------------------------- 幾次掃描合起來

def test_scans_merge_per_axis_on_the_best_rung_and_never_mix_rungs():
    a = axes_cen((46, "cap", "partial"), (52, "show", "picture"))["axes"]
    b = axes_cen((47, "cap", "partial"), (54, "cap", "picture_frame"))["axes"]
    c = axes_cen((60, "show", "picture"), (0, "none", None))["axes"]
    m = frameless.merge([a, b, c])
    assert m["lr"]["pct"] == pytest.approx(46.5) and m["lr"]["n"] == 2 and m["lr"]["source"] == "partial"
    assert m["tb"]["pct"] == 54 and m["tb"]["source"] == "picture_frame" and m["tb"]["n"] == 1


def test_more_scans_never_shrink_the_picture_error_below_its_own_crop():
    one = {ax: frameless.record(ax, 0.2, frameless.SIGMA_MM["picture"][ax], 2.5, "picture", "show") for ax in ("lr", "tb")}
    m = frameless.merge([one] * 50)
    assert m["lr"]["sigma_mm"] >= 0.14 and m["tb"]["sigma_mm"] >= 0.14 and m["tb"]["sigma_mm"] < 0.19
    assert m["lr"]["sigma"] == pytest.approx(50 * m["lr"]["sigma_mm"] / 2.5)


def test_a_card_takes_the_axis_one_scan_lost_from_another_scan(root):
    a, b = real(root, T["a"], name="Umbreonex", full_art=("front",)), real(root, T["b"], name="Umbreonex", full_art=("front",))
    for sid, c in ((a, axes_cen((46, "cap", "partial"), (52, "show", "picture"))), (b, axes_cen((0, "none", None), (54, "cap", "picture_frame")))):
        p = root / sid / "result.json"
        r = json.loads(p.read_text())
        r["faces"]["front"]["centering"] = c
        r["caps"], r["verdict"] = grade.caps(r["faces"]), grade.verdict(r)
        p.write_text(json.dumps(r, ensure_ascii=False))
        cards._CACHE.pop(sid, None)
    cards.overview()
    if b not in cards.card_page("c001")["scans"]:
        cards.assign(b, {"card": "c001"})
    m = cards.card_page("c001")["merged"]
    ax = m["centring"]["front"]["axes"]
    assert (ax["lr"]["pct"], ax["tb"]["pct"]) == (pytest.approx(46), pytest.approx(54)) and {r["use"] for r in ax.values()} == {"cap"}
    assert any("正面 左右 46.0/54.0、上下 54.0/46.0" in t for t in m["predicted"]["basis"]), m["predicted"]["basis"]


# ---------------------------------------------------------------- 官方圖的下載（假的抓取）

JA = {"game": "pokemon-ja", "number": "234/172", "set_hint": "s8b"}
OP = {"game": "onepiece", "number": "OP13-012"}
CDN = "https://limitlesstcg.nyc3.cdn.digitaloceanspaces.com/"


@pytest.fixture
def web(tmp_path, monkeypatch):
    """假的網站：pages = {網址結尾: bytes 或要丟的例外}；calls = 送出去的每一個網址。"""
    monkeypatch.setattr(reference, "REFS", tmp_path / "refs")
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "_memo", lambda *a: {})
    calls, pages = [], {}

    def http(url):
        calls.append(url)
        got = next((v for k, v in pages.items() if url.endswith(k)), None) or http_error(404)
        if isinstance(got, Exception):
            raise got
        return got
    monkeypatch.setattr(reference, "_http", http)
    png = cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (8, 6, 3), np.uint8))[1].tobytes()
    return calls, pages, png


def test_a_japanese_card_is_looked_up_once_by_set_and_number_only(web):
    calls, pages, png = web
    pages["cards/jp/S8b/234"] = ('<img class="card shadow" alt="" src="%stpc/S8b/S8b_234_R_JP_LG.png">' % CDN).encode()
    pages["S8b_234_R_JP_LG.png"] = png
    got, why = reference.pictures(None, None, JA)
    assert why is None and len(got) == 1 and got[0]["path"].read_bytes() == png and got[0]["sample"] is False
    assert calls == ["https://limitlesstcg.com/cards/jp/S8b/234", CDN + "tpc/S8b/S8b_234_R_JP_LG.png"]
    assert reference.pictures(None, None, JA)[0] == got and len(calls) == 2       # 存起來了：不再上網


def test_one_piece_takes_every_printing(web):
    calls, pages, png = web
    pages["cards/OP13-012"] = ('<img class="card x" src="%sone-piece/OP13/OP13-012_EN.webp"><a href="/cards/OP13-012?v=1"><a href="/cards/OP13-012?v=2">' % CDN).encode()
    for n in ("_EN", "_p1_EN", "_p2_EN"):
        pages["OP13-012%s.webp" % n] = png
    got, _ = reference.pictures(None, None, OP)
    assert len(got) == 3 and all(e["sample"] for e in got) and len(calls) == 4


def http_error(code):
    return urllib.error.HTTPError("u", code, "no", {}, io.BytesIO(b""))


@pytest.mark.parametrize("error", [http_error(403), http_error(429), TimeoutError("t"), b"<html>are you human</html>"], ids=["403", "429", "timeout", "not a card page"])
def test_a_refusal_ends_the_lookup_for_this_scan_and_is_not_remembered(web, error):
    calls, pages, png = web
    pages["cards/jp/S8b/234"] = error
    assert reference.pictures(None, None, JA) == ([], "lookup_failed") and len(calls) == 1
    assert not (reference.REFS / "limitless.json").exists()


def test_a_card_the_site_does_not_have_is_remembered(web):
    calls, _, _ = web
    assert reference.pictures(None, None, JA) == ([], "no_picture") and reference.pictures(None, None, JA) == ([], "no_picture")
    assert len(calls) == 1


def test_no_lookup_outside_the_live_server_or_without_a_number(web, monkeypatch):
    calls, _, _ = web
    assert reference.pictures(None, None, {"game": "onepiece", "number": None}) == ([], "no_picture")
    assert reference.pictures(None, None, None) == ([], "no_picture")
    monkeypatch.setattr(reference, "ONLINE", False)
    assert reference.pictures(None, None, JA) == ([], "no_picture") and calls == []


def test_blacklabel_gives_the_merged_axes_next_to_the_combined_reading():
    r = {"faces": {"front": face(centering=axes_cen((46, "cap", "partial"), (52, "show", "picture"))), "back": face()}}
    c = blacklabel.card_centring([("s", r)], {})
    assert c["front"]["axes"]["lr"]["pct"] == pytest.approx(46) and "axes" not in c["back"]
