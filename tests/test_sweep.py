"""掃光（tcg_grader/sweep.py）的測試 + 一個小的物理模擬器。執行：python -m pytest -q tests/test_sweep.py

模擬器：有光澤的平面卡片，表面高度場（凹痕 = 高斯形的坑，刮痕 = 細溝，再加上卡面本身的細顆粒），
平行光 + GGX 反光，針孔相機在卡片正上方。每一格把光轉一個角度，讓亮斑掃過卡面。全部固定亂數種子。
out/build/sweep/REPORT.md 裡的模擬數字就是用這個模擬器跑出來的。
"""
import json

import cv2
import numpy as np
import pytest

from tcg_grader import sweep

PPM, MARGIN = sweep.PPM, sweep.MARGIN_MM
W, H = sweep._size()


# ---------------------------------------------------------------- 模擬器

def mm_grid():
    """每個像素的卡片座標 mm。"""
    return np.meshgrid(np.arange(W) / PPM - MARGIN, np.arange(H) / PPM - MARGIN)


def make_card(rng, border=(0.10, 0.17, 0.42), border_mm=3.0):
    """測試用的卡面（轉正影像，uint8 RGB）：素色邊框 + 有細節的圖案（多個尺度的雜訊 + 圓 + 文字，特徵點夠多）。"""
    x, y = mm_grid()
    art = np.zeros((H, W, 3), np.float32)
    for cell, amp in ((96, 0.30), (24, 0.18), (6, 0.10)):
        n = rng.random((H // cell + 2, W // cell + 2, 3)).astype(np.float32)
        art += amp * cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
    art = (np.clip(0.15 + art, 0, 1) * 255).astype(np.uint8)       # 畫圓、寫字要 uint8
    for _ in range(25):
        c = (int(rng.uniform(0, W)), int(rng.uniform(0, H)))
        cv2.circle(art, c, int(rng.uniform(8, 60)), tuple(int(v) for v in rng.uniform(25, 230, 3)), int(rng.integers(1, 4)))
    for i in range(8):
        cv2.putText(art, "CARD %d" % i, (int(rng.uniform(60, W - 400)), int(rng.uniform(100, H - 80))),
                    cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(1.0, 2.5)), (242, 217, 51), 3, cv2.LINE_AA)
    img = np.empty((H, W, 3), np.float32)
    img[:] = border
    inner = (x > border_mm) & (x < 63 - border_mm) & (y > border_mm) & (y < 88 - border_mm)
    img[inner] = art[inner] / 255.0
    img[~sweep._nominal_mask()] = (0.05, 0.05, 0.05)
    return (cv2.GaussianBlur(img, (0, 0), 0.8) * 255).astype(np.uint8)


def dent(x_mm, y_mm, depth_um, width_mm):
    """高斯形的凹痕：深度 µm、寬度 = 半高全寬 mm。回傳高度場（mm，往下為負）。"""
    x, y = mm_grid()
    s = width_mm / 2.355
    return -depth_um * 1e-3 * np.exp(-((x - x_mm) ** 2 + (y - y_mm) ** 2) / (2 * s * s))


def scratch(x_mm, y_mm, length_mm, angle_deg, depth_um, sigma_mm=0.075):
    """細溝：截面是高斯（σ 0.075 mm，約 0.18 mm 寬），兩端漸淡。"""
    x, y = mm_grid()
    t = np.deg2rad(angle_deg)
    u = (x - x_mm) * np.cos(t) + (y - y_mm) * np.sin(t)
    v = -(x - x_mm) * np.sin(t) + (y - y_mm) * np.cos(t)
    along = np.clip((length_mm / 2 - np.abs(u)) / 0.3, 0, 1)
    return -depth_um * 1e-3 * np.exp(-v * v / (2 * sigma_mm ** 2)) * along


def sweep_path(n, rows=(15.0, 44.0, 73.0)):
    """亮斑中心在卡面上走的路線：來回掃 3 排，整張卡都掃到。回傳 n×2（mm）。"""
    t = np.linspace(0, len(rows), n, endpoint=False)
    row = np.minimum(t.astype(int), len(rows) - 1)
    f = t - row
    xs = np.where(row % 2 == 0, -8 + 79 * f, 71 - 79 * f)
    return np.stack([xs, np.asarray(rows)[row]], 1)


def render_sweep(card_u8, height_mm, path, rng, grain=0.012, alpha=0.06, ks=0.45, cam_mm=200.0,
                 noise=1.2, jitter_px=0.3, blur=1.0, jpeg=80):
    """把卡面 + 高度場畫成掃光的每一格（已對齊的轉正影像，uint8 RGB）。

    grain、alpha、ks  卡面細顆粒的斜率標準差（弧度）、GGX 粗糙度、反光強度。用真實背面影片校正過：
            反光裡深藍邊框的線性亮度增加 0.08–0.35（實測 0.31–0.38）、顆粒起伏 ÷ 反光量 = 0.10–0.22（實測 0.13–0.21）、
            每格約 52% 的卡面在反光裡（實測每個位置約 50% 的格在反光裡）
    noise   相機雜訊標準差（8 bit）。真實影片平光處量到 0.65–2.1
    jitter_px、blur、jpeg  每格對齊誤差（真實殘差 0.2–0.45 px）、模糊 σ px、JPEG 品質（代替影片壓縮）
    """
    x, y = mm_grid()
    lut = np.arange(256) / 255.0
    lin = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4).astype(np.float32)[card_u8]
    g = cv2.GaussianBlur(rng.standard_normal((2, H, W)).astype(np.float32).transpose(1, 2, 0), (0, 0), 1.2)
    g *= grain / g.std()
    hx = cv2.Sobel(height_mm.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 8 * PPM + g[..., 0]
    hy = cv2.Sobel(height_mm.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 8 * PPM + g[..., 1]
    nrm = np.stack([-hx, -hy, np.ones_like(hx)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    cam = np.array([31.5, 44.0, cam_mm], np.float32)
    v = cam - np.stack([x, y, np.zeros_like(x)], -1).astype(np.float32)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    out = []
    for cx, cy in path:
        vc = cam - np.array([cx, cy, 0.0], np.float32)
        vc /= np.linalg.norm(vc)
        light = np.array([-vc[0], -vc[1], vc[2]], np.float32)           # 亮斑中心剛好鏡面反射進相機
        hv = v + light
        hv /= np.linalg.norm(hv, axis=-1, keepdims=True)
        ndh = np.clip(np.sum(nrm * hv, -1), 1e-3, 1)
        d = 1.0 / (1.0 + (1 - ndh * ndh) / (ndh * ndh) / alpha ** 2) ** 2   # GGX 的形狀（中心 = 1）
        img = lin * (0.25 + 0.75 * np.clip(np.dot(nrm, light), 0, 1))[..., None] + ks * d[..., None]
        img = cv2.GaussianBlur(img, (0, 0), blur)
        dx, dy = rng.uniform(-jitter_px, jitter_px, 2)
        img = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img = np.clip(img, 0, 1)
        srgb = np.where(img <= 0.0031308, 12.92 * img, 1.055 * img ** (1 / 2.4) - 0.055) * 255
        u8 = np.clip(srgb + rng.normal(0, noise, srgb.shape) + 0.5, 0, 255).astype(np.uint8)
        if jpeg:                                                     # 壓縮的 8×8 方塊在相機畫面上，卡片每格位置不同：先平移再壓
            sh = tuple(int(v) for v in rng.integers(0, 8, 2))
            u8 = cv2.imdecode(cv2.imencode(".jpg", np.roll(u8, sh, (0, 1)), [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_COLOR)
            u8 = np.roll(u8, (-sh[0], -sh[1]), (0, 1))
        out.append(u8)
    return out


def detect(frames, card_u8):
    """已對齊的格 → sweep._judge 的結果（跳過對齊）；多一個 swept_share = 反光掃到的比例。"""
    full = sweep._nominal_mask()
    mask = cv2.erode(full.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    j = sweep._judge(sweep._equalise(np.stack(frames), mask), card_u8, full, mask)
    j["swept_share"] = float(j["swept"].sum()) / mask.sum()
    return j


def hit(cands, x_mm, y_mm, r_mm):
    """有沒有候選的外框碰到 (x, y) 半徑 r 的範圍；回傳名次（1 起算）或 None。"""
    for i, c in enumerate(cands):
        if abs(c["x_mm"] - x_mm) <= c["w_mm"] / 2 + r_mm and abs(c["y_mm"] - y_mm) <= c["h_mm"] / 2 + r_mm:
            return i + 1
    return None


def to_camera(rect_u8, rng, size=(1500, 1100), ppm=13.0, tilt=0.06):
    """把轉正影像貼進一張「相機畫面」（隨機位移、旋轉、透視，背景是雜色）。回傳 (畫面, 卡片四角 px)。"""
    hs, ws = size
    c = np.array([ws / 2, hs / 2]) + rng.uniform(-15, 15, 2)
    a = np.deg2rad(rng.uniform(-4, 4))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    half = np.array([[-31.5, -44], [31.5, -44], [31.5, 44], [-31.5, 44]]) * ppm
    corners = (half * (1 + tilt * rng.uniform(-1, 1, (4, 1)))) @ R.T + c
    m = MARGIN * PPM
    src = np.float32([[m, m], [m + 63 * PPM, m], [m + 63 * PPM, m + 88 * PPM], [m, m + 88 * PPM]])
    Hm = cv2.getPerspectiveTransform(src, np.float32(corners))
    bg = cv2.resize(rng.integers(40, 200, (hs // 40, ws // 40, 3)).astype(np.uint8), (ws, hs), interpolation=cv2.INTER_CUBIC)
    card = cv2.warpPerspective(rect_u8, Hm, (ws, hs), flags=cv2.INTER_LINEAR)
    inside = cv2.warpPerspective(sweep._nominal_mask().astype(np.uint8), Hm, (ws, hs), flags=cv2.INTER_NEAREST) > 0
    return np.where(inside[..., None], card, bg), corners


# ---------------------------------------------------------------- 測試

def test_pick_frames():
    """每段挑最清楚的一格；比前後模糊很多的那一段丟掉。"""
    sharp = np.full(120, 100.0)
    sharp[5] = 130.0                      # 第一段裡最清楚的
    sharp[60:70] = 30.0                   # 一小段晃到
    keep, info = sweep._pick(sharp, 60.0, 12)
    assert keep[0] == 5
    assert info["kept"] == 11 and info["dropped_blur"] == 1
    assert info["kept"] + info["dropped_blur"] + info["dropped_not_sharpest"] == 120


@pytest.fixture(scope="module")
def scene():
    """一張卡：邊框上一條刮痕（深 10 µm）、白色區塊上一個凹痕（深 80 µm、寬 1.5 mm）；12 格掃光 + 一張平光參考照片。
    深度是照模擬結果選的：4 µm 的刮痕、20 µm 的凹痕只有一半抓得到，拿來當測試會時過時不過。"""
    rng = np.random.default_rng(5)
    card = make_card(rng)
    cv2.rectangle(card, (int((20 + MARGIN) * PPM), int((50 + MARGIN) * PPM)), (int((44 + MARGIN) * PPM), int((70 + MARGIN) * PPM)), (225, 225, 225), -1)
    height = scratch(30.0, 1.5, 5.0, 8.0, 10.0) + dent(32.0, 60.0, 80.0, 1.5)
    flat = render_sweep(card, np.zeros((H, W), np.float32), [(-200.0, -200.0)], rng, grain=0.0)[0]
    return card, height, flat, rng


def test_register_subpixel(scene):
    """相機畫面（透視 + 旋轉）對齊回參考照片：殘差 < 0.5 px，對齊後和參考影像幾乎一樣。"""
    card, _, flat, _ = scene
    rng = np.random.default_rng(11)
    photo, corners = to_camera(flat, rng, size=(2300, 1700), ppm=24.0, tilt=0.0)
    ref = sweep._reference({"image": photo, "corners": corners})
    frame, _ = to_camera(flat, rng)
    warped, info = sweep._register(frame, ref)
    assert warped is not None and info["residual_px"] < 0.5
    m = cv2.erode(sweep._nominal_mask().astype(np.uint8), np.ones((33, 33), np.uint8)) > 0
    diff = np.abs(sweep._lightness(warped) - ref["L"])[m]
    assert np.median(diff) < 1.5
    bad, info = sweep._register(np.full((600, 400, 3), 128, np.uint8), ref)
    assert bad is None and info["why"]


def test_analyse_end_to_end(scene):
    """整條流程：12 格相機畫面 + 參考照片 → 邊框上的刮痕找得到（第 13b 輪 Q-033：每一段不到 6 格，分不出是不是影子，請再掃一次光）；圓凹點列在「分不出來」；
    畫在邊框上的淺色點（平光下看得到、沒有高低）列成疑似污漬；印刷圖案不在任何一張清單裡。"""
    card, height, flat, rng = scene
    photo, corners = to_camera(flat, np.random.default_rng(1), size=(2300, 1700), ppm=24.0, tilt=0.0)
    dirty = card.copy()                                              # 拍完照以後才沾上的髒點：參考照片裡沒有
    cv2.circle(dirty, (int((1.5 + MARGIN) * PPM), int((40.0 + MARGIN) * PPM)), 4, (60, 78, 150), -1, cv2.LINE_AA)
    frames = [to_camera(f, rng)[0] for f in render_sweep(dirty, height, sweep_path(12), rng)]
    res = sweep.analyse(frames, reference={"image": photo, "corners": corners}, face="back")
    for key in ("albedo", "relief", "candidates", "stains", "quality", "mask", "swept", "foil", "band", "print_expected"):
        assert key in res
    assert res["albedo"].shape == (H, W, 3) and res["albedo"].dtype == np.uint8
    assert res["relief"].shape == (H, W) and res["relief"].dtype == np.float32
    q = res["quality"]
    assert q["frames_used"] == 12 and q["alignment_residual_px"] < 0.5 and q["swept_fraction"] > 0.75   # 只有 12 格：反光邊緣經過 ≥ 4 格的約 80%（真實 64 格的影片 0.93–0.99）
    for s, v in q["border_checkable"].items():                       # 同上：12 格時邊框有反光邊緣經過 ≥ 4 格的比例；
        flagged = sum(r["to_mm"] - r["from_mm"] for r in q["not_lit"] if r["side"] == s) / (63.0 if s in ("top", "bottom") else 88.0)
        assert (v > 0.75) if not flagged else (v <= 1.0 - flagged + 0.05), (s, v, q["not_lit"])   # 邊框檢查講的段不算判得了
    assert q["seen_text"] == sweep.seen_text(q) and q["seen_text"].startswith("反光掃過卡面的 %d%%" % int(100 * q["swept_fraction"]))
    json.dumps(q)                                                     # 第 7f 輪：rejected、doubtful 存進 result.json
    for c in q["rejected"]:                                           # lost：以前的證據圖的傷痕候選，這次哪裡都沒有（見 _judge）
        assert c["id"].startswith("sweep-back-") and (c.get("lost") or c["relief_check"]["verdict"] in ("doubt", "drop")) and "_region" not in c
    assert q["doubtful"] == [c["id"] for c in res["stains"] if (c.get("relief_check") or {}).get("verdict") == "doubt" and c["kind"] != sweep.KIND_SHADE]
    cands, stains = res["candidates"], res["stains"]
    line = hit(stains, 30.0, 1.5, 1.0)
    assert line and stains[line - 1]["class_text"] == sweep.SHADE_TEXT["frames"], "邊框上的刮痕要找得到，12 格不夠：請再掃一次光"
    assert all(c["class"] == "damage" for c in cands)
    dent_rank = hit(stains, 32.0, 60.0, 1.5)
    assert dent_rank and stains[dent_rank - 1]["kind"] == sweep.KIND_UNSURE, "圓凹點要被抓到，標成分不出來"
    speck_rank = hit(stains, 1.5, 40.0, 0.3)
    assert speck_rank, "邊框上的淺色點要被抓到"
    speck = stains[speck_rank - 1]
    assert speck["kind"] == sweep.KIND_STAIN and speck["class"] == "stain" and speck["print_expected"] == 0.0
    assert speck["contrast"] >= sweep.FLAT_DL and abs(speck["ref_contrast"]) < sweep.FLAT_DL    # 合成圖有、參考照片沒有
    assert not hit(cands, 1.5, 40.0, 0.5), "污漬不能列成傷痕"
    for c in cands + stains:
        for key in ("id", "x_mm", "y_mm", "w_mm", "h_mm", "zone", "kind", "class", "class_text", "strength", "size_mm",
                    "confidence", "n_frames_seen", "anomaly_strength", "print_expected", "contrast", "glare", "view_lit", "view_flat"):
            assert key in c
        assert c["id"].startswith("sweep-back-")
    known = lambda c: hit([c], 30.0, 1.5, 1.5) or hit([c], 32.0, 60.0, 3.0) or hit([c], 1.5, 40.0, 0.5)
    false = [c for c in cands + stains if not known(c)]
    assert len(false) <= 2, [(c["x_mm"], c["y_mm"], c["kind"]) for c in false]
    assert not any(c["class"] == "stain" for c in false), "圖案、乾淨的邊框不能出污漬"


def test_clean_card_and_unswept(scene):
    """沒有傷的卡：沒有污漬；最多 3 個弱候選（模擬的卡面顆粒自己的極端值，實測 6 張是 0–2 個、都只是一個點），沒有「高」的。
    光只停在卡片上緣：swept 會說沒掃完。"""
    card, height, _, _ = scene
    rng = np.random.default_rng(21)
    j = detect(render_sweep(card, np.zeros((H, W), np.float32), sweep_path(12), rng), card)
    found = j["candidates"] + j["stains"]
    assert len(found) <= 3 and not any(c["confidence"] == "高" or c["class"] == "stain" for c in found)
    assert j["swept_share"] > 0.75        # 「掃到」= 反光邊緣經過 ≥ 4 格；只有 12 格時約 80%
    j = detect(render_sweep(card, height, sweep_path(12, rows=(-5.0, 5.0)), rng), card)
    assert 0.3 < j["swept_share"] < 0.75


def test_too_few_frames(scene):
    """只有 2 格：照樣回傳合成圖，但不列任何候選，並提醒重拍（這麼少格出來的候選實測全是假的）。1 格直接丟錯。"""
    card, height, flat, rng = scene
    photo, corners = to_camera(flat, np.random.default_rng(1), size=(2300, 1700), ppm=24.0, tilt=0.0)
    frames = [to_camera(f, rng)[0] for f in render_sweep(card, height, [(-200.0, -200.0), (30.0, 12.0)], np.random.default_rng(31))]
    res = sweep.analyse(frames, reference={"image": photo, "corners": corners})
    assert res["quality"]["frames_used"] == 2 and any("太少" in w for w in res["quality"]["warnings"])
    assert res["candidates"] == [] and res["stains"] == [] and res["albedo"].shape == (H, W, 3)
    with pytest.raises(ValueError):
        sweep.analyse(frames[:1], reference={"image": photo, "corners": corners})


def test_band_follows_print_frame():
    """邊框帶跟著量到的印刷框走：伸進邊框的圖框不算在帶內，邊框上的小白點不會把帶挖掉。"""
    x, y = mm_grid()
    lab = np.zeros((H, W, 3), np.float32)
    lab[...] = (30.0, 10.0, -50.0)                                   # 藍邊框
    lab[(x > 3.0) & (x < 60.0) & (y > 3.0) & (y < 85.0)] = (70.0, 0.0, 20.0)      # 圖案區
    lab[(x > 2.2) & (x <= 3.0) & (y > 20.0) & (y < 26.0)] = (70.0, 0.0, 20.0)     # 圖框往左邊框伸進 0.8 mm、長 6 mm
    lab[(np.hypot(x - 1.5, y - 50.0) < 0.3)] = (80.0, 0.0, 0.0)                    # 0.6 mm 的白點
    border, prof = sweep._border_width(lab)
    assert all(abs(border[s] - 3.0) < 0.2 for s in border)
    band = sweep._band(sweep._nominal_mask(), prof)
    at = lambda px, py: bool(band[int(round((py + MARGIN) * PPM)), int(round((px + MARGIN) * PPM))])
    assert at(1.5, 50.0) and at(2.3, 50.0) and at(1.5, 23.0)
    assert not at(2.3, 23.0) and not at(2.0, 23.0), "圖框伸進來的地方和它前面 0.4 mm 不算邊框帶"
    assert not at(2.8, 50.0) and not at(10.0, 40.0)


def test_purer_colour_is_not_foil():
    """亮色邊框：某一格比合成圖更鮮豔（合成圖還留著淡反光）不算閃膜；色相真的變了才算。"""
    alb = np.zeros((1, 3, 3), np.float32)
    alb[..., 1:] = (-7.5, 52.0)                                      # 合成圖的黃邊框（實測值）
    frame = alb.copy()
    frame[0, 0, 1:] = (-8.8, 68.4)                                   # 沒反光的格：更黃（實測值）
    frame[0, 1, 1:] = (-5.7, 36.0)                                   # 有淡反光的格：變淡
    frame[0, 2, 1:] = (25.0, 52.0)                                   # 色相變了（閃膜、手指）
    off = sweep._off_colour(frame, alb, np.array([1.1, 1.1], np.float32))
    assert off.tolist() == [[False, False, True]]


def test_leaves_opencv_threads_alone():
    """執行緒數由呼叫的程式決定：模組裡不能改 OpenCV 的設定（這台 Mac 上 setNumThreads(4) 等於不限制）。"""
    import inspect
    assert "setNumThreads" not in inspect.getsource(sweep)


def test_stain_linked_to_edge():
    """邊框上孤立的淺色點是疑似污漬；從切邊一路白進來的那一塊標成「邊緣磨損或污漬，分不出來」；沿著邊的細長條不列。"""
    x, y = mm_grid()
    full = sweep._nominal_mask()
    mask = cv2.erode(full.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0      # 往內縮 0.5 mm
    band = mask & (x < 2.5)
    L = np.full((H, W), 30.0, np.float32)
    L[np.hypot(x - 1.5, y - 30.0) < 0.3] += 8.0                      # 孤立的點
    L[(x < 1.2) & (np.abs(y - 50.0) < 0.5)] += 8.0                   # 從切邊白進來 1.2 mm
    L[(np.abs(x - 1.5) < 0.1) & (np.abs(y - 70.0) < 1.5)] += 8.0     # 沿著邊的細長條
    flat, base = sweep._flat_contrast(L, band)
    m = {"flat": flat, "flat_base": base, "flat_ref": np.zeros_like(flat), "best": np.zeros((H, W), np.uint8)}
    found = sweep._stains(m, L, full & ~mask, sweep._zones(mask, dict.fromkeys(("top", "right", "bottom", "left"), 3.0)), [])
    kinds = {round(s["y_mm"] / 10) * 10: s["kind"] for s in found}
    assert kinds == {30: sweep.KIND_STAIN, 50: sweep.KIND_EDGE}, [(s["x_mm"], s["y_mm"], s["kind"]) for s in found]


def test_no_flat_stain_right_next_to_the_blocked_area():
    """repair2（R-3，c886 背面右邊 74.2 mm）：合成圖在閃膜／被擋住的那一塊（證據圖上的藍色）旁邊會帶著擋住它的東西的影子
    （真實的那一次：y 71 → 75 合成圖 L* 15 → 7 一路變暗，到那一塊為止），「周圍」只取得到一邊，平滑的變暗被量成一個暗點。
    離那一塊 FOIL_NEAR_MM 內的點不列（_judge 把那一圈當 near 傳進來）；離得遠的照列；不給 near 時照舊。"""
    x, y = mm_grid()
    full = sweep._nominal_mask()
    mask = cv2.erode(full.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    foil = mask & (x > 60.5) & (y > 75.0)
    band = mask & (x > 59.0) & ~foil
    L = np.full((H, W), 15.0, np.float32)
    L[np.hypot(x - 61.3, y - 74.6) < 0.3] -= 8.0                     # 貼著那一塊（0.1 mm）
    L[np.hypot(x - 61.3, y - 72.0) < 0.3] -= 8.0                     # 離 2.7 mm
    L[np.hypot(x - 61.5, y - 40.0) < 0.3] -= 8.0                     # 很遠
    flat, base = sweep._flat_contrast(L, band)
    m = {"flat": flat, "flat_base": base, "flat_ref": np.zeros_like(flat), "best": np.zeros((H, W), np.uint8)}
    zones = sweep._zones(mask, dict.fromkeys(("top", "right", "bottom", "left"), 3.0))
    k = int(round(sweep.FOIL_NEAR_MM * sweep.PPM))
    near = cv2.dilate(foil.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    ys = lambda found: sorted(round(s["y_mm"], 1) for s in found)
    old, new = ys(sweep._stains(m, L, full & ~mask, zones, [])), ys(sweep._stains(m, L, full & ~mask, zones, [], near & ~foil))
    assert any(v > 74.0 for v in old) and 40.0 in old and 72.0 in old, old
    assert not any(v > 74.0 for v in new) and 40.0 in new and 72.0 in new, new
    assert sweep.FOIL_NEAR_MM == 0.5


def occlude(frames, rng, x_max=1.3, y=(10.0, 22.0)):
    """手指壓在卡片左邊緣（整段影片都壓著，和真實的正面影片一樣）：左邊 y 10–22 mm 被一塊膚色蓋到 x 1.3 mm 左右，
    弧形，每格位置差 ±0.3 mm（實測真實影片同一個位置的外緣在各格之間差 0.3–0.5 mm）。"""
    x, yy = mm_grid()
    out = []
    for f in frames:
        f = f.copy()
        c, r = (y[0] + y[1]) / 2 + rng.uniform(-0.5, 0.5), (y[1] - y[0]) / 2
        reach = x_max + rng.uniform(-0.3, 0.3)
        edge = reach - (reach + 1.0) * ((yy - c) / r) ** 2
        f[(x < edge) & (np.abs(yy - c) < r)] = (196, 142, 120)
        out.append(f)
    return out


def test_unlit_border_reaches_the_warnings(scene):
    """邊框檢查的每一段都要在 quality["warnings"] 裡（scan.py 只把 warnings 給主人看；研究版把句子放在 not_lit 裡就沒人看到，
    c886 背面以前的「邊框有一半以上沒有判到」也一起不見了）。掃光只掃上面兩排：下邊框沒有被反光掃到。"""
    card, height, flat, _ = scene
    rng = np.random.default_rng(17)
    photo, corners = to_camera(flat, np.random.default_rng(1), size=(2300, 1700), ppm=24.0, tilt=0.0)
    frames = [to_camera(f, rng)[0] for f in render_sweep(card, height, sweep_path(12, rows=(15.0, 44.0)), rng)]
    q = sweep.analyse(frames, reference={"image": photo, "corners": corners}, face="back")["quality"]
    bottom = [r for r in q["not_lit"] if r["side"] == "bottom"]
    assert bottom and bottom[0]["reason"] == "never", q["not_lit"]
    assert all(r["text"] in q["warnings"] for r in q["not_lit"]), (q["not_lit"], q["warnings"])
    assert q["relief_version"] == sweep.RELIEF_VERSION


def test_foil_is_said_once_and_every_percentage_is_floored(scene, monkeypatch):
    """第 7f 輪：(1) 閃膜那一塊有自己的一句；「反光只掃過卡面的 N%」只在閃膜以外也沒掃到時講（461a 正面同一個 10% 講了兩次）。
    (2) 警告裡的比例和 scan.py 的 swept_text、grade._sweep_did 一樣無條件捨去（以前這裡四捨五入，同一頁 24% 和 25%）。
    閃膜放在上面 20 mm 和左邊 40 mm：反光掃過的 + 閃膜 = 整張卡；下邊框判得了的約 36%。"""
    card, height, flat, _ = scene
    rng = np.random.default_rng(23)
    photo, corners = to_camera(flat, np.random.default_rng(1), size=(2300, 1700), ppm=24.0, tilt=0.0)
    frames = [to_camera(f, rng)[0] for f in render_sweep(card, height, sweep_path(12), rng)]
    x, y = mm_grid()
    judge = sweep._judge

    def foiled(stack, ref_rect, full, mask, outside=None):
        j = judge(stack, ref_rect, full, mask, outside)
        foil = mask & ((y < 20) | (x < 40))
        return dict(j, foil=foil, swept=mask & ~foil)
    monkeypatch.setattr(sweep, "_judge", foiled)
    q = sweep.analyse(frames, reference={"image": photo, "corners": corners}, face="front")["quality"]
    said = " ".join(q["warnings"])
    assert "卡面有 %.0f%% 是閃膜" % (100 * q["foil_fraction"]) in said and "反光只掃過" not in said, q["warnings"]
    assert "（這張卡約 %d%%）" % int(100 * q["checkable_fraction"]) in said
    low = {s: v for s, v in q["border_checkable"].items() if v is not None and v < 0.5}
    assert 0 < low["bottom"] < 0.5 and 100 * low["bottom"] % 1 >= 0.5, low          # 四捨五入和捨去會不一樣的那種
    assert all("%s邊框 %d%%" % (sweep._SIDE_ZH[s], int(100 * v)) in said for s, v in low.items()), (low, q["warnings"])


def test_finger_on_edge_is_not_a_crease(scene):
    """真實影片：手指壓在卡邊上，影片裡的外緣比照片量到的往內移 0.5–1 mm，手指的邊被當成和邊平行的長壓痕排第 1。
    現在每一格量自己的外緣，離它不到 EDGE_SAFE_MM 的地方那一格不判：左邊緣那一段不能有傷痕或「分不出來」（舊版列出一個「分不出來」）；別的地方照常。
    已知還會剩的：擋住那一段的兩頭可能留一個淡的「疑似污漬」（中位數把兩頭各吃掉 0.5 mm）。"""
    card, height, _, _ = scene
    rng = np.random.default_rng(41)
    frames = occlude(render_sweep(card, height, sweep_path(12), rng), rng)
    j = detect(frames, card)
    near = [c for c in j["candidates"] + j["stains"] if c["x_mm"] < 2.5 and 9.0 < c["y_mm"] < 23.0 and c["class"] != "stain"]
    assert not near, [(c["x_mm"], c["y_mm"], c["kind"]) for c in near]
    line = hit(j["stains"], 30.0, 1.5, 1.0)
    assert line and j["stains"][line - 1]["class_text"] == sweep.SHADE_TEXT["frames"], "邊框上的刮痕照樣要找到（12 格不夠分出是不是影子：第 13b 輪 Q-033）"


def test_outside_video_frame_is_marked(scene):
    """卡片有一部分跑出相機畫面：那裡是補上去的畫面邊緣像素，_register 要標出來，analyse 不拿來判。"""
    _, _, flat, _ = scene
    rng = np.random.default_rng(11)
    photo, corners = to_camera(flat, rng, size=(2300, 1700), ppm=24.0, tilt=0.0)
    ref = sweep._reference({"image": photo, "corners": corners})
    frame, fc = to_camera(flat, rng, size=(1100, 1100), tilt=0.0)          # 卡片 1144 px 高，上下各有約 1–2 mm 跑出畫面
    warped, info = sweep._register(frame, ref)
    assert warped is not None
    out = info["outside"]
    x, y = mm_grid()
    assert out[(y < 0.3) & (x > 20) & (x < 40)].mean() > 0.9 or out[(y > 87.7) & (x > 20) & (x < 40)].mean() > 0.9
    assert not out[(y > 10) & (y < 78)].any()


def test_line_hugging_the_print_frame_is_not_called_a_dent():
    """第 5b 輪：沿著印刷框、貼著邊框帶內緣的線，而且證據一路延伸過帶的內緣到印刷框上：是印刷框的邊被反光照出來，不是壓痕 → 分不出來。
    真實影片：NEW 正面左邊 (2.2, 27.6) 4.03、右邊 (60.7, 42.1) 3.98 就是這樣（帶外 0.4 mm 的證據 2.9–4.5）；
    指甲壓痕（OLD／NEW 背面上邊 29、35 mm）離帶的內緣 0.5–1.6 mm，帶外的證據 ≤ 0.3，要留著。"""
    x, y = mm_grid()
    prof = {s: np.full(H if s in ("left", "right") else W, 3.0, np.float32) for s in ("top", "right", "bottom", "left")}
    raw = np.zeros((H, W), np.float32)
    raw[(x > 2.0) & (x < 3.2) & (y > 26.0) & (y < 29.0)] = 5.0        # 左邊：線從 2.0 一路到印刷框上（帶的內緣在 2.6）
    raw[(y > 1.0) & (y < 1.5) & (x > 28.0) & (x < 31.0)] = 9.0        # 上邊：離帶的內緣 1.1 mm 的壓痕
    m = {"raw": raw}
    line = {"x_mm": 2.3, "y_mm": 27.5, "w_mm": 0.6, "h_mm": 3.0, "class": "damage", "kind": "pressure mark / dent"}
    dent = {"x_mm": 29.5, "y_mm": 1.25, "w_mm": 3.0, "h_mm": 0.5, "class": "damage", "kind": "pressure mark / dent"}
    sweep._frame_line([line, dent], m, prof)
    assert line["class"] == "unsure" and line["kind"] == sweep.KIND_FRAME
    assert line["frame_line"]["leak_z"] > sweep.FRAME_LEAK_Z and abs(line["frame_line"]["gap_mm"]) <= sweep.FRAME_GAP_MM
    assert dent["class"] == "damage" and dent["kind"] == "pressure mark / dent"


# ---------------------------------------------------------------- 第 5c 輪：印刷框旁的線，兩邊都要擋（規格 1）

def _frame_scene(evidence, raw_only=()):
    """合成的證據圖：四邊的印刷框都在 3.0 mm（帶的內緣在 2.6）。evidence = [(x0, x1, y0, y1)] 有形狀證據的地方（z 和 raw 都高）；
    raw_only = 只有「壓印刷前」的證據（印刷框本身被反光照出來：z 被印刷扣掉，raw 還在）。回傳 (候選, m, prof)。"""
    x, y = mm_grid()
    z, raw = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for x0, x1, y0, y1 in evidence:
        box = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        z[box], raw[box] = 9.0, 9.0
    for x0, x1, y0, y1 in raw_only:
        raw[(x > x0) & (x < x1) & (y > y0) & (y < y1)] = 6.0
    m = {"z": z, "raw": raw, "print": np.zeros_like(z), "seen": np.full((H, W), 12, np.int32),
         "best": np.zeros((H, W), np.int32), "flat": np.zeros_like(z)}
    border = {s: 3.0 for s in ("top", "right", "bottom", "left")}
    prof = {s: np.full(H if s in ("left", "right") else W, 3.0, np.float32) for s in border}
    zones = sweep._zones(np.ones((H, W), bool), border)
    found = sweep._candidates(m, zones, 12)
    sweep._frame_line(found, m, prof)
    return found, m, prof


def _at(found, x, y):
    return min(found, key=lambda c: (c["x_mm"] - x) ** 2 + (c["y_mm"] - y) ** 2)


def test_dent_one_mm_inside_the_frame_stays_a_dent_even_with_a_bright_frame_line():
    # 壓痕在印刷框裡面 1 mm（卡面那一側），同一段的印刷框被反光照得很亮：舊版只看 gap ≤ 0.1（沒有下限）、
    # 又在那一段的印刷框上量 leak，會把它改成「分不出來」。它沒有沿著印刷框、也沒有碰到框，要留著
    found, _, _ = _frame_scene([(4.0, 4.8, 40.0, 43.0)], raw_only=[(2.6, 3.2, 39.0, 44.0)])
    c = _at(found, 4.4, 41.5)
    assert c["class"] == "damage" and c["kind"] != sweep.KIND_FRAME, c
    # 帶裡面、離帶的內緣 1 mm 的壓痕（外側）也一樣留著
    found, _, _ = _frame_scene([(0.8, 1.6, 50.0, 53.0)], raw_only=[(2.6, 3.2, 49.0, 54.0)])
    assert _at(found, 1.2, 51.5)["class"] == "damage"


def test_dent_crossing_the_frame_stays_a_dent():
    # 橫越印刷框的壓痕（和左邊垂直，從 1.5 到 5.0 mm）：證據當然也在印刷框上，但它不是沿著框的線
    found, _, _ = _frame_scene([(1.5, 5.0, 60.0, 61.0)])
    c = _at(found, 3.25, 60.5)
    assert c["class"] == "damage" and c["kind"] != sweep.KIND_FRAME, c
    assert "frame_line" not in c or c["frame_line"]["along"] is False or abs(c["frame_line"]["gap_mm"]) > sweep.FRAME_GAP_MM


def test_line_hugging_the_frame_is_demoted_through_the_real_candidate_path():
    # 沿著左邊印刷框、貼著帶的內緣（2.0–2.6 mm），反光的證據一路連到印刷框上（raw 到 3.2）：是印刷框的邊，改成「分不出來」
    found, _, _ = _frame_scene([(2.0, 2.6, 20.0, 23.0)], raw_only=[(2.6, 3.2, 20.0, 23.0)])
    c = _at(found, 2.3, 21.5)
    assert c["class"] == "unsure" and c["kind"] == sweep.KIND_FRAME, c
    assert c["frame_line"]["along"] is True and abs(c["frame_line"]["gap_mm"]) <= sweep.FRAME_GAP_MM
    # 同樣的線，但印刷框那一段沒有證據：留著（只是貼著帶的內緣不夠）
    found, _, _ = _frame_scene([(2.0, 2.6, 20.0, 23.0)])
    assert _at(found, 2.3, 21.5)["class"] == "damage"
    assert all("_region" not in c for c in found)                    # 內部用的區域不會留在候選裡（要存成 JSON）


def test_leak_is_measured_where_the_candidate_meets_the_line():
    # 沿著框的線只有上半段（y 30–31.5）貼到帶的內緣；印刷框上亮的那一段在下半段旁邊（沒有碰到帶的內緣的地方）：
    # 舊版在整條線旁邊的框上平均，會算成一路延伸到框上；要在線碰到框的地方量
    found, _, _ = _frame_scene([(2.0, 2.6, 30.0, 31.5), (1.7, 2.3, 31.5, 33.0)], raw_only=[(2.6, 3.2, 31.5, 33.0)])
    c = _at(found, 2.15, 31.5)
    assert c["class"] == "damage", c["frame_line"]


# ---------------------------------------------------------------- 第 5c 輪修正（驗證者）：兩個條件各自要有一個合成例子擋著

def _diagonal(x0, y0, x1, y1, n=40, r=0.15):
    """斜的一條線（一串小方塊連起來）：給 _frame_scene 的 evidence。"""
    return [(x0 + (x1 - x0) * t - r, x0 + (x1 - x0) * t + r, y0 + (y1 - y0) * t - r, y0 + (y1 - y0) * t + r) for t in np.linspace(0, 1, n)]


def test_line_along_the_frame_that_runs_past_the_band_edge_stays_a_dent():
    # 兩邊的 gap（|gap| ≤ 0.1）：沿著框的線從 2.0 一路越過帶的內緣（2.6）到 3.4 mm，碰到的地方證據很亮（leak 9）。
    # 它沒有「停在」帶的內緣上（gap −0.8），是越過框的痕跡，要留著；只看 gap ≤ 0.1（舊版、沒有下限）會被改成「分不出來」
    found, _, _ = _frame_scene([(2.0, 3.4, 40.0, 44.0)])
    c = _at(found, 2.7, 42.0)
    fl = c["frame_line"]
    assert fl["along"] is True and fl["leak_z"] > sweep.FRAME_LEAK_Z and fl["gap_mm"] < -sweep.FRAME_GAP_MM, fl
    assert c["class"] == "damage" and c["kind"] != sweep.KIND_FRAME, fl


def test_diagonal_line_ending_at_the_band_edge_stays_a_dent():
    # 沿著框（FRAME_ALONG）：斜的刮痕從卡邊 0.6 mm 斜斜走到帶的內緣（gap ≈ 0），碰到的那一段印刷框也很亮（leak 6）。
    # 它不是沿著框走的線（沿邊／橫向 ≈ 1.1，不到 2），要留著；不看「沿著」、或 FRAME_ALONG 放得很鬆就會被改成「分不出來」
    found, _, _ = _frame_scene(_diagonal(0.6, 20.0, 2.45, 22.0), raw_only=[(2.6, 3.2, 21.5, 22.3)])
    c = _at(found, 1.5, 21.0)
    fl = c["frame_line"]
    assert abs(fl["gap_mm"]) <= sweep.FRAME_GAP_MM and fl["leak_z"] > sweep.FRAME_LEAK_Z and fl["along"] is False, fl
    assert c["class"] == "damage" and c["kind"] != sweep.KIND_FRAME, fl
    ratio = c["h_mm"] / c["w_mm"]
    assert 1.0 < ratio < sweep.FRAME_ALONG                                      # 擋住 FRAME_ALONG 往下放鬆到 1.1 以下


# ---------------------------------------------------------------- 讀影片：4K 不能把記憶體吃光，1080p 結果一模一樣

def _write_video(path, w, h, n, seed=0):
    """n 格、每格不同的有紋路畫面（第 n//3 格特別模糊），mp4v。回傳寫進去的 BGR 格（解碼後會有壓縮誤差）。"""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 256, (h // 8, w // 8, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for i in range(n):
        f = np.roll(base, 3 * i, axis=1)
        if i == n // 3:
            f = cv2.GaussianBlur(f, (0, 0), 4)
        vw.write(f)
    vw.release()


def _frames_head(path, max_frames):
    """第 7 輪的 frames()：全部解析度、cap.read()，清晰度在縮一半的灰階上量。拿來確認 1080p 的結果沒變。"""
    def sharp(bgr):
        g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(g, cv2.CV_32F).var())
    cap = cv2.VideoCapture(str(path))
    allf = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        allf.append(f)
    cap.release()
    keep, info = sweep._pick([sharp(f) for f in allf], cap.get(cv2.CAP_PROP_FPS) or 30.0, max_frames)
    return [cv2.cvtColor(allf[i], cv2.COLOR_BGR2RGB) for i in keep], info


def test_frames_1080p_bit_identical(tmp_path):
    """短邊 1080 的影片：挑的格、每格的每個像素都和以前一樣。"""
    p = tmp_path / "v.mp4"
    _write_video(p, 1080, 1920, 24)
    got = sweep.frames(p, max_frames=8)
    want, info = _frames_head(p, 8)
    assert got.info["index"] == info["index"] and len(got) == len(want) > 0
    for a, b in zip(got, want):
        assert a.shape == (1920, 1080, 3) and a.dtype == np.uint8 and np.array_equal(a, b)


def test_frames_above_1080p_keep_full_resolution(tmp_path):
    """短邊比 1800 大的影片（像 4K）留下的格不縮小：縮小只少了留下的格那一點記憶體，整個分析的最高用量
    只降 1–5%（高峰在對齊以後），卻每支 4K 影片多花約 3 秒、還把 4K 的細節丟掉。"""
    p = tmp_path / "v.mp4"
    _write_video(p, 1856, 3296, 4)
    got = sweep.frames(p, max_frames=2)
    cap = cv2.VideoCapture(str(p))
    allf = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        allf.append(f)
    cap.release()
    assert len(got) > 0
    for a, i in zip(got, got.info["index"]):
        assert a.shape == (3296, 1856, 3) and np.array_equal(a, cv2.cvtColor(allf[i], cv2.COLOR_BGR2RGB))


def test_sharpness_is_measured_at_the_same_size_for_4k():
    """4K 的格縮到短邊 540 再量清晰度：和同一個畫面的 1080p 版本量到的差不到 5%（BLUR_DROP 的校正才通用，也不會多花 4 倍時間）。"""
    rng = np.random.default_rng(3)
    big = cv2.resize(rng.integers(0, 256, (270, 480, 3)).astype(np.uint8), (3840, 2160), interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), 2.0)
    half = cv2.resize(big, (1920, 1080), interpolation=cv2.INTER_AREA)
    a, b = sweep._sharpness(big), sweep._sharpness(half)
    assert abs(a / b - 1) < 0.05, (a, b)


def test_analyse_lets_go_of_each_frame_after_aligning_it(monkeypatch):
    """給影片路徑時，每一格對齊完就放掉（不會「原格 + 對齊後」兩份疊在記憶體裡）。呼叫的程式自己給的 list 不能被改。"""
    import weakref
    rng = np.random.default_rng(1)
    photo = cv2.resize(rng.integers(0, 256, (60, 45, 3)).astype(np.uint8), (450, 600), interpolation=cv2.INTER_CUBIC)
    corners = [[20, 20], [430, 20], [430, 580], [20, 580]]
    refs = []

    def fake_frames(path, max_frames=64, ref=None):
        out = sweep.Frames(photo.copy() for _ in range(4))
        out.info = {"total": 4, "dropped_blur": 0}
        return out

    def fake_register(u8, ref):
        assert all(r() is None for r in refs), "前一格還在記憶體裡"
        refs.append(weakref.ref(u8))
        return None, {"why": "測試"}

    monkeypatch.setattr(sweep, "frames", fake_frames)
    monkeypatch.setattr(sweep, "_register", fake_register)
    with pytest.raises(ValueError):
        sweep.analyse("x.mov", reference={"image": photo, "corners": corners})
    assert len(refs) == 4

    mine = [photo.copy() for _ in range(3)]
    refs.clear()
    monkeypatch.setattr(sweep, "_register", lambda u8, ref: (None, {"why": "測試"}))
    with pytest.raises(ValueError):
        sweep.analyse(mine, reference={"image": photo, "corners": corners})
    assert all(m is not None for m in mine) and len(mine) == 3


# ---------------------------------------------------------------- 第 7e 輪：只用反光邊緣經過的格判壓痕

def lit_frames(card_u8, glare, rng, noise=1.0):
    """每一格 = 卡面（線性亮度）+ 這一格的反光量 glare[k]（h×w，線性亮度）→ 已對齊的格（uint8 RGB），加相機雜訊。"""
    lut = np.arange(256) / 255.0
    lin = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4).astype(np.float32)[card_u8]
    out = []
    for g in glare:
        img = np.clip(lin + np.asarray(g, np.float32)[..., None], 0, 1)
        srgb = np.where(img <= 0.0031308, 12.92 * img, 1.055 * img ** (1 / 2.4) - 0.055) * 255
        out.append(np.clip(srgb + rng.normal(0, noise, srgb.shape) + 0.5, 0, 255).astype(np.uint8))
    return out


LINE_EDGE = (40.0, 46.0, 1.5)      # 只在反光邊緣的格出現的線（x0, x1, y）
LINE_CORE = (10.0, 16.0, 1.5)      # 只在反光正中央的格出現的線


@pytest.fixture(scope="module")
def paint_scene():
    """64 格（k_top = 13）。上面 20 mm：26 格沒反光、26 格在反光正中央（0.3）、12 格在反光邊緣（0.03）。
    上邊框兩條一樣的線：LINE_EDGE 只畫在 12 格反光邊緣的格裡（真實的指甲痕就是這樣：反光邊緣每次經過都看得到、其他格看不到；
    壓痕是把反光推開，畫成一邊亮一邊暗），LINE_CORE 只畫在 26 格反光正中央的格裡。
    y > 72 mm 是一塊從頭到尾不動的反光（0.3，沒有邊緣經過）；中間 20–72 mm 都沒反光。"""
    rng = np.random.default_rng(7)
    card = make_card(rng)
    x, y = mm_grid()
    top, still = y < 20.0, y > 72.0
    levels = [0.0] * 26 + [0.3] * 26 + [0.03] * 12
    glare = [np.where(still, 0.3, np.where(top, g, 0.0)) for g in levels]
    frames = lit_frames(card, glare, rng)
    line = lambda x0, x1, yc, s: (np.abs(y - yc - s * 0.05) < 0.05) & (x > x0) & (x < x1)
    for k, g in enumerate(levels):
        if g > 0:
            f = frames[k].astype(np.int16)
            f[line(*(LINE_CORE if g == 0.3 else LINE_EDGE), -1)] += 25        # 壓痕把反光推開：一邊亮、一邊暗
            f[line(*(LINE_CORE if g == 0.3 else LINE_EDGE), 1)] -= 25
            frames[k] = np.clip(f, 0, 255).astype(np.uint8)
    return card, frames, detect(frames, card)


def test_dent_is_scored_from_the_reflection_edge(paint_scene):
    """分數只來自反光邊緣經過的格：只在 12 格反光邊緣看得到的線是傷痕候選，附圖用的那一格是其中一格；只在反光正中央看得到的線不算。
    以前（全部格最強的 13 格平均）剛好相反：12 格被平均掉，正中央的 26 格每格都有。"""
    card, frames, j = paint_scene
    x0, x1, yc = LINE_EDGE
    rank = hit(j["candidates"], (x0 + x1) / 2, yc, 1.0)
    assert rank, [(c["x_mm"], c["y_mm"], c["strength"]) for c in j["candidates"]]
    c = j["candidates"][rank - 1]
    assert 52 <= c["best_frame"] < 64
    r = c["relief_check"]                                  # 每次經過都看得到、沒反光時看不到、不是反光自己的形狀 → 留下
    assert r["every"] >= sweep.EVERY_MIN and r["dark"] <= sweep.DARK_MAX and r["glint"] <= sweep.GLINT_MAX, r
    x0, x1, yc = LINE_CORE
    assert not hit(j["candidates"] + j["stains"], (x0 + x1) / 2, yc, 1.0)


def test_noise_relative_lower_bound():
    """反光邊緣的下限跟著這個位置自己的雜訊：暗的、乾淨的位置 0.007 就算；雜訊大（σ 0.004）的位置 0.007 不算（下限約 3σ），0.03 才算。
    超過 FRINGE_HI（反光正中央）、被擋住的格都不算。光從頭到尾慢慢變亮、從沒暗過的位置（雜訊 0.0005）：慢慢變的光不是雜訊，
    下限還是 FRINGE_LO，0.005–0.12 的格都算（只看最暗幾格的散布會把下限算成 0.1 以上，一格都不算）。"""
    rng = np.random.default_rng(1)
    n = 400
    g = np.zeros((n, 1, 3), np.float32)
    g[:, 0, 0] = rng.normal(0, 0.0005, n)
    g[:, 0, 1] = rng.normal(0, 0.004, n)
    for a, b, v in ((300, 340, 0.007), (340, 370, 0.03), (370, n, 0.3)):
        g[a:b, 0, :2] = v + rng.normal(0, 0.0002, (b - a, 2))
    g[:, 0, 2] = np.linspace(-0.04, 0.16, n) + rng.normal(0, 0.0005, n)
    occ = np.zeros(g.shape, bool)
    occ[339] = True
    fr, lo = sweep._fringe(g, occ)
    assert fr[300:339, 0, 0].all() and not fr[339, 0, 0] and not fr[370:, 0, 0].any()
    assert lo[0, 0] == pytest.approx(sweep.FRINGE_LO, rel=1e-6) and 0.0075 < lo[0, 1] < 0.016, lo
    assert not fr[300:340, 0, 1].any() and fr[340:370, 0, 1].all()
    assert lo[0, 2] == pytest.approx(sweep.FRINGE_LO, rel=1e-6) and fr[:, 0, 2].sum() > 0.5 * n


def test_never_lit_area_is_not_judged_and_is_reported(paint_scene):
    """y > 72 mm 從頭到尾只有一塊不動的反光（亮，但沒有邊緣經過）：以前算「反光有掃到」，現在算「沒被反光掃到」，不判、不出候選，
    覆蓋圖標成沒看過，邊框檢查講出下邊框。反光邊緣有經過的上面 20 mm 要算看過，上邊框不能被講。"""
    card, frames, j = paint_scene
    x, y = mm_grid()
    mask = cv2.erode(sweep._nominal_mask().astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert not j["swept"][mask & (y > 73)].any()
    assert j["swept"][mask & (y > 1) & (y < 18)].mean() > 0.95
    cov = j["coverage"]
    assert cov["looked"][20][8] is False and cov["looked"][2][8] is True and cov["cell_mm"] == 4.0
    sides = {(r["side"], r["from_mm"], r["to_mm"]) for r in j["not_lit"]}
    assert ("bottom", 0.0, 63.0) in sides and not any(r["side"] == "top" for r in j["not_lit"])
    bottom = next(r for r in j["not_lit"] if r["side"] == "bottom")
    assert bottom["text"] == "下邊框（整條）沒有被反光掃到：再錄一段，把手機慢慢往後傾，讓燈的倒影滑過卡片下緣"


def test_border_check_names_the_unlit_stretch():
    """邊框檢查：每 4 mm 一段，只講沒被掃到的那幾段（相連的合成一筆），講哪一邊、哪一半；閃膜的段不講（重錄也一樣不判）。"""
    mask = cv2.erode(sweep._nominal_mask().astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hq, wq = sweep._small(mask.astype(np.float32), sweep.QUARTER).shape
    x, y = sweep._quarter_mm((hq, wq))
    n_f = np.full((hq, wq), 10, np.int32)
    n_f[np.broadcast_to((y > 84) & (x > 8) & (x < 28), n_f.shape)] = 0          # 下邊框 x 8–28：沒有反光邊緣經過
    n_f[np.broadcast_to((x < 4) & (y > 40) & (y < 52), n_f.shape)] = -1         # 左邊框 y 40–52：閃膜
    got = sweep._not_lit(n_f, mask)
    assert [(r["side"], r["from_mm"], r["to_mm"]) for r in got] == [("bottom", 8.0, 28.0)], got
    assert got[0]["text"] == "下邊框（左半段）沒有被反光掃到：再錄一段，把手機慢慢往後傾，讓燈的倒影滑過卡片下緣"
    assert sweep._not_lit(np.full((hq, wq), 10, np.int32), mask) == []


def test_coverage_map_agrees_with_the_border_check():
    """覆蓋圖的 4 mm 格比邊框檢查的 0.5–3 mm 細條寬：左邊框 y 40–48 只有離外緣 0.5–2 mm 沒掃到時，格裡大半掃到了（會算成看過），
    邊框檢查卻講了這一段。第 7e 輪複查：兩張給主人看的東西互相矛盾。講出來的段所在的格一律是「沒看過」，別的格不變。"""
    mask = cv2.erode(sweep._nominal_mask().astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hq, wq = sweep._small(mask.astype(np.float32), sweep.QUARTER).shape
    x, y = sweep._quarter_mm((hq, wq))
    n_f = np.full((hq, wq), 10, np.int32)
    n_f[np.broadcast_to((x > 0.5) & (x < 2.0) & (y > 40) & (y < 48), n_f.shape)] = 0
    nl = sweep._not_lit(n_f, mask)
    assert [(r["side"], r["from_mm"], r["to_mm"]) for r in nl] == [("left", 40.0, 48.0)], nl
    assert sweep._coverage(n_f, mask)["looked"][10][0] is True                     # 只看格的話：看過
    cov = sweep._coverage(n_f, mask, nl)
    assert cov["looked"][10][0] is False and cov["looked"][11][0] is False
    assert cov["looked"][9][0] is True and cov["looked"][10][1] is True


def test_confidence_stays_on_the_all_frames_scale(paint_scene):
    """可信度的刻度和以前一樣：「看到」的格數要 ≥ k_top（全部格數的 20%）才可能是「高」。分數只用反光邊緣最強的 4 格平均，
    可信度不能因此變得比較容易「高」（研究版把 k_top 換成 4：確認的指甲痕「高」從 4/7 掉到 2/9、其他候選從 6/23 升到 9/24）。
    只在 12 格看得到的線分數很高，但只能是「中」以下。"""
    card, frames, j = paint_scene
    assert j["k_top"] == 13
    for c in j["candidates"]:
        want = "高" if c["peak"] >= 1.5 * sweep.Z_THR and c["n_frames_seen"] >= j["k_top"] else "中" if c["n_frames_seen"] >= j["k_top"] // 2 else "低"
        assert c["confidence"] == want
    x0, x1, yc = LINE_EDGE
    c = j["candidates"][hit(j["candidates"], (x0 + x1) / 2, yc, 1.0) - 1]
    assert c["peak"] >= 1.5 * sweep.Z_THR and c["n_frames_seen"] < j["k_top"] and c["confidence"] != "高"


def _box(x, y, w=1.0, h=0.5, cls="damage"):
    return {"x_mm": x, "y_mm": y, "w_mm": w, "h_mm": h, "class": cls, "kind": "scratch", "strength": 1.0}


def test_doubtful_is_listed_only_where_the_old_map_had_a_dent():
    """_relief_check 分不出來的傷痕候選（第 7e 輪複查：固定在卡面上的記號常常只在少數幾次經過看得到）：
    以前的證據圖同一個地方有傷痕候選 → 改成「分不出來」列出來（不丟）；以前那裡沒東西 → 不列（清單不能比以前長）；
    那裡已經列了（傷痕候選、以前的「分不出來」）→ 不重複列。"""
    was_dent, nothing, listed_before, shown_dent = _box(10, 10), _box(30, 30), _box(50, 50), _box(20, 70)
    old = [_box(10.3, 10.1), _box(50.2, 50.0, cls="unsure"), _box(20.1, 70.0)]
    shown = [_box(20.0, 70.1), old[1]]
    got = sweep._doubtful([was_dent, nothing, listed_before, shown_dent], old, shown)
    assert got == [was_dent] and was_dent["class"] == "unsure"
    assert nothing["class"] == "damage" and listed_before["class"] == "damage" and shown_dent["class"] == "damage"
    twice = [_box(10, 10), _box(10.2, 10.0)]                   # 兩個疊在一起的只列一個
    assert len(sweep._doubtful(twice, old, [])) == 1


DOT_EDGE, DOT_LIT = (1.5, 8.0), (1.5, 14.0)


@pytest.fixture(scope="module")
def cover_scene():
    """48 格，卡面分成幾條，每條的光不一樣（第 7e 輪複查：「判壓痕的範圍」、「分不出來的範圍」、邊框檢查的原因）：
      y < 20、60–75   正常：16 格沒反光、16 格在反光正中央（0.3）、16 格在反光邊緣（0.03）
      y 20–30         淡淡的反光邊緣（0.01，後 16 格）：從來沒超過 LIT_Y（以前不算掃到），反光邊緣經過 16 格（現在算）。
                      左邊框 (1.5, 25) 一個小點只在其中 4 格看得到
      y 30–60         一格沒反光、一格在正中央（0.3）輪流：反光超過 LIT_Y 一半的格（以前算掃到），反光邊緣一格都沒經過
      y > 75          從頭到尾不動的反光：沒有邊緣經過
      左邊框 y 64–72  閃膜：每 3 格有 1 格、和反光邊緣的格全部色相變了（這裡掃光本來就不判，邊框檢查不能講）
      DOT_EDGE (1.5, 8)   小點只在 4 格反光邊緣看得到；DOT_LIT (1.5, 14) 小點在 32 格有反光的格都看得到（都在以前找「分不出來」的範圍裡）"""
    rng = np.random.default_rng(17)
    card = make_card(rng)
    x, y = mm_grid()
    normal = [0.0] * 16 + [0.3] * 16 + [0.03] * 16
    glare = []
    for k, g in enumerate(normal):
        a = np.where((y < 20) | ((y > 60) & (y < 75)), g, 0.0)
        a = np.where((y >= 20) & (y < 30), 0.01 if k >= 32 else 0.0, a)
        a = np.where((y >= 30) & (y <= 60), 0.3 if k % 2 else 0.0, a)
        glare.append(np.where(y >= 75, 0.3, a))
    frames = lit_frames(card, glare, rng)
    dot = np.hypot(x - 1.5, y - 25.0) < 0.3
    foil = (x < 3.0) & (y > 64) & (y < 72)
    for k in range(len(frames)):
        f = frames[k].astype(np.int16)
        if k in (32, 36, 40, 44):
            f[dot] += 25
            f[np.hypot(x - DOT_EDGE[0], y - DOT_EDGE[1]) < 0.3] += 25
        if normal[k] > 0:
            f[np.hypot(x - DOT_LIT[0], y - DOT_LIT[1]) < 0.3] += 25
        if k % 3 == 0 or k >= 32:                                   # 反光邊緣的格全都變色：閃膜這一段一格反光邊緣都沒有
            f[foil] = (200, 40, 160)
        frames[k] = np.clip(f, 0, 255).astype(np.uint8)
    return card, frames, detect(frames, card)


def test_blinking_light_is_not_swept(cover_scene):
    """y 30–60：反光一下全有、一下全沒有，從來沒有邊緣經過。以前（反光 > LIT_Y 至少 k_top // 2 格）算掃到，現在不判；
    邊框檢查講左、右邊框這一段「一直在反光正中央」，不是「沒有被反光掃到」。"""
    card, frames, j = cover_scene
    x, y = mm_grid()
    mask = cv2.erode(sweep._nominal_mask().astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert not j["swept"][mask & (y > 32) & (y < 58)].any()
    assert j["swept"][mask & (y > 1) & (y < 18)].mean() > 0.95
    assert j["swept"][mask & (y > 21) & (y < 29)].mean() > 0.95          # 淡淡的反光邊緣也算掃到
    mid = [r for r in j["not_lit"] if r["side"] in ("left", "right") and r["from_mm"] < 60 and r["to_mm"] > 32]
    assert {r["side"] for r in mid} == {"left", "right"} and all(r["reason"] == "centre" for r in mid), j["not_lit"]
    assert mid[0]["text"].endswith("一直在反光正中央，看不出壓痕：再錄一段，把手機慢慢往左、往右傾，讓倒影的邊緣滑過卡片%s緣" % sweep._SIDE_ZH[mid[0]["side"]])
    bottom = [r for r in j["not_lit"] if r["side"] == "bottom"]
    assert bottom and bottom[0]["reason"] == "never" and "沒有被反光掃到" in bottom[0]["text"]


def test_unsure_point_in_the_new_area_is_not_listed(cover_scene):
    """(1.5, 25) 的小點在淡淡的反光邊緣裡（現在判得到、證據夠高），但不在以前找「分不出來」的範圍裡：不能列（傷痕以外的點不多列）。"""
    card, frames, j = cover_scene
    py, px = int(round((25.0 + MARGIN) * PPM)), int(round((1.5 + MARGIN) * PPM))
    assert j["m"]["z"][py - 5:py + 6, px - 5:px + 6].max() >= sweep.Z_THR
    assert not hit(j["candidates"] + j["stains"], 1.5, 25.0, 0.5)


def test_unsure_list_comes_from_the_old_map(cover_scene):
    """第 7e 輪複查：「分不出來」用新的證據圖（反光邊緣最強 4 格）找，以前就找的範圍裡也多出新的（Umbreon 疑似污漬 46 → 50 處）。
    清單改用以前的證據圖找：DOT_EDGE 只在 4 格反光邊緣看得到，新的證據圖分數很高，以前的（所有格最強的 k_top 格平均）沒有 → 不列；
    DOT_LIT 每格有反光都看得到 → 和以前一樣列成「分不出來」。"""
    card, frames, j = cover_scene
    py, px = int(round((DOT_EDGE[1] + MARGIN) * PPM)), int(round((DOT_EDGE[0] + MARGIN) * PPM))
    assert j["m"]["z"][py - 5:py + 6, px - 5:px + 6].max() >= 1.5 * sweep.Z_THR
    assert not hit(j["candidates"] + j["stains"], *DOT_EDGE, 0.5)
    i = hit(j["stains"], *DOT_LIT, 0.5)
    assert i and j["stains"][i - 1]["class"] == "unsure" and j["stains"][i - 1]["kind"] == sweep.KIND_UNSURE
    # repair3：掃光看到的形狀的「分不出來」不叫人清潔（_judge 給的 class_text）
    assert j["stains"][i - 1]["class_text"] == sweep.RELIEF_UNSURE_TEXT and "清潔" not in sweep.RELIEF_UNSURE_TEXT


FOIL_NEAR_DOT, FOIL_FAR_DOT = (1.5, 61.4), (1.5, 59.5)    # 左邊框閃膜那一塊（x 1.5 從 y 62.06 起）上面 0.36 mm、2.26 mm 的平光暗點


def test_judge_drops_a_flat_stain_next_to_the_foil_and_keeps_one_further_away(cover_scene):
    """repair3（f01、f02）：走 _judge 的路：離閃膜那一塊 FOIL_NEAR_MM 內的平光暗點不列，離得遠的照列。
    貼著的那一點離閃膜比半個 FOIL_NEAR_MM 遠：那一圈只做一半大也會列出來。"""
    card, frames, _ = cover_scene
    x, y = mm_grid()
    out = []
    for f in frames:
        f = f.astype(np.int16)
        for dx, dy in (FOIL_NEAR_DOT, FOIL_FAR_DOT):
            f[np.hypot(x - dx, y - dy) < 0.3] -= 20                  # 每一格都在：平光下的顏色，不是形狀
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    j = detect(out, card)
    gap = cv2.distanceTransform((~j["foil"]).astype(np.uint8), cv2.DIST_L2, 5)[np.hypot(x - FOIL_NEAR_DOT[0], y - FOIL_NEAR_DOT[1]) < 0.3].min() / PPM
    assert sweep.FOIL_NEAR_MM / 2 < gap < sweep.FOIL_NEAR_MM, gap
    far = hit(j["stains"], *FOIL_FAR_DOT, 0.2)
    assert far and j["stains"][far - 1]["class"] == "stain" and j["stains"][far - 1]["kind"] == sweep.KIND_STAIN
    assert not hit(j["stains"], *FOIL_NEAR_DOT, 0.2), [(s["x_mm"], s["y_mm"]) for s in j["stains"]]


def test_a_point_on_the_new_map_where_the_old_map_had_a_dent_is_still_listed(cover_scene, monkeypatch):
    """第 7f 輪：7651 正面 (52.2, 53.9) 新的證據圖上 2.6 mm（一個點：KIND_UNSURE），以前的證據圖 2.9 mm（壓痕）。
    新的圖只出傷痕候選、以前的圖只出「分不出來」：兩張清單都沒有它，quality.rejected 也沒有。
    現在：以前那裡有傷痕候選 → 新的那一個點列成「分不出來」；以前那裡沒東西的點照舊不列；以前的傷痕候選這次哪裡都沒有的，存進 rejected（lost）。"""
    card, frames, _ = cover_scene
    pt = lambda x, y: {"id": "sweep-surface-x%03d-y%03d" % (x * 10, y * 10), "x_mm": x, "y_mm": y, "w_mm": 2.5, "h_mm": 1.4, "zone": "surface",
                       "kind": sweep.KIND_UNSURE, "class": "unsure", "strength": 9.0, "peak": 15.0, "best_frame": 0, "n_frames_seen": 27}
    dent = lambda x, y: dict(pt(x, y), w_mm=2.8, h_mm=1.8, kind="pressure mark / dent", **{"class": "damage"})
    calls = []

    def fake(m, zones, k_top):                                  # 第一次 = 新的證據圖，第二次 = 以前的（_old_list）
        calls.append(1)
        return [pt(52.4, 54.2), pt(30.0, 40.0)] if len(calls) == 1 else [dent(52.2, 53.9), dent(10.0, 40.0)]
    doubt = dict(dent(40.0, 60.0), relief_check={"verdict": "doubt"})      # _relief_check 分不出來、以前那裡沒東西：不列，存進 rejected
    monkeypatch.setattr(sweep, "_candidates", fake)
    monkeypatch.setattr(sweep, "_relief_check", lambda found, rel: ([c for c in found if c["class"] != "damage"], [doubt], []))
    j = detect(frames, card)
    assert hit(j["stains"], 52.2, 53.9, 0.2) and j["stains"][hit(j["stains"], 52.2, 53.9, 0.2) - 1]["kind"] == sweep.KIND_UNSURE
    assert not hit(j["stains"] + j["candidates"], 30.0, 40.0, 0.5) and not hit(j["stains"] + j["candidates"], 40.0, 60.0, 0.5)
    assert any(c is doubt for c in j["rejected"])
    lost = [c for c in j["rejected"] if c.get("lost")]
    assert [(c["x_mm"], c["y_mm"]) for c in lost] == [(10.0, 40.0)] and (lost[0].get("relief_check") or {}).get("verdict") is None
    assert sweep._brief(lost[0])["lost"] is True


def test_swept_leaves_out_the_stretches_the_border_check_names(cover_scene, monkeypatch):
    """第 7e 輪複查：swept（swept_fraction、border_checkable、checkable_fraction 都用它）沒扣掉邊框檢查講的段，
    同一面一句說「掃過 100%」、一句說「下邊框沒有被反光掃到」。講出來的段（離外緣 0.5–3 mm、那幾 mm）從 swept 拿掉，別的地方不變。"""
    card, frames, j0 = cover_scene
    x, y = mm_grid()
    strip = (y >= 0.5) & (y <= 3.0) & (x >= 20.0) & (x < 28.0)
    assert j0["swept"][strip].mean() > 0.95
    fake = [{"side": "top", "from_mm": 20.0, "to_mm": 28.0, "frames": [0, 0], "reason": "never", "text": "x"}]
    monkeypatch.setattr(sweep, "_not_lit", lambda *a, **k: fake)
    j = detect(frames, card)
    assert not j["swept"][strip].any()
    rest = ~strip & (y < 18)
    assert np.array_equal(j["swept"][rest], j0["swept"][rest])


def test_border_check_skips_foil_and_matches_the_coverage_map(cover_scene):
    """閃膜的那一段（左邊框 y 64–72）不講；講出來的每一段，覆蓋圖上那幾格都是「沒看過」（4 mm 的格看不到 0.5–3 mm 的細條）。"""
    card, frames, j = cover_scene
    assert not any(r["side"] == "left" and r["from_mm"] < 72 and r["to_mm"] > 64 for r in j["not_lit"]), j["not_lit"]
    looked = j["coverage"]["looked"]
    for r in j["not_lit"]:
        for a in np.arange(r["from_mm"], r["to_mm"], 4.0):
            j_, i_ = {"top": (0, int(a // 4)), "bottom": (21, int(a // 4)), "left": (int(a // 4), 0), "right": (int(a // 4), 15)}[r["side"]]
            assert looked[j_][i_] is False, (r, j_, i_)


def test_judge_gives_the_border_check_to_the_coverage_map(cover_scene, monkeypatch):
    """_judge 把邊框檢查講的段交給覆蓋圖：上邊框 x 20–28 本來看過（正常掃光），邊框檢查講了這一段，覆蓋圖那兩格就是「沒看過」。"""
    card, frames, j0 = cover_scene
    assert j0["coverage"]["looked"][0][5] is True and j0["coverage"]["looked"][0][6] is True
    fake = [{"side": "top", "from_mm": 20.0, "to_mm": 28.0, "frames": [0, 0], "reason": "never", "text": "x"}]
    monkeypatch.setattr(sweep, "_not_lit", lambda *a, **k: fake)
    j = detect(frames, card)
    assert j["not_lit"] == fake
    assert j["coverage"]["looked"][0][5] is False and j["coverage"]["looked"][0][6] is False and j["coverage"]["looked"][0][4] is True


HAIR = (20.0, 26.0, 72.0)          # 沒反光也看得到（一格亮一格暗）的細線：塑膠殼上的灰塵、亮點


def streak_scene_frames2():
    """模擬器掃光（48 格，來回掃 3 排）、沒有傷痕的卡；加上複查者的例子：一條細的反光條紋（σ 0.12 mm、0.08）斜斜地每格往下移 0.05 mm（研究版把它當成「高」的壓痕，以前的版本沒有）；
    和 HAIR：單數格亮 25（不管有沒有反光），雙數格看不到。"""
    rng = np.random.default_rng(11)
    card = make_card(rng)
    x, y = mm_grid()
    frames = render_sweep(card, np.zeros(card.shape[:2], np.float32), sweep_path(48), np.random.default_rng(3))
    t = np.deg2rad(25.0)
    lin = lambda u8: np.where(u8 / 255.0 <= 0.04045, u8 / 255.0 / 12.92, ((u8 / 255.0 + 0.055) / 1.055) ** 2.4)
    hair = (np.abs(y - HAIR[2]) < 0.08) & (x > HAIR[0]) & (x < HAIR[1])
    for k, f in enumerate(frames):
        off = 20.0 + 0.05 * k
        d = (x - 30) * np.sin(t) - (y - off) * np.cos(t)
        along = np.clip((10 - np.abs((x - 30) * np.cos(t) + (y - off) * np.sin(t))) / 1.0, 0, 1)
        img = np.clip(lin(f) + (0.08 * np.exp(-d * d / (2 * 0.12 ** 2)) * along)[..., None], 0, 1)
        f = np.clip(np.where(img <= 0.0031308, 12.92 * img, 1.055 * img ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.int16)
        if k % 2:
            f[hair] += 25
        frames[k] = np.clip(f, 0, 255).astype(np.uint8)
    return card, frames


def test_moving_streak_and_speck_are_not_dents():
    """第 7e 輪複查：只用反光邊緣的格算分數以後，慢慢移動的反光條紋變成「高」的傷痕候選（以前的版本沒有），
    沒反光也看得到的亮線（殼上的灰塵）照樣是「高」。現在 _relief_check 擋掉：條紋的形狀就是反光本身的形狀（glint > GLINT_MAX）；
    亮線一格亮一格暗，不是每次經過都看得到。擋掉的不列（傷痕、分不出來都沒有），只記在 rejected。
    固定在卡面上、只在反光邊緣看得到的線照樣留下：test_dent_is_scored。"""
    card, frames = streak_scene_frames2()
    j = detect(frames, card)
    assert not j["candidates"], [(c["x_mm"], c["y_mm"], c["strength"], c["relief_check"]) for c in j["candidates"]]
    streak = [c["relief_check"] for c in j["rejected"] if 20 < c["y_mm"] < 30 and 28 < c["x_mm"] < 42]
    assert streak and all(r["glint"] > sweep.GLINT_MAX for r in streak), [(c["x_mm"], c["y_mm"], c["relief_check"]) for c in j["rejected"]]
    hair = [c["relief_check"] for c in j["rejected"] if abs(c["y_mm"] - HAIR[2]) < 1 and HAIR[0] - 1 < c["x_mm"] < HAIR[1] + 1]
    assert hair, [(c["x_mm"], c["y_mm"], c["relief_check"]) for c in j["rejected"]]
    assert not any("relief_check" in c for c in j["stains"])     # 條紋、亮線也沒有降成「分不出來」（every 和 glint 都不過）。
    # 清單裡條紋經過的地方那幾個「分不出來」的點是以前的證據圖就有的（第 7c 輪的版本一模一樣三個），不是這裡加的


def relief_case(kind):
    """_relief_check 的單元測試：縮 4 倍的 60×60 一小塊，40 格（0–19 在反光邊緣 0.03、20–39 沒反光），候選是 y 30、x 25–35 的細線。
    dent = 反光邊緣每格都看得到、沒反光就看不到；moving = 每格換位置（只有 3 格在候選上）；persistent = 沒反光也看得到；
    glint = 線的位置反光也多一條；moving_glint = 每格換位置、反光也跟著多一條；noisy_lo = 下限 lo 被雜訊撐到 0.02（真實 461a 背面 L 組），20–31 格反光 0.012（比下限低，
    但還是淡淡的反光邊緣，壓痕看得到），32–39 格真的沒反光。
    第 7f 輪（把三條的算法釘住）：ring = 沒反光的格整塊（線和周圍一起）亮 5：要扣掉周圍的環才不會被當成「沒反光也看得到」；
    glint_core = 20–39 格在反光正中央（0.3、不是邊緣），線更亮（8）而且反光也多一條：反光形狀只能看反光邊緣的格；
    occluded = 沒反光的格被擋住（變色）、線看得到：被擋住的格不算「沒反光」；
    few_edge = 只有 10 格在反光邊緣（不到 2 × GLINT_TOP），反光也多一條：反光形狀不判。"""
    rng = np.random.default_rng(29)
    n, h, w = 40, 60, 60
    edge = np.arange(n) < (10 if kind == "few_edge" else 20)
    pooled = rng.normal(0, 0.1, (n, h, w)).astype(np.float32)
    weak = (np.arange(n) >= 20) & (np.arange(n) < 32) if kind == "noisy_lo" else np.zeros(n, bool)
    glare = np.where(edge[:, None, None], 0.03, np.where(weak[:, None, None], 0.012, 0.0)).astype(np.float32) * np.ones((n, h, w), np.float32)
    occ = np.zeros((n, h, w), bool)
    for k in range(n):
        row = 26 + (k * 4) % 9 if kind in ("moving", "moving_glint") else 30
        if edge[k] or kind in ("persistent", "occluded"):
            pooled[k, row, 25:36] += 5.0
        elif weak[k]:
            pooled[k, row, 25:36] += 4.0
        if edge[k] and kind in ("glint", "moving_glint", "few_edge"):
            glare[k, row, 25:36] += 0.05
        if not edge[k] and kind == "ring":
            pooled[k] += 5.0
        if not edge[k] and kind == "glint_core":
            pooled[k, row, 25:36] += 8.0
            glare[k] = 0.3
            glare[k, row, 25:36] += 0.05
        if not edge[k] and kind == "occluded":
            occ[k] = True
    region = np.zeros((h, w), bool)
    region[30, 25:36] = True
    rel = {"scales": [{"pooled": pooled.astype(np.float16), "shrink": sweep.QUARTER}], "glare": glare,
           "fringe": np.broadcast_to(edge[:, None, None], (n, h, w)), "occ": occ,
           "fringe_lo": np.full((h, w), 0.02 if kind == "noisy_lo" else 0.01, np.float32)}
    c = {"class": "damage", "_region": ((slice(0, h), slice(0, w)), region)}
    keep, doubt, gone = sweep._relief_check([c], rel)
    return keep, doubt, gone, c["relief_check"]


def test_relief_check_each_rule():
    """三條各自擋得掉自己的那一種、不會擋掉壓痕（第 7e 輪複查：只用反光邊緣的格算分數以後，這三種都變成了「高」）。
    只有 every、或只有 glint 不過的不丟，是「分不出來」（固定在卡面上的記號常常只在少數幾次經過看得到）；
    沒反光也看得到、或 every 和 glint 都不過（會移動的反光）才丟。"""
    keep, doubt, gone, r = relief_case("dent")
    assert keep and not doubt and not gone and r["every"] > 0.95 and abs(r["dark"]) < 0.1 and abs(r["glint"]) < 0.3, r
    keep, doubt, gone, r = relief_case("moving")
    assert doubt and not gone and r["every"] < sweep.EVERY_MIN and r["dark"] <= sweep.DARK_MAX and r["glint"] <= sweep.GLINT_MAX, r
    assert "_region" not in doubt[0]
    keep, doubt, gone, r = relief_case("persistent")
    assert gone and r["every"] >= sweep.EVERY_MIN and r["dark"] > sweep.DARK_MAX and r["glint"] <= sweep.GLINT_MAX, r
    keep, doubt, gone, r = relief_case("glint")
    assert doubt and not gone and r["every"] >= sweep.EVERY_MIN and r["dark"] <= sweep.DARK_MAX and r["glint"] > sweep.GLINT_MAX, r
    keep, doubt, gone, r = relief_case("moving_glint")
    assert gone and r["every"] < sweep.EVERY_MIN and r["glint"] > sweep.GLINT_MAX, r
    assert "_region" not in gone[0]
    keep, doubt, gone, r = relief_case("noisy_lo")         # 「沒反光」用固定的 DARK_GLARE，不用會被雜訊撐高的 lo
    assert keep and not gone and r["dark_frames"] == 8 and abs(r["dark"]) < 0.1, r


# 真實的指甲痕（Sylveon 背面，第 7e 輪複查量的每一格）：C = 每一格比周圍多出來的反應，E = 反光邊緣的格，D = 沒反光、沒被擋住的格
NAIL_927C_M29_S = {      # 927c 背面 S 組 m29：48 次裡 every 最低（0.41）
    "C": [-0.418, -0.547, -0.637, -0.726, -0.45, -0.35, -0.437, -0.12, -0.394, -0.679, -0.368, -0.177, 0.094, 0.098, 1.888, 2.809,
          3.53, 3.608, 3.666, 3.211, 3.014, 1.309, 0.795, 0.546, 0.535, 0.588, 0.992, 1.649, 1.814, 1.413, 1.51, 1.343, 1.204, 1.495,
          1.508, 1.427, 1.299, 1.274, 1.303, 1.282, 1.176, 0.797, 1.253, 1.448, 1.216, 0.574, 0.557, 0.625, 1.655, 2.87, 2.94, 2.263,
          2.229, 0.401, -0.018, -0.077, -0.248, -0.318, -0.217, -0.655, -0.282, -0.44, -0.153, -0.307],
    "E": "0000000000000011111100000011111111111111111111111111000000000000",
    "D": "1111111111111110000000000000000000000000100000000001111111111111"}
NAIL_461A_M29_L = {      # 461a 背面 L 組 m29：48 次裡 dark 最高（0.30）
    "C": [-0.622, -0.695, -0.511, -0.515, 0.241, 0.616, 0.89, 1.655, 2.178, 1.95, 2.973, 2.657, 2.789, 2.505, 2.506, 3.009, 3.049, 2.885,
          2.939, 2.696, 2.321, 2.102, 1.243, 0.87, 0.769, 0.87, 0.841, 0.832, 0.719, 1.079, 1.14, 1.191, 2.109, 2.22, 1.978, 1.952, 2.27,
          2.265, 2.52, 2.35, 2.684, 2.514, 2.461, 2.493, 2.483, 2.462, 2.277, 2.37, 2.126, 2.161, 2.026, 1.801, 1.658, 1.453, 1.128, 1.0,
          0.939, 0.967, 0.904, 0.842, 0.572, 0.864, 1.563, 1.649],
    "E": "0000000000000001111100000000000111111111111111111111111000000000",
    "D": "1111111111111000000000000000000000000000000000000000000000000000"}


def test_measured_nail_passes_and_glint_alone_does_not_delete_it():
    """真實指甲痕每一格的量測值算出來的 every、dark 和程式當時量到的一樣，也都在界內（離界最近的兩次）。
    glint 最高的一次（d880 背面 F 組 m35：every 0.589、dark 0.139、glint 0.710，離界 0.04）留下；
    glint 再高一點超過界、別的兩條都過：只是「分不出來」，不會整個不見（第 7e 輪複查以前會直接丟）。"""
    bits = lambda s: np.array([c == "1" for c in s])
    every, dark = sweep._every_dark(NAIL_927C_M29_S["C"], bits(NAIL_927C_M29_S["E"]), bits(NAIL_927C_M29_S["D"]))
    assert every == pytest.approx(0.410, abs=0.002) and every >= sweep.EVERY_MIN and dark <= sweep.DARK_MAX
    every, dark = sweep._every_dark(NAIL_461A_M29_L["C"], bits(NAIL_461A_M29_L["E"]), bits(NAIL_461A_M29_L["D"]))
    assert dark == pytest.approx(0.300, abs=0.002) and dark <= sweep.DARK_MAX and every >= sweep.EVERY_MIN
    assert sweep._relief_verdict(0.589, 0.139, 0.710) == "keep"
    assert sweep._relief_verdict(0.589, 0.139, 0.80) == "doubt"
    assert sweep._relief_verdict(0.30, 0.139, 0.50) == "doubt"
    assert sweep._relief_verdict(0.30, 0.139, 0.80) == "drop"
    assert sweep._relief_verdict(0.80, 0.50, 0.20) == "drop"
    assert sweep._relief_verdict(None, None, None) == "keep"


def test_relief_check_maths_is_pinned():
    """第 7f 輪（複查的突變測試 a02、a07、a09、a16 沒有被抓到）：三條的算法每一個細節都要對：
    比周圍多出來的才算（扣掉外圍的環）、反光形狀只看反光邊緣最強的幾格、被擋住的格不算沒反光、反光邊緣不到 12 格不判反光形狀。
    四種都是固定在卡面上、只在反光邊緣看得到的線，都要留下。"""
    keep, doubt, gone, r = relief_case("ring")
    assert keep and abs(r["dark"]) < 0.1, r
    keep, doubt, gone, r = relief_case("glint_core")
    assert keep and r["glint"] < 0.3 and r["dark"] is None, r
    keep, doubt, gone, r = relief_case("occluded")
    assert keep and r["dark"] is None and r["dark_frames"] == 0, r
    keep, doubt, gone, r = relief_case("few_edge")
    assert keep and r["glint"] is None and r["edge_frames"] == 10 and r["every"] > 0.9, r


def test_every_and_dark_use_the_median_over_the_reflection_edge():
    """_every_dark：every = 反光邊緣的格的中位數（不是平均：只在少數幾格很強的不算每次都看得到）÷ 反光邊緣最強 4 格的平均（不是所有格）；
    dark 要至少 DARK_FRAMES（4）格沒反光的格才算（複查的突變 a01、a08、a15）。"""
    E = np.ones(12, bool)
    every, dark = sweep._every_dark([1.0] * 4 + [0.0] * 8, E, np.zeros(12, bool))
    assert every == 0.0 and dark is None                                   # 平均是 0.33
    C = [1.0] * 8 + [10.0] * 4
    E = np.array([True] * 8 + [False] * 4)
    every, dark = sweep._every_dark(C, E, ~E)
    assert every == pytest.approx(1.0) and dark == pytest.approx(10.0)    # 最強 4 格只看反光邊緣：不是 10
    D3 = np.array([False] * 9 + [True] * 3)
    assert sweep._every_dark(C, E, D3)[1] is None                         # 只有 3 格沒反光：不判
    D4 = np.array([False] * 8 + [True] * 4)
    assert sweep._every_dark(C, E, D4)[1] == pytest.approx(10.0)


def test_relief_verdict_boundaries():
    """三條的界（第 7e 輪照真實的指甲痕定的：every 最低 0.41、dark 最高 0.30、glint 最高 0.71）在界的兩邊各試一次（複查的突變 a04、a05：
    界改成 0.15、0.9 時以前的測試都還會過）。"""
    v = sweep._relief_verdict
    assert v(0.36, 0.0, 0.0) == "keep" and v(0.34, 0.0, 0.0) == "doubt"
    assert v(0.6, 0.39, 0.0) == "keep" and v(0.6, 0.41, 0.0) == "drop"
    assert v(0.6, 0.0, 0.74) == "keep" and v(0.6, 0.0, 0.76) == "doubt" and v(0.34, 0.0, 0.76) == "drop"


def test_border_check_needs_fewer_than_four_frames():
    """一段反光邊緣經過的格數中位數剛好 4（FRINGE_MIN）算有檢查，3 才講（複查的突變 a10：< 改成 <=）。
    講出來的段的最後一格（下邊框 60–63 mm：63 不是 4 的倍數）在覆蓋圖上也要是「沒看過」（突變 a13：ceil 改成 //）。"""
    mask = cv2.erode(sweep._nominal_mask().astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hq, wq = sweep._small(mask.astype(np.float32), sweep.QUARTER).shape
    x, y = sweep._quarter_mm((hq, wq))
    for frames, flagged in ((4, False), (3, True)):
        n_f = np.full((hq, wq), 10, np.int32)
        n_f[np.broadcast_to((y > 84) & (x > 24) & (x < 28), n_f.shape)] = frames
        got = sweep._not_lit(n_f, mask)
        assert bool(got) is flagged, (frames, got)
    assert [(r["side"], r["from_mm"], r["to_mm"]) for r in got] == [("bottom", 24.0, 28.0)]
    end = [{"side": "bottom", "from_mm": 60.0, "to_mm": 63.0}]
    cov = sweep._coverage(np.full((hq, wq), 10, np.int32), mask, end)
    assert cov["looked"][21][15] is False and cov["looked"][21][14] is True


def test_seen_text_never_rounds_up_and_names_the_unswept_border():
    """第 7f 輪：掃光看了多少的那一句（頁面上只用這一句）。0.996 不能寫成 100%（同一面另一句說下邊框沒掃到）；
    邊框檢查講出來的段逐段點名；舊的結果（沒有 not_lit）只講比例。"""
    nl = [{"side": "bottom", "from_mm": 24.0, "to_mm": 28.0, "reason": "never", "part": "下邊框（中間）"},
          {"side": "left", "from_mm": 16.0, "to_mm": 20.0, "reason": "blocked", "part": "左邊框（上半段）"}]
    assert sweep.seen_text({"swept_fraction": 0.996, "not_lit": nl}) == "反光掃過卡面的 99%；下邊框（中間）、左邊框（上半段）沒有檢查壓痕"
    assert sweep.seen_text({"swept_fraction": 0.9019}) == "反光掃過卡面的 90%"
    assert sweep.seen_text({"swept_fraction": 1.0, "not_lit": []}) == "反光掃過卡面的 100%"


def test_the_scan_page_sentence_uses_seen_text_and_floors_every_percentage(monkeypatch):
    """第 7f 輪（repair2）：result.json 的 swept_text（scan._sweep 組的那一句）：掃了多少照 seen_text（含沒檢查的邊框段），
    判得了壓痕的比例和每一邊的比例都無條件捨去（0.996 不能寫成 100%、0.365 不能寫成 37%）。"""
    from tcg_grader import scan
    nl = [{"side": "bottom", "from_mm": 24.0, "to_mm": 28.0, "reason": "never", "part": "下邊框（中間）", "text": "x"}]
    q = {"swept_fraction": 0.996, "checkable_fraction": 0.365, "not_lit": nl, "warnings": [], "frames_used": 40,
         "border_checkable": {"top": 0.996, "right": 0.875, "bottom": 0.369, "left": None}}
    q["seen_text"] = sweep.seen_text(q)
    monkeypatch.setattr(sweep, "analyse", lambda *a, **k: {"quality": q})
    out, res = scan._sweep("x.mov", np.zeros((4, 4, 3), np.float32), {"corners": None}, "back")
    assert out["ok"] and res == {"quality": q}
    assert out["swept_text"] == ("反光掃過卡面的 99%；下邊框（中間）沒有檢查壓痕；其中沒有印刷圖案、判得了壓痕的地方約佔卡面 36%；"
                                 "邊框判得了的比例：上邊 99%、右邊 87%、下邊 36%"), out["swept_text"]
    # 0.365 × 100 = 36.5：Python 的四捨五入（取偶數）也是 36，分不出捨去和四捨五入；0.367 才分得出來（37 和 36）
    q["checkable_fraction"] = 0.367
    assert "判得了壓痕的地方約佔卡面 36%；" in scan._sweep("x.mov", np.zeros((4, 4, 3), np.float32), {"corners": None}, "back")[0]["swept_text"]


def test_the_scan_sets_the_doubt_sentences_and_counts_the_unlisted_marks(monkeypatch):
    """repair3（s22、s23）：scan._sweep 存進結果的掃光句子：列成「分不出來」的（relief_check doubt）每一筆有 doubt_text、doubt_merge_text，
    別的沒有；quality.unlisted_text 數 rejected 裡 doubt 的和 lost 的（drop 的不算）。"""
    from tcg_grader import grade, scan
    rejected = [{"id": "r1", "relief_check": {"verdict": "doubt"}}, {"id": "r2", "lost": True}, {"id": "r3", "relief_check": {"verdict": "drop"}}]
    q = {"swept_fraction": 0.9, "checkable_fraction": 0.5, "warnings": [], "frames_used": 40, "rejected": rejected}
    q["seen_text"] = sweep.seen_text(q)
    stains = [{"id": "d", "relief_check": {"verdict": "doubt"}}, {"id": "s", "class": "stain"}, {"id": "k", "relief_check": {"verdict": "keep"}}]
    monkeypatch.setattr(sweep, "analyse", lambda *a, **k: {"quality": q, "stains": stains})
    out, res = scan._sweep("x.mov", np.zeros((4, 4, 3), np.float32), {"corners": None}, "back")
    assert out["quality"]["unlisted_text"] == "另有 2 個記號%s，沒有列出來；%s。" % (grade.DOUBT_WHY, grade.DOUBT_MERGE)
    d, s, k = res["stains"]
    assert (d["doubt_text"], d["doubt_merge_text"]) == (grade.DOUBT_WHY, grade.DOUBT_MERGE)
    assert "doubt_text" not in s and "doubt_text" not in k and "doubt_merge_text" not in s
    q["rejected"] = rejected[2:]
    assert scan._sweep("x.mov", np.zeros((4, 4, 3), np.float32), {"corners": None}, "back")[0]["quality"]["unlisted_text"] is None


def test_the_scan_marks_a_sweep_shape_that_is_not_damage_as_relief():
    """repair3（s20）：scan.analyse_face 合併候選後呼叫 _mark_relief：掃光看到的形狀（不是傷痕）標 relief；只有照片看到的、傷痕不標。"""
    from tcg_grader import scan
    shape = {"class": "unsure", "kind": "pressure mark / dent", "sources": ["sweep"]}
    photo = {"class": "unsure", "kind": "pressure mark / dent", "sources": ["photo"]}
    dmg = {"class": "damage", "kind": "pressure mark / dent", "sources": ["sweep"]}
    point = {"class": "unsure", "kind": sweep.KIND_UNSURE, "sources": ["sweep", "photo"]}
    colour = {"class": "stain", "kind": sweep.KIND_STAIN, "sources": ["sweep"]}
    slab = {"class": "slab_ref", "kind": "pressure mark / dent", "sources": ["sweep"]}     # repair4（n13）：隔著評級盒的掃光形狀也標（真資料 30 筆）
    scan._mark_relief([shape, photo, dmg, point, colour, slab])
    assert shape["relief"] is True and point["relief"] is True and slab["relief"] is True
    assert "relief" not in photo and "relief" not in dmg and "relief" not in colour
    import inspect
    assert "    _mark_relief(merged)\n" in inspect.getsource(scan.analyse_face)


def test_border_check_reasons():
    """每一段講原因：反光邊緣到了但被擋住（手指、外緣移進來）→ 叫主人手指不要碰；一直在反光正中央 → 叫主人讓倒影的邊緣滑過；
    其他 → 沒有被反光掃到。相連的段原因不同就分開講。兩種都有的段講多的那一種（2bb3 正面左邊 y 32–36：正中央 37 格、被擋住 5 格，
    研究版講成被擋住）。"""
    mask = cv2.erode(sweep._nominal_mask().astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hq, wq = sweep._small(mask.astype(np.float32), sweep.QUARTER).shape
    x, y = sweep._quarter_mm((hq, wq))
    n_f = np.full((hq, wq), 10, np.int32)
    core, blocked = np.zeros_like(n_f), np.zeros_like(n_f)
    left = np.broadcast_to(x < 4, n_f.shape)
    n_f[left & np.broadcast_to(((y > 8) & (y < 24)) | ((y > 32) & (y < 36)), n_f.shape)] = 1
    core[left & np.broadcast_to((y > 32) & (y < 36), n_f.shape)] = 37             # y 32–36：正中央 37 格、被擋住 5 格
    blocked[left & np.broadcast_to((y > 32) & (y < 36), n_f.shape)] = 5
    blocked[left & np.broadcast_to((y > 8) & (y < 16), n_f.shape)] = 30            # y 8–16：被擋住
    core[left & np.broadcast_to((y > 16) & (y < 20), n_f.shape)] = 30              # y 16–20：一直在正中央；20–24 什麼都沒有
    got = sweep._not_lit(n_f, mask, core, blocked)
    assert [(r["side"], r["from_mm"], r["to_mm"], r["reason"]) for r in got] == [
        ("left", 8.0, 16.0, "blocked"), ("left", 16.0, 20.0, "centre"), ("left", 20.0, 24.0, "never"), ("left", 32.0, 36.0, "centre")], got
    assert got[0]["text"] == "左邊框（上半段）這次被擋住或看不清楚，沒有檢查：再錄一段，手指不要碰到卡片左邊，讓燈的倒影慢慢滑過卡片左緣"
    assert got[1]["text"] == "左邊框（上半段）一直在反光正中央，看不出壓痕：再錄一段，把手機慢慢往左、往右傾，讓倒影的邊緣滑過卡片左緣"


def test_frames_crop_to_card_only_above_1080p(tmp_path):
    """給了參考照片：短邊超過 1080 的影片，每一格留下前只留卡片 + 外圍 CROP_MM（記憶體和 1080p 同一個水準），
    對齊出來的轉正影像、殘差、「跑出畫面」的範圍都和用原尺寸的格對齊一模一樣。短邊 1080 的影片不裁。"""
    rng = np.random.default_rng(5)
    card = make_card(rng)
    photo, corners = to_camera(card, np.random.default_rng(1), size=(2300, 1700), ppm=24.0, tilt=0.0)
    ref = sweep._reference({"image": photo, "corners": corners})
    for (hs, ws), crop in (((1400, 2000), True), ((1080, 1920), False)):
        cam, _ = to_camera(card, np.random.default_rng(2), size=(hs, ws), ppm=13.0, tilt=0.04)
        p = tmp_path / ("v%d.mp4" % hs)
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (ws, hs))
        for _ in range(3):
            vw.write(cv2.cvtColor(cam, cv2.COLOR_RGB2BGR))
        vw.release()
        got = sweep.frames(p, max_frames=3, ref=ref)
        full = sweep.frames(p, max_frames=3)
        assert len(got) == len(full) > 0
        if not crop:
            assert "pre" not in got.info and all(np.array_equal(a, b) for a, b in zip(got, full))
            continue
        for a, b, pre in zip(got, full, got.info["pre"]):
            assert pre is not None and a.shape[0] * a.shape[1] < 0.5 * b.shape[0] * b.shape[1]
            w1, r1 = sweep._register(a, ref, pre)
            w0, r0 = sweep._register(b, ref)
            assert w1 is not None and w0 is not None
            assert np.abs(w1.astype(np.int16) - w0.astype(np.int16)).max() <= 1
            assert abs(r1["residual_px"] - r0["residual_px"]) < 0.02 and r1["inliers"] == r0["inliers"]
            assert np.array_equal(r1["outside"], r0["outside"])
