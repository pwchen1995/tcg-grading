"""掃光（tcg_grader/sweep.py）的測試 + 一個小的物理模擬器。執行：python -m pytest -q tests/test_sweep.py

模擬器：有光澤的平面卡片，表面高度場（凹痕 = 高斯形的坑，刮痕 = 細溝，再加上卡面本身的細顆粒），
平行光 + GGX 反光，針孔相機在卡片正上方。每一格把光轉一個角度，讓亮斑掃過卡面。全部固定亂數種子。
out/build/sweep/REPORT.md 裡的模擬數字就是用這個模擬器跑出來的。
"""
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
    """整條流程：12 格相機畫面 + 參考照片 → 邊框上的刮痕是傷痕候選；圓凹點列在「分不出來」；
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
    assert q["frames_used"] == 12 and q["alignment_residual_px"] < 0.5 and q["swept_fraction"] > 0.9
    assert all(v > 0.9 for v in q["border_checkable"].values())
    cands, stains = res["candidates"], res["stains"]
    assert hit(cands[:3], 30.0, 1.5, 1.0), "邊框上的刮痕要在傷痕候選前 3 名"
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
    assert j["swept_share"] > 0.9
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
    assert hit(j["candidates"][:3], 30.0, 1.5, 1.0), "邊框上的刮痕照樣要找到"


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

    def fake_frames(path, max_frames=64):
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
