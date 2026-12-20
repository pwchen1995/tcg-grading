"""合成卡片照片：已知邊框寬度，加上透視、旋轉、模糊、雜訊、JPEG 壓縮。

用途：驗證量測流程的精度。真值是像素量化後的邊框寬度（精確已知）。
"""
import cv2
import numpy as np

TEX_PPM = 40  # 卡片貼圖解析度
W_MM, H_MM = 63.0, 88.0

FRONT = {"border": (0.93, 0.80, 0.20), "kind": "front"}  # 黃框
BACK = {"border": (0.12, 0.25, 0.62), "kind": "back"}    # 藍框


def make_texture(widths, style, rng):
    """widths = (left, right, top, bottom) mm。回傳 RGB 貼圖、alpha、量化後的真值。"""
    W, H = int(W_MM * TEX_PPM), int(H_MM * TEX_PPM)
    px = {k: int(round(v * TEX_PPM)) for k, v in zip(("l", "r", "t", "b"), widths)}
    tex = np.empty((H, W, 3), np.float32)
    tex[:] = style["border"]
    # 卡框內：低頻彩色圖案（模擬插圖），外圈有一條深色細框
    inner = rng.random((H // 64 + 2, W // 64 + 2, 3)).astype(np.float32)
    inner = cv2.resize(inner, (W, H), interpolation=cv2.INTER_CUBIC)
    if style["kind"] == "back":
        inner = 0.35 * inner + np.array([0.25, 0.45, 0.85], np.float32) * 0.65
    y0, y1, x0, x1 = px["t"], H - px["b"], px["l"], W - px["r"]
    tex[y0:y1, x0:x1] = np.clip(inner[y0:y1, x0:x1], 0, 1)
    # 干擾：插圖裡有和邊框同色的區塊，貼著印刷框（測試穩健擬合）
    for _ in range(6):
        cx = int(rng.uniform(x0, x1)); cy = rng.choice([y0 + 30, y1 - 30])
        cv2.circle(tex, (cx, int(cy)), int(rng.uniform(40, 120)), style["border"], -1)
        tex[:y0], tex[y1:], tex[:, :x0], tex[:, x1:] = style["border"], style["border"], style["border"], style["border"]
    if style["kind"] == "front":
        t = int(0.25 * TEX_PPM)
        tex[y0:y1, x0:x0 + t] *= 0.5
        tex[y0:y1, x1 - t:x1] *= 0.5
        tex[y0:y0 + t, x0:x1] *= 0.5
        tex[y1 - t:y1, x0:x1] *= 0.5
    alpha = np.zeros((H, W), np.uint8)
    rr = int(3.0 * TEX_PPM)
    cv2.rectangle(alpha, (rr, 0), (W - 1 - rr, H - 1), 255, -1)
    cv2.rectangle(alpha, (0, rr), (W - 1, H - 1 - rr), 255, -1)
    for cx, cy in ((rr, rr), (W - 1 - rr, rr), (rr, H - 1 - rr), (W - 1 - rr, H - 1 - rr)):
        cv2.circle(alpha, (cx, cy), rr, 255, -1)
    truth = {k: v / TEX_PPM for k, v in px.items()}
    return tex, alpha.astype(np.float32) / 255, truth


def background(kind, scene, ppm, rng):
    """背景貼圖（RGB 0–1）。"wood"：淺色木紋 + 邊界清楚的陰影；"holes"：深色、有比較亮的圓洞。"""
    Hs, Ws = scene
    if kind == "wood":
        grain = cv2.resize(rng.random((Hs // 6, 8)).astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_CUBIC)
        bg = np.array([0.80, 0.68, 0.52], np.float32) * (0.85 + 0.25 * grain[..., None])
        shadow = np.zeros((Hs, Ws), np.float32)
        for _ in range(2):  # 兩塊陰影，蓋過卡片的一部分邊緣
            c = (int(rng.uniform(0.2, 0.8) * Ws), int(rng.uniform(0.2, 0.8) * Hs))
            cv2.circle(shadow, c, int(0.3 * Ws), 1.0, -1)
        return bg * (1 - 0.45 * cv2.GaussianBlur(shadow, (0, 0), 6))[..., None]
    if kind == "holes":
        bg = np.full((Hs, Ws, 3), 0.06, np.float32)
        step, r = int(22 * ppm), int(4 * ppm)
        for y in range(step // 3, Hs, step):
            for x in range(step // 3, Ws, step):
                cv2.circle(bg, (x, y), r, (0.45, 0.42, 0.36), -1)
        return bg
    raise ValueError(kind)


def contact_shadow(bg, alpha, corners, shift_mm, depth=0.6, soft_mm=0.2):
    """卡片平放在桌面上，貼著卡片邊的陰影：把卡片的形狀往 shift_mm = (往右, 往下) mm 平移，蓋到的桌面變暗 depth。

    陰影帶的寬度 = 平移量（(0, 1) 是下邊一條 1 mm 的帶子，(1, 1) 是右邊和下邊各一條）；
    soft_mm = 陰影外圈的模糊（高斯 σ，mm）。回傳變暗後的背景（卡片本身之後由 render 蓋上去）。
    """
    Hs, Ws = bg.shape[:2]
    H, W = alpha.shape
    c = np.asarray(corners, np.float64)
    ppm = np.linalg.norm(c[1] - c[0]) / W_MM
    step = (c[1] - c[0]) / W_MM * shift_mm[0] + (c[3] - c[0]) / H_MM * shift_mm[1]   # 平移量（影像 px）
    src = np.array([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, H - 0.5], [-0.5, H - 0.5]], np.float32)
    M = cv2.getPerspectiveTransform(src, (c + step).astype(np.float32))
    sh = cv2.warpPerspective(alpha, M, (Ws, Hs), flags=cv2.INTER_LINEAR)
    if soft_mm > 0:
        sh = cv2.GaussianBlur(sh, (0, 0), soft_mm * ppm)
    return bg * (1 - depth * sh)[..., None]


def tilted_corners(scene, ppm, tilt_deg, axis_deg=0.0, rot_deg=0.0, f35=25.0, pp=(0.0, 0.0)):
    """針孔相機看一張傾斜的卡片，回傳四個角（TL, TR, BR, BL）的像素位置。

    卡片中心在光軸上、距離 = 焦距 ÷ ppm（中心的解析度是 ppm）。卡片繞著卡面上的一條軸傾斜 tilt_deg，
    axis_deg = 0 是水平軸（上下邊一遠一近），90 是垂直軸。rot_deg 是卡片在畫面裡的旋轉。
    pp = 鏡頭光軸偏離畫面中心多少 px（卡片還是在畫面中間）：iPhone 近拍是超廣角鏡頭的照片裁切出來的，裁的不是正中間。
    """
    Hs, Ws = scene
    f = f35 / 43.2666 * np.hypot(Ws, Hs)
    t, a, r = np.deg2rad([tilt_deg, axis_deg, rot_deg])
    k = np.array([np.cos(a), np.sin(a), 0.0])                   # 傾斜軸
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K     # Rodrigues
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    pts = np.array([[-W_MM, -H_MM, 0], [W_MM, -H_MM, 0], [W_MM, H_MM, 0], [-W_MM, H_MM, 0]]) / 2
    P = pts @ (R @ Rz).T + np.array([-pp[0] / ppm, -pp[1] / ppm, f / ppm])
    return f * P[:, :2] / P[:, 2:] + np.array([(Ws - 1) / 2, (Hs - 1) / 2]) + pp


def _bend(img, c, half_w, half_h, bow_px):
    """把卡片左右兩邊在中段往外推 bow_px（負 = 往內），上下兩端不動：模擬彎曲的卡片。卡片要大致是直的。"""
    Hs, Ws = img.shape[:2]
    y, x = np.mgrid[:Hs, :Ws].astype(np.float32)
    v2 = np.clip(((y - c[1]) / half_h) ** 2, 0, 1)
    src_x = c[0] + (x - c[0]) / (1 + bow_px / half_w * (1 - v2))
    return cv2.remap(img, src_x.astype(np.float32), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def render(tex, alpha, rng, scene=(8064, 6048), ppm=60.0, rot_deg=3.0, persp=0.02,
           blur=1.2, noise=0.01, jpeg=92, shading=0.0, bg=None, corners=None, bow_mm=0.0):
    """bg：背景貼圖（預設是深色 0.05）。corners：直接指定四個角（不用 rot_deg、persp）。
    bow_mm：左右兩邊在中段往外彎多少 mm。"""
    Hs, Ws = scene
    W, H = tex.shape[1], tex.shape[0]
    # 卡片四角在場景中的位置：旋轉 + 透視擾動
    c = np.array([Ws / 2, Hs / 2]) + rng.normal(0, 100, 2)
    half = np.array([[-W_MM, -H_MM], [W_MM, -H_MM], [W_MM, H_MM], [-W_MM, H_MM]]) / 2 * ppm
    a = np.deg2rad(rot_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = half @ R.T + c + rng.normal(0, persp * W_MM * ppm, (4, 2))
    if corners is not None:
        dst, c = np.asarray(corners, float), np.mean(corners, 0)
    # 貼圖像素 i 的中心在 i，卡片外緣在 -0.5 和 W-0.5
    src = np.array([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, H - 0.5], [-0.5, H - 0.5]])
    M = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    card = cv2.warpPerspective(tex, M, (Ws, Hs), flags=cv2.INTER_AREA if ppm < TEX_PPM else cv2.INTER_LINEAR)
    al = cv2.warpPerspective(alpha, M, (Ws, Hs), flags=cv2.INTER_LINEAR)[..., None]
    if bg is None:
        bg = np.full((Hs, Ws, 3), 0.05, np.float32)
    img = card * al + bg * (1 - al)
    if bow_mm:
        img = _bend(img, c, W_MM * ppm / 2, H_MM * ppm / 2, bow_mm * ppm)
    # 光線不均：一側比另一側暗 shading
    gx = np.linspace(1 - shading, 1, Ws, dtype=np.float32)[None, :, None]
    img = img * gx
    img = cv2.GaussianBlur(img, (0, 0), blur)
    img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg])
    out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out.astype(np.float32) / 255


def ratios(t):
    lr = max(t["l"], t["r"]) / (t["l"] + t["r"]) * 100
    tb = max(t["t"], t["b"]) / (t["t"] + t["b"]) * 100
    return lr, tb


def add_sparkle(tex, truth, rng, cover=0.10, specks=2500):
    """在邊框上加全像箔的閃點：cover 比例的貼圖像素隨機變亮（帶一點顏色），再加 specks 顆 0.08–0.3 mm 的白點（約每 mm² 3 顆）。"""
    H, W = tex.shape[:2]
    border = np.ones((H, W), bool)
    border[int(truth["t"] * TEX_PPM):H - int(truth["b"] * TEX_PPM), int(truth["l"] * TEX_PPM):W - int(truth["r"] * TEX_PPM)] = False
    hit = border & (rng.random((H, W)) < cover)
    out = tex.copy()
    out[hit] += rng.uniform(0.2, 0.6, (int(hit.sum()), 1)).astype(np.float32) * rng.uniform(0.6, 1.0, (int(hit.sum()), 3)).astype(np.float32)
    ys, xs = np.nonzero(border)
    for i in rng.choice(len(ys), specks, replace=False):
        cv2.circle(out, (int(xs[i]), int(ys[i])), int(rng.uniform(1.5, 6)), (1.0, 1.0, 1.0), -1)
    return np.clip(out, 0, 1)


def add_shadow(tex, depth=0.5, ramp_mm=6.0, angle_deg=30.0):
    """卡面上的陰影：(1) 左邊框由外到內 ramp_mm 逐漸變亮（外緣暗 depth）；(2) 一條邊界清楚的斜向陰影蓋住右下半張。"""
    H, W = tex.shape[:2]
    y, x = np.mgrid[:H, :W].astype(np.float32)
    ramp = 1 - depth * np.clip(1 - x / (ramp_mm * TEX_PPM), 0, 1)
    a = np.deg2rad(angle_deg)
    d = (x - W / 2) * np.cos(a) + (y - H / 2) * np.sin(a)             # 到斜線的距離（貼圖像素）
    hard = 1 - depth / (1 + np.exp(np.clip(-d / (0.05 * TEX_PPM), -50, 50)))   # 邊界寬約 0.1 mm
    return tex * (ramp * hard)[..., None]


def add_veil(tex, cx_mm, cy_mm, sigma_mm=6.0, amount=0.45, tint=(0.95, 0.95, 0.97)):
    """一片平滑的白霧反光（沒有顆粒）：以 (cx_mm, cy_mm) 為中心、高斯寬 sigma_mm，往 tint 混 amount。亮度升高、彩度下降。"""
    H, W = tex.shape[:2]
    y, x = np.mgrid[:H, :W].astype(np.float32) / TEX_PPM
    a = amount * np.exp(-((x - cx_mm) ** 2 + (y - cy_mm) ** 2) / (2 * sigma_mm ** 2))[..., None]
    return tex * (1 - a) + np.array(tint, np.float32) * a


def add_band(tex, x0_mm, y0_mm, x1_mm, y1_mm, gain=1.08, soft_mm=0.3):
    """一塊邊界柔和的亮斑（光線不均）：矩形 (x0, y0)–(x1, y1) mm 內亮度乘 gain，邊緣高斯模糊 soft_mm。"""
    H, W = tex.shape[:2]
    m = np.zeros((H, W), np.float32)
    cv2.rectangle(m, (int(x0_mm * TEX_PPM), int(y0_mm * TEX_PPM)), (int(x1_mm * TEX_PPM), int(y1_mm * TEX_PPM)), 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), soft_mm * TEX_PPM)[..., None]
    return np.clip(tex * (1 + (gain - 1) * m), 0, 1)


def add_glitter(tex, x0_mm, y0_mm, x1_mm, y1_mm, rng, per_mm2=3.0, size_mm=(0.08, 0.2)):
    """反光顆粒：矩形範圍內每 mm² 約 per_mm2 顆白色小亮點。"""
    n = int(per_mm2 * (x1_mm - x0_mm) * (y1_mm - y0_mm))
    out = tex.copy()
    for _ in range(n):
        x, y = rng.uniform(x0_mm, x1_mm), rng.uniform(y0_mm, y1_mm)
        cv2.circle(out, (int(x * TEX_PPM), int(y * TEX_PPM)), max(1, int(rng.uniform(*size_mm) * TEX_PPM / 2)), (0.95, 0.95, 0.95), -1)
    return out
