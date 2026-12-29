"""找出卡片，並用次像素精度擬合卡片四邊。任何背景、直放或橫放都可以。

座標約定：卡片座標以 mm 為單位，左上角 (0,0)，右下角 (63,88)。

流程：
1. 粗定位候選：Apple Vision 前景遮罩的輪廓（不補邊、補邊各一次）、Apple Vision 矩形、Otsu（亮卡片暗背景）。
   遮罩不是卡片的形狀（卡片放在書、盒子上）時，在每個 Vision 矩形附近裁下來再做一次遮罩。
2. 每個候選做次像素擬合：Lab 顏色投影到「卡內 − 卡外」方向，找階梯位置。
   每邊擬合「直線 + 彎曲量」，直線取通過兩個角的弦，所以四個角是卡片真正的角。
3. 防呆：擬合結果的任何一邊如果比「卡片剪影」（卡片形狀的前景遮罩；沒有 Vision 時是 Otsu 的輪廓）往內超過 1 mm，
   代表那一邊落在印刷框上：移到剪影的位置，用小的搜尋半徑再擬合一次。
4. 合格的候選（四邊都找到、比例像 63:88）裡取最外面的一個：印刷框一定在外緣裡面。
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter

from . import vision

CARD_W_MM = 63.0
CARD_H_MM = 88.0
CORNER_R_MM = 3.0         # 圓角的名義半徑（合成卡片用 3.0；真實照片量到 2.5–3.05，見 corner_curve）
SIDES = ("top", "right", "bottom", "left")
MM_CORNERS = np.array([[0, 0], [CARD_W_MM, 0], [CARD_W_MM, CARD_H_MM], [0, CARD_H_MM]], np.float64)
# 圓角：名義圓心 (x, y) mm 和第一條射線的方向（度，x 向右、y 向下）
_ARC = {"TL": (CORNER_R_MM, CORNER_R_MM, 180), "TR": (CARD_W_MM - CORNER_R_MM, CORNER_R_MM, 270),
        "BR": (CARD_W_MM - CORNER_R_MM, CARD_H_MM - CORNER_R_MM, 0), "BL": (CORNER_R_MM, CARD_H_MM - CORNER_R_MM, 90)}
_ZH = {"top": "上", "right": "右", "bottom": "下", "left": "左"}

DEFAULT_F35 = 25.0        # 沒有 EXIF 時假設的等效焦距（iPhone 主鏡頭 24–26 mm）
DIAG35 = 43.2666          # 35 mm 底片對角線
REFINE_MM = (1.5, 0.6, 0.4)  # 次像素擬合三輪的搜尋半徑：第一輪要蓋住粗定位誤差 + 卡片彎曲（真實照片最大 0.6 mm）
EDGE_MARGIN_MM = 4.5      # 每邊離角 4.5 mm 以內不用（圓角半徑 3 mm + 餘量）
MAX_BOW_MM = 1.2          # 彎曲量上限：超過就不當成彎曲，當成找錯
REF_WIN = 15              # 參考顏色沿邊做 15 個剖面的移動中位數（陰影會沿邊改變顏色）
MIN_EDGE_DE = 4.0         # 卡內和卡外的色差低於這個值：這個剖面不用
MIN_STEP = 0.25           # 階梯高度至少是「卡內−卡外」色差的 1/4
CURVE_BAND_MM = 0.15      # edge_curve 只用離擬合曲線這麼近的點，其他位置用曲線補
MIN_FOUND = 0.4           # 每邊至少 40% 的剖面找到邊界才算找到這一邊
MAX_ASPECT_ERR = 0.06     # 修正傾斜後寬高比和 63:88 差超過 6%：不是卡片
INSIDE_MM = (1.0, 8.0)     # 防呆：擬合的邊比剪影往內 1–8 mm 才處理（粗定位誤差 < 1 mm；邊框最寬約 7 mm）
ASPECT_GAIN = 0.01        # 防呆：往外移以後寬高比誤差不能變差超過 1 個百分點（五張真實照片的誤差 ≤ 0.5%）
ASPECT_OK = 0.006         # 寬高比和 63:88 差 0.6% 以內是正常的：5 張真實照片加裁切、陰影共 47 次抓對的，最大 0.56%
ASPECT_BAD = 0.02         # 超過 2%：有一邊量到的不是外緣（locate 的 aspect 提醒）；鬆的直線（_loose_lines）找到的也要在這以內才收
ASPECT_LOW = 0.008        # 超過 0.8% 可信度「低」：陰影邊界壓在卡片邊內 0.3–1.0 mm、外緣因此偏 0.30–1.01 mm 的 5 次是
                          # 0.59%、0.90%、0.91%、1.00%、2.08%（最小的那一次 0.59% 抓不到）
BOW_WARN_MM = 0.25        # 邊偏離直線超過 0.25 mm 就提醒：把彎的邊當直線量，0.5 mm 會讓置中差 1.0 個百分點（合成照片實測）
BIGGER = 1.01             # 另一個候選的面積大 1% 以上才換過去（一邊落在印刷框上至少差 1.3 mm = 面積 1.5%）
RING_GAP_MM = 0.5         # 兩個候選的同一邊差 0.5 mm 以上才比線內的顏色（面積差 1% 大約是長邊移 0.6 mm）
RING_SAME_MM = 0.2        # 差不到 0.2 mm 的邊當成同一條：這幾邊線內的顏色就是這張卡的邊框色
RING_DEPTH_MM = (0.2, 0.7)  # 線內 0.2–0.7 mm 取顏色（避開邊界本身的模糊；邊框最窄約 1.2 mm）
RING_DE = 25.0            # 和邊框色差 25 以上（L 只算一半，光照不均主要改變 L）算「不是邊框」。實測：卡片外面多一圈舊背景的
                          # 那張測試圖，黃邊框各邊互差 < 8；壓在背景上的那兩邊差 60 以上
PP_SLACK = 0.22           # 鏡頭光軸在照片上的位置可能偏離照片中心多少（焦距的比例）。iPhone 近拍是超廣角鏡頭拍、再對齊成主鏡頭的畫面，
                          # 畫面中心不在鏡頭光軸上：5 張有 EXIF 的真實照片（都是 2.22 mm 鏡頭，距離 88–97 mm）外緣都量對了（±0.05 mm），
                          # 寬高比卻差 −0.46%、+0.02%、−0.13%、−0.75%、−2.16%；用兩張新照片解出同一個鏡頭間距 19.9 mm，
                          # 另外三張的誤差變成 +0.33%、−0.11%、+0.04%。19.9 mm ÷ 90 mm = 0.22。
                          # 寬高比因此多出來的誤差 ≤ 這個比例 × sin(傾斜角)（5 張實測需要 0.005–0.196 倍，見 _pp_explained）
                          # 只用在 EXIF 說是超廣角微距的照片（見 ultra_wide）：主鏡頭拍的照片沒有實測過
STEP2_MAX = 0.25          # 外緣內外 0.4–2.3 mm 有沒有「第二個邊界」（陰影的另一邊、印刷框）：強度 ÷ 外緣本身的強度。
                          # 四邊都低於這個值，才把寬高比誤差算給鏡頭光軸。真實背面照片 4 張最大 0.17；合成貼邊陰影裡外緣量錯的 0.41 以上；
                          # 窄邊框的正面（印刷框離外緣 < 2.3 mm）是 0.31–0.63：這時不算給鏡頭光軸，維持原本的寬高比檢查
SHADOW_MM = 2.5           # 貼邊陰影：擬合到的邊界往卡內最多找 2.5 mm（平放的卡片旁邊的陰影帶 0.5–2 mm）
SHADOW_MIN_MM = 0.3       # 陰影帶至少 0.3 mm 寬才處理
SHADOW_DL = 4.0           # 陰影 = 比桌面暗 4 L* 以上……
SHADOW_DC = 8.0           # ……而且顏色只是「桌面變暗」：色度和桌面等比例變暗後差不到 8。真實照片裡同一個桌面的亮處和暗處
                          # 差 0.5–3.3（5 張）；比背景暗的藍色邊框和「背景變暗」最少差 12.7（pikachu_back 左邊）
SHADOW_OPP = 0.25         # 對面那一邊有 25% 以上的位置邊框本身就「像陰影」：分不出陰影和邊框，不處理。7 張真實照片裡
                          # 有邊框的 6 張每一邊都是 0%；滿版圖案的 pikachu_front 是 95%、16%、51%、12%（咖啡色圖案配淺褐色桌面）
CROP_MARGIN = 0.1         # 遮罩不是卡片形狀時，在 Vision 矩形四周多裁長邊的 10%（約 9 mm）再做遮罩：要蓋住矩形本身的誤差
                          # （4 張真實照片的卡片矩形比卡片外緣大 1.1–3.2 mm）。10% 和 25% 在這 4 張的卡片矩形上結果一樣
SHADOW_HUE_DEG = 20.0     # 陰影後面的顏色和對面邊框的色相差 20 度以內才算同一個邊框：6 張有邊框的真實照片，
                          # 同一張卡四邊邊框的色相最多差 9.2 度（反光、明暗不同也一樣）


def value_channel(rgb):
    return rgb.max(axis=2)


def _order(pts):
    """排成 TL, TR, BR, BL（順時針），並轉成直式（短邊在上）。

    直放：比較高的那條短邊當上邊。橫放：影像左邊那條短邊當上邊。
    卡片上下顛倒從四邊形看不出來，這裡不判斷。
    """
    pts = np.asarray(pts, np.float64)
    c = pts.mean(0)
    q = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]  # 影像 y 向下：角度遞增 = 順時針
    L = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if L[0] + L[2] > L[1] + L[3]:
        q = np.roll(q, -1, axis=0)                      # 讓 q[0]→q[1] 是短邊
    d = (q[0] + q[1]) / 2 - (q[2] + q[3]) / 2           # 兩條短邊中點的差
    first_is_top = d[1] < 0 if abs(d[1]) >= abs(d[0]) else d[0] < 0
    return q if first_is_top else np.roll(q, -2, axis=0)


def _robust_line(pts, tol):
    """穩健直線擬合。

    1. RANSAC：隨機取兩點，找內點最多的直線（距離 < tol）。
    2. 用內點做最小平方擬合，再用 3 倍 MAD 去掉異常點。
    回傳 (點, 方向, 殘差 RMS, 內點數)。
    """
    rng = np.random.default_rng(0)  # 固定種子：同一張照片每次結果一樣
    keep = None
    for _ in range(300):
        i, j = rng.choice(len(pts), 2, replace=False)
        d = pts[j] - pts[i]
        L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        inl = np.abs(_dot(pts - pts[i], (-d[1], d[0])) / L) < tol
        if keep is None or inl.sum() > keep.sum():
            keep = inl
    for _ in range(3):
        vx, vy, x0, y0 = cv2.fitLine(pts[keep].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        d, p0 = np.array([vx, vy], float), np.array([x0, y0], float)
        res = _dot(pts - p0, (-d[1], d[0]))
        med = np.median(res[keep])
        mad = np.median(np.abs(res[keep] - med)) * 1.4826
        new = np.abs(res - med) < max(3 * mad, 1e-3)
        if new.sum() < 2:
            break
        keep = new
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    return p0, d, rms, int(keep.sum())


def _robust_curve(u, s, tol, max_c2):
    """穩健擬合 s = c0 + c1·u + c2·u²（u 在 −1..1，c2 = 彎曲量）。

    RANSAC（固定種子，隨機取 3 點）→ 內點最小平方 → 3 倍 MAD 去掉異常點。
    回傳 (係數, 內點遮罩, 內點殘差 RMS)。
    """
    rng = np.random.default_rng(0)
    A = np.stack([np.ones_like(u), u, u * u], 1)
    keep = np.ones(len(u), bool)
    best = -1
    for _ in range(300):
        i = np.sort(rng.choice(len(u), 3, replace=False))
        if u[i[1]] - u[i[0]] < 0.2 or u[i[2]] - u[i[1]] < 0.2:
            continue                                    # 三點太近，曲率不可靠
        c = np.linalg.solve(A[i], s[i])
        if abs(c[2]) > max_c2:
            continue
        inl = np.abs(A @ c - s) < tol
        if inl.sum() > best:
            best, keep = inl.sum(), inl
    for _ in range(3):
        c = np.linalg.lstsq(A[keep], s[keep], rcond=None)[0]
        res = s - A @ c
        med = np.median(res[keep])
        mad = np.median(np.abs(res[keep] - med)) * 1.4826
        new = np.abs(res - med) < max(3 * mad, 1e-3)
        if new.sum() < 3:
            break
        keep = new
    return c, keep, float(np.sqrt(np.mean(res[keep] ** 2)))


def _dot(p, v):
    """(N,2) 的點和 2 維向量的內積。不用 @：numpy 2.0 在 macOS 上對大陣列的 matmul 會誤報 RuntimeWarning。"""
    return p[..., 0] * v[0] + p[..., 1] * v[1]


def _intersect(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    t = np.linalg.solve(np.column_stack([d1, -d2]), p2 - p1)
    return p1 + t[0] * d1


def _side_frame(quad, i):
    """第 i 邊的起點、終點、長度、向外的單位法向量（角點順序 TL,TR,BR,BL）。"""
    a, b = quad[i], quad[(i + 1) % 4]
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    return a, b, L, np.array([d[1], -d[0]])


def _quad_ppm(quad):
    L = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    return float(np.mean([L[0] / CARD_W_MM, L[1] / CARD_H_MM, L[2] / CARD_W_MM, L[3] / CARD_H_MM]))


def _area(q):
    return 0.5 * abs((q[2] - q[0])[0] * (q[3] - q[1])[1] - (q[2] - q[0])[1] * (q[3] - q[1])[0])


# ---------------------------------------------------------------- 粗定位

def _contour_quad(cnt):
    """輪廓點 (N,2) → 四邊形（TL, TR, BR, BL）。

    凸包近似成 4 個角；再把每一邊換成「這一邊附近的輪廓點」的穩健直線，
    所以輪廓上多出來的一塊（陰影、背景的洞）不會把邊拉歪。
    """
    cnt = np.asarray(cnt, np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(cnt)
    quad = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(quad) != 4:
        quad = cv2.boxPoints(cv2.minAreaRect(cnt))
    quad = _order(quad)
    pts = cnt.reshape(-1, 2).astype(np.float64)
    lines = []
    for i in range(4):
        a, b, L, n = _side_frame(quad, i)
        t = _dot(pts - a, b - a) / L**2
        near = (t > 0.1) & (t < 0.9) & (np.abs(_dot(pts - a, n)) < 0.04 * L)
        if near.sum() < 20:
            lines.append((a, (b - a) / L))
            continue
        p0, d, _, _ = _robust_line(pts[near], tol=0.004 * L)
        lines.append((p0, d))
    return _order([_intersect(lines[i - 1], lines[i]) for i in range(4)])


def coarse_quad(v):
    """在縮小的影像上找卡片輪廓，回傳原圖座標的 4 個角（TL, TR, BR, BL）。只適用亮卡片、暗背景。"""
    h, w = v.shape
    s = 1200.0 / max(h, w)
    small = cv2.resize(v, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    u8 = cv2.GaussianBlur((small * 255).astype(np.uint8), (5, 5), 0)
    _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError("找不到卡片")
    return _contour_quad(max(cnts, key=cv2.contourArea)) / s


def _mask_quad(det):
    """Vision 前景遮罩最大的一塊 → 四邊形。沒有遮罩回傳 None。"""
    if det["mask"] is None:
        return None
    cnts, _ = cv2.findContours((det["mask"] > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    return _contour_quad(max(cnts, key=cv2.contourArea)) / det["scale"] + det["offset"]


def _card_shaped(q, f_px, shape):
    """四邊形修正傾斜後的寬高比和 63:88 差不到 MAX_ASPECT_ERR（和擬合結果用同一個檢查）。"""
    h, w = shape[:2]
    return abs(pose(q, f_px, (w - 1) / 2, (h - 1) / 2)[1]) < MAX_ASPECT_ERR


def _crop_masks(rgb, rects):
    """在每個 Vision 矩形四周多留 CROP_MARGIN 裁下來，再做一次前景遮罩：卡片放在書、盒子上時，整張照片的遮罩是那個東西，
    只看卡片附近，遮罩就是卡片本身。回傳原圖座標的四邊形 [...]。"""
    h, w = rgb.shape[:2]
    out = []
    for r in rects:
        m = CROP_MARGIN * np.ptp(r, axis=0).max()
        x0, y0 = np.maximum(0, np.floor(r.min(0) - m)).astype(int)
        x1, y1 = np.minimum((w, h), np.ceil(r.max(0) + m)).astype(int)
        q = _mask_quad(vision.detect(rgb[y0:y1, x0:x1]))
        if q is not None:
            out.append(q + (x0, y0))
    return out


def _candidates(rgb, f_px):
    """回傳 (粗定位候選 [(方法, 四邊形)], 卡片剪影的四邊形 [...])。

    候選：前景遮罩（不補邊、補邊各一次，見 vision.PAD）、Vision 矩形（大的在前）、Otsu。
    剪影 = 卡片形狀（_card_shaped）的前景遮罩四邊形；沒有 Vision 時用 Otsu 的。剪影只用來防呆（外緣不會比剪影小一圈）。
    前景遮罩不是卡片的形狀（卡片放在書、盒子上，遮罩是那個東西）：在每個 Vision 矩形附近重做遮罩（_crop_masks），
    是卡片形狀的放在候選最前面、當剪影。
    """
    h, w = rgb.shape[:2]
    det, padded = vision.detect(rgb), vision.detect(rgb, vision.PAD)
    out = [("vision_mask", _mask_quad(d)) for d in (det, padded)]
    if not any(q is not None and _card_shaped(q, f_px, rgb.shape) for _, q in out):
        out = [("vision_mask", q) for q in _crop_masks(rgb, [_order(r) for r in det["rects"]])] + out
    out += [("vision_rect", q) for q in sorted((_order(r) for r in det["rects"]), key=_area, reverse=True)]
    try:
        out.append(("otsu", coarse_quad(value_channel(rgb))))
    except ValueError:
        pass
    keep = []
    for method, q in out:
        if q is None:
            continue
        L = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
        if _area(q) >= 0.03 * h * w and 0.5 < (L[0] + L[2]) / (L[1] + L[3]) < 0.95:
            keep.append((method, q))
    masks = [q for m, q in keep if m == "vision_mask"]
    return keep, [q for q in masks or [q for m, q in keep if m == "otsu"] if _card_shaped(q, f_px, rgb.shape)]


# ---------------------------------------------------------------- 次像素擬合

def _sample_lab(rgb, x, y):
    """在原圖的 (x, y) 取樣（雙線性），回傳 (Lab, 是否在畫面內)。只裁出需要的區域再取樣。"""
    h, w = rgb.shape[:2]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    x0, x1 = int(np.clip(np.floor(x.min()), 0, w - 2)), int(np.clip(np.ceil(x.max()) + 1, 2, w))
    y0, y1 = int(np.clip(np.floor(y.min()), 0, h - 2)), int(np.clip(np.ceil(y.max()) + 1, 2, h))
    crop = rgb[y0:y1, x0:x1]
    arr = np.stack([map_coordinates(crop[..., c], [y - y0, x - x0], order=1, mode="nearest")
                    for c in range(3)], -1).astype(np.float32)
    return cv2.cvtColor(arr.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(arr.shape), inside


def _step_edge(lab, inside, sh, ref_win):
    """lab 的每一列是一條由卡內到卡外的剖面（間隔 0.5 px）。找每條剖面的邊界。

    剖面 = Lab 顏色投影到「卡內 − 卡外」方向並正規化（卡內 ≈ 1，卡外 ≈ 0），所以卡片和背景是什麼顏色都可以。
    卡內、卡外參考色取剖面兩端各 1/4，再沿邊做 ref_win 條剖面的移動中位數。
    邊界點：先用階梯匹配濾波（半寬 sh 個樣本）找最像「卡內→卡外」的位置，
    再在附近取未平滑梯度的最大值，用拋物線內插到次像素。
    回傳 (邊界位置（樣本索引，可以有小數）, 這條剖面能不能用, 模糊寬度 px, 卡內外色差 ΔE)。
    """
    m = max(4, lab.shape[1] // 4)
    c_in = median_filter(np.median(lab[:, :m], 1), size=(ref_win, 1), mode="nearest")
    c_out = median_filter(np.median(lab[:, -m:], 1), size=(ref_win, 1), mode="nearest")
    de = np.linalg.norm(c_in - c_out, axis=1)
    u = (c_in - c_out) / (de[:, None] + 1e-9)
    prof = ((lab - c_out[:, None]) * u[:, None]).sum(-1) / (de[:, None] + 1e-9)
    g = -np.diff(prof, axis=1)                                  # 未平滑的梯度
    cs = np.cumsum(np.pad(prof, ((0, 0), (1, 0))), axis=1)
    step = (cs[:, sh:-sh] - cs[:, :-2 * sh]) - (cs[:, 2 * sh:] - cs[:, sh:-sh])
    if step.shape[1] == 0:                                      # 第 14 輪 L-5：照片太小，剖面比階梯濾波還短：這一條邊當成找不到（locate 最後丟 NOT_FOUND_TEXT）
        return np.zeros(len(lab)), np.zeros(len(lab), bool), np.zeros(len(lab)), de
    j = step.argmax(1) + sh - 1                                 # g 的索引
    ok = ((step.max(1) / sh > MIN_STEP) & (j >= sh + 1) & (j <= g.shape[1] - sh - 2)
          & (de > MIN_EDGE_DE) & inside.all(1))
    jj = np.clip(j, sh + 1, g.shape[1] - sh - 2)
    r = np.arange(len(jj))
    k = jj - sh + np.stack([g[r, jj + q] for q in range(-sh, sh + 1)], 1).argmax(1)
    y0, y1, y2 = g[r, k - 1], g[r, k], g[r, k + 1]
    sub = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12)
    return k + 0.5 + np.clip(sub, -1, 1), ok, 1.0 / (y1 / 0.5 + 1e-9), de   # 差分位於兩個樣本的中點


def _edge_points(rgb, quad, i, ts, radius, centre):
    """第 i 邊：在 ts 位置取法向剖面（中心 = 邊線 + centre px，±radius px，0.5 px 間隔），回傳每個剖面的邊界位置。"""
    a, b, L, n = _side_frame(quad, i)
    offs = np.arange(-radius, radius, 0.5)
    base = a + ts[:, None] * (b - a) + centre[:, None] * n
    xy = base[:, None, :] + offs[None, :, None] * n
    lab, inside = _sample_lab(rgb, xy[..., 0], xy[..., 1])
    sh = max(4, int(round(0.2 * L / (CARD_W_MM if i % 2 == 0 else CARD_H_MM))))  # 0.1 mm，單位：0.5 px 樣本
    pos, ok, width, de = _step_edge(lab, inside, sh, REF_WIN)
    return {"ok": ok, "s": centre + offs[0] + pos * 0.5, "width_px": width, "de": de}


def _edge_ts(i):
    m = EDGE_MARGIN_MM / (CARD_W_MM if i % 2 == 0 else CARD_H_MM)
    return np.linspace(m, 1 - m, 240)


def fit_outer_edges(rgb, quad, radii_mm=REFINE_MM, lost=()):
    """次像素擬合四邊。回傳 (四個角, 每邊統計, 每邊的邊界點)；有一邊完全找不到時回傳 None。

    每邊擬合 s(u) = c0 + c1·u + c2·u²（s = 離邊線的距離，u = −1..1 是沿邊位置，±1 是兩個角）。
    邊線取 u = ±1 兩端的弦，所以四個角是卡片真正的角；卡片彎曲時中段偏離弦 c2·(u²−1)。
    lost = 照片裡找不到切邊的邊（printmatch）：照 quad 的線放著、不擬合，統計標 lost。
    """
    bow = [np.zeros(240) for _ in range(4)]
    # 卡片比照片長邊的兩倍還長：一定找錯了（第 14b 輪）。橫著的候選換上剪影的邊（_pushed_out）以後，相鄰的兩邊快要平行，交點跑到幾百萬像素外；
    # 照那個大小取樣，合成照片那一張（4,692,548 px/mm，半徑二百八十萬像素）算不完、吃光記憶體。整張卡都在照片裡，真的外緣不會超過 1 倍；
    # 十四次真的掃描，裡面有三張照片也有跑掉的候選（8.7、14、11,549 倍），以前是算完才被擋掉：
    # 最大的那一張記憶體最多用到 28 GB、46 秒，現在 1.1 GB、15 秒，量到的外緣一模一樣
    runaway = lambda q: not _quad_ppm(q) * CARD_H_MM < 2 * max(rgb.shape[:2])
    for radius_mm in radii_mm:
        if runaway(quad):
            return None
        ppm = _quad_ppm(quad)
        lines, stats, points = [], {}, {}
        for i, side in enumerate(SIDES):
            a, b, L, n = _side_frame(quad, i)
            ts = _edge_ts(i)
            u = 2 * ts - 1
            if side in lost:
                on = a + ts[:, None] * (b - a)
                lines.append((a, (b - a) / L))
                stats[side] = {"lost": True, "rms_px": 0.0, "inliers": 0, "n": len(ts), "n_found": 0, "found": 0.0,
                               "edge_width_px": 0.1 * ppm, "contrast": 0.0, "bow_px": 0.0}
                points[side] = (on, on, np.zeros(len(ts), bool))
                continue
            e = _edge_points(rgb, quad, i, ts, radius_mm * ppm, bow[i])
            ok = e["ok"]
            if ok.sum() < 0.1 * len(ts):
                return None
            c, keep, rms = _robust_curve(u[ok], e["s"][ok], tol=1.5, max_c2=MAX_BOW_MM * ppm)
            bow[i] = c[2] * (u * u - 1)
            pa, pb = a + (c[0] - c[1] + c[2]) * n, b + (c[0] + c[1] + c[2]) * n
            lines.append((pa, (pb - pa) / np.linalg.norm(pb - pa)))
            fitted = c[0] + c[1] * u + c[2] * u * u
            stats[side] = {"rms_px": rms, "inliers": int(keep.sum()), "n": len(ts), "n_found": int(ok.sum()),
                           "found": float(keep.sum() / len(ts)),       # 找到清楚邊界的比例
                           "edge_width_px": float(np.median(e["width_px"][ok])),
                           "contrast": float(np.median(e["de"])),      # Lab ΔE（卡內 − 卡外）
                           "bow_px": float(-c[2])}                     # 中段比兩端往外多少 px（負 = 往內）
            points[side] = (a + ts[:, None] * (b - a) + e["s"][:, None] * n,
                            a + ts[:, None] * (b - a) + fitted[:, None] * n, ok)
        quad = np.array([_intersect(lines[i - 1], lines[i]) for i in range(4)])
    return None if runaway(quad) else (quad, stats, points)


def _shadow_band(rgb, quad, i, fitted):
    """第 i 邊：擬合到的邊界（fitted，影像 px）裡面是不是先有一條「桌面的陰影」，卡片真正的邊還在更裡面？

    卡片平放時旁邊常有一條貼邊的陰影。陰影只是桌面變暗：比桌面暗，色度（a*, b*）跟著亮度等比例縮小。
    從擬合到的邊界往卡內看，「像陰影」的那一段結束的地方就是卡片的邊。回傳 dict：
      start   邊界裡面 0.15–0.45 mm「像陰影」的剖面比例（深灰、黑色邊框配比較亮的桌面時，邊框本身也像陰影）
      border  邊界裡面 0.3–1.0 mm 的顏色（Lab 中位數）= 這一邊沒有陰影時的邊框顏色
      band    超過一半的剖面在 SHADOW_MIN_MM–SHADOW_MM 內找到陰影的終點才有：
              {"shift": 兩端各要往內移幾 px, "width_mm": 陰影帶寬度, "behind": 陰影後面 0.2–0.6 mm 的顏色}；否則是 None
    """
    a, b, L, n = _side_frame(quad, i)
    ppm = L / (CARD_W_MM if i % 2 == 0 else CARD_H_MM)
    base = fitted[::3]
    d = np.arange(-1.0 * ppm, (SHADOW_MM + 0.6) * ppm)                  # 往卡內的距離 px（負 = 卡外），每 1 px 一點
    xy = base[:, None, :] - d[None, :, None] * n
    lab, inside = _sample_lab(rgb, xy[..., 0], xy[..., 1])
    lab = median_filter(lab, size=(5, 3, 1), mode="nearest")
    table = np.median(lab[:, d < -0.4 * ppm], axis=1)                   # 桌面的顏色：邊界外 0.4–1.0 mm
    k = (lab[..., 0] + 16) / (table[:, None, 0] + 16)                   # 同一個顏色變暗時 a*、b* 縮小的比例
    like = ((lab[..., 0] < table[:, None, 0] - SHADOW_DL)
            & (np.hypot(lab[..., 1] - k * table[:, None, 1], lab[..., 2] - k * table[:, None, 2]) < SHADOW_DC))
    j0 = int(np.searchsorted(d, 0.15 * ppm))                            # 邊界本身的模糊帶不看
    like = like[:, j0:]
    m = max(2, int(round(0.3 * ppm)))                                   # 連續 0.3 mm 不像陰影才算陰影結束
    cs = np.cumsum(np.pad(~like, ((0, 0), (1, 0))), axis=1)
    ended = (cs[:, m:] - cs[:, :-m]) == m
    start = like[:, :m].all(1) & inside.all(1)
    end = ended.argmax(1) if ended.shape[1] else np.zeros(len(like), int)   # 陰影終點（like 的索引）；照片太小、剖面不夠長 = 沒有找到（第 14 輪 L-5）
    width = np.where(ended.any(1) & start, end + 0.15 * ppm, np.nan)
    ok = (width >= SHADOW_MIN_MM * ppm) & (width <= SHADOW_MM * ppm)
    out = {"start": float(start.mean()), "band": None,
           "border": np.median(lab[:, (d >= 0.3 * ppm) & (d <= 1.0 * ppm)], axis=(0, 1))}
    if ok.mean() >= 0.5:
        t = _dot(base - a, b - a) / L**2
        c1, c0 = np.polyfit(t[ok], width[ok], 1) if np.ptp(t[ok]) > 0.5 else (0.0, np.median(width[ok]))
        cols = np.clip(j0 + end[ok, None] + np.arange(int(0.2 * ppm), int(0.6 * ppm) + 1), 0, lab.shape[1] - 1)
        out["band"] = {"shift": (c0, c0 + c1), "width_mm": float(np.median(width[ok]) / ppm),
                       "behind": np.median(lab[np.nonzero(ok)[0][:, None], cols], axis=(0, 1))}
    return out


def _unshadowed(rgb, quad, points=None):
    """四邊形的每一邊都檢查是不是落在貼邊陰影的外圈（見 _shadow_band）。points = fit_outer_edges 回傳的邊界點；沒給就用直線。

    回傳 (往內移過的四邊形, {邊: 陰影帶寬度 mm})；沒有陰影回傳 (None, {})。一邊要同時符合下面三件事才當成陰影：
    1. 對面那一邊的邊框不像陰影（SHADOW_OPP）：深灰、黑色邊框或滿版深色圖案配比較亮的桌面時，邊框本身就「像陰影」，分不出來，不處理。
    2. 陰影後面的顏色和對面那一邊的邊框是同一個顏色（色相差 < SHADOW_HUE_DEG）：陰影後面要真的是這張卡的邊框。
    3. 陰影是卡片的形狀往一個方向平移出來的：最多貼著相鄰的兩邊。
    """
    found = [_shadow_band(rgb, quad, i, points[SIDES[i]][1] if points else
                          quad[i] + _edge_ts(i)[:, None] * (quad[(i + 1) % 4] - quad[i])) for i in range(4)]

    def same_colour(p, q):
        cp, cq = np.hypot(*p[1:]), np.hypot(*q[1:])
        if min(cp, cq) < SHADOW_DC:                                     # 沒有顏色（灰、白、黑）：兩個都要沒有顏色
            return max(cp, cq) < SHADOW_DC
        return (p[1] * q[1] + p[2] * q[2]) / (cp * cq) > np.cos(np.radians(SHADOW_HUE_DEG))

    hit = [i for i in range(4) if found[i]["band"] is not None and found[i - 2]["start"] < SHADOW_OPP
           and same_colour(found[i]["band"]["behind"], found[i - 2]["border"])]
    if not hit or len(hit) > 2 or (len(hit) == 2 and (hit[1] - hit[0]) % 2 == 0):
        return None, {}
    lines = []
    for i in range(4):
        a, b, L, n = _side_frame(quad, i)
        if i in hit:
            a, b = a - found[i]["band"]["shift"][0] * n, b - found[i]["band"]["shift"][1] * n
        lines.append((a, (b - a) / np.linalg.norm(b - a)))
    return (np.array([_intersect(lines[i - 1], lines[i]) for i in range(4)]),
            {SIDES[i]: found[i]["band"]["width_mm"] for i in hit})


# ---------------------------------------------------------------- 幾何

def homography(quad):
    """影像座標 → 卡片 mm 座標。"""
    dst = np.array([[0, 0], [CARD_W_MM, 0], [CARD_W_MM, CARD_H_MM], [0, CARD_H_MM]], np.float32)
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst)


def to_image(Hinv, x_mm, y_mm):
    """卡片 mm 座標 → 影像座標（向量化）。"""
    x_mm, y_mm = np.asarray(x_mm, np.float64), np.asarray(y_mm, np.float64)
    w = Hinv[2, 0] * x_mm + Hinv[2, 1] * y_mm + Hinv[2, 2]
    return ((Hinv[0, 0] * x_mm + Hinv[0, 1] * y_mm + Hinv[0, 2]) / w,
            (Hinv[1, 0] * x_mm + Hinv[1, 1] * y_mm + Hinv[1, 2]) / w)


def _to_mm(H, pts):
    return np.stack(to_image(H, pts[:, 0], pts[:, 1]), 1)


def _outward(side, mm):
    """(沿邊位置 mm, 往卡外的距離 mm)。"""
    x, y = mm[:, 0], mm[:, 1]
    return {"top": (x, -y), "right": (y, x - CARD_W_MM), "bottom": (x, y - CARD_H_MM), "left": (y, -x)}[side]


def _edge_curve(H, side, pts, fitted, ok, ends):
    """真實外緣離直線多遠（mm，正 = 往卡外），沿邊每 0.5 mm 一點，從一個角（0）到另一個角。

    只用離擬合曲線 CURVE_BAND_MM 以內的邊界點，做中位數 + 高斯平滑；沒有可靠邊界點的位置用擬合曲線補。
    離角 4.5 mm 以內沒有量（圓角）：直線接到圓角起點（離角 CORNER_R_MM）的值 ends = (起點那一端, 終點那一端)，
    這兩個值是圓角量到的（見 _corner_ends），所以邊和圓角接起來沒有落差。
    """
    pos, off = _outward(side, _to_mm(H, pts))
    _, model = _outward(side, _to_mm(H, fitted))
    good = ok & (np.abs(off - model) < CURVE_BAND_MM)
    if pos[0] > pos[-1]:
        pos, off, model, good = pos[::-1], off[::-1], model[::-1], good[::-1]
    smooth = gaussian_filter1d(median_filter(np.where(good, off, model), 9, mode="nearest"), 3, mode="nearest")
    length = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
    grid = np.arange(0, length + 0.25, 0.5)
    curve = np.interp(grid, np.r_[CORNER_R_MM, pos, length - CORNER_R_MM], np.r_[ends[0], smooth, ends[1]])
    measured = (grid >= pos[0]) & (grid <= pos[-1]) & (np.interp(grid, pos, good.astype(float)) > 0.5)
    return {"pos_mm": grid.tolist(), "offset_mm": curve.tolist(), "measured": measured.tolist()}


def _corner_curve(rgb, Hinv, ppm):
    """四個圓角的真實輪廓。回傳 {"TL"|"TR"|"BR"|"BL": {"angle_deg", "radius_mm", "measured"}}。

    從名義圓心（離兩條邊各 CORNER_R_MM）往外每 5 度一條射線，量外緣離圓心多遠（mm）。
    完整的圓角是 3.0 左右；角被磨圓、缺角、或露出白色紙芯時會變小。
    angle_deg 從 0 到 90：TL 是「朝左 → 朝上」，TR「朝上 → 朝右」，BR「朝右 → 朝下」，BL「朝下 → 朝左」（順時針）。
    量不到的射線用名義半徑，measured = False。

    真的卡角是一段平滑、往外凸的弧：量到的半徑再取「凸包」（見 _convex_radius），往內凹的尖刺（全像閃膜的亮點
    讓某幾條射線停在卡內 0.5–1 mm）會被兩旁的射線撐回去；往外的點和本來就凸的弧（磨圓的角）不動。
    兩端另外多量三條射線（−15～−5 度、95～105 度，落在直線邊上）只拿來撐凸包，不輸出。
    """
    ang = np.arange(0, 91, 5)
    ext = np.arange(-HULL_EXTRA_DEG, 91 + HULL_EXTRA_DEG, 5)
    rr = np.arange(CORNER_R_MM - 1.2, CORNER_R_MM + 1.0, 0.5 / ppm)
    out = {}
    for name, (cx, cy, a0) in _ARC.items():
        a = np.deg2rad(a0 + ext)
        xi, yi = to_image(Hinv, cx + rr[None, :] * np.cos(a)[:, None], cy + rr[None, :] * np.sin(a)[:, None])
        pos, ok, _, _ = _step_edge(*_sample_lab(rgb, xi, yi), max(4, int(round(0.2 * ppm))), 5)
        radius = np.where(ok, rr[0] + pos * 0.5 / ppm, CORNER_R_MM)
        keep = (ext >= 0) & (ext <= 90)
        raw = radius[keep]
        hull = _convex_radius(np.deg2rad(a0 + ang), a[ok], radius[ok])
        radius = np.where(np.isfinite(hull), np.maximum(hull, np.where(ok[keep], radius[keep], 0.0)), radius[keep])
        out[name] = {"angle_deg": ang.tolist(), "radius_mm": radius.tolist(), "measured": ok[keep].tolist(),
                     "radius_raw_mm": raw.tolist()}
    return out


HULL_EXTRA_DEG = 15       # 凸包兩端多量的射線（直線邊上）：只有 0 度、90 度那一條自己往內凹時，靠它們撐回去


def _convex_radius(rays, a, r):
    """量到的點（角度 a、半徑 r，以名義圓心為原點）的凸包，沿每條射線 rays 從圓心往外到凸包邊界的距離。點不到 3 個回傳 NaN。"""
    out = np.full(len(rays), np.nan)
    if len(r) < 3:
        return out
    pts = np.vstack([[0.0, 0.0], np.stack([r * np.cos(a), r * np.sin(a)], 1)])    # 加上圓心：射線只會從外側那一圈穿出去
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    p, q = hull, np.roll(hull, -1, 0)
    d = q - p
    for i, t in enumerate(rays):
        u = np.array([np.cos(t), np.sin(t)])
        den = u[0] * d[:, 1] - u[1] * d[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]) / den                       # 圓心沿射線走多遠碰到這條邊
            f = (p[:, 0] * u[1] - p[:, 1] * u[0]) / den                             # 碰到的點在邊上的位置 0–1
        hit = (np.abs(den) > 1e-9) & (f >= -1e-6) & (f <= 1 + 1e-6) & (s > 0)
        if hit.any():
            out[i] = float(s[hit].max())
    return out


# 每邊兩端接到哪個圓角的哪條射線（_corner_curve 的第 0 條 = 0 度，最後一條 = 90 度）
_ENDS = {"top": (("TL", -1), ("TR", 0)), "right": (("TR", -1), ("BR", 0)),
         "bottom": (("BL", 0), ("BR", -1)), "left": (("TL", 0), ("BL", -1))}


def _corner_ends(corner_curve, side):
    """這一邊兩端（圓角起點）的外緣離直線多遠 mm：圓角量到的半徑 − 名義半徑。量不到的是 0。"""
    return [corner_curve[c]["radius_mm"][k] - CORNER_R_MM for c, k in _ENDS[side]]


def edge_offset(loc, side, pos_mm):
    """真實外緣在 pos_mm（沿邊位置，mm；上下邊是 x，左右邊是 y）離直線多遠（mm，正 = 往卡外）。"""
    c = loc["edge_curve"][side]
    return np.interp(pos_mm, c["pos_mm"], c["offset_mm"])


def focal_35mm(exif):
    """從 EXIF 讀 35 mm 等效焦距。exif 可以是 PIL 的 Image.getexif()、{"f35": 25} 或 None。讀不到回傳 None。"""
    if exif is None:
        return None
    if hasattr(exif, "get_ifd"):
        exif = exif.get_ifd(0x8769)
    v = exif.get("f35") or exif.get(0xA405)
    return float(v) if v else None


def ultra_wide(exif):
    """照片是不是手機靠太近、自己切到超廣角鏡頭拍的（iPhone 微距）。exif 可以是 PIL 的 getexif()、{"ultra_wide": True} 或 None。

    EXIF 的鏡頭規格（0xA432）最長焦距 > 最短的 1.5 倍（手機有好幾顆鏡頭），而且這張的焦距（0x920A）就是最短那顆。讀不到當成不是。
    """
    if exif is None:
        return False
    if not hasattr(exif, "get_ifd"):
        return bool(exif.get("ultra_wide"))
    try:
        sub = exif.get_ifd(0x8769)
        f, spec = float(sub[0x920A]), [float(v) for v in sub[0xA432]]
        return abs(f - spec[0]) < 0.05 * spec[0] and spec[1] > 1.5 * spec[0]
    except Exception:
        return False


def pose(corners, f_px, cx, cy):
    """用已知焦距分解 homography。回傳 (相機傾斜角 度, 寬高比誤差)。

    傾斜角 = 鏡頭光軸和卡片法線的夾角。寬高比誤差 = 修正傾斜後的寬/高 ÷ (63/88) − 1，
    真正的卡片外緣接近 0；有一邊落在印刷框上時會差 2% 以上。
    """
    Hm = cv2.getPerspectiveTransform(MM_CORNERS.astype(np.float32), np.asarray(corners, np.float32))
    K = np.array([[f_px, 0, cx], [0, f_px, cy], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ Hm
    n1, n2 = np.linalg.norm(M[:, 0]), np.linalg.norm(M[:, 1])
    r1, r2 = M[:, 0] / n1, M[:, 1] / n2
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    R = U @ Vt
    return float(np.degrees(np.arccos(min(1.0, abs(R[2, 2]))))), float(n1 / n2 - 1)


# ---------------------------------------------------------------- 主流程

def _pushed_out(quad, silhouette):
    """把比剪影往內 INSIDE_MM 的邊換成剪影的邊。回傳 (新四邊形, 換了幾邊)。"""
    ppm = _quad_ppm(quad)
    lines, n_moved = [], 0
    for i in range(4):
        a, b, L, n = _side_frame(quad, i)
        sa, sb, sL, _ = _side_frame(silhouette, i)
        gap = ((sa + sb) / 2 - (a + b) / 2) @ n / ppm           # 剪影的邊在外側幾 mm
        if INSIDE_MM[0] < gap < INSIDE_MM[1]:
            lines.append((sa, (sb - sa) / sL))
            n_moved += 1
        else:
            lines.append((a, (b - a) / L))
    return np.array([_intersect(lines[i - 1], lines[i]) for i in range(4)]), n_moved


def _silhouette_ratio(corners, silhouettes):
    """擬合出的外緣四邊形面積 ÷ 最大的卡片剪影（前景遮罩）面積；沒有剪影回傳 None。

    抓到印刷框時這個比例只有 0.8 左右（quality.check 用它擋掉）。
    """
    c = tuple(float(v) for v in np.mean(corners, 0))                # 只比蓋住這張卡的剪影（裁切重做的遮罩可能是畫面裡別的卡片）
    silhouettes = [q for q in silhouettes if cv2.pointPolygonTest(np.float32(q), c, False) > 0]
    return float(_area(corners) / max(_area(q) for q in silhouettes)) if silhouettes else None


def _fit_checked(rgb, quad, silhouettes, f_px):
    """擬合一個候選 + 防呆。回傳 (四個角, 統計, 邊界點) 或 None（不合格）。"""
    h, w = rgb.shape[:2]

    def aspect(q):
        return abs(pose(q, f_px, (w - 1) / 2, (h - 1) / 2)[1])

    def ok(fit):
        return (fit is not None and all(s["found"] >= MIN_FOUND for s in fit[1].values())
                and aspect(fit[0]) < MAX_ASPECT_ERR)

    fit = fit_outer_edges(rgb, quad)
    if fit is None:                                               # 粗定位停在很淡的陰影外圈、卡片邊不在搜尋範圍內：先移進去再擬合
        moved, _ = _unshadowed(rgb, quad)
        fit = fit_outer_edges(rgb, moved) if moved is not None else None
    for silhouette in silhouettes if fit is not None else []:
        moved, n_moved = _pushed_out(fit[0], silhouette)
        if n_moved:
            bigger = fit_outer_edges(rgb, moved, REFINE_MM[1:])   # 不用最大的搜尋半徑：避免又跳回印刷框
            if (ok(bigger) and aspect(bigger[0]) < aspect(fit[0]) + ASPECT_GAIN and _same_border(rgb, bigger, fit)
                    and not (n_moved == 4 and _slab_inside(rgb, fit, bigger, SLAB_WELL_MM))):
                fit = bigger                                      # 移出去的邊線內要還是卡片的邊框（評級盒的凹槽稜線裡面是縫）
    moved, bands = _unshadowed(rgb, fit[0], fit[2]) if fit is not None else (None, {})
    if moved is not None:                                         # 有一兩邊落在貼邊陰影的外圈：移到陰影裡面的卡片邊再擬合
        inner = fit_outer_edges(rgb, moved, REFINE_MM[1:])
        took = ok(inner) and (not ok(fit) or aspect(inner[0]) < aspect(fit[0]) + ASPECT_GAIN)
        fit = inner if took else fit
        for side, width in bands.items():
            fit[1][side]["shadow_mm" if took else "shadow_unsure_mm"] = width
    return fit if ok(fit) else None


def _inside_lab(rgb, fit, i, depth_mm):
    """第 i 邊擬合出的邊界往卡內 depth_mm 這一段的顏色：每個沿邊位置取深度方向的中位數。回傳 (n, 3) Lab，L 乘 0.5。"""
    quad, pts = fit[0], fit[2][SIDES[i]][1]
    n = _side_frame(quad, i)[3]
    d = np.arange(depth_mm[0], depth_mm[1] + 1e-6, 0.1) * _quad_ppm(quad)
    xy = pts[:, None, :] - d[None, :, None] * n
    return np.median(_sample_lab(rgb, xy[..., 0], xy[..., 1])[0], axis=1) * (0.5, 1.0, 1.0)


def _on_background(rgb, outer, inner):
    """outer 比 inner 大一圈：outer 多出來的那幾邊，線內是背景還是卡片的邊框？是背景回傳 True。

    卡片四邊的邊框是同一個顏色。兩個候選重合的邊（差不到 RING_SAME_MM）線內的顏色 = 這張卡的邊框色。
    某一邊 outer 在外面 RING_GAP_MM 以上，而且 outer 線內一半以上的位置不是邊框色、inner 線內七成以上是邊框色：
    outer 那一邊壓在背景上（卡片外面還有一條直的邊：桌墊、另一張紙、陰影的外圈）。
    沒有重合的邊，或 inner 線內也不是邊框色（inner 在印刷框上、沒有邊框的卡）：分不出來，回傳 False。
    """
    ppm = _quad_ppm(inner[0])
    gap = []
    for i in range(4):
        a, b, L, n = _side_frame(inner[0], i)
        gap.append(float(((outer[0][i] + outer[0][(i + 1) % 4]) / 2 - (a + b) / 2) @ n / ppm))
    same = [i for i in range(4) if abs(gap[i]) < RING_SAME_MM]
    if not same:
        return False
    border = np.median(np.vstack([_inside_lab(rgb, inner, i, RING_DEPTH_MM) for i in same]), axis=0)
    for i in range(4):
        if gap[i] < RING_GAP_MM:
            continue
        depth = (RING_DEPTH_MM[0], min(RING_DEPTH_MM[1], gap[i] - 0.1))
        off = np.linalg.norm(_inside_lab(rgb, outer, i, depth) - border, axis=1) > RING_DE
        on = np.linalg.norm(_inside_lab(rgb, inner, i, RING_DEPTH_MM) - border, axis=1) < RING_DE
        if off.mean() >= 0.5 and on.mean() >= 0.7:
            return True
    return False


SLAB_GAP_MM = 3.0         # 評級盒：外面那個候選四邊都離裡面那個 3 mm 以上（凹槽稜線在卡片外 0.75–1.75 mm 以內，盒子的邊、標籤在 5 mm 以外）


SLAB_WELL_MM = (0.0, 3.0)  # 剪影防呆把四邊都往外移、每邊都移不到 3 mm：可能是評級盒的凹槽（凹槽的前景遮罩剛好是卡片的形狀）


def _slab_inside(rgb, inner, outer, gap_mm=(SLAB_GAP_MM, np.inf)):
    """inner 是評級盒裡的卡片、outer 是評級盒本身的線？outer 四邊離 inner 的距離都在 gap_mm 範圍內，而且 inner 外面看得到評級盒的結構
    （slab.geometry）。兩種用法：
    - gap_mm = (3, ∞)：盒子兩側 + 標籤下緣 + 盒子底邊剛好也圍成接近 63:88 的矩形。印刷框和卡片外緣至少有一邊差不到 3 mm
      （邊框 2–4 mm），所以一般的卡片不會走到 slab.geometry。
    - gap_mm = SLAB_WELL_MM：凹槽的前景遮罩當剪影，把卡片四邊都往外推到凹槽稜線。"""
    if not all(gap_mm[0] <= g <= gap_mm[1] for g in _gaps(inner[0], outer[0])):
        return False
    return _in_slab(rgb, inner[0])


def _on_well(rgb, outer, inner):
    """outer 比 inner 大一圈，是因為有幾邊停在評級盒凹槽的稜線上？inner 在評級盒裡（slab.geometry）、outer 每一邊都在 inner 外面
    SLAB_WELL_MM 以內（凹槽稜線的範圍），而且 outer 移出去的邊線內不是卡片的邊框色（_same_border：線內是卡片和凹槽之間的縫或塑膠）。
    新 app 裁到盒子附近的照片（out/scans/20261220-133320-7651 正面）：外面那個上邊在切邊外 1.9 mm、右邊斜著跨過切邊，
    線內和沒移的邊色差約 15（L 只算一半），_on_background 的 25 抓不到。只在 inner 在評級盒裡時才看，一般的卡片不受影響。"""
    if not all(-RING_SAME_MM < g <= SLAB_WELL_MM[1] for g in _gaps(inner[0], outer[0])):
        return False
    return not _same_border(rgb, outer, inner) and _in_slab(rgb, inner[0])


def _gaps(inner, outer):
    """outer（四邊形）每一邊在 inner 那一邊外面幾 mm（用 inner 的解析度；邊的中點量）。"""
    ppm = _quad_ppm(inner)
    out = []
    for i in range(4):
        a, b, L, n = _side_frame(inner, i)
        out.append(float(((outer[i] + outer[(i + 1) % 4]) / 2 - (a + b) / 2) @ n / ppm))
    return out


def _in_slab(rgb, quad):
    from . import slab
    return slab.geometry(rgb, {"Hinv": np.linalg.inv(homography(quad)), "px_per_mm": _quad_ppm(quad)})["in_slab"]


def _slab_card_inside(rgb, outer, f_px):
    """選出來的結果不在評級盒裡，但它其實是評級盒本身？（真實照片正面轉 90 度：前景遮罩是整個盒子，盒子兩側 + 標籤下緣 + 盒子底邊
    剛好圍成接近 63:88 的矩形，而且是唯一合格的候選，選擇時的 _slab_inside 沒有東西可以比。）
    在它裡面找直線圍成的卡片形狀矩形：有一個四邊都在它裡面 SLAB_GAP_MM 以上、外面看得到評級盒結構的，才跑 _from_lines（一般的卡片
    裡面只有印刷框，外面不是評級盒，不會多花時間）；擬合出來的卡片也要通過 _slab_inside 才換過去。回傳 (四個角, 統計, 邊界點) 或 None。"""
    from . import slab
    if _in_slab(rgb, outer[0]):
        return None
    h, w = rgb.shape[:2]                                         # 只在它的範圍裡找直線：快（一般的卡片多花 0.1–0.3 s），解析度也比較高
    x0, y0 = np.maximum(0, np.floor(outer[0].min(0))).astype(int)
    x1, y1 = np.minimum((w, h), np.ceil(outer[0].max(0)) + 1).astype(int)
    rects = [q + (x0, y0) for q in slab.card_rects(rgb[y0:y1, x0:x1])]
    rects = [q for q in rects if min(_gaps(q, outer[0])) >= 0]
    if not any(min(_gaps(q, outer[0])) >= SLAB_GAP_MM and _in_slab(rgb, q) for q in rects):
        return None
    inner = _from_lines(rgb, f_px, rects)
    return inner if inner is not None and _slab_inside(rgb, inner, outer) else None


LINE_MIN_DE = 0.4         # 直線候選（_from_lines）：四邊裡最弱的那一邊，卡內外色差至少是最強那一邊的 40%。
                          # 評級盒裡（out/scans/20261219-224913-9be7 正面）卡片切邊四邊 18–44；混到凹槽稜線、盒子邊的候選有一邊只有 5–9


LINE_PUSH_DE = 0.75       # 移到外面那條線以後，最弱的一邊色差不能低於原本最弱的 75%：印刷框移到切邊是 18 → 20；
                          # 移到凹槽、盒子的線是 18 → 7–11（同一張照片）


LINE_RING_DE = 15.0       # 移出去的那一邊，線內 0.3–1.0 mm 的顏色要和沒移的邊（卡片邊框）一樣：差 15 以上（L 只算一半）的位置
LINE_RING_DEPTH = (0.3, 1.0)  # 不能超過一半。凹槽稜線裡面是卡片和凹槽之間的縫（看到的是桌面），銀色邊框和縫差 26（同一張照片）


def _same_border(rgb, outer, inner):
    """outer 是 inner 有幾邊往外移的結果：移出去的邊，線內的顏色是不是和沒移的邊一樣（都是卡片的邊框）。
    四邊都移了（沒有可以比的邊）：分不出來，回傳 True（照原本的規則）。"""
    ppm = _quad_ppm(inner[0])
    gap = []
    for i in range(4):
        a, b, L, n = _side_frame(inner[0], i)
        gap.append(float(((outer[0][i] + outer[0][(i + 1) % 4]) / 2 - (a + b) / 2) @ n / ppm))
    same = [i for i in range(4) if abs(gap[i]) < RING_SAME_MM]
    if not same:
        return True
    border = np.median(np.vstack([_inside_lab(rgb, outer, i, LINE_RING_DEPTH) for i in same]), axis=0)
    return all((np.linalg.norm(_inside_lab(rgb, outer, i, LINE_RING_DEPTH) - border, axis=1) > LINE_RING_DE).mean() < 0.5
               for i in range(4) if gap[i] >= RING_GAP_MM)


def _ring_uniform(rgb, fit):
    """四邊線內 0.3–1.0 mm 的顏色一樣（卡片的邊框一圈同色）：每一邊和另外三邊的中位色差 LINE_RING_DE 以上的位置不到一半。
    有一邊停在凹槽稜線上（線內是縫）或印刷框上（線內是插圖）時不合格。"""
    rings = [_inside_lab(rgb, fit, i, LINE_RING_DEPTH) for i in range(4)]
    for i in range(4):
        ref = np.median(np.vstack([rings[k] for k in range(4) if k != i]), axis=0)
        if (np.linalg.norm(rings[i] - ref, axis=1) > LINE_RING_DE).mean() >= 0.5:
            return False
    return True


def _weakest(fit):
    return min(s["contrast"] for s in fit[1].values())


def _strong(fit):
    c = [s["contrast"] for s in fit[1].values()]
    return min(c) >= LINE_MIN_DE * max(c)


def _from_lines(rgb, f_px, rects=None):
    """一般的粗定位都失敗時（評級盒：前景遮罩是整個盒子、Vision 矩形是標籤或盒子）：用四條直線圍成的 63:88 矩形當候選（slab.card_rects）。

    評級盒裡卡片切邊、凹槽稜線、印刷框都會圍成接近 63:88 的矩形，擬合會停在任何一個「階梯」上。
    1. 每個候選照常擬合 + 防呆，只留四邊都是清楚階梯的（_strong：凹槽稜線、盒子邊是兩邊都是桌面的細線，色差小）。
    2. 印刷框一定在外緣裡面：每個結果的每一邊，如果別的候選在外面 1–8 mm 有一條線，就移過去用小的搜尋半徑再擬合
       （和剪影防呆同一套：_pushed_out，寬高比不能變差；最弱的一邊色差不能掉太多：LINE_PUSH_DE）。卡片切邊在一個候選裡是左邊、在另一個裡是下邊，這樣才拼得起來。
    3. 四邊線內是同一個顏色的（_ring_uniform：卡片邊框一圈同色）才算。
    4. 取四邊色差最清楚的（_contrast_score）：切邊是「邊框 → 縫」的階梯，凹槽稜線是細線，色差小很多。以前取面積最大的，有一邊停在
       凹槽稜線上（切邊外 0.75–1.2 mm）的會贏：真實照片轉 0、180、270 度三次都選錯過，最多差 1.2 mm（out/lab/slab/repair）。
       印刷框上的結果在第 2 步已經移到切邊，沒移成的第 3 步會擋掉（框內是插圖，不是一圈同色）。
    rects = slab.card_rects 的結果（沒給就重算）。回傳 (四個角, 統計, 邊界點) 或 None。
    """
    from . import slab
    h, w = rgb.shape[:2]

    def aspect(q):
        return abs(pose(q, f_px, (w - 1) / 2, (h - 1) / 2)[1])

    def ok(fit):
        return (fit is not None and all(s["found"] >= MIN_FOUND for s in fit[1].values())
                and aspect(fit[0]) < MAX_ASPECT_ERR and _strong(fit))

    rects = slab.card_rects(rgb) if rects is None else rects
    fits = [f for f in (_fit_checked(rgb, q, [], f_px) for q in rects) if ok(f)]
    targets = rects + [f[0] for f in fits]
    out = []
    for fit in fits:
        for t in targets:
            moved, n_moved = _pushed_out(fit[0], t)
            if n_moved:
                bigger = fit_outer_edges(rgb, moved, REFINE_MM[1:])
                if (ok(bigger) and aspect(bigger[0]) < aspect(fit[0]) + ASPECT_GAIN
                        and _weakest(bigger) >= LINE_PUSH_DE * _weakest(fit) and _same_border(rgb, bigger, fit)):
                    fit = bigger
        if _ring_uniform(rgb, fit):
            out.append(fit)
    return max(out, key=_contrast_score) if out else None


def _contrast_score(fit):
    c = [s["contrast"] for s in fit[1].values()]
    return min(c) + float(np.mean(c))


NOT_FOUND_TEXT = "找不到卡片：整張卡片要在畫面內，四邊都要看得到"


def _loose_lines(rgb, f_px, err):
    """手拿著拍（遮罩連手一起抓、Vision 矩形停在印刷框）：用併得比較鬆的直線（slab.MERGE_LOOSE_PX）找 63:88 的矩形當粗定位，擬合照常。
    這樣找到的不一定是卡片（桌上任何 63:88 的矩形都合格）：什麼都沒找到才靠它的，locate 標 loose_only，scan 要卡面認得出來才收。
    四邊都找得到（_fit_checked）、寬高比差 ASPECT_BAD 以內、四邊都是清楚的階梯（_strong）才算：沒有別的證據時不收勉強的。
    回傳最外面的 (四個角, 統計, 邊界點) 或 None。err(擬合結果) = 寬高比誤差的絕對值。"""
    from . import slab
    fits = [_fit_checked(rgb, q, [], f_px) for q in slab.card_rects(rgb, slab.MERGE_LOOSE_PX)]
    return max((f for f in fits if f is not None and err(f) < ASPECT_BAD and _strong(f)), key=lambda f: _area(f[0]), default=None)


def locate(rgb, exif=None):
    """找卡片 + 擬合四邊。rgb 是 float 0–1（已套用 EXIF 方向）；exif 是 PIL 的 getexif()、{"f35": 25, "ultra_wide": True} 或 None
    （ultra_wide：超廣角微距拍的，見 ultra_wide()；只有這種照片才把寬高比誤差算一部分給鏡頭光軸，見 _pp_explained）。

    找不到卡片時丟 ValueError。回傳 dict：
      corners     4×2，影像像素，直式順序 TL, TR, BR, BL（卡片上下顛倒看不出來，不保證 TL 是卡片印刷的左上）
      H, Hinv     影像 px → 卡片 mm、卡片 mm → 影像 px（3×3）
      side_px     四邊長度 px（上右下左）；px_per_mm：平均解析度
      edges       每邊：rms_px、inliers、n、n_found、found（找到清楚邊界的比例 0–1）、
                  edge_width_px（模糊寬度）、contrast（卡內外 Lab ΔE）、bow_px；
                  這一邊外面有貼邊陰影時多 shadow_mm（陰影帶寬度，已經排除）或 shadow_unsure_mm（分不出來，沒有移）
      method      哪個粗定位贏了："vision_mask"、"vision_rect"、"otsu"、"lines"（直線圍成的矩形，見 _from_lines）
      loose_only  True = 遮罩、Vision、評級盒的直線都找不到，只有 _loose_lines 找到：框住的不一定是卡片，呼叫的人要另外確認（scan._loose_backed）
      tilt_deg    鏡頭光軸和卡片法線的夾角；f35 是用的等效焦距，f35_from_exif 說明是不是 EXIF 給的
      aspect_err  修正傾斜後的寬高比 ÷ (63/88) − 1，扣掉鏡頭光軸不在照片中間解釋得了的部分（見 _pp_explained）；
                  aspect_raw 是沒扣的；second_step 每邊外緣旁邊「第二個邊界」的強度比例（見 _second_step）
      rotated     0 = 卡片在照片裡是直的；90 = 橫的，卡片的上邊在照片左邊（照片順時針轉 90 度就是直式）
      edge_curve  每邊 {"pos_mm", "offset_mm", "measured"}：真實外緣離直線（H 對應的 x=0/63、y=0/88）多遠，
                  正 = 往卡外；pos_mm 是沿邊位置（上下邊是 x，左右邊是 y），每 0.5 mm 一點。用 edge_offset() 查
      bow_mm      每邊 offset_mm 絕對值最大的那個值（帶正負號；不算離角 4.5 mm 以內）
      corner_curve 每個角 {"angle_deg", "radius_mm", "measured"}：圓角的真實輪廓離名義圓心多遠，見 _corner_curve()
      silhouette_ratio  外緣四邊形面積 ÷ 卡片剪影面積（沒有剪影、或卡片在評級盒裡是 None）；抓到印刷框時約 0.8
      slab        slab.geometry() 的結果：{"in_slab", "confidence", "label_side", "ridges", "walls", "band", "why"}
      warnings    [{"code", "level": "info"|"mid"|"low", "text", "side"（有些才有）}, ...]
      confidence  "高"、"中"、"低"（只看定位；整體的可信度看 quality.check）
    """
    h, w = rgb.shape[:2]
    f35 = focal_35mm(exif)
    f_px = (f35 or DEFAULT_F35) / DIAG35 * np.hypot(w, h)
    cands, silhouettes = _candidates(rgb, f_px)
    method, got = None, None

    def err(fit):
        return abs(pose(fit[0], f_px, (w - 1) / 2, (h - 1) / 2)[1])

    def on_background(outer, inner):
        # 第 13 輪 R13-4：裡面那個的寬高比要不比外面那個差 ASPECT_GAIN 以上才算數。卡片下緣印一條黑底、放在黑墊上（日文滿版卡）：
        # 外面那個線內像背景，可是它的寬高比才對，裡面那個停在黑底的上緣（矮了一截）
        return err(inner) < err(outer) + ASPECT_GAIN and _on_background(rgb, outer, inner)

    for m, quad in cands:
        fit = _fit_checked(rgb, quad, silhouettes, f_px)
        if fit is None:
            continue
        # 印刷框一定在外緣裡面：合格的結果裡取最外面的。面積差不到 BIGGER 的當成同一個，用排前面的。
        # 例外：外面那個多出來的邊，線內不是邊框的顏色（壓在背景上）就不取，見 _on_background
        # 例外 2：裡面那個是評級盒裡的卡片，外面那個整圈都在 SLAB_GAP_MM 以外（盒子的邊、標籤的邊圍成的 63:88 矩形），見 _slab_inside
        # 例外 3：裡面那個是評級盒裡的卡片，外面那個有幾邊停在凹槽稜線上（3 mm 以內、線內不是邊框色），見 _on_well
        if got is None:
            method, got = m, fit
        elif _area(fit[0]) > BIGGER * _area(got[0]):
            if not on_background(fit, got) and not _slab_inside(rgb, got, fit) and not _on_well(rgb, fit, got):
                method, got = m, fit
        elif _area(got[0]) > BIGGER * _area(fit[0]) and (on_background(got, fit) or _slab_inside(rgb, fit, got)
                                                         or _on_well(rgb, got, fit)):
            method, got = m, fit
    if got is not None:                                         # 唯一合格的候選是評級盒本身（盒子的邊、標籤的邊圍成的 63:88 矩形）
        inner = _slab_card_inside(rgb, got, f_px)
        if inner is not None:
            method, got = "lines", inner
    if got is not None and not _ring_uniform(rgb, got) and _in_slab(rgb, got[0]):
        # 評級盒裡選出來的結果有一邊線內不是邊框色：那一邊停在凹槽稜線或盒子的台階上（照片轉 180 度的新 app 評級盒正面：
        # 遮罩、Vision 矩形的下邊都停在切邊外 1–2.8 mm）。改用直線路線（它只收四邊線內同色的結果），找得到、也在評級盒裡才換
        lines = _from_lines(rgb, f_px)
        if lines is not None and _in_slab(rgb, lines[0]):
            method, got = "lines", lines
    if got is None:                                             # 評級盒：遮罩、Vision 矩形都是盒子或標籤，改用直線找卡片
        method, got = "lines", _from_lines(rgb, f_px)
    loose_only = False
    if got is None or (err(got) > ASPECT_GAIN and not _in_slab(rgb, got[0])):     # 第 13 輪 R13-4：手拿著拍。評級盒裡外面的線是凹槽、盒子，不找
        loose = _loose_lines(rgb, f_px, err)
        if loose is not None and (got is None or (_area(loose[0]) > BIGGER * _area(got[0]) and err(loose) <= err(got) - ASPECT_GAIN)):
            loose_only = got is None
            method, got = "lines", loose
            silhouettes = []                                    # 遮罩把手一起抓了：不是卡片的剪影，不拿來比面積
    if got is None:
        raise ValueError(NOT_FOUND_TEXT)
    return describe(rgb, exif, got, method, silhouettes, loose_only)


def describe(rgb, exif, got, method, silhouettes=(), loose_only=False):
    """擬合好的外緣 got = (四個角, 每邊統計, 每邊的邊界點) → locate 回傳的那個 dict（欄位見 locate）。"""
    h, w = rgb.shape[:2]
    f35 = focal_35mm(exif)
    f_px = (f35 or DEFAULT_F35) / DIAG35 * np.hypot(w, h)
    corners, stats, points = got
    ppm = _quad_ppm(corners)
    H = homography(corners)
    lens = [float(np.linalg.norm(corners[(i + 1) % 4] - corners[i])) for i in range(4)]
    tilt, aspect_raw = pose(corners, f_px, (w - 1) / 2, (h - 1) / 2)
    corner_curve = _corner_curve(rgb, np.linalg.inv(H), ppm)
    curve = {s: _edge_curve(H, s, *points[s], _corner_ends(corner_curve, s)) for s in SIDES}
    second = _second_step(rgb, np.linalg.inv(H), curve, ppm)
    aspect_err = _pp_explained(aspect_raw, tilt, second) if ultra_wide(exif) else aspect_raw
    m = int(EDGE_MARGIN_MM / 0.5)                           # 兩端各 4.5 mm 是圓角接過來的值，不算彎曲
    bow = {s: float(max(curve[s]["offset_mm"][m:-m], key=abs)) for s in SIDES}
    top = corners[1] - corners[0]
    sil_ratio = _silhouette_ratio(corners, silhouettes)
    from . import slab
    blind = all(stats[s].get("lost") for s in SIDES)            # 照印刷放的外框（printmatch）：不是切邊，照切邊算的形狀（評級盒的凹槽、寬高比）都不能用
    slab_geo = dict(slab.NO_SHAPE) if blind else slab.geometry(rgb, {"Hinv": np.linalg.inv(H), "px_per_mm": ppm})
    if slab_geo["in_slab"]:                                     # 評級盒裡的前景遮罩是盒子或凹槽，不是卡片：剪影比例沒有意義
        sil_ratio = None

    warnings = []
    if f35 is None:
        warnings.append({"code": "no_focal", "level": "info",
                         "text": f"照片沒有焦距資料，傾斜角用 {DEFAULT_F35:.0f} mm 等效焦距估算"})
    slack = aspect_slack(tilt)
    if blind:
        pass                                                    # 置中不量：不說哪一邊偏了多少、誤差加大
    elif abs(aspect_err) > 0.02:
        warnings.append({"code": "aspect", "level": "low", "text": aspect_text(aspect_err, second, stats)})
    elif abs(aspect_err) > ASPECT_LOW + slack:
        warnings.append({"code": "aspect", "level": "low",
                         "text": f"卡片寬高比和 63:88 差 {aspect_err:+.1%}：有一邊的外緣可能偏了約 {abs(aspect_err) * CARD_W_MM:.1f} mm"
                                 "（陰影的邊界剛好壓在卡片邊上時會這樣），置中的誤差範圍已經加大"})
    for s in SIDES:
        if "shadow_mm" in stats[s]:
            warnings.append({"code": "shadow", "side": s, "level": "info",
                             "text": f"{_ZH[s]}邊外面貼著一條約 {stats[s]['shadow_mm']:.1f} mm 寬的陰影：量的是陰影裡面的卡片邊"})
        if "shadow_unsure_mm" in stats[s]:
            warnings.append({"code": "shadow_unsure", "side": s, "level": "low",
                             "text": f"{_ZH[s]}邊外面有一條約 {stats[s]['shadow_unsure_mm']:.1f} mm 寬的暗帶，分不出是陰影還是卡片的邊框："
                                     "這一邊的外緣可能偏了這麼多"})
        if stats[s].get("lost"):
            warnings.append({"code": "edge_lost", "side": s, "level": "mid",
                             "text": f"{_ZH[s]}邊的切邊確認不了（被東西蓋住，或和背景、卡套分不開）：這個方向的置中不量，這一邊往內 3 mm 的傷也沒有檢查"})
        elif stats[s]["found"] < 0.7:
            warnings.append({"code": "edge_partial", "side": s, "level": "mid",
                             "text": f"{_ZH[s]}邊只有 {stats[s]['found']:.0%} 找到清楚的邊界（陰影、反光或背景顏色太接近）"})
        if abs(bow[s]) > BOW_WARN_MM:
            warnings.append({"code": "bow", "side": s, "level": "mid",
                             "text": f"{_ZH[s]}邊不直，最大偏離 {abs(bow[s]):.2f} mm（卡片本身有一點彎）"})
    if slab_geo["in_slab"]:
        warnings.append({"code": "slab", "level": "info",
                         "text": "卡片在評級盒裡（" + slab_geo["why"] + "）：量的是隔著塑膠看到的卡片切邊"})
    levels = {x["level"] for x in warnings}
    return {"corners": corners, "H": H, "Hinv": np.linalg.inv(H), "edges": stats,
            "side_px": lens, "px_per_mm": ppm,
            "method": method, "loose_only": loose_only, "tilt_deg": tilt, "f35": f35 or DEFAULT_F35, "f35_from_exif": f35 is not None,
            "aspect_err": aspect_err, "aspect_raw": aspect_raw, "second_step": second,
            "rotated": 90 if abs(top[1]) > abs(top[0]) else 0,
            "edge_curve": curve, "bow_mm": bow, "corner_curve": corner_curve,
            "silhouette_ratio": sil_ratio, "slab": slab_geo,
            "warnings": warnings,
            "confidence": "低" if "low" in levels else "中" if "mid" in levels else "高"}


def aspect_slack(tilt_deg):
    """歪著拍時寬高比多容許多少：傾斜修正要靠焦距，焦距不準時誤差和 (1 − cos 傾斜角) 成正比，取它的 30%。"""
    return 0.3 * (1 - float(np.cos(np.radians(tilt_deg))))


def aspect_text(err, second, stats):
    """寬高比差太多（> 2%）時給人看的一句：哪一邊可能量錯（旁邊還有第二個邊界、分不出陰影，或找不到清楚邊界的邊；
    只有一邊、或相對的兩邊時才說得出來），以及哪些數字不要全信（那個方向的置中、那幾邊和兩頭的角的白邊）。"""
    odd = [s for s in SIDES if second.get(s, 0.0) >= STEP2_MAX or "shadow_unsure_mm" in stats[s] or stats[s]["found"] < 0.7]
    head = f"卡片寬高比和 63:88 差 {err:+.1%}："
    if sorted(odd) in (["bottom", "top"], ["left", "right"]):     # 相對的兩邊（2bb3 正面：上下兩邊都有第二個邊界）
        a, b = sorted(odd, key=SIDES.index)
        axis = "左右" if a in ("left", "right") else "上下"
        return head + f"{_ZH[a]}邊和{_ZH[b]}邊量到的可能不是卡片的外緣：{axis}的置中和{_ZH[a]}、{_ZH[b]}兩邊、四個角的白邊不要全信"
    if len(odd) != 1:
        return head + "有一邊量到的可能不是卡片的外緣，分不出是哪一邊：這張照片的置中和切邊、角的白邊都不要全信"
    s = odd[0]
    axis = "左右" if s in ("left", "right") else "上下"
    return head + f"{_ZH[s]}邊量到的可能不是卡片的外緣：{axis}的置中和{_ZH[s]}邊、{_ZH[s]}邊兩頭的角的白邊不要全信"


def _second_step(rgb, Hinv, curve, ppm):
    """每邊：外緣內外 0.4–2.3 mm 最強的「第二個邊界」÷ 外緣本身的邊界強度（沿邊取中位數的剖面，ΔE）。

    外緣落在陰影外圈時，陰影和卡片之間還有一個邊界；落在印刷框上時，外面還有一個。乾淨的外緣兩邊都是平的。
    回傳 {邊: 比例}。
    """
    d = np.arange(-2.6, 2.6001, 0.05)                                   # 往卡內 mm
    w = 5                                                               # 階梯兩邊各平均 0.25 mm
    out = {}
    for side in SIDES:
        length = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
        al = np.linspace(EDGE_MARGIN_MM, length - EDGE_MARGIN_MM, 121)
        A, D = np.meshgrid(al, d)
        D = D - edge_offset({"edge_curve": curve}, side, al)[None, :]
        x, y = {"top": (A, D), "bottom": (A, CARD_H_MM - D), "left": (D, A), "right": (CARD_W_MM - D, A)}[side]
        lab = np.median(_sample_lab(rgb, *to_image(Hinv, x, y))[0], axis=1)
        cs = np.cumsum(np.pad(lab, ((1, 0), (0, 0))), axis=0)
        step = np.full(len(d), np.nan)
        step[w:len(d) - w + 1] = np.linalg.norm((cs[2 * w:] - cs[w:-w]) - (cs[w:-w] - cs[:-2 * w]), axis=1) / w
        main = np.nanmax(step[np.abs(d) <= 0.15])
        far = (np.abs(d) >= 0.4) & (np.abs(d) <= 2.3)
        out[side] = float(np.nanmax(step[far]) / (main + 1e-9))
    return out


def _pp_explained(aspect_raw, tilt_deg, second):
    """寬高比誤差扣掉「鏡頭光軸不在照片中間」解釋得了的部分（最多 PP_SLACK × sin 傾斜角）。只用在超廣角微距的照片：
    手機換到另一顆鏡頭拍、再對齊成主鏡頭的畫面，畫面中心才會離開光軸。主鏡頭拍的照片沒有實測過，不扣。

    外緣四邊都是乾淨的單一邊界（second 都 < STEP2_MAX）才扣：這時看不到外緣量錯的跡象，寬高比差算給鏡頭。
    有一邊旁邊還有第二個邊界（陰影、印刷框）就不扣，寬高比的檢查照舊。
    """
    if max(second.values()) >= STEP2_MAX:
        return aspect_raw
    left = max(abs(aspect_raw) - PP_SLACK * float(np.sin(np.radians(tilt_deg))), 0.0)
    return float(np.copysign(left, aspect_raw))


# ---------------------------------------------------------------- 給其他模組用：把卡片轉正

def _out_size(ppm, margin_mm):
    return (int(round((CARD_W_MM + 2 * margin_mm) * ppm)) + 1, int(round((CARD_H_MM + 2 * margin_mm) * ppm)) + 1)


def rectify(rgb, loc, ppm=None, margin_mm=0.0):
    """把卡片轉正成卡片座標的影像。回傳 (float32 RGB 影像, 實際用的 ppm)。

    像素 (i, j) 的中心 = 卡片座標 (i / ppm − margin_mm, j / ppm − margin_mm) mm，也就是 x_px = (x_mm + margin_mm) × ppm。
    從原始照片只做一次透視取樣（雙線性）。ppm 不會超過照片本身的 px/mm（不放大）；
    ppm 比照片低時，先用整數倍的解析度取樣再做區塊平均，避免鋸齒。
    卡片彎曲時外緣不在 x = 0 / 63、y = 0 / 88 上：用 card_mask() 或 edge_offset() 取得真正的外緣。
    """
    native = loc["px_per_mm"]
    ppm = native if ppm is None else min(float(ppm), native)
    k = max(1, int(native / ppm))                       # 取樣解析度 = k × ppm ≤ 照片解析度
    w, h = _out_size(ppm, margin_mm)
    # 輸出像素 (i, j) 涵蓋 k×k 個取樣點，中心對齊：取樣點 (i·k + a − (k−1)/2) / (k·ppm)
    A = np.array([[k * ppm, 0, margin_mm * k * ppm + (k - 1) / 2],
                  [0, k * ppm, margin_mm * k * ppm + (k - 1) / 2], [0, 0, 1.0]])
    img = cv2.warpPerspective(rgb, A @ loc["H"], (w * k, h * k), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    if k > 1:
        img = img.reshape(h, k, w, k, 3).mean((1, 3))
    return img.astype(np.float32), ppm


def card_mask(loc, ppm, margin_mm=0.0):
    """和 rectify(rgb, loc, ppm, margin_mm) 同樣大小的布林遮罩：True = 像素中心真的在卡片輪廓內。

    輪廓 = 每邊量到的外緣（edge_curve）+ 四個角量到的圓角（corner_curve），所以彎曲的卡片、磨圓的角不會把背景算進來。
    ppm 請傳 rectify 回傳的「實際用的 ppm」。
    """
    w, h = _out_size(ppm, margin_mm)
    xs, ys = np.arange(w) / ppm - margin_mm, np.arange(h) / ppm - margin_mm
    x, y = xs[None, :], ys[:, None]
    m = ((y >= -edge_offset(loc, "top", x)) & (y <= CARD_H_MM + edge_offset(loc, "bottom", x))
         & (x >= -edge_offset(loc, "left", y)) & (x <= CARD_W_MM + edge_offset(loc, "right", y)))
    for name, (cx, cy, _) in _ARC.items():
        ix = np.nonzero(xs < cx if cx < CARD_W_MM / 2 else xs > cx)[0]      # 這個角的 r×r 方塊
        iy = np.nonzero(ys < cy if cy < CARD_H_MM / 2 else ys > cy)[0]
        dx, dy = np.abs(xs[ix] - cx)[None, :], np.abs(ys[iy] - cy)[:, None]
        a, b = (dy, dx) if name in ("TL", "BR") else (dx, dy)               # 角度從哪條邊算起，見 _corner_curve
        c = loc["corner_curve"][name]
        limit = np.interp(np.degrees(np.arctan2(a, b)), c["angle_deg"], c["radius_mm"])
        m[np.ix_(iy, ix)] &= np.hypot(dx, dy) <= limit
    return m


# ---------------------------------------------------------------- 外緣穩不穩（第 14 輪 1a）

FLIP_MM = 0.05          # 照片鏡射後再找一次，一邊的外緣（中位數）移動超過 0.05 mm = 那一邊不可靠。實測 15 張正面 × 左右、上下兩種鏡射
                        # 共 120 邊：113 邊 ≤ 0.004；其他 0.087（005f 下邊）、0.526（7651 下邊）、1.093（005f 下邊）、8.8–14.1（2bb3 四邊），中間沒有


def flip_moves(rgb, exif, loc):
    """把照片左右、上下各鏡射一次再 locate，四邊的外緣各往外移了多少 mm（負 = 往內；沿邊 17 點的中位數）。
    回傳 [左右鏡射的 {side: mm}, 上下鏡射的]；鏡射以後找不到卡片、或對不回同一張卡的四邊時那一項是 None。
    只看得出「不穩」的外緣：每次都停在同一個錯的地方看不出來。"""
    h, w = rgb.shape[:2]
    t, out = np.linspace(0.1, 0.9, 17), []
    for flip in ("lr", "tb"):
        try:
            m = locate(np.ascontiguousarray(rgb[:, ::-1] if flip == "lr" else rgb[::-1]), exif)
        except ValueError:
            out.append(None)
            continue
        got = {}
        for s in SIDES:
            pos = t * (CARD_W_MM if s in ("top", "bottom") else CARD_H_MM)
            o = edge_offset(m, s, pos)
            x, y = to_image(m["Hinv"], *{"top": (pos, -o), "bottom": (pos, CARD_H_MM + o), "left": (-o, pos), "right": (CARD_W_MM + o, pos)}[s])
            X, Y = to_image(loc["H"], w - 1 - x, y) if flip == "lr" else to_image(loc["H"], x, h - 1 - y)
            d = {"top": -Y, "bottom": Y - CARD_H_MM, "left": -X, "right": X - CARD_W_MM}   # 離原本那四條邊多遠（往外是正的）：鏡射以後左右、上下會對調，看離哪一條最近
            a = min(d, key=lambda k: np.abs(d[k]).max())
            got[a] = float(np.median(d[a] - edge_offset(loc, a, X if a in ("top", "bottom") else Y)))
        out.append(got if len(got) == 4 else None)
    return out
