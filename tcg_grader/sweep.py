"""掃光：同一面拍一段 3–5 秒的影片（或 2 張以上的照片），邊拍邊慢慢傾斜卡片，讓反光掃過卡面。

原理：每一格都對齊到同一張參考照片以後，印刷（顏色）在每一格都一樣，會變的只有光。
  albedo  每個像素取「沒反光的那幾格」的平均 = 沒有反光、雜訊比單張低的卡面，給看顏色的偵測用
  relief  反光掃過時，平的卡面亮度變化是平滑的；壓痕、凹痕、刮痕會讓反光在那裡斷掉或提早／延後出現。
          每一格先扣掉印刷、除以附近的反光顆粒強度，再看同一個位置有幾格都出現線狀或塊狀的亮暗結構
  污漬    均勻的邊框帶裡，albedo 上比周圍亮或暗的點 = 平光下自己有顏色的東西（髒汙、白點），和只有反光下才看得到的壓痕分開列
全部是固定公式，不用 AI，沒有亂數。單位 mm；卡片座標和參考照片的 card.locate 一樣（左上角 0,0，右下角 63,88）。
結果分兩張清單：candidates = 傷痕候選（class damage）；stains = 疑似污漬（stain）和分不出來的（unsure），不當成傷痕。

    fs = sweep.frames("out/uploads/xxx.mov")
    res = sweep.analyse(fs, reference={"image": rgb, "corners": loc["corners"]}, face="back")
"""
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

CARD_W_MM, CARD_H_MM = 63.0, 88.0
PPM = 16.0            # 工作解析度 px/mm：1080p 影片裡卡片約 14 px/mm，再高只是放大
MARGIN_MM = 1.0       # 轉正影像四周多留 1 mm（卡片彎曲時外緣會超出 0–63 / 0–88）
VIDEO_EXT = (".mov", ".mp4", ".m4v")


class Frames(list):
    """frames() 的回傳值：就是一個 list（每格 uint8 RGB），多一個 info 說明挑了哪些、丟了哪些。"""
    info = None


# ---------------------------------------------------------------- 讀影片

BLUR_DROP = 0.7       # 清晰度低於前後 ±0.25 秒中位數的 70% 就丟。實測：把真實的格加上 1.5 / 3 / 4 / 6 px 的移動模糊，比值是 0.85 / 0.72 / 0.55 / 0.38，所以超過約 3 px 的模糊會被丟
SHARP_SIDE = 540      # 量清晰度的縮圖短邊 px：1080p 一直是縮一半（540）；4K 縮 1/4 到同樣大小，「3 px 模糊」的校正量才一樣、也不會多花 4 倍時間


def _sharpness(bgr):
    f = min(0.5, SHARP_SIDE / min(bgr.shape[:2]))
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def _pick(sharp, fps, max_frames):
    """把影片平均切成 max_frames 段，每段挑最清楚的一格；比前後模糊很多的丟掉。回傳 (索引 list, info)。"""
    sharp = np.asarray(sharp, np.float64)
    n = len(sharp)
    half = max(2, int(round(fps * 0.25)))
    local = np.array([np.median(sharp[max(0, i - half):i + half + 1]) for i in range(n)])
    edges = np.linspace(0, n, min(max_frames, n) + 1).astype(int)
    keep, blurred = [], 0
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        i = a + int(np.argmax(sharp[a:b]))
        if sharp[i] < BLUR_DROP * local[i]:
            blurred += 1
        else:
            keep.append(i)
    info = {"total": n, "fps": float(fps), "kept": len(keep), "dropped_blur": blurred,
            "dropped_not_sharpest": n - len(keep) - blurred, "index": keep}
    return keep, info


def frames(path, max_frames=64):
    """影片 → 最多 max_frames 格（uint8 RGB，已照影片的旋轉資訊轉正），時間上平均分布、每段挑最清楚的。
    留下的格不縮小（4K 也是）：實測 4K 的整個分析最高記憶體在對齊以後，縮小留下的格只降 1–5%，卻多花約 3 秒。

    回傳 Frames（list）；.info = {"total", "fps", "kept", "dropped_blur", "dropped_not_sharpest", "index"}。
    """
    cap = cv2.VideoCapture(str(path))            # OpenCV 的 FFmpeg 後端預設會照旋轉資訊轉正
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sharp = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        sharp.append(_sharpness(f))
    cap.release()
    if not sharp:
        raise ValueError("影片讀不出來：%s" % path)
    keep, info = _pick(sharp, fps, max_frames)
    out, want, i = Frames(), set(keep), -1
    cap = cv2.VideoCapture(str(path))
    while want:
        if not cap.grab():                                      # 不要的格只解碼、不轉成 BGR
            break
        i += 1
        if i in want:
            ok, f = cap.retrieve()
            if not ok:
                break
            want.discard(i)
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    out.info = info
    return out


def _load(item):
    """路徑或陣列 → uint8 RGB。"""
    if isinstance(item, (str, Path)):
        from .imageio import load_rgb
        item = load_rgb(item)
    a = np.asarray(item)
    if a.dtype != np.uint8:
        a = np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return a


# ---------------------------------------------------------------- 參考照片 → 轉正

def _size():
    return (int(round((CARD_W_MM + 2 * MARGIN_MM) * PPM)) + 1, int(round((CARD_H_MM + 2 * MARGIN_MM) * PPM)) + 1)


def _shrink(u8, scale):
    """照片解析度比需要的高很多時先用面積平均縮小（之後的透視取樣是雙線性，直接縮會有鋸齒）。回傳 (影像, 倍率)。"""
    k = min(1.0, 1.25 * scale)
    if k > 0.8:
        return u8, 1.0
    return cv2.resize(u8, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), k


def _lightness(u8):
    return cv2.cvtColor(u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[..., 0]


def _to_rect(corners):
    """照片 px → 轉正影像 px 的 3×3（corners：TL, TR, BR, BL）。"""
    m = MARGIN_MM * PPM
    dst = np.float32([[m, m], [m + CARD_W_MM * PPM, m], [m + CARD_W_MM * PPM, m + CARD_H_MM * PPM], [m, m + CARD_H_MM * PPM]])
    return cv2.getPerspectiveTransform(np.float32(corners), dst).astype(np.float64)


def _scale(Hinv):
    """轉正影像的 1 px 在照片裡是幾 px（在卡片中心量）。Hinv：轉正 px → 照片 px。"""
    w, h = _size()
    c = np.float64([[[w / 2, h / 2], [w / 2 + 1, h / 2], [w / 2, h / 2 + 1]]])
    p = cv2.perspectiveTransform(c, Hinv)[0]
    return float(np.sqrt(np.linalg.norm(p[1] - p[0]) * np.linalg.norm(p[2] - p[0])))


def _rectify(u8, H):
    """用 H（照片 px → 轉正 px）取樣出轉正影像，uint8。"""
    small, k = _shrink(u8, 1.0 / _scale(np.linalg.inv(H)))
    return cv2.warpPerspective(small, H @ np.diag([1 / k, 1 / k, 1.0]), _size(), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- 每一格對齊到參考照片

SIFT_SIDE = 1000      # 找特徵點用的縮圖長邊 px（1080p 影片縮一半；只是粗對齊，後面會再精修）
MIN_INLIERS = 40      # 單應矩陣的內點少於 40 就不用這一格（實測可用的格有 64–260 個）
GRID_MM = 3.0         # 精修：每 3 mm 一個 3 mm 的小塊，在印刷上做正規化相關比對
SEARCH_PX = 12        # 小塊搜尋半徑 px（0.75 mm）：粗對齊後的殘差來自卡片彎曲，實測最大約 0.5 mm
MIN_NCC = 0.5         # 小塊相關係數低於 0.5 不用（反光蓋掉印刷、被手指擋住）
MAX_RESIDUAL_PX = 1.0  # 精修後小塊殘差中位數超過 1 px 的格丟掉


def _bandpass(L, lo=1.0, hi=5.0):
    return cv2.GaussianBlur(L, (0, 0), lo) - cv2.GaussianBlur(L, (0, 0), hi)


def _sift(gray, mask=None):
    kp, desc = cv2.SIFT_create(3000).detectAndCompute(gray, mask)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), desc


def _basis(x, y):
    """三次多項式的 10 個基底；x、y 先換成 −1…1。卡片彎曲 + 鏡頭變形造成的位移是平滑的，三次夠用。"""
    w, h = _size()
    u, v = 2.0 * x / w - 1.0, 2.0 * y / h - 1.0
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], -1)


def _patches(L, inside):
    """參考影像上可以用來比對的小塊：中心、範本、方向權重（只有一個方向有紋路的小塊只約束那個方向）。"""
    bp = _bandpass(L)
    gx, gy = cv2.Sobel(bp, cv2.CV_32F, 1, 0), cv2.Sobel(bp, cv2.CV_32F, 0, 1)
    r = int(GRID_MM * PPM / 2)
    w, h = _size()
    out = []
    for cy in np.arange(r + SEARCH_PX + 1, h - r - SEARCH_PX - 1, GRID_MM * PPM).astype(int):
        for cx in np.arange(r + SEARCH_PX + 1, w - r - SEARCH_PX - 1, GRID_MM * PPM).astype(int):
            sl = (slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1))
            if not inside[sl].all():
                continue
            J = np.array([[np.sum(gx[sl] ** 2), np.sum(gx[sl] * gy[sl])], [np.sum(gx[sl] * gy[sl]), np.sum(gy[sl] ** 2)]])
            lam, vec = np.linalg.eigh(J)                       # 由小到大
            if lam[1] / gx[sl].size < 0.05:                    # 幾乎沒有紋路（均勻的邊框）
                continue
            wts = np.array([min(1.0, 4.0 * lam[0] / lam[1]), 1.0])
            out.append((cx, cy, bp[sl].copy(), (vec * np.sqrt(wts)) @ vec.T))
    return bp, out


def _match(bp, patches):
    """每個小塊在這一格裡的位移（次像素）和相關係數。"""
    r = patches[0][2].shape[0] // 2
    s = SEARCH_PX
    d, q = np.zeros((len(patches), 2)), np.zeros(len(patches))
    for i, (cx, cy, tpl, _) in enumerate(patches):
        c = cv2.matchTemplate(bp[cy - r - s:cy + r + s + 1, cx - r - s:cx + r + s + 1], tpl, cv2.TM_CCOEFF_NORMED)
        j, k = np.unravel_index(int(np.argmax(c)), c.shape)
        q[i] = c[j, k]
        if 0 < j < 2 * s and 0 < k < 2 * s:
            ay = c[j - 1, k] - 2 * c[j, k] + c[j + 1, k]
            ax = c[j, k - 1] - 2 * c[j, k] + c[j, k + 1]
            dy = 0.5 * (c[j - 1, k] - c[j + 1, k]) / ay if ay < 0 else 0.0
            dx = 0.5 * (c[j, k - 1] - c[j, k + 1]) / ax if ax < 0 else 0.0
            d[i] = (k - s + np.clip(dx, -1, 1), j - s + np.clip(dy, -1, 1))
        else:
            q[i] = 0.0                                          # 頂到搜尋範圍邊界：不可信
    return d, q


def _fit_field(patches, d, q):
    """位移 → 平滑的三次多項式位移場（穩健加權最小平方）。回傳 (係數 10×2, 殘差中位數 px, 用了幾塊)。"""
    use = np.nonzero(q > MIN_NCC)[0]
    if len(use) < 30:
        return None, np.inf, len(use)
    B = _basis(np.array([patches[i][0] for i in use], float), np.array([patches[i][1] for i in use], float))
    M = np.stack([patches[i][3] for i in use])                  # 每塊的 2×2 方向權重
    A = np.zeros((len(use), 2, 20))
    A[:, :, :10] = M[:, :, 0:1] * B[:, None, :]
    A[:, :, 10:] = M[:, :, 1:2] * B[:, None, :]
    b = np.einsum("nij,nj->ni", M, d[use])
    wt = q[use] - MIN_NCC
    for _ in range(4):
        sw = np.sqrt(wt)[:, None, None]
        coef = np.linalg.lstsq((A * sw).reshape(-1, 20), (b * sw[:, :, 0]).reshape(-1), rcond=None)[0]
        res = np.linalg.norm(A @ coef - b, axis=1)
        scale = max(0.1, 1.4826 * np.median(res))
        wt = (q[use] - MIN_NCC) / (1.0 + (res / (2.0 * scale)) ** 2)
    return coef.reshape(2, 10).T, float(np.median(res)), len(use)


def _field_map(Hinv, coef, k):
    """轉正 px → 這一格（縮小 k 倍後）px 的取樣座標。位移場在 8 px 的粗格上算，再內插（場很平滑）。"""
    w, h = _size()
    xs, ys = np.meshgrid(np.arange(0, w + 8, 8.0), np.arange(0, h + 8, 8.0))
    p = np.stack([xs, ys], -1)
    if coef is not None:
        p = p + np.dot(_basis(xs, ys), coef)
    q = cv2.perspectiveTransform(p.reshape(-1, 1, 2), np.diag([k, k, 1.0]) @ Hinv).reshape(xs.shape + (2,)).astype(np.float32)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32) / 8.0, np.arange(h, dtype=np.float32) / 8.0)
    big = cv2.remap(q, gx, gy, cv2.INTER_LINEAR)
    return big[..., 0].copy(), big[..., 1].copy()


def _register(u8, ref):
    """一格 → 對齊到參考照片的轉正影像（uint8 RGB）。回傳 (影像或 None, {"inliers", "residual_px", "patches", "why"})。"""
    s = SIFT_SIDE / max(u8.shape[:2])
    kp, desc = _sift(cv2.cvtColor(cv2.resize(u8, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
    if desc is None or len(kp) < MIN_INLIERS:
        return None, {"why": "特徵點太少"}
    pairs = cv2.BFMatcher().knnMatch(desc, ref["desc"], k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < MIN_INLIERS:
        return None, {"why": "和參考照片對不上"}
    H, inl = cv2.findHomography(kp[[g.queryIdx for g in good]] / s, ref["kp"][[g.trainIdx for g in good]], cv2.RANSAC, 3.0)
    if H is None or int(inl.sum()) < MIN_INLIERS:
        return None, {"why": "和參考照片對不上"}
    Hinv = np.linalg.inv(H)
    small, k = _shrink(u8, 1.0 / _scale(Hinv))
    coef, res, used = None, np.inf, 0
    for _ in range(2):                                          # 第二輪在第一輪修正後的影像上再比一次
        mx, my = _field_map(Hinv, coef, k)
        warped = cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d, q = _match(_bandpass(_lightness(warped)), ref["patches"])
        if coef is not None:
            cxy = np.array([[p[0], p[1]] for p in ref["patches"]], float)
            d = d + np.dot(_basis(cxy[:, 0], cxy[:, 1]), coef)
        new, res, used = _fit_field(ref["patches"], d, q)
        if new is None:
            return None, {"why": "印刷被反光或手擋住太多，對不準", "inliers": int(inl.sum())}
        coef = new
    mx, my = _field_map(Hinv, coef, k)
    warped = cv2.remap(small, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)   # 雙三次：雙線性的模糊量會隨取樣相位變，留下格狀紋
    hs, ws = small.shape[:2]
    info = {"inliers": int(inl.sum()), "residual_px": res, "patches": used,
            "px_per_mm": PPM * _scale(Hinv),
            "outside": (mx < 1) | (mx > ws - 3) | (my < 1) | (my > hs - 3)}   # 卡片這裡跑出畫面：上面那行補的是畫面邊上的像素，不是卡面
    if res > MAX_RESIDUAL_PX:
        return None, dict(info, why="對齊殘差太大")
    return warped, info


def _reference(reference):
    """參考照片 → 轉正影像 + 比對用的特徵。reference：{"image", "corners"}、路徑或影像（後兩種會用 card.locate 找卡片）。"""
    if not isinstance(reference, dict):
        reference = {"image": reference}
    u8 = _load(reference["image"])
    corners = reference.get("corners")
    if corners is None:
        from . import card                                      # 延後載入：別的模組改動時這裡不受影響
        corners = card.locate(u8.astype(np.float32) / 255.0)["corners"]
    H = _to_rect(corners)
    rect = _rectify(u8, H)
    L = _lightness(rect)
    w, h = _size()
    m = int((MARGIN_MM + 0.5) * PPM)
    inside = np.zeros((h, w), bool)
    inside[m:h - m, m:w - m] = True                             # 離名義外緣 0.5 mm 以內不拿來對齊（背景每格不同）
    half = cv2.resize(cv2.cvtColor(rect, cv2.COLOR_RGB2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    kp, desc = _sift(half, cv2.resize(inside.astype(np.uint8), half.shape[::-1], interpolation=cv2.INTER_NEAREST))
    bp, patches = _patches(L, inside)
    return {"rect": rect, "L": L, "H": H, "kp": kp * 2.0, "desc": desc, "patches": patches,
            "px_per_mm": PPM * _scale(np.linalg.inv(H))}


# ---------------------------------------------------------------- 卡片範圍、分區

EDGE_SAFE_MM = 0.5    # 量到的外緣再往內縮 0.5 mm 才拿來判壓痕。實測背面影片：縮 0.25 mm 時，切邊在反光下亮一圈，
                      # 上邊緣和圓角各出現貼著邊界的假候選（離邊界 0–0.2 mm）；縮 0.5 mm 就沒有。這 0.5 mm 歸「邊、角」的偵測管
EDGE_SAFE_NOMINAL_MM = 0.8  # 沒有 loc（只知道四個角）時多縮一點：真實卡片外緣彎曲量到 0.5–0.8 mm
CORNER_MM = 4.0       # 離角 4 mm 以內叫「角」
EDGE_ZONE_MM = 0.8    # 離外緣 0.8 mm 以內叫「邊」


def _nominal_mask():
    """沒有 loc 時的卡片範圍：63×88 mm、圓角 3 mm。"""
    w, h = _size()
    x = np.arange(w)[None, :] / PPM - MARGIN_MM
    y = np.arange(h)[:, None] / PPM - MARGIN_MM
    dx = np.maximum(np.maximum(3.0 - x, x - (CARD_W_MM - 3.0)), 0)
    dy = np.maximum(np.maximum(3.0 - y, y - (CARD_H_MM - 3.0)), 0)
    return (x >= 0) & (x <= CARD_W_MM) & (y >= 0) & (y <= CARD_H_MM) & (np.hypot(dx, dy) <= 3.0)


def _card_mask(loc):
    """轉正影像裡的卡片範圍。回傳 (整張卡, 往內縮安全距離後拿來分析的範圍)。有 loc 就用量到的外緣，沒有就用名義外形。"""
    mask, safe = None, EDGE_SAFE_NOMINAL_MM
    if loc is not None:
        try:
            from . import card
            mask, safe = np.asarray(card.card_mask(loc, PPM, MARGIN_MM), bool), EDGE_SAFE_MM
        except Exception:                                       # card.py 還在改：介面不同就退回名義外形
            mask = None
    if mask is None or mask.shape != _size()[::-1]:
        mask, safe = _nominal_mask(), EDGE_SAFE_NOMINAL_MM
    r = int(round(safe * PPM))
    return mask, cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


FRAME_RUN_MM = 3.0    # 印刷框沿邊的輪廓：每個位置取前後共 3 mm 的中位數。不到 1.5 mm 長的東西（污漬、白點）動不了它，
                      # 比 3 mm 長的才算印刷。實測正面影片：左上角進化前頭像的圖框在 y 4–12 mm 把左邊框從 2.75 mm 縮到 1.5–1.9 mm，
                      # 只用一個中位數寬度時那裡出一個假污漬（−21.9 L*）和兩條假壓痕；背面最大的白點 0.6 mm，四邊輪廓和寬度差不到 0.07 mm


def _border_width(lab):
    """四邊的邊框寬度 mm（名義外緣到印刷框），和沿著邊每個位置的寬度。回傳 (寬度 dict, 輪廓 dict)。
    找不到清楚的印刷框（滿版卡）的那一邊寬度是 0。

    每個位置從外緣 1.2 mm 處往內找第一個顏色突然變化的地方（相隔 0.25 mm 的色差 > 10）。
    用「突然變化」而不是「和邊框顏色差多少」：手的陰影會讓邊框顏色慢慢變，但不會突然變。
    寬度 = 中段 60% 的中位數。輪廓 = 沿邊的移動中位數，再取前後 0.5 mm 的最小值，而且不超過寬度：
    印刷框歪斜、圖框局部伸進邊框的地方，輪廓會跟著變窄。輪廓的索引是沿著邊的像素（上下邊是 x，左右邊是 y）。
    """
    out, prof = {}, {}
    g = int(0.125 * PPM)
    for side in ("top", "right", "bottom", "left"):
        img = {"top": lab, "bottom": lab[::-1], "left": lab.transpose(1, 0, 2), "right": lab.transpose(1, 0, 2)[::-1]}[side]
        m0 = int(MARGIN_MM * PPM)
        strip = cv2.GaussianBlur(np.ascontiguousarray(img[m0:m0 + int(9 * PPM)]), (0, 0), 1.0)
        step = np.zeros(strip.shape[:2], bool)
        step[g:-g] = np.linalg.norm(strip[2 * g:] - strip[:-2 * g], axis=2) > 10.0
        step[:int(1.2 * PPM)] = False
        first = np.where(step.any(0), step.argmax(0), -1)
        mid = first[int(len(first) * 0.2):int(len(first) * 0.8)]
        ok = mid[mid > 0]
        good = len(ok) > 0.5 * len(mid) and np.percentile(ok, 75) - np.percentile(ok, 25) < 0.6 * PPM
        out[side] = float(np.median(ok) / PPM) if good else 0.0
        run = ndi.median_filter(np.where(first > 0, first, strip.shape[0]) / PPM, size=int(FRAME_RUN_MM * PPM), mode="nearest")
        prof[side] = np.minimum(ndi.minimum_filter1d(run, size=int(PPM) + 1, mode="nearest"), out[side])
    return out, prof


def _zones(mask, border):
    """每個像素的分區編號：0 卡外、1 角、2 邊、3 邊框、4 卡面。"""
    w, h = _size()
    x = np.arange(w)[None, :] / PPM - MARGIN_MM
    y = np.arange(h)[:, None] / PPM - MARGIN_MM
    d = {"left": x, "right": CARD_W_MM - x, "top": y, "bottom": CARD_H_MM - y}
    z = np.full((h, w), 4, np.uint8)
    for s in d:
        z[np.broadcast_to(d[s] < border[s] - 0.2, z.shape)] = 3
    edge = np.minimum(np.minimum(d["left"], d["right"]), np.minimum(d["top"], d["bottom"]))
    z[np.broadcast_to(edge < EDGE_ZONE_MM, z.shape)] = 2
    z[np.broadcast_to((np.minimum(d["left"], d["right"]) < CORNER_MM) & (np.minimum(d["top"], d["bottom"]) < CORNER_MM), z.shape)] = 1
    z[~mask] = 0
    return z


ZONES = {1: "corner", 2: "edge", 3: "border", 4: "surface"}

BAND_SAFE_MM = 0.4    # 均勻邊框帶 = 判定範圍內、離印刷框至少 0.4 mm。實測兩段影片的合成圖：顏色在印刷框前 0.19–0.31 mm 開始變，
                      # 印刷框沿邊的位置起伏 0.06–0.12 mm，合計約 0.4


def _band(mask, profile):
    """均勻邊框帶：判定範圍內、離印刷框至少 BAND_SAFE_MM 的地方。印刷框用 _border_width 量到的沿邊輪廓（幾何），
    不用「顏色像不像邊框」來決定。帶內「本來就沒有印刷」，所以在這裡看到的點不能當成印刷壓掉。找不到印刷框的那一邊沒有帶。"""
    w, h = _size()
    x = np.arange(w)[None, :] / PPM - MARGIN_MM
    y = np.arange(h)[:, None] / PPM - MARGIN_MM
    band = np.zeros((h, w), bool)
    for s, d in (("left", x), ("right", CARD_W_MM - x), ("top", y), ("bottom", CARD_H_MM - y)):
        lim = profile[s] - BAND_SAFE_MM
        if profile[s].any():                                     # 全是 0 = 這一邊找不到印刷框
            band |= d < (lim[:, None] if s in ("left", "right") else lim[None, :])
    return band & mask


# ---------------------------------------------------------------- 每一格：卡片外緣是不是還在照片量到的位置

EDGE_STEP = 15.0      # 「一條清楚的界線」：相隔 0.25 mm 的色差（Lab）超過 15。實測照片的外緣 30–87、影片裡乾淨的外緣中位數 12–60
EDGE_MAX_MM = 1.5     # 外緣往內移最多找到 1.5 mm。實測影片裡外緣往內移最多的一段：中位數 1.06 mm、最多的 10% 格 1.44 mm
EDGE_MIN_MM = 0.15    # 離照片量到的外緣不到 0.15 mm 的界線不算移動（對齊誤差、模糊）。實測改成 0.3 時四段影片的結果完全一樣
EDGE_BAND_DE = 15.0   # 界線外側（照片外緣到界線之間）和內側 0.1–0.5 mm 的色差要超過 15，才算外側不是卡面。
                      # 擋住卡邊的手指、跑進來的背景：26–43；指甲痕這種卡面上的線，外側內側都是卡面
EDGE_LIT_DL = 15.0    # 內側比沒反光時亮 15 L* 以上、外側和沒反光時差不到 EDGE_BAND_DE / 2：是反光的邊界（彎起來的卡邊不反光），不是外緣


def _side_view(a, side):
    """把陣列轉成「每一列 = 沿著這一邊的一個位置，欄 = 從卡外往卡內」。回傳的是 view，寫進去就是寫回原陣列。"""
    return {"left": a, "right": a[:, ::-1], "top": a.swapaxes(0, 1), "bottom": a[::-1].swapaxes(0, 1)}[side]


def _edge_lab(u8, side, rows, idx):
    s = np.take_along_axis(_side_view(u8, side)[rows], idx[..., None], 1)
    return cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(s).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab), (0, 0), 1.0)


def _span_mean(lab, a, b):
    """每一列 lab[i, a[i]:b[i]] 的平均（b > a）。"""
    c = np.concatenate([np.zeros_like(lab[:, :1]), np.cumsum(lab, 1)], 1)
    r, a, b = np.arange(len(lab)), np.clip(a, 0, lab.shape[1] - 1), np.clip(b, 1, lab.shape[1])
    return (c[r, b] - c[r, a]) / np.maximum(b - a, 1)[:, None]


def _edge_moves(stack, ref_rect, alb, full, outside=None):
    """每一格（和合成圖）卡片外緣在哪裡：手指壓在卡邊上、卡邊翹起來時，影片裡的外緣會比照片量到的往內移，
    那一段的背景、手指、切邊就跑進了判定範圍，濾波器會把它當成一條和邊平行的長線（假摺痕）。

    做法（四邊各自做，沿邊每個位置）：從照片外緣往內 EDGE_MIN_MM–EDGE_MAX_MM 找最裡面一條清楚的界線（照片同一個位置沒有的；
    照片也有的是印刷）；界線外側和內側顏色不同才算外緣移動；外側沒變、內側變亮的是反光的邊界，不算。
    回傳 (合成圖用的 h×w bool, 每一格的 N×h×w bool)：True = 離這一格自己的外緣不到 EDGE_SAFE_MM，這一格在這裡不判。
    """
    n = len(stack)
    h, w = full.shape
    bad_alb, bad = np.zeros((h, w), bool), np.zeros((n, h, w), bool)
    j0 = -int(0.5 * PPM)
    offs = np.arange(j0, int((EDGE_MAX_MM + 0.6) * PPM))
    g, jmin, jmax = 2, int(round(EDGE_MIN_MM * PPM)), int(round(EDGE_MAX_MM * PPM))
    for side in ("top", "right", "bottom", "left"):
        fo = _side_view(full, side)
        rows = np.nonzero(fo.any(1))[0]
        x0 = np.argmax(fo[rows], 1)
        idx = np.clip(x0[:, None] + offs[None, :], 0, fo.shape[1] - 1)
        J = np.arange(len(offs))[None, :]
        step = lambda lab: np.pad(np.linalg.norm(lab[:, 2 * g:] - lab[:, :-2 * g], axis=-1), ((0, 0), (g, g)))
        Gr = step(_edge_lab(ref_rect, side, rows, idx))
        eref = np.argmax(Gr[:, :-j0 * 2 + 1], 1)                    # 照片的外緣：名義外緣 ±0.5 mm 內最清楚的界線
        printed = ndi.maximum_filter1d((Gr >= EDGE_STEP).astype(np.uint8), 5, axis=1) > 0
        ok = (J >= eref[:, None] + jmin) & (J <= eref[:, None] + jmax) & ~printed
        la = _edge_lab(alb, side, rows, idx)

        def moved(lab, out=None, frame=True):
            cand = ok & (step(lab) >= EDGE_STEP)
            if out is not None:                                          # 這一列有跑出畫面的像素：量不到，不算
                cand &= ~np.take_along_axis(_side_view(out, side)[rows], idx, 1).any(1)[:, None]
            e = np.where(cand.any(1), np.argmax(np.where(cand, J, -1), 1), -1)
            a, b = eref + g, np.maximum(e - g, eref + g + 1)
            outer, inner = _span_mean(lab, a, b), _span_mean(lab, e + g, e + 4 * g)
            yes = (e > 0) & (np.linalg.norm(outer - inner, axis=1) >= EDGE_BAND_DE)
            if frame:                                                    # 合成圖沒有反光
                lit = inner[:, 0] - _span_mean(la, e + g, e + 4 * g)[:, 0] >= EDGE_LIT_DL
                same = np.linalg.norm(outer - _span_mean(la, a, b), axis=1) < EDGE_BAND_DE / 2
                yes &= ~(lit & same)
            d = ndi.median_filter(np.where(yes, e - eref, 0), size=int(PPM) + 1, mode="nearest")   # 沿邊 1 mm 的中位數：零星的一兩個位置不算
            # 中位數會把一段的兩頭各吃掉 0.5 mm。試過再往兩頭補回 0.5 mm：兩頭的淡污漬（2 個）不見了、舊正面的殘留點 6.8 → 5.3，
            # 但新正面離邊 2 mm 的假壓痕 4.0 → 6.4、變長成 6.3 mm、排第 1（排除區的邊界貼著卡邊被手指壓彎的亮暗漸層），所以不補
            lim = np.where(d > 0, x0 + j0 + eref + d + int(round(EDGE_SAFE_MM * PPM)), 0)
            return np.arange(fo.shape[1])[None, :] < lim[:, None]

        _side_view(bad_alb, side)[rows] |= moved(la, frame=False)
        for k in range(n):
            _side_view(bad[k], side)[rows] |= moved(_edge_lab(stack[k], side, rows, idx), None if outside is None else outside[k])
    return bad_alb, bad


# ---------------------------------------------------------------- 合成沒有反光的卡面

def _linear(u8):
    """sRGB uint8 → 線性亮度 Y（0–1）。反光是在線性亮度上「加」一層白光，所以扣印刷要在線性亮度上做。"""
    lut = np.arange(256) / 255.0
    lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return 0.2126 * lut[u8[..., 0]] + 0.7152 * lut[u8[..., 1]] + 0.0722 * lut[u8[..., 2]]


def _equalise(stack, mask):
    """把每一格調到同一個曝光（原地改）。相機看到反光會自動調暗，兩張照片的曝光也不一樣；
    不調的話「沒反光的卡面」會整張取自比較暗的那一格，連它的反光一起。

    每格的倍率 = 這一格和「每個像素各格最暗值」的比值的第 10 百分位（最沒反光的地方），在線性光上除掉。
    """
    q = lambda f: cv2.GaussianBlur(_small(_linear(f), QUARTER), (0, 0), 2.0)
    m_q = _small(mask.astype(np.float32), QUARTER) > 0.999
    Ys = np.stack([q(f) for f in stack])
    base = np.maximum(Ys.min(0), 1e-3)[m_q]
    lin = np.arange(256) / 255.0
    lin = np.where(lin <= 0.04045, lin / 12.92, ((lin + 0.055) / 1.055) ** 2.4)
    for k in range(len(stack)):
        g = max(float(np.percentile(Ys[k][m_q] / base, 10)), 1.0)
        v = lin / g
        lut = np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)
        stack[k] = np.clip(lut * 255 + 0.5, 0, 255).astype(np.uint8)[stack[k]]
    return stack


def _albedo(stack, bad=None):
    """每個像素把各格照亮度排序，取第 5–25 百分位那幾格的平均：避開反光（亮）和偶爾的陰影（最暗的 5%）。
    實測影片裡同一個位置最多有 72% 的格在反光裡（64 格有 46 格），取到第 45 百分位會把壓痕的亮暗線留在合成圖上。

    只有 2–3 格時就是取比較暗的那一格。排序用模糊過的亮度，選出來的格在空間上才連續。
    bad（N×h×w bool，可省略）：這一格在這裡看到的不是卡面（跑出畫面、外緣移進來），排到最後、不拿來平均；
    一格都不能用的像素照舊平均。
    """
    n = len(stack)
    lo = int(0.05 * n)
    hi = max(lo + 1, int(0.25 * n))
    Ls = np.stack([cv2.GaussianBlur(_linear(f), (0, 0), 1.5) for f in stack])
    if bad is not None:
        Ls[bad] = np.inf
    idx = np.argpartition(Ls, (lo, hi - 1), axis=0)[lo:hi] if n > 1 else np.zeros((1,) + Ls.shape[1:], np.intp)
    del Ls
    w = np.ones(idx.shape, np.float32) if bad is None else (~np.take_along_axis(bad, idx, 0)).astype(np.float32)
    w[:, w.sum(0) == 0] = 1.0
    rgb = np.stack([(np.take_along_axis(stack[..., c], idx, 0) * w).sum(0) / w.sum(0) for c in range(3)], -1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 每一格扣掉印刷 → 表面形狀的證據

SHRINKS = (1,)        # 只用 16 px/mm 一個尺度。試過再加縮 4 倍、縮 8 倍兩個粗尺度（想抓 2 mm 以上的凹痕）：
                      # 模擬和真實影片的候選完全一樣，因為粗尺度下卡面幾乎到處都是印刷（可判面積 0–1%），所以拿掉。
                      # 下面的視窗都用 px 表示；程式照「每個尺度用同一套」寫，要加尺度只要改這裡
QUARTER = 4           # 反光量、顏色檢查用的解析度：縮 4 倍
WIN_PX = 6.0          # 扣印刷的視窗 σ（0.375 mm）
NORM_PX = 32.0        # 用附近（σ 2 mm）的平均起伏當單位：反光裡卡面本身的細顆粒。痕跡要比顆粒明顯才算
BASE_PX = 48.0        # 「和附近比」的附近：σ 3 mm
EPS_VAR = 1e-5        # 印刷對比的變異數低於這個就當成沒有印刷（線性亮度 0.003 ≈ 深藍邊框上 1 個 L*）
LINE_PX = 25          # 線狀濾波器長度（1.5 mm）
BLOB_PX = 3           # 圓點濾波器 σ（0.19 mm）：面積和線差不多，雜訊水準相近
N_ORIENT = 16         # 16 個方向（每 11.25 度）：線在相鄰方向之間最多掉 5% 的反應
TOP_SHARE = 0.2       # 同一個位置最強的 20% 格取平均（64 格取 13 格）：只出現幾格的東西（反光邊緣掃過）不算。
                      # 實測背面影片指甲痕兩段的分數：5% → 7.3 / 6.4，10% → 8.3 / 7.2，20% → 9.9 / 7.9，30% → 9.1 / 7.4
PRINT_E0 = 4.5        # 印刷對比（L*）到 4.5 時「這裡有印刷」= 0.5。實測均勻邊框 0.1–0.6、標誌輪廓 3–12；
                      # 試過 3 / 4.5 / 6 / 9：6 以上背面的漩渦印刷紋開始進候選，4.5 沒有，可判面積比 3 多 11 個百分點
PRINT_LINE_E0 = 2.0   # 線狀印刷的反應到 2.0 時 = 0.5。實測均勻邊框 0.1–0.4、指甲痕處 0.26–0.43、
                      # 印刷的漩渦紋 2.1–3.2、正面的淡分隔線 1.5–9.9
OCCLUDED_DE = 12.0    # 顏色不能用「卡面顏色 + 白色反光」解釋、差超過 12（Lab a,b）：被手指擋住，或是閃膜在變色
PURER_T = -1.0        # 顏色可以比合成圖「更純」（往反光顏色的反方向）到 1 倍：亮色邊框的合成圖本身還留著一層淡反光。
                      # 實測正面影片：黃邊框沒反光的格比合成圖更黃（b 62–70 對 52），原本不允許時左、右邊框有 37%、22% 被當成閃膜；
                      # 邊框帶內量到最多 −0.46 倍，取 −1.0 留一倍餘裕。−0.5 / −1 / −2 時整張卡的閃膜比例是 11.4% / 9.9% / 9.5%
LIT_Y = 0.02          # 平滑後的線性亮度比沒反光時高 0.02 以上 = 反光有掃到這裡。0.02 約等於深藍邊框本身的亮度（亮一倍）；
                      # 真實影片裡反光的增加量是 0.31–0.38。這個值沒有另外做過比較實驗


def _kernels():
    c = LINE_PX // 2
    out = []
    for t in np.arange(N_ORIENT) * np.pi / N_ORIENT:
        k = np.zeros((LINE_PX, LINE_PX), np.float32)
        p = (int(round(c - c * np.cos(t))), int(round(c - c * np.sin(t))))
        cv2.line(k, p, (2 * c - p[0], 2 * c - p[1]), 1.0, 1)
        out.append(k / k.sum())
    g = cv2.getGaussianKernel(6 * BLOB_PX + 1, BLOB_PX)
    return out + [(g @ g.T).astype(np.float32)]                  # 最後一個是圓點：凹痕不是線


KERNELS = _kernels()


def _response(z):
    """線狀 + 圓點濾波器組的最大反應（絕對值）。"""
    out = np.abs(cv2.filter2D(z, -1, KERNELS[0]))
    for k in KERNELS[1:]:
        np.maximum(out, np.abs(cv2.filter2D(z, -1, k)), out=out)
    return out


def _small(x, shrink):
    if shrink == 1:
        return x
    return cv2.resize(x, None, fx=1.0 / shrink, fy=1.0 / shrink, interpolation=cv2.INTER_AREA)


def _mblur(x, m, bm, s):
    """只用卡面內的像素做高斯平均（m：0/1 遮罩，bm：遮罩本身模糊後的值）。"""
    return cv2.GaussianBlur(x * m, (0, 0), s) / bm


def _print_expected(La, Lref, m, bm):
    """「這裡本來就有印刷」的程度 0–1。兩種量法取大的：
      點：L* 帶通的絕對值（清楚的輪廓、文字）
      線：同一組濾波器在印刷上的反應（很淡但連續的印刷線條，雜訊沿線平均掉以後才看得出來）
    印刷在合成圖和參考照片上都看得到，所以兩張各算一次取小的：只在合成圖出現的（壓痕留下的淡影）、
    只在照片出現的（雜訊）都不算印刷。最後往外擴 2 px（對齊誤差）。
    """
    bml = np.maximum(cv2.GaussianBlur(m, (0, 0), 1.0), 1e-3)
    point, line = [], []
    for L in (La, Lref):
        bp = (_mblur(L, m, bml, 1.0) - _mblur(L, m, bm, WIN_PX)) * m
        point.append(np.abs(bp))
        line.append(_response(bp))
    k5 = np.ones((5, 5), np.uint8)
    e, el = cv2.dilate(np.minimum(*point), k5), cv2.dilate(np.minimum(*line), k5)
    return np.maximum(e * e / (e * e + PRINT_E0 ** 2), el * el / (el * el + PRINT_LINE_E0 ** 2)).astype(np.float32)


def _prep(Ya, La, Lref, mask, shrink):
    """一個尺度要重複用的東西：遮罩、albedo 的局部平均和變異數、「這裡有印刷」的程度。"""
    mask = _small(mask.astype(np.float32), shrink) > 0.999
    m = mask.astype(np.float32)
    bm1 = np.maximum(cv2.GaussianBlur(m, (0, 0), 1.0), 1e-3)
    I = _mblur(_small(Ya, shrink), m, bm1, 1.0) * m             # 連這一步也只用卡面內的像素：粗尺度的 1 px 是 0.25–0.5 mm，
    bm = np.maximum(cv2.GaussianBlur(m, (0, 0), WIN_PX), 1e-3)  # 不遮的話卡片外面的背景會滲進邊緣（實測右邊緣出現假候選）
    mI = _mblur(I, m, bm, WIN_PX)
    return {"m": m, "mask": mask, "I": I, "bm": bm, "bm1": bm1, "mI": mI, "shrink": shrink,
            "vI": np.maximum(_mblur(I * I, m, bm, WIN_PX) - mI * mI, 0),
            "bmn": np.maximum(cv2.GaussianBlur(m, (0, 0), NORM_PX), 1e-3),
            "print": _print_expected(_small(La, shrink), _small(Lref, shrink), m, bm)}


def _residual(Y, p, bad=None):
    """這一格的線性亮度扣掉「印刷 × 局部增益 + 局部平均」以後剩下的，和附近的平均起伏。

    就是以 albedo 為導引的 guided filter 的殘差：有印刷的地方印刷被扣掉（包含反光讓印刷對比變淡），
    沒印刷的地方等於高通。對齊差 1 px 以內的印刷邊緣用 3×3 的上下界容忍。
    bad（全解析度 bool，可省略）：這一格在這裡看到的不是卡面。所有的局部平均都當它在卡外（和卡外一樣不滲進來）。
    """
    if bad is not None and bad.any():
        m = p["m"] * (_small(bad.astype(np.float32), p["shrink"]) == 0)
        bm = np.maximum(cv2.GaussianBlur(m, (0, 0), WIN_PX), 1e-3)
        I = p["I"] * m
        mI = _mblur(I, m, bm, WIN_PX)
        p = dict(p, m=m, bm=bm, I=I, mI=mI, bm1=np.maximum(cv2.GaussianBlur(m, (0, 0), 1.0), 1e-3),
                 vI=np.maximum(_mblur(I * I, m, bm, WIN_PX) - mI * mI, 0),
                 bmn=np.maximum(cv2.GaussianBlur(m, (0, 0), NORM_PX), 1e-3))
    m, bm = p["m"], p["bm"]
    P = _mblur(_small(Y, p["shrink"]), m, p["bm1"], 1.0) * m
    mP = _mblur(P, m, bm, WIN_PX)
    a = (_mblur(P * p["I"], m, bm, WIN_PX) - mP * p["mI"]) / (p["vI"] + EPS_VAR)
    q = mP + a * (p["I"] - p["mI"])
    k3 = np.ones((3, 3), np.uint8)
    r = (P - np.clip(P, cv2.erode(q, k3), cv2.dilate(q, k3))) * m
    return r, _mblur(np.abs(r), m, p["bmn"], NORM_PX)


def _push_top(buf, x):
    """buf：目前最大的 K 張（由大到小）。把 x 插進去。"""
    for j in range(len(buf)):
        big = np.maximum(buf[j], x)
        x = np.minimum(buf[j], x)
        buf[j] = big


def _off_colour(lab_small, alb_small, spec_ab):
    """這一格哪些地方的顏色不在「卡面顏色 → 反光顏色」這條線附近：被手指擋住，或是閃膜在變色。
    線往「比合成圖更純」的方向延長 PURER_T 倍。"""
    ab, a0 = lab_small[..., 1:], alb_small[..., 1:]
    v = spec_ab[None, None, :] - a0
    t = np.clip(np.sum((ab - a0) * v, -1) / np.maximum(np.sum(v * v, -1), 1e-6), PURER_T, 1)
    d = np.linalg.norm(ab - (a0 + t[..., None] * v), axis=-1)
    return d > OCCLUDED_DE


def _lighting(stack, alb, m_q, bad_q=None):
    """每一格（縮 4 倍）：反光量（線性亮度比沒反光時多多少）、哪裡顏色不對。回傳 (glare N×h×w, off N×h×w bool)。
    bad_q：這一格在這裡看到的不是卡面（已經另外排除），不算成變色。"""
    mf = m_q.astype(np.float32)[..., None]                       # 只用卡面內的像素平均：卡片外的背景每格不同，混進來會被當成變色
    bm = np.maximum(cv2.GaussianBlur(mf, (0, 0), 1.0), 1e-3)[..., None]
    lab = lambda u8: cv2.cvtColor(cv2.GaussianBlur(_small(u8, QUARTER).astype(np.float32) * mf, (0, 0), 1.0) / bm / 255.0, cv2.COLOR_RGB2Lab)
    Ya = cv2.GaussianBlur(_small(_linear(alb), QUARTER), (0, 0), 2.0)
    glare, labs = [], []
    for u8 in stack:
        Ys = cv2.GaussianBlur(_small(_linear(u8), QUARTER), (0, 0), 2.0)
        gain = np.percentile((Ys / np.maximum(Ya, 1e-3))[m_q], 10)          # 曝光不同：用最沒反光的 10% 對齊
        glare.append(Ys / max(gain, 1e-3) - Ya)
        labs.append(lab(u8))
    glare = np.stack(glare)
    strong = (glare.max(0) > 0.15) & m_q
    spec = np.array([0.0, 0.0])
    if strong.sum() > 500:                                       # 反光的顏色：最亮的反光處的 a,b 中位數
        ab = np.take_along_axis(np.stack(labs)[..., 1:], np.argmax(glare, 0)[None, ..., None], 0)[0]
        spec = np.median(ab[strong], 0)
    alb_lab = lab(alb)
    off = np.stack([_off_colour(o, alb_lab, spec) for o in labs]) & m_q
    return glare, off if bad_q is None else off & ~bad_q


def _relief(stack, alb, ref_rect, mask, bad=None):
    """所有格 → 每個尺度的證據。回傳 dict：scales（每個尺度的 top / seen / best / print / mask）、
    lit_frames、valid_frames、off_share（縮 4 倍的圖）、k_top。
    bad（N×h×w bool，可省略）：每一格不判的地方（跑出畫面、離這一格自己的外緣不到 EDGE_SAFE_MM），那一格在那裡沒有證據。"""
    n = len(stack)
    k_top = max(1, int(round(TOP_SHARE * n)))
    Ya, La, Lref = _linear(alb), _lightness(alb), _lightness(ref_rect)
    scales = [_prep(Ya, La, Lref, mask, s) for s in SHRINKS]
    m_q = _small(mask.astype(np.float32), QUARTER) > 0.999
    bad_q = None if bad is None else np.stack([_small(b.astype(np.float32), QUARTER) > 0 for b in bad])
    glare, off = _lighting(stack, alb, m_q, bad_q)
    k9 = np.ones((9, 9), np.uint8)                               # 往外擴 1 mm
    occ = np.stack([cv2.dilate(o.astype(np.uint8), k9) > 0 for o in off])
    if bad_q is not None:
        occ |= bad_q

    # 第一輪：每格每個尺度的殘差和起伏（要先看過所有格才知道「沒反光時的起伏」有多大）
    res, amp = [[] for _ in scales], [[] for _ in scales]
    for k, u8 in enumerate(stack):
        Y = _linear(u8)
        for s, p in enumerate(scales):
            r, a = _residual(Y, p, None if bad is None else bad[k])
            res[s].append(r.astype(np.float16))
            amp[s].append(_small(a, QUARTER) if p["shrink"] == 1 else a)   # 起伏很平滑，細尺度存縮小的就夠

    # 第二輪：除以起伏 → 濾波器組 → 每個位置最強的幾格取平均
    out = {"k_top": k_top, "lit_frames": ((glare > LIT_Y) & ~occ).sum(0), "valid_frames": (~occ).sum(0),
           "off_share": off.mean(0), "scales": []}
    for s, p in enumerate(scales):
        a_all = np.stack(amp[s])
        floor = 2.0 * float(np.percentile(a_all[:, ::3, ::3], 10))   # 沒反光的地方的起伏 = 相機雜訊；低於 2 倍的不放大
        shape = p["m"].shape
        buf = [np.zeros(shape, np.float32) for _ in range(k_top)]
        seen, best, best_v = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8), np.zeros(shape, np.float32)
        for k in range(n):
            a = cv2.resize(a_all[k], shape[::-1], interpolation=cv2.INTER_LINEAR) if p["shrink"] == 1 else a_all[k]
            ok = cv2.resize(occ[k].astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) == 0
            if bad is not None:
                ok &= _small(bad[k].astype(np.float32), p["shrink"]) == 0
            resp = _response(res[s][k].astype(np.float32) / np.maximum(a, max(floor, 1e-6)) * ok)
            seen += resp > 4.0 * float(np.median(resp[p["mask"]]))
            better = resp > best_v
            best[better] = k
            np.maximum(best_v, resp, out=best_v)
            _push_top(buf, resp)
        out["scales"].append({"top": np.mean(buf, 0), "seen": seen, "best": best, "print": p["print"],
                              "mask": p["mask"], "shrink": p["shrink"]})
        res[s] = amp[s] = None
    return out


# ---------------------------------------------------------------- 證據圖 → 候選

Z_THR = 6.0           # 證據圖（比周圍高幾個標準差）的峰值超過 6.0 才算候選。模擬 6 張乾淨卡片的假候選：門檻 4.5 每張 3–10 個、
                      # 5.0 每張 1–4 個、6.0 每張 0–3 個（平均 1 個）、9.0 是 0 個；都是卡面顆粒自己的極端值（見 REPORT.md）
Z_GROW = 3.0          # 候選從 Z_THR 的核心往外長到 3.0（同一條線中間變淡的地方不要斷成好幾段）
BASE_CLIP = 95.0      # 見 _local_z。實測背面影片指甲痕兩段的分數：截在 99.5 → 8.9 / 7.8，97 → 11.0 / 9.6，95 → 11.6 / 10.2，
                      # 90 → 12.9 / 11.3（90 時多出一個印刷殘留的候選）
MIN_LEN_MM = 0.8      # 候選最長邊至少 0.8 mm（更短的在 1080p 影片裡不到 12 px，分不出是顆粒還是痕跡）
MAX_CANDIDATES = 40


def _local_z(top, ok, plain):
    """和附近比：這個位置的反應比周圍（σ 48 px）的平均高出幾個標準差。

    反光掃過比較多格的地方、印刷殘留比較多的地方，基準本來就比較高，所以基準要取局部的，不能全卡共用一個。
    算基準前先把反應截在「沒印刷的地方」的第 BASE_CLIP 百分位：痕跡本身不會把自己附近的基準拉高。
    """
    if ok.sum() < 100:
        return np.zeros_like(top)
    m = ok.astype(np.float32)
    v = top[ok & plain] if (ok & plain).sum() > 100 else top[ok]
    t = np.minimum(top, np.percentile(v, BASE_CLIP))
    bm = np.maximum(cv2.GaussianBlur(m, (0, 0), BASE_PX), 1e-3)
    mu = _mblur(t, m, bm, BASE_PX)
    sd = np.sqrt(np.maximum(_mblur(t * t, m, bm, BASE_PX) - mu * mu, 0))
    sd = np.maximum(sd, 0.5 * float(np.median(sd[ok])))
    return np.where(ok, (top - mu) / sd, 0).astype(np.float32)


def _relief_map(rel, swept_q, band=None):
    """各尺度合成一張證據圖（單位：比周圍高幾個標準差，已乘上「這裡不是印刷」的程度）。

    swept_q：縮 4 倍的「反光有掃到」遮罩。band：均勻邊框帶（全解析度），帶內「這裡有印刷」一律當 0：
    那裡的亮點是卡片上的東西（污漬、白點），不是印刷，不能拿來把同一個位置的壓痕壓掉。
    回傳 dict：z（合成）、raw（壓印刷前）、seen、best、print（都是全解析度）。
    """
    w, h = _size()
    up = lambda x, inter=cv2.INTER_LINEAR: cv2.resize(x, (w, h), interpolation=inter)
    out = None
    for sc in rel["scales"]:
        ok = sc["mask"] & (cv2.resize(swept_q.astype(np.uint8), sc["mask"].shape[::-1], interpolation=cv2.INTER_NEAREST) > 0)
        raw = _local_z(sc["top"], ok, sc["print"] < 0.2)
        pr = up(sc["print"]) if band is None else np.where(band, 0, up(sc["print"])).astype(np.float32)
        cur = {"z": up(raw) * (1 - pr) ** 2, "raw": up(raw), "print": pr,
               "seen": up(sc["seen"], cv2.INTER_NEAREST), "best": up(sc["best"], cv2.INTER_NEAREST)}
        if out is None:
            out = cur
        else:
            win = cur["z"] > out["z"]
            for key in ("seen", "best", "z"):
                out[key] = np.where(win, cur[key], out[key])
            out["raw"] = np.maximum(out["raw"], cur["raw"])       # print 留細尺度的：回報用
    return out


def _describe(region, sl, m, zones):
    """一個連通區 → 候選 dict。"""
    ys, xs = sl
    yy, xx = np.nonzero(region)
    pts = np.stack([xx, yy], 1).astype(np.float64)
    lam = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(pts.T) + 1e-6 * np.eye(2)), 1e-6)) if len(pts) > 2 else np.array([0.3, 0.3])
    length, width = 4.0 * lam[1] / PPM, 4.0 * lam[0] / PPM       # 均勻分布的線段：全長 ≈ 3.46σ，取 4σ
    zv = m["zs"][sl][region]
    peak = np.unravel_index(int(np.argmax(np.where(region, m["zs"][sl], -1))), region.shape)
    zone = ZONES.get(int(zones[ys.start + peak[0], xs.start + peak[1]]), "surface")
    printed = float(np.mean(m["print"][sl][region]))
    flat = m["flat"][sl][region]
    contrast = float(flat[np.argmax(np.abs(flat))])
    if length < POINT_MM and length < 3.0 * width:
        kind = KIND_UNSURE                                       # 只是一個點：見 KIND_UNSURE 的說明
    else:
        kind = "crease" if length >= 8.0 and length >= 4.0 * width else "scratch" if (length >= 3.0 * width and printed > 0.3) else "pressure mark / dent"
    x_mm = (xs.start + xs.stop - 1) / 2.0 / PPM - MARGIN_MM
    y_mm = (ys.start + ys.stop - 1) / 2.0 / PPM - MARGIN_MM
    return {"id": "sweep-%s-x%03d-y%03d" % (zone, round(x_mm * 10), round(y_mm * 10)),
            "x_mm": float(x_mm), "y_mm": float(y_mm),
            "w_mm": float((xs.stop - xs.start) / PPM), "h_mm": float((ys.stop - ys.start) / PPM),
            "zone": zone, "kind": kind, "class": "unsure" if kind == KIND_UNSURE else "damage",
            "strength": float(zv.mean() * np.sqrt(len(zv) / PPM ** 2)),
            "peak": float(zv.max()), "anomaly_strength": float(m["raw"][sl][region].mean()), "print_expected": printed,
            "contrast": contrast,
            "size_mm": float(length), "width_mm": float(width),
            "n_frames_seen": int(m["seen"][sl][region].max()),
            "best_frame": int(m["best"][ys.start + peak[0], xs.start + peak[1]]), "glare": False, "source": "sweep"}


def _candidates(m, zones, k_top):
    """m：_relief_map 的結果。強度 = 區域內平均分數 × √面積（mm²）。"""
    m["zs"] = cv2.GaussianBlur(m["z"], (0, 0), 1.0)
    lb, n = ndi.label(m["zs"] > Z_GROW)
    peak = ndi.maximum(m["zs"], lb, np.arange(1, n + 1)) if n else []
    out = []
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        if peak[j - 1] < Z_THR:
            continue
        c = _describe(lb[sl] == j, sl, m, zones)
        if c["size_mm"] >= MIN_LEN_MM:
            c["_region"] = (sl, lb[sl] == j)                    # 給 _frame_line 量「候選碰到印刷框的地方」；它用完就拿掉（候選要存成 JSON）
            out.append(c)
    out.sort(key=lambda c: -c["strength"])
    for c in out:
        c["confidence"] = "高" if c["peak"] >= 1.5 * Z_THR and c["n_frames_seen"] >= k_top else "中" if c["n_frames_seen"] >= max(1, k_top // 2) else "低"
    return out[:MAX_CANDIDATES]


FRAME_GAP_MM = 0.1    # 候選往卡內的那一端離「邊框帶的內緣」（印刷框 − BAND_SAFE_MM）不到 0.1 mm（兩邊都算：|gap| ≤ 0.1）= 停在帶的內緣上。
                      # 第 5c 輪改成兩邊：第 5b 輪只有 gap ≤ 0.1，沒有下限，越過印刷框、或整個在框裡面的壓痕也會被當成「貼著框」
FRAME_ALONG = 2.0     # 而且候選沿著這一邊的長度至少是橫向寬度的 2 倍 = 沿著印刷框走的線（橫越印刷框的、圓的不算）
FRAME_LEAK_Z = 1.5    # 而且在候選碰到帶的內緣的那幾列，從帶的內緣到印刷框外 0.2 mm 這一條的證據（壓印刷前，平均）超過 1.5：證據一路延伸到印刷框上。
                      # 實測 8 段真實影片（OLD/NEW/UMB1/UMB2 正背面，out/build/wf5c/fix/frame_line_measure.txt）：
                      #   被改掉的 4 個（NEW 正面 (2.2, 27.6) 4.03、(60.7, 42.1) 3.98、(34.1, 2.2) 3.30，UMB1 正面 (62.3, 26.0) 3.20）：
                      #   gap −0.06–+0.01 mm、沿邊／橫向 3.25–6.00、碰到的那幾列的證據 3.02–6.31；
                      #   主人確認的指甲壓痕（OLD/NEW 背面上邊 29、35 mm）gap +0.51–+1.57（沒碰到帶的內緣），不受影響；
                      #   OLD 背面左邊 (1.2, 21.2) gap +0.19、沿邊／橫向 0.28；OLD 背面卡面 (50.2, 30.4) gap −11.31：都留著


def _frame_line(found, m, prof):
    """沿著印刷框、停在邊框帶內緣、而且在碰到帶內緣的地方證據一路延伸到印刷框上的「壓痕」：比較像印刷框的邊被反光照出來
    （顏色在框前 0.2–0.3 mm 就開始變，帶內又不扣印刷），改成「分不出來」。
    三個條件都要：|gap| ≤ FRAME_GAP_MM、沿著這一邊（FRAME_ALONG）、碰到的地方 leak > FRAME_LEAK_Z。
    就地修改 found，每個檢查過的候選加 frame_line = {side, gap_mm, along, leak_z}；_candidates 留下的 _region 一律拿掉。
    沒有 _region 的候選（測試直接給的 dict）用外框代替區域。"""
    for c in found:
        reg = c.pop("_region", None)
        if c["class"] != "damage":
            continue
        x, y, w, h = c["x_mm"], c["y_mm"], c["w_mm"], c["h_mm"]
        side = min((("left", x), ("right", CARD_W_MM - x), ("top", y), ("bottom", CARD_H_MM - y)), key=lambda kv: kv[1])[0]
        vert = side in ("left", "right")
        lo, hi = (y - h / 2, y + h / 2) if vert else (x - w / 2, x + w / 2)
        i0, i1 = (int(np.clip(round((v + MARGIN_MM) * PPM), 0, len(prof[side]) - 1)) for v in (lo, hi))
        pr = prof[side][i0:i1 + 1]
        if not pr.size or not pr.all():                       # 這一段找不到印刷框：沒有帶，不判
            continue
        frame = float(np.median(pr))
        end = frame - BAND_SAFE_MM
        inner = {"left": x + w / 2, "right": CARD_W_MM - (x - w / 2), "top": y + h / 2, "bottom": CARD_H_MM - (y - h / 2)}[side]
        gap = end - inner
        along = (h if vert else w) >= FRAME_ALONG * (w if vert else h)
        d0, d1 = end, frame + 0.2                              # 帶的內緣 → 印刷框外 0.2 mm，離這一邊的距離
        if reg is not None:                                    # 候選碰到這一條的地方（沿著邊的位置）：區域裡離這一邊 d0 − gap 到 d1 的像素
            sl, region = reg
            yy, xx = np.nonzero(region)
            px, py = (xx + sl[1].start) / PPM - MARGIN_MM, (yy + sl[0].start) / PPM - MARGIN_MM
            dist = {"left": px, "right": CARD_W_MM - px, "top": py, "bottom": CARD_H_MM - py}[side]
            pos = (yy + sl[0].start) if vert else (xx + sl[1].start)
            rows = np.unique(pos[(dist >= d0 - FRAME_GAP_MM) & (dist <= d1)])
        else:
            rows = np.arange(*(int(round((v + MARGIN_MM) * PPM)) for v in (lo, hi)))
        rows = rows[(rows >= 0) & (rows < m["raw"].shape[0 if vert else 1])]
        if side == "left":
            strip = m["raw"][rows][:, int(round((d0 + MARGIN_MM) * PPM)):int(round((d1 + MARGIN_MM) * PPM))]
        elif side == "right":
            strip = m["raw"][rows][:, int(round((CARD_W_MM - d1 + MARGIN_MM) * PPM)):int(round((CARD_W_MM - d0 + MARGIN_MM) * PPM))]
        elif side == "top":
            strip = m["raw"][int(round((d0 + MARGIN_MM) * PPM)):int(round((d1 + MARGIN_MM) * PPM)), rows]
        else:
            strip = m["raw"][int(round((CARD_H_MM - d1 + MARGIN_MM) * PPM)):int(round((CARD_H_MM - d0 + MARGIN_MM) * PPM)), rows]
        leak = float(strip.mean()) if strip.size else 0.0
        c["frame_line"] = {"side": side, "gap_mm": round(gap, 3), "along": bool(along), "leak_z": round(leak, 2)}
        if abs(gap) <= FRAME_GAP_MM and along and leak > FRAME_LEAK_Z:
            c["class"], c["kind"] = "unsure", KIND_FRAME
    return found


# ---------------------------------------------------------------- 平光下自己有顏色的點（污漬）

FLAT_FINE_PX = 1.5    # 點本身的平滑 σ（0.09 mm）
FLAT_BASE_PX = 16.0   # 「周圍」= 沿著邊的方向 σ 1 mm
FLAT_DL = 2.0         # 比周圍亮或暗 2 L* 以上才算「平光下看得到」（約等於人眼剛好分得出的色差）。實測背面影片的合成圖：
                      # 主人確認是污漬的三點是 +7.1 / +3.9 / +5.8，同一條邊框上放大看得到的淺點最弱 +2.1；指甲痕（純光影）兩段是 0.5–1.3；
                      # 貼著上緣的對齊殘影最高 1.3。模擬的乾淨卡片 6 張帶內最大 1.1–1.4（沒有一張出假污漬）
POINT_MM = 3.0        # 掃光候選不到 3 mm 長、而且長不到寬的 3 倍：當成「一個點」。模擬（2 張卡）：寬 0.5–1.5 mm 的圓凹點出來的候選
                      # 長 1.4–2.7 mm、長寬比 1.2–1.8；1 mm 的短刮痕 1.8 mm、長寬比 1.9（和圓點分不開）；2 mm 以上的刮痕長寬比 3.7–13
KIND_STAIN = "疑似污漬／髒汙（可能擦得掉）"   # 平光下看得到（自己有顏色），反光掃過時沒有形狀的反應
KIND_UNSURE = "污漬或小凹點，分不出來"         # 反光掃過時有形狀反應，但只是一個點（平光下看不看得到都一樣）：凹點和黏在表面的小顆粒
                                              # 反應一樣，這個方法量不出是凹還是凸
KIND_EDGE = "邊緣磨損或污漬，分不出來"         # 平光下看得到，而且顏色一路連到切邊（外圈 0.5 mm 不歸這裡判）
KIND_FRAME = "沿著印刷框的痕跡：可能只是印刷框的邊被反光照出來，分不出來"   # 見 _frame_line
CLASS_TEXT = {"damage": "傷痕", "stain": KIND_STAIN + "：清潔後重拍再判",     # 文字和 damage.py 的一樣
              "unsure": KIND_UNSURE + "：清潔後重拍，還在就當成傷"}


def _flat_contrast(L, band):
    """邊框帶內每個像素比周圍亮或暗多少 L*，和周圍的 L*。只用帶內的像素平均（印刷框、卡片外面都不會滲進來）。

    「周圍」取水平、垂直兩個方向各 1 mm 的平均，用差比較小的那個：沿著邊一整條的亮暗（切邊的反光、光線的漸層）會被扣掉，
    圓點、短斜線兩個方向都比周圍亮，留得下來。平行於邊、長度超過約 3 mm 的線看不到（那是掃光證據圖的工作）。
    """
    m = band.astype(np.float32)
    blur = lambda sx, sy: (cv2.GaussianBlur(L * m, (0, 0), sigmaX=sx, sigmaY=sy)
                           / np.maximum(cv2.GaussianBlur(m, (0, 0), sigmaX=sx, sigmaY=sy), 1e-3))
    fine = blur(FLAT_FINE_PX, FLAT_FINE_PX)
    cx, cy = fine - blur(FLAT_BASE_PX, 0.01), fine - blur(0.01, FLAT_BASE_PX)
    c = np.where(np.abs(cx) < np.abs(cy), cx, cy) * m
    return c, fine - c


def _stains(m, L, margin, zones, cands):
    """邊框帶內平光下看得到的點 → 候選（class = stain；顏色連到切邊的是 unsure）。已經是掃光候選的位置不重複列。

    m["flat"]、m["flat_base"]、m["flat_ref"]：合成圖的 _flat_contrast 和周圍的 L*、參考照片的 _flat_contrast。
    L：合成圖的 L*。margin：判定範圍外面到切邊的那一圈。強度 = 對比（L*）× √面積（mm²）。
    """
    c = m["flat"]
    lb, _ = ndi.label(np.abs(c) > FLAT_DL / 2)
    k = int(round(EDGE_SAFE_MM * PPM))
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    out = []
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        region = lb[sl] == j
        v = np.where(region, c[sl], 0)
        pk = np.unravel_index(int(np.argmax(np.abs(v))), v.shape)
        contrast = float(v[pk])
        if abs(contrast) < FLAT_DL:
            continue
        ys, xs = sl
        box = {"x_mm": (xs.start + xs.stop - 1) / 2.0 / PPM - MARGIN_MM, "y_mm": (ys.start + ys.stop - 1) / 2.0 / PPM - MARGIN_MM,
               "w_mm": (xs.stop - xs.start) / PPM, "h_mm": (ys.stop - ys.start) / PPM}
        if max(box["w_mm"], box["h_mm"]) >= 3.0 * min(box["w_mm"], box["h_mm"]):
            continue                                             # 水平或垂直的細長條：「周圍」就是沿這兩個方向取的，扣不乾淨，不可信
        if any(abs(box["x_mm"] - r["x_mm"]) <= (box["w_mm"] + r["w_mm"]) / 2 and abs(box["y_mm"] - r["y_mm"]) <= (box["h_mm"] + r["h_mm"]) / 2
               for r in cands):
            continue
        big = (slice(max(0, ys.start - k), ys.stop + k), slice(max(0, xs.start - k), xs.stop + k))
        grown = cv2.dilate((lb[big] == j).astype(np.uint8), ring_k) > 0
        ring = L[big][grown & margin[big]]                       # 這個點旁邊、到切邊之間的那一段
        base = float(m["flat_base"][ys.start + pk[0], xs.start + pk[1]])
        linked = ring.size >= 8 and (float(np.median(ring)) - base) * np.sign(contrast) >= FLAT_DL   # 中位數：切邊那一兩個像素的亮線不算
        ref = np.where(region, m["flat_ref"][sl], 0)
        area = float(region.sum()) / PPM ** 2
        zone = ZONES.get(int(zones[ys.start + pk[0], xs.start + pk[1]]), "border")
        kind = KIND_EDGE if linked else KIND_STAIN
        out.append(dict(box, id="sweep-%s-x%03d-y%03d" % (zone, round(box["x_mm"] * 10), round(box["y_mm"] * 10)),
                        zone=zone, kind=kind, **{"class": "unsure" if linked else "stain"},
                        strength=abs(contrast) * np.sqrt(area), peak=abs(contrast), anomaly_strength=abs(contrast),
                        print_expected=0.0, contrast=contrast, ref_contrast=float(ref.flat[np.argmax(np.abs(ref))]),
                        size_mm=max(box["w_mm"], box["h_mm"]), width_mm=min(box["w_mm"], box["h_mm"]),
                        n_frames_seen=0, best_frame=int(m["best"][ys.start + pk[0], xs.start + pk[1]]),
                        glare=False, source="sweep", confidence="高" if abs(contrast) >= 2 * FLAT_DL else "中"))
    out.sort(key=lambda s: -s["strength"])
    return out[:MAX_CANDIDATES]


# ---------------------------------------------------------------- 對外：analyse

MIN_FRAMES = 8        # 少於 8 格：不列任何候選，只提醒重拍。實測 2 張照片當輸入：8 個候選全是假的（印刷邊、標誌邊），指甲痕沒抓到；
                      # 2 格的影片出 20 個假候選、強度 12.5（64 格時真的指甲痕才 7.8）；3 格時前 6 名都是假的
MIN_PX_PER_MM = 10.0  # 影片裡卡片低於 10 px/mm 就提醒太遠（0.1 mm 寬的痕跡只剩 1 px）
FOIL_SHARE = 0.08     # 附近 1 mm 有 8% 以上的格顏色變了（不是變白）：閃膜或被手指擋住，不判
VIEW_MM = 6.0         # 候選附圖的最小邊長


def _inputs(frames_or_paths):
    """影片路徑、照片路徑 list、影像 list → (uint8 RGB list, frames() 的 info 或 None)。"""
    x = frames_or_paths
    if isinstance(x, (str, Path)):
        x = [x]
    if len(x) == 1 and isinstance(x[0], (str, Path)) and Path(x[0]).suffix.lower() in VIDEO_EXT:
        x = frames(x[0])
    return [_load(f) for f in x], getattr(x, "info", None)


def _view(img, full, c):
    """候選附近的小圖（只有卡片，卡外塗黑）。"""
    r = int(max(VIEW_MM, 2.0 * max(c["w_mm"], c["h_mm"])) * PPM / 2)
    cx, cy = int((c["x_mm"] + MARGIN_MM) * PPM), int((c["y_mm"] + MARGIN_MM) * PPM)
    x0 = max(0, min(cx - r, img.shape[1] - 2 * r))
    y0 = max(0, min(cy - r, img.shape[0] - 2 * r))
    sl = (slice(y0, y0 + 2 * r), slice(x0, x0 + 2 * r))
    return np.where(full[sl][..., None], img[sl], 0).astype(np.uint8)


_SIDE_ZH = {"top": "上", "right": "右", "bottom": "下", "left": "左"}


def _sides(band):
    """邊框帶分成四邊（角落算在比較近的那一邊）。"""
    w, h = _size()
    x = np.arange(w)[None, :] / PPM - MARGIN_MM
    y = np.arange(h)[:, None] / PPM - MARGIN_MM
    d = np.stack([np.broadcast_to(v, band.shape) for v in (y, CARD_W_MM - x, CARD_H_MM - y, x)])
    near = np.argmin(d, 0)
    return {s: band & (near == i) for i, s in enumerate(("top", "right", "bottom", "left"))}


def _judge(stack, ref_rect, full, mask, outside=None):
    """已對齊、已調成同一個曝光的格 → 合成圖、證據圖、候選。analyse 和測試共用。
    outside（N×h×w bool，可省略）：每一格裡卡片跑出畫面的地方（_register 的 "outside"）。

    回傳 dict：albedo、m（_relief_map 的結果，另有 flat）、candidates（class = damage）、stains（stain / unsure）、
    swept、foil、band（全解析度 bool）、border、k_top、edge_moved（平均每一格因為外緣移進來而不判的面積，佔判定範圍的比例）。
    """
    bad_alb, bad = _edge_moves(stack, ref_rect, _albedo(stack, outside), full, outside)
    bad |= bad_alb[None]
    moved = float((bad & mask).sum() / max(1, mask.sum()) / len(stack))
    if outside is not None:
        bad |= outside
        bad_alb = outside | bad_alb[None]
    alb = _albedo(stack, bad_alb if outside is not None else np.broadcast_to(bad_alb, stack.shape[:3]))   # 合成圖只排除每一格都不算的：
    # 每一格各自排除的（手指只壓了幾格）不排除，否則同一條邊上相鄰的像素取自不同的格，合成圖會出現一塊塊的假污漬
    rel = _relief(stack, alb, ref_rect, mask, bad)
    w, h = _size()
    up = lambda x: cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    foil_q = cv2.GaussianBlur(rel["off_share"].astype(np.float32), (0, 0), PPM / QUARTER) > FOIL_SHARE
    foil_q = cv2.dilate(foil_q.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    swept_q = (rel["lit_frames"] >= max(1, rel["k_top"] // 2)) & ~foil_q
    swept, foil = up(swept_q) & mask, up(foil_q) & mask

    lab = lambda u8: cv2.cvtColor(u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    lab_alb, lab_ref = lab(alb), lab(ref_rect)
    (border, prof), (border_ref, prof_ref) = _border_width(lab_alb), _border_width(lab_ref)
    prof = {s: prof[s] if border[s] else prof_ref[s] for s in border}
    border = {s: border[s] or border_ref[s] for s in border}
    zones, band = _zones(mask, border), _band(mask, prof)
    m = _relief_map(rel, swept_q, band)
    few = (~bad).sum(0) < max(2, int(0.25 * len(stack)))                          # 能用的格不夠合成的地方，合成圖不可信
    m["flat"], m["flat_base"] = _flat_contrast(lab_alb[..., 0], band & ~foil & ~few)   # 會變色的地方合成圖不可信，不找污漬
    m["flat_ref"] = _flat_contrast(lab_ref[..., 0], band)[0]
    found = _frame_line(_candidates(m, zones, rel["k_top"]), m, prof)
    stains = _stains(m, lab_alb[..., 0], full & ~mask, zones, found)
    n = len(stack)
    for s in stains:
        s["n_frames_seen"] = max(1, int(0.25 * n) - int(0.05 * n))                # 合成圖用了幾格
    stains = sorted([c for c in found if c["class"] != "damage"], key=lambda c: -c["strength"]) + stains
    for c in found + stains:
        c["class_text"] = (KIND_EDGE + "：清潔後重拍，還在就當成傷" if c["kind"] == KIND_EDGE
                           else KIND_FRAME + "：換個方向掃光再拍一次" if c["kind"] == KIND_FRAME else CLASS_TEXT[c["class"]])
    return {"albedo": alb, "m": m, "candidates": [c for c in found if c["class"] == "damage"], "stains": stains,
            "swept": swept, "foil": foil, "band": band, "border": border, "k_top": rel["k_top"],
            "edge_moved": moved}


def analyse(frames_or_paths, reference=None, face=None):
    """掃光分析。frames_or_paths：影片路徑、frames() 的結果、或同一面 2 張以上的照片（路徑或影像）。

    reference：同一面的照片，卡片座標以它為準。{"image": 路徑或影像, "corners": card.locate 的 corners,
      "loc": card.locate 的整個結果（可省略；有的話卡片外緣用量到的，沒有就用名義外形再多縮一點）}。
      只給路徑或影像時會自己呼叫 card.locate。沒給就用第一格。
    face："front" / "back" / None，只用在候選的 id。
    回傳 dict，見 out/build/sweep/REPORT.md。找不到卡片或可用的格不到 2 格時丟 ValueError。
    可用的格不到 MIN_FRAMES 時照樣回傳合成圖，但 candidates、stains 是空的（這麼少格出來的候選實測全是假的）。
    用幾個執行緒由呼叫的程式決定，這裡不改 OpenCV 的設定。
    """
    imgs, info = _inputs(frames_or_paths)
    if reference is None:
        reference = imgs[0]
    if not isinstance(reference, dict):
        reference = {"image": reference}
    if reference.get("corners") is None:
        from . import card
        reference = dict(reference, image=_load(reference["image"]))
        reference["loc"] = card.locate(reference["image"].astype(np.float32) / 255.0)
        reference["corners"] = reference["loc"]["corners"]
    ref = _reference(reference)
    full, mask = _card_mask(reference.get("loc"))

    stack, regs, why = [], [], {}
    for i in range(len(imgs)):
        u8, imgs[i] = imgs[i], None                             # 對齊完就放掉原格（給的是影片路徑時記憶體不會「原格 + 對齊後」兩份疊在一起）
        warped, r = _register(u8, ref)
        if warped is None:
            why[r["why"]] = why.get(r["why"], 0) + 1
        else:
            stack.append(warped)
            regs.append(r)
    del imgs
    if len(stack) < 2:
        raise ValueError("可以用的格不到 2 格（%s）" % "、".join("%s %d 格" % kv for kv in why.items()))
    outside = np.stack([r.pop("outside") for r in regs])
    stack = _equalise(np.stack(stack), mask)
    j = _judge(stack, ref["rect"], full, mask, outside)
    alb, m, swept, foil, band = j["albedo"], j["m"], j["swept"], j["foil"], j["band"]
    few = len(stack) < MIN_FRAMES
    cands, stains = ([], []) if few else (j["candidates"], j["stains"])
    for c in cands + stains:
        if face:
            c["id"] = c["id"].replace("sweep-", "sweep-%s-" % face, 1)
        c["view_lit"] = _view(stack[c["best_frame"]], full, c)
        c["view_flat"] = _view(alb, full, c)

    area = float(mask.sum())
    res = np.array([r["residual_px"] for r in regs])
    side = _sides(band)                                          # 分母用「整條邊框」（寬度不變的帶）：圖框伸進來、沒掃到的都算沒判
    whole = _sides(_band(mask, {s: np.array([v]) for s, v in j["border"].items()}))
    q = {"frames_total": info["total"] if info else len(regs) + sum(why.values()),
         "frames_used": len(regs), "frames_dropped": dict(why, **({"模糊": info["dropped_blur"]} if info and info["dropped_blur"] else {})),
         "alignment_residual_px": float(np.median(res)), "alignment_residual_max_px": float(res.max()),
         "px_per_mm": float(np.median([r["px_per_mm"] for r in regs])), "work_px_per_mm": PPM,
         "swept_fraction": float(swept.sum() / area), "foil_fraction": float(foil.sum() / area),
         "checkable_fraction": float((swept & ((1 - m["print"]) ** 2 > 0.5)).sum() / area),
         "border_checkable": {s: float((swept & side[s]).sum() / b.sum()) if b.any() else None for s, b in whole.items()},
         "border_mm": j["border"], "outside_fraction": float((outside & mask).sum() / area / len(stack)),
         "edge_moved_fraction": j["edge_moved"], "warnings": []}
    warn = q["warnings"].append
    if few:
        warn("只有 %d 格可以用，太少了，沒有列出任何候選。請重拍一段 3–5 秒的影片" % q["frames_used"])
    if q["px_per_mm"] < MIN_PX_PER_MM:
        warn("卡片在畫面裡太小（%.0f px/mm）：拿近一點，讓卡片佔滿畫面" % q["px_per_mm"])
    if q["swept_fraction"] < 0.9:
        warn("反光只掃過卡面的 %.0f%%，沒掃到的地方沒有檢查壓痕" % (100 * q["swept_fraction"]))
    if q["outside_fraction"] > 0.01:
        warn("影片裡卡片常常有一部分跑出畫面（平均 %.0f%%），那裡能判的格變少了：錄的時候整張卡都要留在畫面裡" % (100 * q["outside_fraction"]))
    if q["foil_fraction"] > 0.02:
        warn("卡面有 %.0f%% 是閃膜或被手指擋住，這次那裡掃光沒有檢查：在影片畫面裡拖光自己看" % (100 * q["foil_fraction"]))
    low = ["%s邊框 %.0f%%" % (_SIDE_ZH[s], 100 * v) for s, v in q["border_checkable"].items() if v is not None and v < 0.5]
    if low:
        warn("邊框有一半以上沒有判到（判得了的比例：%s）：反光沒掃到，或圖案伸進了邊框" % "、".join(low))
    warn("掃光只檢查沒有印刷圖案的地方（這張卡約 %.0f%%）；圖案、文字上面的痕跡這次沒有檢查：在影片畫面裡拖光自己看" % (100 * q["checkable_fraction"]))
    return {"albedo": np.where(full[..., None], alb, 0).astype(np.uint8), "relief": m["z"], "candidates": cands, "stains": stains,
            "quality": q, "mask": mask, "swept": swept, "foil": foil, "band": band, "print_expected": m["print"],
            "flat_contrast": m["flat"], "px_per_mm": PPM, "margin_mm": MARGIN_MM}
