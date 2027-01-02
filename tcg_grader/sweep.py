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


CROP_ABOVE = 1080     # 影片短邊超過 1080 px（4K）而且有參考照片時，留下的格解碼後立刻只留卡片 + 外圍 CROP_MM（見 frames）。
CROP_MM = 4.0         # 粗對齊（_coarse）的誤差加上 MARGIN_MM、精修的搜尋範圍都在 1 mm 以內，4 mm 綽綽有餘


def frames(path, max_frames=64, ref=None):
    """影片 → 最多 max_frames 格（uint8 RGB，已照影片的旋轉資訊轉正），時間上平均分布、每段挑最清楚的。
    ref（_reference 的結果，可省略）：影片短邊超過 CROP_ABOVE 時，每一格留下前先做對齊的第一步（_coarse，_register 本來就要做、
    做法一模一樣），只留卡片 + 外圍 CROP_MM，粗對齊的結果放在 info["pre"] 給 _register 接著用，不重做。
    實測 4K（c886 背面）：64 格原尺寸要 1.6 GB，整個分析最高 4.10 GB；裁切後和 1080p 同一個水準。1080p 不裁（裁了只多花時間）。
    粗對齊失敗的格照原尺寸留著（_register 會用同一個原因丟掉它）。

    回傳 Frames（list）；.info = {"total", "fps", "kept", "dropped_blur", "dropped_not_sharpest", "index"}，有裁切時多 "pre"（每格一個，None = 沒裁）。
    """
    cap = cv2.VideoCapture(str(path))            # OpenCV 的 FFmpeg 後端預設會照旋轉資訊轉正
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sharp, shape = [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        shape = f.shape[:2]
        sharp.append(_sharpness(f))
    cap.release()
    if not sharp:
        raise ValueError("影片讀不出來")
    keep, info = _pick(sharp, fps, max_frames)
    crop = ref is not None and min(shape) > CROP_ABOVE
    out, want, i, pre = Frames(), set(keep), -1, []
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
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            p = None
            if crop:
                H, inl = _coarse(f, ref)
                if H is not None:
                    x0, y0, x1, y1 = _crop_box(H, f.shape[:2])
                    p = {"H": H, "inliers": inl, "x0": x0, "y0": y0, "shape": f.shape[:2]}
                    f = np.ascontiguousarray(f[y0:y1, x0:x1])
            pre.append(p)
            out.append(f)
    cap.release()
    if crop:
        info["pre"] = pre
    out.info = info
    return out


def _crop_box(H, shape):
    """H（原格 px → 轉正 px）→ 卡片外擴 CROP_MM 的外框（原格 px，夾在畫面內）。"""
    m = (MARGIN_MM - CROP_MM) * PPM
    W, Hh = (CARD_W_MM + 2 * CROP_MM) * PPM, (CARD_H_MM + 2 * CROP_MM) * PPM
    p = cv2.perspectiveTransform(np.float64([[[m, m], [m + W, m], [m + W, m + Hh], [m, m + Hh]]]), np.linalg.inv(H))[0]
    x0, y0 = np.floor(p.min(0)).astype(int)
    x1, y1 = np.ceil(p.max(0)).astype(int)
    return max(0, int(x0)), max(0, int(y0)), min(shape[1], int(x1)), min(shape[0], int(y1))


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


def _coarse(u8, ref):
    """對齊的第一步：縮圖上的特徵點 → 原格 px → 轉正 px 的單應矩陣。回傳 (H, 內點數)，失敗回傳 (None, 原因)。"""
    s = SIFT_SIDE / max(u8.shape[:2])
    kp, desc = _sift(cv2.cvtColor(cv2.resize(u8, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
    if desc is None or len(kp) < MIN_INLIERS:
        return None, "特徵點太少"
    pairs = cv2.BFMatcher().knnMatch(desc, ref["desc"], k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < MIN_INLIERS:
        return None, "和參考照片對不上"
    H, inl = cv2.findHomography(kp[[g.queryIdx for g in good]] / s, ref["kp"][[g.trainIdx for g in good]], cv2.RANSAC, 3.0)
    if H is None or int(inl.sum()) < MIN_INLIERS:
        return None, "和參考照片對不上"
    return H, int(inl.sum())


def _register(u8, ref, pre=None):
    """一格 → 對齊到參考照片的轉正影像（uint8 RGB）。回傳 (影像或 None, {"inliers", "residual_px", "patches", "why"})。
    pre（frames() 的 info["pre"] 裡這一格的那一個）：u8 是裁切過的格，粗對齊已經在原格上做過，接著用；「跑出畫面」照原格的邊算。"""
    if pre is None:
        H, inl = _coarse(u8, ref)
        if H is None:
            return None, {"why": inl}
        x0 = y0 = 0
        shape = u8.shape[:2]
    else:
        x0, y0, shape, inl = pre["x0"], pre["y0"], pre["shape"], pre["inliers"]
        H = pre["H"] @ np.array([[1.0, 0, x0], [0, 1.0, y0], [0, 0, 1.0]])   # 裁切後的 px → 原格 px → 轉正 px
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
            return None, {"why": "印刷被反光或手擋住太多，對不準", "inliers": inl}
        coef = new
    mx, my = _field_map(Hinv, coef, k)
    warped = cv2.remap(small, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)   # 雙三次：雙線性的模糊量會隨取樣相位變，留下格狀紋
    hs, ws = small.shape[:2]
    out = (mx < 1) | (mx > ws - 3) | (my < 1) | (my > hs - 3)          # 卡片這裡跑出畫面（或裁切框）：補的是邊上的像素，不是卡面
    if pre is not None:                                                # 原格的邊：裁切框碰到畫面邊的地方才是真的跑出畫面
        hf, wf = int(round(shape[0] * k)), int(round(shape[1] * k))
        gx, gy = mx + x0 * k, my + y0 * k
        out |= (gx < 1) | (gx > wf - 3) | (gy < 1) | (gy > hf - 3)
    info = {"inliers": inl, "residual_px": res, "patches": used, "px_per_mm": PPM * _scale(Hinv), "outside": out}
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


ALB_ROWS = 64         # _albedo 一次處理幾列（只影響記憶體，不影響結果）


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
    rgb = np.empty(stack.shape[1:3] + (3,), np.float32)
    for r in range(0, Ls.shape[1], ALB_ROWS):      # 一次排一段列：整張一起排時 argpartition 的 int64 索引（64 格 1080p 約 0.8 GB）
        sl = slice(r, r + ALB_ROWS)                 # 加上它內部的副本是整個分析的最高記憶體；每個像素各自排序，分段結果一模一樣
        idx = np.argpartition(Ls[:, sl], (lo, hi - 1), axis=0)[lo:hi] if n > 1 else np.zeros((1,) + Ls[:, sl].shape[1:], np.intp)
        b = None if bad is None else bad[:, sl]
        w = np.ones(idx.shape, np.float32) if b is None else (~np.take_along_axis(b, idx, 0)).astype(np.float32)
        w[:, w.sum(0) == 0] = 1.0
        for c in range(3):
            rgb[sl, :, c] = (np.take_along_axis(stack[:, sl, :, c], idx, 0) * w).sum(0) / w.sum(0)
    del Ls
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
TOP_SHARE = 0.2       # k_top = 總格數的 20%（64 格 = 13 格）。第 7e 輪起不再拿來平均分數（見 FRINGE_*），只用在兩個地方，刻度和以前一樣：
                      # 可信度（_candidates：「看到」的格數 ≥ k_top 才可能是「高」），和找「分不出來的點」的範圍（反光 > LIT_Y 至少 k_top // 2 格）
FRINGE_LO = 0.005     # 反光的「邊緣」：這一格這個位置的反光量在 [下限, FRINGE_HI] 之間。壓痕只在反光的邊緣經過時看得到（第 7e 輪研究，
NOISE_K = 3.0         # 5 段 Sylveon 背面影片每一格量指甲痕，2906 格）：清楚看得到（SNR > 20）的格佔 0.005–0.12 之間的 23–42%，
FRINGE_HI = 0.12      # 反光正中央（> 0.2）7%，沒反光（< 0.002）0%。下限 = max(0.005, 3 × 這個位置自己的雜訊)：雜訊 = 這段影片裡
                      # 這個位置比較暗的一半格的反光量的 1.4826 × MAD。實測暗處 0.0009–0.0055、亮處 0.0028–0.0124，固定 0.005 在亮處
                      # 只有 0.4–1.7 個雜訊，雜訊就會被當成反光邊緣（卡面 41–74% 是亮處）。上限 0.12：同一批 2906 格，0.05–0.12 是 42%、
                      # 0.12–0.16 掉到 15%、0.16–0.2 是 20%、0.2–0.3 是 10%（out/build/wf7e/sweep-build/build/hi_bound.txt）。
                      # 兩個界都只根據一個確認過的壓痕（深藍邊框上的指甲痕），亮色卡面上沒有確認過的痕跡可以驗證
K_FRINGE = 4          # 分數 = 這個位置在反光邊緣的格裡，最強的 4 格取平均（每個位置都用同樣格數，背景雜訊才比得起來）
FRINGE_MIN = 4        # 反光邊緣經過不到 4 格的位置 =「沒被反光掃到」：不判、不出候選，在 quality["coverage"]、["not_lit"] 講出來，不當成「看了沒事」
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


def _fringe(glare, occ):
    """每一格每個位置（縮 4 倍）在不在反光的邊緣：反光量在 [max(FRINGE_LO, NOISE_K × 雜訊), FRINGE_HI]，而且沒被擋住、沒變色。
    雜訊 = 這個位置自己的兩種估計取小的（兩種都只會因為真的光變化而偏大，各自被不同的東西撐大，真正的雜訊不會比小的那個大）：
    ① 最暗幾格的散布：(第 15 百分位 − 第 5 百分位) ÷ 0.61（常態雜訊時剛好是標準差）。反光從頭到尾沒離開的地方會偏大
       （實測 461a 正面黃邊框：0.046–0.058，下限 0.14–0.17 比 FRINGE_HI 還高，整條邊框變成「沒被掃到」，但反光明明掃過 0.02–0.12）。
    ② 前後兩格差的中位數 ÷ 0.6745 ÷ √2（格照時間排）。慢慢變的光不算進去，但反光邊緣經過時每格都在變，會偏大
       （實測 d880 背面指甲痕 0.007–0.009，比 ① 的 0.001–0.002 大 5 倍）。
    不用「比較暗的一半」：很多位置一半以上的格都有反光（461a 背面指甲痕 52–61%），暗的一半裡混進了反光的邊緣。回傳 (N×h×w bool, 下限 h×w)。"""
    g = np.where(occ, np.nan, glare).astype(np.float32)
    with np.errstate(all="ignore"):                              # 每一格都被擋住的位置：全是 NaN，下限就是 FRINGE_LO（反正沒有格可以用）
        p5, p15 = _nan_quantiles(g, (0.05, 0.15))
        step = _nan_quantiles(np.abs(np.diff(g, axis=0)), (0.5,))[0] / 0.6745 / np.sqrt(2)
    sigma = np.fmin((p15 - p5) / 0.61, step)
    lo = np.fmax(FRINGE_LO, NOISE_K * sigma).astype(np.float32)
    return (glare >= lo[None]) & (glare <= FRINGE_HI) & ~occ, lo


def _nan_quantiles(a, qs):
    """沿第 0 軸、不算 NaN 的分位數（線性內插，和 np.nanpercentile 一樣）。np.nanpercentile 一個位置一個位置算，64 格 1080p 要 2 秒。"""
    s = np.sort(a, axis=0)                                       # NaN 排在最後
    n = (~np.isnan(a)).sum(0)
    out = []
    for q in qs:
        pos = q * np.maximum(n - 1, 0)
        i0 = np.floor(pos).astype(np.intp)
        i1 = np.minimum(i0 + 1, np.maximum(n - 1, 0))
        v0 = np.take_along_axis(s, i0[None], 0)[0]
        v1 = np.take_along_axis(s, i1[None], 0)[0]
        out.append(np.where(n > 0, v0 + (pos - i0) * (v1 - v0), np.nan).astype(np.float32))
    return out


def _relief(stack, alb, ref_rect, mask, bad=None):
    """所有格 → 每個尺度的證據。回傳 dict：scales（每個尺度的 top / n_fringe / seen / best / print / mask / pooled，
    和以前刻度的 top_all / best_all：所有格裡最強的 k_top 格平均、所有格裡最強的那一格）、
    lit_frames、fringe_frames、fringe_lo、valid_frames、off_share（縮 4 倍的圖）、k_top。
    top = 這個位置在反光邊緣（_fringe）的格裡最強的 K_FRINGE 格的平均（不到 K_FRINGE 格就平均有的那幾格）；n_fringe = 那種格有幾格。
    seen、k_top 的刻度和以前一樣（所有格），給可信度用。best = 反光邊緣的格裡最強的那一格（沒有就是所有格裡最強的）。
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

    # 第二輪：除以起伏 → 濾波器組 → 每個位置在反光邊緣的格裡最強的幾格取平均
    fringe, lo = _fringe(glare, occ)
    out = {"k_top": k_top, "lit_frames": ((glare > LIT_Y) & ~occ).sum(0), "valid_frames": (~occ).sum(0),
           "fringe_frames": fringe.sum(0), "fringe_lo": lo, "off_share": off.mean(0), "scales": [],
           "core_frames": ((glare > FRINGE_HI) & ~occ).sum(0),                                    # 在反光正中央的格（給 _not_lit 講原因）
           "blocked_frames": ((glare >= lo[None]) & (glare <= FRINGE_HI) & occ).sum(0)}            # 反光邊緣到了、但被擋住／變色／外緣移進來的格
    for s, p in enumerate(scales):
        a_all = np.stack(amp[s])
        floor = 2.0 * float(np.percentile(a_all[:, ::3, ::3], 10))   # 沒反光的地方的起伏 = 相機雜訊；低於 2 倍的不放大
        shape = p["m"].shape
        buf = [np.zeros(shape, np.float32) for _ in range(K_FRINGE)]
        buf_all = [np.zeros(shape, np.float32) for _ in range(k_top)]   # 以前的刻度（所有格最強的 k_top 格平均）：「分不出來」的點用它找（見 _judge）
        n_f = np.zeros(shape, np.uint16)
        seen = np.zeros(shape, np.uint8)
        best, best_v = np.zeros((2,) + shape, np.uint8), np.full((2,) + shape, -1.0, np.float32)   # 0：所有格，1：反光邊緣的格
        pooled = np.zeros((n,) + glare.shape[1:], np.float16)    # 每一格的反應縮 4 倍（平均）：給 _relief_check 看每次經過都看不看得到、沒反光時還在不在
        for k in range(n):
            a = cv2.resize(a_all[k], shape[::-1], interpolation=cv2.INTER_LINEAR) if p["shrink"] == 1 else a_all[k]
            ok = cv2.resize(occ[k].astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) == 0
            if bad is not None:
                ok &= _small(bad[k].astype(np.float32), p["shrink"]) == 0
            resp = _response(res[s][k].astype(np.float32) / np.maximum(a, max(floor, 1e-6)) * ok)
            pooled[k] = cv2.resize(resp, glare.shape[:0:-1], interpolation=cv2.INTER_AREA)
            seen += resp > 4.0 * float(np.median(resp[p["mask"]]))
            fr = cv2.resize(fringe[k].astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            rf = np.where(fr, resp, -1.0).astype(np.float32)
            for j, v in enumerate((resp, rf)):
                better = v > best_v[j]
                best[j][better] = k
                best_v[j][better] = v[better]
            n_f += fr
            _push_top(buf, np.maximum(rf, 0))
            _push_top(buf_all, resp)
        kk = np.minimum(n_f, K_FRINGE).astype(np.intp)
        top = np.take_along_axis(np.cumsum(np.stack(buf), 0), np.maximum(kk - 1, 0)[None], 0)[0] / np.maximum(kk, 1)
        out["scales"].append({"top": top.astype(np.float32), "n_fringe": n_f, "seen": seen, "best": np.where(n_f > 0, best[1], best[0]),
                              "print": p["print"], "mask": p["mask"], "shrink": p["shrink"], "pooled": pooled,
                              "top_all": np.mean(buf_all, 0), "best_all": best[0]})
        res[s] = amp[s] = None
    out.update(glare=glare, fringe=fringe, occ=occ)
    return out


# ---------------------------------------------------------------- 證據圖 → 候選

Z_THR = 6.0           # 證據圖（比周圍高幾個標準差）的峰值超過 6.0 才算候選。模擬 6 張乾淨卡片的假候選：門檻 4.5 每張 3–10 個、
                      # 5.0 每張 1–4 個、6.0 每張 0–3 個（平均 1 個）、9.0 是 0 個；都是卡面顆粒自己的極端值（見 REPORT.md）
Z_GROW = 3.0          # 候選從 Z_THR 的核心往外長到 3.0（同一條線中間變淡的地方不要斷成好幾段）
BASE_CLIP = 95.0      # 見 _local_z。實測背面影片指甲痕兩段的分數：截在 99.5 → 8.9 / 7.8，97 → 11.0 / 9.6，95 → 11.6 / 10.2，
                      # 90 → 12.9 / 11.3（90 時多出一個印刷殘留的候選）
RELIEF_VERSION = "7e"  # 證據圖（relief）的刻度版本，放在 quality["relief_version"]（存進 result.json）。第 7e 輪改成只用反光邊緣的格：
                      # 同一個指甲痕的分數比以前高 10–40%，以前判不到的地方現在有分數。scan.py 拿舊的 sweepz.png 和新的比「不見了／新出現」
                      # 之前要先看兩次的版本一樣（舊掃描沒有這個鍵 = 第 7e 輪以前）；不一樣就不要用 relief 比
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

    swept_q：縮 4 倍的「判壓痕的範圍」（反光邊緣經過至少 FRINGE_MIN 格、不是閃膜）。band：均勻邊框帶（全解析度），帶內「這裡有印刷」一律當 0：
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


EVERY_MIN = 0.35      # _relief_check 三條（傷痕候選才判）。每次經過：反光邊緣的格裡，候選比周圍（外 1–2.5 mm 的環）多出來的反應，
                      # 中位數要 ≥ 最強 4 格平均的 0.35 =「反光邊緣每次經過都看得到」
EVERY_EDGE = 2 * K_FRINGE   # 反光邊緣的格不到 8 格的候選三條都不判（格數太少量不準；真實的候選最少 9 格，指甲痕最少 11 格）
DARK_GLARE = 0.010    # 沒反光：這一格候選的反光量中位數 < 0.010、沒被擋住（至少 DARK_FRAMES 格才判；Umbreon 正面 (1.1, 12.1) 只有 4 格）
DARK_FRAMES = 4
DARK_MAX = 0.4        # 沒反光的格裡多出來的反應，中位數不能超過反光邊緣最強 4 格平均的 0.4 =「沒反光就看不到」
GLINT_TOP = 6         # 反光邊緣最強的 6 格（反光邊緣的格至少 2 × 6 格才判）裡，反光量本身的細結構（縮 4 倍、扣掉附近 1 mm 的平均）
GLINT_MAX = 0.75      # 和候選形狀（區域往外 1 mm）的相關係數，平均不能超過 0.75 =「不是反光自己的形狀」
# 三條都是物理：壓痕是固定在卡面上的高低，只有反光的邊緣經過時才看得到，而且是把反光推開（一邊亮一邊暗）。
#   會移動的東西（反光條紋、閃膜的亮點一閃一閃換位置）不是每次經過都看得到；平光下就看得到的東西（塑膠殼上的灰塵、亮點）
#   沒反光時還在；反光條紋、閃膜亮點只會多出光，形狀就是反光自己的形狀。
# 實測（第 7e 輪修正：20 面 × S/E/F/L 四組格 + 四面再加對齊誤差 0.5/1.0 mm 三組，每個候選三條都量；
#   out/build/wf7e/sweep-build/repair/data/meas_*.json、tools/meas_table.py）：
#   指甲痕（461a、927c、d880、c886、83d2 背面，48 次）：每次經過 0.41–0.93、沒反光 −0.13–0.30、反光形狀 −0.37–0.71，三條都沒擋到。
#   被擋掉的（例）：9be7 正面的反光條紋 (8.0, 20.7)、(5.6, 13.3)、(17.2, 9.1) 每次經過 −0.03–0.18、反光形狀 0.81–0.88；
#   Umbreon 正面 (51.2, 37.1) 每次經過 −0.06、閃膜亮點 (29.2, 34.9) 0.11 / 反光形狀 0.94、(1.1, 12.1) 沒反光 0.54；
#   9be7 正面 (38.9, 34.5) 沒反光 0.51–0.60；殼上的亮點見 repair 的表。
#   界都放在指甲痕和被擋掉的中間，只根據一個確認過的壓痕（深藍邊框上的指甲痕）定的。指甲痕離界：every 最低 0.409（927c m29），
#   dark 最高 0.300，glint 最高 0.710（d880 F 組 m35，離界 0.04）。第 7e 輪複查：固定在卡面上的記號常常只在少數幾次經過看得到
#   （方向特別的刮痕；把指甲痕的格轉 90 度，48 次裡 24 次 every < 0.35），所以只有 every 或只有 glint 不過的不丟，見 _relief_verdict。


# 第 13 輪 R13-2：卡邊的影子和亮帶不是摺痕。三條都過的（本來會留下當傷痕）再看這兩條，中一條就是「分不出來」（shade），不是傷痕：
# rim：沿著候選，證據最強的那一點離判定範圍的邊（量到的外緣 + EDGE_SAFE_MM）不到 RIM_MM 的位置佔一半以上 = 頂到邊：外側看不到，
#      分不出是一條線、還是從卡邊過來的暗或亮
# moves：證據最強的位置（沿著候選每 1 mm 一段，反光邊緣的每一格各量一次）在各格之間的四分位距超過 MOVE_MM = 不是固定在卡面上
# 實測（十三次掃描裡三條都過的全部 19 個，2026-12-24）：
#   指甲痕（卡主確認）和其他固定的記號 11 個：rim 全部 0.00、moves 0.01–0.32（461a、927c、d880、c886 背面上框的四組指甲痕、d880 正面、評級盒裡的三個）
#   卡邊的影子、亮帶 8 個：rim 0.89–1.00 而且 moves 0.02（7651、d880 正面、92a6 兩個），或 moves 0.90–1.26（8d7e 兩個、005f 兩個；rim 0.00–1.00）
#   RIM_SHARE 在 0.00 和 0.89 的中間；MOVE_MM 在 0.32 和 0.90 的中間（各差 0.28、0.30 mm）
# moves 的餘裕比上面看起來的小（審查：只留一半的格重做，十三次掃描）：8d7e 正面的影子 0.51–1.0，十次有七次掉到 0.6 以下、又變回傷痕（46 格時八次都沒有）；
#   指甲痕最高 0.28（之前量過 0.43）；d880 正面 5.19 那一筆有一次到 0.606。用全部的格時都在界的同一邊；影片短、格數少時影子可能照樣列成傷痕
# 第 13b 輪 Q-033：moves 一段都量不到（每一段都不到 MOVE_FRAMES 格）而且 rim 沒說話 → 不算傷痕，算分不出來（shade = "frames"，請再掃一次光）。
#   實測（2026-12-25，十三次掃描只留每 2、3、4 格的一格，每一種起點都做）：用全部的格時留下的 12 個和影子 8 個 moves 全部量得到，沒有一個變；
#   只留 1/2：30 筆傷痕 8 筆變成分不出來；1/3：61 筆 25 筆；1/4：75 筆 34 筆（用全部的格時沒有的 68 筆裡佔 50 筆）。四組指甲痕共 72 次裡 68 次本來是傷痕，7 次變成分不出來（1/2 時 0 次）
#   擋不住的：8d7e 正面的影子只量到幾段、量到的又剛好 0.02–0.55 時還是傷痕（1/2 一筆、1/3 五筆、1/4 四筆）
RIM_MM = 0.15
RIM_SHARE = 0.5
MOVE_MM = 0.6
MOVE_FRAMES = 6       # 一段至少量到 6 格才算


def _rim_share(sl, region, zs, mask):
    """沿著候選的長邊，每個位置證據最強的那一點離判定範圍的邊不到 RIM_MM 的比例。"""
    d = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1][sl]
    v = np.where(region, zs[sl], -np.inf)
    if v.shape[0] < v.shape[1]:
        v, d = v.T, d.T
    j = v.argmax(1)
    return float((d[np.arange(len(j)), j] <= RIM_MM * PPM + 1).mean())


def _moves(sl, pooled, fringe, occ):
    """證據最強的位置在各格之間橫著移動多少 mm（每 1 mm 一段的四分位距，取各段中位數）；量不到回傳 None。sl = 候選的外框（PPM 的像素）。"""
    P, F, O = pooled, fringe, occ
    (y, h), (x, w) = [((a.start + a.stop - 1) / 2 / PPM - MARGIN_MM, (a.stop - a.start) / PPM) for a in sl]
    if h < w:
        P, F, O, x, y, w, h = P.transpose(0, 2, 1), F.transpose(0, 2, 1), O.transpose(0, 2, 1), y, x, h, w
    k = PPM / QUARTER
    q = lambda mm: max(0, int(round((mm + MARGIN_MM) * k - 0.5)))
    c0, c1, i0, i1 = q(x - w / 2 - 1), min(P.shape[2], q(x + w / 2 + 1) + 1), q(x - w / 2), q(x + w / 2) + 1
    out = []
    for a in np.arange(y - h / 2, y + h / 2 - 0.49, 1.0):
        r0, r1 = q(a), max(q(min(a + 1, y + h / 2)), q(a) + 2)
        pos = []
        for n in np.nonzero(F[:, r0:r1, i0:i1].mean((1, 2)) >= 0.5)[0]:
            ok = ~O[n, r0:r1, c0:c1].any(0)
            v = np.where(ok, P[n, r0:r1, c0:c1].astype(np.float32).mean(0), 0)
            j = int(v.argmax())
            if ok.any() and v[j] > 0 and v[j] >= 2 * np.median(v[ok]):      # 這一格看得出一條（比旁邊高 2 倍以上）才量位置
                s = slice(max(0, j - 1), j + 2)
                pos.append(float((v[s] * np.arange(len(v))[s]).sum() / v[s].sum()) / k)
        if len(pos) >= MOVE_FRAMES:
            out.append(np.subtract(*np.percentile(pos, (75, 25))))
    return float(np.median(out)) if out else None


def _relief_check(found, rel):
    """傷痕候選（class = damage）是不是「固定在卡面上、只有反光邊緣經過時才看得到」的高低（見 EVERY_MIN、DARK_MAX、GLINT_MAX）。
    每個候選加 relief_check = {every, dark, glint, edge_frames, dark_frames, rim, moves, shade}（量不到的是 None，那一條不判）。
    shade = "rim" | "moves"：三條都過、可是像卡邊的影子（見 RIM_MM）；"frames"：三條都過、格數不夠量 moves（Q-033）→ 都是分不出來；其他是 None。rel["zs"]（_candidates 做的）沒給就不看 rim。
    回傳 (留下的, 分不出來的, 擋掉的)（見 _relief_verdict）；分不出來的列不列由 _judge 決定，擋掉的不列，只給測試和量測工具看。"""
    sc = rel["scales"][0]
    pooled, glare, fringe, occ = sc["pooled"], rel["glare"], rel["fringe"], rel["occ"]
    n, hq, wq = pooled.shape
    ell = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(mm * PPM / QUARTER)) + 1,) * 2)
    ncc = lambda a, b: float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
    keep, doubt, gone = [], [], []
    for c in found:
        if c["class"] != "damage" or "_region" not in c:
            keep.append(c)
            continue
        sl, region = c["_region"]
        yy, xx = np.nonzero(region)
        qy = np.clip((yy + sl[0].start) * sc["shrink"] // QUARTER, 0, hq - 1)
        qx = np.clip((xx + sl[1].start) * sc["shrink"] // QUARTER, 0, wq - 1)
        pad = int(round(2.5 * PPM / QUARTER)) + 1
        y0, x0 = max(0, qy.min() - pad), max(0, qx.min() - pad)
        y1, x1 = min(hq, qy.max() + pad + 1), min(wq, qx.max() + pad + 1)
        rq = np.zeros((y1 - y0, x1 - x0), np.uint8)
        rq[qy - y0, qx - x0] = 1
        big = cv2.dilate(rq, ell(1.0)) > 0
        ring = (cv2.dilate(rq, ell(2.5)) > 0) & ~big
        rq = rq > 0
        P_ = pooled[:, y0:y1, x0:x1].astype(np.float32)
        A = P_[:, rq].mean(1)
        C = A - (P_[:, ring].mean(1) if ring.any() else 0.0)
        E = fringe[:, y0:y1, x0:x1][:, rq].mean(1) >= 0.5
        g = np.median(glare[:, y0:y1, x0:x1][:, rq], 1)
        D = (g < DARK_GLARE) & (occ[:, y0:y1, x0:x1][:, rq].mean(1) < 0.5)
        every, dark = _every_dark(C, E, D)
        glint = None
        if E.sum() >= 2 * GLINT_TOP:
            r = []
            for k in [k for k in np.argsort(-A) if E[k]][:GLINT_TOP]:
                m = P_[k][big] - P_[k][big].mean()
                gk = glare[k, y0:y1, x0:x1].astype(np.float32)
                hp = (gk - cv2.GaussianBlur(gk, (0, 0), PPM / QUARTER))[big]
                r.append(ncc(hp - hp.mean(), m))
            glint = float(np.mean(r))
        if E.sum() < EVERY_EDGE:
            every = dark = glint = None
        rd = lambda v: None if v is None else round(v, 3)
        v = _relief_verdict(every, dark, glint)
        rim = None if rel.get("zs") is None else _rim_share(sl, region, rel["zs"], sc["mask"])
        box = tuple(slice((v_.min() + s.start) * sc["shrink"], (v_.max() + 1 + s.start) * sc["shrink"]) for v_, s in ((yy, sl[0]), (xx, sl[1])))
        moves = _moves(box, pooled, fringe, occ)
        shade = None if v != "keep" else "moves" if moves is not None and moves > MOVE_MM else "rim" if rim is not None and rim >= RIM_SHARE else (
            "frames" if moves is None else None)                         # 第 13b 輪 Q-033：量不出來不等於不是影子
        if shade:
            v = "doubt"
        c["relief_check"] = {"rim": rd(rim), "moves": rd(moves), "shade": shade,
                             "every": rd(every), "dark": rd(dark), "glint": rd(glint), "edge_frames": int(E.sum()), "dark_frames": int(D.sum()),
                             "verdict": v}                    # 第 7f 輪：存進 quality["rejected"] 和「分不出來」的候選，整張卡合併時用
        if v != "keep":
            c.pop("_region")
        (keep if v == "keep" else doubt if v == "doubt" else gone).append(c)
    return keep, doubt, gone


def _every_dark(C, E, D):
    """一個候選每一格的反應（C：比周圍多出來的，E：反光邊緣的格，D：沒反光、沒被擋住的格）→ (every, dark)，量不到的是 None。
    單位都是「反光邊緣最強 K_FRINGE 格的平均」。"""
    C, E, D = np.asarray(C, np.float64), np.asarray(E, bool), np.asarray(D, bool)
    cE = float(np.sort(C[E])[::-1][:K_FRINGE].mean()) if E.any() else 0.0
    every = float(np.median(C[E])) / cE if E.sum() >= EVERY_EDGE and cE > 0 else None
    dark = float(np.median(C[D])) / cE if D.sum() >= DARK_FRAMES and cE > 0 else None
    return every, dark


def _relief_verdict(every, dark, glint):
    """三條的結果 → "keep"（傷痕候選）、"doubt"（分不出來）、"drop"（不列）。量不到的那一條不判。
      drop   沒反光也看得到（dark）：殼上、卡面上自己有顏色的東西；或每次經過不是都看得到、形狀又是反光自己的形狀（every + glint）：
             會移動的反光條紋、閃膜亮點（實測被擋掉的都是這兩種：9be7 正面的反光條紋、Umbreon 正面閃膜亮點、2bb3 殼上的白點）
      doubt  只有 every、或只有 glint 不過：第 7e 輪複查，固定在卡面上的記號常常只在少數幾次經過看得到（S 組被擋掉的 22 個裡
             7 個看起來是固定的記號、同一個位置別次掃描也有；把指甲痕的格轉 90 度，48 次裡 24 次 every < 0.35），
             指甲痕的 glint 最高 0.71、離界 0.04。不能當成沒事直接丟，改成「分不出來」（_judge 決定列不列）"""
    bad_every = every is not None and every < EVERY_MIN
    bad_glint = glint is not None and glint > GLINT_MAX
    if (dark is not None and dark > DARK_MAX) or (bad_every and bad_glint):
        return "drop"
    return "doubt" if bad_every or bad_glint else "keep"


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
KIND_SHADE = "影子或反光，分不出是不是壓痕"   # _relief_check 的 shade（第 13 輪 R13-2）
SHADE_TEXT = {"moves": "這一段的亮暗在影片裡每一格位置都不一樣：可能是影子或反光，分不出是不是壓痕；這一段的壓痕當成沒有檢查",
              "rim": "這一段的亮暗緊貼著卡邊、看不到外側：可能是卡邊的影子或反光，分不出是不是壓痕；這一段的壓痕當成沒有檢查",
              "frames": "影片在這一段的格數不夠，分不出是卡邊的影子還是壓痕：先當成沒有檢查，請再掃一次光"}
CLASS_TEXT = {"damage": "傷痕", "stain": KIND_STAIN + "：清潔後重拍再判",     # 文字和 damage.py 的一樣
              "unsure": KIND_UNSURE + "：清潔後重拍，還在就當成傷"}
# repair2：掃光看到的是形狀（不是顏色）的「分不出來」（KIND_UNSURE 的點、_relief_check 分不出來的壓痕和線）：不叫人清潔，叫人斜著照看是不是凹下去
# 第 10 輪 K-001：卡主照以前那一句斜著打光看了，肉眼看不出來：不叫人做做不到的檢查，講量到什麼、可能淡到看不出來、按哪一個
RELIEF_UNSURE_TEXT = ("掃光量到這裡有一點凸起或凹下（是形狀，不是顏色），分不出來是凹痕還是表面的小東西，可能淡到肉眼看不出來："
                      "看得到凹下去就按「是傷」；看過了、看不出來就按「看不出來」")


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


FOIL_NEAR_MM = 0.5    # repair2（R-3）：離閃膜／被擋住的區域（foil，證據圖上藍色那一塊）0.5 mm 內不找平光的污漬。合成圖在那一塊旁邊會帶著擋住它的東西的影子
                      # （c886 背面右邊 y 71→75 合成圖 L* 15→7 一路變暗，到那一塊為止），「周圍」只取得到一邊，平滑的變暗就被量成一個暗點（−2.3）。
                      # 量測（out/build/wf7f/repair2/logs/r3_table.txt，17 面、106 個平光的點）：0.5 mm 內 10 個（列出來的 5 個：c886 背面 1 個、
                      # Umbreon 正面閃膜邊框 4 個，原始照片都看不出記號、都只有一次掃描看到）；1.26 mm 起才碰到真的、兩次都看到的（Mimikyu 正面左上 14.7）。
                      # 「能用的格不夠」（few）旁邊不用這一條：真的污漬（9be7 正面左上 0.56 mm）就在旁邊


def _stains(m, L, margin, zones, cands, near=None):
    """邊框帶內平光下看得到的點 → 候選（class = stain；顏色連到切邊的是 unsure）。已經是掃光候選的位置不重複列。

    m["flat"]、m["flat_base"]、m["flat_ref"]：合成圖的 _flat_contrast 和周圍的 L*、參考照片的 _flat_contrast。
    L：合成圖的 L*。margin：判定範圍外面到切邊的那一圈。強度 = 對比（L*）× √面積（mm²）。
    near（可省略）：不找的地方（閃膜／被擋住的區域往外 FOIL_NEAR_MM，見 _judge）：點有任何一個像素落在裡面就不列。
    """
    c = m["flat"]
    lb, _ = ndi.label(np.abs(c) > FLAT_DL / 2)
    k = int(round(EDGE_SAFE_MM * PPM))
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    out = []
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        region = lb[sl] == j
        if near is not None and near[sl][region].any():
            continue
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
MIN_COVERED = 0.9     # 反光掃過的加上閃膜不到卡面的這麼多：提醒沒掃到的地方沒有檢查壓痕（第 10 輪 Q-019：grade.sweep_partial 用同一個數字）
FOIL_SAY = 0.02       # 閃膜（或被手指擋住）佔卡面 2% 以上才講
FOIL_SHARE = 0.08     # 附近 1 mm 有 8% 以上的格顏色變了（不是變白）：閃膜或被手指擋住，不判
VIEW_MM = 6.0         # 候選附圖的最小邊長


def _video(x):
    """影片路徑（或只有一個影片路徑的 list）→ 路徑；不是影片回傳 None。"""
    x = [x] if isinstance(x, (str, Path)) else x
    return x[0] if len(x) == 1 and isinstance(x[0], (str, Path)) and Path(x[0]).suffix.lower() in VIDEO_EXT else None


def _inputs(frames_or_paths, ref=None):
    """影片路徑、照片路徑 list、影像 list → (uint8 RGB list, frames() 的 info 或 None)。ref：給 frames() 裁切 4K 用。"""
    x = frames_or_paths
    if isinstance(x, (str, Path)):
        x = [x]
    if _video(x) is not None:
        x = frames(_video(x)) if ref is None else frames(_video(x), ref=ref)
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


def _overlaps(a, b):
    """兩個候選的外框（x_mm, y_mm 中心、w_mm, h_mm）碰在一起（和 _stains 判「已經列過」一樣）。"""
    return abs(a["x_mm"] - b["x_mm"]) <= (a["w_mm"] + b["w_mm"]) / 2 and abs(a["y_mm"] - b["y_mm"]) <= (a["h_mm"] + b["h_mm"]) / 2


def _old_list(rel, lit_q, band, zones, prof, m):
    """以前的證據圖（所有格最強的 k_top 格平均、以前的範圍 lit_q）出的候選，經過 _frame_line：「分不出來」的清單用它（見 _judge）。"""
    old = dict(rel, scales=[dict(sc, top=sc["top_all"], best=sc["best_all"]) for sc in rel["scales"]])
    mo = _relief_map(old, lit_q, band)
    mo["flat"] = m["flat"]
    return _frame_line(_candidates(mo, zones, rel["k_top"]), mo, prof)


def _doubtful(doubt, old, shown):
    """_relief_check 分不出來的傷痕候選（和新的證據圖上只是一個點的，見 _judge）→ 要列成「分不出來」的（class 改成 unsure）。
    只列以前的證據圖在同一個地方也有傷痕候選的（以前列成傷痕、現在降成分不出來：不丟、清單也不變長）；
    已經列過的地方（shown：傷痕候選、以前的「分不出來」）不重複列；以前沒有東西的地方不列（和以前一樣沒有）。"""
    out = []
    for c in doubt:
        if any(_overlaps(c, o) for o in old) and not any(_overlaps(c, s) for s in shown + out):
            c["class"] = "unsure"
            out.append(c)
    return out


CELL_MM = 4.0         # 覆蓋圖的格子 4 mm（63 × 88 mm → 16 × 22 格）；邊框檢查也是每 4 mm 一段
STRIP_MM = (0.5, 3.0)  # 邊框檢查：離卡片外緣 0.5–3 mm 的那一條（最外 0.5 mm 本來就不判）
_TILT = {"top": "把手機慢慢往前傾", "bottom": "把手機慢慢往後傾", "left": "把手機慢慢往左、往右傾", "right": "把手機慢慢往左、往右傾"}
_EDGE_ZH = {"top": "上緣", "bottom": "下緣", "left": "左緣", "right": "右緣"}
_NOT_LIT_TEXT = {      # 邊框檢查的三種原因（_not_lit）：%(s)s 哪一邊、%(w)s 哪一段、%(t)s 手機怎麼傾、%(e)s 卡片哪一緣
    "never": "%(s)s邊框（%(w)s）沒有被反光掃到：再錄一段，%(t)s，讓燈的倒影滑過卡片%(e)s",
    "centre": "%(s)s邊框（%(w)s）一直在反光正中央，看不出壓痕：再錄一段，%(t)s，讓倒影的邊緣滑過卡片%(e)s",
    "blocked": "%(s)s邊框（%(w)s）這次被擋住或看不清楚，沒有檢查：再錄一段，手指不要碰到卡片%(s)s邊，讓燈的倒影慢慢滑過卡片%(e)s"}


def _quarter_mm(shape):
    """縮 4 倍的圖每個像素中心的卡片座標 mm：(x 1×w, y h×1)。"""
    c = lambda n: (np.arange(n) * QUARTER + (QUARTER - 1) / 2.0) / PPM - MARGIN_MM
    return c(shape[1])[None, :], c(shape[0])[:, None]


def _coverage(n_f, mask, not_lit=()):
    """覆蓋圖：每個 4 mm 格（22 列 × 16 欄）裡，反光邊緣經過的格數（格內中位數）和看過沒有。
    n_f：縮 4 倍的每個位置反光邊緣經過幾格，−1 = 閃膜／被擋住。frames 是 None = 這一格大半是閃膜或卡外；
    looked = 格內一半以上的位置至少 FRINGE_MIN 格。not_lit（_not_lit 的結果）：邊框檢查講出來的段所在的格一律 looked = False
    （4 mm 的格看不到 0.5–3 mm 的細條：格裡大半是卡面時，邊框沒掃到的段也會被算成看過，和邊框檢查互相矛盾）。"""
    m_q = _small(mask.astype(np.float32), QUARTER) > 0.999
    x, y = _quarter_mm(m_q.shape)
    nx, ny = int(np.ceil(CARD_W_MM / CELL_MM)), int(np.ceil(CARD_H_MM / CELL_MM))
    ix, iy = np.broadcast_to(np.floor(x / CELL_MM), m_q.shape), np.broadcast_to(np.floor(y / CELL_MM), m_q.shape)
    frames, looked = [[None] * nx for _ in range(ny)], [[None] * nx for _ in range(ny)]
    for j in range(ny):
        for i in range(nx):
            cell = m_q & (ix == i) & (iy == j)
            v = n_f[cell & (n_f >= 0)]
            if v.size >= 8 and v.size >= 0.25 * cell.sum():
                frames[j][i] = int(np.median(v))
                looked[j][i] = bool(np.mean(v >= FRINGE_MIN) >= 0.5)
    for r in not_lit:
        k0, k1 = int(r["from_mm"] // CELL_MM), int(np.ceil(r["to_mm"] / CELL_MM))
        cells = {"top": [(0, i) for i in range(k0, k1)], "bottom": [(ny - 1, i) for i in range(k0, k1)],
                 "left": [(j, 0) for j in range(k0, k1)], "right": [(j, nx - 1) for j in range(k0, k1)]}[r["side"]]
        for j, i in cells:
            looked[j][i] = False
    have = [v for row in looked for v in row if v is not None]
    return {"cell_mm": CELL_MM, "min_frames": FRINGE_MIN, "frames": frames, "looked": looked,
            "looked_fraction": float(np.mean(have)) if have else 0.0}


def _not_lit(n_f, mask, core=None, blocked=None):
    """邊框檢查：四邊各自離外緣 STRIP_MM 的那一條，每 4 mm 一段；一段裡（閃膜除外）反光邊緣經過的格數中位數不到 FRINGE_MIN
    = 這一段的壓痕沒有檢查。相連、原因相同的段合成一筆。大半是閃膜的段不列（那裡掃光本來就不判，重錄也一樣）。
    原因（core、blocked：縮 4 倍的每個位置在反光正中央的格數、反光邊緣到了卻被擋住／變色／外緣移進來的格數，可省略 = 0）：
      blocked  被擋住的格數中位數 ≥ FRINGE_MIN、而且不比在反光正中央的少：反光邊緣有到，是那幾格這裡不能用
               （第 7e 輪複查：4173 背面左邊 27 格、927c 正面左邊 26 格）
      centre   在反光正中央的格數中位數 ≥ FRINGE_MIN：反光一直蓋著這裡，邊緣沒經過（9be7 正面上邊 23 格；2bb3 正面左邊 37 格，被擋住的只有 5 格）
      never    其他：反光從來沒到（c886 背面下邊框 x 8–28：64 格裡這一段的反光量中位數最高 0.0036）
    回傳 [{"side", "from_mm", "to_mm", "frames"（每段的中位數）, "reason", "text"}]。"""
    m_q = _small(mask.astype(np.float32), QUARTER) > 0.999
    x, y = _quarter_mm(m_q.shape)
    core = np.zeros(n_f.shape, np.int32) if core is None else core
    blocked = np.zeros(n_f.shape, np.int32) if blocked is None else blocked
    out = []
    for side, d, t, length in (("top", y, x, CARD_W_MM), ("right", CARD_W_MM - x, y, CARD_H_MM),
                               ("bottom", CARD_H_MM - y, x, CARD_W_MM), ("left", x, y, CARD_H_MM)):
        strip = m_q & np.broadcast_to((d >= STRIP_MM[0]) & (d <= STRIP_MM[1]), m_q.shape)
        t = np.broadcast_to(t, m_q.shape)
        run = None
        for a in np.arange(0.0, length, CELL_MM):
            b = min(a + CELL_MM, length)
            part = strip & (t >= a) & (t < b)
            use = part & (n_f >= 0)
            v = n_f[use]
            low = part.any() and v.size >= 0.25 * part.sum() and v.size > 0 and np.median(v) < FRINGE_MIN
            why = None
            if low:
                mb, mc = np.median(blocked[use]), np.median(core[use])
                why = "blocked" if mb >= FRINGE_MIN and mb >= mc else "centre" if mc >= FRINGE_MIN else "never"
            if low and run is not None and run["to_mm"] == a and run["reason"] == why:
                run["to_mm"] = float(b)
                run["frames"].append(int(np.median(v)))
            elif low:
                run = {"side": side, "from_mm": float(a), "to_mm": float(b), "frames": [int(np.median(v))], "reason": why}
                out.append(run)
            else:
                run = None
    for r in out:
        a, b, L = r["from_mm"], r["to_mm"], CARD_W_MM if r["side"] in ("top", "bottom") else CARD_H_MM
        ends = ("左", "右") if r["side"] in ("top", "bottom") else ("上", "下")
        where = ("整條" if b - a >= 0.75 * L else "中間" if a >= L / 3 and b <= 2 * L / 3
                 else ends[0] + "半段" if (a + b) / 2 < L / 2 else ends[1] + "半段")
        r["text"] = _NOT_LIT_TEXT[r["reason"]] % {"s": _SIDE_ZH[r["side"]], "w": where, "t": _TILT[r["side"]], "e": _EDGE_ZH[r["side"]]}
        r["part"] = "%s邊框（%s）" % (_SIDE_ZH[r["side"]], where)   # 第 7f 輪：seen_text 講哪一段沒檢查
    return out


def seen_text(q):
    """掃光看了卡面多少的一句話（第 7f 輪：頁面上講掃光看了多少的句子都用這一句，和邊框檢查、覆蓋圖不矛盾）。
    比例無條件捨去（0.996 不能寫成 100%：邊框檢查講了沒掃到的段時，同一頁不能說掃過 100%）；邊框檢查講出來的段（not_lit）逐段點名。
    q = analyse 的 quality；舊的結果沒有 not_lit 照樣只講比例。
    第 13 輪 R13-2：有一部分是會變色的閃膜時（FOIL_SAY 以上）兩種分開講，先講真的判得了壓痕的是多少：8d7e 正面反光掃過 37%，可是判得了壓痕的只有 11%。
    閃膜的比例四捨五入：和 analyse 的提醒（「卡面有 N% 是閃膜」）同一個數字。"""
    foil, chk = float(q.get("foil_fraction") or 0.0), q.get("checkable_fraction")
    if foil > FOIL_SAY and chk is not None:
        text = "反光掃過、沒有印刷圖案、判得了壓痕的約佔卡面 %d%%；另外 %d%% 是會變色的閃膜（或被手指擋住），掃光判不了壓痕" % (int(100 * chk), round(100 * foil))
    else:
        text = "反光掃過卡面的 %d%%" % int(100 * float(q.get("swept_fraction") or 0.0))
    parts = list(dict.fromkeys(r.get("part") or "%s邊框" % _SIDE_ZH.get(r.get("side"), "") for r in q.get("not_lit") or []))
    return text + ("；%s沒有檢查壓痕" % "、".join(parts) if parts else "")


def _not_lit_area(not_lit):
    """_not_lit 講出來的段（離外緣 STRIP_MM 的那一條、from_mm–to_mm）→ 全解析度 bool。"""
    w, h = _size()
    x, y = np.arange(w)[None, :] / PPM - MARGIN_MM, np.arange(h)[:, None] / PPM - MARGIN_MM
    out = np.zeros((h, w), bool)
    for r in not_lit:
        d, t = {"top": (y, x), "right": (CARD_W_MM - x, y), "bottom": (CARD_H_MM - y, x), "left": (x, y)}[r["side"]]
        out |= (d >= STRIP_MM[0]) & (d <= STRIP_MM[1]) & (t >= r["from_mm"]) & (t < r["to_mm"])
    return out


def _brief(c):
    """擋掉的候選存進 quality["rejected"] 的樣子（JSON 存得了的幾個欄位）。"""
    return {k: c[k] for k in ("id", "x_mm", "y_mm", "w_mm", "h_mm", "zone", "kind", "strength", "confidence", "relief_check", "source", "lost") if k in c}


def _judge(stack, ref_rect, full, mask, outside=None):
    """已對齊、已調成同一個曝光的格 → 合成圖、證據圖、候選。analyse 和測試共用。
    outside（N×h×w bool，可省略）：每一格裡卡片跑出畫面的地方（_register 的 "outside"）。

    回傳 dict：albedo、m（_relief_map 的結果，另有 flat）、candidates（class = damage）、stains（stain / unsure）、
    swept（判壓痕的範圍：反光邊緣經過至少 FRINGE_MIN 格、不是閃膜）、foil、band（全解析度 bool）、border、k_top、
    edge_moved（平均每一格因為外緣移進來而不判的面積，佔判定範圍的比例）、coverage、not_lit（見 _coverage、_not_lit）。

    「分不出來」和污漬的清單用以前的證據圖（所有格最強的 k_top 格平均、反光 > LIT_Y 至少 k_top // 2 格的範圍）找，和以前一模一樣：
    判壓痕的新證據圖（反光邊緣最強 4 格）只出傷痕候選（第 7e 輪複查：用新的證據圖找，Umbreon 的疑似污漬從 46 處變 50 處）。
    傷痕候選 _relief_check 分不出來的，見 _doubtful。反光邊緣沒經過的邊框段（not_lit）從 swept 拿掉：
    analyse 的 swept_fraction、border_checkable、checkable_fraction 才和邊框檢查講的一樣。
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
    swept_q = (rel["fringe_frames"] >= FRINGE_MIN) & ~foil_q
    lit_q = (rel["lit_frames"] >= max(1, rel["k_top"] // 2)) & ~foil_q            # 找「分不出來」的點的範圍（和以前一樣）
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
    found, doubt, rejected = _relief_check(_candidates(m, zones, rel["k_top"]), dict(rel, zs=m.get("zs")))
    found = _frame_line(found, m, prof)
    # 第 7f 輪：新的證據圖上只是一個點（KIND_UNSURE、沿著印刷框的）的，以前的證據圖同一個地方是傷痕候選時，兩張清單都沒有它
    # （7651 正面 (52.2, 53.9)：新的圖 2.6 mm 是「一個點」，以前的圖 2.9 mm 是壓痕）：和分不出來的一樣交給 _doubtful
    points = [c for c in found if c["class"] != "damage"]
    found = [c for c in found if c["class"] == "damage"]
    old = _old_list(rel, lit_q, band, zones, prof, m)
    listed = [c for c in old if c["class"] != "damage"]
    # 第 13 輪 R13-2：卡邊的影子（shade）本來會列成傷痕：一律列成「分不出來」，不看以前的證據圖有沒有（少列一筆等於說那裡檢查過了）
    shade, doubt = [c for c in doubt if c["relief_check"].get("shade")], [c for c in doubt if not c["relief_check"].get("shade")]
    for c in shade:
        c["kind_was"] = c["kind"]                      # 第 13b 輪 Q-035：你按了「是傷」時照原本量到的種類算（grade.owner_kind）
        c["class"], c["kind"] = "unsure", KIND_SHADE
    listed += [c for c in shade if not any(_overlaps(c, s) for s in found)]
    extra = _doubtful(doubt + points, old, found + listed)
    rejected += [c for c in doubt if all(c is not e for e in extra)]
    # 以前的證據圖的傷痕候選（以前會列出來的），這次哪一張清單、哪一筆擋掉的都沒有：也存進 rejected（verdict 沒有），清單少了一筆才查得到
    rejected += [dict(c, lost=True) for c in old if c["class"] == "damage" and not any(_overlaps(c, s) for s in found + listed + extra + rejected)]
    k_near = int(round(FOIL_NEAR_MM * PPM))
    near = cv2.dilate(foil.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_near + 1, 2 * k_near + 1))) > 0
    stains = _stains(m, lab_alb[..., 0], full & ~mask, zones, found + old + extra, near & ~foil)
    n = len(stack)
    for s in stains:
        s["n_frames_seen"] = max(1, int(0.25 * n) - int(0.05 * n))                # 合成圖用了幾格
    stains = sorted(listed + extra, key=lambda c: -c["strength"]) + stains
    for c in found + stains:
        c["class_text"] = (KIND_EDGE + "：清潔後重拍，還在就當成傷" if c["kind"] == KIND_EDGE
                           else KIND_FRAME + "：換個方向掃光再拍一次" if c["kind"] == KIND_FRAME
                           else SHADE_TEXT[c["relief_check"]["shade"]] if c["kind"] == KIND_SHADE
                           else RELIEF_UNSURE_TEXT if c["class"] == "unsure" else CLASS_TEXT[c["class"]])
    n_f = np.where(foil_q, -1, rel["fringe_frames"]).astype(np.int32)            # −1 = 閃膜／被擋住：不算「沒掃到」
    not_lit = _not_lit(n_f, mask, rel["core_frames"], rel["blocked_frames"])
    swept &= ~_not_lit_area(not_lit)
    return {"albedo": alb, "m": m, "candidates": [c for c in found if c["class"] == "damage"], "stains": stains, "rejected": rejected,
            "swept": swept, "foil": foil, "band": band, "border": border, "k_top": rel["k_top"],
            "edge_moved": moved, "coverage": _coverage(n_f, mask, not_lit), "not_lit": not_lit}


def analyse(frames_or_paths, reference=None, face=None, strip=None):
    """掃光分析。frames_or_paths：影片路徑、frames() 的結果、或同一面 2 張以上的照片（路徑或影像）。

    reference：同一面的照片，卡片座標以它為準。{"image": 路徑或影像, "corners": card.locate 的 corners,
      "loc": card.locate 的整個結果（可省略；有的話卡片外緣用量到的，沒有就用名義外形再多縮一點）}。
      只給路徑或影像時會自己呼叫 card.locate。沒給就用第一格。
    face："front" / "back" / None，只用在候選的 id。
    strip：damage.detect 給的照片外緣帶子（可省略）：角上的白拿影片對質（glint.check），結果放在 "glint"（{候選 id: 量測}，格數太少時是空的）；
      背面每一塊外緣的白在影片裡也白多少（glint.shown），放在 "shown"；
      strip["rim"] 是真的時，另外找切邊上照片沒看到的白（rim.find），放在 "rim"。
    回傳 dict，見 out/build/sweep/REPORT.md。找不到卡片或可用的格不到 2 格時丟 ValueError。
    可用的格不到 MIN_FRAMES 時照樣回傳合成圖，但 candidates、stains 是空的（這麼少格出來的候選實測全是假的）。
    用幾個執行緒由呼叫的程式決定，這裡不改 OpenCV 的設定。
    """
    def resolve(reference):
        if not isinstance(reference, dict):
            reference = {"image": reference}
        if reference.get("corners") is None:
            from . import card
            reference = dict(reference, image=_load(reference["image"]))
            reference["loc"] = card.locate(reference["image"].astype(np.float32) / 255.0)
            reference["corners"] = reference["loc"]["corners"]
        return reference

    ref = None
    if reference is not None and _video(frames_or_paths) is not None:   # 影片 + 參考照片：先做好比對用的特徵，4K 才能邊解碼邊裁切
        reference = resolve(reference)
        ref = _reference(reference)
    imgs, info = _inputs(frames_or_paths, ref)
    if reference is None:
        reference = imgs[0]
    reference = resolve(reference)
    if ref is None:
        ref = _reference(reference)
    full, mask = _card_mask(reference.get("loc"))
    pre = (info or {}).pop("pre", None) or [None] * len(imgs)

    stack, regs, why = [], [], {}
    for i in range(len(imgs)):
        u8, imgs[i] = imgs[i], None                             # 對齊完就放掉原格（給的是影片路徑時記憶體不會「原格 + 對齊後」兩份疊在一起）
        warped, r = _register(u8, ref) if pre[i] is None else _register(u8, ref, pre[i])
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
    from . import glint
    glints = glint.check(stack, outside, strip, PPM, MARGIN_MM) if (strip or {}).get("marks") and len(stack) >= MIN_FRAMES else {}
    shown = glint.shown(stack, outside, strip, PPM, MARGIN_MM) if face == "back" and (strip or {}).get("whites") and len(stack) >= MIN_FRAMES else {}
    rims = []
    if (strip or {}).get("rim") and len(stack) >= MIN_FRAMES:         # 第 14 輪：沒有反光的切邊帶子上的白，只多列「分不出來」
        from . import rim
        rims = rim.find(stack, outside, strip, PPM, MARGIN_MM)
    j = _judge(stack, ref["rect"], full, mask, outside)
    alb, m, swept, foil, band = j["albedo"], j["m"], j["swept"], j["foil"], j["band"]
    few = len(stack) < MIN_FRAMES
    cands, stains, rejected = ([], [], []) if few else (j["candidates"], j["stains"], j["rejected"])
    for c in cands + stains + rejected:
        if face:
            c["id"] = c["id"].replace("sweep-", "sweep-%s-" % face, 1)
    for c in cands + stains:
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
         "edge_moved_fraction": j["edge_moved"], "coverage": j["coverage"], "not_lit": [] if few else j["not_lit"],
         "relief_version": RELIEF_VERSION, "warnings": [],
         # 第 7f 輪：_relief_check 沒列出來的傷痕候選（verdict doubt = 分不出來、以前的證據圖那裡沒東西；drop = 沒反光也看得到、或會移動的反光；
         # lost = 以前的證據圖的傷痕候選，這次哪裡都沒有，見 _judge），
         # 和列成「分不出來」的那幾個的 id（doubtful）。整張卡合併時：別次掃描在同一個位置看到記號，分不出來的這一筆也算看到一次（grade.card_merge）
         "rejected": [_brief(c) for c in rejected],
         "doubtful": [c["id"] for c in stains if (c.get("relief_check") or {}).get("verdict") == "doubt" and c["kind"] != KIND_SHADE]}
    q["seen_text"] = seen_text(q)
    warn = q["warnings"].append
    if few:
        warn("只有 %d 格可以用，太少了，沒有列出任何候選。請重拍一段 3–5 秒的影片" % q["frames_used"])
    if q["px_per_mm"] < MIN_PX_PER_MM:
        warn("卡片在畫面裡太小（%.0f px/mm）：拿近一點，讓卡片佔滿畫面" % q["px_per_mm"])
    if float((swept | foil).sum() / area) < MIN_COVERED:                 # 閃膜另外有一句（第 7f 輪：461a 正面同一個 10% 講了兩次）
        warn("反光只掃過卡面的 %d%%，沒掃到的地方沒有檢查壓痕" % int(100 * q["swept_fraction"]))
    if q["outside_fraction"] > 0.01:
        warn("影片裡卡片常常有一部分跑出畫面（平均 %.0f%%），那裡能判的格變少了：錄的時候整張卡都要留在畫面裡" % (100 * q["outside_fraction"]))
    if q["foil_fraction"] > FOIL_SAY:
        warn("卡面有 %.0f%% 是閃膜或被手指擋住，這次那裡掃光沒有檢查：在影片畫面裡拖光自己看" % (100 * q["foil_fraction"]))
    # 第 7f 輪：比例一律無條件捨去，和 scan.py 的 swept_text、grade._sweep_did 同一個數字（以前這裡四捨五入：同一頁 24% 和 25%）
    low = ["%s邊框 %d%%" % (_SIDE_ZH[s], int(100 * v)) for s, v in q["border_checkable"].items() if v is not None and v < 0.5]
    if low:
        warn("邊框有一半以上沒有判到（判得了的比例：%s）：反光沒掃到，或圖案伸進了邊框" % "、".join(low))
    for r in q["not_lit"]:                                       # 邊框檢查的每一段都要讓主人看到（scan.py 只顯示 warnings）
        warn(r["text"])
    warn("掃光只檢查沒有印刷圖案的地方（這張卡約 %d%%）；圖案、文字上面的痕跡這次沒有檢查：在影片畫面裡拖光自己看" % int(100 * q["checkable_fraction"]))
    return {"albedo": np.where(full[..., None], alb, 0).astype(np.uint8), "relief": m["z"], "candidates": cands, "stains": stains,
            "quality": q, "glint": glints, "shown": shown, "rim": rims, "mask": mask, "swept": swept, "foil": foil, "band": band, "print_expected": m["print"],
            "flat_contrast": m["flat"], "px_per_mm": PPM, "margin_mm": MARGIN_MM}
