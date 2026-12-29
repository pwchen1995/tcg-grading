"""用印刷找卡片（第 15 輪 L）：card.locate 找不到卡片、或抓到的外框比卡片的輪廓小時才用的備用路。

手拿著拍、放在花紋墊子上拍，前景遮罩和 Vision 都抓不到卡片的邊；可是同一張卡的印刷（官方圖、以前掃描的圖、背面模型）對得上照片。
1. 範本的 SIFT 特徵對到照片 → 透視（卡片 mm → 照片 px），再用 reference._align 的小塊確認、修準。這只知道「印刷」在哪裡。
2. 切邊不確認：四邊一律記成 lost，外框照印刷的位置放，置中不量，邊和角算沒檢查。真的印刷是官方圖的 0.992–1.013 倍（frameless.SCALE），
   總寬差到 0.8 mm 分不出是印刷大一點、還是卡套或墊在下面的卡露出 0.3–1.1 mm：在照片裡找到的線不能證明是切邊。
全部是固定公式（RANSAC 固定種子）。只給定位用：認卡、置中、傷痕照原本的規則另外判。
"""
import json

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import card, reference, store
from .card import CARD_H_MM, CARD_W_MM, SIDES
from .damage import MARGIN_MM

P = reference.WORK_PPM
PHOTO_PX = 1800         # 照片縮到長邊 1800 px 找特徵（卡片約 10 px/mm，和範本的一半解析度一樣）
FEATURES = 6000
MAX_TEMPLATES = 40      # 一面最多試 40 張範本
MAX_SCANS = 10          # 其中留 10 張給以前的掃描（沒有官方圖的卡只有它可以對）；一張約 0.5 秒（15 張 7.5 秒），全部試完約 20 秒
MIN_MATCH = 60          # 特徵的透視內點到 60 才去算小塊
GATE_SHARE = 0.50       # 小塊有一半以上對得上。真的掃描（21 次、42 面）對到自己的圖：0.57 以上，只有一面 0.45（它走平常的路就找得到）；
                        # 合成照片 350 張：對的 0.89 以上，對到「墊在下面、被蓋住一半的另一張卡」0.41、0.42（要擋掉的）。
                        # 對完還差多少（residual_mm）的上限在 reference._align 裡（MAX_RESIDUAL_MM，0.1 mm）：真的掃描對的最多 0.068，合成照片 0.009
GATE_INLIERS = 100      # 小塊之前的粗對齊內點。同上：真的對的 113 以上；別張卡的正面 SIFT 內點最多 31

BAND_MM = 2.0           # 切邊離印刷推的位置多半在 2 mm 內（邊框一邊約 2.8 mm，偏 2 mm 是 86/14）：蓋住的檢查看這一帶
STRIP_PPM = 20.0
STEP_MM = 0.15          # 邊界兩邊各平均 0.15 mm
STEP_DE = 6.0           # 差 6 ΔE 以上才算邊界（quality.MIN_EDGE_DE 以下的邊界本來就說「可能抓錯」）

COVER_K = 2.5           # 蓋住：顏色和範本差到整張卡一般的 2.5 倍（真的掃描 41 面、合成照片 30 張一起看）
COVER_NCC = 0.4         # 而且附近的花紋對不起來
COVER_BLUR_MM = 0.75    # 先抹平閃粉、網點
COVER_EDGE_MM = 4.0     # 切邊中斷 4 mm 以上才算有東西蓋過去。沒有這一條，三面沒有東西蓋著的閃膜卡被標了 208–961 格；有了以後找得到的 41 面裡 40 面是 0 格
LOST_MM = 3.0           # 每一邊往內這麼多不列記號：切邊離印刷推的位置最多 BAND_MM，以前的掃描的圖自己再多含 1 mm 背景，那裡看到的可能是背景
COVER_WIDE_MM = 4.0     # 4 mm 寬以上才算（手指、卡套的邊；閃膜邊框 2.5 mm 寬，不會整條被當成蓋住）


def _sift(gray, n=FEATURES):
    kp, desc = cv2.SIFT_create(n).detectAndCompute(gray, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), desc


def _photo(rgb):
    s = min(1.0, PHOTO_PX / max(rgb.shape[:2]))
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    kp, desc = _sift((cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8))
    return (kp + 0.5) / s - 0.5, desc, s


# ---------------------------------------------------------------- 範本
#
# 一張範本 = (種類, id, 只有特徵的（快，每一張都要）, 完整的（慢，對得最好的才要）)
# 完整的：img、target（對齊用）

def _half_features(path, margin_mm=0.0):
    """圖檔 → 一半解析度（P / 2 px/mm）的特徵。margin_mm = 圖四周多留的邊。"""
    from .frameless import _bounds
    im = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if im.dtype == np.uint16:
        im = (im // 257).astype(np.uint8)
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
    x0, y0, x1, y1 = _bounds(im)
    gray = cv2.cvtColor(im[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1)), :3], cv2.COLOR_BGR2GRAY)
    m = int(round(margin_mm * P / 2))
    w, h = int(CARD_W_MM * P / 2), int(CARD_H_MM * P / 2)
    return _sift(cv2.resize(gray, (w + 2 * m, h + 2 * m), interpolation=cv2.INTER_AREA)[m:m + h, m:m + w], 4000)


def _from_picture(path):
    from . import frameless
    q = frameless.load_picture(path)
    return {"img": q["img"].astype(np.float32) / 255, "target": q["target"]}


def _from_scan(path):
    """以前掃描存的轉正圖（scan._render_views：四周多留 damage.MARGIN_MM）。只拿它的印刷來對。"""
    im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    ppm = (im.shape[1] - 1) / (CARD_W_MM + 2 * MARGIN_MM)
    A = np.array([[ppm / P, 0, MARGIN_MM * ppm], [0, ppm / P, MARGIN_MM * ppm]])
    img = cv2.warpAffine(im, A, reference._size(), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return {"img": img, "target": reference._target(reference._ln(img), reference._half(img))}


def _from_model():
    m = reference.back_model()
    g = cv2.resize(m["gray"], reference._size(), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return {"img": np.dstack([g] * 3), "target": m["target"]}


def _groups(face, number, scan_id):
    """要試的範本，一組一組來（前一組對上了就不試後面的）：[[範本]]。
    正面：refs/ 裡的官方圖（讀得到編號時，同一個編號的先一組）→ 以前掃描的正面；背面：背面模型 → 以前掃描的背面。"""
    first, rest = [], []
    picture = lambda tid, f: ("official", tid, lambda: _half_features(f), lambda: _from_picture(f))
    if face == "back":
        if reference.back_model() is not None:
            first.append(("back-model", None, lambda: [reference.back_model()["target"][k] for k in ("kp", "desc")], _from_model))
    else:
        for e in reversed(reference._index().values()):                                # 新的先試
            if e.get("file") and (reference.REFS / e["file"]).exists():
                it = picture(e.get("id"), reference.REFS / e["file"])
                (first if number and str(e.get("number")) == str(number) else rest).append(it)
        f = reference.REFS / "limitless.json"
        for e in reversed((json.loads(f.read_text()) if f.exists() else {}).values()):
            rest += [picture(n.rsplit(".", 1)[0], reference.REFS / n) for n in e["files"] if (reference.REFS / n).exists()]
    scans = []
    for sid in sorted(store.all_ids(), reverse=True):
        p = store.ROOT / sid / "img" / (face + "_original.jpg")
        if sid == scan_id or not p.exists():
            continue
        d = ((store.load_done(sid) or {}).get("faces") or {}).get(face) or {}
        if d.get("ok") and not d.get("print_match") and not d.get("in_slab"):
            scans.append(("scan", sid, lambda f=p: _half_features(f, MARGIN_MM), lambda f=p: _from_scan(f)))
    scans = scans[:max(MAX_SCANS, MAX_TEMPLATES - len(first) - len(rest))]
    first = first[:MAX_TEMPLATES - len(scans)]
    return [g for g in (first, rest[:MAX_TEMPLATES - len(scans) - len(first)], scans) if g]


# ---------------------------------------------------------------- 1. 印刷在哪裡

def _match(kp, desc, kt, d, scale):
    """特徵比對 → (卡片 mm → 照片 px 的透視, 內點數)。對不上回傳 (None, 0)。"""
    if desc is None or d is None or min(len(desc), len(d)) < MIN_MATCH:
        return None, 0
    good = [m[0] for m in cv2.BFMatcher().knnMatch(d, desc, k=2) if m[0].distance < 0.75 * m[1].distance]
    if len(good) < MIN_MATCH:
        return None, 0
    a = kt[[g.queryIdx for g in good]] / (P / 2)
    b = kp[[g.trainIdx for g in good]]
    cv2.setRNGSeed(0)
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0 / scale)
    if H is None or inl.sum() < MIN_MATCH:
        return None, 0
    use = inl.ravel() > 0
    return cv2.findHomography(a[use], b[use], 0)[0], int(use.sum())


def _loc(Hinv):
    q = np.stack(card.to_image(Hinv, *card.MM_CORNERS.T), 1)
    return {"Hinv": Hinv, "H": np.linalg.inv(Hinv), "corners": q, "px_per_mm": card._quad_ppm(q)}


def _refine(rgb, Hinv, tpl):
    """小塊確認印刷真的一樣，順便把透視修準。回傳 (透視, {inliers, share, residual_mm}) 或 None。"""
    loc = _loc(Hinv)
    h, w = rgb.shape[:2]
    q = loc["corners"]
    if not (cv2.isContourConvex(q.astype(np.float32)) and 5 < loc["px_per_mm"] < 2 * max(h, w) / CARD_H_MM):
        return None
    al = reference._align(reference._work(rgb, loc), tpl["target"])
    if al is None or al["turned"]:
        return None
    b = np.array([p[:2] for p in tpl["target"]["patches"]], np.float64) / P
    share = al["patches"] / len(b)
    if share < GATE_SHARE or al["inliers"] < GATE_INLIERS:
        return None
    a = reference._poly(al["to_photo"], b[:, 0], b[:, 1])
    px = np.stack(card.to_image(Hinv, a[:, 0], a[:, 1]), 1)
    return cv2.findHomography(b, px, 0)[0], {"inliers": al["inliers"], "share": round(share, 3), "residual_mm": round(al["residual_mm"], 4)}


# ---------------------------------------------------------------- 2. 切邊附近

def _strip(rgb, Hinv, side):
    """一邊的帶子（Lab）：列 = 沿邊（離角 5 mm 起，每 0.25 mm），欄 = 深度 mm（負 = 往外）。"""
    size = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
    t, s = np.arange(5, size - 5, 0.25), np.arange(-BAND_MM - 0.5, BAND_MM + 0.5, 1 / STRIP_PPM)
    T, D = np.meshgrid(t, s, indexing="ij")
    x, y = {"top": (T, D), "bottom": (T, CARD_H_MM - D), "left": (D, T), "right": (CARD_W_MM - D, T)}[side]
    return card._sample_lab(rgb, *card.to_image(Hinv, x, y))[0], s


def _steps(lab):
    """帶子裡每一列有顏色邊界的地方（布林圖；第 j 欄是樣本 j−1 和 j 中間的邊界）。"""
    w = int(round(STEP_MM * STRIP_PPM))
    lab = ndi.median_filter(lab, size=(5, 1, 1))                         # 沿邊 1.25 mm 的中位數：閃粉、雜點不算
    cs = np.cumsum(np.pad(lab, ((0, 0), (1, 0), (0, 0))), axis=1)
    e = np.zeros(lab.shape[:2], np.float32)
    d = np.linalg.norm((cs[:, 2 * w:] - cs[:, w:-w]) - (cs[:, w:-w] - cs[:, :-2 * w]), axis=2) / w
    e[:, w:w + d.shape[1]] = d
    peak = (e >= ndi.maximum_filter1d(e, 7, axis=1)) & (e > STEP_DE)
    peak[:, :w + 3], peak[:, w + d.shape[1] - 3:] = False, False          # 帶子兩頭：更外面還有沒有更大的不知道，不算
    return peak


# ---------------------------------------------------------------- 給 scan 用

def locate(rgb, exif, face, scan_id=None, number=None):
    """回傳 (照片（卡片上下顛倒時轉過 180 度）, loc, 轉了沒有) 或 None（沒有一張範本對得上）。
    loc 和 card.locate 的一樣，多 loc["print_match"] = {"kind": "official"|"scan"|"back-model", "id", "inliers", "share", "residual_mm",
    "lost": 確認不了切邊的邊（一律四邊）, "tried": 試了幾張範本} 和 loc["template"]（範本，給 covered 用，不進結果）。"""
    kp, desc, scale = _photo(rgb)
    tried = 0
    for group in _groups(face, number, scan_id):
        hits = []
        for kind, tid, quick, load in group:
            tried += 1
            try:
                kt, dt = quick()
            except Exception:                                                          # 打不開、空白的圖：當成沒有這一張
                continue
            Hinv, n = _match(kp, desc, kt, dt, scale)
            if Hinv is not None:
                hits.append((n, len(hits), kind, tid, load, Hinv))
        for n, _, kind, tid, load, Hinv in sorted(hits, key=lambda x: (-x[0], x[1]))[:3]:
            tpl = load()
            got = _refine(rgb, Hinv, tpl)
            if got is None:
                continue
            Hinv, m = got
            top = np.stack(card.to_image(Hinv, np.array([CARD_W_MM / 2] * 2), np.array([0.0, CARD_H_MM])), 1)
            d = top[0] - top[1]                                                        # 印刷的上邊在照片的哪一邊（和 card._order 同一個規則）
            turned = bool(d[1] > 0 if abs(d[1]) >= abs(d[0]) else d[0] > 0)
            if turned:
                h, w = rgb.shape[:2]
                rgb = np.ascontiguousarray(rgb[::-1, ::-1])
                Hinv = np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1.0]]) @ Hinv
            loc = card.describe(rgb, exif, card.fit_outer_edges(rgb, _loc(Hinv)["corners"], lost=SIDES), "print")
            loc["print_match"] = dict(m, kind=kind, id=tid, lost=list(SIDES), tried=tried)
            loc["template"] = tpl
            return rgb, loc, turned
    return None


def _runs(pos, seen, side):
    """seen 是 False 的連續幾段裡，COVER_EDGE_MM 以上的。兩端的圓角本來就不量，不算。"""
    lb, n = ndi.label(~seen)
    size = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
    ends = [(max(pos[lb == j][0], card.EDGE_MARGIN_MM), min(pos[lb == j][-1], size - card.EDGE_MARGIN_MM)) for j in range(1, n + 1)]
    return [(float(lo), float(hi)) for lo, hi in ends if hi - lo >= COVER_EDGE_MM]


def covered(rgb, loc, tpl):
    """手指或東西蓋住的地方：1 mm 一格的布林圖（和 damage 的 glare_grid 一樣大）。照片和範本的印刷差很多、連成一片（COVER_WIDE_MM 寬以上）、
    看不到印刷，而且碰到切邊中斷的地方（_hidden_edge：東西蓋在卡片上，那一段的切邊也看不到）的那幾塊。反光（很亮、沒有顏色）不算：那是 glare 管的。對不起來回傳全空。"""
    grid = np.zeros((int(CARD_H_MM), int(CARD_W_MM)), bool)
    img = reference._memo(rgb, loc)["img"]
    al = reference._align(img, tpl["target"])
    if al is None:
        return grid
    ref = reference._warp(tpl["img"], al["to_target"], local=al["local"])
    small = lambda a: cv2.resize(a, None, fx=0.2, fy=0.2, interpolation=cv2.INTER_AREA)                  # 4 px/mm
    a, b = (cv2.cvtColor(small(x).astype(np.float32), cv2.COLOR_RGB2Lab) for x in (img, ref))
    grey = bool(np.ptp(tpl["img"], axis=2).max() < 1e-3)                                                 # 背面模型只有灰階：只比亮度
    ch = 1 if grey else 3
    X = np.c_[b[..., :ch].reshape(-1, ch), np.ones(b[..., 0].size)]
    Y, w = a[..., :ch].reshape(-1, ch), np.ones(len(X))
    for _ in range(8):                                                                                   # 整張卡的光線、相機顏色：穩健的線性擬合
        k = np.linalg.lstsq(X * w[:, None], Y * w[:, None], rcond=None)[0]
        d = np.linalg.norm(Y - np.einsum("ij,jk", X, k), axis=1)
        w = 1 / (1 + (d / (2 * max(3.0, float(np.median(d))))) ** 2)
    d = cv2.GaussianBlur(d.reshape(b.shape[:2]).astype(np.float32), (0, 0), COVER_BLUR_MM * 4)
    seen = np.zeros(d.shape, np.uint8)                                                                   # 小塊對得上的地方看得到印刷：沒有被蓋住
    t = tpl["target"]["patches"]
    _, q = reference._match(reference._warp(reference._bandpass(reference._ln(img)), al["to_photo"]), t, int(round(0.3 * P)))
    pts = reference._poly(al["to_photo"], *(np.array([p[:2] for p in t], np.float64) / P).T)
    for x, y in pts[q > reference.MIN_NCC] * 4:
        cv2.rectangle(seen, (int(x) - 3, int(y) - 3), (int(x) + 3, int(y) + 3), 1, -1)
    glare = (a[..., 0] > 85) & (np.hypot(a[..., 1], a[..., 2]) < 15)
    bad = (d > COVER_K * max(3.0, float(np.median(d)))) & (_agree(a[..., 0], b[..., 0]) < COVER_NCC) & ~glare & (seen == 0)
    r = int(COVER_WIDE_MM * 4) | 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    pad = np.pad(bad.astype(np.uint8), r, mode="edge")
    bad = cv2.morphologyEx(cv2.morphologyEx(pad, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, disc)[r:-r, r:-r] > 0
    lb, n = ndi.label(bad)
    rim = _hidden_edge(rgb, loc, bad.shape)
    for j in np.unique(lb[rim & bad]):
        ys, xs = np.nonzero(ndi.binary_dilation(lb == j, iterations=4))                                  # 邊上再多 1 mm：手指的影子、糊掉的邊
        grid[np.minimum(ys // 4, grid.shape[0] - 1), np.minimum(xs // 4, grid.shape[1] - 1)] = True
    return grid


def _hidden_edge(rgb, loc, shape):
    """看不到切邊的地方（4 px/mm 的圖，往卡內 1 mm）：連續 COVER_EDGE_MM 以上什麼邊界都沒有的一段。"""
    rim, bad = np.zeros(shape, bool), []
    for s in SIDES:
        lab, depth = _strip(rgb, loc["Hinv"], s)
        bad += [(s, lo, hi) for lo, hi in _runs(np.arange(len(lab)) * 0.25 + 5, (_steps(lab) & (np.abs(depth) < BAND_MM)).any(1), s)]
    for s, lo, hi in bad:
        k = slice(int(lo * 4), int(hi * 4) + 1)
        rim[{"top": (slice(0, 4), k), "bottom": (slice(-4, None), k), "left": (k, slice(0, 4)), "right": (k, slice(-4, None))}[s]] = True
    return rim


def _agree(a, b):
    """兩張亮度圖在每個位置附近（σ 1.5 mm）的相關係數；範本那裡是平的（單色邊框）沒有東西可以比，算 0。"""
    g = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 6.0)
    ma, mb = g(a), g(b)
    va, vb = np.maximum(g(a * a) - ma * ma, 0), np.maximum(g(b * b) - mb * mb, 0)
    return np.where(vb > 4.0, (g(a * b) - ma * mb) / np.sqrt(va * vb + 1e-3), 0.0)
