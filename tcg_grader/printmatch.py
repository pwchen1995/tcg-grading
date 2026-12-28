"""用印刷找卡片（第 15 輪 L）：card.locate 找不到卡片、或抓到的外框比卡片的輪廓小時才用的備用路。

手拿著拍、放在花紋墊子上拍，前景遮罩和 Vision 都抓不到卡片的邊；可是同一張卡的印刷（官方圖、以前掃描的圖、背面模型）對得上照片。
1. 範本的 SIFT 特徵對到照片 → 透視（卡片 mm → 照片 px），再用 reference._align 的小塊確認、修準。這只知道「印刷」在哪裡。
2. 切邊要在照片裡自己找：每一邊只在印刷推出來的位置附近找一條直線（_side_line）。範本自己的邊不拿來用：以前的掃描的圖可能多含
   1 mm 的背景，官方圖可能裁過邊。找到的線可能是卡套的邊、墊在下面的卡的邊，所以對面兩邊要一起找到、寬度對得上 63（88）mm 才算；
   範本的大小不知道（以前的掃描、裁過邊的圖）就沒有寬度可以核對，四邊都不算。確認不了的邊記成 lost：那個方向的置中不量，那兩邊和它們的角算沒檢查。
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

BAND_MM = 2.0           # 切邊離印刷推的位置最多 2 mm：邊框一邊約 2.8 mm，偏 2 mm 是 86/14；再往內就會碰到印刷框
STRIP_PPM = 20.0
STEP_MM = 0.15          # 邊界兩邊各平均 0.15 mm
STEP_DE = 6.0           # 差 6 ΔE 以上才算邊界（quality.MIN_EDGE_DE 以下的邊界本來就說「可能抓錯」）
LINE_TOL_MM = 0.1       # 離直線 0.1 mm 內算在線上
LINE_SKEW_MM = 0.6      # 兩端最多差 1.2 mm（裁歪、印刷對得不準；真的掃描左右、上下兩端寬度差到 0.6）
LINE_BOW_MM = (0.0, -0.2, 0.2, -0.4, 0.4)   # 卡片會彎：中段比兩端多出去這麼多。真的掃描 164 邊：中位數 0.14、九成在 0.44 以內、最多 0.81 mm
LINE_MIN = 0.55         # 這一邊 55% 以上的位置在這條線上才算找到切邊（12–20 mm 寬的手指蓋住上下邊的兩到三成、左右邊的一到兩成：留得住）
LINE_RIVAL = 0.75       # 另外有一條線有它的 75% 以上：分不出哪一條是切邊（350 張合成照片，確認的邊沒有一條選到這種第二條線）
TAPER_MM = 0.3          # 兩邊都找到：卡片是長方形，兩端要一樣寬。合成照片錯的 0.45、0.79 mm（一端歪到墊在下面的卡）；
                        # 真的掃描對的多半 0.24 以內，印刷對得不準的到 0.6：那幾面會當成找不到，不量置中
WIDTH_MM = 0.3          # 兩邊加起來要是 63（88）mm，兩端都不能差超過 0.3 mm：一邊對、另一邊是卡套或墊在下面的卡的邊時，錯的那一邊差多少，總寬就差多少。
                        # 以前是 0.6（真的掃描對的差 0.55 以內）：合成照片裡只大 0.3–1.0 mm 的卡套、只露出這麼多的卡，120 張有錯 0.35–0.59 mm 的
RIVAL_OUT_MM = 1.0      # 往外超過 1 mm 的線不管：真的切邊要是那一條，總寬會差 1 mm 以上，WIDTH_MM 擋得到
PRINT_TOL_MM = 0.5      # 範本在同一個位置也有線：那是印刷，不是切邊。官方圖的框和實體的框最多差 0.43 mm（六張正面的實測）
PRINT_MIN = 0.3         # 佔這一邊不到 30% 的線不看（沿邊三成以上才擋得到上面那幾條規則）
FIT_MM = (0.6, 0.4)     # 次像素擬合的搜尋半徑（切邊已經找到，不用再往外找；第一輪要蓋住彎曲）
FIT_MOVED_MM = 0.25     # 次像素擬合的兩端跑離那條線這麼遠：不算

COVER_K = 2.5           # 蓋住：顏色和範本差到整張卡一般的 2.5 倍（真的掃描 41 面、合成照片 30 張一起看）
COVER_NCC = 0.4         # 而且附近的花紋對不起來
COVER_BLUR_MM = 0.75    # 先抹平閃粉、網點
COVER_EDGE_MM = 4.0     # 切邊中斷 4 mm 以上才算有東西蓋過去。沒有這一條，三面沒有東西蓋著的閃膜卡被標了 208–961 格；有了以後找得到的 41 面裡 40 面是 0 格
LOST_MM = 3.0           # 確認不了的邊往內這麼多不列記號：切邊離印刷推的位置最多 BAND_MM，以前的掃描的圖自己再多含 1 mm 背景，那裡看到的可能是背景
GAP_MM = 2              # 切邊中斷的那一段，最外面兩格（2 mm）：找白邊、小缺口的範圍深 1.5 mm（scan.RING_MM）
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
# 完整的：img、target（對齊用）、sized（圖的邊就是真的切邊：總寬可以拿來核對。裁過邊的官方圖、可能多含背景的掃描不是）、own_mm（圖自己的切邊在這麼深以內）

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
    return {"img": q["img"].astype(np.float32) / 255, "target": q["target"], "sized": not q["cropped"], "own_mm": 0.3}


def _from_scan(path):
    """以前掃描存的轉正圖（scan._render_views：四周多留 damage.MARGIN_MM）。只拿它的印刷來對。"""
    im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    ppm = (im.shape[1] - 1) / (CARD_W_MM + 2 * MARGIN_MM)
    A = np.array([[ppm / P, 0, MARGIN_MM * ppm], [0, ppm / P, MARGIN_MM * ppm]])
    img = cv2.warpAffine(im, A, reference._size(), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return {"img": img, "target": reference._target(reference._ln(img), reference._half(img)), "sized": False}


def _from_model():
    m = reference.back_model()
    g = cv2.resize(m["gray"], reference._size(), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return {"img": np.dstack([g] * 3), "target": m["target"], "sized": True, "own_mm": 1.2}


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
        d = ((store.load(sid) or {}).get("faces") or {}).get(face) or {}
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


# ---------------------------------------------------------------- 2. 切邊在哪裡

def _strip(rgb, Hinv, side, out_mm=BAND_MM, in_mm=BAND_MM):
    """一邊的帶子（Lab）：列 = 沿邊（離角 5 mm 起，每 0.25 mm），欄 = 深度 mm（負 = 往外）。"""
    size = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
    t, s = np.arange(5, size - 5, 0.25), np.arange(-out_mm - 0.5, in_mm + 0.5, 1 / STRIP_PPM)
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


def _lines(lab, s):
    """帶子裡沿著邊走的直線，一條一條拿（拿走一條就把它附近 0.2 mm 的點擦掉再找）：[(佔這一邊的比例, 每一列的深度 mm)]。"""
    peak = _steps(lab)
    n, r, out = len(lab), int(round(LINE_TOL_MM * STRIP_PPM)), []
    u, rows, mid = np.linspace(-1, 1, n), np.arange(n), np.arange(r, len(s) - r)
    shapes = [(k * u + c * (u * u - 1)) * STRIP_PPM for c in LINE_BOW_MM for k in np.arange(-LINE_SKEW_MM, LINE_SKEW_MM + 0.01, 0.05)]
    while len(out) < 8:
        near, best = ndi.maximum_filter1d(peak.astype(np.uint8), 2 * r + 1, axis=1), (0.0, None)
        for k in shapes:
            idx = mid[:, None] + np.round(k).astype(int)[None]
            hit = near[rows[None], np.clip(idx, 0, len(s) - 1)] * ((idx >= 0) & (idx < len(s)))
            score = hit.mean(1) - 1e-4 * np.abs(k).max()                 # 一樣多時取比較直的
            j = int(score.argmax())
            if score[j] > best[0]:
                same = np.flatnonzero(score[j:] < score[j])               # 0.1 mm 內一樣多：取中間（取第一個會一律偏外 0.1 mm，兩邊加起來就差 0.2）
                best = (float(score[j]), mid[j + ((same[0] if len(same) else len(score) - j) - 1) // 2] + k)
        if best[0] < PRINT_MIN:
            break
        depth = s[0] + (best[1] - 0.5) / STRIP_PPM
        out.append((best[0], depth))
        peak &= np.abs(s[None] - 0.5 / STRIP_PPM - depth[:, None]) > 0.2
    return out


def _side_line(rgb, Hinv, tpl, side):
    """這一邊的切邊：回傳兩端（兩個角）的深度 mm（負 = 在範本的邊外面）；確認不了回傳 None。
    範本在同一個位置也有的線是印刷，不算（範本自己的切邊不是印刷：官方圖 0.3 mm、照片做的範本 1.2 mm 以內的不看）；剩下的裡面最完整的那一條，旁邊沒有別條差不多完整的線，才算確認。"""
    got = _lines(*_strip(rgb, Hinv, side))
    own = [q for q in _lines(*_strip(tpl["img"], np.diag([P, P, 1.0]), side, 0.0, BAND_MM + PRINT_TOL_MM)) if np.median(q[1]) > tpl["own_mm"]]
    middle = lambda q: float(np.median(q[1]))
    got = [q for q in got if not any(abs(middle(q) - middle(p)) < PRINT_TOL_MM for p in own)]
    if not got or got[0][0] < LINE_MIN:
        return None
    best = got[0]
    if any(q[0] >= LINE_RIVAL * best[0] and middle(q) > middle(best) - RIVAL_OUT_MM for q in got[1:]):
        return None
    size = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
    t = np.arange(5, size - 5, 0.25)
    k = np.polyfit(2 * t / size - 1, best[1], 2)
    return np.array([k[0] - k[1] + k[2], k[0] + k[1] + k[2]])


_PAIRS = (("left", "right"), ("top", "bottom"))


def _wrong_width(off):
    """off = 兩端各多寬 mm。卡片是長方形：兩端一樣寬，總寬是 63、88。"""
    return bool(abs(off[0] - off[1]) > TAPER_MM or np.abs(off).max() > WIDTH_MM)


def _outline(rgb, exif, Hinv, tpl):
    """四條切邊 → (card.describe 的 dict, 找不到的邊)。找不到的邊照印刷的位置放。"""
    depth, lost = {s: np.zeros(2) for s in SIDES}, []
    for pair in _PAIRS:
        got = [_side_line(rgb, Hinv, tpl, s) if tpl["sized"] else None for s in pair]
        if any(d is None for d in got):                                                # 只找到一邊：沒有寬度可以核對，可能是卡套的邊，一樣不算
            lost += pair
            continue
        if _wrong_width(got[0] + got[1]):
            lost += pair
        else:
            depth.update(zip(pair, got))
    quad = _quad(Hinv, depth)
    tol = FIT_MOVED_MM * card._quad_ppm(quad)
    for i, s in enumerate(SIDES):                                                      # 次像素擬合，一邊一邊確認它留在那條線上
        if s in lost:
            continue
        fit = card.fit_outer_edges(rgb, quad, FIT_MM, [o for o in SIDES if o != s])
        n = card._side_frame(quad, i)[3]
        if fit is None or fit[1][s]["found"] < card.MIN_FOUND or np.abs(card._dot(fit[0][[i, (i + 1) % 4]] - quad[i], n)).max() > tol:
            lost += next(p for p in _PAIRS if s in p)
    out = lambda: card.describe(rgb, exif, card.fit_outer_edges(rgb, _quad(Hinv, {s: np.zeros(2) if s in lost else d for s, d in depth.items()}), FIT_MM, lost), "print")
    loc = out()
    x, y = card._to_mm(np.linalg.inv(Hinv), loc["corners"]).T                          # 擬合完再核對一次：線是 0.05 mm 一格找的，擬合最多可以再動 FIT_MOVED_MM
    wide = [pair for pair, off in zip(_PAIRS, (np.array([x[1] - x[0], x[2] - x[3]]) - CARD_W_MM, np.array([y[3] - y[0], y[2] - y[1]]) - CARD_H_MM))
            if pair[0] not in lost and _wrong_width(off)]
    if wide:
        lost += [s for pair in wide for s in pair]
        loc = out()
    if not lost and abs(loc["aspect_err"]) > card.ASPECT_LOW + card.aspect_slack(loc["tilt_deg"]):
        lost = list(SIDES)                                                             # 四邊都「確認」了，形狀卻不是 63:88：有一邊是錯的，不知道是哪一邊
        loc = out()
    return loc, [s for s in SIDES if s in lost]


def _quad(Hinv, depth):
    """每一邊兩端的深度 mm → 照片上的四個角。"""
    lines = {"top": [(0, depth["top"][0]), (CARD_W_MM, depth["top"][1])],
             "right": [(CARD_W_MM - depth["right"][0], 0), (CARD_W_MM - depth["right"][1], CARD_H_MM)],
             "bottom": [(CARD_W_MM, CARD_H_MM - depth["bottom"][1]), (0, CARD_H_MM - depth["bottom"][0])],
             "left": [(depth["left"][1], CARD_H_MM), (depth["left"][0], 0)]}
    ends = {s: np.stack(card.to_image(Hinv, *np.array(q, float).T), 1) for s, q in lines.items()}
    as_line = lambda s: (ends[s][0], ends[s][1] - ends[s][0])
    return np.array([card._intersect(as_line(SIDES[i - 1]), as_line(SIDES[i])) for i in range(4)])


# ---------------------------------------------------------------- 給 scan 用

def locate(rgb, exif, face, scan_id=None, number=None):
    """回傳 (照片（卡片上下顛倒時轉過 180 度）, loc, 轉了沒有) 或 None（沒有一張範本對得上）。
    loc 和 card.locate 的一樣，多 loc["print_match"] = {"kind": "official"|"scan"|"back-model", "id", "inliers", "share", "residual_mm",
    "lost": 找不到切邊的邊, "tried": 試了幾張範本} 和 loc["template"]（範本，給 covered 用，不進結果）。"""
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
            loc, lost = _outline(rgb, exif, Hinv, tpl)
            loc["print_match"] = dict(m, kind=kind, id=tid, lost=lost, tried=tried)
            loc["template"] = tpl
            return rgb, loc, turned
    return None


def gaps(loc):
    """確認了的邊上，連續 COVER_EDGE_MM 以上沒有量到切邊的每一段：[(邊, 從, 到)]（mm，左、右邊從上面算，上、下邊從左邊算）。"""
    out = []
    for s in SIDES:
        if not loc["edges"][s].get("lost"):
            c = loc["edge_curve"][s]
            out += [(s, lo, hi) for lo, hi in _runs(np.array(c["pos_mm"]), np.array(c["measured"]), s)]
    return out


def gap_cells(gaps):
    """gaps 的那幾段在 1 mm 格子裡的位置：蓋得多深不知道，最外面 GAP_MM 都不算看過。"""
    grid = np.zeros((int(CARD_H_MM), int(CARD_W_MM)), bool)
    for s, lo, hi in gaps:
        k = slice(int(lo), int(np.ceil(hi)))
        grid[{"top": (slice(0, GAP_MM), k), "bottom": (slice(-GAP_MM, None), k), "left": (k, slice(0, GAP_MM)), "right": (k, slice(-GAP_MM, None))}[s]] = True
    return grid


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
    """切邊中斷的地方（4 px/mm 的圖，往卡內 1 mm）：gaps；找不到的那一邊（多半是分不出哪一條線）是連續 COVER_EDGE_MM 以上什麼邊界都沒有的一段。"""
    rim, bad = np.zeros(shape, bool), gaps(loc)
    for s in SIDES:
        if loc["edges"][s].get("lost"):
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
