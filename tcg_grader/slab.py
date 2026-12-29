"""評級盒（slab）：卡片裝在 PSA、BGS、CGC 這類透明硬殼裡拍。

評級盒是約 80 × 135 mm 的透明壓克力盒，一個短邊外面是標籤（評級公司、分數、證書編號、卡名），
卡片放在一個比卡片大一點的凹槽（well）裡。隔著塑膠拍時，照片裡除了卡片的切邊，還有很多和卡片邊平行的直線：
凹槽的稜線（卡片外面 0.5–3 mm）、盒子的外緣（長邊外面 4–14 mm）、標籤的上下緣（短邊外面 8–45 mm）。

這個模組做三件事：
1. card_rects：一般的粗定位（前景遮罩、Vision 矩形）在評級盒裡常常抓到整個盒子，找不到卡片。改用直線：
   找四條直線圍成 63:88 的矩形，給 card.locate 當粗定位候選，之後照常做次像素擬合。
2. geometry：卡片找到以後，看卡片外面有沒有評級盒的結構（凹槽稜線 + 盒子外緣或標籤），判斷卡片是不是在盒子裡。
3. read_label / parse_label：用 Apple Vision 的文字辨識（和 reference.py 同一個）讀標籤：評級公司、分數、證書編號、卡名那幾行。
   只讀照片上的字，不連網查任何東西。
"""
import re
import warnings

import cv2
import numpy as np

from . import card
from .card import CARD_H_MM, CARD_W_MM, SIDES

# ---------------------------------------------------------------- 1. 直線圍成的卡片形狀矩形（粗定位）

LSD_SIDE = 1200           # 找直線用的縮圖長邊 px（和 card.coarse_quad 一樣）
MIN_SEG = 0.015           # 線段至少是縮圖長邊的 1.5%
ANGLE_TOL_DEG = 4.0       # 和主方向（或垂直方向）差 4 度以內才算同一族
MERGE_PX = 2.0            # 同一族、離同一條線 2 px 以內的線段併成一條
MERGE_LOOSE_PX = 6.0      # 手拿著拍（card._loose_lines）：卡片邊斜 1 度左右，一條邊上的線段前後差 10 px 以上，2 px 併不起來（找不到任何矩形）。
                          # 實測（2026-12-24，005f、92a6 背面兩張手拿著拍的照片，各轉方向、裁切、縮小成 5 種；四個角都差不到 0.35 mm 才算找到）：
                          # 2 px 0/10、3 px 3、4 px 9、5 px 10、6 px 9、7 px 10、8 px 10、10 px 6、12 px 6。沒有卡片的 262 張（審查：十三次掃描把卡片那幾列、那幾行
                          # 剪掉，留 1、3、8 mm，照拍的樣子和轉 90 度）：以前找到 4 張假的、現在 6 張（多的兩張都是評級盒的照片，一張直的、一張轉 90 度，
                          # 寬高比差 1.5%、可信度低）。只靠這個找到的，卡面要認得出來才收（card.locate 的 loose_only、scan._loose_backed）
RECT_ASPECT_TOL = 0.05    # 四條線圍出的寬高比和 63:88 差 5% 以內（傾斜 10 度、粗定位誤差都包在裡面）
MIN_COVER = 0.35          # 每一邊至少 35% 的長度有線段（卡片邊有反光、陰影時不是整條都找得到）
MAX_RECTS = 12            # 最多交給擬合的候選數
DEDUP_MM = 1.0            # 四個角都差不到 1 mm（用這個矩形自己的解析度算）的候選當成同一個：擬合第一輪的搜尋半徑 1.5 mm，
                          # 差 1 mm 以內的兩個候選擬合出來是同一個結果
N_THETA = 3               # 試幾個主方向
MAX_LINES = 80            # 每一族只用最長的 80 條線
MIN_SIDE = 0.08           # 卡片短邊至少是縮圖長邊的 8%（卡片在畫面裡太小，解析度也不夠量）


def _segments(gray):
    lsd = cv2.createLineSegmentDetector()
    seg = lsd.detect(gray)[0]
    if seg is None:
        return np.zeros((0, 4))
    seg = seg.reshape(-1, 4).astype(np.float64)
    L = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    return seg[L >= MIN_SEG * max(gray.shape)]


def _lines(seg, theta, merge=MERGE_PX):
    """一族線段（已經轉到「這一族是水平」的座標）→ [(位置, [(起, 終), ...], 線段端點)]：位置差 merge 以內的併成一條。"""
    if not len(seg):
        return []
    off = (seg[:, 1] + seg[:, 3]) / 2
    order = np.argsort(off)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if off[i] - off[cur[-1]] <= merge:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    out = []
    for g in groups:
        s = seg[g]
        w = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
        iv = [tuple(sorted((a, b))) for a, b in zip(s[:, 0], s[:, 2])]
        out.append((float(np.average((s[:, 1] + s[:, 3]) / 2, weights=w)), iv, g))
    return out


def _cover(intervals, a, b):
    """區間 [a, b] 被線段蓋到的比例。"""
    if b <= a:
        return 0.0
    iv = sorted((max(a, s), min(b, e)) for s, e in intervals if e > a and s < b)
    tot, end = 0.0, a
    for s, e in iv:
        s = max(s, end)
        if e > s:
            tot, end = tot + e - s, e
    return tot / (b - a)


def _rects_at(seg, ang, theta, merge=MERGE_PX):
    """主方向 theta 度的兩族直線圍出的卡片形狀矩形：[(分數, (上, 下, 左, 右 的線段編號), (水平族線段, 垂直族線段))]。"""
    fams = []
    for base in (theta, theta + 90):
        d = (ang - base + 90) % 180 - 90
        sel = np.abs(d) < ANGLE_TOL_DEG
        r = np.deg2rad(-base)
        R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        p = np.c_[seg[sel, :2] @ R.T, seg[sel, 2:] @ R.T]
        lines = [l for l in _lines(p, base, merge) if sum(e - s for s, e in l[1]) >= 0.3 * MIN_SIDE * LSD_SIDE]
        lines = sorted(sorted(lines, key=lambda l: -sum(e - s for s, e in l[1]))[:MAX_LINES], key=lambda l: l[0])
        fams.append((lines, seg[sel]))
    (hl, hseg), (vl, vseg) = fams
    if len(hl) < 2 or len(vl) < 2:
        return []
    # 垂直族轉了 theta + 90 度：它的位置 v = 水平族座標裡的 −x，沿線的座標 = 水平族座標裡的 y
    vo = np.array([l[0] for l in vl])
    i1, i2 = np.triu_indices(len(vl), 1)
    ww = vo[i2] - vo[i1]
    found = []
    for i, (t, ti, tg) in enumerate(hl):
        for b, bi, bg in hl[i + 1:]:
            hh = b - t
            if hh < MIN_SIDE * LSD_SIDE * CARD_H_MM / CARD_W_MM:
                continue
            ok = np.nonzero(np.abs(ww / hh / (CARD_W_MM / CARD_H_MM) - 1) <= RECT_ASPECT_TOL)[0]
            for k in ok:
                (v1, v1i, v1g), (v2, v2i, v2g) = vl[i1[k]], vl[i2[k]]
                x0, x1 = -v2, -v1
                cov = []
                for iv, a, z in ((v1i, t, b), (v2i, t, b), (ti, x0, x1), (bi, x0, x1)):
                    cov.append(_cover(iv, a, z))
                    if cov[-1] < MIN_COVER:                       # 一邊不夠就不用算其他邊
                        break
                else:
                    found.append((min(cov) + 0.25 * sum(cov), (tg, bg, v1g, v2g), (hseg, vseg)))
    return found


def card_rects(rgb, merge=MERGE_PX):
    """照片裡四條直線圍成的、寬高比像 63:88 的矩形。回傳 [四個角 px（原圖座標，TL, TR, BR, BL）, ...]，最可能是卡片的在前。

    評級盒裡卡片切邊、凹槽稜線、印刷框都會圍成接近 63:88 的矩形（盒子本身、標籤不會）：全部交給 card.locate 擬合，
    擬合和防呆照舊（取最外面的合格結果）。凹槽稜線是一條細線（兩邊都是桌面），切邊才是「卡內 → 卡外」的階梯，擬合只會停在切邊上。
    """
    h, w = rgb.shape[:2]
    s = LSD_SIDE / max(h, w)
    small = cv2.resize(np.asarray(rgb, np.float32), (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    gray = (np.clip(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 0, 1) * 255).astype(np.uint8)
    seg = _segments(gray)
    if len(seg) < 4:
        return []
    L = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    ang = np.degrees(np.arctan2(seg[:, 3] - seg[:, 1], seg[:, 2] - seg[:, 0])) % 180
    hist = np.bincount(np.round(ang % 90).astype(int) % 90, weights=L, minlength=90)
    hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(7), "valid")
    thetas = []                                                  # 主方向（度，0–90）：木紋也是一族很長的直線，所以試最強的 3 個方向
    for k in np.argsort(-hist):
        if len(thetas) == N_THETA:
            break
        if all(min(abs(k - t), 90 - abs(k - t)) >= 10 for t in thetas):
            thetas.append(float(k))
    found = []
    for theta in thetas:                                         # _rects_at 找的是「直的」卡片：橫放的卡片（照片轉 90 度）要用 theta + 90
        found += _rects_at(seg, ang, theta, merge) + _rects_at(seg, ang, theta + 90, merge)
    found.sort(key=lambda f: -f[0])
    cache, qs = {}, []

    def fitted(g, segs):
        key = (id(segs), tuple(g))
        if key not in cache:
            vx, vy, x0, y0 = cv2.fitLine(segs[g].reshape(-1, 2).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            cache[key] = (np.array([x0, y0], float), np.array([vx, vy], float))
        return cache[key]
    for score, (tg, bg, v1g, v2g), (hseg, vseg) in found:
        lines = [fitted(g, segs) for g, segs in ((tg, hseg), (v2g, vseg), (bg, hseg), (v1g, vseg))]
        try:
            qs.append(card._order([card._intersect(lines[k - 1], lines[k]) for k in range(4)]))
        except np.linalg.LinAlgError:
            continue
    if not qs:
        return []
    qs = np.array(qs)
    keep = []                                                    # 去掉重複的（分數高的留下）
    tol = DEDUP_MM * np.linalg.norm(qs[:, 3] - qs[:, 0], axis=1) / CARD_H_MM
    for k in range(len(qs)):
        if not keep or (np.abs(qs[keep] - qs[k]).reshape(len(keep), -1).max(1) >= tol[k]).all():
            keep.append(k)
    qs = qs[keep]
    pre = _looks_like_card(small, qs)
    return [qs[k] / s for k in np.argsort(-pre, kind="stable")[:MAX_RECTS]]


PRE_BAND_MM = (1.5, 2.5)  # _looks_like_card：矩形每邊往內、往外 1.5–2.5 mm 這一帶的顏色（候選離切邊 1.4 mm 以內時，裡面那一帶還是邊框）


def _looks_like_card(small, qs):
    """矩形（縮圖座標，n × 4 × 2）像不像一張卡：四邊往內那一帶是同一個顏色（邊框），而且每一邊內外的顏色都不一樣（切邊是階梯）。
    評級盒的外緣、標籤、木紋圍出來的矩形，內外都是塑膠或桌面。回傳每個矩形的分數（大 = 像卡片）：
    四邊裡最小的內外色差 − 四邊邊框色和其他三邊差最多的那個。

    覆蓋率（線段蓋住矩形四邊多少）只能排除隨便的線；評級盒的外緣、標籤、木紋圍出的矩形覆蓋率一樣高、有幾千個，
    卡片偏在凹槽一邊的合成照片裡卡片排在覆蓋率的第 1000 名以後，用這個分數排第 3。"""
    from scipy.ndimage import map_coordinates
    ppm = np.linalg.norm(qs[:, 3] - qs[:, 0], axis=1) / CARD_H_MM
    a, b = qs, np.roll(qs, -1, axis=1)                            # 第 i 邊：角 i → 角 i+1
    d = (b - a) / np.maximum(np.linalg.norm(b - a, axis=2, keepdims=True), 1e-9)
    nrm = np.stack([d[..., 1], -d[..., 0]], -1)
    nrm *= np.sign(np.einsum("rij,rij->ri", a - qs.mean(1, keepdims=True), nrm))[..., None]   # 朝外
    t = np.linspace(0.2, 0.8, 16)
    dep = np.linspace(PRE_BAND_MM[0], PRE_BAND_MM[1], 3)
    p = a[:, :, None, :] + t[None, None, :, None] * (b - a)[:, :, None, :]                       # r, 邊, t, 2
    off = dep[None, None, None, :, None] * ppm[:, None, None, None, None] * nrm[:, :, None, None, :]

    def band(sign):
        xy = p[:, :, :, None, :] + sign * off                                                    # r, 邊, t, 深度, 2
        v = np.stack([map_coordinates(small[..., k], [xy[..., 1].ravel(), xy[..., 0].ravel()], order=1, mode="nearest")
                      for k in range(3)], -1).reshape(xy.shape[:-1] + (3,))
        return np.median(v, axis=3) * 255                                                         # r, 邊, t, 3
    cin, cout = band(-1), band(1)
    step = np.median(np.linalg.norm(cin - cout, axis=-1), axis=2).min(1)
    inner = np.median(cin, axis=2)                                                                # r, 邊, 3
    spread = np.max([np.linalg.norm(inner[:, i] - np.median(np.delete(inner, i, 1), axis=1), axis=-1) for i in range(4)], axis=0)
    return step - spread


# ---------------------------------------------------------------- 2. 卡片外面有沒有評級盒

PROFILE_PPM = 10.0        # 卡片外面的剖面每 0.1 mm 一點
FAR_MM = 50.0             # 往外看 50 mm（標籤在短邊外面 10–45 mm）
RIDGE_MM = (0.7, 3.0)     # 凹槽稜線：卡片切邊外面 0.7–3 mm 的一條直線。評級盒正反面 8 邊量到 0.75–1.75 mm；
                          # 一般卡片切邊本身模糊的尾巴（sylveon_back）在 0.45–0.65 mm，所以從 0.7 起算
WALL_MM = (3.5, 14.0)     # 盒子外緣（或凹槽外側的台階）：長邊外面 3.5–14 mm
BAND_MM = (8.0, 45.0)     # 標籤的上下緣：短邊外面 8–45 mm
PEAK = 2.0                # 一條直線 = 剖面上比背景（沿邊取中位數後的梯度，2–30 mm 的中位數）強 2 倍以上的峰
BAND_GAP_MM = 8.0         # 標籤的上下緣至少差 8 mm


def _profiles(rgb, Hinv):
    """每邊：從卡片切邊往外 −0.5 … FAR_MM mm，和邊平行的直線有多強（Lab 梯度沿邊取中位數）。

    沿邊取中位數：只有整條和卡片邊平行的直線（凹槽、盒子邊、標籤邊）會留下來；木紋、反光、陰影的斑點會被平均掉。
    回傳 {邊: (距離 mm, 強度, 這個距離在不在畫面內)}。
    """
    d = np.arange(-0.5, FAR_MM, 1 / PROFILE_PPM)
    out = {}
    for side in SIDES:
        L = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
        al = np.linspace(0.2 * L, 0.8 * L, 96)
        A, D = np.meshgrid(al, d)
        x, y = {"top": (A, -D), "bottom": (A, CARD_H_MM + D), "left": (-D, A), "right": (CARD_W_MM + D, A)}[side]
        lab, ins = card._sample_lab(rgb, *card.to_image(Hinv, x, y))
        g = np.linalg.norm(np.diff(lab, axis=0), axis=-1)
        ok = ins[1:] & ins[:-1]
        g[~ok] = np.nan
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # 整列都在畫面外：nanmedian 會警告，結果是 NaN
            prof = np.nanmedian(g, axis=1)
        out[side] = (d[1:] - 0.5 / PROFILE_PPM, prof, ok.mean(1) > 0.9)
    return out


def _peaks(d, prof, seen, rng, noise):
    """rng 這個距離範圍裡比 noise 強 PEAK 倍以上的局部最大值：[(距離 mm, 倍數)]。"""
    sel = (d >= rng[0]) & (d <= rng[1]) & seen & np.isfinite(prof)
    out = []
    for k in np.nonzero(sel)[0]:
        if 0 < k < len(prof) - 1 and prof[k] >= prof[k - 1] and prof[k] > prof[k + 1] and prof[k] >= PEAK * noise:
            out.append((round(float(d[k]), 2), round(float(prof[k] / noise), 2)))
    return out


NO_SHAPE = {"in_slab": False, "confidence": 0.0, "label_side": None, "ridges": {}, "walls": {}, "band": {}, "why": ""}   # 切邊不知道在哪裡：不看形狀，只看標籤


def geometry(rgb, loc):
    """卡片外面有沒有評級盒的結構。loc = card.locate 的結果（用 Hinv、px_per_mm）。

    回傳 {"in_slab", "confidence": 0–1, "label_side": "top"|"bottom"|None（標籤在卡片哪個短邊外面，照片座標的卡片方向）,
    "ridges": {邊: 稜線離切邊幾 mm 或 None}, "walls": {"left", "right": 盒子外緣離切邊幾 mm 或 None},
    "band": {"top", "bottom": [(距離 mm, 強度倍數), ...]}, "why": 中文說明}。

    判斷：某個短邊外面有標籤的上下緣、而且凹槽稜線（切邊外面 0.7–3 mm 的直線）至少 3 邊有（兩個長邊外面都有盒子外緣時 2 邊）；
    或者沒有標籤、但四邊都有稜線而且兩個長邊外面都有盒子外緣（真實的評級盒正反面都是 4 邊都有）。
    一般的卡片：貼邊陰影最多貼著兩邊；放在書、盒子上時，書的邊離卡片很遠，也不會四邊都有一條 0.4–3 mm 的線。
    """
    P = _profiles(rgb, loc["Hinv"])
    ridges, walls, band, noise = {}, {}, {}, {}
    for side, (d, prof, seen) in P.items():
        ref = prof[(d >= 2) & (d <= 30) & seen & np.isfinite(prof)]
        noise[side] = float(np.median(ref)) if ref.size > 20 else float("nan")
        n = noise[side]
        rk = _peaks(d, prof, seen, RIDGE_MM, n) if np.isfinite(n) else []
        ridges[side] = max(rk, key=lambda p: p[1])[0] if rk else None
        if side in ("left", "right"):
            wk = _peaks(d, prof, seen, WALL_MM, n) if np.isfinite(n) else []
            walls[side] = max(wk, key=lambda p: p[1])[0] if wk else None
        else:
            band[side] = _peaks(d, prof, seen, BAND_MM, n) if np.isfinite(n) else []
    n_ridge = sum(v is not None for v in ridges.values())
    both_walls = walls["left"] is not None and walls["right"] is not None
    label_side = None
    for side in ("top", "bottom"):
        pk = [p for p in band[side] if p[1] >= 1.5 * PEAK]
        if len(pk) >= 2 and pk[-1][0] - pk[0][0] >= BAND_GAP_MM:
            if label_side is None or len(pk) > len([p for p in band[label_side] if p[1] >= 1.5 * PEAK]):
                label_side = side
    # 沒有標籤的時候要四邊都有稜線：卡套（上面開口，稜線只有 3 邊）裝進硬卡夾（兩側 6–8 mm 外有夾子的邊）會被當成評級盒。
    # 有標籤、兩側有盒子的邊時 2 邊就夠：卡片偏在凹槽的一個角，那兩邊的縫不到 0.7 mm，稜線和切邊分不開
    in_slab = label_side is not None and (n_ridge >= 3 or (n_ridge >= 2 and both_walls)) or (n_ridge == 4 and both_walls)
    conf = min(1.0, 0.2 * n_ridge + 0.2 * both_walls + 0.2 * (label_side is not None)) if in_slab else 0.0
    why = (f"卡片外面 {n_ridge} 邊有凹槽的稜線" + ("、兩個長邊外面有盒子的邊" if both_walls else "")
           + (f"、{'上' if label_side == 'top' else '下'}邊外面有標籤" if label_side else "")) if in_slab else ""
    band = {k: sorted(v, key=lambda p: -p[1])[:6] for k, v in band.items()}
    return {"in_slab": bool(in_slab), "confidence": round(conf, 2), "label_side": label_side,
            "ridges": ridges, "walls": walls, "band": band, "why": why}


# ---------------------------------------------------------------- 3. 標籤

GRADERS = (("PSA", r"\bPSA\b"), ("BGS", r"\bBGS\b|BECKETT"), ("CGC", r"\bCGC\b"), ("SGC", r"\bSGC\b"),
           ("TAG", r"^TAG( GRADING)?$"), ("ACE", r"^ACE( GRADING)?$"))   # TAG、ACE 也是卡名的字（TAG TEAM、ACE SPEC）：整行只有它才算
# 分數的字，好的在前（同一張標籤上找到好幾個時取最前面的）。PSA：GEM MT 10, MINT 9, NM-MT 8, NM 7, EX-MT 6, EX 5, VG-EX 4, VG 3,
# GOOD 2, FR 1.5, PR 1；BGS / CGC：PRISTINE 10, GEM MINT 10/9.5, MINT+ 9.5, NM/MINT+ 8.5 …
GRADE_WORDS = ("BLACK LABEL PRISTINE", "PRISTINE", "GEM MINT", "GEM MT", "GEM-MT", "MINT+", "MINT", "NM/MINT+", "NM/MINT",
               "NM-MT+", "NM-MT", "NM MT", "NEAR MINT", "NM", "EX-MT", "EX/NM", "EX", "VG-EX", "VG/EX", "VG", "GOOD", "FAIR",
               "FR", "PR", "POOR", "AUTHENTIC ALTERED", "AUTHENTIC")
# 這幾個字也常出現在卡名裡（CHARIZARD EX、MEW EX）：整行只有這個字（可以帶分數）才算
SHORT_WORDS = ("NM", "EX", "VG", "GOOD", "FAIR", "FR", "PR", "POOR")
_GW = sorted(GRADE_WORDS, key=len, reverse=True)
_GRADE_RE = re.compile(r"(?<![A-Z])(" + "|".join(re.escape(w).replace(r"\ ", r"[\s\-]*") for w in _GW) + r")(?![A-Z])")
_NUM_RE = re.compile(r"(?<![\d.#])(10|[1-9](?:\.5)?)(?![\d.])")
_CERT_RE = re.compile(r"(?<![\d#])(\d{7,10}(?:-\d{3})?)(?!\d)")


def _norm(text):
    t = text.upper().replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", t).strip()


def _grade_words(row):
    """一行字裡的分數字：[(優先順序, 字, match)]。SHORT_WORDS 只有整行就是這個字（加分數）才算。"""
    out = []
    for m in _GRADE_RE.finditer(row):
        word = re.sub(r"[\s\-]+", " ", m.group(1)).strip() if m.group(1).startswith("GEM") else m.group(1)
        if word in SHORT_WORDS and not re.fullmatch(re.escape(word) + r"( (10|[1-9](\.5)?))?", row):
            continue
        key = re.sub(r"[\s\-]+", " ", m.group(1))
        rank = next((k for k, w in enumerate(GRADE_WORDS) if re.sub(r"[\s\-]+", " ", w) == key), len(GRADE_WORDS))
        out.append((rank, word, m))
    return out


def parse_label(lines):
    """標籤上讀到的字 → 評級資訊。lines = [{"text", "box": [x, y, 寬, 高]（0–1，標籤影像座標）, "confidence"}]（box 可以沒有）。

    回傳 {"grader", "grade_text", "grade", "cert", "card_line", "confidence", "label_text"}。
    要算是評級標籤：讀到分數（「GEM MT 10」這種字 + 數字）而且還有評級公司或證書編號，或者評級公司 + 證書編號都有（背面的標籤
    只有公司和編號）。卡片上的字（「Pikachu EX」「HP 120」）、隨便一行數字都不算，回傳 None。
    分數的字在整張標籤裡找、取最好的那個（GRADE_WORDS 的順序）：一行一行找、取第一個的話，卡名那行的「EX」會先被找到。
    分數的字和數字常常分成兩行（「GEM MT」下面一行「10」）：同一行沒有數字時，找最近的一行「只有一個數字」的字。
    """
    rows = [dict(t, text=_norm(t["text"])) for t in lines or [] if t.get("text", "").strip()]
    if not rows:
        return None
    grader = next((g for g, pat in GRADERS if any(re.search(pat, t["text"]) for t in rows)), None)
    grade_text, grade, conf = None, None, []
    alone = [u for u in rows if re.fullmatch(r"(10|[1-9](\.5)?)", u["text"])]

    def centre(u):
        return np.array(u["box"][:2]) + np.array(u["box"][2:]) / 2 if "box" in u else np.zeros(2)

    for rank, word, m, t in sorted(((r, w, m, t) for t in rows for r, w, m in _grade_words(t["text"])), key=lambda c: c[0]):
        if word.startswith("AUTHENTIC"):
            grade_text = word
            conf.append(t.get("confidence", 0.5))
            break
        num = _NUM_RE.search(t["text"][m.end():])
        if num is not None:
            num_text = num.group(1)
        elif alone:
            u = min(alone, key=lambda u: np.hypot(*(centre(u) - centre(t))))
            num_text = u["text"]
            conf.append(u.get("confidence", 0.5))
        else:
            continue
        grade_text, grade = f"{word} {num_text}", float(num_text)
        conf.append(t.get("confidence", 0.5))
        break
    cert = None
    for t in rows:
        m = _CERT_RE.search(t["text"].replace(" ", ""))
        if m:
            cert = m.group(1)
            conf.append(t.get("confidence", 0.5))
            break
    if not ((grade_text and (grader or cert)) or (grader and cert)):
        return None
    card_line = [t["text"] for t in rows
                 if not _grade_words(t["text"]) and not _CERT_RE.search(t["text"].replace(" ", ""))
                 and not re.fullmatch(r"[#\d\s.\-]+", t["text"])
                 and not any(re.fullmatch(pat.strip("^$"), t["text"]) for _, pat in GRADERS) and sum(ch.isalpha() for ch in t["text"]) >= 3]
    score = 0.4 * (grade_text is not None) + 0.25 * (grader is not None) + 0.25 * (cert is not None) + 0.1 * bool(card_line)
    return {"grader": grader, "grade_text": grade_text, "grade": grade, "cert": cert, "card_line": card_line,
            "confidence": round(float(score * min(conf)), 2), "label_text": "\n".join(t["text"] for t in lines)}


def merge_labels(a, b):
    """正反面的標籤合起來（scan.py 用）：a 缺的評級公司、證書編號從 b 補（這張 PSA 10 的正面讀不到 PSA 字樣，背面讀得到）。
    兩面的證書編號不一樣時不補，"cert_conflict" 標 True。a 或 b 可以是 None。"""
    if not a or not b:
        return a or b
    out = dict(a)
    if a.get("cert") and b.get("cert") and a["cert"] != b["cert"]:
        out["cert_conflict"] = True
        return out
    for k in ("grader", "cert", "grade", "grade_text"):
        if out.get(k) is None and b.get(k) is not None:
            out[k] = b[k]
    return out


LABEL_PPM = 20.0          # 讀標籤用的解析度（標籤的字高 2–3 mm，20 px/mm 夠 Vision 讀）


def label_region(side):
    """標籤可能在的範圍（卡片 mm：x0, y0, x1, y1）：卡片短邊外面 6–48 mm、左右各多 12 mm。"""
    return (-12.0, -48.0, CARD_W_MM + 12.0, -6.0) if side == "top" else (-12.0, CARD_H_MM + 6.0, CARD_W_MM + 12.0, CARD_H_MM + 48.0)


def _ocr_region(rgb, Hinv, box, flip):
    from . import reference
    x0, y0, x1, y1 = box
    xs, ys = np.arange(x0, x1, 1 / LABEL_PPM), np.arange(y0, y1, 1 / LABEL_PPM)
    X, Y = np.meshgrid(xs, ys)
    xi, yi = card.to_image(Hinv, X, Y)
    img = cv2.remap(rgb, xi.astype(np.float32), yi.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if flip:
        img = np.ascontiguousarray(img[::-1, ::-1])
    lines = reference._ocr(img)                                # box_mm 是「把這張圖當成 63 × 88 的卡」的座標：換回 0–1
    return [{"text": t["text"], "confidence": t["confidence"],
             "box": [t["box_mm"][0] / CARD_W_MM, t["box_mm"][1] / CARD_H_MM, t["box_mm"][2] / CARD_W_MM, t["box_mm"][3] / CARD_H_MM]}
            for t in lines]


def read_label(rgb, loc, geo=None):
    """讀評級盒的標籤。geo = geometry() 的結果（沒給就重算）。兩個短邊外面都讀（標籤在哪一邊、字是正是倒都不假設），
    取解析得最完整的那一個。回傳 parse_label 的結果加上 "side"，讀不到回傳 None。只讀照片，不連網。"""
    geo = geo or geometry(rgb, loc)
    best = None
    for side in ("top", "bottom"):
        for flip in (False, True):
            got = parse_label(_ocr_region(rgb, loc["Hinv"], label_region(side), flip))
            if got and (best is None or got["confidence"] > best["confidence"]):
                best = dict(got, side=side, flipped=flip)
    return best


def info(rgb, loc):
    """scan.py 要存的 slab 欄位。卡片不在評級盒裡（形狀看不出盒子、標籤也讀不到分數）回傳 None。

    回傳 {"grader", "grade", "grade_text", "cert", "card_line", "label_text", "confidence"（標籤讀得多完整 0–1）,
    "geometry_confidence"（形狀像不像評級盒 0–1）, "why"}。盒子外緣在畫面外時（拍得很近）形狀不夠，標籤讀到分數也算。
    """
    geo = loc.get("slab") or geometry(rgb, loc)
    lab = read_label(rgb, loc, geo)
    if not geo["in_slab"] and not (lab and lab["grade_text"] and lab["confidence"] >= 0.5):
        return None
    lab = lab or {}
    return {"grader": lab.get("grader"), "grade": lab.get("grade"), "grade_text": lab.get("grade_text"),
            "cert": lab.get("cert"), "card_line": lab.get("card_line") or [], "label_text": lab.get("label_text", ""),
            "confidence": lab.get("confidence", 0.0), "geometry_confidence": geo["confidence"],
            "why": geo["why"] or "標籤上讀得到評級分數"}
