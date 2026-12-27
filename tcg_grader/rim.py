"""掃光影片裡沒有反光的切邊帶子上的白（第 14 輪）：只會「多列」分不出來的記號，不改分數、不拿掉照片上看到的，也不能拿來說乾淨。

照片只有一張、光只有一個方向：邊上剛好有反光或閃膜的地方，照片看不出小磨白。掃光影片裡同一個位置幾十格，光不在那裡的格就看得到：
每個位置取各格的第 QUIET 百分位（沒有反光的那幾格），排成一條沿著切邊的帶子，再找「比往內一點的印刷白、又不是背景混進來」的白。
實測（out/build/r14-frameless/proto-edges，畫 0.2 × 0.6 mm 的缺口在真的影片上）找得到的比例：
  素色背面 亮的缺口 100%、淡的（像真的磨白）95% 和 57%；正面深色印刷（L* < 45）91–100%、31–83%；中間（45–60）63–97%、0–3%；淺色（> 60）15–65%、0%。
第二位用這裡的程式在滿版正面重畫重量，比較低：深色 亮的 71%（95/134）、淡的 56%（75/134），最差的一面（92a6 正面）亮的 58%；中間 60%（40/67）、1/67；淺色 10%（12/116）、0/116。
沒有一種大小在滿版正面找得到 95%，所以沒有記號不代表乾淨。這裡找到的一律是「分不出來」（磨白、灰塵、印刷都會長這樣）。
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import ndtr

from .damage import DE_WHITE, MIN_WHITE_MM2, SPARK_K, Z_WHITE
from .glint import STEP, _lab, _lin, _srgb, _unit

D = np.arange(-0.8, 1.5, STEP)        # 深度 mm：負的在卡外
QUIET = 20             # 各格的第 20 百分位（試過 20、50：50 還留著反光）
FAR = D < -0.42        # 卡外這一段當背景
BANDS = ((0.35, 1.0, 0.35), (0.7, 1.35, 0.65))    # (印刷的顏色取哪一段, 找白找到多深)：第二組給比 0.35 mm 深的磨白
MIN_SCORE = 1.5        # 列出來的門檻（分數和 damage 的 anomaly_strength 同一種）。實測：二十六面真的帶子，十七面一個都沒有，九面一共 37 個，最多的一面 11 個
PRINT_SHARE = 0.5      # 官方圖同一個位置的白解釋得了一半以上 = 可能是印刷（只收起來，不刪）
_BLK = 10              # 沿邊 0.5 mm 一段


def _med(a, n):
    return ndi.median_filter(a, size=(n, 1), mode="wrap")


def _print_bg(Q, a=0.35, b=1.0):
    """每個位置往內 a–b mm 的印刷顏色、卡外的背景顏色（線性光）。"""
    return _med(np.median(Q[(D >= a - 1e-6) & (D <= b + 1e-6)], 0), 7), _med(np.median(Q[FAR], 0), 21)


def _to_white(lab, ref):
    """往白色（L* 95）偏多少 ΔE。"""
    return ((lab - ref) * _unit(np.float32([95, 0, 0]) - ref)).sum(-1)


def _L(lin):
    return _lab(_srgb(lin))


def _mix(Q, ref, bg):
    """每個像素有多少是背景（0–1）。"""
    u = bg - ref
    return ((Q - ref) * u).sum(-1) / np.maximum((u ** 2).sum(-1), 1e-7)


def _aligned(F):
    """每個位置真的切邊離量到的外緣多少（影片對齊的誤差，沿邊平滑），把帶子搬正。回傳 (搬正的帶子, 位移)。"""
    n = F.shape[1]
    ref, bg = _print_bg(F)
    t = 1 - _mix(F, ref, bg)
    ok = np.linalg.norm(_L(ref[None])[0] - _L(bg[None])[0], axis=-1) > 12
    i0 = int(np.argmin(abs(D)))
    r = np.arange(i0 - 7, i0 + 8)
    dist = np.where((t[r[:-1]] < 0.5) & (t[r[1:]] >= 0.5), np.abs(D[r[:-1]] + STEP / 2)[:, None], 9)
    j, c = dist.argmin(0), np.arange(n)
    good = ok & (dist.min(0) < 9)
    a, b = t[r[:-1]][j, c], t[r[1:]][j, c]
    at = np.where(good, D[r[:-1]][j] + STEP * (0.5 - a) / np.maximum(b - a, 1e-3), np.nan)
    e, idx = np.r_[at[-40:], at, at[:40]], np.arange(0, n, 10)            # 前後 2 mm 的中位數
    m = np.array([np.nanmedian(e[i:i + 81]) if np.isfinite(e[i:i + 81]).sum() > 12 else np.nan for i in idx])
    g = np.isfinite(m)
    off = np.interp(np.arange(n), idx[g], ndi.median_filter(m[g], 3), period=n) if g.sum() > 3 else np.zeros(n)
    off = np.clip(off, -0.3, 0.35)
    y = ((D[:, None] + off - D[0]) / STEP).astype(np.float32)
    x = np.repeat(np.arange(n, dtype=np.float32)[None], len(D), 0)
    return cv2.remap(F.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), off


def _blur(Q):
    """背景混進卡裡多深（高斯 σ，mm）：照乾淨的那幾段量。"""
    ref, bg = _print_bg(Q)
    ok = np.linalg.norm(_L(ref[None])[0] - _L(bg[None])[0], axis=-1) > 15
    if ok.sum() <= 100:
        return 0.1
    p, r = np.median(_mix(Q, ref, bg)[:, ok], 1), (D > -0.16) & (D < 0.21)
    return float(min(np.arange(0.04, 0.2, 0.005), key=lambda s: np.abs(p[r] - ndtr(-D[r] / s)).sum()))


def _whiter(Q, a, b, share=None):
    """比往內 a–b mm 的印刷白多少 ΔE；share（每個深度混進多少背景）有給就扣掉背景混進來最多會有的白。回傳 (白, 沒扣的白, 印刷 Lab, 扣背景的函數)。"""
    ref, bg = _print_bg(Q, a, b)
    rl = _L(ref[None])[0]
    w = _to_white(_L(Q), rl)
    leak = lambda s: np.maximum(_to_white(_L((1 - s[:, None, None]) * ref + s[:, None, None] * bg), rl), 0)
    return (w if share is None else w - leak(share)), w, rl, leak


def _find(Q, sig, band):
    a, b, deep = band
    s5, s9 = ndtr(-D / sig), ndtr(-(D - 0.05) / sig)                          # 切邊剛好在 0 和再往內 0.05 mm 時混進多少背景
    E, w, _, leak = _whiter(Q, a, b, s5)
    n = E.shape[1]
    nb = n // _BLK
    base = ndi.median_filter(np.median(E[:, :nb * _BLK].reshape(len(D), nb, _BLK), 2), size=(1, 21), mode="wrap")   # 整條邊本來就有的亮邊
    cx = (np.arange(nb) + 0.5) * _BLK
    E = E - np.maximum(np.stack([np.interp(np.arange(n), cx, r, period=n) for r in base]), 0) * (D < a)[:, None]
    inn = (D >= a - 1e-6) & (D <= b + 1e-6)
    near = np.maximum(ndi.maximum_filter1d(np.percentile(w[inn], 98, axis=0), 21, mode="wrap"), 0)                  # 前後 0.5 mm 往內那一段自己的亮點
    noise = 1.4826 * ndi.median_filter(np.median(np.abs(w[inn] - np.median(w[inn], 0)), 0), size=41, mode="wrap")
    thr = np.maximum(np.maximum(DE_WHITE, Z_WHITE * noise), SPARK_K * near) + np.maximum(leak(s9) - leak(s5), 0)
    m = (E > thr) & ((D >= 0) & (D <= deep) & (s9 < 0.5))[:, None]
    lb, _ = ndi.label(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)))
    out = []
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        q = (lb[sl] == j) & m[sl]
        area = q.sum() * STEP ** 2
        r, c = np.nonzero(q)
        if area < MIN_WHITE_MM2:
            continue
        dep = D[sl[0]][r]
        if dep.min() > 0.15 or np.ptp(dep) < 0.05:                            # 沒有碰到切邊的、只有一個取樣厚的亮線不列
            continue
        e = E[sl][q]
        out.append({"r": sl[0].start + r, "c": sl[1].start + c, "deep": float(dep.max()), "ex": float(e.mean()),
                    "score": float((Z_WHITE * e / thr[sl][q]).mean() * np.sqrt(area))})
    return out


def _marks(F):
    """一條帶子（線性光）→ (記號, 搬正的帶子, 位移, 模糊)。"""
    Q, off = _aligned(F)
    sig, n = _blur(Q), F.shape[1]
    near = lambda p, q: min(abs(np.median(p["c"]) - np.median(q["c"])), n - abs(np.median(p["c"]) - np.median(q["c"]))) <= (np.ptp(p["c"]) + np.ptp(q["c"]) + 2) / 2
    out = _find(Q, sig, BANDS[0])
    for q in _find(Q, sig, BANDS[1]):                                          # 深的那一組：同一個地方只有分數比較高才換掉淺的
        same = [p for p in out if near(p, q)]
        if q["deep"] > 0.3 and q["score"] > max([p["score"] for p in same], default=0):
            out = [p for p in out if not any(p is s for s in same)] + [dict(q, second=True)]
    return out, Q, off, sig


def _explained(m, Q, P, off, sig):
    """官方圖（P，同一條帶子）在這個記號的位置印了多少白，佔量到的多少。圖和照片的對比不一樣：照前後 4 mm 兩邊的花紋換算，花紋對不上（相關不到 0.4）就算 0。"""
    a, b, _ = BANDS[1 if m["deep"] > 0.3 or m.get("second") else 0]
    y = ((D[:, None] + off - D[0]) / STEP).astype(np.float32)
    x = np.repeat(np.arange(Q.shape[1], dtype=np.float32)[None], len(D), 0)
    w = _whiter(cv2.remap(P.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), a, b)[0]
    r = (D >= 0.35) & (D < 1.35)
    f, g = (np.clip(ndi.gaussian_filter(v[r], 1.5, mode=("nearest", "wrap")), -60, 60) for v in (_whiter(Q, a, b, ndtr(-D / sig))[0], w))
    run = lambda v: ndi.uniform_filter1d(v.sum(0), 161, mode="wrap")
    fg, ff, gg = run(f * g), run(f * f), run(g * g)
    k = np.where(fg / np.sqrt(ff * gg + 1e-6) > 0.4, np.clip(fg / (gg + 1e-6), 0, 1.2), 0)
    return float((ndi.maximum_filter(w, size=(3, 5), mode=("nearest", "wrap")) * k)[m["r"], m["c"]].mean() / m["ex"])


def find(stack, outside, strip, ppm, margin_mm):
    """stack、outside、strip 和 glint.check 的一樣；strip["print"] = 官方圖搬到照片卡片座標（reference.WORK_PPM，uint8 RGB；沒有圖是 None）。
    回傳 [{"x_mm", "y_mm", "w_mm", "h_mm", "zone", "where", "score", "halves"（影片前半、後半各自也有 MIN_SCORE 以上）, "explained"（官方圖解釋得了多少，沒有圖是 None）}]。"""
    from .reference import WORK_PPM
    k = len(strip["x"])
    n = int(round(k * strip["step"] / STEP))
    at = np.minimum((np.arange(n) + 0.5) * k / n, k - 1).astype(int)
    x, y = (strip[a][at] + D[:, None] * strip[b][at] for a, b in (("x", "nx"), ("y", "ny")))
    mx, my = (((v + margin_mm) * ppm).astype(np.float32) for v in (x, y))
    seen = ~np.stack([cv2.remap(o.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=1).any(0) for o in outside])
    F = np.stack([cv2.remap(f, mx, my, cv2.INTER_LINEAR) for f in stack]).astype(np.float32) / 255

    def quiet(use):
        ok = seen[use]
        v = np.sort(np.where(ok[:, None, :, None], F[use], np.float32(2)), axis=0)                 # 看不到的格排到最後，只在看得到的格裡取百分位
        k = np.maximum(ok.sum(0) - 1, 0) * QUIET / 100
        i = np.floor(k).astype(int)
        lo, hi = (np.take_along_axis(v, j[None, None, :, None], 0)[0] for j in (i, np.minimum(i + 1, np.maximum(ok.sum(0) - 1, 0))))
        S = (lo + (hi - lo) * (k - i)[:, None]).astype(np.float32)
        see = np.nonzero(ok.any(0))[0]
        if not len(see):
            return None, None
        return _lin(S[:, see[np.abs(np.arange(n)[:, None] - see[None]).argmin(1)]]), ok.any(0)      # 一格都看不到的位置補旁邊的，那裡的記號不列
    full, vis = quiet(slice(None))
    if full is None:
        return []
    half = len(F) // 2
    parts = [quiet(s)[0] for s in (slice(0, half), slice(half, None))]
    halves = [[] if p is None else [m for m in _marks(p)[0] if m["score"] >= MIN_SCORE] for p in parts]
    marks, Q, off, sig = _marks(full)
    P = None
    if strip.get("print") is not None:
        px, py = ((strip[a][at] + np.maximum(D, 0)[:, None] * strip[b][at]) * WORK_PPM for a, b in (("x", "nx"), ("y", "ny")))   # 官方圖沒有卡外：外面照邊上的顏色
        P = _lin(cv2.remap(strip["print"], px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255)
    out = []
    for m in marks:
        if m["score"] < MIN_SCORE or not vis[m["c"]].all():
            continue
        xs, ys = x[m["r"], m["c"]], y[m["r"], m["c"]]
        zone = str(strip["zone"][at[int(np.median(m["c"]))]])
        out.append({"x_mm": float((xs.min() + xs.max()) / 2), "y_mm": float((ys.min() + ys.max()) / 2), "w_mm": float(np.ptp(xs) + STEP), "h_mm": float(np.ptp(ys) + STEP),
                    "where": zone, "zone": "corner" if len(zone) == 2 else "edge", "score": round(m["score"], 2),
                    "halves": all(any(len(np.intersect1d(m["c"], q["c"])) for q in h) for h in halves),
                    "explained": None if P is None else round(_explained(m, Q, P, off, sig), 2)})
    return sorted(out, key=lambda m: -m["score"])
