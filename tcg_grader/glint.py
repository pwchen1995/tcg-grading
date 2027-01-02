"""照片上的角磨白是反光還是露出來的白紙（第 13 輪 R13-1）：拿掃光影片裡「光沒照到這個角」的格來對質。

露出來的白紙不管光在哪裡都是白的；切邊的反光只在光斜斜照到時才亮。照片只有一張、光只有一個方向，兩種看起來一樣。
做法：把照片上那塊白照「比邊框亮幾倍」原樣貼到每一格的同一個位置、抹到影片的清晰度 = 真的磨白在影片裡應該量到多少（expected）；
和影片裡真的量到的（seen）比。量的是「邊框色和背景色混不出來的白」（和 damage._ring_whitening 同一個想法），ΔE。

只有條件都成立才標成反光（flagged）：光沒照到的格至少 MIN_DARK 格、應該量到的比這一面乾淨的卡邊本來就有的高（floor）、
真的量到的不到應該量到的 SEEN_MAX，而且影片裡真的看不到白：
沒有比乾淨的卡邊高、或不到 damage.DE_WHITE（光線暗、有霧的影片會把「應該有多白」算得太高：真的磨白量到 39、乾淨的卡邊 13，應該量到 113）。其他（沒有掃光、格數不夠、影片看不出這麼淡的白）都不標，和沒有這個模組一樣；格數不夠的那一個多帶一句 hint（TOO_FEW：先照磨白算，請再掃一次光）。
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from .damage import BG_SAME_DE, DE_WHITE, REF_MM, SEP_MIN

STEP = 0.05            # 帶子的取樣 mm（深度和沿邊都是）
D = np.arange(-0.5, 1.5, STEP)   # 深度：負的在卡外
REF = (D >= REF_MM[0]) & (D <= REF_MM[1])
FAR = D < -0.38        # 卡外這一段當背景
LOOK = (D >= -0.38) & (D <= 0.45)   # 找白的深度（對齊誤差、照片的白最深到 0.4 mm）
BLUR_MM = 0.07         # 影片的模糊（σ），貼上去的白抹到這個程度。換成 0.04–0.13：反光那一個 ratio 0.17–0.30，影片看得出來的真磨白最低 0.54（c886 背面左上角）
DARK_Y = 0.01          # 光沒照到：這一格邊框的線性亮度比沒有反光的時候高不到 0.01（和 sweep.DARK_GLARE 同一個數字）
ROUGH_DE = 12.0        # 這一格邊框裡面自己的亮點（第 98 百分位）要在 12 ΔE 以下：閃亮的顆粒在的格不能拿來看有沒有白
SHIFT = 8              # 沿邊容許 0.4 mm 的對齊誤差：量到的取最大的那個位置（偏向「看得到」）
MIN_DARK = 24          # 至少 24 格（第 13b 輪 Q-034；原本 8）。實測（2026-12-25）：十三次掃描 19 個角上候選，從光沒照到的格裡隨機抽 N 格重算。
                       #   真的磨白只有 d880 正面的三個會被標成反光，抽得越多越少（標成反光的次數／抽的次數）：
                       #     N        8           10          12          15         18         20         21        22        23       24–31
                       #     右上 609  1687/11021  1353/11021  1020/11021  629/11021  272/11021  127/11021  60/11021  29/11021  1/11021  0/11021
                       #     右上 626  282/15071   97/15071    16/15071    0          0          0          0         0         0        0（到 27）
                       #     左上 020  471/29059   18/29059    0           0          0          0（只有 20 格）
                       #   24 = 模糊用 BLUR_MM 0.07 時一次都沒有標錯的最小格數，只比最後標錯的 23 多 1 格。模糊假設得比較小（0.04）時 24 格還有 15/3000、25 格 1/3000，
                       #   26 格起 0.04–0.13 都是 0（複查重算，右上 609）：餘裕很小。其他 13 個真的磨白 8–20 格每一種抽約 420–2000 次，沒有一次標錯；另 2 個（927c）只有 2、5 格
                       #   反光（8d7e 背面左下角）全部 50 格、每隔一格留一格的 25 格都還是標成反光；影片連續的一半有時只剩 22、23 格，只用三分之一（16–17 格）就不夠，照磨白算、請再掃一次光
                       #   另一種做法（奇數格、偶數格都要標才算）：右上 609 抽 8 格還有 515/11021、20 格 24/11021 標錯，擋不住，所以改格數
TOO_FEW = "掃光影片裡光沒照到這個角的只有 %d 格，不夠分辨這塊白是露出來的白紙還是切邊的反光：先照磨白算，請再掃一次光"
SEEN_MAX = 0.4         # 量到的不到應該量到的 40% = 影片裡看不到。實測（2026-12-24，十三次掃描每一個角上的候選）：
                       #   反光（8d7e 背面左下角）0.20（量到 6.5、應該 32.9、乾淨的卡邊 16.9，50 格；只用一半的格 0.18–0.20）
                       #   影片看得出來的（expected > floor）真的磨白、小缺口 9 個：0.58–1.24（c886 左上 0.58、右上 0.74、2651 0.76、927c 0.96 和 1.00、461a 1.00、
                       #   2651 右上 1.02、92a6 1.07、4173 1.24）。0.4 在 0.20 和 0.58 的中間；反光的例子只有這一個
                       #   影片看不出來的 7 個不判：其中 461a 左上角一段很淡的真磨白是 0.38（應該量到 7.1、乾淨的卡邊就有 29.5）：沒有 floor 那一條會被當成反光
                       # 還有兩種靠近界的（審查）：d880 正面左上角的真磨白應該量到 12.3、乾淨的卡邊 13.8，只差一點就有本事回答：格數少的時候會被標成反光，見 MIN_DARK。
                       # 乾淨的卡邊比「應該量到的 40%」還高時（c886 背面 24 對 55），量到的不會低過 40% 又是反光殘影，這個檢查等於不會標：照磨白算


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)


def _lin(v):
    v = np.asarray(v, np.float32)
    return np.where(v <= 0.04045, v / 12.92, ((np.maximum(v, 0) + 0.055) / 1.055) ** 2.4)


def _srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def _excess(rgb):
    """一格的帶子（深度 × 沿邊）→ (每個位置最多有多少混不出來的白 ΔE, 白色有多少比例分得開, 邊框裡面自己的亮點)。"""
    L = _lab(rgb)
    ref = ndi.median_filter(np.median(L[REF], 0), size=(21, 1), mode="wrap")
    bg = ndi.median_filter(np.median(L[FAR], 0), size=(11, 1), mode="wrap")
    v = bg - ref
    u = np.where(np.linalg.norm(v, axis=-1, keepdims=True) > BG_SAME_DE, _unit(v), 0)
    tw = _unit(np.float32([100, 0, 0]) - ref)
    t = tw - (tw * u).sum(-1, keepdims=True) * u
    sep = np.linalg.norm(t, axis=-1)
    ex = ((L - ref) * _unit(t)).sum(-1)
    ex = ndi.gaussian_filter(ex, (0.5, 0.8), mode=("nearest", "wrap")) / np.maximum(sep, 0.05)
    rough = ndi.maximum_filter1d(np.percentile(((L - ref) * tw).sum(-1)[D >= REF_MM[0]], 98, axis=0), 21, mode="wrap")
    return ex[LOOK].max(0), sep, rough


def _paste(f, cols, mark, ratio):
    """把照片上那塊白（mark，亮度是邊框的 ratio 倍）貼到這一格的切邊上。切邊照這一格自己的位置（對齊誤差）。"""
    L = _lab(f[:, cols])
    away = np.linalg.norm(L - np.median(L[REF], 0), axis=-1)
    far = np.median(away[FAR], 0)
    edge = [np.nonzero(a > 0.5 * b)[0] for a, b in zip(away.T, far)]
    k = int(round(np.median([e[e < 20].max() + D[0] / STEP if (e < 20).any() else 0 for e in edge])))
    a, r = np.roll(mark, k, 0), np.roll(mark[..., None] * ratio, k, 0)
    s = (BLUR_MM / STEP, BLUR_MM / STEP)
    a, r = ndi.gaussian_filter(a, s), ndi.gaussian_filter(r, s + (0,))
    lin = _lin(f[:, cols])
    out = f.copy()
    out[:, cols] = _srgb((1 - a[..., None]) * lin + r * np.median(lin[REF], 0))
    return out


def _band(stack, outside, strip, ppm, margin_mm):
    """影片每一格沿著切邊攤平（格 × 深度 × 沿邊）。回傳 (帶子 0–1, 這一格這個位置在畫面裡, 每一欄是照片帶子的第幾欄)。"""
    n = int(round(len(strip["x"]) * strip["step"] / STEP))
    at = np.minimum((np.arange(n) + 0.5) * len(strip["x"]) / n, len(strip["x"]) - 1).astype(int)
    x, y, nx, ny = (strip[k][at] for k in ("x", "y", "nx", "ny"))
    mx = ((x + D[:, None] * nx + margin_mm) * ppm).astype(np.float32)
    my = ((y + D[:, None] * ny + margin_mm) * ppm).astype(np.float32)
    F = np.stack([cv2.remap(f, mx, my, cv2.INTER_LINEAR) for f in stack]).astype(np.float32) / 255
    return F, ~np.stack([cv2.remap(o.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=1).any(0) for o in outside]), at


NEXT_MM = 4.0          # 和兩邊 4 mm 內的切邊比
SHOWN_Q = 30           # 七成以上的格都要白這麼多
MIN_SHOWN = 8          # 這一段在畫面裡的格至少要這麼多


def shown(stack, outside, strip, ppm, margin_mm):
    """第 23 輪：照片外緣上的每一塊白，掃光影片裡是不是也比兩邊的切邊白 → {候選 id: 七成以上的格至少白多少 ΔE}。參數同 check。
    切邊的反光跟著光走、整條一起亮；露出來的白紙每一格都在同一個地方。只能拿來加強「是真的」，量不到不代表不是傷（影片比照片糊）。"""
    F, ok, at = _band(stack, outside, strip, ppm, margin_mm)
    E = []
    for f in F:
        L = _lab(f)
        ref = ndi.median_filter(np.median(L[REF], 0), size=(41, 1), mode="wrap")
        E.append(((L - ref) * _unit(np.float32([100, 0, 0]) - ref)).sum(-1)[(D >= -0.1) & (D <= 0.45)].max(0))
    E, n, out = np.array(E), len(at), {}
    near = lambda m, mm: ndi.maximum_filter1d(m, 2 * int(round(mm / STEP)) + 1, mode="wrap")
    white = near(strip["white"].any(0)[at], 0.3)
    for cid, cols in strip["whites"].items():
        m = np.isin(at, cols)
        side = near(m, NEXT_MM) & ~white
        use = ok[:, m | side].all(1)
        if m.any() and side.sum() >= 1 / STEP and use.sum() >= MIN_SHOWN:
            out[cid] = round(float(np.percentile(np.percentile(E[use][:, m], 75, axis=1) - np.median(E[use][:, side], axis=1), SHOWN_Q)), 1)
    return out


def check(stack, outside, strip, ppm, margin_mm):
    """stack：掃光對齊好、同一個曝光的格（uint8，卡片座標，外面留 margin_mm）；outside：每一格卡片跑出畫面的地方；
    strip：damage.detect 給的照片外緣帶子（見 damage.detect 的 strip）。
    回傳 {角上的候選 id: {"seen", "expected", "floor", "ratio", "frames", "flagged"}}；格數不夠的只有 frames、flagged = False 和 hint（TOO_FEW）。"""
    F, ok, at = _band(stack, outside, strip, ppm, margin_mm)
    n = len(at)
    Y = ndi.median_filter(np.median((_lin(F[:, REF]) * np.float32([0.2126, 0.7152, 0.0722])).sum(-1), 1), size=(1, 21), mode="wrap")
    base = np.nanpercentile(np.where(ok, Y, np.where(ok.any(0), np.nan, 0)), 20, axis=0)   # 沒有反光的時候：看得到的格裡第 20 百分位（一格都看不到的位置填 0，下面不會用到）
    E = [_excess(f) for f in F]
    row = np.clip(np.searchsorted(strip["d"], D), 0, len(strip["d"]) - 1)
    any_white = ndi.binary_dilation(strip["white"].any(0)[at], iterations=12)
    out = {}
    for cid, m in strip["marks"].items():
        c = np.nonzero(m.any(0)[at])[0]
        if not len(c):
            continue
        if c[-1] - c[0] > n / 2:                            # 跨過帶子的起點
            c = np.r_[c[c > n / 2], c[c <= n / 2]]
        use = [k for k in range(len(F)) if ok[k, c].all() and (Y[k, c] - base[c]).mean() < DARK_Y
               and E[k][2][c].mean() < ROUGH_DE and np.median(E[k][1][c]) >= SEP_MIN]
        if len(use) < MIN_DARK:
            out[cid] = {"frames": len(use), "flagged": False, "hint": TOO_FEW % len(use)}
            continue
        ph = _lin(cv2.cvtColor(strip["lab"][:, at[c]][row].astype(np.float32), cv2.COLOR_Lab2RGB))
        pr = _lin(cv2.cvtColor(strip["ref"][at[c]][None].astype(np.float32), cv2.COLOR_Lab2RGB))
        mark = m[:, at[c]][row].astype(np.float32)
        ratio = ph / np.maximum(pr, 0.004)
        # 照片上越白的位置算越重；量到的和應該量到的用同一組權重
        w = np.maximum(((strip["lab"][:, at[c]][row] - strip["ref"][at[c]]) * _unit(np.float32([100, 0, 0]) - strip["ref"][at[c]])).sum(-1).max(0), 1) ** 2
        val = lambda M, q: max(float((M[(q + s) % n] * w).sum() / w.sum()) for s in range(-SHIFT, SHIFT + 1))
        seen_map = np.median([np.where(E[k][1] >= SEP_MIN, E[k][0], 0) for k in use], 0)
        exp_map = np.median([_excess(_paste(F[k], c, mark, ratio))[0] for k in use], 0)
        clean = [val(seen_map, (c + s) % n) for s in range(0, n, 20) if not any_white[(c + s) % n].any()]
        seen, expected = val(seen_map, c), val(exp_map, c)
        floor = float(np.percentile(clean, 95)) if clean else np.inf   # 這一面沒有白的卡邊本來就會量到多少：應該量到的沒有比它高，影片就沒有本事回答
        out[cid] = {"seen": round(seen, 1), "expected": round(expected, 1), "floor": round(floor, 1), "ratio": round(seen / max(expected, 1e-3), 2),
                    "frames": len(use), "flagged": bool(expected > floor and seen < SEEN_MAX * expected and seen <= max(floor, DE_WHITE))}
    return out
