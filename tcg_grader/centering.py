"""量測印刷框的位置，算出置中比例。

所有取樣都在卡片 mm 座標中做，再用 Hinv 對應回原始照片取值。
不重新取樣整張影像，不做銳化或對比增強。

每一邊的做法：
1. 沿著「真正的外緣」（card.edge_offset，卡片彎曲時不是直線）往內取剖面，所以邊框寬度是從真實外緣量的。
2. 沿邊方向做移動中位數：單一亮點（全像箔的閃點、白點、小字）不會留下來。
3. 每個位置比較「外側一小段」和「內側一小段」的平均顏色，得到階梯強度。
   只看局部的顏色落差，所以陰影造成的緩慢明暗變化、整條邊框的顏色不一樣都不影響。
4. 印刷框 = 一條和外緣平行的直線，很多剖面都在同一個距離有階梯。對所有可能的直線投票，
   取票數夠多的直線裡最外面的一條（邊框是最外圈顏色一致的那一帶）。
5. 在這條線附近用梯度最大的位置定出次像素邊界點，做穩健直線擬合。
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter1d, median_filter

from .card import ASPECT_OK, CARD_H_MM, CARD_W_MM, SIDES, _robust_line, aspect_slack, edge_offset, to_image
from .quality import BOW_TILT_PP

STEP_MM = 0.02              # 剖面方向的取樣間隔
POS_STEP_MM = 0.05          # 沿邊方向的取樣間隔
SEARCH_MM = (0.3, 8.0)      # 從卡片外緣往內搜尋印刷框的範圍
MIN_BORDER_MM = 0.9         # 比這個窄的不當成邊框（外緣的白邊、切邊的反光）
END_MARGIN_MM = 5.0         # 每邊兩端 5 mm 不用（卡片圓角 3 mm + 印刷框自己的圓角）
MEDIAN_MM = 0.8             # 沿邊移動中位數的寬度：比閃點、小字的筆畫寬，比印刷框的歪斜小很多
WIN_MM = 0.3                # 階梯兩側各取 0.3 mm 的平均顏色（比模糊寬度 0.1–0.2 mm 大）
GAP_MM = 0.04               # 兩段中間空 0.04 mm × 2，跨過模糊的過渡區
MIN_STEP_DE = 3.0           # 階梯至少 ΔE 3；陰影裡的藍框和藍色漩渦只差 ΔE 4–6（pikachu_back 左邊）
NOISE_K = 2.5               # 階梯也要大於邊框本身雜訊的 2.5 倍（真實照片邊框雜訊 ΔE 0.6–2.4，全像銀框和反光處最高）
MAX_SLOPE = 0.03            # 印刷框相對外緣最多歪 0.03 mm/mm（1.7 度）
SLOPE_STEP = 0.002
RIDGE_TOL_MM = 0.04         # 相鄰位置的階梯要在 ±0.04 mm 內才算同一條線
RIDGE_LAG_MM = 0.5          # 「相鄰位置」= 沿邊 0.5 mm 外：插圖裡斜的線條過不了這一關
MIN_COVER = 0.30            # 一條線至少要有 30% 的位置支持：真實照片的印刷框最低 0.63（擾動後 0.49），邊框裡的小字和弱線最高 0.27
REL_COVER = 0.6             # 取「支持率 ≥ 最高者 × 0.6」的線裡最外面的一條（外面一圈細線 + 裡面一條粗線時取外面）
BIN = 5                     # 每 5 個位置（0.25 mm）取一個邊界點
REFINE_MM = 0.12            # 邊界點在候選線 ±0.12 mm 內找
LINE_TOL_MM = 0.05          # 穩健直線擬合的內點距離
EDGE_SIGMA_MM = 0.02        # 每邊寬度的不確定度下限：合成照片的寬度誤差 0.003–0.030 mm，真實照片擾動 10 次的標準差最大 0.013 mm
BACK_SUM_MM = {"lr": (5.9, 6.9), "tb": (6.4, 7.4)}  # Pokémon 背面「左+右」「上+下」的合理範圍：三張真實背面量到 6.34–6.36 和 6.79–6.90，各留 ±0.5 mm

_ZH = {"top": "上", "right": "右", "bottom": "下", "left": "左"}


def _length(side):
    return CARD_W_MM if side in ("top", "bottom") else CARD_H_MM


def _to_card(side, pos, inward):
    """(沿邊位置, 離直線外緣往內的距離) → 卡片座標 (x, y) mm。"""
    return {"top": (pos, inward), "bottom": (pos, CARD_H_MM - inward),
            "left": (inward, pos), "right": (CARD_W_MM - inward, pos)}[side]


def _strip(rgb, loc, side):
    """沿真實外緣展開的 Lab 條帶。回傳 (pos, offs, lab[npos, noff, 3], 每個 pos 的外緣偏移)。

    offs 是離「真實外緣」往內的距離；真實外緣 = 直線外緣往外 edge_offset（定位模組量的）。
    """
    pos = np.arange(END_MARGIN_MM, _length(side) - END_MARGIN_MM + 1e-6, POS_STEP_MM)
    reach = MAX_SLOPE * (_length(side) / 2 - END_MARGIN_MM)     # 歪斜的線在兩端會超出搜尋範圍這麼多
    offs = np.arange(SEARCH_MM[0], SEARCH_MM[1] + reach + WIN_MM + GAP_MM + STEP_MM, STEP_MM)
    edge = edge_offset(loc, side, pos) if "edge_curve" in loc else np.zeros_like(pos)
    X, Y = _to_card(side, pos[:, None], offs[None, :] - edge[:, None])
    xi, yi = to_image(loc["Hinv"], np.broadcast_to(X, (len(pos), len(offs))), np.broadcast_to(Y, (len(pos), len(offs))))
    h, w = rgb.shape[:2]
    x0, x1 = int(np.clip(np.floor(xi.min()), 0, w - 2)), int(np.clip(np.ceil(xi.max()) + 1, 2, w))
    y0, y1 = int(np.clip(np.floor(yi.min()), 0, h - 2)), int(np.clip(np.ceil(yi.max()) + 1, 2, h))
    crop = rgb[y0:y1, x0:x1]
    arr = np.stack([map_coordinates(crop[..., c], [yi - y0, xi - x0], order=1, mode="nearest")
                    for c in range(3)], -1).astype(np.float32)
    lab = cv2.cvtColor(arr.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(arr.shape)
    return pos, offs, lab, edge


def _step_map(lab):
    """每個 (位置, 距離) 的階梯強度：內側 WIN_MM 的平均顏色 − 外側 WIN_MM 的平均顏色（Lab ΔE）。

    回傳 (沿邊中位數後的 lab, 強度 D)。D[:, j] 的階梯位置在樣本 j−1 和 j 中間。
    """
    m = median_filter(lab, size=(int(MEDIAN_MM / POS_STEP_MM) | 1, 1, 1), mode="nearest")
    w, g, n = int(round(WIN_MM / STEP_MM)), int(round(GAP_MM / STEP_MM)), lab.shape[1]
    cs = np.cumsum(np.pad(m, ((0, 0), (1, 0), (0, 0))), axis=1, dtype=np.float64)
    j = np.arange(w + g, n - w - g)
    D = np.zeros(lab.shape[:2], np.float32)
    D[:, j] = np.linalg.norm((cs[:, j + g + w] - cs[:, j + g]) - (cs[:, j - g] - cs[:, j - g - w]), axis=2) / w
    return m, D


def _threshold(m, offs):
    """階梯門檻：邊框本身的雜訊 × NOISE_K，至少 MIN_STEP_DE。

    雜訊 = 最外圈（外緣往內 SEARCH_MM[0]–MIN_BORDER_MM，一定是邊框）裡，沿邊相隔一個中位數視窗的兩處、
    各取 WIN_MM 平均顏色的色差中位數。沿邊比較，所以邊框很窄時印刷框的階梯不會被算成雜訊。
    """
    w, lag = int(round(WIN_MM / STEP_MM)), int(round(MEDIAN_MM / POS_STEP_MM)) + 1
    j = np.arange(0, np.searchsorted(offs, MIN_BORDER_MM) - w + 1)
    cs = np.cumsum(np.pad(m, ((0, 0), (1, 0), (0, 0))), axis=1, dtype=np.float64)
    mean = (cs[:, j + w] - cs[:, j]) / w
    noise = float(np.median(np.linalg.norm(mean[lag:] - mean[:-lag], axis=2)))
    return max(NOISE_K * noise, MIN_STEP_DE)


def _ridge(D, thr):
    """階梯「山脊」：沿剖面是局部最大、強度夠，而且沿邊 RIDGE_LAG_MM 外的鄰居在同一個距離也有。"""
    tol, lag = int(round(RIDGE_TOL_MM / STEP_MM)), int(round(RIDGE_LAG_MM / POS_STEP_MM))
    peak = (D >= thr) & (D >= maximum_filter1d(D, 2 * int(round(WIN_MM / 2 / STEP_MM)) + 1, axis=1))  # ±WIN_MM/2 內最大
    near = maximum_filter1d(peak.astype(np.uint8), 2 * tol + 1, axis=1) > 0
    side = np.zeros_like(peak)
    side[:-lag] |= near[lag:]
    side[lag:] |= near[:-lag]
    return maximum_filter1d((peak & side).astype(np.float32), 2 * tol + 1, axis=1)


def _lines(S, pos, offs):
    """對直線 off = a + b·(pos − 中點) 投票。回傳 [(a, b, 支持率)]，由外到內；支持率 = 線上有山脊的位置比例。"""
    npos, noff = S.shape
    t = pos - pos.mean()
    slopes = np.arange(-MAX_SLOPE, MAX_SLOPE + 1e-9, SLOPE_STEP)
    idx = np.arange(noff)
    R = np.zeros((len(slopes), noff), np.float32)
    for k, b in enumerate(slopes):
        shift = np.rint(b * t / STEP_MM).astype(int)
        for s in np.unique(shift):
            j = idx + s
            ok = (j >= 0) & (j < noff)
            R[k, ok] += S[shift == s].sum(0)[j[ok]]
    R /= npos
    lo, hi = np.searchsorted(offs, [MIN_BORDER_MM, SEARCH_MM[1]])
    best = R[:, lo:hi].max(0)
    sep = int(round(WIN_MM / 2 / STEP_MM))              # 相距 0.15 mm 內只留最高的峰
    peak = (best >= maximum_filter1d(best, 2 * sep + 1)) & (best >= 0.5 * MIN_COVER)
    peak[[0, -1]] = False                               # 搜尋範圍邊上的不是峰
    return [(float(offs[lo + i]) - STEP_MM / 2, float(slopes[R[:, lo + i].argmax()]), float(best[i]))
            for i in np.nonzero(peak)[0]]


def _refine(m, pos, offs, a, b, thr):
    """在候選線附近定出每個位置的次像素邊界。回傳 (pos, 寬度) 的陣列（只有找到清楚階梯的位置）。

    剖面投影到「內側顏色 − 外側顏色」的方向，取梯度最大的位置（模糊邊界的中點），拋物線內插。
    """
    w, g, r = int(round(WIN_MM / STEP_MM)), int(round(GAP_MM / STEP_MM)), int(round(REFINE_MM / STEP_MM))
    out = []
    for i in range(BIN // 2, len(pos), BIN):
        c = int(round((a + b * (pos[i] - pos.mean()) - offs[0]) / STEP_MM))
        if c - g - w < 0 or c + g + w > len(offs):
            continue
        outer, inner = m[i, c - g - w:c - g].mean(0), m[i, c + g:c + g + w].mean(0)
        d = inner - outer
        de = float(np.linalg.norm(d))
        if de < thr:
            continue
        seg = (m[i, c - g - w:c + g + w] - outer) @ d / de**2          # 外側 ≈ 0，內側 ≈ 1
        grad = np.gradient(gaussian_filter1d(seg, 1.5))                # 只沿剖面平滑（對稱，不移動邊界）
        lo = g + w - r
        k = lo + int(np.argmax(grad[lo:lo + 2 * r + 1]))
        if k in (lo, lo + 2 * r):
            continue                                                   # 最大值在搜尋範圍的邊上：不是這條線
        y0, y1, y2 = grad[k - 1], grad[k], grad[k + 1]
        sub = np.clip(0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-12), -1, 1)
        out.append((pos[i], offs[0] + (c - g - w + k + sub) * STEP_MM))
    return np.array(out, np.float64).reshape(-1, 2)


STEP_W_MM = 0.06            # 乾淨的印刷框：窄視窗量到的台階半高寬 ≈ 照片的模糊寬度 + 0.06 mm 以內
                            # （合成 7 張 28 邊：模糊 0.10–0.12 時是 0.14–0.18；真實背面 12 邊：模糊 0.10–0.20 時是 0.12–0.22）
STEP_W_TOL_MM = 0.06        # 比這個再寬 0.06 mm 以上 = 界線本身是兩條貼在一起的線或一段漸層，多出來的寬度的一半算進不確定度
                            # （合成深色邊框併線的 4 邊：寬 0.32–0.48 mm，實際誤差 0.09–0.18 mm；pikachu_front 左邊 0.30、sylveon_front 四邊 0.26–0.36）
NARROW_MM = 0.1             # 找「貼得很近的第二條線」用的窄視窗：WIN_MM 0.3 分不開相距 0.25 mm 的兩個台階
NEAR_MM = (0.14, 0.5)       # 第二條線在選到的線外面 0.14–0.5 mm 內才算（更近的是同一個模糊台階，更遠的投票自己分得開）
NEAR_REL = 0.3               # 外面那個台階至少要有主台階的 30% 高
NEAR_DE = 1.5               # 而且比邊框本身的起伏高 1.5 ΔE（沿整條邊取中位數以後，雜訊只剩零點幾）


def _outer_step(m, pos, offs, a, b):
    """選到的線外面很近的地方，有沒有第二個台階。回傳 (外面那個台階的位置或 None, 主台階的半高寬 mm)。

    深色邊框 + 印刷框外圈一條細線時，「邊框→細線」的台階很弱、「細線→插圖」很強，兩個只差 0.25 mm，
    0.3 mm 的視窗會把它們併成一個、定在裡面那個。這裡沿著選到的線把整條邊疊起來（取中位數），用 0.1 mm 的視窗重看一次。
    邊框在哪個台階結束由 _band_t 決定：細線是邊框和內側中間的顏色時在外面那個；比邊框更深（或比淺色邊框更亮）的描邊算邊框，在主台階。
    """
    w, noff = int(round(NARROW_MM / STEP_MM)), m.shape[1]
    span = np.arange(-int(round((NEAR_MM[1] + 0.15) / STEP_MM)), int(round(0.2 / STEP_MM)) + 1)
    c = np.rint((a + b * (pos - pos.mean()) - offs[0]) / STEP_MM).astype(int)
    J = c[:, None] + span[None, :]
    rows = (J.min(1) - w >= 0) & (J.max(1) + w < noff)
    if rows.sum() < 0.5 * len(pos):
        return None, None
    cs = np.cumsum(np.pad(m[rows], ((0, 0), (1, 0), (0, 0))), axis=1, dtype=np.float64)
    i, J = np.arange(rows.sum())[:, None], J[rows]
    P = np.median(np.linalg.norm((cs[i, J + w] - cs[i, J]) - (cs[i, J] - cs[i, J - w]), axis=2) / w, axis=0)
    d = span * STEP_MM
    base = float(np.median(P[d < -NEAR_MM[1]]))
    main = float(P[np.abs(d) <= REFINE_MM].max()) - base
    near = (d <= -NEAR_MM[0]) & (d >= -NEAR_MM[1])
    peak = near & (P >= maximum_filter1d(P, 2 * w + 1)) & (P - base >= max(NEAR_REL * main, NEAR_DE))
    k = int(np.argmax(np.where(np.abs(d) <= REFINE_MM, P, -1)))
    half = P - base >= 0.5 * main                                    # 主台階的半高寬：從最高點往兩邊走到掉到一半
    lo, hi = k, k
    while lo > 0 and half[lo - 1]:
        lo -= 1
    while hi < len(P) - 1 and half[hi + 1]:
        hi += 1
    width = float((hi - lo + 1) * STEP_MM)
    if not peak.any() or a + d[peak][0] < MIN_BORDER_MM:
        return None, width
    return float(a + d[peak][0]), width


BAND_T = 0.0                # 窄條的亮度在邊框亮度「外面」（比深色邊框更深、或比淺色邊框更亮）= 一條描邊，歸邊框
                            # （本專案自己定的，見 README「第二段」；真實背面右邊的描邊 t = −0.65，0 就是「和邊框一樣亮」，不是調出來的數）


def _band_t(m, pos, offs, a, b, outer):
    """外面那個台階（outer）和主台階（a）中間那一窄條的亮度，在「邊框亮度 → 內側亮度」上的位置 t（0 = 邊框、1 = 內側）。

    t < 0：窄條比邊框更偏離內側（深色邊框外再一條更深的描邊），它不是兩種顏色之間的過渡，肉眼看是邊框的邊緣，
    邊框在主台階結束（第二條線在模糊的照片裡也看不到，每張照片都取主台階才會一樣）。
    0 ≤ t：窄條是邊框和內側之間的另一種顏色，邊框色在外面那個台階就結束了（原本的做法，test_close_outer_line_is_found_with_a_narrow_window）。
    只用 L*：0.14–0.5 mm 的窄條在照片裡只有 3–20 px，JPEG/HEIC 的色度只存一半解析度，色度在這麼窄的地方被抹開；肉眼分辨細線也是靠亮度。
    沿著選到的線把整條邊疊起來取中位數，窄條取兩個台階的正中間（模糊是對稱的，中點不會被拉向任何一邊）。
    只在 _outer_step 看得到第二個台階時才會用到：合成的卡上描邊約 0.15–0.25 mm 寬。更寬的（約 0.3 mm 以上）投票時就被當成主線，
    照樣量到描邊外緣；約 0.25–0.28 mm 時看照片糊不糊（修復輪 R1-1，README 有寫）。卡主有一張卡（Ditto 背面上邊）就是約 0.38 mm 的深色描邊：
    反光把邊框打亮，t = 0.04（剛過 0），量到描邊外緣；取內緣上下佔比差約 2.7 個百分點。只有這一邊在 0 附近（其他描邊約 −0.65），不夠拿來改界線：
    差多少留在整張卡置中的 ±（blacklabel._gap），不改這裡（第 13 輪 Q-030）。
    """
    c = np.rint((a + b * (pos - pos.mean()) - offs[0]) / STEP_MM).astype(int)
    w, g = int(round(WIN_MM / STEP_MM)), int(round(GAP_MM / STEP_MM))
    k_out, k_mid = int(round((outer - a) / STEP_MM)), int(round((outer - a) / 2 / STEP_MM))
    span = np.arange(k_out - g - w, g + w + 1)
    J = c[:, None] + span[None, :]
    rows = (J.min(1) >= 0) & (J.max(1) < m.shape[1])
    if rows.sum() < 0.5 * len(pos):
        return None
    prof = np.median(m[rows][np.arange(rows.sum())[:, None], J[rows]][..., 0], axis=0)
    border = prof[:w].mean()                                      # 外面那個台階再往外 GAP_MM 起的 WIN_MM
    inside = prof[-w:].mean()                                     # 主台階往內 GAP_MM 起的 WIN_MM
    if abs(inside - border) < 1e-6:
        return None
    return float((prof[k_mid - span[0]] - border) / (inside - border))


def _band_reads_as_border(m, pos, offs, a, b, outer):
    t = _band_t(m, pos, offs, a, b, outer)
    return t is not None and t < BAND_T


def measure_side(rgb, loc, side):
    """量一邊的邊框寬度。回傳 dict：

    ok、reason（失敗時）、width_mm（邊的中點、從真實外緣量）、sigma_mm、tilt_mm_per_mm（寬度沿邊的變化率）、
    rms_mm、inliers、n、coverage（0–1，多少比例的位置找到印刷框）、confidence（"高"|"中"|"低"）、
    notes（降低可信度的原因）、near_line_mm（取了外面那條線時兩條線的距離）、thin_line_mm（外圈描邊算進邊框時描邊的寬）、points（[沿邊位置, 離直線外緣往內的距離] mm，給報告畫圖用）、
    candidates（所有候選線 [寬度, 斜率, 支持率]）、step_de（印刷框兩側的色差中位數）。
    """
    pos, offs, lab, edge = _strip(rgb, loc, side)
    m, D = _step_map(lab)
    thr = _threshold(m, offs)
    cands = _lines(_ridge(D, thr), pos, offs)
    out = {"ok": False, "candidates": [list(c) for c in cands], "n": len(range(BIN // 2, len(pos), BIN))}
    strong = [c for c in cands if c[2] >= MIN_COVER]
    if not strong:
        out["reason"] = "找不到印刷框：這一邊沒有一條和卡片邊緣平行的清楚界線（可能是滿版卡，或邊框和圖案顏色太接近）"
        return out
    top = max(c[2] for c in strong)
    a, b, cover = next(c for c in strong if c[2] >= REL_COVER * top)
    outer, step_w = _outer_step(m, pos, offs, a, b)
    thin = None
    if outer is not None and _band_reads_as_border(m, pos, offs, a, b, outer):
        thin, outer = a - outer, None                              # 描邊歸邊框：每張照片都取主台階（模糊的照片看不到描邊，也只會取到主台階）
    pts = _refine(m, pos, offs, a if outer is None else outer, b, thr)
    if outer is not None and len(pts) < MIN_COVER * out["n"]:      # 外面那個台階太弱、定不出位置：用原來的線，量的就是主台階，不留「取外面那條」的註記和不確定度
        pts, outer = _refine(m, pos, offs, a, b, thr), None
    if len(pts) < MIN_COVER * out["n"]:
        out["reason"] = "找不到印刷框：界線太模糊，定不出位置"
        return out
    p0, dvec, rms, nin = _robust_line(pts, tol=LINE_TOL_MM)
    slope = dvec[1] / dvec[0]
    width = p0[1] + (pos.mean() - p0[0]) * slope
    coverage = nin / out["n"]
    n_eff = max(nin * BIN * POS_STEP_MM / MEDIAN_MM, 1.0)       # 中位數視窗內的點不獨立
    sigma = float(np.hypot(rms / np.sqrt(n_eff), EDGE_SIGMA_MM))
    j = np.clip(np.rint((pts[:, 1] - offs[0]) / STEP_MM).astype(int), 0, len(offs) - 1)
    i = np.clip(np.rint((pts[:, 0] - pos[0]) / POS_STEP_MM).astype(int), 0, len(pos) - 1)
    notes = []
    if coverage < 0.5:
        notes.append(f"只有 {coverage:.0%} 的位置看得到印刷框")
    if any(c[0] < a - WIN_MM / 2 and c[2] >= MIN_COVER for c in cands):  # 比 MIN_COVER 弱的不提：真實照片邊框裡無害的弱線是 0.16–0.27
        notes.append("邊框裡還有另一條比較弱的平行線")
    edge_w = float(np.median([e["edge_width_px"] for e in loc["edges"].values()]) / loc["px_per_mm"]) if "edges" in loc else None
    if step_w is not None and edge_w is not None and step_w - (edge_w + STEP_W_MM) > STEP_W_TOL_MM:
        extra = (step_w - edge_w - STEP_W_MM) / 2
        notes.append(f"印刷框的界線有 {step_w:.2f} mm 寬，比照片的模糊（{edge_w:.2f} mm）寬很多：邊框在哪裡結束有 ±{extra:.2f} mm 的不確定")
        sigma = float(np.hypot(sigma, extra))
    if outer is not None:
        notes.append(f"印刷框外圈有兩條貼得很近的線（相距 {a - outer:.2f} mm），取外面那條；取錯的話這一邊會差 {a - outer:.2f} mm")
        sigma = float(np.hypot(sigma, (a - outer) / 2))
    if thin is not None:
        notes.append(f"印刷框外圈有一條 {thin:.2f} mm 的描邊（亮度在邊框外側，不是過渡色），算進邊框")
    out.update({"ok": coverage >= MIN_COVER, "width_mm": float(width), "sigma_mm": sigma,
                "tilt_mm_per_mm": float(slope), "rms_mm": float(rms), "inliers": int(nin),
                "coverage": float(coverage), "step_de": float(np.median(D[i, j])), "notes": notes,
                "near_line_mm": None if outer is None else float(a - outer), "thin_line_mm": None if thin is None else float(thin),
                "step_width_mm": step_w,
                "points": np.column_stack([pts[:, 0], pts[:, 1] - np.interp(pts[:, 0], pos, edge)]).tolist()})
    if not out["ok"]:
        out["reason"] = f"找不到印刷框：只有 {coverage:.0%} 的位置對得上同一條直線"
    return out


def _ratio(a, b, sa, sb):
    s = a + b
    r = max(a, b) / s * 100
    sr = 100 * np.hypot(b / s**2 * sa, a / s**2 * sb)
    return float(r), float(sr)


def _cross_check(sides, face):
    """四邊互相檢查。印刷框是一個長方形：四邊的歪斜要是同一個角度；背面的邊框總寬有已知的範圍。

    只加註記、降低可信度，不改數字。
    """
    k = {"left": 1, "right": -1, "top": -1, "bottom": 1}        # 印刷整個轉一個角度時，四邊寬度變化率的正負號
    tilt = {s: k[s] * sides[s]["tilt_mm_per_mm"] for s in SIDES}
    med = float(np.median(list(tilt.values())))
    for s in SIDES:
        off = abs(tilt[s] - med) * (_length(s) / 2 - END_MARGIN_MM)     # 這一邊兩端和其他三邊差多少 mm
        if off > 0.15:                                                  # 真實照片 20 邊裡 19 邊 ≤ 0.11 mm，1 邊 0.21 mm（目視確認真的歪）
            sides[s]["notes"].append(f"這一邊的歪斜和其他三邊不一致（兩端差 {off:.2f} mm）")
    out = {"print_tilt_deg": float(np.degrees(med)),
           "lr_sum_mm": sides["left"]["width_mm"] + sides["right"]["width_mm"],
           "tb_sum_mm": sides["top"]["width_mm"] + sides["bottom"]["width_mm"], "warnings": []}
    if face == "back":
        for axis, pair in (("lr", ("left", "right")), ("tb", ("top", "bottom"))):
            lo, hi = BACK_SUM_MM[axis]
            if not lo <= out[axis + "_sum_mm"] <= hi:
                out["warnings"].append(f"背面{_ZH[pair[0]]}{_ZH[pair[1]]}邊框加起來 {out[axis + '_sum_mm']:.2f} mm，"
                                       f"不在英文寶可夢卡背的正常範圍 {lo}–{hi} mm：可能有一邊找錯")
                for s in pair:
                    sides[s]["notes"].append("邊框總寬不在英文寶可夢卡背的正常範圍")
    return out


def measure(rgb, loc, face=None):
    """量四邊的邊框寬度和置中比例。face="back" 時多檢查英文寶可夢卡背的邊框總寬（只警告，不改數字；
    別種卡背的邊框不一樣寬，呼叫的人不要給：scan.analyse_face）。

    回傳 dict：sides（每邊見 measure_side）、ok；ok 時還有
      lr、tb          寬邊佔比（≥ 50，給規則表用）和 lr_sigma、tb_sigma
      left_pct、right_pct、top_pct、bottom_pct   每邊佔比，left_pct = 左 ÷ (左 + 右) × 100
      worst、best、worst_sigma、best_sigma、sigmas（每邊寬度的不確定度 mm）
      confidence      四邊裡最低的可信度；print_tilt_deg、lr_sum_mm、tb_sum_mm、warnings
    不 ok 時有 reason（哪幾邊找不到印刷框）。
    """
    sides = {s: measure_side(rgb, loc, s) for s in SIDES}
    out = {"sides": sides, "ok": all(v["ok"] for v in sides.values())}
    if not out["ok"]:
        bad = [s for s in SIDES if not sides[s]["ok"]]
        for s in SIDES:
            sides[s]["confidence"] = "低"
        out["reason"] = "、".join(_ZH[s] for s in bad) + "邊" + sides[bad[0]]["reason"]
        out["confidence"] = "低"
        return out
    out.update(_cross_check(sides, face))
    for s in SIDES:
        v = sides[s]
        v["confidence"] = "低" if len(v["notes"]) > 1 else "中" if v["notes"] else "高"
    w = {s: sides[s]["width_mm"] for s in SIDES}
    sg = {s: sides[s]["sigma_mm"] for s in SIDES}
    lr, slr = _ratio(w["left"], w["right"], sg["left"], sg["right"])
    tb, stb = _ratio(w["top"], w["bottom"], sg["top"], sg["bottom"])
    if "bow_mm" in loc and "tilt_deg" in loc:                       # 彎曲的卡歪著拍：透視修正假設卡片是平的，多出來的誤差算進不確定度
        extra = BOW_TILT_PP * max(abs(v) for v in loc["bow_mm"].values()) * loc["tilt_deg"]
        slr, stb = float(np.hypot(slr, extra)), float(np.hypot(stb, extra))
        out["bow_tilt_pp"] = float(extra)
    if "aspect_err" in loc:                                          # 寬高比不對 = 有一邊的外緣偏了，但不知道是哪一邊：算進不確定度
        off = max(abs(loc["aspect_err"]) - ASPECT_OK - aspect_slack(loc.get("tilt_deg", 0.0)), 0.0)
        slr = float(np.hypot(slr, _ratio(w["left"], w["right"], off * CARD_W_MM, 0.0)[1]))
        stb = float(np.hypot(stb, _ratio(w["top"], w["bottom"], off * CARD_H_MM, 0.0)[1]))
    left = w["left"] / (w["left"] + w["right"]) * 100
    top = w["top"] / (w["top"] + w["bottom"]) * 100
    conf = [sides[s]["confidence"] for s in SIDES]
    out.update({"lr": lr, "lr_sigma": slr, "tb": tb, "tb_sigma": stb,
                "left_pct": float(left), "right_pct": float(100 - left),
                "top_pct": float(top), "bottom_pct": float(100 - top),
                "worst": max(lr, tb), "best": min(lr, tb),
                "worst_sigma": slr if lr >= tb else stb, "best_sigma": stb if lr >= tb else slr,
                "sigmas": sg, "confidence": "低" if "低" in conf else "中" if "中" in conf else "高"})
    return out
