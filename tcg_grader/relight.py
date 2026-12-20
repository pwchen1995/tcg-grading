"""會動的卡片：把掃光影片變成一小包真實的格，手機頁面拖一下手指，光就在自己的卡上移動。

每一面有掃光影片就做一包，放在 out/lab/relight/<掃描編號>/<面>/：
  00.jpg … NN.jpg  影片裡真的格（12–24 格），對齊到那一面的照片、轉正成和其他轉正圖一樣的幾何（63×88 mm 外加 1 mm），
                   12 px/mm；只挑清楚的格；照「光在卡上的位置」排好，從 0 拖到 N 光往同一個方向走。
                   卡片外緣（量到的輪廓）外 0.15 mm 以外塗成灰色；卡面在這一格跑出影片畫面的地方也塗灰（那裡不是相機拍到的）。
                   亮度就是相機錄到的，所有格共用一個倍率，沒有逐格調亮暗。
  manifest.json    每一格的光位置（mm）、光主要往哪走、每一格的對齊抖動（mm）、每個候選在哪一格最明顯（peaks）、
                   每一格卡面有多少落在影片畫面外、光帶看不看得到（看不到的格頁面不寫光在幾 mm）、
                   這一包能不能用、花了幾秒、記憶體最多用多少。

對齊、選格、轉正全部用 sweep.py 的函式（_sharpness、_pick、_reference、_register），這裡不另外寫一套。
全部是固定公式，沒有亂數，不用 AI。

    python -m tcg_grader.relight 20261219-135751-927c            # 寫到 out/lab/relight/
    python -m tcg_grader.relight 20261219-135751-927c --out 資料夾
"""
import argparse
import json
import warnings
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import sweep

PPM = 12.0                 # 這一包的解析度 px/mm（sweep 對齊用 16，最後縮成 12：手機看夠了，檔案小）
MARGIN_MM = sweep.MARGIN_MM
CARD_W_MM, CARD_H_MM = sweep.CARD_W_MM, sweep.CARD_H_MM
KEEP_OUT_MM = 0.15         # 輪廓外只留 0.15 mm，其餘塗灰（輪廓和影片對齊到約 0.05 mm；規定上限是 0.4 mm）
OUTSIDE_PAD_MM = 0.2       # 跑出畫面的地方往內多塗 0.2 mm（雙三次內插會從畫面邊上借 2 px）
GREY = 128                 # 卡片外面的灰（aijudge.GREY = 0.5）
POOL = 48                  # 從影片挑幾格來對齊（每格約 0.13 s）；再從裡面挑 12–24 格進包
N_MIN, N_MAX = 12, 24
MIN_TRAVEL_MM = 15.0       # 光沿主方向至少走 15 mm（卡寬的四分之一），不到就說「光幾乎沒動」
MAX_JITTER_MM = 0.15       # 相鄰兩格在印刷特徵上的抖動（中位數）要在 0.15 mm 以內
MAX_PACK_BYTES = 2_500_000     # 先試著把整包壓到這麼大（JPEG 品質從 82 往下試到 64）
HARD_PACK_BYTES = 3_500_000    # 品質降到 64 還超過 2.5 MB 時，到這裡都還算能用：滿版閃卡正面（UMB1 3.2 MB、UMB2 3.0 MB）壓不下去，
                               # 其他八包都在 2.26–2.34 MB。只管流量，不參與判定；超過才說不能用
JPEG_QS = (82, 76, 70, 64)
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "out" / "lab" / "relight"
SIDE_ZH = {"+x": "左 → 右", "-x": "右 → 左", "+y": "上 → 下", "-y": "下 → 上"}
BAND_HALF_MM = 5.0         # 光帶：光的位置前後 5 mm
BAND_MIN_SHARE = 0.2       # 卡面的反光有 20% 以上集中在光帶裡，才說「看得到光帶」（平均散開約 11%）。
                           # 只決定頁面要不要寫「光在幾 mm」，不參與任何判定，也不影響挑格


def _size():
    return int(round((CARD_W_MM + 2 * MARGIN_MM) * PPM)) + 1, int(round((CARD_H_MM + 2 * MARGIN_MM) * PPM)) + 1


def _to12(rect16):
    """sweep 的 16 px/mm 轉正圖 → 12 px/mm（同一個原點：x_px = (x_mm + 1) × ppm）。"""
    k = PPM / sweep.PPM
    src = cv2.GaussianBlur(rect16, (0, 0), 0.45)                      # 縮小前先去掉會疊影的細節
    return cv2.warpAffine(src, np.float32([[k, 0, 0], [0, k, 0]]), _size(), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _outline_mask(outline):
    """量到的外緣（mm 的一圈點）→ 12 px/mm 的卡片範圍（bool）。沒有輪廓就用名義外形（63×88、圓角 3 mm）。"""
    w, h = _size()
    m = np.zeros((h, w), np.uint8)
    if outline is None:
        x = np.arange(w)[None, :] / PPM - MARGIN_MM
        y = np.arange(h)[:, None] / PPM - MARGIN_MM
        dx = np.maximum(np.maximum(3.0 - x, x - (CARD_W_MM - 3.0)), 0)
        dy = np.maximum(np.maximum(3.0 - y, y - (CARD_H_MM - 3.0)), 0)
        return (x >= 0) & (x <= CARD_W_MM) & (y >= 0) & (y <= CARD_H_MM) & (np.hypot(dx, dy) <= 3.0)
    cv2.fillPoly(m, [np.round((np.asarray(outline, float) + MARGIN_MM) * PPM).astype(np.int32)], 1)
    return m > 0


def _disc(mm):
    r = max(1, int(round(mm * PPM)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# ---------------------------------------------------------------- 讀影片 → 對齊好的格

def _open(video):
    """影片解碼最多用 2 個執行緒（機器上還有別的工作）。"""
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        return cv2.VideoCapture(str(video), cv2.CAP_ANY, [cv2.CAP_PROP_N_THREADS, 2])
    return cv2.VideoCapture(str(video))


def _outside12(outside16):
    """sweep._register 的 "outside"（16 px/mm，卡片在這一格跑出影片畫面的地方）→ 12 px/mm，往內多塗 OUTSIDE_PAD_MM。沒有就回 None。"""
    if outside16 is None:
        return None
    k = PPM / sweep.PPM
    o = cv2.warpAffine(outside16.astype(np.uint8) * 255, np.float32([[k, 0, 0], [0, k, 0]]), _size(), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE) > 0
    return cv2.dilate(o.astype(np.uint8), _disc(OUTSIDE_PAD_MM)) > 0 if o.any() else o


def _video_frames(video):
    """影片路徑或影像 list → 產生 (影片裡第幾格, uint8 RGB)。路徑：第一遍算清晰度、用 sweep._pick 挑，第二遍只解碼挑到的。"""
    if not isinstance(video, (str, Path)):
        sharp = [sweep._sharpness(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR)) for f in video]
        keep, info = sweep._pick(sharp, 30.0, POOL)
        return ((i, np.asarray(video[i])) for i in keep), info
    cap = _open(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sharp = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        sharp.append(sweep._sharpness(f))
    cap.release()
    if not sharp:
        raise ValueError("影片讀不出來")
    keep, info = sweep._pick(sharp, fps, POOL)

    def gen():
        want, i = set(keep), -1
        cap = _open(video)
        while want:
            ok, f = cap.read()
            if not ok:
                break
            i += 1
            if i in want:
                want.discard(i)
                yield i, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        cap.release()
    return gen(), info


# ---------------------------------------------------------------- 光在哪裡

def _light(stack, inside, outs=None):
    """每一格的光：卡面上比「沒反光時」多出來的線性亮度，在 3 px/mm 上算。

    沒反光時 = 每個像素在各格的第 20 百分位（先除掉每格的曝光：相機看到反光會自己調暗，用最沒反光的 10% 對齊）。
    光的位置 = 最亮那一半（反光量 ≥ 這一格最大值的一半）的加權中心。回傳 (位置 N×2 mm, 最大反光量 N, 反光圖 N×h×w, 卡面平均反光量 N)。
    """
    q = 4
    m = cv2.resize(cv2.erode(inside.astype(np.uint8), _disc(1.0)), None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA) > 0
    Y = np.stack([cv2.GaussianBlur(sweep._linear(cv2.resize(f, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA)), (0, 0), 1.0)
                  for f in stack])
    med = np.maximum(np.median(Y, 0), 1e-3)
    gain = np.array([max(float(np.percentile((y / med)[m], 10)), 1e-3) for y in Y])
    Yn = Y / gain[:, None, None]
    glare = (Yn - np.percentile(Yn, 20, axis=0)[None]) * m[None]
    h, w = m.shape
    for k, o in enumerate(outs or []):                                 # 跑出畫面的地方是補出來的像素，不算反光
        if o is not None and o.any():
            glare[k][cv2.resize(o.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0] = 0
    xs = (np.arange(w) * q) / PPM - MARGIN_MM
    ys = (np.arange(h) * q) / PPM - MARGIN_MM
    pos, peak = np.zeros((len(stack), 2)), np.zeros(len(stack))
    amount = np.array([float(np.maximum(g, 0)[m].mean()) for g in glare])
    for k, g in enumerate(glare):
        peak[k] = g.max()
        wt = np.maximum(g - 0.5 * peak[k], 0)
        s = wt.sum()
        pos[k] = ((wt.sum(0) * xs).sum() / s, (wt.sum(1) * ys).sum() / s) if s > 0 else (np.nan, np.nan)
    return pos, peak, glare, amount


def _axis(pos):
    """光主要往哪個方向走：位置的主成分。方向取「往右」或「往下」為正。回傳 (單位向量, 名稱)。"""
    c = pos - pos.mean(0)
    _, vec = np.linalg.eigh(c.T @ c)
    a = vec[:, -1]
    i = int(np.argmax(np.abs(a)))
    if a[i] < 0:
        a = -a
    return a, ("+x" if i == 0 else "+y")


def _choose(pos, s, n):
    """從看得到光的格裡挑 n 格，照主方向的位置 s 排好，讓光每一步在卡上（2D）走差不多一樣遠。

    動態規劃：格先照 s 排；從 s 最前面 10% 內的某一格開始、到最後面 10% 內的某一格結束，
    每一步的代價 = (這一步的 2D 距離 − 理想步長)²，理想步長 = 主方向總長 ÷ (n − 1)。
    光跳到旁邊（例如手換了一條路線掃回來）會讓那一步特別長，所以不會被挑。回傳 pos 的索引（照 s 排好）。"""
    order = np.argsort(s, kind="stable")
    P, S = pos[order], s[order]
    m = len(order)
    span = S[-1] - S[0]
    ideal = span / (n - 1)
    step = np.linalg.norm(P[None, :, :] - P[:, None, :], axis=2)
    cost = (step - ideal) ** 2
    cost[np.tril_indices(m)] = np.inf                                  # 只能往前（s 變大）
    INF = np.inf
    best = np.full((n, m), INF)
    back = np.zeros((n, m), int)
    best[0, S <= S[0] + 0.1 * span] = 0.0
    for k in range(1, n):
        tot = best[k - 1][:, None] + cost
        back[k] = np.argmin(tot, 0)
        best[k] = tot[back[k], np.arange(m)]
    ends = np.nonzero(S >= S[-1] - 0.1 * span)[0]
    j = int(ends[np.argmin(best[n - 1, ends])])
    if not np.isfinite(best[n - 1, j]):
        return [int(i) for i in order[np.linspace(0, m - 1, n).round().astype(int)]]
    path = [j]
    for k in range(n - 1, 0, -1):
        j = int(back[k, j])
        path.append(j)
    return [int(order[i]) for i in path[::-1]]


def _band_share(glare, pos, a, pick):
    """每一格：光的位置前後 BAND_HALF_MM 裡的反光 ÷ 整個卡面的反光（3 px/mm 的反光圖）。"""
    h, w = glare.shape[1:]
    xs = (np.arange(w) * 4) / PPM - MARGIN_MM
    ys = (np.arange(h) * 4) / PPM - MARGIN_MM
    along = xs[None, :] * a[0] + ys[:, None] * a[1]
    out = []
    for k in pick:
        g = np.maximum(glare[k], 0)
        tot = float(g.sum())
        out.append(float(g[np.abs(along - pos[k] @ a) <= BAND_HALF_MM].sum()) / tot if tot > 0 else 0.0)
    return out


# ---------------------------------------------------------------- 對齊抖動（印刷特徵、避開反光）

JIT_GRID_MM = 4.0          # 每 4 mm 一個 3 mm 的小塊（和 sweep 精修的格子錯開，不拿同一批點量自己）
JIT_NCC = 0.8


def _jitter(a, b, ga, gb, inside):
    """相鄰兩格在印刷特徵上的位移（mm）：兩格都沒反光、兩個方向都有紋路的小塊，用 sweep._match 比。回傳 (中位數, 第 90 百分位, 用了幾塊)。"""
    La, Lb = sweep._bandpass(sweep._lightness(a)), sweep._bandpass(sweep._lightness(b))
    gx, gy = cv2.Sobel(La, cv2.CV_32F, 1, 0), cv2.Sobel(La, cv2.CV_32F, 0, 1)
    r = int(1.5 * PPM)
    s = sweep.SEARCH_PX
    h, w = La.shape
    safe = cv2.erode(inside.astype(np.uint8), _disc(1.0)) > 0
    pts = []
    for cy in np.arange(r + s + 1 + 0.5 * JIT_GRID_MM * PPM, h - r - s - 1, JIT_GRID_MM * PPM).astype(int):
        for cx in np.arange(r + s + 1 + 0.5 * JIT_GRID_MM * PPM, w - r - s - 1, JIT_GRID_MM * PPM).astype(int):
            sl = (slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1))
            if not safe[sl].all():
                continue
            qy, qx = cy // 4, cx // 4
            if max(ga[qy, qx], gb[qy, qx]) >= sweep.LIT_Y:            # 這裡有反光：不量
                continue
            J = np.array([[np.sum(gx[sl] ** 2), np.sum(gx[sl] * gy[sl])], [np.sum(gx[sl] * gy[sl]), np.sum(gy[sl] ** 2)]])
            lam = np.linalg.eigvalsh(J)
            if lam[0] / gx[sl].size < 0.05:                            # 只有一個方向有紋路（直線）：量不出沿線的位移
                continue
            pts.append((cx, cy, La[sl].copy(), np.eye(2)))
    if len(pts) < 5:
        return None, None, len(pts)
    d, q = sweep._match(Lb, pts)
    ok = q > JIT_NCC
    if ok.sum() < 5:
        return None, None, int(ok.sum())
    n = np.linalg.norm(d[ok], axis=1) / PPM
    return float(np.median(n)), float(np.percentile(n, 90)), int(ok.sum())


# ---------------------------------------------------------------- 每個候選在哪一格最明顯

def _hp_stack(pack, inside, outs=None):
    """每一格的 L* 細節（減掉附近 1 mm 的平均，只用卡片內、這一格有拍到的像素）。這一格沒拍到的地方是 NaN。"""
    out = []
    for k, f in enumerate(pack):
        o = outs[k] if outs else None
        m = (inside & ~o if o is not None else inside).astype(np.float32)
        bm = np.maximum(cv2.GaussianBlur(m, (0, 0), PPM), 1e-3)
        L = sweep._lightness(f)
        hp = (L - cv2.GaussianBlur(L * m, (0, 0), PPM) / bm) * inside
        if o is not None and o.any():
            hp[o] = np.nan
        out.append(hp)
    return np.stack(out)


def _box(c):
    """候選的外框（12 px/mm 的 slice），四周各加 0.3 mm、至少 1 mm 見方。"""
    hw, hh = max(c["w_mm"] / 2 + 0.3, 0.5), max(c["h_mm"] / 2 + 0.3, 0.5)
    return c["x_mm"] - hw, c["y_mm"] - hh, c["x_mm"] + hw, c["y_mm"] + hh


def _box_value(dev, inside, x0, y0, x1, y1):
    """dev：N×h×w。框裡（卡片內的像素）|dev| 的平均，每一格一個值（框裡有影片沒拍到的像素 = NaN）；框有一半以上在卡外回傳 None。"""
    sl = (slice(int(round((y0 + MARGIN_MM) * PPM)), int(round((y1 + MARGIN_MM) * PPM)) + 1),
          slice(int(round((x0 + MARGIN_MM) * PPM)), int(round((x1 + MARGIN_MM) * PPM)) + 1))
    m = inside[sl]
    if m.size == 0 or m.mean() < 0.5:
        return None
    return np.abs(dev[(slice(None),) + sl])[:, m].mean(1)


def _peak(dev, inside, c):
    """候選這裡和「它自己在整段掃光的中位數」差最多的那一格。

    量法：每一格的 L* 細節減掉這個位置在整包的中位數，取框裡絕對值的平均。
    比較的對象：沿著最近那條卡邊平移的 8 個一樣大的框（離外緣一樣深），每一格扣掉它們的中位數 = 差異（L*），
    單位 = 它們扣完以後的起伏（全部格合起來的 1.4826 × MAD）。每一格的 z 都不到 sweep.Z_GROW（3.0，掃光偵測「往外長」的那個門檻）
    = 掃光在這裡看不出東西 → null。看得出來的格裡，挑「這裡 ÷ 附近」最大的那一格。
    """
    x0, y0, x1, y1 = _box(c)
    spot = _box_value(dev, inside, x0, y0, x1, y1)
    if spot is None:
        return None, "框有一半以上在卡片外"
    unseen = [int(i) for i in np.nonzero(~np.isfinite(spot))[0]]
    if len(unseen) == len(spot):
        return {"frame": None, "frames_unseen": unseen}, "每一格影片都沒拍到這裡"
    cx, cy = c["x_mm"], c["y_mm"]
    d_edge = {"x": min(cx, CARD_W_MM - cx), "y": min(cy, CARD_H_MM - cy)}
    along = "x" if d_edge["y"] <= d_edge["x"] else "y"             # 離上下邊近：沿 x 平移；離左右邊近：沿 y 平移
    step = (x1 - x0 if along == "x" else y1 - y0) + 1.0
    ring = []
    for k in (1, 2, 3, 4):
        for sgn in (-1, 1):
            dx, dy = (sgn * k * step, 0) if along == "x" else (0, sgn * k * step)
            v = _box_value(dev, inside, x0 + dx, y0 + dy, x1 + dx, y1 + dy)
            if v is not None:
                ring.append(v)
    if len(ring) < 4:
        return None, "附近能比較的地方不夠"
    ring = np.stack(ring)                                           # R×N（影片沒拍到的 = NaN，不拿來比）
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # 某一格附近全部沒拍到：那一格是 NaN
        base = np.nanmedian(ring, 0)
        e = spot - base
        resid = (ring - base[None]).ravel()
        resid = resid[np.isfinite(resid)]
        noise = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))), 0.05) if len(resid) else 0.05
        zs = e / noise
        ratio = spot / np.maximum(base, 0.05)
    curve = [round(float(v), 2) if np.isfinite(v) else None for v in e]
    sig = np.nonzero(np.isfinite(zs) & (zs >= sweep.Z_GROW))[0]     # 這一格沒拍到這裡（NaN）就不能當最明顯的格
    if not len(sig):
        if not np.isfinite(zs).any():
            return {"frame": None, "frames_unseen": unseen, "curve": curve}, "附近能比較的地方影片都沒拍到"
        k = int(np.nanargmax(zs))
        return {"frame": None, "strength_L": round(float(e[k]), 2), "z": round(float(zs[k]), 2), "curve": curve,
                "frames_unseen": unseen}, "掃光在這裡看不出東西"
    k = int(sig[np.argmax(ratio[sig])])                             # 看得出來的格裡，「這裡 ÷ 附近」最大的那一格：反光大片蓋過來時附近也一起變花，用比值才不會挑到那種格
    return {"frame": k, "strength_L": round(float(e[k]), 2), "z": round(float(zs[k]), 2), "ratio": round(float(ratio[k]), 2),
            "frames_visible": [int(i) for i in sig], "frames_unseen": unseen, "curve": curve}, None


def peaks(pack, inside, cands, outs=None):
    """pack：排好的格（12 px/mm uint8 RGB）；outs：每一格影片沒拍到的地方（可省略）。回傳 {候選 id: {...}}。

    frame 是「推算比較容易看到」的那一格，不是唯一看得到的那一格（frames_visible 是全部看得出來的格）。"""
    hp = _hp_stack(pack, inside, outs)
    if np.isnan(hp).any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dev = hp - np.nanmedian(hp, 0)[None]
    else:
        dev = hp - np.median(hp, 0)[None]
    out = {}
    for c in cands:
        p, why = _peak(dev, inside, c)
        row = {"x_mm": c["x_mm"], "y_mm": c["y_mm"], "w_mm": c["w_mm"], "h_mm": c["h_mm"],
               "frame": None, "strength_L": None, "z": None, "why_null": why}
        if p:
            row.update(p)
        if row["frame"] is None:
            row["why_null"] = why or "掃光在這裡看不出東西"
        out[c["id"]] = row
    return out


# ---------------------------------------------------------------- 一面

def _mem_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1e6 if sys.platform == "darwin" else r / 1e3, 1)   # macOS 是 bytes，Linux 是 KB


def _safe_out(out_dir):
    """掃描紀錄裡面只准寫進 <編號>/relight/<面>/（scan.build_relight 用）；原始上傳檔 upload/ 和其他結果一律不准。"""
    from . import store
    out_dir = Path(out_dir).resolve()
    scans = Path(store.ROOT).resolve()
    if out_dir == scans or scans in out_dir.parents:
        rel = out_dir.relative_to(scans).parts
        if len(rel) < 3 or rel[1] != "relight":
            raise ValueError("不能寫進 out/scans/（卡主的資料）；只有 <編號>/relight/<面>/ 可以")
    return out_dir


class Interrupted(Exception):
    """should_stop() 說要讓路（伺服器有掃描在等）：這一面先不做，輸出資料夾留給呼叫的人清。"""


def build_face(video, photo, out_dir, corners=None, outline=None, candidates=(), probes=(), face=None, should_stop=None):
    """一面。video：影片路徑或影像 list；photo：同一面的照片（uint8 / float RGB，已轉到和 result.json 一樣的方向）；
    corners：卡片四角在照片上的 px（TL, TR, BR, BL）；outline：量到的外緣（mm 的一圈點，可省略）；
    candidates：result.json 這一面的候選；probes：額外要量的位置（同樣的欄位，例如上一次掃描的候選），結果另外列。
    回傳 manifest（dict），同時寫進 out_dir。"""
    t0 = time.time()
    out_dir = _safe_out(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("[0-9][0-9].jpg"):                        # 重做時舊的格先清掉（只清自己的輸出資料夾）
        old.unlink()
    ref = sweep._reference({"image": sweep._load(photo), "corners": corners})
    del photo
    inside = _outline_mask(outline)
    keep = cv2.dilate(inside.astype(np.uint8), _disc(KEEP_OUT_MM)) > 0
    gen, info = _video_frames(video)
    stack, src, regs, outs, why = [], [], [], [], {}
    for i, u8 in gen:
        if should_stop is not None and should_stop():            # 每一格檢查一次：有掃描在等就馬上讓出記憶體和 CPU
            raise Interrupted()
        warped, r = sweep._register(u8, ref)
        if warped is None:
            why[r["why"]] = why.get(r["why"], 0) + 1
            continue
        stack.append(_to12(warped))
        outs.append(_outside12(r.pop("outside", None)))                 # 舊版 sweep 沒有給：None = 沒量
        src.append(i)
        regs.append(r)
    del ref
    man = {"version": 1, "face": face, "ppm": PPM, "margin_mm": MARGIN_MM, "size_px": list(_size()),
           "geometry": "x_px = (x_mm + 1) × 12，y 同；卡片 63 × 88 mm，和其他轉正圖同一個原點",
           "video": {"frames_total": info["total"], "fps": info["fps"], "picked": info["kept"],
                     "dropped_blur": info["dropped_blur"], "registered": len(stack), "not_registered": why},
           "usable": False, "why_unusable": None, "frames": [], "peaks": {}, "probes": {}}

    def finish(reason=None):
        man["why_unusable"] = reason
        man["usable"] = reason is None
        man["seconds"] = round(time.time() - t0, 2)
        man["peak_memory_mb"] = _mem_mb()
        man["peak_memory_note"] = "整個程式到目前為止的最高值（ru_maxrss），不是只算這一面"
        (out_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
        return man

    if len(stack) < N_MIN:
        return finish("能對齊的清楚格只有 %d 格（至少要 %d 格）" % (len(stack), N_MIN))
    pos, lit, glare, amount = _light(stack, inside, outs)
    ok = np.nonzero((lit >= sweep.LIT_Y) & np.isfinite(pos[:, 0]))[0]
    if len(ok) < N_MIN:
        return finish("看得到反光的格只有 %d 格（至少要 %d 格）：光沒有照到卡面" % (len(ok), N_MIN))
    a, name = _axis(pos[ok])
    s = pos[ok] @ a
    travel = float(s.max() - s.min())
    man["axis"] = {"vector": [round(float(v), 3) for v in a], "name": name, "zh": SIDE_ZH[name], "travel_mm": round(travel, 1),
                   "off_axis_sd_mm": round(float(np.std(pos[ok] @ np.array([-a[1], a[0]]))), 1)}
    man["light_method"] = ("每一格扣掉「沒反光時」（各格第 20 百分位，先除掉每格曝光）的線性亮度 = 反光量；"
                           "光的位置 = 反光量 ≥ 這一格最大值一半的地方的加權中心（3 px/mm 上算，卡片外緣往內 1 mm 以外不算）")
    if travel < MIN_TRAVEL_MM:
        return finish("光沿著主方向只走了 %.0f mm（至少要 %.0f mm）：光幾乎沒動" % (travel, MIN_TRAVEL_MM))
    n = int(min(N_MAX, len(ok)))
    pick = [int(ok[j]) for j in _choose(pos[ok], s, n)]

    # 共用一個倍率：所有格卡面上第 99.5 百分位調到 242（不會有新的過曝），最多亮 1.6 倍、不調暗
    vals = np.concatenate([stack[k][inside].max(1) for k in pick])
    hi = float(np.percentile(vals, 99.5))
    gain = float(np.clip(242.0 / max(hi, 1.0), 1.0, 1.6))
    lin = np.arange(256) / 255.0
    lin = np.where(lin <= 0.04045, lin / 12.92, ((lin + 0.055) / 1.055) ** 2.4) * gain
    lut = np.clip(np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.minimum(lin, 1.0) ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.uint8)
    shown = [keep & ~outs[k] if outs[k] is not None else keep for k in pick]   # 卡外、影片沒拍到的地方 → 灰
    pack = [np.where(sh[..., None], lut[stack[k]], GREY).astype(np.uint8) for sh, k in zip(shown, pick)]
    measured = all(outs[k] is not None for k in pick)
    out_frac = [float((outs[k] & inside).sum() / inside.sum()) if outs[k] is not None else None for k in pick]
    band = _band_share(glare, pos, a, pick)
    man["gain"] = {"value": round(gain, 3), "how": "所有格共用：卡面第 99.5 百分位亮度調到 242，只調亮、最多 1.6 倍，在線性光上乘"}

    jit = [None] + [_jitter(pack[i - 1], pack[i], glare[pick[i - 1]], glare[pick[i]], inside) for i in range(1, len(pick))]
    js = [j[0] for j in jit[1:] if j and j[0] is not None]
    steps = np.diff([float(s[np.where(ok == k)[0][0]]) for k in pick])
    man["quality"] = {"jitter_median_mm": round(float(np.median(js)), 3) if js else None,
                      "jitter_max_pair_mm": round(float(np.max(js)), 3) if js else None,
                      "jitter_pairs_measured": len(js), "jitter_pairs_total": len(pick) - 1,
                      "jitter_how": "相鄰兩格：兩格都沒反光、兩個方向都有紋路的 3 mm 小塊（每 4 mm 一塊），相關係數 > 0.8 的位移中位數",
                      "light_monotonic": bool(np.all(steps > 0)),
                      "light_amount_jump_max": round(float(np.max(np.abs(np.diff(amount[pick]))) / max(np.median(amount[pick]), 1e-6)), 2),
                      "light_amount_jump_how": "相鄰兩格卡面平均反光量差多少（÷ 整包中位數）：大 = 拖的時候會一亮一暗地閃",
                      "light_band_hidden_frames": [i for i, b in enumerate(band) if b < BAND_MIN_SHARE],
                      "light_band_how": "光的位置前後 %.0f mm 裡的反光 ÷ 整個卡面的反光；不到 %.0f%% = 看不到集中的光帶（例如閃膜整片在閃），"
                                        "這種格頁面不寫光在幾 mm。只影響頁面怎麼寫，不影響挑格和判定" % (BAND_HALF_MM, 100 * BAND_MIN_SHARE),
                      "card_outside_video_max": round(max(out_frac), 4) if measured else None,
                      "card_outside_video_how": "卡面在這一格跑出影片畫面的比例；那裡塗灰、不算反光、不拿來找最明顯的格" if measured
                                                else "沒量（sweep._register 沒有給 outside）",
                      "light_jump_max_mm": round(float(np.max(np.linalg.norm(np.diff(pos[pick], axis=0), axis=1))), 1), "light_step_mm": {"min": round(float(steps.min()), 2),
                      "median": round(float(np.median(steps)), 2), "max": round(float(steps.max()), 2)},
                      "registration_residual_px16": {"median": round(float(np.median([regs[k]["residual_px"] for k in pick])), 3),
                                                     "max": round(float(np.max([regs[k]["residual_px"] for k in pick])), 3)}}

    bytes_total, q_used = 0, None
    for q in JPEG_QS:
        enc = [cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_OPTIMIZE, 1])[1]
               for f in pack]
        bytes_total, q_used = sum(len(e) for e in enc), q
        if bytes_total <= MAX_PACK_BYTES:
            break
    for i, (k, e) in enumerate(zip(pick, enc)):
        (out_dir / ("%02d.jpg" % i)).write_bytes(e.tobytes())
        jm = jit[i]
        man["frames"].append({"file": "%02d.jpg" % i, "video_frame": int(src[k]), "time_s": round(float(src[k]) / info["fps"], 3),
                              "light_mm": [round(float(pos[k, 0]), 2), round(float(pos[k, 1]), 2)],
                              "light_along_axis_mm": round(float(pos[k] @ a), 2), "light_strength": round(float(lit[k]), 3), "light_amount": round(float(amount[k]), 4),
                              "jitter_from_prev_mm": None if jm is None or jm[0] is None else round(jm[0], 3),
                              "jitter_from_prev_p90_mm": None if jm is None or jm[1] is None else round(jm[1], 3),
                              "jitter_patches": None if jm is None else jm[2],
                              "registration_residual_mm": round(regs[k]["residual_px"] / sweep.PPM, 3),
                              "light_band_share": round(band[i], 3), "light_band_seen": bool(band[i] >= BAND_MIN_SHARE),
                              "card_outside_video": None if out_frac[i] is None else round(out_frac[i], 4),
                              "bytes": len(e)})
    man["pack_bytes"], man["jpeg_quality"] = int(bytes_total), q_used
    pouts = [outs[k] for k in pick] if measured else None
    man["peaks"] = peaks(pack, inside, candidates, pouts)
    man["probes"] = peaks(pack, inside, probes, pouts) if probes else {}

    bad = []
    jq = man["quality"]
    if jq["jitter_median_mm"] is None:
        bad.append("量不到對齊抖動（沒有避開反光的印刷特徵）")
    elif jq["jitter_max_pair_mm"] > MAX_JITTER_MM:
        bad.append("相鄰兩格對齊抖動最多 %.2f mm（要在 %.2f mm 以內）" % (jq["jitter_max_pair_mm"], MAX_JITTER_MM))
    if not jq["light_monotonic"]:
        bad.append("光的位置沒有一路往同一個方向")
    if bytes_total > HARD_PACK_BYTES:
        bad.append("整包 %.1f MB，超過 %.1f MB" % (bytes_total / 1e6, HARD_PACK_BYTES / 1e6))
    return finish("；".join(bad) or None)


# ---------------------------------------------------------------- 一次掃描

def _scan_inputs(scan_id, face):
    from PIL import Image, ImageOps
    from . import card, store
    d = json.loads((store.path(scan_id) / "result.json").read_text())["faces"].get(face) or {}
    video = store.upload(scan_id, face + "_sweep")
    photo = store.upload(scan_id, face)
    if video is None or photo is None or video.suffix.lower() not in sweep.VIDEO_EXT or not d.get("geom"):
        return None
    if photo.suffix.lower() in (".heic", ".heif"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(photo) as im:                                    # 和 imageio.load_rgb 一樣套 EXIF 方向，但直接留 uint8（省 300 MB）
        u8 = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    if d.get("rotated180"):
        u8 = np.ascontiguousarray(u8[::-1, ::-1])
    Hinv = np.array(d["geom"]["Hinv"])                               # 卡片 mm → 照片 px（scan.py 存的定位結果，不重新找卡片）
    corners = np.float32([card.to_image(Hinv, x, y) for x, y in ((0, 0), (CARD_W_MM, 0), (CARD_W_MM, CARD_H_MM), (0, CARD_H_MM))])
    return {"video": video, "photo": u8, "corners": corners, "outline": d.get("outline"), "candidates": d.get("candidates") or []}


def build(scan_id, out=None, faces=("front", "back"), probes=None):
    """一次掃描的每一面（有掃光影片的）各做一包，寫到 <out>/<scan_id>/<面>/。回傳 {面: manifest}。
    probes：{面: [候選]} 額外要量的位置（例如另一次掃描的候選）。"""
    out = _safe_out(Path(out) if out else DEFAULT_OUT)
    res = {}
    for face in faces:
        x = _scan_inputs(scan_id, face)
        if x is None:
            continue
        res[face] = build_face(x["video"], x.pop("photo"), out / scan_id / face, x["corners"], x["outline"], x["candidates"],
                               (probes or {}).get(face, ()), face)
        res[face]["scan_id"] = scan_id
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="掃光影片 → 會動的卡片（真實的格，照光的位置排好）")
    ap.add_argument("scan_id")
    ap.add_argument("--out", default=None, help="輸出資料夾（預設 out/lab/relight/）")
    a = ap.parse_args(argv)
    cv2.setNumThreads(2)
    res = build(a.scan_id, a.out)
    for face, m in res.items():
        print("%s：%s，%d 格，%.1f MB，%.1f 秒%s" % (face, "可以用" if m["usable"] else "不能用", len(m["frames"]),
              m.get("pack_bytes", 0) / 1e6, m["seconds"], "" if m["usable"] else "（%s）" % m["why_unusable"]))
    if not res:
        print("這次掃描沒有掃光影片")


if __name__ == "__main__":
    main()
