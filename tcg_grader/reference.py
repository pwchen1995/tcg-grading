"""參考比對：「這個地方本來應該長什麼樣子」。

傷痕偵測（damage.py）只會找「和周圍不一樣」的地方，可是正常的印刷也和周圍不一樣。
這個模組提供它缺的知識：
- 背面：每張 Pokémon 卡的背面都是同一個圖案。把掃過的背面對齊後疊起來，每個位置取中位數和離散程度，就是「背面模型」。
- 正面：用光學文字辨識讀出卡名和編號，下載同一張卡的官方圖（只下載一次，存在 refs/），對齊後當參考。

對齊一律對「印刷」不對「卡片外緣」：印刷相對裁切位置每張卡都不一樣（這正是置中在量的東西）。
照片的像素只從原圖取樣一次；被重新取樣的是模型和參考圖（它們本來就是平滑的統計量）。
全部是固定公式，沒有亂數（RANSAC 的亂數種子固定），單位 mm。
"""
import difflib
import functools
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from . import card
from .card import CARD_H_MM, CARD_W_MM
from .runlog import log

WORK_PPM = 20.0       # 工作解析度 px/mm：0.05 mm 一個像素；quality 要求照片至少 20 px/mm，所以不會放大照片
DATA = Path(__file__).parent / "data"
REFS = Path(__file__).parent.parent / "refs"
BACK_MODEL = DATA / "back_model.npz"
BACK_SAMPLES = DATA / "back_samples.npz"


def _size(ppm=WORK_PPM):
    return card._out_size(ppm, 0.0)                         # (寬, 高) px，和 card.rectify 一樣


# ---------------------------------------------------------------- 每張影像算三張圖

HP_MM = 1.0           # 「局部正規化的亮度」= 亮度減掉周圍 1 mm（高斯 σ）的平均
MED_MM = 0.6          # 和 damage.MED_MM 一樣：亮度減掉 0.6 mm 見方的中位數 = 和周圍差多少
BLOCK_MM = 0.5        # 粗糙度用 0.5 mm 的小塊估（和 damage.BLOCK_MM 一樣）


def _ln(img):
    """光線強弱不影響的亮度：66·ln((L*+16)/66)。整片變亮 k 倍只會加一個常數，所以減掉周圍以後不同照片可以直接比；
    在 L* = 50 附近 1 單位 = 1 個 L*。"""
    L = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[..., 0]
    return (66.0 * np.log((L + 16.0) / 66.0)).astype(np.float32)


def _block(a, b, q):
    """每 b×b 像素一塊，取第 q 分位數。"""
    hb, wb = a.shape[0] // b, a.shape[1] // b
    x = a[:hb * b, :wb * b].reshape(hb, b, wb, b).transpose(0, 2, 1, 3).reshape(hb, wb, b * b)
    k = int(q * (b * b - 1))
    return np.partition(x, k, axis=2)[..., k]


def _maps(img, ppm=WORK_PPM):
    """回傳 {"hp", "r", "ro", "noise", "block"}：
    hp  局部正規化的亮度（_ln 減掉周圍 1 mm 的平均）：不同曝光的照片可以直接比，對齊和模型都用它；
    r   L* 減掉周圍 0.6 mm 見方的中位數 = 和周圍差多少（和 damage.py 用的殘差同一種，單位 L*）；
    ro  粗糙度：每 0.5 mm 一塊，r 的離散程度是「同亮度最平滑的地方」的幾倍，取 log2（0 = 一樣，1 = 粗兩倍）；
    noise  每一塊的 r 離散程度（L*）。"""
    L = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[..., 0]
    ln = (66.0 * np.log((L + 16.0) / 66.0)).astype(np.float32)
    hp = ln - cv2.GaussianBlur(ln, (0, 0), HP_MM * ppm)
    Lh = L - cv2.GaussianBlur(L, (0, 0), HP_MM * ppm)
    u8 = np.clip(Lh * 2.0 + 128.0, 0, 255).astype(np.uint8)   # 中位數濾波只支援 8 位元：先減掉平滑背景再量化（±64 L*，一階 0.5）
    r = Lh - (cv2.medianBlur(u8, int(round(MED_MM * ppm)) | 1).astype(np.float32) - 128.0) / 2.0
    b = max(4, int(round(BLOCK_MM * ppm)))
    mad = _block(np.abs(r), b, 0.5) * 1.4826
    lb = cv2.resize(L[:mad.shape[0] * b, :mad.shape[1] * b], mad.shape[::-1], interpolation=cv2.INTER_AREA)
    cen, val = [], []
    for a in range(0, 100, 10):                              # 雜訊和亮度有關：每 10 個 L* 一組，取最平滑的 10%
        s = (lb >= a) & (lb < a + 10)
        if s.sum() >= 50:
            cen.append(a + 5.0)
            val.append(np.percentile(mad[s], 10))
    ref = np.interp(lb, cen, val) if cen else np.ones_like(mad)
    ro = np.log2(np.maximum(mad, 0.1) / np.maximum(ref, 0.1)).astype(np.float32)
    return {"hp": hp, "r": r, "ro": ro, "noise": np.maximum(mad, 0.3).astype(np.float32), "block": b}


def _chroma_rough(img, ppm=WORK_PPM):
    """每 0.5 mm 一塊，顏色（a*、b*）在 0.3 mm 以下的起伏。閃膜的彩虹紋會讓它變很大；一般印刷的顏色在這個尺度是平的。"""
    ab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[..., 1:]
    ab = ab - cv2.GaussianBlur(ab, (0, 0), 0.3 * ppm)
    return _block(np.hypot(ab[..., 0], ab[..., 1]), max(4, int(round(BLOCK_MM * ppm))), 0.5)


# ---------------------------------------------------------------- 對齊：把照片的印刷對到模型／參考圖的印刷

GRID_MM = 3.0         # 每 3 mm 一個 3 mm 的小塊做正規化相關比對
SEARCH_MM = (0.6, 0.3, 0.3)  # 三輪的搜尋半徑：粗對齊（SIFT）後的殘差實測 < 0.4 mm
MIN_NCC = 0.5         # 小塊的相關係數低於 0.5 不用（反光、閃膜、傷痕蓋掉印刷）
MIN_PATCHES = 40      # 至少 40 塊對得上才算對齊成功（背面實測 250–400 塊，正面 150 塊以上）
MIN_INLIERS = 25      # 粗對齊的 SIFT 內點至少 25 個
MAX_RESIDUAL_MM = 0.1  # 對齊後小塊殘差的中位數超過 0.1 mm = 對不準，不用


def _basis(x, y):
    """三次多項式的 10 個基底（x、y 是 mm，先換成 −1…1）。卡片彎曲、殘餘透視、印刷偏移都是平滑的，三次夠用。"""
    u, v = x / (CARD_W_MM / 2) - 1.0, y / (CARD_H_MM / 2) - 1.0
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], -1)


def _poly(coef, x, y):
    """多項式座標轉換：(x, y) mm → (..., 2) mm。"""
    with np.errstate(all="ignore"):                            # macOS 的 BLAS 在 matmul 會丟假的浮點警告
        return _basis(np.asarray(x, np.float64), np.asarray(y, np.float64)) @ coef


def _fit_poly(src, dst, w, M=None):
    """加權最小平方擬合 src → dst 的三次多項式（各 N×2，mm）。M = 每一點的 2×2 方向權重（只有一個方向有紋路時只約束那個方向）。
    高次項加一點點脊迴歸，讓沒有小塊的地方（單色邊框）不會亂飄。"""
    B = _basis(src[:, 0], src[:, 1])
    n = len(src)
    M = np.tile(np.eye(2), (n, 1, 1)) if M is None else M
    A = np.zeros((n, 2, 20))
    A[:, :, :10] = M[:, :, 0:1] * B[:, None, :]
    A[:, :, 10:] = M[:, :, 1:2] * B[:, None, :]
    b = np.einsum("nij,nj->ni", M, dst)
    sw = np.sqrt(w)[:, None, None]
    pen = np.r_[np.zeros(3), np.full(3, 0.02), np.full(4, 0.1)]   # 一次項不罰，二次項輕罰，三次項罰重一點
    ridge = np.diag(np.tile(pen, 2)) * np.sqrt(w.sum())
    lhs = np.vstack([(A * sw).reshape(-1, 20), ridge])
    rhs = np.r_[(b * sw[:, :, 0]).reshape(-1), np.zeros(20)]
    coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return coef.reshape(2, 10).T


def _bandpass(ln, ppm=WORK_PPM):
    """對齊用的影像：0.05–0.25 mm 的帶通（去掉雜訊和光線，留下印刷的邊）。"""
    return cv2.GaussianBlur(ln, (0, 0), 0.05 * ppm) - cv2.GaussianBlur(ln, (0, 0), 0.25 * ppm)


def _patches(bp, ok=None):
    """目標影像（模型或參考圖）上可以用來比對的小塊：[(cx, cy, 範本, 2×2 方向權重)]。"""
    gx, gy = cv2.Sobel(bp, cv2.CV_32F, 1, 0), cv2.Sobel(bp, cv2.CV_32F, 0, 1)
    r = int(GRID_MM * WORK_PPM / 2)
    s = int(round(max(SEARCH_MM) * WORK_PPM))
    h, w = bp.shape
    out = []
    for cy in np.arange(r + s + 1, h - r - s - 1, GRID_MM * WORK_PPM / 2).astype(int):   # 半格重疊
        for cx in np.arange(r + s + 1, w - r - s - 1, GRID_MM * WORK_PPM / 2).astype(int):
            sl = (slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1))
            if ok is not None and not ok[sl].all():
                continue
            J = np.array([[np.sum(gx[sl] ** 2), np.sum(gx[sl] * gy[sl])], [np.sum(gx[sl] * gy[sl]), np.sum(gy[sl] ** 2)]])
            lam, vec = np.linalg.eigh(J)
            if lam[1] / gx[sl].size < 0.05:                   # 幾乎沒有紋路（單色邊框、平滑的漸層）
                continue
            wts = np.array([min(1.0, 4.0 * lam[0] / lam[1]), 1.0])
            out.append((cx, cy, bp[sl].copy(), (vec * np.sqrt(wts)) @ vec.T))
    return out


def _match(bp, patches, s):
    """每個小塊在 bp 裡的位移（px，次像素）和相關係數。s = 搜尋半徑 px。"""
    r = patches[0][2].shape[0] // 2
    d, q = np.zeros((len(patches), 2)), np.zeros(len(patches))
    for i, (cx, cy, tpl, _) in enumerate(patches):
        c = cv2.matchTemplate(bp[cy - r - s:cy + r + s + 1, cx - r - s:cx + r + s + 1], tpl, cv2.TM_CCOEFF_NORMED)
        j, k = np.unravel_index(int(np.argmax(c)), c.shape)
        if 0 < j < 2 * s and 0 < k < 2 * s:                    # 頂到搜尋範圍邊界的不可信
            ay = c[j - 1, k] - 2 * c[j, k] + c[j + 1, k]
            ax = c[j, k - 1] - 2 * c[j, k] + c[j, k + 1]
            dy = 0.5 * (c[j - 1, k] - c[j + 1, k]) / ay if ay < 0 else 0.0
            dx = 0.5 * (c[j, k - 1] - c[j, k + 1]) / ax if ax < 0 else 0.0
            d[i] = (k - s + np.clip(dx, -1, 1), j - s + np.clip(dy, -1, 1))
            q[i] = c[j, k]
    return d, q


def _grid_map(coef, ppm_out, ppm_in, size):
    """輸出影像每個像素（ppm_out，大小 size）在輸入影像（ppm_in）的取樣座標。多項式在 8 px 的粗格上算再內插。"""
    w, h = size
    xs, ys = np.meshgrid(np.arange(0, w + 8, 8.0), np.arange(0, h + 8, 8.0))
    q = (_poly(coef, xs / ppm_out, ys / ppm_out) * ppm_in).astype(np.float32)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32) / 8.0, np.arange(h, dtype=np.float32) / 8.0)
    big = cv2.remap(q, gx, gy, cv2.INTER_LINEAR)
    return big[..., 0].copy(), big[..., 1].copy()


def _warp(img, coef, ppm_out=WORK_PPM, ppm_in=WORK_PPM, size=None, inter=cv2.INTER_LINEAR, local=None):
    """把 img（ppm_in）搬到另一個座標系：輸出像素 p 取 img 在 coef(p) 的值。local = _local_field 的局部修正（img 的座標，mm）。"""
    mx, my = _grid_map(coef, ppm_out, ppm_in, size or _size(ppm_out))
    if local is not None:                                      # 目標上的 b 對到照片的 poly(b + δ(b))，反過來就是 t − δ(t)
        delta = cv2.remap(local, mx / ppm_in, my / ppm_in, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mx, my = mx - delta[..., 0] * ppm_in, my - delta[..., 1] * ppm_in
    return cv2.remap(img, mx, my, inter, borderMode=cv2.BORDER_REPLICATE)


def _sift(gray):
    kp, desc = cv2.SIFT_create(4000).detectAndCompute(gray, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), desc


def _coarse(gray, target):
    """粗對齊：SIFT 特徵 + RANSAC 仿射（目標 mm → 照片 mm 的多項式係數，只有一次項）。對不上回傳 (None, 內點數)。"""
    kp, desc = _sift(gray)
    if desc is None or len(kp) < MIN_INLIERS:
        return None, 0
    pairs = cv2.BFMatcher().knnMatch(target["desc"], desc, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < MIN_INLIERS:
        return None, len(good)
    src = target["kp"][[g.queryIdx for g in good]] / (WORK_PPM / 2)       # 目標 mm
    dst = kp[[g.trainIdx for g in good]] / (WORK_PPM / 2)                 # 照片 mm
    cv2.setRNGSeed(0)
    A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=0.3)
    n = 0 if inl is None else int(inl.sum())
    if A is None or n < MIN_INLIERS:
        return None, n
    use = inl.ravel() > 0
    return _fit_poly(src[use].astype(np.float64), dst[use].astype(np.float64), np.ones(n)), n


def _target(ln, half, ok=None):
    """把模型或參考圖準備成對齊的目標。ln = WORK_PPM 的亮度圖（或它的高通）；half = 一半解析度的灰階 uint8（找特徵點用）。"""
    kp, desc = _sift(half)
    bp = _bandpass(ln)
    return {"kp": kp, "desc": desc, "bp": bp, "patches": _patches(bp, ok)}


def _half(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return (cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)


def _align(img, target):
    """把轉正的照片（WORK_PPM，float RGB）的印刷對到目標。照片上下顛倒也對得上（SIFT 不怕旋轉）。

    回傳 None（對不上）或 {"to_photo": 目標 mm → 照片卡片座標 mm 的多項式, "to_target": 反方向,
    "residual_mm": 平滑位移場解釋不了的殘差中位數, "patches": 用了幾塊, "inliers": 粗對齊內點數, "ncc": 小塊相關係數中位數,
    "turned": 照片是不是上下顛倒, "shift_mm": 印刷相對卡片外緣的平移（目標座標 − 卡片座標，在卡片中心量）}。
    """
    coef, inliers = _coarse(_half(img), target)
    P = target["patches"]
    if coef is None or len(P) < MIN_PATCHES:
        return None
    bp = _bandpass(_ln(img))
    b = np.array([[p[0], p[1]] for p in P], np.float64) / WORK_PPM
    M = np.stack([p[3] for p in P])
    for s_mm in SEARCH_MM:
        d, q = _match(_warp(bp, coef), P, int(round(s_mm * WORK_PPM)))
        use = q > MIN_NCC
        if use.sum() < MIN_PATCHES:
            return None
        a = _poly(coef, b[:, 0] + d[:, 0] / WORK_PPM, b[:, 1] + d[:, 1] / WORK_PPM)
        wt = np.where(use, q - MIN_NCC, 0.0)
        for _ in range(4):                                     # 穩健擬合：離群的小塊權重降低
            new = _fit_poly(b[use], a[use], wt[use], M[use])
            res = np.linalg.norm(np.einsum("nij,nj->ni", M[use], _poly(new, b[use, 0], b[use, 1]) - a[use]), axis=1)
            scale = max(0.01, 1.4826 * float(np.median(res)))
            wt[use] = (q[use] - MIN_NCC) / (1.0 + (res / (2.0 * scale)) ** 2)
        coef = new
    residual = float(np.median(res))                           # 平滑的位移場解釋不了的部分（mm）
    if residual > MAX_RESIDUAL_MM:
        return None
    to_target = _fit_poly(a[use], b[use], wt[use], M[use])
    d, q = _match(_warp(bp, coef), P, int(round(SEARCH_MM[-1] * WORK_PPM)))
    local = _local_field(b, d / WORK_PPM, np.where(q > MIN_NCC, q - MIN_NCC, 0.0))
    centre = _poly(to_target, CARD_W_MM / 2, CARD_H_MM / 2)
    turned = bool(coef[1, 0] < 0)                              # x 的一次項是負的 = 轉了 180 度
    shift = centre - [CARD_W_MM / 2, CARD_H_MM / 2]
    return {"to_photo": coef, "to_target": to_target, "local": local, "residual_mm": residual, "patches": int(use.sum()),
            "inliers": inliers, "ncc": float(np.median(q[use])), "turned": turned,
            "shift_mm": [float(shift[0]), float(shift[1])]}


LOCAL_MM = 3.0        # 局部修正的平滑範圍（高斯 σ）：官方圖和實體印刷的排版在不同區塊會差到 0.1 mm（實測），三次多項式跟不上
LOCAL_MAX_MM = 0.3    # 單一小塊的修正量最多 0.3 mm（更大的是比對錯誤）


def _local_field(b, d, w):
    """多項式對完以後，每個小塊還差的位移 d（mm，目標座標 b）→ 每 1 mm 一格的平滑位移場（高 89 × 寬 64 × 2）。"""
    acc = np.zeros((int(CARD_H_MM) + 1, int(CARD_W_MM) + 1, 3), np.float32)
    d = np.clip(d, -LOCAL_MAX_MM, LOCAL_MAX_MM)
    for (x, y), (dx, dy), wt in zip(b, d, w):
        acc[int(round(y)), int(round(x))] += (wt * dx, wt * dy, wt)
    acc = cv2.GaussianBlur(acc, (0, 0), LOCAL_MM)
    return acc[..., :2] / np.maximum(acc[..., 2:], 1e-3) * (acc[..., 2:] > 1e-3)


def _resample(rgb, loc, to_photo, local=None):
    """從原始照片直接取樣到目標座標（WORK_PPM），只取樣一次：目標 mm（+ 局部修正）→ 照片卡片 mm（多項式）→ 原圖 px（Hinv）。
    照片解析度比較高時用整數倍取樣再做區塊平均（和 card.rectify 一樣），避免鋸齒。"""
    k = max(1, int(loc["px_per_mm"] / WORK_PPM))
    w, h = _size()
    xs, ys = np.meshgrid(np.arange(0, w * k + 8, 8.0), np.arange(0, h * k + 8, 8.0))
    xm, ym = (xs - (k - 1) / 2) / (k * WORK_PPM), (ys - (k - 1) / 2) / (k * WORK_PPM)
    if local is not None:
        delta = cv2.remap(local, xm.astype(np.float32), ym.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        xm, ym = xm + delta[..., 0], ym + delta[..., 1]
    mm = _poly(to_photo, xm, ym)
    q = np.stack(card.to_image(loc["Hinv"], mm[..., 0], mm[..., 1]), -1).astype(np.float32)
    gx, gy = np.meshgrid(np.arange(w * k, dtype=np.float32) / 8.0, np.arange(h * k, dtype=np.float32) / 8.0)
    big = cv2.remap(q, gx, gy, cv2.INTER_LINEAR)
    img = cv2.remap(rgb, big[..., 0], big[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if k > 1:
        img = img.reshape(h, k, w, k, 3).mean((1, 3))
    return img.astype(np.float32)


# ---------------------------------------------------------------- 背面模型

MAX_SAMPLES = 20      # 最多留 20 張樣本（每張約 4.6 MB）；超過就丟最舊的
LAB_PPM = 4.0         # 顏色用 4 px/mm 存（反光、大片變色是大尺度的東西）
SPREAD_FLOOR = {"hp": 0.5, "r": 0.3, "ro": 0.3}  # 離散程度的下限：樣本少時量到的離散常常是 0，不能當真
_Q = {"hp": 2.0, "r": 8.0}                        # 存成 int8 的倍率：hp ±63（一階 0.5）、r ±16（一階 0.125；超過的地方本來就是強印刷）

_model_cache = {}


def _upright_by_ball(img):
    """沒有模型、或對不上模型的英文背面：精靈球紅色的那一半在上面 1（正的）、在下面 -1（顛倒）、兩邊都不紅或都紅 0（看不出來，不猜）。
    紅 = Lab 的 a* 大於 10（和 _ball_red 同一個 10）。實測英文卡背紅的那一半最低 11.9（c886 背面）。"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
    p = img.shape[1] / CARD_W_MM
    box = lambda y0, y1: np.median(lab[int(y0 * p):int(y1 * p), int(27 * p):int(40 * p), 1])
    return int(box(31, 36) > 10) - int(box(52, 57) > 10)      # a*：紅色高，白色接近 0


def _sample(img):
    """對齊好的影像（模型座標，WORK_PPM）→ 一張樣本要存的東西。"""
    m = _maps(img)
    q = lambda a, k: np.clip(np.round(a * k), -127, 127).astype(np.int8)
    f = LAB_PPM / WORK_PPM
    return {"hp": q(m["hp"], _Q["hp"]), "r": q(m["r"], _Q["r"]), "ro": m["ro"].astype(np.float16),
            "lab": cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2Lab), None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float16),
            "gray": _half(img)}


ROUGH_EXCESS = 1.0    # 粗糙度比「這個位置正常的樣子」高 1（= 粗 2 倍）以上：反光顆粒、閃膜或磨損，這一塊不能當成正常的印刷


def _rough_zone(excess):
    """粗糙度超出太多的小塊 → 布林遮罩（每 0.5 mm 一格）。去掉孤立的單格，再往外擴一格。"""
    k = np.ones((3, 3), np.uint8)
    return cv2.dilate(cv2.morphologyEx((excess > ROUGH_EXCESS).astype(np.uint8), cv2.MORPH_OPEN, k), k) > 0


def _valid(ro):
    """每張樣本哪些地方可以用（N × 粗格）。同一個位置取所有樣本裡最平滑的當基準，比它粗 2 倍以上的樣本在這裡是反光或磨損，不進模型。"""
    ro = ro.astype(np.float32)
    return np.stack([~_rough_zone(x - ro.min(0)) for x in ro])


def _colour_fit(lab, ref, ok=None):
    """把 lab 的曝光和白平衡對到 ref：最小平方的 3×4 仿射（Lab → Lab）。回傳對好的 lab。"""
    ok = np.ones(lab.shape[:2], bool) if ok is None else ok
    A = np.c_[lab[ok].astype(np.float64), np.ones(int(ok.sum()))]
    coef = np.linalg.lstsq(A, ref[ok].astype(np.float64), rcond=None)[0]
    with np.errstate(all="ignore"):                            # macOS 的 BLAS 在 matmul 會丟假的浮點警告
        return (np.c_[lab.reshape(-1, 3).astype(np.float64), np.ones(lab.shape[0] * lab.shape[1])] @ coef).reshape(lab.shape).astype(np.float32)


def _group_stat(stack, groups, valid, scale=1.0):
    """同一張卡的樣本先平均成一張（同一張卡拍幾次都只算一票），再跨卡取中位數和離散程度；valid = False 的地方不算。
    離散程度：5 張卡以上用 1.4826 × MAD；不到 5 張用（最大 − 最小）÷ 2（MAD 在樣本很少時常常是 0）。"""
    per = []
    for c in sorted(set(groups)):
        idx = [i for i, g in enumerate(groups) if g == c]
        w = np.stack([valid[i] for i in idx]).astype(np.float32)
        x = np.stack([stack[i].astype(np.float32) for i in idx]) / scale
        if x.ndim == 4:
            w = w[..., None]
        n = w.sum(0)
        per.append(np.where(n > 0, (x * w).sum(0) / np.maximum(n, 1), np.nan))
    per = np.stack(per)
    none = np.isnan(per).all(0)                                # 每張都不能用的地方：全部一起用（總比沒有好）
    if none.any():
        per[:, none] = np.stack([stack[i].astype(np.float32) / scale for i in range(len(groups))]).mean(0)[none]
    with np.errstate(all="ignore"):
        med = np.nanmedian(per, 0)
        if len(per) >= 5:
            spr = 1.4826 * np.nanmedian(np.abs(per - med), 0)
        else:
            spr = (np.nanmax(per, 0) - np.nanmin(per, 0)) / 2.0
    return med.astype(np.float32), spr.astype(np.float32)


def _build_stats(samples, meta):
    groups = [m["card"] for m in meta]
    vb = _valid(samples["ro"])                                 # N × 粗格
    full = lambda v, size: np.stack([cv2.resize(x.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for x in v])
    b = int(round(BLOCK_MM * WORK_PPM))
    vf = np.ones(samples["hp"].shape, bool)
    vf[:, :vb.shape[1] * b, :vb.shape[2] * b] = full(vb, (vb.shape[2] * b, vb.shape[1] * b))
    vl = full(vb, samples["lab"].shape[2:0:-1])
    lab = np.stack([samples["lab"][0].astype(np.float32)] + [_colour_fit(x.astype(np.float32), samples["lab"][0].astype(np.float32), vl[i + 1] & vl[0])
                                                             for i, x in enumerate(samples["lab"][1:])])
    out = {}
    for key, stack, valid in (("hp", samples["hp"], vf), ("r", samples["r"], vf), ("ro", samples["ro"], vb), ("lab", lab, np.ones_like(vl))):
        med, spr = _group_stat(stack, groups, valid, _Q.get(key, 1.0))
        out[key + "_med"], out[key + "_spr"] = med.astype(np.float16), spr.astype(np.float16)
    out["gray"] = np.median(samples["gray"], 0).astype(np.uint8)
    out["used"] = np.array([float(v.mean()) for v in vb], np.float32)      # 每張樣本有多少面積進了模型
    return out


def _save_model(samples, meta):
    DATA.mkdir(exist_ok=True)
    info = json.dumps({"samples": meta, "cards": len({m["card"] for m in meta}), "work_ppm": WORK_PPM}, ensure_ascii=False)
    np.savez_compressed(BACK_SAMPLES, meta=info, **samples)
    np.savez_compressed(BACK_MODEL, meta=info, **_build_stats(samples, meta))
    _model_cache.clear()


def _load_samples():
    if not BACK_SAMPLES.exists():
        return {}, []
    z = np.load(BACK_SAMPLES)
    return {k: z[k] for k in z.files if k != "meta"}, json.loads(str(z["meta"]))["samples"]


PE_TOL_MM = 0.15      # 「這裡有印刷」往外擴 0.15 mm：對齊誤差（< 0.05 mm）+ 參考圖和照片的解析度差
PE_LO, PE_HI = 2.0, 4.0  # 模型／參考圖在這裡「和周圍差」2 個 L* 開始算有印刷，4 個以上 = 1。damage.py 的候選至少要差 6 個 L*，
                         # 參考圖裡不到 2 的細節到不了那個門檻；只有 2 張卡的模型在平的地方還有 0.9–1.5 的雜訊（實測），所以不能再低


EDGE_LO, EDGE_HI = 40.0, 80.0   # 官方圖的顏色交界：每 mm 變化 40 ΔE 開始算印刷、80 以上 = 1。實測 Sylveon 耳朵的輪廓是 60–200，
                                # 平坦的地方中位數 30 以下；輪廓在官方圖是乾淨的階梯（和周圍的中位數沒有差），照片上卻有一圈亮邊


def _expected_from(r, img=None, ppm=WORK_PPM):
    """參考的殘差圖（正常印刷在這裡本來就和周圍差多少）→ print_expected 0–1。img = 官方圖（有的話再加上顏色交界）。"""
    k = 2 * int(round(PE_TOL_MM * ppm)) + 1
    r = cv2.GaussianBlur(r, (0, 0), 0.05 * ppm)                # 印刷是連續的，雜訊不是：先抹掉單一像素的雜訊
    e = np.clip((np.abs(r) - PE_LO) / (PE_HI - PE_LO), 0, 1)
    if img is not None:
        lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2Lab), (0, 0), 0.05 * ppm)
        g = np.sqrt(sum(cv2.Sobel(lab[..., c], cv2.CV_32F, dx, 1 - dx) ** 2 for c in range(3) for dx in (0, 1))) / 8 * ppm
        e = np.maximum(e, np.clip((g - EDGE_LO) / (EDGE_HI - EDGE_LO), 0, 1))
    return cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)


def _prepare(stats, meta):
    """統計量 → 可以直接用的模型（加上對齊目標和 print_expected）。"""
    m = {k: np.asarray(v, np.float32) for k, v in stats.items() if k != "gray"}
    m["gray"], m["meta"] = np.asarray(stats["gray"]), meta
    m["target"] = _target(m["hp_med"], m["gray"])
    m["print_expected"] = _expected_from(m["r_med"])
    m["frame_mm"] = _back_frame(m["hp_med"])
    return m


def _back_frame(hp):
    """背面印刷框（藍色邊框和圖案的交界）在模型座標的位置 mm：(左, 上, 右, 下)。
    交界是一條又長又直的邊，沿著邊把亮度變化加起來，離模型邊緣 1.5–6 mm 之間最強的那一條就是。"""
    a, b = int(1.5 * WORK_PPM), int(6 * WORK_PPM)
    h, w = hp.shape
    gx = np.abs(np.diff(hp[int(0.2 * h):int(0.8 * h)], axis=1)).mean(0)
    gy = np.abs(np.diff(hp[:, int(0.2 * w):int(0.8 * w)], axis=0)).mean(1)
    return ((a + int(np.argmax(gx[a:b])) + 0.5) / WORK_PPM, (a + int(np.argmax(gy[a:b])) + 0.5) / WORK_PPM,
            (w - b + int(np.argmax(gx[w - b:w - a])) + 0.5) / WORK_PPM, (h - b + int(np.argmax(gy[h - b:h - a])) + 0.5) / WORK_PPM)


def back_model():
    """載入背面模型（沒有就回傳 None）。回傳 dict：hp_med/hp_spr/r_med/r_spr（WORK_PPM）、ro_med/ro_spr（每 0.5 mm 一格）、
    lab_med/lab_spr（LAB_PPM）、gray（一半解析度）、print_expected、target（對齊用）、meta。"""
    if not BACK_MODEL.exists():
        return None
    key = BACK_MODEL.stat().st_mtime_ns
    if _model_cache.get("key") != key:
        z = np.load(BACK_MODEL)
        _model_cache.update(key=key, model=_prepare({k: z[k] for k in z.files if k != "meta"}, json.loads(str(z["meta"]))))
    return _model_cache["model"]


def _work(rgb, loc):
    """照片轉正成 WORK_PPM（照片不到 20 px/mm 時才會放大，那種照片 quality 本來就不讓量）。"""
    img = card.rectify(rgb, loc, WORK_PPM)[0]
    return img if img.shape[1::-1] == _size() else cv2.resize(img, _size(), interpolation=cv2.INTER_LINEAR)


def update_back_model(rgb, loc, card_id=None):
    """把一張背面照片加進背面模型（模型會越掃越準）。

    card_id：同一張實體卡拍了好幾張時給同一個名字，這些照片合起來只算一票，這張卡自己的傷才不會變成「正常」；
    不給就當成一張新的卡。回傳 {"added", "why", "samples", "cards", "residual_mm"}。
    第 13 輪 R13-5：只收和模型對得上的（英文寶可夢卡背）。模型檔案不見了就沒有東西可以認這是哪一種卡背：不收，不拿它當第一張
    （以前看到藍色邊框就收，海賊王的卡背也是藍的）。
    """
    img = _work(rgb, loc)
    digest = hashlib.sha1(np.ascontiguousarray((img[::8, ::8] * 255).astype(np.uint8))).hexdigest()[:16]
    samples, meta = _load_samples()
    out = {"added": False, "samples": len(meta), "cards": len({m["card"] for m in meta}), "residual_mm": None}
    if loc["px_per_mm"] < WORK_PPM:
        return dict(out, why="照片解析度不到 %.0f px/mm，不加進模型" % WORK_PPM)
    if any(m["hash"] == digest for m in meta):
        return dict(out, why="這張照片已經在模型裡")
    model = back_model()
    if model is None or not meta:
        return dict(out, why="背面模型的檔案不見了：認不出這是不是英文寶可夢卡背，不拿它重新開始")
    al = _align(img, model["target"])
    if al is None:
        return dict(out, why="和背面模型對不上（不是背面，或被反光、陰影蓋掉太多）")
    residual = al["residual_mm"]
    new = _sample(_resample(rgb, loc, al["to_photo"], al["local"]))
    keep = slice(max(0, len(meta) + 1 - MAX_SAMPLES), None)
    samples = {k: np.concatenate([samples[k], new[k][None]])[keep] for k in new}
    meta = (meta + [{"hash": digest, "card": card_id or digest, "date": time.strftime("%Y-%m-%d"),
                     "residual_mm": round(residual, 4), "px_per_mm": round(float(loc["px_per_mm"]), 2)}])[keep]
    _save_model(samples, meta)
    return {"added": True, "why": "", "samples": len(meta), "cards": len({m["card"] for m in meta}), "residual_mm": residual}


# ---------------------------------------------------------------- 背面：照片和模型比

TOL_MM = 0.1          # 對齊容忍：模型在 ±0.1 mm 內出現過的值都算正常（對齊殘差實測 0.02–0.04 mm，留 2 倍以上）
K_SPREAD = 2.0        # 再加上 2 倍的離散程度
Z_LO, Z_HI = 4.0, 6.0  # 和 damage.py 一樣：超過 4 個雜訊標準差的像素連成一塊，最強的至少 6 個


def _to_photo_frame(a, al, inter=cv2.INTER_LINEAR):
    """模型座標的圖（任何解析度）→ 照片的卡片座標（WORK_PPM）。"""
    if a.shape[1::-1] != _size():
        a = cv2.resize(a, _size(), interpolation=cv2.INTER_LINEAR)
    return _warp(a, al["to_target"], inter=inter, local=al["local"])


ENV_GAIN = 1.5        # 照片比模型清楚時，同一條細線的對比會比較強：模型的值放大 1.5 倍以內都算正常
ENV_OPEN = 12.0       # 模型在這裡的殘差到 12 個 L*（存檔上限 15.9 的 3/4）= 很強的印刷邊，那個方向不設上限


def _envelope(x, med, spr, floor):
    """x 超出「模型在附近出現過的範圍」多少（在範圍內 = 0）。"""
    k = 2 * int(round(TOL_MM * WORK_PPM)) + 1
    kern = np.ones((k, k), np.uint8)
    slack = K_SPREAD * np.maximum(cv2.blur(spr, (k, k)), floor)   # 離散程度取附近的平均（只有幾張卡時單一像素的離散是雜訊，取最大值會放太寬）
    top, bot = cv2.dilate(med, kern), cv2.erode(med, kern)
    hi = np.where(top >= ENV_OPEN, np.inf, np.maximum(top, 0) * ENV_GAIN + np.minimum(top, 0) + slack)
    lo = np.where(bot <= -ENV_OPEN, -np.inf, np.minimum(bot, 0) * ENV_GAIN + np.maximum(bot, 0) - slack)
    return np.where(x > hi, x - hi, np.where(x < lo, x - lo, 0.0)).astype(np.float32)


def _blocks(a, b):
    """全解析度 → 每 b×b 一格的平均。"""
    hb, wb = a.shape[0] // b, a.shape[1] // b
    return cv2.resize(a[:hb * b, :wb * b], (wb, hb), interpolation=cv2.INTER_AREA)


def _back_maps(img, model, al):
    """照片（轉正，WORK_PPM）和背面模型比。回傳照片座標的圖：
    d（殘差超出模型範圍多少，L*）、z（d ÷ 當地雜訊）、rough（粗糙度比模型高多少，log2，每 0.5 mm 一格）、
    dlab（顏色 − 模型顏色，曝光和白平衡先對齊，LAB_PPM）、print_expected、sigma。"""
    m = _maps(img)
    b = m["block"]
    r_med = _to_photo_frame(model["r_med"], al)
    d = _envelope(m["r"], r_med, _to_photo_frame(model["r_spr"], al), SPREAD_FLOOR["r"])
    # 雜訊：扣掉模型的印刷以後，每一塊剩下的離散程度（這樣印刷多的地方不會被高估）
    sig = _block(np.abs(m["r"] - r_med), b, 0.5) * 1.4826
    sig = cv2.resize(np.maximum(cv2.GaussianBlur(sig, (0, 0), 1.5), 0.3), (sig.shape[1] * b, sig.shape[0] * b), interpolation=cv2.INTER_LINEAR)
    sigma = np.full(d.shape, 0.3, np.float32)
    sigma[:sig.shape[0], :sig.shape[1]] = sig
    ro_med = _blocks(_to_photo_frame(model["ro_med"], al), b)
    ro_spr = _blocks(_to_photo_frame(model["ro_spr"], al), b)
    rough = m["ro"] - ro_med
    rough = rough - np.median(rough) - K_SPREAD * np.maximum(ro_spr - SPREAD_FLOOR["ro"], 0)   # 整張照片比較吵或比較糊：先扣掉整體的差
    f = int(round(WORK_PPM / LAB_PPM))
    lab = _blocks(cv2.cvtColor(img, cv2.COLOR_RGB2Lab), f)
    ref = _blocks(_to_photo_frame(model["lab_med"], al), f)
    inner = np.zeros(lab.shape[:2], bool)
    e = int(4 * LAB_PPM)
    inner[e:-e, e:-e] = True                                   # 外面 4 mm（邊框、背景）不拿來對顏色
    dlab = lab - _colour_fit(ref, lab, inner)
    return {"d": d, "z": d / sigma, "rough": rough, "dlab": dlab, "sigma": sigma, "diff": m["r"] - r_med, "block": b,
            "print_expected": _to_photo_frame(model["print_expected"], al)}


# ---------------------------------------------------------------- 候選

MIN_BLOB_MM2 = 0.01   # 一塊至少 0.01 mm²（WORK_PPM 下 4 個像素；更小的在 20 px/mm 分不出是雜訊還是東西）
MIN_CONTRAST = 4.0    # 和模型平均至少差 4 個 L*（damage.py 在 40 px/mm 用 6；這裡解析度減半，小點的對比被平均掉約三分之一）
SCORE_MIN = 2.0       # 和 damage.SCORE_MIN 一樣：分數低於 2.0 不列
MAX_CANDIDATES = 30
EDGE_SKIP_MM = 0.5    # 離卡片外緣 0.5 mm 以內不判：每張卡裁切位置不同，模型在這裡不準；外緣歸 damage.py 管
ZONE_MIN_MM2 = 4.0    # 反光區／粗糙區至少 4 mm²（和 damage.GLARE_MIN_MM2 一樣）
ROUGH_CANDIDATE = 3.0  # 粗糙區要比模型粗 3 倍以上才列成候選：只有 2 張卡的模型，三張背面上 2.1–2.5 倍的小區塊有 11 個、放大看都不是東西；
                      # 確定是反光的兩區是 3.6 和 3.9 倍
GLARE_DL = 3.0        # 粗糙的區域同時比模型的顏色亮 3 個 L* 以上 = 反光（實測 sylveon_back 右側反光區亮 8–15）
CLASS_TEXT = {"damage": "傷痕", "stain": "疑似污漬／髒汙（可能擦得掉）：清潔後重拍再判",
              "unsure": "污漬或小凹點，分不出來：清潔後重拍，還在就當成傷"}   # 和 damage.CLASS_TEXT 一樣的字
_CLASS = {"whitening": "damage", "scratch-like line": "damage", "white speck": "unsure", "dark speck": "unsure",
          "dark mark": "stain", "discoloured area": "stain", "rough patch": "unsure"}


def _shape(xs, ys):
    """一塊像素的 (長, 寬) mm：主軸方向的 4 倍標準差。"""
    if len(xs) < 3:
        return 0.05, 0.05
    lam = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(np.stack([xs, ys])) + 1e-8 * np.eye(2)), 1e-8))
    return float(4 * lam[1]), float(4 * lam[0])


def _depth(loc, x, y):
    """卡片座標的點離真正外緣多深（mm）和最近的是哪一邊。"""
    d = {"left": x + float(card.edge_offset(loc, "left", y)), "right": CARD_W_MM + float(card.edge_offset(loc, "right", y)) - x,
         "top": y + float(card.edge_offset(loc, "top", x)), "bottom": CARD_H_MM + float(card.edge_offset(loc, "bottom", x)) - y}
    side = min(d, key=d.get)
    return d[side], side


def _cand(kind, x0, x1, y0, y1, area, strength, pe, contrast, size, width, why, source, where, zone, glare=False):
    """和 damage.detect 同一種候選格式，多一個 why（為什麼列出來）。"""
    score = strength * (1 - pe) ** 2                           # 和 damage.PRINT_POWER = 2 一樣
    c = {"x_mm": (x0 + x1) / 2, "y_mm": (y0 + y1) / 2, "w_mm": max(x1 - x0, 0.05), "h_mm": max(y1 - y0, 0.05),
         "zone": zone, "where": where, "kind": kind, "class": _CLASS[kind], "class_text": CLASS_TEXT[_CLASS[kind]],
         "area_mm2": float(area), "size_mm": float(size), "width_mm": float(width), "contrast": float(contrast),
         "anomaly_strength": float(strength), "print_expected": float(pe), "score": float(score), "strength": float(score),
         "glare": bool(glare), "confidence": "低", "source": source, "why": why}
    c["id"] = "%s-%s-x%03d-y%03d" % (zone, where, round(c["x_mm"] * 10), round(c["y_mm"] * 10))
    return c


def _blob_candidates(z, diff, pe, loc, zone_of, source, what):
    """z 圖上連成一塊的異常 → 候選。diff = 和參考差多少（L*）；pe = print_expected 圖；zone_of(x, y, 深度) → 區域名。"""
    hot = np.abs(z) > Z_LO
    n, lb, st, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
    out = []
    for i in np.argsort(-st[1:, cv2.CC_STAT_AREA])[:2000] + 1:
        x0, y0, w, h, area_px = st[i]
        m = lb[y0:y0 + h, x0:x0 + w] == i
        zz, dd = z[y0:y0 + h, x0:x0 + w][m], diff[y0:y0 + h, x0:x0 + w][m]
        area = area_px / WORK_PPM ** 2
        if np.abs(zz).max() < Z_HI or area < MIN_BLOB_MM2 or abs(dd.mean()) < MIN_CONTRAST:
            continue
        yy, xx = np.nonzero(m)
        xs, ys = (x0 + xx) / WORK_PPM, (y0 + yy) / WORK_PPM
        depth, side = _depth(loc, float(xs.mean()), float(ys.mean()))
        if depth < EDGE_SKIP_MM:
            continue
        length, width = _shape(xs, ys)
        light = dd.mean() > 0
        if length >= 1.0 and length >= 3.0 * width:
            kind = "scratch-like line"
        elif max(length, width) < 1.2:
            kind = "white speck" if light else "dark speck"
        else:
            kind = "whitening" if light else "dark mark"
        why = "%s這裡比該有的樣子%s %.0f 個 L*（超出正常範圍 %.1f 個雜訊標準差）" % (
            what, "亮" if light else "暗", abs(dd.mean()), float(np.abs(zz).mean()))
        out.append(_cand(kind, xs.min(), xs.max(), ys.min(), ys.max(), area, float(np.abs(zz).mean()) * np.sqrt(area),
                         float(pe[y0:y0 + h, x0:x0 + w][m].mean()), dd.mean(), length, width, why, source, side,
                         zone_of(float(xs.mean()), float(ys.mean()), depth)))
    return out


def _inside_blocks(loc, b, shape):
    """每 0.5 mm 一格：整格都在卡片裡、而且離外緣 0.5 mm 以上（卡片彎曲時轉正影像的邊上會露出背景，那不是卡面）。"""
    m = cv2.erode(card.card_mask(loc, WORK_PPM).astype(np.uint8), np.ones((2 * int(EDGE_SKIP_MM * WORK_PPM) + 1,) * 2, np.uint8))
    return cv2.resize(m[:shape[0] * b, :shape[1] * b].astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA) > 0.99


def _zones(rough, dL, b, loc):
    """比模型粗糙的區域 → [{"kind": "glare" | "rough", ...}] 和反光遮罩（每 0.5 mm 一格）。
    粗糙而且比模型亮 = 反光（判不了）；粗糙但沒有變亮 = 可能是磨損，列成可信度低的候選。"""
    rough = np.where(_inside_blocks(loc, b, rough.shape), rough, 0.0)
    lb_n, lb = cv2.connectedComponents(_rough_zone(rough).astype(np.uint8), connectivity=8)
    dLb = cv2.resize(dL, rough.shape[::-1], interpolation=cv2.INTER_LINEAR)
    zones, glare = [], np.zeros(rough.shape, bool)
    for i in range(1, lb_n):
        m = lb == i
        area = float(m.sum()) * (b / WORK_PPM) ** 2
        if area < ZONE_MIN_MM2:
            continue
        yy, xx = np.nonzero(m)
        x0, x1, y0, y1 = [v * b / WORK_PPM for v in (xx.min(), xx.max() + 1, yy.min(), yy.max() + 1)]
        bright = float(np.median(dLb[m]))
        kind = "glare" if bright > GLARE_DL else "rough"
        glare |= m & (kind == "glare")
        zones.append({"kind": kind, "text": "反光區，這裡判不了" if kind == "glare" else "表面比正常的背面粗糙（可能是磨損，也可能是反光）",
                      "x_mm": (x0 + x1) / 2, "y_mm": (y0 + y1) / 2, "w_mm": x1 - x0, "h_mm": y1 - y0, "area_mm2": area,
                      "roughness": float(2 ** np.median(rough[m])), "brighter_L": bright})
    zones.sort(key=lambda q: -q["area_mm2"])
    return zones, glare


# ---------------------------------------------------------------- 認卡：背面還是正面、卡名、編號

_photo_cache = {}     # 最近 4 張照片算過的東西（轉正影像、對齊、認卡結果），同一張照片不用重算
_PROMO = ("SWSH", "HGSS", "SVP", "MEP", "XY", "BW", "SM", "DP")   # 特典卡編號的英文字頭
_DIGIT = str.maketrans("OQDAISBZLG", "0004158216")               # 斜體數字常被讀成的字母（實測 XY04 → XYOA）
_NOT_NAME = re.compile(r"^(BASI|STAGE|HP|EVOLVES|TERA|VMAX|VSTAR|TRAINER|ITEM|SUPPORTER|ENERGY|\d)", re.I)


def _memo(rgb, loc):
    key = (rgb.shape, float(rgb.sum(dtype=np.float64)), float(rgb[::3].sum(dtype=np.float64)), loc["corners"].tobytes())
    if key not in _photo_cache:
        if len(_photo_cache) >= 4:
            _photo_cache.pop(next(iter(_photo_cache)))
        _photo_cache[key] = {"img": _work(rgb, loc)}
    return _photo_cache[key]


def _ocr(img, languages=None):
    """Apple Vision 文字辨識（精確模式，不做拼字修正：卡名和編號不是字典裡的字）。img = 轉正的 float RGB。
    languages：辨識的語言（沒給是 Vision 的預設，只有英文）。
    回傳 [{"text", "box_mm": [x, y, 寬, 高], "confidence", "reads"}]；沒有 Vision 時回傳 []。
    reads = 這一行自己往哪邊讀（Vision 的左上、右上兩個角跟著字轉）：1 正的、-1 上下顛倒、0 直排。"""
    try:
        import objc
        import Vision
        from .vision import _cgimage
    except ImportError:
        return []
    u8 = np.ascontiguousarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    out = []
    with objc.autorelease_pool():
        cg, data = _cgimage(u8)
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(False)
        if languages:
            req.setRecognitionLanguages_(languages)
        ok, _ = handler.performRequests_error_([req], None)
        for o in (req.results() or []) if ok else []:
            c = o.topCandidates_(1)
            if not c:
                continue
            bb = o.boundingBox()                               # 0–1，原點在左下
            a, b = o.topLeft(), o.topRight()
            dx, dy = (b.x - a.x) * CARD_W_MM, (b.y - a.y) * CARD_H_MM
            out.append({"text": str(c[0].string()),
                        "box_mm": [round(bb.origin.x * CARD_W_MM, 2), round((1 - bb.origin.y - bb.size.height) * CARD_H_MM, 2),
                                   round(bb.size.width * CARD_W_MM, 2), round(bb.size.height * CARD_H_MM, 2)],
                        "confidence": float(c[0].confidence()),
                        "reads": 0 if abs(dy) >= abs(dx) else 1 if dx > 0 else -1})
        del data
    return out


def _number(text):
    """從一行字裡讀編號。回傳 (編號, 系列提示) 或 None。「150/128」→ ("150/128", "/128")；特典卡「XY04」→ ("XY04", "XY promo")。"""
    m = re.search(r"(\d{1,3})\s*/\s*(\d{1,3})", text)
    if m:
        return "%s/%s" % m.groups(), "/" + m.group(2)
    for tok in re.findall(r"[A-Za-z0-9]{3,8}", text):
        tok = tok.upper()
        for pre in _PROMO:
            tail = tok[len(pre):].translate(_DIGIT)
            if tok.startswith(pre) and 1 <= len(tail) <= 3 and tail.isdigit():
                return pre + tail, pre + " promo"
    return None


# 卡名後面的規則標記（ex／EX／GX／V／VMAX／VSTAR）：OCR 常把它黏在卡名後面（「Umbreonex」），或把新卡的 ex 圖形讀成 CX、eX
# （實測 Umbreon ex 兩次拍攝：「Umbreonex」「UmbreonCX」）。只拆開、改寫成標準寫法，不會補出沒讀到的字，也不改卡名本身。
# 黏在一起的只認「小寫字母後面接標記」：寶可夢的英文名都是首字大寫、其餘小寫，沒有以 ex、cx 結尾的名字（訓練家卡「Pokédex」以 dex 結尾，不拆）。
_SUFFIX = re.compile(r"^(?P<base>.*?[A-Za-z'’.])(?:\s+|-|(?<=[a-z]))(?P<tag>VMAX|VSTAR|GX|EX|V|ex|[cCeE][xX])(?![A-Za-z0-9])\W*$")
_REG_MARK = "ABCDEFGHIJ"                                         # 底線最左邊的規則標記（一個字母），OCR 會黏到系列代號前面（「JMEPEN」）
_SET_EN = re.compile(r"\b([A-Z0-9]{2,5})\s*EN\b")               # 系列代號印在語言標記前面：「SV EN」「MEP EN」「30C EN」（2 個字的也要：第 6b 輪）


def _clean_name(raw):
    """OCR 讀到的卡名 → 標準寫法：「Umbreonex」「UmbreonCX」「Umbreon eX/」「Umbreon ex」→「Umbreon ex」，
    「Mewtwo-EX」→「Mewtwo EX」，「PikachuVMAX」→「Pikachu VMAX」。ex 圖形的誤讀（cx、CX、eX、Ex）一律寫成 ex；
    大寫的 EX、GX、V、VMAX、VSTAR 照原樣（那是不同年代的卡，不互相改）。標記後面多讀到的符號、字（「eX/」）丟掉。"""
    name = re.sub(r"\s+", " ", re.sub(r"[^\w'’.\- ]", " ", raw)).strip()
    name = re.sub(r"\s*eX\b.*$", " eX", name)                   # 舊規則：「eX」後面多讀到的字丟掉（「Pikachu eX Zip」）
    m = _SUFFIX.match(name)
    if not m or len(re.sub(r"[^A-Za-z]", "", m.group("base"))) < 3 or re.search(r"[dD]ex$", name):   # 「Pokédex」這種字本來就以 dex 結尾
        return name
    tag = m.group("tag")
    tag = "ex" if re.fullmatch(r"[cCeE][xX]", tag) and tag != "EX" else tag
    return "%s %s" % (m.group("base").rstrip(" -"), tag)


def _bottom_set(low):
    """底線（y > 78 mm 的字，同一行接起來）裡的「系列代號 EN 編號」：「J MEP EN 110」→ ("MEP", "110", None)，
    「D ASC EN 238/217」→ ("ASC", "238", "217")。讀不到回傳 None。規則標記黏在代號前面（4 個字、第一個是 A–J）時拿掉。"""
    rows = []
    for t in sorted(low, key=lambda t: t["box_mm"][0]):
        yc = t["box_mm"][1] + t["box_mm"][3] / 2
        row = next((r for r in rows if abs(r["y"] - yc) < 1.2), None)    # 同一行 = 垂直中心差 1.2 mm 以內
        if row is None:
            rows.append({"y": yc, "items": [t]})
        else:
            row["items"].append(t)
    for r in rows:
        text = " ".join(t["text"] for t in r["items"])
        m = _SET_EN.search(text)
        if not m or not re.search(r"[A-Z]", m.group(1)):
            continue
        code = m.group(1)
        if len(code) == 4 and code[0] in _REG_MARK:
            code = code[1:]
        rest = text[m.end():]
        n = re.search(r"(\d{1,3})\s*/\s*(\d{1,3})", rest) or re.search(r"(?<!\d)(\d{1,3})(?!\d)", rest)
        return code, (n.group(1) if n else None), (n.group(2) if n and n.lastindex == 2 else None), min(t["confidence"] for t in r["items"])
    return None


MIN_TEXT = 27          # 正著的英數字比倒著的多（或少）27 個以上，才拿來定卡片的方向。實測（十三次掃描，照拍的樣子和轉 180 度各一次）：
                       # 正面最少差 45（日文滿版卡，英文辨識；裁切不同時量到 94，日文辨識 227），其他正面 207–431；寶可夢卡背（上下兩個商標互相顛倒）最多差 16，海賊王卡背 16
                       # （out/build/r13/reports/inv_upright.txt）。27 在 16 和 45 的中間（各約 1.7 倍）
_BACK_WORDS = re.compile(r"CARDGAME|ONEPIECE")                   # 海賊王卡背上的字（兩行，十一張英文寶可夢卡背、十三張正面都沒有）
_ONE_PIECE = re.compile("ONEPIECE")
LOGO_MM = (40.0, 12.0)  # 寶可夢卡背的商標那一行：寬 40、高 12 mm 以上。實測（十三次掃描，照拍的樣子和轉 180 度各讀一次）：寶可夢卡背的商標讀成 46 行，
                       # 寬 49.4–54.2、高 15.2–21.9 mm（英文 43 行；日文 3 行 49.4–52.0 × 16.6–18.7）；海賊王的商標 44.3–44.6 × 7.5–7.8；正面最高的一行 6.1。高度的界在 7.8 和 15.2 的中間
                       # 花體字倒著也會被讀成正的（927c 背面轉 180 度，兩個商標都讀成正的），所以只看一行的方向不準
KANA_MIN = 10          # 日文加英文再讀一次，假名有 10 個以上才算日文卡（用那一次的字）。實測十三張正面：不是日文的十二張 0–3 個，日文那一張 113 個
_KANA = re.compile(r"[\u3040-\u30ff]")
_OP_ID = re.compile(r"(?<![A-Z])(SP)?\s*((?:OP|ST|EB|PRB)\d{2}-\d{3}|P-\d{3})(?!\d)")   # 海賊王的編號：「SP OP13-012 R」「ST01-001」「P-001」（SP = 特別版）；
                       # 前面不能還有字母（「TOP10-100」不是），黏在一起的「SPOP13-012」照樣讀得到
_JA_SET = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{1,3}\d{1,2}[A-Za-z]?)(?![A-Za-z0-9/])")   # 日文卡的系列代號「s8b」「SV4a」。英文特典卡的「XY04」長得一樣：
                       # 只有假名夠多（KANA_MIN）才拿它當系列代號


_POKEMON = re.compile(r"POK.MON", re.I)   # 第 13b 輪 Q-036：認成英文寶可夢要卡面上讀得到 Pokémon（é 常讀成別的字，所以中間隨便一個字）：有分數式的編號、沒有假名不夠
                       # （別種卡也有 123/280；海賊王卡的編號漏讀、別的字誤讀成分數式的也會走到這裡）。實測十三張正面：英文寶可夢的十一張每一張都讀得到
                       # （可信度 1.0；招式的說明、弱點那一行、版權那一行），海賊王那一張沒有（out/build/r13b/build-qa-b/words.py）


def _text_turned(lines):
    """字是正的還是倒的（第 13 輪 R13-3）：True 倒的、False 正的、None 看不出來。只看每一行自己往哪邊讀（reads），
    不看卡名、編號在上面還是下面：海賊王的卡名印在下面，日文卡的編號讀壞時最下面那一行會被當成卡名，照位置猜都轉錯過。
    英數字夠多（MIN_TEXT）照多的那一邊；不夠時，看得到海賊王卡背的字就照那一行。"""
    n = sum(t["reads"] * sum(ch.isalnum() for ch in t["text"]) for t in lines)
    if abs(n) >= MIN_TEXT:
        return n < 0
    words = next((t for t in lines if t["reads"] and _back_words(t)), None)
    return words["reads"] < 0 if words else None


def _back_words(t, words=_BACK_WORDS):
    """這一行是不是海賊王卡背上的字。CARD GAME 很多種卡的正面、背面都有：只拿來看往哪邊讀；認成海賊王要有 ONE PIECE（_ONE_PIECE）。"""
    return t["confidence"] >= 0.5 and bool(words.search(re.sub(r"[^A-Z]", "", t["text"].upper())))


def _logos(lines):
    """寶可夢卡背的大商標（上下各一個、互相顛倒；日文的背面也是。英文的背面先對模型，走不到這裡）讀到的幾行，各自往哪邊讀。"""
    return {t["reads"] for t in lines if t["box_mm"][2] > LOGO_MM[0] and t["box_mm"][3] > LOGO_MM[1]}


def _parse_onepiece(lines):
    """海賊王：編號在最下面 10 mm（_OP_ID），卡名是編號上面那一帶（y 70–82 mm）最高的一行。沒有認出編號回傳 None（不當成海賊王）。
    回傳 (卡名, 編號, 系列提示, 可信度, 特別版的標記或 None)。"""
    m, t = next(((m, t) for t in lines if t["box_mm"][1] > 78 for m in [_OP_ID.search(t["text"].upper())] if m), (None, None))
    if m is None:
        return None
    band = [q for q in lines if q["reads"] and 70 < q["box_mm"][1] + q["box_mm"][3] / 2 < 82 and sum(ch.isalpha() for ch in q["text"]) >= 3]
    name = max(band, key=lambda q: q["box_mm"][3], default=None)
    return (name["text"].strip() if name else None, m.group(2), m.group(2).split("-")[0],
            min(q["confidence"] for q in (t, name) if q), m.group(1))


def _ja_set(lines):
    """日文卡：編號（n/m）左邊同一行的系列代號（「s8b E 234/184 CSR」→ s8b）。沒有回傳 None。"""
    at = next((t for t in lines if t["box_mm"][1] > 78 and _number(t["text"])), None)
    yc = lambda t: t["box_mm"][1] + t["box_mm"][3] / 2
    for t in lines if at else ():
        m = _JA_SET.search(t["text"].partition("/")[0]) if abs(yc(t) - yc(at)) < 1.2 and t["box_mm"][0] <= at["box_mm"][0] else None
        if m:
            return m.group(1)
    return None


def _parse_front(lines):
    """文字行 → (卡名, 編號, 系列提示, 可信度)。卡名 = 最上面 11 mm 裡最高的一行字；編號在最下面 10 mm。
    編號：「150/128」、特典卡「XY04」；新卡的底線只有「系列代號 EN 編號」時是「MEP 110」（只有編號會和別的系列重複，所以帶代號）。"""
    name, number, hint, conf = None, None, None, []
    top = [t for t in lines if t["box_mm"][1] + t["box_mm"][3] / 2 < 11 and t["box_mm"][0] < 45
           and not _NOT_NAME.match(t["text"].strip()) and sum(ch.isalpha() for ch in t["text"]) >= 3]
    if top:
        t = max(top, key=lambda t: t["box_mm"][3])
        name = _clean_name(t["text"])
        conf.append(t["confidence"])
    low = sorted((t for t in lines if t["box_mm"][1] + t["box_mm"][3] / 2 > 78), key=lambda t: -t["box_mm"][1])
    for t in low:
        got = _number(t["text"])
        if got:
            number, hint = got
            conf.append(t["confidence"])
            break
    bot = _bottom_set(low)
    if bot and number and "/" in number:                       # 系列代號印在語言標記前面，例如「30C EN」
        hint = bot[0]
    elif bot and number is None and bot[1]:
        number, hint = "%s %s" % (bot[0], bot[1]) + ("/%s" % bot[2] if bot[2] else ""), bot[0]
        conf.append(bot[3])
    if number is None:                                         # 第 13 輪 R13-3：斜線讀成 1、I、l、|（日文滿版卡「E 2341184 CSR」是 234/184）：前後剛好各三個數字才算
        m, t = next(((m, t) for t in low for m in [re.search(r"(?<!\d)(\d{3})[1Il|](\d{3})(?!\d)", t["text"])] if m), (None, None))
        if m:
            number, hint = "%s/%s" % m.groups(), "/" + m.group(2)
            conf.append(t["confidence"])
    return name, number, hint, (min(conf) if len(conf) == 2 else 0.0)


def identify(rgb, loc):
    """這張照片是背面還是正面、是哪一張卡。

    回傳 {"face": "back" | "front" | None, "name", "number", "set_hint", "text_lines": [{"text", "box_mm", "confidence", "reads"}],
    "confidence": 0–1, "upside_down": 卡片在轉正影像裡是不是上下顛倒（是的話呼叫的人可以轉 180 度）,
    "game": "pokemon-en" | "pokemon-ja"（假名夠多，而且讀得到「123/184」這種編號）| "ja"（只看得出是日文卡，不知道是哪一種）| "onepiece" | None（看不出來；第 13b 輪：不當成英文寶可夢，卡面上要讀得到 Pokémon）, "mark": 海賊王編號前面的 "SP" 或 None,
    "back_design"（背面才有值）: "pokemon-en"（對得上背面模型）| "onepiece"（卡背的字）| "pokemon-ja"（金色邊框 + 大商標 + 紅色的半球）| "unknown"}。
    背面：和背面模型的印刷對得上就是英文寶可夢的背面（兩個方向都對得上，會回報方向）。
    其他（第 13 輪 R13-3）：先照字往哪邊讀定方向（_text_turned；日文的背面字看不出來，看球的紅色那一半），再照那個方向讀卡名和編號，每一種卡一個讀法：
    認得出海賊王編號的照海賊王的版面；不然照寶可夢的（卡名在最上面、編號在最下面，日文卡另外讀系列代號）。
    box_mm 是照片的卡片座標（沒有幫你轉正）。讀到什麼就回報什麼，只有特典卡編號的斜體數字會照 _DIGIT 修正。
    """
    c = _memo(rgb, loc)
    if "identify" in c:
        return c["identify"]
    out = {"face": None, "name": None, "number": None, "set_hint": None, "text_lines": [], "confidence": 0.0, "upside_down": False,
           "game": None, "mark": None, "back_design": None}
    model = back_model()
    al = c["align_back"] = _align(c["img"], model["target"]) if model else None
    if al is not None:
        out.update(face="back", confidence=round(al["ncc"], 3), upside_down=al["turned"], game="pokemon-en", back_design="pokemon-en")
    else:
        blue = model is None and _border_b(c["img"], -1)       # 背面模型不見了：藍色邊框看得出是背面，看不出是哪一種（海賊王也是藍的）；字照樣先讀
        lines = _ocr(c["img"])
        ja = _ocr(c["img"], ["ja-JP", "en-US"])
        kana = sum(len(_KANA.findall(t["text"])) for t in ja) >= KANA_MIN
        lines = ja if kana else lines
        turned, logos = _text_turned(lines), _logos(lines)
        red = _ball_red(c["img"]) if logos and _border_b(c["img"], 1) else None   # 日文的背面：金色邊框、商標、球紅色的那一邊（三樣都要有）
        if turned is None and red:
            turned = red < 0
        elif turned is None and ({-1, 1} <= logos or blue and logos):   # 有寶可夢的商標才看球：別種卡背的那兩塊不是球
            turned = _upright_by_ball(c["img"]) < 0
        out.update(upside_down=bool(turned), text_lines=lines)
        if turned:                                             # 上下顛倒的卡：Vision 還是讀得到字，只是位置反過來
            lines = [dict(t, box_mm=[CARD_W_MM - t["box_mm"][0] - t["box_mm"][2], CARD_H_MM - t["box_mm"][1] - t["box_mm"][3]] + t["box_mm"][2:])
                     for t in lines]
        op = _parse_onepiece(lines)
        name, number, hint, conf = op[:4] if op else _parse_front(lines)
        words = [t["confidence"] for t in lines if _back_words(t, _ONE_PIECE)]
        if number is None and words:                           # 讀得到編號的是正面，不管上面還印了什麼字
            out.update(face="back", confidence=max(words), game="onepiece", back_design="onepiece")
        elif op is None and red:
            out.update(face="back", confidence=0.5, game="pokemon-ja", back_design="pokemon-ja")
        elif number is None and blue:
            out.update(face="back", confidence=0.5, back_design="unknown")
        else:
            if kana and not op:
                hint = _ja_set(lines) or hint
            out.update(face="front" if name or number else None, name=name, number=number, set_hint=hint, confidence=round(conf, 3),
                       game="onepiece" if op else ("pokemon-ja" if number else "ja") if kana else "pokemon-en" if number and any(_POKEMON.search(t["text"]) for t in lines) else None, mark=op[4] if op else None)
    c["identify"] = out
    return out


def _border_b(img, sign):
    """四邊的邊框都是藍的（sign -1：Lab 的 b* 小於 -10，只在沒有背面模型時用）或都是金的（sign 1：b* 大於 10，日文寶可夢的卡背）。
    實測四邊的 b*：十一張英文寶可夢卡背 -63 到 -8、海賊王 -18 到 -11、日文 +27 到 +42。"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
    p = int(WORK_PPM)
    strips = (lab[p:2 * p, 8 * p:-8 * p], lab[-2 * p:-p, 8 * p:-8 * p], lab[8 * p:-8 * p, p:2 * p], lab[8 * p:-8 * p, -2 * p:-p])
    return all(sign * np.median(s[..., 2]) > 10 for s in strips)


def _ball_red(img):
    """日文寶可夢卡背的球（打開的，中心在 y 40 mm）：紅色的殼在上面 1、在下面 -1、兩邊都不紅或都紅 0。紅 = Lab 的 a* 大於 10（和 _border_b 同一個 10）。
    殼最上面那一段 y 26.5–30、x 24–39 mm，和轉 180 度以後的同一段。實測：日文卡背紅的那一邊 29、另一邊 -1；十一張英文卡背兩邊都在 -2 到 4；海賊王 2 和 14（邊框是藍的，不會走到這裡）。"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
    p = img.shape[1] / CARD_W_MM
    top, bot = (np.median(a[int(26.5 * p):int(30 * p), int(24 * p):int(39 * p), 1]) > 10 for a in (lab, lab[::-1, ::-1]))
    return int(top) - int(bot)


# ---------------------------------------------------------------- 正面的官方參考圖（TCGdex）

ONLINE = False        # 預設不連網，只用 refs/ 裡已經下載的圖。App 的進入點要自己設 reference.ONLINE = True，
                      # 認出新卡時才會去下載官方圖（只送卡名和編號）。預設關著是為了測試和離線時不會偷偷連網
TCGDEX = "https://api.tcgdex.net/v2/en/cards"                    # 免費、不用金鑰、開放原始碼（MIT）；圖在 assets.tcgdex.net
TIMEOUT_S = 8
REF_CACHE = 6         # 記憶體裡最多留 6 張準備好的官方圖（一張約 40 MB）：認卡時會試好幾張
_ref_cache = {}
_missed = set()       # 這次執行期間查不到的卡：不重複連網
_setlist_asked = [False]   # 這次執行抓過系列清單了


def _http(url):
    req = urllib.request.Request(url, headers={"User-Agent": "tcg-grader"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return r.read()


def _write_index(idx):
    """先寫在旁邊再換過去：同時在讀的（別條線、8791 的服務）不會讀到寫到一半的檔（四條線各讀三百次，原地改寫錯了 400 次）。"""
    REFS.mkdir(exist_ok=True)
    tmp = REFS / ("index.%d-%d.tmp" % (os.getpid(), threading.get_ident()))
    tmp.write_text(json.dumps(idx, ensure_ascii=False, indent=1))
    tmp.replace(REFS / "index.json")


def _index():
    f = REFS / "index.json"
    idx = json.loads(f.read_text()) if f.exists() else {}
    wrong = {k: e for k, e in idx.items() if _other_total(k.rpartition("|")[2], (e.get("printed") or "").partition("/")[2] or None)}
    if wrong:                                                  # 第 14b 輪 G-3：以前存錯的（讀到 036/128，存成 36/108 的 Raichu）：碰到就連圖一起拿掉
        idx = {k: e for k, e in idx.items() if k not in wrong}
        _write_index(idx)
        for e in wrong.values():
            _ref_cache.pop(e.get("id") or e.get("file"), None)
            if e.get("file") and all(o.get("file") != e["file"] for o in idx.values()):   # 同一張卡用對的編號另外存過：圖留著
                (REFS / e["file"]).unlink(missing_ok=True)
    return idx


def _other_total(number, official):
    """讀到的總張數（「036/128」的 128）和這個系列的正式張數都知道，而且不一樣：不是這張卡。正式張數 0（特典系列）的卡不會印總張數，也算不一樣；None = 資料庫沒寫。"""
    total = number.partition("/")[2].strip().lstrip("0")
    return bool(total) and official is not None and str(official).lstrip("0") != total


def _cut_total(number, full):
    """第 15 輪 E-3：編號一樣、讀到的總張數只是 full（官方的「149/147」）的前幾位（「149/14」：最後的數字沒讀到）。"""
    (a, _, t), (b, _, u) = (number or "").partition("/"), (full or "").partition("/")
    t, u = t.strip().lstrip("0"), u.strip().lstrip("0")
    return bool(t) and u != t and u.startswith(t) and _same_number(a, b)


def _key(name, number):
    return "%s|%s" % (name.strip().lower(), number.strip().lower())


NAME_MATCH = 0.85     # 讀到的卡名和官方卡名的相似度（只比英數字）到 0.85 才算同一張。真實照片：讀錯的卡面花字、標籤
                      # （「Team Rockett Mimnikyu」「Team Rockets Minnikyu」「&M ROCKET'S MIMIKYU」「UmbreonCX」）和正確卡名 0.89–1.0；
                      # 和同一個編號的別張卡（「Team Rocket's Giovanni」）、同一隻寶可夢的別張卡（「Umbreon VMAX」）最多 0.80


def name_similarity(a, b):
    """兩個卡名有多像（0–1）：大小寫、空白、標點不算。"""
    na, nb = (re.sub(r"[^0-9a-z]", "", (t or "").lower()) for t in (a, b))
    return difflib.SequenceMatcher(None, na, nb).ratio() if na and nb else 0.0


def _same_number(a, b):
    """兩個編號是不是同一個：「238/217」「MEP 110」「XY04」；大小寫、空白、前面的 0 不算。"""
    norm = lambda n: re.sub(r"(?<![0-9])0+(?=[0-9])", "", re.sub(r"\s+", "", (n or "").upper()))
    return bool(a and b) and norm(a) == norm(b)


def _one_match(names, readings):
    """官方卡名 names 裡，和讀到的任何一個卡名（readings）相似度到 NAME_MATCH 的只有一個（不同的名字）：回傳它，否則 None。"""
    hit = {n for n in names if n and any(name_similarity(n, r) >= NAME_MATCH for r in readings if r)}
    return hit.pop() if len(hit) == 1 else None


def official_entry(number, readings):
    """refs/index.json 裡已經下載過的官方資料：編號一樣、官方卡名和讀到的卡名（卡面、標籤，可以有好幾個）只有一張像的那一筆。
    不連網。回傳 index 的那一筆（"name" 是官方卡名）或 None。"""
    rows = [e for e in _index().values() if _same_number(e.get("number"), number)]
    name = _one_match([e.get("name") for e in rows], readings)
    return next((e for e in rows if e.get("name") == name), None) if name else None


def _pocket(c):
    """TCG Pocket 的數位卡（系列 A1、B2、P-A…，圖在 /tcgp/）：不是實體卡，查編號、查卡名時都不要（第 10 輪 N-001）。"""
    return "/tcgp/" in (c.get("image") or "") or bool(re.match(r"^(?:[AB]\d+[a-z]?|P-[AB])-", str(c.get("id") or "")))


def _ask(url, memo):
    """memo = 這一次查詢已經要過的（同一個網址不要兩次）。"""
    if url not in memo:
        memo[url] = json.loads(_http(url))
    return memo[url]


def _same_local(number, memo):
    """編號一樣的卡（TCGdex 的清單，不含數位卡；讀到的系列代號查過的，只留那個系列的）。"""
    local = number.partition("/")[0]
    local = local.split()[-1] if local.split() else local      # 「MEP 110」：TCGdex 的 localId 只有編號
    same = lambda a: a.lstrip("0").upper() == local.lstrip("0").upper()
    cards = [c for c in _ask(TCGDEX + "?" + urllib.parse.urlencode({"localId": local}), memo) if same(str(c.get("localId", ""))) and not _pocket(c)]
    words = number.partition("/")[0].split()
    sid = set_id_for(words[0]) if len(words) > 1 else None     # 「MEP 110」：代號查過的系列（refs/sets.json）只留那個系列的
    return [c for c in cards if str(c.get("id", "")).startswith(sid + "-")] if sid else cards


def fetch_reference(name, number, memo=None):
    """上網找這張卡的官方圖並存到 refs/（只送出編號，其他什麼都不送）。回傳 index 裡的那一筆，找不到回傳 None。

    用編號查（卡面的卡名是花字，常讀錯一兩個字：「Team Rockets Minnikyu」用卡名查不到）：同一個編號有好幾張卡時，
    取官方卡名和讀到的卡名像的那一張（NAME_MATCH，只能有一張）；還有好幾張就用「/128」這種總張數來分；還是分不出來就不下載（不亂猜）。
    第 14b 輪 G-3：印著總張數的卡，系列的正式張數不一樣的一律不要，只剩一張也一樣（卡名讀成「rachu」的 Pikachu 036/128 以前拿到 36/108 的 Raichu）。
    第 10 輪 N-001：資料庫沒有圖的卡也留（只存卡名、系列這些資料，沒有圖檔）：卡的身分和圖分開，MEP 110 以前就是因為沒有圖整筆被丟掉。
    """
    memo = {} if memo is None else memo
    total, cards = number.partition("/")[2], _same_local(number, memo)
    for pool in ([c for c in cards if c.get("image")], [c for c in cards if not c.get("image")]):   # 有圖的照以前的規則先找
        picked, need_name = pool, bool(pool) and not pool[0].get("image")   # 沒有圖的沒有照片可以比：只有一張也要卡名像
        if need_name and any(name_similarity(c.get("name"), name) >= NAME_MATCH for c in cards if c.get("image")):
            return None                                     # 修復輪 R3-2：有圖的裡面就有卡名像的、只是分不出是哪一張：不改用沒有圖的那一張（不亂猜）
        if len(picked) > 1 or need_name:
            pick = _one_match([c.get("name") for c in picked], [name])
            like = any(name_similarity(c.get("name"), name) >= NAME_MATCH for c in picked)
            # 印著總張數、沒有一張卡名像的：不從前八張裡挑（36/130 的 dp1-36 以前拿到 base4-36），交給 fetch_by_total 照總張數找
            picked = [c for c in picked if c.get("name") == pick] if pick else [] if need_name or total and not like else picked
        if picked and total:
            full = [_ask(TCGDEX + "/" + urllib.parse.quote(c["id"]), memo) for c in picked[:8]]
            picked = [c for c in full if not _other_total(number, _official_count(c))]
            picked = [c for c in picked if _official_count(c)] or picked     # 資料庫沒寫張數的：沒有張數一樣的才用
        if len(picked) == 1:
            return _save_entry(picked[0], number)
    return None


def _official_count(c):
    return ((c.get("set") or {}).get("cardCount") or {}).get("official")


def _sets_with(total):
    """正式張數是 total 的系列 id。系列清單只抓一次，存在 refs/setlist.json；清單裡沒有這個張數時（新系列）再抓一次，每次執行最多一次。"""
    f = REFS / "setlist.json"
    counts = json.loads(f.read_text()) if f.exists() else {}
    hit = lambda: [k for k, n in counts.items() if str(n) == total]
    if not hit() and not _setlist_asked[0]:
        counts = {s["id"]: (s.get("cardCount") or {}).get("official") for s in json.loads(_http(TCGDEX_SETS)) if not _pocket({"id": s["id"] + "-"})}
        REFS.mkdir(exist_ok=True)
        f.write_text(json.dumps(counts))
        _setlist_asked[0] = True
    return hit()


def fetch_by_total(name, number, code=None):
    """第 14b 輪 G-3：用卡名查不到總張數對的卡時，用印在卡上的編號查（只送系列 id 和編號）：正式張數等於總張數的系列（最多 3 個，再多就不猜），
    每個系列要那一張。code = 讀到的系列代號：有好幾個系列時用它挑，沒讀到或對不上就全部要。回傳存好的 index 筆（可能不只一張：是不是由照片決定）。
    沒有圖的卡沒有照片可以比：卡名像才留。"""
    local, total = _local(number), number.partition("/")[2].strip().lstrip("0")
    sets = _sets_with(total) if local and total else []
    if not 0 < len(sets) <= 3:
        return []
    if len(sets) > 1 and code:
        sets = [s for s in sets if (_set_facts(s)["code"] or "").upper() == code.upper()] or sets
    cards = []
    for sid in sets:
        for n in dict.fromkeys((local, local.lstrip("0"))):    # 卡上印 036：有的系列在資料庫裡是 036，有的是 36
            try:
                cards.append(json.loads(_http(TCGDEX + "/" + urllib.parse.quote("%s-%s" % (sid, n)))))
                break
            except urllib.error.HTTPError as e:
                if e.code != 404:                              # 被拒絕：這一次掃描不再問
                    raise
    got = []
    try:
        for c in cards:
            if c.get("name") and not _other_total(number, _official_count(c)) and (c.get("image") or name_similarity(c["name"], name) >= NAME_MATCH):
                got.append(_save_entry(dict(c, rarity=c.get("rarity")), number))
                if ("facts", c["id"]) in _missed:              # 系列資料要不到：這一次掃描不再要下一張的圖
                    break
    except Exception:                                          # 後面那一張被拒絕：前面存的還沒和照片比過，不留著（留著以後就不會再查）
        for e in got:
            _forget(e)
        raise
    return got


def fetch_cut_total(name, number, memo):
    """第 15 輪 E-3：照讀到的總張數到處都找不到時才用：總張數可能少讀了後面的數字（「149/14」其實是 149/147）。編號一樣、卡名像的卡裡，
    總張數是讀到的開頭的剛好一張（沒有圖的也算一張），才拿它的圖來和照片比。連前面要過的一共超過 8 張卡（和以前一樣的上限）、
    或有 3 個以上的系列真的就是這個總張數（fetch_by_total 沒有去找）：不知道是不是只有一張，不猜。"""
    total = number.partition("/")[2].strip().lstrip("0")
    like = [c for c in _same_local(number, memo) if name_similarity(c.get("name"), name) >= NAME_MATCH] if total else []
    urls = [TCGDEX + "/" + urllib.parse.quote(c["id"]) for c in like]
    if not like or len({*memo, *urls}) > 1 + 8 or len(_sets_with(total)) > 3:
        return None
    full = [_ask(u, memo) for u in urls]
    cut = [(c, n) for c in full for n in ["%s/%s" % (number.partition("/")[0], _official_count(c))] if _cut_total(number, n)]
    return (entry_by_id(cut[0][0]["id"]) or _save_entry(*cut[0])) if len(cut) == 1 and cut[0][0].get("image") else None


def _save_entry(c, number):
    """TCGdex 的一張卡 c → 有圖就下載官方圖存到 refs/，連同卡的身分（系列、稀有度…，_card_facts）寫進 index。回傳 index 的那一筆。
    沒有圖的卡（第 10 輪 N-001）："file" 是 None：只有身分，不能拿來比對照片。"""
    pic = {"url": None, "file": None, "size": None}
    if c.get("image"):
        url = c["image"] + "/high.jpg"                         # 600 × 825 px；png 版是 256 色，漸層會有色階，所以用 jpg
        data = _http(url)
        REFS.mkdir(exist_ok=True)
        path = REFS / (re.sub(r"[^A-Za-z0-9._-]", "_", c["id"]) + ".jpg")
        h, w = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]   # 回來的不是圖（網頁）：在這裡就停，不留檔
        path.write_bytes(data)
        pic = {"url": url, "file": path.name, "size": [w, h], "bytes": len(data)}
    entry = {"id": c["id"], "name": c["name"], "number": number, "source": "TCGdex", **pic, "date": time.strftime("%Y-%m-%d")}
    REFS.mkdir(exist_ok=True)
    try:
        entry.update(_card_facts(c))
    except Exception:                                          # 查不到系列資料（被拒絕、網路斷了）：先存卡名和圖，下一次掃描再補（card_identity）；這一次不再問（official）
        log.exception("查不到系列資料")
        _missed.add(("facts", c["id"]))
    idx = _index()
    key = _key(entry["name"], number)                          # 用官方卡名當索引：之後讀到的卡名只要像（official_entry）就找得到
    if idx.get(key, {}).get("id") not in (None, entry["id"]):       # 兩個系列同名、同編號、同總張數：兩張都要和照片比，不蓋掉前一張
        key = _key("%s#%s" % (entry["name"], entry["id"]), number)
    idx[key] = entry
    _write_index(idx)
    return entry


def fetch_card(set_id, local, number):
    """TCGdex 上 set_id 系列的第 local 張（只送出系列和編號），存到 refs/。沒有這張或沒有圖回傳 None。"""
    c = json.loads(_http(TCGDEX + "/" + urllib.parse.quote("%s-%s" % (set_id, local))))
    same = str(c.get("localId", "")).lstrip("0").upper() == local.lstrip("0").upper() and not _other_total(number, _official_count(c))
    return _save_entry(c, number) if same and c.get("image") and c.get("name") else None


# ---------------------------------------------------------------- 卡的身分：正式卡名、系列、編號（第 10 輪 N-001；和圖分開）

TCGDEX_SETS = "https://api.tcgdex.net/v2/en/sets"
PROMO_NOTES = Path(__file__).resolve().parent.parent / "rules" / "promo_notes.yaml"
LABEL_MAX = 30        # 收藏格子的短標籤最多約 30 個字（窄的格子兩行），太長的用「…」截掉


def _set_facts(set_id):
    """系列的名字、印在卡上的代號（abbreviation.official：MEP、ASC、XYP）、發行年份、正式張數。每個系列只上網查一次（只送系列 id），
    存在 refs/sets.json。"""
    f = REFS / "sets.json"
    sets = json.loads(f.read_text()) if f.exists() else {}
    if set_id not in sets:
        s = json.loads(_http(TCGDEX_SETS + "/" + urllib.parse.quote(set_id)))
        day = str(s.get("releaseDate") or "")
        sets[set_id] = {"name": s.get("name"), "code": (s.get("abbreviation") or {}).get("official"),
                        "year": int(day[:4]) if day[:4].isdigit() else None, "official": (s.get("cardCount") or {}).get("official")}
        REFS.mkdir(exist_ok=True)
        f.write_text(json.dumps(sets, ensure_ascii=False, indent=1))
    return sets[set_id]


def set_id_for(code):
    """印在卡上的系列代號 → TCGdex 的系列 id（只看 refs/sets.json 裡查過的系列，不連網）。不認得或對到不只一個回傳 None。"""
    f = REFS / "sets.json"
    sets = json.loads(f.read_text()) if f.exists() else {}
    hit = [k for k, v in sets.items() if code and (v.get("code") or "").upper() == code.strip().upper()]
    return hit[0] if len(hit) == 1 else None


def _rarity(text):
    """TCGdex 的稀有度只有第一個字大寫（「Illustration rare」）：每個字的第一個字母大寫，和卡上、PSA 標籤的寫法一樣。"""
    return " ".join(w[:1].upper() + w[1:] for w in str(text).split()) if text else None


def _card_facts(c):
    """TCGdex 的卡 → 身分欄位：系列 id、系列名、系列代號、印在卡上的編號（「238/217」「110」「XY04」）、稀有度、年份。
    列表回來的卡沒有系列和稀有度：補查這一張（只送 id）。不存資料庫的 holo／normal 版本欄位（XY04 就標錯了）。
    年份：promo（稀有度 Promo，或系列沒有正式張數）的系列年份是整個 promo 系列開始的那一年，不是這張卡的，所以不填（rules/promo_notes.yaml 有寫的才有）。"""
    if "set" not in c or "rarity" not in c:
        c = json.loads(_http(TCGDEX + "/" + urllib.parse.quote(c["id"])))
    sid = (c.get("set") or {}).get("id")
    st = _set_facts(sid)
    local, total = str(c.get("localId") or ""), st.get("official")
    promo = str(c.get("rarity") or "").lower() == "promo" or not total
    return {"set_id": sid, "set_name": st.get("name") or c["set"].get("name"), "set_code": st.get("code"),
            "printed": "%s/%s" % (local, total) if local.isdigit() and total else local,
            "rarity": _rarity(c.get("rarity")), "year": None if promo else st.get("year")}


def _complete(entry):
    """以前存的 index 筆沒有身分欄位：補查（只送 id）並寫回 refs/index.json。回傳補好的那一筆。"""
    facts = _card_facts({"id": entry["id"]})
    idx = _index()
    for e in idx.values():
        if e.get("id") == entry["id"]:
            e.update(facts)
    _write_index(idx)
    return dict(entry, **facts)


def _fits(ident, read, guess=False):
    """讀到的編號和印在卡上的對得上：編號一樣（guess：或只差一個常看錯的數字、或總張數少讀了後面的數字），有讀到總張數、系列代號的也要一樣。"""
    local, slash, total = (read or "").partition("/")
    words = local.split()
    code = words[0].upper() if len(words) > 1 else None
    printed = ident.get("number") or ""
    _, pslash, ptotal = printed.partition("/")
    plocal = _local(printed)
    ok = _same_number(words[-1] if words else "", plocal) or (guess and any(_same_number(_local(g), plocal) for g in _guesses(read)))
    return ok and (not slash or (bool(pslash) and (_same_number(total, ptotal) or guess and _cut_total(read, printed)))) and (code is None or (ident.get("set_code") or "").upper() == code)


def card_identity(entry, by, read):
    """index 的一筆 → 卡的身分 {name, set_id, set_name, set_code, number, rarity, year, source, source_id, source_url, confirmed_by}。
    by："picture"（照片的印刷對得上官方圖）| "number+name"（資料庫用編號找到、官方卡名和讀到的像，可是沒有官方圖可以比）。
    圖只認得出「是這張圖」，認不出是哪一次印刷：版本靠讀到的編號 read（有讀到的系列代號、總張數也要一樣）；對不上回傳 None（版本不能確定）。
    以前存的筆沒有身分欄位：ONLINE 時補查一次，查不到照舊用已經有的（不清掉）；number+name 沒有系列資料就沒辦法核對，回傳 None。"""
    if entry is None or not read:
        return None
    if ONLINE and "set_id" not in entry and ("facts", entry.get("id")) not in _missed:   # 這一次掃描剛問過、沒拿到的：下一次再補
        try:
            entry = _complete(entry)
        except Exception:                                      # 沒有網路、服務暫時掛掉：這次用手上有的
            log.exception("補查不到系列資料")
    if by == "number+name" and "set_id" not in entry:
        return None
    ident = {"name": entry.get("name"), "set_id": entry.get("set_id"), "set_name": entry.get("set_name"), "set_code": entry.get("set_code"),
             "number": entry.get("printed") or entry.get("number"), "rarity": entry.get("rarity"), "year": entry.get("year"),
             "source": entry.get("source") or "TCGdex", "source_id": entry.get("id"),
             "source_url": TCGDEX + "/" + urllib.parse.quote(entry["id"]) if entry.get("id") else None, "confirmed_by": by, "unknown_why": None}
    return ident if _fits(ident, read, guess=by == "picture") else None


def unknown_identity(name, number, why=None):
    """資料庫找不到（或對不上）：卡名、編號照讀到的，其他都不知道（不猜）。
    why（修復輪 R3-5）：None = 資料庫找不到；"picture" = 照片和官方圖對得上，可是編號沒讀到或對不上（是哪一次印刷不知道）；
    "offline" = 這次沒有連上資料庫查（頁面不說成「資料庫找不到」；要查卻連不上的也是這個）；"unread"（第 12 輪 R12-4）= 照片上的卡名或編號沒讀到，沒有拿去資料庫查。
    "kind"（第 13b 輪 Q-036）= 卡名、編號讀到了，看不出是哪一種卡：沒有當成英文寶可夢拿去查。
    "game"（第 13 輪 R13-3）= 日文寶可夢或海賊王的卡：卡名、編號是從卡面讀的，沒有拿去英文的資料庫查，版本沒有核對（第 14 輪：Limitless 的圖只用來量置中，不用來認版本）。
    None 的時候查的只有英文的 TCGdex（TCGDEX）：日文或其他語言的卡不在裡面；讀錯的卡名或編號也會查不到。"""
    return {"name": name, "set_id": None, "set_name": None, "set_code": None, "number": number, "rarity": None, "year": None,
            "source": None, "source_id": None, "source_url": None, "confirmed_by": None, "unknown_why": why}


def promo_notes():
    """rules/promo_notes.yaml：資料庫沒有的產品說明（本程式自己整理的，每一筆有出處）。key = TCGdex 的卡片 id。"""
    if not PROMO_NOTES.exists():
        return {}
    return _promo_notes(PROMO_NOTES, PROMO_NOTES.stat().st_mtime_ns)


@functools.lru_cache(maxsize=1)
def _promo_notes(f, stamp):
    """第 28 輪：收藏每一張卡都要問好幾次是哪一個印刷，檔案沒變就不重讀。"""
    import yaml
    return yaml.safe_load(f.read_text()) or {}


def with_note(ident):
    """身分加上本程式自己的 promo 說明（note、note_short、note_sources；沒有的是 None、[]）。資料庫沒有這張的年份時用說明裡的。"""
    n = promo_notes().get(ident.get("source_id")) if ident.get("source_id") else None
    out = dict(ident, note=None, note_short=None, note_sources=[], year_by=None)
    if n:
        out.update(note=n.get("note"), note_short=n.get("short"), note_sources=list(n.get("sources") or []),
                   year=ident.get("year") or n.get("year"))
        if not ident.get("year") and n.get("year"):         # 修復輪 R3-3：年份是本程式的註記給的（不是資料庫的）：頁面要講明
            out["year_by"] = "note"
    return out


def short_label(ident):
    """收藏格子用的短標籤：代號 + 編號（編號自己帶字頭的「XY04」不再加代號），再接 promo 說明的短句，沒有就接系列名；
    最多 LABEL_MAX 個字。沒有確定的身分：只寫讀到的編號（沒有就空字串）。"""
    if not ident:
        return ""
    num = ident.get("number") or ""
    if ident.get("confirmed_by") in ("picture", "number+name"):
        code = ident.get("set_code")
        head = "%s %s" % (code, num) if code and num and not re.search(r"[A-Za-z]", num) else num
        text = " · ".join(t for t in (head, ident.get("note_short") or ident.get("set_name")) if t)
    else:
        text = num
    return text if len(text) <= LABEL_MAX else text[:LABEL_MAX - 1] + "…"


def _ref_of(entry):
    """index 的一筆 → 準備好的參考（圖不在 refs/ 回傳 None）。"""
    key = entry.get("id") or entry["file"]
    if key in _ref_cache:
        return _ref_cache[key]
    if not entry.get("file") or not (REFS / entry["file"]).exists():   # 資料庫沒有圖的卡（第 10 輪 N-001）：只有身分，沒有參考圖
        return None
    bgr = cv2.imdecode(np.frombuffer((REFS / entry["file"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, _size(), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    m = _maps(img)
    f = int(round(WORK_PPM / LAB_PPM))
    ref = {"entry": entry, "r": m["r"], "L": cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[..., 0], "print_expected": _expected_from(m["r"], img), "lab": _blocks(cv2.cvtColor(img, cv2.COLOR_RGB2Lab), f),
           "chroma": _chroma_rough(img), "noise": m["noise"], "target": _target(_ln(img), _half(img))}
    if len(_ref_cache) >= REF_CACHE:
        _ref_cache.pop(next(iter(_ref_cache)))
    _ref_cache[key] = ref
    return ref


def _lookup(name, number, code=None):
    """卡名＋編號 → index 的一筆（先看 refs/，沒有而且 ONLINE 才上網：先用卡名和編號查，找不到再照總張數查 fetch_by_total，最後才猜總張數少讀了數字 fetch_cut_total；存了好幾張時回傳第一張）。"""
    key = _key(name, number)
    entry = _index().get(key) or official_entry(number, [name])   # 卡名讀得和上次不一樣（花字）：用編號 + 像的官方卡名找
    if entry is None and ONLINE and key not in _missed:
        try:
            memo = {}
            entry = fetch_reference(name, number, memo) or next(iter(fetch_by_total(name, number, code)), None) or fetch_cut_total(name, number, memo)
        except Exception:                                      # 沒有網路、服務暫時掛掉：這次當成沒有參考圖
            log.exception("查不到官方圖")
            entry = None
            _missed.add(("failed", key))                       # 修復（第 12 輪審查 R12-4）：沒連上資料庫（official 的 lookup = "failed"，不說成查了、找不到）
        if entry is None:
            _missed.add(key)
    return entry


def reference_for(name, number):
    """這張卡的參考圖（先看 refs/，沒有而且 ONLINE 才上網）。回傳 None 或
    {"entry": index 那一筆, "r": 殘差圖, "print_expected", "lab", "target": 對齊用}（都在參考圖自己的座標，WORK_PPM）。"""
    if not name or not number:
        return None
    entry = _lookup(name, number)
    return _ref_of(entry) if entry else None


# ---------------------------------------------------------------- 認卡：照片的印刷對得上官方圖才算（不靠卡名讀得準不準）

MATCH_SHARE = 0.4     # 官方圖的小塊有 40% 以上在照片上對得到（相關係數 > MIN_NCC），才算「就是這張」。實測十次掃描 × 12 張官方圖
                      # （out/build/wf7d/identity/cross.tsv）：同一張卡 0.80–0.91（8 對，含糊掉的、隔著評級盒的），別張卡最多 0.13
                      # （112 對；同一個系列、同樣版型的 Misdreavus 隔著評級盒 0.13）。相關係數中位數分不開：同一張 0.74–0.92、別張最高 0.77
HINT_TRIES = 8        # 收藏裡的其他卡最多試 8 張（照卡名像不像排）：對不上的一張實測約 0.4 秒（官方圖第一次用還要先準備）
MAX_GUESS_FETCH = 4   # 讀到的編號換掉常看錯的數字以後，最多上網下載 4 張（下載過的存在 refs/，不再算）
MAX_GUESS_SESSION = 12  # 第 7e 輪：這次執行（伺服器開著的期間）猜的編號全部加起來最多下載 12 張（三次認卡的量）：每次掃描都讀錯時不會一直下載。
                        # 只是上限，沒有量測根據（真實的十次掃描靠猜編號認出來的 0 次）
_guess_fetched = [0]
_CONFUSED = {"0": "8", "1": "7", "3": "8", "5": "6", "6": "85", "7": "1", "8": "360"}   # 卡面小字常被看錯的數字


def other_game(idn):
    """認得出來、而且不是英文寶可夢的卡。看不出是哪一種的（None）不在這裡：official 只拿它和已經下載的官方圖比照片，不拿卡名、編號去查英文的資料庫。"""
    return (idn or {}).get("game") not in (None, "pokemon-en")


def entry_by_id(card_id):
    """refs/index.json 裡官方 id 是 card_id 的那一筆（沒有回傳 None）。"""
    return next((e for e in _index().values() if card_id and e.get("id") == card_id), None)


def _forget(entry):
    """把一筆剛下載的官方圖從 refs/ 拿掉（index、圖檔、記憶體裡準備好的）。"""
    idx = _index()
    idx = {k: e for k, e in idx.items() if e.get("id") != entry.get("id")}
    _write_index(idx)
    if entry.get("file"):
        (REFS / entry["file"]).unlink(missing_ok=True)
    _ref_cache.pop(entry.get("id") or entry["file"], None)


def _guesses(number):
    """讀到的編號只換一個常看錯的數字（總張數不換）：「288/217」→「238/217」「268/217」「208/217」「283/217」…"""
    local, slash, total = number.partition("/")
    tail = _local(number)
    head = local[:local.rfind(tail)] if tail else ""
    return [head + tail[:i] + d + tail[i + 1:] + slash + total for i, ch in enumerate(tail) for d in _CONFUSED.get(ch, "")]


def _local(number):
    local = number.partition("/")[0].split()
    return local[-1] if local else ""


def official(rgb, loc, idn=None, hints=()):
    """正面是哪一張官方卡：照片的印刷對得上官方圖（對齊成功、對得到的小塊 ≥ MATCH_SHARE）才算認出來，卡名讀錯也沒關係。
    便宜的先試：1. 讀到的編號的官方圖 2. hints（呼叫的人給的 index 筆：同證書的其他掃描、收藏裡的其他卡；讀到的編號只差一個常看錯的數字、或卡名像的才試）
    3. 讀到的編號換掉一個常看錯的數字（同一個系列、同樣的總張數；refs/ 沒有的最多下載 MAX_GUESS_FETCH 張，只送系列和編號）。
    回傳 None（不是正面）或 {"verified": True, "id", "name", "number", "by": "number" | "hint" | "digit", "share": 對得到的小塊比例}
    或 {"verified": False, "misread": 讀到的編號有官方圖、照片卻對不上（編號可能讀錯）, "number": 讀到的編號}。"""
    c = _memo(rgb, loc)
    if "official" in c:
        return c["official"]
    idn = idn or identify(rgb, loc)
    if idn.get("face") != "front":
        return None
    if other_game(idn):                                        # 第 13 輪 R13-3：日文、海賊王的卡不在英文的 TCGdex 裡：不拿它的卡名和編號去查，也不試收藏裡的英文卡
        c["official"] = {"verified": False, "misread": False, "number": idn.get("number"), "lookup": "skipped"}
        return c["official"]
    _missed.difference_update([k for k in _missed if k[0] == "facts"])     # 上一次掃描沒拿到的系列資料：這一次可以再問
    known = idn.get("game", "") is not None                        # 第 13b 輪 Q-036：看不出是哪一種卡：只和已經下載的官方圖比照片（對得上就是證據），不上網查、不猜編號
    number, tried = idn.get("number"), set()

    def check(entry, by):
        ref = _ref_of(entry) if entry is not None and entry.get("id") not in tried else None
        if ref is None:
            return None
        tried.add(entry.get("id"))
        al = _align(c["img"], ref["target"])
        share = al["patches"] / len(ref["target"]["patches"]) if al else 0.0
        if share < MATCH_SHARE:
            return None
        c["official_ref"] = (ref, al)
        return {"verified": True, "id": entry.get("id"), "name": entry["name"], "number": entry["number"], "by": by, "share": round(share, 3)}

    had = {e.get("id") for e in _index().values()}
    read = [e for e in _index().values() if number and _same_number(e.get("number"), number)]
    # 修復（第 12 輪審查 R12-4）：資料庫有沒有查（給 scan.card_identity 的 unknown_why）："done" 查了（或 refs/ 裡已經有這個編號）、
    # "failed" 要查卻沒連上、"skipped" 卡面的卡名或編號沒讀到，沒有拿去查
    lookup, got = "done" if read else "skipped", None
    if not read and number and idn.get("name") and known:
        e = _lookup(idn["name"], number, idn.get("set_hint"))
        if e and _cut_total(number, e.get("number")):          # 第 15 輪 E-3：總張數是猜的：照片對得上才算，對不上就不留，這次執行也不再問
            got = check(e, "number")
            if got is None and e.get("id") not in had:
                _forget(e)
                _missed.add(_key(idn["name"], number))
            e = None
        read = [e] + [o for o in _index().values() if _same_number(o.get("number"), number) and o.get("id") != e.get("id")] if e else []   # 好幾個系列都有這個編號、這個總張數：每一張都和照片比
        lookup = "failed" if not read and ("failed", _key(idn["name"], number)) in _missed else "done"
    got = got or next((g for g in (check(e, "number") for e in read) if g), None)
    near = lambda e: not _other_total(number or "", (e.get("printed") or "").partition("/")[2] or None) and (bool(number) and any(_same_number(e.get("number"), n) for n in [number] + _guesses(number))
                      or name_similarity(e.get("name"), idn.get("name")) >= NAME_MATCH)
    got = got or next((g for g in (check(e, "hint") for e in hints if near(e)) if g), None)   # 同一張圖的再版：讀到的編號或卡名要對得上
    # 第 14 輪 F-4：被拒絕（403、429）、逾時、沒有網路：這次掃描不再猜別的編號去要（第 14b 輪：系列資料那一個要求也算）
    fetched, refused = 0, any(k[0] == "facts" for k in _missed)
    for base in read if got is None and known else ():
        bid = base.get("id") or ""
        if not bid.endswith("-" + _local(base["number"])) or not base.get("file"):   # 沒有官方圖的筆：照片沒有比過，沒有理由說編號讀錯
            continue
        sid = bid[:-len(_local(base["number"])) - 1]
        for g in _guesses(number):
            e = entry_by_id("%s-%s" % (sid, _local(g)))
            new = False
            if e is None and ONLINE and not refused and fetched < MAX_GUESS_FETCH and _guess_fetched[0] < MAX_GUESS_SESSION and (sid, g) not in _missed:
                fetched += 1
                _guess_fetched[0] += 1
                try:
                    e = fetch_card(sid, _local(g), g)
                except Exception as x:                         # 沒有這張（404）、沒有網路
                    e, refused = None, getattr(x, "code", None) != 404
                    if refused:
                        log.exception("查不到官方圖（猜的編號）")
                refused = refused or any(k[0] == "facts" for k in _missed)
                if e is None:
                    _missed.add((sid, g))
                new = e is not None
            got = check(e, "digit")
            if got:
                break
            if new:                                            # 第 7e 輪：猜的編號下載下來、照片卻對不上：不留在 refs/（不當成任何一張卡的參考圖），這次執行也不再下載
                _forget(e)
                _missed.add((sid, g))
        if got:
            break
    for e in read if "/" in (number or "") else ():            # 第 14b 輪：這一次照編號和總張數查來的，照片對不上、卡名又不像：不留（留著以後就不會去找對的那一張）
        rival = got and got["by"] == "number" and e.get("id") != got["id"]      # 同編號、同總張數的另一張已經對上了
        if e.get("id") not in had and (rival or not got and name_similarity(e.get("name"), idn.get("name")) < NAME_MATCH):
            _forget(e)
    if got and not known:                                      # 照片對得上英文的官方圖：這時才知道是英文寶可夢
        idn["game"] = "pokemon-en"
    c["official"] = got or {"verified": False, "misread": known and any(e.get("id") in tried for e in read), "number": number,
                            "lookup": lookup if known else "skipped"}
    return c["official"]


# ---------------------------------------------------------------- 置中用的官方圖（第 14 輪）：日文寶可夢、海賊王（Limitless）；第 14b 輪：TCGdex 沒有圖的英文特典卡

LIMITLESS = {"pokemon-en": "https://limitlesstcg.com/cards/", "pokemon-ja": "https://limitlesstcg.com/cards/jp/", "onepiece": "https://onepiece.limitlesstcg.com/cards/"}
_LIMITLESS_PIC = re.compile(r'<img class="card [^>]*?src="(https://limitlesstcg\.nyc3\.cdn\.digitaloceanspaces\.com/[^"]+)"')


def _limitless_key(idn):
    """(哪一種卡, 網址裡的卡號)：日文是「系列/編號」（卡上印 s8b，網址是 S8b：前面的字母大寫），海賊王是編號。讀不齊回傳 None。
    英文只有特典卡（查過的網址是「MEP/106」這種）：資料庫有這張、卡名也像，可是沒有圖（卡主的兩張 MEP 特典）。"""
    game, number, hint = idn.get("game"), idn.get("number") or "", idn.get("set_hint") or ""
    if game == "pokemon-en" and number and _local(number).isdigit():
        e = official_entry(number, [idn.get("name")]) or {}
        return (game, "%s/%d" % (e["set_code"], int(_local(number)))) if e.get("id") and not e.get("file") and e.get("rarity") == "Promo" and e.get("set_code") else None
    if game == "onepiece" and _OP_ID.fullmatch(number):
        return game, number
    m = re.fullmatch(r"([A-Za-z]{1,3})(\d{1,2}[A-Za-z]?)", hint)
    if game == "pokemon-ja" and m and _local(number).isdigit():
        return game, "%s%s/%d" % (m.group(1).upper(), m.group(2), int(_local(number)))
    return None


def _fetch_limitless(game, key):
    """這張卡的頁面 → 每一個版本的圖，存到 refs/（只送系列和編號）。回傳 [檔名]；網站說沒有這張（404）是空的。
    被拒絕（403、429）、逾時就丟例外：這一次不再試、也不換別的路；已經拿到的圖留在 refs/，下次不再要。打不開的圖、整張同一個顏色的圖（網站的「沒有圖」）不存。海賊王同一個編號有好幾個版本（頁面上的 ?v=1、2…）：每一個版本的圖都要，由照片挑。"""
    try:
        page = _http(LIMITLESS[game] + urllib.parse.quote(key)).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        raise
    m = _LIMITLESS_PIC.search(page)
    if not m:                                                   # 頁面打得開、可是不是卡片頁（網站改版、擋人的頁）：不能記成「沒有這張」
        raise ValueError("limitless page has no card picture")
    urls = [m.group(1)]
    if game == "onepiece":                                      # 圖的檔名：一般版 OP13-012_EN.webp，第 n 個版本 OP13-012_pn_EN.webp
        urls += [m.group(1).replace("_EN.", "_p%d_EN." % n) for n in sorted({int(v) for v in re.findall(re.escape(key) + r"\?v=(\d+)", page)})]
    got = []
    REFS.mkdir(exist_ok=True)
    for url in urls:
        name = "limitless_" + url.rsplit("/", 1)[1]
        if not (REFS / name).exists():
            try:
                data = _http(url)
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                continue
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if im is None or np.ptp(im) == 0:
                continue
            (REFS / name).write_bytes(data)
        got.append(name)
    if not got:                                                 # 頁面有、圖一張都拿不到（404、打不開）：不記成「沒有這張」，下次再要（第 14b 輪 G-6）
        raise ValueError("limitless gave no usable picture")
    return got


def pictures(rgb, loc, idn):
    """量置中用的官方圖：([{"id", "path", "sample"}], 沒有圖的原因或 None)。原因："no_picture" | "lookup_failed"。
    英文寶可夢：official 對上的那一張（TCGdex，已經在 refs/）；資料庫有卡、沒有圖的特典卡和下面一樣去 Limitless 要（第 14b 輪 G-2）。日文寶可夢、海賊王：refs/limitless.json 裡有就用，沒有而且 ONLINE 才上網，每張卡只查一次。
    這些圖拿來量置中，和（第 14 輪）提示卡邊的白是不是印刷（只收起來，不刪、不升級）；不進 official_ref：傷痕比對、認卡都不因為它們改變。"""
    ref = (_memo(rgb, loc).get("official_ref") or (None,))[0]
    if ref is not None:
        return [{"id": ref["entry"]["id"], "path": REFS / ref["entry"]["file"], "sample": False}], None
    tcgdex = _memo(rgb, loc).get("official") or {}
    if tcgdex.get("lookup") == "failed":                        # 英文：這次沒連上資料庫，不說成沒有官方圖
        return [], "lookup_failed"
    if tcgdex.get("misread"):                                   # 英文：讀到的編號有官方圖，照片對不上
        return [], "no_match"
    got = _limitless_key(idn or {})
    if got is None:
        return [], "no_picture"
    game, key = got
    f = REFS / "limitless.json"
    idx = json.loads(f.read_text()) if f.exists() else {}
    if key not in idx:
        if not ONLINE:
            return [], "no_picture"
        try:
            files = _fetch_limitless(game, key)
        except Exception:                                       # 被拒絕、逾時、沒有網路：這一次沒有圖，不重試
            log.exception("查不到官方圖（Limitless）")
            return [], "lookup_failed"
        idx[key] = {"source": "Limitless", "game": game, "files": files, "date": time.strftime("%Y-%m-%d")}
        REFS.mkdir(exist_ok=True)
        f.write_text(json.dumps(idx, ensure_ascii=False, indent=1))
    out = [{"id": name.rsplit(".", 1)[0], "path": REFS / name, "sample": game == "onepiece"} for name in idx[key]["files"] if (REFS / name).exists()]
    return out, None if out else "no_picture"


# ---------------------------------------------------------------- 正面：照片和官方圖比

HOLO_RATIO = 2.5      # 小尺度的顏色起伏是參考圖的 2.5 倍以上……
HOLO_MIN = 1.5        # ……而且超過 1.5（Lab a*b*）= 閃膜或反光顆粒：參考圖裡沒有這些花紋，這裡判不了


def _aligned(rgb, loc, idn=None):
    """照片對到它的參考（背面模型或官方圖）。回傳 (認卡結果, 參考, 對齊) ；沒有參考或對不上時後兩個是 None。"""
    c = _memo(rgb, loc)
    idn = idn or identify(rgb, loc)
    if idn["face"] == "back":
        model = back_model()
        if model is not None and "align_back" not in c:
            c["align_back"] = _align(c["img"], model["target"])
        return idn, model, c.get("align_back")
    if idn["face"] == "front":
        official(rgb, loc, idn)                                # 只用對得上的官方圖（認卡時已經試過的就不重算）
    ref, al = c.get("official_ref", (None, None))
    return idn, ref, al


def _front_maps(img, ref, al):
    """正面照片和官方圖比（照片座標）。回傳 print_expected、holo（每 0.5 mm 一格的布林圖：閃膜／反光）、
    dlab（顏色 − 官方圖的顏色，曝光和白平衡先對齊，LAB_PPM）。"""
    m = _maps(img)
    b = m["block"]
    small = lambda a: cv2.resize(_to_photo_frame(a, al), m["ro"].shape[::-1], interpolation=cv2.INTER_AREA)
    chroma = _chroma_rough(img)
    foil = (chroma > HOLO_RATIO * small(ref["chroma"])) & (chroma > HOLO_MIN)                 # 彩虹紋
    spark = (m["ro"] > np.log2(HOLO_RATIO)) & (m["noise"] > HOLO_RATIO * small(ref["noise"]))  # 銀色閃點：比自己平滑的地方粗，官方圖又解釋不了
    holo = _rough_zone(np.where(foil | spark, 9.0, 0.0))
    f = int(round(WORK_PPM / LAB_PPM))
    lab = _blocks(cv2.cvtColor(img, cv2.COLOR_RGB2Lab), f)
    ok = ~cv2.resize(holo.astype(np.uint8), lab.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    dlab = lab - _colour_fit(_blocks(_to_photo_frame(ref["lab"], al), f), lab, ok)
    return {"print_expected": _to_photo_frame(ref["print_expected"], al), "holo": holo, "dlab": dlab, "block": b}


# ---------------------------------------------------------------- 大片變色

DISC_FIELD_MM = 6.0   # 光線造成的顏色差是大範圍、平滑的：先減掉 6 mm（高斯 σ）的平均
DISC_DE = 6.0         # 剩下的顏色差超過 6（Lab，亮度只算一半）才算
DISC_K = 5.0          # 而且超過整張卡典型差異的 5 倍
DISC_MIN_MM2 = 3.0    # 至少 3 mm²（更小的歸細尺度的偵測管）


def _discolour(dlab, skip, pe, loc, source, zone_of):
    """大片變色的候選。dlab = 顏色差（LAB_PPM）；skip = 不看的地方（反光、閃膜）；pe = 同樣大小的 print_expected。"""
    w = (~skip).astype(np.float32)
    s = DISC_FIELD_MM * LAB_PPM
    field = cv2.GaussianBlur(dlab * w[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)[..., None]
    res = cv2.GaussianBlur((dlab - field) * w[..., None], (0, 0), 0.5 * LAB_PPM)
    de = np.sqrt((0.5 * res[..., 0]) ** 2 + res[..., 1] ** 2 + res[..., 2] ** 2)
    level = 1.4826 * float(np.median(de[~skip])) if (~skip).any() else 1.0
    n, lb, st, _ = cv2.connectedComponentsWithStats(((de > max(DISC_DE, DISC_K * level)) & ~skip).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x0, y0, wd, ht, area_px = st[i]
        area = area_px / LAB_PPM ** 2
        m = lb[y0:y0 + ht, x0:x0 + wd] == i
        cx, cy = (x0 + wd / 2) / LAB_PPM, (y0 + ht / 2) / LAB_PPM
        depth, side = _depth(loc, cx, cy)
        if area < DISC_MIN_MM2 or depth < 1.0:
            continue
        val = float(de[y0:y0 + ht, x0:x0 + wd][m].mean())
        dL = float(res[y0:y0 + ht, x0:x0 + wd, 0][m].mean())
        out.append(_cand("discoloured area", x0 / LAB_PPM, (x0 + wd) / LAB_PPM, y0 / LAB_PPM, (y0 + ht) / LAB_PPM, area,
                         val / max(level, 0.5) * np.sqrt(area) / 10.0, float(pe[y0:y0 + ht, x0:x0 + wd][m].mean()), dL,
                         max(wd, ht) / LAB_PPM, min(wd, ht) / LAB_PPM,
                         "這一片的顏色和參考差 %.0f（Lab），是整張卡典型差異的 %.0f 倍，面積 %.0f mm²" % (val, val / max(level, 0.5), area),
                         source, side, zone_of(cx, cy, depth)))
    return out


# ---------------------------------------------------------------- 給其他模組用的兩個入口

EXPECT_ON = True      # 2026-12-19 打開：damage._fine_blobs 已改成讀「整塊像素的平均」（原本只讀中心點，商標、漩渦這種連成一片的印刷會漏掉）。
                      # 五張真實照片實測卡面假傷：關著 1/0/0/0/0，只讀中心點 1/2/1/9/7（含 53.7 × 20 mm 的假刮痕），整塊平均 0/0/0/0/0；
                      # 邊框和角的候選數三種都一樣（sylveon_back 7+5、back_landscape 12+18）


def print_expectation(rgb, loc, ppm, face=None):
    """「這裡本來就該有印刷」的程度圖：float32，0–1，大小和 card.rectify(rgb, loc, ppm)[0] 一樣；沒有參考可用（或 EXPECT_ON 關著）時回傳 None。

    背面用背面模型，認得出來的正面用官方圖。1 = 正常的印刷在這裡本來就會和周圍差很多（文字、線條、圖案的邊），
    0 = 參考在這裡是平的（單色、漸層）。已經往外擴 0.15 mm 容忍對齊誤差。
    face："back" | "front" | None（None = 自己判斷）。
    """
    if not EXPECT_ON:
        return None
    idn = identify(rgb, loc)
    if face in ("back", "front") and idn["face"] != face:
        return None                                            # 說是背面卻對不上模型（或反過來）：沒有可用的參考
    idn, ref, al = _aligned(rgb, loc, idn)
    if ref is None or al is None:
        return None
    eff = min(float(ppm), loc["px_per_mm"])                    # card.rectify 不會放大
    return np.clip(_warp(ref["print_expected"], al["to_target"], ppm_out=eff, ppm_in=WORK_PPM, size=_size(eff), local=al["local"]), 0, 1)


INK_PLAIN_MM = 2.0    # 和 damage.PLAIN_MM 一樣：邊框本來的顏色 = 2 mm 見方的中位數


def print_ink(rgb, loc, ppm, face=None):
    """第 19 輪：官方圖上的墨，給邊框用（damage._border_ink）：和邊框本來的顏色差多少（L*，負 = 比較暗），大小和 print_expectation 一樣；
    只有正面、對得上官方圖才有，其他回傳 None（背面模型是好幾張卡的統計，不是一張看得清楚字的圖）。
    官方圖自己的外緣（圓角外面是黑的）不是墨：離它的外緣一個「周圍」窗（MED_MM）以內的不算。"""
    if not EXPECT_ON or face == "back" or identify(rgb, loc)["face"] != "front":
        return None
    _, ref, al = _aligned(rgb, loc)
    if ref is None or al is None:
        return None
    w, h = _size()
    q = int(round(card.CORNER_R_MM * WORK_PPM))
    yy, xx = np.mgrid[:h, :w]
    dx, dy = np.maximum(np.maximum(q - xx, xx - (w - 1 - q)), 0), np.maximum(np.maximum(q - yy, yy - (h - 1 - q)), 0)
    L = ref["L"]
    off = L - cv2.medianBlur(np.clip(L * 2.55, 0, 255).astype(np.uint8), int(round(INK_PLAIN_MM * WORK_PPM)) | 1) / 2.55
    off = cv2.GaussianBlur(off, (0, 0), 0.05 * WORK_PPM) * (np.hypot(dx, dy) < q - MED_MM * WORK_PPM)
    eff = min(float(ppm), loc["px_per_mm"])
    return _warp(off.astype(np.float32), al["to_target"], ppm_out=eff, ppm_in=WORK_PPM, size=_size(eff), local=al["local"])


def _mark_glare(cands, mask_b, b):
    for c in cands:
        j, i = int(c["x_mm"] * WORK_PPM / b), int(c["y_mm"] * WORK_PPM / b)
        c["glare"] = bool(mask_b[min(max(i, 0), mask_b.shape[0] - 1), min(max(j, 0), mask_b.shape[1] - 1)])
    return cands


GAME_ZH = {"pokemon-en": "英文寶可夢卡", "pokemon-ja": "日文寶可夢卡", "onepiece": "海賊王卡", "ja": "這張日文卡"}
# 第 13 輪 R13-5：不是英文寶可夢的卡背（認得出來的，和放在背面那一格、認不出來的：scan.analyse_face）
BACK_NO_REF_TEXT = "這種卡背還沒有比對用的基準：外框、四個角、四邊和掃光照常檢查；花紋裡面很淡的磨損和變色沒有比對"


def compare(rgb, loc, ppm=None):
    """把照片和它的參考比（背面 = 背面模型，正面 = 官方圖），找只有靠參考才找得到的東西。

    回傳 {"face", "card": identify 的結果, "reference": {"source", "url", "size", ...} 或 None, "align": 對齊資訊或 None,
          "candidates": [...], "unjudged": [反光區裡的候選，不進排名], "zones": [{"kind": "glare" | "rough" | "holo", "text", x_mm…}],
          "maps": {"diff", "print_expected", "glare"}, "notes": [給人看的說明]}。
    candidates 和 damage.detect 同一種格式（id、x_mm、y_mm、w_mm、h_mm、zone、where、kind、class、class_text、anomaly_strength、
    print_expected、score = strength、area_mm2、size_mm、width_mm、contrast、glare、confidence、source），多一個 why；分數高的在前。
      背面：殘差超出模型範圍的小點和線（source = "back-model"）、比模型粗糙但不是反光的區域（kind = "rough patch"）、大片變色。
      正面：大片變色（source = "reference"）。細小的傷痕由 damage.detect 配合 print_expectation() 去找，這裡不重複。
    maps（卡片座標，ppm 預設 WORK_PPM，大小和 card.rectify 一樣）：diff = 和參考差多少（背面是 L* 殘差超出範圍的量，正面是顏色差 ΔE）；
      glare = 判不了的地方（反光、閃膜）。
    沒有「印刷不見了／字被磨掉」這一項：試過（照片的細節有多少比例跟著官方圖走），Sylveon 被磨掉的 retreat 是 0.33、weakness 0.57，
    但完好的小字（版權 0.57、繪師 0.60、編號 0.30）一樣低，分不開，所以拿掉了。
    """
    idn = identify(rgb, loc)
    out = {"face": idn["face"], "card": idn, "reference": None, "align": None, "candidates": [], "unjudged": [], "zones": [],
           "maps": {}, "notes": []}
    idn, ref, al = _aligned(rgb, loc, idn)
    if ref is None or al is None:
        got = _memo(rgb, loc).get("official") or {}
        out["notes"].append(BACK_NO_REF_TEXT if idn["face"] == "back" and idn.get("back_design") in ("onepiece", "pokemon-ja") else
                            "沒有可以比的參考：" + (("還沒有背面模型" if ref is None else "印刷對不上參考（反光或陰影太多）") if idn["face"] == "back" else
                                             ("%s的官方圖只拿來量置中，不拿來比傷痕" if idn["game"] in LIMITLESS else "%s沒有官方圖可以查") % GAME_ZH[idn["game"]] if other_game(idn) else
                                             "看不出是哪一種卡，所以沒有拿卡名和編號去查英文寶可夢的資料庫" if idn["face"] == "front" and idn.get("game", "") is None and idn.get("number") else
                                             "對不上編號 %s 的官方圖，編號可能讀錯了" % got["number"] if got.get("misread") else
                                             "認不出是哪一張卡，或這張卡沒有官方圖"))
        return out
    img = _memo(rgb, loc)["img"]
    out["align"] = {k: al[k] for k in ("residual_mm", "patches", "inliers", "ncc", "turned", "shift_mm")}
    up = lambda a: cv2.resize(a.astype(np.float32), _size(), interpolation=cv2.INTER_NEAREST)
    if idn["face"] == "back":
        meta = ref["meta"]
        out["reference"] = {"source": "back-model", "url": None, "size": list(_size()), "cards": meta["cards"], "samples": len(meta["samples"])}
        fr = ref["frame_mm"]

        def zone_of(x, y, depth):
            tx, ty = _poly(al["to_target"], x, y)
            inside = fr[0] + 0.3 < tx < fr[2] - 0.3 and fr[1] + 0.3 < ty < fr[3] - 0.3
            return "surface" if inside else "edge" if depth < 0.8 else "border"
        bm = _back_maps(img, ref, al)
        b = bm["block"]
        zones, glare = _zones(bm["rough"], bm["dlab"][..., 0], b, loc)
        cands = _blob_candidates(bm["z"], bm["diff"], bm["print_expected"], loc, zone_of, "back-model", "和背面模型比，")
        for q in zones:
            if q["kind"] == "rough" and q["roughness"] >= ROUGH_CANDIDATE:
                d, side = _depth(loc, q["x_mm"], q["y_mm"])
                cands.append(_cand("rough patch", q["x_mm"] - q["w_mm"] / 2, q["x_mm"] + q["w_mm"] / 2, q["y_mm"] - q["h_mm"] / 2,
                                   q["y_mm"] + q["h_mm"] / 2, q["area_mm2"], np.log2(q["roughness"]) * np.sqrt(q["area_mm2"]), 0.0, q["brighter_L"],
                                   max(q["w_mm"], q["h_mm"]), min(q["w_mm"], q["h_mm"]),
                                   "這一片的表面比正常的背面粗 %.1f 倍，面積 %.0f mm²；沒有變亮，所以不像反光" % (q["roughness"], q["area_mm2"]),
                                   "back-model", side, zone_of(q["x_mm"], q["y_mm"], d)))
        skip = cv2.resize(glare.astype(np.uint8), bm["dlab"].shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        pe_small = cv2.resize(bm["print_expected"], bm["dlab"].shape[1::-1], interpolation=cv2.INTER_AREA)
        cands += _discolour(bm["dlab"], skip, pe_small, loc, "back-model", zone_of)
        diff, pe = bm["d"], bm["print_expected"]
        if meta["cards"] < 5:
            out["notes"].append("背面模型目前只有 %d 張不同的卡（%d 張照片）：這幾張卡自己的傷和反光還會混在模型裡，和模型比的結果可信度低；"
                                "掃到 5 張以上不同的卡才開始可靠" % (meta["cards"], len(meta["samples"])))
    else:
        e = ref["entry"]
        out["reference"] = {"source": e["source"], "url": e["url"], "size": e["size"], "id": e["id"], "file": e["file"]}   # 只有檔名：整條路徑會跟著結果送到手機（第 16 輪）
        zone_of = lambda x, y, depth: "edge" if depth < 0.8 else "surface"
        fm = _front_maps(img, ref, al)
        b, pe = fm["block"], fm["print_expected"]
        zones, glare = _zones(np.where(fm["holo"], 9.0, 0.0), np.full(fm["dlab"].shape[:2], 99.0, np.float32), b, loc)
        for q in zones:
            q.update(kind="holo", text="閃膜或反光區，官方圖裡沒有這些花紋，這裡判不了")
            q.pop("roughness"), q.pop("brighter_L")
        skip = cv2.resize(glare.astype(np.uint8), fm["dlab"].shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        cands = _discolour(fm["dlab"], skip, cv2.resize(pe, fm["dlab"].shape[1::-1], interpolation=cv2.INTER_AREA), loc, "reference", zone_of)
        diff = cv2.resize(np.linalg.norm(fm["dlab"], axis=2), _size(), interpolation=cv2.INTER_LINEAR)
        out["notes"].append("官方圖只有 %d × %d 像素（約 %.1f px/mm），比 0.1 mm 細的東西它沒有；閃膜的花紋它也沒有" % (
            e["size"][0], e["size"][1], e["size"][0] / CARD_W_MM))
    _mark_glare(cands, glare, b)
    cands.sort(key=lambda c: -c["score"])
    cands = [c for c in cands if c["score"] >= SCORE_MIN]
    out["candidates"] = [c for c in cands if not c["glare"]][:MAX_CANDIDATES]
    out["unjudged"] = [c for c in cands if c["glare"]][:MAX_CANDIDATES]
    out["zones"] = zones                                    # 反光／閃膜區不另外寫一句面積（第 7e 輪 P-4）：判不了的地方頁面只講一個數字（damage 的遮罩
                                                            # glare_percent；參考比對信得過時它的反光區已經合進去，信不過時根本沒有用到）
    eff = min(float(ppm or WORK_PPM), loc["px_per_mm"])
    fit = lambda a: cv2.resize(a, _size(eff), interpolation=cv2.INTER_LINEAR) if eff != WORK_PPM else a
    glare_full = np.zeros(_size()[::-1], np.float32)
    g = cv2.resize(glare.astype(np.float32), (glare.shape[1] * b, glare.shape[0] * b), interpolation=cv2.INTER_NEAREST)
    glare_full[:g.shape[0], :g.shape[1]] = g
    out["maps"] = {"diff": fit(diff.astype(np.float32)), "print_expected": fit(pe), "glare": fit(glare_full) > 0.5}
    return out
