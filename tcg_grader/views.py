"""細節檢視：把轉正後的卡片用不同方式顯示，讓人自己看傷痕。

這裡可以加強影像（量測不行）。每一種檢視都是從原圖取樣一次、不放大；輸出 uint8 RGB，
四周留 damage.MARGIN_MM 的邊，像素 (i, j) = 卡片座標 (j / ppm − 邊, i / ppm − 邊) mm。
"""
import cv2
import numpy as np

from . import card, damage

KINDS = ("original", "roughness", "deltaE", "tophat", "relief", "anomaly")
TOPHAT_GAIN = 12.0    # 細節圖：差 1 個 L* 顯示成 12 階灰（±10 L* 剛好用滿 0–255）
DE_FULL = 20.0        # 色差圖：ΔE 20 以上顯示成全白
DE_SIGMA_MM = 1.0     # 色差圖和周圍 1 mm（高斯 σ）的平均比
RELIEF_SIGMA_MM = 0.15  # 浮雕圖先抹掉 0.15 mm 以下的雜訊再打光
RELIEF_GAIN = 40.0    # 浮雕圖的坡度放大倍數
ROUGH_FULL = 4.0      # 粗糙度圖：比該有的雜訊粗 4 倍以上顯示成全紅（damage.GLARE_RATIO = 2.5 是反光門檻）
Z_FULL = 8.0          # 異常圖：±8 個標準差用滿顏色


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _heat(v):
    """0–1 → 黑、紅、黃、白。"""
    return cv2.cvtColor(cv2.applyColorMap(_u8(v * 255), cv2.COLORMAP_HOT), cv2.COLOR_BGR2RGB)


def render(rgb, loc, kind="original", px_per_mm=None):
    """回傳轉正卡片的 uint8 RGB 影像。kind：

    original   原圖（沒有任何處理）
    tophat     細節：亮度減掉周圍 0.6 mm 的中位數，灰 = 一樣，亮 = 比周圍亮（白點、白邊），暗 = 比周圍暗
    deltaE     色差：和周圍 1 mm 平均顏色差多少（不分亮暗），越亮差越多
    roughness  粗糙度：紋理比同亮度該有的雜訊粗幾倍；紅、黃的地方是反光顆粒或閃膜（那裡判不了）
    relief     浮雕：把亮度當成高度、從左上打光，壓痕和凹痕這種緩慢的明暗變化比較容易看到
    anomaly    異常：殘差 ÷ 當地雜訊，紅 = 比周圍亮、藍 = 比周圍暗（和偵測用的是同一張圖）
    """
    if kind not in KINDS:
        raise ValueError("kind 要是 %s 其中之一" % "、".join(KINDS))
    p = damage._prep(rgb, loc, px_per_mm)                    # 不會超過照片本身的解析度（不放大）
    ppm = p["ppm"]
    if kind == "original":
        return _u8(p["img"] * 255)
    if kind == "deltaE":
        mean = cv2.GaussianBlur(p["lab"], (0, 0), DE_SIGMA_MM * ppm)
        de = np.sqrt(((p["lab"] - mean) ** 2).sum(-1))
        return np.dstack([_u8(de / DE_FULL * 255)] * 3)
    if kind == "relief":
        L = cv2.GaussianBlur(p["L"], (0, 0), RELIEF_SIGMA_MM * ppm)
        slope = (cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)) / (8.0 * 1.414)
        return np.dstack([_u8(128 + RELIEF_GAIN * slope)] * 3)
    damage._residual(p)
    if kind == "tophat":
        return np.dstack([_u8(128 + TOPHAT_GAIN * p["r"])] * 3)
    if kind == "roughness":
        return _heat(np.clip((p["rough"] - 1) / (ROUGH_FULL - 1), 0, 1))
    z = np.clip(p["r"] / p["sigma"] / Z_FULL, -1, 1)
    grey = 128 * (1 - np.abs(z))
    return _u8(np.dstack([grey + 255 * np.maximum(z, 0), grey, grey + 255 * np.maximum(-z, 0)]))
