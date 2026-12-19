"""照片品質檢查：這張照片量出來的數字可不可信。

fail = 不量（量了也不準）。warn = 照量，但要提醒。confidence = 整體可信度「高 / 中 / 低」，原因在 confidence_reasons。
每個門檻旁邊寫的是量到的依據：合成照片模擬的結果在 out/build/locate/sim_*.json，
「置中誤差」= 量到的左右（或上下）比和真值差幾個百分點，目標是 0.5 以內。
"""
import numpy as np
from scipy.ndimage import map_coordinates

from .card import CARD_H_MM, CARD_W_MM, REFINE_MM, SIDES, to_image

MIN_PX_PER_MM = 20.0      # 低於 20 不量：模擬 18 px/mm 時置中誤差最大 0.53（24 張有 1 張超過 0.5），20 時最大 0.47
LOW_PX_PER_MM = 30.0      # 20–30 照量，可信度「中」：置中誤差最大 0.33–0.47；30 以上最大 0.23（原本 30 以下直接不量）
GOOD_PX_PER_MM = 45.0     # 30–45 只提醒，不降可信度：置中誤差最大 0.23，和 45 的 0.15 差不多
MAX_EDGE_WIDTH_MM = 0.30  # 外緣模糊寬度超過 0.30 不量：模擬 0.30–0.40 時置中誤差最大 0.53；0.30 以下最大 0.33（原本 0.20）
LOW_EDGE_WIDTH_MM = 0.20  # 0.20–0.30 照量，可信度「低」：置中還準，但 0.05 mm 的淡刮痕只剩 15% 抓得到（模糊可行性測試）
WARN_EDGE_WIDTH_MM = 0.12  # 0.12–0.20 可信度「中」：0.02–0.05 mm 的淡刮痕偵測率掉到 10% 以下（模糊可行性測試）
MAX_EDGE_RMS_MM = 0.04    # 外緣點離擬合曲線的殘差超過 0.04 mm 就提醒（原本寫死 1.5 px：30–40 px/mm 時是 0.04–0.05 mm，和解析度無關才對）
MIN_SILHOUETTE = 0.93     # 抓到的外框面積 ÷ 卡片剪影（前景遮罩）的面積低於 0.93 不量：5 張真實照片各種裁切、陰影共 54 次，
                          # 外緣抓對的 47 次是 0.977–1.039，抓到印刷框的 7 次是 0.792–0.849（卡片離照片邊緣 0.5–1.0 mm 時）
BOW_TILT_PP = 0.13        # 卡片彎曲又歪著拍：置中多出來的誤差約 0.13 × 彎曲 mm × 傾斜度 個百分點
                          # （合成照片：彎 0.70 mm、歪 15 度差 1.28；彎 0.96 mm、歪 15 度差 1.76，都是 0.12）
LOW_BOW_TILT_PP = 0.5     # 這個誤差超過 0.5 個百分點（置中的目標精度）可信度就是「低」
MAX_PERSPECTIVE = 1.08    # 舊的對邊長度比門檻：現在改看 tilt_deg，這個數字只留給 out/feasibility 的舊腳本
MAX_TILT_DEG = 20.0       # 手機歪超過 20 度不量：模擬平的卡片到 25 度置中誤差最大 0.39，27.5 度出現 0.55；留 5 度餘量
WARN_TILT_DEG = 10.0      # 10–20 度可信度「中」：10 度以內置中誤差最大 0.21，12.5–25 度最大 0.39
MIN_MARGIN_MM = REFINE_MM[0]  # 卡片外面要拍到 1.5 mm 的背景（第一輪搜尋半徑）：模擬整條邊離畫面邊緣 ≤ 0.75 mm 時
                              # 外緣會落到印刷框上（誤差 4–6 mm），1.0–1.25 mm 有 1/4 找不到卡片，1.5 mm 以上 72 張錯 1 張
MIN_EDGE_DE = 5.0         # 卡片邊緣和背景的色差（Lab ΔE）低於 5 可信度「低」：模擬 ΔE 4.2–4.4 時置中誤差到 0.52
WARN_EDGE_DE = 8.0        # 5–8 可信度「中」：模擬 ΔE 5.7–6.8 時外緣角點誤差到 0.10 mm（ΔE 9 以上 ≤ 0.045 mm）
MAX_CLIPPED = 0.01        # 過曝像素比例
_ZH = {"top": "上", "right": "右", "bottom": "下", "left": "左"}


def _margin_mm(loc, w, h):
    """卡片四邊離畫面邊緣多遠（mm）。每邊取第 90 百分位（擬合只需要一成的位置有完整的搜尋範圍），再取四邊最小。"""
    c = loc["corners"]
    t = np.linspace(0, 1, 50)[:, None]
    out = []
    for i in range(4):
        p = c[i] + t * (c[(i + 1) % 4] - c[i])
        d = np.minimum(np.minimum(p[:, 0], w - 1 - p[:, 0]), np.minimum(p[:, 1], h - 1 - p[:, 1]))
        out.append(np.percentile(d, 90))
    return float(min(out) / loc["px_per_mm"])


def check(rgb, loc):
    """回傳 {"pass", "fail", "warn", "metrics", "confidence", "confidence_reasons"}。

    pass = fail 是空的。confidence："低" = 有 fail 或有「低」的原因；"中" = 有「中」的原因；其他是 "高"。
    confidence_reasons = 讓可信度不是「高」的原因（文字），最嚴重的在前。
    """
    fail, warn, low, mid = [], [], [], []
    ppm = loc["px_per_mm"]
    e = loc["edges"]
    edge_w = float(np.median([s["edge_width_px"] for s in e.values()])) / ppm
    rms = max(s["rms_px"] for s in e.values())
    side = min(SIDES, key=lambda s: e[s]["contrast"])       # 和背景最難分的那一邊
    contrast = e[side]["contrast"]
    t, r, b, l = loc["side_px"]
    persp = max(t / b, b / t, l / r, r / l)
    tilt = loc["tilt_deg"]

    x, y = np.meshgrid(np.linspace(2, CARD_W_MM - 2, 120), np.linspace(2, CARD_H_MM - 2, 170))
    xi, yi = to_image(loc["Hinv"], x, y)
    vals = np.stack([map_coordinates(rgb[..., c], [yi, xi], order=0) for c in range(3)], -1)
    clipped = float((vals.max(-1) >= 0.995).mean())

    h, w = rgb.shape[:2]
    c = loc["corners"]
    margin = _margin_mm(loc, w, h)
    if c.min() < 0 or c[:, 0].max() > w - 1 or c[:, 1].max() > h - 1:
        fail.append("卡片超出畫面")
    elif margin < MIN_MARGIN_MM:
        fail.append(f"卡片太靠近畫面邊緣（只剩 {margin:.1f} mm）：卡片外面至少要拍到 {MIN_MARGIN_MM:.1f} mm 的背景")
    if ppm < MIN_PX_PER_MM:
        fail.append(f"解析度不夠（{ppm:.0f} px/mm）：照片可能被壓縮，或卡片在畫面中太小")
    elif ppm < LOW_PX_PER_MM:
        mid.append(f"解析度偏低（{ppm:.0f} px/mm）：置中還量得準（誤差約 0.5 個百分點以內），0.1 mm 以下的小傷痕看不清楚")
    elif ppm < GOOD_PX_PER_MM:
        warn.append(f"解析度偏低（{ppm:.0f} px/mm）：建議用 48MP 模式，卡片佔畫面約 70%")
    if edge_w > MAX_EDGE_WIDTH_MM:
        fail.append(f"照片模糊（邊緣寬 {edge_w:.3f} mm）")
    elif edge_w > LOW_EDGE_WIDTH_MM:
        low.append(f"照片模糊（邊緣寬 {edge_w:.3f} mm）：置中還量得出來，小傷痕看不到")
    elif edge_w > WARN_EDGE_WIDTH_MM:
        mid.append(f"照片有點模糊（邊緣寬 {edge_w:.3f} mm）")
    if rms > MAX_EDGE_RMS_MM * ppm:
        warn.append(f"卡片邊緣不平整（殘差 {rms / ppm:.3f} mm）：邊緣磨損、陰影或反光")
    ratio = loc.get("silhouette_ratio")
    if ratio is not None and ratio < MIN_SILHOUETTE:
        fail.append(f"抓到的外框比卡片的輪廓小 {1 - ratio:.0%}：抓到的可能是裡面的印刷框，不是卡片外緣"
                    "（卡片太靠近照片邊緣，或背景和卡片邊框幾乎同色）。量出來的置中不能用")
    bow_tilt = BOW_TILT_PP * max(abs(v) for v in loc["bow_mm"].values()) * tilt
    if bow_tilt > LOW_BOW_TILT_PP:
        low.append(f"卡片彎了 {max(abs(v) for v in loc['bow_mm'].values()):.1f} mm、手機又歪了 {tilt:.0f} 度："
                   f"置中可能再差 {bow_tilt:.1f} 個百分點（已經算進誤差範圍）。把手機拿正再拍一張會準很多")
    guess = "" if loc["f35_from_exif"] else f"；照片沒有焦距資料，用 {loc['f35']:.0f} mm 估算"
    if tilt > MAX_TILT_DEG:
        fail.append(f"手機歪了 {tilt:.0f} 度，超過 {MAX_TILT_DEG:.0f} 度量不準{guess}")
    elif tilt > WARN_TILT_DEG:
        mid.append(f"手機歪了 {tilt:.0f} 度：超過 {WARN_TILT_DEG:.0f} 度誤差會變大{guess}")
    if contrast < MIN_EDGE_DE:
        low.append(f"{_ZH[side]}邊和背景的顏色幾乎一樣（色差 {contrast:.1f}）：卡片邊緣可能抓錯")
    elif contrast < WARN_EDGE_DE:
        mid.append(f"{_ZH[side]}邊和背景的顏色很接近（色差 {contrast:.1f}）")
    if clipped > MAX_CLIPPED:
        warn.append(f"卡面有過曝或反光（{clipped:.1%}）")
    for note in loc["warnings"]:                            # 定位自己發現的問題
        {"low": low, "mid": mid}.get(note["level"], []).append(note["text"])

    return {"pass": not fail, "fail": fail, "warn": low + mid + warn,
            "confidence": "低" if fail or low else "中" if mid else "高",
            "confidence_reasons": fail + low + mid,
            "metrics": {"px_per_mm": ppm, "edge_width_mm": edge_w, "edge_rms_px": rms,
                        "perspective": persp, "tilt_deg": tilt, "margin_mm": margin,
                        "contrast": contrast, "clipped": clipped, "silhouette_ratio": ratio, "bow_tilt_pp": bow_tilt}}
