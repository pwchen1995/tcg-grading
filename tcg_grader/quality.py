"""照片品質檢查：這張照片量出來的數字可不可信。

fail = 不量（量了也不準）。warn = 照量，但要提醒。confidence = 整體可信度「高 / 中 / 低」，原因在 confidence_reasons。
每個門檻旁邊寫的是量到的依據：合成照片模擬的結果在 out/build/locate/sim_*.json，
「置中誤差」= 量到的左右（或上下）比和真值差幾個百分點，目標是 0.5 以內。
"""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .card import CARD_H_MM, CARD_W_MM, REFINE_MM, SIDES, rectify, to_image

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
FULL_RES_MP = 40.0        # 照片 40 MP 以上 = 已經是 48MP 模式（iPhone 48MP 是 6048 × 8064 = 48.8 MP；12MP 模式是 12.2 MP）
GOOD_FILL = 0.6           # 卡片短邊佔照片短邊 60% 以上 = 已經拍得夠近（README 建議卡片佔畫面約 70%）
# 卡面裡面的清晰度（外緣寬度量不出來的糊）：轉正後、離外緣 3 mm 以內不看，找對比強的印刷邊緣（±0.5 mm 內亮暗差 ≥ 0.25，灰階 0–1），
# 每個邊緣「亮暗差 ÷ 最大斜率」= 由暗轉亮要走多遠（mm；高斯模糊時約等於 10–90% 的寬度 = 2.5σ）。
# 印刷的文字、框線本身是銳利的，所以「最銳利的那 5 mm 長的邊緣」量到的寬度就是照片的模糊；分橫、直兩個方向各算（手震只糊一個方向），取糊的那一個。
# 用每張卡自己最銳利的邊緣，不是平均的紋理量：卡面花紋多寡不影響（插圖裡柔和的漸層不會被算到）。
# 解析度：像素本身讓量到的寬度至少有 PIXEL_FLOOR_PX 個像素，先扣掉（平方相減）再比，留下的是鏡頭和對焦造成的模糊（mm）。
# 實測（out/build/wf5/verdict/sharpness.txt，13 張真實照片）：清楚的 11 張扣掉像素以後 0.041–0.088 mm（沒扣是 0.081–0.126；
# 21 px/mm 的 UMB2 兩面扣完 0.066、0.070），對不到焦的 APP 兩張 0.199、0.207 mm（它們的外緣寬度只有 0.120、0.139，外緣量不出這種糊）。
MAX_PRINT_EDGE_MM = 0.15  # 門檻取兩群中間：清楚的最多 0.088（差 1.7 倍）、APP 最少 0.199（差 1.3 倍）。在 OLD 背面上加已知的高斯模糊，
                          # σ 約 0.07 mm 時越過 0.15（sharp_sweep.txt）。超過 = 照片糊了：0.2–0.3 mm 寬的磨白邊界被抹掉，傷痕不檢查（置中照量）
PIXEL_FLOOR_PX = 2.2      # 同一張 OLD 背面縮成 40、30、20 px/mm 量到（沒扣）0.081、0.095、0.123 mm，扣掉 2.2 px 以後是 0.059、0.060、0.054：
                          # 解析度不同，扣完幾乎一樣（sharp_sweep.txt）
SHARP_PPM = 40.0          # 最多用 40 px/mm 量（真實照片都在 40 左右以下；合成的 60 px/mm 照片不用多花記憶體）
SHARP_INSET_MM = 3.0
SHARP_STEP = 0.25         # 灰階 0–1 的亮暗差（±0.5 mm 內的最大減最小）
SHARP_LEN_MM = 5.0        # 取「最銳利的 5 mm 長」的那一點（每個方向）
SHARP_MIN_LEN_MM = 40.0   # 一個方向的強邊緣不到 40 mm 長：沒有東西可以判斷清不清楚，量不出來（不擋，只提醒）。
                          # 13 張真實照片每個方向都有 300 mm 以上；沒有細印刷的合成卡片（測試用）只有 0–25 mm。
                          # 照片越糊，強邊緣越少：OLD 背面加 σ 0.12 mm 的模糊剩 78 mm（照樣量得到、判成糊了），
                          # 加到 σ 0.15 mm 剩 52 mm，那時連卡片外緣都找不到了（sharp_sweep2.txt）
_ZH = {"top": "上", "right": "右", "bottom": "下", "left": "左"}
# 評級盒（slab.geometry 說卡片在盒子裡）：門檻不變，只是說法不同。第一張評級卡（out/scans/20261219-224913-9be7）整個盒子拍進來，
# 卡片只佔畫面寬的 21%、20 px/mm：置中量得出來，但塑膠上的灰塵、刮痕和卡片上 0.1–0.3 mm 的痕跡分不開（out/lab/slab）
SLAB_RES_TIP = "卡片在評級盒裡，整個盒子都拍進來時卡片只佔畫面一小塊。拍近一點，讓卡片（不是盒子）佔滿畫面；標籤可以另外拍一張"
SLAB_NOTE = ("卡片在評級盒裡：塑膠上的灰塵、刮痕和反光會被當成卡上的痕跡，這一面找到的傷痕只能參考；"
             "置中照量（量的是隔著塑膠看到的卡片切邊）")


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


def print_edge(rgb, loc):
    """卡面裡面印刷邊緣的寬度：{"mm": 糊的那個方向扣掉像素以後（門檻比這個）, "raw_mm": 沒扣的, "x", "y": 兩個方向沒扣的 mm,
    "px": raw_mm 是幾個像素, "ppm": 量的解析度, "n": [橫, 直的強邊緣點數]}；強邊緣不夠量不出來時回傳 None。"""
    img, ppm = rectify(rgb, loc, min(SHARP_PPM, loc["px_per_mm"]), 0.0)
    m = int(round(SHARP_INSET_MM * ppm))
    g = cv2.cvtColor(np.ascontiguousarray(img[m:-m, m:-m]), cv2.COLOR_RGB2GRAY)
    del img
    g = cv2.GaussianBlur(g, (0, 0), 0.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    gm = np.hypot(gx, gy)
    r = max(2, int(round(0.5 * ppm)))
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    step = cv2.dilate(g, k) - cv2.erode(g, k)
    sel = (gm >= cv2.dilate(gm, np.ones((3, 3), np.uint8))) & (step >= SHARP_STEP) & (gm > 0)
    width = step / np.maximum(gm, 1e-6) / ppm
    out, n, k = {}, [], int(SHARP_LEN_MM * ppm)
    for name, d in (("x", np.abs(gx) > 2 * np.abs(gy)), ("y", np.abs(gy) > 2 * np.abs(gx))):
        w = width[sel & d]
        n.append(int(w.size))
        out[name] = float(np.partition(w, k)[k]) if w.size >= SHARP_MIN_LEN_MM * ppm else None
    if out["x"] is None or out["y"] is None:
        return None
    raw = max(out["x"], out["y"])
    return dict(out, raw_mm=raw, mm=float(np.sqrt(max(raw ** 2 - (PIXEL_FLOOR_PX / ppm) ** 2, 0.0))), px=raw * ppm, ppm=ppm, n=n)


APP_TARGET_PX_PER_MM = 35.0   # App 自己的門檻（ios/TCGGrader/LensPlan.swift targetPhotoPxPerMM）：舊版 App 的拍攝紀錄沒寫，就用這個


def resolution_advice(ppm, shape, app=None):
    """解析度不夠時怎麼拍：照片已經是 48MP 就不再叫人開 48MP，改說靠近（還要對得到焦）。
    app = App 拍的這一格（{"target": App 的門檻, "expected": 這顆鏡頭照 App 的拍法拿得到的 px/mm, "old": 舊版 App 拍的}）：伺服器看到的是 App 裁切過的照片，
    畫素和卡片佔畫面多少都量錯，不說 48MP、靠近、佔滿畫面；只說 App 裡做得到的那一件事（拿得到門檻 = 貼齊框再拍；拿不到 = 這支手機的上限）。"""
    if app:
        if app.get("old"):
            return "這是舊版 App 拍的：更新 App 再拍會更清楚"
        if app["expected"] >= app["target"]:
            return "照 App 的提示讓卡片貼齊框，提示不再說「太遠」時再按快門"
        return "這支手機用 App 拍最多約 %.0f px/mm（App 的目標是 %.0f）" % (app["expected"], app["target"])
    h, w = shape[:2]
    fill = CARD_W_MM * ppm / min(h, w)
    tips = []
    if h * w < FULL_RES_MP * 1e6:
        tips.append("相機開 48MP 模式")
    if fill < GOOD_FILL:
        tips.append("手機再靠近一點（還要對得到焦），讓卡片佔畫面約 70%%（現在約 %.0f%%）" % (100 * fill))
    if not tips:
        return "照片已經是 48MP、卡片也夠大：換一支主鏡頭解析度高的手機才會更清楚"
    return "建議" + "、".join(tips)


def small_outline(loc):
    """抓到的外框比卡片的輪廓（前景遮罩）小一圈：多半是裡面的印刷框。"""
    ratio = loc.get("silhouette_ratio")
    return ratio is not None and ratio < MIN_SILHOUETTE


def check(rgb, loc, app=None):
    """回傳 {"pass", "fail", "warn", "metrics", "confidence", "confidence_reasons"}。

    pass = fail 是空的。confidence："低" = 有 fail 或有「低」的原因；"中" = 有「中」的原因；其他是 "高"。
    confidence_reasons = 讓可信度不是「高」的原因（文字），最嚴重的在前。
    app = App 拍的照片的拍攝紀錄（見 resolution_advice）：到了 App 自己的門檻就不說解析度偏低；可信度的門檻不變。
    """
    fail, warn, low, mid = [], [], [], []
    ppm = loc["px_per_mm"]
    e = {s: x for s, x in loc["edges"].items() if not x.get("lost")} or loc["edges"]   # 照片裡找不到切邊的邊（printmatch）沒有東西可以量
    edge_w = float(np.median([s["edge_width_px"] for s in e.values()])) / ppm
    rms = max(s["rms_px"] for s in e.values())
    side = min((s for s in SIDES if s in e), key=lambda s: e[s]["contrast"])       # 和背景最難分的那一邊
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
    in_slab = bool((loc.get("slab") or {}).get("in_slab"))
    if ppm < MIN_PX_PER_MM:
        fail.append(f"解析度不夠（{ppm:.0f} px/mm）：" + (SLAB_RES_TIP if in_slab else "照片可能被壓縮，或卡片在畫面中太小"))
    elif ppm < LOW_PX_PER_MM:
        mid.append(f"解析度偏低（{ppm:.0f} px/mm）：置中還量得準（誤差約 0.5 個百分點以內），0.1 mm 以下的小傷痕看不清楚。"
                   + resolution_advice(ppm, rgb.shape, app))
    elif ppm < (app["target"] if app else GOOD_PX_PER_MM):
        warn.append(f"解析度偏低（{ppm:.0f} px/mm）：" + resolution_advice(ppm, rgb.shape, app))
    sharp = print_edge(rgb, loc)
    if edge_w > MAX_EDGE_WIDTH_MM:
        fail.append(f"照片模糊（卡片外緣糊掉約 {edge_w:.2f} mm）")
    elif sharp is None and edge_w > WARN_EDGE_WIDTH_MM:
        # 只有在卡面的清晰度量不出來時才拿外緣寬度當「清不清楚」：外緣量到的寬度也含切邊的斜面、磨損和陰影，
        # 清楚的 OLD／NEW 外緣是 0.12–0.15 mm（卡面印刷 0.04–0.09），對不到焦的 APP 外緣反而只有 0.12–0.14。量得到卡面時只用一種量法講糊
        (low if edge_w > LOW_EDGE_WIDTH_MM else mid).append(
            f"照片可能有點糊（卡片外緣糊掉約 {edge_w:.2f} mm，卡面上清楚的印刷太少，沒辦法用印刷確認）" +
            ("：置中還量得出來，小傷痕看不到" if edge_w > LOW_EDGE_WIDTH_MM else ""))
    # 卡面量不出來、外緣又超過 LOW_EDGE_WIDTH_MM：當成糊了（不能把量不出來當成清楚，傷痕不檢查）
    blurry = bool(sharp["mm"] > MAX_PRINT_EDGE_MM) if sharp else edge_w > LOW_EDGE_WIDTH_MM
    if sharp is None:
        warn.append("卡面上清楚的印刷邊緣太少，沒辦法確認照片清不清楚")
    if blurry:
        low.insert(0, (f"照片糊了（印刷的線糊掉約 {sharp['mm']:.2f} mm，清楚的照片是 0.04–0.09 mm）：" if sharp else
                       f"照片糊了（卡片外緣糊掉約 {edge_w:.2f} mm，卡面上清楚的印刷太少，沒辦法再確認）：")
                   + "0.2–0.3 mm 的磨白和小傷看不出來，這一面的傷痕沒有檢查。拿穩、等對好焦再拍")
    if rms > MAX_EDGE_RMS_MM * ppm:
        warn.append(f"卡片邊緣不平整（殘差 {rms / ppm:.3f} mm）：邊緣磨損、陰影或反光")
    ratio = loc.get("silhouette_ratio")
    if small_outline(loc):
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
    if e[side].get("lost"):
        pass                                                # 四邊都找不到：定位自己的提醒已經講了
    elif contrast < MIN_EDGE_DE:
        low.append(f"{_ZH[side]}邊和背景的顏色幾乎一樣（色差 {contrast:.1f}）：卡片邊緣可能抓錯")
    elif contrast < WARN_EDGE_DE:
        mid.append(f"{_ZH[side]}邊和背景的顏色很接近（色差 {contrast:.1f}）")
    if clipped > MAX_CLIPPED:
        warn.append(f"卡面有過曝或反光（{clipped:.1%}）")
    if in_slab:
        mid.append(SLAB_NOTE)
    for note in loc["warnings"]:                            # 定位自己發現的問題
        {"low": low, "mid": mid}.get(note["level"], []).append(note["text"])

    return {"pass": not fail, "fail": fail, "warn": low + mid + warn, "blurry": blurry,
            "confidence": "低" if fail or low else "中" if mid else "高",
            "confidence_reasons": fail + low + mid,
            "metrics": {"px_per_mm": ppm, "edge_width_mm": edge_w, "edge_rms_px": rms,
                        "perspective": persp, "tilt_deg": tilt, "margin_mm": margin,
                        "contrast": contrast, "clipped": clipped, "silhouette_ratio": ratio, "bow_tilt_pp": bow_tilt,
                        "print_edge_mm": sharp["mm"] if sharp else None, "print_edge": sharp}}
