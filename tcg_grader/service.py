"""評分服務的判斷：賣場照片（小張、壓縮過）→ 謹慎的初步讀數。給 grade_service.py 用。

quick(data, card)  一張照片（bytes）→ 答案（dict，可以直接轉 JSON）；解不開的照片丟 Undecodable。
full(photos, card) 同一張卡的全部照片 → 答案；解不開的照片列在 skipped。

欄位和字的意思在對接資料夾的 INTERFACE.md（以最後一節為準），數字的根據在同一個資料夾的 POWER.md。
只在記憶體裡算：不寫檔、不連網、不印東西。照片上讀到的證書編號只當成「有沒有」用，不離開 _label()。
"""
import io
import json
import re

import cv2
import numpy as np
import objc
from PIL import Image, ImageOps

from . import card as card_mod
from . import centering, damage, quality, reference, rules, slab, vision
from .card import CARD_H_MM, CARD_W_MM

API = 1
COMMIT = "unknown"          # grade_service.py 開機時填

# ---- 讀檔（50、200 是統籌照記憶體的量測表選的，不是調出來的：48 MP 的 JPEG 最多吃 0.9 GB，110 MP 的 PNG 吃 2.2 GB）
MAX_PIXELS = 50e6
MIN_SIDE_PX = 200
MAX_SIDE_PX = 4000

# ---- 找卡片的關卡（out/build/svc/reports/measure_probes.json：第一批照片定的，換亂數再拍的照片驗過；卡主的 26 張照片縮成賣場大小）
TOUCH = 0.05                # 前景碰到畫面一邊：那一邊有 5% 以上被它蓋住
MIN_PIECE = 0.01            # 前景的一塊至少佔畫面 1%
MIN_AREA = 0.02             # 最大的一塊不到畫面 2%：沒有卡片
PIECE_RATIO = 0.6           # 第二大的卡片形狀有最大的 0.6 倍以上：好幾張卡（分開的兩張、四張 56/56；其他 1,236 張照片錯 2 張）
SMALL_PPM = 8.5             # 卡片形狀、不到 8.5 px/mm 又找不到外框：太小（7 px/mm 以下幾乎沒有對的外框）
PRINT_MM = 2.5              # 認得的卡背：印刷說的四個角離外框最多 2.5 mm（對的外框最多 1.98，n 361；錯的從 1.46 起，差 3 mm 以上的 23 個全部擋住）
FILL = (0.95, 1.05)         # 外框面積 ÷ 那一塊前景：對的外框 0.976–1.023（n 215）；旁邊黏著別張卡、手、盒子就不在這裡面

# ---- 置中（POWER.md 第 1 節：11 px/mm 以上，正面 95% 差 0.90 以內、背面 1.59 以內；8 到 11 大約 16 次有 1 次差 2 以上；不到 8 不能用）
CEN_OK_PPM, CEN_MIN_PPM = 11.0, 8.0
# 背面 6.0：算數的背面量到過最大的（合約「First live version」：單張的卡約 3.5 以內；「Since 2026-12-29」：緊的軟套、疊在別張卡上、外面多一圈素邊到 6，照樣可能算數）。
# ceiling 和 score 用同一個（第 19 輪 Q-047：以前 ceiling 減 2.0，讀到 78/22 說不可能 10 分，score 的範圍卻還到得了 75/25 以內）。
# 所以 low ≥ 50 就是寬邊 ≤ 69.0（一定在 PSA 10 的 75/25 以內），high ≥ 50 就是寬邊 ≤ 81.0，也就是 ceiling 10
ERR_PP = {"front": 1.0, "back": 6.0}
# 正面的置中一律不算數（合約第 3 節的表和第 8 節：ok false、outline_unsure，不動 ceiling）。卡主的真實照片（POWER.md 1b，2026-12-25）：
# 裝軟套的正面照下面的條件有 19 個算數、19 個都錯（3–9.5 個百分點），硬卡夾 1 個、錯 1 個：外框對到的是套子，不是卡片，單看照片分不出來。
# 拿四邊的寬度和卡片印的寬度比也擋不住（卡片在套子裡換個位置，有 2 個過得了、錯 20 和 26 個百分點）。等能證明外框是卡片的切邊才改成 True
FRONT_OK = False
MAX_ASPECT_ERR = 0.01       # 正面：寬高比差 1% 以內才算數（verify_service-evidence.json 表 4：和可信度、編號一起要求，684 張錯的外框從 28 個變 3 個）
# 切邊的模糊寬度（四邊的中位數，px）超過這條線 = 照片糊了或放大過。沒有放大、對得到焦的照片的 90% 點（probes/p3.py 的資料）：
# 9 px/mm 是 3.34 px（n 23）、13 px/mm 是 4.64 px（n 22）；中間內插，9 以下不往外推。同一批放大 3 倍的 102/123 超過、放大 2 倍的 56/130；
# 另一位工程師沒放大的照片 11、13、17 px/mm 有 7/68、13/142、29/148 超過（這幾張的置中會白白不算數）
# 13 以上（第 19 輪）：切邊本來就有 0.12 mm 的寬度，照片越大佔越多 px，和縮圖、壓縮的模糊平方相加；以前停在 4.64 px，原寸的清楚照片 30 張擋掉 14 張。
# 0.12 是 11 張卡 30 張照片縮成 15–30 px/mm 和原寸、清楚的 161 張的 90% 點（留一張卡再配：10 張卡 0.118–0.121，拿掉邊最寬的那張 0.087）。
# 清楚的被擋 39/161 → 16/161；放大 2 倍 68/159 → 47/159、3 倍 84/138 → 68/138，模糊 0.10 mm 的 124/143 → 117/143，0.15 mm 以上的 100 張照樣全擋。
# 多出來算數的背面差原寸讀數最多 3.1 個百分點（n 38），在 ERR_PP 以內
SOFT_PPM, SOFT_PX, SOFT_MM = (9.0, 13.0), (3.34, 4.64), 0.12

# ---- 白色的痕跡（measure_marks.json 表 11）：在畫上去的深磨損上挑的整數，沒有留一張卡驗過；字永遠是 unsure、不影響 ceiling，所以才能用
EDGE_MM = 1.0               # 外框離切邊 1.0 mm 以內
WHITE_DE = 10.0             # 比那一邊平常的邊框色平均白 10 個 Lab 單位以上
SEEN_MM = 1.0               # 兩張照片的痕跡中心差 1.0 mm 以內算同一個地方（真的磨白兩張都看到時，94–100% 在這個距離內）

CHECKS = ("corner_whitening", "edge_whitening", "surface")
COMPANIES = ("PSA", "BGS", "CGC", "TAG")
NEUTRAL = {"worst": 50.0, "best": 50.0, "worst_sigma": 0.0, "best_sigma": 0.0}      # 沒有判的那一面：不擋


class Undecodable(Exception):
    """這些 bytes 不是能用的照片。"""


def decode(data):
    """JPEG、PNG、WebP 的 bytes → float RGB（0–1，已照旋轉標記轉正、長邊最多 4000 px）。不行就丟 Undecodable。"""
    try:
        im = Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP"))
        ok = im.width * im.height <= MAX_PIXELS and min(im.size) >= MIN_SIDE_PX and not im.mode.startswith("I")   # I;16：16 位元灰階，轉 RGB 會變成全白
        u = np.asarray(ImageOps.exif_transpose(im).convert("RGB")) if ok else None
    except Exception:
        u = None
    if u is None:
        raise Undecodable
    s = MAX_SIDE_PX / max(u.shape[:2])
    if min(u.shape[:2]) * min(s, 1) < MIN_SIDE_PX:          # 又細又長的圖：縮小以後短邊只剩幾個像素
        raise Undecodable
    if s < 1:
        u = cv2.resize(u, (round(u.shape[1] * s), round(u.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return u.astype(np.float32) / 255


# ---------------------------------------------------------------- 一張照片

def _label(rgb):
    """整張照片上有沒有評級標籤的字。回傳 (看到了嗎, 標籤或 None)。證書編號也讀到才給標籤：賣家的字條（「PSA 10?」）會被讀成標籤
    （108 張有 37 張；要有編號剩 3 張）。編號只在這裡當成有沒有，不回傳。"""
    lines = [dict(text=t["text"], confidence=t["confidence"],
                  box=[t["box_mm"][0] / CARD_W_MM, t["box_mm"][1] / CARD_H_MM, t["box_mm"][2] / CARD_W_MM, t["box_mm"][3] / CARD_H_MM])
             for t in reference._ocr(rgb)]
    got = slab.parse_label(lines)
    if got is None:
        return False, None
    if not got["cert"]:
        return True, None
    num = got["grade"]
    num = int(num) if num is not None and num == int(num) else num
    return True, {"company": got["grader"] if got["grader"] in COMPANIES else "other",
                  "grade": str(num) if num is not None else "Authentic" if got["grade_text"] else None, "grade_num": num}


def _pieces(rgb):
    """前景遮罩分成幾塊，大的在前。area 佔畫面多少、fill 佔自己的外接矩形多少、aspect 短邊 ÷ 長邊、touch 碰到畫面幾邊、ppm 當成整張卡的話多少 px/mm。"""
    m = vision.detect(rgb)["mask"]
    if m is None:
        return []
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8))
    out = []
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA] / m.size
        if area < MIN_PIECE:
            continue
        c = lab == i
        a, b = cv2.minAreaRect(cv2.convexHull(cv2.findNonZero(c.astype(np.uint8))))[1]
        out.append({"area": area, "fill": st[i, cv2.CC_STAT_AREA] / max(a * b, 1), "aspect": min(a, b) / max(a, b, 1),
                    "touch": sum(e.mean() > TOUCH for e in (c[0], c[-1], c[:, 0], c[:, -1])),
                    "ppm": np.sqrt(area * rgb.shape[0] * rgb.shape[1] / (CARD_W_MM * CARD_H_MM))})
    return sorted(out, key=lambda p: -p["area"])


def _no_outline(p):
    """找不到外框時的理由。p = 最大的一塊前景（可以是 None）。"""
    if p is None or p["area"] < MIN_AREA:
        return "no_card"
    if p["touch"]:
        return "cut_off"
    if p["fill"] > 0.9 and 0.6 < p["aspect"] < 0.82:
        return "too_small" if p["ppm"] < SMALL_PPM else "unreadable"
    return "no_card"


def _print_off(rgb, loc):
    """認得的卡背（對得上背面模型）：印刷說的四個角離外框最遠多少 mm。別的卡背和正面回傳 None。"""
    al = reference._memo(rgb, loc).get("align_back")
    if al is None:
        return None
    q = np.array([[0, 0], [CARD_W_MM, 0], [CARD_W_MM, CARD_H_MM], [0, CARD_H_MM]])
    return float(np.linalg.norm(reference._poly(al["to_photo"], q[:, 0], q[:, 1]) - q, axis=1).max())


def _outside(rgb, loc):
    c, (h, w) = loc["corners"], rgb.shape[:2]
    return c.min() < 0 or c[:, 0].max() > w - 1 or c[:, 1].max() > h - 1


def _find(rgb):
    """(為什麼不行或 None, 轉正的照片, loc, identify 的結果, 印刷檢查的距離, 最大的前景碰到幾邊)。"""
    ps = _pieces(rgb)
    big = ps[0] if ps else None
    touch = big["touch"] if big else 0
    no = lambda why: (why, None, None, None, None, touch)
    cards = [p for p in ps if p["fill"] > 0.85 and 0.55 < p["aspect"] < 0.85]
    if len(cards) > 1 and cards[1]["area"] >= PIECE_RATIO * cards[0]["area"]:
        return no("several_cards")
    try:
        loc = card_mod.locate(rgb)
        if _outside(rgb, loc):
            return no("cut_off")
        idn = reference.identify(rgb, loc)
        if idn["upside_down"]:                              # 上下顛倒：照片轉 180 度，從頭找一次
            rgb = np.ascontiguousarray(rgb[::-1, ::-1])
            loc = card_mod.locate(rgb)
            idn = reference.identify(rgb, loc)
            if _outside(rgb, loc) or idn["upside_down"]:    # 轉了還說是倒的：不知道哪一邊是上面，左右、上下就不能說
                return no("unreadable")
    except ValueError:                                      # card.locate：找不到卡片
        return no(_no_outline(big))
    off = _print_off(rgb, loc)
    if idn["face"] is None or (off is not None and off > PRINT_MM):
        return no("unreadable")
    if touch and off is None:
        return no("cut_off")
    if big is None or not FILL[0] <= cv2.contourArea(loc["corners"].astype(np.float32)) / (big["area"] * rgb.shape[0] * rgb.shape[1]) <= FILL[1]:
        return no("unreadable")
    if idn["face"] == "front" and not (idn["number"] or idn["game"]):    # 卡片大小的印刷品：60 張有 25 張過得了前面的關，加這條剩 2 張
        return no("unreadable")
    return None, rgb, loc, idn, off, touch


def _marks(face, dmg, strip):
    """切邊旁邊的白色痕跡（一律 unsure）：(a) 角、邊上的磨白和小缺口；(b) 又寬又白、detect 用別的名字列出來的。"""
    zone, d = strip["zone"], strip["d"]
    side = {z: np.median(strip["ref"][zone == z], 0) for z in damage.SIDES}
    side.update({c: (side[a] + side[b]) / 2 for c, (a, b) in damage._CORNER_SIDES.items()})    # 角：兩邊的平均（整個角磨白時，角自己的顏色不能當平常）
    white = damage._whiteness(strip["lab"], np.stack([side[z] for z in zone]).astype(np.float32))
    x, y = strip["x"] + d[:, None] * strip["nx"], strip["y"] + d[:, None] * strip["ny"]
    out = []
    for c in dmg["candidates"] + dmg["stains"]:
        where, nick = c["where"], c["kind"] == "edge nick"
        if not (c["class"] == "damage" and c["kind"] in ("whitening", "edge nick") and c["zone"] in ("corner", "edge")):
            half = strip["step"] / 2                        # 半個像素：比一個像素小的框也取得到
            box = (np.abs(x - c["x_mm"]) <= c["w_mm"] / 2 + half) & (np.abs(y - c["y_mm"]) <= c["h_mm"] / 2 + half) & (d[:, None] >= 0)
            row, col = np.nonzero(box)
            if c["kind"] == "dark speck" or not len(row) or d[row[0]] > EDGE_MM or white[box].mean() < WHITE_DE:   # row 從淺到深：第一個離切邊最近
                continue
            where, nick = str(zone[col[0]]), False
        out.append({"face": face, "kind": "nick" if nick else "corner_whitening" if where in damage.CORNERS else "edge_whitening", "where": where,
                    "x_mm": round(float(np.clip(c["x_mm"], 0, CARD_W_MM)), 1), "y_mm": round(float(np.clip(c["y_mm"], 0, CARD_H_MM)), 1),
                    "size_mm": round(float(c["size_mm"]), 1), "sure": "unsure"})
    return out


def _blank(why):
    return {"centring": {"ok": False, "why": why}, **{k: {"ok": False, "why": why} for k in CHECKS}}


def _look(rgb):
    """一張照片的全部讀數。label_text：看到評級標籤的字（那時不找卡片，什麼都不判）。"""
    seen, label = _label(rgb)
    if seen:
        return {"found": True, "why": None, "label_text": True, "label": label, "face": "unknown", "holder": "graded" if label else "unknown",
                "px_per_mm": None, "sharp": None, "outline": None, "centring": None, "centring_why": "holder", "marks": [], "can_judge": _blank("holder")}
    why, rgb, loc, idn, off, touch = _find(rgb)
    if why:
        return {"found": False, "why": why, "label_text": False, "touch": touch}
    face, ppm = idn["face"], round(float(loc["px_per_mm"]), 1)
    soft = float(np.median([e["edge_width_px"] for e in loc["edges"].values()])) > np.hypot(np.interp(ppm, SOFT_PPM, SOFT_PX), SOFT_MM * max(ppm ** 2 - SOFT_PPM[1] ** 2, 0) ** 0.5)
    cen = centering.measure(rgb, loc, "back" if off is not None else None)       # 邊框總寬的範圍是英文寶可夢卡背的
    strip, framed = {}, idn["back_design"] != "pokemon-ja" and (face == "back" or cen["ok"])    # 日文卡背的金框慢慢變成藍色，沒有一條線可以量（scan.JA_CEN_TEXT）
    if face == "front" and idn["game"] == "onepiece":
        framed = False                                       # 海賊王的正面一律當成沒有印刷框（合約第 8 節：23 張有 12 張把圖案裡的細線量成邊框）
    dmg = damage.detect(rgb, loc, face, strip) if face == "back" or framed else None
    if face == "front" and framed:
        framed = not dmg["summary"]["full_art"]                                  # 滿版卡：量到的「框」是圖案裡的線
    can = _blank("resolution" if face == "back" or framed else "no_frame")
    reading, cen_why, judge = None, None, None
    if ppm < CEN_MIN_PPM:
        cen_why = "resolution"
    elif not framed:
        cen_why = "no_frame"
    elif not cen["ok"]:
        cen_why = "outline_unsure"
    else:
        # 背面：印刷對得上，而且 centering.measure 沒有提醒「邊框加起來不正常」（250 個算數的背面提醒 18 次：外框錯的 5 個、量錯的 1 個全部在裡面，另外 12 個是對的）
        # 正面：認得出是寶可夢（合約第 8 節）、外框的可信度和寬高比
        sure = off is not None and not cen["warnings"] if face == "back" else (
            FRONT_OK and (idn["game"] or "").startswith("pokemon") and loc["confidence"] != "低" and abs(loc["aspect_err"]) < MAX_ASPECT_ERR)
        judge = "resolution" if ppm < CEN_OK_PPM else "blur" if soft else None if sure else "outline_unsure"
        lr, tb = round(cen["left_pct"], 1), round(cen["top_pct"], 1)
        reading = {"lr": [lr, round(100 - lr, 1)], "tb": [tb, round(100 - tb, 1)], "err_pp": None if judge else ERR_PP[face], "method": "frame"}
    can["centring"] = {"ok": reading is not None and judge is None, "why": cen_why or judge}
    return {"found": True, "why": None, "label_text": False, "label": None, "face": face, "holder": "unknown", "px_per_mm": ppm,
            "sharp": not (soft or quality.check(rgb, loc)["blurry"]), "outline": "unchecked" if off is None else "checked",
            "centring": reading, "centring_why": cen_why, "can_judge": can, "name": idn["name"], "number": _real_slash(idn),
            "marks": _marks(face, dmg, strip) if (framed if face == "front" else idn["back_design"] != "unknown") else []}


def _real_slash(idn):
    """讀到的編號；「234/567」其實是一行「2341567」把 1 當成斜線（reference._parse_front）→ None：7 個連續數字可能是證書編號，拆開也不能給。"""
    a, cut, b = (idn["number"] or "").partition("/")
    return None if cut and any(re.search(r"%s[1Il|]%s" % (re.escape(a), re.escape(b)), t["text"]) for t in idn["text_lines"]) else idn["number"]


def _read(data):
    reference.ONLINE = False                                # 判斷的路上（damage.detect → reference.official）開著會拿卡名和編號去查
    try:
        with objc.autorelease_pool():                       # Vision 的東西每張照片放掉一次：服務一直開著，沒有別人會放
            return _look(decode(data))
    finally:
        reference._photo_cache.clear()                      # 裡面有轉正的照片和讀到的字：每張看完就丟


# ---------------------------------------------------------------- 上限、編號

def _ceiling(faces):
    """只看能算數的置中：比較偏的那一軸的寬邊減掉誤差，照 rules/centering.yaml 的 PSA 門檻。回傳 (上限或 None, 是哪一面哪一軸)。"""
    caps, table = [], rules.load()
    for f in faces:
        if f["can_judge"]["centring"]["ok"]:
            wide = {k: max(f["centring"][k]) for k in ("lr", "tb")}
            axis = max(wide, key=wide.get)
            v = dict(NEUTRAL, worst=wide[axis] - f["centring"]["err_pp"])
            both = {"front": NEUTRAL, "back": NEUTRAL, f["face"]: v}
            cap = int(rules.centering_caps(table, both["front"], both["back"])["PSA"]["grade"].strip("≤"))
            caps.append({"face": f["face"], "kind": "centring", "where": axis, "cap": cap})
    top = min((c["cap"] for c in caps), default=None)
    return top, [c for c in caps if c["cap"] == top and top < 10]


PARTS = ("back_centring", "front_centring", "corners", "edges", "surface")


def _score(faces):
    """比 ceiling 細的分數：窄邊佔的比例 × 2（50/50 是 100、75/25 是 50、100/0 是 0），加上誤差的範圍。只有算數的背面置中有；
    沒有判的一律 None、列在 not_checked，不給預設的數字。正面沒有量過誤差的範圍：FRONT_OK 打開也不給。痕跡永遠 unsure，不算進來。"""
    parts = dict.fromkeys(PARTS[:2])
    for f in faces:
        if f["face"] == "back" and f["can_judge"]["centring"]["ok"]:
            sides = {k: max(f["centring"][k]) for k in ("lr", "tb")}
            axis = max(sides, key=sides.get)                # 和 _ceiling 同一軸
            wide, at = float(sides[axis]), lambda w: round(2 * (100 - w), 1)
            err = ERR_PP["back"]
            parts["back_centring"] = {"value": at(wide), "low": at(min(wide + err, 100.0)), "high": at(max(wide - err, 50.0)),
                                      "wide": wide, "axis": axis, "err_pp": err}
    return {**{k: min((p[k] for p in parts.values() if p), default=None) for k in ("value", "low", "high")},
            "parts": parts, "not_checked": [k for k in PARTS if not parts.get(k)]}


_CODE = re.compile(r"^\s*[A-Za-z0-9]+\s+(?=\d)")        # 編號前面的系列代號：「MEP 110」的 MEP


def _same_number(read, sent, set_code=None):
    """讀到的和送來的編號是不是同一個。「/165」這種總數、前面的 0、大小寫、空白不算；只有一邊帶系列代號時比後面的數字；「OP13-012」整個比。
    set_code = 送來的系列（特典卡是印在卡上的代號「SVP」）：讀到的帶代號（「MEP 110」）、送來的編號沒帶時，代號也要一樣。"""
    a, b = (str(n).split("/")[0] for n in (read, sent))
    one_code = bool(_CODE.match(a)) != bool(_CODE.match(b))
    plain = lambda t: re.sub(r"[\W_]", "", str(t)).upper()
    if one_code and _CODE.match(a) and set_code and plain(_CODE.match(a).group()) != plain(set_code):
        return False
    return reference._same_number(a, b) or one_code and reference._same_number(_CODE.sub("", a), _CODE.sub("", b))


def _total(read, sent):
    """斜線後面的總數：照片上讀到了、送來的 number 也帶著（「050/195」）才比，前面的 0 不算。只比總數，不管前面的編號對不對。
    同名同號、只有總數不同的卡靠這個分（tcg-link 的 R-021）；matches_card 照舊不看總數。"""
    a, b = (re.search(r"/\s*([0-9]+)\s*$", str(n or "")) for n in (read, sent))     # 全形的數字不認：說沒得比，不說不一樣
    return "not_read" if not a or not b else "agrees" if a.group(1).lstrip("0") == b.group(1).lstrip("0") else "differs"


def _identity(front, card):
    clean = lambda t: None if not t or re.search(r"\d{7}", re.sub(r"[\W_]", "", t)) else t   # 連續 7 個數字（中間的空白、橫線、點不算）：可能是讀錯地方的證書編號，不給
    name, number, sent = clean(front.get("name")), clean(front.get("number")), (card or {}).get("number")
    return {"name": name, "number": number,
            "matches_card": _same_number(number, sent, card.get("set")) if number and sent not in (None, "") else None,
            "total": _total(number, sent)}


# ---------------------------------------------------------------- 兩種呼叫

def _head():
    return {"api": API, "grader_commit": COMMIT}


NOBODY = {"name": None, "number": None, "matches_card": None, "total": "not_read"}
QUICK = ("face", "holder", "px_per_mm", "sharp", "outline", "centring", "centring_why", "visible", "can_judge", "smallest_visible_mm",
         "ceiling", "ceiling_reasons", "score", "label", "worth_full", "worth_full_why", "identity")


def quick(data, card=None):
    r = _read(data)
    out = dict(_head(), found=r["found"], why=r["why"], **dict.fromkeys(QUICK))
    if r["found"]:
        ceiling, reasons = _ceiling([r])
        out.update({k: r[k] for k in QUICK if k in r}, visible=r["marks"], ceiling=ceiling, ceiling_reasons=reasons, score=_score([r]), identity=dict(NOBODY))
    poor = r["why"] in ("too_small", "unreadable") or (r.get("px_per_mm") or CEN_MIN_PPM) < CEN_MIN_PPM
    out["worth_full_why"] = "graded_holder" if out["label"] else "too_poor" if poor else None
    out["worth_full"] = out["worth_full_why"] is None
    return out


def _one_label(labels):
    """正面讀得到分數、背面常常只讀得到公司：合起來。兩張照片讀到不一樣的就當成沒讀到。"""
    if not labels:
        return None
    grades = {(v["grade"], v["grade_num"]) for v in labels if v["grade"]}
    companies = {v["company"] for v in labels} - {"other"}
    grade, num = grades.pop() if len(grades) == 1 else (None, None)
    return {"company": companies.pop() if len(companies) == 1 else "other", "grade": grade, "grade_num": num}


def _speaks(r):
    """一面有好幾張照片時誰說了算（最大的）：算數的 → 比較清楚的 → 讀數比較偏的（對這張卡比較不利）→ 讀數本身的字排在後面的。
    全部只看讀數：照片換個順序，選到的還是同一份讀數（第 19 輪 Q-048：以前一樣清楚時先送的那張贏，score 會跟著順序變）。"""
    cen = r["centring"]
    return r["can_judge"]["centring"]["ok"], r["px_per_mm"], max(cen["lr"] + cen["tb"]) if cen else 0.0, json.dumps(r, sort_keys=True, default=float)


def full(photos, card=None):
    looks, skipped = {}, []
    for i, data in enumerate(photos):
        try:
            r = _read(data)
        except Undecodable:
            skipped.append({"photo": i, "why": "undecodable"})
            continue
        if r["label_text"]:                                 # 看到標籤的字：這張不判，下面整筆都當成評級盒；列在 skipped，每一張照片才都有下落
            skipped.append({"photo": i, "why": "holder"})
        if r["found"]:
            looks[i] = r
        else:                                               # 碰到兩邊以上多半是局部特寫；和切到邊的卡分不清楚，兩個字要一起數
            skipped.append({"photo": i, "why": "partial_card" if r["why"] == "cut_off" and r["touch"] >= 2 else r["why"]})
    label = _one_label([r["label"] for r in looks.values() if r["label"]])
    held = any(r["label_text"] for r in looks.values())     # 有一張看到標籤的字：這張卡可能在評級盒裡，其他照片也不判
    holder = "graded" if label else "unknown"
    faces, best = {}, {}
    for face in ("front", "back"):
        mine = [i for i in looks if looks[i]["face"] == face]
        if not mine:
            faces[face] = None
            continue
        order = sorted(mine, key=lambda i: _speaks(looks[i]), reverse=True)     # 說話的那張在最前面
        k = order[0]
        r = best[face] = looks[k]
        for i in mine if held else ():
            looks[i].update(centring=None, centring_why="holder", can_judge=_blank("holder"), marks=[])
        near = lambda m, marks: any(np.hypot(m["x_mm"] - o["x_mm"], m["y_mm"] - o["y_mm"]) <= SEEN_MM for o in marks)
        marks = []                                          # 這一面每一張看到的痕跡都列（第 20 輪 Q-054：以前只列說話的那張）；和前面的照片列過的差不到 1 mm 算同一個，留先看到的。
        for i in order:                                     # 同一張照片裡貼在一起的兩個不併（說話的那張列的和以前一樣：0.2 mm 的不會蓋掉旁邊 1.4 mm 的）
            marks += [dict(m, photo=i, seen_in=sum(near(m, looks[j]["marks"]) for j in mine)) for m in looks[i]["marks"] if not near(m, marks)]
        sure = [i for i in mine if looks[i]["can_judge"]["centring"]["ok"]]     # 有一張算數，說話的那張就算數
        # 兩張算數的讀數，加減誤差以後還碰不到：至少一張量錯。數字照說話的那張，另外列出來給人看（第 20 輪 Q-053）
        apart = lambda i: any(round(abs(looks[i]["centring"][x][0] - r["centring"][x][0]), 1) > 2 * ERR_PP[face] for x in ("lr", "tb"))
        faces[face] = {"photo": k, "also": [i for i in mine if i != k], "holder": holder,
                       **{f: r[f] for f in ("px_per_mm", "sharp", "outline", "centring", "centring_why")},
                       "centring_disagree": [{"photo": i, **{f: looks[i]["centring"][f] for f in ("lr", "tb")}, "px_per_mm": looks[i]["px_per_mm"]} for i in sure if apart(i)],
                       "marks": marks, "can_judge": r["can_judge"],
                       "seen_share": {"corners": 0, "edges": 0.0, "surface": 0.0}, "smallest_visible_mm": None}
    ceiling, reasons = _ceiling(best.values())
    return dict(_head(), photos=len(photos), skipped=skipped, holder=holder, label=label, faces=faces, ceiling=ceiling, ceiling_reasons=reasons,
                score=_score(best.values()), floor_unknown=True, identity=_identity(best.get("front", {}), card))
