"""一次掃描的整個流程：手機 app 的工作執行緒呼叫這裡，這裡再呼叫各個量測模組，把結果寫進 store。

順序固定、全部是固定公式，沒有任何 AI 呼叫；AI 複判（judge_ai）只有使用者按了按鈕才會跑，而且不影響判定。
每一面：讀照片 → 找卡片（上下顛倒就轉正）→ 品質 → 認卡 → 置中 → 傷痕（單張、兩張、或加掃光影片）→ 和參考比 → 畫圖。
"""
import contextlib
import difflib
import json
import os
import re
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np
import pillow_heif
from PIL import Image

from . import aijudge, card, centering, damage, frameless, grade, printmatch, quality, reference, relight, rim, slab, store, views
from .card import CARD_H_MM, CARD_W_MM, SIDES
from .damage import same_place
from .imageio import load_rgb
from .runlog import log

pillow_heif.register_heif_opener()

FFPROBE = "/opt/homebrew/bin/ffprobe"
VIEW_PPM = 30.0       # 給手機看的轉正圖解析度 px/mm：0.1 mm = 3 px，一張約 1950 × 2700 px、1 MB 上下；候選的放大圖另外用原始解析度切
JPEG_Q = 88
MAX_CROPS = 40        # 每一面最多幫 40 個候選切放大圖
MODEL_MAX_GLARE = 10.0  # 背面反光區超過卡面 10% 就不加進背面模型：反光會被模型學成「正常」。已在模型裡的三張是 2.9%、3.2%、43%（43% 那張就是污染來源）
                        # 第 7e 輪：這個 10% 是照舊的遮罩量的，所以門檻用 texture_grid 比，不用新的 glare_percent（意思已經換成「看不出小白點的地方」）。
                        # texture_grid（damage._texture_mask 加白霧、閃膜邊框）只是舊遮罩的近似，不是舊遮罩本身：十次掃描量出來比舊的少一點
                        # （4173 背面 33% 對 37%、c886 39% 對 42%），但每一次加不加進模型都和舊的一樣（out/build/wf7e/final2/admission.txt）。
                        # 照真正會污染模型的量重新定門檻還沒做
VIEWS = (("original", "原圖"), ("deltaE", "色差"), ("tophat", "細節"), ("relief", "浮雕"), ("roughness", "粗糙度"))
IMAGE_EXTS = (".jpg", ".heic", ".png")
RELIEF_STEP = 20.0    # 掃光的表面形狀證據存成 8-bit PNG（<面>_sweepz.png）：每 0.05 一階，255 = 這裡掃光沒有判（沒掃到、閃膜、卡片外面）
ZH = grade.ZH


# ---------------------------------------------------------------- 檔案資訊

def photo_info(path):
    """照片資訊（像素、鏡頭、變焦、ISO），給結果頁的「照片資訊」。"""
    with Image.open(path) as img:
        exif = img.getexif()
        sub = exif.get_ifd(0x8769)
        w, h = img.size
        fmt = img.format
    if exif.get(0x0112, 1) in (5, 6, 7, 8):
        w, h = h, w
    rows = [["檔案", "%s，%.1f MB" % (fmt, path.stat().st_size / 2**20)], ["像素", "%d × %d（%.1f MP）" % (w, h, w * h / 1e6)]]
    for label, tag in (("鏡頭", 0xA434), ("焦距 mm", 0x920A), ("等效焦距 mm", 0xA405),
                       ("數位變焦", 0xA404), ("ISO", 0x8827), ("快門 秒", 0x829A)):
        v = sub.get(tag)
        if v is not None and not isinstance(v, str):
            v = "%.4g" % float(v)
        rows.append([label, str(v) if v else "照片裡沒有這項資料"])
    return rows


def ultra_wide(path):
    """這張照片是不是用超廣角鏡頭拍的（規則在 card.ultra_wide）。iPhone 靠太近會自己切過去（微距），那顆鏡頭比 1x 主鏡頭糊。

    實測 12 個真實檔案（photos/ 5 張、out/scans 兩筆 4 張、out/uploads 3 張）：有 EXIF 的 6 張全部是 2.22 mm（規格 2.22–16.89 mm，
    鏡頭名稱「iPhone 17 Pro Max back triple camera 2.22mm」），另外 6 張沒有 EXIF。真實檔案裡沒有一張是 1x 主鏡頭拍的，所以「主鏡頭不提醒」
    只有合成的測試檔驗過。等效焦距不能用：這 6 張寫的都是 25 mm（微距會裁切）。沒有 EXIF（被 App 或傳輸去掉）就不知道，當成不是。
    """
    try:
        with Image.open(path) as img:
            return card.ultra_wide(img.getexif())
    except Exception:
        log.exception("讀不到照片的鏡頭資料")
        return False


def video_info(path, timeout=30):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,avg_frame_rate,bit_rate:stream_side_data=rotation:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=timeout).stdout
    info = json.loads(out)
    st = info["streams"][0]
    w, h = st["width"], st["height"]
    rot = next((abs(int(d["rotation"])) for d in st.get("side_data_list", []) if "rotation" in d), 0)
    if rot in (90, 270):
        w, h = h, w
    num, den = (float(x) for x in st["avg_frame_rate"].split("/"))
    return [["檔案", "影片 %s，%.1f MB" % (st["codec_name"], path.stat().st_size / 2**20)], ["像素", "%d × %d" % (w, h)],
            ["每秒張數", "%.0f" % (num / den)], ["長度 秒", "%.1f" % float(info["format"]["duration"])]]


def file_info(path, timeout=30):
    """讀不出來也不要讓上傳失敗：回傳空的。timeout：影片最多等幾秒。"""
    try:
        return photo_info(path) if path.suffix in IMAGE_EXTS else video_info(path, timeout)
    except Exception:
        log.exception("讀不到檔案資訊")
        return []


# ---------------------------------------------------------------- 讀照片、找卡片

def _open(path):
    rgb = load_rgb(path)
    with Image.open(path) as img:
        exif = img.getexif()
        f35, wide = card.focal_35mm(exif), card.ultra_wide(exif)
    info = {k: v for k, v in (("f35", f35), ("ultra_wide", wide)) if v}       # 超廣角要傳給 locate：寬高比才會扣掉鏡頭光軸那一份
    return rgb, (info or None)


def _identify(rgb, loc):
    try:
        return reference.identify(rgb, loc)
    except Exception:
        log.exception("認卡出錯，這一面當成認不出來")
        return None


def _locate_upright(rgb, exif):
    """找卡片；認得出卡片上下顛倒時把照片轉 180 度再找一次，之後所有座標的「上」都是卡片印刷的上面。"""
    loc = card.locate(rgb, exif)
    idn = _identify(rgb, loc)
    turned = bool(idn and idn["upside_down"])               # 第 13 輪 R13-3：方向照字往哪邊讀（reference.identify），不用讀到卡名或編號
    if turned:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
        loc = card.locate(rgb, exif)
        idn = _identify(rgb, loc) or idn
    if loc.get("loose_only") and not _loose_backed(idn):
        raise ValueError(card.NOT_FOUND_TEXT)
    return rgb, loc, idn, turned


def _loose_backed(idn):
    """第 13 輪修復 GEO-1：只靠鬆的直線找到的外框（card.locate 的 loose_only）框住的真的是卡片：卡背認得出是寶可夢的（印刷或金色邊框、商標、球
    都在該在的位置），或正面的卡名和編號都讀得到。只有海賊王卡背的字不算（盒子、桌墊上也印）。不是的話照以前一樣當成找不到卡片：
    別的 63:88 矩形（卡墊、盒子）會整面「檢查過」，那上面什麼傷都沒有。"""
    idn = idn or {}
    return idn.get("back_design") in ("pokemon-en", "pokemon-ja") or bool(idn.get("name") and idn.get("number"))


def _outline(loc):
    """卡片真正的外緣（一圈點，卡片 mm）：四邊量到的曲線 + 四個量到的圓角。"""
    r, pts = card.CORNER_R_MM, []
    side = {s: (np.array(loc["edge_curve"][s]["pos_mm"]), np.array(loc["edge_curve"][s]["offset_mm"])) for s in SIDES}

    def edge(s, flip):
        pos, off = side[s]
        keep = (pos >= r) & (pos <= pos[-1] - r)
        pos, off = pos[keep][::4], off[keep][::4]
        xy = {"top": (pos, -off), "right": (CARD_W_MM + off, pos), "bottom": (pos, CARD_H_MM + off), "left": (-off, pos)}[s]
        p = np.column_stack(xy)
        return p[::-1] if flip else p
    for name, s, flip in (("TL", "top", False), ("TR", "right", False), ("BR", "bottom", True), ("BL", "left", True)):
        cx, cy, a0 = card._ARC[name]
        c = loc["corner_curve"][name]
        a = np.deg2rad(a0 + np.array(c["angle_deg"]))
        rad = np.array(c["radius_mm"])
        pts += [np.column_stack([cx + rad * np.cos(a), cy + rad * np.sin(a)]), edge(s, flip)]
    return np.round(np.vstack(pts), 3).tolist()


def _frame_quad(cen):
    """印刷框四個角（卡片 mm，TL、TR、BR、BL）：四條量到的框線兩兩相交。"""
    f = {}
    for s in SIDES:
        p = np.array(cen["sides"][s]["points"])
        f[s] = np.polyfit(p[:, 0], p[:, 1], 1)              # 離直線外緣往內的距離 = k·沿邊位置 + b

    def corner(h, v):
        x, y = (0.0 if v == "left" else CARD_W_MM), (0.0 if h == "top" else CARD_H_MM)
        for _ in range(3):
            xin = np.polyval(f[v], y)
            x = xin if v == "left" else CARD_W_MM - xin
            yin = np.polyval(f[h], x)
            y = yin if h == "top" else CARD_H_MM - yin
        return [round(float(x), 3), round(float(y), 3)]
    return [corner("top", "left"), corner("top", "right"), corner("bottom", "right"), corner("bottom", "left")]


# ---------------------------------------------------------------- 畫圖

def _save(path, rgb_u8):
    cv2.imwrite(str(path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])


def _render_views(rgb, loc, folder, face, kinds):
    done = []
    for kind, _ in kinds:
        img = views.render(rgb, loc, kind, VIEW_PPM)
        _save(folder / "img" / ("%s_%s.jpg" % (face, kind)), img)
        if kind == "original":
            h = 280
            _save(folder / "img" / ("%s_thumb.jpg" % face), cv2.resize(img, (h * img.shape[1] // img.shape[0], h), interpolation=cv2.INTER_AREA))
        done.append(kind)
    return done


def _sweep_views(res, folder, face):
    """掃光的兩張圖：去掉反光的合成圖，和「表面形狀」圖（越紅越黃 = 表面在那裡有起伏；藍色 = 反光沒掃到或閃膜，沒有檢查）。"""
    alb = res["albedo"]
    _save(folder / "img" / ("%s_albedo.jpg" % face), alb)
    grey = cv2.cvtColor(alb, cv2.COLOR_RGB2GRAY).astype(np.float32) * 0.35
    z = np.clip(np.nan_to_num(res["relief"]) / views.Z_FULL, 0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap((z * 255).astype(np.uint8), cv2.COLORMAP_HOT), cv2.COLOR_BGR2RGB).astype(np.float32)
    img = np.clip(grey[..., None] + heat, 0, 255)
    skipped = res["mask"] & ~res["swept"]
    img[skipped] = img[skipped] * 0.5 + np.array([0, 40, 110], np.float32)
    _save(folder / "img" / ("%s_sweep.jpg" % face), img.astype(np.uint8))
    raw = np.clip(np.nan_to_num(res["relief"]) * RELIEF_STEP, 0, 254).astype(np.uint8)   # 量測值原樣存一份：和下一次掃描比的時候要用
    raw[~(res["mask"] & res["swept"])] = 255
    cv2.imwrite(str(folder / "img" / ("%s_sweepz.png" % face)), raw)
    return ["albedo", "sweep"]


# ---------------------------------------------------------------- 傷痕：各個來源

def _second_still(path, rgb_a, loc_a):
    """同一面的第二張照片（卡片轉了 180 度拍的話先轉回來，之後和第一張同一個方向）。用不了就回傳 (None, 原因)。"""
    try:
        rgb, exif = _open(path)
        loc = card.locate(rgb, exif)
        if damage._turned(rgb_a, loc_a, rgb, loc):
            rgb = np.ascontiguousarray(rgb[::-1, ::-1])
            loc = card.locate(rgb, exif)
        if loc.get("loose_only"):
            raise ValueError(card.NOT_FOUND_TEXT)
        q = quality.check(rgb, loc)
    except Exception as e:
        log.exception("第二張照片用不了")
        return None, "第二張照片用不了：%s" % (e if isinstance(e, ValueError) else "檔案打不開")
    if not q["pass"]:
        return None, "第二張照片用不了：" + "；".join(q["fail"])
    return (rgb, loc), None


def _mark_relief(merged):
    """repair2：掃光看到的形狀（不是顏色）的「分不出來」：頁面不叫人清潔（c["relief"] = True）。repair3：從 analyse_face 搬出來，測試才測得到。"""
    for c in merged:
        if c.get("class") != "damage" and grade.relief_item(c):
            c["relief"] = True


def _sweep(path, rgb, loc, face, strip=None):
    """掃光影片。strip：damage.detect 給的照片外緣帶子（角上的白拿影片對質）。回傳 (給 result.json 的摘要, sweep.analyse 的完整結果或 None)。任何失敗都變成一句話，不讓整次掃描失敗。"""
    try:
        from . import sweep
    except Exception as e:
        log.exception("掃光模組載入不了")
        return {"ok": False, "error": "掃光模組載入不了（%s），這次只用照片判" % type(e).__name__}, None
    try:
        u8 = np.rint(rgb * 255).astype(np.uint8)
        res = sweep.analyse(str(path), reference={"image": u8, "corners": loc["corners"], "loc": loc}, face=face, strip=strip)
    except ValueError as e:
        return {"ok": False, "error": "掃光影片用不了：%s。請重拍一段 3–5 秒、反光慢慢掃過整張卡的影片" % e}, None
    except Exception as e:
        log.exception("掃光分析失敗")
        return {"ok": False, "error": "掃光分析失敗（%s），這次只用照片判" % type(e).__name__}, None
    q = res["quality"]
    # 第 7f 輪：比例都無條件捨去、沒掃到的邊框段點名（sweep.seen_text）：同一面不能一句說掃過 100%、一句說下邊框沒掃到
    sides = "、".join("%s %d%%" % (ZH[s], int(100 * v)) for s, v in (q.get("border_checkable") or {}).items() if v is not None)
    # 第 13 輪 R13-2：有閃膜時 seen_text 自己先講了判得了壓痕的是多少，不講第二次
    text = q["seen_text"] + ("" if (q.get("foil_fraction") or 0.0) > sweep.FOIL_SAY else
                             "；其中沒有印刷圖案、判得了壓痕的地方約佔卡面 %d%%" % int(100 * q["checkable_fraction"])) + (
        "；邊框判得了的比例：" + sides if sides else "")
    # repair2：掃光「分不出來」的句子由伺服器給（規則在 grade.card_merge，句子在它旁邊）：沒列出來的幾個一句（unlisted_text，含 lost 的），
    # 列成分不出來的每一個：為什麼（doubt_text）和整張卡合起來怎麼算（doubt_merge_text；頁面只在你沒標過、不是反光時接上）
    q["unlisted_text"] = grade.unlisted_text(q, res.get("stains") or [])
    for c in res.get("stains") or []:
        if (c.get("relief_check") or {}).get("verdict") == "doubt" and not grade.shade(c):   # 卡邊的影子有自己的一句（class_text）
            c["doubt_text"] = grade.DOUBT_WHY
            if not grade.shade_like(c, [s for s in res["stains"] if grade.shade(s)]):   # 第 13 輪修復 O1：像影子的不替別次的傷作證，不講合起來怎麼算
                c["doubt_merge_text"] = grade.DOUBT_MERGE
    return {"ok": True, "kind": "video", "error": None, "quality": q, "warnings": q["warnings"], "swept_text": text,
            "frames_used": q["frames_used"]}, res


def _ref_glare(cmp, use):
    """參考比對標出的「判不了」區域 → 每 1 mm 一格（和 damage 的 glare_grid 同一種）。"""
    g = cmp.get("maps", {}).get("glare") if use else None
    if g is None:
        return np.zeros((int(CARD_H_MM), int(CARD_W_MM)), bool)
    small = cv2.resize(g.astype(np.float32), (int(CARD_W_MM), int(CARD_H_MM)), interpolation=cv2.INTER_AREA)
    return small > 0.5


def _crops(rgb, loc, cands, sweep_views, folder, face, second=None):
    """每個候選一張放大圖：左邊原圖、右邊加強對比（只有卡片，背景塗灰）。只在掃光看到的，改放「反光經過時」和「沒有反光」兩格。

    只有第二張照片看得到的候選，從第二張切（從第一張切只會是一片平的）。
    """
    todo = cands[:MAX_CROPS]
    photo = [c for c in todo if c["id"] not in sweep_views]
    only_b = [c for c in photo if second and c.get("shots") == ["B"]]
    first = [c for c in photo if c not in only_b]
    for (img, where), text, part in (((rgb, loc), "左：原圖　右：加強對比", first), (second or (None, None), "左：第二張照片　右：加強對比", only_b)):
        jpegs = aijudge.build_views(img, where, part)["crops"] if part else []
        for c, data in zip(part, jpegs):
            c["crop"], c["crop_text"] = "%s_%02d.jpg" % (face, c["rank"]), text
            (folder / "crop" / c["crop"]).write_bytes(data)
    for c in todo:
        if c["id"] in sweep_views:
            lit, flat = sweep_views[c["id"]]
            c["crop"], c["crop_text"] = "%s_%02d.jpg" % (face, c["rank"]), "左：反光經過時　右：沒有反光"
            _save(folder / "crop" / c["crop"], np.hstack([lit, flat]))


# 第 23 輪：亮粉、閃紋的卡面，掃光會列出一大堆「污漬或小凹點」。65 次掃描（不含等成績的）一面的個數：16–60 個的 18 面，每面抽 4 個放大看，
# 72 個全部是閃粉、閃紋或上面的印字；其他每一面都在 12 個以下（最髒的真卡 461a 背面 12 個），中間沒有，取中間
GLITTER_MIN = 15


def _glitter(cands):
    """一面上只有掃光看到的小點多到 GLITTER_MIN 個：是卡片的紋理，標 not_damage（一行帶過）。壓痕、線、影子不算在內。"""
    sw = relight.sweep
    dots = [c for c in cands if c["sources"] == ["sweep"] and c["class"] != "damage" and not grade.shade(c)
            and c["kind"] in (sw.KIND_STAIN, sw.KIND_UNSURE, sw.KIND_EDGE, sw.KIND_FRAME)]
    for c in dots if len(dots) >= GLITTER_MIN else ():
        c.update({"class_text": damage.NOT_TEXT["glitter"], "not_damage": "glitter"})


# 第 23 輪：同一次拍的好幾張不同的卡，同一面同一個位置都有的記號是燈光照在卡紋上，不是每一張卡都在那裡髒了。
# 2026-12-31 晚上 40 幾張卡：背面左右邊框上段的小白點，同一個位置別的卡有 14–27 張也有；左右對調的位置只有 5–9 張（平常碰巧的程度）
# 只收小點、也只和小點比：線和白邊不會是一點一點的燈光。以前只比位置，卡主看得到的一條背面刮痕的上半段（3.8 mm 的線）也被收掉
LIGHT_HOURS, LIGHT_MM = 6, 1.5
LIGHT_CARDS, LIGHT_SHARE = 5, 1 / 3    # 至少 5 張別的卡、而且佔三分之一以上


def _session_light(scan_id, result):
    """標出 not_damage = "lighting" 的候選：只看 LIGHT_MM 以內的小點。傷痕那一類、線、磨白都不算：角和切邊本來就是每張卡最容易磨到的地方，位置一樣不代表是燈光。"""
    when = lambda sid: time.mktime(time.strptime(sid[:15], "%Y%m%d-%H%M%S"))
    who = lambda r: ((r.get("card") or {}).get("name"), (r.get("card") or {}).get("number"))
    dot = lambda c: c.get("kind") not in ("whitening", "edge nick") + grade.LINE_KINDS + (grade.DENT_KIND, "scratch", "crease") and max(c["w_mm"], c["h_mm"]) <= LIGHT_MM
    spots = {f: {} for f in grade.FACES}
    for sid in store.all_ids():
        if sid == scan_id or abs(when(sid) - when(scan_id)) > LIGHT_HOURS * 3600:
            continue
        r = store.load(sid) or {}
        if who(r) == (None, None) or who(r) == who(result):     # 認不出是哪一張的不算「不同的卡」
            continue
        for f in grade.FACES:
            d = (r.get("faces") or {}).get(f) or {}
            if d.get("ok"):
                spots[f].setdefault(who(r), []).extend((c["x_mm"], c["y_mm"]) for c in d.get("candidates") or [] if dot(c))
    for f, d in result["faces"].items():
        cards = [np.array(v or [(np.inf, np.inf)]) for v in spots[f].values()]
        for c in d.get("candidates") or []:
            n = sum(bool((np.abs(v - (c["x_mm"], c["y_mm"])).max(1) <= LIGHT_MM).any()) for v in cards)
            if c["class"] != "damage" and dot(c) and not c.get("not_damage") and n >= max(LIGHT_CARDS, LIGHT_SHARE * len(cards)):
                c.update({"class": "unsure", "class_text": damage.NOT_TEXT["lighting"], "not_damage": "lighting", "lighting_cards": n})


def _rim(marks, cands, unjudged, face):
    """第 14 輪：掃光影片在切邊上多看到的白（rim.find）→ 這一面另外一張清單（result 的 faces[面]["rim"]）。不進候選：不改分數、不改哪裡算檢查過。
    照片已經列成白的不重複列（同一處照片只列了別的，例如污漬、壓痕：照樣列）；照片上當成「切邊被照到」丟掉的（lit_edge），影片前半、後半都看得到才列。
    官方圖在同一個位置也印了白的：標 print（頁面收在「可能是印刷」），照片上同一處「分不出來」的也標（maybe_print；等級、分數都不變）。"""
    out = []
    for m in marks:
        same = [c for c in cands if c.get("kind") in ("whitening", "edge nick", "white speck") and damage._overlap(c, m)]
        printed = (m["explained"] or 0) >= rim.PRINT_SHARE
        for c in same if printed else ():
            if c["class"] == "unsure" and c["zone"] in ("corner", "edge"):
                c["maybe_print"], c["class_text"] = True, grade.PRINT_TEXT
        if same or not m["halves"] and any(c.get("lit_edge") and damage._overlap(c, m) for c in unjudged):
            continue
        out.append(dict({k: v for k, v in m.items() if k != "explained"}, id="rim-%s-%d" % (face, len(out) + 1), **{"class": "unsure"}, print=printed,
                        where_zh=ZH[m["where"]] + ("" if m["zone"] == "corner" else "（%s起 %.0f mm）" % (("左", m["x_mm"]) if m["where"] in ("top", "bottom") else ("上", m["y_mm"]))),
                        text=grade.PRINT_TEXT if printed else grade.RIM_TEXT))
    return out


# ---------------------------------------------------------------- 評級盒

SLAB_EDGE_SIGMA_MM = 0.25   # 隔著評級盒量置中：每邊的切邊多算 ±0.25 mm（1 個標準差；章的「最好、最差」用 2 個 = ±0.5 mm）。
                            # 根據：第一張評級卡（PSA 10）正面左邊切邊外有一條 0.6–0.8 mm 的暗帶（凹槽的牆隔著塑膠），
                            # 真的切邊在暗帶外緣時左右 54.8/45.2、在內緣時約 49/51，照片分不出是哪一個（out/lab/slab 的量測）
SLAB_CEN_TEXT = "隔著評級盒量的置中：卡片的切邊可能被盒子的凹槽擋住或折射，每一邊多算 ±0.5 mm 的誤差"
SLAB_MODEL_TEXT = "卡片在評級盒裡：隔著塑膠拍的背面不加進背面模型（塑膠的反光和灰塵會被當成正常）"


def _slab_info(rgb, loc):
    """這一面的評級盒資訊（slab.info：形狀像評級盒，或標籤上讀得到分數）。不在盒子裡回傳 None；讀標籤出錯也當成 None，不讓這一面失敗。"""
    try:
        return slab.info(rgb, loc)
    except Exception:
        log.exception("讀評級盒的標籤出錯")
        return None


HOLDER_TEXT = ("卡片外面好像有一層塑膠（卡夾、卡套，或拍得太近的評級盒）：找到的傷痕可能是塑膠上的灰塵或刮痕，"
               "照樣列出來、照樣算；拿出來拍最準。如果是評級盒，把標籤也拍進畫面，程式就會讀標籤上的分數")
HOLDER_MODEL_TEXT = "卡片外面好像有一層塑膠：隔著塑膠拍的背面不加進背面模型（塑膠的反光和灰塵會被當成正常）"


def slab_strong(sl, geo):
    """這一面的評級盒證據夠不夠強，強到可以把整次掃描找到的傷痕都改成「只供參考」（demote_slab）。
    夠強 = 標籤上讀到字（分數、評級公司或證書編號：slab.parse_label 至少要兩樣），或形狀上找到標籤的上下緣（geometry 的 label_side）。
    只有「四邊稜線＋兩側外緣」、沒有標籤的不算：卡套倒著插進硬卡夾也可能長這樣，誤判的代價是整張卡的傷都被藏起來（第 6 輪審查）。
    這種只當成「外面好像有一層塑膠」（holder）：置中的誤差照樣放寬、背面不加進模型，但傷痕照常算，另外講一句。"""
    if not sl:
        return False
    if sl.get("grade_text") or sl.get("grader") or sl.get("cert"):
        return True
    return bool((geo or {}).get("label_side"))


def _widen(cen, sigma_mm=SLAB_EDGE_SIGMA_MM):
    """置中的不確定度加上評級盒的那一份（每邊 sigma_mm，和原本的誤差平方相加）。量到的比例不變，只有 ±（和章的最好、最差）變寬。"""
    if not grade.measured(cen):
        return frameless.widen(cen, sigma_mm)
    w = {s: cen["sides"][s]["width_mm"] for s in SIDES}
    extra = lambda a, b: centering._ratio(w[a], w[b], sigma_mm, sigma_mm)[1]
    lr_s, tb_s = float(np.hypot(cen["lr_sigma"], extra("left", "right"))), float(np.hypot(cen["tb_sigma"], extra("top", "bottom")))
    return frameless.widen(dict(cen, lr_sigma=lr_s, tb_sigma=tb_s, worst_sigma=lr_s if cen["lr"] >= cen["tb"] else tb_s,
                                best_sigma=tb_s if cen["lr"] >= cen["tb"] else lr_s, slab_sigma_mm=sigma_mm,
                                warnings=list(cen.get("warnings") or []) + [SLAB_CEN_TEXT]), sigma_mm)


UNKNOWN_BACK_TEXT = "這一面對不上英文寶可夢卡背的基準（別種卡背，或反光、陰影太多）：外框、四個角、四邊和掃光照常檢查；花紋裡面很淡的磨損和變色沒有比對"


LABEL_KEYS = ("grader", "grade", "grade_text", "cert", "label_text", "confidence")


def merge_slab(faces):
    """兩面的評級盒資訊 → result["slab"]（沒有一面在盒子裡回傳 None）。評級公司、分數從讀得到的那一面補（slab.merge_labels）；
    兩面讀到的證書編號不一樣時不採用（cert 是 None，cert_conflict 是 True，兩面讀到的原文都留在 faces 裡）。"""
    per = {f: d.get("slab") for f, d in faces.items() if d.get("slab")}
    if not per:
        return None
    lab = lambda x: {k: x.get(k) for k in LABEL_KEYS} if x and (x.get("grade_text") or x.get("grader") or x.get("cert")) else None
    m = slab.merge_labels(lab(per.get("front")), lab(per.get("back"))) or {}
    conflict = bool(m.get("cert_conflict"))
    texts = [per[f].get("label_text") for f in grade.FACES if f in per and per[f].get("label_text")]
    return {"in_slab": True, "grader": m.get("grader"), "grade": m.get("grade"), "grade_text": m.get("grade_text"),
            "cert": None if conflict else m.get("cert"), "cert_conflict": conflict, "label_text": "\n".join(texts),
            "confidence": max((per[f].get("confidence") or 0.0) for f in per), "faces": per}


LABEL_NAME_MIN = 0.6   # 標籤上哪一行是卡名：和卡面讀到的卡名最像、而且相似度到 0.6。第一張評級卡：卡名那一行 0.92，其他行最多 0.29
_KEEP_UPPER = {"GX", "V", "VMAX", "VSTAR", "BREAK", "LV.X", "LV", "δ"}


def _label_case(line):
    """評級標籤全是大寫：「TEAM ROCKET'S MIMIKYU」→「Team Rocket's Mimikyu」；EX → ex，GX、VMAX 這種照舊大寫。"""
    out = []
    for w in line.split():
        out.append("ex" if w == "EX" else w if w in _KEEP_UPPER else w[:1].upper() + w[1:].lower())
    return " ".join(out)


def label_name(sl, ocr_name=None):
    """評級盒標籤上的卡名（slab.info 的 card_line：標籤上不是分數、證書、評級公司的那幾行）。沒有回傳 None。
    卡面讀到卡名時：取和它最像的那一行（LABEL_NAME_MIN 以上），標籤的字是印的，比卡面的花字好讀（卡面讀成「Team Rockett Mimnikyu」）。
    卡面沒讀到時：PSA 標籤第一行是「年份 系列」、第二行是卡名，取年份那一行的下一行。有數字、或寫著 POKEMON 的行不算卡名。"""
    lines = [t for f in grade.FACES for t in (((sl or {}).get("faces") or {}).get(f) or {}).get("card_line") or []]
    norm = lambda t: re.sub(r"[^0-9a-z]", "", t.lower())
    ok = lambda t: not re.search(r"\d", t) and not re.search(r"POK[EÉ]MON", t.upper()) and sum(ch.isalpha() for ch in t) >= 3
    if ocr_name and norm(ocr_name):
        best = max((t for t in lines if ok(t)), key=lambda t: difflib.SequenceMatcher(None, norm(t), norm(ocr_name)).ratio(), default=None)
        if best is None or difflib.SequenceMatcher(None, norm(best), norm(ocr_name)).ratio() < LABEL_NAME_MIN:
            return None
        if norm(best) == norm(ocr_name):
            return ocr_name
        fixed = _patched(_label_case(best), ocr_name)       # 標籤那一行有讀壞的字（「&M ROCKET'S MIMIKYU」）：那個字用卡面讀到的
        return fixed if fixed else ocr_name if plausible_name(ocr_name) else None
    for i, t in enumerate(lines[:-1]):
        if re.match(r"(19|20)\d\d\b", t) and ok(lines[i + 1]):
            return _label_case(lines[i + 1]) if plausible_name(lines[i + 1]) else None
    return None


# 卡名裡的一個字：字母開頭，後面是字母、數字、撇號、句點、連字號、冒號、♀♂（Farfetch'd、Mr. Mime、Porygon-Z、Porygon2、Type: Null、
# Nidoran♀），或者單獨一個 &（雙人卡「Pikachu & Zekrom GX」）。OCR 讀壞的「&M」「#238」「Mim|kyu」不是。
_NAME_WORD = re.compile(r"^(&|[^\W\d_][\w'’.:♀♂\-]*)$")


def plausible_name(name):
    """這串字可不可能是卡名：每個字都像卡名的字（_NAME_WORD），至少 3 個字母。"""
    words = (name or "").split()
    return bool(words) and all(_NAME_WORD.match(w) for w in words) and sum(ch.isalpha() for ch in name) >= 3


def _cut_off(w, o):
    """標籤的字 w 是卡面同一個位置的字 o 的後半段（「Am」和「Team」）：標籤那一行的開頭被反光或裁切吃掉了。"""
    nw, no = (re.sub(r"[^0-9a-z]", "", t.lower()) for t in (w, o))
    return bool(nw) and len(no) > len(nw) and no.endswith(nw)


def _patched(label, ocr_name):
    """標籤讀到的卡名（已經轉成一般大小寫）有讀壞或缺了開頭的字：字數和卡面讀到的一樣時，那幾個字換成卡面同一個位置的字
    （讀壞 = 不像卡名的字，「&m」；缺了開頭 = 卡面的字以它結尾，「Am」對「Team」）。換完是像樣的卡名才回傳，否則 None。
    新 app 拍的評級盒同一張照片讀過「&M ROCKET'S MIMIKYU」和「AM ROCKET'S MIMIKYU」（標籤左邊有反光），卡面是「Team …」。"""
    a, b = label.split(), (ocr_name or "").split()
    if len(a) != len(b):
        return label if plausible_name(label) else None
    fixed = " ".join(o if not _NAME_WORD.match(w) or _cut_off(w, o) else w for w, o in zip(a, b))
    return fixed if plausible_name(fixed) else None


def _other_names(scan_id, number, cert):
    """同一張卡的其他掃描（同一張評級盒的證書編號一樣；沒有證書時卡片編號一樣）認出的卡名。只讀 result.json，不連網。"""
    out = []
    for sid in store.all_ids():
        if sid == scan_id:
            continue
        r = store.load_done(sid) or {}
        c, sl = r.get("card") or {}, r.get("slab") or {}
        same = (cert and sl.get("cert") == cert) or (not cert and number and reference._same_number(c.get("number"), number))
        if c.get("name_by") == "official" and not reference.entry_by_id(c.get("official_id")):
            continue                                    # 第 14b 輪 G-3：那個卡名來自拿掉了的那一筆（總張數不對的卡）：不拿來用
        if same and plausible_name(c.get("name")):
            out.append(c["name"])
    return out


def _kind_unknown(info):
    """卡面讀過了、看不出是哪一種卡（identify 的 game 是 None）。沒有 game 這一欄的（只有標籤、舊的結果）不算。"""
    return "game" in (info or {}) and info["game"] is None


def card_name(info, sl, scan_id=None):
    """這次掃描的卡名。info = 卡面認卡的結果（name 是卡面讀到的；official = reference.official 的結果），sl = merge_slab 的結果（評級盒標籤）。
    回傳新的 info。
    0. 照片的印刷對得上官方圖（official 的 verified）→ 官方卡名、官方編號、official_id，verified = True（name_by = "picture"）
    1. 官方資料：編號一樣、官方卡名和讀到的（卡面、標籤）只有一張像的（reference.official_entry，只查 refs/ 裡下載過的，不連網）→ 官方卡名
    2. 標籤上印的卡名（label_name：和卡面讀到的像的那一行，讀壞的字用卡面的補）
    3. 卡面讀到的
    2、3 有和同一張卡的其他掃描（同證書；沒有證書時同編號）認出的卡名一樣（像到 reference.NAME_MATCH）的，用那一個。
    不像卡名的字（plausible_name）不顯示。讀到的原文留在 name_ocr（卡面）、name_label（標籤）、number_ocr（編號，和官方的不一樣時）。
    1–3 沒有用圖確認過：有改卡名時 verified = False，沒改時原樣回傳（沒有 verified = 沒確認過）。"""
    info = dict(info or {})
    pic = info.pop("official", None) or {}
    ocr = info.get("name")
    label = label_name(sl, ocr) if sl else None
    if pic.get("verified"):
        read = info.get("number")
        return {"set_hint": None, "confidence": None, **info, "name": pic["name"], "number": pic["number"], "official_id": pic["id"],
                "verified": True, "name_by": "picture", "name_ocr": ocr, **({"name_label": label} if label else {}),
                **({"number_ocr": read} if read and not reference._same_number(read, pic["number"]) else {})}
    readings = [r for r in (label, ocr) if r]
    # 第 13b 輪 Q-036：看不出是哪一種卡（卡面讀過了，game 是 None）：不拿卡名和編號去對英文寶可夢的卡名
    entry = reference.official_entry(info.get("number"), readings) if info.get("number") and readings and not _kind_unknown(info) else None
    if entry:
        name, by = entry["name"], "official"
    else:
        others = _other_names(scan_id, info.get("number"), (sl or {}).get("cert")) if scan_id and readings else []
        agree = [r for r in readings if plausible_name(r) and any(reference.name_similarity(r, o) >= reference.NAME_MATCH for o in others)]
        pick = agree[0] if agree else next((r for r in readings if plausible_name(r)), None)
        name, by = pick, ("label" if pick and pick == label and pick != ocr else "scan")
        if agree:                                       # 用其他掃描寫好的那個字（大小寫、撇號一致，收藏裡才是同一個名字）
            name = next(o for o in others if reference.name_similarity(agree[0], o) >= reference.NAME_MATCH)
            by = "other_scan" if name not in readings else by
    if name == ocr and by == "scan":
        return info
    return {"number": None, "set_hint": None, "confidence": None, **info, "name": name, "name_by": by, "name_ocr": ocr,
            **({"name_label": label} if label else {}), **({"official_id": entry["id"]} if entry and entry.get("id") else {}), "verified": False}


def card_identity(info, pic, read, was=None):
    """這次掃描的卡是哪一個正式版本（第 10 輪 N-001：卡的身分，存在 card.identity，和卡名分開）。info = card_name 的結果，
    pic = reference.official 的結果，read = 卡面讀到的編號，was = 上一次存的身分。
    照片的印刷對得上官方圖 → "picture"；card_name 用編號和像的官方卡名在 refs/ 找到、那一筆沒有官方圖 → "number+name"；
    兩種都要讀到的編號（有讀到的系列代號、總張數也算）和印在卡上的對得上（reference.card_identity）。
    都不是 → 卡名、編號照讀到的，版本不知道（不猜）。這次查不到（離線、資料庫掛了）不清掉上一次確定的。什麼都沒讀到回傳 None。"""
    info, pic = info or {}, pic or {}
    ident = None
    if pic.get("verified"):
        ident = reference.card_identity(reference.entry_by_id(pic.get("id")), "picture", read)
    elif info.get("official_id"):
        e = reference.entry_by_id(info["official_id"])
        ident = reference.card_identity(e, "number+name", read) if e and not e.get("file") else None   # 有官方圖卻對不上：不算找到
    if ident is None and (info.get("name") or read):        # 修復輪 R3-5：照片對得上、只是編號沒讀到的，和這次沒連網的，不說成資料庫找不到
        # 第 12 輪 R12-4：卡名或編號有一個沒讀到（沒有拿去資料庫查）：unread，不說成資料庫找不到。
        # 修復（第 12 輪審查）：照 reference.official 自己記的有沒有查（pic["lookup"]）：卡名只有標籤上讀到、卡面沒讀到的沒有查（skipped）；
        # 要查卻沒連上的（failed）和離線一樣。舊的結果沒有 lookup：照讀到的卡名、編號
        look = pic.get("lookup")
        # 第 13 輪 R13-3：日文、海賊王的卡（info["game"]）：卡名、編號是從卡面讀的，沒有拿去英文的資料庫查（game），不說成英文資料庫找不到
        ident = reference.unknown_identity(info.get("name"), read or info.get("number"),
                                           "game" if reference.other_game(info) else "picture" if pic.get("verified")
                                           else "kind" if _kind_unknown(info) and info.get("name") and (read or info.get("number")) else "offline" if not reference.ONLINE or look == "failed"
                                           else "unread" if look == "skipped" or not (info.get("name") and (read or info.get("number"))) else None)
    if (was or {}).get("confirmed_by") and not (ident or {}).get("confirmed_by"):
        return was
    if (was or {}).get("confirmed_by") and ident.get("source_id") == was.get("source_id"):
        # 修復輪 R3-1：同一張卡，這次查不到系列資料（refs/ 那一筆沒有、網路斷了）：空著的欄位用上一次存的補，不清掉
        ident = dict(ident, **{k: v for k, v in was.items() if ident.get(k) is None and v is not None and k != "unknown_why"})
    return ident


def _known_entries(scan_id, cert, name):
    """其他掃描認出的官方卡（refs/index.json 的筆）：同證書的在前，其他照官方卡名和 name 像不像排，最多 reference.HINT_TRIES 筆。
    給 reference.official 當候選（卡名、編號讀錯時靠它認回來）。只讀 result.json 和 refs/，不連網。
    以前的結果沒有 official_id：用它的編號和卡名查（reference.official_entry）。"""
    same, rest = [], []
    for sid in store.all_ids():
        if sid == scan_id:
            continue
        r = store.load_done(sid) or {}
        c = r.get("card") or {}
        e = (reference.entry_by_id(c["official_id"]) if c.get("official_id") else
             reference.official_entry(c["number"], [c.get("name")]) if c.get("number") and c.get("name") else None)
        if e:
            (same if cert and (r.get("slab") or {}).get("cert") == cert else rest).append(e)
    rest.sort(key=lambda e: -reference.name_similarity(e.get("name"), name))
    out = []
    for e in same + rest:
        if all(e.get("id") != o.get("id") for o in out):
            out.append(e)
    return out[:reference.HINT_TRIES]


def demote_slab(faces):
    """卡片在評級盒裡：每一面找到的候選（傷痕、分不出來、污漬；照片或掃光）都改成「只供參考」（class slab_ref），原本的類別留在 class_was。
    塑膠上的灰塵、刮痕和反光，照片上和卡片的傷分不出來（第一張 PSA 10：正面 3 個、背面 4 個傷痕候選全是假的）。"""
    for d in faces.values():
        for c in d.get("candidates") or []:
            if c.get("class") != "slab_ref":
                c["class_was"], c["class_text_was"] = c.get("class"), c.get("class_text")
                c["class"], c["class_text"] = "slab_ref", grade.SLAB_REF_TEXT


# ---------------------------------------------------------------- 一面

RING_MM = 1.5   # 角和邊的「最外圈」= 卡片外緣往內 1.5 mm（和 damage 找白邊的範圍一樣深）


def _ring_cells(name):
    """角或邊最外圈的 1 mm 格子（glare_grid 的 [列, 欄]）。角 = 圓弧 + 兩邊各 damage.CORNER_ZONE_MM 的直線段。"""
    r, reach = card.CORNER_R_MM, card.CORNER_R_MM + damage.CORNER_ZONE_MM
    W, H = int(CARD_W_MM), int(CARD_H_MM)
    yy, xx = np.mgrid[:H, :W] + 0.5
    if name in grade.CORNERS:
        x = xx if name in ("TL", "BL") else CARD_W_MM - xx                 # 換成左上角的座標
        y = yy if name in ("TL", "TR") else CARD_H_MM - yy
        arc = (x < r) & (y < r)
        depth = np.where(arc, r - np.hypot(r - x, r - y), np.minimum(x, y))
        return (x < reach) & (y < reach) & (depth >= 0) & (depth < RING_MM)
    along = xx if name in ("top", "bottom") else yy
    size = CARD_W_MM if name in ("top", "bottom") else CARD_H_MM
    depth = {"top": yy, "bottom": CARD_H_MM - yy, "left": xx, "right": CARD_W_MM - xx}[name]
    return (depth < RING_MM) & (along >= reach) & (along <= size - reach)


def _ring_judged(corners, edges, grid):
    """角和邊的 judged_fraction 也要扣掉參考比對標的反光區（grid 是合起來的反光格子，畫面上的斜線就是它）。
    不然畫面上整個角蓋著反光斜線，卻寫「檢查了沒看到」（實測 NEW 正面左上角：damage 說 100% 有判，反光格子把整個角蓋住）。"""
    out = []
    for group in (corners, edges):
        g = {}
        for n, st in group.items():
            cells = _ring_cells(n)
            free = float(1.0 - grid[cells].mean()) if cells.any() else 1.0
            g[n] = dict(st, judged_fraction=min(st.get("judged_fraction", 1.0), free))
        out.append(g)
    return out


def _glare_kinds(zones):
    """damage 判不了的區域照原因分（mm²）：clipped 過曝、bright 太亮、texture 紋理太粗（印刷網點、閃膜顆粒）、foil 閃膜邊框。
    原因照 damage._glare、_band_foil 寫在每一區的那一句分（第 7e 輪）：換個角度只對過曝和太亮有用，紋理太粗換角度也一樣。"""
    out = {"clipped": 0.0, "bright": 0.0, "texture": 0.0, "foil": 0.0}
    for z in zones or []:
        t = str(z.get("text") or "")
        k = "clipped" if t.startswith("過曝") else "bright" if t.startswith("太亮") else "texture" if t.startswith("紋理") else "foil"
        out[k] += float(z.get("area_mm2") or 0.0)
    return {k: round(v, 1) for k, v in out.items()}


DAMAGE_SKIP_BLUR = "沒有檢查：照片糊了，請重拍"


def _blurry_face(out, rgb, loc, folder, face, extra, t0):
    """照片糊了的那一面：沒有候選、四個角和四邊都是「沒檢查」，不跑傷痕、參考比對和掃光（掃光要用這張照片對位）。
    糊掉的照片上找到的點不能當成檢查過（APP 那一次：照片糊了，還報了 9 處疑似傷痕；角的磨白被抹掉了）。"""
    skip = lambda: {"judged_fraction": 0.0, "outer_unjudged_fraction": 1.0, "whitened_mm": None, "skip": "blur"}
    out.update(damage_checked=False, damage_skip=DAMAGE_SKIP_BLUR, candidates=[], unjudged=[], glare_percent=None,
               zones={"glare_grid": np.zeros((int(CARD_H_MM), int(CARD_W_MM)), np.uint8), "corners": {n: skip() for n in grade.CORNERS},
                      "edges": {s: skip() for s in SIDES}, "border_mm": None, "rough": [], "rough_area_mm2": None},
               damage_notes=[DAMAGE_SKIP_BLUR])
    if extra is not None:
        out["warnings"].append("%s沒有用：這一面的照片糊了，傷痕整面沒有檢查。請重拍照片" % ("掃光影片" if extra.suffix not in IMAGE_EXTS else "第二張照片"))
    out["views"] = _render_views(rgb, loc, folder, face, VIEWS)
    return dict(out, ok=True, seconds=time.time() - t0)


def _app_shot(photo, face):
    """這張照片是 App 拍的（同一個資料夾的 meta.json 有這一格、寫著預期解析度）：回傳給 quality.check 的
    {"target": App 自己的門檻 px/mm, "expected": 這顆鏡頭照 App 的拍法拿得到的 px/mm}；不是（系統相機拍了再上傳）回傳 None。"""
    f = photo.parent / "meta.json"
    try:
        shot = json.loads(f.read_text("utf-8")).get("shots", {}).get(face) if f.is_file() and f.stat().st_size <= META_MAX else None
    except (OSError, ValueError, AttributeError):
        return None
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) and v > 0
    if not isinstance(shot, dict) or not num(shot.get("expected_px_per_mm")):
        return None
    target = shot.get("target_px_per_mm")
    if not num(target):                                 # 舊版 App（沒有現在的鏡頭規劃）：它的預期解析度不是這支手機的上限
        return {"expected": float(shot["expected_px_per_mm"]), "target": quality.APP_TARGET_PX_PER_MM, "old": True}
    return {"expected": float(shot["expected_px_per_mm"]), "target": float(target)}


PRINT_TEXT = "卡片的外框是照印刷對出來的：背景太花或手拿著，直接找不到卡片的邊。切邊確認不了，外框只照印刷的位置放：卡面的傷照看，置中和邊角沒有檢查"
COVER_TEXT = "手指或東西蓋住的地方沒有檢查"
PRINT_MODEL_TEXT = "這一面的外框是照印刷對出來的，不加進背面模型"
_CORNER_SIDES = {"TL": ("top", "left"), "TR": ("top", "right"), "BR": ("bottom", "right"), "BL": ("bottom", "left")}


def _under(c, hid, lost):
    """這個候選碰到被蓋住的地方（外框，不只中心：手指的邊會被當成線、污漬），或在切邊找不到的那一邊、那兩個角（那裡的「邊」是推的，看到的可能是背景）。"""
    where = str(c.get("where") or c.get("side") or "")
    on = _CORNER_SIDES.get(where, (where,))
    span = lambda v, size, n: slice(int(np.clip(v - size / 2, 0, n - 1)), int(np.clip(v + size / 2, 0, n - 1)) + 1)
    touch = hid[span(c["y_mm"], c.get("h_mm") or 0, hid.shape[0]), span(c["x_mm"], c.get("w_mm") or 0, hid.shape[1])].any()
    depth = {"top": c["y_mm"], "bottom": CARD_H_MM - c["y_mm"], "left": c["x_mm"], "right": CARD_W_MM - c["x_mm"]}
    return bool(touch) or (c.get("zone") in ("corner", "edge") and bool(set(on) & set(lost))) or any(depth[s] < printmatch.LOST_MM for s in lost)


def _no_hand_lines(d, face, m):
    """第 15 輪：這一面為什麼不收手拉的框線（可以收回傳 None）。切邊確認不了的，手拉的線也量不出置中；m = 手拉的結果，左右的邊框加起來太寬，和自動量的同一條規則，不是置中。"""
    if (d.get("print_match") or {}).get("lost"):
        return "這一面有切邊在照片裡確認不了，手拉框線也量不出置中：可以再掃一次"
    if face == "front" and m["sides"]["left"]["width_mm"] + m["sides"]["right"]["width_mm"] > frameless.UNEVEN_MM:
        return "左右的邊框加起來超過 %.0f mm：這種卡的邊框可能本來就不是四邊一樣寬，這樣量出來的不是置中，沒有存" % frameless.UNEVEN_MM
    return None


def _skip_hidden(corners, edges, hid, lost):
    """角和邊：一半以上被蓋住、或切邊找不到的，記成沒檢查（skip：covered、edge）。"""
    for group in (corners, edges):
        for n, st in group.items():
            why = "edge" if set(_CORNER_SIDES.get(n, (n,))) & set(lost) else "covered" if hid[_ring_cells(n)].mean() >= 0.5 else None
            if why:
                group[n] = dict(st, judged_fraction=0.0, whitened_mm=None, skip=why)


def analyse_face(photo, face, extra=None, folder=None, card_id=None, say=lambda text: None, scan_id=None):
    """算一面。photo = 照片路徑；extra = 同一面的掃光影片或第二張照片（可以沒有）；folder = 這次掃描的資料夾（圖存這裡）；
    scan_id = 這次掃描（認卡時不拿自己當候選）。

    任何失敗都寫在回傳的 "error"（給人看的原因）和 "advice"（怎麼辦），不丟例外。回傳的欄位見 README 的 result.json 說明。
    """
    name, t0 = ZH[face], time.time()
    out = {"ok": False, "located": False, "error": None, "advice": None, "file": photo.name, "photo_info": file_info(photo),
           "candidates": [], "unjudged": [], "views": [], "warnings": [], "shots": 1, "sweep": None, "centering": None,
           "centering_manual": None}
    say(name + "：讀照片、找卡片")
    try:
        rgb, exif = _open(photo)
    except Exception:
        log.exception("照片打不開")
        return dict(out, error="這個檔案打不開，不是完整的照片", advice="重新選一次照片再傳")
    app = _app_shot(photo, face)
    check = lambda: quality.check(rgb, loc, app) if app else quality.check(rgb, loc)
    try:
        rgb, loc, idn, turned = _locate_upright(rgb, exif)
        q, lost_text = check(), None
    except ValueError as e:
        q, idn, turned, lost_text = None, None, False, str(e)
    if q is None or quality.small_outline(loc):                                               # 第 15 輪 L：找不到，或抓到的外框比卡片的輪廓小：用印刷找
        found = printmatch.locate(rgb, exif, face, scan_id, (idn or {}).get("number"))
        if found:
            rgb, loc, again = found
            idn, turned = _identify(rgb, loc), turned != again
            q = check()
        elif q is None:
            return dict(out, error=lost_text, advice="把整張卡片拍進畫面，四邊外面都留一點背景；背景和卡片邊框的顏色不要太接近")
    sl = _slab_info(rgb, loc)                                                         # 照片不合格也要讀：評級盒的背面常常解析度不夠，標籤照樣讀得到
    geo = loc.get("slab") or {}
    in_slab = slab_strong(sl, geo)
    holder = not in_slab and (sl is not None or bool(geo.get("in_slab")))             # 像評級盒、但沒有標籤：傷痕照常算（slab_strong）
    hold = {"why": (sl or geo).get("why") or "", "geometry_confidence": (sl or {}).get("geometry_confidence", geo.get("confidence"))} if holder else None
    out.update(located=True, slab=sl if in_slab else None, in_slab=in_slab, holder=hold, rotated180=turned,
               px_per_mm=loc["px_per_mm"], bow_mm=loc["bow_mm"], quality=q,
               geom={"Hinv": loc["Hinv"], "edge_curve": loc["edge_curve"]}, outline=_outline(loc), view_ppm=min(VIEW_PPM, loc["px_per_mm"]),
               identify={k: v for k, v in (idn or {}).items() if k != "text_lines"} or None)
    pm = loc.get("print_match")
    if pm:
        out["print_match"] = pm
        out["warnings"].append(PRINT_TEXT)
    design = (idn or {}).get("back_design")
    if face == "back" and idn and idn["face"] == "front" and not idn.get("number"):   # 修復 GEO-8：背面最上面的字會被當成卡名；沒有編號就不算看得出是正面
        idn = dict(idn, face=None, name=None)
        out["identify"].update(face=None, name=None)
    if face == "back" and design is None and not (idn or {}).get("face") and out["identify"]:   # 放在背面那一格、認不出是哪一種卡背：照樣當背面算
        design = out["identify"]["back_design"] = "unknown"
    if idn and idn["face"] == "front":                                                # 認卡靠印刷對得上官方圖（照片糊了、不合格也先認）
        try:
            out["official"] = reference.official(rgb, loc, idn, _known_entries(scan_id, (sl or {}).get("cert"), idn.get("name")))
        except Exception:
            log.exception("和官方圖比對出錯")
            out["official"] = None
        out["identify"]["game"] = idn.get("game")         # 第 13b 輪 Q-036：照片對上英文的官方圖時 official 才知道是哪一種卡；上面那一份是先抄的
    if idn and idn["face"] and idn["face"] != face:
        out["warnings"].append("這張看起來是%s，卻放在「%s」那一格：置中門檻會套錯，請確認" % (ZH[idn["face"]], name))
    if holder:
        out["warnings"].append(HOLDER_TEXT)
    if ultra_wide(photo):
        out["warnings"].append("這張是用超廣角鏡頭拍的（手機靠太近時會自己切到微距），細小的傷痕會比較糊。"
                               "把手機拿遠一點，讓畫面停在 1x；或在相機設定把「微距控制」關掉，再拍一張會清楚很多")
    if not q["pass"]:
        out["views"] = _render_views(rgb, loc, folder, face, VIEWS[:1])
        return dict(out, error="照片不合格：" + "；".join(q["fail"]), advice="照上面的原因重拍一張", seconds=time.time() - t0)

    say(name + "：量置中")
    if face == "back":
        cen = frameless.back(rgb, loc, design)
    else:                                                                               # 第 14 輪：外緣檢查，沒有整圈印刷框的正面每個方向各自量
        game = (idn or {}).get("game")
        cen = frameless.front(rgb, loc, exif, game, *reference.pictures(rgb, loc, idn))
    if pm:                                                                              # 先拿掉再放寬：沒有量置中，就不說「多算 ±0.5 mm 的誤差」
        cen = frameless.drop_lost(cen, pm["lost"])
    if in_slab or holder:
        cen = _widen(cen)
    out["centering"] = cen
    if cen["ok"]:
        if all(s.get("points") for s in cen["sides"].values()):                         # 有一個方向靠一段框或官方圖量的：沒有四條框線可以畫
            out["frame_quad"] = _frame_quad(cen)
        out["warnings"] += cen.get("warnings", [])

    if q.get("blurry"):                                                                # 照片糊了：置中照量，傷痕整面不檢查（見 quality.MAX_PRINT_EDGE_MM）
        return _blurry_face(out, rgb, loc, folder, face, extra, t0)

    say(name + "：找傷痕")
    second, why = (None, None)
    video = extra if extra is not None and extra.suffix not in IMAGE_EXTS else None
    if extra is not None and video is None:
        second, why = _second_still(extra, rgb, loc)
        if why:
            out["warnings"].append(why)
    strip = {}
    dmg = (damage.detect_pair(rgb, loc, second[0], second[1], face) if second else
           damage.detect(rgb, loc, face, strip=strip) if video is not None else damage.detect(rgb, loc, face))
    out["shots"] = 2 if second else 1
    groups = [dmg["candidates"], dmg["stains"]]
    unjudged = list(dmg["unjudged"])
    grid = np.array(dmg["zones"]["glare_grid"], bool)
    hid = printmatch.covered(rgb, loc, loc["template"]) if pm else np.zeros_like(grid)   # 手指或東西蓋住的地方（1 mm 一格）
    if hid.any():
        out["warnings"].append(COVER_TEXT)
    under = lambda c: _under(c, hid, pm["lost"] if pm else [])

    say(name + "：和參考比對")
    rough, ref_grid, ref = [], np.zeros_like(grid), None
    try:
        cmp = reference.compare(rgb, loc)
        r = cmp["reference"]
        trusted = bool(r) and (r["source"] != "back-model" or r.get("cards", 0) >= 5)   # 背面模型不到 5 張卡時，它標的反光區沒有驗證過，不拿來擋候選
        ref_grid = _ref_glare(cmp, trusted)[:grid.shape[0], :grid.shape[1]]
        groups.append(cmp["candidates"])
        unjudged += cmp["unjudged"]
        rough = [z for z in cmp["zones"] if z["kind"] == "rough"]
        ref = {"source": r["source"] if r else None, "detail": r, "align": cmp["align"], "notes": cmp["notes"], "trusted": trusted}
        if design == "unknown" and not r:
            ref["notes"] = [UNKNOWN_BACK_TEXT]
    except Exception as e:
        log.exception("參考比對失敗")
        ref = {"source": None, "detail": None, "align": None, "trusted": False, "notes": ["參考比對失敗（%s），這次沒有用到參考" % type(e).__name__]}
    out["reference"] = ref

    sweep_views, sw = {}, None
    if video is not None:
        say(name + "：分析掃光影片（約 30 秒）")
        strip.update(rim=not in_slab, print=reference._memo(rgb, loc).get("print"))   # 第 14 輪：隔著評級盒，卡片最外圈和盒子分不開，不找
        out["sweep"], sw = _sweep(video, rgb, loc, face, strip)
        for c in dmg["candidates"] if sw else ():           # 第 13 輪 R13-1：照片上角的白，拿掃光影片裡光沒照到的格對質
            if c["zone"] == "corner" and c["kind"] in ("whitening", "edge nick") and c["id"] in (sw.get("glint") or {}):
                c["glint_check"] = sw["glint"][c["id"]]
                if c["glint_check"]["flagged"]:
                    c["class_text"] = grade.GLINT_TEXT
            # 第 23 輪：這塊白在影片裡也一直都在（只有背面：正面的白可能是印刷；要咬進卡片裡：整塊在外緣外面的，影片看到的一樣可能是桌面）
            if c["id"] in (sw.get("shown") or {}) and (c.get("depth_mm") or [0, 0])[1] >= damage.OUT_IN_MM:
                c["sweep_white"] = sw["shown"][c["id"]]
                if c["sweep_white"] >= damage.SWEEP_SURE and not c.get("lit_edge"):
                    c["sweep_seen"] = True
        if sw:
            groups += [sw["candidates"], sw["stains"]]
            sweep_views = {c["id"]: (c["view_lit"], c["view_flat"]) for c in sw["candidates"] + sw["stains"]}
            out["warnings"] += out["sweep"]["warnings"]
        else:
            out["warnings"].append(out["sweep"]["error"])

    if dmg["summary"].get("full_art") and not out["reference"]["source"]:   # 第 13 輪 R13-4：滿版卡的圖案一直印到切邊，沒有官方圖可以比：印刷的白和小缺口分不出來
        for c in dmg["candidates"]:
            if c["kind"] == "edge nick" and c["class"] == "damage":
                c["art_unknown"], c["class_text"] = True, grade.NICK_ART_TEXT
    for c in (c for g in groups for c in g):            # 第 23 輪：程式自己就說不是傷、分不出來的，先改分類再合
        damage.settle(c, face, face == "front" and not out["reference"]["source"])
    merged = [c for c in grade.merge(groups) if not (pm and under(c))]
    _glitter(merged)
    _mark_relief(merged)
    cell = lambda c: bool(ref_grid[int(np.clip(c["y_mm"], 0, ref_grid.shape[0] - 1)), int(np.clip(c["x_mm"], 0, ref_grid.shape[1] - 1))])
    hidden = [c for c in merged if "sweep" not in c["sources"] and cell(c)]            # 落在參考比對標的閃膜／反光區裡：不排名
    for c in hidden:
        c["glare"] = True
    cands = [c for c in merged if not c.get("glare")]
    cands.sort(key=lambda c: c["class"] != "damage")                                   # 傷痕排前面、污漬和分不出來的排後面（各自仍照分數），編號才不會跳號
    for i, c in enumerate(cands):
        c["rank"] = i + 1
    sweep_views = {k: v for k, v in sweep_views.items() if any(c["id"] == k and c.get("source") == "sweep" for c in cands)}
    out["candidates"] = cands
    out["unjudged"] = [c for c in grade.merge([unjudged, hidden]) if not (pm and under(c))]
    if sw and not in_slab:
        out["rim"] = _rim([m for m in sw.get("rim") or [] if not (pm and under(m))], cands, out["unjudged"], face)
    grid = grid | ref_grid | hid
    out["glare_percent"] = 100.0 * float(grid.mean())
    texture = 100.0 * float((np.array(dmg["zones"]["texture_grid"], bool) | ref_grid).mean())   # 只給背面模型的門檻（見 MODEL_MAX_GLARE）
    corners_st, edges_st = _ring_judged(dmg["zones"]["corners"], dmg["zones"]["edges"], grid)
    if pm:
        _skip_hidden(corners_st, edges_st, hid, pm["lost"])
    out["zones"] = {"glare_grid": grid.astype(np.uint8), "corners": corners_st, "edges": edges_st,
                    "border_mm": dmg["zones"]["border_mm"], "rough": rough, "rough_area_mm2": float(sum(z["area_mm2"] for z in rough)),
                    "findable": dmg["zones"].get("findable"), "glare_kinds": _glare_kinds(dmg["zones"]["glare"])}   # 第 7e 輪：grade 的「沒檢查到」講法用
    out["damage_notes"] = dmg["summary"]["notes"]
    out["damage_checked"] = True
    out["full_art"] = bool(dmg["summary"].get("full_art"))                            # 找不到單色印刷框（滿版卡）：正面置中先不量，只看背面

    say(name + "：畫圖")
    out["views"] = _render_views(rgb, loc, folder, face, VIEWS) + (_sweep_views(sw, folder, face) if sw else [])
    _crops(rgb, loc, cands, sweep_views, folder, face, second)
    for c, data in zip(out.get("rim") or [], aijudge.build_views(rgb, loc, out["rim"])["crops"] if out.get("rim") else []):
        c["crop"], c["crop_text"] = c["id"].replace("-", "_") + ".jpg", "左：原圖　右：加強對比"
        (folder / "crop" / c["crop"]).write_bytes(data)

    if face == "back" and idn and idn["face"] == "back":                               # 先比對、後加進模型：這張卡自己的傷才不會先被當成「正常」
        if in_slab or holder:
            out["back_model"] = {"added": False, "why": SLAB_MODEL_TEXT if in_slab else HOLDER_MODEL_TEXT}
        elif pm:
            out["back_model"] = {"added": False, "why": PRINT_MODEL_TEXT}
        elif card_id is None:                                                          # 不知道是哪一張卡：同一張卡重掃幾次會被算成幾張不同的卡
            out["back_model"] = {"added": False, "why": "這次沒有認出正面是哪一張卡（沒拍正面，或卡名、編號讀不出來），不加進背面模型"}
        elif design != "pokemon-en":                                                   # 第 13 輪 R13-5：背面模型是英文寶可夢卡背的，別種卡背、認不出來的一律不加
            out["back_model"] = {"added": False, "why": "這不是英文寶可夢的卡背（或認不出是哪一種），不加進背面模型"}
        elif texture >= MODEL_MAX_GLARE:
            out["back_model"] = {"added": False, "texture_percent": round(texture, 1),   # 百分比只留在資料裡：頁面上另有「看不出小白點」的比例，兩個數字量的東西不一樣
                                 "why": "這張照片紋理太粗（反光顆粒、閃膜、印刷網點），拿來教背面模型會把這些學成正常，沒有加進背面模型"}
        else:
            try:
                out["back_model"] = reference.update_back_model(rgb, loc, card_id)
            except Exception as e:
                log.exception("加不進背面模型")
                out["back_model"] = {"added": False, "why": "加不進背面模型（%s）" % type(e).__name__}
    return dict(out, ok=True, seconds=time.time() - t0)


# ---------------------------------------------------------------- 一次掃描

def _card_id(card_info):
    """背面模型用的「這是哪一張卡」：有認出正面就用編號（同一張卡重掃只算一票），認不出來回傳 None（這次不加進模型）。

    不放卡名：同一張卡的卡名會被讀成不同的字（Pikachu ex／Pikachu X），一張卡會被算成兩張。
    """
    if card_info and card_info.get("number"):
        return re.sub(r"[^a-z0-9]+", "-", card_info["number"].lower()).strip("-") or None
    return None


META_MAX = 256 * 1024


def capture(scan_id):
    """App 傳來的拍攝紀錄（upload/meta.json）→ result["capture"] 的幾個欄位：app 版本、手機型號，每一格的鏡頭、預期解析度、
    變焦、裁切範圍、留下來那一張的清晰度。沒有、讀不了、不是 JSON 物件回傳 None（拍攝紀錄只是參考，不讓掃描失敗）。"""
    f = store.path(scan_id) / "upload" / "meta.json"
    try:
        if not f.is_file() or f.stat().st_size > META_MAX:
            return None
        meta = json.loads(f.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
    text = lambda v: v[:80] if isinstance(v, str) else None
    shots = {}
    for slot, m in (meta.get("shots") or {}).items() if isinstance(meta.get("shots"), dict) else ():
        if not isinstance(m, dict) or not isinstance(slot, str) or len(slot) > 20:
            continue
        one = {"lens": text(m.get("lens")), "expected_px_per_mm": m.get("expected_px_per_mm") if num(m.get("expected_px_per_mm")) else None,
               "zoom": m.get("zoom") if num(m.get("zoom")) else None,
               "crop": m["crop"] if isinstance(m.get("crop"), list) and len(m["crop"]) == 4 and all(num(v) for v in m["crop"]) else None,
               "sharpness": None}
        b, k = m.get("bracket"), m.get("kept")
        if isinstance(b, list) and isinstance(k, int) and not isinstance(k, bool) and 0 <= k < len(b) and isinstance(b[k], dict):
            sh = b[k].get("sharpness")
            one["sharpness"] = sh if num(sh) and sh >= 0 else None                      # app 量不到清晰度時寫 -1
        shots[slot] = one
    return {"app_build": text(meta.get("app_build")), "device_model": text(meta.get("device_model")), "shots": shots}


rejudge = grade.rejudge


_LABEL_FIRST = {"damage": 0, "print": 1, "not": 2, "faint": 3}   # 第 10 輪 K-001：「看不出來」也要搬（不在這裡的值重算時不搬）
OVERRIDES = ("not", "faint")                            # 蓋掉你原本「是傷」或印刷瑕疵的答案：原本的那一個記在 labels_was


_KIND_GROUP = {"whitening": "rim", "edge nick": "rim", "scratch-like line": "line", "pressure mark / line": "line",
               "pressure mark / dent": "line", "scratch": "line", "crease": "line"}   # 其他（白點、黑點、污漬、一片的）各自一組


def _same_thing(c0, c, value):
    """標記可以從上一次的 c0 搬到這一次的 c：同一類（傷痕對傷痕、污漬／分不出來對污漬／分不出來），同一種（線對線、角和切邊的白對白、點對點）；
    「不是」、「看不出來」和「印刷瑕疵」會讓一處不算傷，再要 c 的外框蓋住 c0 的中心（第 7e 輪審查：污漬的「不是」搬到旁邊一條傷痕線上、
    印刷白點的「印刷瑕疵」搬到旁邊的切邊缺口上）。"""
    if grade._family(c0) != grade._family(c) or _KIND_GROUP.get(c0.get("kind"), c0.get("kind")) != _KIND_GROUP.get(c.get("kind"), c.get("kind")):
        return False
    if value in ("not", "print", "faint"):
        return abs(c0["x_mm"] - c["x_mm"]) <= c["w_mm"] / 2 and abs(c0["y_mm"] - c["y_mm"]) <= c["h_mm"] / 2
    return True


def keep_labels(old, faces, labels, labels_was=None):
    """重算以後，你標過的候選 id 不見了（和別的來源合成一筆、或位置差了 0.1 mm，id 跟著變）：標記搬到同一個東西現在的那一筆。
    「同一個東西」= 上一次那一筆的外框和這一次的候選 damage.same_place（grade.merge 合併用的同一條），取中心最近的；
    那一筆自己已經有標記就不搬，幾個標記搶同一筆時「是傷」先。找不到的照舊留著（不刪你按過的）。回傳新的 labels。
    第 7e 輪：d880 背面你按了「是傷」的指甲壓痕（掃光看到的 35.0, 1.5 mm），新的遮罩讓照片也看到旁邊 30.4 mm 那條線，
    兩筆合成一筆、id 換成照片那一筆的，標記掉了，分數從 7 變 8。
    labels_was（{面: {id: 被蓋掉的答案}}）：標記搬到新的 id 時，它記的那一個跟著搬（第 10 輪 Q-020），直接改在 labels_was 裡。"""
    out = {}
    for f, lab in (labels or {}).items():
        if not isinstance(lab, dict):
            out[f] = lab
            continue
        now = ((faces or {}).get(f) or {}).get("candidates") or []
        unl = grade.unlisted((faces or {}).get(f))          # repair4：標在掃光沒列出來的記號上的（grade.unlisted）一樣搬：搬到同一個東西現在的那一筆
        ids, ids_unl = {c.get("id") for c in now}, {c.get("id") for c in unl}   # （這次列出來了就搬到候選上，還是沒列出來就搬到沒列出來的那一筆）；候選上的標記照舊
        d = ((old or {}).get("faces") or {}).get(f) or {}
        box = lambda c: all(k in c for k in ("x_mm", "y_mm", "w_mm", "h_mm"))
        was = {c.get("id"): c for c in d.get("candidates") or [] if box(c)}
        was_unl = {c.get("id"): c for c in grade.unlisted(d) if box(c) and c.get("id") not in was}
        keep = dict(lab)
        for k, v in sorted(lab.items(), key=lambda kv: _LABEL_FIRST.get(kv[1], 3)):
            mine = isinstance(k, str) and not k.startswith(grade.OWNER_PREFIX)
            c0 = was.get(k) if mine and k not in ids else None
            if c0 is None and mine and k not in ids | ids_unl:
                c0 = was_unl.get(k)
            if c0 is None or v not in _LABEL_FIRST:
                continue
            pool = now + (unl if k in was_unl else [])
            hit = [c for c in pool if c.get("id") not in keep and "w_mm" in c and same_place(c0, c, grade.PAIR_TOL_MM) and _same_thing(c0, c, v)]
            if hit:
                c = min(hit, key=lambda c: (c["x_mm"] - c0["x_mm"]) ** 2 + (c["y_mm"] - c0["y_mm"]) ** 2)
                keep.pop(k)
                keep[c["id"]] = v
                if k in ((labels_was or {}).get(f) or {}):
                    labels_was[f][c["id"]] = labels_was[f].pop(k)
        out[f] = keep
    return out


def run(scan_id, say=lambda text: None):
    """算一次掃描（正面、背面有哪一面就算哪一面），寫進 result.json 並回傳。重算時保留人工標記和實際 PSA 分數。"""
    folder, t0 = store.path(scan_id), time.time()
    old = store.load(scan_id) or {}
    undo = (old.get("compare") or {}).get("confirmed") or {}   # 「還在的算傷」是照上一次的比對標的：重算以後要重新比，先收回（存檔前做，見下面）
    store.reset(scan_id)
    shutil.rmtree(folder / "relight", ignore_errors=True)  # 會動的卡片是照上一次的候選做的：重算時丟掉，算完在背景重做（build_relight）
    result = {"id": scan_id, "version": 1, "status": "done", "created": old.get("created") or time.strftime("%Y-%m-%d %H:%M:%S"),
              "card": None, "faces": {}, "labels": old.get("labels") or {}, "ai": {}, "grade": old.get("grade") or {}}
    for face in grade.FACES:
        photo = store.upload(scan_id, face)
        if photo is None:
            continue
        try:
            d = analyse_face(photo, face, store.upload(scan_id, face + "_sweep"), folder, _card_id(result["card"]), say, scan_id)
        except Exception as e:                              # 量測模組裡沒料到的錯：這一面算失敗，另一面照算
            log.exception("掃描 %s 的 %s 計算時出錯", scan_id, face)
            d = {"ok": False, "located": False, "file": photo.name, "candidates": [], "unjudged": [], "views": [], "warnings": [],
                 "error": "計算時出錯：" + store.reason(e), "advice": "換一張照片再試；同一張照片一直出錯的話，把這張照片留著回報"}
        was = (old.get("faces") or {}).get(face) or {}
        if d.get("ok") and was.get("centering_manual") and was.get("photo_info") == d.get("photo_info") and not _no_hand_lines(d, face, was["centering_manual"]):
            d["centering_manual"] = was["centering_manual"]     # 同一張照片重算：人拉的框線留著（換了照片就不留）
        result["faces"][face] = d
        idn = d.get("identify") or {}
        if face == "front" and idn.get("face") == "front":
            result["card"] = {k: idn.get(k) for k in ("name", "number", "set_hint", "confidence", "game", "mark")}
            if d.get("official"):
                result["card"]["official"] = d["official"]          # 認卡（印刷對得上官方圖）：card_name 用它
    result["slab"] = merge_slab(result["faces"])
    if result["slab"]:
        demote_slab(result["faces"])
    if result["card"] or result["slab"]:                    # 卡名：官方資料 > 標籤上印的 > 卡面讀到的（見 card_name）
        pic, read = (result["card"] or {}).get("official"), (result["card"] or {}).get("number")
        result["card"] = card_name(result["card"], result["slab"], scan_id)
        ident = card_identity(result["card"], pic, read, (old.get("card") or {}).get("identity"))
        if ident:                                           # 第 10 輪 N-001：卡的身分（正式卡名、系列、編號）
            result["card"]["identity"] = ident
    result["capture"] = capture(scan_id)
    try:
        _session_light(scan_id, result)
    except Exception:                                       # 別筆的結果讀不到：不標，其他照算
        log.exception("掃描 %s 和同一次拍的其他卡比的時候出錯", scan_id)
    result["seconds"] = time.time() - t0
    with store.lock:                                        # 算的這幾十秒裡，人可能已經按了標記或填了分數：用最新的
        now = store.load(scan_id) or {}
        result["labels"], result["grade"] = now.get("labels") or result["labels"], now.get("grade") or result["grade"]
        was = {f: dict(w) for f, w in (now.get("labels_was") or {}).items() if isinstance(w, dict)}   # 第 10 輪 Q-020：被「不是」蓋掉的答案也留著（用鎖裡這一份：算的時候按的也在），取消時才還原得回來
        for f, ids in undo.items():
            for cid in ids:
                if result["labels"].get(f, {}).get(cid) == "damage":
                    result["labels"][f].pop(cid)
                else:                                       # 修復輪 R2-6：你後來改按了「不是」或「看不出來」：留著你的，記的那個自動「是傷」作廢
                    (was.get(f) or {}).pop(cid, None)
        _carry_reports(folder, now, result)
        result["labels"] = keep_labels(old, result["faces"], result["labels"], was)
        was = {f: {k: v for k, v in w.items() if (result["labels"].get(f) or {}).get(k) in OVERRIDES}   # 那個 id 已經不是「不是」的：記的作廢
               for f, w in was.items()}
        if any(was.values()):
            result["labels_was"] = {f: w for f, w in was.items() if w}
        store.save(scan_id, rejudge(result))
        store.clear_rerun(scan_id)                          # 新的結果存好了：重新計算的記號拿掉（store.reset 留的）
    if grade.unexamined(result["verdict"]):                 # 這一次照片不足（沒有真的檢查過）：不自動和上一次比
        return store.load(scan_id)
    same = None
    try:
        same = auto_previous(scan_id)[0]                    # 照片不足的那幾次不算（沒有真的檢查過）
        if same:                                            # 同一張卡以前掃過：自動和最近那一次比（只比，不改判定）
            say("和上一次掃描比")
            compare(scan_id, same)
    except Exception as e:                                  # 比不了（或別筆的結果讀不到）不影響這次的結果，原因留在結果裡
        log.exception("掃描 %s 和上一次比的時候出錯", scan_id)
        if same:
            store.update(scan_id, lambda r: r.update(compare={"with": same, "error": "和上一次比的時候出錯（%s）" % type(e).__name__,
                                                              "faces": {}, "confirmed": {}}))
    return store.load(scan_id)


# ---------------------------------------------------------------- 會動的卡片（result.json 寫好以後，背景裡一面一面做）

def relight_dir(scan_id, face):
    """這一面的 relight 包：out/scans/<編號>/relight/<面>/（manifest.json + 00.jpg…）。原始上傳檔不會被動到。"""
    return store.path(scan_id) / "relight" / face


def has_sweep_video(scan_id, face):
    v = store.upload(scan_id, face + "_sweep")
    return v is not None and v.suffix.lower() in relight.sweep.VIDEO_EXT and store.upload(scan_id, face) is not None


def build_relight(scan_id, face, stop=None):
    """把這一面的掃光影片做成 relight 包（tcg_grader.relight），給結果頁拖光用。判定已經寫好了，這裡不讀也不改 result.json 以外的結果。
    先寫到 relight/.tmp-<面>/，做完才換上去：頁面不會讀到做到一半的包。出錯時也留一個 usable = false 的 manifest，寫明原因，
    頁面就照今天的樣子只顯示照片。沒有掃光影片（或那一格放的是第二張照片）回傳 None。
    stop() 回 True = 有掃描在等：丟出 relight.Interrupted（暫存資料夾清掉，不留 manifest），呼叫的人之後再排一次。"""
    if not has_sweep_video(scan_id, face):
        return None
    final = relight_dir(scan_id, face)
    tmp = final.parent / (".tmp-" + face)
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        x = relight._scan_inputs(scan_id, face)
        if x is None:
            raise LookupError("這一面沒有找到卡片，影片沒有東西可以對齊")
        man = relight.build_face(x["video"], x.pop("photo"), tmp, x["corners"], x["outline"], x["candidates"], (), face, should_stop=stop)
    except relight.Interrupted:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    except Exception as e:                                  # 做不出來不影響判定：留一句原因
        log.exception("掃描 %s 的 %s 影片畫面做不出來", scan_id, face)
        shutil.rmtree(tmp, ignore_errors=True)
        if not final.parent.parent.is_dir():                # 做到一半這一筆被刪掉了：不要把資料夾建回來
            return None
        tmp.mkdir(parents=True)
        man = {"version": 1, "face": face, "usable": False, "frames": [], "peaks": {},
               "why_unusable": str(e) if type(e) is LookupError else "做的時候出了錯（判定不受影響）",
               "error_type": type(e).__name__}
        (tmp / "manifest.json").write_text(json.dumps(man, ensure_ascii=False))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    return man


# ---------------------------------------------------------------- 算完以後的動作

def _set_label(r, face, cand_id, value):
    if _corner_id(cand_id):                             # 程式沒判的角，你自己判（第 7d 輪）：有白邊／沒有
        _set_corner(r, face, cand_id, value)
        return
    c = next((c for c in (r["faces"].get(face) or {}).get("candidates") or [] if c["id"] == cand_id), None)
    if c is None:                                       # repair4：掃光沒列出來的記號（grade.unlisted）也可以標：整張卡那一頁的疑似只有這種記號時要答得了
        c = next((c for c in grade.unlisted(r["faces"].get(face)) if c.get("id") == cand_id), None)
    if c is None:
        raise store.NotFound("沒有這個候選")
    if value == "print" and not grade.printable(c):     # 角上的磨白、壓痕、刮痕不會是印刷瑕疵（第 7c 輪審查）：不收，回 400
        raise store.Invalid("這一處不會是印刷瑕疵：角上的磨白、壓痕和刮痕是磨損")
    labels = r.setdefault("labels", {}).setdefault(face, {})
    # 第 9 輪審查 R2-1：「不是」蓋掉你原本的「是傷」或印刷瑕疵時，原本的那一個記在 labels_was；取消這個「不是」就還原它（不是清成沒標）。
    # 整張卡頁面按「不是」會標在這一處每一次的 id 上，取消時不能順手把別次你標的答案也清掉。標成別的、或取消別的值時，記的那一個作廢
    # 第 10 輪 K-001：「看不出來」（faint）和「不是」一樣（OVERRIDES）；兩個之間互換時記的那一個留著
    # 修復輪 R2-1：「看不出來」蓋掉「不是」（或反過來）時，沒有更早的「是傷」／印刷瑕疵可記，就記被蓋掉的那一個：取消時還原它，不是清成沒標
    was, old = (r.get("labels_was") or {}).get(face) or {}, labels.get(cand_id)
    if value is None and old in OVERRIDES and was.get(cand_id) in _LABEL_FIRST and was.get(cand_id) != old:
        labels[cand_id] = was.pop(cand_id)
        return
    if value in OVERRIDES and old in ("damage", "print"):
        r.setdefault("labels_was", {}).setdefault(face, {})[cand_id] = old
    elif value in OVERRIDES and old in OVERRIDES and old != value and was.get(cand_id) not in ("damage", "print"):
        r.setdefault("labels_was", {}).setdefault(face, {})[cand_id] = old
    elif value not in OVERRIDES or old not in OVERRIDES:
        was.pop(cand_id, None)
    if value is None and c.get("reported"):             # 第 20 輪 Q-052：你補報的，取消「是傷」就是收回這一筆；取消別的答案就回到「是傷」
        if old == "damage":
            _drop_report(r, face, cand_id)
        else:
            labels[cand_id] = "damage"
    elif value is None:
        labels.pop(cand_id, None)
    else:
        labels[cand_id] = value


def _set_corner(r, face, key, value):
    """你自己判的角：key = "corner:TL"，value = "damage"（有白邊）、"not"（沒有）、None（取消）。
    只能標在程式沒判、也沒有確定的傷的角上（grade.corner_ask），不行的丟 store.Invalid（回 400，附原因）；取消一律可以。"""
    labels = r.setdefault("labels", {}).setdefault(face, {})
    if value is None:
        labels.pop(key, None)
        return
    if value not in grade.OWNER_VALUES:
        raise store.Invalid(CORNER_VALUE_TEXT)
    why = grade.corner_ask((r.get("faces") or {}).get(face), labels, key[len(grade.OWNER_PREFIX):])
    if why:
        raise store.Invalid(why)
    labels[key] = value


# ---------------------------------------------------------------- 你補報的傷（第 20 輪 Q-052）
#
# 程式沒列出來、你自己看到的（例如整條落在印刷字上的淺刮痕）：在卡片圖上點位置、說是什麼。它就是這一面多出來的一個候選
# （source "owner"，reported = 你點的地方和種類），加上你的「是傷」標記：判定、整張卡、清單、CSV 全部走你按「是傷」原本的那一條路。

# 種類 → 候選的 kind（grade._condition_kind 照它決定算哪一種磨損）。白的在角和切邊上是磨白，在裡面是白點
REPORT_KINDS = {"white": "white speck", "scratch": "scratch", "dent": "pressure mark / dent", "crease": "crease", "stain": "污漬"}
MAX_REPORTS = aijudge.MAX_CANDIDATES                    # 一面最多幾個：AI 複判一次送得完的個數
REPORT_OUT_MM = 0.5                                     # 點在卡片外緣外面這麼近的，當成點在切邊上（手指沒那麼準）
SMALLEST_MM = 0.2       # 量不到大小的當成這麼大：程式列過最小的（15 筆真實掃描的白邊 28 個最小 0.21 mm、白點 226 個最小 0.19 mm，不含等成績的 7 筆）


def _report_poly(d):
    return np.array(d.get("outline") or card.MM_CORNERS, np.float32)


def _view_loc(d):
    """存好的轉正圖（img/<面>_original.jpg）當成照片用的定位：卡片 mm → 圖上的像素。外緣照存的那一圈（_outline）。"""
    ppm, o, corners = d["view_ppm"], np.array(d["outline"], float), {}
    m = damage.MARGIN_MM * ppm
    for name, (cx, cy, a0) in card._ARC.items():
        a = (np.degrees(np.arctan2(o[:, 1] - cy, o[:, 0] - cx)) - a0) % 360
        i = np.argsort(a)[:int((a <= 90).sum())]
        corners[name] = {"angle_deg": a[i], "radius_mm": np.hypot(o[i, 0] - cx, o[i, 1] - cy)}
    Hinv = np.array([[ppm, 0, m], [0, ppm, m], [0, 0, 1.0]])
    return {"Hinv": Hinv, "H": np.linalg.inv(Hinv), "px_per_mm": ppm, "edge_curve": d["geom"]["edge_curve"], "corner_curve": corners,
            "edges": {s: {"edge_width_px": 1.0} for s in SIDES}}


def _report_zone(d, x, y, white):
    """這一點在哪一區，照列這種記號的那一邊分：白的照照片（damage：最外 STRIP_MM 才是角、切邊的磨白，再裡面是邊框上的白點），
    其他照掃光分區的圖（sweep._zones）。印刷框沒找到的那一邊沒有「邊框」這一區，算卡面。"""
    dx, dy = min(x, CARD_W_MM - x), min(y, CARD_H_MM - y)
    rim = not white or cv2.pointPolygonTest(_report_poly(d), (x, y), True) < damage.STRIP_MM
    if rim and max(dx, dy) < (card.CORNER_R_MM + damage.CORNER_ZONE_MM if white else relight.sweep.CORNER_MM):
        return "corner"
    if rim and (white or min(dx, dy) < relight.sweep.EDGE_ZONE_MM):
        return "edge"
    b = (d.get("zones") or {}).get("border_mm") or {}
    far = {"left": x, "right": CARD_W_MM - x, "top": y, "bottom": CARD_H_MM - y}
    return "border" if any(b.get(s) and far[s] < b[s] - 0.2 for s in SIDES) else "surface"


def _reported(folder, face, d, kind, x, y, rank, at):
    """你補報的一筆 → 候選（連同放大圖）。大小在存好的轉正圖上量（damage.measure_near；卡面不量），量不到就當成最小的（SMALLEST_MM），標 size_unknown。"""
    zone, rim = _report_zone(d, x, y, kind == "white"), False
    k = REPORT_KINDS[kind]
    if kind == "white" and zone in ("corner", "edge"):
        k, rim = "whitening", True
    c = {"id": "mine-%s-x%03d-y%03d" % (kind, round(x * 10), round(y * 10)), "zone": zone, "kind": k, "class": "stain" if kind == "stain" else "damage",
         "class_text": "你補報的", "source": "owner", "sources": ["owner"], "score": 0.0, "anomaly_strength": 0.0, "print_expected": 0.0, "glare": False, "rank": rank,
         "x_mm": x, "y_mm": y, "w_mm": SMALLEST_MM, "h_mm": SMALLEST_MM, "size_mm": SMALLEST_MM, "area_mm2": SMALLEST_MM ** 2, "size_unknown": True,
         "reported": {"kind": kind, "x_mm": x, "y_mm": y, "at": at}}
    grade.explain(c)                                    # 哪一邊、哪個角照你點的地方
    c["strength_text"] = c["print_text"] = None         # 那兩句講程式量到的，這裡沒有
    img = cv2.imread(str(folder / "img" / (face + "_original.jpg")))
    if img is None:                                     # 這一面這次沒有圖（重新計算中、算失敗）：留著，之後重算會補
        return c
    rgb, loc = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255, _view_loc(d)
    got = damage.measure_near(damage.near_maps(rgb, loc), x, y, rim) if zone != "surface" else None   # 卡面有圖案：空的地方也有 23%（1317 個點）量到東西，不量
    if got:
        c.update(got)
        del c["size_unknown"]
    c["crop"], c["crop_text"] = "%s_%s.jpg" % (face, c["id"].replace("-", "_")), "左：原圖　右：加強對比"
    (folder / "crop").mkdir(exist_ok=True)
    (folder / "crop" / c["crop"]).write_bytes(aijudge.build_views(rgb, loc, [c])["crops"][0])
    return c


def report_ask(d):
    """這一面可不可以補報：可以回傳 None，不行回傳原因（和自己判角 grade.corner_ask 同樣的限制）。"""
    if not d or not d.get("ok"):
        return "這一面沒有判，不能補報"
    if d.get("in_slab"):
        return "隔著評級盒，分不出是卡片還是塑膠上的，這裡不能補報"
    if d.get("damage_checked") is False:
        return "這一面的照片糊了，沒有檢查傷痕：重拍以後再補報"
    return None


def report(scan_id, face, kind, x_mm, y_mm):
    """你補報一處程式沒列出來的傷：(x_mm, y_mm) = 卡片上的位置（mm），kind = REPORT_KINDS 的其中一種。"""
    if kind not in REPORT_KINDS:
        raise store.Invalid("沒有這一種傷")
    r = store.load(scan_id)
    if r is None:
        raise store.NotFound("這筆掃描還沒有結果")

    def check(r):
        d = (r.get("faces") or {}).get(face)
        why = report_ask(d)
        if why:
            raise store.Invalid(why)
        if sum(bool(c.get("reported")) for c in d["candidates"]) >= MAX_REPORTS:
            raise store.Invalid("這一面已經補報了 %d 個：先收回用不到的" % MAX_REPORTS)
        return d
    d = check(r)
    if cv2.pointPolygonTest(_report_poly(d), (float(x_mm), float(y_mm)), True) < -REPORT_OUT_MM:
        raise store.Invalid("點到卡片外面了：再點一次卡片上的位置")
    x, y = float(np.clip(x_mm, 0, CARD_W_MM)), float(np.clip(y_mm, 0, CARD_H_MM))
    c = _reported(store.path(scan_id), face, d, kind, x, y, 0, time.strftime("%Y-%m-%d %H:%M:%S"))

    def change(r):
        d = check(r)
        for o in d["candidates"]:                       # 同一種的記號已經在這裡：按那一個就好，不列兩次
            if _listed(o, c):
                e = store.Invalid("這裡你已經補報過了" if o.get("reported") else "程式在這裡已經列了一個記號（%s）：點那一個，按「是傷」" % o["kind_zh"])
                e.id = o["id"]                          # 頁面直接打開那一個：收起來的小白點卡片圖上沒有畫
                raise e
        d["candidates"].append(dict(c, rank=1 + max((o.get("rank") or 0 for o in d["candidates"]), default=0)))
        r.setdefault("labels", {}).setdefault(face, {})[c["id"]] = "damage"
        rejudge(r)
    try:
        return store.update(scan_id, change)
    except store.Invalid:
        with store.lock:                                # 看現在存著的：同一個補報剛好送了兩次，先到的那一筆要用這張圖
            now = ((store.load(scan_id) or {}).get("faces") or {}).get(face) or {}
            if not any(o.get("crop") == c.get("crop") for o in now.get("candidates") or []):
                (store.path(scan_id) / "crop" / str(c.get("crop"))).unlink(missing_ok=True)
        raise


def _listed(o, c):
    """補報的 c 是不是已經列出來的 o：同一個地方（疊在一起，或 c 的中心在 o 的外框裡）、同一種（_KIND_GROUP；白點和磨白算同一種，污漬和凹點、變色的一片也算）。
    不看類別（傷痕、分不出來）：程式列的白點大多是「分不出來」。"""
    group = lambda k: {"white speck": "rim", "污漬": "stain / dent", "discoloured area": "stain / dent"}.get(k) or _KIND_GROUP.get(k, k)
    return group(o.get("kind")) == group(c["kind"]) and (same_place(o, c, grade.PAIR_TOL_MM)
                                                         or abs(c["x_mm"] - o["x_mm"]) <= o["w_mm"] / 2 and abs(c["y_mm"] - o["y_mm"]) <= o["h_mm"] / 2)


def _drop_report(r, face, cand_id):
    """拿掉你補報的一筆：候選、標記、放大圖；重算以後跟著它標在程式那一個上的「是傷」（_carry_reports）一起拿掉。"""
    d = r["faces"][face]
    c = next(c for c in d["candidates"] if c["id"] == cand_id)
    d["candidates"] = [o for o in d["candidates"] if o is not c]
    for k in ("labels", "labels_was"):
        lab = (r.get(k) or {}).get(face)
        if lab is not None:
            lab.pop(cand_id, None)
            if lab.get(c["reported"].get("also")) == "damage":
                lab.pop(c["reported"]["also"])
            if not lab:
                r[k].pop(face)
    if not r.get("labels_was", 1):
        r.pop("labels_was")
    if c.get("crop"):
        (store.path(r["id"]) / "crop" / c["crop"]).unlink(missing_ok=True)


def unreport(scan_id, face, cand_id):
    """收回你補報的一筆。程式自己列的候選不能用這個拿掉。"""
    def change(r):
        if not any(c["id"] == cand_id and c.get("reported") for c in ((r.get("faces") or {}).get(face) or {}).get("candidates") or []):
            raise store.NotFound("沒有這個補報")
        _drop_report(r, face, cand_id)
        rejudge(r)
    return store.update(scan_id, change)


def _carry_reports(folder, now, result):
    """重新計算以後，把你補報的搬到新的結果：照你點的位置在新的圖上重新量、重新切圖；標記照原本的 id 留著。"""
    for f, was in (now.get("faces") or {}).items():
        d = result["faces"].get(f)
        for c in (was or {}).get("candidates") or [] if d else ():
            if c.get("reported"):
                q, rank = c["reported"], 1 + max((o.get("rank") or 0 for o in d["candidates"]), default=0)
                new = _reported(folder, f, d, q["kind"], q["x_mm"], q["y_mm"], rank, q["at"])
                lab, twin = result["labels"].get(f) or {}, next((o for o in d["candidates"] if not o.get("reported") and _listed(o, new)), None)
                if lab.get(q.get("also")) == "damage":  # 上一次跟著標的：照這一次的重新標
                    lab.pop(q["also"])
                if twin and lab.get(c["id"]) == "damage" and twin["id"] not in lab:
                    lab[twin["id"]] = "damage"          # 這次程式也列了同一處：你已經說是傷了，不再問一次（兩筆疊在一起，算一處）
                    new["reported"]["also"] = twin["id"]
                d["candidates"].append(new)
    if result["slab"]:
        demote_slab(result["faces"])


LABEL_VALUES = ("damage", "not", "print", "faint", None)
CORNER_VALUE_TEXT = "角只能標「有白邊」或「沒有」"


def _corner_id(cand_id):
    return isinstance(cand_id, str) and cand_id.startswith(grade.OWNER_PREFIX)


def label(scan_id, face, cand_id, value):
    """人工標記：value = "damage"（是傷）、"not"（不是）、"print"（印刷瑕疵，出廠就有：不是傷，見 grade.print_rule）、
    "faint"（看不出來：掃光量得到起伏，你肉眼看不出來；不是「不是」，第 10 輪 K-001）或 None（取消）。
    cand_id 是 "corner:TL" 這種時是你自己判的角（_set_corner）：damage = 有白邊、not = 沒有。"""
    if value not in LABEL_VALUES:                       # 第 7e 輪：角的標記值不對時講角的那一句（不是通用的那一句）
        raise store.Invalid(CORNER_VALUE_TEXT if _corner_id(cand_id) else "標記的內容不對")
    def change(r):
        _set_label(r, face, cand_id, value)
        rejudge(r)
    return store.update(scan_id, change)


def adjust(scan_id, face, corners_mm=None, lines_mm=None):
    """手動框線：存下人拉的四個外角和四條印刷框線，重算置中（自動量的那一組留著）。兩個都不給 = 取消手動調整。"""
    def change(r):
        d = r["faces"].get(face)
        if not d or not d.get("ok"):
            raise store.NotFound("這一面沒有可以調整的結果")
        if corners_mm is None and lines_mm is None:
            d["centering_manual"] = None
        else:
            loc = {"Hinv": np.array(d["geom"]["Hinv"]), "edge_curve": d["geom"]["edge_curve"]}
            try:
                m = grade.manual_centering(loc, corners_mm, lines_mm)
            except ValueError as e:                     # 拉的位置不合理：訊息是給人看的
                raise store.Invalid(str(e))
            why = _no_hand_lines(d, face, m)
            if why:
                raise store.Invalid(why)
            d["centering_manual"] = m
            if d.get("in_slab") or d.get("holder"):     # 第 8 輪 Q-007：隔著塑膠，手拉的線一樣分不出切邊在凹槽的哪裡，和自動量的加同樣的 ±0.25 mm
                d["centering_manual"] = _widen(d["centering_manual"])
        rejudge(r)
    return store.update(scan_id, change)


def set_grade(scan_id, psa, company, cert):
    """卡片送評回來以後填的實際分數（這就是以後校正用的答案）。"""
    def change(r):
        r["grade"] = {"psa": psa, "company": company, "cert": cert}
    return store.update(scan_id, change)


def ai_candidates(face_result):
    """可以送給 AI 看的候選：第一張照片上看得到的（只在掃光影片或第二張照片裡看得到的，第一張上是平的，送了沒有意義）。
    你補報的沒有程式的分數，aijudge 只送分數最高的幾個：排最前面，才問得到（第 20 輪 Q-052）。"""
    return [dict(c, score=float("inf")) if c.get("reported") else c for c in face_result.get("candidates", [])
            if c.get("sources") != ["sweep"] and c.get("shots") != ["B"]]


_ASK = threading.Lock()                                 # AI 一次只問一件：連按兩下時第二次用快取，不會付兩次錢


def judge_ai(scan_id, face, heavy=None):
    """AI 複判：只在使用者按了按鈕時呼叫。只送分數最高的幾個候選的小圖（aijudge 自己切，卡片以外塗灰）。結果存進 result.json，不改判定。
    heavy：讀照片、切圖時拿著的鎖（with）；等 Claude 回答時不拿，掃描照算。Ollama 是在這台 Mac 上跑的大模型，全程拿著。"""
    r = store.load(scan_id)
    d = (r or {}).get("faces", {}).get(face)
    if not d or not d.get("ok"):
        raise store.NotFound("這一面沒有可以複判的結果")
    a = aijudge.available()
    if not a["ok"]:                                     # 不能用就不送、不存，直接說原因
        raise store.Invalid("AI 複判現在不能用：%s" % (a.get("reason") or "沒有設定"))
    spots = lambda r: [[c.get(k) for k in ("id", "x_mm", "y_mm", "w_mm", "h_mm")] for c in ai_candidates(((r or {}).get("faces") or {}).get(face) or {})]
    with _ASK:
        with heavy or contextlib.nullcontext():
            r = store.load(scan_id)                     # 等鎖的時候可能重新計算過：拿到鎖再讀一次
            d = ((r or {}).get("faces") or {}).get(face) or {}
            if not d.get("ok"):
                raise store.NotFound("這一面沒有可以複判的結果")
            cands, asked = ai_candidates(d), spots(r)
            rgb, exif = _open(store.upload(scan_id, face))
            if d.get("rotated180"):
                rgb = np.ascontiguousarray(rgb[::-1, ::-1])
            found = printmatch.locate(rgb, exif, face, scan_id, (d.get("identify") or {}).get("number")) if d.get("print_match") else None   # 外框和算的那一次同一條路
            loc, out = (found[1] if found else card.locate(rgb, exif)), None
            try:
                views = aijudge.views_for(rgb, loc, cands)
            except Exception as e:                      # 圖切不出來：和 judge 裡出錯一樣留一句原因，不送
                out = aijudge.failed(e, a)
            del rgb                                     # 等回答的時候不佔著整張照片的記憶體
            if out is None and a["provider"] == "ollama":
                out = aijudge.judge(None, None, cands, face, views=views)
        if out is None:
            out = aijudge.judge(None, None, cands, face, views=views)
    out["at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    def change(res):
        if spots(res) != asked:                         # 等回答的時候重新計算過，編號會重複用：舊的回答不能掛到別的點上
            raise store.Invalid("這一筆剛剛重新計算過，AI 看的是之前的結果，沒有存：再按一次")
        res.setdefault("ai", {})[face] = out
    return store.update(scan_id, change)


# ---------------------------------------------------------------- 和上一次掃描比（清潔後重拍：哪些不見了、哪些還在）
#
# 不能只對兩次的候選清單：清單沒列不代表東西不見了（這次比較糊、剛好在反光裡、差一點沒過門檻，都會沒列）。
# 所以每個候選都回到另一次掃描自己的像素上，在同一個位置直接量一次；量不出來的一律說「這次看不到」，不說「不見了」。
# 三張圖各量各的：photo = 照片；flat = 掃光影片的去反光合成圖；relief = 掃光影片的表面形狀證據。

CMP_PPM = VIEW_PPM            # 兩次的照片都轉正成 30 px/mm 再量（實測的兩次掃描原圖是 40 和 32 px/mm：用同一個解析度，雜訊才能比）
SWEEP_PPM = 16.0              # 掃光的圖固定是 16 px/mm（sweep.PPM）
SWEEP_EDGE_MM = 0.5           # 掃光不判最外圈 0.5 mm（sweep.EDGE_SAFE_MM）
CMP_R_MM = grade.PAIR_TOL_MM  # 兩次掃描各自定位，位置容許差 0.6 mm。實測兩次掃描都列出來的 9 個東西，位置最多差 0.42 mm
CMP_MIN_MM = 0.3              # 量的範圍至少 0.3 mm 見方（候選的外框最小只有 0.2 mm，比定位誤差還小）
CMP_NEAR_MM = 6.0             # 「附近」= 候選四周 6 mm 內、離卡片外緣一樣深（±CMP_DEPTH_MM）的位置：邊框上的點就和同一條邊框比
CMP_DEPTH_MM = 0.3
CMP_MIN_NEAR_MM2 = 1.0        # 附近可以比的面積不到 1 mm²：不量
CMP_FINE_MM = 0.08            # 先抹掉 0.08 mm 以下的雜訊再找最大值（sweep 找污漬時用 0.09 mm）
CMP_MIN_SD = 0.1              # 附近的起伏最小算 0.1 L*（8-bit 的一階是 0.4 L*）：不讓乾淨的合成圖上一點點差別變成很大的 z
CMP_SEEN_Z = 4.0              # 「看得到」= 比附近高 4 個起伏以上，而且至少高 2 L*（sweep.FLAT_DL：人眼剛好分得出）。
CMP_SEEN_DL = 2.0             # 實測：兩次真實掃描四面的邊框上、避開所有候選的空位置各 500 個，被說成「看得到」的比例
                              # 照片 0%、0.9%、0.4%、0%；去反光圖 0%、0%、1.7%、2.3%（out/build/wf3/compare/controls.txt）。
                              # 換大小、換位置再量（controls_zones.txt）：邊框 0–4.5%、最外緣 0–9.5%、卡面（有印刷圖案）8–28%，
                              # 所以卡面上的候選不用照片和去反光圖量，只看掃光的起伏（1800 個空位置 0 個超過 RELIEF_SEEN）
CMP_NONE_Z = 2.0              # 「量不到」= 不到 2 個起伏（同一批空位置的第 95 百分位是 1.1–2.0）
CMP_FADE = 5.0                # 同一個污漬在兩次掃描的照片裡，對比可以差到 4.1 倍（實測 A 點 2.5 → 10.2 L*，光線不同）。所以要說「不見了」，
                              # 上次的對比（照這次的模糊程度打折以後）要大到「就算只剩 1/5 也量得到」才算數；淡的點一律是「這次看不到」
CMP_LIGHT_DL = 6.0            # 兩次同一個位置四周的亮度差超過 6 L* = 光線不一樣（一邊罩著反光的霧）：照片不能用來說「不見了」或「新出現」。
                              # 實測背面邊框 411 個位置的亮度差分成兩群：−1～5 和 28～37。對比穩定（差不到 1.6 倍）的 4 個點亮度差都 ≤ 2.3；
                              # 對比變 4.1 倍的 A 點亮度差 13.4。6 是取在兩者中間偏保守的地方（只有這 5 個點可以定，見回報的限制）
RELIEF_SEEN = 6.0             # 掃光：同一個位置的證據 ≥ 6.0（sweep.Z_THR，偵測用的同一個門檻）= 還在
RELIEF_NONE = 3.0             # 不到 3.0（sweep.Z_GROW）而且掉到上次的 0.4 倍以下 = 不見了。實測兩段背面影片，
RELIEF_DROP = 0.4             # 兩次都在的 7 個痕跡這次／上次的比值是 0.47–1.36（確認是傷的指甲痕兩段是 0.58、0.57）
CMP_EDGE_ACROSS_MM = 1.5      # 卡邊上的點（edge、border 互相）配對：沿著邊差 CMP_R_MM 以內、垂直於邊差 1.5 mm 以內算同一個。
                              # 實測 A 點：上次判成邊框上的污漬 (1.1, 54.2)，這次判成最外緣的白邊 (−0.3, 54.5)，垂直於邊差 1.4 mm、沿邊差 0.3 mm
CMP_SWEEP_EDGE_MM = 2.5       # 離卡邊 2.5 mm 內、只有掃光看到的候選：比對不說「不見了」「新出現」。卡邊彎起來、被擋住時，影片裡的卡邊會往內移
                              # （實測最多 1.44 mm，sweep 的 EDGE_MAX_MM 只管到 1.5 mm），明暗斜帶會被報成壓痕：NEW 正面 (60.7, 42.1)、(2.2, 27.6)
                              # 離邊 2.3、2.2 mm，兩次之間卡片沒動過，卻被判成「新出現」「還在」
CMP_CONTEXT_MM = 2.0          # 並排圖：候選四周各留 2 mm
CMP_PANEL = 300               # 並排圖每格 300 px
CMP_CHOICES = 8               # 認不出是哪一張卡時，列最近 8 筆讓人挑
SHADE_KINDS = ("pressure mark / line", "stain / dent", "pressure mark / dent", "scratch", "crease")   # 光影類：照片裡看不到不代表不見了
CMP_VIEW = {"photo": "照片", "flat": "掃光影片的去反光圖", "relief": "掃光影片的表面起伏圖"}


def _comparable(r, o):
    """o 可不可以當成 r 的「上一次」：兩筆有同一面判成功，而且沒有認出是不同的卡。回傳 None（不行）或 True／False（是不是認得出同一張卡）。"""
    ok = lambda x: {f for f, d in (x.get("faces") or {}).items() if d and d.get("ok")}
    mine, theirs = _card_id(r.get("card")), _card_id(o.get("card"))
    if not ok(r) & ok(o) or (mine and theirs and mine != theirs):
        return None
    return bool(mine and mine == theirs)


def previous(scan_id):
    """可以拿來比的較早的掃描，新的在前，同一張卡（正面認出來的卡號一樣）排最前面：[{"id", "created", "card", "same", "examined"}]。

    這一筆的正面沒認出來（或只拍背面）時 same 都是 False，由人自己從這張短清單挑。
    examined = 那一次真的檢查過（判定不是「照片不足」）：自動比的只挑 examined 的（auto_previous）。
    """
    r = store.load(scan_id) or {}
    out = []
    for sid in store.all_ids():
        o = store.load_done(sid) if sid < scan_id else None
        same = _comparable(r, o) if o else None
        if same is not None:
            out.append({"id": sid, "created": o.get("created"), "card": o.get("card"), "same": same,
                        "examined": not grade.unexamined(o.get("verdict"))})
    return sorted(out, key=lambda p: not p["same"])[:CMP_CHOICES]


NO_EXAMINED = "同一張卡以前的掃描都是照片不足（沒有真的檢查過），沒有可以比的上一次"


def auto_previous(scan_id, choices=None):
    """自動比的「上一次」：同一張卡、真的檢查過（不是照片不足）的最近一筆。回傳 (id 或 None, 沒有的原因或 None)。"""
    choices = previous(scan_id) if choices is None else choices
    same = [p for p in choices if p["same"]]
    pick = next((p["id"] for p in same if p.get("examined", True)), None)
    return pick, (None if pick or not same else NO_EXAMINED)


def _outline_mask(outline, shape, ppm):
    """量到的卡片外緣（一圈點，mm）→ 和轉正圖一樣大的遮罩（uint8，1 = 卡片內）。"""
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round((np.array(outline) + damage.MARGIN_MM) * ppm).astype(np.int32)], 1)
    return m


def _disc(r_mm, ppm):
    r = max(1, int(round(r_mm * ppm)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _channel(v, ok, inside, ppm, show, relief=False):
    """一張可以量的圖：v = 值，ok = 判得了的地方，depth = 每個像素離卡片外緣多深（mm，卡片外是負的），show = 給人看的圖（只有卡片）。"""
    depth = (cv2.distanceTransform(inside, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)) / ppm
    return {"v": np.asarray(v, np.float32), "ok": ok, "depth": depth, "ppm": ppm, "show": show, "relief": relief}


def _cmp_face(scan_id, d, face):
    """這一面比對用的圖 {"photo", "flat", "relief"}。照片從原始檔重新轉正（用存檔的定位結果，不重新找卡片）；後兩張有掃光影片才有。"""
    folder, m_mm = store.path(scan_id), damage.MARGIN_MM
    rgb = load_rgb(store.upload(scan_id, face))
    if d.get("rotated180"):
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
    img, ppm = card.rectify(rgb, {"H": np.linalg.inv(np.array(d["geom"]["Hinv"])), "px_per_mm": d["px_per_mm"]}, CMP_PPM, m_mm)
    inside = _outline_mask(d["outline"], img.shape[:2], ppm)
    cell = lambda n, size: np.clip(np.floor(np.arange(n) / ppm - m_mm), 0, size - 1).astype(int)
    glare = np.array(d["zones"]["glare_grid"], bool)[np.ix_(cell(img.shape[0], int(CARD_H_MM)), cell(img.shape[1], int(CARD_W_MM)))]
    keep = cv2.dilate(inside, _disc(aijudge.MASK_OUT_MM, ppm)) > 0                     # 給人看的圖：卡片外緣外面最多留 0.4 mm，其餘塗灰
    show = np.where(keep[..., None], np.rint(img * 255), 255 * aijudge.GREY).astype(np.uint8)
    judged = (cv2.dilate(inside, _disc(damage.OUT_STRIP_MM, ppm)) > 0) & ~glare        # 白邊會落在量到的外緣外面一點；反光區不量
    out = {"photo": _channel(cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[..., 0], judged, inside, ppm, show)}
    read = lambda name, flag: cv2.imread(str(folder / "img" / ("%s_%s" % (face, name))), flag)
    alb = read("albedo.jpg", cv2.IMREAD_COLOR) if (d.get("sweep") or {}).get("ok") else None
    if alb is not None:
        alb = cv2.cvtColor(alb, cv2.COLOR_BGR2RGB)
        inside = _outline_mask(d["outline"], alb.shape[:2], SWEEP_PPM)
        L = cv2.cvtColor(alb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[..., 0]
        out["flat"] = _channel(L, cv2.erode(inside, _disc(SWEEP_EDGE_MM, SWEEP_PPM)) > 0, inside, SWEEP_PPM, alb)
        have = lambda name: (folder / "img" / ("%s_%s" % (face, name))).exists()
        z, heat = (read("sweepz.png", cv2.IMREAD_GRAYSCALE), read("sweep.jpg", cv2.IMREAD_COLOR)) if have("sweepz.png") and have("sweep.jpg") else (None, None)
        if z is not None and heat is not None:                                         # 舊版算的掃描沒有存 sweepz.png：重新計算才有
            out["relief"] = _channel(z / RELIEF_STEP, z < 255, inside, SWEEP_PPM, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), relief=True)
    return out


def _cmp_measure(ch, c, sign=0):
    """直接在一張圖上量候選 c 的位置有沒有東西。回傳 {"c", "z", "sd", "sign"}；這個位置在這張圖上判不了回傳 None。

    照片、去反光圖：每個像素的亮度減掉周圍的平均（只算判得了的像素），抹掉 CMP_FINE_MM 以下的雜訊，
    取候選外框（四周加 CMP_R_MM：兩次的定位會差一點）裡最大的值。同一個算法在「附近、離外緣一樣深」的每個位置也各算一次：
    c = 候選這裡比那些位置的中位數高多少 L*，sd = 那些位置的起伏，z = c ÷ sd。印刷的花紋到處都有，所以不會被當成東西。
    sign：+1 找比周圍亮的、−1 找比周圍暗的、0 兩個都量，回傳比較明顯的那個。
    掃光的證據圖本身就是「比周圍高幾個標準差」：c = z = 候選外框（四周加 CMP_R_MM）裡的最大值。
    """
    ppm, m_mm = ch["ppm"], damage.MARGIN_MM
    w, h = max(c["w_mm"], CMP_MIN_MM), max(c["h_mm"], CMP_MIN_MM)
    reach = max(w, h) / 2 + CMP_R_MM + CMP_NEAR_MM
    x0, y0 = max(0, int((c["x_mm"] - reach + m_mm) * ppm)), max(0, int((c["y_mm"] - reach + m_mm) * ppm))
    win = (slice(y0, int((c["y_mm"] + reach + m_mm) * ppm) + 1), slice(x0, int((c["x_mm"] + reach + m_mm) * ppm) + 1))
    v, ok, depth = ch["v"][win], ch["ok"][win], ch["depth"][win]
    cx, cy = int(round((c["x_mm"] + m_mm) * ppm)) - x0, int(round((c["y_mm"] + m_mm) * ppm)) - y0
    if not (0 <= cy < v.shape[0] and 0 <= cx < v.shape[1]):
        return None
    rx, ry = int(round((w / 2 + CMP_R_MM) * ppm)), int(round((h / 2 + CMP_R_MM) * ppm))
    box = (slice(max(0, cy - ry), cy + ry + 1), slice(max(0, cx - rx), cx + rx + 1))
    if ok[box].mean() < 0.5:                                                           # 一半以上判不了（反光、沒掃到、卡片外面）：不量
        return None
    if ch["relief"]:
        peak = float(v[box][ok[box]].max())
        return {"c": peak, "z": peak, "sd": 1.0, "sign": 1}
    m = ok.astype(np.float32)
    blur = lambda x, mm: cv2.GaussianBlur(x * m, (0, 0), mm * ppm) / np.maximum(cv2.GaussianBlur(m, (0, 0), mm * ppm), 1e-3)
    res = blur(v - blur(v, float(np.clip(min(w, h), 0.5 * damage.MED_MM, damage.SURROUND_MM))), CMP_FINE_MM)   # 「周圍」跟著候選的大小：0.3–1.5 mm
    yy, xx = np.ogrid[:v.shape[0], :v.shape[1]]
    near = ((cv2.blur(m, (2 * rx + 1, 2 * ry + 1)) >= 0.5) & (np.abs(depth - depth[cy, cx]) <= CMP_DEPTH_MM)
            & ((np.abs(xx - cx) > 2 * rx) | (np.abs(yy - cy) > 2 * ry)))               # 附近的位置：框和候選的框不重疊
    if near.sum() < CMP_MIN_NEAR_MM2 * ppm ** 2:
        return None
    best = None
    for sg in ((sign,) if sign else (1, -1)):
        stat = cv2.dilate(np.where(ok, sg * res, -1e6).astype(np.float32), np.ones((2 * ry + 1, 2 * rx + 1), np.uint8))
        base = float(np.median(stat[near]))
        sd = max(1.4826 * float(np.median(np.abs(stat[near] - base))), CMP_MIN_SD)
        one = {"c": float(stat[cy, cx]) - base, "sd": sd, "sign": sg, "bg": float(np.median(v[near]))}
        one["z"] = one["c"] / sd
        if best is None or one["z"] > best["z"]:
            best = one
    return best


def _cmp_judge(c, src, dst, sharper):
    """候選 c 是 src 那次掃描找到的，回到 dst 那次的圖上直接量。sharper = src 照片的模糊寬度 ÷ dst 的（小於 1 = dst 比較糊）。

    回傳 {"own": 在 src 自己的哪幾張圖上用同一個量法看得到, "seen": 在 dst 哪幾張圖上看得到, "gone": 哪幾張圖可以說它不在了,
          "vague": 有量到但分不出來, "light": 兩次的光線差太多, "blind": dst 有圖但這個位置判不了, "nums": {圖: {"was", "now"}}}。
    一張圖要在 src 那次自己量得出這個痕跡（own）才算數：照片看到的就比照片，掃光看到的就比掃光，不拿不同的圖互相比
    （實測：上次去反光圖看到的污漬，拿這次的照片去找，找到的是旁邊反光照出來的亮點）。
    說「不在了」的條件比「看得到」嚴很多：src 那張圖上要看得很清楚（見 CMP_FADE、RELIEF_DROP）、兩次的光線要差不多（CMP_LIGHT_DL），
    去反光圖永遠不能說不在了（實測 A、C 兩點這次的照片上明明還在，這次的去反光圖上卻是 0.1 L*）；光影類的痕跡也不能用照片說不在了。
    """
    out = {"own": [], "seen": [], "gone": [], "vague": False, "light": False, "blind": False, "nums": {}}
    hit = lambda name, m: bool(m) and (m["c"] >= RELIEF_SEEN if name == "relief" else m["z"] >= CMP_SEEN_Z and m["c"] >= CMP_SEEN_DL)
    k = float(c.get("contrast") or 0.0)                                               # 偵測時量到的對比有正負：白點只找亮的、黑點只找暗的
    sign = int(np.sign(k)) if abs(k) >= CMP_SEEN_DL and c.get("scale") != "coarse" else 0
    names = ("photo", "flat", "relief") if c.get("zone") != "surface" else ("relief",)   # 卡面有印刷的圖案：照片和去反光圖在那裡量不準（見 CMP_SEEN_Z）
    was = {name: _cmp_measure(src[name], c, sign) for name in names if name in src}
    out["own"] = [name for name in was if hit(name, was[name])]
    for name in was:
        if name not in dst:
            continue
        own = name in out["own"]
        now = _cmp_measure(dst[name], c, was[name]["sign"] if own else sign)
        out["nums"][name] = {"was": was[name], "now": now}
        if not own:
            continue
        if now is None:
            out["blind"] = True
        elif hit(name, now):
            out["seen"].append(name)
        elif name == "flat" or (name == "photo" and c.get("kind") in SHADE_KINDS):
            continue
        elif name == "photo" and abs(now["bg"] - was[name]["bg"]) > CMP_LIGHT_DL:
            out["light"] = out["vague"] = True
        elif (now["c"] < RELIEF_NONE and now["c"] < RELIEF_DROP * was[name]["c"] if name == "relief" else
              now["z"] < CMP_NONE_Z and was[name]["c"] * min(1.0, sharper ** 2) >= CMP_FADE * CMP_NONE_Z * now["sd"]):
            out["gone"].append(name)
        else:
            out["vague"] = True
    return out


def _cmp_num(name, m):
    if m is None:
        return "判不了"
    if name == "relief":
        return "起伏 %.1f" % m["c"]
    return "比周圍%s %.1f" % ("亮" if m["sign"] > 0 else "暗", m["c"]) if m["c"] >= CMP_SEEN_DL else "和周圍差不到 2"


def _cmp_text(status, twin, j, a, b):
    """一句話說明為什麼這樣判。a、b = 「找到它的那一次」和「回去量的那一次」的叫法（上次／這次）。"""
    num = lambda name, k: _cmp_num(name, j["nums"][name][k])
    if j["seen"]:
        name = j["seen"][0]
        head = "兩次的清單都有；" if twin else "%s的清單沒有列，但直接量還看得到；" % b
        return head + "%s：%s%s，%s%s" % (CMP_VIEW[name], a, num(name, "was"), b, num(name, "now"))
    if twin:
        return "兩次的清單都有"
    if status in ("gone", "new"):
        name = j["gone"][0]
        return "%s%s，%s同一個位置直接量不到（%s）。看的是%s" % (a, num(name, "was"), b, num(name, "now"), CMP_VIEW[name])
    if j["nums"] and all(n["now"] is None for n in j["nums"].values()):
        return "%s這個位置判不了（照片在這裡看不出小白點，或掃光沒掃到）" % b
    if not j["own"]:
        return "這種痕跡沒辦法直接比：在%s自己的圖上，用同一個量法也量不出來" % a
    if not [n for n in j["own"] if n in j["nums"]]:
        return "%s是掃光影片看到的；%s沒有可以比的掃光資料（沒有影片，或這一筆是舊版算的，要按「重新計算這一筆」）" % (a, b)
    name = next(n for n in j["own"] if n in j["nums"])
    if j["nums"][name]["now"] is None:
        return "%s這個位置判不了（照片在這裡看不出小白點，或掃光沒掃到）" % b
    if j["light"]:
        return "%s%s，%s%s；但兩次這裡的光線差很多（有一次罩著反光），不能直接比，所以不下結論" % (a, num("photo", "was"), b, num("photo", "now"))
    if j["own"] == ["flat"]:
        return "%s是掃光影片的去反光圖看到的（%s）；%s的去反光圖量不到，但這種圖常常拍不出還在的污漬，所以不能算消失" % (a, num(name, "was"), b)
    return "%s%s，%s%s：太淡或太糊，分不出還在不在。看的是%s" % (a, num(name, "was"), b, num(name, "now"), CMP_VIEW[name])


def _cmp_crop(c, old, new):
    """同一個位置、同一個範圍、同一個方向的兩格：左 = 上次，右 = 這次，候選的外框用角標標出來。只有卡片（卡片外面已經塗掉）。"""
    half = max(c["w_mm"], c["h_mm"]) / 2 + CMP_CONTEXT_MM
    panels = []
    for ch in (old, new):
        ppm = ch["ppm"]
        n = int(round(2 * half * ppm))
        x0, y0 = int(round((c["x_mm"] - half + damage.MARGIN_MM) * ppm)), int(round((c["y_mm"] - half + damage.MARGIN_MM) * ppm))
        p = cv2.resize(aijudge._cut(ch["show"], x0, y0, n, 128), (CMP_PANEL, CMP_PANEL),
                       interpolation=cv2.INTER_AREA if n > CMP_PANEL else cv2.INTER_CUBIC)
        k = CMP_PANEL / (2 * half)
        hw, hh = (max(c["w_mm"], CMP_MIN_MM) / 2 + 0.4) * k, (max(c["h_mm"], CMP_MIN_MM) / 2 + 0.4) * k
        aijudge._ticks(p, *(int(round(v)) for v in (CMP_PANEL / 2 - hw, CMP_PANEL / 2 - hh, CMP_PANEL / 2 + hw, CMP_PANEL / 2 + hh)))
        panels.append(p)
    return np.hstack([panels[0], np.full((CMP_PANEL, 4, 3), 255, np.uint8), panels[1]])


NEAR_TEXT = "兩次的清單在這附近都有，但兩次的圖都直接量不到，不能確定是同一個東西還在；"


def _edge_mm(c):
    return min(c["x_mm"], CARD_W_MM - c["x_mm"], c["y_mm"], CARD_H_MM - c["y_mm"])


def _sweep_edge(c):
    """離卡邊 CMP_SWEEP_EDGE_MM 內、只有掃光看到的：比對不能說它不見了或新出現（見 CMP_SWEEP_EDGE_MM）。"""
    return (c.get("sources") or [c.get("source", "photo")]) == ["sweep"] and _edge_mm(c) < CMP_SWEEP_EDGE_MM


def _twin(c, n):
    """兩次清單上的 c、n 是不是同一個位置。卡邊上的點（edge、border）垂直於邊放寬到 CMP_EDGE_ACROSS_MM：兩次會一次判成白邊、一次判成邊框上的點。"""
    if same_place(c, n, CMP_R_MM):
        return True
    side = lambda x: grade._where(dict(x, zone=None))
    if c.get("zone") not in ("edge", "border") or n.get("zone") not in ("edge", "border") or side(c) != side(n):
        return False
    along, across, size = ("y_mm", "x_mm", "h_mm") if side(c) in ("left", "right") else ("x_mm", "y_mm", "w_mm")
    sa, sb = max(c["w_mm"], c["h_mm"], 1.0), max(n["w_mm"], n["h_mm"], 1.0)
    return (abs(c[along] - n[along]) <= (c[size] + n[size]) / 2 + CMP_R_MM and abs(c[across] - n[across]) <= CMP_EDGE_ACROSS_MM
            and max(sa, sb) <= 3.0 * min(sa, sb))


def _seen(c, j):
    """直接量到還在的圖。離卡邊很近、只有掃光看到的，只認掃光的表面起伏：照片和去反光圖在那裡量到的常是卡邊的光影。"""
    return [n for n in j["seen"] if n == "relief"] if _sweep_edge(c) else j["seen"]


def _cmp_one(old_id, a, new_id, b, face, same=True):
    """比一面。a、b = 上次和這次這一面的結果；same = 認得出是同一張卡。回傳 ({"items", "counts", "notes"}, {並排圖檔名: 圖})，圖由呼叫的人存。

    「還在」一定要直接量到：上次的點在這次的圖上量得到，或這次的點在上次的圖上量得到。只是兩次的清單在同一個位置都有，
    不算還在（兩次可能是同一種假的，例如卡邊的光影；或其中一次那裡根本被遮住）。
    「不見了」「新出現」：認不出是同一張卡時不說（寶可夢卡的背面都長一樣）；離卡邊很近、只有掃光看到的也不說（見 CMP_SWEEP_EDGE_MM）。
    """
    A, B = _cmp_face(old_id, a, face), _cmp_face(new_id, b, face)
    version = lambda d: ((d.get("sweep") or {}).get("quality") or {}).get("relief_version")   # 沒有 = 第 7e 輪以前
    old_relief = "relief" in A and "relief" in B and version(a) != version(b)
    if old_relief:                                                                     # 第 7f 輪：掃光證據圖的刻度改過，兩個版本的數字不能直接比
        A.pop("relief"), B.pop("relief")
    wa, wb = a["quality"]["metrics"]["edge_width_mm"], b["quality"]["metrics"]["edge_width_mm"]
    mine = lambda d: [c for c in d["candidates"] if c.get("source") not in ("compare", "owner")]   # 你補報的（第 20 輪）不是照片上量到的：不比
    left, items, near = mine(b), [], set()

    def item(status, old, new, j, a_zh, b_zh, twin):
        c = new or old
        view = (j["seen"] or j["gone"] or [n for n in j["own"] if n in A and n in B] or ["photo"])[0]
        return {"status": status, "old": old and old["id"], "new": new and new["id"], "old_rank": old and old["rank"],
                "new_rank": new and new["rank"], "class": c["class"], "score": c["score"], "where_zh": c["where_zh"], "kind_zh": c["kind_zh"],
                "x_mm": c["x_mm"], "y_mm": c["y_mm"], "w_mm": c["w_mm"], "h_mm": c["h_mm"], "view": view, "view_zh": CMP_VIEW[view],
                "text": _cmp_text(status, twin, j, a_zh, b_zh), "nums": j["nums"], "sweep_edge": _sweep_edge(c)}

    for c in mine(a):
        twins = [n for n in left if _twin(c, n)]
        twin = min(twins, key=lambda n: np.hypot(n["x_mm"] - c["x_mm"], n["y_mm"] - c["y_mm"])) if twins else None
        j = _cmp_judge(c, A, B, wa / wb)
        j["seen"] = _seen(c, j)
        if twin and not j["seen"]:
            j2 = _cmp_judge(twin, B, A, wb / wa)                                       # 這次的點回到上次的圖上量
            j2["seen"] = _seen(twin, j2)
            if j2["seen"]:
                left.remove(twin)
                items.append(item("still", c, twin, j2, "這次", "上次", True))
                continue
            near.add(twin["id"])                                                       # 位置對得上、但兩邊都量不到：不配成一對
            twin = None
        elif twin:
            left.remove(twin)
        may_gone = j["gone"] and not j["vague"] and same and not _sweep_edge(c) and not twins
        status = "still" if j["seen"] else "gone" if may_gone else "unseen"
        items.append(item(status, c, twin, j, "上次", "這次", bool(twin)))
        if twins and not twin:
            items[-1]["text"] = NEAR_TEXT + items[-1]["text"]
        if status == "still" and not twin and c["class"] != "damage":                 # 這次的清單沒列、但還在的污漬：留一份，按「還在的算傷」時補進清單
            items[-1]["carry"] = dict(c, id="prev-" + c["id"], source="compare", sources=["compare"], shots=None)
    for n in left:
        j = _cmp_judge(n, B, A, wb / wa)
        j["seen"] = _seen(n, j)
        may_new = j["gone"] and not j["vague"] and same and not _sweep_edge(n) and n["id"] not in near
        items.append(item("still" if j["seen"] else "new" if may_new else "new_unsure", None, n, j, "這次", "上次", False))
        if n["id"] in near:
            items[-1]["text"] = NEAR_TEXT + items[-1]["text"]
    order = ("still", "gone", "new", "unseen", "new_unsure")
    items.sort(key=lambda i: (order.index(i["status"]), i["class"] == "damage", -i["score"]))
    crops = {}
    for k, i in enumerate(items):
        i["crop"] = "cmp_%s_%02d.jpg" % (face, k + 1)
        crops[i["crop"]] = _cmp_crop(i, A[i["view"]], B[i["view"]])
        if "carry" in i:
            i["carry"].update(crop=i["crop"], crop_text="左：上次　右：這次")
    notes = []
    if not same:
        notes.append("認不出是不是同一張卡（只有正面認得出卡號；同一種卡的背面都長一樣）：所以不說「不見了」或「新出現」，只說還在、看不到")
    if wb > 1.15 * wa:
        notes.append("這次的照片比上次模糊（邊緣寬 %.2f mm，上次 %.2f mm）：淡的點可能只是拍不出來，所以不會被說成「不見了」" % (wb, wa))
    if (b.get("glare_percent") or 0) >= 1:
        notes.append("這次照片有 %.0f%% 的地方看不出小白點（上次 %.0f%%）：落在裡面的照片比不了" % (b["glare_percent"], a.get("glare_percent") or 0))
    if ("flat" in A) != ("flat" in B):
        notes.append("兩次裡有一次沒有掃光影片：掃光才看得到的壓痕這次比不了")
    elif old_relief:
        notes.append("掃光看到的壓痕現在比不了：%s是舊版算的，掃光的量法後來改過，兩次的數字不能直接比。打開那一次、按「重新計算這一次」，再回來比"
                     % "、".join(n for n, x in (("上次那一筆", a), ("這一筆", b)) if version(x) != relight.sweep.RELIEF_VERSION))
    elif "flat" in A and not ("relief" in A and "relief" in B):
        notes.append("掃光看到的壓痕現在比不了：%s是舊版算的，沒有存可以比的掃光資料。到那一筆按「重新計算這一筆」，再回來比"
                     % "、".join(n for n, x in (("上次那一筆", A), ("這一筆", B)) if "relief" not in x))
    if any(i["sweep_edge"] for i in items if i["status"] in ("unseen", "new_unsure")):
        notes.append("離卡邊 %.1f mm 內、只有掃光影片看到的痕跡，不說「不見了」或「新出現」：卡邊彎起來時，影片在那裡常有假的明暗" % CMP_SWEEP_EDGE_MM)
    return {"items": items, "counts": {s: sum(i["status"] == s for i in items) for s in order}, "notes": notes}, crops


def _never_wear(d, i):
    """第 13 輪修復 P1：比對裡還在、可是不能因為擦過還在就當成傷的：影子（擦不掉也不是傷，那一段的壓痕沒有檢查）、
    外緣位置不確定的那一邊的切邊缺口（damage 的 edge_unsure：不是髒汙）。要算傷，你自己在那一點上按「是傷」。"""
    c = next((c for c in d["candidates"] if c.get("id") == i["new"]), None) if i["new"] else i["carry"]
    return bool(c) and (grade.shade(c) or bool(c.get("edge_unsure")))


def _cleaned(r, face, undo):
    """「我清潔過了：還在的算傷」：把比對裡還在的污漬／分不出來的候選標成傷（人自己已經標過的不動）；undo = 回到按之前。"""
    cmp = r.get("compare") or {}
    f = (cmp.get("faces") or {}).get(face)
    if not f:
        raise store.NotFound("這一面還沒有和上一次比過")
    d, done = r["faces"][face], cmp.setdefault("confirmed", {})
    for cid in done.pop(face, []):                                                     # 先回到按之前（重按一次不會重複加）
        if r.get("labels", {}).get(face, {}).get(cid) == "damage":
            _set_label(r, face, cid, None)
        else:                                                                          # 修復輪 R2-6：你後來改按了別的：留著你的，記的那個自動「是傷」作廢
            ((r.get("labels_was") or {}).get(face) or {}).pop(cid, None)
    d["candidates"] = [c for c in d["candidates"] if c.get("source") != "compare"]
    if undo:
        return
    done[face] = []
    for i in f["items"]:
        if i["status"] != "still" or i["class"] == "damage" or _never_wear(d, i):
            continue
        cid = i["new"] or i["carry"]["id"]
        if not i["new"]:                                                               # 這次的清單沒有這一點：補一筆，判定才算得到它
            d["candidates"].append(dict(i["carry"], rank=len(d["candidates"]) + 1))
        if not r.get("labels", {}).get(face, {}).get(cid):
            _set_label(r, face, cid, "damage")
            done[face].append(cid)


def cleaned(scan_id, face, undo=False):
    def change(r):
        _cleaned(r, face, undo)
        rejudge(r)
    return store.update(scan_id, change)


def compare(scan_id, other_id=None):
    """和較早的一次掃描比（other_id 不給 = 最近一筆認得出是同一張卡的）。結果寫進 result.json 的 "compare"，並排圖存在 crop/cmp_*.jpg。

    只比、不改判定：判定要等人按「我清潔過了：還在的算傷」（cleaned）才會變。
    """
    new = store.load_done(scan_id)
    if new is None:
        raise store.NotFound("這筆掃描還沒有結果")
    if other_id is None:
        other_id, why = auto_previous(scan_id)
        if other_id is None:
            raise store.Invalid((why + "：請自己挑一筆來比") if why else "找不到同一張卡的上一次掃描（正面的卡號要認得出來）：請自己挑一筆來比")
    old = store.load_done(other_id) if other_id < scan_id else None
    if not old or _comparable(new, old) is None:
        raise store.Invalid("這一筆不能拿來比：要是比較早的掃描、有同一面，而且不是別張卡")
    folder, same = store.path(scan_id), _comparable(new, old)
    usable = lambda d: d and d.get("ok") and d.get("damage_checked") is not False      # 照片糊了的那一面不比：量不到不代表不見了
    done = {f: _cmp_one(other_id, old["faces"][f], scan_id, new["faces"][f], f, same)
            for f in grade.FACES if usable(old["faces"].get(f, {})) and usable(new["faces"].get(f, {}))}
    faces = {f: x[0] for f, x in done.items()}
    for f in folder.glob("crop/cmp_*.jpg"):                                             # 都算完了才換掉舊的並排圖：中途出錯時舊的比對還看得到
        f.unlink()
    for _, crops in done.values():
        for name, img in crops.items():
            _save(folder / "crop" / name, img)

    def change(r):
        for f in list((r.get("compare") or {}).get("confirmed") or {}):                # 換一筆來比：上一次按的「還在的算傷」先收回
            _cleaned(r, f, True)
        r["compare"] = {"with": other_id, "with_created": old.get("created"), "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "faces": faces, "confirmed": {}}
        rejudge(r)
    return store.update(scan_id, change)
