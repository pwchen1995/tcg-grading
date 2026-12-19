"""一次掃描的整個流程：手機 app 的工作執行緒呼叫這裡，這裡再呼叫各個量測模組，把結果寫進 store。

順序固定、全部是固定公式，沒有任何 AI 呼叫；AI 複判（judge_ai）只有使用者按了按鈕才會跑，而且不影響判定。
每一面：讀照片 → 找卡片（上下顛倒就轉正）→ 品質 → 認卡 → 置中 → 傷痕（單張、兩張、或加掃光影片）→ 和參考比 → 畫圖。
"""
import json
import re
import subprocess
import time

import cv2
import numpy as np
import pillow_heif
from PIL import Image

from . import aijudge, card, centering, damage, grade, quality, reference, store, views
from .card import CARD_H_MM, CARD_W_MM, SIDES
from .imageio import load_rgb

pillow_heif.register_heif_opener()

FFPROBE = "/opt/homebrew/bin/ffprobe"
VIEW_PPM = 30.0       # 給手機看的轉正圖解析度 px/mm：0.1 mm = 3 px，一張約 1950 × 2700 px、1 MB 上下；候選的放大圖另外用原始解析度切
JPEG_Q = 88
MAX_CROPS = 40        # 每一面最多幫 40 個候選切放大圖
MODEL_MAX_GLARE = 10.0  # 背面反光區超過卡面 10% 就不加進背面模型：反光會被模型學成「正常」。已在模型裡的三張是 2.9%、3.2%、43%（43% 那張就是污染來源）
VIEWS = (("original", "原圖"), ("deltaE", "色差"), ("tophat", "細節"), ("relief", "浮雕"), ("roughness", "粗糙度"))
IMAGE_EXTS = (".jpg", ".heic", ".png")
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


def video_info(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,avg_frame_rate,bit_rate:stream_side_data=rotation:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=30).stdout
    info = json.loads(out)
    st = info["streams"][0]
    w, h = st["width"], st["height"]
    rot = next((abs(int(d["rotation"])) for d in st.get("side_data_list", []) if "rotation" in d), 0)
    if rot in (90, 270):
        w, h = h, w
    num, den = (float(x) for x in st["avg_frame_rate"].split("/"))
    return [["檔案", "影片 %s，%.1f MB" % (st["codec_name"], path.stat().st_size / 2**20)], ["像素", "%d × %d" % (w, h)],
            ["每秒張數", "%.0f" % (num / den)], ["長度 秒", "%.1f" % float(info["format"]["duration"])]]


def file_info(path):
    """讀不出來也不要讓上傳失敗：回傳空的。"""
    try:
        return photo_info(path) if path.suffix in IMAGE_EXTS else video_info(path)
    except Exception:
        return []


# ---------------------------------------------------------------- 讀照片、找卡片

def _open(path):
    rgb = load_rgb(path)
    with Image.open(path) as img:
        f35 = card.focal_35mm(img.getexif())
    return rgb, ({"f35": f35} if f35 else None)


def _identify(rgb, loc):
    try:
        return reference.identify(rgb, loc)
    except Exception:
        return None


def _locate_upright(rgb, exif):
    """找卡片；認得出卡片上下顛倒時把照片轉 180 度再找一次，之後所有座標的「上」都是卡片印刷的上面。"""
    loc = card.locate(rgb, exif)
    idn = _identify(rgb, loc)
    turned = bool(idn and idn["upside_down"] and (idn["face"] == "back" or idn.get("number") or idn.get("name")))
    if turned:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
        loc = card.locate(rgb, exif)
        idn = _identify(rgb, loc) or idn
    return rgb, loc, idn, turned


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
        q = quality.check(rgb, loc)
    except Exception as e:
        return None, "第二張照片用不了：%s" % (e if isinstance(e, ValueError) else "檔案打不開")
    if not q["pass"]:
        return None, "第二張照片用不了：" + "；".join(q["fail"])
    return (rgb, loc), None


def _sweep(path, rgb, loc, face):
    """掃光影片。回傳 (給 result.json 的摘要, sweep.analyse 的完整結果或 None)。任何失敗都變成一句話，不讓整次掃描失敗。"""
    try:
        from . import sweep
    except Exception as e:
        return {"ok": False, "error": "掃光模組載入不了（%s），這次只用照片判" % type(e).__name__}, None
    try:
        u8 = np.rint(rgb * 255).astype(np.uint8)
        res = sweep.analyse(str(path), reference={"image": u8, "corners": loc["corners"], "loc": loc}, face=face)
    except ValueError as e:
        return {"ok": False, "error": "掃光影片用不了：%s。請重拍一段 3–5 秒、反光慢慢掃過整張卡的影片" % e}, None
    except Exception as e:
        return {"ok": False, "error": "掃光分析失敗（%s），這次只用照片判" % type(e).__name__}, None
    q = res["quality"]
    sides = "、".join("%s %.0f%%" % (ZH[s], 100 * v) for s, v in (q.get("border_checkable") or {}).items() if v is not None)
    text = "反光掃過卡面的 %.0f%%；其中沒有印刷圖案、判得了壓痕的地方約佔卡面 %.0f%%" % (
        100 * q["swept_fraction"], 100 * q["checkable_fraction"]) + ("；邊框判得了的比例：" + sides if sides else "")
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


# ---------------------------------------------------------------- 一面

def analyse_face(photo, face, extra=None, folder=None, card_id=None, say=lambda text: None):
    """算一面。photo = 照片路徑；extra = 同一面的掃光影片或第二張照片（可以沒有）；folder = 這次掃描的資料夾（圖存這裡）。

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
        return dict(out, error="這個檔案打不開，不是完整的照片", advice="重新選一次照片再傳")
    try:
        rgb, loc, idn, turned = _locate_upright(rgb, exif)
    except ValueError as e:
        return dict(out, error=str(e), advice="把整張卡片拍進畫面，四邊外面都留一點背景；背景和卡片邊框的顏色不要太接近")
    q = quality.check(rgb, loc)
    out.update(located=True, rotated180=turned, px_per_mm=loc["px_per_mm"], bow_mm=loc["bow_mm"], quality=q,
               geom={"Hinv": loc["Hinv"], "edge_curve": loc["edge_curve"]}, outline=_outline(loc), view_ppm=min(VIEW_PPM, loc["px_per_mm"]),
               identify={k: v for k, v in (idn or {}).items() if k != "text_lines"} or None)
    if idn and idn["face"] and idn["face"] != face:
        out["warnings"].append("這張看起來是%s，卻放在「%s」那一格：置中門檻會套錯，請確認" % (ZH[idn["face"]], name))
    if not q["pass"]:
        out["views"] = _render_views(rgb, loc, folder, face, VIEWS[:1])
        return dict(out, error="照片不合格：" + "；".join(q["fail"]), advice="照上面的原因重拍一張", seconds=time.time() - t0)

    say(name + "：量置中")
    cen = centering.measure(rgb, loc, face="back" if face == "back" else None)
    out["centering"] = cen
    if cen["ok"]:
        out["frame_quad"] = _frame_quad(cen)
        out["warnings"] += cen.get("warnings", [])

    say(name + "：找傷痕")
    second, why = (None, None)
    video = extra if extra is not None and extra.suffix not in IMAGE_EXTS else None
    if extra is not None and video is None:
        second, why = _second_still(extra, rgb, loc)
        if why:
            out["warnings"].append(why)
    dmg = damage.detect_pair(rgb, loc, second[0], second[1], face) if second else damage.detect(rgb, loc, face)
    out["shots"] = 2 if second else 1
    groups = [dmg["candidates"], dmg["stains"]]
    unjudged = list(dmg["unjudged"])
    grid = np.array(dmg["zones"]["glare_grid"], bool)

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
    except Exception as e:
        ref = {"source": None, "detail": None, "align": None, "trusted": False, "notes": ["參考比對失敗（%s），這次沒有用到參考" % type(e).__name__]}
    out["reference"] = ref

    sweep_views, sw = {}, None
    if video is not None:
        say(name + "：分析掃光影片（約 30 秒）")
        out["sweep"], sw = _sweep(video, rgb, loc, face)
        if sw:
            groups += [sw["candidates"], sw["stains"]]
            sweep_views = {c["id"]: (c["view_lit"], c["view_flat"]) for c in sw["candidates"] + sw["stains"]}
            out["warnings"] += out["sweep"]["warnings"]
        else:
            out["warnings"].append(out["sweep"]["error"])

    merged = grade.merge(groups)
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
    out["unjudged"] = grade.merge([unjudged, hidden])
    grid = grid | ref_grid
    out["glare_percent"] = 100.0 * float(grid.mean())
    out["zones"] = {"glare_grid": grid.astype(np.uint8), "corners": dmg["zones"]["corners"], "edges": dmg["zones"]["edges"],
                    "border_mm": dmg["zones"]["border_mm"], "rough": rough, "rough_area_mm2": float(sum(z["area_mm2"] for z in rough))}
    out["damage_notes"] = dmg["summary"]["notes"]

    say(name + "：畫圖")
    out["views"] = _render_views(rgb, loc, folder, face, VIEWS) + (_sweep_views(sw, folder, face) if sw else [])
    _crops(rgb, loc, cands, sweep_views, folder, face, second)

    if face == "back" and idn and idn["face"] == "back":                               # 先比對、後加進模型：這張卡自己的傷才不會先被當成「正常」
        if card_id is None:                                                            # 不知道是哪一張卡：同一張卡重掃幾次會被算成幾張不同的卡
            out["back_model"] = {"added": False, "why": "這次沒有認出正面是哪一張卡（沒拍正面，或卡名、編號讀不出來），不加進背面模型"}
        elif out["glare_percent"] >= MODEL_MAX_GLARE:
            out["back_model"] = {"added": False, "why": "反光區佔 %.0f%%，太多了，沒有加進背面模型" % out["glare_percent"]}
        else:
            try:
                out["back_model"] = reference.update_back_model(rgb, loc, card_id)
            except Exception as e:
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


def rejudge(result):
    """置中上限、判定、特徵向量：量測結果、人工標記或手動框線改了以後重算。"""
    result["caps"] = grade.caps(result["faces"])
    result["verdict"] = grade.verdict(result)
    result["features"] = grade.features(result)
    return result


def run(scan_id, say=lambda text: None):
    """算一次掃描（正面、背面有哪一面就算哪一面），寫進 result.json 並回傳。重算時保留人工標記和實際 PSA 分數。"""
    folder, t0 = store.path(scan_id), time.time()
    old = store.load(scan_id) or {}
    store.reset(scan_id)
    result = {"id": scan_id, "version": 1, "status": "done", "created": old.get("created") or time.strftime("%Y-%m-%d %H:%M:%S"),
              "card": None, "faces": {}, "labels": old.get("labels") or {}, "ai": {}, "grade": old.get("grade") or {}}
    for face in grade.FACES:
        photo = store.upload(scan_id, face)
        if photo is None:
            continue
        try:
            d = analyse_face(photo, face, store.upload(scan_id, face + "_sweep"), folder, _card_id(result["card"]), say)
        except Exception as e:                              # 量測模組裡沒料到的錯：這一面算失敗，另一面照算
            d = {"ok": False, "located": False, "file": photo.name, "candidates": [], "unjudged": [], "views": [], "warnings": [],
                 "error": "計算時出錯（%s：%s）" % (type(e).__name__, str(e)[:120]), "advice": "換一張照片再試；同一張照片一直出錯的話，把這張照片留著回報"}
        was = (old.get("faces") or {}).get(face) or {}
        if d.get("ok") and was.get("centering_manual") and was.get("photo_info") == d.get("photo_info"):
            d["centering_manual"] = was["centering_manual"]     # 同一張照片重算：人拉的框線留著（換了照片就不留）
        result["faces"][face] = d
        idn = d.get("identify") or {}
        if face == "front" and idn.get("face") == "front":
            result["card"] = {k: idn.get(k) for k in ("name", "number", "set_hint", "confidence")}
    result["seconds"] = time.time() - t0
    with store.lock:                                        # 算的這幾十秒裡，人可能已經按了標記或填了分數：用最新的
        now = store.load(scan_id) or {}
        result["labels"], result["grade"] = now.get("labels") or result["labels"], now.get("grade") or result["grade"]
        store.save(scan_id, rejudge(result))
    return store.load(scan_id)


# ---------------------------------------------------------------- 算完以後的動作

def label(scan_id, face, cand_id, value):
    """人工標記：value = "damage"（是傷）、"not"（不是）或 None（取消）。"""
    def change(r):
        if face not in r["faces"] or not any(c["id"] == cand_id for c in r["faces"][face]["candidates"]):
            raise KeyError("沒有這個候選")
        labels = r.setdefault("labels", {}).setdefault(face, {})
        if value is None:
            labels.pop(cand_id, None)
        else:
            labels[cand_id] = value
        rejudge(r)
    return store.update(scan_id, change)


def adjust(scan_id, face, corners_mm=None, lines_mm=None):
    """手動框線：存下人拉的四個外角和四條印刷框線，重算置中（自動量的那一組留著）。兩個都不給 = 取消手動調整。"""
    def change(r):
        d = r["faces"].get(face)
        if not d or not d.get("ok"):
            raise KeyError("這一面沒有可以調整的結果")
        if corners_mm is None and lines_mm is None:
            d["centering_manual"] = None
        else:
            loc = {"Hinv": np.array(d["geom"]["Hinv"]), "edge_curve": d["geom"]["edge_curve"]}
            d["centering_manual"] = grade.manual_centering(loc, corners_mm, lines_mm)
        rejudge(r)
    return store.update(scan_id, change)


def set_grade(scan_id, psa, company, cert):
    """卡片送評回來以後填的實際分數（這就是以後校正用的答案）。"""
    def change(r):
        r["grade"] = {"psa": psa, "company": company, "cert": cert}
    return store.update(scan_id, change)


def ai_candidates(face_result):
    """可以送給 AI 看的候選：第一張照片上看得到的（只在掃光影片或第二張照片裡看得到的，第一張上是平的，送了沒有意義）。"""
    return [c for c in face_result.get("candidates", []) if c.get("sources") != ["sweep"] and c.get("shots") != ["B"]]


def judge_ai(scan_id, face):
    """AI 複判：只在使用者按了按鈕時呼叫。只送分數最高的幾個候選的小圖（aijudge 自己切，卡片以外塗灰）。結果存進 result.json，不改判定。"""
    r = store.load(scan_id)
    d = (r or {}).get("faces", {}).get(face)
    if not d or not d.get("ok"):
        raise KeyError("這一面沒有可以複判的結果")
    a = aijudge.available()
    if not a["ok"]:                                     # 不能用就不送、不存，直接說原因
        raise ValueError("AI 複判現在不能用：%s" % (a.get("reason") or "沒有設定"))
    rgb, exif = _open(store.upload(scan_id, face))
    if d.get("rotated180"):
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
    out = aijudge.judge(rgb, card.locate(rgb, exif), ai_candidates(d), face)
    out["at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    def change(res):
        res.setdefault("ai", {})[face] = out
    return store.update(scan_id, change)
