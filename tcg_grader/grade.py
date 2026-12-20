"""判定：把量到的東西變成一句話，另外存一組數字（特徵向量）給以後對照真實 PSA 分數用。

先講清楚：目前沒有任何一張卡的真實 PSA 分數可以對照，所以這裡只有固定規則，沒有機率，也不預測分數。
判定只會是下面其中一種，每一種都附一行原因：
  insufficient   照片不足以判斷
  centering      置中最高只到 PSA N（各家門檻在 rules/centering.yaml）
  damage         有 N 處疑似傷痕要確認；或有確定的傷（state no10 的第一個原因是傷）
  clean_pending  沒有看到傷痕，但有 N 處疑似污漬要清潔後重拍再判
  clean          目前看不到擋住 PSA 10 的問題
另外每次都給一個蓋章的狀態（verdict 的 state）：no10 上不了 PSA 10（只給確定的證據，見 _decisive）、check 要先確認、
clear 看不到阻礙、insufficient 照片不足；以及照 PSA 公布的卡況描述推的上限（psa_condition，rules/psa_condition.yaml，沒有校正過）。
污漬（stain）和「污漬或小凹點分不出來」（unsure）不當成傷痕；反光區裡的東西不算；AI 的意見不影響判定。
人按了「不是」的候選不算，按了「是傷」的一定算。
"""
import numpy as np

from . import rules as rules_mod
from .damage import same_place
from .card import CARD_H_MM, CARD_W_MM, SIDES, edge_offset, homography, to_image
from .centering import _ratio

FACES = ("front", "back")
CORNERS = ("TL", "TR", "BR", "BL")
BLOCK_SCORE = 3.0       # 傷痕候選的分數到 3.0 才算進「疑似傷痕 N 處」：五張真實照片裡，看放大圖不像傷的 3 個候選是 2.01、2.07、2.66，
                        # 卡主確認的指甲壓痕在單張照片是 3.27–3.46（掃光影片裡是 7.9 和 8.6）、四個角的磨白 3.8–13.4；2.0–3.0 的照樣列在清單裡，標成「弱」
UNCHECKED = 0.5         # 一個角或一條邊有一半以上的長度沒判到（被反光、閃膜擋住，或最外圈和背景分不開）= 這裡的白邊沒檢查：
                        # back_landscape 右上角 94% 在反光裡，量到「白邊 0.0 mm」，同一張卡在另一張照片是 2.1 mm
PAIR_TOL_MM = 0.6       # 不同來源（照片、參考比對、掃光、第二張照片）相距 0.6 mm 內算同一個：和 damage.PAIR_TOL_MM 一樣
MANUAL_SIGMA_MM = 0.05  # 手動拉的線，每邊當成 ±0.05 mm：放大鏡是 4 倍，手指移一個螢幕點約 0.04 mm
NEUTRAL = {"worst": 50.0, "best": 50.0, "worst_sigma": 0.0, "best_sigma": 0.0}   # 沒拍的那一面：先當成不擋
ZH = {"front": "正面", "back": "背面", "top": "上邊", "right": "右邊", "bottom": "下邊", "left": "左邊",
      "TL": "左上角", "TR": "右上角", "BR": "右下角", "BL": "左下角"}
KIND_ZH = {"whitening": "白邊／磨白", "white speck": "白點", "dark speck": "黑點", "scratch-like line": "像刮痕的細線",
           "pressure mark / line": "壓痕或線", "pressure mark / dent": "壓痕或凹痕", "scratch": "刮痕", "crease": "摺痕或長壓痕",
           "stain / dent": "污漬或凹點", "dark mark": "深色痕跡", "discoloured area": "變色的一片", "rough patch": "粗糙的一片"}
AREA_KINDS = ("rough patch", "discoloured area")        # 這幾種是一片，不是一個點：手機上畫成半透明的區塊
LEVEL = {"高": 2, "中": 1, "低": 0}
_CLASS_RANK = {"stain": 1, "unsure": 2, "damage": 3}


# ---------------------------------------------------------------- 候選：合併、說明

def _where(c):
    """候選在哪個角或哪一邊（有些來源沒有填）。"""
    x, y = c["x_mm"], c["y_mm"]
    if c.get("zone") == "corner":
        return ("T" if y < CARD_H_MM / 2 else "B") + ("L" if x < CARD_W_MM / 2 else "R")
    d = {"left": x, "right": CARD_W_MM - x, "top": y, "bottom": CARD_H_MM - y}
    return min(d, key=d.get)


def explain(c):
    """補上給人看的文字：種類、位置，還有兩個分數因子各自是什麼意思。"""
    a, pe = float(c.get("anomaly_strength") or 0.0), float(c.get("print_expected") or 0.0)
    where = str(c.get("where") or _where(c))
    c["where"] = where
    c["kind_zh"] = KIND_ZH.get(c.get("kind"), str(c.get("kind", "")))
    if c.get("zone") == "surface":                      # 卡面中間的：直接說離左邊、上邊多遠
        c["where_zh"] = "卡面（左起 %.0f mm、上起 %.0f mm）" % (c["x_mm"], c["y_mm"])
    elif where in SIDES:
        c["where_zh"] = ZH[where] + ("（左起 %.0f mm）" % c["x_mm"] if where in ("top", "bottom") else "（上起 %.0f mm）" % c["y_mm"])
    else:
        c["where_zh"] = ZH.get(where.split("-")[0], where)
    c["strength_text"] = "和周圍差多少：%s（%.1f）" % ("很明顯" if a >= 6 else "看得出來" if a >= 3 else "很淡", a)
    c["print_text"] = "這裡本來有沒有印刷：%s（%.0f%%）" % (
        "沒有，單色的地方" if pe < 0.2 else "可能有" if pe < 0.6 else "有，多半是印刷", 100 * pe)
    c["shape"] = "area" if c.get("kind") in AREA_KINDS or c.get("area_mm2", 0) >= 4.0 else "spot"
    return c


def merge(groups):
    """把幾個來源的候選合成一張清單：同一個地方、同一類的只留分數最高的那個，其他來源記在 sources 裡。分數高的在前。

    傷痕和污漬（stain / unsure）不互相合併：污漬旁邊剛好有一個弱的傷痕候選時，兩筆都留，
    不會把污漬的高分算成傷痕（污漬不能拉低判定）。大小差很多的（整條白邊和上面的一個小點）也不算同一個。
    groups = [候選 list, ...]；每個候選要有 x_mm、y_mm、w_mm、h_mm，分數取 score（沒有就 strength、再沒有就 anomaly_strength）。
    """
    items = []
    for g in groups:
        for c in g:
            c = {k: v for k, v in c.items() if not isinstance(v, np.ndarray)}
            c["score"] = float(c.get("score", c.get("strength", c.get("anomaly_strength", 0.0))) or 0.0)
            c["sources"] = sorted(set(c.get("sources") or [c.get("source", "photo")]))
            items.append(c)
    items.sort(key=lambda c: (-c["score"], c.get("id", "")))
    kept = []
    for c in items:
        same = next((k for k in kept if (k.get("class") == "damage") == (c.get("class") == "damage")
                     and same_place(c, k, PAIR_TOL_MM)), None)
        if same is None:
            kept.append(explain(c))
            continue
        same["sources"] = sorted(set(same["sources"] + c["sources"]))
        if c.get("shots") or same.get("shots"):
            same["shots"] = sorted(set(same.get("shots", []) + c.get("shots", [])))
        if _CLASS_RANK.get(c.get("class"), 0) > _CLASS_RANK.get(same.get("class"), 0):
            same["class"], same["class_text"] = c["class"], c.get("class_text")   # 污漬和「分不出來」疊在一起：當成分不出來
    return kept


def unchecked(face):
    """這一面哪些角、哪些邊的白邊其實沒有檢查到。回傳 [{"where", "why": "glare" | "outer", "text"}]。

    glare = 一半以上被反光或閃膜擋住；outer = 最外圈和背景分不開（背景和白邊一樣亮）而且沒有量到白邊。
    沒檢查到的地方不能寫成「白邊 0.0 mm」，判定也不能說沒問題。
    """
    z, out = face.get("zones") or {}, []
    for group, names in (("corners", CORNERS), ("edges", SIDES)):
        for n in names:
            st = (z.get(group) or {}).get(n)
            if not st:
                continue
            if st.get("judged_fraction", 1.0) < UNCHECKED:
                out.append({"where": n, "why": "glare", "text": "反光或閃膜擋住，沒檢查"})
            elif st.get("outer_unjudged_fraction", 0.0) > UNCHECKED and not st.get("whitened_mm"):
                out.append({"where": n, "why": "outer", "text": "最外圈和背景分不開，沒檢查"})
    return out


# ---------------------------------------------------------------- 置中：手動框線、各家上限

def _from_widths(w, sigma):
    """四邊的邊框寬度 → 和 centering.measure 同樣的欄位（給規則表用）。"""
    lr, slr = _ratio(w["left"], w["right"], sigma, sigma)
    tb, stb = _ratio(w["top"], w["bottom"], sigma, sigma)
    left = 100 * w["left"] / (w["left"] + w["right"])
    top = 100 * w["top"] / (w["top"] + w["bottom"])
    return {"ok": True, "manual": True, "confidence": "手動",
            "sides": {s: {"ok": True, "width_mm": float(w[s]), "sigma_mm": sigma} for s in SIDES},
            "lr": lr, "lr_sigma": slr, "tb": tb, "tb_sigma": stb,
            "left_pct": float(left), "right_pct": float(100 - left), "top_pct": float(top), "bottom_pct": float(100 - top),
            "worst": max(lr, tb), "best": min(lr, tb), "worst_sigma": slr if lr >= tb else stb,
            "best_sigma": stb if lr >= tb else slr, "sigmas": {s: sigma for s in SIDES}}


def manual_centering(loc, corners_mm, lines_mm):
    """用人拉的框線重算置中。

    corners_mm：四個外角 [[x, y] × 4]（TL、TR、BR、BL），單位是「自動定位的卡片座標」mm（手機上那張轉正圖的座標）。
    lines_mm：印刷框四條線在同一個座標裡的位置 {"left": x, "right": x, "top": y, "bottom": y}。
    邊框寬度 = 新的外緣直線到印刷框線的距離，再加上自動量到的外緣彎曲量（卡片彎的時候，外緣中段不在兩個角的連線上）。
    框線交叉或寬度不是正的就丟 ValueError。回傳和 centering.measure 同樣的欄位，多了 corners_px、corners_mm、lines_mm。
    """
    c = np.asarray(corners_mm, np.float64)
    if c.shape != (4, 2) or not np.isfinite(c).all() or np.abs(c - [[0, 0], [CARD_W_MM, 0], [CARD_W_MM, CARD_H_MM], [0, CARD_H_MM]]).max() > 10:
        raise ValueError("外角的位置不對（最多只能離自動找到的角 10 mm）")
    try:
        ln = {s: float(lines_mm[s]) for s in SIDES}
    except (KeyError, TypeError, ValueError):
        raise ValueError("印刷框四條線沒有給齊")
    px = np.stack(to_image(loc["Hinv"], c[:, 0], c[:, 1]), 1)
    T = homography(px) @ np.asarray(loc["Hinv"])            # 自動的卡片座標 → 手動的卡片座標
    ax, ay = np.linspace(5.0, CARD_W_MM - 5.0, 31), np.linspace(5.0, CARD_H_MM - 5.0, 31)   # 和自動量測同一段：兩頭各留 5 mm（圓角）
    w = {"left": np.mean(to_image(T, ln["left"] + 0 * ay, ay)[0]),
         "right": CARD_W_MM - np.mean(to_image(T, ln["right"] + 0 * ay, ay)[0]),
         "top": np.mean(to_image(T, ax, ln["top"] + 0 * ax)[1]),
         "bottom": CARD_H_MM - np.mean(to_image(T, ax, ln["bottom"] + 0 * ax)[1])}
    if "edge_curve" in loc:                                 # 彎曲量沿著整條邊取平均（自動量測也是這樣；只取中點會多算，實測最多差 0.25 mm）
        for s in SIDES:
            w[s] += float(np.mean(edge_offset(loc, s, ax if s in ("top", "bottom") else ay)))
    if not all(np.isfinite(v) and 0.2 < v < 20 for v in w.values()):
        raise ValueError("框線的位置不合理：印刷框要在卡片外緣裡面")
    out = _from_widths(w, MANUAL_SIGMA_MM)
    out.update(corners_px=px.tolist(), corners_mm=c.tolist(), lines_mm=ln)
    return out


def used(face):
    """這一面現在用哪一組置中：有手動的用手動的。"""
    m = face.get("centering_manual")
    return m if m and m.get("ok") else face.get("centering")


def caps(faces, rules=None):
    """各家的置中上限。只拍一面時，沒拍的那一面先當成不擋（assumed 會寫出來）。量不到置中回傳 None。"""
    cen = {f: used(faces[f]) for f in FACES if f in faces and faces[f].get("ok")}
    cen = {f: c for f, c in cen.items() if c and c.get("ok")}
    if not cen:
        return None
    table = rules_mod.centering_caps(rules or rules_mod.load(), cen.get("front", NEUTRAL), cen.get("back", NEUTRAL))
    return {"companies": table, "measured": sorted(cen), "assumed": [f for f in FACES if f not in cen],
            "manual": [f for f in cen if cen[f].get("manual")]}


def _psa10_limits(rules):
    row = next(r for r in rules["companies"]["PSA"]["grades"] if r["grade"] == "10")
    return {"front": row["front"], "back": row["back"]}


# ---------------------------------------------------------------- 判定

def _pair(c, axis):
    a, b = ("left_pct", "right_pct") if axis == "lr" else ("top_pct", "bottom_pct")
    return "%s %.1f/%.1f" % ("左右" if axis == "lr" else "上下", c[a], c[b])


def _describe(face, c):
    return "%s%s：%s，%.1f × %.1f mm" % (ZH[face], c.get("where_zh", ""), c.get("kind_zh", ""), c["w_mm"], c["h_mm"])


def _unchecked_of(face):
    items = face.get("unchecked")
    return unchecked(face) if items is None else items


def _unchecked_text(faces, judged):
    """沒檢查到的角和邊 → 一句話（每一面、每種原因一段）。都有檢查到回傳空字串。"""
    parts = []
    for f in judged:
        items = _unchecked_of(faces[f])
        for why, text in (("glare", "被反光或閃膜擋住"), ("outer", "最外圈和背景分不開")):
            names = [ZH[i["where"]] for i in items if i["why"] == why]
            if names:
                parts.append("%s的%s%s" % (ZH[f], "、".join(names), text))
    return "；".join(parts)


def _verdict_text(result, rules=None):
    """舊版的判定（code、headline、reason、清單和註記）。verdict() 在這上面加上「上不了／要先確認／看不到阻礙／照片不足」。

    result 要有 faces（每面：ok、error、quality、centering、centering_manual、candidates、glare_percent、shots、sweep、zones）、
    caps（caps() 的結果）、labels（{面: {候選 id: "damage" | "not"}}）。
    「目前看不到問題」只有在每一張上傳的照片都判了、每一面的置中都量到、四個角和四邊都真的檢查過時才會說。
    """
    rules = rules or rules_mod.load()
    faces, labels = result.get("faces", {}), result.get("labels", {})
    judged = [f for f in FACES if faces.get(f, {}).get("ok")]
    failed = [f for f in FACES if f in faces and f not in judged]
    items = [{"kind": "unchecked", "text": "%s沒有判：%s" % (ZH[f], faces[f].get("error") or "照片不合格")} for f in failed]
    notes = [i["text"] for i in items]

    def note(kind, text):
        items.append({"kind": kind, "text": text})
        notes.append(text)
    out = {"blockers": [], "weak": [], "stains": [], "notes": notes, "note_items": items, "psa_centering_cap": None,
           "confidence": "低", "borderline": False}
    if not judged:
        why = next((faces[f].get("error") for f in FACES if f in faces and faces[f].get("error")), "沒有可以用的照片")
        return dict(out, code="insufficient", headline="照片不足以判斷", reason=why, notes=[], note_items=[])

    for f in judged:
        for c in faces[f].get("candidates", []):
            lab = labels.get(f, {}).get(c["id"])
            item = {"face": f, "id": c["id"], "score": c["score"], "text": _describe(f, c), "confirmed": lab == "damage",
                    "corner": c.get("zone") == "corner" and c.get("kind") == "whitening" and c.get("where")}
            if lab == "not":
                continue
            if lab == "damage" or (c.get("class") == "damage" and c["score"] >= BLOCK_SCORE):
                out["blockers"].append(item)
            elif c.get("class") == "damage":
                out["weak"].append(item)
            else:
                out["stains"].append(item)
    out["blockers"].sort(key=lambda b: (not b["confirmed"], -b["score"]))
    n_block, n_sure, n_stain = len(out["blockers"]), sum(b["confirmed"] for b in out["blockers"]), len(out["stains"])
    n_corner = len({(b["face"], b["corner"]) for b in out["blockers"] if b["corner"]})

    conf = [faces[f]["quality"]["confidence"] for f in judged]
    out["confidence"] = min(conf, key=LEVEL.get)
    cap = result.get("caps")
    psa = cap["companies"]["PSA"] if cap else None
    cen = {f: used(faces[f]) for f in judged}
    cen = {f: c for f, c in cen.items() if c and c.get("ok")}
    cen_text = "；".join("%s %s、%s" % (ZH[f], _pair(c, "lr"), _pair(c, "tb")) for f, c in cen.items())
    no_cen = [f for f in judged if f not in cen]                     # 有判、但印刷框找不到的面（滿版卡）：置中沒有量到
    skipped = _unchecked_text(faces, judged)
    if psa:
        out["psa_centering_cap"] = psa["grade"]

    # 一定要讓人看到的但書
    if len(judged) == 1 and len(faces) == 1:
        note("unchecked", "只看了%s，%s還沒拍" % (ZH[judged[0]], ZH["back" if judged[0] == "front" else "front"]))
    for f in no_cen:
        note("unchecked", "%s的置中量不到（%s），置中上限只看%s" % (ZH[f], (faces[f].get("centering") or {}).get("reason") or "找不到印刷框",
                                                  "、".join(ZH[x] for x in cen) or "不出來"))
    if skipped:
        note("unchecked", "沒有檢查到的地方：%s。那裡有沒有白邊不知道，不是沒有" % skipped)
    single = [ZH[f] for f in judged if faces[f].get("shots", 1) < 2 and not (faces[f].get("sweep") or {}).get("ok")]
    if single:
        note("photo", "%s只有一張照片：壓痕是光影，單張照片可能看不到，不能排除。換個光線角度再拍一張，或拍掃光影片" % "、".join(single))
    note("unchecked", "卡面圖案區和印刷框線上的小傷（刮痕、白點）單張照片分不出是印刷還是傷，目前沒有檢查；卡面的刮痕要靠掃光影片")
    for f in judged:
        g = faces[f].get("glare_percent") or 0.0
        if g >= 1:
            note("unchecked", "%s有 %.0f%% 是反光或閃膜區，那裡判不了，沒有檢查" % (ZH[f], g))
    if any(c != "高" for c in conf):
        note("photo", "照片可信度：%s（原因寫在各面的圖下面）" % "、".join("%s「%s」" % (ZH[f], c) for f, c in zip(judged, conf)))
    if n_stain:
        note("todo", "另有 %d 處疑似污漬或分不出來的小點：不算傷痕，清潔後重拍再判" % n_stain)
    if out["weak"]:
        note("todo", "另有 %d 個很弱的候選（分數不到 %.0f），列在清單最後面；這種換個角度重拍可能就不見" % (len(out["weak"]), BLOCK_SCORE))
    if cap and cap["manual"]:
        note("other", "%s的置中用的是你手動調整的框線" % "、".join(ZH[f] for f in cap["manual"]))
    note("other", "這是照固定規則的判定，還沒有用真實的 PSA 分數校正過，不是預測分數")

    damage_text = ""
    if n_block:
        corners = "（其中 %d 個角磨白）" % n_corner if n_corner else ""
        damage_text = ("有 %d 處疑似傷痕要確認" % n_block if not n_sure else
                       "你確認了 %d 處是傷" % n_sure + ("，另外還有 %d 處疑似傷痕沒確認" % (n_block - n_sure) if n_block > n_sure else ""))
        short = "另有 %d 處疑似傷痕%s" % (n_block, corners) if not n_sure else damage_text
    if psa and psa["grade"] != "10":
        lim = _psa10_limits(rules)
        over = ["%s%s，超過 PSA 10 的 %d/%d" % (ZH[f], _pair(c, "lr" if c["lr"] >= c["tb"] else "tb"), lim[f], 100 - lim[f])
                for f, c in cen.items() if c["worst"] > lim[f]]
        edge = psa["borderline"] and psa["best_case"] == "10"       # 差距在量測誤差內：不能說「只到 9」
        head = "置中在 PSA 10 的門檻邊緣，分不出 %s 還是 10" % psa["grade"] if edge else "置中最高只到 PSA %s" % psa["grade"]
        return dict(out, code="centering", borderline=bool(edge), headline=head + ("，" + short if n_block else ""),
                    reason="、".join(over) + ("；差距在量測誤差內" if edge else "") + ("。另外" + damage_text + corners if n_block else ""))
    if n_block:
        top = out["blockers"][0]["text"]
        return dict(out, code="damage", headline=damage_text + corners,
                    reason="最明顯的是 %s。看每一處的放大圖，按「是傷」或「不是」" % top)
    if not psa:
        why = next((faces[f]["centering"].get("reason") for f in judged if (faces[f].get("centering") or {}).get("reason")), "找不到印刷框")
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="置中量不到（%s）；傷痕檢查沒有發現問題" % why)
    # 到這裡 = 沒有找到擋住的東西。下面每一項都是「其實沒看完」：不能說沒問題
    if failed:
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="%s沒有判（%s），不能說沒問題；%s沒有找到傷痕" % (
                        "、".join(ZH[f] for f in failed), faces[failed[0]].get("error") or "照片不合格", "、".join(ZH[f] for f in judged)))
    if no_cen:
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="%s的置中量不到（%s），不能說置中沒問題；傷痕檢查沒有發現問題" % (
                        "、".join(ZH[f] for f in no_cen), (faces[no_cen[0]].get("centering") or {}).get("reason") or "找不到印刷框"))
    if out["confidence"] == "低":
        low = next(f for f in judged if faces[f]["quality"]["confidence"] == "低")
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="沒有找到傷痕，但%s照片看不清楚小傷痕：%s" % (
                        ZH[low], "；".join(faces[low]["quality"].get("confidence_reasons", [])[:1]) or "可信度低"))
    if skipped:
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="看得到的地方沒有找到傷痕，但%s，那裡的白邊沒有檢查到。換個角度（避開反光）或換一個和卡片邊框顏色差很多的背景再拍一張" % skipped)
    edge = "（剛好在門檻邊緣，最差的情況 PSA %s）" % psa["worst_case"] if psa["borderline"] else ""
    only = "只看%s：" % ZH[judged[0]] if len(judged) == 1 else ""      # 只判了一面時，標題就要講明
    if n_stain:
        return dict(out, code="clean_pending", headline=only + "沒看到傷痕，但有 %d 處疑似污漬要清潔後重拍" % n_stain,
                    reason="置中在 PSA 10 的範圍內%s（%s）；污漬擦掉、重拍以後還在的，就要當成傷" % (edge, cen_text))
    return dict(out, code="clean", headline=only + "目前看不到擋住 PSA 10 的問題",
                reason="置中在 PSA 10 的範圍內%s（%s），沒有找到傷痕候選" % (edge, cen_text))


STATE_TEXT = {"no10": "上不了 PSA 10", "check": "要先確認", "clear": "看不到阻礙", "insufficient": "照片不足"}
MAX_REASONS = 4
MIRROR = {"TL": "TR", "TR": "TL", "BR": "BL", "BL": "BR"}   # 背面的左上角就是正面的右上角（同一個實體的角）
_CONDITION = []


def _sources(c):
    return c.get("sources") or [c.get("source", "photo")]


def _decisive(c, lab):
    """這個候選是不是「確定擋住 PSA 10」的證據。回傳 "confirmed"（你按了是傷）、"corner"（照片上清楚的角磨白）或 None。

    只有這兩種。根據是所有真實輸入（兩筆掃描、五張照片）的實測紀錄：
    - 照片看到的角磨白、分數 ≥ BLOCK_SCORE：13 個裡有 12 個過門檻，全部在 Sylveon 背面（卡主確認四個角都是真的磨白），
      假的 0 個；皮卡丘兩面、Sylveon 正面一個角磨白候選都沒有。沒過門檻的那一個（第二次掃描左下角 2.44）留在「要確認」。
    - 不算確定的：掃光影片才看得到的痕跡（四段影片裡有三段把「沿著切邊的一條線」報成摺痕，是假的；
      指甲痕 8.56、7.87 是真的，但同一個量法分不出來）；切邊（不在角上）的白邊（第二次掃描右邊 41 mm 的 7.09
      落在卡主確認是反光的那一片裡，是假的）；照片上的壓痕或線、背面模型找到的、污漬和分不出來的點。這些都只會讓判定變成「要先確認」。
    """
    if lab == "damage":
        return "confirmed"
    if (c.get("class") == "damage" and c.get("zone") == "corner" and c.get("kind") == "whitening"
            and "photo" in _sources(c) and c["score"] >= BLOCK_SCORE):
        return "corner"
    return None


def _condition_kind(c):
    """確定的問題 → rules/psa_condition.yaml 的 kinds。正面、背面用同一套。

    「污漬或小凹點分不出來」（unsure）當成表面磨損：清潔過還在，就可能是小凹點，PSA 寫的是 surface wear。
    只有判成污漬（stain）的才算污漬：PSA 只寫了蠟漬，其他污漬推不出上限（見 yaml 的 unknown）。
    """
    if c.get("class") == "stain" or c.get("kind") == "discoloured area":
        return "stain"
    if c.get("kind") == "whitening":
        return "corner_wear" if c.get("zone") == "corner" else "edge_wear"
    if c.get("kind") == "crease":
        return "crease"
    return "surface_wear"


def _physical(face, corner):
    return MIRROR[corner] if face == "back" else corner


def psa_condition(sure, cond=None, unchecked=()):
    """照 PSA 公布的卡況描述，確定的問題最多容許到幾分。sure = [(面, 候選)]；unchecked = [(面, 角)] 沒檢查到的角。

    回傳 {"cap": 數字或 None, "cap_text": "7" 或 "≤5" 或 None, "basis", "calibrated": False}。
    cap 是上限：沒檢查到的角、推不出分數的污漬只會讓實際更低，依據裡會寫出來。這只是照文字推的上限，不是預測分數。
    """
    if cond is None:
        if not _CONDITION:
            _CONDITION.append(rules_mod.load_condition())
        cond = _CONDITION[0]
    counts, corners, unknown = {}, set(), {}
    for f, c in sure:
        k = _condition_kind(c)
        if k in cond.get("unknown", {}):
            unknown[k] = unknown.get(k, 0) + 1
        elif k == "corner_wear":
            w = c.get("where") if c.get("where") in CORNERS else _where(dict(c, zone="corner"))
            corners.add(_physical(f, w))
        else:
            counts[k] = counts.get(k, 0) + 1
    if corners:
        counts["corner_wear"] = len(corners)
    if not counts and not unknown:
        return {"cap": None, "cap_text": None, "basis": [], "calibrated": False}
    ok = lambda g, k, n: n <= g["allows"].get(k, 0)
    basis = []
    for k, n in counts.items():
        what = "%s（%d %s）" % (cond["kinds"][k], n, "個角" if k == "corner_wear" else "處")
        first = next((g for g in cond["grades"] if ok(g, k, n)), None)
        if first is None:
            basis.append("%s：PSA 6 到 10 分的描述都沒有容許這一項" % what)
            continue
        above = [g["name"] for g in cond["grades"][:cond["grades"].index(first)]]
        basis.append("%s：%s的描述不容許；最早容許的是 %s（%s）" % (what, "、".join(above) + " " if above else "", first["name"], first["says"]))
        why = cond.get("interpreted", {}).get(k)
        if why and (k != "corner_wear" or n > 2):
            basis.append(why)
    for k, n in unknown.items():
        basis.append("%s（%d 處）：%s" % (cond["kinds"][k], n, cond["unknown"][k]))
    if len(counts) > 1 and any(g.get("max_kinds") for g in cond["grades"]):
        basis.append("MINT 9 只容許其中一種小瑕疵；有兩種以上就到不了 9")
    cap = None
    if counts:
        cap = next((g["grade"] for g in cond["grades"]
                    if all(ok(g, k, n) for k, n in counts.items()) and len(counts) <= g.get("max_kinds", len(counts))), cond["floor"])
        missed = sorted({(f, w) for f, w in unchecked if _physical(f, w) not in corners}, key=lambda x: (FACES.index(x[0]), CORNERS.index(x[1])))
        if missed:
            basis.append("%s沒有檢查到（被反光擋住或和背景分不開），沒算進去，實際可能更低" % "、".join(ZH[f] + ZH[w] for f, w in missed))
        basis.append("照 PSA 的文字，卡況最多到 PSA %s（置中另外算）。這不是預測分數，還沒有用真實送評的分數校正過" % cap)
    else:
        basis.append("照 PSA 的文字，卡況上不了 PSA 10，但最多到幾分推不出來（置中另外算）。這不是預測分數")
    basis.append("依據：PSA Grading Standards（%s），%s 讀；%s" % (cond["source_urls"][0], cond["read_on"], cond["read_how"]))
    num = int(str(cap).lstrip("≤")) if cap else None
    return {"cap": num, "cap_text": cap, "basis": basis, "calibrated": bool(cond.get("calibrated"))}


def _centering_over(faces, judged, lim):
    cen = {f: used(faces[f]) for f in judged}
    return ["%s%s，PSA 10 要 %d/%d 以內" % (ZH[f], _pair(c, "lr" if c["lr"] >= c["tb"] else "tb"), lim[f], 100 - lim[f])
            for f, c in cen.items() if c and c.get("ok") and c["worst"] > lim[f]]


def verdict(result, rules=None):
    """回傳舊版的 {"code", "headline", "reason", "blockers", "weak", "stains", "notes", "psa_centering_cap", "confidence", "borderline"}，
    再加上：
      state        "no10"（有確定的證據：上不了 PSA 10）、"check"（可能擋，但證據不夠確定）、"clear"（都檢查了，沒找到）、"insufficient"（照片不足）
      state_text   蓋章的短字：上不了 PSA 10／要先確認／看不到阻礙／照片不足
      reasons      最重要的在前、最多 4 個：{"kind": centering|damage|stain|unchecked, "text", "face", "ids"}
      note_items   和 notes 同樣的句子，每句附 kind：unchecked|photo|todo|other
      psa_condition  {"cap", "basis", "calibrated": False}：照 PSA 公布的卡況描述，確定的問題最多容許到幾分
      psa_limits   {"front": 55, "back": 75}：PSA 10 的置中門檻（寬邊佔比 %）
    「上不了」只給確定的證據（_decisive），或置中超出門檻而且超出的量大於量測誤差。標題先講最強的原因，置中放在後面。
    """
    rules = rules or rules_mod.load()
    v = _verdict_text(result, rules)
    faces, labels = result.get("faces", {}), result.get("labels", {})
    judged = [f for f in FACES if faces.get(f, {}).get("ok")]
    lim = _psa10_limits(rules)
    cands = {(f, c["id"]): c for f in judged for c in faces[f].get("candidates", [])}
    sure = []
    for f in judged:
        for c in faces[f].get("candidates", []):
            lab = labels.get(f, {}).get(c["id"])
            why = None if lab == "not" else _decisive(c, lab)
            if why:
                sure.append((f, c, why))
    picked = {(f, c["id"]) for f, c, _ in sure}

    first, later = [], []
    for f in FACES:
        cs = [c for g, c, why in sure if g == f and why == "corner"]
        names = [n for n in CORNERS if any(c.get("where") == n for c in cs)]
        if cs:
            first.append({"kind": "damage", "face": f, "ids": [c["id"] for c in cs],
                          "text": "%s%s有磨白（照片上看得很清楚）" % (ZH[f], "四個角都" if len(names) == 4 else "、".join(ZH[n] for n in names))})
    mine = [(f, c) for f, c, why in sure if why == "confirmed"]
    if mine:
        fs = {f for f, _ in mine}
        first.append({"kind": "stain" if all(c.get("class") in ("stain", "unsure") for _, c in mine) else "damage",
                      "face": fs.pop() if len(fs) == 1 else None, "ids": [c["id"] for _, c in mine],
                      "text": "你確認是傷的 %d 處：%s" % (len(mine), "；".join(_describe(f, c) for f, c in mine[:2]) + ("等" if len(mine) > 2 else ""))})
    cap = result.get("caps")
    psa = cap["companies"]["PSA"] if cap else None
    over = _centering_over(faces, judged, lim)
    if psa and psa["grade"] != "10" and psa["best_case"] != "10":
        first.append({"kind": "centering", "face": None, "ids": [],
                      "text": "置中最高只到 PSA %s（%s），超出的量比量測誤差大" % (psa["grade"], "；".join(over))})
    elif psa and psa["borderline"]:
        later.append({"kind": "centering", "face": None, "ids": [],
                      "text": ("置中剛好在 PSA 10 的門檻邊緣，量測誤差內分不出 %s 還是 10（%s）" % (psa["grade"], "；".join(over)))
                      if psa["grade"] != "10" else "置中在 PSA 10 的範圍內，但剛好在門檻邊緣（最差的情況 PSA %s）" % psa["worst_case"]})
    open_ = [b for b in v["blockers"] if (b["face"], b["id"]) not in picked]
    if open_:
        groups = {}                                     # 同一面、同一個角或同一邊、同一種的放在一起講（分數高的那一組先講）
        for x in open_:
            c = cands[(x["face"], x["id"])]
            w = "surface" if c.get("zone") == "surface" else c.get("where")
            groups.setdefault((x["face"], w, c.get("kind_zh")), []).append(c)
        parts = ["%s%s的%s%s%s" % (ZH[f], ZH[w] if w in ZH else "卡面", " %d 處" % len(cs) if len(cs) > 1 else "", k,
                                   "（只有掃光影片看到）" if all(_sources(c) == ["sweep"] for c in cs) else "")
                 for (f, w, k), cs in groups.items()]
        fs = {b["face"] for b in open_}
        later.insert(0, {"kind": "damage", "face": fs.pop() if len(fs) == 1 else None, "ids": [b["id"] for b in open_],
                         "text": "還有 %d 處疑似傷痕要你看放大圖確認：%s" % (len(open_), "、".join(parts[:3]) + ("等" if len(parts) > 3 else ""))})
    if v["stains"]:
        fs = {s["face"] for s in v["stains"]}
        later.append({"kind": "stain", "face": fs.pop() if len(fs) == 1 else None, "ids": [s["id"] for s in v["stains"]],
                      "text": "%d 處疑似污漬或分不出來的小點：先不算傷，清潔後重拍，還在的才算" % len(v["stains"])})
    if v["weak"]:
        fs = {w["face"] for w in v["weak"]}
        later.append({"kind": "damage", "face": fs.pop() if len(fs) == 1 else None, "ids": [w["id"] for w in v["weak"]],
                      "text": "%d 個很弱的候選（分數不到 %.0f），換個角度重拍可能就不見" % (len(v["weak"]), BLOCK_SCORE)})
    skipped = _unchecked_text(faces, judged)
    if skipped and v["code"] != "insufficient":
        later.append({"kind": "unchecked", "face": None, "ids": [], "text": "沒有檢查到：%s" % skipped})

    if first:
        state = "no10"
    elif v["code"] == "insufficient":
        state, later = "insufficient", [{"kind": "unchecked", "face": None, "ids": [], "text": v["reason"]}] + later
    elif later:
        state = "check"
    else:
        state = "clear"
    if first and first[0]["kind"] != "centering":
        v["code"] = "damage"                            # 舊的 code 也跟著最強的原因：確定的傷排在置中前面（讀 code 的舊程式和 CSV 才不會以為是置中）
    reasons = (first + later)[:MAX_REASONS]
    v.update(state=state, state_text=STATE_TEXT[state], reasons=reasons, psa_limits=lim,
             psa_condition=psa_condition([(f, c) for f, c, _ in sure],
                                         unchecked=[(f, u["where"]) for f in judged for u in _unchecked_of(faces[f]) if u["where"] in CORNERS]))
    if state in ("no10", "check"):
        only = "（只看%s）" % ZH[judged[0]] if len(judged) == 1 else ""
        lead = first[:2] if first else later[:1]
        v["headline"] = STATE_TEXT[state] + only + "：" + "；".join(r["text"] for r in lead) + (
            "；另有 %d 處疑似傷痕要確認" % len(open_) if first and open_ else "")
        v["reason"] = "；".join(r["text"] for r in first + later) + "。" + ("看每一處的放大圖，按「是傷」或「不是」" if open_ else "")
    return v


# ---------------------------------------------------------------- 特徵向量

def features(result):
    """一次掃描 → 一列數字（欄位固定，沒有的填 None）。以後卡片送評回來，拿這些數字去對真實的 PSA 分數。"""
    faces, labels, v = result.get("faces", {}), result.get("labels", {}), result.get("verdict") or {}
    card = result.get("card") or {}
    out = {"scan_id": result.get("id"), "created": result.get("created"), "card_name": card.get("name"),
           "card_number": card.get("number"), "verdict_code": v.get("code"), "psa_centering_cap": v.get("psa_centering_cap"),
           "verdict_state": v.get("state"), "psa_condition_cap": (v.get("psa_condition") or {}).get("cap_text"),
           "n_blockers": len(v.get("blockers", [])), "n_weak": len(v.get("weak", [])), "n_stains": len(v.get("stains", []))}
    for face in FACES:
        d, p = faces.get(face) or {}, face + "_"
        ok = bool(d.get("ok"))
        q, cen, man = (d.get("quality") or {}), (d.get("centering") or {}), (d.get("centering_manual") or {})
        m, zones = q.get("metrics") or {}, d.get("zones") or {}
        cands = d.get("candidates", []) if ok else []
        dmg = [c for c in cands if c.get("class") == "damage"]
        lab = labels.get(face, {})
        out[p + "present"] = int(face in faces)
        out[p + "judged"] = int(ok)
        out[p + "quality_level"] = LEVEL.get(q.get("confidence"))
        for k in ("px_per_mm", "edge_width_mm", "edge_rms_px", "tilt_deg", "margin_mm", "contrast", "clipped"):
            out[p + k] = m.get(k)
        out[p + "bow_max_mm"] = max((abs(b) for b in (d.get("bow_mm") or {}).values()), default=None)
        for k in ("left_pct", "top_pct", "lr", "tb", "lr_sigma", "tb_sigma"):
            out[p + k] = cen.get(k) if cen.get("ok") else None
        out[p + "centering_level"] = LEVEL.get(cen.get("confidence"))
        for s in SIDES:
            out[p + "border_%s_mm" % s] = (cen.get("sides", {}).get(s) or {}).get("width_mm") if cen.get("ok") else None
        out[p + "manual_left_pct"], out[p + "manual_top_pct"] = man.get("left_pct"), man.get("top_pct")
        for group, names in (("corners", CORNERS), ("edges", SIDES)):
            zone = "corner" if group == "corners" else "edge"
            for n in names:
                st = (zones.get(group) or {}).get(n) or {}
                for k in ("whitened_mm", "whitened_fraction", "area_mm2", "mean_excess"):
                    out[p + "%s_%s_%s" % (zone, n, k)] = st.get(k)
                out[p + "%s_%s_score" % (zone, n)] = max((c["score"] for c in dmg if c.get("zone") == zone and c.get("where") == n),
                                                          default=0.0) if ok else None
        for z in ("corner", "edge", "border", "surface"):
            out[p + "n_damage_" + z] = sum(c.get("zone") == z for c in dmg) if ok else None
        out[p + "n_stain"] = sum(c.get("class") == "stain" for c in cands) if ok else None
        out[p + "n_unsure"] = sum(c.get("class") == "unsure" for c in cands) if ok else None
        out[p + "n_unjudged"] = len(d.get("unjudged", [])) if ok else None
        out[p + "damage_score_max"] = max((c["score"] for c in dmg), default=0.0) if ok else None
        out[p + "damage_score_sum"] = sum(c["score"] for c in dmg) if ok else None
        out[p + "glare_percent"] = d.get("glare_percent")
        out[p + "rough_area_mm2"] = zones.get("rough_area_mm2")
        out[p + "shots"] = d.get("shots")
        sw = (d.get("sweep") or {})
        out[p + "sweep"] = int(bool(sw.get("ok"))) if ok else None
        for k in ("swept_fraction", "checkable_fraction"):
            out[p + "sweep_" + k] = (sw.get("quality") or {}).get(k)
        out[p + "n_label_damage"] = sum(x == "damage" for x in lab.values())
        out[p + "n_label_not"] = sum(x == "not" for x in lab.values())
    return out
