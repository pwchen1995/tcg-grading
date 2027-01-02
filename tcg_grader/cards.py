"""收藏：一張實體卡 = 一張「卡片」，一張卡有很多次掃描（設計稿 out/design/collection/PORTING.md）。

存在 out/cards.json（和 out/scans 放一起；測試和試用伺服器跟著 store.ROOT 走），整個檔案先寫暫存檔再換名字：
  {"version": 1, "next_no": 下一個入藏編號, "cards": [卡片…], "tray": [還沒歸位的掃描 id…], "migrated": {搬家的紀錄}}
  卡片 = {id, no, name, sub, name_by, scans: [掃描 id…], stage, sent_at, psa, note, created, updated, frozen_estimate?}
    frozen_estimate  你記實際分數或按「我寄出了」那一刻整張卡的估計 {text, low, high, kind, scans, at, through_slab}：
                     兩件事先發生的那一次寫一次，之後不再改；這個欄位出現以前就記了分數的卡沒有（讀的時候不補）
    no      入藏編號 Nº 1：收下掃描的那一刻（accept，還沒開始算）就給，照 next_no 往上，可以抄在貼紙上貼實卡。不重編、不重用
    joined  併進來的卡（第 28 輪）：[{at, from: 那張原本的整筆, into: 這張併之前的整筆, after: 剛併好的整筆, pos}]，還原（unmerge）靠它；
            被併掉的號碼、id 照樣找得到這張（_find）
    copy    同一個印刷的第幾張 {"of": 哪一組, "n": 第幾張, "print": 給的那時這張是哪一個印刷（_print_of）}：照掃描的先後給，給了就不改，只有這張自己改成別的印刷才換；
            刪掉第 1 張，第 2 張還是第 2 張，號碼不補
    copy_note  你給這一張的短註記（「左邊那張」）；sure_same = 你說過是同一張的那幾次掃描（不再提醒）
  另外 copies = {哪一組: 用到第幾張}；not_same = [[號碼, 號碼]…]（你說過不是同一張的，不再提醒）。tray 第 28 輪以後一直是空的，留著給舊的程式讀
    stage   scanned 待決定｜send 值得送評｜fix 先處理｜skip 不送｜sent 已寄出｜back PSA 回來了
    psa     {grade, at, cert, grader, source: "label"（評級盒標籤上讀到的）|"typed"（使用者填的）} 或 null
每次掃描的 result.json 不動，卡片只記 id。卡片上的分數只用 result.json 裡有的（verdict.predicted，舊的結果只有 psa_condition.cap）。

規則（和設計稿的 pred()/whyLines()/nextActions() 同一套，首頁一次 GET /api/cards 拿完）：
  判得出來的掃描 = verdict.predicted.low 有值，或 psa_condition.cap 有值；還在算的不算。
  最近一次判得出來的有 predicted → 「預估 low–high」；沒有 → 只用 cap「最多 8」；幾次的 cap 不一樣 → 「最多 7–8」。
  判得出來的幾次結果不一樣 → 多一行「2 次結果不同：…（照最近一次）」。最近一次判不了 → 分數不變，多一行為什麼沒算。
  「要重拍」只在重拍有用時出現：一次都判不了，或之前有機會 10、最近一次又判不了。
"""
import copy
import json
import math
import os
import re
import shutil
import threading
import time
import unicodedata

from tcg_grader import reference, store
from tcg_grader.runlog import log

FACES = ("front", "back")
FACE_ZH = {"front": "正面", "back": "背面"}
CORNERS = ("TL", "TR", "BR", "BL")
CORNER_ZH = {"TL": "左上角", "TR": "右上角", "BR": "右下角", "BL": "左下角"}
STAGES = {"scanned": "待決定", "send": "值得送評", "fix": "先處理", "skip": "不送", "sent": "已寄出", "back": "PSA 回來了"}
GROUPS = (("10", "有機會 10"), ("9", "最多到 9"), ("8", "8 以下"), ("q", "還看不清"), ("graded", "已鑑定"))
GRADERS = ("PSA", "BGS", "CGC", "SGC", "TAG")
CERT_RE = re.compile(r"^[A-Za-z0-9-]{0,20}$")
CARD_ID_RE = re.compile(r"^c\d{3,6}$")
DATE_RE = re.compile(r"^\d{4}-\d\d-\d\d( \d\d:\d\d(:\d\d)?)?$")
BLOCK_SCORE = 3.0                                       # 角的候選分數 3 以上才算「磨白」（設計稿同一條線）
MAX_NOTE, MAX_COPY_NOTE = 2000, 30
NO_NAME = "還不知道卡名"
BROKEN_TEXT = "收藏的紀錄檔壞了，備份也不能用：我用全部的掃描重新排了一次，編號重新給（和貼紙可能對不上），送評狀態、實際分數、筆記要重填（壞掉的檔案另外留了一份）"
NUMBERED_TEXT = "每一張卡都有自己的編號（Nº），寫在貼紙上就認得出是哪一張。同名的不再自動放在一起；原本就放在一起的沒有動"
RESTORED_TEXT = "收藏的紀錄檔壞了：我用最近一次的備份接回來了，編號、送評狀態、分數、筆記都在（壞掉的檔案另外留了一份）"
SLAB_REF_TEXT = "隔著評級盒看到的，可能是塑膠上的灰塵、刮痕或反光，只供參考"
LIVE_TEXT = "現在的程式算的（記分數的當時沒有存）"       # 沒有存下當時的估計（frozen_estimate）時，「當初」那一欄改講這一句
FAILED_WHY = "沒有算成（%s），沒有算進來：打開那一次按「重新計算」"
LOST_WHY = "重新計算被中斷，結果不完整，沒有算進來：打開那一次按「重新計算」"
BROKEN_WHY = "結果檔壞了，沒有算進來：打開那一次按「重新計算」"
BROKEN_RESULT_TEXT = "這一次的結果檔壞了（壞掉的那一份另外留著）。按「重新計算」再算一次。"
LOST_TEXT = "上一次重新計算被中斷，結果不完整。按「重新計算」再算一次。"   # 和 phone_server.LOST_TEXT 同一句（第 8 輪審查 R2-3）
RUNNING = lambda scan_id: False                         # 這一筆正在排隊或在算（phone_server 換成看它的工作清單）：重新計算的記號還在、沒有工作 = 被中斷了

LOCK = threading.RLock()                                # 讀改寫 cards.json 的時候拿著（兩個請求同時改也不會互相蓋掉）
_CACHE = {}                                             # 掃描 id → ((mtime_ns, size), 摘要)：result.json 沒變就不重讀
_MERGE = {}                                             # 卡片的掃描 id（照時間）→ (每一筆 result.json 的 (mtime_ns, size), grade.card_merge 的結果)


def cards_file():
    return store.ROOT.parent / "cards.json"


def mirror_file():
    """cards.json 每寫一次就跟著寫的備份：檔案壞了、不見了從這裡接回來，貼在實卡上的編號才對得上。"""
    return store.ROOT.parent / "cards.mirror.json"


def calibration_file():
    return store.ROOT.parent / "calibration.jsonl"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- 卡名

def norm_name(name):
    """比對用的卡名：大小寫、空白、標點不算；OCR 把 ex 讀成 CX 的算同一個（Umbreonex = UmbreonCX = Umbreon ex）。"""
    s = unicodedata.normalize("NFKC", name or "").lower()
    s = re.sub(r"[^0-9a-z\u3040-\u30ff\u3400-\u9fff]", "", s)
    return re.sub(r"(?<=[a-z]{3})cx$", "ex", s)


def pretty_name(name):
    """給人看的卡名：OCR 黏在一起的 ex（Umbreonex、UmbreonCX）分開寫成「Umbreon ex」。"""
    s = re.sub(r"\s+", " ", (name or "").strip())
    m = re.fullmatch(r"(.*[a-z])(ex|EX|cx|CX)", s)
    if m and len(m.group(1)) >= 3 and " " not in m.group(1)[-1:]:
        return m.group(1) + " ex"
    return s


# ---------------------------------------------------------------- 一次掃描的摘要（只讀 result.json）

def _corner_status(r, in_slab):
    """四個角各自的狀態：k = dmg 磨白（候選分數 3 以上）｜weak 輕微｜unk 看不清楚｜ok 沒有磨白｜excluded 程式量到、你說不是｜slab 隔著評級盒（只供參考）。
    沒拍的那一面是 None。照片糊了、那一面沒判的四個角都是 unk（不說成沒有磨白）。"""
    v = r.get("verdict") or {}
    try:                                                # 你自己判的角（第 7d 輪）：沒有 = 這個角算看過、有白邊 = 確定的磨白
        from tcg_grader import grade
        faces = grade.with_owner(r).get("faces") or {}
        label_of, undecided = grade.label_of, grade.undecided
    except Exception:
        log.exception("你自己判的角套不上去")
        faces = r.get("faces") or {}
        label_of, undecided = (lambda labels, f, c: None), (lambda c: False)
    out = {}
    for f in FACES:
        d = faces.get(f)
        if not d:
            out[f] = None
            continue
        if not d.get("ok") or d.get("damage_checked") is False or (d.get("quality") or {}).get("blurry"):
            out[f] = {k: {"k": "unk"} for k in CORNERS}
            continue
        if in_slab:
            out[f] = {k: {"k": "slab", "text": SLAB_REF_TEXT} for k in CORNERS}
            continue
        st = {k: {"k": "ok"} for k in CORNERS}
        for u in _unchecked(d, v, f):                   # 反光擋住、和背景分不開、滿版卡的角（不能說乾淨）：看不清楚，不是沒有
            if u.get("where") in st:
                st[u["where"]] = {"k": "unk", "why": u.get("why"), "text": u.get("text")}
        for k, val in (d.get("owner_corners") or {}).items():
            if val == "not":
                st[k] = {"k": "ok", "by": "owner"}      # 你看放大圖說沒有
        for c in d.get("candidates") or []:             # 修復（第 12 輪審查 R12-2）：你按了「看不出來」、不算的角磨白：自己一種（faint），不寫成沒有磨白
            if (c.get("zone") == "corner" and c.get("kind") == "whitening" and st.get(c.get("where"), {}).get("k") == "ok"
                    and "by" not in st[c["where"]] and label_of(r.get("labels"), f, c) == "faint"):
                st[c["where"]] = {"k": "faint"}         # 照樣算的（照片上量得很清楚，grade.faint_overruled）label_of 是 None，下面照磨白算
        for c in d.get("candidates") or []:             # 第 13 輪：程式量到、你按了「不是」的角：不算傷，自己一種（excluded，by not；第 13b 輪），不寫成程式看過沒有磨白
            if (c.get("zone") == "corner" and c.get("kind") in ("whitening", "edge nick") and st.get(c.get("where")) == {"k": "ok"}
                    and label_of(r.get("labels"), f, c) == "not"):
                st[c["where"]] = {"k": "excluded", "by": "not"}
        # 第 13 輪 R13-1、R13-4：照片上是白的，可是可能是切邊的反光（或滿版卡的印刷）：分數再高也不是確定的磨白
        why = {c.get("id"): "art" if c.get("art_unknown") else "glint" for c in d.get("candidates") or [] if undecided(c)}
        for kind in ("weak", "blockers"):
            for b in v.get(kind) or []:
                k, score = b.get("corner"), b.get("score")
                if b.get("face") != f or k not in CORNER_ZH or not isinstance(score, (int, float)):
                    continue
                cur = st[k]
                if b.get("id") in why and not b.get("confirmed"):
                    if cur["k"] != "dmg":
                        st[k] = {"k": "weak", "score": round(score, 1), "text": b.get("text"), "why": why[b["id"]]}
                elif kind == "blockers" and (score >= BLOCK_SCORE or b.get("confirmed")):   # 你確認的（含你自己判的角）
                    if cur["k"] != "dmg" or score > cur.get("score", 0):
                        st[k] = {"k": "dmg", "score": round(score, 1), "text": b.get("text")}
                elif cur["k"] != "dmg":
                    st[k] = {"k": "weak", "score": round(score, 1), "text": b.get("text")}
        out[f] = st
    return out


def _unchecked(d, v, f):
    """這一面沒檢查到的角：用 grade 的同一個函式（result 裡有存就用存的）；舊版沒有就從判定的說明文字讀。"""
    try:
        from tcg_grader import grade
        return [u for u in grade._unchecked_of(d) if isinstance(u, dict)]
    except Exception:
        log.exception("沒檢查到的角算不出來，從說明文字讀")
    out = []
    for n in v.get("note_items") or []:                 # 「正面的左上角、左邊被反光擋住；正面的右上角最外圈和背景分不開」
        if n.get("kind") != "unchecked":
            continue
        for seg in str(n.get("text") or "").split("；"):
            m = re.search(FACE_ZH[f] + "的([^；。]*?)(被|最外圈)", seg)
            if m:
                out += [{"where": k, "why": "glare", "text": "沒檢查"} for k, zh in CORNER_ZH.items() if zh in m.group(1)]
    return out


def summarize(scan_id, r):
    """result.json → 首頁和卡片頁要的短摘要（純函式，舊的結果缺欄位也行）。"""
    v = r.get("verdict") or {}
    faces = r.get("faces") or {}
    p = v.get("predicted") or None
    slab = r.get("slab") if isinstance(r.get("slab"), dict) else None
    in_slab = bool(slab and slab.get("in_slab"))
    cond = v.get("psa_condition") or {}
    card = r.get("card") or {}
    pm = (faces.get("front") or {}).get("print_match") or {}
    pred = None
    if p:
        pred = {k: p.get(k) for k in ("text", "low", "high", "grade", "worst", "worst_text", "unsupported_text", "centring_text", "ceiling", "none_text")}
        pred["through_slab"] = bool(p.get("through_slab") or in_slab)
    vs = v.get("slab") if isinstance(v.get("slab"), dict) else None
    label = None
    if in_slab and slab.get("grade") is not None:
        label = {k: slab.get(k) for k in ("grader", "grade", "grade_text", "cert", "confidence")}
    status = r.get("status")
    return {
        "id": scan_id, "created": r.get("created") or scan_id, "status": status if status else "done",
        "state": v.get("state"), "state_text": v.get("state_text"), "headline": v.get("headline"),
        "cap": cond.get("cap"), "predicted": pred, "estimate": v.get("estimate"),   # 第 23 輪：一定給的那個分數（grade.best_estimate）
        "usable": bool((p and p.get("low") is not None) or cond.get("cap") is not None),
        "blurry": [f for f in FACES if ((faces.get(f) or {}).get("quality") or {}).get("blurry")],
        "faces": [f for f in FACES if f in faces],
        "corners": _corner_status(r, in_slab),
        "thumb": next(("/api/scan/%s/img/%s_thumb.jpg%s" % (scan_id, f, "?v=%s" % r["seconds"] if r.get("seconds") else "") for f in FACES if (faces.get(f) or {}).get("views")), None),
        "seconds": r.get("seconds"),                    # 這次計算的記號（重算以後會變）：頁面放在圖的網址後面
        "n_blockers": len(v.get("blockers") or []),
        "in_slab": in_slab, "label": label,
        "slab_text": (vs or {}).get("text"),
        "name_read": card.get("name"), "sub_read": card.get("number") or card.get("set_hint") or "",
        "name_key": norm_name(card.get("name")),
        "official_id": card.get("official_id") if card.get("verified") else None,   # 照片的印刷對得上這張官方卡（scan.card_name）
        "identity": card.get("identity") if isinstance(card.get("identity"), dict) else None,   # 第 10 輪 N-001：正式卡名、系列、編號（scan.card_identity）
        # 第 15 輪 L-6：正面是靠以前某一次掃描的圖才找到的（沒有官方圖）：那一次的 id，只拿來問「是同一張嗎？」
        "print_scan": pm.get("id") if pm.get("kind") == "scan" else None,
        # 第 15 輪 P-1：正面的置中和別的來源的官方圖比過（對得上）：頁面說明「怎麼確認的」時不能說沒有圖可以比
        "pic_compared": bool((((faces.get("front") or {}).get("centering") or {}).get("picture") or {}).get("why", "-") is None),
        "axes": _axes(faces),                           # 第 28 輪：四個置中數字，只拿來提醒「可能是同一張」
        "game": card.get("game"), "mark": card.get("mark"),        # 第 13 輪 R13-3：哪一種卡（pokemon-en／pokemon-ja／ja／onepiece）、卡面上的標記（SP）
        # 第 13b 輪 Q-036：卡面讀到的編號、可信度（幾次讀到的不一樣時照它挑）；kind_unknown = 這次讀過了、看不出是哪一種卡（舊的結果沒有 game 這一欄：不算）
        "number_read": card.get("number"), "read_confidence": card.get("confidence"),
        "kind_unknown": "game" in card and card["game"] is None and bool(card.get("name") or card.get("number")),
        "legacy_grade": (r.get("grade") or {}) if (r.get("grade") or {}).get("psa") is not None else None,
    }


def _axes(faces):
    """{面: {方向: [左邊（上面）佔幾 %, 誤差, 從哪裡量的]}}，沒量到的不列。"""
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    return {f: {a: [round(v["pct"], 2), round(v["sigma"], 2), v.get("source")] for a, v in axes.items() if isinstance(v, dict) and num(v.get("pct")) and num(v.get("sigma"))}
            for f in FACES for axes in (((faces.get(f) or {}).get("centering") or {}).get("axes"),) if isinstance(axes, dict)}


def scan_summary(scan_id):
    """摘要；result.json 沒變就用上次的。還沒有結果的回傳 status = "pending"（有上傳時）或 None。"""
    try:
        folder = store.path(scan_id)
    except KeyError:
        return None
    f = folder / "result.json"
    try:
        st = f.stat()
        stamp = (st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        _CACHE.pop(scan_id, None)
        try:
            return _no_result(scan_id) if any(store.upload(scan_id, s) for s in FACES) else None
        except store.NotFound:                          # 看到一半剛好被刪掉：只有這一筆沒有，別的照常（第 28 輪審查 F6）
            return None
    if store.rerun_mark(scan_id) not in (None, "queued"):  # 第 8 輪審查 R2-3：重新計算清了圖、新的結果還沒存：在算的當成還在算，停掉的是 lost
        return _pending(scan_id) if RUNNING(scan_id) else dict(_pending(scan_id), status="lost", state="lost", state_text="結果不完整", headline=LOST_TEXT)
    hit = _CACHE.get(scan_id)
    if hit and hit[0] == stamp:
        return hit[1]
    try:
        r = store.load(scan_id)
        if r is None:                                   # 壞掉的結果剛收起來（store.load）
            return _no_result(scan_id)
        s = summarize(scan_id, r)
    except Exception:                                   # 讀不到，或更裡面的東西不對（第 16 輪 Q-039）：只有這一次不列，別的卡照常
        log.exception("掃描 %s 的結果現在讀不到", scan_id)
        return None
    _CACHE[scan_id] = (stamp, s)
    return s


def _no_result(scan_id):
    """有上傳、沒有結果的那一次：結果壞掉收起來了、也沒有人在算的是 lost（broken = True），不能說還在算。"""
    if store.broken(scan_id) and not RUNNING(scan_id):
        return dict(_pending(scan_id), status="lost", state="lost", state_text="結果檔壞了", headline=BROKEN_RESULT_TEXT, broken=True)
    why = None if RUNNING(scan_id) else store.failed(scan_id)
    if why:                                             # 第 28 輪：收下就有編號，沒算成的也在收藏裡：不能一直寫「還在算」
        return dict(_pending(scan_id), status="lost", state="lost", state_text="沒有算成", headline=why, failed=why)
    return _pending(scan_id)


def _lost_why(s):
    return "%s 那一次%s" % (_hhmm(s["created"]), FAILED_WHY % s["failed"] if s.get("failed") else BROKEN_WHY if s.get("broken") else LOST_WHY)


def _unread(scan_id, s):
    """結果檔在、摘要卻是 None：現在讀不到（scan_summary），不是沒有。"""
    return s is None and (store.ROOT / scan_id / "result.json").exists()


def _pending(scan_id):
    """還沒有結果（或結果不能用）的那一次的摘要：不能用、沒有分數。"""
    return {"id": scan_id, "created": _id_time(scan_id), "status": "pending", "state": "pending", "state_text": "還在算",
            "usable": False, "predicted": None, "cap": None, "blurry": [], "faces": [], "corners": {f: None for f in FACES},
            "thumb": None, "n_blockers": 0, "in_slab": False, "label": None, "slab_text": None, "headline": None,
            "name_read": None, "sub_read": "", "name_key": "", "legacy_grade": None}


def _ready(s):
    """算好、可以拿來用的摘要（還在算的、重新計算被中斷的 lost 不算）。"""
    return bool(s) and s.get("status") not in ("pending", "lost")


def not_counted():
    """卡片頁不算的掃描 id（_ready 不收的：還在算、重新計算被中斷的）：匯出 CSV 時拿掉，舊的估計不從那裡漏出去（第 10 輪 Q-021）。"""
    return {sid for sid in store.all_ids() if not _ready(scan_summary(sid))}


def _id_time(scan_id):
    return "%s-%s-%s %s:%s:%s" % (scan_id[:4], scan_id[4:6], scan_id[6:8], scan_id[9:11], scan_id[11:13], scan_id[13:15])


# ---------------------------------------------------------------- 卡片上的分數（設計稿的 pred()）

def _own_text(s):
    p = s.get("predicted") or {}
    return p.get("text") if p.get("low") is not None else "最多 %s" % _num(s["cap"])


def _num(x):
    return ("%g" % x) if isinstance(x, (int, float)) else str(x)


def merged_for(scan_ids):
    """這張卡全部掃描合起來的證據（grade.card_merge，合約 G）。scan_ids 照時間排。每一筆 result.json 都沒變就用上次算的。
    沒有任何一次完整的結果（手做的舊結果、還在算的）回傳 None。"""
    stamps, files = [], []
    for sid in scan_ids:
        try:
            f = store.path(sid) / "result.json"
            st = f.stat()
        except (KeyError, FileNotFoundError):
            continue
        stamps.append((sid, st.st_mtime_ns, st.st_size))
        files.append(sid)
    key = tuple(files)
    hit = _MERGE.get(key)
    if hit and hit[0] == stamps:
        return hit[1]
    results = []
    for sid in files:
        try:
            r = store.load(sid)
        except (KeyError, OSError):
            log.exception("掃描 %s 的結果讀不到，這一次先不合進整張卡", sid)
            r = None
        if r is None:
            stamps = None                               # 少合了一次：不留著當成這張卡的答案，下次再合
            continue
        results.append((sid, r))
    try:
        from tcg_grader import grade
        m = grade.card_merge(results)
    except Exception:                                   # 合併出問題：照舊用每一次的摘要，首頁不能因此壞掉
        log.exception("整張卡合不起來：%s", "、".join(key))
        m = None
    _MERGE[key] = (stamps, m)
    return m


def merged_estimate(merged, scans):
    """合起來的證據 → 和 estimate() 一樣形狀的分數（kind range）；合起來推不出分數時回傳 None（照舊用 estimate）。"""
    p = (merged or {}).get("predicted") or {}
    if p.get("low") is None:
        return None
    n = merged["n_scans_used"]
    own = [{"scan": s["id"], "created": s["created"], "text": _own_text(s)} for s in scans if s.get("usable") and s["id"] in merged["scans_used"]]
    out = {"kind": "range", "lo": p["low"], "hi": p.get("high", p["low"]), "text": p.get("text") or _num(p["low"]), "word": "預估",
           "phrase": "預估 %s" % p.get("text"), "list": []}
    if p.get("ceiling"):                                # 有角還沒有人判過：只是上限（第 7e 輪 C-1），和 cap 一樣只跟上面比
        out = {"kind": "cap", "lo": None, "hi": p["high"], "text": _num(p["high"]), "word": "最多", "list": [], "phrase": "最多 " + _num(p["high"]),
               "ceiling_text": p["ceiling"].get("text")}
    out["phrase"] += "（%s）" % merged["from_text"] if merged.get("from_text") else "（%d 次掃描合起來）" % n if n > 1 else ""   # 隔著評級盒：照哪一次
    return dict(out, through_slab=bool(merged.get("through_slab")), disagree=own if len({t["text"] for t in own}) > 1 else [],
                n_scans=n, merged_text=merged.get("text"), worst_text=p.get("worst_text"), unsupported_text=p.get("unsupported_text"), centring_text=p.get("centring_text"),
                from_text=merged.get("from_text"))              # 隔著評級盒：「照 … 那一次的估計」（頁面章下面那一行用它，不寫「N 次掃描合起來」）


def best_estimate(merged, scans):
    """第 23 輪：整張卡一定給的那個分數（merged.estimate 加上 n_scans），給頁面的大字用；estimate、stamp 的意思不變。
    合進來的每一次都要是新程式算過的（有自己的 estimate）；有一次還是舊的（例如已經送出去、結果不再重算的）回傳 None，照舊顯示，不悄悄換掉當初的預測。"""
    b = (merged or {}).get("estimate")
    if not b or not all(s.get("estimate") for s in scans if s["id"] in merged["scans_used"]):
        return None
    return dict(b, n_scans=merged["n_scans_used"])


def estimate(scans):
    """這張卡的程式估計（不看 PSA 實際分數）。scans = 摘要，舊的在前。
    回傳 {kind: range|cap|caps|none, lo, hi, text, word, phrase, list, through_slab, disagree}。"""
    done = [s for s in scans if s.get("status") != "pending"]
    sure = [s for s in done if s.get("usable")]
    if not sure:
        return {"kind": "none", "lo": None, "hi": None, "text": "?", "word": "", "phrase": "還看不清", "list": [],
                "through_slab": any(s.get("in_slab") for s in done), "disagree": []}
    last = sure[-1]
    texts = [{"scan": s["id"], "created": s["created"], "text": _own_text(s)} for s in sure]
    disagree = texts if len({t["text"] for t in texts}) > 1 else []
    p = last.get("predicted") or {}
    if p.get("low") is not None and p.get("ceiling"):   # 有角還沒有人判過：只是上限（第 7e 輪 C-1）
        out = {"kind": "cap", "lo": None, "hi": p["high"], "text": _num(p["high"]), "word": "最多", "list": [], "phrase": "最多 " + _num(p["high"]),
               "ceiling_text": p["ceiling"].get("text")}
    elif p.get("low") is not None:
        out = {"kind": "range", "lo": p["low"], "hi": p.get("high", p["low"]), "text": p.get("text") or _num(p["low"]), "word": "預估",
               "list": []}
        out["phrase"] = "預估 " + out["text"]
    else:
        caps = [s["cap"] for s in sure if s.get("cap") is not None]
        lo, hi = min(caps), max(caps)
        if lo != hi:
            out = {"kind": "caps", "lo": lo, "hi": hi, "text": "%s–%s" % (_num(lo), _num(hi)), "word": "最多",
                   "list": [{"scan": s["id"], "created": s["created"], "cap": s["cap"]} for s in sure if s.get("cap") is not None]}
            out["phrase"] = "%d 次：最多 %s" % (len(out["list"]), "、".join(_num(x["cap"]) for x in out["list"]))
        else:
            out = {"kind": "cap", "lo": None, "hi": hi, "text": _num(hi), "word": "最多", "list": [], "phrase": "最多 " + _num(hi)}
    out["through_slab"] = bool(last.get("in_slab") or p.get("through_slab"))
    out["disagree"] = disagree
    return out


def grade_bin(g):
    """組別：10（上限 10）、9（8 < 分數 < 10，PSA 的 8.5 也在這）、8（8 以下）、q（還看不清）。"""
    return "q" if g is None else "10" if g >= 10 else "9" if g > 8 else "8"


def hit_text(est, g):
    """PSA 回來的分數和當初的估計比：在範圍內／比預估高幾分／比預估低幾分。
    只有上限（cap、caps）的：沒有超過是 k = "cap"，不算命中也不算沒中（上限 10 什麼都沒說）；超過了照樣是沒中。"""
    if est["hi"] is None:
        return {"k": "", "t": "當時看不清，沒有預估"}
    if est["kind"] != "range" and g <= est["hi"]:
        top = "%s–%s" % (_num(est["lo"]), _num(est["hi"])) if est["kind"] == "caps" and est.get("lo") is not None else _num(est["hi"])
        return {"k": "cap", "t": "只有上限（最多 %s）：實際 %s 沒有超過，不算命中也不算沒中" % (top, _num(g))}
    lo = est["lo"] if est["kind"] == "range" and est["lo"] is not None else 1
    if lo <= g <= est["hi"]:
        return {"k": "hit", "t": "在預估範圍內"}         # 只有上限的沒超過在上面已經是 cap（第 8 輪審查 R2-8），到這裡的都是範圍
    if g > est["hi"]:
        return {"k": "miss", "t": ("比預估高 " if est["kind"] == "range" else "比上限高 ") + _num(g - est["hi"])}
    return {"k": "miss", "t": "比預估低 " + _num(lo - g)}


def _blur_text(s):
    """一次掃描為什麼估不出分數（一個短句）。第 7f 輪：照片沒糊時以前一律寫「很多邊角看不清楚」，不是真的原因：
    用判定自己給的 predicted.none_text；舊的結果沒有這個欄位才照舊寫。"""
    if s and s.get("blurry"):
        return "、".join(FACE_ZH[f] for f in s["blurry"]) + "照片糊了"
    why = ((s or {}).get("predicted") or {}).get("none_text")
    return "看不出分數（%s）" % why if why else "很多邊角看不清楚"


def _hhmm(created):
    return (created or "")[11:16]


def view(c, summaries=None):
    """一張卡給首頁的樣子：分數、組別、為什麼、要不要重拍。summaries = {掃描 id: 摘要}（沒給就自己讀）。"""
    summaries = summaries if summaries is not None else {}
    scans = [summaries.get(sid) or scan_summary(sid) for sid in c["scans"]]
    scans = sorted([s for s in scans if s], key=lambda s: s["created"])
    done = [s for s in scans if _ready(s)]                 # 重新計算被中斷的（lost）和還在算的一樣不合進來（第 8 輪審查 R2-3）
    lost = [s for s in scans if s.get("status") == "lost"]
    sure = [s for s in done if s.get("usable")]
    latest = done[-1] if done else None
    est = estimate(scans)
    merged = merged_for([s["id"] for s in done])
    best = best_estimate(merged, scans)
    m_est = merged_estimate(merged, scans)
    if m_est:                                           # 第 7 輪（合約 G）：分數用全部的掃描合起來，不是只看最近一次
        est = m_est
    elif merged:                                        # 第 8 輪審查 R1-1：合起來看不出來的滿版卡，章下面那一句照樣帶（第 14 輪：置中還沒有確定的也是）
        p = merged.get("predicted") or {}
        est = dict(est, **{k: p[k] for k in ("unsupported_text", "centring_text") if p.get(k)})
    psa = c.get("psa")
    open_ = c["stage"] not in ("sent", "back")
    in_slab = any(s.get("in_slab") for s in done)
    last_unclear = bool(latest) and not latest.get("usable")
    reshoot = open_ and not psa and not in_slab and not best and (bool(done) or not scans) and (not sure or (last_unclear and (est["hi"] or 0) >= 10))
    why = []
    if not scans:
        why.append("這張卡沒有掃描了")
    elif not done and lost:
        why.append(_lost_why(lost[-1]))
    elif not done:
        why.append("第一次掃描還在算")
    elif not sure and in_slab:
        lab = next((x for x in reversed(done) if x.get("slab_text")), None)
        why.append(lab["slab_text"] if lab else "在評級盒裡，標籤上的分數沒讀到")
        why.append("本程式隔著盒子估不出來")
    elif not sure and best:                             # 第 23 輪：有分數，只是有地方沒檢查到
        why += best["why"] + best["unchecked"]
    elif not sure:
        t = _blur_text(latest)                          # 「看不出分數（…）」已經講了，不再接「判不了」（第 7f 輪）
        why.append(t if t.startswith("看不出分數") else t + "，判不了")
    else:
        s = sure[-1]
        hits = [(f, k) for f in ("back", "front") for k in CORNERS
                if (s["corners"].get(f) or {}).get(k, {}).get("k") == "dmg"]
        if m_est and not s.get("in_slab"):
            why += _merged_why(merged, m_est)
        elif s.get("in_slab"):
            why.append(s.get("slab_text") or "在評級盒裡，標籤上的分數沒讀到")
            why.append("隔著評級盒拍的：角和傷痕只供參考")
        elif not hits:
            no = [FACE_ZH[f] + CORNER_ZH[k] for f in FACES for k in CORNERS if (s["corners"].get(f) or {}).get(k, {}).get("k") == "excluded"]   # 第 13b 輪：你說不是的角不說成看過沒有
            why.append("看得到的角都沒有磨白" + ("（%s除外：程式量到東西，你說不是）" % "、".join(no) if no else "") + ("，其他地方有 %d 處傷痕（看這次的完整結果）" % s["n_blockers"] if s.get("n_blockers") else ""))
        else:
            both = len(sure) > 1 and all((x["corners"].get(f) or {}).get(k, {}).get("k") == "dmg" for f, k in hits for x in sure)
            why.append(("%d 個角有磨白" % len(hits) if len(hits) > 2 else "、".join(FACE_ZH[f] + CORNER_ZH[k] for f, k in hits) + "磨白")
                       + ("，%d 次都看到" % len(sure) if both else ""))
        if est["kind"] == "caps":
            why.append("%d 次結果不同：最多 %s" % (len(est["list"]), "、".join(_num(x["cap"]) for x in est["list"])))
        elif m_est:
            pass
        elif est["disagree"]:
            why.append("%d 次結果不同：%s（照最近一次）" % (len(est["disagree"]), "、".join(t["text"] for t in est["disagree"])))
        if est.get("ceiling_text"):                     # 有角還沒有人判過：分數只是上限，按了就確定（第 7e 輪 C-1）
            why.append(est["ceiling_text"])
        why += [t for t in ((m_est or s.get("predicted") or {}).get(k) for k in ("centring_text", "unsupported_text")) if t]   # 第 14 輪：centring_text
        if last_unclear and not best:
            why.append("最近一次 %s %s，沒算" % (_hhmm(latest["created"]), _blur_text(latest)))
    if scans and scans[-1].get("status") == "pending" and done:
        why.append("最近一次還在算")
    if lost and done:
        why += [_lost_why(s) for s in lost]
    if psa:
        stamp = {"kind": "psa", "text": _num(psa["grade"]), "word": psa.get("grader") or "PSA", "source": psa.get("source")}
        fz = c.get("frozen_estimate")
        if fz:                                          # 記分數（或寄出）那一刻存下來的估計：之後的掃描、標記、程式改版都不動它
            said = ("預估 " if fz.get("kind") == "range" else "") + fz.get("text", "") if fz.get("high") is not None else "看不出來"
            own = ("本程式隔著盒子估：" if fz.get("through_slab") else "當初 ") + said
            vs = hit_text(_frozen_est(fz), psa["grade"])
        else:                                           # 沒有存（這個欄位出現以前就記了分數）：用現在的估計，而且講明
            said = (est["word"] + " " + est["text"]) if est["hi"] is not None else "看不出來"   # 上限（cap）：「最多 9」
            own = LIVE_TEXT + "：" + ("本程式隔著盒子估 " if est["through_slab"] else "") + said
            vs = hit_text(est, psa["grade"])
        group, gbin = "graded", grade_bin(psa["grade"])
    else:
        stamp = {"kind": est["kind"], "text": est["text"], "word": est["word"], "source": "tool"}
        own, vs = None, None
        gbin = grade_bin(best["grade"] if best and est["hi"] is None else est["hi"])
        group = gbin
    tag = "要重拍" if reshoot else ("在評級盒裡，分數要填" if in_slab and not psa and open_ else
                                  None if c["stage"] == "back" else STAGES[c["stage"]])
    busy = bool(scans) and not done and not lost       # 剛收下、第一次還在算：有編號，還沒有別的
    if open_ and not done and scans:
        tag = "還在算" if busy else lost[-1]["state_text"]
    latest_any = scans[-1] if scans else None
    ident = _identity(c, done)
    return dict(copy.deepcopy(c), stage_text=STAGES[c["stage"]], estimate=est, best=best, stamp=stamp, own=own, vs=vs, group=group,
                bin=gbin, why=why, reshoot=reshoot, in_slab=in_slab, needs_grade=in_slab and not psa,
                reshoot_text=("重拍 %s：%s" % (c["name"], _blur_text(latest) + ("" if _blur_text(latest).startswith("看不出分數") else "，判不了"))) if reshoot else None,
                card_read=_card_read(done, c.get("read_pick")), tag=tag, latest=latest["id"] if latest else None, identity=ident, label_short=_label_short(c, ident),
                thumb=next((s["thumb"] for s in reversed(scans) if s.get("thumb")), None),
                last_created=latest_any["created"] if latest_any else None,
                scan_list=scans, merged=merged, busy=busy, joined=[_joined_line(j) for j in c.get("joined") or []], nos=[x["no"] for x in _joined(c)])


def _same_read(a, b):
    """兩次掃描讀到的卡合不合：卡種都知道而且不一樣（ja 是看不出哪一種的日文卡，和 pokemon-ja 合得來）、或編號都讀到而且不一樣 → 不合。"""
    g, h = a.get("game"), b.get("game")
    if g and h and g != h and {g, h} != {"ja", "pokemon-ja"}:
        return False
    x, y = a.get("number_read"), b.get("number_read")
    return not (x and y) or reference._same_number(x, y)


def _game_twice(s, t):
    """t 這一次算不算「也看出是同一種卡」：兩次都看得出卡種，而且合得來（ja 和 pokemon-ja 合）。
    看不出卡種的那一次和哪一種都合得來，不能替任何一種加票。"""
    g, h = s.get("game"), t.get("game")
    return bool(g and h) and (g == h or {g, h} == {"ja", "pokemon-ja"})


def _number_twice(s, t):
    """t 這一次算不算「也讀到一樣的編號」：兩次都讀到編號，而且合得來。
    漏讀編號的那一次和哪一個編號都合得來，不能替任何一個編號加票（QA Q-038）；兩次都漏讀也不算讀到一樣的。"""
    return bool(s.get("number_read") and t.get("number_read")) and _same_read(s, t)


def _read_key(s):
    return [s.get("game"), s.get("number_read")]


def _best_read(done, pick=None):
    """第 13b 輪 Q-036、第 14 輪 L-3：幾次掃描讀到的卡不一樣時用哪一次：你核對過選的（pick = 卡片的 read_pick）> 照片對得上官方圖的 >
    看得出是哪一種卡的 > 兩次以上看出同一種卡的 > 兩次以上實際讀到一樣編號的 > 可信度高的 > 一樣高時有讀到編號的 > 早掃的。
    只看掃描時間，和 done 的順序無關。你選的那一種讀法重算以後哪一次都沒有了：不算。"""
    reads = [s for s in done if s.get("game") or s.get("number_read")]
    reads = [s for s in reads if pick and _read_key(s) == pick["use"]] or reads
    return min(reads, key=lambda s: (not s.get("official_id"), not s.get("game"), sum(_game_twice(s, t) for t in reads) < 2, sum(_number_twice(s, t) for t in reads) < 2,
                                     -(s.get("read_confidence") or 0.0), not s.get("number_read"), s["created"], s["id"])) if reads else None


def _read_text(s):
    return " ".join(t for t in (dict(reference.GAME_ZH, ja="日文卡").get(s.get("game")) or "看不出是哪一種卡", s.get("number_read")) if t)


def _card_read(done, pick=None):
    """整張卡是哪一種（第 13b 輪 Q-036）：{"game", "mark", "unknown": 每一次都看不出是哪一種, "conflict": None 或 {"text", "used": 用哪一次, "reads"}}。
    conflict = 有任何兩次讀到的卡種或編號不一樣：用 _best_read 那一次的，每一種讀法都留著、請你核對（choices：每一種讀法一筆，頁面一個按鈕）。
    answered = 這幾種讀法你核對過了（read_pick），沒有新的讀法。沒有任何一次讀到回傳 None。"""
    done = sorted(done, key=lambda s: (s.get("created") or "", s.get("id") or ""))
    best = _best_read(done, pick)
    if best is None:
        return {"game": None, "mark": None, "unknown": True, "conflict": None} if any(s.get("kind_unknown") for s in done) else None
    reads = [s for s in done if s.get("game") or s.get("number_read")]
    same = [best] + [s for s in reads if s is not best and _same_read(best, s)]
    game = next((s["game"] for s in same if s.get("game") not in (None, "ja")), None) or next((s["game"] for s in same if s.get("game")), None)
    conflict = None
    if any(not _same_read(a, b) for i, a in enumerate(reads) for b in reads[:i]):
        said = list(dict.fromkeys(_read_text(s) for s in [best] + reads))
        first = {_read_text(s): s["id"] for s in reversed([best] + reads)}
        conflict = {"text": "%s掃描讀到的卡不一樣（%s），請核對。目前先用 %s" % ("兩次" if len(reads) == 2 else "%d 次" % len(reads), "／".join(said), said[0]), "used": best["id"],
                    "choices": [{"scan": first[t], "text": t} for t in said],
                    "answered": bool(pick) and _read_key(best) == pick["use"] and all(_read_key(s) in pick["said"] for s in reads),
                    "reads": [{"scan": s["id"], "game": s.get("game"), "number": s.get("number_read"), "name": s.get("name_read"),
                               "confidence": s.get("read_confidence")} for s in reads]}
    return {"game": game, "mark": next((s["mark"] for s in same if s.get("mark")), None),
            "unknown": game is None and any(s.get("kind_unknown") for s in same), "conflict": conflict}


def _agreeing(done, pick=None):
    """幾次讀到的卡不一樣時：只留和用的那一次（_best_read）合得來的掃描，卡名、編號、身分都從這幾次拿。沒有不一樣：全部。"""
    done = [s for s in done if s]
    kind = _card_read(done, pick)
    if not (kind and kind["conflict"]):
        return done
    best = next(s for s in done if s["id"] == kind["conflict"]["used"])
    return [s for s in done if (s.get("game") or s.get("number_read")) and _same_read(best, s)]


def _identity(c, done):
    """整張卡的身分（第 10 輪 N-001）：照片對得上官方圖的掃描優先，再來是資料庫用編號和卡名找到的，同一種取最近的；
    都沒有就用最近一次存的（版本不知道）。你自己填過卡名（name_by == "user"）而資料庫沒有確定的身分：用你填的（confirmed_by = "owner"）；
    資料庫有的照樣回傳，網頁當成建議放在你填的旁邊（卡名、卡號不會被蓋掉）。加上本程式自己的 promo 說明（reference.with_note）。"""
    got = [s["identity"] for s in _agreeing(done, c.get("read_pick")) if isinstance(s.get("identity"), dict)]
    pick = next((i for by in ("picture", "number+name") for i in reversed(got) if i.get("confirmed_by") == by), got[-1] if got else None)
    if c.get("name_by") == "user" and not (pick or {}).get("confirmed_by"):
        pick = dict(reference.unknown_identity(c["name"], c.get("sub") or None), confirmed_by="owner")
    return reference.with_note(pick) if pick else None


def _label_short(c, ident):
    """收藏格子的短標籤（取代以前的 Nº 00x）：你自己填的卡號優先，其他照 reference.short_label。"""
    if c.get("name_by") == "user" and c.get("sub"):
        return reference.short_label({"number": c["sub"]})
    return reference.short_label(ident) or reference.short_label({"number": c.get("sub") or ""})


def _said(est):
    """估計的一句：範圍「6–7」、上限「最多 9」。"""
    return est["text"] if est["kind"] == "range" else "%s %s" % (est["word"], est["text"])


def _frozen_est(fz):
    """存下來的估計 → hit_text 要的形狀。"""
    return {"kind": fz.get("kind"), "lo": fz.get("low"), "hi": fz.get("high")}


def _freeze(c):
    """記實際分數或按「我寄出了」的那一刻：整張卡現在的估計存進 frozen_estimate。已經存過的不動（先發生的那一次算）。"""
    if not c.get("frozen_estimate"):
        c["frozen_estimate"] = _est_of(c)


def _est_of(c):
    """整張卡現在的估計，存下來的那個形狀 {text, low, high, kind, scans, at, through_slab}。"""
    v = view(c)
    est = v["estimate"]
    sure = [s["id"] for s in v["scan_list"] if s.get("status") != "pending" and s.get("usable")]
    if est.get("n_scans") is not None and v.get("merged"):   # 全部的掃描合起來的（merged_estimate）；隔著評級盒的照某一次（from_scan）
        used = [v["merged"]["from_scan"]] if v["merged"].get("from_scan") else list(v["merged"].get("scans_used") or [])
    else:                                               # 舊的算法：幾次的上限不一樣用全部，其他只用最近一次
        used = sure if est["kind"] == "caps" else sure[-1:]
    return {"text": _said(est) if est["hi"] is not None else "看不出來", "low": est["lo"], "high": est["hi"],
            "kind": est["kind"], "scans": used, "at": now(), "through_slab": bool(est.get("through_slab")), "best": v["best"]}


def _card_said(c):
    """校正摘要用的整張卡估計：存下來的優先，沒有就用現在的。回傳 {text, through_slab, scans}。"""
    e = c.get("frozen_estimate") or _est_of(c)
    return {"text": e.get("text") if e.get("high") is not None else "看不出來", "through_slab": bool(e.get("through_slab")),
            "scans": e.get("scans") if isinstance(e.get("scans"), list) else []}


def _merged_why(merged, est):
    """合起來的證據 → 首頁「為什麼」的前幾行：確定的有哪些（角照實體的角算）、合了幾次、各次自己看的結果不一樣時列出來。"""
    from tcg_grader import grade
    dec = [x for x in merged["sites"] if x["status"] == "decisive"]
    rim = lambda x: x["zone"] == "corner" and x["where"] in CORNERS and x.get("kind") in ("whitening", "edge nick")
    worn = {grade._physical(x["face"], x["where"]) for x in dec if rim(x) and x["kind"] == "whitening"}
    nick = {grade._physical(x["face"], x["where"]) for x in dec if rim(x) and x["kind"] == "edge nick"} - worn   # 第 7d 輪：照這一處的種類講（缺口不說成磨白）
    other = [x for x in dec if not rim(x)]
    n = est.get("n_scans", 1)
    parts = (["%d 個角有磨白" % len(worn)] if worn else []) + (["%d 個角有小缺口" % len(nick)] if nick else []) + (["%d 處別的傷" % len(other)] if other else [])
    lines = [("、".join(parts) or "看得到的地方沒有確定的傷") + ("（%d 次掃描合起來）" % n if n > 1 else "")]
    groups = {}                                         # 第 7c 輪：理由一樣的放一行，每一行用它自己的理由（升成確定的理由不只一種）
    for x in dec:                                       # 另一面同一個位置也看得到的（grade._attach 的 other_side）：接在「算確定的」後面，不夾在理由中間
        if x["promoted"]:
            side = x.get("other_side")
            groups.setdefault((x["text"][:-len(side) - 1] if side and x["text"].endswith("；" + side) else x["text"], side), []).append(x)
    for (text, side), prom in groups.items():
        lines.append("、".join("%s%s的%s" % (FACE_ZH[x["face"]], x["where_zh"], x["kind_zh"]) for x in prom[:2])
                     + ("等 %d 處" % len(prom) if len(prom) > 2 else "") + "：" + text + "，算確定的" + ("；" + side if side else ""))
    if est.get("disagree"):
        lines.append("各次自己看：%s；合起來是 %s" % ("、".join(t["text"] for t in est["disagree"]), _said(est)))
    if merged.get("print_text"):                        # 你標成印刷瑕疵的（第 7c 輪）：不是傷，分數照 PSA 對印刷瑕疵的寫法
        lines.append(merged["print_text"])
    return lines


def next_actions(views):
    """下一步：最該做的事排前面，每一件都直接到那個動作。
    重拍有用的 > 評級盒的分數要填 > 有機會 10 > 其他待決定 > 先處理 > 要寄 > 在 PSA；同一級分數高、最近掃的先。"""
    out = []
    for c in views:
        cid, name = c["id"], c["name"]
        open_ = c["stage"] not in ("sent", "back")
        b = c["bin"]
        if c.get("busy"):                               # 還在算：沒有要你做的事
            continue
        if open_ and c["reshoot"]:
            out.append((0, c, "reshoot", "#/card/%s/scan" % cid, c["reshoot_text"]))
        elif c["needs_grade"] and open_:
            out.append((1, c, "slab_grade", "#/card/%s/psa" % cid, "%s 在評級盒裡，標籤上的分數沒讀到：填一下" % name))
        elif c["stage"] == "scanned" and b == "10":
            out.append((3, c, "decide", "#/card/%s/act" % cid, "%s 有機會 10，送不送？" % name))
        elif c["stage"] == "scanned":
            if b == "q":
                out.append((4, c, "rescan", "#/card/%s/scan" % cid, "%s 還看不清，再掃一次" % name))
            else:
                out.append((4, c, "decide", "#/card/%s/act" % cid, "%s %s，送不送？" % (name, c["estimate"]["phrase"])))
        elif c["stage"] == "fix":
            out.append((5, c, "fix", "#/card/%s/scan" % cid, "%s 處理完再掃一次" % name))
        elif c["stage"] == "send":
            out.append((6, c, "mark_sent", "#/card/%s/act" % cid, "%s 要送評，寄出後按「我寄出了」" % name))
        elif c["stage"] == "sent":
            out.append((7, c, "psa", "#/card/%s/psa" % cid, "%s 在 PSA，回來了填實際分數" % name))
    acts = sorted(out, key=lambda a: (a[0], -(a[1]["estimate"]["hi"] or 0), _neg(a[1]["last_created"] or "")))
    return [{"kind": k, "card": c["id"], "no": c["no"], "name": c["name"], "text": t, "href": href} for _, c, k, href, t in acts]


def _neg(s):
    """字串倒過來排（新的在前）。"""
    return [-ord(ch) for ch in s]


# ---------------------------------------------------------------- 讀寫 cards.json

def _valid(db):
    if not isinstance(db, dict) or not isinstance(db.get("cards"), list) or not isinstance(db.get("next_no"), int):
        return False
    for c in db["cards"]:
        if not isinstance(c, dict) or not CARD_ID_RE.match(str(c.get("id"))) or not isinstance(c.get("no"), int) \
                or not isinstance(c.get("scans"), list):
            return False
    return isinstance(db.get("tray", []), list)


def _ok_psa(p):
    """卡片上的實際分數讀進來時的檢查：分數要是 1–10 的數字，其他欄位型別不對就用預設值。整個不對回傳 None（當成沒有分數）。"""
    if not isinstance(p, dict):
        return None
    g = p.get("grade")
    if isinstance(g, bool) or not isinstance(g, (int, float)) or not 1 <= g <= 10:
        return None
    out = dict(p, grader=p.get("grader") if p.get("grader") in GRADERS else "PSA",
               cert=p.get("cert") if isinstance(p.get("cert"), str) else "",
               at=p.get("at") if isinstance(p.get("at"), str) else None,
               source=p.get("source") if p.get("source") in ("label", "typed") else "typed")
    if "scan" in out and not isinstance(out["scan"], str):
        out.pop("scan")
    return out


def _ok_join(j):
    """併進來的這一筆還原得回去：三份整筆都在、各有編號和掃描。"""
    whole = lambda c: isinstance(c, dict) and CARD_ID_RE.match(str(c.get("id"))) and type(c.get("no")) is int and isinstance(c.get("scans"), list) and str(c.get("stage")) in STAGES
    return isinstance(j, dict) and type(j.get("pos")) is int and all(whole(j.get(k)) for k in ("from", "into", "after"))


def _good_joins(x):
    """joined 裡壞掉的那幾筆拿掉（裡面更早併的也一樣），其他的留著：號碼還找得到、還原得回去（第 28 輪審查 F8）。"""
    ok = [j for j in x if _ok_join(j)] if isinstance(x, list) else []
    return [dict(j, **{"from": dict(j["from"], joined=_good_joins(j["from"]["joined"]))}) if j["from"].get("joined") else j for j in ok]


def _tolerate(db):
    """通過 _valid 的 cards.json 裡個別壞掉的欄位（psa: "ten"、卡名不是字、進度不認得、還沒歸位裡不是掃描 id…）當成空的，其他照常讀。
    回傳修了哪些欄位（[] = 都沒問題）。只改記憶體裡的；檔案要等下一次真的改了（_commit）才寫（_open 看到修過就不寫回去）。"""
    fixed = []

    def fix(c, key, ok, empty):
        if key in c and not ok(c[key]):
            c[key] = empty
            fixed.append("%s.%s" % (c.get("id"), key))
    for c in db["cards"]:
        for key in ("name", "sub", "note", "created", "updated"):
            fix(c, key, lambda x: isinstance(x, str), "")
        fix(c, "name_by", lambda x: x in ("scan", "user"), "scan")
        fix(c, "sub_by", lambda x: x in ("scan", "user"), "scan")
        fix(c, "sent_at", lambda x: x is None or (isinstance(x, str) and bool(DATE_RE.match(x))), None)
        fix(c, "label_off", lambda x: isinstance(x, bool), False)
        fix(c, "read_pick", lambda x: x is None or isinstance(x, dict) and isinstance(x.get("use"), list) and isinstance(x.get("said"), list), None)
        fix(c, "scans", lambda x: all(isinstance(s, str) for s in x), [s for s in c["scans"] if isinstance(s, str)])
        if "frozen_estimate" in c and not isinstance(c["frozen_estimate"], dict):   # 壞掉的就當成沒有存（不猜當時的估計）
            c.pop("frozen_estimate")
            fixed.append("%s.frozen_estimate" % c.get("id"))
        fix(c, "joined", lambda x: x == _good_joins(x), _good_joins(c.get("joined")))
        fix(c, "copy", lambda x: isinstance(x, dict) and all(type(x.get(k)) is int for k in ("of", "n")), None)
        if c.get("copy"):
            fix(c["copy"], "print", lambda x: x is None or isinstance(x, dict) and set(x) == {"game", "number", "name", "source"} and all(v is None or isinstance(v, str) for v in x.values()), None)
        fix(c, "copy_note", lambda x: isinstance(x, str), "")
        fix(c, "sure_same", lambda x: isinstance(x, list), [])
        if "psa" in c and c["psa"] is not None:
            p = _ok_psa(c["psa"])
            if p != c["psa"]:
                c["psa"] = p
                fixed.append("%s.psa" % c.get("id"))
        if not isinstance(c.get("stage"), str) or c["stage"] not in STAGES:   # 進度壞了：有實際分數就是「PSA 回來了」，沒有就「待決定」
            c["stage"] = "back" if c.get("psa") else "scanned"
            fixed.append("%s.stage" % c.get("id"))
    tray = [s for s in db.get("tray", []) if isinstance(s, str)]
    if tray != db.get("tray", []):
        db["tray"] = tray
        fixed.append("tray")
    if "cert_split" in db and not (isinstance(db["cert_split"], list) and all(isinstance(x, str) for x in db["cert_split"])):
        db["cert_split"] = []
        fixed.append("cert_split")
    if "not_same" in db and not (isinstance(db["not_same"], list) and all(isinstance(x, list) and len(x) == 2 for x in db["not_same"])):
        db["not_same"] = []
        fixed.append("not_same")
    top = {}                                            # 每一組用到第幾張：壞掉就從卡片上的數
    for c in db["cards"]:
        for x in [c] + _joined(c):
            if x.get("copy"):
                k = str(x["copy"]["of"])
                top[k] = max(top.get(k, 0), x["copy"]["n"])
    if "copies" in db and not (isinstance(db["copies"], dict) and all(type(v) is int for v in db["copies"].values()) and all(db["copies"].get(k, 0) >= n for k, n in top.items())):
        db["copies"] = top
        fixed.append("copies")
    if "migrated" in db and not isinstance(db["migrated"], (dict, type(None))):
        db["migrated"] = None
        fixed.append("migrated")
    return fixed


def _write(db):
    f = cards_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(".cards-%d-%d.tmp" % (threading.get_ident(), time.time_ns()))
    db.pop("_tolerated", None)                          # 讀的時候修過哪些欄位：只在記憶體裡，不寫進檔案
    text = json.dumps(store.clean(db), ensure_ascii=False, indent=1)
    store.write_file(f, tmp, text)
    try:
        store.write_file(mirror_file(), tmp, text)
    except OSError:                                     # 正本寫好了：備份寫不成不擋你的動作
        log.exception("收藏的備份寫不成")


def _backup_broken(f):
    """壞掉的 cards.json 留一份 cards.json.bak（已經有的話加時間），不刪。"""
    bak = f.with_name("cards.json.bak")
    if bak.exists():
        bak = f.with_name("cards.json.bak-%s" % time.strftime("%Y%m%d-%H%M%S"))
    os.replace(f, bak)
    return bak


def _new_card(db, scan_ids, summaries, created=None):
    no = db["next_no"]
    db["next_no"] = no + 1
    c = {"id": "c%03d" % no, "no": no, "name": "", "sub": "", "name_by": "scan", "scans": list(scan_ids), "stage": "scanned",
         "sent_at": None, "psa": None, "note": "", "created": created or now(), "updated": now()}
    _refresh_name(c, summaries)
    db["cards"].append(c)
    return c


def _joined(c):
    """併進這張卡的每一張（連它們自己以前併過的）。"""
    return [x for j in c.get("joined") or [] for x in _joined(j["from"]) + [j["from"]]]


def _find(db, card_id):
    """這個 id 的卡；被併掉的 id（舊的頁面、app 從舊的卡片頁拍的、貼紙上的號碼）→ 它現在在的那張；沒有回傳 None。"""
    return next((c for c in db["cards"] if c["id"] == card_id), None) or next((c for c in db["cards"] if any(x["id"] == card_id for x in _joined(c))), None)


def _refresh_name(c, summaries):
    """卡名從掃描讀到的卡名帶入：最多次讀到的那個名字（一樣多取也讀到編號的、再取最近的），用最近一次那樣寫。
    使用者改過的卡名不動；編號只有自己填過的（sub_by）才不動：只改了卡名的卡，編號照樣跟著掃描（以前讀錯的編號會一直留著）。"""
    mine = c.get("name_by") == "user"
    if mine and c.get("sub_by") == "user":
        return False
    scans = sorted([summaries.get(s) or scan_summary(s) for s in c["scans"]], key=lambda s: (s or {}).get("created") or "")
    pick = c.get("read_pick")
    kept = _agreeing(scans, pick)                                # 第 13b 輪 Q-036：讀到的卡不一樣時只看用的那一種（不照掃描的先後）
    named = [s for s in kept if s.get("name_read") and s.get("name_key")]
    if named:
        count = {}
        for i, s in enumerate(named):
            n, num, _ = count.get(s["name_key"], (0, False, 0))
            count[s["name_key"]] = (n + 1, num or bool(s.get("number_read")), i)
        key = max(count, key=lambda k: count[k])
        named = [s for s in named if s["name_key"] == key]
    name = pretty_name(named[-1]["name_read"]) if named else (c.get("name") or NO_NAME)
    # 編號：那個名字最近一次有讀到的；同名的都沒讀到就用別次讀到的（第 13b 輪：以前最近一次只讀到卡名時，前一次讀到的編號會變成空的）
    sub = next((s["sub_read"] for s in reversed(named) if s.get("number_read")), None) or (_best_read(kept, pick) or {}).get("sub_read") or (
        named[-1]["sub_read"] if named else c.get("sub", ""))
    if len(kept) < len([s for s in scans if s]):           # 編號照用的那一次；它沒讀到卡名、合得來的也沒有：不拿另一種讀法的卡名
        best = _best_read(kept, pick)
        name, sub = name if named else NO_NAME, best["sub_read"] or sub
    if mine:
        name = c["name"]
        sub = sub or c.get("sub", "")
    if (name, sub) != (c.get("name"), c.get("sub")):
        c["name"], c["sub"] = name, sub
        return True
    return False


def _rebuild(text=None):
    """沒有 cards.json、備份也不能用：收下過的掃描一次一張卡，照掃描的時間編號。第 28 輪（C1）：同名的不再放在一起，同名的可能是另一張實體卡。
    meta.json 的 card 不看：那是以前的編號。"""
    db = {"version": 1, "next_no": 1, "cards": [], "tray": [], "copies": {}, "migrated": {"at": now(), "grouped": [], "text": text}}
    for sid in sorted(store.all_ids()):
        s = _accepted(sid)
        if s:
            _autofill_label(_new_card(db, [sid], {sid: s}, created=s["created"]), {sid: s})
    return db


def _mirrored(text):
    """備份接得回來就回傳它；沒有、壞掉回傳 None。"""
    try:
        db = json.loads(mirror_file().read_text())
    except (OSError, ValueError):
        return None
    return dict(db, migrated={"at": now(), "grouped": [], "text": text}) if _valid(db) else None


def _load():
    """cards.json 讀進來；沒有、或內容壞掉（留 .bak）就用備份接回來，備份也不能用才從掃描重排（掃描不會丟）。呼叫的地方要拿著 LOCK。
    讀不到（OSError，例如開太多檔案、磁碟出錯）不是壞掉：照樣丟出去、檔案不動，不然實際分數、筆記、送評狀態會被清空。"""
    f = cards_file()
    if not f.exists():
        db = _mirrored(RESTORED_TEXT) or _rebuild()
        _write(db)
        return db
    try:
        db = json.loads(f.read_text())
    except ValueError:                                  # 含 UnicodeDecodeError
        log.exception("cards.json 壞了")
        db = None
    if not _valid(db):
        bak = _backup_broken(f)
        db = _mirrored(RESTORED_TEXT) or _rebuild(BROKEN_TEXT)
        db["migrated"]["backup"] = bak.name
        _write(db)
        return db
    db.setdefault("tray", [])
    if "copies" not in db:                              # 第 28 輪以前的檔案：第一次改它以前留一份原樣的
        keep = f.with_name("cards.before-r28.json")
        if not keep.exists():
            shutil.copyfile(f, keep)
        db["migrated"] = {"at": now(), "grouped": [], "text": NUMBERED_TEXT}   # 以前那一句（同名的放在一起了）已經不是這樣
    fixed = _tolerate(db)
    db.setdefault("copies", {})
    db["next_no"] = max(db["next_no"], 1 + max([x["no"] for c in db["cards"] for x in [c] + _joined(c)], default=0))
    if fixed:
        db["_tolerated"] = fixed
    return db


def _card(db, card_id):
    c = _find(db, card_id) if isinstance(card_id, str) and CARD_ID_RE.match(card_id) else None
    if c is None:
        raise store.NotFound("沒有這張卡")
    return c


def _where(db, scan_id):
    return next((c for c in db["cards"] if scan_id in c["scans"]), None)


def _autofill_label(c, summaries):
    """評級盒標籤上讀到分數的掃描 → 卡片的 PSA 分數自動填（source = "label"，stage = back）。使用者自己填的不動。
    標籤讀到的分數是那次掃描的：那次掃描移走或刪掉，分數跟著走（卡片沒有掃描了也一樣清掉；第 6b 輪：以前留著，標籤被算兩次）。"""
    psa = c.get("psa")
    if (psa and psa.get("source") != "label") or c.get("label_off"):
        return False
    scans = [summaries.get(s) or scan_summary(s) for s in c["scans"]]
    if any(map(_unread, c["scans"], scans)):            # 有一次現在讀不到：標籤可能就在那一次，先不動
        return False
    scans.sort(key=lambda s: (s or {}).get("created") or "")
    lab = [s for s in scans if s and s.get("label") and s["label"].get("grade") is not None]
    if not lab:
        if psa:                                         # 讀到標籤的那次掃描被分出去或刪掉了
            c["psa"] = None
            if c["stage"] == "back":
                c["stage"] = "sent" if c.get("sent_at") else "scanned"
            return True
        return False
    s = lab[-1]
    g = s["label"]["grade"]
    new = {"grade": int(g) if isinstance(g, float) and g.is_integer() else g, "at": s["created"], "cert": s["label"].get("cert") or "",
           "grader": s["label"].get("grader") or "PSA", "source": "label", "scan": s["id"]}
    if psa != new:
        c["psa"] = new
        c["stage"] = "back"
        return True
    return False


def _cert_of(s):
    """評級盒標籤上讀到的證書號碼（沒有就是空字串）。"""
    return str(((s or {}).get("label") or {}).get("cert") or "").strip()


def _certs(c, summaries=None):
    return {_cert_of((summaries or {}).get(sid) or scan_summary(sid)) for sid in c["scans"]} - {""}


def _accepted(sid):
    """收下了的掃描（按過開始：在排隊、在算、算好了、沒算成）→ 摘要；檔案還在傳的、讀不到的回傳 None。"""
    s = scan_summary(sid)
    try:
        return s if s and (s["status"] != "pending" or RUNNING(sid) or store.job(sid)) else None
    except store.NotFound:                              # 剛好被刪掉
        return None


def _place(db, sid, s):
    """收下的掃描放哪裡（第 28 輪 C1）：從卡片頁按「再掃一次」的（meta.json 的 card，app 和網頁都會送）→ 那張卡，那張被併掉的 → 它現在在的那張；
    其他的一律是新的一張、新的編號，卡名、編號、證書號碼一樣也是：是不是同一張實體卡由你說（merge），程式只提醒（_hints）。"""
    target = _find(db, (store.load_meta(sid) or {}).get("card"))
    if target is None:
        _new_card(db, [sid], {sid: s}, created=s["created"])
    else:
        target["scans"].append(sid)
        target["updated"] = now()


def accept(scan_id):
    """收下一次掃描的那一刻（phone_server 的 start，還沒開始算）：放進收藏、給編號。回傳 _brief。"""
    with LOCK:
        return _brief(_where(_open(), scan_id))


def whose(scan_id):
    """這次掃描是幾號（還在算的時候手機一直在問，只讀檔、不同步）。"""
    with LOCK:
        return _brief(_where(_load(), scan_id))


def _brief(c):
    return c and {"id": c["id"], "no": c["no"], "name": c["name"], "first": len(c["scans"]) == 1}


# ---------------------------------------------------------------- 第 28 輪：同一個印刷的第幾張、提醒可能是同一張

def _print_of(c):
    """這張卡是哪一個印刷：{"game", "number", "name", "source"}；卡名和編號都不知道回傳 None。你改過的優先，再來是確認過的身分，再來是讀到的。"""
    done = [s for s in map(scan_summary, c["scans"]) if _ready(s)]
    ident = _identity(c, done) or {}
    sure = ident.get("confirmed_by") in ("picture", "number+name", "manual")
    number = c["sub"] if c.get("sub_by") == "user" else ident.get("number") if sure else c["sub"] if any(s.get("number_read") for s in done) else None
    name = c["name"] if c.get("name_by") == "user" else ident.get("name") if sure else c["name"]
    number, name = (x if isinstance(x, str) else "" for x in (number, name))      # Q-039：讀到的卡名不是字（結果檔壞了一格），不能讓整份收藏打不開
    out = {"game": (_card_read(done, c.get("read_pick")) or {}).get("game"), "number": number or None, "name": norm_name(name) if name != NO_NAME else "",
           "source": ident.get("source_id") if sure else next((s["official_id"] for s in reversed(done) if s.get("official_id")), None)}
    return {k: v if isinstance(v, str) else None for k, v in out.items()} if out["number"] or out["name"] else None   # 存進 copy.print：壞掉的結果檔裡不是字的不存


def _same_print(a, b):
    """同一種卡、同一個編號；有一邊沒讀到編號（或只讀到一個沒有總張數也沒有代號的數字）就要卡名一樣。a、b = _print_of。"""
    if not (a and b) or not _same_read({"game": a["game"], "number_read": a["number"]}, {"game": b["game"], "number_read": b["number"]}) \
            or a["source"] and b["source"] and a["source"] != b["source"]:
        return False
    full = lambda p: bool(p["number"]) and not p["number"].strip().isdigit()
    return full(a) and full(b) or bool(a["name"]) and a["name"] == b["name"]


def _links(c):
    """不靠卡名、編號也知道是同一個印刷的：評級盒的證書號碼、正面是靠哪一次掃描的圖找到的（第 15 輪 L-6 的 print_scan），加上自己的掃描。"""
    return _certs(c) | {s["print_scan"] for s in map(scan_summary, c["scans"]) if s and s.get("print_scan")} | set(c["scans"])


def _print_now(c):
    """_print_of；有一次在重新計算、沒算成的卡，編號和卡名只是暫時讀不到：照給第幾張那時記下來的（第 28 輪審查 F1），除非卡名、卡號都是你填的。"""
    was = (c.get("copy") or {}).get("print")
    mine = c.get("name_by") == c.get("sub_by") == "user"
    return was if was and not mine and not all(_ready(scan_summary(s)) for s in c["scans"]) else _print_of(c)


def _peers(db):
    """{號碼: [同一個印刷的別張卡，照號碼]}。"""
    what, link, piles = {}, {}, {}
    for c in db["cards"]:                               # 先分堆（編號、卡名、_links 有一個一樣才可能）：幾百張也不用每一對都比
        p = what[c["no"]] = _print_now(c)
        link[c["no"]] = _links(c)
        for key in [("no", *re.findall(r"[1-9][0-9]*", p["number"])) if p and p["number"] else None,
                    ("name", p["name"]) if p and p["name"] else None] + [("link", x) for x in link[c["no"]]]:
            if key:
                piles.setdefault(key, {})[c["no"]] = c
    near = lambda a, b: a is not b and (_same_print(what[a["no"]], what[b["no"]]) or bool(link[a["no"]] & link[b["no"]]))
    out = {c["no"]: {} for c in db["cards"]}
    for pile in piles.values():
        for c in pile.values():
            out[c["no"]].update((o["no"], o) for o in pile.values() if near(c, o))
    return {no: [got[k] for k in sorted(got)] for no, got in out.items()}


def _number_copies(db):
    """同一個印刷的第幾張（copy）：照號碼（＝掃描的先後）給，給了就留著；別張刪掉、併掉、改名、重新計算都不影響這一張。
    只有這一張自己改成別的印刷（和 copy.print 比：卡名、編號後來改對了）才換到對的那一組，當那一組最新的一張。回傳有沒有改。"""
    peers, changed = _peers(db), False
    for c in sorted(db["cards"], key=lambda c: c["no"]):
        near, cp, what = peers[c["no"]], c.get("copy"), _print_now(c)
        if not (near or what) or not cp and any((scan_summary(s) or {}).get("status") == "pending" for s in c["scans"]):   # 還在算：算好再給
            continue
        if cp:
            was = cp.get("print")
            if what in (None, was) or was and was["number"] and _same_print(was, what):
                continue
            group = [o for o in db["cards"] if o is not c and (o.get("copy") or {}).get("of") == cp["of"]]   # 以前沒讀到編號、現在讀到了，或改成別的印刷
            if any(o in near for o in group) or not group and (cp["n"] == 1 or _same_print(was, what)) and not any(o.get("copy") for o in near):
                cp["print"], changed = what, True
                continue
        of = next((o["copy"]["of"] for o in near if o.get("copy")), None) or len(db["copies"]) + 1
        db["copies"][str(of)] = db["copies"].get(str(of), 0) + 1
        c["copy"], changed = {"of": of, "n": db["copies"][str(of)], "print": what}, True
    return changed


# 第 28 輪 C5：兩次掃描的四個置中數字（正反面、左右上下）像不像同一張實體卡。量測 out/build/r28/reports/build.md（80 次真實掃描）：
# 同一張卡重掃的差比程式自己說的誤差大，所以每一次再加 blacklabel.REPEAT_SD_FLOOR（已經量過的重掃誤差）。
COPY_SPREAD = 2.5       # 兩張不同的卡，框的位置差多少（標準差，百分點）：真實掃描量到 2.5–3.8，取最小的（比較不容易說成同一張）
ALIKE_LOG10 = 1.0       # 「是同一張」要比「不是」可能 10 倍以上才提醒
APART_Z = 3.0           # 有一個方向差到重掃誤差的 3 倍以上：說可能不是同一張


def _compare(a, b):
    """兩次掃描（摘要）的四個置中數字：(「同一張」比「不同張」可能幾倍的 log10, 差最多的是誤差的幾倍)；沒有一個方向比得了回傳 (0, 0)。
    只比同一種量法的（框線對框線）；誤差大的方向自己就不算數。"""
    from tcg_grader.blacklabel import REPEAT_SD_FLOOR
    log_, far = 0.0, 0.0
    for f, axes in (a.get("axes") or {}).items():
        for k, (x, sx, src) in axes.items():
            y, sy, other = ((b.get("axes") or {}).get(f) or {}).get(k) or (None, None, None)
            if y is None or src != other:
                continue
            same = sx ** 2 + sy ** 2 + 2 * REPEAT_SD_FLOOR ** 2
            wide = same + 2 * COPY_SPREAD ** 2
            log_ += (math.log(wide / same) - (x - y) ** 2 * (1 / same - 1 / wide)) / 2
            far = max(far, abs(x - y) / math.sqrt(same))
    return log_ / math.log(10), far


def _done_scans(c):
    return sorted((s for s in map(scan_summary, c["scans"]) if _ready(s)), key=lambda s: s["created"])


def _why_same(a, b):
    """同一個印刷的兩張卡（各自算好的掃描）為什麼可能是同一張："cert"（評級盒標籤的證書號碼一樣）｜"edges"（四邊留白的比例幾乎一樣）｜None。"""
    ca, cb = ({_cert_of(s) for s in x} - {""} for x in (a, b))
    if ca and cb:
        return "cert" if ca & cb else None
    got = [_compare(x, y) for x in a for y in b]
    return "edges" if got and max(g[0] for g in got) >= ALIKE_LOG10 and max(g[1] for g in got) <= APART_Z else None


def _odd_scans(c, done):
    """一張卡裡看起來不是同一張的掃描 → [{"scan", "why": "print"（認出來是別張卡）｜"edges"（四邊留白的比例差太多）}]。你說過是同一張的（sure_same）不算。"""
    fine = set(c.get("sure_same") or [])
    name = lambda s: (s.get("identity") or {}) if (s.get("identity") or {}).get("confirmed_by") in ("picture", "number+name") else {}

    def differ(a, b):
        if a["id"] in fine and b["id"] in fine:
            return None
        x, y = name(a).get("number"), name(b).get("number")
        return "print" if x and y and not reference._same_number(x, y) else "edges" if _compare(a, b)[1] > APART_Z else None
    if not done:
        return []
    first = sorted(done, key=lambda s: c["scans"].index(s["id"]))          # 放進這張卡的先後：編號（貼紙）是跟著最早放進來的那一次給的
    base = max(first, key=lambda s: sum(not differ(s, o) for o in done))   # 和最多次合得來的那一次當作這張卡，和它對不上的才提醒
    return [{"scan": s["id"], "why": why} for s in done for why in [differ(base, s)] if why]


def _hints(db):
    """每一張卡要多給頁面的：{id: {"copy_text": "第 2 張" 或 None, "twins": 同一個印刷的別張, "maybe_same": [...], "odd_scans": [...]}}。只提醒，不自動併、不自動分。"""
    peers, apart = _peers(db), {frozenset(x) for x in db.get("not_same") or []}
    done = {c["no"]: _done_scans(c) for c in db["cards"]}
    nos = lambda c: [c["no"]] + [x["no"] for x in _joined(c)]
    line = lambda o: {"id": o["id"], "no": o["no"], "name": o["name"], "copy_text": said(o), "copy_note": o.get("copy_note") or "",
                      "thumb": next((s["thumb"] for s in reversed(done[o["no"]]) if s.get("thumb")), None)}

    def said(c):
        cp = c.get("copy")
        alone = not cp or cp["n"] == 1 and not any((o.get("copy") or {}).get("of") == cp["of"] for o in db["cards"] if o is not c)
        return None if alone else "第 %d 張" % cp["n"]
    out, why = {}, {}
    for c in db["cards"]:
        for o in peers[c["no"]]:
            if c["no"] < o["no"] and not any(frozenset((x, y)) in apart for x in nos(c) for y in nos(o)):
                why[(c["no"], o["no"])] = why[(o["no"], c["no"])] = _why_same(done[c["no"]], done[o["no"]])
        out[c["id"]] = {"copy_text": said(c), "twins": [line(o) for o in peers[c["no"]]], "odd_scans": _odd_scans(c, done[c["no"]])}
    for c in db["cards"]:
        out[c["id"]]["maybe_same"] = [dict(line(o), why=why[(c["no"], o["no"])]) for o in peers[c["no"]] if why.get((c["no"], o["no"]))]
    return out


def _shown(db, c):
    """一張卡給頁面的全部：view 加上 _hints。"""
    return dict(view(c), **_hints(db)[c["id"]])


def _sync(db):
    """跟著磁碟上的掃描更新：刪掉的掃描拿掉、收下的掃描放好、卡名和標籤分數跟上。回傳有沒有改。"""
    ids = set(store.all_ids())
    changed = False
    for c in db["cards"]:
        keep = [s for s in c["scans"] if s in ids]
        if keep != c["scans"]:
            c["scans"], changed = keep, True
    if db["tray"]:                                      # 第 28 輪以前「還沒歸位」的：和新掃的一樣，各自一張、各自有編號
        db["tray"], changed = [], True
    placed = {s for c in db["cards"] for s in c["scans"]}
    for sid in sorted(ids - placed):
        s = _accepted(sid)
        if s:
            _place(db, sid, s)
            changed = True
    for c in db["cards"]:
        if _refresh_name(c, {}) | _autofill_label(c, {}):
            c["updated"] = now()
            changed = True
    return _number_copies(db) or changed


def _open():
    """拿著 LOCK 呼叫：讀出來、同步、有改就寫回去。檔案裡有壞掉的欄位（_tolerate 修過）時只讀不寫：等下一次真的改了才寫。"""
    db = _load()
    if _sync(db) and not db.get("_tolerated"):
        _write(db)
    return db


def _commit(db):
    _number_copies(db)
    _write(db)
    _write_calibration(db)


# ---------------------------------------------------------------- 給 API 的

def overview():
    """GET /api/cards：首頁要的全部（卡片、每張全部掃描的摘要、組別、下一步、收藏檔修復的說明、校正筆數）。"""
    with LOCK:
        db = _open()
        more = _hints(db)
        views = [dict(view(c), **more[c["id"]]) for c in sorted(db["cards"], key=lambda c: c["no"])]
        done = lambda s: bool(s) and s.get("status") != "pending"
        placed = sum(1 for c in views for s in c["scan_list"] if done(s))
        pending = sum(1 for sid in store.all_ids() if (scan_summary(sid) or {}).get("status") == "pending")
        acts = next_actions(views)
        n_real = sum(1 for c in views if c.get("psa"))
        groups = [{"key": k, "title": t, "cards": [c["id"] for c in views if c["group"] == k]} for k, t in GROUPS]
        n10 = len(groups[0]["cards"])
        fact = ["%d 張有機會 10" % n10 if n10 else "目前沒有一張有機會 10",
                "PSA 實際分數 %d 筆，還沒校正" % n_real] if views else ["還沒有卡"]
        return {"cards": views, "groups": groups, "next": acts, "next_no": db["next_no"],
                "migrated": db.get("migrated"), "n_cards": len(views),
                "n_scans": placed, "n_pending": pending,      # N 次掃描 = 全部算完的（和紀錄頁同一個數）
                "n_real": n_real, "fact": fact, "stages": STAGES}


def card_page(card_id):
    """GET /api/card/<id>：一張卡和它全部掃描的摘要（四個角的近拍網址也在裡面）。"""
    with LOCK:
        db = _open()
        c = _shown(db, _card(db, card_id))              # 併掉的 id 也找得到：回的是它現在在的那張（頁面照回來的 id 換網址）
    c["scan_list"] = [dict(s, corner_img={f: {k: "/api/scan/%s/corner/%s/%s.jpg" % (s["id"], f, k.lower()) for k in CORNERS}
                                          for f in s.get("faces") or []}) for s in c["scan_list"]]
    return c


def _check_psa(p):
    """使用者填的實際分數：{grade, cert?, grader?, at?}。PSA 的半分只到 8.5；其他公司 1–10 每 0.5。"""
    if not isinstance(p, dict):
        raise store.Invalid("實際分數的格式不對")
    grader = p.get("grader") or "PSA"
    g = p.get("grade")
    if grader not in GRADERS:
        raise store.Invalid("評級公司只能是 " + "、".join(GRADERS))
    if isinstance(g, bool) or not isinstance(g, (int, float)) or not 1 <= g <= 10 or (g * 2) != int(g * 2):
        raise store.Invalid("分數要是 1 到 10（可以有 .5）")
    if grader == "PSA" and g != int(g) and g > 8.5:
        raise store.Invalid("PSA 的半分只到 8.5")
    cert = str(p.get("cert") or "")
    if not CERT_RE.match(cert):
        raise store.Invalid("證書號碼只能有英文、數字和 -，最多 20 個字")
    at = p.get("at") or now()
    if not isinstance(at, str) or not DATE_RE.match(at):
        raise store.Invalid("日期的格式不對")
    return {"grade": int(g) if g == int(g) else float(g), "at": at, "cert": cert, "grader": grader, "source": "typed"}


def update_card(card_id, body):
    """POST /api/card/<id>：改 stage / sent_at / psa / note / name / sub / copy_note（這一張的短註記）/ sure_same（說過是同一張），或 read：讀到的卡不一樣時你核對過、選的那一次掃描（card_read.conflict 裡的一個 id）。回傳改完的卡。"""
    allowed = {"stage", "sent_at", "psa", "note", "name", "sub", "read", "copy_note", "sure_same"}
    bad = set(body) - allowed
    if bad:
        raise store.Invalid("不認得的欄位：" + "、".join(sorted(bad)))
    with LOCK:
        db = _open()
        c = _card(db, card_id)
        new = copy.deepcopy(c)
        if "name" in body:
            name = body["name"].strip() if isinstance(body["name"], str) else ""
            if not 1 <= len(name) <= 60:
                raise store.Invalid("卡名要 1 到 60 個字")
            new["name"], new["name_by"] = name, "user"
        if "sub" in body:
            if not isinstance(body["sub"], str) or len(body["sub"]) > 40:
                raise store.Invalid("卡號最多 40 個字")
            new["sub"], new["sub_by"] = body["sub"].strip(), "user"
        if "read" in body:                              # 第 13b 輪 Q-036：卡名、編號、哪一種卡一起換成那一次讀到的，不算你填的（你自己取過的卡名留著）
            reads = [s for s in map(scan_summary, c["scans"]) if s and (s.get("game") or s.get("number_read"))]
            hit = next((s for s in reads if s["id"] == body["read"]), None)
            if hit is None:
                raise store.Invalid("這張卡沒有這一次讀到的卡名和編號")
            new["read_pick"] = {"use": _read_key(hit), "said": [k for i, k in enumerate(map(_read_key, reads)) if k not in list(map(_read_key, reads))[:i]]}
            new["sub_by"] = "scan"
            _refresh_name(new, {})
        if "note" in body:
            if not isinstance(body["note"], str) or len(body["note"]) > max(MAX_NOTE, len(c.get("note") or "")):   # 兩張併起來的筆記可能比較長：不再加長就存得了（第 28 輪審查 F5）
                raise store.Invalid("筆記最多 %d 個字" % MAX_NOTE)
            new["note"] = body["note"]
        if "copy_note" in body:                         # 第 28 輪 C2：這一張的短註記（「左邊那張」），接在「第 2 張」後面
            if not isinstance(body["copy_note"], str) or len(body["copy_note"].strip()) > max(MAX_COPY_NOTE, len(c.get("copy_note") or "")):
                raise store.Invalid("註記最多 %d 個字" % MAX_COPY_NOTE)
            new["copy_note"] = body["copy_note"].strip()
        if "sure_same" in body:                         # 第 28 輪 C5：「可能不是同一張」的提醒，你說是同一張
            if body["sure_same"] is not True:
                raise store.Invalid("sure_same 只能是 true")
            new["sure_same"] = list(c["scans"])
        if "sent_at" in body:
            if body["sent_at"] is not None and (not isinstance(body["sent_at"], str) or not DATE_RE.match(body["sent_at"])):
                raise store.Invalid("寄出日期的格式不對（例如 2026-12-20）")
            new["sent_at"] = body["sent_at"]
        if "psa" in body:
            if body["psa"] is None:
                if (c.get("psa") or {}).get("source") == "label":
                    new["label_off"] = True              # 使用者把標籤讀到的分數清掉：之後不再自動填
                new["psa"] = None
                if new["stage"] == "back":
                    new["stage"] = "sent" if new.get("sent_at") else "scanned"
            else:
                new["psa"] = _check_psa(body["psa"])
                new["stage"] = "back"
        if "stage" in body:
            if body["stage"] not in STAGES:
                raise store.Invalid("stage 只能是 " + "、".join(STAGES))
            if body["stage"] == "back" and not new.get("psa"):
                raise store.Invalid("先填 PSA 回來的分數")
            if body["stage"] != "back" and new.get("psa") and "psa" not in body:
                raise store.Invalid("這張卡已經有實際分數了：要改階段先把分數清掉")
            new["stage"] = body["stage"]
            if body["stage"] == "sent" and not new.get("sent_at"):
                new["sent_at"] = now()
        if new.get("psa"):                              # 有實際分數的卡就是「PSA 回來了」（分數和「已寄出」一起送也一樣）
            new["stage"] = "back"
        # 記分數或寄出的那一刻：整張卡的估計存下來（先發生的那一次算，之後不改）。只在「本來沒有分數 → 記了分數」「本來沒寄 → 寄出」時：
        # 已經有分數的卡改證書號碼、重送同一個階段不算（第 8 輪審查 R2-4：那時存的估計是知道實際分數以後才算的，不是「當初」）
        if (new.get("psa") and not c.get("psa")) or (body.get("stage") == "sent" and c.get("stage") != "sent"):
            _freeze(new)
        new["updated"] = now()
        c.clear()
        c.update(new)
        _commit(db)
        return _shown(db, c)


# ---------------------------------------------------------------- 合併、還原（第 28 輪 C3、C4）

_RANK = {"scanned": 0, "skip": 1, "fix": 1, "send": 1, "sent": 2, "back": 3}   # 兩邊進度不一樣時留走得比較遠的
_bare = lambda c: copy.deepcopy({k: v for k, v in c.items() if k != "joined"})


def _vouched(c):
    """併的時候你說「是同一張」講到的掃描：這張卡裡正在提醒「可能不是同一張」的、還沒算好的不算（你沒有答過；第 28 輪審查 F3）。"""
    done = _done_scans(c)
    ok = {s["id"] for s in done} - {o["scan"] for o in _odd_scans(c, done)} | set(c.get("sure_same") or [])
    return [s for s in c["scans"] if s in ok or len(c["scans"]) == 1]


def _join(t, c, at):
    """卡片 c 併進 t 以後的樣子（純函式，不改 t、c，沒有 joined）。哪一邊的留下來：_join_rows 照這裡講給你看。"""
    out, c = _bare(t), copy.deepcopy(c)
    out["scans"] += [x for x in c["scans"] if x not in out["scans"]]
    for key, glue in (("note", "\n"), ("copy_note", "／")):
        if c.get(key):
            out[key] = (out[key] + glue if out.get(key) and out[key] != c[key] else "") + c[key]
    for key, by in (("name", "name_by"), ("sub", "sub_by")):
        if c.get(by) == "user" and out.get(by) != "user":
            out[key], out[by] = c.get(key, ""), "user"
    typed = lambda x: bool(x.get("psa")) and x["psa"].get("source") != "label"
    theirs = typed(c) and not typed(t) or bool(c.get("psa")) and not t.get("psa")
    if theirs:
        out["psa"] = c["psa"]
    fz = (c if theirs else t).get("frozen_estimate") or t.get("frozen_estimate") or c.get("frozen_estimate")   # 存下來的估計跟著留下來的那個分數
    if fz:
        out["frozen_estimate"] = copy.deepcopy(fz)
    if c.get("label_off"):
        out["label_off"] = True
    if c.get("read_pick") and not t.get("read_pick"):
        out["read_pick"] = c["read_pick"]
    out["stage"] = "back" if out.get("psa") else c["stage"] if _RANK[c["stage"]] > _RANK[t["stage"]] else t["stage"]
    out["sent_at"] = t.get("sent_at") or c.get("sent_at")
    out["sure_same"] = list(dict.fromkeys(_vouched(t) + _vouched(c)))   # 你說了是同一張：兩邊的不再互相提醒；本來就在問的那一次你沒答，繼續問
    out["updated"] = at
    return out


def _joint(t, c, at):
    """_join，再照合起來的掃描帶一次卡名和標籤分數。第幾張（copy）：合起來是哪一個印刷就留那一邊的，都不是留 t 的；不拿新的，還原才回得去。"""
    out = _join(t, c, at)
    _refresh_name(out, {})
    _autofill_label(out, {})
    had, what = [x["copy"] for x in (t, c) if x.get("copy")], _print_of(out)
    if had:
        out["copy"] = copy.deepcopy(next((x for x in had if _same_print(x.get("print"), what)), had[0]))
    return out


def _join_rows(t, c, out):
    """併的時候哪一邊的留下來：[{"what", "keep", "drop": 沒有用到的那一邊（還原就回來）或 None}]，兩邊一樣的、都沒有的不列。"""
    rows, no = [], lambda x: "Nº %d" % x["no"]
    cert = lambda x: (x.get("psa") or {}).get("cert") or ""
    two = bool(t.get("psa") and c.get("psa")) and cert(t) != cert(c)          # 兩邊的證書號碼不一樣：分數一樣也要看得出沒有用到哪一個
    grade_ = lambda x: "%s %s%s" % (x["psa"].get("grader") or "PSA", _num(x["psa"]["grade"]), "・證書 " + cert(x) if two and cert(x) else "")

    def row(what, mine, theirs, kept):
        """mine、theirs = 兩邊的字（沒有是 None）；kept = "t"／"c"／"both"。"""
        if mine == theirs or not (mine or theirs):
            return
        if kept == "both":
            rows.append({"what": what, "keep": "兩邊的，接在一起" if mine and theirs else "%s 的「%s」" % (no(t) if mine else no(c), mine or theirs), "drop": None})
            return
        a, b = ((t, mine), (c, theirs)) if kept == "t" else ((c, theirs), (t, mine))
        rows.append({"what": what, "keep": "%s 的「%s」" % (no(a[0]), a[1]), "drop": "%s 的「%s」" % (no(b[0]), b[1]) if b[1] else None})
    row("卡名", t["name"], c["name"], "c" if c.get("name_by") == "user" and t.get("name_by") != "user" else "t")
    row("卡號", t.get("sub") or None, c.get("sub") or None, "c" if c.get("sub_by") == "user" and t.get("sub_by") != "user" else "t")
    row("這一張的註記", t.get("copy_note") or None, c.get("copy_note") or None, "both")
    row("筆記", t.get("note") or None, c.get("note") or None, "both")
    if t.get("psa") and c.get("psa") and t["psa"] != c["psa"] and grade_(t) == grade_(c):
        rows.append({"what": "實際分數", "keep": "兩邊都是 %s" % grade_(t), "drop": None})
    else:
        row("實際分數", grade_(t) if t.get("psa") else None, grade_(c) if c.get("psa") else None, "c" if out.get("psa") == c.get("psa") and out.get("psa") != t.get("psa") else "t")
    step = lambda x: STAGES[x["stage"]] if x["stage"] != "scanned" else None                  # 「待決定」是還沒有進度，不是資料
    row("進度", step(t), step(c), "c" if out["stage"] == c["stage"] else "t")
    row("寄出日期", (t.get("sent_at") or "")[:10] or None, (c.get("sent_at") or "")[:10] or None, "t" if t.get("sent_at") else "c")
    fz = lambda x: (x.get("frozen_estimate") or {}).get("text")
    row("當初存下來的預估", fz(t), fz(c), "c" if out.get("frozen_estimate") == c.get("frozen_estimate") and out.get("frozen_estimate") != t.get("frozen_estimate") else "t")
    return rows


def _joined_line(j):
    """頁面上「原本的 Nº 12 併進來了」那一行。"""
    c = j["from"]
    return {"id": c["id"], "no": c["no"], "name": c["name"], "at": j["at"], "scans": c["scans"], "nos": [x["no"] for x in _joined(c)],
            "dropped": [r for r in _join_rows(j["into"], c, j["after"]) if r["drop"]]}


def _score(c):
    """(整張卡現在的分數那幾個字, 有沒有新的那一個分數（best）, 有沒有舊的程式算的掃描)：和卡片頁的章同一個。"""
    v = view(c)
    b, word, text = v["best"], v["stamp"]["word"], v["stamp"]["text"]
    if v["busy"]:
        text = "還在算"
    elif b and not c.get("psa"):
        text = "%s %s（範圍 %s）" % ("最多" if b["at_most"] else "預估", b["grade"], b["range_text"])
    elif not c.get("psa") and v["estimate"]["hi"] is None:
        text = "看不出分數"
    elif not text.startswith("最多"):
        text = "%s %s" % (word, text)
    return text, bool(b), any(_ready(s) and not s.get("estimate") for s in v["scan_list"])


def merge_plan(card_id, into):
    """POST /api/card/<id>/merge {into, dry: true}：還沒併，先看會怎樣：哪個號碼留著、哪一邊的資料留下來、整張卡的分數從多少變多少、要小心什麼。"""
    with LOCK:
        db = _open()
        c, t = _card(db, card_id), _card(db, into)
        if c is t:
            raise store.Invalid("不能併到自己")
        out = _joint(t, c, now())
        warn = []
        a, b = _print_of(t), _print_of(c)
        if a and b and not _same_print(a, b):
            warn.append("兩張讀到的卡不一樣：%s ／ %s" % tuple(" ".join(x for x in (k["name"], k.get("sub")) if x) for k in (t, c)))
        ct, cc = (_certs(x) | {(x.get("psa") or {}).get("cert") or ""} - {""} for x in (t, c))   # 標籤上讀到的和你填的
        if ct and cc and not ct & cc:
            warn.append("兩張的證書號碼不一樣：不會是同一張")
        elif any(_compare(x, y)[1] > APART_Z for x in _done_scans(t) for y in _done_scans(c)):
            warn.append("兩張四邊留白的比例差很多，比較像不同的兩張")
        was, now_ = [_score(x) for x in (t, c)], _score(out)
        note = "裡面有一次是舊的程式算的：重新計算那一次以後，整張卡才給得出新的分數" if now_[2] and not now_[1] and any(x[1] for x in was) and not out.get("psa") else None
        return {"into": {"id": t["id"], "no": t["no"]}, "gone": {"id": c["id"], "no": c["no"]}, "n_scans": len(out["scans"]),
                "rows": _join_rows(t, c, out), "warn": warn, "score": {"into": was[0][0], "gone": was[1][0], "now": now_[0], "note": note}}


def merge(card_id, into):
    """POST /api/card/<id>/merge {into}：這張併到 into（號碼留 into 的），掃描全部接過去，整張卡的分數馬上重新合一次（每一次掃描自己的結果不動）。
    併之前兩張的整筆存在 joined：還原（unmerge）靠它，被併掉的號碼也照樣找得到這張。"""
    with LOCK:
        db = _open()
        c, t = _card(db, card_id), _card(db, into)
        if c is t:
            raise store.Invalid("不能併到自己")
        pos = db["cards"].index(c)
        _merge_into(db, t, c, pos, now())
        db["cards"].remove(c)
        _commit(db)
        return _shown(db, t)


def _merge_into(db, t, c, pos, at):
    was, before = t.get("joined") or [], _bare(t)
    out = _joint(t, c, at)
    t.clear()
    t.update(out, joined=was + [{"at": at, "from": copy.deepcopy(c), "into": before, "after": copy.deepcopy(out), "pos": pos}])


def _carry(state, was, cur):
    """併完以後你在 was → cur 之間改的（筆記、進度、分數、又掃的…）搬到還原出來的 state 上。程式自己從掃描帶的卡名、標籤分數不搬（之後照掃描再帶一次）；
    第幾張也不搬，除非是你改了卡名、又掃了才換的。"""
    label = (cur.get("psa") or {}).get("source") == "label"
    auto = {"scans", "joined", "updated", "copy"} | ({"name", "name_by"} if cur.get("name_by") != "user" else set()) | ({"sub", "sub_by"} if cur.get("sub_by") != "user" else set()) | (
        {"psa", "stage"} if label else set())
    moved = [s for s in cur["scans"] if s not in was["scans"] and s not in state["scans"]]
    state["scans"] += moved
    changed = [k for k in {**was, **cur} if k not in auto and was.get(k) != cur.get(k)]
    changed += [k for k in ("name", "sub") if k + "_by" in changed and k not in changed]   # 你填的剛好和程式帶的一樣：也是你填的，要跟著搬
    for k in changed:
        if k in cur:
            state[k] = copy.deepcopy(cur[k])
        else:
            state.pop(k, None)
    if not (moved or changed):
        return
    state["updated"] = cur["updated"]
    _refresh_name(state, {})
    nth = lambda c: {k: (c.get("copy") or {}).get(k) for k in ("of", "n")}
    own, new, what = (state.get("copy") or {}).get("print"), (cur.get("copy") or {}).get("print"), _print_of(state)
    if nth(cur) != nth(was) and (moved or {"name", "sub", "read_pick"} & set(changed)) and _same_print(new, what) and not (own and own["number"] and _same_print(own, what)):
        state["copy"] = copy.deepcopy(cur["copy"])      # 原本的第幾張還對的話留原本的


def unmerge(card_id, no=None):
    """POST /api/card/<id>/unmerge {no}：把併進來的那一張分回去，兩張都回到併之前：編號、id、筆記、註記、進度、分數、掃描一欄不差。
    併了以後才改的、才掃的留在這一張；那段時間刪掉或移走的掃描不會回來。不是最後併的那一張也可以：後面併的照順序再併一次。"""
    with LOCK:
        db = _open()
        t = _card(db, card_id)
        was = t.get("joined") or []
        k = next((i for i, j in reversed(list(enumerate(was))) if no is None or j["from"]["no"] == no), None)
        if k is None:
            raise store.Invalid("這張卡沒有併進來的 Nº %s" % no if no is not None else "這張卡沒有併過別張")
        here = set(t["scans"])
        back = copy.deepcopy(was[k]["from"])
        state, kept, last = copy.deepcopy(was[k]["into"]), was[:k], was[k]["after"]
        for j in was[k + 1:]:
            _carry(state, last, j["into"])
            before = copy.deepcopy(state)
            state = _joint(state, j["from"], j["at"])
            kept = kept + [dict(j, into=before, after=copy.deepcopy(state))]
            last = j["after"]
        _carry(state, last, _bare(t))
        back["scans"] = [s for s in back["scans"] if s in here]
        state["scans"] = [s for s in state["scans"] if s in here and s not in back["scans"]]
        t.clear()
        t.update(state, **({"joined": kept} if kept else {}))
        db["cards"].insert(min(was[k]["pos"], len(db["cards"])), back)
        _commit(db)
        return {"card": _shown(db, t), "back": _shown(db, back)}


def apart(card_id, other):
    """POST /api/card/<id>/apart {other}：「可能是同一張」你說不是：這兩張不再提醒。"""
    with LOCK:
        db = _open()
        c, o = _card(db, card_id), _card(db, other)
        if c is o:
            raise store.Invalid("這是同一張卡")
        _not_same(db, c, o)
        _commit(db)
        return _shown(db, c)


def _not_same(db, a, b):
    pair = sorted((a["no"], b["no"]))
    if pair not in db.setdefault("not_same", []):
        db["not_same"].append(pair)


def split(card_id, scan_id):
    """POST /api/card/<id>/split {scan}：這一次掃描分出去變成新的一張（新的號碼），之後不再提醒這兩張可能是同一張。
    分完剛好就是併之前的兩張：等於還原，原本的號碼回來（第 28 輪審查 F4：貼紙上的號碼才不會打開另一張）。"""
    with LOCK:
        db = _open()
        c = _card(db, card_id)
        if scan_id not in c["scans"]:
            raise store.NotFound("這張卡沒有這次掃描")
        if len(c["scans"]) < 2:
            raise store.Invalid("這張卡只有這一次掃描，不用分")
        have = [(j["from"], set(j["from"]["scans"]) & set(c["scans"])) for j in c.get("joined") or []]
        gone = next((x for want in ({scan_id}, set(c["scans"]) - {scan_id}) for x, got in have if got == want), None)
        if gone:
            unmerge(c["id"], gone["no"])
            db = _open()
            _not_same(db, _card(db, c["id"]), _card(db, gone["id"]))
            _commit(db)
            return _shown(db, _where(db, scan_id))
        c["scans"].remove(scan_id)
        c["updated"] = now()
        s = scan_summary(scan_id) or {}
        nc = _new_card(db, [scan_id], {}, created=s.get("created"))
        if not s.get("name_read"):
            nc["name"], nc["sub"] = c["name"], c.get("sub", "")
        _not_same(db, c, nc)
        _autofill_label(c, {})
        _autofill_label(nc, {})
        _commit(db)
        return _shown(db, nc)


def _removable(c):
    """沒有掃描、也沒有使用者自己的資料（填的分數、筆記、改過的卡名、送評進度）的卡：拿掉。"""
    return not c["scans"] and not c.get("note") and not c.get("copy_note") and not c.get("psa") and c["stage"] == "scanned" and c.get("name_by") != "user"


def delete_card(card_id):
    """POST /api/card/<id>/delete：刪掉一張沒有掃描的卡（還留著筆記或填的分數、使用者自己決定不要的）。號碼不再用。"""
    with LOCK:
        db = _open()
        c = _card(db, card_id)
        if c["scans"]:
            raise store.Invalid("這張卡還有 %d 次掃描：先把掃描移到別張卡或刪掉，才能刪這張卡" % len(c["scans"]))
        db["cards"].remove(c)
        _commit(db)
        return {"ok": True, "id": card_id}


def grade_scan(scan_id, psa, company, cert):
    """POST /api/scan/<id>/grade：這次掃描已經放進卡片 → 分數寫在卡片上（source typed，和 POST /api/card/<id> 同一套檢查），
    回傳改完的卡；psa = None 是清掉卡片上的分數。不在任何一張卡（還沒歸位）回傳 None：照舊寫在這一筆（scan.set_grade）。"""
    store.path(scan_id)
    with LOCK:
        db = _open()
        c = _where(db, scan_id)
        if c is None:
            return None
        return update_card(c["id"], {"psa": None if psa is None else {"grade": psa, "grader": company or "PSA", "cert": cert}})


def assign(scan_id, body):
    """POST /api/scan/<id>/assign {card} 或 {new: true}：這次掃描放進哪一張卡。那張卡只有這一次掃描：等於整張併過去（merge，號碼照樣找得到、還原得回去）。"""
    store.path(scan_id)
    if not isinstance(body, dict) or (bool(body.get("new")) == isinstance(body.get("card"), str)):
        raise store.Invalid("要說放進哪一張卡（card），或是新的一張（new: true）")
    with LOCK:
        db = _open()
        target = None if body.get("new") else _card(db, body["card"])
        old = _where(db, scan_id)
        if old is not None and (old is target or target is None and len(old["scans"]) == 1):
            return _shown(db, old)
        if old is not None and (target is None or len(old["scans"]) == 1):
            return split(old["id"], scan_id) if target is None else merge(old["id"], target["id"])
        if old is not None:
            old["scans"].remove(scan_id)
            old["updated"] = now()
            _autofill_label(old, {})
        if target is None:
            target = _new_card(db, [scan_id], {}, created=_id_time(scan_id))
        else:
            target["scans"].append(scan_id)
            target["updated"] = now()
        _autofill_label(target, {})
        _commit(db)
        return _shown(db, target)


def forget_scan(scan_id):
    """刪掉一次掃描以後：從卡片裡拿掉，號碼不再用。卡片沒有掃描了，而且沒有筆記、沒有實際分數、還在「待決定」才一起拿掉。"""
    with LOCK:
        if not cards_file().exists():
            return
        db = _load()
        c = _where(db, scan_id)
        if c is not None:
            c["scans"].remove(scan_id)
            c["updated"] = now()
            _autofill_label(c, {})
            if _removable(c):
                db["cards"].remove(c)
        _CACHE.pop(scan_id, None)
        _commit(db)


def card_merge_of(c, scan_id):
    """合約 G：這次掃描自己的讀數和整張卡合起來的比 {card_id, differs, text}。整張卡合不起來（只有手做的舊結果）回傳 None。"""
    scans = sorted([s for s in (scan_summary(x) for x in c["scans"]) if _ready(s)], key=lambda s: s["created"])
    merged = merged_for([s["id"] for s in scans])
    if not merged:
        return None
    try:
        result = store.load(scan_id)
    except (KeyError, OSError):
        log.exception("掃描 %s 的結果讀不到", scan_id)
        return None
    if result is None:
        return None
    from tcg_grader import grade
    out = dict(grade.scan_vs_card(merged, scan_id, result), card_id=c["id"], name=c["name"], n_scans=merged["n_scans_used"], card_estimate=None, best=best_estimate(merged, scans))
    est = merged_estimate(merged, scans)
    if merged["n_scans_used"] >= 2 and est:             # 這張卡有兩次以上能用的掃描：單次的頁面要把整張卡合起來的讀數當主角（第 7e 輪 C-2）
        out["card_estimate"] = {k: est.get(k) for k in ("kind", "text", "word", "phrase", "lo", "hi", "ceiling_text", "from_text",
                                                        "unsupported_text", "centring_text",   # 第 8 輪 Q-011：滿版卡那一句整張卡的章也要有
                                                        "worst_text", "n_scans")}   # 審查 R2-1：標記以後頁面直接用這一份畫整張卡的章（最低那一行、幾次合起來）
    return out


def seen_again(scan_id):
    """這次掃描的候選裡，這張卡別次掃描在同一處也看到的（整張卡合起來 seen_in 兩次以上）：{面: [候選 id]}。
    單次的頁面不能把它們收成「多半是灰塵，吹掉再掃一次還在的才會列出來」：已經在別次還在了（第 7e 輪審查）。
    沒歸位、這張卡只有一次、隔著評級盒的卡回傳 {}。"""
    with LOCK:
        c = _where(_open(), scan_id)
    if c is None:
        return {}
    scans = sorted([s for s in (scan_summary(x) for x in c["scans"]) if _ready(s)], key=lambda s: s["created"])
    merged = merged_for([s["id"] for s in scans])
    if not merged or merged["through_slab"] or merged["n_scans_used"] < 2:
        return {}
    out = {}
    for s in merged["sites"]:
        if len(s["seen_in"]) >= 2 and scan_id in s["seen_in"]:
            out.setdefault(s["face"], []).extend((s.get("ids") or {}).get(scan_id) or [])
    return {f: sorted(set(ids)) for f, ids in out.items()}


def scan_place(scan_id):
    """GET /api/scan/<id> 算完時多帶的：這次掃描在哪一張卡（沒有收下過的掃描是 None）。"""
    with LOCK:
        c = _where(_open(), scan_id)
        return dict(card=_brief(c), **({"card_merge": card_merge_of(c, scan_id)} if c else {}))


# ---------------------------------------------------------------- 校正（實際分數 vs 程式的估計）

def _local_record(result, card, real):
    from tcg_grader import grade
    v = result.get("verdict") or {}
    p = v.get("predicted") or {}
    sites = v.get("sites") or {}
    faces = result.get("faces") or {}
    slab = result.get("slab") if isinstance(result.get("slab"), dict) else {}
    cen = {}
    for f in FACES:
        c = (faces.get(f) or {}).get("centering") or {}
        cen[f] = grade.cen_record(c) if c.get("ok") or c.get("axes") else None
    return {"scan_id": result.get("id"), "card_id": card["id"] if card else None, "created": result.get("created"),
            "real": real,
            "tool": {**grade.tool_range(p), "text": p.get("text"),
                     "state": v.get("state"),
                     "decisive": sites.get("decisive", len(v.get("decisive") or []) if isinstance(v.get("decisive"), list) else None),
                     "open": sites.get("open")},
            "centring": cen,
            "px_per_mm": {f: (faces.get(f) or {}).get("px_per_mm") for f in FACES},
            "through_slab": bool(slab.get("in_slab") or p.get("through_slab"))}


def _record(result, card, real):
    """一筆校正紀錄。管線那邊有 grade.calibration_record 就用它（同一份合約），沒有就用這裡的。"""
    rec = _local_record(result, card, real)
    try:
        from tcg_grader import grade
        fn = getattr(grade, "calibration_record", None)
        theirs = fn(result, card) if fn else None
    except Exception:
        log.exception("校正紀錄做不出來，用簡單的那一份")
        theirs = None
    if isinstance(theirs, dict) and theirs.get("scan_id"):
        rec = dict(rec, **{k: v for k, v in theirs.items() if v is not None})
        rec["real"], rec["card_id"] = real, card["id"] if card else None
    return rec


def _g(x):
    return int(x) if isinstance(x, float) and x.is_integer() else x


def real_grades(db=None):
    """{掃描 id: {"grade", "source", "grader"}}：卡片上的實際分數（填的或標籤讀到的），沒歸位的掃描讀到的標籤，和舊的單筆分數。
    放進卡片的掃描只看卡片上的 psa（唯一的來源）：卡片沒有分數，這一筆留著的舊分數（result.grade）或標籤都不算（第 6b 輪）。"""
    with LOCK:
        db = db or _open()
        out = {}
        placed = set()
        for c in db["cards"]:
            placed.update(c["scans"])
            if c.get("psa"):
                for sid in c["scans"]:
                    out[sid] = {"grade": _g(c["psa"]["grade"]), "source": c["psa"].get("source"), "grader": c["psa"].get("grader") or "PSA"}
        for sid in store.all_ids():
            if sid in placed:
                continue
            s = scan_summary(sid)
            if not s:
                continue
            if s.get("label"):
                out[sid] = {"grade": _g(s["label"]["grade"]), "source": "label", "grader": s["label"].get("grader") or "PSA"}
            elif s.get("legacy_grade"):
                out[sid] = {"grade": s["legacy_grade"]["psa"], "source": "typed", "grader": s["legacy_grade"].get("company") or "PSA"}
        return out


def records(db=None):
    with LOCK:
        db = db or _open()
        real = real_grades(db)
        out = []
        for sid in sorted(real):
            if not _ready(scan_summary(sid)):           # 第 10 輪 Q-021：和卡片頁同一條（重新計算被中斷的 lost 也不算），紀錄、總結、jsonl 跟著
                continue
            try:
                r = store.load(sid)
                if r is None:
                    continue
                r.setdefault("id", sid)
                out.append(_record(r, _where(db, sid), real[sid]))
            except Exception:                           # 第 20 輪 Q-045：一筆裡面的東西不對（例如 centering.axes.lr 是數字），只少那一筆
                log.exception("掃描 %s 的校正紀錄做不出來，這一筆不列", sid)
        return out


def _write_calibration(db):
    """有實際分數的掃描一筆一行寫進 calibration.jsonl（和 cards.json 放一起）。內容沒變不寫；0 筆而且檔案不存在就不建。"""
    recs = records(db)
    f = calibration_file()
    text = "".join(json.dumps(store.clean(r), ensure_ascii=False, sort_keys=True) + "\n" for r in recs)
    if not recs and not f.exists():
        return recs
    if f.exists() and f.read_text() == text:
        return recs
    tmp = f.with_name(".calibration-%d.tmp" % threading.get_ident())
    tmp.write_text(text)
    os.replace(tmp, f)
    return recs


def _judged(r):
    t = r.get("tool") or {}
    return t.get("low") is not None or t.get("ceiling") is not None   # 只有上限（有角沒判到）也算判得出來


def summary(recs, ests=None):
    """校正紀錄 → 一句白話，一張卡一筆（和首頁的「PSA 實際分數 N 筆」同一個單位）。
    ests = {卡片 id: {text, through_slab, scans}}（_card_said：存下來的整張卡估計，沒有就用現在的）：有給的卡用它（Q-004），不用最近一次單次掃描的讀數。
    沒給的（沒歸位的掃描）用最近一次判得出來的掃描；一次都判不出來的卡照樣列一筆（「看不出來」）。判不出來的其他掃描不算，只在最後講有幾次。
    隔著評級盒的排在前面（「本程式隔著盒子估」），最多列 3 張，再多寫「等」（第 6 輪審查：以前一掃描一筆，糊的那次也算，評級盒那筆被「…」截掉）。
    回傳 (句子, 每張卡一個掃描 id)：那張卡最近一次判得出來的那一次（校正紀錄裡代表那張卡的那一筆，n_cards 數它）；
    句子用的整張卡估計可能合了更多次，那幾次在 ests 的 scans（第 8 輪審查 R2-8）。"""
    by = {}
    for r in recs:
        by.setdefault(r.get("card_id") or "scan:" + r["scan_id"], []).append(r)
    picked, unjudged = [], 0
    for rs in by.values():
        rs = sorted(rs, key=lambda r: r.get("created") or r["scan_id"])
        ok = [r for r in rs if _judged(r)]
        pick = ok[-1] if ok else rs[-1]
        e = ests.get(pick.get("card_id")) if ests else None
        if e:                                           # 用整張卡的估計：沒算的是整張卡沒用到、自己也看不出來的那幾次
            unjudged += sum(1 for r in rs if r["scan_id"] not in e["scans"] and not _judged(r))
        else:
            unjudged += sum(1 for r in rs if r is not pick and not _judged(r))
        picked.append(pick)
    if not picked:
        return "0 筆：還沒有任何一張卡的實際分數，分數還沒校正", []
    def said(r):                                        # (一句, 隔著評級盒)：整張卡的估計優先
        e = (ests or {}).get(r.get("card_id"))
        return (e["text"], e["through_slab"]) if e else (r["tool"].get("text") if _judged(r) else "看不出來", bool(r.get("through_slab")))
    picked.sort(key=lambda r: (not said(r)[1], r.get("card_id") or "~" + r["scan_id"]))
    parts = ["%s %s，本程式%s估 %s" % (r["real"].get("grader") or "PSA", _num(_g(r["real"]["grade"])), "隔著盒子" if said(r)[1] else "",
                                    said(r)[0]) for r in picked[:3]]
    line = "%d 筆：%s%s" % (len(picked), "；".join(parts), "等" if len(picked) > 3 else "")
    if unjudged:
        line += "（另有 %d 次掃描本程式看不出來，沒有算）" % unjudged
    return line, [r["scan_id"] for r in picked]


def calibration():
    """GET /api/calibration：全部紀錄（一次掃描一筆，給以後擬合用）＋一行白話總結（一張卡一筆，用整張卡的估計，見 summary）。這一輪不拿它調任何門檻。"""
    with LOCK:
        db = _open()
        recs = _write_calibration(db)
        ests = {c["id"]: _card_said(c) for c in db["cards"] if c.get("psa")}
    line, used = summary(recs, ests)
    return {"records": recs, "summary": line, "n": len(recs), "n_cards": len(used), "summary_scans": used, "tuned": False,
            "note": "只記下來對照，這一輪沒有拿它調任何門檻"}
