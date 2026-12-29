"""掃描紀錄：每次掃描一個資料夾 out/scans/<id>/，不用資料庫。

  upload/<欄位>.<副檔名>   手機傳來的原始檔，一個位元組都不改（欄位 = front / back / front_sweep / back_sweep，
                           front_fringe / back_fringe 條紋影片：只存、還沒有東西分析；meta.json 拍攝紀錄：app 在照片之後傳的 JSON）
  result.json              全部結果（判定、量測、候選、人工標記、AI 意見、實際 PSA 分數）
  img/、crop/              給手機看的圖

id 是伺服器自己產生的時間字串；使用者輸入的文字不會變成路徑的任何一部分。
"""
import csv
import fcntl
import io
import json
import math
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .runlog import log

ROOT = Path(os.environ.get("TCG_SCANS") or Path(__file__).resolve().parent.parent / "out" / "scans")   # TCG_SCANS：測試用的伺服器把紀錄放別的地方，不碰卡主的
ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
SLOTS = ("front", "back", "front_sweep", "back_sweep", "meta", "front_fringe", "back_fringe")
VIDEO_SLOTS = ("front_fringe", "back_fringe")          # 只收影片
MAX_META = 256 * 1024                                   # meta.json 最大 256 kB
EXTS = (".jpg", ".heic", ".png", ".mov", ".mp4")
lock = threading.RLock()                                # 讀改寫 result.json 的時候拿著


class NotFound(KeyError):
    """沒有這筆掃描、這張卡、這張圖…：HTTP 回 404。程式自己的錯丟的 KeyError 不是這個（回 500，手機才不會當成掃描被刪掉）。"""


class Invalid(ValueError):
    """送來的內容不對，訊息是給人看的：HTTP 回 400。程式自己的錯丟的 ValueError 不是這個（回 500）。"""


def clean(o):
    """變成 JSON 寫得出去、手機也讀得進來的東西：numpy 轉成一般數字，NaN 和無限大變成 null（JSON.parse 不收 NaN）。"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def new_id():
    with lock:
        while True:
            scan_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
            if not (ROOT / scan_id).exists():
                (ROOT / scan_id / "upload").mkdir(parents=True)
                return scan_id


def path(scan_id):
    """這次掃描的資料夾。id 的格式不對或資料夾不存在就丟 NotFound（不讓奇怪的字串變成路徑）。"""
    if not isinstance(scan_id, str) or not ID_RE.match(scan_id) or not (ROOT / scan_id).is_dir():
        raise NotFound("沒有這筆掃描")
    return ROOT / scan_id


def upload(scan_id, slot):
    """這個欄位的原始檔路徑，沒有就回傳 None。"""
    if slot == "meta":
        f = path(scan_id) / "upload" / "meta.json"
        return f if f.exists() else None
    for ext in EXTS:
        f = path(scan_id) / "upload" / (slot + ext)
        if f.exists():
            return f
    return None


def put_upload(scan_id, slot, ext, tmp):
    """把已經寫好的暫存檔搬成這個欄位的原始檔（同一欄位重傳會換掉舊的）。"""
    if slot not in SLOTS or slot == "meta" or ext not in EXTS:
        raise NotFound("欄位或檔案種類不對")
    with lock:                                          # 同一格同時傳兩份：一份一份換，最後只留一個檔案
        dst = path(scan_id) / "upload" / (slot + ext)
        os.replace(tmp, dst)
        for other in EXTS:
            if other != ext:
                dst.with_name(slot + other).unlink(missing_ok=True)
    return dst


def put_meta(scan_id, raw):
    """app 傳來的拍攝紀錄（JSON 物件，最多 256 kB）存成 upload/meta.json：原樣存，不改一個位元組。格式不對丟 Invalid。"""
    if len(raw) > MAX_META:
        raise Invalid("拍攝紀錄太大（最多 256 kB）")
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise Invalid("拍攝紀錄不是 JSON")
    if not isinstance(obj, dict):
        raise Invalid("拍攝紀錄要是 JSON 物件")
    f = path(scan_id) / "upload" / "meta.json"
    tmp = f.with_name(".tmp-meta-%d" % threading.get_ident())
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, f)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return f


def load_meta(scan_id):
    """upload/meta.json 讀成 dict；沒有或壞掉回傳 None。"""
    try:
        f = upload(scan_id, "meta")
        obj = json.loads(f.read_text()) if f else None
    except (KeyError, ValueError, OSError):
        return None
    return obj if isinstance(obj, dict) else None


BROKEN = "result.json.broken"


def _read_result(f):
    try:
        r = json.loads(f.read_text())
    except FileNotFoundError:
        return None
    if not isinstance(r, dict):
        raise ValueError("result.json 不是 JSON 物件")
    return r


def load(scan_id):
    """result.json；沒有回傳 None。內容壞掉（斷電）的那一份改名留著（result.json.broken），當成沒有結果：重新計算就好，不會害到別的掃描。
    讀不出來（OSError，例如開太多檔案）不是壞掉：照樣丟出去，檔案不動。"""
    f = path(scan_id) / "result.json"
    try:
        return _read_result(f)
    except ValueError:
        pass
    with lock:                                          # 拿著鎖再讀一次：剛剛可能已經換成新的、好的
        try:
            return _read_result(f)
        except ValueError:
            bad = f.with_name(BROKEN)
            if bad.exists():
                bad = f.with_name("%s-%s" % (BROKEN, time.strftime("%Y%m%d-%H%M%S")))
            os.replace(f, bad)
            log.exception("掃描 %s 的 result.json 壞了，改名成 %s", scan_id, bad.name)
            return None


def broken(scan_id):
    """這一筆有沒有壞掉、收起來的結果。"""
    return any(path(scan_id).glob(BROKEN + "*"))


def _to_disk(fd):
    """macOS 的 fsync 只送到硬碟自己的快取，斷電還是會掉：F_FULLFSYNC 才真的寫進去。不支援的磁碟（網路、有些外接的）退回 fsync。"""
    try:
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    except (AttributeError, OSError):
        os.fsync(fd)


def write_file(f, tmp, text):
    """先寫暫存檔、確定寫進磁碟再換名字：寫到一半斷電，舊的還是完整的。寫不成就把暫存檔拿掉。"""
    try:
        with open(tmp, "w") as h:
            h.write(text)
            h.flush()
            _to_disk(h.fileno())
        os.replace(tmp, f)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save(scan_id, result):
    f = path(scan_id) / "result.json"
    write_file(f, f.with_suffix(".tmp"), json.dumps(clean(result), ensure_ascii=False, allow_nan=False))


def update(scan_id, change):
    """讀出來、改、寫回去，中間不會被別的請求插隊。change(result) 直接改；回傳改完的 result。"""
    with lock:
        result = load(scan_id)
        if result is None:
            raise NotFound("這筆掃描還沒有結果")
        change(result)
        save(scan_id, result)
        return result


def delete(scan_id):
    """整筆刪掉（原始檔、結果、圖）。刪了就沒有了。"""
    with lock:
        shutil.rmtree(path(scan_id))


RERUN = ".rerun"                                        # 重新計算的記號："queued" 排隊中｜"running" 圖已經清掉、新的結果還沒存


def mark_rerun(scan_id, stage):
    (path(scan_id) / RERUN).write_text(stage)


def rerun_mark(scan_id):
    """重新計算的記號（"queued"、"running"）；沒有回傳 None。"""
    try:
        return (path(scan_id) / RERUN).read_text().strip() or "running"
    except (KeyError, OSError):
        return None


def clear_rerun(scan_id):
    """新的結果存好了：記號拿掉。"""
    (path(scan_id) / RERUN).unlink(missing_ok=True)


JOB, FAILED = ".job", ".failed"                         # .job：排隊中或在算（伺服器重開以後接著算）；.failed：沒算成的原因


def put_job(scan_id, tries=0, t=None):
    """tries = 開始算過幾次；t = 什麼時候排進來的（重開以後照這個順序）。"""
    f = path(scan_id) / JOB
    write_file(f, f.with_name(JOB + ".tmp"), json.dumps({"tries": tries, "t": time.time() if t is None else t}))


def job(scan_id):
    """{"tries", "t"}；沒有回傳 None。內容壞掉當成還沒算過。"""
    f = path(scan_id) / JOB
    try:
        j = json.loads(f.read_text())
        return {"tries": int(j["tries"]), "t": float(j["t"])}
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError):
        return {"tries": 0, "t": f.stat().st_mtime}


def clear_job(scan_id):
    (path(scan_id) / JOB).unlink(missing_ok=True)


def fail_job(scan_id, error):
    """沒算成：原因留在資料夾裡（伺服器重開以後還看得到），不再排隊。"""
    (path(scan_id) / FAILED).write_text(error)
    clear_job(scan_id)


def failed(scan_id):
    """上一次沒算成的原因；沒有回傳 None。"""
    try:
        return (path(scan_id) / FAILED).read_text() or "計算失敗"
    except FileNotFoundError:
        return None


def clear_failed(scan_id):
    (path(scan_id) / FAILED).unlink(missing_ok=True)


def reset(scan_id):
    """重新計算前：把舊的圖清掉（原始檔留著）。先留記號：清到一半或算到一半停掉，下次看得出這一筆不完整（clear_rerun 才拿掉）。"""
    mark_rerun(scan_id, "running")
    for sub in ("img", "crop"):
        shutil.rmtree(path(scan_id) / sub, ignore_errors=True)
        (path(scan_id) / sub).mkdir()


def all_ids():
    if not ROOT.is_dir():
        return []
    return sorted((p.name for p in ROOT.iterdir() if p.is_dir() and ID_RE.match(p.name)), reverse=True)


UNREAD_TEXT = "這一筆的結果現在讀不到，重新整理再看一次。"


def _history_row(scan_id):
    r = load(scan_id)
    if r is None:
        faces = [s for s in ("front", "back") if upload(scan_id, s)]
        return {"id": scan_id, "status": "pending", "faces": faces} if faces else None   # 開了頁面但什麼都沒傳的不列
    v = r.get("verdict") or {}
    return {"id": scan_id, "status": r.get("status"), "created": r.get("created"),
            "card": r.get("card"), "headline": v.get("headline"), "code": v.get("code"),
            "state": v.get("state"), "state_text": v.get("state_text"),
            "predicted": {k: (v.get("predicted") or {}).get(k) for k in ("text", "low", "high", "grade", "worst", "worst_text", "ceiling")} if v.get("predicted") else None,
            "faces": [f for f in ("front", "back") if f in r.get("faces", {})],
            "thumb": next((f for f in ("front", "back") if r.get("faces", {}).get(f, {}).get("views")), None),
            "grade": r.get("grade") or {}}


def history_row(scan_id):
    """歷史清單的一行；不用列的（什麼都沒傳、剛剛被刪掉）回傳 None。結果讀不出來的那一筆只寫一句，不害別的。"""
    try:
        return _history_row(scan_id)
    except NotFound:
        return None
    except Exception:
        log.exception("歷史清單：掃描 %s 的結果讀不到", scan_id)
        return {"id": scan_id, "status": "lost", "headline": UNREAD_TEXT, "faces": [], "grade": {}}


def history():
    """歷史清單，新的在前。還沒算完（或算到一半伺服器被關掉）的也列出來，status = "pending"。"""
    return [row for row in map(history_row, all_ids()) if row]


LABEL_COLUMNS = ("psa_actual", "grade_company", "grade_cert", "real_grade", "real_source", "slab")


def export_csv(real=None, skip=()):
    """所有掃描的特徵向量 + 標記，一筆一列。欄位 = 所有掃描出現過的特徵的聯集（舊掃描沒有的欄位留空）。
    real = {掃描 id: {"grade", "source", "grader"}}（cards.real_grades()：卡片上填的、標籤上讀到的實際分數）；
    沒給就只用這一筆自己填的分數（result["grade"]）；有給就只用 real（放進卡片的掃描只算卡片上的分數，留著的舊分數不算）。
    slab = 1 表示這次是隔著評級盒拍的。skip = 不匯出的掃描 id（呼叫的人給：還在重新計算、或被中斷的那幾次，第 10 輪 Q-021）。"""
    given, real = real is not None, real or {}
    rows = []
    for scan_id in reversed(all_ids()):
        r = load(scan_id) if scan_id not in skip else None
        if not r or not r.get("features") or not any(f.get("ok") for f in (r.get("faces") or {}).values()):
            continue                                    # 沒有一面判成功的（找不到卡片、照片不合格）不匯出：整列都是空的，會被當成一筆資料
        g = r.get("grade") or {}
        rg = real.get(scan_id) or ({"grade": g.get("psa"), "source": "typed"} if g.get("psa") is not None and not given else {})
        feats = dict(r["features"])
        feats.setdefault("predicted_unsupported_text", ((r.get("verdict") or {}).get("predicted") or {}).get("unsupported_text"))
        rows.append(dict(feats, psa_actual=g.get("psa"), grade_company=g.get("company"), grade_cert=g.get("cert"),
                         real_grade=rg.get("grade"), real_source=rg.get("source"),
                         slab=1 if (r.get("slab") or {}).get("in_slab") else 0))
    cols = []
    for row in rows:
        cols += [k for k in row if k not in cols and k not in LABEL_COLUMNS]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols + list(LABEL_COLUMNS), restval="")
    w.writeheader()
    for row in rows:
        w.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return "﻿" + buf.getvalue()                    # BOM：Excel 直接打開中文不會亂碼
