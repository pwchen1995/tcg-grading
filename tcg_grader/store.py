"""掃描紀錄：每次掃描一個資料夾 out/scans/<id>/，不用資料庫。

  upload/<欄位>.<副檔名>   手機傳來的原始檔，一個位元組都不改（欄位 = front / back / front_sweep / back_sweep）
  result.json              全部結果（判定、量測、候選、人工標記、AI 意見、實際 PSA 分數）
  img/、crop/              給手機看的圖

id 是伺服器自己產生的時間字串；使用者輸入的文字不會變成路徑的任何一部分。
"""
import csv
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

ROOT = Path(os.environ.get("TCG_SCANS") or Path(__file__).resolve().parent.parent / "out" / "scans")   # TCG_SCANS：測試用的伺服器把紀錄放別的地方，不碰卡主的
ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
SLOTS = ("front", "back", "front_sweep", "back_sweep")
EXTS = (".jpg", ".heic", ".png", ".mov", ".mp4")
lock = threading.RLock()                                # 讀改寫 result.json 的時候拿著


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
    """這次掃描的資料夾。id 的格式不對或資料夾不存在就丟 KeyError（不讓奇怪的字串變成路徑）。"""
    if not isinstance(scan_id, str) or not ID_RE.match(scan_id) or not (ROOT / scan_id).is_dir():
        raise KeyError("沒有這筆掃描")
    return ROOT / scan_id


def upload(scan_id, slot):
    """這個欄位的原始檔路徑，沒有就回傳 None。"""
    for ext in EXTS:
        f = path(scan_id) / "upload" / (slot + ext)
        if f.exists():
            return f
    return None


def put_upload(scan_id, slot, ext, tmp):
    """把已經寫好的暫存檔搬成這個欄位的原始檔（同一欄位重傳會換掉舊的）。"""
    if slot not in SLOTS or ext not in EXTS:
        raise KeyError("欄位或檔案種類不對")
    old = upload(scan_id, slot)
    if old:
        old.unlink()
    dst = path(scan_id) / "upload" / (slot + ext)
    os.replace(tmp, dst)
    return dst


def load(scan_id):
    f = path(scan_id) / "result.json"
    return json.loads(f.read_text()) if f.exists() else None


def save(scan_id, result):
    """先寫暫存檔再換名字：寫到一半斷電也不會留下壞掉的 result.json。"""
    f = path(scan_id) / "result.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(result), ensure_ascii=False, allow_nan=False))
    os.replace(tmp, f)


def update(scan_id, change):
    """讀出來、改、寫回去，中間不會被別的請求插隊。change(result) 直接改；回傳改完的 result。"""
    with lock:
        result = load(scan_id)
        if result is None:
            raise KeyError("這筆掃描還沒有結果")
        change(result)
        save(scan_id, result)
        return result


def delete(scan_id):
    """整筆刪掉（原始檔、結果、圖）。刪了就沒有了。"""
    with lock:
        shutil.rmtree(path(scan_id))


def reset(scan_id):
    """重新計算前：把舊的圖清掉（原始檔留著）。"""
    for sub in ("img", "crop"):
        shutil.rmtree(path(scan_id) / sub, ignore_errors=True)
        (path(scan_id) / sub).mkdir()


def all_ids():
    if not ROOT.is_dir():
        return []
    return sorted((p.name for p in ROOT.iterdir() if p.is_dir() and ID_RE.match(p.name)), reverse=True)


def history():
    """歷史清單，新的在前。還沒算完（或算到一半伺服器被關掉）的也列出來，status = "pending"。"""
    out = []
    for scan_id in all_ids():
        r = load(scan_id)
        if r is None:
            faces = [s for s in ("front", "back") if upload(scan_id, s)]
            if faces:                                   # 開了頁面但什麼都沒傳的不列
                out.append({"id": scan_id, "status": "pending", "faces": faces})
            continue
        v = r.get("verdict") or {}
        out.append({"id": scan_id, "status": r.get("status"), "created": r.get("created"),
                    "card": r.get("card"), "headline": v.get("headline"), "code": v.get("code"),
                    "state": v.get("state"), "state_text": v.get("state_text"),
                    "predicted": {k: (v.get("predicted") or {}).get(k) for k in ("text", "low", "high", "grade", "worst", "worst_text")} if v.get("predicted") else None,
                    "faces": [f for f in ("front", "back") if f in r.get("faces", {})],
                    "thumb": next((f for f in ("front", "back") if r.get("faces", {}).get(f, {}).get("views")), None),
                    "grade": r.get("grade") or {}})
    return out


LABEL_COLUMNS = ("psa_actual", "grade_company", "grade_cert")


def export_csv():
    """所有掃描的特徵向量 + 標記，一筆一列。欄位 = 所有掃描出現過的特徵的聯集（舊掃描沒有的欄位留空）。"""
    rows = []
    for scan_id in reversed(all_ids()):
        r = load(scan_id)
        if not r or not r.get("features") or not any(f.get("ok") for f in (r.get("faces") or {}).values()):
            continue                                    # 沒有一面判成功的（找不到卡片、照片不合格）不匯出：整列都是空的，會被當成一筆資料
        g = r.get("grade") or {}
        rows.append(dict(r["features"], psa_actual=g.get("psa"), grade_company=g.get("company"), grade_cert=g.get("cert")))
    cols = []
    for row in rows:
        cols += [k for k in row if k not in cols and k not in LABEL_COLUMNS]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols + list(LABEL_COLUMNS), restval="")
    w.writeheader()
    for row in rows:
        w.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return "﻿" + buf.getvalue()                    # BOM：Excel 直接打開中文不會亂碼
