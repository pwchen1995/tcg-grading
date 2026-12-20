"""手機 app 的伺服器：iPhone 和 Mac 在同一個 Wi-Fi 時，用 Safari 開 http://<Mac 的位址>:8790。

用法：python phone_server.py        （換埠：PORT=8791 python phone_server.py）
手機傳照片（和掃光影片）上來 → 這台 Mac 算 → 手機看判定、置中、傷痕清單。所有計算在 tcg_grader/scan.py，
這個檔案只管收檔案、排隊、回 JSON。一次只算一筆掃描；任何失敗都回一句看得懂的話，不會讓伺服器掛掉。
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")                      # 最多用 4 個執行緒，這台 Mac 還要做別的事（要在 numpy 載入前設）

import json
import queue
import re
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from tcg_grader import aijudge, reference, scan, store

PORT = 8790
UPLOADS = Path(__file__).parent / "out" / "uploads"     # 舊的 /upload 入口還是存在這裡
WEB = Path(__file__).parent / "tcg_grader" / "web"
MAX_BYTES = 80 * 2**20
MAX_VIDEO_BYTES = 400 * 2**20
MAX_JSON = 64 * 1024
STATIC = {"app.js": "text/javascript; charset=utf-8", "app.css": "text/css; charset=utf-8"}
NAME_RE = re.compile(r"^[A-Za-z0-9_]+\.jpg$")
COMPANIES = ("", "PSA", "BGS", "CGC", "SGC", "TAG")
PSA_GRADES = (None, 10, 9.5, 9, 8.5, 8, 7.5, 7, 6.5, 6, 5.5, 5, 4.5, 4, 3.5, 3, 2.5, 2, 1.5, 1)

JOBS = {}                                               # id → {"state": queued | running | done | failed, "step", "error", "t0"}
QUEUE = queue.Queue()
HEAVY = threading.Lock()                                # 重的計算一次只跑一個（兩張照片同時算會把記憶體吃光）


class Bad(Exception):
    """要回給手機的錯誤：(HTTP 狀態碼, 發生什麼事, 怎麼辦)。"""

    def __init__(self, code, error, advice=""):
        super().__init__(error)
        self.code, self.error, self.advice = code, error, advice


def sniff(head):
    """看檔案開頭判斷種類（不相信檔名）。不認得回傳 None。"""
    if head[:2] == b"\xff\xd8":
        return ".jpg"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand == b"qt  ":
            return ".mov"
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"):
            return ".heic"
        return ".mp4"                                   # 其他的 ftyp（isom、mp42、3gp4…）都是影片：以前當成 HEIC，結果是「檔案打不開」
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    return None


def worker():
    while True:
        scan_id = QUEUE.get()
        job = JOBS[scan_id]
        job.update(state="running", t0=time.time())
        try:
            with HEAVY:
                scan.run(scan_id, lambda text: job.update(step=text))
            job.update(state="done", step="")
        except Exception as e:                          # scan.run 自己會接住每一面的錯；到這裡的是寫檔之類的問題
            job.update(state="failed", error="計算失敗（%s：%s）" % (type(e).__name__, str(e)[:160]))


def start(scan_id):
    """排進去算。已經在排隊或正在算的不重複排。"""
    job = JOBS.get(scan_id)
    if job and job["state"] in ("queued", "running"):
        return job
    if not any(store.upload(scan_id, f) for f in ("front", "back")):
        raise Bad(400, "還沒有照片", "正面或背面至少選一張照片")
    JOBS[scan_id] = {"state": "queued", "step": "排隊中", "error": None, "t0": time.time()}
    QUEUE.put(scan_id)
    return JOBS[scan_id]


def status(scan_id):
    store.path(scan_id)
    job = JOBS.get(scan_id)
    result = store.load(scan_id) if not job or job["state"] == "done" else None
    if job and job["state"] in ("queued", "running", "failed"):
        return {"id": scan_id, "state": job["state"], "step": job["step"], "error": job["error"],
                "seconds": time.time() - job["t0"], "waiting": QUEUE.qsize()}
    if result is None:                                  # 有上傳但沒有結果、也不在排隊：伺服器重開過
        return {"id": scan_id, "state": "lost", "error": "這筆掃描沒有算完（伺服器重新啟動過）", "advice": "按「重新計算」"}
    return {"id": scan_id, "state": "done", "result": result}


def ai_info(scan_id, face):
    """「AI 複判」按鈕要顯示的東西：能不能用、用哪個模型、這一次大概多少錢。不送任何東西出去。"""
    r = store.load(scan_id) or {}
    n = min(len(scan.ai_candidates(r.get("faces", {}).get(face) or {})), aijudge.MAX_CANDIDATES)
    return {"available": aijudge.available(), "n": n, "estimate": aijudge.estimate(n)}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):                  # 不把每個請求印出來
        pass

    def _send(self, code, body, ctype, extra=(), cache=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, max-age=86400" if cache else "no-store")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(store.clean(obj), ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _length(self):
        try:
            return max(0, int(self.headers.get("Content-Length", 0)))
        except ValueError:
            return 0

    def _drain(self, n):
        """把還沒讀的內容讀掉再回錯誤（不然手機只會看到「連線中斷」，看不到原因）。太大的就直接關連線。"""
        if n > 2 * MAX_VIDEO_BYTES:
            self.close_connection = True
            return
        while n > 0:
            chunk = self.rfile.read(min(n, 1 << 20))
            if not chunk:
                break
            n -= len(chunk)

    def _body_json(self):
        n = self._length()
        if not 0 < n <= MAX_JSON:
            self._drain(n)
            raise Bad(400, "請求的內容是空的或太大")
        try:
            obj = json.loads(self.rfile.read(n))
        except ValueError:
            raise Bad(400, "請求的內容不是 JSON")
        if not isinstance(obj, dict):
            raise Bad(400, "請求的內容格式不對")
        return obj

    def _receive(self, folder, photo_only):
        """把上傳的檔案一塊一塊寫進 folder 裡的暫存檔。回傳 (暫存檔, 副檔名, 大小)。"""
        n = self._length()
        if n == 0:
            raise Bad(400, "檔案是空的", "重新選一次檔案")
        if n > (MAX_BYTES if photo_only else MAX_VIDEO_BYTES):
            self._drain(n)
            raise Bad(413, "檔案太大（%.0f MB）" % (n / 2**20), "照片最多 80 MB，掃光影片最多 400 MB（3–5 秒就夠）")
        head = self.rfile.read(min(n, 16))
        ext = sniff(head)
        video = ext in (".mov", ".mp4")
        if ext is None or (video and photo_only) or (not video and n > MAX_BYTES):
            self._drain(n - len(head))
            if ext is None:
                raise Bad(400, "不認得這種檔案", "只收 JPEG、HEIC、PNG 照片，或 MOV、MP4 影片")
            raise Bad(400, "這一格要放照片，不是影片" if video else "照片太大（超過 80 MB）", "影片請放在「掃光影片」那一格" if video else "")
        tmp = folder / (".tmp-%d-%d" % (threading.get_ident(), time.time_ns()))
        left = n - len(head)
        with open(tmp, "wb") as f:
            f.write(head)
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            tmp.unlink()
            raise Bad(400, "上傳到一半斷了", "再傳一次")
        return tmp, ext, n

    def _route(self, method):
        url = urllib.parse.urlsplit(self.path)
        parts = [p for p in url.path.split("/") if p]
        query = dict(urllib.parse.parse_qsl(url.query))
        try:
            if method == "GET":
                self._get(parts, query)
            else:
                self._post(parts)
        except Bad as e:
            self._json(e.code, {"error": e.error, "advice": e.advice})
        except KeyError as e:
            self._json(404, {"error": str(e.args[0]) if e.args else "找不到", "advice": "回到首頁重新開始"})
        except ValueError as e:
            self._json(400, {"error": str(e), "advice": ""})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:                          # 最後一道：什麼錯都變成一句話，伺服器繼續跑
            try:
                self._json(500, {"error": "伺服器出錯（%s）" % type(e).__name__, "advice": "再試一次；一直出現的話重新啟動 phone_server.py"})
            except Exception:
                self.close_connection = True

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _get(self, parts, query):
        if not parts:
            return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if len(parts) == 2 and parts[0] == "static" and parts[1] in STATIC:
            return self._send(200, (WEB / parts[1]).read_bytes(), STATIC[parts[1]])
        if parts[0] != "api":
            raise KeyError("沒有這一頁")
        if parts[1:] == ["history"]:
            return self._json(200, {"scans": store.history()})
        if parts[1:] == ["export.csv"]:
            name = "tcg-scans-%s.csv" % time.strftime("%Y%m%d")
            return self._send(200, store.export_csv().encode(), "text/csv; charset=utf-8",
                              [("Content-Disposition", 'attachment; filename="%s"' % name)])
        if len(parts) >= 3 and parts[1] == "scan":
            scan_id = parts[2]
            folder = store.path(scan_id)
            if len(parts) == 3:
                return self._json(200, status(scan_id))
            if len(parts) == 4 and parts[3] == "ai":
                if query.get("face") not in ("front", "back"):
                    raise Bad(400, "沒有說是哪一面")
                return self._json(200, ai_info(scan_id, query["face"]))
            if len(parts) == 4 and parts[3] == "previous":
                return self._json(200, {"choices": scan.previous(scan_id)})
            if len(parts) == 5 and parts[3] in ("img", "crop") and NAME_RE.match(parts[4]):
                f = folder / parts[3] / parts[4]
                if f.is_file():
                    return self._send(200, f.read_bytes(), "image/jpeg", cache=True)   # 頁面在網址後面加了這次計算的記號，重算以後網址會變
        raise KeyError("沒有這個網址")

    def _post(self, parts):
        if parts == ["upload"]:
            return self._legacy_upload()
        if parts == ["api", "scan"]:
            self._drain(self._length())
            return self._json(200, {"id": store.new_id()})
        if len(parts) < 4 or parts[:2] != ["api", "scan"]:
            self._drain(self._length())
            raise KeyError("沒有這個網址")
        scan_id, action = parts[2], parts[3]
        try:
            folder = store.path(scan_id)
        except KeyError:
            self._drain(self._length())
            raise
        if action == "file" and len(parts) == 5:
            slot = parts[4]
            if slot not in store.SLOTS:
                self._drain(self._length())
                raise Bad(400, "沒有這一格")
            tmp, ext, n = self._receive(folder / "upload", photo_only=not slot.endswith("_sweep"))
            f = store.put_upload(scan_id, slot, ext, tmp)
            return self._json(200, {"ok": True, "slot": slot, "bytes": n, "info": scan.file_info(f)})
        if action == "start":
            self._drain(self._length())
            return self._json(200, dict(start(scan_id), id=scan_id))
        if action == "delete":
            self._drain(self._length())
            if JOBS.get(scan_id, {}).get("state") in ("queued", "running"):
                raise Bad(409, "這一筆還在算", "等它算完再刪")
            store.delete(scan_id)
            JOBS.pop(scan_id, None)
            return self._json(200, {"ok": True})
        body = self._body_json()
        face = body.get("face")
        if action == "compare":                         # 和上一次掃描比：只比、不改判定
            other = body.get("with")
            if other is not None and not isinstance(other, str):
                raise Bad(400, "要比的那一筆格式不對")
            if not HEAVY.acquire(timeout=120):
                raise Bad(503, "這台 Mac 正在算別的掃描", "等它算完再按一次")
            try:
                return self._json(200, {"result": scan.compare(scan_id, other)})
            finally:
                HEAVY.release()
        if action != "grade" and face not in ("front", "back"):
            raise Bad(400, "沒有說是哪一面")
        if action in ("cleaned", "uncleaned"):            # 「我清潔過了：還在的算傷」和它的取消（uncleaned，或 cleaned 帶 undo: true）
            return self._json(200, {"result": scan.cleaned(scan_id, face, action == "uncleaned" or bool(body.get("undo")))})
        if action == "label":
            value = body.get("value")
            if value not in ("damage", "not", None) or not isinstance(body.get("id"), str):
                raise Bad(400, "標記的內容不對")
            return self._json(200, {"result": scan.label(scan_id, face, body["id"], value)})
        if action == "adjust":
            if body.get("reset"):
                return self._json(200, {"result": scan.adjust(scan_id, face)})
            return self._json(200, {"result": scan.adjust(scan_id, face, body.get("corners"), body.get("lines"))})
        if action == "grade":
            psa, company, cert = body.get("psa"), body.get("company") or "", str(body.get("cert") or "")
            if isinstance(psa, bool) or psa not in PSA_GRADES or company not in COMPANIES or not re.match(r"^[A-Za-z0-9-]{0,20}$", cert):
                raise Bad(400, "分數、公司或證書號碼的格式不對", "證書號碼只能有英文、數字和 -，最多 20 個字")
            return self._json(200, {"result": scan.set_grade(scan_id, psa, company, cert)})
        if action == "ai":
            if not HEAVY.acquire(timeout=120):
                raise Bad(503, "這台 Mac 正在算別的掃描", "等它算完再按一次")
            try:
                return self._json(200, {"result": scan.judge_ai(scan_id, face)})
            finally:
                HEAVY.release()
        raise KeyError("沒有這個網址")

    def _legacy_upload(self):
        """舊的入口：把檔案存到 out/uploads/，回傳檔案資訊。新的頁面不用它，留著給舊的捷徑和指令用。"""
        UPLOADS.mkdir(parents=True, exist_ok=True)
        tmp, ext, n = self._receive(UPLOADS, photo_only=False)
        f = UPLOADS / (time.strftime("%Y%m%d-%H%M%S") + ext)
        os.replace(tmp, f)
        rows = scan.file_info(f)
        with open(UPLOADS / "log.jsonl", "a") as log:
            log.write(json.dumps({"file": f.name, "rows": rows}, ensure_ascii=False) + "\n")
        self._json(200, {"rows": rows})


def serve(port):
    """開伺服器（不會返回）。"""
    cv2.setNumThreads(4)
    reference.ONLINE = True                             # 卡主同意：認到新的正面時去 TCGdex 下載官方圖（只送卡名和編號，圖存在 refs/）
    threading.Thread(target=worker, daemon=True).start()
    print("手機 Safari 開 http://<這台 Mac 的位址>:%d" % port)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    serve(int(os.environ.get("PORT", PORT)))
