"""評分服務的 HTTP 入口：這台 Mac 上的另一個專案把賣場照片送過來，拿一份謹慎的初步讀數回去。

用法：python grade_service.py        （測試時換埠：python grade_service.py --port 18791）
只聽 127.0.0.1，不連網、不存照片：照片只在記憶體裡，算完就丟；out/grade_service.log 只寫什麼時候在哪一行出了哪種錯。判斷全部在 tcg_grader/service.py，這個檔案只管收請求、擋太大的、一次算一件。
請求和答案的格式：對接資料夾的 INTERFACE.md（以最後一節為準）。
"""
import os

if __name__ == "__main__":                              # 要在 numpy 載入前設
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"

import argparse
import fcntl
import json
import re
import subprocess
import sys
import threading
import warnings
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from tcg_grader import reference, runlog, service
from tcg_grader.compute_lock import ComputeLock

ROOT = Path(__file__).resolve().parent
PORT = 8791
HEAVY_LOCK = ROOT / "out" / "build" / "heavy.lock"      # 整台機器的重工作共用的鎖（命令列的 lockf -k 也是它）：只鎖，不刪
MAX_BODY = 80 * 2**20                                   # 超過就直接關連線
MAX_PHOTO, MAX_PHOTOS, MAX_REQUEST = 12 * 2**20, 24, 64 * 2**20
RETRY_JOB, RETRY_HEAVY = 5, 60                          # 正在算別的：幾秒後再來；整台機器在忙：一分鐘後再來

JOB = threading.Lock()                                  # 一次只算一件
COMPUTE = ComputeLock()                                 # 不和手機伺服器同時算。拿鎖的順序：JOB → HEAVY_LOCK → COMPUTE，後兩個都不等，所以不會互相卡死
COUNTS = {"quick": Counter(), "full": Counter()}
_counts_lock = threading.Lock()


class Refuse(Exception):
    """不回答案的回覆：(狀態碼, 代號, 說明, 幾秒後再來)。說明是固定的句子，不放請求的內容。"""

    def __init__(self, code, error, detail=None, retry=None):
        super().__init__(error)
        self.code = code
        self.body = {"error": error, **({"detail": detail} if detail else {}), **({"retry_after": retry} if retry else {})}
        self.retry = retry


def parts_of(ctype, body):
    """multipart/form-data → [(欄位名, bytes)]。檔名和每一段的 Content-Type 都不看。"""
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', ctype or "", re.I)
    bad = Refuse(400, "bad_multipart", "the body must be multipart/form-data")
    if not m or not (ctype or "").lower().startswith("multipart/form-data"):
        raise bad
    chunks = (b"\r\n" + body).split(b"\r\n--" + (m.group(1) or m.group(2)).encode("latin-1"))
    if len(chunks) < 2 or not chunks[-1].startswith(b"--"):     # 沒有結尾的那一行：內容不完整
        raise bad
    out = []
    for c in chunks[1:-1]:
        head, cut, data = c.partition(b"\r\n\r\n")
        name = re.search(rb'(?i)^content-disposition:[^\r\n]*?[;\s]name="?([^";\r\n]*)', head.lstrip(), re.M)
        if not cut or not name:
            raise bad
        out.append((name.group(1).decode("latin-1"), data))
    return out


def request_of(kind, ctype, body):
    """→ (照片的清單, card 或 None)。不合規定就丟 Refuse。"""
    if len(body) > MAX_REQUEST:
        raise Refuse(413, "too_large", "at most 64 MB per request")
    fields = parts_of(ctype, body)
    photos = [d for n, d in fields if n == "photo"]
    if kind == "quick" and len(photos) != 1:
        raise Refuse(400, "bad_photo_count", "exactly one field named photo")
    if not 1 <= len(photos) <= MAX_PHOTOS:
        raise Refuse(400, "bad_photo_count", "1 to %d fields named photo" % MAX_PHOTOS)
    if max(map(len, photos)) > MAX_PHOTO:
        raise Refuse(413, "too_large", "at most 12 MB per photo")
    card = None
    for text in [d for n, d in fields if n == "card"]:
        try:
            card = json.loads(text)
        except (ValueError, RecursionError):
            card = None
        if not isinstance(card, dict):
            raise Refuse(400, "bad_card", "the field card must hold one JSON object")
    return photos, card


def answer(kind, photos, card):
    """拿到鎖才算；拿不到馬上說忙，不排隊。"""
    if not JOB.acquire(blocking=False):
        raise Refuse(503, "busy", retry=RETRY_JOB)
    try:
        if kind == "quick":
            try:
                return computed(service.quick, photos[0], card)
            except service.Undecodable:
                raise Refuse(415, "undecodable", "not a readable JPEG, PNG or WebP picture within the limits")
        lock = os.open(HEAVY_LOCK, os.O_RDONLY | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Refuse(503, "busy", retry=RETRY_HEAVY)
            return computed(service.full, photos, card)
        finally:
            os.close(lock)                              # 關掉就放開
    finally:
        JOB.release()


def computed(judge, photos, card):
    """手機的掃描正在算就說忙，不等。"""
    if not COMPUTE.acquire(timeout=0):
        raise Refuse(503, "busy", retry=RETRY_JOB)
    try:
        return judge(photos, card)
    finally:
        COMPUTE.release()


def outcome(kind, a):
    """計數用的一個字：只有結果的種類，沒有請求的內容。"""
    if a["holder"] == "graded":
        return "graded"
    if kind == "quick":
        return "found" if a["found"] else a["why"]
    return "judged" if any(a["faces"].values()) else "no_judgement"


def count(kind, *words):
    with _counts_lock:
        COUNTS[kind].update(words)


def complain(e):
    runlog.log.error("error", exc_info=e)               # 紀錄檔：種類和在哪一行（main 開的時候設定不寫訊息）
    print("error: %s" % type(e).__name__, file=sys.stderr, flush=True)      # 只印錯誤的種類：訊息裡可能有請求的內容


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60                                        # 送到一半不動的連線：60 秒沒有新的東西就關掉（這台 Mac 自己連自己，正常不到一秒）
    server_version, sys_version = "grade-service", ""

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj, retry=None):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if retry:
            self.send_header("Retry-After", str(retry))
        self.send_header("Connection", "close")         # 一個請求一條連線
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        """標準庫自己回的錯（不認得的方法、標頭不對）：一樣是 JSON，不是一頁 HTML；不認得的方法是 405，不是 501（5xx 的意思是等一下再試）。"""
        self._json(*((405, {"error": "method_not_allowed"}) if code == 501 else (code, {"error": "bad_request"})))

    def do_GET(self):
        if self.path != "/v1/health":
            return self._json(404, {"error": "not_found"})
        with _counts_lock:
            counts = {k: dict(v) for k, v in COUNTS.items()}
        self._json(200, {"api": service.API, "grader_commit": service.COMMIT, "busy": JOB.locked(), "counts": counts})

    def do_POST(self):
        n = self.headers.get("Content-Length", "")
        n = int(n) if re.fullmatch(r"[0-9]+", n) else None
        if n is not None and n > MAX_BODY:              # 不回話，直接關
            self.close_connection = True
            return
        body = self.rfile.read(n or 0)                  # 先收完再回答（忙、太大也一樣）
        kind = {"/v1/quick": "quick", "/v1/full": "full"}.get(self.path)
        if kind is None:
            return self._json(404, {"error": "not_found"})
        try:
            if n is None:
                raise Refuse(400, "no_length", "Content-Length is required")
            got = answer(kind, *request_of(kind, self.headers.get("Content-Type"), body))
            count(kind, "calls", outcome(kind, got))
        except Refuse as e:
            count(kind, "calls", e.body["error"])
            return self._json(e.code, e.body, e.retry)
        except Exception as e:
            count(kind, "calls", "internal")
            complain(e)
            return self._json(500, {"error": "internal"})
        self._json(200, got)


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):    # 對方中途斷線之類的：不印整串 traceback
        complain(sys.exc_info()[1])


def main():
    ap = argparse.ArgumentParser(description="評分服務（只聽這台 Mac）")
    ap.add_argument("--port", type=int, default=PORT)
    port = ap.parse_args().port
    if not HEAVY_LOCK.parent.is_dir():                  # 沒有放鎖的資料夾：每一次 full 都會變成 500，不如一開始就說
        sys.exit("error: out/build is missing")
    if os.getpriority(os.PRIO_PROCESS, 0) < 15:         # 已經是 20 時（zsh 背景的 nice -n 15），os.nice 連加 0 都會 PermissionError，開不起來
        os.setpriority(os.PRIO_PROCESS, 0, 15)
    cv2.setNumThreads(1)
    warnings.simplefilter("ignore")                     # 套件的警告不印（畫面上只有開機那一行和錯誤）
    reference.ONLINE = False
    try:
        service.COMMIT = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass                                            # 留著 "unknown"
    runlog.start("grade_service", messages=False)
    httpd = Server(("127.0.0.1", port), Handler)
    print("grade service on http://127.0.0.1:%d (%s)" % (httpd.server_port, service.COMMIT), flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
