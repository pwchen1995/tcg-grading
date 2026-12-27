"""手機 app 的伺服器：iPhone 和 Mac 在同一個 Wi-Fi 時，用 Safari 開 http://<Mac 的位址>:8790。

用法：python phone_server.py        （換埠：PORT=8791 python phone_server.py）
手機傳照片（和掃光影片）上來 → 這台 Mac 算 → 手機看判定、置中、傷痕清單。所有計算在 tcg_grader/scan.py，
這個檔案只管收檔案、排隊、回 JSON。一次只算一筆掃描；任何失敗都回一句看得懂的話，不會讓伺服器掛掉。
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")                      # 最多用 4 個執行緒，這台 Mac 還要做別的事（要在 numpy 載入前設）

import ipaddress
import json
import queue
import re
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from tcg_grader import aijudge, cards, care, grade, reference, relight, scan, store

PORT = 8790
UPLOADS = Path(__file__).parent / "out" / "uploads"     # 舊的 /upload 入口還是存在這裡
WEB = Path(__file__).parent / "tcg_grader" / "web"
MAX_BYTES = 80 * 2**20
MAX_VIDEO_BYTES = 400 * 2**20
MAX_JSON = 64 * 1024
STATIC = {"app.js": "text/javascript; charset=utf-8", "app.css": "text/css; charset=utf-8"}
NAME_RE = re.compile(r"^[A-Za-z0-9_]+\.jpg$")
DERIVED_RE = re.compile(r"^(front|back)_(still|corner_(TL|TR|BR|BL))\.jpg$")   # 第一屏的小圖和四角特寫：從原圖做，卡外塗灰
FRAME_RE = re.compile(r"^\d\d\.jpg$")
CORNER_RE = re.compile(r"^(tl|tr|bl|br)\.jpg$")                 # relight 包的格：只收兩位數字
STILL_PPM = 12.0                                        # 第一屏先畫的卡片圖（和 relight 包同一個大小）
CORNER_MM = 10.0                                        # 四角特寫：卡外 1 mm ＋ 卡內 9 mm
CLOSE_MM, CLOSE_OUT_MM = 6.5, 0.5                       # 卡片頁的四角近拍：6.5 mm 見方（卡外 0.5 mm ＋ 卡內 6 mm），0.5 mm 的磨白看得到
KEEP_OUT_MM = 0.3                                       # 卡片輪廓外只留 0.3 mm，其餘塗灰（規定上限 0.4 mm）
COMPANIES = ("", "PSA", "BGS", "CGC", "SGC", "TAG")
PSA_GRADES = (None, 10, 9.5, 9, 8.5, 8, 7.5, 7, 6.5, 6, 5.5, 5, 4.5, 4, 3.5, 3, 2.5, 2, 1.5, 1)
LOST_ERROR, LOST_ADVICE = "上一次重新計算被中斷，結果不完整。", "按「重新計算」再算一次。"
LOST_TEXT = LOST_ERROR + LOST_ADVICE
RERUNNING_TEXT = "正在重新計算，算好以前不列之前的判定和分數。"
DROPPED_TEXT = "上一次按的「重新計算」還在排隊時伺服器重新啟動了，沒有算：下面是之前的結果。要重算再按一次「重新計算」。"
OPEN_TEXT = "這個服務沒有密碼：同一個網路上的任何裝置都能看、改、刪你的收藏。只在你信任的網路上開。"
LAN_NETS = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]   # 家裡的區域網路；不含 127.x、169.254.x、VPN 的 100.x

JOBS = {}                                               # id → {"state": queued | running | done | failed, "step", "error", "t0"}
cards.RUNNING = lambda sid: (JOBS.get(sid) or {}).get("state") in ("queued", "running")   # 收藏的摘要：記號還在、沒有工作 = 重新計算被中斷（lost）
QUEUE = queue.Queue()
HEAVY = threading.Lock()                                # 重的計算一次只跑一個（兩張照片同時算會把記憶體吃光）
RELIGHT = {}                                            # (id, 面) → "queued" | "building"：會動的卡片（relight 包）在背景做
RELIGHT_Q = queue.Queue()
_relight_thread = []
_relight_lock = threading.Lock()
WANT = [0]                                              # 等著要 HEAVY 的按鈕動作（和上一次比、AI）：影片畫面看到就讓路
_want_lock = threading.Lock()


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
            if store.rerun_mark(scan_id) == "queued":   # 還沒清圖就失敗了（舊的結果完整）：「排隊時伺服器重開」那一句不對，記號拿掉（第 8 輪審查 R2-7）
                store.clear_rerun(scan_id)
            job.update(state="failed", error="計算失敗（%s：%s）" % (type(e).__name__, str(e)[:160]))
            continue
        relight_later(scan_id)                          # 判定已經寫好、手機已經看得到了：影片畫面在背景慢慢做


def _busy():
    """有沒有掃描在排隊或在算、或有按鈕動作在等 HEAVY。JOBS 會被別的執行緒改：先拿一份清單再看。"""
    return WANT[0] > 0 or not QUEUE.empty() or any(j.get("state") in ("queued", "running") for j in list(JOBS.values()))


def _heavy(timeout=120):
    """按鈕動作（和上一次比、AI）拿 HEAVY：等的時候登記一下，正在做的影片畫面會在下一格讓出來。"""
    with _want_lock:
        WANT[0] += 1
    try:
        return HEAVY.acquire(timeout=timeout)
    finally:
        with _want_lock:
            WANT[0] -= 1


def _wants_relight(scan_id, face):
    """這一面要不要做影片畫面：有掃光影片，而且照片沒有糊（糊了的那一面傷痕整面沒檢查，影片也沒有用：不做）。"""
    if not scan.has_sweep_video(scan_id, face):
        return False
    d = ((store.load(scan_id) or {}).get("faces") or {}).get(face) or {}
    return d.get("damage_checked") is not False


def relight_later(scan_id):
    """有掃光影片的每一面排進背景做 relight 包（一面一面做）。不會比判定先做：有掃描在排隊或在算時先等；
    做的時候拿 HEAVY（不會和另一筆掃描同時吃記憶體），而且每一格都看一次有沒有掃描或按鈕動作在等，有就停下來讓路、之後重做這一面。
    所以新的掃描最多等一格影片的對齊（約零點幾秒），不是等整面做完。"""
    for face in ("front", "back"):
        if (scan_id, face) not in RELIGHT and _wants_relight(scan_id, face):
            RELIGHT[(scan_id, face)] = "queued"
            RELIGHT_Q.put((scan_id, face))
    with _relight_lock:                                 # HTTP 執行緒和掃描執行緒都會叫這裡：只開一個背景執行緒
        if not _relight_thread:
            t = threading.Thread(target=relight_worker, daemon=True)
            _relight_thread.append(t)
            t.start()


def relight_worker():
    while True:
        key = RELIGHT_Q.get()
        again = False
        try:
            while _busy():                              # 判定優先
                time.sleep(1.0)
            with HEAVY:
                RELIGHT[key] = "building"               # 先標成在做（刪除會被擋），再確認這一筆還在
                try:
                    store.path(key[0])                  # 這一筆已經被刪掉：不做
                except KeyError:
                    continue
                scan.build_relight(*key, stop=_busy)
        except relight.Interrupted:                     # 有掃描或按鈕動作在等：讓路，之後重做這一面
            again = True
        except Exception:                               # build_relight 自己會留原因；到這裡的錯（例如資料夾被刪）不影響任何結果
            pass
        finally:
            RELIGHT.pop(key, None)
            if again:
                RELIGHT[key] = "queued"
                RELIGHT_Q.put(key)


def relight_file(scan_id, face, name):
    """relight 包裡的一個檔案；沒有回 None。manifest 還沒有、但這一面有掃光影片：排進去做（舊的掃描第一次打開時也會補做）。"""
    f = scan.relight_dir(scan_id, face) / name
    if f.is_file():
        return f
    if name == "manifest.json" and _wants_relight(scan_id, face) and (scan_id, face) not in RELIGHT \
            and store.load(scan_id) and JOBS.get(scan_id, {}).get("state") not in ("queued", "running"):
        relight_later(scan_id)
    return None


def _card_only(img, outline, ppm, x0=0.0, y0=0.0):
    """img 的 (0,0) 在卡片座標 (x0 − 1, y0 − 1) mm。卡片輪廓外 KEEP_OUT_MM 以外塗成 128 灰。"""
    m = np.zeros(img.shape[:2], np.uint8)
    if outline:
        pts = np.round((np.asarray(outline, float) + 1.0 - np.array([x0, y0])) * ppm).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
        r = max(1, int(round(KEEP_OUT_MM * ppm)))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    else:                                               # 沒有輪廓：只留卡片的長方形
        a, b = int(round((1 - x0) * ppm)), int(round((1 - y0) * ppm))
        m[max(b, 0):b + int(88 * ppm), max(a, 0):a + int(63 * ppm)] = 255
    out = img.copy()
    out[m == 0] = 128
    return out


def derived_image(scan_id, name):
    """<面>_still.jpg（原圖縮到 12 px/mm）和 <面>_corner_<角>.jpg（30 px/mm 原圖切的 10 × 10 mm）：第一次要的時候從原圖做，存在 img/。
    卡片輪廓外 0.3 mm 以外塗灰（照到手和桌面的那一圈不送出去）。重新計算時 img/ 會清掉，下次再做。"""
    folder = store.path(scan_id)
    f = folder / "img" / name
    if f.is_file():
        return f
    m = DERIVED_RE.match(name)
    face, kind, corner = m.group(1), m.group(2), m.group(3)
    src = folder / "img" / ("%s_original.jpg" % face)
    d = ((store.load(scan_id) or {}).get("faces") or {}).get(face) or {}
    if not src.is_file() or not d.get("located"):
        raise KeyError("沒有這張圖")
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    ppm = img.shape[1] / 65.0
    if kind == "still":
        size = (int(round(65 * STILL_PPM)) + 1, int(round(90 * STILL_PPM)) + 1)
        out = _card_only(cv2.resize(img, size, interpolation=cv2.INTER_AREA), d.get("outline"), size[0] / 65.0)
    else:
        x0 = 0.0 if corner in ("TL", "BL") else 63.0 + 2.0 - CORNER_MM
        y0 = 0.0 if corner in ("TL", "TR") else 88.0 + 2.0 - CORNER_MM
        a, b, n = int(round(x0 * ppm)), int(round(y0 * ppm)), int(round(CORNER_MM * ppm))
        out = _card_only(img[b:b + n, a:a + n], d.get("outline"), ppm, x0, y0)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 86])
    tmp = f.with_name(".tmp-%d-%s" % (threading.get_ident(), name))
    tmp.write_bytes(enc.tobytes())
    os.replace(tmp, f)
    return f


def corner_image(scan_id, face, corner):
    """卡片頁的四角近拍：從拉正的原圖切 6.5 mm 見方（卡外 0.5 mm、卡內 6 mm），卡片輪廓外 0.3 mm 以外塗灰。
    存在這次掃描的 crop/corner_<面>_<角>.jpg，重新計算時 crop/ 會清掉，下次再切。"""
    folder = store.path(scan_id)
    f = folder / "crop" / ("corner_%s_%s.jpg" % (face, corner))
    if f.is_file():
        return f
    src = folder / "img" / ("%s_original.jpg" % face)
    d = ((store.load(scan_id) or {}).get("faces") or {}).get(face) or {}
    if not src.is_file() or not d.get("located"):
        raise KeyError("這一面沒有卡片的圖")
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise KeyError("這一面沒有卡片的圖")
    ppm = img.shape[1] / 65.0
    x0 = 1.0 - CLOSE_OUT_MM if corner in ("TL", "BL") else 65.0 - (1.0 - CLOSE_OUT_MM) - CLOSE_MM
    y0 = 1.0 - CLOSE_OUT_MM if corner in ("TL", "TR") else 90.0 - (1.0 - CLOSE_OUT_MM) - CLOSE_MM
    a, b, n = int(round(x0 * ppm)), int(round(y0 * ppm)), int(round(CLOSE_MM * ppm))
    out = _card_only(img[b:b + n, a:a + n], d.get("outline"), ppm, a / ppm, b / ppm)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    f.parent.mkdir(exist_ok=True)
    tmp = f.with_name(".tmp-%d-%s" % (threading.get_ident(), f.name))
    tmp.write_bytes(enc.tobytes())
    os.replace(tmp, f)
    return f


def with_care(obj):
    """回給手機的結果加上「送評前要注意的事」（tcg_grader.care，純函式、照 PSA 文字推的）。出錯就不加，不影響結果。"""
    r = obj.get("result") if isinstance(obj, dict) else None
    if isinstance(r, dict) and isinstance(r.get("faces"), dict):
        try:
            r["care"] = {"summary": care.summary(r),
                         "advise": {f: {c["id"]: a for c in (d or {}).get("candidates") or [] for a in [care.advise(c)] if a}
                                    for f, d in r["faces"].items()}}
        except Exception:
            r.pop("care", None)
    return obj


def start(scan_id):
    """排進去算。已經在排隊或正在算的不重複排。"""
    job = JOBS.get(scan_id)
    if job and job["state"] in ("queued", "running"):
        return job
    if not any(store.upload(scan_id, f) for f in ("front", "back")):
        raise Bad(400, "還沒有照片", "正面或背面至少選一張照片")
    if (store.path(scan_id) / "result.json").exists() and store.rerun_mark(scan_id) is None:
        store.mark_rerun(scan_id, "queued")             # 重新計算：還沒輪到就停掉的話，下次看得出這一次沒有算（之前被中斷過的照樣是 running）
    JOBS[scan_id] = {"state": "queued", "step": "排隊中", "error": None, "t0": time.time()}
    QUEUE.put(scan_id)
    return JOBS[scan_id]


def with_card(scan_id, result):
    """這張卡別次掃描在同一處也看到的小點（cards.seen_again）：判定重算一次，不收成灰塵（不改 result.json）。收藏出問題照原樣回傳。"""
    try:
        seen = cards.seen_again(scan_id)
    except Exception:
        return result
    if not result or seen == (result.get("card_seen") or {}):
        return result
    result = dict(result, card_seen=seen)
    result["verdict"] = grade.verdict(result)
    return result


def status(scan_id):
    store.path(scan_id)
    job = JOBS.get(scan_id)
    result = store.load(scan_id) if not job or job["state"] == "done" else None
    if job and job["state"] in ("queued", "running", "failed"):
        return {"id": scan_id, "state": job["state"], "step": job["step"], "error": job["error"],
                "seconds": time.time() - job["t0"], "waiting": QUEUE.qsize()}
    mark = store.rerun_mark(scan_id)
    if mark not in (None, "queued"):                    # 重新計算清了圖、新的結果沒存好就停了（伺服器重開或工作死掉）：舊的結果不完整，不當成算好了
        return {"id": scan_id, "state": "lost", "text": LOST_TEXT, "error": LOST_ERROR, "advice": LOST_ADVICE}
    if result is None:                                  # 有上傳但沒有結果、也不在排隊：伺服器重開過
        return {"id": scan_id, "state": "lost", "error": "這筆掃描沒有算完（伺服器重新啟動過）", "advice": "按「重新計算」"}
    result = with_card(scan_id, result)
    result["label_values"] = [v for v in scan.LABEL_VALUES if v]   # 修復輪 R2-4：伺服器收哪幾種標記（舊的判定沒有第 10 輪的欄位，頁面照這個放「看不出來」）
    out = {"id": scan_id, "state": "done", "result": result}
    if mark == "queued":                                # 按了重新計算、還在排隊時伺服器停了：沒有算，這是之前的結果（重開時不自動再排）
        out["rerun_dropped"] = DROPPED_TEXT
    try:
        place = cards.scan_place(scan_id)               # 在哪一張卡；還沒歸位時可能是哪幾張（「是同一張嗎？」）
        result["card_merge"] = place.pop("card_merge", None)   # 合約 G：這次自己的讀數和整張卡合起來的比
        out.update(place)
    except Exception:
        out.update(card=None, match=[], unplaced=False)  # 收藏出問題不影響看結果
    return out


def history():
    """GET /api/history：重新計算被中斷的那幾筆（status 的 lost）不列舊的判定和分數，只寫那一句（第 8 輪審查 R2-3）。
    正在重新計算的（清了圖、有工作）也一樣不列，status = pending，和卡片頁一樣當成還在算（第 10 輪 Q-021）。"""
    rows = store.history()
    for i, row in enumerate(rows):
        if row.get("status") != "pending" and store.rerun_mark(row["id"]) not in (None, "queued"):
            busy = cards.RUNNING(row["id"])
            rows[i] = {"id": row["id"], "status": "pending" if busy else "lost", "created": row.get("created"), "card": row.get("card"),
                       "headline": RERUNNING_TEXT if busy else LOST_TEXT,
                       "code": None, "state": None, "state_text": None, "predicted": None, "faces": row.get("faces"), "thumb": None,
                       "grade": row.get("grade") or {}}
    return rows


def card_merge(scan_id):
    """這次掃描和整張卡合起來的比（和 GET /api/scan/<id> 帶的同一個）；不在卡片裡、或收藏出問題回傳 None。"""
    try:
        return cards.scan_place(scan_id).get("card_merge")
    except Exception:
        return None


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
        self._send(code, json.dumps(store.clean(with_care(obj)), ensure_ascii=False).encode(), "application/json; charset=utf-8")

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

    def _receive(self, folder, photo_only, video_only=False):
        """把上傳的檔案一塊一塊寫進 folder 裡的暫存檔。回傳 (暫存檔, 副檔名, 大小)。video_only：這一格只收影片（條紋影片）。"""
        n = self._length()
        if n == 0:
            raise Bad(400, "檔案是空的", "重新選一次檔案")
        if n > (MAX_BYTES if photo_only else MAX_VIDEO_BYTES):
            self._drain(n)
            raise Bad(413, "檔案太大（%.0f MB）" % (n / 2**20), "照片最多 80 MB，掃光影片最多 400 MB（3–5 秒就夠）")
        head = self.rfile.read(min(n, 16))
        ext = sniff(head)
        video = ext in (".mov", ".mp4")
        if ext is None or (video and photo_only) or (not video and n > MAX_BYTES) or (video_only and not video):
            self._drain(n - len(head))
            if video_only and ext is not None and not video:
                raise Bad(400, "這一格要放影片，不是照片", "條紋影片請重新錄一次")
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
            return self._json(200, {"scans": history()})
        if parts[1:] == ["cards"]:
            return self._json(200, cards.overview())
        if len(parts) == 3 and parts[1] == "card":
            return self._json(200, cards.card_page(parts[2]))
        if parts[1:] == ["calibration"]:
            return self._json(200, cards.calibration())
        if parts[1:] == ["export.csv"]:
            name = "tcg-scans-%s.csv" % time.strftime("%Y%m%d")
            try:
                real = cards.real_grades()
            except Exception:                           # 收藏出問題：CSV 照樣給，只少了卡片上的實際分數
                real = None
            return self._send(200, store.export_csv(real, cards.not_counted()).encode(), "text/csv; charset=utf-8",   # 還在重新計算、被中斷的不匯出（Q-021）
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
            if len(parts) == 6 and parts[3] == "corner" and parts[4] in ("front", "back") and CORNER_RE.match(parts[5]):
                return self._send(200, corner_image(scan_id, parts[4], parts[5][:2].upper()).read_bytes(), "image/jpeg", cache=True)
            if len(parts) == 4 and parts[3] == "previous":
                return self._json(200, {"choices": scan.previous(scan_id)})
            if len(parts) == 5 and parts[3] == "img" and DERIVED_RE.match(parts[4]):
                return self._send(200, derived_image(scan_id, parts[4]).read_bytes(), "image/jpeg", cache=True)
            if len(parts) == 5 and parts[3] in ("img", "crop") and NAME_RE.match(parts[4]):
                f = folder / parts[3] / parts[4]
                if f.is_file():
                    return self._send(200, f.read_bytes(), "image/jpeg", cache=True)   # 頁面在網址後面加了這次計算的記號，重算以後網址會變
            if len(parts) == 6 and parts[3] == "relight" and parts[4] in ("front", "back"):
                if parts[5] == "manifest.json" or FRAME_RE.match(parts[5]):
                    f = relight_file(scan_id, parts[4], parts[5])
                    if f is not None:
                        return self._send(200, f.read_bytes(), *(("application/json; charset=utf-8",) if parts[5] == "manifest.json" else ("image/jpeg", (), True)))
                    if parts[5] == "manifest.json" and _wants_relight(scan_id, parts[4]):
                        return self._json(202, {"pending": True, "error": "影片畫面還在做", "advice": "判定已經好了；影片畫面做好以後卡片就能拖光"})
                    raise KeyError("這一面沒有掃光影片")
        raise KeyError("沒有這個網址")

    def _post(self, parts):
        if parts == ["upload"]:
            return self._legacy_upload()
        if parts == ["api", "scan"]:
            self._drain(self._length())
            return self._json(200, {"id": store.new_id(), "match": []})   # match 要等算完、認出卡名才有：看 GET /api/scan/<id>
        if len(parts) == 4 and parts[:2] == ["api", "card"] and parts[3] == "delete":   # 刪掉一張沒有掃描的卡（和刪掃描一樣：POST …/delete）
            self._drain(self._length())
            return self._json(200, cards.delete_card(parts[2]))
        if len(parts) in (3, 4) and parts[:2] == ["api", "card"]:
            body = self._body_json()
            if len(parts) == 3:
                return self._json(200, {"card": cards.update_card(parts[2], body)})
            if parts[3] == "merge":
                if not isinstance(body.get("into"), str):
                    raise Bad(400, "要說併到哪一張卡（into）")
                return self._json(200, {"card": cards.merge(parts[2], body["into"])})
            if parts[3] == "split":
                if not isinstance(body.get("scan"), str):
                    raise Bad(400, "要說分出去的是哪一次掃描（scan）")
                return self._json(200, {"card": cards.split(parts[2], body["scan"])})
            raise KeyError("沒有這個網址")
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
            if slot == "meta":                          # 拍攝紀錄：JSON 物件，最多 256 kB，原樣存成 upload/meta.json
                n = self._length()
                if not 0 < n <= store.MAX_META:
                    self._drain(n)
                    raise Bad(413 if n else 400, "拍攝紀錄是空的或太大（最多 256 kB）")
                try:
                    store.put_meta(scan_id, self.rfile.read(n))
                except ValueError as e:
                    raise Bad(400, str(e), "")
                return self._json(200, {"ok": True, "slot": slot, "bytes": n})
            tmp, ext, n = self._receive(folder / "upload", photo_only=slot in ("front", "back"), video_only=slot in store.VIDEO_SLOTS)
            f = store.put_upload(scan_id, slot, ext, tmp)
            return self._json(200, {"ok": True, "slot": slot, "bytes": n, "info": scan.file_info(f)})
        if action == "start":
            self._drain(self._length())
            return self._json(200, dict(start(scan_id), id=scan_id))
        if action == "delete":
            self._drain(self._length())
            if JOBS.get(scan_id, {}).get("state") in ("queued", "running"):
                raise Bad(409, "這一筆還在算", "等它算完再刪")
            if any(k[0] == scan_id and v == "building" for k, v in list(RELIGHT.items())):
                raise Bad(409, "這一筆的影片畫面還在做", "等十幾秒再刪")
            store.delete(scan_id)
            JOBS.pop(scan_id, None)
            try:
                cards.forget_scan(scan_id)              # 從卡片拿掉；收藏出問題不影響刪除（下次讀收藏時也會同步）
            except Exception:
                pass
            return self._json(200, {"ok": True})
        body = self._body_json()
        if action == "assign":                          # 回答「是同一張嗎？」
            return self._json(200, {"card": cards.assign(scan_id, body)})
        face = body.get("face")
        if action == "compare":                         # 和上一次掃描比：只比、不改判定
            other = body.get("with")
            if other is not None and not isinstance(other, str):
                raise Bad(400, "要比的那一筆格式不對")
            if not _heavy():
                raise Bad(503, "這台 Mac 正在算別的掃描", "等它算完再按一次")
            try:
                return self._json(200, {"result": scan.compare(scan_id, other)})
            finally:
                HEAVY.release()
        if action != "grade" and face not in ("front", "back"):
            raise Bad(400, "沒有說是哪一面")
        if action in ("cleaned", "uncleaned"):            # 「我清潔過了：還在的算傷」和它的取消（uncleaned，或 cleaned 帶 undo: true）
            return self._json(200, {"result": with_card(scan_id, scan.cleaned(scan_id, face, action == "uncleaned" or bool(body.get("undo"))))})
        if action == "label":
            value = body.get("value")
            if not isinstance(body.get("id"), str):
                raise Bad(400, "標記的內容不對")
            if value not in scan.LABEL_VALUES:          # 角的標記（corner:TL）值不對時講角的那一句
                raise Bad(400, scan.CORNER_VALUE_TEXT if scan._corner_id(body["id"]) else "標記的內容不對")
            result = with_card(scan_id, scan.label(scan_id, face, body["id"], value))
            result["card_merge"] = card_merge(scan_id)  # 標記會改整張卡：一起帶回新的，頁面不用再等下一次讀（Q-005）
            return self._json(200, {"result": result, "card_merge": result["card_merge"]})
        if action == "adjust":
            if body.get("reset"):
                return self._json(200, {"result": scan.adjust(scan_id, face)})
            return self._json(200, {"result": scan.adjust(scan_id, face, body.get("corners"), body.get("lines"))})
        if action == "grade":
            psa, company, cert = body.get("psa"), body.get("company") or "", str(body.get("cert") or "")
            if isinstance(psa, bool) or psa not in PSA_GRADES or company not in COMPANIES or not re.match(r"^[A-Za-z0-9-]{0,20}$", cert):
                raise Bad(400, "分數、公司或證書號碼的格式不對", "證書號碼只能有英文、數字和 -，最多 20 個字")
            card = cards.grade_scan(scan_id, psa, company, cert)   # 放進卡片的掃描：分數只記在卡片上（唯一的來源）
            if card is not None:
                return self._json(200, {"card_id": card["id"], "card": card})
            return self._json(200, {"result": scan.set_grade(scan_id, psa, company, cert)})
        if action == "ai":
            if not _heavy():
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


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _bonjour_name():
    """這台 Mac 的 Bonjour 名字（系統設定 › 一般 › 共享 › 本機主機名稱）；拿不到回傳 None。每次啟動當場問，不存。"""
    return _run(["/usr/sbin/scutil", "--get", "LocalHostName"]).strip() or None


def _ifconfig():
    return _run(["/sbin/ifconfig"])


def lan_ipv4(text):
    """ifconfig 的輸出 → 區域網路上的 IPv4 位址（照出現的順序，不重複）。"""
    out = []
    for a in re.findall(r"^\s*inet (\d+\.\d+\.\d+\.\d+)", text, re.M):
        if a not in out and any(ipaddress.ip_address(a) in n for n in LAN_NETS):
            out.append(a)
    return out


def startup_lines(port, name, ips):
    """啟動時印在終端機的幾行：手機開得到的網址、沒有密碼的警告。"""
    urls = (["http://%s.local:%d" % (name, port)] if name else []) + ["http://%s:%d" % (ip, port) for ip in ips]
    if urls:
        head = ["手機和這台 Mac 連同一個 Wi-Fi，用 Safari 開下面任何一個網址："] + ["  " + u for u in urls]
    else:
        head = ["找不到這台 Mac 在區域網路上的位址：Wi-Fi 有沒有連上？連上以後重新啟動這個服務。"]
    return head + [OPEN_TEXT]


def serve(port):
    """開伺服器（不會返回）。"""
    cv2.setNumThreads(4)
    reference.ONLINE = True                             # 卡主同意：認到新的正面時去 TCGdex 下載官方圖（只送卡名和編號，圖存在 refs/）；日文寶可夢、海賊王去 Limitless（第 14 輪，只送系列代號和編號）
    threading.Thread(target=worker, daemon=True).start()
    for line in startup_lines(port, _bonjour_name(), lan_ipv4(_ifconfig())):   # 網址當場查（換網路、改名字都跟著變），不寫進任何檔案
        print(line, flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    serve(int(os.environ.get("PORT", PORT)))
