"""手機 app 的伺服器：iPhone 和 Mac 在同一個 Wi-Fi 時，用 Safari 開 http://<Mac 的位址>:8790。

用法：python phone_server.py        （換埠：PORT=8800 python phone_server.py；8791 是評分服務的）
手機傳照片（和掃光影片）上來 → 這台 Mac 算 → 手機看判定、置中、傷痕清單。所有計算在 tcg_grader/scan.py，
這個檔案只管收檔案、排隊、回 JSON。一次只算一筆掃描；任何失敗都回一句看得懂的話，不會讓伺服器掛掉。
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")                      # 最多用 4 個執行緒，這台 Mac 還要做別的事（要在 numpy 載入前設）

import contextlib
import errno
import fcntl
import gzip
import hashlib
import ipaddress
import json
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tcg_grader import aijudge, bonjour, cards, care, grade, reference, relight, runlog, scan, store
from tcg_grader.compute_lock import ComputeLock
from tcg_grader.runlog import log

PORT = 8790
UPLOADS = Path(__file__).parent / "out" / "uploads"     # 舊的 /upload 入口還是存在這裡
WEB = Path(__file__).parent / "tcg_grader" / "web"
MAX_BYTES = 80 * 2**20
MAX_VIDEO_BYTES = 400 * 2**20
MAX_PIXELS = 60_000_000                                 # 一張照片最多 6000 萬畫素（iPhone 是 4800 萬）：再大的會把記憶體吃光
MAX_JSON = 64 * 1024
GZIP_MIN = 1024                                         # 文字超過這麼大才壓縮再送
MAX_TRIES = 2                                           # 算到一半伺服器死掉幾次就不再試（一筆會弄死伺服器的掃描不能一直重來）
HOME_STATUS = os.environ.get("TCG_HOME_STATUS")         # 首頁專案讀的狀態摘要寫到哪個檔案；沒有設就不寫（測試、第二個伺服器）
PROBE_S = 5                                             # 上傳以後看影片資訊最多等幾秒：手機 20 秒沒有回應就當作沒傳到、整段重傳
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
_jobs_lock = threading.RLock()                          # 排進去、刪掉：看完狀態再改的時候拿著（兩個請求同時按只算一次）
HEAVY = ComputeLock()                                   # 重的計算一次只跑一個（兩張照片同時算會把記憶體吃光），也不和評分服務同時算
RELIGHT = {}                                            # (id, 面) → "queued" | "building"：會動的卡片（relight 包）在背景做
RELIGHT_Q = queue.Queue()
_relight_thread = []
_relight_lock = threading.Lock()                        # 開背景執行緒（影片畫面、寫摘要）的時候拿著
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


def too_many_pixels(path):
    """照片超過 MAX_PIXELS（只看檔頭，不解開）。打不開的照舊收下，算的時候會說。"""
    try:
        with Image.open(path) as img:
            return img.size[0] * img.size[1] > MAX_PIXELS
    except Image.DecompressionBombError:
        return True
    except Exception:
        log.exception("上傳的照片打不開")
        return False


def worker():
    """一筆一筆算，不會停：任何錯都只算那一筆失敗，接著算下一筆。"""
    while True:
        scan_id = None
        try:
            scan_id = QUEUE.get()
            _compute(scan_id)
        except BaseException as e:                      # scan.run 自己會接住每一面的錯；到這裡的是寫檔之類的問題
            log.exception("掃描 %s 計算失敗", scan_id)
            _fail(scan_id, "計算失敗：" + store.reason(e))


def _compute(scan_id):
    job = JOBS.get(scan_id)
    if job is None:                                     # 剛剛被刪掉了
        return
    job.update(state="running", t0=time.time())
    home_later()
    with HEAVY:
        j = store.job(scan_id) or {"tries": 0, "t": job["t0"]}
        store.put_job(scan_id, j["tries"] + 1, j["t"])  # 先記一次：算到一半整個程式死掉，重開時看得出來
        log.info("掃描 %s 開始算（第 %d 次）", scan_id, j["tries"] + 1)
        scan.run(scan_id, lambda text: job.update(step=text))
    try:                                                # 結果已經存好了：後面這幾件出錯都不算這一筆失敗
        store.clear_job(scan_id)
    except Exception:
        log.exception("掃描 %s 的排隊記號拿不掉", scan_id)
    log.info("掃描 %s 算好了，%.0f 秒", scan_id, time.time() - job["t0"])
    job.update(state="done", step="")
    _last_done[0] = time.time()
    home_later()
    try:
        relight_later(scan_id)                          # 判定已經寫好、手機已經看得到了：影片畫面在背景慢慢做
    except Exception:
        log.exception("掃描 %s 的影片畫面排不進去", scan_id)


def _fail(scan_id, error):
    """這一筆沒算成：原因留在資料夾裡，狀態改成 failed（最後才改：改了以後就可以再按「重新計算」）。"""
    try:
        if store.rerun_mark(scan_id) == "queued":       # 還沒清圖就失敗了（舊的結果完整）：「排隊時伺服器重開」那一句不對，記號拿掉（第 8 輪審查 R2-7）
            store.clear_rerun(scan_id)
        store.fail_job(scan_id, error)
    except Exception:
        log.exception("掃描 %s 的失敗原因寫不進去", scan_id)
    if scan_id is not None:
        JOBS[scan_id] = {"state": "failed", "step": "", "error": error, "t0": time.time()}
    home_later()


def recover():
    """開始聽以前：上次寫到一半的暫存檔清掉；排隊中、算到一半的（.job）照原來的順序排回去。
    算到一半死掉過的排在後面（會弄死伺服器的那一筆不擋別人），死了 MAX_TRIES 次的算失敗。"""
    home = store.ROOT.parent                            # cards.json、calibration.jsonl 放這裡
    for f in [*store.ROOT.glob("*/*/.tmp-*"), *store.ROOT.glob("*/result.tmp"), *store.ROOT.glob("*/.job.tmp"),   # */*：upload、img、crop、relight
              *home.glob(".cards-*.tmp"), *home.glob(".calibration-*.tmp"), *UPLOADS.glob(".tmp-*")]:
        try:
            if f.is_dir():                              # 影片畫面做到一半的資料夾（scan.build_relight）
                shutil.rmtree(f)
            else:
                f.unlink(missing_ok=True)
        except OSError:
            log.exception("清不掉 %s", f.name)
    again = []
    for scan_id in store.all_ids():
        try:
            j = store.job(scan_id)
            if j is None:
                continue
            if j["tries"] and store.rerun_mark(scan_id) is None and store.load(scan_id):   # 結果存好了才停的：不用再算
                store.clear_job(scan_id)
            elif j["tries"] >= MAX_TRIES:
                log.error("掃描 %s 算到一半伺服器停掉 %d 次，不再試", scan_id, j["tries"])
                _fail(scan_id, "算這一筆的時候伺服器停掉了 %d 次，先不再試" % j["tries"])
            else:
                again.append((j["tries"], j["t"], scan_id))
        except Exception:                               # 一筆讀不到不擋其他的
            log.exception("掃描 %s 排不回去", scan_id)
    for _, t, scan_id in sorted(again):
        JOBS[scan_id] = {"state": "queued", "step": "排隊中", "error": None, "t0": time.time()}
        QUEUE.put(scan_id)
    if again:
        log.info("重新排隊 %d 筆", len(again))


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


@contextlib.contextmanager
def _held():
    if not _heavy():
        raise Bad(503, "這台 Mac 正在算別的掃描", "等它算完再按一次")
    try:
        yield
    finally:
        HEAVY.release()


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
            log.exception("影片畫面 %s 沒做成", key)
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
        raise store.NotFound("沒有這張圖")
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
        raise store.NotFound("這一面沒有卡片的圖")
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise store.NotFound("這一面沒有卡片的圖")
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
            log.exception("送評前要注意的事加不上去")
            r.pop("care", None)
    return obj


def start(scan_id):
    """排進去算。已經在排隊或正在算的不重複排。先寫 .job 再回答：手機聽到收下了就會刪掉自己的檔案，之後伺服器重開也要接著算（recover）。"""
    with _jobs_lock:
        job = JOBS.get(scan_id)
        if job and job["state"] in ("queued", "running"):
            return job
        if not any(store.upload(scan_id, f) for f in ("front", "back")):
            raise Bad(400, "還沒有照片", "正面或背面至少選一張照片")
        store.put_job(scan_id)
        store.clear_failed(scan_id)
        if (store.path(scan_id) / "result.json").exists() and store.rerun_mark(scan_id) is None:
            store.mark_rerun(scan_id, "queued")         # 重新計算：還沒輪到就停掉的話，下次看得出這一次沒有算（之前被中斷過的照樣是 running）
        JOBS[scan_id] = {"state": "queued", "step": "排隊中", "error": None, "t0": time.time()}
        QUEUE.put(scan_id)
        return JOBS[scan_id]


def with_card(scan_id, result):
    """這張卡別次掃描在同一處也看到的小點（cards.seen_again）：判定重算一次，不收成灰塵（不改 result.json）。收藏出問題照原樣回傳。"""
    try:
        seen = cards.seen_again(scan_id)
        if not result or seen == (result.get("card_seen") or {}):
            return result
        again = dict(result, card_seen=seen)
        again["verdict"] = grade.verdict(again)
        return again
    except Exception:
        log.exception("掃描 %s 在卡片裡重判出錯，照原來的", scan_id)
        return result


def numbered(scan_id, out, find):
    """第 28 輪 C8：還在排隊、在算的答案也帶它是幾號（card）。step 前面加號碼：app 的背景上傳清單在算的時候只顯示 step，這樣不用更新 app 就看得到；
    網頁要的原本那一句在 doing。收藏出問題不影響掃描。"""
    try:
        card = find(scan_id)
    except Exception:
        log.exception("掃描 %s 是幾號查不出來", scan_id)
        card = None
    step = out.get("step")
    return dict(out, card=card, **({"doing": step, "step": "Nº %d・%s" % (card["no"], step) if card else step} if step else {}))


PHASE = {"queued": "queued", "running": "computing", "failed": "failed"}


def _phase(scan_id):
    """沒有（完整）結果的這一筆現在到哪裡 (phase, 沒算成的原因)：uploading 還沒開始算（檔案還在傳）、queued、computing、failed、lost（要重新計算）。"""
    job = JOBS.get(scan_id) or {}
    if job.get("state") in PHASE:
        return PHASE[job["state"]], job["error"]
    why = store.failed(scan_id)
    if why:
        return "failed", why
    return "lost" if store.broken(scan_id) or store.rerun_mark(scan_id) else "uploading", None


def status(scan_id):
    """state 是裝在手機上的 app 認得的那幾個（queued、running、done、failed、lost），意思不能改；phase 分得更細（_phase），網頁看它。"""
    store.path(scan_id)
    job = dict(JOBS.get(scan_id) or {"state": None})    # 先抄一份：看到一半工作剛好算完，會變成「沒有算完」
    if job["state"] in PHASE:
        return numbered(scan_id, {"id": scan_id, "state": job["state"], "phase": PHASE[job["state"]], "step": job["step"], "error": job["error"],
                                  "seconds": time.time() - job["t0"], "waiting": QUEUE.qsize()}, cards.whose)
    result = store.load(scan_id)
    mark = store.rerun_mark(scan_id)
    phase, why = _phase(scan_id) if result is None or mark not in (None, "queued") else ("done", None)
    if phase in ("queued", "computing"):                # 就在這一刻被排進去：照新的狀態回
        return status(scan_id)
    if phase == "failed":                               # 上次沒算成、之後伺服器重開過：原因還在
        return numbered(scan_id, {"id": scan_id, "state": "failed", "phase": phase, "step": "", "error": why, "advice": "按「重新計算」再試一次"}, cards.whose)
    if mark not in (None, "queued"):                    # 重新計算清了圖、新的結果沒存好就停了（伺服器重開或工作死掉）：舊的結果不完整，不當成算好了
        return numbered(scan_id, {"id": scan_id, "state": "lost", "phase": "lost", "text": LOST_TEXT, "error": LOST_ERROR, "advice": LOST_ADVICE}, cards.whose)
    if result is None:                                  # 有上傳但沒有結果、也不在排隊：檔案還在傳（uploading），或結果壞掉收起來了（lost）
        return numbered(scan_id, {"id": scan_id, "state": "lost", "phase": phase, "advice": "按「重新計算」",
                                  "error": "這筆掃描的結果檔壞了（壞掉的那一份另外留著）" if store.broken(scan_id) else "這筆掃描沒有算完（伺服器重新啟動過）"}, cards.whose)
    result = with_card(scan_id, result)
    result["label_values"] = [v for v in scan.LABEL_VALUES if v]   # 修復輪 R2-4：伺服器收哪幾種標記（舊的判定沒有第 10 輪的欄位，頁面照這個放「看不出來」）
    out = {"id": scan_id, "state": "done", "phase": "done", "result": result}
    if mark == "queued":                                # 按了重新計算、還在排隊時伺服器停了：沒有算，這是之前的結果（沒有 .job 的才會：這一版以前排的）
        out["rerun_dropped"] = DROPPED_TEXT
    try:
        place = cards.scan_place(scan_id)               # 在哪一張卡
        result["card_merge"] = place.pop("card_merge", None)   # 合約 G：這次自己的讀數和整張卡合起來的比
        out.update(place)
    except Exception:
        log.exception("掃描 %s 在哪一張卡查不出來", scan_id)
        out.update(card=None)                           # 收藏出問題不影響看結果
    return out


def history():
    """GET /api/history：重新計算被中斷的那幾筆（status 的 lost）不列舊的判定和分數，只寫那一句（第 8 輪審查 R2-3）。
    正在重新計算的（清了圖、有工作）也一樣不列，status = pending，和卡片頁一樣當成還在算（第 10 輪 Q-021）。
    還沒有結果的、在排隊或在算的多帶 phase（_phase）和 error：排隊中的不能寫成「可以刪掉」。"""
    rows = []
    for row in store.history():
        try:
            row = _history_row(row)
        except store.NotFound:                          # 列到一半被刪掉
            continue
        if row:
            rows.append(row)
    return rows


def _history_row(row):
    """store.history 的一行加上現在到哪裡（history 的說明）；剛剛被刪掉的回傳 None 或丟 NotFound。"""
    for again in (False, True):
        if row.get("status") != "pending" and store.rerun_mark(row["id"]) not in (None, "queued"):
            busy = cards.RUNNING(row["id"])
            row = {"id": row["id"], "status": "pending" if busy else "lost", "created": row.get("created"), "card": row.get("card"),
                   "headline": RERUNNING_TEXT if busy else LOST_TEXT,
                   "code": None, "state": None, "state_text": None, "predicted": None, "faces": row.get("faces"), "thumb": None,
                   "grade": row.get("grade") or {}}
        if row.get("status") != "pending" and not cards.RUNNING(row["id"]):
            return row
        phase, why = _phase(row["id"])
        if phase in ("queued", "computing", "failed") or again:
            return dict(row, phase=phase, error=why)
        row = store.history_row(row["id"])              # 沒有在算、也沒有失敗：可能就在這一刻算好了，再讀一次才說「還在傳」（頁面會說可以刪掉）
        if row is None:
            return None


_worker, _last_done, _home_lock = [], [None], threading.Lock()
_home_new, _home_thread, _stopping = threading.Event(), [], []   # 狀態變了還沒寫；寫摘要的執行緒；收到停止的訊號了


def _iso(t):
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def _bucket(row):
    """歷史清單的一行算哪一種（每一行只算一種）：unread 現在讀不到、done、bad 沒算成或中斷、wait 在排在算、unsure 有上傳沒開始算。"""
    if row.get("headline") == store.UNREAD_TEXT:
        return "unread"
    if row.get("status") == "done":
        return "done"
    if row.get("status") == "lost" or row.get("phase") in ("failed", "lost"):
        return "bad"
    return "wait" if row.get("phase") in ("queued", "computing") else "unsure"


def home_later():
    """狀態變了：叫背景的執行緒寫摘要，馬上回來（第 16 輪 Q-042：磁碟卡住時不能讓排隊和計算跟著等）。"""
    if not HOME_STATUS:
        return
    _home_new.set()
    with _relight_lock:                                 # 只開一個
        if not _home_thread:
            _home_thread.append(threading.Thread(target=_home_writer, daemon=True))
            _home_thread[0].start()


def _home_writer():
    while True:
        _home_new.wait()
        _home_new.clear()                               # 先清再看現在的狀態：寫的時候又變了會再寫一次，最後一定是最新的
        home_status()


def home_status(stopped=False):
    """首頁專案讀的摘要（HOME_STATUS）：只有狀態、時間、比例，沒有卡名、分數、路徑、錯誤的原文。
    開始算、算完、沒算成、伺服器開和關的時候寫；寫不成只記一筆，不影響任何事。
    閒著的時候不重寫，伺服器被硬關掉（kill -9）也來不及寫：讀的人要看 updated_at，不能把 ok 當成伺服器現在開著。"""
    if not HOME_STATUS or not _worker:                  # 還沒開好（recover 的時候）不寫：那時候看起來像工作執行緒死了
        return
    try:
        with _home_lock:
            if _stopping and not stopped:               # 已經寫成停了：等在後面的不能蓋掉它
                return
            f, now = Path(HOME_STATUS), time.time()
            rows = history()
            n = {k: 0 for k in ("unread", "done", "bad", "wait", "unsure")}
            for r in rows:
                n[_bucket(r)] += 1
            # 讀不到的那幾筆可能其實是好的：三個比例都不知道。有上傳、沒開始算的分不出是還在傳還是放著不管了：失敗和等待不知道
            pct = lambda k, known=True: round(100.0 * n[k] / len(rows), 1) if rows and known and not n["unread"] else None
            times = [_last_done[0]]
            try:                                        # 上一份摘要記的時間接著用（結果檔只記第一次算的時間）
                times.append(datetime.fromisoformat(json.loads(f.read_text())["as_of"]).timestamp())
            except Exception:
                pass
            for r in rows:
                try:
                    if _bucket(r) == "done":
                        times.append(datetime.strptime(r["created"], "%Y-%m-%d %H:%M:%S").timestamp())
                except Exception:
                    pass
            last = max([t for t in times if t and t <= now + 60], default=None)   # 比現在還晚的不算（時鐘錯過）
            if _stopping and not stopped:               # 數的時候收到停止的訊號：不寫
                return
            alive = _worker[0].is_alive()
            states = [j.get("state") for j in list(JOBS.values())]
            out = {"schema": 1, "updated_at": _iso(now), "progress_at": last and _iso(last), "as_of": last and _iso(last),
                   "next_due_at": None,
                   "health": "warn" if stopped or (alive and n["bad"]) else "ok" if alive else "error",
                   "stage": "paused" if stopped else "scanning" if "running" in states or "queued" in states else "idle",
                   "blocker": "service" if stopped or not alive else "data" if n["bad"] else "none",
                   "action": "none" if stopped or (alive and not n["bad"]) else "check",
                   "worker": "stopped" if stopped or not alive else "busy" if "running" in states else "idle",
                   "done_pct": pct("done"), "error_pct": pct("bad", not n["unsure"]), "pending_pct": pct("wait", not n["unsure"])}
            store.write_file(f, f.with_name(".%s.tmp" % f.name), json.dumps(out))
    except Exception:
        log.exception("首頁的狀態摘要寫不出來")


STOP_S = 3                                              # 收到停止的訊號以後最多再留幾秒寫摘要


def home_stopped():
    """第 20 輪 Q-046：先把上一份摘要改成停了（比例照舊），不等背景那一次、也不重新數：那兩件加起來可能超過 STOP_S，檔案就一直寫著運行中。"""
    if not HOME_STATUS or not _worker:
        return
    try:
        f, out = Path(HOME_STATUS), dict.fromkeys(("progress_at", "as_of", "next_due_at", "done_pct", "error_pct", "pending_pct"))
        try:
            out.update(json.loads(f.read_text()))
        except Exception:                               # 還沒有上一份、或壞了：比例不知道
            pass
        out.update(schema=1, updated_at=_iso(time.time()), health="warn", stage="paused", blocker="service", action="none", worker="stopped")
        store.write_file(f, f.with_name(".%s.stop.tmp" % f.name), json.dumps(out))
        f.with_name(".%s.tmp" % f.name).unlink(missing_ok=True)     # 背景那一次正好寫到一半：暫存檔拿掉，它就換不掉上面這一份
    except Exception:
        log.exception("首頁的狀態摘要寫不出來")


def _stop(signum, frame):
    """收到停止的訊號（有設 HOME_STATUS 才接）：摘要寫成停了再走。排隊中、算到一半的有 .job，下次開會接著算（同一筆算到一半被停 MAX_TRIES 次就不再試）。
    再來一次訊號就照系統原來的馬上停；摘要寫太久也不等：先寫的那一份（home_stopped）已經說停了；連那一份都寫不進去（磁碟整個卡住 STOP_S 秒）才停在上一個狀態。"""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    t = threading.Timer(STOP_S, os._exit, [0])
    t.daemon = True
    t.start()
    _stopping.append(1)
    home_stopped()
    if not _home_lock.locked():                         # 背景那一次還在寫：不等它，馬上走（它就換不掉上面那一份）
        home_status(stopped=True)                       # 有時間就重新數一次比例
    log.info("收到停止的訊號，停止")
    os._exit(0)                                         # 和以前一樣馬上走：不等還在算的執行緒收尾（等的話可能關不掉、埠一直被佔著）


def card_merge(scan_id):
    """這次掃描和整張卡合起來的比（和 GET /api/scan/<id> 帶的同一個）；不在卡片裡、或收藏出問題回傳 None。"""
    try:
        return cards.scan_place(scan_id).get("card_merge")
    except Exception:
        log.exception("掃描 %s 和整張卡比不起來", scan_id)
        return None


def ai_info(scan_id, face):
    """「AI 複判」按鈕要顯示的東西：能不能用、用哪個模型、這一次大概多少錢。不送任何東西出去。"""
    r = store.load(scan_id) or {}
    n = min(len(scan.ai_candidates(r.get("faces", {}).get(face) or {})), aijudge.MAX_CANDIDATES)
    return {"available": aijudge.available(), "n": n, "estimate": aijudge.estimate(n)}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60                                        # 60 秒沒有任何資料進出的連線就關掉：手機走遠了、睡著了，不留著執行緒和檔案
    _left = 0                                           # 這個請求還有幾個位元組沒讀

    def log_message(self, fmt, *args):                  # 不把每個請求印出來
        pass

    def _send(self, code, body, ctype, extra=(), cache="no-cache", tag=None):
        """GET 的 200 帶 ETag（tag，沒給就是內容的雜湊）：手機可以留著，但每次要用之前都來問（no-cache），沒變就回 304、不重送。
        POST 的回答和錯誤不留（no-store）。文字夠大、對方收 gzip 就壓縮；壓縮的那一份 ETag 不一樣。"""
        if self.command != "GET" or code != 200:
            cache = "no-store"
        head = [("Cache-Control", cache)]
        zipped = False
        if ctype.startswith(("text/", "application/json")) and len(body) > GZIP_MIN:
            head.append(("Vary", "Accept-Encoding"))
            zipped = "Range" not in self.headers and bool(re.search(r"\bgzip\b(?!\s*;\s*q=0(\.0*)?\s*(,|$))", self.headers.get("Accept-Encoding", "")))
        if cache != "no-store":
            tag = (tag or hashlib.sha1(body).hexdigest()) + ("-gz" if zipped else "")
            head.append(("ETag", '"%s"' % tag))
            if tag in re.findall(r'"([^"]*)"', self.headers.get("If-None-Match", "")):
                self.send_response(304)
                for k, v in head:
                    self.send_header(k, v)
                self.end_headers()
                return
        if zipped:
            body = gzip.compress(body, 5, mtime=0)
            head.append(("Content-Encoding", "gzip"))
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in [*head, *extra]:
            self.send_header(k, v)
        if self._left > 0:                              # 內容沒讀完就回答（出錯了）：關掉這條連線，不然剩下的會被當成下一個請求
            self.send_header("Connection", "close")
        self.end_headers()
        for i in range(0, len(body), 1 << 18):          # 一塊一塊送：60 秒是「沒有動靜」，不是整個檔案要在 60 秒內送完
            self.wfile.write(body[i:i + (1 << 18)])

    def _json(self, code, obj):
        self._send(code, json.dumps(store.clean(with_care(obj)), ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _file(self, path, ctype, fixed=False, check=None):
        """送一個檔案，ETag 是大小和修改時間（重算會寫在同一個路徑）。
        fixed：網址後面有 ?v=這次計算的記號（重算以後網址會變，同一個網址的內容不會變）：手機一天內不用再問，換面、換圖不會閃一下。
        check：讀完、還沒送的時候叫一次（讀的時候剛好重算，讀到的可能是新的圖）。"""
        with open(path, "rb") as f:
            st = os.fstat(f.fileno())                   # 先看時間再讀：讀到一半被換掉時，下次問會拿到新的
            body = f.read()
        if check:
            check()
        self._send(200, body, ctype, cache="private, max-age=86400" if fixed else "no-cache", tag="%x-%x" % (st.st_size, st.st_mtime_ns))

    def _length(self):
        try:
            return max(0, int(self.headers.get("Content-Length", 0)))
        except ValueError:
            return 0

    def _read(self, n):
        data = self.rfile.read(n)
        self._left -= len(data)
        return data

    def _drain(self, n):
        """把還沒讀的內容讀掉再回錯誤（不然手機只會看到「連線中斷」，看不到原因）。太大的就直接關連線。"""
        if n > 2 * MAX_VIDEO_BYTES:
            self.close_connection = True
            return
        while n > 0:
            chunk = self._read(min(n, 1 << 20))
            if not chunk:
                break
            n -= len(chunk)

    def _body_json(self):
        n = self._length()
        if not 0 < n <= MAX_JSON:
            self._drain(n)
            raise Bad(400, "請求的內容是空的或太大")
        try:
            obj = json.loads(self._read(n))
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
        head = self._read(min(n, 16))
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
        try:
            with open(tmp, "wb") as f:
                f.write(head)
                while left > 0:
                    chunk = self._read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            if left:
                raise Bad(400, "上傳到一半斷了", "再傳一次")
            if not video and too_many_pixels(tmp):
                raise Bad(413, "照片太大（超過 %d 萬畫素）" % (MAX_PIXELS / 1e4), "用 iPhone 內建相機的 4800 萬畫素或更小的重拍一張")
        except BaseException as e:                      # 斷線、逾時、磁碟滿了：不留半個檔案
            tmp.unlink(missing_ok=True)
            if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT):   # 讀完再回答（_drain），手機才看得到原因；5xx：手機之後會再傳
                log.exception("上傳寫不進去")
                self._drain(self._left)
                raise Bad(500, "這台 Mac 的磁碟滿了，存不下這個檔案", "清出空間以後再傳一次")
            raise
        return tmp, ext, n

    def _route(self, method):
        url = urllib.parse.urlsplit(self.path)
        parts = [p for p in url.path.split("/") if p]
        query = dict(urllib.parse.parse_qsl(url.query))
        size = self.headers.get("Content-Length", "0")
        self._left = self._length() if size.isdigit() and not self.headers.get("Transfer-Encoding") else 1   # 看不出多長：回完就關
        try:
            if method == "GET":
                self._get(parts, query)
            else:
                self._post(parts)
        except Bad as e:
            self._json(e.code, {"error": e.error, "advice": e.advice})
        except store.NotFound as e:                     # 只有真的沒有才是 404：手機看到 404 會當成掃描被刪掉、整張重傳
            self._json(404, {"error": str(e.args[0]) if e.args else "找不到", "advice": "回到首頁重新開始"})
        except store.Invalid as e:
            self._json(400, dict({"error": str(e), "advice": ""}, **vars(e)))   # 有 id 的：已經列出來的那一個（scan.report）
        except (ConnectionError, socket.timeout):       # 手機斷線、60 秒沒有動靜：安靜地關掉
            self.close_connection = True
        except Exception as e:                          # 最後一道（含程式自己的 KeyError、ValueError）：什麼錯都變成一句話，伺服器繼續跑
            log.exception("%s %s 出錯", method, url.path)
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
            return self._file(WEB / "index.html", "text/html; charset=utf-8")
        if len(parts) == 2 and parts[0] == "static" and parts[1] in STATIC:
            return self._file(WEB / parts[1], STATIC[parts[1]])
        if parts[0] != "api":
            raise store.NotFound("沒有這一頁")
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
                log.exception("匯出時讀不到收藏")
                real = None
            return self._send(200, store.export_csv(real, cards.not_counted()).encode(), "text/csv; charset=utf-8",   # 還在重新計算、被中斷的不匯出（Q-021）
                              [("Content-Disposition", 'attachment; filename="%s"' % name)], cache="no-store")   # 整個收藏連證書號碼的下載檔：不留在手機的快取裡
        if len(parts) >= 3 and parts[1] == "scan":
            scan_id = parts[2]
            folder, fixed = store.path(scan_id), query.get("v", "") not in ("", "undefined", "null")      # 空的、undefined 不是記號，其他的都要對得上
            if len(parts) == 3:
                return self._json(200, status(scan_id))

            def same(made=None):
                """第 20 輪 Q-049：網址帶的記號不是現在這一次的，不給圖（舊的報告配新的圖會看錯）。made：從原圖切的那一張，切的時候開始重算就不留（是舊的圖）。"""
                if made and store.rerun_mark(scan_id) not in (None, "queued"):
                    made.unlink(missing_ok=True)
                if fixed and not store.is_run(scan_id, query["v"]):
                    raise Bad(409, "這一次掃描重新計算過了", "重新整理這一頁，看新的結果")
            if len(parts) >= 5:                         # 圖、放大圖、四角、影片畫面
                same()
            if len(parts) == 4 and parts[3] == "ai":
                if query.get("face") not in ("front", "back"):
                    raise Bad(400, "沒有說是哪一面")
                return self._json(200, ai_info(scan_id, query["face"]))
            if len(parts) == 6 and parts[3] == "corner" and parts[4] in ("front", "back") and CORNER_RE.match(parts[5]):
                f = corner_image(scan_id, parts[4], parts[5][:2].upper())
                return self._file(f, "image/jpeg", fixed, lambda: same(f))
            if len(parts) == 4 and parts[3] == "previous":
                return self._json(200, {"choices": scan.previous(scan_id)})
            if len(parts) == 5 and parts[3] == "img" and DERIVED_RE.match(parts[4]):
                f = derived_image(scan_id, parts[4])
                return self._file(f, "image/jpeg", fixed, lambda: same(f))
            if len(parts) == 5 and parts[3] in ("img", "crop") and NAME_RE.match(parts[4]):
                f = folder / parts[3] / parts[4]
                if f.is_file():
                    return self._file(f, "image/jpeg", fixed, same)
            if len(parts) == 6 and parts[3] == "relight" and parts[4] in ("front", "back"):
                if parts[5] == "manifest.json" or FRAME_RE.match(parts[5]):
                    f = relight_file(scan_id, parts[4], parts[5])
                    if f is not None:
                        return self._file(f, *(("application/json; charset=utf-8",) if parts[5] == "manifest.json" else ("image/jpeg", fixed, same)))
                    if parts[5] == "manifest.json" and _wants_relight(scan_id, parts[4]):
                        return self._json(202, {"pending": True, "error": "影片畫面還在做", "advice": "判定已經好了；影片畫面做好以後卡片就能拖光"})
                    raise store.NotFound("這一面沒有掃光影片")
        raise store.NotFound("沒有這個網址")

    def _post(self, parts):
        if parts == ["upload"]:
            return self._legacy_upload()
        if parts == ["api", "scan"]:
            self._drain(self._length())
            return self._json(200, {"id": store.new_id()})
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
                if body.get("dry"):                     # 先看會怎樣，還沒併
                    return self._json(200, {"plan": cards.merge_plan(parts[2], body["into"])})
                return self._json(200, {"card": cards.merge(parts[2], body["into"])})
            if parts[3] == "unmerge":
                if body.get("no") is not None and type(body["no"]) is not int:
                    raise Bad(400, "號碼要是數字（no）")
                return self._json(200, cards.unmerge(parts[2], body.get("no")))
            if parts[3] == "apart":
                if not isinstance(body.get("other"), str):
                    raise Bad(400, "要說和哪一張不是同一張（other）")
                return self._json(200, {"card": cards.apart(parts[2], body["other"])})
            if parts[3] == "split":
                if not isinstance(body.get("scan"), str):
                    raise Bad(400, "要說分出去的是哪一次掃描（scan）")
                return self._json(200, {"card": cards.split(parts[2], body["scan"])})
            raise store.NotFound("沒有這個網址")
        if len(parts) < 4 or parts[:2] != ["api", "scan"]:
            self._drain(self._length())
            raise store.NotFound("沒有這個網址")
        scan_id, action = parts[2], parts[3]
        try:
            folder = store.path(scan_id)
        except store.NotFound:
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
                store.put_meta(scan_id, self._read(n))
                return self._json(200, {"ok": True, "slot": slot, "bytes": n})
            tmp, ext, n = self._receive(folder / "upload", photo_only=slot in ("front", "back"), video_only=slot in store.VIDEO_SLOTS)
            try:
                f = store.put_upload(scan_id, slot, ext, tmp)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            return self._json(200, {"ok": True, "slot": slot, "bytes": n, "info": scan.file_info(f, PROBE_S)})
        if action == "start":
            self._drain(self._length())
            return self._json(200, numbered(scan_id, dict(start(scan_id), id=scan_id), cards.accept))   # 收下就給編號，還沒開始算
        if action == "delete":
            self._drain(self._length())
            with cards.LOCK:                            # 檔案刪了、卡片還沒拿掉的中間不給別人讀收藏：不然會留下一張空的卡（第 28 輪審查 F7）
                with _jobs_lock:
                    if JOBS.get(scan_id, {}).get("state") in ("queued", "running"):
                        raise Bad(409, "這一筆還在算", "等它算完再刪")
                    if any(k[0] == scan_id and v == "building" for k, v in list(RELIGHT.items())):
                        raise Bad(409, "這一筆的影片畫面還在做", "等十幾秒再刪")
                    store.delete(scan_id)
                    JOBS.pop(scan_id, None)
                try:
                    cards.forget_scan(scan_id)          # 從卡片拿掉；收藏出問題不影響刪除（下次讀收藏時也會同步）
                except Exception:
                    log.exception("掃描 %s 刪了，收藏還沒跟上", scan_id)
            return self._json(200, {"ok": True})
        body = self._body_json()
        if action == "assign":                          # 這次掃描放進哪一張卡
            return self._json(200, {"card": cards.assign(scan_id, body)})
        face = body.get("face")
        if action == "compare":                         # 和上一次掃描比：只比、不改判定
            other = body.get("with")
            if other is not None and not isinstance(other, str):
                raise Bad(400, "要比的那一筆格式不對")
            with _held():
                result = scan.compare(scan_id, other)
            return self._json(200, {"result": result})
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
        if action in ("report", "unreport"):            # 第 20 輪 Q-052：你補報一處程式沒列出來的傷，和收回
            if action == "report":
                x, y, kind = body.get("x_mm"), body.get("y_mm"), body.get("kind")
                if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1000 for v in (x, y)) or not isinstance(kind, str):
                    raise Bad(400, "補報的內容不對")
                result = scan.report(scan_id, face, kind, x, y)
            elif isinstance(body.get("id"), str):
                result = scan.unreport(scan_id, face, body["id"])
            else:
                raise Bad(400, "沒有說要收回哪一個")
            result = with_card(scan_id, result)
            result["card_merge"] = card_merge(scan_id)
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
            return self._json(200, {"result": scan.judge_ai(scan_id, face, _held())})
        raise store.NotFound("沒有這個網址")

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


def _quiet_error(request, client_address):
    """連線那一層的錯：斷線不寫，其他的寫進紀錄檔（標準庫會把對方的位址印出來）。"""
    if not isinstance(sys.exc_info()[1], (ConnectionError, socket.timeout)):
        log.exception("連線出錯")


def _only_one():
    """同一個掃描資料夾只能有一個伺服器（第二個看不到第一個在排、在算的，會把它們說成沒算完）。鎖一直拿著，程式結束時系統放開。"""
    store.ROOT.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(store.ROOT.parent / ".phone_server.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        os.close(fd)
        return False


def serve(port):
    """開伺服器（不會返回）。"""
    cv2.setNumThreads(4)
    reference.ONLINE = True                             # 卡主同意：認到新的正面時去 TCGdex 下載官方圖（只送卡名和編號，圖存在 refs/）；日文寶可夢、海賊王去 Limitless（第 14 輪，只送系列代號和編號）
    runlog.start("phone_server")
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)   # 先佔到埠：同一個埠開第二次在這裡就停，不會動到檔案
    httpd.handle_error = _quiet_error
    log.info("啟動，埠 %d", port)
    if not _only_one():
        log.error("另一個伺服器正在用同一個掃描資料夾：不開")
        raise SystemExit("另一個 phone_server.py 正在用同一個掃描資料夾，這一個不開。要另外開一個來測試：TCG_SCANS=/別的資料夾")
    recover()
    _worker[:] = [threading.Thread(target=worker, daemon=True)]
    _worker[0].start()
    home_later()
    if HOME_STATUS:
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
    bonjour.advertise(port, PORT, _bonjour_name)         # 手機自己找得到這台 Mac（第 21 輪）；不成也照開
    for line in startup_lines(port, _bonjour_name(), lan_ipv4(_ifconfig())):   # 網址當場查（換網路、改名字都跟著變），不寫進任何檔案
        print(line, flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    serve(int(os.environ.get("PORT", PORT)))
