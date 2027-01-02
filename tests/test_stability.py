"""穩定性：重開不丟掃描、工作執行緒不會死、斷線不留東西、壞掉的檔案不害別人、兩個服務不同時算。計算本身換成假的。"""
import fcntl
import http.client
import io
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

import grade_service
import phone_server
from tcg_grader import aijudge, card, cards, scan, service, store

ROOT = Path(__file__).parent.parent
JPG = b"\xff\xd8" + b"x" * 100
HEIC = b"\x00\x00\x00\x18ftypheic" + b"x" * 100
MOV = b"\x00\x00\x00\x14ftypqt  " + b"x" * 100


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path / "out" / "scans")
    monkeypatch.setattr(phone_server, "UPLOADS", tmp_path / "out" / "uploads")
    monkeypatch.setattr(phone_server, "JOBS", {})
    monkeypatch.setattr(phone_server, "QUEUE", phone_server.queue.Queue())
    monkeypatch.setattr(phone_server, "RELIGHT", {})
    for m in (cards._CACHE, cards._MERGE):
        monkeypatch.setattr(cards, "_CACHE" if m is cards._CACHE else "_MERGE", {})
    store.ROOT.mkdir(parents=True)
    return store.ROOT


@pytest.fixture
def http_(root):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), phone_server.Handler)
    httpd.handle_error = lambda *a: None
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def call(port, path, data=None, timeout=60):
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data), timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def until(ok, seconds=15):
    end = time.time() + seconds
    while time.time() < end:
        if ok():
            return True
        time.sleep(0.02)
    return False


def new_scan(photo=True):
    sid = store.new_id()
    if photo:
        (store.ROOT / sid / "upload" / "front.jpg").write_bytes(JPG)
    return sid


def result(sid, **more):
    return dict({"id": sid, "version": 1, "status": "done", "created": cards._id_time(sid), "card": None, "faces": {}, "labels": {}, "ai": {},
                 "grade": {}, "verdict": {"state": "insufficient", "headline": "x", "predicted": None}}, **more)


def fake_run(sid, say=None):
    store.save(sid, result(sid))


def parts(sid):
    return [f.name for f in (store.ROOT / sid / "upload").glob(".tmp*")]


# ---------------------------------------------------------------- 4：工作執行緒

def test_the_worker_survives_every_error_and_says_why(root, monkeypatch):
    seen = []

    def run(sid, say=None):
        seen.append(sid)
        if len(seen) == 2:
            raise RuntimeError("壞在這裡")
        if len(seen) == 3:
            raise SystemExit(1)                                       # 不是 Exception 的也一樣
        fake_run(sid)
    monkeypatch.setattr(scan, "run", run)
    monkeypatch.setattr(phone_server, "relight_later", lambda sid: (_ for _ in ()).throw(KeyError("沒有這筆掃描")))   # 剛算完就被刪掉
    t = threading.Thread(target=phone_server.worker, daemon=True)
    t.start()
    ids = [new_scan() for _ in range(4)]
    phone_server.QUEUE.put("20260101-000000-dead")                      # 排著隊的時候被刪掉的
    for sid in ids:
        phone_server.start(sid)
    assert until(lambda: phone_server.JOBS.get(ids[3], {}).get("state") == "done") and t.is_alive()
    assert [phone_server.status(s)["state"] for s in ids] == ["done", "failed", "failed", "done"]
    assert phone_server.status(ids[1])["error"] == "計算失敗：程式出錯"     # 第 16 輪 Q-041：錯誤的原文只在紀錄檔


def test_a_failure_note_that_cannot_be_written_does_not_stop_the_worker(root, monkeypatch):
    monkeypatch.setattr(scan, "run", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    monkeypatch.setattr(store, "rerun_mark", lambda sid: (_ for _ in ()).throw(OSError(5, "Input/output error")))
    t = threading.Thread(target=phone_server.worker, daemon=True)
    t.start()
    a, b = new_scan(), new_scan()
    phone_server.start(a), phone_server.start(b)
    assert until(lambda: phone_server.JOBS[b]["state"] == "failed") and t.is_alive() and phone_server.JOBS[a]["state"] == "failed"


def test_a_good_result_is_not_failed_by_the_automatic_comparison(root, monkeypatch):
    sid = new_scan()
    monkeypatch.setattr(scan, "analyse_face", lambda *a, **k: {"ok": False, "candidates": []})
    monkeypatch.setattr(scan, "rejudge", lambda r: r.update(verdict={"state": "ok"}) or r)
    monkeypatch.setattr(scan, "auto_previous", lambda sid: (_ for _ in ()).throw(OSError(24, "Too many open files")))
    assert scan.run(sid)["verdict"] == {"state": "ok"}


# ---------------------------------------------------------------- 3：連線

def test_the_timeout_is_a_minute():
    assert phone_server.Handler.timeout == 60


def test_vanished_phones_are_dropped_without_leftovers(http_, monkeypatch):
    monkeypatch.setattr(phone_server.Handler, "timeout", 0.5)
    before, sid = threading.active_count(), new_scan(False)
    socks = [socket.create_connection(("127.0.0.1", http_)) for _ in range(20)]
    for s in socks[:10]:                                                 # 一半傳到一半不動，一半連著不說話
        s.sendall(b"POST /api/scan/%s/file/front HTTP/1.1\r\nHost: x\r\nContent-Length: 5000000\r\n\r\n" % sid.encode() + JPG * 1000)
    assert until(lambda: parts(sid), 5)
    for s in socks:
        s.settimeout(10)
        assert s.recv(100) == b""                                        # 安靜地關掉，不回 500
        s.close()
    assert until(lambda: threading.active_count() <= before, 5) and not parts(sid)
    assert call(http_, "/api/history")[0] == 200


# ---------------------------------------------------------------- 6：cards.json

def _collection():
    sid = new_scan()
    store.save(sid, result(sid, card={"name": "Pikachu", "number": "25/102"}))
    cid = cards.overview()["cards"][0]["id"]
    cards.update_card(cid, {"note": "重要的筆記", "psa": {"grade": 9}})
    return cid


def test_a_read_error_never_rebuilds_the_collection(root, http_, monkeypatch):
    cid, f, real = _collection(), cards.cards_file(), Path.read_text
    before = f.read_bytes()
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError(24, "Too many open files")) if self.name == "cards.json" else real(self, *a, **k))
    assert call(http_, "/api/cards")[0] == 500
    monkeypatch.setattr(Path, "read_text", real)
    assert f.read_bytes() == before and not list(f.parent.glob("cards.json.bak*"))
    c = call(http_, "/api/card/" + cid)[1]
    assert c["note"] == "重要的筆記" and c["psa"]["grade"] == 9


@pytest.mark.parametrize("text", ["", '{"cards": [', "[]", "\x00\x00"])
def test_broken_content_still_rebuilds_and_keeps_a_copy(root, text):
    _collection()
    cards.cards_file().write_text(text)
    assert len(cards.overview()["cards"]) == 1 and (root.parent / "cards.json.bak").read_text() == text


def test_a_result_that_cannot_be_read_for_a_moment_is_not_remembered_as_missing(root, monkeypatch):
    sid = new_scan()
    store.save(sid, result(sid))
    real, got = Path.read_text, []
    monkeypatch.setattr("tcg_grader.grade.card_merge", lambda results: got.append(len(results)) or {"n": len(results)})
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError(24, "Too many open files")))
    assert cards.merged_for([sid]) == {"n": 0}
    monkeypatch.setattr(Path, "read_text", real)
    assert cards.merged_for([sid]) == {"n": 1} and got == [0, 1]


# ---------------------------------------------------------------- 8：傳到一半的檔案、沒讀完的內容

def test_a_reset_upload_leaves_nothing(http_, monkeypatch):
    monkeypatch.setattr(phone_server.Handler, "timeout", 1)                # macOS 有時不把 reset 交給程式：那就等逾時
    sid = new_scan(False)
    s = socket.create_connection(("127.0.0.1", http_))
    s.sendall(b"POST /api/scan/%s/file/front HTTP/1.1\r\nHost: x\r\nContent-Length: 5000000\r\n\r\n" % sid.encode() + JPG * 20000)
    assert until(lambda: parts(sid), 5)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.close()
    assert until(lambda: not parts(sid), 10) and store.upload(sid, "front") is None


class _Full(io.BytesIO):
    def write(self, data):
        raise OSError(28, "No space left on device")


def test_a_full_disk_answers_500_and_the_rest_of_the_body_is_not_the_next_request(http_, monkeypatch):
    sid = new_scan(False)
    real = open

    def full(path, mode="r", *a, **k):
        if "b" in mode and ".tmp-" in str(path):
            real(path, mode).close()
            return _Full()
        return real(path, mode, *a, **k)
    monkeypatch.setattr(phone_server, "open", full, raising=False)
    s = socket.create_connection(("127.0.0.1", http_))
    body = JPG[:16] + b"GET /api/history HTTP/1.1\r\nHost: x\r\n\r\n" * 3
    s.sendall(b"POST /api/scan/%s/file/front HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % (sid.encode(), len(body)) + body)
    s.settimeout(2)
    got = b""
    try:
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            got += chunk
    except (ConnectionResetError, socket.timeout):                       # 內容讀完了才回答：連線留著等下一個請求
        pass
    s.close()
    assert got.startswith(b"HTTP/1.1 500 ") and got.count(b"HTTP/1.1 ") == 1
    assert not parts(sid)


def test_a_phone_that_is_still_sending_sees_that_the_disk_is_full(http_, monkeypatch):
    sid, real = new_scan(False), open

    def full(path, mode="r", *a, **k):
        return _Full() if "b" in mode and ".tmp-" in str(path) else real(path, mode, *a, **k)
    monkeypatch.setattr(phone_server, "open", full, raising=False)
    c = http.client.HTTPConnection("127.0.0.1", http_, timeout=20)
    c.request("POST", "/api/scan/%s/file/front_sweep" % sid, MOV + bytes(30 << 20))        # 以前傳到一半就斷：BrokenPipeError
    r = c.getresponse()
    assert r.status == 500 and "磁碟滿了" in json.loads(r.read())["error"] and not parts(sid)   # 5xx：app 之後自己再傳
    c.request("GET", "/api/history")                                      # 同一條連線接著用
    assert c.getresponse().status == 200
    c.close()


def test_leftover_temporary_files_and_folders_are_cleaned_at_the_start(root, monkeypatch):
    sid = new_scan()
    store.save(sid, result(sid))
    d, home = root / sid, root.parent
    for name in ("upload/.tmp-1-2", "img/.tmp-1-front_still.jpg", "crop/.tmp-1-corner_front_TL.jpg", "relight/.tmp-front/00.jpg", "relight/back/00.jpg", "result.tmp", ".job.tmp"):
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text("x")
    for name in (".cards-1-1.tmp", ".cards-2-2.tmp", ".calibration-1.tmp", "cards.json", "cards.json.bak"):
        (home / name).write_text("x")
    phone_server.recover()
    assert sorted(str(f.relative_to(home)) for f in home.rglob("*") if f.is_file()) == sorted(
        ["cards.json", "cards.json.bak"] + ["scans/%s/%s" % (sid, n) for n in ("result.json", "upload/front.jpg", "relight/back/00.jpg")])
    assert not (d / "relight" / ".tmp-front").exists()


def test_two_uploads_to_one_slot_leave_exactly_one_whole_file(http_, monkeypatch):
    real = os.replace

    def slow(a, b):
        time.sleep(0.2)
        real(a, b)
    monkeypatch.setattr(store.os, "replace", slow)
    for bodies in ((JPG, HEIC), (JPG, JPG + b"2"), (MOV, HEIC)):
        slot = "front_sweep" if MOV in bodies else "front"
        sid, codes = new_scan(False), []
        ts = [threading.Thread(target=lambda b=b: codes.append(call(http_, "/api/scan/%s/file/%s" % (sid, slot), b)[0])) for b in bodies]
        [t.start() for t in ts], [t.join() for t in ts]
        files = list((store.ROOT / sid / "upload").iterdir())
        assert codes == [200, 200] and len(files) == 1 and files[0].read_bytes() in bodies, (codes, files)


# ---------------------------------------------------------------- 5：壞掉的 result.json

@pytest.mark.parametrize("text", ["", '{"id": "x", "faces": {', "[1]", "\x00" * 50])
def test_one_broken_result_hurts_nobody_and_can_be_computed_again(root, http_, monkeypatch, text):
    good, bad, later = "20260101-000001-aaaa", "20260101-000002-bbbb", "20260101-000003-cccc"
    for sid in (good, bad, later):
        (root / sid / "upload").mkdir(parents=True)
        (root / sid / "upload" / "front.jpg").write_bytes(JPG)
        store.save(sid, result(sid))
    (root / bad / "result.json").write_text(text)
    assert scan.previous(later) == []                                    # 別筆算完要找上一次：不會被它害到
    code, a = call(http_, "/api/history")
    assert code == 200 and {s["id"]: s["status"] for s in a["scans"]} == {good: "done", bad: "pending", later: "done"}
    assert call(http_, "/api/cards")[0] == 200
    code, st = call(http_, "/api/scan/" + bad)
    assert code == 200 and st["state"] == "lost" and st["phase"] == "lost" and "壞了" in st["error"]      # app 看到 lost 會自己請它再算一次
    assert (root / bad / "result.json.broken").read_text() == text       # 留著，不刪
    monkeypatch.setattr(scan, "analyse_face", lambda *a, **k: {"ok": False, "candidates": [], "error": "x"})
    monkeypatch.setattr(phone_server, "relight_later", lambda sid: None)
    threading.Thread(target=phone_server.worker, daemon=True).start()
    assert call(http_, "/api/scan/%s/start" % bad, {})[0] == 200
    assert until(lambda: phone_server.JOBS[bad]["state"] == "done") and call(http_, "/api/scan/" + bad)[1]["state"] == "done"


def test_a_result_that_cannot_be_read_is_left_alone(root, monkeypatch):
    sid = new_scan()
    store.save(sid, result(sid))
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError(24, "Too many open files")))
    with pytest.raises(OSError):
        store.load(sid)
    monkeypatch.setattr(Path, "read_text", real)
    assert store.load(sid)["id"] == sid


@pytest.mark.parametrize("text", ['{"status": "done", "faces": null, "verdict": []}', '{"status": "done", "faces": 5}', None])
def test_one_result_that_cannot_be_shown_does_not_break_the_history(root, http_, text):
    good, bad = "20260101-000001-aaaa", "20260101-000002-bbbb"
    for sid in (good, bad):
        (root / sid / "upload").mkdir(parents=True)
        (root / sid / "upload" / "front.jpg").write_bytes(JPG)
        store.save(sid, result(sid))
    f = root / bad / "result.json"
    f.write_text(text) if text else f.chmod(0)
    try:
        code, a = call(http_, "/api/history")
    finally:
        if f.exists():
            f.chmod(0o644)
    assert code == 200 and [s["id"] for s in a["scans"]] == [bad, good] and a["scans"][1]["status"] == "done"
    if text:                                                             # 第 16 輪 Q-039：裡面的種類不對，和壞掉的一樣收起來
        assert (a["scans"][0]["status"], a["scans"][0]["phase"]) == ("pending", "lost") and (root / bad / "result.json.broken").read_text() == text
        return
    assert a["scans"][0]["status"] == "lost" and "讀不到" in a["scans"][0]["headline"] and "phase" not in a["scans"][0]   # 不說可以刪掉
    assert f.exists() and not store.broken(bad)                          # 讀不到的檔案不動


@pytest.mark.parametrize("where", ["upload", "rerun_mark"])
def test_a_scan_deleted_while_the_list_is_built_is_skipped(root, http_, monkeypatch, where):
    keep, gone = new_scan(), new_scan()
    real = getattr(store, where)

    def deleting(sid, *a):
        if sid == gone and (root / gone).exists():
            store.delete(gone)
        return real(sid, *a)
    if where == "rerun_mark":
        store.save(gone, result(gone))                                    # 有結果、正在重算的：讀完結果以後才被刪掉
        phone_server.JOBS[gone] = {"state": "done", "step": "", "error": None, "t0": 0}
        monkeypatch.setattr(cards, "RUNNING", lambda sid: sid == gone)
    monkeypatch.setattr(store, where, deleting)
    code, a = call(http_, "/api/history")
    assert code == 200 and [s["id"] for s in a["scans"]] == [keep]


def test_a_card_does_not_say_a_broken_result_is_still_being_computed(root, http_, monkeypatch):
    monkeypatch.setattr(cards, "RUNNING", lambda sid: (phone_server.JOBS.get(sid) or {}).get("state") in ("queued", "running"))
    a, b = new_scan(), new_scan()
    for sid in (a, b):
        store.save(sid, result(sid, card={"name": "Testmon", "number": "1/9"}))
    cid = next(c["id"] for c in call(http_, "/api/cards")[1]["cards"] if c["scans"] == [a])
    cards.assign(b, {"card": cid})
    (root / b / "result.json").write_text('{"')
    for _ in range(2):                                                    # 第一次收起來，第二次已經沒有 result.json
        page = call(http_, "/api/card/" + cid)[1]
        s = {s["id"]: s for s in page["scan_list"]}
        assert s[a]["status"] == "done" and s[b]["status"] == "lost" and s[b]["broken"] and "壞了" in s[b]["headline"]
        assert any("結果檔壞了" in w for w in page["why"]) and not any("還在算" in w or "被中斷" in w for w in page["why"])
    phone_server.start(b)
    assert {s["id"]: s["status"] for s in call(http_, "/api/card/" + cid)[1]["scan_list"]}[b] == "pending"   # 有人在算了


def test_a_label_grade_is_not_cleared_by_a_result_that_cannot_be_read_for_a_moment(root):
    sid = new_scan()
    store.save(sid, result(sid, slab={"in_slab": True, "grade": 9, "grader": "PSA", "cert": "T1"}, card={"name": "Testmon"}))
    get = lambda: [(c["stage"], (c["psa"] or {}).get("grade")) for c in json.loads(cards.cards_file().read_text())["cards"]]
    cards.overview()
    f = root / sid / "result.json"
    assert get() == [("back", 9)]
    f.chmod(0)
    cards._CACHE.clear()
    try:
        cards.overview()
    finally:
        f.chmod(0o644)
    assert get() == [("back", 9)]
    store.save(sid, result(sid, card={"name": "Testmon"}))                # 真的沒有標籤了：照舊清掉
    cards.overview()
    assert get() == [("scanned", None)]


def test_results_and_the_collection_reach_the_disk_before_the_rename(root, monkeypatch):
    did, sync, move = [], fcntl.fcntl, os.replace
    monkeypatch.setattr(fcntl, "fcntl", lambda fd, cmd, *a: did.append("fsync" if cmd == fcntl.F_FULLFSYNC else cmd) or sync(fd, cmd, *a))   # macOS 的 os.fsync 只到硬碟的快取
    monkeypatch.setattr(os, "replace", lambda a, b: did.append(Path(b).name) or move(a, b))
    sid = new_scan()
    store.save(sid, result(sid))
    cards._write({"version": 1, "next_no": 1, "cards": [], "tray": []})
    assert did == ["fsync", "result.json", "fsync", "cards.json", "fsync", "cards.mirror.json"]
    monkeypatch.setattr(fcntl, "fcntl", lambda *a: (_ for _ in ()).throw(OSError(45, "Operation not supported")))   # 不支援的磁碟：退回 os.fsync
    plain = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: did.append("plain") or plain(fd))
    store.save(sid, result(sid))
    assert did[6:] == ["plain", "result.json"]


# ---------------------------------------------------------------- 1、2：重開以後接著算；狀態分得清楚

DRIVER = """
import os, sys, time
sys.path.insert(0, %r)
from pathlib import Path
import phone_server as ps
from tcg_grader import scan, store
try:
    from tcg_grader import runlog, compute_lock
    runlog.FOLDER = Path(sys.argv[2]); compute_lock.FILE = Path(sys.argv[2]) / "compute.lock"
except ImportError:
    pass
ps.UPLOADS = store.ROOT.parent / "uploads"
ps._bonjour_name = lambda: None
ps._ifconfig = lambda: ""
ps.relight_later = lambda sid: None
def run(sid, say=None):
    with open(sys.argv[2] + "/ran", "a") as f: f.write(sid + "\\n")
    store.reset(sid)
    time.sleep(0.3)
    if (store.path(sid) / "upload" / "poison").exists(): os._exit(9)
    if (store.path(sid) / "upload" / "native").exists():
        import ctypes; ctypes.string_at(0)
    time.sleep(0.2)
    store.save(sid, {"id": sid, "status": "done", "created": "2026-01-01 00:00:00", "faces": {}, "card": None, "verdict": {"state": "insufficient"}})
    store.clear_rerun(sid)
scan.run = run
if len(sys.argv) > 3: ps.history = lambda: {}["bug"]
ps.serve(int(sys.argv[1]))
"""


def free_port():
    """系統挑的空的埠。以前從 8801 開始找：好幾輪測試同時跑會挑到同一個，傳到別人的伺服器去（第 16 輪）。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Mac:
    """真的開一個伺服器（另一個程序），可以 kill -9 再開。"""

    def __init__(self, tmp):
        self.tmp, self.p = tmp, None
        (tmp / "log").mkdir()
        (tmp / "driver.py").write_text(textwrap.dedent(DRIVER) % str(ROOT))
        self.port = free_port()

    def start(self, *more):
        env = dict(os.environ, TCG_SCANS=str(self.tmp / "out" / "scans"))
        self.p = subprocess.Popen([sys.executable, "-B", str(self.tmp / "driver.py"), str(self.port), str(self.tmp / "log"), *more],
                                  env=env, stdout=subprocess.DEVNULL, stderr=open(self.tmp / "stderr", "a"))
        assert until(self.up, 40), (self.tmp / "stderr").read_text()

    def up(self):
        if self.p.poll() is not None:
            return True
        try:
            return call(self.port, "/static/none")[0] == 404
        except OSError:
            return False

    def kill(self):
        if self.p and self.p.poll() is None:
            self.p.send_signal(signal.SIGKILL)
        self.p and self.p.wait()

    def ran(self):
        f = self.tmp / "log" / "ran"
        return f.read_text().split() if f.exists() else []

    def upload(self, *extra):
        sid = call(self.port, "/api/scan", {})[1]["id"]
        assert call(self.port, "/api/scan/%s/file/front" % sid, JPG)[0] == 200
        for name in extra:
            (self.tmp / "out" / "scans" / sid / "upload" / name).write_text("")
        assert call(self.port, "/api/scan/%s/start" % sid, {})[0] == 200
        return sid


@pytest.fixture
def mac(tmp_path):
    m = Mac(tmp_path)
    yield m
    m.kill()


def left(tmp):
    return [str(f.relative_to(tmp)) for f in (tmp / "out" / "scans").rglob(".*") if f.name != ".failed"]


def test_two_kills_in_the_middle_of_a_batch_lose_nothing(mac, tmp_path):
    mac.start()
    ids = [mac.upload() for _ in range(6)]
    half = socket.create_connection(("127.0.0.1", mac.port))              # 還有一筆傳到一半
    empty = call(mac.port, "/api/scan", {})[1]["id"]
    half.sendall(b"POST /api/scan/%s/file/front HTTP/1.1\r\nHost: x\r\nContent-Length: 5000000\r\n\r\n" % empty.encode() + JPG * 20000)
    assert until(lambda: list((tmp_path / "out" / "scans" / empty / "upload").iterdir()), 5)
    for n in (2, 4):
        assert until(lambda: len(mac.ran()) >= n)
        mac.kill()
        mac.start()
    half.close()
    state = lambda sid: call(mac.port, "/api/scan/" + sid)[1]["state"]
    assert until(lambda: all((tmp_path / "out" / "scans" / s / "result.json").exists() for s in ids), 20), [state(s) for s in ids]
    assert until(lambda: [state(s) for s in ids] == ["done"] * 6, 5) and not left(tmp_path)


def test_a_scan_that_kills_the_server_is_given_up_and_the_others_finish(mac, tmp_path):
    mac.start()
    first = mac.upload("poison")
    try:                                                                  # 排進去以後伺服器隨時會死：剩下的直接放在磁碟上，不經過它
        assert until(lambda: mac.p.poll() is not None)
        mac.start()                                                       # 第二次：還是死
        assert until(lambda: mac.p.poll() is not None)
        mac.start()
        st = call(mac.port, "/api/scan/" + first)[1]
        assert st["state"] == "failed" and "停掉了 2 次" in st["error"] and mac.p.poll() is None
        ok = mac.upload()
        assert until(lambda: call(mac.port, "/api/scan/" + ok)[1]["state"] == "done")
        mac.kill()
        mac.start()                                                       # 之後再開：原因還在，也不會又去算它
        st = call(mac.port, "/api/scan/" + first)[1]
        assert st["state"] == "failed" and "停掉了 2 次" in st["error"] and mac.ran().count(first) == 2 and not [x for x in left(tmp_path) if ".job" in x]
    finally:
        mac.kill()


def test_scans_already_killed_once_wait_behind_the_others(root):
    a, b, c = new_scan(), new_scan(), new_scan()
    store.put_job(a, 1, 1.0), store.put_job(b, 0, 3.0), store.put_job(c, 0, 2.0)
    phone_server.recover()
    assert [phone_server.QUEUE.get_nowait() for _ in range(3)] == [c, b, a]


def test_a_scan_that_was_saved_just_before_the_stop_is_not_computed_again(root):
    a = new_scan()
    store.save(a, result(a))
    store.put_job(a, 1, 1.0)
    phone_server.recover()
    assert phone_server.QUEUE.empty() and phone_server.status(a)["state"] == "done" and store.job(a) is None


def test_only_one_server_takes_over_a_scan_folder(mac, tmp_path):
    mac.start()
    ids = [mac.upload() for _ in range(3)]
    other = Mac.__new__(Mac)
    other.tmp, other.p, other.port = tmp_path, None, free_port()
    try:
        other.start()
        assert other.p.wait(10) == 1 and "同一個掃描資料夾" in (tmp_path / "stderr").read_text()   # 第二個不開：它看不到第一個在排的，會說成沒算完
        assert until(lambda: all(call(mac.port, "/api/scan/" + s)[1]["state"] == "done" for s in ids))
        time.sleep(1)
        assert sorted(mac.ran()) == sorted(ids)                           # 每一筆只算一次
    finally:
        other.kill()


def test_every_waiting_state_can_be_told_apart_and_the_app_still_understands(root, monkeypatch):
    sid = new_scan()
    seen = {}

    def look(name):
        st = phone_server.status(sid)
        row = phone_server.history()[0]
        seen[name] = (st["state"], st["phase"], row["phase"], row["status"])
    look("uploading")
    phone_server.start(sid)
    look("queued")
    phone_server.JOBS[sid]["state"] = "running"
    look("computing")
    phone_server._fail(sid, "壞了")
    look("failed")
    phone_server.JOBS.clear()                                             # 重開
    look("failed later")
    assert phone_server.status(sid)["error"] == "壞了" == phone_server.history()[0]["error"]
    phone_server.start(sid)
    phone_server.JOBS.clear()
    assert store.failed(sid) is None
    # state（app 讀的）只有它認得的五個字，意思和以前一樣；phase 是多出來的
    assert seen == {"uploading": ("lost", "uploading", "uploading", "pending"), "queued": ("queued", "queued", "queued", "pending"),
                    "computing": ("running", "computing", "computing", "pending"), "failed": ("failed", "failed", "failed", "pending"),
                    "failed later": ("failed", "failed", "failed", "pending")}


def test_a_scan_that_finishes_while_it_is_being_asked_about_is_not_called_lost(root):
    sid = new_scan()

    class Finishing(dict):
        asked = 0

        def __getitem__(self, k):
            if k == "state":
                self.asked += 1
                return "running" if self.asked < 2 else "done"
            return dict.__getitem__(self, k)
    phone_server.JOBS[sid] = Finishing(state="running", step="", error=None, t0=time.time())
    assert phone_server.status(sid)["state"] == "running"                 # 以前回 lost，app 就會請它整筆再算一次


def test_a_scan_that_finishes_while_the_history_is_built_is_not_called_uploading(root, monkeypatch):
    sid, real = new_scan(), phone_server._phase
    phone_server.JOBS[sid] = {"state": "running", "step": "", "error": None, "t0": time.time()}

    def finish(s):
        store.save(sid, result(sid))
        phone_server.JOBS[sid]["state"] = "done"
        return real(s)
    monkeypatch.setattr(phone_server, "_phase", finish)
    row = phone_server.history()[0]
    assert row["status"] == "done" and "phase" not in row


@pytest.mark.skipif(not __import__("shutil").which("node"), reason="沒有 node")
def test_the_pages_read_the_phase():
    from test_web import run_async
    stubs = """
let app = {kids: []};
const put = (el, ...k) => { el.kids = k.flat(9).filter((x) => x != null && x !== false); };
const here = () => 'history', nativeReady = () => {}, numText = (t) => t, backBtn = () => null, FACE = {front: '正面'};
const p2 = (n) => String(n).padStart(2, '0');
const sid = (ms) => { const d = new Date(Date.now() - ms); return d.getFullYear() + p2(d.getMonth() + 1) + p2(d.getDate()) + '-' + p2(d.getHours()) + p2(d.getMinutes()) + p2(d.getSeconds()) + '-ab12'; };
let row = null;
const api = async (u) => (u === '/api/history' ? {scans: [row]} : null);
const page = async (phase, error) => { row = {id: sid(3600000), created: '2099-01-01 00:00:00', status: 'pending', faces: ['front'], phase, error}; await historyPage();
  const more = find(app, (n) => n.tag === 'button' && /更多/.test(n.attrs['aria-label'] || ''))[0]; const before = txt(app); more.attrs.onclick(); return [before, txt(app)]; };
"""
    q, c, f, u = run_async(["historyPage", "?arriving"], "return [await page('queued'), await page('computing'), await page('failed', '磁碟滿了'), await page('uploading')];", stubs)
    for shown, more in (q, c):
        assert "刪掉" not in shown and "刪除這一筆" not in more and "算完才能刪" in more
    assert "排隊" in q[0] and "正在算" in c[0] and "磁碟滿了" in f[0] and "重新計算" in f[0] and "刪除這一筆" in f[1]
    assert "點「更多」可以刪掉" in u[0]
    js = (ROOT / "tcg_grader" / "web" / "app.js").read_text("utf-8")
    assert "(!st.phase || st.phase === 'uploading') && arriving(id)" in js      # 真的丟了的不說「還在上傳」


# ---------------------------------------------------------------- 7：紀錄檔

def test_the_log_has_the_traceback_and_no_address(mac, tmp_path):
    mac.start("bug")
    code, a = call(mac.port, "/api/history")
    assert code == 500 and "KeyError" in a["error"]
    for how in ("reset", "half"):
        s = socket.create_connection(("127.0.0.1", mac.port))
        s.sendall(b"GET /api/his" if how == "half" else b"")
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()
    time.sleep(0.3)
    text = (tmp_path / "log" / "phone_server.log").read_text("utf-8")
    assert "Traceback" in text and "KeyError: 'bug'" in text and "GET /api/history" in text
    assert re.search(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", text, re.M)
    assert "127.0.0.1" not in text + (tmp_path / "stderr").read_text()


def test_a_native_crash_leaves_a_trace(mac, tmp_path):
    mac.start()
    mac.upload("native")
    assert until(lambda: mac.p.poll() is not None)
    text = (tmp_path / "log" / "phone_server.crash.log").read_text("utf-8", "replace")
    assert "Fatal Python error" in text and "_compute" in text


def test_the_log_is_limited_and_the_grading_service_writes_no_messages(tmp_path, monkeypatch):
    from tcg_grader import runlog
    handlers = list(runlog.log.handlers)
    monkeypatch.setattr(runlog, "FOLDER", tmp_path)
    monkeypatch.setattr(runlog, "MAX_BYTES", 2000)
    try:
        runlog.start("x", messages=False)
        for _ in range(100):
            try:
                raise RuntimeError("cert 123456789")
            except RuntimeError as e:
                grade_service.complain(e)
        files = sorted(f.name for f in tmp_path.iterdir())
        assert files == ["x.crash.log", "x.log", "x.log.1", "x.log.2"] and all(f.stat().st_size < 4000 for f in tmp_path.iterdir())
        text = (tmp_path / "x.log").read_text() + (tmp_path / "x.log.1").read_text()
        assert "RuntimeError" in text and "test_stability.py" in text and "123456789" not in text.replace('raise RuntimeError("cert 123456789")', "")
    finally:
        __import__("faulthandler").disable()
        runlog.log.handlers[:] = handlers


# ---------------------------------------------------------------- 10：兩個服務不同時算；照片的大小

@pytest.fixture
def grader(monkeypatch, tmp_path):
    monkeypatch.setattr(grade_service, "HEAVY_LOCK", tmp_path / "heavy.lock")
    monkeypatch.setattr(grade_service, "COUNTS", {"quick": Counter(), "full": Counter()})
    monkeypatch.setattr(service, "quick", lambda data, card=None: {"found": True, "holder": None, "why": None})
    monkeypatch.setattr(service, "full", lambda photos, card=None: {"holder": None, "faces": {"front": None}})
    try:
        from tcg_grader import compute_lock
        monkeypatch.setattr(compute_lock, "FILE", tmp_path / "compute.lock")
    except ImportError:
        pass


def _grade(kind):
    try:
        grade_service.answer(kind, [b"1"], None)
        return 200
    except grade_service.Refuse as e:
        return e.code, e.body


def test_the_grading_service_says_busy_while_a_phone_scan_computes(root, grader):
    assert _grade("quick") == _grade("full") == 200
    with phone_server.HEAVY:
        assert _grade("quick") == _grade("full") == (503, {"error": "busy", "retry_after": 5})
    assert _grade("quick") == _grade("full") == 200


def test_a_phone_scan_waits_for_the_one_grading_job_and_not_for_the_build_lock(root, grader, monkeypatch):
    import fcntl
    build = open(grade_service.HEAVY_LOCK, "w")
    fcntl.flock(build, fcntl.LOCK_EX)                                     # 開發的長工作拿著：手機的掃描不等它
    said, go, both = threading.Event(), threading.Event(), []

    def quick(data, card=None):
        said.set()
        go.wait(10)
        both.append("grader done")
    monkeypatch.setattr(service, "quick", quick)
    monkeypatch.setattr(scan, "run", lambda sid, say=None: both.append("scan") or fake_run(sid))
    threading.Thread(target=_grade, args=("quick",), daemon=True).start()
    assert said.wait(5)
    threading.Thread(target=phone_server.worker, daemon=True).start()
    sid = new_scan()
    phone_server.start(sid)
    time.sleep(0.5)
    assert both == []
    go.set()
    assert until(lambda: phone_server.JOBS[sid]["state"] == "done", 5) and both == ["grader done", "scan"]
    build.close()


def test_a_button_gives_up_on_a_long_grading_job(root, grader):
    grade_service.COMPUTE.acquire()
    try:
        t = time.time()
        assert phone_server._heavy(timeout=0.5) is False and time.time() - t < 3
    finally:
        grade_service.COMPUTE.release()
    assert phone_server._heavy(timeout=0.5) is True
    phone_server.HEAVY.release()


def test_a_button_gets_its_turn_between_back_to_back_grading_jobs(root, grader):
    stop, jobs = threading.Event(), []

    def busy():
        while not stop.is_set():
            with grade_service.COMPUTE:
                time.sleep(0.085)
            jobs.append(1)
            time.sleep(0.015)                                             # 下一件很快就來
    t = threading.Thread(target=busy)
    t.start()
    waited = []
    try:
        for _ in range(12):
            n = len(jobs)
            assert phone_server._heavy(timeout=30)
            waited.append(len(jobs) - n)
            phone_server.HEAVY.release()
            time.sleep(0.05)
    finally:
        stop.set()
        t.join()
    assert sum(waited) <= 30, waited                                      # 每次大約等一件；以前每 0.1 秒才看一次，中間空的那一下常常錯過


def test_a_photo_above_60_megapixels_is_refused_with_a_reason(http_):
    def png(w, h):
        b = io.BytesIO()
        Image.new("1", (w, h)).save(b, "PNG")
        return b.getvalue()
    sid = new_scan(False)
    for slot in ("front", "back_sweep"):
        for size in ((10000, 6001), (20000, 20000)):
            code, a = call(http_, "/api/scan/%s/file/%s" % (sid, slot), png(*size))
            assert code == 413 and "6000 萬畫素" in a["error"] and a["advice"]
    assert not list((store.ROOT / sid / "upload").iterdir())
    assert call(http_, "/api/scan/%s/file/front" % sid, png(8064, 6048))[0] == 200        # iPhone 的 4800 萬


# ---------------------------------------------------------------- 11：錯誤碼

@pytest.mark.parametrize("bug", [KeyError("faces"), ValueError("bad shape"), IndexError("x")])
def test_a_bug_is_500_and_only_a_missing_scan_is_404(root, http_, monkeypatch, bug):
    sid = new_scan()
    store.save(sid, result(sid))
    monkeypatch.setattr(store, "rerun_mark", lambda s: (_ for _ in ()).throw(bug))
    code, a = call(http_, "/api/scan/" + sid)
    assert code == 500 and type(bug).__name__ in a["error"]
    assert call(http_, "/api/scan/20260101-000000-abcd")[0] == 404
    assert call(http_, "/api/scan/20260101-000000-abcd/file/front", JPG)[0] == 404


def test_wrong_input_is_still_400_and_missing_things_404(root, http_):
    sid = new_scan()
    d = {"ok": True, "located": True, "candidates": [], "geom": {"Hinv": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "edge_curve": {}}}
    store.save(sid, result(sid, faces={"front": d}))
    at = "/api/scan/%s/" % sid
    for path, body, want in (("adjust", {"face": "front", "corners": [[90, 90]] * 4, "lines": {"left": 1}}, 400), ("label", {"face": "front", "id": "zz", "value": "not"}, 404),
                             ("label", {"face": "front", "id": "corner:TL", "value": "print"}, 400), ("compare", {}, 400), ("assign", {}, 400),
                             ("file/meta", None, 400), ("cleaned", {"face": "front"}, 404)):
        assert call(http_, at + path, b"[" if body is None else body)[0] == want, path
    assert call(http_, "/api/card/c999")[0] == call(http_, "/api/nothing")[0] == 404


def test_a_verdict_that_cannot_be_redone_shows_the_saved_one(root, monkeypatch):
    monkeypatch.setattr(cards, "seen_again", lambda sid: {"front": ["a"]})
    monkeypatch.setattr(phone_server.grade, "verdict", lambda r: (_ for _ in ()).throw(KeyError("x")))
    r = {"verdict": {"state": "ok"}}
    assert phone_server.with_card("x", r) == r


# ---------------------------------------------------------------- 13、9、12：同時按、慢的 ffprobe、AI

def test_twenty_starts_at_once_compute_once(root, http_, monkeypatch):
    sid, real = new_scan(), store.upload
    monkeypatch.setattr(store, "upload", lambda *a: time.sleep(0.05) or real(*a))
    ts = [threading.Thread(target=call, args=(http_, "/api/scan/%s/start" % sid, {})) for _ in range(20)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert phone_server.QUEUE.qsize() == 1


def test_a_slow_probe_does_not_hold_the_upload_reply(http_, tmp_path, monkeypatch):
    slow = tmp_path / "ffprobe"
    slow.write_text("#!/bin/sh\nexec sleep 25\n")
    slow.chmod(0o755)
    monkeypatch.setattr(scan, "FFPROBE", str(slow))
    sid, t = new_scan(False), time.time()
    code, a = call(http_, "/api/scan/%s/file/front_sweep" % sid, MOV)
    assert code == 200 and a["info"] == [] and time.time() - t < 12                       # 手機 20 秒就放棄、整段重傳
    assert store.upload(sid, "front_sweep").read_bytes() == MOV


@pytest.mark.parametrize("provider, free", [("claude", True), ("ollama", False)])
def test_the_compute_lock_is_free_while_the_ai_answers(root, http_, monkeypatch, provider, free):
    sid, got = new_scan(), []
    store.save(sid, result(sid, faces={"front": {"ok": True, "candidates": [{"id": "a", "score": 5}]}}))
    monkeypatch.setattr(aijudge, "available", lambda: {"ok": True, "provider": provider, "model": "m", "reason": ""})
    monkeypatch.setattr(scan, "_open", lambda p: ("rgb", None))
    monkeypatch.setattr(card, "locate", lambda *a: "loc")
    monkeypatch.setattr(aijudge, "build_views", lambda rgb, loc, c: {"crops": [], "rgb": rgb})

    def judge(*a, **k):
        got.append(phone_server.HEAVY.acquire(timeout=0.3))
        if got[-1]:
            phone_server.HEAVY.release()
        return {"verdicts": [], "error": None}
    monkeypatch.setattr(aijudge, "judge", judge)
    code, a = call(http_, "/api/scan/%s/ai" % sid, {"face": "front"})
    assert code == 200 and "front" in a["result"]["ai"] and got == [free]


@pytest.fixture
def ai(root, monkeypatch):
    monkeypatch.setattr(aijudge, "available", lambda: {"ok": True, "provider": "claude", "model": "m", "reason": ""})
    monkeypatch.setattr(scan, "_open", lambda p: ("rgb", None))
    monkeypatch.setattr(card, "locate", lambda *a: "loc")
    monkeypatch.setattr(aijudge, "build_views", lambda rgb, loc, c: {"crops": []})
    monkeypatch.setattr(aijudge, "judge", lambda a, b, cands, face, **k: {"verdicts": [{"id": c["id"], "reason": "x=%d" % c["x_mm"]} for c in cands], "error": None})
    sid = new_scan()
    put = lambda x: store.save(sid, result(sid, faces={"front": {"ok": True, "candidates": [{"id": "front-1", "x_mm": x, "y_mm": 5, "w_mm": 1, "h_mm": 1, "score": 4}]}}))
    put(5)
    return sid, put


@pytest.mark.parametrize("x, code", [(50, 400), (5, 200)])
def test_an_ai_answer_is_not_put_on_a_newer_result(ai, http_, monkeypatch, x, code):
    sid, put = ai
    real = aijudge.judge

    def judge(*a, **k):
        put(x)                                                            # 等回答的時候重新計算好了：編號一樣，位置可能不一樣
        return real(*a, **k)
    monkeypatch.setattr(aijudge, "judge", judge)
    got, a = call(http_, "/api/scan/%s/ai" % sid, {"face": "front"})
    assert got == code and bool(store.load(sid)["ai"]) == (code == 200)
    assert code == 200 or "再按一次" in a["error"]


def test_the_ai_looks_at_the_result_that_is_there_when_its_turn_comes(ai, http_):
    sid, put = ai
    box = []
    with phone_server.HEAVY:                                              # 掃描正在算
        t = threading.Thread(target=lambda: box.append(call(http_, "/api/scan/%s/ai" % sid, {"face": "front"})))
        t.start()
        assert until(lambda: phone_server.WANT[0] == 1)
        put(50)
    t.join()
    assert box[0][0] == 200 and store.load(sid)["ai"]["front"]["verdicts"] == [{"id": "front-1", "reason": "x=50"}]


def test_ai_pictures_that_cannot_be_cut_give_a_reason(ai, http_, monkeypatch):
    sid, _ = ai
    monkeypatch.setattr(aijudge, "build_views", lambda *a: (_ for _ in ()).throw(RuntimeError("cv2")))
    monkeypatch.setattr(aijudge, "judge", lambda *a, **k: pytest.fail("沒有圖就不問"))
    code, a = call(http_, "/api/scan/%s/ai" % sid, {"face": "front"})
    out = a["result"]["ai"]["front"]
    assert code == 200 and "RuntimeError）" in out["error"] and "cv2" not in out["error"] and out["verdicts"] == [] and out["provider"] == "claude" and out["usage"]["est_cost_usd"] == 0
    assert phone_server.HEAVY.acquire(timeout=1) and phone_server.HEAVY.release() is None


def test_nobody_is_told_to_run_a_phone_server_on_the_grading_port():
    for f in (ROOT / "README.md", ROOT / "phone_server.py"):
        assert "PORT=8791" not in f.read_text("utf-8")
