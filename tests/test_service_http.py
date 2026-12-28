"""評分服務的 HTTP 入口（grade_service.py）：狀態碼、上限、忙的時候、鎖、什麼都不洩漏。判斷本身在 test_service.py，這裡大多換成假的。"""
import fcntl
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

import grade_service
from tcg_grader import service

ROOT = Path(__file__).parent.parent
CERT = "123456789"
B = "xXbOuNdArYXx"


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setattr(grade_service, "HEAVY_LOCK", tmp_path / "heavy.lock")
    monkeypatch.setattr(grade_service, "COUNTS", {"quick": Counter(), "full": Counter()})
    monkeypatch.setattr(service, "quick", lambda data, card=None: {"found": True, "holder": "unknown", "why": None, "got": len(data), "card": card})
    monkeypatch.setattr(service, "full", lambda photos, card=None: {"holder": "unknown", "faces": {"front": {"photo": 0}, "back": None}, "got": [len(p) for p in photos], "card": card})
    httpd = grade_service.Server(("127.0.0.1", 0), grade_service.Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    yield httpd.server_port
    httpd.shutdown()
    httpd.server_close()


def form(*fields, end=b"--"):
    """fields = [(名字, bytes, 額外的標頭)]。"""
    out = b""
    for f in fields:
        name, data, extra = (f + (b"",))[:3]
        out += b"--%s\r\nContent-Disposition: form-data; name=\"%s\"%s\r\n\r\n%s\r\n" % (B.encode(), name.encode(), extra, data)
    return out + b"--" + B.encode() + end + b"\r\n"


def call(port, path, body=None, ctype="multipart/form-data; boundary=" + B, method=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method or ("GET" if body is None else "POST"), path, body, {"Content-Type": ctype} if body is not None else {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, json.loads(data), r.headers


def test_health(server):
    code, a, _ = call(server, "/v1/health")
    assert code == 200 and a == {"api": 1, "grader_commit": service.COMMIT, "busy": False, "counts": {"quick": {}, "full": {}}}


def test_multipart_is_read_by_field_name_only(server):
    data = b"\x00\r\n\xff--\r\n--xX\r\n"                                                  # 內容裡有換行和像分隔線的東西
    tricky = b'; filename="name=card; a.gif"\r\nContent-Type: application/json'
    code, a, h = call(server, "/v1/quick", form(("photo", data, tricky), ("card", b'{"number": "150"}'), ("other", b"?")))
    assert code == 200 and a["got"] == len(data) and a["card"] == {"number": "150"} and h["Content-Type"].startswith("application/json")
    code, a, _ = call(server, "/v1/full", form(("photo", b"1"), ("photo", b"22")), 'multipart/form-data; charset=x; boundary="%s"' % B)
    assert code == 200 and a["got"] == [1, 2] and a["card"] is None


@pytest.mark.parametrize("path, body, word", [
    ("/v1/quick", form(), "bad_photo_count"), ("/v1/quick", form(("photo", b"1"), ("photo", b"2")), "bad_photo_count"), ("/v1/full", form(("card", b"{}")), "bad_photo_count"),
    ("/v1/full", form(*[("photo", b"1")] * 25), "bad_photo_count"), ("/v1/quick", form(("photo", b"1"), ("card", b"{no")), "bad_card"),
    ("/v1/quick", form(("photo", b"1"), ("card", b"[1]")), "bad_card"), ("/v1/full", form(("photo", b"1"), ("card", b"\xff\xfe")), "bad_card"),
    ("/v1/quick", form(("photo", b"1"), end=b""), "bad_multipart"), ("/v1/quick", b"", "bad_multipart"), ("/v1/quick", b"hello", "bad_multipart"),
])
def test_wrong_requests_answer_400(server, path, body, word):
    code, a, _ = call(server, path, body)
    assert code == 400 and set(a) == {"error", "detail"} and a["error"] == word


def test_other_wrong_requests(server):
    assert call(server, "/v1/quick", b"{}", "application/json")[:2] == (400, {"error": "bad_multipart", "detail": "the body must be multipart/form-data"})
    assert call(server, "/v1/full", form(*[("photo", b"1")] * 24))[0] == 200
    for path, body in (("/", None), ("/v1/quick", None), ("/v1/nothing", form(("photo", b"1"))), ("/v1/health/", None)):
        assert call(server, path, body)[:2] == (404, {"error": "not_found"})
    with socket.create_connection(("127.0.0.1", server), 10) as s:                         # 沒有寫長度
        s.sendall(b"POST /v1/quick HTTP/1.1\r\nHost: x\r\n\r\n")
        assert s.recv(100).startswith(b"HTTP/1.1 400 ")


def test_size_limits(server, monkeypatch):
    assert (grade_service.MAX_PHOTO, grade_service.MAX_REQUEST, grade_service.MAX_BODY) == (12 << 20, 64 << 20, 80 << 20)
    photo = bytes(12 << 20)
    assert call(server, "/v1/quick", form(("photo", photo)))[0] == 200
    for path in ("/v1/quick", "/v1/full"):
        code, a, _ = call(server, path, form(("photo", photo + b"1")))
        assert (code, a["error"]) == (413, "too_large")
    code, a, _ = call(server, "/v1/full", form(*[("photo", photo)] * 6))                   # 每張都可以，加起來 72 MB
    assert (code, a["error"]) == (413, "too_large")


def test_body_above_80_mb_is_cut_without_an_answer(server):
    with socket.create_connection(("127.0.0.1", server), 10) as s:
        s.sendall(b"POST /v1/full HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % ((80 << 20) + 1))
        assert s.recv(100) == b""
    assert call(server, "/v1/health")[0] == 200


def test_413_comes_after_the_whole_body(server, monkeypatch):
    monkeypatch.setattr(grade_service, "MAX_PHOTO", 10)
    body = form(("photo", b"x" * 100))
    with socket.create_connection(("127.0.0.1", server), 10) as s:
        s.sendall(b"POST /v1/quick HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary=%s\r\nContent-Length: %d\r\n\r\n" % (B.encode(), len(body)) + body[:-5])
        s.settimeout(0.3)
        with pytest.raises(socket.timeout):
            s.recv(1)
        s.sendall(body[-5:])
        s.settimeout(10)
        assert s.recv(100).startswith(b"HTTP/1.1 413 ")


def test_undecodable_answers_415_in_quick(server, monkeypatch):
    def bad(data, card=None):
        raise service.Undecodable
    monkeypatch.setattr(service, "quick", bad)
    code, a, _ = call(server, "/v1/quick", form(("photo", b"no")))
    assert (code, a["error"]) == (415, "undecodable") and set(a) == {"error", "detail"}
    assert call(server, "/v1/health")[1]["counts"]["quick"] == {"calls": 1, "undecodable": 1}


def test_one_job_at_a_time_and_health_keeps_answering(server, monkeypatch):
    started, go = threading.Event(), threading.Event()

    def slow(data, card=None):
        started.set()
        assert go.wait(20)
        return {"found": False, "holder": None, "why": "no_card"}

    monkeypatch.setattr(service, "quick", slow)
    first = []
    t = threading.Thread(target=lambda: first.append(call(server, "/v1/quick", form(("photo", b"1")))))
    t.start()
    assert started.wait(20)
    assert call(server, "/v1/health")[1]["busy"] is True
    for path in ("/v1/quick", "/v1/full"):
        code, a, h = call(server, path, form(("photo", b"1")))
        assert code == 503 and a == {"error": "busy", "retry_after": 5} and h["Retry-After"] == "5"
    go.set()
    t.join(20)
    assert first[0][0] == 200
    a = call(server, "/v1/health")[1]
    assert a["busy"] is False and a["counts"] == {"quick": {"calls": 2, "busy": 1, "no_card": 1}, "full": {"calls": 1, "busy": 1}}


def test_full_uses_the_machine_lock_and_quick_does_not(server):
    path = grade_service.HEAVY_LOCK
    holder = subprocess.Popen(["/usr/bin/lockf", "-k", str(path), "sleep", "30"])         # 命令列的工具拿著
    try:
        until = time.time() + 10
        while time.time() < until:
            code, a, h = call(server, "/v1/full", form(("photo", b"1")))
            if code == 503:
                break
            time.sleep(0.1)
        assert code == 503 and a == {"error": "busy", "retry_after": 60} and h["Retry-After"] == "60"
        assert call(server, "/v1/quick", form(("photo", b"1")))[0] == 200
    finally:
        holder.kill()
        holder.wait()
    until = time.time() + 10
    while call(server, "/v1/full", form(("photo", b"1")))[0] != 200:                       # sleep 還抓著一下子
        assert time.time() < until + 25
        time.sleep(0.2)
    assert path.exists()


def test_the_machine_lock_is_held_only_during_the_job(server, monkeypatch):
    seen = []

    def held(photos, card=None):
        with open(grade_service.HEAVY_LOCK) as f:
            with pytest.raises(BlockingIOError):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen.append(1)
        raise ValueError("boom")

    monkeypatch.setattr(service, "full", held)
    assert call(server, "/v1/full", form(("photo", b"1")))[0] == 500 and seen
    with open(grade_service.HEAVY_LOCK) as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)                                      # 算壞了也放開
    assert not grade_service.JOB.locked()


@pytest.mark.parametrize("method, path", [("PUT", "/v1/quick"), ("DELETE", "/v1/full"), ("PATCH", "/v1/quick"), ("OPTIONS", "/v1/full"), ("PUT", "/nowhere")])
def test_an_unknown_method_is_the_callers_mistake_and_json(server, method, path):
    code, a, h = call(server, path, b"", method=method)
    assert (code, a) == (405, {"error": "method_not_allowed"}) and h["Content-Type"].startswith("application/json")


def test_head_has_no_body(server):
    c = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
    c.request("HEAD", "/v1/health")
    r = c.getresponse()
    assert (r.status, r.read()) == (405, b"")
    c.close()


def test_a_client_that_stops_halfway_is_dropped(server, monkeypatch):
    assert 0 < grade_service.Handler.timeout <= 120
    monkeypatch.setattr(grade_service.Handler, "timeout", 0.3)
    s = socket.create_connection(("127.0.0.1", server), 10)
    s.sendall(b"POST /v1/quick HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary=x\r\nContent-Length: 1000\r\n\r\nabc")
    s.settimeout(5)
    while s.recv(4096):                                                                     # 對方關掉連線：讀到空的
        pass
    s.close()
    assert call(server, "/v1/health")[0] == 200


OWN = "import sys; sys.path.insert(0, %r); from pathlib import Path; from tcg_grader import compute_lock, runlog; runlog.FOLDER = Path(%r); compute_lock.FILE = runlog.FOLDER / 'compute.lock'; "


def own(tmp_path):
    """真的程式開在另一個程序時的第一行：紀錄檔和計算鎖放暫存資料夾，不碰這份程式的 out/（那裡可能有正在跑的伺服器）。"""
    return OWN % (str(ROOT), str(tmp_path))


def test_the_start_sets_everything_before_it_listens(tmp_path):
    """main() 真的跑一次（只有監聽那一步換掉）：離線、一條執行緒、預設的埠、真的版本。"""
    code = """if 1:
        import sys, os, runpy, socketserver, json; sys.path.insert(0, %r); sys.argv = ["grade_service.py"]
        import http.server, cv2; threads = []; cv2.setNumThreads = threads.append                 # macOS 的 getNumThreads 不會跟著變：記下有沒有設
        from tcg_grader import reference; reference.ONLINE = True
        def bind(self, at, handler): self.at = at; self.server_port = at[1]
        def serve(self):
            from tcg_grader import service
            print(json.dumps([self.at, reference.ONLINE, threads, [os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")], service.COMMIT]))
        http.server.ThreadingHTTPServer.__init__ = bind; http.server.ThreadingHTTPServer.serve_forever = serve
        runpy.run_path(%r, run_name="__main__")
    """ % (str(ROOT), str(ROOT / "grade_service.py"))
    code = own(tmp_path) + "\n" + code
    env = {k: v for k, v in os.environ.items() if not k.endswith("_THREADS")}
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True, env=env).stdout.splitlines()
    at, online, threads, limits, commit = json.loads(out[-1])
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert at == ["127.0.0.1", 8791] and online is False and threads == [1] and limits == ["1"] * 3 and commit == (head or "unknown")


def test_it_says_so_at_the_start_when_the_lock_has_nowhere_to_be(monkeypatch, tmp_path):
    monkeypatch.setattr(grade_service, "HEAVY_LOCK", tmp_path / "no" / "heavy.lock")
    monkeypatch.setattr(sys, "argv", ["grade_service.py", "--port", "0"])
    with pytest.raises(SystemExit) as e:
        grade_service.main()
    assert e.value.code == "error: out/build is missing"


def test_a_crash_answers_500_and_leaks_nothing(server, monkeypatch, capfd):
    def crash(data, card=None):
        raise RuntimeError("label " + CERT + " " + str(card))
    monkeypatch.setattr(service, "quick", crash)
    code, a, h = call(server, "/v1/quick", form(("photo", CERT.encode()), ("card", b'{"name": "secret"}')))
    assert (code, a) == (500, {"error": "internal"})
    health = call(server, "/v1/health")[1]
    assert health["counts"]["quick"] == {"calls": 1, "internal": 1} and health["busy"] is False
    out = capfd.readouterr()
    assert out.out == "" and out.err == "error: RuntimeError\n"
    assert CERT not in json.dumps(health) and "Python" not in str(h)


def test_client_that_hangs_up_leaves_one_line(server, monkeypatch, capfd):
    done = threading.Event()

    def answer(data, card=None):
        done.wait(5)
        return {"found": True, "holder": "unknown", "why": None, "big": "x" * (8 << 20)}

    monkeypatch.setattr(service, "quick", answer)
    body = form(("photo", b"1"))
    s = socket.create_connection(("127.0.0.1", server), 10)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\0\0\0\0\0\0\0")
    s.sendall(b"POST /v1/quick HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary=%s\r\nContent-Length: %d\r\n\r\n" % (B.encode(), len(body)) + body)
    time.sleep(0.3)
    s.close()
    done.set()
    until = time.time() + 10
    err = ""
    while not err and time.time() < until:
        time.sleep(0.1)
        err += capfd.readouterr().err
    assert re.fullmatch(r"error: (BrokenPipeError|ConnectionResetError)\n", err)
    assert call(server, "/v1/health")[0] == 200


def test_counts_hold_outcomes_only(server, monkeypatch):
    monkeypatch.setattr(service, "quick", lambda data, card=None: {"found": True, "holder": "graded", "why": None, "label": {"grade": "10"}})
    call(server, "/v1/quick", form(("photo", CERT.encode())))
    call(server, "/v1/full", form(("photo", b"1")))
    monkeypatch.setattr(service, "full", lambda photos, card=None: {"holder": "unknown", "faces": {"front": None, "back": None}})
    call(server, "/v1/full", form(("photo", b"1")))
    assert call(server, "/v1/health")[1]["counts"] == {"quick": {"calls": 1, "graded": 1}, "full": {"calls": 2, "judged": 1, "no_judgement": 1}}


@pytest.mark.parametrize("nice", ["0", "20"])                                             # 20：zsh 背景的「nice -n 15 … &」，os.nice(15) 在那裡會 PermissionError
def test_the_real_program_listens_on_this_mac_only(nice, tmp_path):
    program = str(ROOT / "grade_service.py")
    code = own(tmp_path) + "import runpy; sys.argv = [%r, '--port', '0']; runpy.run_path(%r, run_name='__main__')" % (program, program)
    p = subprocess.Popen(["/usr/bin/nice", "-n", nice, sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = p.stdout.readline()
        started = re.fullmatch(r"grade service on http://127\.0\.0\.1:(\d+) \((unknown|[0-9a-f]{7,})\)\n", line)
        assert started, (line, p.stderr.read())
        port = int(started.group(1))
        a = call(port, "/v1/health")[1]
        assert "(%s)" % a["grader_commit"] in line
        assert call(port, "/v1/quick", form(("photo", b"not a picture " + CERT.encode())))[:2][0] == 415
        assert os.getpriority(os.PRIO_PROCESS, p.pid) >= 15
        shown = subprocess.run(["/usr/sbin/lsof", "-nP", "-a", "-p", str(p.pid), "-iTCP"], capture_output=True, text=True).stdout.splitlines()[1:]
        assert len([x for x in shown if "LISTEN" in x]) == 1 and all("127.0.0.1:" in x for x in shown)
    finally:
        p.send_signal(signal.SIGTERM)
        out, err = p.communicate(timeout=20)
    assert out == err == ""
    assert {f.name for f in tmp_path.iterdir()} == {"compute.lock", "grade_service.log", "grade_service.crash.log"}   # 寫在這裡，不在這份程式的 out/
    assert subprocess.run([sys.executable, "-B", str(ROOT / "grade_service.py"), "--host", "0.0.0.0"], capture_output=True).returncode == 2
