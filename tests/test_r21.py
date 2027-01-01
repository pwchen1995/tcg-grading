"""第 21 輪：伺服器用 Bonjour 說自己在哪裡，手機自己找（tcg_grader/bonjour.py）。"""
import os
import re
import signal
import subprocess
import sys
import textwrap

import pytest

import phone_server
from tcg_grader import bonjour, store
from test_stability import ROOT, call, free_port, until


@pytest.fixture
def mine(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path / "scans")
    return tmp_path / "mac_id"


def test_the_txt_record_is_length_prefixed_and_leaves_out_an_unknown_host():
    assert bonjour.txt("fake-mac", 8790, "ab12") == b"\x13host=fake-mac.local" b"\x09port=8790" b"\x07id=ab12"
    assert bonjour.txt(None, 8790, "ab12") == b"\x09port=8790" b"\x07id=ab12"


def test_the_id_is_made_once_and_kept(mine):
    first = bonjour.mac_id()
    assert re.fullmatch("[0-9a-f]{32}", first) and mine.read_text().strip() == first
    assert bonjour.mac_id() == first and [f.name for f in mine.parent.iterdir()] == ["mac_id"]
    mine.write_text("")                                 # 空的（磁碟滿了）：重新取一個，不會用空的
    assert re.fullmatch("[0-9a-f]{32}", bonjour.mac_id())


def test_only_the_phone_port_is_advertised(monkeypatch):
    made = []
    monkeypatch.setattr(bonjour.threading, "Thread", lambda **k: made.append(k["args"][:2]) or type("T", (), {"start": lambda self: None})())
    for port in (8791, 8800, 8892):
        bonjour.advertise(port, phone_server.PORT, lambda: "fake-mac")
    assert made == []
    bonjour.advertise(8790, phone_server.PORT, lambda: "fake-mac")
    bonjour.advertise(8892, phone_server.PORT, lambda: "fake-mac", test="a test")
    assert made == [(8790, "TCG Grader"), (8892, "a test")]


class Enough(BaseException):
    pass


def test_a_failing_registration_is_said_once_and_tried_again(monkeypatch):
    said, tries = [], []

    def hold(*a):
        tries.append(a)
        if len(tries) > 3:
            raise Enough
        if len(tries) == 3:
            raise OSError("x")
        return -65570
    monkeypatch.setattr(bonjour, "_hold", hold)
    monkeypatch.setattr(bonjour.time, "sleep", lambda s: None)
    monkeypatch.setattr(bonjour.log, "warning", lambda text, why: said.append(why))
    with pytest.raises(Enough):
        bonjour._keep(8892, "a test", lambda: "fake-mac")
    assert said == [-65570, "OSError"]


def test_it_registers_again_when_the_systems_bonjour_stops(mine, monkeypatch):
    """系統的 Bonjour 停了：連線一直有東西可以讀，每次都是錯誤。要返回讓外面重新登記，不能在原地空轉。"""
    asked, freed = [], []

    class Lib:
        DNSServiceRegister = staticmethod(lambda *a: 0)
        DNSServiceRefSockFD = staticmethod(lambda ref: r)
        DNSServiceRefDeallocate = staticmethod(freed.append)

        @staticmethod
        def DNSServiceProcessResult(ref):
            asked.append(ref)
            if len(asked) > 3:
                raise Enough
            return -65563
    r, w = os.pipe()
    monkeypatch.setattr(bonjour.ctypes, "CDLL", lambda name: Lib)
    try:
        os.write(w, b"x")
        assert bonjour._hold(8892, "a test", lambda: "fake-mac") == -65563
    finally:
        os.close(r)
        os.close(w)
    assert len(asked) == 1 and len(freed) == 1


SERVER = """
import sys
sys.path.insert(0, %r)
from pathlib import Path
import phone_server as ps
from tcg_grader import bonjour, compute_lock, runlog
here = Path(sys.argv[2])
runlog.FOLDER = here; compute_lock.FILE = here / "compute.lock"; ps.UPLOADS = here / "uploads"
names = here / "name"
ps._bonjour_name = lambda: names.read_text()
ps._ifconfig = lambda: ""
bonjour.EVERY = 1
if sys.argv[3] == "broken":
    bonjour.KIND = b"not a type"
    ps.PORT = int(sys.argv[1])                          # 手機的那個埠：serve() 自己登記，登記一定失敗
elif sys.argv[3] != "silent":
    real = bonjour.advertise
    bonjour.advertise = lambda port, phone, host: real(port, phone, host, test=sys.argv[3])
ps.serve(int(sys.argv[1]))
"""


@pytest.fixture
def serve(tmp_path):
    started = []

    def go(name):
        (tmp_path / "name").write_text("fake-test-mac")
        (tmp_path / "server.py").write_text(textwrap.dedent(SERVER) % str(ROOT))
        port = free_port()
        p = subprocess.Popen([sys.executable, "-B", str(tmp_path / "server.py"), str(port), str(tmp_path), name], env=dict(os.environ, TCG_SCANS=str(tmp_path / "scans")),
                             stdout=open(tmp_path / "out.txt", "w"), stderr=subprocess.STDOUT)
        started.append(p)
        assert until(lambda: "沒有密碼" in (tmp_path / "out.txt").read_text() or p.poll() is not None, 40) and p.poll() is None, (tmp_path / "out.txt").read_text()
        return port, p
    yield go
    for p in started:
        p.poll() is None and p.kill()
        p.wait()


@pytest.fixture
def watch(tmp_path):
    """dns-sd 看到的（系統自己的工具，另一個程序）。"""
    started = []

    def go(*args):
        f = tmp_path / ("seen-%d" % len(started))
        started.append(subprocess.Popen(["/usr/bin/dns-sd", *args], stdout=open(f, "w"), stderr=subprocess.STDOUT))
        return lambda: f.read_text()
    yield go
    for p in started:
        p.kill()
        p.wait()


def test_the_phone_can_see_it_and_it_is_gone_after_kill_9(serve, watch):
    name = "TCG Grader test %d" % os.getpid()
    seen = watch("-B", "_tcggrader._tcp")
    port, p = serve(name)
    assert until(lambda: re.search(r"Add .*" + name, seen()), 10), seen()
    record = watch("-L", name, "_tcggrader._tcp")
    assert until(lambda: "host=fake-test-mac.local port=%d id=" % port in record() and ":%d " % port in record(), 10)
    p.send_signal(signal.SIGKILL)
    assert until(lambda: re.search(r"Rmv .*" + name, seen()), 10), seen()


def test_a_renamed_mac_is_advertised_with_its_new_name(serve, watch, tmp_path):
    name = "TCG Grader test renamed %d" % os.getpid()
    serve(name)
    record = watch("-L", name, "_tcggrader._tcp")
    assert until(lambda: "host=fake-test-mac.local" in record(), 10)
    (tmp_path / "name").write_text("fake-test-mac-2")
    assert until(lambda: "host=fake-test-mac-2.local" in record(), 15)


def test_a_server_on_another_port_stays_silent(serve, tmp_path):
    port, _ = serve("silent")
    assert call(port, "/static/none")[0] == 404 and not (tmp_path / "mac_id").exists()


def test_a_refused_registration_does_not_stop_the_server(serve, tmp_path):
    port, _ = serve("broken")
    assert until(lambda: "Bonjour 沒有登記成" in (tmp_path / "phone_server.log").read_text(), 10)
    assert call(port, "/static/none")[0] == 404
