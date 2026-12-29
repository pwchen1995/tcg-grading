"""首頁專案讀的狀態摘要（TCG_HOME_STATUS）：只有狀態、時間、比例；沒有設就不寫。"""
import json
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime

import pytest

import phone_server
from tcg_grader import store
from test_stability import ROOT, Mac, call, fake_run, new_scan, root, until  # noqa: F401（root 是 fixture）

KEYS = {"schema", "updated_at", "progress_at", "as_of", "next_due_at", "health", "stage", "blocker", "action", "worker",
        "done_pct", "error_pct", "pending_pct"}
ALLOWED = {"health": {"ok", "warn", "error", "unknown"},
           "stage": {"idle", "scanning", "stability", "testing", "paused", "unknown"},
           "blocker": {"none", "data", "review", "dependency", "busy", "service", "quality", "schedule", "unknown"},
           "action": {"none", "confirm", "check", "unknown"},
           "worker": {"idle", "busy", "stopped", "unknown"}}
ISO = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")


class Alive:
    def is_alive(self):
        return True


@pytest.fixture
def home(root, tmp_path, monkeypatch):
    f = tmp_path / "home_status.json"
    monkeypatch.setattr(phone_server, "HOME_STATUS", str(f))
    monkeypatch.setattr(phone_server, "_worker", [Alive()])
    monkeypatch.setattr(phone_server, "_last_done", [None])
    return f


def read(f):
    raw = f.read_bytes()
    assert len(raw) <= 8192
    out = json.loads(raw)
    assert set(out) == KEYS and out["schema"] == 1 and out["next_due_at"] is None
    for k, ok in ALLOWED.items():
        assert out[k] in ok, (k, out[k])
    for k in ("updated_at", "progress_at", "as_of"):
        assert out[k] is None or ISO.match(out[k]), (k, out[k])
    assert ISO.match(out["updated_at"])
    for k in ("done_pct", "error_pct", "pending_pct"):
        assert out[k] is None or (isinstance(out[k], (int, float)) and 0 <= out[k] <= 100)
    assert not [v for k, v in out.items() if isinstance(v, str) and k not in ALLOWED and not ISO.match(v)]   # 沒有自由文字
    return out


def test_nothing_is_written_when_the_path_is_not_set(root, tmp_path, monkeypatch):
    monkeypatch.setattr(phone_server, "HOME_STATUS", None)
    fake_run(new_scan())
    phone_server.home_status()
    assert not list(tmp_path.glob("*.json"))


def test_no_scans_means_no_numbers(home):
    phone_server.home_status()
    out = read(home)
    assert (out["done_pct"], out["error_pct"], out["pending_pct"], out["as_of"], out["progress_at"]) == (None,) * 5
    assert (out["health"], out["stage"], out["blocker"], out["action"], out["worker"]) == ("ok", "idle", "none", "none", "idle")


def test_done_failed_and_waiting_share_one_denominator(home):
    a, b, c, d = new_scan(), new_scan(), new_scan(), new_scan()
    fake_run(a)
    fake_run(b)
    store.fail_job(c, "計算失敗（秘密的原因 /Users/someone）")
    phone_server.JOBS[d] = {"state": "running", "step": "", "error": None, "t0": time.time()}
    phone_server.home_status()
    out = read(home)
    assert (out["done_pct"], out["error_pct"], out["pending_pct"]) == (50.0, 25.0, 25.0)
    assert (out["health"], out["stage"], out["blocker"], out["action"], out["worker"]) == ("warn", "scanning", "data", "check", "busy")
    assert "秘密" not in home.read_text() and "someone" not in home.read_text()
    assert out["as_of"] == out["progress_at"] and out["as_of"] is not None
    assert not list(home.parent.glob(".home_status*"))                  # 暫存檔換掉了


def test_an_upload_nobody_started_makes_the_two_rates_unknown(home):
    fake_run(new_scan())
    new_scan()                                                          # 有照片、沒按開始：還在傳，還是放著不管了，分不出來
    phone_server.home_status()
    out = read(home)
    assert out["done_pct"] == 50.0 and out["error_pct"] is None and out["pending_pct"] is None
    assert out["health"] == "ok" and out["action"] == "none"


def test_the_time_of_the_last_result_is_kept_but_never_from_the_future(home):
    home.write_text(json.dumps({"as_of": "2020-05-06T07:08:09+00:00"}))
    phone_server.home_status()                                          # 掃描都刪掉了：上一份記的時間還在
    assert datetime.fromisoformat(read(home)["as_of"]) == datetime.fromisoformat("2020-05-06T07:08:09+00:00")
    home.write_text(json.dumps({"as_of": "2031-05-06T07:08:09+00:00"}))  # 時鐘錯過：比現在晚的不接著用
    phone_server.home_status()
    assert read(home)["as_of"] is None
    home.write_text("不是 JSON")                                         # 上一份壞了：照樣寫得出來
    fake_run(new_scan())
    phone_server.home_status()
    assert abs(datetime.fromisoformat(read(home)["as_of"]).timestamp() - time.time()) < 5


class Dead:
    def is_alive(self):
        return False


def test_a_dead_worker_is_an_error_and_a_stop_is_a_pause(home, monkeypatch):
    phone_server.home_status(stopped=True)
    out = read(home)
    assert (out["health"], out["stage"], out["blocker"], out["action"], out["worker"]) == ("warn", "paused", "service", "none", "stopped")
    monkeypatch.setattr(phone_server, "_worker", [Dead()])
    phone_server.home_status()
    out = read(home)
    assert (out["health"], out["blocker"], out["action"], out["worker"]) == ("error", "service", "check", "stopped")


def test_nothing_is_written_before_the_worker_exists(home, monkeypatch):
    """開機時 recover 會把放棄的掃描標成失敗：那時候還沒有工作執行緒，寫了會變成「故障」。"""
    monkeypatch.setattr(phone_server, "_worker", [])
    sid = new_scan()
    store.put_job(sid, phone_server.MAX_TRIES)
    phone_server.recover()
    assert store.failed(sid) and not home.exists()


def rates(home):
    phone_server.home_status()
    out = read(home)
    return out["done_pct"], out["error_pct"], out["pending_pct"]


def test_every_kind_of_row_is_counted_once(home):
    fake_run(new_scan())
    assert rates(home) == (100.0, 0.0, 0.0)
    lost = new_scan()                                                   # 重新計算清了圖、沒算完就停了
    fake_run(lost)
    store.mark_rerun(lost, "running")
    assert rates(home) == (50.0, 50.0, 0.0)
    broken = new_scan()                                                 # 結果檔壞了
    (store.ROOT / broken / "result.json").write_text("{")
    assert rates(home) == (33.3, 66.7, 0.0)
    queued = new_scan()                                                 # 第一次算，在排隊
    phone_server.JOBS[queued] = {"state": "queued", "step": "", "error": None, "t0": time.time()}
    assert rates(home) == (25.0, 50.0, 25.0)
    again = new_scan()                                                  # 按了重新計算、在排隊：舊的結果完整，只算成 done
    fake_run(again)
    store.mark_rerun(again, "queued")
    phone_server.JOBS[again] = {"state": "queued", "step": "", "error": None, "t0": time.time()}
    assert rates(home) == (40.0, 40.0, 20.0)
    assert read(home)["stage"] == "scanning" and read(home)["worker"] == "idle"


def test_a_result_that_cannot_be_read_right_now_makes_every_rate_unknown(home, monkeypatch):
    fake_run(new_scan())
    bad = new_scan()
    fake_run(bad)
    load = store.load
    monkeypatch.setattr(store, "load", lambda sid: (_ for _ in ()).throw(OSError(24, "Too many open files")) if sid == bad else load(sid))
    assert rates(home) == (None, None, None)                            # 那一筆可能其實是好的：不能說成失敗
    out = read(home)
    assert (out["health"], out["action"]) == ("ok", "none")


def test_the_worker_writes_at_the_start_at_the_end_and_on_failure(home, monkeypatch):
    seen = []

    def run(sid, say=None):
        assert until(lambda: home.exists() and read(home)["worker"] == "busy")      # 背景寫的（第 16 輪 Q-042）
        seen.append(read(home))
        if (store.ROOT / sid / "upload" / "bad").exists():
            raise RuntimeError("boom")
        fake_run(sid)
    monkeypatch.setattr(phone_server.scan, "run", run)
    monkeypatch.setattr(phone_server, "relight_later", lambda sid: None)
    t = threading.Thread(target=phone_server.worker, daemon=True)
    monkeypatch.setattr(phone_server, "_worker", [t])
    t.start()
    good = new_scan()
    phone_server.start(good)
    assert until(lambda: phone_server.JOBS[good]["state"] == "done")
    assert (seen[0]["stage"], seen[0]["worker"], seen[0]["pending_pct"], seen[0]["as_of"]) == ("scanning", "busy", 100.0, None)
    assert until(lambda: read(home)["done_pct"] == 100.0 and read(home)["worker"] == "idle")
    assert abs(datetime.fromisoformat(read(home)["as_of"]).timestamp() - time.time()) < 5
    assert phone_server._last_done[0]
    bad = new_scan()
    (store.ROOT / bad / "upload" / "bad").write_text("")
    phone_server.start(bad)
    assert until(lambda: phone_server.JOBS[bad]["state"] == "failed")
    assert until(lambda: read(home)["error_pct"] == 50.0 and read(home)["health"] == "warn")
    assert "boom" not in home.read_text()


def test_the_file_is_replaced_in_one_step(home, monkeypatch):
    calls = []
    write = store.write_file
    monkeypatch.setattr(store, "write_file", lambda f, tmp, text: (calls.append((f, tmp)), write(f, tmp, text))[1])
    phone_server.home_status()
    (f, tmp), = calls
    assert f == home and tmp.parent == home.parent and tmp != home


def test_a_summary_that_cannot_be_written_stops_nothing(home, monkeypatch):
    monkeypatch.setattr(phone_server, "HOME_STATUS", str(home.parent / "no" / "such" / "folder" / "x.json"))
    sid = new_scan()
    monkeypatch.setattr(phone_server.scan, "run", fake_run)
    monkeypatch.setattr(phone_server, "relight_later", lambda sid: None)
    phone_server.start(sid)
    t = threading.Thread(target=phone_server.worker, daemon=True)
    t.start()
    assert until(lambda: phone_server.JOBS[sid]["state"] == "done")
    assert t.is_alive()


def test_the_real_server_writes_it_at_the_start_after_a_scan_and_at_the_stop(tmp_path, monkeypatch):
    f = tmp_path / "home_status.json"
    monkeypatch.setenv("TCG_HOME_STATUS", str(f))
    mac = Mac(tmp_path)
    try:
        mac.start()
        assert until(f.exists)
        assert (read(f)["worker"], read(f)["done_pct"]) == ("idle", None)
        sid = mac.upload()
        assert until(lambda: call(mac.port, "/api/scan/" + sid)[1]["state"] == "done")
        assert until(lambda: read(f)["done_pct"] == 100.0 and read(f)["stage"] == "idle")
        mac.p.send_signal(signal.SIGTERM)
        assert mac.p.wait(20) == 0
        out = read(f)
        assert (out["worker"], out["stage"], out["done_pct"]) == ("stopped", "paused", 100.0)
    finally:
        mac.kill()


SLOW = """
    import os, sys, time
    sys.path.insert(0, %r)
    import phone_server as ps
    from tcg_grader import store
    ps._bonjour_name = lambda: None
    ps._ifconfig = lambda: ""
    ready = []
    def history():
        if ready: time.sleep(float(sys.argv[2]))                        # 幾百筆、磁碟卡住的時候
        return []
    ps.history = history
    import threading
    threading.Timer(1.0, lambda: (ready.append(1), open(sys.argv[3], "w").close())).start()
    ps.serve(int(sys.argv[1]))
"""


@pytest.mark.parametrize("slow, signals, limit", [(1.5, 2, 3.0), (30, 1, phone_server.STOP_S + 3.0)])
def test_a_stop_never_hangs(tmp_path, slow, signals, limit):
    """寫摘要的時候再來一次停止的訊號（以前會卡死、埠一直被佔著）；摘要寫很久也只等 STOP_S 秒。"""
    (tmp_path / "d.py").write_text(textwrap.dedent(SLOW) % str(ROOT))
    mac = Mac(tmp_path)
    env = dict(os.environ, TCG_SCANS=str(tmp_path / "out" / "scans"), TCG_HOME_STATUS=str(tmp_path / "home_status.json"))
    p = subprocess.Popen([sys.executable, "-B", str(tmp_path / "d.py"), str(mac.port), str(slow), str(tmp_path / "ready")],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert until((tmp_path / "ready").exists, 40)
        t = time.time()
        for _ in range(signals):
            p.send_signal(signal.SIGTERM)
            time.sleep(0.3)
        p.wait(limit)
        assert time.time() - t < limit
    finally:
        p.kill()
        p.wait()
