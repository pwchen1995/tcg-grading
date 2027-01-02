"""第 8 輪（QA 第 4 輪 Q-004、Q-005、Q-012 + Q-001、Q-013）：校正紀錄、標記後的整張卡、啟動時印的網址和警告、重新計算被中斷。
全部用手做的 result.json（不跑管線），卡名、證書號碼都是編的；不碰這台 Mac 真的名字和位址。"""
import json

import pytest

import phone_server
from tcg_grader import cards, reference, scan, store
from test_cards import FOUR, T, call, http, mk, real, root, six   # noqa: F401（root、http 是 fixture）

CERT = "123456789"


def _said(est):
    return cards._said(est) if est["hi"] is not None else "看不出來"


def _own(fz):
    """存下來的估計在「當初」那一欄的樣子（和以前一樣：範圍前面有「預估」）。"""
    return "當初 " + ("預估 " if fz["kind"] == "range" else "") + fz["text"]


# ---------------------------------------------------------------- Q-004a：只有上限的不算命中

def test_a_ceiling_compared_with_a_real_grade_is_its_own_kind():
    cap = {"kind": "cap", "lo": None, "hi": 8}
    assert cards.hit_text(cap, 8) == {"k": "cap", "t": "只有上限（最多 8）：實際 8 沒有超過，不算命中也不算沒中"}
    assert cards.hit_text(cap, 3)["k"] == "cap" and cards.hit_text(cap, 7.5)["t"].startswith("只有上限（最多 8）：實際 7.5")
    assert cards.hit_text(cap, 9) == {"k": "miss", "t": "比上限高 1"}                       # 超過上限照樣是沒中
    caps = {"kind": "caps", "lo": 7, "hi": 8}                                                   # 幾次的上限不一樣：也只是上限
    assert cards.hit_text(caps, 7)["k"] == "cap" and "最多 7–8" in cards.hit_text(caps, 7)["t"] and cards.hit_text(caps, 9)["k"] == "miss"
    rng = {"kind": "range", "lo": 8, "hi": 9}                                                   # 範圍照舊
    assert cards.hit_text(rng, 9)["k"] == "hit" and cards.hit_text(rng, 7)["k"] == "miss" and cards.hit_text(rng, 10)["k"] == "miss"


# ---------------------------------------------------------------- Q-004b：記分數（或寄出）的當下把整張卡的估計存下來

def _two(root):
    """一張卡兩次掃描：第一次背面四個角確定磨白，第二次背面左上角在反光裡（那一次自己只是上限）。"""
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR[1:]})
    b = real(root, T["b"], ppm=30.0, glare=[("back", "TL")])
    cards.overview()
    cid = next(c["id"] for c in cards.overview()["cards"] if a in c["scans"])
    if b not in cards.card_page(cid)["scans"]:
        cards.assign(b, {"card": cid})
    return cid, a, b


def test_recording_a_grade_freezes_the_card_estimate_and_later_changes_do_not_move_it(http, root):
    cid, a, b = _two(root)
    live = cards.card_page(cid)["estimate"]
    code, r = call(http, "/api/card/%s" % cid, {"psa": {"grade": 9, "cert": CERT}})
    assert code == 200
    fz = r["card"]["frozen_estimate"]
    assert set(fz) == {"text", "low", "high", "kind", "scans", "at", "through_slab", "best"}
    assert (fz["text"], fz["low"], fz["high"], fz["kind"]) == (_said(live), live["lo"], live["hi"], live["kind"])
    assert sorted(fz["scans"]) == sorted([a, b]) and fz["at"]
    assert json.loads(cards.cards_file().read_text())["cards"][0]["frozen_estimate"] == fz   # 存在 cards.json
    assert r["card"]["own"] == _own(fz) and r["card"]["vs"] == cards.hit_text(cards._frozen_est(fz), 9)
    # 之後的標記會改現在的估計：存下來的不動
    first = store.load(a)["faces"]["back"]["candidates"][0]["id"]
    code, x = call(http, "/api/scan/%s/label" % a, {"face": "back", "id": first, "value": "not"})
    assert code == 200
    page = call(http, "/api/card/%s" % cid)[1]
    assert page["estimate"]["text"] != live["text"] or page["estimate"]["lo"] != live["lo"], "標記沒有改到現在的估計，這個測試沒有意義"
    assert page["frozen_estimate"] == fz and page["own"] == _own(fz)
    # 再加一次掃描、改分數、清掉分數：都不動
    c = real(root, T["c"], ppm=30.0)
    cards.overview()
    if c not in cards.card_page(cid)["scans"]:
        cards.assign(c, {"card": cid})
    call(http, "/api/card/%s" % cid, {"psa": {"grade": 8}})
    call(http, "/api/card/%s" % cid, {"psa": None})
    assert call(http, "/api/card/%s" % cid)[1]["frozen_estimate"] == fz
    assert next(x for x in call(http, "/api/cards")[1]["cards"] if x["id"] == cid)["frozen_estimate"] == fz


def test_marking_sent_freezes_first_and_the_grade_later_does_not_overwrite_it(http, root):
    cid, a, b = _two(root)
    code, r = call(http, "/api/card/%s" % cid, {"stage": "sent"})
    fz = r["card"]["frozen_estimate"]
    assert code == 200 and fz["kind"] == cards.card_page(cid)["estimate"]["kind"]
    real(root, T["c"], ppm=30.0)
    cards.overview()
    code, r = call(http, "/api/scan/%s/grade" % a, {"psa": 10, "company": "PSA", "cert": CERT})   # 從掃描頁填分數：同一張卡
    assert code == 200 and r["card"]["frozen_estimate"] == fz


def test_the_first_frozen_estimate_survives_a_later_freeze_event_after_the_estimate_changed(http, root):
    # 先寄出（存一次）→ 標記改了現在的估計 → 再記分數（又是一個「要存」的時刻）：存下來的還是寄出那一刻的
    cid, a, b = _two(root)
    live = call(http, "/api/card/%s" % cid)[1]["estimate"]
    fz = call(http, "/api/card/%s" % cid, {"stage": "sent"})[1]["card"]["frozen_estimate"]
    first = store.load(a)["faces"]["back"]["candidates"][0]["id"]
    assert call(http, "/api/scan/%s/label" % a, {"face": "back", "id": first, "value": "not"})[0] == 200
    now_ = call(http, "/api/card/%s" % cid)[1]["estimate"]
    assert (now_["text"], now_["lo"]) != (live["text"], live["lo"]), "標記沒有改到現在的估計，這個測試沒有意義"
    code, r = call(http, "/api/card/%s" % cid, {"psa": {"grade": 8, "cert": CERT}})
    assert code == 200 and r["card"]["frozen_estimate"] == fz and r["card"]["own"] == _own(fz)


def test_a_grade_recorded_before_this_round_gets_no_frozen_estimate_on_load(http, root):
    cid, a, b = _two(root)
    db = json.loads(cards.cards_file().read_text())
    card = next(c for c in db["cards"] if c["id"] == cid)
    card.update(psa={"grade": 9, "at": "2026-12-01 10:00:00", "cert": CERT, "grader": "PSA", "source": "typed"}, stage="back")
    cards.cards_file().write_text(json.dumps(db, ensure_ascii=False))
    page = call(http, "/api/card/%s" % cid)[1]
    call(http, "/api/cards")
    call(http, "/api/calibration")
    assert "frozen_estimate" not in page and "frozen_estimate" not in json.loads(cards.cards_file().read_text())["cards"][0]
    assert page["own"].startswith("現在的程式算的（記分數的當時沒有存）：") and page["own"].endswith(page["estimate"]["word"] + " " + page["estimate"]["text"])
    assert page["vs"] == cards.hit_text(page["estimate"], 9)


def test_a_broken_frozen_estimate_is_dropped_not_fatal(root):
    cid, a, b = _two(root)
    db = json.loads(cards.cards_file().read_text())
    db["cards"][0].update(frozen_estimate="八分", psa={"grade": 9, "source": "typed"}, stage="back")
    cards.cards_file().write_text(json.dumps(db, ensure_ascii=False))
    c = cards.card_page(cid)
    assert "frozen_estimate" not in c and c["own"].startswith("現在的程式算的")


# ---------------------------------------------------------------- Q-004c：摘要句用整張卡的估計

def test_the_calibration_summary_uses_the_card_estimate_not_the_latest_scan(root):
    cid, a, b = _two(root)
    own_b = store.load(b)["verdict"]["predicted"]["text"]
    est = cards.card_page(cid)["estimate"]
    assert own_b != _said(est), "最近一次自己的讀數和整張卡一樣，這個測試沒有意義"
    cards.update_card(cid, {"psa": {"grade": 6}})
    o = cards.calibration()
    assert o["summary"] == "1 筆：PSA 6，本程式估 %s" % _said(est) and o["n"] == 2 and o["n_cards"] == 1   # 紀錄照舊一次掃描一筆
    real(root, T["a"], ppm=40.0)                                                               # 之後第一次也變乾淨：現在的估計會變，摘要用存下來的
    assert cards.calibration()["summary"] == "1 筆：PSA 6，本程式估 %s" % _said(est)


def test_the_summary_without_a_frozen_estimate_uses_the_current_card_estimate(root):
    six(root)
    o = cards.calibration()
    c = next(c for c in cards.overview()["cards"] if c.get("psa"))
    assert "frozen_estimate" not in c                                                          # 標籤讀到的分數：不是你記的，沒有存
    assert o["summary"] == "1 筆：PSA 10，本程式隔著盒子估 %s" % _said(c["estimate"])


# ---------------------------------------------------------------- Q-005：標記的回應帶回新的整張卡

def test_the_label_response_carries_the_fresh_card_merge(http, root):
    cid, a, b = _two(root)
    before = call(http, "/api/scan/%s" % b)[1]["result"]["card_merge"]
    code, r = call(http, "/api/scan/%s/label" % b, {"face": "back", "id": "corner:TL", "value": "damage"})
    assert code == 200 and set(r) == {"result", "card_merge"}
    after = call(http, "/api/scan/%s" % b)[1]["result"]["card_merge"]
    assert r["card_merge"] == after == r["result"]["card_merge"] and after["card_id"] == cid
    assert before != after                                                                     # 標了一個角：整張卡的讀數真的變了


# ---------------------------------------------------------------- Q-012 + Q-001：啟動時印的網址和警告

IFCONFIG = """lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet6 fe80::1%en0 prefixlen 64 secured scopeid 0xb
\tinet 192.168.50.7 netmask 0xffffff00 broadcast 192.168.50.255
en5: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 169.254.10.20 netmask 0xffff0000
bridge100: flags=8863<UP> mtu 1500
\tinet 10.1.2.3 netmask 0xffffff00
utun4: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1280
\tinet 100.101.1.2 --> 100.101.1.2 netmask 0xffffffff
en7: flags=8863<UP> mtu 1500
\tinet 172.20.0.9 netmask 0xffff0000
\tinet 192.168.50.7 netmask 0xffffff00
"""


def test_lan_addresses_come_from_the_interfaces_and_skip_loopback_link_local_and_vpn():
    assert phone_server.lan_ipv4(IFCONFIG) == ["192.168.50.7", "10.1.2.3", "172.20.0.9"]
    assert phone_server.lan_ipv4("") == []


def test_startup_lines_list_working_addresses_and_the_warning():
    lines = phone_server.startup_lines(8892, "fake-mac", ["192.168.50.7", "10.1.2.3"])
    assert [x.strip() for x in lines if x.strip().startswith("http")] == \
        ["http://fake-mac.local:8892", "http://192.168.50.7:8892", "http://10.1.2.3:8892"]
    assert lines[-1] == phone_server.OPEN_TEXT == "這個服務沒有密碼：同一個網路上的任何裝置都能看、改、刪你的收藏。只在你信任的網路上開。"
    none = phone_server.startup_lines(8892, None, [])
    assert not [x for x in none if "http" in x] and none[-1] == phone_server.OPEN_TEXT and "找不到" in none[0]


def test_serve_prints_what_it_finds_at_run_time(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(store, "ROOT", tmp_path / "scans")                    # serve() 會接手排隊中的、清暫存檔：不碰真的
    monkeypatch.setattr(phone_server, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(phone_server, "_bonjour_name", lambda: "fake-mac")
    monkeypatch.setattr(phone_server, "_ifconfig", lambda: IFCONFIG)
    monkeypatch.setattr(phone_server, "ThreadingHTTPServer", lambda *a: type("S", (), {"serve_forever": lambda self: None})())
    monkeypatch.setattr(phone_server.threading, "Thread", lambda **k: type("T", (), {"start": lambda self: None})())
    monkeypatch.setattr(reference, "ONLINE", False)     # serve() 會打開它：測完要關回去，不然後面的測試會真的連網查卡
    phone_server.serve(8892)
    out = capsys.readouterr().out
    assert "http://fake-mac.local:8892" in out and "http://192.168.50.7:8892" in out and phone_server.OPEN_TEXT in out
    assert "<這台 Mac 的位址>" not in out


# ---------------------------------------------------------------- Q-013：重新計算到一半被停掉

class Killed(BaseException):
    pass


def _done(root, sid=T["a"]):
    real(root, sid)
    (root / sid / "upload" / "front.jpg").write_bytes(b"x")
    (root / sid / "img" / "front_still.jpg").write_bytes(b"x")
    return sid


def test_a_rerun_killed_after_the_wipe_reads_as_lost_not_done(root, monkeypatch):
    sid = _done(root)
    monkeypatch.setattr(phone_server, "JOBS", {})
    monkeypatch.setattr(scan, "analyse_face", lambda *a, **k: (_ for _ in ()).throw(Killed()))
    with pytest.raises(Killed):
        scan.run(sid)
    assert not list((root / sid / "img").iterdir()) and store.load(sid) is not None      # 舊的結果還在，圖已經清掉
    st = phone_server.status(sid)                                                            # 伺服器重開（沒有在跑的工作）
    assert st["state"] == "lost" and st["text"] == phone_server.LOST_TEXT == "上一次重新計算被中斷，結果不完整。按「重新計算」再算一次。"
    assert "result" not in st and st["error"] + st["advice"] == st["text"]
    monkeypatch.setattr(scan, "analyse_face", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("壞")))
    scan.run(sid)                                                                            # 再算一次而且存好了：記號拿掉
    assert store.rerun_mark(sid) is None and phone_server.status(sid)["state"] == "done"


def test_a_running_rerun_is_not_called_lost(root, monkeypatch):
    sid = _done(root)
    store.reset(sid)
    monkeypatch.setattr(phone_server, "JOBS", {sid: {"state": "running", "step": "算正面", "error": None, "t0": 0.0}})
    assert phone_server.status(sid)["state"] == "running"


def test_a_rerun_still_queued_when_the_server_stopped_says_it_never_ran(root, monkeypatch):
    sid = _done(root)
    monkeypatch.setattr(phone_server, "JOBS", {})
    monkeypatch.setattr(phone_server, "QUEUE", phone_server.queue.Queue())
    phone_server.start(sid)
    assert store.rerun_mark(sid) == "queued"
    phone_server.JOBS.clear()                                                                # 伺服器重開：排隊的不見了，也不自動再排
    st = phone_server.status(sid)
    assert st["state"] == "done" and st["result"]["verdict"] and st["rerun_dropped"] == phone_server.DROPPED_TEXT
    assert list((root / sid / "img").iterdir())                                              # 沒有清過圖：之前的結果是完整的


def test_a_first_run_writes_no_rerun_marker_and_a_lost_rerun_stays_lost_when_queued_again(root, monkeypatch):
    monkeypatch.setattr(phone_server, "JOBS", {})
    monkeypatch.setattr(phone_server, "QUEUE", phone_server.queue.Queue())
    sid = store.new_id()
    (root / sid / "upload" / "front.jpg").write_bytes(b"x")
    phone_server.start(sid)
    assert store.rerun_mark(sid) is None
    old = _done(root, T["b"])
    store.reset(old)                                                                         # 被中斷過（圖已經清掉）
    phone_server.start(old)
    phone_server.JOBS.clear()                                                                # 再排一次、還沒輪到又重開：照樣是 lost
    assert store.rerun_mark(old) == "running" and phone_server.status(old)["state"] == "lost"


# ---------------------------------------------------------------- 第 8 輪審查（修補）：reviewer 2 的 R2-3 到 R2-8

def test_r2_3_a_lost_scan_is_lost_everywhere_not_only_on_its_own_page(http, root, monkeypatch):
    # 927c 的情形：重新計算清了圖、沒算完就停了。紀錄、卡片的每一次、整張卡合起來、存下來的估計都不能再用它舊的讀數
    monkeypatch.setattr(phone_server, "JOBS", {})
    cid, a, b = _two(root)
    before = call(http, "/api/card/%s" % cid)[1]
    assert sorted(before["merged"]["scans_used"]) == sorted([a, b])
    store.reset(b)                                                                           # 圖清掉了，result.json 還是舊的
    hist = {x["id"]: x for x in call(http, "/api/history")[1]["scans"]}
    assert hist[b]["status"] == "lost" and hist[b]["headline"] == phone_server.LOST_TEXT and hist[b]["predicted"] is None
    assert hist[b]["state"] is None and hist[a]["status"] == "done"
    page = call(http, "/api/card/%s" % cid)[1]
    row = next(s for s in page["scan_list"] if s["id"] == b)
    assert row["status"] == "lost" and not row["usable"] and row["predicted"] is None and row["headline"] == cards.LOST_TEXT == phone_server.LOST_TEXT
    assert page["merged"]["scans_used"] == [a] and any(cards.LOST_WHY in w for w in page["why"])
    code, r = call(http, "/api/card/%s" % cid, {"psa": {"grade": 7, "cert": CERT}})          # 這時候記分數：存下來的估計不含被中斷的那一次
    assert code == 200 and r["card"]["frozen_estimate"]["scans"] == [a]
    # 正在重新計算（有工作）：當成還在算，不是 lost
    monkeypatch.setattr(phone_server, "JOBS", {b: {"state": "running", "step": "", "error": None, "t0": 0.0}})
    assert next(s for s in call(http, "/api/card/%s" % cid)[1]["scan_list"] if s["id"] == b)["status"] == "pending"
    assert {x["id"]: x for x in call(http, "/api/history")[1]["scans"]}[b]["status"] != "lost"


def test_r2_4_resaving_a_grade_on_a_card_that_already_had_one_does_not_freeze(http, root):
    cid, a, b = _two(root)
    db = json.loads(cards.cards_file().read_text())
    next(c for c in db["cards"] if c["id"] == cid).update(psa={"grade": 9, "at": "2026-12-01 10:00:00", "cert": None, "grader": "PSA", "source": "typed"},
                                                          stage="back")
    cards.cards_file().write_text(json.dumps(db, ensure_ascii=False))
    code, r = call(http, "/api/card/%s" % cid, {"psa": {"grade": 9, "cert": CERT}})         # 改證書號碼：不是記分數的那一刻
    assert code == 200 and "frozen_estimate" not in r["card"] and r["card"]["own"].startswith(cards.LIVE_TEXT)
    call(http, "/api/card/%s" % cid, {"psa": None})                                          # 清掉再記：這才是記分數
    code, r = call(http, "/api/card/%s" % cid, {"psa": {"grade": 8}})
    assert code == 200 and r["card"]["frozen_estimate"]["text"]


def test_r2_5_frozen_scans_are_the_ones_the_card_used(http, root):
    cid, a, b = _two(root)
    used = call(http, "/api/card/%s" % cid)[1]["merged"]["scans_used"]
    fz = call(http, "/api/card/%s" % cid, {"stage": "sent"})[1]["card"]["frozen_estimate"]
    assert fz["scans"] == used


def test_r2_5_a_slab_card_freezes_through_the_slab(http, root):
    slab = {"in_slab": True, "grader": "PSA", "grade": None, "grade_text": None, "cert": None, "label_text": "", "confidence": 0.9, "faces": {}}
    sid = real(root, T["m"], name="Team Rocket's Mimikyu", slab=slab)
    cards.overview()
    cid = next(c["id"] for c in cards.overview()["cards"] if sid in c["scans"])
    page = call(http, "/api/card/%s" % cid)[1]
    assert page["estimate"]["through_slab"] and page["estimate"]["hi"] is not None and not page.get("psa")
    code, r = call(http, "/api/card/%s" % cid, {"psa": {"grade": 10, "cert": CERT}})
    fz = r["card"]["frozen_estimate"]
    assert code == 200 and fz["through_slab"] and fz["scans"] == [page["merged"]["from_scan"]] == [sid]
    assert r["card"]["own"].startswith("本程式隔著盒子估：") and r["card"]["vs"] == cards.hit_text(cards._frozen_est(fz), 10)


def test_r2_5_merging_a_frozen_card_into_one_without_keeps_the_frozen_estimate(root):
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR[1:]})
    b = real(root, T["u1"], name="Umbreonex")
    cards.overview()
    ids = {sid: next(c["id"] for c in cards.overview()["cards"] if sid in c["scans"]) for sid in (a, b)}
    assert ids[a] != ids[b]
    fz = cards.update_card(ids[a], {"stage": "sent"})["frozen_estimate"]
    cards.merge(ids[a], ids[b])
    assert cards.card_page(ids[b])["frozen_estimate"] == fz


def test_r2_5_an_empty_rerun_marker_reads_as_lost(root, monkeypatch):
    sid = _done(root)
    monkeypatch.setattr(phone_server, "JOBS", {})
    (root / sid / store.RERUN).write_text("")                                                # 寫到一半就停了的記號
    assert store.rerun_mark(sid) == "running" and phone_server.status(sid)["state"] == "lost"


def test_r2_7_a_rerun_that_fails_before_the_wipe_does_not_claim_a_restart(root, monkeypatch):
    import threading
    import time
    sid = _done(root)
    monkeypatch.setattr(phone_server, "JOBS", {})
    monkeypatch.setattr(phone_server, "QUEUE", phone_server.queue.Queue())
    monkeypatch.setattr(scan, "run", lambda *a, **k: (_ for _ in ()).throw(ValueError("壞掉的 result.json")))   # 還沒走到 store.reset 就失敗
    phone_server.start(sid)
    assert store.rerun_mark(sid) == "queued"
    threading.Thread(target=phone_server.worker, daemon=True).start()
    for _ in range(200):
        if phone_server.JOBS[sid]["state"] == "failed":
            break
        time.sleep(0.02)
    assert phone_server.JOBS[sid]["state"] == "failed" and store.rerun_mark(sid) is None
    phone_server.JOBS.clear()                                                                # 之後伺服器重開：之前的結果完整，不說「排隊時重開」
    st = phone_server.status(sid)
    assert st["state"] == "done" and "rerun_dropped" not in st


def test_r2_8_a_ceiling_is_never_called_a_hit():
    for est in ({"kind": "cap", "lo": None, "hi": 9}, {"kind": "caps", "lo": 7, "hi": 9}):
        assert all(cards.hit_text(est, g)["k"] in ("cap", "miss") for g in (1, 5, 7, 9, 9.5, 10))
    assert cards.hit_text({"kind": "range", "lo": 8, "hi": 9}, 8) == {"k": "hit", "t": "在預估範圍內"}


# ---------------------------------------------------------------- 第 10 輪（QA 第 6 輪 Q-021）：重新計算中或被中斷的那一次，舊的估計不從任何出口漏出去

def _csv_ids(http):
    import csv
    import io
    code, body = call(http, "/api/export.csv", raw=True)
    assert code == 200
    return [r["scan_id"] for r in csv.DictReader(io.StringIO(body.decode().lstrip("﻿")))]


def _outs(http):
    o = call(http, "/api/calibration")[1]
    jsonl = [json.loads(x)["scan_id"] for x in cards.calibration_file().read_text().splitlines()]
    return {"records": [r["scan_id"] for r in o["records"]], "summary": o["summary"], "summary_scans": o["summary_scans"],
            "jsonl": jsonl, "csv": _csv_ids(http)}


@pytest.mark.parametrize("job", [False, True])
def test_q021_a_rerun_that_is_running_or_was_interrupted_leaves_every_export_until_it_finishes(http, root, monkeypatch, job):
    six(root, slab=None)
    cards.overview()
    cards.update_card("c001", {"psa": {"grade": 6, "cert": CERT}})            # Sylveon：a 6、b 6–7、c 照片糊了（看不出來）
    monkeypatch.setattr(phone_server, "JOBS", {})
    base = _outs(http)
    assert base["records"] == base["jsonl"] == [T["a"], T["b"], T["c"]] and base["summary_scans"] == [T["b"]]
    assert "另有 1 次掃描本程式看不出來" in base["summary"] and {T["a"], T["b"], T["c"]} <= set(base["csv"])
    for sid in (T["b"], T["c"]):
        store.mark_rerun(sid, "running")                                     # 圖清掉了、新的結果還沒存
        monkeypatch.setattr(phone_server, "JOBS", {sid: {"state": "running", "step": "", "error": None, "t0": 0.0}} if job else {})
        assert next(s for s in call(http, "/api/card/c001")[1]["scan_list"] if s["id"] == sid)["status"] == ("pending" if job else "lost")
        out = _outs(http)
        for k in ("records", "jsonl", "csv"):
            assert sid not in out[k] and [x for x in base[k] if x != sid] == out[k]
        if sid == T["b"]:                                                    # 代表那張卡的那一筆換成還算數的那一次
            assert out["summary_scans"] == [T["a"]]
        else:                                                                # 沒算的那一次不再算成「看不出來的」
            assert out["summary_scans"] == [T["b"]] and "另有" not in out["summary"]
        row = {x["id"]: x for x in call(http, "/api/history")[1]["scans"]}[sid]
        assert row["status"] == ("pending" if job else "lost") and row["predicted"] is None and row["state"] is None
        store.clear_rerun(sid)                                               # 算完了：回來
        monkeypatch.setattr(phone_server, "JOBS", {})
        assert _outs(http) == base
        assert {x["id"]: x for x in call(http, "/api/history")[1]["scans"]}[sid]["status"] == "done"


def test_q021_export_csv_leaves_out_the_scan_ids_it_is_given(root):
    six(root, slab=None)
    ids = lambda text: [line.split(",")[0] for line in text.lstrip("﻿").splitlines()[1:]]
    assert T["b"] in ids(store.export_csv()) and ids(store.export_csv(skip={T["b"]})) == [x for x in ids(store.export_csv()) if x != T["b"]]
