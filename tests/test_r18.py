"""第 18 輪：評分服務的 score（比 ceiling 細的分數）。只有算數的背面置中有；沒有判的一律 null，不給預設的數字。"""
import builtins
import json
import os
import socket
import threading
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("Vision")

import grade_service
import test_service as t
from test_service_http import call, form
from tcg_grader import reference, service

NAMES = ["back_centring", "front_centring", "corners", "edges", "surface"]
NOTHING = {"value": None, "low": None, "high": None, "parts": {"back_centring": None, "front_centring": None}, "not_checked": NAMES}
WIDES = [w / 10 for w in range(500, 1001)]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(reference, "ONLINE", False)


def back(wide):
    """上下比較偏的背面。"""
    return service._score([t.judged("back", 50.0, wide)])


def test_the_anchors_and_the_shape():
    assert back(53.7) == {"value": 92.6, "low": 80.6, "high": 100.0, "not_checked": NAMES[1:],
                          "parts": {"back_centring": {"value": 92.6, "low": 80.6, "high": 100.0, "wide": 53.7, "axis": "tb", "err_pp": 6.0}, "front_centring": None}}
    want = {50: (100, 88, 100), 55: (90, 78, 100), 56: (88, 76, 100), 60: (80, 68, 92), 75: (50, 38, 62), 94: (12, 0, 24), 97: (6, 0, 18), 100: (0, 0, 12)}
    for wide, nums in want.items():
        s = back(float(wide))
        assert (s["value"], s["low"], s["high"]) == nums, wide


def test_the_number_falls_with_every_tenth_and_stays_between_its_limits():
    got = [back(w) for w in WIDES]
    assert all(a["value"] > b["value"] and a["low"] >= b["low"] and a["high"] >= b["high"] for a, b in zip(got, got[1:]))
    for s in got:
        assert 0 <= s["low"] <= s["value"] <= s["high"] <= 100 and all(s[k] == round(s[k], 1) == s["parts"]["back_centring"][k] for k in ("value", "low", "high"))


def test_low_reaches_50_exactly_up_to_69():
    """先前給對方專案的規則（寬邊 ≤ 69.0 就在 75/25 以內）和 low ≥ 50 是同一件事。ceiling 用的誤差沒有跟著變。"""
    assert [w for w in WIDES if back(w)["low"] >= 50] == [w for w in WIDES if w <= 69.0]
    assert back(69.0)["low"] == 50.0 and back(69.1)["low"] == 49.8
    assert service.SCORE_ERR_PP == 6.0 and service.ERR_PP == {"front": 1.0, "back": 2.0}


@pytest.mark.parametrize("lr, tb, wide, axis", [(30.0, 60.0, 70.0, "lr"), (70.0, 60.0, 70.0, "lr"), (55.0, 25.0, 75.0, "tb"), (60.0, 40.0, 60.0, "lr"), (40.0, 60.0, 60.0, "lr")])
def test_the_widest_of_the_four_and_the_axis_ceiling_uses(lr, tb, wide, axis):
    p = service._score([t.judged("back", lr, tb)])["parts"]["back_centring"]
    assert (p["wide"], p["axis"]) == (wide, axis)
    if wide > 60:                                           # 再偏 20：ceiling 說的是同一軸
        far = t.judged("back", *(v + (20 if v > 50 else -20) if a == axis else v for a, v in (("lr", lr), ("tb", tb))))
        assert service._ceiling([far])[1][0]["where"] == service._score([far])["parts"]["back_centring"]["axis"] == axis


def test_two_backs_with_the_same_ceiling_get_different_numbers(monkeypatch):
    near, line = (t.look(monkeypatch, face="back", off=1.0, left=w)[4] for w in (52.0, 76.0))
    assert near["ceiling"] == line["ceiling"] == 10 and near["ceiling_reasons"] == line["ceiling_reasons"] == []
    assert (near["score"]["value"], line["score"]["value"]) == (96.0, 48.0) and near["score"]["low"] > line["score"]["high"]
    assert set(near) == t.QUICK_KEYS and near["centring"]["err_pp"] == 2.0


@pytest.mark.parametrize("case, why", [
    (dict(ppm=10.9), "resolution"), (dict(ppm=7.9), "resolution"), (dict(width=4.7), "blur"), (dict(warnings=["邊框總寬"]), "outline_unsure"),
    (dict(cen_ok=False), "outline_unsure"), (dict(off=None), "outline_unsure"), (dict(design="pokemon-ja"), "no_frame"),
])
def test_a_back_that_does_not_count_has_no_number(monkeypatch, case, why):
    a = t.look(monkeypatch, **dict(dict(face="back", off=1.0), **case))[4]
    assert a["can_judge"]["centring"] == {"ok": False, "why": why} and a["score"] == NOTHING


@pytest.mark.parametrize("front_ok", [False, True])
def test_a_front_never_has_a_number(monkeypatch, front_ok):
    """FRONT_OK 打開，正面算數、ceiling 也有了，score 還是沒有正面：沒有量過它的誤差範圍。"""
    a = t.look(monkeypatch, front_ok=front_ok)[4]
    assert a["can_judge"]["centring"]["ok"] is front_ok and (a["ceiling"] == 10) is front_ok and a["score"] == NOTHING
    a = t.run_full(monkeypatch, [t.a_look("front", ok=front_ok)])
    assert a["ceiling"] == (9 if front_ok else None) and a["score"] == NOTHING
    both = t.run_full(monkeypatch, [t.a_look("front", ok=front_ok, centring={"lr": [90.0, 10.0], "tb": [50.0, 50.0], "err_pp": 1.0, "method": "frame"}), t.a_look("back")])
    assert both["score"] == t.run_full(monkeypatch, [t.a_look("back")])["score"] == service._score([t.judged("back", 60.0)])


def test_nothing_checked_is_null_in_the_full_call(monkeypatch):
    for looks in ([t.lost("no_card"), None], [t.a_look("back", ok=False)], [t.with_label(), t.a_look("back")], [t.with_label(company="PSA", grade="10", grade_num=10), t.a_look("back")]):
        a = t.run_full(monkeypatch, looks)
        assert set(a) == t.FULL_KEYS and a["score"] == NOTHING and a["ceiling"] is None
    assert service._score([]) == NOTHING


def test_the_full_call_scores_the_photo_it_measured(monkeypatch):
    other = t.a_look("back", 17.0, ok=False, centring={"lr": [50.0, 50.0], "tb": [50.0, 50.0], "err_pp": None, "method": "frame"})
    a = t.run_full(monkeypatch, [other, t.a_look("back", 12.0)])
    assert a["faces"]["back"]["photo"] == 1 and a["score"]["parts"]["back_centring"]["wide"] == 60.0


def test_two_backs_that_count_only_the_measured_one_has_a_number(monkeypatch):
    """兩張背面都算數：只算選中的那張（比較清楚的），沒選中的 70 不進來。再多一張看到標籤字的照片，兩張都不判。"""
    worse = t.a_look("back", 12.0, centring={"lr": [70.0, 30.0], "tb": [50.0, 50.0], "err_pp": 2.0, "method": "frame"})
    for looks in ([t.a_look("back", 13.0), worse], [worse, t.a_look("back", 13.0)]):
        a = t.run_full(monkeypatch, looks)
        assert a["faces"]["back"]["centring"]["lr"] == [60.0, 40.0] and a["score"] == service._score([t.judged("back", 60.0)]) and a["score"]["value"] == 80.0
        assert t.run_full(monkeypatch, looks + [t.with_label()])["score"] == NOTHING


def test_scoring_a_back_writes_prints_and_connects_to_nothing(monkeypatch, capfd):
    """test_service.py 那一條的照片沒有算數的背面，走不到算分數的那幾行。"""
    t.look(monkeypatch, face="back", off=1.0)
    real_open, real_os_open = builtins.open, os.open

    def no_write(path, mode="r", *a, **kw):
        assert not set(mode) & set("wax+"), "寫檔"
        return real_open(path, mode, *a, **kw)

    def no_os_write(path, flags, *a, **kw):
        assert not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND), "寫檔"
        return real_os_open(path, flags, *a, **kw)

    def no_socket(*a, **kw):
        raise AssertionError("連網")

    with monkeypatch.context() as m:
        m.setattr(builtins, "open", no_write)
        m.setattr(os, "open", no_os_write)
        for name in ("connect", "connect_ex"):
            m.setattr(socket.socket, name, no_socket)
        answers = [service.quick(b""), service.full([b"", b""])]
    assert [a["score"]["value"] for a in answers] == [96.0, 96.0]
    out = capfd.readouterr()
    assert out.out == out.err == ""


def test_marks_never_change_a_number(monkeypatch):
    clean = t.look(monkeypatch, face="back", off=1.0)[4]
    monkeypatch.setattr(service, "_marks", lambda *a: ["mark"])
    worn = service.quick(b"")
    assert worn["visible"] == ["mark"] and worn["score"] == clean["score"] and worn["score"]["value"] == 96.0
    clean, worn = (t.run_full(monkeypatch, [t.a_look("back", marks=m)]) for m in ((), [(1, 10), (62, 40), (0.5, 0.5)]))
    assert len(worn["faces"]["back"]["marks"]) == 3 and worn["score"] == clean["score"] and worn["score"]["value"] == 80.0


def test_drawn_photos():
    """真的走一次：正面、評級盒、標籤的字都沒有數字；沒找到卡片是 null。"""
    assert service.quick(t.one())["score"] == NOTHING and service.full([t.one()])["score"] == NOTHING
    for words in (t.GRADED, t.NOTE):
        assert service.quick(t.label_photo(*words))["score"] == NOTHING
    a = service.quick(t.NOT_FOUND["no_card"]())
    assert a["found"] is False and a["score"] is None


# ---------------------------------------------------------------- HTTP

@pytest.fixture
def port(monkeypatch, tmp_path):
    monkeypatch.setattr(grade_service, "HEAVY_LOCK", tmp_path / "heavy.lock")
    monkeypatch.setattr(grade_service, "COUNTS", {"quick": Counter(), "full": Counter()})
    httpd = grade_service.Server(("127.0.0.1", 0), grade_service.Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    yield httpd.server_port
    httpd.shutdown()
    httpd.server_close()


def plain(v):
    """只有 dict、list、str、None 和 Python 自己的數字（np.float64 也是 float 的一種，所以比 type）。"""
    return all(map(plain, v.values())) if type(v) is dict else all(map(plain, v)) if type(v) is list else type(v) in (str, float, type(None))


def test_the_field_arrives_in_both_calls(monkeypatch, port):
    t.look(monkeypatch, face="back", off=1.0, left=np.float64(53.68), top=np.float64(50.0))    # 量置中的程式給的是 numpy 的數字
    mine = service.quick(b"")["score"]
    assert plain(mine) and json.loads(json.dumps(mine, allow_nan=False)) == mine
    for path in ("/v1/quick", "/v1/full"):
        code, a, _ = call(port, path, form(("photo", b"1")))
        assert code == 200 and a["api"] == 1 and a["score"] == mine and a["score"]["parts"]["back_centring"]["wide"] == 53.7 and a["score"]["value"] == 92.6
    t.look(monkeypatch)
    for path in ("/v1/quick", "/v1/full"):
        assert call(port, path, form(("photo", b"1")))[1]["score"] == NOTHING
    monkeypatch.setattr(service, "_look", lambda rgb: t.lost("no_card"))
    assert call(port, "/v1/quick", form(("photo", b"1")))[1]["score"] is None
