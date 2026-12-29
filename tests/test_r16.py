"""第 16 輪：舊結果的邊框規則（Q-037）、種類不對的 result.json（Q-039）、沒算完的重算不拿來比（Q-040）、失敗的原因不帶路徑（Q-041）、
寫摘要不擋計算（Q-042）、重拍看不到的角不算乾淨（Q-043）。全部用編的資料。執行：python -m pytest -q tests/test_r16.py"""
import errno
import json
import threading
import time

import pytest

import phone_server
from test_app import cand, cen, face, judge, zone
from test_home_status import home, read  # noqa: F401  （home 是 fixture）
from test_stability import JPG, call, http_, new_scan, result, root, until  # noqa: F401  （root、http_ 是 fixture）
from tcg_grader import aijudge, card, cards, frameless, grade, printmatch, scan, store, sweep

A, B, C = "20260101-000001-aaaa", "20260101-000002-bbbb", "20260101-000003-cccc"


def put(sid, r, **more):
    """一筆編的結果放進收藏的資料夾。"""
    for sub in ("upload", "img", "crop"):
        (store.ROOT / sid / sub).mkdir(parents=True, exist_ok=True)
    (store.ROOT / sid / "upload" / "front.jpg").write_bytes(JPG)
    store.save(sid, dict(r, id=sid, status="done", created=cards._id_time(sid), card={"name": "Testmon", "number": "1/9"}, **more))
    cards._CACHE.pop(sid, None)


def one_card(*sids):
    """這幾次掃描放在同一張卡，回傳首頁的那一張。"""
    c = cards.overview()["cards"][0]
    for sid in sids:
        if sid not in c["scans"]:
            cards.assign(sid, {"card": c["id"]})
    out = cards.overview()["cards"]
    assert len(out) == 1 and sorted(out[0]["scans"]) == sorted(sids)
    return out[0]


# ---------------------------------------------------------------- Q-037：第 15 輪以前存的結果

def framed(left, right, use="cap", why=None, **more):
    """正面的置中：左右的框 left、right mm，上下一樣寬。use、why = 存的時候算不算進分數。"""
    ax = lambda a, x, y: dict(frameless.record(a, (x - y) / 2, 0.03, (x + y) / 2, "frame", use, why), **more)
    return dict(frameless.settle({"sides": None}, {"lr": ax("lr", left, right), "tb": ax("tb", 3.0, 3.0)}), flip={"ok": True}, picture={"why": "no_picture"})


def front_of(c, **more):
    return judge({"front": dict(face(), centering=c, **more), "back": face()})


OLD, NEW = (7.0, 2.3), (7.0, 2.3, "show", "uneven")
plain = lambda c: {k: v for k, v in c.items() if k in ("lr", "tb", "left_pct", "right_pct", "top_pct", "bottom_pct", "worst", "best", "worst_sigma", "best_sigma",
                                                        "lr_sigma", "tb_sigma", "ok", "sides", "confidence")}   # 第 14 輪以前：沒有 axes


@pytest.mark.parametrize("old", [framed(*OLD), plain(framed(*OLD))], ids=["with axes", "before the axes"])
def test_q037_an_old_result_is_judged_by_the_new_rule_in_both_orders(root, old):  # noqa: F811
    assert grade.cap_axes(old) == ["lr", "tb"]
    got = []
    for first, second in ((old, framed(*NEW)), (framed(*NEW), old)):
        for sid, c in ((A, first), (B, second)):
            put(sid, front_of(c))
        cards._MERGE.clear()
        one = one_card(A, B)
        m = grade.card_merge([(A, front_of(first)), (B, front_of(second))])
        got.append((one["stamp"]["text"], one["estimate"]["hi"], one["merged"]["predicted"]["high"], m["predicted"]["high"], m["predicted"]["text"]))
        assert "各次自己看" not in "".join(one["why"])
        cards.cards_file().unlink()
    fresh = grade.card_merge([(A, front_of(framed(*NEW)))])["predicted"]
    assert got[0] == got[1] and got[0][1:] == (fresh["high"],) * 3 + (fresh["text"],) and fresh["high"] >= 9


def _seen(c, **more):
    """只有這一次掃描時，整張卡、這一次的頁面、歷史清單各自說什麼。"""
    r = {"id": A, "faces": {"front": dict(face(), centering=c), "back": face()}, "labels": {}, **more}
    put(A, scan.rejudge(r))
    raw = (store.ROOT / A / "result.json").read_text()
    cards._MERGE.clear()
    one, st = one_card(A), phone_server.status(A)["result"]
    cards.cards_file().unlink()
    assert (store.ROOT / A / "result.json").read_text() == raw               # 存的檔案不動
    return one["stamp"], one["estimate"], one["why"], st["verdict"], st["faces"]["front"]["centering"]["axes"], phone_server.history()[0]["predicted"]


SLAB = {"in_slab": True, "grader": "PSA", "grade": None, "grade_text": None, "cert": None, "label_text": "", "confidence": 0.9, "faces": {}}


@pytest.mark.parametrize("more", [{}, {"slab": SLAB}], ids=["alone", "in a slab"])
def test_q037_the_only_scan_and_its_own_page_say_what_a_new_scan_would_say(root, more):  # noqa: F811
    """只有舊的那一次（隔著評級盒的不合併，用那一次自己的估計）：每個地方都和現在重掃一樣，置中不再擋。"""
    assert grade.cap_axes(framed(*OLD)) and _seen(framed(*OLD), **more) == _seen(framed(*NEW), **more)


@pytest.mark.parametrize("extra", [(), framed(*NEW)], ids=["alone", "with another scan"])
def test_q037_hand_drawn_lines_on_an_unequal_design_do_not_come_back(extra):
    hand = dict(plain(framed(*OLD)), manual=True)
    rs = [(A, front_of(framed(*NEW), centering_manual=hand))] + ([(B, front_of(extra))] if extra else [])
    assert rs[0][1]["verdict"]["predicted"]["high"] <= 6 and grade.card_merge(rs)["predicted"]["high"] >= 9


@pytest.mark.parametrize("order", [1, -1])
def test_q037_a_real_frame_cut_off_centre_still_caps(order):
    """左右加起來 6 mm、71/29：真的裁歪。後來那一次只給人看也一樣擋。"""
    off, shown = framed(4.26, 1.74), framed(4.26, 1.74, "show", "outline_side")
    alone = grade.card_merge([(A, front_of(off))])["predicted"]
    got = grade.card_merge([(A, front_of(off)), (B, front_of(shown))][::order])["predicted"]
    assert got["high"] == alone["high"] <= 7
    r = front_of(off)
    assert grade.current(r) is r


def test_q037_a_direction_the_picture_agrees_with_still_counts():
    other = {"other": {"pct": 75.0, "sigma": 0.3, "mm": 2.35, "source": "picture_frame"}}
    r = front_of(framed(*OLD, **other))
    assert grade.current(r) is r and grade.card_merge([(A, r)])["predicted"]["high"] <= 6


def shaken(left, right, move):
    """左邊的外緣不可靠（鏡射以後往外 move mm）：和 frameless.front 同一個順序，先照規則 E、再移。"""
    c = framed(left, right)
    axes = dict(c["axes"], lr=frameless._shaky(c["axes"]["lr"], "lr", "left", [dict(dict.fromkeys(card.SIDES, 0.0), left=move)] * 2, {"why": "no_picture", "sx": 1, "sy": 1}))
    return dict(frameless.settle(c, axes), sides={s: {"width_mm": w} for s, w in (("left", left), ("right", right), ("top", 3.0), ("bottom", 3.0))})


def test_q037_a_new_result_with_an_edge_that_moved_is_judged_by_the_width_before_the_move(monkeypatch):
    monkeypatch.setattr(frameless, "_xy", lambda pic, o: 1.0 if o["left"] else 2.0)      # 官方圖說原來的外緣不對：讀數移到鏡射的那一個
    c = shaken(3.3, 3.3, 0.5)                                                # 6.6 mm，存的記錄是 7.1
    assert 2 * c["axes"]["lr"]["border_mm"] > frameless.UNEVEN_MM and c["axes"]["tb"]["use"] == "cap" and frameless.recheck(c) is c
    wide = frameless.recheck(shaken(3.6, 3.6, -0.5))                         # 7.2 mm，存的記錄是 6.7：現在重掃也是不算
    assert [wide["axes"][a]["why"] for a in frameless.AXES] == ["uneven"] * 2


def test_q037_judging_again_keeps_the_rest_and_does_not_touch_what_was_given():
    r = front_of(dict(framed(*OLD), flip={"ok": True, "failed": []}, picture={"why": "no_match"}))
    was = json.dumps(r, default=float)
    c = grade.current(r)["faces"]["front"]["centering"]
    assert (c["flip"], c["picture"]) == ({"ok": True, "failed": []}, {"why": "no_match"}) and json.dumps(r, default=float) == was


def test_q037_a_back_with_wide_borders_is_not_touched():
    r = judge({"front": face(), "back": dict(face(), centering=framed(*OLD))})
    assert grade.current(r) is r


# ---------------------------------------------------------------- Q-039：讀得懂、但種類不對的 result.json

def stored():
    """fuzz 用的那一筆：在評級盒裡、讀到分數（首頁和校正頁會拿它和估計比），卡的身分也有。"""
    who = {"name": "Testmon", "number": "1/9", "game": "pokemon-en", "confidence": 0.9, "set_hint": "TST", "official_id": "tst-1", "verified": True,
           "identity": {"name": "Testmon", "set_id": "tst", "set_name": "Test Set", "set_code": "TST", "number": "1/9", "rarity": "Common", "year": 2020,
                        "source": "TCGdex", "source_id": "tst-1", "source_url": None, "confirmed_by": "picture", "unknown_why": None}}
    return json.loads(json.dumps(dict(good(), slab=dict(SLAB, grade=9), id=B, status="done", created="2026-01-01 00:00:02", card=who), default=float))


def good():
    return dict(judge({"front": face([cand("c", 1.0, 1.0, 9.0)]), "back": face()}), labels={}, grade={})


def wrong_ones():
    """每一個欄位（往下四層）換成別種東西；特徵那一大張表和背面（和正面同一個形狀）只換整個。"""
    out = []

    def walk(o, where):
        keys = list(o) if isinstance(o, dict) else range(min(len(o), 1))
        for k in keys:
            for bad in (None, 5, "x", [1], {"x": 1}) if isinstance(o[k], (dict, list)) else (None, [1], "9" if isinstance(o[k], (int, float)) else 5):
                out.append((where + (k,), bad))
            if len(where) < 3 and k not in ("features", "back") and isinstance(o[k], (dict, list)):
                walk(o[k], where + (k,))
    walk(stored(), ())
    return out


def changed(where, bad):
    o = r = stored()
    for k in where[:-1]:
        o = o[k]
    o[where[-1]] = bad
    return r


def pages(port, sids, cid):
    return [call(port, p)[0] for p in ["/api/cards", "/api/card/" + cid, "/api/history", "/api/calibration"] + ["/api/scan/" + s for s in sids]]


@pytest.mark.parametrize("text", ['{"faces": 5}', '{"faces": [1]}', '{"faces": null}', '{"faces": {"front": 3}}', '{"verdict": "x"}', '{"verdict": {"predicted": 5}}',
                                  '{"faces": {"front": {"ok": true, "candidates": 7}}}', '{"card": "Testmon"}', '{"created": 5}',
                                  '{"slab": {"in_slab": true, "grade": "9"}}', '{"verdict": {"predicted": {"low": "9"}}}', '{"verdict": {"sites": 5}}',
                                  '{"faces": {"front": {"candidates": [5]}}}', '{"verdict": {"blockers": [5]}}', '{"faces": {"front": {"sweep": 5}}}'])
def test_q039_one_result_of_the_wrong_shape_is_set_aside_and_the_rest_stay(home, http_, text):  # noqa: F811
    put(A, good()), put(B, good())
    one_card(A, B)
    f = store.ROOT / B / "result.json"
    f.write_text(text)
    cid = cards.overview()["cards"][0]["id"]
    assert pages(http_, [A, B], cid) == [200] * 6
    page = call(http_, "/api/card/" + cid)[1]
    s = {x["id"]: x for x in page["scan_list"]}
    assert s[A]["usable"] and s[B]["status"] == "lost" and s[B]["broken"] and any("結果檔壞了" in w for w in page["why"])
    assert page["merged"]["scans_used"] == [A]
    st = call(http_, "/api/scan/" + B)[1]
    assert st["state"] == "lost" and "壞了" in st["error"] and call(http_, "/api/scan/" + A)[1]["state"] == "done"
    assert (store.ROOT / B / "result.json.broken").read_text() == text and not f.exists()      # 留著，不刪
    phone_server.home_status()
    assert (read(home)["done_pct"], read(home)["error_pct"]) == (50.0, 50.0)


def test_q039_no_single_wrong_value_takes_the_other_cards_away(root, monkeypatch):  # noqa: F811
    """每一個欄位換成別種東西，一個一個試：別張卡、別次掃描都還在。"""
    put(A, good())
    first = cards.overview()["cards"][0]["id"]
    put(B, stored()), put(C, good())                                         # C：比較新的一次，會去找以前的來比
    cards.assign(B, {"new": True}), cards.assign(C, {"card": first})
    db, bad = cards.cards_file().read_text(), []
    monkeypatch.setattr(store, "_to_disk", lambda fd: None)                  # 幾百次：不等硬碟
    for where, value in wrong_ones():
        for f in (store.ROOT / B).glob("result.json*"):
            f.unlink()
        (store.ROOT / B / "result.json").write_text(json.dumps(changed(where, value)))
        cards.cards_file().write_text(db)
        cards._CACHE.pop(B, None), cards._MERGE.clear()
        try:
            assert first in [c["id"] for c in cards.overview()["cards"]] and cards.card_page(first)["estimate"]["hi"] is not None
            assert {A, C} <= {h["id"] for h in phone_server.history() if h["status"] == "done"}
            phone_server.status(A), phone_server.status(B), cards.calibration(), cards.real_grades(), scan.previous(B), scan.previous(C), store.export_csv(cards.real_grades(), cards.not_counted())
        except Exception as e:
            bad.append((where, value, "%s: %s" % (type(e).__name__, e)))
    assert not bad, "\n".join(map(str, bad))


def test_q039_results_with_fields_missing_or_empty_are_still_read(root):  # noqa: F811
    for r in ({}, {"faces": {}}, {"faces": {"front": None}, "verdict": None, "card": None, "slab": None}, {"faces": {"front": {"ok": False, "centering": None, "sweep": None}}}):
        (store.ROOT / A).mkdir(exist_ok=True)
        (store.ROOT / A / "result.json").write_text(json.dumps(r))
        assert store.load(A) == r and not store.broken(A)


def test_q039_a_side_that_is_null_does_not_stop_the_comparison(root, monkeypatch):  # noqa: F811
    r = good()
    put(A, dict(r, faces=dict(r["faces"], back=None))), put(B, good())
    monkeypatch.setattr(scan, "_cmp_one", lambda *a: ({"items": [], "counts": {}, "notes": []}, {}))
    assert [p["id"] for p in scan.previous(B)] == [A] and list(scan.compare(B)["compare"]["faces"]) == ["front"]


# ---------------------------------------------------------------- Q-040：重新計算沒有做完的那一次

def test_q040_a_scan_whose_recompute_did_not_finish_is_not_compared_with(root, monkeypatch):  # noqa: F811
    put(A, good()), put(B, good())
    monkeypatch.setattr(scan, "_cmp_one", lambda oid, old, nid, new, f, same: ({"items": [], "counts": {}, "notes": [], "old": [c["id"] for c in old["candidates"]]}, {}))
    assert [p["id"] for p in scan.previous(B)] == [A] and scan.compare(B)["compare"]["with"] == A
    store.mark_rerun(A, "queued")                                            # 還沒開始：舊的結果、圖都完整
    assert [p["id"] for p in scan.previous(B)] == [A]
    store.reset(A)                                                           # 圖清掉了，result.json 還是舊的
    assert scan.previous(B) == []
    for other in (None, A):
        with pytest.raises(store.Invalid):
            scan.compare(B, other)
    assert cards.overview() and one_card(A, B)["merged"]["scans_used"] == [B]
    store.clear_rerun(A)
    assert [p["id"] for p in scan.previous(B)] == [A] and scan.compare(B)["compare"]["with"] == A


def test_q040_a_scan_whose_recompute_did_not_finish_cannot_be_the_newer_side_either(root, http_, monkeypatch):  # noqa: F811
    put(A, good()), put(B, good())
    monkeypatch.setattr(scan, "_cmp_one", lambda *a: ({"items": [], "counts": {}, "notes": []}, {}))
    before = (store.ROOT / B / "result.json").read_bytes()
    store.mark_rerun(B, "running")
    assert call(http_, "/api/scan/%s/compare" % B, {"with": A})[0] == 404 and (store.ROOT / B / "result.json").read_bytes() == before
    store.clear_rerun(B)
    assert call(http_, "/api/scan/%s/compare" % B, {"with": A})[0] == 200


def test_q040_it_does_not_help_to_name_or_find_another_card_either(root, monkeypatch):  # noqa: F811
    put(A, dict(good(), slab={"in_slab": True, "cert": "T1"}))
    asked = []
    monkeypatch.setattr(scan.reference, "official_entry", lambda *a: asked.append(a) or {"id": "tst-1", "name": "Testmon"})
    assert scan._other_names(B, "1/9", "T1") == ["Testmon"] and scan._known_entries(B, "T1", "Testmon")
    r = dict(good(), slab=None)
    put(A, r)
    (store.ROOT / A / "img" / "front_original.jpg").write_bytes(JPG)
    monkeypatch.setattr(printmatch.reference, "_index", lambda: {})
    monkeypatch.setattr(printmatch.reference, "REFS", store.ROOT / "none")
    kinds = lambda: [t[0] for g in printmatch._groups("front", None, B) for t in g]
    assert kinds() == ["scan"]
    store.mark_rerun(A, "running")                                           # 算到一半停了：新的圖已經寫好、欄位還是舊的
    assert kinds() == [] and scan._other_names(B, "1/9", None) == [] and scan._known_entries(B, None, "Testmon") == []


# ---------------------------------------------------------------- Q-041：失敗的原因

SECRET = "/Users/somebody/cards/front.mov"
KINDS = [(OSError(errno.ENOSPC, "No space left on device", SECRET), "磁碟滿了"), (FileNotFoundError(2, "No such file", SECRET), "讀寫檔案"),
         (MemoryError(SECRET), "記憶體"), (RuntimeError("cannot open " + SECRET), "程式出錯"), (KeyError(SECRET), "程式出錯")]


@pytest.mark.parametrize("err,said", KINDS, ids=[type(e).__name__ + s for e, s in KINDS])
def test_q041_a_failure_never_tells_where_the_files_are(root, http_, monkeypatch, err, said):  # noqa: F811
    monkeypatch.setattr(phone_server, "relight_later", lambda sid: None)
    monkeypatch.setattr(scan, "run", lambda *a: (_ for _ in ()).throw(err))
    threading.Thread(target=phone_server.worker, daemon=True).start()
    sid = new_scan()
    phone_server.start(sid)
    assert until(lambda: phone_server.JOBS[sid]["state"] == "failed")
    outs = [call(http_, "/api/scan/" + sid)[1], call(http_, "/api/history")[1], (store.ROOT / sid / ".failed").read_text()]
    phone_server.JOBS.clear()
    outs += [call(http_, "/api/scan/" + sid)[1]]
    assert not any("somebody" in str(o) for o in outs) and all(said in str(o) and "計算失敗" in str(o) for o in outs)


@pytest.mark.parametrize("err,said", KINDS, ids=[type(e).__name__ + s for e, s in KINDS])
def test_q041_the_reason_kept_for_one_side_has_no_path_either(root, monkeypatch, err, said):  # noqa: F811
    sid = new_scan()
    monkeypatch.setattr(scan, "analyse_face", lambda *a, **k: (_ for _ in ()).throw(err))
    scan.run(sid)
    text = (store.ROOT / sid / "result.json").read_text()
    assert "somebody" not in text and said in json.loads(text)["faces"]["front"]["error"]


def test_q041_a_reason_stored_before_this_round_is_not_shown_with_its_path(root):  # noqa: F811
    sid = new_scan()
    store.fail_job(sid, "計算失敗（FileNotFoundError：[Errno 2] No such file: '%s'）" % SECRET)
    assert phone_server.status(sid)["error"] == phone_server.history()[0]["error"] == "計算失敗"
    store.fail_job(sid, "算這一筆的時候伺服器停掉了 2 次，先不再試")
    assert "停掉了 2 次" in phone_server.status(sid)["error"]


def test_q041_a_result_stored_before_this_round_does_not_send_its_paths(root, http_):  # noqa: F811
    r, bad = good(), "計算時出錯（FileNotFoundError：[Errno 2] No such file or directory: '%s'）" % SECRET
    low = "解析度不夠（20 px/mm）"                                            # 有斜線、不是路徑：一個字都不動
    front = dict(r["faces"]["front"], reference={"source": "x", "detail": {"id": "tst-1", "file": "/Users/somebody/refs/tst-1.jpg"}}, error=low,
                 sweep={"ok": False, "error": "掃光影片用不了：影片讀不出來：%s。請重拍" % SECRET}, warnings=["掃光影片用不了：影片讀不出來：%s。請重拍" % SECRET, low])
    back = dict(r["faces"]["back"], ok=False, error=bad)
    put(A, dict(r, faces={"front": front, "back": back}, ai={"front": {"error": "AI 第二意見失敗（OSError）：" + SECRET}}))
    out = call(http_, "/api/scan/" + A)[1]
    f, b = out["result"]["faces"]["front"], out["result"]["faces"]["back"]
    assert "somebody" not in json.dumps(out) and out["result"]["ai"]["front"]["error"] == "AI 第二意見失敗"
    assert f["reference"]["detail"]["file"] == "tst-1.jpg" and (f["sweep"]["error"], f["warnings"], f["error"]) == ("掃光影片用不了", ["掃光影片用不了", low], low)
    assert b["error"] == "計算時出錯"


def test_q041_the_ai_and_the_light_pictures_do_not_say_where_it_is_either(root, monkeypatch):  # noqa: F811
    monkeypatch.setattr(aijudge, "_provider", lambda *a: (_ for _ in ()).throw(FileNotFoundError(2, "No such file", SECRET)))
    assert "somebody" not in str(aijudge.available())
    sid = new_scan()
    monkeypatch.setattr(scan, "has_sweep_video", lambda *a: True)
    monkeypatch.setattr(scan.relight, "_scan_inputs", lambda *a, **k: (_ for _ in ()).throw(KeyError(SECRET)))
    scan.build_relight(sid, "front")
    assert "somebody" not in (scan.relight_dir(sid, "front") / "manifest.json").read_text()


def test_q041_a_full_disk_quota_is_a_full_disk():
    assert "磁碟滿了" in store.reason(OSError(errno.EDQUOT, "x"))


def test_q041_a_video_that_cannot_be_read_and_the_ai_do_not_say_where_it_is(root, tmp_path):  # noqa: F811
    v = tmp_path / "somebody.mov"
    v.write_bytes(b"x")
    with pytest.raises(ValueError) as e:                                     # scan._sweep 把這一句放進結果
        sweep.frames(v)
    assert str(e.value) == "影片讀不出來"
    try:
        raise FileNotFoundError(2, "No such file", SECRET)
    except FileNotFoundError as err:
        assert "somebody" not in aijudge.failed(err, {})["error"]


# ---------------------------------------------------------------- Q-042：寫摘要很慢

def test_q042_a_slow_summary_does_not_hold_up_the_queue_or_the_computing(home, monkeypatch):  # noqa: F811
    write, order = store.write_file, []

    def slow(f, tmp, text):
        if f == home:
            time.sleep(2.5)
        write(f, tmp, text)
    monkeypatch.setattr(store, "write_file", slow)
    monkeypatch.setattr(phone_server, "relight_later", lambda sid: None)
    monkeypatch.setattr(scan, "run", lambda sid, say=None: (order.append(sid), store.save(sid, result(sid))))
    t = threading.Thread(target=phone_server.worker, daemon=True)
    monkeypatch.setattr(phone_server, "_worker", [t])
    t.start()
    ids, t0 = [new_scan() for _ in range(3)], time.time()
    for sid in ids:
        phone_server.start(sid)
    assert until(lambda: all(phone_server.JOBS[s]["state"] == "done" for s in ids)) and time.time() - t0 < 2.4 and order == ids   # 以前每一筆多等 5 秒
    assert until(lambda: home.exists() and read(home)["done_pct"] == 100.0 and read(home)["worker"] == "idle")          # 最後是最新的狀態


def test_q042_a_slow_summary_does_not_hold_up_the_queue_after_a_failure(home, monkeypatch):  # noqa: F811
    """沒算成的那一筆也一樣：摘要一直寫不完，下一筆照樣算。"""
    write, go = store.write_file, threading.Event()
    monkeypatch.setattr(store, "write_file", lambda f, tmp, text: (go.wait(30) if f == home else None, write(f, tmp, text)))
    monkeypatch.setattr(phone_server, "relight_later", lambda sid: None)
    monkeypatch.setattr(scan, "run", lambda sid, say=None: 1 / 0 if sid == a else store.save(sid, result(sid)))
    t = threading.Thread(target=phone_server.worker, daemon=True)
    monkeypatch.setattr(phone_server, "_worker", [t])
    a, b = new_scan(), new_scan()
    t.start()
    try:
        phone_server.start(a), phone_server.start(b)
        assert until(lambda: phone_server.JOBS[b]["state"] == "done") and phone_server.JOBS[a]["state"] == "failed" and not go.is_set()
    finally:
        go.set()
    assert until(lambda: home.exists() and (read(home)["done_pct"], read(home)["error_pct"]) == (50.0, 50.0))


def test_q042_a_write_that_was_waiting_does_not_cover_the_stop(home, monkeypatch):  # noqa: F811
    monkeypatch.setattr(phone_server, "_stopping", [])
    monkeypatch.setattr(phone_server.signal, "signal", lambda *a: None)
    monkeypatch.setattr(phone_server.threading, "Timer", lambda *a: threading.Thread())
    ended = []
    monkeypatch.setattr(phone_server.os, "_exit", ended.append)
    phone_server._stop(15, None)
    phone_server.home_status()                                               # 背景那一次剛好排在後面
    assert ended == [0] and (read(home)["worker"], read(home)["stage"]) == ("stopped", "paused")


# ---------------------------------------------------------------- Q-043：重拍的那一次照印刷找到、看不到切邊

def by_print():
    """照印刷找到的那一面：四邊都確認不了，角和邊沒有檢查，置中不量。"""
    lost = dict(zone(judged=0.0), skip="edge")
    f = face(zones={w: lost for w in grade.CORNERS + grade.SIDES})
    return dict(f, print_match={"kind": "official", "lost": list(card.SIDES)}, centering=frameless.drop_lost(framed(3.0, 3.0), list(card.SIDES)))


@pytest.mark.parametrize("swap", [False, True], ids=["worn then print", "print then worn"])
def test_q043_real_whitening_survives_a_reshoot_that_could_not_see_the_corner(root, swap):  # noqa: F811
    worn = judge({"front": face([cand("worn", 62.0, 1.0, 9.0, where="TR")], zones={"TR": zone(whitened=2.0)}), "back": face()})
    alone = grade.card_merge([(A, worn)])["predicted"]
    assert alone["high"] <= 8
    blind = judge({"front": by_print(), "back": face()})
    (first, second), seen, not_seen = ((blind, worn), B, A) if swap else ((worn, blind), A, B)
    put(A, first), put(B, second)
    m = one_card(A, B)["merged"]
    site, = [s for s in m["sites"] if (s["face"], s["zone"], s["where"]) == ("front", "corner", "TR")]
    assert site["status"] == "decisive" and site["seen_in"] == [seen] and site["not_seen_in"] == [] and site["unseen_in"] == [not_seen]
    assert m["scans_used"] == [A, B] and m["predicted"]["high"] == alone["high"] == cards.overview()["cards"][0]["estimate"]["hi"]
    clean = judge({"front": face(), "back": face()})                         # 對照：那個角看得一樣清楚、沒有磨白的重拍，就不是確定的
    s, = [s for s in grade.card_merge([(A, worn), (B, clean)])["sites"] if (s["face"], s["zone"], s["where"]) == ("front", "corner", "TR")]
    assert s["status"] == "suspect" and s["not_seen_in"] == [B]
