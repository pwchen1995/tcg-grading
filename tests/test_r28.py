"""第 28 輪：同一張卡的不同張（編號、第幾張、手動合併和還原、分開、提醒），和 QA 的 Q-055（同一個位置、不同種類的傷分開列）。
全部用手做的結果（卡名、證書號碼都是編的），不跑管線、不讀 out/ 或 refs/、不連網。執行：python -m pytest -q tests/test_r28.py"""
import copy
import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

import phone_server
import test_blacklabel as T
import test_cards as C
import test_web as W
from tcg_grader import cards, grade, store


# ---------------------------------------------------------------- Q-055：同一個位置、兩次掃描、兩種傷

def _mark(i, kind, label=None, score=3.6, x=20.0, **more):
    """一次掃描，背面下邊同一個位置的一處記號；label = 你按的。"""
    f = T.face(cands=[T.cand("m%d" % i, x + 0.2 * i, 87.6, score, where="bottom", zone="edge", kind=kind, **more)])
    r = T.result(i, T.face(), f)
    if label:
        r["labels"] = {"back": {"m%d" % i: label}}
    return r


def _sites(*rs):
    m = grade.card_merge([(r["id"], r) for r in copy.deepcopy(rs)])
    return m, [s for s in m["sites"] if s["seen_in"]]


def test_q055_a_confirmed_whitening_does_not_hide_a_scratch_at_the_same_place():
    white, line = _mark(1, "whitening", "damage"), _mark(2, "scratch-like line")
    for rs in ((white, line), (line, white)):                                # 先後都一樣
        m, got = _sites(*rs)
        assert sorted((s["kind"], s["status"], len(s["seen_in"])) for s in got) == [("scratch-like line", "suspect", 1), ("whitening", "decisive", 1)], got
        assert m["counts"]["decisive"] == 1 and m["counts"]["suspect"] == 1 and len({s["key"] for s in m["sites"]}) == len(m["sites"])


def test_q055_both_confirmed_are_two_places_and_the_lower_cap_counts():
    small = dict(w_mm=0.5, h_mm=0.4, size_mm=0.5)
    _, one = _sites(_mark(1, "whitening", "damage", **small))
    m1 = _sites(_mark(1, "whitening", "damage", **small), _mark(2, "scratch-like line"))[0]
    m2, got = _sites(_mark(1, "whitening", "damage", **small), _mark(2, "scratch-like line", "damage"))
    assert [s["status"] for s in one] == ["decisive"] and [s["status"] for s in got] == ["decisive"] * 2 and m2["counts"]["decisive"] == 2
    assert m2["predicted"]["high"] <= 7 < m1["predicted"]["high"], (m1["predicted"], m2["predicted"])          # 刮痕也確認：8–9 掉到 7
    assert all("種類不一樣，另外列一處" in s["text"] for s in got)


def test_q055_a_clear_nick_is_not_downgraded_by_a_scan_that_saw_something_else_there():
    nick = _mark(1, "edge nick", score=5.0)
    assert _sites(nick, _mark(2, "edge nick", score=1.0))[1][0]["status"] == "decisive"
    _, got = _sites(nick, _mark(2, "scratch-like line"))
    assert {s["kind"]: s["status"] for s in got} == {"edge nick": "decisive", "scratch-like line": "suspect"}
    assert not any(s["not_seen_in"] or s["unseen_in"] or s["fold"] for s in got)          # 看到另一種的那一次，不是「看過、沒有東西」，也不是沒看清楚


def test_q055_same_kind_and_unconfirmed_pairs_are_merged_as_before():
    _, got = _sites(_mark(1, "whitening", "damage"), _mark(2, "edge nick"))               # 白邊和小缺口是同一種（切邊的磨白）
    assert [(s["status"], len(s["seen_in"])) for s in got] == [("decisive", 2)]
    _, got = _sites(_mark(1, "scratch-like line"), _mark(2, "pressure mark / line"))
    assert [(s["status"], s["promoted"]) for s in got] == [("decisive", True)]
    _, got = _sites(_mark(1, "whitening"), _mark(2, "scratch-like line"))                 # 都沒有確認過：照舊合成一處（看到兩次），分數的規則不變
    assert len(got) == 1


def test_q055_same_centre_keeps_two_keys_and_a_slab_or_a_doubtful_sighting_is_not_split():
    white, line = _mark(1, "whitening", "damage", x=20.2), _mark(2, "scratch-like line", x=20.0)
    m, got = _sites(white, line)                                                              # 中心完全一樣：兩處的 key 不可以撞名
    assert len(got) == 2 and len({s["key"] for s in m["sites"]}) == len(m["sites"])
    slab = [T.result(i, T.face(), T.face(cands=[T.cand("m%d" % i, 20, 87.6, 5.0, where="bottom", zone="edge", kind=k)]), slab=True) for i, k in ((1, "whitening"), (2, "scratch-like line"))]
    m, got = _sites(*slab)                                                                    # 隔著評級盒的規則不變：照舊一處
    assert m["through_slab"] and len(got) == 1
    see = lambda scan, kind, cat, **k: dict({"scan": scan, "face": "back", "cat": cat, "c": T.cand("x", 20, 87.6, 4.0, where="bottom", zone="edge", kind=kind)}, **k)
    sure, other = see("a", "whitening", "decisive"), see("b", "scratch-like line", "suspect")
    assert len(grade._split_kinds([sure, other])) == 2 and len(grade._split_kinds([sure, dict(other, doubt=True)])) == 1     # 掃光分不出來的那一筆留在原處


# ---------------------------------------------------------------- 收藏：手做的掃描

@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "scans"
    r.mkdir()
    monkeypatch.setattr(store, "ROOT", r)
    for name in ("_CACHE", "_MERGE"):
        monkeypatch.setattr(cards, name, {})
    monkeypatch.setattr(phone_server, "JOBS", {})
    monkeypatch.setattr(phone_server, "QUEUE", phone_server.queue.Queue())
    return r


def sid(n):
    return "20990101-%06d-aa%02d" % (100000 + n, n)


def put(root, n, name="Testmon", number="7/99", edges=None, confirmed=None, card=None, low=8, high=9, **more):
    """第 n 次掃描。edges = {面: (左邊佔幾 %, 上邊佔幾 %)}（誤差 0.3、量印刷框）；confirmed = 確認過的官方編號；card = 從哪一張卡的頁面掃的。"""
    C.mk(root, sid(n), name=name, number=number, low=low, high=high, text="%s–%s" % (low, high), cap=high, **more)
    p = root / sid(n) / "result.json"
    r = json.loads(p.read_text())
    for f, (lr, tb) in (edges or {}).items():
        r["faces"][f]["centering"]["axes"] = {a: {"pct": v, "sigma": 0.3, "source": "frame", "use": "cap"} for a, v in (("lr", lr), ("tb", tb))}
    if confirmed:
        r["card"]["identity"] = {"name": name, "number": confirmed, "confirmed_by": "number+name", "source_id": "zz-" + confirmed}
    p.write_text(json.dumps(r))
    if card:
        (root / sid(n) / "upload" / "meta.json").write_text(json.dumps({"card": card, "source": "web"}))
    return sid(n)


def shelf():
    return [(c["no"], c["scans"]) for c in cards.overview()["cards"]]


def disk():
    return json.loads(cards.cards_file().read_text())


# ---------------------------------------------------------------- C1：不照卡名併

def test_c1_the_same_card_scanned_from_home_is_a_new_entry_every_time(root):
    for n in (1, 2):
        put(root, n, confirmed="7/99", edges={"front": (50, 50), "back": (50, 50)})        # 卡名、編號、身分、四邊留白全部一樣
        cards.overview()
    put(root, 3, name="Other", number="1/9")
    assert shelf() == [(1, [sid(1)]), (2, [sid(2)]), (3, [sid(3)])]


def test_c1_a_scan_started_from_a_card_page_belongs_to_that_card_even_with_another_name(root):
    put(root, 1)
    put(root, 2, name="Other", number="1/9")
    cards.overview()
    put(root, 3, name="Misread", number=None, card="c001")
    assert shelf() == [(1, [sid(1), sid(3)]), (2, [sid(2)])]
    cards.merge("c001", "c002")                                                            # Nº 1 併進 Nº 2：舊的卡片頁拍的照樣找得到
    put(root, 4, card="c001")
    put(root, 5, card="c099")                                                              # 沒有這張卡（刪掉了）：新的一張，不會不見
    assert shelf() == [(2, [sid(2), sid(1), sid(3), sid(4)]), (3, [sid(5)])]


# ---------------------------------------------------------------- C8：收下就有編號，不再用第二次

@pytest.fixture
def http(root, monkeypatch):
    monkeypatch.setattr(cards, "RUNNING", lambda s: (phone_server.JOBS.get(s) or {}).get("state") in ("queued", "running"))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), phone_server.Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    yield "http://127.0.0.1:%d" % httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def _upload(http, card=None):
    s = C.call(http, "/api/scan", {})[1]["id"]
    (store.ROOT / s / "upload" / "front.jpg").write_bytes(b"\xff\xd8" + b"x" * 100)
    if card:
        assert C.call(http, "/api/scan/%s/file/meta" % s, {"card": card, "source": "app"})[0] == 200
    return s


def test_c8_the_number_is_there_the_moment_the_scan_is_accepted_and_again_when_it_is_done(root, http):
    s = _upload(http)
    st = C.call(http, "/api/scan/" + s)[1]
    assert st["state"] == "lost" and st["card"] is None and C.call(http, "/api/cards")[1]["cards"] == []     # 還在傳：還沒有編號，也不佔編號
    st = C.call(http, "/api/scan/%s/start" % s, {})[1]                                                      # 沒有工作執行緒：停在排隊
    assert st["card"] == {"id": "c001", "no": 1, "name": cards.NO_NAME, "first": True} and st["state"] == "queued"
    o = C.call(http, "/api/cards")[1]
    assert [(c["no"], c["busy"], c["tag"]) for c in o["cards"]] == [(1, True, "還在算")] and o["next"] == [] and o["next_no"] == 2
    phone_server.JOBS[s].update(state="running", step="正面：量置中")
    st = C.call(http, "/api/scan/" + s)[1]
    assert st["step"] == "Nº 1・正面：量置中" and st["doing"] == "正面：量置中" and st["card"]["no"] == 1           # app 的背景清單顯示 step；網頁用 doing
    C.mk(root, s, low=8, high=9, text="8–9")
    phone_server.JOBS[s]["state"] = "done"
    st = C.call(http, "/api/scan/" + s)[1]
    assert st["state"] == "done" and st["card"]["no"] == 1 and st["card"]["name"] == "Sylveon"
    again = _upload(http, card="c001")
    assert C.call(http, "/api/scan/%s/start" % again, {})[1]["card"] == {"id": "c001", "no": 1, "name": "Sylveon", "first": False}   # 從那張卡掃的：還是 Nº 1


def test_c8_a_scan_that_failed_keeps_its_number_and_is_not_called_still_computing(root, http):
    s = _upload(http)
    C.call(http, "/api/scan/%s/start" % s, {})
    phone_server.JOBS.clear()
    store.fail_job(s, "照片讀不出來")
    c = C.call(http, "/api/cards")[1]["cards"][0]
    assert (c["no"], c["busy"], c["tag"], c["bin"]) == (1, False, "沒有算成", "q") and "照片讀不出來" in c["why"][0]
    st = C.call(http, "/api/scan/" + s)[1]
    assert st["state"] == "failed" and st["card"]["no"] == 1


def test_c8_numbers_are_never_used_twice(root, http):
    for n in (1, 2, 3):
        put(root, n)
    cards.overview()
    for s in (sid(3), sid(1)):                                                              # 刪掉最後一張和第一張
        assert C.call(http, "/api/scan/%s/delete" % s, b"{}")[0] == 200
    put(root, 4)
    assert shelf() == [(2, [sid(2)]), (4, [sid(4)])]
    put(root, 5)
    cards.overview()
    cards.merge("c005", "c002")                                                             # 併掉的號碼也不給別張
    put(root, 6)
    assert [n for n, _ in shelf()] == [2, 4, 6] and disk()["next_no"] == 7
    put(root, 10, card="c002")
    cards.overview()
    assert cards.split("c002", sid(10))["no"] == 7                                          # 分出去：新的號碼
    cards.merge("c007", "c006")
    db = disk()
    db["next_no"] = 1                                                                       # 檔案被改壞：照用過的最大號碼接下去，併掉的（7）也算
    cards.cards_file().write_text(json.dumps(db))
    put(root, 7)
    assert [n for n, _ in shelf()] == [2, 4, 6, 8]


# ---------------------------------------------------------------- C2：第幾張、註記

def _copies():
    return {c["no"]: c["copy_text"] for c in cards.overview()["cards"]}


def test_c2_copies_are_counted_in_scan_order_and_never_renumbered(root):
    put(root, 1)
    put(root, 2, name="Other", number="1/9")
    assert _copies() == {1: None, 2: None}                                                  # 只有一張：不寫第幾張
    put(root, 3)
    put(root, 4, name="TESTMON", number="007/99")                                           # 大小寫、前面的 0 不算
    assert _copies() == {1: "第 1 張", 2: None, 3: "第 2 張", 4: "第 3 張"}
    store.delete(sid(1))
    cards.forget_scan(sid(1))
    assert _copies() == {2: None, 3: "第 2 張", 4: "第 3 張"}                                  # 刪掉第 1 張：後面的不往前補
    put(root, 5)
    assert _copies()[5] == "第 4 張"
    cards.merge("c004", "c003")
    cards.unmerge("c003", 4)
    assert _copies() == {2: None, 3: "第 2 張", 4: "第 3 張", 5: "第 4 張"}                     # 併了又還原：照舊


def test_c2_a_name_read_late_or_corrected_moves_the_card_to_the_right_group(root):
    put(root, 1)
    put(root, 2, name=None, number=None)
    put(root, 3)
    assert _copies() == {1: "第 1 張", 2: None, 3: "第 2 張"}
    cards.update_card("c002", {"name": "Testmon", "sub": "7/99"})
    assert _copies() == {1: "第 1 張", 2: "第 3 張", 3: "第 2 張"}


def test_c2_the_short_note_is_kept_and_checked(root):
    put(root, 1)
    put(root, 2)
    cards.overview()
    assert cards.update_card("c002", {"copy_note": "  左邊那張 "})["copy_note"] == "左邊那張"
    assert [(t["no"], t["copy_text"], t["copy_note"]) for t in cards.card_page("c001")["twins"]] == [(2, "第 2 張", "左邊那張")]
    with pytest.raises(store.Invalid):
        cards.update_card("c002", {"copy_note": "長" * 31})


# ---------------------------------------------------------------- C3：手動合併

def _two(root, **b):
    put(root, 1, low=9, high=10)
    put(root, 2, low=6, high=7, dmg=[("back", "TL")], **b)
    cards.overview()


def test_c3_the_plan_says_which_side_wins_and_changes_nothing(root):
    _two(root)
    cards.update_card("c001", {"note": "一號的筆記", "copy_note": "左邊", "stage": "send"})
    cards.update_card("c002", {"note": "二號的筆記", "psa": {"grade": 8, "cert": "0001"}})
    before = cards.cards_file().read_bytes()
    p = cards.merge_plan("c002", "c001")
    assert cards.cards_file().read_bytes() == before
    assert (p["into"]["no"], p["gone"]["no"], p["n_scans"], p["warn"]) == (1, 2, 2, [])
    rows = {r["what"]: (r["keep"], r["drop"]) for r in p["rows"]}
    assert rows["筆記"] == ("兩邊的，接在一起", None) and rows["這一張的註記"] == ("Nº 1 的「左邊」", None)
    assert rows["實際分數"] == ("Nº 2 的「PSA 8」", None) and rows["進度"] == ("Nº 2 的「PSA 回來了」", "Nº 1 的「值得送評」")
    c = cards.merge("c002", "c001")
    assert (c["no"], c["note"], c["copy_note"], c["psa"]["grade"], c["stage"]) == (1, "一號的筆記\n二號的筆記", "左邊", 8, "back")
    assert c["scans"] == [sid(1), sid(2)] and p["score"]["now"] == "PSA 8" and p["score"]["into"] == "預估 9–10" and p["score"]["gone"] == "PSA 8"


def test_c3_two_typed_grades_keep_the_one_merged_into_and_the_other_is_still_shown(root):
    _two(root)
    for cid, g in (("c001", 9), ("c002", 7)):
        cards.update_card(cid, {"psa": {"grade": g}})
    c = cards.merge("c002", "c001")
    assert c["psa"]["grade"] == 9 and c["frozen_estimate"]["text"] == "9–10"                    # 分數和當初存下來的預估是同一邊的
    assert [(j["no"], [d["what"] for d in j["dropped"]]) for j in c["joined"]] == [(2, ["實際分數", "當初存下來的預估"])]
    assert "PSA 7" in c["joined"][0]["dropped"][0]["drop"]


def test_c3_a_typed_grade_beats_one_read_from_a_label(root):
    put(root, 1, slab=dict(C.SLAB10, grade=9))
    put(root, 2)
    cards.overview()
    cards.update_card("c002", {"psa": {"grade": 8}})
    assert cards.card_page("c001")["psa"]["source"] == "label"
    assert cards.merge("c002", "c001")["psa"]["grade"] == 8
    assert [c["psa"]["grade"] for c in (lambda r: (r["card"], r["back"]))(cards.unmerge("c001"))] == [9, 8]


def test_c3_the_whole_card_score_is_combined_again_at_once_and_the_scans_are_not_touched(root, http):
    for i, r in enumerate((T.result(1, T.face(), T.face()), T.result(2, T.face(), T.face(cands=[T.cand("m2", 20, 87.6, 5.0, where="bottom", zone="edge", kind="edge nick")])))):
        d = root / sid(i + 1)
        (d / "upload").mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(dict(r, id=sid(i + 1), created=cards._id_time(sid(i + 1)), status="done", card={"name": "Testmon", "number": "7/99"})))
    one, two = cards.overview()["cards"]
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert one["merged"]["n_scans_used"] == two["merged"]["n_scans_used"] == 1 and one["merged"]["counts"]["decisive"] == 0 < two["merged"]["counts"]["decisive"]
    code, p = C.call(http, "/api/card/c002/merge", {"into": "c001", "dry": True})
    assert code == 200 and p["plan"]["into"]["no"] == 1 and len(cards.overview()["cards"]) == 2
    c = C.call(http, "/api/card/c002/merge", {"into": "c001"})[1]["card"]
    assert c["merged"]["n_scans_used"] == 2 and c["merged"]["counts"]["decisive"] > 0
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files                 # 每一次掃描的資料夾一個位元組都沒動
    page = C.call(http, "/api/card/c002")[1]
    assert page["id"] == "c001" and page["nos"] == [2] and [s["id"] for s in page["scan_list"]] == [sid(1), sid(2)]   # 貼紙上的 2：找得到它現在在的那張


def test_c3_merging_cards_that_look_different_warns_first(root):
    put(root, 1, confirmed="7/99", edges={"front": (50, 50)})
    put(root, 2, name="Other", number="1/9", confirmed="1/9", edges={"front": (60, 50)})
    cards.overview()
    warn = cards.merge_plan("c002", "c001")["warn"]
    assert len(warn) == 2 and "讀到的卡不一樣" in warn[0] and "差很多" in warn[1]


# ---------------------------------------------------------------- C4：還原、分開

def test_c4_undo_gives_back_both_entries_field_by_field(root, http):
    """併之前兩張各有筆記、註記、進度、寄出日期、填的分數、存下來的預估、自己取的卡名：併了再還原，收藏檔一個位元組都不差。"""
    _two(root, name="Testmon")
    put(root, 3, name="Other", number="1/9")
    cards.overview()
    cards.update_card("c001", {"note": "一號", "copy_note": "左邊", "stage": "sent", "sent_at": "2099-01-02 10:00"})
    cards.update_card("c002", {"note": "二號", "copy_note": "右邊", "name": "我取的", "psa": {"grade": 8, "cert": "0001"}})
    before = cards.cards_file().read_bytes()
    for frm, into in (("c002", "c001"), ("c001", "c002")):                                    # 兩個方向都一樣
        assert C.call(http, "/api/card/%s/merge" % frm, {"into": into})[0] == 200
        assert cards.cards_file().read_bytes() != before
        code, r = C.call(http, "/api/card/%s/unmerge" % into, {"no": int(frm[1:])})
        assert code == 200 and r["back"]["id"] == frm and r["card"]["id"] == into
        assert cards.cards_file().read_bytes() == before
    assert C.call(http, "/api/card/c001/unmerge", {})[0] == 400


def test_c4_what_was_added_after_the_merge_stays_with_the_card(root):
    _two(root)
    cards.update_card("c002", {"note": "二號"})
    c1, c2 = (copy.deepcopy(c) for c in disk()["cards"])
    cards.merge("c002", "c001")
    put(root, 4, card="c001")
    cards.update_card("c001", {"stage": "send"})
    r = cards.unmerge("c001", 2)
    new = {c["no"]: c for c in disk()["cards"]}
    assert new[2] == c2 and new[1]["scans"] == [sid(1), sid(4)] and new[1]["stage"] == "send" and new[1]["note"] == c1["note"] == ""
    assert r["card"]["joined"] == []


def test_c4_an_earlier_merge_can_be_undone_while_the_later_one_stays(root):
    for n in (1, 2, 3):
        put(root, n)
    cards.overview()
    for n in (1, 2, 3):
        cards.update_card("c00%d" % n, {"note": "%d 號" % n})
    before = {c["no"]: c for c in disk()["cards"]}
    cards.merge("c002", "c001")
    cards.merge("c003", "c001")
    cards.unmerge("c001", 2)
    c = {c["no"]: c for c in disk()["cards"]}
    assert c[2] == before[2] and c[1]["scans"] == [sid(1), sid(3)] and c[1]["note"] == "1 號\n3 號" and [j["from"]["no"] for j in c[1]["joined"]] == [3]
    cards.unmerge("c001", 3)
    after = {c["no"]: {k: v for k, v in c.items() if k != "updated"} for c in disk()["cards"]}
    assert after == {n: {k: v for k, v in c.items() if k != "updated"} for n, c in before.items()}


def test_c4_a_merge_of_a_merge_comes_back_in_two_steps(root):
    for n in (1, 2, 3):
        put(root, n)
    cards.overview()
    before = cards.cards_file().read_bytes()
    cards.merge("c003", "c002")
    middle = cards.cards_file().read_bytes()
    cards.merge("c002", "c001")
    assert cards.card_page("c003")["no"] == 1 and sorted(cards.card_page("c001")["nos"]) == [2, 3]
    cards.unmerge("c001", 2)
    assert cards.cards_file().read_bytes() == middle
    cards.unmerge("c002")
    assert cards.cards_file().read_bytes() == before


def test_c4_any_scan_can_be_moved_out_into_its_own_number(root, http):
    put(root, 1)
    cards.overview()
    put(root, 2, card="c001", edges={"front": (50, 50), "back": (50, 50)})
    cards.update_card("c001", {"note": "一號"})
    nc = C.call(http, "/api/card/c001/split", {"scan": sid(2)})[1]["card"]
    assert nc["no"] == 2 and nc["scans"] == [sid(2)] and shelf() == [(1, [sid(1)]), (2, [sid(2)])] and cards.card_page("c001")["note"] == "一號"
    put(root, 1, edges={"front": (50, 50), "back": (50, 50)})                                  # 留白一模一樣，可是你剛說過不是同一張：不提醒
    cards._CACHE.clear()
    assert cards.card_page("c001")["maybe_same"] == [] and cards.card_page("c001")["copy_text"] == "第 1 張"


# ---------------------------------------------------------------- C5：只提醒

NEAR = {"front": (55.0, 47.0), "back": (44.0, 52.0)}


def _maybe():
    return {c["no"]: [(m["no"], m["why"]) for m in c["maybe_same"]] for c in cards.overview()["cards"]}


def test_c5_the_same_margins_on_two_entries_of_a_print_are_suggested_on_both_and_never_merged(root):
    put(root, 1, edges=NEAR)
    put(root, 2, edges={"front": (55.6, 46.5), "back": (44.5, 51.2)})                            # 重掃的差
    put(root, 3, name="Other", number="1/9", edges=NEAR)                                         # 留白一樣，可是是別種卡
    put(root, 4)                                                                                 # 同一種，沒量到置中
    assert _maybe() == {1: [(2, "edges")], 2: [(1, "edges")], 3: [], 4: []} and len(shelf()) == 4
    cards.apart("c002", "c001")
    assert _maybe() == {1: [], 2: [], 3: [], 4: []}
    assert json.loads(cards.cards_file().read_text())["not_same"] == [[1, 2]]


def test_c5_different_margins_or_too_little_to_go_by_suggest_nothing(root):
    put(root, 1, edges=NEAR)
    put(root, 2, edges={"front": (62.0, 47.0), "back": (44.0, 52.0)})                            # 一個方向差很多
    put(root, 3, edges={"front": (55.0, 47.0)})                                                  # 只有一面、兩個方向：不夠說是同一張
    assert _maybe() == {1: [], 2: [], 3: []}


def test_c5_a_scan_inside_a_card_that_looks_different_is_pointed_out_and_can_be_settled(root):
    put(root, 1, edges=NEAR, confirmed="7/99")
    cards.overview()
    put(root, 2, edges={"front": (55.4, 46.7), "back": (44.3, 52.5)}, confirmed="7/99", card="c001")
    assert cards.card_page("c001")["odd_scans"] == []
    put(root, 3, edges={"front": (70.0, 47.0), "back": (44.0, 52.0)}, confirmed="7/99", card="c001")
    put(root, 4, edges=NEAR, name="Other", number="1/9", confirmed="1/9", card="c001")
    c = cards.card_page("c001")
    assert sorted((o["scan"], o["why"]) for o in c["odd_scans"]) == [(sid(3), "edges"), (sid(4), "print")] and len(c["scans"]) == 4     # 只提醒
    assert cards.update_card("c001", {"sure_same": True})["odd_scans"] == []
    put(root, 5, edges={"front": (30.0, 47.0), "back": (44.0, 52.0)}, confirmed="7/99", card="c001")
    assert [o["scan"] for o in cards.card_page("c001")["odd_scans"]] == [sid(5)]                   # 說過的不再問，之後掃的照樣看


def test_c5_with_only_two_scans_the_one_added_later_is_the_odd_one_so_the_sticker_keeps_its_number(root):
    put(root, 2, edges=NEAR)
    cards.overview()
    put(root, 1, edges={"front": (70.0, 47.0), "back": (44.0, 52.0)}, card="c001")                 # 掃得比較早，可是後來才放進這張
    assert cards.card_page("c001")["scans"] == [sid(2), sid(1)] and [o["scan"] for o in cards.card_page("c001")["odd_scans"]] == [sid(1)]


# ---------------------------------------------------------------- C6：舊的收藏檔

def test_c6_an_old_collection_loads_as_it_is_and_waiting_scans_get_numbers(root):
    for n in (1, 2, 3, 4):
        put(root, n)
    card = lambda no, ids, **m: dict({"id": "c%03d" % no, "no": no, "name": "Testmon", "sub": "7/99", "name_by": "scan", "scans": ids, "stage": "scanned",
                                      "sent_at": None, "psa": None, "note": "", "created": "2099-01-01 10:00:00", "updated": "2099-01-01 10:00:00"}, **m)
    old = {"version": 1, "next_no": 4, "cards": [card(1, [sid(1), sid(2)], note="舊的筆記"), card(3, [], note="沒有掃描了")], "tray": [sid(3), sid(4)],
           "migrated": {"at": "x", "grouped": [], "text": None}, "cert_split": []}
    text = json.dumps(old, ensure_ascii=False, indent=1)
    cards.cards_file().write_text(text)
    o = cards.overview()
    assert shelf() == [(1, [sid(1), sid(2)]), (3, []), (4, [sid(3)]), (5, [sid(4)])] and "tray" not in o      # 原本放一起的不自動拆，還沒歸位的各自有編號
    assert o["migrated"]["text"] == cards.NUMBERED_TEXT == disk()["migrated"]["text"]                            # 首頁講一次
    assert o["cards"][0]["note"] == "舊的筆記" and (cards.cards_file().parent / "cards.before-r28.json").read_text() == text
    new = disk()
    assert new["version"] == 1 and new["tray"] == [] and all(set(card(1, [])) <= set(c) for c in new["cards"])      # 舊的程式要的欄位都在，型別也一樣
    put(root, 5)
    cards.overview()
    assert (cards.cards_file().parent / "cards.before-r28.json").read_text() == text                             # 只留第一次的


def test_c6_a_broken_collection_comes_back_from_the_mirror_with_its_numbers_and_notes(root):
    for n in (1, 2, 3):
        put(root, n)
    cards.overview()
    cards.merge("c003", "c001")
    cards.update_card("c002", {"note": "二號"})
    good = disk()["cards"]
    cards.cards_file().write_text('{"version": 1, "cards": [')
    o = cards.overview()
    assert disk()["cards"] == good and o["migrated"]["text"] == cards.RESTORED_TEXT and o["migrated"]["backup"] == "cards.json.bak"


# ---------------------------------------------------------------- 修復（第 28 輪審查）：F1 第幾張只跟著自己那張卡

def _again(monkeypatch, n):
    """第 n 次掃描重新計算到一半的時候有人看收藏，再算完。回傳算到一半看到的。"""
    monkeypatch.setattr(cards, "RUNNING", lambda s: s == sid(n))
    store.mark_rerun(sid(n), "running")
    mid = _copies()
    store.clear_rerun(sid(n))
    monkeypatch.setattr(cards, "RUNNING", lambda s: False)
    return mid


def test_f1_recomputing_a_scan_changes_no_copy_number(root, monkeypatch):
    """重新計算的時候編號算沒讀到，只剩卡名：以前會換到別組，而且存起來就回不來。"""
    for n, name, number in ((1, "Testmon", "7/99"), (2, "Testmom", "7/99"), (3, "Testmon", "7/99"), (4, "Testmon", "8/99"), (5, "Zed", "1/9"), (6, "Zed", "2/9")):
        put(root, n, name=name, number=number)                                                # 2 號的卡名讀錯一個字；4 號同名、別的編號；5、6 號也是
    want = {1: "第 1 張", 2: "第 2 張", 3: "第 3 張", 4: None, 5: None, 6: None}
    assert _copies() == want
    for n in range(1, 7):
        before = cards.cards_file().read_bytes()
        assert _again(monkeypatch, n) == want and _copies() == want and cards.cards_file().read_bytes() == before, n


def test_f1_a_new_card_during_a_recompute_still_joins_the_right_group(root, monkeypatch):
    put(root, 1, number="7/99")
    put(root, 2, name="Testmom", number="8/99")
    cards.overview()
    monkeypatch.setattr(cards, "RUNNING", lambda s: s in (sid(1), sid(2)))
    for n in (1, 2):
        store.mark_rerun(sid(n), "running")
    put(root, 3, name="Testmon", number="8/99")                                               # 和 2 號同一個印刷；和 1 號只有卡名一樣
    cards.overview()
    for n in (1, 2):
        store.clear_rerun(sid(n))
    assert _copies() == {1: None, 2: "第 1 張", 3: "第 2 張"}


def test_f1_renaming_or_deleting_one_copy_leaves_the_others(root):
    for n in (1, 2, 3):
        put(root, n)
    cards.overview()
    store.delete(sid(1))
    cards.forget_scan(sid(1))
    cards.update_card("c003", {"name": "Other", "sub": "1/9"})
    assert _copies() == {2: "第 2 張", 3: None}
    put(root, 4, name="Other", number="1/9")
    put(root, 5)
    assert _copies() == {2: "第 2 張", 3: "第 1 張", 4: "第 2 張", 5: "第 4 張"}                 # 改名的那一張是新的那一組的第 1 張；原本的組號碼不補


def test_f1_a_number_read_later_moves_only_that_card_when_it_is_another_print(root):
    put(root, 1)
    put(root, 2, number=None)                                                                 # 只讀到卡名：先當同一組
    put(root, 3, number=None)
    assert _copies() == {1: "第 1 張", 2: "第 2 張", 3: "第 3 張"}
    put(root, 2, number="8/99")
    put(root, 3, number="7/99")
    assert _copies() == {1: "第 1 張", 2: None, 3: "第 3 張"}


@pytest.mark.parametrize("frm,into", [("c002", "c003"), ("c003", "c002"), ("c001", "c005"), ("c005", "c001")])
def test_f1_a_wrong_merge_undone_changes_no_copy_number_at_all(root, frm, into):
    """兩張 Testmon、兩張 Zed、一張什麼都沒讀到：併錯、看過收藏、還原，檔案一個位元組都不差。"""
    for n, name, number in ((1, "Testmon", "7/99"), (2, "Testmon", "7/99"), (3, "Zed", "5/9"), (4, "Zed", "5/9"), (5, None, None)):
        put(root, n, name=name, number=number)
    cards.overview()
    before, seen = cards.cards_file().read_bytes(), _copies()
    cards.merge(frm, into)
    mid = _copies()
    assert {k: v for k, v in mid.items() if k not in (int(frm[1:]), int(into[1:]))} == {k: v for k, v in seen.items() if k not in (int(frm[1:]), int(into[1:]))}
    cards.unmerge(into)
    assert _copies() == seen and cards.cards_file().read_bytes() == before


def test_f1_a_name_corrected_after_a_merge_keeps_its_new_copy_number_after_the_undo(root):
    for n, name in ((1, "Testmon"), (2, "Testmon"), (3, "Zed")):
        put(root, n, name=name, number="7/99" if n < 3 else "5/9")
    cards.overview()
    cards.merge("c002", "c001")
    cards.update_card("c001", {"name": "Zed", "sub": "5/9"})
    assert _copies() == {1: "第 2 張", 3: "第 1 張"}
    cards.unmerge("c001")
    assert _copies() == {1: "第 2 張", 2: "第 2 張", 3: "第 1 張"}


def test_f1_after_an_undo_no_two_cards_share_a_copy_number(root):
    put(root, 1, number=None)
    put(root, 2, name=None, number=None)
    put(root, 3, name=None, number=None)
    cards.overview()
    cards.merge("c001", "c002")                                                               # 2 號什麼都沒讀到：併了以後是 1 號的「第 1 張」
    cards.update_card("c002", {"name": "Testmon", "sub": "7/99"})
    cards.unmerge("c002")
    assert _copies() == {1: "第 1 張", 2: "第 2 張", 3: None}
    cards.merge("c003", "c002")
    cards.unmerge("c002")
    assert _copies() == {1: "第 1 張", 2: "第 2 張", 3: None}


def test_f1_a_copy_number_given_after_the_merge_goes_with_the_scan_that_earned_it(root):
    put(root, 1)
    for n in (2, 3):
        put(root, n, name=None, number=None)
    cards.overview()
    cards.merge("c003", "c002")
    put(root, 3)                                                                              # 併進來的那一次重新計算後讀到了
    assert _copies() == {1: "第 1 張", 2: "第 2 張"}
    cards.unmerge("c002")
    assert _copies() == {1: "第 1 張", 2: None, 3: "第 3 張"}                                    # 2 號還是什麼都沒讀到
    cards.merge("c003", "c002")
    put(root, 4, card="c002")                                                                # 又掃的一次留在 2 號，第幾張跟著
    seen = _copies()[2]
    cards.unmerge("c002")
    assert _copies()[2] == "第 4 張" and seen == "第 3 張"


def test_f1_a_rescan_after_the_merge_that_gave_the_copy_number_keeps_it_after_the_undo(root):
    put(root, 1)
    for n in (2, 3):
        put(root, n, name=None, number=None)
    cards.overview()
    cards.merge("c003", "c002")
    put(root, 4, card="c002")
    assert _copies() == {1: "第 1 張", 2: "第 2 張"}
    cards.unmerge("c002")
    assert _copies() == {1: "第 1 張", 2: "第 2 張", 3: None}


def test_f1_a_correction_he_typed_counts_even_when_one_scan_has_no_result(root):
    for n in (1, 2, 3):
        put(root, n)
    cards.overview()
    put(root, 4, card="c003")
    cards.overview()
    store.mark_rerun(sid(4), "running")                                                       # 重新計算被中斷：一直沒有結果
    assert _copies()[3] == "第 3 張"
    cards.update_card("c003", {"name": "Other", "sub": "1/9"})
    assert _copies() == {1: "第 1 張", 2: "第 2 張", 3: None}


def test_f1_the_first_open_during_a_recompute_waits_for_that_scan(root, monkeypatch):
    put(root, 1, number="7/99")
    put(root, 2, number="8/99")
    cards.overview()
    db = disk()
    del db["copies"], db["cards"][0]["copy"], db["cards"][1]["copy"]                           # 上線前的檔案
    cards.cards_file().write_text(json.dumps(db))
    _again(monkeypatch, 1)
    assert _copies() == {1: None, 2: None} and disk()["cards"][0]["copy"]["of"] != disk()["cards"][1]["copy"]["of"]


# ---------------------------------------------------------------- F2–F9

def test_f2_two_certificates_are_said_before_and_after_the_merge(root):
    _two(root)
    for cid, cert in (("c001", "AAA"), ("c002", "BBB")):
        cards.update_card(cid, {"psa": {"grade": 8, "cert": cert}})
    p = cards.merge_plan("c002", "c001")
    assert p["warn"] == ["兩張的證書號碼不一樣：不會是同一張"]
    assert {r["what"]: (r["keep"], r["drop"]) for r in p["rows"]}["實際分數"] == ("Nº 1 的「PSA 8・證書 AAA」", "Nº 2 的「PSA 8・證書 BBB」")
    c = cards.merge("c002", "c001")
    assert c["psa"]["cert"] == "AAA" and [d["drop"] for d in c["joined"][0]["dropped"] if d["what"] == "實際分數"] == ["Nº 2 的「PSA 8・證書 BBB」"]


def test_f2_a_typed_certificate_is_compared_with_one_on_a_label(root):
    put(root, 1, slab=dict(C.SLAB10, cert="0001"))
    put(root, 2)
    put(root, 3, slab=dict(C.SLAB10, cert="0002"))
    cards.overview()
    cards.update_card("c002", {"psa": {"grade": 10, "cert": "0002"}})
    assert cards.merge_plan("c002", "c001")["warn"] == ["兩張的證書號碼不一樣：不會是同一張"] == cards.merge_plan("c003", "c001")["warn"]
    assert cards.merge_plan("c003", "c002")["warn"] == []


def test_f3_a_merge_does_not_answer_an_open_question_about_another_scan(root):
    put(root, 1, edges=NEAR, confirmed="7/99")
    cards.overview()
    put(root, 2, name="Other", number="1/9", confirmed="1/9", card="c001")                      # 放錯的一次：正在提醒，還沒回答
    put(root, 3, edges={"front": (70.0, 47.0), "back": (44.0, 52.0)}, confirmed="7/99")
    cards.overview()
    c = cards.merge("c002", "c001")
    assert [(o["scan"], o["why"]) for o in c["odd_scans"]] == [(sid(2), "print")]              # 3 號是你剛說的：不再問；2 號照樣問
    c = cards.update_card("c001", {"sure_same": True})
    put(root, 4, confirmed="7/99")
    cards.overview()
    assert c["odd_scans"] == [] and cards.merge("c003", "c001")["odd_scans"] == []              # 回答過的，再併也不重問


def test_f3_a_scan_still_computing_at_the_merge_is_looked_at_when_it_is_done(root, monkeypatch):
    put(root, 1, edges=NEAR, confirmed="7/99")
    cards.overview()
    put(root, 2, name="Other", number="1/9", confirmed="1/9", card="c001")
    put(root, 3, edges=NEAR, confirmed="7/99")
    monkeypatch.setattr(cards, "RUNNING", lambda s: s == sid(2))
    store.mark_rerun(sid(2), "running")
    cards.overview()
    cards.merge("c002", "c001")
    store.clear_rerun(sid(2))
    assert [o["scan"] for o in cards.card_page("c001")["odd_scans"]] == [sid(2)]
    cards.update_card("c001", {"sure_same": True})
    put(root, 4, edges=NEAR, confirmed="7/99")
    store.mark_rerun(sid(2), "running")                                                       # 回答過的，併的時候剛好又在算：不重問
    cards.overview()
    cards.merge("c003", "c001")
    store.clear_rerun(sid(2))
    assert cards.card_page("c001")["odd_scans"] == []


def test_f4_splitting_a_merged_card_back_out_gives_its_sticker_number_back(root):
    for out, want in ((1, 2), (2, 1)):                                                        # 分出去的是併進來的那一次，或原本的那一次：都回到原本的兩張
        root2 = root.parent / ("r%d" % out) / "scans"
        root2.mkdir(parents=True)
        store.ROOT = root2
        put(root2, 1, edges=NEAR)
        put(root2, 2, edges=NEAR)
        cards.overview()
        cards.update_card("c002", {"note": "二號"})
        cards.merge("c002", "c001")
        c = cards.split("c001", sid(3 - out))
        assert c["no"] == want and [(x["no"], x["note"]) for x in cards.overview()["cards"]] == [(1, ""), (2, "二號")] and disk()["next_no"] == 3
        assert cards.card_page("c002")["scans"] == [sid(2)] and cards.card_page("c001")["maybe_same"] == []        # 貼紙上的 2 是原本那一張；你說了不是同一張，不再提醒


def test_f4_part_of_a_merged_card_gets_a_new_number_and_the_rest_keeps_the_sticker(root):
    put(root, 1)
    put(root, 2)
    cards.overview()
    put(root, 3, card="c002")
    cards.overview()
    cards.merge("c002", "c001")
    assert cards.split("c001", sid(3))["no"] == 3 and cards.card_page("c002")["id"] == "c001"     # 2 號的另一次還在這張
    assert cards.split("c001", sid(2))["no"] == 2 and shelf() == [(1, [sid(1)]), (2, [sid(2)]), (3, [sid(3)])]


def test_f5_notes_joined_past_the_limit_can_still_be_edited_but_not_grow(root):
    _two(root)
    for cid in ("c001", "c002"):
        cards.update_card(cid, {"note": cid + "長" * 1500, "copy_note": cid + "短" * 20})
    c = cards.merge("c002", "c001")
    for key in ("note", "copy_note"):
        text = c[key]
        assert cards.update_card("c001", {key: text.replace("長", "改").replace("短", "改")})[key] != text
        with pytest.raises(store.Invalid):
            cards.update_card("c001", {key: text + "長"})
        cards.update_card("c001", {key: "短"})
        with pytest.raises(store.Invalid):
            cards.update_card("c001", {key: text})                                             # 改短以後：照一般的上限


def test_f6_a_scan_deleted_while_the_collection_is_read_does_not_break_the_others(root, monkeypatch):
    put(root, 1)
    (root / sid(2) / "upload").mkdir(parents=True)
    real = store.upload

    def upload(s, slot):
        if s == sid(2):
            raise store.NotFound("沒有這筆掃描")
        return real(s, slot)
    monkeypatch.setattr(store, "upload", upload)
    assert cards.accept(sid(1))["no"] == 1 and shelf() == [(1, [sid(1)])]


def test_f7_reading_the_collection_in_the_middle_of_a_delete_leaves_no_empty_card(root, http, monkeypatch):
    put(root, 1)
    put(root, 2)
    cards.overview()
    real, reader = store.delete, threading.Thread(target=cards.overview)

    def delete(s):
        real(s)
        reader.start()
        reader.join(0.5)                                                                      # 以前：這時候看得到，空的卡就留下來了
    monkeypatch.setattr(store, "delete", delete)
    assert C.call(http, "/api/scan/%s/delete" % sid(1), b"{}")[0] == 200
    reader.join(5)
    assert not reader.is_alive() and shelf() == [(2, [sid(2)])]


@pytest.mark.parametrize("deep", [False, True])
def test_f8_one_damaged_merge_record_does_not_lose_the_others(root, deep):
    for n in (1, 2, 3, 4):
        put(root, n)
    cards.overview()
    for frm, into in ((("c003", "c002"), ("c004", "c002"), ("c002", "c001")) if deep else (("c002", "c001"), ("c003", "c001"), ("c004", "c001"))):
        cards.merge(frm, into)
    db = disk()
    js = db["cards"][0]["joined"]
    (js[0]["from"]["joined"] if deep else js)[0]["into"] = "壞掉"
    cards.cards_file().write_text(json.dumps(db))
    put(root, 5)
    cards.overview()
    cards.update_card("c001", {"note": "存一次"})                                              # 寫回去以後也在
    left = (2, 4) if deep else (3, 4)
    assert sorted(x["no"] for x in cards._joined(disk()["cards"][0])) == list(left) and all(cards.card_page("c%03d" % n)["no"] == 1 for n in left)
    assert cards.unmerge("c001", left[0])["back"]["no"] == left[0]


# ---------------------------------------------------------------- 審查時改壞也沒有測試發現的規則

def test_numbers_come_back_from_the_mirror_when_the_file_is_gone(root):
    for n in (1, 2, 3):
        put(root, n)
    cards.overview()
    store.delete(sid(1))
    cards.forget_scan(sid(1))
    good = disk()["cards"]
    cards.cards_file().unlink()
    assert shelf() == [(2, [sid(2)]), (3, [sid(3)])] and disk()["cards"] == good                  # 沒有備份的話會從 1 號重編


def test_a_mirror_or_a_number_lookup_that_fails_does_not_stop_him(root, http, monkeypatch):
    real = store.write_file

    def write(f, tmp, text):
        if f == cards.mirror_file():
            raise OSError("磁碟滿了")
        real(f, tmp, text)
    monkeypatch.setattr(store, "write_file", write)
    put(root, 1)
    assert cards.overview()["cards"][0]["no"] == 1 and cards.update_card("c001", {"note": "x"})["note"] == "x"
    s = _upload(http)

    def broken(s):
        raise RuntimeError("收藏出問題")
    monkeypatch.setattr(cards, "accept", broken)
    code, st = C.call(http, "/api/scan/%s/start" % s, {})
    assert code == 200 and st["state"] == "queued" and st["card"] is None                      # 掃描照樣收下


def test_a_scan_waiting_to_be_resumed_after_a_restart_keeps_its_number(root):
    (root / sid(1) / "upload").mkdir(parents=True)
    (root / sid(1) / "upload" / "front.jpg").write_bytes(b"x")
    assert shelf() == []                                                                     # 還在傳
    store.put_job(sid(1))                                                                    # 收下了（.job），伺服器重開、還沒排回去
    assert shelf() == [(1, [sid(1)])]


def test_the_copy_of_the_old_file_is_never_overwritten(root):
    put(root, 1)
    cards.overview()
    keep = cards.cards_file().parent / "cards.before-r28.json"
    keep.write_text("第一次的")
    db = disk()
    del db["copies"]                                                                         # 舊的伺服器重建過的檔案
    cards.cards_file().write_text(json.dumps(db))
    cards.overview()
    assert keep.read_text() == "第一次的"


def test_merge_takes_what_only_the_other_side_has(root):
    _two(root, name="Testmon")
    cards.update_card("c002", {"name": "我取的", "sub": "0/0", "stage": "sent", "sent_at": "2099-01-02 10:00"})
    cards.update_card("c001", {"stage": "send"})
    db = disk()
    db["cards"][1].update(label_off=True, read_pick={"use": [None, "7/99"], "said": [[None, "7/99"]]})
    cards.cards_file().write_text(json.dumps(db))
    want = db["cards"][1]
    assert want["frozen_estimate"]["text"] == "6–7"
    cards.merge("c002", "c001")
    got = disk()["cards"][0]
    for k in ("name", "name_by", "sub", "sub_by", "stage", "sent_at", "label_off", "read_pick", "frozen_estimate"):
        assert got[k] == want[k], k


def test_the_saved_estimate_goes_with_the_grade_that_is_kept(root):
    _two(root)
    cards.update_card("c001", {"stage": "sent"})                                              # 兩邊都存了當初的預估
    cards.update_card("c002", {"psa": {"grade": 7}})
    c = cards.merge("c002", "c001")
    assert c["psa"]["grade"] == 7 and disk()["cards"][0]["frozen_estimate"]["text"] == "6–7"


def test_undo_does_not_leave_a_label_grade_of_the_other_card_behind(root):
    put(root, 1)
    put(root, 2, slab=dict(C.SLAB10, grade=9))
    cards.overview()
    put(root, 3, slab=dict(C.SLAB10, grade=10), card="c002")
    cards.overview()
    cards.merge("c002", "c001")
    store.delete(sid(3))
    cards.forget_scan(sid(3))                                                                 # 併了以後標籤分數從 10 變 9：不是你改的
    r = cards.unmerge("c001")
    assert r["card"]["psa"] is None and r["card"]["stage"] == "scanned"


def test_merge_never_lists_a_scan_twice(root):
    _two(root)
    db = disk()
    db["cards"][1]["scans"].append(sid(1))                                                   # 檔案被改壞：同一次掃描在兩張卡
    out = cards._join(db["cards"][0], db["cards"][1], "x")
    assert out["scans"] == [sid(1), sid(2)]


def test_undo_does_not_bring_back_deleted_scans_or_keep_the_label_grade(root):
    put(root, 1)
    put(root, 2, slab=dict(C.SLAB10, grade=9))
    cards.overview()
    for n, cid in ((3, "c001"), (4, "c002")):
        put(root, n, card=cid)
    cards.overview()
    cards.merge("c002", "c001")
    assert cards.card_page("c001")["psa"]["grade"] == 9
    for n in (3, 4):
        store.delete(sid(n))
        cards.forget_scan(sid(n))
    cards.unmerge("c001")
    a, b = disk()["cards"]
    assert (a["scans"], a["psa"], a["stage"]) == ([sid(1)], None, "scanned") and (b["scans"], b["psa"]["grade"]) == ([sid(2)], 9)


def test_hints_stay_quiet_when_any_reason_speaks_against_them(root):
    far = {"front": (55.0, 47.0), "back": (44.0, 57.5)}                                        # 三個方向一樣、一個差 3 倍誤差以上：不說是同一張
    a, b = ({"axes": {f: {"lr": [x, .3, "frame"], "tb": [y, .3, "frame"]} for f, (x, y) in e.items()}} for e in (NEAR, far))
    score, z = cards._compare(a, b)
    assert z > cards.APART_Z and cards._why_same([a], [b]) is None and cards._why_same([a], [a]) == "edges"
    b["axes"]["back"]["tb"][2] = "text"                                                      # 量法不一樣的那個方向不比
    assert cards._compare(a, b)[1] == 0
    wide = {"axes": {f: {k: [v[0] + 6, v[1], "text"] for k, v in ax.items()} for f, ax in a["axes"].items()}}
    assert cards._compare(a, wide) == (0.0, 0.0)


def test_one_far_side_outvotes_any_number_of_matching_ones(root, monkeypatch):
    monkeypatch.setattr(cards, "ALIKE_LOG10", -99)                                            # 就算像的程度過了：有一個方向差太多還是不說
    a, b = ({"axes": {"front": {"lr": [x, .3, "frame"]}}} for x in (50.0, 60.0))
    assert cards._why_same([a], [b]) is None


def test_not_the_same_is_remembered_after_either_side_is_merged(root):
    put(root, 1, edges=NEAR)
    put(root, 2, edges=NEAR)
    put(root, 3, edges=NEAR)
    cards.overview()
    cards.apart("c001", "c002")
    cards.merge("c002", "c003")                                                              # 2 號併進 3 號：1 和 3 也不再問
    assert _maybe() == {1: [], 3: []}


def test_same_print_needs_a_full_number_or_the_same_name(root):
    p = lambda number, name, source=None: {"game": None, "number": number, "name": name, "source": source}
    assert cards._same_print(p("7/99", "testmon"), p("7/99", "testmom"))
    assert not cards._same_print(p("7/99", "testmon", "a-7"), p("7/99", "testmon", "b-7"))
    assert not cards._same_print(p("7", "testmon"), p("7", "other")) and cards._same_print(p("7", "testmon"), p("7", "testmon"))


def test_bad_counters_and_bad_prints_in_the_file_are_repaired(root):
    put(root, 1)
    put(root, 2)
    cards.overview()
    for bad in ("x", {"1": 0}, {"1": "2"}):
        db = disk()
        db["copies"] = bad
        db["cards"][0]["copy"]["print"] = ["x"]
        cards.cards_file().write_text(json.dumps(db))
        assert _copies() == {1: "第 1 張", 2: "第 2 張"}
    put(root, 3)
    assert _copies()[3] == "第 3 張"                                                          # 不會和 2 號撞


def test_undo_works_when_the_copy_field_was_damaged_after_the_merge(root):
    for n in (1, 2):
        put(root, n)
    cards.overview()
    cards.merge("c002", "c001")
    db = disk()
    db["cards"][0]["copy"] = "壞掉"
    cards.cards_file().write_text(json.dumps(db))
    put(root, 3, card="c001")
    cards.unmerge("c001")
    assert _copies() == {1: "第 1 張", 2: "第 2 張"} and shelf() == [(1, [sid(1), sid(3)]), (2, [sid(2)])]


def test_a_damaged_result_does_not_put_a_damaged_print_in_the_file(root):
    put(root, 1)
    p = root / sid(1) / "result.json"
    r = json.loads(p.read_text())
    r["card"].update(official_id=7, verified=True)
    p.write_text(json.dumps(r))
    cards.overview()
    assert disk()["cards"][0]["copy"]["print"]["source"] is None and cards._tolerate(disk()) == []
    put(root, 2)
    assert _copies() == {1: "第 1 張", 2: "第 2 張"} and disk()["next_no"] == 3                   # 收藏檔照常存


def test_bad_requests_are_refused_and_change_nothing(root, http):
    put(root, 1)
    put(root, 2)
    cards.overview()
    before = cards.cards_file().read_bytes()
    for path, body in (("merge", {"into": "c001", "dry": True}), ("merge", {"into": "c001"}), ("apart", {"other": "c001"}), ("apart", {"other": 2}), ("apart", {}),
                       ("unmerge", {"no": "2"}), ("unmerge", {"no": True})):
        assert C.call(http, "/api/card/c001/" + path, body)[0] == 400, (path, body)
    assert cards.cards_file().read_bytes() == before
    cards.merge("c001", "c002")
    assert C.call(http, "/api/card/c002/unmerge", {"no": True})[0] == 400 and len(shelf()) == 1    # true 不是 1 號


def test_an_empty_card_with_only_a_short_note_is_kept(root):
    put(root, 1)
    cards.overview()
    cards.update_card("c001", {"copy_note": "左邊"})
    store.delete(sid(1))
    cards.forget_scan(sid(1))
    assert shelf() == [(1, [])]


# ---------------------------------------------------------------- 頁面

PAGE = """
const cardImg = () => null, tileSrcs = () => [], slabLabel = () => null, gstamp = () => null, worstOf = () => null, numText = (t) => t, redrawCard = () => {}, splitAsk = (c, s) => OUT.push('split ' + s.id), cropCorners = () => null, scanOut = () => null;
const OUT = [], POST = [], location = {hash: '#/card/c002'}, COL = {home: {}, card: {}}, V = {};
const put = (el, ...k) => { el.kids = k.flat(3).filter((x) => x != null && x !== false); }, errBox = (e) => h('p', {}, e.error), toast = (t) => OUT.push(t), reloadCard = (id) => OUT.push('reload ' + id), hideDrawer = () => OUT.push('close'), replaceTo = (x) => OUT.push(x);
let drawer = null; const openDrawer = (c, ...k) => { drawer = h('div', {class: c}, k); drawer.isConnected = true; find(drawer, (x) => cls(x) === 'mg').forEach((x) => { x.isConnected = true; }); };
let plan = null; const api = async (p, body) => { POST.push([p, body]); return body && body.dry ? {plan} : {card: {id: 'c002', no: 2}}; };
const tick = () => new Promise((r) => setTimeout(r, 0));
const press = async (n, word) => { const b = find(n, (x) => x.tag === 'button' && txt(x).includes(word))[0]; (b.attrs.onclick || b.listeners.click)({currentTarget: b}); await tick(); await tick(); };
"""


@W.needs_node
def test_page_a_sticker_number_finds_its_card_even_after_a_merge():
    got = W.run_async(["findCards"], """
      const d = {next_no: 9, cards: [{no: 2, nos: [5], name: 'Gengar', label_short: 'TRI 94/102'}, {no: 3, nos: [], name: 'Umbreon ex', sub: 'MEP 110', copy_note: '左邊那張'}, {no: 4, nos: [], name: 'Gengar', label_short: 'TRI 94/102'}]};
      const f = (q) => { const r = findCards(d, q); return [r.list.map((c) => c.no), r.say]; };
      return ['3', 'Nº 3', '#3', '5', 'gengar', '左邊', '110', '7', '99', 'xx', '94/102'].map(f);""", PAGE)
    assert got[:3] == [[[3], None]] * 3 and got[3] == [[2], "Nº 5 併進 Nº 2 了"]
    assert got[4] == [[2, 4], None] and got[5] == [[3], None]
    assert got[6] == [[3], "還沒有 Nº 110。卡名或卡號裡有 110 的："]                            # 卡號剛好是這個數字：講清楚不是編號
    assert got[7] == [[], "Nº 7 已經不在收藏裡了（刪掉的號碼不會再用）"] and got[8] == [[], "還沒有 Nº 99"] and got[9] == [[], "找不到「xx」"] and got[10] == [[2, 4], None]


@W.needs_node
def test_page_every_tile_and_row_shows_the_number_first_then_which_copy_and_the_note():
    got = W.run_async(["gridTile", "listRow"], """
      const c = {id: 'c012', no: 12, name: 'Gengar', copy_text: '第 2 張', copy_note: '盒子裡的', maybe_same: [{no: 10}], tag: '待決定', bin: 'q'};
      return [txt(find(gridTile(c), (x) => cls(x) === 'gt-no')[0]), txt(find(listRow(c), (x) => cls(x) === 'cr-main')[0]), txt(find(gridTile({id: 'c1', no: 1, name: 'A'}), (x) => cls(x) === 'gt-no')[0])];""", PAGE)
    assert got == ["Nº12第 2 張・盒子裡的可能和 Nº 10 同一張", "Nº12Gengar第 2 張・盒子裡的 可能和 Nº 10 同一張待決定", "Nº1"]
    send = W.fn("sendPage")
    assert "noTag(c)" in send and "copyOf(c)" in send and "cardWho(c)" in send and "noTag(c)" in W.fn("historyPage")


@W.needs_node
def test_page_the_number_is_big_while_it_computes_and_on_the_card_right_after():
    got = W.run_async(["progressView", "noBar", "copyOf", "noteDrawer"], """
      const v = progressView(), no = () => find(v.node, (x) => cls(x) === 'bench-no')[0];
      v.card(null); const before = no().hidden; v.card({no: 66, first: true}); const first = [no().hidden, txt(no())]; v.card({no: 12, first: false});
      v.step('正面：量置中', 3);
      location.hash = '#/card/c066/at/x1'; const bar = txt(noBar({no: 66, scans: ['x1']})), again = txt(noBar({no: 12, scans: ['x1', 'x2']}));
      location.hash = '#/card/c066'; return [before, first, txt(no()), bar, again, txt(noBar({no: 66, scans: ['x1'], copy_text: '第 2 張'}))];""", PAGE)
    assert got == [True, [False, "Nº66貼紙寫 66貼在卡套外面，不要直接貼在卡片上"], "Nº12放進 Nº 12同一張卡再掃一次：貼紙不用換",
                   "Nº66貼紙寫 66貼在卡套外面，不要直接貼在卡片上加註記", "Nº12放進 Nº 12同一張卡再掃一次：貼紙不用換加註記", "Nº66第 2 張"]
    assert "view.card(st.card || null);" in W.fn("scanPage") and "st.doing || st.step" in W.fn("scanPage")
    assert "noSays(st.card, st.card.first)) : null, errBox(st)" in W.fn("scanPage")             # 沒算成的那一頁也有編號
    assert "if (c.id !== id) { movedTo(c); return; }" in W.fn("cardPage") and "movedTo(c)" in W.fn("detailPage")   # 舊的網址（併掉的號碼）換到它現在在的那張
    assert W.last_decl(".bench-no .no-big .num", "font-size") == "96px"
    home = W.fn("drawHome")
    assert "noTag(c)" in home and "剛掃的" in home and "findCards(d, q)" in home


@W.needs_node
def test_page_merge_shows_the_plan_first_and_posts_only_after_the_button():
    got = W.run_async(["mergeDrawer"], """
      plan = {into: {no: 2}, gone: {no: 5}, n_scans: 3, warn: ['兩張讀到的卡不一樣'], rows: [{what: '實際分數', keep: 'Nº 2 的「PSA 9」', drop: 'Nº 5 的「PSA 7」'}], score: {into: '預估 9', gone: '預估 7', now: '預估 8', note: null}};
      const c = {id: 'c005', no: 5, name: 'Gengar', twins: [{id: 'c002', no: 2, name: 'Gengar', copy_text: '第 1 張'}]};
      mergeDrawer(c); await tick(); const open = [POST.length, txt(drawer)];
      await press(drawer, 'Nº2'); const shown = txt(find(drawer, (x) => cls(x) === 'mg')[0]), asked = POST.slice();
      await press(drawer, '改成留'); const flipped = POST.slice(-1)[0];
      await press(drawer, '是同一張，合併'); return [open, shown, asked, flipped, POST.slice(-1)[0], OUT];""", PAGE)
    (n, text), shown, asked, flipped, last, out = got
    assert n == 0 and text.startswith("Nº 5 和哪一張是同一張？Nº2第 1 張")
    assert asked == [["/api/card/c005/merge", {"into": "c002", "dry": True}]]                       # 沒說就留小的號碼
    for t in ("留 Nº 2，Nº 5 併進去", "兩張讀到的卡不一樣", "Nº 2 預估 9、Nº 5 預估 7 → 合起來 預估 8", "每一次掃描自己的結果不會重算", "沒有用到：Nº 5 的「PSA 7」。會留著，還原就回來"):
        assert t in shown, t
    assert flipped == ["/api/card/c002/merge", {"into": "c005", "dry": True}] and last == ["/api/card/c002/merge", {"into": "c005"}]
    assert out == ["close", "併好了：Nº 2", "#/card/c002"]


@W.needs_node
def test_page_hints_only_ask_and_the_merged_number_has_an_undo():
    got = W.run_async(["copyBox", "scansOf", "undoAsk", "mergeDrawer", "when", "noTag", "copyOf"], """
      const c = {id: 'c002', no: 2, twins: [{id: 'c005', no: 5, name: 'G'}, {id: 'c007', no: 7, name: 'G'}], maybe_same: [{id: 'c005', no: 5, why: 'edges'}], odd_scans: [{scan: 's2', why: 'print'}],
        scan_list: [{id: 's1', created: '2099-01-01 10:00'}, {id: 's2', created: '2099-01-02 11:00'}], joined: [{no: 9, scans: ['s1'], dropped: [{what: '實際分數', drop: 'Nº 9 的「PSA 7」'}]}]};
      const box = copyBox(c), text = find(box, (x) => cls(x).startsWith('copy-row')).map(txt), quiet = [POST.length, copyBox({id: 'c1', no: 1})];
      const [same, odd] = find(box, (x) => cls(x) === 'copy-row ask');
      await press(same, '是同一張，合併'); await press(same, '不是'); await press(odd, '分出去'); await press(find(odd, (x) => cls(x) === 'btn line small')[0], '是同一張'); await press(box, '還原'); const undo = txt(drawer); await press(drawer, '還原');
      return [text, quiet, POST, undo, OUT.includes('split s2')];""", PAGE.replace("let plan = null;", "let plan = {into: {no: 2}, gone: {no: 5}, n_scans: 2, warn: [], rows: [], score: {}};"), )
    text, quiet, posts, undo, split = got
    assert quiet == [0, None] and split is True
    assert text[0].startswith("和 Nº 5 可能是同一張四邊留白的比例幾乎一樣") and "可能不是同一張認出來的是另一張卡" in text[1]
    assert text[2] == "原本的 Nº 9 併進來了沒有用到的實際分數：Nº 9 的「PSA 7」（還原就回來）還原" and text[3] == "同樣的卡還有 Nº 7這是同一張"
    assert posts == [["/api/card/c005/merge", {"into": "c002", "dry": True}], ["/api/card/c002/apart", {"other": "c005"}],         # 「是同一張」只打開，看過才併
                     ["/api/card/c002", {"sure_same": True}], ["/api/card/c002/unmerge", {"no": 9}]]
    assert undo.startswith("Nº 9 分回去？")


@W.needs_node
def test_page_split_offers_the_undo_when_it_gives_the_same_two_cards_back():
    got = W.run_async(["splitAsk", "undoAsk", "when"], """
      const c = {id: 'c001', no: 1, scans: ['a', 'b'], joined: [{no: 2, scans: ['b', 'gone']}]}, ask = (c, id) => { splitAsk(c, {id, created: '2099-01-01 10:00'}); return txt(drawer); };
      const both = ['a', 'b'].map((id) => ask(c, id)); await press(drawer, '還原');
      const more = {id: 'c001', no: 1, scans: ['a', 'b', 'd'], joined: [{no: 2, scans: ['b', 'd']}]};
      return [both, POST, ask(more, 'b'), ask({id: 'c001', no: 1, scans: ['a', 'e']}, 'e'), ask(more, 'a')];""", PAGE.replace("splitAsk = (c, s) => OUT.push('split ' + s.id), ", ""))
    both, posts, part, plain, rest = got
    assert all(t.startswith("Nº 2 分回去？") for t in both + [rest]) and posts == [["/api/card/c001/unmerge", {"no": 2}]]
    assert "有自己的新編號" in part and "還原 Nº 2" in part and "分出去" in part and "有自己的新編號" in plain and "還原" not in plain
