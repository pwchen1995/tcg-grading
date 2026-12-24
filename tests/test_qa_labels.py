"""第 10 輪：QA 第 6 輪 Q-020（重算以後取消「不是」要還原它蓋掉的答案）和 K-001 存的那一半（新的答案「看不出來」= "faint"：收、記、搬、還原）。
全部用手做的 result.json；重算用真的 scan.run，量測換成上一次存的那一面（不跑管線）。卡名、證書號碼都是編的。"""
import copy
import os
from pathlib import Path

from tcg_grader import scan, store
from test_cards import REJ4, T, _doubt, call, http, rc, real, root   # noqa: F401（root、http 是 fixture）

SPOT = lambda cid="s-1", x=30.0: rc(cid, x, 40.0, 2.0, zone="surface", where="surface", kind="white speck")   # 卡面一個淡的白點：沒標不擋，標了是傷才擋


def _lab(sid, face="back"):
    return (store.load(sid).get("labels") or {}).get(face) or {}


def _was(sid, face="back"):
    return (store.load(sid).get("labels_was") or {}).get(face) or {}


def _blocks(sid, cid):
    return any(b.get("id") == cid for b in store.load(sid)["verdict"].get("blockers") or [])


def _rerun(monkeypatch, sid, move=None, during=None):
    """scan.run 重算這一筆：量測換成上一次存的那一面。move = {舊 id: 新 id}：那一筆（候選或沒列出來的記號）位置差 0.1 mm、id 換了；
    during()：算到一半的時候做的事（例如你按了標記）。"""
    old = store.load(sid)

    def analyse_face(photo, face, sweep, folder, card_id, say, scan_id):
        d = copy.deepcopy(old["faces"][face])
        for c in (d.get("candidates") or []) + ((((d.get("sweep") or {}).get("quality") or {}).get("rejected")) or []):
            if move and c.get("id") in move:
                c["id"], c["x_mm"] = move[c["id"]], c["x_mm"] + 0.1
        if during:
            during()
        return d
    with monkeypatch.context() as m:
        m.setattr(scan, "analyse_face", analyse_face)
        m.setattr(store, "upload", lambda s, slot: Path(os.devnull) if slot in old["faces"] else None)
        m.setattr(scan, "auto_previous", lambda s, choices=None: (None, None))
        scan.run(sid)
    assert store.rerun_mark(sid) is None


# ---------------------------------------------------------------- Q-020：重算以後取消「不是」

def _sequence(monkeypatch, root, value, move=False):
    sid = real(root, T["a"], cands={"back": [SPOT()]})
    assert not _blocks(sid, "s-1")
    scan.label(sid, "back", "s-1", value)
    if value == "damage":
        assert _blocks(sid, "s-1")
    scan.label(sid, "back", "s-1", "not")
    assert _was(sid) == {"s-1": value}
    new = "s-1-moved" if move else "s-1"
    _rerun(monkeypatch, sid, move={"s-1": new} if move else None)
    assert _lab(sid) == {new: "not"} and _was(sid) == {new: value}           # 記的那一個跟著標記搬到新的 id
    scan.label(sid, "back", new, None)                                       # 取消「不是」
    assert _lab(sid) == {new: value} and _was(sid) == {}
    return sid, new


def test_q020_taking_back_a_not_after_a_rerun_restores_the_damage_and_the_verdict_counts_it(monkeypatch, root):
    sid, new = _sequence(monkeypatch, root, "damage")
    assert _blocks(sid, new)


def test_q020_the_same_when_the_candidate_moved_and_was_renamed(monkeypatch, root):
    sid, new = _sequence(monkeypatch, root, "damage", move=True)
    assert new == "s-1-moved" and _blocks(sid, new)


def test_q020_print_is_restored_the_same_way(monkeypatch, root):
    for move in (False, True):
        sid, new = _sequence(monkeypatch, root, "print", move=move)
        assert not _blocks(sid, new)
        store.delete(sid)


def test_q020_two_scans_of_one_card_where_only_one_is_rerun_both_end_as_the_old_answer(monkeypatch, root):
    for value in ("damage", "print"):
        a = real(root, T["a"], cands={"back": [SPOT("a-1")]})
        b = real(root, T["b"], cands={"back": [SPOT("b-1")]})
        for sid, cid in ((a, "a-1"), (b, "b-1")):                         # 整張卡那一頁：標在這一處每一次的 id 上
            scan.label(sid, "back", cid, value)
        for sid, cid in ((a, "a-1"), (b, "b-1")):
            scan.label(sid, "back", cid, "not")
        _rerun(monkeypatch, a)
        for sid, cid in ((a, "a-1"), (b, "b-1")):                         # 取消：網頁送 null 到每一個 id
            scan.label(sid, "back", cid, None)
        assert _lab(a) == {"a-1": value} and _lab(b) == {"b-1": value}
        store.delete(a)
        store.delete(b)


def test_q020_an_unlisted_sweep_mark_keeps_its_old_answer_through_a_renaming_rerun(monkeypatch, root):
    sid = _doubt(root, T["a"], rejected=[REJ4("g-1")])
    scan.label(sid, "back", "g-1", "damage")
    scan.label(sid, "back", "g-1", "not")
    _rerun(monkeypatch, sid, move={"g-1": "g-2"})
    assert _lab(sid) == {"g-2": "not"} and _was(sid) == {"g-2": "damage"}
    scan.label(sid, "back", "g-2", None)
    assert _lab(sid) == {"g-2": "damage"}


def test_q020_a_not_pressed_while_the_rerun_was_computing_is_still_undoable(monkeypatch, root):
    # labels_was 要用鎖裡最新讀的那一份，不是開始算之前讀的
    sid = real(root, T["a"], cands={"back": [SPOT()]})
    scan.label(sid, "back", "s-1", "damage")
    _rerun(monkeypatch, sid, during=lambda: scan.label(sid, "back", "s-1", "not"))
    assert _lab(sid) == {"s-1": "not"} and _was(sid) == {"s-1": "damage"}
    scan.label(sid, "back", "s-1", None)
    assert _lab(sid) == {"s-1": "damage"}


def test_q020_an_old_answer_whose_id_no_longer_holds_not_is_dropped_on_rerun(monkeypatch, root):
    sid = real(root, T["a"], cands={"back": [SPOT()], "front": [SPOT("f-1")]})
    r = store.load(sid)
    r["labels"] = {"back": {"s-1": "damage"}}
    r["labels_was"] = {"back": {"s-1": "print", "gone": "damage"}, "front": {"f-1": "damage"}}   # 舊的、已經作廢的紀錄
    store.save(sid, r)
    _rerun(monkeypatch, sid)
    assert "labels_was" not in store.load(sid) and _lab(sid) == {"s-1": "damage"}


def test_q020_a_rerun_without_any_old_answer_adds_no_labels_was(monkeypatch, root):
    sid = real(root, T["a"], cands={"back": [SPOT()]})
    scan.label(sid, "back", "s-1", "not")
    _rerun(monkeypatch, sid)
    assert _lab(sid) == {"s-1": "not"} and "labels_was" not in store.load(sid)


# ---------------------------------------------------------------- K-001c：「看不出來」（faint）存的那一半

def test_faint_is_accepted_on_listed_candidates_and_unlisted_sweep_marks(root):
    sid = _doubt(root, T["a"], cands={"back": [SPOT()]}, rejected=[REJ4("g-1")])
    scan.label(sid, "back", "s-1", "faint")
    scan.label(sid, "back", "g-1", "faint")
    assert _lab(sid) == {"s-1": "faint", "g-1": "faint"}
    scan.label(sid, "back", "s-1", None)                                     # 原本沒標的：取消就是沒標
    assert _lab(sid) == {"g-1": "faint"} and _was(sid) == {}
    try:                                                                     # 你自己判的角只有「有白邊／沒有」
        scan.label(sid, "back", "corner:TL", "faint")
        assert False, "角不收「看不出來」"
    except ValueError as e:
        assert str(e) == scan.CORNER_VALUE_TEXT


def test_faint_over_damage_or_print_is_remembered_and_taking_it_back_restores_it(root):
    sid = real(root, T["a"], cands={"back": [SPOT()]})
    for value in ("damage", "print"):
        scan.label(sid, "back", "s-1", value)
        scan.label(sid, "back", "s-1", "faint")
        assert _lab(sid) == {"s-1": "faint"} and _was(sid) == {"s-1": value}
        scan.label(sid, "back", "s-1", None)
        assert _lab(sid) == {"s-1": value} and _was(sid) == {}
    # 是傷 → 不是 → 看不出來：還是原本的「是傷」可以還原（兩個都是蓋掉它的答案）
    scan.label(sid, "back", "s-1", "damage")
    scan.label(sid, "back", "s-1", "not")
    scan.label(sid, "back", "s-1", "faint")
    assert _was(sid) == {"s-1": "damage"}
    scan.label(sid, "back", "s-1", None)
    assert _lab(sid) == {"s-1": "damage"}
    # 看不出來以後改標是傷：記的那一個作廢
    scan.label(sid, "back", "s-1", "faint")
    scan.label(sid, "back", "s-1", "damage")
    assert _was(sid) == {}


def test_faint_survives_a_rerun_and_is_restorable_after_it(monkeypatch, root):
    sid = _doubt(root, T["a"], cands={"back": [SPOT()]}, rejected=[REJ4("g-1")])
    scan.label(sid, "back", "s-1", "damage")
    scan.label(sid, "back", "s-1", "faint")
    scan.label(sid, "back", "g-1", "faint")
    _rerun(monkeypatch, sid, move={"s-1": "s-2", "g-1": "g-2"})
    assert _lab(sid) == {"s-2": "faint", "g-2": "faint"} and _was(sid) == {"s-2": "damage"}
    scan.label(sid, "back", "s-2", None)
    assert _lab(sid) == {"s-2": "damage", "g-2": "faint"}


def test_faint_follows_the_position_rule_of_not_and_print():
    # 「看不出來」讓一處不算傷：和「不是」、印刷瑕疵一樣，要新的那一筆的外框蓋住舊的中心才搬
    old = rc("o", 30.0, 40.0, 2.0, zone="surface", where="surface", kind="white speck", w_mm=0.6, h_mm=0.6)
    near, off = dict(old, id="n", x_mm=30.2), dict(old, id="f", x_mm=30.5)
    for value in ("not", "print", "faint"):
        assert scan._same_thing(old, near, value) and not scan._same_thing(old, off, value)
    assert scan._same_thing(old, off, "damage")
    keep = scan.keep_labels({"faces": {"back": {"candidates": [old]}}}, {"back": {"candidates": [off]}}, {"back": {"o": "faint"}})
    assert keep == {"back": {"o": "faint"}}


def test_http_label_accepts_faint_and_still_rejects_unknown_values(http, root):
    sid = real(root, T["a"], cands={"back": [SPOT()]})
    code, r = call(http, "/api/scan/%s/label" % sid, {"face": "back", "id": "s-1", "value": "faint"})
    assert code == 200 and r["result"]["labels"]["back"] == {"s-1": "faint"}
    code, r = call(http, "/api/scan/%s/label" % sid, {"face": "back", "id": "s-1", "value": "invisible"})
    assert code == 400 and _lab(sid) == {"s-1": "faint"}
    code, r = call(http, "/api/scan/%s/label" % sid, {"face": "back", "id": "corner:TL", "value": "faint"})
    assert code == 400
