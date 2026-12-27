"""收藏（tcg_grader/cards.py）和它的 API：卡片、入藏編號、卡片上的分數、下一步、合併／分開／歸位、校正、四角近拍、新的上傳格。
全部用手做的 result.json（不跑管線），卡名、證書號碼都是編的。"""
import csv
import io
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

import phone_server
from tcg_grader import cards, store

T = {"a": "20261201-065240-0a01", "b": "20261201-135751-0b02", "c": "20261201-165209-0c03",
     "u1": "20261201-170005-0d04", "u2": "20261201-170119-0e05", "m": "20261201-224913-0f06"}


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "scans"
    r.mkdir()
    monkeypatch.setattr(store, "ROOT", r)
    cards._CACHE.clear()
    cards._MERGE.clear()
    yield r
    cards._CACHE.clear()
    cards._MERGE.clear()


def mk(root, sid, name="Sylveon", number="XY04", low=None, high=None, text=None, cap=None, dmg=(), weak=(), blurry=(),
       slab=None, faces=("front", "back"), unsupported=None, grade=None, unchecked=(), blockers_extra=0, state=None):
    """一筆手做的掃描結果。dmg / weak = [(面, 角)]；blurry = 照片糊了的面；unchecked = [(面, 角)] 沒檢查到的角。"""
    d = root / sid
    for sub in ("upload", "img", "crop"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    fs = {}
    for f in faces:
        fs[f] = {"ok": True, "located": True, "damage_checked": False if f in blurry else True, "views": ["original"],
                 "quality": {"blurry": f in blurry, "warn": []}, "px_per_mm": 30.0,
                 "unchecked": [{"where": k, "why": "glare", "text": "反光擋住，沒檢查"} for ff, k in unchecked if ff == f],
                 "centering": {"ok": True, "left_pct": 48.0, "top_pct": 52.0, "lr": 52.0, "tb": 52.0, "worst": 52.0}}
    pred = None
    if low is not None or text is not None:
        pred = {"grade": low if low == high else None, "low": low, "high": high, "text": text or "看不出來", "worst": low,
                "worst_text": None, "unsupported_text": unsupported}
    blockers = [{"face": f, "corner": k, "score": 6.0, "text": "磨白", "id": "corner-%s-%s" % (f, k)} for f, k in dmg]
    blockers += [{"face": "back", "corner": False, "score": 5.0, "text": "切邊小缺口", "id": "edge-%d" % i} for i in range(blockers_extra)]
    v = {"state": state or ("no10" if dmg else "insufficient" if low is None and cap is None else "maybe10"),
         "state_text": "上不了 PSA 10" if dmg else "照片不足", "headline": "手做的判定",
         "predicted": pred, "psa_condition": {"cap": cap}, "blockers": blockers,
         "weak": [{"face": f, "corner": k, "score": 2.4, "text": "弱"} for f, k in weak],
         "sites": {"decisive": len(blockers), "open": 1}, "note_items": []}
    r = {"id": sid, "created": cards._id_time(sid), "status": "done", "card": {"name": name, "number": number},
         "faces": fs, "verdict": v, "features": {"scan_id": sid, "created": cards._id_time(sid), "card_name": name, "x": 1}}
    if slab is not None:
        r["slab"] = slab
        if pred:
            pred["through_slab"] = True
    if grade:
        r["grade"] = grade
    (d / "result.json").write_text(json.dumps(r, ensure_ascii=False))
    cards._CACHE.pop(sid, None)
    return sid


SLAB10 = {"in_slab": True, "grader": "PSA", "grade": 10, "grade_text": "GEM MT 10", "cert": "00000001", "label_text": "編的",
          "confidence": 0.9, "faces": {}}


def six(root, slab=SLAB10):
    """和真實收藏一樣的形狀：Sylveon 三次（最後一次糊了）、Umbreon ex 兩次（卡名讀成兩種）、評級盒裡的一張。"""
    B3 = [("back", k) for k in ("TL", "TR", "BR")]
    mk(root, T["a"], low=6, high=6, text="6", cap=6, dmg=B3 + [("back", "BL")])
    mk(root, T["b"], low=6, high=7, text="6–7", cap=7, dmg=B3, weak=[("back", "BL")])
    mk(root, T["c"], blurry=("front", "back"))
    mk(root, T["u1"], name="Umbreonex", number=None, low=8, high=9, text="8–9", cap=9, unsupported="正面的邊和角沒有算進去：沒有記號不代表乾淨", blockers_extra=1)
    mk(root, T["u2"], name="UmbreonCX", number=None, low=8, high=9, text="8–9", cap=9, unsupported="正面的邊和角沒有算進去：沒有記號不代表乾淨", blockers_extra=1)
    mk(root, T["m"], name="Team Rocket's Mimikyu", number="000/000", low=9, high=10, text="9–10", slab=slab, state="graded" if slab and slab.get("grade") else None)


def byname(o):
    return {c["name"]: c for c in o["cards"]}


# ---------------------------------------------------------------- 卡名、搬家

def test_names_are_normalised_and_prettified():
    assert cards.norm_name("Umbreonex") == cards.norm_name("UmbreonCX") == cards.norm_name("Umbreon ex") == "umbreonex"
    assert cards.norm_name("Umbreon") != cards.norm_name("Umbreon ex")              # 沒有 ex 的是另一張卡
    assert cards.pretty_name("UmbreonCX") == cards.pretty_name("Umbreonex") == "Umbreon ex"
    assert cards.pretty_name("Sylveon") == "Sylveon" and cards.norm_name(None) == ""


def test_migration_groups_same_names_numbers_by_time_and_runs_once(root):
    six(root)
    assert not cards.cards_file().exists()
    o = cards.overview()                                                           # 第一次讀的時候才搬家
    assert cards.cards_file().exists() and cards.cards_file().parent == root.parent
    got = [(c["no"], c["id"], c["name"], c["scans"]) for c in o["cards"]]
    assert got == [(1, "c001", "Sylveon", [T["a"], T["b"], T["c"]]), (2, "c002", "Umbreon ex", [T["u1"], T["u2"]]),
                   (3, "c003", "Team Rocket's Mimikyu", [T["m"]])]
    assert o["migrated"]["text"] == cards.MIGRATED_TEXT and [g["n"] for g in o["migrated"]["grouped"]] == [3, 2]
    assert o["n_cards"] == 3 and o["n_scans"] == 6 and o["tray"] == []
    before = cards.cards_file().read_text()
    cards.overview()
    assert json.loads(cards.cards_file().read_text())["cards"] == json.loads(before)["cards"]   # 再讀不會再搬
    cards.cards_file().unlink()
    cards._CACHE.clear()
    again = cards.overview()                                                       # 從頭再搬一次：結果一樣
    assert [(c["no"], c["scans"]) for c in again["cards"]] == [(c["no"], c["scans"]) for c in o["cards"]]


def test_migration_skips_scans_still_running_and_places_them_later(root):
    mk(root, T["a"], low=6, high=6, text="6", cap=6)
    (root / T["b"] / "upload").mkdir(parents=True)
    (root / T["b"] / "upload" / "front.jpg").write_bytes(b"\xff\xd8x")
    o = cards.overview()
    assert [c["scans"] for c in o["cards"]] == [[T["a"]]] and o["tray"] == []
    mk(root, T["b"], low=6, high=7, text="6–7", cap=7)                             # 算完了：同名 → 還沒歸位，問「是同一張嗎？」
    o = cards.overview()
    assert [t["id"] for t in o["tray"]] == [T["b"]]
    assert o["next"][0]["kind"] == "tray" and "還沒歸位" in o["next"][0]["text"]


# ---------------------------------------------------------------- 卡片上的分數

def test_real_collection_numbers_lines_and_groups(root):
    six(root)
    o = cards.overview()
    c = byname(o)
    syl, umb, mim = c["Sylveon"], c["Umbreon ex"], c["Team Rocket's Mimikyu"]
    assert syl["stamp"] == {"kind": "range", "text": "6–7", "word": "預估", "source": "tool"} and syl["group"] == "8"
    assert syl["why"][0] == "3 個角有磨白，2 次都看到"
    assert "2 次結果不同：6、6–7（照最近一次）" in syl["why"]
    assert any(w.startswith("最近一次 16:52 正面、背面照片糊了，沒算") for w in syl["why"])
    assert not syl["reshoot"] and syl["tag"] == "待決定"                            # 上不了 10：重拍沒有用
    assert umb["stamp"]["text"] == "8–9" and umb["group"] == "9"
    assert "正面的邊和角沒有算進去：沒有記號不代表乾淨" in umb["why"] and "其他地方有 1 處傷痕" in umb["why"][0]
    assert mim["group"] == "graded" and mim["bin"] == "10" and mim["stamp"]["kind"] == "psa" and mim["stamp"]["text"] == "10"
    assert mim["psa"]["source"] == "label" and mim["psa"]["cert"] == "00000001" and mim["stage"] == "back"
    assert mim["own"] == "現在的程式算的（記分數的當時沒有存）：本程式隔著盒子估 預估 9–10" and mim["vs"]["k"] == "hit"   # 第 8 輪 Q-004：標籤讀到的分數沒有存當時的估計
    assert {g["key"]: g["cards"] for g in o["groups"]} == {"10": [], "9": ["c002"], "8": ["c001"], "q": [], "graded": ["c003"]}
    assert o["fact"] == ["目前沒有一張有機會 10", "PSA 實際分數 1 筆，還沒校正"]
    assert [a["card"] for a in o["next"]] == ["c002", "c001"]                       # 分數高的先；評級盒那張已經回來了
    assert o["next"][0]["text"] == "Umbreon ex 預估 8–9，送不送？" and o["next"][0]["href"] == "#/card/c002/act"


def test_old_results_fall_back_to_cap_and_disagreeing_caps(root):
    mk(root, T["a"], cap=8)
    o = cards.overview()
    assert o["cards"][0]["stamp"] == {"kind": "cap", "text": "8", "word": "最多", "source": "tool"}
    assert o["cards"][0]["estimate"]["phrase"] == "最多 8"
    mk(root, T["b"], cap=7)
    cards.assign(T["b"], {"card": "c001"})
    c = cards.overview()["cards"][0]
    assert c["estimate"]["kind"] == "caps" and c["stamp"]["text"] == "7–8" and c["estimate"]["phrase"] == "2 次：最多 8、7"
    assert "2 次結果不同：最多 8、7" in c["why"] and c["group"] == "8"


def test_predicted_wins_over_cap_and_pending_scans_do_not_count(root):
    mk(root, T["a"], cap=9)
    cards.overview()
    mk(root, T["b"], low=8, high=9, text="8–9", cap=9)
    cards.assign(T["b"], {"card": "c001"})
    (root / T["c"] / "upload").mkdir(parents=True)
    (root / T["c"] / "upload" / "front.jpg").write_bytes(b"\xff\xd8x")
    cards.assign(T["c"], {"card": "c001"})                                        # 還在算的也可以先放進卡片
    c = cards.overview()["cards"][0]
    assert c["stamp"]["text"] == "8–9" and c["stamp"]["word"] == "預估" and "最近一次還在算" in c["why"] and not c["reshoot"]


def test_reshoot_only_when_it_helps(root):
    mk(root, T["a"], blurry=("back",), faces=("back",))
    c = cards.overview()["cards"][0]
    assert c["reshoot"] and c["tag"] == "要重拍" and c["reshoot_text"] == "重拍 Sylveon：背面照片糊了，判不了"
    assert cards.overview()["next"][0]["kind"] == "reshoot" and cards.overview()["next"][0]["href"] == "#/card/c001/scan"
    mk(root, T["b"], low=9, high=10, text="9–10", cap=10)                           # 有機會 10，最近一次又糊了 → 重拍有用
    mk(root, T["c"], blurry=("front", "back"))
    for sid in (T["b"], T["c"]):
        cards.assign(sid, {"card": "c001"})
    c = cards.overview()["cards"][0]
    assert c["group"] == "10" and c["reshoot"]
    cards.split("c001", T["b"])                                                   # 留下的是兩次糊的：一次都判不了
    mk(root, T["u1"], name="Pikachu", low=8, high=9, text="8–9", cap=9)
    mk(root, T["u2"], name="Pikachu", blurry=("front",))
    o = cards.overview()
    assert any(t["id"] == T["u2"] for t in o["tray"])
    cards.assign(T["u2"], {"card": byname(o)["Pikachu"]["id"]})
    pk = byname(cards.overview())["Pikachu"]
    assert not pk["reshoot"] and any("沒算" in w for w in pk["why"])               # 最多 9：已經上不了 10，重拍不會讓它值得送


def test_groups_and_half_grades():
    assert [cards.grade_bin(g) for g in (None, 10, 9.5, 9, 8.5, 8, 7, 1)] == ["q", "10", "9", "9", "9", "8", "8", "8"]
    est = {"kind": "range", "lo": 8, "hi": 9}
    assert cards.hit_text(est, 9)["k"] == "hit" and cards.hit_text(est, 10)["t"] == "比預估高 1" and cards.hit_text(est, 7)["t"] == "比預估低 1"
    assert cards.hit_text({"kind": "cap", "lo": None, "hi": 8}, 3)["k"] == "cap"   # 上限只管上面：沒有超過也不算命中（第 8 輪 Q-004）


def test_next_actions_order(root):
    mk(root, T["a"], name="A", blurry=("front", "back"))                          # 重拍
    mk(root, T["b"], name="B", low=9, high=10, text="9–10", cap=10)               # 有機會 10
    mk(root, T["c"], name="C", low=6, high=7, text="6–7", cap=7)                  # 待決定（低）
    mk(root, T["u1"], name="D", low=8, high=9, text="8–9", cap=9)                 # 待決定（高）
    mk(root, T["u2"], name="E", slab={"in_slab": True, "grade": None, "faces": {}}, low=None)   # 評級盒，分數沒讀到
    mk(root, T["m"], name="F", low=8, high=9, text="8–9", cap=9)
    o = cards.overview()
    ids = {c["name"]: c["id"] for c in o["cards"]}
    cards.update_card(ids["F"], {"stage": "send"})
    mk(root, "20261202-100000-1a01", name="A", low=6, high=6, text="6", cap=6)   # 同名的新掃描 → 還沒歸位
    kinds = [(a["kind"], a["name"]) for a in cards.overview()["next"]]
    assert kinds == [("reshoot", "A"), ("slab_grade", "E"), ("tray", None), ("decide", "B"), ("decide", "D"), ("decide", "C"), ("mark_sent", "F")]
    e = byname(cards.overview())["E"]
    assert e["needs_grade"] and e["tag"] == "在評級盒裡，分數要填" and not e["reshoot"]
    cards.update_card(ids["F"], {"stage": "sent"})
    assert cards.overview()["next"][-1]["kind"] == "psa"


# ---------------------------------------------------------------- 改卡片

def test_stage_psa_note_and_name(root):
    mk(root, T["a"], low=6, high=7, text="6–7", cap=7)
    cards.overview()
    with pytest.raises(ValueError, match="先填"):
        cards.update_card("c001", {"stage": "back"})
    c = cards.update_card("c001", {"stage": "sent"})
    assert c["stage"] == "sent" and c["sent_at"]
    for bad in ({"grade": 9.5}, {"grade": 11}, {"grade": 0}, {"grade": "9"}, {"grade": True}, {"grade": 8.25},
                {"grade": 9, "cert": "../x"}, {"grade": 9, "grader": "XYZ"}):
        with pytest.raises(ValueError):
            cards.update_card("c001", {"psa": bad})
    c = cards.update_card("c001", {"psa": {"grade": 8.5, "cert": "ABC-123"}})
    assert c["psa"]["grade"] == 8.5 and c["psa"]["source"] == "typed" and c["psa"]["grader"] == "PSA" and c["stage"] == "back"
    assert c["group"] == "graded" and c["bin"] == "9" and c["own"] == "當初 預估 6–7" and c["vs"]["t"] == "比預估高 1.5"
    assert cards.update_card("c001", {"psa": {"grade": 9.5, "grader": "BGS"}})["psa"]["grade"] == 9.5
    with pytest.raises(ValueError, match="清掉"):
        cards.update_card("c001", {"stage": "skip"})
    c = cards.update_card("c001", {"psa": None})
    assert c["psa"] is None and c["stage"] == "sent"                              # 寄出過：回到「已寄出」
    c = cards.update_card("c001", {"note": "左下角有一點壓痕", "name": "  我的仙子伊布 "})
    assert c["note"] == "左下角有一點壓痕" and c["name"] == "我的仙子伊布"
    mk(root, T["b"], low=6, high=7, text="6–7", cap=7)
    cards.assign(T["b"], {"card": "c001"})
    assert cards.overview()["cards"][0]["name"] == "我的仙子伊布"                 # 使用者改過的卡名不會被新掃描蓋掉
    for bad in ({"stage": "lost"}, {"name": ""}, {"note": "x" * 3000}, {"sent_at": "昨天"}, {"color": "red"}):
        with pytest.raises(ValueError):
            cards.update_card("c001", bad)
    with pytest.raises(KeyError):
        cards.update_card("c999", {"note": "x"})
    with pytest.raises(KeyError):
        cards.update_card("../c001", {"note": "x"})


def test_merge_and_split_keep_numbers_unique(root):
    six(root)
    cards.overview()
    cards.update_card("c001", {"note": "A 的筆記"})
    cards.update_card("c002", {"note": "B 的筆記"})
    t = cards.merge("c002", "c001")
    assert t["id"] == "c001" and t["scans"] == [T["a"], T["b"], T["c"], T["u1"], T["u2"]] and t["note"] == "A 的筆記\nB 的筆記"
    assert [c["no"] for c in cards.overview()["cards"]] == [1, 3]
    with pytest.raises(ValueError):
        cards.merge("c001", "c001")
    n = cards.split("c001", T["u2"])
    assert n["no"] == 4 and n["id"] == "c004" and n["scans"] == [T["u2"]] and n["name"] == "Umbreon ex"   # 2 號不再用
    with pytest.raises(KeyError):
        cards.split("c001", T["u2"])
    with pytest.raises(ValueError, match="只有這一次"):
        cards.split("c004", T["u2"])
    assert sorted(s for c in cards.overview()["cards"] for s in c["scans"]) == sorted(T.values())   # 一次掃描都沒丟


def test_split_out_the_label_scan_takes_the_label_grade_with_it(root):
    mk(root, T["a"], name="Mimikyu", low=9, high=10, text="9–10", cap=10)
    mk(root, T["b"], name="Mimikyu", slab=SLAB10, low=9, high=10, text="9–10", cap=10)
    cards.overview()
    cards.assign(T["b"], {"card": "c001"})
    assert cards.overview()["cards"][0]["psa"]["source"] == "label"
    n = cards.split("c001", T["b"])
    o = byname(cards.overview())
    assert n["psa"]["grade"] == 10 and [c["psa"] for c in cards.overview()["cards"] if c["id"] == "c001"] == [None]


# ---------------------------------------------------------------- 是同一張嗎？

def test_tray_match_clue_and_assign(root):
    six(root)
    cards.overview()
    new = "20261202-090000-1b02"
    mk(root, new, low=6, high=7, text="6–7", cap=7, dmg=[("back", "TL"), ("back", "TR")])
    p = cards.scan_place(new)
    assert p["card"] is None and p["unplaced"] and [m["card_id"] for m in p["match"]] == ["c001"]
    m = p["match"][0]
    assert m["clue"]["kind"] == "same" and m["clue"]["text"] == "兩次都在背面左上角、背面右上角看到磨白，很可能是同一張。"
    assert m["thumb"].startswith("/api/scan/") and m["last"]["scan"] == T["b"] and m["reason"] == "same_name"
    c = cards.assign(new, {"card": "c001"})
    assert new in c["scans"] and cards.overview()["tray"] == [] and cards.scan_place(new)["card"]["id"] == "c001"
    other = "20261202-091000-1c03"
    mk(root, other, low=6, high=7, text="6–7", cap=7)
    assert cards.scan_place(other)["match"][0]["clue"]["kind"] == "differ"         # 上次的磨白這次沒看到
    c = cards.assign(other, {"new": True})
    assert c["no"] == 4 and c["name"] == "Sylveon" and c["scans"] == [other]
    c = cards.assign(other, {"card": "c001"})                                      # 選錯了改回來：空的新卡拿掉
    assert 4 not in [x["no"] for x in cards.overview()["cards"]]
    for bad in ({}, {"card": "c001", "new": True}, {"card": 5}):
        with pytest.raises(ValueError):
            cards.assign(other, bad)
    with pytest.raises(KeyError):
        cards.assign(other, {"card": "c777"})


def test_new_name_makes_a_card_and_unknown_name_waits(root):
    six(root)
    cards.overview()
    pk = "20261202-090000-2a01"
    mk(root, pk, name="Pikachu", number="001/001", low=8, high=9, text="8–9", cap=9)
    assert byname(cards.overview())["Pikachu"]["no"] == 4                         # 收藏裡沒有同名的：直接是新的一張
    nn = "20261202-091000-2b02"
    mk(root, nn, name=None, number=None, low=8, high=9, text="8–9", cap=9)
    p = cards.scan_place(nn)
    assert p["unplaced"] and p["match"] and all(m["reason"] == "no_name" for m in p["match"]) and len(p["match"]) <= 3


def test_capture_from_a_card_page_goes_to_that_card(root):
    six(root)
    cards.overview()
    sid = "20261202-090000-3a01"
    mk(root, sid, name="Something Else", low=8, high=9, text="8–9", cap=9)
    store.put_meta(sid, json.dumps({"card": "c002", "app_build": "test"}).encode())
    cards._CACHE.pop(sid, None)
    o = cards.overview()
    assert sid in byname(o)["Umbreon ex"]["scans"] and o["tray"] == []


# ---------------------------------------------------------------- 評級盒、校正

def test_label_grade_fills_psa_but_never_overrides_a_typed_one(root):
    six(root)
    cards.overview()
    cards.update_card("c003", {"psa": {"grade": 9, "cert": "X1"}})
    assert cards.overview()["cards"][2]["psa"]["source"] == "typed"                # 使用者填的不被標籤蓋掉
    cards.update_card("c003", {"psa": None})
    assert cards.overview()["cards"][2]["psa"]["source"] == "label"               # 填的清掉：標籤讀到的回來
    cards.update_card("c003", {"psa": None})
    c = cards.overview()["cards"][2]
    assert c["psa"] is None and c["label_off"] and c["stage"] == "scanned"        # 標籤的也清掉：之後不再自動填


def test_slab_without_a_grade_asks_for_it(root):
    six(root, slab={"in_slab": True, "grade": None, "faces": {}})
    c = byname(cards.overview())["Team Rocket's Mimikyu"]
    assert c["psa"] is None and c["needs_grade"] and c["stamp"]["kind"] == "range" and c["why"][0] == "在評級盒裡，標籤上的分數沒讀到"
    assert all(k["k"] == "slab" for k in c["scan_list"][0]["corners"]["front"].values())   # 隔著盒子：角只供參考，不說沒有磨白
    assert cards.overview()["next"][0]["kind"] == "slab_grade"


def test_calibration_records_follow_label_and_typed_grades(root):
    six(root, slab=None)
    o = cards.calibration()
    assert o["n"] == 0 and o["summary"].startswith("0 筆") and not cards.calibration_file().exists()
    cards.update_card("c002", {"psa": {"grade": 9, "cert": "C-1"}})
    recs = cards.calibration()["records"]
    assert [r["scan_id"] for r in recs] == [T["u1"], T["u2"]]
    r = recs[0]
    assert r["card_id"] == "c002" and r["real"] == {"grade": 9, "source": "typed", "grader": "PSA"} and not r["through_slab"]
    assert r["tool"]["low"] == 8 and r["tool"]["high"] == 9 and r["tool"]["state"] and r["tool"]["decisive"] == 1 and r["tool"]["open"] == 1
    assert r["centring"]["front"]["left_pct"] == 48.0 and r["px_per_mm"] == {"front": 30.0, "back": 30.0}
    lines = cards.calibration_file().read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["scan_id"] == T["u1"]
    cards.update_card("c002", {"psa": {"grade": 10}})                              # 改分數：紀錄跟著改
    assert {json.loads(x)["real"]["grade"] for x in cards.calibration_file().read_text().splitlines()} == {10}
    o = cards.calibration()
    assert o["summary"] == "1 筆：PSA 10，本程式估 8–9" and o["n"] == 2 and o["n_cards"] == 1     # 一張卡一筆（和首頁同一個單位）；紀錄照舊一次掃描一筆


def test_calibration_summary_for_the_slab(root):
    six(root)
    o = cards.calibration()
    assert o["n"] == 1 and o["records"][0]["through_slab"] and o["records"][0]["real"]["source"] == "label"
    assert o["summary"] == "1 筆：PSA 10，本程式隔著盒子估 9–10" and o["tuned"] is False


def test_calibration_summary_counts_cards_skips_blurred_scans_and_shows_the_slab(root):
    # 審查：填了 Sylveon 6 以後是「4 筆：PSA 6，本程式估 6；PSA 6，本程式估 6–7；PSA 6，本程式估 看不出來…」，首頁卻是 2 筆，評級盒那筆被截掉
    six(root)
    cards.overview()
    cards.update_card("c001", {"psa": {"grade": 6}})
    o = cards.calibration()
    assert o["n"] == 4 and o["n_cards"] == cards.overview()["n_real"] == 2
    assert o["summary"] == "2 筆：PSA 10，本程式隔著盒子估 9–10；PSA 6，本程式估 6–7（另有 1 次掃描本程式看不出來，沒有算）"
    assert o["summary_scans"] == [T["m"], T["b"]] and "…" not in o["summary"]
    for g in (7, 8, 9):                                                           # 卡再多也不會把評級盒那筆擠掉
        cards.update_card("c002", {"psa": {"grade": g}})
    recs = cards.calibration()["records"]
    line, used = cards.summary([dict(r, card_id="cx%d" % i) for i, r in enumerate(recs)])
    assert len(recs) == 6 and line.startswith("6 筆：PSA 10，本程式隔著盒子估") and line.count("；") == 2 and "等" in line and used[0] == T["m"]
    assert cards.summary([]) == ("0 筆：還沒有任何一張卡的實際分數，分數還沒校正", [])


# ---------------------------------------------------------------- 刪掉、壞檔、同時寫

def test_deleting_scans_updates_cards(root):
    six(root)
    cards.overview()
    cards.update_card("c003", {"note": "盒子留著"})
    store.delete(T["m"])
    cards.forget_scan(T["m"])
    assert [c["no"] for c in cards.overview()["cards"]] == [1, 2, 3]               # 有筆記的卡留著（標籤讀到的分數跟著掃描走了，見 test_deleting_the_label_scan_takes_its_grade_away）
    assert byname(cards.overview())["Team Rocket's Mimikyu"]["psa"] is None
    store.delete(T["u1"]); cards.forget_scan(T["u1"])
    store.delete(T["u2"]); cards.forget_scan(T["u2"])
    assert [c["no"] for c in cards.overview()["cards"]] == [1, 3]                  # 沒筆記、沒分數、待決定：一起拿掉
    cards.update_card("c001", {"note": "留著"})
    for sid in (T["a"], T["b"], T["c"]):
        store.delete(sid)
        cards.forget_scan(sid)
    c = byname(cards.overview())["Sylveon"]
    assert c["scans"] == [] and c["why"] == ["這張卡沒有掃描了"] and c["reshoot"]


def test_scans_deleted_behind_our_back_are_dropped_on_read(root):
    six(root)
    cards.overview()
    store.delete(T["b"])                                                          # 沒有經過 forget_scan
    assert T["b"] not in cards.overview()["cards"][0]["scans"]


def test_corrupted_cards_file_keeps_a_backup_and_remigrates(root):
    six(root)
    cards.overview()
    cards.cards_file().write_text("{這不是 JSON")
    o = cards.overview()
    assert (root.parent / "cards.json.bak").read_text() == "{這不是 JSON"
    assert o["migrated"]["text"] == cards.BROKEN_TEXT and sorted(s for c in o["cards"] for s in c["scans"]) == sorted(T.values())
    cards.cards_file().write_text(json.dumps({"cards": "oops", "next_no": 1}))   # JSON 對、內容不對：也一樣
    o = cards.overview()
    assert len(o["cards"]) == 3 and len(list(root.parent.glob("cards.json.bak*"))) == 2


def test_two_requests_writing_at_the_same_time_lose_nothing(root, monkeypatch):
    six(root)
    cards.overview()
    errors = []
    write_file = cards._write
    monkeypatch.setattr(cards, "_write", lambda db: (time.sleep(0.003), write_file(db)))   # 寫檔慢一點：沒有鎖的話一定會互相蓋掉

    def write(cid, tag):
        try:
            for i in range(25):
                cards.update_card(cid, {"note": "%s-%d" % (tag, i)})
        except Exception as e:                                                    # pragma: no cover
            errors.append(e)

    th = [threading.Thread(target=write, args=(cid, tag)) for cid, tag in (("c001", "A"), ("c002", "B"))]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not errors
    o = byname(cards.overview())
    assert o["Sylveon"]["note"] == "A-24" and o["Umbreon ex"]["note"] == "B-24"


def test_result_is_read_once_and_reread_when_it_changes(root):
    mk(root, T["a"], low=6, high=7, text="6–7", cap=7)
    s1 = cards.scan_summary(T["a"])
    assert cards.scan_summary(T["a"]) is s1                                        # 沒變：用快取
    mk(root, T["a"], low=8, high=9, text="8–9 changed", cap=9)
    assert cards.scan_summary(T["a"])["predicted"]["text"] == "8–9 changed"


def test_overview_is_fast_with_many_scans(root):
    for i in range(200):
        mk(root, "20261203-%06d-%04x" % (100000 + i, i), name="Card %d" % (i % 60), low=7, high=8, text="7–8", cap=8,
           dmg=[("back", "TL")])
    cards.overview()
    t = time.time()
    o = cards.overview()
    assert time.time() - t < 1.0 and o["n_scans"] == 200 and o["n_cards"] == 60


# ---------------------------------------------------------------- HTTP

@pytest.fixture
def http(root):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), phone_server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:%d" % httpd.server_address[1]
    httpd.shutdown()


def call(base, path, data=None, raw=False):
    if isinstance(data, (dict, list)):
        data = json.dumps(data).encode()
    req = urllib.request.Request(base + path, data=data, method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
            return r.status, body if raw else json.loads(body)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_cards_flow(http, root):
    six(root)
    code, o = call(http, "/api/cards")
    assert code == 200 and [c["no"] for c in o["cards"]] == [1, 2, 3] and o["groups"][-1]["key"] == "graded"
    code, c = call(http, "/api/card/c001")
    assert code == 200 and len(c["scan_list"]) == 3 and c["scan_list"][0]["corner_img"]["back"]["TL"].endswith("/corner/back/tl.jpg")
    assert call(http, "/api/card/c999")[0] == 404 and call(http, "/api/card/..%2Fx")[0] == 404
    code, r = call(http, "/api/card/c002", {"psa": {"grade": 8.5}})
    assert code == 200 and r["card"]["psa"]["grade"] == 8.5
    assert call(http, "/api/card/c002", {"psa": {"grade": 9.5}})[0] == 400
    assert call(http, "/api/card/c002", b"not json")[0] == 400
    code, r = call(http, "/api/card/c002/merge", {"into": "c001"})
    assert code == 200 and r["card"]["id"] == "c001"
    code, r = call(http, "/api/card/c001/split", {"scan": T["u1"]})
    assert code == 200 and r["card"]["no"] == 4
    assert call(http, "/api/card/c001/split", {})[0] == 400 and call(http, "/api/card/c001/nope", {})[0] == 404
    code, cal = call(http, "/api/calibration")
    assert code == 200 and cal["n"] == 5 and cal["n_cards"] == 2 and cal["summary"].startswith("2 筆：PSA 10，本程式隔著盒子估")   # 紀錄：標籤 1 筆 + 8.5 那張併進 Nº 001 以後的 4 次；總結一張卡一筆
    code, body = call(http, "/api/export.csv", raw=True)
    rows = {x["scan_id"]: x for x in csv.DictReader(io.StringIO(body.decode("utf-8-sig")))}
    assert rows[T["m"]]["real_grade"] == "10" and rows[T["m"]]["real_source"] == "label" and rows[T["m"]]["slab"] == "1"
    assert rows[T["a"]]["real_grade"] == "8.5" and rows[T["a"]]["real_source"] == "typed" and rows[T["a"]]["slab"] == "0"
    assert rows[T["u1"]]["real_grade"] == "" and rows[T["u1"]]["real_source"] == ""          # 分出去的那張沒有實際分數
    assert rows[T["u2"]]["predicted_unsupported_text"] == "正面的邊和角沒有算進去：沒有記號不代表乾淨"
    assert call(http, "/api/history")[0] == 200                                   # 舊的入口照常


def test_http_scan_status_carries_card_and_match_and_assign(http, root):
    six(root)
    call(http, "/api/cards")
    new = "20261202-090000-4a01"
    mk(root, new, low=6, high=7, text="6–7", cap=7, dmg=[("back", "TL")])
    code, st = call(http, "/api/scan/" + new)
    assert code == 200 and st["state"] == "done" and st["card"] is None and st["match"][0]["card_id"] == "c001"
    assert st["match"][0]["clue"]["kind"] == "same"
    code, r = call(http, "/api/scan/%s/assign" % new, {"card": "c001"})
    assert code == 200 and new in r["card"]["scans"]
    assert call(http, "/api/scan/" + new)[1]["card"]["id"] == "c001"
    assert call(http, "/api/scan/%s/assign" % new, {})[0] == 400
    code, r = call(http, "/api/scan", b"{}")
    assert code == 200 and r["match"] == []
    code, _ = call(http, "/api/scan/%s/delete" % new, b"{}")
    assert code == 200 and new not in call(http, "/api/card/c001")[1]["scans"]


def _jpeg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def test_http_corner_closeups_are_card_only_and_cached(http, root):
    sid = mk(root, T["a"], low=6, high=7, text="6–7", cap=7, faces=("front",))
    r = json.loads((root / sid / "result.json").read_text())
    r["faces"]["front"]["outline"] = [[0, 0], [63, 0], [63, 88], [0, 88]]
    (root / sid / "result.json").write_text(json.dumps(r))
    ppm = 20
    img = np.zeros((90 * ppm, 65 * ppm, 3), np.uint8)
    img[:] = (0, 0, 255)                                                          # 卡外（照片上是桌面）
    img[ppm:89 * ppm, ppm:64 * ppm] = 255                                         # 卡片
    cv2.imwrite(str(root / sid / "img" / "front_original.jpg"), img)
    for k in ("tl", "br"):
        code, body = call(http, "/api/scan/%s/corner/front/%s.jpg" % (sid, k), raw=True)
        assert code == 200 and body[:2] == b"\xff\xd8"
        out = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        assert out.shape[:2] == (130, 130)                                        # 6.5 mm × 20 px/mm
        corner = out[2, 2] if k == "tl" else out[-3, -3]
        assert int(corner[2]) < 170 and int(corner[0]) > 90                       # 卡外 0.3 mm 以外塗灰（JPEG 會差一點）：沒有紅色
        assert out[65, 65].min() > 230                                            # 卡內
    assert (root / sid / "crop" / "corner_front_TL.jpg").is_file()
    assert call(http, "/api/scan/%s/corner/back/tl.jpg" % sid)[0] == 404          # 沒拍的那一面
    assert call(http, "/api/scan/%s/corner/front/xx.jpg" % sid)[0] == 404


def test_http_new_upload_slots(http, root, monkeypatch):
    sid = call(http, "/api/scan", b"{}")[1]["id"]
    small = _jpeg(np.full((64, 64, 3), 200, np.uint8))
    assert call(http, "/api/scan/%s/file/front" % sid, small)[0] == 200
    meta = {"app_build": "test-1", "device_model": "iPhone", "shots": {"front": {"lens": "wide", "zoom": 2.0}}, "card": "c001"}
    code, r = call(http, "/api/scan/%s/file/meta" % sid, meta)
    assert code == 200 and r["slot"] == "meta" and store.load_meta(sid) == meta
    assert (store.path(sid) / "upload" / "meta.json").read_bytes() == json.dumps(meta).encode()   # 原樣存
    assert call(http, "/api/scan/%s/file/meta" % sid, [1, 2])[0] == 400
    assert call(http, "/api/scan/%s/file/meta" % sid, b"{not json")[0] == 400
    assert call(http, "/api/scan/%s/file/meta" % sid, b"{" + b" " * (store.MAX_META + 10) + b"}")[0] == 413
    assert store.load_meta(sid) == meta                                           # 壞的沒有蓋掉好的
    mov = b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 200
    code, r = call(http, "/api/scan/%s/file/front_fringe" % sid, mov)
    assert code == 200 and store.upload(sid, "front_fringe").suffix == ".mov"
    code, r = call(http, "/api/scan/%s/file/back_fringe" % sid, small)
    assert code == 400 and "影片" in r["error"] and store.upload(sid, "back_fringe") is None
    assert call(http, "/api/scan/%s/file/side" % sid, b"x")[0] == 400               # 不認得的格還是 400
    monkeypatch.setattr(phone_server, "QUEUE", __import__("queue").Queue())        # 不真的算：只看 /start 收不收
    monkeypatch.setattr(phone_server, "JOBS", {})
    code, r = call(http, "/api/scan/%s/start" % sid, b"{}")
    assert code == 200 and r["state"] == "queued"


# ---------------------------------------------------------------- 第 6b 輪（伺服器）：實際分數只有一個來源、標籤分數跟著掃描、壞欄位、掃描數

def test_card_psa_is_the_only_real_grade_for_a_placed_scan(http, root):
    # S1：放進卡片的掃描還留著舊的單筆分數（result.grade），卡片上沒有分數：/api/calibration 和 CSV 都不能算它
    six(root, slab=None)
    mk(root, T["a"], low=6, high=6, text="6", cap=6, grade={"psa": 9, "company": "PSA", "cert": "123456789"})
    assert call(http, "/api/cards")[1]["cards"][0]["psa"] is None
    code, cal = call(http, "/api/calibration")
    assert code == 200 and cal["n"] == 0 and cal["records"] == []
    rows = {x["scan_id"]: x for x in csv.DictReader(io.StringIO(call(http, "/api/export.csv", raw=True)[1].decode("utf-8-sig")))}
    assert rows[T["a"]]["real_grade"] == "" and rows[T["a"]]["psa_actual"] == "9"      # 舊欄位照樣匯出，但不是實際分數
    # 單筆的 /grade 對放進卡片的掃描：寫到卡片上（填的，和 POST /api/card/<id> 同一套檢查），回卡片 id
    code, r = call(http, "/api/scan/%s/grade" % T["b"], {"psa": 8, "company": "PSA", "cert": "123456789"})
    assert code == 200 and r["card_id"] == "c001" and r["card"]["psa"]["grade"] == 8 and r["card"]["psa"]["source"] == "typed"
    assert r["card"]["stage"] == "back" and "result" not in r
    assert json.loads((root / T["b"] / "result.json").read_text()).get("grade") is None   # 這一筆自己不再另存一個分數
    assert call(http, "/api/scan/%s/grade" % T["b"], {"psa": 9.5, "company": "PSA", "cert": ""})[0] == 400   # PSA 的半分只到 8.5
    assert call(http, "/api/card/c001")[1]["psa"]["grade"] == 8
    cal = call(http, "/api/calibration")[1]
    assert {r["scan_id"]: r["real"]["grade"] for r in cal["records"]} == {T["a"]: 8, T["b"]: 8, T["c"]: 8}
    code, r = call(http, "/api/scan/%s/grade" % T["b"], {"psa": None, "company": "", "cert": ""})
    assert code == 200 and r["card"]["psa"] is None and call(http, "/api/calibration")[1]["n"] == 0
    # 不在任何一張卡的掃描：照舊寫在這一筆
    lone = "20261202-090000-5a01"
    mk(root, lone, name=None, number=None, low=8, high=9, text="8–9", cap=9)
    assert call(http, "/api/cards")[1]["tray"][0]["id"] == lone
    code, r = call(http, "/api/scan/%s/grade" % lone, {"psa": 9, "company": "PSA", "cert": ""})
    assert code == 200 and r["result"]["grade"]["psa"] == 9 and "card_id" not in r
    assert [x["scan_id"] for x in call(http, "/api/calibration")[1]["records"]] == [lone]


def test_a_grade_and_sent_in_one_body_ends_at_back(root):
    # S3：分數和「已寄出」一起送：有實際分數的卡就是「PSA 回來了」
    six(root)
    cards.overview()
    c = cards.update_card("c001", {"psa": {"grade": 9}, "stage": "sent"})
    assert c["stage"] == "back" and c["psa"]["grade"] == 9 and c["sent_at"]
    c = cards.update_card("c002", {"psa": {"grade": 8}, "stage": "skip"})
    assert c["stage"] == "back"


def test_one_bad_field_in_cards_json_does_not_break_the_home_page(http, root):
    # S3：cards.json 通過 _valid，但有一個欄位壞了：那個欄位當成空的，其他照常讀，讀的時候不寫回去
    six(root)
    call(http, "/api/cards")
    db = json.loads(cards.cards_file().read_text())
    db["cards"][0]["psa"] = "ten"
    db["cards"][0]["stage"] = "back"
    db["cards"][1]["name"] = 123
    db["cards"][1]["note"] = ["不是字"]
    db["cards"][1]["sub"] = {"x": 1}
    db["cards"][2]["psa"] = {"grade": "十", "source": "typed"}
    db["tray"] = [5, None]
    bad = json.dumps(db, ensure_ascii=False)
    cards.cards_file().write_text(bad)
    assert cards._valid(json.loads(bad))
    code, o = call(http, "/api/cards")
    assert code == 200 and [c["no"] for c in o["cards"]] == [1, 2, 3]
    c = {x["id"]: x for x in o["cards"]}
    assert c["c001"]["psa"] is None and c["c002"]["note"] == "" and c["c002"]["sub"] == ""
    assert c["c002"]["name"] == "Umbreon ex" and c["c003"]["psa"]["source"] == "label"   # 卡名從掃描讀回來、標籤分數照填（只在記憶體裡）
    assert o["tray"] == []
    assert call(http, "/api/card/c002")[0] == 200 and call(http, "/api/calibration")[0] == 200
    assert cards.cards_file().read_text() == bad                                  # 只是讀：檔案一個字都沒動
    code, r = call(http, "/api/card/c002", {"note": "真的改了"})
    assert code == 200
    db = json.loads(cards.cards_file().read_text())                               # 真的改了才寫：壞的欄位寫成空的
    assert db["cards"][0]["psa"] is None and db["cards"][1]["note"] == "真的改了" and db["tray"] == []


def test_one_bad_stage_in_cards_json_does_not_rebuild_the_file(http, root):
    # 6b 複查 H4：一張卡的 stage 壞了（"lost"、不見了）不能把整個檔案當壞的搬去 .bak 重排：
    # 填過的分數、筆記留著，卡號不變；那張卡有分數就當「PSA 回來了」，沒有就「待決定」；讀的時候不寫回去
    six(root)
    call(http, "/api/cards")
    db = json.loads(cards.cards_file().read_text())
    db["cards"][0].update(stage="lost", psa={"grade": 9, "source": "typed"}, note="角有一點白")
    db["cards"][1]["stage"] = ["sent"]                                            # 不是字（也不能拿來查表）
    db["cards"][1]["note"] = "要清潔"
    db["cards"][2].update(id="c006", no=6, stage=7)
    db["next_no"] = 7
    bad = json.dumps(db, ensure_ascii=False)
    cards.cards_file().write_text(bad)
    code, o = call(http, "/api/cards")
    assert code == 200 and [c["id"] for c in o["cards"]] == ["c001", "c002", "c006"]
    assert not list(root.parent.glob("cards.json.bak*"))
    c = {x["id"]: x for x in o["cards"]}
    assert c["c001"]["stage"] == "back" and c["c001"]["psa"]["grade"] == 9 and c["c001"]["note"] == "角有一點白"
    assert c["c002"]["stage"] == "scanned" and c["c002"]["note"] == "要清潔"
    assert c["c006"]["stage"] == "back" and c["c006"]["psa"]["source"] == "label"    # 標籤分數（只在記憶體裡）
    assert call(http, "/api/card/c006")[0] == 200 and call(http, "/api/calibration")[0] == 200
    assert cards.cards_file().read_text() == bad                                  # 只是讀：檔案一個字都沒動
    assert call(http, "/api/card/c002", {"note": "清好了"})[0] == 200
    db = json.loads(cards.cards_file().read_text())                               # 真的改了才寫：stage 寫成修好的
    assert [x["stage"] for x in db["cards"]] == ["back", "scanned", "back"] and db["next_no"] == 7
    assert db["cards"][1]["note"] == "清好了" and not list(root.parent.glob("cards.json.bak*"))


def test_the_label_grade_follows_its_scan_and_is_never_counted_twice(http, root):
    # S4：讀到標籤的掃描移到別張卡：舊的那張不再留著 PSA 10（沒有掃描、沒有填的資料就拿掉），標籤只算一次
    six(root)
    o = call(http, "/api/cards")[1]
    assert byname(o)["Team Rocket's Mimikyu"]["psa"]["source"] == "label"
    code, r = call(http, "/api/scan/%s/assign" % T["m"], {"card": "c001"})
    assert code == 200 and r["card"]["psa"]["source"] == "label" and r["card"]["psa"]["grade"] == 10
    o = call(http, "/api/cards")[1]
    assert [c["id"] for c in o["cards"]] == ["c001", "c002"] and o["n_real"] == 1
    cal = call(http, "/api/calibration")[1]
    assert cal["n_cards"] == 1 and {x["card_id"] for x in cal["records"]} == {"c001"}     # 一張卡一筆：以前是兩張卡各 PSA 10
    # 還有自己填的資料（筆記）的卡：留著，可以刪；還有掃描的卡不能刪
    call(http, "/api/scan/%s/assign" % T["m"], {"new": True})
    nc = next(c for c in call(http, "/api/cards")[1]["cards"] if T["m"] in c["scans"])
    assert nc["no"] == 4 and nc["psa"]["source"] == "label"
    assert cards.update_card(nc["id"], {"note": "盒子有刮痕"})["note"] == "盒子有刮痕"
    call(http, "/api/scan/%s/assign" % T["m"], {"card": "c002"})
    left = {c["id"]: c for c in call(http, "/api/cards")[1]["cards"]}[nc["id"]]
    assert left["scans"] == [] and left["psa"] is None and left["note"] == "盒子有刮痕"
    code, r = call(http, "/api/card/c002/delete", b"{}")
    assert code == 400 and "掃描" in r["error"]
    code, r = call(http, "/api/card/%s/delete" % nc["id"], b"")
    assert code == 200 and r["ok"] and nc["id"] not in [c["id"] for c in call(http, "/api/cards")[1]["cards"]]
    assert call(http, "/api/card/%s/delete" % nc["id"], b"")[0] == 404
    assert call(http, "/api/card/c777/delete", b"")[0] == 404


def test_deleting_the_label_scan_takes_its_grade_away(root):
    six(root)
    cards.overview()
    store.delete(T["m"])
    cards.forget_scan(T["m"])
    assert [c["no"] for c in cards.overview()["cards"]] == [1, 2]
    assert cards.calibration()["n"] == 0


def test_card_numbers_are_never_reused_after_the_highest_one_is_removed(root):
    # S7（變異測試活下來的）：最大號的卡拿掉以後，新卡不會拿回那個號碼
    six(root)
    cards.overview()
    cards.assign(T["m"], {"card": "c001"})                                        # Nº 003 沒有掃描了：拿掉
    assert [c["no"] for c in cards.overview()["cards"]] == [1, 2]
    assert json.loads(cards.cards_file().read_text())["next_no"] == 4
    pk = "20261202-090000-6a01"
    mk(root, pk, name="Pikachu", number="001/001", low=8, high=9, text="8–9", cap=9)
    assert byname(cards.overview())["Pikachu"]["no"] == 4                         # 不是 3
    cards.assign(pk, {"card": "c001"})                                            # Nº 004 也拿掉，再來一張
    mk(root, "20261202-091000-6b02", name="Eevee", number="002/002", low=8, high=9, text="8–9", cap=9)
    assert byname(cards.overview())["Eevee"]["no"] == 5


def test_scan_counts_match_the_history(http, root):
    # S5：首頁「N 次掃描」= 全部算完的掃描（和紀錄頁同一個數），還沒歸位的另外說
    six(root)
    call(http, "/api/cards")
    mk(root, "20261202-090000-7a01", name=None, number=None, low=8, high=9, text="8–9", cap=9)
    (root / "20261202-090000-7b02" / "upload").mkdir(parents=True)
    (root / "20261202-090000-7b02" / "upload" / "front.jpg").write_bytes(b"\xff\xd8x")   # 還在算的：不算
    o = call(http, "/api/cards")[1]
    hist = [s for s in call(http, "/api/history")[1]["scans"] if s.get("status") != "pending"]
    assert o["n_scans"] == len(hist) == 7 and o["n_unplaced"] == 1 and o["n_pending"] == 1


# ---------------------------------------------------------------- 第 7 輪（合約 G）：一張卡的全部掃描合起來

from tcg_grader import care, grade, sweep  # noqa: E402

GRID = [[0] * 63 for _ in range(88)]


def rc(cid, x, y, score, cls="damage", zone="corner", where="BR", kind="whitening", source="photo", **more):
    return dict({"id": cid, "x_mm": x, "y_mm": y, "w_mm": 1.0, "h_mm": 0.8, "zone": zone, "where": where, "kind": kind, "class": cls,
                 "score": score, "anomaly_strength": score, "print_expected": 0.0, "source": source, "size_mm": 1.5}, **more)


def real(root, sid, ppm=30.0, cands=None, faint=(), glare=(), blurry=(), slab=None, labels=None, sweep=True, name="Sylveon",
         edges=None, grid=None, full_art=(), ppms=None):
    """一筆「完整管線形狀」的掃描（有 zones、候選、px/mm，判定用 grade.verdict 算）。cands = {面: [候選]}；
    faint / glare = [(面, 角)]：那個角看不出淡的磨白（need_de 高）／被反光擋住。edges = {(面, 邊): 那一邊 zones 的欄位}；
    grid = {面: glare_grid}；full_art = 滿版卡的面（量不到置中）；ppms = {面: px/mm}（不給就兩面都是 ppm）。"""
    d = root / sid
    for sub in ("upload", "img", "crop"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    fs = {}
    for f in ("front", "back"):
        corners = {k: {"whitened_mm": 0.0, "judged_fraction": 0.0 if (f, k) in glare else 1.0, "outer_unjudged_fraction": 0.0,
                       "need_de": 30.0 if (f, k) in faint else 6.0} for k in cards.CORNERS}
        for c in (cands or {}).get(f, []):
            if c["zone"] == "corner":
                corners[c["where"]]["whitened_mm"] = 1.5
        fs[f] = {"ok": True, "located": True, "damage_checked": f not in blurry, "px_per_mm": (ppms or {}).get(f, ppm), "views": ["original"],
                 "quality": {"confidence": "高", "blurry": f in blurry, "warn": [], "confidence_reasons": []},
                 "centering": {"ok": True, "confidence": "高", "lr": 52.0, "tb": 52.0, "lr_sigma": 0.2, "tb_sigma": 0.2, "left_pct": 48.0,
                               "right_pct": 52.0, "top_pct": 52.0, "bottom_pct": 48.0, "worst": 52.0, "best": 52.0, "worst_sigma": 0.2, "best_sigma": 0.2},
                 "centering_manual": None, "candidates": [] if f in blurry else grade.merge([(cands or {}).get(f, [])]), "unjudged": [],
                 "glare_percent": 0.0, "shots": 1, "sweep": {"ok": sweep},
                 "zones": {"glare_grid": (grid or {}).get(f, GRID), "corners": corners,
                           "edges": {s: dict({"whitened_mm": 0.0, "judged_fraction": 1.0}, **(edges or {}).get((f, s), {})) for s in grade.SIDES}},
                 "reference": {"source": "tcgdex" if f == "front" else "back-model"}}      # 第 13b 輪 Q-031：對上了官方圖／卡背的基準，重複看到才升得了
        if f in full_art:
            fs[f].update(full_art=True, centering={"ok": False, "reason": "滿版卡"}, reference={"source": None})
        if slab:
            fs[f]["in_slab"] = True
    r = {"id": sid, "created": cards._id_time(sid), "status": "done", "card": {"name": name, "number": "XY04"}, "faces": fs,
         "labels": labels or {}, "slab": slab}
    r["caps"] = grade.caps(fs)
    r["verdict"] = grade.verdict(r)
    (d / "result.json").write_text(json.dumps(r, ensure_ascii=False))
    cards._CACHE.pop(sid, None)
    return sid


FOUR = [rc("corner-%s" % k, 1.0 if k in ("TL", "BL") else 62.0, 1.0 if k in ("TL", "TR") else 87.0, 8.0, where=k) for k in cards.CORNERS]
NAIL = lambda x=35.0, s=6.0, cid="sweep-back-border-nail": rc(cid, x, 1.5, s, zone="border", where="top", kind="pressure mark / dent", source="sweep", w_mm=3.6)


def test_card_reads_all_its_scans_and_a_less_sharp_scan_cannot_heal_a_corner(root):
    # Sylveon：40 px/mm 那次背面四個角都磨白（6）；22 px/mm 那次上面兩個角在反光裡、下面兩個角看不出淡的磨白 → 那一次自己讀 8 以上，
    # 但傷不會自己好：整張卡還是 6，而且要講為什麼
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR})
    b = real(root, T["b"], ppm=22.0, glare=[("back", "TL"), ("back", "TR")], faint=[("back", "BR"), ("back", "BL")])
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    c = cards.card_page("c001")
    m = c["merged"]
    assert m["n_scans_used"] == 2 and m["scans_used"] == [a, b] and m["predicted"]["text"] == "6"
    assert c["stamp"]["text"] == "6" and c["estimate"]["phrase"] == "預估 6（2 次掃描合起來）"
    br = next(s for s in m["sites"] if s["key"] == "back-BR")
    assert br["status"] == "decisive" and br["seen_in"] == [a] and br["unseen_in"] == [b] and br["not_seen_in"] == []
    assert c["why"][0] == "4 個角有磨白（2 次掃描合起來）"
    own_b = json.loads((root / b / "result.json").read_text())["verdict"]["predicted"]["text"]
    assert own_b != "6"                                                           # 這一次自己的讀數照舊是它自己的
    cm = cards.scan_place(b)["card_merge"]
    assert cm["card_id"] == "c001" and cm["differs"] and "整張卡 2 次掃描合起來是 6" in cm["text"]
    assert "背面右下角的白邊／磨白這次沒看清楚（這次 22 px/mm，看到的那次 40）" in cm["text"]
    assert "背面左上角的白邊／磨白這次沒看清楚（被反光或閃膜擋住）" in cm["text"]                # 沒看清楚是反光：不怪解析度
    assert cards.scan_place(a)["card_merge"]["differs"] is False


def test_a_later_sharper_scan_that_checked_the_spot_turns_it_into_a_suspect(root):
    a = real(root, T["a"], ppm=22.0, cands={"back": [FOUR[2]]})
    b = real(root, T["b"], ppm=40.0)                                              # 後來更清楚、同一個角看過了：沒有
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    m = cards.card_page("c001")["merged"]
    br = next(s for s in m["sites"] if s["key"] == "back-BR")
    assert br["status"] == "suspect" and "兩次不一致" in br["text"] and br["not_seen_in"] == [b]
    assert m["predicted"]["low"] == 10 or m["predicted"]["text"] != "8–9"


def test_an_earlier_clean_scan_does_not_cancel_a_later_decisive_one(root):
    a = real(root, T["a"], ppm=28.0)                                              # 以前那次沒有清楚很多（不到 1.3 倍）
    b = real(root, T["b"], ppm=22.0, cands={"back": [FOUR[2]]})                  # 傷可能是後來才有的：照算
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    br = next(s for s in cards.card_page("c001")["merged"]["sites"] if s["key"] == "back-BR")
    assert br["status"] == "decisive" and br["not_seen_in"] == [a]


def test_the_same_dent_seen_in_two_scans_is_damage_but_stains_stay_stains(root):
    stain = rc("stain-left-54", 1.2, 54.5, 4.0, cls="stain", zone="border", where="left", kind="stain / dent")
    a = real(root, T["a"], cands={"back": [NAIL(35.0, 8.2), stain]})
    b = real(root, T["b"], cands={"back": [NAIL(35.3, 6.3), stain]})
    c_ = real(root, T["c"], cands={"back": [stain, rc("glitter", 63.0, 41.0, 7.0, zone="edge", where="right")]})
    cards.overview()
    for sid in (b, c_):
        if sid not in cards.card_page("c001")["scans"]:
            cards.assign(sid, {"card": "c001"})
    m = cards.card_page("c001")["merged"]
    nail = next(s for s in m["sites"] if s["kind"] == "pressure mark / dent")
    assert nail["status"] == "decisive" and nail["promoted"] and nail["text"] == "2 次掃描都在同一個位置看到"
    assert nail["seen_in"] == [a, b] and nail["not_seen_in"] == [c_]
    st = next(s for s in m["sites"] if s["kind"] == "stain / dent")
    assert st["status"] == "stain" and not st["promoted"] and len(st["seen_in"]) == 3
    gl = next(s for s in m["sites"] if s["where"] == "right")
    assert gl["status"] == "suspect" and not gl["promoted"]                       # 只有一次看到：照舊是疑似
    assert m["predicted"]["text"] == "7"                                          # 表面的壓痕：照 PSA 的文字到 7
    assert any("好幾次掃描都在同一個位置看到" in n for n in m["notes"])
    one = real(root, "20261203-090000-1a01", cands={"back": [NAIL(35.0, 8.2)]}, name="Pikachu")
    cards.overview()
    pk = byname(cards.overview())["Pikachu"]
    assert next(s for s in pk["merged"]["sites"] if s["kind"] == "pressure mark / dent")["status"] == "suspect"   # 一次只是疑似


def test_blurred_scans_add_nothing_and_slab_scans_are_not_mixed_with_raw_ones(root):
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR})
    b = real(root, T["b"], blurry=("front", "back"))
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    m = cards.card_page("c001")["merged"]
    assert m["scans_used"] == [a] and any("照片糊了" in n for n in m["notes"]) and m["predicted"]["text"] == "6"
    assert "沒有算進整張卡" in cards.scan_place(b)["card_merge"]["text"]
    slab = dict(SLAB10, cert="123456789")
    s = real(root, T["c"], cands={"back": [dict(FOUR[0], **{"class": "slab_ref", "class_was": "damage"})]}, slab=slab)
    if s not in cards.card_page("c001")["scans"]:
        cards.assign(s, {"card": "c001"})
    m = cards.card_page("c001")["merged"]
    assert m["scans_used"] == [s] and m["through_slab"] and any("不混在一起" in n for n in m["notes"])
    assert not any(x["status"] == "decisive" for x in m["sites"])                 # 隔著盒子看到的點永遠不是確定的


def test_http_card_and_scan_carry_the_merge(http, root):
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR})
    b = real(root, T["b"], ppm=22.0, glare=[("back", "TL"), ("back", "TR")], faint=[("back", "BR"), ("back", "BL")])
    call(http, "/api/cards")
    if b not in call(http, "/api/card/c001")[1]["scans"]:
        call(http, "/api/scan/%s/assign" % b, {"card": "c001"})
    code, c = call(http, "/api/card/c001")
    assert code == 200 and c["merged"]["predicted"]["text"] == "6" and {"key", "face", "zone", "x_mm", "y_mm", "status", "seen_in", "not_seen_in",
                                                                         "best_ppm", "promoted", "text"} <= set(c["merged"]["sites"][0])
    code, st = call(http, "/api/scan/" + b)
    assert code == 200 and st["result"]["card_merge"]["differs"] and st["result"]["card_merge"]["card_id"] == "c001"


def test_two_sightings_count_only_when_both_are_clear_enough(root):
    # 第 7 輪修正：每一次都要到 BLOCK_SCORE 才算一次，一次很淡的留在疑似；兩次都清楚才算確定的。
    # 這裡的候選沒有量到碰到輪廓（沒有 depth_mm），所以第 7c 輪切邊的例外（_rim_twice）不適用
    rim = lambda s, y=77.0: rc("edge-right-77", 63.2, y, s, zone="edge", where="right")
    a = real(root, T["a"], cands={"back": [rim(2.1)]})
    b = real(root, T["b"], cands={"back": [rim(3.6, 77.3)]})
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    s = next(x for x in cards.card_page("c001")["merged"]["sites"] if x["where"] == "right")
    assert s["status"] == "suspect" and not s["promoted"] and s["seen_in"] == [a, b] and "只有 1 次夠清楚" in s["text"]
    real(root, T["a"], cands={"back": [rim(4.1)]})
    s = next(x for x in cards.card_page("c001")["merged"]["sites"] if x["where"] == "right")
    assert s["status"] == "decisive" and s["promoted"]


def _rim77(s, y=77.0, depth=(-0.09, 0.13), cid="edge-right-77"):
    return rc(cid, 63.2, y, s, zone="edge", where="right", depth_mm=list(depth), w_mm=0.6, h_mm=0.25)


def _rim_card(root, a_cands, b_cands, c_grid=None):
    a = real(root, T["a"], ppm=40.0, cands={"back": a_cands})
    b = real(root, T["b"], ppm=32.0, cands={"back": b_cands})
    sids = [a, b]
    if c_grid is not None:                                                        # 第三次：那裡什麼都沒看到，只有附近的反光
        sids.append(real(root, T["c"], ppm=22.0, grid={"back": c_grid}))
    cards.overview()
    for sid in sids[1:]:
        if sid not in cards.card_page("c001")["scans"]:
            cards.assign(sid, {"card": "c001"})
    m = cards.card_page("c001")["merged"]
    return m, next(x for x in m["sites"] if x["where"] == "right")


def test_a_cut_edge_mark_seen_twice_away_from_glare_counts_even_if_one_sighting_is_faint(root):
    # 第 7c 輪（out/build/wf7c/edge/）：切邊上的白點，兩次掃描在同一個位置都看到（一次 3.6、一次只有 2.1），
    # 兩次都碰到量出來的輪廓，這一面每一次那附近都沒有反光 → 當成確定的，寫出為什麼
    m, s = _rim_card(root, [_rim77(2.1, depth=(-0.27, 0.01))], [_rim77(3.6, 77.3)])
    assert s["status"] == "decisive" and s["promoted"] and len(s["seen_in"]) == 2
    assert s["text"] == "2 次掃描都在切邊同一個位置看到（1 次很清楚、1 次較淡），每一次那裡都沒有反光"
    assert any("好幾次掃描都在同一個位置看到" in n and "右邊" in n for n in m["notes"])
    assert m["counts"]["decisive"] == 1 and m["counts"]["suspect"] == 0


def test_a_cut_edge_mark_next_to_glare_in_any_scan_is_not_promoted(root):
    # 閃粉那片的對照：同樣是切邊、一次清楚一次淡、都碰到輪廓，但第三次掃描在 2.5 mm 內有反光（不在同一格）：
    # 卡片本身會亮的地方，光一樣就又會亮 → 留在疑似
    m, s = _rim_card(root, [_rim77(2.1)], [_rim77(3.6, 77.3)], c_grid=_glare_at(63.0, 79.0))
    assert s["status"] == "suspect" and not s["promoted"] and m["counts"]["decisive"] == 0


def test_a_cut_edge_mark_needs_one_clear_sighting_and_every_sighting_on_the_outline(root):
    m, s = _rim_card(root, [_rim77(2.1)], [_rim77(2.6, 77.3)])                   # 兩次都很淡
    assert s["status"] == "suspect" and not s["promoted"]
    m, s = _rim_card(root, [_rim77(2.1, depth=(0.2, 0.4))], [_rim77(3.6, 77.3)])  # 很淡的那次在輪廓裡面 0.2 mm：不算切邊上的同一點
    assert s["status"] == "suspect" and not s["promoted"]


# ---------------------------------------------------------------- 第 7 輪修正（out/build/wf7/repair-pipeline/）

def _glare_at(x, y):
    g = [row[:] for row in GRID]
    g[int(y)][min(int(x), 62)] = 1
    return g


def test_a_shiny_patch_seen_twice_is_not_promoted_when_it_lit_up_in_any_scan(root):
    # 卡主確認 Sylveon 背面右邊中間那一片是光，不是傷：OLD 在那裡是反光，NEW 看到 7.0 分的「白邊」。光一樣就又會亮，
    # 兩次看到也不能當成確定的
    glit = lambda s: rc("edge-right-41", 63.3, 40.9, s, zone="edge", where="right")
    a = real(root, T["a"], ppm=40.0, grid={"back": _glare_at(63.3, 40.9)})
    b = real(root, T["b"], ppm=32.0, cands={"back": [glit(7.0)]})
    c_ = real(root, T["c"], ppm=22.0, cands={"back": [glit(5.0)]})
    cards.overview()
    for sid in (b, c_):
        if sid not in cards.card_page("c001")["scans"]:
            cards.assign(sid, {"card": "c001"})
    m = cards.card_page("c001")["merged"]
    s = next(x for x in m["sites"] if x["where"] == "right")
    assert s["seen_in"] == [b, c_] and s["status"] == "suspect" and not s["promoted"] and "反光" in s["text"]
    assert not any(x["promoted"] for x in m["sites"])
    nail = real(root, T["a"], ppm=40.0, grid={"back": _glare_at(35.0, 1.5)}, cands={"back": [NAIL(35.0, 8.2)]})
    real(root, T["c"], ppm=22.0, cands={"back": [NAIL(35.3, 6.3)]})
    m = cards.card_page("c001")["merged"]                                         # 掃光看到的壓痕：掃光看得穿反光，照樣算
    assert next(x for x in m["sites"] if x["kind"] == "pressure mark / dent")["promoted"] and nail


def test_a_spot_you_marked_as_damage_stays_damage_after_a_sharper_clean_scan(root):
    a = real(root, T["a"], ppm=40.0, cands={"back": [NAIL(35.0, 8.2)]}, labels={"back": {"sweep-back-border-nail": "damage"}})
    b = real(root, T["b"], ppm=50.0)                                              # 後來更清楚、沒有反光、同一個地方沒看到
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    s = next(x for x in cards.card_page("c001")["merged"]["sites"] if x["kind"] == "pressure mark / dent")
    assert s["status"] == "decisive" and s["not_seen_in"] == [b] and s["text"].startswith("你確認是傷") and "兩次不一致" not in s["text"]


def test_an_edge_that_could_not_show_faint_whitening_does_not_count_as_checked(root):
    # SYL3 背面下邊 need_de 33.5（同一邊別的地方量到 0.4 mm 白邊，所以 unchecked 沒列）：那一次看不出 OLD 的那種淡白邊，
    # 不能拿來降級，也不能寫成「看過，沒有」
    nick = rc("nick-bottom-57", 57.5, 87.9, 5.0, zone="edge", where="bottom", kind="edge nick")
    a = real(root, T["a"], ppm=30.0, cands={"back": [nick]})
    b = real(root, T["b"], ppm=45.0, edges={("back", "bottom"): {"need_de": 33.5, "whitened_mm": 0.4}})
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    s = next(x for x in cards.card_page("c001")["merged"]["sites"] if x["where"] == "bottom")
    assert s["status"] == "decisive" and s["not_seen_in"] == [] and s["unseen_in"] == [b]
    real(root, T["b"], ppm=45.0, edges={("back", "bottom"): {"judged_fraction": 1.0, "outer_unjudged_fraction": 0.9}})   # 那一邊和背景分不開
    s = next(x for x in cards.card_page("c001")["merged"]["sites"] if x["where"] == "bottom")
    assert s["status"] == "decisive" and s["not_seen_in"] == []
    real(root, T["b"], ppm=45.0)                                                  # 真的看得到淡的白邊、看過沒有：照舊降成疑似
    s = next(x for x in cards.card_page("c001")["merged"]["sites"] if x["where"] == "bottom")
    assert s["status"] == "suspect" and s["not_seen_in"] == [b]


def test_full_art_front_corners_are_unsupported_not_unseen(root):
    # Umbreon ex：每一次自己看最低 8；正面的角是滿版閃卡（程式還不支援），合起來不能因為「沒看清楚的角」變成最低 6
    nick = rc("nick-BL", 4.0, 87.9, 6.5, zone="corner", where="BL", kind="edge nick")
    a = real(root, T["u1"], ppm=25.0, cands={"back": [nick]}, full_art=("front",), name="Umbreon ex")
    b = real(root, T["u2"], ppm=21.0, cands={"back": [dict(nick, score=4.0)]}, full_art=("front",), name="Umbreon ex")
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    m = cards.card_page("c001")["merged"]
    own = [json.loads((root / x / "result.json").read_text())["verdict"]["predicted"]["worst"] for x in (a, b)]
    assert m["predicted"]["worst"] is None and own == [None, None] and m["predicted"]["ceiling"]   # 正面的角沒人判過：只說最多幾分，不說最低（第 7e 輪 P-3）
    fc = [x for x in m["sites"] if x["face"] == "front" and x["zone"] == "corner"]
    assert len(fc) == 4 and all(x["text"] == grade.FOIL_TEXT for x in fc)
    assert not any("沒看清楚的角" in b_ for b_ in m["predicted"]["basis"])


def test_a_single_sighting_loses_to_a_much_sharper_earlier_clean_look(root):
    # Sylveon：OLD（40 px/mm）看過正面左上、右上角沒有；SYL3（22 px/mm）看到 9.4、17.8 → 不管先後，只能是疑似。
    # 背面四個角、指甲痕（29、35 mm）、下邊 58 mm 照舊是確定的
    back = FOUR + [NAIL(35.0, 8.2), NAIL(29.4, 7.5, "sweep-back-border-29"),
                   rc("edge-bottom-57", 57.5, 87.9, 6.0, zone="edge", where="bottom")]
    a = real(root, T["a"], ppms={"front": 40.4, "back": 39.7}, cands={"back": back})
    b = real(root, T["b"], ppms={"front": 31.3, "back": 32.2}, glare=[("front", "TL"), ("front", "TR")],
             cands={"back": FOUR[:3] + [NAIL(35.3, 6.3), rc("edge-bottom-57", 57.7, 87.8, 4.8, zone="edge", where="bottom")]})
    front = [rc("corner-front-TR", 60.9, 0.5, 17.8, where="TR"), rc("corner-front-TL", 1.9, 0.6, 9.4, where="TL")]
    c_ = real(root, T["c"], ppms={"front": 22.5, "back": 21.4}, cands={"front": front, "back": [NAIL(35.0, 6.4), NAIL(29.4, 5.4, "sweep-back-border-29")]},
              glare=[("back", k) for k in cards.CORNERS])
    cards.overview()
    for sid in (b, c_):
        if sid not in cards.card_page("c001")["scans"]:
            cards.assign(sid, {"card": "c001"})
    m = cards.card_page("c001")["merged"]
    st = {(x["face"], x["where"], round(x["x_mm"])): x for x in m["sites"] if x["status"] != "clean"}
    for k in ("TL", "TR"):
        s = next(x for x in m["sites"] if x["key"] == "front-" + k)
        assert s["status"] == "suspect" and s["not_seen_in"] == [a] and "兩次不一致" in s["text"]
    for k in cards.CORNERS:
        assert next(x for x in m["sites"] if x["key"] == "back-" + k)["status"] == "decisive"
    assert st[("back", "top", 35)]["status"] == st[("back", "top", 29)]["status"] == st[("back", "bottom", 58)]["status"] == "decisive"


def test_slab_scans_with_the_same_cert_are_one_card(root):
    # 同一個 PSA 10 評級盒拍了兩次：卡名一次讀錯（以前分成 Nº 003、Nº 004），證書號碼一樣 → 同一張卡、分數只算一次
    lab = dict(SLAB10, cert="123456789")
    mk(root, T["a"], name="Team Rocket's Mimikyu", low=9, high=10, text="9–10", slab=lab, state="graded")
    cards.overview()
    mk(root, T["b"], name="&m Rocket's Mimikyu", low=8, high=10, text="8–10", slab=lab, state="graded")
    o = cards.overview()
    assert len(o["cards"]) == 1 and o["cards"][0]["id"] == "c001" and len(cards.card_page("c001")["scans"]) == 2
    assert not o.get("tray")


def test_existing_cards_with_the_same_cert_are_merged_once_and_a_split_sticks(root):
    lab = dict(SLAB10, cert="123456789")
    mk(root, T["a"], name="Team Rocket's Mimikyu", low=9, high=10, text="9–10", slab=lab, state="graded")
    mk(root, T["b"], name="&m Rocket's Mimikyu", low=8, high=10, text="8–10", slab=lab, state="graded")
    db = {"version": 1, "next_no": 5, "tray": [], "cards": [
        dict(id="c003", no=3, name="Team Rocket's Mimikyu", sub="", name_by="scan", scans=[T["a"]], stage="back", sent_at=None,
             psa={"grade": 10, "cert": "123456789", "grader": "PSA", "source": "label", "scan": T["a"], "at": None}, note="", created="", updated=""),
        dict(id="c004", no=4, name="&m Rocket's Mimikyu", sub="", name_by="scan", scans=[T["b"]], stage="back", sent_at=None,
             psa={"grade": 10, "cert": "123456789", "grader": "PSA", "source": "label", "scan": T["b"], "at": None}, note="我的筆記", created="", updated="")]}
    cards.cards_file().write_text(json.dumps(db))
    o = cards.overview()
    assert [c["id"] for c in o["cards"]] == ["c003"]
    c = cards.card_page("c003")
    assert c["scans"] == [T["a"], T["b"]]
    saved = json.loads(cards.cards_file().read_text())
    assert saved["cards"][0]["note"] == "我的筆記" and saved["cards"][0]["psa"]["grade"] == 10
    cards.split("c003", T["b"])                                                   # 你說不是同一張：不再自動併回去
    o = cards.overview()
    assert len(o["cards"]) == 2



def _texts(x, out):
    if isinstance(x, str):
        out.append(x)
    elif isinstance(x, dict):
        for v in x.values():
            _texts(v, out)
    elif isinstance(x, list):
        for v in x:
            _texts(v, out)
    return out


def test_slab_unchecked_edges_blame_the_slab_not_the_background(root):
    # 卡主：「沒檢查，最外圈和背景分不開。如果是因為戴殼原因就算了」：評級盒裡的卡，伺服器的字也要說是盒子的關係、不叫人重拍
    lab = dict(SLAB10, cert="123456789")
    sid = real(root, T["m"], ppm=22.0, slab=lab, faint=[("back", "BR")], name="Team Rocket's Mimikyu",
               edges={("back", "top"): {"outer_unjudged_fraction": 0.9}, ("back", "right"): {"need_de": 31.7}})
    r = json.loads((root / sid / "result.json").read_text())
    whys = {(u["where"], u["why"]) for u in grade.unchecked(r["faces"]["back"])}
    assert {("top", "slab_edge"), ("right", "faint"), ("BR", "faint")} <= whys
    texts = _texts(r["verdict"], [])
    assert not [t for t in texts if "背景" in t]
    assert any("盒子的關係" in t for t in texts)
    raw = dict(r, slab=None, faces={f: dict(d, in_slab=False) for f, d in r["faces"].items()})   # 沒裝盒子的卡照舊講背景
    assert ("top", "outer") in {(u["where"], u["why"]) for u in grade.unchecked(raw["faces"]["back"])}


# ---------------------------------------------------------------- 第 7b 輪（F1–F3）：只看到一次、後來沒有的記號收起來；整張卡的處數；只有一次掃描的提醒

def _m(root, *sids):
    return grade.card_merge([(s, json.loads((root / s / "result.json").read_text())) for s in sids])


def _site(m, x, y):
    return next(s for s in m["sites"] if abs(s["x_mm"] - x) < 0.3 and abs(s["y_mm"] - y) < 0.3)


DUST = lambda x=20.0, y=30.0, s=4.0, cid="dust": rc(cid, x, y, s, cls="stain", zone="surface", where="surface", kind="white speck")
DENT = lambda x=30.0, y=50.0, s=5.0, cid="dent": rc(cid, x, y, s, zone="surface", where="surface", kind="pressure mark / dent")


def test_a_mark_seen_once_and_gone_in_a_later_as_sharp_scan_is_folded_with_a_reason(root):
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST(), DENT()]})
    b = real(root, T["b"], ppm=30.0)                                              # 一樣清楚，同一個地方什麼都沒有
    m = _m(root, a, b)
    for x, y, st in ((20.0, 30.0, "stain"), (30.0, 50.0, "suspect")):
        s = _site(m, x, y)
        assert s["status"] == st and s["fold"] == "gone" and s["fold_by"] == [b]
        assert s["fold_text"] == "只有第 1 次看到，第 2 次在同一個地方沒看到（多半是灰塵或光線）"
    assert m["counts"]["folded"] == 2 and m["counts"]["stain"] == 0 and m["counts"]["suspect"] == 0
    for s in m["sites"]:
        assert ("fold" in s) and ("fold_text" in s) and (s["fold"] is None) == (s["fold_text"] is None)


def test_folding_never_changes_the_grade_the_statuses_or_a_single_scan(root, monkeypatch):
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST(), DENT(), FOUR[2]]})
    b = real(root, T["b"], ppm=30.0, cands={"front": [DUST(5.0, 60.0, 3.0, "dust2")]})
    own = [json.loads((root / s / "result.json").read_text())["verdict"] for s in (a, b)]
    m = _m(root, a, b)
    assert any(s["fold"] for s in m["sites"])
    monkeypatch.setattr(grade, "_fold", lambda *a_, **k: None)
    m0 = _m(root, a, b)
    strip = lambda mm: [{k: v for k, v in s.items() if not k.startswith("fold")} for s in mm["sites"]]
    grade_of = lambda mm: {k: v for k, v in mm["predicted"].items() if k != "basis"}   # 依據裡的處數跟著頁面（收起來的另外講，第 7c 輪）
    assert grade_of(m0) == grade_of(m) and strip(m0) == strip(m) and m0["text"] == m["text"]
    assert own == [json.loads((root / s / "result.json").read_text())["verdict"] for s in (a, b)]


def test_never_folded_decisive_labelled_one_scan_of_the_face_or_through_a_slab(root):
    # (a) 確定的傷：只有一次看到、後來看過沒有 → 降成疑似（第 7 輪），但不收起來；分數到 3 的角
    a = real(root, T["a"], ppm=30.0, cands={"back": [FOUR[2]]})
    b = real(root, T["b"], ppm=40.0)
    s = next(x for x in _m(root, a, b)["sites"] if x["key"] == "back-BR")
    assert s["status"] == "suspect" and s["fold"] == "gone"                       # 降級的照舊可以收（之後更清楚的一次沒看到）
    real(root, T["a"], ppm=30.0, cands={"back": [FOUR[2]]}, labels={"back": {"corner-BR": "damage"}})
    s = next(x for x in _m(root, a, b)["sites"] if x["key"] == "back-BR")
    assert s["status"] == "decisive" and s["fold"] is None                        # 你按了「是傷」
    c_ = real(root, T["c"], ppm=40.0, cands={"back": [FOUR[2]]})                  # 之前看過沒有、只有最近一次看到的磨白：照算確定的，不收
    s = next(x for x in _m(root, b, c_)["sites"] if x["key"] == "back-BR")
    assert s["status"] == "decisive" and s["not_seen_in"] == [b] and s["fold"] is None
    # 你按了「不是」：那一筆不算，另一次看到的只剩一次，但這個地方你看過了，不收
    real(root, T["a"], ppm=30.0, cands={"back": [DUST()]})
    real(root, T["b"], ppm=30.0, cands={"back": [DUST(cid="dust-b")]}, labels={"back": {"dust-b": "not"}})
    c_ = real(root, T["c"], ppm=30.0)
    m = _m(root, a, b, c_)
    assert _site(m, 20.0, 30.0)["seen_in"] == [a] and _site(m, 20.0, 30.0)["fold"] is None
    real(root, T["b"], ppm=30.0)
    assert _site(_m(root, a, b, c_), 20.0, 30.0)["fold"] == "gone"               # 沒按過：收
    # 這一面只有一次判得出來（另一次背面糊了）
    real(root, T["b"], ppm=30.0, blurry=("back",))
    m = _m(root, a, b)
    assert m["n_scans_used"] == 2 and _site(m, 20.0, 30.0)["fold"] is None
    # 隔著評級盒
    slab = dict(SLAB10, cert="123456789")
    ref = dict(DUST(), **{"class": "slab_ref", "class_was": "stain"})
    real(root, T["a"], ppm=30.0, cands={"back": [ref]}, slab=slab)
    real(root, T["b"], ppm=30.0, slab=slab)
    m = _m(root, a, b)
    assert m["through_slab"] and not any(s["fold"] for s in m["sites"]) and m["counts"]["folded"] == 0


def test_folding_needs_a_scan_that_really_looked_and_saw_nothing(root):
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST(), rc("rim", 62.9, 40.0, 2.5, zone="edge", where="right")]})
    b = real(root, T["b"], ppm=29.0)                                              # 比看到的那次糊一點：不算看得一樣清楚
    m = _m(root, a, b)
    assert _site(m, 20.0, 30.0)["fold"] is None and _site(m, 20.0, 30.0)["not_seen_in"] == [b]
    real(root, T["b"], ppm=30.0, grid={"back": _glare_at(20.0, 30.0)})            # 那裡有反光
    assert _site(_m(root, a, b), 20.0, 30.0)["fold"] is None
    real(root, T["b"], ppm=30.0, edges={("back", "right"): {"need_de": grade.FAINT_DE + 5}})   # 那一邊看不出淡的白邊
    m = _m(root, a, b)
    assert _site(m, 62.9, 40.0)["fold"] is None and _site(m, 20.0, 30.0)["fold"] == "gone"
    real(root, T["b"], ppm=30.0, cands={"back": [DENT(21.5, 31.0, 2.0, "near")]})     # 2.5 mm 內看到別的東西：不是什麼都沒看到
    m = _m(root, a, b)
    assert _site(m, 20.0, 30.0)["fold"] is None and _site(m, 20.0, 30.0)["seen_in"] == [a]
    real(root, T["b"], ppm=30.0, cands={"back": [DENT(24.0, 30.0, 2.0, "far")]})      # 4 mm 外：照收
    assert _site(_m(root, a, b), 20.0, 30.0)["fold"] == "gone"
    # 只有掃光看到的：另一次有掃光也不收（結果裡沒有記掃光在哪一點有判）；另一次沒有掃光更不收
    sw = dict(DUST(), source="sweep", id="sweep-dust")
    real(root, T["a"], ppm=30.0, cands={"back": [sw]})
    for has_sweep in (True, False):
        real(root, T["b"], ppm=30.0, sweep=has_sweep)
        assert _site(_m(root, a, b), 20.0, 30.0)["fold"] is None


def test_a_mark_only_in_the_latest_scan_is_new_damage_stays_but_dust_folds(root):
    # (c) 傷會新出現：分數到 3 的傷痕只有最近一次看到 → 留著；污漬、很淡的（不到 3）之前看過沒有 → 收（not_before）
    a = real(root, T["a"], ppm=40.0)
    b = real(root, T["b"], ppm=30.0, cands={"back": [DENT(), DUST(), DENT(40.0, 20.0, 2.4, "faint")]})
    m = _m(root, a, b)
    assert _site(m, 30.0, 50.0)["status"] == "suspect" and _site(m, 30.0, 50.0)["fold"] is None
    for x, y in ((20.0, 30.0), (40.0, 20.0)):
        s = _site(m, x, y)
        assert s["fold"] == "not_before" and s["fold_by"] == [a]
        assert s["fold_text"] == "只有第 2 次看到，之前第 1 次在同一個地方看得一樣清楚卻沒有（多半是灰塵或光線）"
    # 中間那一次看到、之後那一次太糊看不了：分數到 3 的照樣留著；同一個傷之後有一次看過沒有 → 收
    c_ = real(root, T["c"], ppm=20.0)
    assert _site(_m(root, a, b, c_), 30.0, 50.0)["fold"] is None
    real(root, T["c"], ppm=30.0)
    s = _site(_m(root, a, b, c_), 30.0, 50.0)
    assert s["fold"] == "gone" and s["fold_by"] == [a, c_] and s["fold_text"].startswith("只有第 2 次看到，第 1、3 次")


def test_truths_are_never_folded_in_any_subset_or_order(root):
    # (d) 和真實卡同一種形狀（px/mm 一次比一次低）：背面四個角磨白、指甲痕兩段、污漬（三次裡看到兩次）會一直在；
    # 每一次另外有一顆只出現一次的灰塵。每一種 2 次以上的組合、每一種先後都算一次：真的東西永遠不收，灰塵至少收得到一次
    import itertools
    stain = lambda y, s: rc("stain-%d" % y, 1.2, y, s, cls="stain", zone="border", where="left", kind="stain / dent")
    nails = [NAIL(35.0, 8.2), NAIL(29.4, 7.5, "sweep-back-border-29")]
    scans = {T["a"]: (40.0, FOUR + nails + [stain(54.2, 3.1), DUST(20.0, 30.0, 4.0, "d1")]),
             T["b"]: (32.0, FOUR[:3] + nails[:1] + [stain(54.4, 2.0), DUST(40.0, 60.0, 4.0, "d2")]),
             T["c"]: (22.0, nails + [DUST(15.0, 70.0, 4.0, "d3")])}
    res = {}
    for sid, (ppm, back) in scans.items():
        real(root, sid, ppm=ppm, cands={"back": back})
        res[sid] = json.loads((root / sid / "result.json").read_text())
    truth = lambda s: s["face"] == "back" and (s["zone"] == "corner" and s["kind"] == "whitening" or s["kind"] == "pressure mark / dent"
                                              or s["kind"] == "stain / dent")
    dust_folded = 0
    for n in (2, 3):
        for order in itertools.permutations(scans, n):
            m = grade.card_merge([(sid, res[sid]) for sid in order])
            assert not [s for s in m["sites"] if truth(s) and s["fold"]], order
            dust_folded += sum(1 for s in m["sites"] if s["kind"] == "white speck" and s["fold"])
    assert dust_folded > 0


def test_counts_match_the_web_grouping_and_a_single_scan_gets_the_hint(root):
    # 同一個實體的角正反面都看到磨白：算一處（和 app.js 的 sureGroups 一樣）；收起來的另外算
    a = real(root, T["a"], ppm=30.0, cands={"back": [FOUR[0]], "front": [rc("front-TR", 62.0, 1.0, 8.0, where="TR"), DUST()]})
    b = real(root, T["b"], ppm=30.0, cands={"back": [FOUR[0]], "front": [rc("front-TR", 62.0, 1.0, 8.0, where="TR")]})
    m = _m(root, a, b)
    assert sum(s["status"] == "decisive" for s in m["sites"]) == 2
    assert m["counts"] == {"decisive": 1, "suspect": 0, "stain": 0, "folded": 1, "dust": 0, "unseen": 0, "print": 0, "faint": 0} and m["hint"] is None
    # 只有一次掃描、疑似加污漬超過 5 處：提醒再掃一次；5 處以下、或隔著評級盒，不提醒
    six_ = [DUST(10.0 + 6 * k, 30.0, 4.0, "d%d" % k) for k in range(6)]
    real(root, T["a"], ppm=30.0, cands={"back": six_})
    m = _m(root, a)
    assert m["n_scans_used"] == 1 and m["hint"] == grade.HINT_ONE_SCAN and m["counts"]["stain"] == 6
    real(root, T["a"], ppm=30.0, cands={"back": six_[:5]})
    assert _m(root, a)["hint"] is None
    real(root, T["a"], ppm=30.0, cands={"back": six_})
    assert _m(root, a, b)["hint"] is None
    real(root, T["a"], ppm=30.0, cands={"back": [dict(d, **{"class": "slab_ref"}) for d in six_]}, slab=dict(SLAB10, cert="123456789"))
    m = _m(root, a)
    assert m["through_slab"] and m["hint"] is None and m["counts"]["suspect"] == 6


def test_http_card_page_carries_fold_counts_and_hint(http, root):
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST()]})
    b = real(root, T["b"], ppm=30.0)
    call(http, "/api/cards")
    if b not in call(http, "/api/card/c001")[1]["scans"]:
        call(http, "/api/scan/%s/assign" % b, {"card": "c001"})
    code, c = call(http, "/api/card/c001")
    m = c["merged"]
    assert code == 200 and m["counts"]["folded"] == 1 and m["hint"] is None
    s = _site(m, 20.0, 30.0)
    assert s["fold"] == "gone" and "多半是灰塵或光線" in s["fold_text"]


# ---------------------------------------------------------------- 第 7b 輪審查修正（out/build/wf7b/repair-ew/）

def test_the_scan_that_looked_must_have_no_glare_anywhere_near_the_spot(root):
    # 審查：只查那一點所在的 1 mm 格。OLD 在背面右邊白點四周 5x5 格有 9 格反光，卻算「看過、沒有」。FOLD_NEAR_MM 內有一格反光就不算看過
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST()]})                   # (20, 30)
    b = real(root, T["b"], ppm=30.0, grid={"back": _glare_at(21.5, 31.5)})         # 旁邊那一格反光，那一點自己的格沒有
    s = _site(_m(root, a, b), 20.0, 30.0)
    assert s["fold"] is None and s["not_seen_in"] == [b]                          # 狀態、看過沒有照舊（只有收不收變）
    real(root, T["b"], ppm=30.0, grid={"back": _glare_at(17.6, 30.0)})             # 左邊 2.4 mm 那一格（17–18）
    assert _site(_m(root, a, b), 20.0, 30.0)["fold"] is None
    real(root, T["b"], ppm=30.0, grid={"back": _glare_at(24.0, 30.0)})             # 4 mm 外的反光：照收
    assert _site(_m(root, a, b), 20.0, 30.0)["fold"] == "gone"


def test_a_mark_2mm_away_blocks_folding_even_when_the_boxes_are_tiny(root):
    # 2.5 mm 是中心距離：外框很小（_near 不成立）時，2 mm 外看到別的東西照樣不是「什麼都沒看到」
    tiny = dict(w_mm=0.1, h_mm=0.1)
    a = real(root, T["a"], ppm=30.0, cands={"back": [dict(DUST(), **tiny)]})
    b = real(root, T["b"], ppm=30.0, cands={"back": [dict(DENT(22.0, 30.0, 2.0, "near"), **tiny)]})
    assert not grade._near(dict(DUST(), **tiny), dict(DENT(22.0, 30.0, 2.0, "near"), **tiny))
    s = _site(_m(root, a, b), 20.0, 30.0)
    assert s["seen_in"] == [a] and s["fold"] is None
    real(root, T["b"], ppm=30.0, cands={"back": [dict(DENT(23.0, 30.0, 2.0, "far"), **tiny)]})    # 3 mm 外：收
    assert _site(_m(root, a, b), 20.0, 30.0)["fold"] == "gone"


def test_a_glare_candidate_near_the_spot_also_blocks_folding(root):
    # 反光裡的候選不進 sightings，但那一次在那裡看到了東西：不是「什麼都沒看到」
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST()]})
    b = real(root, T["b"], ppm=30.0, cands={"back": [dict(DENT(21.0, 30.5, 2.0, "lit"), glare=True)]})
    s = _site(_m(root, a, b), 20.0, 30.0)
    assert s["seen_in"] == [a] and s["fold"] is None


def test_a_mark_seen_in_two_of_three_scans_is_never_folded(root):
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST()]})
    b = real(root, T["b"], ppm=30.0, cands={"back": [DUST(cid="dust-b")]})
    c_ = real(root, T["c"], ppm=30.0)                                             # 之後一樣清楚，什麼都沒有
    s = _site(_m(root, a, b, c_), 20.0, 30.0)
    assert s["seen_in"] == [a, b] and s["not_seen_in"] == [c_] and s["fold"] is None


def _doubt(root, sid, rejected=(), **kw):
    """real() 之後在背面的掃光結果加上 quality.rejected（掃光的 _relief_check 沒列出來的傷痕候選）。"""
    real(root, sid, **kw)
    f = root / sid / "result.json"
    r = json.loads(f.read_text())
    r["faces"]["back"]["sweep"] = {"ok": True, "quality": {"rejected": list(rejected), "relief_version": "7e"}}
    f.write_text(json.dumps(r, ensure_ascii=False))
    return sid


DOUBT = {"every": 0.33, "dark": 0.05, "glint": 0.5, "edge_frames": 20, "dark_frames": 10, "verdict": "doubt"}


def test_a_doubtful_sweep_sighting_counts_only_where_another_scan_sees_the_mark(root):
    """第 7f 輪（卡主的裁決）：掃光「分不出來」的一筆（固定在卡面上的記號常常只在少數幾次經過看得到：927c 背面指甲痕左段 every 0.41，界 0.35），
    別次掃描在同一個位置看到傷痕的記號時，算那一次也看到一次（兩次都看到 → 確定的）；別次沒看到的照舊（沒列的不列、列成分不出來的還是污漬那一類）。
    不是靠「邊框那一條一律列出來」。"""
    gone = lambda cid, x, verdict="doubt": {"id": cid, "x_mm": x, "y_mm": 1.5, "w_mm": 3.6, "h_mm": 0.8, "zone": "border", "kind": "pressure mark / dent",
                                            "strength": 5.2, "confidence": "中", "source": "sweep", "relief_check": dict(DOUBT, verdict=verdict)}
    a = _doubt(root, T["a"], ppm=30.0, cands={"back": [NAIL(29.4, 6.0, "sweep-back-border-29")]})
    b = _doubt(root, T["b"], ppm=30.0, rejected=[gone("sweep-back-border-x300-y015", 30.0), gone("sweep-back-border-x470-y082", 47.0)])
    m = _m(root, a, b)
    s = _site(m, 29.4, 1.5)
    assert s["status"] == "decisive" and s["promoted"] and s["seen_in"] == [a, b] and s["doubt_in"] == [b]
    assert s["ids"] == {a: ["sweep-back-border-29"]}                              # 沒列出來的那一筆不是 b 的候選：頁面上沒有它的圖
    assert "其中第 2 次（" in s["text"] and "掃光只是分不出來" in s["text"]
    assert not [x for x in m["sites"] if abs(x["x_mm"] - 47.0) < 1.0]             # 別次沒看到：不列
    assert m["counts"]["suspect"] == 0 and m["counts"]["stain"] == 0
    one = _m(root, a)                                                             # 只有 a：一次看到，疑似
    assert _site(one, 29.4, 1.5)["status"] == "suspect"
    b2 = _doubt(root, T["b"], ppm=30.0, rejected=[gone("sweep-back-border-x300-y015", 30.0, "drop")])   # 丟掉的（drop）不算
    assert _site(_m(root, a, b2), 29.4, 1.5)["status"] == "suspect"
    lost = {k: v for k, v in dict(gone("sweep-back-border-x300-y015", 30.0), lost=True).items() if k != "relief_check"}
    b4 = _doubt(root, T["b"], ppm=30.0, rejected=[lost])                          # repair2：沒列出來的 lost 不算「也看到一次」（只用在兩次都分不出來的疑似）
    assert _site(_m(root, a, b4), 29.4, 1.5)["status"] == "suspect" and _site(_m(root, a, b4), 29.4, 1.5)["seen_in"] == [a]
    # 列成「分不出來」的一筆（class unsure、relief_check.verdict doubt）：別次有傷痕的記號 → 併進去算一次，污漬那一類少一處；別次沒有 → 照舊是污漬那一類
    listed = rc("sweep-back-border-x298-y016", 29.8, 1.6, 5.0, cls="unsure", zone="border", where="top", kind="pressure mark / dent", source="sweep",
                w_mm=3.0, relief_check=DOUBT)
    b3 = _doubt(root, T["b"], ppm=30.0, cands={"back": [listed]})
    m = _m(root, a, b3)
    s = _site(m, 29.4, 1.5)
    assert s["status"] == "decisive" and s["seen_in"] == [a, b3] and s["ids"][b3] == ["sweep-back-border-x298-y016"]
    assert m["counts"]["stain"] == 0
    c_ = _doubt(root, T["c"], ppm=30.0)
    m = _m(root, b3, c_)
    assert _site(m, 29.8, 1.6)["status"] == "stain" and _site(m, 29.8, 1.6)["doubt_in"] == []


def test_a_doubtful_sighting_needs_a_real_damage_sighting_and_never_touches_a_print_label(root):
    """第 7f 輪審查（S-4）：「別次看到傷痕的記號」= 別次的傷痕候選本身（確定的、或分數到 BLOCK_SCORE 的疑似），其他都不算：
    (1) 別次只有很弱的（weak）：不能讓「沒列出來」的一筆把它變成兩次看到、算進疑似；(2) 你在別次標了印刷瑕疵的地方：分不出來的那一筆
    一律不加（以前會把印刷瑕疵變成確定的傷）；(3) 列成「分不出來」的一筆、同一次自己的記號、丟掉的（drop）、反光裡的、你按過的都不算；
    (4) 隔著評級盒的不用；(5) 併進去的那一筆不另外再算一處污漬。"""
    gone = lambda cid, x, y, s=5.2, verdict="doubt": {"id": cid, "x_mm": x, "y_mm": y, "w_mm": 1.6, "h_mm": 0.6, "zone": "surface",
                                                       "kind": "pressure mark / dent", "strength": s, "confidence": "中", "source": "sweep",
                                                       "relief_check": dict(DOUBT, verdict=verdict)}
    weak = rc("w-a", 30.0, 50.0, 2.0, zone="surface", where="surface", kind="pressure mark / dent")
    a = real(root, T["a"], ppm=30.0, cands={"back": [weak]})
    base = _site(_m(root, a, _doubt(root, T["b"], ppm=30.0)), 30.0, 50.0)
    b = _doubt(root, T["b"], ppm=30.0, rejected=[gone("g", 30.0, 50.0, s=2.0)])
    m = _m(root, a, b)
    s = _site(m, 30.0, 50.0)
    assert s["doubt_in"] == [] and s["seen_in"] == [a] and (s["status"], s["fold"]) == (base["status"], base["fold"])
    assert m["counts"]["suspect"] == 0
    # (2) 你標了印刷瑕疵（照片看到的白點，傷痕那一類）：分不出來的那一筆不加，照樣是印刷瑕疵一處、只有那一次看到
    #     （標在壓痕、只有掃光看到的記號上的印刷瑕疵本來就不算數：label_of）
    p = rc("p-a", 30.0, 50.0, 5.0, zone="surface", where="surface", kind="white speck")
    a = real(root, T["a"], ppm=30.0, cands={"back": [p]}, labels={"back": {"p-a": "print"}})
    b = _doubt(root, T["b"], ppm=30.0, rejected=[gone("g", 30.0, 50.0)])
    m = _m(root, a, b)
    s = _site(m, 30.0, 50.0)
    assert s["status"] == "print" and s["doubt_in"] == [] and s["seen_in"] == [a]
    assert (m["counts"]["decisive"], m["counts"]["print"]) == (0, 1)
    c_ = real(root, T["c"], ppm=30.0, cands={"back": [dict(p, id="p-c")]})         # 第三次沒標、看成疑似：分不出來的那一筆照樣不加
    s = _site(_m(root, a, b, c_), 30.0, 50.0)
    assert s["status"] == "print" and s["doubt_in"] == [] and b not in s["seen_in"]
    # (3) 列成「分不出來」的那一筆（候選），各種不該算的
    a = _doubt(root, T["a"], ppm=30.0, cands={"back": [NAIL(29.4, 6.0, "sweep-back-border-29")]})
    listed = lambda **kw: rc("sweep-back-border-x298-y016", 29.8, 1.6, 5.0, cls="unsure", zone="border", where="top", kind="pressure mark / dent",
                             source="sweep", w_mm=3.0, **dict({"relief_check": DOUBT}, **kw))
    for why, b_cands, labels in (("drop", [listed(relief_check=dict(DOUBT, verdict="drop"))], None),
                                 ("glare", [listed(glare=True)], None),
                                 ("label", [listed()], {"back": {"sweep-back-border-x298-y016": "not"}})):
        b = _doubt(root, T["b"], ppm=30.0, cands={"back": b_cands}, labels=labels)
        s = _site(_m(root, a, b), 29.4, 1.5)
        assert s["status"] == "suspect" and s["seen_in"] == [a] and s["doubt_in"] == [], why
    same = _doubt(root, T["a"], ppm=30.0, cands={"back": [NAIL(29.4, 6.0, "sweep-back-border-29")]}, rejected=[gone("g", 30.0, 1.5)])
    s = _site(_m(root, same, _doubt(root, T["b"], ppm=30.0)), 29.4, 1.5)      # 同一次自己的記號不算「別次看到」
    assert s["doubt_in"] == [] and "分不出來" not in s["text"]
    # (5) 併進去的那一筆不另外再算一處污漬
    b = _doubt(root, T["b"], ppm=30.0, cands={"back": [listed()]})
    m = _m(root, a, b)
    assert _site(m, 29.4, 1.5)["doubt_in"] == [b] and not _site(m, 29.4, 1.5).get("with")   # 污漬那一筆沒有另外留著（再被併進來）
    assert not [x for x in m["sites"] if x["status"] == "stain" and abs(x["x_mm"] - 29.8) < 1.0 and abs(x["y_mm"] - 1.6) < 1.0]
    # (4) 隔著評級盒：全部只供參考，不用分不出來的那一筆
    lab = dict(SLAB10, cert="123456789")
    a = _doubt(root, T["a"], ppm=30.0, slab=lab, cands={"back": [NAIL(29.4, 6.0, "sweep-back-border-29")]})
    b = _doubt(root, T["b"], ppm=30.0, slab=lab, cands={"back": [NAIL(29.4, 6.0, "sweep-back-border-29b")]}, rejected=[gone("g", 30.0, 1.5)])
    m = _m(root, a, b)
    assert m["through_slab"] and all(not x.get("doubt_in") for x in m["sites"]) and not any("分不出來" in x["text"] for x in m["sites"])


def test_the_same_doubtful_mark_in_two_scans_is_listed_once_as_a_suspect_never_decisive(root):
    """repair2（第 7f 輪第二次修 R-2）：同一個位置只有「分不出來」的掃光記號（列成分不出來的、沒列出來的 doubt、沒列出來的 lost），
    但在兩次以上不同的掃描都有（Sylveon 背面 50.2, 30.4：四次掃光都有同一條線）：合成一處疑似，不升成確定的，句子講清楚。
    同一次的兩筆不算兩次；只有一次的不列；你標了印刷瑕疵的地方不加；反光的、你按過的不收；隔著評級盒的不用；那裡已經有別的傷痕記錄時照原本的規則；
    列成分不出來的那一筆原本的污漬那一類記錄拿掉（不算兩次）。"""
    rej = lambda cid, x=40.0, y=30.0, s=5.2, **kw: dict({"id": cid, "x_mm": x, "y_mm": y, "w_mm": 3.0, "h_mm": 0.5, "zone": "surface",
                                                        "kind": "pressure mark / line", "strength": s, "confidence": "中", "source": "sweep",
                                                        "relief_check": DOUBT}, **kw)
    lost = lambda cid, x=40.0, y=30.0: {k: v for k, v in rej(cid, x, y, lost=True).items() if k != "relief_check"}
    listed = lambda cid, **kw: rc(cid, 40.0, 30.0, 5.0, cls="unsure", zone="surface", where="surface", kind="pressure mark / line",
                                  source="sweep", w_mm=3.0, **dict({"relief_check": DOUBT}, **kw))
    near = lambda m: [s for s in m["sites"] if s["face"] == "back" and abs(s["x_mm"] - 40.0) < 1.5 and abs(s["y_mm"] - 30.0) < 1.5]
    # 兩次掃描、兩筆沒列出來的（分數都到 BLOCK_SCORE、壓痕那一種）：一處疑似，不是確定的
    a = _doubt(root, T["a"], rejected=[rej("g-a")])
    b = _doubt(root, T["b"], rejected=[rej("g-b")])
    m = _m(root, a, b)
    (s,) = near(m)
    assert (s["status"], s["promoted"], s["seen_in"], s["fold"]) == ("suspect", False, [a, b], None)
    assert s["text"] == grade.DOUBT_AGAIN_TEXT % 2 and "也算看到一次" not in s["text"], s["text"]
    assert s["ids"] == {} and m["counts"]["decisive"] == 0 and m["counts"]["suspect"] == 1
    c_ = _doubt(root, T["c"], rejected=[rej("g-c")])
    (s,) = near(_m(root, a, b, c_))
    assert s["status"] == "suspect" and s["text"].startswith("3 次掃描的掃光") and not s["promoted"]
    # 同一次掃描的兩筆：不算兩次
    a = _doubt(root, T["a"], rejected=[rej("g-a"), rej("g-a2", x=40.6)])
    assert near(_m(root, a, _doubt(root, T["b"]))) == []
    # 沒列出來的 lost 和別次的 doubt：算；只有一次的 lost：不列
    a = _doubt(root, T["a"], rejected=[lost("l-a")])
    (s,) = near(_m(root, a, _doubt(root, T["b"], rejected=[rej("g-b")])))
    assert s["status"] == "suspect" and s["seen_in"] == [a, T["b"]]
    assert near(_m(root, a, _doubt(root, T["b"]))) == []
    # 列成分不出來的那一筆 + 別次沒列出來的：一處疑似，原本那一筆污漬那一類的記錄不另外留（不算兩次）
    a = _doubt(root, T["a"], cands={"back": [listed("u-a")]})
    m = _m(root, a, _doubt(root, T["b"], rejected=[rej("g-b")]))
    (s,) = near(m)
    assert s["status"] == "suspect" and s["ids"] == {a: ["u-a"]} and m["counts"]["stain"] == 0
    # 反光裡的、你按過「不是」的那一筆不收：只剩一次，不列；那一筆自己照舊（反光的不列，按了不是的不列）
    for why, kw, labels in (("glare", {"glare": True}, None), ("label", {}, {"back": {"u-a": "not"}})):
        a = _doubt(root, T["a"], cands={"back": [listed("u-a", **kw)]}, labels=labels)
        assert not [x for x in near(_m(root, a, _doubt(root, T["b"], rejected=[rej("g-b")]))) if x["status"] == "suspect"], why
    # 你在哪一次標了印刷瑕疵（照片看到的白點）的地方：不加
    p = rc("p-c", 40.0, 30.0, 2.0, cls="unsure", zone="surface", where="surface", kind="white speck")
    a, b = _doubt(root, T["a"], rejected=[rej("g-a")]), _doubt(root, T["b"], rejected=[rej("g-b")])
    c_ = real(root, T["c"], cands={"back": [p]}, labels={"back": {"p-c": "print"}})
    m = _m(root, a, b, c_)
    assert [x["status"] for x in near(m)] == ["print"] and m["counts"]["suspect"] == 0
    # 那裡別次已經有一筆很弱的傷痕記錄：照原本的規則（很淡的疑似），分不出來的兩筆不加進去，也不會兩次就升成確定的
    w = rc("w-c", 40.0, 30.0, 2.0, zone="surface", where="surface", kind="pressure mark / line")
    m = _m(root, a, b, real(root, T["c"], cands={"back": [w]}))
    (s,) = near(m)
    assert (s["status"], s["seen_in"], s["doubt_in"]) == ("suspect", [T["c"]], []) and m["counts"]["decisive"] == 0
    # 隔著評級盒：不用
    lab = dict(SLAB10, cert="123456789")
    a = _doubt(root, T["a"], slab=lab, rejected=[rej("g-a")])
    b = _doubt(root, T["b"], slab=lab, rejected=[rej("g-b")])
    m = _m(root, a, b)
    assert m["through_slab"] and near(m) == []


def test_two_lost_marks_need_two_scans_and_an_owner_not_blocks_the_repeat_rule(root):
    """repair3：(1) 沒列出來的 lost 兩筆、在兩次不同的掃描的同一個位置：一處疑似；同一次掃描的兩筆 lost：不列。
    (2) T-2：你在其中一次按了「不是」的地方（同一個 _same_site，以你按的那一筆為準），別的兩次只有分不出來的記號：不列疑似；
    沒按「不是」照樣列；「不是」按在卡面別的地方不擋。"""
    rej = lambda cid, x=40.0, y=30.0: {"id": cid, "x_mm": x, "y_mm": y, "w_mm": 3.0, "h_mm": 0.5, "zone": "surface", "kind": "pressure mark / line",
                                       "strength": 5.2, "confidence": "中", "source": "sweep", "relief_check": DOUBT}
    lost = lambda cid, x=40.0, y=30.0: {k: v for k, v in rej(cid, x, y).items() if k != "relief_check"} | {"lost": True}
    listed = lambda cid, x=40.0, y=30.0: rc(cid, x, y, 5.0, cls="unsure", zone="surface", where="surface", kind="pressure mark / line",
                                            source="sweep", w_mm=3.0, relief_check=DOUBT)
    near = lambda m: [s for s in m["sites"] if s["face"] == "back" and abs(s["x_mm"] - 40.0) < 1.5 and abs(s["y_mm"] - 30.0) < 1.5]
    a, b = _doubt(root, T["a"], rejected=[lost("l-a")]), _doubt(root, T["b"], rejected=[lost("l-b", x=40.4)])
    (s,) = near(_m(root, a, b))
    assert (s["status"], s["seen_in"], s["promoted"], s["text"]) == ("suspect", [a, b], False, grade.DOUBT_AGAIN_TEXT % 2)
    a = _doubt(root, T["a"], rejected=[lost("l-a"), lost("l-a2", x=40.4)])
    assert near(_m(root, a, _doubt(root, T["b"]))) == []
    # (2) A 那一次列成分不出來的那一筆你按了「不是」，B、C 沒列出來的 doubt 在同一個位置
    b, c_ = _doubt(root, T["b"], rejected=[rej("g-b")]), _doubt(root, T["c"], rejected=[rej("g-c", x=40.3)])
    a = _doubt(root, T["a"], cands={"back": [listed("u-a")]}, labels={"back": {"u-a": "not"}})
    m = _m(root, a, b, c_)
    assert near(m) == [] and m["counts"]["suspect"] == 0
    a = _doubt(root, T["a"], cands={"back": [listed("u-a")]})                          # 沒按：三次都有，一處疑似
    (s,) = near(_m(root, a, b, c_))
    assert s["status"] == "suspect" and s["seen_in"] == [a, b, c_] and s["text"] == grade.DOUBT_AGAIN_TEXT % 3
    a = _doubt(root, T["a"], cands={"back": [listed("u-a"), listed("u-far", x=10.0, y=60.0)]}, labels={"back": {"u-far": "not"}})
    (s,) = near(_m(root, a, b, c_))                                                     # 「不是」按在別的地方：不擋
    assert s["status"] == "suspect" and s["seen_in"] == [a, b, c_]
    a = _doubt(root, T["a"], cands={"back": [DENT(40.0, 30.0, 4.0, "n-a")]}, labels={"back": {"n-a": "not"}})
    assert near(_m(root, a, b, c_)) == []                                               # 你按了「不是」的是照片看到的那一筆：一樣不列
    # (3) g52：沒列出來的那一筆和同一次列出來的另一筆 id 一樣（真的有：927c 正面 sweep-front-border-x022-y276，沒列出來的壓痕和列出來的
    # 沿著印刷框的痕跡同一個 id）：沒列出來的那一筆算進去時，不能把列出來的那一筆（污漬那一類的記錄）拿掉
    frame = rc("same-id", 40.0, 30.0, 3.0, cls="unsure", zone="surface", where="surface", kind=sweep.KIND_FRAME, source="sweep")
    a = _doubt(root, T["a"], cands={"back": [frame]}, rejected=[rej("same-id")])
    b = real(root, T["b"], cands={"back": [DENT(40.0, 30.0, 5.0, "d-b")]})
    m = _m(root, a, b)
    (s,) = near(m)                                                                      # 列出來的那一筆照舊掛在同一處（with）
    assert s["status"] == "decisive" and s["doubt_in"] == [a] and [w["ids"] for w in s.get("with") or []] == [{a: ["same-id"]}], s


REJ4 = lambda cid, x=40.0, y=30.0, **kw: dict({"id": cid, "x_mm": x, "y_mm": y, "w_mm": 1.6, "h_mm": 0.5, "zone": "surface", "kind": "pressure mark / dent",
                                               "strength": 3.7, "confidence": "中", "source": "sweep", "relief_check": DOUBT}, **kw)
NEAR4 = lambda m, face="back": [s for s in m["sites"] if s["face"] == face and abs(s["x_mm"] - 40.0) < 1.5 and abs(s["y_mm"] - 30.0) < 1.5]


def _r(root, sid):
    return json.loads((root / sid / "result.json").read_text())


def _answer(http, site, value):
    """網頁的 labelSite：標在 site.label_ids 每一次的每一個 id 上（伺服器的 label 動作）。"""
    for sid, ids in site["label_ids"].items():
        for cid in ids:
            code, r = call(http, "/api/scan/%s/label" % sid, {"face": site["face"], "id": cid, "value": value})
            assert code == 200, r
            assert r["result"]["labels"]["back"].get(cid) == value


def test_an_owner_answers_a_doubt_site_made_only_of_unlisted_marks(http, root):
    """repair4（R-1、R-2、R-3）：整張卡那一頁「好幾次掃光都分不出來」的疑似只有沒列出來的記號（quality.rejected 的 doubt、lost）時，
    ids 是空的（沒有圖），以前按「是傷／不是」找不到可以標的、什麼都沒標。現在 card_merge 給 label_ids（每一次的那幾個 id），
    伺服器的 label 收沒列出來的記號的 id，grade 照標記算：不是 → 不列（和你說不是傷的候選一樣）；是傷 → 你確認的傷（和你確認的候選一樣算進估計）；
    再按一次取消 → 回到原本的樣子。這一次自己的判定（verdict）完全不變：那一筆不是這一次的候選。"""
    a = _doubt(root, T["a"], rejected=[REJ4("g-x")])
    b = _doubt(root, T["b"], rejected=[REJ4("g-y", x=40.3, lost=True)])
    base = _m(root, a, b)
    (s,) = NEAR4(base)
    assert (s["status"], s["text"], s["ids"]) == ("suspect", grade.DOUBT_AGAIN_TEXT % 2, {})
    assert s["label_ids"] == {a: ["g-x"], b: ["g-y"]} and s["printable"] is False
    # 同一次掃描在這一處有兩筆記號：兩個 id 都要列（只標一個的話另一筆還在，這一處按了「不是」也不會消失）
    two = _m(root, _doubt(root, T["m"], rejected=[REJ4("g-1"), REJ4("g-2", x=40.2)]), b)
    assert NEAR4(two)[0]["label_ids"] == {T["m"]: ["g-1", "g-2"], b: ["g-y"]}
    own = {sid: _r(root, sid)["verdict"] for sid in (a, b)}
    feats = {sid: grade.features(_r(root, sid)) for sid in (a, b)}
    # 不是
    _answer(http, s, "not")
    m = _m(root, a, b)
    assert NEAR4(m) == [] and m["counts"]["suspect"] == base["counts"]["suspect"] - 1
    clean = _m(root, _doubt(root, T["c"]), _doubt(root, T["u1"]))                  # 那裡什麼都沒有的兩次：一樣
    assert {k: m["predicted"][k] for k in ("low", "high", "worst", "text")} == {k: clean["predicted"][k] for k in ("low", "high", "worst", "text")}
    assert m["counts"] == clean["counts"]
    for sid in (a, b):                                                              # R-3：這一次自己的判定、特徵向量的標記數不變
        r = _r(root, sid)
        assert r["verdict"] == own[sid] and grade.verdict(r) == own[sid]
        assert r["features"]["back_n_label_not"] == 0 and r["features"] == feats[sid]
    # 取消
    _answer(http, s, None)
    assert _m(root, a, b) == base
    # 是傷：你確認的傷，和同一個位置、同一種你確認的候選一樣算
    _answer(http, s, "damage")
    m = _m(root, a, b)
    (d,) = NEAR4(m)
    assert (d["status"], d["text"], d["seen_in"], d["ids"]) == ("decisive", "你確認是傷", [a, b], {})
    assert d["label_ids"] == s["label_ids"]
    assert (m["counts"]["decisive"], m["counts"]["suspect"]) == (base["counts"]["decisive"] + 1, base["counts"]["suspect"] - 1)
    listed = lambda cid, x: rc(cid, x, 30.0, 3.7, zone="surface", where="surface", kind="pressure mark / dent", source="sweep", w_mm=1.6, h_mm=0.5)
    c_ = real(root, T["c"], cands={"back": [listed("l-x", 40.0)]}, labels={"back": {"l-x": "damage"}})
    u_ = real(root, T["u1"], cands={"back": [listed("l-y", 40.3)]}, labels={"back": {"l-y": "damage"}})
    ref = _m(root, c_, u_)
    (rd,) = NEAR4(ref)
    assert (rd["status"], rd["text"], rd["kind"], rd["score"]) == (d["status"], d["text"], d["kind"], d["score"])
    assert m["predicted"] == ref["predicted"] and m["counts"] == ref["counts"]
    for sid in (a, b):
        assert _r(root, sid)["verdict"] == own[sid] and _r(root, sid)["features"] == feats[sid]
    # 取消
    _answer(http, s, None)
    assert _m(root, a, b) == base
    # 印刷瑕疵：掃光看到的壓痕不會是印刷（printable），伺服器不收（網頁也不放那個按鈕：site.printable）；不認得的 id 照舊 404
    code, r = call(http, "/api/scan/%s/label" % a, {"face": "back", "id": "g-x", "value": "print"})
    assert code == 400 and "不會是印刷瑕疵" in r["error"]
    assert call(http, "/api/scan/%s/label" % a, {"face": "back", "id": "nope", "value": "not"})[0] == 404
    # drop 的（不是 doubt 也不是 lost）不收
    _doubt(root, T["m"], rejected=[REJ4("g-drop", relief_check=dict(DOUBT, verdict="drop"))])
    assert call(http, "/api/scan/%s/label" % T["m"], {"face": "back", "id": "g-drop", "value": "not"})[0] == 404
    # 隔著評級盒：整張卡只供參考，沒列出來的記號上的標記不用（網頁也不放按鈕）
    lab = dict(SLAB10, cert="123456789")
    m = _m(root, _doubt(root, T["u1"], slab=lab, rejected=[REJ4("g-s1")], labels={"back": {"g-s1": "damage"}}),
           _doubt(root, T["u2"], slab=lab, rejected=[REJ4("g-s2", x=40.3)], labels={"back": {"g-s2": "damage"}}))
    assert m["through_slab"] and NEAR4(m) == []


def test_one_label_on_an_id_shared_by_an_unlisted_mark_and_a_listed_candidate_applies_to_both(root):
    """repair4（R-2）：真的有沒列出來的記號和同一次列出來的候選同一個 id（927c 正面 sweep-front-border-x022-y276）。標記存在 id 上，兩筆都照它算。"""
    frame = rc("same-id", 40.0, 30.0, 3.0, cls="unsure", zone="surface", where="surface", kind=sweep.KIND_FRAME, source="sweep")
    mk_ = lambda lab: (_doubt(root, T["a"], cands={"back": [frame]}, rejected=[REJ4("same-id")], labels={"back": {"same-id": lab}} if lab else None),
                       _doubt(root, T["b"], rejected=[REJ4("g-b", x=40.3)]))
    m = _m(root, *mk_(None))
    again = [s for s in NEAR4(m) if s["status"] == "suspect"]
    assert len(again) == 1 and again[0]["label_ids"] == {T["a"]: ["same-id"], T["b"]: ["g-b"]} and again[0]["ids"] == {}
    assert [s["status"] for s in NEAR4(m) if s is not again[0]] == ["stain"]          # 列出來的那一筆（沿著印刷框的痕跡）自己一處
    m = _m(root, *mk_("not"))                                                          # 不是：兩筆都不算（疑似不列、痕跡那一處也不列）
    assert [s["status"] for s in NEAR4(m)] == []
    m = _m(root, *mk_("damage"))                                                       # 是傷：同一處、你確認的傷，沒有另外的疑似
    (s,) = NEAR4(m)
    assert (s["status"], s["seen_in"], s["doubt_in"]) == ("decisive", [T["a"], T["b"]], [T["b"]]) and m["counts"]["suspect"] == 0
    assert s["text"].startswith("你確認是傷；其中第 2 次")                             # b 那一筆沒標：別次（你確認的）在同一個位置，算看到一次（第 7f 輪的規則）
    assert s["ids"] == {T["a"]: ["same-id"]} and s["label_ids"] == {T["a"]: ["same-id"], T["b"]: ["g-b"]}   # 同一個 id 只列一次


def test_only_a_usable_not_at_that_place_blocks_the_repeat_doubt_rule(root):
    """repair4（獨立檢查留下的 n02、n03、n06、n07）：只有「不是」擋「好幾次分不出來」那一條；
    另一面同一個 x、y 的「不是」、反光候選上的「不是」、沒辦法用的那一面上的「不是」都不擋。"""
    b, c_ = _doubt(root, T["b"], rejected=[REJ4("g-b")]), _doubt(root, T["c"], rejected=[REJ4("g-c", x=40.3)])
    listed = lambda cid, **kw: rc(cid, 40.0, 30.0, 5.0, cls="unsure", zone="surface", where="surface", kind="pressure mark / line",
                                  source="sweep", w_mm=3.0, relief_check=DOUBT, **kw)
    def again(a):
        return [s for s in NEAR4(_m(root, a, b, c_)) if s["status"] == "suspect" and s["text"] == grade.DOUBT_AGAIN_TEXT % 2]
    a = _doubt(root, T["a"], cands={"back": [listed("u-a")]}, labels={"back": {"u-a": "not"}})
    assert again(a) == []                                                              # 對照：「不是」擋
    a = _doubt(root, T["a"], rejected=[REJ4("g-a")], labels={"back": {"g-a": "not"}})
    assert again(a) == []                                                              # repair4：按在沒列出來的記號上的「不是」一樣擋（之後別次又看到也不列）
    # n02：污漬那一類的候選你按了「是傷」：不是「不是」，不擋（你確認的那一處自己照算）
    st = rc("s-a", 40.0, 30.0, 3.0, cls="stain", zone="surface", where="surface", kind="疑似污漬／髒汙（可能擦得掉）", source="photo")
    a = _doubt(root, T["a"], cands={"back": [st]}, labels={"back": {"s-a": "damage"}})
    assert len(again(a)) == 1 and [s["text"] for s in NEAR4(_m(root, a, b, c_)) if s["status"] == "decisive" and s["text"].startswith("你確認是傷")] != []
    # n03：另一面（正面）同一個 x、y 的「不是」：不擋背面的
    fr = rc("f-a", 40.0, 30.0, 5.0, cls="unsure", zone="surface", where="surface", kind="pressure mark / line", source="sweep", w_mm=3.0)
    a = _doubt(root, T["a"], cands={"front": [fr]}, labels={"front": {"f-a": "not"}})
    assert len(again(a)) == 1
    # n06：反光裡的候選上的「不是」：不擋
    a = _doubt(root, T["a"], cands={"back": [listed("u-a", glare=True)]}, labels={"back": {"u-a": "not"}})
    assert len(again(a)) == 1
    # n07：沒辦法用的那一面（照片糊了）上的「不是」：不擋（正面照樣可以用，這一次還在合併裡）
    a = _doubt(root, T["a"], blurry=("back",))
    r = _r(root, a)
    r["faces"]["back"]["candidates"] = grade.merge([[listed("u-a")]])
    r["labels"] = {"back": {"u-a": "not"}}
    (root / a / "result.json").write_text(json.dumps(r, ensure_ascii=False))
    assert a in _m(root, a, b, c_)["scans_used"] and len(again(a)) == 1


def test_labels_on_unlisted_marks_follow_the_mark_after_a_rerun(root):
    """repair4（R-4）：重算以後 id 跟著位置變（差 0.1 mm 就換 id）。標在沒列出來的記號上的標記和候選上的一樣搬到同一個東西現在的那一筆
    （還是沒列出來 → 新的那一筆；這次列出來了 → 那個候選）；找不到的照舊留在舊的 id 上，card_merge 的 label_ids 只有現在的 id，網頁照它讀，
    不會顯示舊的答案。候選上的標記照舊只搬到候選。"""
    from tcg_grader import scan
    face = lambda cands=(), rej=(): {"ok": True, "candidates": [grade.explain(dict(c)) for c in cands],
                                     "sweep": {"ok": True, "quality": {"rejected": list(rej)}}}
    old = {"faces": {"back": face(rej=[REJ4("g-old")])}}
    # 還是沒列出來，位置差 0.1 mm（id 換了）
    assert scan.keep_labels(old, {"back": face(rej=[REJ4("g-new", x=40.1)])}, {"back": {"g-old": "not"}}) == {"back": {"g-new": "not"}}
    # 這次列出來了（同一個位置、同一種：壓痕）
    now = face(cands=[rc("c-new", 40.1, 30.0, 4.0, zone="surface", where="surface", kind="pressure mark / dent", source="sweep", w_mm=1.6, h_mm=0.5)])
    assert scan.keep_labels(old, {"back": now}, {"back": {"g-old": "damage"}}) == {"back": {"c-new": "damage"}}
    # 同一個 id 還在：不動
    assert scan.keep_labels(old, {"back": face(rej=[REJ4("g-old")])}, {"back": {"g-old": "not"}}) == {"back": {"g-old": "not"}}
    # 找不到（離很遠）：留在舊的 id
    assert scan.keep_labels(old, {"back": face(rej=[REJ4("g-far", x=50.0)])}, {"back": {"g-old": "not"}}) == {"back": {"g-old": "not"}}
    # 候選上的標記：候選不見了、同一個位置只剩沒列出來的記號 → 不搬到它上面（照舊）
    was = {"faces": {"back": face(cands=[rc("c-old", 40.0, 30.0, 4.0, zone="surface", where="surface", kind="pressure mark / dent", source="sweep", w_mm=1.6, h_mm=0.5)])}}
    assert scan.keep_labels(was, {"back": face(rej=[REJ4("g-new", x=40.1)])}, {"back": {"c-old": "not"}}) == {"back": {"c-old": "not"}}
    # 留在舊 id 上的標記：card_merge 不認得（這一處照樣是疑似），label_ids 只有現在的 id
    a = _doubt(root, T["a"], rejected=[REJ4("g-new", x=40.1)], labels={"back": {"g-old": "not"}})
    b = _doubt(root, T["b"], rejected=[REJ4("g-b", x=40.3)])
    (s,) = NEAR4(_m(root, a, b))
    assert s["status"] == "suspect" and s["label_ids"] == {a: ["g-new"], b: ["g-b"]}


def test_a_sweep_shape_is_never_worded_as_a_stain(root):
    """repair2：掃光看到的形狀（壓痕、線、掃光的「分不出來」的點）不講成污漬、不叫人清潔、不給吹塵的建議；平光下的顏色照舊。"""
    listed = rc("u-a", 40.0, 30.0, 5.0, cls="unsure", zone="surface", where="surface", kind="pressure mark / line", source="sweep",
                relief_check=DOUBT)
    colour = rc("s-a", 10.0, 50.0, 3.0, cls="stain", zone="surface", where="surface", kind="疑似污漬／髒汙（可能擦得掉）", source="sweep")
    a = real(root, T["a"], cands={"back": [listed, colour]})
    m = _m(root, a)
    rel, st = _site(m, 40.0, 30.0), _site(m, 10.0, 50.0)
    assert rel["status"] == st["status"] == "stain"
    assert rel["text"] == grade.RELIEF_SITE_TEXT % 1 and "污漬" not in rel["text"] and "清潔" not in rel["text"]
    assert st["text"] == grade.STAIN_SITE_TEXT % 1
    point = rc("p-b", 40.2, 30.0, 3.0, cls="stain", zone="surface", where="surface", kind="疑似污漬／髒汙（可能擦得掉）", source="sweep")
    m = _m(root, a, real(root, T["b"], cands={"back": [point]}))                 # 同一處：一次是形狀、一次是顏色
    assert _site(m, 40.0, 30.0)["text"] == grade.MIXED_SITE_TEXT % 2
    # repair3（T-3）：有顏色也有形狀的一處，兩半都講：先斜著照（凹下去的算傷），沒凹下去的顏色照污漬（清潔後重拍，還在才算傷）
    assert grade.FAINT_ASK in grade.MIXED_SITE_TEXT and "沒凹下去的顏色當成污漬，清潔後重拍，還在就當成傷" in grade.MIXED_SITE_TEXT
    assert grade.RELIEF_KINDS[-2:] == (sweep.KIND_UNSURE, sweep.KIND_FRAME)
    # 送評前要注意的事：掃光的形狀 → 先斜著照確認（不吹、不清潔）；照片看到的細線、平光下的顏色照舊
    c = grade.merge([[listed]])[0]
    assert care.advise(c)["key"] == "relief" and "吹" not in care.advise(c)["plain"] + care.advise(c)["check"]
    assert care.advise(rc("x", 1, 1, 1, cls="unsure", kind="scratch-like line"))["key"] == "unsure"
    assert care.advise(grade.merge([[colour]])[0])["key"] == "stain"
    assert grade.relief_item(c) and not grade.relief_item(grade.merge([[colour]])[0])
    # 掃光沒列出來的記號那一句：伺服器數（doubt 和 lost 都算，drop 不算），句子講現在的規則
    q = {"rejected": [{"relief_check": {"verdict": "doubt"}}, {"lost": True}, {"relief_check": {"verdict": "drop"}}, {}]}
    assert grade.unlisted_text(q) == "另有 2 個記號%s，沒有列出來；%s。" % (grade.DOUBT_WHY, grade.DOUBT_MERGE)
    assert grade.unlisted_text({"rejected": [{"relief_check": {"verdict": "drop"}}]}) is None and grade.unlisted_text({}) is None
    assert "別次掃描在同一個位置看到傷痕，這一次也算看到一次" in grade.DOUBT_MERGE and "列成疑似" in grade.DOUBT_MERGE
    # 照片（不是掃光）看到的「像刮痕的線」不是掃光的形狀：照舊
    assert grade.relief_item({"kind": "scratch-like line", "source": "photo"}) is False
    assert grade.relief_item({"kind": "scratch-like line", "sources": ["photo", "sweep"]}) is True
    assert grade.relief_item({"kind": sweep.KIND_STAIN, "source": "sweep"}) is False


def test_card_why_keeps_one_bracket_when_a_reason_follows_an_unseen_note(root):
    """第 7f 輪：「這次沒看清楚（這次 30 px/mm，看到的那次 40）」後面再接升成確定的理由，以前是兩個括號連在一起，現在接在同一個括號裡。"""
    b = real(root, T["b"], ppm=30.0)
    r = json.loads((root / b / "result.json").read_text())
    site = {"status": "decisive", "seen_in": [T["a"]], "unseen_in": [b], "face": "back", "where": "right", "where_zh": "右邊", "zone": "edge",
            "kind_zh": "白邊／磨白", "promoted": True, "text": "2 次掃描都在切邊同一個位置看到", "best_ppm": 40.0}
    merged = {"predicted": {"text": "6"}, "n_scans_used": 2, "scans_used": [T["a"], b], "sites": [site]}
    t = grade.scan_vs_card(merged, b, r)["text"]
    assert "背面右邊的白邊／磨白這次沒看清楚（這次 30 px/mm，看到的那次 40；2 次掃描都在切邊同一個位置看到）" in t and "）（" not in t, t


def test_a_bump_that_is_damage_on_its_own_stays_its_own_place(root):
    """第 7f 輪：另一面只因為兩次看到才升成確定的那一塊（promoted）併進壓痕；自己就確定的（你按了是傷）不併，照樣是一處。"""
    bump = lambda cid: rc(cid, 33.5, 1.5, 5.0, zone="border", where="top", kind="pressure mark / dent", source="sweep", w_mm=3.0)
    a = real(root, T["a"], ppm=30.0, cands={"back": [NAIL(29.4, cid="nail-a")], "front": [bump("bump-a")]}, labels={"front": {"bump-a": "damage"}})
    b = real(root, T["b"], ppm=30.0, cands={"back": [NAIL(29.4, cid="nail-b")], "front": [bump("bump-b")]})
    c_ = real(root, T["c"], ppm=30.0, cands={"back": [NAIL(29.4, cid="nail-c")]})
    m = _m(root, a, b, c_)
    front = [s for s in m["sites"] if s["face"] == "front" and abs(s["x_mm"] - 33.5) < 1.0]
    assert len(front) == 1 and front[0]["status"] == "decisive" and not front[0]["promoted"] and m["counts"]["decisive"] == 2


def test_the_card_page_says_why_the_latest_scan_has_no_number(root):
    """第 7f 輪：最近一次估不出分數時，整張卡頁面那一句用那一次自己的原因（predicted.none_text 要一路帶到 summarize）。
    沒有判的那一面講它自己的原因（9be7 背面：解析度不夠），不只說「背面沒有判」；已經寫了「看不出分數」就不再接「判不了」。"""
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR})
    b = real(root, T["b"], ppm=30.0)
    f = root / b / "result.json"
    r = json.loads(f.read_text())
    r["faces"]["back"] = {"ok": False, "located": True, "candidates": [], "error": "照片不合格：解析度不夠（20 px/mm）：拿近一點再拍一張"}
    r["caps"] = grade.caps(r["faces"])
    r["verdict"] = grade.verdict(r)
    f.write_text(json.dumps(r, ensure_ascii=False))
    cards._CACHE.pop(b, None)
    assert r["verdict"]["predicted"]["none_text"] == "背面解析度不夠（20 px/mm）"
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    c = cards.card_page("c001")
    assert "最近一次 %s 看不出分數（背面解析度不夠（20 px/mm）），沒算" % cards._hhmm(cards._id_time(b)) in c["why"], c["why"]
    real(root, T["a"], ppm=30.0, blurry=("front", "back"))                        # 一次都判不了：「看不出分數（…）」後面不再接「判不了」
    cards._CACHE.clear()
    c = cards.card_page("c001")
    assert c["why"][0] == "看不出分數（背面解析度不夠（20 px/mm））", c["why"]
    assert c["reshoot_text"] == "重拍 Sylveon：看不出分數（背面解析度不夠（20 px/mm））", c["reshoot_text"]   # 一樣不再接「判不了」（repair2）


def test_a_mark_seen_on_both_faces_is_never_folded(root):
    # 切邊上的同一個缺口正反面各看到一次（合成一處）：兩面都看到不是「只看到一次」
    a = real(root, T["a"], ppm=30.0, cands={"front": [rc("rim-f", 62.9, 40.0, 2.5, zone="edge", where="right")],
                                            "back": [rc("rim-b", 0.1, 40.0, 2.5, zone="edge", where="left")]})
    b = real(root, T["b"], ppm=30.0)
    m = _m(root, a, b)
    s = next(x for x in m["sites"] if x["zone"] == "edge" and abs(x["y_mm"] - 40.0) < 0.3)
    assert sum(1 for x in m["sites"] if x["zone"] == "edge" and abs(x["y_mm"] - 40.0) < 0.3) == 1
    assert s["seen_in"] == [a] and s["fold"] is None
    real(root, T["a"], ppm=30.0, cands={"front": [rc("rim-f", 62.9, 40.0, 2.5, zone="edge", where="right")]})   # 只有一面：收
    s = next(x for x in _m(root, a, b)["sites"] if x["zone"] == "edge" and abs(x["y_mm"] - 40.0) < 0.3)
    assert s["fold"] == "gone"


def test_fold_never_touches_a_decisive_clean_or_unseen_site(root):
    # card_merge 今天到不了（確定的只看到一次、之後看過沒有，已經降成疑似）；_fold 自己也要擋住，不靠呼叫的地方
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST()]})
    b = real(root, T["b"], ppm=30.0)
    used_ = [(sid, json.loads((root / sid / "result.json").read_text())) for sid in (a, b)]
    site = [s for s in grade._sightings(a, 0, used_[0][1]) if s["c"]["id"] == "dust"]
    order = {a: 1, b: 2}
    assert grade._fold(site, "stain", "back", used_, order, False)[0] == "gone"
    for st in ("decisive", "clean", "unseen"):
        assert grade._fold(site, st, "back", used_, order, False) is None, st


def test_the_one_scan_hint_does_not_overpromise_or_echo_the_button():
    # 審查：「灰塵和光線造成的記號會自己分出來」說太多（只有掃光看到的永遠不收，真卡第二次只收得到幾處）；也不要和旁邊的「再掃一次」鈕同一個開頭
    h = grade.HINT_ONE_SCAN
    assert not h.startswith("再掃一次") and "自己分出來" not in h and "一些" in h



# ---------------------------------------------------------------- 第 7c 輪：印刷瑕疵（出廠就有）；同一頁的「第幾次」；依據的處數和頁面一樣

DOT = lambda cid="edge-bottom-dot", x=57.5, s=6.0: rc(cid, x, 87.85, s, zone="edge", where="bottom", w_mm=0.93, h_mm=0.24, size_mm=0.96)


def test_a_print_label_in_one_scan_carries_to_every_sighting_of_the_site(root):
    a = real(root, T["a"], ppm=40.0, cands={"back": [DOT()]})
    b = real(root, T["b"], ppm=32.0, cands={"back": [DOT("edge-bottom-dot-b", 57.6, 4.8)]})
    s = _site(_m(root, a, b), 57.5, 87.85)
    assert s["status"] == "decisive" and s["promoted"]                            # 沒標：兩次都看到，升成確定的白邊
    real(root, T["a"], ppm=40.0, cands={"back": [DOT()]}, labels={"back": {"edge-bottom-dot": "print"}})
    m = _m(root, a, b)
    s = _site(m, 57.5, 87.85)
    assert s["status"] == "print" and not s["promoted"] and s["fold"] is None and s["seen_in"] == [a, b]
    assert s["kind"] == "print" and s["kind_zh"] == grade.PRINT_ZH and s["seen_as"] == "白邊／磨白"
    assert s["ids"] == {a: ["edge-bottom-dot"], b: ["edge-bottom-dot-b"]}
    assert m["counts"]["print"] == 1 and m["counts"]["decisive"] == 0 and m["counts"]["suspect"] == 0
    assert m["predicted"]["text"] == "9–10" and "10 有機會、9 有風險" in m["print_text"] and m["print_text"] in m["notes"]
    assert m["predicted"]["print_text"] == m["print_text"]
    # 另一次沒標的那一次：同一處，不是新的傷
    rb = json.loads((root / b / "result.json").read_text())
    vs = grade.scan_vs_card(m, b, rb)
    assert vs["differs"] and "你在別次標了%s：是同一處" % grade.PRINT_ZH in vs["text"] and "新" not in vs["text"]
    assert not any("新" in n for n in m["notes"])
    # 兩次都標了：一樣是一處
    real(root, T["b"], ppm=32.0, cands={"back": [DOT("edge-bottom-dot-b", 57.6, 4.8)]}, labels={"back": {"edge-bottom-dot-b": "print"}})
    m2 = _m(root, a, b)
    assert _site(m2, 57.5, 87.85)["status"] == "print" and m2["counts"]["print"] == 1 and m2["predicted"]["text"] == "9–10"


def test_damage_wins_over_print_on_the_same_site_and_print_is_never_folded(root):
    a = real(root, T["a"], ppm=40.0, cands={"back": [DOT()]}, labels={"back": {"edge-bottom-dot": "print"}})
    b = real(root, T["b"], ppm=32.0, cands={"back": [DOT("edge-bottom-dot-b", 57.6, 4.8)]}, labels={"back": {"edge-bottom-dot-b": "damage"}})
    s = _site(_m(root, a, b), 57.5, 87.85)
    assert s["status"] == "decisive" and "以「是傷」為準" in s["text"]          # 比較保守：是傷
    # 只有一次看到、之後一樣清楚的一次沒有：沒標的會收起來；標了印刷瑕疵的不收、不降
    real(root, T["a"], ppm=40.0, cands={"back": [DOT()]})
    real(root, T["b"], ppm=40.0)
    s = _site(_m(root, a, b), 57.5, 87.85)
    assert s["status"] == "suspect" and s["fold"] == "gone"
    real(root, T["a"], ppm=40.0, cands={"back": [DOT()]}, labels={"back": {"edge-bottom-dot": "print"}})
    s = _site(_m(root, a, b), 57.5, 87.85)
    assert s["status"] == "print" and s["fold"] is None and "兩次不一致" not in s["text"]
    # 第 7c 輪審查：角上的磨白是磨損，不會是印刷瑕疵：舊的標記當成沒標，照樣是確定的磨白
    real(root, T["a"], ppm=40.0, cands={"back": [FOUR[2]]}, labels={"back": {"corner-BR": "print"}})
    real(root, T["b"], ppm=40.0, cands={"back": [FOUR[2]]})
    m = _m(root, a, b)
    br = next(x for x in m["sites"] if x["key"] == "back-BR")
    assert br["status"] == "decisive" and m["counts"] == dict(m["counts"], decisive=1, print=0) and m["predicted"]["text"] == "8"


def test_scan_numbers_on_one_page_count_only_the_merged_scans(root):
    # 第 7c 輪：「3 次掃描合起來」「（共 3 次）」和「只有第 N 次看到」同一套數法：糊掉沒合進來的那一次不佔號碼，只寫時間
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST()]})
    b = real(root, T["b"], blurry=("front", "back"))
    c_ = real(root, T["c"], ppm=30.0)
    m = _m(root, a, b, c_)
    assert m["n_scans_used"] == 2
    assert _site(m, 20.0, 30.0)["fold_text"] == "只有第 1 次看到，第 2 次在同一個地方沒看到（多半是灰塵或光線）"
    blur = next(n for n in m["notes"] if "照片糊了" in n)
    assert "第" not in blur and blur.startswith("12/01 13:57 那一次")


def test_why_basis_counts_match_the_tiles(root):
    # 第 7c 輪：抽屜裡「照 PSA 文字怎麼推的」的處數和預覽頁的格子（merged.counts）一樣：收起來的不算在裡面，另外一句
    a = real(root, T["a"], ppm=30.0, cands={"back": [DUST(), DUST(40.0, 60.0, 4.0, "d2"), DENT(45.0, 20.0, 2.4, "faint")]})
    b = real(root, T["b"], ppm=30.0, cands={"back": [DUST(40.0, 60.0, 4.0, "d2b"), DENT(cid="dent-b")]})
    m = _m(root, a, b)
    c = m["counts"]
    assert c["folded"] == 2 and c["stain"] == 1 and c["suspect"] == 1             # 灰塵一顆、很淡的一個收起來；只有後來看到的壓痕留著
    basis = m["predicted"]["basis"]
    assert "%d 處疑似污漬或分不出來的小點沒有算進範圍" % c["stain"] in "\n".join(basis)
    assert not any("很弱的候選" in x for x in basis)                              # 唯一很弱的那個收起來了
    assert any(x.startswith("另有 2 處只有一次看到") for x in basis)


def test_the_card_why_lines_carry_the_print_sentence(root):
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR + [DOT()]}, labels={"back": {"edge-bottom-dot": "print"}})
    cards.overview()
    c = cards.card_page("c001")
    assert c["merged"]["print_text"] in c["why"] and c["why"][0] == "4 個角有磨白" and a


# ---------------------------------------------------------------- 第 7c 輪審查（out/build/wf7c/repair-pipeline/）

NICK = lambda x, s=9.0, cid="nick": rc(cid, x, 87.9, s, zone="edge", where="bottom", kind="edge nick", w_mm=0.4, h_mm=0.3, size_mm=0.4)


def test_a_print_label_never_swallows_a_real_nick_next_to_it(root):
    # 印刷的白點標了印刷瑕疵；之後的掃描在 0.5 mm 外看到一個 9.0 分的小缺口：缺口自己是一處、照樣是確定的，不帶印刷瑕疵的標記
    a = real(root, T["a"], ppm=40.0, cands={"back": [DOT()]}, labels={"back": {"edge-bottom-dot": "print"}})
    b = real(root, T["b"], ppm=32.0, cands={"back": [NICK(58.1)]})
    m = _m(root, a, b)
    nick = _site(m, 58.1, 87.9)
    assert nick["status"] == "decisive" and nick["kind"] == "edge nick" and nick["ids"] == {b: ["nick"]}
    dot = _site(m, 57.5, 87.85)
    assert dot["status"] == "print" and dot["ids"] == {a: ["edge-bottom-dot"]}
    assert m["counts"]["decisive"] == 1 and m["counts"]["print"] == 1 and m["predicted"]["high"] < 10
    assert "是同一處" not in grade.scan_vs_card(m, b, json.loads((root / b / "result.json").read_text()))["text"]
    # 經過中間一筆很淡的白邊連過來的（單一連結）：1.3 mm 外的缺口一樣是自己一處、確定的
    b = real(root, T["b"], ppm=32.0, cands={"back": [NICK(58.8)]})
    c_ = real(root, T["c"], ppm=30.0, cands={"back": [rc("mid", 58.2, 87.9, 2.2, zone="edge", where="bottom", w_mm=0.3, h_mm=0.3, size_mm=0.3)]})
    m = _m(root, a, b, c_)
    assert _site(m, 58.8, 87.9)["status"] == "decisive" and _site(m, 57.5, 87.85)["status"] == "print"
    assert m["counts"]["decisive"] == 1 and m["predicted"]["high"] < 10
    # 同一種、但大很多的（白邊 2 mm、9.5 分）：也不是同一個印刷的點
    b = real(root, T["b"], ppm=32.0, cands={"back": [rc("big", 58.0, 87.9, 9.5, zone="edge", where="bottom", w_mm=2.0, h_mm=0.4, size_mm=2.0)]})
    m = _m(root, a, b)
    assert _site(m, 58.0, 87.9)["status"] != "print" and _site(m, 57.5, 87.85)["status"] == "print"
    # 每一個條件自己就擋得住：只有種類不一樣、只有大很多、只有分數高很多
    for other in (NICK(58.1, 6.0),
                  rc("x", 58.1, 87.9, 6.0, zone="edge", where="bottom", w_mm=2.0, h_mm=0.3, size_mm=2.0),
                  rc("x", 58.1, 87.9, 9.5, zone="edge", where="bottom", w_mm=0.93, h_mm=0.24, size_mm=0.96)):
        b = real(root, T["b"], ppm=32.0, cands={"back": [other]})
        m = _m(root, a, b)
        assert _site(m, 58.1, 87.9)["status"] != "print" and _site(m, 57.5, 87.85)["ids"] == {a: ["edge-bottom-dot"]}, other


def test_a_print_dot_is_sized_from_the_sharpest_sighting(root):
    # 同一個點：40 px/mm 量到 1.1 mm（輕微），32 px/mm 量到 1.6 mm（糊的照片把點量大）→ 用 1.1 mm：10 有機會
    dot = lambda cid, x, w, s: rc(cid, x, 87.85, s, zone="edge", where="bottom", w_mm=w, h_mm=0.24, size_mm=w)
    a = real(root, T["a"], ppm=40.0, cands={"back": [dot("da", 57.5, 1.1, 6.0)]}, labels={"back": {"da": "print"}})
    b = real(root, T["b"], ppm=32.0, cands={"back": [dot("db", 57.6, 1.6, 4.8)]}, labels={"back": {"db": "print"}})
    assert _m(root, a, b)["predicted"]["text"] == "9–10" and _m(root, b, a)["predicted"]["text"] == "9–10"
    real(root, T["a"], ppm=40.0, cands={"back": [dot("da", 57.5, 1.1, 6.0)]})          # 只在糊的那一次標：清楚的那一次帶過去，一樣用它量的
    m = _m(root, a, b)
    assert _site(m, 57.5, 87.85)["status"] == "print" and m["predicted"]["text"] == "9–10"


def test_a_print_label_on_a_corner_is_ignored_and_counted_as_wear(root):
    # 角上的磨白是磨損，不會是印刷瑕疵（scan.label 不收）；結果裡已經有的舊標記當成沒標
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR}, labels={"back": {"corner-BR": "print", "corner-TL": "print"}})
    m = _m(root, a)
    assert m["counts"]["decisive"] == 4 and m["counts"]["print"] == 0 and m["print_text"] is None and m["predicted"]["text"] == "6"
    # 太淡的角（分數不到 3）標成印刷瑕疵：照樣算成太淡的角，章的下限往下拉
    faint = [rc("corner-BR", 62.0, 87.0, 2.5, where="BR")]
    plain = real(root, T["b"], ppm=40.0, cands={"back": faint})
    lowered = json.loads((root / plain / "result.json").read_text())["verdict"]["predicted"]["low"]
    real(root, T["b"], ppm=40.0, cands={"back": faint}, labels={"back": {"corner-BR": "print"}})
    v = json.loads((root / plain / "result.json").read_text())["verdict"]
    assert v["predicted"]["low"] == lowered < 10 and not v["prints"]


def test_the_card_print_sentence_follows_the_card_range(root):
    # 四個角磨白（6）加一處標了印刷瑕疵的白點：整張卡的那一句不說「10 有機會」
    a = real(root, T["a"], ppm=40.0, cands={"back": FOUR + [DOT()]}, labels={"back": {"edge-bottom-dot": "print"}})
    m = _m(root, a)
    assert m["predicted"]["text"] == "6" and "10 有機會" not in m["print_text"] and "不會再往下拉" in m["print_text"]
    assert m["print_text"] in m["notes"]


def test_cut_edge_rule_needs_two_scans_a_rim_kind_photo_and_the_outline(root):
    # 切邊的例外（_rim_twice）每一個條件各自擋得住：
    m, s = _rim_card(root, [], [_rim77(3.6, 77.3)])                                     # 只有一次看到
    assert s["status"] == "suspect" and not s["promoted"]
    dent = lambda sc, y=77.0, cid="edge-right-77": dict(_rim77(sc, y, cid=cid), kind="pressure mark / dent")
    m, s = _rim_card(root, [dent(2.1)], [dent(3.6, 77.3)])                              # 不是白邊／小缺口
    assert s["status"] == "suspect" and not s["promoted"]
    border = lambda sc, y=77.0: dict(_rim77(sc, y), zone="border")
    m, s = _rim_card(root, [border(2.1)], [border(3.6, 77.3)])                          # 不在切邊上
    assert s["status"] == "suspect" and not s["promoted"]
    m, s = _rim_card(root, [dict(_rim77(2.1), source="sweep")], [_rim77(3.6, 77.3)])    # 很淡的那次只有掃光看到
    assert s["status"] == "suspect" and not s["promoted"]
    m, s = _rim_card(root, [_rim77(2.1, depth=(0.05, 0.3))], [_rim77(3.6, 77.3)])        # 很淡的那次從輪廓裡面 0.05 mm 開始
    assert s["status"] == "suspect" and not s["promoted"]


def test_cut_edge_rule_checks_glare_on_each_sightings_own_face_in_any_order(root):
    # 正面看到很淡的（左右翻過來是背面右邊 77 mm）、背面看到清楚的；背面有一次在 2 mm 內有反光 → 不管先後都不升
    F = lambda: rc("f77", -0.2, 77.0, 2.1, zone="edge", where="left", depth_mm=[-0.1, 0.1], w_mm=0.6, h_mm=0.25)
    B = lambda: rc("b77", 63.2, 77.3, 3.6, zone="edge", where="right", depth_mm=[-0.09, 0.13], w_mm=0.6, h_mm=0.25)
    for ga, gb in ((None, {"back": _glare_at(62.0, 79.0)}), ({"back": _glare_at(62.0, 79.0)}, None)):
        a = real(root, T["a"], ppm=40.0, cands={"front": [F()]}, grid=ga)
        b = real(root, T["b"], ppm=32.0, cands={"back": [B()]}, grid=gb)
        for order in ((a, b), (b, a)):
            s = next(x for x in _m(root, *order)["sites"] if x["zone"] == "edge")
            assert s["status"] == "suspect" and not s["promoted"], (ga, order)
    a = real(root, T["a"], ppm=40.0, cands={"front": [F()]})                            # 沒有反光：兩種先後都升
    b = real(root, T["b"], ppm=32.0, cands={"back": [B()]})
    assert all(next(x for x in _m(root, *o)["sites"] if x["zone"] == "edge")["promoted"] for o in ((a, b), (b, a)))


def test_card_why_gives_each_promoted_site_its_own_reason(root):
    # 兩處升成確定的、理由不一樣（兩次都清楚的壓痕；切邊一次清楚一次淡）：各寫各的
    m, s = _rim_card(root, [_rim77(2.1, depth=(-0.27, 0.01)), DENT()], [_rim77(3.6, 77.3), DENT(30.2, 50.1, cid="dent-b")])
    assert s["promoted"] and _site(m, 30.0, 50.0)["promoted"]
    why = cards.card_page("c001")["why"]
    rim_line = next(x for x in why if "右邊" in x and "算確定的" in x)
    dent_line = next(x for x in why if "壓痕" in x and "算確定的" in x)
    assert rim_line != dent_line and "切邊同一個位置" in rim_line and "2 次掃描都在同一個位置看到" in dent_line
    assert "切邊" not in dent_line


def test_card_why_says_the_other_side_of_a_dent_after_the_reason_in_one_sentence(root):
    # 第 7e 輪第三次修 R-3(b)：以前是「…：2 次掃描都在同一個位置看到；背面這個壓痕在正面同一個位置也看得到（2 次掃描）：是同一處，不另外算，算確定的」，
    # 兩個冒號串在一起，「不另外算，算確定的」讀起來像在講同一件事。改成先講理由、算確定的，再接另一面那一句
    patch = lambda cid: rc(cid, 33.5, 1.5, 6.0, cls="stain", zone="border", where="top", kind="discoloured area", w_mm=7.0, h_mm=1.8)
    a = real(root, T["a"], ppm=40.0, cands={"back": [NAIL(29.4, cid="n1")], "front": [patch("f1")]})
    b = real(root, T["b"], ppm=32.0, cands={"back": [NAIL(29.5, cid="n2")], "front": [patch("f2")]})
    cards.overview()
    if b not in cards.card_page("c001")["scans"]:
        cards.assign(b, {"card": "c001"})
    page = cards.card_page("c001")
    assert _site(page["merged"], 29.4, 1.5)["promoted"]
    line = next(x for x in page["why"] if "壓痕" in x and "算確定的" in x)
    assert line.count("：") == 1 and line.endswith("2 次掃描都在同一個位置看到，算確定的；正面同一個位置也看得到（2 次掃描），是同一處，不另外算"), line
    # 第 7f 輪：這一次和整張卡比的那一句也一樣：數字前有空格，先講理由、算確定的，再接另一面那一句（以前是「但2 次…看到；正面…」懸在後面）
    vs = grade.scan_vs_card(page["merged"], b, json.loads((root / b / "result.json").read_text()))
    assert vs["differs"], vs
    assert ("背面上邊（左起 29 mm）的壓痕或凹痕這次只是疑似，但 2 次掃描都在同一個位置看到，算確定的，"
            "正面同一個位置也看得到（2 次掃描），是同一處，不另外算") in vs["text"], vs["text"]


def test_a_little_white_that_was_not_listed_does_not_make_a_zone_checked():
    # 第 7d 輪：c886 背面右下角（超廣角、淺色桌面）need_de 31.4，只量到 0.2 mm 沒列成候選的白：以前因為 whitened_mm > 0 算成「檢查過」。
    # 看不出淡的磨白就是沒看清楚；那裡真的列出傷痕時才不用再說
    from tcg_grader import grade
    z = lambda need, wh: {"need_de": need, "whitened_mm": wh, "judged_fraction": 1.0, "outer_unjudged_fraction": 0.0}
    face = lambda cands: {"px_per_mm": 38.0, "candidates": cands,
                          "zones": {"corners": {"TL": z(6.0, 0.0), "TR": z(6.0, 1.2), "BR": z(31.4, 0.2), "BL": z(31.4, 0.0)},
                                    "edges": {s: z(6.0, 0.0) for s in grade.SIDES}}}
    got = [(u["where"], u["why"]) for u in grade.unchecked(face([]))]
    assert got == [("BR", "faint"), ("BL", "faint")]
    listed = [rc("BR-w", 61.9, 86.5, 4.0, where="BR")]
    assert [(u["where"], u["why"]) for u in grade.unchecked(face(listed))] == [("BL", "faint")]
    stain = [rc("BR-s", 61.9, 86.5, 4.0, cls="stain", where="BR")]                     # 污漬不算找到傷
    assert [(u["where"], u["why"]) for u in grade.unchecked(face(stain))] == [("BR", "faint"), ("BL", "faint")]


# ---------------------------------------------------------------- 第 7d 輪：你自己判的角、評級盒只看一次的記號、缺口不說成磨白、printable

def test_a_corner_you_saw_whitening_on_counts_on_its_physical_corner_and_is_never_demoted(root):
    a = real(root, T["a"], ppm=22.0, glare=[("back", "TL")], labels={"back": {"corner:TL": "damage"}})
    b = real(root, T["b"], ppm=40.0)                                                    # 後來更清楚、程式看過那個角沒有：照樣是你說的
    m = _m(root, a, b)
    s = next(x for x in m["sites"] if x["key"] == "back-TL")
    assert s["status"] == "decisive" and s["text"].startswith("你確認是傷") and s["ids"] == {a: ["corner:TL"]}
    assert m["counts"]["decisive"] == 1
    c = real(root, T["c"], ppm=30.0, glare=[("front", "TR")], labels={"front": {"corner:TR": "damage"}})   # 正面右上 = 背面左上
    m = _m(root, a, b, c)
    assert m["counts"]["decisive"] == 1 and m["predicted"]["text"] == _m(root, a, b)["predicted"]["text"]


def test_a_corner_you_saw_clean_counts_as_checked_but_never_hides_whitening_seen_elsewhere(root):
    a = real(root, T["a"], ppm=22.0, cands={"back": [FOUR[2]]}, glare=[("back", "TL")])
    b = real(root, T["b"], ppm=40.0, glare=[("back", "TL"), ("back", "BR")], labels={"back": {"corner:TL": "not", "corner:BR": "not"}})
    m = _m(root, a, b)
    tl = next(x for x in m["sites"] if x["key"] == "back-TL")
    assert tl["status"] == "clean" and tl["owner_not_in"] == [b] and tl["text"] == "你看過放大圖，說沒有白邊"
    br = next(x for x in m["sites"] if x["key"] == "back-BR")
    assert br["status"] == "decisive" and b in br["unseen_in"] and br["not_seen_in"] == []     # 你的「沒有」不蓋過別次找到的磨白
    assert not any("背面左上角" in x for x in m["predicted"]["basis"] if "當成也可能磨白" in x)
    # 第 7e 輪第三次修 R-3(c)：這一次和整張卡比的那一句，照實講你這次的回答（以前只說「這次沒看清楚」，好像你沒按過）
    vs = grade.scan_vs_card(m, b, json.loads((root / b / "result.json").read_text()))["text"]
    assert "背面右下角的白邊／磨白這次程式沒看清楚，你看放大圖說沒有；別次看得很清楚，整張卡照算" in vs and "右下角的白邊／磨白這次沒看清楚" not in vs, vs
    # 程式那一次沒看清楚、還沒判的角：整張卡告訴網頁哪幾次可以讓你自己判
    only_a = next(x for x in _m(root, a)["sites"] if x["key"] == "back-TL")
    assert only_a["status"] == "unseen" and only_a["askable_in"] == [a] and "按「有白邊」或「沒有」" in only_a["text"]


def test_slab_marks_seen_once_are_left_out_when_the_face_has_two_scans(root):
    lab = dict(SLAB10, cert="123456789")
    ref = lambda cid, x, y: rc(cid, x, y, 4.0, cls="slab_ref", zone="surface", where="surface", kind="white speck", class_was="stain")
    a = real(root, T["m"], slab=lab, name="Team Rocket's Mimikyu", cands={"back": [ref("a1", 20.0, 30.0), ref("a2", 40.0, 60.0)]})
    b = real(root, "20261202-133320-0f07", slab=lab, name="Team Rocket's Mimikyu", cands={"back": [ref("b2", 40.3, 60.2), ref("b3", 10.0, 70.0)]})
    m = _m(root, a, b)
    marks = [s for s in m["sites"] if s["status"] == "suspect"]
    assert [(round(s["x_mm"]), round(s["y_mm"])) for s in marks] == [(40, 60)] and m["slab_once"] == 2
    assert grade.SLAB_ONCE_TEXT % 2 in m["notes"] and m["counts"]["suspect"] == 1
    one = _m(root, a)                                                                   # 只有一次：照舊全部列出來
    assert len([s for s in one["sites"] if s["status"] == "suspect"]) == 2 and one["slab_once"] == 0
    own = json.loads((root / b / "result.json").read_text())["verdict"]["predicted"]
    assert m["predicted"]["text"] == own["text"]                                       # 分數照舊是最近一次自己的估計（只供參考的記號不影響）


def test_the_card_why_says_nick_for_a_corner_nick(root):
    nick = rc("corner-BL-nick", 1.0, 87.0, 6.0, where="BL", kind="edge nick", w_mm=0.4, h_mm=0.3, size_mm=0.5)
    real(root, T["u1"], cands={"back": [nick]}, name="Umbreon ex")
    cards.overview()
    c = cards.card_page("c001")
    assert c["why"][0] == "1 個角有小缺口"
    real(root, T["u2"], cands={"back": [nick, FOUR[0]]}, name="Umbreon ex")
    assert grade.card_merge([(T["u2"], json.loads((root / T["u2"] / "result.json").read_text()))])["counts"]["decisive"] == 2
    lines = cards._merged_why(_m(root, T["u2"]), {"n_scans": 1})
    assert lines[0] == "1 個角有磨白、1 個角有小缺口"


def test_every_merged_site_says_whether_it_can_be_a_printing_flaw(root):
    a = real(root, T["a"], ppm=40.0, cands={"back": [DOT(), FOUR[0], NAIL()]})
    m = _m(root, a)
    got = {s["key"]: s["printable"] for s in m["sites"]}
    assert got[_site(m, 57.5, 87.85)["key"]] is True and got["back-TL"] is False and got[_site(m, 35.0, 1.5)["key"]] is False
    assert all(s["printable"] is False for s in m["sites"] if s["status"] in ("clean", "unseen"))


def test_scan_corner_tiles_follow_your_corner_labels(root):
    sid = real(root, T["a"], glare=[("back", "TL"), ("back", "TR")], labels={"back": {"corner:TL": "not", "corner:TR": "damage"}})
    corners = cards.summarize(sid, json.loads((root / sid / "result.json").read_text()))["corners"]["back"]
    assert corners["TL"] == {"k": "ok", "by": "owner"} and corners["TR"]["k"] == "dmg"


def test_http_corner_label_needs_a_corner_the_tool_did_not_judge(http, root):
    sid = real(root, T["a"], glare=[("back", "TL")])
    code, r = call(http, "/api/scan/%s/label" % sid, {"face": "back", "id": "corner:TR", "value": "not"})
    assert code == 400 and "已經判過" in r["error"]
    code, r = call(http, "/api/scan/%s/label" % sid, {"face": "back", "id": "corner:TL", "value": "not"})
    assert code == 200 and r["result"]["labels"]["back"] == {"corner:TL": "not"}
    assert r["result"]["verdict"]["unchecked"]["back"] == []
    assert call(http, "/api/scan/%s/label" % sid, {"face": "back", "id": "corner:TL", "value": None})[0] == 200


def test_an_edge_spot_missed_this_time_is_not_blamed_on_the_edge_zone_reason(root):
    # c886 背面右邊 y 77：那一條邊大半在反光裡，可是那一處不一定在反光裡；只有角才照這次自己沒判的原因講
    a = real(root, T["a"], ppm=40.0, cands={"back": [rc("e1", 62.9, 77.3, 9.0, zone="edge", where="right")]}, labels={"back": {"e1": "damage"}})
    b = real(root, T["b"], ppm=22.0, edges={("back", "right"): {"judged_fraction": 0.0}})
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    text = cards.scan_place(b)["card_merge"]["text"]
    assert "背面右邊" in text and "被反光或閃膜擋住" not in text, text


# ---------------------------------------------------------------- 第 7e 輪：只看到一次的小白點、隔著評級盒「兩次都看到」要真的是同一個

SPECK = lambda x=61.0, y=20.0, cid="speck", **k: rc(cid, x, y, 3.0, cls="unsure", zone="border", where="right", kind="white speck",
                                                   **dict(dict(small_speck=True, speck_mm=0.4, speck_isolated=True, w_mm=0.4, h_mm=0.4, size_mm=0.4), **k))


def test_a_dust_like_speck_seen_once_is_folded_and_one_seen_twice_stays(root):
    a = real(root, T["a"], ppm=30.0, cands={"back": [SPECK(), SPECK(30.0, 60.0, "big", speck_isolated=False)]})
    one = _m(root, a)                                                                  # 只有一次掃描：小白點收起來，擠在一起的不收
    s = _site(one, 61.0, 20.0)
    assert s["status"] == "stain" and s["fold"] == "dust" and s["fold_text"].startswith("只在這次看到的小點：多半是灰塵")
    assert _site(one, 30.0, 60.0)["fold"] is None
    assert one["counts"]["stain"] == 1 and one["counts"]["folded"] == 1 and one["counts"]["dust"] == 1
    assert any("1 個像灰塵的小點先收起來" in x for x in one["predicted"]["basis"])
    # 第二次在同一個地方有反光（沒看清楚）：照舊收，原因講別次沒在這裡看清楚
    g = [row[:] for row in GRID]
    g[20][61] = 1
    b = real(root, T["b"], ppm=30.0, grid={"back": g})
    s = _site(_m(root, a, b), 61.0, 20.0)
    assert s["fold"] == "dust" and s["fold_text"].startswith("只有第 1 次看到的小點，別次沒有在這裡看清楚")
    # 第二次看清楚了、什麼都沒有：照舊是「之後沒看到」
    real(root, T["b"], ppm=30.0)
    assert _site(_m(root, a, b), 61.0, 20.0)["fold"] == "gone"
    # 兩次都在同一個位置看到：在卡上，列出來（污漬或分不出來）
    real(root, T["b"], ppm=30.0, cands={"back": [SPECK(61.1, 20.1, "speck-b")]})
    m = _m(root, a, b)
    s = _site(m, 61.0, 20.0)
    assert s["status"] == "stain" and s["fold"] is None and s["seen_in"] == [a, b] and m["counts"]["dust"] == 0
    # 你標過的不收
    real(root, T["b"], ppm=30.0, grid={"back": g})
    real(root, T["a"], ppm=30.0, cands={"back": [SPECK()]}, labels={"back": {"speck": "damage"}})
    assert _site(_m(root, a, b), 61.0, 20.0)["fold"] is None


def test_a_mark_on_the_other_side_of_a_sure_dent_is_the_same_place(root):
    # 第 7e 輪 P-1：Sylveon 背面上邊 29.4 mm 的指甲壓痕，翻到正面是 33.6 mm；927c、d880、c886 正面上邊同一個位置都有一塊「變色的一片」
    # （燈的位置每次不一樣，那一塊不跟著燈走）：是同一個壓痕從正面看，不另外算疑似污漬
    nail = NAIL(29.4, cid="nail")
    front = lambda cid, x=33.5: rc(cid, x, 1.5, 6.0, cls="stain", zone="border", where="top", kind="discoloured area", w_mm=7.0, h_mm=1.8)
    line = rc("line", 28.8, 1.8, 6.8, cls="unsure", zone="border", where="top", kind="pressure mark / line", w_mm=1.2, h_mm=0.6)
    a = real(root, T["a"], cands={"back": [nail], "front": [front("f1"), front("far", 10.0)]}, labels={"back": {"nail": "damage"}})
    b = real(root, T["b"], cands={"back": [dict(nail, id="nail2"), line], "front": [front("f2", 33.2)]}, labels={"back": {"nail2": "damage"}})
    m = _m(root, a, b)
    dent = _site(m, 29.4, 1.5)
    assert dent["status"] == "decisive" and dent["text"].endswith("；正面同一個位置也看得到（2 次掃描），是同一處，不另外算")
    assert {(w["face"], w["x_mm"]) for w in dent["with"]} == {("front", 33.5), ("back", 28.8)}
    assert not [s for s in m["sites"] if s["face"] == "front" and abs(s["x_mm"] - 33.5) < 1.0]   # 不另外列（收起來的也不列）
    assert not [s for s in m["sites"] if s["face"] == "back" and abs(s["x_mm"] - 28.8) < 0.2]   # 同一面、在確定的壓痕外框裡（第 7e 輪 L-2）
    assert _site(m, 10.0, 1.5)["status"] == "stain"                                          # 別的地方照樣列
    assert "line" in dent["ids"][b]
    # repair4 的獨立檢查：是傷／不是只標這一處自己的記號（label_ids）。併進來的那一筆不跟著標：跟著標「是傷」的話它自己又變成一處確定的傷，同一個壓痕算兩次
    assert dent["label_ids"] == {a: ["nail"], b: ["nail2"]}
    # 反過來：正面確定的壓痕、背面同一個位置的污漬；不是壓痕（角的磨白）的另一面不併；你標過的不併
    real(root, T["a"], cands={"front": [dict(nail, x_mm=33.6)], "back": [front("b1", 29.4)]}, labels={"front": {"nail": "damage"}})
    m = _m(root, a)
    assert not [s for s in m["sites"] if s["face"] == "back" and s["status"] == "stain"] and m["counts"]["stain"] == 0
    real(root, T["a"], cands={"back": [nail], "front": [front("f1")]}, labels={"back": {"nail": "damage"}, "front": {"f1": "damage"}})
    assert _site(_m(root, a), 33.5, 1.5)["status"] == "decisive"


def test_a_lifted_bump_on_the_other_side_of_a_sure_dent_is_still_the_same_place(root):
    """第 7f 輪：正面那一塊（背面指甲壓痕凸出來的樣子）兩次看到、升成確定的（其中一次只是掃光分不出來），還是同一個壓痕：
    併進背面那一處，不另外算一處。兩面都只是升上來、看到的次數一樣：併進分數高的那一面；分數也一樣：不互相併掉。"""
    bump = lambda cid: rc(cid, 33.5, 1.5, 5.0, zone="border", where="top", kind="pressure mark / dent", source="sweep", w_mm=3.0)
    a = _doubt(root, T["a"], ppm=30.0, cands={"back": [NAIL(29.4, cid="nail-a")], "front": [bump("bump-a")]})
    b = _doubt(root, T["b"], ppm=30.0, cands={"back": [NAIL(29.4, cid="nail-b")], "front": [dict(bump("bump-b"), **{"class": "unsure", "relief_check": DOUBT})]})
    c_ = _doubt(root, T["c"], ppm=30.0, cands={"back": [NAIL(29.4, cid="nail-c")]})
    m = _m(root, a, b, c_)
    dent = _site(m, 29.4, 1.5)
    assert dent["status"] == "decisive" and dent["seen_in"] == [a, b, c_] and "正面同一個位置也看得到（2 次掃描）" in dent["text"]
    assert not [s for s in m["sites"] if s["face"] == "front" and abs(s["x_mm"] - 33.5) < 1.0]
    assert m["counts"]["decisive"] == 1
    m = _m(root, a, b)                                                             # 兩面都只是兩次看到、升上來的：併進分數高的背面（6.0 > 5.0）
    assert _site(m, 29.4, 1.5)["status"] == "decisive" and m["counts"]["decisive"] == 1
    assert not [s for s in m["sites"] if s["face"] == "front" and abs(s["x_mm"] - 33.5) < 1.0]
    real(root, T["a"], ppm=30.0, cands={"back": [NAIL(29.4, cid="nail-a")], "front": [dict(bump("bump-a"), score=6.0)]})
    real(root, T["b"], ppm=30.0, cands={"back": [NAIL(29.4, cid="nail-b")], "front": [dict(bump("bump-b"), score=6.0)]})
    m = _m(root, a, b)                                                             # 分數也一樣：各自留著，不會兩處一起不見
    assert m["counts"]["decisive"] == 2


def _hidden(m, face, x, y):
    """另一面那一處被併進確定的壓痕了（清單裡沒有它，確定的那一處的 with 有它）。"""
    gone = not [s for s in m["sites"] if s["face"] == face and abs(s["x_mm"] - x) < 0.3 and abs(s["y_mm"] - y) < 0.3]
    return gone and any(w["face"] == face and abs(w["x_mm"] - x) < 0.3 for s in m["sites"] for w in s.get("with", []))


def test_the_other_side_of_a_dent_takes_only_what_a_bump_looks_like_and_only_on_the_dent(root):
    # 第 7e 輪第三次修 R-1：另一面只併壓痕背後凸起來的樣子（BULGE_KINDS），而且翻過來的中心要在壓痕自己的外框裡（加 PAIR_TOL_MM）
    # (1) 背面確定的一條 14 mm 長的「壓痕或線」；正面翻過來在線上的是白點（兩次都看到）：是另一種東西，照列
    line = rc("line", 30.0, 40.0, 7.0, zone="surface", where="surface", kind="pressure mark / line", w_mm=14.0, h_mm=0.5)
    speck = rc("fs", 63 - 24.0, 40.1, 4.0, cls="unsure", zone="surface", where="surface", kind="white speck", w_mm=0.4, h_mm=0.4)
    a = real(root, T["a"], cands={"back": [line], "front": [speck]}, labels={"back": {"line": "damage"}})
    b = real(root, T["b"], cands={"back": [dict(line, id="line2")], "front": [dict(speck, id="fs2")]}, labels={"back": {"line2": "damage"}})
    m = _m(root, a, b)
    assert _site(m, 39.0, 40.1)["status"] == "stain" and m["counts"]["stain"] == 1 and not _site(m, 30.0, 40.0).get("with")
    assert "正面同一個位置也看得到" not in _site(m, 30.0, 40.0)["text"]
    # 同一條線上翻過來的是一塊變色（凸起來的樣子）：併；在線的尾端再往外 1 mm（超過 PAIR_TOL_MM）：照列
    patch = lambda cid, x: rc(cid, x, 40.0, 5.0, cls="stain", zone="surface", where="surface", kind="discoloured area", w_mm=2.0, h_mm=1.5)
    real(root, T["a"], cands={"back": [line], "front": [patch("p", 63 - 24.0), patch("q", 63 - 38.0)]}, labels={"back": {"line": "damage"}})
    m = _m(root, a)
    assert _hidden(m, "front", 39.0, 40.0) and _site(m, 25.0, 40.0)["status"] == "stain"
    # (2) 背面上邊確定的掃光壓痕；正面上邊切邊翻過來同一個位置的磨白疑似：是另一種傷，照列成疑似
    wf = rc("wf", 43.0, 0.9, 4.0, cls="damage", zone="edge", where="top", kind="whitening", w_mm=1.0, h_mm=1.0)
    a = real(root, T["a"], cands={"back": [NAIL(20.0, cid="nail")], "front": [wf]}, labels={"back": {"nail": "damage"}})
    m = _m(root, a)
    assert _site(m, 43.0, 0.9)["status"] == "suspect" and m["counts"]["suspect"] == 1 and not _site(m, 20.0, 1.5).get("with")
    # (3) 只有 35 mm 那段是確定的；正面 12 mm 長的一塊，中心翻過來在 29.5 mm（另一段壓痕的背面），外框碰得到 35 mm 那段：不併進 35 mm
    big = rc("big", 33.5, 1.5, 6.0, cls="stain", zone="border", where="top", kind="discoloured area", w_mm=12.1, h_mm=1.9)
    real(root, T["a"], cands={"back": [NAIL(35.0, cid="nail")], "front": [big]}, labels={"back": {"nail": "damage"}})
    m = _m(root, a)
    assert _site(m, 33.5, 1.5)["status"] == "stain" and not _site(m, 35.0, 1.5).get("with")


def test_a_bump_between_two_dent_segments_goes_to_the_nearer_one(root):
    # 第 7e 輪第三次修 R-1（N3）：兩段壓痕（29.4、35.0 mm，各 5 mm 長，外框加 PAIR_TOL_MM 疊在一起），翻過來落在兩段都碰得到的地方：併進中心近的那一段
    seg = lambda cid, x: rc(cid, x, 1.5, 6.0, zone="border", where="top", kind="pressure mark / dent", source="sweep", w_mm=5.0)
    for mirror, host in ((32.0, 29.4), (32.4, 35.0)):
        bump = rc("bump", 63 - mirror, 1.5, 4.0, cls="unsure", zone="border", where="top", kind="stain / dent", w_mm=1.0, h_mm=0.8)
        a = real(root, T["a"], cands={"back": [seg("s1", 29.4), seg("s2", 35.0)], "front": [bump]}, labels={"back": {"s1": "damage", "s2": "damage"}})
        m = _m(root, a)
        withs = {round(s["x_mm"], 1): [w["key"] for w in s.get("with", [])] for s in m["sites"] if s["status"] == "decisive"}
        assert len(withs[host]) == 1 and not [k for x, ks in withs.items() if x != host for k in ks], (mirror, withs)


def test_a_large_patch_counts_as_looked_where_most_of_it_could_be_seen():
    # 第 7e 輪 P-1（927c 背面 11.5, 16.6 那一片 6 × 7.75 mm 的變色）：反光格子問的是「0.3 mm 的白點看不看得出來」。
    # 一大片只因為中心那一格看不出小點，就當成更清楚的那一次沒看過，是問錯問題；外框裡一半以上判不了才算沒看過。細線、小點照舊看中心
    patch = {"x_mm": 11.5, "y_mm": 16.6, "w_mm": 6.0, "h_mm": 7.75, "zone": "surface", "where": "surface", "kind": "discoloured area"}
    grid = np.zeros((88, 63), np.uint8)
    grid[16, 11] = 1                                                                  # 只有中心那一格
    d = {"ok": True, "damage_checked": True, "px_per_mm": 40.0, "zones": {"glare_grid": grid.tolist()}}
    site = [{"c": patch}]
    assert grade._in_glare(d, patch) and grade._spot_checked({"faces": {"back": d}}, "back", site, 30.0, False)
    assert not grade._glare_near(d, patch)                                            # 「附近有反光格」也一樣看外框（_fold 的 looked）
    grid[13:21, 8:15] = 1                                                             # 外框裡一大半判不了
    d["zones"]["glare_grid"] = grid.tolist()
    assert not grade._spot_checked({"faces": {"back": d}}, "back", site, 30.0, False) and grade._glare_near(d, patch)
    # 第 7e 輪第三次修 R-3（N5）：「一半」這條線只有一個量過的例子：927c 那一片外框裡 49% 判不了（算看過）。外框蓋到 7 × 9 = 63 格：
    # 31 格（49%）算看過、32 格（51%）不算
    for n, looked in ((31, True), (32, False)):
        grid[:] = 0
        grid.reshape(-1)[[y * 63 + x for y in range(12, 21) for x in range(8, 15)][:n]] = 1
        d["zones"]["glare_grid"] = grid.tolist()
        assert grade._spot_checked({"faces": {"back": d}}, "back", site, 30.0, False) == looked, n
    speck = dict(patch, w_mm=0.4, h_mm=0.4, kind="white speck")
    grid[:] = 0
    grid[16, 11] = 1
    d["zones"]["glare_grid"] = grid.tolist()
    assert not grade._spot_checked({"faces": {"back": d}}, "back", [{"c": speck}], 30.0, False) and grade._glare_near(d, speck)


def test_a_site_you_labelled_is_never_folded(root):
    # 第 7e 輪 G7：收起來（灰塵、白霧）只給沒人標過的。隔著評級盒的每一處都只是「只供參考」（你按「是傷」也不會變成確定的），
    # 這時候標記是唯一擋住收起來的東西：你按過的照樣列在清單上
    lab = dict(SLAB10, cert="123456789")
    sp = dict(SPECK(), **{"class": "slab_ref", "class_was": "unsure"})
    a = real(root, T["m"], slab=lab, name="Team Rocket's Mimikyu", cands={"back": [sp]})
    assert _site(_m(root, a), 61.0, 20.0)["fold"] == "dust"
    for value in ("damage", "print"):
        real(root, T["m"], slab=lab, name="Team Rocket's Mimikyu", cands={"back": [sp]}, labels={"back": {"speck": value}})
        s = _site(_m(root, a), 61.0, 20.0)
        assert s["fold"] is None and s["status"] == "suspect", (value, s["fold"], s["status"])


def test_a_stain_seen_every_time_inside_the_border_glare_band_is_folded(root):
    # 927c / d880 / c886 背面左右邊框：以前整片遮掉的白霧反光，現在看得到裡面的「污漬或小凹點」，每一次都在那一片裡：分不出是不是反光
    veil = lambda cid, x, y, **k: rc(cid, x, y, 4.2, cls="unsure", zone="border", where="left", kind="stain / dent", **dict(dict(in_band_veil=True), **k))
    a = real(root, T["a"], ppm=30.0, cands={"back": [veil("v", 0.5, 30.5), veil("u", 1.3, 61.5)]})
    b = real(root, T["b"], ppm=30.0, cands={"back": [veil("v2", 0.5, 31.3), veil("u2", 1.3, 61.6, in_band_veil=False)]})   # 反光的亮點：位置對不上
    m = _m(root, a, b)
    s = _site(m, 0.5, 30.5)
    assert s["status"] == "stain" and s["fold"] == "veil" and s["fold_text"].startswith("看到 2 次，每一次都在邊框反光的那一片裡")
    assert any(x.startswith("另有 1 處每一次都在邊框反光的那一片裡") for x in m["predicted"]["basis"])
    assert not any("只有一次看到、別次看清楚卻沒有" in x for x in m["predicted"]["basis"])   # 收起來的原因各講各的（第 7e 輪審查）
    assert _site(m, 1.3, 61.5)["fold"] is None                                         # 有一次不在反光裡也看到：列出來
    assert m["counts"]["dust"] == 0 and m["counts"]["stain"] == 1
    assert _site(_m(root, a), 0.5, 30.5)["fold"] is None                               # 只有一次掃描：照舊列出來（和那一張的判定一樣）
    # 第 7e 輪審查（fold_attack A2）：兩次在同一個位置、一樣大，每次都在白霧裡：是卡上的東西，照列（反光不會每次照出同一個點）
    real(root, T["b"], ppm=30.0, cands={"back": [veil("v2", 0.45, 30.4)]})
    s = _site(_m(root, a, b), 0.5, 30.5)
    assert s["status"] == "stain" and s["fold"] is None and s["seen_in"] == [a, b]
    real(root, T["b"], ppm=30.0, cands={"back": [veil("v2", 0.5, 31.3), veil("u2", 1.3, 61.6, in_band_veil=False)]})
    real(root, T["a"], ppm=30.0, cands={"back": [veil("v", 0.5, 30.5)]}, labels={"back": {"v": "damage"}})
    s = _site(_m(root, a, b), 0.5, 30.5)
    assert s["status"] == "decisive" and s["fold"] is None                            # 你標過的不收
    # 第 7e 輪 L-3：每一次那裡都是印刷紋理太粗（damage 的 veil_texture）：照實講，不叫人換角度；有一次是太亮的反光就照舊
    real(root, T["a"], ppm=30.0, cands={"back": [veil("v", 0.5, 30.5, veil_texture=True)]})
    real(root, T["b"], ppm=30.0, cands={"back": [veil("v2", 0.5, 31.3, veil_texture=True)]})
    s = _site(_m(root, a, b), 0.5, 30.5)
    assert s["fold"] == "veil" and s["fold_text"] == grade.VEIL_PRINT_TEXT % 2 and "換個角度再掃" not in s["fold_text"]
    real(root, T["b"], ppm=30.0, cands={"back": [veil("v2", 0.5, 31.3)]})
    assert _site(_m(root, a, b), 0.5, 30.5)["fold_text"] == grade.VEIL_TEXT % 2


def test_sparkle_in_the_border_veil_is_not_a_repeat_by_position_alone(root):
    # 第 7e 輪第三次修 R-2：邊框白霧裡的閃亮顆粒很密，兩次掃描在 0.7 mm 內幾乎都各有一顆亮的。
    # (1) Sylveon 背面右邊 61.9, 30.4（放大看只有顆粒）：461a 一段 1.4 mm 的細線、927c 一個 0.5 mm 的白點、c886 一片 1.6 mm 的「污漬或凹點」，
    #     每一筆都在白霧裡；細線和白點中心差 0.54 mm、大小差 2.9 倍，以前算「同一個記號兩次」照列。不同種：收起來
    veil = lambda cid, x, y, kind, w, h, s=4.0: rc(cid, x, y, s, cls="unsure", zone="border", where="right", kind=kind, w_mm=w, h_mm=h,
                                                   size_mm=max(w, h), in_band_veil=True)
    a = real(root, T["a"], cands={"back": [veil("l", 62.2, 29.4, "scratch-like line", 0.28, 1.38, 3.9)]})
    b = real(root, T["b"], cands={"back": [veil("s", 62.17, 28.86, "white speck", 0.5, 0.12, 2.6)]})
    c = real(root, T["c"], cands={"back": [veil("d", 61.85, 30.35, "stain / dent", 1.6, 1.8, 4.2)]})
    m = _m(root, a, b, c)
    assert [s["fold"] for s in m["sites"] if s["status"] == "stain"] == ["veil"] and m["counts"]["stain"] == 0
    # (2) Sylveon 背面左邊：c886 掃光影片看到一個點（不在白霧裡，上一版也列），d880 白霧裡 1.4 mm 外的一片顆粒把它連成「看到 2 次」、
    #     位置也換成白霧裡那一筆。掃光那一點照舊自己列（看到 1 次、在它自己的位置），白霧裡那一筆照白霧的規則收起來
    v = rc("v", 1.75, 12.45, 5.7, cls="unsure", zone="border", where="left", kind="stain / dent", w_mm=1.8, h_mm=2.2, in_band_veil=True)
    sw = rc("sweep-back-border-x010-y113", 1.03, 11.31, 3.08, cls="unsure", zone="border", where="left", kind="污漬或小凹點，分不出來",
            source="sweep", w_mm=1.125, h_mm=0.8125)
    a = real(root, T["a"], cands={"back": [v]})
    b = real(root, T["b"], cands={"back": [sw]})
    m = _m(root, a, b)
    listed = [(s["x_mm"], s["y_mm"], s["seen_in"]) for s in m["sites"] if s["status"] == "stain" and not s["fold"]]
    assert listed == [(1.03, 11.31, [b])] and _site(m, 1.75, 12.45)["fold"] == "veil", m["sites"]
    # 白霧裡那一筆和別次同一種、同一個位置、一樣大的記號在一起：是卡上的東西，照舊和它算同一處
    real(root, T["b"], cands={"back": [sw, dict(v, id="v2", x_mm=1.8, y_mm=12.5)]})
    m = _m(root, a, b)
    s = _site(m, 1.75, 12.45)
    assert s["fold"] is None and s["seen_in"] == [a, b] and m["counts"]["stain"] == 1
    # 你標過的一處不分（第三次最終檢查 R6）：掃光那一點你按了「是傷」，白霧裡那一筆照舊算在同一處，看到 2 次
    real(root, T["b"], cands={"back": [sw]}, labels={"back": {sw["id"]: "damage"}})
    m = _m(root, a, b)
    assert [(s["status"], s["seen_in"]) for s in m["sites"] if s["status"] != "clean"] == [("decisive", [a, b])], m["sites"]


def test_slab_marks_count_twice_only_when_the_centres_are_close_and_the_sizes_alike(root):
    lab = dict(SLAB10, cert="123456789")
    ref = lambda cid, x, y, w, h: rc(cid, x, y, 4.0, cls="slab_ref", zone="border", where="left", kind="white speck", class_was="unsure",
                                     w_mm=w, h_mm=h, size_mm=max(w, h))
    # 2bb3 / 7651 背面左邊框：0.4 mm 的白點和 1.6 mm 外、8.4 mm 長的一片，外框碰在一起，但不是同一個記號
    a = real(root, T["m"], slab=lab, name="Team Rocket's Mimikyu", cands={"back": [ref("a1", 0.56, 33.85, 0.4, 0.4), ref("a2", 1.8, 62.4, 2.2, 1.0)]})
    b = real(root, "20261202-133320-0f07", slab=lab, name="Team Rocket's Mimikyu",
             cands={"back": [ref("b1", 1.35, 35.25, 2.0, 8.4), ref("b2", 2.0, 62.3, 2.2, 1.1)]})
    m = _m(root, a, b)
    kept = [(round(s["x_mm"], 1), round(s["y_mm"], 1)) for s in m["sites"] if s["status"] == "suspect"]
    assert kept == [(1.8, 62.4)] or kept == [(2.0, 62.3)]
    assert m["slab_once"] == 1
    # 外框疊在一起、一樣大，但中心差 0.9 mm；中心差 0.3 mm，但一個 0.5 mm、一個 1.8 mm（3.6 倍）：都不算同一個記號兩次（SLAB_SAME_MM、SLAB_SIZE）
    real(root, T["m"], slab=lab, name="Team Rocket's Mimikyu", cands={"back": [ref("a3", 1.0, 20.0, 1.2, 1.2), ref("a4", 1.5, 75.0, 0.5, 0.5)]})
    real(root, "20261202-133320-0f07", slab=lab, name="Team Rocket's Mimikyu",
         cands={"back": [ref("b3", 1.0, 20.9, 1.2, 1.2), ref("b4", 1.5, 75.3, 1.8, 1.8)]})
    m = _m(root, a, b)
    assert not [s for s in m["sites"] if s["status"] == "suspect"] and m["slab_once"] == 2


# ---------------------------------------------------------------- 第 7e 輪 C-1：有角沒判到、你也還沒按，分數只是上限

def _pred(root, sid):
    return json.loads((root / sid / "result.json").read_text())["verdict"]["predicted"]


def test_a_scan_with_corners_nobody_judged_reads_as_a_ceiling_until_you_answer_them(root):
    # c886：背面左上、右上磨白（確定），右下角在反光裡、左下角太淡：章是「最多 N」，不說最低幾分；兩個角都按了就照常給分數
    two = [FOUR[0], FOUR[1]]
    a = real(root, T["a"], cands={"back": two}, glare=[("back", "BR")], faint=[("back", "BL")])
    p = _pred(root, a)
    assert p["text"] == "最多 %d" % p["high"] and p["grade"] is None and p["worst_text"] is None
    assert [(c["face"], c["where"]) for c in p["ceiling"]["corners"]] == [("back", "BR"), ("back", "BL")]
    assert "有白邊" in p["ceiling"]["text"] and "沒有" in p["ceiling"]["text"]
    assert any(b.startswith("背面的右下角、左下角沒有判到") and "分數就會確定" in b for b in p["basis"])
    c = cards.overview()["cards"][0]
    assert c["stamp"]["kind"] == "cap" and c["stamp"]["word"] == "最多" and c["stamp"]["text"] == str(p["high"])
    assert c["estimate"]["lo"] is None and c["bin"] == cards.grade_bin(p["high"]) and p["ceiling"]["text"] in c["why"]
    assert cards.hit_text(c["estimate"], p["high"]) == {"k": "cap", "t": "只有上限（最多 %d）：實際 %d 沒有超過，不算命中也不算沒中" % (p["high"], p["high"])}
    assert cards.hit_text(c["estimate"], p["high"] + 1)["t"].startswith("比上限高")
    cards.update_card(c["id"], {"psa": {"grade": 8}})
    rec = cards.calibration()["records"][0]
    assert rec["tool"]["text"] == p["text"] and cards.calibration()["summary"].endswith("本程式估 " + p["text"])
    page = cards.card_page(c["id"])
    assert page["own"] == "當初 最多 %d" % p["high"] and page["vs"]["t"] in ("只有上限（最多 %d）：實際 8 沒有超過，不算命中也不算沒中" % p["high"], "比上限高 %d" % (8 - p["high"]))
    feats = grade.features(json.loads((root / a / "result.json").read_text()))    # CSV 的一列：上限照實寫，下限欄是最低（沒有下限）
    assert feats["predicted_text"] == p["text"] and feats["predicted_ceiling"] == 1 and feats["predicted_grade"] is None
    real(root, T["a"], cands={"back": two}, glare=[("back", "BR")], faint=[("back", "BL")],
         labels={"back": {"corner:BR": "not", "corner:BL": "not"}})
    q = _pred(root, a)
    assert q["ceiling"] is None and not q["text"].startswith("最多") and q["low"] >= p["low"]
    real(root, T["a"], cands={"back": two}, glare=[("back", "BR")], faint=[("back", "BL")], labels={"back": {"corner:BR": "not"}})
    assert _pred(root, a)["text"].startswith("最多")                                 # 還有一個角沒按：照樣只是上限


def test_a_ceiling_states_no_lower_bound_anywhere(root):
    # 第 7e 輪 P-3：c002、c886 只說「最多 N」，依據裡卻還有「章的下限把它算成磨白的角（下限 8）」「範圍的下限（推論）」「「最低」再低一分」，
    # 校正紀錄和歷史清單還是 low 5、worst 5、沒有 ceiling
    import re
    floor = lambda lines: [x for x in lines if re.search(r"(下限|最低)\D{0,6}\d", x)]
    weak = rc("corner-BL", 1.0, 87.0, 2.5, where="BL")                            # 太淡的角（分數不到 BLOCK_SCORE）
    sus = rc("line-top", 20.0, 1.5, 4.0, zone="border", where="top", kind="pressure mark / line")   # 還沒確認的疑似傷痕
    a = real(root, T["a"], cands={"back": [FOUR[0], weak, sus]}, glare=[("back", "BR")])
    p = _pred(root, a)
    assert p["ceiling"] and p["text"] == "最多 %d" % p["high"]
    assert floor(p["basis"]) == [] and p["worst"] is None and p["worst_text"] is None, floor(p["basis"])
    assert any("太淡" in x for x in p["basis"])                                       # 太淡的角照樣講，只是不講下限
    u = real(root, T["u1"], name="Umbreon ex", cands={"back": [FOUR[3]]}, full_art=("front",))
    assert _pred(root, u)["ceiling"] and floor(_pred(root, u)["basis"]) == []          # 滿版卡：「範圍的下限（推論）」也不講
    h = next(x for x in store.history() if x["id"] == a)["predicted"]
    assert h["ceiling"] == p["ceiling"] and h["worst"] is None
    c = next(c for c in cards.overview()["cards"] if a in cards.card_page(c["id"])["scans"])
    cards.update_card(c["id"], {"psa": {"grade": 8}})
    rec = next(r for r in cards.calibration()["records"] if r["scan_id"] == a)
    assert rec["tool"]["ceiling"] == p["high"] and rec["tool"]["low"] is None and rec["tool"]["worst"] is None
    assert cards.calibration()["summary"].endswith("本程式估 " + p["text"])          # 只有上限也算判得出來
    feats = grade.features(json.loads((root / a / "result.json").read_text()))
    assert feats["predicted_low"] is None and feats["predicted_worst"] is None and feats["predicted_high"] == p["high"]
    b = real(root, T["b"], cands={"back": [FOUR[0], weak, sus]}, glare=[("back", "BR")])   # 兩次都沒看到右下角：整張卡也只是上限
    cards.overview()
    cards.assign(b, {"card": c["id"]}) if b not in cards.card_page(c["id"])["scans"] else None
    page = cards.card_page(c["id"])
    mp = page["merged"]["predicted"]
    assert mp["ceiling"] and floor(mp["basis"]) == [] and mp["worst"] is None and mp["worst_text"] is None
    assert floor(page["why"]) == [] and page["estimate"]["kind"] == "cap"


def test_full_art_corners_and_slabs(root):
    # 滿版卡的四個角程式還不會判（不是沒拍清楚）：一樣沒有人判過，章是上限；評級盒裡的卡不套用
    a = real(root, T["u1"], name="Umbreon ex", cands={"back": [FOUR[3]]}, full_art=("front",))
    p = _pred(root, a)
    assert p["text"].startswith("最多") and {(c["face"], c["where"]) for c in p["ceiling"]["corners"]} >= {("front", "TL"), ("front", "TR")}
    labels = {"front": {"corner:%s" % k: "not" for k in cards.CORNERS}}
    real(root, T["u1"], name="Umbreon ex", cands={"back": [FOUR[3]]}, full_art=("front",), labels=labels)
    assert _pred(root, a)["ceiling"] is None
    s = real(root, T["m"], name="Team Rocket's Mimikyu", glare=[("back", "BR")], slab={"in_slab": True, "faces": {}})
    assert not (_pred(root, s).get("ceiling")) and not str(_pred(root, s)["text"]).startswith("最多")


def test_the_card_reading_is_a_ceiling_only_while_a_corner_is_unseen_in_every_scan(root):
    a = real(root, T["a"], cands={"back": [FOUR[0]]}, glare=[("back", "BR")])
    b = real(root, T["b"], cands={"back": [FOUR[0]]})                              # 第二次右下角看清楚了：整張卡是確定的
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    c = cards.card_page("c001")
    assert c["estimate"]["kind"] == "range" and _pred(root, a)["text"].startswith("最多")
    assert any(l.startswith("各次自己看：最多") for l in c["why"])                 # 各次自己看照實講「最多」
    cm = cards.scan_place(a)["card_merge"]
    assert cm["n_scans"] == 2 and cm["name"] == c["name"] and cm["card_estimate"]["kind"] == "range"
    assert cm["card_estimate"]["text"] == c["estimate"]["text"] and "整張卡 2 次掃描合起來是 %s" % c["merged"]["predicted"]["text"] in cm["text"]
    real(root, T["b"], cands={"back": [FOUR[0]]}, glare=[("back", "BR")])          # 兩次都沒看清楚右下角：整張卡也只是上限
    c = cards.card_page("c001")
    assert c["estimate"]["kind"] == "cap" and c["stamp"]["word"] == "最多" and c["merged"]["predicted"]["ceiling"]
    assert c["merged"]["text"].endswith("：最多 %s" % c["estimate"]["text"])
    cm = cards.scan_place(b)["card_merge"]
    assert cm["card_estimate"] == {k: c["estimate"].get(k) for k in ("kind", "text", "word", "phrase", "lo", "hi", "ceiling_text", "from_text",
                                                                     "unsupported_text", "centring_text", "worst_text", "n_scans")}   # 第 8 輪審查 R2-1：頁面標記以後直接用它


def test_a_card_with_one_usable_scan_has_no_card_estimate_on_the_scan_answer(root):
    a = real(root, T["a"], cands={"back": [FOUR[0]]})
    cards.overview()
    cm = cards.scan_place(a)["card_merge"]
    assert cm["n_scans"] == 1 and cm["card_estimate"] is None


def test_the_scan_page_does_not_call_a_speck_the_card_saw_again_dust_seen_once(root):
    # Sylveon 背面 6.2, 87.2：每一次單看都收成「只在這張照片看到，多半是灰塵」，整張卡卻看到 4 次（第 7e 輪審查）。
    # 照樣收成一行（攤開來單次的頁面疑似污漬會比上一版多），但不說只在這張照片看到
    a = real(root, T["a"], ppm=30.0, cands={"back": [SPECK(6.2, 87.2, "speck-a")]})
    r = json.loads((root / a / "result.json").read_text())
    assert [d["id"] for d in r["verdict"]["dust"]["items"]] == ["speck-a"]
    cards.overview()
    assert cards.seen_again(a) == {} and phone_server.with_card(a, r) is r             # 只有一次：照舊收起來
    b = real(root, T["b"], ppm=30.0, cands={"back": [SPECK(6.25, 87.25, "speck-b")]})
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    assert cards.seen_again(a) == {"back": ["speck-a"]}
    assert "只在這張照片看到" in r["verdict"]["dust"]["text"]
    v = phone_server.with_card(a, r)["verdict"]
    assert [x["id"] for x in v["dust"]["items"]] == ["speck-a"] and v["stains"] == []
    assert "只在這張照片看到" not in v["dust"]["text"] and "別次掃描也在同一處看到" in v["dust"]["text"], v["dust"]["text"]
    assert not any("只在這張照片看到" in n for n in v["notes"])
    assert not any("只在一張照片看到" in b for b in v["predicted"]["basis"])          # 依據的處數和 dust.text 同一種分法（第 7e 輪 L-1）
    assert any(b.startswith("另有 1 個小點也收成一行，這張卡別次掃描也在同一處看到") for b in v["predicted"]["basis"])
    assert phone_server.status(a)["result"]["verdict"]["dust"]["text"] == v["dust"]["text"]   # 單次的頁面拿到的就是這個
    assert "只在這張照片看到" in json.loads((root / a / "result.json").read_text())["verdict"]["dust"]["text"]   # 存的結果不改
    # 一個只有這次、一個別次也看到：兩句都在
    one = dict(r, card_seen={"back": ["speck-a"]})
    one["faces"] = json.loads(json.dumps(r["faces"]))
    one["faces"]["back"]["candidates"].append(dict(one["faces"]["back"]["candidates"][0], id="speck-z", x_mm=40.0, y_mm=60.0))
    t = grade.verdict(one)["dust"]["text"]
    assert t.startswith("另有 1 個小白點只在這張照片看到") and "；另有 1 個這張卡別次掃描也在同一處看到" in t, t


def test_an_owner_labelled_site_is_never_folded(root):
    # 你按過的（是傷／不是／印刷瑕疵以外的都算）：整張卡不收起來，不管只看到一次還是在白霧裡
    a = real(root, T["a"], ppm=30.0, cands={"back": [SPECK(30.0, 1.5, "s")]}, labels={"back": {"s": "damage"}})
    b = real(root, T["b"], ppm=30.0)
    s = _site(_m(root, a, b), 30.0, 1.5)
    assert s["fold"] is None and s["status"] == "decisive"


def test_a_slab_card_takes_both_lines_from_the_same_scan_and_names_the_real_reason(root):
    """第 7f 輪：隔著評級盒的卡，最近一次估不出分數時，整張卡那一行以前跟著變「看不出來」，同一頁的預估卻是前一次的（兩行不是同一次）；
    沒算的原因一律寫「很多邊角看不清楚」。現在兩行都用最近一次估得出分數的那一次，原因用那一次自己的（predicted.none_text）。"""
    lab = dict(SLAB10, cert="123456789")
    a = real(root, T["a"], slab=lab, name="Team Rocket's Mimikyu")
    b = real(root, T["b"], slab=lab, name="Team Rocket's Mimikyu", blurry=("back",))
    own_a = _pred(root, a)
    own_b = json.loads((root / b / "result.json").read_text())["verdict"]["predicted"]
    assert own_a["low"] is not None and own_b["low"] is None and own_b["none_text"].startswith("背面照片糊了")
    cards.overview()
    cards.assign(b, {"card": "c001"}) if b not in cards.card_page("c001")["scans"] else None
    c = cards.card_page("c001")
    m = c["merged"]
    assert m["through_slab"] and m["predicted"]["text"] == own_a["text"] and m["text"].endswith("：" + own_a["text"])
    assert c["estimate"]["text"] == own_a["text"]
    assert any("分數照最近一次估得出分數的那一次" in n for n in m["notes"])
    when = grade._scan_when(json.loads((root / a / "result.json").read_text()))     # 講分數照哪一次，不說「2 次掃描合起來」
    assert m["text"] == "照 %s 那一次的估計：%s" % (when, own_a["text"]) and c["estimate"]["phrase"].endswith("（照 %s 那一次的估計）" % when)
    assert cards.scan_place(b)["card_merge"]["text"] == "只看這一次是 看不出來，整張卡照 %s 那一次的估計是 %s" % (when, own_a["text"])
    assert cards.scan_place(a)["card_merge"]["text"] == "這次自己看是 %s；整張卡的估計就是照這一次" % own_a["text"]
    # repair3（c20）：分數照哪一次（from_text）要一路帶到卡片頁的 estimate 和掃描頁的 card_estimate（頁面章下面那一行用它）
    assert m["from_text"] == "照 %s 那一次的估計" % when
    assert c["estimate"]["from_text"] == m["from_text"] and cards.merged_estimate(m, [])["from_text"] == "照 %s 那一次的估計" % when
    assert cards.scan_place(b)["card_merge"]["card_estimate"]["from_text"] == "照 %s 那一次的估計" % when
    assert cards._blur_text({"predicted": {"none_text": "正面照片可信度低"}}) == "看不出分數（正面照片可信度低）"
    assert cards._blur_text({"blurry": ["back"]}) == "背面照片糊了" and cards._blur_text({}) == "很多邊角看不清楚"


def test_the_card_says_when_its_scans_used_different_sweep_versions(root):
    """第 7f 輪：掃光證據圖的刻度第 7e 輪改過（quality.relief_version）。整張卡合起來時，舊版算的那幾次照樣合起來算，但要講明是哪幾次、
    打開那一次按「重新計算這一次」；版本都一樣不講。"""
    def ver(sid, v):
        f = root / sid / "result.json"
        r = json.loads(f.read_text())
        for d in r["faces"].values():
            d["sweep"] = {"ok": True, "quality": {"relief_version": v} if v else {}}
        f.write_text(json.dumps(r, ensure_ascii=False))
    a = real(root, T["a"], cands={"back": [FOUR[0]]})
    b = real(root, T["b"], cands={"back": [FOUR[0]]})
    ver(a, None)
    ver(b, "7e")
    note = [n for n in _m(root, a, b)["notes"] if "舊版算的" in n]
    assert len(note) == 1 and note[0].startswith("第 1 次（") and "按「重新計算這一次」" in note[0]   # 卡片頁上的照片頁那一顆按鈕的名字
    assert "第 2 次" not in note[0]                                               # 只點名舊版算的那一次（repair2：第 2 次是新版的）
    c = real(root, T["c"], cands={"back": [FOUR[0]]})
    ver(c, "7e")
    note = [n for n in _m(root, a, b, c)["notes"] if "舊版算的" in n]
    assert len(note) == 1 and note[0].startswith("第 1 次（") and "第 2 次" not in note[0] and "第 3 次" not in note[0], note
    ver(a, "7e")
    assert not [n for n in _m(root, a, b)["notes"] if "舊版算的" in n]
