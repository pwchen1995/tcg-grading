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
    yield r
    cards._CACHE.clear()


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
    mk(root, T["u1"], name="Umbreonex", number=None, low=8, high=9, text="8–9", cap=9, unsupported="正面的邊和角程式還不會判，沒有算進去", blockers_extra=1)
    mk(root, T["u2"], name="UmbreonCX", number=None, low=8, high=9, text="8–9", cap=9, unsupported="正面的邊和角程式還不會判，沒有算進去", blockers_extra=1)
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
    assert "正面的邊和角程式還不會判，沒有算進去" in umb["why"] and "其他地方有 1 處傷痕" in umb["why"][0]
    assert mim["group"] == "graded" and mim["bin"] == "10" and mim["stamp"]["kind"] == "psa" and mim["stamp"]["text"] == "10"
    assert mim["psa"]["source"] == "label" and mim["psa"]["cert"] == "00000001" and mim["stage"] == "back"
    assert mim["own"] == "本程式隔著盒子估：預估 9–10" and mim["vs"]["k"] == "hit"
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
    assert cards.hit_text({"kind": "cap", "lo": None, "hi": 8}, 3)["k"] == "hit"   # 上限只管上面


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
    assert rows[T["u2"]]["predicted_unsupported_text"] == "正面的邊和角程式還不會判，沒有算進去"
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
