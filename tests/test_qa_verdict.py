"""第 8 輪：外部 QA 第 4 輪的判定和整張卡合併（Q-002、Q-003、Q-006 到 Q-011）。全部用手做的結果（不跑管線、不碰真的 out/scans）。
重現的起點在 out/build/qa1/（combo.py、q006/q007/q_rules 的測試），這裡寫成會一直跑的測試。"""
import copy
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest

from test_cards import T, real, root  # noqa: F401  （root 是 fixture）
from tcg_grader import cards, grade, scan, store, sweep
from tcg_grader.card import CARD_H_MM, CARD_W_MM

MISSING = {"front": "正面還沒拍：那一面的置中、角、切邊、表面都沒檢查，拍正面再判",
           "back": "背面還沒拍：那一面的置中、角、切邊、表面都沒檢查，拍背面再判"}


def cen(left=50.0, top=50.0, sigma=0.2):
    lr, tb = max(left, 100 - left), max(top, 100 - top)
    return {"ok": True, "confidence": "高", "lr": lr, "tb": tb, "lr_sigma": sigma, "tb_sigma": sigma,
            "left_pct": left, "right_pct": 100 - left, "top_pct": top, "bottom_pct": 100 - top,
            "worst": max(lr, tb), "best": min(lr, tb), "worst_sigma": sigma, "best_sigma": sigma,
            "sides": {s: {"ok": True, "width_mm": 3.0, "sigma_mm": 0.03} for s in grade.SIDES}}


def cand(cid, x, y, score, where="TR", zone="corner", kind="whitening", **more):
    return dict({"id": cid, "x_mm": x, "y_mm": y, "w_mm": 1.0, "h_mm": 1.0, "zone": zone, "where": where, "kind": kind,
                 "class": "damage", "class_text": "", "anomaly_strength": score, "print_expected": 0.0, "score": score, "source": "photo"}, **more)


def face(sweep=True, unjudged=False, cands=(), centering=None, ppm=24.0):
    z = {"corners": {c: {"whitened_mm": 0.0, "judged_fraction": 1.0, "outer_unjudged_fraction": 0.0} for c in grade.CORNERS},
         "edges": {s: {"whitened_mm": 0.0, "judged_fraction": 1.0, "outer_unjudged_fraction": 0.0} for s in grade.SIDES}}
    if unjudged:
        z["corners"]["TL"]["judged_fraction"] = 0.0     # 左上角被反光擋住：程式沒判、你也還沒按
    return {"ok": True, "error": None, "quality": {"confidence": "高", "confidence_reasons": [], "warn": []}, "px_per_mm": ppm,
            "centering": centering or cen(), "centering_manual": None, "candidates": grade.merge([list(cands)]), "unjudged": [],
            "glare_percent": 0.0, "shots": 1, "damage_checked": True, "zones": z,
            "sweep": {"ok": True, "quality": {"swept_fraction": 0.95, "checkable_fraction": 0.6}} if sweep else None}


FAILED = {"ok": False, "error": "照片不合格：太暗", "quality": {"confidence": "低", "fail": ["太暗"], "warn": []}}


def result(sid, faces):
    r = {"id": sid, "created": "2099-01-01 00:00:%s" % sid[-2:], "faces": faces, "labels": {}}
    r["caps"] = grade.caps(faces)
    r["verdict"] = grade.verdict(r)
    return r


# ---------------------------------------------------------------- Q-002：沒拍的那一面不是「那一面沒問題」（組合表）

SHOTS = {"both": ("front", "back"), "front": ("front",), "back": ("back",), "back_failed": ("front", "back")}


@pytest.mark.parametrize("shot,sweep,unjudged,damage", list(itertools.product(SHOTS, (True, False), (False, True), (False, True))))
def test_q002_every_combination_names_what_was_not_checked_and_never_reads_at_most_10(shot, sweep, unjudged, damage):
    on = "back" if shot == "back" else "front"          # 傷和沒判的角放在拍到、判得出來的那一面
    faces = {}
    for f in SHOTS[shot]:
        if shot == "back_failed" and f == "back":
            faces[f] = dict(FAILED)
            continue
        faces[f] = face(sweep, unjudged and f == on, [cand("d1", 62.0, 1.0, 20.0)] if damage and f == on else [])
    r = result("20990101-000001-aa01", faces)
    v, p = r["verdict"], r["verdict"]["predicted"]
    texts = [x["text"] for x in v["reasons"]]
    missing = [f for f in grade.FACES if f not in faces]
    # 章：有確定的傷就是上不了；沒有的話，少一面（沒拍或沒判）、或有角沒判 = 照片不足；都看完才是看不到阻礙
    want = "no10" if damage else "insufficient" if shot != "both" else "check" if unjudged else "clear"   # 第 23 輪：兩面都有、只是有角沒判到：照樣給分數
    assert v["state"] == want, (v["state"], v["headline"], texts)
    assert bool(v["estimate"]) == (shot == "both")
    blob = json.dumps(v, ensure_ascii=False)
    # 第 10 輪（Q-002 餘下的）：沒判的角那一條照舊不印「最多 10」；只有壓痕沒檢查的乾淨卡說「最多 10」（不說 10）
    dent_cap = not sweep and want == "clear"
    assert ("最多 10" in blob) == dent_cap == (p["text"] == "最多 10") and not (p.get("ceiling") and p.get("high") == 10), p
    for f in missing:                                   # 沒拍的那一面：原因裡一定有那一句（不會被擠掉）
        assert MISSING[f] in texts, texts
    if missing:
        assert "看不到阻礙" not in v["headline"] and "目前看不到擋住 PSA 10 的問題" not in v["headline"]
        assert p["low"] is None and p["text"] == "看不出來"
    if not sweep:                                       # 沒有掃光影片：壓痕沒檢查那一句在原因裡
        assert any("沒有掃光影片" in t for t in texts), texts
    # 同一個輸入當成一張卡（只有這一次掃描）
    m = grade.card_merge([(r["id"], copy.deepcopy(r))])
    blob = json.dumps(m, ensure_ascii=False)
    assert ("最多 10" in blob) == dent_cap, m["text"]
    assert (m["unchecked_text"] is None) == sweep and (sweep or "沒有掃光影片" in m["unchecked_text"]), m["unchecked_text"]
    gone = missing + (["back"] if shot == "back_failed" else [])
    for f in gone:                                      # 沒有一次判得出來的那一面：四個角都算沒看到，整張卡也推不出分數
        assert sorted(s["where"] for s in m["sites"] if s["face"] == f and s["status"] == "unseen") == sorted(grade.CORNERS)
        assert m["predicted"]["low"] is None and m["predicted"]["text"] == "看不出來"


def test_q002_a_front_only_scan_and_a_failed_back_get_the_same_state():
    # QA 重現：只拍乾淨正面是「看不到阻礙」，背面拍了卻糊掉反而是「照片不足」。現在兩個一樣
    only = result("20990101-000001-aa01", {"front": face()})["verdict"]
    bad = result("20990101-000002-aa02", {"front": face(), "back": dict(FAILED)})["verdict"]
    assert only["state"] == bad["state"] == "insufficient" and only["headline"] == bad["headline"] == "照片不足以判斷"
    assert only["reasons"][0]["text"] == MISSING["back"] and only["reasons"][0]["kind"] == "unchecked"
    back = result("20990101-000003-aa03", {"back": face()})["verdict"]
    assert back["state"] == "insufficient" and back["reasons"][0]["text"] == MISSING["front"]


def test_q002_a_ceiling_of_10_reads_as_cannot_estimate_and_names_the_corners():
    # 正反面都拍、左上角沒判、沒有傷：整張卡以前寫「只有 1 次掃描：最多 10」
    r = result("20990101-000001-aa01", {"front": face(unjudged=True), "back": face()})
    m = grade.card_merge([(r["id"], r)])
    p = m["predicted"]
    assert (p["low"], p["high"], p["ceiling"], p["text"]) == (None, None, None, "看不出來") and m["text"] == "只有 1 次掃描：看不出來"
    assert p["none_text"] == "正面的左上角沒判到"
    assert any(b.startswith("正面的左上角沒有判到") and "先不給分數" in b for b in p["basis"]), p["basis"]
    # 有一處確定的傷（上限 8）時照舊是「最多 8」，按角以後分數就會確定
    r = result("20990101-000002-aa02", {"front": face(unjudged=True, cands=[cand("d1", 62.0, 1.0, 20.0)]), "back": face()})
    p = grade.card_merge([(r["id"], r)])["predicted"]
    assert p["text"] == "最多 8" and p["ceiling"]["text"].endswith("分數就會確定")


# ---------------------------------------------------------------- Q-003：整張卡的「壓痕沒檢查」不放在「最低」那一行裡

def test_q003_the_card_keeps_the_dent_caveat_when_a_corner_is_unjudged():
    # QA 重現：沒有掃光影片、左上角沒判、右上角確定磨白 → 整張卡「最多 8」，以前整張卡沒有一句講壓痕沒檢查
    r = result("20990101-000001-aa01", {"front": face(False, True, [cand("d1", 62.0, 1.0, 20.0)]), "back": face(False)})
    m = grade.card_merge([(r["id"], r)])
    assert m["predicted"]["text"] == "最多 8" and not any("壓痕沒檢查" in b for b in m["predicted"]["basis"])   # 「最低」那一行拿掉了……
    assert m["unchecked_text"] == grade.dent_text(["front", "back"])                                        # ……自己一欄還在
    # 第二次掃描兩面都有掃光影片：整張卡的壓痕有檢查過
    r2 = result("20990101-000002-aa02", {"front": face(), "back": face()})
    assert grade.card_merge([(r["id"], r), (r2["id"], r2)])["unchecked_text"] is None
    # 只有背面補拍過掃光影片：只講正面
    r3 = result("20990101-000003-aa03", {"front": face(False), "back": face()})
    assert grade.card_merge([(r["id"], r), (r3["id"], r3)])["unchecked_text"] == grade.dent_text(["front"])


# ---------------------------------------------------------------- Q-006：各次的置中分級不一樣時講明

def test_q006_a_note_names_each_scans_centring_and_the_one_the_card_uses():
    a = result("20990101-000001-aa01", {"front": face(centering=cen(54.0), ppm=30.0), "back": face(ppm=30.0)})
    b = result("20990101-000002-aa02", {"front": face(centering=cen(56.0), ppm=40.0), "back": face(ppm=40.0)})
    assert a["caps"]["companies"]["PSA"]["grade"] == "10" and b["caps"]["companies"]["PSA"]["grade"] == "9"
    m = grade.card_merge([(a["id"], a), (b["id"], b)])
    assert m["predicted"]["text"] == "9"                                                  # 合起來的讀數不變（用 40 px/mm 那一次）
    note = [n for n in m["notes"] if n.startswith("各次量到的置中分級不一樣")]
    assert len(note) == 1, m["notes"]
    assert "正面 左右 54.0/46.0" in note[0] and "正面 左右 56.0/44.0" in note[0] and "置中最多 PSA 10" in note[0] and "置中最多 PSA 9" in note[0]
    assert "正面用第 2 次" in note[0] and "40 px/mm" in note[0] and "不是平均" in note[0]
    # 清楚的照片換成 54 那一次：整張卡用它（讀數照舊跟著變），句子也跟著講
    a2 = result("20990101-000001-aa01", {"front": face(centering=cen(54.0), ppm=40.0), "back": face(ppm=40.0)})
    b2 = result("20990101-000002-aa02", {"front": face(centering=cen(56.0), ppm=30.0), "back": face(ppm=30.0)})
    m2 = grade.card_merge([(a2["id"], a2), (b2["id"], b2)])
    assert m2["predicted"]["text"] == "10" and any("正面用第 1 次" in n for n in m2["notes"])
    # 分級一樣（都是 10）：沒有這一句
    c = result("20990101-000003-aa03", {"front": face(centering=cen(52.0), ppm=30.0), "back": face(ppm=30.0)})
    assert not any(n.startswith("各次量到的置中") for n in grade.card_merge([(a2["id"], a2), (c["id"], c)])["notes"])


# ---------------------------------------------------------------- Q-007：評級盒裡的手動框和自動量的一樣加寬

SLAB = {"in_slab": True, "grader": "PSA", "grade": 10, "grade_text": "GEM MT 10", "cert": "123456789", "confidence": "高"}


def _framed(tmp_path, monkeypatch, slab=None, holder=None):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = "20990101-000001-aa01"
    (tmp_path / sid / "crop").mkdir(parents=True)
    L, R = 6.0 * 0.535, 6.0 * 0.465                     # 正面左右 53.5/46.5（QA 的例子）
    auto = grade._from_widths({"left": L, "right": R, "top": 3.0, "bottom": 3.0}, 0.03)
    auto.update(confidence="高")
    auto.pop("manual")
    if slab or holder:
        auto = scan._widen(auto)
    curve = {s: {"pos_mm": [0.0, 100.0], "offset_mm": [0.0, 0.0]} for s in grade.SIDES}
    faces = {}
    for f in grade.FACES:
        faces[f] = dict(face(centering=auto if f == "front" else cen()), geom={"Hinv": np.eye(3).tolist(), "edge_curve": curve})
        if slab:
            faces[f]["in_slab"] = True
        if holder:
            faces[f]["holder"] = holder
    r = dict(result(sid, faces), slab=slab)
    store.save(sid, scan.rejudge(r))
    corners = [[0, 0], [CARD_W_MM, 0], [CARD_W_MM, CARD_H_MM], [0, CARD_H_MM]]
    new = scan.adjust(sid, "front", corners, {"left": L, "right": CARD_W_MM - R, "top": 3.0, "bottom": CARD_H_MM - 3.0})
    return auto, new


def test_q007_a_manual_frame_through_a_slab_is_as_uncertain_as_the_automatic_one(tmp_path, monkeypatch):
    auto, r = _framed(tmp_path, monkeypatch, slab=SLAB)
    man = r["faces"]["front"]["centering_manual"]
    assert auto["lr_sigma"] == pytest.approx(2.97, abs=0.01)
    assert man["manual"] and man["lr"] == pytest.approx(auto["lr"], abs=0.01) and man["lr_sigma"] >= auto["lr_sigma"]   # 以前 0.59
    psa = r["caps"]["companies"]["PSA"]
    assert r["caps"]["manual"] == ["front"] and psa["borderline"] and (psa["best_case"], psa["worst_case"]) == ("10", "9")


def test_q007_the_same_widening_for_a_holder_and_none_for_a_bare_card(tmp_path, monkeypatch):
    auto, r = _framed(tmp_path, monkeypatch, holder={"why": "四邊稜線", "geometry_confidence": "中"})
    assert r["faces"]["front"]["centering_manual"]["lr_sigma"] >= auto["lr_sigma"]
    auto, r = _framed(tmp_path / "bare", monkeypatch)
    assert r["faces"]["front"]["centering_manual"]["lr_sigma"] == pytest.approx(0.59, abs=0.01)   # 沒裝盒子的卡：照舊是手拉的 ±0.05 mm


# ---------------------------------------------------------------- Q-008：置中決定上限、或在門檻邊緣時講 PSA 的數字是「大約」

def test_q008_centring_basis_says_psa_numbers_are_approximate_only_where_centring_matters():
    say = lambda fr, cands=(): grade.CEN_APPROX_TEXT in result("20990101-000001-aa01", {"front": face(centering=fr, cands=cands), "back": face()})[
        "verdict"]["predicted"]["basis"]
    assert say(cen(55.3, sigma=0.10))                   # 置中決定上限（9）
    assert say(cen(54.8, sigma=0.2))                    # 在門檻的量測誤差內（9–10）
    assert not say(cen(52.0))                           # 置中離門檻很遠
    four = [cand("c" + w, 1.0 if w in ("TL", "BL") else 62.0, 1.0 if w in ("TL", "TR") else 87.0, 20.0, where=w) for w in grade.CORNERS]
    assert not say(cen(57.0, sigma=0.10), four)         # 置中 9，但四個角磨白（6）才是上限
    v = result("20990101-000001-aa01", {"front": face(centering=cen(55.3, sigma=0.10)), "back": face()})["verdict"]
    assert v["predicted"]["text"] == "9" and v["state"] == "no10"                        # 只是說明：分數和章不變


# ---------------------------------------------------------------- Q-009：兩三個小印刷點那一句只講一件事

def test_q009_two_or_three_slight_print_dots_say_one_thing_and_thresholds_stay():
    pr = lambda sizes: grade.print_rule([("back", {"w_mm": s, "h_mm": 0.3, "where_zh": ""}) for s in sizes])
    t = pr([1.0, 1.0, 1.0])
    assert (t["high"], t["low"]) == (9, 8) and "PSA 9 容許一項小的印刷瑕疵" in t["text"]
    assert "只容許一處輕微的，最高 9" not in t["text"] and grade.PRINT_UNCALIBRATED in t["text"]
    assert [(pr([s])["high"], pr([s])["low"]) for s in (1.49, 1.50, 2.99, 3.0)] == [(10, 9), (9, 8), (9, 8), (8, 7)]
    assert (grade.PRINT_SLIGHT_MM, grade.PRINT_SMALL_MM) == (1.5, 3.0)


# ---------------------------------------------------------------- Q-010：表面磨損決定卡況時講明處數和深淺沒算進去

def test_q010_surface_wear_basis_says_count_and_depth_are_not_counted():
    scratches = lambda n: [("front", dict(cand("s%d" % i, 10.0 + 4 * i, 40.0, 6.0, where="surface", zone="surface", kind="scratch"),
                                          where_zh="")) for i in range(n)]
    for n in (1, 12):
        pc = grade.psa_condition(scratches(n))
        assert pc["cap"] == 7 and any(b.endswith("處數和深淺沒有算進去") and "（%d 處）" % n in b for b in pc["basis"]), pc["basis"]
    four = [("back", cand("c" + w, 1.0, 1.0, 9.0, where=w)) for w in grade.CORNERS]
    pc = grade.psa_condition(four + scratches(1))      # 四個角（6）才是上限：表面那一行不加
    assert pc["cap"] == 6 and not any("處數和深淺" in b for b in pc["basis"])
    labels = {"front": {"s%d" % i: "damage" for i in range(12)}}
    r = {"id": "x", "faces": {"front": face(cands=[c for _, c in scratches(12)]), "back": face()}, "labels": labels}
    r["caps"] = grade.caps(r["faces"])
    p = grade.verdict(r)["predicted"]
    assert p["text"] == "7" and any("處數和深淺沒有算進去" in b for b in p["basis"])


# ---------------------------------------------------------------- 第 9 輪 Q-016：壓痕放 7 是本專案的推論，刮痕在 PSA 的文字第一次出現是 6（只改說法，分數不動）

def test_q016_a_dent_at_7_is_said_to_be_this_projects_inference():
    dent = [("back", cand("d1", 35.0, 1.5, 6.4, where="top", zone="border", kind="pressure mark / dent", source="sweep"))]
    pc = grade.psa_condition(dent)
    assert pc["cap_text"] == "7"                                                   # 數字不變
    assert any("推論" in b and "凹痕" in b for b in pc["basis"]), pc["basis"]
    assert not any("PSA 寫的 surface wear" in b for b in pc["basis"]), pc["basis"]
    line = next(i for i, b in enumerate(pc["basis"]) if b.startswith("表面有壓痕"))
    assert "（推論）" in pc["basis"][line + 1] and "不是 PSA 的規定" in pc["basis"][line + 1]   # 緊接在表面那一行後面
    scratch = [("front", cand("s1", 30.0, 40.0, 6.0, where="surface", zone="surface", kind="scratch-like line"))]
    pc = grade.psa_condition(scratch)
    assert pc["cap_text"] == "7" and any("EX-MT 6" in b and "刮痕" in b and "推論" in b for b in pc["basis"]), pc["basis"]
    edge = [("front", cand("e1", 30.0, 0.5, 6.0, where="top", zone="edge", kind="whitening", size_mm=4.0))]
    assert any(b.startswith("切邊磨白放在 NM 7 是照文字推的（推論）") for b in grade.psa_condition(edge + dent)["basis"])


# ---------------------------------------------------------------- 第 9 輪 P-1：你按了「不是」的地方整張卡還找得到，取消只拿掉「不是」那幾筆

def test_p1_not_sites_list_only_the_not_labels_of_that_place():
    tl = lambda cid: cand(cid, 1.2, 1.1, 9.0, where="TL")
    a = result("20990101-000001-aa01", {"front": face(), "back": face(cands=[tl("a1")])})
    b = result("20990101-000002-aa02", {"front": face(), "back": face(cands=[tl("b1")])})
    for r, lab in ((a, "not"), (b, "not")):
        r["labels"] = {"back": {r["faces"]["back"]["candidates"][0]["id"]: lab}}
        r["verdict"] = grade.verdict(r)
    m = grade.card_merge([(a["id"], a), (b["id"], b)])
    assert not any(s["status"] == "decisive" for s in m["sites"])               # 兩次都說不是：不算傷
    (ns,) = m["not_sites"]
    assert ns["key"] == "not-back-TL" and ns["key"] not in {s["key"] for s in m["sites"]}   # 不和同一個角的那一列撞名
    assert ns["labels"] == [{"scan": a["id"], "face": "back", "id": "a1"}, {"scan": b["id"], "face": "back", "id": "b1"}]
    assert ns["text"] == grade.NOT_SITE_TEXT and ns["seen_in"] == [a["id"], b["id"]]
    # 另一次在同一個地方按了「是傷」：那一筆不在 labels 裡（取消「不是」不會清掉它），這一處照「是傷」算
    b["labels"] = {"back": {"b1": "damage"}}
    b["verdict"] = grade.verdict(b)
    m = grade.card_merge([(a["id"], a), (b["id"], b)])
    assert [s["status"] for s in m["sites"] if s["key"] == "back-TL"] == ["decisive"]
    assert [n["labels"] for n in m["not_sites"]] == [[{"scan": a["id"], "face": "back", "id": "a1"}]]
    # 取消：拿掉 labels 裡的那一筆，整張卡回到原本
    a["labels"] = {"back": {}}
    a["verdict"] = grade.verdict(a)
    assert grade.card_merge([(a["id"], a), (b["id"], b)])["not_sites"] == []


def test_r9_review_r1_1_a_not_place_still_counted_from_other_scans_does_not_say_it_is_not_damage():
    """第 9 輪審查 R1-1：只有一次說「不是」、別次看得很清楚（或標了是傷）：整張卡照樣算這一處，not_sites 那一列不能說「不算傷」。"""
    tl = lambda cid: cand(cid, 1.2, 1.1, 9.0, where="TL")
    rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(), "back": face(cands=[tl("t%d" % k)])}) for k in (1, 2, 3)]
    rs[0]["labels"] = {"back": {"t1": "not"}}
    rs[0]["verdict"] = grade.verdict(rs[0])
    m = grade.card_merge([(r["id"], r) for r in rs])
    assert [s["status"] for s in m["sites"] if s["key"] == "back-TL"] == ["decisive"]
    (ns,) = m["not_sites"]
    assert ns["counted"] is True and ns["text"] == grade.NOT_SITE_KEPT_TEXT and "不算傷" not in ns["text"] and "照樣算" in ns["text"]
    assert ns["labels"] == [{"scan": rs[0]["id"], "face": "back", "id": "t1"}]
    # 別次標了「是傷」：一樣照樣算
    rs[1]["labels"] = {"back": {"t2": "damage"}}
    rs[1]["verdict"] = grade.verdict(rs[1])
    (ns,) = grade.card_merge([(r["id"], r) for r in rs[:2]])["not_sites"]
    assert ns["counted"] is True and ns["text"] == grade.NOT_SITE_KEPT_TEXT
    # 每一次都說不是：不算傷，照舊那一句
    for k, r in enumerate(rs, 1):
        r["labels"] = {"back": {"t%d" % k: "not"}}
        r["verdict"] = grade.verdict(r)
    m = grade.card_merge([(r["id"], r) for r in rs])
    (ns,) = m["not_sites"]
    assert ns["counted"] is False and ns["text"] == grade.NOT_SITE_TEXT
    assert not any(s["status"] in ("decisive", "suspect") for s in m["sites"] if s["key"] == "back-TL")


def test_r9_review_r2_1_undoing_not_gives_back_the_answer_it_replaced(root):
    """第 9 輪審查 R2-1：整張卡頁面按「不是」會標在這一處每一次的 id 上，蓋掉別次你標的「是傷」或印刷瑕疵；以前取消時清成沒標，答案就沒了。
    現在取消這個「不是」還原原本的答案；原本沒標的照舊清掉；標成別的以後，記的那一個作廢。"""
    tl = cand("c-tl", 1.2, 1.1, 9.0, where="TL")
    spot = cand("c-sp", 40.0, 30.0, 4.0, where="surface", zone="surface", kind="white spot")
    sid = real(root, T["a"], cands={"back": [tl, spot]})
    lab = lambda: (store.load(sid).get("labels") or {}).get("back") or {}
    assert grade.printable(spot) and not grade.printable(tl)
    scan.label(sid, "back", "c-tl", "damage")
    scan.label(sid, "back", "c-sp", "print")
    base = store.load(sid)
    scan.label(sid, "back", "c-tl", "not")
    scan.label(sid, "back", "c-sp", "not")
    assert lab() == {"c-tl": "not", "c-sp": "not"}
    scan.label(sid, "back", "c-tl", None)
    scan.label(sid, "back", "c-sp", None)
    assert lab() == {"c-tl": "damage", "c-sp": "print"}
    assert store.load(sid)["verdict"] == base["verdict"]
    # 原本沒標的：取消就是沒標（和以前一樣）
    scan.label(sid, "back", "c-sp", None)
    scan.label(sid, "back", "c-sp", "not")
    scan.label(sid, "back", "c-sp", None)
    assert "c-sp" not in lab()
    # 「不是」以後改標別的：記的那一個作廢，之後取消就是沒標
    scan.label(sid, "back", "c-tl", "not")
    scan.label(sid, "back", "c-tl", "damage")
    scan.label(sid, "back", "c-tl", None)
    assert "c-tl" not in lab() and not (store.load(sid).get("labels_was") or {}).get("back")
    # 按兩次「不是」不會把記的那一個蓋成「不是」
    scan.label(sid, "back", "c-sp", "print")
    scan.label(sid, "back", "c-sp", "not")
    scan.label(sid, "back", "c-sp", "not")
    scan.label(sid, "back", "c-sp", None)
    assert lab()["c-sp"] == "print"


# ---------------------------------------------------------------- Q-011：滿版卡整張卡的章也有那一句；角按完只是範圍會縮小

def test_q011_full_art_card_stamp_carries_the_unsupported_line_and_the_ceiling_says_range(root):
    nick = lambda cid: dict(cand(cid, 1.0, 87.0, 6.0, where="BL"), w_mm=0.6, h_mm=0.6, size_mm=0.6)
    a = real(root, T["u1"], name="Umbreonex", full_art=("front",), cands={"back": [nick("n1")]}, glare=[("front", k) for k in grade.CORNERS])
    b = real(root, T["u2"], name="Umbreonex", full_art=("front",), cands={"back": [nick("n2")]}, glare=[("front", k) for k in grade.CORNERS])
    own = json.loads((root / a / "result.json").read_text())["verdict"]["predicted"]
    cards.overview()
    c = cards.card_page("c001")
    assert b in c["scans"], c["scans"]
    m = c["merged"]["predicted"]
    want = "正面的邊和角沒有算進去：沒有記號不代表乾淨"
    assert own["unsupported_text"] == m["unsupported_text"] == c["estimate"]["unsupported_text"] == want
    cm = cards.scan_place(a)["card_merge"]
    assert cm["card_estimate"]["unsupported_text"] == want
    for p in (own, m):                                  # 正面的邊程式還不會判：角按完也還是範圍
        if p.get("ceiling"):
            assert p["ceiling"]["text"].endswith("範圍會縮小") and "分數就會確定" not in json.dumps(p, ensure_ascii=False)
    assert m.get("ceiling"), m


# ---------------------------------------------------------------- 第 8 輪審查（修補）：reviewer 1 的 R1-1 到 R1-10

def test_r1_1_a_clean_full_art_card_keeps_the_unsupported_line_when_it_reads_cannot_estimate(root):
    # 兩次乾淨的滿版卡掃描：整張卡看不出來（角沒人判過、上限 10 不算），章用的估計以前少了「正面的邊和角沒有算進去」
    a = real(root, T["u1"], name="Umbreonex", full_art=("front",))
    real(root, T["u2"], name="Umbreonex", full_art=("front",))
    cards.overview()
    c = cards.card_page("c001")
    want = "正面的邊和角沒有算進去：沒有記號不代表乾淨"
    assert c["merged"]["predicted"]["low"] is None and c["merged"]["predicted"]["unsupported_text"] == want
    assert c["estimate"]["hi"] is None and c["estimate"]["unsupported_text"] == want
    assert json.loads((root / a / "result.json").read_text())["verdict"]["predicted"]["unsupported_text"] == want


def test_r1_2_cannot_estimate_never_says_nothing_checked_blocks_10():
    # 置中量到 9（誤差內最好 10）、或還有疑似的要確認，加上一個角沒判：以前寫「檢查到的地方沒有擋住 10 的」，和同一頁的「置中最多到 PSA 9」矛盾
    sus = cand("s1", 30.0, 40.0, 20.0, where="surface", zone="surface", kind="scratch")
    for fr, cands in ((cen(55.5, sigma=0.4), []), (cen(), [sus])):
        p = result("20990101-000001-aa01", {"front": face(unjudged=True, centering=fr, cands=cands), "back": face()})["verdict"]["predicted"]
        blob = json.dumps(p, ensure_ascii=False)
        assert p["text"] == "看不出來" and "沒有擋住 10" not in blob and "最好的情況是 10，上限是 10 等於什麼都沒說" in blob, p["basis"]


def test_r1_3_a_suspect_on_the_only_shot_face_is_check_the_same_as_with_a_failed_other_face():
    # 只拍正面、正面有一處疑似：和背面拍了卻判不了一樣是「要先確認」（裁定：和判不了的那一面一樣），推不出分數、原因裡有沒拍的那一句
    sus = cand("s1", 30.0, 40.0, 20.0, where="surface", zone="surface", kind="scratch")
    only = result("20990101-000001-aa01", {"front": face(cands=[sus])})["verdict"]
    bad = result("20990101-000002-aa02", {"front": face(cands=[sus]), "back": dict(FAILED)})["verdict"]
    assert only["state"] == bad["state"] == "check" and only["predicted"]["text"] == bad["predicted"]["text"] == "看不出來"
    assert MISSING["back"] in [r["text"] for r in only["reasons"]]
    # 標題講要確認的那一處（和背面判不了時同一句），沒拍的那一面在原因裡，不搶標題
    assert only["headline"] == bad["headline"] and "疑似" in only["headline"] and MISSING["back"] not in only["headline"]


def test_r1_4_a_face_shot_but_failed_in_every_scan_is_not_called_not_shot():
    a = result("20990101-000001-aa01", {"front": face(), "back": dict(FAILED)})
    b = result("20990101-000002-aa02", {"front": face()})
    m = grade.card_merge([(a["id"], a), (b["id"], b)])
    p = m["predicted"]
    assert p["none_text"] == "背面每一次都沒有判" and "背面沒有拍" not in json.dumps(p, ensure_ascii=False)
    assert any(b.startswith("背面沒有判：") for b in p["basis"])
    # 從來沒拍過背面的卡照舊說沒有拍
    p2 = grade.card_merge([(b["id"], b)])["predicted"]
    assert p2["none_text"] == "背面沒有拍"


def test_r1_5_the_missing_face_is_named_even_when_the_shot_face_failed():
    v = result("20990101-000001-aa01", {"front": dict(FAILED)})["verdict"]
    assert v["state"] == "insufficient" and MISSING["back"] in [r["text"] for r in v["reasons"]]


def test_r1_6_the_missing_face_and_the_dent_caveat_stay_in_the_four_reasons():
    four = [cand("c" + w, 1.0 if w in ("TL", "BL") else 62.0, 1.0 if w in ("TL", "TR") else 87.0, 20.0, where=w) for w in grade.CORNERS]
    nick = dict(cand("n1", 30.0, 0.3, 20.0, where="top", zone="edge", kind="nick"), size_mm=0.5)
    v = result("20990101-000001-aa01", {"front": face(False, centering=cen(62.0, sigma=0.1), cands=four + [nick])})["verdict"]
    texts = [r["text"] for r in v["reasons"]]
    assert v["state"] == "no10" and len(texts) == grade.MAX_REASONS
    assert MISSING["back"] in texts and grade.dent_text(["front"]) in texts and texts[0].startswith("正面四個角都有磨白"), texts


def test_r1_7_an_owner_print_flaw_note_survives_when_the_card_reads_cannot_estimate():
    spot = dict(cand("p1", 30.0, 40.0, 20.0, where="surface", zone="surface", kind="spot"), w_mm=0.5, h_mm=0.5)
    r = result("20990101-000001-aa01", {"front": face(unjudged=True, cands=[spot]), "back": face()})
    r["labels"] = {"front": {"p1": "print"}}
    r["verdict"] = grade.verdict(r)
    m = grade.card_merge([(r["id"], r)])
    assert m["predicted"]["text"] == "看不出來" and m["print_text"] and m["print_text"].startswith("有 1 處印刷瑕疵")
    assert m["print_text"] in m["notes"] and "最低" not in m["print_text"]


def test_r1_10_q008_says_approximate_when_centring_and_condition_caps_tie():
    # 置中 62/38（最多 8）和一個角確定磨白（8）一樣：置中也決定上限，要講
    p = result("20990101-000001-aa01", {"front": face(centering=cen(62.0, sigma=0.1), cands=[cand("d1", 62.0, 1.0, 20.0)]), "back": face()})[
        "verdict"]["predicted"]
    assert p["text"] == "8" and grade.CEN_APPROX_TEXT in p["basis"]


# ---------------------------------------------------------------- 第 10 輪 Q-022：印刷點的處數、大小是本專案的讀法，不是 PSA 的話

def test_q022_print_counts_are_said_to_be_this_projects_reading_and_ranges_stay():
    pr = lambda sizes: grade.print_rule([("back", {"w_mm": s, "h_mm": 0.3, "where_zh": ""}) for s in sizes])
    for sizes, rng in (([1.0, 1.0], (8, 9)), ([1.0, 1.0, 1.0], (8, 9)), ([1.0] * 4, (7, 8)), ([1.0, 1.6], (7, 8)), ([3.2], (7, 8))):
        t = pr(sizes)
        assert (t["low"], t["high"]) == rng, sizes
        assert "本專案" in t["text"] and grade.PRINT_UNCALIBRATED in t["text"], t["text"]
        for clause in ("PSA 10 只容許一處", "（這幾處算成這一項）", "比 PSA 容許的多或大"):   # 以前讀起來像 PSA 寫的那三段
            assert clause not in t["text"], (clause, t["text"])
    assert (pr([1.0])["low"], pr([1.0])["high"]) == (9, 10) and (pr([1.6])["low"], pr([1.6])["high"]) == (8, 9)
    assert any("PSA 沒有寫處數和大小" in b and "本專案的讀法" in b for b in pr([1.0])["basis"])


# ---------------------------------------------------------------- 第 10 輪 Q-023：PSA 6、5 分的置中是 PSA 公布的，只有比 5 還偏的是顯示下限

def test_q023_psa_6_and_5_centring_rows():
    rows = {r["grade"]: (r["front"], r["back"]) for r in grade.rules_mod.load()["companies"]["PSA"]["grades"]}
    assert rows["6"] == (80, 90) and rows["5"] == (85, 90) and grade.rules_mod.load()["companies"]["PSA"]["floor"] == "≤4"
    say = lambda fl, bl=50.0: result("20990101-000001-aa01", {"front": face(centering=cen(100 - fl)), "back": face(centering=cen(100 - bl))})["verdict"]
    v = say(72.0)
    assert v["predicted"]["text"] == "6" and "置中最高只到 PSA 6（" in v["headline"]
    v = say(82.0)
    assert v["predicted"]["text"] == "≤5" and (v["predicted"]["low"], v["predicted"]["high"]) == (5, 5) and "PSA 5（" in v["headline"]
    for fl, bl in ((86.0, 50.0), (50.0, 92.0)):
        v = say(fl, bl)
        assert v["predicted"]["text"] == "≤4" and "PSA ≤4（" in v["headline"], (fl, bl, v["predicted"]["text"])


# ---------------------------------------------------------------- 第 10 輪 K-001：「看不出來」、不叫人拿手電筒、只剩「再低一分」時的「最低」

PKG = Path(grade.__file__).resolve().parent


def test_k001_no_python_sentence_asks_for_a_torch():
    bad = [str(p.name) for p in sorted(PKG.rglob("*.py")) if "手電筒" in p.read_text("utf-8")]
    assert not bad, bad
    # 修復輪 R1-1：rules/care.yaml 的確認方法也會原封不動送到頁面（result.care）
    bad = [str(p.name) for p in sorted((PKG.parent / "rules").glob("*.yaml")) if "手電筒" in p.read_text("utf-8")]
    assert not bad, bad
    for t in (grade.DOUBT_AGAIN_TEXT % 2, grade.RELIEF_SITE_TEXT % 2, grade.MIXED_SITE_TEXT % 2, sweep.RELIEF_UNSURE_TEXT):
        assert grade.FAINT_ASK in t and "肉眼看不出來" in t and "凸起或凹下" in t, t


def test_k001_a_faint_answer_on_a_candidate_is_not_a_blocker():
    d = cand("d1", 30.0, 40.0, 5.0, where="surface", zone="surface", kind="pressure mark / dent", source="sweep")
    other = cand("c-TR", 62.0, 1.0, 9.0, where="TR")
    with_d = {"front": face(), "back": face(cands=[d, other])}
    base = result("20990101-000001-aa01", {"front": face(), "back": face(cands=[other])})["verdict"]
    r = {"id": "20990101-000001-aa01", "created": "2099-01-01 00:00:01", "faces": with_d, "labels": {"back": {"d1": "faint"}}}
    r["caps"] = grade.caps(with_d)
    v = grade.verdict(r)
    assert not any(b["id"] == "d1" for b in v["blockers"] + v["weak"] + v["stains"]) and v["sites"] == base["sites"]
    for k in ("state", "headline", "reasons"):
        assert v[k] == base[k], k
    assert {k: v["predicted"][k] for k in ("text", "low", "high", "worst", "worst_text")} == \
        {k: base["predicted"][k] for k in ("text", "low", "high", "worst", "worst_text")}
    r["verdict"] = v
    f = grade.features(r)
    assert f["back_n_label_faint"] == 1 and f["back_n_label_not"] == 0


DOUBT_RC = {"every": 0.15, "dark": 0.05, "glint": 0.68, "edge_frames": 22, "dark_frames": 10, "verdict": "doubt"}


def _doubt_card(n=2, extra=()):
    """n 次掃描，背面同一個位置（47.7, 8.2）都只有掃光沒列出來的「分不出來」記號（整張卡 DOUBT_AGAIN 那一條：疑似），另外每一次都有一處確定的右上角磨白。"""
    rs = []
    for k in range(1, n + 1):
        sid = "20990101-00000%d-aa0%d" % (k, k)
        rej = {"id": "rej-%d" % k, "x_mm": 47.7 + 0.05 * k, "y_mm": 8.2, "w_mm": 1.5, "h_mm": 0.6, "zone": "surface", "kind": "pressure mark / dent",
               "strength": 3.6, "confidence": "中", "source": "sweep", "relief_check": dict(DOUBT_RC)}
        back = face(cands=[cand("c-TR-%d" % k, 62.0, 1.0, 9.0, where="TR")] + [dict(c, id="%s-%d" % (c["id"], k)) for c in extra])
        back["sweep"] = {"ok": True, "quality": {"swept_fraction": 0.95, "checkable_fraction": 0.6, "rejected": [rej]}}
        rs.append(result(sid, {"front": face(), "back": back}))
    return rs


def _relabel(r, labels):
    r["labels"] = labels
    r["verdict"] = grade.verdict(r)
    return r


def test_k001_a_faint_answer_takes_the_place_out_of_every_count_and_lists_it():
    rs = _doubt_card()
    m0 = grade.card_merge([(r["id"], r) for r in rs])
    (s,) = [s for s in m0["sites"] if s["key"] == "back-surface-x478-y082"]
    assert s["status"] == "suspect" and s["text"] == grade.DOUBT_AGAIN_TEXT % 2 and "手電筒" not in json.dumps(m0, ensure_ascii=False)
    # 兩次都按「看不出來」
    for k, r in enumerate(rs, 1):
        _relabel(r, {"back": {"rej-%d" % k: "faint"}})
    m = grade.card_merge([(r["id"], r) for r in rs])
    (fs,) = m["faint_sites"]
    assert set(fs) == {"key", "face", "zone", "where", "kind", "kind_zh", "where_zh", "x_mm", "y_mm", "seen_in", "labels", "counted", "text", "sure"}   # 和 not_sites 同一個形狀（第 12 輪加 sure）
    assert fs["key"].startswith("faint-back-surface-") and fs["counted"] is False and fs["text"] == grade.FAINT_SITE_TEXT
    assert fs["labels"] == [{"scan": rs[0]["id"], "face": "back", "id": "rej-1"}, {"scan": rs[1]["id"], "face": "back", "id": "rej-2"}]
    assert m["not_sites"] == [] and m["counts"]["faint"] == 1 and m["counts"]["suspect"] == m0["counts"]["suspect"] - 1
    (row,) = [s for s in m["sites"] if s["status"] == "faint"]
    assert row["key"] == fs["key"][len("faint-"):] and row["seen_in"] == fs["seen_in"] and row["fold"] is None
    # 整張卡的數字 = 那一處整個拿掉的數字
    gone = _doubt_card()
    for r in gone:
        r["faces"]["back"]["sweep"]["quality"]["rejected"] = []
        r["verdict"] = grade.verdict(r)
    mg = grade.card_merge([(r["id"], r) for r in gone])
    assert {k: m["predicted"][k] for k in ("text", "low", "high", "worst", "worst_text", "basis")} == \
        {k: mg["predicted"][k] for k in ("text", "low", "high", "worst", "worst_text", "basis")}
    assert {k: v for k, v in m["counts"].items() if k != "faint"} == {k: v for k, v in mg["counts"].items() if k != "faint"}
    # 「不是」和「看不出來」在同一處：只列在「看不出來」那一列（labels 只有存著「看不出來」的那一筆）
    _relabel(rs[0], {"back": {"rej-1": "not"}})
    m = grade.card_merge([(r["id"], r) for r in rs])
    assert m["not_sites"] == [] and [f["labels"] for f in m["faint_sites"]] == [[{"scan": rs[1]["id"], "face": "back", "id": "rej-2"}]]
    # 取消（拿掉「看不出來」）：回到「不是」那一列
    _relabel(rs[1], {"back": {}})
    m = grade.card_merge([(r["id"], r) for r in rs])
    assert m["faint_sites"] == [] and [n["labels"] for n in m["not_sites"]] == [[{"scan": rs[0]["id"], "face": "back", "id": "rej-1"}]]


def test_k001_a_faint_place_still_seen_by_other_scans_says_it_still_counts():
    # 第 12 輪：左上角 9.0 是照片上清楚的角磨白（確定的），「看不出來」照樣算，那一列換成 FAINT_SITE_SURE_TEXT；
    # 不是確定的（2.5，很弱）那一次按了看不出來、別次清楚看到：照舊是 FAINT_SITE_KEPT_TEXT
    for score, want in ((9.0, grade.FAINT_SITE_SURE_TEXT), (2.5, grade.FAINT_SITE_KEPT_TEXT)):
        tl = lambda cid, sc: cand(cid, 1.2, 1.1, sc, where="TL")
        rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(), "back": face(cands=[tl("t%d" % k, score if k == 1 else 9.0)])}) for k in (1, 2, 3)]
        _relabel(rs[0], {"back": {"t1": "faint"}})
        m = grade.card_merge([(r["id"], r) for r in rs])
        assert [s["status"] for s in m["sites"] if s["key"] == "back-TL"] == ["decisive"] and not any(s["status"] == "faint" for s in m["sites"])
        (fs,) = m["faint_sites"]
        assert fs["counted"] is True and fs["text"] == want and "照樣算" in fs["text"] and fs["key"] == "faint-back-TL"
        assert m["counts"]["faint"] == 1


def test_k001_d_the_worst_line_does_not_say_suspects_count_when_none_is_left():
    cs = [cand("c" + w, 1.0 if w in ("TL", "BL") else 62.0, 1.0 if w in ("TL", "TR") else 87.0, 9.0, where=w) for w in ("TL", "TR", "BR")]
    cs += [cand("s1", 30.0, 40.0, 6.0, where="surface", zone="surface", kind="scratch"),
           cand("o1", 40.0, 0.4, 5.0, where="top", zone="edge", kind="whitening", size_mm=2.0)]
    r = {"id": "20990101-000001-aa01", "faces": {"front": face(), "back": face(cands=cs)}, "labels": {"back": {"s1": "damage"}}}
    r["caps"] = grade.caps(r["faces"])
    p = grade.verdict(r)["predicted"]
    assert p["worst"] == 6 and p["worst_text"].startswith("疑似的也算進去")         # 還有一處疑似
    for lab in ("not", "faint"):                                                     # 每一處疑似都答了：只剩「再低一分」那一條
        r["labels"] = {"back": {"s1": "damage", "o1": lab}}
        p = grade.verdict(r)["predicted"]
        assert p["worst"] == 6 and p["worst_text"] == "確定的角磨損在分數邊緣、又有別種確定的問題：最低 6", p["worst_text"]
        assert not any(b.startswith("疑似的也算進去") for b in p["basis"]) and any(b.startswith("確定的問題合起來，最低 6") for b in p["basis"])


REAL_DS = Path(os.environ.get("TCG_SCANS") or Path(__file__).resolve().parent.parent / "out" / "scans")
REAL_READ = {"461a": ("no10", "6"), "927c": ("no10", "6–7"), "83d2": ("check", "看不出來"), "4173": ("no10", "最多 9"),
             "2651": ("no10", "最多 9"), "9be7": ("graded", "看不出來"), "7651": ("graded", "8–10"), "d880": ("no10", "最多 7"),
             "2bb3": ("graded", "8–10"), "c886": ("no10", "最多 8")}
needs_real = pytest.mark.skipif(not os.environ.get("TCG_REAL"), reason="卡主的真實結果：設 TCG_REAL=1（TCG_SCANS 指到一份複本）才跑")


def _real():
    db = json.loads((REAL_DS.parent / "cards.json").read_text("utf-8"))
    R = {sid: json.loads((REAL_DS / sid / "result.json").read_text("utf-8")) for c in db["cards"] for sid in c["scans"]}
    for r in R.values():
        r["caps"] = grade.caps(r["faces"])
        r["verdict"] = grade.verdict(r)
    return db, R


@needs_real
def test_q023_k001_the_ten_real_readings_and_c001_after_two_faint_answers():
    db, R = _real()
    assert {sid[-4:]: (r["verdict"]["state"], r["verdict"]["predicted"]["text"]) for sid, r in R.items()} == REAL_READ
    cards_ = {c["id"]: c["scans"] for c in db["cards"]}
    m = grade.card_merge([(sid, R[sid]) for sid in cards_["c001"]])
    assert (m["predicted"]["text"], m["predicted"]["worst"]) == ("6", 5)
    # 卡主看了兩處（K-001），都按「看不出來」：6、最低 5、還有 4 處疑似、2 處看不出來
    for key in ("back-surface-x477-y082", "back-surface-x503-y303"):
        (s,) = [s for s in m["sites"] if s["key"] == key]
        for sid, ids in s["label_ids"].items():
            for i in ids:
                R[sid].setdefault("labels", {}).setdefault("back", {})[i] = "faint"
    for sid in cards_["c001"]:
        R[sid]["verdict"] = grade.verdict(R[sid])
    m = grade.card_merge([(sid, R[sid]) for sid in cards_["c001"]])
    assert (m["predicted"]["text"], m["predicted"]["worst"], m["counts"]["faint"]) == ("6", 5, 2), m["counts"]
    assert any("還沒確認的 4 處疑似傷痕" in b for b in m["predicted"]["basis"]), m["predicted"]["basis"]   # 疑似（不算很淡的那一處）從 6 處變 4 處
    assert {s["key"] for s in m["faint_sites"]} == {"faint-back-surface-x477-y082", "faint-back-surface-x503-y303"}


# ---------------------------------------------------------------- QA 第七輪 Q-024：置中只到 9 不算第二項瑕疵（單次和整張卡）

def test_q024_centring_9_plus_one_slight_print_dot_keeps_its_range_on_the_scan_and_the_card():
    def both(c, dot):
        rs = []
        for k in (1, 2):
            dots = [cand("dot", 57.5, 87.85, 6.0, zone="edge", where="bottom", w_mm=0.93, h_mm=0.24, size_mm=0.96)] if dot else []
            r = result("20990101-00000%d-aa0%d" % (k, k), {"front": face(centering=c), "back": face(cands=dots)})
            if dot:
                _relabel(r, {"back": {"dot": "print"}})
            rs.append((r["id"], r))
        return rs[0][1]["verdict"]["predicted"], grade.card_merge(rs)["predicted"]
    for c, text, by in ((cen(left=42.0), "9", "置中"),          # 58/42，量測誤差 0.2：穩定的 9 留在 9（以前是 8）
                        (cen(left=40.0), "8–9", "置中"),        # 跨 8/9：留著範圍
                        (cen(left=45.0), "9–10", "置中")):      # 跨 9/10：留著範圍，那一句不寫成「由卡況決定」
        for p0, p1 in zip(both(c, False), both(c, True)):
            assert p0["text"] == p1["text"] == text
            assert "由%s決定" % by in p1["print_text"] and "最高 8" not in p1["print_text"]
