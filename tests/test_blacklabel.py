"""第 11 輪：整張卡的置中（重複掃描合起來，C-102）和第二段黑標檢查（B-201、B-202）。全部用手做的結果，不跑管線、不讀 out/ 或 refs/。"""
import copy
import json
import math

import pytest

from tcg_grader import blacklabel as bl
from tcg_grader import grade

FLOOR_H = lambda n: 2 * 1.2533 * 0.82 / math.sqrt(n)     # 沒有自己的標準差（每次都一樣）時的隨機半寬


def cen_w(left=3.2, right=3.2, top=3.5, bottom=3.5, near=None, thin=None, notes=None, bad=None):
    """四邊寬度 → 和 centering.measure 一樣形狀的置中。near / thin / notes = {邊: 值}；bad = 沒找到的那一邊。"""
    w = {"left": left, "right": right, "top": top, "bottom": bottom}
    sides = {s: {"ok": s != bad, "width_mm": w[s], "sigma_mm": 0.03, "near_line_mm": (near or {}).get(s), "thin_line_mm": (thin or {}).get(s),
                 "notes": list((notes or {}).get(s, []))} for s in grade.SIDES}
    lp, tp = 100 * left / (left + right), 100 * top / (top + bottom)
    lr, tb = max(lp, 100 - lp), max(tp, 100 - tp)
    return {"ok": bad is None, "confidence": "高", "lr": lr, "tb": tb, "lr_sigma": 0.2, "tb_sigma": 0.2, "left_pct": lp, "right_pct": 100 - lp,
            "top_pct": tp, "bottom_pct": 100 - tp, "worst": max(lr, tb), "best": min(lr, tb), "worst_sigma": 0.2, "best_sigma": 0.2, "sides": sides}


def share_w(share, other=3.2):
    """左邊佔 share% 的左寬（右邊 other mm，和 cen_w 的右邊一樣）。"""
    return other * share / (100 - share)


def cand(cid, x, y, score, where="TR", zone="corner", kind="whitening", **more):
    return dict({"id": cid, "x_mm": x, "y_mm": y, "w_mm": 1.0, "h_mm": 1.0, "zone": zone, "where": where, "kind": kind,
                 "class": "damage", "class_text": "", "anomaly_strength": score, "print_expected": 0.0, "score": score, "source": "photo"}, **more)


def face(centering=None, cands=(), sweep=True, ppm=30.0, unjudged=False, full_art=False):
    z = {"corners": {c: {"whitened_mm": 0.0, "judged_fraction": 1.0, "outer_unjudged_fraction": 0.0} for c in grade.CORNERS},
         "edges": {s: {"whitened_mm": 0.0, "judged_fraction": 1.0, "outer_unjudged_fraction": 0.0} for s in grade.SIDES}}
    if unjudged:
        z["corners"]["TL"]["judged_fraction"] = 0.0
    return {"ok": True, "error": None, "quality": {"confidence": "高", "confidence_reasons": [], "warn": []}, "px_per_mm": ppm,
            "centering": centering or cen_w(), "centering_manual": None, "candidates": grade.merge([list(cands)]), "unjudged": [],
            "glare_percent": 0.0, "shots": 1, "damage_checked": True, "zones": z, "full_art": full_art,
            "sweep": {"ok": True, "quality": {"swept_fraction": 0.95, "checkable_fraction": 0.6}} if sweep else None}


def result(i, front, back, slab=False, labels=None):
    sid = "20990101-0000%02d-aa%02d" % (i, i)
    r = {"id": sid, "created": "2099-01-01 00:00:%02d" % i, "faces": {"front": front, "back": back}, "labels": labels or {}}
    if slab:
        r["slab"] = {"in_slab": True, "grader": "PSA", "grade": 10, "grade_text": "10", "cert": "123456789", "cert_conflict": False,
                     "label_text": "", "confidence": "高", "faces": {}}
    r["caps"] = grade.caps(r["faces"])
    r["verdict"] = grade.verdict(r)
    return r


def card(n, front=None, back=None, **kw):
    """n 次一樣的掃描（front/back = 置中，或每次一組的清單）→ (results, merged)。"""
    fr = front if isinstance(front, list) else [front] * n
    bk = back if isinstance(back, list) else [back] * n
    res = [(r["id"], r) for r in (result(i + 1, face(fr[i]), face(bk[i]), **kw) for i in range(n))]
    return res, grade.card_merge(copy.deepcopy(res))


def row(m, key):
    return next(c for c in m["blacklabel"]["companies"] if c["key"] == key)


# ---------------------------------------------------------------- C-102：整張卡的置中

def test_reading_comes_from_the_median_width_of_each_side_and_the_spread_has_a_floor():
    rights = [3.00, 3.02, 3.10, 2.98, 3.05]
    res, m = card(5, front=[cen_w(right=r) for r in rights], back=cen_w())
    cf = m["centring"]["front"]
    med = sorted(rights)[2]
    assert cf["n"] == 5 and cf["scans"] == [sid for sid, _ in res] and cf["why"] is None
    assert cf["lr"] == pytest.approx(100 * 3.2 / (3.2 + med)) and cf["tb"] == pytest.approx(50.0)
    firsts = [100 * 3.2 / (3.2 + r) for r in rights]
    mean = sum(firsts) / 5
    sd = math.sqrt(sum((x - mean) ** 2 for x in firsts) / 4)
    assert cf["sd_lr"] == pytest.approx(sd) and cf["s_lr"] == pytest.approx(max(sd, 0.82))
    assert cf["half_lr"] == pytest.approx(2 * 1.2533 * max(sd, 0.82) / math.sqrt(5))
    assert cf["sd_tb"] == pytest.approx(0.0) and cf["s_tb"] == 0.82 and cf["half_tb"] == pytest.approx(FLOOR_H(5))
    assert cf["text"].startswith("正面 5 次掃描合起來：左右 ") and "（±" in cf["text"] and "框線" not in cf["text"]


def test_one_scan_has_no_observed_sd_and_uses_the_floor():
    _, m = card(1, front=cen_w(), back=cen_w())
    cf = m["centring"]["back"]
    assert (cf["n"], cf["sd_lr"], cf["sd_tb"], cf["s_lr"]) == (1, None, None, 0.82)
    assert cf["half_lr"] == pytest.approx(FLOOR_H(1)) and cf["text"].startswith("背面只有 1 次掃描：")


def test_a_face_with_a_side_not_found_or_not_ok_is_left_out_but_the_scan_still_counts_elsewhere():
    res = [(r["id"], r) for r in (result(1, face(cen_w(bad="top")), face()), result(2, face(), face()),
                                  result(3, dict(face(), ok=False), face()))]
    m = grade.card_merge(copy.deepcopy(res))
    assert m["centring"]["front"]["n"] == 1 and m["centring"]["front"]["scans"] == [res[1][0]]
    assert m["centring"]["back"]["n"] == 3


def test_why_slab_full_art_and_not_measured():
    _, m = card(2, front=cen_w(), back=cen_w(), slab=True)
    assert [m["centring"][f]["why"] for f in grade.FACES] == ["slab", "slab"] and m["centring"]["front"]["n"] == 0
    assert m["centring"]["front"]["text"] == "正面隔著評級盒拍的，整張卡的置中不合起來算"
    fa = face(cen_w(bad="top"), full_art=True)
    res = [(r["id"], r) for r in (result(1, fa, face()),)]
    m = grade.card_merge(copy.deepcopy(res))
    assert m["centring"]["front"]["why"] == "full_art" and m["centring"]["front"]["text"] == "正面是滿版卡，置中還沒有確定"
    res = [(r["id"], r) for r in (result(1, face(cen_w(bad="left")), face()),)]
    m = grade.card_merge(copy.deepcopy(res))
    assert m["centring"]["front"]["why"] == "not_measured" and m["centring"]["front"]["lr"] is None


def test_a_card_now_in_a_slab_still_uses_its_older_raw_scans():
    # 修復輪 R1-2：最近一次隔著評級盒，以前三次沒裝盒子：置中用那三次，句子講「沒裝盒子的」
    res = [(r["id"], r) for r in [result(i, face(cen_w(left=share_w(55.0, 3.0), right=3.0)), face()) for i in (1, 2, 3)] + [result(4, face(), face(), slab=True)]]
    m = grade.card_merge(copy.deepcopy(res))
    cf = m["centring"]["front"]
    assert m["through_slab"] and cf["why"] is None and cf["n"] == 3 and cf["lr"] == pytest.approx(55.0)
    assert cf["text"].startswith("正面 沒裝盒子的 3 次掃描合起來：")
    assert m["blacklabel"]["gate_reasons"][0] == "這張卡在評級盒裡"


def test_raw_scans_of_a_card_that_is_now_raw_ignore_an_older_slab_scan():
    res = [(r["id"], r) for r in (result(1, face(cen_w(left=4.0)), face(), slab=True), result(2, face(), face()))]
    m = grade.card_merge(copy.deepcopy(res))
    assert not m["through_slab"] and m["centring"]["front"]["n"] == 1 and m["centring"]["front"]["lr"] == pytest.approx(50.0)


@pytest.mark.parametrize("key", ["near", "thin"])
def test_a_close_second_line_adds_the_full_share_change_as_a_systematic_term(key):
    w = cen_w(left=3.2, right=3.1, **{key: {"right": 0.2}})
    _, m = card(5, front=cen_w(), back=w)
    cf = m["centring"]["back"]
    base = 100 * 3.2 / 6.3
    want = max(abs(100 * 3.2 / (3.2 + 3.1 - 0.2) - base), abs(max(100 * 3.2 / 6.5, 100 - 100 * 3.2 / 6.5) - base))
    assert cf["systematic"]["line"]["lr"] == pytest.approx(want) and cf["systematic"]["line"]["tb"] == 0.0
    assert cf["half_lr"] == pytest.approx(FLOOR_H(5) + want) and cf["half_tb"] == pytest.approx(FLOOR_H(5))
    assert "含框線取哪一條的差 %.1f" % want in cf["text"]


def test_the_step_width_term_is_the_labs_and_only_on_fronts():
    note = lambda x: "印刷框的界線有 0.30 mm 寬，比照片的模糊（0.15 mm）寬很多：邊框在哪裡結束有 ±%.2f mm 的不確定" % x
    fr = [cen_w(left=2.5, right=2.9, notes={"left": [note(x)]}) for x in (0.04, 0.06, 0.10)] + [cen_w(left=2.5, right=2.9)] * 2
    _, m = card(5, front=fr, back=fr)
    cf = m["centring"]["front"]
    ex_left = sorted([0.04, 0.06, 0.10, 0.0, 0.0])[2]                # 每一邊各次的中位數，沒有註記算 0
    t = 2.5 + 2.9
    assert cf["systematic"]["step"]["lr"] == pytest.approx(100 * 2.9 / t**2 * ex_left) and cf["systematic"]["step"]["tb"] == 0.0
    assert m["centring"]["back"]["systematic"]["step"] == {"lr": 0.0, "tb": 0.0}


def _calls(n, share, line):
    _, m = card(n, front=cen_w(), back=cen_w(left=share_w(share)))
    return bl.call(m["centring"]["back"], line)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("line", [51.0, 52.0, 60.0])
def test_calls_on_both_sides_of_each_line(n, line):
    margin = 3 * 0.82 if n < 3 else FLOOR_H(n)
    unknown = ("unknown", "few_scans" if n < 3 else "close")
    assert _calls(n, line + margin + 0.2, line) == ("outside", None)
    assert _calls(n, line + margin - 0.2, line) == unknown
    # 線內那一邊：上下那一軸是 50/50，50 + margin 也要在線內才可能整段在線內（51、52 的線只有 5 次的時候到得了）
    if line - margin - 0.2 >= 50.0:
        inside = _calls(n, line - margin - 0.2, line)
        assert inside == (("unknown", "accuracy") if line <= 52 else ("inside", None))
        assert _calls(n, line - margin + 0.2, line) == unknown
    else:
        assert _calls(n, 50.0, line) == (("unknown", "accuracy") if 50.0 + margin <= line else unknown)


def test_accuracy_never_says_inside_at_52_or_tighter_even_with_many_scans():
    assert _calls(5, 50.5, 52.0) == ("unknown", "accuracy")
    assert _calls(5, 50.0, 51.0) == ("unknown", "accuracy")
    assert _calls(5, 50.5, 52.5) == ("inside", None)


def test_two_scans_must_each_clear_the_line_by_three_s():
    # 一次 53.2、一次 55：s = 觀察到的標準差（> 0.82），每一次都要比 52 多 3 s 才算超過
    _, m = card(2, front=cen_w(), back=[cen_w(left=share_w(53.2)), cen_w(left=share_w(55.0))])
    cf = m["centring"]["back"]
    assert cf["s_lr"] == pytest.approx(cf["sd_lr"]) and cf["s_lr"] > 0.82
    assert bl.call(cf, 52.0) == ("unknown", "few_scans")
    assert bl.call(cf, 40.0) == ("outside", None)


def test_two_scans_one_clear_of_the_line_and_one_not_is_unknown():
    # 修復輪 R1-3：55 比 52 多 3 s（s = 0.82，觀察到的 0.71 比底小），54 沒有：每一次都要過才判，一次過不算
    _, m = card(2, front=cen_w(), back=[cen_w(left=share_w(55.0)), cen_w(left=share_w(54.0))])
    cf = m["centring"]["back"]
    assert cf["s_lr"] == 0.82 and 55.0 - 52.0 > 3 * 0.82 > 54.0 - 52.0
    assert bl.call(cf, 52.0) == ("unknown", "few_scans")


def test_with_one_or_two_scans_the_systematic_terms_are_added_to_three_s():
    # 修復輪 R2-9：1、2 次的時候，框線取哪一條的差（不會因為多掃而變小）也加在 3 × s 上：55.8 比 52 多 3.8 > 3 × 0.82，加上差 1.5 就不夠
    _, m = card(2, front=cen_w(), back=cen_w(left=share_w(55.8)))
    assert bl.call(m["centring"]["back"], 52.0) == ("outside", None)
    _, m = card(2, front=cen_w(), back=cen_w(left=share_w(55.8), thin={"right": 0.2}))
    cf = m["centring"]["back"]
    assert 55.8 - 52.0 < 3 * 0.82 + cf["systematic"]["line"]["lr"]
    assert bl.call(cf, 52.0) == ("unknown", "few_scans")


def test_a_convention_term_turns_an_outside_into_unknown():
    plain = cen_w(left=share_w(53.5))
    _, m = card(5, front=cen_w(), back=plain)
    assert bl.call(m["centring"]["back"], 52.0) == ("outside", None)
    _, m = card(5, front=cen_w(), back=cen_w(left=share_w(53.5), thin={"right": 0.2}))
    assert bl.call(m["centring"]["back"], 52.0) == ("unknown", "close")


def test_slab_full_art_and_not_measured_faces_are_unknown_with_their_reason():
    for why in ("slab", "full_art", "not_measured"):
        assert bl.call(bl._empty("front", why), 60.0) == ("unknown", why)


# ---------------------------------------------------------------- B-201：門

def _clean(n=3, **kw):
    res, m = card(n, front=kw.pop("front", cen_w()), back=kw.pop("back", cen_w()), **kw)
    return res, m


def test_a_clean_raw_card_with_three_scans_opens_the_gate():
    _, m = _clean()
    assert m["predicted"]["text"] == "10" and m["blacklabel"]["ran"] is True
    assert [c["key"] for c in m["blacklabel"]["companies"]] == ["BGS", "TAG"]


SINGLE = {
    "slab": (lambda m: m.update(through_slab=True), "這張卡在評級盒裡"),
    "stage1_9": (lambda m: m["predicted"].update(low=9, high=9, grade=9, text="9"), "這張卡第一段是 9"),
    "at_most_10": (lambda m: m["predicted"].update(text="最多 10"), "壓痕還沒有檢查：先補一段掃光影片"),
    "at_most_9": (lambda m: m["predicted"].update(low=5, high=9, grade=None, text="最多 9", ceiling={"text": ""}), "這張卡第一段最多 9"),
    "range": (lambda m: m["predicted"].update(low=9, high=10, grade=None, text="9–10"), "這張卡第一段是 9–10"),
    "no_grade": (lambda m: m["predicted"].update(low=None, high=None, grade=None, text="看不出來"), "這張卡第一段看不出分數"),
    "decisive": (lambda m: m["counts"].update(decisive=1), "有 1 處確定的傷"),
    "suspect": (lambda m: m["counts"].update(suspect=2), "有 2 處疑似的傷還沒確認"),
    "unseen": (lambda m: m["counts"].update(unseen=1), "有 1 個角沒看清楚"),
    "print": (lambda m: m["counts"].update(print=1), "有 1 處印刷瑕疵"),
    "full_art": (lambda m: m["centring"].update(front=bl._empty("front", "full_art")), "正面是滿版卡，置中還沒有確定"),
    "not_measured": (lambda m: m["centring"].update(back=bl._empty("back", "not_measured")), "背面的置中沒有量到：沒有一次四邊都找到印刷框"),
}


@pytest.mark.parametrize("name", sorted(SINGLE))
def test_each_single_reason_closes_the_gate(name):
    res, m = _clean()
    change, text = SINGLE[name]
    m = copy.deepcopy(m)
    change(m)
    out = bl.stage2(m, res)
    assert out == {"ran": False, "gate_reasons": [text], "gate_text": bl.GATE_LEAD + text + "。"}, out


@pytest.mark.parametrize("pattern", [(True, True, False), (True, False, False, False)])
def test_any_scan_through_a_slab_closes_the_gate_even_when_the_latest_is_raw(pattern):
    # 修復輪 R2-1：門要的是「沒有一次隔著評級盒」。最近一次沒裝盒子時，card_merge 只合沒裝盒子的那幾次，第一段照樣 10
    res = [(r["id"], r) for r in (result(i + 1, face(), face(), slab=s) for i, s in enumerate(pattern))]
    m = grade.card_merge(copy.deepcopy(res))
    assert not m["through_slab"] and m["predicted"]["text"] == "10"
    b = m["blacklabel"]
    assert b["ran"] is False and b["gate_reasons"] == ["這張卡有隔著評級盒拍的掃描"] and "companies" not in b


def test_a_face_that_was_never_judged_closes_the_gate():
    res, m = _clean()
    bad = [(sid, dict(r, faces=dict(r["faces"], back=dict(r["faces"]["back"], ok=False)))) for sid, r in res]
    assert bl.gate(m, bad) == ["背面沒有判（照片不合格、糊了或還沒拍）"]


def test_stain_and_faint_sites_do_not_close_the_gate():
    res, m = _clean()
    m = copy.deepcopy(m)
    m["counts"]["stain"] = 2
    m["faint_sites"] = [{"key": "faint-x"}]
    assert bl.stage2(m, res)["ran"] is True


def test_end_to_end_gate_closed_by_real_damage_and_by_no_sweep_and_by_slab():
    res = [(r["id"], r) for r in (result(i, face(cands=[cand("d1", 62.0, 1.0, 20.0)]), face()) for i in (1, 2, 3))]
    m = grade.card_merge(copy.deepcopy(res))
    b = m["blacklabel"]
    assert not b["ran"] and b["gate_reasons"][0] == "這張卡第一段是 %s" % m["predicted"]["text"] and "有 1 處確定的傷" in b["gate_reasons"]
    assert "companies" not in b
    res = [(r["id"], r) for r in (result(i, face(sweep=False), face(sweep=False)) for i in (1, 2, 3))]
    m = grade.card_merge(copy.deepcopy(res))
    assert m["predicted"]["text"] == "最多 10" and m["blacklabel"]["gate_reasons"] == ["壓痕還沒有檢查：先補一段掃光影片"]
    _, m = _clean(slab=True)
    assert m["blacklabel"]["gate_reasons"] == ["這張卡在評級盒裡"]
    assert m["blacklabel"]["gate_text"] == "黑標檢查沒有跑：第一段要先是 10 分，而且沒有確定或疑似的傷。這張卡在評級盒裡。"


# ---------------------------------------------------------------- B-202：各家的結果

def test_open_for_both_on_a_clean_centred_card_and_it_never_says_inside_for_tight_lines():
    _, m = _clean()
    for key in ("BGS", "TAG"):
        r = row(m, key)
        assert (r["state"], r["state_text"]) == ("open", "找不到擋住的理由") and r["reasons"][0]["kind"] == "none"
    assert any(u.startswith("正面置中量到 ") and "BGS 寫 50/50，沒有寫容許多少，本程式確認不了" in u for u in row(m, "BGS")["unchecked"])
    assert any(b.startswith("背面置中在 60/40 以內：量到 ") for b in row(m, "BGS")["basis"])
    tag = row(m, "TAG")["unchecked"]
    assert sum("這麼緊的線本程式確認不了" in u for u in tag) == 2 and not any("以內：量到" in b for b in row(m, "TAG")["basis"])
    assert m["blacklabel"]["note"] == bl.NOTE


def test_bgs_and_tag_out_on_a_front_clearly_past_51():
    _, m = _clean(front=cen_w(left=share_w(53.0)))
    assert m["predicted"]["text"] == "10"                                   # PSA 正面 55/45 以內：第一段照樣 10
    for key in ("BGS", "TAG"):
        r = row(m, key)
        assert (r["state"], r["state_text"]) == ("out", "不夠格") and r["reasons"][0]["kind"] == "centring_front"
    assert "本程式只在確定超過 51/49 時說不夠格" in row(m, "BGS")["reasons"][0]["text"]


def test_tag_out_on_a_back_past_52_while_bgs_stays_open():
    _, m = _clean(back=cen_w(left=share_w(53.5)))
    assert row(m, "TAG")["state"] == "out" and row(m, "TAG")["reasons"][0]["kind"] == "centring_back"
    assert row(m, "BGS")["state"] == "open"


def test_bgs_out_on_a_back_past_60():
    _, m = _clean(back=cen_w(left=share_w(63.0)))
    assert m["predicted"]["text"] == "10" and row(m, "BGS")["state"] == "out" and "超過 BGS 要的 60/40" in row(m, "BGS")["reasons"][0]["text"]


def test_bgs_unsure_with_one_scan_near_60_says_how_many_more_scans():
    _, m = _clean(n=1, back=cen_w(left=share_w(58.5)))
    r = row(m, "BGS")
    assert r["state"] == "unsure" and r["state_text"] == "還不能判"
    # 第 11b 輪 E-1a：只有 1 次時正面也是還不能判（正面那一條在前面）
    assert [x["kind"] for x in r["reasons"]] == ["centring_front", "centring_back"]
    assert r["reasons"][1]["text"].endswith("再掃 2 次（合起來 3 次）再判")
    assert row(m, "TAG")["state"] == "out"                                  # 58.5 比 52 多 3 s 以上：一次就夠說超過


def test_bgs_unsure_with_three_scans_too_close_to_60_says_the_tool_cannot_tell():
    # 修復輪 R2-6：只有不會因為多掃而變小的部分（這裡是框線取哪一條的差）自己就跨過線時才說「分不出」
    _, m = _clean(back=cen_w(left=share_w(59.5), thin={"right": 0.2}))
    assert bl.scans_to_settle(m["centring"]["back"], 60.0) is None
    assert row(m, "BGS")["state"] == "unsure" and row(m, "BGS")["reasons"][0]["text"].endswith("本程式分不出在線內還是線外")


@pytest.mark.parametrize("share, total", [(59.0, 5), (59.5, 17), (61.0, 5)])
def test_bgs_close_to_60_says_how_many_scans_would_settle_it(share, total):
    # 修復輪 R2-6：3 次、每次一樣（s = 0.82）：離線 1 點要 (2 × 1.2533 × 0.82 / 1)² = 4.2 → 5 次；離線 0.5 點 → 17 次。線外那一邊一樣
    # 第 11b 輪 E-2：次數是告訴你的，不是叫你「再掃幾次」
    _, m = _clean(back=cen_w(left=share_w(share)))
    assert bl.call(m["centring"]["back"], 60.0) == ("unknown", "close")
    t = row(m, "BGS")["reasons"][0]["text"]
    assert row(m, "BGS")["state"] == "unsure" and t == "背面置中量到 %s，離 60/40 太近、判不了：照現在每一次的差，合起來要掃 %d 次才分得出來（現在 3 次）" % (
        bl.pair_text(m["centring"]["back"]), total) and "再掃" not in t
    # 掃到那麼多次、每次的讀數一樣：真的分得出來（不是隨便講的數字）
    _, m5 = card(total, front=cen_w(), back=cen_w(left=share_w(share)))
    assert bl.call(m5["centring"]["back"], 60.0)[0] in ("inside", "outside")
    _, m4 = card(total - 1, front=cen_w(), back=cen_w(left=share_w(share)))
    assert bl.call(m4["centring"]["back"], 60.0) == ("unknown", "close")


def test_tag_unsure_with_two_scans_says_how_many_more_and_bgs_back_is_inside():
    _, m = _clean(n=2)
    r = row(m, "TAG")
    assert r["state"] == "unsure" and {x["kind"] for x in r["reasons"]} == {"centring_front", "centring_back"}
    assert all("再掃 1 次（合起來 3 次）" in x["text"] for x in r["reasons"])
    # 第 11b 輪 E-1a：BGS 正面只有 2 次也是還不能判；背面在 60/40 以內照樣寫在量到的那裡
    b = row(m, "BGS")
    assert b["state"] == "unsure" and [x["kind"] for x in b["reasons"]] == ["centring_front"]
    assert any(x.startswith("背面置中在 60/40 以內：量到 ") for x in b["basis"])


def test_out_beats_unsure_and_reasons_are_ordered_worst_first():
    _, m = _clean(n=2, back=cen_w(left=share_w(57.0)))
    r = row(m, "TAG")
    assert r["state"] == "out" and [x["state"] for x in r["reasons"]] == ["out", "unsure"]


def test_stain_and_faint_sites_make_both_unsure():
    res, m = _clean()
    m = copy.deepcopy(m)
    m["counts"]["stain"] = 2
    m["faint_sites"] = [{"key": "faint-a"}]
    out = bl.stage2(m, res)
    bgs, tag = out["companies"]
    assert bgs["state"] == tag["state"] == "unsure"
    assert bgs["reasons"][0]["text"] == "有 2 處疑似污漬或分不出來的小點：BGS 的 10 分表面要沒有印刷斑點。擦掉重拍，或看過以後按「不是」，再判"
    assert tag["reasons"][0]["text"].startswith("有 2 處疑似污漬或分不出來的小點：TAG 用高解析度影像看表面。")
    assert all(x["text"].endswith("本程式判不了") for x in bgs["reasons"] + tag["reasons"] if x["kind"] == "faint")


def _faint_card(source):
    """乾淨的 3 次掃描，第一次正面加一筆你按了「看不出來」的記號（source = 照片或掃光），faint_sites 指到它。"""
    res, m = _clean()
    res, m = copy.deepcopy(res), copy.deepcopy(m)
    res[0][1]["faces"]["front"]["candidates"].append(cand("fx", 30.0, 40.0, 1.0, where="center", zone="surface", kind="dent", source=source))
    m["faint_sites"] = [{"key": "faint-front-x", "labels": [{"scan": res[0][0], "face": "front", "id": "fx"}]}]
    return res, m


@pytest.mark.parametrize("source, seen", [("sweep", "掃光量到那裡有一點凸起或凹下"), ("photo", "本程式在那裡看到一點東西")])
def test_faint_sites_alone_make_both_unsure_and_say_the_tool_cannot_settle_it(source, seen):
    # 修復輪 R2-5、R2-11：只有「看不出來」（沒有污漬）也要還不能判；那一句照那一處是誰看到的講
    res, m = _faint_card(source)
    assert not m["counts"].get("stain")
    bgs, tag = bl.stage2(m, res)["companies"]
    for r, who in ((bgs, "評審"), (tag, "TAG 的高解析度影像")):
        assert r["state"] == "unsure" and [x["kind"] for x in r["reasons"]] == ["faint"]
        assert r["reasons"][0]["text"] == "有 1 處你看過、肉眼看不出來（按了「看不出來」）：%s，肉眼看不到；%s看不看得到不知道，本程式判不了" % (seen, who)
    assert "放大鏡" not in bgs["reasons"][0]["text"]                   # R2-4：Beckett 只對角和切邊寫了放大鏡


def test_folded_marks_are_mentioned_in_the_surface_basis():
    # 修復輪 R2-10：先收起來的不擋門，但要求和量到的那一句要講
    res, m = _clean()
    m = copy.deepcopy(m)
    m["counts"]["folded"] = 2
    for r in bl.stage2(m, res)["companies"]:
        assert any(b.startswith("表面：") and b.endswith("沒有找到確定或疑似的傷；另有 2 處先收起來的，沒有算進來") for b in r["basis"]), r["basis"]


def test_a_real_stain_candidate_reaches_unsure_end_to_end():
    st = cand("s1", 30.0, 2.0, 2.5, where="top", zone="border", kind="white speck", **{"class": "stain"})
    res = [(r["id"], r) for r in (result(i, face(cands=[st]), face()) for i in (1, 2, 3))]
    m = grade.card_merge(copy.deepcopy(res))
    assert m["predicted"]["text"] == "10" and m["counts"]["stain"] == 1 and m["blacklabel"]["ran"]
    assert row(m, "BGS")["state"] == "unsure" and row(m, "BGS")["reasons"][0]["kind"] == "stain"


def test_unchecked_is_worded_from_the_cards_numbers():
    res = [(r["id"], r) for r in (result(i, face(ppm=28.0 + i), face(ppm=20.5)) for i in (1, 2, 3))]
    m = grade.card_merge(copy.deepcopy(res))
    for key, look in (("BGS", "BGS 在放大鏡下看角和切邊"), ("TAG", "TAG 用高解析度影像看角和切邊")):
        u = row(m, key)["unchecked"]
        assert any("正面最清楚的一次 31 px/mm、背面最清楚的一次 20 px/mm" in x and "角和切邊上比約 0.25–0.3 mm 小的傷本程式找不到" in x
                   and x.endswith(look) for x in u), u
        for want in ("四個角和四條邊的近拍，這一版還沒有", m["dent_scope_text"], "卡面圖案裡的小記號沒有檢查", "印刷線、對焦、套色和光澤完全沒有檢查",
                     "置中只驗過同一張卡重複掃描差多少，沒有拿答案已知的卡對過準不準"):
            assert want in u, (want, u)


# ---------------------------------------------------------------- 第 11b 輪：正面和 TAG 的線、次數的句子、第二段出錯、門的句子

TAIL = "掃夠了也只說得出確定超過，不說在線內"


def _front(n, share):
    return _clean(n=n, front=cen_w(left=share_w(share)))[1]


def test_e1a_one_scan_front_53_4_is_unsure_for_both_with_the_count_the_reading_the_line_and_the_tail():
    m = _front(1, 53.4)
    fr = m["centring"]["front"]
    assert bl.call(fr, 51.0) == ("unknown", "few_scans")
    b, t = row(m, "BGS"), row(m, "TAG")
    assert b["state"] == t["state"] == "unsure"
    assert b["reasons"] == [{"kind": "centring_front", "state": "unsure", "text":
                             "正面置中只有 1 次掃描，量到 %s，判不了 51/49（BGS 寫 50/50，51/49 是本程式自己的線）：再掃 2 次（合起來 3 次）；%s" % (bl.pair_text(fr), TAIL)}]
    assert t["reasons"][0] == {"kind": "centring_front", "state": "unsure", "text":
                               "正面置中只有 1 次掃描，量到 %s，判不了 51/49：再掃 2 次（合起來 3 次）；%s" % (bl.pair_text(fr), TAIL)}
    # 沒檢查的那一句照舊
    assert "正面置中量到 %s：BGS 寫 50/50，沒有寫容許多少，本程式確認不了" % bl.pair_text(fr) in b["unchecked"]


@pytest.mark.parametrize("share, total", [(52.0, 5), (51.5, 17)])
def test_e1b_three_scans_a_little_past_51_is_unsure_for_both_and_the_count_is_information(share, total):
    # 3 次、每次一樣：52.0 離 51 一點 → (2 × 1.2533 × 0.82 / 1)² = 4.2 → 5 次；51.5 → 0.5 點 → 17 次
    m = _front(3, share)
    fr = m["centring"]["front"]
    assert bl.call(fr, 51.0) == ("unknown", "close")
    end = "、判不了：照現在每一次的差，合起來要掃 %d 次才分得出來（現在 3 次）" % total
    b, t = row(m, "BGS"), row(m, "TAG")
    assert b["state"] == t["state"] == "unsure"
    assert b["reasons"] == [{"kind": "centring_front", "state": "unsure",
                             "text": "正面置中量到 %s，比 51/49 偏一點，但在誤差內（BGS 寫 50/50，51/49 是本程式自己的線）%s" % (bl.pair_text(fr), end)}]
    assert t["reasons"] == [{"kind": "centring_front", "state": "unsure", "text": "正面置中量到 %s，比 51/49 偏一點，但在誤差內%s" % (bl.pair_text(fr), end)}]
    assert not any("再掃" in x["text"] for x in b["reasons"] + t["reasons"])
    assert any("BGS 寫 50/50，沒有寫容許多少，本程式確認不了" in u for u in b["unchecked"])
    assert any(u.startswith("正面置中量到 ") and "比 51/49 偏一點，但在誤差內分不出來" in u for u in t["unchecked"])


def test_e1c_three_scans_inside_51_but_too_close_to_confirm_stays_open_with_only_the_unchecked_sentence():
    m = _front(3, 50.6)
    assert bl.call(m["centring"]["front"], 51.0) == ("unknown", "close")
    for key in ("BGS", "TAG"):
        assert row(m, key)["state"] == "open" and row(m, key)["reasons"][0]["kind"] == "none"
    assert any("BGS 寫 50/50，沒有寫容許多少，本程式確認不了" in u for u in row(m, "BGS")["unchecked"])
    assert any(u.startswith("正面置中量到 ") and "在 51/49 以內" in u for u in row(m, "TAG")["unchecked"])


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("share", [50.0, 50.6, 51.5, 52.0, 53.4, 54.0])
def test_e1_bgs_never_reads_better_than_tag_on_the_same_front(n, share):
    m = _front(n, share)
    st = lambda key: next((x["state"] for x in row(m, key)["reasons"] if x["kind"] == "centring_front"), "open")
    assert bl._RANK[st("BGS")] >= bl._RANK[st("TAG")]
    assert bl._RANK[row(m, "BGS")["state"]] >= bl._RANK[row(m, "TAG")["state"]]


def test_e4c_tag_back_52_6_with_three_scans_says_past_the_line_never_inside():
    _, m = _clean(back=cen_w(left=share_w(52.6)))
    bk = m["centring"]["back"]
    assert bl.call(bk, 52.0) == ("unknown", "close")
    t = row(m, "TAG")
    # 離線 0.6 點：(2 × 1.2533 × 0.82 / 0.6)² = 11.7 → 12 次
    assert t["state"] == "unsure" and t["reasons"] == [{"kind": "centring_back", "state": "unsure", "text":
        "背面置中量到 %s，比 52/48 偏一點，但在誤差內、判不了：照現在每一次的差，合起來要掃 12 次才分得出來（現在 3 次）" % bl.pair_text(bk)}]
    u = [x for x in t["unchecked"] if x.startswith("背面置中量到 ")]
    assert len(u) == 1 and "比 52/48 偏一點" in u[0]
    assert not any("在 52/48 以內" in x for x in t["unchecked"] + [r["text"] for r in t["reasons"]])
    assert row(m, "BGS")["state"] == "open"                                # BGS 背面 60/40 以內、正面 50/50：沒有東西擋住


def test_e1b_past_the_line_when_more_scans_cannot_settle_it_says_the_tool_cannot_tell():
    # 框線取哪一條的差（不會因為多掃而變小）自己就比離線的距離大：本程式分不出
    _, m = _clean(back=cen_w(left=share_w(52.6), thin={"right": 0.2}))
    bk = m["centring"]["back"]
    assert bl.scans_to_settle(bk, 52.0) is None
    assert row(m, "TAG")["reasons"] == [{"kind": "centring_back", "state": "unsure",
                                         "text": "背面置中量到 %s，比 52/48 偏一點，但在誤差內：本程式分不出在線內還是線外" % bl.pair_text(bk)}]


def _hand(room):
    """每一次的差是底（0.82）、沒有不會變小的部分時，離線 room 個百分點要掃幾次：手算。"""
    return math.ceil((bl.K_SE * bl.MEDIAN_SE * bl.REPEAT_SD_FLOOR / room) ** 2)


def test_e4d_scans_to_settle_past_and_inside_the_line_pinned_by_hand():
    # 過線：左右 60.5（離 0.5 → 17 次）超過 60、上下 59.8 沒有（離 0.2 → 106 次）：只看過線的那一軸 → 17（不是 106）
    _, m = card(3, front=cen_w(), back=cen_w(left=share_w(60.5), top=3.5 * 59.8 / 40.2))
    bk = m["centring"]["back"]
    assert bl.call(bk, 60.0) == ("unknown", "close")
    assert (_hand(0.5), _hand(0.2)) == (17, 106) and bl.scans_to_settle(bk, 60.0) == 17
    # 線內：左右 59.0（離 1 → 5 次）、上下 59.5（離 0.5 → 17 次）：兩軸都要在線內 → 取大的 17（不是 5）
    _, m = card(3, front=cen_w(), back=cen_w(left=share_w(59.0), top=3.5 * 59.5 / 40.5))
    bk = m["centring"]["back"]
    assert bl.call(bk, 60.0) == ("unknown", "close")
    assert (_hand(1.0), _hand(0.5)) == (5, 17) and bl.scans_to_settle(bk, 60.0) == 17
    # 算出來比現在還少（離線 2 點只要 2 次）：最少是現在的次數 + 1
    _, m = card(5, front=cen_w(), back=cen_w(left=share_w(62.0)))
    assert _hand(2.0) == 2 and bl.scans_to_settle(m["centring"]["back"], 60.0) == 6
    # 兩軸都過線：左右 60.4（離 0.4 → 27 次）、上下 60.9（離 0.9 → 6 次）：任何一軸分得出來就夠 → 取小的 6（不是 27）
    _, m = card(3, front=cen_w(), back=cen_w(left=share_w(60.4), top=3.5 * 60.9 / 39.1))
    bk = m["centring"]["back"]
    assert bl.call(bk, 60.0) == ("unknown", "close")
    assert (_hand(0.4), _hand(0.9)) == (27, 6) and bl.scans_to_settle(bk, 60.0) == 6


def test_r11b_repair_front_past_51_on_top_bottom_only_is_unsure_for_both():
    # 修復 F3：過線的是上下那一軸，左右剛好置中，也要是還不能判（離 1 點 → 5 次）
    _, m = _clean(front=cen_w(top=3.5 * 52.0 / 48.0))
    fr = m["centring"]["front"]
    assert fr["lr"] == 50.0 and bl.call(fr, 51.0) == ("unknown", "close")
    for key in ("BGS", "TAG"):
        r = row(m, key)
        assert r["state"] == "unsure" and [x["kind"] for x in r["reasons"]] == ["centring_front"]
        assert r["reasons"][0]["text"].endswith("合起來要掃 %d 次才分得出來（現在 3 次）" % _hand(1.0))


@pytest.mark.parametrize("n, share, room", [(5, 51.6, 0.6), (3, 51.2, 0.2)])
def test_r11b_repair_the_count_sentence_uses_the_cards_own_scan_count_and_has_no_cut_off(n, share, room):
    # 修復 F3：「現在 n 次」是這張卡自己的次數；次數再大也照寫（51.2 → 106 次），不設上限
    m = _front(n, share)
    fr, total = m["centring"]["front"], _hand(room)
    assert (n, total) in ((5, 12), (3, 106))
    assert row(m, "TAG")["reasons"] == [{"kind": "centring_front", "state": "unsure", "text":
        "正面置中量到 %s，比 51/49 偏一點，但在誤差內、判不了：照現在每一次的差，合起來要掃 %d 次才分得出來（現在 %d 次）" % (bl.pair_text(fr), total, n)}]


def test_r11b_repair_bgs_few_scans_sentence_counts_the_front_not_the_back():
    # 修復 F3：3 次掃描裡正面只量到 1 次（另外兩次上面沒找到）、背面 3 次：正面那一句照正面的次數寫
    _, m = card(3, front=[cen_w(bad="top"), cen_w(bad="top"), cen_w()], back=cen_w())
    fr = m["centring"]["front"]
    assert (fr["n"], m["centring"]["back"]["n"]) == (1, 3)
    assert row(m, "BGS")["reasons"] == [{"kind": "centring_front", "state": "unsure", "text":
        "正面置中只有 1 次掃描，量到 %s，判不了 51/49（BGS 寫 50/50，51/49 是本程式自己的線）：再掃 2 次（合起來 3 次）；%s" % (bl.pair_text(fr), TAIL)}]


@pytest.mark.parametrize("share", [51.0, 51.02, 51.04])
def test_f1_a_reading_printed_as_exactly_the_line_is_never_called_past_it(share):
    # 審查 F1：句子印一位小數；印出來是 51.0/49.0 的讀數不能又說「比 51/49 偏一點」，也不能冒出幾萬次的次數
    m = _front(3, share)
    fr = m["centring"]["front"]
    assert "左右 51.0/49.0" in bl.pair_text(fr)
    for key in ("BGS", "TAG"):
        assert row(m, key)["state"] == "open" and row(m, key)["reasons"][0]["kind"] == "none"
    u = [x for x in row(m, "TAG")["unchecked"] if x.startswith("正面置中量到 ")]
    assert len(u) == 1 and "在 51/49 以內" in u[0] and "偏一點" not in u[0]


def test_f1_the_count_is_worked_from_the_printed_reading():
    # 印出來是 51.1（實際 51.06）：離線算 0.1 點 → 423 次，不是照 0.06 算的 1174 次
    m = _front(3, 51.06)
    fr = m["centring"]["front"]
    assert "左右 51.1/48.9" in bl.pair_text(fr) and (_hand(0.1), _hand(0.06)) == (423, 1174)
    assert row(m, "TAG")["reasons"][0]["text"].endswith("合起來要掃 423 次才分得出來（現在 3 次）")
    # BGS 背面印出來剛好 60.0（實際 60.02）：和剛好在線上一樣，本程式分不出
    _, m = _clean(back=cen_w(left=share_w(60.02)))
    bk = m["centring"]["back"]
    assert "左右 60.0/40.0" in bl.pair_text(bk) and bl.scans_to_settle(bk, 60.0) is None
    assert row(m, "BGS")["reasons"] == [{"kind": "centring_back", "state": "unsure",
                                         "text": "背面置中量到 %s，離 60/40 太近：本程式分不出在線內還是線外" % bl.pair_text(bk)}]


def test_tag_back_between_51_and_52_uses_the_back_line_not_the_front_line():
    # 最終檢查的漏網變異：TAG 背面的線是 52/48；51.6 在線內，不能拿正面的 51/49 來比
    _, m = _clean(back=cen_w(left=share_w(51.6)))
    t = row(m, "TAG")
    assert t["state"] == "open" and not any(x["kind"] == "centring_back" for x in t["reasons"])
    u = [x for x in t["unchecked"] if x.startswith("背面置中量到 ")]
    assert len(u) == 1 and "在 52/48 以內" in u[0]


def test_e4a_a_slabbed_card_with_suspect_and_unseen_sites_gives_only_the_slab_reason():
    res, m = _clean(slab=True)
    m = copy.deepcopy(m)
    m["counts"].update(suspect=7, unseen=5)
    out = bl.stage2(m, res)
    assert out["gate_reasons"] == ["這張卡在評級盒裡"]
    assert out["gate_text"] == "黑標檢查沒有跑：第一段要先是 10 分，而且沒有確定或疑似的傷。這張卡在評級盒裡。"


def test_e4b_two_gate_reasons_are_both_in_the_gate_text_joined_by_a_semicolon():
    res, m = _clean()
    m = copy.deepcopy(m)
    m["predicted"].update(low=9, high=9, grade=9, text="9")
    m["counts"].update(decisive=1)
    out = bl.stage2(m, res)
    assert out["gate_reasons"] == ["這張卡第一段是 9", "有 1 處確定的傷"]
    assert out["gate_text"] == bl.GATE_LEAD + "這張卡第一段是 9；有 1 處確定的傷。"


@pytest.mark.parametrize("name", ["stage2", "card_centring"])
def test_e3_a_failure_inside_stage_two_leaves_every_stage_one_field_alone(name, monkeypatch, capsys):
    res, ok = _clean()
    def boom(*a, **k):
        raise RuntimeError("第二段壞了")
    monkeypatch.setattr(bl, name, boom)
    bad = grade.card_merge(copy.deepcopy(res))
    assert bad["centring"] is None and bad["blacklabel"] is None
    strip = lambda x: {k: v for k, v in x.items() if k not in ("centring", "blacklabel")}
    assert strip(bad) == strip(ok) and set(bad) == set(ok)
    assert "RuntimeError: 第二段壞了" in capsys.readouterr().err       # 錯誤印在 stderr，不是悄悄吞掉


def test_r11b_repair_ctrl_c_inside_stage_two_is_not_swallowed(monkeypatch):
    # 修復 F3：只接住程式錯誤；按 Ctrl-C 要照樣停下來
    res, _ = _clean()
    def stop(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(bl, "stage2", stop)
    with pytest.raises(KeyboardInterrupt):
        grade.card_merge(copy.deepcopy(res))


FORBIDDEN = ("會過", "通過", "可以拿", "保證", "✓", "✔", "☑", "✅")


def _every_blacklabel():
    outs = []
    for kw in ({}, {"n": 1}, {"n": 2}, {"front": cen_w(left=share_w(53.0))}, {"back": cen_w(left=share_w(53.5))},
               {"back": cen_w(left=share_w(63.0))}, {"n": 1, "back": cen_w(left=share_w(58.5))}, {"back": cen_w(left=share_w(59.5))},
               {"slab": True}, {"back": cen_w(left=share_w(53.5), thin={"right": 0.2})}):
        res, m = _clean(**dict(kw))
        outs.append(m["blacklabel"])
        mm = copy.deepcopy(m)
        mm["counts"]["stain"], mm["faint_sites"] = 3, [{"key": "faint-a"}]
        outs.append(bl.stage2(mm, res))
    for name in SINGLE:
        res, m = _clean()
        m = copy.deepcopy(m)
        SINGLE[name][0](m)
        outs.append(bl.stage2(m, res))
    return outs


def test_no_sentence_anywhere_promises_the_label():
    outs = _every_blacklabel()
    assert {c["state"] for o in outs if o["ran"] for c in o["companies"]} == {"out", "unsure", "open"}
    for o in outs:
        blob = json.dumps(o, ensure_ascii=False)
        assert not any(w in blob for w in FORBIDDEN), blob
        if o["ran"]:
            assert all(c["state_text"] == bl.STATE_TEXT[c["state"]] and c["unchecked"] for c in o["companies"])
        else:
            assert "companies" not in o and o["gate_text"].startswith(bl.GATE_LEAD)


def test_centring_and_blacklabel_are_always_on_the_merged_card_and_stage_one_ignores_them():
    res, m = _clean(n=1, front=cen_w(left=share_w(53.0)))
    assert set(m["centring"]) == {"front", "back", "psa_text", "split_text", "split"} and "blacklabel" in m
    # 第一段不看這兩欄：拿掉以後 card_merge 其他的欄位和沒有這兩欄的時候一樣（同一個輸入算兩次）
    again = grade.card_merge(copy.deepcopy(res))
    strip = lambda x: {k: v for k, v in x.items() if k not in ("centring", "blacklabel")}
    assert strip(again) == strip(m)


def test_the_step_note_the_card_level_reading_parses_is_the_one_centering_writes():
    # 每一邊的 ± 只存在 centering.measure_side 的註記裡：那一句改了，正面的界線寬度那一項就會悄悄變成 0
    import inspect
    from tcg_grader import centering
    src = inspect.getsource(centering.measure_side)
    assert "邊框在哪裡結束有 ±{extra:.2f} mm 的不確定" in src
    assert bl.STEP_NOTE.search("邊框在哪裡結束有 ±0.07 mm 的不確定").group(1) == "0.07"
    assert '"thin_line_mm"' in src and '"near_line_mm"' in src            # 第 11 輪的約定：兩個欄位都在每一邊的 dict 裡
