"""第 13b 輪 A：閃膜佔大部分的面不算檢查過壓痕（Q-032）、格數不夠時分不出影子還是壓痕（Q-033）、光沒照到的格太少時不標反光（Q-034）。
全部用合成的影像和手寫的數字，不用真實照片。"""
import numpy as np
import pytest

import test_r13_measure as M
from tcg_grader import glint, grade, sweep
from test_qa_verdict import cand, face, result

corner_wear = M.corner_wear                                                 # fixture


# ---------------------------------------------------------------- Q-032：反光掃滿了，可是大部分是閃膜

def foil(swept=0.199, foil_=0.79, chk=0.012, **q):
    return dict(face(), sweep={"ok": True, "frames_used": 64, "quality": dict(
        {"frames_used": 64, "swept_fraction": swept, "foil_fraction": foil_, "checkable_fraction": chk, "not_lit": []}, **q)})


FOIL_TEXT = "正面有 79% 是會變色的閃膜（或被手指擋住），掃光在那裡判不了壓痕；反光真的掃過、不是閃膜的只有約 19%（要 90%）：這一面的壓痕、指甲痕當成沒有檢查（有印刷圖案的地方也判不了，兩樣都扣掉，判得了的約 1%）"


def test_q032_a_face_that_is_mostly_foil_is_not_a_dent_check():
    r = result("20990101-000001-aa01", {"front": foil(), "back": face()})
    v, p = r["verdict"], r["verdict"]["predicted"]
    assert grade.sweep_partial(r["faces"]["front"]) and grade.no_dent_check(r["faces"], ["front", "back"]) == ["front"]
    assert (p["text"], p["grade"]) == ("最多 10", None) and p["worst"] < 10 and p["worst_text"]           # 以前是「10」
    assert FOIL_TEXT in [x["text"] for x in v["reasons"]] and FOIL_TEXT in [n["text"] for n in v["note_items"]]
    assert "壓痕沒有檢查（正面有 79% 是閃膜，反光真的掃過、不是閃膜的只有約 19%（要 90%））" in v["headline"]
    assert any("正面有 79% 是閃膜，反光真的掃過、不是閃膜的只有約 19%（要 90%），壓痕沒檢查，當成可能有壓痕" in b for b in p["basis"]), p["basis"]
    assert "正面" not in (v["dent_scope_text"] or "")
    did = [n["text"] for n in v["note_items"] if "掃光影片只在正面" in n["text"]]
    assert did and all("這一面的壓痕當成沒有檢查" in t for t in did)
    m = grade.card_merge([(r["id"], r)])
    assert m["unchecked_text"] == FOIL_TEXT and m["predicted"]["text"] == "最多 10"
    said = [x["text"] for x in v["reasons"]] + [m["unchecked_text"]]
    assert not any("重拍" in t or "再掃" in t for t in said if "閃膜" in t)                               # 閃膜重掃也一樣


@pytest.mark.parametrize("swept,partial", [(sweep.MIN_COVERED - 0.001, True), (sweep.MIN_COVERED, False)])
def test_q032_the_existing_number_decides_on_the_share_without_foil(swept, partial):
    d = foil(swept, 1 - swept, 0.25)
    assert grade._covered(d) == pytest.approx(1.0) and grade.sweep_partial(d) is partial
    assert grade.no_dent_check({"front": d}, ["front"]) == (["front"] if partial else [])


def test_q032_unswept_card_still_asks_for_another_sweep_and_foil_never_does():
    short, full = foil(0.5, 0.2, 0.2), foil(0.7, 0.3, 0.2)
    assert "反光只掃過約 50%（加上閃膜約 20%，一共約 70%）" in grade.dent_text(["front"], {"front": short}) and "重拍" in grade.dent_text(["front"], {"front": short})
    assert "重拍" not in grade.dent_text(["front"], {"front": full}) and "有 30% 是會變色的閃膜" in grade.dent_text(["front"], {"front": full})


def test_q032_the_card_uses_the_sweep_that_judged_most_and_a_checked_one_wins():
    r = lambda k, f: result("20990101-00000%d-aa0%d" % (k, k), {"front": f, "back": face()})
    a, b, ok = r(1, foil(0.3, 0.7, 0.05)), r(2, foil(0.4, 0.6, 0.33)), r(3, foil(0.95, 0.05, 0.3))
    for pair in ((a, b), (b, a)):
        m = grade.card_merge([(x["id"], x) for x in pair])
        assert "有 60% 是會變色的閃膜" in m["unchecked_text"] and "只有約 40%（要 90%）" in m["unchecked_text"] and "約 33%" in m["unchecked_text"]
        assert m["predicted"]["text"] == "最多 10"
    m = grade.card_merge([(x["id"], x) for x in (b, ok)])
    assert m["unchecked_text"] is None and m["predicted"]["text"] == "10"
    front = m["dent_coverage_text"].split("。")[0]                                                        # 講算檢查過的那一次，不說這一面當成沒有檢查
    assert "約 30%" in front and "沒有檢查；" not in front and "當成沒有檢查" not in front and "正面約 30%" in m["dent_scope_text"]


def test_q032_foil_elsewhere_does_not_undo_a_look_at_the_spot():
    """影子那一處：別次的掃光真的照到那一格就算照到，和那一面別的地方有沒有閃膜無關。"""
    a = result("20990101-000001-aa01", {"front": face(cands=[M._shade("s1")]), "back": face()})
    b = result("20990101-000002-aa02", {"front": foil(0.8, 0.2, 0.25, coverage={"cell_mm": 4.0, "looked": [[True] * 16] * 22}), "back": face()})
    assert grade.card_merge([(x["id"], x) for x in (a, b)])["shade"][0]["checked_in"] == [b["id"]]


# ---------------------------------------------------------------- Q-033：格數不夠，量不出位置有沒有在動

def _few(n_edge):
    """縮 4 倍的 60×60 一小塊：前 n_edge 格在反光邊緣、看得到一條固定的直線，其他格沒反光。"""
    n, h, w = 24, 60, 60
    edge = np.arange(n) < n_edge
    pooled = np.random.default_rng(3).normal(0, 0.1, (n, h, w)).astype(np.float32)
    pooled[edge, 20:40, 30] += 5.0
    mask = np.ones((h, w), bool)
    rel = {"scales": [{"pooled": pooled.astype(np.float16), "shrink": sweep.QUARTER, "mask": mask}], "occ": np.zeros((n, h, w), bool),
           "glare": np.where(edge[:, None, None], 0.03, 0.0).astype(np.float32) * np.ones((n, h, w), np.float32),
           "fringe": np.broadcast_to(edge[:, None, None], (n, h, w)), "zs": np.zeros((h, w))}
    c = {"class": "damage", "kind": "crease", "_region": ((slice(20, 40), slice(30, 31)), np.ones((20, 1), bool))}
    return sweep._relief_check([c], rel), c["relief_check"]


def test_q033_too_few_frames_never_confirms_a_dent():
    (keep, doubt, gone), chk = _few(sweep.MOVE_FRAMES)
    assert keep and not doubt and chk["shade"] is None and chk["moves"] is not None
    (keep, doubt, gone), chk = _few(sweep.MOVE_FRAMES - 1)
    assert not keep and len(doubt) == 1 and not gone
    assert chk["moves"] is None and chk["shade"] == "frames" and chk["verdict"] == "doubt"


def test_q033_the_rim_reason_comes_first(monkeypatch):
    monkeypatch.setattr(sweep, "_rim_share", lambda *a: sweep.RIM_SHARE)
    assert _few(sweep.MOVE_FRAMES - 1)[1]["shade"] == "rim"


def _frames(k, **more):
    c = M._shade("f%d" % k, "frames", **more)
    return result("20990101-00000%d-aa0%d" % (k, k), {"front": face(cands=[c]), "back": face()})


FRAMES_TEXT = "正面左邊有 1 段，影片在那裡的格數不夠，分不出是影子還是壓痕：先當成沒有檢查，請再掃一次光"


def test_q033_it_is_said_as_not_checked_with_its_own_reason():
    v = _frames(1)["verdict"]
    assert not v["blockers"] and not v["stains"] and [s["id"] for s in v["shade"]] == ["f1"]
    assert [x["text"] for x in v["reasons"] if x["ids"] == ["f1"]] == [FRAMES_TEXT] and v["state"] == "check"
    assert sweep.SHADE_TEXT["frames"] == "影片在這一段的格數不夠，分不出是卡邊的影子還是壓痕：先當成沒有檢查，請再掃一次光"
    both = grade.shade_text([("front", M._shade("a")), ("front", M._shade("b", "frames", y=20.0))])
    assert both == "正面左邊有 1 段亮暗像是影子或反光，掃光分不出是不是壓痕：那裡的壓痕當成沒有檢查；" + FRAMES_TEXT


def test_q033_seen_twice_is_still_not_damage_and_does_not_vouch_for_another_scan():
    a, b = _frames(1), _frames(2)
    m = grade.card_merge([(x["id"], x) for x in (a, b)])
    assert not [s for s in m["sites"] if s["ids"]] and m["counts"]["suspect"] == 0 and m["shade"][0]["text"] == FRAMES_TEXT
    dent = cand("d1", 1.0, 80.0, 9.0, where="left", zone="border", kind="pressure mark / dent", source="sweep")
    d = result("20990101-000003-aa03", {"front": face(cands=[dent]), "back": face()})
    (s,) = [s for s in grade.card_merge([(x["id"], x) for x in (a, d)])["sites"] if s["ids"]]
    assert s["status"] == "suspect" and s["unseen_in"] == [a["id"]] and s["not_seen_in"] == []


# ---------------------------------------------------------------- Q-034：光沒照到的格太少，不說是反光

def _white_in(stack, clean, loc, white):
    """clean 的格裡，white 那幾格換成看得到白的樣子（stack 做的），像真的磨白在某些格看不清楚。"""
    st, out = M._stack(clean, loc, len(white))
    st[white] = stack[0]
    return st, out


def test_q034_real_wear_is_not_called_a_glint_on_a_handful_of_frames(corner_wear):
    """d880 正面右上角的樣子：真的磨白有一半的格看不清楚；只抽到 8–23 格時會剛好都是看不清楚的，以前就標成反光。"""
    img, clean, loc, strip, cid = corner_wear
    white, _ = M._stack(img, loc, 1)
    seen = np.arange(40) % 2 == 0                                              # 40 格裡 20 格看得到白
    look = lambda w: glint.check(*_white_in(white, clean, loc, w), strip, sweep.PPM, sweep.MARGIN_MM)[cid]
    assert not look(seen)["flagged"]                                           # 全部的格：不是反光
    for n, k in ((8, 3), (9, 4), (23, 11)):                                    # 抽到的裡面看得到白的剛好不到一半
        part = look(np.arange(n) < k)
        assert not part["flagged"] and part == {"frames": n, "flagged": False, "hint": glint.TOO_FEW % n}


def test_q034_a_real_glint_with_enough_frames_is_still_flagged(corner_wear):
    _, clean, loc, strip, cid = corner_wear
    g = glint.check(*M._stack(clean, loc, glint.MIN_DARK), strip, sweep.PPM, sweep.MARGIN_MM)[cid]
    assert g["flagged"] and "hint" not in g


def test_q034_the_mark_stays_counted_and_carries_the_hint():
    chk = {"frames": 12, "flagged": False, "hint": glint.TOO_FEW % 12}
    assert "再掃一次光" in chk["hint"] and "照磨白算" in chk["hint"]
    plain, few = (result("20990101-000001-aa01", {"front": face(cands=[dict(M.cand("w1", 62.0, 1.0, 5.0, where="TR"), **x)]), "back": face()}) for x in ({}, {"glint_check": chk}))
    assert not grade.undecided(few["faces"]["front"]["candidates"][0]) and few["verdict"]["blockers"]
    assert few["verdict"]["predicted"] == plain["verdict"]["predicted"]
