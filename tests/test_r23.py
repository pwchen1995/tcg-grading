"""第 23 輪：一定給一個分數（grade.best_estimate）、程式自己說得出不是傷的不算傷（damage.settle 等）。數字和候選都是手做的。"""
import copy

import numpy as np
import pytest

from tcg_grader import damage, grade, scan

PPM = 30.0


def face(lr=52.0, tb=52.0, cands=(), **kw):
    cen = {"ok": True, "lr": lr, "tb": tb, "worst": max(lr, tb), "best": min(lr, tb), "worst_sigma": 0.2, "best_sigma": 0.2, "worst_axis": "lr",
           "left_pct": lr, "right_pct": 100 - lr, "top_pct": tb, "bottom_pct": 100 - tb}
    return dict({"ok": True, "quality": {"confidence": "高"}, "centering": cen, "candidates": list(cands), "unchecked": [], "glare_percent": 0.0, "zones": {},
                 "px_per_mm": PPM, "sweep": {"ok": True, "frames_used": 20}}, **kw)


def mark(id="c1", zone="corner", where="BL", kind="whitening", score=5.0, size=2.0, cls="damage", **kw):
    x, y = {"BL": (0.5, 87.5), "TL": (0.5, 0.5), "TR": (62.5, 0.5), "BR": (62.5, 87.5), "left": (0.3, 40.0), "surface": (30.0, 40.0)}[where]
    return dict({"id": id, "zone": zone, "where": where, "kind": kind, "class": cls, "score": score, "size_mm": size, "x_mm": x, "y_mm": y,
                 "w_mm": size, "h_mm": 0.3, "source": "photo", "sources": ["photo"], "print_expected": 0.0, "glare": False}, **kw)


def judge(front, back, **kw):
    return grade.rejudge(dict({"faces": {"front": front, "back": back}, "labels": {}}, **kw))["verdict"]


GLARE = [{"where": w, "why": "glare", "text": "沒看清楚"} for w in ("TL", "TR")]


@pytest.mark.parametrize("front, back, want", [
    (face(), face(), (10, 9, 10, "中")),                                                        # 乾淨、只掃一次
    (face(unchecked=GLARE), face(), (10, 8, 10, "中")),                                          # 兩個角沒看清楚：以前是照片不足
    (face(), face(cands=[mark("s", "surface", "surface", "pressure mark / dent", 4.0)]), (10, 7, 10, "低")),   # 一處疑似壓痕
    (face(), face(cands=[mark()]), (8, 7, 8, "中")),                                             # 一個角清楚的磨白
    (face(), face(cands=[mark(size=0.9)]), (8, 7, 9, "中")),                                     # 比確認過的清楚磨白小：範圍多一分，數字不動
    (face(damage_checked=False, quality={"confidence": "低", "blurry": True}), face(), (10, 8, 10, "低")),
])
def test_always_a_number(front, back, want):
    e = judge(front, back)["estimate"]
    assert (e["grade"], e["low"], e["high"], e["confidence"]) == want
    assert e["text"] == "預估 PSA %d（信心%s，範圍 %s）" % (e["grade"], e["confidence"], e["range_text"]) and e["calibrated"] is False


def test_number_leads_and_predicted_keeps_its_meaning():
    v = judge(face(unchecked=GLARE), face())
    assert v["state"] == "check" and v["headline"].startswith(v["estimate"]["text"])
    assert v["predicted"]["low"] is None and v["predicted"]["text"] == "看不出來"      # 別的程式讀的那一欄不變


def test_no_number_only_without_a_face():
    ok, bad = face(), {"ok": False, "error": "找不到卡片", "candidates": []}
    assert judge(ok, bad)["estimate"] is None and judge(ok, bad)["state"] == "insufficient"
    assert grade.rejudge({"faces": {"front": ok}, "labels": {}})["verdict"]["estimate"] is None


def test_high_confidence_needs_two_scans_and_everything_checked():
    r = lambda **kw: grade.rejudge({"faces": {"front": face(**kw), "back": face()}, "labels": {}, "created": "2026-01-01 00:00:00"})
    two = grade.card_merge([("20260101-000000-aaaa", r()), ("20260101-000100-bbbb", r())])["estimate"]
    assert (two["grade"], two["low"], two["confidence"]) == (10, 10, "高") and not two["unchecked"]
    one = grade.card_merge([("20260101-000000-aaaa", r())])["estimate"]
    assert (one["low"], one["confidence"]) == (9, "中")


def card(n=2, **kw):
    """n 次一樣的掃描合起來的那個分數。kw 給背面。"""
    rs = [("20260101-000%d00-aaa%d" % (i, i), grade.rejudge({"faces": {"front": face(), "back": copy.deepcopy(face(**kw))}, "labels": {}, "created": "2026-01-01 00:0%d:00" % i})) for i in range(n)]
    return grade.card_merge(rs)["estimate"]


def test_unseen_edges_and_open_dots_block_high():
    """第 23 輪修復：切邊沒看清楚、還有分不出來的小點時，掃幾次都不說「高」，也列出來。"""
    sides = [{"where": w, "why": "glare", "text": "沒看清楚"} for w in ("top", "right", "bottom", "left")]
    e = card(unchecked=sides)
    assert (e["grade"], e["low"], e["confidence"]) == (10, 8, "中") and any("4 條邊沒看清楚" in t for t in e["unchecked"])
    dots = [mark("s%d" % i, "border", "left", "污漬", size=0.5, cls="stain") | {"y_mm": 10.0 + 3 * i} for i in range(20)]
    e = card(cands=dots)
    assert (e["low"], e["confidence"]) == (9, "中") and any("分不出是什麼" in t for t in e["why"])
    e = card(cands=[dict(c, **{"class": "unsure", "not_damage": "lighting", "class_text": "t"}) for c in dots])   # 收成一行的燈光：沒有一個一個確認
    assert (e["low"], e["confidence"]) == (9, "中")
    assert card(cands=[mark("x", "border", "left", "scratch-like line", 6.0, cls="unsure", not_damage="print", class_text="t")])["confidence"] == "高"   # 說得出不是傷的不算


def test_low_end_is_everything_open_being_real():
    weak = [mark("c%s" % w, where=w, glint_check={"flagged": True}) for w in ("TL", "TR", "BR", "BL")]   # 四個角都像磨白、但可能是反光
    v = judge(face(), face(cands=weak))
    assert (v["estimate"]["grade"], v["estimate"]["low"]) == (10, 6)
    assert judge(face(sweep=None), face())["estimate"]["low"] == 7                          # 壓痕沒檢查：有一處就是 7
    assert all(e["low"] <= (judge(f, b)["predicted"]["worst"] or 10) for f, b in ((face(sweep=None), face(cands=weak)), (face(), face(cands=weak)))
               for e in (judge(f, b)["estimate"],))


def test_centring_not_measured_is_only_an_upper_bound():
    e = judge(face(), face(centering={"ok": False, "reason": "x"}))["estimate"]
    assert e["at_most"] and e["text"].startswith("預估 PSA 最多 10") and e["grade"] == 10
    assert not judge(face(), face())["estimate"]["at_most"]


def test_a_suspect_the_video_also_shows_moves_the_number():
    chip = mark("e", "edge", "left", score=6.5, size=1.1)
    plain, both = (judge(face(), face(cands=[dict(chip, **kw)])) for kw in ({}, {"sweep_seen": True}))
    assert plain["estimate"]["grade"] == 10 and plain["estimate"]["low"] < 10
    e = both["estimate"]
    assert (e["grade"], e["high"]) == (8, 10) and any("掃光影片都看得到" in w for w in e["why"])
    weak = mark("w", score=2.4, sweep_seen=True)                                            # 照片上很淡的角：影片也看得到就一樣照是真的算
    assert judge(face(), face(cands=[weak]))["estimate"]["grade"] == 8 and judge(face(), face(cands=[dict(weak, sweep_seen=False)]))["estimate"]["grade"] == 10
    assert card(cands=[dict(chip, sweep_seen=True)])["grade"] == 8
    assert both["predicted"] == plain["predicted"] and both["state"] == plain["state"] == "check"   # 章的意思、別的程式讀的那一欄不變


def test_the_rules_are_wired_into_the_scan(monkeypatch, tmp_path):
    """整條 scan.run 走一次（畫的背面、假的掃光）：三條規則都要真的用到，拿掉任何一個呼叫這裡都會不過。"""
    import test_r13_measure as M
    from tcg_grader import store, sweep
    real = damage.detect
    def detect(rgb, loc, f=None, strip=None):
        out = real(rgb, loc, f, strip=strip)
        out["candidates"] = [mark("out", outside=True, class_text="t"), mark("in", "edge", "left", depth_mm=[0.0, 0.2], class_text="t"),
                             mark("off", where="TR", depth_mm=[-0.29, -0.07], rim_light=True, class_text="t")]
        out["stains"] = [mark("lamp", "border", "left", "污漬", size=0.4, cls="stain") | {"x_mm": 2.0, "y_mm": 20.0, "class_text": "t"}]
        return out
    dots = [mark("g%d" % i, "surface", "surface", sweep.KIND_UNSURE, size=0.4, cls="unsure", source="sweep", sources=["sweep"]) |
            {"x_mm": 20.0 + 2 * (i % 5), "y_mm": 40.0 + 3 * (i // 5), "class_text": "t", "view_lit": np.zeros((4, 4, 3), np.uint8), "view_flat": np.zeros((4, 4, 3), np.uint8)}
            for i in range(scan.GLITTER_MIN)]
    M._analyse(monkeypatch, tmp_path, {"face": "back", "back_design": "onepiece"})
    monkeypatch.setattr(scan.damage, "detect", detect)
    monkeypatch.setattr(scan, "_sweep_views", lambda *a: [])
    monkeypatch.setattr(scan, "_sweep", lambda *a: ({"ok": True, "warnings": [], "quality": {}, "frames_used": 30}, {"candidates": [], "stains": copy.deepcopy(dots), "glint": {}, "shown": {"in": 9.0, "off": 9.0}, "rim": []}))
    sid = store.all_ids()[0]
    (store.path(sid) / "upload" / "back_sweep.mov").write_bytes(b"")
    others = {sid[:15] + "-bb%02d" % i: {"card": {"name": "卡%d" % i, "number": str(i)}, "faces": {"back": face(cands=[mark("lamp", "border", "left", "污漬", size=0.4, cls="stain") | {"x_mm": 2.0, "y_mm": 20.0}])}}
              for i in range(6)}
    load, ids = store.load, store.all_ids
    monkeypatch.setattr(store, "load", lambda s: others.get(s) or load(s))
    monkeypatch.setattr(store, "all_ids", lambda: ids() + list(others))
    r = scan.run(sid)
    got = {c["id"]: c for c in r["faces"]["back"]["candidates"]}
    assert got["in"]["sweep_seen"] and "sweep_white" not in got["off"] and got["off"]["doubtful"]   # 整塊在外緣外面的：影片看到的可能是桌面
    why = {c["id"]: c.get("not_damage") for c in r["faces"]["back"]["candidates"]}
    assert why["out"] == "outside" and why["lamp"] == "lighting" and [why["g%d" % i] for i in range(len(dots))] == ["glitter"] * len(dots)


def test_the_video_backs_up_a_white_mark_only_when_it_stays(monkeypatch):
    """照片的角上有白。影片裡每一格都有 → shown 很高；影片裡沒有 → 不高。正面不量（可能是印刷）。"""
    import test_sweep as S
    from tcg_grader import card as card_, glint, sweep
    rng = np.random.default_rng(5)
    clean = S.make_card(rng)
    worn = clean.copy()
    yy, xx = np.mgrid[:worn.shape[0], :worn.shape[1]] / sweep.PPM - sweep.MARGIN_MM
    depth = np.minimum.reduce([xx, yy, 63 - xx, 88 - yy])
    worn[(depth >= 0) & (depth < 0.35) & (np.hypot(xx - 62, yy - 87) < 1.5)] = (235, 235, 230)
    flat = np.zeros((S.H, S.W), np.float32)
    photo, corners = S.to_camera(S.render_sweep(worn, flat, [(-200.0, -200.0)], rng, grain=0.0)[0], np.random.default_rng(1), size=(2300, 1700), ppm=24.0, tilt=0.0)
    rgb = photo.astype(np.float32) / 255
    strip = {}
    res = damage.detect(rgb, card_.locate(rgb), strip=strip)
    cid = next(c["id"] for c in res["candidates"] if c["where"] == "BR" and c["kind"] == "whitening")
    got = []
    for c in (worn, clean):
        stack = np.stack(S.render_sweep(c, flat, S.sweep_path(16), rng))
        got.append(glint.shown(stack, np.zeros(stack.shape[:3], bool), strip, sweep.PPM, sweep.MARGIN_MM)[cid])
    assert got[0] > damage.SWEEP_SURE and got[1] < damage.SWEEP_DOUBT, got


def test_centring_just_outside_keeps_the_grade_and_says_so():
    near, far = judge(face(tb=56.8), face())["estimate"], judge(face(tb=58.2), face())["estimate"]
    assert (near["grade"], near["high"]) == (9, 10) and any("大約" in w and "56.8" in w for w in near["why"])
    assert (far["grade"], far["high"]) == (9, 9)


def test_settle():
    def after(no_ref=False, face="front", **kw):
        c = mark(**kw)
        damage.settle(c, face, no_ref)
        return c["class"], c.get("not_damage"), bool(c.get("doubtful"))
    line = dict(zone="border", where="left", kind="scratch-like line")
    assert after() == ("damage", None, False)
    assert after(outside=True) == ("unsure", "outside", False)
    assert after(rim_light=True, sweep_white=1.0) == ("unsure", None, True) and after(rim_light=True, sweep_white=3.5) == ("damage", None, False)   # 影片也看得到：照傷算
    assert after(foil=True) == ("unsure", "foil", False)
    assert after(rim_light=True) == ("unsure", None, True)
    assert after(print_expected=0.87, **line) == after(ref_print=0.9, **line) == ("unsure", "print", False)
    assert after(ref_print=0.2, **line) == ("damage", None, False)
    assert after(no_ref=True, **line) == ("unsure", None, True)
    assert after(cls="stain", ref_print=0.9) == after(cls="stain", print_expected=0.9) == ("stain", None, False)
    assert after(face="back", ref_print=0.9, **line) == ("damage", None, False)           # 背面的藍框上沒有印東西
    assert after(ref_print=0.9, **dict(line, x_mm=1.5, y_mm=1.5)) == ("damage", None, False)    # 圓角外面的白底不是印刷
    assert after(no_ref=True) == ("damage", None, False)                                  # 角的磨白和有沒有官方圖無關
    assert after(source="sweep", print_expected=0.55, ref_print=0.9, **dict(line, kind="crease")) == ("damage", None, False)   # 圖案上的摺痕一樣是摺痕
    assert after(no_ref=True, source="sweep", **line) == ("damage", None, False)          # 掃光看的是凹凸，印刷沒有


def test_rim_light_rules():
    d = -0.8 + np.arange(70) / PPM
    strip = lambda lo, hi: np.repeat(((d >= lo) & (d <= hi))[:, None], 20, 1)
    assert damage._rim_light(strip(-0.35, 0.03), d, 30.0, 5.0, PPM) == {"outside": True}   # 一路亮到往外找的盡頭
    for lo, hi in ((-0.29, -0.09), (-0.26, -0.01), (-0.2, -0.03)):                         # 在量到的外緣外面一點、沒有到盡頭：外框偏一點的真磨白也這樣
        assert damage._rim_light(strip(lo, hi), d, 30.0, 5.0, PPM) == {}
    for off in np.arange(-0.10, 0.11, 0.05):                                               # 量過最靠外的真磨白（−0.27 到 0.21 mm），外框往內、往外偏 0.1 mm 都還在
        assert "outside" not in damage._rim_light(strip(max(-0.27 - off, -0.35), 0.21 - off), d, 30.0, 5.0, PPM), off
    assert damage._rim_light(strip(-0.35, 0.30), d, 30.0, 5.0, PPM) == {}                  # 咬進卡片裡
    assert damage._rim_light(strip(-0.1, 0.1), d, 20.0, 30.0, PPM) == {"rim_light": True}  # 桌面比它白、又只有一條
    assert damage._rim_light(strip(-0.1, 0.1), d, 40.0, 10.0, PPM) == {}                   # 桌面是深的：真的白
    assert damage._rim_light(strip(-0.1, 0.1), d, 20.0, 30.0, PPM, stand=30.0) == {}       # 比旁邊的切邊亮很多的一塊：是這裡特別白
    assert damage._rim_light(strip(-0.1, 0.3), d, 20.0, 30.0, PPM) == {}
    edge = np.full(400, 40.0)
    edge[395:] = edge[:5] = 70.0                                                           # 繞一圈接起來的地方
    assert damage._stand(edge, 395, 399, 0.05) == 30.0 and damage._stand(np.full(400, 70.0), 100, 140, 0.05) == 0.0
    assert damage._rim_light(strip(-0.1, 0.3), d, 40.0, 10.0, PPM, chroma=30.0) == {"foil": True}   # 比邊框還鮮豔：不是白紙


def test_explained_marks_cost_nothing_but_your_answer_wins():
    c = mark("x", "border", "left", "scratch-like line", 6.0, cls="unsure", not_damage="print", class_text="t")
    v = judge(face(cands=[c]), face())
    assert [(i["id"], i["why"]) for i in v["explained"]] == [("x", "print")] and not v["stains"] and not v["blockers"]
    assert v["estimate"]["low"] == judge(face(), face())["estimate"]["low"]
    v = judge(face(cands=[copy.deepcopy(c)]), face(), labels={"front": {"x": "damage"}})
    assert v["state"] == "no10" and not v["explained"] and v["estimate"]["grade"] == 7


def test_doubtful_mark_widens_the_range_only():
    c = mark(cls="unsure", doubtful=True, class_text=damage.RIM_LIGHT_TEXT)
    e = judge(face(), face(cands=[c]))["estimate"]
    assert (e["grade"], e["low"]) == (10, 8)


def test_glitter_needs_many():
    dots = lambda n: [mark("s%d" % i, "surface", "surface", "污漬或小凹點，分不出來", cls="unsure", source="sweep", sources=["sweep"]) for i in range(n)]
    few, many = dots(scan.GLITTER_MIN - 1), dots(scan.GLITTER_MIN) + [mark("d", "surface", "surface", "pressure mark / dent", sources=["sweep"])]
    scan._glitter(few), scan._glitter(many)
    assert not any(c.get("not_damage") for c in few)
    assert [c.get("not_damage") for c in many] == ["glitter"] * scan.GLITTER_MIN + [None]   # 壓痕不收


def test_same_place_on_many_cards_is_light(monkeypatch):
    dot = lambda x, kind="污漬", size=0.5, **kw: mark("d", "border", "left", kind, size=size, cls="stain", **kw) | {"x_mm": x, "y_mm": 20.0}
    ids = ["20260101-00%02d00-aaa%d" % (i, i) for i in range(7)]
    res = {s: {"card": {"name": "卡%d" % i, "number": str(i)}, "faces": {"back": face(cands=[dot(2.0)])}} for i, s in enumerate(ids)}
    monkeypatch.setattr(scan.store, "all_ids", lambda: ids)
    monkeypatch.setattr(scan.store, "load", res.get)
    def run(c, card="卡0"):
        r = {"card": {"name": card, "number": "0"}, "faces": {"back": face(cands=[c])}}
        scan._session_light(ids[0], r)
        return r["faces"]["back"]["candidates"][0].get("not_damage")
    assert run(dot(2.5)) == "lighting" and run(dot(9.0)) is None
    assert run(dict(dot(2.5), **{"class": "damage"})) is None                               # 傷痕不收
    assert run(dot(2.5, "scratch-like line")) is None and run(dot(2.5, "whitening")) is None and run(dot(2.5, size=3.0)) is None   # 線、白邊、大的都不收
    for s in ids[1:]:
        res[s]["faces"]["back"]["candidates"] = [dot(2.0, "scratch-like line", size=3.0)]    # 別的卡在那裡的是線：不能拿來說這個點是燈光
    assert run(dot(2.5)) is None
    for s in ids[1:]:
        res[s]["faces"]["back"]["candidates"] = [dot(2.0)]
    assert run(dot(2.5)) == "lighting"
    for s in ids[1:]:
        res[s]["card"] = {"name": "卡0", "number": "0"}                                      # 同一張卡重掃：同一個地方有是證據，不是燈光
    assert run(dot(2.5)) is None
