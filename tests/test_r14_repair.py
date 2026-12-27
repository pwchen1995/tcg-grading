"""第 14 輪修復：五位審查找到的問題，一個問題至少一個「修之前會失敗」的測試。
全部用合成的圖和手做的結果；官方圖的下載用假的抓取。執行：python -m pytest -q tests/test_r14_repair.py"""
import copy
import json

import cv2
import numpy as np
import pytest

import test_cards as C
from test_app import full_art
from test_qa_verdict import cand, cen, face, result
from test_r14_judge import _c, _m
from test_r14_measure import CDN, JA, OP, art, axes_cen, bare, frame, front, http_error, moved, picture, shoot, web  # noqa: F401  （web 是 fixture）
from tcg_grader import blacklabel, card, cards, centering, damage, frameless, grade, reference, rules, scan

root = C.root
GONE = {"left": (0, 0), "right": (0, 0), "top": (0, 0), "bottom": (0, 0)}
FORBIDDEN = ("會過", "通過", "保證", "可以拿", "有機會拿")


def fa(c):
    return dict(face(centering=c), full_art=True)


# ---------------------------------------------------------------- C-1、C-2：圖案裡的線不是印刷框

def lines(tex, left, right):
    """整張圖的左右各一條很清楚的直線（圖案的一部分）：外面不是單一顏色，離邊不一樣遠。"""
    out = tex.copy()
    x0, x1 = int(left * 25), out.shape[1] - int(right * 25)
    out[:, :x0] = out[:, :x0] * 0.3 + 0.65
    out[:, x1:] = out[:, x1:] * 0.3 + 0.65
    return out


def test_lines_inside_the_artwork_are_not_a_frame_and_never_count():
    """沒有框的卡，左右「找到」兩條圖案裡的線、上下沒有：以前直接算進分數（PSA 上限），現在不算。"""
    img, loc = shoot(lines(art(), 1.6, 3.4))
    m = centering.measure(img, loc)
    assert m["sides"]["left"]["ok"] and m["sides"]["right"]["ok"] and not m["ok"]          # 前提：找線的真的停在那兩條上
    c = front(img, loc)
    assert grade.cap_axes(c) == [] and c["axes"]["lr"]["use"] == "none", c["axes"]["lr"]


def test_a_real_frame_on_one_axis_counts_when_the_picture_agrees(tmp_path):
    tex = frame(art(), (2.3, 2.7, 2.5, 2.5), {"top": (0, 0), "bottom": (0, 0)})
    img, loc = shoot(tex)
    r = front(img, loc, [picture(tmp_path / "p.png", tex)])["axes"]["lr"]                    # 第 14b 輪 G-1：沒有圖的只給人看（tests/test_r14b.py）
    assert r["use"] == "cap" and abs(r["pct"] - 46.0) < 0.6


def test_a_picture_whose_own_lines_are_far_off_centre_is_not_treated_as_framed(tmp_path):
    """官方圖自己的「框」偏 0.9 mm：那是圖案裡的線，不是框。比得出來的只給人看。"""
    tex = frame(art(), (1.6, 3.4, 2.5, 2.5), {"top": (0, 0), "bottom": (0, 0)})
    e = picture(tmp_path / "p.png", tex)
    assert frameless.load_picture(e["path"])["frame"]["lr"] is None
    ok = picture(tmp_path / "q.png", frame(art(), (2.35, 2.65, 2.5, 2.5), {"top": (0, 0), "bottom": (0, 0)}))
    assert frameless.load_picture(ok["path"])["frame"]["lr"]["mm"] == pytest.approx(-0.15, abs=0.04)


def test_an_uneven_frame_in_the_picture_is_taken_into_account(tmp_path):
    """官方圖自己的框左右差（偏 −0.2 mm）：讀數 = 照片和圖差多少 + 圖自己偏多少，不是直接當成圖是置中的。"""
    tex = frame(art(), (2.3, 2.7, 2.5, 2.5), {"top": (0, 0), "bottom": (0, 0)})
    img, loc = shoot(moved(art(), 0.25, 0.0))
    r = front(img, loc, [picture(tmp_path / "f.png", tex)])["axes"]["lr"]
    assert r["source"] == "picture_frame" and abs(r["mm"] - 0.05) < 0.08, r


def test_a_piece_of_frame_that_disagrees_with_the_picture_is_only_shown(tmp_path):
    """照片裡「一段框」說偏 −0.5 mm，官方圖說印刷沒有偏：不知道哪個對，只給人看，不進上限。"""
    tex = frame(art(), (2.0, 3.0, 2.5, 2.5), {"top": (0, 0), "bottom": (0, 0), "left": (30, 55), "right": (30, 55)})
    img, loc = shoot(tex)
    assert front(img, loc)["axes"]["lr"]["source"] == "partial"
    r = front(img, loc, [picture(tmp_path / "a.png", art())])["axes"]["lr"]
    assert (r["use"], r["why"]) == ("show", "disagree") and "對不起來" in r["text"] and "None" not in r["text"], r


def test_a_back_with_only_one_axis_counts_only_when_its_width_is_known(monkeypatch):
    side = lambda w: {"ok": True, "width_mm": w, "sigma_mm": 0.03, "edge_sigma_mm": 0.02, "candidates": [], "notes": [], "confidence": "高"}
    bad = {"ok": False, "candidates": [], "reason": "x"}
    m = {"ok": False, "reason": "x", "sides": {"left": side(2.9), "right": side(3.3), "top": bad, "bottom": bad}}
    monkeypatch.setattr(centering, "measure", lambda *a, **k: copy.deepcopy(m))
    monkeypatch.setattr(centering, "soft_back", lambda *a, **k: {"ok": False})
    got = {d: frameless.back(None, {}, d)["axes"]["lr"]["use"] for d in ("pokemon-en", "onepiece", None)}
    assert got == {"pokemon-en": "cap", "onepiece": "none", None: "none"}


# ---------------------------------------------------------------- C-3、C-4：章和原因

def test_a_full_art_card_with_both_axes_counted_is_still_not_clear():
    c = axes_cen((50.5, "cap", "partial"), (50.5, "cap", "picture_frame"))
    v = result("s01", {"front": fa(c), "back": face()})["verdict"]
    assert v["state"] == "check" and "沒有記號不代表乾淨" in v["headline"] + v["reason"], v["headline"]


def test_the_open_direction_is_said_before_the_borderline_and_the_borderline_names_what_was_counted():
    c = axes_cen((46, "cap", "partial"), (75, "show", "picture"))
    c["lr_sigma"] = c["axes"]["lr"]["sigma"] = 1.2
    for f in (fa(c), full_art(blocked=())):
        f["centering"] = c
        v = result("s01", {"front": f, "back": face(centering=cen(52.0))})["verdict"]
        said = [r["text"] for r in v["reasons"]] if "reasons" in v else (v["headline"] + v["reason"]).split("；")
        text = "\n".join(said)
        assert "正面的置中還沒有確定（只有左右算進分數）" in text, text
        assert "置中在 PSA 10 的範圍內" not in text                                   # 沒有確定的方向不能一起說在範圍內
        if "門檻邊緣" in text:
            assert "只有正面左右" in text and text.index("還沒有確定") < text.index("門檻邊緣")


# ---------------------------------------------------------------- C-5：最差情況看兩個方向各自的誤差

def test_the_worst_case_uses_the_error_of_each_direction():
    R = rules.load()
    one = {"lr": 54.0, "tb": 53.9, "lr_sigma": 0.3, "tb_sigma": 1.2, "worst": 54.0, "best": 53.9, "worst_sigma": 0.3, "best_sigma": 1.2}
    back = {"lr": 50.0, "tb": 50.0, "lr_sigma": 0.3, "tb_sigma": 0.3, "worst": 50.0, "best": 50.0, "worst_sigma": 0.3, "best_sigma": 0.3}
    p = rules.centering_caps(R, one, back)["PSA"]
    assert p["grade"] == "10" and p["worst_case"] != "10" and p["borderline"]            # 53.9 + 2 × 1.2 = 56.3，超過 55
    same = {k: v for k, v in one.items() if k in ("worst", "best", "worst_sigma", "best_sigma")}
    assert rules.centering_caps(R, same, back)["PSA"]["worst_case"] == "10"               # 沒有兩個方向的舊格式：照舊


# ---------------------------------------------------------------- C-6：幾次差很多時不能變成很有把握

def test_scans_that_disagree_keep_an_error_as_wide_as_the_disagreement():
    a, b = (axes_cen((p, "cap", "partial"), (50, "cap", "partial"))["axes"] for p in (45, 55))
    m = frameless.merge([a, b])
    assert m["lr"]["pct"] == 50 and m["lr"]["sigma"] >= 5 and m["lr"]["sigma_mm"] >= 0.25 and m["lr"]["limits"]["55"] == "unknown"
    assert m["tb"]["sigma"] == a["tb"]["sigma"]


# ---------------------------------------------------------------- C-7：整張卡用哪一次

def test_a_scan_with_a_whole_frame_wins_over_a_sharper_scan_measured_by_picture():
    whole = dict(axes_cen((52, "cap", "frame"), (52, "cap", "frame")))
    pic = axes_cen((58, "cap", "partial"), (52, "cap", "picture_frame"))
    a = result("20990101-000001-aa01", {"front": dict(face(centering=whole), px_per_mm=20.0), "back": face()})
    b = result("20990101-000002-aa02", {"front": dict(face(centering=pic), px_per_mm=40.0), "back": face()})
    m = grade.card_merge([(r["id"], r) for r in (a, b)])
    assert any("左右 52.0/48.0" in t for t in m["predicted"]["basis"]), m["predicted"]["basis"]


# ---------------------------------------------------------------- C-8：寬高比不對時每一級的誤差都要變大

def test_an_outline_with_a_wrong_shape_widens_every_rung(tmp_path):
    img, loc = bare()
    e = [picture(tmp_path / "p.png", art())]
    a, b = front(img, loc, e)["axes"]["tb"], front(img, dict(loc, aspect_err=0.016), e)["axes"]["tb"]
    assert a["sigma_mm"] == 0.19 and b["mm"] == a["mm"] and b["sigma_mm"] == pytest.approx(np.hypot(0.19, centering.aspect_off(dict(loc, aspect_err=0.016), "tb") / 2)) and b["sigma_mm"] > 0.25


# ---------------------------------------------------------------- C-11：左右、上下各從一次掃描來

def test_each_axis_from_another_scan_is_settled_and_does_not_open_the_black_label_check():
    one = result("20990101-000001-aa01", {"front": fa(axes_cen((50.4, "cap", "partial"), (0, "none", None))), "back": face()})
    two = result("20990101-000002-aa02", {"front": fa(axes_cen((0, "none", None), (50.6, "cap", "partial"))), "back": face()})
    rs = [(r["id"], r) for r in (one, two)]
    m = grade.card_merge(rs)
    t = m["centring"]["front"]["text"]
    assert "還沒有確定" not in t and "每個方向用各次的中間值" in t and m["predicted"]["centring_text"] is None
    assert not m["blacklabel"]["ran"] and any("不同次掃描" in x for x in blacklabel.gate(m, rs))
    single = result("20990101-000003-aa03", {"front": fa(axes_cen((50.4, "cap", "partial"), (50.6, "cap", "partial"))), "back": face()})
    assert "還沒有確定" not in grade.card_merge([(single["id"], single)])["centring"]["front"]["text"]


# ---------------------------------------------------------------- P-4：海賊王的圖只給人看

def test_a_one_piece_picture_never_reaches_the_cap(tmp_path):
    tex = frame(art(), (2.5, 2.5, 2.5, 2.5), {"top": (0, 0), "bottom": (0, 0)})
    img, loc = shoot(moved(art(), 0.25, 0.0))
    e = [picture(tmp_path / "op.png", tex)]
    assert front(img, loc, e)["axes"]["lr"]["use"] == "cap"
    r = front(img, loc, e, "onepiece")["axes"]["lr"]
    assert (r["source"], r["use"]) == ("picture", "show")


# ---------------------------------------------------------------- P-5：空白的圖

def test_an_empty_picture_among_the_printings_does_not_break_the_face(tmp_path):
    img, loc = bare()
    good = picture(tmp_path / "good.png", art())
    cv2.imwrite(str(tmp_path / "flat.png"), np.full((1024, 734, 3), 200, np.uint8))
    (tmp_path / "junk.png").write_bytes(b"not a picture")
    bad = [{"id": n, "path": tmp_path / (n + ".png"), "sample": False} for n in ("flat", "junk")]
    assert front(img, loc, bad + [good])["picture"]["id"] == "good"
    assert {r["use"] for r in front(img, loc, bad)["axes"].values()} == {"none"}


def test_a_sixteen_bit_picture_reads_like_the_eight_bit_one(tmp_path):
    img, loc = bare()
    e = picture(tmp_path / "a.png", art())
    im = cv2.imread(str(e["path"]), cv2.IMREAD_UNCHANGED)
    cv2.imwrite(str(tmp_path / "b.png"), im.astype(np.uint16) * 257)
    b = dict(e, id="b", path=tmp_path / "b.png")
    assert front(img, loc, [b])["axes"]["lr"]["mm"] == pytest.approx(front(img, loc, [e])["axes"]["lr"]["mm"], abs=0.01)


FLAT = cv2.imencode(".png", np.full((8, 6, 3), 200, np.uint8))[1].tobytes()


def test_only_usable_pictures_are_kept_and_none_at_all_is_a_failed_lookup(web):  # noqa: F811
    calls, pages, png = web
    pages["cards/OP13-012"] = ('<img class="card x" src="%sone-piece/OP13/OP13-012_EN.webp"><a href="/cards/OP13-012?v=1">' % CDN).encode()
    pages["OP13-012_EN.webp"], pages["OP13-012_p1_EN.webp"] = png, FLAT
    got, why = reference.pictures(None, None, OP)
    assert why is None and [e["id"] for e in got] == ["limitless_OP13-012_EN"]
    pages["cards/jp/S8b/234"] = ('<img class="card shadow" alt="" src="%stpc/S8b/S8b_234_R_JP_LG.png">' % CDN).encode()
    pages["S8b_234_R_JP_LG.png"] = FLAT
    assert reference.pictures(None, None, JA) == ([], "lookup_failed") and "S8b/234" not in json.loads((reference.REFS / "limitless.json").read_text())


# ---------------------------------------------------------------- P-6：英文卡沒有圖的原因

def test_an_english_card_says_why_there_is_no_picture(monkeypatch):
    for official, why in (({"lookup": "failed", "misread": False}, "lookup_failed"), ({"lookup": "done", "misread": True}, "no_match"), ({"lookup": "done", "misread": False}, "no_picture")):
        monkeypatch.setattr(reference, "_memo", lambda *a: {"official": official})
        assert reference.pictures(None, None, {"game": "pokemon-en", "number": "1/99"}) == ([], why)


# ---------------------------------------------------------------- P-8：圖被裁過

@pytest.mark.parametrize("side", ["right", "bottom"])
def test_a_picture_cropped_on_one_side_gives_no_reading(tmp_path, side):
    """官方圖只裁掉一邊 0.9 mm：左右、上下的比例差 1.0–1.5%，以前照樣讀出偏 0.45 mm。"""
    img, loc = bare(0.0, 0.0)
    e = picture(tmp_path / "c.png", art())
    im = cv2.imread(str(e["path"]), cv2.IMREAD_UNCHANGED)[..., :3]
    h, w = im.shape[:2]
    im = im[:, : int(w * (1 - 0.9 / 63))] if side == "right" else im[: int(h * (1 - 0.9 / 88))]
    cv2.imwrite(str(e["path"]), im)
    c = front(img, loc, [e])
    assert {r["use"] for r in c["axes"].values()} == {"none"}, c["axes"]


def test_the_clear_rim_of_a_picture_can_be_wider_than_five_pixels(tmp_path):
    e = picture(tmp_path / "rim.png", art())
    im = cv2.copyMakeBorder(cv2.imread(str(e["path"]), cv2.IMREAD_UNCHANGED), 0, 0, 12, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    x0, _, x1, _ = frameless._bounds(im)
    assert abs(x0 - 12) < 0.3 and abs(x1 - 746) < 0.3


# ---------------------------------------------------------------- P-9：圖的大小不對，照片的框照樣算

def test_a_framed_front_keeps_its_reading_when_the_picture_size_does_not_fit(tmp_path):
    """官方圖的大小和照片對不上、外緣鏡射以後沒有動：不說外緣不可靠，也不說沒有框；照片裡的框照樣給讀數，但不知道是圖還是外緣不對，不算進分數。"""
    tex = frame(art(), (2.9, 2.3, 2.5, 2.8))
    img, loc = shoot(tex)
    c = front(img, loc, [picture(tmp_path / "wide.png", moved(tex, 0, 0, 0.96))])
    lr = c["axes"]["lr"]
    assert c["flip"]["ok"] and grade.cap_axes(c) == [] and (lr["source"], lr["use"], lr["why"]) == ("frame", "show", "scale")
    assert lr["pct"] == centering.measure(img, loc)["left_pct"] and "對不上" in lr["text"] and "外緣不可靠" not in c["reason"] and "找不到印刷框" not in c["reason"]


# ---------------------------------------------------------------- P-10：被拒絕就停

def _guessing(monkeypatch, error):
    asked = []

    def fetch(*a):
        asked.append(a)
        raise error
    entry = {"id": "tst-150", "name": "Official Mon", "number": "150/217", "file": "x.png"}
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "_missed", set())
    monkeypatch.setattr(reference, "_guess_fetched", [0])
    monkeypatch.setattr(reference, "fetch_card", fetch)
    monkeypatch.setattr(reference, "_guesses", lambda n: ["151/217", "152/217", "153/217"])
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc, c={"img": np.zeros((8, 8, 3), np.float32)}: c)
    monkeypatch.setattr(reference, "_index", lambda: {"k": entry})
    monkeypatch.setattr(reference, "_ref_of", lambda e: {"target": {"patches": [0] * 100}})
    monkeypatch.setattr(reference, "_align", lambda img, t: None)
    reference.official(None, None, {"face": "front", "name": None, "number": "150/217", "game": "pokemon-en"})
    return len(asked)


@pytest.mark.parametrize("error,n", [(http_error(403), 1), (http_error(429), 1), (TimeoutError("t"), 1), (http_error(404), 3)], ids=["403", "429", "timeout", "404"])
def test_a_refusal_ends_the_guessing_too(monkeypatch, error, n):
    assert _guessing(monkeypatch, error) == n


def test_a_refusal_halfway_keeps_the_pictures_already_received(web):  # noqa: F811
    calls, pages, png = web
    pages["cards/OP13-012"] = ('<img class="card x" src="%sone-piece/OP13/OP13-012_EN.webp"><a href="/cards/OP13-012?v=1">' % CDN).encode()
    pages["OP13-012_EN.webp"], pages["OP13-012_p1_EN.webp"] = png, http_error(429)
    assert reference.pictures(None, None, OP) == ([], "lookup_failed") and len(calls) == 3
    pages["OP13-012_p1_EN.webp"] = png
    assert len(reference.pictures(None, None, OP)[0]) == 2 and len(calls) == 5            # 頁面 + 還沒拿到的那一張


# ---------------------------------------------------------------- E-2、E-3：掃光切邊的記號和照片的候選

def test_only_whiteness_marks_can_be_called_print_or_hide_a_strip_mark():
    dent = dict(_c("unsure"), kind="stain / dent")
    got = scan._rim([_m(explained=0.9)], [dent], [], "front")
    assert len(got) == 1 and "maybe_print" not in dent                                     # 照片那裡是壓痕：不標成印刷，掃光看到的白照樣列
    assert scan._rim([_m()], [_c("unsure")], [], "front") == []


# ---------------------------------------------------------------- E-8、JP-1：章旁邊的短句

def test_the_stamp_carries_a_short_line_when_a_direction_is_open():
    part = fa(axes_cen((50.5, "cap", "partial"), (52, "show", "picture")))
    none = fa(axes_cen((0, "none", None), (0, "none", None)))
    text = lambda f: result("20990101-000001-aa01", {"front": f, "back": face()})["verdict"]["predicted"]["centring_text"]
    assert text(part) == "正面的置中還沒有確定（只有左右算進分數）" and text(none) == "正面的置中還沒有確定（沒有算進分數）" and text(face()) is None
    r = result("20990101-000001-aa01", {"front": part, "back": face()})
    assert grade.card_merge([(r["id"], r)])["predicted"]["centring_text"] == text(part)


def test_the_worst_line_is_still_printed_when_the_floor_is_only_the_open_centring():
    """有印刷框、只有左右算進去：下限放到最低只是因為上下還沒有確定，章寫「最多 10」；疑似的傷會讓分數低到哪裡照樣講。"""
    f = face(centering=axes_cen((50.5, "cap", "partial"), (52, "show", "picture")), cands=[cand("c1", 0.2, 40.0, 8.0, where="left", zone="edge")])
    f["sweep"] = None
    b = face()
    f["in_slab"] = b["in_slab"] = True                                                       # 評級盒裡的卡：不當成照片不足，才會有範圍
    r = {"id": "20990101-000001-aa01", "created": "2099-01-01 00:00:01", "faces": {"front": f, "back": b}, "labels": {}, "slab": {"in_slab": True}}
    r["caps"] = grade.caps(r["faces"])
    p = grade.verdict(r)["predicted"]
    assert p["text"] == "最多 10" and (p["worst_text"] or "").startswith("疑似的也算進去：最低 "), p


# ---------------------------------------------------------------- JP-2、JP-7：寫法

def test_texts_never_ask_the_owner_to_judge_the_centring_and_say_the_outline_once():
    r = frameless.record("lr", 1.2, 0.16, 2.5, "picture", "show")
    assert r["check"] and "請自己看" not in r["text"] and "有風險" in r["text"] and not any(w in r["text"] for w in FORBIDDEN)
    c = frameless.settle({"sides": {}}, {ax: frameless.none(ax, "outline") for ax in ("lr", "tb")})
    assert c["reason"].count("外緣不可靠") == 1


# ---------------------------------------------------------------- JP-8：分數用的是哪一次

def test_the_used_scan_sentence_does_not_claim_one_scan_for_a_merged_face():
    one = result("20990101-000001-aa01", {"front": fa(axes_cen((50.4, "cap", "partial"), (0, "none", None))), "back": face()})
    two = result("20990101-000002-aa02", {"front": fa(axes_cen((0, "none", None), (50.6, "cap", "partial"))), "back": face()})
    t = grade.card_merge([(r["id"], r) for r in (one, two)])["centring"]["psa_text"]
    assert t is None or ("每一面" not in t and "正面沒有一次量到整圈印刷框" in t), t


# ---------------------------------------------------------------- REG-2：校正用的欄位

def test_the_calibration_features_keep_each_direction_with_its_source():
    r = result("20990101-000001-aa01", {"front": fa(axes_cen((46, "cap", "partial"), (52, "show", "picture"))), "back": face()})
    x = grade.features(r)
    assert (x["front_axis_lr_pct"], x["front_axis_lr_source"], x["front_axis_lr_use"]) == (pytest.approx(46), "partial", "cap")
    assert (x["front_axis_tb_pct"], x["front_axis_tb_source"], x["front_axis_tb_use"]) == (pytest.approx(52), "picture", "show")
    assert x["front_border_left_mm"] is None and x["back_axis_lr_pct"] is None              # 整面的欄位：沒有整面量到就還是空的


# ---------------------------------------------------------------- REG-4：以前沒有人看著的分支

def test_one_mirror_that_finds_no_card_makes_the_outline_unreliable(monkeypatch):
    img, loc = shoot(frame(art(), (2.9, 2.3, 2.5, 2.8)))
    monkeypatch.setattr(card, "flip_moves", lambda *a: [dict.fromkeys(card.SIDES, 0.0), None])
    c = front(img, loc)
    assert set(c["flip"]["failed"]) == set(card.SIDES) and {r["why"] for r in c["axes"].values()} == {"outline"}


def test_a_slab_face_keeps_the_old_edge_rule():
    from test_damage import make
    img, loc = make(wear=("TR", 6.0), wear_mm=(0.0, 0.9))
    got = lambda **k: [c for c in damage.detect(img, dict(loc, **k))["stains"] if c["where"] == "TR" and c["kind"] == "whitening"]
    assert got() and not got(slab={"in_slab": True})


def test_a_line_pair_outside_the_plausible_border_total_is_not_a_frame(monkeypatch):
    side = lambda w: {"width_mm": w, "support_mm": 30.0}
    for pair, ok in (((2.5, 2.5), True), ((1.5, 1.6), False), ((3.6, 3.6), False)):
        it = iter(pair)
        monkeypatch.setattr(centering, "partial_side", lambda *a: side(next(it)))
        assert bool(centering.partial_axis(None, None, "lr")) is ok, pair


def test_a_picture_in_the_refs_folder_reaches_the_front_measurement(web, monkeypatch, tmp_path):  # noqa: F811
    """refs/ 裡已經有的圖 → reference.pictures → frameless.front：左右、上下都比得出來。"""
    img, loc = bare()
    reference.REFS.mkdir()
    picture(reference.REFS / "limitless_x.png", art())
    (reference.REFS / "limitless.json").write_text(json.dumps({"S8b/234": {"files": ["limitless_x.png"]}}))
    entries, why = reference.pictures(img, loc, JA)
    monkeypatch.undo()
    c = frameless.front(img, loc, None, "pokemon-ja", entries, why)
    assert {r["source"] for r in c["axes"].values()} == {"picture"} and abs(c["axes"]["lr"]["mm"] - 0.3) < 0.05
