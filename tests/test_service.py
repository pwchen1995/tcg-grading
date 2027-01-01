"""評分服務的判斷（tcg_grader/service.py）：答案的格式、關卡、置中、上限、痕跡、編號、什麼都不留。照片全部是畫出來的。"""
import builtins
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import synth
from tcg_grader import reference, service

pytest.importorskip("Vision")                               # 找卡片、讀字都靠 macOS 的 Vision

ROOT = Path(__file__).parent.parent
CERT = "123456789"
DARK = (0.12, 0.12, 0.13)
MM = np.array([[0, 0], [63, 0], [63, 88], [0, 88]])

WHY = {"no_card", "several_cards", "cut_off", "too_small", "unreadable"}
CHECKS = {"centring", "corner_whitening", "edge_whitening", "surface"}
CHECK_WHY = {"resolution", "blur", "glare", "holder", "no_frame", "outline_unsure", "face_missing"}
QUICK_KEYS = {"api", "grader_commit", "found", "why", "face", "holder", "px_per_mm", "sharp", "outline", "centring", "centring_why", "visible",
              "can_judge", "smallest_visible_mm", "ceiling", "ceiling_reasons", "score", "label", "worth_full", "worth_full_why", "identity"}
FULL_KEYS = {"api", "grader_commit", "photos", "skipped", "holder", "label", "faces", "ceiling", "ceiling_reasons", "score", "floor_unknown", "identity"}
FACE_KEYS = {"photo", "also", "holder", "px_per_mm", "sharp", "outline", "centring", "centring_why", "centring_disagree", "marks", "can_judge", "seen_share", "smallest_visible_mm"}


SHIPPED = service.FRONT_OK


@pytest.fixture(autouse=True, scope="module")
def offline():
    """別的測試會把 ONLINE 留在 True（phone_server 開機時設的），那時讀到「Pikachu 150/128」會真的去 TCGdex 找。"""
    before, reference.ONLINE, service.FRONT_OK = reference.ONLINE, False, True        # FRONT_OK：畫出來的卡外框一定對，正面的其他條件照樣要測得到
    yield
    reference.ONLINE, service.FRONT_OK = before, SHIPPED


# ---------------------------------------------------------------- 畫照片

def _write(img, text, x, y, h_mm, ppm=synth.TEX_PPM, colour=(13, 13, 13)):
    """字寫在白底上：左下角在 (x, y) mm，大寫字高 h_mm。"""
    s = h_mm * ppm / 21.0
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, max(1, int(s * 2.6)))
    cv2.rectangle(img, (int((x - 0.8) * ppm), int((y - h_mm - 1) * ppm)), (int(x * ppm) + w + int(0.8 * ppm), int((y + 1) * ppm)), (242, 242, 232), -1)
    cv2.putText(img, text, (int(x * ppm), int(y * ppm)), cv2.FONT_HERSHEY_SIMPLEX, s, colour, max(1, int(s * 2.6)), cv2.LINE_AA)


def card_tex(widths=(3.0, 3.0, 3.0, 3.0), number="150/128", text=True):
    """有印刷框、卡名、編號、幾行字的正面（貼圖和 alpha）。widths = 左右上下的邊框 mm。"""
    tex, alpha, _ = synth.make_texture(widths, synth.FRONT, np.random.default_rng(1))
    u8 = (tex * 255).astype(np.uint8).copy()
    if text:
        _write(u8, "Pikachu", 6, 9, 3.2)
        for i, line in enumerate(("This Pokemon takes twenty", "Flip a coin if tails this", "does ten damage to itself")):
            _write(u8, line, 6, 56 + 6 * i, 2.2)
        if number:
            _write(u8, number, 6, 83, 2.2)
    return u8.astype(np.float32) / 255, alpha


def scene(cards, wh=(1200, 1600), bg=DARK, seed=2):
    """cards = [(貼圖, alpha, 中心 px, px/mm, 轉幾度)] → float RGB。"""
    w, h = wh
    im = np.full((h, w, 3), bg, np.float32)
    for tex, alpha, at, ppm, rot in cards:
        r = np.deg2rad(rot)
        q = (MM - [31.5, 44]) * ppm @ np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]).T + at
        im = synth.render(tex, alpha, np.random.default_rng(seed), scene=(h, w), ppm=ppm, corners=q, blur=0.6, noise=0.004, jpeg=95, bg=im)
    return im


def jpg(im, q=92):
    return cv2.imencode(".jpg", (im[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def one(widths=(3.0, 3.0, 3.0, 3.0), ppm=13.0, rot=1.0, wh=(1200, 1600), at=None, **kw):
    return jpg(scene([card_tex(widths, **kw) + (at or (wh[0] / 2, wh[1] / 2), ppm, rot)], wh))


def label_photo(*lines):
    """卡片上面一張白標籤。"""
    im = (scene([card_tex() + ((600, 1050), 10.0, 0.0)]) * 255).astype(np.uint8).copy()
    cv2.rectangle(im, (260, 180), (940, 480), (246, 246, 246), -1)
    for i, t in enumerate(lines):
        cv2.putText(im, t, (290, 250 + 65 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (15, 15, 20), 3, cv2.LINE_AA)
    return jpg(im.astype(np.float32) / 255)


GRADED = ("2025 POKEMON", "PIKACHU", "GEM MT 10", "PSA " + CERT)
NOTE = ("GEM MINT 10?", "PSA READY")


@pytest.fixture(scope="module")
def off_centre():
    return service.quick(one((4.0, 2.4, 3.0, 3.0)))          # 左右 62.5 / 37.5


def test_a_front_never_counts_until_its_printed_widths_are_known(monkeypatch, off_centre):
    """現在的服務：正面照樣給讀數，可是不算數、不給上限（外框可能是套子的邊，單看一張照片分不出來）。"""
    assert SHIPPED is False
    monkeypatch.setattr(service, "FRONT_OK", SHIPPED)
    a = service.quick(one((4.0, 2.4, 3.0, 3.0)))
    assert a["centring"] == dict(off_centre["centring"], err_pp=None) and a["centring_why"] is None
    assert a["can_judge"]["centring"] == {"ok": False, "why": "outline_unsure"} and a["ceiling"] is None and a["ceiling_reasons"] == []


# ---------------------------------------------------------------- quick 的格式

def test_quick_answer_has_the_contract_shape(off_centre):
    a = json.loads(json.dumps(off_centre))
    assert set(a) == QUICK_KEYS
    assert (a["api"], a["found"], a["why"], a["face"], a["holder"], a["outline"]) == (1, True, None, "front", "unknown", "unchecked")
    assert a["px_per_mm"] == pytest.approx(13.0, abs=0.2) and a["sharp"] is True
    c = a["centring"]
    assert set(c) == {"lr", "tb", "err_pp", "method"} and c["method"] == "frame" and c["err_pp"] == 1.0
    assert c["lr"][0] == pytest.approx(62.5, abs=0.5) and c["tb"][0] == pytest.approx(50.0, abs=0.5)
    assert sum(c["lr"]) == pytest.approx(100) and sum(c["tb"]) == pytest.approx(100)
    assert set(a["can_judge"]) == CHECKS and a["can_judge"]["centring"] == {"ok": True, "why": None}
    assert all(a["can_judge"][k] == {"ok": False, "why": "resolution"} for k in CHECKS - {"centring"})
    assert a["smallest_visible_mm"] is None and a["label"] is None and a["centring_why"] is None
    assert a["ceiling"] == 8 and a["ceiling_reasons"] == [{"face": "front", "kind": "centring", "where": "lr", "cap": 8}]   # 62.5 − 1 = 61.5：60 和 65 之間
    assert (a["worth_full"], a["worth_full_why"]) == (True, None)
    assert a["identity"] == {"name": None, "number": None, "matches_card": None, "total": "not_read"}


def test_centred_card_has_ceiling_ten_and_no_reasons():
    a = service.quick(one())
    assert a["ceiling"] == 10 and a["ceiling_reasons"] == []


@pytest.mark.parametrize("rot, wh", [(181, (1200, 1600)), (91, (1600, 1200)), (-89, (1600, 1200))])
def test_turned_cards_read_like_the_upright_card(off_centre, rot, wh):
    """上下顛倒、橫著放（兩個方向）：左右不可以對調，也不可以變成上下。"""
    a = service.quick(one((4.0, 2.4, 3.0, 3.0), rot=rot, wh=wh))
    assert a["found"] and a["centring"]["lr"][0] == pytest.approx(off_centre["centring"]["lr"][0], abs=0.5)
    assert a["centring"]["tb"][0] == pytest.approx(50.0, abs=0.5)


def test_card_that_still_reads_upside_down_after_turning_is_refused(monkeypatch):
    monkeypatch.setattr(reference, "identify", lambda rgb, loc: {"face": "front", "number": "1/2", "game": None, "name": None, "upside_down": True, "back_design": None})
    assert service.quick(one())["why"] == "unreadable"


def test_rotation_tag_is_applied(off_centre):
    im = Image.open(io.BytesIO(one((4.0, 2.4, 3.0, 3.0)))).transpose(Image.ROTATE_90)
    ex, buf = Image.Exif(), io.BytesIO()
    ex[0x0112] = 6                                          # 要順時針轉 90 度才是正的
    im.save(buf, "JPEG", quality=95, exif=ex)
    assert service.decode(buf.getvalue()).shape == (1600, 1200, 3)
    assert service.quick(buf.getvalue())["centring"]["lr"][0] == pytest.approx(off_centre["centring"]["lr"][0], abs=0.5)


# ---------------------------------------------------------------- 找不到

def two(gap=6.0):
    t = card_tex()
    return jpg(scene([t + ((800 - (31.5 + gap / 2) * 9, 600), 9.0, 0.0), t + ((800 + (31.5 + gap / 2) * 9, 600), 9.0, 0.0)], (1600, 1200)))


def blank_sheet():
    _, alpha = card_tex()
    return jpg(scene([(np.full(alpha.shape + (3,), 0.9, np.float32), alpha, (600, 800), 11.0, 1.0)]))


NOT_FOUND = {"no_card": lambda: jpg(scene([])), "several_cards": two, "cut_off": lambda: one(at=(330, 800)), "too_small": lambda: one(ppm=6.0),
             "unreadable": blank_sheet}


@pytest.mark.parametrize("why", sorted(NOT_FOUND))
def test_not_found_words(why):
    a = service.quick(NOT_FOUND[why]())
    assert set(a) == QUICK_KEYS and a["found"] is False and a["why"] == why and why in WHY
    poor = why in ("too_small", "unreadable")
    assert (a["worth_full"], a["worth_full_why"]) == (not poor, "too_poor" if poor else None)
    assert all(a[k] is None for k in QUICK_KEYS - {"api", "grader_commit", "found", "why", "worth_full", "worth_full_why"})


def test_front_without_number_or_game_is_unreadable(monkeypatch):
    idn = {"face": "front", "number": None, "game": None, "name": "Pikachu", "upside_down": False, "back_design": None}
    monkeypatch.setattr(reference, "identify", lambda rgb, loc: idn)
    assert service.quick(one())["why"] == "unreadable"
    idn["game"] = "pokemon-en"
    assert service.quick(one())["found"]


# ---------------------------------------------------------------- 關卡（只換一個條件）

def gate(monkeypatch, piece=(), corners=None, off=None, face="front"):
    """一張外框正好的卡，讓每一關自己決定過不過。"""
    q = np.array([[285, 300], [915, 300], [915, 1180], [285, 1180.]]) if corners is None else np.array(corners, float)
    p = dict({"area": 630 * 880 / (1200 * 1600), "fill": 0.98, "aspect": 0.716, "touch": 0, "ppm": 10.0}, **dict(piece))
    monkeypatch.setattr(service, "_pieces", lambda rgb: [p])
    monkeypatch.setattr(service.card_mod, "locate", lambda rgb: {"corners": q})
    monkeypatch.setattr(reference, "identify", lambda rgb, loc: {"face": face, "number": "1/2", "game": None, "name": None, "upside_down": False, "back_design": None})
    monkeypatch.setattr(service, "_print_off", lambda rgb, loc: off)
    return service._find(np.zeros((1600, 1200, 3), np.float32))[0]


def test_each_condition_of_the_gate(monkeypatch):
    full = 630 * 880 / (1200 * 1600)
    ok = lambda **kw: gate(monkeypatch, **kw)
    assert ok() is None
    assert ok(corners=[[-1, 300], [915, 300], [915, 1180], [285, 1180]]) == "cut_off"       # (a) 角在畫面外
    assert ok(corners=[[285, 300], [1200, 300], [915, 1180], [285, 1180]]) == "cut_off"
    assert ok(face=None) == "unreadable"                                                    # (b) 認不出哪一面
    assert ok(face="back", off=2.5) is None and ok(face="back", off=2.51) == "unreadable"   # (c) 印刷對不上
    assert ok(piece={"touch": 1}) == "cut_off"                                              # (d) 碰到畫面
    assert ok(piece={"touch": 1}, face="back", off=1.0) is None                             #     印刷對過了就不擋
    assert ok(piece={"area": full / 1.04}) is None and ok(piece={"area": full / 0.96}) is None
    more = lambda r: monkeypatch.setattr(service, "_pieces", lambda rgb: [dict(area=full, fill=0.98, aspect=0.716, touch=0, ppm=10.0), dict(area=full * r, fill=0.98, aspect=0.716, touch=0, ppm=8.0)])
    for r, why in ((service.PIECE_RATIO + 0.01, "several_cards"), (service.PIECE_RATIO - 0.01, None)):                  # 第二張多大才算有兩張卡
        ok()
        more(r)
        assert service._find(np.zeros((1600, 1200, 3), np.float32))[0] == why
    assert ok(piece={"area": full / 1.06}) == "unreadable" and ok(piece={"area": full / 0.94}) == "unreadable"   # (e) 旁邊黏著東西


def test_small_or_unreadable_and_the_outline_is_checked_again_after_turning(monkeypatch):
    p = dict(area=0.2, fill=0.98, aspect=0.716, touch=0)
    assert service._no_outline(dict(p, ppm=service.SMALL_PPM - 0.1)) == "too_small" and service._no_outline(dict(p, ppm=service.SMALL_PPM + 0.1)) == "unreadable"
    assert service.PIECE_RATIO == 0.6 and service.SMALL_PPM == 8.5 and service.CEN_OK_PPM == 11.0
    q = np.array([[285, 300], [915, 300], [915, 1180], [285, 1180.]])
    gate(monkeypatch)
    turns = []
    monkeypatch.setattr(service.card_mod, "locate", lambda rgb: (turns.append(1), {"corners": q if len(turns) == 1 else q - [300, 0]})[1])
    monkeypatch.setattr(reference, "identify", lambda rgb, loc: {"face": "front", "number": "1/2", "game": None, "name": None, "upside_down": len(turns) == 1, "back_design": None})
    assert service._find(np.zeros((1600, 1200, 3), np.float32))[0] == "unreadable" and len(turns) == 2


def test_print_off_is_the_worst_corner(monkeypatch):
    coef = np.zeros((2, 6))
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc: {"align_back": {"to_photo": coef, "turned": False}})
    monkeypatch.setattr(reference, "_poly", lambda c, x, y: np.column_stack([x, y]) + [[0, 0], [0, 0], [3, 4], [0, 0]])
    assert service._print_off(None, None) == pytest.approx(5.0)
    monkeypatch.setattr(reference, "_memo", lambda rgb, loc: {"align_back": None})
    assert service._print_off(None, None) is None


# ---------------------------------------------------------------- 標籤

def digits_free(x):
    text = x if isinstance(x, str) else json.dumps(x)
    return CERT not in text and not re.search(r"\d{7}", text)


def test_graded_holder_needs_a_certificate_number_and_never_returns_it():
    a = service.quick(label_photo(*GRADED))
    assert a["label"] == {"company": "PSA", "grade": "10", "grade_num": 10} and a["holder"] == "graded" and digits_free(a)
    assert (a["found"], a["why"], a["face"], a["px_per_mm"], a["sharp"], a["outline"]) == (True, None, "unknown", None, None, None)
    assert a["centring"] is None and a["centring_why"] == "holder" and a["visible"] == []
    assert all(a["can_judge"][k] == {"ok": False, "why": "holder"} for k in CHECKS)
    assert a["ceiling"] is None and a["ceiling_reasons"] == [] and (a["worth_full"], a["worth_full_why"]) == (False, "graded_holder")


def test_label_text_without_a_number_is_not_graded_and_nothing_is_judged():
    a = service.quick(label_photo(*NOTE))
    assert (a["holder"], a["label"], a["found"], a["face"]) == ("unknown", None, True, "unknown")
    assert a["centring"] is None and a["centring_why"] == "holder" and a["ceiling"] is None and a["visible"] == []
    assert all(a["can_judge"][k] == {"ok": False, "why": "holder"} for k in CHECKS)
    assert (a["worth_full"], a["worth_full_why"]) == (True, None)


@pytest.mark.parametrize("words, label", [
    (("CGC", "GEM MINT 9.5", CERT), {"company": "CGC", "grade": "9.5", "grade_num": 9.5}),
    (("SGC", "MINT 9", CERT), {"company": "other", "grade": "9", "grade_num": 9}),
    (("GEM MT 10", CERT), {"company": "other", "grade": "10", "grade_num": 10}),          # 公司沒讀到
    (("PSA", "AUTHENTIC", CERT), {"company": "PSA", "grade": "Authentic", "grade_num": None}),
    (("PSA", CERT), {"company": "PSA", "grade": None, "grade_num": None}),                # 背面的標籤只有公司和編號
])
def test_label_fields(monkeypatch, words, label):
    monkeypatch.setattr(reference, "_ocr", lambda rgb: [{"text": t, "confidence": 1.0, "box_mm": [5, 5 * i, 20, 3]} for i, t in enumerate(words)])
    assert service._label(None) == (True, label)


# ---------------------------------------------------------------- 讀檔

def png(im, **kw):
    buf = io.BytesIO()
    im.save(buf, "PNG", **kw)
    return buf.getvalue()


def test_undecodable_pictures_are_refused(monkeypatch):
    good = one()
    bad = {"空的": b"", "文字": b"hello " + CERT.encode(), "切掉一半": good[:len(good) // 2], "16 位元灰階": png(Image.fromarray(np.full((400, 400), 40000, np.uint16))),
           "短邊 199": png(Image.new("RGB", (199, 900))), "6000 萬畫素": png(Image.new("1", (10000, 6000)))}
    buf = io.BytesIO()
    Image.new("RGB", (400, 400)).save(buf, "GIF")
    bad["GIF"] = buf.getvalue()
    for name, data in bad.items():
        with pytest.raises(service.Undecodable) as e:
            service.decode(data)
        assert str(e.value) == "" and e.value.__cause__ is None and e.value.__context__ is None, name
    assert service.decode(png(Image.new("RGB", (200, 900)))).shape == (900, 200, 3)
    assert service.decode(png(Image.new("RGB", (8000, 400)))).shape == (200, 4000, 3)
    for wh in ((8000, 398), (200, 200000)):                                                  # 縮小以後短邊不到 200
        with pytest.raises(service.Undecodable):
            service.decode(png(Image.new("1", wh)))
    monkeypatch.setattr(service, "MAX_PIXELS", 90000)
    assert service.decode(png(Image.new("RGB", (300, 300)))).shape == (300, 300, 3)
    with pytest.raises(service.Undecodable):
        service.decode(png(Image.new("RGB", (301, 300))))


def test_long_side_is_reduced_to_4000_and_webp_and_png_work():
    assert service.MAX_PIXELS == 50e6
    assert service.decode(png(Image.new("RGB", (5000, 2500)))).shape == (2000, 4000, 3)
    buf = io.BytesIO()
    Image.new("RGB", (300, 400), (255, 0, 0)).save(buf, "WEBP", lossless=True)
    im = service.decode(buf.getvalue())
    assert im.dtype == np.float32 and im.shape == (400, 300, 3) and np.allclose(im[0, 0], [1, 0, 0])


# ---------------------------------------------------------------- 置中什麼時候算數（合約第 3 節的表）

def look(monkeypatch, face="front", ppm=13.0, width=2.0, conf="高", aspect=0.0, off=None, full_art=False, cen_ok=True, blurry=False, left=52.0, top=50.0, design=None, game="pokemon-en", warnings=(), front_ok=True):
    loc = {"px_per_mm": ppm, "edges": {s: {"edge_width_px": width} for s in "abcd"}, "confidence": conf, "aspect_err": aspect}
    design = design or ("pokemon-en" if off is not None else "onepiece") if face == "back" else None
    monkeypatch.setattr(service, "FRONT_OK", front_ok)                                     # 現在是 False：其他條件照樣要對，改成 True 那天才不會少一條
    monkeypatch.setattr(service, "decode", lambda data: None)
    monkeypatch.setattr(service, "_label", lambda rgb: (False, None))
    monkeypatch.setattr(service, "_find", lambda rgb: (None, rgb, loc, {"face": face, "name": "Pikachu", "number": "150/128", "back_design": design, "game": game, "text_lines": []}, off, 0))
    monkeypatch.setattr(service.centering, "measure", lambda rgb, loc, face=None: {"ok": cen_ok, "left_pct": left, "top_pct": top, **({"warnings": list(warnings)} if cen_ok else {})})
    monkeypatch.setattr(service.damage, "detect", lambda rgb, loc, face, strip: {"summary": {"full_art": full_art}, "candidates": [], "stains": []})
    monkeypatch.setattr(service.quality, "check", lambda rgb, loc: {"blurry": blurry, "pass": False})
    monkeypatch.setattr(service, "_marks", lambda *a: [])
    a = service.quick(b"")
    c = a["centring"]
    return c and (c["lr"][0], c["err_pp"]), a["centring_why"], a["can_judge"]["centring"]["ok"], a["can_judge"]["centring"]["why"], a


@pytest.mark.parametrize("case, want", [
    (dict(face="back", off=1.0), ((52.0, 6.0), None, True, None)),
    (dict(), ((52.0, 1.0), None, True, None)),
    (dict(ppm=11.0), ((52.0, 1.0), None, True, None)),
    (dict(ppm=10.9), ((52.0, None), None, False, "resolution")),
    (dict(ppm=8.0), ((52.0, None), None, False, "resolution")),
    (dict(ppm=7.9), (None, "resolution", False, "resolution")),
    (dict(width=4.7), ((52.0, None), None, False, "blur")),
    (dict(blurry=True), ((52.0, 1.0), None, True, None)),                                  # 只有切邊糊才擋置中
    (dict(conf="低"), ((52.0, None), None, False, "outline_unsure")),
    (dict(conf="中"), ((52.0, 1.0), None, True, None)),
    (dict(aspect=-0.01), ((52.0, None), None, False, "outline_unsure")),
    (dict(aspect=-0.0099), ((52.0, 1.0), None, True, None)),
    (dict(full_art=True), (None, "no_frame", False, "no_frame")),
    (dict(cen_ok=False), (None, "no_frame", False, "no_frame")),
    (dict(face="back"), ((52.0, None), None, False, "outline_unsure")),                    # 不認得的卡背：沒有印刷可以確認外框
    (dict(face="back", off=1.0, cen_ok=False), (None, "outline_unsure", False, "outline_unsure")),
    (dict(face="back", design="pokemon-ja"), (None, "no_frame", False, "no_frame")),
    (dict(face="back", off=1.0, conf="低", aspect=0.05), ((52.0, 6.0), None, True, None)),
    (dict(face="back", off=1.0, warnings=["邊框總寬"]), ((52.0, None), None, False, "outline_unsure")),     # 印刷對得上，邊框加起來不正常：外框或邊框找錯
    (dict(front_ok=False), ((52.0, None), None, False, "outline_unsure")),                  # 正面現在一律不算數
    (dict(game="pokemon-ja"), ((52.0, 1.0), None, True, None)),
    (dict(game=None), ((52.0, None), None, False, "outline_unsure")), (dict(game="ja"), ((52.0, None), None, False, "outline_unsure")),
    (dict(game="onepiece"), (None, "no_frame", False, "no_frame")),
])
def test_when_centring_counts(monkeypatch, case, want):
    got = look(monkeypatch, **case)
    assert got[:4] == want
    a = got[4]
    assert (a["ceiling"] is None) == (not want[2]) and a["outline"] == ("checked" if "off" in case else "unchecked")
    assert all(not a["can_judge"][k]["ok"] and a["can_judge"][k]["why"] == ("no_frame" if case.get("full_art") or case == dict(cen_ok=False) or case.get("game") == "onepiece" else "resolution")
               for k in CHECKS - {"centring"})
    assert a["worth_full_why"] == ("too_poor" if case.get("ppm") == 7.9 else None)


def test_soft_edge_limit_and_blur_flag(monkeypatch):
    sharp = lambda **kw: look(monkeypatch, **kw)[4]["sharp"]
    assert sharp(ppm=9.0, width=3.34) and not sharp(ppm=9.0, width=3.35)
    assert sharp(ppm=11.0, width=3.98) and not sharp(ppm=11.0, width=4.0)
    assert sharp(ppm=13.0, width=4.64) and not sharp(ppm=13.0, width=4.65) and sharp(ppm=8.0, width=3.34) and not sharp(ppm=8.0, width=3.35)    # 9 以下不往外推
    assert sharp(ppm=26.0, width=5.36) and not sharp(ppm=26.0, width=5.38)                  # 13 以上：4.64 px 和切邊的 0.12 mm 平方相加
    assert not sharp(blurry=True)


def test_the_real_back_check_gets_the_back_and_a_front_does_not(monkeypatch):
    """centering.measure 要知道是認得的卡背，才會檢查邊框加起來對不對。"""
    asked = []
    for kw in (dict(face="back", off=1.0), dict(face="back"), dict()):
        look(monkeypatch, **kw)
        fake = service.centering.measure
        monkeypatch.setattr(service.centering, "measure", lambda rgb, loc, face=None: (asked.append(face), fake(rgb, loc))[1])
        service.quick(b"")
    assert asked == ["back", None, None]


@pytest.mark.parametrize("case, marks", [
    (dict(), True), (dict(full_art=True), False), (dict(cen_ok=False), False), (dict(game="onepiece"), False),
    (dict(face="back", off=1.0), True), (dict(face="back", design="pokemon-ja"), True), (dict(face="back", design="unknown"), False),
])
def test_marks_only_where_the_border_is_known(monkeypatch, case, marks):
    look(monkeypatch, **case)
    monkeypatch.setattr(service, "_marks", lambda *a: ["mark"])
    assert service.quick(b"")["visible"] == (["mark"] if marks else [])


# ---------------------------------------------------------------- 上限

def judged(face, lr, tb=50.0, ok=True):
    return {"face": face, "centring": {"lr": [lr, 100 - lr], "tb": [tb, 100 - tb], "err_pp": service.ERR_PP[face]}, "can_judge": {"centring": {"ok": ok}}}


@pytest.mark.parametrize("faces, want", [
    ([judged("front", 56.0)], (10, [])), ([judged("front", 44.0)], (10, [])),
    ([judged("front", 56.1)], (9, [("front", "lr", 9)])), ([judged("front", 50, 38.9)], (8, [("front", "tb", 8)])),
    ([judged("front", 95)], (4, [("front", "lr", 4)])),
    ([judged("back", 81.0)], (10, [])), ([judged("back", 81.1)], (9, [("back", "lr", 9)])),
    ([judged("front", 57), judged("back", 82)], (9, [("front", "lr", 9), ("back", "lr", 9)])),
    ([judged("front", 63), judged("back", 82)], (8, [("front", "lr", 8)])),
    ([judged("front", 63, ok=False), judged("back", 60)], (10, [])),
    ([judged("front", 63, ok=False)], (None, [])), ([], (None, [])),
])
def test_ceiling_follows_the_published_limits(faces, want):
    top, why = service._ceiling(faces)
    assert (top, [(w["face"], w["where"], w["cap"]) for w in why]) == want and all(w["kind"] == "centring" for w in why)


# ---------------------------------------------------------------- 白色的痕跡

def test_drawn_wear_comes_back_unsure_and_never_moves_the_ceiling():
    tex, alpha = card_tex()
    p = synth.TEX_PPM
    tex[int(40 * p):int(45 * p), :int(1.0 * p)] = 0.95                                     # 左邊一塊 1 × 5 mm 的白
    tex[int(30 * p):int(34 * p), int(30 * p):int(34 * p)] = 0.95                           # 圖案裡的白：不回報
    a = service.quick(jpg(scene([(tex, alpha, (600, 800), 13.0, 1.0)])))
    left = [m for m in a["visible"] if m["where"] == "left"]
    assert left and left[0]["kind"] in ("edge_whitening", "nick") and 39 < left[0]["y_mm"] < 46 and 0 <= left[0]["x_mm"] < 1.5
    for m in a["visible"]:
        assert set(m) == {"face", "kind", "where", "x_mm", "y_mm", "size_mm", "sure"} and m["sure"] == "unsure"
        assert min(m["x_mm"], 63 - m["x_mm"], m["y_mm"], 88 - m["y_mm"]) < 3               # 卡面裡面的不回報
    assert a["ceiling"] == 10


def test_which_entries_become_marks():
    """直邊左邊一條帶子：邊框 L* 40，x < 2 mm、y 40–45 mm 是白的（L* 90）。"""
    zone = np.array(["left"] * 300 + ["top", "right", "bottom"])
    y = np.r_[np.linspace(20, 80, 300), 0, 0, 88]
    d = np.arange(-0.8, 1.5, 0.1)
    lab = np.zeros((len(d), len(y), 3), np.float32)
    lab[..., 0] = 40
    lab[:, (y > 40) & (y < 45), 0] = 90
    ref = np.zeros((len(y), 3), np.float32)
    ref[:, 0] = 40
    ref[(y > 40) & (y < 45), 0] = 90                                                       # 附近的中位數被白邊帶走：要用整邊平常的顏色
    strip = dict(zone=zone, d=d, lab=lab, ref=ref, step=0.1, x=np.zeros(len(y)), y=y, nx=np.ones(len(y)), ny=np.zeros(len(y)))
    c = lambda **kw: dict(dict(kind="discoloured area", zone="border", where="left", x_mm=1.0, y_mm=42.0, w_mm=1.0, h_mm=2.0, size_mm=2.0), **{"class": "stain"}, **kw)
    got = lambda cands=(), stains=(): [(m["kind"], m["where"]) for m in service._marks("back", {"candidates": list(cands), "stains": list(stains), "unjudged": [c()]}, strip)]
    assert got(stains=[c()]) == [("edge_whitening", "left")]
    assert got() == []                                                                     # unjudged 不用
    assert got(stains=[c(kind="dark speck")]) == []
    assert got(stains=[c(y_mm=60.0)]) == []                                                # 不白
    assert got(stains=[c(x_mm=1.8, w_mm=1.0)]) == []                                       # 離切邊 1.3 mm
    far = lambda mm: got(stains=[c(x_mm=mm + 0.45, w_mm=0.8)])                             # 最近的那一點離切邊多遠（一格 0.1）
    assert far(service.EDGE_MM - 0.05) and not far(service.EDGE_MM + 0.15) and service.EDGE_MM == 1.0
    for de, seen in ((service.WHITE_DE - 1, False), (service.WHITE_DE + 1, True)):
        lab[:, (y > 40) & (y < 45), 0] = 40 + de
        assert bool(got(stains=[c()])) is seen
    lab[:, (y > 40) & (y < 45), 0] = 90
    assert service.WHITE_DE == 10.0
    assert got(cands=[dict(c(kind="whitening", zone="corner", where="BL", y_mm=60.0), **{"class": "damage"})]) == [("corner_whitening", "BL")]
    assert got(cands=[dict(c(kind="edge nick", zone="edge", y_mm=60.0), **{"class": "damage"})]) == [("nick", "left")]
    assert got(stains=[dict(c(kind="edge nick", zone="edge", y_mm=60.0), **{"class": "unsure"})]) == []


def test_a_corner_is_compared_with_both_of_its_sides():
    """左邊的邊框 L* 40、上面的 L* 70：左上角平常是 55。角上量到 60 只多 5，不算白（只和左邊比會多 20）。"""
    zone = np.array(["left", "top", "right", "bottom", "TL"])
    lab, ref = np.zeros((1, 5, 3), np.float32), np.zeros((5, 3), np.float32)
    ref[:, 0] = 40, 70, 55, 55, 55
    strip = dict(zone=zone, d=np.array([0.0]), lab=lab, ref=ref, step=0.1, x=np.array([0, 30, 63, 30, 0.5]), y=np.array([44, 0, 44, 88, 0.5]), nx=np.zeros(5), ny=np.zeros(5))
    c = {"class": "stain", "kind": "discoloured area", "zone": "border", "where": "left", "x_mm": 0.5, "y_mm": 0.5, "w_mm": 0.4, "h_mm": 0.4, "size_mm": 0.4}
    for level, n in ((60, 0), (70, 1)):
        lab[0, 4, 0] = level
        got = service._marks("back", {"candidates": [], "stains": [c]}, strip)
        assert len(got) == n and all(m["kind"] == "corner_whitening" and m["where"] == "TL" for m in got)


# ---------------------------------------------------------------- 整筆刊登

def a_look(face, ppm=13.0, ok=True, marks=(), **kw):
    can = {k: {"ok": False, "why": "resolution"} for k in CHECKS}
    can["centring"] = {"ok": ok, "why": None if ok else "outline_unsure"}
    return dict({"found": True, "why": None, "label_text": False, "label": None, "face": face, "holder": "unknown", "px_per_mm": ppm, "sharp": True,
                 "outline": "checked" if face == "back" else "unchecked", "centring": {"lr": [60.0, 40.0], "tb": [50.0, 50.0], "err_pp": 1.0 if ok else None, "method": "frame"},
                 "centring_why": None, "can_judge": can, "name": "Pikachu", "number": "150/128",
                 "marks": [{"face": face, "kind": "nick", "where": "left", "x_mm": x, "y_mm": y, "size_mm": 0.4, "sure": "unsure"} for x, y in marks]}, **kw)


def lost(why, touch=0):
    return {"found": False, "why": why, "label_text": False, "touch": touch}


def with_label(**label):
    return {"found": True, "why": None, "label_text": True, "label": label or None, "face": "unknown"}


def run_full(monkeypatch, looks, card=None):
    """photos[i] 就是第 i 個讀數；None = 解不開。"""
    def read(i):
        if looks[i] is None:
            raise service.Undecodable
        return json.loads(json.dumps(looks[i]))
    monkeypatch.setattr(service, "_read", read)
    return service.full(list(range(len(looks))), card)


def test_full_groups_by_face_and_picks_the_photo(monkeypatch):
    a = run_full(monkeypatch, [a_look("front", 17.0, ok=False), a_look("back", 12.0), a_look("front", 12.0), a_look("front", 14.0), None, lost("cut_off", 1),
                               lost("cut_off", 2), lost("cut_off", 0), lost("several_cards"), lost("unreadable"), a_look("back", 13.0)])
    json.dumps(a)
    assert set(a) == FULL_KEYS and a["photos"] == 11 and a["floor_unknown"] is True and (a["holder"], a["label"]) == ("unknown", None)
    assert a["skipped"] == [{"photo": 4, "why": "undecodable"}, {"photo": 5, "why": "cut_off"}, {"photo": 6, "why": "partial_card"}, {"photo": 7, "why": "cut_off"},
                            {"photo": 8, "why": "several_cards"}, {"photo": 9, "why": "unreadable"}]
    f, b = a["faces"]["front"], a["faces"]["back"]
    assert set(f) == set(b) == FACE_KEYS
    assert (f["photo"], f["also"]) == (3, [0, 2]) and (b["photo"], b["also"]) == (10, [1])  # 能算數的裡面最清楚的；17 px/mm 那張不算數
    assert f["seen_share"] == {"corners": 0, "edges": 0.0, "surface": 0.0} and f["smallest_visible_mm"] is None
    assert a["ceiling"] == 9 and a["ceiling_reasons"] == [{"face": "front", "kind": "centring", "where": "lr", "cap": 9}]


def test_highest_resolution_wins_when_no_centring_counts(monkeypatch):
    a = run_full(monkeypatch, [a_look("front", 9.0, ok=False), a_look("front", 10.0, ok=False)])
    assert a["faces"]["front"]["photo"] == 1 and a["faces"]["back"] is None and a["ceiling"] is None and a["ceiling_reasons"] == []


def test_seen_in_counts_photos_of_the_same_face(monkeypatch):
    a = run_full(monkeypatch, [a_look("back", 14, marks=[(1, 10), (62, 40)]), a_look("back", 13, marks=[(1.0, 11.0), (1.0, 10.5)]), a_look("front", 12, marks=[(62, 40)])])
    assert [(m["y_mm"], m["seen_in"], m["sure"]) for m in a["faces"]["back"]["marks"]] == [(10, 2, "unsure"), (40, 1, "unsure")]
    a = run_full(monkeypatch, [a_look("back", 14, marks=[(1, 10)]), a_look("back", 13, marks=[(1.0, 11.1)])])
    assert a["faces"]["back"]["marks"][0]["seen_in"] == 1


def test_no_whole_card(monkeypatch):
    a = run_full(monkeypatch, [lost("no_card"), None], {"number": "150"})
    assert a["faces"] == {"front": None, "back": None} and a["ceiling"] is None and a["ceiling_reasons"] == [] and [s["photo"] for s in a["skipped"]] == [0, 1]
    assert a["identity"] == {"name": None, "number": None, "matches_card": None, "total": "not_read"} and a["holder"] == "unknown"


@pytest.mark.parametrize("labels, holder, label", [
    ([with_label(company="other", grade="10", grade_num=10), with_label(company="PSA", grade=None, grade_num=None)], "graded", {"company": "PSA", "grade": "10", "grade_num": 10}),
    ([with_label(company="PSA", grade="10", grade_num=10), with_label(company="PSA", grade="9", grade_num=9)], "graded", {"company": "PSA", "grade": None, "grade_num": None}),
    ([with_label()], "unknown", None),
])
def test_label_in_one_photo_stops_every_judgement_of_the_listing(monkeypatch, labels, holder, label):
    a = run_full(monkeypatch, labels + [a_look("back", marks=[(1, 10)])])
    b = a["faces"]["back"]
    assert (a["holder"], a["label"], b["holder"]) == (holder, label, holder) and a["ceiling"] is None and a["skipped"] == [{"photo": i, "why": "holder"} for i in range(len(labels))]
    assert b["centring"] is None and b["centring_why"] == "holder" and b["marks"] == [] and all(v == {"ok": False, "why": "holder"} for v in b["can_judge"].values())


@pytest.mark.parametrize("read, sent, want", [
    ("150/128", "150", True), ("050/128", "50", True), ("150/128", "150/165", True), ("150/128", "151", False), ("MEP 110", "110", True), ("MEP 110", "MEP 110", True), ("MEP 110", "SVP 110", False), ("110/128", "MEP 110", True),
    ("XY04", "xy 04", True), ("XY04", "XY4", True), ("OP13-012", "op13-012", True), ("OP13-012", "OP13-013", False), ("OP13-012", "012", False), ("150/128", 150, True),
    (None, "150", None), ("150/128", None, None), ("150/128", "", None),
])
def test_matches_card(monkeypatch, read, sent, want):
    a = run_full(monkeypatch, [a_look("front", number=read)], {"number": sent, "name": "Pikachu"})
    assert a["identity"] == {"name": "Pikachu", "number": read, "matches_card": want, "total": "differs" if sent == "150/165" else "not_read"}
    assert run_full(monkeypatch, [a_look("front", number=read)])["identity"]["matches_card"] is None


@pytest.mark.parametrize("read, sent, series, want", [
    ("MEP 110", "110", "MEP", True), ("MEP 110", "110", "mep", True), ("MEP 110", "110", "SVP", False), ("MEP 110", "MEP 110", "SVP", True), ("MEP 110", "110", None, True),
    ("150/128", "150", "MEW", True), ("XY04", "XY04", "XYP", True), ("OP13-012", "OP13-012", "OP13", True),
])
def test_matches_card_compares_the_printed_series_when_the_set_was_sent(monkeypatch, read, sent, series, want):
    assert run_full(monkeypatch, [a_look("front", number=read)], {"number": sent, "set": series})["identity"]["matches_card"] is want


@pytest.mark.parametrize("text, kept", [("1234567", False), ("CERT 1234-567", False), ("CERT 123.456.7", False), ("123_4567", False), ("123456", True), ("Pikachu 123 456", True)])
def test_seven_digits_in_a_row_are_dropped_whatever_is_between_them(monkeypatch, text, kept):
    a = run_full(monkeypatch, [a_look("front", name=text, number=text)])
    assert (a["identity"]["name"], a["identity"]["number"]) == ((text, text) if kept else (None, None))


@pytest.mark.parametrize("line, want", [("234/567", "234/567"), ("2341567", None), ("CERT 2341567", None), ("234I567", None), ("MEP 110", "MEP 110")])
def test_a_number_cut_out_of_seven_digits_is_not_returned(line, want):
    assert service._real_slash({"number": "MEP 110" if line.startswith("MEP") else "234/567", "text_lines": [{"text": line}]}) == want
    assert service._real_slash({"number": None, "text_lines": [{"text": line}]}) is None


def test_long_digit_runs_are_never_an_identity(monkeypatch):
    a = run_full(monkeypatch, [a_look("front", name="PSA %s 678" % CERT[:5], number=CERT)], {"number": CERT})
    assert a["identity"] == {"name": None, "number": None, "matches_card": None, "total": "not_read"}


def test_full_on_real_bytes(off_centre):
    a = service.full([one((4.0, 2.4, 3.0, 3.0)), b"no picture", two()], {"number": "150"})
    assert a["faces"]["front"]["centring"] == off_centre["centring"] and a["ceiling"] == 8 and a["faces"]["back"] is None
    assert a["skipped"] == [{"photo": 1, "why": "undecodable"}, {"photo": 2, "why": "several_cards"}] and a["identity"]["matches_card"] is True


# ---------------------------------------------------------------- 什麼都不留

def _listing(*folders):
    return {str(p): p.stat().st_mtime_ns for f in folders for p in Path(f).rglob("*") if p.is_file() and "__pycache__" not in p.parts}


def test_judging_writes_nothing_and_opens_no_socket(monkeypatch, tmp_path, capfd):
    data = [label_photo(*GRADED), one(), two(), b"x" + CERT.encode()]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "t"))
    (tmp_path / "t").mkdir()
    real_open, real_os_open = builtins.open, os.open
    opened = []

    def no_write(path, mode="r", *a, **kw):
        assert not set(mode) & set("wax+"), "寫檔"
        opened.append(str(path))
        return real_open(path, mode, *a, **kw)

    def no_os_write(path, flags, *a, **kw):
        assert not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND), "寫檔"
        return real_os_open(path, flags, *a, **kw)

    def no_socket(*a, **kw):
        raise AssertionError("連網")

    folders = (ROOT / "tcg_grader", ROOT / "rules", tmp_path)
    before = _listing(*folders)
    monkeypatch.setattr(builtins, "open", no_write)
    monkeypatch.setattr(os, "open", no_os_write)
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, no_socket)
    answers = [service.quick(data[0]), service.quick(data[1]), service.full(data, {"number": "150"})]
    monkeypatch.undo()
    assert _listing(*folders) == before and all(map(digits_free, answers)) and answers[2]["holder"] == "graded"
    assert any("centering.yaml" in p for p in opened)                                      # 檢查有在看
    out = capfd.readouterr()
    assert out.out == out.err == ""


def test_photo_cache_is_empty_after_every_call_even_a_crash(monkeypatch):
    service.quick(one())
    assert not reference._photo_cache
    monkeypatch.setattr(service.centering, "measure", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        service.quick(one())
    assert not reference._photo_cache


def test_judging_turns_the_online_switch_off_first(monkeypatch):
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(service, "_look", lambda rgb: {"found": False, "why": "no_card", "label_text": False, "online": seen.append(reference.ONLINE)})
    seen = []
    service.quick(png(Image.new("RGB", (300, 300))))
    assert seen == [False]


def test_reading_a_picture_again_and_again_does_not_keep_it():
    """Vision 的照片和遮罩看完要放掉：以前每看一次各留下一份（1200 × 1600 是 7 MB 多）。跑在另外一個程式裡量，不受別的測試影響。"""
    code = """if 1:
        import os, re, subprocess, sys; sys.path[:0] = [%r, %r]
        import test_service as t
        from tcg_grader import service, vision
        rgb = service.decode(t.one())
        def mb():
            m = re.search(r"Footprint: ([\\d.]+) (\\w+)", subprocess.run(["/usr/bin/footprint", str(os.getpid())], capture_output=True, text=True).stdout)
            return float(m.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)]
        def read(n):
            for _ in range(n):
                assert vision.detect(rgb)["mask"] is not None
        read(3); a = mb(); read(10); print(mb() - a)
    """ % (str(ROOT), str(ROOT / "tests"))
    grew = float(subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True).stdout)
    assert grew < 40                                                                        # 以前：約 150；現在 0


def test_only_the_allowed_modules_are_loaded_and_it_stays_offline():
    code = "import sys; sys.path.insert(0, %r); import grade_service; from tcg_grader import reference; assert reference.ONLINE is False; print(' '.join(sys.modules))" % str(ROOT)
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert "tcg_grader.service" in out
    assert not {"tcg_grader." + m for m in ("scan", "store", "cards", "report", "relight", "aijudge", "grade", "sweep")} & set(out)
