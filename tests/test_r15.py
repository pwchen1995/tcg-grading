"""第 15 輪：用印刷找卡片（L，printmatch.py）、邊框本來就不一樣寬的卡（E）、「怎麼確認的」那一句（P-1）。
全部用畫出來的卡和假的抓取；不連網。執行：python -m pytest -q tests/test_r15.py"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import synth
from test_app import face, full_art, judge, zone
from test_cards import mk, root  # noqa: F401  （root 是 fixture）
from test_identity import _art, _shot
from test_r13_measure import _analyse
from test_r14_measure import PPM, SCENE, TEX, art, fake_moves, frame, front, moved, picture, shoot
from test_r14b import ART, CARDS, _card, _read, _stored, world  # noqa: F401  （world 是 fixture）
from test_web import needs_node, run_async
from tcg_grader import card, cards, damage, frameless, grade, printmatch, reference, scan, store

SIDES = card.SIDES


# ---------------------------------------------------------------- L：照片裡的卡片放在花紋上

@pytest.fixture
def refs(tmp_path, monkeypatch):
    """refs/ 和掃描的資料夾都是空的；回傳放一張官方圖進去的函式。"""
    monkeypatch.setattr(reference, "REFS", tmp_path / "refs")
    monkeypatch.setattr(store, "ROOT", tmp_path / "scans")
    (tmp_path / "refs").mkdir()
    (tmp_path / "scans").mkdir()
    reference._ref_cache.clear()
    frameless._pics.clear()

    def put(tex, cid="tst-1", number="1/100", **k):
        e = picture(reference.REFS / (cid + ".png"), tex, **k)
        f = reference.REFS / "index.json"
        idx = json.loads(f.read_text()) if f.exists() else {}
        idx["%s|%s" % (cid, number)] = {"id": cid, "name": cid, "number": number, "file": e["path"].name}
        f.write_text(json.dumps(idx))
    yield put
    frameless._pics.clear()


def stripes(seed=0):
    """每條 6 mm、斜的兩色花紋。"""
    y, x = np.mgrid[:SCENE[0], :SCENE[1]].astype(np.float32)
    k = ((x * 0.9 + y * 0.44) / (6 * PPM)) % 1 < 0.5
    return np.where(k[..., None], (0.75, 0.30, 0.25), (0.15, 0.35, 0.55)).astype(np.float32)


CORNERS = synth.tilted_corners(SCENE, PPM, 4.0, 30.0, 2.0)


def snap(tex, bg=None, finger=None):
    """拍一張：finger = (x, y, 半徑[, 顏色]) mm 的圓蓋在照片上（沒給顏色是膚色）。"""
    _, alpha, _ = synth.make_texture([0, 0, 0, 0], synth.FRONT, np.random.default_rng(0))
    img = synth.render(tex, alpha, np.random.default_rng(1), scene=SCENE, ppm=PPM, corners=CORNERS, blur=1.2, noise=0.01, jpeg=90, bg=stripes() if bg is None else bg)
    if finger:
        M = cv2.getPerspectiveTransform(card.MM_CORNERS.astype(np.float32), np.float32(CORNERS))
        t = np.linspace(0, 2 * np.pi, 90)
        p = np.stack([finger[0] + finger[2] * np.cos(t), finger[1] + finger[2] * np.sin(t)], 1).astype(np.float32)
        cv2.fillPoly(img, [np.round(cv2.perspectiveTransform(p[None], M)[0]).astype(np.int32)], finger[3] if len(finger) > 3 else (0.80, 0.62, 0.50))
    return img


def off_by(loc):
    """每一邊的切邊差多少 mm（四個角各差多少裡，那一邊的兩個角取最大）。"""
    M = cv2.getPerspectiveTransform(np.float32(CORNERS), card.MM_CORNERS.astype(np.float32))
    d = np.abs(cv2.perspectiveTransform(np.float32(loc["corners"])[None], M)[0] - card.MM_CORNERS)
    return {"top": d[:2, 1].max(), "right": d[1:3, 0].max(), "bottom": d[2:, 1].max(), "left": d[[0, 3], 0].max()}


def unconfirmed(rgb, loc):
    """印刷找到的那一面：四邊都確認不了，置中不量、不算，也不留數字。"""
    assert loc["print_match"]["lost"] == list(SIDES) and all(e["lost"] for e in loc["edges"].values())
    for c in (frameless.front(rgb, loc, None, "pokemon-en"), frameless.back(rgb, loc, "pokemon-en")):
        c = frameless.drop_lost(c, loc["print_match"]["lost"])
        assert grade.cap_axes(c) == [] and not c["ok"] and {(r["use"], r["why"], r["pct"]) for r in c["axes"].values()} == {("none", "edge_lost", None)}
        assert c["reason"] == frameless.NO_WHY["edge_lost"] and not {"lr", "tb", "left_pct", "top_pct"} & set(c)      # 兩個方向同一句，只講一次
    return True


@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (0.9, -0.7)])
def test_l_the_outline_is_where_the_print_is_and_no_side_is_confirmed(refs, dx, dy):
    """切邊看得很清楚的照片也一樣：外框跟著印刷走（印刷往右 0.9、往上 0.7 mm），四邊都不算切邊。"""
    refs(art())
    rgb, loc, turned = printmatch.locate(snap(moved(art(), dx, dy)), None, "front")
    pm, off = loc["print_match"], off_by(loc)
    assert (pm["kind"], pm["id"], turned) == ("official", "tst-1", False) and pm["share"] > printmatch.GATE_SHARE and unconfirmed(rgb, loc)
    assert all(abs(off[s] - abs(v)) < 0.1 for s, v in (("left", dx), ("right", dx), ("top", dy), ("bottom", dy))), off
    assert set(loc) >= set(card.locate(snap(art(), bg=np.full((*SCENE, 3), 0.05, np.float32))))      # 欄位和 card.locate 的一樣


def test_l_the_photo_can_be_upside_down(refs):
    refs(art())
    rgb, loc, turned = printmatch.locate(snap(art())[::-1, ::-1], None, "front")
    assert turned and max(off_by(loc).values()) < 0.15


def test_l_another_card_is_never_accepted(refs):
    refs(art(8), "tst-2", "1/100")
    assert printmatch.locate(snap(art()), None, "front", number="1/100") is None


def earlier_scan(sid="20990101-000001-aa01", **face_):
    """收藏裡以前掃的同一張卡，存的轉正圖多含 1 mm 的背景（外框抓大了）。"""
    ppm, m = 25.0, damage.MARGIN_MM + 1.0
    w, h = int((63 + 2 * m) * ppm), int((88 + 2 * m) * ppm)
    big = np.full((h, w, 3), 0.4, np.float32)
    x = int(m * ppm)
    big[x:x + int(88 * ppm), x:x + int(63 * ppm)] = cv2.resize(art(), (int(63 * ppm), int(88 * ppm)), interpolation=cv2.INTER_AREA)
    big = cv2.resize(big, (int((63 + 2 * damage.MARGIN_MM) * ppm), int((88 + 2 * damage.MARGIN_MM) * ppm)))      # 65 × 90 mm 當成 63 × 88 存
    (store.ROOT / sid / "img").mkdir(parents=True)
    cv2.imwrite(str(store.ROOT / sid / "img" / "front_original.jpg"), (big[..., ::-1] * 255).astype(np.uint8))
    (store.ROOT / sid / "result.json").write_text(json.dumps({"id": sid, "faces": {"front": dict({"ok": True}, **face_)}}))
    return sid


FRAMED = (2.5, 2.5, 2.6, 2.6)


def sleeved(left=1.5, right=1.5, top=1.5, bottom=1.5):
    """花紋墊子上放一個單色的卡套，四邊各比卡片大這麼多 mm：顏色和卡片的邊框一樣，露出來的那一邊看不到真的切邊，只看得到卡套的邊。"""
    M = cv2.getPerspectiveTransform(card.MM_CORNERS.astype(np.float32), np.float32(CORNERS))
    q = card.MM_CORNERS + np.float32([[-left, -top], [right, -top], [right, bottom], [-left, bottom]])
    bg = stripes()
    cv2.fillPoly(bg, [np.round(cv2.perspectiveTransform(q.astype(np.float32)[None], M)[0]).astype(np.int32)], (0.93, 0.80, 0.20))
    return bg


def test_l_an_earlier_scan_only_says_where_the_print_is(refs):
    """以前的掃描可能多含背景：四邊都不算；印刷的位置照樣對得到（卡面的傷照看）。"""
    sid = earlier_scan()
    rgb, loc, _ = printmatch.locate(snap(moved(art(), 0.5, 0.0)), None, "front", scan_id="other")
    pm = loc["print_match"]
    assert (pm["kind"], pm["id"]) == ("scan", sid) and unconfirmed(rgb, loc) and max(off_by(loc).values()) < 1.7
    assert printmatch.locate(snap(art()), None, "front", scan_id=sid) is None                            # 不拿自己當範本


@pytest.mark.parametrize("template", ["earlier scan", "cropped picture", "whole picture"])
def test_l_the_edge_of_a_sleeve_is_never_the_edge_of_the_card(refs, template):
    """卡套的邊在四邊外面 1.5 mm：不管拿哪一種圖來對，都不是切邊。"""
    tex = frame(art(), FRAMED)
    if template == "earlier scan":
        earlier_scan()
    else:
        refs(tex, crop=0.02 if template == "cropped picture" else 0.0)
    rgb, loc, _ = printmatch.locate(snap(tex, sleeved()), None, "front", scan_id="other")
    assert unconfirmed(rgb, loc)


@pytest.mark.parametrize("scale,out_mm", [(1.002, 0.3), (1.005, 0.32), (1.008, 0.5), (1.013, 0.8), (1.013, 1.1)])
def test_l_a_larger_print_cannot_make_a_sleeve_look_like_the_cut_edge(refs, scale, out_mm):
    """真的印刷是官方圖的 0.992–1.013 倍（frameless.SCALE）：印刷大一點、右邊和下邊又各露出一點卡套，加起來的寬度剛好是 63、88 mm。
    以前就這樣確認了錯的切邊，算進分數。"""
    tex = frame(art(), FRAMED)
    refs(tex)
    h, w = tex.shape[:2]
    big = cv2.warpAffine(tex, np.float64([[scale, 0, (1 - scale) * w / 2], [0, scale, (1 - scale) * h / 2]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    rgb, loc, _ = printmatch.locate(snap(big, sleeved(0, out_mm, 0, min(1.1, out_mm * 88 / 63))), None, "front")
    assert unconfirmed(rgb, loc)


# ---------------------------------------------------------------- 評級盒、寬高比：都是從切邊算的，切邊不知道就不能用

def on_a_mat(crop=1.4):
    """沒有裝盒的卡放在一塊比它大 7 mm 的墊子上；拿來對的圖四邊各裁掉 1.4 mm：印刷推的外框在真的切邊裡面，
    切邊看起來像評級盒的凹槽、墊子的邊像盒子的外緣。"""
    M = cv2.getPerspectiveTransform(card.MM_CORNERS.astype(np.float32), np.float32(CORNERS))
    bg = np.full((*SCENE, 3), 0.75, np.float32)
    q = card.MM_CORNERS + np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 7.0
    cv2.fillPoly(bg, [np.round(cv2.perspectiveTransform(q.astype(np.float32)[None], M)[0]).astype(np.int32)], (0.12, 0.14, 0.20))
    return snap(frame(art(), (3.0, 3.0, 3.0, 3.0)), bg), dict(crop=crop)


def test_l_the_cut_edge_of_a_bare_card_is_not_the_ridge_of_a_case(refs):
    img, k = on_a_mat()
    refs(frame(art(), (3.0, 3.0, 3.0, 3.0)), **k)
    rgb, loc, _ = printmatch.locate(img, None, "front")
    assert scan.slab.geometry(rgb, loc)["in_slab"]                                  # 只看形狀會說有盒子
    assert not loc["slab"]["in_slab"] and loc["slab"]["label_side"] is None and not any(w["code"] == "slab" for w in loc["warnings"])


READ = {"grader": "PSA", "grade": 10, "grade_text": "GEM MT 10", "cert": None, "card_line": [], "label_text": "x", "confidence": 0.9}


@pytest.mark.parametrize("label", [None, READ], ids=["no label", "a label was read"])
def test_l_only_a_label_that_was_read_says_in_a_case(monkeypatch, tmp_path, label):
    """照印刷找到的那一面：形狀像評級盒（有標籤的邊）不算，讀到標籤才算。沒有裝盒的卡，照樣和收藏裡同一個印刷的卡對。"""
    monkeypatch.setattr(printmatch, "covered", lambda *a: np.zeros((88, 63), bool))
    monkeypatch.setattr(scan.slab, "geometry", lambda *a: {"in_slab": True, "confidence": 1.0, "label_side": "top", "ridges": {}, "walls": {}, "band": {}, "why": "像評級盒"})
    monkeypatch.setattr(scan.slab, "read_label", lambda *a: label)
    info = scan.slab.info
    locate, found = _as_print()
    real = scan.analyse_face
    monkeypatch.setattr(scan, "analyse_face", lambda *a, **k: monkeypatch.setattr(scan.slab, "info", info) or real(*a, **k))      # _analyse 把讀標籤換成假的：換回來
    d, _, _ = _run(monkeypatch, tmp_path, locate, found)
    cased = label is not None
    assert d["in_slab"] is cased and d["holder"] is None and (d["slab"] is not None) is cased and scan.HOLDER_TEXT not in d["warnings"]
    assert not any("誤差" in t for t in (d["centering"].get("warnings") or []))         # 沒有量置中：不說「多算 ±0.5 mm 的誤差」
    s = cards.summarize("x", {"card": {"name": "A", "official_id": "tst-1", "verified": True}, "faces": {"back": d}, "slab": scan.merge_slab({"back": d})})
    monkeypatch.setattr(cards, "_official_ids", lambda c: {"tst-1"})
    monkeypatch.setattr(cards, "scan_summary", lambda x: {"in_slab": False})
    assert bool(cards._print_twins({"cards": [{"id": "c1", "scans": ["y"]}]}, s)) is not cased


def test_l_no_word_about_an_edge_that_is_off_when_no_centring_is_measured(refs):
    """拿來對的圖上下各多裁一點：外框的寬高比不對。四邊都不算、置中不量，就不說「有一邊的外緣可能偏了」「誤差範圍已經加大」。"""
    from tcg_grader import quality
    tex = art()
    h, w = tex.shape[:2]
    for cut_mm in (1.4, 2.6):                                                            # 差 1.6%（可能偏了多少）、3%（可能不是外緣）
        c = int(cut_mm / 2 * TEX)
        refs(cv2.resize(tex[c:h - c], (w, h), interpolation=cv2.INTER_AREA))
        frameless._pics.clear()
        reference._ref_cache.clear()
        rgb, loc, _ = printmatch.locate(snap(tex), None, "front")
        assert abs(loc["aspect_err"]) > card.ASPECT_LOW + card.aspect_slack(loc["tilt_deg"])
        q = quality.check(rgb, loc)
        assert not any("寬高比" in t or "加大" in t for t in q["warn"] + q["fail"] + q["confidence_reasons"] + [x["text"] for x in loc["warnings"]])
        assert sum("切邊確認不了" in t for t in q["warn"]) == 4 and q["confidence"] != "高"


def _al(**k):
    g = np.array([[x, y] for x in range(5, 60, 11) for y in range(5, 85, 16)], float)
    return dict({"turned": False, "patches": 15, "inliers": 100, "residual_mm": 0.05, "to_photo": reference._fit_poly(g, g, np.ones(len(g)))}, **k)


@pytest.mark.parametrize("al,ok", [(_al(), True), (_al(patches=14), False), (_al(inliers=99), False), (_al(turned=True), False), (None, False)],
                         ids=["at the limits", "share", "inliers", "turned", "no alignment"])
def test_l_the_print_has_to_match_well(monkeypatch, al, ok):
    """30 塊：一半（15 塊）對得上、粗對齊內點 100 才收。"""
    monkeypatch.setattr(reference, "_work", lambda *a: None)
    monkeypatch.setattr(reference, "_align", lambda *a: al)
    tpl = {"target": {"patches": [(x * P_, y * P_) for x in range(5, 60, 11) for y in range(5, 85, 14)]}}
    assert len(tpl["target"]["patches"]) == 30
    H = np.diag([20.0, 20.0, 1.0])
    assert (printmatch._refine(np.zeros((2000, 1500, 3)), H, tpl) is not None) is ok
    monkeypatch.setattr(reference, "_align", _never)
    fold = cv2.getPerspectiveTransform(card.MM_CORNERS.astype(np.float32), np.float32([[0, 0], [1200, 1700], [1200, 0], [0, 1700]]))
    for bad in (np.diag([4.0, 4.0, 1.0]), np.diag([50.0, 50.0, 1.0]), fold):                            # 太小、比照片大一倍、折起來的
        assert printmatch._refine(np.zeros((2000, 1500, 3)), bad, tpl) is None


P_ = reference.WORK_PPM


def test_l_the_print_may_not_be_off_by_more_than_the_alignment_allows(refs, monkeypatch):
    """對完還差多少（殘差中位數）的上限在 reference._align：超過就當成對不上。"""
    refs(art())
    assert reference.MAX_RESIDUAL_MM == 0.1 and printmatch.locate(snap(art()), None, "front")[1]["print_match"]["residual_mm"] < 0.03
    monkeypatch.setattr(reference, "MAX_RESIDUAL_MM", 1e-6)
    assert printmatch.locate(snap(art()), None, "front") is None


def test_l_the_newest_templates_are_tried_first_and_earlier_scans_keep_their_places(refs):
    """refs/ 有 45 張圖、收藏有 12 次可以用的掃描：以前只試最舊的 40 張圖，一次掃描都沒有試。"""
    idx = {}
    for k in range(45):
        (reference.REFS / ("p%02d.png" % k)).write_bytes(b"x")
        idx["k|%d" % k] = {"id": "id-%02d" % k, "number": "%d/99" % k, "file": "p%02d.png" % k}
    (reference.REFS / "index.json").write_text(json.dumps(idx))
    ids = ["20990101-0000%02d-aa%02d" % (k, k) for k in range(12)]
    for sid in ids:
        (store.ROOT / sid / "img").mkdir(parents=True)
        (store.ROOT / sid / "img" / "front_original.jpg").write_bytes(b"x")
        (store.ROOT / sid / "result.json").write_text(json.dumps({"id": sid, "faces": {"front": {"ok": True}}}))
    for k, extra in ((0, {"in_slab": True}), (1, {"print_match": {"kind": "official"}}), (2, {"ok": False})):   # 這些不拿來當範本
        (store.ROOT / ids[k] / "result.json").write_text(json.dumps({"id": ids[k], "faces": {"front": dict({"ok": True}, **extra)}}))
    names = lambda *a: [[t[1] for t in g] for g in printmatch._groups("front", *a)]
    first, rest, scans = names("3/99", ids[11])
    assert first == ["id-03"] and rest[:2] == ["id-44", "id-43"] and scans == ids[10:2:-1] and len(first + rest + scans) == printmatch.MAX_TEMPLATES
    (reference.REFS / "index.json").write_text(json.dumps({k: idx[k] for k in list(idx)[:5]}))
    assert [len(g) for g in names(None, None)] == [5, 9]


def test_l_a_finger_is_recorded_as_covered(refs):
    refs(art())
    rgb, loc, _ = printmatch.locate(snap(art(), finger=(63.0, 40.0, 8.0)), None, "front")
    hid = printmatch.covered(rgb, loc, loc["template"])
    assert hid[36:44, 58:62].all() and not hid[:28].any() and not hid[53:].any() and not hid[:, :50].any()
    rgb, loc, _ = printmatch.locate(snap(art()), None, "front")
    assert not printmatch.covered(rgb, loc, loc["template"]).any()
    rgb, loc, _ = printmatch.locate(snap(art(), finger=(63.0, 40.0, 8.0, (0.98, 0.98, 0.97))), None, "front")
    assert not printmatch.covered(rgb, loc, loc["template"]).any()           # 很亮、沒有顏色的是反光：另外一套規則管


# ---------------------------------------------------------------- L：整條流程

def _run(monkeypatch, tmp_path, locate, found):
    monkeypatch.setattr(printmatch, "locate", found)
    if locate:
        monkeypatch.setattr(card, "locate", locate)
    return _analyse(monkeypatch, tmp_path, {"face": "back", "back_design": "pokemon-en"})


def _never(*a, **k):
    raise AssertionError("找得到的卡片不可以走這條路")


def _as_print(small=False, turned=False):
    """card.locate 找不到（或抓到的外框太小），printmatch.locate 給同一個外框、多了 print_match。"""
    real = card.locate

    def locate(rgb, exif=None):
        if not small:
            raise ValueError(card.NOT_FOUND_TEXT)
        return dict(real(rgb, exif), silhouette_ratio=0.5)

    def found(rgb, exif, face, scan_id=None, number=None):
        loc = card.describe(rgb, exif, card.fit_outer_edges(rgb, real(rgb, exif)["corners"], lost=SIDES), "print")
        return rgb, dict(loc, template={}, print_match={"kind": "back-model", "id": None, "inliers": 200, "share": 0.7,
                                                        "residual_mm": 0.03, "lost": list(SIDES), "tried": 1}), turned
    return locate, found


def test_l_a_card_that_is_found_never_reaches_the_print_search(monkeypatch, tmp_path):
    d, added, _ = _run(monkeypatch, tmp_path, None, _never)
    assert d["ok"] and added and "print_match" not in d and not any("印刷對出來" in w for w in d["warnings"])


@pytest.mark.parametrize("small", [False, True], ids=["not found", "refused for its size"])
def test_l_the_print_search_cures_the_refusal(monkeypatch, tmp_path, small):
    monkeypatch.setattr(printmatch, "covered", lambda *a: np.zeros((88, 63), bool))
    d, added, _ = _run(monkeypatch, tmp_path, *_as_print(small=small))
    assert d["ok"] and not d["centering"]["ok"] and not any("比卡片的輪廓小" in t for t in d["quality"]["fail"] + d["quality"]["warn"])
    assert d["warnings"][0] == scan.PRINT_TEXT and not added and d["back_model"]["why"] == scan.PRINT_MODEL_TEXT
    json.dumps({k: v for k, v in d.items() if k in ("print_match", "warnings", "centering")}, default=float)
    assert "template" not in d


def test_l_without_a_match_the_old_answers_stay(monkeypatch, tmp_path):
    (locate, _), (tiny, _) = _as_print(), _as_print(small=True)
    d, _, _ = _run(monkeypatch, tmp_path, locate, lambda *a, **k: None)
    assert d["error"] == card.NOT_FOUND_TEXT and not d["ok"]
    d, _, _ = _run(monkeypatch, tmp_path, tiny, lambda *a, **k: None)
    assert not d["ok"] and "比卡片的輪廓小" in d["error"]


def test_l_edges_and_covered_places_are_not_checked_and_never_clean(monkeypatch, tmp_path):
    """四邊都確認不了、中間被蓋住一塊：合成的背面左上角有 3 mm 的磨白，那裡不列、不說乾淨。"""
    hid = np.zeros((88, 63), bool)
    hid[40:50, 20:30] = True
    monkeypatch.setattr(printmatch, "covered", lambda *a: hid)
    d, _, _ = _run(monkeypatch, tmp_path, *_as_print())
    z = d["zones"]
    assert {st["skip"] for g in ("corners", "edges") for st in z[g].values()} == {"edge"}
    assert {r["why"] for r in d["centering"]["axes"].values()} == {"edge_lost"}
    assert scan.COVER_TEXT in d["warnings"] and np.array(z["glare_grid"], bool)[hid].all()
    assert all(not hid[int(min(c["y_mm"], 87)), int(min(c["x_mm"], 62))] and c.get("zone") not in ("corner", "edge") for c in d["candidates"])
    un = {u["where"]: u for u in grade.unchecked(d)}
    assert len(un) == 8 and all(u["why"] == "edge" and "切邊" in u["text"] for u in un.values())


@pytest.mark.parametrize("c,hidden", [
    ({"x_mm": 30, "y_mm": 40}, False), ({"x_mm": 10.5, "y_mm": 40, "w_mm": 0.4}, True), ({"x_mm": 12.5, "y_mm": 40, "w_mm": 3.2}, True), ({"x_mm": 12.5, "y_mm": 40, "w_mm": 0.4}, False),
    ({"x_mm": 30, "y_mm": 2.9}, True), ({"x_mm": 30, "y_mm": 3.1}, False), ({"x_mm": 60, "y_mm": 4, "zone": "corner", "where": "TR"}, True),
    ({"x_mm": 60, "y_mm": 84, "zone": "corner", "where": "BR"}, False), ({"x_mm": 30, "y_mm": 4, "zone": "edge", "where": "top"}, True)],
    ids=["clear", "inside", "touches it", "beside it", "near the lost edge", "further in", "lost corner", "other corner", "lost side"])
def test_l_which_marks_are_dropped(c, hidden):
    """蓋住的是 x 9–11、y 39–42 mm；上邊的切邊確認不了：往內 3 mm 看到的可能是背景。"""
    hid = np.zeros((88, 63), bool)
    hid[39:42, 9:11] = True
    assert scan._under(c, hid, ["top"]) is hidden


def test_l_marks_unjudged_places_and_the_rim_all_leave_out_what_was_hidden(monkeypatch, tmp_path):
    """三張清單各自要拿掉：候選、沒判的、掃光看到的卡邊的白。卡面中間的照留。"""
    monkeypatch.setattr(printmatch, "covered", lambda *a: np.zeros((88, 63), bool))
    mark = {"x_mm": 30.0, "y_mm": 86.0, "w_mm": 1.0, "h_mm": 1.0, "zone": "edge", "where": "bottom", "halves": True, "explained": None, "score": 5.0}
    monkeypatch.setattr(scan, "_sweep", lambda *a: ({"ok": True, "warnings": []}, {"rim": [mark], "candidates": [], "stains": [], "glint": {}}))
    monkeypatch.setattr(scan, "_sweep_views", lambda *a: [])
    real = scan.analyse_face
    monkeypatch.setattr(scan, "analyse_face", lambda p, f, extra, *a, **k: real(p, f, Path("x.mov"), *a, **k))
    real_detect = damage.detect
    speck = {"x_mm": 20.0, "y_mm": 70.0, "w_mm": 1.0, "h_mm": 1.0, "zone": "border", "where": "left", "kind": "white speck", "class": "unsure", "score": 1.0, "id": "made-up", "source": "photo"}
    monkeypatch.setattr(damage, "detect", lambda *a, **k: (lambda d: dict(d, unjudged=list(d["unjudged"]) + [speck], candidates=list(d["candidates"]) + [dict(speck, x_mm=40.0, id="made-up-2")]))(real_detect(*a, **k)))
    size = lambda d: [len(d["candidates"]), len(d["unjudged"]), len(d["rim"])]
    way = _as_print()
    seen = size(_run(monkeypatch, tmp_path / "a", *way)[0])
    assert min(seen[:2]) > 0 and seen[2] == 0                                      # 卡邊的白都在往內 3 mm 裡：一律拿掉
    monkeypatch.setattr(scan, "_under", lambda *a: True)
    assert size(_run(monkeypatch, tmp_path / "b", *way)[0]) == [0, 0, 0]


@pytest.mark.parametrize("upside_down", [False, True])
def test_l_the_search_knows_the_number_and_the_scan_and_the_page_what_was_found(monkeypatch, tmp_path, upside_down):
    asked = []
    locate, found = _as_print(small=True, turned=True)
    monkeypatch.setattr(card, "locate", locate)
    monkeypatch.setattr(printmatch, "locate", lambda rgb, exif, face, scan_id=None, number=None: asked.append((face, scan_id, number)) or found(rgb, exif, face))
    monkeypatch.setattr(printmatch, "covered", lambda *a: np.zeros((88, 63), bool))
    real = scan.analyse_face
    monkeypatch.setattr(scan, "analyse_face", lambda p, f, extra, folder, card_id: real(p, f, extra, folder, card_id, scan_id="this-one"))
    d, _, _ = _analyse(monkeypatch, tmp_path, {"face": "back", "back_design": "pokemon-en", "number": "12/34", "upside_down": upside_down})
    assert asked == [("back", "this-one", "12/34")] and d["rotated180"] is not upside_down
    assert scan.PRINT_TEXT in d["warnings"]
    assert not any("色差 0" in t for t in d["quality"]["warn"] + d["quality"]["fail"])                    # 四邊都沒有量：不說「和背景的顏色幾乎一樣（色差 0.0）」


def test_l_a_print_located_face_is_not_searched_again_in_the_mirror(monkeypatch):
    img, loc = shoot(frame(art(), (2.5, 2.5, 2.6, 2.6)))
    monkeypatch.setattr(card, "flip_moves", _never)
    front(img, dict(loc, print_match={"lost": list(SIDES)}))


def test_l_the_ai_sees_the_same_outline_as_the_scan(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    f = store.path(sid) / "upload" / "front.jpg"
    f.write_bytes(b"x")
    (store.path(sid) / "result.json").write_text(json.dumps({"id": sid, "faces": {"front": {"ok": True, "candidates": [], "identify": {"number": "12/34"}, "print_match": {"kind": "official"}}}}))
    monkeypatch.setattr(scan, "_open", lambda p: (np.zeros((4, 4, 3)), None))
    monkeypatch.setattr(card, "locate", _never)
    monkeypatch.setattr(scan.aijudge, "available", lambda: {"ok": True, "provider": "claude", "model": "m", "reason": ""})
    monkeypatch.setattr(printmatch, "locate", lambda rgb, exif, face, scan_id, number: (rgb, {"asked": (face, scan_id, number)}, False))
    seen = []
    monkeypatch.setattr(scan.aijudge, "views_for", lambda rgb, loc, cands: seen.append(loc["asked"]) or [])   # 穩定輪之後：切圖用的外框在這裡
    monkeypatch.setattr(scan.aijudge, "judge", lambda rgb, loc, c, face, views=None: {"items": []})
    scan.judge_ai(sid, "front")
    assert seen == [("front", sid, "12/34")]


# ---------------------------------------------------------------- 手拉的框線

@pytest.mark.parametrize("name,extra,lines,kept", [
    ("front", {}, (2.5, 60.5, 2.5, 85.5), True), ("front", {}, (6.1, 60.6, 2.1, 83.9), False), ("back", {}, (6.1, 60.6, 2.1, 83.9), True),
    ("front", {"print_match": {"lost": list(SIDES)}}, (2.5, 60.5, 2.5, 85.5), False), ("back", {"print_match": {"lost": list(SIDES)}}, (2.5, 60.5, 2.5, 85.5), False)],
    ids=["a frame", "unequal design", "a back", "a front found by its print", "a back found by its print"])
def test_r2_lines_drawn_by_hand_follow_the_same_rules(monkeypatch, tmp_path, name, extra, lines, kept):
    """切邊確認不了的方向、邊框本來就不一樣寬的卡：手拉的線不能把它變成算進分數。"""
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    img, loc = shoot(frame(art(), (2.5, 2.5, 2.5, 2.5)))
    faces = {n: dict(face(), geom={"Hinv": np.array(loc["Hinv"]).tolist(), "edge_curve": {s: {"pos_mm": [0, 88], "offset_mm": [0, 0], "measured": [True, True]} for s in SIDES}}) for n in ("front", "back")}
    faces[name].update(extra)
    store.save(sid, judge(faces)) if hasattr(store, "save") else (store.path(sid) / "result.json").write_text(json.dumps(judge(faces), default=float))
    ln = dict(zip(("left", "right", "top", "bottom"), lines))
    draw = lambda: scan.adjust(sid, name, card.MM_CORNERS.tolist(), ln)
    if kept:
        assert draw()["faces"][name]["centering_manual"]["ok"]
    else:
        with pytest.raises(ValueError, match="再掃一次|不是置中"):
            draw()
        assert store.load(sid)["faces"][name].get("centering_manual") is None


# ---------------------------------------------------------------- 判定的句子、角的標記

def test_l_hidden_corners_are_explained_and_cannot_be_judged_on_the_picture():
    lost = dict(zone(judged=0.0), skip="edge")
    f = face(zones={"TL": lost, "TR": lost, "top": lost, "BR": dict(zone(judged=0.0), skip="covered")})
    v = judge({"front": f, "back": face()})["verdict"]
    said = "\n".join([v["headline"], v["reason"]] + [r["text"] for r in v["reasons"]] + v["notes"])
    assert "左上角、右上角" in said and "切邊在照片裡確認不了" in said and "被手指或東西蓋住" in said and "可以再掃一次" in said
    assert not any(r["kind"] == "unchecked" and grade.ASK_TEXT in r["text"] for r in v["reasons"])
    for w, why in (("TL", "edge"), ("BR", "covered")):
        t = grade.corner_ask(f, {}, w)
        assert grade.HIDDEN_TEXT[why] in t and "判過" not in t and "再掃一次" in t
    assert "判過" in grade.corner_ask(f, {}, "BL")


@needs_node
def test_l_the_page_gives_each_unchecked_corner_its_own_advice():
    from test_web import ASK_SCAN_NAMES, ASK_STUBS
    stubs = ASK_STUBS.replace("skipTip = () => '換深色的背景再拍一次'", "skipTip = (r, f, w) => (w === '切邊確認不了' ? '可以再掃一次' : null)")
    body = """
      const r = R(null, false), z = r.faces.back.zones.corners;
      z.TL = Z({skip0: '切邊確認不了'}); z.TR = Z({skip0: '切邊確認不了'}); z.BR = Z({skip0: 'foil'}); z.BL = Z({skip0: 'foil'});
      const head = () => txt(find(cornerStrip(r, 'back'), (x) => cls(x) === 'cs-head')[0]);
      const two = head(); z.BR = Z({skip0: '切邊確認不了'}); z.BL = Z({skip0: '切邊確認不了'});
      return [two, head()];"""
    two, same = run_async(ASK_SCAN_NAMES + ["cornerStrip"], body, stubs)
    assert two.endswith("2 個角沒檢查：可以再掃一次・2 個角沒檢查") and same.endswith("4 個角沒檢查：可以再掃一次") and "・" not in same


def test_l_the_card_page_does_not_ask_you_to_judge_a_corner_that_cannot_be_seen():
    from test_web import run_js
    stubs = """const PRINT_WORD = 'p', SLAB_UNSEEN = 'slab', UNK_WORD = {edge: '切邊確認不了', covered: '被東西蓋住', glare: '被反光擋住'}; let WHY = 'edge';
const unseenWhy = () => WHY, ownOnly = () => false;\n"""
    say = run_js(["siteWhat"], """
      const s = {status: 'unseen', zone: 'corner', where: 'TL'}, out = [];
      for (const w of ['edge', 'covered', 'glare']) { WHY = w; out.push(siteWhat({merged: {}}, s)); }
      return out;""", stubs)
    assert all("放大圖也看不出來，可以再掃一次" in t for t in say[:2]) and "再掃" not in say[2]


def test_l_a_lost_side_of_a_full_art_card_is_not_called_looked_at():
    """滿版卡：找不到切邊、被蓋住的角和邊不能說「看過了」；其他的照舊。"""
    ok, lost = {"judged_fraction": 1.0}, {"judged_fraction": 0.0, "skip": "edge"}
    face = {"full_art": True, "zones": {"corners": {"TL": lost, "TR": lost, "BR": ok, "BL": dict(lost, skip="covered")},
                                        "edges": {"top": lost, "right": ok, "bottom": ok, "left": ok}}}
    un = {u["where"]: u for u in grade.unchecked(face)}
    assert {w: u["why"] for w, u in un.items()} == {"TL": "edge", "TR": "edge", "BR": "foil", "BL": "covered", "top": "edge", "right": "foil", "bottom": "foil", "left": "foil"}
    assert "看過" not in un["TL"]["text"] and un["TL"]["text"] == grade.HIDDEN_TEXT["edge"]


def test_l_whole_card_a_side_hidden_in_one_scan_counts_as_looked_at_only_if_another_scan_saw_it(monkeypatch):
    """滿版卡掃兩次：這一次上邊找不到切邊。別次看過就是「看過、不能說乾淨」；兩次都找不到就不能說看過。"""
    seen = []
    real = grade.no_dent_check
    monkeypatch.setattr(grade, "no_dent_check", lambda faces, judged: seen.append(faces) or real(faces, judged))

    def whole(*hidden):
        seen.clear()
        res = []
        for n, h in enumerate(hidden):
            f = {"front": full_art(blocked=()), "back": face()}
            for w in ("TL", "TR", "top") if h else ():
                f["front"]["zones"]["edges" if w == "top" else "corners"][w] = dict(zone(judged=0.0), skip="edge")
            res.append(("20990101-00000%d-aa0%d" % (n + 1, n + 1), judge(f)))
        seen.clear()
        m = grade.card_merge(res)
        return m, {u["where"]: u["why"] for u in seen[-1]["front"]["unchecked"]}
    for order in ((True, False), (False, True)):
        m, why = whole(*order)
        assert why["TL"] == why["top"] == why["BR"] == "foil"
        assert next(x for x in m["sites"] if x["key"] == "front-TL")["text"] == grade.FOIL_TEXT
    m, why = whole(True, True)
    assert why["top"] == "edge" and why["TL"] == "glare" and why["BR"] == "foil"
    assert "看過" not in next(x for x in m["sites"] if x["key"] == "front-TL")["text"]


def test_l6_a_card_found_through_an_earlier_scan_is_only_offered(root):  # noqa: F811
    a, b = "20990101-000001-aa01", "20990101-000002-aa02"
    mk(root, a, name="Sylveon", low=8, high=8, text="8")
    cards.scan_place(a)
    p = root / b / "result.json"
    mk(root, b, name="Something", low=8, high=8, text="8")
    r = json.loads(p.read_text())
    r["faces"]["front"]["print_match"] = {"kind": "scan", "id": a}
    p.write_text(json.dumps(r))
    got = cards.scan_place(b)
    assert got["unplaced"] and got["card"] is None and [m["reason"] for m in got["match"]] == ["print_scan"]
    assert "是同一張嗎" in got["match"][0]["reason_text"] and "可能是" in got["match"][0]["reason_text"]


def test_l6_a_template_scan_that_is_not_filed_yet_still_leads_to_the_question(root):  # noqa: F811
    """拿來對的那一次自己還在「還沒歸位」：新的掃描讀到別的卡名，以前會自己變成新的一張。"""
    a0, a, b, d = ("20990101-00000%d-aa0%d" % (k, k) for k in range(4))
    for sid in (a0, a):
        mk(root, sid, name="Sylveon", low=8, high=8, text="8")
        cards.scan_place(sid)
    got = []
    for sid, kind in ((b, "scan"), (d, "official")):
        mk(root, sid, name="Something", low=8, high=8, text="8")
        p = root / sid / "result.json"
        r = json.loads(p.read_text())
        r["faces"]["front"]["print_match"] = {"kind": kind, "id": a}
        p.write_text(json.dumps(r))
        got.append(cards.scan_place(sid))
    got, other = got
    assert got["unplaced"] and got["card"] is None and [m["name"] for m in got["match"]] == ["Sylveon"]
    assert other["card"]["name"] == "Something"                 # 照官方圖找到的：和以前一樣


# ---------------------------------------------------------------- E：邊框本來就不一樣寬

E_CARD = (7.0, 2.3, 2.2, 5.6)      # 公開的 37 張 e-Card 的中間值（左、右、上、下 mm）


def test_e_an_unequal_design_is_shown_but_not_counted():
    c = front(*shoot(frame(art(), E_CARD)))
    assert grade.cap_axes(c) == [] and {r["why"] for r in c["axes"].values()} == {"uneven"}
    for r in c["axes"].values():
        assert r["pct"] and "可能本來就不是四邊一樣寬" in r["text"] and "不會改變分數" in r["text"] and not r["check"]


def test_e_an_unequal_design_that_looks_like_a_whole_frame_is_not_counted():
    """左＋右和上＋下差不到 0.9 mm（公開的 ecard2-113：8.43、7.74，擁有者的那張也是這樣）：以前當成整圈的印刷框，算進分數。"""
    c = front(*shoot(frame(art(), (6.1, 2.35, 2.15, 5.6))))
    assert frameless._whole_frame(c) if c["ok"] else True
    assert grade.cap_axes(c) == [] and {r["why"] for r in c["axes"].values()} == {"uneven"}


@pytest.mark.parametrize("widths", [(4.4, 1.6, 3.4, 3.3), (3.05, 3.0, 3.4, 3.35), (3.45, 3.35, 3.4, 3.35)],
                         ids=["cut 73/27", "the widest true frame", "just under the limit"])
def test_e_a_card_cut_off_centre_still_counts(widths):
    c = front(*shoot(frame(art(), widths)))
    assert c["ok"] and grade.cap_axes(c) == ["lr", "tb"] and abs(c["left_pct"] - 100 * widths[0] / (widths[0] + widths[1])) < 0.8


def test_e_just_over_the_limit_is_uneven():
    """公開的 e-Card 量得到寬邊的最窄 8.10 mm：7.4 mm 就不算了。"""
    c = front(*shoot(frame(art(), (4.0, 3.4, 3.7, 3.7))))
    assert grade.cap_axes(c) == [] and {r["why"] for r in c["axes"].values()} == {"uneven"}


def test_e_a_direction_the_picture_agrees_with_still_counts(tmp_path):
    """官方圖四邊都是 4.25 mm 的框：上下和圖對得上，照算；左右和圖差很多，不算（也不說「當成有風險」）。"""
    pic = picture(tmp_path / "v.png", frame(art(), (4.25, 4.25, 4.25, 4.25)))
    c = front(*shoot(frame(art(), (5.0, 3.5, 4.2, 4.3))), [pic])
    assert grade.cap_axes(c) == ["tb"] and (c["axes"]["lr"]["why"], c["axes"]["lr"]["check"]) == ("uneven", False)


@pytest.mark.parametrize("order", [1, -1])
def test_e_an_older_result_that_counted_does_not_win_when_scans_are_merged(order):
    ax = lambda a, mm, b, use, why: frameless.record(a, mm, 0.03, b, "frame", use, why)
    new = {"lr": ax("lr", 2.3, 5.45, "show", "uneven"), "tb": ax("tb", -1.6, 3.4, "show", "uneven")}
    old = {"lr": ax("lr", 2.3, 5.45, "cap", None), "tb": ax("tb", -1.6, 3.4, "cap", None)}
    m = frameless.merge([old, new][::order], True)
    assert {(r["use"], r["why"]) for r in m.values()} == {("show", "uneven")} and old["lr"]["use"] == "cap"      # 存的那一份不改
    assert frameless.merge([old], False)["lr"]["use"] == "cap"                # 背面沒有這條規則


def test_e_the_sentence_stays_when_an_outline_side_is_not_reliable(monkeypatch):
    img, loc = shoot(frame(art(), E_CARD))
    fake_moves(monkeypatch, lr={"left": 0.3})
    r = front(img, loc)["axes"]["lr"]
    assert (r["use"], r["why"]) == ("show", "uneven") and "可能本來就不是四邊一樣寬" in r["text"]


# ---------------------------------------------------------------- E-3：總張數少讀一個數字

def test_e3_a_cut_total_finds_the_card_and_the_picture_decides(world):  # noqa: F811
    pic, info, ident = _card(world, _read(name="Pikachu", number="036/12"))
    assert pic["verified"] and (info["number"], info["official_id"]) == ("036/128", "30th-036")
    assert (ident["set_name"], ident["number"], ident["confirmed_by"]) == ("30th Celebration", "036/128", "picture")
    assert len(world["asked"]) <= 1 + 8 + 1 + 1
    n = len(world["asked"])
    assert _card(world, _read(name="Pikachu", number="036/12"))[0]["verified"]
    assert not any("high" in a or a.startswith("sets") for a in world["asked"][n:]) and len(world["asked"]) - n <= 1 + 8      # 還是只有一張才算：清單要再問，圖不再下載


def test_e3_a_picture_that_does_not_match_leaves_nothing_and_is_not_asked_again(world):  # noqa: F811
    world["memo"]["img"] = _shot(_art(9))
    pic, info, ident = _card(world, _read(name="Pikachu", number="036/12"))
    assert not pic["verified"] and not pic["misread"] and "official_id" not in info and ident["confirmed_by"] is None and _stored() == []
    n = len(world["asked"])
    _card(world, _read(name="Pikachu", number="036/12"))
    assert len(world["asked"]) == n


def _add(world, sid, total, name="Pikachu", image=True):
    """假的資料庫多一個系列，總張數是 total，裡面有一張 036（圖和 30th-036 一樣）。"""
    world["sets"][sid] = ("Set " + sid, sid.upper()[:3], total)
    c = dict(world["cards"]["30th-036"], id=sid + "-036", name=name, image="https://img.invalid/%s/036" % sid, set={"id": sid, "name": "Set " + sid, "cardCount": {"official": total}})
    ART[sid + "-036"] = 2
    if not image:
        c.pop("image")
    world["cards"][c["id"]] = c


@pytest.mark.parametrize("cards_,number,want", [
    ([("big", 125), ("small", 12, "Pikachu", False)], "036/12", ("036/12", "number+name")),
    ([("ra", 108, "Raichu"), ("y", 128, "Pikachu", False), ("z1", 128, "Mew"), ("z2", 128, "Mew"), ("z3", 128, "Mew")], "036/128", ("036/128", "number+name")),
    ([("a%d" % k, 200 + k) for k in range(7)] + [("b", 147), ("c", 149)], "036/14", ("036/14", None)),
    ([("a%d" % k, 200 + k) for k in range(8)] + [("b", 147)], "036/14", ("036/14", None)),
    ([("b", 147), ("c", 149, "Pikachu", False)], "036/14", ("036/14", None)),
    ([("b", 147, "Pikachu", False)], "036/14", ("036/14", None)),
    ([("b", 147, "Raichu")], "036/14", ("036/14", None)),
    ([("b", 147), ("p", 14, "Mew"), ("q", 14, "Mew"), ("r", 14, "Mew"), ("s", 14, "Mew")], "036/14", ("036/14", None)),
    ([("b", 147), ("c", 100), ("d", 102)], "036/14", ("036/147", "picture"))],
    ids=["the exact total wins", "a full total still finds a card without a picture", "nine of them, two fit", "nine of them, one fits", "the other one has no picture", "the only one has no picture", "another name", "many sets of that size", "exactly one"])
def test_e3_a_cut_total_is_the_last_thing_tried(world, cards_, number, want):  # noqa: F811
    """讀到的總張數真的有那一張、或還有別張也對得上（不管有沒有圖、有沒有問到）：不猜。"""
    world["cards"].clear()
    base = dict(CARDS["30th-036"])
    for c in cards_:
        world["cards"]["30th-036"] = base
        _add(world, *c)
    del world["cards"]["30th-036"]
    ident = _card(world, _read(name="Pikachu", number=number))[2]
    assert (ident["number"], ident["confirmed_by"]) == want
    assert want[1] or not any(a.startswith("sets/") for a in world["asked"])     # 不猜的時候，不多問系列、不下載圖


def test_e3_a_stored_card_does_not_answer_for_a_reprint_with_the_same_art(world):  # noqa: F811
    """收藏裡已經有 036/128；這一張是 036/120 的再版（同一張圖），總張數讀成 12：以前不問資料庫，直接當成 036/128。"""
    assert _card(world, _read(name="Pikachu", number="036/128"))[0]["verified"]
    _add(world, "re", 120)
    pic, info, ident = _card(world, _read(name="Pikachu", number="036/12"))
    assert not pic["verified"] and ident["confirmed_by"] is None and _stored() == ["30th-036"]


def test_e3_a_stored_picture_is_kept_when_a_photo_does_not_match_it(world):  # noqa: F811
    assert _card(world, _read(name="Pikachu", number="036/128"))[0]["verified"]
    world["memo"]["img"] = _shot(_art(9))
    assert not _card(world, _read(name="Pikachu", number="036/12"))[0]["verified"] and _stored() == ["30th-036"]


def test_e3_a_cut_total_only_fits_when_it_was_a_guess():
    assert not reference._fits({"number": "036/128"}, "036/12") and reference._fits({"number": "036/128"}, "036/12", guess=True)
    assert not reference._cut_total("035/12", "036/128") and not reference._cut_total("036/128", "036/128") and not reference._cut_total("036", "036/128")


@pytest.mark.parametrize("name,number", [("rachu", "036/12"), ("Pikachu", "036/13"), ("Pikachu", "036/28")], ids=["name", "not a prefix", "the end, not the start"])
def test_e3_other_readings_are_not_completed(world, name, number):  # noqa: F811
    assert not _card(world, _read(name=name, number=number))[0]["verified"] and _stored() == []


def test_e3_two_cards_that_both_fit_are_not_guessed(world):  # noqa: F811
    world["sets"]["old"] = ("Old Set", "OLD", 120)
    world["cards"]["old-36"] = dict(world["cards"]["30th-036"], id="old-36", localId="36", image="https://img.invalid/old/36", set={"id": "old", "name": "Old Set", "cardCount": {"official": 120}})
    assert reference._lookup("Pikachu", "036/12") is None and _stored() == []


# ---------------------------------------------------------------- P-1

def test_p1_the_sentence_says_when_another_source_had_a_picture(root):  # noqa: F811
    r = {"faces": {"front": {"centering": {"picture": {"why": None}}}}}
    assert cards.summarize("x", r)["pic_compared"] is True
    for p in ({"why": "no_picture"}, {"why": "no_match"}, None):
        assert cards.summarize("x", {"faces": {"front": {"centering": {"picture": p}}}})["pic_compared"] is False
    assert cards.summarize("x", {"faces": {"front": {"error": "x"}}})["pic_compared"] is False


@needs_node
def test_p1_the_page_says_which_of_the_two_is_true():
    one, two, pic = run_async(["identityBox"], """
      const id = (by) => ({name: 'Umbreon ex', number: '110', confirmed_by: by});
      const say = (by, used) => txt(identityBox({name: 'Umbreon ex', identity: id(by), scan_list: [{id: 'a', created: '1', pic_compared: false}, {id: 'b', created: '2', pic_compared: used}]}));
      return [say('number+name', false), say('number+name', true), say('picture', true)];""", "const numText = (t) => t;\n")
    assert "資料庫沒有這張的官方圖可以比" in one and "另一個網站" not in one
    assert "另一個網站的有，和照片對得上" in two and "沒有拿來確認版本" in two and "可以比" not in two
    assert "照片和官方圖對得上" in pic and "另一個網站" not in pic


# ---------------------------------------------------------------- 說明文件

def test_the_readme_numbers_are_the_constants():
    text = (Path(__file__).parent.parent / "README.md").read_text()
    part = text[text.index("## 第 15 輪"):text.index("## 第二段")]
    assert "超過 %.0f mm" % frameless.UNEVEN_MM in part and scan.COVER_TEXT in part and "print_match" in part
    assert grade.UNSEEN_SHORT["edge"] in part and "往內 %.0f mm" % printmatch.LOST_MM in part


@pytest.mark.parametrize("text", [scan.PRINT_TEXT, scan.COVER_TEXT, scan.PRINT_MODEL_TEXT, scan._no_hand_lines({"print_match": {"lost": ["top"]}}, "front", None),
                                  scan._no_hand_lines({}, "front", {"sides": {"left": {"width_mm": 5}, "right": {"width_mm": 5}}}), *grade.HIDDEN_TEXT.values(),
                                  frameless.NO_WHY["edge_lost"], *cards.REASON_TEXT.values()])
def test_the_new_sentences_promise_nothing_and_ask_for_no_hardware(text):
    assert not any(w in text for w in ("會過", "通過", "保證", "可以拿", "有機會拿", "放大鏡", "手電筒", "燈", "換背景", "確認一下"))
