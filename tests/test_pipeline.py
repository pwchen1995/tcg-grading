"""執行：python -m pytest -q tests"""
import numpy as np
import pytest

from synth import BACK, FRONT, make_texture, ratios, render
from tcg_grader import card, centering, quality, rules

CONDITIONS = {
    "48mp": dict(ppm=60, blur=1.2, noise=0.01, jpeg=92),
    "12mp_shading": dict(ppm=32, blur=1.5, noise=0.02, jpeg=80, shading=0.3, persp=0.04, scene=(4032, 3024)),
    "blurry": dict(ppm=60, blur=3.0, noise=0.02, jpeg=90, shading=0.15),
}


@pytest.mark.parametrize("cond", CONDITIONS)
@pytest.mark.parametrize("style", [FRONT, BACK], ids=["front", "back"])
def test_centering_accuracy(cond, style):
    rng = np.random.default_rng(42)
    tex, al, truth = make_texture(rng.uniform(2.4, 3.8, 4), style, rng)
    img = render(tex, al, rng, rot_deg=4.0, **CONDITIONS[cond])
    loc = card.locate(img)
    assert quality.check(img, loc)["pass"]
    c = centering.measure(img, loc)
    lr, tb = ratios(truth)
    assert c["ok"]
    assert abs(c["lr"] - lr) < 0.2
    assert abs(c["tb"] - tb) < 0.2


def test_repeatability():
    """同一張卡，5 種不同拍攝角度，比例的標準差 < 0.1%。"""
    rng = np.random.default_rng(7)
    tex, al, truth = make_texture([3.0, 2.6, 3.3, 2.9], FRONT, rng)
    lrs = []
    for k in range(5):
        img = render(tex, al, np.random.default_rng(k), rot_deg=-5 + 2.5 * k, **CONDITIONS["48mp"])
        lrs.append(centering.measure(img, card.locate(img))["lr"])
    assert np.std(lrs) < 0.1


def _c(worst, best=None, s=0.0):
    return {"worst": worst, "best": worst if best is None else best, "worst_sigma": s, "best_sigma": s}


def test_rules():
    r = rules.load()
    caps = rules.centering_caps(r, _c(54.0, 50.5), _c(70.0))
    assert caps["PSA"]["grade"] == "10"
    assert caps["BGS"]["grade"] == "9"          # 背面 70 > 60
    assert caps["CGC"]["grade"] == "10 Gem Mint"
    assert caps["TAG"]["grade"] == "9"          # TCG 背面 70 > 65
    caps = rules.centering_caps(r, _c(56.0), _c(60.0))
    assert caps["PSA"]["grade"] == "9"
    caps = rules.centering_caps(r, _c(54.8, s=0.2), _c(60.0))
    assert caps["PSA"]["borderline"]           # 54.8 + 2×0.2 > 55


@pytest.fixture(scope="module")
def located():
    rng = np.random.default_rng(11)
    tex, al, _ = make_texture([3.0, 3.0, 3.0, 3.0], BACK, rng)
    img = render(tex, al, rng, scene=(2900, 2300), ppm=24.0, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008)
    return img, card.locate(img)


def test_print_frame_mistaken_for_the_card_is_refused(located):
    """卡片太靠近照片邊緣時，外緣會落到印刷框上（面積只剩卡片輪廓的 0.79–0.85）：不能照量。"""
    img, loc = located
    assert loc["silhouette_ratio"] is None or 0.95 < loc["silhouette_ratio"] < 1.06
    assert quality.check(img, dict(loc, silhouette_ratio=1.0))["pass"]
    q = quality.check(img, dict(loc, silhouette_ratio=0.82))
    assert not q["pass"] and any("印刷框" in f for f in q["fail"])


def test_bowed_card_shot_at_an_angle_lowers_confidence_and_widens_the_error(located):
    img, loc = located
    flat = centering.measure(img, loc)
    bent = dict(loc, bow_mm={"top": 0.0, "right": 0.7, "bottom": 0.0, "left": -0.7}, tilt_deg=15.0)
    q = quality.check(img, bent)
    assert q["confidence"] == "低" and any("彎" in r for r in q["confidence_reasons"])
    wide = centering.measure(img, bent)
    assert wide["lr_sigma"] > 1.3 and wide["tb_sigma"] > 1.3 and flat["lr_sigma"] < 0.5      # 0.13 × 0.7 mm × 15 度 = 1.4 個百分點
    off = centering.measure(img, dict(loc, aspect_err=-0.012))      # 寬高比差 1.2%：有一邊偏了約 0.4 mm，不知道是哪一邊
    assert off["lr_sigma"] > 2.0 and off["left_pct"] == flat["left_pct"]


def test_close_outer_line_is_found_with_a_narrow_window():
    """邊框（L 30）→ 弱台階 → 0.25 mm 的細線（L 42）→ 強台階 → 插圖（L 70）：邊框在外面那個台階就結束了。"""
    pos = np.arange(5.0, 58.0, centering.POS_STEP_MM)
    offs = np.arange(0.3, 9.0, centering.STEP_MM)
    lab = np.zeros((len(pos), len(offs), 3), np.float32)
    lab[..., 0] = np.where(offs < 2.0, 30.0, np.where(offs < 2.25, 42.0, 70.0))[None, :]
    outer, width = centering._outer_step(lab, pos, offs, 2.25, 0.0)
    assert outer == pytest.approx(2.0, abs=0.03)
    lab[..., 0] = np.where(offs < 2.25, 30.0, 70.0)[None, :]        # 只有一個台階：不能亂找
    outer, width = centering._outer_step(lab, pos, offs, 2.25, 0.0)
    assert outer is None and width < 0.2


# ---------------------------------------------------------------- 認卡靠圖：卡名、收藏的歸位（第 7d 輪）

import json  # noqa: E402

from tcg_grader import cards, reference, scan, store  # noqa: E402

SYL = {"verified": True, "id": "xyp-XY04", "name": "Sylveon", "number": "XY04", "by": "number", "share": 0.84}
MIM = {"verified": True, "id": "me02.5-238", "name": "Team Rocket's Mimikyu", "number": "238/217", "by": "hint", "share": 0.8}


@pytest.fixture
def no_refs(monkeypatch):
    monkeypatch.setattr(reference, "_index", lambda: {})
    monkeypatch.setattr(store, "all_ids", lambda: [])


def test_card_name_uses_the_official_card_the_photo_aligned_to(no_refs):
    got = scan.card_name({"name": "Sylycon", "number": "XY04", "set_hint": "XY promo", "official": SYL}, None, "s1")
    assert (got["name"], got["number"], got["official_id"], got["verified"], got["name_by"], got["name_ocr"]) == \
        ("Sylveon", "XY04", "xyp-XY04", True, "picture", "Sylycon")
    assert "official" not in got and "number_ocr" not in got
    got = scan.card_name({"name": "Team Rodkstte Mimikyu", "number": "288/217", "official": MIM}, None, "s2")
    assert (got["name"], got["number"], got["number_ocr"]) == ("Team Rocket's Mimikyu", "238/217", "288/217")   # 編號讀錯：用官方的
    unverified = {"verified": False, "misread": True, "number": "XY04"}
    assert scan.card_name({"name": "Sylycon", "number": "XY04", "official": unverified}, None, "s1") == {"name": "Sylycon", "number": "XY04"}


def test_known_entries_put_the_same_slab_first_then_similar_names(monkeypatch):
    idx = {"a": {"id": "me02.5-238", "name": "Team Rocket's Mimikyu", "number": "238/217"},
           "b": {"id": "xyp-XY04", "name": "Sylveon", "number": "XY04"},
           "c": {"id": "zz-1", "name": "Pikachu ex", "number": "1/9"}}
    monkeypatch.setattr(reference, "_index", lambda: idx)
    res = {"s1": {"card": {"name": "Pikachu ex", "number": "1/9", "official_id": "zz-1", "verified": True}, "slab": {"cert": "123456789"}},
           "s2": {"card": {"name": "Sylveon", "number": "XY04"}},                              # 以前的結果沒有 official_id：用編號和卡名查
           "s3": {"card": {"name": "Team Rocket's Mimikyu", "number": "238/217", "official_id": "me02.5-238", "verified": True}},
           "s4": {"card": {"name": "Sylycon", "number": "XY04"}}}                              # 卡名讀錯、沒確認過：查不到，不算
    monkeypatch.setattr(store, "all_ids", lambda: list(res) + ["me"])
    monkeypatch.setattr(store, "load", lambda sid: res.get(sid))
    got = [e["id"] for e in scan._known_entries("me", "123456789", "Team Rodkstte Mimikyu")]
    assert got == ["zz-1", "me02.5-238", "xyp-XY04"]


def _scan(root, sid, name, official_id=None, cert=None):
    d = root / sid
    for sub in ("upload", "img", "crop"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    card_ = {"name": name, "number": "1/1", **({"official_id": official_id, "verified": True} if official_id else {})}
    face = {"ok": True, "located": True, "damage_checked": True, "views": ["original"], "quality": {"blurry": False, "warn": []}, "px_per_mm": 30.0,
            "centering": {"ok": True, "left_pct": 48.0, "top_pct": 52.0, "lr": 52.0, "tb": 52.0, "worst": 52.0}}
    r = {"id": sid, "created": cards._id_time(sid), "status": "done", "card": card_, "faces": {"front": face, "back": dict(face)},
         "verdict": {"state": "maybe10", "state_text": "", "headline": "", "predicted": {"low": 9, "high": 9, "text": "9", "worst": 9},
                     "psa_condition": {"cap": 9}, "blockers": [], "weak": [], "sites": {}, "note_items": []}}
    if cert:
        r["slab"] = {"in_slab": True, "grader": "PSA", "grade": 10, "cert": cert, "faces": {}}
    (d / "result.json").write_text(json.dumps(r))


def test_collection_groups_by_verified_official_id_and_never_joins_two_verified_cards(tmp_path, monkeypatch):
    root = tmp_path / "scans"
    root.mkdir()
    monkeypatch.setattr(store, "ROOT", root)
    for m in (cards._CACHE, cards._MERGE):
        m.clear()
    cards._write({"version": 1, "next_no": 1, "cards": [], "tray": []})               # 空的收藏，掃描照時間一次一次進來
    ids = ["20261201-0%d0000-0a0%d" % (i, i) for i in range(1, 6)]
    steps = [("Sylveon", "xyp-XY04", None), ("Sylveon", "xyp-XY04", None),             # 同一張官方卡：可能是另一張一樣的卡，問（不自動放）
             ("Sylveon", "abc-99", None),                                               # 同名、確認過是別張官方卡：新的一張，不放一起
             ("Mimikyu", "me02.5-238", "123456789"), ("Mimikyu", "me02.5-238", "987654321")]   # 同一張官方卡、不同的評級盒：不併
    for sid, (name, oid, cert) in zip(ids, steps):
        _scan(root, sid, name, oid, cert)
        o = cards.overview()
    got = sorted((c["name"], len(c["scans"])) for c in o["cards"])
    assert got == [("Mimikyu", 1), ("Sylveon", 1), ("Sylveon", 1)] and [t["id"] for t in o["tray"]] == [ids[1], ids[4]]
    syl = next(c for c in o["cards"] if ids[0] in c["scans"])
    m = cards.scan_place(ids[1])["match"]                                               # 問的時候先選好同一個印刷的那張（網頁選最後一張）
    assert m[-1]["card_id"] == syl["id"] and m[-1]["reason"] == "same_print" and len(m) == 2
    assert m[-1]["reason_text"] == "同一個印刷的卡：是同一張嗎？" and m[0]["reason_text"] is None    # 第 7e 輪：網頁照這一句講
    cards.cards_file().unlink()                                                         # 搬家（第一次讀收藏）：同名同一張官方卡照舊放一起
    for m in (cards._CACHE, cards._MERGE):
        m.clear()
    got = sorted((c["name"], len(c["scans"])) for c in cards.overview()["cards"])
    assert ("Sylveon", 2) in got and ("Sylveon", 1) in got


def test_a_raw_copy_of_a_slabbed_card_is_not_put_with_the_slab(tmp_path, monkeypatch):
    root = tmp_path / "scans"
    root.mkdir()
    monkeypatch.setattr(store, "ROOT", root)
    for m in (cards._CACHE, cards._MERGE):
        m.clear()
    cards._write({"version": 1, "next_no": 1, "cards": [], "tray": []})
    ids = ["20261201-010000-0a01", "20261201-020000-0a02", "20261201-030000-0a03"]
    _scan(root, ids[0], "Team Rocket's Mimikyu", "me02.5-238", "123456789")
    _scan(root, ids[1], "Team Rocket's Mimikyu", "me02.5-238", "123456789")         # 同一個證書號碼：放進那張
    _scan(root, ids[2], "Mimikyu", "me02.5-238")                                     # 卡名讀得不一樣、同一個印刷、沒在評級盒：新的一張
    o = cards.overview()
    assert sorted(len(c["scans"]) for c in o["cards"]) == [1, 2] and o["tray"] == []


def test_guessed_number_downloads_have_a_session_cap_and_a_wrong_guess_is_not_kept(tmp_path, monkeypatch):
    # 第 7e 輪：猜的編號（換掉一個常看錯的數字）下載下來、照片對不上：不留在 refs/；整個執行期間最多下載 MAX_GUESS_SESSION 張
    import json
    import cv2
    from test_identity import _art, _idn, _shot
    from tcg_grader import reference
    monkeypatch.setattr(reference, "REFS", tmp_path)
    monkeypatch.setattr(reference, "_missed", set())
    monkeypatch.setattr(reference, "_guess_fetched", [0], raising=False)
    monkeypatch.setattr(reference, "MAX_GUESS_SESSION", 5, raising=False)   # 讀到 188/100 有 7 個猜法：一次最多 4 張，整個執行期間 5 張
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "_http", lambda url: (_ for _ in ()).throw(AssertionError("測試不可以連網：" + url)))
    reference._ref_cache.clear()
    cv2.imwrite(str(tmp_path / "tst-188.jpg"), _art(2))
    idx = {reference._key("Other Mon", "188/100"): {"id": "tst-188", "name": "Other Mon", "number": "188/100", "source": "TCGdex",
                                                  "url": "u", "file": "tst-188.jpg", "size": [600, 825]}}
    (tmp_path / "index.json").write_text(json.dumps(idx))
    asked = []

    def fetch(set_id, local, number):                  # TCGdex 上真的有這張，但是是別張卡的圖
        asked.append(number)
        cid = "%s-%s" % (set_id, local)
        cv2.imwrite(str(tmp_path / (cid + ".jpg")), _art(100 + len(asked)))
        e = {"id": cid, "name": "Guess Mon", "number": number, "source": "TCGdex", "url": "u", "file": cid + ".jpg", "size": [600, 825]}
        i = reference._index()
        i[reference._key("Guess Mon", number)] = e
        (tmp_path / "index.json").write_text(json.dumps(i))
        return e
    monkeypatch.setattr(reference, "fetch_card", fetch)
    for k in range(5):                                  # 五張讀錯的照片（都不是 refs/ 裡的卡）
        memo = {"img": _shot(_art(9 + k))}
        monkeypatch.setattr(reference, "_memo", lambda rgb, loc: memo)
        got = reference.official(None, None, _idn("Other Mon", "188/100"))
        assert not got["verified"]
    assert len(asked) == 5
    left = {e["id"] for e in reference._index().values()}
    assert left == {"tst-188"} and sorted(p.name for p in tmp_path.glob("*.jpg")) == ["tst-188.jpg"]
    reference._ref_cache.clear()
