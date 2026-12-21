"""quality：卡面裡面的清晰度（print_edge）和解析度不夠時的建議。執行：python -m pytest -q tests/test_quality.py"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import synth
from tcg_grader import card, quality, scan

ROOT = Path(__file__).resolve().parent.parent
PPM = 30.0
SCENE = (3000, 2400)


def photo(blur):
    """黃框正面，卡面中間印幾排黑色細線（像文字的筆畫，橫的直的都有：真實卡片上銳利的印刷邊緣）。"""
    rng = np.random.default_rng(5)
    tex, al, _ = synth.make_texture([3.0, 3.0, 3.0, 3.0], synth.FRONT, rng)
    t = synth.TEX_PPM
    for i in range(12):
        x, y = int((8 + 4 * i) * t), int(60 * t)
        tex[y:y + int(4 * t), x:x + int(0.3 * t)] = 0.05                # 直的筆畫
        tex[y + int(8 * t):y + int(8.3 * t), x:x + int(3 * t)] = 0.05   # 橫的筆畫
    return synth.render(tex, al, rng, scene=SCENE, ppm=PPM, rot_deg=2.0, persp=0.005, blur=blur, noise=0.01)


def test_print_edge_is_in_mm_and_catches_a_blurred_card():
    sharp = photo(1.0)
    q = quality.check(sharp, card.locate(sharp, {"f35": 25.0}))
    e = q["metrics"]["print_edge"]
    assert e and e["mm"] < quality.MAX_PRINT_EDGE_MM and not q["blurry"] and q["metrics"]["print_edge_mm"] == e["mm"]
    # 高斯模糊 σ = 3.5 px = 0.12 mm：外緣還找得到，但 0.2–0.3 mm 的東西已經看不出來
    soft = photo(3.5)
    q = quality.check(soft, card.locate(soft, {"f35": 25.0}))
    assert q["metrics"]["print_edge_mm"] > quality.MAX_PRINT_EDGE_MM and q["blurry"]
    assert q["pass"], q["fail"]                                         # 置中照量
    assert q["confidence"] == "低" and q["confidence_reasons"][0].startswith("照片糊了")


def test_print_edge_needs_enough_strong_edges():
    flat = np.full((SCENE[0], SCENE[1], 3), 0.05, np.float32)
    x1, y1 = 400 + int(63 * PPM), 400 + int(88 * PPM)
    flat[400:y1, 400:x1] = 0.6                                          # 一塊沒有印刷的板子：只有外緣，裡面沒有邊緣可以量
    loc = {"H": card.homography(np.array([[400, 400], [x1, 400], [x1, y1], [400, y1]], float)), "px_per_mm": PPM}
    assert quality.print_edge(flat, loc) is None                         # 量不出來：不擋


def test_resolution_advice_matches_the_file():
    # APP：已經是 48MP（6048 × 8064）、39 px/mm：不能再叫人開 48MP，要說靠近
    a = quality.resolution_advice(39.4, (8064, 6048))
    assert "48MP 模式" not in a and "靠近" in a and "對得到焦" in a
    # OLD：12MP、40 px/mm、卡片已經佔畫面短邊 84%：只要開 48MP
    b = quality.resolution_advice(40.4, (4032, 3024))
    assert "48MP 模式" in b and "靠近" not in b
    c = quality.resolution_advice(20.0, (4032, 3024))                   # 12MP 又拍太遠：兩個都要
    assert "48MP 模式" in c and "靠近" in c


def test_pixel_floor_is_subtracted_at_low_resolution(monkeypatch):
    # 20 px/mm：像素本身就讓印刷邊緣量到約 2.2 px = 0.11 mm。一張清楚的卡（σ 1.0 px，沒扣 0.169、扣完 0.128 mm）沒扣的寬度超過 0.15，
    # 扣掉以後在 0.15 以下：不能說它糊了（UMB2 只有 21 px/mm，就是這種情況）
    rng = np.random.default_rng(5)
    tex, al, _ = synth.make_texture([3.0, 3.0, 3.0, 3.0], synth.FRONT, rng)
    t = synth.TEX_PPM
    for i in range(12):
        x, y = int((8 + 4 * i) * t), int(60 * t)
        tex[y:y + int(4 * t), x:x + int(0.3 * t)] = 0.05
        tex[y + int(8 * t):y + int(8.3 * t), x:x + int(3 * t)] = 0.05
    img = synth.render(tex, al, rng, scene=(2000, 1600), ppm=20.0, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.01)
    e = quality.print_edge(img, card.locate(img, {"f35": 25.0}))
    assert e and e["ppm"] == pytest.approx(20.0, abs=1.0)
    assert e["raw_mm"] > quality.MAX_PRINT_EDGE_MM > e["mm"], e


def test_no_print_to_measure_and_a_soft_outline_counts_as_blurred(monkeypatch):
    # 卡面量不出清晰度（print_edge None）時，外緣寬度超過 LOW_EDGE_WIDTH_MM 就當成糊了：不能把量不出來當成清楚
    sharp = photo(1.0)
    loc = card.locate(sharp, {"f35": 25.0})
    monkeypatch.setattr(quality, "print_edge", lambda rgb, loc: None)
    for s in loc["edges"].values():
        s["edge_width_px"] = 0.25 * loc["px_per_mm"]
    q = quality.check(sharp, loc)
    assert q["blurry"] and q["confidence_reasons"][0].startswith("照片糊了")
    for s in loc["edges"].values():
        s["edge_width_px"] = 0.10 * loc["px_per_mm"]
    assert not quality.check(sharp, loc)["blurry"]


def test_a_sharp_print_is_not_called_blurry_because_of_the_outline():
    # OLD：卡面印刷 0.04–0.09 mm（清楚），外緣 0.12–0.15 mm（切邊的斜面、磨損）。不能同時寫「照片有點模糊」
    sharp = photo(1.0)
    loc = card.locate(sharp, {"f35": 25.0})
    for s in loc["edges"].values():
        s["edge_width_px"] = 0.15 * loc["px_per_mm"]
    q = quality.check(sharp, loc)
    assert q["metrics"]["print_edge"] and not q["blurry"]
    assert not any("糊" in w or "模糊" in w for w in q["warn"]), q["warn"]


# 真實照片：48MP 的 HEIC 一張就要約 4 GB 記憶體，也要有卡主的掃描。平常的 pytest 不跑：TCG_REAL=1 才跑（量到的數字在 out/build/wf5/verdict/sharpness.txt）
@pytest.mark.skipif(not os.environ.get("TCG_REAL"), reason="真實照片：設 TCG_REAL=1 才跑（記憶體約 4 GB）")
@pytest.mark.parametrize("scan_id,face,blurry", [
    ("20261219-165209-83d2", "front", True),         # APP：對不到焦（卡主確認），外緣寬度 0.120 mm 卻是合格的
    ("20261219-165209-83d2", "back", True),
    ("20261219-170119-2651", "back", False),         # UMB2 背面：清楚、但只有 21 px/mm（真實照片裡最接近門檻的一張）
    ("20261219-065240-461a", "back", False),         # OLD 背面
])
def test_real_photos(scan_id, face, blurry):
    up = ROOT / "out" / "scans" / scan_id / "upload"
    path = next(iter(sorted(up.glob(face + ".*"))), None) if up.exists() else None
    if path is None:
        pytest.skip("沒有這筆真實掃描")
    rgb, exif = scan._open(path)                                        # 只讀，不改原檔
    q = quality.check(rgb, card.locate(rgb, exif))
    assert q["blurry"] is blurry
    if "165209" in scan_id:
        assert not any("48MP 模式" in w for w in q["warn"])               # 這張已經是 48MP


# ---------------------------------------------------------------- App 拍的照片（有 meta.json）：不說 48MP、靠近、佔滿畫面（第 7d 輪）

APP_OK = {"target": 35.0, "expected": 43.2}         # 超廣角照 App 的拍法拿得到 43 px/mm
APP_MAX = {"target": 35.0, "expected": 24.1}        # 舊版 App 的主鏡頭最多 24 px/mm


def test_app_photo_advice_speaks_the_apps_terms():
    crop = (4224, 7008)                                                # App 裁切過的 29.6 MP：伺服器量到的畫素和佔畫面比例都不是真的
    for app in (APP_OK, APP_MAX):
        a = quality.resolution_advice(30.0, crop, app)
        assert "48MP" not in a and "靠近" not in a and "佔畫面" not in a, a
    assert "貼齊框" in quality.resolution_advice(30.0, crop, APP_OK)
    assert "最多約 24 px/mm" in quality.resolution_advice(22.0, crop, APP_MAX)    # 這支手機做不到：只說上限，不叫人重拍
    assert "48MP 模式" in quality.resolution_advice(30.0, crop)                  # 沒有 meta.json（系統相機拍的）：照舊


def test_app_photo_at_the_apps_gate_is_not_called_low_resolution():
    img = photo(1.0)
    loc = dict(card.locate(img, {"f35": 25.0}), px_per_mm=38.6)
    plain, app = quality.check(img, loc), quality.check(img, loc, APP_OK)
    assert any(w.startswith("解析度偏低（39 px/mm）") for w in plain["warn"])
    assert not any("解析度" in w for w in app["warn"]) and app["confidence"] == plain["confidence"]
    below = quality.check(img, dict(loc, px_per_mm=32.0), APP_OK)
    assert [w for w in below["warn"] if "解析度" in w] == ["解析度偏低（32 px/mm）：" + quality.resolution_advice(32.0, img.shape, APP_OK)]
    low, low_plain = quality.check(img, dict(loc, px_per_mm=24.0), APP_MAX), quality.check(img, dict(loc, px_per_mm=24.0))
    assert low["confidence"] == low_plain["confidence"]                  # 可信度的門檻不變
    assert any("最多約 24 px/mm" in r and "48MP" not in r for r in low["confidence_reasons"])


def test_app_shot_is_read_from_the_meta_file(tmp_path):
    shot = tmp_path / "front.heic"
    assert scan._app_shot(shot, "front") is None                       # 沒有 meta.json：系統相機拍的
    meta = {"shots": {"front": {"lens": "ultra", "sensor_photo": [8064, 6048], "crop": [416, 976, 7231, 4095],
                                "expected_px_per_mm": 43.2, "target_px_per_mm": 35}, "back": {"lens": "wide", "expected_px_per_mm": 24.1}}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert scan._app_shot(shot, "front") == {"expected": 43.2, "target": 35.0}
    assert scan._app_shot(tmp_path / "back.heic", "back") == {"expected": 24.1, "target": quality.APP_TARGET_PX_PER_MM, "old": True}   # 舊版 App 沒寫門檻
    old = quality.resolution_advice(22.0, (4224, 7008), scan._app_shot(tmp_path / "back.heic", "back"))
    assert old == "這是舊版 App 拍的：更新 App 再拍會更清楚" and "最多" not in old            # 舊版 App 的主鏡頭不是這支手機的上限
    (tmp_path / "meta.json").write_text("not json")
    assert scan._app_shot(shot, "front") is None
