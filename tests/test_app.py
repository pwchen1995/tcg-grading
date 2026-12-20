"""手機 app：判定規則（grade.py）、存檔（store.py）、HTTP 入口（phone_server.py，用小張的合成卡片走完整個流程）。
全部在暫存資料夾裡跑：不碰真的 out/scans、不碰真的背面模型、不上網、不呼叫 AI。"""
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
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

import synth
import phone_server
from tcg_grader import aijudge, grade, reference, scan, store

PPM = 24.0
SCENE = (2900, 2300)


# ---------------------------------------------------------------- 判定規則（不用照片）

def cand(cid, x, y, score, cls="damage", zone="corner", where="TL", kind="whitening", **more):
    return dict({"id": cid, "x_mm": x, "y_mm": y, "w_mm": 1.0, "h_mm": 1.0, "zone": zone, "where": where, "kind": kind,
                 "class": cls, "class_text": "", "anomaly_strength": score, "print_expected": 0.0, "score": score,
                 "source": "photo"}, **more)


def cen(left=50.0, top=50.0, sigma=0.2):
    lr, tb = max(left, 100 - left), max(top, 100 - top)
    return {"ok": True, "confidence": "高", "lr": lr, "tb": tb, "lr_sigma": sigma, "tb_sigma": sigma,
            "left_pct": left, "right_pct": 100 - left, "top_pct": top, "bottom_pct": 100 - top,
            "worst": max(lr, tb), "best": min(lr, tb), "worst_sigma": sigma, "best_sigma": sigma,
            "sides": {s: {"ok": True, "width_mm": 3.0, "sigma_mm": 0.03} for s in ("top", "right", "bottom", "left")}}


def zone(whitened=0.0, judged=1.0, outer=0.0):
    return {"whitened_mm": whitened, "judged_fraction": judged, "outer_unjudged_fraction": outer}


def face(cands=(), centering=None, conf="高", glare=0.0, shots=2, zones=None):
    z = {"corners": {c: zone() for c in grade.CORNERS}, "edges": {s: zone() for s in grade.SIDES}}
    for name, st in (zones or {}).items():
        z["corners" if name in grade.CORNERS else "edges"][name] = st
    return {"ok": True, "error": None, "quality": {"confidence": conf, "confidence_reasons": ["照片模糊"], "warn": []},
            "centering": centering or cen(), "centering_manual": None, "candidates": grade.merge([list(cands)]),
            "unjudged": [], "glare_percent": glare, "shots": shots, "sweep": None, "zones": z}


def judge(faces, labels=None):
    r = {"id": "x", "faces": faces, "labels": labels or {}}
    r["caps"] = grade.caps(faces)
    r["verdict"] = grade.verdict(r)
    return r


def test_merge_keeps_one_per_place_and_ranks_by_score():
    photo = [cand("a", 10.0, 10.0, 4.0), cand("b", 40.0, 40.0, 9.0, zone="surface", where="surface")]
    sweep = [dict(cand("s", 10.3, 10.2, 6.0), source="sweep"), dict(cand("t", 20.0, 70.0, 2.0, cls="stain"), source="sweep")]
    out = grade.merge([photo, sweep])
    assert [c["id"] for c in out] == ["b", "s", "t"]                # a 和 s 是同一個地方：留分數高的 s
    assert out[1]["sources"] == ["photo", "sweep"]
    assert all(c["strength_text"].startswith("和周圍差多少") and c["print_text"].startswith("這裡本來有沒有印刷") for c in out)


def test_merge_keeps_damage_and_stain_apart():
    # 污漬（8 分）旁邊有一個弱的傷痕候選（2 分）：以前合成一筆「8 分的傷痕」，污漬就把判定拉成「有傷」
    out = grade.merge([[cand("stain", 5.0, 5.0, 8.0, cls="stain")], [cand("dmg", 5.2, 5.0, 2.0)]])
    assert [(c["id"], c["class"], c["score"]) for c in out] == [("stain", "stain", 8.0), ("dmg", "damage", 2.0)]
    v = judge({"front": face(), "back": dict(face(), candidates=out)})["verdict"]
    assert v["code"] == "clean_pending" and not v["blockers"]


def test_merge_keeps_a_small_mark_next_to_a_long_one():
    # 一整條 40 mm 的白邊和它旁邊 3.6 mm 的指甲壓痕：外框疊在一起，但不是同一個東西
    long = cand("edge", 31.0, 0.1, 9.0, zone="edge", where="top", w_mm=40.0, h_mm=0.2)
    nail = cand("nail", 32.0, 0.6, 3.5, zone="border", where="top", kind="pressure mark / line", w_mm=3.6, h_mm=0.4)
    assert [c["id"] for c in grade.merge([[long], [nail]])] == ["edge", "nail"]


def test_merge_accepts_sweep_candidates_without_score_and_drops_arrays():
    c = cand("s", 5.0, 5.0, 0.0)
    del c["score"]
    out = grade.merge([[dict(c, strength=5.5, mask=np.zeros((3, 3)))]])
    assert out[0]["score"] == 5.5 and "mask" not in out[0]
    json.dumps(store.clean(out))


def test_verdict_clean():
    v = judge({"front": face(), "back": face()})["verdict"]
    assert v["code"] == "clean" and v["headline"] == "目前看不到擋住 PSA 10 的問題"
    assert v["psa_centering_cap"] == "10" and not v["blockers"]
    assert any("還沒有用真實的 PSA 分數校正過" in n for n in v["notes"])
    assert not any("probab" in k or "chance" in k for k in v)       # 不給編出來的機率


def test_verdict_centering_names_the_face_and_axis():
    v = judge({"front": face(centering=cen(top=58.0)), "back": face()})["verdict"]
    assert v["code"] == "centering" and v["state"] == "no10"                     # 超出門檻、而且超出的量比量測誤差大：確定
    assert v["headline"] == "上不了 PSA 10：置中最高只到 PSA 9（正面上下 58.0/42.0，PSA 10 要 55/45 以內），超出的量比量測誤差大"
    assert [r["kind"] for r in v["reasons"]] == ["centering"] and v["psa_condition"]["cap"] is None   # 卡況沒有確定的問題


def test_verdict_damage_and_labels():
    faces = {"back": face([cand("c1", 1.0, 1.0, 12.0), cand("c2", 62.0, 87.0, 2.0, where="BR"),
                           cand("s1", 30.0, 1.0, 9.0, cls="stain", zone="border", where="top", kind="spot")])}
    v = judge(faces)["verdict"]
    assert v["code"] == "damage" and v["state"] == "no10" and v["headline"] == "上不了 PSA 10（只看背面）：背面左上角有磨白（照片上看得很清楚）"
    assert [b["id"] for b in v["blockers"]] == ["c1"] and [w["id"] for w in v["weak"]] == ["c2"]   # 分數不到 BLOCK_SCORE 的不擋
    assert [s["id"] for s in v["stains"]] == ["s1"]
    assert any("只看了背面" in n for n in v["notes"]) and any("污漬" in n for n in v["notes"])

    v = judge(faces, {"back": {"c1": "not"}})["verdict"]            # 人說不是傷 → 不擋了，剩污漬要清
    assert v["code"] == "clean_pending" and v["state"] == "check" and "1 處疑似污漬" in v["headline"]
    v = judge(faces, {"back": {"c1": "not", "s1": "damage"}})["verdict"]   # 人說污漬其實是傷 → 擋
    assert v["code"] == "damage" and v["blockers"][0]["id"] == "s1" and v["state"] == "no10"
    assert v["headline"].startswith("上不了 PSA 10（只看背面）：你確認是傷的 1 處：背面上邊")
    v = judge(faces, {"back": {"s1": "damage"}})["verdict"]          # 角的磨白和你確認的都是確定的：先講角，再講你確認的
    assert v["headline"].startswith("上不了 PSA 10（只看背面）：背面左上角有磨白（照片上看得很清楚）；你確認是傷的 1 處")


def test_verdict_insufficient():
    bad = {"ok": False, "error": "找不到卡片", "candidates": []}
    v = judge({"front": bad})["verdict"]
    assert v["code"] == "insufficient" and v["headline"] == "照片不足以判斷" and v["reason"] == "找不到卡片"
    v = judge({"back": face(conf="低")})["verdict"]                 # 沒找到傷，但照片看不清楚 → 不能說沒問題
    assert v["code"] == "insufficient" and "看不清楚" in v["reason"]


def test_verdict_states_are_all_reachable():
    v = judge({"front": face(), "back": face()})["verdict"]                      # 乾淨的合成卡：都檢查了，沒找到
    assert (v["state"], v["state_text"], v["reasons"]) == ("clear", "看不到阻礙", [])
    assert v["psa_limits"] == {"front": 55, "back": 75} and v["psa_condition"] == {"cap": None, "cap_text": None, "basis": [], "calibrated": False}
    assert [n["text"] for n in v["note_items"]] == v["notes"] and {n["kind"] for n in v["note_items"]} <= {"unchecked", "photo", "todo", "other"}
    weak = judge({"front": face(), "back": face([cand("w", 1.0, 1.0, 2.4)])})["verdict"]   # 只有很弱的
    assert weak["state"] == "check" and weak["state_text"] == "要先確認" and weak["reasons"][0]["ids"] == ["w"]
    stain = judge({"front": face(), "back": face([cand("s", 1.0, 40.0, 9.0, cls="stain", zone="border", where="left", kind="spot"),
                                                  cand("u", 1.0, 50.0, 9.0, cls="unsure", zone="border", where="left", kind="white speck")])})["verdict"]
    assert stain["state"] == "check" and [r["kind"] for r in stain["reasons"]] == ["stain"] and stain["psa_condition"]["cap"] is None
    v = judge({"front": {"ok": False, "error": "找不到卡片", "candidates": []}})["verdict"]
    assert (v["state"], v["state_text"], v["note_items"]) == ("insufficient", "照片不足", [])
    assert v["reasons"] == [{"kind": "unchecked", "face": None, "ids": [], "text": "找不到卡片"}]
    v = judge({"back": face(conf="低")})["verdict"]
    assert v["state"] == "insufficient" and v["reasons"][0]["kind"] == "unchecked" and "看不清楚" in v["reasons"][0]["text"]
    v = judge({"front": face(), "back": face([cand("c", 1.0, 1.0, 3.8)])})["verdict"]
    assert (v["state"], v["state_text"]) == ("no10", "上不了 PSA 10") and v["reasons"][0] == {
        "kind": "damage", "face": "back", "ids": ["c"], "text": "背面左上角有磨白（照片上看得很清楚）"}


def test_only_decisive_evidence_makes_no10():
    # 實測會出假的那幾種，分數再高也只到「要先確認」：掃光才看得到的線（四段影片三段是假的）、切邊的白邊（反光那一片裡有一個 7.09 的假的）、
    # 背面模型找到的角、分數不到門檻的角
    sweep = dict(cand("nail", 35.1, 1.1, 8.56, zone="border", where="top", kind="pressure mark / dent", w_mm=3.9, h_mm=0.9), source="sweep")
    crease = dict(cand("crease", 1.4, 26.9, 14.53, zone="border", where="left", kind="crease", w_mm=0.9, h_mm=14.0), source="sweep")
    edge = cand("edge", 63.3, 40.9, 7.09, zone="edge", where="right", w_mm=0.2, h_mm=1.6)
    model = dict(cand("model", 61.8, 0.9, 9.0, where="TR"), source="back-model")
    low = cand("low", 0.1, 85.1, 2.44, where="BL")
    faces = {"front": face(), "back": face([sweep, crease, edge, model, low])}
    v = judge(faces)["verdict"]
    assert v["state"] == "check" and v["psa_condition"]["cap"] is None
    assert v["headline"].startswith("要先確認：還有 4 處疑似傷痕要你看放大圖確認") and "（只有掃光影片看到）" in v["headline"]
    v = judge(faces, {"back": {"nail": "damage"}})["verdict"]                     # 你看了放大圖，按「是傷」：確定
    assert v["state"] == "no10" and v["reasons"][0]["ids"] == ["nail"] and v["psa_condition"]["cap_text"] == "7"


def test_psa_condition_reads_the_published_wording():
    corner = lambda face_, where: (face_, cand("c" + face_ + where, 1.0, 1.0, 9.0, where=where))
    stain = lambda face_: (face_, cand("s" + face_, 1.0, 40.0, 3.0, cls="stain", zone="border", where="left", kind="spot"))
    unsure = lambda face_: (face_, cand("u" + face_, 1.0, 50.0, 3.0, cls="unsure", zone="border", where="left", kind="stain / dent"))
    cap = lambda *sure: grade.psa_condition(list(sure))["cap_text"]
    assert cap(corner("back", "TL")) == "8"                                       # 一到兩個角：8 分的描述才容許
    assert cap(corner("back", "TL"), corner("back", "BR"), corner("back", "BL")) == "7"   # 三個角以上：7 分「有些角」
    assert cap(corner("front", "TR"), corner("back", "TL")) == "8"                # 正面右上角和背面左上角是同一個角
    # 污漬：PSA 只寫了蠟漬（程式量不出來），其他污漬推不出幾分 → 正面、背面一樣，只有污漬時上限是 null
    for f in ("front", "back"):
        c = grade.psa_condition([stain(f)])
        assert c["cap"] is None and c["cap_text"] is None and any("推不出上限" in b for b in c["basis"])
    assert cap(stain("back"), corner("back", "TL")) == "8"                        # 污漬不拉高也不拉低：上限照角算，依據寫「實際可能更低」
    # 分不出是污漬還是小凹點的：當成表面磨損（7），正面背面一樣
    assert cap(unsure("front")) == cap(unsure("back")) == "7"
    c = grade.psa_condition([corner("back", "TL")])
    assert c["cap"] == 8 and isinstance(c["cap"], int)
    assert c["calibrated"] is False and any("gradingstandards" in b for b in c["basis"]) and any("不是預測分數" in b for b in c["basis"])
    assert any("照文字推的" in b for b in grade.psa_condition([corner("back", w) for w in ("TL", "TR", "BR")])["basis"])
    # 沒檢查到的角要寫出來：上限只算看到的角
    c = grade.psa_condition([corner("back", "BR")], unchecked=[("back", "TL"), ("back", "TR")])
    assert c["cap_text"] == "8" and any("背面左上角、背面右上角沒有檢查到" in b for b in c["basis"])


def test_real_scan_with_four_whitened_corners_is_no10():
    # 卡主看了以後說「這麼多傷口，明顯不是 10」的那一次（Sylveon 背面四個角都磨白，卡主確認是真的）。讀一份複本，不改原檔
    path = __import__("pathlib").Path(__file__).resolve().parent.parent / "out" / "scans" / "20261219-065240-461a" / "result.json"
    if not path.exists():
        pytest.skip("沒有這筆真實掃描")
    r = json.loads(path.read_text())
    for k in ("state", "reasons", "psa_condition", "note_items", "psa_limits"):
        r["verdict"].pop(k, None)
    v = grade.verdict(r)
    assert v["state"] == "no10" and v["headline"].startswith("上不了 PSA 10：背面四個角都有磨白")
    assert v["reasons"][0]["kind"] == "damage" and v["reasons"][0]["face"] == "back" and len(v["reasons"][0]["ids"]) == 5
    assert "置中" not in v["headline"].split("；")[0] and v["psa_condition"]["cap"] == 7
    assert v["code"] == "damage"                                                  # 舊的 code 也要跟著：不是置中的問題
    assert any("背面上邊的 2 處壓痕或凹痕" in x["text"] for x in v["reasons"])        # 指甲痕：要確認，不是確定
    assert any("還沒有用真實的 PSA 分數校正過" in n for n in v["notes"])


def test_unchecked_corners_are_never_called_clean():
    # 右下角 100% 在反光裡、左邊最外圈和淺色背景分不開：量到的「白邊 0.0 mm」不是「沒有白邊」
    f = face(zones={"BR": zone(judged=0.0), "left": zone(outer=1.0)})
    assert [(u["where"], u["why"]) for u in grade.unchecked(f)] == [("BR", "glare"), ("left", "outer")]
    v = judge({"front": face(), "back": f})["verdict"]
    assert v["code"] == "insufficient" and "背面的右下角被反光或閃膜擋住" in v["reason"] and "背面的左邊最外圈和背景分不開" in v["reason"]
    assert any("沒有檢查到的地方" in n for n in v["notes"])
    # 最外圈分不開、但那個角已經量到白邊：不算「沒檢查」
    assert grade.unchecked(face(zones={"TR": zone(whitened=2.1, outer=0.64)})) == []
    # 有找到傷的時候照常報傷，沒檢查到的地方寫在註記裡
    v = judge({"front": face(), "back": dict(f, candidates=grade.merge([[cand("c1", 1.0, 1.0, 12.0)]]))})["verdict"]
    assert v["code"] == "damage" and any("沒有檢查到的地方" in n for n in v["notes"])


def test_corner_under_the_reference_glare_is_unchecked():
    # NEW 正面左上角：damage 說 100% 有判，但參考比對標的反光格子（畫面上的斜線）把整個角蓋住 → 不能畫「檢查了沒看到」
    grid = np.zeros((88, 63), bool)
    grid[:8, :20] = True
    corners, edges = scan._ring_judged({c: zone() for c in grade.CORNERS}, {s: zone() for s in grade.SIDES}, grid)
    assert corners["TL"]["judged_fraction"] == 0.0 and corners["TR"]["judged_fraction"] == 1.0
    assert 0.0 < edges["top"]["judged_fraction"] < 1.0 and edges["bottom"]["judged_fraction"] == 1.0
    assert [u["where"] for u in grade.unchecked({"zones": {"corners": corners, "edges": edges}})] == ["TL"]


def test_a_face_that_was_uploaded_but_not_judged_blocks_clean():
    bad = {"ok": False, "error": "照片不合格：照片模糊", "candidates": []}
    v = judge({"front": bad, "back": face()})["verdict"]
    assert v["code"] == "insufficient" and "正面沒有判" in v["reason"] and "不能說沒問題" in v["reason"]
    # 正面有判、但印刷框找不到（滿版卡）：置中沒有量到，不能說置中沒問題
    full = face(centering={"ok": False, "reason": "找不到印刷框", "sides": {}})
    r = judge({"front": full, "back": face()})
    assert r["caps"]["assumed"] == ["front"]
    assert r["verdict"]["code"] == "insufficient" and "正面的置中量不到" in r["verdict"]["reason"]


def test_centering_headline_mentions_damage_and_the_borderline():
    faces = {"front": face(centering=cen(top=58.0)), "back": face([cand("c1", 1.0, 1.0, 12.0)])}
    v = judge(faces)["verdict"]
    assert v["code"] == "damage" and not v["borderline"] and v["state"] == "no10"   # 先講傷，再講置中（code 跟著最強的原因）
    assert v["headline"].startswith("上不了 PSA 10：背面左上角有磨白（照片上看得很清楚）；置中最高只到 PSA 9")
    v = judge({"front": face(centering=cen(top=55.2, sigma=0.4)), "back": face()})["verdict"]   # 55.2 ± 0.4：門檻 55 在誤差範圍內
    assert v["code"] == "centering" and v["borderline"] and v["state"] == "check"     # 在量測誤差內：不能說上不了
    assert v["headline"].startswith("要先確認：置中剛好在 PSA 10 的門檻邊緣，量測誤差內分不出 9 還是 10")


def test_single_photo_note_and_caps_with_one_face():
    r = judge({"back": face(shots=1, glare=12.0)})
    assert r["caps"]["measured"] == ["back"] and r["caps"]["assumed"] == ["front"]
    assert r["verdict"]["headline"] == "只看背面：目前看不到擋住 PSA 10 的問題"
    notes = "\n".join(r["verdict"]["notes"])
    assert "只有一張照片" in notes and "12% 是反光" in notes
    assert "只有一張照片" not in "\n".join(judge({"back": face(shots=2)})["verdict"]["notes"])


def test_features_have_fixed_columns():
    a = judge({"front": face(), "back": face([cand("c1", 1.0, 1.0, 12.0)])})
    b = judge({"front": {"ok": False, "error": "找不到卡片", "candidates": []}})
    fa, fb = grade.features(a), grade.features(b)
    assert list(fa) == list(fb) and len(fa) > 100
    assert fa["back_corner_TL_score"] == 12.0 and fa["back_n_damage_corner"] == 1 and fa["front_damage_score_max"] == 0.0
    assert fb["front_judged"] == 0 and fb["back_present"] == 0 and fb["back_left_pct"] is None
    json.dumps(fa, allow_nan=False)


def test_manual_centering_with_unchanged_corners_reads_the_lines():
    loc = {"Hinv": np.array([[20.0, 0, 100], [0, 20.0, 50], [0, 0, 1]])}        # 20 px/mm、沒有透視
    m = grade.manual_centering(loc, [[0, 0], [63, 0], [63, 88], [0, 88]], {"left": 3.0, "right": 61.0, "top": 2.5, "bottom": 84.5})
    w = {s: m["sides"][s]["width_mm"] for s in m["sides"]}
    assert w == pytest.approx({"left": 3.0, "right": 2.0, "top": 2.5, "bottom": 3.5}, abs=1e-6)
    assert m["left_pct"] == pytest.approx(60.0) and m["top_pct"] == pytest.approx(100 * 2.5 / 6)
    assert m["corners_px"][2] == pytest.approx([100 + 63 * 20, 50 + 88 * 20])
    # 把左上角往裡拉 0.5 mm：左邊和上邊的邊框各少掉一些
    m2 = grade.manual_centering(loc, [[0.5, 0.5], [63, 0], [63, 88], [0, 88]], {"left": 3.0, "right": 61.0, "top": 2.5, "bottom": 84.5})
    assert m2["sides"]["left"]["width_mm"] < 3.0 and m2["sides"]["top"]["width_mm"] < 2.5
    for corners, lines in (([[0, 0], [63, 0], [63, 88]], {"left": 3, "right": 60, "top": 3, "bottom": 85}),
                           ([[0, 0], [63, 0], [63, 88], [0, 88]], {"left": 3, "right": 60, "top": 3}),
                           ([[0, 0], [63, 0], [63, 88], [0, 88]], {"left": -1, "right": 60, "top": 3, "bottom": 85}),
                           ([[30, 0], [63, 0], [63, 88], [0, 88]], {"left": 3, "right": 60, "top": 3, "bottom": 85})):
        with pytest.raises(ValueError):
            grade.manual_centering(loc, corners, lines)


# ---------------------------------------------------------------- 存檔

def test_store_ids_and_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    assert store.ID_RE.match(sid) and store.path(sid).is_dir()
    for bad in ("../etc", "abc", sid + "/..", ""):
        with pytest.raises(KeyError):
            store.path(bad)
    store.save(sid, {"id": sid, "a": np.float32(1.5), "b": float("nan"), "c": np.arange(3), "d": np.bool_(True)})
    assert store.load(sid) == {"id": sid, "a": 1.5, "b": None, "c": [0, 1, 2], "d": True}


# ---------------------------------------------------------------- HTTP：合成卡片走完整個流程

def jpeg(rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes()


def synthetic_back(speck=False):
    """藍框背面，左上角畫一段 3 mm 的白邊（和 test_damage 同一種畫法）。speck：左邊框上再畫一個 0.5 mm 的白點（擦得掉的那種）。"""
    rng = np.random.default_rng(3)
    tex, al, _ = synth.make_texture([3.0, 3.0, 3.0, 3.0], synth.BACK, rng)
    t = synth.TEX_PPM
    depth = cv2.distanceTransform((al > 0.5).astype(np.uint8), cv2.DIST_L2, 5) / t
    yy, xx = np.mgrid[:tex.shape[0], :tex.shape[1]] / float(t)
    tip = 3.0 * (1 - 0.7071)
    tex[(depth < 0.3) & (np.hypot(xx - tip, yy - tip) < 1.5)] = (0.92, 0.92, 0.90)
    if speck:
        tex[np.hypot(xx - 1.5, yy - 40.0) < 0.25] = (0.92, 0.92, 0.90)
    return synth.render(tex, al, rng, scene=SCENE, ppm=PPM, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app")
    mp = pytest.MonkeyPatch()
    mp.setattr(store, "ROOT", tmp / "scans")
    mp.setattr(reference, "DATA", tmp / "data")
    mp.setattr(reference, "BACK_MODEL", tmp / "data" / "back_model.npz")
    mp.setattr(reference, "BACK_SAMPLES", tmp / "data" / "back_samples.npz")
    mp.setattr(reference, "ONLINE", False)
    mp.setattr(phone_server, "UPLOADS", tmp / "uploads")
    (tmp / "data").mkdir()
    threading.Thread(target=phone_server.worker, daemon=True).start()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), phone_server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:%d" % httpd.server_address[1]
    httpd.shutdown()
    mp.undo()


def call(base, path, data=None, raw=False):
    """回傳 (HTTP 狀態, 內容)。data 給 dict 會轉成 JSON。"""
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    req = urllib.request.Request(base + path, data=data, method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
            return r.status, body if raw else json.loads(body)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def run_scan(base, files):
    sid = call(base, "/api/scan", b"{}")[1]["id"]
    for slot, body in files.items():
        code, r = call(base, "/api/scan/%s/file/%s" % (sid, slot), body)
        assert code == 200 and r["ok"], r
    assert call(base, "/api/scan/%s/start" % sid, b"{}")[0] == 200
    t = time.time()
    while time.time() - t < 180:
        st = call(base, "/api/scan/" + sid)[1]
        if st["state"] not in ("queued", "running"):
            return sid, st
        time.sleep(0.2)
    raise AssertionError("算了 180 秒還沒好")


@pytest.fixture(scope="module")
def done(server):
    sid, st = run_scan(server, {"back": jpeg(synthetic_back())})
    assert st["state"] == "done", st
    return sid, st["result"]


def test_page_and_static_files(server):
    code, html = call(server, "/", raw=True)
    assert code == 200 and b"/static/app.js" in html and b"http" not in html.replace(b"http-equiv", b"")   # 沒有外部網址
    assert call(server, "/static/app.js", raw=True)[0] == 200 and call(server, "/static/app.css", raw=True)[0] == 200
    assert call(server, "/static/../phone_server.py")[0] == 404


def test_scan_flow_gives_verdict_views_and_crops(server, done):
    sid, r = done
    d = r["faces"]["back"]
    assert r["status"] == "done" and d["ok"] and d["centering"]["ok"]
    assert abs(d["centering"]["left_pct"] - 50) < 1.5 and abs(d["centering"]["top_pct"] - 50) < 1.5
    top = d["candidates"][0]
    assert top["zone"] == "corner" and top["where"] == "TL" and top["class"] == "damage" and top["rank"] == 1
    assert r["verdict"]["code"] == "damage" and r["verdict"]["blockers"][0]["id"] == top["id"]
    assert "只有一張照片" in "\n".join(r["verdict"]["notes"])
    assert r["features"]["back_corner_TL_score"] == pytest.approx(top["score"]) and r["features"]["front_present"] == 0
    assert len(d["zones"]["glare_grid"]) == 88 and len(d["zones"]["glare_grid"][0]) == 63
    for v in d["views"]:
        code, body = call(server, "/api/scan/%s/img/back_%s.jpg" % (sid, v), raw=True)
        assert code == 200 and body[:2] == b"\xff\xd8"
    assert call(server, "/api/scan/%s/crop/%s" % (sid, top["crop"]), raw=True)[0] == 200
    assert call(server, "/api/scan/%s/img/..%%2Fresult.jpg" % sid)[0] == 404
    assert (store.path(sid) / "upload" / "back.jpg").is_file() and (store.path(sid) / "result.json").is_file()
    assert not d["back_model"]["added"] and "正面" in d["back_model"]["why"]   # 沒拍正面、不知道是哪一張卡：不加進背面模型
    assert not reference.BACK_SAMPLES.exists()


def test_label_changes_the_verdict_and_is_saved(server, done):
    sid, r = done
    blockers = [b["id"] for b in r["verdict"]["blockers"]]
    for cid in blockers:
        code, out = call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": cid, "value": "not"})
        assert code == 200
    assert out["result"]["verdict"]["code"] != "damage" and not out["result"]["verdict"]["blockers"]
    assert store.load(sid)["labels"]["back"][blockers[0]] == "not"
    code, out = call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": blockers[0], "value": "damage"})
    assert out["result"]["verdict"]["code"] == "damage" and out["result"]["verdict"]["blockers"][0]["confirmed"]
    for cid in blockers:
        call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": cid, "value": None})
    assert store.load(sid)["labels"]["back"] == {}
    assert call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": "nope", "value": "not"})[0] == 404
    assert call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": blockers[0], "value": "<b>"})[0] == 400


def test_adjust_recomputes_centering_and_keeps_the_automatic_one(server, done):
    sid, r = done
    auto = r["faces"]["back"]["centering"]
    q = r["faces"]["back"]["frame_quad"]
    lines = {"left": (q[0][0] + q[3][0]) / 2, "right": (q[1][0] + q[2][0]) / 2, "top": (q[0][1] + q[1][1]) / 2, "bottom": (q[2][1] + q[3][1]) / 2}
    corners = [[0, 0], [63, 0], [63, 88], [0, 88]]
    code, out = call(server, "/api/scan/%s/adjust" % sid, {"face": "back", "corners": corners, "lines": lines})
    m = out["result"]["faces"]["back"]["centering_manual"]
    assert code == 200 and abs(m["left_pct"] - auto["left_pct"]) < 1.0 and abs(m["top_pct"] - auto["top_pct"]) < 1.0   # 框線沒動 → 和自動的差不多
    code, out = call(server, "/api/scan/%s/adjust" % sid, {"face": "back", "corners": corners, "lines": dict(lines, left=lines["left"] + 8.0)})
    b = out["result"]["faces"]["back"]                               # 背面 PSA 10 的門檻是 75/25：左邊框拉寬 8 mm 就超過
    assert b["centering_manual"]["left_pct"] > 75 and b["centering"]["left_pct"] == auto["left_pct"]   # 兩組都留著
    v = out["result"]["verdict"]                                         # 合成卡的角有確定的磨白：code 跟著最強的原因（傷），置中另列一個原因
    assert v["code"] in ("centering", "damage") and any(x["kind"] == "centering" for x in v["reasons"]) and out["result"]["caps"]["manual"] == ["back"]
    assert out["result"]["features"]["back_manual_left_pct"] == pytest.approx(b["centering_manual"]["left_pct"])
    assert call(server, "/api/scan/%s/adjust" % sid, {"face": "back", "corners": corners, "lines": {"left": 70}})[0] == 400
    assert call(server, "/api/scan/%s/adjust" % sid, {"face": "front", "corners": corners, "lines": lines})[0] == 404
    code, out = call(server, "/api/scan/%s/adjust" % sid, {"face": "back", "reset": True})
    assert out["result"]["faces"]["back"]["centering_manual"] is None and out["result"]["verdict"]["code"] == "damage"


def test_grade_history_and_csv(server, done):
    sid, r = done
    assert call(server, "/api/scan/%s/grade" % sid, {"psa": 9, "company": "PSA", "cert": "12345678"})[0] == 200
    assert call(server, "/api/scan/%s/grade" % sid, {"psa": 11, "company": "PSA", "cert": ""})[0] == 400
    assert call(server, "/api/scan/%s/grade" % sid, {"psa": 9, "company": "PSA", "cert": "../x"})[0] == 400
    row = next(s for s in call(server, "/api/history")[1]["scans"] if s["id"] == sid)
    assert row["grade"]["psa"] == 9 and row["headline"] and row["thumb"] == "back"
    assert call(server, "/api/scan/%s/img/back_thumb.jpg" % sid, raw=True)[0] == 200
    code, body = call(server, "/api/export.csv", raw=True)
    rows = list(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
    mine = next(x for x in rows if x["scan_id"] == sid)
    assert mine["psa_actual"] == "9" and mine["grade_company"] == "PSA" and mine["grade_cert"] == "12345678"
    assert float(mine["back_corner_TL_score"]) > grade.BLOCK_SCORE and mine["front_left_pct"] == ""


def test_ai_is_only_described_never_called_by_the_scan(server, done, monkeypatch):
    sid, r = done
    assert r["ai"] == {}                                             # 算的時候沒有碰 AI
    code, info = call(server, "/api/scan/%s/ai?face=back" % sid)
    assert code == 200 and set(info) == {"available", "n", "estimate"} and "ok" in info["available"]
    monkeypatch.setattr(aijudge, "available", lambda: {"ok": False, "provider": None, "model": None, "reason": "沒有設定"})
    code, out = call(server, "/api/scan/%s/ai" % sid, {"face": "back"})
    assert code in (400, 503) and "沒有設定" in out["error"] + out.get("advice", "")


def test_bad_uploads_get_a_readable_message(server, monkeypatch):
    sid = call(server, "/api/scan", b"{}")[1]["id"]
    for body in (b"", b"hello, this is not a photo\n" * 10):
        code, out = call(server, "/api/scan/%s/file/front" % sid, body)
        assert code == 400 and out["error"] and out["advice"]
    assert call(server, "/api/scan/%s/file/side" % sid, b"x")[0] == 400
    assert call(server, "/api/scan/%s/start" % sid, b"{}")[0] == 400           # 還沒有照片
    assert call(server, "/api/scan/20200101-000000-abcd")[0] == 404
    assert call(server, "/api/scan/..%2F..%2Fetc")[0] == 404
    assert call(server, "/api/scan/%s/label" % sid, b"not json")[0] == 400
    monkeypatch.setattr(phone_server, "MAX_BYTES", 1 << 20)                    # 正式是 80 MB；這裡用 1 MB 測同一條路
    code, out = call(server, "/api/scan/%s/file/front" % sid, b"\xff\xd8\xff" + b"0" * (2 << 20))
    assert code == 413 and "太大" in out["error"]
    assert not list((store.path(sid) / "upload").glob("*"))                    # 壞的上傳沒有留下檔案


def test_photo_without_a_card_fails_politely(server):
    rng = np.random.default_rng(0)
    blank = np.clip(0.45 + rng.normal(0, 0.01, (1200, 900, 3)), 0, 1)
    sid, st = run_scan(server, {"front": jpeg(blank)})
    assert st["state"] == "done"
    d, v = st["result"]["faces"]["front"], st["result"]["verdict"]
    assert not d["ok"] and d["error"] and d["advice"]
    assert v["code"] == "insufficient" and v["headline"] == "照片不足以判斷"


def test_sniff_tells_video_from_heic():
    box = lambda brand: b"\x00\x00\x00\x18ftyp" + brand + b"\x00" * 4
    assert phone_server.sniff(box(b"heic")) == ".heic" and phone_server.sniff(box(b"mif1")) == ".heic"
    assert phone_server.sniff(box(b"qt  ")) == ".mov" and phone_server.sniff(box(b"mp42")) == ".mp4"
    assert phone_server.sniff(box(b"3gp4")) == ".mp4"               # 不認得的 ftyp 是影片，不是 HEIC（以前會變成「檔案打不開」）


def test_recompute_keeps_the_manual_lines(server, done):
    sid, r = done
    q = r["faces"]["back"]["frame_quad"]
    lines = {"left": (q[0][0] + q[3][0]) / 2 + 1.0, "right": (q[1][0] + q[2][0]) / 2, "top": (q[0][1] + q[1][1]) / 2, "bottom": (q[2][1] + q[3][1]) / 2}
    code, out = call(server, "/api/scan/%s/adjust" % sid, {"face": "back", "corners": [[0, 0], [63, 0], [63, 88], [0, 88]], "lines": lines})
    manual = out["result"]["faces"]["back"]["centering_manual"]
    assert code == 200 and manual
    assert call(server, "/api/scan/%s/start" % sid, b"{}")[0] == 200            # 同一張照片重算
    t = time.time()
    while time.time() - t < 180:
        st = call(server, "/api/scan/" + sid)[1]
        if st["state"] not in ("queued", "running"):
            break
        time.sleep(0.2)
    again = st["result"]
    assert again["faces"]["back"]["centering_manual"]["left_pct"] == pytest.approx(manual["left_pct"])
    assert again["caps"]["manual"] == ["back"]
    call(server, "/api/scan/%s/adjust" % sid, {"face": "back", "reset": True})


def test_failed_scan_is_not_exported_and_can_be_deleted(server):
    sid, st = run_scan(server, {"front": jpeg(np.full((600, 450, 3), 0.5, np.float32))})   # 一張灰色的圖：找不到卡片
    assert st["state"] == "done" and not st["result"]["faces"]["front"]["ok"]
    assert st["result"]["verdict"]["code"] == "insufficient"
    rows = list(csv.DictReader(io.StringIO(call(server, "/api/export.csv", raw=True)[1].decode("utf-8-sig"))))
    assert sid not in [x["scan_id"] for x in rows]
    assert sid in [s["id"] for s in call(server, "/api/history")[1]["scans"]]
    assert call(server, "/api/scan/%s/delete" % sid, b"{}")[0] == 200
    assert call(server, "/api/scan/" + sid)[0] == 404 and sid not in [s["id"] for s in call(server, "/api/history")[1]["scans"]]
    assert call(server, "/api/scan/%s/delete" % sid, b"{}")[0] == 404


# ---------------------------------------------------------------- 超廣角鏡頭的提醒

def with_exif(data, focal, lens):
    """把 JPEG 加上 EXIF 的焦距（0x920A）和鏡頭規格（0xA432）。"""
    exif = Image.Exif()
    ifd = exif.get_ifd(0x8769)
    ifd[0x920A] = IFDRational(int(round(focal * 1000)), 1000)
    ifd[0xA432] = tuple(IFDRational(int(round(v * 100)), 100) for v in lens)
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, "JPEG", quality=92, exif=exif)
    return out.getvalue()


def test_ultra_wide_is_read_from_exif(tmp_path):
    grey = jpeg(np.full((40, 30, 3), 0.5, np.float32))
    triple = (2.22, 16.89, 1.78, 2.8)                                           # 真實檔案裡的鏡頭規格（三顆鏡頭的手機）
    cases = {"wide": (with_exif(grey, 2.22, triple), True),                     # 最短的那一顆 = 超廣角
             "main": (with_exif(grey, 6.765, triple), False),
             "tele": (with_exif(grey, 16.89, triple), False),
             "one": (with_exif(grey, 4.2, (4.2, 4.2, 1.8, 1.8)), False),        # 只有一顆鏡頭：最短的就是主鏡頭
             "none": (grey, False)}                                             # 沒有 EXIF：不知道，不提醒
    for name, (data, want) in cases.items():
        f = tmp_path / (name + ".jpg")
        f.write_bytes(data)
        assert scan.ultra_wide(f) is want, name



def test_open_passes_ultra_wide_to_locate(tmp_path):
    """超廣角拍的照片，scan 要把這件事傳給 card.locate（不然寬高比不會扣掉鏡頭那一份，NEW 背面置中誤差會變成 ±6.8）。"""
    grey = jpeg(np.full((40, 30, 3), 0.5, np.float32))
    f = tmp_path / "wide.jpg"
    f.write_bytes(with_exif(grey, 2.22, (2.22, 16.89, 1.78, 2.8)))
    _, exif = scan._open(f)
    assert exif and exif.get("ultra_wide") is True
    f.write_bytes(with_exif(grey, 6.765, (2.22, 16.89, 1.78, 2.8)))
    _, exif = scan._open(f)
    assert not (exif or {}).get("ultra_wide")

# ---------------------------------------------------------------- 和上一次掃描比

def channel(spot=0.0, at=(10.0, 2.5), base=40.0, glare=None, seed=0):
    """一小塊 30 × 5 mm 的邊框（30 px/mm，四周 1 mm 是卡片外面）：亮度 base、雜訊 0.5，at 的位置畫一個比周圍亮 spot 的 0.4 mm 點。"""
    ppm, rng = 30.0, np.random.default_rng(seed)
    v = base + cv2.GaussianBlur(rng.normal(0, 2.0, (210, 960)).astype(np.float32), (0, 0), 2.0)
    yy, xx = np.mgrid[:210, :960] / ppm - 1.0
    v += spot * np.exp(-((xx - at[0]) ** 2 + (yy - at[1]) ** 2) / (2 * 0.12 ** 2))
    inside = ((xx >= 0) & (xx <= 30) & (yy >= 0) & (yy <= 5)).astype(np.uint8)
    ok = inside > 0
    if glare:
        ok &= ~((xx >= glare[0]) & (xx <= glare[1]))
    return scan._channel(v, ok, inside, ppm, np.zeros((210, 960, 3), np.uint8))


SPOT = {"x_mm": 10.0, "y_mm": 2.5, "w_mm": 0.4, "h_mm": 0.4, "zone": "border", "kind": "white speck", "contrast": 8.0}


def test_compare_measures_the_spot_itself():
    m = scan._cmp_measure(channel(spot=8.0), SPOT, 1)
    assert m["z"] >= scan.CMP_SEEN_Z and 3.0 < m["c"] < 9.0 and m["sign"] == 1
    off = scan._cmp_measure(channel(spot=8.0), dict(SPOT, x_mm=10.5), 1)         # 兩次定位差 0.5 mm 還是量得到
    assert off["c"] == pytest.approx(m["c"], abs=0.5)
    empty = scan._cmp_measure(channel(), SPOT, 1)
    assert empty["z"] < scan.CMP_NONE_Z and empty["c"] < scan.CMP_SEEN_DL
    dark = scan._cmp_measure(channel(spot=-8.0), SPOT, 0)                        # 沒說亮暗：兩個都量
    assert dark["sign"] == -1 and dark["z"] >= scan.CMP_SEEN_Z
    assert scan._cmp_measure(channel(spot=8.0, glare=(8.0, 12.0)), SPOT, 1) is None   # 整塊在反光區裡：判不了
    assert scan._cmp_measure(channel(spot=8.0), dict(SPOT, x_mm=45.0), 1) is None     # 卡片外面


def test_compare_says_gone_only_when_the_spot_could_be_seen():
    judge_ = lambda new, sharper=1.0, **more: scan._cmp_judge(dict(SPOT, **more), {"photo": channel(spot=8.0)}, {"photo": new}, sharper)
    still = judge_(channel(spot=6.0, seed=1))
    assert still["own"] == ["photo"] and still["seen"] == ["photo"] and not still["gone"]
    gone = judge_(channel(seed=1))
    assert gone["gone"] == ["photo"] and not gone["seen"] and not gone["vague"]
    glare = judge_(channel(seed=1, glare=(8.0, 12.0)))                           # 這次那裡是反光：不能算消失
    assert glare["blind"] and not glare["gone"] and not glare["seen"]
    hazy = judge_(channel(seed=1, base=60.0))                                    # 這次那裡的光線差很多：不能算消失
    assert hazy["light"] and hazy["vague"] and not hazy["gone"]
    blurry = judge_(channel(seed=1), sharper=0.3)                                # 這次糊很多：上次這種對比的點這次本來就拍不出來
    assert blurry["vague"] and not blurry["gone"]
    shade = judge_(channel(seed=1), kind="pressure mark / dent")                 # 壓痕在照片裡時有時無：照片不能說它不見了
    assert not shade["gone"] and not shade["seen"]
    art = judge_(channel(seed=1), zone="surface")                                # 卡面有圖案：照片不拿來量
    assert not art["own"] and not art["gone"] and not art["nums"]
    faint = scan._cmp_judge(SPOT, {"photo": channel(spot=1.0)}, {"photo": channel(seed=1)}, 1.0)
    assert not faint["own"] and not faint["gone"]                                # 上次自己都量不出來的：不比
    flat = scan._cmp_judge(SPOT, {"flat": channel(spot=8.0)}, {"flat": channel(seed=1)}, 1.0)
    assert flat["own"] == ["flat"] and not flat["gone"] and not flat["vague"]    # 去反光圖量不到不代表不見了


def test_compare_relief_uses_the_sweep_thresholds():
    def relief(peak, swept=True):
        z = np.zeros((90, 400), np.float32)
        z[40:44, 100:110] = peak
        return scan._channel(z, np.full(z.shape, swept), np.ones(z.shape, np.uint8), 16.0, np.zeros(z.shape + (3,), np.uint8), relief=True)
    dent = {"x_mm": 5.5, "y_mm": 1.6, "w_mm": 1.0, "h_mm": 0.4, "zone": "surface", "kind": "pressure mark / dent", "contrast": 0.3}
    judge_ = lambda new: scan._cmp_judge(dent, {"relief": relief(12.0)}, {"relief": new}, 1.0)
    assert judge_(relief(7.0))["seen"] == ["relief"]                             # 變弱了但還過偵測門檻：還在
    assert judge_(relief(4.0))["vague"] and not judge_(relief(4.0))["gone"]      # 不上不下：不下結論
    assert judge_(relief(1.0))["gone"] == ["relief"]
    assert judge_(relief(1.0, swept=False))["blind"] and not judge_(relief(1.0, swept=False))["gone"]   # 這次沒掃到


def test_previous_lists_earlier_scans_of_the_same_card_first(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    def make(sid, number, faces=("back",)):
        (tmp_path / sid).mkdir()
        r = judge({f: face() for f in faces})
        store.save(sid, dict(r, id=sid, created=sid, card={"number": number} if number else None))
    make("20260101-000001-aaaa", None)                  # 只拍背面：認不出是哪一張
    make("20260101-000002-aaaa", "XY04")
    make("20260101-000003-aaaa", "SV-123")              # 認得出是別張卡：不能比
    make("20260101-000004-aaaa", "xy 04", faces=("front",))   # 同一張卡但沒有同一面：不能比
    make("20260101-000005-aaaa", "XY04")
    make("20260101-000006-aaaa", "XY04")                # 比較新的：不是「上一次」
    got = scan.previous("20260101-000005-aaaa")
    assert [(p["id"][9:15], p["same"]) for p in got] == [("000002", True), ("000001", False)]
    assert [p["id"][9:15] for p in scan.previous("20260101-000001-aaaa")] == []
    with pytest.raises(ValueError):
        scan.compare("20260101-000001-aaaa")            # 沒有可以自動挑的
    with pytest.raises(ValueError):
        scan.compare("20260101-000005-aaaa", "20260101-000003-aaaa")


def test_cleaned_marks_what_is_still_there_and_can_be_undone(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    r = judge({"back": face([cand("s1", 1.0, 40.0, 2.5, cls="stain", zone="border", where="left", kind="stain"),
                             cand("s2", 1.0, 20.0, 2.5, cls="unsure", zone="border", where="left", kind="stain"),
                             cand("s3", 1.0, 70.0, 2.5, cls="stain", zone="border", where="left", kind="stain")])})
    s1, s2, s3 = r["faces"]["back"]["candidates"]
    carry = dict(s1, id="prev-old9", y_mm=60.0, source="compare", sources=["compare"])
    r["compare"] = {"with": "x", "confirmed": {}, "faces": {"back": {"items": [
        {"status": "still", "class": "stain", "new": s1["id"]},
        {"status": "still", "class": "unsure", "new": s2["id"]},                 # 這一個人已經標過「不是」：不動
        {"status": "still", "class": "stain", "new": None, "carry": carry},      # 這次的清單沒列、但量得到還在
        {"status": "unseen", "class": "stain", "new": s3["id"]},                 # 看不到的不算
        {"status": "still", "class": "damage", "new": "already-damage"}]}}}
    r["labels"] = {"back": {s2["id"]: "not"}}
    store.save(sid, scan.rejudge(dict(r, id=sid)))
    before = store.load(sid)
    assert before["verdict"]["code"] != "damage"                                 # 只是比過：判定不變
    out = scan.cleaned(sid, "back")
    assert out["labels"]["back"] == {s1["id"]: "damage", s2["id"]: "not", "prev-old9": "damage"}
    assert out["compare"]["confirmed"]["back"] == [s1["id"], "prev-old9"]
    assert [c["id"] for c in out["faces"]["back"]["candidates"]][-1] == "prev-old9"
    assert out["verdict"]["code"] == "damage" and len(out["verdict"]["blockers"]) == 2
    assert out["verdict"]["state"] == "no10" and out["verdict"]["reasons"][0]["kind"] == "stain"       # 清潔過還在的：照 PSA 對污漬的寫法
    pc = out["verdict"]["psa_condition"]                                        # PSA 只寫了蠟漬：其他污漬推不出上限，不拿「背面蠟漬 9 分」來比
    assert pc["cap"] is None and "有洗不掉的污漬" in pc["basis"][0] and "推不出上限" in pc["basis"][0]
    again = scan.cleaned(sid, "back")                                            # 再按一次不會重複加
    assert len(again["faces"]["back"]["candidates"]) == 4 and again["labels"] == out["labels"]
    back = scan.cleaned(sid, "back", undo=True)
    assert back["labels"]["back"] == {s2["id"]: "not"} and back["verdict"] == before["verdict"]
    assert [c["id"] for c in back["faces"]["back"]["candidates"]] == [s1["id"], s2["id"], s3["id"]]
    with pytest.raises(KeyError):
        scan.cleaned(sid, "front")


def fake_compare(monkeypatch, judged):
    """_cmp_one 的判斷邏輯，不讀圖：每個候選 id 回到另一次的圖上量的結果由 judged 給（沒給的 = 量不到、判不了）。"""
    none = {"own": [], "seen": [], "gone": [], "vague": False, "light": False, "blind": False, "nums": {}}
    monkeypatch.setattr(scan, "_cmp_face", lambda sid, d, f: {"photo": None, "flat": None, "relief": None})
    def fake(c, src, dst, sharper):
        j = dict(none, **judged.get(c["id"], {}))
        j["nums"] = {n: {"was": None, "now": None} for n in j["own"]}
        return j
    monkeypatch.setattr(scan, "_cmp_judge", fake)
    monkeypatch.setattr(scan, "_cmp_crop", lambda c, a, b: np.zeros((2, 2, 3), np.uint8))
    def side(cands):
        d = face(cands)
        d["candidates"] = [dict(c, rank=i + 1) for i, c in enumerate(d["candidates"])]
        d["quality"]["metrics"] = {"edge_width_mm": 0.1}
        return d
    return side


def test_compare_needs_a_direct_measurement_and_a_known_card(monkeypatch):
    side = fake_compare(monkeypatch, {
        "gone1": {"own": ["photo"], "gone": ["photo"]},                          # 上次清楚、這次那個位置量不到
        "pair-old": {}, "pair-new": {},                                         # 兩次的清單在同一個位置都有，但兩邊都量不到
        "nail-old": {"own": ["relief"], "seen": ["relief"]},                    # 指甲痕：掃光起伏這次還量得到
        "band-old": {"own": ["flat"], "seen": ["flat"]},                        # 卡邊的光影：去反光圖量到的不算
        "band-new": {"own": ["relief"], "gone": ["relief"]}})                   # 這次才有、上次那裡量不到
    sweep = lambda cid, x, y, **k: dict(cand(cid, x, y, 6.0, zone="border", where="top", kind="pressure mark / dent", w_mm=3.0, h_mm=0.6, **k), source="sweep")
    old = side([cand("gone1", 1.0, 40.0, 5.0, cls="stain", zone="border", where="left", kind="white speck"),
                cand("pair-old", 1.0, 60.0, 4.0, zone="border", where="left", kind="white speck"),
                sweep("nail-old", 33.0, 1.5), sweep("band-old", 1.2, 27.0)])
    new = side([cand("pair-new", 1.2, 60.2, 4.0, zone="border", where="left", kind="white speck"),
                sweep("nail-new", 33.2, 1.6), sweep("band-x", 2.2, 27.6), sweep("band-new", 60.7, 42.1)])
    got = lambda same: {i["old"] or i["new"]: i["status"] for i in scan._cmp_one("a", old, "b", new, "back", same)[0]["items"]}
    st = got(True)
    assert st["gone1"] == "gone" and st["nail-old"] == "still"
    assert st["pair-old"] == "unseen" and st["pair-new"] == "new_unsure"         # 清單對得上不夠：要直接量到才算還在
    assert st["band-old"] == "unseen" and st["band-x"] == "new_unsure"           # 卡邊 2.5 mm 內、只有掃光看到：去反光圖量到的不算還在
    assert st["band-new"] == "new_unsure"                                        # 也不能說「新出現」
    st = got(False)                                                              # 認不出是同一張卡：不說不見了、新出現
    assert st["gone1"] == "unseen" and "gone" not in st.values() and "new" not in st.values()


def test_compare_pairs_edge_spots_across_the_edge(monkeypatch):
    # A 點：上次判成邊框上的污漬 (1.1, 54.2)，這次判成最外緣的白邊 (−0.3, 54.5)：同一個東西，不能變成兩筆
    side = fake_compare(monkeypatch, {"A-new": {"own": ["photo"], "seen": ["photo"]}})
    old = side([cand("A-old", 1.1, 54.2, 3.0, cls="stain", zone="border", where="left", kind="white speck", w_mm=0.4, h_mm=0.4)])
    new = side([cand("A-new", -0.3, 54.5, 2.3, zone="edge", where="left", w_mm=0.2, h_mm=0.8)])
    items = scan._cmp_one("a", old, "b", new, "back", True)[0]["items"]
    assert [(i["status"], i["old"], i["new"]) for i in items] == [("still", "A-old", "A-new")]


def test_compare_keeps_the_old_crops_when_it_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    ids = ["20260101-000001-aaaa", "20260101-000002-aaaa"]
    for sid in ids:
        (tmp_path / sid / "crop").mkdir(parents=True)
        store.save(sid, dict(judge({"back": face([cand("c1", 1.0, 1.0, 9.0)])}), id=sid, created=sid, card={"number": "XY04"}))
    old_crop = tmp_path / ids[1] / "crop" / "cmp_back_01.jpg"
    old_crop.write_bytes(b"x")
    monkeypatch.setattr(scan, "_cmp_one", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        scan.compare(ids[1], ids[0])
    assert old_crop.exists()                                                     # 算到一半出錯：上一次的並排圖還在


def test_compare_with_an_earlier_scan_over_http(server):
    """同一張合成卡掃兩次：第一次左邊框有一個白點（髒汙），第二次擦掉了、而且是超廣角鏡頭拍的。"""
    old, st = run_scan(server, {"back": jpeg(synthetic_back(speck=True))})
    assert st["state"] == "done" and not any("超廣角" in w for w in st["result"]["faces"]["back"]["warnings"])
    speck = [c for c in st["result"]["faces"]["back"]["candidates"] if abs(c["x_mm"] - 1.5) < 0.5 and abs(c["y_mm"] - 40.0) < 0.5]
    assert speck, [(c["x_mm"], c["y_mm"]) for c in st["result"]["faces"]["back"]["candidates"]]
    new, st = run_scan(server, {"back": with_exif(jpeg(synthetic_back()), 2.22, (2.22, 16.89, 1.78, 2.8))})
    r = st["result"]
    assert st["state"] == "done" and r["faces"]["back"]["ok"]                    # 提醒不擋判定
    assert sum("超廣角" in w and "1x" in w for w in r["faces"]["back"]["warnings"]) == 1
    choices = call(server, "/api/scan/%s/previous" % new)[1]["choices"]
    assert old in [c["id"] for c in choices] and not any(c["same"] for c in choices)   # 只有背面：認不出卡，要人自己挑
    assert call(server, "/api/scan/%s/compare" % new, {})[0] == 400
    assert call(server, "/api/scan/%s/cleaned" % new, {"face": "back"})[0] == 404      # 還沒比過
    code, out = call(server, "/api/scan/%s/compare" % new, {"with": old})
    assert code == 200, out
    cmp = out["result"]["compare"]
    assert cmp["with"] == old and out["result"]["verdict"] == r["verdict"] and out["result"]["labels"] == r["labels"]   # 只比、不改判定
    items = cmp["faces"]["back"]["items"]
    gone = [i for i in items if i["old"] == speck[0]["id"]]
    assert [i["status"] for i in gone] == ["unseen"], gone                      # 只拍背面、認不出是同一張卡：不說「不見了」
    assert "認不出是不是同一張卡" in cmp["faces"]["back"]["notes"][0]
    corner = [i for i in items if i["x_mm"] < 3 and i["y_mm"] < 3]
    assert corner and all(i["status"] == "still" and i["old"] and i["new"] for i in corner)   # 左上角的白邊兩次都在
    assert not [i for i in items if i["status"] == "new"]
    code, img = call(server, "/api/scan/%s/crop/%s" % (new, gone[0]["crop"]), raw=True)
    assert code == 200 and cv2.imdecode(np.frombuffer(img, np.uint8), 1).shape == (scan.CMP_PANEL, 2 * scan.CMP_PANEL + 4, 3)
    code, out = call(server, "/api/scan/%s/cleaned" % new, {"face": "back"})           # 沒有還在的污漬：按了也不會改
    assert code == 200 and out["result"]["verdict"] == r["verdict"]
    assert call(server, "/api/scan/%s/compare" % old, {"with": new})[0] == 400         # 不能拿比較新的當「上一次」
    for sid in (old, new):
        assert call(server, "/api/scan/%s/delete" % sid, b"{}")[0] == 200


def test_finished_scan_is_compared_with_the_last_scan_of_the_same_card(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    store.save(sid, {"id": sid, "faces": {}, "labels": {"back": {"x": "damage"}},           # 上一次比對按過「還在的算傷」：重算時要先收回
                     "compare": {"confirmed": {"back": ["x"], "front": ["y"]}}})
    calls = []
    monkeypatch.setattr(scan, "previous", lambda s: [{"id": "other", "same": False}, {"id": "earlier", "same": True}])
    monkeypatch.setattr(scan, "compare", lambda s, o: calls.append(o))
    r = scan.run(sid)
    assert calls == ["earlier"] and r["labels"] == {"back": {}}
    def broken(s, o):
        raise RuntimeError("x")
    monkeypatch.setattr(scan, "compare", broken)
    r = scan.run(sid)                                                            # 比不了：這次的結果照樣存，原因寫在 compare.error
    assert r["status"] == "done" and r["compare"]["with"] == "earlier" and "出錯" in r["compare"]["error"]
