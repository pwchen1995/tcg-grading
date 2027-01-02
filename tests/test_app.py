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


SWEPT = {"ok": True, "frames_used": 64}     # 第 9 輪 Q-014、Q-015：「壓痕檢查過」= 一段能用的掃光影片（以前這裡用 shots=2 代替，兩張照片已經不算）


def face(cands=(), centering=None, conf="高", glare=0.0, shots=1, zones=None, sweep=SWEPT):
    z = {"corners": {c: zone() for c in grade.CORNERS}, "edges": {s: zone() for s in grade.SIDES}}
    for name, st in (zones or {}).items():
        z["corners" if name in grade.CORNERS else "edges"][name] = st
    return {"ok": True, "error": None, "quality": {"confidence": conf, "confidence_reasons": ["照片模糊"], "warn": []},
            "centering": centering or cen(), "centering_manual": None, "candidates": grade.merge([list(cands)]),
            "unjudged": [], "glare_percent": glare, "shots": shots, "sweep": sweep, "zones": z}


FA_NOT = {"front": {"corner:%s" % k: "not" for k in grade.CORNERS}}   # 正面四個角你都看了放大圖、說沒有白邊（滿版卡的角程式還不會判）


def judge(faces, labels=None):
    r = {"id": "x", "faces": faces, "labels": labels or {}}
    r["caps"] = grade.caps(faces)
    r["verdict"] = grade.verdict(r)
    return r


def unfinished(v):
    """有地方沒看完（以前 state 是 insufficient）：第 23 輪起照樣給一個最可能的分數，章是 check；code 還是 insufficient，predicted 照舊不給數字。"""
    return (v["state"], v["code"]) == ("check", "insufficient") and v["estimate"]["grade"] and v["headline"].startswith(v["estimate"]["text"])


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


def test_merge_lists_one_stain_once_when_its_centre_sits_in_the_other_box():
    # 9be7 正面左上：掃光影片 0.75×1.25 mm、照片 1.6×4.3 mm 是同一塊記號（大小差 3.4 倍，same_place 不合），以前列了兩次
    sweep = dict(cand("s", 1.97, 3.66, 12.9, cls="stain", kind="疑似污漬／髒汙（可能擦得掉）", w_mm=0.75, h_mm=1.25), source="sweep")
    photo = cand("p", 1.65, 4.3, 4.9, cls="stain", kind="discoloured area", w_mm=1.6, h_mm=4.3)
    out = grade.merge([[photo], [sweep]])
    assert [(c["id"], c["sources"]) for c in out] == [("s", ["photo", "sweep"])]
    # 兩粒 0.35 mm 的小白點相距 1 mm：外框沒有包住對方，照舊兩筆；傷痕和污漬照舊不合
    a = cand("a", 63.0, 20.8, 3.0, cls="unsure", kind="white speck", w_mm=0.38, h_mm=0.3)
    b = cand("b", 62.0, 20.8, 2.9, cls="unsure", kind="white speck", w_mm=0.33, h_mm=0.3)
    assert [c["id"] for c in grade.merge([[a, b]])] == ["a", "b"]
    assert len(grade.merge([[photo], [dict(sweep, **{"class": "damage"})]])) == 2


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
    assert any("還沒有用真實送評分數校正過" in n and "預測" in n for n in v["notes"])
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

    v = judge(faces, {"back": {"c1": "not"}})["verdict"]            # 人說不是傷 → 不擋了，剩污漬要清；第 8 輪 Q-002：正面沒拍，和沒判一樣是照片不足
    assert v["code"] == "insufficient" and v["state"] == "insufficient" and v["reasons"][0]["text"].startswith("正面還沒拍")
    assert any("1 處疑似污漬" in r["text"] for r in v["reasons"])
    v = judge({"front": face(), "back": faces["back"]}, {"back": {"c1": "not"}})["verdict"]   # 兩面都拍：剩污漬要清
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
    assert v["code"] == "insufficient" and v["state"] == "insufficient" and "背面照片可信度低：照片模糊" in v["reason"]


def test_low_confidence_photo_reads_the_same_with_or_without_a_candidate():
    """第 7f 輪：照片可信度低以前只在一個候選都沒有時才算數（「照片不足」、看不出來）；有一個候選就不管，範圍照算、最多到 10。
    現在有沒有候選都一樣：沒裝盒子的卡是「照片不足」、沒有數字（不會因為沒找到東西就估到 10），原因講那張照片自己的原因。
    隔著評級盒的見 test_a_slab_reading_does_not_hang_on_one_speck_on_the_plastic（那裡最外圈看不清楚是盒子的關係）。"""
    none_ = judge({"front": face(), "back": face(conf="低")})["verdict"]
    one = judge({"front": face(), "back": face([cand("s", 30.0, 40.0, 4.0, zone="surface", where="surface", kind="scratch")], conf="低")})["verdict"]
    for v in (none_, one):
        assert unfinished(v) and v["predicted"]["low"] is None and v["predicted"]["high"] is None
        assert any(r["kind"] == "unchecked" and r["text"] == "背面照片可信度低：照片模糊" for r in v["reasons"]), v["reasons"]
        assert v["predicted"]["none_text"] == "背面照片可信度低：照片模糊"
    both = judge({"front": face(conf="低"), "back": face(conf="低")})["verdict"]   # 兩面都低、乾淨的卡（審查的例子：以前估成 10）
    assert unfinished(both) and both["estimate"]["confidence"] == "低" and both["estimate"]["low"] == 8 and both["predicted"]["low"] is None and both["predicted"]["text"] != "10"
    assert "正面照片可信度低：照片模糊；背面照片可信度低：照片模糊" in both["reason"]
    sure = judge({"front": face(), "back": face([cand("c", 1.0, 1.0, 3.8)], conf="低")})["verdict"]   # 確定的傷照樣算：上不了 PSA 10
    assert sure["state"] == "no10" and any("可信度低" in r["text"] for r in sure["reasons"])
    blur = judge({"front": face(), "back": blurry(face())})["verdict"]           # 照片糊了的那一面另外講（blur_text），不算成「可信度低」
    assert not any("可信度低" in r["text"] for r in blur["reasons"]) and "可信度低" not in blur["reason"]
    v = judge({"front": face(), "back": face()})["verdict"]                       # 可信度不是「低」：沒有這一句
    assert v["state"] != "insufficient" and not any("可信度低" in r["text"] for r in v["reasons"])
    v = judge({"front": face([cand("c", 1.0, 1.0, 3.8)]), "back": blurry(face())})["verdict"]   # 確定的傷 + 另一面糊了：章照樣，看不出來的原因講糊了的那一面
    assert v["state"] == "no10" and v["predicted"]["low"] is None and v["predicted"]["none_text"] == "背面照片糊了"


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
    # 第 8 輪審查 R1-5：背面沒拍，正面又判不了：沒拍的那一句照樣講（排在前面，和只拍一面時一樣）
    assert v["reasons"] == [{"kind": "unchecked", "face": "back", "ids": [], "text": "背面還沒拍：那一面的置中、角、切邊、表面都沒檢查，拍背面再判"},
                            {"kind": "unchecked", "face": None, "ids": [], "text": "找不到卡片"}]
    v = judge({"back": face(conf="低")})["verdict"]
    assert v["state"] == "insufficient" and any(r["kind"] == "unchecked" and "可信度低" in r["text"] for r in v["reasons"])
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
    assert v["headline"].startswith(v["estimate"]["text"] + "：還有 4 處疑似傷痕要你看放大圖確認") and "（只有掃光影片看到）" in v["headline"]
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
    assert c["calibrated"] is False and any("gradingstandards" in b for b in c["basis"]) and any("校正" in b for b in c["basis"])
    assert not any("不是預測分數" in b for b in c["basis"])                       # 頁面上不能一邊寫預測、一邊寫「不是預測分數」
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
    assert v["reasons"][0]["kind"] == "damage" and v["reasons"][0]["face"] == "back" and len(v["reasons"][0]["ids"]) == 4   # 一個角一個記號（左上角兩個候選只帶分數高的）
    assert "置中" not in v["headline"].split("；")[0] and v["psa_condition"]["cap"] == 6          # 第 5b 輪：四個角 = 6（推論，見 yaml）
    assert v["code"] == "damage"                                                  # 舊的 code 也要跟著：不是置中的問題
    assert any("背面上邊的 2 處壓痕或凹痕" in x["text"] for x in v["reasons"])        # 指甲痕：要確認，不是確定
    assert any("還沒有用真實送評分數校正過" in n and "預測" in n for n in v["notes"])


def test_unchecked_corners_are_never_called_clean():
    # 右下角 100% 在反光裡、左邊最外圈和淺色背景分不開：量到的「白邊 0.0 mm」不是「沒有白邊」
    f = face(zones={"BR": zone(judged=0.0), "left": zone(outer=1.0)})
    assert [(u["where"], u["why"]) for u in grade.unchecked(f)] == [("BR", "glare"), ("left", "outer")]
    v = judge({"front": face(), "back": f})["verdict"]
    assert v["code"] == "insufficient" and "背面的右下角被反光或閃膜擋住" in v["reason"] and "背面的左邊最外圈約 0.4 mm 和背景分不開" in v["reason"]
    assert any("沒有檢查到的地方" in n for n in v["notes"])
    # 最外圈分不開、但那個角已經找到白邊（列成傷痕）：不算「沒檢查」；量到白、卻沒列成傷痕的，照樣沒看清楚（第 7d 輪）
    assert grade.unchecked(face(cands=[cand("w", 61.8, 1.2, 6.0, where="TR")], zones={"TR": zone(whitened=2.1, outer=0.64)})) == []
    assert [u["why"] for u in grade.unchecked(face(zones={"TR": zone(whitened=2.1, outer=0.64)}))] == ["outer"]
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
    assert v["headline"].startswith(v["estimate"]["text"] + "：置中剛好在 PSA 10 的門檻邊緣，量測誤差內分不出 9 還是 10")


def test_single_photo_note_and_caps_with_one_face():
    r = judge({"back": face(sweep=None, glare=12.0)})
    assert r["caps"]["measured"] == ["back"] and r["caps"]["assumed"] == ["front"]
    assert r["verdict"]["headline"] == "照片不足以判斷" and r["verdict"]["state"] == "insufficient"   # 第 8 輪 Q-002：沒拍的那一面不是沒問題
    notes = "\n".join(r["verdict"]["notes"])
    assert "背面沒有掃光影片：壓痕、指甲痕這一面都沒檢查" in notes and "背面照片有 12% 被反光或閃膜擋住" in notes
    # 第 9 輪 Q-015：兩張照片、沒有掃光影片也不算檢查過壓痕（以前這一行斷言的是相反的）
    notes = "\n".join(judge({"back": face(shots=2, sweep=None)})["verdict"]["notes"])
    assert "背面拍了兩張照片、沒有掃光影片：兩張的光線有沒有不同沒有量，壓痕、指甲痕不算檢查過，要加拍一段掃光影片" in notes and "單張照片看不到" not in notes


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
    assert "沒有掃光影片" in "\n".join(r["verdict"]["notes"])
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
    code, out = call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": "corner:TL", "value": "<b>"})   # 第 7e 輪：角的值不對講角的那一句
    assert code == 400 and "角只能標「有白邊」或「沒有」" in json.dumps(out, ensure_ascii=False)
    with pytest.raises(ValueError, match="角只能標"):
        scan.label(sid, "back", "corner:BR", "print")


def test_label_print_is_accepted_saved_and_cleared(server, done):
    # 第 7c 輪：第三種標記「印刷瑕疵（出廠就有）」；再按一次同一個（網頁送 None）就取消，和另外兩種一樣
    # 第 7c 輪審查：角上的磨白不能標（見下一個測試），這裡在結果裡加一個切邊上的白點來標，測完拿掉
    sid, r = done
    cid = "edge-bottom-dot"
    store.update(sid, lambda x: x["faces"]["back"]["candidates"].append(dict(DOT(cid), y_mm=87.8)))
    code, out = call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": cid, "value": "print"})
    assert code == 200 and store.load(sid)["labels"]["back"] == {cid: "print"}
    v = out["result"]["verdict"]
    assert cid not in [b["id"] for b in v["blockers"] + v["weak"] + v["stains"]] and [p["id"] for p in v["prints"]] == [cid]
    assert cid not in [d["id"] for d in v["decisive"]] and v["print"]["n"] == 1
    code, out = call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": cid, "value": None})
    assert code == 200 and store.load(sid)["labels"]["back"] == {} and not out["result"]["verdict"]["prints"]
    assert call(server, "/api/scan/%s/label" % sid, {"face": "back", "id": cid, "value": "printed"})[0] == 400
    with pytest.raises(ValueError):
        scan.label(sid, "back", cid, "maybe")

    def drop(x):
        x["faces"]["back"]["candidates"] = [c for c in x["faces"]["back"]["candidates"] if c["id"] != cid]
        scan.rejudge(x)
    store.update(sid, drop)


def test_label_print_is_refused_on_corner_whitening_and_dents(server, done):
    # 第 7c 輪審查：角上的磨白是磨損，壓痕不是印刷：回 400、不存；「是傷」「不是」照樣可以按
    sid, r = done
    corner = next((f, c) for f in ("back", "front") for c in r["faces"][f]["candidates"] if c.get("zone") == "corner" and c.get("kind") == "whitening")
    f, c = corner
    code, out = call(server, "/api/scan/%s/label" % sid, {"face": f, "id": c["id"], "value": "print"})
    assert code == 400 and "印刷瑕疵" in out["error"] and not (store.load(sid).get("labels") or {}).get(f)
    assert call(server, "/api/scan/%s/label" % sid, {"face": f, "id": c["id"], "value": "damage"})[0] == 200
    assert call(server, "/api/scan/%s/label" % sid, {"face": f, "id": c["id"], "value": None})[0] == 200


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
    # 這一筆放進卡片（還沒歸位還是已經在卡片裡，看這個模組前面的測試跑了沒有：這裡固定放進一張新卡）。
    # 第 6b 輪：放進卡片的掃描，單筆的 /grade 寫到卡片上（實際分數只有一個來源），這一筆自己不存（還沒歸位的照舊：test_cards）
    card_id = call(server, "/api/scan/%s/assign" % sid, {"new": True})[1]["card"]["id"]
    code, out = call(server, "/api/scan/%s/grade" % sid, {"psa": 9, "company": "PSA", "cert": "12345678"})
    assert code == 200 and out["card_id"] == card_id and out["card"]["psa"]["grade"] == 9 and out["card"]["psa"]["cert"] == "12345678"
    assert call(server, "/api/scan/%s/grade" % sid, {"psa": 11, "company": "PSA", "cert": ""})[0] == 400
    assert call(server, "/api/scan/%s/grade" % sid, {"psa": 9, "company": "PSA", "cert": "../x"})[0] == 400
    row = next(s for s in call(server, "/api/history")[1]["scans"] if s["id"] == sid)
    assert row["grade"] == {} and row["headline"] and row["thumb"] == "back"
    keys = ("text", "low", "high", "grade", "worst", "worst_text", "ceiling")      # 第 5b 輪：新的預測欄位（最低那一行）也要帶；第 7e 輪：上限（ceiling）也帶
    assert row["predicted"] == {k: r["verdict"]["predicted"].get(k) for k in keys}   # 紀錄頁也看得到預測分數
    assert call(server, "/api/scan/%s/img/back_thumb.jpg" % sid, raw=True)[0] == 200
    code, body = call(server, "/api/export.csv", raw=True)
    rows = list(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
    mine = next(x for x in rows if x["scan_id"] == sid)
    assert mine["real_grade"] == "9" and mine["real_source"] == "typed" and mine["psa_actual"] == ""
    assert float(mine["back_corner_TL_score"]) > grade.BLOCK_SCORE and mine["front_left_pct"] == ""
    # 這筆只拍了背面：第 5b 輪起沒拍的面 = 不給數字，CSV 是空的。兩面都拍、有數字的那筆另外存一筆來看
    assert r["verdict"]["predicted"]["low"] is None and mine["predicted_low"] == "" and mine["predicted_worst"] == ""
    sid2 = store.new_id()
    r2 = judge({"front": face(), "back": face([nick()])})
    r2 = dict(r2, id=sid2, created=sid2, status="done")
    store.save(sid2, dict(r2, features=grade.features(r2)))
    row2 = next(s for s in call(server, "/api/history")[1]["scans"] if s["id"] == sid2)
    assert row2["predicted"] == {k: r2["verdict"]["predicted"][k] for k in keys} and row2["predicted"]["text"] == "8–9"
    rows = list(csv.DictReader(io.StringIO(call(server, "/api/export.csv", raw=True)[1].decode("utf-8-sig"))))
    mine2 = next(x for x in rows if x["scan_id"] == sid2)
    assert (mine2["predicted_low"], mine2["predicted_high"], mine2["predicted_worst"], mine2["predicted_grade"]) == ("8", "9", "8", "")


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


def test_compare_does_not_mix_relief_versions(monkeypatch):
    """第 7f 輪：掃光證據圖的刻度第 7e 輪改過（quality.relief_version；沒有 = 以前的版本）。兩次的版本不一樣時，壓痕不拿兩邊的數字直接比
    （不會因此說「不見了」「新出現」），並講明是哪一筆舊；版本一樣照比。"""
    side = fake_compare(monkeypatch, {})
    monkeypatch.setattr(scan, "_cmp_face", lambda sid, d, f: {"photo": 1, "flat": 1, "relief": 1})
    seen = []
    monkeypatch.setattr(scan, "_cmp_judge", lambda c, src, dst, k: seen.append(sorted(src)) or {
        "own": [], "seen": [], "gone": [], "vague": False, "light": False, "blind": False, "nums": {}})
    nail = lambda cid: dict(cand(cid, 33.0, 1.5, 6.0, zone="border", where="top", kind="pressure mark / dent", w_mm=3.0, h_mm=0.6), source="sweep")
    def with_version(d, v):
        d["sweep"] = {"ok": True, "quality": {"relief_version": v} if v else {}}
        return d
    out = scan._cmp_one("a", with_version(side([nail("old")]), None), "b", with_version(side([nail("new")]), "7e"), "back", True)[0]
    assert seen and all("relief" not in s for s in seen)
    assert any(n.startswith("掃光看到的壓痕現在比不了：上次那一筆是舊版算的，掃光的量法後來改過") for n in out["notes"]), out["notes"]
    seen.clear()
    out = scan._cmp_one("a", with_version(side([nail("old")]), "7e"), "b", with_version(side([nail("new")]), "7e"), "back", True)[0]
    assert seen and all("relief" in s for s in seen) and not any("量法後來改過" in n for n in out["notes"])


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
    def checked(r):                                                              # 沒有照片的空掃描本來是照片不足（不自動比）：當成檢查過
        r["verdict"] = {"state": "check"}
        return r
    monkeypatch.setattr(scan, "rejudge", checked)
    r = scan.run(sid)
    assert calls == ["earlier"] and r["labels"] == {"back": {}}
    def broken(s, o):
        raise RuntimeError("x")
    monkeypatch.setattr(scan, "compare", broken)
    r = scan.run(sid)                                                            # 比不了：這次的結果照樣存，原因寫在 compare.error
    assert r["status"] == "done" and r["compare"]["with"] == "earlier" and "出錯" in r["compare"]["error"]


# ---------------------------------------------------------------- 第 5 輪：照片糊了、沒看清楚的角放在最前面、預測分數、滿版卡

def blurry(f, mm=0.23):
    """照片糊了的那一面（scan._blurry_face 的樣子）：沒有候選，四個角、四邊都沒檢查。"""
    skip = {"judged_fraction": 0.0, "outer_unjudged_fraction": 1.0, "whitened_mm": None, "skip": "blur"}
    z = {"corners": {c: dict(skip) for c in grade.CORNERS}, "edges": {s: dict(skip) for s in grade.SIDES}}
    return dict(f, candidates=[], zones=z, damage_checked=False, damage_skip=scan.DAMAGE_SKIP_BLUR, glare_percent=None,
                quality={"confidence": "低", "confidence_reasons": ["照片糊了"], "warn": [], "blurry": True, "metrics": {"print_edge_mm": mm}})


def test_blurry_face_is_not_an_examination():
    f = blurry(face())
    assert {u["why"] for u in grade.unchecked(f)} == {"blur"} and len(grade.unchecked(f)) == 8
    v = judge({"front": face(), "back": f})["verdict"]
    assert unfinished(v) and "照片糊了" in v["headline"]           # 不能是「看不到阻礙」
    assert v["reasons"][0]["kind"] == "unchecked" and "背面照片糊了" in v["reasons"][0]["text"] and "4 個角" in v["reasons"][0]["text"]
    assert "背面照片糊了" in v["reason"]
    # 另一面有要確認的候選：還是「照片不足」，第一個原因是糊了的那一面
    other = face([dict(cand("nail", 30.0, 1.0, 5.0, zone="border", where="top", kind="pressure mark / line"))])
    v = judge({"front": other, "back": f})["verdict"]
    assert unfinished(v) and "照片糊了" in v["reasons"][0]["text"]
    assert any(r["kind"] == "damage" for r in v["reasons"])                       # 另一面的候選照樣列出來
    # 另一面有確定的證據：上不了 10，但標題也要講背面沒看清楚
    worn = face([cand("c", 1.0, 1.0, 9.0)])
    v = judge({"front": worn, "back": f})["verdict"]
    assert v["state"] == "no10" and "背面照片糊了" in v["headline"]
    # 置中在門檻邊緣（APP 的情況）也不能蓋過「照片糊了」
    v = judge({"front": blurry(face(centering=cen(top=55.2, sigma=0.4))), "back": blurry(face())})["verdict"]
    assert unfinished(v) and v["reasons"][0]["text"].startswith("正面照片糊了")


def test_two_or_more_unseen_corners_lead_the_verdict():
    glare = {"TL": zone(judged=0.0), "TR": zone(judged=0.1)}
    v = judge({"front": face(), "back": face([cand("c", 62.0, 87.0, 9.0, where="BR")], zones=glare)})["verdict"]
    assert v["state"] == "no10"
    assert "背面左上角、右上角這 2 個角沒看清楚（反光）：看放大圖自己判斷" in v["headline"]     # 標題就講，不只在註記裡
    v = judge({"front": face(), "back": face([cand("w", 30.0, 40.0, 2.4, zone="surface", where="surface", kind="scratch")],
                                              zones=dict(glare, BR=zone(judged=0.0), BL=zone(outer=0.9)))})["verdict"]
    assert unfinished(v) and v["reasons"][0]["text"].startswith("背面 4 個角都沒看清楚（反光、最外圈和背景分不開）")
    # 只有一個角沒看清楚：照舊寫在後面
    v = judge({"front": face(), "back": face([cand("c", 62.0, 87.0, 9.0, where="BR")], zones={"TL": zone(judged=0.0)})})["verdict"]
    assert "沒看清楚" not in v["headline"]


def test_predicted_grade_is_the_lower_cap_with_a_range():
    clean = judge({"front": face(), "back": face()})["verdict"]["predicted"]
    assert (clean["grade"], clean["low"], clean["high"], clean["text"]) == (10, 10, 10, "10") and clean["calibrated"] is False
    assert any("校正" in b for b in clean["basis"])
    # 置中：正面上下 58/42 → PSA 9（超出量測誤差）
    p = judge({"front": face(centering=cen(top=58.0)), "back": face()})["verdict"]["predicted"]
    assert (p["grade"], p["text"]) == (9, "9") and any("rules/centering.yaml" in b for b in p["basis"])
    # 置中在門檻邊緣：9–10
    p = judge({"front": face(centering=cen(top=55.2, sigma=0.4)), "back": face()})["verdict"]["predicted"]
    assert (p["grade"], p["low"], p["high"], p["text"]) == (None, 9, 10, "9–10")   # 第 5b 輪：單一的分數只在 low == high 時給
    assert any("沒有單一的分數" in b and "門檻邊緣" in b for b in p["basis"])
    # 一個角確定磨白、另外兩個實體角沒看清楚 → 章上是 8；「那兩個角也磨白」= 7 只放在「最低」那一行（第 5b 輪）
    p = judge({"front": face(), "back": face([cand("c", 62.0, 87.0, 9.0, where="BR")],
                                             zones={"TL": zone(judged=0.0), "TR": zone(judged=0.0)})})["verdict"]["predicted"]
    # 第 7e 輪 C-1：那兩個角沒有人判過，章只說最多 8，不說最低幾分；你按了「沒有」，章才確定是 8
    assert (p["grade"], p["high"], p["text"], p["worst_text"]) == (None, 8, "最多 8", None) and p["ceiling"]
    assert not any(b.startswith("疑似的也算進去") for b in p["basis"]) and any(b.startswith("背面的左上角、右上角沒有判到") for b in p["basis"])
    p = judge({"front": face(), "back": face([cand("c", 62.0, 87.0, 9.0, where="BR")], zones={"TL": zone(judged=0.0), "TR": zone(judged=0.0)})},
              {"back": {"corner:TL": "not", "corner:TR": "not"}})["verdict"]["predicted"]
    assert (p["grade"], p["low"], p["high"], p["text"], p["worst"], p["ceiling"]) == (8, 8, 8, "8", 8, None)


def test_predicted_grade_for_four_worn_corners_and_unconfirmed_dents():
    # OLD 的樣子：背面四個角確定磨白（卡主確認）＋兩處只有掃光看到的指甲壓痕、一段切邊白邊還沒確認 → 7；
    # 壓痕和切邊如果是真的，四個角已經在 7 的邊緣（PSA 寫「有些角」），再加兩種問題 → 下限 6（推論，寫在依據裡）
    corners = [cand("c" + w, x, y, 9.0, where=w) for w, x, y in (("TL", 1, 1), ("TR", 62, 1), ("BR", 62, 87), ("BL", 1, 87))]
    dents = [dict(cand("n%d" % i, x, 1.1, 8.0, zone="border", where="top", kind="pressure mark / dent"), source="sweep") for i, x in ((1, 29.4), (2, 35.0))]
    edge = cand("e", 57.5, 87.9, 6.1, zone="edge", where="bottom")
    v = judge({"front": face(centering=cen(top=53.7, sigma=0.5)), "back": face(corners + dents + [edge])})["verdict"]
    p = v["predicted"]
    assert v["state"] == "no10" and v["psa_condition"]["cap"] == 6                # 第 5b 輪：四個角確定磨白 = 6（推論）
    assert (p["grade"], p["low"], p["high"], p["text"], p["worst"]) == (6, 6, 6, "6", 5)   # 疑似的只進「最低」那一行
    assert any("推論" in b for b in p["basis"]) and any("還沒確認的 3 處" in b for b in p["basis"])
    assert any("gradingstandards" in b for b in p["basis"])                       # 卡況的每一句都對得到 PSA 原頁
    # 你按了「不是」：下限不再算它們
    p = judge({"front": face(), "back": face(corners + dents + [edge])}, {"back": {"n1": "not", "n2": "not", "e": "not"}})["verdict"]["predicted"]
    assert p["text"] == "6" and p["worst"] == 6 and p["worst_text"] is None


def test_predicted_grade_is_null_when_nothing_was_examined():
    v = judge({"front": blurry(face()), "back": blurry(face())})["verdict"]
    p = v["predicted"]
    assert p["grade"] is None and p["text"] == "看不出來" and any("照片糊了" in b for b in p["basis"])
    p = judge({"front": {"ok": False, "error": "找不到卡片", "candidates": []}})["verdict"]["predicted"]
    assert p["grade"] is None
    # 一面糊了、另一面清楚：判定是「照片不足」，推出來的分數沒有根據 → 不給數字
    v = judge({"front": face(), "back": blurry(face())})["verdict"]
    p = v["predicted"]
    assert unfinished(v) and (p["grade"], p["low"], p["high"], p["text"]) == (None, None, None, "看不出來")
    assert any("照片不足" in b and "背面照片糊了" in b for b in p["basis"])


def test_full_art_front_is_not_a_measurement():
    # 正面找不到印刷框。centering 不管是 ok=False、還是 ok 卻給 0.0，都不能當成量到的比例。
    # 第 5b 輪：damage 沒有判成滿版卡（full_art）的那一面，照舊是「置中量不到」、下限放到最低；判成滿版卡的見 test_full_art_front_is_judged_from_the_back_only
    for c in ({"ok": False, "reason": "上邊找不到印刷框：……（可能是滿版卡，或邊框和圖案顏色太接近）", "sides": {}},
              dict(cen(), lr=0.0, tb=0.0, worst=0.0, best=0.0)):
        assert not grade.measured(c)
        r = judge({"front": face([cand("e", 30.0, 87.9, 4.0, zone="edge", where="bottom")], centering=c),
                   "back": face([cand("c", 1.0, 87.0, 9.0, where="BL")])})
        v = r["verdict"]
        assert r["caps"]["measured"] == ["back"] and r["caps"]["assumed"] == ["front"]
        text = "\n".join([x["text"] for x in v["reasons"]] + v["notes"])
        assert "正面的置中量不到" in text and "置中只看背面" in text
        assert any(x["kind"] == "unchecked" and "置中量不到" in x["text"] for x in v["reasons"])   # 原因裡就看得到，不只在註記
        p = v["predicted"]
        # 正面置中量不到：沒有單一的分數；上限照背面的角（8），下限放到最低（置中可能到任何分數）
        assert (p["grade"], p["low"], p["high"], p["text"]) == (None, 5, 8, "≤5–8")
        assert any("下限放到最低" in b and "正面的置中量不到" in b for b in p["basis"])
        assert not any("左右 0.0" in b or "上下 0.0" in b for b in p["basis"])


def test_blurry_face_skips_damage_in_the_pipeline(tmp_path, monkeypatch):
    # 照片糊了：不跑傷痕、參考比對、掃光；四個角都寫「沒檢查」，候選是空的
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    (store.path(sid) / "upload").mkdir(exist_ok=True)
    photo = store.path(sid) / "upload" / "back.jpg"
    photo.write_bytes(jpeg(synthetic_back()))
    real = scan.quality.check
    monkeypatch.setattr(scan.quality, "check", lambda rgb, loc: dict(real(rgb, loc), blurry=True))
    monkeypatch.setattr(scan.damage, "detect", lambda *a, **k: pytest.fail("照片糊了還在找傷痕"))
    for sub in ("img", "crop"):
        (store.path(sid) / sub).mkdir(exist_ok=True)
    d = scan.analyse_face(photo, "back", None, store.path(sid))
    assert d["ok"] and d["damage_checked"] is False and d["candidates"] == [] and d["damage_skip"] == "沒有檢查：照片糊了，請重拍"
    assert d["centering"]["ok"]                                                     # 置中照量
    assert all(st["judged_fraction"] == 0.0 for st in d["zones"]["corners"].values())
    assert [u["why"] for u in grade.unchecked(d)] == ["blur"] * 8


# ---------------------------------------------------------------- 活的卡片：relight 包、只露出卡片的小圖、送評前要注意的事

def test_relight_routes_serve_only_a_finished_pack(server, done):
    sid, r = done
    base = "/api/scan/%s/relight/back/" % sid
    assert call(server, base + "manifest.json")[0] == 404          # 沒有掃光影片：沒有包，也不會排隊去做
    d = scan.relight_dir(sid, "back")
    d.mkdir(parents=True)
    try:
        (d / "manifest.json").write_text(json.dumps({"usable": True, "frames": [{"file": "00.jpg"}]}))
        (d / "00.jpg").write_bytes(jpeg(np.full((8, 8, 3), 90, np.uint8)))
        code, man = call(server, base + "manifest.json")
        assert code == 200 and man["usable"] and man["frames"][0]["file"] == "00.jpg"
        code, body = call(server, base + "00.jpg", raw=True)
        assert code == 200 and body[:2] == b"\xff\xd8"
        for name in ("0.jpg", "000.jpg"):                                    # 檔案在，網址也不認（擋的是網址規則，不是因為檔案不存在）
            (d / name).write_bytes(jpeg(np.full((8, 8, 3), 90, np.uint8)))
        for bad in ("0.jpg", "000.jpg", "..%2Fmanifest.json", "manifest.jpg"):   # 畫面只認兩位數字
            assert call(server, base + bad)[0] == 404, bad
        assert call(server, "/api/scan/%s/relight/side/00.jpg" % sid)[0] == 404
    finally:
        import shutil
        shutil.rmtree(d.parent, ignore_errors=True)


def keep_out_band(img, outline, ppm, x0, y0):
    """img 的 (0,0) 在卡片座標 (x0 − 1, y0 − 1) mm。離輪廓 0.6–1.0 mm 外面的像素要是 128 灰（KEEP_OUT_MM = 0.3，
    再留 JPEG 在黑灰交界糊開的 2–3 個像素；合成照片的背景是 15 左右的黑，漏出來會差 100 以上）；輪廓內 0.1–0.25 mm 不能被塗灰。"""
    pts = ((np.asarray(outline, float) + 1.0 - np.array([x0, y0])) * ppm).astype(np.float32).reshape(-1, 1, 2)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h:2, 0:w:2]
    dist = np.array([cv2.pointPolygonTest(pts, (float(x), float(y)), True) for x, y in zip(xx.ravel(), yy.ravel())]) / ppm
    v = img[yy.ravel(), xx.ravel()].astype(int)
    outside = (dist < -0.6) & (dist > -1.0)
    inside = (dist > 0.1) & (dist < 0.25)
    assert outside.sum() > 20 and inside.sum() > 20
    assert np.abs(v[outside] - 128).max() <= 25, "輪廓外 0.6 mm 以外有沒塗灰的像素"
    assert (np.abs(v[inside] - 128).max(1) > 25).mean() > 0.9, "輪廓內被塗灰了"


def test_still_and_corner_show_only_the_card(server, done):
    sid, r = done
    out = r["faces"]["back"]["outline"]
    code, body = call(server, "/api/scan/%s/img/back_still.jpg" % sid, raw=True)
    im = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert code == 200 and im.shape[:2] == (1081, 781)                # 12 px/mm，65 × 90 mm
    pts = np.array(out, float)
    assert pts[:, 0].min() > -0.5 and pts[:, 1].min() > -0.5          # 外緣是卡片座標（mm），圖多留 1 mm：圖的四個角落一定在卡片外 0.3 mm 以上
    for y, x in ((2, 2), (2, 778), (1078, 2), (1078, 778)):           # 卡片外面全部是同一個灰
        assert np.abs(im[y, x].astype(int) - im[2, 2].astype(int)).max() <= 6
    keep_out_band(im, out, 12.0, 0.0, 0.0)                            # 輪廓外 0.3 mm 以外塗灰：量真的距離，不只看圖的四個角落
    code, body = call(server, "/api/scan/%s/img/back_corner_TL.jpg" % sid, raw=True)
    c = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    keep_out_band(c, out, c.shape[1] / 10.0, 0.0, 0.0)
    assert code == 200 and c.shape[0] == c.shape[1] and abs(c.shape[0] - 10 * PPM) <= 3   # 原圖切 10 × 10 mm（真的照片 30 px/mm → 300 px）
    assert np.abs(c[1, 1].astype(int) - im[2, 2].astype(int)).max() <= 6
    assert call(server, "/api/scan/%s/img/back_corner_XX.jpg" % sid)[0] == 404
    assert call(server, "/api/scan/%s/img/front_still.jpg" % sid)[0] == 404   # 沒拍正面


def test_result_carries_what_to_do_before_sending(server, done):
    sid, _ = done
    r = call(server, "/api/scan/" + sid)[1]["result"]
    items = r["care"]["summary"]
    assert items and all("status" in c for c in items)
    for c in items:                                                   # 只有不碰卡面的事情才有步驟和連結
        if c["status"] != "ok":
            assert not c.get("do") and not c.get("tools"), c


def test_relight_never_writes_into_the_upload(tmp_path, monkeypatch):
    from tcg_grader import relight
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = "20261219-000000-abcd"
    (tmp_path / sid / "upload").mkdir(parents=True)
    for bad in (tmp_path / sid / "upload", tmp_path / sid, tmp_path / sid / "relight", tmp_path / sid / "img" / "back"):
        with pytest.raises(ValueError):
            relight._safe_out(bad)
    assert relight._safe_out(tmp_path / sid / "relight" / "back") == (tmp_path / sid / "relight" / "back").resolve()
    # 做不出來的時候：留一個 usable = false、寫明原因的 manifest，upload/ 一個檔都沒多
    monkeypatch.setattr(scan, "has_sweep_video", lambda s, f: True)
    monkeypatch.setattr(relight, "_scan_inputs", lambda s, f: None)
    man = scan.build_relight(sid, "back")
    assert man["usable"] is False and "卡片" in man["why_unusable"]
    assert json.loads((tmp_path / sid / "relight" / "back" / "manifest.json").read_text())["usable"] is False
    assert list((tmp_path / sid / "upload").iterdir()) == []
    assert not (tmp_path / sid / "relight" / ".tmp-back").exists()


# ---------------------------------------------------------------- 第 5 輪修正：沒量到的東西不能變成一個確定的分數

def test_predicted_grade_never_comes_from_what_was_not_measured():
    nocen = {"ok": False, "reason": "找不到印刷框", "sides": {}}
    # 兩面置中都量不到：照片不足，不給數字（以前是 PSA 10）
    v = judge({"front": face(centering=nocen), "back": face(centering=nocen)})["verdict"]
    assert v["state"] == "insufficient" and v["predicted"]["low"] is None and v["predicted"]["text"] == "看不出來"
    # 只拍一面、乾淨：沒拍的那一面置中、四個角、壓痕都不知道。第 5b 輪起（規格：沒拍的面 = 不給數字）不給數字，以前是 ≤5–10；
    # 第 8 輪 Q-002：章也和拍了卻判不了的那一面一樣是「照片不足」（以前是「看不到阻礙」），原因第一句講沒拍的那一面
    for shot, other in (("front", "背面"), ("back", "正面")):
        v = judge({shot: face()})["verdict"]
        p = v["predicted"]
        assert v["state"] == "insufficient" and p["grade"] is None and (p["low"], p["high"], p["text"]) == (None, None, "看不出來"), shot
        assert v["reasons"][0]["text"] == "%s還沒拍：那一面的置中、角、切邊、表面都沒檢查，拍%s再判" % (other, other)
        assert any(other + "還沒拍" in b for b in p["basis"])


def test_confirmed_stain_gives_no_single_grade():
    s = cand("s", 30, 40, 6.0, cls="stain", zone="surface", where="surface", kind="dark mark")
    v = judge({"front": face(), "back": face([s])}, {"back": {"s": "damage"}})["verdict"]
    p = v["predicted"]
    assert v["state"] == "no10" and (p["grade"], p["low"], p["high"], p["text"]) == (None, 5, 9, "≤5–9")
    assert any("PSA 10 要沒有任何污漬" in b for b in p["basis"])                    # 9 對得到 PSA 文字：10 不能有污漬
    assert not any("先寫 9" in b or "不是預測分數" in b for b in p["basis"])


def test_no_sweep_video_says_dents_were_not_checked():
    # OLD 只有照片（沒有掃光影片）：兩處真的指甲痕看不到。第一屏的原因要寫壓痕沒檢查，下限也要放寬
    corners = [cand("c" + w, x, y, 9.0, where=w) for w, x, y in (("TL", 1, 1), ("TR", 62, 1), ("BR", 62, 87), ("BL", 1, 87))]
    video = dict(face(corners, shots=1), sweep={"ok": True})
    still = face(corners, shots=1, sweep=None)
    with_v = judge({"front": dict(face(shots=1), sweep={"ok": True}), "back": video})["verdict"]
    no_v = judge({"front": dict(face(shots=1), sweep={"ok": True}), "back": still})["verdict"]
    assert not any("沒有掃光影片" in x["text"] for x in with_v["reasons"])
    item = next(x for x in no_v["reasons"] if "沒有掃光影片" in x["text"])
    assert item["kind"] == "unchecked" and item["face"] == "back" and "壓痕、指甲痕這一面都沒檢查" in item["text"]
    assert any(n["kind"] == "unchecked" and "沒有掃光影片" in n["text"] for n in no_v["note_items"])   # 「沒檢查」清單裡也有
    assert with_v["predicted"]["text"] == "6" and with_v["predicted"]["grade"] == 6        # 第 5b 輪：四個角 = 6
    assert no_v["predicted"]["low"] == with_v["predicted"]["low"]                          # 沒檢查的壓痕不拉低章上的範圍……
    assert no_v["predicted"]["worst"] < with_v["predicted"]["worst"] and no_v["predicted"]["worst_text"]   # ……只放進「最低」那一行
    assert any("壓痕沒檢查" in b for b in no_v["predicted"]["basis"])
    # 乾淨的單張照片：章照舊是「看不到阻礙」，原因裡寫壓痕沒檢查
    v = judge({"front": face(sweep=None), "back": face(sweep=None)})["verdict"]
    assert v["state"] == "clear" and any("沒有掃光影片" in x["text"] for x in v["reasons"])


def test_decisive_list_matches_the_headline():
    corners = [cand("c" + w, x, y, 9.0, where=w) for w, x, y in (("TL", 1, 1), ("TR", 62, 1))]
    weak = cand("w", 1.0, 87.0, 2.4, where="BL")
    v = judge({"front": face(), "back": face(corners + [weak])})["verdict"]
    assert {(d["face"], d["id"], d["why"]) for d in v["decisive"]} == {("back", "cTL", "corner"), ("back", "cTR", "corner")}
    assert "照片上看得很清楚" in v["headline"]


def test_compare_skips_a_blurred_face(tmp_path, monkeypatch):
    # 照片糊了的那一面傷痕沒有檢查：量不到不代表不見了，不能拿來比
    monkeypatch.setattr(store, "ROOT", tmp_path)
    ids = ["20260101-000001-aaaa", "20260101-000002-aaaa"]
    for i, sid in enumerate(ids):
        (tmp_path / sid / "crop").mkdir(parents=True)
        back = face([cand("c1", 1.0, 1.0, 9.0)])
        faces = {"front": face(), "back": blurry(back) if i == 1 else back}
        store.save(sid, dict(judge(faces), id=sid, created=sid, card={"number": "XY04"}))
    seen = []
    monkeypatch.setattr(scan, "_cmp_one", lambda o, od, n, nd, f, same: (seen.append(f), ({"items": [], "counts": {}}, {}))[1])
    r = scan.compare(ids[1], ids[0])
    assert seen == ["front"] and set(r["compare"]["faces"]) == {"front"}


def test_rescan_throws_away_the_old_light_pack(tmp_path, monkeypatch):
    # 影片畫面是照上一次的候選做的：重算時要丟掉（算完在背景重做）
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    (store.path(sid) / "upload").mkdir(exist_ok=True)
    pack = store.path(sid) / "relight" / "back"
    pack.mkdir(parents=True)
    (pack / "manifest.json").write_text("{}")
    scan.run(sid)
    assert not (store.path(sid) / "relight").exists()


def test_relight_gives_way_to_a_waiting_scan(tmp_path, monkeypatch):
    # 影片畫面做到一半，有掃描在排隊：停下來讓路（HEAVY 放掉），之後重排這一面，不是等整面做完
    import phone_server as ps
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    monkeypatch.setattr(ps, "_wants_relight", lambda s, f: f == "back")
    calls, released = [], threading.Event()
    def build(s, f, stop=None):
        calls.append((s, f))
        if len(calls) == 1:
            ps.JOBS["waiting"] = {"state": "queued"}          # 一筆新的掃描進來了
            assert stop()
            raise ps.relight.Interrupted()
        released.set()
    monkeypatch.setattr(ps.scan, "build_relight", build)
    monkeypatch.setattr(ps, "_relight_thread", [])
    try:
        ps.relight_later(sid)
        for _ in range(50):
            if ps.RELIGHT.get((sid, "back")) == "queued" and len(calls) == 1:
                break
            time.sleep(0.05)
        assert ps.RELIGHT.get((sid, "back")) == "queued"      # 讓路以後重新排隊
        assert ps.HEAVY.acquire(timeout=1)                    # HEAVY 已經放掉：掃描拿得到
        ps.HEAVY.release()
        ps.JOBS.pop("waiting")
        assert released.wait(5) and calls == [(sid, "back"), (sid, "back")]
    finally:
        ps.JOBS.pop("waiting", None)


def test_relight_is_not_built_for_a_blurred_face(tmp_path, monkeypatch):
    import phone_server as ps
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    store.save(sid, judge({"front": face(), "back": blurry(face())}))
    monkeypatch.setattr(ps.scan, "has_sweep_video", lambda s, f: True)
    assert ps._wants_relight(sid, "front") and not ps._wants_relight(sid, "back")


def test_unmeasured_front_centering_is_said_once():
    # UMB2：正面置中量不到、沒有別的問題 → 照片不足；原因裡「正面的置中量不到」只講一次
    nocen = {"ok": False, "reason": "上邊找不到印刷框", "sides": {}}
    v = judge({"front": face(centering=nocen), "back": face()})["verdict"]
    assert unfinished(v)
    assert sum("正面的置中量不到" in r["text"] for r in v["reasons"]) == 1


# ---------------------------------------------------------------- 第 5b 輪：切邊上的小缺口、嚴重程度、新的預測分數格式、滿版卡

def nick(cid="nick", face_x=4.0, y=87.9, score=6.47, size=0.62, **more):
    """Umbreon 背面左下角那一點的樣子：切邊上的小缺口（damage 判成 edge nick），長 0.62 mm。"""
    return cand(cid, face_x, y, score, zone="corner", where="BL", kind="edge nick", size_mm=size, rim_speck=True,
                depth_mm=[-0.144, 0.396], w_mm=0.6, h_mm=0.5, **more)


def corners4(size=1.5, n=4):
    pos = (("TL", 1, 1), ("TR", 62, 1), ("BR", 62, 87), ("BL", 1, 87))[:n]
    return [cand("c" + w, x, y, 9.0, where=w, size_mm=size) for w, x, y in pos]


def test_a_nick_on_the_cut_edge_is_decisive_and_minor():
    v = judge({"front": face(), "back": face([nick()])})["verdict"]
    p = v["predicted"]
    assert v["state"] == "no10" and "背面左下角" in v["headline"] and "小缺口" in v["headline"]
    assert {(d["id"], d["why"]) for d in v["decisive"]} == {("nick", "nick")}
    assert (p["low"], p["high"], p["grade"], p["text"]) == (8, 9, None, "8–9")
    assert p["worst"] == 8 and p["worst_text"] is None                           # 沒有疑似的：不寫「最低」
    assert any("灰塵" in r["text"] for r in v["reasons"])                          # 誠實的一句：切邊上的灰塵看起來也一樣
    assert any("8–9" in b and "推論" in b for b in p["basis"])


def test_open_suspects_go_to_the_worst_line_not_the_stamp():
    dent = dict(cand("dent", 62.3, 26.0, 3.2, zone="edge", where="right", kind="pressure mark / dent"), source="sweep")
    p = judge({"front": face([dent]), "back": face([nick()])})["verdict"]["predicted"]
    assert (p["low"], p["high"], p["text"]) == (8, 9, "8–9")                    # 疑似的不拉低章上的範圍
    assert p["worst"] == 7 and "最低 7" in p["worst_text"] and "疑似" in p["worst_text"]


def test_severity_ladder_by_clearly_whitened_corners():
    rng = lambda n: (lambda p: (p["low"], p["high"], p["grade"], p["text"]))(judge({"front": face(), "back": face(corners4(n=n))})["verdict"]["predicted"])
    assert rng(1) == (8, 8, 8, "8") and rng(2) == (8, 8, 8, "8")                 # 1–2 個角：PSA 8 原文
    assert rng(3) == (7, 7, 7, "7")                                              # 3 個角：「有些角」（推論）
    assert rng(4) == (6, 6, 6, "6")                                              # 四個角：PSA 6「逐漸明顯的磨損」（推論）
    cond = grade.psa_condition([("back", c) for c in corners4()])
    assert cond["cap"] == 6 and any("推論" in b or "照文字推的" in b for b in cond["basis"])
    # 一個角、但不到 0.8 mm：小的，8–9；兩處小的就不是「只有一處」
    p = judge({"front": face(), "back": face(corners4(size=0.6, n=1))})["verdict"]["predicted"]
    assert p["text"] == "8–9"
    p = judge({"front": face(), "back": face(corners4(size=0.6, n=2))})["verdict"]["predicted"]
    assert p["text"] == "8"


def test_four_corners_with_open_suspects_keep_the_stamp():
    dents = [dict(cand("n%d" % i, x, 1.1, 8.0, zone="border", where="top", kind="pressure mark / dent"), source="sweep") for i, x in ((1, 29.4), (2, 35.0))]
    edge = cand("e", 57.5, 87.9, 6.1, zone="edge", where="bottom")
    v = judge({"front": face(centering=cen(top=53.7, sigma=0.5)), "back": face(corners4() + dents + [edge])})["verdict"]
    p = v["predicted"]
    assert (p["low"], p["high"], p["grade"], p["text"]) == (6, 6, 6, "6")
    assert p["worst"] == 5 and "最低 5" in p["worst_text"]


def test_unseen_corners_widen_only_the_worst_line():
    # 第 7e 輪 C-1：沒看清楚的角，你還沒按之前章只是上限（最多 8），不說最低；「那兩個角也磨白」的推論不寫出來
    p = judge({"front": face(), "back": face([cand("c", 62.0, 87.0, 9.0, where="BR")],
                                             zones={"TL": zone(judged=0.0), "TR": zone(judged=0.0)})})["verdict"]["predicted"]
    assert (p["high"], p["grade"], p["text"], p["worst_text"]) == (8, None, "最多 8", None)


def test_a_corner_too_weak_to_call_is_named():
    weak = cand("w", 0.1, 85.1, 2.42, where="BL")
    p = judge({"front": face(), "back": face(corners4(n=3) + [weak])})["verdict"]["predicted"]
    assert p["text"] == "6–7" and any("左下角" in b and "太淡" in b for b in p["basis"])   # 第 5c 輪：太淡的角把下限拉到 6（上限不變）


def test_a_stain_never_erases_the_range_from_decisive_damage():
    s = cand("s", 30, 40, 6.0, cls="stain", zone="surface", where="surface", kind="dark mark")
    p = judge({"front": face(), "back": face([s] + corners4(n=1))}, {"back": {"s": "damage"}})["verdict"]["predicted"]
    assert (p["low"], p["high"], p["text"]) == (8, 8, "8")


def test_full_art_front_is_judged_from_the_back_only():
    nocen = {"ok": False, "reason": "上邊找不到印刷框", "sides": {}}
    fa = dict(face(centering=nocen), full_art=True)
    v = judge({"front": fa, "back": face()})["verdict"]                          # 乾淨的滿版卡：不是「照片不足」，也不叫人重拍
    assert v["state"] != "insufficient" and "重拍" not in v["reason"]
    assert sum("滿版卡" in r["text"] for r in v["reasons"]) == 0 and sum("滿版卡" in n for n in v["notes"]) == 1   # 第 5c 輪：只在註記裡
    p = v["predicted"]
    # 第 5c 輪修正（規格 2）：滿版卡正面的邊和角程式還不會判 → 沒有單一的分數（第 5b 輪這裡是 low == 10 的單一 10）；
    # 第 8 輪 Q-002：四個角沒有人判過、上限 10 等於什麼都沒說 → 看不出來（以前是「最多 10」）
    assert (p["low"], p["high"], p["grade"], p["text"]) == (None, None, None, "看不出來") and any("滿版卡" in b for b in p["basis"])
    v = judge({"front": fa, "back": face([nick()])})["verdict"]                   # UMB1、UMB2：一樣的章
    assert v["state"] == "no10" and v["predicted"]["text"] == "最多 9"              # 第 7e 輪 C-1：滿版卡的四個角沒有人判過，只是上限
    v = judge({"front": fa, "back": face([nick()])}, FA_NOT)["verdict"]            # 四個角都按了「沒有」：只剩邊還不會判（和第 7e 輪之前一樣是 7–9）
    assert v["state"] == "no10" and v["predicted"]["text"] == "7–9"
    assert not any("下限放到最低" in b for b in v["predicted"]["basis"])
    # 有印刷框、卻量不到置中（不是滿版卡）：照舊是照片不足
    v = judge({"front": face(centering=nocen), "back": face()})["verdict"]
    assert unfinished(v)


def test_predicted_contract_fields():
    for faces in ({"front": face(), "back": face()}, {"front": blurry(face()), "back": blurry(face())}):
        p = judge(faces)["verdict"]["predicted"]
        assert {"low", "high", "grade", "text", "worst", "worst_text", "basis"} <= set(p)
    p = judge({"front": blurry(face()), "back": blurry(face())})["verdict"]["predicted"]
    assert (p["low"], p["high"], p["grade"], p["worst"], p["worst_text"]) == (None, None, None, None, None)
    f = grade.features(judge({"front": face(), "back": face([nick()])}))
    assert (f["predicted_low"], f["predicted_high"], f["predicted_worst"]) == (8, 9, 8)


def test_damage_count_is_in_sites_like_the_headline():
    # OLD：左上角有兩個候選（12.56、3.59），標題講「四個角」：第一屏的傷痕格子要和標題同一個單位（處），不是候選數
    extra = cand("cTL2", 0.0, 3.1, 3.59, where="TL", size_mm=0.68)
    dents = [dict(cand("n%d" % i, x, 1.1, 8.0, zone="border", where="top", kind="pressure mark / dent"), source="sweep") for i, x in ((1, 29.4), (2, 35.0))]
    v = judge({"front": face(), "back": face(corners4() + [extra] + dents)})["verdict"]
    assert len(v["blockers"]) == 7 and {k: v["sites"][k] for k in ("decisive", "open", "total")} == {"decisive": 4, "open": 2, "total": 6}
    assert "四個角" in v["headline"] and "另有 2 處" in v["headline"]
    v = judge({"front": blurry(face()), "back": blurry(face())})["verdict"]
    assert {k: v["sites"][k] for k in ("decisive", "open", "total")} == {"decisive": 0, "open": 0, "total": 0}


def test_page_shows_the_worst_line_and_unexamined_faces():
    # 前端（純文字檢查）：章下面的「最低」那一行、糊掉的面在分頁上寫「沒檢查」而不是 0、傷痕格子用「處」、影片畫面載好以後換成短的拖光提示
    js = (__import__("pathlib").Path(grade.__file__).parent / "web" / "app.js").read_text()
    assert "worst_text" in js and "sites" in js
    assert "damage_checked === false" in js and "'沒檢查'" in js
    assert "SHORT_TIP" in js and "LONG_TIP" in js
    assert "x.missing && r.faces[x.face].full_art" in js            # 滿版卡正面：置中格子照背面寫，不寫「量不到」


# ---------------------------------------------------------------- 第 5b 輪修正（兩位審查者找到的問題）

def test_minor_limit_is_pinned_on_both_sides():
    # rules/psa_condition.yaml minor.max_mm = 0.8：卡主確認的 Umbreon 小缺口 0.62 / 0.48 mm 在下面，最短的「明顯磨白」角 1.06 mm（OLD 右上）在上面
    stamp = lambda c: judge({"front": face(), "back": face([c])})["verdict"]["predicted"]["text"]
    assert stamp(nick(size=0.62)) == "8–9" and stamp(nick(size=0.48)) == "8–9"
    assert stamp(nick(size=0.75)) == "8–9"                                       # 0.8 以下：小的
    assert stamp(nick(size=0.80)) == "8"                                         # 剛好 0.8：已經不是「不到 0.8」
    assert stamp(cand("cTR", 62.0, 1.0, 9.0, where="TR", size_mm=1.06)) == "8"   # OLD 右上角的長度：明顯磨白，一個角 = 8
    # 切邊（不在角上）的小缺口：不到 0.8 是 8–9；第 5c 輪起 0.8 以上、不到 3 mm 的一處是 8（yaml 的 edge_single，推論），3 mm 以上照 edge_wear = 7
    # （第 5b 輪這裡是 7：0.8 這條線上從 8–9 跳到 7，兩級，在兩次拍攝的量測差 0.14 mm 以內）
    edge = lambda s: dict(nick(size=s), x_mm=62.9, y_mm=40.0, zone="edge", where="right")
    assert stamp(edge(0.75)) == "8–9" and stamp(edge(0.85)) == "8"
    assert stamp(edge(2.99)) == "8" and stamp(edge(3.0)) == "7"


def test_a_blurred_or_missing_face_gives_no_numbers():
    # 規格：一整面糊了或沒拍 = 不給數字。另一面有確定的證據時，章照舊是「上不了 PSA 10」（那是真的），但分數推不出來
    for faces in ({"front": blurry(face()), "back": face([nick()])},
                  {"front": blurry(face()), "back": face(corners4())},
                  {"back": face([nick()])}, {"front": face()}):
        v = judge(faces)["verdict"]
        p = v["predicted"]
        assert (p["low"], p["high"], p["grade"], p["worst"], p["worst_text"], p["text"]) == (None, None, None, None, None, "看不出來"), faces.keys()
        assert any("推不出" in b or "背面還沒拍" in b for b in p["basis"])   # 第 8 輪 Q-002：乾淨的正面、沒拍背面是照片不足，依據講沒拍的那一面
    v = judge({"front": blurry(face()), "back": face([nick()])})["verdict"]
    assert v["state"] == "no10" and any("正面照片糊了" in b for b in v["predicted"]["basis"])
    p = judge({"back": face([nick()])})["verdict"]["predicted"]
    assert any("正面沒有拍" in b for b in p["basis"])


def test_combined_low_never_moves_the_stamp():
    # 四個角確定磨白 + 一處確定的切邊小缺口：卡況上限 6（四個角 = 6，切邊 = 7）。沒有量測根據的「再低一分」只放在「最低」那一行
    v = judge({"front": face(), "back": face(corners4() + [dict(nick(), x_mm=62.9, y_mm=40.0, zone="edge", where="right", id="n2")])})["verdict"]
    p = v["predicted"]
    assert (p["low"], p["high"], p["grade"], p["text"]) == (6, 6, 6, "6")
    assert p["worst"] == 5 and "最低 5" in p["worst_text"]


# ---------------------------------------------------------------- 第 5c 輪：滿版卡、處數、太淡的第四個角、切邊小缺口的懸崖

NOCEN = {"ok": False, "reason": "上邊找不到印刷框", "sides": {}}


def full_art(cands=(), blocked=("TL", "TR", "BR", "BL", "top", "right", "bottom", "left"), glare=30.0):
    """滿版閃卡的正面：置中量不到、damage 判成滿版卡；blocked 這幾個角／邊被閃膜擋住（judged_fraction 0）。"""
    return dict(face(cands, centering=NOCEN, glare=glare, zones={n: zone(judged=0.0) for n in blocked}), full_art=True)


def test_full_art_line_is_never_the_lead_or_a_reason():
    # 規格 2(a)：滿版卡那一句只是說明（程式還不支援），不能變成標題的第一句或「要先確認」的原因；只放在註記裡
    s = cand("s", 30, 40, 6.0, cls="stain", zone="surface", where="surface", kind="dark mark")
    v = judge({"front": full_art([s], blocked=()), "back": face()})["verdict"]
    assert "滿版卡" not in v["headline"] and not any("滿版卡" in r["text"] for r in v["reasons"]), v["headline"]
    assert sum("滿版卡" in n for n in v["notes"]) == 1
    v = judge({"front": full_art(blocked=()), "back": face()})["verdict"]               # 只有滿版卡這件事：章照其他證據（乾淨 = 看不到阻礙）
    assert v["state"] == "clear" and v["headline"].endswith("（滿版卡的邊和角：沒有記號不代表乾淨）")   # 第 14 輪 F-7：標題講明正面不能說乾淨，不是第一句


def test_foil_blocked_zones_on_a_full_art_face_are_not_supported_not_insufficient():
    # 規格 2(b)、第 14 輪 F-7：滿版卡正面的角和邊 = 看過、但沒有記號不代表乾淨，不是照片不足，不叫人重拍；只講一次
    v = judge({"front": full_art(), "back": face()})["verdict"]
    assert v["state"] == "clear" and v["state_text"] == "看不到阻礙", (v["state"], v["headline"], v["reason"])
    everything = "\n".join([v["headline"], v["reason"]] + [r["text"] for r in v["reasons"]] + v["notes"])
    assert "重拍" not in everything and "再拍" not in everything, everything
    assert sum("看過了，找到的記號會列出來" in t for t in [v["headline"]] + v["notes"]) >= 1
    assert sum("看過了，找到的記號會列出來" in n for n in v["notes"]) == 1
    assert not any(r["kind"] == "unchecked" for r in v["reasons"])
    assert {u["why"] for u in grade.unchecked(full_art())} == {"foil"}
    p = v["predicted"]
    # 第 8 輪 Q-002：四個角沒有人判過、上限 10 等於什麼都沒說 → 看不出來（以前是「最多 10」），滿版卡那一句照樣在
    assert (p["grade"], p["low"], p["high"], p["text"]) == (None, None, None, "看不出來") and p["unsupported_text"], p["text"]
    assert any("沒有記號不代表乾淨" in b for b in p["basis"])
    # 背面有確定的證據：章照背面（UMB1、UMB2 的樣子：正面左下角、下邊、左邊被閃膜擋住），範圍不變
    v = judge({"front": full_art(blocked=("BL", "bottom", "left")), "back": face([nick()])})["verdict"]
    assert v["state"] == "no10" and v["predicted"]["text"] == "最多 9"             # 第 7e 輪 C-1：角沒有人判過，只是上限
    assert not any("滿版卡" in r["text"] or "不代表乾淨" in r["text"] for r in v["reasons"])
    # 背面只有要確認的候選：要先確認（照背面），原因裡沒有滿版卡
    dent = dict(cand("d", 30.0, 1.1, 5.0, zone="border", where="top", kind="pressure mark / dent"), source="sweep")
    v = judge({"front": full_art(), "back": face([dent])})["verdict"]
    assert v["state"] == "check" and "滿版" not in v["headline"]
    # 一般的卡（不是滿版卡）被反光擋住：照舊是照片不足、要再拍
    v = judge({"front": face(zones={n: zone(judged=0.0) for n in ("TL", "TR", "top")}), "back": face()})["verdict"]
    assert unfinished(v) and ("再拍" in v["reason"] or "重拍" in v["reason"])


def test_minor_counts_sites_not_candidates():
    # 規格 3：minor 看「處」（一個實體的地方），不是候選數
    split = [dict(nick("n1", size=0.3), x_mm=62.9, y_mm=40.0, zone="edge", where="right"),
             dict(nick("n2", size=0.3), x_mm=62.9, y_mm=40.45, zone="edge", where="right")]
    sure = [("back", c) for c in split]
    assert len(grade.sites(sure)) == 1 and grade.minor(sure)                     # 一個缺口被切成兩段：一處，全長 0.75 mm
    seg = [cand("a", 1.0, 0.5, 9.0, where="TL", size_mm=0.5), cand("b", 0.3, 1.5, 3.5, where="TL", size_mm=0.4)]
    assert len(grade.sites([("back", c) for c in seg])) == 1 and grade.minor([("back", c) for c in seg])   # 同一個角兩段
    both = [("front", cand("f", 62.0, 1.0, 9.0, where="TR", size_mm=0.5)), ("back", cand("b", 1.0, 1.0, 9.0, where="TL", size_mm=0.4))]
    assert len(grade.sites(both)) == 1 and grade.minor(both)                     # 同一個實體角，正反面各看到一次
    far = [("back", cand("a", 1.0, 1.0, 9.0, where="TL", size_mm=0.5)), ("back", cand("b", 62.0, 87.0, 9.0, where="BR", size_mm=0.4))]
    assert len(grade.sites(far)) == 2 and not grade.minor(far)                   # 兩個角：兩處
    stamp = lambda cs, labels=None: judge({"front": face(), "back": face(cs)}, labels)["verdict"]["predicted"]["text"]
    assert stamp(split) == "8–9" and stamp(seg) == "8–9"
    # 種類的限制：只有一處、很短，但不是磨白／小缺口（你按了是傷的壓痕）：不是 minor
    dent = cand("d", 30.0, 1.0, 2.0, zone="border", where="top", kind="pressure mark / dent", size_mm=0.5)
    assert not grade.minor([("back", dent)]) and stamp([dent], {"back": {"d": "damage"}}) == "7"
    # 同一個角上一段磨白、一個確認的壓痕：一處，但種類不全是磨白／小缺口：不是 minor
    mixed = [cand("a", 1.0, 0.5, 9.0, where="TL", size_mm=0.5), cand("d", 1.2, 1.2, 2.0, where="TL", kind="pressure mark / dent", size_mm=0.3)]
    assert len(grade.sites([("back", c) for c in mixed])) == 1 and not grade.minor([("back", c) for c in mixed])


def test_sites_count_is_physical_and_tabs_use_the_same_unit():
    both = [cand("f", 62.0, 1.0, 9.0, where="TR")]
    v = judge({"front": face(both), "back": face([cand("b", 1.0, 1.0, 9.0, where="TL")])})["verdict"]
    assert v["sites"]["decisive"] == 1 and v["sites"]["faces"] == {"front": 1, "back": 1}
    extra = cand("cTL2", 0.0, 3.1, 3.59, where="TL", size_mm=0.68)
    dents = [dict(cand("n%d" % i, x, 1.1, 8.0, zone="border", where="top", kind="pressure mark / dent"), source="sweep") for i, x in ((1, 29.4), (2, 35.0))]
    v = judge({"front": face(), "back": face(corners4() + [extra] + dents)})["verdict"]
    assert v["sites"]["faces"] == {"front": 0, "back": 6} and v["sites"]["total"] == 6


def test_weak_fourth_corner_widens_only_the_low():
    # 規格 4：NEW 背面左下角 2.4（不到 BLOCK_SCORE）：不算確定，但比沒有多：章的下限把它算成第四個角（6），上限不變（7）
    weak = cand("w", 0.1, 85.1, 2.42, where="BL", size_mm=1.2)
    v = judge({"front": face(), "back": face(corners4(n=3) + [weak])})["verdict"]
    p = v["predicted"]
    assert (p["low"], p["high"], p["grade"], p["text"]) == (6, 7, None, "6–7"), p["text"]
    assert any("左下角" in b and "太淡" in b and "下限" in b for b in p["basis"])
    assert v["state"] == "no10" and {d["id"] for d in v["decisive"]} == {"cTL", "cTR", "cBR"}   # 還是不算確定的證據
    # 角以外的弱候選：照舊不算
    weak_edge = cand("we", 30.0, 87.9, 2.4, zone="edge", where="bottom", size_mm=1.0)
    assert judge({"front": face(), "back": face(corners4(n=3) + [weak_edge])})["verdict"]["predicted"]["text"] == "7"
    # 弱的角在已經確定的角上：不重複算
    same = cand("w2", 1.5, 1.5, 2.4, where="TL", size_mm=0.5)
    assert judge({"front": face(), "back": face(corners4(n=3) + [same])})["verdict"]["predicted"]["text"] == "7"
    # 你按了「不是」：不算
    assert judge({"front": face(), "back": face(corners4(n=3) + [weak])}, {"back": {"w": "not"}})["verdict"]["predicted"]["text"] == "7"


def test_single_short_edge_mark_reads_eight():
    # 規格 5：只有一處切邊（不在角上）的磨白／小缺口、不到 3 mm、沒有別的確定問題 = 8（推論）；兩處以上、或 3 mm 以上照舊 7
    stamp = lambda cs: judge({"front": face(), "back": face(cs)})["verdict"]["predicted"]
    edge = lambda s, cid="e", y=40.0: dict(nick(cid, size=s), x_mm=62.9, y_mm=y, zone="edge", where="right")
    for s in (0.85, 1.4, 2.9):
        p = stamp([edge(s)])
        assert p["text"] == "8", (s, p["text"])
        assert any("推論" in b and "角" in b for b in p["basis"])                  # 寫明 PSA 8 那一句講的是角，切邊是最接近的類比
    assert stamp([edge(3.0)])["text"] == "7" and stamp([edge(4.0)])["text"] == "7"
    assert stamp([edge(1.0), edge(1.0, "e2", 70.0)])["text"] == "7"              # 兩處
    assert stamp([edge(0.85)] + corners4(n=1))["text"] == "7"                   # 還有別的確定問題：edge_wear 照舊 7
    whit = dict(cand("w", 62.9, 40.0, 7.0, zone="edge", where="right", size_mm=1.4))   # 切邊的磨白（你按了是傷）也一樣
    assert judge({"front": face(), "back": face([whit])}, {"back": {"w": "damage"}})["verdict"]["predicted"]["text"] == "8"


def test_minor_basis_says_the_real_limit_and_edge_wording():
    p = judge({"front": face(), "back": face([nick()])})["verdict"]["predicted"]
    text = "\n".join(p["basis"])
    assert "不到 0.8 mm" in text and "不到 1 mm" not in text
    p = judge({"front": face(), "back": face([dict(nick(size=0.5), x_mm=62.9, y_mm=40.0, zone="edge", where="right")])})["verdict"]["predicted"]
    edge_text = [b for b in p["basis"] if "一到兩個角" in b]
    assert edge_text and all("切邊" in b for b in edge_text), edge_text        # 切邊的小缺口：不能只引角的那一句


def test_compare_skips_earlier_scans_that_were_insufficient(tmp_path, monkeypatch):
    # 規格 6：「和上一次比」要跳過照片不足的那幾次（沒有真的檢查過），和最近一次真的檢查過的比；都沒有就講沒有
    monkeypatch.setattr(store, "ROOT", tmp_path)
    def make(sid, back, number="XY04"):
        (tmp_path / sid).mkdir()
        store.save(sid, dict(judge({"front": face(), "back": back}), id=sid, created=sid, card={"number": number}))   # 第 8 輪：只拍一面本身就是照片不足
    make("20260101-000002-aaaa", face())
    make("20260101-000003-aaaa", blurry(face()))          # 比較新，但照片不足
    make("20260101-000005-aaaa", face())
    got = scan.previous("20260101-000005-aaaa")
    assert [(p["id"][9:15], p["same"], p["examined"]) for p in got] == [("000003", True, False), ("000002", True, True)]
    calls = []
    monkeypatch.setattr(scan, "_cmp_one", lambda *a, **k: calls.append(a[0]) or ({"items": [], "counts": {}}, {}))
    scan.compare("20260101-000005-aaaa")
    assert set(calls) == {"20260101-000002-aaaa"}                                # 兩面各比一次，都和最近一次真的檢查過的比
    # 同一張卡以前只有照片不足的：沒有可以自動比的，講明原因
    make("20260101-000006-aaaa", blurry(face()), "AB01")
    make("20260101-000007-aaaa", face(), "AB01")
    with pytest.raises(ValueError, match="照片不足"):
        scan.compare("20260101-000007-aaaa")
    js = (__import__("pathlib").Path(grade.__file__).parent / "web" / "app.js").read_text()
    assert "examined" in js                                                      # 頁面上自動比的也跳過照片不足的


def test_export_has_the_predicted_text_and_worst_text(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = "20260101-000001-aaaa"
    (tmp_path / sid).mkdir()
    dents = [dict(cand("d", 30.0, 1.1, 8.0, zone="border", where="top", kind="pressure mark / dent"), source="sweep")]
    r = judge({"front": face(), "back": face(corners4(n=3) + dents)})
    store.save(sid, dict(r, id=sid, created=sid, features=grade.features(r)))
    rows = list(csv.DictReader(io.StringIO(store.export_csv().lstrip("﻿"))))
    assert rows[0]["predicted_text"] == r["verdict"]["predicted"]["text"] == "7"
    assert rows[0]["worst_text"] == r["verdict"]["predicted"]["worst_text"] and "最低" in rows[0]["worst_text"]


def test_page_switches_the_drag_hint_per_face_and_shows_full_art_lines():
    js = (__import__("pathlib").Path(grade.__file__).parent / "web" / "app.js").read_text()
    assert "faces.filter((f) => hasVideo(r, f)).forEach((f) => loadPack(r, f))" in js   # 每一面的包都先載，不用點那一面
    assert "PACK_FAILED" in js and "NOPACK_TIP" in js                                      # 包做不成：長的提示不留著
    assert "refreshTips(f, ok ? SHORT_TIP : gradedOf(r) ? GRADED_NOPACK : NOPACK_TIP)" in js   # 已經鑑定過的評級盒不換成「再拍一張」
    assert "vv.sites.faces[f]" in js                                                       # 分頁的數字和傷痕格子同一個單位（處）
    assert "d.full_art && !measuredCen(c)" in js and "fullArtText(f)" in js                # 置中那一段：滿版卡寫滿版卡那一句


def test_full_art_with_only_edges_unsupported_still_gives_a_range():
    v = judge({"front": full_art(blocked=("top", "left")), "back": face()})["verdict"]
    p = v["predicted"]
    # 第 7e 輪 C-1：角沒有人判過，只是上限；第 8 輪 Q-002：上限 10 等於什麼都沒說，不印「最多 10」，寫看不出來、講哪幾個角沒判
    assert v["state"] == "clear" and (p["low"], p["high"], p["grade"], p["text"]) == (None, None, None, "看不出來"), p["text"]
    assert p["none_text"] == "正面的左上角、右上角、右下角、左下角沒有記號也不代表乾淨" and p["unsupported_text"]
    q = judge({"front": full_art(blocked=()), "back": face()})["verdict"]["predicted"]
    assert (q["low"], q["high"], q["text"]) == (p["low"], p["high"], p["text"])   # 擋住哪裡都一樣
    # 四個角你都按了「沒有」：還不會判的只剩邊，下限照「一處短的切邊痕跡」= 8
    p = judge({"front": full_art(blocked=("top", "left")), "back": face()}, FA_NOT)["verdict"]["predicted"]
    assert (p["low"], p["high"], p["grade"]) == (8, 10, None) and any("edge_single" in b for b in p["basis"]), p["basis"]


# ---------------------------------------------------------------- 第 5c 輪修正（驗證者）

def test_same_edge_nick_seen_from_both_faces_is_one_site():
    # 規格 3：切邊（不在角上）的同一個缺口，正面看在右邊 x 62.9、背面看在左邊 x 0.1（背面左右相反），同一個 y：一處，不是兩處。
    # 兩處會變成 PSA 7（edge_wear 兩處），一面看到是 8：差在另一面的照片有沒有拍到那一段切邊
    fr = dict(nick("nf", size=1.2), x_mm=62.9, y_mm=40.0, zone="edge", where="right")
    bk = dict(nick("nb", size=1.1), x_mm=0.1, y_mm=40.2, zone="edge", where="left")
    sure = [("front", fr), ("back", bk)]
    assert len(grade.sites(sure)) == 1
    v = judge({"front": face([fr]), "back": face([bk])})["verdict"]
    assert v["sites"]["decisive"] == 1 and v["predicted"]["text"] == "8", (v["sites"], v["predicted"]["text"])
    one = judge({"front": face(), "back": face([bk])})["verdict"]["predicted"]["text"]
    assert one == "8"
    # 同一個 y、但兩面都在右邊（實體上是兩條不同的邊）：兩處
    bk_r = dict(bk, x_mm=62.9, where="right")
    assert len(grade.sites([("front", fr), ("back", bk_r)])) == 2
    # 鏡像位置一樣、但 y 差 3 mm：兩處
    assert len(grade.sites([("front", fr), ("back", dict(bk, y_mm=43.0))])) == 2
    # 下邊：正面 x 20 = 背面 x 43
    fb = dict(nick("nf2", size=1.0), x_mm=20.0, y_mm=87.9, zone="edge", where="bottom")
    bb = dict(nick("nb2", size=1.0), x_mm=43.0, y_mm=87.9, zone="edge", where="bottom")
    assert len(grade.sites([("front", fb), ("back", bb)])) == 1
    assert len(grade.sites([("front", fb), ("back", dict(bb, x_mm=20.0))])) == 2


def test_a_clean_full_art_card_never_gets_a_single_number():
    # 規格 2：乾淨的滿版卡（背面也乾淨）：看不到阻礙，但沒有單一的分數——範圍的依據寫「正面的邊和角：看過了，沒有記號不代表乾淨」（第 14 輪 F-7）。
    # 不管閃膜擋住多少（同一張卡兩次拍攝：UMB1 擋住正面左下角、下邊、左邊，UMB2 都沒擋住），章都要一樣
    for blocked in ((), ("BL", "bottom", "left"), ("TL", "TR", "BR", "BL", "top", "right", "bottom", "left")):
        v = judge({"front": full_art(blocked=blocked), "back": face()})["verdict"]
        p = v["predicted"]
        assert v["state"] == "clear" and v["state_text"] == "看不到阻礙", (blocked, v["state"])
        assert (p["grade"], p["low"], p["high"], p["text"]) == (None, None, None, "看不出來"), (blocked, p["text"])   # 第 8 輪 Q-002：不印「最多 10」
        assert any("沒有記號不代表乾淨" in b for b in p["basis"]), blocked
        assert sum("看過了，找到的記號會列出來" in n for n in v["notes"]) == 1, blocked
        everything = "\n".join([v["headline"], v["reason"]] + [r["text"] for r in v["reasons"]] + v["notes"])
        assert "重拍" not in everything and "再拍" not in everything, everything
        assert not any(r["kind"] == "unchecked" for r in v["reasons"])
    t = [judge({"front": full_art(blocked=b), "back": face([nick()])})["verdict"]["predicted"]["text"] for b in ((), ("BL", "bottom", "left"))]
    assert t == ["最多 9", "最多 9"], t                                             # UMB2、UMB1 的樣子：同一個章（角還沒有人判過：上限）
    t = [judge({"front": full_art(blocked=b), "back": face([nick()])}, FA_NOT)["verdict"]["predicted"]["text"] for b in ((), ("BL", "bottom", "left"))]
    assert t == ["7–9", "7–9"], t


def test_site_length_across_faces_uses_the_mirrored_position():
    # 下邊同一個缺口：正面 x 20（長 1.0）、背面 x 43（= 正面的 x 20，長 0.6）：一處，長度是 1.0（不是兩個位置之間的 23 mm）
    fb = dict(nick("nf2", size=1.0), x_mm=20.0, y_mm=87.9, w_mm=1.0, h_mm=0.3, zone="edge", where="bottom")
    bb = dict(nick("nb2", size=0.6), x_mm=43.0, y_mm=87.9, w_mm=0.6, h_mm=0.3, zone="edge", where="bottom")
    ss = grade.sites([("front", fb), ("back", bb)])
    assert len(ss) == 1 and abs(grade._site_length(ss[0]) - 1.0) < 1e-6, grade._site_length(ss[0])
    v = judge({"front": face([fb]), "back": face([bb])})["verdict"]
    assert v["predicted"]["text"] == "8", v["predicted"]["text"]


def test_page_marks_every_zone_of_a_full_art_face_as_not_supported():
    # 前端和 grade.unchecked 同一條規則：滿版卡那一面的角和邊一律「看過、不能說乾淨」（第 14 輪：和置中有沒有量到無關），不是只有被閃膜擋住的那幾個；找到的傷照樣畫
    js = (__import__("pathlib").Path(grade.__file__).parent / "web" / "app.js").read_text()
    assert "if (d && d.full_art) return FOIL_WHY;" in js
    assert "skip0 === FOIL_WHY && found ? null : skip0" in js
    u = grade.unchecked(full_art(blocked=()))
    assert [x["where"] for x in u] == list(grade.CORNERS + grade.SIDES) and {x["why"] for x in u} == {"foil"}


def test_unsupported_full_art_corner_and_weak_corner_do_not_stack_in_the_stamp():
    # UMB2 的樣子：背面左下角一個 0.5 mm 的小缺口（確定）、背面右上角一個太淡的角（2.3）、正面是滿版卡（邊和角還不會判）。
    # 章的下限一次只算一個「還不確定的」：太淡的角算進去是 8、還不會判的角有一處輕微磨白也是 8 → 8–9（卡主的判斷 8–9）。
    # 第 5d 輪：還不會判的角沒有證據，不進「最低」那一行；「最低」只看太淡的角（小缺口 + 太淡的角 = 兩個角 = 8），和一般的卡一樣
    weak = cand("w", 62.0, 1.0, 2.3, where="TR", size_mm=1.0)
    plain = judge({"front": face(), "back": face([nick(size=0.48), weak])})["verdict"]["predicted"]
    for blocked in ((), ("BL", "bottom", "left")):
        v = judge({"front": full_art(blocked=blocked), "back": face([nick(size=0.48), weak])})["verdict"]
        p = v["predicted"]
        assert (p["high"], p["text"]) == (9, "最多 9"), (blocked, p["text"])   # 第 7e 輪 C-1：正面的角沒有人判過，章只是上限
        assert plain["worst"] == 8 and p["worst_text"] is None, (blocked, p["worst_text"])
        assert p["unsupported_text"] == "正面的邊和角沒有算進去：沒有記號不代表乾淨"


# ---------------------------------------------------------------- 第 5d 輪（協調者的裁定）

def test_unsupported_zones_never_lower_the_worst_line():
    # 滿版卡那一面程式還不會判的角和邊沒有任何證據：不拉低「最低」那一行，只另外寫一句 unsupported_text（章的範圍照第 5c 輪）
    v = judge({"front": full_art(blocked=("BL", "bottom", "left")), "back": face([nick()])})["verdict"]       # UMB1 的樣子
    p = v["predicted"]
    assert (p["high"], p["text"]) == (9, "最多 9")                                 # 第 7e 輪 C-1：角沒有人判過，只是上限
    assert p["worst_text"] is None, p["worst_text"]
    assert p["unsupported_text"] == "正面的邊和角沒有算進去：沒有記號不代表乾淨"
    text = "\n".join(p["basis"])
    assert "當成也可能磨白" not in text and "當成磨白" not in text, text
    assert sum("沒有記號不代表乾淨" in b for b in p["basis"]) == 1
    q = judge({"front": full_art(blocked=()), "back": face()})["verdict"]["predicted"]                      # 乾淨的滿版卡
    assert q["low"] is None and q["high"] is None and q["worst_text"] is None and q["unsupported_text"]   # 第 8 輪 Q-002：上限 10 → 看不出來
    assert q["worst"] is None                                                       # 第 7e 輪 P-3：只是上限時不說最低
    # 一般的卡：沒有還不會判的地方
    assert judge({"front": face(), "back": face([nick()])})["verdict"]["predicted"]["unsupported_text"] is None
    # 照片不足：沒有數字，也沒有這一行（欄位還在）
    b = judge({"front": blurry(face()), "back": blurry(face())})["verdict"]["predicted"]
    assert "unsupported_text" in b and b["unsupported_text"] is None
    # 滿版卡正面 + 背面反光擋住兩個角：第 7e 輪 C-1 起，你還沒按之前只是上限，不寫「最低」；按了正面四個角，背面兩個角照舊拉低「最低」
    r = judge({"front": full_art(), "back": face([nick()], zones={"TL": zone(judged=0.0), "TR": zone(judged=0.0)})})["verdict"]["predicted"]
    assert r["text"].startswith("最多") and r["worst_text"] is None and r["unsupported_text"]
    assert {(c["face"], c["where"]) for c in r["ceiling"]["corners"]} >= {("back", "TL"), ("back", "TR")}
    r = judge({"front": full_art(), "back": face([nick()], zones={"TL": zone(judged=0.0), "TR": zone(judged=0.0)})},
              {"front": FA_NOT["front"], "back": {}})["verdict"]["predicted"]
    assert r["ceiling"] and [(c["face"], c["where"]) for c in r["ceiling"]["corners"]] == [("back", "TL"), ("back", "TR")]


def test_page_shows_the_unsupported_line_under_the_stamp():
    js = (__import__("pathlib").Path(grade.__file__).parent / "web" / "app.js").read_text()
    assert "[p.worst_text, p.centring_text, p.unsupported_text, vv.state_text" in js                # 「最低」那一行在前，還不會判的那一行在後


def test_corner_strip_calls_a_decisive_nick_a_small_nick_with_the_dust_hedge():
    js = (__import__("pathlib").Path(grade.__file__).parent / "web" / "app.js").read_text()
    hedge = "切邊上的灰塵看起來也一樣，把灰塵吹掉再拍一次就能確定"
    assert "const NICK_HEDGE = '%s';" % hedge in js and "' 個角的切邊有小缺口（' + NICK_HEDGE + '）" in js
    assert hedge in judge({"front": face(), "back": face([nick()])})["verdict"]["headline"]   # 和標題同一句
    assert "why === 'nick'" in js and "st.nick ? '小缺口' : '磨白'" in js
    # 「照片上看得很清楚」只給確定的角磨白，不給小缺口
    assert "Object.values(cs).filter((x) => x.sure && !x.nick).length" in js


def test_an_insufficient_scan_is_not_compared_on_the_page():
    js = (__import__("pathlib").Path(grade.__file__).parent / "web" / "app.js").read_text()
    assert "const cmpOn = " in js and "still = cmpOn ?" in js                     # 格子：照片不足、或沒有同一面，寫「—」不寫「0 還在」
    assert "vv.state === 'insufficient' && !cmpPicked[r.id]" in js                # 比對那一段：照片不足的不自動比、不顯示自動比的結果
    assert "這一次照片不足（沒有真的檢查過），不自動和上一次比" in js


def test_not_supported_notes_are_not_counted_as_unchecked():
    # 沒檢查的格子只數「照片沒拍到」的，不數「程式判不完整」的（滿版卡的置中、看過但不能說乾淨的邊和角）
    js = (__import__("pathlib").Path(grade.__file__).parent / "web" / "app.js").read_text()
    assert "const notYet = (n) => /看過了，找到的記號會列出來|程式還不會判滿版閃卡的邊和角|置中還沒有確定（|置中程式還不會量/.test(n.text)" in js
    assert js.count("n.kind === 'unchecked' && !notYet(n)") >= 2
    v = judge({"front": full_art(), "back": face()})["verdict"]
    import re
    marks = [n["text"] for n in v["note_items"] if n["kind"] == "unchecked" and re.search("看過了，找到的記號會列出來|置中還沒有確定（|置中程式還不會量", n["text"])]
    assert len(marks) == 2, marks                                                  # 滿版卡置中那一句、邊和角那一句（反光擋住的那一句照舊算沒檢查）


def test_split_nick_span_and_foil_corners_are_pinned():
    # 第 5c 輪驗證者：兩段各 0.45 mm、中間隔 0.3 mm 的缺口，全長 1.2 mm（超過 0.8）：不是 minor，是 8 不是 8–9
    split = [dict(nick("n1", size=0.45), x_mm=62.9, y_mm=40.0, w_mm=0.3, h_mm=0.45, zone="edge", where="right"),
             dict(nick("n2", size=0.45), x_mm=62.9, y_mm=40.75, w_mm=0.3, h_mm=0.45, zone="edge", where="right")]
    sure = [("back", c) for c in split]
    assert len(grade.sites(sure)) == 1 and not grade.minor(sure)
    pc = grade.psa_condition(sure)                                                # （merge 會把兩段併成一個候選，所以直接算卡況）
    assert (pc["cap"], pc.get("cap_low"), pc.get("rule")) == (8, None, "edge_single"), pc
    # 滿版卡的角不能被當成「沒看清楚的角」
    p = judge({"front": full_art(), "back": face([nick()])})["verdict"]["predicted"]
    assert not any("沒看清楚的角" in b for b in p["basis"])


# ---------------------------------------------------------------- 第 6 輪：評級盒、校正紀錄、拍攝紀錄、照片不足不自動比

LABEL_FRONT = {"grader": None, "grade": 10.0, "grade_text": "GEM MT 10", "cert": "12345678", "card_line": ["MADE UP CARD"],
               "label_text": "GEM MT\n10\n12345678", "confidence": 0.75, "geometry_confidence": 1.0, "why": "x"}
LABEL_BACK = {"grader": "PSA", "grade": None, "grade_text": None, "cert": "12345678", "card_line": [],
              "label_text": "PSA\n12345678", "confidence": 0.5, "geometry_confidence": 1.0, "why": "x"}


def slab_result(faces, label=True):
    """卡片在評級盒裡的一筆結果（不用照片）：候選照 scan.run 的做法改成只供參考，再判。"""
    for f, d in faces.items():
        if d.get("ok"):
            d.update(slab=dict(LABEL_FRONT if f == "front" else LABEL_BACK), in_slab=True)
    if not label:
        for d in faces.values():
            if d.get("slab"):
                d["slab"].update(grade=None, grade_text=None, cert=None, grader=None)
    r = {"id": "x", "faces": faces, "labels": {}}
    r["slab"] = scan.merge_slab(faces)
    if r["slab"]:
        scan.demote_slab(faces)
    return r


def test_a_slab_reading_does_not_hang_on_one_speck_on_the_plastic():
    """第 7f 輪（2bb3）：隔著評級盒最外圈看不清楚（是盒子的關係），盒子上有一個白點時本程式估 8–10，掃光把那個白點拿掉以後卻變成看不出來。
    有沒有那個白點，本程式的估計都要有範圍；沒裝盒子的卡照舊（沒找到傷、又有角沒看清楚 = 照片不足）。"""
    ring = {n: zone(outer=0.9) for n in ("TL", "TR", "BR", "BL")}
    got = []
    for cands in ([], [cand("speck", 30.0, 40.0, 4.0, zone="surface", where="surface", kind="scratch")]):
        r = slab_result({"front": face(cands), "back": face(zones=dict(ring))})
        r["caps"] = grade.caps(r["faces"])
        v = grade.verdict(r)
        p = v["predicted"]
        assert v["state"] == "graded" and p["low"] is not None and p["high"] is not None, (cands, p.get("text"), v["slab"]["tool_text"])
        got.append((p["low"], p["high"]))
    assert got[0][1] == got[1][1] == 10
    # repair2（2bb3 的形狀）：隔著評級盒、一面照片可信度「低」、一個候選都沒有：不是照片不足，本程式的估計照樣有數字
    # （沒裝盒子的卡才因為照片可信度低變成照片不足：test_low_confidence_photo_reads_the_same_with_or_without_a_candidate）
    r = slab_result({"front": face(conf="低"), "back": face()})
    r["caps"] = grade.caps(r["faces"])
    v = grade.verdict(r)
    assert v["state"] != "insufficient" and v["predicted"]["low"] is not None and v["predicted"]["high"] is not None, v["predicted"].get("text")
    raw = judge({"front": face(conf="低"), "back": face()})["verdict"]
    assert unfinished(raw) and raw["predicted"]["low"] is None
    raw = judge({"front": face(), "back": face(zones=dict(ring))})["verdict"]
    assert unfinished(raw) and raw["predicted"]["low"] is None
    # 第 7f 輪：看不出來的短句只取原因的第一句（整張卡頁面放進「看不出分數（…）」）
    assert "。" in raw["reason"] and raw["predicted"]["none_text"] == raw["reason"].split("。")[0]


def test_slab_label_grade_is_the_stamp_even_when_the_back_fails():
    # 真實的 PSA 10：背面解析度不夠（照片不合格），正面的標籤讀得到 GEM MT 10。章 = 已經鑑定過，不是「照片不足」或「要重拍」
    back = {"ok": False, "located": True, "candidates": [], "error": "照片不合格：解析度不夠（20 px/mm）", "slab": dict(LABEL_BACK), "in_slab": True}
    r = slab_result({"front": face([cand("c", 2.0, 2.0, 9.0)]), "back": back})
    assert r["slab"]["grader"] == "PSA" and r["slab"]["grade"] == 10.0 and r["slab"]["cert"] == "12345678"   # 評級公司從背面補
    r["caps"] = grade.caps(r["faces"])
    v = grade.verdict(r)
    assert v["state"] == "graded" and v["state_text"] == "已經鑑定過"
    assert v["headline"] == "已經鑑定過：PSA 10（標籤上讀到的）"
    assert "照片不足" not in v["headline"] and "重拍" not in v["headline"]
    assert v["slab"]["source"] == "label" and v["slab"]["grade"] == 10.0 and "GEM MT 10" in v["slab"]["text"]
    assert v["predicted"]["through_slab"] is True and v["predicted"]["low"] is None             # 本程式自己的估計：背面沒有判，推不出來
    assert v["slab"]["tool_text"] == "本程式隔著盒子估：看不出來（背面沒有判）"
    assert sum(x["text"].startswith("背面沒有判：") for x in v["reasons"]) == 1                         # 背面只是一句註記
    assert not v["decisive"] and v["sites"]["open"] == 0


def test_every_candidate_in_a_slab_is_reference_only():
    # 隔著塑膠：清楚的角磨白、強的壓痕、污漬都只供參考。不算確定的證據、不算疑似、不叫人重拍；人按了「是傷」也不算
    cs = [cand("c", 2.0, 2.0, 9.0), cand("d", 30.0, 40.0, 8.0, zone="surface", where="surface", kind="pressure mark / dent"),
          cand("s", 10.0, 1.5, 6.0, cls="stain", zone="border", where="top", kind="stain / dent")]
    r = slab_result({"front": face(cs), "back": face([cand("e", 61.0, 86.0, 7.0, where="BR")])})
    r["labels"] = {"front": {"d": "damage"}}
    r["caps"] = grade.caps(r["faces"])
    v = grade.verdict(r)
    assert all(c["class"] == "slab_ref" and c["class_text"] == grade.SLAB_REF_TEXT for d in r["faces"].values() for c in d["candidates"])
    assert {c["class_was"] for c in r["faces"]["front"]["candidates"]} == {"damage", "stain"}
    assert v["state"] == "graded" and not v["decisive"] and not v["blockers"] and not v["stains"] and not v["weak"]
    assert len(v["slab_refs"]) == 4 and v["sites"]["total"] == 0
    assert not any("重拍" in x["text"] for x in v["reasons"])
    assert any(x["kind"] == "slab_ref" and "4 處" in x["text"] for x in v["reasons"])
    p = v["predicted"]
    raw = judge({"front": face(cs), "back": face([cand("e", 61.0, 86.0, 7.0, where="BR")])}, {"front": {"d": "damage"}})["verdict"]["predicted"]
    assert p["through_slab"] and (p["low"], p["high"]) == (raw["low"], raw["high"]) and p["low"] < 10   # 本程式自己的估計：當成沒裝盒子算（第 6 輪）
    assert p["as_raw"]["n_slab_ref"] == 4 and p["as_raw"]["counted"] >= 1
    assert v["slab"]["tool_text"].startswith("本程式隔著盒子估：%s（隔著盒子看到的 " % raw["text"]) and "可能是塑膠上的灰塵" in v["slab"]["tool_text"]


def test_slab_without_a_readable_grade_asks_for_the_grade():
    r = slab_result({"front": face([cand("c", 2.0, 2.0, 9.0)]), "back": face()}, label=False)
    r["caps"] = grade.caps(r["faces"])
    v = grade.verdict(r)
    assert r["slab"]["in_slab"] and r["slab"]["grade"] is None
    assert v["slab"]["source"] == "geometry" and "自己填" in v["slab"]["text"] and v["state"] != "graded"
    assert not v["decisive"] and v["predicted"]["through_slab"]


def test_merge_slab_fills_from_the_other_face_and_refuses_two_certs():
    m = scan.merge_slab({"front": {"slab": dict(LABEL_FRONT)}, "back": {"slab": dict(LABEL_BACK)}})
    assert (m["in_slab"], m["grader"], m["grade"], m["grade_text"], m["cert"], m["cert_conflict"]) == (True, "PSA", 10.0, "GEM MT 10", "12345678", False)
    assert m["confidence"] == 0.75 and set(m["faces"]) == {"front", "back"} and "PSA" in m["label_text"] and "GEM MT" in m["label_text"]
    m = scan.merge_slab({"front": {"slab": dict(LABEL_FRONT)}, "back": {"slab": dict(LABEL_BACK, cert="87654321")}})
    assert m["cert"] is None and m["cert_conflict"] is True
    assert scan.merge_slab({"front": {"slab": None}, "back": {}}) is None
    geo = dict(LABEL_FRONT, grade=None, grade_text=None, cert=None, grader=None, label_text="")
    m = scan.merge_slab({"front": {"slab": geo}})                                             # 只看得出是評級盒
    assert m["in_slab"] and m["grade"] is None


def test_slab_centring_keeps_the_ratio_and_widens_the_error():
    c = dict(cen(left=54.8, sigma=0.3), sides={"left": {"width_mm": 2.86}, "right": {"width_mm": 2.35},
                                               "top": {"width_mm": 2.43}, "bottom": {"width_mm": 2.83}})
    w = scan._widen(c)
    assert (w["lr"], w["tb"], w["left_pct"]) == (c["lr"], c["tb"], c["left_pct"])
    assert w["lr_sigma"] > 2.5 and w["tb_sigma"] > 2.5 and w["worst_sigma"] == w["lr_sigma"]   # 每邊 ±0.25 mm：左右約 ±3 個百分點
    assert w["slab_sigma_mm"] == scan.SLAB_EDGE_SIGMA_MM and scan.SLAB_CEN_TEXT in w["warnings"]
    caps = grade.caps({"front": {"ok": True, "centering": w}})["companies"]["PSA"]
    assert caps["borderline"] and caps["best_case"] == "10"                                   # 54.8/45.2 加上盒子的誤差：分不出 9 還是 10
    assert scan._widen({"ok": False}) == {"ok": False}


def test_analyse_face_reads_the_label_even_when_the_photo_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    for sub in ("img", "crop"):
        (store.path(sid) / sub).mkdir(exist_ok=True)
    photo = store.path(sid) / "upload" / "back.jpg"
    photo.write_bytes(jpeg(synthetic_back()))
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: dict(LABEL_BACK))
    real = scan.quality.check
    monkeypatch.setattr(scan.quality, "check", lambda rgb, loc: dict(real(rgb, loc), **{"pass": False, "fail": ["解析度不夠"]}))
    d = scan.analyse_face(photo, "back", None, store.path(sid))
    assert not d["ok"] and d["slab"]["grader"] == "PSA" and d["in_slab"]
    monkeypatch.setattr(scan.quality, "check", real)
    monkeypatch.setattr(scan, "_identify", lambda rgb, loc: {"face": "back", "upside_down": False, "confidence": 0.9})
    monkeypatch.setattr(scan.reference, "update_back_model", lambda *a, **k: pytest.fail("評級盒的背面加進了背面模型"))
    d = scan.analyse_face(photo, "back", None, store.path(sid), card_id="made-up-1")
    assert d["ok"] and d["in_slab"] and d["centering"].get("slab_sigma_mm") == scan.SLAB_EDGE_SIGMA_MM
    assert scan.SLAB_CEN_TEXT in d["warnings"]
    assert d["back_model"] == {"added": False, "why": scan.SLAB_MODEL_TEXT}                 # 隔著塑膠的背面不加進背面模型
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: (_ for _ in ()).throw(RuntimeError("ocr")))
    assert scan._slab_info(None, {}) is None                                                  # 讀標籤出錯：當成不在盒子裡，這一面照算


def test_run_wires_slab_and_capture_and_skips_compare_when_insufficient(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    (store.path(sid) / "upload" / "meta.json").write_text(json.dumps({"app_build": "b7", "device_model": "iPhone-test", "card": "c1",
        "shots": {"front": {"lens": "wide", "expected_px_per_mm": 41.5, "zoom": 1, "crop": [1, 2, 300, 400], "kept": 1,
                            "bracket": [{"lens_position": 0.5, "sharpness": 3.0}, {"lens_position": 0.6, "sharpness": 4.5}], "extra": "x"},
                  "back": {"lens": "wide", "kept": 0, "bracket": [{"sharpness": -1}]}}}))
    monkeypatch.setattr(scan, "compare", lambda s, o: pytest.fail("照片不足的一次不自動比"))
    monkeypatch.setattr(scan, "previous", lambda s: [{"id": "earlier", "same": True, "examined": True}])
    r = scan.run(sid)                                                                          # 沒有照片：照片不足
    assert r["verdict"]["state"] == "insufficient" and "compare" not in r
    assert r["slab"] is None
    assert r["capture"] == {"app_build": "b7", "device_model": "iPhone-test", "shots": {
        "front": {"lens": "wide", "expected_px_per_mm": 41.5, "zoom": 1, "crop": [1, 2, 300, 400], "sharpness": 4.5},
        "back": {"lens": "wide", "expected_px_per_mm": None, "zoom": None, "crop": None, "sharpness": None}}}


def test_capture_ignores_a_missing_broken_or_huge_note(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    f = store.path(sid) / "upload" / "meta.json"
    assert scan.capture(sid) is None
    for body in ("{not json", "[1, 2]", '"text"', json.dumps({"shots": "x", "app_build": 5})):
        f.write_text(body)
        got = scan.capture(sid)
        assert got is None or got == {"app_build": None, "device_model": None, "shots": {}}, body
    f.write_text(json.dumps({"app_build": "x" * (scan.META_MAX + 10)}))
    assert scan.capture(sid) is None


def test_slab_scan_through_run_demotes_and_reads_graded(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    (store.path(sid) / "upload" / "back.jpg").write_bytes(jpeg(synthetic_back(speck=True)))
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: dict(LABEL_FRONT, grader="PSA"))
    r = scan.run(sid)
    d = r["faces"]["back"]
    assert d["ok"] and d["candidates"] and all(c["class"] == "slab_ref" for c in d["candidates"])
    assert r["slab"]["grade"] == 10.0 and r["verdict"]["state"] == "graded" and not r["verdict"]["decisive"]
    assert r["verdict"]["predicted"]["through_slab"] is True


def test_calibration_record_from_a_label_or_a_typed_grade():
    r = slab_result({"front": face([cand("c", 2.0, 2.0, 9.0)]), "back": dict(face(), px_per_mm=19.7)})
    r["faces"]["front"]["px_per_mm"] = 20.6
    r["caps"] = grade.caps(r["faces"])
    r["verdict"] = grade.verdict(r)
    rec = grade.calibration_record(r, {"id": "card-1"})
    assert rec["real"] == {"grader": "PSA", "grade": 10.0, "source": "label"} and rec["card_id"] == "card-1" and rec["scan_id"] == "x"
    assert rec["through_slab"] is True and rec["px_per_mm"] == {"front": 20.6, "back": 19.7}
    assert set(rec["tool"]) >= {"low", "high", "worst", "state", "decisive", "open"} and rec["tool"]["state"] == "graded"
    assert rec["centring"]["front"]["lr"] == 50.0
    assert rec["tool"]["basis"] == "as_raw" and rec["tool"]["n_slab_ref"] == 1 and rec["tool"]["decisive"] == 1   # 隔著盒子的點算進估計：標明，不和沒裝盒子的混在一起
    assert grade.calibration_summary([rec]).startswith("1 筆：PSA 10，本程式隔著盒子估 %s" % rec["tool"]["text"]) and rec["tool"]["low"] < 10
    raw = judge({"front": face(), "back": face()})
    assert grade.calibration_record(raw) is None                                                # 沒有真實分數：沒有紀錄
    rec = grade.calibration_record(raw, {"id": "card-2", "psa": {"grade": 8, "grader": "PSA", "source": "typed"}})
    assert rec["real"] == {"grader": "PSA", "grade": 8.0, "source": "typed"} and rec["through_slab"] is False
    rec = grade.calibration_record(dict(raw, grade={"psa": "9", "company": "PSA", "cert": ""}))   # 舊版這一筆自己填的分數
    assert rec["real"] == {"grader": "PSA", "grade": 9.0, "source": "typed"}
    assert grade.calibration_summary([]) == "還沒有任何一筆真實分數可以對照"


# ---------------------------------------------------------------- 第 6 輪審查的修正（伺服器）

def test_slab_estimate_is_the_raw_estimate_not_raw_and_nothing_found():
    # 審查：先把候選全改成只供參考再估，等於「當成沒裝盒子、而且什麼都沒找到」：隔著盒子的估計一律偏高。
    # 現在 predicted = 同樣的候選當成沒裝盒子的卡判（class_was），處數也一樣；章照舊是標籤上的分數
    cs = lambda: [cand("c", 2.0, 2.0, 9.0), cand("w", 30.0, 1.0, 4.0, zone="edge", where="top", kind="pressure mark / dent")]
    r = slab_result({"front": face(cs()), "back": face()})
    r["caps"] = grade.caps(r["faces"])
    v = grade.verdict(r)
    raw = judge({"front": face(cs()), "back": face()})["verdict"]
    assert v["state"] == "graded" and not v["decisive"]                                           # 判定照舊：隔著盒子的不是證據
    for k in ("low", "high", "worst", "text"):
        assert v["predicted"][k] == raw["predicted"][k], k
    assert v["predicted"]["as_raw"] == {"state": raw["state"], "decisive": raw["sites"]["decisive"], "open": raw["sites"]["open"],
                                        "n_slab_ref": 2, "counted": raw["sites"]["decisive"]}
    assert all(c["class"] == "slab_ref" for c in r["faces"]["front"]["candidates"])               # 判一次「當成沒裝盒子」不會改到存起來的候選
    r["verdict"] = v
    rec = grade.calibration_record(r)
    assert (rec["tool"]["low"], rec["tool"]["decisive"], rec["tool"]["open"]) == (raw["predicted"]["low"], raw["sites"]["decisive"], raw["sites"]["open"])
    clean = slab_result({"front": face(), "back": face()})                                       # 什麼都沒看到：不多寫那一句
    clean["caps"] = grade.caps(clean["faces"])
    assert grade.verdict(clean)["slab"]["tool_text"] == "本程式隔著盒子估：10"


def test_undemote_restores_the_old_class_and_text():
    c = cand("c", 2.0, 2.0, 9.0, class_text="原本的說明")
    scan.demote_slab({"front": {"candidates": [c]}})
    assert c["class"] == "slab_ref" and c["class_was"] == "damage" and c["class_text_was"] == "原本的說明"
    back = grade._undemote(c)
    assert back["class"] == "damage" and back["class_text"] == "原本的說明" and "class_was" not in back
    old = {"id": "o", "class": "slab_ref", "class_was": "stain", "class_text": grade.SLAB_REF_TEXT}   # 舊的結果沒有 class_text_was
    assert grade._undemote(old) == {"id": "o", "class": "stain"}


def test_slab_without_a_grade_asks_for_it_first_and_never_says_reshoot():
    # 審查：讀不到分數的評級盒，標題是「照片不足以判斷」、原因最後是「要重拍」；請人填分數只寫在 verdict.slab.text
    back = {"ok": False, "located": True, "candidates": [], "error": "照片不合格：解析度不夠（20 px/mm）", "slab": dict(LABEL_BACK), "in_slab": True}
    unseen_corners = {"TL": zone(judged=0.0, outer=1.0), "TR": zone(judged=0.0, outer=1.0)}
    for faces in ({"front": face([cand("c", 2.0, 2.0, 9.0)], zones=unseen_corners), "back": back},
                  {"front": face([cand("c", 2.0, 2.0, 9.0)], zones=unseen_corners), "back": face(zones=unseen_corners)}):
        r = slab_result(faces, label=False)
        r["caps"] = grade.caps(r["faces"])
        v = grade.verdict(r)
        assert v["slab"]["source"] == "geometry" and v["state"] != "graded"
        assert v["headline"] == "卡片在評級盒裡：標籤上的分數讀不出來，請自己填上"
        assert v["reasons"][0]["kind"] == "slab" and "自己填" in v["reasons"][0]["text"]
        assert v["reasons"][1]["text"].startswith("本程式隔著盒子估：")
        assert not any("重拍" in x["text"] for x in v["reasons"]) and "重拍" not in v["headline"] and "重拍" not in v["reason"]


def test_only_a_label_or_a_label_band_counts_as_a_slab():
    geo_only = {"grader": None, "grade": None, "grade_text": None, "cert": None, "card_line": [], "label_text": "", "confidence": 0.0,
                "geometry_confidence": 1.0, "why": "卡片外面 4 邊有凹槽的稜線、兩個長邊外面有盒子的邊"}
    assert not scan.slab_strong(None, {"in_slab": True, "label_side": None})
    assert not scan.slab_strong(geo_only, {"in_slab": True, "label_side": None})                # 卡套倒插進硬卡夾也可能長這樣
    assert scan.slab_strong(geo_only, {"in_slab": True, "label_side": "top"})                   # 找到標籤的上下緣
    assert scan.slab_strong(dict(LABEL_BACK), {})                                               # 標籤上讀到評級公司＋證書
    assert scan.slab_strong(dict(LABEL_FRONT), None)


def test_a_card_that_only_looks_like_it_is_in_a_holder_keeps_its_damage(tmp_path, monkeypatch):
    # 審查：形狀像評級盒就把整張卡的傷全改成只供參考。沒有標籤的時候傷痕照常算，只多一句「外面好像有一層塑膠」
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    (store.path(sid) / "upload" / "back.jpg").write_bytes(jpeg(synthetic_back(speck=True)))
    geo_only = {"grader": None, "grade": None, "grade_text": None, "cert": None, "card_line": [], "label_text": "", "confidence": 0.0,
                "geometry_confidence": 1.0, "why": "卡片外面 4 邊有凹槽的稜線、兩個長邊外面有盒子的邊"}
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: dict(geo_only))
    monkeypatch.setattr(scan, "_identify", lambda rgb, loc: {"face": "back", "upside_down": False, "confidence": 0.9})
    monkeypatch.setattr(scan.reference, "update_back_model", lambda *a, **k: pytest.fail("隔著塑膠的背面加進了背面模型"))
    r = scan.run(sid)
    d = r["faces"]["back"]
    assert d["ok"] and not d["in_slab"] and d["slab"] is None and d["holder"]["geometry_confidence"] == 1.0
    assert r["slab"] is None and r["verdict"]["state"] != "graded" and "slab" not in r["verdict"]
    assert d["candidates"] and not any(c["class"] == "slab_ref" for c in d["candidates"])
    assert scan.HOLDER_TEXT in d["warnings"] and d["centering"].get("slab_sigma_mm") == scan.SLAB_EDGE_SIGMA_MM
    assert d["back_model"]["added"] is False


def test_slab_card_name_comes_from_the_printed_label():
    # 審查：標籤上印的卡名讀對了，卡面的花字讀錯（「Team Rockett Mimnikyu」），首頁、卡片頁卻用讀錯的那個。名字都是編的
    sl = {"faces": {"front": {"card_line": ["PETFGA", "2026 POKEMON MADE EN", "TEAM MADEUP'S TESTMON EX", "ILLUSTRATION RARE"]},
                    "back": {"card_line": []}}}
    assert scan.label_name(sl, "Team Madeupp Testrnon ex") == "Team Madeup's Testmon ex"
    assert scan.label_name(sl, None) == "Team Madeup's Testmon ex"                                # 卡面沒讀到：年份那一行的下一行
    assert scan.label_name(sl, "Sylveon") is None                                                 # 標籤上沒有像的那一行：不換
    assert scan.label_name(sl, "team madeup's testmon ex") == "team madeup's testmon ex"          # 一樣的字：留卡面讀到的
    assert scan.label_name({"faces": {"front": {"card_line": []}}}, "X") is None and scan.label_name(None, "X") is None


def test_run_names_a_slab_card_from_its_label(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    (store.path(sid) / "upload" / "front.jpg").write_bytes(jpeg(synthetic_back()))
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: dict(LABEL_FRONT, grader="PSA", card_line=["2026 POKEMON MADE EN", "TEAM MADEUP'S TESTMON"]))
    monkeypatch.setattr(scan, "_identify", lambda rgb, loc: {"face": "front", "upside_down": False, "confidence": 0.9,
                                                             "name": "Team Madeupp Testrnon", "number": "001/100", "set_hint": "MADE"})
    r = scan.run(sid)
    assert r["card"]["name"] == "Team Madeup's Testmon" and r["card"]["name_by"] == "label" and r["card"]["name_ocr"] == "Team Madeupp Testrnon"
    assert r["card"]["number"] == "001/100"


# ---------------------------------------------------------------- 第 6b 輪（伺服器）：讀到標籤的評級盒不叫人重拍、校正紀錄的分數來源

def _slab_back_fail():
    tip = "卡片在評級盒裡，整個盒子都拍進來時卡片只佔畫面一小塊。拍近一點，讓卡片（不是盒子）佔滿畫面；標籤可以另外拍一張"
    return {"ok": False, "located": True, "candidates": [], "error": "照片不合格：解析度不夠（20 px/mm）：" + tip, "advice": "照上面的原因重拍一張",
            "quality": {"pass": False, "fail": ["解析度不夠（20 px/mm）：" + tip], "warn": [], "blurry": False}, "slab": dict(LABEL_BACK), "in_slab": True}


def _graded_texts(r):
    v = r["verdict"]
    out = [x["text"] for x in v["reasons"]] + [v["reason"], v["headline"], v["slab"]["text"], v["slab"]["tool_text"]]
    out += list(v["predicted"].get("basis") or []) + list(v.get("notes") or []) + [n["text"] for n in v.get("note_items") or []]
    out += [str(d.get("advice") or "") + str(d.get("error") or "") for d in r["faces"].values()]
    return out


def test_a_graded_slab_never_asks_for_a_reshoot():
    # S2：標籤分數讀到了（state graded）：原因、章、預測的依據、註記、每一面的說明都不能叫人重拍；說沒判什麼、為什麼，近拍只是可以選的
    front = face([cand("c", 2.0, 2.0, 9.0)], glare=12.0)
    front["unchecked"] = [{"where": "TL", "why": "glare", "text": "反光擋住，沒檢查"}]
    r = slab_result({"front": front, "back": _slab_back_fail()})
    r = scan.rejudge(r)
    v = r["verdict"]
    assert v["state"] == "graded" and v["headline"] == "已經鑑定過：PSA 10（標籤上讀到的）"
    texts = _graded_texts(r)
    assert not [t for t in texts if "重拍" in t or "拍近一點" in t or "照上面的原因" in t], [t for t in texts if "重拍" in t or "拍近一點" in t]
    assert any(x["text"].startswith("背面沒有判：解析度不夠（20 px/mm）") for x in v["reasons"])
    assert r["faces"]["back"]["error"] == "沒有判：解析度不夠（20 px/mm）"
    offer = r["faces"]["back"]["advice"]
    assert "可以" in offer and "對照" in offer and "不影響標籤上的分數" in offer
    assert any(offer in x["text"] for x in v["reasons"])
    assert v["predicted"]["low"] is None and v["predicted"]["basis"][0].startswith("標籤上的分數已經讀到了")
    assert r["faces"]["back"]["quality"]["fail"][0].endswith("標籤可以另外拍一張")                 # 品質模組自己的字照舊留著
    again = scan.rejudge(r)                                                                         # 再判一次（例如按了標記）：一樣
    assert again["faces"]["back"]["error"] == "沒有判：解析度不夠（20 px/mm）" and _graded_texts(again) == texts


def test_a_raw_card_keeps_the_reshoot_advice():
    # 沒有裝盒子的卡：照片不合格照舊叫人重拍（品質模組的字不改）
    back = _slab_back_fail()
    back.pop("slab"), back.pop("in_slab")
    r = scan.rejudge({"id": "x", "faces": {"front": face([cand("c", 2.0, 2.0, 9.0)]), "back": back}, "labels": {}})
    assert r["verdict"]["state"] != "graded" and r["faces"]["back"]["advice"] == "照上面的原因重拍一張"
    assert r["faces"]["back"]["error"].startswith("照片不合格：解析度不夠（20 px/mm）：卡片在評級盒裡")


def test_calibration_record_prefers_the_slab_label_over_the_card_grade():
    # S7（變異測試活下來的）：評級盒標籤上讀到的分數優先，卡片上填的其次，這一筆舊的分數最後
    back = {"ok": False, "located": True, "candidates": [], "error": "照片不合格：解析度不夠（20 px/mm）", "slab": dict(LABEL_BACK), "in_slab": True}
    r = slab_result({"front": face([cand("c", 2.0, 2.0, 9.0)]), "back": back})
    r = dict(scan.rejudge(r), grade={"psa": 7, "company": "PSA", "cert": ""})
    card = {"id": "c001", "psa": {"grade": 8, "grader": "BGS", "source": "typed"}}
    rec = grade.calibration_record(r, card)
    assert rec["real"] == {"grader": "PSA", "grade": 10.0, "source": "label"} and rec["card_id"] == "c001"
    raw = dict(r, slab=None)
    assert grade.calibration_record(raw, card)["real"] == {"grader": "BGS", "grade": 8.0, "source": "typed"}
    assert grade.calibration_record(raw, None)["real"] == {"grader": "PSA", "grade": 7.0, "source": "typed"}


def test_nothing_found_where_the_photo_could_not_show_faint_whitening_is_not_clean():
    # 第 7 輪（E2）：SYL3 背面左下、右下角：沒找到磨白，但那裡要比同一邊白 31–37 ΔE 才會被判成白邊（淺色有花紋的背景），
    # 卡主確認的磨白最淡的是 13.1 ΔE：這種「沒找到」不是檢查過，寫「判不了有沒有磨白」，章的最低要算進去、不能說沒問題
    st = lambda need, wh=0.0: dict(zone(whitened=wh), need_de=need)
    f = face(zones={"BR": st(36.8), "BL": st(31.2), "TL": st(6.0), "TR": st(40.0, wh=1.9)})
    got = [(u["where"], u["why"]) for u in grade.unchecked(f)]
    assert got == [("TR", "faint"), ("BR", "faint"), ("BL", "faint")]     # 第 7d 輪：量到一點白但沒列成傷痕，照樣看不出淡的磨白
    tr = dict(f, candidates=grade.merge([[cand("tr", 62.0, 1.0, 9.0, where="TR")]]))
    assert [(u["where"], u["why"]) for u in grade.unchecked(tr)] == [("BR", "faint"), ("BL", "faint")]   # 那裡列出傷痕：照算；門檻低的角照樣是檢查過
    assert all(u["text"] == "這張照片在這裡看不出淡的磨白，判不了有沒有磨白" for u in grade.unchecked(f))
    v = judge({"front": face(), "back": f})["verdict"]
    assert v["state"] != "clear" and "看不出淡的磨白" in v["reason"]
    assert unfinished(v) and v["predicted"]["low"] is None                # 沒找到傷、又有角沒看清楚：照片不足，不給數字
    v = judge({"front": face(), "back": dict(f, candidates=grade.merge([[cand("c1", 1.0, 1.0, 12.0)]]))})["verdict"]
    assert v["state"] == "no10" and v["predicted"]["text"].startswith("最多")         # 有確定的傷：看不清楚的角沒有人判過，章只是上限（第 7e 輪 C-1）
    low = dict(face(), px_per_mm=18.0)                                     # 比量過的 20 px/mm 還低：整面寫解析度不夠
    assert {u["why"] for u in grade.unchecked(low)} == {"faint"} and grade.unchecked(low)[0]["text"] == "解析度不夠，判不了有沒有磨白"
    assert grade.unchecked(dict(face(), px_per_mm=22.0)) == []


# ---------------------------------------------------------------- 第 7c 輪：印刷瑕疵（出廠就有）是自己的一類

DOT = lambda cid="dot", x=57.5, w=0.93, size=0.96: cand(cid, x, 87.85, 6.0, zone="edge", where="bottom", w_mm=w, h_mm=0.24, size_mm=size)


def test_a_print_flaw_is_not_damage_and_caps_only_through_the_print_rule():
    clean = {"front": face(), "back": face([DOT()])}
    v = judge(clean)["verdict"]                                                   # 沒標：切邊的白邊，疑似傷痕要確認
    assert [b["id"] for b in v["blockers"]] == ["dot"] and v["state"] == "check" and not v["prints"]
    v = judge(clean, {"back": {"dot": "print"}})["verdict"]
    assert not (v["blockers"] or v["weak"] or v["stains"] or v["decisive"]) and [p["id"] for p in v["prints"]] == ["dot"]
    assert v["state"] == "clear" and v["sites"]["total"] == 0                     # 不是「要先確認」
    p = v["predicted"]
    assert (p["low"], p["high"], p["text"]) == (9, 10, "9–10")                    # 一處輕微的：10 有機會、9 有風險
    assert p["print_text"] == v["print"]["text"] and "10 有機會、9 有風險" in p["print_text"]
    assert grade.PRINT_UNCALIBRATED in p["print_text"] and any(grade.PRINT_UNCALIBRATED in b for b in p["basis"])
    assert v["reasons"][-1]["kind"] == "print" and v["reasons"][-1]["info"] and any(p["print_text"] == n for n in v["notes"])
    stamp = lambda cs, labs: judge({"front": face(), "back": face(cs)}, {"back": labs})["verdict"]
    two = stamp([DOT("d1", 20.0), DOT("d2", 40.0)], {"d1": "print", "d2": "print"})
    assert two["predicted"]["text"] == "8–9" and two["state"] == "no10" and two["reasons"][0]["kind"] == "print"
    assert two["code"] != "damage" and not two["decisive"] and two["headline"].startswith("上不了 PSA 10：有 2 處")
    assert stamp([DOT("d1", 20.0, 2.0, 2.0)], {"d1": "print"})["predicted"]["text"] == "8–9"              # 一處不算輕微、但小的
    assert stamp([DOT("d1", 20.0, 4.0, 4.0)], {"d1": "print"})["predicted"]["text"] == "7–8"              # 大的
    four = [DOT("d%d" % k, 10.0 + 10 * k) for k in range(4)]
    assert stamp(four, {c["id"]: "print" for c in four})["predicted"]["text"] == "7–8"                   # 超過三處
    # 有磨損的卡照舊由磨損決定：四個角磨白 6，加一處輕微的印刷瑕疵還是 6
    corners = [cand("c-" + k, 1.0 if k in ("TL", "BL") else 62.0, 1.0 if k in ("TL", "TR") else 87.0, 9.0, where=k) for k in grade.CORNERS]
    worn = stamp(corners + [DOT()], {"dot": "print"})
    assert worn["predicted"]["text"] == stamp(corners, {})["predicted"]["text"] == "6" and len(worn["decisive"]) == 4
    # 第 7c 輪審查：角上的磨白是磨損（PSA 寫的），不會是印刷瑕疵：舊的標記當成沒標，照樣是確定的磨白
    v = stamp(corners[:1], {"c-TL": "print"})
    assert [d["id"] for d in v["decisive"]] == ["c-TL"] and v["predicted"]["text"] == "8" and v["state"] == "no10" and not v["prints"]


def test_the_print_sentence_never_says_10_when_the_card_cannot_reach_10():
    # 第 7c 輪審查：四個角磨白（6）加一處輕微的印刷瑕疵：那一句不能說「10 有機會」，講分數由卡況決定、這一處不會再往下拉
    corners = [cand("c-" + k, 1.0 if k in ("TL", "BL") else 62.0, 1.0 if k in ("TL", "TR") else 87.0, 9.0, where=k) for k in grade.CORNERS]
    v = judge({"front": face(), "back": face(corners + [DOT()])}, {"back": {"dot": "print"}})["verdict"]
    p = v["predicted"]
    assert (p["low"], p["high"]) == (6, 6) and "10 有機會" not in p["print_text"] and "不會再往下拉" in p["print_text"]
    assert v["print"]["text"] == p["print_text"] and p["print_text"] in v["notes"] and p["print_text"] in p["basis"]
    assert not any("10 有機會" in x for x in v["notes"] + [r["text"] for r in v["reasons"]] + [i["text"] for i in v["note_items"]])
    # 只有那一處：照舊是「10 有機會、9 有風險」
    one = judge({"front": face(), "back": face([DOT()])}, {"back": {"dot": "print"}})["verdict"]
    assert one["predicted"]["high"] == 10 and "10 有機會、9 有風險" in one["predicted"]["print_text"]


def test_a_print_flaw_on_top_of_another_minor_flaw_is_two_flaws():
    # 第 7c 輪審查：PSA 9 只容許一項小瑕疵。一處很小的缺口（8–9）再加一處輕微的印刷瑕疵 → 最高 8（第 10 輪 Q-022：寫明是本專案的推論）
    nick = cand("n", 30.0, 0.05, 6.0, zone="edge", where="top", kind="edge nick", w_mm=0.4, h_mm=0.3, size_mm=0.4)
    st = lambda cs, labs, c=None: judge({"front": face(centering=c), "back": face(cs, centering=c)}, {"back": labs})["verdict"]
    assert st([nick], {"n": "damage"})["predicted"]["text"] == "8–9"
    v = st([nick, DOT()], {"n": "damage", "dot": "print"})
    assert v["predicted"]["text"] == "8" and "最高 8" in v["predicted"]["print_text"] and "10 有機會" not in v["predicted"]["print_text"]
    assert "本專案的推論" in v["predicted"]["print_text"] and "置中" not in v["predicted"]["print_text"]
    # 第 10 輪 Q-022：PSA 9 的置中是另外一句，不是那幾項小瑕疵之一：置中只到 9 加一處輕微的印刷瑕疵照 PSA 的文字還是 9（以前是 8）
    off = cen(left=40.0, top=50.0)                      # 60/40，在 9 的門檻上（量測誤差內 8–9）
    assert st([], {}, off)["predicted"]["text"] == st([DOT()], {"dot": "print"}, off)["predicted"]["text"] == "8–9"
    nine = cen(left=42.0, top=50.0)                     # 58/42：置中只到 9，離門檻夠遠
    assert st([], {}, nine)["predicted"]["text"] == "9"
    v = st([DOT()], {"dot": "print"}, nine)
    assert v["predicted"]["text"] == "9" and "由置中決定" in v["predicted"]["print_text"] and "加起來最高 8" not in v["predicted"]["print_text"]


def test_print_rule_boundaries_three_slight_and_slab_refs():
    stamp = lambda cs, labs: judge({"front": face(), "back": face(cs)}, {"back": labs})["verdict"]["predicted"]["text"]
    assert stamp([DOT("d", 20.0, 2.99, 2.99)], {"d": "print"}) == "8–9"                    # 小的：不到 3 mm
    assert stamp([DOT("d", 20.0, 3.0, 3.0)], {"d": "print"}) == "7–8"                      # 剛好 3 mm 算大的
    three = [DOT("d%d" % k, 10.0 + 15 * k) for k in range(3)]
    assert stamp(three, {c["id"]: "print" for c in three}) == "8–9"                      # 三處輕微的：最高 9
    # 隔著評級盒看到的候選標成印刷瑕疵：只供參考，不經過印刷瑕疵的上限
    ref = dict(DOT(), **{"class": "slab_ref"})
    v = judge({"front": face(), "back": face([ref])}, {"back": {"dot": "print"}})["verdict"]
    assert v["print"] is None and v["predicted"]["print_text"] is None and v["predicted"]["text"] == "10"


def test_a_print_label_is_refused_where_it_cannot_be_a_printing_flaw():
    # 第 7c 輪審查：角上的磨白／小缺口、壓痕、刮痕、摺痕、只有掃光看到的，都不會是印刷瑕疵
    assert grade.printable(DOT()) and grade.printable(cand("s", 20.0, 30.0, 4.0, cls="stain", zone="surface", where="surface", kind="white speck"))
    assert not grade.printable(cand("c", 1.0, 1.0, 9.0))
    assert not grade.printable(cand("c", 1.0, 1.0, 9.0, kind="edge nick"))
    assert not grade.printable(cand("n", 35.0, 1.5, 6.0, zone="border", where="top", kind="pressure mark / dent"))
    assert not grade.printable(cand("s", 30.0, 30.0, 6.0, zone="surface", where="surface", kind="scratch"))
    assert not grade.printable(dict(DOT(), source="sweep"))
    nail = dict(cand("nail", 35.0, 1.5, 6.0, zone="border", where="top", kind="pressure mark / dent"), source="sweep")
    v = judge({"front": face(), "back": face([nail])}, {"back": {"nail": "print"}})["verdict"]
    assert not v["prints"] and [b["id"] for b in v["blockers"]] == ["nail"]


def test_print_rule_sizes_are_measured_on_the_longest_side():
    one = lambda **k: grade.print_rule([("back", dict(DOT(), **k))])
    assert one()["low"] == 9 and one(w_mm=1.49, size_mm=1.49)["low"] == 9 and one(w_mm=1.5, size_mm=1.5)["high"] == 9
    assert one(w_mm=None, h_mm=None, size_mm=None)["high"] == 9                    # 量不到大小：當成小的，不當成輕微
    assert grade.print_rule([]) is None


# ---------------------------------------------------------------- 第 7d 輪：程式沒判的角你自己判、不叫人重拍、印刷瑕疵的收尾

def _texts(x, out=None):
    out = [] if out is None else out
    if isinstance(x, str):
        out.append(x)
    elif isinstance(x, dict):
        for v in x.values():
            _texts(v, out)
    elif isinstance(x, list):
        for v in x:
            _texts(v, out)
    return out


def test_owner_says_a_corner_has_whitening_and_it_counts_like_a_confirmed_corner():
    # 背面左上、右上角在反光裡（程式沒判）：你看放大圖說左上角有白邊 = 和你按了「是傷」的角磨白一樣算
    glare = {"TL": zone(judged=0.0), "TR": zone(judged=0.0)}
    faces = {"front": face(), "back": face(zones=glare)}
    v = judge(faces, {"back": {"corner:TL": "damage"}})["verdict"]
    assert {"face": "back", "id": "corner:TL", "why": "confirmed"} in v["decisive"]
    assert v["state"] == "no10" and v["psa_condition"]["cap"] is not None
    assert [u["where"] for u in v["unchecked"]["back"]] == ["TR"]                   # 左上角不再是沒看清楚
    one = v["psa_condition"]["cap"]
    # 正面右上角 = 背面左上角（同一個實體的角）：兩面都說有白邊只算一個角
    both = judge({"front": face(zones={"TR": zone(judged=0.0)}), "back": face(zones=glare)},
                 {"back": {"corner:TL": "damage"}, "front": {"corner:TR": "damage"}})["verdict"]
    assert both["psa_condition"]["cap"] == one and both["sites"]["decisive"] == 1
    asks = {(a["face"], a["where"]): a for a in v["corner_asks"]}
    assert asks[("back", "TL")]["value"] == "damage" and asks[("back", "TR")]["value"] is None
    assert asks[("back", "TR")]["key"] == "corner:TR" and (asks[("back", "TR")]["x_mm"], asks[("back", "TR")]["y_mm"]) == (63.0, 0.0)


def test_owner_says_a_corner_is_clean_and_it_counts_as_checked():
    # 背面左下角最外圈和背景分不開、右下角看不出淡的磨白，其他都乾淨：以前「照片不足」；你說兩個角都沒有 → 看不到阻礙
    zs = {"BL": zone(outer=0.9), "BR": dict(zone(), need_de=31.0)}
    faces = {"front": face(), "back": face(zones=zs)}
    assert unfinished(judge(faces)["verdict"])
    v = judge(faces, {"back": {"corner:BL": "not", "corner:BR": "not"}})["verdict"]
    assert v["state"] == "clear" and v["predicted"]["text"] == "10" and v["unchecked"]["back"] == []
    assert not any("沒看清楚" in t for t in _texts(v["reasons"]))
    # 只說了一個：另一個照舊沒看清楚
    v = judge(faces, {"back": {"corner:BL": "not"}})["verdict"]
    assert [u["where"] for u in v["unchecked"]["back"]] == ["BR"]


def test_owner_corner_labels_only_where_the_tool_did_not_judge():
    good = face(zones={"TL": zone(judged=0.0)})
    r = {"id": "x", "faces": {"front": face(), "back": dict(good, candidates=grade.merge([[cand("c", 62.0, 87.0, 9.0, where="BR")]]))},
         "labels": {}}
    scan._set_label(r, "back", "corner:TL", "not")
    assert r["labels"]["back"]["corner:TL"] == "not"
    for key, value, why in (("corner:TR", "not", "已經判過"), ("corner:BR", "damage", "已經找到確定的"),
                            ("corner:TL", "print", "有白邊"), ("corner:XX", "damage", "沒有這個角")):
        with pytest.raises(ValueError, match=why):
            scan._set_label(r, "back", key, value)
    scan._set_label(r, "back", "corner:TL", None)                                    # 取消一律可以
    assert "corner:TL" not in r["labels"]["back"]
    slab = dict(good, in_slab=True)
    assert "評級盒" in grade.corner_ask(slab, {}, "TL")
    assert "糊了" in grade.corner_ask(dict(good, damage_checked=False), {}, "TL")
    # 程式後來判得到這個角了（重算以後）：你說的「沒有」不再用；「有白邊」照算（你看過實體）
    later = {"id": "x", "faces": {"front": face(), "back": face()}, "labels": {"back": {"corner:TL": "not", "corner:BL": "damage"}}}
    v = grade.verdict(dict(later, caps=grade.caps(later["faces"])))
    assert [d["id"] for d in v["decisive"]] == ["corner:BL"]


def test_unseen_corners_ask_you_to_judge_the_closeup_and_never_to_change_the_background():
    zs = {"TL": zone(judged=0.0), "TR": zone(outer=0.9), "BL": zone(outer=0.9)}
    v = judge({"front": face(), "back": face(zones=zs, sweep=None)})["verdict"]       # 背面沒有掃光影片（第 9 輪：fixture 預設有）
    texts = _texts([v["headline"], v["reason"], v["reasons"], v["notes"]])
    assert not [t for t in texts if "背景再拍" in t or "換一個" in t or "要重拍" in t]
    lead = v["reasons"][0]["text"]
    assert lead.startswith("背面左上角、右上角、左下角這 3 個角沒看清楚（反光、最外圈和背景分不開）") and "按「有白邊」或「沒有」" in lead
    assert v["reasons"][0]["corners"] == ["TL", "TR", "BL"]
    assert "換個角度避開反光" in lead                                               # 沒有掃光影片：反光的那個角換個角度（反光會移開）
    swept = face(zones=zs)
    swept["sweep"] = {"ok": True, "quality": {"swept_fraction": 0.97}}
    v = judge({"front": face(), "back": swept})["verdict"]
    assert "影片畫面裡拖光看" in v["reasons"][0]["text"] and "換個角度" not in v["reasons"][0]["text"]


def test_an_edge_that_blends_into_the_background_says_which_part_was_not_looked_at():
    st = dict(zone(outer=0.9), inner_from_mm=0.02, inner_judged_fraction=0.8, need_de_inner=8.0)
    u = grade.unchecked(face(zones={"left": st}))
    assert u == [{"where": "left", "why": "outer", "text": "最外面一圈和背景分不開、沒檢查，再往內到 0.4 mm 有檢查"}]
    for no_inner in (dict(st, inner_from_mm=None), dict(st, inner_judged_fraction=0.3)):     # 內帶沒判到一半：不說裡面有檢查
        assert grade.unchecked(face(zones={"left": no_inner}))[0]["text"] == "最外圈約 0.4 mm 和背景分不開、沒檢查"
    for dull in (dict(st, need_de_inner=21.4), dict(st, need_de_inner=None)):          # c886 背面左下角：內帶要 21.4 ΔE 才看得到，不能說有檢查
        assert grade.unchecked(face(zones={"left": dull}))[0]["text"] == "最外面一圈和背景分不開、沒檢查，再往內也看不出淡的磨白"
    v = judge({"front": face(), "back": face(zones={"left": st})})["verdict"]
    assert "背面的左邊最外面一圈和背景分不開、沒檢查，再往內到 0.4 mm 有檢查" in v["reason"]
    assert "重拍" not in v["reason"] and "背景再拍" not in v["reason"]


def test_glare_and_art_notes_follow_the_sweep_video():
    # c886：正面照片 36% 反光、掃光影片掃過了：照片和影片各看了什麼都講，不叫人重拍；有影片就不叫人加拍
    # 第 13b 輪 Q-032：掃過 91%（閃膜不算在內）才算檢查過；不到九成的那句話在 test_r13b_measure
    shot = lambda swept: dict(face(glare=36.0), sweep={"ok": True, "quality": {"swept_fraction": swept, "foil_fraction": 0.05}} if swept else None)
    v = judge({"front": shot(0.91), "back": shot(0.97)})["verdict"]
    glare = [n for n in v["notes"] if "反光或閃膜擋住" in n]
    assert glare[0] == ("正面照片有 36% 被反光或閃膜擋住，照片在那裡沒有看磨白和白點；掃光影片掃過正面的 91%，"
                        "光掃過、沒有印刷圖案的地方壓痕和刮痕有檢查：白點在影片畫面裡拖光自己看")   # 舊的結果（沒有 glare_kinds、checkable_fraction）
    assert not [n for n in v["notes"] if "重拍" in n or "加拍掃光影片" in n]
    art = next(n for n in v["notes"] if n.startswith("卡面圖案區"))
    assert art.endswith("：掃光影片掃過正面的 91%，光掃過、沒有印刷圖案的地方壓痕和刮痕有檢查；掃光影片掃過背面的 97%，"
                        "光掃過、沒有印刷圖案的地方壓痕和刮痕有檢查：在影片畫面裡拖光自己看")
    v = judge({"front": shot(0.91), "back": shot(None)})["verdict"]
    art = next(n for n in v["notes"] if n.startswith("卡面圖案區"))
    assert "掃光影片掃過正面的 91%" in art and "背面加拍掃光影片" in art
    assert any(n.startswith("背面照片有 36% 被反光或閃膜擋住") and "換個角度避開反光" in n for n in v["notes"])


def test_sweep_sentence_never_says_more_than_the_border_check():
    """第 7f 輪：2bb3 背面一句說「掃光影片掃過背面的 100%」，旁邊的警告說下邊框（中間）沒有被反光掃到。比例無條件捨去，
    邊框檢查講出來的段（sweep 的 not_lit）在同一句點名。"""
    d = dict(face(), sweep={"ok": True, "quality": {"swept_fraction": 0.996, "not_lit": [
        {"side": "bottom", "from_mm": 24.0, "to_mm": 28.0, "reason": "never", "part": "下邊框（中間）"}]}})
    assert grade._sweep_did("back", d, 0.996) == "掃光影片掃過背面的 99%，光掃過、沒有印刷圖案的地方壓痕和刮痕有檢查；下邊框（中間）沒有檢查壓痕"
    d["sweep"]["quality"]["checkable_fraction"] = 0.4999
    assert grade._sweep_did("back", d, 0.996) == "掃光影片只在背面沒有印刷圖案的地方（約 49%）檢查了壓痕和刮痕，圖案上面的、最外圈 0.5 mm 的沒有檢查；下邊框（中間）沒有檢查壓痕"


def test_weak_candidates_never_send_you_to_reshoot():
    weak = cand("w", 30.0, 40.0, 2.4, zone="surface", where="surface", kind="scratch")
    v = judge({"front": face(), "back": face([weak])})["verdict"]
    texts = [t for t in _texts([v["reasons"], v["notes"], v["reason"]]) if "很弱的候選" in t]
    assert texts and not [t for t in texts if "重拍" in t]
    corner = cand("cw", 1.0, 1.0, 2.4)                                               # 太淡的角：依據裡也不叫人重拍
    p = judge({"front": face(), "back": face([corner, cand("c", 62.0, 87.0, 9.0, where="BR")])})["verdict"]["predicted"]
    assert any("太淡" in b for b in p["basis"]) and not [b for b in p["basis"] if "太淡" in b and "再拍" in b]


def test_the_reason_says_the_print_sentence_once_and_names_every_button():
    nick = cand("n", 30.0, 0.05, 6.0, zone="edge", where="top", kind="edge nick", w_mm=0.4, h_mm=0.3, size_mm=0.4)
    speck = cand("sp", 20.0, 30.0, 4.0, zone="surface", where="surface", kind="white speck")
    v = judge({"front": face(), "back": face([DOT(), nick, speck])}, {"back": {"dot": "print"}})["verdict"]
    assert v["print"] and v["print"]["text"] not in v["reason"]                     # 印刷瑕疵那一句有自己的一行
    assert any(r["kind"] == "print" for r in v["reasons"])
    assert "按「是傷」或「不是」" in v["reason"] and "「印刷瑕疵」" in v["reason"]   # 還沒標的白點可以是印刷瑕疵：三個都講
    v = judge({"front": face(), "back": face([cand("c", 62.0, 87.0, 2.5, where="BR")])})["verdict"]
    assert "按「是傷」或「不是」" in v["reason"] and "「印刷瑕疵」" not in v["reason"]   # 只有角上的磨白（不能是印刷）：不提


def test_print_flaws_are_counted_per_place_not_per_candidate():
    spot = cand("s", 20.0, 30.0, 4.0, cls="stain", zone="surface", where="surface", kind="white speck")
    twin = cand("t", 20.1, 30.0, 3.5, zone="surface", where="surface", kind="white speck")     # 同一個點：傷痕和污漬各一筆
    v = judge({"front": face(), "back": face([spot, twin])}, {"back": {"s": "print", "t": "print"}})["verdict"]
    assert v["print"]["n"] == 1 and "有 1 處" in v["print"]["text"]
    assert sorted(next(r for r in v["reasons"] if r["kind"] == "print")["ids"]) == ["s", "t"]


def test_every_candidate_says_whether_it_can_be_a_printing_flaw():
    nail = dict(cand("nail", 35.0, 1.5, 6.0, zone="border", where="top", kind="pressure mark / dent"), source="sweep")
    r = {"id": "x", "faces": {"front": face(), "back": face([DOT(), nail, cand("c", 1.0, 1.0, 9.0)])}, "labels": {}}
    scan.rejudge(r)
    got = {c["id"]: c["printable"] for c in r["faces"]["back"]["candidates"]}
    assert got == {"dot": True, "nail": False, "c": False}


def test_a_zone_whose_outer_band_was_not_judged_stays_unchecked_when_its_white_is_not_damage():
    # 內帶量到的白（whitened_mm）沒列成傷（印刷那裡的邊上小點，分數被壓到 3 以下）：最外圈沒判到，照舊沒看清楚，不能算檢查過
    st = dict(zone(whitened=1.5, outer=1.0), need_de=None)
    speck = cand("rim", 61.8, 1.2, 2.0, cls="unsure", where="TR", rim_speck=True)
    u = grade.unchecked(face(cands=[speck], zones={"TR": st}))
    assert [(x["where"], x["why"]) for x in u] == [("TR", "outer")]
    hit = cand("wear", 61.8, 1.2, 6.0, where="TR")
    assert grade.unchecked(face(cands=[hit], zones={"TR": st})) == []               # 那裡真的列出傷痕：不用再說


def test_the_psa_condition_basis_names_why_each_missed_corner_was_not_checked():
    sure = [("back", cand("br", 61.0, 86.0, 9.0, where="BR")), ("back", cand("tl", 1.0, 1.0, 9.0, where="TL"))]
    c = grade.psa_condition(sure, unchecked=[("back", "TR"), ("back", "BL")],               # c886：兩個角有傷、另外兩個沒看清楚
                            why={("back", "TR"): "最外圈和背景分不開", ("back", "BL"): "看不出淡的磨白"})
    line = next(b for b in c["basis"] if "沒有檢查到" in b)
    assert line == "背面右上角、背面左下角沒有檢查到（最外圈和背景分不開、看不出淡的磨白），沒算進去，實際可能更低"
    zs = {"TR": zone(outer=0.9), "BL": dict(zone(), need_de=30.0)}
    v = judge({"front": face(), "back": face(cands=[s[1] for s in sure], zones=zs)}, labels={"back": {"br": "damage", "tl": "damage"}})["verdict"]
    texts = _texts([v["psa_condition"]["basis"], v["reasons"], v["notes"], v["predicted"]])
    assert not [t for t in texts if "None" in t]
    assert any("沒有檢查到（最外圈和背景分不開、看不出淡的磨白）" in b for b in v["psa_condition"]["basis"])


# ---------------------------------------------------------------- 第 7e 輪：只看到一次的小白點收成一行、照片沒檢查到的講清楚、你自己判的角

SPECK = lambda cid, x, y, iso=True, veil=False, **k: cand(cid, x, y, 3.0, cls="unsure", zone="border", where="right", kind="white speck",
                                                           small_speck=True, speck_mm=0.4, speck_isolated=iso, **dict({"in_band_veil": True} if veil else {}, **k))


def test_once_seen_small_specks_fold_into_one_line_and_never_move_the_grade():
    specks = [SPECK("lone", 61.0, 20.0), SPECK("glint", 61.5, 40.0, iso=False, veil=True), SPECK("pair", 61.2, 70.0, iso=False)]
    stain = cand("st", 30.0, 40.0, 4.0, cls="stain", zone="surface", where="surface", kind="dark mark")
    faces = {"front": face(), "back": face(specks + [stain, cand("c", 62.0, 87.0, 9.0, where="BR")])}
    v = judge(faces)["verdict"]
    assert sorted(s["id"] for s in v["stains"]) == ["pair", "st"]                # 擠在一起、又不在反光裡的不收；污漬照舊
    assert v["dust"]["n"] == 2 and sorted(d["id"] for d in v["dust"]["items"]) == ["glint", "lone"]
    assert v["dust"]["text"] == "另有 2 個小白點只在這張照片看到，多半是灰塵或反光的亮點：把灰塵吹掉再掃一次，還在的才會列出來"
    assert v["dust"]["text"] in v["notes"] and any("2 處疑似污漬" in n for n in v["notes"])
    assert any("2 個像灰塵的小點先收起來" in b and "不算進「最低」" in b for b in v["predicted"]["basis"])
    plain = {f: dict(d, candidates=[{k: x for k, x in c.items() if k not in ("small_speck", "speck_isolated", "in_band_veil")}
                                    for c in d["candidates"]]) for f, d in faces.items()}
    w = judge(plain)["verdict"]
    assert w["dust"] is None and len(w["stains"]) == 4
    keys = ("low", "high", "text", "worst", "worst_text")
    assert {k: v["predicted"][k] for k in keys} == {k: w["predicted"][k] for k in keys} and v["state"] == w["state"]
    v = judge(faces, {"back": {"lone": "damage", "glint": "not"}})["verdict"]   # 標過的不收：是傷照算，不是就不算
    assert "lone" in [b["id"] for b in v["blockers"]] and v["dust"] is None
    only = judge({"front": face(), "back": face([SPECK("lone", 61.0, 20.0)])})["verdict"]
    assert only["dust"]["text"].endswith("多半是灰塵：把灰塵吹掉再掃一次，還在的才會列出來") and not only["stains"]
    # c886 正面上框：白霧裡的小黑點也收（亮的反光裡灰塵看起來是黑的）；不在白霧裡的小黑點照舊列
    dark = lambda cid, x, veil: cand(cid, x, 0.3, 2.2, cls="unsure", zone="border", where="top", kind="dark speck", in_band_veil=veil)
    v = judge({"front": face([dark("d1", 59.4, True), dark("d2", 20.0, False)]), "back": face()})["verdict"]
    assert [d["id"] for d in v["dust"]["items"]] == ["d1"] and [s["id"] for s in v["stains"]] == ["d2"]
    assert v["dust"]["text"].startswith("另有 1 個小點只在這張照片看到")                # 不全是白點：不寫「白點」
    # 隔著評級盒的小白點（只供參考）一樣收成一行，不在「只供參考」的清單裡
    slab = dict(SPECK("s1", 1.0, 40.0), **{"class": "slab_ref", "class_was": "unsure"})
    r = judge({"front": face(), "back": face([slab])})
    assert [d["id"] for d in r["verdict"]["dust"]["items"]] == ["s1"]
    assert r["verdict"]["dust"]["text"] == "另有 1 個隔著評級盒看到的小白點只在這張照片看到，多半是塑膠上的灰塵：收起來不列，不用再拍"


def test_photo_mask_text_says_what_the_photo_missed_what_the_sweep_checked_and_what_to_do():
    def shot(kinds, swept=None, capped=False):
        d = face(glare=24.0)
        d["zones"]["glare_kinds"] = kinds
        d["zones"]["findable"] = {"fine_capped": capped}
        d["sweep"] = {"ok": True, "quality": {"swept_fraction": swept, "foil_fraction": 0.05, "checkable_fraction": swept * 0.3}} if swept else None
        return d
    texture = {"clipped": 0.0, "bright": 10.0, "texture": 300.0, "foil": 0.0}
    bright = {"clipped": 50.0, "bright": 300.0, "texture": 10.0, "foil": 0.0}
    v = judge({"front": shot(texture), "back": shot(bright)})["verdict"]
    note = lambda f: next(n for n in v["notes"] if n.startswith(f + "照片有 24%"))
    assert note("正面") == ("正面照片有 24% 的地方就算有露出白紙的小白點也看不出來（印刷網點或閃膜顆粒太粗、太亮（反光）），照片在那裡沒有看白點和磨白；"
                          "其他地方很淡、很小的白點也可能漏掉："
                          "加拍掃光影片，光掃過的地方壓痕和刮痕就有檢查，白點也能在影片畫面裡拖光看")
    assert note("背面").endswith("；或換個角度避開反光再拍一張") and "過曝成全白" in note("背面")   # 換角度只對反光有用
    v = judge({"front": shot(texture, 0.91, capped=True), "back": shot(bright, 0.97)})["verdict"]
    # 第 7e 輪審查：掃光只判沒有印刷圖案的地方（checkable_fraction），不能寫成光掃過的地方都檢查了
    assert note("正面").endswith("；掃光影片只在正面沒有印刷圖案的地方（約 27%）檢查了壓痕和刮痕，圖案上面的、最外圈 0.5 mm 的沒有檢查：白點在影片畫面裡拖光自己看")
    assert "正面照片上像小點的東西太多（多半是印刷網點），只看了最明顯的一部分，其他的小白點沒有檢查" in v["notes"]
    art = next(n for n in v["notes"] if n.startswith("卡面圖案區"))
    assert "掃光影片只在正面沒有印刷圖案的地方（約 27%）檢查了壓痕和刮痕" in art and "背面沒有印刷圖案的地方（約 29%）" in art
    import re
    assert all(int(n) <= 29 for n in re.findall(r"(\d+)%", art))                    # 說檢查了多少，不會比掃光真的判的還多
    assert "91%" not in art and "97%" not in art
    clean = judge({"front": face(), "back": face()})["verdict"]
    assert clean["state"] == "clear" and grade.NOT_CLEAN_TEXT in clean["reason"] and "照片檢查得到的地方沒有找到傷痕候選" in clean["reason"]
    texts = _texts([v["notes"], v["reason"], v["reasons"], clean["reason"]])
    assert not [t for t in texts if any(w in t for w in ("桌", "燈", "房間", "背景再拍", "買"))]


def test_a_stale_no_label_is_ignored_once_a_rerun_judged_the_corner():
    # 你說左上角「沒有」（那時反光）；重算以後程式看清楚了、還找到確定的磨白：你的「沒有」不用、磨白照算
    tl = cand("tl", 1.0, 1.0, 8.0, where="TL")
    v = judge({"front": face(), "back": face([tl])}, {"back": {"corner:TL": "not"}})["verdict"]
    assert {"face": "back", "id": "tl", "why": "corner"} in v["decisive"] and v["state"] == "no10"
    assert not any(a["where"] == "TL" and a["face"] == "back" for a in v["corner_asks"])
    assert grade.with_owner({"faces": {"back": face([tl])}, "labels": {"back": {"corner:TL": "not"}}})["faces"]["back"].get("owner_corners") is None


def test_tool_damage_and_your_whitening_label_on_the_same_corner_count_once():
    br = cand("br", 62.0, 87.0, 8.0, where="BR")
    one = judge({"front": face(), "back": face([br])})["verdict"]
    both = judge({"front": face(), "back": face([br])}, {"back": {"corner:BR": "damage"}})["verdict"]
    assert [d["id"] for d in both["decisive"]] == ["br"] and both["sites"]["decisive"] == 1
    assert both["psa_condition"]["cap"] == one["psa_condition"]["cap"] and both["predicted"]["text"] == one["predicted"]["text"]


def test_the_reason_names_the_corner_buttons_and_glare_without_a_sweep_gets_the_angle_tip():
    zs = {"TL": zone(judged=0.0), "TR": zone(judged=0.0)}
    v = judge({"front": face(), "back": face([cand("x", 30.0, 40.0, 4.0, zone="surface", where="surface", kind="scratch")], zones=zs,
                                            sweep=None)})["verdict"]   # 背面沒有掃光影片（第 9 輪：fixture 預設有）
    assert v["reason"].endswith("看每一處的放大圖，按「是傷」或「不是」；沒看清楚的角按「有白邊」或「沒有」")
    assert "換個角度避開反光再拍一張" in v["reasons"][0]["text"]



def test_a_label_whose_candidate_merged_into_another_after_a_rerun_moves_to_it():
    # 你按了「是傷」的候選，重算後和同一個東西的另一個來源合成一筆（id 換了）：標記搬過去照樣算
    nail = dict(cand("sweep-back-border-x350-y015", 35.0, 1.5, 6.4, zone="border", where="top", kind="pressure mark / dent",
                     w_mm=3.7, h_mm=0.75), source="sweep")
    far = cand("border-left-x014-y460", 1.4, 46.0, 3.5, zone="border", where="left", kind="pressure mark / line")
    line = cand("border-top-x352-y014", 35.2, 1.4, 7.3, zone="border", where="top", kind="scratch-like line", w_mm=3.9, h_mm=0.6)
    old = {"faces": {"back": face([nail, dict(far, id="border-left-x014-y999", y_mm=99.9)])}}
    now = {"front": face(), "back": face([line, nail, far])}                     # merge 把 nail 併進 line（中心在線的外框裡）
    assert [c["id"] for c in now["back"]["candidates"]] == ["border-top-x352-y014", "border-left-x014-y460"]
    assert now["back"]["candidates"][0]["kind"] == "pressure mark / dent"         # 掃光看到的是壓痕：照壓痕講
    labels = {"back": {"sweep-back-border-x350-y015": "damage", "border-left-x014-y999": "not", "corner:TL": "not"}}
    got = scan.keep_labels(old, now, labels)
    assert got == {"back": {"border-top-x352-y014": "damage", "border-left-x014-y999": "not", "corner:TL": "not"}}   # 位置對不上的照舊留著
    v = judge(now, got)["verdict"]
    assert {"face": "back", "id": "border-top-x352-y014", "why": "confirmed"} in v["decisive"]
    mine = {"back": {"border-top-x352-y014": "not", "sweep-back-border-x350-y015": "damage"}}
    assert scan.keep_labels(old, now, mine) == mine                                 # 那一筆自己有標記：照你在它身上按的


def test_a_long_photo_line_does_not_swallow_the_next_dent_segment():
    # d880 背面（第 7e 輪審查）：4.35 mm 的線（28.2–32.6 mm，上框沒找到所以是卡面）把 29.4 和 35.0 兩段掃光壓痕都合掉，
    # 35.0 那一段（你按了「是傷」）的位置就不見了。中心不在線的外框裡的那一段要自己留著；合進去的那段照壓痕、照上邊講
    seg = lambda cid, x, w, s: dict(cand(cid, x, 1.5, s, zone="border", where="top", kind="pressure mark / dent", w_mm=w, h_mm=0.8), source="sweep")
    line = cand("surface-top-x304-y019", 30.38, 1.95, 7.28, zone="surface", where="top", kind="scratch-like line", w_mm=4.35, h_mm=1.22)
    now = {"front": face(), "back": face([line, seg("sweep-back-border-x350-y015", 34.97, 3.62, 6.45), seg("sweep-back-border-x294-y021", 29.38, 2.94, 5.43)])}
    got = {c["id"]: c for c in now["back"]["candidates"]}
    assert set(got) == {"surface-top-x304-y019", "sweep-back-border-x350-y015"}
    assert got["surface-top-x304-y019"]["kind"] == "pressure mark / dent" and got["surface-top-x304-y019"]["zone"] == "border"
    assert got["surface-top-x304-y019"]["where_zh"].startswith("上邊")
    # 合進去以後位置和大小照掃光的壓痕（29.38、寬 2.94）：照片的線比較長，整張卡合起來時才不會把 35.0 那一段連成同一處
    m = got["surface-top-x304-y019"]
    assert (m["x_mm"], m["y_mm"], m["w_mm"], m["h_mm"]) == (29.38, 1.5, 2.94, 0.8)
    assert not grade.same_place(m, got["sweep-back-border-x350-y015"], grade.PAIR_TOL_MM)
    labels = {"back": {"sweep-back-border-x350-y015": "damage"}}
    old = {"faces": {"back": face([seg("sweep-back-border-x350-y015", 34.97, 3.62, 6.45)])}}
    assert scan.keep_labels(old, now, labels) == labels                             # 那一段還在：標記不用搬


def test_a_label_only_moves_to_the_same_class_and_kind():
    # 第 7e 輪審查（probe_keep）：污漬的「不是」不能搬到一條傷痕線上；印刷白點的「印刷瑕疵」不能搬到旁邊的切邊缺口上
    c = lambda i, cls, kind, x, y, w, h: {"id": i, "class": cls, "kind": kind, "x_mm": x, "y_mm": y, "w_mm": w, "h_mm": h}
    old = {"faces": {"back": {"candidates": [c("border-top-x300-y020", "stain", "discoloured area", 30.0, 2.0, 1.5, 1.0)]}}}
    now = {"back": {"candidates": [c("surface-top-x303-y019", "damage", "scratch-like line", 30.3, 1.9, 3.0, 1.2)]}}
    lab = {"back": {"border-top-x300-y020": "not"}}
    assert scan.keep_labels(old, now, lab) == lab
    old = {"faces": {"back": {"candidates": [c("edge-bottom-x575-y879", "damage", "whitening", 57.5, 87.9, 0.4, 0.3)]}}}
    now = {"back": {"candidates": [c("edge-bottom-x583-y880", "damage", "edge nick", 58.3, 88.0, 0.5, 0.3)]}}
    lab = {"back": {"edge-bottom-x575-y879": "print"}}
    assert scan.keep_labels(old, now, lab) == lab
    now = {"back": {"candidates": [c("edge-bottom-x576-y879", "damage", "edge nick", 57.6, 87.9, 0.5, 0.3)]}}   # 同一個點（外框蓋住原本的中心）：照搬
    assert scan.keep_labels(old, now, lab) == {"back": {"edge-bottom-x576-y879": "print"}}


def test_care_advice_needs_no_extra_hardware():
    # 第 7e 輪 L-4：卡主不接受「買筆燈、放大鏡」這種建議；眼睛、再拍一次可以。第 10 輪修復 R1-1：手機的手電筒也不叫了（K-001）
    from tcg_grader import care
    for key, e in care.load().items():
        text = json.dumps(e, ensure_ascii=False)
        assert not any(w in text for w in ("筆燈", "放大鏡", "手電筒", "顯微鏡")), (key, text)


def test_run_moves_your_label_to_the_same_mark_after_a_rerun(tmp_path, monkeypatch):
    # 第 7e 輪（d880 背面）：你按了「是傷」的指甲壓痕（掃光看到的 35.0, 1.5 mm），重算以後和照片那一筆合在一起、id 換了：
    # scan.run 要把標記搬到同一個東西現在的那一筆（keep_labels），不然標記掉了、分數從 7 變 8
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    (store.path(sid) / "upload" / "back.jpg").write_bytes(b"x")
    dent = lambda cid, x: cand(cid, x, 1.5, 2.5, zone="border", where="top", kind="pressure mark / dent", w_mm=3.6, h_mm=0.75)
    store.save(sid, {"id": sid, "status": "done", "faces": {"back": face([dent("sweep-back-border-x350-y015", 35.0)])},
                     "labels": {"back": {"sweep-back-border-x350-y015": "damage"}}})
    monkeypatch.setattr(scan, "analyse_face", lambda *a, **k: face([dent("border-top-x351-y015", 35.1)]))
    monkeypatch.setattr(scan, "auto_previous", lambda *a, **k: (None, None))
    r = scan.run(sid)
    assert r["labels"]["back"] == {"border-top-x351-y015": "damage"}
    assert [b["id"] for b in r["verdict"]["blockers"] if b["confirmed"]] == ["border-top-x351-y015"]


def test_the_back_model_gate_measures_the_old_texture_mask_not_the_new_glare_mask(tmp_path, monkeypatch):
    # 第 7e 輪 P-2：MODEL_MAX_GLARE 的 10% 是舊遮罩（紋理粗的地方）量出來的；新的 glare_grid 是「看不看得出 0.3 mm 白點」，
    # 461a 背面 2.3% → 16.4%、2651 15.3% → 7.7%：換遮罩比，加不加進背面模型就和以前不一樣。門檻照舊用 texture_grid
    monkeypatch.setattr(store, "ROOT", tmp_path)
    sid = store.new_id()
    for sub in ("img", "crop"):
        (store.path(sid) / sub).mkdir(exist_ok=True)
    photo = store.path(sid) / "upload" / "back.jpg"
    photo.write_bytes(jpeg(synthetic_back()))
    monkeypatch.setattr(scan.slab, "info", lambda rgb, loc: None)
    monkeypatch.setattr(scan, "_identify", lambda rgb, loc: {"face": "back", "back_design": "pokemon-en", "upside_down": False, "confidence": 0.9})
    monkeypatch.setattr(scan.reference, "compare", lambda rgb, loc: (_ for _ in ()).throw(RuntimeError("沒有參考")))
    added = []
    monkeypatch.setattr(scan.reference, "update_back_model", lambda rgb, loc, cid: added.append(cid) or {"added": True})
    real = scan.damage.detect
    for glare_rows, texture_rows, ok in ((20, 0, True), (0, 20, False)):     # 88 列裡 20 列 = 23%
        def fake(rgb, loc, face=None, g=glare_rows, t=texture_rows):
            out = real(rgb, loc, face)
            for key, n in (("glare_grid", g), ("texture_grid", t)):
                grid = np.zeros((88, 63), np.uint8)
                grid[:n] = 1
                out["zones"][key] = grid
            return out
        monkeypatch.setattr(scan.damage, "detect", fake)
        added.clear()
        d = scan.analyse_face(photo, "back", None, store.path(sid), card_id="made-up-1")
        assert d["ok"] and bool(added) == ok, (glare_rows, texture_rows, d["back_model"])
        assert d["glare_percent"] == pytest.approx(100 * glare_rows / 88)
        if not ok:
            # 第 7e 輪第三次修 R-3：頁面上另有「看不出小白點」的比例，這一句不再給百分比（兩個數字量的東西不一樣），數字留在資料裡
            assert "紋理太粗" in d["back_model"]["why"] and "%" not in d["back_model"]["why"]
            assert d["back_model"]["texture_percent"] == pytest.approx(100 * 20 / 88, abs=0.1)
