"""第 9 輪：外部 QA 第 5 輪的 Q-014（掃光影片打得開不等於壓痕檢查過）、Q-015（兩張照片不等於壓痕檢查過，和第二張照片放在掃光那一格整次掃描失敗）。
重現的起點在 out/build/qa2/q014_cross（synth_x.py、test_pin_x.py）和 q015_cross（e2_pipeline.py）。全部用合成的影片和照片，不碰真的 out/scans。"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import synth
import test_sweep as T
from test_cards import root  # noqa: F401  （test_qa_verdict 要的 fixture）
from test_qa_verdict import cand, cen, face, result
from tcg_grader import damage, grade, scan, sweep

HERE = Path(__file__).resolve().parent
GOOD = {"ok": True, "kind": "video", "frames_used": 64,                 # 一段正常的掃光（卡主的 19 段都是 63–64 格）
        "quality": {"frames_used": 64, "swept_fraction": 0.95, "checkable_fraction": 0.6, "not_lit": []}}
THIN = "正面的掃光影片只有 7 格可以用：壓痕、指甲痕這一面沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）"
TWO = "正面拍了兩張照片、沒有掃光影片：兩張的光線有沒有不同沒有量，壓痕、指甲痕不算檢查過，要加拍一段掃光影片"


@pytest.fixture(scope="module")
def summ():
    """同一張合成卡（邊框上一條 10 µm 的刮痕、一個 80 µm 的凹痕）7 格和 8 格的掃光：sweep.analyse 全程跑，
    再經過 scan._sweep 變成存進 result.json 的那一份摘要（7 格：不列任何候選；8 格：列了，但只掃到一小部分）。"""
    cv2.setNumThreads(1)
    rng = np.random.default_rng(11)
    card = T.make_card(rng)
    height = T.scratch(30.0, 1.5, 5.0, 8.0, 10.0) + T.dent(32.0, 60.0, 80.0, 1.5)
    flat = T.render_sweep(card, np.zeros((T.H, T.W), np.float32), [(-200.0, -200.0)], rng, grain=0.0)[0]
    photo, corners = T.to_camera(flat, np.random.default_rng(2), size=(2300, 1700), ppm=24.0, tilt=0.0)
    real, out = sweep.analyse, {}
    with pytest.MonkeyPatch.context() as mp:
        for n in (7, 8):
            r = np.random.default_rng(99)
            frames = [T.to_camera(f, r)[0] for f in T.render_sweep(card, height, T.sweep_path(n), r)]
            res = real(frames, reference={"image": photo, "corners": corners}, face="front")
            mp.setattr(sweep, "analyse", lambda *a, _res=res, **k: _res)
            s, _ = scan._sweep("x.mov", np.zeros((4, 4, 3), np.float32), {"corners": None}, "front")
            out[n] = json.loads(json.dumps(s, default=float))      # 和存進 result.json 的一樣（numpy 的數字變成一般的數字）
    return out


def texts_of(v):
    return [n["text"] for n in v["note_items"]] + list(v["predicted"]["basis"]) + [x["text"] for x in v["reasons"]]


def claims_front_checked(t):
    return "正面沒有印刷圖案的地方" in t or "掃光影片掃過正面" in t   # _sweep_did 講「檢查了」的兩種說法


# ---------------------------------------------------------------- Q-014：格數太少的掃光不算檢查過壓痕

def test_q014_a_7_frame_sweep_is_not_a_dent_check(summ):
    s7 = summ[7]
    assert s7["ok"] and s7["frames_used"] == 7 and s7["frames_used"] < sweep.MIN_FRAMES   # 影片打得開，只是格數太少
    faces = {"front": dict(face(), sweep=s7), "back": dict(face(), sweep=GOOD)}
    assert grade.no_dent_check(faces, list(faces)) == ["front"]
    r = result("20990101-000001-aa01", faces)
    v, p = r["verdict"], r["verdict"]["predicted"]
    assert THIN in [x["text"] for x in v["reasons"]] and THIN in [n["text"] for n in v["note_items"]]
    assert not any(claims_front_checked(t) for t in texts_of(v)), texts_of(v)
    assert p["low"] == 10 and p["worst"] < 10                                      # 乾淨的卡：壓痕的假設回到「最低」那一行
    assert any(b.startswith("疑似的也算進去，最低") and "正面的掃光影片只有 7 格可以用，壓痕沒檢查，當成可能有壓痕" in b for b in p["basis"]), p["basis"]
    m = grade.card_merge([(r["id"], r)])
    assert m["unchecked_text"] == THIN
    assert not any(claims_front_checked(t) for t in [m["dent_coverage_text"] or ""] + m["predicted"]["basis"] + m["notes"])


def test_q014_an_8_frame_sweep_is_a_dent_check(summ):
    # 第 10 輪 Q-019：這段合成的 8 格只掃到卡面約 4 成（sweep_partial），整面算壓痕沒檢查；格數那一條不變：同樣 8 格、掃滿九成以上就算檢查過
    assert grade.sweep_used(dict(face(), sweep=summ[8])) and grade.sweep_partial(dict(face(), sweep=summ[8]))
    full8 = dict(summ[8], quality=dict(summ[8]["quality"], swept_fraction=0.95))
    faces = {"front": dict(face(), sweep=full8), "back": dict(face(), sweep=GOOD)}
    assert grade.no_dent_check(faces, list(faces)) == []
    r = result("20990101-000001-aa01", faces)
    v, p = r["verdict"], r["verdict"]["predicted"]
    assert not any("掃光影片只有" in t or "沒有掃光影片" in t or "壓痕沒檢查" in t for t in texts_of(v)), texts_of(v)
    assert p["worst"] == p["low"] == 10 and p["worst_text"] is None
    assert grade.card_merge([(r["id"], r)])["unchecked_text"] is None


def test_q014_a_thin_scan_and_a_full_scan_of_the_same_face_count_as_checked(summ):
    thin = result("20990101-000001-aa01", {"front": dict(face(), sweep=summ[7]), "back": dict(face(), sweep=GOOD)})
    full = result("20990101-000002-aa02", {"front": dict(face(), sweep=GOOD), "back": dict(face(), sweep=GOOD)})
    for pair in ([thin, full], [full, thin]):
        m = grade.card_merge([(r["id"], r) for r in pair])
        assert m["unchecked_text"] is None and m["predicted"]["worst"] == 10, m["predicted"]
    # 兩次都只有 7 格：整張卡照樣講格數太少（不說成「沒有掃光影片」）
    thin2 = result("20990101-000003-aa03", {"front": dict(face(), sweep=summ[7]), "back": dict(face(), sweep=GOOD)})
    assert grade.card_merge([(thin["id"], thin), (thin2["id"], thin2)])["unchecked_text"] == THIN
    # 一次 7 格、一次沒有掃光：還是格數太少那一句
    none = result("20990101-000004-aa04", {"front": face(sweep=False), "back": dict(face(), sweep=GOOD)})
    assert grade.card_merge([(none["id"], none), (thin["id"], thin)])["unchecked_text"] == THIN


def test_q014_an_old_result_without_frames_used_is_unchanged():
    old = {"ok": True, "quality": {"swept_fraction": 0.95, "checkable_fraction": 0.6}}   # 以前的結果、card_merge 合起來的那一面：沒有記格數
    a = result("20990101-000001-aa01", {"front": dict(face(), sweep=old), "back": dict(face(), sweep=old)})
    b = result("20990101-000002-aa02", {"front": dict(face(), sweep=GOOD), "back": dict(face(), sweep=GOOD)})
    assert grade.no_dent_check(a["faces"], ["front", "back"]) == [] and grade.sweep_used(a["faces"]["front"])
    assert a["verdict"] == b["verdict"]
    for r in (a, b):
        assert grade.card_merge([(r["id"], r)])["unchecked_text"] is None


def test_q014_the_card_says_how_much_the_best_sweep_checked(summ):
    s8 = summ[8]
    q = s8["quality"]
    pct = int(100 * min(q["checkable_fraction"], q["swept_fraction"]))
    assert q["not_lit"] and pct < 30                                              # 8 格：只掃到一小部分，沒掃到的邊框段有點名
    r = result("20990101-000001-aa01", {"front": dict(face(), sweep=s8), "back": dict(face(), sweep=GOOD)})
    m = grade.card_merge([(r["id"], r)])
    d = m["dent_coverage_text"]
    label = grade._scan_label(r, 1)
    want = "正面檢查得最多的是%s：%s" % (label, grade._sweep_did("front", r["faces"]["front"], q["swept_fraction"]))
    assert d.startswith(want + "。背面檢查得最多的是%s：掃光影片只在背面沒有印刷圖案的地方（約 60%%）" % label), d
    assert "掃光影片只在正面沒有印刷圖案的地方（約 %d%%）檢查了壓痕和刮痕" % pct in d and q["not_lit"][0]["part"] in d
    # 第 10 輪 Q-019：這段只掃過卡面約 4 成（不到 sweep.MIN_COVERED）：整張卡講壓痕沒檢查（以前是 None）
    cov = int(100 * min(1.0, q["swept_fraction"] + q["foil_fraction"]))
    assert m["unchecked_text"] == "正面的掃光影片反光只掃過約 %d%%：沒掃到的地方壓痕、指甲痕沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）" % cov
    assert any(want.split("：", 1)[1] in t for t in r["verdict"]["notes"])        # 單次的那一句照舊
    # 兩次掃描：用 checkable_fraction 最高的那一次（第 2 次 30%），講是哪一次
    more = dict(GOOD, quality=dict(GOOD["quality"], checkable_fraction=0.3, swept_fraction=0.9))
    r2 = result("20990101-000002-aa02", {"front": dict(face(), sweep=more), "back": dict(face(), sweep=GOOD)})
    d2 = grade.card_merge([(r["id"], r), (r2["id"], r2)])["dent_coverage_text"]
    assert d2.startswith("正面檢查得最多的是%s：掃光影片只在正面沒有印刷圖案的地方（約 30%%）" % grade._scan_label(r2, 2)), d2
    # 沒有一面有能用的掃光：null
    n = result("20990101-000003-aa03", {"front": dict(face(), sweep=summ[7]), "back": face(sweep=False)})
    assert grade.card_merge([(n["id"], n)])["dent_coverage_text"] is None


# ---------------------------------------------------------------- Q-015：兩張照片不算檢查過壓痕

def test_q015_two_photos_without_a_sweep_are_not_a_dent_check():
    one = result("20990101-000001-aa01", {"front": face(sweep=False), "back": dict(face(), sweep=GOOD)})
    two = result("20990101-000002-aa02", {"front": dict(face(sweep=False), shots=2), "back": dict(face(), sweep=GOOD)})
    v = two["verdict"]
    assert grade.no_dent_check(two["faces"], ["front", "back"]) == ["front"]
    assert TWO in [x["text"] for x in v["reasons"]] and not any("單張照片看不到" in t for t in texts_of(v))
    assert v["predicted"]["worst"] == one["verdict"]["predicted"]["worst"] < 10   # 多拍一張照片，「最低」不會從 7 跳回 10
    assert grade.card_merge([(two["id"], two)])["unchecked_text"] == TWO
    both = result("20990101-000003-aa03", {"front": dict(face(sweep=False), shots=2), "back": dict(face(sweep=False), shots=2)})
    assert grade.card_merge([(both["id"], both)])["unchecked_text"] == (
        "正面、背面拍了兩張照片、沒有掃光影片：兩張的光線有沒有不同沒有量，壓痕、指甲痕不算檢查過，要加拍一段掃光影片")


def test_q015b_two_photos_carry_findable_and_a_place_is_capped_when_either_is():
    a = {"speck_fraction": 0.5, "fine_capped": True, "capped": 4, "surface_lines": True}
    b = {"speck_fraction": 0.2, "fine_capped": False, "capped": 0, "surface_lines": False}
    # 第 9 輪審查 R1-3：有一張超過上限就算「後面的沒有看」（另一張沒超過不代表看過那些只在這一張的小白點）；沒列出來的個數取比較多的那一張
    assert damage._pair_findable(a, b) == dict(a, fine_capped=True, capped=4)       # 比例照第一張（輸出的座標是第一張的）
    assert damage._pair_findable(b, a) == dict(b, fine_capped=True, capped=4)       # 比例照第一張：換過來就是 b 的
    assert damage._pair_findable(a, dict(b, fine_capped=True, capped=9)) == dict(a, fine_capped=True, capped=9)
    assert damage._pair_findable(b, dict(b, speck_fraction=0.9)) == dict(b, fine_capped=False, capped=0)


def test_r9_review_r1_3_detect_pair_takes_the_ratios_from_the_first_shot(monkeypatch):
    """R1-3：detect_pair 的 findable 比例照第一張（輸出的卡片座標是第一張的），上限照 _pair_findable 合。"""
    zone = {"whitened_mm": 0.0, "judged_fraction": 1.0, "outer_unjudged_fraction": 0.0}
    def fake(rgb, loc, face=None):
        g = [[0] * 4 for _ in range(4)]
        return {"candidates": [], "stains": [], "unjudged": [],
                "zones": {"glare_grid": g, "texture_grid": g, "corners": {c: dict(zone) for c in grade.CORNERS},
                          "edges": {e: dict(zone) for e in grade.SIDES}, "border_mm": 3.0, "glare": {},
                          "findable": {"speck_fraction": rgb, "fine_capped": rgb == "A", "capped": 3 if rgb == "A" else 0}},
                "summary": {"px_per_mm": 24.0, "notes": [], "full_art": False}}
    monkeypatch.setattr(damage, "detect", fake)
    monkeypatch.setattr(damage, "_turned", lambda *a: False)
    assert damage.detect_pair("A", None, "B", None)["zones"]["findable"] == {"speck_fraction": "A", "fine_capped": True, "capped": 3}
    assert damage.detect_pair("B", None, "A", None)["zones"]["findable"] == {"speck_fraction": "B", "fine_capped": True, "capped": 3}


PPM, SCENE = 24.0, (2900, 2300)


def _photo(tex, al, seed):
    return synth.render(tex, al, np.random.default_rng(seed), scene=SCENE, ppm=PPM, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008)


def _jpg(rgb, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def test_q015b_stills_in_both_sweep_slots_finish_end_to_end(tmp_path):
    """兩面都在掃光那一格放第二張照片（同一個光線）：以前 scan.run 在 grade 讀 findable 時丟 AttributeError，整次掃描失敗、什麼都沒存。
    整個管線在套件的複本裡跑（會寫背面模型），紀錄放在暫存資料夾。"""
    cv2.setNumThreads(1)
    pkg = tmp_path / "pkg"
    shutil.copytree(HERE.parent / "tcg_grader", pkg / "tcg_grader", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(HERE.parent / "rules", pkg / "rules")
    scans, sid = tmp_path / "scans", "20991231-235959-ab12"
    up = scans / sid / "upload"
    btex, bal, _ = synth.make_texture([3.0] * 4, synth.BACK, np.random.default_rng(3))
    ftex, fal, _ = synth.make_texture([3.0] * 4, synth.FRONT, np.random.default_rng(5))
    for name, (tex, al, seed) in {"front": (ftex, fal, 21), "front_sweep": (ftex, fal, 22),
                                  "back": (btex, bal, 11), "back_sweep": (btex, bal, 12)}.items():
        _jpg(_photo(tex, al, seed), up / (name + ".jpg"))
    code = ("import sys, cv2; cv2.setNumThreads(1); sys.path.insert(0, %r)\n"
            "from tcg_grader import reference, scan, store\n"
            "assert store.ROOT == __import__('pathlib').Path(%r) and scan.__file__.startswith(%r)\n"
            "reference.ONLINE = False\nscan.run(%r)\n") % (str(pkg), str(scans), str(pkg), sid)
    env = dict(os.environ, TCG_SCANS=str(scans))
    env.pop("ANTHROPIC_API_KEY", None)
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    r = json.loads((scans / sid / "result.json").read_text())
    assert r["status"] == "done" and {f: r["faces"][f]["shots"] for f in r["faces"]} == {"front": 2, "back": 2}
    assert all(isinstance(r["faces"][f]["zones"]["findable"], dict) for f in r["faces"])
    v = r["verdict"]
    both = "正面、背面拍了兩張照片、沒有掃光影片：兩張的光線有沒有不同沒有量，壓痕、指甲痕不算檢查過，要加拍一段掃光影片"
    assert both in [x["text"] for x in v["reasons"]], [x["text"] for x in v["reasons"]]
    assert v["state"] == "clear" and v["predicted"]["low"] == 10 and v["predicted"]["worst"] < 10, v["predicted"]
    assert grade.card_merge([(sid, r)])["unchecked_text"] == both



# ---------------------------------------------------------------- 第 9 輪審查（兩位審查員的 R1-2 到 R1-7）

def thin(n):
    return {"ok": True, "kind": "video", "frames_used": n,
            "quality": {"frames_used": n, "swept_fraction": 0.9, "checkable_fraction": 0.7, "not_lit": []}}


def _crowded(sw, shots=1):
    """原因比 MAX_REASONS 多（兩面各 4 個確定的角、4 段切邊）的卡，兩面的掃光都是 sw（或沒有）。"""
    cs = [cand("c%s" % w, x, y, 9.0, where=w) for w, x, y in (("TL", 1, 1), ("TR", 62, 1), ("BR", 62, 87), ("BL", 1, 87))]
    cs += [cand("e%d" % i, 10.0 + 8 * i, 0.4, 6.0, where="top", zone="edge", kind="whitening", size_mm=4.0) for i in range(4)]
    cs += [cand("s1", 30.0, 40.0, 2.0, where="surface", zone="surface", kind="white spot")]
    # 確定的原因排滿 4 個（兩面的角、你確認的傷、置中），壓痕那一句只能靠「一定留著」
    r = {"id": "20990101-000001-aa01", "created": "2099-01-01 00:00:01", "labels": {"front": {"s1": "damage"}},
         "faces": {f: dict(face(cands=cs, centering=cen(25.0, 25.0)), sweep=json.loads(json.dumps(sw)), shots=shots) for f in ("front", "back")}}
    r["caps"] = grade.caps(r["faces"])
    r["verdict"] = grade.verdict(r)
    return r


def test_r9_review_r1_2_the_dent_cause_survives_a_crowded_reason_list():
    """R1-2：原因擠不下時，壓痕沒檢查那一句照第 8 輪「一定留著」的規則留在 reasons（格數太少、兩張照片各講自己的）。"""
    for r, want in ((_crowded(thin(7)), "正面的掃光影片只有 7 格可以用：壓痕、指甲痕這一面沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）；"
                                       "背面的掃光影片只有 7 格可以用：壓痕、指甲痕這一面沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）"),
                    (_crowded(None, shots=2), "正面、背面拍了兩張照片、沒有掃光影片：兩張的光線有沒有不同沒有量，壓痕、指甲痕不算檢查過，要加拍一段掃光影片")):
        v = r["verdict"]
        assert len(v["reasons"]) == grade.MAX_REASONS and sum(x["kind"] != "unchecked" for x in v["reasons"]) >= 2
        assert want in [x["text"] for x in v["reasons"]], [x["text"] for x in v["reasons"]]


def test_r9_review_r1_4_every_place_that_asks_about_a_sweep_treats_a_thin_one_as_none():
    # M4：格數只記在 quality 裡（沒有最上層的 frames_used）也照算
    q5 = {"ok": True, "quality": {"frames_used": 5, "swept_fraction": 0.9, "checkable_fraction": 0.7}}
    assert not grade.sweep_used(dict(face(), sweep=q5))
    r = result("20990101-000001-aa01", {"front": dict(face(), sweep=q5), "back": dict(face(), sweep=GOOD)})
    assert "正面的掃光影片只有 5 格可以用：壓痕、指甲痕這一面沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）" in [x["text"] for x in r["verdict"]["reasons"]]
    # M6：反光擋住的角，格數太少的影片不叫人去影片畫面裡拖光（那段影片沒有列任何記號），叫人換角度
    glare = [{"why": "glare", "where": "TL"}]
    assert grade._glare_tip(dict(face(), sweep=thin(7)), glare) == "；反光的地方換個角度避開反光再拍一張"
    assert grade._glare_tip(dict(face(), sweep=GOOD), glare) == "；反光的地方在影片畫面裡拖光看"
    # M10：整張卡每一次都只有幾格：講格數最多的那一次（5 格和 7 格 → 7 格）
    a = result("20990101-000001-aa01", {"front": dict(face(), sweep=thin(5)), "back": dict(face(), sweep=GOOD)})
    b = result("20990101-000002-aa02", {"front": dict(face(), sweep=thin(7)), "back": dict(face(), sweep=GOOD)})
    for pair in ((a, b), (b, a)):
        assert grade.card_merge([(r["id"], r) for r in pair])["unchecked_text"] == THIN
    # M15：只有掃光看得到的記號，別一次的掃光格數太少：不算那一次看過、沒看到
    site = [{"c": cand("s1", 30.0, 40.0, 5.0, where="surface", zone="surface", kind="pressure mark / dent", source="sweep")}]
    assert not grade._spot_checked({"faces": {"front": dict(face(), sweep=thin(7))}}, "front", site, 0.0, True)
    assert grade._spot_checked({"faces": {"front": dict(face(), sweep=GOOD)}}, "front", site, 0.0, True)
    # M16：「掃光是舊版算的」只看能用的掃光（格數太少的那一段沒有用到，量法是哪一版不用講）
    old_v = lambda sw: dict(sw, quality=dict(sw["quality"], relief_version="old"))
    new_v = dict(GOOD, quality=dict(GOOD["quality"], relief_version=sweep.RELIEF_VERSION))
    x = result("20990101-000003-aa03", {"front": dict(face(), sweep=new_v), "back": dict(face(), sweep=new_v)})
    y = result("20990101-000004-aa04", {"front": dict(face(), sweep=old_v(thin(7))), "back": dict(face(), sweep=new_v)})
    z = result("20990101-000005-aa05", {"front": dict(face(), sweep=old_v(GOOD)), "back": dict(face(), sweep=new_v)})
    assert not any("掃光是舊版算的" in n for n in grade.card_merge([(x["id"], x), (y["id"], y)])["notes"])
    assert any("掃光是舊版算的" in n for n in grade.card_merge([(x["id"], x), (z["id"], z)])["notes"])


def test_r9_review_r1_5_the_card_coverage_names_the_scan_that_did_check_an_unswept_stretch():
    part = {"part": "左邊框（上半段）"}
    miss = dict(GOOD, quality=dict(GOOD["quality"], checkable_fraction=0.33, not_lit=[part]))
    lit = dict(GOOD, quality=dict(GOOD["quality"], checkable_fraction=0.32, not_lit=[]))
    a = result("20990101-000001-aa01", {"front": dict(face(), sweep=GOOD), "back": dict(face(), sweep=miss)})
    b = result("20990101-000002-aa02", {"front": dict(face(), sweep=GOOD), "back": dict(face(), sweep=lit)})
    d = grade.card_merge([(a["id"], a), (b["id"], b)])["dent_coverage_text"]
    back = d.split("。背面", 1)[1]
    assert back.startswith("檢查得最多的是%s：" % grade._scan_label(a, 1)), d
    assert back.endswith("；左邊框（上半段）沒有檢查壓痕（這一段在%s有檢查）" % grade._scan_label(b, 2)), d
    # 別一次也沒掃到、或別一次的掃光格數太少：照單次的那一句，不加
    c = result("20990101-000003-aa03", {"front": dict(face(), sweep=GOOD), "back": dict(face(), sweep=thin(7))})
    for other in (result("20990101-000002-aa02", {"front": dict(face(), sweep=GOOD), "back": dict(face(), sweep=dict(lit, quality=dict(lit["quality"], not_lit=[part])))}), c):
        d = grade.card_merge([(a["id"], a), (other["id"], other)])["dent_coverage_text"]
        assert d.endswith("；左邊框（上半段）沒有檢查壓痕"), d


def test_r9_review_r1_6_a_thin_face_is_told_to_reshoot_the_sweep_not_to_add_one():
    faces = {"front": dict(face(), sweep=thin(7)), "back": face(sweep=False)}
    art = grade.art_text(faces, ["front", "back"], {f: grade._swept(faces[f]) for f in faces})
    assert "背面加拍掃光影片" in art and "正面重拍掃光影片" in art and "正面加拍" not in art, art
    assert "：重拍掃光影片" in grade.glare_text("front", faces["front"], 5.0, None)
    assert "：加拍掃光影片" in grade.glare_text("back", faces["back"], 5.0, None)


def test_r9_review_r1_7_the_worst_line_keeps_mixed_dent_causes_apart():
    r = result("20990101-000001-aa01", {"front": dict(face(sweep=False), shots=2), "back": dict(face(), sweep=thin(7))})
    line = next(b for b in r["verdict"]["predicted"]["basis"] if b.startswith("疑似的也算進去，最低"))
    assert "背面的掃光影片只有 7 格可以用、正面只拍了兩張照片，壓痕沒檢查，當成可能有壓痕" in line, line


# ---------------------------------------------------------------- 第 10 輪 Q-019：反光只掃過一部分的掃光不算整面檢查過壓痕

# 卡主一段背面掃光影片取連續幾格重算的 quality（只有數字和邊框段的名字，out/build/qa3/q019_cross/trunc_out.json）：
# 前 8 格、後 10 格、前 12 格只掃到 4–6 成，真的指甲痕就沒有列出來；前 20 格 0.925、全部 64 格 0.998
TRUNC = {"first8": (8, 0.3982, 0.0728, ["上邊框（整條）", "右邊框（上半段）", "右邊框（中間）", "右邊框（下半段）", "下邊框（整條）", "左邊框（上半段）",
                                       "左邊框（中間）", "左邊框（下半段）"]),
         "last10": (10, 0.4164, 0.0781, ["上邊框（整條）", "右邊框（上半段）", "右邊框（下半段）", "左邊框（上半段）", "左邊框（中間）", "左邊框（下半段）"]),
         "first12": (12, 0.6106, 0.1311, ["上邊框（左半段）", "右邊框（中間）", "右邊框（下半段）", "下邊框（左半段）", "下邊框（中間）", "下邊框（右半段）",
                                         "左邊框（上半段）", "左邊框（下半段）"]),
         "first20": (20, 0.9253, 0.2769, ["右邊框（下半段）", "左邊框（中間）"]),
         "all": (64, 0.9976, 0.3063, [])}
CLEAN_HEAD = "目前看不到擋住 PSA 10 的問題"


def trunc(name, frames=None):
    n, swept, chk, parts = TRUNC[name]
    n = frames or n
    return {"ok": True, "kind": "video", "frames_used": n,
            "quality": {"frames_used": n, "swept_fraction": swept, "foil_fraction": 0.0, "checkable_fraction": chk,
                        "not_lit": [{"part": p, "text": p + "沒有掃到"} for p in parts]}}


def _back(sw, sid="20990101-000001-aa01"):
    return result(sid, {"front": dict(face(), sweep=GOOD), "back": dict(face(), sweep=json.loads(json.dumps(sw)))})


def no10_head(cause):
    return "照片看得到的地方看不到擋住 PSA 10 的問題；壓痕沒有檢查（%s）" % cause


@pytest.mark.parametrize("name,pct", [("first8", 39), ("last10", 41), ("first12", 61)])
def test_q019_a_real_partial_sweep_is_not_a_dent_check_of_the_face(name, pct):
    r = _back(trunc(name))
    v, p = r["verdict"], r["verdict"]["predicted"]
    want = "背面的掃光影片反光只掃過約 %d%%：沒掃到的地方壓痕、指甲痕沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）" % pct
    assert grade.sweep_used(r["faces"]["back"]) and grade.sweep_partial(r["faces"]["back"])   # 格數那一條沒變，只是掃得不夠
    assert grade.no_dent_check(r["faces"], ["front", "back"]) == ["back"]
    assert want in [x["text"] for x in v["reasons"]]
    assert v["state"] == "clear" and v["headline"] == no10_head("背面的掃光影片反光只掃過約 %d%%" % pct), v["headline"]
    assert (p["text"], p["low"], p["high"], p["grade"], p["ceiling"]) == ("最多 10", 10, 10, None, None) and p["worst"] < 10
    assert any(b.startswith("疑似的也算進去，最低") and "背面的掃光影片反光只掃過約 %d%%，壓痕沒檢查" % pct in b for b in p["basis"]), p["basis"]
    assert v["dent_scope_text"] == "壓痕只查得到沒有圖案的地方：正面約 60%"            # 只掃過一部分的那一面不寫進來
    # 「檢查了」的句子都要講明只掃過一部分
    assert all("反光只掃過約 %d%%" % pct in t for t in texts_of(v) if "背面沒有印刷圖案的地方" in t), texts_of(v)
    m = grade.card_merge([(r["id"], r)])
    assert m["unchecked_text"] == want and m["predicted"]["text"] == "最多 10" and m["text"] == "只有 1 次掃描：最多 10"
    assert m["dent_scope_text"] == "壓痕只查得到沒有圖案的地方：正面約 60%"
    # 掃得不夠（4 成）不能比完全沒有掃光還有把握
    none = result("20990101-000002-aa02", {"front": dict(face(), sweep=GOOD), "back": face(sweep=False)})
    assert none["verdict"]["predicted"]["worst"] == p["worst"] and none["verdict"]["predicted"]["text"] == p["text"]
    assert none["verdict"]["state"] == v["state"]


@pytest.mark.parametrize("name,pct", [("first20", 27), ("all", 30)])
def test_q019_a_sweep_that_covers_the_face_adds_nothing(name, pct):
    r = _back(trunc(name))
    v, p = r["verdict"], r["verdict"]["predicted"]
    assert not grade.sweep_partial(r["faces"]["back"]) and grade.no_dent_check(r["faces"], ["front", "back"]) == []
    assert not any("只掃過" in t or "壓痕沒" in t for t in texts_of(v)), texts_of(v)
    assert v["headline"] == CLEAN_HEAD and (p["text"], p["worst"], p["worst_text"]) == ("10", 10, None)
    assert v["dent_scope_text"] == "壓痕只查得到沒有圖案的地方：正面約 60%%、背面約 %d%%" % pct
    m = grade.card_merge([(r["id"], r)])
    assert m["unchecked_text"] is None and m["text"] == "只有 1 次掃描：10"


def test_q019_the_frame_count_does_not_decide_partial():
    for name in ("first8", "last10", "first12", "first20"):
        a, b = _back(trunc(name)), _back(trunc(name, frames=64))
        assert a["verdict"] == b["verdict"], name
        assert grade.card_merge([(a["id"], a)]) == grade.card_merge([(b["id"], b)])


def test_q019_a_partial_and_a_full_sweep_of_the_same_face_count_as_checked():
    part, full = _back(trunc("last10")), _back(trunc("all"), "20990101-000002-aa02")
    for pair in ([part, full], [full, part]):
        m = grade.card_merge([(r["id"], r) for r in pair])
        assert m["unchecked_text"] is None and m["predicted"]["text"] == "10" and m["predicted"]["worst"] == 10, m["predicted"]
        assert m["dent_scope_text"] == "壓痕只查得到沒有圖案的地方：正面約 60%、背面約 30%"
    # 兩次都只掃過一部分：講掃得最多的那一次
    m = grade.card_merge([(part["id"], part), (_back(trunc("first12"), "20990101-000003-aa03")["id"], _back(trunc("first12"), "20990101-000003-aa03"))])
    assert m["unchecked_text"].startswith("背面的掃光影片反光只掃過約 61%") and m["predicted"]["text"] == "最多 10"


def test_q019_an_old_result_without_the_fractions_is_not_partial():
    old = {"ok": True, "quality": {"checkable_fraction": 0.6}}                  # 沒有記 swept_fraction、foil_fraction
    r = _back(old)
    assert grade.sweep_used(r["faces"]["back"]) and not grade.sweep_partial(r["faces"]["back"])
    assert r["verdict"]["headline"] == CLEAN_HEAD and r["verdict"]["predicted"]["text"] == "10"
    assert grade.card_merge([(r["id"], r)])["unchecked_text"] is None


@pytest.mark.parametrize("back,cause", [(None, "背面沒有掃光影片"), ("thin", "背面的掃光影片只有 7 格可以用"), ("two", "背面只拍了兩張照片")])
def test_q019_every_unchecked_cause_gets_the_same_headline_and_at_most_10(back, cause):
    bf = dict(face(sweep=False), shots=2) if back == "two" else dict(face(), sweep=thin(7)) if back == "thin" else face(sweep=False)
    r = result("20990101-000001-aa01", {"front": dict(face(), sweep=GOOD), "back": bf})
    v, p = r["verdict"], r["verdict"]["predicted"]
    assert v["state"] == "clear" and v["headline"] == no10_head(cause), v["headline"]
    assert (p["text"], p["low"], p["high"], p["grade"]) == ("最多 10", 10, 10, None) and p["worst"] < 10
    assert grade.card_merge([(r["id"], r)])["predicted"]["text"] == "最多 10"


def test_q019_border_stretches_missed_by_a_full_sweep_stay_in_the_limits():
    """not_lit 的邊框段（卡主 17 段完整的掃光有 6 段有）照舊只在註記和 dent_coverage_text，不算沒檢查。"""
    sw = dict(GOOD, quality=dict(GOOD["quality"], not_lit=[{"part": "左邊框（上半段）", "text": "左邊框（上半段）沒有掃到"}]))
    r = _back(sw)
    assert r["verdict"]["headline"] == CLEAN_HEAD and r["verdict"]["predicted"]["text"] == "10"
    m = grade.card_merge([(r["id"], r)])
    assert m["unchecked_text"] is None and "左邊框（上半段）沒有檢查壓痕" in m["dent_coverage_text"]


def test_q019_e_the_scope_line_is_null_without_a_usable_sweep():
    r = result("20990101-000001-aa01", {"front": face(sweep=False), "back": dict(face(), sweep=thin(7))})
    assert r["verdict"]["dent_scope_text"] is None and grade.card_merge([(r["id"], r)])["dent_scope_text"] is None
    a, b = _back(GOOD), _back(trunc("last10"))
    assert a["verdict"]["state"] == b["verdict"]["state"] and a["verdict"]["reasons"] == []      # 只是說明，不改章、不加原因


REAL_DS = Path(os.environ.get("TCG_SCANS") or HERE.parent / "out" / "scans")


@pytest.mark.skipif(not os.environ.get("TCG_REAL"), reason="卡主的真實結果：設 TCG_REAL=1（TCG_SCANS 指到一份複本）才跑")
def test_q019_e_the_scope_line_of_the_three_real_cards():
    db = json.loads((REAL_DS.parent / "cards.json").read_text("utf-8"))
    # 第 13b 輪 Q-032：九成以上判得了壓痕（閃膜不算）的面才算檢查過。c001 的正面靠 927c（90.5%）、c003 的正面靠 2bb3（96.4%）；c002 的正面最多 42%，不算
    want = {"c001": "正面約 24%、背面約 33%", "c002": "背面約 33%", "c003": "正面約 36%、背面約 36%"}
    for c in db["cards"]:
        if c["id"] not in want:
            continue
        rs = [(sid, json.loads((REAL_DS / sid / "result.json").read_text("utf-8"))) for sid in c["scans"]]
        m = grade.card_merge(rs)
        assert m["dent_scope_text"] == "壓痕只查得到沒有圖案的地方：" + want[c["id"]], (c["id"], m["dent_scope_text"])
        assert (m["unchecked_text"] is None) is (c["id"] != "c002") and ("會變色的閃膜" in (m["unchecked_text"] or "")) is (c["id"] == "c002"), m["unchecked_text"]
