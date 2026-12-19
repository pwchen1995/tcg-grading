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
    assert v["code"] == "centering" and v["headline"] == "置中最高只到 PSA 9"
    assert "正面上下 58.0/42.0" in v["reason"] and "55/45" in v["reason"]


def test_verdict_damage_and_labels():
    faces = {"back": face([cand("c1", 1.0, 1.0, 12.0), cand("c2", 62.0, 87.0, 2.0, where="BR"),
                           cand("s1", 30.0, 1.0, 9.0, cls="stain", zone="border", where="top", kind="spot")])}
    v = judge(faces)["verdict"]
    assert v["code"] == "damage" and v["headline"] == "有 1 處疑似傷痕要確認（其中 1 個角磨白）"
    assert [b["id"] for b in v["blockers"]] == ["c1"] and [w["id"] for w in v["weak"]] == ["c2"]   # 分數不到 BLOCK_SCORE 的不擋
    assert [s["id"] for s in v["stains"]] == ["s1"]
    assert any("只看了背面" in n for n in v["notes"]) and any("污漬" in n for n in v["notes"])

    v = judge(faces, {"back": {"c1": "not"}})["verdict"]            # 人說不是傷 → 不擋了，剩污漬要清
    assert v["code"] == "clean_pending" and "1 處疑似污漬" in v["headline"]
    v = judge(faces, {"back": {"c1": "not", "s1": "damage"}})["verdict"]   # 人說污漬其實是傷 → 擋
    assert v["code"] == "damage" and v["blockers"][0]["id"] == "s1" and v["headline"] == "你確認了 1 處是傷"
    v = judge(faces, {"back": {"s1": "damage"}})["verdict"]          # 確認了 1 處，另外 1 處還沒看：兩個數字分開講
    assert v["headline"].startswith("你確認了 1 處是傷，另外還有 1 處疑似傷痕沒確認")


def test_verdict_insufficient():
    bad = {"ok": False, "error": "找不到卡片", "candidates": []}
    v = judge({"front": bad})["verdict"]
    assert v["code"] == "insufficient" and v["headline"] == "照片不足以判斷" and v["reason"] == "找不到卡片"
    v = judge({"back": face(conf="低")})["verdict"]                 # 沒找到傷，但照片看不清楚 → 不能說沒問題
    assert v["code"] == "insufficient" and "看不清楚" in v["reason"]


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
    assert v["code"] == "centering" and v["headline"] == "置中最高只到 PSA 9，另有 1 處疑似傷痕（其中 1 個角磨白）" and not v["borderline"]
    v = judge({"front": face(centering=cen(top=55.2, sigma=0.4)), "back": face()})["verdict"]   # 55.2 ± 0.4：門檻 55 在誤差範圍內
    assert v["code"] == "centering" and v["borderline"] and v["headline"] == "置中在 PSA 10 的門檻邊緣，分不出 9 還是 10"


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


def synthetic_back():
    """藍框背面，左上角畫一段 3 mm 的白邊（和 test_damage 同一種畫法）。"""
    rng = np.random.default_rng(3)
    tex, al, _ = synth.make_texture([3.0, 3.0, 3.0, 3.0], synth.BACK, rng)
    t = synth.TEX_PPM
    depth = cv2.distanceTransform((al > 0.5).astype(np.uint8), cv2.DIST_L2, 5) / t
    yy, xx = np.mgrid[:tex.shape[0], :tex.shape[1]] / float(t)
    tip = 3.0 * (1 - 0.7071)
    tex[(depth < 0.3) & (np.hypot(xx - tip, yy - tip) < 1.5)] = (0.92, 0.92, 0.90)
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
    assert out["result"]["verdict"]["code"] == "centering" and out["result"]["caps"]["manual"] == ["back"]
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
