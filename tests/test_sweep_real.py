"""真實掃光影片的回歸測試（Q-017）：卡主四次掃同一張卡（Sylveon）的背面掃光，結果要和 tests/data/sweep_real_expected.json 一樣。

影片在 out/scans 裡、不進版本庫（有房間和手），所以只在本機跑：TCG_REAL=1 才跑，找不到這次掃描就跳過。一支影片約 52 秒。
  執行：TCG_REAL=1 python -m pytest -q tests/test_sweep_real.py
  演算法故意改了、要換表：TCG_REAL=1 TCG_REAL_WRITE=1 python -m pytest -q tests/test_sweep_real.py（換完要看過 git diff 才提交）
表裡只有數字、種類和掃描編號的最後 4 碼；完全照 scan.analyse_face 的做法：先找照片裡的卡片，再 scan._sweep。_sweep 不寫任何檔案，原檔只讀。
"""
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCANS = ROOT / "out" / "scans"
TABLE = Path(__file__).resolve().parent / "data" / "sweep_real_expected.json"
KEYS = ["461a", "927c", "d880", "c886"]
POS_MM, BORDER_TOL, CHECK_TOL = 0.6, 0.02, 0.01

REAL = pytest.mark.skipif(not os.environ.get("TCG_REAL"), reason="真實掃光影片：設 TCG_REAL=1 才跑（一支約 52 秒）")


def _upload(key):
    """最後 4 碼 → 這次掃描的 upload 資料夾（要有背面照片和背面掃光影片），沒有回傳 None。"""
    for d in sorted(SCANS.glob("*-" + key)):
        up = d / "upload"
        photo = next(iter(sorted(up.glob("back.*"))), None)
        if photo is not None and (up / "back_sweep.mov").exists():
            return up, photo
    return None


def _mark(c, listed):
    m = {"x_mm": round(float(c["x_mm"]), 3), "y_mm": round(float(c["y_mm"]), 3), "zone": c.get("zone"), "kind": c.get("kind"),
         "relief": (c.get("relief_check") or {}).get("verdict")}
    if listed:
        m["class"] = c.get("class")
    else:
        m["lost"] = bool(c.get("lost"))
    return m


def _measure(up, photo):
    import cv2
    cv2.setNumThreads(1)
    from tcg_grader import scan
    rgb, exif = scan._open(photo)
    rgb, loc, _, _ = scan._locate_upright(rgb, exif)
    summ, res = scan._sweep(up / "back_sweep.mov", rgb, loc, "back")
    assert summ["ok"] and res is not None, summ.get("error")
    q = summ["quality"]
    by_pos = lambda m: (m["x_mm"], m["y_mm"])
    return {"frames_used": int(q["frames_used"]),
            "checkable_fraction": round(float(q["checkable_fraction"]), 4),
            "border_checkable": {s: (None if v is None else round(float(v), 4)) for s, v in q["border_checkable"].items()},
            "listed": sorted((_mark(c, True) for c in res["candidates"] + res["stains"]), key=by_pos),
            "rejected": sorted((_mark(c, False) for c in q["rejected"]), key=by_pos)}


def _pair(want, got):
    """同一個位置（x、y 都差不到 POS_MM）一對一配起來：回傳 (配到的, 這裡少了的, 這裡多出來的)。"""
    left, pairs, missing = list(got), [], []
    for w in want:
        near = [g for g in left if abs(g["x_mm"] - w["x_mm"]) <= POS_MM and abs(g["y_mm"] - w["y_mm"]) <= POS_MM]
        if not near:
            missing.append(w)
            continue
        g = min(near, key=lambda g: (g["x_mm"] - w["x_mm"]) ** 2 + (g["y_mm"] - w["y_mm"]) ** 2)
        left.remove(g)
        pairs.append((w, g))
    return pairs, missing, left


def _diff(want, got):
    out = []
    if got["frames_used"] != want["frames_used"]:
        out.append("frames_used: table %s, here %s" % (want["frames_used"], got["frames_used"]))
    if abs(got["checkable_fraction"] - want["checkable_fraction"]) > CHECK_TOL:
        out.append("checkable_fraction: table %s, here %s" % (want["checkable_fraction"], got["checkable_fraction"]))
    for s in sorted(set(want["border_checkable"]) | set(got["border_checkable"])):
        a, b = want["border_checkable"].get(s), got["border_checkable"].get(s)
        if (a is None) != (b is None) or (a is not None and abs(a - b) > BORDER_TOL):
            out.append("border_checkable.%s: table %s, here %s" % (s, a, b))
    for group in ("listed", "rejected"):
        pairs, missing, new = _pair(want[group], got[group])
        out += ["%s missing here: %s" % (group, json.dumps(m, ensure_ascii=False)) for m in missing]
        out += ["%s new here: %s" % (group, json.dumps(m, ensure_ascii=False)) for m in new]
        for w, g in pairs:
            ch = {k: (w.get(k), g.get(k)) for k in w if k not in ("x_mm", "y_mm") and w.get(k) != g.get(k)}
            if ch:
                out.append("%s changed at (%.2f, %.2f): %s" % (group, w["x_mm"], w["y_mm"],
                                                               ", ".join("%s table %s, here %s" % (k, a, b) for k, (a, b) in ch.items())))
    return out


def _nail(listed):
    """卡主確認的上邊指甲痕的兩半：上邊框（y 不到 3 mm）列成傷痕、x 在 27–32.5 和 32.5–38.5 mm 的記號。"""
    nail = [m for m in listed if m.get("class") == "damage" and m["y_mm"] < 3]
    return [m for m in nail if 27 <= m["x_mm"] < 32.5], [m for m in nail if 32.5 <= m["x_mm"] <= 38.5]


@REAL
@pytest.mark.parametrize("key", KEYS)
def test_sylveon_back_sweep(key):
    found = _upload(key)
    if found is None:
        pytest.skip("沒有這筆真實掃描（%s）" % key)
    got = _measure(*found)
    if os.environ.get("TCG_REAL_WRITE") == "1":                       # 故意換表：只改這一筆，其他筆照舊
        table = json.loads(TABLE.read_text()) if TABLE.exists() else {}
        table[key] = got
        TABLE.parent.mkdir(exist_ok=True)
        TABLE.write_text(json.dumps({k: table[k] for k in sorted(table)}, ensure_ascii=False, indent=1) + "\n")
    else:
        table = json.loads(TABLE.read_text())
        assert key in table, "表裡沒有 %s：要加進表就用 TCG_REAL_WRITE=1（換完要看過再提交）" % key
        want = table[key]
        diff = _diff(want, got)
        assert not diff, "%s 和表不一樣：\n  " % key + "\n  ".join(diff)
    # 換了表也要成立：卡主確認的上邊指甲痕，兩半在四次掃描裡都列成傷痕
    left, right = _nail(got["listed"])
    assert left and right, (key, got["listed"])


def test_the_nail_check_only_counts_damage_on_the_top_border():
    # 第 9 輪審查 R2-6：不用影片也跑。y 到 3 mm 以下、不是傷痕、x 在範圍外的都不算
    m = lambda x, y, cls="damage": {"x_mm": x, "y_mm": y, "class": cls}
    assert _nail([m(30.4, 1.6), m(35.0, 1.5)]) == ([m(30.4, 1.6)], [m(35.0, 1.5)])
    assert _nail([m(30.4, 3.0), m(35.0, 10.0), m(30.0, 1.0, "stain"), m(26.9, 1.0), m(38.6, 1.0)]) == ([], [])
