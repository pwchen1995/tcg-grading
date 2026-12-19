"""用法：python -m tcg_grader 正面照片 背面照片 -o 輸出資料夾"""
import argparse
from pathlib import Path

from . import card, centering, quality, report, rules
from .imageio import load_exif, load_rgb


def analyze_face(path):
    rgb = load_rgb(path)
    loc = card.locate(rgb, load_exif(path))             # 沒給 EXIF 時傾斜角只能用預設焦距估
    q = quality.check(rgb, loc)
    res = {"file": str(path), "quality": q}
    if q["pass"]:
        res["centering"] = centering.measure(rgb, loc)
    preview = report._preview(rgb, loc, res.get("centering", {}))
    res["corners_px"] = loc["corners"].tolist()
    return res, preview


def main(argv=None):
    ap = argparse.ArgumentParser(description="TCG 預評（階段 1：置中）")
    ap.add_argument("front")
    ap.add_argument("back")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--rules", default=str(rules.DEFAULT_RULES))
    a = ap.parse_args(argv)

    result, images = {}, {}
    for face, path in (("front", a.front), ("back", a.back)):
        result[face], images[face] = analyze_face(path)

    f, b = result["front"].get("centering", {}), result["back"].get("centering", {})
    if f.get("ok") and b.get("ok"):
        result["caps"] = rules.centering_caps(rules.load(a.rules), f, b)

    out = Path(a.out)
    report.write(out, result, images)
    print(f"報告：{out / 'report.html'}")
    if "caps" in result:
        for k, v in result["caps"].items():
            print(f"  {k:4s} 置中上限 {v['grade']:12s}{' ⚠️ 邊緣' if v['borderline'] else ''}")


if __name__ == "__main__":
    main()
