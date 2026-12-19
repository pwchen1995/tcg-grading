"""重複性測試：同一張卡正面拍多次，算左右比和上下比的標準差。

用法：python repeatability.py photos/repeat/repeat*.HEIC
"""
import sys

import numpy as np

from tcg_grader import card, centering, quality
from tcg_grader.imageio import load_exif, load_rgb

TARGET = 0.5  # 百分點


def main(paths):
    lr, tb = [], []
    for p in paths:
        rgb = load_rgb(p)
        loc = card.locate(rgb, load_exif(p))
        q = quality.check(rgb, loc)
        c = centering.measure(rgb, loc)
        if not c["ok"]:
            bad = [s for s, v in c["sides"].items() if not v["ok"]]
            print(f"{p}: 量測失敗，找不到印刷框：{bad}  品質={q['fail'] or 'OK'}")
            continue
        w = {s: c["sides"][s]["width_mm"] for s in ("left", "right", "top", "bottom")}
        # 用不折疊的「左 / (左+右)」，避免接近 50/50 時 max() 折疊造成偏差
        lr.append(100 * w["left"] / (w["left"] + w["right"]))
        tb.append(100 * w["top"] / (w["top"] + w["bottom"]))
        print(f"{p}: 左右 {lr[-1]:.2f}/{100 - lr[-1]:.2f}  上下 {tb[-1]:.2f}/{100 - tb[-1]:.2f}"
              f"  品質警告={q['warn'] or '無'}  品質失敗={q['fail'] or '無'}")
    if len(lr) < 2:
        print("成功量測的照片少於 2 張，無法算標準差")
        return 1
    s_lr, s_tb = np.std(lr, ddof=1), np.std(tb, ddof=1)
    print(f"\nn={len(lr)}  左右比標準差 {s_lr:.3f}%  上下比標準差 {s_tb:.3f}%  (目標 < {TARGET}%)")
    ok = s_lr < TARGET and s_tb < TARGET
    print("通過" if ok else "未通過")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
