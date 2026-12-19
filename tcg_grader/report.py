"""輸出 HTML 報告和 JSON。報告圖只用來顯示，不回到量測。"""
import base64
import html
import json

import cv2
import numpy as np

from .card import CARD_H_MM, CARD_W_MM

PREVIEW_PPM = 10.0


def _preview(rgb, loc, cen):
    f = min(1.0, PREVIEW_PPM * 2 / loc["px_per_mm"])
    small = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    M = np.diag([PREVIEW_PPM, PREVIEW_PPM, 1]) @ loc["H"] @ np.diag([1 / f, 1 / f, 1])
    size = (int(CARD_W_MM * PREVIEW_PPM), int(CARD_H_MM * PREVIEW_PPM))
    img = cv2.warpPerspective(small, M, size, flags=cv2.INTER_LINEAR)
    img = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    for name, s in cen.get("sides", {}).items():
        if not s.get("ok"):
            continue
        for p, o in s["points"][::4]:
            x, y = {"top": (p, o), "bottom": (p, CARD_H_MM - o),
                    "left": (o, p), "right": (CARD_W_MM - o, p)}[name]
            cv2.circle(img, (int(x * PREVIEW_PPM), int(y * PREVIEW_PPM)), 2, (0, 0, 255), -1)
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode()


def write(out_dir, result, images):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    rows = []
    for face in ("front", "back"):
        r = result[face]
        q = r["quality"]
        msg = "".join(f"<li class=fail>{html.escape(m)}</li>" for m in q["fail"])
        msg += "".join(f"<li class=warn>{html.escape(m)}</li>" for m in q["warn"])
        c = r.get("centering", {})
        if c.get("ok"):
            w = {k: v["width_mm"] for k, v in c["sides"].items()}
            num = (f"<p>左右 <b>{c['lr']:.1f}/{100 - c['lr']:.1f}</b> ±{c['lr_sigma']:.2f}　"
                   f"上下 <b>{c['tb']:.1f}/{100 - c['tb']:.1f}</b> ±{c['tb_sigma']:.2f}</p>"
                   f"<p class=small>邊框寬（mm）：左 {w['left']:.3f}　右 {w['right']:.3f}　"
                   f"上 {w['top']:.3f}　下 {w['bottom']:.3f}</p>")
        else:
            bad = [f"{k}：{v.get('reason', '')}" for k, v in c.get("sides", {}).items() if not v.get("ok")]
            num = "<p class=fail>無法量置中：" + html.escape("；".join(bad) or "照片品質不合格") + "</p>"
        img = f"<img src='data:image/png;base64,{images[face]}'>" if images.get(face) else ""
        title = "正面" if face == "front" else "背面"
        rows.append(f"<div class=face><h2>{title}</h2>{img}{num}<ul>{msg}</ul></div>")

    caps = result.get("caps")
    if caps:
        tr = "".join(
            f"<tr><td>{k}</td><td><b>{v['grade']}</b></td><td>{v['best_case']} ～ {v['worst_case']}</td>"
            f"<td>{'⚠️ 邊緣' if v['borderline'] else ''}</td>"
            f"<td class=small>{'官方' if v['verified'] is True else '部分官方' if v['verified'] == 'partial' else '未經官方確認'}</td></tr>"
            for k, v in caps.items())
        table = ("<h2>置中上限分數</h2><p class=small>只看置中。邊角、邊緣、表面還沒有評估。</p>"
                 "<table><tr><th>公司</th><th>上限</th><th>誤差範圍</th><th></th><th>規則來源</th></tr>"
                 f"{tr}</table>")
    else:
        table = "<p class=fail>正面或背面無法量測，沒有輸出分數。</p>"

    page = f"""<!doctype html><meta charset=utf-8><title>TCG 預評報告</title>
<style>body{{font-family:-apple-system,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px}}
.faces{{display:flex;gap:24px;flex-wrap:wrap}}.face img{{width:315px;border:1px solid #ccc}}
.fail{{color:#c00}}.warn{{color:#b60}}.small{{font-size:13px;color:#555}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ddd;padding:6px 10px;text-align:left}}</style>
<h1>TCG 預評報告（階段 1：置中）</h1><p class=small>紅點 = 偵測到的印刷框位置</p>
<div class=faces>{''.join(rows)}</div>{table}"""
    (out_dir / "report.html").write_text(page)
