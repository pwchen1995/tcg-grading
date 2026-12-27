"""第 11 輪：整張卡的置中（同一張卡的幾次掃描合起來）和第二段「黑標檢查」（BGS 黑標、TAG Pristine 10）。

第一段（PSA 的判定、caps、card_merge 的分數）完全不用這裡的東西：grade.card_merge 只在最後把結果掛在
merged["centring"]、merged["blacklabel"]。第二段只會說「不夠格」「還不能判」「找不到擋住的理由」，不預測拿不拿得到；
沒有檢查的東西每一家都列在旁邊。各家公布的要求、本專案自己定的數字見 README 的「第二段：黑標檢查」。
"""
import re

import numpy as np

from . import frameless
from . import rules as rules_mod
from .centering import MIN_COVER, NEAR_MM
from .grade import FACES, SIDES, ZH, _sources, _usable_face, is_full_art, measured, unlisted, used

# ---------------------------------------------------------------- 整張卡的置中（重複掃描）

REPEAT_SD_FLOOR = 0.82  # 每一次掃描的置中至少當成會差這麼多個百分點：框線修好以後，卡主沒裝盒子的卡重複掃描最大的標準差
                        # （Umbreon ex 背面左右，2 次）。本專案自己的數字，5 次以上的卡多了再改
MEDIAN_SE = 1.2533      # 中位數的標準誤是平均數的 1.2533 倍（常態分布的 √(π/2)）
K_SE = 2.0              # 區間 = 讀數 ± 2 個標準誤（再加上不會因為多掃而變小的部分）
MIN_SCANS = 3           # 3 次以上才用區間判：中位數最少 3 次才擋得掉一次離群的（Sylveon 背面 5 次裡有一次上下差 1.4 點以上）
FEW_K = 3.0             # 只有 1、2 次掃描：每一次自己的讀數都要離線超過 3 個 s 才判（區間的寬度還靠不住）
ACCURACY_LINE = 52.0    # 52/48 或更嚴的線永遠不說「在線內」：只驗過重複掃描差多少，沒有拿答案已知的卡對過準不準
STEP_NOTE = re.compile(r"邊框在哪裡結束有 ±([0-9.]+) mm")   # centering.measure_side 的界線寬度註記（每一邊的 ± 只存在這一句裡）
AXES = {"lr": ("left", "right"), "tb": ("top", "bottom")}
WHY_TEXT = {"slab": "%s隔著評級盒拍的，整張卡的置中不合起來算", "full_art": "%s是滿版卡，置中還沒有確定",
            "not_measured": "%s的置中沒有量到：沒有一次四邊都找到印刷框",
            "by_axis": "%s的左右、上下是從不同次掃描各自量到的，黑標檢查要有一次兩個方向都量到"}   # 第 14 輪 1e


def _slab(r):
    return bool(((r or {}).get("slab") or {}).get("in_slab"))


def _share(a, b):
    """寬邊佔比（≥ 50），和 centering 的 lr、tb 一樣。"""
    return 100.0 * max(a, b) / (a + b)


def _with_auto_lines(d, c):
    """第 13 輪 Q-028：手動框（grade._from_widths）只有寬度，沒有自動量到的「貼得很近的另一條線」和界線寬度的註記：從同一面自動的那一組帶過來，
    重拉框不會讓選線的差消失。line_width_mm = 自動量到的寬度（candidates 是和它同一次量的）；auto_ok = 那一邊自動有量到（沒有的不知道有沒有註記，_step_term 不算它）。"""
    if not c.get("manual"):
        return c
    auto = (d.get("centering") or {}).get("sides") or {}
    keep = lambda a: {**{k: a.get(k) for k in ("near_line_mm", "thin_line_mm", "notes", "candidates")}, "line_width_mm": a.get("width_mm"), "auto_ok": bool(a.get("ok"))}
    return dict(c, sides={s: dict(c["sides"][s], **keep(auto.get(s) or {})) for s in SIDES})


def _rows(results, f):
    """這一面能用的每一次：ok、置中有量到、四邊都找到印刷框 → [(掃描 id, 那一組置中)]。"""
    out = []
    for sid, r in results:
        d = ((r or {}).get("faces") or {}).get(f) or {}
        c = used(d) if d.get("ok") else None
        sd = (c or {}).get("sides") or {}
        if c and measured(c) and all((sd.get(s) or {}).get("ok") and isinstance(sd[s].get("width_mm"), (int, float)) and sd[s]["width_mm"] > 0
                                     for s in SIDES):
            out.append((sid, _with_auto_lines(d, c)))
    return out


def _inside(s):
    """第 13 輪 Q-030：選到的線往卡片裡面 NEAR_MM（0.14–0.5 mm）內、支持率到 MIN_COVER 的另一條線，最遠的那一條離多少 mm。
    比較寬的描邊投票時就取了外緣，內緣留在 candidates 裡（centering._outer_step 只往外看，沒有記成 near_line_mm）。兩個數字都是 centering 現成的。
    實測（2026-12-24，十三次掃描每一面每一邊）：Sylveon 正面上邊五次 0.51–0.63（銀色內框條的內緣）、Ditto 背面上邊 0.86，其他每一邊最多 0.24（MIN_COVER 0.30 往下差 0.06、往上差 0.21）。"""
    w = s.get("line_width_mm") or s["width_mm"]
    ds = [(round(x[0] - w, 3), x[2]) for x in s.get("candidates") or []]   # 存的位置是三位小數：3.34 − 3.2 = 0.1399…，不能因為浮點數掉到界外
    return max([d for d, cover in ds if cover >= MIN_COVER and NEAR_MM[0] <= d <= NEAR_MM[1]] or [0.0])


def _gap(rows, side):
    """這一邊在任何一次量到的「貼得很近的另一條線」最大的距離（near_line_mm：取了外面那條；thin_line_mm：描邊算進邊框；_inside：裡面還有一條）。沒有回傳 0。"""
    return max([float(c["sides"][side].get(k) or 0.0) for _, c in rows for k in ("near_line_mm", "thin_line_mm")]
               + [_inside(c["sides"][side]) for _, c in rows] or [0.0])


def _line_term(w, axis, rows):
    """框線取哪一條的差（不會因為多掃而變小）：這一軸有一邊在任何一次看到貼得很近的另一條線時，那一邊的中位數寬度移動那麼多，佔比整個會變多少。
    哪一條才是評審用的線沒有驗證過，所以兩個方向取大的。"""
    a, b = AXES[axis]
    base, out = _share(w[a], w[b]), 0.0
    for s in (a, b):
        g = _gap(rows, s)
        for d in (g, -g) if g > 0 else ():
            m = dict(w, **{s: w[s] + d})
            if m[s] > 0:
                out = max(out, abs(_share(m[a], m[b]) - base))
    return out


def _step_term(w, axis, rows):
    """正面的界線寬度不確定（實驗室 b6_cardlevel.py 的算法）：每一邊取各次註記裡 ± 的中位數（沒有註記算 0），照 centering._ratio 換成佔比。
    手動框而且那一邊自動沒量到的那一次不算（不知道界線寬不寬，當成 0 會把別次的 ± 沖淡，第 13 輪 Q-028）。"""
    a, b = AXES[axis]
    ex = {}
    for s in (a, b):
        per = []
        for _, c in rows:
            if c["sides"][s].get("auto_ok") is False:
                continue
            m = next((m for m in map(STEP_NOTE.search, c["sides"][s].get("notes") or []) if m), None)
            per.append(float(m.group(1)) if m else 0.0)
        ex[s] = float(np.median(per)) if per else 0.0
    t = w[a] + w[b]
    return float(100 * np.hypot(w[b] / t**2 * ex[a], w[a] / t**2 * ex[b]))


def _empty(f, why):
    return {"n": 0, "scans": [], "lr": None, "tb": None, "left_pct": None, "top_pct": None, "half_lr": None, "half_tb": None,
            "sd_lr": None, "sd_tb": None, "s_lr": None, "s_tb": None, "random_lr": None, "random_tb": None,
            "systematic": None, "per_scan": None, "widths_mm": None, "why": why, "text": WHY_TEXT[why] % ZH[f]}


def pair_text(cf):
    """「左右 50.9/49.1（±2.7，含框線取哪一條的差 1.8）、上下 53.3/46.7（±0.9）」：框線取哪一條的差算在 ± 裡時講一下（不會因為多掃而變小）。"""
    def one(word, pct, ax):
        line = cf["systematic"]["line"][ax]
        return "%s %.1f/%.1f（±%.1f%s）" % (word, pct, 100 - pct, cf["half_" + ax], "，含框線取哪一條的差 %.1f" % line if line > 0 else "")
    return "%s、%s" % (one("左右", cf["left_pct"], "lr"), one("上下", cf["top_pct"], "tb"))


def face_centring(results, f, through_slab=False):
    """一面的整張卡置中。results = [(掃描 id, result)]（card_merge 收到的全部，還沒挑）；只用沒裝盒子的。
    修復輪 R1-2：卡現在裝了盒子、以前有沒裝盒子的掃描時，照樣用以前那幾次（置中不會因為裝盒子改變）；一次都沒有才是「隔著評級盒」。"""
    raw = [(sid, r) for sid, r in results if r and not _slab(r)]
    rows = _rows(raw, f)
    if not rows:
        if through_slab or (not raw and any(_slab(r) for _, r in results)):
            return _empty(f, "slab")
        fa = any(is_full_art(d) for _, r in raw for d in [((r.get("faces") or {}).get(f) or {})] if d.get("ok"))
        return _empty(f, "full_art" if fa else "not_measured")
    n = len(rows)
    w = {s: float(np.median([c["sides"][s]["width_mm"] for _, c in rows])) for s in SIDES}
    out = {"n": n, "scans": [sid for sid, _ in rows], "widths_mm": {s: round(v, 4) for s, v in w.items()},
           "left_pct": 100 * w["left"] / (w["left"] + w["right"]), "top_pct": 100 * w["top"] / (w["top"] + w["bottom"]),
           "systematic": {"line": {}, "step": {}}, "per_scan": {}, "why": None}
    for ax, (a, b) in AXES.items():
        first = [100 * c["sides"][a]["width_mm"] / (c["sides"][a]["width_mm"] + c["sides"][b]["width_mm"]) for _, c in rows]
        sd = float(np.std(first, ddof=1)) if n > 1 else None
        soft = [c[ax + "_sigma"] for _, c in rows if c.get("soft")]      # 第 14 輪：漸層邊框的背面，量法本身的誤差比重複掃描的下限大
        s = max([sd or 0.0, REPEAT_SD_FLOOR] + soft)
        rnd = K_SE * MEDIAN_SE * s / np.sqrt(n)
        line = _line_term(w, ax, rows)
        step = _step_term(w, ax, rows) if f == "front" else 0.0
        out.update({ax: _share(w[a], w[b]), "sd_" + ax: sd, "s_" + ax: s, "random_" + ax: float(rnd), "half_" + ax: float(rnd + line + step)})
        out["systematic"]["line"][ax], out["systematic"]["step"][ax] = line, step
        out["per_scan"][ax] = [max(x, 100 - x) for x in first]
    some = "沒裝盒子的 " if any(_slab(r) for _, r in results) else ""   # 有隔著評級盒的那幾次沒算進來：講一下
    lead = "%s %s%d 次掃描合起來" % (ZH[f], some, n) if n > 1 else "%s只有 %s1 次掃描" % (ZH[f], some)
    out["text"] = "%s：%s" % (lead, pair_text(out))
    return out


def card_centring(results, merged):
    """merged.centring = {front, back}：每一面一組（見 face_centring）。不管第二段有沒有跑都有。"""
    out = {f: face_centring(results, f, bool(merged.get("through_slab"))) for f in FACES}
    for f in FACES:                                      # 第 14 輪 1e：每個方向合起來的讀數（axes；以前的結果沒有這一欄）。隔著評級盒的不算，和 face_centring 一樣
        axes = [c["axes"] for _, r in results if r and not _slab(r) for d in [(r.get("faces") or {}).get(f) or {}] if d.get("ok") for c in [used(d) or {}] if c.get("axes")]
        if axes:
            m = out[f]["axes"] = frameless.merge(axes, f == "front")
            if out[f].get("why") in ("full_art", "not_measured") and any(r["use"] != "none" for r in m.values()):   # 不能一邊說量不到、一邊有讀數
                read = "。".join(m[ax]["text"] for ax in AXES)
                if all(r["use"] == "cap" for r in m.values()):     # 兩個方向都算進分數了，只是沒有一次同時量到
                    out[f].update(why="by_axis", text="%s沒有一次兩個方向都量到，每個方向用各次的中間值。%s" % (ZH[f], read))
                else:
                    out[f]["text"] = "%s的置中還沒有確定。%s" % (ZH[f], read)
    return out


def call(cf, line):
    """整張卡一面的置中對一條線（寬邊佔比，例如 60）→ ("inside" | "outside" | "unknown", 原因)。
    原因：None、"slab"、"full_art"、"not_measured"（量不到）、"by_axis"（兩個方向從不同次量到）、"accuracy"（52 或更嚴的線不說在線內）、"few_scans"（1、2 次而且離線不夠遠）、"close"（區間跨過線）。
    3 次以上：讀數 ± half 整段在線外 = outside、兩軸整段在線內 = inside。1、2 次：每一次自己的讀數都離線超過 FEW_K 個 s（再加上不會變小的部分）才判。"""
    if cf.get("why"):
        return "unknown", cf["why"]
    sys_ = {ax: cf["systematic"]["line"][ax] + cf["systematic"]["step"][ax] for ax in AXES}
    if cf["n"] >= MIN_SCANS:
        out = any(cf[ax] - cf["half_" + ax] >= line for ax in AXES)
        ins = all(cf[ax] + cf["half_" + ax] <= line for ax in AXES)
    else:
        m = {ax: FEW_K * cf["s_" + ax] + sys_[ax] for ax in AXES}
        out = any(all(x - line > m[ax] for x in cf["per_scan"][ax]) for ax in AXES)
        ins = all(all(line - x > m[ax] for x in cf["per_scan"][ax]) for ax in AXES)
    if out:
        return "outside", None
    if ins:
        return ("unknown", "accuracy") if line <= ACCURACY_LINE else ("inside", None)
    return "unknown", "few_scans" if cf["n"] < MIN_SCANS else "close"


def _shown(x):
    """讀數照句子裡印出來的那一位小數（pair_text 用 %.1f）：句子印 51.0/49.0 的讀數不能又說它比 51/49 偏（第 11b 輪審查 F1）。"""
    return round(x, 1)


def scans_to_settle(cf, line):
    """call 是 "close"（3 次以上、區間跨過線）時：每一次的差要是和現在一樣，合起來掃到幾次區間就不跨過線（修復輪 R2-6）。
    超過線的那一軸任何一軸整段在線外就夠；都在線內時兩軸都要整段在線內。不會因為多掃而變小的部分自己就跨過線 → None（多掃也分不出）。"""
    past = [ax for ax in AXES if _shown(cf[ax]) >= line]
    need = []
    for ax in past or list(AXES):
        room = abs(_shown(cf[ax]) - line) - cf["systematic"]["line"][ax] - cf["systematic"]["step"][ax]
        need.append(int(np.ceil((K_SE * MEDIAN_SE * cf["s_" + ax] / room) ** 2)) if room > 0 else None)
    ok = [x for x in need if x is not None]
    n = (min(ok) if ok else None) if past else (max(need) if all(x is not None for x in need) else None)
    return None if n is None else max(n, cf["n"] + 1)


# ---------------------------------------------------------------- 第二段：什麼時候跑

GATE_LEAD = "黑標檢查沒有跑：第一段要先是 10 分，而且沒有確定或疑似的傷。"
STATE_TEXT = {"out": "不夠格", "unsure": "還不能判", "open": "找不到擋住的理由"}
_RANK = {"open": 0, "unsure": 1, "out": 2}
FIND_FLOOR_TEXT = "約 0.25–0.3 mm"  # 第 11 輪可行性研究：切邊和角上比這個小的傷照片判不了（feasibility.txt 第 5 節；邊框上的小點約 0.15 mm，不是角和切邊）
NAMES = {"BGS": "BGS 黑標（Black Label）", "TAG": "TAG Pristine 10"}
NOTE = "這不是預測會拿到黑標或 Pristine 10：只列出量到的東西有沒有擋住，沒量到的寫在每一家下面。BGS 送評時要選小分數，才可能出現黑標"


def _lines(rules):
    """各家的線（寬邊佔比），全部從 rules/centering.yaml 讀：BGS 正面 50/50 用 perfect_tolerance 代替、背面是 10 Pristine 那一列；TAG 是 10 Pristine 那一列。"""
    row = lambda co: next(g for g in rules["companies"][co]["grades"] if g["grade"] == "10 Pristine")
    bgs, tag = row("BGS"), row("TAG")
    return {"bgs_front": float(rules["perfect_tolerance"]), "bgs_back": float(bgs["back"]),
            "tag_front": float(tag["front"]), "tag_back": float(tag["back"])}


def _line_text(v):
    return "%g/%g" % (v, 100 - v)


def _used(merged, results):
    R = dict(results)
    return [(sid, R[sid]) for sid in merged.get("scans_used") or [] if sid in R]


def gate(merged, results):
    """第二段的門：全部要成立才跑。回傳沒成立的原因（白話，重要的在前；空的 = 可以跑）。
    污漬那一類和你按了「看不出來」的不擋門（第二段自己處理）。"""
    used_ = _used(merged, results)
    judged = [f for f in FACES if any(_usable_face((r.get("faces") or {}).get(f)) for _, r in used_)]
    p, k, cen = merged.get("predicted") or {}, merged.get("counts") or {}, merged.get("centring") or {}
    out = []
    if merged.get("through_slab"):
        out.append("這張卡在評級盒裡")
    elif any(_slab(r) for _, r in results):                # 修復輪 R2-1：門要的是「沒有一次隔著評級盒」，不只看最近一次
        out.append("這張卡有隔著評級盒拍的掃描")
    for f in FACES:
        if f not in judged:
            out.append("%s沒有判（照片不合格、糊了或還沒拍）" % ZH[f])
    if not merged.get("through_slab"):
        if p.get("low") is None:
            out.append("這張卡第一段看不出分數")
        elif p.get("text") == "最多 10":
            out.append("壓痕還沒有檢查：先補一段掃光影片")
        elif not (p.get("low") == p.get("high") == 10 and p.get("text") == "10"):
            out.append("這張卡第一段%s%s" % ("" if str(p.get("text", "")).startswith("最多") else "是 ", p.get("text")))
    for f in FACES:
        why = (cen.get(f) or {}).get("why", "not_measured")
        if why in ("full_art", "not_measured", "by_axis") and f in judged:
            out.append(WHY_TEXT[why] % ZH[f])
    if merged.get("through_slab"):                         # 隔著評級盒看到的每一處都只供參考：不拿來當原因
        return out
    if k.get("decisive"):
        out.append("有 %d 處確定的傷" % k["decisive"])
    if k.get("suspect"):
        out.append("有 %d 處疑似的傷還沒確認" % k["suspect"])
    if k.get("unseen"):
        out.append("有 %d 個角沒看清楚" % k["unseen"])
    if k.get("print"):
        out.append("有 %d 處印刷瑕疵" % k["print"])
    return out


# ---------------------------------------------------------------- 第二段：各家的結果

def _ppm_text(used_):
    best = {f: max([float(d.get("px_per_mm") or 0.0) for _, r in used_ for d in [(r.get("faces") or {}).get(f)] if _usable_face(d)] or [0.0])
            for f in FACES}
    return "、".join("%s最清楚的一次 %.0f px/mm" % (ZH[f], best[f]) for f in FACES)


def _settle(cf, v):
    """3 次以上還跨過線時句子的後半：照現在每一次的差要掃到幾次才分得出來。次數只是告訴你，不叫你掃那麼多次（第 11b 輪 E-2）。"""
    more = scans_to_settle(cf, v)
    return "、判不了：照現在每一次的差，合起來要掃 %d 次才分得出來（現在 %d 次）" % (more, cf["n"]) if more else "：本程式分不出在線內還是線外"


def _centring_rows(key, cen, L):
    """置中的 reasons、unchecked、basis（一家）。"""
    reasons, unchecked, basis = [], [], []
    fr, bk = cen["front"], cen["back"]
    need = lambda cf: MIN_SCANS - cf["n"]
    past = lambda cf, v: _shown(max(cf["lr"], cf["tb"])) > v   # 第 11b 輪 E-1：讀數本身超過線（沒有確定超過）也是還不能判
    tail = "掃夠了也只說得出確定超過，不說在線內"
    if key == "BGS":
        st, _ = call(fr, L["bgs_front"])
        if st == "outside":
            reasons.append(("out", "centring_front", "正面置中 %s：BGS 要 50/50，量到的確定超過 %s（本程式只在確定超過 %s 時說不夠格）" % (
                pair_text(fr), _line_text(L["bgs_front"]), _line_text(L["bgs_front"]))))
        else:
            unchecked.append("正面置中量到 %s：BGS 寫 50/50，沒有寫容許多少，本程式確認不了" % pair_text(fr))
            ln = _line_text(L["bgs_front"])
            own = "BGS 寫 50/50，%s 是本程式自己的線" % ln
            if fr["n"] < MIN_SCANS:
                reasons.append(("unsure", "centring_front", "正面置中只有 %d 次掃描，量到 %s，判不了 %s（%s）：再掃 %d 次（合起來 %d 次）；%s" % (
                    fr["n"], pair_text(fr), ln, own, need(fr), MIN_SCANS, tail)))
            elif past(fr, L["bgs_front"]):
                reasons.append(("unsure", "centring_front", "正面置中量到 %s，比 %s 偏一點，但在誤差內（%s）%s" % (
                    pair_text(fr), ln, own, _settle(fr, L["bgs_front"]))))
        st, why = call(bk, L["bgs_back"])
        ln = _line_text(L["bgs_back"])
        if st == "outside":
            reasons.append(("out", "centring_back", "背面置中 %s：超過 BGS 要的 %s" % (pair_text(bk), ln)))
        elif st == "inside":
            basis.append("背面置中在 %s 以內：量到 %s" % (ln, pair_text(bk)))
        elif why == "few_scans":
            reasons.append(("unsure", "centring_back", "背面置中只有 %d 次掃描，量到 %s，離 %s 不夠遠、判不了：再掃 %d 次（合起來 %d 次）再判" % (
                bk["n"], pair_text(bk), ln, need(bk), MIN_SCANS)))
        else:
            reasons.append(("unsure", "centring_back", "背面置中量到 %s，離 %s 太近%s" % (pair_text(bk), ln, _settle(bk, L["bgs_back"]))))
        return reasons, unchecked, basis
    for f, cf, v in (("front", fr, L["tag_front"]), ("back", bk, L["tag_back"])):
        st, _ = call(cf, v)
        ln = _line_text(v)
        if st == "outside":
            reasons.append(("out", "centring_" + f, "%s置中 %s：超過 TAG 要的約 %s" % (ZH[f], pair_text(cf), ln)))
            continue
        where = "在 %s 以內" % ln if not past(cf, v) else "比 %s 偏一點，但在誤差內分不出來" % ln
        unchecked.append("%s置中量到 %s：%s；這麼緊的線本程式確認不了，只說得出確定超過" % (ZH[f], pair_text(cf), where))
        if cf["n"] < MIN_SCANS:
            reasons.append(("unsure", "centring_" + f, "%s置中只有 %d 次掃描，量到 %s，判不了 %s：再掃 %d 次（合起來 %d 次）；%s" % (
                ZH[f], cf["n"], pair_text(cf), ln, need(cf), MIN_SCANS, tail)))
        elif past(cf, v):
            reasons.append(("unsure", "centring_" + f, "%s置中量到 %s，比 %s 偏一點，但在誤差內%s" % (ZH[f], pair_text(cf), ln, _settle(cf, v))))
    return reasons, unchecked, basis


def _faint_sweep(site, R):
    """你按了「看不出來」的那一處，是不是只有掃光看到的（修復輪 R2-11：照片看到的污漬、刮痕也按得了「看不出來」）。找不到那一筆時當成不是。"""
    cs = []
    for lab in site.get("labels") or []:
        d = (((R.get(lab.get("scan")) or {}).get("faces") or {}).get(lab.get("face"))) or {}
        cs += [c for c in (d.get("candidates") or []) + unlisted(d) if c.get("id") == lab.get("id")]
    return bool(cs) and all("sweep" in _sources(c) for c in cs)


def _company(key, merged, used_, L):
    cen, k = merged["centring"], merged.get("counts") or {}
    look = "BGS 在放大鏡下看" if key == "BGS" else "TAG 用高解析度影像看"
    reasons, unchecked, basis = _centring_rows(key, cen, L)
    # 第 13b 輪：照你的話算沒有的角（程式量到東西、你按了「不是」；或程式判不了、你看放大圖說沒有）：不能寫成「本程式看過、沒有找到」
    told = [ZH[s["face"]] + s["where_zh"] for s in merged.get("sites") or [] if s["zone"] == "corner" and (
        s["status"] == "excluded" or s["status"] == "clean" and s.get("owner_not_in") and set(s["owner_not_in"]) == set(s["not_seen_in"]))]
    own = "%s：那裡沒有傷是你說的，本程式沒有確認過" % "、".join(told) if told else None
    told = "（%s除外：那裡沒有傷是你說的，不是本程式看過沒有）" % "、".join(told) if told else ""
    n_stain = int(k.get("stain") or 0)
    if n_stain:
        # 修復輪 R2-4：Beckett 的存檔只對角和切邊寫了放大鏡；表面寫的是要沒有印刷斑點
        surf = "BGS 的 10 分表面要沒有印刷斑點" if key == "BGS" else "TAG 用高解析度影像看表面"
        reasons.append(("unsure", "stain", "有 %d 處疑似污漬或分不出來的小點：%s。擦掉重拍，或看過以後按「不是」，再判" % (n_stain, surf)))
    faint = merged.get("faint_sites") or []
    if faint:
        R = dict(used_)
        seen = "掃光量到那裡有一點凸起或凹下" if all(_faint_sweep(x, R) for x in faint) else "本程式在那裡看到一點東西"
        reasons.append(("unsure", "faint", "有 %d 處你看過、肉眼看不出來（按了「看不出來」）：%s，肉眼看不到；"
                                           "%s看不看得到不知道，本程式判不了" % (len(faint), seen, "評審" if key == "BGS" else "TAG 的高解析度影像")))
    unchecked += ["四個角和四條邊是從整張卡的照片判的（%s），角和切邊上比%s 小的傷本程式找不到；%s角和切邊" % (_ppm_text(used_), FIND_FLOOR_TEXT, look),
                  "四個角和四條邊的近拍，這一版還沒有",
                  merged.get("dent_scope_text") or "壓痕沒有檢查",
                  "卡面圖案裡的小記號沒有檢查",
                  "印刷線、對焦、套色和光澤完全沒有檢查",
                  "置中只驗過同一張卡重複掃描差多少，沒有拿答案已知的卡對過準不準"]
    unchecked += [own] if own else []
    unchecked += [x["text"] for x in merged.get("shade") or [] if not x["checked_in"]]   # 第 13 輪修復 L7：影子的那幾段，沒有一次檢查到壓痕
    n_fold = int(k.get("folded") or 0)                     # 修復輪 R2-10：先收起來的（例如只有一次看到）不擋門，但頁面上列著：這裡也講
    found = "沒有找到確定或疑似的傷" + ("；另有 %d 處疑似污漬或分不出來的小點" % n_stain if n_stain else "") + (
        "；另有 %d 處先收起來的，沒有算進來" % n_fold if n_fold else "")
    if key == "BGS":
        head = ["BGS 黑標：Pristine 10，而且置中、角、切邊、表面四個小分數都是 10",
                "置中：BGS 要正面 50/50、背面 %s 以內；量到正面 %s，背面 %s" % (_line_text(L["bgs_back"]), pair_text(cen["front"]), pair_text(cen["back"])),
                "角：BGS 要肉眼看完美、放大鏡下也要是 Mint；本程式從照片看過正反面的角%s，沒有找到確定或疑似的磨白" % told,
                "切邊：BGS 要肉眼看完美、放大鏡下幾乎沒有瑕疵；本程式從照片看過四條邊，沒有找到確定或疑似的傷",
                "表面：BGS 要沒有印刷斑點、顏色完美、沒有套色或對焦問題、光澤完美、沒有刮痕或金屬印刷線；本程式只看得到邊框上的小點和沒有圖案的地方的壓痕，" + found]
    else:
        head = ["TAG Pristine 10：990–1000 分，TAG 寫不到 1% 的卡拿到；TAG 沒有黑標",
                "置中：TAG 要正面約 %s、背面約 %s（TCG 卡）；量到正面 %s，背面 %s" % (
                    _line_text(L["tag_front"]), _line_text(L["tag_back"]), pair_text(cen["front"]), pair_text(cen["back"])),
                "角和切邊：TAG 要在高解析度影像和放大下幾乎沒有瑕疵；本程式從照片看過正反面的角%s和四條邊，沒有找到確定或疑似的傷" % told,
                "表面：TAG 只容許肉眼看不到的瑕疵；本程式只看得到邊框上的小點和沒有圖案的地方的壓痕，" + found]
    reasons.sort(key=lambda x: -_RANK[x[0]])
    state = reasons[0][0] if reasons else "open"
    rs = [{"kind": kind, "state": st, "text": txt} for st, kind, txt in reasons] or [
        {"kind": "none", "state": "open", "text": "量到的東西沒有一樣擋住；這不是預測，沒量到的見下面"}]
    return {"key": key, "name": NAMES[key], "state": state, "state_text": STATE_TEXT[state], "reasons": rs,
            "unchecked": unchecked, "basis": head + basis}


def stage2(merged, results, rules=None):
    """merged.blacklabel。門沒過：{ran: false, gate_reasons, gate_text}；過了：{ran: true, companies: [BGS, TAG], note}。"""
    why = gate(merged, results)
    if why:
        return {"ran": False, "gate_reasons": why, "gate_text": GATE_LEAD + "；".join(why[:2]) + "。"}
    L = _lines(rules or rules_mod.load())
    used_ = _used(merged, results)
    return {"ran": True, "companies": [_company(key, merged, used_, L) for key in ("BGS", "TAG")], "note": NOTE}
