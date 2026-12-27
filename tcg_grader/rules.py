"""把置中比例換算成各家的「置中上限分數」。"""
from pathlib import Path

import yaml

DEFAULT_RULES = Path(__file__).resolve().parent.parent / "rules" / "centering.yaml"


def load(path=DEFAULT_RULES):
    with open(path) as f:
        return yaml.safe_load(f)


def _grade(c, tol, front_worst, front_best, back_worst):
    lim = lambda v: tol if v == "PERFECT" else v
    for row in c["grades"]:
        ok = front_worst <= lim(row["front"])
        if row.get("back") is not None:
            ok = ok and back_worst <= lim(row["back"])
        if row.get("front_best_axis") is not None:
            ok = ok and front_best <= lim(row["front_best_axis"])
        if ok:
            return row["grade"]
    return c["floor"]


def _shifted(c, k):
    """兩個方向各自加 k 個自己的標準差以後 → (最偏的, 比較不偏的)。第 14 輪：一面裡兩個方向的誤差可以差很多（印刷框 0.3、官方圖 1.2），
    只加在最偏的那個方向上會漏掉另一個：54.0 ± 0.3 和 53.9 ± 1.2 最差是 56.3，不是 54.6。沒有兩個方向的（只給 worst、best）照舊。"""
    if all(isinstance(c.get(a + s), (int, float)) for a in ("lr", "tb") for s in ("", "_sigma")):
        v = [c[a] + k * c[a + "_sigma"] for a in ("lr", "tb")]
        return max(v), min(v)
    return c["worst"] + k * c["worst_sigma"], c["best"] + k * c["best_sigma"]


def centering_caps(rules, front, back, k=2.0):
    """front/back 是 centering.measure() 的結果。

    同時用「量測值 ± k 個標準差」再算一次。
    兩個結果不同 → 這張卡剛好在門檻邊緣（borderline）。
    """
    tol = rules["perfect_tolerance"]
    out = {}
    for name, c in rules["companies"].items():
        g = _grade(c, tol, front["worst"], front["best"], back["worst"])
        g_good, g_bad = (_grade(c, tol, *_shifted(front, z), _shifted(back, z)[0]) for z in (-k, k))
        out[name] = {"grade": g, "best_case": g_good, "worst_case": g_bad,
                     "borderline": not (g == g_good == g_bad),
                     "verified": c.get("verified"), "source": c.get("source"), "note": c.get("note")}
    return out


CONDITION_RULES = DEFAULT_RULES.parent / "psa_condition.yaml"


def load_condition(path=CONDITION_RULES):
    """PSA 公布的各分數卡況描述（改寫成資料）：rules/psa_condition.yaml。"""
    with open(path) as f:
        return yaml.safe_load(f)
