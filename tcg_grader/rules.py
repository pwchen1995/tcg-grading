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


def centering_caps(rules, front, back, k=2.0):
    """front/back 是 centering.measure() 的結果。

    同時用「量測值 ± k 個標準差」再算一次。
    兩個結果不同 → 這張卡剛好在門檻邊緣（borderline）。
    """
    tol = rules["perfect_tolerance"]
    out = {}
    for name, c in rules["companies"].items():
        g = _grade(c, tol, front["worst"], front["best"], back["worst"])
        g_good = _grade(c, tol, front["worst"] - k * front["worst_sigma"],
                        front["best"] - k * front["best_sigma"], back["worst"] - k * back["worst_sigma"])
        g_bad = _grade(c, tol, front["worst"] + k * front["worst_sigma"],
                       front["best"] + k * front["best_sigma"], back["worst"] + k * back["worst_sigma"])
        out[name] = {"grade": g, "best_case": g_good, "worst_case": g_bad,
                     "borderline": not (g == g_good == g_bad),
                     "verified": c.get("verified"), "source": c.get("source"), "note": c.get("note")}
    return out


CONDITION_RULES = DEFAULT_RULES.parent / "psa_condition.yaml"


def load_condition(path=CONDITION_RULES):
    """PSA 公布的各分數卡況描述（改寫成資料）：rules/psa_condition.yaml。"""
    with open(path) as f:
        return yaml.safe_load(f)
