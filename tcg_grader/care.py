"""「能不能救」：每一種問題，PSA 接不接受送評前處理、可以做什麼（規則在 rules/care.yaml）。

純函式：除了讀 yaml 不做任何 I/O，不改傳進來的資料。
  advise(candidate) → 這個候選對到的那一項（dict，含 key），對不到回 None
  summary(result)   → 整次掃描的「送評前可以做的事」：去重、可以做的在前，再來灰色地帶，最後是 PSA 不接受和沒辦法救的
"""
import copy
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_RULES = Path(__file__).resolve().parent.parent / "rules" / "care.yaml"
ORDER = ("ok", "grey", "no", "nothing")
STATUS_ZH = {"ok": "可以做", "grey": "灰色地帶", "no": "處理了 PSA 不收", "nothing": "沒辦法救"}   # 「PSA 不接受」會被讀成不收這張卡
FACE_ZH = {"front": "正面", "back": "背面"}


@lru_cache(maxsize=None)
def _load(path):
    with open(path) as f:
        return yaml.safe_load(f)["entries"]


def load(path=DEFAULT_RULES):
    """{key: entry}；回傳的是快取，呼叫的人不要改它（advise/summary 都回複本）。"""
    return _load(str(path))


def _entry(key, entries):
    return dict(copy.deepcopy(entries[key]), key=key, status_zh=STATUS_ZH[entries[key]["status"]])


def _matches(m, c):
    src = c.get("sources") or [c.get("source", "photo")]   # source：候選的任何一個來源（repair2：掃光看到的形狀那一項）
    return all(c.get(field) in m[field] for field in ("class", "kind", "zone") if field in m) and (
        "source" not in m or any(x in m["source"] for x in src))


def advise(candidate, path=DEFAULT_RULES):
    """候選（faces[面].candidates 的一筆）→ care.yaml 裡對到的那一項；對不到回 None。"""
    if (candidate.get("relief_check") or {}).get("shade"):  # 第 13 輪 R13-2：掃光看到的卡邊影子：沒有東西可以處理，不叫人吹、不叫人清潔
        return None
    entries = load(path)
    if candidate.get("kind") == "edge nick":               # 切邊上的小缺口：和磨白一樣是露出白色紙芯、變不回來，用磨白那一項
        candidate = dict(candidate, kind="whitening")
    for key, e in entries.items():
        if "match" in e and _matches(e["match"], candidate):
            return _entry(key, entries)
    return None


def _off_centre(result):
    """置中有沒有可能不到 PSA 10（含門檻邊緣分不出來的）。"""
    psa = ((result.get("caps") or {}).get("companies") or {}).get("PSA")
    return bool(psa) and (psa.get("grade") != "10" or psa.get("worst_case") != "10")


def summary(result, path=DEFAULT_RULES):
    """整次掃描 → [{key, name, status, status_zh, plain, reason, risk?, check?, do, dont, tools, count, faces, ids, found}]。
    只有 status = ok 的有 do 和 tools；其他的只有確認方法（check）、風險和不要做的事。

    每一種只出現一次。卡主標成「不是」的候選不算。同一個角上的幾個候選算一個角（count 和 found 數的是角）。排序：可以做 → 灰色地帶 → PSA 不接受 → 沒辦法救，
    同一類裡處數多的在前；「送件前拿卡和入套」放在「可以做」的最後。
    """
    entries = load(path)
    labels = result.get("labels") or {}
    groups = {}
    for face, v in (result.get("faces") or {}).items():
        for c in (v or {}).get("candidates") or []:
            if labels.get(face, {}).get(c.get("id")) == "not":
                continue
            e = advise(c, path)
            if e is None:
                continue
            g = groups.setdefault(e["key"], dict(e, count=0, faces={}, ids=[], _places=set(), _corner=True))
            corner = c.get("zone") == "corner" and c.get("where") in ("TL", "TR", "BR", "BL")
            place = (face, c.get("where")) if corner else (face, c.get("id"))   # 同一個角上的兩個候選算一個角
            g["_corner"] &= corner
            if place not in g["_places"]:
                g["_places"].add(place)
                g["count"] += 1
                g["faces"][face] = g["faces"].get(face, 0) + 1
            g["ids"].append(c.get("id"))
    if _off_centre(result):
        psa = result["caps"]["companies"]["PSA"]
        groups["centering"] = dict(_entry("centering", entries), count=1, faces={}, ids=[],
                                   found="置中最高 PSA %s%s" % (psa.get("grade"), "（門檻邊緣，可能是 10）" if psa.get("best_case") == "10" else ""))
    if result.get("faces"):
        groups["handling"] = dict(_entry("handling", entries), count=0, faces={}, ids=[])
    for g in groups.values():
        unit = "個角" if g.pop("_corner", False) else "處"
        g.pop("_places", None)
        g["found"] = g.get("found") or "、".join("%s %d %s" % (FACE_ZH.get(f, f), n, unit) for f, n in g["faces"].items())
    return sorted(groups.values(), key=lambda g: (ORDER.index(g["status"]), g["key"] == "handling", -g["count"]))
