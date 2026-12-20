"""care（能不能救）的測試。執行：python -m pytest -q tests/test_care.py"""
import json
import re
from pathlib import Path

import pytest

from tcg_grader import care, damage, grade, reference, sweep

ROOT = Path(__file__).parent.parent
RAW = ROOT / "out" / "research" / "card_care_buy_list_raw.json"
SCANS = [ROOT / "out" / "scans" / s / "result.json" for s in ("20261219-065240-461a", "20261219-135751-927c")]
SOURCES = [ROOT / "tcg_grader" / n for n in ("damage.py", "reference.py", "sweep.py")]
# 改造（PSA 不評）的工具：名稱或網址出現這些字就不可以在 care.yaml 裡
ALTERATION = ("kurt", "miracle", "polish", "wax", "spray", "recovery", "card-tool", "procard", "vevor", "heat",
              "thermal", "screwdown", "humidity-storm", "isopropyl", "alcohol", "seort", "lasergrip", "burnisher",
              "stylus", "emboss", "roller", "microfiber", "壓點", "推凹",
              "補色", "裁切", "磨", "推角", "去刮痕", "噴劑", "上光", "上蠟", "熱壓", "酒精")


def _detector_kinds():
    """偵測器可能輸出的 (kind, class)：_CLASS 表、sweep 的常數，加上原始碼裡所有 kind = "..." 的字面值。"""
    out = dict(damage._CLASS)
    out.update(reference._CLASS)
    out.update({sweep.KIND_STAIN: "stain", sweep.KIND_UNSURE: "unsure", sweep.KIND_EDGE: "unsure"})
    for k in ("crease", "scratch", "pressure mark / dent"):          # sweep.py 第 796 行，class 一律 damage
        out[k] = "damage"
    for src in SOURCES:
        for line in re.findall(r"^\s*kind = (.+)$", src.read_text(), re.M):
            for name in re.findall(r'"([^"]+)"', line):
                if name not in ("glare", "rough"):                   # 反光區、粗糙區是 zones，不是候選
                    assert name in out, "原始碼有新的 kind 沒列進測試：%s" % name
    for k in grade.KIND_ZH:
        assert k in out, "grade.KIND_ZH 有 kind 沒有對到偵測器的 class：%s" % k
    return out


def _verified_links():
    if not RAW.exists():
        pytest.skip("沒有 out/research/card_care_buy_list_raw.json")
    return json.loads(RAW.read_text())[-1]["links"]


def test_every_detector_kind_has_advice():
    for kind, cls in _detector_kinds().items():
        zones = ("corner", "edge", "border", "surface") if kind == "whitening" else ("border", "surface", "edge")
        for zone in zones:
            e = care.advise({"kind": kind, "class": cls, "zone": zone})
            assert e is not None, (kind, cls, zone)
            assert e["status"] in care.ORDER


def test_mapping_is_the_expected_one():
    a = lambda **c: care.advise(c)["key"]
    assert a(kind="whitening", **{"class": "damage"}, zone="corner") == "corner_whitening"
    assert a(kind="whitening", **{"class": "damage"}, zone="edge") == "edge_whitening"
    assert a(kind="crease", **{"class": "damage"}, zone="border") == "crease"
    assert a(kind="scratch-like line", **{"class": "damage"}, zone="surface") == "scratch"
    assert a(kind="pressure mark / dent", **{"class": "damage"}, zone="border") == "dent"
    assert a(kind=sweep.KIND_STAIN, **{"class": "stain"}, zone="edge") == "stain"
    assert a(kind="white speck", **{"class": "unsure"}, zone="border") == "unsure"
    assert care.advise({"kind": "something new", "class": "damage"}) is None


def test_yaml_shape_and_wording():
    entries = care.load()
    assert set(e["status"] for e in entries.values()) <= set(care.ORDER)
    for key, e in entries.items():
        assert e["reason"] and "\n" not in e["reason"], key
        assert e["plain"] and "\n" not in e["plain"] and len(e["plain"]) <= 30, key      # 給一般人的一句話
        assert not re.search(r"N\d|條款", e["plain"]), "plain 不寫條款代碼：%s" % key
        assert re.search(r"N\d|條款|條文", e["reason"]), "reason 要寫出 PSA 的代碼或條文：%s" % key
        assert e["dont"], key
        assert len(e["do"]) <= 3 and len(e["tools"]) <= 3, key
        if e["status"] == "ok":
            assert e["do"] and e["tools"], key
        else:
            assert not e["do"] and not e["tools"], "只有完全不碰卡面的事給步驟和工具（不教人改卡）：%s" % key
            assert "評級費照收" in e["dont"], key
        if e["status"] == "grey":
            assert e.get("risk") and "\n" not in e["risk"], key
            assert e.get("check"), "灰色地帶要寫怎麼確認：%s" % key


def test_no_alteration_tool_anywhere():
    text = (ROOT / "rules" / "care.yaml").read_text().lower()
    tools = [t for e in care.load().values() for t in e["tools"]]
    for t in tools:
        s = (t["name"] + " " + t["url"]).lower()
        assert not any(w in s for w in ALTERATION), t
    bad = [l["url"] for l in _verified_links() if "不 OK" in l["treatment"]]
    assert bad and not any(u.lower() in text for u in bad)


def test_every_url_is_verified_and_ok_or_grey():
    links = {l["url"]: l for l in _verified_links()}
    urls = re.findall(r'https?://[^"\s]+', (ROOT / "rules" / "care.yaml").read_text())
    assert urls
    for u in urls:
        assert u in links, "不在核對過的連結裡：%s" % u
        l = links[u]
        assert l["status"] == "confirmed", u
        assert "OK" in l["treatment"] and "不 OK" not in l["treatment"] and "灰色地帶" not in l["treatment"], u   # 只放完全 OK 的


def test_summary_on_synthetic_result():
    r = {"faces": {"front": {"candidates": [
            {"id": "a", "kind": "whitening", "class": "damage", "zone": "corner"},
            {"id": "b", "kind": "white speck", "class": "unsure", "zone": "border"},
            {"id": "c", "kind": "crease", "class": "damage", "zone": "border"},
            {"id": "d", "kind": "dark mark", "class": "stain", "zone": "surface"}]},
         "back": {"candidates": [{"id": "e", "kind": "white speck", "class": "unsure", "zone": "border"}]}},
         "labels": {"front": {"c": "not"}},
         "caps": {"companies": {"PSA": {"grade": "10", "best_case": "10", "worst_case": "10"}}}}
    before = json.dumps(r, sort_keys=True)
    s = care.summary(r)
    assert json.dumps(r, sort_keys=True) == before                     # 不改傳進來的資料
    keys = [g["key"] for g in s]
    assert keys == ["unsure", "handling", "stain", "corner_whitening"]  # 卡主標「不是」的摺痕不算；置中是 10 不列
    assert s[0]["count"] == 2 and s[0]["found"] == "正面 1 處、背面 1 處"
    assert len(keys) == len(set(keys))


def test_two_candidates_on_one_corner_count_as_one_corner():
    # OLD 背面左上角有兩個候選（12.6 和 3.6）：送評前要注意的事寫「背面 4 個角」，不是「5 處」
    cs = [{"id": "c" + w, "kind": "whitening", "class": "damage", "zone": "corner", "where": w} for w in ("TL", "TR", "BR", "BL")]
    cs.append({"id": "cTL2", "kind": "whitening", "class": "damage", "zone": "corner", "where": "TL"})
    g = next(x for x in care.summary({"faces": {"back": {"candidates": cs}}}) if x["key"] == "corner_whitening")
    assert g["count"] == 4 and g["found"] == "背面 4 個角" and len(g["ids"]) == 5


@pytest.mark.parametrize("path", SCANS, ids=lambda p: p.parent.name)
def test_summary_on_real_scans(path):
    if not path.exists():
        pytest.skip("沒有這次掃描")
    r = json.loads(path.read_text())
    s = care.summary(r)
    ranks = [care.ORDER.index(g["status"]) for g in s]
    assert ranks == sorted(ranks)
    keys = [g["key"] for g in s]
    assert len(keys) == len(set(keys))
    n = sum(1 for f, v in r["faces"].items() for c in v.get("candidates", [])
            if r.get("labels", {}).get(f, {}).get(c["id"]) != "not")
    assert sum(len(g["ids"]) for g in s if g["key"] not in ("centering", "handling")) == n   # 每一個候選都有對到（count 數的是角，同一個角的兩個算一個）
    assert "handling" in keys and "centering" in keys                  # 兩次掃描置中都在 PSA 10 門檻邊緣
    print("\n" + path.parent.name)
    for g in s:
        print("  [%s] %s：%s｜%s" % (g["status_zh"], g["name"], g["found"] or "-", "；".join(g["do"]) or g["dont"]))


def test_a_nick_on_the_cut_edge_gets_the_wear_advice():
    # 第 5b 輪：切邊上的小缺口（damage 的 edge nick）和磨白一樣變不回來：角上的對到「角磨白」，切邊上的對到「切邊磨白」
    assert care.advise({"kind": "edge nick", "class": "damage", "zone": "corner"})["key"] == "corner_whitening"
    assert care.advise({"kind": "edge nick", "class": "damage", "zone": "edge"})["key"] == "edge_whitening"
