"""第 9 輪 Q-018：README 講的「哪些是 PSA 公布的、哪些是推論、哪些校正過」要和規則檔記的一樣。期待值從 yaml 讀，不寫死今天的句子。"""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text("utf-8")
CEN = yaml.safe_load((ROOT / "rules" / "centering.yaml").read_text("utf-8"))
COND = yaml.safe_load((ROOT / "rules" / "psa_condition.yaml").read_text("utf-8"))
SENTENCES = [s for s in re.split(r"[。\n]", README) if s.strip()]
UNOFFICIAL = ("第三方", "官方沒有確認", "非官方", "不是官方", "只有 10 分的門檻是官方", "沒有官方根據", "不是 PSA 公布")


def test_readme_does_not_call_verified_psa_centring_unofficial():
    psa = CEN["companies"]["PSA"]
    if not psa.get("verified"):
        return
    grades = [g["grade"] for g in psa["grades"]]
    bad = [s for s in SENTENCES if "PSA" in s and ("置中" in s or "門檻" in s) and any(w in s for w in UNOFFICIAL)]
    assert not bad, bad
    published = [s for s in SENTENCES if "**PSA 公布的**" in s and "置中" in s]   # 三種的第一種要列出 PSA 自己公布的每一個分數
    assert published and all(g in published[0] for g in grades), published


def test_readme_does_not_say_nobody_checked_the_psa_page_when_the_rules_say_it_was():
    if "瀏覽器" not in COND.get("read_how", ""):
        return
    assert not any(w in README for w in ("沒有人打開原頁", "沒有人核對", "沒有核對過", "請自己打開")), "README 還說 PSA 的原頁沒有人對過"
    assert any(COND["read_on"] in s and "瀏覽器" in s for s in SENTENCES)


def test_readme_says_nothing_is_calibrated_while_the_rules_say_so():
    if COND.get("calibrated") is False:
        assert "calibrated: false" in README and any("校正過" in s and "還沒有" in s for s in SENTENCES)


def test_every_inference_the_condition_rules_tag_is_said_to_be_one():
    # psa_condition.yaml 標了（推論）的每一種，README 的推論那一段都要講到
    tagged = [k for k, v in COND["interpreted"].items() if "推論" in str(v)]
    words = {"corner_wear": "角", "edge_wear": "切邊磨白", "surface_wear": "壓痕"}
    line = next(s for s in SENTENCES if "本專案的推論" in s and "psa_condition.yaml" in s)
    assert all(words[k] in line for k in tagged), (tagged, line)
    for key in ("minor", "edge_single"):
        assert str(COND[key]["max_mm"]).rstrip("0").rstrip(".") + " mm" in line


def test_the_unsure_as_surface_wear_reading_is_listed_as_an_inference():
    # 第 9 輪審查 R1-8：分不出是污漬還是小凹點的當成表面磨損（7），PSA 沒有這樣寫：推論那一段要講到
    line = next(s for s in SENTENCES if "本專案的推論" in s and "psa_condition.yaml" in s)
    assert "污漬還是小凹點" in line and "表面磨損" in line, line


def test_q022_the_print_count_rule_is_listed_as_an_inference():
    # 第 10 輪 Q-022：印刷瑕疵的處數和大小（1.5 mm、3 mm、三處）是本專案定的，推論那一段要講到
    line = next(s for s in SENTENCES if "本專案的推論" in s and "psa_condition.yaml" in s)
    assert "印刷瑕疵" in line and "1.5 mm" in line and "3 mm" in line and "三處" in line, line


def test_q023_readme_no_longer_says_psa_lists_centring_only_to_7():
    # 第 10 輪 Q-023：PSA 公布到 5 分；只有比 5 還偏的「≤4」是本專案的顯示下限
    psa = CEN["companies"]["PSA"]
    assert "只列到 7" not in README and psa["floor"] in README
    assert any(psa["floor"] in s and "顯示下限" in s for s in SENTENCES)
