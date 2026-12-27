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


# ---------------------------------------------------------------- 第 11 輪 D-401、B-203：第二段的數字和出處

def _stage2_section():
    start = README.index("## 第二段：黑標檢查")
    return README[start:README.index("\n## ", start + 1)]


def test_r11_the_stage2_section_states_the_code_constants():
    from tcg_grader import blacklabel as bl
    sec = _stage2_section()
    assert "`REPEAT_SD_FLOOR` %g" % bl.REPEAT_SD_FLOOR in sec
    assert "%g × %g × s ÷ √次數" % (bl.K_SE, bl.MEDIAN_SE) in sec
    assert "%d 次以上掃描才用" % bl.MIN_SCANS in sec and "合起來 %d 次" % bl.MIN_SCANS in sec
    assert "超過 %g × s" % bl.FEW_K in sec
    assert "%g/%g 或更嚴的線永遠不說「在線內」" % (bl.ACCURACY_LINE, 100 - bl.ACCURACY_LINE) in sec
    tol = CEN["perfect_tolerance"]
    assert "確定超過 %g/%g（`perfect_tolerance` %s）" % (tol, 100 - tol, tol) in sec
    assert all(w in sec for w in bl.STATE_TEXT.values())


def test_r11_the_stage2_section_and_the_rules_name_the_same_sources_and_dates():
    sec, bgs, tag = _stage2_section(), CEN["companies"]["BGS"], CEN["companies"]["TAG"]
    for date in re.findall(r"\d{4}-\d\d-\d\d", bgs["source"]) + re.findall(r"\d{4}-\d\d-\d\d", tag["source"]):
        assert date in sec, date
    for page in ("beckett.com/grading/scale", "beckett.com/news/walking-bgs-process", "taggrading.com/pages/scale", "help.taggrading.com"):
        assert page in sec and (page in bgs["source"] or page in tag["source"]), page
    assert "沒有讀到" in bgs["source"] and "沒有讀到" in sec          # 現在的 Beckett 頁面沒有讀過：兩邊都要講
    row = next(g for g in bgs["grades"] if g["grade"] == "10 Pristine")
    assert row["back"] == 60 and "背面 %d/%d 以內" % (row["back"], 100 - row["back"]) in sec
    t = next(g for g in tag["grades"] if g["grade"] == "10 Pristine")
    assert "正面約 %g/%g、背面約 %g/%g" % (t["front"], 100 - t["front"], t["back"], 100 - t["back"]) in sec


def test_r11_bgs_is_partly_verified_and_the_readme_no_longer_calls_all_of_it_third_party():
    bgs = CEN["companies"]["BGS"]
    assert bgs["verified"] == "partial" and "60/40" in bgs["note"] and "這裡用 60" not in bgs["note"]   # 存檔寫 60/40：舊的「兩個來源不一樣」那一句換掉了
    assert "10 Pristine、9.5、9" in bgs["note"] and "沒有重新讀過" in bgs["note"]
    assert "BGS、SGC 的置中數字是第三方整理的" not in README and "BGS、SGC 的數字是第三方整理的" not in README


def test_r11_repair_readme_matches_the_code_on_floors_few_scans_and_the_band_rule():
    # 修復輪 R2-3、R2-9、R1-1、R1-6
    from tcg_grader import blacklabel as bl
    sec = _stage2_section()
    assert "比%s 小的傷找不到" % bl.FIND_FLOOR_TEXT in sec and "0.1–0.3 mm" not in README
    assert "超過 %g × s（再加上不會因為多掃而變小的部分）才判" % bl.FEW_K in sec
    assert "約 0.15–0.25 mm 寬時用得上" in sec
    assert "深色邊框 + 印刷框外圈貼著一條深色細線的卡" not in README


def test_r11b_readme_says_a_reading_past_the_line_but_not_certainly_past_is_unsure_and_the_count_is_information():
    # 第 11b 輪 E-1、E-2
    sec, tol = _stage2_section(), CEN["perfect_tolerance"]
    t = next(g for g in CEN["companies"]["TAG"]["grades"] if g["grade"] == "10 Pristine")
    assert "量到的比 %g/%g 偏、但沒有確定超過時是「還不能判」" % (tol, 100 - tol) in sec
    assert "量到的比 TAG 的線（正面 %g/%g、背面 %g/%g）偏、但沒有確定超過時是「還不能判」" % (t["front"], 100 - t["front"], t["back"], 100 - t["back"]) in sec
    assert "這個次數只是告訴你，不是叫你掃那麼多次" in sec


def test_r11b_repair_readme_says_one_or_two_scans_always_read_unsure_on_these_lines_and_inside_gives_no_count():
    # 第 11b 輪修復 F2：E-1a（1、2 次不管量到多少都是還不能判）、E-1c（3 次以上沒有比線偏：沒有原因、沒有次數）
    sec = _stage2_section()
    assert "只有 1、2 次掃描時，這些線不管量到多少都是「還不能判」" in sec
    assert "沒有比線偏時只列在「本程式沒檢查、確認不了的」裡" in sec
    assert "3 次以上還跨過線時（正面和 TAG 的線要量到的比線偏，見下一條）" in sec


# ---------------------------------------------------------------- 第 12 輪 R12-4、R12-5

def test_r12_4_the_readme_identity_contract_matches_the_code():
    from tcg_grader import reference
    keys = set(reference.with_note(reference.unknown_identity("Mon", "1")))
    line = next(s for s in SENTENCES if "`{name, set_id" in s)
    shown = set(re.search(r"`\{([^}]*)\}`", line).group(1).replace(" ", "").split(","))
    assert shown == keys, (shown ^ keys)
    assert "`unread`" in README and "`unknown_why`" in README and reference.TCGDEX in README
    assert any("日文或其他語言的卡不在裡面" in s for s in SENTENCES)


def test_r12_5_the_readme_and_the_rules_say_the_eye_appeal_rule_goes_both_ways():
    from tcg_grader import grade
    psa = CEN["companies"]["PSA"]
    date = re.search(r"\d{4}-\d\d-\d\d", psa["eye_appeal"]).group(0)
    assert date == "2026-12-24" and "兩個方向" in psa["eye_appeal"] and "很少見" in psa["eye_appeal"]
    row = next(s for s in README.split("\n") if s.startswith("| 置中最高只到 PSA N"))
    assert date in row and "eye_appeal" in row
    assert "剛好超過門檻一點、整體很好看的卡偶爾不降分" in row and "量起來在門檻內、但偏得影響觀感的卡偶爾也會降分" in row
    assert "剛好超過門檻一點、整體很好看的卡偶爾不降分" in grade.CEN_APPROX_TEXT and "量起來在門檻內、但偏得影響觀感的卡偶爾也會降分" in grade.CEN_APPROX_TEXT
    assert "剛好超過門檻一點的卡不一定會降分" not in README


# ---------------------------------------------------------------- 第 13 輪 R13-D

def _r13_section():
    return README[README.index("## 日文寶可夢、海賊王的卡"):README.index("## 第 13b 輪加的規則")]


def test_r13_d_the_readme_numbers_are_the_constants_in_the_code():
    from tcg_grader import blacklabel, card, centering, damage, glint, reference, slab, sweep
    sec = _r13_section()
    for t in ("至少 %d 格" % glint.MIN_DARK, "不到應該的 %d%% 時" % round(100 * glint.SEEN_MAX), "%.2f mm 內的位置佔一半" % sweep.RIM_MM, "`rim` %g 以上" % sweep.RIM_SHARE,
              "超過 %g mm" % sweep.MOVE_MM, "差 %d 個以上才算" % reference.MIN_TEXT, "假名 %d 個以上才算" % reference.KANA_MIN,
              "不到 %g ΔE" % damage.DE_WHITE, "差 %d px 以內的線段併成一條" % slab.MERGE_LOOSE_PX, "寬高比差 %d%% 以內才收" % round(100 * card.ASPECT_BAD),
              "寬高比又好 %d 個百分點以上才換" % round(100 * card.ASPECT_GAIN), "最外圈 %g mm" % sweep.EDGE_SAFE_MM):
        assert t in sec, t
    st2 = README[README.index("## 第二段：黑標檢查"):]
    assert "%.2f–%.2f mm 內還有一條夠清楚的線（支持率 %.2f 以上）" % (blacklabel.NEAR_MM + (blacklabel.MIN_COVER,)) in st2
    assert blacklabel.MIN_COVER == centering.MIN_COVER


def test_r13_d_the_readme_names_every_new_field_and_what_is_not_checked():
    sec = _r13_section()
    for f in ("glint_check", "relief_check", "verdict.shade", "merged.shade", "checked_in", "card.game", "card.mark", "back_design", "art_unknown", "edge_unsure", "said_not_in", "undecided"):
        assert f in sec, f
    assert "`psa_text`" in README.replace("merged.centring.", "") and "`split_text`" in README and "`game` = 日文寶可夢或海賊王的卡" in README
    for t in ("{frames, flagged}", "{face, id, score, text, confirmed, corner}", "{face, zone, where, where_zh, x_mm, y_mm, scans, ids, checked_in, text}",
              "`pokemon-en`（和", "`pokemon-ja`（日文", "`onepiece`（卡背", "`unknown`（是背面，看不出是哪一種", "寫 `ja`"):
        assert t in sec, t
    assert "英文閃卡正面是 11% 和 61%，日文滿版卡是 18% 和 21%" in sec and "37%" not in sec            # 第 13 輪修復 P2：說反過（英文的講成日文的）
    for t in ("沒有比對用的基準", "置中沒有量", "判不了壓痕", "滿版卡的角看過了，沒有記號不代表乾淨", "被手指擋住的切邊沒有另外標出來"):
        assert t in sec, t
    assert not any(w in sec for w in ("會過", "通過", "保證", "可以拿", "放大鏡", "手電筒"))


def test_r13_q030_the_readme_no_longer_says_the_owner_has_no_wide_outline():
    assert "卡主的卡沒有這種細線" not in README and "約 0.38 mm 的深色描邊" in README and "約 2.7 個百分點" in README


# ---------------------------------------------------------------- 第 13b 輪

def test_r13b_the_readme_has_the_new_rules_fields_and_numbers():
    from tcg_grader import glint, grade, sweep
    sec = README[README.index("## 第 13b 輪加的規則"):README.index("## 第二段：黑標檢查")]
    for f in ("kind_was", "verdict.owner_kinds", "{face, id, kind_zh, text}", "card_read", "{game, mark, unknown, conflict}", "{text, used, reads}", "`undecided` = `art`", "relief_check.shade"):
        assert f in sec, f
    assert "| %d 以上 |" % glint.MIN_DARK in sec and "%d 只比最後一次標錯的 %d 多 1 格" % (glint.MIN_DARK, glint.MIN_DARK - 1) in sec
    assert "九成" in sec and sweep.MIN_COVERED == 0.9 and sweep.SHADE_TEXT["frames"] in sec
    assert grade.PRINT_REPEAT_TEXT % (2, "這張卡的圖印到邊", "官方圖") in sec and grade.OWNER_KIND_TEXT % grade.KIND_ZH["crease"] in sec
    assert not any(w in sec for w in ("會過", "通過", "保證", "可以拿", "放大鏡", "手電筒"))
    assert "`excluded`" in _r13_section() and "`hint`" in _r13_section() and "`split` = `{used, combined}`" in README and "`kind`（第 13b 輪）" in README


def test_r13b_the_readme_keeps_a_marked_place_for_the_grading_service():
    assert README.count("## 評分服務") == 1 and README.index("## 評分服務") > README.index("## 檔案")


def test_r13b_the_service_section_says_what_the_service_does():
    import grade_service
    from tcg_grader import centering, service
    sec = README[README.index("## 評分服務"):README.index("<!-- 評分服務：結束 -->")]
    for t in ("預設埠 %d" % grade_service.PORT, "最大 %d MB" % (grade_service.MAX_PHOTO >> 20), "1 到 %d 張照片（合計最大 %d MB）" % (grade_service.MAX_PHOTOS, grade_service.MAX_REQUEST >> 20),
              "`why` = `holder`", "只看置中，不是預測分數", "連續 7 個以上的數字", "%d 秒沒有動靜" % grade_service.Handler.timeout, "/v1/quick", "/v1/full", "/v1/health", "一律標 `unsure`"):
        assert t in sec, t
    assert "左右 %g–%g mm、上下 %g–%g mm" % (centering.BACK_SUM_MM["lr"] + centering.BACK_SUM_MM["tb"]) in sec
    assert "還沒有寫" not in sec and ("正面：現在一律不算數" in sec) is (not service.FRONT_OK)
    assert not any(w in sec for w in ("會過", "通過", "保證", "可以拿", "有機會拿"))


def test_r13b_the_foil_wording_in_the_readme_is_the_page_wording():
    from tcg_grader import sweep
    sec = README[README.index("**閃膜上判不了壓痕。**"):README.index("**影片格數不夠時不猜。**")]
    assert "要 %d%%" % round(100 * sweep.MIN_COVERED) in sec and "看到幾次都是疑似" in sec and "還沒有解決" in sec


# ---------------------------------------------------------------- 第 14 輪

def test_r14_the_readme_says_how_each_axis_was_measured_and_what_is_still_not_judged():
    from tcg_grader import frameless, grade
    sec = README[README.index("## 第 14 輪加的規則"):README.index("## 第二段：黑標檢查")]
    for f in ("frame", "partial", "picture_frame", "picture", "soft", "cap", "show", "none", "outline_side", "disagree", "fold", "maybe_print", "print"):
        assert "`%s`" % f in sec, f
    assert "`{pct, sigma, mm, sigma_mm, border_mm, source, use, why, limits, check, text}`" in sec
    assert set(frameless.none("lr", "no_frame")) == set("pct sigma mm sigma_mm border_mm source use why limits check text".split())
    for t in ("沒有掃光影片的掃描", "淺色印刷上的白", "小缺口和灰塵", "從來不寫乾淨", "照片不會送出去", "只有一條規則：壓痕沒有檢查"):
        assert t in README, t
    assert grade.FOIL_TEXT in README and "還不會判滿版" not in README
    assert not any(w in sec for w in ("會過", "通過", "保證", "可以拿", "有機會拿", "放大鏡", "手電筒"))


def test_r14_the_readme_names_no_scan_and_uses_the_button_words():
    assert not re.search(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{4}\b(?![0-9a-f-])", README.replace("`c001`", "")), "掃描的短 id"
    assert "或「太淡」" not in README and "別次按「不是」或「看不出來」的" in README

