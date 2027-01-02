"""判定：把量到的東西變成一句話，另外存一組數字（特徵向量）給以後對照真實 PSA 分數用。

先講清楚：目前沒有任何一張卡的真實 PSA 分數可以對照，所以這裡只有固定規則，沒有機率。
verdict 的 predicted 是照 PSA 公布的文字和量到的數字推的分數範圍（見 predicted()），沒有校正過。
判定只會是下面其中一種，每一種都附一行原因：
  insufficient   照片不足以判斷
  centering      置中最高只到 PSA N（各家門檻在 rules/centering.yaml）
  damage         有 N 處疑似傷痕要確認；或有確定的傷（state no10 的第一個原因是傷）
  clean_pending  沒有看到傷痕，但有 N 處疑似污漬要清潔後重拍再判
  clean          目前看不到擋住 PSA 10 的問題
另外每次都給一個蓋章的狀態（verdict 的 state）：no10 上不了 PSA 10（只給確定的證據，見 _decisive）、check 要先確認、
clear 看不到阻礙、insufficient 照片不足；以及照 PSA 公布的卡況描述推的上限（psa_condition，rules/psa_condition.yaml，沒有校正過）。
污漬（stain）和「污漬或小凹點分不出來」（unsure）不當成傷痕；反光區裡的東西不算；AI 的意見不影響判定。
人按了「不是」的候選不算，按了「是傷」的一定算；按了「印刷瑕疵」的不是傷，只經過 print_rule 的上限（第 7c 輪）。
"""
import copy
import math
import re
import traceback

import numpy as np

from . import frameless
from . import rules as rules_mod
from .damage import LIKELY, NOT_TEXT, STRIP_MM, same_place
from .card import CARD_H_MM, CARD_W_MM, SIDES, edge_offset, homography, to_image
from .centering import _ratio

FACES = ("front", "back")
CORNERS = ("TL", "TR", "BR", "BL")
BLOCK_SCORE = 3.0       # 傷痕候選的分數到 3.0 才算進「疑似傷痕 N 處」：五張真實照片裡，看放大圖不像傷的 3 個候選是 2.01、2.07、2.66，
                        # 卡主確認的指甲壓痕在單張照片是 3.27–3.46（掃光影片裡是 7.9 和 8.6）、四個角的磨白 3.8–13.4；2.0–3.0 的照樣列在清單裡，標成「弱」
UNCHECKED = 0.5         # 一個角或一條邊有一半以上的長度沒判到（被反光、閃膜擋住，或最外圈和背景分不開）= 這裡的白邊沒檢查：
                        # back_landscape 右上角 94% 在反光裡，量到「白邊 0.0 mm」，同一張卡在另一張照片是 2.1 mm
# 第 7 輪（E2）：「沒找到磨白」只有在這張照片看得到淡的磨白時才算檢查過。damage 每一區記了 need_de = 最外圈要比同一邊白多少才會被判成白邊。
# 卡主確認的磨白裡最淡的是 Sylveon 背面左下角：白邊像素平均比同一邊白 13.1–15.8 ΔE（OLD、NEW，原圖和縮到 30、28、25、22、20 px/mm 全部量過，
# 最低 13.06 在 OLD 縮到 22 px/mm）。門檻比這個還高的地方，那個角就算真的磨白也看不出來：寫「判不了有沒有磨白」，不寫成沒有。
# 量測見 out/build/wf7/evidence/e1/（SYL3 背面左下、右下角的 need_de 是淺色有花紋的背景把門檻拉高的，不是解析度）。
FAINT_DE = 13.0
MIN_RING_PPM = 20.0     # 縮小解析度實驗只做到 20 px/mm（OLD、NEW 背面 8 個卡主確認的角都還找得到）；更低的沒有量過，寫「解析度不夠」
PAIR_TOL_MM = 0.6       # 不同來源（照片、參考比對、掃光、第二張照片）相距 0.6 mm 內算同一個：和 damage.PAIR_TOL_MM 一樣
MANUAL_SIGMA_MM = 0.05  # 手動拉的線，每邊當成 ±0.05 mm：放大鏡是 4 倍，手指移一個螢幕點約 0.04 mm
NEUTRAL = {"worst": 50.0, "best": 50.0, "worst_sigma": 0.0, "best_sigma": 0.0}   # 沒拍的那一面：先當成不擋
ZH = {"front": "正面", "back": "背面", "top": "上邊", "right": "右邊", "bottom": "下邊", "left": "左邊",
      "TL": "左上角", "TR": "右上角", "BR": "右下角", "BL": "左下角"}
KIND_ZH = {"whitening": "白邊／磨白", "edge nick": "小缺口", "white speck": "白點", "dark speck": "黑點", "scratch-like line": "像刮痕的細線",
           "pressure mark / line": "壓痕或線", "pressure mark / dent": "壓痕或凹痕", "scratch": "刮痕", "crease": "摺痕或長壓痕",
           "stain / dent": "污漬或凹點", "dark mark": "深色痕跡", "discoloured area": "變色的一片", "rough patch": "粗糙的一片"}
AREA_KINDS = ("rough patch", "discoloured area")        # 這幾種是一片，不是一個點：手機上畫成半透明的區塊
LEVEL = {"高": 2, "中": 1, "低": 0}
SLAB_REF_TEXT = "隔著評級盒看到的，可能是塑膠上的灰塵、刮痕或反光，只供參考"   # 卡片在評級盒裡時每個候選的說明（class slab_ref，scan.demote_slab）
SLAB_EDGE_TEXT = "卡片的切邊貼著評級盒的內框，隔著盒子看不清楚，沒檢查"        # 評級盒裡的卡：最外圈和盒子分不開（unchecked 的 slab_edge）
SLAB_FAINT_TEXT = "隔著評級盒看不出淡的磨白，是盒子的關係，不用重拍"
SLAB_WHY_TEXT = "隔著評級盒，卡片最外圈看不清楚，是盒子的關係，不用重拍"   # 評級盒裡的卡沒檢查到的角和邊：一句話講原因
_CLASS_RANK = {"stain": 1, "unsure": 2, "damage": 3}
# 第 7e 輪：只在一張照片看到的小白點（damage 的 small_speck：白點，「分不出來」，從來不算傷）收成一行，不算疑似污漬（白霧裡的小黑點也一樣，見 dust_like）。
# 舊遮罩拿掉以後，反光的背面多出很多小白點（461a 背面 5 → 28），卡主嫌疑似太多。收的是：1 mm 內沒有別的候選（speck_isolated，多半是灰塵），
# 或在邊框的白霧反光裡（in_band_veil：一群一群的亮點，多半是反光）。量測（out/build/wf7e/lists/specks_mine.txt）：十次掃描 75 個小白點，
# 不孤立的 40 個裡 37 個在白霧裡（461a、927c 背面的左右框；卡主確認右邊 39–41 mm 那片是光），另外 3 個在 4173 背面（不收）。
# 收起來的照樣列得出來、照樣可以按「是傷」；整張卡合起來時，兩次在同一個位置看到的照舊列出來（_fold 和 card_merge）。
DUST_TEXT = "另有 %d 個小%s點只在這張照片看到，多半是灰塵%s：把灰塵吹掉再掃一次，還在的才會列出來"
DUST_SLAB_TEXT = "另有 %d 個隔著評級盒看到的小白點只在這張照片看到，多半是塑膠上的灰塵：收起來不列，不用再拍"
DUST_CARD_TEXT = "只有第 %d 次看到的小點，別次沒有在這裡看清楚：多半是灰塵%s，把灰塵吹掉再掃一次，還在的才會列出來"
VEIL_TEXT = "看到 %d 次，每一次都在邊框反光的那一片裡、位置都對不上：分不出是不是反光，換個角度再掃一次，不在反光裡還看得到的才會列出來"
VEIL_ONCE_TEXT = "只有第 %d 次看到，而且在邊框反光的那一片裡：分不出是不是反光，換個角度再掃一次，不在反光裡還看得到的才會列出來"
# 第 7e 輪 L-3：白霧裡看不出小白點的原因每一處不一樣。太亮的反光換個角度會變；印刷紋理太粗的地方（damage._texture_bound）換角度也一樣，
# 不叫人換角度，照實講
VEIL_PRINT_TEXT = "看到 %d 次，每一次都在邊框白霧那一片裡、位置都對不上；那裡的印刷紋理太粗，小點和紋理分不出來，換個角度拍也一樣，所以不列"
VEIL_PRINT_ONCE_TEXT = "只有第 %d 次看到，在邊框白霧那一片裡；那裡的印刷紋理太粗，小點和紋理分不出來，換個角度拍也一樣，所以不列"
DUST_CARD_ONE = "只在這次看到的小點：多半是灰塵%s，把灰塵吹掉再掃一次，還在的才會列出來"
# 第 7e 輪審查：這張卡別次掃描在同一處也看到的（cards.seen_again），不能說「只在這張照片看到」。照樣收成一行（單次的頁面不多出疑似污漬：
# 十次掃描量過，攤開來 461a、927c、d880、c886 的疑似污漬會比上一版多 4–12 個，大多分數 2–3），但講實話，整張卡那一頁照列
DUST_AGAIN_TEXT = "%d 個這張卡別次掃描也在同一處看到，不是只有這次：整張卡那一頁列成污漬或分不出來的小點"


def dust_like(c):
    """只在這張照片看到、像灰塵或反光亮點的小點（見 DUST_TEXT）：類別「分不出來」（隔著評級盒的看原本的類別）的小白點，孤立或在邊框的白霧裡；
    或白霧裡的小黑點（c886 正面上框白霧裡 4 個：亮的白霧裡的灰塵看起來是黑的）。"""
    cls = c.get("class_was") if c.get("class") == "slab_ref" else c.get("class")
    if cls != "unsure":
        return False
    if c.get("kind") == "dark speck":
        return bool(c.get("in_band_veil"))
    return bool(c.get("small_speck") and (c.get("speck_isolated") or c.get("in_band_veil")))


def _dust_why(cs):
    return "或反光的亮點" if any(c.get("in_band_veil") for c in cs) else ""


def _dust_text(cs, n_again=0):
    """n_again = 裡面有幾個是這張卡別次掃描也看到的（排在 cs 的最後面）。"""
    if all(c.get("class") == "slab_ref" for c in cs):  # 隔著評級盒：塑膠上的灰塵，不用再拍（和 SLAB_REF_TEXT 一樣）
        return DUST_SLAB_TEXT % len(cs)
    once = cs[:len(cs) - n_again]
    head = DUST_TEXT % (len(once), "白" if all(c.get("kind") == "white speck" for c in once) else "", _dust_why(once)) if once else ""
    if not n_again:
        return head
    return head + "；另有 " + DUST_AGAIN_TEXT % n_again if once else "另有 %d 個小點收成一行：" % n_again + DUST_AGAIN_TEXT % n_again


# ---------------------------------------------------------------- 候選：合併、說明

def _where(c):
    """候選在哪個角或哪一邊（有些來源沒有填）。"""
    x, y = c["x_mm"], c["y_mm"]
    if c.get("zone") == "corner":
        return ("T" if y < CARD_H_MM / 2 else "B") + ("L" if x < CARD_W_MM / 2 else "R")
    d = {"left": x, "right": CARD_W_MM - x, "top": y, "bottom": CARD_H_MM - y}
    return min(d, key=d.get)


def explain(c):
    """補上給人看的文字：種類、位置，還有兩個分數因子各自是什麼意思。"""
    a, pe = float(c.get("anomaly_strength") or 0.0), float(c.get("print_expected") or 0.0)
    where = str(c.get("where") or _where(c))
    c["where"] = where
    c["kind_zh"] = KIND_ZH.get(c.get("kind"), str(c.get("kind", "")))
    if c.get("zone") == "surface":                      # 卡面中間的：直接說離左邊、上邊多遠
        c["where_zh"] = "卡面（左起 %.0f mm、上起 %.0f mm）" % (c["x_mm"], c["y_mm"])
    elif where in SIDES:
        c["where_zh"] = ZH[where] + ("（左起 %.0f mm）" % c["x_mm"] if where in ("top", "bottom") else "（上起 %.0f mm）" % c["y_mm"])
    else:
        c["where_zh"] = ZH.get(where.split("-")[0], where)
    c["strength_text"] = "和周圍差多少：%s（%.1f）" % ("很明顯" if a >= 6 else "看得出來" if a >= 3 else "很淡", a)
    c["print_text"] = "這裡本來有沒有印刷：%s（%.0f%%）" % (
        "沒有，單色的地方" if pe < 0.2 else "可能有" if pe < 0.6 else "有，多半是印刷", 100 * pe)
    c["shape"] = "area" if c.get("kind") in AREA_KINDS or c.get("area_mm2", 0) >= 4.0 else "spot"
    return c


DENT_KIND = "pressure mark / dent"                      # 掃光影片看到的壓痕
LINE_KINDS = ("scratch-like line", "pressure mark / line")   # 照片看到的線


def _absorbs(k, c):
    """照片的線 k 只合掉中心在它自己外框裡（容許 PAIR_TOL_MM）的掃光壓痕 c：一條長的線才不會把旁邊另一段壓痕吃掉
    （第 7e 輪：d880 背面 4.4 mm 的線把 35.0 mm 那段指甲壓痕合掉，那一段的位置就不見了）。其他的照 same_place。"""
    if k.get("kind") not in LINE_KINDS or c.get("kind") != DENT_KIND:
        return True
    return abs(c["x_mm"] - k["x_mm"]) <= k["w_mm"] / 2 + PAIR_TOL_MM and abs(c["y_mm"] - k["y_mm"]) <= k["h_mm"] / 2 + PAIR_TOL_MM


def _one_mark(a, b):
    """污漬類（污漬、分不出來）的兩筆：一筆的中心落在另一筆的外框裡，是同一個記號（大小差多少都一樣）。
    第 7e 輪 P-1：9be7 正面左上同一塊記號，掃光影片報 0.75×1.25 mm、照片報 1.6×4.3 mm（差 3.4 倍，same_place 不合），列了兩次。
    十次掃描的 20 面（第 7e 輪的結果）裡，污漬類的兩筆一筆的中心在另一筆外框裡的只有 3 對（out/build/wf7e/repair2-pipe/stain_pairs.txt），
    看放大圖都是同一塊（另外兩對：927c 正面上邊、2bb3 背面）；小白點一粒一粒的外框很小，不會這樣包住別的。"""
    inside = lambda u, v: abs(u["x_mm"] - v["x_mm"]) <= v["w_mm"] / 2 and abs(u["y_mm"] - v["y_mm"]) <= v["h_mm"] / 2
    return a.get("class") != "damage" and b.get("class") != "damage" and (inside(a, b) or inside(b, a))


def merge(groups):
    """把幾個來源的候選合成一張清單：同一個地方、同一類的只留分數最高的那個，其他來源記在 sources 裡。分數高的在前。

    傷痕和污漬（stain / unsure）不互相合併：污漬旁邊剛好有一個弱的傷痕候選時，兩筆都留，
    不會把污漬的高分算成傷痕（污漬不能拉低判定）。大小差很多的（整條白邊和上面的一個小點）也不算同一個。
    groups = [候選 list, ...]；每個候選要有 x_mm、y_mm、w_mm、h_mm，分數取 score（沒有就 strength、再沒有就 anomaly_strength）。
    """
    items = []
    for g in groups:
        for c in g:
            c = {k: v for k, v in c.items() if not isinstance(v, np.ndarray)}
            c["score"] = float(c.get("score", c.get("strength", c.get("anomaly_strength", 0.0))) or 0.0)
            c["sources"] = sorted(set(c.get("sources") or [c.get("source", "photo")]))
            items.append(c)
    items.sort(key=lambda c: (-c["score"], c.get("id", "")))
    kept = []
    for c in items:
        same = next((k for k in kept if (k.get("class") == "damage") == (c.get("class") == "damage") and shade(k) == shade(c)
                     and (undecided(c) or not undecided(k))                    # 確定的不併進「可能是反光」的那一筆
                     and (same_place(c, k, PAIR_TOL_MM) and _absorbs(k, c) or _one_mark(c, k))), None)
        if same is None:
            kept.append(explain(c))
            continue
        if c.get("kind") == DENT_KIND and same.get("kind") in LINE_KINDS:   # 照片的線和掃光的壓痕是同一處：照掃光的講成壓痕，位置照切邊講
            same["kind"] = DENT_KIND
            # 位置和大小也照掃光的壓痕：照片的線比較長（d880 背面 4.4 mm），整張卡合起來時會把隔壁那一段壓痕（35 mm）連成同一處
            same.update({k: c[k] for k in ("x_mm", "y_mm", "w_mm", "h_mm") if k in c})
            if same.get("zone") == "surface" and c.get("zone") == "border":
                same["zone"], same["where"] = c["zone"], c.get("where")
            explain(same)
        same["sources"] = sorted(set(same["sources"] + c["sources"]))
        if c.get("shots") or same.get("shots"):
            same["shots"] = sorted(set(same.get("shots", []) + c.get("shots", [])))
        if _CLASS_RANK.get(c.get("class"), 0) > _CLASS_RANK.get(same.get("class"), 0):
            same["class"], same["class_text"] = c["class"], c.get("class_text")   # 污漬和「分不出來」疊在一起：當成分不出來
    return kept


HIDDEN_TEXT = {"covered": "被手指或東西蓋住，沒檢查", "edge": "這裡的切邊在照片裡確認不了，沒檢查"}


def unchecked(face):
    """這一面哪些角、哪些邊的白邊其實沒有檢查到。回傳 [{"where", "why": "glare" | "outer", "text"}]。

    glare = 一半以上被反光或閃膜擋住；outer = 最外圈和背景分不開（背景和白邊一樣亮）而且沒有量到白邊；
    slab_edge = 同一件事發生在評級盒裡的卡（face.in_slab）：卡片的切邊貼著盒子的內框，是盒子的關係，不是背景、不叫人重拍（第 7 輪，卡主：
           「如果是因為戴殼原因就算了」）。評級盒裡的 faint 也一樣講成盒子的關係（slab: True 的項目都不叫人重拍）；
    covered = 被手指或東西蓋住；edge = 照片裡確認不了那一邊的切邊（兩個都只有照印刷找外框的那一面才有，見 printmatch）；
    blur = 這一面的照片糊了，傷痕整面沒有檢查（damage_checked 是 False，見 quality.MAX_PRINT_EDGE_MM）；
    foil = 滿版卡（face.full_art）那一面的角和邊：滿版卡的邊和角找過、找到的照列，但小而淡的會看漏，不算檢查過（FOIL_TEXT；不是照片不足，不叫人重拍）。
           第 14 輪：只看 full_art，和置中有沒有量到無關——滿版卡的置中現在量得到，邊和角不能因此變成檢查過。
           第 5c 輪修正：滿版卡那一面的四個角、四條邊一律是 foil，不管閃膜擋住多少——找到的傷照樣算，但沒找到不能當成沒有
           （同一張卡兩次拍攝，閃膜擋住的地方不一樣，章不能跟著變：UMB1 擋住三處、UMB2 都沒擋住）。
    沒檢查到的地方不能寫成「白邊 0.0 mm」，判定也不能說沒問題。
    """
    if face.get("damage_checked") is False:
        return [{"where": n, "why": "blur", "text": "照片糊了，沒檢查"} for n in CORNERS + SIDES]
    if face.get("full_art"):
        zs = {n: st for g in ("corners", "edges") for n, st in ((face.get("zones") or {}).get(g) or {}).items()}
        hid = {n: st["skip"] for n, st in zs.items() if st and st.get("skip") in HIDDEN_TEXT}   # 第 15 輪 L：被蓋住、找不到切邊的沒有看過，不能說「看過了」
        return [{"where": n, "why": hid.get(n, "foil"), "text": HIDDEN_TEXT[hid[n]] if n in hid else FOIL_TEXT} for n in CORNERS + SIDES]
    z, out = face.get("zones") or {}, []
    ppm = face.get("px_per_mm")
    # faint（第 7d 輪）：量到一點白（whitened_mm > 0）但那裡沒列出傷痕，照樣算看不出淡的磨白（c886 背面右下角：need_de 31.4、白 0.2 mm，以前算成檢查過）
    found = {c.get("where") for c in face.get("candidates") or [] if c.get("zone") in ("corner", "edge") and c.get("class") == "damage"
             and not c.get("owner") and not c.get("reported")}      # 你補報的（第 20 輪）不是程式看到的：不能拿來說那裡檢查過
    low_res = isinstance(ppm, (int, float)) and 0 < ppm < MIN_RING_PPM
    for group, names in (("corners", CORNERS), ("edges", SIDES)):
        for n in names:
            st = (z.get(group) or {}).get(n)
            if not st:
                continue
            need = st.get("need_de")
            seen_white = bool(st.get("whitened_mm")) and n in found
            if st.get("skip") in HIDDEN_TEXT:                # 第 15 輪 L：外框照印刷找的那一面
                out.append({"where": n, "why": st["skip"], "text": HIDDEN_TEXT[st["skip"]]})
            elif st.get("judged_fraction", 1.0) < UNCHECKED:
                out.append({"where": n, "why": "glare", "text": "反光或閃膜擋住，沒檢查"})
            elif st.get("outer_unjudged_fraction", 0.0) > UNCHECKED and not seen_white:   # 量到一點白、卻沒列出傷痕：照樣沒看清楚
                out.append({"where": n, "why": "slab_edge", "slab": True, "text": SLAB_EDGE_TEXT} if face.get("in_slab")
                           else {"where": n, "why": "outer", "text": _outer_text(st)})
            elif not seen_white and (low_res or (isinstance(need, (int, float)) and need > FAINT_DE)):
                out.append({"where": n, "why": "faint", "need_de": need,
                            **({"slab": True, "text": SLAB_FAINT_TEXT} if face.get("in_slab") else
                               {"text": "解析度不夠，判不了有沒有磨白" if low_res else "這張照片在這裡看不出淡的磨白，判不了有沒有磨白"})})
    return out


def _outer_text(st):
    """最外圈和背景分不開的那一區：沒判到的是哪一段（第 7d 輪，damage 的內帶統計）。內帶在這一區一半以上的位置有判、
    而且看得出淡的磨白（need_de_inner 不超過 FAINT_DE），才說再往內有檢查；只講判過的，不多講。"""
    if (st.get("inner_judged_fraction") or 0.0) >= UNCHECKED and isinstance(st.get("inner_from_mm"), (int, float)):
        need = st.get("need_de_inner")
        if isinstance(need, (int, float)) and need <= FAINT_DE:
            return "最外面一圈和背景分不開、沒檢查，再往內到 %.1f mm 有檢查" % STRIP_MM
        return "最外面一圈和背景分不開、沒檢查，再往內也看不出淡的磨白"
    return "最外圈約 %.1f mm 和背景分不開、沒檢查" % STRIP_MM


# ---------------------------------------------------------------- 你自己判的角（第 7d 輪）
#
# 程式沒判到的角（反光、最外圈和背景分不開、看不出淡的磨白、滿版閃卡）：你看放大圖自己判，標在這一面的標記裡，key 是 "corner:TL"
# （候選的 id 沒有冒號，撞不到）。值：damage = 有白邊、not = 沒有、None = 取消（和候選用同一個 API，scan.label）。
# damage：和你按了「是傷」的角磨白候選完全一樣算（確定的、進 psa_condition、整張卡帶到那個實體角、不會被降）；
# not：這一次這個角算檢查過（不再列成沒看清楚、不擋範圍變窄）。整張卡合起來時，not 不能蓋過別次程式在那裡找到的磨白。
# 只能標在程式沒判、也沒有確定的傷的角上（corner_ask）；評級盒裡、照片糊了的那一面不能標。
OWNER_PREFIX = "corner:"
OWNER_VALUES = ("damage", "not")
OWNER_WHYS = ("glare", "outer", "faint", "foil")      # 這幾種沒判的角可以讓你自己判（糊了的、評級盒的不行）


def corner_key(where):
    return OWNER_PREFIX + where


def _corner_xy(where):
    return (0.0 if where in ("TL", "BL") else CARD_W_MM, 0.0 if where in ("TL", "TR") else CARD_H_MM)


def _owner_cand(where):
    """你標了「有白邊」的角 → 一個和「是傷」的角磨白候選一樣算的候選（不存進結果，判定時才加）。"""
    x, y = _corner_xy(where)
    return {"id": corner_key(where), "zone": "corner", "where": where, "kind": "whitening", "kind_zh": KIND_ZH["whitening"],
            "where_zh": ZH[where], "class": "damage", "score": 0.0, "x_mm": x, "y_mm": y, "w_mm": 0.0, "h_mm": 0.0,
            "sources": ["owner"], "owner": True}


def _tool_decisive_at(d, face_labels, where):
    """程式在這一面的這個角已經有確定的傷（磨白、小缺口、你按了是傷的候選）。你補報的（第 20 輪）不是程式看到的：不能蓋掉你自己判的角（會變寬鬆：上限 8 變 8–9）。"""
    for c in d.get("candidates") or []:
        if c.get("owner") or c.get("reported") or c.get("zone") != "corner" or c.get("where") != where:
            continue
        lab = label_of({"f": face_labels}, "f", c)
        if lab not in ("not", "faint", "print") and _decisive(c, lab):
            return True
    return False


def corner_ask(d, face_labels, where):
    """這一面的這個角可不可以讓你自己判：可以回傳 None，不行回傳一句原因（scan.label 回 400 用）。"""
    if where not in CORNERS:
        return "沒有這個角"
    if not d or not d.get("ok"):
        return "這一面沒有判"
    if d.get("in_slab"):
        return "隔著評級盒，角上的白分不出是卡片還是塑膠，這裡不能自己判"
    if d.get("damage_checked") is False:
        return "這一面的照片糊了，放大圖也看不清楚"
    if _tool_decisive_at(d, face_labels, where):
        return "程式在這個角已經找到確定的磨白或缺口"
    why = next((u["why"] for u in unchecked(d) if u["where"] == where), None)
    if why in HIDDEN_TEXT:                              # 第 15 輪 L：放大圖一樣看不到
        return HIDDEN_TEXT[why] + "：放大圖也看不出來，可以再掃一次"
    if why not in OWNER_WHYS:
        return "這個角程式已經判過了"
    return None


def with_owner(result):
    """把你自己判的角放進這次掃描（回傳新的 result，原本的不改；已經放過的不重複放）：
    damage → 這一面多一個你確認的角磨白候選（程式在那裡已經有確定的傷就不加）；not → 那個角這次算檢查過（只在 corner_ask 允許時）。
    有放到的面多 owner_corners = {角: 值}，unchecked 改成拿掉那些角的清單。"""
    labels = result.get("labels") or {}
    faces = dict(result.get("faces") or {})
    changed = False
    for f, d in faces.items():
        lab = labels.get(f) or {}
        mine = {k[len(OWNER_PREFIX):]: v for k, v in lab.items()
                if isinstance(k, str) and k.startswith(OWNER_PREFIX) and v in OWNER_VALUES and k[len(OWNER_PREFIX):] in CORNERS}
        if not mine or not d or not d.get("ok") or d.get("in_slab") or d.get("damage_checked") is False:
            continue
        cands, applied = [c for c in d.get("candidates") or [] if not c.get("owner")], {}
        for w, v in sorted(mine.items()):
            if v == "damage" and not _tool_decisive_at(d, lab, w):
                cands.append(_owner_cand(w))
                applied[w] = v
            elif v == "not" and corner_ask(d, lab, w) is None:
                applied[w] = v
        if applied:
            faces[f] = dict(d, candidates=cands, owner_corners=applied,
                            unchecked=[u for u in unchecked(d) if u["where"] not in applied])
            changed = True
    return dict(result, faces=faces) if changed else result


def corner_asks(result):
    """給網頁的：每一面可以讓你自己判的角（程式沒判、也沒有確定的傷），和已經判了的角。
    [{"face", "where", "key", "value", "x_mm", "y_mm", "why", "text"}]；放大圖就是這一面這個角的 corner_<角> 那張圖。"""
    labels = result.get("labels") or {}
    out = []
    for f in FACES:
        d = (result.get("faces") or {}).get(f)
        if not d or not d.get("ok"):
            continue
        lab = labels.get(f) or {}
        raw = {u["where"]: u for u in unchecked(d)}
        applied = (with_owner({"faces": {f: d}, "labels": {f: lab}})["faces"][f].get("owner_corners")) or {}
        for w in CORNERS:
            if corner_ask(d, lab, w) is not None and w not in applied:
                continue
            x, y = _corner_xy(w)
            u = raw.get(w) or {}
            out.append({"face": f, "where": w, "key": corner_key(w), "value": applied.get(w), "x_mm": x, "y_mm": y,
                        "why": u.get("why"), "text": u.get("text")})
    return out


# ---------------------------------------------------------------- 置中：手動框線、各家上限

def _from_widths(w, sigma):
    """四邊的邊框寬度 → 和 centering.measure 同樣的欄位（給規則表用）。"""
    lr, slr = _ratio(w["left"], w["right"], sigma, sigma)
    tb, stb = _ratio(w["top"], w["bottom"], sigma, sigma)
    left = 100 * w["left"] / (w["left"] + w["right"])
    top = 100 * w["top"] / (w["top"] + w["bottom"])
    return {"ok": True, "manual": True, "confidence": "手動",
            "sides": {s: {"ok": True, "width_mm": float(w[s]), "sigma_mm": sigma} for s in SIDES},
            "lr": lr, "lr_sigma": slr, "tb": tb, "tb_sigma": stb,
            "left_pct": float(left), "right_pct": float(100 - left), "top_pct": float(top), "bottom_pct": float(100 - top),
            "worst": max(lr, tb), "best": min(lr, tb), "worst_sigma": slr if lr >= tb else stb,
            "best_sigma": stb if lr >= tb else slr, "sigmas": {s: sigma for s in SIDES}}


def manual_centering(loc, corners_mm, lines_mm):
    """用人拉的框線重算置中。

    corners_mm：四個外角 [[x, y] × 4]（TL、TR、BR、BL），單位是「自動定位的卡片座標」mm（手機上那張轉正圖的座標）。
    lines_mm：印刷框四條線在同一個座標裡的位置 {"left": x, "right": x, "top": y, "bottom": y}。
    邊框寬度 = 新的外緣直線到印刷框線的距離，再加上自動量到的外緣彎曲量（卡片彎的時候，外緣中段不在兩個角的連線上）。
    框線交叉或寬度不是正的就丟 ValueError。回傳和 centering.measure 同樣的欄位，多了 corners_px、corners_mm、lines_mm。
    """
    c = np.asarray(corners_mm, np.float64)
    if c.shape != (4, 2) or not np.isfinite(c).all() or np.abs(c - [[0, 0], [CARD_W_MM, 0], [CARD_W_MM, CARD_H_MM], [0, CARD_H_MM]]).max() > 10:
        raise ValueError("外角的位置不對（最多只能離自動找到的角 10 mm）")
    try:
        ln = {s: float(lines_mm[s]) for s in SIDES}
    except (KeyError, TypeError, ValueError):
        raise ValueError("印刷框四條線沒有給齊")
    px = np.stack(to_image(loc["Hinv"], c[:, 0], c[:, 1]), 1)
    T = homography(px) @ np.asarray(loc["Hinv"])            # 自動的卡片座標 → 手動的卡片座標
    ax, ay = np.linspace(5.0, CARD_W_MM - 5.0, 31), np.linspace(5.0, CARD_H_MM - 5.0, 31)   # 和自動量測同一段：兩頭各留 5 mm（圓角）
    w = {"left": np.mean(to_image(T, ln["left"] + 0 * ay, ay)[0]),
         "right": CARD_W_MM - np.mean(to_image(T, ln["right"] + 0 * ay, ay)[0]),
         "top": np.mean(to_image(T, ax, ln["top"] + 0 * ax)[1]),
         "bottom": CARD_H_MM - np.mean(to_image(T, ax, ln["bottom"] + 0 * ax)[1])}
    if "edge_curve" in loc:                                 # 彎曲量沿著整條邊取平均（自動量測也是這樣；只取中點會多算，實測最多差 0.25 mm）
        for s in SIDES:
            w[s] += float(np.mean(edge_offset(loc, s, ax if s in ("top", "bottom") else ay)))
    if not all(np.isfinite(v) and 0.2 < v < 20 for v in w.values()):
        raise ValueError("框線的位置不合理：印刷框要在卡片外緣裡面")
    out = _from_widths(w, MANUAL_SIGMA_MM)
    out.update(corners_px=px.tolist(), corners_mm=c.tolist(), lines_mm=ln)
    return out


def used(face):
    """這一面現在用哪一組置中：有手動的用手動的。"""
    m = face.get("centering_manual")
    return m if m and m.get("ok") else face.get("centering")


def measured(c):
    """這組置中真的有量到：ok，而且比例是 50–100 的數字。滿版卡找不到印刷框時，不能把空的或 0.0 當成量到的比例。"""
    ok = lambda k: isinstance(c.get(k), (int, float)) and 50.0 <= c[k] <= 100.0
    return bool(c and c.get("ok") and ok("lr") and ok("tb") and ok("worst"))


def cap_axes(c):
    """這組置中裡算進 PSA 上限的方向（["lr", "tb"] 的一部分）：第 14 輪每個方向有自己的記錄（axes[軸]["use"]，見 frameless）；
    手動框和以前的結果沒有 axes：兩個方向都量到才算。"""
    if not c:
        return []
    if c.get("axes") and not c.get("manual"):
        return [ax for ax in ("lr", "tb") if (c["axes"].get(ax) or {}).get("use") == "cap"]
    return ["lr", "tb"] if measured(c) else []


def cap_reading(c):
    """給 rules.centering_caps 的 {"worst", "best", "worst_sigma", "best_sigma"}：只用算進上限的方向（沒有的那個方向當成不擋）。都沒有回傳 None。"""
    if measured(c):
        return c
    axes = cap_axes(c)
    if not axes:
        return None
    r = c["axes"][axes[0]]                              # 兩個方向都算進上限的一定是 measured：這裡只剩一個方向
    return {"worst": max(r["pct"], 100 - r["pct"]), "worst_sigma": r["sigma"], "best": 50.0, "best_sigma": 0.0}


def _own_lines(c):
    """這一組置中兩個方向都是照片裡自己的框線（整條印刷框、背面的漸層邊框、手動框、以前的結果）：不是靠露出來的一段框或官方圖（第 14 輪）。"""
    return measured(c) and all(r.get("source") in ("frame", "soft") for r in ((not c.get("manual") and c.get("axes")) or {}).values())


def is_full_art(face):
    """這一面是滿版卡（damage 找不到單色的印刷框）而且置中沒量到：這是程式還不支援，不是照片不好，不叫人重拍、也不放寬分數範圍。"""
    return bool(face.get("full_art")) and not measured(used(face))


# 第 14 輪 F-7：沒有印刷框的卡（滿版、日文、海賊王）的邊和角照樣找過，找到的都列出來；可是實測淡的磨白在深色印刷上只找得到 56%（原型 31–83%）、中間和淺色 0–3%
# （rim.py 開頭），所以沒有記號不能說乾淨，照舊不算檢查過（unchecked 的 foil）
FOIL_TEXT = "看過了，找到的記號會列出來；很小、很淡的磨白在這裡可能看漏，沒有記號不代表乾淨"
FOIL_SHORT = "滿版卡的邊和角：沒有記號不代表乾淨"


def foil_zones(faces, judged):
    """滿版卡那一面、看過但不能說乾淨的角和邊：[(面, 角或邊)]。"""
    return [(f, u["where"]) for f in judged for u in _unchecked_of(faces[f]) if u["why"] == "foil"]


def foil_text(faces, judged):
    """滿版卡看過但不能說乾淨的角和邊 → 一句話（只講一次）。沒有回傳空字串。"""
    parts = []
    for f in judged:
        ws = [w for g, w in foil_zones(faces, judged) if g == f]
        if ws:
            parts.append("%s的%s" % (ZH[f], "四個角和四條邊" if set(ws) == set(CORNERS + SIDES) else "、".join(ZH[w] for w in ws)))
    return "%s：%s" % ("；".join(parts), FOIL_TEXT) if parts else ""


AXIS_ZH = {"lr": "左右", "tb": "上下"}


def unsettled_short(face_name, c):
    """第 14 輪：這一面的置中有一個方向沒有算進分數時的短句（章旁邊、原因）：「正面的置中還沒有確定（只有左右算進分數）」。都算進去、或沒有 axes（以前的結果）回傳 None。"""
    axes = (c or {}).get("axes")
    if not axes or measured(c):
        return None
    if all(r["why"] == "outline" for r in axes.values()):
        return "%s的置中還沒有確定：卡片的外緣不可靠，沒有算進分數" % ZH[face_name]
    counted = "、".join(AXIS_ZH[ax] for ax in cap_axes(c))
    return "%s的置中還沒有確定（%s）" % (ZH[face_name], "只有%s算進分數" % counted if counted else "沒有算進分數")


def unsettled_text(face_name, c):
    """同一件事的整句：每個方向量到什麼、怎麼量的（frameless.axis_text）。"""
    short = unsettled_short(face_name, c)
    if not short:
        return None
    axes = c["axes"]
    if all(r["why"] == "outline" for r in axes.values()):
        return "%s的置中沒有算進來：%s" % (ZH[face_name], axes["lr"]["text"].split("：", 1)[1])
    return short + "。" + "。".join(axes[ax]["text"] for ax in ("lr", "tb"))


def _cen_open(faces, fs):
    """「正面的置中量不到」；第 14 輪每個方向有自己的記錄的，可能只有一個方向沒有算進來：寫「還沒有確定」。"""
    return "、".join("%s的置中%s" % (ZH[f], "還沒有確定" if unsettled_text(f, used(faces[f])) else "量不到") for f in fs)


def full_art_text(face_name, c=None):
    """滿版卡那一面的一句話（原因和預測的依據都用這一句）。"""
    if unsettled_text(face_name, c):
        return unsettled_text(face_name, c)
    other = "背面" if face_name == "front" else "正面"
    return "%s是沒有印刷邊框的滿版卡：這一面的置中程式還不會量，置中只看%s（PSA 還是會看圖案的位置）" % (ZH[face_name], other)


def no_frame_text(face_name, c):
    """有印刷框、但這次置中量不到（不是滿版卡）時的一句話。"""
    if unsettled_text(face_name, c):
        return unsettled_text(face_name, c)
    return "%s的置中量不到（%s），置中只看%s" % (ZH[face_name], (c or {}).get("reason") or "找不到印刷框",
                                            "背面" if face_name == "front" else "正面")


def caps(faces, rules=None):
    """各家的置中上限。只拍一面時，沒拍的那一面先當成不擋（assumed 會寫出來）。量不到置中回傳 None。
    第 14 輪：只有一個方向算進上限的面，只用那個方向，另一個方向先當成不擋：那一面在 measured 裡，也在 assumed 裡。"""
    cen = {f: used(faces[f]) for f in FACES if f in faces and faces[f].get("ok")}
    cap = {f: cap_reading(c) for f, c in cen.items() if cap_reading(c)}
    if not cap:
        return None
    table = rules_mod.centering_caps(rules or rules_mod.load(), cap.get("front", NEUTRAL), cap.get("back", NEUTRAL))
    return {"companies": table, "measured": sorted(cap), "assumed": [f for f in FACES if f not in cap or not measured(cen[f])],
            "manual": [f for f in cap if cen[f].get("manual")]}


def _psa10_limits(rules):
    row = next(r for r in rules["companies"]["PSA"]["grades"] if r["grade"] == "10")
    return {"front": row["front"], "back": row["back"]}


# ---------------------------------------------------------------- 判定

def _pair(c, axis):
    a, b = ("left_pct", "right_pct") if axis == "lr" else ("top_pct", "bottom_pct")
    x, y = (c[a], c[b]) if a in c else (c["axes"][axis]["pct"], 100 - c["axes"][axis]["pct"])   # 只量到一個方向的面沒有整面的比例
    return "%s %.1f/%.1f" % ("左右" if axis == "lr" else "上下", x, y)


def _pairs(c):
    """算進上限的方向：「左右 a/b、上下 c/d」。"""
    return "、".join(_pair(c, ax) for ax in cap_axes(c))


def _worst_pair(c):
    """最偏的那個（算進上限的）方向。"""
    axes = cap_axes(c)
    return _pair(c, axes[0] if len(axes) == 1 else "lr" if c["lr"] >= c["tb"] else "tb")


def _describe(face, c):
    if c.get("owner"):                                  # 你自己看放大圖判的角
        return "%s%s：你看放大圖說有白邊" % (ZH[face], c.get("where_zh", ""))
    if c.get("reported"):                               # 第 20 輪 Q-052：你補報的；大小沒量到的不寫數字
        return "%s%s：你補報的%s" % (ZH[face], c.get("where_zh", ""), c.get("kind_zh", "")) + (
            "" if c.get("size_unknown") else "，%.1f × %.1f mm" % (c["w_mm"], c["h_mm"]))
    return "%s%s：%s，%.1f × %.1f mm" % (ZH[face], c.get("where_zh", ""), c.get("kind_zh", ""), c["w_mm"], c["h_mm"])


def _unchecked_of(face):
    items = face.get("unchecked")
    return unchecked(face) if items is None else items


UNSEEN_SHORT = {"glare": "被反光或閃膜擋住", "outer": "最外圈和背景分不開", "faint": "看不出淡的磨白", "blur": "照片糊了",
                "covered": "被手指或東西蓋住", "edge": "切邊確認不了",
                "slab_edge": "隔著評級盒看不清楚", "foil": "滿版卡，沒有記號不代表乾淨"}   # 沒檢查到的原因（unchecked 的 why），放在括號裡的短句


def _unchecked_text(faces, judged):
    """沒檢查到的角和邊 → 一句話（每一面、每種原因一段）。都有檢查到回傳空字串。"""
    parts, slab = [], []
    for f in judged:
        items = _unchecked_of(faces[f])
        slab += ["%s的%s" % (ZH[f], ZH[i["where"]]) for i in items if i.get("slab")]   # 評級盒裡的：一起講一次，是盒子的關係
        items = [i for i in items if not i.get("slab")]
        for why, text in (("glare", _unseen_short(faces[f], "glare")), ("outer", "最外圈和背景分不開"), ("faint", "看不出淡的磨白"), ("covered", "被手指或東西蓋住"), ("edge", "的切邊在照片裡確認不了")):     # 照片糊了（blur）另外講
            names = [ZH[i["where"]] for i in items if i["why"] == why and (why != "outer" or i["where"] in CORNERS)]
            if names:
                parts.append("%s的%s%s" % (ZH[f], "、".join(names), text))
        parts += ["%s的%s%s" % (ZH[f], ZH[i["where"]], i["text"])   # 切邊：哪一段沒判、再往內有沒有判（_outer_text）
                  for i in items if i["why"] == "outer" and i["where"] in SIDES]
    if slab:
        parts.append("%s（%s）" % ("、".join(slab), SLAB_WHY_TEXT))
    return "；".join(parts)


def _swept(d):
    """這一面的掃光影片掃過卡面的比例（0–1）；沒有能用的掃光影片（sweep_used，第 9 輪：格數太少的不算）回傳 None。"""
    sw = d.get("sweep") or {}
    v = (sw.get("quality") or {}).get("swept_fraction")
    return float(v) if sweep_used(d) and isinstance(v, (int, float)) else None


WEAK_TODO = "看放大圖自己判斷，是傷就按「是傷」"         # 很弱的候選：不叫人重拍（第 7d 輪）


def _unchecked_todo(faces, judged):
    """沒檢查到的角和邊，現在能做的事（一句；沒有能做的回傳空字串）：程式沒判的角看放大圖自己判；
    反光擋住的，有掃光影片就拖光看，沒有就換個角度避開反光。最外圈和背景分不開、看不出淡的磨白的切邊：同一張桌子重拍也一樣，不叫人重拍。"""
    todo = []
    items = {f: [u for u in _unchecked_of(faces[f]) if not u.get("slab")] for f in judged}
    if any(u["where"] in CORNERS and u["why"] in OWNER_WHYS for us in items.values() for u in us):
        todo.append("沒看清楚的角" + ASK_TEXT)
    glare = [f for f in judged if any(u["why"] == "glare" for u in items[f])]
    if any(_swept(faces[f]) is not None for f in glare):
        todo.append("反光的地方在影片畫面裡拖光看")
    if any(_swept(faces[f]) is None for f in glare):
        todo.append("反光的地方換個角度避開反光再拍一張")
    return "；".join(todo)


def _closing(faces, judged, labels):
    """判定原因最後那一句：要你做的事。疑似的按「是傷」或「不是」；可以標印刷瑕疵的（printable）還有「印刷瑕疵」；
    程式沒判的角按「有白邊」或「沒有」（第 7d 輪）。"""
    open_ = [c for f in judged for c in faces[f].get("candidates") or [] if c.get("class") != "slab_ref" and not c.get("owner")
             and not label_of(labels, f, c)]
    text = "看每一處的放大圖，按「是傷」或「不是」" + ("；出廠就有的印刷小點按「印刷瑕疵」" if any(printable(c) for c in open_) else "")
    if any(u["where"] in CORNERS and u["why"] in OWNER_WHYS for f in judged for u in _unchecked_of(faces[f]) if not u.get("slab")):
        text += "；沒看清楚的角按「有白邊」或「沒有」"
    return text


def blur_text(f, face):
    """照片糊了的那一面：一句話（傷痕整面沒有檢查）。"""
    mm = ((face.get("quality") or {}).get("metrics") or {}).get("print_edge_mm")
    return "%s照片糊了%s：4 個角都沒看清楚，傷痕沒有檢查，要重拍（拿穩、等對好焦）" % (ZH[f], "（印刷的線糊掉約 %.2f mm，清楚的是 0.04–0.09）" % mm if mm else "")


def missing_text(f):
    """沒拍的那一面：一句話（第 8 輪 Q-002：沒拍不是「那一面沒問題」，和拍了卻判不了的那一面一樣當成沒判）。"""
    return "%s還沒拍：那一面的置中、角、切邊、表面都沒檢查，拍%s再判" % (ZH[f], ZH[f])


NOT_CLEAN_TEXT = "卡面圖案區的小白點和細刮痕照片沒有檢查（註記裡寫了怎麼看）"   # 第 7e 輪：「沒找到」只講照片檢查得到的地方
PREDICTED_WORDS = "預測（照 PSA 文字推的，還沒有用真實送評分數校正過）"   # 頁面上講「預測」的地方都用這一句
# 第 8 輪 Q-008：PSA 的置中門檻寫的是「大約」，評審保留看觀感的空間。只是說明，門檻和範圍不變（沒有實評資料可以定緩衝多寬）
# 第 12 輪 R12-5：PSA 頁面講觀感的那一段兩個方向都寫了（rules/centering.yaml 的 eye_appeal，2026-12-24 讀的）
CEN_APPROX_TEXT = ("PSA 公布的置中數字寫的是「大約」，評審也會看整張卡的觀感，兩個方向都有：剛好超過門檻一點、整體很好看的卡偶爾不降分，"
                   "量起來在門檻內、但偏得影響觀感的卡偶爾也會降分（PSA 說兩種都很少見）")
CEN_APPROX_DOWN_TO = 7   # 修復輪 R1-2：PSA 頁面上 10 到 7 分的置中數字寫「大約」，6、5 分沒有（rules/centering.yaml 的 source）：只在差的那一條是 7 分以上時講


# 第 7e 輪：照片的遮罩（glare_percent、glare_grid）改成「這裡如果有一個露出白紙的小點，照片找不找得到」（damage._glare）：
# 過曝、太亮（反光）、印刷網點或閃膜顆粒太粗、閃膜邊框。換個角度只對過曝和太亮有用；紋理太粗、閃膜邊框換角度也一樣（不叫人做沒有用的事）。
# 舊的結果（沒有 zones.glare_kinds）照舊的意思講：反光或閃膜擋住。每一句都講照片沒檢查到什麼、什麼有檢查（掃光影片：光掃過的地方的壓痕和刮痕）、
# 現在能用手機做的事；不講桌子、燈、房間（卡主不接受）。
GLARE_KIND_ZH = {"clipped": "過曝成全白", "bright": "太亮（反光）", "texture": "印刷網點或閃膜顆粒太粗", "foil": "閃膜邊框"}


def _glare_why(d):
    """這一面照片找不到小白點的原因（照面積大的先講）和是不是主要是光（換個角度有用）。舊的結果沒有 glare_kinds 回傳 (None, True)。"""
    k = (d.get("zones") or {}).get("glare_kinds")
    if not isinstance(k, dict):
        return None, True
    parts = sorted((a, w) for w, a in k.items() if isinstance(a, (int, float)) and a > 0 and w in GLARE_KIND_ZH)[::-1]
    light = sum(a for a, w in parts if w in ("clipped", "bright"))
    return "、".join(GLARE_KIND_ZH[w] for _, w in parts) or None, light >= sum(a for a, w in parts) - light


def _unseen_short(d, why):
    """沒判到的角和邊的原因（括號裡的短句）。新的遮罩（有 glare_kinds）不全是反光：照實講照片在那裡看不出白點、為什麼（第 7e 輪審查）。"""
    if why == "glare":
        w, _ = _glare_why(d)
        if w:
            return "照片在這裡看不出白點（%s）" % w
    return UNSEEN_SHORT.get(why)


def glare_text(f, d, g, swept, full_art=False):
    """照片找不到小傷的那一片（glare_percent = g %）：一句話講照片沒看什麼、掃光影片看了什麼、現在能做什麼。"""
    why, light = _glare_why(d)
    if why is None:                                     # 舊的結果：遮罩是舊的意思（反光或閃膜區）
        head = "%s照片有 %.0f%% 被反光或閃膜擋住，照片在那裡沒有看磨白和白點" % (ZH[f], g)
    else:
        head = ("%s照片有 %.0f%% 的地方就算有露出白紙的小白點也看不出來（%s），照片在那裡沒有看白點和磨白；"
                "其他地方很淡、很小的白點也可能漏掉" % (ZH[f], g, why))   # 第 7e 輪審查：遮罩外不等於每一個小白點都找得到（合成的 0.3 mm 白點，邊框上 3–64% 找得到）
    if full_art:                                        # 滿版閃卡：閃膜這個程式還不會判，換角度重拍也不會變
        return head + "（滿版閃卡的閃膜程式還不會判）：可以拖光自己看"
    if swept is not None:                               # 第 7d 輪：有掃光影片，照片和影片各看了什麼都講，不叫人重拍
        return head + "；" + _sweep_did(f, d, swept) + "：白點在影片畫面裡拖光自己看"
    return head + "：%s掃光影片，光掃過的地方壓痕和刮痕就有檢查，白點也能在影片畫面裡拖光看" % ("重拍" if _thin(d) else "加拍") + ("；或換個角度避開反光再拍一張" if light else "")


def _checkable(d):
    """掃光影片真的判了壓痕和刮痕的比例（0–1，sweep 的 checkable_fraction：沒有印刷圖案、光有掃過的地方）；舊的結果沒有回傳 None。"""
    v = ((d.get("sweep") or {}).get("quality") or {}).get("checkable_fraction")
    return float(v) if isinstance(v, (int, float)) else None


def _only_zh(d):
    """第 13b 輪 Q-032：閃膜的面為什麼不算檢查過：講真的拿來比的那個數字（sweep_partial 比的 swept_fraction 和 sweep.MIN_COVERED）。
    無條件捨去（0.8985 寫 89%）。判得了的比例（checkable_fraction）主要是被印刷圖案扣掉的，不拿它當理由：7651 和 927c 正面都只有兩三成，一個不算、一個算。"""
    from .sweep import MIN_COVERED
    return "反光真的掃過、不是閃膜的只有約 %d%%（要 %d%%）" % (int(100 * _swept(d)), round(100 * MIN_COVERED))


def _not_lit(d):
    """掃光沒掃到的邊框段（sweep 的 not_lit 的 part，照順序、不重複）。"""
    return list(dict.fromkeys(r.get("part") for r in ((d.get("sweep") or {}).get("quality") or {}).get("not_lit") or [] if r.get("part")))


def _sweep_did(f, d, swept):
    """掃光影片在這一面檢查了什麼（一句）。掃光只判沒有印刷圖案的地方（第 7e 輪審查：以前寫「光掃過的地方都有檢查」，
    同一頁的掃光那一欄卻說只檢查了 26%）。第 13 輪修復 O10：卡片最外圈（sweep.EDGE_SAFE_MM）掃光本來就不判，也要講。"""
    from .sweep import EDGE_SAFE_MM
    chk = _checkable(d)
    # 第 7f 輪：比例無條件捨去（0.996 不能寫成 100%），邊框檢查講出來的段（sweep 的 not_lit）點名：同一頁另一句說那一段沒掃到
    parts = _not_lit(d)
    miss = "；%s沒有檢查壓痕" % "、".join(parts) if parts else ""
    if _swept_short(d):                                 # 第 10 輪 Q-019：只掃過一部分，不能讀成整面都檢查了
        miss = "；反光只掃過%s，沒掃到的地方沒有檢查壓痕" % _part_zh(d) + miss
    elif sweep_partial(d):                              # 第 13b 輪 Q-032：掃滿了，可是閃膜那一片判不了
        miss = "；%s，這一面的壓痕當成沒有檢查" % _foil_zh(d) + miss
    if chk is None:
        return "掃光影片掃過%s的 %d%%，光掃過、沒有印刷圖案的地方壓痕和刮痕有檢查%s" % (ZH[f], int(100 * swept), miss)
    return "掃光影片只在%s沒有印刷圖案的地方（約 %d%%）檢查了壓痕和刮痕，圖案上面的、最外圈 %.1f mm 的沒有檢查%s" % (ZH[f], int(100 * min(chk, swept)), EDGE_SAFE_MM, miss)


def _scope_part(f, d):
    """第 10 輪 Q-019e：這一面的掃光真的檢查了多少（「正面約 27%」，和 _sweep_did 同一個數字）；沒有能用的、只掃過一部分的、沒記 checkable 的回傳 None。"""
    sw, chk = _swept(d), _checkable(d)
    return None if sw is None or chk is None or sweep_partial(d) else "%s約 %d%%" % (ZH[f], int(100 * min(chk, sw)))


def dent_scope_text(parts):
    """第 10 輪 Q-019e：方法本身的限制，第一頁講一次（只是說明：不改章、不改數字）。沒有一面有能用的完整掃光回傳 None。"""
    parts = [p for p in parts if p]
    return "壓痕只查得到沒有圖案的地方：" + "、".join(parts) if parts else None


def art_text(faces, judged, swept):
    """卡面圖案區和印刷框線上的小傷：單張照片分不出是印刷還是傷。哪一面有掃光影片、真的判了多少；沒有的叫人加拍。"""
    have = [f for f in judged if swept[f] is not None]
    lack = [f for f in judged if swept[f] is None]
    return "卡面圖案區和印刷框線上的小傷（刮痕、白點）單張照片分不出是印刷還是傷，照片沒有檢查：" + "；".join(
        ["；".join(_sweep_did(f, faces[f], swept[f]) for f in have) + "：在影片畫面裡拖光自己看"] * bool(have)
        + ["%s%s掃光影片，就能檢查壓痕和刮痕、在影片畫面裡拖光看" % ("、".join(ZH[f] for f in g), w)
           for w, g in (("加拍", [f for f in lack if not _thin(faces[f])]), ("重拍", [f for f in lack if _thin(faces[f])])) if g])


def _thin(d):
    """第 9 輪審查 R1-6：這一面有打得開的掃光影片、可用的格卻太少（不是 sweep_used）：叫人重拍，不說成「加拍」（已經拍了一段）。"""
    return bool(((d or {}).get("sweep") or {}).get("ok")) and not sweep_used(d)


def _sweep_frames(d):
    """這一面的掃光影片用了幾格（scan._sweep 存的 frames_used）；舊的結果、整張卡合起來的那一面沒有記時回傳 None。"""
    sw = (d or {}).get("sweep") or {}
    n = sw.get("frames_used", (sw.get("quality") or {}).get("frames_used"))
    return n if isinstance(n, (int, float)) else None


def sweep_used(d):
    """第 9 輪 Q-014：這一面的掃光影片真的檢查了壓痕。影片打得開（ok）不夠：可用的格不到 sweep.MIN_FRAMES 時 sweep.analyse 不列任何候選。
    沒有記格數的（舊的結果、card_merge 合起來的那一面：每一次各自判好才存 ok）照 ok 算，今天算檢查過的不會變成沒檢查。"""
    from .sweep import MIN_FRAMES
    n = _sweep_frames(d)
    return bool(((d or {}).get("sweep") or {}).get("ok")) and (n is None or n >= MIN_FRAMES)


def _covered(d):
    """第 10 輪 Q-019：這一面的掃光反光掃過的加上閃膜佔卡面多少（0–1）。存的是兩個比例分開的（swept_fraction、foil_fraction）：
    sweep.analyse 的 swept 本來就扣掉閃膜（swept_q & ~foil_q，放大用最近鄰），兩塊不重疊、分母一樣，相加（最多 1）就是合起來的比例。
    卡主 17 面完整的掃光都在 0.985 以上。沒有記比例的回傳 None。"""
    q = ((d or {}).get("sweep") or {}).get("quality") or {}
    v = [q.get(k) for k in ("swept_fraction", "foil_fraction")]
    if not isinstance(v[0], (int, float)):
        return None
    return min(1.0, float(v[0]) + (float(v[1]) if isinstance(v[1], (int, float)) else 0.0))


def _part_zh(d):
    """修復輪 R1-3：「反光只掃過約 N%」的數字。有閃膜的面分開講（以前把閃膜算進「反光掃過」，同一次掃光的提醒只講反光的比例）。"""
    q = ((d or {}).get("sweep") or {}).get("quality") or {}
    sw, foil = int(100 * float(q.get("swept_fraction") or 0.0)), int(100 * float(q.get("foil_fraction") or 0.0))
    return "約 %d%%（加上閃膜約 %d%%，一共約 %d%%）" % (sw, foil, int(100 * _covered(d))) if foil else "約 %d%%" % int(100 * _covered(d))


def _foil_zh(d):
    """第 13b 輪 Q-032：這一面有多少是閃膜（四捨五入，和 sweep.seen_text 同一個數字）。"""
    q = ((d or {}).get("sweep") or {}).get("quality") or {}
    return "有 %d%% 是會變色的閃膜（或被手指擋住），掃光在那裡判不了壓痕" % round(100 * float(q.get("foil_fraction") or 0.0))


def _swept_short(d):
    """第 10 輪 Q-019：這一面有能用的掃光影片（sweep_used），但反光掃過的加上閃膜不到 sweep.MIN_COVERED（sweep.analyse 提醒
    「反光只掃過卡面的 N%」的同一個數字）：有地方沒掃到，重掃一次有用。沒有記比例的（舊的結果）不算。"""
    from .sweep import MIN_COVERED
    c = _covered(d)
    return sweep_used(d) and c is not None and c < MIN_COVERED


def sweep_partial(d):
    """這一面有能用的掃光影片，但反光真的掃過、不是閃膜的地方（swept_fraction，已經扣掉閃膜）不到 sweep.MIN_COVERED：
    整面當成壓痕沒檢查。沒有記比例的（舊的結果）不算。
    第 13b 輪 Q-032：以前閃膜算進「掃過」（_covered）：92a6 正面閃膜 79%、判得了壓痕的 1%，照樣算檢查過。
    實測（2026-12-25，十三次掃描 23 面有掃光的）：以前每一面都算檢查過（掃過加閃膜 0.982–1.000）。扣掉閃膜以後
      背面 11 面 0.986–1.000、評級盒裡的一面正面 0.964、9be7 正面 0.900、927c 正面 0.905：算檢查過
      其他正面 9 面 0.20–0.90（92a6 0.20、8d7e 0.37、4173 0.39、2651 0.42、005f 0.77、d880 0.84、c886 0.88、7651 0.88、461a 0.898）：不算
    印刷圖案不從這裡扣（checkable_fraction）：每一面都只有 0.01–0.44，掃滿的背面也到不了 0.9，扣了就沒有一面算檢查過；圖案上面沒檢查由 _sweep_did 講。"""
    from .sweep import MIN_COVERED
    v = _swept(d or {})
    return v is not None and v < MIN_COVERED


def no_dent_check(faces, judged):
    """哪幾面的壓痕沒檢查：沒有能用的掃光影片（sweep_used；壓痕是光影，照片看不到）。照片糊了的那一面另外講。
    第 9 輪 Q-015：拍兩張照片不算：兩張的光線有沒有不同沒有量，也沒有比兩張的明暗。
    第 10 輪 Q-019、第 13b 輪 Q-032：反光只掃過一部分的、有一大片是閃膜的（sweep_partial）也算沒檢查：那裡可能有壓痕。"""
    return [f for f in judged if faces[f].get("damage_checked") is not False and (not sweep_used(faces[f]) or sweep_partial(faces[f]))]


def _dent_causes(fs, faces):
    """壓痕沒檢查的面照原因分 → (只有一張照片, 掃光影片格數太少, 拍了兩張照片, 反光只掃過一部分或有一片閃膜)。faces 沒給（舊的呼叫）都當成只有一張照片。"""
    faces = faces or {}
    part = [f for f in fs if sweep_partial(faces.get(f))]                           # 第 10 輪 Q-019：能用、但只掃過一部分
    thin = [f for f in fs if f not in part and ((faces.get(f) or {}).get("sweep") or {}).get("ok")]   # 有打得開的影片、卻不是 sweep_used：格數太少
    two = [f for f in fs if f not in thin and f not in part and int((faces.get(f) or {}).get("shots") or 1) >= 2]
    return [f for f in fs if f not in thin and f not in two and f not in part], thin, two, part


def dent_text(fs, faces=None):
    """壓痕沒檢查的那幾面 → 一句（每一種原因一段）。第 9 輪：格數太少的掃光、兩張照片各講自己的，不說成「沒有掃光影片」「單張照片」。"""
    one, thin, two, part = _dent_causes(fs, faces)
    both = lambda g: "這一面" if len(g) == 1 else "這兩面"
    return "；".join(
        (["%s沒有掃光影片：壓痕、指甲痕%s都沒檢查（壓痕是光影，單張照片看不到），要加拍一段掃光影片" % ("、".join(ZH[f] for f in one), both(one))] if one else [])
        + ["%s的掃光影片只有 %d 格可以用：壓痕、指甲痕這一面沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）" % (ZH[f], _sweep_frames(faces[f])) for f in thin]
        + ["%s的掃光影片反光只掃過%s：沒掃到的地方壓痕、指甲痕沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）" % (ZH[f], _part_zh(faces[f]))
           if _swept_short(faces[f]) else
           "%s%s；%s：這一面的壓痕、指甲痕當成沒有檢查%s" % (   # 第 13b 輪 Q-032：重掃也一樣，不叫人重拍；圖案另外講，不算在閃膜頭上
               ZH[f], _foil_zh(faces[f]), _only_zh(faces[f]),
               "" if _checkable(faces[f]) is None else "（有印刷圖案的地方也判不了，兩樣都扣掉，判得了的約 %d%%）" % int(100 * min(_checkable(faces[f]), _swept(faces[f]))))
           for f in part]
        + (["%s拍了兩張照片、沒有掃光影片：兩張的光線有沒有不同沒有量，壓痕、指甲痕不算檢查過，要加拍一段掃光影片" % "、".join(ZH[f] for f in two)] if two else []))


def dent_short_text(fs, faces):
    """第 14 輪 L-4：分數旁邊的短句（375 寬最多四行）：哪一面、多少、要多少；完整的 dent_text 在「為什麼」抽屜裡。"""
    from .sweep import MIN_COVERED
    one, thin, two, part = _dent_causes(fs, faces)
    return "壓痕沒檢查：" + "；".join(
        (["%s沒有掃光影片" % "、".join(ZH[f] for f in one)] if one else [])
        + ["%s的掃光只有 %d 格可以用" % (ZH[f], _sweep_frames(faces[f])) for f in thin]
        + (["反光掃到、不是閃膜的要 %d%%，%s" % (round(100 * MIN_COVERED), "、".join("%s約 %d%%" % (ZH[f], int(100 * _swept(faces[f]))) for f in part))] if part else [])
        + (["%s只拍了兩張照片" % "、".join(ZH[f] for f in two)] if two else []))


def _dent_short(fs, faces):
    """「最低」那一行用的短句：哪幾面為什麼壓痕沒檢查。"""
    one, thin, two, part = _dent_causes(fs, faces)
    return "、".join((["%s沒有掃光影片" % "、".join(ZH[f] for f in one)] if one else [])
                    + ["%s的掃光影片只有 %d 格可以用" % (ZH[f], _sweep_frames(faces[f])) for f in thin]
                    + ["%s的掃光影片反光只掃過%s" % (ZH[f], _part_zh(faces[f])) if _swept_short(faces[f]) else
                       "%s有 %d%% 是閃膜，%s" % (ZH[f], round(100 * float(faces[f]["sweep"]["quality"].get("foil_fraction") or 0.0)), _only_zh(faces[f])) for f in part]
                    + (["%s只拍了兩張照片" % "、".join(ZH[f] for f in two)] if two else []))   # 第 9 輪審查 R1-7：短句裡不再有「、」，和別的原因分得開


WHY_ZH = {"glare": "反光", "outer": "最外圈和背景分不開", "blur": "照片糊了", "faint": "看不出淡的磨白", "slab_edge": "隔著評級盒",
          "covered": "被手指或東西蓋住", "edge": "切邊確認不了"}
ASK_TEXT = "看放大圖自己判斷，按「有白邊」或「沒有」"     # 程式沒判到的角：你自己判（with_owner）。同一張桌子重拍也一樣判不了，不叫人重拍
UNSEEN_CORNERS = 2      # 一面有 2 個角以上沒看清楚：放在標題或第一個原因（不只寫在註記裡）


def unseen(faces, judged):
    """哪幾面有很多角沒看清楚 → 給 reasons 的項目（kind unchecked）。照片糊了的那一面整面一句。"""
    out = []
    for f in judged:
        if faces[f].get("damage_checked") is False:
            out.append({"kind": "unchecked", "face": f, "ids": [], "text": blur_text(f, faces[f])})
            continue
        items = [u for u in _unchecked_of(faces[f]) if u["where"] in CORNERS and u["why"] != "foil" and not u.get("slab")]   # 滿版閃卡的角：程式還不支援；評級盒的關係：不叫人重拍
        if len(items) >= UNSEEN_CORNERS:
            whys = "、".join(dict.fromkeys(WHY_ZH.get(u["why"], u["why"]) for u in items))
            names = " 4 個角都" if len(items) == 4 else "%s這 %d 個角" % ("、".join(ZH[u["where"]] for u in items), len(items))
            ask = ASK_TEXT if any(u["why"] in OWNER_WHYS for u in items) else "可以再掃一次"          # 被蓋住、找不到切邊的角：放大圖一樣看不到
            out.append({"kind": "unchecked", "face": f, "ids": [], "corners": [u["where"] for u in items],
                        "text": "%s%s沒看清楚（%s）：%s%s" % (ZH[f], names, whys, ask, _glare_tip(faces[f], items))})
    return out


def _glare_tip(d, items):
    """反光擋住的地方，放大圖也被反光蓋著：有掃光影片就在影片畫面裡拖光看，沒有就換個角度避開反光（換角度反光會移開，不是同樣的結果）。"""
    if not any(u["why"] == "glare" for u in items):
        return ""
    return "；反光的地方在影片畫面裡拖光看" if sweep_used(d) else "；反光的地方換個角度避開反光再拍一張"


def _gone_text(faces, judged, blurred, shot=()):
    """predicted.none_text 用：照片糊了、沒有判、沒有拍的面各一個短句（第 7f 輪：沒有判的那一面講它自己的原因，例如 9be7 背面
    「解析度不夠（20 px/mm）」，不只說「沒有判」）。都沒有回傳空字串。
    shot = 整張卡：拍了、但每一次都沒判的面（合起來的 faces 裡沒有它，不能因此說成「沒有拍」，第 8 輪審查 R1-4）。"""
    return "、".join(["%s照片糊了" % ZH[f] for f in blurred] + ["%s%s" % (ZH[f], short_cause(faces[f]) if f in faces else
                                                                       "每一次都沒有判" if f in shot else "沒有拍")
                                                             for f in FACES if f not in judged])


def low_photo_reason(faces, judged):
    """照片可信度「低」的面（照片糊了的另外講：blur_text）→ 一個原因（kind unchecked），沒有回傳 None。
    第 7f 輪：以前只有一個候選都沒有時才講（而且說成「照片不足」），有沒有候選不能改變這一句；講的是那張照片自己的原因。"""
    low = [f for f in judged if (faces[f].get("quality") or {}).get("confidence") == "低" and faces[f].get("damage_checked") is not False]
    if not low:
        return None
    return {"kind": "unchecked", "face": low[0] if len(low) == 1 else None, "ids": [],
            "text": "；".join("%s照片可信度低：%s" % (ZH[f], ((faces[f].get("quality") or {}).get("confidence_reasons") or ["原因沒有記下來"])[0])
                             for f in low)}


def explained_text(items):
    """收起來的記號 → 一句（每一種原因講一次、幾處）：說得出不是傷的，和多半不是、但沒有一個一個確認的（damage.LIKELY）分開講。"""
    parts = []
    for lead, group in (("看過了，不是傷", [i["why"] for i in items if i["why"] not in LIKELY]), ("多半不是傷，先收起來", [i["why"] for i in items if i["why"] in LIKELY])):
        parts += ["另有 %d 處%s：%s" % (len(group), lead, "；".join("%d 處%s" % (group.count(w), NOT_TEXT[w]) for w in dict.fromkeys(group)))] if group else []
    return "。".join(parts)


def _verdict_text(result, rules=None):
    """舊版的判定（code、headline、reason、清單和註記）。verdict() 在這上面加上「上不了／要先確認／看不到阻礙／照片不足」。

    result 要有 faces（每面：ok、error、quality、centering、centering_manual、candidates、glare_percent、shots、sweep、zones）、
    caps（caps() 的結果）、labels（{面: {候選 id: "damage" | "not"}}）。
    「目前看不到問題」只有在每一張上傳的照片都判了、每一面的置中都量到、四個角和四邊都真的檢查過時才會說。
    """
    rules = rules or rules_mod.load()
    faces, labels = result.get("faces", {}), result.get("labels", {})
    judged = [f for f in FACES if faces.get(f, {}).get("ok")]
    failed = [f for f in FACES if f in faces and f not in judged]
    items = [{"kind": "unchecked", "text": "%s沒有判：%s" % (ZH[f], _err(faces[f]) or "照片不合格")} for f in failed]
    notes = [i["text"] for i in items]

    def note(kind, text):
        items.append({"kind": kind, "text": text})
        notes.append(text)
    again = {(f, i) for f, ids in (result.get("card_seen") or {}).items() for i in ids or []}   # 這張卡別次掃描也看到的（cards.seen_again）：不說「只在這張照片看到」
    out = {"blockers": [], "weak": [], "stains": [], "shade": [], "dust": [], "slab_refs": [], "prints": [], "explained": [], "notes": notes, "note_items": items, "psa_centering_cap": None,
           "confidence": "低", "borderline": False}
    if not judged:
        why = next((_err(faces[f]) for f in FACES if f in faces and _err(faces[f])), "沒有可以用的照片")
        return dict(out, code="insufficient", headline="照片不足以判斷", reason=why, notes=[], note_items=[])

    for f in judged:
        for c in faces[f].get("candidates", []):
            lab = label_of(labels, f, c)
            item = {"face": f, "id": c["id"], "score": c["score"], "text": _describe(f, c), "confirmed": lab == "damage",
                    "corner": c.get("zone") == "corner" and c.get("kind") == "whitening" and c.get("where")}
            if c.get("class") == "slab_ref":                    # 隔著評級盒看到的：只供參考，人按了「是傷」也不算（分不出是塑膠還是卡片）
                out["dust" if not lab and dust_like(c) else "slab_refs"].append(item)   # 像灰塵的小點照樣收成一行（第 7e 輪）
                continue
            if lab in ("not", "faint"):                         # 第 10 輪 K-001：「看不出來」和「不是」一樣不算（只是記下掃光量得到、肉眼看不出來）
                continue
            if lab == "print":                                  # 你標成印刷瑕疵（出廠就有）：不是傷、不是疑似、不是污漬
                out["prints"].append(item)
                continue
            if c.get("not_damage") and lab != "damage":         # 第 23 輪：程式自己就說不是傷的（damage.NOT_TEXT）：收成一行，不算傷、不算污漬
                out["explained"].append(dict(item, why=c["not_damage"]))
                continue
            if lab == "damage" or (c.get("class") == "damage" and c["score"] >= BLOCK_SCORE):
                out["blockers"].append(item)
            elif c.get("class") == "damage":
                out["weak"].append(item)
            elif shade(c):                                      # 第 13 輪 R13-2：卡邊的影子：不是污漬，那一段的壓痕沒有檢查
                out["shade"].append(item)
            elif dust_like(c):                                  # 像灰塵的小白點：收成一行（第 7e 輪）；這張卡別次也看到的另外講（DUST_AGAIN_TEXT）
                out["dust"].append(item)
            else:
                out["stains"].append(item)
    out["blockers"].sort(key=lambda b: (not b["confirmed"], -b["score"]))
    n_block, n_sure, n_stain = len(out["blockers"]), sum(b["confirmed"] for b in out["blockers"]), len(out["stains"])
    n_corner = len({(b["face"], b["corner"]) for b in out["blockers"] if b["corner"]})

    conf = [faces[f]["quality"]["confidence"] for f in judged]
    out["confidence"] = min(conf, key=LEVEL.get)
    cap = result.get("caps")
    psa = cap["companies"]["PSA"] if cap else None
    cen = {f: used(faces[f]) for f in judged}
    cen = {f: c for f, c in cen.items() if measured(c)}
    blurry = [f for f in judged if faces[f].get("damage_checked") is False]
    part = {f: used(faces[f]) for f in judged if cap_axes(used(faces[f]))}   # 第 14 輪：至少一個方向算進上限的面
    cen_text = "；".join("%s %s" % (ZH[f], _pairs(c)) for f, c in part.items())
    full_art = [f for f in judged if f not in cen and is_full_art(faces[f])]   # 滿版卡：置中先只看另一面（不是照片的問題）
    no_cen = [f for f in judged if f not in cen and f not in full_art]   # 有印刷框、但這次置中沒有量到
    skipped = _unchecked_text(faces, judged)
    if psa:
        out["psa_centering_cap"] = psa["grade"]

    # 一定要讓人看到的但書
    if len(judged) == 1 and len(faces) == 1:
        note("unchecked", "只看了%s，%s還沒拍" % (ZH[judged[0]], ZH["back" if judged[0] == "front" else "front"]))
    for f in full_art:
        note("unchecked", full_art_text(f, used(faces[f])))
    for f in no_cen:
        note("unchecked", no_frame_text(f, faces[f].get("centering")) if part else
             "%s的置中量不到（%s），置中上限算不出來" % (ZH[f], (faces[f].get("centering") or {}).get("reason") or "找不到印刷框"))
    for f in blurry:
        note("unchecked", blur_text(f, faces[f]))
    if skipped:
        note("unchecked", "沒有檢查到的地方：%s。那裡有沒有白邊不知道，不是沒有" % skipped)
    unsupported = foil_text(faces, judged)
    if unsupported:
        note("unchecked", unsupported)
    single = no_dent_check(faces, judged)
    if single:
        note("unchecked", dent_text(single, faces))
    swept = {f: _swept(faces[f]) for f in judged}
    note("unchecked", art_text(faces, judged, swept))
    for f in judged:
        g = faces[f].get("glare_percent") or 0.0
        if g >= 1:
            note("unchecked", glare_text(f, faces[f], g, swept[f], bool(faces[f].get("full_art"))))
        if (faces[f].get("zones") or {}).get("findable", {}).get("fine_capped"):   # 細尺度的點超過上限：後面的沒有看（damage.MAX_DETAIL）
            note("unchecked", "%s照片上像小點的東西太多（多半是印刷網點），只看了最明顯的一部分，其他的小白點沒有檢查" % ZH[f])
        cut = (faces[f].get("zones") or {}).get("findable", {}).get("capped")
        if cut:                                             # 列出來的有上限（damage.MAX_CANDIDATES）：超過的沒有列，要講
            note("unchecked", "%s找到的記號太多，只列了分數最高的那些，另外 %d 個比較淡的沒有列出來" % (ZH[f], cut))
    if any(c != "高" for c in conf):
        note("photo", "照片可信度：%s（原因寫在各面的圖下面）" % "、".join("%s「%s」" % (ZH[f], c) for f, c in zip(judged, conf)))
    if out["shade"]:
        ids = {(s["face"], s["id"]) for s in out["shade"]}
        note("unchecked", shade_text([(f, c) for f in judged for c in faces[f].get("candidates", []) if (f, c["id"]) in ids]))
    if out["slab_refs"]:
        note("other", "%d 處是隔著評級盒看到的：可能是塑膠上的灰塵、刮痕或反光，只供參考，不算傷、也不用重拍" % len(out["slab_refs"]))
    if out["prints"]:
        by_id = {(f, c["id"]): c for f in judged for c in faces[f].get("candidates", [])}
        note("other", print_rule([(p["face"], by_id[(p["face"], p["id"])]) for p in out["prints"]])["text"])
    if n_stain:
        note("todo", "另有 %d 處疑似污漬或分不出來的小點：不算傷痕，清潔後重拍再判" % n_stain)
    if out["dust"]:
        by_id = {(f, c["id"]): c for f in judged for c in faces[f].get("candidates", [])}
        out["dust"].sort(key=lambda d: (d["face"], d["id"]) in again)   # 別次也看到的排在後面
        note("todo", _dust_text([by_id[(d["face"], d["id"])] for d in out["dust"]], sum((d["face"], d["id"]) in again for d in out["dust"])))
    if out["explained"]:
        note("other", explained_text(out["explained"]))
    if out["weak"]:
        note("todo", "另有 %d 個很弱的候選（分數不到 %.0f），列在清單最後面，不算進分數；%s" % (len(out["weak"]), BLOCK_SCORE, WEAK_TODO))
    if cap and cap["manual"]:
        note("other", "%s的置中用的是你手動調整的框線" % "、".join(ZH[f] for f in cap["manual"]))
    note("other", PREDICTED_WORDS + "；判定本身是照固定規則做的")

    damage_text = ""
    if n_block:
        corners = "（其中 %d 個角磨白）" % n_corner if n_corner else ""
        damage_text = ("有 %d 處疑似傷痕要確認" % n_block if not n_sure else
                       "你確認了 %d 處是傷" % n_sure + ("，另外還有 %d 處疑似傷痕沒確認" % (n_block - n_sure) if n_block > n_sure else ""))
        short = "另有 %d 處疑似傷痕%s" % (n_block, corners) if not n_sure else damage_text
    if psa and psa["grade"] != "10":
        lim = _psa10_limits(rules)
        over = ["%s%s，超過 PSA 10 的 %d/%d" % (ZH[f], _worst_pair(c), lim[f], 100 - lim[f])
                for f, c in part.items() if cap_reading(c)["worst"] > lim[f]]
        edge = psa["borderline"] and psa["best_case"] == "10"       # 差距在量測誤差內：不能說「只到 9」
        head = "置中在 PSA 10 的門檻邊緣，分不出 %s 還是 10" % psa["grade"] if edge else "置中最高只到 PSA %s" % psa["grade"]
        return dict(out, code="centering", borderline=bool(edge), headline=head + ("，" + short if n_block else ""),
                    reason="、".join(over) + ("；差距在量測誤差內" if edge else "") + ("。另外" + damage_text + corners if n_block else ""))
    if n_block:
        top = out["blockers"][0]["text"]
        return dict(out, code="damage", headline=damage_text + corners,
                    reason="最明顯的是 %s。%s" % (top, _closing(faces, judged, labels)))
    if not psa:
        why = next((faces[f]["centering"].get("reason") for f in judged if (faces[f].get("centering") or {}).get("reason")), "找不到印刷框")
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="置中量不到（%s）；傷痕檢查沒有發現問題" % why)
    # 到這裡 = 沒有找到擋住的東西。下面每一項都是「其實沒看完」：不能說沒問題
    if blurry:
        return dict(out, code="insufficient", headline="照片不足以判斷", reason="；".join(blur_text(f, faces[f]) for f in blurry))
    if failed:
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="%s沒有判（%s），不能說沒問題；%s沒有找到傷痕" % (
                        "、".join(ZH[f] for f in failed), _err(faces[failed[0]]) or "照片不合格", "、".join(ZH[f] for f in judged)))
    missing = [f for f in FACES if f not in faces]      # 第 8 輪 Q-002：沒拍的那一面和沒判的一樣，不能說沒問題
    if missing:
        return dict(out, code="insufficient", headline="照片不足以判斷", reason="；".join(missing_text(f) for f in missing))
    if no_cen:
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="%s（%s），不能說置中沒問題；傷痕檢查沒有發現問題" % (
                        _cen_open(faces, no_cen), (faces[no_cen[0]].get("centering") or {}).get("reason") or "找不到印刷框"))
    # 照片可信度低（第 7f 輪）：以前只在沒有任何候選時才變成「照片不足」，有一個候選（例如評級盒塑膠上的白點）就不管，
    # 同一張照片的讀數跟著一個白點在變。現在不管有沒有候選都一樣，在 verdict() 判（low_photo_reason）：
    # 隔著評級盒是一個「要先確認」的原因；沒裝盒子的卡是「照片不足」（沒有確定的傷時不給數字，不會因為沒找到東西就估到 10）。
    # 隔著評級盒時最外圈一定看不清楚（是盒子的關係，重拍也一樣，角也不算「沒判到」：見 verdict 的 corners_open）：這也不能因為
    # 沒有候選就變成「照片不足」（2bb3：掃光把盒子上的一個白點拿掉，讀數就從 8–10 變成看不出來）。
    # 沒裝盒子的卡照舊：沒找到傷、又有角沒看清楚 → 照片不足（可以重拍、可以自己按角）
    if skipped and not any(faces[f].get("in_slab") for f in judged):
        todo = _unchecked_todo(faces, judged)           # 第 7d 輪：不叫人換背景（同一張桌子重拍也一樣），講現在能做的
        return dict(out, code="insufficient", headline="照片不足以判斷",
                    reason="看得到的地方沒有找到傷痕，但%s，那裡的白邊沒有檢查到%s" % (skipped, "。" + todo if todo else ""))
    edge = "（剛好在門檻邊緣，最差的情況 PSA %s）" % psa["worst_case"] if psa["borderline"] else ""
    only = "只看%s：" % ZH[judged[0]] if len(judged) == 1 else ""      # 只判了一面時，標題就要講明
    if unsupported:                                                   # 滿版卡的邊和角不算檢查過：標題講明「只算檢查到的地方」
        only += "檢查到的地方，"
    if n_stain:
        return dict(out, code="clean_pending", headline=only + "沒看到傷痕，但有 %d 處疑似污漬要清潔後重拍" % n_stain + ("（%s）" % FOIL_SHORT if unsupported else ""),
                    reason="置中在 PSA 10 的範圍內%s（%s）；污漬擦掉、重拍以後還在的，就要當成傷；%s" % (edge, cen_text, NOT_CLEAN_TEXT))
    return dict(out, code="clean", headline=only + "目前看不到擋住 PSA 10 的問題" + ("（%s）" % FOIL_SHORT if unsupported else ""),
                reason="置中在 PSA 10 的範圍內%s（%s），照片檢查得到的地方沒有找到傷痕候選；%s" % (edge, cen_text, NOT_CLEAN_TEXT))


def unexamined(v):
    """這一次沒有真的檢查過（不拿來自動比對）：照片不足的。第 23 輪起兩面都找到的照片不足也給分數、章是 check：看 code。"""
    return ((v or {}).get("state") or "insufficient") == "insufficient" or (v["state"] == "check" and v.get("code") == "insufficient")


STATE_TEXT = {"no10": "上不了 PSA 10", "check": "要先確認", "clear": "看不到阻礙", "insufficient": "照片不足", "graded": "已經鑑定過"}
MAX_REASONS = 4
MIRROR = {"TL": "TR", "TR": "TL", "BR": "BL", "BL": "BR"}   # 背面的左上角就是正面的右上角（同一個實體的角）
_CONDITION = []


def _sources(c):
    return c.get("sources") or [c.get("source", "photo")]


# 第 13 輪 R13-1：掃光影片裡光沒照到這個角的時候，看不到照片上那塊白（glint.check）
GLINT_TEXT = "照片上這個角是白的，但掃光影片裡光沒照到這裡的時候看不到白：可能只是切邊的反光，先列為疑似，不當成確定的磨白"
# 第 13 輪 R13-4：滿版卡（圖案一直印到切邊）、又沒有對上官方圖
NICK_ART_TEXT = "這張卡的圖案一直印到切邊，也沒有官方圖可以比：分不出是圖案裡的白點還是切邊上的小缺口，先列為疑似，不當成確定的缺口"

# 第 14 輪：掃光影片在沒有反光的格裡、切邊上看到的白（rim.find），和官方圖同一個位置也印了白的
RIM_TEXT = "照片上沒有列出來；掃光影片裡光不在這裡的時候有一點白：可能是磨白，也可能是灰塵或印刷，程式分不出來。不算進分數"
PRINT_TEXT = "官方圖在這個位置也印了淺色，可能是印刷：照樣列在這裡，不當成確定的傷"


def undecided(c):
    """照片上看得很清楚，可是有理由懷疑不是傷的（掃光說可能是反光、滿版卡的白點可能是印刷）：不當成確定的證據；好幾次掃描都看到也一樣（印刷和反光每次都在同一個地方）。"""
    return bool((c.get("glint_check") or {}).get("flagged") or c.get("art_unknown"))


def undecided_why(c):
    """undecided 的理由，幾個字（放在括號裡，和 GLINT_TEXT、NICK_ART_TEXT 同一個意思）。"""
    return "可能是印刷" if c.get("art_unknown") else "可能是切邊的反光"


def shade(c):
    """掃光看到的卡邊影子（sweep._relief_check 的 shade，第 13 輪 R13-2）：不是傷、不是污漬，那一段的壓痕當成沒有檢查。"""
    return bool((c.get("relief_check") or {}).get("shade"))


REPORTED_TEXT = "你補報的傷，程式沒有列出來，照你說的算"      # 第 20 輪 Q-052（scan.report）
OWNER_KIND_TEXT = "你確認這是傷：照原本量到的種類（%s）計算"


def owner_kind(c, lab):
    """第 13b 輪 Q-035：影子那一類的候選（shade），你按了「是傷」：不是影子，照影子規則之前量到的種類（sweep 的 kind_was）和它的上限算。
    以前種類已經被蓋掉，真的摺痕按了「是傷」變成普通的表面磨損（最多 7，不是摺痕的 ≤5）。舊的結果沒有 kind_was：照舊（重新計算就有）。"""
    if lab != "damage" or not shade(c) or not c.get("kind_was"):
        return c
    k = KIND_ZH.get(c["kind_was"], c["kind_was"])
    return dict(c, **{"class": "damage", "kind": c["kind_was"], "kind_zh": k, "owner_kind_text": OWNER_KIND_TEXT % k})


def shade_places(places):
    """影子的候選 [(面, 候選), ...] → 一處一筆（同一面、外框相距不到 PAIR_TOL_MM 的算一處；正反面各算各的）：段數和整張卡那一列數的一樣。"""
    return [(g[0]["face"], g[0]["c"]) for f in FACES for g in _cluster([{"face": h, "c": c} for h, c in places if h == f])]


def shade_text(places):
    """影子一句話。places = [(面, 候選), ...]。不說「卡邊」：每一格位置都不一樣的那一種（moves）在卡面中間也會有。
    第 13b 輪 Q-033：影片格數不夠、分不出是不是影子的（frames）自己一句：再掃一次光有用。"""
    places, out = shade_places(places), []
    for few, text in ((False, "%s有 %d 段亮暗像是影子或反光，掃光分不出是不是壓痕：那裡的壓痕當成沒有檢查"),
                      (True, "%s有 %d 段，影片在那裡的格數不夠，分不出是影子還是壓痕：先當成沒有檢查，請再掃一次光")):
        g = [(f, c) for f, c in places if ((c.get("relief_check") or {}).get("shade") == "frames") == few]
        names = "、".join(dict.fromkeys("%s%s" % (ZH[f], ZH[c["where"]] if c.get("where") in ZH and c.get("zone") != "surface" else "卡面") for f, c in g))
        out += [text % (names, len(g))] if g else []
    return "；".join(out)


def _decisive(c, lab):
    """這個候選是不是「確定擋住 PSA 10」的證據。回傳 "confirmed"（你按了是傷）、"corner"（照片上清楚的角磨白）或 None。

    只有這兩種。根據是所有真實輸入（兩筆掃描、五張照片）的實測紀錄：
    - 照片看到的角磨白、分數 ≥ BLOCK_SCORE：13 個裡有 12 個過門檻，全部在 Sylveon 背面（卡主確認四個角都是真的磨白），
      假的 0 個；皮卡丘兩面、Sylveon 正面一個角磨白候選都沒有。沒過門檻的那一個（第二次掃描左下角 2.44）留在「要確認」。
    - 不算確定的：掃光影片才看得到的痕跡（四段影片裡有三段把「沿著切邊的一條線」報成摺痕，是假的；
      指甲痕 8.56、7.87 是真的，但同一個量法分不出來）；切邊（不在角上）的白邊（第二次掃描右邊 41 mm 的 7.09
      落在卡主確認是反光的那一片裡，是假的）；照片上的壓痕或線、背面模型找到的、污漬和分不出來的點。這些都只會讓判定變成「要先確認」。
    """
    if c.get("class") == "slab_ref":                    # 隔著評級盒看到的：分不出是塑膠還是卡片，永遠不是確定的證據（第 6 輪）
        return None
    if lab == "damage":
        return "confirmed"
    if undecided(c):                                    # 第 13 輪：放在「是傷」後面，你看過、按了是傷的照算
        return None
    if (c.get("class") == "damage" and c.get("zone") == "corner" and c.get("kind") == "whitening"
            and "photo" in _sources(c) and c["score"] >= BLOCK_SCORE):
        return "corner"
    # 第 5b 輪：切邊上的小缺口（damage 的 edge nick：外緣上孤立的小圓點，而且碰到切邊）。卡主 2026-12-19 確認 Umbreon 背面左下那一點是真的，
    # 兩次獨立拍攝都在同一個位置（6.47、4.00）；所有真實輸入裡分數到 3、碰到切邊的孤立小圓點只有這一個（out/build/wf5b/fix/rim_nick.txt）
    if (c.get("class") == "damage" and c.get("kind") == "edge nick" and c.get("zone") in ("corner", "edge")
            and "photo" in _sources(c) and c["score"] >= BLOCK_SCORE):
        return "nick"
    return None


def _condition_kind(c):
    """確定的問題 → rules/psa_condition.yaml 的 kinds。正面、背面用同一套。

    「污漬或小凹點分不出來」（unsure）當成表面磨損：清潔過還在，就可能是小凹點，PSA 寫的是 surface wear。
    只有判成污漬（stain）的才算污漬：PSA 只寫了蠟漬，其他污漬推不出上限（見 yaml 的 unknown）。
    """
    if c.get("class") == "stain" or c.get("kind") == "discoloured area":
        return "stain"
    if c.get("kind") in ("whitening", "edge nick"):
        return "corner_wear" if c.get("zone") == "corner" else "edge_wear"
    if c.get("kind") == "crease":
        return "crease"
    return "surface_wear"


def _physical(face, corner):
    return MIRROR[corner] if face == "back" else corner


def _condition_rules():
    if not _CONDITION:
        _CONDITION.append(rules_mod.load_condition())
    return _CONDITION[0]


def _corner_of(f, c):
    """候選在角上（zone corner）時，它是哪一個實體的角（背面左上 = 正面右上）；不在角上回傳 None。"""
    if c.get("zone") != "corner":
        return None
    w = c.get("where") if c.get("where") in CORNERS else _where(dict(c, zone="corner"))
    return _physical(f, w)


def _near(a, b, tol=PAIR_TOL_MM):
    """兩個候選的外框相距不到 tol mm（同一面）。"""
    return (abs(a.get("x_mm", 0.0) - b.get("x_mm", 0.0)) <= (a.get("w_mm", 0.0) + b.get("w_mm", 0.0)) / 2 + tol
            and abs(a.get("y_mm", 0.0) - b.get("y_mm", 0.0)) <= (a.get("h_mm", 0.0) + b.get("h_mm", 0.0)) / 2 + tol)


def _mirrored(c):
    """另一面看到的同一個地方：背面左右相反（x → 卡寬 − x，左邊 ↔ 右邊），y 不變。"""
    return dict(c, x_mm=CARD_W_MM - c.get("x_mm", 0.0), where={"left": "right", "right": "left"}.get(c.get("where"), c.get("where")))


def sites(sure):
    """確定的問題 → 一處一處（一個實體的地方）：[[(面, 候選), ...], ...]。
    同一個實體的角（同一面的兩段、或正反面各看到一次）算一處；不在角上的，外框相距不到 PAIR_TOL_MM 的算一處（切成兩段的同一個缺口）：
    同一面直接比，正反面把另一面的位置左右翻過來再比（第 5c 輪修正：切邊同一個缺口兩面各看到一次是一處，不是兩處）。"""
    items = list(sure)
    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, (f, a) in enumerate(items):
        for j in range(i):
            g, b = items[j]
            ca, cb = _corner_of(f, a), _corner_of(g, b)
            if (ca is not None and ca == cb) or (ca is None and cb is None and _near(a, b if f == g else _mirrored(b))):
                parent[root(i)] = root(j)
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(root(i), []).append(it)
    return list(groups.values())


def _site_length(site):
    """一處沿著切邊有多長（mm）：一個候選就是它的長度；同一個角上的幾段取最長的；切邊上切成幾段的取整段的跨度。有一段沒量到回傳 None。"""
    ls = [_length(c) for _, c in site]
    if any(v is None for v in ls):
        return None
    if len(site) == 1 or _corner_of(*site[0]) is not None:
        return max(ls)
    vert = site[0][1].get("where") in ("left", "right")
    pos = [(c if f == site[0][0] else _mirrored(c)).get("y_mm" if vert else "x_mm", 0.0) for f, c in site]   # 另一面的位置左右翻過來
    return max(p + v / 2 for p, v in zip(pos, ls)) - min(p - v / 2 for p, v in zip(pos, ls))


def _counts(sure, cond):
    """確定的問題 → ({kind: 處數}, 磨白的實體角, {推不出分數的 kind: 處數})。一處（sites）裡同一種只算一次；同一個實體角正反面只算一次。"""
    counts, corners, unknown = {}, set(), {}
    for site in sites(sure):
        for k in dict.fromkeys(_condition_kind(c) for _, c in site):
            if k in cond.get("unknown", {}):
                unknown[k] = unknown.get(k, 0) + 1
            elif k == "corner_wear":
                corners.add(next(_corner_of(f, c) for f, c in site if _corner_of(f, c) is not None))
            else:
                counts[k] = counts.get(k, 0) + 1
    if corners:
        counts["corner_wear"] = len(corners)
    return counts, corners, unknown


def _length(c):
    """這個傷沿著切邊有多長（mm）：damage 量的 size_mm。沒有量（你按了是傷的、別的來源）回傳 None。"""
    v = c.get("size_mm")
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


def minor(sure, cond=None):
    """確定的問題是不是「只有一處、很小」：只有一處（sites），裡面都是角或切邊的磨白／小缺口，沿著切邊量到的長度不到 minor.max_mm。
    是的話回傳 (面, 候選, 長度)（候選 = 那一處的第一個），不是回傳 None。門檻和根據在 rules/psa_condition.yaml 的 minor。"""
    m = (cond or _condition_rules()).get("minor")
    if not m:
        return None
    ss = sites(sure)
    if len(ss) != 1:
        return None
    site = ss[0]
    L = _site_length(site)
    if all(_condition_kind(c) in ("corner_wear", "edge_wear") for _, c in site) and L is not None and L < float(m["max_mm"]):
        return site[0][0], site[0][1], L
    return None


def _edge_single(sure, cond, counts, corners, unknown):
    """只有一處切邊（不在角上）的磨白／小缺口、不到 edge_single.max_mm、沒有別的確定問題：回傳 (面, 候選, 長度)，不是回傳 None。"""
    es = cond.get("edge_single")
    if not es or unknown or corners or counts != {"edge_wear": 1}:
        return None
    site = next(s for s in sites(sure) if any(_condition_kind(c) == "edge_wear" for _, c in s))
    L = _site_length(site)
    if L is not None and L < float(es["max_mm"]) and all(_condition_kind(c) == "edge_wear" for _, c in site):
        return site[0][0], site[0][1], L
    return None


def _interpreted(cond, k, n):
    why = cond.get("interpreted", {}).get(k)
    if isinstance(why, dict):                               # 角：照磨白的角數各有一句（只有推論的那幾步有）
        return why.get(min(n, max(why)), None) if n >= min(why) else None
    return why


def psa_condition(sure, cond=None, unchecked=(), why="反光、背景太白或照片糊了"):
    """照 PSA 公布的卡況描述，確定的問題最多容許到幾分。sure = [(面, 候選)]；unchecked = [(面, 角)] 沒檢查到的角；
    why = 沒檢查到的原因（一句話，或 {(面, 角): 原因} 照每個角自己的原因講）。

    回傳 {"cap": 數字或 None, "cap_text": "7" 或 "≤5" 或 None, "basis", "calibrated": False}。
    cap 是卡況的上限：沒檢查到的角、推不出分數的污漬只會讓實際更低，依據裡會寫出來。預測分數（置中和卡況一起看）在 predicted()。
    """
    cond = cond or _condition_rules()
    counts, corners, unknown = _counts(sure, cond)
    if not counts and not unknown:
        return {"cap": None, "cap_text": None, "basis": [], "calibrated": False}
    src = "依據：PSA Grading Standards（%s），%s 讀；%s" % (cond["source_urls"][0], cond["read_on"], cond["read_how"])
    place = lambda f, c: ZH[f] + (c.get("where_zh") or ZH.get(c.get("where"), ""))
    # 第 20 輪 Q-052：你補報、照片上量不到大小的，不寫量到的長度
    long_ = lambda c, L, mx: "大小沒有量到，照最小的算（不到 %s mm）" % mx if c.get("size_unknown") else "沿著切邊長 %.1f mm（不到 %s mm）" % (L, mx)
    small = minor(sure, cond)
    if small:                                               # 只有一處很小的：8–9（推論，見 yaml 的 minor）
        f, c, L = small
        m = cond["minor"]
        txt = m["text_edge"] if _condition_kind(c) == "edge_wear" and m.get("text_edge") else m["text"]
        return {"cap": int(m["high"]), "cap_low": int(m["low"]), "cap_text": "%s–%s" % (m["low"], m["high"]), "rule": "minor",
                "basis": ["%s：只有這一處，%s" % (place(f, c), long_(c, L, m["max_mm"])),
                          txt.format(max_mm=m["max_mm"]), src],
                "calibrated": bool(cond.get("calibrated"))}
    one_edge = _edge_single(sure, cond, counts, corners, unknown)
    if one_edge:                                            # 只有一處短的切邊痕跡：8（推論，見 yaml 的 edge_single）
        f, c, L = one_edge
        es = cond["edge_single"]
        return {"cap": int(es["grade"]), "cap_text": str(es["grade"]), "rule": "edge_single",
                "basis": ["%s：只有這一處切邊的痕跡，%s" % (place(f, c), long_(c, L, es["max_mm"])),
                          es["text"].format(max_mm=es["max_mm"]), src],
                "calibrated": bool(cond.get("calibrated"))}
    ok = lambda g, k, n: n <= g["allows"].get(k, 0)
    basis, by_kind = [], {}
    for k, n in counts.items():
        what = "%s（%d %s）" % (cond["kinds"][k], n, "個角" if k == "corner_wear" else "處")
        first = next((g for g in cond["grades"] if ok(g, k, n)), None)
        by_kind[k] = (len(basis), first)
        if first is None:
            basis.append("%s：PSA 6 到 10 分的描述都沒有容許這一項" % what)
            continue
        above = [g["name"] for g in cond["grades"][:cond["grades"].index(first)]]
        basis.append("%s：%s的描述不容許；最早容許的是 %s（%s）" % (what, "、".join(above) + " " if above else "", first["name"], first["says"]))
        note = _interpreted(cond, k, n)
        if note:
            basis.append(note)
    for k, n in unknown.items():
        basis.append("%s（%d 處）：%s" % (cond["kinds"][k], n, cond["unknown"][k]))
    if len(counts) > 1 and any(g.get("max_kinds") for g in cond["grades"]):
        basis.append("MINT 9 只容許其中一種小瑕疵；有兩種以上就到不了 9")
    cap = None
    if counts:
        cap = next((g["grade"] for g in cond["grades"]
                    if all(ok(g, k, n) for k, n in counts.items()) and len(counts) <= g.get("max_kinds", len(counts))), cond["floor"])
        i, g = by_kind.get("surface_wear", (None, None))
        if g and g["grade"] == cap:                         # 第 8 輪 Q-010：表面磨損決定卡況時講明，一處和很多處、淺的和深的現在都是同一個分數
            basis[i] += "；處數和深淺沒有算進去"
        missed = sorted({(f, w) for f, w in unchecked if _physical(f, w) not in corners}, key=lambda x: (FACES.index(x[0]), CORNERS.index(x[1])))
        if missed:
            said = why if isinstance(why, str) else "、".join(dict.fromkeys(why[m] for m in missed if why.get(m)))
            basis.append("%s沒有檢查到%s，沒算進去，實際可能更低" % ("、".join(ZH[f] + ZH[w] for f, w in missed), "（%s）" % said if said else ""))
        basis.append("照 PSA 的文字，卡況最多到 PSA %s（置中另外算）。還沒有用真實送評的分數校正過" % cap)
    else:
        basis.append("照 PSA 的文字，卡況上不了 PSA 10，但最多到幾分推不出來（置中另外算）")
    basis.append("依據：PSA Grading Standards（%s），%s 讀；%s" % (cond["source_urls"][0], cond["read_on"], cond["read_how"]))
    num = int(str(cap).lstrip("≤")) if cap else None
    return {"cap": num, "cap_text": cap, "basis": basis, "calibrated": bool(cond.get("calibrated"))}


# ---------------------------------------------------------------- 印刷瑕疵（出廠就有）：你按了「印刷瑕疵」的候選（第 7c 輪）
#
# 印刷瑕疵不是磨損：不算傷、不算疑似、不算污漬、不進確定的清單、不讓判定變成「要先確認」，只經過下面這一條上限影響預測分數。
# PSA 公布的文字（https://www.psacard.com/gradingstandards，改寫）：PSA 10 可以容許一處不影響整體觀感的輕微印刷瑕疵；PSA 9 只容許一項小瑕疵，
# 輕微的印刷瑕疵是列出來的其中一種；PSA 8、7 在輕微磨損之外也容許輕微的印刷瑕疵；明顯的印刷瑕疵會降分。PSA 沒有分出廠的和後來的，只看大小和觀感。
# 「輕微」PSA 沒有給數字。這裡用最長的一邊（w_mm、h_mm、size_mm 取大的）：
#   卡主看過實體卡、確認是印刷白點的那一處（Sylveon 背面下邊左起 57.5 mm）兩次掃描量到 0.93 × 0.24 mm（size_mm 0.96），40 和 32 px/mm 差不到 0.01 mm。
#   PRINT_SLIGHT_MM 放 1.5：比那一點大一半（解析度低時，邊緣模糊每邊會多量到約 2 px，22 px/mm 是 0.1 mm），還是要湊近才看得到的一個點。
#   PRINT_SMALL_MM 放 3.0：和 rules/psa_condition.yaml 的 edge_single 同一個「短的一處」；更大的算大的。
# 這一條沒有任何一張真的送評過的卡可以對照（calibrated: false），程式和給人看的字都要講。
PRINT_ZH = "印刷瑕疵（出廠就有）"
PRINT_SLIGHT_MM = 1.5
PRINT_SMALL_MM = 3.0
PRINT_UNCALIBRATED = "照 PSA 的文字推的，還沒有送評過的卡可以對照"


PRINT_NOT_KINDS = ("pressure mark / dent", "pressure mark / line", "scratch", "scratch-like line", "crease")


def printable(c):
    """這個候選可以標成印刷瑕疵嗎（第 7c 輪審查）：角上的磨白、小缺口是磨損（PSA 寫的切邊磨白是磨損，不是印刷）；
    壓痕、刮痕、摺痕是後來弄的；只有掃光影片看到的只看得到凹凸（指甲壓痕），都不是印刷。卡面和切邊上的白點、污漬可以。"""
    return not ((c.get("zone") == "corner" and c.get("kind") in _RIM_KINDS) or c.get("kind") in PRINT_NOT_KINDS
                or _sources(c) == ["sweep"])


def label_of(labels, face, c):
    """人工標記；標成印刷瑕疵、但這個候選不可能是印刷的（printable，例如舊的標記）當成沒標，照磨損算。
    第 12 輪 R12-1：「看不出來」蓋不過程式自己就確定的證據（faint_overruled）：記下來，判定照沒標算。"""
    lab = ((labels or {}).get(face) or {}).get(c.get("id"))
    return None if (lab == "print" and not printable(c)) or faint_overruled(c, lab) else lab


def faint_overruled(c, lab):
    """第 12 輪 R12-1：你按了「看不出來」，但這個候選不用你的答案就已經是確定的證據（_decisive(c, None)：照片上清楚的角磨白、切邊的小缺口）。
    「看不出來」只講肉眼，儀器量得很清楚的不因此拿掉：標記留著，單次和整張卡都照沒標算（站上帶 faint_kept 和 FAINT_KEPT_TEXT）。
    不是確定的（疑似、只有掃光看到的、污漬）照第 10 輪：不算傷、不算疑似。label_of 和 _not_sightings、_sightings 都照這一條。"""
    return lab == "faint" and bool(_decisive(c, None))


# 第 12 輪 R12-1：按了「看不出來」、照片上卻量得很清楚的那一處（單次的 verdict.faint_kept、整張卡那一處的 text 後面）
FAINT_KEPT_TEXT = "你按了「看不出來」，但這一處照片上量得很清楚，不靠肉眼判斷，所以照樣算進去，和沒按一樣"


def print_size(c):
    """印刷瑕疵最長的一邊（mm）：w_mm、h_mm、size_mm 取大的；都沒有量回傳 None。"""
    vs = [float(c[k]) for k in ("w_mm", "h_mm", "size_mm") if isinstance(c.get(k), (int, float)) and np.isfinite(c[k])]
    return max(vs) if vs else None


def print_rule(prints):
    """印刷瑕疵的上限（和置中、卡況的上限一樣取最差的）。prints = [(面, 候選)]，一處一筆。沒有回傳 None。
      一處輕微的（不到 PRINT_SLIGHT_MM）：10 有機會、9 有風險 → 上限不動、下限最多 9。
      兩到三處輕微的，或只有一處不算輕微但小的（不到 PRINT_SMALL_MM）：上限 9、下限 8。
      更多、大的、或小的再加上別的：上限 8、下限 7。量不到大小的當成小的（不當成輕微）。
    回傳 {"n", "high", "low", "text", "basis"}；text 是給人看的一句話。"""
    if not prints:
        return None
    sizes = [print_size(c) for _, c in prints]
    n = len(prints)
    slight = sum(1 for s in sizes if s is not None and s < PRINT_SLIGHT_MM)
    small = sum(1 for s in sizes if s is None or PRINT_SLIGHT_MM <= s < PRINT_SMALL_MM)
    if n == 1 and slight == 1:
        high, low = 10, 9
        text = "有 1 處%s：PSA 容許輕微的，10 有機會、9 有風險" % PRINT_ZH
    elif (slight == n and n <= 3) or (n == 1 and small == 1):
        high, low = 9, 8
        # 第 8 輪 Q-009：以前寫「PSA 只容許一處輕微的，最高 9」，讀起來像自相矛盾。講清楚是 10 只容許一處、9 容許一項小的印刷瑕疵
        # 第 10 輪 Q-022：PSA 沒有寫幾處、多大：「10 只容許一處」「這幾處算成一項」是本專案的讀法，不寫成 PSA 的話（範圍不動）
        text = ("有 %d 處輕微的%s：PSA 沒有寫容許幾處，本專案讀成 10 分只容許一處，所以到不了 10；PSA 9 容許一項小的印刷瑕疵，"
                "把這幾處算成這一項是本專案的推論，最高 9、最低 8" % (n, PRINT_ZH) if slight == n
                else "有 1 處%s，比輕微的大：最高 9、最低 8" % PRINT_ZH)
    else:
        high, low = 8, 7
        text = "有 %d 處%s：比本專案讀的容許範圍多或大（PSA 沒有寫處數和大小），最高 8、最低 7" % (n, PRINT_ZH)
    text += "（%s）" % PRINT_UNCALIBRATED
    where = "、".join("%s%s約 %s" % (ZH[f], c.get("where_zh") or ZH.get(c.get("where"), ""), "%.1f mm" % s if s is not None else "（沒量到大小）")
                     for (f, c), s in zip(prints, sizes))
    basis = ["%s %d 處（你標的，不算磨損）：%s" % (PRINT_ZH, n, where),
             "PSA 10 容許不影響觀感的輕微印刷瑕疵，PSA 9 只容許一項小瑕疵（輕微的印刷瑕疵是其中一種），明顯的會降分；"
             "PSA 沒有寫處數和大小：10 只算一處、最長不到 %.1f mm 的算輕微、不到 %.0f mm 的算小，都是本專案的讀法" % (PRINT_SLIGHT_MM, PRINT_SMALL_MM),
             "印刷瑕疵這一條%s" % PRINT_UNCALIBRATED]
    return {"n": n, "high": high, "low": low, "text": text, "basis": basis}


def _with_print(pr, point, cen, before):
    """印刷瑕疵和別的上限合起來（第 7c 輪審查）→ (新的卡況 point, 給人看的那一句)。before = 沒有印刷瑕疵時的 (上限, 下限)。
      卡況的上限已經是 9（一處很小的傷）：PSA 9 只容許一項小瑕疵，再加上印刷瑕疵就是兩項 → 上限 8（本專案的推論）。
      第 10 輪 Q-022：置中最多 9 不疊：PSA 9 的置中是另外一句，不是那幾項小瑕疵之一（以前置中 9 加一處輕微的印刷瑕疵是 8）。
      加進來範圍不變（磨損或置中已經比較低）：那一句不講「10 有機會」，講分數由磨損（或置中）決定、這一處不會再往下拉。
      其他：print_rule 自己的那一句（範圍就是印刷瑕疵決定的）。"""
    stack = before[0] == 9 and point[0] == 9 and pr["high"] >= 9   # 卡況已經有一項小瑕疵（只有置中最多 9 的不算，見上面）
    hi = (min(point[0], pr["high"]), min(point[1], pr["low"]))
    if stack:
        hi = (8, min(hi[1], 8))
    tail = "（%s）" % PRINT_UNCALIBRATED
    head = "有 %d 處%s" % (pr["n"], PRINT_ZH)
    after = (min(cen[2], hi[0]), min(cen[1], hi[1], cen[2], hi[0]))
    # QA 第七輪 Q-024 驗收時看到的：卡況是 10、置中跨 9/10 的卡，範圍是置中給的，不寫成「由卡況決定」（上限一樣時看下限是誰壓的）
    by = "卡況" if point[0] < cen[2] or (point[0] == cen[2] and point[1] <= cen[1]) else "置中"
    if stack:
        text = "%s：PSA 9 只容許一項小瑕疵，這張卡另外還有一處小問題；把印刷瑕疵算成另一項、加起來最高 8 是本專案的推論%s" % (head, tail)
    elif after == before:
        text = "%s：PSA 容許輕微的一處，這張卡的分數由%s決定，這一處不會再往下拉%s" % (head, by, tail) if pr["high"] == 10 else \
            "%s：這張卡的分數由%s決定，這%s不會再往下拉%s" % (head, by, "一處" if pr["n"] == 1 else "幾處", tail)
    else:
        text = pr["text"]
    return hi, text


def _num(g):
    """"10"、"9"、"≤6" → 10、9、6（≤ 的意思是那個數字或更低）。"""
    return None if g is None else int(str(g).lstrip("≤"))


def _low_text(g, floors):
    return "≤%d" % g if g in floors else str(g)


def predicted(faces, judged, psa, sure, open_, corners_unseen, n_stain=0, n_weak=0, cond=None, state=None, why_insufficient=None,
              weak_corners=(), unsupported=(), prints=(), n_folded_open=0, n_folded=0, n_dust=0, n_veil=0, corners_open=(), n_dust_again=0,
              shot=(), undecided_marks=()):
    """預測的 PSA 分數。PSA 每個分數的描述同時寫了置中和卡況，要全部符合才給那個分數，所以取兩個上限比較低的那個：
      置中上限  rules/centering.yaml 的 PSA 門檻（正面、背面），caps() 算的；量測誤差內最好、最差的情況就是範圍的兩頭。
      卡況上限  rules/psa_condition.yaml，只用確定的問題（_decisive）；只有一處很小的傷時是 8–9（minor）。
    章上的範圍 low–high 只從這兩樣來：確定的證據、量到的置中（和它的量測誤差）。另外：有印刷框卻量不到置中的面，下限放到最低。
    滿版卡（is_full_art）的正面置中程式還不會量：只寫一句，不放寬範圍、不叫人重拍。
    worst = 還沒確認的疑似傷痕（分數到 BLOCK_SCORE、確定的以外）都是真的、沒看清楚的角都磨白、太淡的角是磨白、沒有掃光影片的面有壓痕時的下限；
      「最低」只放有一點證據的東西：滿版卡的角和邊（unsupported）沒有證據，不拉低 worst，只另外寫一句 unsupported_text（第 5d 輪）；
      只在比 low 低時給 worst_text（頁面在章下面多一行小字），疑似的不會拉低章上的範圍。yaml 的 combined_low（推論，沒有量測根據）只用在 worst。
    sure = [(面, 候選)] 確定的；open_ = [(面, 候選)] 還沒確認、分數過門檻的；corners_unseen = [(面, 角)]；
    weak_corners = [(面, 候選)] 有磨白的跡象但分數不到門檻的角：不算確定的證據，但章的下限把它算成磨白的角，上限不變（第 5c 輪）。
    undecided_marks = [(面, 候選)] open_ 裡分數夠、可是分不出是不是傷的（undecided：可能是反光、可能是印刷；第 13 輪修復 L1）：和太淡的角一樣，
      章的下限把它算進去，上限不變。不然同一個角量得越白、範圍反而越高（分數 9 的不算進下限、分數 2.5 的卻算）。
    unsupported = [(面, 角或邊)] 滿版卡的角和邊（第 14 輪：看過、沒有記號不代表乾淨）：不叫人重拍，但也不能給單一的分數——
      章的下限 = 那裡如果有一處輕微的磨白（一個角；只有邊的話是一處短的切邊痕跡）時的卡況（推論）。
    prints = [(面, 候選)] 你標成印刷瑕疵的（一處一筆）：不算卡況，只經過 print_rule 的上限（第 7c 輪）。
    n_folded_open、n_folded（整張卡合起來時）：收起來的處數。open_、n_stain、n_weak 的數字照舊算進「最低」，
      依據裡寫的處數扣掉收起來的，和頁面上的數字一樣（收起來的另外寫一句）。
    n_veil：每一次都在邊框白霧反光裡、位置對不上而收起來的處數（整張卡，第 7e 輪審查：不算在 n_folded「只有一次看到」裡）。
    n_dust：只在一張照片看到的小白點（dust_like，第 7e 輪）收起來的個數。小白點是「分不出來」，本來就不進範圍、不進「最低」：只多寫一句講明。
      n_dust_again = 其中這張卡別次掃描也在同一處看到的個數（和 verdict.dust.text 同一種分法，第 7e 輪 L-1）。
    corners_open = [(面, 角)] 程式沒判到、你也還沒在放大圖按「有白邊／沒有」的角（含滿版卡的角；評級盒裡的不算）：
      那裡有沒有磨白不知道，分數只是上限（第 7e 輪 C-1）：text「最多 N」（N = 範圍的上面那個數），不說最低幾分
      （low 放到最低 floor、grade 和 worst_text 都不給），ceiling = {"corners", "text"}；角都按過了就照常給範圍。
    回傳 {"low", "high", "grade", "text", "worst", "worst_text", "unsupported_text", "print_text", "basis", "ceiling", "calibrated": False}。grade 只在 low == high 時有。
    centring_text：有一面的置中還沒有確定時一句短的（unsettled_short；第 14 輪，頁面放在章下面），沒有是 None。
    unsupported_text：有不能說乾淨的角或邊時一句短的白話（頁面放在章下面，「最低」那一行後面），沒有是 None。
    shot = [面]（整張卡）拍了、但每一次都沒判的面：沒判的原因寫「每一次都沒有判」，不寫「沒有拍」（第 8 輪審查 R1-4）。
    照片不足（state insufficient）、有一面照片糊了或沒拍、或沒有任何一面真的檢查過傷痕時，數字全部是 None（text「看不出來」）；
    另一面有確定的證據時章照舊是「上不了 PSA 10」，只是不給數字。這時另外給 none_text：為什麼看不出來的一個短句（第 7f 輪：
    整張卡頁面講「最近一次沒算」時用這一句，以前一律寫「很多邊角看不清楚」，不是真的原因）。
    """
    cond = cond or _condition_rules()
    floor_c = _num(cond["floor"])
    calib = "還沒有用任何一張卡的真實 PSA 分數校正過（calibrated: false）：這是照 PSA 公布的文字和量到的數字推的，不是統計出來的機率"
    none = {"grade": None, "low": None, "high": None, "worst": None, "worst_text": None, "unsupported_text": None, "print_text": None,
            "centring_text": "；".join(t for t in (unsettled_short(f, used(faces[f])) for f in judged) if t) or None,
            "text": "看不出來", "ceiling": None, "calibrated": False}
    examined = [f for f in judged if faces[f].get("damage_checked") is not False]
    if not examined or state == "insufficient":
        if not examined:
            why = ("%s照片糊了，傷痕沒有檢查" % "、".join(ZH[f] for f in judged)) if judged else "沒有一面判得出來"
            basis = [why + "：只看置中推不出分數，要重拍"]
        else:
            basis = ["照片不足（%s）：有東西沒看完，推出來的分數沒有根據，先照原因處理" % (why_insufficient or "見判定的原因")]
        if psa:
            basis.append("置中（這部分有量到）最多到 PSA %s（量測誤差內最好 %s、最差 %s）" % (psa["grade"], psa["best_case"], psa["worst_case"]))
        # none_text：有一面沒有判、沒有拍時講那一面自己的原因，不然只取原因的第一句（第 7f 輪：整句原因可能好幾句，放進「看不出分數（…）」太長）
        said = (why_insufficient or "見判定的原因").split("。")[0]
        said = said if said.count("（") == said.count("）") else said.split("（")[0]     # 第 14 輪：括號裡有好幾句（每個方向的讀數）時不切在括號中間
        return dict(none, basis=basis + [calib], none_text=why if not examined else _gone_text(faces, judged, []) or said)

    blurred = [f for f in judged if faces[f].get("damage_checked") is False]
    missing = [f for f in FACES if f not in judged]
    if blurred or missing:                                  # 一整面糊了或沒拍：那一面的四個角、切邊、表面都不知道，推出來的範圍沒有根據
        basis = ["%s：那一面的角、切邊和表面的傷都不知道，推不出分數，要重拍" % "、".join(
            ["%s照片糊了，傷痕沒有檢查" % ZH[f] for f in blurred] + ["%s%s" % (ZH[f], "沒有判" if f in faces or f in shot else "沒有拍") for f in missing])]
        if sure:
            basis.append("另一面確定的證據照樣算：上不了 PSA 10")
        if psa:
            basis.append("置中（有量到的部分）最多到 PSA %s" % psa["grade"])
        return dict(none, basis=basis + [calib], none_text=_gone_text(faces, judged, blurred, shot))

    basis = ["預測分數 = 置中上限和卡況上限比較低的那個：PSA 每個分數的描述同時寫了置中和卡況，要全部符合才給那個分數。"
             "章上的範圍只用確定的證據和量到的置中（含量測誤差）"]
    floors = {floor_c}
    fa = [f for f in judged if is_full_art(faces[f])]                   # 滿版卡：置中只看另一面，不放寬
    no_cen = [f for f in judged if not measured(used(faces[f])) and f not in fa]
    if psa:
        floors.add(_num(psa["worst_case"]) if str(psa["worst_case"]).startswith("≤") else None)
        cen = (_num(psa["grade"]), _num(psa["worst_case"]), _num(psa["best_case"]))
        cs = {f: used(faces[f]) for f in judged}
        txt = "；".join("%s %s" % (ZH[f], _pairs(c)) for f, c in cs.items() if cap_axes(c))
        basis.append("置中：%s。照 PSA 公布的置中門檻（rules/centering.yaml），置中最多到 PSA %s%s" % (
            txt, psa["grade"], "；在量測誤差內，最好 PSA %s、最差 PSA %s" % (psa["best_case"], psa["worst_case"]) if psa["borderline"] else ""))
    else:
        cen = (10, 10, 10)
        basis.append("置中：兩面都量不到，沒有算進來")
    at_cen = len(basis)                                     # 第 8 輪 Q-008：PSA 置中數字是「大約」的那一句放在置中那一行後面（下面知道卡況以後才決定要不要）
    basis += [full_art_text(f, used(faces[f])) for f in fa] + [no_frame_text(f, used(faces[f])) for f in no_cen]
    cen_low = cen[1]                                        # 量到的置中自己的下限（下面沒有確定的那一面會把它放到最低）
    if no_cen:
        cen = (cen[0], floor_c, cen[2])
        basis.append("範圍的下限放到最低：%s，置中可能到任何分數" % _cen_open(faces, no_cen))

    # 同一個實體的角已經有確定的磨白：分不出來的那一塊不再往下算
    have = {_corner_of(f, c) for f, c in sure} - {None}
    undecided_marks = [(f, c) for f, c in undecided_marks if _corner_of(f, c) not in have]
    pc = psa_condition(sure, cond)
    exact = True                                            # 卡況上限有沒有一個確定的數字
    if pc["cap"] is not None:
        point = (pc["cap"], pc.get("cap_low", pc["cap"]))
        basis.append("卡況：照 PSA 的文字最多到 PSA %s" % pc["cap_text"])
        basis += pc["basis"] if pc.get("rule") else pc["basis"][:-2] + pc["basis"][-1:]   # 每一種確定的問題對到 PSA 哪一句；最後一句是出處
    elif sure:                                              # 只有推不出分數的（確認過的污漬）
        point, exact = (9, floor_c), False
        basis.append("卡況：確認過的污漬讓它上不了 PSA 10（PSA 10 要沒有任何污漬），所以範圍最高寫 9；"
                     "PSA 9 以下只寫了蠟漬，其他污漬會到幾分推不出來，所以下限放到最低")
        basis += pc["basis"][:-2] + pc["basis"][-1:]
    else:
        point = (10, 10)
        basis.append("卡況：檢查過的地方沒有找到確定的問題")
    rule = pc.get("rule")
    pr = print_rule(prints)
    print_text = None
    if pr:                                                  # 印刷瑕疵：和卡況的上限一樣取最差的（有磨損的卡照舊由磨損決定）
        before = (min(cen[2], point[0]), min(cen[1], point[1], cen[2], point[0]))
        point, print_text = _with_print(pr, point, cen, before)
        basis.append(print_text)
        basis += pr["basis"]
    if weak_corners or undecided_marks:                     # 太淡的角、分不出是不是傷的：不是確定的證據，但比沒有多 → 只把下限往下拉（上限不變）
        wc = psa_condition(list(sure) + list(weak_corners) + list(undecided_marks), cond)
        wl = wc.get("cap_low", wc["cap"]) if wc["cap"] is not None else point[1]
        for f, c in weak_corners:
            basis.append("%s%s有磨白的跡象，但太淡（分數 %.1f，要 %.0f 以上才算確定）：不算確定的證據，但章的下限把它算成磨白的角（下限 %d），上限不變；"
                         "%s" % (ZH[f], ZH.get(c.get("where"), ""), c["score"], BLOCK_SCORE, min(point[1], wl), WEAK_TODO))
        for f, c in undecided_marks:
            basis.append("%s%s照片上看得到%s，但%s：不算確定的證據，但章的下限把它算進去（下限 %d），上限不變" % (
                ZH[f], ZH.get(c.get("where"), ""), c.get("kind_zh") or KIND_ZH.get(c.get("kind"), ""), undecided_why(c), min(point[1], wl)))
        point = (point[0], min(point[1], wl))
    if unsupported:                                         # 滿版卡的邊和角：不能說乾淨 → 下限 = 那裡有一處輕微磨白時的卡況（推論）
        # 章的下限一次只算一個「還不確定的」（第 5c 輪修正）：太淡的角（上面）和這裡各自和確定的證據一起算，取低的那個，不疊在一起；
        # 兩個同時成立只放在「最低」那一行（UMB2：小缺口 + 太淡的角 = 8、小缺口 + 還不會判的角 = 8，疊起來是 7，卡主的判斷 8–9）
        have = {_corner_of(f, c) for f, c in sure}
        corner = next(((f, w) for f, w in unsupported if w in CORNERS and _physical(f, w) not in have), None)
        side = next(((f, w) for f, w in unsupported if w in SIDES), None)
        mark = None
        if corner:
            mark = (corner[0], {"class": "damage", "zone": "corner", "kind": "whitening", "where": corner[1], "x_mm": 0.0, "y_mm": 0.0})
        elif side:
            mid = {"top": (CARD_W_MM / 2, 0.0), "bottom": (CARD_W_MM / 2, CARD_H_MM), "left": (0.0, CARD_H_MM / 2), "right": (CARD_W_MM, CARD_H_MM / 2)}[side[1]]
            mark = (side[0], {"class": "damage", "zone": "edge", "kind": "whitening", "where": side[1], "x_mm": mid[0], "y_mm": mid[1],
                              "w_mm": 1.0, "h_mm": 1.0, "size_mm": 1.0})
        names = "；".join(ZH[f] + ("四個角和四條邊" if {w for g, w in unsupported if g == f} == set(CORNERS + SIDES)
                                   else "、".join(ZH[w] for g, w in unsupported if g == f)) for f in dict.fromkeys(f for f, _ in unsupported))
        basis.append("%s：%s，所以不給單一的分數" % (names, FOIL_TEXT))
        if mark:
            hc = psa_condition(list(sure) + [mark], cond)
            ul = hc.get("cap_low", hc["cap"]) if hc["cap"] is not None else floor_c
            basis.append("範圍的下限（推論）：如果滿版卡的%s有一處看漏的輕微磨白，照 PSA 的文字是 %d（%s）；上限照檢查到的地方" % (
                "角" if corner else "邊", ul, "PSA 8 容許一到兩個角極輕微的磨損" if corner else "一處短的切邊痕跡放 8，見 rules/psa_condition.yaml 的 edge_single"))
            point = (point[0], min(point[1], ul))

    comb = cond.get("combined_low") or {}                   # 沒有量測根據的「再低一分」（推論）：只用在「最低」那一行，不動章上的範圍
    steps = int(comb.get("steps", 1)) if comb else 0
    on_edge = lambda counts, v: bool(comb) and len(counts) >= 2 and counts.get(comb["kind"], 0) > comb["more_than"] and v > floor_c
    high = min(cen[2], point[0])
    low = min(cen[1], point[1], high)
    if psa and (psa["borderline"] or cen[2] < 10 and cen[2] <= point[0]) and cen[1] + 1 >= CEN_APPROX_DOWN_TO:   # 置中決定上限，或量到的在門檻的量測誤差內
        basis.insert(at_cen, CEN_APPROX_TEXT)                                   # 差的那一條門檻 = 最差的那一分再上一分（PSA 6、5 分的數字沒寫「大約」）
    if low != high:
        parts = (["置中在門檻邊緣（量測誤差內最好 %s、最差 %s）" % (psa["best_case"], psa["worst_case"])] if psa and cen[1] < cen[2] and not no_cen else []) + \
            (["只有一處很小的傷（8–9）"] if rule == "minor" else []) + ([] if exact else ["卡況上限推不出來"]) + \
            ([_cen_open(faces, no_cen)] if no_cen else []) + \
            (["太淡的角（%s）算進下限" % "、".join(ZH[f] + ZH.get(c.get("where"), "") for f, c in weak_corners)] if weak_corners else []) + \
            (["分不出是不是傷的（%s）算進下限" % "、".join(ZH[f] + ZH.get(c.get("where"), "") for f, c in undecided_marks)] if undecided_marks else []) + \
            ([FOIL_SHORT] if unsupported else []) + \
            (["%s（最高 %d、最低 %d）" % (PRINT_ZH, pr["high"], pr["low"])] if pr and pr["low"] < pr["high"] else [])
        basis.append("沒有單一的分數，只給範圍：%s" % "、".join(parts or ["見上面"]))

    dents = no_dent_check(faces, judged)
    hyp = (list(sure) + list(open_) + list(weak_corners)                 # 還不會判的角（unsupported）不放進來：沒有證據（第 5d 輪）
           + [(f, {"class": "damage", "zone": "corner", "kind": "whitening", "where": w, "x_mm": 0.0, "y_mm": 0.0}) for f, w in corners_unseen]
           + [(f, {"class": "damage", "zone": "border", "kind": "pressure mark / line", "where": "top", "x_mm": 0.0, "y_mm": 0.0}) for f in dents])
    worst = low
    # 第 10 輪 K-001d：疑似的、沒看清楚的角、壓痕都沒有（只剩確定的問題「再低一分」）時，不說「疑似的也算進去」
    lead = "疑似的也算進去" if len(hyp) > len(sure) else "確定的問題合起來"
    if len(hyp) > len(sure) or (sure and on_edge(_counts(sure, cond)[0], low)):
        hc = psa_condition(hyp, cond)
        w = hc.get("cap_low", hc["cap"]) if hc["cap"] is not None else floor_c
        edge_w = on_edge(_counts(hyp, cond)[0], w)
        if edge_w:
            w = max(floor_c, w - steps)
        worst = min(low, w)
        if edge_w and worst < low:
            basis.append("「最低」再低一分（推論，沒有量測根據）：" + comb["text"])
        if worst < low:
            why = []
            if open_:
                kinds = "、".join(dict.fromkeys("%s%s" % (ZH[f], c.get("kind_zh") or KIND_ZH.get(c.get("kind"), "")) for f, c in open_))
                shown = len(open_) - n_folded_open          # 頁面上「疑似」數的是沒有收起來的：這裡的數字和它一樣，收起來的另外講
                why.append(("還沒確認的 %d 處疑似傷痕（%s）如果是真的" % (shown, kinds) if shown > 0 else "") +
                           ("%s先收起來的 %d 處也當成真的" % ("，" if shown > 0 else "", n_folded_open) if n_folded_open else ""))
            if corners_unseen:
                why.append("沒看清楚的角（%s）當成也可能磨白" % "、".join(ZH[f] + ZH[w_] for f, w_ in corners_unseen))
            if weak_corners:
                why.append("太淡的角（%s）當成磨白" % "、".join(ZH[f] + ZH.get(c.get("where"), "") for f, c in weak_corners))
            if dents:
                why.append("%s，壓痕沒檢查，當成可能有壓痕" % _dent_short(dents, faces))
            if edge_w and len(hyp) == len(sure):
                why.append("確定的角磨損已經在那個分數的邊緣、又有別種確定的問題")
            basis.append("%s，最低 %d%s：%s（這一行不改章上的範圍）" % (lead, worst, " 或更低" if worst in floors else "", "；".join(why)))
    if n_stain:
        basis.append("%d 處疑似污漬或分不出來的小點沒有算進範圍：擦得掉就不影響；擦不掉的污漬 PSA 只寫了蠟漬，推不出幾分" % n_stain)
    if n_weak:
        basis.append("%d 個很弱的候選（分數不到 %.0f）沒有算進範圍" % (n_weak, BLOCK_SCORE))
    if n_folded:
        basis.append("另有 %d 處只有一次看到、別次看清楚卻沒有，先收起來，不算在上面的數字裡" % n_folded)
    if n_veil:
        basis.append("另有 %d 處每一次都在邊框反光的那一片裡、位置對不上，分不出是不是反光，先收起來，不算在上面的數字裡" % n_veil)
    if n_dust > n_dust_again:
        basis.append("另有 %d 個像灰塵的小點先收起來（只在一張照片看到的多半是灰塵）：這些小點本來就是分不出來的，不算進範圍，也不算進「最低」"
                     % (n_dust - n_dust_again))
    if n_dust_again:
        basis.append("另有 %d 個小點也收成一行，這張卡別次掃描也在同一處看到（整張卡那一頁列出來）：小點本來就是分不出來的，不算進範圍，也不算進「最低」"
                     % n_dust_again)
    basis.append("沒有算進範圍：卡面圖案區的小傷（只會讓分數更低）")
    basis.append(calib)
    text = _low_text(low, floors) if low == high else "%s–%d" % (_low_text(low, floors), high)
    worst_text = "%s：最低 %d%s" % ("疑似的也算進去" if len(hyp) > len(sure) else "確定的角磨損在分數邊緣、又有別種確定的問題",
                                   worst, " 或更低" if worst in floors else "") if worst < low else None
    unsupported_text = None
    if unsupported:
        ws = {w for _, w in unsupported}
        what = "邊和角" if ws & set(CORNERS) and ws & set(SIDES) else ("角" if ws & set(CORNERS) else "邊")
        unsupported_text = "%s的%s沒有算進去：沒有記號不代表乾淨" % ("、".join(ZH[f] for f in dict.fromkeys(f for f, _ in unsupported)), what)
    ceiling = None
    if corners_open:                                        # 有角沒判到、你也還沒按：只是上限，不給下限（第 7e 輪 C-1）
        names = "；".join("%s的%s" % (ZH[f], "、".join(ZH[w] for g, w in corners_open if g == f)) for f in dict.fromkeys(f for f, _ in corners_open))
        if high >= 10:                                      # 第 8 輪 Q-002：上限 10 等於什麼都沒說，不印「最多 10」，照「看不出來」講是哪幾個角沒判
            # 第 8 輪審查 R1-2：不說「檢查到的地方沒有擋住 10」（置中可能最多 9、只是最好的情況到 10，也可能還有疑似的要確認）
            # R1-7：印刷瑕疵那一句照留（和「最多 N」那一條一樣拿掉講最低的部分），整張卡的註記才不會不見
            return dict(none, basis=[basis[0], "%s沒有判到（反光、太淡、和背景分不開，或滿版卡的角）：那裡有沒有磨白不知道；最好的情況是 10，"
                                               "上限是 10 等於什麼都沒說，所以先不給分數。在那幾個角的放大圖按「有白邊」或「沒有」再估" % names]
                        + [b for b in map(_no_floor, basis[1:]) if b], none_text=("%s沒有記號也不代表乾淨" if set(corners_open) <= set(unsupported) else "%s沒判到") % names, unsupported_text=unsupported_text,
                        print_text=_no_floor(print_text) if print_text else None)
        # 第 8 輪 Q-011：角按完以後還有程式不會判的邊或角（滿版卡，unsupported）時還是範圍，不能說「分數就會確定」
        after = "範圍會縮小" if set(unsupported) - set(corners_open) else "分數就會確定"
        ceiling = {"corners": [{"face": f, "where": w} for f, w in corners_open],
                   "text": "%d 個角沒判到，只能說最多 %d：在那幾個角的放大圖按「有白邊」或「沒有」，%s" % (len(corners_open), high, after)}
        basis = [b for b in map(_no_floor, basis) if b]    # 不說最低幾分：講下限、最低的句子拿掉或改寫（第 7e 輪 P-3）
        basis.insert(1, "%s沒有判到（反光、太淡、和背景分不開，或滿版卡的角）：那裡有沒有磨白不知道，所以只說最多 %d，不說最低幾分。"
                        "在那幾個角的放大圖按「有白邊」或「沒有」，%s" % (names, high, after))
        print_text = _no_floor(print_text) if print_text else None
        low, worst = min(floor_c, high), None             # low 只當成「有分數」的記號（頁面用 low != null 判斷），不是下限：要看 ceiling
        text, worst_text = "最多 %d" % high, None
    # 第 10 輪（Q-002 餘下的、Q-019d）：有一面壓痕沒檢查（沒有掃光、格數太少、兩張照片、只掃過一部分）時不說「10」，只說「最多 10」。
    # 第 13b 輪 Q-032：上面是 10 的範圍也一樣（以前「8–10」照印，和兩面都檢查過的卡一樣；實測 7651 正面反光只掃過 88%，照樣寫 8–10）。
    # low、high 照舊（章上的範圍只用確定的證據），worst、worst_text 照舊（壓痕的假設在「最低」那一行），ceiling 照舊是 None（那是沒判的角那一條）
    # 第 14 輪 L-1：每一種情形同一條規則（第 10 輪 R1-5 留著的「沒有掃光影片、只有置中分不出的 9–10」也一樣寫「最多 10」）
    at_most = bool(dents) and not ceiling and high == 10
    if at_most:
        text = "最多 10"
        # 第 14 輪：下限放到最低只是因為有一面的置中還沒有確定時，章上看不到下限（「最多 10」），疑似的會拉到多低照樣講（7651：最低 5 或更低）
        if no_cen and not worst_text and len(hyp) > len(sure) and w < min(cen_low, point[1], high):
            worst_text = "疑似的也算進去：最低 %d%s" % (w, " 或更低" if w in floors else "")
    return {"grade": int(low) if low == high and not ceiling and not at_most else None, "low": int(low), "high": int(high), "text": text,
            "worst": None if worst is None else int(worst), "worst_text": worst_text, "unsupported_text": unsupported_text, "print_text": print_text, "centring_text": none["centring_text"],
            "basis": basis, "ceiling": ceiling, "calibrated": False}


# 第 23 輪：一定給一個最可能的分數（verdict.estimate、整張卡的 merged.estimate）。predicted 的意思不變（只用確定的證據，看不完就不給數字）；
# 這裡只要兩面都找到、置中有量到就給：沒確認的、沒檢查到的只讓範圍變寬、信心變低，不動那個數字。全部沒有用真實送評的分數校正過。
CEN_NEAR = 2.5          # 差 PSA 正面門檻這麼多點以內算「只超出一點」：PSA 寫「大約」、沒有給數字；相鄰兩級差 5 點，取一半（推論）
UNSEEN_LOW = 8          # 沒檢查到、也沒有任何跡象的角和邊：範圍只放到 8（PSA 8 容許一到兩個角極輕微的磨損；推論，和滿版卡的角同一條）
UNMEASURED_LOW = 9      # 正面置中沒量到：量得到的 46 次正面最偏 58.8/41.2（31 次在 55 以內、15 次在 60 以內），沒有一次到 8
MANY_UNSEEN = 4         # 兩面共 8 個角，一半以上沒檢查到：信心只到「低」


def _cen_near(faces, judged, psa, rules):
    """置中最高 N 分、但正面只超出 N+1 的門檻一點點（CEN_NEAR）→ 一句話；不是回傳 None。"""
    g = _num(psa["grade"]) + 1
    row = next((r for r in rules["companies"]["PSA"]["grades"] if r["grade"] == str(g)), None)
    if not row or g < CEN_APPROX_DOWN_TO or g > 10:
        return None
    cs = {f: used(faces[f]) for f in judged if cap_axes(used(faces[f]))}
    over = {f: cap_reading(c)["worst"] - row[f] for f, c in cs.items()}
    if over.get("back", 0) > 0 or not 0 < over.get("front", 0) <= CEN_NEAR:
        return None
    return "PSA %d 說的是「大約」%d/%d，正面%s，只超出一點" % (g, row["front"], 100 - row["front"], _worst_pair(cs["front"]))


def _edges_unseen(faces_of):
    """[(面, [每一次掃描的那一面])] → 每一次都沒檢查到的邊 [(面, 邊)]。滿版卡的邊（foil）看過了，另外講。"""
    miss = lambda d: {u["where"] for u in _unchecked_of(d) if u["why"] != "foil"}
    return [(f, w) for f, ds in faces_of for w in SIDES if all(w in miss(d) for d in ds)]


def best_estimate(faces, judged, psa, sure, open_, soft, n_dots, unseen_at, foil=(), prints=(), n_scans=1, rules=None, worst=None):
    """最可能的 PSA 分數 → {"grade", "low", "high", "confidence": 高|中|低, "at_most", "text", "range_text", "why", "checked", "unchecked", "calibrated": False}；
    有一面沒找到、照片沒過，或置中兩面都沒量到：None。
      grade  量到的置中、確定的傷（sure），和照片、掃光影片都看得到的疑似（open_、soft 裡有 sweep_seen 的，damage.SWEEP_SURE：兩種證據對得上，先照是真的算），照 PSA 的文字取低的。
      low    疑似的（open_、soft = 太淡的角和分不出來的）全部是真的、沒檢查到的壓痕也有一處時的分數；再和置中的誤差、沒檢查到的角和邊、小點（n_dots）擦不掉、
             這一次的「最低」（worst = predicted 的）取最低的。只掃一次：至少比 grade 低一分。
      high   只算確定的：置中的誤差和 _cen_near；確定的傷都比「確認過的清楚磨白」還短（yaml 的 minor.clear_mm）時高一分，最高 9。
      at_most 有一面的置中沒量到、分數又是範圍最高的那一頭：只是上限，字寫「最多 N」。
    unseen_at = [(面, 角或邊)] 沒檢查到的；foil = [(面, 角或邊)] 滿版卡看過、但淡的磨白可能看漏的；n_dots 含收起來、多半是燈光或亮粉的（damage.LIKELY）。"""
    if len(judged) < len(FACES) or not psa or any(faces[f].get("in_slab") for f in judged):
        return None
    cond, rules = _condition_rules(), rules or rules_mod.load()
    caps_ = lambda marks: (lambda c: (c["cap"] or (9 if marks else 10), c.get("cap_low") or c["cap"] or (_num(cond["floor"]) if marks else 10)))(psa_condition(marks, cond))
    cen, cen_low, best = (_num(psa[k]) for k in ("grade", "worst_case", "best_case"))
    cap, cap_low = caps_(list(sure))
    pr = print_rule(prints)
    if pr:
        (cap, cap_low), _ = _with_print(pr, (cap, cap_low), (cen, cen_low, best), (min(best, cap), min(cen_low, cap_low)))
    both = [(f, c) for f, c in list(open_) + list(soft) if c.get("sweep_seen")]
    grade = min(cen, cap, caps_(list(sure) + both)[0]) if both else min(cen, cap)
    why = (["置中最多到 PSA %d" % cen] if cen < 10 else []) + (["確定的傷有 %d 處：照 PSA 的文字最多 %d" % (len(sites(sure)), cap)] if sure else []) + (
        [pr["text"]] if pr and pr["high"] < 10 else []) + (
        ["%d 處疑似的照片和掃光影片都看得到（%s）：先照是真的算" % (len(sites(both)), "、".join(dict.fromkeys(ZH[f] + str(c.get("where_zh") or "") for f, c in both)))] if both else [])
    near = _cen_near(faces, judged, psa, rules)
    small = [_site_length(s) for s in sites(sure)]
    clear = float((cond.get("minor") or {}).get("clear_mm") or 0)
    short = bool(sure) and not pr and cap < 9 and all(L is not None and L < clear for L in small) and all(
        _condition_kind(c) in ("corner_wear", "edge_wear") for _, c in sure)
    top = max(min(cen, cap), min(max(best, cen + 1 if near else 0), cap + 1 if short else cap))
    if near:
        why.append(near)
    if short:
        why.append("確定的傷都不到 %.2f mm，比確認過的明顯磨白小，可能只算輕的" % clear)
    blurred = [f for f in judged if faces[f].get("damage_checked") is False]
    dents = no_dent_check(faces, judged)
    no_cen = [f for f in judged if not measured(used(faces[f]))]
    corners, edges = ([u for u in dict.fromkeys(unseen_at) if u[1] in group] for group in (CORNERS, SIDES))
    photo = [f for f in judged if (faces[f].get("quality") or {}).get("confidence") == "低"]
    maybe = list(sure) + list(open_) + list(soft) + [(f, {"class": "damage", "zone": "border", "kind": "pressure mark / line", "where": "top"}) for f in dents]
    lows = [grade, cen_low, cap_low, caps_(maybe)[1], 10 if worst is None else worst]
    lows += [UNSEEN_LOW] * bool(corners or edges or foil or blurred or photo) + [9] * bool(n_dots) + [UNMEASURED_LOW] * ("front" in no_cen) + [grade - 1] * (n_scans < 2)
    low = max(min(lows), _num(cond["floor"]))
    unchecked_ = (["%s照片糊了，傷痕沒有檢查" % "、".join(ZH[f] for f in blurred)] if blurred else []) + (
        ["%s的照片可信度低，小傷可能看漏" % "、".join(ZH[f] for f in photo if f not in blurred)] if set(photo) - set(blurred) else []) + (
        ["%s的置中沒有量到" % "、".join(ZH[f] for f in no_cen)] if no_cen else []) + (
        ["%d 個角沒看清楚（%s）" % (len(corners), "、".join(ZH[f] + ZH[w] for f, w in corners))] if corners else []) + (
        ["%d 條邊沒看清楚（%s）" % (len(edges), "、".join(ZH[f] + ZH[w] for f, w in edges))] if edges else []) + (
        ["%s滿版的邊和角看過了，很淡的磨白可能看漏" % "、".join(ZH[f] for f in dict.fromkeys(f for f, _ in foil))] if foil else []) + (
        ["%s的壓痕沒有全部檢查" % "、".join(ZH[f] for f in dents)] if dents else [])
    loose = len(open_) + len(soft)
    if loose:
        why.append("%d 處疑似的還沒確認" % loose)
    if n_dots:
        why.append("%d 個小點或很淡的痕跡分不出是什麼" % n_dots)
    if n_scans < 2:
        why.append("只掃了一次")
    checked = ["%s的置中" % "、".join(ZH[f] for f in judged if f not in no_cen)] if len(no_cen) < len(judged) else []
    if not blurred:
        checked += ["8 個角看了 %d 個" % (8 - len(corners))] + (["%s的壓痕" % "、".join(ZH[f] for f in judged if f not in dents)] if len(dents) < len(judged) else [])
    level = ("低" if blurred or photo or "front" in no_cen or len(corners) >= MANY_UNSEEN or top - low >= 3 else
             "高" if n_scans > 1 and not unchecked_ and not loose and not n_dots and top - low <= 1 else "中")
    at_most = bool(no_cen) and grade == top
    edge = "%d%s" % (low, " 以下" if low == _num(cond["floor"]) else "")
    range_text = edge if low == top else "%s–%d" % (edge, top)
    return {"grade": grade, "low": low, "high": top, "confidence": level, "range_text": range_text, "at_most": at_most,
            "text": "預估 PSA %s%d（信心%s，範圍 %s）" % ("最多 " if at_most else "", grade, level, range_text), "why": why, "checked": checked, "unchecked": unchecked_, "calibrated": False}


_FLOOR_LINES = ("疑似的也算進去，最低", "沒有單一的分數，只給範圍", "範圍的下限", "「最低」再低一分", "確定的問題合起來，最低")


def _no_floor(line):
    """有角沒判到、只說最多幾分時（ceiling）：依據裡講下限、最低幾分的句子拿掉，混在別的句子裡的那一段改成不講（第 7e 輪 P-3）。"""
    if line.startswith(_FLOOR_LINES):
        return None
    line = re.sub(r"、最低 \d+", "", line)                                  # 印刷瑕疵「最高 9、最低 8」
    line = line.replace("，所以下限放到最低", "").replace("，也不算進「最低」", "")
    return re.sub(r"：不算確定的證據，但章的下限把它算(?:成磨白的角|進去)（下限 \d+），上限不變", "：不算確定的證據，上限不變", line)


def _centering_over(faces, judged, lim):
    cen = {f: used(faces[f]) for f in judged}
    return ["%s%s，PSA 10 要 %d/%d 以內" % (ZH[f], _worst_pair(c), lim[f], 100 - lim[f])
            for f, c in cen.items() if cap_axes(c) and cap_reading(c)["worst"] > lim[f]]


def verdict(result, rules=None):
    """回傳舊版的 {"code", "headline", "reason", "blockers", "weak", "stains", "notes", "psa_centering_cap", "confidence", "borderline"}，
    再加上：
      state        "no10"（有確定的證據：上不了 PSA 10）、"check"（可能擋，但證據不夠確定）、"clear"（都檢查了，沒找到）、"insufficient"（照片不足）
      state_text   蓋章的短字：上不了 PSA 10／要先確認／看不到阻礙／照片不足
      reasons      最重要的在前、最多 4 個：{"kind": centering|damage|stain|unchecked, "text", "face", "ids"}
      note_items   和 notes 同樣的句子，每句附 kind：unchecked|photo|todo|other
      psa_condition  {"cap", "basis", "calibrated": False}：照 PSA 公布的卡況描述，確定的問題最多容許到幾分
      psa_limits   {"front": 55, "back": 75}：PSA 10 的置中門檻（寬邊佔比 %）
      predicted    {"low", "high", "grade", "text", "worst", "worst_text", "unsupported_text", "basis", "calibrated": False}：預測的 PSA 分數（見 predicted()）
      estimate     {"grade", "low", "high", "confidence", "text", "range_text", "why", "checked", "unchecked"}：最可能的一個分數（第 23 輪，
                   見 best_estimate）；兩面都找到、置中有量到就一定有，沒有是 None。有它的時候 state 不會是 insufficient
      explained    [{"face", "id", "why"}]：程式自己就說不是傷的記號（damage.NOT_TEXT），不算傷、不算污漬、不進任何範圍
      decisive     [{"face", "id", "why": "corner" | "nick" | "confirmed"}]：確定的證據（_decisive）。頁面用它分「磨白」和「疑似磨白」，和標題同一個來源
      sites        {"decisive", "open", "total"}：傷痕有幾處（一個角算一處，和標題同一個單位；blockers 是候選數，同一個角可能有兩個候選）
    一面有 2 個角以上沒看清楚（或整面照片糊了）時，標題或第一個原因就要講（unseen()）；有一面照片糊了又沒有確定的證據時是「照片不足」。
    「上不了」只給確定的證據（_decisive），或置中超出門檻而且超出的量大於量測誤差。標題先講最強的原因，置中放在後面。
    """
    rules = rules or rules_mod.load()
    asks = corner_asks(result)
    result = with_owner(result)                         # 你自己判的角（第 7d 輪）：有白邊 = 你確認的角磨白，沒有 = 這個角算檢查過
    v = _verdict_text(result, rules)
    faces, labels = result.get("faces", {}), result.get("labels", {})
    judged = [f for f in FACES if faces.get(f, {}).get("ok")]
    lim = _psa10_limits(rules)
    cands = {(f, c["id"]): c for f in judged for c in faces[f].get("candidates", [])}
    sure = []
    for f in judged:
        for c in faces[f].get("candidates", []):
            lab = label_of(labels, f, c)
            why = None if lab in ("not", "faint", "print") else _decisive(c, lab)
            if why:
                sure.append((f, owner_kind(c, lab), why))
    picked = {(f, c["id"]) for f, c, _ in sure}
    # 第 12 輪 R12-1：你按了「看不出來」、照片上卻量得很清楚的（照沒標算）：頁面在那一個候選旁邊講這一句
    faint_kept = [{"face": f, "id": c["id"], "text": FAINT_KEPT_TEXT} for f in judged for c in faces[f].get("candidates", [])
                  if faint_overruled(c, ((labels or {}).get(f) or {}).get(c.get("id")))]
    owner_kinds = [{"face": f, "id": c["id"], "kind_zh": c["kind_zh"], "text": c["owner_kind_text"]} for f, c, _ in sure if c.get("owner_kind_text")]   # 第 13b 輪 Q-035：頁面在那一個候選旁邊講
    sure_alone = [{"face": f, "id": c["id"]} for f in judged for c in faces[f].get("candidates", []) if _decisive(c, None)]   # 按「看不出來」也照樣算的
    marked = [(f, c) for f in judged for c in faces[f].get("candidates", [])
              if label_of(labels, f, c) == "print" and c.get("class") != "slab_ref"]
    prints = [max(site, key=lambda fc: fc[1].get("score", 0.0)) for site in sites(marked)]   # 一處一筆（和整張卡一樣數地方，不數候選）
    pr = print_rule(prints)

    first, later = [], []
    for f in FACES:
        cs = [c for g, c, why in sure if g == f and why == "corner"]
        names = [n for n in CORNERS if any(c.get("where") == n for c in cs)]
        best = [max((c for c in cs if c.get("where") == n), key=lambda c: c["score"]) for n in names]   # 一個角一個記號（同一個角的兩個候選不重複帶）
        if cs:
            first.append({"kind": "damage", "face": f, "ids": [c["id"] for c in best],
                          "text": "%s%s有磨白（照片上看得很清楚）" % (ZH[f], "四個角都" if len(names) == 4 else "、".join(ZH[n] for n in names))})
    for f in FACES:                                     # 切邊上的小缺口：一面一句，連誠實的那一句（灰塵看起來也一樣）一起講
        ns = sorted((c for g, c, why in sure if g == f and why == "nick"), key=lambda c: -c["score"])
        if ns:
            where = "、".join(dict.fromkeys(ZH.get(c.get("where"), c.get("where_zh", "")) for c in ns))
            size = "（約 %.1f mm" % _length(ns[0]) if len(ns) == 1 and _length(ns[0]) else "（"
            first.append({"kind": "damage", "face": f, "ids": [c["id"] for c in ns],
                          "text": "%s%s的切邊有%s小缺口%s；切邊上的灰塵看起來也一樣，把灰塵吹掉再拍一次就能確定）" % (
                              ZH[f], where, "一個" if len(ns) == 1 else " %d 個" % len(ns), size)})
    mine = [(f, c) for f, c, why in sure if why == "confirmed"]
    if mine:
        fs = {f for f, _ in mine}
        first.append({"kind": "stain" if all(c.get("class") in ("stain", "unsure") for _, c in mine) else "damage",
                      "face": fs.pop() if len(fs) == 1 else None, "ids": [c["id"] for _, c in mine],
                      "text": "你確認是傷的 %d 處：%s" % (len(mine), "；".join(_describe(f, c) for f, c in mine[:2]) + ("等" if len(mine) > 2 else "")) + (
                          "（本來像影子或反光的，照原本量到的種類計算）" if owner_kinds else "")})
    cap = result.get("caps")
    psa = cap["companies"]["PSA"] if cap else None
    over = _centering_over(faces, judged, lim)
    if psa and psa["grade"] != "10" and psa["best_case"] != "10":
        first.append({"kind": "centering", "face": None, "ids": [],
                      "text": "置中最高只到 PSA %s（%s），超出的量比量測誤差大" % (psa["grade"], "；".join(over))})
    # 第 14 輪：有一面的置中還沒有確定：放在門檻那一句前面，門檻那一句只講算進去的方向（有印刷框的卡在下面 no_cen 講）
    later += [{"kind": "unchecked", "face": f, "ids": [], "text": unsettled_short(f, used(faces[f]))} for f in judged
              if is_full_art(faces[f]) and unsettled_short(f, used(faces[f]))]
    if psa and psa["borderline"] and not (psa["grade"] != "10" and psa["best_case"] != "10"):
        part = [f for f in judged if unsettled_short(f, used(faces[f])) and cap_axes(used(faces[f]))]
        what = "、".join(ZH[f] + ("、".join(AXIS_ZH[ax] for ax in cap_axes(used(faces[f]))) if f in part else "") for f in judged if cap_axes(used(faces[f])))
        lead = "置中" if len(judged) == sum(measured(used(faces[f])) for f in judged) else "量到的置中（只有%s）" % what
        later.append({"kind": "centering", "face": None, "ids": [],
                      "text": ("置中剛好在 PSA 10 的門檻邊緣，量測誤差內分不出 %s 還是 10（%s）" % (psa["grade"], "；".join(over)))
                      if psa["grade"] != "10" else "%s在 PSA 10 的範圍內，但剛好在門檻邊緣（最差的情況 PSA %s）" % (lead, psa["worst_case"])})
    # 第 13 輪修復 L10：同一個角已經有確定的磨白：分不出來的那一塊不另外算一處疑似（整張卡那一頁也是一處）
    has = {(f, c.get("where")) for f, c, _ in sure if _rim_corner(c)}
    open_ = [b for b in v["blockers"] if (b["face"], b["id"]) not in picked and not (
        undecided(cands[(b["face"], b["id"])]) and _rim_corner(cands[(b["face"], b["id"])]) and (b["face"], cands[(b["face"], b["id"])]["where"]) in has)]
    if open_:
        groups = {}                                     # 同一面、同一個角或同一邊、同一種的放在一起講（分數高的那一組先講）
        for x in open_:
            c = cands[(x["face"], x["id"])]
            w = "surface" if c.get("zone") == "surface" else c.get("where")
            groups.setdefault((x["face"], w, c.get("kind_zh"), undecided_why(c) if undecided(c) else None), []).append(c)
        parts = ["%s%s的%s%s%s" % (ZH[f], ZH[w] if w in ZH else "卡面", " %d 處" % len(cs) if len(cs) > 1 else "", k,
                                   "（%s）" % why if why else "（只有掃光影片看到）" if all(_sources(c) == ["sweep"] for c in cs) else "")
                 for (f, w, k, why), cs in groups.items()]
        fs = {b["face"] for b in open_}
        later.insert(0, {"kind": "damage", "face": fs.pop() if len(fs) == 1 else None, "ids": [b["id"] for b in open_],
                         "text": "還有 %d 處疑似傷痕要你看放大圖確認：%s" % (len(open_), "、".join(parts[:3]) + ("等" if len(parts) > 3 else ""))})
    if v["shade"]:                                      # 第 13 輪 R13-2：卡邊的影子：那一段的壓痕沒有檢查（不叫人清潔、不叫人確認）
        fs = {s["face"] for s in v["shade"]}
        later.append({"kind": "unchecked", "face": fs.pop() if len(fs) == 1 else None, "ids": [s["id"] for s in v["shade"]],
                      "text": shade_text([(s["face"], cands[(s["face"], s["id"])]) for s in v["shade"]])})
    if v["stains"]:
        fs = {s["face"] for s in v["stains"]}
        later.append({"kind": "stain", "face": fs.pop() if len(fs) == 1 else None, "ids": [s["id"] for s in v["stains"]],
                      "text": "%d 處疑似污漬或分不出來的小點：先不算傷，清潔後重拍，還在的才算" % len(v["stains"])})
    if v["weak"]:
        fs = {w["face"] for w in v["weak"]}
        later.append({"kind": "damage", "face": fs.pop() if len(fs) == 1 else None, "ids": [w["id"] for w in v["weak"]],
                      "text": "%d 個很弱的候選（分數不到 %.0f），不算進分數：%s" % (len(v["weak"]), BLOCK_SCORE, WEAK_TODO)})
    print_item = None
    if pr:                                              # 印刷瑕疵：上限到不了 10 時是「上不了」的原因（不是傷）；10 還有機會時只是最後一句說明（info），不改章
        fs = {f for f, _ in prints}
        print_item = {"kind": "print", "face": fs.pop() if len(fs) == 1 else None, "ids": [c["id"] for _, c in marked], "text": pr["text"]}
        if pr["high"] < 10:
            first.append(print_item)
            print_item = None
    skipped = _unchecked_text(faces, judged)
    if skipped and v["code"] != "insufficient":
        later.append({"kind": "unchecked", "face": None, "ids": [], "text": "沒有檢查到：%s" % skipped})
    # 照片不足時原因第一句已經講了置中量不到，不重複（緊接在疑似傷痕後面，不要被擠掉）。
    # 滿版卡（第 5c 輪）：置中量不到、邊和角不能說乾淨，都不是照片的問題：只放在註記裡，不當原因、不當標題的第一句
    no_cen = [f for f in judged if not measured(used(faces[f])) and not is_full_art(faces[f])]
    if no_cen and cap and v["code"] != "insufficient":
        f0 = no_cen[0]
        later.insert(1 if open_ else 0, {"kind": "unchecked", "face": f0, "ids": [], "text": no_frame_text(f0, faces[f0].get("centering"))})
    blurry = [f for f in judged if faces[f].get("damage_checked") is False]
    seen_not = unseen(faces, judged)                    # 很多角沒看清楚、或整面糊了：放在確定的證據後面、其他原因前面
    low = low_photo_reason(faces, judged)
    if low:                                             # 第 7f 輪：有沒有候選都一樣講。隔著評級盒：章至少是「要先確認」，範圍照證據算；
        later.append(low)                               # 沒裝盒子的卡：照片不足（照片看不清楚小傷痕，沒找到東西不能估到 10），重拍就好
    low_raw = bool(low) and not any(faces[f].get("in_slab") for f in judged)

    # 第 13 輪修復 P7：影子的那一句有自己的清單，不接進第一屏那一長串（只有它一個原因時照講）
    long_ = lambda rs: [r for r in rs if not v["shade"] or r["ids"] != [s["id"] for s in v["shade"]]] or rs
    if first:
        state = "no10"
    elif v["code"] == "insufficient" or blurry or low_raw:   # 有一面糊了、整面沒檢查：確認另一面的候選也給不出完整的答案，先重拍
        lead = [{"kind": "unchecked", "face": None, "ids": [], "text": v["reason"]}] if v["code"] == "insufficient" else []
        lead = [r for r in lead if r["text"] not in {u["text"] for u in seen_not}]
        state, later = "insufficient", seen_not + lead + later
        v.update(code="insufficient", headline="照片不足以判斷",
                 reason="；".join(r["text"] for r in long_([r for r in later if r["kind"] == "unchecked"])))
    elif [r for r in later if not r.get("info")] or seen_not:
        state, later = "check", seen_not + later
    elif any((used(faces[f]) or {}).get("axes") for f, _ in foil_zones(faces, judged)):   # 第 14 輪：滿版卡的邊和角看過、但不能說乾淨：
        # 置中兩個方向都算進去了也不能說看不到阻礙（以前的結果沒有 axes，照舊）
        state = "check"
        later = [{"kind": "unchecked", "face": None, "ids": [], "text": foil_text(faces, judged)}] + later
    else:
        state = "clear"
    if first and first[0]["kind"] not in ("centering", "print"):
        v["code"] = "damage"                            # 舊的 code 也跟著最強的原因：確定的傷排在置中前面（讀 code 的舊程式和 CSV 才不會以為是置中）
    if first:
        later = seen_not + later
    dents = no_dent_check(faces, judged)                # 沒有掃光影片：壓痕整面沒檢查。不改變章（單張照片的乾淨卡照舊是「看不到阻礙」），但原因裡要看得到
    if state == "clear" and dents:                      # 第 10 輪（Q-002 餘下的、Q-019d）：章照舊，標題不能只說看不到問題：講明壓痕沒有檢查
        v["headline"] = v["headline"].replace("目前看不到擋住 PSA 10 的問題", "照片看得到的地方看不到擋住 PSA 10 的問題；壓痕沒有檢查（%s）" % _dent_short(dents, faces))
    if dents:
        pos = min(len(later), len(seen_not) + (1 if open_ else 0))
        later.insert(pos, {"kind": "unchecked", "face": dents[0] if len(dents) == 1 else None, "ids": [], "text": dent_text(dents, faces)})
    miss = [{"kind": "unchecked", "face": f, "ids": [], "text": missing_text(f)} for f in FACES if f not in faces]
    if miss:                                            # 第 8 輪 Q-002：沒拍的那一面放在確定的證據後面第一個，照片不足時不重複（另一面也沒判時一樣講，審查 R1-5）
        later = miss + [r for r in later if r["text"] not in {m["text"] for m in miss}]
    if print_item:
        later.append(dict(print_item, info=True))
    # 第 8 輪審查 R1-6：沒拍的那一面、沒有掃光影片這兩句一定留在最多 4 個原因裡（確定的傷很多時擠掉的是後面的傷，章和標題照舊）
    # 第 13b 輪：只因為閃膜的那一句不佔位子（重掃也一樣，你沒有事可以做）：照順序排，沒看清楚的角在它前面；標題和註記照樣講
    foil_only = all(sweep_partial(faces[f]) and not _swept_short(faces[f]) for f in dents)
    must = [r for r in first + later if r in miss or (dents and not foil_only and r["text"] == dent_text(dents, faces))]
    rest = [r for r in first + later if r not in must][:max(0, MAX_REASONS - len(must))]
    reasons = [r for r in first + later if r in must or r in rest][:MAX_REASONS]
    corners_unseen = [(f, u["where"]) for f in judged for u in _unchecked_of(faces[f]) if u["where"] in CORNERS and u["why"] != "foil"]
    unsupported = foil_zones(faces, judged)             # 滿版閃卡的邊和角：程式還不支援
    sure_corners = {_physical(f, c.get("where")) for f, c, _ in sure if c.get("zone") == "corner" and c.get("where") in CORNERS}
    weak_corners = []                                   # 有磨白的跡象、分數不到門檻的角（照片看到的）：依據裡講是哪個角太淡、沒算
    for f in judged:
        for c in faces[f].get("candidates", []):
            if (c.get("class") == "damage" and c.get("zone") == "corner" and c.get("kind") == "whitening" and "photo" in _sources(c)
                    and c["score"] < BLOCK_SCORE and c.get("where") in CORNERS and label_of(labels, f, c) not in ("not", "faint")
                    and _physical(f, c["where"]) not in sure_corners and all(_physical(f, c["where"]) != _physical(g, w["where"]) for g, w in weak_corners)):
                weak_corners.append((f, c))
    in_slab = any(faces[f].get("in_slab") for f in judged)
    again = {(f, i) for f, ids in (result.get("card_seen") or {}).items() for i in ids or []}   # 收起來的小點裡，這張卡別次掃描也看到的
    corners_open = [] if in_slab else [(f, u["where"]) for f in judged for u in _unchecked_of(faces[f])   # 沒判到、你也還沒按的角：分數只是上限
                                       if u["where"] in CORNERS and u["why"] in OWNER_WHYS and _physical(f, u["where"]) not in sure_corners]
    pred = predicted(faces, judged, psa, [(f, c) for f, c, _ in sure], [(b["face"], cands[(b["face"], b["id"])]) for b in open_],
                     corners_unseen, len(v["stains"]), len(v["weak"]), state=state, why_insufficient=v["reason"],
                     weak_corners=weak_corners, unsupported=unsupported, prints=prints, n_dust=len(v["dust"]), corners_open=corners_open,
                     n_dust_again=sum((d["face"], d["id"]) in again for d in v["dust"]),
                     undecided_marks=[(b["face"], cands[(b["face"], b["id"])]) for b in open_ if undecided(cands[(b["face"], b["id"])])])
    if pr and pred.get("print_text"):                   # 印刷瑕疵那一句照最後的範圍寫（_with_print）：原因、註記、print 都用同一句
        for r in reasons:
            if r["kind"] == "print":
                r["text"] = pred["print_text"]
        v["notes"] = [pred["print_text"] if n == pr["text"] else n for n in v["notes"]]
        v["note_items"] = [dict(i, text=pred["print_text"]) if i["text"] == pr["text"] else i for i in v["note_items"]]
        pr = dict(pr, text=pred["print_text"])
    soft = weak_corners + [(s["face"], cands[(s["face"], s["id"])]) for s in v["stains"]
                           if cands[(s["face"], s["id"])].get("doubtful") and s["score"] >= BLOCK_SCORE]
    v["estimate"] = None if result.get("slab") else best_estimate(
        faces, judged, psa, [(f, c) for f, c, _ in sure], [(b["face"], cands[(b["face"], b["id"])]) for b in open_], soft,
        len(v["stains"]) + len(v["weak"]) + sum(i["why"] in LIKELY for i in v["explained"]), corners_unseen + _edges_unseen([(f, [faces[f]]) for f in judged]),
        unsupported, prints, 1, rules, pred["worst"])
    if v["estimate"] and state == "insufficient":       # 第 23 輪：兩面都找到、置中也量到：沒看完的只讓範圍變寬，不再說照片不足（predicted 照舊）
        state = "check"
    dust = v.pop("dust")                                # 收起來的小白點（第 7e 輪）：給網頁的 {"n", "items": [{"face", "id"}], "text"}，沒有是 None
    v["dust"] = {"n": len(dust), "items": [{"face": d["face"], "id": d["id"]} for d in dust],
                 "text": _dust_text([cands[(d["face"], d["id"])] for d in dust], sum((d["face"], d["id"]) in again for d in dust))} if dust else None
    places = sites([(f, c) for f, c, _ in sure])        # 一處 = 一個實體的地方（和標題「四個角」同一個單位；正反面看到的同一個角算一處）
    v["sites"] = {"decisive": len(places), "open": len(open_), "total": len(places) + len(open_),
                  "faces": {f: sum(any(g == f for g, _ in pl) for pl in places) + sum(b["face"] == f for b in open_)
                            for f in FACES if f in faces}}   # 每一面看得到的處數（分頁上的數字）
    v.update(state=state, state_text=STATE_TEXT[state], reasons=reasons, psa_limits=lim,
             decisive=[{"face": f, "id": c["id"], "why": why} for f, c, why in sure],
             psa_condition=psa_condition([(f, c) for f, c, _ in sure], unchecked=corners_unseen,
                                         why="隔著評級盒看不清楚，是盒子的關係" if any(faces[f].get("in_slab") for f in judged) else
                                         {(f, u["where"]): _unseen_short(faces[f], u["why"]) for f in judged for u in _unchecked_of(faces[f])}),
             predicted=pred, dent_scope_text=dent_scope_text([_scope_part(f, faces[f]) for f in judged if faces[f].get("damage_checked") is not False]),
             print={k: pr[k] for k in ("n", "high", "low", "text")} if pr else None,
             corner_asks=asks, unchecked={f: _unchecked_of(faces[f]) for f in judged}, faint_kept=faint_kept, sure_alone=sure_alone,
             owner_kinds=owner_kinds)
    if state in ("no10", "check"):
        only = "（只看%s）" % ZH[judged[0]] if len(judged) == 1 else ""
        # 標題講要確認什麼；沒拍的那一面在原因裡第一個（第 8 輪最終檢查：只拍一面又有疑似時，標題不要只剩「還沒拍」）
        lead = (first[:1] + seen_not[:1] if seen_not else first[:2]) if first else ([r for r in later if r not in miss] or later)[:1]
        v["headline"] = STATE_TEXT[state] + only + "：" + "；".join(r["text"] for r in lead) + (
            "；另有 %d 處疑似傷痕要確認" % len(open_) if first and open_ else "")
        said = [r for r in first + later if r["kind"] != "print"] or first + later     # 印刷瑕疵那一句有自己的一行（verdict.print），不重複
        v["reason"] = "；".join(r["text"] for r in long_(said)) + "。" + (
            _closing(faces, judged, labels) if open_ or v["weak"] or any(r["kind"] == "unchecked" and r.get("corners") for r in seen_not) else "")
        if state == "check" and v["estimate"]:          # 第 23 輪：答案放最前面，要不要再看那幾處是自己選的
            v["headline"] = v["estimate"]["text"] + v["headline"][len(STATE_TEXT[state] + only):]
    if result.get("slab"):
        _slab_verdict(v, result, faces, judged, rules)
    return v


def _grade_num(g):
    """10.0 → "10"，8.5 → "8.5"。"""
    return ("%g" % g) if isinstance(g, (int, float)) and not isinstance(g, bool) else None


def tool_text(pred, faces, judged):
    """「本程式隔著盒子估：…」那一行（章下面的小字）：本程式自己的估計（當成沒裝盒子的卡算），推不出來時講一句為什麼。
    隔著盒子看到的點也算進去了（as_raw.counted > 0）時講明：那幾處可能只是塑膠上的灰塵，估計是偏低的那一邊。"""
    if pred.get("low") is not None:
        n = (pred.get("as_raw") or {}).get("counted") or 0
        return "本程式隔著盒子估：%s%s" % (pred["text"], "（隔著盒子看到的 %d 處也當成卡片上的傷算進去了，可能是塑膠上的灰塵）" % n if n else "")
    failed = [f for f in FACES if f in faces and f not in judged]
    missing = [f for f in FACES if f not in faces]
    why = ("%s沒有判" % "、".join(ZH[f] for f in failed) if failed else "%s沒有拍" % "、".join(ZH[f] for f in missing) if missing
           else "照片不足")
    return "本程式隔著盒子估：看不出來（%s）" % why


def _undemote(c):
    """只供參考的候選（scan.demote_slab）換回原本的類別。舊的結果沒有 class_text_was：拿掉說明（判定不讀它）。"""
    if c.get("class") != "slab_ref" or not c.get("class_was"):
        return c
    n = {k: x for k, x in c.items() if k not in ("class_was", "class_text_was", "class_text")}
    n["class"] = c["class_was"]
    if c.get("class_text_was"):
        n["class_text"] = c["class_text_was"]
    return n


def as_raw(result, rules=None):
    """評級盒裡的卡「當成沒裝盒子」再判一次：每個只供參考的候選換回原本的類別（class_was），人按的「是傷／不是」照算。
    合約 B 的 predicted 就是這一次的估計（第 6 輪審查：先把候選全改成只供參考再估，等於「當成沒裝盒子、而且什麼都沒找到」，
    隔著盒子的估計會一律偏高，以後也不能和沒裝盒子的卡放在一起比）。塑膠上的灰塵也會被算成傷，所以這個估計偏低，tool_text 會講明。"""
    faces = {f: dict(d, candidates=[_undemote(c) for c in d.get("candidates") or []]) for f, d in (result.get("faces") or {}).items()}
    return verdict(dict(result, faces=faces, slab=None), rules)


def _slab_verdict(v, result, faces, judged, rules=None):
    """卡片在評級盒裡（result["slab"]）：verdict.slab 寫標籤上讀到的分數；讀到分數時章是「已經鑑定過」（state graded），
    本程式自己的估計（predicted，as_raw()：當成沒裝盒子的卡算，隔著盒子看到的點也算成傷）標 through_slab，只放在章下面的一行小字。
    讀不到分數時（只看得出形狀是評級盒）標題和第一個原因請人自己填分數，不叫人重拍（隔著盒子看到的點重拍也一樣分不出來）。
    另一面照片不合格只是一句註記，不是標題。"""
    sl = result["slab"]
    raw = as_raw(result, rules)
    refs = v.get("slab_refs") or []
    rs = raw.get("sites") or {}
    pred = dict(raw["predicted"], through_slab=True,
                as_raw={"state": raw.get("state"), "decisive": rs.get("decisive", 0), "open": rs.get("open", 0),
                        "n_slab_ref": len(refs), "counted": rs.get("decisive", 0)})
    v["predicted"] = pred
    tool = tool_text(pred, faces, judged)
    ref_reason = [{"kind": "slab_ref", "face": None, "ids": [r["id"] for r in refs],
                   "text": "%d 處%s" % (len(refs), SLAB_REF_TEXT)}] if refs else []
    failed = [{"kind": "unchecked", "face": f, "ids": [], "text": "%s沒有判：%s" % (ZH[f], _err(faces[f]) or "照片不合格")}
              for f in FACES if f in faces and f not in judged]
    g = _grade_num(sl.get("grade"))
    if g is None:
        ask = "卡片在評級盒裡，但標籤上的分數讀不出來：知道分數的話請自己填上（之後拿來對照本程式的估計）"
        v["slab"] = {"source": "geometry", "tool_text": tool, "text": ask}
        cen = [r for r in v.get("reasons") or [] if r["kind"] == "centering"]   # 置中照樣量（誤差放寬）；其他原因多半是「要重拍」，隔著盒子重拍也一樣
        reasons = [{"kind": "slab", "face": None, "ids": [], "text": ask}, {"kind": "slab", "face": None, "ids": [], "text": tool}] + ref_reason + failed + cen
        v.update(reasons=reasons[:MAX_REASONS], headline="卡片在評級盒裡：標籤上的分數讀不出來，請自己填上",
                 reason="；".join(r["text"] for r in reasons) + "。")
        return
    who = sl.get("grader") or ""
    label = "%s%s" % (who + " " if who else "", sl.get("grade_text") or g)
    text = "評級盒標籤上讀到：%s%s%s" % (label, "，證書 %s" % sl["cert"] if sl.get("cert") else "",
                                    "" if who else "（評級公司的字沒讀出來）")
    v["slab"] = {"text": text, "grader": sl.get("grader"), "grade": sl.get("grade"), "grade_text": sl.get("grade_text"),
                 "cert": sl.get("cert"), "source": "label", "tool_text": tool}
    # 標籤上的分數讀到了：不叫人重拍（第 6b 輪）。沒有判的那一面只說沒判、為什麼；近拍是可以選的，只為了讓本程式自己估一個分數來對照標籤
    bad = [f for f in FACES if f in faces and f not in judged]
    short = {f: short_cause(faces[f]) for f in bad}
    failed = [{"kind": "unchecked", "face": f, "ids": [], "text": "%s沒有判：%s" % (ZH[f], short[f])} for f in bad]
    if failed:
        failed[-1]["text"] += "。" + graded_offer(bad)
    subs = [(_err(faces[f]), short[f]) for f in bad if _err(faces[f])]
    reasons = [{"kind": "slab", "face": None, "ids": [], "text": text}, {"kind": "slab", "face": None, "ids": [], "text": tool}] + ref_reason + failed
    v["notes"] = [_calm(t, subs) for t in v.get("notes") or []]
    v["note_items"] = [dict(n, text=_calm(n.get("text") or "", subs)) for n in v.get("note_items") or []]
    v["predicted"] = dict(pred, basis=["標籤上的分數已經讀到了：下面是本程式自己的估計，只拿來和標籤對照"]
                          + [_calm(b, subs) for b in pred.get("basis") or []])
    v.update(state="graded", state_text=STATE_TEXT["graded"], reasons=reasons[:MAX_REASONS],
             headline="已經鑑定過：%s %s（標籤上讀到的）" % (who or "評級", g) if who else "已經鑑定過：%s 分（標籤上讀到的）" % g,
             reason="；".join(r["text"] for r in reasons) + "。")


def _err(d):
    """這一面原本的錯誤說明（讀到標籤的評級盒，error 會被 graded_faces 改短，原本的留在 error_raw）。"""
    return d.get("error_raw") or d.get("error")


def _head(t):
    """「解析度不夠（20 px/mm）：卡片在評級盒裡…拍近一點…」→「解析度不夠（20 px/mm）」：取括號外第一個「：」前面（原因，不要後面的建議）。"""
    depth = 0
    for i, ch in enumerate(t):
        if ch in "（(":
            depth += 1
        elif ch in "）)":
            depth = max(0, depth - 1)
        elif ch == "：" and depth == 0:
            return t[:i]
    return t


def short_cause(d):
    """沒有判的那一面為什麼沒判，短的一句（品質模組的 fail 每一條只取原因；沒有就用錯誤說明）。品質模組自己的字不改。"""
    fails = [x for x in ((d.get("quality") or {}).get("fail") or []) if isinstance(x, str) and x]
    if fails:
        return "；".join(_head(x) for x in fails)
    err = _err(d) or "照片不合格"
    return _head(err[len("照片不合格："):] if err.startswith("照片不合格：") else err)


def graded_offer(bad):
    """讀到標籤時，沒有判的那一面的建議：可以選的近拍，只為了讓本程式自己估一個分數和標籤對照。"""
    return ("不影響標籤上的分數；想讓本程式自己估一個分數來和標籤對照，可以再拍一張近一點的%s（讓卡片、不是整個盒子，佔滿畫面），不拍也可以"
            % "、".join(ZH[f] for f in bad))


_RESHOOT = re.compile(r"[，、；：]?(?:或|要|先照原因|換個角度|清潔後)*重拍(?:一張|再判)?(?:（[^）]*）)?")


def _calm(text, subs=()):
    """讀到標籤時給人看的字：沒判那一面的長錯誤說明換成短的原因，「要重拍」「換個角度重拍」這種要求拿掉（說沒看到什麼的部分留著）。"""
    for a, b in subs:
        text = text.replace(a, b)
    return _RESHOOT.sub("", text.replace("不用重拍", "不用再拍"))


def graded_faces(result):
    """state graded（標籤上的分數讀到了）：沒有判的那一面 error 改成「沒有判：<原因>」、advice 改成可以選的近拍。
    原本的字留在 error_raw、advice_raw（再判一次也一樣），品質模組的 quality.fail 不動；沒有裝盒子的卡不碰。"""
    if (result.get("verdict") or {}).get("state") != "graded":
        return result
    for f, d in (result.get("faces") or {}).items():
        if d and not d.get("ok"):
            d.setdefault("error_raw", d.get("error"))
            d.setdefault("advice_raw", d.get("advice"))
            d["error"], d["advice"] = "沒有判：" + short_cause(d), graded_offer([f])
    return result


# ---------------------------------------------------------------- 校正紀錄（真實分數 vs 本程式的估計）

def _real_grade(result, card):
    """這次掃描的真實分數：評級盒標籤上讀到的優先，再來是卡片上自己填的（card.psa），再來是舊版這一筆填的（result.grade）。沒有回傳 None。"""
    sl = result.get("slab") or {}
    if isinstance(sl.get("grade"), (int, float)):
        return {"grader": sl.get("grader"), "grade": float(sl["grade"]), "source": "label"}
    psa = (card or {}).get("psa") or {}
    if isinstance(psa.get("grade"), (int, float)) and not isinstance(psa.get("grade"), bool):
        return {"grader": psa.get("grader") or "PSA", "grade": float(psa["grade"]), "source": psa.get("source") or "typed"}
    old = result.get("grade") or {}
    try:
        return {"grader": old.get("company") or "PSA", "grade": float(old["psa"]), "source": "typed"} if old.get("psa") not in (None, "") else None
    except (TypeError, ValueError):
        return None


def axes_record(c):
    """第 14 輪：每個方向自己的讀數（含只給人看的），校正紀錄用：{"lr", "tb": {"pct", "sigma", "mm", "source", "use"}}。沒有 axes（以前的結果、手動框）回傳 None。"""
    axes = {} if not c or c.get("manual") else c.get("axes") or {}
    return {ax: {k: r.get(k) for k in ("pct", "sigma", "mm", "source", "use")} for ax, r in axes.items()} or None


def cen_record(c):
    """一面的置中 → 校正紀錄的一筆：整面的比例（兩個方向都算進去才有）、每個方向自己的讀數（axes）。"""
    return {**{k: c.get(k) for k in ("lr", "tb", "left_pct", "top_pct", "lr_sigma", "tb_sigma")}, **({"axes": axes_record(c)} if axes_record(c) else {})}


def tool_range(p):
    """預測分數（verdict.predicted）→ 拿去和實際分數比的 {"low", "high", "worst", "ceiling"}。有角沒判到（ceiling）時只有上限：
    ceiling = 上限那個數字，low、worst 是 None（predicted 的 low 只是「有分數」的記號，不是下限；第 7e 輪 P-3）。"""
    if p.get("ceiling") and p.get("high") is not None:
        return {"low": None, "high": p["high"], "worst": None, "ceiling": p["high"]}
    return {"low": p.get("low"), "high": p.get("high"), "worst": p.get("worst"), "ceiling": None}


def calibration_record(result, card=None):
    """一次掃描 → 一筆校正紀錄（純函式，不讀檔、不寫檔）；沒有真實分數回傳 None。
    {"scan_id", "card_id", "real": {"grader", "grade", "source": "label" | "typed"},
     "tool": {"low", "high", "worst", "ceiling", "state", "decisive", "open"}（見 tool_range）, "centring": {面: {...} 或 None}, "px_per_mm": {面: 數字或 None},
     "through_slab"}。tool 是本程式自己的估計（評級盒裡的卡也是當成沒裝盒子算的：as_raw()）；decisive、open = 確定的、還沒確認的傷痕處數。
    隔著評級盒的紀錄另外有 tool.basis = "as_raw" 和 tool.n_slab_ref（隔著盒子看到、算進估計的點有幾個）：
    塑膠上的灰塵也被算成傷，這種紀錄不能和沒裝盒子的卡混在一起調門檻（第 6 輪審查）。這一輪只記錄，不拿來調任何門檻。"""
    real = _real_grade(result, card)
    if real is None:
        return None
    v = result.get("verdict") or {}
    p, sites_ = v.get("predicted") or {}, v.get("sites") or {}
    ar = p.get("as_raw") if isinstance(p.get("as_raw"), dict) else None
    if ar:                                                      # 隔著盒子：處數也用「當成沒裝盒子」那一次的，和 low／high 同一個來源
        sites_ = {"decisive": ar.get("decisive", 0), "open": ar.get("open", 0)}
    faces = result.get("faces") or {}

    def cen(d):
        c = used(d) if d.get("ok") else None
        return cen_record(c) if measured(c) or axes_record(c) else None
    return {"scan_id": result.get("id"), "card_id": (card or {}).get("id"), "real": real,
            "tool": {**tool_range(p), "text": p.get("text"),
                     "state": v.get("state"), "decisive": sites_.get("decisive", 0), "open": sites_.get("open", 0),
                     **({"basis": "as_raw", "n_slab_ref": ar.get("n_slab_ref", 0), "state_as_raw": ar.get("state")} if ar else {})},
            "centring": {f: cen(faces[f]) for f in FACES if f in faces},
            "px_per_mm": {f: faces[f].get("px_per_mm") for f in FACES if f in faces},
            "through_slab": bool(result.get("slab"))}


def calibration_summary(records):
    """校正紀錄 → 一句白話：「1 筆：PSA 10，本程式隔著盒子估 看不出來」。"""
    recs = [r for r in records if r]
    if not recs:
        return "還沒有任何一筆真實分數可以對照"
    one = lambda r: "%s %s，本程式%s估 %s" % (r["real"].get("grader") or "", _grade_num(r["real"]["grade"]),
                                         "隔著盒子" if r.get("through_slab") else "", r["tool"].get("text") or "看不出來")
    return "%d 筆：%s" % (len(recs), "；".join(one(r).strip() for r in recs[:3]) + ("等" if len(recs) > 3 else ""))


# ---------------------------------------------------------------- 特徵向量

def features(result):
    """一次掃描 → 一列數字（欄位固定，沒有的填 None）。以後卡片送評回來，拿這些數字去對真實的 PSA 分數。"""
    faces, labels, v = result.get("faces", {}), result.get("labels", {}), result.get("verdict") or {}
    card = result.get("card") or {}
    out = {"scan_id": result.get("id"), "created": result.get("created"), "card_name": card.get("name"),
           "card_number": card.get("number"), "verdict_code": v.get("code"), "psa_centering_cap": v.get("psa_centering_cap"),
           "verdict_state": v.get("state"), "psa_condition_cap": (v.get("psa_condition") or {}).get("cap_text"),
           "predicted_grade": (v.get("predicted") or {}).get("grade"), "predicted_low": tool_range(v.get("predicted") or {})["low"],
           "predicted_high": (v.get("predicted") or {}).get("high"), "predicted_worst": tool_range(v.get("predicted") or {})["worst"],
           "predicted_text": (v.get("predicted") or {}).get("text"), "worst_text": (v.get("predicted") or {}).get("worst_text"),
           "predicted_ceiling": int(bool((v.get("predicted") or {}).get("ceiling"))),   # 1 = 有角沒有人判過，分數只是上限（predicted_low、predicted_worst 是空的）
           "n_blockers": len(v.get("blockers", [])), "n_weak": len(v.get("weak", [])), "n_stains": len(v.get("stains", []))}
    for face in FACES:
        d, p = faces.get(face) or {}, face + "_"
        ok = bool(d.get("ok"))
        q, cen, man = (d.get("quality") or {}), (d.get("centering") or {}), (d.get("centering_manual") or {})
        m, zones = q.get("metrics") or {}, d.get("zones") or {}
        cands = [c for c in d.get("candidates", []) if not c.get("reported")] if ok else []   # 下面的個數、分數是程式自己量到的：你補報的另外一欄
        dmg = [c for c in cands if c.get("class") == "damage"]
        only_unl = {c.get("id") for c in unlisted(d)} - {c.get("id") for c in d.get("candidates") or []}
        lab = {k: v for k, v in (labels.get(face) or {}).items() if k not in only_unl}   # repair4：標在沒列出來的記號上的不是這一次的候選，不算這一次的標記
        out[p + "present"] = int(face in faces)
        out[p + "judged"] = int(ok)
        out[p + "quality_level"] = LEVEL.get(q.get("confidence"))
        out[p + "damage_checked"] = (0 if d.get("damage_checked") is False else 1) if ok else None
        for k in ("px_per_mm", "edge_width_mm", "print_edge_mm", "edge_rms_px", "tilt_deg", "margin_mm", "contrast", "clipped"):
            out[p + k] = m.get(k)
        out[p + "bow_max_mm"] = max((abs(b) for b in (d.get("bow_mm") or {}).values()), default=None)
        for k in ("left_pct", "top_pct", "lr", "tb", "lr_sigma", "tb_sigma"):
            out[p + k] = cen.get(k) if measured(cen) else None
        out[p + "centering_level"] = LEVEL.get(cen.get("confidence"))
        for s in SIDES:
            out[p + "border_%s_mm" % s] = (cen.get("sides", {}).get(s) or {}).get("width_mm") if measured(cen) else None
        axes = axes_record(cen) or {}                   # 第 14 輪：一個方向一筆，只給人看的、只有一個方向算進去的也記（上面整面的欄位那時是空的）
        for ax in ("lr", "tb"):
            for k in ("pct", "sigma", "mm", "source", "use"):
                out[p + "axis_%s_%s" % (ax, k)] = (axes.get(ax) or {}).get(k)
        out[p + "manual_left_pct"], out[p + "manual_top_pct"] = man.get("left_pct"), man.get("top_pct")
        for group, names in (("corners", CORNERS), ("edges", SIDES)):
            zone = "corner" if group == "corners" else "edge"
            for n in names:
                st = (zones.get(group) or {}).get(n) or {}
                for k in ("whitened_mm", "whitened_fraction", "area_mm2", "mean_excess"):
                    out[p + "%s_%s_%s" % (zone, n, k)] = st.get(k)
                out[p + "%s_%s_score" % (zone, n)] = max((c["score"] for c in dmg if c.get("zone") == zone and c.get("where") == n),
                                                          default=0.0) if ok else None
        for z in ("corner", "edge", "border", "surface"):
            out[p + "n_damage_" + z] = sum(c.get("zone") == z for c in dmg) if ok else None
        out[p + "n_stain"] = sum(c.get("class") == "stain" for c in cands) if ok else None
        out[p + "n_unsure"] = sum(c.get("class") == "unsure" for c in cands) if ok else None
        out[p + "n_unjudged"] = len(d.get("unjudged", [])) if ok else None
        out[p + "damage_score_max"] = max((c["score"] for c in dmg), default=0.0) if ok else None
        out[p + "damage_score_sum"] = sum(c["score"] for c in dmg) if ok else None
        out[p + "glare_percent"] = d.get("glare_percent")
        out[p + "rough_area_mm2"] = zones.get("rough_area_mm2")
        out[p + "shots"] = d.get("shots")
        sw = (d.get("sweep") or {})
        out[p + "sweep"] = int(bool(sw.get("ok"))) if ok else None
        for k in ("swept_fraction", "checkable_fraction"):
            out[p + "sweep_" + k] = (sw.get("quality") or {}).get(k)
        out[p + "n_label_damage"] = sum(x == "damage" for x in lab.values())
        out[p + "n_label_not"] = sum(x == "not" for x in lab.values())
        out[p + "n_label_faint"] = sum(x == "faint" for x in lab.values())   # 第 10 輪 K-001：你看過、肉眼看不出來的
        mine = sum(bool(c.get("reported")) for c in d.get("candidates") or [])
        if mine:                                        # 第 20 輪 Q-052：你補報的（n_label_damage 也算在內）；沒有補報的不多這一欄
            out[p + "n_reported"] = mine
    return out


# ---------------------------------------------------------------- 一張卡的全部掃描合起來（第 7 輪，合約 G）
#
# 一張卡的分數用它全部的掃描，不是只看最近一次：傷不會自己好。某一次看得很清楚的傷，之後一直算數；
# 只有後來有一次在同一個地方看得一樣清楚或更清楚（那一面的 px/mm 不比較低、那裡沒有反光）而且什麼都沒看到，才降成疑似，並寫出兩次不一致。
# 照片糊了的那一面不算；隔著評級盒拍的和沒裝盒子拍的不混在一起。每一次掃描自己的判定照舊是它自己的。

PERSIST_SCANS = 2       # 同一個位置有幾次獨立的掃描都看到同一種傷（壓痕、刮痕、切邊的白邊）→ 整張卡當成確定的（E4a，量測見 out/build/wf7/evidence/）
                        # 第 7 輪修正（out/build/wf7/repair-pipeline/）：每一次的分數都要到 BLOCK_SCORE（很淡的那次不算一次）；
                        # 照片看到的、而且這張卡任何一次在那裡有反光的不算（反光的那一片是卡片本身的閃粉，光一樣就又會亮：卡主確認 Sylveon 背面右邊中間那片是光）
SHARPER = 1.3           # 只有一次看到的傷，另一次 px/mm 至少高這麼多倍、在同一個地方看過卻沒看到（不管先後）→ 只算疑似。
                        # 量測（out/build/wf7/repair-pipeline/）：Sylveon 正面左上、右上角只有 SYL3（22.5 px/mm）看到，OLD（40.4）看過沒有，放大看是背景漏進輪廓；
                        # 三張卡的其他確定的傷都沒有被這一條改到
SLAB_REPEAT = 2         # 第 7d 輪：隔著評級盒的卡，同一面有兩次以上可以用的掃描時，只列兩次以上在同一個位置看到的記號（只供參考）。
                        # 量測（out/build/wf7d/words/）：Mimikyu 三次掃描，2bb3 的 23 處只有 4 處在 7651 的 1 mm 內也看到、9be7 一處都沒有，
                        # 整張卡的清單卻從 34 長到 51：只看到一次的多半是塑膠上的灰塵、刮痕或反光
SLAB_ONCE_TEXT = "另有 %d 處只有一次掃描看到、別次同一個位置沒有，多半是塑膠上的灰塵或反光，沒有列出來"
SLAB_SAME_MM = 0.7      # 第 7e 輪審查：隔著評級盒「兩次都看到」要中心相距 0.7 mm 內、最長的一邊差不到 SLAB_SIZE 倍（不只是外框碰在一起）。
SLAB_SIZE = 3.0         # 量測（out/build/wf7e/lists/slab_pairs_live.txt）：Mimikyu 留下來的 10 處裡 8 處是 0.11–0.67 mm、大小差 1.0–2.2 倍；
                        # 另外 2 處是外框碰到就算的：左邊框 0.4 mm 的白點和 1.6 mm 外 8.4 mm 長的一片（23 倍）、下面的壓痕和 4.5 mm 外的摺痕（4.4 倍）
PERSIST_KINDS = ("pressure mark / dent", "pressure mark / line", "scratch", "scratch-like line", "crease", "whitening", "edge nick")
_RIM_KINDS = ("whitening", "edge nick")


def _usable_face(d):
    """這一面的傷痕真的有檢查（有判、照片沒糊、而且是完整的管線結果）。手做的舊結果沒有 zones，不拿來合併。"""
    return bool(d and d.get("ok") and d.get("damage_checked") is not False and isinstance(d.get("zones"), dict))


def _in_glare(d, c):
    g = (d.get("zones") or {}).get("glare_grid")
    if not g:
        return False
    try:
        row = g[int(np.clip(c.get("y_mm", 0.0), 0, len(g) - 1))]
        return bool(row[int(np.clip(c.get("x_mm", 0.0), 0, len(row) - 1))])
    except (TypeError, IndexError):
        return False


def _rim_corner(c):
    return c.get("zone") == "corner" and c.get("kind") in _RIM_KINDS and c.get("where") in CORNERS


def _family(c):
    return "damage" if c.get("class") == "damage" else "stain"


def _corner_checked(d, where, owner=False):
    """這一面的這個角這次真的看得到磨白：有判（反光擋住不到一半），不在「沒看清楚」的清單裡（反光、背景、太淡看不出來、閃膜）。
    你自己判的角（with_owner 的 owner_corners）：程式其實沒看清楚，不能拿來說「別次看到的磨白這次沒有」（第 7d 輪）；
    owner = True 時（整張卡列沒看清楚的角）你說「沒有」的算看過。"""
    if not _usable_face(d):
        return False
    mine = (d.get("owner_corners") or {}).get(where)
    if mine:
        return owner and mine == "not"
    st = ((d.get("zones") or {}).get("corners") or {}).get(where) or {}
    return st.get("judged_fraction", 1.0) >= UNCHECKED and not any(u.get("where") == where for u in _unchecked_of(d))


def _sightings(sid, i, r):
    """一次掃描裡每一面看到的每個候選 → [{scan, i, face, c, cat, ppm}]。cat：decisive（_decisive）、suspect（傷痕、分數到 BLOCK_SCORE）、
    weak（傷痕、分數不到）、stain（污漬、分不出來的）、print（你標成印刷瑕疵的）。你按了「不是」的不算。"""
    out = []
    labels = r.get("labels") or {}
    for f in FACES:
        d = (r.get("faces") or {}).get(f)
        if not _usable_face(d):
            continue
        for c in d.get("candidates") or []:
            if c.get("glare"):
                continue
            lab = label_of(labels, f, c)
            if lab in ("not", "faint") or c.get("not_damage") and lab != "damage":   # 第 10 輪 K-001：「看不出來」和「不是」一樣不收（另外列在 faint_sites）；第 23 輪：程式自己說不是傷的也不收
                continue
            why, c = None if lab == "print" else _decisive(c, lab), owner_kind(c, lab)
            cat = ("print" if lab == "print" else "decisive" if why else "stain" if c.get("class") in ("stain", "unsure", "slab_ref") and lab != "damage"
                   else "suspect" if c.get("score", 0.0) >= BLOCK_SCORE else "weak")
            out.append({"scan": sid, "i": i, "face": f, "c": c, "cat": cat, "why": why, "ppm": float(d.get("px_per_mm") or 0.0), "lab": lab,
                        "faint_kept": faint_overruled(c, (labels.get(f) or {}).get(c.get("id")))})   # 第 12 輪 R12-1：按了「看不出來」、照沒標算的
    return out


def _doubt_sightings(sid, i, r):
    """第 7f 輪：一次掃描裡掃光「分不出來」的傷痕候選（sweep 的 _relief_check 判 doubt：只有 every 或只有 glint 不過）→ 當成傷痕的 sightings，
    s["doubt"] = True。兩種：列成「分不出來」的（候選的 relief_check.verdict = doubt）、沒列出來的（quality.rejected 裡 verdict = doubt，
    c["rejected"] = True：不是這一次的候選，頁面上沒有它的圖）。card_merge 只用別次掃描在同一個位置看到記號的那幾筆（見 card_merge）。
    repair2：quality.rejected 裡 lost 的（以前的證據圖的傷痕候選，這次哪裡都沒有）也收，c["lost"] = True：只用在「別次的掃光也看到」那一條。
    第 13 輪修復 O1：像影子的（shade_like）不收：影子不能替別次的傷作證。"""
    out = []
    labels = r.get("labels") or {}
    for f in FACES:
        d = (r.get("faces") or {}).get(f)
        if not _usable_face(d):
            continue
        listed = [c for c in d.get("candidates") or [] if (c.get("relief_check") or {}).get("verdict") == "doubt" and not shade(c) and not c.get("glare")
                  and label_of(labels, f, c) is None]
        near = [c for c in d.get("candidates") or [] if shade(c)]
        listed = [c for c in listed if not shade_like(c, near)]
        gone = [c for c in unlisted(d) if label_of(labels, f, c) is None and not shade_like(c, near)]   # repair4：你按過的（是傷／不是）不是「分不出來」的了（_owner_unlisted、_not_sightings）
        for c in [dict(c, **{"class": "damage"}) for c in listed] + gone:
            out.append({"scan": sid, "i": i, "face": f, "c": c, "cat": "suspect" if c.get("score", 0.0) >= BLOCK_SCORE else "weak",
                        "why": None, "ppm": float(d.get("px_per_mm") or 0.0), "lab": None, "doubt": True})
    return out


def shade_like(c, shades):
    """第 13 輪修復 O1：掃光分不出來的一筆（relief_check 的 every 或 glint 不過，所以沒有寫 shade）其實像影子：自己的 rim、moves 過了 sweep 的界，
    或就在這一面的一段影子（shades）旁邊（8d7e 正面左邊的影子旁邊另有一筆沒列出來的，以前和別次的一道摺痕湊成確定的傷）。"""
    from .sweep import MOVE_MM, RIM_SHARE
    k = c.get("relief_check") or {}
    return (k.get("rim") or 0.0) >= RIM_SHARE or (k.get("moves") or 0.0) > MOVE_MM or any(_near(c, s) for s in shades)


def unlisted(d):
    """一面的掃光沒有列出來的記號（quality.rejected 裡 relief_check.verdict = doubt 的、和 lost 的，有位置的）→ 當成傷痕的候選形狀，
    c["rejected"] = True（不是這一次的候選，頁面上沒有它的圖）。_doubt_sightings、_owner_unlisted、_not_sightings 和 scan._set_label（你可以標它）用同一份。"""
    return [explain(dict(c, **{"class": "damage", "score": float(c.get("strength") or 0.0), "anomaly_strength": float(c.get("strength") or 0.0),
                               "sources": ["sweep"], "rejected": True}))
            for c in ((((d or {}).get("sweep") or {}).get("quality") or {}).get("rejected") or [])
            if ((c.get("relief_check") or {}).get("verdict") == "doubt" or c.get("lost")) and not shade(c) and isinstance(c.get("x_mm"), (int, float))]


def _owner_unlisted(sid, i, r):
    """repair4：一次掃描裡你標過的「沒列出來的記號」（unlisted；整張卡那一頁「好幾次都分不出來」的疑似只有這種記號，你按的標記存在它自己的 id 上）。
    是傷 → 和你按了「是傷」的候選一樣（cat decisive、why confirmed）；印刷瑕疵 → 和你標了印刷瑕疵的候選一樣（label_of：只有掃光看到的壓痕本來就不收）。
    「不是」在 _not_sightings。只給 card_merge 用：這一次自己的判定（verdict）只看它自己的候選，不受影響。"""
    out = []
    labels = r.get("labels") or {}
    for f in FACES:
        d = (r.get("faces") or {}).get(f)
        if not _usable_face(d):
            continue
        for c in unlisted(d):
            lab = label_of(labels, f, c)
            if lab in ("damage", "print"):
                out.append({"scan": sid, "i": i, "face": f, "c": c, "cat": "decisive" if lab == "damage" else "print",
                            "why": "confirmed" if lab == "damage" else None, "ppm": float(d.get("px_per_mm") or 0.0), "lab": lab})
    return out


def _not_sightings(sid, i, r, value="not"):
    """repair3（T-2）：一次掃描裡你按了「不是」的候選（_sightings 不收的那些，反光的一樣不收）→ 和 _sightings 一樣的形狀，class 當成傷痕
    （和 card_merge 的印刷瑕疵那一筆一樣，_same_site 才比得到分不出來的記號）。只用在 card_merge「兩次以上分不出來」那一條：你說過不是傷的地方不列疑似。
    repair4：你按了「不是」的沒列出來的記號（unlisted）也收。第 10 輪 K-001：value = "faint" 收你按了「看不出來」的（用法和「不是」一樣）。
    第 12 輪 R12-1：value = "faint" 時照樣算的那幾筆（faint_overruled）也收，overruled = True（faint_sites 那一列講照樣算進去；判定照 _sightings）。"""
    out = []
    labels = r.get("labels") or {}
    for f in FACES:
        d = (r.get("faces") or {}).get(f)
        if not _usable_face(d):
            continue
        for c in [c for c in d.get("candidates") or [] if not c.get("glare")] + unlisted(d):
            over = value == "faint" and faint_overruled(c, (labels.get(f) or {}).get(c.get("id")))
            if label_of(labels, f, c) == value or over:
                out.append({"scan": sid, "i": i, "face": f, "c": dict(c, **{"class": "damage"}), "cat": value, "why": None,
                            "ppm": float(d.get("px_per_mm") or 0.0), "lab": value, "overruled": over})
    return out


def _same_site(a, b):
    ca, cb = a["c"], b["c"]
    if _rim_corner(ca) or _rim_corner(cb):                 # 角的磨白：同一面的同一個角（正反面的同一個實體角在算處數時才合成一處）
        return _rim_corner(ca) and _rim_corner(cb) and a["face"] == b["face"] and ca["where"] == cb["where"]
    # repair4：你在沒列出來的記號（unlisted，當成傷痕那一類）和別次列出來的「分不出來」（污漬那一類）上都按了「是傷」：是你一起答的同一處，不因為類別分開
    owner = a.get("lab") == b.get("lab") == "damage" and (ca.get("rejected") or cb.get("rejected"))
    if _family(ca) != _family(cb) and not owner:           # 傷痕和污漬不合在一起（污漬看幾次都是污漬）
        return False
    if a["face"] == b["face"]:
        return _near(ca, cb)
    rim = lambda c: c.get("zone") == "edge"                # 另一面只比切邊上的（同一個缺口兩面都看得到）
    return rim(ca) and rim(cb) and _near(ca, _mirrored(cb))


# repair2（第 7f 輪第二次修 R-2）：掃光「分不出來」的記號，句子放在規則旁邊（頁面照這幾句講，不另外存一份）
DOUBT_WHY = "掃光分不出來（反光經過時不是每次都看得到）"
DOUBT_MERGE = ("整張卡合起來時：別次掃描在同一個位置看到傷痕，這一次也算看到一次；"
               "別次掃描的掃光在同一個位置也看到記號（一樣不夠清楚），列成疑似")
DOUBT_AGAIN_SCANS = 2   # 只是「分不出來」的記號，在幾次不同的掃描的掃光裡同一個位置都有，就列成疑似（不升成確定的）
# 第 10 輪 K-001：卡主照以前那一句斜著打光看了兩處，肉眼看不出來。不叫人做做不到的檢查：講量到什麼、可能淡到看不出來、按哪一個
FAINT_ASK = "看得到凹下去就按「是傷」；看過了、看不出來就按「看不出來」"
DOUBT_AGAIN_TEXT = ("%d 次掃描的掃光都在同一個位置量到一點凸起或凹下，但每一次都不夠清楚（反光經過時不是每次都看得到），先列成疑似；"
                    "可能淡到肉眼看不出來：" + FAINT_ASK)
# 掃光的形狀反應（不是顏色）：壓痕、線、刮痕、摺痕，和掃光的「分不出來」的點（sweep.KIND_UNSURE）、沿著印刷框的痕跡（sweep.KIND_FRAME）。
# 這一類不講成污漬、不叫人清潔（repair2：Sylveon 背面 50.2, 30.4 四次掃光都在的一條線，以前寫「污漬看幾次都還是污漬，清潔後重拍」）
RELIEF_KINDS = ("pressure mark / dent", "pressure mark / line", "scratch", "scratch-like line", "crease", "污漬或小凹點，分不出來",
                "沿著印刷框的痕跡：可能只是印刷框的邊被反光照出來，分不出來")
STAIN_SITE_TEXT = "污漬或分不出來的小點：看到 %d 次，污漬看幾次都還是污漬，清潔後重拍"
RELIEF_SITE_TEXT = ("掃光量到這裡有一點凸起或凹下（是形狀，不是顏色），分不出來是凹痕還是表面的小東西：看到 %d 次，沒有一次夠清楚；"
                    "可能淡到肉眼看不出來：" + FAINT_ASK)
MIXED_SITE_TEXT = ("分不出來的小點：看到 %d 次，有平光下的顏色，掃光也量到一點凸起或凹下，沒有一次夠清楚；可能淡到肉眼看不出來："
                   + FAINT_ASK + "；沒凹下去的顏色當成污漬，清潔後重拍，還在就當成傷")


def relief_item(c):
    """掃光看到的形狀反應（不是平光下的顏色）：RELIEF_KINDS 裡、而且掃光有看到的候選。"""
    return "sweep" in _sources(c) and c.get("kind") in RELIEF_KINDS


def _stain_site_text(site, n):
    """污漬那一類的一處：照每一筆是什麼講（全是掃光的形狀 → 不講成污漬；有顏色也有形狀 → 兩種都講；全是顏色 → 照舊）。"""
    rel = [relief_item(s["c"]) for s in site]
    return (RELIEF_SITE_TEXT if all(rel) else MIXED_SITE_TEXT if any(rel) else STAIN_SITE_TEXT) % n


def unlisted_text(q, listed=()):
    """掃光沒有列出來的記號（quality.rejected 裡 verdict = doubt 的、和 lost 的）一句話；沒有回傳 None。scan.py 存進 quality["unlisted_text"]。
    第 13 輪修復 O1：像影子的（shade_like，listed = 這一面列出來的候選）整張卡合起來時不算看到，自己講一句。"""
    rows = [c for c in (q or {}).get("rejected") or [] if ((c.get("relief_check") or {}).get("verdict") == "doubt" or c.get("lost")) and not shade(c)]
    dark = [c for c in rows if shade_like(c, [s for s in listed if shade(s)])]
    n = len(rows) - len(dark)
    return "".join((["另有 %d 個記號%s，沒有列出來；%s。" % (n, DOUBT_WHY, DOUBT_MERGE)] if n else [])
                   + (["另有 %d 個記號像是影子或反光，分不出是不是壓痕，沒有列出來：不算傷，也不算檢查過。" % len(dark)] if dark else [])) or None


def _slab_twin(a, b):
    """隔著評級盒的兩筆（不同次掃描）真的是同一個記號：同一面（切邊上的可以是另一面左右翻過來）、中心相距 SLAB_SAME_MM 內、大小差不到 SLAB_SIZE 倍。"""
    if a["scan"] == b["scan"]:
        return False
    ca, cb = a["c"], b["c"] if a["face"] == b["face"] else _mirrored(b["c"])
    if a["face"] != b["face"] and not (ca.get("zone") == "edge" and b["c"].get("zone") == "edge"):
        return False
    if math.hypot(ca.get("x_mm", 0.0) - cb.get("x_mm", 0.0), ca.get("y_mm", 0.0) - cb.get("y_mm", 0.0)) > SLAB_SAME_MM:
        return False
    sa, sb = print_size(ca), print_size(cb)
    return sa is None or sb is None or max(sa, sb) < SLAB_SIZE * max(min(sa, sb), 1e-6)


def _cluster(sights):
    parent = list(range(len(sights)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for a in range(len(sights)):
        for b in range(a):
            if _same_site(sights[a], sights[b]):
                parent[root(a)] = root(b)
    groups = {}
    for k, s in enumerate(sights):
        groups.setdefault(root(k), []).append(s)
    return list(groups.values())


PRINT_CARRY = 1.5       # 第 7c 輪審查：印刷瑕疵的標記只帶給「看起來是同一個點」的別筆：最長的一邊和分數都不到標的那一筆的 1.5 倍。
                        # 真實的那一點（Sylveon 背面下邊 57.5 mm）：OLD 6.05 分、NEW 4.82 分（差 1.26 倍），大小 0.96 和 0.96 mm，標哪一次都帶得過去


def _veil_twin(a, b):
    """白霧裡的一筆和別次的一筆是同一個記號：_slab_twin（中心 SLAB_SAME_MM 內、大小差不到 SLAB_SIZE 倍），而且是同一種。
    第 7e 輪第三次修 R-2：邊框白霧裡的閃亮顆粒很密，兩次掃描在 0.7 mm 內幾乎都各有一顆亮的；卡上真的記號每一次都看成同一種東西，
    反光的顆粒這次排成一小段線、下次是一個白點。Sylveon 背面右邊 61.9, 30.4（放大看只有閃亮的顆粒）就是 461a 一段 1.4 mm 的「像刮痕的細線」
    和 927c 一個 0.5 mm 的白點湊成的；十次掃描的 20 面、每一種合併（out/build/wf7e/repair3/veiltwins_before.txt），
    白霧裡湊成「同一個記號」的其他配對都是同一種（白點對白點、變色對變色）。"""
    return _slab_twin(a, b) and a["c"].get("kind") == b["c"].get("kind")


def _split_veil(site):
    """一處裡有白霧裡的記錄、也有不在白霧裡的（照片在白霧外看到的、掃光影片看到的）：白霧裡的那幾筆沒有別次的同一個記號（_veil_twin）陪著的，
    只是位置剛好靠近，不拿來當「這裡看到幾次」，另外分處（多半整處都在白霧裡，照白霧的規則收起來）；你標過的不分。
    第 7e 輪第三次修 R-2：c886 掃光影片在 Sylveon 背面左邊 1.0, 11.3 看到的一個點（上一版也列），被 927c、d880 白霧裡的閃亮顆粒連成
    「看到 3 次」的一處，位置和種類也換成 d880 白霧裡的那一筆（1.8, 12.4，放大看只有閃亮的顆粒）。"""
    if any(s["lab"] for s in site):
        return [site]
    lone = [s for s in site if s["c"].get("in_band_veil") and not any(_veil_twin(s, t) for t in site)]
    if not lone or len(lone) == len(site):
        return [site]
    rest = [s for s in site if not any(s is x for x in lone)]
    return _cluster(rest) + _cluster(lone)


def _print_like(s, p):
    """別筆 s 和你標成印刷瑕疵的 p 是同一個點：兩筆自己就在同一處（_same_site，不經過中間的別筆）、同一種，
    大小和分數都沒有大到 PRINT_CARRY 倍。量不到大小的那一邊不比大小。"""
    a, b = s["c"], p["c"]
    if not _same_site(s, p) or a.get("kind") != b.get("kind"):
        return False
    sa, sb = print_size(a), print_size(b)
    if sa is not None and sb is not None and sa >= PRINT_CARRY * sb:
        return False
    return a.get("score", 0.0) < PRINT_CARRY * max(b.get("score", 0.0), 1e-9)


def _split_print(site):
    """一處裡有你標成印刷瑕疵的：只把 _print_like 的別筆留在這一處（印刷瑕疵），其他的另外分處、照它們自己的狀態算
    （第 7c 輪審查：單一連結的分群會把旁邊真的缺口、或經過中間一筆很淡的連過來的缺口一起算成印刷瑕疵，分數反而變高）。"""
    prt = [s for s in site if s["cat"] == "print"]
    if not prt:
        return [site]
    keep = [s for s in site if s["cat"] == "print" or any(_print_like(s, p) for p in prt)]
    rest = [s for s in site if not any(s is k for k in keep)]
    return [keep] + (_cluster(rest) if rest else [])


_KIND_SETS = {"whitening": "rim", "edge nick": "rim", "scratch": "line", "scratch-like line": "line", "crease": "line",
              "pressure mark / dent": "line", "pressure mark / line": "line"}   # 和 scan._KIND_GROUP 同一種分法


def _split_kinds(site):
    """第 28 輪 Q-055：同一個位置、不同次掃描看到兩種傷（切邊磨白旁邊一道刮痕），其中一種是確定的：每一種各自一處，
    不然清單上只剩確定的那一種，另一種不見了（它要是也確定，上限會更低）。beside = 在這裡看到另一種的那幾次：不是「看過、沒有東西」。
    沒有一筆是確定的不分（照舊合起來算看到幾次，分數的規則不變）；掃光分不出來、跟著別次才算的那一筆，和點、污漬、變色這些兩種都不是的，也留在原處；
    角的磨白本來就只和角的磨白一處。"""
    sure = [s for s in site if s["cat"] == "decisive"]
    if not sure:
        return [site]
    kind = lambda s: _KIND_SETS.get(s["c"].get("kind"))
    main, sets = kind(max(sure, key=lambda s: s["c"].get("score", 0.0))), {}
    for s in site:
        sets.setdefault(main if s.get("doubt") or main is None else kind(s) or main, []).append(s)
    if len(sets) < 2:
        return [site]
    return [[dict(s, beside=[(t["scan"], t["c"].get("kind_zh") or KIND_ZH.get(t["c"].get("kind"), "")) for o, ss in sets.items() if o != k for t in ss]) for s in part]
            for k, own in sets.items() for part in _cluster(own)]


def _zone_unchecked(d, c):
    """切邊、角上照片看到的候選：那一邊（那個角）這次在「沒看清楚」的清單裡（反光、背景、看不出淡的磨白、閃膜、評級盒），
    或那一邊這次看不出淡的磨白（need_de 比 FAINT_DE 高；同一邊別的地方量到白邊時 unchecked 不列，但這一處照樣看不出來：SYL3 背面下邊 33.5）。"""
    if c.get("zone") not in ("edge", "corner"):
        return False
    if any(u.get("where") == c.get("where") for u in _unchecked_of(d)) or c.get("where") in (d.get("owner_corners") or {}):
        return True
    st = ((d.get("zones") or {}).get("edges" if c.get("zone") == "edge" else "corners") or {}).get(c.get("where")) or {}
    need = st.get("need_de")
    return isinstance(need, (int, float)) and need > FAINT_DE


def _spot_checked(scan_r, face, site, ref_ppm, sweep_only):
    """另一次掃描在這一處（同一面）看得一樣清楚或更清楚：那一面有判、px/mm 不比 ref_ppm 低、那裡沒有反光；
    切邊和角上照片看到的，那一邊（角）這次不能在「沒看清楚」的清單裡（第 7 輪：太淡看不出來的那一邊不算看過）；只有掃光看到的，要那一次也有掃光。"""
    d = (scan_r.get("faces") or {}).get(face)
    if not _usable_face(d) or float(d.get("px_per_mm") or 0.0) < ref_ppm:
        return False
    c = site[0]["c"]
    if _rim_corner(c):
        return _corner_checked(d, c["where"])
    if sweep_only and any(shade(x) and _near(x, c) for x in d.get("candidates") or []):   # 第 13 輪 R13-2：那一次這裡是卡邊的影子：壓痕沒有檢查
        return False
    if sweep_only and not sweep_used(d):                  # 第 9 輪：格數太少的掃光沒有列任何候選，不算看過
        return False
    if not sweep_only and _zone_unchecked(d, c):
        return False
    return not (_box_in_glare(d, c) if min(c.get("w_mm", 0.0), c.get("h_mm", 0.0)) > SPECK_MM else _in_glare(d, c))


SPECK_MM = 1.2   # 和 damage.SPECK_MM 一樣：比它大的是一片（污漬、變色），不是一個點


def _box_in_glare(d, c):
    """一片大的記號（外框長、寬都超過 SPECK_MM；細線、壓痕照舊看中心）：外框蓋到的格子一半以上判不了，才算那一次沒看清楚。
    第 7e 輪的反光格子問的是「0.3 mm 的白點在這裡看不看得出來」，只查中心那一格，一片 6 × 8 mm 的變色就會因為中心落在一格看不出小點的地方，
    被當成那一次沒看過（927c 背面 11.5, 16.6：461a 看過沒有，舊遮罩外框裡 0% 判不了、新遮罩 49%、中心那一格判不了）。
    「一半」這條線只有這一個量過的例子（49% 算看過），49% 到 100% 之間哪裡該畫線沒有資料。
    _spot_checked 和 _glare_near（收起來時「那一次附近有沒有反光」）都用這個。"""
    g = (d.get("zones") or {}).get("glare_grid")
    if not g:
        return False
    try:
        a = np.asarray(g, bool)
        x0, x1 = (int(np.clip(c["x_mm"] + k * c.get("w_mm", 0.0) / 2, 0, a.shape[1] - 1)) for k in (-1, 1))
        y0, y1 = (int(np.clip(c["y_mm"] + k * c.get("h_mm", 0.0) / 2, 0, a.shape[0] - 1)) for k in (-1, 1))
        return bool(a[y0:y1 + 1, x0:x1 + 1].mean() >= 0.5)
    except (TypeError, IndexError, KeyError, ValueError):
        return False


def _lit_somewhere(s, used_):
    """照片看到的這一筆，這張卡任何一次掃描在同一面的同一格有反光：可能是卡片本身會亮的一片（閃粉），不拿來當「好幾次都看到」。掃光看到的不算（掃光看得穿反光）。"""
    if _sources(s["c"]) == ["sweep"]:
        return False
    return any(_in_glare((r.get("faces") or {}).get(s["face"]) or {}, s["c"]) for _, r in used_)


def _rim_twice(same, used_):
    """第 7c 輪：切邊上的白邊／小缺口，照片在 PERSIST_SCANS 次以上的掃描都在同一個位置看到，至少一次分數到 BLOCK_SCORE
    （其他次是列出來的弱候選，分數 2 以上），每一次都碰到量出來的輪廓（depth_mm 從 0 或外面開始），
    而且這張卡這一面每一次掃描在 FOLD_NEAR_MM 內都沒有反光格 → 當成確定的。
    量測（out/build/wf7c/edge/）：8 次真實掃描、72 種合併組合裡只有 Sylveon 背面右邊 77.3 mm（卡主：大概是傷）符合。
    卡主確認是光的閃粉那片（右邊 39–41 mm）真實資料裡每一種合併都只有一次看到，擋住它的是「要兩次」這一條，不是反光
    （out/build/wf7c/repair-pipeline/：反光這一條在真實資料裡沒有擋過任何一處，只有合成的測試在測）；
    印刷的小白點本來就兩次都到 3（兩次都清楚的規則已經升了）。
    反光（第 7c 輪修正）：每一筆在它自己那一面、自己的位置看，另一面也看左右翻過來的同一點（切邊同一個缺口兩面都看得到），
    結果和掃描的先後、哪一面先看到無關。"""
    if len({s["scan"] for s in same}) < PERSIST_SCANS:
        return False
    for s in same:
        c = s["c"]
        if not (c.get("zone") == "edge" and c.get("kind") in _RIM_KINDS and "photo" in _sources(c)
                and (c.get("depth_mm") or [1.0])[0] <= 0.0):
            return False
    other = {"front": "back", "back": "front"}
    fc = lambda r, f: (r.get("faces") or {}).get(f)
    return not any(_glare_near(fc(r, s["face"]), s["c"]) or _glare_near(fc(r, other[s["face"]]), _mirrored(s["c"]))
                   for _, r in used_ for s in same)


# 第 13b 輪 Q-031：好幾次都在同一個位置看到白色，印刷的白字也一樣每次都在：只有那個位置排除得了印刷時，重複才算數
PRINT_REPEAT_TEXT = "%d 次掃描都在同一個位置看到白色，但%s、又沒有%s可以比對：分不出是印刷還是磨白，先列為疑似"
# 掃光看到形狀的那幾次自己算（夠兩次就照舊升）；只有一次時，別次照片上的白色可能只是印刷，不能拿來湊第二次
PRINT_MIXED_TEXT = "%d 次掃描的掃光在這裡看到凸起或凹下，%d 次的照片只看到白色；%s、又沒有%s可以比對，白色可能是印刷，不能算又看到一次：先列為疑似"
# 第 13b 輪 Q-033：影片短的時候，8d7e 正面左邊的影子有幾段量得到、量到的又剛好很小，照樣列成傷痕（只用後 2/3、後 1/2 的影片：分數 6.39、6.22），
# 兩次湊起來就升成確定的、整張卡最多 7。證據不夠不能證實是傷：壓痕當成沒有檢查的那一面，只有掃光看到的，看到幾次都不升（你按「是傷」照算）。
# 十三次掃描全部的指甲痕都在掃滿的背面（0.986 以上），不受影響
PARTIAL_REPEAT_TEXT = "%d 次掃描的掃光都在同一個位置看到，但這一面的壓痕當成沒有檢查（閃膜太多，或反光只掃過一部分），不夠確定是傷還是影子：先列為疑似"


def _white_mark(c):
    """只有照片看到、比周圍白的一處（白邊、白點、切邊的小缺口、白色的細線）：印刷也長得出來。掃光也看到形狀的、比周圍暗的不是。"""
    return "sweep" not in _sources(c) and (c.get("kind") in _RIM_KINDS or c.get("kind") == "scratch-like line" and (c.get("contrast") or 0.0) > 0)


def _repeats(same, used_):
    """好幾次在同一個位置看到，夠升成確定的（card_merge：兩次都到 BLOCK_SCORE，或 _rim_twice）。"""
    strong = {s["scan"] for s in same if s["cat"] == "suspect"}
    return len(strong) >= PERSIST_SCANS or bool(strong) and _rim_twice(same, used_)


def _print_doubt(d, c):
    """這一面的這個位置為什麼排除不了印刷（放進 PRINT_REPEAT_TEXT 的短句），排除得了 → None。排除得了的只有三種：
    這次對上了官方圖、對上了卡背的基準（reference.source），或這一面有單色的印刷邊框、而且這一處就在量得到的那一段邊框裡（角要相鄰的兩邊）。
    實測：005f（日文滿版卡，沒有官方圖）正面卡面兩處印刷的白字，分數 3.7、3.3，都過 BLOCK_SCORE：同一張卡再掃一次就會升成確定的磨白。"""
    if (d.get("reference") or {}).get("source"):
        return None
    if d.get("full_art"):
        return "這張卡的圖印到邊"
    if c.get("zone") not in ("corner", "edge", "border"):
        return "這個位置在印刷的圖案裡"
    mm, w = (d.get("zones") or {}).get("border_mm") or {}, str(c.get("where"))
    sides = [{"T": "top", "B": "bottom"}[w[0]], {"L": "left", "R": "right"}[w[1]]] if w in CORNERS else [w]
    return None if all(mm.get(s) for s in sides) else "這一邊沒有量到印刷邊框"


def _scan_when(r):
    return (r.get("created") or "")[5:16].replace("-", "/")


def _scan_label(r, n):
    """「第 n 次（12/19 16:52）」。n 只數合進來的掃描（第 7c 輪：和「3 次掃描合起來」「（共 3 次）」同一套數法；沒合進來的那次只寫時間）。"""
    return "第 %d 次（%s）" % (n, _scan_when(r))


# 第 7b 輪（F1）：收起來的記號。只是顯示的分組（「只有一次看到、別次看清楚卻沒有」），不改任何狀態、不改分數、不改每一次自己的結果。
# 規則和量測見 out/build/wf7b/evidence/（fold_table.txt、rule_variants.txt；每張卡每一種 2 次以上的掃描組合、每一種先後都模擬過）：
# - 只有一次掃描看到；另一次在同一面、同一處「真的看過」：_spot_checked 而且 px/mm 不比看到的那次低（round 7「看得一樣清楚」）。
#   不要求 px/mm 的話，SYL3（21 px/mm）沒看到的真污漬（背面左邊 61.6、63.6 mm）會被收起來。
# - 「什麼都沒看到」：那一次在 FOLD_NEAR_MM 內沒有任何候選（任何種類）。同一處在不同掃描的位置最多差 2.44 mm（中心距離，
#   repeat_spread.txt）；只用 0.6 mm 的話，NEW 在背面左邊 54.5 mm 看成白邊的真污漬會被收起來（OLD 在 1.4 mm 外看到污漬）。
# - 只有掃光看到的不收：結果裡只記了每一邊掃光能判的比例（NEW 左邊只有 80%），沒有記哪一點有判，證明不了另一次真的看過那一點；
#   收的話，SYL3 掃光看到的真污漬（背面左邊 40.9 mm）在只有 NEW、SYL3 兩次時會被收起來。
# - 傷會新出現：分數到 BLOCK_SCORE 的傷痕（含降成疑似的角）要「之後」有一次看過沒有才收。污漬和很淡的（不算分）之前看過沒有也可以收：
#   Sylveon 的掃描一次比一次糊（40 → 32 → 21 px/mm），只准「之後」的話一處都收不到；准「之前」模擬下來真的東西照樣 0 處被收。
# - 「真的看過」還要那一次在 FOLD_NEAR_MM 內一格反光都沒有：反光格是 1 mm 見方，只看那一格的話，旁邊一大片反光的那次也算看過
#   （第 7b 輪審查：OLD 在背面右邊 62.2, 55.6 四周 5x5 格有 9 格反光、那一邊只判了 64%，卻拿來收起 NEW 看到的白點）。
FOLD_NEAR_MM = 2.5


def _glare_near(d, c, r=FOLD_NEAR_MM):
    """這一面這次在這一處 r mm 內有沒有反光格（格子 1 mm 見方，格子離這一點最近的距離 ≤ r 就算）。"""
    g = ((d or {}).get("zones") or {}).get("glare_grid")
    if not g:
        return False
    if min(c.get("w_mm", 0.0), c.get("h_mm", 0.0)) > SPECK_MM:   # 一大片：看外框裡判不了的格子有沒有過半（_box_in_glare）
        return _box_in_glare(d, c)
    x, y = float(c.get("x_mm", 0.0)), float(c.get("y_mm", 0.0))
    try:
        for iy in range(max(0, int(math.floor(y - r))), min(len(g) - 1, int(math.floor(y + r))) + 1):
            row, dy = g[iy], max(0.0, iy - y, y - (iy + 1))
            for ix in range(max(0, int(math.floor(x - r))), min(len(row) - 1, int(math.floor(x + r))) + 1):
                if row[ix] and math.hypot(max(0.0, ix - x, x - (ix + 1)), dy) <= r:
                    return True
    except (TypeError, IndexError):
        return False
    return False


def _anything_near(d, c):
    """這一面這次在這一處附近有任何候選（任何種類、反光裡的、你按了「不是」的都算）：那就不是「什麼都沒看到」。"""
    return any(_near(c, x) or math.hypot(c.get("x_mm", 0.0) - x.get("x_mm", 0.0), c.get("y_mm", 0.0) - x.get("y_mm", 0.0)) <= FOLD_NEAR_MM
               for x in (d or {}).get("candidates") or [])


def _labelled_near(used_, face, site):
    """這一處有哪一次被你按過「是傷」或「不是」。按過「不是」的候選不進 sightings，要回原始結果找。"""
    if any(s.get("lab") for s in site):
        return True
    for _, r in used_:
        lab = (r.get("labels") or {}).get(face) or {}
        d = (r.get("faces") or {}).get(face) or {}
        if any(lab.get(x.get("id")) and any(_near(x, s["c"]) for s in site) for x in d.get("candidates") or []):
            return True
    return False


def _fold(site, status, face, used_, order, group):
    """收起來：只有一次掃描看到，另一次在同一個地方看得一樣清楚卻什麼都沒看到 → (code, 白話理由, 看過沒有的掃描 id)，否則 None。
    code：gone（之後有一次看過沒有）、not_before（只有之前看過沒有：只給污漬和很淡的）。"""
    if group or status not in ("suspect", "stain") or len({s["scan"] for s in site}) != 1 or len({s["face"] for s in site}) != 1:
        return None
    faced = [(k, sid, r) for k, (sid, r) in enumerate(used_) if _usable_face((r.get("faces") or {}).get(face))]
    if len(faced) < 2 or _labelled_near(used_, face, site):
        return None
    if all(_sources(s["c"]) == ["sweep"] for s in site):
        return None
    seer, ppm = site[0]["scan"], max(s["ppm"] for s in site)
    k0 = next(k for k, sid, _ in faced if sid == seer)
    looked = [(k, sid) for k, sid, r in faced if sid != seer and _spot_checked(r, face, site, ppm, False)
              and not any(_anything_near((r.get("faces") or {}).get(face), s["c"]) or _glare_near((r.get("faces") or {}).get(face), s["c"])
                          for s in site)]
    later = [sid for k, sid in looked if k > k0]
    damage = not all(s["cat"] in ("stain", "weak") for s in site)
    nums = "、".join(str(order[sid]) for _, sid in looked)
    if later:
        return "gone", "只有第 %d 次看到，第 %s 次在同一個地方沒看到（多半是灰塵或光線）" % (order[seer], nums), [sid for _, sid in looked]
    if looked and not damage:
        return "not_before", "只有第 %d 次看到，之前第 %s 次在同一個地方看得一樣清楚卻沒有（多半是灰塵或光線）" % (order[seer], nums), [sid for _, sid in looked]
    return None


DENT_KINDS = (DENT_KIND, "pressure mark / line")        # 壓痕（掃光影片的壓痕、照片的壓痕或線）：壓下去的那一面看到凹，另一面同一個位置是凸
# 第 7e 輪第三次修 R-1：另一面只併「壓痕背後凸起來」會長成的樣子，都是光影、不是顏色也不是缺角：
#   照片的光影偵測（damage 的粗尺度殘差）報的三種：變色的一片、污漬或凹點、壓痕或線；
#   掃光影片的形狀反應：壓痕（DENT_KIND）和「污漬或小凹點，分不出來」（sweep.KIND_UNSURE：只是一個點，量不出凹還是凸；
#   真的指甲壓痕有一次只量到 2.94 mm，比掃光當成「一個點」的 3 mm 還短，背面凸起的那一塊也可能被報成這一種）。
# 不併：白點、黑點、白邊／磨白、深色痕跡（細尺度的點和白，和凸起無關）、小缺口、像刮痕的細線、刮痕、摺痕、粗糙的一片、
# 掃光的「疑似污漬」（平光下自己有顏色）、邊緣磨損、印刷框的痕跡，和任何角上的（角的磨白、缺口各自算）。
BULGE_KINDS = ("discoloured area", "stain / dent", "pressure mark / line", DENT_KIND, "污漬或小凹點，分不出來")
OTHER_SIDE_TEXT = "%s同一個位置也看得到（%s），是同一處，不另外算"   # 接在確定的那一處自己的理由後面（cards._merged_why 接在「算確定的」後面）


def _site_box(site):
    """一處所有記錄的外框合起來（mm）：(x0, x1, y0, y1)。"""
    cs = [s["c"] for s in site]
    return (min(c["x_mm"] - c.get("w_mm", 0.0) / 2 for c in cs), max(c["x_mm"] + c.get("w_mm", 0.0) / 2 for c in cs),
            min(c["y_mm"] - c.get("h_mm", 0.0) / 2 for c in cs), max(c["y_mm"] + c.get("h_mm", 0.0) / 2 for c in cs))


def _attach(rows, group):
    """整張卡的每一處（card_merge 算好的 (entry, cand, c, site)）：沒確定的併進同一個實體地方的確定的傷，回傳剩下的（第 7e 輪 P-1、L-2）。
      同一面：污漬或分不出來的一處，中心落在確定的傷的外框裡（每一次的外框合起來），是同一個東西，併進去（收起來以前就併：
        c886 背面 28.8, 1.9 只看到一次的「壓痕或線」就在 3 次都看到的 29 mm 指甲壓痕上，以前另外列成收起來的一處）。
      另一面：確定的壓痕（DENT_KINDS），另一面左右翻過來的同一個位置、同一條邊上沒確定的一處（疑似、污漬，收起來的也算），
        每一筆都是壓痕背後凸起來會長成的樣子（BULGE_KINDS，不在角上），是同一處：
        背面壓下去，正面同一個位置是凸起來的，打光時亮或暗一塊。Sylveon 背面上邊 29.4 mm 的指甲壓痕，翻到正面是 33.6 mm；
        927c、83d2、d880、c886 正面上邊最明顯的一塊都在 33.3–35.1 mm（亮一塊或暗一塊都有），燈的位置每一次不一樣（6、34、33、58 mm），
        461a（背面照片也看不出壓痕）正面沒有（out/build/wf7e/repair2-pipe/profile_summary.txt）。
        「同一個位置」只看壓痕自己（那一處裡每一筆壓痕的外框，各加 PAIR_TOL_MM），翻過來的中心要落在其中一筆裡；
        不用整處所有記錄合起來的外框（裡面會有別種的長線），也不是外框碰到就算（正面那一塊有 12 mm 長，會碰到隔壁那一段壓痕）。
        量測（out/build/wf7e/repair3/hostbox_after.txt）：真的那幾筆（正面的變色一片 927c、d880、c886，正面掃光的壓痕 d880）翻過來離最近一筆壓痕的中心
        0.13–0.71 mm，壓痕每一筆 2.9–4.1 mm 長，留了 1.5 mm 以上的餘裕。照片的「壓痕或線」很長時照它自己的外框：
        壓下去的整條背後都是凸的；真實資料裡沒有長的線當確定的壓痕。
    併進去的不算疑似、不算污漬，確定的那一處的分類不變，text 加一句、with 記下併進來的。印刷瑕疵、隔著評級盒的不併
    （你標過的一處不會是疑似或污漬：是傷 → 確定的、印刷瑕疵 → print、不是 → 不進來）。"""
    if group:
        return rows
    sure = [(e, _site_box(site), [s["c"] for s in site if s["c"].get("kind") in DENT_KINDS]) for e, _, _, site in rows if e["status"] == "decisive"]
    keep = []
    for row in rows:
        e, _, c, site = row
        hosts = []
        bulge = all(s["c"].get("kind") in BULGE_KINDS and s["c"].get("zone") != "corner" for s in site)
        # 第 7f 輪：另一面那一處只是因為兩次看到才升成確定的（promoted，沒有一筆自己就確定），一樣是壓痕背後凸起來的那一塊，併進去，
        # 不另外算一處（掃光分不出來的那一次算看到一次以後，Sylveon 正面上邊 33 mm 那一塊升成確定的，整張卡多算了一處）。
        # 只併進比它強的那一處（看到的次數多、一樣多時自己就確定的、再一樣時分數高的）：兩面都是升上來的時候不會互相併掉
        lifted = e["status"] == "decisive" and e.get("promoted") and not any(s["cat"] == "decisive" for s in site)
        if e["status"] in ("stain", "suspect") or lifted:
            for d, (x0, x1, y0, y1), dents in sure:
                if d["face"] == e["face"]:
                    if _family(c) == "stain" and x0 <= c["x_mm"] <= x1 and y0 <= c["y_mm"] <= y1:
                        hosts.append((math.hypot(c["x_mm"] - (x0 + x1) / 2, c["y_mm"] - (y0 + y1) / 2), d))
                    continue
                m = _mirrored(c)
                if not (bulge and d["kind"] in DENT_KINDS and m["where"] == d["where"]):
                    continue
                strength = lambda x: (len(x["seen_in"]), not x.get("promoted"), x.get("score") or 0.0)
                if lifted and not strength(d) > strength(e):
                    continue
                on = [math.hypot(m["x_mm"] - k["x_mm"], m["y_mm"] - k["y_mm"]) for k in dents
                      if abs(m["x_mm"] - k["x_mm"]) <= k.get("w_mm", 0.0) / 2 + PAIR_TOL_MM and abs(m["y_mm"] - k["y_mm"]) <= k.get("h_mm", 0.0) / 2 + PAIR_TOL_MM]
                if on:
                    hosts.append((min(on), d))
        host = min(hosts, key=lambda h: h[0])[1] if hosts else None   # 碰到兩處（相鄰的兩段壓痕）：併進中心最近的那一處
        if host is None:
            keep.append(row)
            continue
        host.setdefault("with", []).append({k: e[k] for k in ("key", "face", "kind_zh", "x_mm", "y_mm", "seen_in", "ids")})
        if host["face"] == e["face"]:
            for sid, ids in e["ids"].items():
                host["ids"][sid] = list(dict.fromkeys(host["ids"].get(sid, []) + ids))
    for d, _, _ in sure:
        other = [w for w in d.get("with", []) if w["face"] != d["face"]]
        if other:
            n = len({sid for w in other for sid in w["seen_in"]})
            d["other_side"] = OTHER_SIDE_TEXT % (ZH[other[0]["face"]], "%d 次掃描" % n)
            d["text"] = "；".join(t for t in (d["text"], d["other_side"]) if t)
    return keep


def _centering_spread(used_, order, R, rep_of, src, rules=None):
    """第 8 輪 Q-006：合進來的幾次掃描，各自的 PSA 置中分級不一樣時的一句（各次量到多少、整張卡用哪一次、為什麼）。一樣時回傳 None。
    只是講明，不改 card_merge 怎麼選：沒裝盒子的卡每一面用 px/mm 最高的那一次（rep_of）；隔著評級盒的卡整個照 src 那一次自己的估計。"""
    rows = []
    for sid, r in used_:
        fs = r.get("faces") or {}
        cp = caps(fs, rules)
        if not cp:
            continue
        cs = {f: used(fs[f]) for f in FACES if (fs.get(f) or {}).get("ok") and cap_axes(used(fs[f]))}
        rows.append((sid, cp["companies"]["PSA"]["grade"], "，".join("%s %s" % (ZH[f], _pairs(c)) for f, c in cs.items())))
    if len({g for _, g, _ in rows}) < 2:
        return None
    each = "；".join("%s%s：置中最多 PSA %s" % (_scan_label(R[sid], order[sid]), txt, g) for sid, g, txt in rows)
    if src:
        how = "隔著評級盒的卡不合併，整張卡照%s自己的估計，置中也是那一次量的" % _scan_label(R[src], order[src])
    else:
        pick = ["%s用%s，%.0f px/mm" % (ZH[f], _scan_label(R[sid], order[sid]), float(((R[sid].get("faces") or {}).get(f) or {}).get("px_per_mm") or 0.0))
                for f, sid in rep_of.items() if measured(used((R[sid].get("faces") or {}).get(f) or {}))]
        how = "整張卡每一面的置中只用一次掃描，不是平均：用那一面量得到置中、px/mm 最高的那一次（%s），照片越清楚，框線量得越準" % "；".join(pick)
        rest = [f for f in FACES if f not in rep_of and any(cap_axes(used((r.get("faces") or {}).get(f) or {})) for _, r in used_)]
        if rest:                                        # 第 14 輪 1e：這一面沒有一次量到整圈框線
            how = (how.replace("每一面", "、".join(ZH[f] for f in rep_of)) + "；" if pick else "") + CEN_MERGED_TEXT % "、".join(ZH[f] for f in rest)
    return "各次量到的置中分級不一樣：%s。%s" % (each, how)


CEN_USED_TEXT = "PSA 分數裡的置中，每一面只用一次掃描（%s），不是好幾次合起來的"
CEN_MERGED_TEXT = "%s沒有一次量到整圈印刷框，每個方向用各次掃描的中間值"   # 第 14 輪 1e
CEN_SPLIT_TEXT = "幾次掃描合起來的置中最多 PSA %s，分數用的那一次最多 PSA %s，兩個不一樣：置中這一項還不能當成好幾次掃描都支持"


def _centring_vs_psa(cen, R, order, rep_of, rules=None, merged=()):
    """第 13 輪 Q-029：第一段（PSA）每一面的置中只用一次掃描（rep_of），整張卡合起來的那一行是各次的中位數：兩個不是同一個讀數，講明白。只講，不改分數。
    回傳 {"psa_text": 用哪一次、量到多少, "split_text": 照合起來的讀數分級不一樣時的一句（一樣時 None）}；沒有一面是兩次以上合起來的時兩個都是 None。
    第 13b 輪：split = 分級不一樣時兩個讀數並排（主分旁邊）{"used": {"grade", "text"}, "combined": {"grade", "text"}}，一樣時 None。
    分級只比讀數本身（_grade 的 grade 不看誤差範圍）；只有一次的那一面兩邊用同一個讀數。"""
    pick = {f: used(R[sid]["faces"][f]) for f, sid in rep_of.items()}
    pick = {f: c for f, c in pick.items() if measured(c)}
    comb = {f: cen[f] for f in pick if (cen.get(f) or {}).get("n", 0) > 1}
    if not comb:
        return {"psa_text": None, "split_text": None, "split": None}
    bare = lambda c: dict(ok=True, lr=c["lr"], tb=c["tb"], worst=max(c["lr"], c["tb"]), best=min(c["lr"], c["tb"]), worst_sigma=0.0, best_sigma=0.0)
    psa = lambda cs: caps({f: {"ok": True, "centering": bare(c)} for f, c in cs.items()}, rules)["companies"]["PSA"]["grade"]
    one, all_ = psa(pick), psa({f: comb.get(f) or c for f, c in pick.items()})
    which = "；".join("%s用%s：%s、%s" % (ZH[f], _scan_label(R[rep_of[f]], order[rep_of[f]]), _pair(c, "lr"), _pair(c, "tb")) for f, c in pick.items())
    line = lambda cs: "；".join("%s %s、%s" % (ZH[f], _pair(c, "lr"), _pair(c, "tb")) for f, c in cs.items())
    cs = {f: dict(comb[f], right_pct=100 - comb[f]["left_pct"], bottom_pct=100 - comb[f]["top_pct"]) if f in comb else c for f, c in pick.items()}
    said = CEN_USED_TEXT % which
    if merged:                                          # 第 14 輪：有一面是每個方向各自合起來的：不能說每一面都只用一次
        said = said.replace("每一面", "、".join(ZH[f] for f in pick))
        counted = [f for f in merged if cap_axes(cen.get(f))]   # 第 14b 輪：沒有一個方向算進分數的那一面，這裡不提（中間值沒有用在分數裡）
        said += "；" + CEN_MERGED_TEXT % "、".join(ZH[f] for f in counted) if counted else ""
    return {"psa_text": said, "split_text": CEN_SPLIT_TEXT % (all_, one) if all_ != one else None,
            "split": {"used": {"grade": one, "text": line(pick)}, "combined": {"grade": all_, "text": line(cs)}} if all_ != one else None}


def _dent_coverage(used_, judged, R, order):
    """第 9 輪 Q-014c：整張卡每一面的掃光真的檢查了多少（一句；沒有一面有能用的掃光回傳 None）。每一面用 checkable_fraction 最高的那一次，
    句子和單次的 _sweep_did 一樣（比例、只在沒有印刷圖案的地方、沒掃到的邊框段）。沒有下限：沒有根據可以定，滿版閃卡的正面本來就只判得到約 8%。"""
    out = []
    for f in judged:
        have = [(sid, d) for sid, r in used_ for d in [(r.get("faces") or {}).get(f)] if _usable_face(d) and _swept(d) is not None]
        if have:
            # 第 13b 輪 Q-032：有一次算檢查過的（不是 sweep_partial）先用那一次：整張卡算檢查過時，這一句不能說那一面當成沒有檢查
            sid, d = max(have, key=lambda x: (not sweep_partial(x[1]), -1.0 if _checkable(x[1]) is None else _checkable(x[1]), _swept(x[1])))
            # 第 9 輪審查 R1-5：那一次沒掃到的邊框段，別一次（能用的掃光）有掃到的，點名是哪一次：整張卡不是那一段都沒檢查過
            left, also = _not_lit(d), []
            for sid2, d2 in have:
                got = [p for p in left if sid2 != sid and p not in _not_lit(d2)]
                if got:
                    who = "、".join(got) if got != _not_lit(d) else "這一段" if len(got) == 1 else "這幾段"
                    also.append("%s在%s有檢查" % (who, _scan_label(R[sid2], order[sid2])))
                    left = [p for p in left if p not in got]
            out.append("%s檢查得最多的是%s：%s" % (ZH[f], _scan_label(R[sid], order[sid]), _sweep_did(f, d, _swept(d)))
                       + ("（%s）" % "；".join(also) if also else ""))
    return "。".join(out) or None


def _dent_scope(used_, judged):
    """第 10 輪 Q-019e：整張卡的 dent_scope_text：每一面用 checkable_fraction 最高的那一次（和 _dent_coverage 一樣選），只掃過一部分的不用。"""
    parts = []
    for f in judged:
        have = [d for _, r in used_ for d in [(r.get("faces") or {}).get(f)] if _usable_face(d) and _scope_part(f, d)]
        if have:
            parts.append(_scope_part(f, max(have, key=lambda d: (_checkable(d), _swept(d)))))
    return dent_scope_text(parts)


def _not_site_list(nots, counted=(), value="not", texts=None):
    """P-1：你按了「不是」的地方（_not_sightings 照 _same_site 合成一處）→ 整張卡頁面「你標了「不是」的 N 處」那一列。
    labels 只列存著「不是」的那幾筆（別次的「是傷」、印刷瑕疵不在裡面）：取消時只拿掉這幾筆。key 前面加 not-，不和同一個位置的角那一列撞名。
    第 9 輪審查 R1-1：counted = 整張卡照樣算進去的那幾處（確定的、疑似，沒收起來）的記錄：同一處別次還看得到時 counted 是 true、換一句話（不說「不算傷」）。
    第 10 輪 K-001：value = "faint"、texts = (FAINT_SITE_TEXT, FAINT_SITE_KEPT_TEXT)：「看不出來」那一列，同一個形狀，key 前面加 faint-。"""
    text, kept_text = texts or (NOT_SITE_TEXT, NOT_SITE_KEPT_TEXT)
    out = []
    for grp in _cluster(nots):
        kept = any(_same_site(n, t) for n in grp for t in counted)
        rep = max(grp, key=lambda s: s["c"].get("score", 0.0))
        c, face = rep["c"], rep["face"]
        labels = [{"scan": s["scan"], "face": s["face"], "id": s["c"]["id"]} for s in grp
                  if isinstance(s["c"].get("id"), str) and not s["c"]["id"].startswith(OWNER_PREFIX)]
        out.append({"key": value + "-" + ("%s-%s" % (face, c["where"]) if _rim_corner(c) else
                                     "%s-%s-x%03d-y%03d" % (face, c.get("zone"), round(c.get("x_mm", 0) * 10), round(c.get("y_mm", 0) * 10))),
                    "face": face, "zone": c.get("zone"), "where": c.get("where"), "kind": c.get("kind"),
                    "kind_zh": c.get("kind_zh") or KIND_ZH.get(c.get("kind"), ""), "where_zh": c.get("where_zh") or ZH.get(c.get("where"), ""),
                    "x_mm": round(float(c.get("x_mm", 0.0)), 2), "y_mm": round(float(c.get("y_mm", 0.0)), 2),
                    "seen_in": list(dict.fromkeys(s["scan"] for s in grp)), "labels": labels, "counted": kept,
                    "text": kept_text if kept else text, "sure": False})   # 第 12 輪 R12-1：sure = 照片上量得很清楚、照樣算（只有「看不出來」那一列會是 True）
    return out


SAID_NOT_TEXT = "%d 次掃描程式在這裡量到東西，你按了「不是」：照你說的不算傷"   # 第 13 輪（第 12 輪留下的）：四個角那一列不寫成「看過，沒有磨白」
NOT_SITE_TEXT = "你標了「不是」：不算傷。再按一次「不是」就取消"
NOT_SITE_KEPT_TEXT = "你標了「不是」的那幾次不算；別次掃描在這裡還看得到，所以這一處照樣算進去。再按一次「不是」就取消"
# 第 10 輪 K-001：「看不出來」= 掃光量得到、你肉眼看不出來（不是「沒有東西」）：一樣不算，但記錄留著（以後定「看得到」的界線只能用這種答案）
FAINT_SITE_TEXT = "程式在這裡量到一點東西，你看過、肉眼看不出來：先不算傷，但也不能說沒有，紀錄留著。再按一次「看不出來」就取消"
FAINT_SITE_KEPT_TEXT = "你看過、肉眼看不出來的那幾次不算；別次掃描在這裡還看得到，所以這一處照樣算進去。再按一次「看不出來」就取消"

# 第 12 輪 R12-1：同一處有照片上量得很清楚的那一筆（faint_overruled）：你按了「看不出來」也照樣算
FAINT_SITE_SURE_TEXT = FAINT_KEPT_TEXT + "。再按一次「看不出來」就把這個紀錄拿掉"
# 第 12 輪 R12-3：同一處有幾次你答了「不是」（或不算的「看不出來」）、別次沒答又看得到：照沒答的那幾次算（接在那一處的 text 後面）
# 修復（第 12 輪審查）：「其他幾次」只數在這裡量到東西、照樣算的那幾次（seen_in），每一次自己有沒有按照那一次的標記講（不用掃描的總數減）：
# 別次按了「是傷」、照樣算的「看不出來」（後面另外接 FAINT_KEPT_TEXT）、印刷瑕疵各自講，都沒有按才說「照沒按的那幾次算進去」
ANSWERED_TEXT = "在這裡量到東西的 %d 次掃描裡，你在 %s，%s"
ANSWERED_FREE_TEXT = "其他 %d 次沒有按；這一處照沒按的那 %d 次算進去"
ANSWERED_SAME_TEXT = "其他 %d 次%s；這一處照這 %d 次算進去"
ANSWERED_MIXED_TEXT = "其他 %d 次裡 %s；這一處照這 %d 次算進去"
SEEN_LAB_ZH = {"damage": "按了「是傷」", "faint": "按了「看不出來」", "print": "標了" + PRINT_ZH, None: "沒有按"}
OVER_ZH = {"not": "不是", "faint": "看不出來"}


def _seen_lab(site, sid):
    """修復（第 12 輪審查）：這一處看得到的那一次（sid 在 seen_in）你按了什麼：damage／faint（照樣算的「看不出來」）／print／None（沒有按）。"""
    ss = [s for s in site if s["scan"] == sid]
    return next((k for k in ("damage", "faint", "print") if any(s.get("faint_kept") if k == "faint" else s["lab"] == k for s in ss)), None)


def _answered_tail(site, seen_in):
    labs = [_seen_lab(site, sid) for sid in seen_in]
    kinds = [k for k in ("damage", "faint", "print", None) if k in labs]
    if kinds == [None]:
        return ANSWERED_FREE_TEXT % (len(labs), len(labs))
    if len(kinds) == 1:
        return ANSWERED_SAME_TEXT % (len(labs), SEEN_LAB_ZH[kinds[0]], len(labs))
    return ANSWERED_MIXED_TEXT % (len(labs), "、".join("%d 次%s" % (labs.count(k), SEEN_LAB_ZH[k]) for k in kinds), len(labs))


def _answered(r, face, site):
    """第 12 輪 R12-3：這一次在這一處（同一面、_same_site）有候選，被你的答案拿掉了（label_of 是「不是」或不算的「看不出來」）→ 那個答案，沒有 → None。
    這樣的一次不是「程式看過、沒看到」：card_merge 不拿它當 checked／better／sharper（不管掃描的先後）。"""
    d = (r.get("faces") or {}).get(face)
    if not _usable_face(d):
        return None
    labels = r.get("labels") or {}
    for c in (d.get("candidates") or []) + unlisted(d):
        lab = label_of(labels, face, c)
        # 第 13b 輪 Q-035：影子的候選，別次你按了「是傷」時那一處是原本的種類（owner_kind，傷痕那一類）：兩種都比，不然這一次的答案會不見
        if lab in ("not", "faint") and any(_same_site({"face": face, "c": x, "lab": None}, t) for x in (c, owner_kind(c, "damage")) for t in site):
            return lab
    return None


def _shade_looked(r, face, site):
    """第 13 輪修復 L4：這一次的掃光真的照到這一處、而且這裡沒有像影子的東西：不是只掃過一部分的（_swept_short）、這一格反光有經過
    （sweep._coverage 的 looked；邊框沒掃到的段、閃膜都不是 True；舊的結果沒有這一欄，照舊）、那裡沒有分不出來的記號。"""
    if not _spot_checked(r, face, site, 0.0, True):
        return False
    d, c = r["faces"][face], site[0]["c"]
    if _swept_short(d) or any(_near(x, c) for x in unlisted(d) + [
            x for x in d.get("candidates") or [] if (x.get("relief_check") or {}).get("verdict") == "doubt"]):
        return False
    cov = (d["sweep"].get("quality") or {}).get("coverage") or {}
    if not cov.get("looked"):
        return True
    j, i = (min(max(int(c.get(k, 0.0) // cov["cell_mm"]), 0), n - 1) for k, n in (("y_mm", len(cov["looked"])), ("x_mm", len(cov["looked"][0]))))
    return cov["looked"][j][i] is True


def _shade_list(shades, used_):
    """第 13 輪 R13-2：掃光看到的卡邊影子（同一處合成一筆）→ [{"face", "zone", "where", "where_zh", "x_mm", "y_mm", "scans", "ids", "checked_in", "text"}]。
    不是傷、不是疑似、不算處數：只是那幾次在這裡沒有檢查壓痕。checked_in = 別次的掃光照到這裡、沒有這種影子的（_shade_looked）；
    那一次看到的別的記號另外照列，所以只說「沒有這種影子」，不說檢查過沒事。正反面不合：同一個位置的影子是兩次不同的影片。"""
    out = []
    for site in (g for f in FACES for g in _cluster([s for s in shades if s["face"] == f])):
        c, face = site[0]["c"], site[0]["face"]
        scans = list(dict.fromkeys(s["scan"] for s in site))
        checked = [sid for sid, r in used_ if sid not in scans and _shade_looked(r, face, site)]
        out.append({"face": face, "zone": c.get("zone"), "where": c.get("where"), "where_zh": c.get("where_zh") or ZH.get(c.get("where"), ""),
                    "x_mm": round(float(c.get("x_mm", 0.0)), 2), "y_mm": round(float(c.get("y_mm", 0.0)), 2), "scans": scans,
                    "ids": {sid: [s["c"].get("id") for s in site if s["scan"] == sid] for sid in scans}, "checked_in": checked,
                    "text": shade_text([(face, c)]) + ("；別次掃描的掃光照到這裡，沒有看到這種影子" if checked else "")})
    return out


def rejudge(result):
    """置中上限、判定、特徵向量：量測結果、人工標記或手動框線改了以後重算。"""
    for d in (result.get("faces") or {}).values():      # 第 7d 輪：每個候選可不可以標成印刷瑕疵（網頁照這個放按鈕，和 scan._set_label 收不收一樣）
        for c in (d or {}).get("candidates") or []:
            c["printable"] = printable(c)
    result["caps"] = caps(result["faces"])
    result["verdict"] = verdict(result)
    graded_faces(result)                                # 讀到標籤的評級盒：沒判的那一面不叫人重拍（第 6b 輪）
    result["features"] = features(result)
    return result


def current(result):
    """第 16 輪 Q-037：第 15 輪以前存的結果，正面左右的邊框加起來太寬（本來就不是四邊一樣寬的設計，frameless._uneven）、置中卻算進分數的：
    照現在的規則重判一次，回傳新的一份（手拉的框線也是同一條規則，不留）。其他的原樣回傳。"""
    d = (result.get("faces") or {}).get("front") or {}
    c, hand = d.get("centering"), ((d.get("centering_manual") or {}).get("sides") or {})
    wide = bool(hand) and hand["left"]["width_mm"] + hand["right"]["width_mm"] > frameless.UNEVEN_MM
    new = frameless.recheck(c) if c else c
    if new is c and not wide:
        return result
    result = copy.deepcopy(result)
    result["faces"]["front"].update({"centering": new}, **({"centering_manual": None} if wide else {}))
    return rejudge(result)


def card_merge(results, rules=None):
    """一張卡的全部掃描 → 整張卡的證據（合約 G）。results = [(掃描 id, result)]，舊的在前。純函式。
    回傳 {"predicted", "n_scans_used", "scans_used", "sites", "notes", "through_slab", "text"}；沒有任何一次可以用的完整結果時回傳 None
    （呼叫的地方照舊用每一次的摘要）。"""
    results = [(sid, current(r) if r and r.get("verdict") else r) for sid, r in results]   # 挑哪一次以前：舊的結果照現在的規則（Q-037）
    full = [(sid, with_owner(r)) for sid, r in results
            if r and r.get("verdict") and any(isinstance((d or {}).get("zones"), dict) for d in (r.get("faces") or {}).values())]
    if not full:
        return None
    notes = []
    blurred = [sid for sid, r in full if not any(_usable_face(d) for d in (r.get("faces") or {}).values())]
    for sid in blurred:
        notes.append("%s 那一次的照片糊了（或沒有一面判得出來），沒有算進來" % _scan_when(dict(full)[sid]))
    live = [(sid, r) for sid, r in full if sid not in blurred]
    if not live:
        return None
    slab = lambda r: bool((r.get("slab") or {}).get("in_slab"))
    group = slab(live[-1][1])
    other = [sid for sid, r in live if slab(r) != group]
    if other:
        notes.append("%d 次%s的掃描沒有合進來：隔著評級盒拍的和沒裝盒子拍的不混在一起" % (len(other), "沒裝盒子" if group else "隔著評級盒"))
    used_ = [(sid, r) for sid, r in live if slab(r) == group]
    order = {sid: n for n, (sid, _) in enumerate(used_, 1)}   # 「第幾次」只數合進來的（見 _scan_label）
    R = dict(used_)
    sights = [s for k, (sid, r) in enumerate(used_) for s in _sightings(sid, k, r)]
    # 第 13 輪 R13-2：卡邊的影子（你沒標過的）不當成看到傷，看到幾次都一樣（影子每次都在卡邊）：另外列「那裡的壓痕沒有檢查」
    shades = [s for s in sights if shade(s["c"]) and s["lab"] is None]
    sights = [s for s in sights if not any(s is t for t in shades)]
    # repair4：你標了「是傷」或印刷瑕疵的沒列出來的記號，和你標的候選一樣算（隔著評級盒的不用，和下面分不出來的那幾條一樣）
    sights += [] if group else [s for k, (sid, r) in enumerate(used_) for s in _owner_unlisted(sid, k, r)]
    # 第 7f 輪：掃光分不出來的傷痕候選（_doubt_sightings），別次掃描在同一個位置也看到傷痕的記號（不是分不出來的那種）時，當成那一次也看到一次：
    # 固定在卡面上的記號常常只在少數幾次經過看得到（927c 背面指甲痕左段 every 0.41，界 0.35），掉到界下就不能因此少算一次。
    # 別次沒看到的照舊（列成「分不出來」的還是污漬那一類、沒列出來的不列）：清單不會因此變長。隔著評級盒的不用（全部只供參考）。
    # 別次看到的要是傷痕候選本身（確定的、或分數到 BLOCK_SCORE 的疑似）：很弱的、污漬那一類、別的「分不出來」不算；
    # 你在哪一次標了印刷瑕疵的地方，分不出來的那一筆一律不加（不能因為一筆沒列出來的東西，把你標的印刷瑕疵變成傷）
    doubts = [] if group else [d for k, (sid, r) in enumerate(used_) for d in _doubt_sightings(sid, k, r)]
    kept = [d for d in doubts if not d["c"].get("lost")
            and any(t["scan"] != d["scan"] and t["cat"] in ("decisive", "suspect") and _same_site(d, t) for t in sights)
            and not any(t["lab"] == "print" and _same_site(d, t) for t in sights)]
    # repair2（第 7f 輪第二次修 R-2）：同一個位置只有「分不出來」的記號（列成分不出來的、沒列出來的 doubt、lost），但在兩次以上不同的掃描都有：
    # 一次掃描的掃光檢查看不出來的，好幾次獨立的掃描都在同一個位置看到是證據（Sylveon 背面 50.2, 30.4 四次掃光都有同一條 3 mm 的線、
    # 47.7, 8.2 四次都有一個亮點，以前一個列成污漬、一個哪裡都沒列）。合成一處疑似（DOUBT_AGAIN_TEXT），不升成確定的。
    # 那裡已經有別的傷痕記錄（任何一次、任何分數、上面留下來的）時不用這一條（照那一處原本的規則）；同一次掃描的兩筆不算兩次；
    # 你在哪一次標了印刷瑕疵的地方不加（不管那一筆是哪一類）；你標過的、反光的不收（_doubt_sightings）
    printed = [dict(t, c=dict(t["c"], **{"class": "damage"})) for t in sights if t["lab"] == "print"]
    # repair3（T-2）：你在哪一次按了「不是」的地方也不加（同一個 _same_site，以你按的那一筆為準；「不是」的其他用法不變）
    nots = [] if group else [t for k, (sid, r) in enumerate(used_) for t in _not_sightings(sid, k, r)]
    # 第 10 輪 K-001：你按了「看不出來」的地方和「不是」一樣不加
    faints = [] if group else [t for k, (sid, r) in enumerate(used_) for t in _not_sightings(sid, k, r, "faint")]
    rest = [d for d in doubts if not any(d is k for k in kept) and not any(_same_site(d, t) for t in sights + kept)
            and not any(_same_site(d, t) for t in printed + nots + faints)]
    again = [dict(d, again=True) for grp in _cluster(rest) if len({x["scan"] for x in grp}) >= DOUBT_AGAIN_SCANS for d in grp]
    # 列成「分不出來」的那一筆，自己原本那一筆污漬那一類的記錄拿掉（不算兩次）；沒列出來的那一筆本來就不在清單裡，不拿掉別的
    taken = {(d["scan"], d["face"], d["c"].get("id")) for d in kept + again if not d["c"].get("rejected")}
    sights = [s for s in sights if (s["scan"], s["face"], s["c"].get("id")) not in taken] + kept + again
    sites_out, sure, open_, weak_c, stain_n, weak_n, prints, unsure_c, soft, loose = [], [], [], [], 0, 0, [], [], [], []
    fold_open = fold_n = slab_once = dust_n = veil_n = 0
    seen_corner, rows = set(), []
    veil_split = not group and len(used_) > 1              # 白霧裡沒有同一個記號陪著的另外分處（_split_veil）：和白霧的收起來一樣，只在兩次以上的掃描
    for site in (k for whole in _cluster(sights) for part in _split_print(whole) for v in (_split_veil(part) if veil_split else [part])
                 for k in ([v] if group else _split_kinds(v))):
        rep = max(site, key=lambda s: ({"decisive": 3, "suspect": 2, "print": 2, "weak": 1, "stain": 0}[s["cat"]], s["c"].get("score", 0.0)))
        if not group and any(s["why"] == "confirmed" for s in site):   # 第 13b 輪 Q-035：好幾次你都按了「是傷」、種類不一樣：照上限最低的那一種，不照分數最高的（整張卡不能比其中一次還高）
            cap_ = lambda s: psa_condition([(s["face"], s["c"])])["cap"] or 10
            low_ = min((s for s in site if s["why"] == "confirmed"), key=lambda s: (cap_(s), -s["c"].get("score", 0.0)))
            rep = low_ if cap_(low_) < cap_(rep) else rep
        c, face = rep["c"], rep["face"]
        seen_in = list(dict.fromkeys(s["scan"] for s in site))
        sweep_only = all(_sources(s["c"]) == ["sweep"] for s in site)
        dec = [s for s in site if s["cat"] == "decisive"]
        prt = [s for s in site if s["cat"] == "print"]
        promoted, text = False, ""
        # 第 12 輪 R12-3：這一次在這一處有候選、被你的答案拿掉了（「不是」、不算的「看不出來」）：不是「看過、沒看到」，不算 checked／better／sharper
        beside = dict(b for s in site for b in s.get("beside", ()) if b[0] not in seen_in)   # 第 28 輪 Q-055：那幾次在這裡看到的是另一種傷
        answered = {sid: a for sid, r in used_ if sid not in seen_in for a in (_answered(r, face, site),) if a}
        checked = [sid for sid, r in used_ if sid not in seen_in and sid not in answered and sid not in beside and _spot_checked(r, face, site, 0.0, sweep_only)]
        unseen_in = [sid for sid, r in used_ if sid not in seen_in and sid not in checked and sid not in answered and sid not in beside]
        if _rim_corner(c):
            seen_corner.add((face, c["where"]))
        twice = {s["scan"] for s in site if any(_slab_twin(s, t) for t in site)} if group else ()   # 隔著評級盒：真的同一個記號才算兩次（_slab_twin）
        if group and len(twice) < SLAB_REPEAT and sum(_usable_face((r.get("faces") or {}).get(face)) for _, r in used_) >= SLAB_REPEAT:
            slab_once += 1                                  # 隔著評級盒、這一面有兩次以上可以用的掃描，只有一次看到：多半是塑膠上的灰塵或反光，不列（第 7d 輪）
            continue
        if group:                                           # 隔著評級盒：全部只供參考，不合成確定的
            status, text = "suspect", SLAB_REF_TEXT
        elif any(s["why"] == "confirmed" for s in dec):    # 你按了「是傷」：照算，別次沒看到只講一句（壓痕換個光常常就看不到）
            status = "decisive"                             # 同一處另一次你標了印刷瑕疵：以「是傷」為準（比較保守：傷會擋分數，印刷瑕疵一處還有機會 10）
            reported = all(s["c"].get("reported") for s in site)   # 第 20 輪 Q-052：這一處只有你補報的（別次程式也看到的，照舊寫「你確認是傷」）
            text = (rep["c"].get("owner_kind_text") or (REPORTED_TEXT if reported else "你確認是傷")) + ("（%d 次掃描在同一個地方沒看到，壓痕換個光常常看不到）" % len(checked) if checked else "") + (
                "；另一次你標了%s，以「是傷」為準" % PRINT_ZH if prt else "")
        elif prt:                                           # 你標了印刷瑕疵（任何一次）：整張卡這一處都是印刷瑕疵，別次看到的同一處也是（和「是傷」一樣帶過去）；
            status = "print"                                # 不升成確定的、不降、不收起來
            text = "你標了%s：不是磨損，不算傷" % PRINT_ZH
        elif dec:
            ref_ppm = max(s["ppm"] for s in dec)
            last, first_ = max(s["i"] for s in dec), min(s["i"] for s in dec)
            better = [sid for k, (sid, r) in enumerate(used_) if k > last and sid not in seen_in and sid not in answered and sid not in beside
                      and _spot_checked(r, face, site, ref_ppm, sweep_only)]
            # 第 13 輪修復 L3：分不出是不是反光的那幾次（undecided）不算第二次看到：不然多一次可疑的，反而把降成疑似的升回確定的
            n_firm = len({s["scan"] for s in site if not undecided(s["c"])})
            sharper = [sid for k, (sid, r) in enumerate(used_) if k < first_ and n_firm == 1 and sid not in seen_in and sid not in answered and sid not in beside
                       and _spot_checked(r, face, site, SHARPER * ref_ppm, sweep_only)]
            if sharper and not better:
                status = "suspect"
                text = "只有%s看到（%.0f px/mm），更清楚的%s（%.0f px/mm）在同一個地方看過卻沒看到：兩次不一致，先當成疑似" % (
                    _scan_label(R[dec[0]["scan"]], order[dec[0]["scan"]]), ref_ppm,
                    "、".join(_scan_label(R[b], order[b]) for b in sharper),
                    max(float(((R[b].get("faces") or {}).get(face) or {}).get("px_per_mm") or 0.0) for b in sharper))
            elif better:
                status = "suspect"
                text = "%s看到（%.0f px/mm），但%s在同一個地方看得一樣清楚（%.0f px/mm 以上）卻沒看到：兩次不一致，先當成疑似" % (
                    "、".join(_scan_label(R[s["scan"]], order[s["scan"]]) for s in dec), ref_ppm,
                    "、".join(_scan_label(R[b], order[b]) for b in better), ref_ppm)
            else:
                status = "decisive"
                text = "%d 次掃描裡有 %d 次看得很清楚" % (len(used_), len({s["scan"] for s in dec})) if len(used_) > 1 else ""
        elif all(s.get("again") for s in site):            # repair2：只有分不出來的記號、好幾次掃描都在同一個位置：疑似，不升成確定的
            status, text = "suspect", DOUBT_AGAIN_TEXT % len(seen_in)
        elif _family(c) == "stain":
            status, text = "stain", _stain_site_text(site, len(seen_in))
        else:
            same = [s for s in site if s["cat"] in ("suspect", "weak") and s["c"].get("kind") in PERSIST_KINDS and not s["c"].get("in_veil")
                    and not undecided(s["c"])                  # 第 13 輪：可能是反光、可能是印刷的，看到幾次都不升成確定的
                    and not _lit_somewhere(s, used_)]
            every = same                                   # 第 13b 輪 Q-033：壓痕當成沒檢查的那一面，只有掃光看到的不拿來升
            same = [s for s in same if _sources(s["c"]) != ["sweep"] or not sweep_partial(R[s["scan"]]["faces"][s["face"]])]
            whole, same = same, [s for s in same if not _white_mark(s["c"]) or any(   # 第 13b 輪 Q-031：排除不了印刷的白色，看到幾次都不升
                t["face"] == s["face"] and _white_mark(t["c"]) and _print_doubt(R[t["scan"]]["faces"][t["face"]], t["c"]) is None for t in same)]
            strong = {s["scan"] for s in same if s["cat"] == "suspect"}   # 每一次的分數都要到 BLOCK_SCORE（很淡的那次不算；切邊上的例外見 _rim_twice）
            n_same = len({s["scan"] for s in same})
            if len(strong) >= PERSIST_SCANS:
                status, promoted = "decisive", True
                text = "%d 次掃描都在同一個位置看到" % len(strong)
            elif strong and _rim_twice(same, used_):
                status, promoted = "decisive", True
                text = "%d 次掃描都在切邊同一個位置看到（%d 次很清楚、%d 次較淡），每一次那裡都沒有反光" % (
                    n_same, len(strong), n_same - len(strong))
            elif len(same) < len(whole) and _repeats(whole, used_):   # 只差在排除不了印刷：疑似，和單次的 art_unknown 同一條路（章的下限照樣算進去）
                white = [s for s in whole if _white_mark(s["c"])]
                top = max(white, key=lambda s: s["c"].get("score", 0.0))
                n_white, why = len({s["scan"] for s in white}), (_print_doubt(R[top["scan"]]["faces"][top["face"]], top["c"]),
                                                                 "官方圖" if top["face"] == "front" else "卡背的基準")
                status = "suspect"
                if same:
                    text = PRINT_MIXED_TEXT % ((n_same, n_white) + why)
                else:
                    c, text = dict(c, art_unknown=True), PRINT_REPEAT_TEXT % ((n_white,) + why)
            elif len(whole) < len(every) and _repeats(every, used_):
                status, text = "suspect", PARTIAL_REPEAT_TEXT % len({s["scan"] for s in every})
            elif any(s["cat"] == "suspect" for s in site):
                n_seen = len({s["scan"] for s in site})
                lit = any(_lit_somewhere(s, used_) for s in site)
                # 第 13 輪修復 L2：可能是反光、可能是印刷的，每一次都夠清楚，不能說「只有 1 次夠清楚」；理由接在後面（下面的 undecided 那一句）
                status, text = "suspect", ("" if n_seen == 1 else "看到 %d 次" % n_seen) if undecided(c) else ("只有 1 次看到，還要確認" if n_seen == 1 else
                                           "看到 %d 次，但這個位置有一次是反光（可能是卡片本身會亮的地方），還要確認" % n_seen if lit else
                                           "看到 %d 次，但只有 %d 次夠清楚（分數到 %.0f），還要確認" % (n_seen, max(len(strong), 1), BLOCK_SCORE))
            else:
                status, text = "suspect", "很淡（分數不到 %.0f）" % BLOCK_SCORE
        if status == "suspect" and not group and undecided(rep["c"]):
            text = "；".join(t for t in (text, GLINT_TEXT if not c.get("art_unknown") else NICK_ART_TEXT) if t)
        glints = {s["scan"] for s in site if undecided(s["c"]) and not s["c"].get("art_unknown")}
        if dec and glints and not group:                    # 第 13 輪修復 L6：別次看得很清楚、有幾次掃光說可能是反光：照算，但要講
            text = "；".join(t for t in (text, "其中 %d 次的掃光影片在光沒照到這裡時看不到這塊白，可能是切邊的反光" % len(glints)) if t)
        if answered and status in ("decisive", "suspect") and not group:   # 第 12 輪 R12-3：講明哪幾次你答了、照沒答的那幾次算
            said = "、".join("%d 次按了「%s」" % (k_, OVER_ZH[a]) for a in ("not", "faint") for k_ in (sum(v_ == a for v_ in answered.values()),) if k_)
            text = "；".join(t for t in (text, ANSWERED_TEXT % (len(answered) + len(seen_in), said, _answered_tail(site, seen_in))) if t)
        others = list(dict.fromkeys(z for s in site for _, z in s.get("beside", ())))
        if others:
            text = "；".join(t for t in (text, "同一個位置別次看到的是%s，種類不一樣，另外列一處" % "、".join(others)) if t)
        # 修復（第 12 輪審查）：只有這一處真的算進去（確定的、疑似）才講「照樣算進去」；別次標了印刷瑕疵的那一處不算，不講
        faint_kept = any(s.get("faint_kept") for s in site) and status in ("decisive", "suspect")
        if faint_kept:                                      # 第 12 輪 R12-1：按了「看不出來」、照片上量得很清楚：照樣算，講一句
            text = "；".join(t for t in (text, FAINT_KEPT_TEXT) if t)
        cand = dict(c, **({"class": "damage"} if promoted else {}))
        ids, label_ids = {}, {}
        for s in site:
            if not s["c"].get("rejected"):                  # 沒列出來的那一筆不是那一次的候選（頁面上沒有它的圖）
                ids.setdefault(s["scan"], []).append(s["c"].get("id"))
            cid = s["c"].get("id")                          # repair4：是傷／不是要標在哪幾個 id（含沒列出來的記號；你自己判的角走角的那一條）
            if isinstance(cid, str) and not cid.startswith(OWNER_PREFIX) and cid not in label_ids.get(s["scan"], []):
                label_ids.setdefault(s["scan"], []).append(cid)
        doubt_in = list(dict.fromkeys(s["scan"] for s in site if s.get("doubt")))
        if doubt_in and not all(s.get("again") for s in site):   # 第 7f 輪：講明哪幾次只是掃光分不出來、因為別次在同一個位置看到才算一次（repair2：全是分不出來的那一處有自己的一句）
            text = "；".join(t for t in (text, "其中%s掃光只是分不出來（反光經過時不是每次都看得到），別次在同一個位置看到，也算看到一次" % "、".join(
                _scan_label(R[sid], order[sid]) for sid in doubt_in)) if t)
        entry = {"key": "%s-%s" % (face, c["where"]) if _rim_corner(c) else "%s-%s-x%03d-y%03d" % (face, c.get("zone"), round(c.get("x_mm", 0) * 10), round(c.get("y_mm", 0) * 10)),
                 "face": face, "zone": c.get("zone"), "where": c.get("where"), "kind": c.get("kind"), "kind_zh": c.get("kind_zh") or KIND_ZH.get(c.get("kind"), ""),
                 "where_zh": c.get("where_zh") or ZH.get(c.get("where"), ""),
                 "x_mm": round(float(c.get("x_mm", 0.0)), 2), "y_mm": round(float(c.get("y_mm", 0.0)), 2), "status": status,
                 "seen_in": seen_in, "not_seen_in": checked, "unseen_in": unseen_in, "best_ppm": round(max(s["ppm"] for s in site), 1),
                 "score": round(max(s["c"].get("score", 0.0) for s in site), 1), "weak": all(s["cat"] == "weak" for s in site),
                 "promoted": promoted, "text": text, "ids": ids, "label_ids": label_ids, "doubt_in": doubt_in,
                 "answered_in": list(answered), "answered_as": dict(answered), "faint_kept": faint_kept,
                 "sure_alone": status in ("decisive", "suspect") and any(bool(_decisive(s["c"], None)) for s in site),
                 # 第 13 輪 R13-1、R13-4：為什麼照片上清楚卻只是疑似："glint"（可能是切邊的反光）、"art"（滿版卡，可能是印刷）、其他 None
                 "undecided": ("art" if c.get("art_unknown") else "glint") if status == "suspect" and not group and undecided(c) else None,
                 "printable": all(printable(s["c"]) for s in site)}   # 網頁照這個放「印刷瑕疵」（伺服器 scan.label 也是照 printable 收）
        if all(s["c"].get("reported") for s in site):       # 第 20 輪 Q-052：頁面寫「你補報的」
            entry["reported"] = True
        if status == "print":                               # 種類寫印刷瑕疵；程式本來看成什麼留在 seen_as
            entry.update(kind="print", kind_zh=PRINT_ZH, seen_as=entry["kind_zh"])
        fold = _fold(site, status, face, used_, order, group)
        cs = [s["c"] for s in site]                         # 第 7e 輪，只收污漬／分不出來的（隔著評級盒的全部只供參考），你標過的不收：
        if fold is None and (group or status == "stain") and not any(s["lab"] for s in site):
            if len(seen_in) == 1 and all(dust_like(x) for x in cs):          # 只有一次看到的小白點，多半是灰塵（DUST_TEXT）
                fold = ("dust", DUST_CARD_TEXT % (order[seen_in[0]], _dust_why(cs)) if len(used_) > 1 else DUST_CARD_ONE % _dust_why(cs), [])
            elif (not group and len(used_) > 1 and all(x.get("in_band_veil") for x in cs)   # 每一次都在邊框白霧反光那一片裡（以前整片遮掉、不列）：
                  and not any(_veil_twin(a, b) for a in site for b in site)):   # 反光的亮點每次位置都不一樣；兩次在同一個位置、一樣大、同一種的是卡上的東西，照列（第 7e 輪審查）
                many, once = (VEIL_PRINT_TEXT, VEIL_PRINT_ONCE_TEXT) if all(x.get("veil_texture") for x in cs) else (VEIL_TEXT, VEIL_ONCE_TEXT)
                fold = ("veil", many % len(seen_in) if len(seen_in) > 1 else once % order[seen_in[0]], [])
        if fold is None and status == "stain" and cs and all(x.get("maybe_print") for x in cs):   # 第 14 輪：官方圖同一個位置也印了白的（scan._rim）
            fold = ("print", PRINT_TEXT, [])
        entry["fold"], entry["fold_text"], entry["fold_by"] = fold if fold else (None, None, [])
        if any(e["key"] == entry["key"] for e, *_ in rows):   # 兩種傷的中心剛好一樣（Q-055）：key 不可以撞名
            entry["key"] += "-2"
        rows.append((entry, cand, c, site))
    for entry, cand, c, site in _attach(rows, group):
        status, fold, face = entry["status"], entry["fold"] and (entry["fold"],), entry["face"]
        if any(s["c"].get("sweep_seen") for s in site):     # 第 23 輪：有一次的掃光影片也看得到就算
            c = dict(c, sweep_seen=True)
        sites_out.append(entry)
        if fold:
            fold_n += 1
            dust_n += fold[0] == "dust"
            veil_n += fold[0] == "veil"
        if status == "decisive":
            sure.append((face, cand))
        elif status == "print":                             # 大小用看得最清楚的那一次量的（糊的照片會把點量大）；這一處只剩同一個點（_split_print）
            prints.append((face, max(site, key=lambda s: s["ppm"])["c"]))
        elif status == "stain":
            stain_n += 0 if fold else 1                     # 依據裡的處數和頁面一樣：收起來的不算在這裡（另外寫一句）
            soft += [(face, s["c"]) for s in site if s["c"].get("doubtful") and s["c"].get("score", 0.0) >= BLOCK_SCORE][:0 if fold else 1]
        elif entry["weak"]:
            weak_n += 0 if fold else 1
            if _rim_corner(c) and c.get("kind") == "whitening":
                weak_c.append((face, c))
        elif status == "suspect" and not group:
            open_.append((face, c))
            loose += [] if fold else [(face, c)]
            fold_open += 1 if fold else 0
            if undecided(c) and not fold:                   # 第 13 輪修復 L1：章的下限把它算進去（收起來的不算）
                unsure_c.append((face, c))
    judged = [f for f in FACES if any(_usable_face((r.get("faces") or {}).get(f)) for _, r in used_)]
    unseen_c, foil_c = [], []
    # 第 12 輪 R12-2：你按了「看不出來」（不算）的角：不寫成「看過，沒有磨白」（下面「看不出來」那一列自己加一筆 status faint）
    faint_c = {(t["face"], t["c"]["where"]) for t in faints if not t.get("overruled") and _rim_corner(t["c"])}
    for f in judged:
        for w in CORNERS:
            if (f, w) in seen_corner:
                continue
            ask = [sid for sid, r in used_ if corner_ask((r.get("faces") or {}).get(f), (r.get("labels") or {}).get(f) or {}, w) is None]
            # 第 13b 輪：說過「不是」的角 status 是 excluded（照你的話排除的），不是 clean（程式看過、沒有）
            # 第 13 輪：程式在這個角量到東西、你按了「不是」的那幾次：不是「看過，沒有磨白」，自己一欄（said_not_in）。那個角有沒有看清楚（chk）照舊，數字都不變
            said = list(dict.fromkeys(t["scan"] for t in nots if t["face"] == f and _rim_corner(t["c"]) and t["c"]["where"] == w))
            tool = [sid for sid, r in used_ if _corner_checked((r.get("faces") or {}).get(f), w)]
            mine = [sid for sid, r in used_ if sid not in tool and _corner_checked((r.get("faces") or {}).get(f), w, owner=True)]
            chk = tool + mine                               # 你看放大圖說「沒有」的也算看過（第 7d 輪）
            looks, own_ = [sid for sid in tool if sid not in said], [sid for sid in mine if sid not in said]
            whys = {next((u.get("why") for u in _unchecked_of(d) if u.get("where") == w), None)
                    for d in ((r.get("faces") or {}).get(f) for _, r in used_) if _usable_face(d)}
            foil = not chk and "foil" in whys and whys <= {"foil", *HIDDEN_TEXT}   # 第 15 輪 L：有一次被蓋住、找不到切邊，別次看過了就算看過（一樣不能說乾淨）
            if not chk and not foil:                        # 滿版閃卡的角（每一次都是程式還不支援）：不是沒看清楚，不算進「可能磨白」（第 5c 輪的規則）
                unseen_c.append((f, w))
            elif foil:                                      # 但一樣沒有人判過：分數只是上限（第 7e 輪 C-1）
                foil_c.append((f, w))
            if chk and (f, w) in faint_c:
                continue
            sites_out.append({"key": "%s-%s" % (f, w), "face": f, "zone": "corner", "where": w, "kind": None, "kind_zh": "",
                              "where_zh": ZH[w], "x_mm": 0.0 if w in ("TL", "BL") else CARD_W_MM, "y_mm": 0.0 if w in ("TL", "TR") else CARD_H_MM,
                              "status": "unseen" if not chk else "excluded" if said else "clean", "seen_in": [], "not_seen_in": looks + own_, "said_not_in": said,
                              "unseen_in": [sid for sid, _ in used_ if sid not in chk], "best_ppm": round(max(
                                  [float(((r.get("faces") or {}).get(f) or {}).get("px_per_mm") or 0.0) for sid, r in used_ if sid in tool] or [0.0]), 1),
                              "score": None, "weak": False, "promoted": False, "fold": None, "fold_text": None, "fold_by": [], "ids": {}, "label_ids": {},
                              "printable": False, "owner_not_in": own_,
                              "askable_in": ask,
                              "text": "；".join((["%d 次掃描看過，沒有磨白" % len(looks)] if looks else []) + (["你看過放大圖，說沒有白邊"] if own_ else [])
                                               + ([SAID_NOT_TEXT % len(said)] if said else []))
                              if chk else FOIL_TEXT if foil
                              else "每一次都隔著評級盒看不清楚，是盒子的關係" if group
                              else "每一次都沒看清楚（反光、背景或太淡），那裡有沒有磨白不知道" + ("：" + ASK_TEXT if ask else "") + ("；" + SAID_NOT_TEXT % len(said) if said else "")})
    for f in FACES:                                         # 第 8 輪 Q-002：沒有一次判得出來的那一面（沒拍、或每一次都沒判）：四個角都算沒看到
        if f in judged:
            continue
        shot = any(f in (r.get("faces") or {}) for _, r in used_)
        for w in CORNERS:
            unseen_c.append((f, w))
            sites_out.append({"key": "%s-%s" % (f, w), "face": f, "zone": "corner", "where": w, "kind": None, "kind_zh": "",
                              "where_zh": ZH[w], "x_mm": 0.0 if w in ("TL", "BL") else CARD_W_MM, "y_mm": 0.0 if w in ("TL", "TR") else CARD_H_MM,
                              "status": "unseen", "seen_in": [], "not_seen_in": [], "unseen_in": [sid for sid, _ in used_], "best_ppm": 0.0,
                              "score": None, "weak": False, "promoted": False, "fold": None, "fold_text": None, "fold_by": [], "ids": {}, "label_ids": {},
                              "printable": False, "owner_not_in": [], "askable_in": [],
                              "text": ("每一次%s都沒有判（照片不合格或糊了），那裡有沒有磨白不知道" if shot else "%s還沒拍，那裡有沒有磨白不知道") % ZH[f]})
    sure_phys = {_corner_of(f, c) for f, c in sure} - {None}
    weak_corners, have = [], set()
    for f, c in weak_c:
        pc = _physical(f, c["where"])
        if pc not in sure_phys and pc not in have:
            weak_corners.append((f, c))
            have.add(pc)
    syn, rep_of, merged_cen = {}, {}, []
    for f in judged:
        fs = [(r["faces"][f]) for _, r in used_ if _usable_face((r.get("faces") or {}).get(f))]
        rep = max(fs, key=lambda d: (measured(used(d)), _own_lines(used(d)), float(d.get("px_per_mm") or 0.0)))   # 第 14 輪：四邊的框線都量到的排在靠一段框、官方圖量的前面，再比清楚
        rep_of[f] = next(sid for sid, r in used_ if (r.get("faces") or {}).get(f) is rep)
        # 第 9 輪 Q-014：每一次各自用 sweep_used 判，結果存在這裡（沒有 frames_used = 照 ok）；沒有一次能用、有格數太少的：留下最多的格數給 dent_text
        thin = [_sweep_frames(d) for d in fs if (d.get("sweep") or {}).get("ok")]
        # 第 10 輪 Q-019：能用的每一次都只掃過一部分（sweep_partial）：留下掃得最多的那一次的比例，整張卡照樣算壓痕沒檢查
        part = [d for d in fs if sweep_partial(d)]
        sw = ({"ok": True} if any(sweep_used(d) and not sweep_partial(d) for d in fs) else
              {"ok": True, "quality": {k: max(part, key=_swept)["sweep"]["quality"].get(k) for k in ("swept_fraction", "foil_fraction", "checkable_fraction")}} if part else
              {"ok": True, "frames_used": max(thin)} if thin else {"ok": False})
        # 第 14 輪 1e：沒有一次量到整圈框線時，每個方向取各次最好的那一級、那一級的中位數（這一次外緣不可靠的方向用別次補），和整張卡置中那一欄同一個算法。
        # 有一次量到整圈的照舊只用那一次
        axes = [c["axes"] for c in (used(d) or {} for d in fs) if c.get("axes")]
        if axes and not _own_lines(used(rep)):
            merged_cen.append(f)
            rep = dict(rep, centering=frameless.settle(rep["centering"], frameless.merge(axes, f == "front")))
        syn[f] = dict(rep, candidates=[], unchecked=[{"where": w, "why": "glare", "text": "沒看清楚"} for g, w in unseen_c if g == f]
                      + [next((v for d in fs for v in _unchecked_of(d) if v["where"] == u["where"] and v["why"] == "foil"), u)   # 被蓋住、找不到切邊的：別次看過了用別次的
                         for u in _unchecked_of(rep) if u.get("why") == "foil" or (rep.get("full_art") and u.get("why") in HIDDEN_TEXT and (f, u["where"]) not in unseen_c)],
                      shots=max(int(d.get("shots") or 1) for d in fs), sweep=sw)
    best = None
    src = None                                              # 隔著評級盒：分數是照哪一次的（第 7f 輪：頁面講「照那一次的估計」，不說「N 次掃描合起來」）
    if group:                                               # 隔著評級盒：不合併，章照最近一次自己估得出分數的那一次
        # 第 7f 輪：最近一次估不出分數時，以前整張卡這一行跟著變「看不出來」，同一頁的預估卻是前一次的（cards.estimate 用最近一次估得出的）：
        # 兩行講的不是同一次。現在兩邊都用最近一次估得出分數的那一次
        own = [(sid, (r.get("verdict") or {}).get("predicted") or {}) for sid, r in used_]
        sid0, p0 = next(((sid, p) for sid, p in reversed(own) if p.get("low") is not None), own[-1])
        pred, src = dict(p0), sid0
        notes.append("隔著評級盒拍的：每一處都只供參考，不合成確定的傷；分數照最近一次估得出分數的那一次（%s）自己的估計" % _scan_when(R[sid0]))
        if slab_once:
            notes.append(SLAB_ONCE_TEXT % slab_once)
    else:
        cap = caps(syn, rules)
        psa = cap["companies"]["PSA"] if cap else None
        corners_unseen = [(f, w) for f, w in unseen_c if _physical(f, w) not in sure_phys]
        pred = predicted(syn, judged, psa, sure, open_, corners_unseen, n_stain=stain_n, n_weak=weak_n,
                         weak_corners=weak_corners, unsupported=foil_zones(syn, judged), prints=prints,
                         n_folded_open=fold_open, n_folded=fold_n - dust_n - veil_n, n_dust=dust_n, n_veil=veil_n,
                         corners_open=corners_unseen + [(f, w) for f, w in foil_c if _physical(f, w) not in sure_phys],
                         shot=[f for f in FACES if f not in judged and any(f in (r.get("faces") or {}) for _, r in used_)], undecided_marks=unsure_c)
        # 收起來、多半是燈光或亮粉的：每一次各自收，這裡取最多的那一次的個數
        likely = max(sum(c.get("not_damage") in LIKELY for d in (r.get("faces") or {}).values() for c in d.get("candidates") or []) for _, r in used_)
        best = best_estimate(syn, judged, psa, sure, loose, weak_corners + soft, stain_n + weak_n + likely, corners_unseen + _edges_unseen(
            [(f, [d for d in ((r.get("faces") or {}).get(f) for _, r in used_) if _usable_face(d)]) for f in judged]), foil_zones(syn, judged), prints, len(used_), rules, pred["worst"])
    one_of = {f: sid for f, sid in rep_of.items() if f not in merged_cen}   # 置中只用一次掃描的那幾面
    cen_note = _centering_spread(used_, order, R, one_of, src, rules)
    if cen_note:
        notes.append(cen_note)
    dents = no_dent_check(syn, judged)                      # 第 8 輪 Q-003：壓痕沒檢查自己一欄，不放在「最低」那一行裡（那一行有角沒判時會拿掉）
    n = len(used_)
    lead = "%d 次掃描合起來" % n if n > 1 else "只有 1 次掃描"
    whole = "照 %s 那一次的估計" % _scan_when(R[src]) if src else lead
    pred["basis"] = ["%s：傷不會自己好，任何一次看得很清楚的傷都算；後來在同一個地方看得一樣清楚卻沒看到的，降成疑似" % lead] + list(pred.get("basis") or [])
    prom = [s for s in sites_out if s["promoted"]]
    if prom:
        notes.append("%d 處單看一次只是疑似，但好幾次掃描都在同一個位置看到，當成確定的：%s" % (
            len(prom), "、".join("%s%s的%s" % (ZH[s["face"]], s["where_zh"], s["kind_zh"]) for s in prom)))
    demoted = [s for s in sites_out if s["status"] == "suspect" and "兩次不一致" in s["text"]]
    if demoted:
        notes.append("%d 處有一次看得很清楚，但另一次在同一個地方看得一樣清楚或更清楚卻沒看到，降成疑似" % len(demoted))
    print_text = pred.get("print_text") if not group else None
    if print_text:
        notes.append(print_text)
    from .sweep import RELIEF_VERSION                       # 第 7f 輪：掃光證據圖的刻度版本不一樣的掃描合在一起時講明（scan.py 的比對同一個規則）
    swept_v = {sid: {((d.get("sweep") or {}).get("quality") or {}).get("relief_version") for d in (r.get("faces") or {}).values()
                     if _usable_face(d) and sweep_used(d)} for sid, r in used_}
    old_v = [sid for sid, vs in swept_v.items() if vs - {RELIEF_VERSION}]
    if len(set().union(*swept_v.values())) > 1:
        notes.append("%s的掃光是舊版算的（量法後來改過），和別次的掃光不是同一種量法：看到的記號照樣合起來算，但強弱不能直接比；"
                     "打開那一次、按「重新計算這一次」，就會用同一種量法" % "、".join(_scan_label(R[sid], order[sid]) for sid in old_v))
    counted = [t for e, _, _, site in rows if e["status"] in ("decisive", "suspect") and not e["fold"] and any(e is x for x in sites_out) for t in site]
    faint_sites = _not_site_list(faints, counted, "faint", (FAINT_SITE_TEXT, FAINT_SITE_KEPT_TEXT))
    # 第 10 輪 K-001：同一處有一次「不是」、一次「看不出來」：只列在「看不出來」那一列（掃光量得到、肉眼看不出來的答案以後定界線用得到，
    # 列成「不是」就丟了這一點）。兩列的 labels 各自只有存著那個值的 id，取消「看不出來」以後那一處照樣出現在「不是」那一列
    # 修復（第 12 輪審查）：照樣算的「看不出來」（overruled）那一列不蓋掉同一處的「不是」：「不是」那一列照樣列出來，看得到、取消得掉
    not_sites = _not_site_list([t for t in nots if not any(_same_site(t, x) for x in faints if not x.get("overruled"))], counted)
    # 修復輪 R1-4：同一個位置在 sites 裡已經有一筆（角那一列、別次看成污漬或按了「是傷」的）：用那一筆的 key 認。
    # 那一筆照樣算進去（確定的、疑似，沒收起來）時這一列也講「照樣算進去」（_same_site 認不出來的：別次按了「是傷」，類別跟著變）
    same_key = lambda row, pre: [x for x in sites_out if x["key"] == row["key"][len(pre):]]
    for rows_, pre, kept_text in ((not_sites, "not-", NOT_SITE_KEPT_TEXT), (faint_sites, "faint-", FAINT_SITE_KEPT_TEXT)):
        for row in rows_:
            if not row["counted"] and any(x["status"] in ("decisive", "suspect") and not x.get("fold") for x in same_key(row, pre)):
                row["counted"], row["text"] = True, kept_text
    for grp, row in zip(_cluster(faints), faint_sites):    # 第 12 輪 R12-1：照片上量得很清楚、照沒標算的那一處：講這一句（不說「那幾次不算」）
        if any(x.get("overruled") for x in grp) and row["counted"]:   # 修復（第 12 輪審查）：只在這一處真的算進去時講；不硬改成算進去（別次標了印刷瑕疵的不算）
            row["text"], row["sure"] = FAINT_SITE_SURE_TEXT, True
    for grp, row in zip(_cluster(faints), faint_sites):    # 沒有別次照樣算進去的「看不出來」那一處，sites 裡也有一筆（status faint，不算進任何數字）
        if row["counted"] or same_key(row, "faint-"):      # sites 裡已經有這個位置的一筆：不再加一筆同一個 key 的
            continue
        ids = {}
        for x in grp:
            if not x["c"].get("rejected"):
                ids.setdefault(x["scan"], []).append(x["c"].get("id"))
        # 第 13 輪修復 L11：同一個角別次按了「不是」：這一列也要講（和沒有磨白的角那一列一樣的 said_not_in）
        said = list(dict.fromkeys(t["scan"] for t in nots if _rim_corner(row) and t["face"] == row["face"] and _rim_corner(t["c"]) and t["c"]["where"] == row["where"]))
        sites_out.append(dict({k: row[k] for k in ("face", "zone", "where", "kind", "kind_zh", "where_zh", "x_mm", "y_mm", "seen_in")},
                              said_not_in=said, text=row["text"] + ("；" + SAID_NOT_TEXT % len(said) if said else ""),
                              key=row["key"][len("faint-"):], status="faint", not_seen_in=[], unseen_in=[], best_ppm=round(max(x["ppm"] for x in grp), 1),
                              score=round(max(x["c"].get("score", 0.0) for x in grp), 1), weak=False, promoted=False, fold=None, fold_text=None, fold_by=[],
                              ids=ids, label_ids={sid: [l["id"] for l in row["labels"] if l["scan"] == sid] for sid in row["seen_in"]}, doubt_in=[],
                              printable=False))
    order_s = {"decisive": 0, "suspect": 1, "print": 2, "stain": 3, "unseen": 4, "excluded": 5, "clean": 5, "faint": 6}
    sites_out.sort(key=lambda s: (order_s[s["status"]], -(s["score"] or 0)))
    out = {"predicted": {k: pred.get(k) for k in ("low", "high", "grade", "text", "worst", "worst_text", "unsupported_text", "centring_text", "print_text", "basis", "ceiling",
                                                   "none_text")},
            "estimate": best, "print_text": print_text, "unchecked_text": dent_text(dents, syn) if dents else None,
            "unchecked_short": dent_short_text(dents, syn) if dents else None,
            "dent_coverage_text": _dent_coverage(used_, judged, R, order), "dent_scope_text": _dent_scope(used_, judged),
            "not_sites": not_sites, "faint_sites": faint_sites, "shade": _shade_list(shades, used_),   # 第 13 輪 R13-2
            "n_scans_used": n, "scans_used": [sid for sid, _ in used_], "sites": sites_out, "notes": notes, "through_slab": group,
            "slab_once": slab_once, "from_scan": src, "from_text": whole if src else None,
            "text": ("%s：%s" % (whole, pred.get("text"))) if pred.get("low") is not None else "%s：%s" % (whole, pred.get("text") or "看不出來"),
            "counts": dict(merged_counts(sites_out), faint=len(faint_sites)), "hint": HINT_ONE_SCAN if n == 1 and not group and sum(
                s["status"] in ("suspect", "stain") for s in sites_out) > HINT_MIN_MARKS else None}
    # 第 11 輪：整張卡的置中（重複掃描合起來，用收到的全部掃描）和第二段黑標檢查。只加這兩欄，上面第一段的讀數不看它們
    from . import blacklabel
    try:
        out["centring"] = blacklabel.card_centring(results, out)
        out["blacklabel"] = blacklabel.stage2(out, results, rules)
        out["centring"].update({"psa_text": None, "split_text": None, "split": None} if group else _centring_vs_psa(out["centring"], R, order, one_of, rules, merged_cen))   # 第 13 輪 Q-029
    except Exception:                  # 第 11b 輪 E-3：第二段出錯不能讓整張卡掉回每一次的摘要（merged_for 接到例外回傳 None）；印出來，不悄悄吞掉
        traceback.print_exc()
        out["centring"] = out["blacklabel"] = None
    return out


HINT_ONE_SCAN = "目前只掃了一次。多掃一次，只有一次看到的記號會收起來一些"
HINT_MIN_MARKS = 5      # 只有一次掃描、疑似加污漬超過這麼多處才提醒（F3）


def merged_counts(sites):
    """整張卡每一種各幾處，網頁每個地方都用這一組（和 app.js 的 mergedCounts、sureGroups 一樣算）：
    decisive＝確定的傷，同一個實體的角正反面都看到磨白或小缺口算一處（照 sureGroups）；suspect、stain＝沒有收起來的；
    folded＝收起來的（只有一次看到、別次看清楚卻沒有；dust＝其中只有一次看到的小白點，第 7e 輪）；unseen＝每一次都沒看清楚的角。隔著評級盒的卡：每一處都是 suspect（網頁寫成只供參考）。
    print＝你標成印刷瑕疵的（第 7c 輪）。"""
    sure, prints = set(), set()
    for s in sites:
        if s["status"] == "decisive":
            rim = s["zone"] == "corner" and s["where"] in CORNERS and s["kind"] in _RIM_KINDS
            sure.add(("corner", _physical(s["face"], s["where"])) if rim else ("site", s["key"]))
        elif s["status"] == "print":                       # 角上的磨白不能標成印刷瑕疵（printable）：一處就是一個 key
            prints.add(s["key"])
    vis = lambda st: sum(1 for s in sites if s["status"] == st and not s.get("fold"))
    return {"decisive": len(sure), "suspect": vis("suspect"), "stain": vis("stain"), "folded": sum(1 for s in sites if s.get("fold")),
            "dust": sum(1 for s in sites if s.get("fold") == "dust"), "unseen": vis("unseen"), "print": len(prints)}


def _own_reason(site):
    """這一處自己的理由（text 去掉 _attach 接在後面的另一面那一句）。"""
    side = site.get("other_side")
    return site["text"][:-len(side) - 1] if side and site["text"].endswith("；" + side) else site["text"]


# 修復（第 12 輪審查）：一次掃描和整張卡比的那一句：這次在那一處量到了、你答了「不是」或不算的「看不出來」
SVC_ANSWERED_TEXT = "%s這次程式量到了、你按了「%s」；別次看得很清楚，整張卡照算"


def scan_vs_card(merged, scan_id, result):
    """一次掃描自己的讀數和整張卡合起來的比：{"differs", "text"}（一句白話）。合約 G 的 card_merge 用。"""
    own = ((result or {}).get("verdict") or {}).get("predicted") or {}
    mine, card_ = own.get("text") or "看不出來", (merged.get("predicted") or {}).get("text") or "看不出來"
    n = merged.get("n_scans_used", 0)
    if scan_id not in merged.get("scans_used", []):
        why = ("隔著評級盒拍的和沒裝盒子拍的不混在一起" if bool(((result or {}).get("slab") or {}).get("in_slab")) != merged.get("through_slab")
               else "這次照片糊了（或沒有一面判得出來），沒有算進整張卡")
        return {"differs": mine != card_, "text": "%s；整張卡 %d 次掃描合起來是 %s" % (why, n, card_)}
    if merged.get("from_scan"):                         # 隔著評級盒（第 7f 輪）：整張卡的分數是照某一次的估計，不是合起來的
        if merged["from_scan"] == scan_id:
            return {"differs": False, "text": "這次自己看是 %s；整張卡的估計就是照這一次" % mine}
        return {"differs": mine != card_, "text": "只看這一次是 %s，整張卡%s是 %s" % (mine, merged["from_text"], card_)}
    if mine == card_:
        return {"differs": False, "text": "這次自己看是 %s，和整張卡 %d 次掃描合起來一樣" % (mine, n) if n > 1 else "這是這張卡唯一的一次掃描"}
    faces = (with_owner(result or {}).get("faces") or {})
    parts = []
    for s in merged.get("sites") or []:
        if s["status"] != "decisive" or scan_id in s["seen_in"]:
            continue
        what = "%s%s的%s" % (ZH[s["face"]], s["where_zh"], s["kind_zh"] or "傷")
        d = faces.get(s["face"]) or {}
        if not _usable_face(d):
            parts.append("這次%s沒有判，%s沒看到" % (ZH[s["face"]], what))
        elif _rim_corner(s) and (d.get("owner_corners") or {}).get(s["where"]) == "not":   # 這次程式沒看清楚、你看放大圖說沒有（第 7e 輪第三次修 R-3）
            parts.append("%s這次程式沒看清楚，你看放大圖說沒有；別次看得很清楚，整張卡照算" % what)
        elif scan_id in s.get("answered_in", []):          # 修復（第 12 輪審查）：這次程式量到了、你答了（不是「這次沒看到」）
            parts.append(SVC_ANSWERED_TEXT % (what, OVER_ZH.get((s.get("answered_as") or {}).get(scan_id), "不是")))
        elif scan_id in s.get("unseen_in", []):
            ppm = float(d.get("px_per_mm") or 0.0)
            own_why = next((u["why"] for u in _unchecked_of(d) if s.get("where") in CORNERS and u.get("where") == s["where"]), None)   # 這個角這次自己沒判的原因（邊上的一處不一定在那條邊沒判的那一段）
            parts.append("%s這次沒看清楚%s" % (what, "（%s）" % _unseen_short(d, own_why) if own_why in UNSEEN_SHORT and own_why != "faint" else
                                              "（這次 %.0f px/mm，看到的那次 %.0f）" % (ppm, s["best_ppm"]) if ppm < s["best_ppm"] - 0.5 else "（反光、背景或太淡）"))
        else:
            parts.append("%s這次沒看到" % what)
        if s["promoted"]:                               # 第 7f 輪：前面已經有括號時接在同一個括號裡（不要兩個括號連在一起）
            p = parts[-1]
            parts[-1] = p[:-1] + "；%s）" % _own_reason(s) if p.endswith("）") else "%s（%s）" % (p, _own_reason(s))
    prom = [s for s in merged.get("sites") or [] if s["promoted"] and scan_id in s["seen_in"]]
    for s in prom:
        # 第 7f 輪：以前直接接整段 text（「…但3 次掃描都在同一個位置看到；正面同一個位置也看得到…」），數字前少一個空格，
        # 另一面那一句也懸在後面。現在先講理由、算確定的，再接另一面那一句，一句講完
        why = _own_reason(s)
        parts.append("%s%s的%s這次只是疑似，但%s%s，算確定的%s" % (ZH[s["face"]], s["where_zh"], s["kind_zh"], " " if why[:1].isdigit() else "", why,
                                                          "，" + s["other_side"] if s.get("other_side") else ""))
    dem = [s for s in merged.get("sites") or [] if s["status"] == "suspect" and "兩次不一致" in s["text"] and scan_id in s["seen_in"]]
    for s in dem:
        parts.append("%s%s這次看到的，後來更清楚的一次沒看到" % (ZH[s["face"]], s["where_zh"]))
    labels = (result or {}).get("labels") or {}
    for s in merged.get("sites") or []:                 # 你在別次標了印刷瑕疵、這次沒標：同一處，不是新的傷（第 7c 輪）
        mine_ids = (s.get("ids") or {}).get(scan_id) or []
        if s["status"] == "print" and mine_ids and not any((labels.get(s["face"]) or {}).get(i) == "print" for i in mine_ids):
            parts.append("%s%s這次看成%s，你在別次標了%s：是同一處，整張卡不算傷" % (
                ZH[s["face"]], s["where_zh"], s.get("seen_as") or "傷", PRINT_ZH))
    tail = "：" + "；".join(parts[:4]) + ("等" if len(parts) > 4 else "") if parts else ""
    return {"differs": True, "text": "只看這一次是 %s，整張卡 %d 次掃描合起來是 %s%s" % (mine, n, card_, tail)}
