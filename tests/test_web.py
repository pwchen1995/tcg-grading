"""網頁（tcg_grader/web）的文字和約定：收藏首頁、卡片預覽、細節、送評、「是同一張嗎？」、評級盒的結果頁、和 iPhone app 的約定（contract F）。

只讀檔案、不開伺服器：釘住卡主看得到的字和 app 依賴的字串，改到它們時要有人看過。"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "tcg_grader" / "web"
JS = (WEB / "app.js").read_text(encoding="utf-8")
CSS = (WEB / "app.css").read_text(encoding="utf-8")
HTML = (WEB / "index.html").read_text(encoding="utf-8")
COL = JS[JS.index("// ================================================================ 收藏："):]   # 收藏那一段（到檔尾）


def fn(name, src=JS):
    """一個 function 的本體（到下一個頂層的 function/const/let 為止）。"""
    m = re.search(r"^(?:async )?function %s\(" % re.escape(name), src, re.M)
    assert m, name
    nxt = re.search(r"^(?:async function|function|const|let) ", src[m.end():], re.M)
    return src[m.start(): m.end() + (nxt.start() if nxt else len(src))]


# ---------------------------------------------------------------- 寫法：沒有 innerHTML、沒有框架、沒有 confirm()
def test_no_innerhtml_no_confirm():
    assert "innerHTML" not in JS
    assert "insertAdjacentHTML" not in JS
    assert "confirm(" not in COL and "alert(" not in COL and "prompt(" not in COL


def test_index_has_no_http_and_only_two_static_files():
    assert "http" not in HTML.replace("http-equiv", "")
    assert "app.js" in HTML and "app.css" in HTML


@pytest.mark.skipif(not shutil.which("node"), reason="沒有 node")
def test_js_parses():
    subprocess.run(["node", "--check", str(WEB / "app.js")], check=True)


# ---------------------------------------------------------------- 路由、底部選單
def test_routes():
    r = fn("route")
    for pat in ["scanPage(m[1], !!m[2])", "historyPage()", "uploadPage(", "cardPage(mc[1], mc[2], mc[3] || null)",
                "detailPage(mc[1], mc[4], mc[5] || null)", "sendPage()", "homePage()"]:
        assert pat in r, pat
    assert "const mc = CARD_RE.exec(hash);" in r
    assert "p[0] === 'history'" in r and "p[0] === 'new'" in r and "p[0] === 'send'" in r


def test_dock():
    assert 'id="tabbar"' not in HTML and "#tabbar" not in CSS
    dock = HTML[HTML.index('<nav id="dock"'):HTML.index("</nav>", HTML.index('<nav id="dock"'))]
    labels = re.findall(r"<span>([^<]+)</span>", dock)
    assert labels == ["收藏", "掃描", "送評"]
    assert 'href="#/"' in dock and 'href="#/send"' in dock
    assert 'id="nav-scan" class="scan" data-scan=""' in dock and 'href="#/new"' in dock
    assert '<div id="drawer"' in HTML and '<div id="scrim"' in HTML
    assert "safe-area-inset" in CSS and "--dock-rise" in CSS


# ---------------------------------------------------------------- 和 iPhone app 的約定（contract F）
def test_native_contract():
    assert "const NATIVE = !!window.TCGNative;" in JS
    ready = fn("nativeReady")
    assert "window.webkit.messageHandlers.tcg.postMessage({ready: true})" in ready
    assert "readySent" in ready                                   # 只說一次
    cap = fn("startCapture")
    assert "location.href = 'tcggrader://capture' + (cardId ? '?card=' + encodeURIComponent(cardId) : '')" in cap
    assert "location.hash = '#/new'" in cap                       # 瀏覽器：網頁上傳
    assert "location.href = 'tcggrader://settings'" in JS
    assert "iframe" not in COL                                    # 不從 iframe 導
    # 首頁畫好以後說 ready；app 傳完照片打開的結果頁也說
    assert "drawHome(d);\n  nativeReady();" in fn("homePage")
    assert "nativeReady();" in fn("scanPage")


def test_scan_buttons_carry_card_only_on_card_page():
    # 底部中間的掃描鈕是「新的一張」；只有卡片預覽的主要按鈕、細節「紀錄」的再掃一次／重拍帶卡片編號
    assert "'data-scan': c.id" in fn("primaryStep") and "'data-scan': c.id" in fn("logTab")
    assert "'data-scan': ''" in fn("drawHome")


# ---------------------------------------------------------------- 首頁
def test_home_one_api_call():
    home = fn("homePage") + fn("drawHome")
    assert home.count("api(") == 1 and "api('/api/cards')" in home


def test_home_texts():
    d = fn("drawHome")
    for t in ["我的收藏", "下一步", "都處理好了，有新卡再掃", "收藏還是空的", "掃第一張卡", "還沒歸位", "是哪一張卡？",
              "不會丟，回答了就放進收藏", "全部掃描紀錄", "匯出 CSV", "不是保證"]:
        assert t in d, t
    assert "d.fact" in d                                          # 刊頭的一句話是伺服器給的（例如「PSA 實際分數 1 筆，還沒校正」）
    assert "demo" not in COL.lower() and "示範" not in COL        # 沒有示範模式、沒有假資料
    assert "loading: 'lazy'" in fn("cardImg")


def test_stamp_words_come_from_server():
    g = fn("gstamp")
    assert "st.text" in g and "st.word" in g                      # 「預估 8–9」「最多 N」都是 cards.py 算的
    t = fn("gridTile")
    assert "slabLabel(c)" in t and "gstamp(c)" in t
    assert "c.own" in fn("drawPreview") and "c.vs" in fn("drawPreview")


# ---------------------------------------------------------------- 卡片頁
def test_card_page_texts():
    # 第 7 輪：卡片頁分成預覽（drawPreview）和細節（drawDetail 的四個分頁；紀錄 = logTab + stageBox）
    d = fn("drawPreview") + fn("primaryStep") + fn("logTab") + fn("stageBox") + fn("marksTab")
    for t in ["這張卡走到哪", "掃描過", "決定", "已寄出", "PSA 回來了", "四個角", "掃描紀錄", "筆記", "整理", "改名", "合併",
              "再掃一次這張卡", "我寄出了", "還沒寄，改回去", "填上標籤的分數", "看這一次的照片", "看細節"]:
        assert t in d, t
    assert [x for x in re.findall(r"\{k: '(\w+)', t: '([^']+)'", JS) if x[0] in ("send", "fix", "skip")] == [
        ("send", "值得送評"), ("fix", "先處理"), ("skip", "不送")]
    assert "前後對照：左右拉中間那條線" in fn("wipeBox")


def test_merge_split_use_drawers():
    m, s = fn("mergeAsk"), fn("splitAsk")
    assert "openDrawer(" in m and "'/merge'" in m and "合併成同一張？" in m and "取消" in m
    assert "openDrawer(" in s and "'/split'" in s and "這次掃的不是這張卡？" in s and "取消" in s


def test_psa_entry():
    p = fn("psaDrawer")
    assert "PSA 回來了：實際幾分？" in p and "標籤上寫幾分？" in p
    assert "V.half && w < 9 ? 0.5 : 0" in p                      # 半分只到 8.5
    assert "證書號碼" in p and "可以不填" in p
    assert "{psa: {grade: g, cert: V.cert || ''}}" in p and "{psa: null}" in p


def test_send_page():
    s = fn("sendPage")
    for t in ["送評", "待決定", "值得送評", "已寄出", "PSA 回來了", "筆實際分數", "沒有拿它調任何門檻"]:
        assert t in s, t


# ---------------------------------------------------------------- 是同一張嗎？
def test_same_card_question():
    s = fn("sameDrawer")
    for t in ["是同一張嗎？", "是這張", "是新的一張", "之後再說", "線索", "先放在首頁的「還沒歸位」，不會丟"]:
        assert t in s, t
    assert "'/assign'" in s and "{card: to.card_id}" in s and "{new: true}" in s
    assert "if (S.place.unplaced && (ask || !sameLater(id))) sameDrawer(st.result);" in fn("scanPage")
    assert "這次掃描還沒放進收藏" in fn("placeBar")


# ---------------------------------------------------------------- 評級盒的結果頁（contract B）
def test_slab_result_page():
    assert "if (vv.state === 'graded' && vv.slab && vv.slab.source === 'label') return sealedStamp(vv.slab);" in JS
    st = fn("sealedStamp")
    assert "'標籤上讀到的'" in st and "sl.tool_text" in st
    assert "const SLAB_REF_TEXT = '隔著評級盒看到的，可能是塑膠上的灰塵、刮痕或反光，只供參考';" in JS
    ls = fn("listSections")
    assert "'隔著評級盒看到的'" in ls and "details" in ls and "open:" not in ls.split("ref-fold")[1][:80]   # 預設收起來
    assert "隔著評級盒量的：誤差比較大" in JS
    assert "'填上標籤的分數'" in fn("heroNotes")
    assert "advice: sealedOf(r) ? null : d.advice" in JS          # 標籤讀到分數的評級盒不叫人重拍
    ph = fn("photoSection")
    assert "r.capture" in ph and "px/mm" in ph


def test_no_real_cert_numbers_in_code():
    # 卡主的證書號碼不能出現在程式或測試裡
    # 測試裡要一個證書號碼時一律用 123456789（不是任何人的號碼）
    for src in (JS, HTML, CSS, Path(__file__).read_text(encoding="utf-8")):
        assert [n for n in re.findall(r"\b1\d{8}\b", src) if n != "123456789"] == []


# ================================================================ 第 6 輪修（審查找到的）：在 node 裡跑頁面上的純函式
def src(name):
    """頂層 function 或 const 的原始碼（到下一個頂層宣告為止）。"""
    m = re.search(r"^(?:(?:async )?function %s\(|const %s = )" % (re.escape(name), re.escape(name)), JS, re.M)
    assert m, name
    nxt = re.search(r"^(?:async function|function|const|let|//) ", JS[m.end():], re.M)
    return JS[m.start(): m.end() + (nxt.start() if nxt else len(JS))]


def have(n):
    return re.search(r"^(?:(?:async )?function %s\(|const %s = )" % (re.escape(n), re.escape(n)), JS, re.M)


ASK_NAMES = ["?SLAB_FAINT_WHY", "?ASK_WORD", "?OWN_WORD", "?ASK_TIP", "?ASK_LOOK", "?ASK_GLARE_LOOK", "?askGlare", "?askOf", "?cornerUrl", "?SKIP_OF", "?skipOf", "?FOIL_TIP",
             "?DO_NOW", "?newMask", "?ceilOf", "?ceilCorners"]   # 第 7d 輪：程式沒判的角；第 7e 輪：現在可以做的、照片新的遮罩、分數只是上限時讓它確定的角


# 第 8 輪加的小函式：拿出來的函式用到它們時一起拿（放在前面、不重複）
DEPS = {"predOf(": ("ceilOf", "predOf"), "VS_MARK": ("VS_MARK",), "wasEst(": ("upTo", "bareOf", "LIVE_EST", "slabWas", "wasEst", "wasLabel"),
        "wasLabel(": ("upTo", "bareOf", "LIVE_EST", "slabWas", "wasEst", "wasLabel"), "whyLine(": ("whyLine",), "labelRes(": ("labelRes",),
        "freshCard(": ("freshCard",), "notSites(": ("notSites",), "SWEEP_MIN_FRAMES": ("SWEEP_MIN_FRAMES",),   # 第 9 輪
        # 第 10 輪：「看不出來」認不認得、取消前重讀的兩種、「最多 10」、卡的短標籤
        "faintOk(": ("faintOk",), "reliefTodo(": ("faintOk", "RELIEF_TODO", "RELIEF_TODO_OLD", "reliefTodo"), "faintSites(": ("notSites", "faintSites"),
        "OVER_WORD": ("OVER_WORD",), "FAINT_HELP": ("FAINT_HELP",), "FAINT_NOTE": ("FAINT_NOTE",), "upTo(": ("upTo",), "bareOf(": ("bareOf",),
        "psaText(": ("upTo", "bareOf", "psaText"), "phraseOf(": ("phraseOf",), "cardLabel(": ("cardLabel",), "cardWho(": ("cardLabel", "cardWho"),
        "identityBox(": ("ID_HOW", "ID_HOW_PIC", "ID_UNKNOWN", "GAME_WORD", "ID_NOT_FOUND", "hostOf", "linkOf", "identityBox"),
        "ver(": ("VER", "ver"), "VER[": ("VER",),                                     # 第 17 輪：圖的網址後面的記號
        # 第 12 輪：照你標的畫一次掃描的角（labOf、zoneOff）、照樣算的「看不出來」（faintKept、sureAlone）
        "labOf(": ("RIM_KINDS", "faintKeptOf", "faintKept", "labOf"), "zoneOff(": ("RIM_KINDS", "faintKeptOf", "faintKept", "labOf", "zoneOff"),
        "faintKept(": ("faintKeptOf", "faintKept"), "faintKeptOf(": ("faintKeptOf",), "sureAlone(": ("sureAlone",), "OFF_WORD": ("OFF_WORD",), "OFF_TEXT": ("OFF_TEXT",),
        "FAINT_HELP_SURE": ("FAINT_HELP_SURE",), "FAINT_UNDO": ("FAINT_UNDO",),
        "gateLine(": ("gateLine",), "cardCentring(": ("cardCentring",),
        # 第 13 輪：可能是反光／印刷（還沒確認）、卡邊的影子、你按了「不是」的角、卡的種類
        "undecOf(": ("UNDEC_WORD", "undecOf"), "UNDEC_WORD": ("UNDEC_WORD",), "isShade(": ("isShade",), "SHADE_RE": ("SHADE_RE",), "candGlyph(": ("UNDEC_WORD", "undecOf", "isShade"),
        "candWord(": ("UNDEC_WORD", "undecOf", "isShade"), "isStrong(": ("UNDEC_WORD", "undecOf"), "zoneUndec(": ("RIM_KINDS", "faintKeptOf", "faintKept", "labOf", "UNDEC_WORD", "undecOf", "zoneUndec"),
        "saidSite(": ("notSites", "saidSite"), "shadeSites(": ("shadeSites",), "GAME_WORD": ("GAME_WORD",),
        # 第 13b 輪：影子按了「是傷」照原本的種類、看不出是哪一種卡、讀到的卡不一樣
        "ownerKind(": ("ownerKind",), "GAME_NONE": ("GAME_NONE",), "conflictLine(": ("conflictLine",),
        # 第 14 輪：每個方向自己的置中、掃光影片在卡邊多看到的
        "openAxes(": ("openAxes",), "rung(": ("RUNG", "rung"), "capsOpen(": ("capsOpen",), "wayLine(": ("RUNG", "USE_WORD", "wayLine"), "axisRows(": ("RUNG", "USE_WORD", "axisRow", "axisRows"), "rimSection(": ("rimSection",),
        # 第 23 輪：一定給的那個分數
        "estOf": ("estOf",), "trustOf(": ("trustOf",), "estLines(": ("estLines",)}   # 第 11 輪：細節「傷痕」最上面黑標檢查沒有跑的那一行、「置中」最上面整張卡合起來的


def with_deps(names, stubs=""):
    out = []
    for n in names:
        body = src(n)
        for key, deps in DEPS.items():
            if key in body:
                out += [d for d in deps if d != n and d not in out and d not in names and not re.search(r"\b(const|function) %s\b" % d, stubs)]
        if n not in out:
            out.append(n)
    return out


def run_js(names, body, stubs=""):
    """把幾個頁面上的函式拿出來，配上假的依賴，在 node 裡跑 body（最後一個運算式的值用 JSON 印出來）。"""
    names = with_deps([n.lstrip("?") for n in names if not n.startswith("?") or have(n[1:])], stubs)      # ? = 可有可無（見 run_async）
    code = stubs + "\n" + "\n".join(src(n) for n in names) + "\nconsole.log(JSON.stringify((() => {" + body + "})()));"
    out = subprocess.run(["node", "-e", code], check=True, capture_output=True, text=True).stdout
    return __import__("json").loads(out)


needs_node = pytest.mark.skipif(not shutil.which("node"), reason="沒有 node")


def test_board_is_a_three_across_grid_or_a_list():
    # 第 7 輪（卡主：「收藏裡可以做九宮格或是 list」）：以前照每一組幾張換排法（大卡／小格子），現在固定三欄九宮格或清單
    assert "boardLayout" not in JS
    d = fn("drawHome")
    assert "gridTile" in d and "listRow" in d and "homeView()" in d
    assert last_decl(".gwrap", "grid-template-columns") == "repeat(3,minmax(0,1fr))"


REAL_STUBS = """
const S = {place: null};
""" 


@needs_node
def test_real_grade_has_one_source_the_card():
    # 審查：卡片上填了 PSA 6，結果頁還寫「實際分數 —」；結果頁自己的表格又另存一個分數。放進卡片的掃描只看卡片上的分數
    names = ["verdictOf", "realOf"]
    case = lambda place, r: run_js(names, "S.place = %s; return realOf(%s);" % (place, r), REAL_STUBS)
    card = "{id: 'c001', no: 1, name: 'Testmon'}"
    raw = "{verdict: {}, grade: {}}"
    legacy = "{verdict: {}, grade: {psa: 8, company: 'PSA'}}"
    label = "{verdict: {state: 'graded', slab: {source: 'label', grade: 10, grader: 'PSA'}}, grade: {}}"
    assert case("{card: %s, full: {psa: {grade: 6, source: 'typed', grader: 'PSA'}}}" % card, raw)["text"] == "6"
    # 卡片沒有分數：這一筆以前單獨填過的舊分數不算（不會同一張卡兩個分數）
    g = case("{card: %s, full: {psa: null}}" % card, legacy)
    assert g["text"] == "—" and g["grade"] is None
    # 標籤讀到 10，但使用者在卡片上改成 9：以卡片為準
    assert case("{card: %s, full: {psa: {grade: 9, source: 'typed'}}}" % card, label)["text"] == "9"
    # 卡片讀不到：不說「還沒有」
    g = case("{card: %s, full: null}" % card, raw)
    assert g["text"] == "?" and g["unknown"] is True
    # 還沒歸位：照舊看這一筆自己的（標籤，或單筆填的分數）
    assert case("{card: null}", label)["text"] == "10" and case("{card: null}", label)["source"] == "label"
    assert case("{card: null}", legacy)["text"] == "8"
    assert case("{card: null}", raw)["text"] == "—"
    # 08 段：放進卡片了就連到卡片頁的抽屜改分數，單筆的 /grade 表格只在還沒歸位時出現
    gs = fn("gradeSection")
    assert "if (!card && re.source !== 'label')" in gs and gs.count("gradeForm(r)") == 1
    assert "'#/card/' + card.id + '/psa'" in gs and "'/grade'" not in gs
    assert "realOf(r).text" in fn("chipsRow") and "r.grade || {}" not in fn("chipsRow")
    assert "S.place.full = await api('/api/card/' + S.place.card.id)" in fn("scanPage")
    # 紀錄頁：放進卡片的掃描顯示卡片的分數、連到卡片頁；單筆表格只給還沒歸位的
    hp = fn("historyPage")
    assert "api('/api/cards')" in hp and "'#/card/' + c.id + '/psa'" in hp
    assert hp.index("c ? (c.psa") < hp.index("gradeForm(s, true)")
    assert "筆填了實際分數" not in hp


@needs_node
def test_collection_shows_the_worst_line_like_the_result():
    # 審查：結果頁寫「疑似的也算進去：最低 5」，卡片頁和首頁只寫「預估 6–7」，收藏比結果樂觀
    names = ["scansOf", "doneOf", "bestScan", "worstOf"]
    scan = lambda sid, usable, worst: "{id: '%s', created: '2026-01-0%s 10:00:00', status: 'done', usable: %s, predicted: {low: 6, high: 7, text: '6–7', worst_text: %s}}" % (
        sid, sid[-1], "true" if usable else "false", "'疑似的也算進去：最低 5'" if worst else "null")
    body = """const est = {kind: 'range', lo: 6, hi: 7, text: '6–7'};
      return [
        worstOf({estimate: est, psa: null, scan_list: [%s, %s]}),
        worstOf({estimate: est, psa: null, scan_list: [%s, %s]}),
        worstOf({estimate: est, psa: {grade: 6}, scan_list: [%s]}),
        worstOf({estimate: {kind: 'cap', hi: 7}, psa: null, scan_list: [%s]}),
      ];""" % (scan("s1", True, False), scan("s2", True, True), scan("s1", True, True), scan("s2", False, False),
               scan("s1", True, True), scan("s1", True, True))
    got = run_js(names, body)
    assert got[0] == "疑似的也算進去：最低 5"      # 預估用的是最近一次判得出來的那次，最低也用那一次
    assert got[1] == "疑似的也算進去：最低 5"      # 最近一次糊了：還是用判得出來的那次
    assert got[2] is None and got[3] is None       # 有實際分數、或只有上限時不寫
    assert "const worst = worstOf(c);" in fn("drawPreview") and "worst = worstOf(c)" in fn("listRow")


@needs_node
def test_corners_through_a_slab_are_reference_only():
    # 審查：評級盒裡的 PSA 10，結果頁寫「右下 有一點白」「上邊 1.8 mm 磨白長度」；卡片頁寫「隔著盒子，只供參考」
    stubs = """
const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};
const STRONG = 3, FOIL_WHY = 'x';
const SLAB_CORNER_TEXT = '隔著盒子，只供參考';
const zoneSkip = (st) => (st.skip || null), zoneScore = () => 5, isSure = () => false, isNick = () => false, skipTip = () => '換個角度';
const fix = (v, n) => Number(v).toFixed(n);
"""
    body = """const z = {whitened_mm: 1.8}, d = (slab) => ({in_slab: slab, candidates: [], zones: {corners: {TL: z, TR: z, BR: z, BL: {whitened_mm: 0, skip: '反光'}}}});
      return [cornerStatus(d(true), null, 'front'), cornerStatus(d(false), null, 'front')];"""
    slab, raw = run_js(ASK_NAMES + ["cornerStatus"], body, stubs)
    for k in ("TL", "TR", "BR"):
        assert slab[k]["k"] == "slab" and slab[k]["score"] == 0 and "mm" not in slab[k]["text"]
        assert raw[k]["k"] == "dmg" and "1.8 mm" in raw[k]["text"]
    assert slab["BL"]["k"] == "unk"                                 # 沒檢查的照實說沒檢查
    led = fn("ledger")
    assert "if (d.in_slab) return h('td', {class: 'seen'}, glyph('ref'), h('span', {}, '只供參考')" in led
    assert "'隔著盒子，只供參考'" in JS and ".crop.k-slab" in CSS and ".ctile.k-slab" in CSS
    assert "d.in_slab ? h('small', {}, '隔著評級盒拍的" in fn("cornerStrip")


def test_slab_reason_rows_are_not_unchecked_areas():
    # 審查：「評級盒標籤上讀到：PSA 10」那一行畫成斜線的「沒檢查」記號、寫「看沒檢查的地方」
    rs = fn("reasonsSection")
    assert "slab: 'slab', slab_ref: 'ref'" in rs
    assert "'標籤上讀到的'" in rs and "'本程式自己估的，只拿來和標籤比'" in rs and "'隔著盒子看到的・只供參考，不算傷'" in rs
    assert "if (x.kind === 'slab')" in rs and "jump('#sec-ref')" in rs
    assert "SUB[x.kind] ? SUB[x.kind](x)" in rs                    # 有自己的字就不會落到「看沒檢查的地方」
    assert "kind === 'slab'" in fn("glyph")


def test_home_fact_does_not_deny_a_graded_ten():
    d = fn("drawHome")
    assert "'還沒鑑定的卡裡，沒有一張有機會 10'" in d and "'已有 ' + g10 + ' 張 PSA 10'" in d
    assert "c.psa && c.psa.grade >= 10" in d


def test_tray_and_next_step_open_the_question():
    # 審查：「1 次掃描還沒歸位：是哪一張卡？」打開結果頁最上面，問題在 1180 px 下面
    d = fn("drawHome")
    assert "a.kind === 'tray'" in d and "a.href + '/ask'" in d
    assert "href: '#/scan/' + s.id + '/ask'" in d
    assert r"/^#\/scan\/([0-9a-f-]+)(\/ask)?$/" in fn("route")
    sp = fn("scanPage")
    assert "history.replaceState(null, '', '#/scan/' + id)" in sp   # 問過一次，重新整理不再自動問


# ================================================================ 第 6b 輪（web）：每一個都先重現，修之前這些測試會失敗
FAKE_DOM = """
const h = (tag, attrs, ...kids) => { const n = {tag, attrs: Object.assign({}, attrs || {}), kids: kids.flat(3).filter((k) => k != null && k !== false), listeners: {},
  addEventListener(t, f) { this.listeners[t] = f; }, setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k]; },
  set textContent(v) { this.kids = [String(v)]; }, get textContent() { return txt(this); } }; return n; };
const svg = (tag, attrs) => ({tag, attrs: attrs || {}, kids: [], append(...k) { this.kids.push(...k); }});
const icon = (name) => ({tag: 'icon', attrs: {name}, kids: []});
const glyph = (k) => ({tag: 'glyph', attrs: {k}, kids: []});
const txt = (n) => (n == null ? '' : typeof n === 'object' ? (n.kids || []).map(txt).join('') : String(n));
const find = (n, pred, out = []) => { if (n && typeof n === 'object') { if (pred(n)) out.push(n); (n.kids || []).forEach((k) => find(k, pred, out)); } return out; };
const cls = (n) => String((n.attrs || {}).class || '');
"""


def run_async(names, body, stubs=""):
    # 名字前面加 ? 的是可有可無的（舊版沒有它也照樣跑，失敗在行為上，不是找不到名字）
    have = lambda n: re.search(r"^(?:(?:async )?function %s\(|const %s = )" % (re.escape(n), re.escape(n)), JS, re.M)
    names = with_deps([n.lstrip("?") for n in names if not n.startswith("?") or have(n[1:])], stubs)
    code = FAKE_DOM + stubs + "\n" + "\n".join(src(n) for n in names) + \
        "\n(async () => {" + body + "})().then((v) => console.log(JSON.stringify(v)));"
    out = subprocess.run(["node", "-e", code], check=True, capture_output=True, text=True).stdout
    return __import__("json").loads(out)


def last_decl(selector, prop):
    """CSS 裡最後一個寫到 selector 的 prop 的值（後寫的蓋掉先寫的；只看完全一樣的 selector）。"""
    val = None
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)):
        if selector in [s.strip() for s in sel.split(",")]:
            for k, v in re.findall(r"([\w-]+)\s*:\s*([^;]+)", body):
                if k == prop:
                    val = v.strip()
    return val


STAMP_NAMES = ["STATE_ICON", "?CERT_RE", "?certMask", "numText", "stamp", "?ceilOf", "?readText", "verdictStamp", "sealedStamp"]


@needs_node
def test_w1_headline_never_squeezed_beside_the_stamp():
    # 審查：Umbreon 的結果頁 375 px 寬，長標題被章擠成一行四個字。標題至少排得下約 12 個全形字，放不下就讓章換到下一行
    assert last_decl(".verdict", "flex-wrap") == "wrap"
    basis = last_decl(".verdict .headline", "flex")
    assert basis and basis.split()[-1] == "12em", basis
    assert last_decl(".verdict .headline", "min-width") == "min(12em,100%)"


@needs_node
def test_w2_cross_sits_beside_the_verdict_line():
    # 審查：滿版卡的章，✕ 在「正面的邊和角沒有算進去」旁邊，不在「上不了 PSA 10」旁邊
    body = """
      const parentOfIcon = (st) => find(st, (n) => (n.kids || []).some((k) => k && cls(k) === 'stamp-ico'))[0];
      const a = verdictStamp({state: 'no10', state_text: '上不了 PSA 10', predicted: {low: 8, high: 9, text: '8–9',
        unsupported_text: '正面的邊和角沒有算進去：沒有記號不代表乾淨'}});
      const b = verdictStamp({state: 'insufficient', state_text: '照片不足以判斷', predicted: {low: null, text: '看不出來'}});
      const c = verdictStamp({state: 'check', state_text: '要先確認'});
      return [txt(parentOfIcon(a)), txt(parentOfIcon(b)), txt(parentOfIcon(c)), find(a, (n) => cls(n) === 'stamp-ico').length];"""
    a, b, c, n = run_async(STAMP_NAMES, body)
    assert "上不了 PSA 10" in a and "不代表乾淨" not in a and "8–9" not in a
    assert "照片不足以判斷" in b and "推不出分數" not in b
    assert c == "要先確認"
    assert n == 1


@needs_node
def test_w3_unknown_scan_says_so_at_once():
    # 審查：#/scan/<不存在> 伺服器回 404「沒有這筆掃描」，頁面卻寫「連不上 Mac，自動重試中」重試 10 次
    stubs = """
let app = {kids: []}, timer = null, retries = 0, lastHash = '', readySent = false;
const S = {place: null};
const location = {hash: '#/scan/deadbeef-0000'};
const history = {replaceState() {}};
const put = (el, ...k) => { el.kids = k.flat(3).filter((x) => x != null && x !== false); };
const setTimeout = () => { retries++; return 1; };
const nativeReady = () => {}, show = () => {}, sameDrawer = () => {}, sameLater = () => false;
const errBox = (e) => h('div', {class: 'err'}, e.error, e.advice || '');
const cropCorners = () => [];
let answer = null;
const api = async () => { throw answer; };
"""
    body = """
      answer = {error: '沒有這筆掃描', advice: '回到首頁重新開始', status: 404};
      scanPage('deadbeef-0000');
      await new Promise((r) => global.setTimeout(r, 20));
      const page404 = txt(app), r404 = retries, back = find(app, (n) => n.tag === 'a' && n.attrs.href === '#/').length;
      retries = 0;
      answer = {error: '連不上 Mac', advice: '確認 Wi-Fi'};
      scanPage('deadbeef-0000');
      await new Promise((r) => global.setTimeout(r, 20));
      return {page404, r404, back, offline: txt(app), rOff: retries};"""
    got = run_async(["?scanOut", "progressView", "?arriving", "scanPage"], body, stubs + "const backBtn = () => null;\n")
    assert "沒有這筆掃描" in got["page404"] and "連不上" not in got["page404"] and "重試" not in got["page404"]
    assert got["r404"] == 0 and got["back"] == 1 and "回我的收藏" in got["page404"]
    assert got["rOff"] == 1 and "自動重試中" in got["offline"]           # 伺服器沒回答：照舊自動重試


@needs_node
def test_w3_api_errors_carry_the_http_status():
    stubs = """
const fetch = async () => ({ok: false, status: 404, json: async () => ({error: '沒有這筆掃描'})});
"""
    got = run_async(["api"], "try { await api('/api/scan/x'); } catch (e) { return e; }", stubs)
    assert got == {"error": "沒有這筆掃描", "status": 404}


@needs_node
def test_w4_slab_without_label_says_estimated_through_the_slab():
    # 審查：評級盒的標籤沒讀到（slab.source = geometry），章上的「PSA 6–7」看起來像一般的預測
    body = """
      const st = verdictStamp({state: 'no10', state_text: '上不了 PSA 10', slab: {source: 'geometry'},
        predicted: {low: 6, high: 7, text: '6–7', through_slab: true}});
      const raw = verdictStamp({state: 'no10', state_text: '上不了 PSA 10', predicted: {low: 6, high: 7, text: '6–7'}});
      return [txt(st), st.attrs['aria-label'], txt(raw)];"""
    st, aria, raw = run_async(STAMP_NAMES, body)
    assert "隔著評級盒估的" in st and "隔著評級盒估的" in aria
    assert "隔著評級盒" not in raw
    # 看起來像在盒子裡、但不是評級盒（faces.<face>.holder）：置中照樣有「誤差比較大」的框
    cs = fn("centeringSection")
    assert "(d.in_slab || d.holder) && a && (a.warnings || []).length" in cs and "外面好像有一層塑膠殼" in cs


def test_w5a_send_table_and_lane_words():
    s = fn("sendPage")
    assert "盒子外估" not in JS
    # 第 8 輪審查 R2-2：「PSA 回來了」那一欄的估計是當初存下來的（w.frozen：「當初」），沒有存的照舊寫「預估」，下面另有一行講是現在的程式算的
    assert "'隔著盒子估' : w.frozen ? '當初' : '預估') + '→' + (c.psa.source === 'label' ? '標籤' : '實際')" in s
    heads = re.findall(r"h\('th', \{\}, '([^']*)'\)", s)
    assert heads == ["本程式估", "實際", "對照"]                    # 沒有空白的欄名；卡名自己一行（colspan）
    assert "colspan: 3" in s
    assert last_decl(".calib table", "table-layout") == "fixed"


@needs_node
def test_w5b_timeline_uses_the_home_stamp_and_word():
    # 審查：首頁是黃色的「預估 8–9」，卡片頁的時間軸是紅色 ✕ 的「PSA 8–9（預測）」
    body = """
      const one = (s) => { const n = scanMark(s); return {cls: cls(n), text: txt(n)}; };
      return [one({predicted: {low: 8, high: 9, text: '8–9'}}), one({predicted: {low: 6, high: 7, text: '6–7'}}),
              one({predicted: {low: 10, high: 10, text: '10'}}), one({predicted: {low: null, text: '看不出來'}}),
              one({predicted: {low: null}, label: {grader: 'PSA', grade: 10.0}})];"""
    got = run_async(["binOf", "?ceilOf", "scanMark"], body)
    assert got[0] == {"cls": "gst tl-gst k-9", "text": "預估8–9"}
    assert got[1]["cls"] == "gst tl-gst k-8" and got[2]["cls"] == "gst tl-gst k-10"
    assert got[3]["cls"] == "gst tl-gst k-q" and "?" in got[3]["text"]
    assert got[4]["text"] == "PSA 標籤10"
    assert "（預測）" not in JS
    assert "scanMark(s)" in fn("logTab") and "scanMark(s)" in fn("historyPage")


@needs_node
def test_w5c_unjudged_corners_say_the_real_reason():
    # 審查：滿版卡的正面四個角（看過、不能說乾淨）、評級盒背面（照片沒過解析度門檻）都寫成「看不清楚」
    stubs = """
const FACE = {front: '正面', back: '背面'};
const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};
const CWORD = {dmg: '磨白', weak: '輕微', unk: '看不清楚', ok: '沒有磨白', slab: '隔著盒子，只供參考'};
"""
    body = """
      const all = (o) => ({TL: o, TR: o, BR: o, BL: o});
      const foil = {k: 'unk', why: 'foil'};
      return [cornerSum('front', all(foil), false), cornerWord(foil),
              cornerSum('back', all({k: 'unk'}), false), cornerWord({k: 'unk'}),
              cornerSum('back', all({k: 'unk'}), true),
              cornerSum('front', {TL: {k: 'unk', why: 'glare'}, TR: {k: 'ok'}, BR: {k: 'dmg', score: 4}, BL: {k: 'ok'}}, false)];"""
    got = run_async(["UNK_WORD", "cornerWord", "cornerSum"], body, stubs)
    for t in got:
        assert "看不清楚" not in t, t
    assert "沒有記號不代表乾淨" in got[0] and "重拍" not in got[0] and got[1] == "不能說乾淨"        # 第 14 輪 F-7
    assert "再拍" not in got[2] and "重拍" not in got[2] and got[3] == "沒有判"
    assert "照片糊了" in got[4]
    assert got[5] == "正面：右下角磨白（1 個角被反光擋住）"
    assert "cornerSum(f, cc[f]" in fn("logTab") and "cornerWord({k: 'unk', why:" in fn("marksTab")
    leg = fn("exLegend")
    assert "滿版卡的邊和角：看過了，很淡的磨白可能看漏，沒有記號不代表乾淨" in leg


def test_w5d_tappable_notes_are_44px():
    assert last_decl(".hn", "min-height") == "44px"
    assert last_decl(".tl-main a", "min-height") == "44px"
    assert last_decl(".cert-mask::after", "height") == "44px"


@needs_node
def test_w6_cert_number_shows_only_the_last_four():
    # 審查：證書號碼在首頁、卡片頁、評級盒結果頁整個印出來，截圖分享就外流
    body = """
      const line = h('p', {}, numText('評級盒標籤上讀到：PSA GEM MT 10，證書 123456789'));
      const plain = h('p', {}, certText('評級盒標籤上讀到：PSA GEM MT 10，證書 123456789；本程式隔著盒子估：看不出來'));
      const before = [txt(line), txt(plain), JSON.stringify(find(line, () => true).map((n) => n.attrs))];
      const btn = find(line, (n) => cls(n).includes('cert-mask'))[0];
      btn.listeners.click({preventDefault() {}, stopPropagation() {}});
      return before.concat([txt(line), btn.attrs['aria-pressed']]);"""
    shown, plain, attrs, opened, pressed = run_async(["CERT_RE", "certMask", "certText", "numText"], body)
    assert "123456789" not in shown and "證書 ⋯6789" in shown
    assert "123456789" not in plain and "證書 ⋯6789；本程式" in plain
    assert "123456789" not in attrs                                   # 也不放在屬性裡（aria-label 只講末四碼）
    assert "123456789" in opened and pressed == "true"                # 點一下才顯示
    hp = fn("historyPage")
    assert "certMask(cert)" in hp and "'№ ' + cert" not in hp
    assert "certText(vv.reason)" in fn("limitsSection")


def test_w7_follows_the_server_changes():
    # 伺服器第 6b 輪：放進卡片的掃描填分數記在卡片上（回 card_id）；/api/cards 分開「全部算完的」和「還沒歸位」；沒有掃描的卡可以刪
    gf = fn("gradeForm")
    assert "if (j && j.card_id)" in gf and "'#/card/' + j.card_id" in gf
    assert "d.n_unplaced ? '（' + d.n_unplaced + ' 次還沒歸位）'" in fn("drawHome")
    da = fn("deleteAsk")
    assert "'/api/card/' + c.id + '/delete'" in da and "openDrawer(" in da and "取消" in da and "救不回來" in da
    assert "!c.scans.length ? h('button'" in fn("logTab") and "deleteAsk(c)" in fn("logTab")


# ================================================================ 第 6b 輪複查：已經鑑定過的評級盒不叫人重拍
GRADED_STUBS = """
const S = {all: {}, place: null, face: 'front', redrawLists() {}};
const PACKS = {};
const STRONG = 3;
const SLAB_REF_TEXT = '隔著評級盒看到的，可能是塑膠上的灰塵、刮痕或反光，只供參考';
const SLAB_CORNER_TEXT = '隔著盒子，只供參考';
const numText = (t) => t, certText = (t) => t, capText = () => null, goTo = () => {}, meter = () => null;
const secHead = (no, title, aside) => h('div', {class: 'sec-head'}, no, title, aside);
const errBox = (e) => h('div', {class: 'err'}, e.error, e.advice);
const cand = () => null, findRow = () => null, isSure = () => false, isNick = () => false;
const fix = (v, n) => Number(v).toFixed(n);
"""
GRADED_NAMES = ASK_NAMES + ["FACE", "SIDE", "CORNER", "notYet", "pct", "verdictOf", "sealedOf", "?gradedOf", "FOIL_WHY", "measuredCen", "?SLAB_OUTER_WHY", "?FAINT_WHY", "?FAINT_DE", "zoneSkip",
                "hasVideo", "LONG_TIP", "NOPACK_TIP", "PACK_FAILED", "packLoaded", "packFailed", "skipTip", "glareTip", "tipNode", "?tipAfter",
                "zoneScore", "cornerStatus", "?noPackNote", "?noPack", "?dragHint", "exLegend", "ledger", "limitsSection", "?RELIEF_TODO", "?stainAdvice", "listSections", "?offCeil", "heroNotes"]
GRADED_R = """
const z = (o) => Object.assign({whitened_mm: 0, judged_fraction: 1, outer_unjudged_fraction: 0.1}, o);
const graded = (on) => ({id: 'x', verdict: on ? {state: 'graded', headline: '已經鑑定過：PSA 10（標籤上讀到的）', slab: {source: 'label', grade: 10, grader: 'PSA'},
    reasons: [{kind: 'slab', text: '評級盒標籤上讀到：PSA GEM MT 10，證書 123456789'},
              {kind: 'unchecked', face: 'back', text: '背面沒有判：解析度不夠（20 px/mm）。不影響標籤上的分數；想讓本程式自己估一個分數來和標籤對照，可以再拍一張近一點的背面，不拍也可以'}],
    note_items: [{kind: 'unchecked', text: '背面沒有判：解析度不夠（20 px/mm）'},
                 {kind: 'unchecked', text: '沒有檢查到的地方：正面的左上角、左邊被反光或閃膜擋住；正面的右上角最外圈和背景分不開。那裡有沒有白邊不知道，不是沒有'},
                 {kind: 'unchecked', text: '正面有 12% 這次被反光或閃膜擋住，那裡沒有檢查：拖光自己看'}],
    stains: [], slab_refs: [{face: 'front', id: 'a'}]}
  : {state: 'no10', headline: '上不了 PSA 10', reasons: [], stains: [], note_items: [
                 {kind: 'unchecked', text: '沒有檢查到的地方：正面的左上角、左邊被反光或閃膜擋住；正面的右上角最外圈和背景分不開。那裡有沒有白邊不知道，不是沒有'}]},
  faces: {front: {ok: true, located: true, in_slab: on, sweep: {ok: true}, glare_percent: 12, quality: {confidence: '中'}, candidates: [], unjudged: [{}],
            zones: {rough_area_mm2: 0, corners: {TL: z({judged_fraction: 0.4}), TR: z({outer_unjudged_fraction: 0.8}), BR: z(), BL: z()},
                    edges: {left: z({judged_fraction: 0.3}), right: z(), top: z(), bottom: z()}}},
          back: {ok: false, located: true, in_slab: on, error: '沒有判：解析度不夠（20 px/mm）', quality: {confidence: '低'}, candidates: []}}});
const say = (r) => {
  const vv = verdictOf(r), cs = cornerStatus(r.faces.front, r, 'front');
  return [txt(limitsSection(r)), listSections(r).map(txt).join('\\n'), txt(heroNotes(r, vv)), Object.values(cs).map((c) => c.text).join('\\n'),
          txt(exLegend(r, 'front')), txt(exLegend(r, 'back'))];
};
"""


@needs_node
def test_graded_slab_page_never_asks_for_a_reshoot():
    # 6b 複查：標籤上讀到 PSA 10 的評級盒，結果頁還有四個地方叫人重拍（app.js 的字，伺服器那邊已經改了）：
    # 污漬那一段（0 處也寫「清潔後重拍」）、「反光擋住…背面・換個角度再拍」（背面根本沒有判，是解析度不夠）、
    # 四角四邊的表和第一屏「換深色的背景再拍一次」。只說哪裡沒檢查；有影片畫面的照樣可以拖光自己看；背面那一句「可以再拍一張近一點的，不拍也可以」是可有可無的提議，留著
    got = run_async(GRADED_NAMES, "return [say(graded(true)), say(graded(false))];", GRADED_STUBS + GRADED_R)
    on, off = got
    for t in on:
        rest = re.sub(r"[^。；\n]*不拍也可以[^。；\n]*", "", t)                          # 可有可無的提議
        rest = rest.replace("不用重拍", "").replace("不用再拍", "")
        assert not re.search(r"重拍|再拍|拍近一點|換深色", rest), t
    limits, lists, hero, corners = on[:4]
    assert "背面・" not in limits                                                      # 背面沒有判，不是反光的問題
    assert "正面・影片畫面好了以後左右拖卡片換光" in limits                             # 有影片畫面：照樣可以拖光
    assert "最外圈和背景分不開" in limits and "沒檢查" in limits                         # 沒檢查的照實說
    # 第 7 輪（卡主：「沒檢查，最外圈和背景分不開。如果是因為戴殼原因就算了」）：隔著評級盒的，說是盒子的關係、不用重拍
    assert "清潔後" not in lists and "右上角：沒檢查（隔著評級盒，卡片最外圈和盒子分不開，是盒子的關係，不用重拍）" in corners
    assert "背景" not in corners
    assert "左上角：沒檢查（反光或閃膜擋住），影片畫面好了以後" in corners
    # 一般的掃描（沒有鑑定過）：清潔後重拍照舊；第 7d 輪起不叫人換背景（卡主不接受換拍攝環境，同一張桌子重拍也一樣）
    assert "清潔後重拍" in off[1] and not any(re.search(r"換深色|背景再拍|換.{0,4}背景", t) for t in off)
    assert "右上角：沒檢查（最外圈和背景分不開）" in off[3]
    # 影片畫面後來做不成時，頁面上那一句就地換字：已經鑑定過的也不能換成「換個角度再拍一張」
    assert "gradedOf(r) ? GRADED_NOPACK : NOPACK_TIP" in JS and not re.search(r"重拍|再拍", src("GRADED_NOPACK"))


# ================================================================ 第 7 輪（web）：三層（收藏 → 卡片預覽 → 細節）。每一個都先重現，改之前這些測試會失敗
# 卡主：「app 應該收藏裡可以做九宮格或是 list，然後點進去應該先給卡片預覽，顯示傷口等等之類的。然後再往裡面才是給細節」
def test_w7_card_urls_have_three_levels():
    # 預覽 #/card/<id>、選了某一次 #/card/<id>/at/<掃描>、細節 #/card/<id>/d/<分頁>[/<掃描>]；舊的 /psa、/scan、/act 照舊
    body = """
      const m = (u) => { const x = CARD_RE.exec(u); return x ? x.slice(1).map((v) => v || null) : null; };
      return [m('#/card/c001'), m('#/card/c001/psa'), m('#/card/c001/act'), m('#/card/c001/at/20261219-065240-461a'),
              m('#/card/c001/d/marks'), m('#/card/c001/d/photo/20261219-065240-461a'), m('#/card/c001/d/nope'), m('#/card/x1'),
              ['#/', '#/send', '#/card/c001', '#/card/c001/at/a-1', '#/history', '#/new', '#/scan/a-1', '#/card/c001/d/log'].map(levelOf)];"""
    got = run_js(["CARD_RE", "levelOf"], body)
    assert got[0] == ["c001", None, None, None, None] and got[1][1] == "psa" and got[2][1] == "act"
    assert got[3] == ["c001", None, "20261219-065240-461a", None, None]
    assert got[4] == ["c001", None, None, "marks", None] and got[5] == ["c001", None, None, "photo", "20261219-065240-461a"]
    assert got[6] is None and got[7] is None
    assert got[8] == [1, 1, 2, 2, 2, 2, 2, 3]


def test_w7_bottom_bar_only_on_top_level_and_back_goes_one_level_up():
    r = fn("route")
    assert "document.body.classList.toggle('no-dock', level > 1);" in r
    assert "level > NAV.level ? 'in-fwd' : 'in-back'" in r and "reduced()" in r            # 往裡面從右邊、回來從左邊；減少動態時不動
    assert "@media (prefers-reduced-motion:reduce){#app.in-fwd,#app.in-back" in CSS
    gb = fn("goBack")
    assert "history.back()" in gb and "replaceTo(parent)" in gb                          # 從哪裡來回哪裡；直接打開的回上一層
    assert "SCROLL[lastHash] = window.scrollY;" in JS and "NAV.stack.pop(); NAV.dir = 'back';" in JS
    assert "if (NAV.dir !== 'back' || SCROLL[location.hash] == null) return;" in fn("restoreScroll")
    for page in ("homePage", "cardPage", "detailPage"):
        assert "restoreScroll();" in fn(page), page
    assert "dBar('#/', c.name" in fn("drawPreview") and "backBtn(back)" in fn("dBar")
    assert "dBar('#/card/' + c.id, c.name" in fn("drawDetail")                            # 細節的返回 = 那張卡的預覽


@needs_node
def test_w7_scan_in_a_card_opens_the_card_with_that_scan():
    # 舊的 #/scan/<id> 連結照舊能用：放進卡片的換成那張卡的預覽（選了這一次），還沒歸位的先問「是同一張嗎？」
    sp = fn("scanPage")
    assert "if (st.card && st.card.id) { RES[id] = st.result; COL.card = null; replaceTo('#/card/' + st.card.id + '/at/' + id); return; }" in sp
    assert sp.index("replaceTo('#/card/' + st.card.id") < sp.index("sameDrawer(st.result)")
    assert "replaceTo('#/card/' + j.card.id + '/at/' + r.id);" in fn("sameDrawer")       # 回答了：到那張卡，選了這一次


@needs_node
def test_w7_grid_or_list_is_remembered():
    stubs = """
const store = {}; const localStorage = {getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }};
const V = {view: null};
"""
    body = """
      const first = homeView();
      setHomeView('list'); V.view = null;
      const again = homeView();
      store['tcg.view'] = 'junk'; V.view = null;
      return [first, again, homeView(), store];"""
    got = run_js(["homeView", "setHomeView"], body, stubs)
    assert got[0] == "grid" and got[1] == "list" and got[2] == "grid"


@needs_node
def test_w7_counts_use_physical_corners_like_the_server():
    # 預覽頁的「確定 N」要和伺服器那一句「4 個角有磨白、4 處別的傷」一樣：背面的左上角就是正面的右上角，兩面都看到算一個角
    stubs = "const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};"
    body = """
      const s = (face, zone, where, status, kind) => ({face, zone, where, status, kind: kind || 'whitening', x_mm: 1, y_mm: 1});
      const m = {through_slab: false, sites: [s('front', 'corner', 'TR', 'decisive'), s('back', 'corner', 'TL', 'decisive'),
        s('back', 'corner', 'BR', 'decisive'), s('back', 'edge', 'top', 'decisive', 'dent'), s('front', 'corner', 'BL', 'suspect'),
        s('front', 'interior', null, 'stain', 'stain'), s('front', 'corner', 'BR', 'unseen'), s('back', 'corner', 'BL', 'clean')]};
      const slab = Object.assign({}, m, {through_slab: true});
      return [mergedCounts(m), mergedCounts(slab)];"""
    got = run_js(["MIRROR", "physCorner", "RIM", "siteGroups", "sureGroups", "mergedCounts"], body, stubs)
    assert got[0] == {"sure": 3, "maybe": 1, "stain": 1, "unseen": 1, "ref": 0, "fold": 0, "print": 0}   # 前右上＝後左上，算一個角（沒有收起來的：fold 0；沒有印刷瑕疵：print 0）
    assert got[1]["sure"] == 0 and got[1]["ref"] == 6                                     # 隔著評級盒：看到的全部只供參考


@needs_node
def test_w7_preview_says_why_the_latest_scan_differs():
    # 合約 G：只看最近一次和整張卡合起來不一樣時（card_merge.differs），章下面寫 card_merge.text
    stubs = """
const V = {scan: null}, RES = {};
const document = {body: {contains: () => true}};
const numText = (t) => t;
const put = (el, ...k) => { el.kids = k.flat(3).filter((x) => x != null && x !== false); };
const when = (c) => c;
const scansOf = (c) => c.scan_list, doneOf = (c) => c.scan_list;
let answer = null; const api = async () => answer;
const mk = () => { const n = h('div', {}); n.hidden = true; n.classList = {on: [], toggle(k, v) { if (v) this.on.push(k); }}; return n; };
"""
    body = """
      const c = {merged: {sites: []}, scan_list: [{id: 's1', created: 'A', status: 'done'}, {id: 's2', created: 'B', status: 'done'}]};
      answer = {result: {card_merge: {differs: true, text: '只看這一次是 7，整張卡 3 次掃描合起來是 6：背面右下角這次沒看清楚'}}};
      const a = mk(); await fillMergeLine(c, a);
      answer = {result: {card_merge: {differs: false, text: '這一次和整張卡一樣'}}};
      const b = mk(); await fillMergeLine(c, b);
      return [txt(a), a.hidden, a.classList.on, b.hidden];"""
    t, hidden, on, b_hidden = run_async(["fillMergeLine"], body, stubs)
    assert "只看這一次是 7，整張卡 3 次掃描合起來是 6" in t and "最近一次（B）" in t
    assert hidden is False and on == ["differs"] and b_hidden is True


@needs_node
def test_w7_mark_finds_the_same_place_in_each_scan():
    # 整張卡的一處沒有候選編號：是傷／不是要標在每一次看到它的掃描上，用面、區、位置找回那一次的候選
    body = """
      const r = {faces: {back: {candidates: [{id: 'a', zone: 'corner', where: 'TL', x_mm: 1.0, y_mm: 1.2}, {id: 'b', zone: 'corner', where: 'TR', x_mm: 61, y_mm: 1},
                                             {id: 'c', zone: 'edge', where: 'top', x_mm: 30.0, y_mm: 0.4}, {id: 'd', zone: 'edge', where: 'top', x_mm: 35.1, y_mm: 0.5}]}}};
      const s = (zone, where, x, y) => ({face: 'back', zone, where, x_mm: x, y_mm: y});
      const id = (x) => (matchCand(r, x) || {}).id || null;
      return [id(s('corner', 'TL', 1.5, 1.5)), id(s('corner', 'TR', 60.5, 1.4)), id(s('edge', 'top', 35.0, 0.6)), id(s('edge', 'top', 45, 0.6)),
              id({face: 'front', zone: 'corner', where: 'TL', x_mm: 1, y_mm: 1})];"""
    assert run_js(["matchCand"], body) == ["a", "b", "d", None, None]


@needs_node
def test_w7_slab_and_faint_corners_use_the_server_rule():
    # 卡主：「沒檢查，最外圈和背景分不開。如果是因為戴殼原因就算了」：隔著評級盒的，說是盒子的關係，不叫人重拍。
    # 頁面的「沒檢查」和 grade.unchecked 同一條規則：沒量到白邊、需要很明顯的白（need_de）或解析度不到門檻的角，看不出淡的磨白
    from tcg_grader import grade
    stubs = "const measuredCen = () => true; const FOIL_WHY = 'x';"
    body = """
      const z = (o) => Object.assign({whitened_mm: 0, judged_fraction: 1, outer_unjudged_fraction: 0.1}, o);
      return [zoneSkip(z({outer_unjudged_fraction: 0.87}), {in_slab: true}), zoneSkip(z({outer_unjudged_fraction: 0.87}), {in_slab: false}),
              zoneSkip(z({need_de: 36.8}), {px_per_mm: 21}), zoneSkip(z({need_de: 9.0}), {px_per_mm: 21}), zoneSkip(z({need_de: 36.8, whitened_mm: 0.6}), {px_per_mm: 21}),
              zoneSkip(z({need_de: 9.0}), {px_per_mm: 15}), [FAINT_DE, MIN_RING_PPM]];"""
    got = run_js(["SLAB_OUTER_WHY", "FAINT_WHY", "FAINT_DE", "zoneSkip"], body, stubs)
    assert "評級盒" in got[0] and "不用重拍" in got[0] and "背景" not in got[0]
    assert got[1] == "最外圈和背景分不開"
    assert got[2] == "這張照片在這裡看不出淡的磨白" and got[3] is None and got[4] is None
    assert got[5] == "解析度不夠，看不出淡的磨白"
    assert got[6] == [grade.FAINT_DE, grade.MIN_RING_PPM]                                 # 和伺服器同一組數字
    sk = fn("skipTip")
    line = next(x for x in sk.splitlines() if x.strip().startswith("if (why === SLAB_OUTER_WHY"))   # 第 7d 輪多了 SLAB_FAINT_WHY
    assert "why === FAINT_WHY" in line and line.rstrip().split(";")[0].endswith("return null")


def test_w7_everything_from_the_old_result_page_is_still_reachable():
    # 舊的結果頁有九段（00 為什麼 … 08 實際分數）：每一段都還在細節的某個分頁或抽屜裡
    dd = fn("drawDetail")
    for f in ["listSections", "careSection(r)", "compareSection(r)", "aiSection(r)", "centeringSection(r)", "heroBox(r)",
              "reasonsSection(r)", "limitsSection(r)", "photoSection(r)", "logTab(c)", "marksTab("]:
        assert f in dd, f
    assert [t for _, t in re.findall(r"\['(\w+)', '([^']+)'\]", src("TABS"))] == ["傷痕", "置中", "照片", "紀錄"]
    lt = fn("logTab")
    for f in ["stageBox(c)", "wipeBox(c, withImg)", "splitAsk(c, s)", "mergeAsk(c, sel.value)", "deleteAsk(c)", "'#/history'", "/api/export.csv"]:
        assert f in lt, f
    # 預覽：卡、章、一句為什麼、幾處、一個下一步、一個「看細節」；沒有表格、沒有編號的段落
    pv = fn("drawPreview")
    assert "primaryStep(c)" in pv and "'看細節'" in pv and "marksLayer(c, face)" in pv and "markDrawer(c, saidSite(m, s) || s)" in pv
    for no in ["secHead(", "h('table'", "sec-no"]:
        assert no not in pv, no
    assert ".dpanel .sec-no{display:none}" in CSS
    # 一處的抽屜：特寫（每一次掃描）、是什麼、多確定、哪幾次看到、是傷／不是
    md = fn("markDrawer")
    for t in ["closeUp(x.id, s)", "seenLine(c, s)", "STATUS_WORD[st]", "pickRow(cur, (v) => labelSite(c, s, v), canPrint || cur === 'print', canFaint || cur === 'faint')"]:
        assert t in md, t
    pr = fn("pickRow")                                              # 第 7c 輪：三個按鈕（是傷／不是／印刷瑕疵）放在 pickRow，抽屜和一次掃描的抽屜共用
    assert "'是傷'" in pr and "'不是'" in pr and "b('damage'" in pr


def test_w7_next_step_opens_the_card_where_the_step_is_done():
    # 「下一步」的 href 是伺服器給的（#/card/<id>/act、/psa、/scan、#/scan/<id>）：act 打開送不送的抽屜，scan 是重拍（app 的相機）
    assert "else if (sub === 'act') actDrawer(c);" in fn("cardSub")
    assert "'data-scan': /\\/scan$/.test(a.href) ? a.card : null" in fn("drawHome")
    assert "送不送？" in fn("actDrawer") and "stageBox(c)" in fn("actDrawer")


def test_w7_empty_collection_explains_the_first_step():
    d = fn("drawHome")
    for t in ["收藏還是空的", "掃第一張卡", "拍正面，再拍背面", "點進去看傷在哪、值不值得送"]:
        assert t in d, t


# ================================================================ 第 7 輪獨立審查（repair-web）
def test_w7r_preview_never_draws_the_bin_name_behind_the_stamp():
    # 卡主第一句是「Sylveon 6-7 變成8分」：預估 6 的卡，章後面畫了一個很大的「8」（組別的名字，不是預估）。只有鑑定過的卡畫大字（實際分數）
    pv = fn("drawPreview")
    assert "GROUP[c.bin]" not in pv and "gname" not in pv
    assert "c.psa ? h('span', {class: 'ghost', 'aria-hidden': 'true'}, String(c.psa.grade)) : null" in pv


@needs_node
def test_w7r_sharpest_photo_link_does_not_claim_highest_resolution_falsely():
    # 只有 22 px/mm 那一次看到；40 px/mm 那一次看過、沒看到：不能把 22 那次叫「解析度最高」，要另外給 40 那次
    body = """
      const r = (ppm, cands) => ({faces: {front: {px_per_mm: ppm, candidates: cands}}});
      const tr = {id: 'k', zone: 'corner', where: 'TR', x_mm: 61, y_mm: 0.5};
      const s = {face: 'front', zone: 'corner', where: 'TR', x_mm: 60.9, y_mm: 0.5, seen_in: ['low'], not_seen_in: ['high']};
      const rs = {low: r(22.5, [tr]), high: r(39.7, [])};
      const a = sharpest(s, rs);
      const s2 = Object.assign({}, s, {seen_in: ['high', 'low'], not_seen_in: ['mid']});
      const b = sharpest(s2, {low: r(22.5, [tr]), high: r(39.7, [tr]), mid: r(31.3, [])});
      return [a.seen[0], a.best && a.best[0], b.seen[0], b.best];"""
    assert run_js(["matchCand", "sharpest"], body) == ["low", "high", "high", None]
    md = fn("markDrawer")
    assert "那一次，解析度最高" not in md
    assert "'看解析度更高的那一次'" in md and "在這裡沒看到" in md and "sharpest(s, byId)" in md


@needs_node
def test_w7r_sure_count_rows_and_red_numbers_agree():
    # 預覽寫「確定 8」，清單卻列 10 行、號碼 1、2、9–16：同一個實體的角正反面合成一處（一個號碼、一行），確定的編 1…N，疑似接著編
    stubs = "const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};"
    body = """
      let k = 0; const s = (face, zone, where, status, kind) => ({key: 'k' + (++k), face, zone, where, status, kind: kind || 'whitening', x_mm: 1, y_mm: 1});
      const m = {through_slab: false, sites: [s('front', 'corner', 'TR', 'decisive'), s('back', 'corner', 'BR', 'decisive'), s('back', 'corner', 'TL', 'decisive'),
        s('front', 'corner', 'TL', 'decisive'), s('back', 'border', 'top', 'decisive', 'dent'), s('back', 'corner', 'TR', 'decisive'),
        s('back', 'edge', 'right', 'suspect'), s('front', 'border', 'top', 'suspect', 'dent'), s('front', 'interior', null, 'stain', 'stain')]};
      const c = {merged: m}, no = siteNumbers(c), n = mergedCounts(m);
      const sure = m.sites.filter((x) => x.status === 'decisive').map((x) => no[x.key]);
      const maybe = m.sites.filter((x) => x.status === 'suspect').map((x) => [x.face, no[x.key]]);
      return [n.sure, [...new Set(sure)].sort((a, b) => a - b), maybe];"""
    names = ["MIRROR", "physCorner", "RIM", "siteGroups"] + (["sureGroups"] if "function sureGroups(" in JS else []) + ["mergedCounts", "siteNumbers"]
    n_sure, sure_nos, maybe = run_js(names, body, stubs)
    assert n_sure == 4 and sure_nos == [1, 2, 3, 4]                  # 前右上＝後左上、前左上＝後右上：4 處、號碼 1–4
    assert maybe == [["back", 6], ["front", 5]]                       # 疑似接著編，正面先
    mt = fn("marksTab")
    assert "sg.length ? sg.map((x) => siteRow(c, x[0], no[x[0].key], false," in mt   # 一處一行
    assert "'角照實體的角算'" not in mt


def test_w7r_merge_line_clamp_has_no_padding_inside_the_clipped_box():
    # 被截成四行的那一段裡有上下留白時，第五行會從留白露出半截：留白、邊線、底色放到外面那一層
    p_rules = re.findall(r"\.merge-line p\{([^}]*)\}", CSS)
    assert p_rules and all("padding:8px" not in r for r in p_rules) and any("padding:0" in r for r in p_rules)
    assert re.search(r"\.merge-line\{[^}]*padding:8px 10px", CSS)
    assert ".merge-line p.clamp{display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden}" in CSS
    assert "'展開全部 ▾'" in fn("fillMergeLine")


@needs_node
def test_w7r_scan_picker_sits_where_it_changes_something_and_pins_use_letters():
    # 傷痕上面的清單是整張卡的，換哪一次不會變：那一排不在傷痕最上面，放進「只看一次掃描」；一次掃描的記號用字母，不和整張卡的號碼混
    dd = fn("drawDetail")
    assert "stripHost.hidden = k === 'log' || k === 'marks';" in dd
    assert "hidden: tab === 'log' || tab === 'marks'}, mkStrip())" in dd
    assert "h('div', {class: 'per-scan', id: 'per-scan'}, h('h2', {class: 'ps-head'}, '只看一次掃描', h('span', {class: 'num'}, when(s && s.created))), scanStrip," in dd
    assert run_js(["candTag"], "return [1, 2, 26, 27, 53, undefined].map((rank) => candTag({rank}));") == ["A", "B", "Z", "AA", "BA", ""]
    assert not re.search(r"h\('i', \{\}, c\.rank\)|'#' \+ c\.rank", JS)


# ================================================================ 第 7b 輪（web）：收起來的記號、先開哪一面、只有一次掃描的提醒、評級盒的邊
FOLD_STUBS = """
const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'}, FACE = {front: '正面', back: '背面'};
const V = {allStain: false}, S = {detail: {redrawCardParts() {}}};
const numText = (t) => t, fix = (v, n) => String(v), siteThumb = () => null, markDrawer = () => {}, labelSite = () => {};
const scansOf = (c) => c.scan_list || [], bestScan = () => null, cardImg = () => null, unseenWhy = () => null, cornerWord = () => '';
const STATUS_GLY = {decisive: 'dmg', suspect: 'weak', stain: 'stain', unseen: 'unk', clean: 'ok', ref: 'ref'};
const SLAB_REF_TEXT = '只供參考';
const siteStatus = (c, s) => (c.merged && c.merged.through_slab && s.status !== 'clean' && s.status !== 'unseen' ? 'ref' : s.status);
const siteWhere = (s) => FACE[s.face] + (s.where || '');
const siteWhat = (c, s) => s.kind || '傷';
let K = 0;
const S_ = (face, zone, where, status, kind, more) => Object.assign({key: 'k' + (++K), face, zone, where, status, kind: kind || 'whitening', x_mm: 5, y_mm: 5,
  score: 2, seen_in: ['a'], not_seen_in: ['b']}, more || {});
const FOLD = {fold: 'gone', fold_text: '只有第 1 次看到，第 2 次在同一個地方沒看到（多半是灰塵或光線）', fold_by: ['b']};
const card = (fold) => ({merged: {through_slab: false, scans_used: ['a', 'b'], n_scans_used: 2, notes: [], sites: [
  S_('back', 'corner', 'TL', 'decisive'), S_('back', 'corner', 'BR', 'decisive'), S_('back', 'border', 'top', 'decisive', 'dent'),
  S_('front', 'border', 'left', 'suspect', 'dent'), S_('front', 'border', 'top', 'suspect', 'dent', fold ? FOLD : {}),
  S_('back', 'corner', 'BL', 'suspect', 'whitening', fold ? FOLD : {}),
  ...Array.from({length: 9}, (_, i) => S_(i % 2 ? 'front' : 'back', 'interior', null, 'stain', 'stain', fold && i < 3 ? FOLD : {})),
  S_('front', 'corner', 'BR', 'unseen'), S_('front', 'corner', 'TL', 'clean')]}});
"""
FOLD_NAMES = ["?ceilOf", "?ceilCorners", "?OWN_WORD", "?ownOnly", "?askScans", "?FOLD_WORD", "?FOLD_SHORT", "?foldLine", "?PRINT_WORD", "?printable", "?CORNER_KIND", "MIRROR", "physCorner", "RIM", "siteGroups", "sureGroups", "mergedCounts", "?faceSure", "?openFace", "siteNumbers", "cornerMarks",
              "seenLine", "?NO_LABEL_TEXT", "?canAnswer", "siteRow", "marksTab", "nearestSite", "?W_MM", "clamp"]


@needs_node
def test_w7b_folded_sites_are_not_counted_drawn_or_tappable():
    body = """
      const a = card(true), b = card(false);
      const g = siteGroups(a.merged), n = mergedCounts(a.merged), old = mergedCounts(b.merged);
      const cm = cornerMarks(a, 'back');
      // 點卡片：收起來的那一處（正面上邊 5,5）沒畫在卡上，點不到；正面只剩左邊那一處疑似
      const near = nearestSite(a, 'front', 5, 5);
      return [n, old, (g.fold || []).length, cm.BL.k, near && near.fold ? 'fold' : near && near.status, seenLine(a, g.fold[0])];"""
    n, old, nfold, bl, near, line = run_async(FOLD_NAMES, body, FOLD_STUBS)
    assert {k: v for k, v in old.items() if k != "print"} == {"sure": 3, "maybe": 3, "stain": 9, "unseen": 1, "ref": 0, "fold": 0}   # 舊伺服器（沒有 fold）：和以前一樣
    assert n["sure"] == 3 and n["maybe"] == 1 and n["stain"] == 6 and n["unseen"] == 1 and n["fold"] == 5 and nfold == 5
    assert bl not in ("weak", "dmg")                               # 收起來的角上的疑似：卡角不畫成「疑似」（第 7c 輪起是 fold：灰線、字寫「看到一次」）
    assert near != "fold"
    assert line.startswith("只有第 1 次看到")                       # 那一行寫伺服器給的原因


@needs_node
def test_w7b_numbers_equal_the_rows_listed():
    # 預覽的數字＝細節「傷痕」每一段實際列出的行數（污漬顯示全部時）；收起來的另外一段、每一行照樣有是傷／不是
    body = """
      V.allStain = true;
      const out = [];
      for (const fold of [true, false]) {
        const c = card(fold), n = mergedCounts(c.merged), tab = marksTab(c);
        const sec = (id) => find({kids: [tab].flat(4)}, (x) => (x.attrs || {}).id === id)[0];
        const rows = (id) => { const s = sec(id); return s ? find(s, (x) => /^srow k-/.test(cls(x))).length : 0; };
        const fb = sec('grp-fold');
        out.push({n, rows: {sure: rows('grp-sure'), maybe: rows('grp-maybe'), stain: rows('grp-stain'), unseen: rows('grp-unseen'), fold: rows('grp-fold')},
          foldTag: fb ? fb.tag : null, foldText: fb ? txt(fb) : null, quick: fb ? find(fb, (x) => cls(x) === 'srow-q').length : 0});
      }
      return out;"""
    got = run_async(FOLD_NAMES, body, FOLD_STUBS)
    for g in got:
        for k in ("sure", "maybe", "stain", "unseen"):
            assert g["n"][k] == g["rows"][k], (k, g)
        assert g["n"].get("fold", 0) == g["rows"]["fold"]
    a, b = got
    assert a["foldTag"] == "details" and "只有一次看到、別次看清楚卻沒有的 5 處" in a["foldText"] and "真的傷每次都在" in a["foldText"]
    assert a["quick"] == 5                                         # 每一行都可以標是傷／不是
    assert b["foldTag"] is None and b["rows"]["maybe"] == 3 and b["rows"]["stain"] == 9   # 舊伺服器（沒有 fold）：和以前一樣


@needs_node
def test_w7b_preview_opens_on_the_face_with_more_sure_marks():
    body = """
      const m = (sites) => ({through_slab: false, sites});
      const s = (face, status, more) => Object.assign({face, zone: 'border', where: 'top', status, kind: 'dent'}, more || {});
      const back7 = m([...Array.from({length: 7}, () => s('back', 'decisive')), s('front', 'suspect')]);
      const tie = m([s('back', 'decisive'), s('front', 'decisive')]);
      const none = m([s('back', 'suspect'), s('back', 'stain')]);
      const slab = Object.assign(m([s('back', 'decisive')]), {through_slab: true});
      return [openFace(back7, ['front', 'back']), openFace(tie, ['front', 'back']), openFace(none, ['front', 'back']),
              openFace(back7, ['front']), openFace(slab, ['front', 'back']), faceSure(back7)];"""
    got = run_js(["MIRROR", "physCorner", "RIM", "siteGroups", "faceSure", "openFace"], body,
                 "const CORNER = {TL: 1, TR: 1, BR: 1, BL: 1};")
    assert got == ["back", "front", "front", "front", "front", {"front": 0, "back": 7}]
    dp, r = fn("drawPreview"), fn("route")
    assert "V.face == null && m ? openFace(m, faces) : faces[0]" in dp
    assert "perFace[f] ? h('span', {class: 'num'}, String(perFace[f])) : null" in dp     # 正面／背面上的小紅字
    assert "V.face = 'front'" not in r and r.count("V.face = null") == 2               # 換一張卡（或 #/card/<id>/at/<scan>）重新照規則挑


def test_w7b_preview_folded_line_and_one_scan_hint():
    dp = fn("drawPreview")
    assert "'另有 ' + n.fold + ' 處' + FOLD_WORD + '，先收起來'" in dp and "toMarks('fold')" in dp
    assert "count('unseen', '沒檢查', n.unseen, 'c-unseen')" in dp     # 沒檢查那一格還在，收起來的不是第五格
    assert "const hint = hintBox(c, m, step);" in dp
    hb = fn("hintBox")
    assert "h('div', {class: 'pv-hint'}, h('p', {}, m.hint)" in hb
    assert "h('a', {class: 'btn small line', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), '再掃一次')" in hb   # app 裡 = tcggrader://capture?card=
    assert ".cnt-fold{" in CSS and ".pv-hint{" in CSS
    # 從數字點進細節：捲到那一段（不被「回到上次離開的位置」蓋掉）
    assert "if (!focus) restoreScroll();" in fn("detailPage")


@needs_node
def test_w7b_slab_edge_says_the_slab_and_no_reshoot():
    stubs = "const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'}, FACE = {front: '正面', back: '背面'}; const CWORD = {};"
    body = """
      const st = {TL: {k: 'unk', why: 'slab_edge'}, TR: {k: 'unk', why: 'slab_edge'}, BR: {k: 'unk', why: 'slab_edge'}, BL: {k: 'unk', why: 'slab_edge'}};
      const two = {TL: {k: 'unk', why: 'slab_edge'}, TR: {k: 'unk', why: 'slab_edge'}, BR: {k: 'ok'}, BL: {k: 'ok'}};
      const c = {}, s = {status: 'unseen', face: 'back', where: 'TL', unseen_in: ['a']};
      return [cornerWord({k: 'unk', why: 'slab_edge'}), cornerSum('back', st, false), cornerSum('back', two, false), siteWhat(c, s)];"""
    got = run_async(["UNK_WORD", "?SLAB_EDGE_SHORT", "cornerWord", "cornerSum", "siteWhat"], body, stubs + "const unseenWhy = () => 'slab_edge';")
    for t in got:
        assert "沒有判" not in t or "盒" in t, t
        assert "盒" in t and "不用重拍" in t, t


# ================================================================ 第 7b 輪審查修正（out/build/wf7b/repair-ew/）
DRAWER_STUBS = """
const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'}, FACE = {front: '正面', back: '背面'};
const numText = (t) => t, fix = (v) => String(v), closeUp = () => null, tagChip = (k, t) => t, when = (x) => x || '';
const siteNumbers = () => ({}), put = () => {}, hideDrawer = () => {}, labelSite = () => {}, labelsOf = () => ({}), matchCand = () => null;
const sharpest = () => ({}), resultOf = () => Promise.resolve(null), document = {body: {contains: () => false}};
let OUT = null; const openDrawer = (k, ...kids) => { OUT = kids; };
let SCANS = []; const scansOf = () => SCANS;
const drawerText = (c, s) => { markDrawer(c, s); return txt({kids: OUT.flat(4).filter((k) => k != null && k !== false)}); };
"""
DRAWER_NAMES = ["?ownOnly", "?askScans", "?PRINT_WORD", "?LAB_WORD", "?PRINT_HELP", "?printable", "?pickRow", "?siteCands", "CWORD", "UNK_WORD", "?SLAB_EDGE_SHORT", "?SLAB_UNSEEN", "STATUS_WORD", "STATUS_GLY", "siteStatus", "unseenWhy", "siteWhere", "siteWhat",
                "seenLine", "?siteLabelIds", "?NO_LABEL_TEXT", "?canAnswer", "markDrawer"]


@needs_node
def test_w7b_fold_title_and_line_are_true_for_both_fold_kinds():
    # 審查：標題寫「後來沒再看到」，真卡收起來的 11 處卻都是 not_before（之前那次沒有）。一句話兩種都對
    word = run_js(["FOLD_WORD"], "return FOLD_WORD;") if "const FOLD_WORD = " in JS else ""
    assert word and "後來" not in word and "之前" not in word and "一次看到" in word and "沒有" in word
    assert "後來沒再看到" not in JS
    assert "FOLD_WORD) + '的 '" in fn("marksTab") and "' 處' + FOLD_WORD + '，先收起來'" in fn("drawPreview")   # 只有這兩種時（第 7e 輪多的兩種見 test_w7e_*）


@needs_node
def test_w7b_a_folded_stain_drawer_gives_one_reason_not_two():
    # 審查：收起來的污漬，抽屜先寫「多半是灰塵或光線」，又寫「污漬看幾次都還是污漬，清潔後重拍」。收起來的只寫收起來的原因
    body = """
      const base = {key: 'k1', face: 'back', zone: 'border', where: 'top', where_zh: '上邊', kind: 'white speck', kind_zh: '白點', x_mm: 35, y_mm: 1.8,
        status: 'stain', score: 1, seen_in: ['b'], not_seen_in: ['a'], text: '污漬或分不出來的小點：看到 1 次，污漬看幾次都還是污漬，清潔後重拍'};
      const c = {merged: {through_slab: false, scans_used: ['a', 'b'], sites: []}};
      const folded = Object.assign({}, base, {fold: 'not_before', fold_by: ['a'], fold_text: '只有第 2 次看到，之前第 1 次在同一個地方看得一樣清楚卻沒有（多半是灰塵或光線）'});
      return [drawerText(c, folded), drawerText(c, base)];"""
    f, plain = run_async(DRAWER_NAMES, body, DRAWER_STUBS)
    assert "多半是灰塵或光線" in f and "污漬看幾次都還是污漬" not in f
    assert "污漬看幾次都還是污漬" in plain                          # 沒收起來的照舊


def _slab_corner_shapes():
    """cards.py 真正給的形狀：評級盒裡、那一面有判 → 四個角 k = slab（沒有 why）；那一面沒判（例如解析度不夠）→ k = unk（沒有 why）。"""
    import json
    from tcg_grader import cards
    ok = {"ok": True, "damage_checked": True, "quality": {"blurry": False}, "zones": {"corners": {}, "edges": {}}}
    judged = cards._corner_status({"verdict": {}, "faces": {"back": ok}}, True)["back"]
    unjudged = cards._corner_status({"verdict": {}, "faces": {"back": {"ok": False}}}, True)["back"]
    assert judged["TR"]["k"] == "slab" and unjudged["TR"]["k"] == "unk" and "why" not in judged["TR"] and "why" not in unjudged["TR"]
    return json.dumps(judged), json.dumps(unjudged)


@needs_node
def test_w7b_slab_card_unseen_corner_says_the_slab_with_the_real_cards_shape():
    # 審查：Mimikyu 背面右上角點開寫「每一次都沒看清楚」，沒說是盒子、沒說不用重拍。用 cards.py 真正的形狀，不是編的 why='slab_edge'
    judged, unjudged = _slab_corner_shapes()
    body = """
      SCANS = [{id: 'a', created: '2026-12-01T10:00', faces: ['front', 'back'], corners: {back: %s}},
               {id: 'b', created: '2026-12-02T10:00', faces: ['front', 'back'], corners: {back: %s}}];
      const s = {key: 'back-TR', face: 'back', zone: 'corner', where: 'TR', where_zh: '右上角', kind: null, status: 'unseen', x_mm: 63, y_mm: 0,
        seen_in: [], not_seen_in: [], unseen_in: ['a', 'b'], score: null, text: '每一次都隔著評級盒看不清楚，是盒子的關係'};
      const c = {merged: {through_slab: true, scans_used: ['a', 'b'], sites: [s]}};
      const raw = {merged: {through_slab: false, scans_used: ['a', 'b'], sites: [s]}};
      return [siteWhat(c, s), seenLine(c, s), drawerText(c, s), siteWhat(raw, s)];""" % (unjudged, judged)
    what, line, drawer, raw = run_async(DRAWER_NAMES, body, DRAWER_STUBS)
    for t in (what, drawer):
        assert "評級盒" in t and "不用重拍" in t and "沒看清楚" not in t, t
    assert "評級盒" in line and "沒看清楚" not in line
    assert raw == "每一次都沒看清楚"                                  # 沒裝盒子的卡照舊


@needs_node
def test_w7b_slab_edge_words_are_their_own_not_the_generic_fallback():
    # 審查：舊測試只查「有盒、有不用重拍」，拿掉三個 slab_edge 分支、掉到 UNK_WORD 的通用句也照樣過。每一句要是自己的那一句
    stubs = "const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'}, FACE = {front: '正面', back: '背面'}; const CWORD = {};" + \
        "const unseenWhy = () => 'slab_edge';"
    body = """
      const st = {TL: {k: 'unk', why: 'slab_edge'}, TR: {k: 'unk', why: 'slab_edge'}, BR: {k: 'unk', why: 'slab_edge'}, BL: {k: 'unk', why: 'slab_edge'}};
      return [cornerWord({k: 'unk', why: 'slab_edge'}), cornerSum('back', st, false), siteWhat({}, {status: 'unseen', face: 'back', where: 'TL', unseen_in: ['a']})];"""
    tile, log, what = run_async(["UNK_WORD", "?SLAB_EDGE_SHORT", "?SLAB_UNSEEN", "cornerWord", "cornerSum", "siteWhat"], body, stubs)
    assert tile == "隔著盒子，不用重拍"                               # 角的小方塊：短的那一句
    assert log == "背面：四個角隔著評級盒看不到最外圈，是盒子的關係，不用重拍"
    assert what == "隔著評級盒看不到最外圈，是盒子的關係，不用重拍"
    for t in (tile, log, what):
        assert "沒有判" not in t


@needs_node
def test_w7b_a_tap_never_opens_a_folded_site():
    # 收起來的沒畫在卡上：手指按在它正上方，也只會打開旁邊畫出來的那一處（或什麼都不開）
    body = """
      const s = (key, x, more) => Object.assign({key, face: 'front', zone: 'surface', status: 'suspect', x_mm: x, y_mm: 30}, more || {});
      const F = {fold: 'gone', fold_text: 'x'};
      const a = {merged: {sites: [s('folded', 20, F), s('shown', 24)]}};
      const b = {merged: {sites: [s('folded', 20, F), Object.assign(s('stainf', 20.5, F), {status: 'stain'})]}};
      const hit = (c) => { const r = nearestSite(c, 'front', 20, 30); return r && r.key; };
      return [hit(a), hit(b)];"""
    assert run_js(["W_MM", "clamp", "nearestSite"], body) == ["shown", None]


@needs_node
def test_w7b_one_scan_hint_never_adds_a_second_rescan_button():
    body = """
      const c = {id: 'c001'}, m = {hint: '目前只掃了一次。'};
      const rescan = h('a', {href: '#/new/c001', 'data-scan': 'c001'}, '再掃一次這張卡'), other = h('a', {href: '#/card/c001/act'}, '決定送不送');
      const btns = (n) => (n ? find(n, (x) => x.tag === 'a' && /再掃一次/.test(txt(x))).length : -1);
      return [btns(hintBox(c, m, rescan)), btns(hintBox(c, m, other)), btns(hintBox(c, m, null)), hintBox(c, {hint: null}, other)];"""
    assert run_async(["hintBox"], body) == [0, 1, 1, None]



# ================================================================ 第 7c 輪（web）：印刷瑕疵（出廠就有）是第三種標記、自己一組；四個角不寫「沒有」；為什麼的數字和格子一樣
PRINT_NAMES = ["?LAB_WORD", "?PRINT_HELP"] + FOLD_NAMES
PRINT_STUBS = FOLD_STUBS + """
const pcard = (newServer) => { const c = card(true); c.merged.sites.push(S_('back', 'edge', 'bottom', newServer ? 'print' : 'decisive', newServer ? 'print' : 'whitening',
  {x_mm: 57.5, y_mm: 87.9, score: 6, seen_as: '白邊／磨白', kind_zh: newServer ? '印刷瑕疵（出廠就有）' : '白邊／磨白', ids: {a: ['edge-bottom-x575-y879']}}));
  if (newServer) { c.merged.counts = {decisive: 3, suspect: 1, stain: 6, unseen: 1, folded: 5, print: 1};
    c.merged.print_text = '有 1 處印刷瑕疵（出廠就有）：PSA 容許輕微的，10 有機會、9 有風險'; c.merged.notes = [c.merged.print_text, '別的註記']; }
  return c; };
const rowsIn = (tab, id) => { const s = find({kids: [tab].flat(4)}, (x) => (x.attrs || {}).id === id)[0]; return s ? find(s, (x) => /^srow k-/.test(cls(x))) : null; };
"""


@needs_node
def test_w7c_print_sites_are_their_own_group_and_numbers_equal_rows():
    # 印刷瑕疵：不在確定、疑似、污漬裡，也不算進那幾個數字；細節「傷痕」在確定的傷後面自己一段，數字＝列出來的行數。舊的伺服器（沒有 print）和以前一樣
    body = """
      V.allStain = true;
      const out = [];
      for (const ns of [true, false]) {
        const c = pcard(ns), n = mergedCounts(c.merged), g = siteGroups(c.merged), tab = marksTab(c);
        const order = [tab].flat(4).filter((x) => x && x.attrs && x.attrs.id).map((x) => x.attrs.id);
        const pr = find({kids: [tab].flat(4)}, (x) => (x.attrs || {}).id === 'grp-print')[0];
        out.push({n, nprint: (g.print || []).length, rows: {sure: rowsIn(tab, 'grp-sure').length, maybe: rowsIn(tab, 'grp-maybe').length,
          stain: rowsIn(tab, 'grp-stain').length, print: pr ? rowsIn(tab, 'grp-print').length : null}, order,
          prText: pr ? txt(pr) : null, notes: txt({kids: [tab].flat(4).filter((x) => x && x.tag === 'ul')})});
      }
      return out;"""
    new, old = run_async(PRINT_NAMES, body, PRINT_STUBS)
    assert new["n"]["sure"] == 3 and new["n"].get("print") == 1 and new["nprint"] == 1
    for k in ("sure", "maybe", "stain", "print"):
        assert new["n"][k] == new["rows"][k], (k, new)
    assert new["order"].index("grp-print") == new["order"].index("grp-sure") + 1          # 在確定的傷後面
    assert "印刷瑕疵（出廠就有）" in new["prText"] and "10 有機會" in new["prText"]        # 伺服器那一句寫在這一段
    assert "10 有機會" not in new["notes"] and "別的註記" in new["notes"]                 # 下面的註記不再重複那一句
    # 舊的伺服器：沒有 print 這一種，那一處照舊是確定的傷，沒有印刷瑕疵那一段
    assert old["rows"]["print"] is None and old["n"]["sure"] == 4 and old["n"].get("print", 0) == 0


@needs_node
def test_w7c_print_mark_on_the_card_is_not_red_and_not_a_suspect_box():
    body = """
      const c = pcard(true), m = marksLayer(c, 'back');
      return m.kids.map((k) => k.attrs.class);"""
    classes = run_async(PRINT_NAMES + ["marksLayer"], body, PRINT_STUBS)
    assert classes.count("mk-print") == 1
    css = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    rule = re.search(r"\.mk-print\{([^}]*)\}", css).group(1)
    assert "dmg" not in rule and "amb" not in rule and "--prt" in rule and "border-radius:50%" in rule
    assert re.search(r"--prt:#[0-9a-f]{6}", css)


@needs_node
def test_w7c_drawer_has_three_choices_and_pressing_the_lit_one_clears_it():
    # 抽屜：是傷／不是／印刷瑕疵＋一行說明；亮著的再按一次＝取消（送 null）。舊的伺服器（merged.counts 沒有 print）只有兩個
    body = """
      const btns = (n) => find(n, (x) => x.tag === 'button').map((b) => [txt(b), b.attrs['aria-pressed']]);
      const three = pickRow('print', () => {}, true), two = pickRow(null, () => {}, false);
      return [btns(three), btns(two), cls(three), LAB_WORD.print, LAB_WORD.damage, LAB_WORD.not, PRINT_HELP];"""
    three, two, c3, wp, wd, wn, help_ = run_async(["?LAB_WORD", "?PRINT_HELP", "?pickRow"], body)
    assert three == [["是傷", "false"], ["不是", "false"], ["印刷瑕疵", "true"]] and "three" in c3
    assert two == [["是傷", "false"], ["不是", "false"]]
    assert wp == "印刷瑕疵（出廠就有）" and len({wp, wd, wn}) == 3                     # 「你標了…」三種各有自己的字
    # 第 7c 輪審查：說明寫怎麼分（印的小點 vs 邊角磨到變白），磨損要按「是傷」；一行，375 寬兩三行放得下
    assert "印的時候" in help_ and "磨損" in help_ and "是傷" in help_ and len(help_) <= 60
    md = fn("markDrawer")
    assert "'你標了：' + (LAB_WORD[cur] || cur)" in md and "PRINT_HELP" in md
    assert "'print'" in md.split("canLabel =")[1].split(";")[0]                        # 已經標了印刷瑕疵的照樣按得到（才取消得掉）
    # 標記：照伺服器的 site.ids 標在每一次的那幾個候選上；每一次都已經是這個值 → 送 null（取消）
    stubs = """
const S_IDS = {face: 'back', zone: 'edge', x_mm: 57.5, y_mm: 87.9, seen_in: ['a', 'b'], ids: {a: ['p1'], b: ['p2']}};
const RES = {}, drawer = {hidden: false}, SENT = [];
const R = (sid, lab) => ({id: sid, faces: {back: {candidates: [{id: sid === 'a' ? 'p1' : 'p2', x_mm: 57.5, y_mm: 87.9, zone: 'edge'}]}}, labels: {back: lab ? {[sid === 'a' ? 'p1' : 'p2']: lab} : {}}});
let LAB = 'print';
const resultOf = async (sid) => { RES[sid] = R(sid, LAB); return RES[sid]; };
const api = async (path, body) => { SENT.push([path, body]); return {result: R(path.split('/')[3], body.value)}; };
let TOAST = ''; const toast = (t) => { TOAST = t; };
const reloadCard = async () => null, markDrawer = () => {}, hideDrawer = () => {}, labelsOf = (r, f) => (r.labels || {})[f] || {};
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id);
const matchCand = () => null;
"""
    body = """
      await labelSite({id: 'c001'}, S_IDS, 'print'); const a = SENT.slice(), t1 = TOAST;
      SENT.length = 0; LAB = null; await labelSite({id: 'c001'}, S_IDS, 'print');
      return [a, t1, SENT, TOAST];"""
    cleared, t1, set_, t2 = run_async(["?LAB_WORD", "?siteCands", "?siteLabelIds", "?keepRes", "labelSite"], body, stubs)
    assert [b for _, b in cleared] == [{"face": "back", "id": "p1", "value": None}, {"face": "back", "id": "p2", "value": None}] and t1 == "取消了"
    assert [b["value"] for _, b in set_] == ["print", "print"] and t2 == "記下了：印刷瑕疵（出廠就有）（2 次掃描都標了）"


@needs_node
def test_w7c_suspect_rows_offer_the_third_choice_only_when_the_server_knows_it():
    # 疑似的每一行：伺服器認得印刷瑕疵就放第三個按鈕（375 寬三個一排放得下），說明那一行也寫；舊的伺服器只有兩個、說明照舊
    body = """
      const tabs = [pcard(true), pcard(false)].map((c) => { c.merged.sites.unshift(S_('back', 'edge', 'right', 'suspect', 'whitening', {key: 'edge-r'})); return marksTab(c); });
      return tabs.map((t) => { const mb = find({kids: [t].flat(4)}, (x) => (x.attrs || {}).id === 'grp-maybe')[0];
        const row = find(mb, (x) => /^srow k-/.test(cls(x))).find((r) => txt(r).includes('whitening'));     // 邊上的疑似磨白那一行（不是壓痕）
        const q = find(row, (x) => /^srow-q/.test(cls(x)))[0];
        return [find(q, (x) => x.tag === 'button').map(txt), txt(find(mb, (x) => x.tag === 'h3')[0])]; });"""
    (nb, nh), (ob, oh) = run_async(PRINT_NAMES, body, PRINT_STUBS)
    assert nb == ["是傷", "不是", "印刷瑕疵"] and "是傷／不是／印刷瑕疵" in nh
    assert ob == ["是傷", "不是"] and "印刷瑕疵" not in oh
    assert last_decl(".srow-q.three", "grid-template-columns") == "1fr 1fr 1fr"


@needs_node
def test_w7c_corner_tiles_never_say_none_for_a_corner_with_a_mark():
    # 第 7b 輪審查留下的：收起來的角磨白（抽屜寫磨白、分數很高），四個角的方塊卻寫「沒有」。有記號的角寫它是什麼，點開就是那一處
    body = """
      const c = pcard(true);
      c.merged.sites.push(S_('front', 'corner', 'BL', 'suspect', 'pressure mark / dent', {key: 'dent-bl'}));
      c.merged.sites.push(S_('front', 'corner', 'TR', 'print', 'print', {key: 'prt-tr'}));
      const tab = marksTab(c);
      const tile = (face, k) => { const sec = find({kids: [tab].flat(4)}, (x) => (x.attrs || {}).id === 'grp-corners')[0];
        const b = find(sec, (x) => x.tag === 'button' && ((x.attrs || {})['aria-label'] || '').startsWith(FACE[face] + CORNER[k]))[0];
        return b.attrs['aria-label'].split('：')[1]; };
      const cm = cornerMarks(c, 'back'), cf = cornerMarks(c, 'front');
      return [tile('back', 'BL'), tile('front', 'BL'), tile('front', 'TR'), tile('front', 'TL'), cm.BL.k, cm.BL.site && cm.BL.site.status, cf.BL.site && cf.BL.site.key, cf.TR.k];"""
    back_bl, front_bl, front_tr, front_tl, k, st, key, ktr = run_async(PRINT_NAMES, body, PRINT_STUBS)
    assert back_bl == "看到一次" and k == "fold" and st == "suspect"                       # 收起來的磨白：不是「沒有」，也不畫成疑似
    assert front_bl == "疑似壓痕" and key == "dent-bl"                                    # 角上的疑似壓痕：寫出來，點開就是那一處
    assert front_tr == "印刷瑕疵" and ktr == "print"
    assert front_tl == "沒有"                                                           # 看過、什麼都沒有的角照舊
    assert "fold: 'seen', print: 'seen'" in fn("crops")                                 # 卡角：灰線（有東西，沒算成傷）


@needs_node
def test_w7c_why_drawer_numbers_equal_the_tiles_and_the_print_sentence_shows_once():
    stubs = PRINT_STUBS + """
let OUT = null; const openDrawer = (k, ...kids) => { OUT = kids.flat(4).filter((x) => x != null && x !== false); };
const worstOf = () => null, hideDrawer = () => {};
"""
    body = """
      const out = [];
      for (const counts of [true, false]) {
        const c = pcard(true); if (!counts) delete c.merged.counts;
        c.why = ['3 處傷', c.merged.print_text]; c.estimate = {hi: 7, phrase: '預估 7'};
        c.merged.predicted = {basis: ['置中 …', c.merged.print_text, '印刷瑕疵（出廠就有） 1 處（你標的，不算磨損）：背面下邊約 1.0 mm']};
        const n = mergedCounts(c.merged); whyDrawer(c);
        const all = txt({kids: OUT});
        out.push({n, line: countsLine(c), times: all.split('10 有機會').length - 1, detail: all.includes('約 1.0 mm')});
      }
      return out;"""
    for g in run_async(PRINT_NAMES + ["?countsLine", "whyDrawer"], body, stubs):
        n, line = g["n"], g["line"]
        assert line.startswith("確定 %d・疑似 %d・污漬 %d・沒檢查 %d" % (n["sure"], n["maybe"], n["stain"], n["unseen"])), g
        assert "另有 %d 處印刷瑕疵（出廠就有），不算傷、%d 處先收起來" % (n["print"], n["fold"]) in line
        assert g["times"] == 1 and g["detail"]                                         # 那一句一次；詳細的那一條照留


@needs_node
def test_w7c_send_drawer_and_one_scan_page_show_the_print_sentence_once_not_as_damage():
    # 決定送不送：伺服器那一句寫一次（紫色的圈，不是紅字）
    stubs = """
let OUT = null; const openDrawer = (k, ...kids) => { OUT = kids.flat(4).filter((x) => x != null && x !== false); };
const LIFE = {scanned: 1}, stageBox = () => null, numText = (t) => t;
"""
    body = """
      const c = {name: 'Testmon', stage: 'scanned', estimate: {hi: 6, phrase: '預估 6'}, merged: {print_text: '有 1 處印刷瑕疵（出廠就有）：10 有機會', predicted: {print_text: '有 1 處印刷瑕疵（出廠就有）：10 有機會'}}};
      actDrawer(c); const a = txt({kids: OUT}), g = find({kids: OUT}, (x) => x.tag === 'glyph').map((x) => x.attrs.k);
      actDrawer({name: 'Old', stage: 'scanned', estimate: {hi: 8, phrase: '預估 8'}, merged: {predicted: {}}}); const b = txt({kids: OUT});
      return [a.split('10 有機會').length - 1, g, b.includes('印刷')];"""
    times, gl, old = run_async(["?PRINT_WORD", "actDrawer"], body, stubs)
    assert times == 1 and gl == ["print"] and old is False
    # 一次掃描的頁面：「00 為什麼」有那一句（原因最多 4 個時伺服器把它擠掉，就補在最後）、只出現一次；「其他」不再重複；不在傷痕清單裡，自己一小段
    rs, ls = fn("reasonsSection"), fn("limitsSection")
    assert "vv.reasons.concat([{kind: 'print'" in rs and "!vv.reasons.some((x) => x.kind === 'print')" in rs and "reasons.map(row)" in rs
    assert "print: 'print'" in rs
    assert "!(vv.print && n.text === vv.print.text)" in ls
    li = fn("listSections")
    assert "vv.prints.length ? [h('h3', {class: 'label sub', id: 'sec-print'}, glyph('print')" in li and "rows(vv.prints)" in li
    assert "'・印刷瑕疵 ' + nPrt + ' 個'" in li
    body = """
      return [verdictOf({verdict: {state: 'no10', prints: [{face: 'back', id: 'x'}], print: {text: 't'}}}).canPrint,
              verdictOf({verdict: {state: 'no10'}}).canPrint, verdictOf({verdict: {state: 'no10'}}).prints,
              candGlyph({class: 'damage', score: 6}, 'print'), candWord({class: 'damage', score: 6}, 'print')];"""
    new, old, prints, g, w = run_async(["?PRINT_WORD", "verdictOf", "candGlyph", "candWord"], body, "const STRONG = 3;")
    assert new is True and old is False and prints == []
    assert g == "print" and w == "你標了印刷瑕疵"


def test_w7c_preview_small_lines_do_not_split_into_columns():
    # 375 寬：「另有／8／處只有一次看到…」斷成三欄（numText 切出的每一段都變成 flex 的一欄）。字包在一個 span 裡；印刷瑕疵那一行同一種樣子
    dp = fn("drawPreview")
    assert "h('span', {}, numText(kinds ? '另有 ' + n.fold + ' 處先收起來：' + kinds : '另有 ' + n.fold + ' 處' + FOLD_WORD + '，先收起來')), icon('chev', 'dim')" in dp
    assert "h('a', {class: 'cnt-fold cnt-print'" in dp and "numText('另有 ' + n.print + ' 處' + PRINT_WORD + '，不算傷')" in dp and "toMarks('print')" in dp
    assert last_decl(".cnt-fold>span", "flex") == "1 1 auto"
    assert "count('unseen', '沒檢查', n.unseen, 'c-unseen')" in dp and "count('print'" not in dp   # 四格不變，印刷瑕疵不是第五格


# ================================================================ 第 7c 輪修（審查找到的）：每一個先重現，修之前這些測試會失敗
# 抽屜（整張卡的一處）在 node 裡真的畫出來：按鈕、說明、狀態那一行
MK_STUBS = PRINT_STUBS.replace("markDrawer = () => {}, labelSite = () => {}", "labelSite = () => {}") \
    .replace("const STATUS_GLY = {decisive: 'dmg', suspect: 'weak', stain: 'stain', unseen: 'unk', clean: 'ok', ref: 'ref'};\n", "") + """
let OUT = null, LAB = null; const drawer = {hidden: true};
const openDrawer = (k, ...kids) => { OUT = h('div', {}, kids); drawer.hidden = false; }, hideDrawer = () => {};
const put = (el, ...k) => { el.kids = k.flat(4).filter((x) => x != null && x !== false); };
const document = {body: {contains: () => true}};
const tagChip = (g, w) => h('span', {class: 'chip'}, w), closeUp = () => null, when = () => '', sharpest = () => ({seen: null, best: null});
const labelsOf = (r, f) => ((r.labels || {})[f]) || {};
const resultOf = async (sid) => ({id: sid, labels: {back: LAB ? {x: LAB} : {}, front: LAB ? {x: LAB} : {}}});
const siteCands = () => [{id: 'x'}], matchCand = () => null;
const tick = () => new Promise((r) => setTimeout(r, 0));
const drawerOut = async (c, s, lab) => { LAB = lab || null; markDrawer(c, s); await tick(); await tick();
  const host = find(OUT, (x) => cls(x) === 'mk-lab')[0];
  return {btns: host ? find(host, (x) => x.tag === 'button').map((b) => [txt(b), b.attrs['aria-pressed']]) : null, text: txt(OUT),
    scans: find(OUT, (x) => /^mk-scans/.test(cls(x))).map(cls)}; };
"""
MK_NAMES = PRINT_NAMES + ["STATUS_WORD", "STATUS_GLY", "pickRow", "?siteLabelIds", "markDrawer"]
SITE_STATUS_STUB = "const siteStatus = (c, s) => (c.merged && c.merged.through_slab && s.status !== 'clean' && s.status !== 'unseen' ? 'ref' : s.status);\n"


@needs_node
def test_w7c_fix_corners_and_dents_never_offer_print_in_the_card_drawer_or_the_rows():
    # 審查：Umbreon 背面左下角的缺口（卡主確認的傷）按「印刷瑕疵」就不算傷，8–9 變 8–10。角磨白、缺口是磨損，壓痕不是墨：這些不放第三個按鈕
    body = """
      const c = pcard(true), out = {};
      const site = (k, zone, kind, st) => Object.assign(S_('back', zone, zone === 'corner' ? 'BL' : 'bottom', st || 'suspect', kind), {key: k});
      for (const [k, zone, kind] of [['corner', 'corner', 'edge nick'], ['cwhite', 'corner', 'whitening'], ['dent', 'border', 'pressure mark / dent'],
                                     ['line', 'surface', 'pressure mark / line'], ['edge', 'edge', 'whitening'], ['speck', 'border', 'white speck']]) {
        const s = site(k, zone, kind); c.merged.sites.push(s);
        const d = await drawerOut(c, s);
        const q = find(siteRow(c, s, 1, true), (x) => /^srow-q/.test(cls(x)))[0];
        out[k] = {drawer: d.btns.map((b) => b[0]), row: find(q, (x) => x.tag === 'button').map(txt), help: d.text.includes('印的時候')};
      }
      // 以前已經標成印刷瑕疵的角（舊的標記）：照樣有第三個按鈕、亮著，才取消得掉
      const old = site('oldprt', 'corner', 'print', 'print'); c.merged.sites.push(old);
      out.oldprt = (await drawerOut(c, old, 'print')).btns;
      return out;"""
    o = run_async(MK_NAMES, body, MK_STUBS)
    two, three = ["是傷", "不是"], ["是傷", "不是", "印刷瑕疵"]
    for k in ("corner", "cwhite", "dent", "line"):
        assert o[k]["drawer"] == two and o[k]["row"] == two and not o[k]["help"], (k, o[k])
    for k in ("edge", "speck"):                                       # 邊上的白點（卡主那一個就是）、邊框上的小點：照舊三個
        assert o[k]["drawer"] == three and o[k]["row"] == three and o[k]["help"], (k, o[k])
    assert o["oldprt"] == [["是傷", "false"], ["不是", "false"], ["印刷瑕疵", "true"]]


SHEET_STUBS = """
const STRONG = 3, FACE = {front: '正面', back: '背面'}, SRC = {}, AI_LABEL = {}, SLAB_REF_TEXT = '只供參考';
const sh = h('div', {}); sh.hidden = true;
const document = {querySelector: () => sh, documentElement: {classList: {add() {}, remove() {}}}};
const window = {scrollY: 0}, requestAnimationFrame = () => {};
const put = (el, ...k) => { el.kids = k.flat(4).filter((x) => x != null && x !== false); };
const S = {lightSubs: new Set(), face: 'back', drawHero() {}, ex: null};
const stopTour = () => {}, closeSheet = () => {}, goTo = () => {}, setLabel = () => {};
const candTag = () => 'A', spotPanes = () => null, lightCurve = () => null, fix = (v) => String(v), tagChip = (g, w) => h('span', {class: 'chip'}, w);
const scoreBar = () => h('svg', {class: 'scorebar'}), careChip = () => null, careDetail = () => null, gradedOf = () => false, level = () => null, pct = (x) => x;
const labelsOf = (r, f) => ((r.labels || {})[f]) || {};
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id);
const sheetR = (lab, modern, zone, kind) => ({faces: {back: {candidates: [{id: 'p1', zone: zone || 'edge', kind: kind || 'whitening', class: 'damage', score: 6,
    where_zh: '下邊', kind_zh: '白邊／磨白', w_mm: 0.3, h_mm: 0.3, sources: []}]}},
  labels: {back: lab ? {p1: lab} : {}}, verdict: modern ? {state: 'no10', blockers: [], prints: []} : {state: 'no10', blockers: []},
  care: {advise: {back: {p1: {status: 'no', plain: '磨白救不回來'}}}}});
const sheetOut = (r) => { S.r = r; openSheet({face: 'back', id: 'p1'});
  const kv = find(sh, (x) => cls(x) === 'kv')[0];
  return {btns: find(sh, (x) => x.tag === 'button' && /pick/.test(cls(x))).map((b) => [txt(b), b.attrs['aria-pressed']]), text: txt(sh),
    bar: find(sh, (x) => /scorebar/.test(cls(x))).length, kv: kv ? txt(kv) : ''}; };
"""
SHEET_NAMES = ["?LAB_WORD", "?PRINT_HELP", "?PRINT_WORD", "?printable", "candGlyph", "candWord", "verdictOf", "findingOrder", "careLine", "pickRow", "?RELIEF_TODO", "openSheet"]


@needs_node
def test_w7c_fix_one_scan_sheet_gates_print_and_says_what_a_print_label_means():
    # 一次掃描的抽屜：舊的伺服器（verdict 沒有 prints）不放第三個（送 print 會 400）；角、壓痕不放；
    # 標了印刷瑕疵：不畫分數條、不寫「能不能救：磨白救不回來」、你標了那一行寫印刷瑕疵（不是「不是傷」）
    body = """
      const o = {};
      o.edge = sheetOut(sheetR(null, true)); o.old = sheetOut(sheetR(null, false));
      o.corner = sheetOut(sheetR(null, true, 'corner', 'edge nick')); o.dent = sheetOut(sheetR(null, true, 'border', 'pressure mark / dent'));
      o.cornerPrt = sheetOut(sheetR('print', true, 'corner', 'whitening'));
      o.prt = sheetOut(sheetR('print', true)); o.not = sheetOut(sheetR('not', true));
      return o;"""
    o = run_async(SHEET_NAMES, body, SHEET_STUBS)
    two = [["是傷", "false"], ["不是", "false"]]
    assert [b[0] for b in o["edge"]["btns"]] == ["是傷", "不是", "印刷瑕疵"] and "印的時候" in o["edge"]["text"]
    assert o["old"]["btns"] == two and "印的時候" not in o["old"]["text"]
    assert o["corner"]["btns"] == two and o["dent"]["btns"] == two
    assert o["cornerPrt"]["btns"][2] == ["印刷瑕疵", "true"]                                # 舊標記：取消得掉
    assert o["edge"]["bar"] == 1 and "磨白救不回來" in o["edge"]["text"]                 # 沒標：照舊
    p = o["prt"]
    assert p["bar"] == 0 and "磨白救不回來" not in p["text"] and "這裡的分數不用看" in p["text"]
    assert "印刷瑕疵（出廠就有）" in p["kv"] and "不是傷" not in p["kv"]
    assert "不是傷" in o["not"]["kv"]


@needs_node
def test_w7c_fix_one_scan_rows_order_strength_and_legend_follow_a_print_label():
    stubs = """
const STRONG = 3, FACE = {front: '正面', back: '背面'}, SRC = {}, S = {sel: null};
const labelsOf = (r, f) => ((r.labels || {})[f]) || {};
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id);
const candTag = () => 'A', spotThumb = () => null, fix = (v) => String(v), scoreBar = () => null, openSheet = () => {};
const zoneSkip = () => null, FOIL_WHY = 'foil', gradedOf = () => false, hasVideo = () => false;
"""
    body = """
      const c = {id: 'p', class: 'damage', score: 6, where_zh: '下邊', kind_zh: '白邊', sources: []};
      const r = (lab) => ({labels: {back: lab ? {p: lab} : {}}, faces: {back: {candidates: [{id: 's'}, c]}},
        verdict: {state: 'no10', blockers: [], weak: [], prints: lab === 'print' ? [{face: 'back', id: 'p'}] : [], stains: [{face: 'back', id: 's'}]}});
      const em = (lab) => txt(find(findRow(r(lab), 'back', c), (x) => x.tag === 'em')[0] || '');
      return {em: [em('print'), em('not'), em('damage')], strong: [null, 'damage', 'not', 'print'].map((l) => isStrong(r(l), 'back', c)),
        order: findingOrder(r('print')).map((k) => k.id), legend: [txt(exLegend(r('print'), 'back')).includes('印刷瑕疵'), txt(exLegend(r(null), 'back')).includes('印刷瑕疵')]};"""
    o = run_async(["?LAB_WORD", "?PRINT_WORD", "candGlyph", "isStrong", "verdictOf", "findingOrder", "findRow", "?newMask", "exLegend"], body, stubs)
    assert o["em"] == ["你標了：印刷瑕疵（出廠就有）", "你標了：不是傷", "你標了：是傷"]
    assert o["strong"] == [True, True, False, False]                  # 標了印刷瑕疵：不算明顯的傷
    assert o["order"] == ["p", "s"]                                    # 上一個／下一個：印刷瑕疵排在污漬前面
    assert o["legend"] == [True, False]


@needs_node
def test_w7c_fix_card_page_print_rows_taps_tiles_and_notes():
    body = """
      const c = pcard(true), prt = c.merged.sites.find((s) => s.status === 'print');
      // 點卡上紫色的圈：旁邊有更近的污漬，照樣打開印刷瑕疵那一處
      c.merged.sites.push(S_('back', 'border', 'bottom', 'stain', 'stain', {key: 'st-near', x_mm: 56.2, y_mm: 86.6}));
      const near = nearestSite(c, 'back', 56, 86.5);
      const score = find(siteRow(c, prt, null, false), (x) => /srow-s/.test(cls(x))).length;
      // 角：確定的壓痕寫「壓痕」不是「沒有」、方塊是疑似的樣子；同一個角有收起來的和印刷瑕疵：寫印刷瑕疵
      c.merged.sites.push(S_('front', 'corner', 'TR', 'decisive', 'pressure mark / dent', {key: 'dent-tr'}));
      c.merged.sites.push(S_('front', 'corner', 'BL', 'suspect', 'whitening', Object.assign({key: 'fold-bl'}, FOLD)));
      c.merged.sites.push(S_('front', 'corner', 'BL', 'print', 'print', {key: 'prt-bl'}));
      const cf = cornerMarks(c, 'front'), tab = marksTab(c);
      const tile = (k) => find({kids: [tab].flat(4)}, (x) => x.tag === 'button' && ((x.attrs || {})['aria-label'] || '') === FACE.front + CORNER[k] + '：' + cf[k].what)[0];
      // 下面的註記只有印刷瑕疵那一句：已經寫在印刷瑕疵那一段，不再多一個空的清單
      const c2 = pcard(true); c2.merged.notes = [c2.merged.print_text];
      const uls = [marksTab(c2)].flat(4).filter((x) => x && x.tag === 'ul');
      return {near: near && near.key, score, tr: cf.TR.what, trTile: cls(tile('TR')), bl: cf.BL.k, uls: uls.length};"""
    o = run_async(PRINT_NAMES, body, PRINT_STUBS)
    assert o["near"] != "st-near" and o["near"] is not None
    assert o["score"] == 0                                             # 印刷瑕疵那一行不寫傷的分數
    assert o["tr"] == "壓痕" and "k-weak" in o["trTile"]
    assert o["bl"] == "print"
    assert o["uls"] == 0


@needs_node
def test_w7c_fix_counts_line_uses_the_server_counts_and_the_send_drawer_skips_a_slab():
    stubs = PRINT_STUBS + """
let OUT = null; const openDrawer = (k, ...kids) => { OUT = kids.flat(4).filter((x) => x != null && x !== false); };
const LIFE = {scanned: 1}, stageBox = () => null;
"""
    body = """
      const c = pcard(true); c.merged.counts = Object.assign({}, c.merged.counts, {decisive: 9});
      actDrawer({name: 'S', stage: 'scanned', estimate: {hi: 10, phrase: '預估 10'}, merged: {through_slab: true, print_text: '有 1 處印刷瑕疵（出廠就有）'}});
      return [countsLine(c), txt({kids: OUT}).includes('印刷')];"""
    line, slab = run_async(PRINT_NAMES + ["countsLine", "actDrawer"], body, stubs)
    assert line.startswith("確定 9・")                                  # 和伺服器的數字一樣（不是自己數的 3）
    assert slab is False                                               # 評級盒裡的卡：不寫印刷瑕疵那一句


@needs_node
def test_w7c_fix_print_drawer_marks_the_scans_row():
    body = """
      const c = pcard(true); c.scan_list = [{id: 'a', faces: ['back']}];
      const prt = c.merged.sites.find((s) => s.status === 'print');
      return (await drawerOut(c, prt, 'print')).scans;"""
    assert run_async(MK_NAMES, body, MK_STUBS) == ["mk-scans is-print"]


@needs_node
def test_w7c_fix_not_in_the_card_drawer_can_be_undone():
    # 審查：抽屜按「不是」，伺服器把那一處拿掉，抽屜就關了，看不到亮著的不是、也沒有「再按一次取消」。
    # 現在：抽屜留著，狀態寫「你說不是傷」，不是亮著；再按一次送 null 給同一批候選，那一處回來就換成它
    stubs = """
const S_IDS = {key: 'k1', face: 'back', zone: 'edge', status: 'decisive', x_mm: 57.5, y_mm: 87.9, seen_in: ['a', 'b'], ids: {a: ['p1'], b: ['p2']}};
const RES = {}, drawer = {hidden: false}, SENT = [], OPENED = [];
let HIDDEN = 0, LAB = null, GONE = false;
const R = (sid, lab) => ({id: sid, faces: {back: {candidates: [{id: sid === 'a' ? 'p1' : 'p2'}]}}, labels: {back: lab ? {[sid === 'a' ? 'p1' : 'p2']: lab} : {}}});
const resultOf = async (sid) => { RES[sid] = R(sid, LAB); return RES[sid]; };
const api = async (path, body) => { SENT.push(body.value); GONE = body.value === 'not'; return {result: R(path.split('/')[3], body.value)}; };   // 伺服器：標了不是就拿掉那一處
const toast = () => {}, labelsOf = (r, f) => (r.labels || {})[f] || {};
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id), matchCand = () => null;
const reloadCard = async () => ({id: 'c001', merged: {sites: GONE ? [] : [S_IDS]}});
const markDrawer = (c, s) => { OPENED.push(s.status); }, hideDrawer = () => { HIDDEN += 1; };
"""
    body = """
      await labelSite({id: 'c001'}, S_IDS, 'not');                  // 按「不是」：那一處不見了
      const first = [SENT.slice(), OPENED.slice(), HIDDEN];
      SENT.length = 0; OPENED.length = 0; LAB = 'not';
      await labelSite({id: 'c001'}, Object.assign({}, S_IDS, {status: 'not'}), 'not');   // 再按一次：取消，那一處回來
      return [first, [SENT, OPENED, HIDDEN]];"""
    (s1, o1, h1), (s2, o2, h2) = run_async(["?LAB_WORD", "?siteCands", "?siteLabelIds", "?keepRes", "labelSite"], body, stubs)
    assert s1 == ["not", "not"] and o1 == ["not"] and h1 == 0
    assert s2 == [None, None] and o2 == ["decisive"] and h2 == 0                    # 取消了：那一處回來，抽屜換成它
    # 抽屜畫出來：不是亮著、寫「再按一次取消」、狀態寫你說不是傷
    body = """
      const c = pcard(true), s = Object.assign(S_('back', 'edge', 'bottom', 'not', 'whitening'), {key: 'gone', text: '確定：磨白'});
      return await drawerOut(c, s, 'not');"""
    d = run_async(MK_NAMES, body, MK_STUBS)
    assert ["不是", "true"] in d["btns"] and "再按一次取消" in d["text"] and "你說不是傷" in d["text"]
    assert "確定：磨白" not in d["text"]                                  # 不再寫它是確定的傷


def test_w7c_fix_not_and_print_words_do_not_overlap():
    # 審查：「不是」的例子寫「卡上本來就印的字和線」，印刷瑕疵寫「印上去的小點或線」，兩個都像「印的點或線」
    md = fn("markDrawer")
    assert "卡上圖案本來就有的字和線" in md and "本來就印的字和線" not in JS
    assert "印刷瑕疵是出廠就有的" in md                                     # 說明那一句三個選擇都講到


# ================================================================ 第 7d 輪（web）：程式沒判的角你自己判、printable、評級盒的清單、卡名、7c 審查留下的
# 每一個在 HEAD 的網頁上先失敗（out/build/wf7d/web/head_fail.txt）
ASK_STUBS = """
const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'}, FACE = {front: '正面', back: '背面'}, SIDE = {left: '左', right: '右', top: '上', bottom: '下'};
const STRONG = 3, FOIL_WHY = 'foil', SLAB_CORNER_TEXT = '只供參考', SLAB_OUTER_WHY = 'box', FAINT_WHY = '看不出淡的磨白', LOWRES_WHY = 'low';
const CORNER_AT = {TL: [3, 3], TR: [60, 3], BR: [60, 85], BL: [3, 85]};
const sh = h('div', {}); sh.hidden = true;
const document = {querySelector: () => sh, documentElement: {classList: {add() {}, remove() {}}}, body: {contains: () => true}};
const window = {scrollY: 0, scrollTo() {}}, requestAnimationFrame = () => {};
const put = (el, ...k) => { el.kids = k.flat(4).filter((x) => x != null && x !== false); };
const S = {lightSubs: new Set(), face: 'back', drawHero() {}, ex: null};
const stopTour = () => {}, closeSheet = () => {}, cornerWindow = () => null, pct = (x) => x, fix = (v, n) => Number(v).toFixed(n);
const zoneSkip = (st) => st.skip0 || null, zoneScore = () => 0, isSure = () => false, isNick = () => false, skipTip = () => '換深色的背景再拍一次';
const tipAfter = () => null, cardImg = (s) => h('img', {src: s[0]});
const SENT = []; let REFUSE = null, TOAST = '';
const toast = (t) => { TOAST = t; };
const api = async (path, body) => { SENT.push([path, body]); if (REFUSE) throw {error: REFUSE, advice: '', status: 400}; return {result: R(body.value)}; };
const show = (r) => { S.r = r; };
const Z = (o) => Object.assign({whitened_mm: 0, judged_fraction: 1, outer_unjudged_fraction: 0}, o);
const R = (val, asks = true) => ({id: 'sid1', faces: {back: {ok: true, located: true, candidates: [],
    zones: {corners: {TL: Z({whitened_mm: 1.5}), TR: Z({}), BR: Z({whitened_mm: 0.2}), BL: Z({skip0: '最外圈和背景分不開'})},
            edges: {left: Z({}), right: Z({}), top: Z({}), bottom: Z({})}, rough_area_mm2: 0}}},
  verdict: Object.assign({state: 'no10'}, asks ? {
    unchecked: {back: [{where: 'BR', why: 'faint', text: '這張照片在這裡看不出淡的磨白，判不了有沒有磨白'}, {where: 'BL', why: 'outer', text: '最外面約 0.1 mm 和背景分不開、沒檢查'}]},
    corner_asks: [{face: 'back', where: 'BR', key: 'corner:BR', value: val, why: 'faint', text: '這張照片在這裡看不出淡的磨白，判不了有沒有磨白'},
                  {face: 'back', where: 'BL', key: 'corner:BL', value: null, why: 'outer', text: '最外面約 0.1 mm 和背景分不開、沒檢查'}]} : {})});
const tick = async () => { for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0)); };
const sheetNow = () => ({text: txt(sh), btns: find(sh, (x) => x.tag === 'button' && /pick/.test(cls(x))).map((b) => [txt(b), b.attrs['aria-pressed']]),
  img: (find(sh, (x) => x.tag === 'img')[0] || {attrs: {}}).attrs.src || null});
const press = async (root, word) => { find(root, (x) => x.tag === 'button' && txt(x).includes(word))[0].attrs.onclick(); await tick(); };
"""
ASK_SCAN_NAMES = ASK_NAMES + ["CORNER_WORD", "cornerBest", "cornerStatus", "?askBody", "?askRow", "?setCorner", "openCorner", "ledger"]


@needs_node
def test_w7d_a_corner_the_tool_did_not_judge_opens_its_close_up_with_two_choices():
    # W1（一次掃描）：程式沒判的角（伺服器的 corner_asks）點開是放大圖、一句看什麼、伺服器那一句為什麼判不了、有白邊（是傷）／沒有；
    # 亮著的再按一次取消；伺服器不收（400）就寫它的原因；沒有一句叫人重拍或換背景。舊的伺服器（沒有 corner_asks）照舊，不出現這兩個按鈕
    body = """
      S.r = R(null); openCorner('back', 'BR'); const a = sheetNow();
      await press(sh, '有白邊'); const b = sheetNow(), sent1 = SENT.map((x) => x[1]);
      SENT.length = 0; await press(sh, '有白邊'); const sent2 = SENT.map((x) => x[1]);
      REFUSE = '程式在這個角已經找到確定的磨白或缺口'; S.r = R(null); openCorner('back', 'BR'); await press(sh, '沒有'); const refused = TOAST; REFUSE = null;
      S.r = R(null, false); openCorner('back', 'BL'); const old = sheetNow();
      S.r = R(null); const led = ledger(S.r); const go = find({kids: [led].flat(4)}, (x) => x.tag === 'button' && /放大圖/.test(txt(x)));
      sh.kids = []; go[0].attrs.onclick(); const fromLedger = sheetNow();
      return {a, b, sent1, sent2, refused, old, nGo: go.length, fromLedger};"""
    o = run_async(ASK_SCAN_NAMES, body, ASK_STUBS)
    a = o["a"]
    assert a["btns"] == [["有白邊（是傷）", "false"], ["沒有", "false"]]
    assert "最尖" in a["text"] and "白" in a["text"] and "看不出淡的磨白" in a["text"]          # 看什麼＋伺服器的原因
    assert a["img"] == "/api/scan/sid1/corner/back/br.jpg"                                     # 只有卡片的四角近拍
    assert not re.search(r"重拍|再拍|背景", a["text"].replace("和背景分不開", ""))
    assert o["b"]["btns"][0] == ["有白邊（是傷）", "true"] and "再按一次取消" in o["b"]["text"]
    assert o["sent1"] == [{"face": "back", "id": "corner:BR", "value": "damage"}] and o["sent2"] == [{"face": "back", "id": "corner:BR", "value": None}]
    assert o["refused"] == "程式在這個角已經找到確定的磨白或缺口"
    assert o["old"]["btns"] == [] and "有白邊" not in o["old"]["text"]
    assert o["nGo"] == 2 and o["fromLedger"]["btns"][0][0] == "有白邊（是傷）"                # 四角四邊的表：兩個沒判的角都點得開


@needs_node
def test_w7d_corner_tiles_follow_the_server_unchecked_list_and_your_choice():
    # 伺服器說沒檢查的角（c886 背面右下角：白 0.2 mm、看不出淡的磨白）就是沒檢查，不自己寫成「有一點白」；你判了就照你判的畫；
    # 可以自己判的角提示是點開放大圖，不是換背景
    body = """
      const t = cornerStatus(R(null).faces.back, R(null), 'back'), old = cornerStatus(R(null, false).faces.back, R(null, false), 'back');
      const own = cornerStatus(R('damage').faces.back, R('damage'), 'back'), not = cornerStatus(R('not').faces.back, R('not'), 'back');
      return [t.BR.k, t.BR.tip, t.BL.tip, old.BR.k, own.BR.k, own.BR.own, not.BR.k, t.BL.text];"""
    br, tip, bltip, old, ownk, own, notk, bltext = run_async(ASK_SCAN_NAMES, body, ASK_STUBS)
    assert br == "unk" and "放大圖" in tip and "放大圖" in bltip and "背景再拍" not in bltext
    assert old == "seen"                                                                       # 舊的伺服器：照以前自己算
    assert (ownk, own, notk) == ("dmg", "damage", "ok")


@needs_node
def test_w7d_skip_tips_never_ask_to_change_the_background_or_the_lamp():
    stubs = "const gradedOf = () => false, hasVideo = () => false, packLoaded = () => false, packFailed = () => false;\n"
    body = "return [skipTip({}, 'back', '最外圈和背景分不開'), skipTip({}, 'front', FOIL_WHY)];"
    outer, foil = run_js(["SLAB_OUTER_WHY", "?SLAB_FAINT_WHY", "FAINT_WHY", "FOIL_WHY", "?FOIL_TIP", "LONG_TIP", "NOPACK_TIP", "skipTip"], body, stubs)
    assert outer is None and "燈" not in foil
    assert "換深色" not in JS and "拿燈" not in JS


CARD_ASK_STUBS = MK_STUBS.replace("cardImg = () => null", "cardImg = (s) => h('img', {src: s[0]})").replace(
    "const resultOf = async (sid) => ({id: sid, labels: {back: LAB ? {x: LAB} : {}, front: LAB ? {x: LAB} : {}}});", """
const VAL = {a: null, b: null}, SENT = [], RES = {}; let REFUSE = null, TOAST = '', NC = null;
const RS = (sid) => ({id: sid, faces: {front: {px_per_mm: sid === 'a' ? 25 : 21}}, verdict: {corner_asks: [
  {face: 'front', where: 'TL', key: 'corner:TL', value: VAL[sid], why: 'foil', text: '看過了，找到的記號會列出來；很小、很淡的磨白在這裡可能看漏，沒有記號不代表乾淨'}]}});
const resultOf = async (sid) => RS(sid);
const api = async (path, body) => { const sid = path.split('/')[3]; SENT.push([sid, body]); if (REFUSE) throw {error: REFUSE, advice: '', status: 400};
  VAL[sid] = body.value; return {result: RS(sid)}; };
const toast = (t) => { TOAST = t; }, reloadCard = async () => NC;
const tick2 = async () => { for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0)); };
const now = () => ({text: txt(OUT), img: (find(OUT, (x) => x.tag === 'img')[0] || {attrs: {}}).attrs.src || null,
  btns: find(OUT, (x) => x.tag === 'button' && /pick/.test(cls(x))).map((b) => [txt(b), b.attrs['aria-pressed']])});
const press = async (word) => { find(OUT, (x) => x.tag === 'button' && txt(x).includes(word))[0].attrs.onclick(); await tick2(); };
""")
CARD_ASK_NAMES = MK_NAMES + ["?ASK_WORD", "?ASK_LOOK", "?ASK_GLARE_LOOK", "?askGlare", "?askOf", "?cornerUrl", "?askBody", "?askRow", "?askDrawer", "?keepRes", "?askSite"]


@needs_node
def test_w7d_card_corner_nobody_could_judge_opens_the_sharpest_close_up_and_labels_every_scan():
    # W1（整張卡）：每一次都沒看清楚的角（伺服器的 askable_in）：最清楚那一次的放大圖、兩個選擇；標在每一次程式判不了的掃描上；
    # 標完照伺服器重算的卡片換成新的樣子；再按一次取消；伺服器不收就寫它的原因。舊的伺服器（沒有 askable_in）：抽屜照舊
    body = """
      const c = pcard(true), s = S_('front', 'corner', 'TL', 'unseen', 'whitening', {key: 'u-tl', seen_in: [], not_seen_in: [], askable_in: ['a', 'b']});
      c.merged.sites.push(s);
      markDrawer(c, s); await tick2(); const a = now();
      NC = {id: 'c', merged: {sites: [Object.assign({}, s, {status: 'clean', owner_not_in: ['a', 'b'], not_seen_in: ['a', 'b']})]}};
      await press('沒有'); const sent1 = SENT.splice(0), b = now(), t1 = TOAST;
      await press('沒有'); const sent2 = SENT.splice(0);
      REFUSE = '這個角程式已經判過了'; await press('有白邊'); const refused = TOAST; REFUSE = null;
      const old = Object.assign({}, s, {key: 'old', askable_in: undefined}); markDrawer(c, old); await tick2();
      return {a, b, sent1, sent2, t1, refused, old: now()};"""
    o = run_async(CARD_ASK_NAMES, body, CARD_ASK_STUBS)
    assert o["a"]["btns"] == [["有白邊（是傷）", "false"], ["沒有", "false"]]
    assert o["a"]["img"] == "/api/scan/a/corner/front/tl.jpg"                                 # 25 px/mm 那一次，不是 21 的
    assert "最尖" in o["a"]["text"] and "沒有記號不代表乾淨" in o["a"]["text"] and not re.search(r"重拍|再拍|換.{0,3}背景", o["a"]["text"])
    assert o["sent1"] == [["a", {"face": "front", "id": "corner:TL", "value": "not"}], ["b", {"face": "front", "id": "corner:TL", "value": "not"}]]
    assert "2 次掃描都標了" in o["t1"] and o["b"]["btns"][1] == ["沒有", "true"]                 # 換成伺服器重算的：你說沒有、亮著
    assert [x[1]["value"] for x in o["sent2"]] == [None, None]
    assert o["refused"] == "這個角程式已經判過了"
    assert "有白邊" not in o["old"]["text"]


@needs_node
def test_w7d_a_corner_you_marked_reads_as_yours_not_as_a_score():
    # 你說有白邊的角：卡角寫「你說有白邊」、不寫程式的分數（伺服器給的分數是 0）；你說沒有的角寫「你說沒有」
    body = """
      const c = pcard(true);
      c.merged.sites = c.merged.sites.filter((s) => !(s.face === 'front' && s.zone === 'corner'));
      c.merged.sites.push(S_('front', 'corner', 'TR', 'decisive', 'whitening', {key: 'o-tr', score: 0, seen_in: ['a'], ids: {a: ['corner:TR']}}));
      c.merged.sites.push(S_('front', 'corner', 'BL', 'clean', 'whitening', {key: 'o-bl', score: null, seen_in: [], not_seen_in: ['a'], owner_not_in: ['a'], askable_in: ['a']}));
      const cm = cornerMarks(c, 'front'), row = siteRow(c, c.merged.sites.find((s) => s.key === 'o-tr'), 1, false);
      return [cm.TR.what, cm.TR.score, cm.BL.what, find(row, (x) => /srow-s/.test(cls(x))).length, askScans(c, c.merged.sites.find((s) => s.key === 'o-tr'))];"""
    tr, score, bl, nscore, asks = run_async(PRINT_NAMES, body, PRINT_STUBS)
    assert tr == "你說有白邊" and score is None and bl == "你說沒有" and nscore == 0 and asks == ["a"]


def test_w7d_print_button_follows_the_server_printable_flag():
    body = """return [printable({zone: 'edge', kind: 'whitening', printable: false}), printable({zone: 'corner', kind: 'whitening', printable: true}),
      printable({zone: 'edge', kind: 'whitening'}), printable({zone: 'corner', kind: 'whitening'})];"""
    assert run_js(["printable"], body) == [False, True, True, False]


@needs_node
def test_w7d_slab_card_lists_the_kept_marks_with_the_servers_line_and_no_count():
    # W3：隔著評級盒：伺服器留下來的記號（兩次以上同一個位置看到的）和它那一句（另有幾處只有一次看到、沒有列出來）；
    # 沒有像傷的處數那樣的數字（標題沒有數字、預覽沒有大數字的格子）
    body = """
      const c = card(false); c.merged.through_slab = true;
      c.merged.notes = ['隔著評級盒拍的：每一處都只供參考', '另有 41 處只有一次掃描看到、別次同一個位置沒有，多半是塑膠上的灰塵或反光，沒有列出來'];
      const tab = [marksTab(c)].flat(4), sec = find({kids: tab}, (x) => (x.attrs || {}).id === 'grp-ref')[0];
      return [find(find(sec, (x) => x.tag === 'h3')[0], (x) => /\\bnum\\b/.test(cls(x))).length, txt(sec).includes('另有 41 處'), find(sec, (x) => /^srow k-/.test(cls(x))).length,
        txt({kids: tab}).split('另有 41 處').length - 1];"""
    nnum, note, rows, times = run_async(FOLD_NAMES, body, FOLD_STUBS)
    assert nnum == 0 and note and rows > 0 and times == 1                                    # 那一句只出現一次（在清單上面）
    dp = fn("drawPreview")
    assert "count('ref'" not in dp and "n.ref" not in dp


def test_w7d_card_name_says_official_only_when_the_picture_matched():
    body = """
      const c = (oid, by) => ({name_by: by || 'scan', scan_list: [{id: 'a', created: '1', official_id: null}, {id: 'b', created: '2', official_id: oid}]});
      return [nameNote(c('xyp-XY04')), nameNote(c(null)), nameNote(c(null, 'user')), nameNote({name_by: 'scan', scan_list: [{id: 'a'}]})];"""
    ok, read, user, old = run_js(["scansOf", "nameNote"], body)
    assert "官方卡" in ok and "沒有用官方卡圖對過" in read and "改" in read and user is None
    assert old is None                                                                        # 舊的伺服器沒有這一欄：不說
    lt = fn("logTab")
    assert "nameNote(c)" in lt and "'改名'" in lt                                             # 改名一直都在


@needs_node
def test_w7d_print_ring_is_drawn_on_top_and_answers_a_44px_tap():
    # W5：印刷瑕疵的圈（Sylveon 背面下邊 57.5 mm，貼著右下角的號碼）畫在號碼上面；圈的 44 px 見方都點得到，點在號碼上還是那個角
    body = """
      const c = pcard(true); c.merged.sites.push(S_('back', 'corner', 'BR', 'decisive', 'whitening', {key: 'br', x_mm: 63, y_mm: 88}));
      const ppx = 210 / 65, prt = c.merged.sites.find((s) => s.status === 'print');
      const at = (dx, dy) => { const s = tapSite(c, 'back', prt.x_mm + dx / ppx, prt.y_mm + dy / ppx, ppx); return s && s.key; };
      const order = marksLayer(c, 'back').kids.map((k) => cls(k));
      return [at(-20, 0), at(0, -20), at(0, 18), tapSite(c, 'back', 63, 88, ppx).key, order.lastIndexOf('mk-print') > order.lastIndexOf('mk-decisive'), prt.key];"""
    left, up, down, badge, on_top, key = run_async(FOLD_NAMES + ["?tapSite", "marksLayer"], body, PRINT_STUBS)
    assert left == key and up == key and down == key and badge == "br" and on_top
    assert last_decl(".pv .d-card .proofc::after", "inset") == "-22px -12px"                  # 貼著切邊的圈：卡片外面 22 px 也點得到
    assert "tapSite(c, face, x, y, r.width / VB_W)" in fn("drawPreview")


def test_w7d_row_buttons_are_44px_tall():
    assert last_decl(".srow-q .btn", "min-height") == "44px" and last_decl(".ledger td .ask-go", "min-height") == "44px"


@needs_node
def test_w7d_print_label_sheet_header_says_print_first():
    # W5：標了印刷瑕疵的候選：抽屜標題先寫印刷瑕疵，程式原本看成的（白邊／磨白）放在小一行
    body = """
      S.r = sheetR('print', true); openSheet({face: 'back', id: 'p1'}); const t = find(sh, (x) => cls(x) === 'sh-title')[0];
      S.r = sheetR(null, true); openSheet({face: 'back', id: 'p1'}); const u = find(sh, (x) => cls(x) === 'sh-title')[0];
      return [t.kids.map(txt), u.kids.map(txt)];"""
    prt, plain = run_async(SHEET_NAMES, body, SHEET_STUBS)
    assert prt == ["下邊", "背面・印刷瑕疵（出廠就有）", "程式原本看成白邊／磨白"]
    assert plain == ["下邊", "背面・白邊／磨白"]


def test_w7d_scan_count_and_numbering_count_the_same_scans_as_the_server():
    # W5：卡片頁上面寫 5 次掃描、伺服器寫 4 次合起來、「第 N 次」只數合進來的：沒合進來的那次不編號，寫「沒合進來」
    body = """
      const L = ['1', '2', '3', '4', '5'].map((k) => ({id: 's' + k, created: '2026-12-1' + k}));
      const c = {scan_list: L, merged: {scans_used: ['s1', 's2', 's4', 's5']}}, old = {scan_list: L};
      return [scanCount(c), scanCount(old), L.map((x, i) => scanNo(c, x, i)), scanNo(old, L[3], 3)];"""
    cnt, old, nos, oldno = run_js(["scansOf", "scanNo", "scanCount"], body)
    assert cnt == "5 次掃描・4 次合起來" and old == "5 次掃描"
    assert nos == ["第 1 次・", "第 2 次・", "沒合進來・", "第 3 次・", "第 4 次・"] and oldno == "第 4 次・"
    assert "scanCount(c)" in fn("drawPreview") and "scanNo(cc, x, i)" in fn("drawDetail")


def test_w7d_slab_faint_edges_say_it_is_the_slab_not_the_photo():
    # 2bb3（評級盒）背面的邊：伺服器寫「隔著評級盒看不出淡的磨白，是盒子的關係」，頁面不能寫成「這張照片…」（像是照片的問題）
    stubs = "const SLAB_OUTER_WHY = 'box', FAINT_WHY = '這張照片在這裡看不出淡的磨白', LOWRES_WHY = 'low', FOIL_WHY = 'foil', zoneSkip = () => null;\n"
    body = """const d = {in_slab: true, zones: {edges: {top: {}}}}, r = (slab) => ({verdict: {unchecked: {back: [{where: 'top', why: 'faint', slab}]}}});
      return [skipOf(r(true), d, 'back', 'edges', 'top'), skipOf(r(false), {zones: d.zones}, 'back', 'edges', 'top')];"""
    slab, plain = run_js(["?SLAB_FAINT_WHY", "SKIP_OF", "skipOf"], body, stubs)
    assert "評級盒" in slab and "照片" not in slab and plain == "這張照片在這裡看不出淡的磨白"


# ================================================================ 第 7d 輪修（網頁審查 check-web 找到的）：每一個先重現，修之前這些測試會失敗
@needs_node
def test_w7d_fix_ask_sheet_puts_the_reason_above_the_close_up_and_fits_the_close_up_above_the_buttons():
    # 審查：一次掃描的角，抽屜裡 280 px 的放大圖底下被按鈕蓋住（下面兩個角最尖的那一點就在底下），「程式在這裡判不了」那一句整個在按鈕下面。
    # 原因放在圖上面；抽屜的本體排成一欄，圖用剩下的高度（最多 280 px），圖和原因都在按鈕上面
    body = """S.r = R(null); openCorner('back', 'BL'); const b = find(sh, (x) => /\\bsh-body\\b/.test(cls(x)))[0];
      return [cls(b), b.kids.map(cls)];"""
    bcls, order = run_async(ASK_SCAN_NAMES, body, ASK_STUBS)
    assert "ask" in bcls.split()
    assert order.index("ask-look") < order.index("note ask-why") < order.index("ask-img")
    assert last_decl("#sheet .sh-body.ask", "display") == "flex" and last_decl("#sheet .sh-body.ask", "flex-direction") == "column"
    assert last_decl("#sheet .sh-body.ask .ask-img", "flex") == "1 1 0" and last_decl("#sheet .sh-body.ask .ask-img", "max-height") == "280px"
    assert last_decl("#sheet .sh-body.ask .ask-img", "aspect-ratio") == "1" and last_decl("#sheet .sh-body.ask .ask-img", "width") == "auto"


GLARE_STUBS = ASK_STUBS + """
let PF = false; const hasVideo = (r, f) => !!((r.faces || {})[f] || {}).sweep, packFailed = () => PF;
const spotPanes = (r, f, c) => h('div', {class: 'spot2', 'data-at': c.x_mm + ',' + c.y_mm});
const RG = (sweep = true) => { const r = R(null); r.faces.back.sweep = sweep ? {frames: 24} : null;
  r.verdict.corner_asks[1] = {face: 'back', where: 'BL', key: 'corner:BL', value: null, x_mm: 0, y_mm: 88, why: 'glare', text: '反光或閃膜擋住，沒檢查'}; return r; };
const vbtn = () => find(sh, (x) => x.tag === 'button' && txt(x).includes('在影片畫面裡看這個角')).length;
"""


@needs_node
def test_w7d_fix_a_glared_corner_opens_the_video_frame_from_its_sheet():
    # 審查：被反光擋住的角（d880 背面左上、右上；c886 正面右上）放大圖也被反光蓋著，伺服器說「反光的地方在影片畫面裡拖光看」，
    # 抽屜卻沒有路到影片畫面。有掃光影片（畫面沒有做不成）：多一個「在影片畫面裡看這個角」，看什麼那一句先叫人找沒有反光的那一格；
    # 按了換成照片／影片畫面對照（和候選抽屜同一個）和一條拖光的橫條。不是反光的、沒有影片的、影片畫面做不成的：照舊
    body = """
      S.r = RG(); openCorner('back', 'BL'); const a = {n: vbtn(), look: txt(find(sh, (x) => cls(x) === 'ask-look')[0])};
      if (a.n) await press(sh, '在影片畫面裡看這個角');
      const spot = find(sh, (x) => cls(x) === 'spot2').map((x) => x.attrs['data-at']), range = find(sh, (x) => x.tag === 'input' && x.attrs.type === 'range').length;
      openCorner('back', 'BR'); const faint = vbtn();
      PF = true; S.r = RG(); openCorner('back', 'BL'); const failed = vbtn(); PF = false;
      S.r = RG(false); openCorner('back', 'BL'); const novideo = {n: vbtn(), look: txt(find(sh, (x) => cls(x) === 'ask-look')[0])};
      return {a, spot, range, faint, failed, novideo};"""
    o = run_async(ASK_SCAN_NAMES, body, GLARE_STUBS)
    assert o["a"]["n"] == 1 and "沒有反光的那一格" in o["a"]["look"]
    assert o["spot"] == ["0,88"] and o["range"] == 1
    assert o["faint"] == 0 and o["failed"] == 0 and o["novideo"]["n"] == 0 and "沒有反光" not in o["novideo"]["look"]


@needs_node
def test_w7d_fix_a_glared_corner_on_the_card_page_links_to_the_scan_with_a_video():
    # 整張卡：每一次都判不了的角裡有被反光擋住、那一次有掃光影片的：抽屜多一個「在影片畫面裡看這個角」，到那一次的照片、打開這個角
    stubs = "let WHY = 'glare'; const SW = {a: false, b: true}, hasVideo = (r, f) => !!((r.faces || {})[f] || {}).sweep, packFailed = () => false;\n" + \
        CARD_ASK_STUBS.replace("why: 'foil', text: '看過了，找到的記號會列出來；很小、很淡的磨白在這裡可能看漏，沒有記號不代表乾淨'", "why: WHY, text: '反光或閃膜擋住，沒檢查'") \
        .replace("faces: {front: {px_per_mm: sid === 'a' ? 25 : 21}}", "faces: {front: {px_per_mm: sid === 'a' ? 25 : 21, sweep: SW[sid] ? {frames: 24} : null}}")
    body = """
      const c = pcard(true), s = S_('front', 'corner', 'TL', 'unseen', 'whitening', {key: 'u-tl', seen_in: [], not_seen_in: [], askable_in: ['a', 'b']});
      c.id = 'c'; c.merged.sites.push(s);
      const link = () => find(OUT, (x) => x.tag === 'a' && txt(x).includes('在影片畫面裡看這個角'));
      markDrawer(c, s); await tick2(); const a = link().map((x) => x.attrs.href), look = now().text;
      a.length && link()[0].attrs.onclick(); const go = V.openCorner || null;
      WHY = 'faint'; markDrawer(c, s); await tick2(); const faint = link().length;
      return {a, look, go, faint};"""
    o = run_async(CARD_ASK_NAMES, body, stubs)
    assert o["a"] == ["#/card/c/d/photo/b"] and "沒有反光的那一格" in o["look"]
    assert o["go"] == {"face": "front", "where": "TL"} and o["faint"] == 0
    d = fn("detailPage")
    assert "if (V.openCorner && r) {" in d and "openCorner(k.face, k.where, true)" in d                     # 直接打開影片畫面


@needs_node
def test_w7d_fix_seen_line_says_which_scans_are_your_own_eye():
    # 審查：Sylveon 背面右下角程式在 2 次掃描看到，你在 c886 的放大圖說有白邊，卡片頁寫成「3 次掃描都看到」。你看的那一次分開寫
    body = """
      const c = {merged: {scans_used: ['a', 'b', 'c', 'd']}};
      const mixed = {zone: 'corner', where: 'BR', status: 'decisive', seen_in: ['a', 'b', 'c'], ids: {a: ['corner-BR-x619-y865'], b: ['corner-BR-x618-y868'], c: ['corner:BR']}};
      const tool = {zone: 'corner', where: 'BR', status: 'decisive', seen_in: ['a', 'b'], ids: {a: ['corner-BR-x619-y865'], b: ['corner-BR-x618-y868']}};
      return [seenLine(c, mixed), seenLine(c, tool)];"""
    mixed, tool = run_async(FOLD_NAMES, body, FOLD_STUBS)
    assert mixed == "2 次掃描看到・1 次是你看放大圖說的（共 4 次）"
    assert tool == "2 次掃描都看到（共 4 次）"


@needs_node
def test_w7d_fix_seen_line_for_full_art_foil_corners_does_not_say_not_seen_clearly():
    # 審查：Umbreon 四個正面角上面寫「看過了，沒有記號不代表乾淨」，下面卻寫「2 次掃描都沒看清楚」，兩句打架
    body = """
      SCANS = [{id: 'a', created: '2026-12-01T10:00', faces: ['front', 'back'], corners: {front: {TL: {k: 'unk', why: 'foil'}}}},
               {id: 'b', created: '2026-12-02T10:00', faces: ['front', 'back'], corners: {front: {TL: {k: 'unk', why: '%s'}}}}];
      const s = {key: 'front-TL', face: 'front', zone: 'corner', where: 'TL', where_zh: '左上角', kind: null, status: 'unseen', x_mm: 0, y_mm: 0,
        seen_in: [], not_seen_in: [], unseen_in: ['a', 'b'], score: null};
      const c = {merged: {through_slab: false, scans_used: ['a', 'b'], sites: [s]}};
      return [siteWhat(c, s), seenLine(c, s)];"""
    what, line = run_async(DRAWER_NAMES, body % "foil", DRAWER_STUBS)
    assert "沒有記號不代表乾淨" in what and line == "2 次掃描都是滿版卡的角"
    what, line = run_async(DRAWER_NAMES, body % "glare", DRAWER_STUBS)                # 原因不一樣的：照舊
    assert line == "2 次掃描都沒看清楚"



@needs_node
def test_w7d_fix_slab_reference_rows_have_no_score_and_say_looks_like():
    # 審查：PSA 10 評級盒裡的卡，留下來的記號一行一行寫「摺痕或長壓痕 16.5」，像一張傷的清單；「只供參考」第一屏寫了四次。
    # 隔著盒子的那幾行：不寫分數，種類前面加「看起來像」；標題旁邊那句「只供參考，不算傷」拿掉（上面一句、伺服器一句、收起來那一行已經講了）
    body = """
      const c = card(false); c.merged.through_slab = true; c.merged.notes = ['隔著評級盒拍的：每一處都只供參考'];
      c.merged.sites[0].kind = '疑似污漬／髒汙';                                              // 「看起來像疑似…」不通：疑似拿掉
      const tab = [marksTab(c)].flat(4), sec = find({kids: tab}, (x) => (x.attrs || {}).id === 'grp-ref')[0];
      const rows = find(sec, (x) => /^srow k-/.test(cls(x)));
      return [rows.length, rows.map((r) => find(r, (x) => /srow-s/.test(cls(x))).length), rows.map((r) => txt(find(r, (x) => x.tag === 'small')[0])),
        txt(find(sec, (x) => x.tag === 'h3')[0])];"""
    n, scores, kinds, h3 = run_async(FOLD_NAMES, body, FOLD_STUBS)
    assert n > 0 and set(scores) == {0} and all(k.startswith("看起來像") for k in kinds) and "看起來像污漬／髒汙" in kinds
    assert "只供參考" not in h3
    body2 = "const c = card(false); return [txt(find(siteRow(c, c.merged.sites[0], 1, false), (x) => x.tag === 'small')[0]), find(siteRow(c, c.merged.sites[0], 1, false), (x) => /srow-s/.test(cls(x))).length];"
    plain, nsc = run_async(FOLD_NAMES, body2, FOLD_STUBS)
    assert not plain.startswith("看起來像") and nsc == 1                                       # 不是評級盒：照舊


# ---------------------------------------------------------------- 審查：34 個單一規則的改動有 21 個 test_web.py 照樣全過；這些把畫面上的規則釘住
@needs_node
def test_w7d_fix_pins_the_corner_strip_sheet_title_and_ledger_for_your_own_choice():
    body = """
      const strip = cornerStrip(R('damage'), 'back'), head = txt(find(strip, (x) => cls(x) === 'cs-head')[0]);
      const tile = txt(find(strip, (x) => /\\bctile\\b/.test(cls(x)))[3]);
      S.r = R('damage'); openCorner('back', 'BR'); const title = txt(find(sh, (x) => cls(x) === 'sh-title')[0]);
      const led = txt({kids: [ledger(R('not'))].flat(4)});
      return [head, tile, title, led];"""
    head, tile, title, led = run_async(ASK_SCAN_NAMES + ["cornerStrip"], body, ASK_STUBS)
    assert head == "背面四個角1 個角你說有白邊・1 個角沒檢查：點開看放大圖，自己判有沒有白邊"
    assert "你說有白邊" in tile and "你說有白邊" in title and "你說沒有" in led


@needs_node
def test_w7d_fix_pins_the_card_drawer_when_scans_disagree_and_the_slab_guard():
    stubs = CARD_ASK_STUBS.replace("const VAL = {a: null, b: null}", "const VAL = {a: 'damage', b: null}")
    body = """
      const c = pcard(true), s = S_('front', 'corner', 'TL', 'unseen', 'whitening', {key: 'u-tl', seen_in: [], not_seen_in: [], askable_in: ['a', 'b']});
      c.merged.sites.push(s); markDrawer(c, s); await tick2(); const btns = now().btns;
      const slab = Object.assign({}, c, {merged: Object.assign({}, c.merged, {through_slab: true})});
      return [btns, askScans(slab, s)];"""
    btns, slab = run_async(CARD_ASK_NAMES, body, stubs)
    assert btns == [["有白邊（是傷）", "false"], ["沒有", "false"]] and slab == []


def test_w7d_fix_pins_own_only_site_words():
    stubs = """const PRINT_WORD = 'p', SLAB_UNSEEN = 'slab', UNK_WORD = {}, unseenWhy = () => null, scansOf = () => [];
const c = {merged: {scans_used: ['a', 'b']}};\n"""
    body = """
      const own = {zone: 'corner', where: 'TR', status: 'decisive', seen_in: ['a'], ids: {a: ['corner:TR']}, kind_zh: '白邊／磨白'};
      const mix = {zone: 'corner', where: 'TR', status: 'decisive', seen_in: ['a', 'b'], ids: {a: ['corner:TR'], b: []}, kind_zh: '白邊／磨白'};
      const clean = {zone: 'corner', where: 'BL', status: 'clean', not_seen_in: ['a', 'b'], owner_not_in: ['a']};
      return [ownOnly(own), ownOnly(mix), siteWhat(c, own), seenLine(c, own), siteWhat(c, clean), siteWhat(c, Object.assign({}, clean, {owner_not_in: []}))];"""
    o = run_js(["ownOnly", "siteWhat", "seenLine"], body, stubs)
    assert o == [True, False, "你看過放大圖，說有白邊（算傷）", "程式沒判，你看了 1 次掃描的放大圖", "你看過放大圖，說沒有白邊", "看過，沒有磨白"]


@needs_node
def test_w7d_fix_pins_the_unseen_hint_the_empty_slab_fold_and_slab_taps():
    body = """
      const c = card(false); c.merged.sites.find((s) => s.status === 'unseen').askable_in = ['a'];
      const hint = (cc) => txt(find(find({kids: [marksTab(cc)].flat(4)}, (x) => (x.attrs || {}).id === 'grp-unseen')[0], (x) => x.tag === 'small')[0]);
      const ask = hint(c), old = hint(card(false));
      const slab = card(false); slab.merged.through_slab = true; slab.merged.sites = slab.merged.sites.filter((s) => s.status === 'clean' || s.status === 'unseen');
      const sec = find({kids: [marksTab(slab)].flat(4)}, (x) => (x.attrs || {}).id === 'grp-ref')[0];
      // 隔著盒子的記號沒有號碼方塊：點卡片挑最近的那一處，不讓「疑似」的號碼方塊優先
      const s2 = card(false); s2.merged.through_slab = true;
      s2.merged.sites = [S_('front', 'border', 'top', 'suspect', 'dent', {key: 'sus', x_mm: 30.5, y_mm: 40}), S_('front', 'border', 'top', 'print', 'print', {key: 'prt', x_mm: 30.1, y_mm: 40})];
      return [ask, old, find(sec, (x) => x.tag === 'details').length, tapSite(s2, 'front', 30, 40, 3).key];"""
    ask, old, folds, tap = run_async(FOLD_NAMES + ["?tapSite"], body, FOLD_STUBS)
    assert ask == "點一行看放大圖，自己判有沒有白邊" and old == "沒檢查不等於沒問題" and folds == 0 and tap == "prt"


def test_w7d_fix_pins_skip_words_and_scan_count():
    stubs = "const SLAB_OUTER_WHY = 'box', SLAB_FAINT_WHY = 'sfaint', FAINT_WHY = 'faint', LOWRES_WHY = 'low', FOIL_WHY = 'foil', zoneSkip = () => 'mine';\n" + \
        "const gradedOf = () => false, hasVideo = () => false, packLoaded = () => false, packFailed = () => false;\n"
    body = """const d = {zones: {corners: {TL: {}}}}, r = {verdict: {unchecked: {back: []}}};
      const L = ['1', '2', '3', '4'].map((k) => ({id: 's' + k, created: '2026-12-1' + k}));
      return [skipOf(r, d, 'back', 'corners', 'TL'), SKIP_OF.glare(), SKIP_OF.outer({}, {in_slab: true}), SKIP_OF.outer({}, {}),
        SKIP_OF.faint({text: '解析度不夠'}, {}), SKIP_OF.faint({text: 'x'}, {}), skipTip({}, 'back', SLAB_FAINT_WHY), scanCount({scan_list: L, merged: {scans_used: L.map((x) => x.id)}})];"""
    o = run_js(["SKIP_OF", "skipOf", "FOIL_TIP", "LONG_TIP", "NOPACK_TIP", "skipTip", "scansOf", "scanCount"], body, stubs)
    assert o == [None, "反光或閃膜擋住", "box", "最外圈和背景分不開", "low", "faint", None, "4 次掃描"]


def test_w7d_fix_ask_buttons_are_at_least_44px():
    assert int(last_decl(".pick", "min-height").rstrip("px")) >= 44


# ================================================================ 第 7e 輪（web）：只看到一次的小白點收成一行、照片的新遮罩、影片畫面還在做、留下來的四件事
# 每一個在第 7d 輪的網頁（5c57a45 的 app.js、app.css）上先失敗（out/build/wf7e/web/head_fail.txt）
DUST_STUBS = """
const FACE = {front: '正面', back: '背面'}, PRINT_WORD = '印刷瑕疵（出廠就有）', SLAB_REF_TEXT = '只供參考', STRONG = 3;
const S = {all: {}, sel: null, marks: true, adj: null, redrawLists() {}};
const numText = (t) => t, secHead = (no, title, aside) => h('div', {class: 'sec-head'}, no, title, aside), gradedOf = () => false;
const hasVideo = () => true, tipAfter = () => null, labelsOf = (r, f) => ((r.labels || {})[f]) || {};
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id);
const findRow = (r, f, c) => h('button', {class: 'frow', 'data-id': c.id}, c.id);
const candGlyph = () => 'unsure', candTag = (c) => c.id, VB_W = 65, VB_H = 90;
const DUST = {n: 2, items: [{face: 'back', id: 'd1'}, {face: 'back', id: 'd2'}], text: '另有 2 個小白點只在這張照片看到，多半是灰塵：把灰塵吹掉再掃一次，還在的才會列出來'};
const R = (dust, labels) => ({id: 'x', labels: labels || {}, faces: {back: {ok: true, located: true, zones: {}, unjudged: [],
    candidates: ['s1', 'd1', 'd2'].map((id) => ({id, class: 'unsure', x_mm: 5, y_mm: 5}))}},
  verdict: Object.assign({state: 'no10', blockers: [], weak: [], prints: [], stains: [{face: 'back', id: 's1'}], note_items: []}, dust ? {dust} : {})});
"""
DUST_NAMES = ["verdictOf", "?foldedDust", "pinsLayer", "?RELIEF_TODO", "?stainAdvice", "listSections"]


@needs_node
def test_w7e_once_seen_specks_fold_into_one_line_that_opens_and_keeps_labels():
    # W1（一次掃描）：伺服器的 verdict.dust（第 7e 輪）收成一行：那一句（有個數）、點開才列、每一行照樣點得開（抽屜裡照樣按是傷／不是／印刷瑕疵）；
    # 卡上不畫那幾個號碼牌（點開那一個、你標過的照畫）。舊的伺服器沒有 dust：和以前一樣
    body = """
      const sec = (r) => find({kids: [listSections(r)].flat(4)}, (x) => (x.attrs || {}).id === 'sec-dust')[0] || null;
      const a = sec(R(DUST)), old = sec(R(null));
      const pins = (r) => find(pinsLayer(r, r.faces.back, 'back', {s1: [5, 5], d1: [5, 5], d2: [5, 5]}), (x) => /\\bpin\\b/.test(cls(x))).map((x) => x.attrs['data-id']);
      const p0 = pins(R(DUST)), pOld = pins(R(null)), pLab = pins(R(DUST, {back: {d2: 'damage'}}));
      S.sel = {face: 'back', id: 'd1'}; const pSel = pins(R(DUST)); S.sel = null;
      return {tag: a && a.tag, summary: a && txt(find(a, (x) => x.tag === 'summary')[0]), rows: a ? find(a, (x) => cls(x) === 'frow').map((x) => x.attrs['data-id']) : [],
        old, p0, pOld, pLab, pSel};"""
    o = run_async(DUST_NAMES, body, DUST_STUBS)
    assert o["tag"] == "details" and o["summary"].startswith("另有 2 個小白點只在這張照片看到") and o["rows"] == ["d1", "d2"]
    assert o["old"] is None
    assert sorted(o["p0"]) == ["s1"] and sorted(o["pOld"]) == ["d1", "d2", "s1"]
    assert sorted(o["pLab"]) == ["d2", "s1"] and sorted(o["pSel"]) == ["d1", "s1"]
    assert "...(vv.dust ? vv.dust.items : [])" in fn("findingOrder")                     # 抽屜的上一個／下一個走得到
    assert "(d.candidates || []).filter((x) => !off.has(x.id) || x.id === on || lab[x.id])" in fn("exhibitBox")   # 點卡片：和畫出來的同一組
    assert last_decl("details.dust-fold summary>span", "display") == "block"            # 一整句（外面那一層 summary>span 是直排，數字會自己一行）


@needs_node
def test_w7e_card_folds_name_dust_and_veil_and_count_like_the_server():
    # W1（整張卡）：伺服器多了 fold = dust（只看到一次的小點）、veil（每一次都在邊框反光裡）。「只有一次看到、別次看清楚卻沒有」對這兩種不對：
    # 標題寫「先收起來的 N 處」，下面照種類各幾處；每一行寫伺服器那一句（fold_text）。只有舊的兩種時照舊。
    # 隔著評級盒的卡：收起來的不算在「只供參考」的記號裡（伺服器 counts.suspect 8、folded 2）；角上 veil 的不寫「看到一次」
    body = """
      const D = {fold: 'dust', fold_text: '只有第 2 次看到的小點，別次沒有在這裡看清楚：多半是灰塵'}, VL = {fold: 'veil', fold_text: '看到 3 次，每一次都在邊框反光的那一片裡'};
      const c = card(true);
      c.merged.sites.push(S_('back', 'interior', null, 'stain', 'stain', D), S_('back', 'interior', null, 'stain', 'stain', D),
                          S_('back', 'corner', 'TR', 'stain', 'stain', VL));
      const fb = find({kids: [marksTab(c)].flat(4)}, (x) => (x.attrs || {}).id === 'grp-fold')[0];
      const old = find({kids: [marksTab(card(true))].flat(4)}, (x) => (x.attrs || {}).id === 'grp-fold')[0];
      const lines = find(fb, (x) => /^srow k-/.test(cls(x))).map((r) => txt(find(r, (x) => x.tag === 'em')[0]));
      const slab = card(false); slab.merged.through_slab = true;
      slab.merged.sites.push(S_('front', 'border', 'top', 'suspect', 'dent', D), S_('front', 'border', 'left', 'suspect', 'dent', D));
      const ns = mergedCounts(slab.merged), sfb = find({kids: [marksTab(slab)].flat(4)}, (x) => (x.attrs || {}).id === 'grp-fold')[0];
      return {head: txt(find(fb, (x) => x.tag === 'summary')[0]), n: mergedCounts(c.merged).fold, lines, oldHead: txt(find(old, (x) => x.tag === 'summary')[0]),
        line: typeof foldLine === 'function' ? foldLine(siteGroups(c.merged).fold) : 'none', oldLine: typeof foldLine === 'function' ? foldLine(siteGroups(card(true).merged).fold) : null,
        slab: [ns.ref, ns.fold, find(sfb, (x) => cls(x).startsWith('srow-q')).length], veilCorner: cornerMarks(c, 'back').TR.what};"""
    o = run_async(FOLD_NAMES, body, FOLD_STUBS)
    assert o["n"] == 8 and o["head"].startswith("先收起來的 8 處") and FOLD_WORD_TEXT not in o["head"]
    assert "2 處只看到一次的小點（多半是灰塵）" in o["head"] and "1 處在邊框反光那一片裡" in o["head"] and "5 處別次看清楚卻沒有" in o["head"]
    assert "只有第 2 次看到的小點，別次沒有在這裡看清楚：多半是灰塵" in o["lines"] and "看到 3 次，每一次都在邊框反光的那一片裡" in o["lines"]
    assert o["oldHead"].startswith(FOLD_WORD_TEXT + "的 5 處") and o["oldLine"] is None
    assert o["line"] == "5 處別次看清楚卻沒有、2 處只看到一次的小點（多半是灰塵）、1 處在邊框反光那一片裡"
    assert o["slab"] == [15, 2, 0]                                                       # 隔著盒子：收起來的不在 15 處記號裡（以前 17），也沒有是傷／不是
    assert o["veilCorner"] == "在反光裡"
    dp = fn("drawPreview")
    assert "const kinds = m ? foldLine(siteGroups(m).fold) : null;" in dp and "'另有 ' + n.fold + ' 處先收起來：' + kinds" in dp


FOLD_WORD_TEXT = "只有一次看到、別次看清楚卻沒有"


PACK_STUBS = """
const PACK_WAIT_MS = 0, PACK_WAIT_MAX = 3, PACK_NET_MAX = 2;
const location = {hash: '#/card/c001/d/photo/x'};
const S = {r: {id: 'x'}, detail: {sid: 'x'}};
const window = {}, document = {querySelectorAll: () => []};
class Image { set src(v) { setTimeout(() => this.onload(), 0); } }
const packUrl = (r, f, name) => name, gradedOf = () => false;
const SLAB_OUTER_WHY = 'box', SLAB_FAINT_WHY = 'sfaint', FAINT_WHY = 'faint', LOWRES_WHY = 'low', FOIL_WHY = 'foil', FOIL_TIP = 'foiltip';
let PLAN = [];                                                    // 每一次要 manifest 回什麼：202（還在做）、'ok'、'bad'（做不成）
const fetch = async (url) => {
  if (url !== 'manifest.json') return {ok: true, status: 200};
  const k = PLAN.length > 1 ? PLAN.shift() : PLAN[0];
  if (k === 'net') throw new Error('offline');                    // 連不上 Mac（Wi-Fi 晃一下）
  if (k === 202) { return {status: 202, ok: false}; }
  return {status: 200, ok: true, json: async () => (k === 'ok' ? {usable: true, frames: [{file: '00.jpg'}, {file: '01.jpg'}]} : {usable: false, why_unusable: 'x', frames: []})};
};
const R = {id: 'x', seconds: 1, faces: {back: {sweep: {ok: true}}}};
const run = async (plan, during) => {
  PLAN = plan.slice(); for (const k of Object.keys(PACKS)) delete PACKS[k]; PACK_FAILED.clear();
  const p = loadPack(R, 'back'); await new Promise((ok) => setTimeout(ok, 0));
  const mid = [packFailed(R, 'back'), skipTip(R, 'back', '反光或閃膜擋住')];
  if (during) during();
  await p.ready.catch(() => {}); await new Promise((ok) => setTimeout(ok, 5));
  return {mid, end: [packFailed(R, 'back'), packLoaded(R, 'back'), skipTip(R, 'back', '反光或閃膜擋住')]};
};
"""
PACK_NAMES = ["hasVideo", "LONG_TIP", "NOPACK_TIP", "GRADED_NOPACK", "PACK_FAILED", "PACKS", "packLoaded", "packFailed", "skipTip",
              "?DO_NOW", "refreshTips", "?onScan", "loadPack"]


@needs_node
def test_w7e_video_frames_still_being_made_never_read_as_failed():
    # W3：影片畫面還在做（伺服器回 202）的時候，頁面不能寫「影片畫面沒有做成」（那一句是做不成的）。
    # 原因：只認結果頁的網址（#/scan/<id>），卡片細節裡（#/card/<卡>/d/photo/<id>）第一次問到 202 就當成離開了，接著當成做不成。
    # 還在做：寫長的那一句（好了以後…），做好了換短的；離開這一頁、問太久都還是「還在做」；真的做不成（usable false）才寫做不成
    body = """
      const LONG = LONG_TIP, SHORT = '左右拖卡片換光，在影片裡自己看那裡';
      const card = await run([202, 202, 'ok']);
      const left = await run([202], () => { location.hash = '#/'; S.detail = null; });
      location.hash = '#/card/c001/d/photo/x'; S.detail = {sid: 'x'};
      const long = await run([202]);
      const bad = await run(['bad']);
      return {card, left, long, bad, LONG, SHORT};"""
    o = run_async(PACK_NAMES, body, PACK_STUBS)
    assert o["card"]["mid"] == [False, o["LONG"]] and o["card"]["end"] == [False, True, o["SHORT"]]
    assert o["left"]["end"][0] is False and o["left"]["end"][2] == o["LONG"]
    assert o["long"]["end"][0] is False and o["long"]["end"][2] == o["LONG"]
    assert o["bad"]["end"][0] is True and "沒有做成" in o["bad"]["end"][2]


@needs_node
def test_w7e_now_you_can_is_dropped_when_the_refreshed_tip_is_not_something_to_do():
    # W4：評級盒（已經鑑定過）的那一行「現在可以做的：」後面換成「影片畫面沒有做成，這次看不到那裡」：不是可以做的事，「現在可以做的：」拿掉
    stubs = """
const LONG = '影片畫面好了以後左右拖卡片換光，在影片裡自己看那裡';
const mk = () => { const pre = {nodeType: 3, nodeValue: '機器在照片上沒判、沒有列出來，也不算沒事。現在可以做的：'};
  return {pre, el: {previousSibling: pre, textContent: LONG, classList: {remove() {}}}}; };
let A = mk(), B = mk();
const document = {querySelectorAll: (sel) => (sel.startsWith('.gtip') ? [A.el] : [])};
const S = {r: null};
"""
    body = """
      refreshTips('back', GRADED_NOPACK); const graded = [A.pre.nodeValue, A.el.textContent];
      A = mk(); refreshTips('back', '左右拖卡片換光，在影片裡自己看那裡'); const ok = [A.pre.nodeValue, A.el.textContent];
      return {graded, ok};"""
    o = run_js(["LONG_TIP", "GRADED_NOPACK", "?DO_NOW", "refreshTips"], body, stubs)
    assert o["graded"] == ["機器在照片上沒判、沒有列出來，也不算沒事。", "影片畫面沒有做成，這次看不到那裡"]
    assert o["ok"][0].endswith("現在可以做的：")                                         # 可以做的：照舊


def test_w7e_card_name_note_names_the_official_card():
    # W4：卡名對得上官方卡圖時，寫是哪一張官方卡（伺服器的 official_id = 系列-編號）
    body = """
      const c = (oid) => ({name_by: 'scan', scan_list: [{id: 'a', created: '1', official_id: null}, {id: 'b', created: '2', official_id: oid}, {id: 'c', created: '3', official_id: oid}]});
      return [nameNote(c('xyp-XY04')), nameNote(c('me02.5-238')), nameNote(c(null))];"""
    a, b, read = run_js(["scansOf", "nameNote"], body)
    assert a == "卡名：照片上的印刷對得上這張官方卡的圖（系列 xyp・編號 XY04）"
    assert b.endswith("（系列 me02.5・編號 238）") and "沒有用官方卡圖對過" in read


@needs_node
def test_w7e_a_corner_to_judge_yourself_still_opens_the_tools_own_mark():
    # W4：一次掃描，程式沒判、可以自己判的角，程式在那裡另外有記號（c886 正面右上角的壓痕、d880 背面左上角分不出來的點）：
    # 點角打開「自己判」的抽屜，裡面留一個鈕開那個記號自己的抽屜（以前點角只會開自己判的那一個，記號的抽屜沒有路進去）
    stubs = ASK_STUBS + """
let OPENED = null; const openSheet = (k) => { OPENED = k; }, candTag = (c) => 'B';
"""
    body = """
      const r = R(null); r.faces.back.candidates = [{id: 'm1', zone: 'corner', where: 'BR', class: 'damage', kind_zh: '壓痕', score: 2.8},
        {id: 'm0', zone: 'corner', where: 'BR', class: 'unsure', kind_zh: '分不出來', score: 1.1}, {id: 'o', zone: 'corner', where: 'BR', owner: true, score: 9}];
      S.r = r; openCorner('back', 'BR');
      const b = find(sh, (x) => x.tag === 'button' && /ask-cand/.test(cls(x)));
      const t = b.length ? txt(b[0]) : null; if (b.length) b[0].attrs.onclick();
      S.r = R(null); openCorner('back', 'BR'); const none = find(sh, (x) => x.tag === 'button' && /ask-cand/.test(cls(x))).length;
      return {t, opened: OPENED, none, pick: find(sh, (x) => x.tag === 'button' && /pick/.test(cls(x))).length};"""
    o = run_async(ASK_SCAN_NAMES, body, stubs)
    assert o["t"] == "看程式找到的記號：壓痕（B）" and o["opened"] == {"face": "back", "id": "m1"}
    assert o["none"] == 0 and o["pick"] == 2                                             # 自己判的兩個按鈕照舊
    assert last_decl("#sheet .sh-body.ask .ask-cand", "flex") == "none"                  # 不被放大圖擠扁（375 寬字被切掉）


def test_w7e_log_tab_corner_changes_wrap_inside_375():
    # W4：紀錄的「前後對照」四個角那兩欄，「沒有磨白 → 看不出淡的磨白」不換行，375 寬整頁變 404 寬。兩欄可以縮、字可以換行
    assert last_decl(".delta", "grid-template-columns") == "repeat(2,minmax(0,1fr))"
    assert last_decl(".delta div b", "white-space") in (None, "normal")


def test_w7e_tray_drawer_says_the_servers_reason():
    # W2：「是同一張嗎？」伺服器說是同一個印刷的卡（reason_text）就照它寫；舊的伺服器沒有 reason_text：照舊。同一個印刷的排在最後、先選好
    s = fn("sameDrawer")
    assert "h('h1', {}, (to && to.reason_text) || '是同一張嗎？')" in s
    assert "V.sameTo = m.length ? m[m.length - 1].card_id : null" in s


@needs_node
def test_w7e_photo_mask_words_follow_the_server_not_the_page():
    # W1（看過哪裡）：照片的遮罩改成「露出白紙的小白點照片找不找得到」（zones.glare_kinds）。這樣的結果：
    # 「反光區佔卡面」改成照片看不出小白點的地方、斜線的說明不叫人換角度（紋理太粗換角度也一樣）、伺服器那一句已經寫了怎麼補看就不再接頁面的提示、
    # 「反光擋住的地方不是永遠看不到」那一段不再自己寫一份。舊的結果（沒有 glare_kinds）照舊
    stubs = GRADED_STUBS + """
const hasVideoNo = true;
"""
    body = """
      const z = (o) => Object.assign({whitened_mm: 0, judged_fraction: 1, outer_unjudged_fraction: 0.1}, o);
      const say = '背面照片有 42% 的地方就算有露出白紙的小白點也看不出來（印刷網點或閃膜顆粒太粗），照片在那裡沒有看白點和磨白：加拍掃光影片，光掃過的地方壓痕和刮痕就有檢查';
      const mk = (kinds) => ({id: 'x', verdict: {state: 'no10', headline: 'h', reasons: [], stains: [], note_items: [{kind: 'unchecked', text: kinds ? say : '背面有 42% 這次被反光或閃膜擋住，那裡沒有檢查：換個角度避開反光再拍一張，或加拍掃光影片'}]},
        faces: {back: {ok: true, located: true, glare_percent: 42, quality: {}, candidates: [], unjudged: [{}],
          zones: Object.assign({rough_area_mm2: 0, corners: {TL: z(), TR: z(), BR: z(), BL: z()}, edges: {left: z(), right: z(), top: z(), bottom: z()}}, kinds ? {glare_kinds: {texture: 900}} : {})}}});
      const out = (r) => [txt({kids: [ledger(r)].flat(4)}), txt(exLegend(r, 'back')), txt(heroNotes(r, verdictOf(r))), txt(limitsSection(r)), listSections(r).map(txt).join('')];
      return {now: out(mk(true)), old: out(mk(false))};"""
    o = run_async(GRADED_NAMES, body, stubs)
    led, legend, hero, lim, lists = o["now"]
    assert "照片看不出露出白紙的小白點的地方佔卡面 42%" in led and "反光區" not in led
    assert "看不出露出白紙的小白點" in legend and "換個角度" not in legend
    assert "背面照片有 42%" in hero and "換個角度再拍" not in hero                          # 伺服器那一句上第一屏（20% 以上），不再接頁面的提示
    assert "不是永遠看不到" not in lim
    assert "落在照片看不出小白點的地方" in lists and "換個角度" not in lists
    oled, olegend, ohero, olim, olists = o["old"]
    assert "反光區佔卡面 42%" in oled and "換個角度再拍就看得到" in olegend and "落在反光區裡" in olists     # 舊的結果照舊


def test_w7e_small_taps_on_the_card_pages_reach_44px():
    # 375／390 寬量到不到 44 px 的：選了某一次時的「看整張卡」（66×40）、「最近一次」那一段（只有兩行時 320×41）
    assert last_decl(".selbar .btn", "min-height") == "44px"
    assert last_decl(".merge-line p[role=button]", "min-height") == "44px"


# ================================================================ 第 7e 輪修（C-1、C-2 和網頁審查）
@needs_node
def test_w7e_c1_a_reading_with_corners_nobody_judged_says_at_most_and_no_lowest():
    # C-1：有角沒判到、你也還沒按（伺服器的 predicted.ceiling，text「最多 8」）：章上寫「最多 PSA 8」（不是「PSA 最多 8」），說幾個角沒判、不說最低；
    # 紀錄和全部掃描紀錄的小章寫「最多」不寫「預估」（紀錄的摘要沒有 ceiling 這一欄，只有 text「最多 8」）。範圍照舊
    body = """
      const ceil = {corners: [{face: 'back', where: 'BR'}, {face: 'back', where: 'BL'}], text: '2 個角沒判到，只能說最多 8'};
      const vv = (p) => ({state: 'no10', state_text: '上不了 PSA 10', predicted: p});
      const lab = (n) => n.attrs['aria-label'];
      return {cap: lab(verdictStamp(vv({low: 5, high: 8, text: '最多 8', worst_text: null, ceiling: ceil}))),
              range: lab(verdictStamp(vv({low: 6, high: 7, text: '6–7', worst_text: '疑似的也算進去：最低 5'}))),
              mark: [{low: 5, high: 8, text: '最多 8', ceiling: ceil}, {low: 5, high: 8, text: '最多 8'}, {low: 6, high: 7, text: '6–7'}]
                .map((p) => lab(scanMark({predicted: p})))};"""
    o = run_async(STAMP_NAMES + ["binOf", "scanMark"], body)
    assert o["cap"].startswith("最多 PSA 8・2 個角沒判到，不說最低幾分・上不了 PSA 10") and "PSA 最多" not in o["cap"] and "最低 " not in o["cap"]
    assert o["range"].startswith("PSA 6–7・疑似的也算進去：最低 5・")
    assert o["mark"] == ["最多 8", "最多 8", "預估 6–7"]


@needs_node
def test_w7e_c2_a_scan_of_a_card_shows_the_cards_reading_first_and_its_own_below():
    # C-2：這張卡有兩次以上能用的掃描（伺服器的 card_merge.card_estimate）：一次掃描的頁面，主角的章是整張卡合起來的（寫明是這張卡幾次合起來），
    # 這一次自己的放在下面一行「這一次單獨看：最多 8」。舊的伺服器（沒有 card_estimate）、只有一次、標籤上讀到分數的評級盒、別張卡：照舊。
    # 你按了角以後卡片重新讀過（S.detail.card），整張卡的章跟著變，不用重新整理
    stubs = """
const S = {detail: null};
const worstOf = (c) => (c.estimate.kind === 'range' && c.estimate.worst_text) || null;
"""
    body = """
      const lab = (n) => n.attrs['aria-label'];
      const six = {kind: 'range', lo: 6, hi: 6, text: '6', word: '預估', n_scans: 4, worst_text: '疑似的也算進去：最低 5 或更低'};
      const cm = {differs: true, text: 'x', card_id: 'c001', n_scans: 4, card_estimate: {kind: 'range', text: '6', lo: 6, hi: 6, word: '預估'}};
      const r = (o) => Object.assign({id: 's', verdict: {state: 'no10'}, card_merge: cm}, o);
      const vv = (p) => ({state: 'no10', state_text: '上不了 PSA 10', predicted: p});
      const out = {outside: !!cardReadOf(r({}))};
      S.detail = {card: {id: 'c001', estimate: six}};
      Object.assign(out, {on: !!cardReadOf(r({})), old: !!cardReadOf(r({card_merge: {differs: true, text: 'x', card_id: 'c001'}})),
        one: !!cardReadOf(r({card_merge: Object.assign({}, cm, {card_estimate: null})})),
        sealed: !!cardReadOf(r({verdict: {state: 'graded', slab: {source: 'label', grade: 10}}})),
        other: !!cardReadOf(r({card_merge: Object.assign({}, cm, {card_id: 'c002'})}))});
      out.stamp = lab(cardStamp(r({}), vv({low: 5, high: 8, text: '最多 8', ceiling: {corners: [{}, {}]}})));
      S.detail.card = {id: 'c001', estimate: {kind: 'cap', lo: null, hi: 9, text: '9', word: '最多', n_scans: 2}};
      out.after = lab(cardStamp(r({}), vv({low: 8, high: 9, text: '8–9'})));
      out.own = [ownRead(vv({low: 5, high: 8, text: '最多 8', ceiling: {corners: [{}]}})), ownRead(vv({low: 6, high: 7, text: '6–7'})), ownRead(vv({low: null, text: '看不出來'}))];
      return out;"""
    o = run_async(STAMP_NAMES + ["sealedOf", "?cardReadOf", "?cardStamp", "?ownRead"], body, stubs)
    assert o["on"] is True and not (o["outside"] or o["old"] or o["one"] or o["sealed"] or o["other"])
    assert o["stamp"] == "PSA 6・這張卡 4 次掃描合起來・疑似的也算進去：最低 5 或更低・上不了 PSA 10・預測，未校正"
    assert o["after"].startswith("最多 PSA 9・這張卡 2 次掃描合起來")
    assert o["own"] == ["最多 8", "6–7", "推不出分數"]
    hb = fn("heroBox")
    assert "cardHost || verdictStamp(vv)" in hb and "'#/card/' + S.detail.card.id" in hb
    assert "cm ? h('p', {class: 'own-read'}, '這一次單獨看：', h('b', {}, numText(ownRead(vv)))) : null," in hb
    dd = fn("drawDetail")
    # 標了以後的結果沒有 card_merge 這一欄（舊的伺服器）：版面不換回去；第 8 輪的伺服器帶回新的（可能是 null）就照它
    assert "if (r && r.card_merge && !('card_merge' in nr)) nr = Object.assign({}, nr, {card_merge: r.card_merge});" in dd
    assert "if (S.drawCardRead) S.drawCardRead();" in dd                                                            # 卡片重新讀過：整張卡的章重畫
    assert last_decl(".verdict .card-read", "min-height") == "44px"


@needs_node
def test_w7e_a_failed_video_pack_says_shoot_another_sweep_and_takes_back_every_drag_promise():
    # 網頁審查（高）：影片畫面真的做不成時，頁面叫人「換個角度再拍一張，反光就會移開」（看不出來的多半是印刷網點，換角度也一樣；重拍照片也做不出影片畫面），
    # 斜線的說明還寫「拖光可以自己看」，伺服器的句子還叫人在影片畫面裡拖光。做不成：寫再拍一段掃光影片；斜線不寫拖光；伺服器那幾句後面補「這次拖不了」
    stubs = GRADED_STUBS + """
let Q = {};
const document = {querySelectorAll: (sel) => Q[sel] || []};
"""
    body = """
      const r = {id: 'x', verdict: {state: 'no10', headline: 'h', reasons: [], stains: [], note_items: []},
        faces: {back: {ok: true, located: true, sweep: {ok: true}, quality: {}, candidates: [], zones: {glare_kinds: {texture: 500}, corners: {}, edges: {}}}}};
      const say = '背面照片有 42% 的地方…：白點在影片畫面裡拖光自己看';
      const before = [txt(exLegend(r, 'back')), noPack(r, say).map((n) => n.attrs.hidden), noPack(r, '沒有拖的句子')];
      const legend = exLegend(r, 'back'), note = noPack(r, say)[0];
      const drag = find(legend, (n) => cls(n) === 'gdrag')[0];
      let gone = false; drag.remove = () => { gone = true; };
      Q = {'.gdrag[data-face="back"]': [drag], '.nopack[data-face="back"]': [note]};
      PACK_FAILED.add('x|back'); refreshTips('back', NOPACK_TIP);
      const after = [txt(exLegend(r, 'back')), noPack(r, say).map((n) => [n.attrs.hidden, txt(n)]), gone, note.hidden, skipTip(r, 'back', '反光或閃膜擋住')];
      return {before, after};"""
    o = run_async(GRADED_NAMES + ["refreshTips"], body, stubs)
    assert "（拖光可以自己看）" in o["before"][0] and o["before"][1] == [True] and o["before"][2] is None
    legend, notes, gone, hidden, tip = o["after"]
    assert "拖光" not in legend and gone is True                                         # 畫好以後才失敗的：拿掉；之後畫的：不寫
    assert notes == [[False, "（背面的影片畫面沒有做成，這次拖不了：要看的話再拍一段掃光影片）"]] and hidden is False
    assert tip == "影片畫面沒有做成，這次看不到那裡：要看的話再拍一段掃光影片" and "換個角度" not in tip
    for f in ("heroBox", "heroNotes", "reasonsSection", "limitsSection"):
        assert "noPack(r, " in fn(f), f                                                   # 伺服器叫人拖光的句子都接上「這次拖不了」


@needs_node
def test_w7e_a_wifi_blip_while_the_frames_are_made_is_not_a_failed_pack():
    # 網頁審查（中）：問影片畫面時連不上 Mac 一次（Wi-Fi 晃一下）就當成做不成，寫「影片畫面沒有做成」，之後也不再問。
    # 連不上：等一下再問（同一個包，畫面上已經在等的照樣接得到）；一直連不上也只是「等一下再載」，不是做不成
    body = """
      const blip = await run(['net', 202, 'ok']);
      const down = await run(['net']);
      return {blip, down, LONG: LONG_TIP, SHORT: '左右拖卡片換光，在影片裡自己看那裡'};"""
    o = run_async(PACK_NAMES, body, PACK_STUBS)
    assert o["blip"]["mid"] == [False, o["LONG"]] and o["blip"]["end"] == [False, True, o["SHORT"]]
    assert o["down"]["end"] == [False, False, o["LONG"]]
    assert "p.wait = true; p.err = '連不上 Mac" in fn("loadPack")


@needs_node
def test_w7e_the_dust_fold_stays_open_while_you_mark_one_speck_after_another():
    # 網頁審查（低）：標了一個收起來的小點（是傷／不是／印刷瑕疵），清單重畫，收起來的那一行又關上，下一個要再點開。打開著的就照樣打開（只記這一次掃描）
    body = """
      const sec = (r) => find({kids: [listSections(r)].flat(4)}, (x) => (x.attrs || {}).id === 'sec-dust')[0];
      const shut = !!sec(R(DUST)).attrs.open;
      sec(R(DUST)).attrs.ontoggle({target: {open: true}});
      const kept = !!sec(R(DUST)).attrs.open, other = !!sec(Object.assign(R(DUST), {id: 'y'})).attrs.open;
      sec(R(DUST)).attrs.ontoggle({target: {open: false}});
      return [shut, kept, other, !!sec(R(DUST)).attrs.open];"""
    assert run_async(DUST_NAMES, body, DUST_STUBS) == [False, True, False, False]


def test_w7e_home_filter_chips_and_view_switch_are_44px():
    # 網頁審查（低）：首頁的篩選鈕 40 px 高、九宮格／清單切換 40×34
    assert last_decl(".chips2 button", "min-height") == "44px"
    assert last_decl(".c-top .viewsw button", "width") == "44px" and last_decl(".c-top .viewsw button", "height") == "44px"


# ---------------------------------------------------------------- 網頁審查排好、沒跑成的突變測試（repair-web/mutations.txt）：活下來的 17 個，補上會抓到的測試
@needs_node
def test_w7e_dust_fold_counts_faces_order_and_stays_without_stains():
    # 一次掃描收起來的小點：n 是 0 不顯示；點開列出全部（不是前幾個）；只收這一面的（另一面同一個 id 照畫）；號碼牌照伺服器的順序倒著畫（前面的畫在上面）；
    # 沒有污漬也照樣收成一行；抽屜的上一個／下一個：小點在污漬後面
    body = """
      const sec = (r) => find({kids: [listSections(r)].flat(4)}, (x) => (x.attrs || {}).id === 'sec-dust')[0] || null;
      const ids = ['d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8'];
      const many = R({n: 8, items: ids.map((id) => ({face: 'back', id})), text: '另有 8 個小白點只在這張照片看到'});
      many.faces.back.candidates = ['s1'].concat(ids).map((id) => ({id, class: 'unsure', x_mm: 5, y_mm: 5}));
      const pos = Object.fromEntries(['s1', 'd1', 'd2'].map((k) => [k, [5, 5]]));
      const pins = (r, f) => find(pinsLayer(r, r.faces[f], f, pos), (x) => /\\bpin\\b/.test(cls(x))).map((x) => x.attrs['data-id']);
      const two = R(DUST); two.faces.front = {ok: true, located: true, zones: {}, unjudged: [], candidates: [{id: 'd1', class: 'unsure', x_mm: 5, y_mm: 5}]};
      const bare = R(DUST); bare.verdict.stains = [];
      return {zero: verdictOf({verdict: {state: 'no10', dust: {n: 0, items: [], text: 'x'}}}).dust, rows: find(sec(many), (x) => cls(x) === 'frow').length,
        front: pins(two, 'front'), order: pins(R(null), 'back'), bare: !!sec(bare)};"""
    o = run_async(DUST_NAMES, body, DUST_STUBS)
    assert o["zero"] is None and o["rows"] == 8 and o["front"] == ["d1"] and o["order"] == ["d2", "d1", "s1"] and o["bare"] is True
    assert "[...vv.blockers, ...vv.weak, ...vv.prints, ...vv.stains, ...vv.shade, ...vv.explained, ...(vv.dust ? vv.dust.items : [])]" in fn("findingOrder")


@needs_node
def test_w7e_card_folds_only_fold_suspects_and_stains_and_keep_the_servers_order():
    # 整張卡：確定的傷就算伺服器標了 fold 也不收；收起來的種類照伺服器列的先後寫（不照多少排）；隔著評級盒的卡，預覽不寫「另有幾處先收起來」
    body = """
      const g = siteGroups({sites: [{status: 'decisive', fold: 'dust'}, {status: 'stain', fold: 'dust'}]});
      return [g.sure.length, g.fold.length, foldLine([{fold: 'other'}, {fold: 'dust'}, {fold: 'dust'}])];"""
    assert run_js(["?FOLD_SHORT", "siteGroups", "?foldLine"], body) == [1, 1, "1 處別次看清楚卻沒有、2 處只看到一次的小點（多半是灰塵）"]
    assert "const folded = m && !m.through_slab && n.fold ?" in fn("drawPreview")


@needs_node
def test_w7e_frames_still_made_keep_their_own_words_and_only_this_scan_counts_as_open():
    # 影片畫面：還在做（一直 202）是「還在做，好了再打開」不是做不成，pending 立起來；細節頁開的是別一次掃描時，這一次不算還在畫面上
    body = """
      PLAN = [202]; for (const k of Object.keys(PACKS)) delete PACKS[k]; PACK_FAILED.clear();
      location.hash = '#/'; S.detail = null;
      const p = loadPack(R, 'back'); await p.ready.catch(() => {});
      location.hash = '#/card/c001/d/photo/y'; S.detail = {sid: 'y'};
      const other = onScan('x'), mine = onScan('y');
      return [p.err, p.pending, p.wait, other, mine];"""
    o = run_async(PACK_NAMES, body, PACK_STUBS)
    assert o == ["影片畫面還在做，好了再打開這一頁就能拖光", True, True, False, True]


@needs_node
def test_w7e_mutants_on_tips_names_and_corner_marks_are_caught():
    # 「現在可以做的：」只在句子真的以它結尾時拿掉；系列名字裡有「-」照樣切最後一個；自己判的角只開這個角的記號（別的角分數再高也不開）；
    # 第一屏 20% 以上的「照片看不出小白點」就上第一屏；看不出小白點的那一面有影片時，候選落在那裡的那一行照樣寫可以做的事
    stubs = """
const LONG = '影片畫面好了以後左右拖卡片換光，在影片裡自己看那裡';
const pre = {nodeType: 3, nodeValue: '機器在照片上沒判。'}, el = {previousSibling: pre, textContent: LONG, classList: {remove() {}}};
const document = {querySelectorAll: (sel) => (sel.startsWith('.gtip') ? [el] : [])};
const S = {r: null};
"""
    body = """
      refreshTips('back', GRADED_NOPACK);
      return pre.nodeValue;"""
    assert run_js(["LONG_TIP", "GRADED_NOPACK", "?DO_NOW", "refreshTips"], body, stubs) == "機器在照片上沒判。"
    body = """
      return nameNote({name_by: 'scan', scan_list: [{id: 'a', created: '1', official_id: 'sv-p-012'}]});"""
    assert run_js(["scansOf", "nameNote"], body).endswith("（系列 sv-p・編號 012）")
    stubs = ASK_STUBS + """
let OPENED = null; const openSheet = (k) => { OPENED = k; }, candTag = (c) => c.id;
"""
    body = """
      const r = R(null); r.faces.back.candidates = [{id: 'm1', zone: 'corner', where: 'BR', class: 'damage', kind_zh: '壓痕', score: 2.8},
        {id: 'tl', zone: 'corner', where: 'TL', class: 'damage', kind_zh: '磨白', score: 9}];
      S.r = r; openCorner('back', 'BR');
      return txt(find(sh, (x) => x.tag === 'button' && /ask-cand/.test(cls(x)))[0]);"""
    assert run_async(ASK_SCAN_NAMES, body, stubs) == "看程式找到的記號：壓痕（m1）"
    assert "return m && +m[1] >= 20; };" in fn("heroNotes")
    assert "newMask(r.faces[f]) && !hasVideo(r, f) ? null : tipAfter(DO_NOW, r, f, null, '。')" in fn("listSections")


# ================================================================ 第 7e 輪第二次修（web）：每一個都先在 375×812 重現，修之前這些測試會失敗
@needs_node
def test_w7e_the_ceiling_field_decides_and_the_text_is_only_for_old_summaries():
    # 伺服器的紀錄摘要（store.history）和卡片的掃描摘要現在都帶 predicted.ceiling：有這一欄就照它，不再看 text 像不像「最多 N」；
    # 舊的紀錄摘要沒有這一欄，才退回看 text
    body = """
      const p = {low: 5, high: 8, text: '最多 8'};
      return [ceilOf(Object.assign({}, p, {ceiling: null})), ceilOf(Object.assign({}, p, {ceiling: {corners: [{face: 'back', where: 'BR'}]}})),
              ceilOf(p), ceilOf({low: 8, high: 8, text: '8', ceiling: null}), ceilOf({low: null, high: null, text: '看不出來', ceiling: null})];"""
    assert run_js(["ceilOf"], body) == [False, True, True, False, False]


L5_STUBS = """
const FACE = {front: '正面', back: '背面'}, CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};
const numText = (t) => t, capText = () => null, glareTip = () => null, tipNode = () => null, noPack = () => null, goTo = () => {};
const cardReadOf = () => true;
const OPENED = []; const openCorner = (f, k) => OPENED.push(f + k);
"""


@needs_node
def test_w7e_l5_the_corners_that_make_the_number_firm_come_first_on_the_scan_page():
    # c886（7e 第二次修 L-5）：這一次只說得出「最多 8」，上限看的是背面右下、左下；標題卻先叫人判正面左上、右上（另一面同一個角已經算磨白，按了不改分數），
    # 讓分數確定的角只在下面一行。修好：標題不再叫人先判不改分數的角，第一屏先列讓分數確定的角（點了打開那個角），不改分數的排後面並寫明
    body = """
      const front = {kind: 'unchecked', face: 'front', corners: ['TL', 'TR'], text: '正面左上角、右上角這 2 個角沒看清楚：按「有白邊」或「沒有」'};
      const back = {kind: 'unchecked', face: 'back', corners: ['BR', 'BL'], text: '背面右下角、左下角這 2 個角沒看清楚：按「有白邊」或「沒有」'};
      const head = '上不了 PSA 10：背面左上角、右上角有磨白；' + front.text + '；另有 5 處疑似傷痕要確認';
      const ceil = {corners: [{face: 'back', where: 'BR'}, {face: 'back', where: 'BL'}], text: '2 個角沒判到'};
      const vv = (p) => ({state: 'no10', state_text: '上不了 PSA 10', headline: head, note_items: [], psa_condition: null, slab: null, predicted: p,
        reasons: [{kind: 'damage', face: 'back', text: '背面左上角、右上角有磨白'}, front, back]});
      const cap = vv({low: 5, high: 8, text: '最多 8', ceiling: ceil}), sure = vv({low: 8, high: 8, text: '8', ceiling: null});
      const r = {faces: {front: {located: true}, back: {located: true}}};
      const R = (v) => (typeof firmFirst === 'function' ? firmFirst(headlineRest(v), v) : headlineRest(v));
      const notes = (v) => { const n = typeof firmFirst === 'function' ? heroNotes(r, v, R(v)) : heroNotes(r, v); return n ? find(n, (x) => /^hn /.test(cls(x))).map(txt) : []; };
      const line = typeof firmLine === 'function' ? firmLine(r, cap, true) : null;
      if (line) find(line, (x) => x.tag === 'button').forEach((b) => b.attrs.onclick());
      return {head: R(cap), headSure: R(sure), notes: notes(cap), notesSure: notes(sure), line: line ? txt(line) : null, none: typeof firmLine === 'function' ? firmLine(r, sure, true) : 'x', opened: OPENED};"""
    o = run_async(["?ceilOf", "?ceilCorners", "?offCeil", "?firmFirst", "?firmLine", "headlineRest", "heroNotes"], body, L5_STUBS)
    assert o["head"] == "背面左上角、右上角有磨白；另有 5 處疑似傷痕要確認"
    assert o["notes"][0].startswith("背面右下角、左下角") and o["notes"][1].startswith("正面左上角、右上角")
    assert o["notes"][1].endswith("（這幾個角按了也不改這一次的分數）") and "不改" not in o["notes"][0]
    assert o["line"] == "要確定這一次的分數，先判這 2 個角：背面右下角背面左下角" and o["opened"] == ["backBR", "backBL"]
    # 分數已經確定（沒有 ceiling）：標題照伺服器的，沒有這一行
    assert o["headSure"].startswith("背面左上角、右上角有磨白；正面左上角") and o["notesSure"] == [o["notes"][0]] and o["none"] is None
    hb = fn("heroBox")
    assert "const rest = firmFirst(headlineRest(vv), vv);" in hb and "firmLine(r, vv, !!cm)," in hb and "heroNotes(r, vv, rest)," in hb
    assert "(firm.length ? firm.join('、') + '按了分數就確定・' : '')" in fn("cornerStrip")   # 四個角那一排：這一面讓分數確定的角寫在最前面
    assert last_decl(".firm .btn", "min-height") == "44px"


@needs_node
def test_w7e_l5_the_card_page_lists_the_ceiling_corners_first():
    # c002（7e 第二次修 L-5）：「沒檢查 4」列了正面四個角，上限卻說「3 個角沒判到」（正面右下角就是背面左下角那個缺口的角，按了也不改分數）。
    # 修好：沒檢查那一段先列讓分數確定的角、每一行寫明；標題寫其中幾個按了分數就確定。舊的伺服器（merged.predicted 沒有 ceiling）：照舊
    body = """
      const c = card(false), old = card(false);
      for (const x of [c, old]) x.merged.sites.push(S_('front', 'corner', 'TL', 'unseen'), S_('front', 'corner', 'BL', 'unseen'));
      c.merged.predicted = {low: 5, high: 9, text: '最多 9', ceiling: {corners: [{face: 'front', where: 'TL'}, {face: 'front', where: 'BL'}], text: '2 個角沒判到'}};
      const sec = (cc) => find({kids: [marksTab(cc)].flat(4)}, (x) => (x.attrs || {}).id === 'grp-unseen')[0];
      const rows = (cc) => find(sec(cc), (x) => /^srow k-/.test(cls(x))).map((r) => txt(find(r, (x) => x.tag === 'b')[0]) + '|' + txt(find(r, (x) => x.tag === 'small')[0]));
      return {rows: rows(c), head: txt(find(sec(c), (x) => x.tag === 'small')[0]), old: rows(old), oldHead: txt(find(sec(old), (x) => x.tag === 'small')[0])};"""
    o = run_async(FOLD_NAMES, body, FOLD_STUBS)
    assert o["rows"] == ["正面TL|whitening・按了分數就確定", "正面BL|whitening・按了分數就確定", "正面BR|whitening・按了也不改分數"]
    assert o["head"].startswith("其中 2 個角按了分數就確定・")
    assert o["old"] == ["正面BR|whitening", "正面TL|whitening", "正面BL|whitening"] and "按了" not in o["oldHead"]


@needs_node
def test_w7e_p1a_a_dent_seen_from_both_sides_is_one_row_that_says_so():
    # 7e 第二次修 P-1(a)：背面 29 mm 的指甲壓痕在正面同一個位置也看得到，伺服器把正面那一處併進背面這一處（site.with，正面不再另外列）。
    # 卡片頁那一行要寫出另一面也看得到、是同一處（以前只寫「壓痕或凹痕・3 次掃描都看到」）；同一面併進來的、舊的伺服器（沒有 with）：照舊
    body = """
      const c = card(false), s = c.merged.sites[2], small = (x) => txt(find(siteRow(c, x, 4, false), (y) => y.tag === 'small')[0]);
      const plain = small(s);
      s.with = [{key: 'f', face: 'front', kind_zh: '變色的一片', x_mm: 33.5, y_mm: 1.5, seen_in: ['a']}, {key: 'b2', face: 'back', kind_zh: '壓痕或線', x_mm: 28.8, y_mm: 1.9, seen_in: ['a']}];
      const both = small(s);
      s.with = [{key: 'b2', face: 'back', kind_zh: '壓痕或線', x_mm: 28.8, y_mm: 1.9, seen_in: ['a']}];
      return [plain, both, small(s), mergedCounts(c.merged).sure];"""
    plain, both, same, n = run_async(FOLD_NAMES, body, FOLD_STUBS)
    assert plain == "dent" and same == "dent"
    assert both == "dent・正面同一個位置也看得到，是同一處"
    assert n == 3                                                   # 還是一處（併進來的不另外算）


DETAIL_STUBS = """
const TABS = [['marks', '傷痕'], ['center', '置中'], ['photo', '照片'], ['log', '紀錄']];
const V = {}, COL = {}, RES = {}, S = {}, app = {kids: []};
const put = (el, ...kids) => { el.kids = kids.flat(3).filter((k) => k != null && k !== false); return el; };
const none = () => null;
const prepScan = () => {}, marksTab = none, listSections = none, careSection = none, compareSection = none, aiSection = none, centeringSection = none,
  heroBox = none, reasonsSection = none, limitsSection = none, photoSection = none, logTab = none, dBar = none, fitHero = () => {};
const when = (t) => t, scanNo = (c, x, i) => '第 ' + (i + 1) + ' 次・', pad3 = (n) => String(n), setHashQuiet = () => {};
const api = async () => ({}), resultOf = async () => null, goTo = () => {}, document = {querySelector: () => null, getElementById: () => null};
const window = {scrollY: 0, scrollTo() {}}, requestAnimationFrame = () => {};
"""


@needs_node
def test_w7e_l6_the_which_scan_strip_follows_the_card_after_you_answer_a_corner():
    # 7e 第二次修 L-6（375×812 重現：c886 按了背面右下、左下「沒有」，這一次單獨看從「最多 8」變「8」，「看哪一次」那一排還寫「自己看 最多 8」，
    # 要重新打開這一頁才會變）。卡片重新讀過（S.detail.card 換新）時，上面那一排和「只看一次掃描」裡那一排都照新的卡片重畫
    body = """
      const sc = (id, t, p) => ({id, created: t, status: 'done', usable: true, predicted: p});
      const c = {id: 'c001', no: 1, name: 'x', scan_list: [sc('a', '1', {low: 6, high: 6, text: '6'}), sc('b', '2', {low: 5, high: 8, text: '最多 8'})]};
      V.scan = 'b';
      drawDetail(c, 'marks', {id: 'b'}, null, true);
      const strips = () => find(app, (x) => cls(x) === 'sstrip').map((s) => find(s, (x) => x.tag === 'small').map(txt));
      const before = strips();
      S.detail.card = Object.assign({}, c, {scan_list: [c.scan_list[0], sc('b', '2', {low: 8, high: 8, text: '8'})]});
      S.detail.redrawCardParts();
      return [before, strips()];"""
    before, after = run_async(["scansOf", "doneOf", "drawDetail"], body, DETAIL_STUBS)
    assert before == [["第 1 次・自己看 6", "第 2 次・自己看 最多 8"]] * 2
    assert after == [["第 1 次・自己看 6", "第 2 次・自己看 8"]] * 2


def test_w7e_the_back_model_refusal_is_said_once():
    # 伺服器那一句（第 7e 輪第二次修 P-4 改寫成「照片上紋理太粗…的地方佔 39%，太多了，沒有加進背面模型」）自己講了沒加進背面模型：
    # 頁面以前前面再加「沒有加進背面模型：」，一行講兩次。只有沒講到背面模型的（「這張照片已經在模型裡」）才加
    ps = fn("photoSection")
    assert ": /背面模型/.test(bm.why || '') ? bm.why : '沒有加進背面模型：' + bm.why) : null));" in ps


# ================================================================ 第 7f 輪（web）：掃光真正看到了什麼
SWEEP_STUBS = GRADED_STUBS.replace(", meter = () => null", "") + """
const meter = (v, label) => h('div', {class: 'meter', 'aria-label': label || pct(v)});
"""
SWEEP_NAMES = GRADED_NAMES
SWEEP_R = """
const z = (o) => Object.assign({whitened_mm: 0, judged_fraction: 1, outer_unjudged_fraction: 0.1}, o);
const zones = {rough_area_mm2: 0, corners: {TL: z(), TR: z(), BR: z(), BL: z()}, edges: {left: z(), right: z(), top: z(), bottom: z()}};
const res = (sw, slab) => ({id: 'x', verdict: {state: 'no10', headline: '上不了 PSA 10', reasons: [], stains: [], note_items: []},
  faces: {back: {ok: true, located: true, in_slab: slab, sweep: sw, glare_percent: 0, quality: {confidence: '中'}, candidates: [], zones}}});
// 2bb3 背面（第 7f 輪的伺服器）：掃過 99.6%，下邊框（中間）沒有掃到；沒列出來的分不出來 1 個、擋掉的 1 個
const NEW = {ok: true, kind: 'video', frames_used: 64, swept_text: '反光掃過卡面的 99%；下邊框（中間）沒有檢查壓痕；其中沒有印刷圖案、判得了壓痕的地方約佔卡面 36%',
  warnings: ['下邊框（中間）沒有被反光掃到：再錄一段，把手機慢慢往後傾，讓燈的倒影滑過卡片下緣'],
  quality: {frames_total: 301, swept_fraction: 0.9959, checkable_fraction: 0.367, foil_fraction: 0.03, seen_text: '反光掃過卡面的 99%；下邊框（中間）沒有檢查壓痕',
            not_lit: [{side: 'bottom', part: '下邊框（中間）'}], relief_version: '7e',
            rejected: [{id: 'a', relief_check: {verdict: 'doubt'}}, {id: 'b', relief_check: {verdict: 'drop'}}, {id: 'c'}], doubtful: [],
            unlisted_text: '另有 1 個記號掃光分不出來（反光經過時不是每次都看得到），沒有列出來；整張卡合起來時：別次掃描在同一個位置看到傷痕，這一次也算看到一次；別次掃描的掃光在同一個位置也看到記號（一樣不夠清楚），列成疑似。'}};
// repair2：第 7f 輪第一版的伺服器（有 rejected、沒有 unlisted_text）：頁面不自己數、不自己寫
const MID = JSON.parse(JSON.stringify(NEW)); delete MID.quality.unlisted_text;
// 舊的伺服器（live 現在跑的）：swept_text 是四捨五入的舊句子，沒有 seen_text、not_lit、rejected
const OLD = {ok: true, kind: 'video', frames_used: 64, swept_text: '反光掃過卡面的 82%；其中沒有印刷圖案、判得了壓痕的地方約佔卡面 28%',
  warnings: ['反光只掃過卡面的 82%，沒掃到的地方沒有檢查壓痕'], quality: {frames_total: 301, swept_fraction: 0.8213, checkable_fraction: 0.28, foil_fraction: 0}};
// 更舊的（沒有 swept_text）：頁面照舊自己寫比例
const OLDEST = {ok: true, kind: 'video', frames_used: 40, warnings: [], quality: {swept_fraction: 0.9959, checkable_fraction: 0.3}};
const cover = (r) => { const el = find(limitsSection(r), (x) => cls(x) === 'cov')[0];
  return {text: txt(el), nums: find(el, (x) => cls(x) === 'num').map(txt), labels: find(el, (x) => cls(x) === 'meter').map((m) => m.attrs['aria-label'])}; };
"""


@needs_node
def test_w7f_sweep_cover_says_what_was_swept_once_from_the_server():
    # W-1（2bb3 背面，375×812 重現）：「掃光涵蓋」的橫條自己四捨五入寫「反光掃過卡面 100%」，下面伺服器那一句卻說「99%；下邊框（中間）沒有檢查壓痕」。
    # 有伺服器那一句時，掃了多少、哪一段沒掃到只講那一句；橫條只畫長短，讀出來的字也不再是四捨五入的數字。
    # 頁面自己寫的「其餘是閃膜或被擋住…」「只有沒印刷圖案的地方判得了」拿掉（伺服器的提醒已經講了，舊的伺服器也有）
    body = "return [cover(res(NEW, false)), cover(res(OLD, false)), cover(res(OLDEST, false)), cover(res(NEW, true))];"
    new, old, oldest, slab = run_async(SWEEP_NAMES, body, SWEEP_STUBS + SWEEP_R)
    assert "100%" not in new["text"] and new["nums"] == [] and "100%" not in "".join(new["labels"])
    assert new["text"].count("反光掃過卡面的 99%；下邊框（中間）沒有檢查壓痕") == 1
    assert "其餘是閃膜" not in new["text"] and "只有沒印刷圖案的地方判得了" not in new["text"]
    # 舊的伺服器：只有它那一句寫數字（82%），頁面不另外寫一個
    assert old["nums"] == [] and old["text"].count("82%") == 2 and "反光只掃過卡面的 82%" in old["text"]   # 那一句和伺服器的提醒
    assert "undefined" not in old["text"] and "null" not in old["text"] and "分不出來" not in old["text"]
    # 沒有那一句的舊結果：照舊寫比例
    assert oldest["nums"] == ["100%", "30%"]


@needs_node
def test_w7f_sweep_cover_names_the_unlisted_doubtful_marks():
    # W-1：quality.rejected 裡沒列出來的（分不出來、lost）要講出來，不是看了沒事。repair2：句子和數目都由伺服器給（quality.unlisted_text，
    # grade.unlisted_text：規則在 grade.card_merge 旁邊），頁面不自己數、不自己留一份句子；沒有這個欄位的結果（舊的伺服器）不寫；隔著評級盒的不寫
    new, mid, slab, old = run_async(SWEEP_NAMES, "return [cover(res(NEW, false)), cover(res(MID, false)), cover(res(NEW, true)), cover(res(OLD, false))];",
                                    SWEEP_STUBS + SWEEP_R)
    assert ("另有 1 個記號掃光分不出來（反光經過時不是每次都看得到），沒有列出來；整張卡合起來時：別次掃描在同一個位置看到傷痕，這一次也算看到一次；"
            "別次掃描的掃光在同一個位置也看到記號（一樣不夠清楚），列成疑似。") in new["text"]
    for o in (mid, slab, old):
        assert "分不出來" not in o["text"] and "undefined" not in o["text"] and "null" not in o["text"]
    assert "const DOUBT_WHY" not in JS and "const DOUBT_MERGE" not in JS and "掃光分不出來（" not in JS


@needs_node
def test_w7f_doubtful_candidate_says_why_in_its_sheet_and_meter_reads_the_label():
    # W-1：列成「分不出來」的掃光候選在候選抽屜寫原因和整張卡合起來的規則；隔著評級盒的不寫。你標過的、反光的只寫原因。
    # repair2：句子由伺服器給（候選的 doubt_text、doubt_merge_text）；沒有這兩個欄位的結果（舊的伺服器、第 7f 輪第一版）不寫
    body = """
      const one = (o, lab) => { const r = sheetR(lab, true, 'border', 'pressure mark / dent'); Object.assign(r.faces.back.candidates[0], {class: 'unsure'}, o);
        sheetOut(r); return find(sh, (x) => cls(x) === 'factors')[0].kids.map(txt); };
      const doubt = {relief_check: {verdict: 'doubt'}, doubt_text: 'WHY', doubt_merge_text: 'MERGE'};
      return {plain: one(doubt), keep: one({relief_check: {verdict: 'keep'}}), old: one({relief_check: {verdict: 'doubt'}}),
              slab: one(Object.assign({class: 'slab_ref'}, doubt)), lab: one(doubt, 'not'), glare: one(Object.assign({glare: true}, doubt)),
              nomerge: one({relief_check: {verdict: 'doubt'}, doubt_text: 'WHY'})};"""
    o = run_async(SHEET_NAMES, body, SHEET_STUBS)
    assert o["plain"] == ["WHY；MERGE"] and o["keep"] == [] and o["old"] == [] and o["slab"] == []
    assert o["lab"] == ["WHY"] and o["glare"] == ["WHY"] and o["nomerge"] == ["WHY"]
    assert "'aria-label': label || pct(value)" in fn("meter")


NEW_TODO = "掃光量到那裡有一點凸起或凹下，可能淡到肉眼看不出來：看得到凹下去就按「是傷」；看過了、看不出來就按「看不出來」。"
OLD_TODO = "掃光量到那裡有一點凸起或凹下，可能淡到肉眼看不出來：看得到凹下去就按「是傷」，看不出來就先留著。"


@needs_node
def test_repair2_a_sweep_shape_is_not_told_to_be_cleaned():
    # repair2（R-2）：掃光看到的形狀（伺服器標 relief：壓痕、線、掃光的分不出來的點）不是污漬：抽屜和「污漬・分不出來」那一段不叫人清潔
    body = """
      const one = (o) => { const r = sheetR(null, true, 'border', 'pressure mark / dent'); Object.assign(r.faces.back.candidates[0], {class: 'unsure'}, o);
        return sheetOut(r).text; };
      return [one({relief: true}), one({})];"""
    rel, plain = run_async(SHEET_NAMES, body, SHEET_STUBS)
    # 第 10 輪 K-001：不叫人拿手電筒照；這個結果沒有 features 的 *_n_label_faint（舊的伺服器）：沒有「看不出來」可以按，看不出來就先留著
    assert "清潔" not in rel and OLD_TODO in rel and "清潔後重拍還在的，才當成傷。" in plain
    # repair3（j22）：說明的第一句也不講污漬
    assert "掃光看到的形狀分不出來的不算傷痕" in rel and "污漬和分不出來的點不算傷痕" not in rel and "污漬和分不出來的點不算傷痕" in plain
    body = """
      const r = (rel) => ({faces: {back: {candidates: [{id: 'a', relief: rel[0]}, {id: 'b', relief: rel[1]}]}}});
      const it = [{face: 'back', id: 'a'}, {face: 'back', id: 'b'}];
      const nr = (rel) => Object.assign(r(rel), {features: {back_n_label_faint: 0}});    // 第 10 輪的伺服器重算過的結果
      return [stainAdvice(r([false, false]), it), stainAdvice(r([true, true]), it), stainAdvice(r([true, false]), it), stainAdvice({faces: {}}, it),
              stainAdvice(nr([true, true]), it), stainAdvice(nr([true, false]), it)];"""
    none_, all_, mix, old, all_new, mix_new = run_js(["stainAdvice"], body)
    assert none_ == old == "這些不算傷痕：清潔後重拍，還在的才當成傷。"
    assert all_ == "這些不算傷痕：" + OLD_TODO and "清潔" not in all_
    assert mix == "這些不算傷痕：污漬清潔後重拍，還在的才當成傷；" + OLD_TODO
    assert all_new == "這些不算傷痕：" + NEW_TODO and mix_new == "這些不算傷痕：污漬清潔後重拍，還在的才當成傷；" + NEW_TODO
    for t in (all_, mix, all_new, mix_new):
        assert "手電筒" not in t


def test_repair2_slab_card_says_which_scan_the_estimate_is_from():
    # repair2（R-4）：隔著評級盒的卡，分數是照某一次的估計（伺服器 estimate.from_text「照 … 那一次的估計」），章下面不寫「N 次掃描合起來」；
    # 舊的伺服器沒有 from_text：照舊
    assert "const who = est.from_text || '這張卡 ' + (est.n_scans || cm.n_scans) + ' 次掃描合起來';" in fn("cardStamp")
    assert "est.from_text ? h('p', {class: 'n-scans'}, numText(est.from_text)) : est.n_scans > 1 ?" in JS


@needs_node
def test_w7f_a_dent_seen_from_the_other_side_is_said_once_in_its_drawer():
    # W-4：背面 29 mm 的指甲壓痕（site.with 有正面的一筆），伺服器的 site.text 已經接了「正面同一個位置也看得到（3 次掃描），是同一處，不另外算」。
    # 清單那一行的小字寫「正面同一個位置也看得到，是同一處」；抽屜裡這件事只能講一次（伺服器那一句）
    body = """
      const s = {key: 'k1', face: 'back', zone: 'border', where: 'top', where_zh: '上邊（左起 30 mm）', kind: 'pressure mark / dent', kind_zh: '壓痕或凹痕', x_mm: 29.6, y_mm: 1.8,
        status: 'decisive', score: 8.4, seen_in: ['a', 'b'], not_seen_in: [], ids: {a: ['x'], b: ['y']},
        with: [{key: 'f', face: 'front', kind_zh: '變色的一片', x_mm: 33.5, y_mm: 1.5, seen_in: ['a', 'b']}],
        other_side: '正面同一個位置也看得到（2 次掃描），是同一處，不另外算',
        text: '2 次掃描都在同一個位置看到；正面同一個位置也看得到（2 次掃描），是同一處，不另外算'};
      const c = {merged: {through_slab: false, scans_used: ['a', 'b'], sites: [s]}};
      return drawerText(c, s);"""
    t = run_async(DRAWER_NAMES, body, DRAWER_STUBS + "const cand = () => null;")
    assert t.count("同一個位置也看得到") == 1 and "是同一處，不另外算" in t


@needs_node
def test_w7f_a_corner_answer_updates_the_own_read_and_keeps_the_card_stamp():
    # 第 7f 輪 repair（375×812 重現：c002 傷痕分頁按了正面左上角「有白邊（是傷）」，整張卡的章 最多 9 → 8，
    # 「這一次單獨看」還寫最多 9；換到照片分頁後第一屏只剩這一次的章）。按了以後用新的結果重畫，伺服器回的結果沒有 card_merge 時沿用原本的；
    # 原本沒讀過的那一次不存，之後要看時重新讀
    stubs = DETAIL_STUBS.replace("heroBox = none,", "heroBox = (r) => h('p', {class: 'own-read'}, r.verdict.predicted.text, r.card_merge ? '+card' : ''),")
    stubs = stubs.replace("const api = async () => ({}),", "const api = async (u) => ({result: {id: u.split('/')[3], verdict: {predicted: {text: '最多 8'}}}}),")
    stubs += """
const ASK_WORD = {damage: '有白邊（是傷）', not: '沒有'}, toast = () => {}, drawer = {hidden: true}, markDrawer = () => {}, hideDrawer = () => {};
const reloadCard = async (id) => { S.detail.again(S.detail.card); return S.detail.card; };
"""
    body = """
      const sc = (id) => ({id, created: id, status: 'done', usable: true, predicted: {low: 5, high: 9, text: '最多 9'}});
      const c = {id: 'c002', no: 2, name: 'x', scan_list: [sc('a'), sc('b')]};
      const r = {id: 'b', verdict: {predicted: {text: '最多 9'}}, card_merge: {card_id: 'c002', card_estimate: {hi: 9}}};
      RES.b = r; V.scan = 'b';
      drawDetail(c, 'marks', r, null, true);
      const own = () => find(app, (x) => cls(x) === 'own-read').map(txt);
      const before = own();
      await askSite(c, {face: 'front', where: 'TL'}, ['a', 'b'], null, 'damage');
      return [before, own(), !!RES.b.card_merge, 'a' in RES];"""
    before, after, kept, a = run_async(["scansOf", "doneOf", "drawDetail", "keepRes", "askSite"], body, stubs)
    assert before == ["最多 9+card"] and after == ["最多 8+card"]
    assert kept is True and a is False


# ================================================================ repair4（第 7f 輪第四次修）：只有沒列出來的記號的疑似，是傷／不是要按得到
R4_LABEL_STUBS = """
const S_UNL = {face: 'back', zone: 'surface', x_mm: 47.7, y_mm: 8.2, status: 'suspect', seen_in: ['a', 'b'], ids: {},
  label_ids: {a: ['sweep-back-surface-x477-y082'], b: ['sweep-back-surface-x477-y082']}};
const RES = {}, drawer = {hidden: true}, SENT = [];
let LAB = null;
const R = (sid, lab) => ({id: sid, faces: {back: {candidates: [{id: 'other-' + sid, x_mm: 47.9, y_mm: 8.4, zone: 'surface'}]}},
  labels: {back: lab ? {'sweep-back-surface-x477-y082': lab} : {}}});
const resultOf = async (sid) => { RES[sid] = R(sid, LAB); return RES[sid]; };
const api = async (path, body) => { SENT.push([path.split('/')[3], body]); return {result: R(path.split('/')[3], body.value)}; };
let TOAST = ''; const toast = (t) => { TOAST = t; };
const reloadCard = async () => null, markDrawer = () => {}, hideDrawer = () => {}, labelsOf = (r, f) => (r.labels || {})[f] || {};
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id);
const matchCand = (r, s) => (((r || {}).faces || {})[s.face] || {}).candidates[0] || null;
"""


@needs_node
def test_r4_a_doubt_site_without_candidates_is_labelled_on_its_unlisted_ids_and_pressing_again_clears():
    # 獨立檢查：Sylveon 背面 (47.7, 8.2) 的疑似只有沒列出來的記號（site.ids 是空的），以前按「不是」吐司「掃描裡找不到這一處的記號，沒有標」。
    # 現在照伺服器的 site.label_ids 標在每一次的那個 id 上（不是位置最近的別的候選）；每一次都已經是這個值 → 送 null（取消）
    body = """
      await labelSite({id: 'c001'}, S_UNL, 'not'); const a = SENT.slice(), t1 = TOAST;
      SENT.length = 0; LAB = 'not'; await labelSite({id: 'c001'}, S_UNL, 'not'); const b = SENT.slice(), t2 = TOAST;
      SENT.length = 0; LAB = null; await labelSite({id: 'c001'}, S_UNL, 'damage'); const c = SENT.slice(), t3 = TOAST;
      SENT.length = 0; const old = Object.assign({}, S_UNL); delete old.label_ids;          // 舊的伺服器（沒有 label_ids）：照舊用 siteCands
      await labelSite({id: 'c001'}, old, 'not');
      return [a, t1, b, t2, c, t3, SENT];"""
    a, t1, b, t2, c, t3, old = run_async(["?LAB_WORD", "?siteCands", "?siteLabelIds", "?keepRes", "labelSite"], body, R4_LABEL_STUBS)
    uid = "sweep-back-surface-x477-y082"
    assert a == [["a", {"face": "back", "id": uid, "value": "not"}], ["b", {"face": "back", "id": uid, "value": "not"}]]
    assert t1 == "記下了：不是傷（2 次掃描都標了）" and "找不到" not in t1
    assert [x[1]["value"] for x in b] == [None, None] and t2 == "取消了"
    assert [x[1] for x in c] == [{"face": "back", "id": uid, "value": "damage"}] * 2 and t3 == "記下了：是傷（2 次掃描都標了）"
    assert [x[1]["id"] for x in old] == ["other-a", "other-b"]


@needs_node
def test_r4_the_drawer_reads_the_answer_from_label_ids_and_never_shows_buttons_that_cannot_work():
    # 抽屜：ids 是空的、label_ids 有 id → 按鈕照放，「你標了」照 label_ids 讀；伺服器說每一次都沒有可以標的 id → 不放按鈕，寫一句原因（清單那一行也一樣）
    body = """
      const c = pcard(true);
      const unl = Object.assign(S_('back', 'surface', null, 'suspect', 'pressure mark / dent'), {key: 'unl', ids: {}, label_ids: {a: ['x']}, printable: false});
      const dead = Object.assign(S_('back', 'surface', null, 'suspect', 'pressure mark / dent'), {key: 'dead', ids: {}, label_ids: {a: []}, printable: false});
      c.merged.sites.push(unl, dead);
      const d1 = await drawerOut(c, unl, 'not'), d2 = await drawerOut(c, dead);
      const row = (s) => { const r = siteRow(c, s, 1, true); return {btns: find(r, (x) => x.tag === 'button' && /btn small/.test(cls(x))).map(txt), text: txt(r)}; };
      return [d1, d2, row(unl), row(dead), NO_LABEL_TEXT];"""
    # siteCands 找到的是位置最近的別的候選（沒有標記）：「你標了」要照 label_ids 的 id 讀，不是照它
    stubs = MK_STUBS.replace("const siteCands = () => [{id: 'x'}]", "const siteCands = () => [{id: 'other'}]")
    assert stubs != MK_STUBS
    d1, d2, r1, r2, why = run_async(MK_NAMES, body, stubs)
    assert d1["btns"] == [["是傷", "false"], ["不是", "true"]] and "你標了：不是傷。再按一次取消。" in d1["text"]
    assert d2["btns"] is None and why in d2["text"] and "你看得出來就直接說" not in d2["text"]
    assert r1["btns"] == ["是傷", "不是"] and r2["btns"] == [] and why in r2["text"]
    assert why == "這一處在每一次掃描裡都沒有記號的編號可以存你的答案，所以這裡不能按是傷或不是"


# ================================================================ 第 8 輪（外部 QA 第 4 輪）：頁面這一邊
@needs_node
def test_r8_q002_a_front_only_scan_names_the_missing_face_and_never_prints_at_most_10():
    # Q-002：只拍正面的乾淨掃描，伺服器給「照片不足」、推不出分數、none_text「背面沒有拍」、原因第一句「背面還沒拍：…」。
    # 章上寫推不出分數和是哪裡沒判；原因照一般的原因列出來。上限是 10（舊的伺服器、第 8 輪以前存的結果）：頁面自己也不寫「最多 10」
    body = """
      const lab = (n) => n.attrs['aria-label'];
      const miss = '背面還沒拍：那一面的置中、角、切邊、表面都沒檢查，拍背面再判';
      const front = {verdict: {state: 'insufficient', state_text: '照片不足', headline: '照片不足以判斷',
        reasons: [{kind: 'unchecked', face: 'back', ids: [], text: miss}],
        predicted: {low: null, high: null, text: '看不出來', ceiling: null, none_text: '背面沒有拍'}}};
      const ten = {verdict: {state: 'clear', state_text: '看不到阻礙', predicted: {low: 5, high: 10, text: '最多 10', ceiling: {corners: [{face: 'front', where: 'TL'}]}}}};
      const tenOld = {verdict: {state: 'clear', state_text: '看不到阻礙', predicted: {low: 5, high: 10, text: '最多 10'}}};
      const nine = {verdict: {state: 'no10', state_text: '上不了 PSA 10', predicted: {low: 5, high: 9, text: '最多 9', ceiling: {corners: [{face: 'front', where: 'TL'}]}}}};
      const vf = verdictOf(front);
      return {front: lab(verdictStamp(vf)), reasons: vf.reasons.map((x) => x.kind + ':' + x.text),
        ten: lab(verdictStamp(verdictOf(ten))), tenOld: lab(verdictStamp(verdictOf(tenOld))), nine: lab(verdictStamp(verdictOf(nine))),
        own: [ownRead(verdictOf(ten)), ownRead(verdictOf(nine))],
        marks: [ten, tenOld, nine].map((r) => lab(scanMark({predicted: r.verdict.predicted})))};"""
    o = run_async(STAMP_NAMES + ["verdictOf", "binOf", "scanMark", "ownRead"], body)
    assert o["front"] == "照片不足・推不出分數・背面沒有拍"
    assert o["reasons"] == ["unchecked:背面還沒拍：那一面的置中、角、切邊、表面都沒檢查，拍背面再判"]
    for t in [o["ten"], o["tenOld"]] + o["own"] + o["marks"]:
        assert "最多 10" not in t and "最多 PSA 10" not in t, t
    assert o["ten"].startswith("看不到阻礙・推不出分數") and o["own"][0] == "推不出分數"
    assert o["nine"].startswith("最多 PSA 9") and o["own"][1] == "最多 9" and o["marks"][2] == "最多 9"   # 上限 9 照舊
    assert "'至少選一面的照片。只拍一面也可以分析，但另一面沒有檢查，不會給分數。'" in JS


@needs_node
def test_r8_q002_the_card_stamp_never_reads_at_most_10():
    # 整張卡只有上限、而且是 10（舊的伺服器）：卡片頁和掃描頁上整張卡的章都畫成看不出來；none_text 說是哪裡沒判
    stubs = "const S = {detail: null};\nconst worstOf = () => null;\n"
    body = """
      const lab = (n) => n.attrs['aria-label'];
      const cm = {differs: false, text: 'x', card_id: 'c001', n_scans: 1, card_estimate: {kind: 'cap', hi: 10, text: '10', word: '最多'}};
      const vv = {state: 'clear', state_text: '看不到阻礙', predicted: null};
      S.detail = {card: {id: 'c001', estimate: {kind: 'cap', lo: null, hi: 10, text: '10', word: '最多', n_scans: 1}, merged: {predicted: {none_text: '正面的左上角沒判到'}}}};
      const a = lab(cardStamp({id: 's', verdict: {state: 'clear'}, card_merge: cm}, vv));
      S.detail.card = {id: 'c001', estimate: {kind: 'range', lo: null, hi: null, text: '看不出來', n_scans: 1}, merged: {predicted: {none_text: '正面的左上角沒判到'}}};
      const b = lab(cardStamp({id: 's', verdict: {state: 'clear'}, card_merge: cm}, vv));
      const g = (e) => lab(gstamp({bin: '10', estimate: e, stamp: {text: String(e.hi), word: '最多'}}));
      return [a, b, g({kind: 'cap', hi: 10, text: '10'}), g({kind: 'cap', hi: 9, text: '9'})];"""
    a, b, g10, g9 = run_async(STAMP_NAMES + ["sealedOf", "cardReadOf", "cardStamp", "gstamp"], body, stubs)
    assert a == b == "看不出來・這張卡 1 次掃描合起來・正面的左上角沒判到"
    assert g10 == "還看不清" and g9 == "最多 9"


@needs_node
def test_r8_q003_q011_the_card_preview_and_why_say_dents_and_unsupported_once():
    # Q-003：整張卡的「壓痕沒檢查」（merged.unchecked_text）卡片預覽章下面一次、「為什麼」抽屜一次，不靠「最低」那一行。
    # Q-011：滿版卡「正面的邊和角沒有算進去」整張卡的章也寫（掃描頁上整張卡的章、卡片預覽章下面）
    dent = "正面、背面沒有掃光影片：壓痕、指甲痕這兩面都沒檢查（壓痕是光影，單張照片看不到），要加拍一段掃光影片"
    stubs = """
let OUT = null;
const openDrawer = (k, ...kids) => { OUT = h('div', {}, ...kids); };
const countsLine = () => null, hideDrawer = () => {};
const S = {detail: null};
const worstOf = (c) => (c.estimate.kind === 'range' && c.estimate.worst_text) || null;
"""
    body = """
      const dent = %r, uns = '正面的邊和角沒有算進去：沒有記號不代表乾淨';
      const c = {id: 'c009', psa: null, why: ['1 個角有磨白'], estimate: {kind: 'cap', hi: 8, text: '8', phrase: '最多 8（只有 1 次掃描）'},
        merged: {unchecked_text: dent, notes: [], predicted: {basis: ['x']}}};
      whyDrawer(c);
      const once = txt(OUT).split(dent).length - 1;
      c.why = [dent]; whyDrawer(c);
      const listed = txt(OUT).split(dent).length - 1;
      c.why = ['1 個角有磨白']; c.merged.unchecked_text = null; whyDrawer(c);
      const none = txt(OUT).split(dent).length - 1;
      S.detail = {card: {id: 'c002', estimate: {kind: 'cap', lo: null, hi: 9, text: '9', word: '最多', n_scans: 2, unsupported_text: uns}}};
      const st = cardStamp({id: 's', verdict: {state: 'no10'}, card_merge: {card_id: 'c002', n_scans: 2, card_estimate: {}}}, {state: 'no10', state_text: '上不了 PSA 10'});
      return [once, listed, none, st.attrs['aria-label']];""" % dent
    once, listed, none, st = run_async(STAMP_NAMES + ["whyDrawer", "sealedOf", "cardReadOf", "cardStamp"], body, stubs)
    assert (once, listed, none) == (1, 1, 0)
    assert st == "最多 PSA 9・這張卡 2 次掃描合起來・正面的邊和角沒有算進去：沒有記號不代表乾淨・上不了 PSA 10・預測，未校正"
    pv = fn("drawPreview")
    assert pv.count("m.unchecked_text") == 2 and "side.push(h('p', {class: 'worst'}, numText(m.unchecked_short || m.unchecked_text)))" in pv   # 第 14 輪 L-4：短的那一句，舊的伺服器沒有就整句
    assert "est.unsupported_text ? h('p', {class: 'n-scans'}, numText(est.unsupported_text)) : null" in pv
    assert "m.predicted.none_text" in pv


@needs_node
def test_r8_q004_a_ceiling_is_its_own_kind_and_back_then_is_the_frozen_estimate():
    # Q-004a：只有上限、實際沒超過（vs.k = cap）：不打勾也不打叉。Q-004b：「當初」照 frozen_estimate；沒有存的寫明是現在的程式算的
    body = """
      const vs = {k: 'cap', t: '只有上限（最多 9）：實際 9 沒有超過，不算命中也不算沒中'};
      const frozen = {id: 'c002', psa: {grade: 9, source: 'typed'}, vs, estimate: {kind: 'cap', hi: 8, text: '8', word: '最多'},
        frozen_estimate: {text: '最多 9', low: null, high: 9, kind: 'cap', scans: ['a', 'b'], at: '2026-12-23 03:35:40', through_slab: false}};
      const live = {id: 'c003', psa: {grade: 10, source: 'label', grader: 'PSA'}, vs: {k: 'hit', t: '在預估範圍內'},
        estimate: {kind: 'range', lo: 8, hi: 10, text: '8–10', word: '預估', through_slab: true}};
      const range = {id: 'c004', psa: {grade: 6, source: 'typed'}, vs: {k: 'miss', t: '比預估低 1'}, estimate: {kind: 'range', lo: 8, hi: 9, text: '8–9', word: '預估'},
        frozen_estimate: {text: '7–8', low: 7, high: 8, kind: 'range', scans: ['a'], at: 'x', through_slab: false}};
      const blind = {id: 'c005', psa: {grade: 7, source: 'typed'}, vs: {k: '', t: '本程式當時看不出來'}, estimate: {kind: 'range', hi: 8, lo: 7, text: '7–8'},
        frozen_estimate: {text: '看不出來', low: null, high: null, kind: null, scans: [], at: 'x', through_slab: false}};
      const box = (c) => { const b = vsBox(c); return {text: txt(b), cls: find(b, (n) => /verdict-txt/.test(cls(n))).map(cls)[0]}; };
      return [box(frozen), box(live), box(range), box(blind), VS_MARK];"""
    f, live, rng, blind, marks = run_async(["?CERT_RE", "?certMask", "numText", "VS_MARK", "vsBox"], body)
    assert f["text"].startswith("當初最多9→PSA 實際9") and f["cls"] == "verdict-txt cap"
    assert "✓" not in f["text"] and "✗" not in f["text"] and "不算命中也不算沒中" in f["text"]
    assert live["text"].startswith("現在的程式算的（記分數的當時沒有存）：本程式隔著盒子估8–10→PSA 標籤10")
    assert rng["text"].startswith("當初預估7–8→") and rng["cls"] == "verdict-txt miss"     # 存下來的是 7–8，不是現在的 8–9
    assert blind["text"].startswith("當初看不出來→")
    assert marks == {"hit": "✓ ", "miss": "✗ ", "cap": ""}
    assert "VS_MARK[c.vs.k] + c.vs.t" in fn("drawPreview")
    sp = fn("sendPage")
    assert "h('td', {class: c.vs && VS_MARK[c.vs.k] != null ? c.vs.k : ''}, c.vs ? c.vs.t : '')" in sp
    assert "wasEst(c).frozen ?" in sp and "LIVE_EST" in sp
    assert "c.psa && c.frozen_estimate ?" in fn("psaDrawer")


@needs_node
def test_r8_q005_the_label_answer_brings_the_fresh_card_reading():
    # Q-005：標記的回應帶 card_merge（第 8 輪的伺服器）：用新的，不沿用舊的（null 也照它）；舊的伺服器沒有這一欄：沿用原本的
    stubs = "const RES = {};\n"
    body = """
      const old = {card_id: 'c001', card_estimate: {hi: 6}, text: '舊的'}, fresh = {card_id: 'c001', card_estimate: {hi: 5}, text: '新的'};
      RES.a = {id: 'a', card_merge: old}; keepRes('a', labelRes({result: {id: 'a', card_merge: fresh}, card_merge: fresh})); const x = RES.a.card_merge.text;
      RES.a = {id: 'a', card_merge: old}; keepRes('a', labelRes({result: {id: 'a'}, card_merge: null})); const y = RES.a.card_merge;
      RES.a = {id: 'a', card_merge: old}; keepRes('a', labelRes({result: {id: 'a'}})); const z = RES.a.card_merge.text;
      return [x, y, z];"""
    assert run_js(["keepRes", "labelRes"], body, stubs) == ["新的", None, "舊的"]
    for name in ("setCorner", "setLabel"):              # 審查 R2-1：先把整張卡新的讀數放進卡片（freshCard），再畫
        assert "show(labelRes(freshCard(j)));" in fn(name)
    for name in ("labelSite", "askSite"):
        assert "keepRes(sid, labelRes(j))" in fn(name)


@needs_node
def test_r8_q005_the_scan_page_says_why_its_own_reading_differs_from_the_card():
    # QA：Sylveon 的 927c、d880、c886、83d2 頁面大字是整張卡的 6，這一次自己看 6–7／最多 7／最多 8／推不出分數，沒有一句說為什麼
    hb = fn("heroBox")
    assert "cm && cm.differs && cm.text ? whyLine(cm.text) : null," in hb
    assert hb.index("whyLine(cm.text)") > hb.index("'這一次單獨看：'")
    body = """
      globalThis.setTimeout = () => 0;
      const n = whyLine('只看這一次是 6–7，整張卡 4 次掃描合起來是 6：背面上邊的壓痕這次只是疑似');
      return [cls(n), txt(n)];"""
    c, t = run_async(["?CERT_RE", "?certMask", "numText", "whyLine"], body)
    assert "merge-line" in c and "own-why" in c and t.startswith("只看這一次是 6–7，整張卡 4 次掃描合起來是 6")
    assert last_decl(".own-why", "margin") == "-2px 0 10px"


@needs_node
def test_r8_q013_an_interrupted_rerun_is_never_drawn_as_a_result():
    # Q-013：伺服器說 lost（重新計算被中斷，舊的圖已經清掉）：卡片裡那一次不畫舊的章，寫伺服器那一句、給重新計算的鈕；
    # 單獨的掃描頁照舊走 failed/lost 那一條。排隊中被丟掉的重算（rerun_dropped）：說一聲，畫之前的結果
    lost = {"id": "s1", "state": "lost", "text": "上一次重新計算被中斷，結果不完整。按「重新計算」再算一次。",
            "error": "上一次重新計算被中斷，結果不完整。", "advice": "按「重新計算」再算一次。"}
    stubs = "const RES = {};\nconst api = async () => (%s);\n" % __import__("json").dumps(lost, ensure_ascii=False)
    body = "try { await resultOf('s1'); return 'drawn'; } catch (e) { return [e.lost, e.error, e.advice, 's1' in RES]; }"
    assert run_async(["resultOf"], body, stubs) == [True, lost["error"], lost["advice"], False]
    dd = fn("drawDetail")
    assert "const noScan = (what) => err && err.lost ? lost() :" in dd and ": err && err.lost ? lost() : null);" in dd
    assert "errBox(err), h('button', {class: 'btn ink wide'" in dd and "'/api/scan/' + sid + '/start'" in dd
    sp = fn("scanPage")
    assert "if (st.state === 'failed' || st.state === 'lost')" in sp and "if (st.rerun_dropped) toast(st.rerun_dropped);" in sp


def test_r8_q013_wait_texts_do_not_promise_seconds():
    # 「和上一次比」「AI 複判」伺服器要先等別的掃描算完（最多 120 秒），AI 本身也可能等到 2 分鐘：不說幾秒鐘、不說最多 2 分鐘
    assert "幾秒鐘" not in JS and "AI 判讀中…（最多 2 分鐘）" not in JS
    assert "'比對中…（可能要一兩分鐘；這台 Mac 正在算別的掃描時會更久）'" in fn("compareSection")
    assert "'AI 判讀中…（可能要一兩分鐘；這台 Mac 正在算別的掃描時會更久）'" in fn("aiSection")


# ================================================================ 第 8 輪審查（修補）：reviewer 2 的頁面那幾條
@needs_node
def test_r2_1_after_a_label_the_card_stamp_uses_the_fresh_card_reading_at_once():
    # 4173 的情形：標了背面右上角，回應的 card_merge.card_estimate 已經是「最多 8」，章卻要等再讀一次卡片才從「最多 PSA 9」換掉
    stubs = "const S = {detail: null};\nconst worstOf = (c) => (c.estimate.kind === 'range' && c.estimate.worst_text) || null;\n"
    body = """
      const lab = (n) => n.attrs['aria-label'];
      const vv = {state: 'no10', state_text: '上不了 PSA 10'};
      S.detail = {card: {id: 'c002', estimate: {kind: 'cap', lo: null, hi: 9, text: '9', word: '最多', n_scans: 2, worst_text: null}}};
      const fresh = {card_id: 'c002', n_scans: 2, differs: true, text: 'x',
        card_estimate: {kind: 'cap', lo: null, hi: 8, text: '8', word: '最多', n_scans: 2, worst_text: null, unsupported_text: null, from_text: null}};
      const before = lab(cardStamp({id: 's', verdict: {state: 'no10'}, card_merge: fresh}, vv));
      const r = labelRes(freshCard({result: {id: 's', verdict: {state: 'no10'}}, card_merge: fresh}));
      const after = lab(cardStamp(r, vv));
      const other = {card_id: 'c999', card_estimate: {kind: 'cap', hi: 5, text: '5', word: '最多'}};
      freshCard({result: {id: 's'}, card_merge: other});
      return [before, after, S.detail.card.estimate.hi];"""
    before, after, hi = run_async(STAMP_NAMES + ["sealedOf", "cardReadOf", "cardStamp", "labelRes", "freshCard"], body, stubs)
    assert before.startswith("最多 PSA 9") and after.startswith("最多 PSA 8") and hi == 8    # 別張卡的回應不動這張卡


@needs_node
def test_r2_6_a_slab_ceiling_keeps_at_most_in_back_then():
    body = """
      const fz = (kind, text, high) => ({psa: {grade: 9}, estimate: {}, frozen_estimate: {text, low: null, high, kind, scans: ['m'], at: 'x', through_slab: true}});
      const w = wasEst(fz('cap', '最多 9', 9)), r = wasEst(fz('range', '8–10', 10));
      const live = wasEst({psa: {grade: 9}, estimate: {kind: 'cap', hi: 9, text: '9', word: '最多', through_slab: true}});
      return [wasLabel(w) + ' ' + w.text, wasLabel(r) + ' ' + r.text, wasLabel(live) + ' ' + live.text];"""
    assert run_js(["wasEst", "wasLabel"], body) == ["本程式隔著盒子估 最多 9", "本程式隔著盒子估 8–10",
                                                     "現在的程式算的（記分數的當時沒有存）：本程式隔著盒子估 最多 9"]


def test_r2_2_the_back_lane_uses_the_frozen_estimate_like_the_table():
    sp = fn("sendPage")
    lane = sp[sp.index("lane('PSA 回來了'"):]
    lane = lane[:lane.index("'還沒有回來的卡。'")]
    assert "const w = wasEst(c);" in lane and "est(c)" not in lane and "w.frozen ? null : h('small', {}, LIVE_EST)" in lane
    assert "(w.word === '最多' ? '最多 ' : '') + w.text" in lane                                # 只有上限的寫「最多」


def test_r2_3_a_lost_scan_shows_no_old_reading_in_the_strip_or_the_log():
    assert "scanNo(cc, x, i) + (x.status === 'lost' ? (x.broken ? '結果檔壞了' : '重新計算被中斷') : x.usable ?" in JS
    assert "pending ? h('p', {}, '還在算') : s.status === 'lost' ? h('p', {}, s.broken ? '結果檔壞了，要重新計算' : '重新計算被中斷，結果不完整') : scanMark(s)," in fn("logTab")


# ================================================================ 第 9 輪（web）：外部 QA 第 5 輪 Q-014、Q-015 的頁面部分，和第 8 輪最後檢查留下的 P-1
# Q-014：掃光影片打得開、可以用的格太少，不是檢查過壓痕；Q-015：兩張照片不是檢查過壓痕；P-1：按了「不是」那一處不見了、取消不了
THIN7 = "正面的掃光影片只有 7 格可以用：壓痕、指甲痕這一面沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）"
SWEEP7 = ("{ok: true, kind: 'video', frames_used: 7, quality: {frames_total: 7, frames_used: 7, swept_fraction: 0.1975, checkable_fraction: 0.0860}, "
          "swept_text: '反光掃過卡面的 19%；其中沒有印刷圖案、判得了壓痕的地方約佔卡面 8%；邊框判得了的比例：上邊 41%、右邊 22%、下邊 0%、左邊 0%', "
          "warnings: ['只有 7 格可以用，太少了，沒有列出任何候選。請重拍一段 3–5 秒的影片', '掃光只檢查沒有印刷圖案的地方（這張卡約 8%）；圖案、文字上面的痕跡這次沒有檢查：在影片畫面裡拖光自己看']}")


def test_r9_the_page_uses_the_same_frame_count_as_sweep_py():
    from tcg_grader import sweep
    m = re.search(r"^const SWEEP_MIN_FRAMES = (\d+);", JS, re.M)
    assert m and int(m.group(1)) == sweep.MIN_FRAMES                                   # 和伺服器同一個數字，不是頁面自己定的


@needs_node
def test_r9_q014_q015_the_sweep_panel_never_shows_a_thin_sweep_or_two_photos_as_a_dent_check():
    body = """
      const one = (sweep, shots) => { const r = graded(false); r.faces.front.sweep = sweep; r.faces.front.shots = shots || 1; return txt(limitsSection(r)); };
      const s8 = Object.assign({}, %(s7)s, {frames_used: 8, quality: {frames_total: 8, frames_used: 8, swept_fraction: 0.39, checkable_fraction: 0.17}, warnings: []});
      const q7 = Object.assign({}, %(s7)s); delete q7.frames_used;                       // 格數只記在 quality 裡：和 grade._sweep_frames 一樣讀到 7
      const old = Object.assign({}, %(s7)s, {quality: {swept_fraction: 0.1975, checkable_fraction: 0.0860}}); delete old.frames_used;   // 都沒有記格數的舊結果：照舊（算檢查過）
      return [one(%(s7)s), one(s8), one(old), one(null, 2), one(null, 1), one(q7)];""" % {"s7": SWEEP7}
    thin, eight, old, two, single, q7 = run_async(GRADED_NAMES, body, GRADED_STUBS + GRADED_R)
    assert "正面的掃光影片只有 7 格可以用" in q7 and "判得了壓痕" not in q7
    # 7 格：寫和伺服器同一句話，不畫「判得了壓痕的地方」的橫條和比例，也不寫「用了 7 格」像是做完了
    assert "正面的掃光影片只有 7 格可以用" in thin and "壓痕、指甲痕這一面沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）" in thin
    assert "判得了壓痕" not in thin and "用了 7 格" not in thin and "約 8%" not in thin
    # 8 格（到了 sweep.MIN_FRAMES）：照舊是檢查過的那一塊（涵蓋多少照伺服器那一句）
    assert "用了 8 格" in eight and "判得了壓痕的地方" in eight and "只有 8 格" not in eight
    assert "判得了壓痕的地方" in old and "正面的掃光影片只有" not in old and "用了" not in old   # 格數都沒記：不寫「用了 undefined 格」
    # 兩張照片、沒有掃光影片：不再說「用了兩張照片一起判」就算了，寫明壓痕不算檢查過；不是「單張照片看不到」那一句
    assert "正面拍了兩張照片、沒有掃光影片" in two and "壓痕、指甲痕不算檢查過，要加拍一段掃光影片" in two and "單張照片" not in two
    assert "正面沒有掃光影片" in single and "只有一張照片時看不到" in single
    for t in (thin, eight, old, two, single, q7):
        assert not re.search(r"undefined|NaN|\[object", t), t


@needs_node
def test_r9_q014_a_thin_sweep_reason_squeezed_out_of_the_reasons_still_reaches_the_first_screen():
    body = """
      const r = graded(false); r.verdict.note_items.push({kind: 'unchecked', text: '%s'});
      return txt(heroNotes(r, verdictOf(r)));""" % THIN7
    assert THIN7 in run_async(GRADED_NAMES, body, GRADED_STUBS + GRADED_R)


@needs_node
def test_r9_q014_the_dent_coverage_sentence_shows_once_in_the_why_drawer_only():
    stubs = PRINT_STUBS + """
let OUT = null; const openDrawer = (k, ...kids) => { OUT = kids.flat(4).filter((x) => x != null && x !== false); };
const worstOf = () => null, hideDrawer = () => {};
"""
    cov = "正面檢查得最多的是第 2 次（12/19 17:01）：掃光影片只在正面沒有印刷圖案的地方（約 8%）檢查了壓痕和刮痕，圖案上面的、最外圈 0.5 mm 的沒有檢查"
    body = """
      const out = [];
      for (const cov of ['%s', null, undefined]) {
        const c = pcard(true); c.why = ['3 處傷']; c.estimate = {hi: 6, phrase: '預估 6'}; c.merged.predicted = {basis: []};
        if (cov !== undefined) c.merged.dent_coverage_text = cov;                    // undefined：舊的伺服器沒有這一欄
        whyDrawer(c); out.push(txt({kids: OUT}));
      }
      return out;""" % cov
    new, none, old = run_async(PRINT_NAMES + ["?countsLine", "whyDrawer"], body, stubs)
    assert new.count(cov) == 1
    for t in (none, old):
        assert "檢查得最多" not in t and not re.search(r"undefined|null|NaN", t), t
    assert "dent_coverage_text" in fn("whyDrawer") and "dent_coverage_text" not in fn("drawPreview")   # 在「為什麼」裡，不在章下面


def test_r9_q015_the_upload_hint_never_offers_a_second_photo_instead_of_the_sweep():
    sb, up = fn("slotBox"), fn("uploadPage")
    assert "'3–5 秒，或第二張照片'" not in JS and "h('small', {class: 'wrap'}, '3–5 秒；也可以放第二張照片（幫反光和磨白，壓痕不算檢查過）')" in sb
    assert "只幫反光" not in JS                                                            # 第 9 輪審查 R2-4：和下面的提示一樣，第二張照片也幫磨白
    assert last_decl(".slot-sweep small.wrap", "white-space") == "normal"            # 375 寬整句看得到，不撐寬頁面
    assert "'掃光影片或第二張照片'" in sb                                                 # 第二張照片照樣可以放在那一格
    assert "幫得上反光擋住的地方和只有一張看得到的磨白，但壓痕不算檢查過" in up


P1_STUBS = """
const A = 'a', B = 'b';
const S_TL = {key: 'back-TL', face: 'back', zone: 'corner', where: 'TL', status: 'decisive', kind_zh: '白邊／磨白', x_mm: 1.48, y_mm: 1.11,
  seen_in: [A, B], label_ids: {a: ['p1'], b: ['p2']}};
const LABS = {a: {}, b: {p3: 'damage'}};                       // b 在同一個地方另一個記號標了「是傷」（不在這一處的 label_ids 裡）
const RES = {}, drawer = {hidden: false}, SENT = [], OPENED = [], TOASTS = [];
let HIDDEN = 0, NEW = true, EXTRA = false, SHIFT = false;
const R = (sid) => ({id: sid, faces: {back: {candidates: []}}, labels: {back: Object.assign({}, LABS[sid])}});
const resultOf = async (sid) => { RES[sid] = R(sid); return RES[sid]; };
const api = async (path, body) => { if (path.startsWith('/api/card/')) return reloadCard();   // 第 9 輪審查 R2-2：取消前重讀卡片
  const sid = path.split('/')[3]; SENT.push([sid, body.id, body.value]);
  if (body.value == null) delete LABS[sid][body.id]; else LABS[sid][body.id] = body.value; return {result: R(sid)}; };
const toast = (t) => { TOASTS.push(t); }, labelsOf = (r, f) => (r.labels || {})[f] || {};
const cand = () => null, matchCand = () => null;
// 伺服器：兩個 id 都是「不是」→ 這一處不在 sites（同一個 key、同一個位置換成看過沒有的那一列＋旁邊的污漬），在 not_sites；取消了就回來
// 只有一個是「不是」：這一處照樣算（decisive），not_sites 只列那一個、counted。EXTRA：同一個位置另有一處別的「不是」（d 的 q9），剛標的那一處在 2 mm 外；
// SHIFT：剛標的那一處（EXTRA 時在 3.48 mm）的位置上有一處污漬，取消以後回來的那一處在 1.48 mm（只照位置找會開錯）
const reloadCard = async () => { const nots = [[A, 'p1'], [B, 'p2']].filter(([sid, id]) => LABS[sid][id] === 'not'), not = nots.length === 2;
  const clean = {key: 'back-TL', face: 'back', zone: 'corner', where: 'TL', status: 'clean', x_mm: 1.48, y_mm: 1.11, not_seen_in: [A, B]};
  const stain = SHIFT ? {key: 'back-corner-x035-y011', face: 'back', zone: 'corner', status: 'stain', x_mm: 3.48, y_mm: 1.11, seen_in: ['d'], label_ids: {d: ['s1']}}
    : {key: 'back-corner-x016-y012', face: 'back', zone: 'corner', status: 'stain', x_mm: 1.6, y_mm: 1.2, seen_in: ['d'], label_ids: {d: ['s1']}};
  const ns = {key: 'not-back-TL', face: 'back', zone: 'corner', where: 'TL', kind_zh: '白邊／磨白', where_zh: '左上角', x_mm: EXTRA ? 3.48 : 1.48, y_mm: 1.11,
    seen_in: nots.map(([sid]) => sid), labels: nots.map(([sid, id]) => ({scan: sid, face: 'back', id})), counted: !not,
    text: not ? '你標了「不是」：不算傷。再按一次「不是」就取消' : '你標了「不是」的那幾次不算；別次掃描在這裡還看得到，所以這一處照樣算進去。再按一次「不是」就取消'};
  const decoy = {key: 'not-back-corner-x015-y011', face: 'back', zone: 'corner', where: 'TL', x_mm: 1.48, y_mm: 1.11, seen_in: ['d'],
    labels: [{scan: 'd', face: 'back', id: 'q9'}], counted: false, text: '你標了「不是」：不算傷。再按一次「不是」就取消'};
  const tl = Object.assign({}, S_TL, {label_ids: {a: ['p1'], b: ['p2', 'p3']}});
  const merged = not ? {sites: [clean, stain]} : {sites: [tl, stain]};
  if (NEW) merged.not_sites = (EXTRA ? [decoy] : []).concat(nots.length ? [ns] : []);
  return {id: 'c001', merged}; };
const markDrawer = (c, s) => { OPENED.push(s); }, hideDrawer = () => { HIDDEN += 1; };
"""
P1_NAMES = ["?LAB_WORD", "?siteCands", "?siteLabelIds", "?keepRes", "?notSites", "labelSite"]


@needs_node
def test_r9_p1_after_not_the_sheet_stays_on_the_same_place_and_undo_clears_only_its_not_labels():
    body = """
      await labelSite({id: 'c001'}, S_TL, 'not');                                    // 抽屜按「不是」
      const opened = OPENED[0], first = SENT.slice();
      SENT.length = 0;
      await labelSite({id: 'c001'}, opened, 'not');                                   // 同一個抽屜再按一次「不是」：取消
      return [first, [opened.key, opened.status, opened.label_ids], SENT, [OPENED[1].key, OPENED[1].status], JSON.parse(JSON.stringify(LABS)), HIDDEN];"""
    first, opened, undo, back, labs, hidden = run_async(P1_NAMES, body, P1_STUBS)
    assert first == [["a", "p1", "not"], ["b", "p2", "not"]]
    # 抽屜開的是剛標的那一處（伺服器的 not_sites，照 id 找），不是同一個 key 的「看過沒有」、也不是旁邊的污漬
    assert opened == ["not-back-TL", "not", {"a": ["p1"], "b": ["p2"]}]
    # 取消只送 not_sites 的 labels（p1、p2）；b 的「是傷」（p3）不動
    assert undo == [["a", "p1", None], ["b", "p2", None]] and labs == {"a": {}, "b": {"p3": "damage"}}
    assert back == ["back-TL", "decisive"] and hidden == 0                            # 那一處回來，抽屜換成它


@needs_node
def test_r9_review_r2_2_undo_reads_the_card_again_and_never_clears_a_label_set_elsewhere():
    """第 9 輪審查 R2-2：頁面讀過的卡片是舊的（別的手機後來把 b 那一筆改成「是傷」）：取消前重讀，只送伺服器現在 not_sites 裡的 id。"""
    body = """
      await labelSite({id: 'c001'}, S_TL, 'not');
      const opened = OPENED[0], stale = {id: 'c001', merged: {sites: [], not_sites: [{key: 'not-back-TL'}]}};
      LABS.b.p2 = 'damage';                                                          // 別的地方改的，頁面不知道
      SENT.length = 0;
      await labelSite(stale, opened, 'not');
      const one = [SENT.slice(), JSON.parse(JSON.stringify(LABS))];
      // 兩筆都在別的地方取消了：什麼都不送，講一句
      LABS.a = {}; LABS.b = {p3: 'damage'}; await labelSite({id: 'c001'}, S_TL, 'not');
      const again = OPENED[OPENED.length - 1];
      delete LABS.a.p1; delete LABS.b.p2; SENT.length = 0;
      await labelSite(stale, again, 'not');
      return [one, SENT, TOASTS[TOASTS.length - 1]];"""
    (sent, labs), none, last = run_async(P1_NAMES, body, P1_STUBS)
    assert sent == [["a", "p1", None]] and labs == {"a": {}, "b": {"p2": "damage", "p3": "damage"}}
    assert none == [] and last == "這一處現在沒有標「不是」了"


@needs_node
def test_r9_review_r2_5_the_sheet_is_reopened_by_the_ids_just_written_not_by_the_nearest_place():
    """第 9 輪審查 R2-5：抽屜接著開的那一處照剛標的 id 找。同一個位置有另一處「不是」（EXTRA）、取消後回來的那一處移開了而原位置是污漬（SHIFT）：
    只照距離找都會開錯。notSites 沒有 seen_in 時照 labels 的掃描補。"""
    body = """
      EXTRA = true; SHIFT = true;
      await labelSite({id: 'c001'}, S_TL, 'not');
      const opened = OPENED[0];
      await labelSite({id: 'c001'}, opened, 'not');
      return [opened.key, opened.label_ids, OPENED[1].key, OPENED[1].status,
              notSites({not_sites: [{key: 'k', labels: [{scan: 'a', id: 'x'}, {scan: 'b', id: 'y'}], seen_in: []}]})[0].seen_in];"""
    key, ids, back, status, seen = run_async(P1_NAMES, body, P1_STUBS)
    assert (key, ids) == ("not-back-TL", {"a": ["p1"], "b": ["p2"]})                 # 不是同一個位置的 d 那一處
    assert (back, status) == ("back-TL", "decisive")                                   # 不是原位置的污漬
    assert seen == ["a", "b"]


@needs_node
def test_r9_p1_an_old_server_without_not_sites_keeps_the_sheet_on_the_place_it_was():
    body = """
      NEW = false; await labelSite({id: 'c001'}, S_TL, 'not');
      return [OPENED[0].key, OPENED[0].status, OPENED[0].label_ids];"""
    assert run_async(P1_NAMES, body, P1_STUBS) == ["back-TL", "not", {"a": ["p1"], "b": ["p2"]}]   # 以前換成同一個位置的「看過沒有」那一列


@needs_node
def test_r9_review_r1_1_a_not_place_still_counted_is_not_shown_as_not_damage():
    """第 9 輪審查 R1-1：只有幾次說「不是」、別次還看得到（not_sites[].counted）：收起來那一列不寫「不算傷」，那一行和抽屜不畫成「不算」，抽屜寫伺服器那一句。"""
    kept = "你標了「不是」的那幾次不算；別次掃描在這裡還看得到，所以這一處照樣算進去。再按一次「不是」就取消"
    ns = ("{key: 'not-back-TL', face: 'back', zone: 'corner', where: 'TL', kind_zh: '白邊／磨白', where_zh: '左上角', x_mm: 1.48, y_mm: 1.11, seen_in: ['a'], "
          "labels: [{scan: 'a', face: 'back', id: 'x'}], counted: true, text: '%s'}" % kept)
    body = """
      const c = pcard(true); c.merged.not_sites = [%s];
      const sec = find({kids: [marksTab(c)].flat(4)}, (x) => (x.attrs || {}).id === 'grp-not')[0];
      return [txt(find(sec, (x) => x.tag === 'summary')[0]), find(sec, (x) => /^srow k-/.test(cls(x))).map(cls)];""" % ns
    real = lambda stubs: stubs.replace(SITE_STATUS_STUB, "")                          # 用頁面真的 siteStatus（替身是舊的那一行）
    summary, rows = run_async(PRINT_NAMES + ["siteStatus"], body, real(PRINT_STUBS))
    assert "你標了「不是」的 1 處" in summary and "不算傷" not in summary and "再按一次「不是」就取消" in summary
    assert rows == ["srow k-notkept"]
    body = """
      const c = pcard(true), s = notSites({not_sites: [%s]})[0];
      return await drawerOut(c, s, 'not');""" % ns
    d = run_async(MK_NAMES + ["?notSites", "siteStatus"], body, real(MK_STUBS))
    assert ["不是", "true"] in d["btns"] and kept in d["text"] and "你說不是，別次還看得到，照樣算" in d["text"] and "你說不是傷，不算" not in d["text"]
    assert "你在 1 次掃描標了「不是」" in d["text"] and "只有 1 次看到" not in d["text"]                    # seen_in 是你標的那幾次，不是看到的那幾次


@needs_node
def test_r9_p1_places_marked_not_stay_reachable_in_a_folded_row():
    ns = ("{key: 'not-back-TL', face: 'back', zone: 'corner', where: 'TL', kind_zh: '白邊／磨白', where_zh: '左上角', x_mm: 1.48, y_mm: 1.11, seen_in: ['a', 'b'], "
          "labels: [{scan: 'a', face: 'back', id: 'x'}, {scan: 'b', face: 'back', id: 'x'}], text: '你標了「不是」：不算傷。再按一次「不是」就取消'}")
    body = """
      const out = [];
      for (const v of [[%s], [], undefined]) {
        const c = pcard(true); if (v !== undefined) c.merged.not_sites = v;
        const sec = find({kids: [marksTab(c)].flat(4)}, (x) => (x.attrs || {}).id === 'grp-not')[0];
        out.push(sec ? [sec.tag, txt(find(sec, (x) => x.tag === 'summary')[0]), find(sec, (x) => /^srow k-/.test(cls(x))).map(cls),
          find(sec, (x) => /^srow-q/.test(cls(x))).length] : null);
      }
      return [out, notSites({not_sites: [%s]})[0]];""" % (ns, ns)
    (new, empty, old), conv = run_async(PRINT_NAMES, body, PRINT_STUBS)
    assert new[0] == "details" and "你標了「不是」的 1 處" in new[1] and "再按一次「不是」就取消" in new[1]
    assert new[2] == ["srow k-not"] and new[3] == 0                                   # 點一行打開抽屜（那裡的「不是」亮著），清單上不放快速按鈕
    assert empty is None and old is None                                              # 沒有標「不是」的、舊的伺服器：不出現
    assert conv["status"] == "not" and conv["label_ids"] == {"a": ["x"], "b": ["x"]} and conv["key"] == "not-back-TL"
    body = """
      const c = pcard(true), s = notSites({not_sites: [%s]})[0];
      return await drawerOut(c, s, 'not');""" % ns
    d = run_async(MK_NAMES + ["?notSites"], body, MK_STUBS)
    assert ["不是", "true"] in d["btns"] and "你說不是傷" in d["text"] and "再按一次取消" in d["text"]


# ================================================================ 第 10 輪（Q-019 頁面、K-001b/c「看不出來」、N-001 卡片身分）
def test_r10_no_flashlight_and_no_numero_sign_on_the_page():
    # K-001b：頁面上的字不叫人拿手電筒；N-001：「Nº 00x」換成卡的短標籤，「Nº」整個不見（掃描頁的「№」是另一個字，不在這一條）
    for text in (JS, HTML):
        assert "手電筒" not in text and "Nº" not in text
    assert "pad3" not in JS


@needs_node
def test_r10_k001c_the_faint_button_sits_next_to_not_and_four_buttons_make_two_rows():
    body = """
      const row = (cur, p, f) => { const n = pickRow(cur, () => {}, p, f); return [cls(n), find(n, (x) => x.tag === 'button').map((b) => [txt(b), b.attrs['aria-pressed']])]; };
      return [row(null, false, false), row(null, false, true), row(null, true, true), row('faint', false, true)];"""
    two, three, four, on = run_async(["pickRow"], body)
    assert two == ["sh-act", [["是傷", "false"], ["不是", "false"]]]
    assert three == ["sh-act three", [["是傷", "false"], ["不是", "false"], ["看不出來", "false"]]]
    assert four[0] == "sh-act four" and [b[0] for b in four[1]] == ["是傷", "不是", "看不出來", "印刷瑕疵"]
    assert ["看不出來", "true"] in on[1]
    assert last_decl(".sh-act", "grid-template-columns") == "1fr 1fr"                     # 四個排兩排（.four 沒有改欄數）


@needs_node
def test_r10_k001c_the_button_shows_only_when_the_server_can_take_it():
    # 一次掃描：第 10 輪的判定一定有 dent_scope_text 這一欄（null 也算），或 features 有 *_n_label_faint；舊的伺服器兩個都沒有
    body = """
      return [faintOk({verdict: {dent_scope_text: null}}), faintOk({features: {back_n_label_faint: 0}}), faintOk({verdict: {}, features: {back_n_label_not: 1}}), faintOk({}), faintOk(null),
              reliefTodo({verdict: {dent_scope_text: 'x'}}), reliefTodo({verdict: {}})];"""
    *ok, new, old = run_js(["faintOk", "RELIEF_TODO", "RELIEF_TODO_OLD", "reliefTodo"], body)
    assert ok == [True, True, False, False, False]
    assert "按「看不出來」" in new and "看不出來" in old and "按「看不出來」" not in old and "先留著" in old
    assert "手電筒" not in new + old


@needs_node
def test_r10_k001c_faint_places_get_a_folded_row_a_status_chip_and_no_count():
    fs = ("{key: 'faint-back-TL', face: 'back', zone: 'corner', where: 'TL', kind_zh: '白邊／磨白', where_zh: '左上角', x_mm: 1.48, y_mm: 1.11, seen_in: ['a', 'b'], "
          "labels: [{scan: 'a', face: 'back', id: 'x'}, {scan: 'b', face: 'back', id: 'x'}], counted: %s, text: '%s'}")
    gone = fs % ("false", "你看過，肉眼看不出來：不算傷，紀錄留著。再按一次「看不出來」就取消")
    kept = fs % ("true", "你標了「看不出來」的那幾次不算；別次掃描在這裡還看得到，所以這一處照樣算進去。再按一次「看不出來」就取消")
    body = """
      const out = [];
      for (const v of [[%s], [%s], [], undefined]) {
        const c = pcard(true); if (v !== undefined) c.merged.faint_sites = v;
        const sec = find({kids: [marksTab(c)].flat(4)}, (x) => (x.attrs || {}).id === 'grp-faint')[0];
        out.push(sec ? [sec.tag, txt(find(sec, (x) => x.tag === 'summary')[0]), find(sec, (x) => /^srow k-/.test(cls(x))).map(cls)] : null);
      }
      return out;""" % (gone, kept)
    real = lambda stubs: stubs.replace(SITE_STATUS_STUB, "")
    new, keep, empty, old = run_async(PRINT_NAMES + ["siteStatus"], body, real(PRINT_STUBS))
    assert new[0] == "details" and "你看過、看不出來的 1 處" in new[1] and "不算傷，紀錄留著。" in new[1] and "再按一次「看不出來」就取消" in new[1]
    assert new[2] == ["srow k-faint"] and keep[2] == ["srow k-faintkept"] and "不算傷" not in keep[1]
    assert empty is None and old is None
    body = """
      const c = pcard(true); c.merged.faint_sites = [%s];
      const on = await drawerOut(c, faintSites(c.merged)[0], 'faint');
      const c2 = pcard(true); c2.merged.faint_sites = [];
      const fresh = await drawerOut(c2, c2.merged.sites.find((s) => s.status === 'suspect'));
      const c3 = pcard(true);
      const legacy = await drawerOut(c3, c3.merged.sites.find((s) => s.status === 'suspect'));
      return [on, fresh.btns, legacy.btns];""" % gone
    on, fresh, legacy = run_async(MK_NAMES + ["?notSites", "?faintSites", "siteStatus"], body, real(MK_STUBS))
    assert ["看不出來", "true"] in on["btns"] and "你看不出來，沒有確認（不算傷）" in on["text"] and "你在 2 次掃描按了「看不出來」" in on["text"]   # 第 12 輪 R12-2 的字
    assert on["text"].count("再按一次") == 1                                          # 伺服器那一句已經講怎麼取消，不再接「你標了：看不出來」
    assert ["看不出來", "false"] in fresh and "看不出來" not in [b[0] for b in legacy]   # 舊的伺服器（沒有 faint_sites）：不放按鈕


FAINT_STUBS = P1_STUBS.replace("=== 'not'", "=== 'faint'").replace("merged.not_sites", "merged.faint_sites") \
    .replace("key: 'not-back-TL'", "key: 'faint-back-TL'").replace("不是", "看不出來")


@needs_node
def test_r10_k001c_faint_undo_reads_the_card_again_and_never_clears_another_scans_answer():
    body = """
      await labelSite({id: 'c001'}, S_TL, 'faint');
      const opened = OPENED[0], first = SENT.slice();
      LABS.b.p2 = 'damage';                                                          // 別的手機後來把 b 那一筆改成「是傷」，頁面不知道
      SENT.length = 0;
      await labelSite({id: 'c001', merged: {sites: [], faint_sites: [{key: 'faint-back-TL'}]}}, opened, 'faint');
      return [first, [opened.key, opened.status, opened.label_ids], SENT, JSON.parse(JSON.stringify(LABS)), HIDDEN];"""
    first, opened, undo, labs, hidden = run_async(P1_NAMES + ["?faintSites"], body, FAINT_STUBS)
    assert first == [["a", "p1", "faint"], ["b", "p2", "faint"]]
    assert opened == ["faint-back-TL", "faint", {"a": ["p1"], "b": ["p2"]}] and hidden == 0   # 抽屜留在剛標的那一處
    assert undo == [["a", "p1", None]] and labs == {"a": {}, "b": {"p2": "damage", "p3": "damage"}}
    body = """
      await labelSite({id: 'c001'}, S_TL, 'faint');
      const again = OPENED[0]; delete LABS.a.p1; delete LABS.b.p2; SENT.length = 0;
      await labelSite({id: 'c001', merged: {sites: [], faint_sites: [{key: 'faint-back-TL'}]}}, again, 'faint');
      return [SENT, TOASTS[TOASTS.length - 1]];"""
    assert run_async(P1_NAMES + ["?faintSites"], body, FAINT_STUBS) == [[], "這一處現在沒有標「看不出來」了"]


@needs_node
def test_r10_k001c_faint_places_are_not_counted_drawn_or_tappable_and_the_corner_says_so():
    body = """
      const a = card(false), b = card(false);
      b.merged.sites.push(S_('front', 'corner', 'TR', 'faint', 'whitening'));
      b.merged.faint_sites = [{key: 'faint-front-TR', face: 'front', zone: 'corner', where: 'TR', x_mm: 61, y_mm: 1, labels: [{scan: 'a', face: 'front', id: 'q'}], counted: false, text: 't'}];
      const tr = cornerMarks(b, 'front').TR;
      const near = nearestSite(b, 'front', 61, 1);
      return [mergedCounts(a.merged), mergedCounts(b.merged), tr && [tr.k, tr.what, tr.site.key], near && near.status];"""
    old, new, tr, near = run_async(FOLD_NAMES + ["?faintSites"], body, FOLD_STUBS)
    assert old == new
    assert tr == ["faint", "你看不出來", "faint-front-TR"] and near != "faint"   # 第 12 輪 R12-2：自己的樣子（以前是 ok，和「看過，沒有」一樣）


@needs_node
def test_r10_q019d_at_most_10_reads_at_most_psa_10_everywhere():
    stubs = """
const cardImg = () => null, tileSrcs = () => [], worstOf = () => null, slabLabel = () => null;
"""
    body = """
      const lab = (n) => n.attrs['aria-label'];
      const p = {low: 10, high: 10, text: '最多 10', grade: null, ceiling: null, worst: 7, worst_text: '疑似的也算進去：最低 7'};
      const c = {id: 'c1', name: 'X', bin: '10', estimate: {kind: 'range', lo: 10, hi: 10, text: '最多 10', word: '預估'}, stamp: {text: '最多 10', word: '預估'}};
      const row = listRow(c), small = find(row, (x) => x.tag === 'small')[0], b = find(row, (x) => x.tag === 'b' && cls(x) === 'num')[0];
      return [lab(verdictStamp({state: 'clear', state_text: '看不到擋住 PSA 10 的問題', predicted: p})), lab(scanMark({predicted: p})), lab(gstamp(c)),
              [txt(small), txt(b)], phraseOf({phrase: '預估 最多 10'}), phraseOf({phrase: '預估 6'}), psaText(false, '最多 10'), psaText(false, '8–9')];"""
    vs, mark, g, row, ph, ph6, a, b = run_async(STAMP_NAMES + ["binOf", "scanMark", "gstamp", "listRow", "phraseOf", "psaText"], body, stubs)
    assert vs.startswith("最多 PSA 10") and "PSA 最多" not in vs
    assert mark == "最多 10" and g == "最多 10" and row == ["最多", "10"]
    assert ph == "最多 10" and ph6 == "預估 6" and a == "最多 PSA 10" and b == "PSA 8–9"


@needs_node
def test_r10_q019e_dent_scope_shows_once_on_the_first_screen_and_a_squeezed_partial_sweep_still_reaches_it():
    part = "背面的掃光影片反光只掃過約 39%：沒掃到的地方壓痕、指甲痕沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）"
    body = """
      const r = graded(false); r.verdict.dent_scope_text = '壓痕只查得到沒有圖案的地方：正面約 27%%、背面約 33%%';
      r.verdict.note_items.push({kind: 'unchecked', text: '%s'});
      const old = graded(false);
      return [txt(heroNotes(r, verdictOf(r))), txt(heroNotes(old, verdictOf(old)))];""" % part
    new, old = run_async(GRADED_NAMES, body, GRADED_STUBS + GRADED_R)
    assert new.count("壓痕只查得到沒有圖案的地方：正面約 27%、背面約 33%") == 1 and part in new
    assert "壓痕只查得到" not in old and "undefined" not in old + new
    dp = fn("drawPreview")
    assert "if (m && m.dent_scope_text) side.push(h('p', {class: 'n-scans scope'}, numText(m.dent_scope_text)));" in dp


@needs_node
def test_r10_n001_tile_and_row_show_the_short_label_or_the_sub_or_nothing():
    stubs = """
const cardImg = () => null, tileSrcs = () => [], worstOf = () => null, slabLabel = () => null, gstamp = () => null, numText = (t) => t;
"""
    body = """
      const one = (c) => { const t = gridTile(Object.assign({id: 'c1', name: 'Sylveon', estimate: {}}, c)), r = listRow(Object.assign({id: 'c1', name: 'Sylveon', estimate: {}}, c));
        const g = find(t, (x) => cls(x) === 'gt-lab')[0], l = find(r, (x) => cls(x) === 'cr-lab')[0];
        return [g ? txt(g) : null, l ? txt(l) : null, cardWho(Object.assign({name: 'Sylveon'}, c))]; };
      return [one({label_short: 'XY04 · XY Black Star Promos', sub: 'XY04'}), one({sub: 'XY04'}), one({}), one({label_short: '', sub: 'XY04'})];"""
    full, sub, none, empty = run_async(["gridTile", "listRow", "cardLabel", "cardWho"], body, stubs)
    assert full == ["XY04 · XY Black Star Promos", "XY04 · XY Black Star Promos", "Sylveon（XY04 · XY Black Star Promos）"]
    assert sub == ["XY04", "XY04", "Sylveon（XY04）"]                                   # 舊的伺服器（沒有 label_short）：用 sub
    assert none == [None, None, "Sylveon"] and empty == [None, None, "Sylveon"]        # 伺服器說沒有（空字串）：什麼都不寫


@needs_node
def test_r10_n001_identity_block_says_how_the_card_was_confirmed():
    stubs = "const numText = (t) => t;\n"
    body = """
      const base = {name: 'Umbreon ex', set_name: 'MEP Black Star Promos', set_code: 'MEP', number: '110', rarity: 'Promo', year: 2026, source_url: 'https://db.example/cards/mep-110'};
      const one = (id, more) => { const n = identityBox(Object.assign({name: 'Umbreon ex', identity: id}, more || {}));
        return n ? {text: txt(n), links: find(n, (x) => x.tag === 'a').map((a) => [a.attrs.href, a.attrs.rel, txt(a)])} : null; };
      return [one(Object.assign({}, base, {confirmed_by: 'picture'})),
              one(Object.assign({}, base, {confirmed_by: 'number+name', note: '30 週年紀念 promo', note_sources: ['https://a.example/x', 'http://b.example/y', 'https://www.c.example/z']})),
              one({name: 'Umbreon ex', number: '110', confirmed_by: 'owner'}),
              one({name: 'Umbreon ex', number: '110', confirmed_by: null, source_url: 'javascript:alert(1)'}),
              one(Object.assign({}, base, {confirmed_by: 'picture'}), {name: '我的月亮伊布', name_by: 'user'}),
              one(null), one(undefined)];"""
    pic, num, own, none, mine, n1, n2 = run_async(["identityBox"], body, stubs)
    assert "正式卡名Umbreon ex" in pic["text"] and "系列MEP Black Star Promos（MEP）" in pic["text"] and "編號110" in pic["text"]
    assert "稀有度Promo" in pic["text"] and "年份2026" in pic["text"] and "怎麼確認的照片和官方圖對得上" in pic["text"]
    assert pic["links"] == [["https://db.example/cards/mep-110", "noopener noreferrer", "打開資料庫的這一筆"]]
    assert "資料庫用編號和卡名找到的，資料庫沒有這張的官方圖可以比" in num["text"] and "本程式自己加的註記（資料庫裡沒有）：30 週年紀念 promo。來源：" in num["text"]
    assert [l[2] for l in num["links"]] == ["a.example", "c.example", "打開資料庫的這一筆"]        # 只連 https
    assert "你填的卡名Umbreon ex" in own["text"] and "你自己填的" in own["text"] and "資料庫" not in own["text"]
    assert "照片上讀到的卡名" in none["text"] and "資料庫找不到這張，版本不知道" in none["text"] and "正式卡名" not in none["text"] and none["links"] == []
    assert "資料庫找到的，給你參考" in mine["text"] and "你填的卡名我的月亮伊布" in mine["text"]
    assert n1 is None and n2 is None
    for o in (pic, num, own, none, mine):
        assert not re.search(r"undefined|null|NaN|\[object", o["text"]), o["text"]


# ================================================================ 第 11 輪 P-301：第二段黑標檢查、整張卡合起來的置中、只量一面時的「最多」
BL_ROW = lambda key, state, word, reasons, more="": (
    "{key: '%s', name: '%s', state: '%s', state_text: '%s', reasons: [%s], unchecked: ['四個角和四條邊的近拍，這一版還沒有'], basis: ['置中：量到 左右 50.4/49.6（±1.2）']%s}"
    % (key, "BGS 黑標（Black Label）" if key == "BGS" else "TAG Pristine 10", state, word, reasons, more))
BL_NOTE = "這不是預測會拿到黑標或 Pristine 10：只列出量到的東西有沒有擋住，沒量到的寫在每一家下面。BGS 送評時要選小分數，才可能出現黑標"
BL_STUBS = "const numText = (t) => t;\n"
BL_NAMES = ["BL_ST", "blackBlock", "gateLine", "cardCentring"]


@needs_node
def test_r11_p301c_each_state_is_one_row_with_its_word_its_deciding_reasons_and_a_fold():
    out_r = "{kind: 'centring', state: 'out', text: '背面置中 左右 58.5/41.5（±2.1）：超過 TAG 要的約 52/48'}, {kind: 'centring', state: 'unsure', text: '正面置中只有 1 次掃描，判不了 51/49：再掃 2 次（合起來 3 次）'}"
    uns_r = "{kind: 'stain', state: 'unsure', text: '有 1 處疑似污漬或分不出來的小點：BGS 的 10 分表面要沒有印刷斑點。擦掉重拍，或看過以後按「不是」，再判'}"
    opn_r = "{kind: 'none', state: 'open', text: '量到的東西沒有一樣擋住；這不是預測，沒量到的見下面'}"
    body = """
      const card = {merged: {blacklabel: {ran: true, note: %r, companies: [%s, %s]}}};
      const one = (n) => { const rows = find(n, (x) => /bl-row/.test(cls(x)));
        return {rows: rows.map((r) => ({cls: cls(r), word: txt(find(r, (x) => cls(x) === 'bl-st')[0]), why: find(r, (x) => cls(x) === 'bl-why').map(txt),
          fold: find(r, (x) => x.tag === 'details').map(txt), foldOpen: find(r, (x) => x.tag === 'details' && x.attrs && 'open' in x.attrs).length,
          summary: find(r, (x) => x.tag === 'summary').map(txt)})),
          order: find(n, (x) => cls(x) === 'blk-note' || /bl-row/.test(cls(x))).map((x) => cls(x) === 'blk-note' ? 'note' : 'row'), note: find(n, (x) => cls(x) === 'blk-note').map(txt), noteInFold: find(n, (x) => x.tag === 'details' && /不是預測會拿到/.test(txt(x))).length,
          title: txt(find(n, (x) => cls(x) === 'blk-h')[0]), text: txt(n), glyphs: find(n, (x) => x.tag === 'glyph').length};
      };
      return [one(blackBlock(card)), one(blackBlock({merged: {blacklabel: {ran: true, note: %r, companies: [%s, %s]}}}))];""" % (
        BL_NOTE, BL_ROW("BGS", "unsure", "還不能判", uns_r), BL_ROW("TAG", "out", "不夠格", out_r),
        BL_NOTE, BL_ROW("BGS", "open", "找不到擋住的理由", opn_r), BL_ROW("TAG", "unsure", "還不能判", uns_r.replace("BGS 的 10 分表面要沒有印刷斑點", "TAG 用高解析度影像看表面")))
    a, b = run_async(BL_NAMES, body, BL_STUBS)
    assert a["title"] == "黑標檢查第二段"
    bgs, tag = a["rows"]
    assert "st-unsure" in bgs["cls"] and bgs["word"] == "還不能判" and bgs["why"] == ["有 1 處疑似污漬或分不出來的小點：BGS 的 10 分表面要沒有印刷斑點。擦掉重拍，或看過以後按「不是」，再判"]
    assert "st-out" in tag["cls"] and tag["word"] == "不夠格"
    # 第一屏只寫決定狀態的理由（不夠格的那一條）；比較輕的（還不能判）收在下面「另外」
    assert tag["why"] == ["背面置中 左右 58.5/41.5（±2.1）：超過 TAG 要的約 52/48"]
    assert "另外正面置中只有 1 次掃描" in tag["fold"][0] and "要求和量到的置中：量到" in tag["fold"][0] and "本程式沒檢查、確認不了的四個角和四條邊的近拍" in tag["fold"][0]
    # 修復輪 R3-3：沒檢查的另外數
    assert bgs["summary"] == ["沒檢查的 1 條・要求和量到的 1 條"] and tag["summary"] == ["沒檢查的 1 條・要求和量到的 1 條・另外 1 條"]
    # 修復輪 R3-1：「不是預測」那一句不用打開就看得到，而且在每一家前面；不打勾、不用形狀記號
    assert a["note"] == [BL_NOTE] and a["noteInFold"] == 0 and a["glyphs"] == 0 and a["order"] == ["note", "row", "row"]
    # 修復輪 R3-4：每一家的細節一開始是收起來的（打開了一塊會長到 1,900 px）
    assert all(r["foldOpen"] == 0 for o in (a, b) for r in o["rows"])
    opn, uns = b["rows"]
    assert "st-open" in opn["cls"] and opn["word"] == "找不到擋住的理由" and opn["why"] == ["量到的東西沒有一樣擋住；這不是預測，沒量到的見下面"]
    assert "另外" not in opn["fold"][0]
    assert "st-unsure" in uns["cls"] and "TAG 用高解析度影像" in uns["why"][0]
    for o in (a, b):
        assert not re.search(r"undefined|null|NaN|\[object|✓|✔|會過|通過|可以拿|保證", o["text"]), o["text"]


@needs_node
def test_r11_p301cd_nothing_on_the_first_screen_when_it_did_not_run_or_the_server_is_old():
    gate = "黑標檢查沒有跑：第一段要先是 10 分，而且沒有確定或疑似的傷。這張卡第一段是 6；有 7 處確定的傷。"
    body = """
      const closed = {blacklabel: {ran: false, gate_reasons: ['這張卡第一段是 6'], gate_text: %r}};
      const r = (m) => [blackBlock({merged: m}), gateLine(m) ? txt(gateLine(m)) : null, gateLine(m) ? cls(gateLine(m)) : null];
      return [r(closed), r({}), r(null), r(undefined), r({blacklabel: {ran: true, companies: []}}), r({blacklabel: {ran: true}}), blackBlock({}),
              r({blacklabel: {ran: false, gate_text: 'x', companies: [{key: 'BGS', state: 'open', state_text: '找不到擋住的理由', reasons: []}]}}),
              r({blacklabel: {ran: true, gate_text: 'x'}})];""" % gate
    closed, old, none1, none2, empty, nocos, nomerged, closed_cos, ran_gate = run_async(BL_NAMES, body, BL_STUBS)
    # 修復輪 R3-4：沒跑的時候就算有 companies 也不畫一塊；跑了的時候就算有 gate_text 也不寫那一行
    assert closed_cos == [None, "x", "note bl-gate"] and ran_gate == [None, None, None]
    assert closed[0] is None and closed[1] == gate and "note" in closed[2]          # 細節裡一行小字
    for x in (old, none1, none2, empty, nocos):
        assert x == [None, None, None]
    assert nomerged is None


@needs_node
def test_r11b_e3_nothing_of_stage_two_and_no_error_when_the_server_set_both_fields_to_null():
    # 第 11b 輪 E-3：第二段出錯時伺服器把 merged.centring、merged.blacklabel 設成 null：頁面不畫、不出錯
    body = """
      const m = {centring: null, blacklabel: null, predicted: {low: 10, high: 10, text: '10'}};
      return [blackBlock({merged: m}), gateLine(m), cardCentring({merged: m})];"""
    assert run_async(BL_NAMES, body, BL_STUBS) == [None, None, None]


@needs_node
def test_r11_p301b_card_centring_is_one_line_per_face_from_the_server():
    body = """
      const one = (ce) => { const n = cardCentring({merged: ce === undefined ? {} : {centring: ce}}); return n ? find(n, (x) => x.tag === 'li').map(txt) : null; };
      return [one({front: {why: null, text: '正面 5 次掃描合起來：左右 46.1/53.9（±1.5）、上下 57.0/43.0（±1.7）'},
                   back: {why: null, text: '背面 5 次掃描合起來：左右 51.5/48.5（±2.5，含框線取哪一條的差 1.5）、上下 53.3/46.7（±0.9）'}}),
              one({front: {why: 'full_art', text: '正面是滿版卡，置中還沒有確定'}, back: {why: null, text: '背面 2 次掃描合起來：左右 49.9/50.1（±1.5）、上下 46.5/53.5（±1.5）'}}),
              one({front: {why: 'slab', text: null}, back: {}}), one(undefined), one(null), cardCentring({})];"""
    syl, umb, blank, old, nul, nom = run_async(BL_NAMES, body, BL_STUBS)
    assert syl == ["正面 5 次掃描合起來：左右 46.1/53.9（±1.5）、上下 57.0/43.0（±1.7）", "背面 5 次掃描合起來：左右 51.5/48.5（±2.5，含框線取哪一條的差 1.5）、上下 53.3/46.7（±0.9）"]
    assert umb == ["正面是滿版卡，置中還沒有確定", "背面 2 次掃描合起來：左右 49.9/50.1（±1.5）、上下 46.5/53.5（±1.5）"]
    assert blank is None and old is None and nul is None and nom is None


def test_r11_p301_wiring_place_colours_and_no_promises():
    d = fn("drawPreview")
    # 修復輪 R3-2：四格、下一步的下面，「看細節」上面
    assert d.index("m ? h('nav', {class: 'counts'") < d.index("      step,\n      blackBlock(c),\n      h('a', {class: 'btn line wide go-detail'")
    assert "cardCentring(c), r ? [scanHead('置中量的是這一次')" in fn("drawDetail")
    assert "gateLine(m))" in fn("marksTab")
    code = src("BL_ST") + src("blackBlock") + src("gateLine") + src("cardCentring")
    for w in ("會過", "通過", "可以拿", "保證", "✓", "✔", "glyph('ok')"):
        assert w not in code, w
    css = CSS[CSS.index("/* 第 11 輪 P-301"):]
    assert "--ok" not in css                                                       # 不用「好」的綠色
    assert last_decl(".bl-row.st-out", "--bl") == "var(--dmg)" and last_decl(".bl-row.st-unsure", "--bl") == "var(--amb-hi)"
    assert ".st-out .bl-st{color:var(--dmg)}" in css and ".st-unsure .bl-st{color:var(--amb)}" in css and ".st-open .bl-st{color:var(--ink);border-color:transparent;padding-right:0}" in css   # R3-1：沒有框


CAPS_STUBS = """
const S = {cap: 'PSA'}, FACE = {front: '正面', back: '背面'};
const put = (el, ...kids) => { el.kids = kids.flat(3).filter((k) => k != null && k !== false); };
const fullArtText = (f) => FACE[f] + '是沒有印刷邊框的滿版卡';
"""


@needs_node
def test_r11_p301a_one_unmeasured_face_makes_every_tile_say_at_most():
    co = "{PSA: {grade: '10', borderline: false, worst_case: '10', best_case: '10', verified: true}, BGS: {grade: '10 Pristine', borderline: false, worst_case: '10 Pristine', best_case: '10 Pristine', verified: 'partial'}, TAG: {grade: '10 Gem Mint', borderline: true, worst_case: '10 Gem Mint', best_case: '10 Pristine', verified: true}}"
    body = """
      const one = (assumed, cap) => { S.cap = cap; const n = capsBox({caps: {assumed, companies: %s}, faces: {front: {full_art: false}, back: {}}});
        return {tiles: find(n, (x) => /^cap( on)?$/.test(cls(x))).map(txt), head: txt(find(n, (x) => cls(x) === 'cap-detail')[0].kids[0])}; };
      return [one(['front'], 'BGS'), one([], 'BGS'), one(undefined, 'PSA')];""" % co
    one, both, old = run_async(["capsBox"], body, CAPS_STUBS)
    assert one["tiles"] == ["PSA最多 10只量一面", "BGS最多 10只量一面", "TAG最多 10只量一面"]            # R3-5：在門檻邊緣的也是
    assert one["head"] == "BGS 置中最多 10 Pristine"
    assert both["tiles"] == ["PSA10確定", "BGS10確定", "TAG1010–10"] and both["head"] == "BGS 置中最高 10 Pristine"   # 兩面都量到：照舊
    assert old["tiles"] == both["tiles"]


@needs_node
def test_r11_repair_partly_verified_thresholds_do_not_say_only_the_10_row_was_read():
    # 修復輪 R2-7：BGS 的 10、9.5、9 三列都對過存檔，「只有 10 分是官方的」不對；哪幾列看下面的 note
    co = "{BGS: {grade: '9', borderline: false, worst_case: '9', best_case: '9', verified: 'partial', note: '存檔確認了 10 Pristine、9.5、9 這三列'}}"
    body = """S.cap = 'BGS'; const n = capsBox({caps: {assumed: [], companies: %s}, faces: {front: {}, back: {}}});
      return find(n, (x) => cls(x) === 'note').map(txt);""" % co
    notes = run_async(["capsBox"], body, CAPS_STUBS)
    assert notes[0] == "有幾列門檻對過官方頁面，其餘是第三方整理的（哪幾列見下面）。" and "存檔確認了 10 Pristine、9.5、9 這三列" in notes
    assert "9 分以下是第三方整理的" not in src("capsBox")


# ================================================================ 第 12 輪：「看不出來」自己一種樣子（R12-2）、一次掃描的角照你標的畫、認不出版本時講查了什麼（R12-4）

def _r12_scans():
    """真的 grade.verdict 算出來的一次掃描（正面右上角一個候選）：每一種標記一筆。"""
    from test_qa_verdict import cand, face, result
    from tcg_grader import grade, scan

    def one(kind, lab):
        c = (cand("w", 62.0, 1.0, 9.0, where="TR") if kind == "decisive" else cand("w", 62.0, 1.0, 2.5, where="TR") if kind == "weak"
             else cand("w", 62.0, 1.0, 9.0, where="TR", source="sweep", sources=["sweep"]))
        f = face(cands=[c])
        f["zones"]["corners"]["TR"]["whitened_mm"] = 0.3
        r = result("20990101-000001-aa01", {"front": f, "back": face()})
        if lab:
            scan._set_label(r, "front", "w", lab)
            r["verdict"] = grade.verdict(r)
        return r
    return one


R12_CS_STUBS = ("const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'}; const fix = (v, n) => Number(v).toFixed(n);\n"
                "const skipOf = () => null, skipTip = () => null, askOf = () => null; const FOIL_WHY = 'foil', ASK_TIP = 'ask', SLAB_CORNER_TEXT = 'slab';\n")


@needs_node
def test_r12_2_the_scan_page_corner_follows_your_label_like_the_headline():
    import json
    one = _r12_scans()
    cases = {"none": one("decisive", None), "faint": one("decisive", "faint"), "not": one("decisive", "not"), "damage": one("decisive", "damage"),
             "weak_faint": one("weak", "faint"), "sweep_faint": one("sweep", "faint"), "weak_not": one("weak", "not")}
    old = json.loads(json.dumps(cases["faint"]))                                        # 舊的伺服器（沒有 faint_kept、sure_alone；那時「看不出來」都不算）
    for k in ("faint_kept", "sure_alone"):
        old["verdict"].pop(k, None)
    old["verdict"]["decisive"] = []
    cases["old_faint"] = old
    body = "const R_ = %s; const out = {}; for (const [k, r] of Object.entries(R_)) { const cs = cornerStatus(r.faces.front, r, 'front').TR; out[k] = [cs.k, cs.text, cs.off || null]; } return out;" % (
        json.dumps(cases, ensure_ascii=False))
    got = run_js(["STRONG", "isSure", "isNick", "zoneScore", "cornerStatus", "CORNER_WORD"], body, R12_CS_STUBS)
    assert got["none"][0] == "dmg" and got["damage"][0] == "dmg"
    assert got["faint"][0] == "dmg" and got["faint"][2] is None                         # R12-1：照片上量得很清楚，看不出來照樣紅
    assert got["not"][0] == "seen" and got["not"][2] == "not" and "你說不是傷" in got["not"][1] and "分數" not in got["not"][1]   # 「不是」：不再紅
    assert got["weak_faint"][0] == "faint" and got["sweep_faint"][0] == "faint" and "沒有確認" in got["weak_faint"][1]
    assert got["weak_not"][0] == "seen"
    assert got["old_faint"][0] == "faint" and all("undefined" not in v[1] and "NaN" not in v[1] for v in got.values())


@needs_node
def test_r12_2_faint_has_its_own_glyph_status_and_crop_never_the_clean_ones():
    body = """
      const g = glyph('faint'), ok = glyph('ok');
      const st = (s) => siteStatus({merged: {}}, s);
      return {g: [g.attrs.class, g.kids.length, JSON.stringify(g.kids) === JSON.stringify(ok.kids)], gly: STATUS_GLY.faint, word: STATUS_WORD.faint,
        sure: st({status: 'faint', counted: true, sure: true}), kept: st({status: 'faint', counted: true, sure: false}), legacy: st({status: 'faint', counted: true}),
        alone: st({status: 'faint', counted: false}), crop: crops({TR: {k: 'faint'}, TL: {k: 'ok'}}).map((x) => x.attrs.class)};"""
    stubs = ("const svg = (tag, attrs) => ({tag, attrs: attrs || {}, kids: [], append(...k) { this.kids.push(...k); }});\n"
             "const h = (tag, attrs, ...kids) => ({tag, attrs: attrs || {}, kids}); const fix = (v) => String(v);\n")
    o = run_js(["glyph", "STATUS_WORD", "STATUS_GLY", "siteStatus", "crops"], body, stubs)
    assert o["g"] == ["gly g-faint", 1, False] and o["gly"] == "faint" and o["gly"] != "ok"
    assert "沒有確認" in o["word"] and "沒有磨白" not in o["word"] and "看過" not in o["word"]
    assert (o["sure"], o["kept"], o["legacy"], o["alone"]) == ("faintsure", "faintkept", "faintkept", "faint")
    assert o["crop"][0] == "crop c-TL k-ok" and o["crop"][1] == "crop c-TR k-faint"
    # 每一個畫狀態的地方都有自己的 k-faint，沒有綠色、沒有勾
    rules = re.findall(r"([^{}]*k-faint[^{}]*|[^{}]*[bt]-faint[^{}]*|\.g-faint[^{}]*)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", CSS, flags=re.S))
    sels = " ".join(s for s, _ in rules)
    for want in (".crop.k-faint", ".ctile.k-faint", ".cz.k-faint", ".srow.k-faint", ".badge.b-faint", ".tchip.t-faint", ".mk-status.k-faint", ".g-faint"):
        assert want in sels, want
    assert not any("--ok" in b or "#5fc792" in b or "#1f6e45" in b for _, b in rules)
    # 字的對比：紙上 --fnt、看板上 --fnt-hi 至少 4.5:1
    lum = lambda hx: sum(w * (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
                         for w, c in zip((0.2126, 0.7152, 0.0722), (int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5))))
    ratio = lambda a, b: (max(lum(a), lum(b)) + 0.05) / (min(lum(a), lum(b)) + 0.05)
    fnt, hi = re.search(r"--fnt:(#[0-9a-f]{6})", CSS).group(1), re.search(r"--fnt-hi:(#[0-9a-f]{6})", CSS).group(1)
    assert ratio(fnt, "#ebebe6") >= 4.5 and ratio(hi, "#1d2025") >= 4.5


@needs_node
def test_r12_2_card_page_corner_and_tile_of_a_faint_site_on_real_merged_data():
    import json
    from tcg_grader import grade
    one = _r12_scans()
    ms = {k: grade.card_merge([(r["id"], r)]) for k, r in (("weak", one("weak", "faint")), ("decisive", one("decisive", "faint")))}
    body = """
      const M_ = %s, out = {};
      for (const [k, m] of Object.entries(M_)) {
        const c = {id: 'c1', merged: m, scan_list: [], estimate: {}};
        const cm = cornerMarks(c, 'front');
        const tile = find({kids: [marksTab(c)].flat(4)}, (x) => /^cz /.test(cls(x)) && / c-TR$/.test(cls(x)))[0];
        out[k] = [cm.TR.k, cm.TR.what, crops(cm).map(cls)[1], cls(tile), tile.attrs['aria-label']];
      }
      return out;""" % json.dumps(ms, ensure_ascii=False)
    real = PRINT_STUBS.replace(SITE_STATUS_STUB, "")
    o = run_async(PRINT_NAMES + ["?notSites", "?faintSites", "siteStatus", "crops"], body, real)
    assert o["weak"][0] == "faint" and o["weak"][2] == "crop c-TR k-faint" and o["weak"][3] == "cz k-faint c-TR"
    assert "沒有確認" in o["weak"][4] and "沒有" != o["weak"][1]
    assert o["decisive"][0] == "dmg" and o["decisive"][2] == "crop c-TR k-dmg"         # R12-1：照樣算的是傷的樣子


@needs_node
def test_r12_4_the_identity_block_says_which_database_was_searched():
    body = """
      const flat = (n) => (n == null ? '' : typeof n === 'string' ? n : Array.isArray(n) ? n.map(flat).join('') : flat(n.kids));
      const box = (why, extra) => flat(identityBox({identity: Object.assign({name: 'Mon', number: '217/187', confirmed_by: null}, why === undefined ? {} : {unknown_why: why}, extra || {})}));
      return [box(null), box('unread'), box('offline'), box('picture'), box(undefined)];"""
    stubs = "const h = (tag, attrs, ...kids) => ({kids}); const numText = (t) => t;"
    nf, unread, off, pic, legacy = run_js(["identityBox"], body, stubs)
    assert "只查英文的卡片資料庫" in nf and "日文或其他語言的卡不在裡面" in nf and "讀錯" in nf and "資料庫找不到這張，版本不知道" in nf
    assert "沒讀到" in unread and "沒有拿去資料庫查" in unread and "資料庫找不到" not in unread
    assert "這次沒有連上資料庫查" in off and "是哪一次印刷不知道" in pic and "英文" not in off + pic
    assert legacy == nf                                                                  # 舊的伺服器（沒有 unknown_why）：照查了找不到講
    for t in (nf, unread, off, pic):
        assert "重拍" not in t and "undefined" not in t and "分數" not in t


# ================================================================ 第 12 輪審查以後的修復（頁面這一邊）：每一條先重現，修之前這些會失敗

R12_MK_STUBS = MK_STUBS.replace("const numText = (t) => t, ", "const ")
R12_MK_NAMES = ["?CERT_RE", "?certMask", "numText"] + MK_NAMES


@needs_node
def test_r12_fix_the_card_drawer_keeps_the_server_sentence_with_numbers_and_picks_the_right_help():
    # 審查 P-1：numText 回傳一串字和 span，以前直接接字串，句子裡有數字就變成「[object …]」（真的卡上 25 個抽屜）
    # 審查 P-3：照片上量得很清楚、照樣算的「看不出來」那一列（faint_sites 的 sure）：說明那一行也要講照樣算，不講「不算傷」
    body = """
      const c = pcard(true); c.merged.faint_sites = [];
      const S2 = (more) => Object.assign(S_('back', 'corner', 'TL', 'decisive', 'whitening', {seen_in: ['a'], label_ids: {a: ['x']}, text: '4 次掃描裡有 3 次看得很清楚'}), more);
      const plain = await drawerOut(c, S2({}));
      const kept = await drawerOut(c, S2({faint_kept: true, sure_alone: true}), 'faint');
      const row = await drawerOut(c, S2({status: 'faint', counted: true, sure: true, text: '你按了「看不出來」，但這一處照片上量得很清楚，照樣算進去，和沒按一樣。再按一次「看不出來」就把這個紀錄拿掉'}), 'faint');
      const weak = await drawerOut(c, S2({status: 'faint', counted: false, text: '程式在這裡量到一點東西，你看過、肉眼看不出來：先不算傷，但也不能說沒有，紀錄留著。再按一次「看不出來」就取消'}), 'faint');
      return [plain.text, kept.text, row.text, weak.text];"""
    plain, kept, row, weak = run_async(R12_MK_NAMES, body, R12_MK_STUBS)
    for t in (plain, kept, row, weak):
        assert "[object" not in t and "undefined" not in t
    assert "4 次掃描裡有 3 次看得很清楚" in plain and "再按一次「看不出來」就取消" not in plain
    assert "4 次掃描裡有 3 次看得很清楚。再按一次「看不出來」就取消。" in kept
    assert kept.count("再按一次") == 1                                                  # 伺服器那一句已經講了，不再接「你標了：看不出來」
    assert "按了也照樣算進去，和沒按一樣" in kept and "不算傷，紀錄留著" not in kept
    assert "按了也照樣算進去，和沒按一樣" in row and "不算傷，紀錄留著" not in row
    assert "不算傷，紀錄留著" in weak and "按了也照樣算進去" not in weak


@needs_node
def test_r12_fix_the_one_scan_sheet_help_and_note_for_a_photo_sure_mark():
    # 審查 P-4（P18）／F5：一次掃描的放大圖抽屜，照片上量得很清楚的那一個：說明講照樣算；按了以後講伺服器那一句和怎麼取消
    body = """
      const R2 = (lab, sure) => { const r = sheetR(lab, true, 'corner', 'whitening'); r.verdict.dent_scope_text = null;
        r.verdict.sure_alone = sure ? [{face: 'back', id: 'p1'}] : []; r.verdict.faint_kept = sure && lab === 'faint' ? [{face: 'back', id: 'p1', text: '伺服器那一句'}] : []; return r; };
      return [sheetOut(R2(null, true)).text, sheetOut(R2(null, false)).text, sheetOut(R2('faint', true)).text, sheetOut(R2('faint', false)).text];"""
    sure, plain, kept, faint = run_async(SHEET_NAMES, body, SHEET_STUBS)
    assert "按了也照樣算進去，和沒按一樣" in sure and "不算傷，紀錄留著；看得到的" not in sure
    assert "不算傷，紀錄留著；看得到的" in plain and "按了也照樣算進去" not in plain
    assert "伺服器那一句。再按一次「看不出來」就取消。" in kept and "你按了「看不出來」：程式在這裡量到一點東西" not in kept
    assert "你按了「看不出來」：程式在這裡量到一點東西" in faint


R12_SCAN_STUBS = ASK_STUBS.replace("const zoneSkip = (st) => st.skip0 || null, zoneScore = () => 0, isSure = () => false, isNick = () => false, ",
                                   "const zoneSkip = (st) => st.skip0 || null, ") + "let OPENED = null; const openSheet = (k) => { OPENED = k; }, candTag = (c) => c.id;\n"
R12_SCAN_NAMES = ["isSure", "isNick", "zoneScore", "zoneOff"] + ASK_SCAN_NAMES + ["cornerStrip"]


@needs_node
def test_r12_fix_scan_page_tiles_sheet_title_and_ledger_follow_your_label():
    # 審查 P-4（P07、P08、P22、P23）／F5：一次掃描的四個角（小方塊、表格）照標題同一個規則；結果是真的 grade.verdict 算的。
    # 有候選的角點開是那個候選的抽屜（openCorner 的角標題那一條只有沒有候選的角走得到，P30 改不到畫面）
    import json
    from tcg_grader import grade
    one = _r12_scans()
    old_print = one("decisive", None)                                                   # 舊的標記：角磨白標成印刷瑕疵（現在 scan.label 不收）
    old_print["labels"] = {"front": {"w": "print"}}
    old_print["verdict"] = grade.verdict(old_print)
    cases = {"faint": one("decisive", "faint"), "print": old_print, "not": one("decisive", "not"),
             "weak_faint": one("weak", "faint"), "weak_not": one("weak", "not"), "none": one("weak", None)}
    body = """
      const R_ = %s, out = {};
      for (const [k, r] of Object.entries(R_)) {
        const cs = cornerStatus(r.faces.front, r, 'front').TR;
        const tile = find(cornerStrip(r, 'front'), (x) => /\\bctile\\b/.test(cls(x)) && /右上角/.test((x.attrs || {})['aria-label'] || ''))[0];
        OPENED = null; S.r = r; openCorner('front', 'TR'); const title = OPENED && OPENED.id;   // 有候選的角：打開那個候選的抽屜（不是角的標題）
        const tds = find({kids: [ledger(r)].flat(4)}, (x) => x.tag === 'td');
        out[k] = {k: cs.k, score: cs.score, tile: cls(tile), st: txt(find(tile, (x) => cls(x) === 'ct-st')[0]), title,
          faint: tds.filter((x) => cls(x) === 'faint').map(txt), said: tds.filter((x) => txt(x).includes('你說不是傷')).map(cls)};
      }
      return [out, CORNER_WORD.faint];""" % json.dumps(cases, ensure_ascii=False)
    o, word = run_async(R12_SCAN_NAMES, body, R12_SCAN_STUBS)
    assert o["faint"]["k"] == "dmg" and o["faint"]["score"] == 9.0 and "你看不出來" not in o["faint"]["st"]   # 照片上量得很清楚：照樣是傷、照樣有分數
    assert o["print"]["k"] == "dmg" and o["print"]["score"] == 9.0                      # 角磨白標印刷瑕疵：當成沒標（grade.label_of）
    for k in ("weak_faint",):
        assert o[k]["k"] == "faint" and o[k]["tile"] == "ctile k-faint" and o[k]["st"] == "你看不出來"
        assert o[k]["title"] == "w" and o[k]["faint"] == ["你看不出來0.3 mm"]
    for k in ("not", "weak_not"):
        assert o[k]["k"] == "seen" and o[k]["st"] == "你說不是傷" and o[k]["title"] == "w" and o[k]["said"] == ["seen"]
    assert o["none"]["k"] == "weak" and o["none"]["faint"] == [] and o["none"]["said"] == []
    assert word == "你看不出來"


@needs_node
def test_r12_fix_scan_rows_pins_and_strength_follow_the_kept_faint():
    # 審查 P-4（P19、P26、P28）：一次掃描的清單那一行、卡上的號碼牌、算不算明顯：照樣算的「看不出來」當成沒標
    stubs = """
const STRONG = 3, FACE = {front: '正面', back: '背面'}, SRC = {}, S = {sel: null, marks: true, adj: null};
const labelsOf = (r, f) => ((r.labels || {})[f]) || {};
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id);
const candTag = () => 'A', spotThumb = () => null, fix = (v) => String(v), scoreBar = () => null, openSheet = () => {}, VB_W = 65, VB_H = 90;
const zoneSkip = () => null, FOIL_WHY = 'foil', gradedOf = () => false, hasVideo = () => false;
"""
    body = """
      const c = {id: 'p', class: 'damage', zone: 'corner', kind: 'whitening', where: 'TR', score: 9, where_zh: '右上角', kind_zh: '白邊', sources: []};
      const r = (kept) => ({labels: {back: {p: 'faint'}}, faces: {back: {candidates: [c]}},
        verdict: {state: 'no10', blockers: [], weak: [], prints: [], stains: [], faint_kept: kept ? [{face: 'back', id: 'p', text: 't'}] : []}});
      const em = (x) => txt(find(findRow(x, 'back', c), (n) => n.tag === 'em')[0] || '');
      const row = (x) => cls(findRow(x, 'back', c));
      const pin = (x) => cls(find(pinsLayer(x, x.faces.back, 'back', {p: [5, 5]}), (n) => /\\bpin\\b/.test(cls(n)))[0]);
      return [em(r(true)), em(r(false)), row(r(true)), row(r(false)), pin(r(true)), pin(r(false)), isStrong(r(true), 'back', c), isStrong(r(false), 'back', c)];"""
    em_k, em_f, row_k, row_f, pin_k, pin_f, st_k, st_f = run_async(
        ["?LAB_WORD", "?PRINT_WORD", "candGlyph", "isStrong", "verdictOf", "findingOrder", "findRow", "?foldedDust", "pinsLayer"], body, stubs)
    assert em_k == "你標了：看不出來（照片上量得很清楚，照樣算）" and em_f == "你標了：看不出來"
    assert "lab-faint" not in row_k and "lab-faint" in row_f and "lab-faint" not in pin_k and "lab-faint" in pin_f
    assert st_k is True and st_f is False


def _css_var(name):
    return re.search(r"--%s:(#[0-9a-f]{6})" % re.escape(name), CSS).group(1)


def _ratio(a, b):
    lum = lambda hx: sum(w * (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
                         for w, c in zip((0.2126, 0.7152, 0.0722), (int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5))))
    return (max(lum(a), lum(b)) + 0.05) / (min(lum(a), lum(b)) + 0.05)


def test_r12_fix_the_faint_colours_are_not_green_and_read_on_the_slab():
    # 審查 P-4（P15、P16、P31）、P-5：看不出來的顏色不是綠色、不是「沒問題」的那兩個；看板上的裁切記號和閉著的眼睛至少 3:1
    fnt, hi = _css_var("fnt"), _css_var("fnt-hi")
    for col in (fnt, hi):
        r, g, b = (int(col[i:i + 2], 16) for i in (1, 3, 5))
        assert g <= r and col not in (_css_var("ok"), _css_var("ok-hi")), col
    resolve = lambda v: _css_var(re.match(r"var\(--([\w-]+)\)", v).group(1)) if v.startswith("var(") else v
    slab = _css_var("slab")
    for sel in (".crop.k-faint", ".ctile .g-faint", ".ctile.k-faint .ct-st"):
        assert _ratio(resolve(last_decl(sel, "color")), slab) >= 3, sel
    assert resolve(last_decl(".ledger td.faint", "color")) == fnt and _ratio(fnt, _css_var("paper")) >= 4.5


@needs_node
def test_r12_fix_the_per_scan_corner_line_never_calls_a_faint_corner_clean():
    # 審查 F3（資料）：卡片頁每一次的那一行（cornerSum）、前後對照（CWORD）：你看不出來的角不寫成沒有磨白
    body = """
      const st = (o) => Object.assign({TL: {k: 'ok'}, TR: {k: 'ok'}, BR: {k: 'ok'}, BL: {k: 'ok'}}, o);
      return [cornerSum('front', st({TR: {k: 'faint'}}), false), cornerSum('front', st({TR: {k: 'faint'}, TL: {k: 'dmg'}}), false), cornerSum('front', st({}), false),
              cornerWord({k: 'faint'})];"""
    stubs = "const FACE = {front: '正面', back: '背面'}, CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};"
    a, b, c, w = run_js(["CWORD", "UNK_WORD", "SLAB_EDGE_SHORT", "cornerWord", "cornerSum"], body, stubs)
    assert a == "正面：沒有確定的磨白（右上角你看不出來，沒有確認）" and "沒有磨白" not in a
    assert b == "正面：左上角磨白（右上角你看不出來，沒有確認）" and c == "正面：沒有磨白" and w == "你看不出來"


@needs_node
def test_r12_fix_the_faintsure_status_draws_as_counted():
    # 審查 P-4（P10）：照樣算的那一列畫成傷的樣子（不是閉著的眼睛）
    o = run_js(["STATUS_WORD", "STATUS_GLY"], "return [STATUS_GLY.faintsure, STATUS_GLY.faint, STATUS_WORD.faintsure];")
    assert o[0] == "dmg" and o[1] == "faint" and "照樣算" in o[2]


# ================================================================ 第 14 輪：每個方向自己的置中、掃光影片在卡邊多看到的、短的壓痕那一句、滿版卡的寫法
R14_STUBS = """
const FACE = {front: '正面', back: '背面'};
const fix = (v, n) => Number(v).toFixed(n);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const tagChip = (k, t) => h('span', {class: 'tchip t-' + k}, t);
const numText = (t) => String(t);
const spotThumb = () => null;
let MODAL = null; const openModal = (u) => { MODAL = u; };
const ax = (use, source, pct, text) => ({pct, sigma: 1.2, mm: 0.4, sigma_mm: 0.05, border_mm: 2.5, source, use, why: null, limits: {}, check: null, text});
const HALF = {ok: false, sides: {}, axes: {lr: Object.assign(ax('cap', 'partial', 61.2, '左右：露出來的一段印刷框 61.2/38.8，誤差約 ±1.2'), {limits: {55: 'outside', 60: 'unknown'}}), tb: ax('show', 'picture', 55.4, '上下：和官方圖比，大約 55/45，不算進分數')}};
"""


@needs_node
def test_r14_every_axis_shows_reading_error_way_and_whether_it_counts():
    body = """
      const a = txt(axisRow('lr', HALF.axes.lr)), b = txt(axisRow('tb', HALF.axes.tb));
      const none = txt(axisRow('tb', Object.assign(ax('none', null, null, '上下：量不到'), {sigma: null, mm: null, sigma_mm: null})));
      const mm = txt(axisRow('tb', Object.assign(ax('show', 'soft', null, '上下：偏了 0.40 mm'), {sigma: null})));
      const f = capsOpen({centering: HALF}, 'front'), g = capsOpen({centering: {axes: {lr: ax('show'), tb: ax('none')}}}, 'back');
      return [a, b, none, mm, f, g, openAxes({centering: HALF}), openAxes({centering: {ok: false}}), openAxes({centering: HALF, centering_manual: {ok: true}})];"""
    a, b, none, mm, f, g, *op = run_async(["RUNG", "USE_WORD", "ST_GLY", "axisRow", "capsOpen", "openAxes"], body, R14_STUBS)
    assert "超過門檻" in a and "在範圍內" not in a and "門檻" not in b                                     # 算進分數的才和門檻比
    assert "左 / 右" in a and "61.2/38.8" in a and "誤差約 ±1.2" in a and "露出來的一段印刷框" in a and "算進分數" in a
    assert "只給你看，不算進分數" in b and "官方圖也沒有印刷框" in b
    assert "沒有量到" in none and "0.40 mm" in mm and "只給你看" in mm
    assert "只有左右算進去" in f and "不代表整張卡" in f and "沒有算進去" in g
    assert op == [True, False, False]
    for t in (a, b, none, mm, f, g):
        assert not re.search(r"undefined|NaN|null|\[object", t), t


@needs_node
def test_r14_a_show_only_axis_is_never_compared_with_a_limit():
    body = """
      const r = {faces: {front: {centering: HALF}, back: {centering: {ok: true, left_pct: 50, top_pct: 50, lr_sigma: 0.2, tb_sigma: 0.2}}}};
      const old = {faces: {front: {centering: {ok: false}}}};
      return [r, old].map((x) => centeringFacts(x).map((q) => [q.face, q.axis || '', q.missing ? 'missing' : q.state, !!q.show]));"""
    new, old = run_async(["centeringFacts", "K_SIGMA"], body, R14_STUBS + "const verdictOf = () => ({limits: {front: 55, back: 75}});")
    assert new == [["front", "lr", "bad", False], ["front", "tb", "missing", True], ["back", "lr", "ok", False], ["back", "tb", "ok", False]]
    assert old == [["front", "", "missing", False]]


@needs_node
def test_r14_strip_marks_are_listed_apart_and_possible_print_is_folded():
    body = """
      const m = (id, print) => ({id, x_mm: 0.2, y_mm: 40, w_mm: 0.3, h_mm: 1, where: 'left', zone: 'edge', where_zh: '左邊（上起 40 mm）', score: 3.1, class: 'unsure', print,
        text: print ? '官方圖在這個位置也印了淺色' : '照片上沒有列出來', crop: 'rim_front_1.jpg'});
      const r = {id: 's', seconds: 1, faces: {front: {rim: [m('rim-front-1', false), m('rim-front-2', true)]}, back: {}}};
      const n = rimSection(r), fold = find(n, (x) => x.attrs && x.attrs.id === 'rim-print');
      find(n, (x) => x.tag === 'button')[0].attrs.onclick();
      return [txt(n), fold.length, txt(fold[0]), rimSection({id: 's', faces: {front: {}, back: {rim: []}}}), MODAL, find(n, (x) => x.tag === 'button').length];"""
    all_, k, fold, none, modal, btn = run_async(["rimSection"], body, R14_STUBS)
    assert "正面 左邊（上起 40 mm）" in all_ and "不算進分數" in all_ and k == 1 and "可能是印刷 1 處" in fold
    assert none is None and modal == "/api/scan/s/crop/rim_front_1.jpg?v=1" and btn == 2                       # 只有兩行可以點開看圖：沒有「是傷／不是」
    assert "rimSection(r)" in fn("show") and "maybe_print" in fn("listSections") and "print: '可能是印刷" in JS


def test_r14_the_stamp_text_wraps_and_the_short_dent_line_is_beside_the_score():
    assert last_decl(".stamp-txt small", "white-space") != "nowrap" and last_decl(".stamp-txt small", "max-width")
    assert "m.unchecked_short || m.unchecked_text" in fn("drawPreview") and "unchecked_short" not in fn("whyDrawer") and "m.unchecked_text" in fn("whyDrawer")


def test_r14_no_page_text_says_the_program_cannot_judge_a_full_art_card():
    assert "還不會判滿版" not in JS.replace("看過了，找到的記號會列出來|程式還不會判滿版閃卡的邊和角", "") and "滿版閃卡的邊和角程式還不會判" not in JS
    assert "沒有記號不代表乾淨" in src("FOIL_WHY")


@needs_node
def test_r14_l3_the_two_centring_readings_are_drawn_side_by_side():
    """第 13b 輪的並排置中（merged.centring.split）：以前沒有測試，拿掉也不會有人知道。"""
    body = """
      let OUT = []; const S = {}, V = {face: 'front'};
      const seg = %s;
      const side = []; const m = {centring: {split: {used: {grade: 9, text: '56/44 左右'}, combined: {grade: 10, text: '54/46 左右'}}}};
      eval(seg); return [find({kids: side}, (x) => cls(x) === 'cen2').length, side.map(txt).join('|'), find({kids: side}, (x) => x.tag === 'dt').map(txt)];"""
    pv = fn("drawPreview")
    seg = pv[pv.index("  const split = "):pv.index("  if (split) side.push(")]
    n, text, heads = run_async([], body % __import__("json").dumps(seg), "const numText = (t) => String(t);")
    assert n == 1 and heads == ["分數用的", "合起來的"] and "9" in text and "10" in text and "56/44" in text and "54/46" in text


@needs_node
def test_r14_strip_marks_show_the_strongest_four_and_fold_the_rest():
    """修復輪 E-5：一面最多列過 10 個，照正面、背面排會把最明顯的埋在下面。"""
    body = """
      const r = {id: 's', seconds: 1, faces: {front: {rim: [2.0, 3.1, 1.6, 9.0].map((q, i) => ({id: 'f' + i, x_mm: 0, y_mm: i, w_mm: 1, h_mm: 1, where_zh: '左' + q, score: q, text: 't'}))},
        back: {rim: [8.0, 1.5].map((q, i) => ({id: 'b' + i, x_mm: 0, y_mm: i, w_mm: 1, h_mm: 1, where_zh: '右' + q, score: q, text: 't'}))}}};
      const n = rimSection(r), rest = find(n, (x) => x.attrs && x.attrs.id === 'rim-rest');
      return [find(n, (x) => x.tag === 'button').map((b) => b.attrs['aria-label']), rest.length, txt(rest[0]), find(rest[0], (x) => x.tag === 'button').length];"""
    names, k, said, inside = run_async(["rimSection"], body, R14_STUBS)
    assert [re.sub(r"[^\d.]", "", x) for x in names] == ["9", "8", "3.1", "2", "1.6", "1.5"] and k == 1 and "另外 2 處" in said and inside == 2


@needs_node
def test_r14_the_card_centring_calls_a_face_open_only_when_a_direction_is_not_counted():
    """修復輪 C-11、JP-7：左右、上下從不同次掃描來、都算進分數的不說「還沒有確定」；兩個方向都沒有讀數時不說「讀數在下面」。"""
    body = """
      const f = (axes) => { const n = cardCentring({merged: {centring: {front: {why: 'x', text: '正面：伺服器的句子', axes}}}}); return [find(n, (x) => x.tag === 'li').map(txt).join('|'), txt(n)]; };
      const one = (use, source, pct) => Object.assign(ax(use, source, pct, 't'), {n: 1});
      return [f({lr: one('cap', 'partial', 50), tb: one('cap', 'partial', 51)}), f({lr: one('cap', 'partial', 50), tb: one('show', 'picture', 51)}), f({lr: Object.assign(one('none', null, null), {n: 0}), tb: Object.assign(one('none', null, null), {n: 0})})];"""
    both, part, none = run_async(["cardCentring"], body, R14_STUBS)
    assert both[0] == "正面：伺服器的句子" and "還沒有確定" not in both[1]
    assert "還沒有確定，兩個方向的讀數在下面" in part[0] and "讀數在下面" not in none[0] and "原因在下面" in none[0]


@needs_node
def test_r14_the_plus_minus_is_explained_and_the_open_centring_is_on_the_stamps():
    """修復輪 JP-1、JP-6。"""
    a, b = run_async(["RUNG", "USE_WORD", "ST_GLY", "axisRow", "axisRows"], "return [txt(axisRows(HALF.axes)), txt(axisRows({lr: Object.assign(ax('none', null, null, 'x'), {sigma: null, mm: null, sigma_mm: null})}))];", R14_STUBS)
    assert "± 的兩倍" in a and "± 的兩倍" not in b
    assert "p.worst_text, p.centring_text, p.unsupported_text" in JS and "worstOf(c), est.centring_text, est.unsupported_text" in JS
    assert "est.centring_text ? h('p', {class: 'n-scans'}" in fn("drawPreview")


# ================================================================ 第 14b 輪 G-7：手機上的兩件事

@needs_node
def test_r14b_a_scan_that_is_still_uploading_says_so_and_offers_no_recount():
    """app 開了一筆、檔案還在傳：伺服器回「lost」（沒有結果、沒有在排隊）。以前寫「沒有算完」、給「重新計算」。過了很久的、重新計算被中斷的照舊。"""
    stubs = """
let app = {kids: []}, timer = null, retries = 0, lastHash = '', answer = null;
const S = {place: null}, history = {replaceState() {}}, location = {hash: ''};
const put = (el, ...k) => { el.kids = k.flat(3).filter((x) => x != null && x !== false); };
let next = null;
const setTimeout = (f) => { retries++; next = f; return 1; };
const nativeReady = () => {}, show = () => {}, sameDrawer = () => {}, sameLater = () => false;
const errBox = (e) => h('div', {class: 'err'}, e.error, e.advice || '', e.text || '');
const cropCorners = () => [];
const api = async () => answer;
const p2 = (n) => String(n).padStart(2, '0');
const sid = (ms) => { const d = new Date(Date.now() - ms); return d.getFullYear() + p2(d.getMonth() + 1) + p2(d.getDate()) + '-' + p2(d.getHours()) + p2(d.getMinutes()) + p2(d.getSeconds()) + '-ab12'; };
const open_ = async (id, st) => { retries = 0; answer = st; location.hash = '#/scan/' + id; scanPage(id); await new Promise((r) => global.setTimeout(r, 20)); return [txt(app), retries]; };
"""
    body = """
      const lost = {state: 'lost', error: '這筆掃描沒有算完（伺服器重新啟動過）'};
      return {young: await open_(sid(5000), lost), old: await open_(sid(3600000), lost),
        rerun: await open_(sid(5000), Object.assign({text: '上一次重新計算被中斷'}, lost)), failed: await open_(sid(5000), {state: 'failed', error: '壞了'}),
        then: (await open_(sid(5000), lost), answer = {state: 'queued', seconds: 1}, await next(), txt(app))};"""
    got = run_async(["?scanOut", "progressView", "?arriving", "scanPage"], body, stubs + "const backBtn = () => null;\n")
    assert "還在上傳" in got["young"][0] and "重新計算" not in got["young"][0] and got["young"][1] == 1            # 每 3 秒再看一次
    for k in ("old", "rerun", "failed"):
        assert "重新計算" in got[k][0] and "還在上傳" not in got[k][0] and got[k][1] == 0, k
    assert "排隊中" in got["then"] and "還在上傳" not in got["then"]                                               # 傳完、開始排隊：同一頁換回進度


@needs_node
def test_every_unfinished_scan_page_has_a_way_back_to_the_collection():
    """手機 app 的觸控檢查 S3：從上傳清單點開「沒成功」「計算中」的卡，下面的選單是藏起來的、頁面上沒有返回，只能把 app 滑掉。"""
    stubs = """
let app = {kids: []}, timer = null, lastHash = '', answer = null;
const S = {place: null}, history = {replaceState() {}}, location = {hash: ''};
const put = (el, ...k) => { el.kids = k.flat(3).filter((x) => x != null && x !== false); };
const setTimeout = () => 1;
const nativeReady = () => {}, show = () => {}, sameDrawer = () => {}, sameLater = () => false;
const errBox = (e) => h('div', {class: 'err'}, (e && e.error) || '');
const cropCorners = () => [];
const backBtn = (parent, label) => h('a', {href: parent, 'aria-label': label});
const api = async (url) => { if (answer instanceof Error || (answer && answer.throws)) throw answer.throws; if (/start$/.test(url)) throw {error: '開不了'}; return answer; };
const p2 = (n) => String(n).padStart(2, '0');
const sid = (ms) => { const d = new Date(Date.now() - ms); return d.getFullYear() + p2(d.getMonth() + 1) + p2(d.getDate()) + '-' + p2(d.getHours()) + p2(d.getMinutes()) + p2(d.getSeconds()) + '-ab12'; };
const links = (n) => (n == null || typeof n !== 'object') ? [] : (n.tag === 'a' && n.attrs.href === '#/' ? [n.attrs['aria-label'] || txt(n)] : []).concat((n.kids || []).flatMap(links));
const open_ = async (id, st) => { answer = st; location.hash = '#/scan/' + id; scanPage(id); await new Promise((r) => global.setTimeout(r, 20)); return links(app); };
"""
    body = """
      const lost = {state: 'lost', error: '這筆掃描沒有算完'};
      const out = {computing: await open_(sid(5000), {state: 'running', step: '正面：找卡片', seconds: 3}), queued: await open_(sid(5000), {state: 'queued', seconds: 1}),
        uploading: await open_(sid(5000), lost), lost: await open_(sid(3600000), lost), failed: await open_(sid(5000), {state: 'failed', error: '壞了'}),
        server: await open_(sid(5000), {throws: {status: 500, error: '伺服器錯誤'}}), gone: await open_(sid(5000), {throws: {status: 404, error: '沒有這筆掃描'}})};
      await open_(sid(5000), {state: 'failed', error: '壞了'});
      find(app, (n) => n.tag === 'button' && txt(n).includes('重新計算'))[0].attrs.onclick();                       // 重新計算也開不了
      await new Promise((r) => global.setTimeout(r, 20));
      out.again = links(app);
      return out;"""
    got = run_async(["?scanOut", "progressView", "?arriving", "scanPage"], body, stubs)
    for state, found in got.items():
        assert len(found) == 1 and "收藏" in found[0], (state, found)


@needs_node
def test_r14b_the_history_list_says_a_fresh_scan_may_still_be_uploading():
    stubs = """
let app = {kids: []};
const put = (el, ...k) => { el.kids = k.flat(9).filter((x) => x != null && x !== false); };
const here = () => 'history', nativeReady = () => {}, numText = (t) => t, backBtn = () => null, FACE = {front: '正面'};
const p2 = (n) => String(n).padStart(2, '0');
const sid = (ms) => { const d = new Date(Date.now() - ms); return d.getFullYear() + p2(d.getMonth() + 1) + p2(d.getDate()) + '-' + p2(d.getHours()) + p2(d.getMinutes()) + p2(d.getSeconds()) + '-ab12'; };
let row = null;
const api = async (u) => (u === '/api/history' ? {scans: [row]} : null);
const page = async (ms) => { row = {id: sid(ms), created: '2099-01-01 00:00:00', status: 'pending', faces: ['front']}; await historyPage(); return txt(app); };
"""
    young, old = run_async(["historyPage", "?arriving"], "return [await page(5000), await page(3600000)];", stubs)
    assert "還在上傳或計算" in young and "還沒有結果" not in young and "上傳了照片，但還沒有結果" in old and "還在上傳" not in old


def test_r14b_the_empty_collection_points_up_to_the_waiting_scans():
    """還沒歸位的掃描現在在這一段的上面。"""
    assert "上面那幾次掃描還沒說是哪一張卡" in fn("drawHome") and "下面那幾次" not in JS


def test_r14b_the_waiting_question_comes_before_the_collection_on_the_home_page():
    page = fn("drawHome")[fn("drawHome").rindex("put(app"):]
    assert page.index("tray") < page.index("tools") < page.index("board")


@needs_node
def test_r14b_an_unchecked_line_is_not_called_a_printed_frame():
    x = "{use: 'show', why: 'unchecked', source: 'partial', pct: 63.5, text: '上下：找到線'}"
    a, b, c = run_async(["RUNG", "USE_WORD", "wayLine", "axisRow"], "return [txt(wayLine(%s)), txt(axisRow('tb', %s)), txt(wayLine({use: 'cap', why: null, source: 'partial'}))];" % (x, x),
                        "const fix = (v, n) => v.toFixed(n), numText = (t) => t, tagChip = (a, b) => b, ST_GLY = {}, ST_WORD = {};")
    assert "印刷框" not in a + b and "照片裡找到的線" in a and "照片裡找到的線" in b and "露出來的一段印刷框" in c
