"""網頁（tcg_grader/web）的文字和約定：收藏首頁、卡片頁、送評、「是同一張嗎？」、評級盒的結果頁、和 iPhone app 的約定（contract F）。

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
    for pat in ["scanPage(m[1], !!m[2])", "historyPage()", "uploadPage(", "cardPage(mc[1], mc[2])", "sendPage()", "homePage()"]:
        assert pat in r, pat
    assert r"/^#\/card\/(c\d+)(?:\/(psa|scan|act))?$/" in r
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
    # 底部中間的掃描鈕是「新的一張」；只有卡片頁的再掃一次／重拍帶卡片編號
    assert "'data-scan': c.id" in fn("drawCard")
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
    t = fn("tile")
    assert "slabLabel(c)" in t and "hitMark(c.vs)" in t and "c.own" in t


# ---------------------------------------------------------------- 卡片頁
def test_card_page_texts():
    d = fn("drawCard")
    for t in ["這張卡走到哪", "掃描過", "決定", "已寄出", "PSA 回來了", "四個角", "掃描紀錄", "筆記", "整理", "改名", "合併",
              "再掃一次這張卡", "我寄出了", "還沒寄，改回去", "填上標籤的分數", "看這次的完整結果"]:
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
    for src in (JS, HTML, CSS, Path(__file__).read_text(encoding="utf-8")):
        assert not re.search(r"\b1\d{8}\b", src)


# ================================================================ 第 6 輪修（審查找到的）：在 node 裡跑頁面上的純函式
def src(name):
    """頂層 function 或 const 的原始碼（到下一個頂層宣告為止）。"""
    m = re.search(r"^(?:(?:async )?function %s\(|const %s = )" % (re.escape(name), re.escape(name)), JS, re.M)
    assert m, name
    nxt = re.search(r"^(?:async function|function|const|let|//) ", JS[m.end():], re.M)
    return JS[m.start(): m.end() + (nxt.start() if nxt else len(JS))]


def run_js(names, body, stubs=""):
    """把幾個頁面上的函式拿出來，配上假的依賴，在 node 裡跑 body（最後一個運算式的值用 JSON 印出來）。"""
    code = stubs + "\n" + "\n".join(src(n) for n in names) + "\nconsole.log(JSON.stringify((() => {" + body + "})()));"
    out = subprocess.run(["node", "-e", code], check=True, capture_output=True, text=True).stdout
    return __import__("json").loads(out)


needs_node = pytest.mark.skipif(not shutil.which("node"), reason="沒有 node")


@needs_node
def test_board_keeps_big_cards_until_a_group_has_four():
    # 審查：Sylveon 填了 PSA 以後「已鑑定」一組兩張，整個首頁變成 80 px 的小格子、說明全不見。每一組自己排，四張以上才用小格子
    got = run_js(["boardLayout"], """return [[1], [1, 1], [1, 2], [1, 1, 1], [2], [3], [4, 1], [1, 9, 2]].map((c) => boardLayout(c));""")
    assert got[0] == {"layout": "solo", "kinds": ["solo"]}
    assert got[1] == {"layout": "few", "kinds": ["few", "few"]}
    assert got[2] == {"layout": "bands", "kinds": ["one", "desk"]}
    assert got[3]["kinds"] == ["one", "one", "one"]
    assert got[4]["kinds"] == ["desk"] and got[5]["kinds"] == ["desk"]
    assert got[6]["kinds"] == ["rows", "one"]
    assert got[7]["kinds"] == ["one", "rows", "desk"]
    d = fn("drawHome")
    assert "kind !== 'rows' ? 'big'" in d                          # 只有 rows 用小卡；why 只在大卡上畫
    assert ".band.desk .tile" in CSS and ".board.desk" not in CSS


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
    assert "worstOf(c)" in fn("heroLines") and "out.unshift(worst)" in fn("heroLines")
    assert "const worst = worstOf(c);" in fn("tile")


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
    slab, raw = run_js(["cornerStatus"], body, stubs)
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
