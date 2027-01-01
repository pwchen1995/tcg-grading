"""第 20 輪（網頁和伺服器）：重算以後舊的頁面拿不到新的圖、會整份重讀（Q-049）；畫面畫手上最新的那一份（Q-050）；
一筆壞的置中不拖垮校正頁（Q-045）；停止時摘要一定寫成停了（Q-046）。全部用編的資料。執行：python -m pytest -q tests/test_r20_web.py"""
import json
import os
import re
import signal
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from PIL import Image

import phone_server
from tcg_grader import cards, store
from test_home_status import home, read  # noqa: F401  （home 是 fixture）
from test_r17 import API, get
from test_stability import ROOT, Mac, call, http_, new_scan, result, root, until  # noqa: F401  （root、http_ 是 fixture）
from test_web import JS, fn, needs_node, run_async

KEEP = "private, max-age=86400"


# ---------------------------------------------------------------- Q-049：伺服器

def scanned(seconds=12.5):
    """算好的一筆，每一種圖都有。"""
    sid = new_scan()
    folder = store.path(sid)
    for sub in ("img", "crop", "relight/front"):
        (folder / sub).mkdir(parents=True)
    Image.fromarray(np.full((900, 650, 3), 90, np.uint8)).save(folder / "img" / "front_original.jpg")
    for f in ("img/front_thumb.jpg", "crop/front_1.jpg", "relight/front/00.jpg"):
        (folder / f).write_bytes(b"\xff\xd8old")
    save(sid, seconds)
    return sid, ["/api/scan/%s/%s" % (sid, p) for p in ("img/front_original.jpg", "img/front_thumb.jpg", "img/front_still.jpg", "img/front_corner_TL.jpg",
                                                       "corner/front/tl.jpg", "crop/front_1.jpg", "relight/front/00.jpg")]


def save(sid, seconds):
    store.save(sid, dict(result(sid), seconds=seconds, faces={"front": {"located": True, "candidates": []}}))


def refused(reply):
    code, head, body = reply
    return code == 409 and head["Cache-Control"] == "no-store" and head["ETag"] is None and "重新計算過" in json.loads(body)["error"]


def test_q049_an_old_address_never_gets_the_new_picture(http_):  # noqa: F811
    sid, paths = scanned(12.5)
    tags = {p: get(http_, p + "?v=12.5")[1]["ETag"] for p in paths}
    save(sid, 45.0)                                                          # 重算過：同一個檔名，新的記號
    for p in paths:
        assert refused(get(http_, p + "?v=12.5")), p
        assert refused(get(http_, p + "?v=12.5", If_None_Match=tags[p])), p   # 手機留著的那一份過期了來問：也不說「沒變」
        for v in ("45", "45.0", "45&c=2026"):                                # 頁面把 45.0 寫成 45
            code, head, _ = get(http_, p + "?v=" + v)
            assert (code, head["Cache-Control"]) == (200, KEEP), (p, v)
        code, head, _ = get(http_, p)                                        # 沒有記號的照舊
        assert (code, head["Cache-Control"]) == (200, "no-cache"), p


def test_q049_no_picture_while_it_is_being_computed_again(http_):  # noqa: F811
    sid, paths = scanned()
    store.mark_rerun(sid, "queued")                                          # 還在排隊：舊的結果和圖都完整
    assert [get(http_, p + "?v=12.5")[0] for p in paths] == [200] * len(paths)
    store.mark_rerun(sid, "running")                                         # 在算（或算到一半被中斷）：圖換了一半
    assert all(refused(get(http_, p + "?v=12.5")) for p in paths)
    assert [get(http_, p)[0] for p in paths] == [200] * len(paths)
    store.clear_rerun(sid)
    (store.path(sid) / "result.json").unlink()                               # 沒有結果：什麼記號都不對
    assert all(refused(get(http_, p + "?v=12.5")) for p in paths)


@pytest.mark.parametrize("finished", [True, False], ids=["finished", "still running"])
def test_q049_a_recompute_that_starts_while_the_file_is_read(http_, monkeypatch, finished):  # noqa: F811
    sid, paths = scanned()
    real = open

    class Slow:
        def __init__(self, f): self.f = f
        def __enter__(self): return self
        def __exit__(self, *a): self.f.close()
        def fileno(self): return self.f.fileno()
        def read(self):
            store.mark_rerun(sid, "running")
            if finished:
                save(sid, 45.0)
                store.clear_rerun(sid)
            return self.f.read()
    monkeypatch.setattr(phone_server, "open", lambda p, m: Slow(real(p, m)), raising=False)
    for p in paths:
        save(sid, 12.5)
        store.clear_rerun(sid)
        assert refused(get(http_, p + "?v=12.5")), p


def test_q049_a_picture_cut_from_the_old_photo_is_not_left_for_the_new_run(http_, monkeypatch):  # noqa: F811
    sid, _ = scanned()
    cut = phone_server._card_only

    def slow(*a, **k):                                                       # 切到一半開始重算：img/、crop/ 清掉了，切好的才寫進去
        store.mark_rerun(sid, "running")
        return cut(*a, **k)
    monkeypatch.setattr(phone_server, "_card_only", slow)
    for p, f, v in (("img/front_still.jpg", "img/front_still.jpg", "?v=12.5"), ("corner/front/tl.jpg", "crop/corner_front_TL.jpg", "")):
        store.clear_rerun(sid)
        assert get(http_, "/api/scan/%s/%s%s" % (sid, p, v))[0] == (409 if v else 200)
        assert not (store.path(sid) / f).exists()


@pytest.mark.parametrize("v", ["x12", ".5", "-1", "nan", "inf", "12.5x"])
def test_q049_a_mark_that_is_no_number_is_not_the_run_either(http_, v):  # noqa: F811
    sid, paths = scanned()
    assert all(refused(get(http_, p + "?v=" + v)) for p in paths)
    assert [get(http_, p + "?v=" + no)[0] for p in paths[:1] for no in ("", "undefined", "null")] == [200] * 3


# ---------------------------------------------------------------- Q-049：頁面

PAGE = """
let app = {kids: []}, asked = [], drawn = [], said = [], img = [], code = {}, data = {}, gates = {}, onError = null;
const location = {hash: '#/'}, here = () => location.hash.replace(/^#\\/?/, ''), errBox = (e) => e.error, nativeReady = () => {}, restoreScroll = () => {}, loadingPage = () => 'loading', dBar = () => null;
const put = (el, ...k) => { el.kids = k.flat(3).filter((x) => x != null && x !== false); };
const V = {tab: 'marks'}, S = {detail: null}, modal = {hidden: false}, cand = () => null, askOf = () => null;
const document = {addEventListener: (t, f, capture) => { if (t === 'error' && capture) onError = f; }, querySelector: () => modal};
const toast = (t) => said.push(t), route = () => drawn.push('route ' + location.hash), replaceTo = (x) => { location.hash = x; drawn.push('go ' + x); }, setHashQuiet = (x) => { location.hash = x; };
const SCROLL = {}, NAV = {dir: 'fwd'}, window = {scrollY: 340};
const Image = class { set src(u) { img.push(u); setTimeout(() => (code[u] ? this.onerror() : this.onload()), 0); } };
const fetch = async (path) => { asked.push(path); const body = JSON.stringify(data[path] || {}), c = code[path] || 200; if (gates[path]) await gates[path].shift();
  if (c === 'net') throw 'net'; return {ok: c < 400, status: c, headers: {get: () => null}, json: async () => JSON.parse(body)}; };
const wait = () => new Promise((r) => setTimeout(r, 20));
"""
MOVED = API + ["RES", "MOVED", "recomputed", "loadImg", "bgOf"]
LISTEN = (re.search(r"^document\.addEventListener\('error'.*$", JS, re.M) or [""])[0]
OLD = "/api/scan/a/img/front_still.jpg?v=1"
DONE = "這一次掃描重新計算過了，已經換成新的結果"


@needs_node
@pytest.mark.parametrize("how", ["picture", "background"])
def test_q049_the_page_reads_the_whole_report_again_once(how):
    got = run_async(MOVED, LISTEN + """
      const u = '%s', show = () => %s; code[u] = 409; data['/api/scan/a'] = {state: 'done', result: {id: 'a', seconds: 2}};
      location.hash = '#/card/c1/d/marks'; S.detail = {sid: 'a', card: {id: 'c1'}}; COL.card = {id: 'c1', scan_list: [{id: 'a', seconds: 1}]}; RES.a = 'old'; COL.home = COL.node = 1;
      show(); show(); await wait(); const first = [drawn.slice(), said.slice(), COL.card, COL.home, COL.node, RES.a || null, modal.hidden, NAV.dir, SCROLL[location.hash]];
      show(); await wait();                                       // 重讀沒有用（還是舊的網址）：不再重讀
      return [first, drawn.length, said.length, asked.filter((p) => p === '/api/scan/a').length];""" % (
        OLD, "onError({target: {tagName: 'IMG', getAttribute: () => u}})" if how == "picture" else "bgOf(u)"), PAGE)
    assert got == [[["route #/card/c1/d/marks/a"], [DONE], None, None, None, None, True, "back", 340], 1, 1, 1]     # 捲回原來的地方：restoreScroll 照這兩個


@needs_node
def test_q049_other_failures_change_nothing_and_a_failed_reading_does_not_loop():
    got = run_async(MOVED, LISTEN + """
      const u = '%s', out = []; const go = async (x) => { await recomputed(x); await wait(); out.push([drawn.length, said.length]); };
      code[u] = 404; await go(u); code[u] = 'net'; await go(u); await go('blob:x'); await go('/api/scan/a/img/front_still.jpg'); await go(null);
      code[u] = 409; location.hash = '#/new'; await go(u);                                        // 正在上傳：不重畫
      location.hash = '#/history'; code['/api/scan/a'] = 'net'; await go(u); code['/api/scan/a'] = 200; await go(u); await go(u);
      const u3 = u.replace('v=1', 'v=3'); code[u3] = 409; const p = recomputed(u3); location.hash = '#/'; await p; out.push([drawn.length, said.length]);   // 問的時候換頁了
      return out;""" % OLD, PAGE)
    assert got == [[0, 0]] * 6 + [[0, 1]] * 4


@needs_node
def test_q049_while_it_is_still_computing_the_page_shows_the_progress():
    got = run_async(MOVED, """
      const u = '%s'; code[u] = 409; data['/api/scan/a'] = {state: 'running'};
      location.hash = '#/card/c1/d/photo/a'; S.detail = {sid: 'a', card: {id: 'c1'}}; await recomputed(u);
      S.detail = null; location.hash = '#/'; code[u.replace('v=1', 'v=2')] = 409; await recomputed(u.replace('v=1', 'v=2'));   // 首頁的小圖：留在首頁
      return [drawn, said];""" % OLD, PAGE)
    assert got == [["go #/scan/a", "route #/"], ["這一次掃描正在重新計算，算好會換成新的結果", "這一次掃描正在重新計算，圖先看不到，算好以後再打開這一頁"]]   # 首頁不會自己再問：不答應


@needs_node
def test_q049_a_page_you_left_while_the_report_is_read_again_is_not_redrawn():
    got = run_async(MOVED, """
      const u = '%s'; let open; code[u] = 409; gates['/api/scan/a'] = [new Promise((r) => { open = r; })]; data['/api/scan/a'] = {state: 'done', result: {id: 'a', seconds: 2}};
      location.hash = '#/history'; const p = recomputed(u); await wait(); location.hash = '#/send'; open(); await p; return [drawn, said];""" % OLD, PAGE)
    assert got == [[], []]


@needs_node
def test_q049_a_newer_result_does_not_put_its_mark_on_the_old_cards_pictures():
    # 卡片（記號、在哪裡）是重算以前讀的，後來單獨讀到新的結果：卡片的圖照舊的網址要（拿到 409 就重讀），不能拿新的圖來畫舊的記號
    got = run_async(API, """
      data['/api/card/c1'] = {id: 'c1', scan_list: [{id: 'a', seconds: 1}]}; data['/api/scan/a'] = {state: 'done', result: {id: 'a', seconds: 2}};
      COL.card = await api('/api/card/c1'); await api('/api/scan/a'); const old = ver('a');
      data['/api/card/c1'].scan_list[0].seconds = 2; COL.card = await api('/api/card/c1'); return [old, ver('a')];""", PAGE)
    assert got == ["?v=1", "?v=2"]


@needs_node
def test_q049_the_light_pictures_are_asked_with_the_mark_of_the_run():
    got = run_async(["PACKS", "packUrl", "loadPack"], """
      const base = '/api/scan/a/relight/front/'; data[base + 'manifest.json'] = {usable: true, frames: [{file: '00.jpg'}], seconds: 9.5, pack_bytes: 77};
      const u = base + '00.jpg?v=12.5&p=9.5-77'; code[u] = 409; await loadPack({id: 'a', seconds: 12.5, faces: {front: {}}}, 'front').ready; return [asked.includes(u), moved];""",
                    PAGE + "window.createImageBitmap = 1; const PACK_WAIT_MS = 1, PACK_WAIT_MAX = 1, PACK_NET_MAX = 1, createImageBitmap = () => 1, hasVideo = () => true, onScan = () => true, PACK_FAILED = new Set(), moved = [], recomputed = (u) => moved.push(u);\n")
    assert got == [True, ["/api/scan/a/relight/front/00.jpg?v=12.5&p=9.5-77"]]


def test_q049_every_picture_of_a_scan_carries_the_mark_and_is_watched():
    assert len(re.findall(r"background-image:url\(", JS)) == 1 and "loadImg(url); return 'background-image:url" in JS     # 背景圖都經過 bgOf
    assert JS.count("new Image()") == 2 and "new Image()" in fn("loadPack")                                              # 其他的都經過 loadImg
    assert fn("compareSection").count("'?v=' + r.seconds + '&c=' + encodeURIComponent((cmp.at || '') + (cmp.with || ''))") == 2
    assert "if (loupe.hidden) loadImg(imgUrl(r, f, S.view));" in JS
    assert LISTEN.endswith("getAttribute('src')); }, true);   // 圖的 error 不會往上傳：用 capture 接")


# ---------------------------------------------------------------- Q-050：畫的那一份

DETAIL = PAGE + """
const doneOf = (c) => c.scan_list, bestScan = (c) => c.scan_list[0];
const drawDetail = (c, tab, r, err) => { S.detail = {card: c}; drawn.push(err ? err.error : r && r.labels); };
const gate = (p) => { let open; (gates[p] = gates[p] || []).push(new Promise((r) => { open = r; })); return () => open(); };
const p = '/api/scan/a', q = '/api/card/c1', C = {id: 'c1', name: 'x', scans: ['a'], scan_list: [{id: 'a', seconds: 1}]};
data[p] = {state: 'done', result: {id: 'a', seconds: 1, labels: 'old'}}; data[q] = C; location.hash = '#/card/c1/d/marks';
"""


@needs_node
@pytest.mark.parametrize("first, slow", [(True, "p"), (True, "q"), (False, "p")], ids=["the result is slow", "the card is slow", "never read before"])
def test_q050_the_page_draws_the_mark_you_just_made(first, slow):
    got = run_async(API + ["RES", "resultOf", "detailPage"], """
      COL.card = C; if (%s) await resultOf('a');
      const open = gate(%s), page = detailPage('c1', 'marks', null); await wait();
      RES.a = {id: 'a', seconds: 1, labels: 'mine'}; open(); await page;                 // 讀的時候標記存好了
      const during = drawn.slice(); data[p].result.labels = 'mine, then another phone'; await detailPage('c1', 'marks', null);
      return [during, drawn[1], RES.a.labels];""" % (json.dumps(first), slow), DETAIL)
    assert got == [["mine"], "mine, then another phone", "mine, then another phone"]


@needs_node
def test_q050_the_answer_asked_for_last_wins_in_any_order():
    got = run_async(API + ["RES", "resultOf"], """
      const out = []; for (const late of [0, 1]) {
        delete RES.a; data[p].result.labels = 'old'; const a = gate(p), b = gate(p), one = resultOf('a'); data[p].result.labels = 'new'; const two = resultOf('a');
        if (late) { b(); await two; a(); } else { a(); await one; b(); }
        out.push([(await one).labels, (await two).labels, RES.a.labels]); gates[p] = [];
      } return out;""", DETAIL)
    assert got == [["old", "new", "new"], ["new", "new", "new"]]


@needs_node
def test_q050_the_line_under_the_stamp_keeps_your_mark_too():
    got = run_async(["RES", "fillMergeLine"], """
      const el = {classList: {toggle() {}}}, open = gate(p); data[p].result.card_merge = {text: '舊的', differs: true};
      const api = async (x) => (await fetch(x)).json(), line = fillMergeLine(Object.assign({merged: {}}, C), el); return 0;""".replace("return 0;", """
      RES.a = {id: 'a', labels: 'mine', card_merge: {text: '新的', differs: true}}; open(); await line; return [txt({kids: el.kids}).includes('新的'), RES.a.labels];""").replace(
        "const api = async (x) => (await fetch(x)).json(), line", "const line"),
                    DETAIL.replace("querySelector: () => modal", "querySelector: () => modal, body: {contains: () => true}") +
                    "const api = async (x) => (await fetch(x)).json(), scansOf = (c) => c.scan_list, when = () => '', numText = (t) => t;\n")
    assert got == [True, "mine"]


# ---------------------------------------------------------------- Q-045：一筆壞的

@pytest.mark.parametrize("axes", [{"lr": 5}, {"lr": "x", "tb": {"pct": 50}}, 7, [1]])
def test_q045_one_broken_centring_leaves_the_other_records(root, http_, axes):  # noqa: F811
    ids = [new_scan() for _ in range(3)]
    for i, sid in enumerate(ids):
        face = {"ok": True, "candidates": [], "centering": {"ok": False, "axes": axes if i == 1 else {"lr": {"pct": 51.0, "use": "show"}}}}
        store.save(sid, dict(result(sid), faces={"front": face}))
        cards.update_card(cards.assign(sid, {"new": True})["id"], {"psa": {"grade": 9 - i}})
    code, out = call(http_, "/api/calibration")
    assert code == 200 and {r["scan_id"]: r["real"]["grade"] for r in out["records"]} == {ids[0]: 9, ids[2]: 7} and out["n"] == 2
    assert out["records"][0]["centring"]["front"]["axes"]["lr"]["pct"] == 51.0
    assert len(cards.calibration_file().read_text().splitlines()) == 2


# ---------------------------------------------------------------- Q-044：一排點的線，頁面不說是印刷框

@needs_node
def test_q044_a_dotted_line_is_not_called_a_printed_frame():
    got = run_async(["RUNG", "rung"], "return ['dotted', 'unchecked', 'uneven', null].map((why) => rung({why, source: 'frame'}));")
    assert "一點一點" in got[0] and "不像印刷框" in got[0] and len(set(got)) == 4 and got[3] == "整條印刷框"


# ---------------------------------------------------------------- Q-046：停止

SLOW = """
    import json, os, sys, threading, time
    sys.path.insert(0, %r)
    import phone_server as ps
    from tcg_grader import store
    ps._bonjour_name = lambda: None
    ps._ifconfig = lambda: ""
    write, slow = store.write_file, []
    def write_file(f, tmp, text):
        if str(f) == ps.HOME_STATUS and slow:                           # 背景那一次 2 秒，停止的那一次 1.5 秒
            if len(slow) == 1:
                open(sys.argv[2], "w").close()
            time.sleep(slow.pop(0) if len(slow) > 1 else slow[0])
        write(f, tmp, text)
    store.write_file = write_file
    def go():
        while not os.path.exists(ps.HOME_STATUS):
            time.sleep(0.05)
        slow[:] = [2.0, 1.5]
        threading.Timer(0.3, lambda: open(sys.argv[2], "w").close()).start()
        ps.home_later()
    threading.Thread(target=go, daemon=True).start()
    ps.serve(int(sys.argv[1]))
"""


def test_q046_the_stop_wins_over_a_slow_write_that_holds_the_lock(tmp_path):
    (tmp_path / "d.py").write_text(textwrap.dedent(SLOW) % str(ROOT))
    f, ready, mac = tmp_path / "home_status.json", tmp_path / "ready", Mac(tmp_path)
    p = subprocess.Popen([sys.executable, "-B", str(tmp_path / "d.py"), str(mac.port), str(ready)],
                         env=dict(os.environ, TCG_SCANS=str(tmp_path / "out" / "scans"), TCG_HOME_STATUS=str(f)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert until(ready.exists, 40) and read(f)["worker"] == "idle"
        p.send_signal(signal.SIGTERM)
        assert p.wait(phone_server.STOP_S + 3) == 0
        assert (read(f)["worker"], read(f)["stage"], read(f)["health"]) == ("stopped", "paused", "warn")
    finally:
        p.kill()
        p.wait()


@pytest.mark.parametrize("before", [None, "不是 JSON", "[]", '{"done_pct": 40.0, "as_of": "2020-05-06T07:08:09+00:00"}'])
def test_q046_the_quick_stop_note_is_a_whole_summary(home, before):  # noqa: F811
    if before:
        home.write_text(before)
    phone_server.home_stopped()
    out = read(home)
    assert (out["worker"], out["stage"], out["blocker"], out["action"]) == ("stopped", "paused", "service", "none")
    assert out["done_pct"] == (40.0 if before and "40" in before else None) and not list(home.parent.glob(".home_status*"))


def test_q046_a_count_that_is_running_when_the_stop_comes_writes_nothing(home, monkeypatch):  # noqa: F811
    monkeypatch.setattr(phone_server, "_stopping", [])
    monkeypatch.setattr(phone_server, "history", lambda: (phone_server.home_stopped(), phone_server._stopping.append(1), [])[2])
    phone_server.home_status()
    assert read(home)["worker"] == "stopped"


def test_q046_a_write_that_is_halfway_cannot_land_on_the_stop_note(home, monkeypatch):  # noqa: F811
    """背景那一份已經寫好暫存檔、還沒換名字的時候停：換不進去。"""
    real = os.replace

    def replace(a, b):
        monkeypatch.setattr(store.os, "replace", real)
        phone_server.home_stopped()
        real(a, b)
    monkeypatch.setattr(store.os, "replace", replace)
    phone_server.home_status()
    assert read(home)["worker"] == "stopped" and not list(home.parent.glob(".home_status*"))


# ---------------------------------------------------------------- 細節頁的卡片圖不被拉長（第 20 輪自己在瀏覽器看到的）

@needs_node
def test_the_card_picture_on_the_details_page_is_not_shrunk_and_is_never_stretched():
    """細節頁的卡片圖不在第一屏：fitHero 不用為了擠進一個畫面把它縮到最小（以前一律 170 點寬，旁邊那排鈕比較高，圖被上下拉長 1.4 倍）。
    第一屏的照舊會縮；不管多小，圖都照自己的比例（align-self:center，不跟著那排鈕拉高）。"""
    from test_web import CSS, run_js
    stubs = """
      const props = {}; let S = {};
      const foot = {getBoundingClientRect: () => ({bottom: 3000})};
      const hero = {style: {setProperty: (k, v) => { props[k] = v; }}, querySelector: (q) => q === '.ex-mount' ? {} : foot};
      const document = {querySelector: () => hero}, window = {innerWidth: 375, innerHeight: 812, scrollY: 0};
    """
    got = run_js(["fitHero"], "S = {detail: {}}; fitHero(); const a = props['--card-w']; S = {}; fitHero(); return [a, props['--card-w']];", stubs)
    assert got == ["263px", "170px"]
    assert __import__("re").search(r"\.ex-mount\{[^}]*align-self:center[^}]*aspect-ratio:65/90", CSS)
