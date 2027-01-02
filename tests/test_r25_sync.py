"""第 25 輪 K1：另一支手機加的卡、改的東西，開著的頁面自己會看到（回到前面、停在收藏每 20 秒、app 下拉）；沒有變就什麼都不動。"""
from test_r17 import API, PAGE
from test_web import JS, needs_node, run_async

NAMES = API + ["homePage", "RES", "resultOf", "CARD_RE", "SYNC_MS", "?SYNC_LIMIT", "syncHold", "keepPlace", "syncPage", "inFront", "sync"]
# 頁面、螢幕、時間的替身。every、seen：這一段自己排的每 20 秒、自己聽的「回到前面」
SYNC = PAGE.replace("let app = {kids: []", "let fields = [], picks = []; let app = {querySelectorAll: (q) => (q.startsWith('input') ? fields : q === 'select' ? picks : []), kids: []") + """
const layers = {'#drawer': {hidden: true}, '#sheet': {hidden: true}, '#modal': {hidden: true}}, heard = {}, every = [], routed = [], toasts = [];
const document = {hidden: false, activeElement: null, querySelector: (q) => layers[q], addEventListener: (k, f) => { heard[k] = f; }};
const setInterval = (f, ms) => every.push([f, ms]), route = () => routed.push(location.hash), toast = (t) => toasts.push(t);
const drawHome = (d) => { put(app, {n: draws.length}); draws.push(d.n); COL.node = app.firstChild; COL.drawn = d; };
const redrawCard = (c) => draws.push('card ' + c.name + (S.detail ? '/' + ((RES[S.detail.sid] || {}).n || '') : ''));
const wait = () => new Promise((r) => setTimeout(r, 5));
"""
# 卡住（stuck）的網址一直不回答，只有被停掉才會結束；回答到一半（half）、沒有這張卡（missing）；limits：這一次最多等多久的計時（用手推）
SYNC = SYNC.replace("const fetch = async (path, opt) => {", """let stuck = [], half = [], missing = []; const limits = [];
const fetch = async (path, opt) => {""").replace("if (down) throw 'net'; if (gate) await gate;", """if (down) throw 'net'; if (gate) await gate;
  if (stuck.includes(path)) await new Promise((ok, no) => { if (opt.signal) opt.signal.addEventListener('abort', () => no('abort')); });
  if (missing.includes(path)) return {ok: false, status: 404, headers: {get: () => null}, json: async () => ({error: '沒有這張卡', advice: ''})};
  if (half.includes(path)) return {ok: true, status: 200, headers: {get: () => null}, json: async () => { throw 'cut'; }};""").replace(
    "if (ms < 1000) return", "if (ms === 4500) { limits.push(f); return 0; } if (ms < 1000) return")


def page(body):
    return run_async(NAMES, body, SYNC + "let syncing = null, covered = false;\n")


@needs_node
def test_an_open_collection_asks_every_20_seconds_and_redraws_only_when_it_changed():
    got = page("""
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {n: 3}; await homePage(); const node = app.firstChild;
      const [tick, ms] = every[0]; calls = []; scrolls = []; window.scrollY = 400;
      tick(); await wait(); const same = [calls.length, app.firstChild === node, draws.length, scrolls.length];
      tags[p] = '"2"'; data[p] = {n: 12}; tick(); await wait(); const changed = [draws.slice(), window.scrollY, scrolls.length];   // 沒有捲
      document.hidden = true; tick(); await wait(); const away = calls.length;
      document.hidden = false; location.hash = '#/card/c1'; tick(); await wait();
      return [every.length, ms, same, changed, away, calls.length];""")
    assert got == [1, 20000, [1, True, 1, 0], [[3, 12], 400, 0], 2, 2]


@needs_node
def test_coming_back_to_the_front_asks_at_once_and_the_pull_waits_for_the_answer():
    got = page("""
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {n: 3}; await homePage(); calls = [];
      document.hidden = true; heard.visibilitychange(); await wait(); const gone = calls.length;
      tags[p] = '"2"'; data[p] = {n: 12}; document.hidden = false; heard.visibilitychange(); await wait(); const back = [calls.length, draws.slice()];
      let open; gate = new Promise((r) => { open = r; }); let done = false; const pull = window.TCGSync(); pull.then(() => { done = true; });
      const twice = window.TCGSync(); await wait(); const during = done; open(); gate = null; await pull;
      return [gone, back, during, done, twice === pull, calls.length];""")
    assert got == [0, [1, [3, 12]], False, True, True, 2]


@needs_node
def test_nothing_is_asked_while_the_scan_screen_covers_the_page():
    got = page("""
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {n: 3}; await homePage(); calls = [];
      window.TCGCover(true); every[0][0](); heard.visibilitychange(); await wait(); const under = calls.length;
      tags[p] = '"2"'; data[p] = {n: 12}; window.TCGCover(false); await wait(); return [under, calls.length, draws];""")
    assert got == [0, 1, [3, 12]]


@needs_node
def test_a_card_added_above_does_not_move_the_row_he_is_looking_at_and_pictures_are_kept():
    # 一列高 100；看著第 5 列（y = 430）時上面多了一列：往下捲一列，同一張卡留在原地。在最上面的時候不捲，新的卡直接看得到
    got = page("""
      let rows = []; const pic = (src) => ({src, complete: true, naturalWidth: 9, getAttribute() { return this.src; }, replaceWith(o) { swaps.push([this.src, o.old === true]); }}), swaps = [];
      const row = (id, old) => ({id, old, getAttribute: () => '#/card/' + id, getBoundingClientRect() { const top = rows.indexOf(this) * 100 - window.scrollY; return {top, bottom: top + 100}; }});
      let pics = [Object.assign(pic('a.jpg'), {old: true}), Object.assign(pic('b.jpg'), {old: true})], folds = [{open: true}, {open: false}], side = [{className: 'chips2', scrollLeft: 70}];
      app.querySelectorAll = (q) => (q.startsWith('.gtile') ? rows : q.startsWith('.proofc') ? pics : q === 'details' ? folds : q.startsWith('.chips2') ? side : []);
      const more = (id) => () => { rows = [id].concat(rows.map((r) => r.id)).map((x) => row(x)); pics = ['new.jpg', 'a.jpg', 'b.jpg'].map(pic); folds = [{open: false}, {open: false}]; side = [{className: 'chips2', scrollLeft: 0}]; };
      rows = ['c1', 'c2', 'c3', 'c4', 'c5', 'c6'].map((x) => row(x)); window.scrollY = 430; keepPlace(more('c7'));
      const out = [window.scrollY, swaps.slice(), folds.map((f) => f.open), side[0].scrollLeft];
      window.scrollY = 0; scrolls = []; keepPlace(more('c8')); return out.concat(window.scrollY, scrolls.length);""")
    assert got == [530, [["a.jpg", True], ["b.jpg", True]], [True, False], 70, 0, 0]


@needs_node
def test_the_mac_does_not_answer_the_page_stays_and_asks_again_soon():
    got = page("""
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {n: 3}; await homePage(); const node = app.firstChild;
      down = true; heard.visibilitychange(); await wait(); const quiet = [app.firstChild === node, later.length, toasts.length];
      await window.TCGSync(); const told = toasts.slice();                 // 他自己拉的才說
      down = false; tags[p] = '"2"'; data[p] = {n: 12}; later[0](); await wait(); const after = draws.slice();
      location.hash = '#/'; put(app, 'fail'); COL.node = null; await window.TCGSync();   // 畫面上是「連不上」
      return [quiet, told.length, told[0].includes('連不上 Mac'), after, app.firstChild === COL.node];""")
    assert got == [[True, 1, 0], 1, True, [3, 12], True]


@needs_node
def test_one_stuck_request_does_not_block_the_next_ones():
    # 審查 F1：Mac 睡著、換 Wi-Fi 時一次問不完的，以前後面的每一次（連下拉）都在等它，什麼都不說
    got = page("""
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {n: 3}; await homePage(); const [tick] = every[0]; calls = [];
      stuck = [p]; tick(); await wait(); let done = false; const pull = window.TCGSync(); pull.then(() => { done = true; }); await wait();
      const waiting = [calls.length, limits.length, done, toasts.length];
      limits[0](); await wait(); const told = [done, toasts.length, (toasts[0] || '').includes('連不上 Mac'), draws.length];
      stuck = []; tags[p] = '"2"'; data[p] = {n: 12}; await window.TCGSync(); const fresh = draws.slice();
      const real = Date.now; stuck = [p]; window.TCGSync(); await wait(); stuck = []; tags[p] = '"3"'; data[p] = {n: 13};
      Date.now = () => real() + 60000; heard.visibilitychange(); await wait(); Date.now = real;       // 在背景時計時停著：回來馬上重新問
      return [waiting, told, fresh, draws, toasts.length];""")
    assert got == [[1, 1, False, 0], [True, 1, True, 1], [3, 12], [3, 12, 13], 1]


@needs_node
def test_a_stuck_card_or_result_and_a_cut_answer_are_told_too():
    got = page("""
      const p = '/api/card/c1', q = '/api/scan/a1', home = '/api/cards'; tags[p] = tags[q] = '"1"'; data[p] = {id: 'c1', name: 'one', scans: []}; data[q] = {state: 'done', result: {id: 'a1'}};
      COL.card = await api(p); await resultOf('a1'); location.hash = '#/card/c1/d/marks/a1'; S.detail = {card: COL.card, sid: 'a1'}; const out = [];
      for (const path of [p, q]) { stuck = [path]; const pull = window.TCGSync(); await wait(); limits[limits.length - 1](); await pull; out.push([toasts.length, draws.length]); }
      stuck = []; S.detail = null; location.hash = '#/'; tags[home] = '"1"'; data[home] = {n: 3}; await homePage(); const node = app.firstChild;
      half = [home]; await window.TCGSync(); return out.concat([[toasts.length, app.firstChild === node, COL.home.n]]);""")
    assert got == [[1, 0], [2, 0], [3, True, 3]]


@needs_node
def test_with_the_mac_off_it_asks_once_more_soon_and_then_only_every_20_seconds():
    got = page("""
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {n: 3}; await homePage(); calls = []; down = true;
      heard.visibilitychange(); await wait(); const soon = later.length; later[0](); await wait();         // 5 秒後那一次也沒連上
      const then = [calls.length, later.length]; every[0][0](); await wait(); const slow = [calls.length, later.length];
      every[0][0](); heard.visibilitychange(); await wait();                              // 自己問的那一次還在問的時候回到前面：也算
      return [soon, then, slow, calls.length, later.length];""")
    assert got == [1, [2, 1], [3, 1], 4, 2]


@needs_node
def test_a_card_that_is_gone_is_opened_again_so_the_page_says_so():
    # 審查 F3：另一支手機把它合併掉了，以前舊的卡一直留在畫面上
    got = page("""
      const p = '/api/card/c1'; tags[p] = '"1"'; data[p] = {id: 'c1', name: 'one', note: '', scans: []}; COL.card = await api(p); location.hash = '#/card/c1';
      missing = [p]; fields = [{tagName: 'TEXTAREA', value: '打到一半'}]; await sync(); const typing = [routed.length, COL.card.name];
      fields = []; await sync(); return [typing, routed, COL.card, draws.length];""")
    assert got == [[0, "one"], ["#/card/c1"], None, 0]


@needs_node
def test_an_open_card_is_read_again_with_the_scan_it_shows():
    got = page("""
      const p = '/api/card/c1', q = '/api/scan/a1'; tags[p] = tags[q] = '"1"'; data[p] = {id: 'c1', name: 'one', scans: []}; data[q] = {state: 'done', result: {id: 'a1', n: 1}};
      COL.card = await api(p); location.hash = '#/card/c1'; calls = [];
      await sync(); const same = draws.length, asked = calls.slice();
      tags[p] = '"2"'; data[p].name = 'two'; await sync(); const changed = draws.slice();
      location.hash = '#/card/c1/d/marks/a1'; await sync(); const loading = draws.length;      // 細節還在讀：不動
      S.detail = {card: COL.card, sid: 'a1'}; await resultOf('a1'); await sync(); const quiet = draws.length;
      tags[q] = '"2"'; data[q].result.n = 2; await sync();                  // 另一支手機標了記號：卡片沒變，這一次的結果變了
      return [same, asked, changed, loading, quiet, draws.slice(1), COL.card.name];""")
    assert got == [0, ["GET /api/card/c1"], ["card two"], 1, 1, ["card two/2"], "two"]


@needs_node
def test_nothing_is_redrawn_under_his_fingers_and_it_shows_up_afterwards():
    got = page("""
      const p = '/api/card/c1'; let n = 1; const change = () => { n++; tags[p] = '"' + n + '"'; data[p] = {id: 'c1', name: 'v' + n, note: '', scans: []}; };
      change(); COL.card = await api(p); location.hash = '#/card/c1'; const out = [];
      const hold = async (on, off) => { change(); on(); await sync(); const a = draws.length; off(); await sync(); out.push([a - out.length, draws.length - out.length]); };
      await hold(() => { document.activeElement = {tagName: 'TEXTAREA'}; }, () => { document.activeElement = null; });
      await hold(() => { fields = [{tagName: 'TEXTAREA', value: '打到一半', defaultValue: ''}]; }, () => { fields = []; });       // 鍵盤收起來了，還沒存
      await hold(() => { fields = [{tagName: 'INPUT', value: '新名字', defaultValue: 'v4'}]; }, () => { fields = [{tagName: 'INPUT', value: 'v4', defaultValue: 'v4'}]; });
      for (const q of ['#drawer', '#sheet', '#modal']) await hold(() => { layers[q].hidden = false; }, () => { layers[q].hidden = true; });
      const opts = [{defaultSelected: false}, {defaultSelected: false}], marked = [{defaultSelected: false}, {defaultSelected: true}];      // 選好了還沒按（審查 F4）；網頁本來就選著的不算
      await hold(() => { picks = [{selectedIndex: 1, options: opts}]; }, () => { picks = [{selectedIndex: 0, options: opts}, {selectedIndex: 1, options: marked}]; });
      for (const k of ['adj', 'rep', 'tour']) await hold(() => { S[k] = {}; }, () => { S[k] = null; });
      return out;""")
    assert got == [[0, 1]] * 10


@needs_node
def test_what_he_did_while_the_mac_was_answering_is_not_undone():
    got = page("""
      const p = '/api/card/c1', home = '/api/cards'; tags[p] = '"1"'; data[p] = {id: 'c1', name: 'one', scans: []}; COL.card = await api(p); location.hash = '#/card/c1';
      let open; const late = async (during) => { gate = new Promise((r) => { open = r; }); const s = sync(); during(); open(); gate = null; await s; };
      tags[p] = '"2"'; await late(() => { COL.card = {id: 'c1', name: 'renamed'}; }); const edited = [draws.length, COL.card.name];
      tags[p] = '"3"'; await late(() => { location.hash = '#/'; }); const left = draws.length;
      location.hash = '#/card/c1/d/marks/a1'; S.detail = {sid: 'a1'}; data['/api/scan/a1'] = {state: 'done', result: {id: 'a1'}};
      tags[p] = '"4"'; await late(() => { S.detail = {sid: 'a2'}; }); S.detail = null; location.hash = '#/card/c1';       // 換了看哪一次
      tags[p] = '"5"'; await late(() => { layers['#drawer'].hidden = false; }); layers['#drawer'].hidden = true; const other = draws.length; location.hash = '#/';
      tags[home] = '"1"'; data[home] = {n: 3}; await homePage(); const first = app.firstChild;
      gate = new Promise((r) => { open = r; }); const quiet = homePage(true); drawHome(COL.home); const filtered = app.firstChild; open(); gate = null; await quiet;   // 等的時候按了篩選：不放回按以前的
      const kept = app.firstChild === filtered, n = draws.length; tags[home] = '"2"'; await late(() => { location.hash = '#/card/c1'; }); location.hash = '#/'; layers['#drawer'].hidden = false; await sync(); const home2 = draws.length - n;      // 點進卡片了、抽屜開著：清單不畫
      layers['#drawer'].hidden = true; await sync();
      return [edited, left, other, filtered !== first, kept, home2, draws.length - n];""")
    assert got == [[0, "renamed"], 0, 0, True, True, 0, 1]


@needs_node
def test_a_pull_reads_the_other_lists_again_and_leaves_an_upload_alone():
    got = page("""
      for (const k of ['send', 'history', 'new/c1', 'scan/s1']) { location.hash = '#/' + k; await sync(); await window.TCGSync(); }
      return [routed, calls.length];""")
    assert got == [["#/send", "#/history"], 0]


@needs_node
def test_a_page_left_on_the_collection_changes_to_the_new_version_by_itself():
    # 第 30 輪 M2：Mac 換版以後，停在收藏不動的手機以前只拿到新的資料，程式還是舊的。正在打字、抽屜開著的時候先不換
    got = run_async(NAMES + ["pageFresh"], """
      const p = '/api/cards', js = '/static/app.js'; let reloads = 0; location.reload = () => reloads++;
      tags[p] = '"1"'; data[p] = {n: 3}; tags[js] = '"a"'; await homePage(); await wait(); const [tick] = every[0]; calls = [];
      tick(); await wait(); const same = [reloads, calls.filter((c) => c.endsWith(js)).length];
      tags[js] = '"b"'; layers['#drawer'].hidden = false; tick(); await wait(); const held = reloads;
      layers['#drawer'].hidden = true; tick(); await wait(); return [same, held, reloads, draws];""",
      SYNC.replace("pageFresh = () => {}, ", "") + "let syncing = null, covered = false, SCRIPT_TAG = null;\n")
    assert got == [[0, 1], 0, 1, [3]]


@needs_node
def test_the_change_to_a_new_version_keeps_the_search_the_filter_and_the_place():
    # 第 30 輪審查 B1：每 20 秒會問有沒有新版以後，找到一半整頁自己重新載入，找卡的字沒了、清單跳回最上面
    stubs = SYNC.replace("pageFresh = () => {}, ", "").replace("restoreScroll = () => scrolls.push('restore'), ", "") + """
      const kept = {}, sessionStorage = {getItem: (k) => (k in kept ? kept[k] : null), setItem: (k, v) => { kept[k] = v; }, removeItem: (k) => { delete kept[k]; }};
      const SCROLL = {}, NAV = {dir: 'none'}, requestAnimationFrame = (f) => f(); let syncing = null, covered = false, SCRIPT_TAG = null;
      const load = async () => { for (const k in SCROLL) delete SCROLL[k]; NAV.dir = 'none'; Object.assign(V, {q: '', bin: null}); Object.assign(COL, {home: null, node: null, drawn: null}); SCRIPT_TAG = null; window.scrollY = 0;
        afterFresh(); await homePage(); await wait(); return [V.q, V.bin, window.scrollY]; };
      """
    got = run_async(NAMES + ["pageFresh", "restoreScroll", "afterFresh"], """
      const p = '/api/cards', js = '/static/app.js'; let reloads = 0; location.reload = () => reloads++;
      tags[p] = '"1"'; data[p] = {n: 3}; tags[js] = '"a"'; const first = await load(); const [tick] = every[0];
      V.q = 'mew'; V.bin = '9'; window.scrollY = 640; tags[js] = '"b"'; tick(); await wait();
      return [first, reloads, await load(), await load()];""", stubs)      # 最後一次：自己重開的，不再放回來
    assert got == [["", None, 0], 1, ["mew", "9", 640], ["", None, 0]]
    assert JS.index("\nafterFresh();\nroute();") > 0                    # 第一次畫以前就放回來


@needs_node
def test_a_word_left_in_the_search_box_does_not_stop_the_collection():
    # 第 30 輪：第 28 輪的搜尋框（打的字記在 V.q，重畫照樣在）留著字時，以前連下拉都不更新；游標還在裡面的時候先不動
    got = page("""
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {n: 3}; await homePage();
      const box = {tagName: 'INPUT', value: '66', defaultValue: ''}; fields = [box]; document.activeElement = box;
      tags[p] = '"2"'; data[p] = {n: 4}; await sync(); const typing = draws.length;
      document.activeElement = null; await sync(); return [typing, draws];""")
    assert got == [1, [3, 4]]


@needs_node
def test_api_stops_by_the_callers_signal_or_after_15_seconds():
    # 第 25 輪和第 27 輪合起來：叫的人有帶 signal 就照它的，沒帶就是 15 秒；改東西的兩個都沒有
    got = page("""
      const seen = []; const old = AbortSignal.timeout; AbortSignal.timeout = (ms) => { seen.push(ms); return old.call(AbortSignal, ms); };
      const mine = new AbortController(); stuck = ['/a']; const a = api('/a', undefined, mine.signal).catch((e) => e.error); mine.abort(); const told = await a;
      stuck = []; await api('/b'); await api('/c', {}); AbortSignal.timeout = old; return [told, seen];""")
    assert got == ["連不上 Mac", [15000]]


def test_the_block_is_one_piece_at_the_end():
    block = JS[JS.index("// ---------------------------------------------------------------- 第 25 輪"):]
    assert JS.rstrip().endswith("SYNC_MS);") and len(block.splitlines()) < 80
