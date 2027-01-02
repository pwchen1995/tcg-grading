"""第 27 輪（網頁）：看細節時不會卡死。看過的卡的影片畫面放掉；Mac 一直沒有回答時走得掉、15 秒後會說連不上。全部用編的資料。
執行：python -m pytest -q tests/test_r27.py"""
from test_r17 import API
from test_r20_web import MOVED, PAGE
from test_web import PACK_NAMES, PACK_STUBS, fn, needs_node, run_async

# 每一張解開的圖：記下還有幾張沒有關掉。gate：圖先不給，等叫它才給（還在載的時候換去看別張）
FRAMES = PACK_STUBS.replace("const window = {}", "const window = {createImageBitmap: 1}") \
    .replace("if (url !== 'manifest.json') return {ok: true, status: 200};",
             "if (url !== 'manifest.json') { await gate; return {ok: true, status: 200, blob: async () => 0}; }") + """
let open = 0, gate = null;
const createImageBitmap = async () => { let shut = false; open++; return {close() { if (shut) throw 'twice'; shut = true; open--; }}; };
const recomputed = () => {}, settle = () => new Promise((ok) => setTimeout(ok, 10));
const scan = (id, seconds) => ({id, seconds: seconds || 1, faces: {front: {sweep: {ok: true}}, back: {sweep: {ok: true}}}});
const look = async (r) => { location.hash = '#/card/c001/d/photo/' + r.id; S.r = r; S.detail = {sid: r.id}; PLAN = ['ok']; const two = [loadPack(r, 'front'), loadPack(r, 'back')]; await settle(); return two; };
"""


@needs_node
def test_only_the_scan_on_screen_keeps_its_video_frames():
    got = run_async(PACK_NAMES, """
      const counts = [];
      for (const id of ['a', 'b', 'c', 'd']) { await look(scan(id)); counts.push(open); }
      const same = await look(scan('d')); counts.push(open);                     // 同一次再打開：不重新載
      await look(scan('d', 2)); counts.push(open);                               // 重新計算過：舊的那一份也放掉
      const back = await look(scan('a'));                                        // 回頭看第一張：重新載，照樣完整
      return [counts, Object.keys(PACKS).sort(), back.map((p) => [p.loaded, p.imgs.length, p.err]), packLoaded(scan('a'), 'front'), packFailed(scan('a'), 'front'), same[0].imgs.length];""", FRAMES)
    assert got == [[4, 4, 4, 4, 4, 4], ["a|1|back", "a|1|front"], [[2, 2, None], [2, 2, None]], True, False, 0]


@needs_node
def test_frames_that_arrive_after_you_left_are_dropped_and_never_read_as_failed():
    got = run_async(PACK_NAMES, """
      let go; gate = new Promise((ok) => { go = ok; });
      const told = [], [a] = await look(scan('a')); a.subs.add((p) => told.push(p.loaded));
      const [b] = await look(scan('b')); go(); await settle();
      return [open, a.imgs.length, a.done, told, b.loaded, packFailed(scan('a'), 'front')];""", FRAMES)
    assert got == [4, 0, True, [], 2, False]


@needs_node
def test_an_old_wait_for_frames_does_not_throw_away_the_new_ones():
    # A 的影片畫面還在做（202），換去看 B 又回到 A：第一次那個還在等的醒來時不能把現在這一份丟掉
    got = run_async(PACK_NAMES, """
      const a = scan('a'); location.hash = '#/card/c001/d/photo/a'; S.detail = {sid: 'a'}; PLAN = [202, 202, 202, 202, 'ok'];
      const first = loadPack(a, 'front'); loadPack(scan('b'), 'front'); const now = loadPack(a, 'front');
      await first.ready; await settle(); await settle(); return [first !== now, PACKS['a|1|front'] === now, now.loaded, first.loaded];""", FRAMES)
    assert got == [True, True, 2, 0]


# Mac 接了電話不說話：fetch 一直不回來，只有 signal 停得了它。時間縮短一千倍
SILENT = PAGE.replace("const fetch = async", "const answer = async") + """
const waits = []; let silent = null;
AbortSignal.timeout = (ms) => { waits.push(ms); const c = new AbortController(); setTimeout(() => c.abort(), ms / 1000); return c.signal; };
const never = (signal) => new Promise((ok, no) => signal && signal.addEventListener('abort', () => no(new Error('aborted'))));
const fetch = async (path, opt) => { if (silent === 'all') return never(opt.signal); const a = await answer(path); return silent === 'body' ? Object.assign(a, {json: () => never(opt.signal)}) : a; };
const within = (p) => Promise.race([p.then((v) => ['ok', v], (e) => [e.error, e.status === undefined]), new Promise((ok) => setTimeout(() => ok('still waiting'), 200))]);
"""


@needs_node
def test_a_mac_that_never_answers_ends_as_not_reachable_after_15_seconds():
    got = run_async(API, """
      const out = []; for (silent of ['all', 'body']) out.push(await within(api('/api/card/c1')));
      const sent = await within(api('/api/scan', {}));                           // 改東西的照舊等：Mac 可能已經在做了
      silent = null; data['/api/cards'] = {cards: []}; return [out, sent, waits, await within(api('/api/cards'))];""", SILENT)
    assert got == [[["連不上 Mac", True]] * 2, "still waiting", [15000, 15000, 15000], ["ok", {"cards": []}]]


@needs_node
def test_the_loading_page_below_the_top_level_has_a_way_back():
    got = run_async(["loadingPage"], """
      return [loadingPage('home'), loadingPage('report', '#/card/c1')].map((p) => [find(p, (n) => n.back).map((n) => n.back), txt(p).includes('讀取中…')]);""",
                    "const topBar = () => h('div', {}, 'top'), dBar = (back, t) => ({back, kids: [t]});\n")
    assert got == [[[], True], [["#/card/c1"], True]]
    assert fn("detailPage").count("loadingPage('report', '#/card/' + id)") == 2 and "loadingPage('report'))" not in fn("detailPage")
    assert "loadingPage('report', '#/')" in fn("cardPage")


@needs_node
def test_a_batch_of_recomputed_scans_is_read_again_once():
    got = run_async(MOVED, """
      const u = (sid, v) => '/api/scan/' + sid + '/img/front_thumb.jpg?v=' + v, ids = ['a', 'b', 'c', 'd'];
      for (const id of ids) { code[u(id, 1)] = 409; data['/api/scan/' + id] = {state: 'done', result: {id, seconds: 2}}; RES[id] = 'old'; }
      await Promise.all(ids.map((id) => recomputed(u(id, 1)))); const first = [drawn.length, said.length, Object.keys(RES)];
      await recomputed(u('c', 1)); await recomputed(u('c', 1));                  // 重讀以後 c 的圖還是舊的：再重讀一次，然後就不再重讀
      return [first, drawn.length];""", PAGE)
    assert got == [[1, 1, []], 2]


def test_a_late_photo_of_a_scan_you_left_does_not_load_its_frames():
    # A 的照片晚到，人已經在看 B：A 不能去載影片畫面，不然 B 的會被放掉、拖光不動
    body = fn("exhibitBox")
    guard, load = body.index("if (!onScan(r.id)) return;"), body.index("pack = loadPack(r, f);")
    assert body.index("img.addEventListener('load'") < guard < load
