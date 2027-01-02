"""第 17 輪：手機留得住、但每次用之前都問過 Mac 的快取（ETag、304）、文字壓縮、頁面不重抓不重畫手上已經有的。"""
import gzip
import http.client
import json
import os
import re

import pytest

import phone_server
from tcg_grader import cards, store
from test_app import call, done, run_scan, server          # noqa: F401  真的算過的一筆（合成的卡背）
from test_stability import http_, new_scan, result, root   # noqa: F401
from test_web import JS, fn, needs_node, run_async

GZ = {"Accept-Encoding": "gzip, deflate"}


def get(where, path, method="GET", body=None, **headers):
    """(狀態, 標頭, 線上的內容)：不解壓、不跟快取。where = 埠或 http://…:埠。"""
    c = http.client.HTTPConnection("127.0.0.1", int(str(where).rsplit(":", 1)[-1]), timeout=120)
    c.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
    r = c.getresponse()
    out = r.status, r.headers, r.read()
    c.close()
    return out


def again(where, path, etag, **headers):
    return get(where, path, If_None_Match=etag, **headers)


# ---------------------------------------------------------------- R1：每一種回答

def picture_paths(sid):
    img = store.ROOT / sid / "img"
    crop = next((store.ROOT / sid / "crop").glob("*.jpg")).name
    return ["/api/scan/%s/img/back_%s.jpg" % (sid, k) for k in ("thumb", "original", "still", "corner_TL")] + [
        "/api/scan/%s/corner/back/tl.jpg" % sid, "/api/scan/%s/crop/%s" % (sid, crop)] if img.is_dir() else []


def test_every_kind_of_reply_is_revalidated_and_unchanged_is_304(server, done):
    sid = done[0]
    pack = store.path(sid) / "relight" / "back"
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "manifest.json").write_text(json.dumps({"usable": True, "frames": [{"file": "00.jpg"}]}))
    (pack / "00.jpg").write_bytes(b"\xff\xd8frame")
    paths = ["/", "/static/app.js", "/static/app.css", "/api/cards", "/api/history", "/api/calibration", "/api/scan/" + sid,
             "/api/scan/%s/previous" % sid, "/api/scan/%s/ai?face=back" % sid,
             "/api/scan/%s/relight/back/manifest.json" % sid, "/api/scan/%s/relight/back/00.jpg" % sid] + picture_paths(sid)
    d = json.loads(get(server, "/api/cards")[2])
    paths += ["/api/card/" + c["id"] for c in d["cards"][:1]]
    for p in paths:
        code, head, body = get(server, p)
        assert code == 200 and body and head["Cache-Control"] == "no-cache" and head["ETag"], p
        assert again(server, p, head["ETag"])[0] == 304, p
        code, h304, empty = again(server, p, 'W/%s, "other"' % head["ETag"])
        assert code == 304 and empty == b"" and h304["ETag"] == head["ETag"] and h304["Cache-Control"] == "no-cache", p
        assert again(server, p, '"other"')[::2] == (200, body), p


def test_only_urls_with_the_mark_of_the_run_are_kept_without_asking(server, done):
    for p in picture_paths(done[0]):
        assert get(server, p + "?v=%s" % store.load(done[0])["seconds"])[1]["Cache-Control"] == "private, max-age=86400"
        assert get(server, p)[1]["Cache-Control"] == "no-cache"
    assert get(server, "/api/scan/%s?v=1" % done[0])[1]["Cache-Control"] == "no-cache"          # 資料永遠要問
    assert get(server, "/static/app.js?v=1")[1]["Cache-Control"] == "no-cache"
    for no in ("?v=undefined", "?v=null", "?v=", "?v"):                # 不是記號：要問
        assert get(server, picture_paths(done[0])[0] + no)[1]["Cache-Control"] == "no-cache", no


def test_replies_that_are_not_kept(server, done):
    for code, head, _ in (get(server, "/api/export.csv"), get(server, "/api/scan/20260101-000000-dead"), get(server, "/nothing"),
                          get(server, "/api/scan", "POST", b"{}"), get(server, "/api/scan/%s/label" % done[0], "POST", b"{}")):
        assert head["Cache-Control"] == "no-store" and head["ETag"] is None, code


def test_a_picture_pack_still_being_made_is_not_kept(server, done, monkeypatch):
    monkeypatch.setattr(phone_server, "_wants_relight", lambda *a: True)
    monkeypatch.setattr(phone_server, "relight_later", lambda sid: None)
    code, head, _ = get(server, "/api/scan/%s/relight/front/manifest.json" % done[0])
    assert code == 202 and head["Cache-Control"] == "no-store"


# ---------------------------------------------------------------- R1：變了就是新的

def test_a_label_shows_on_the_very_next_request(server, done):
    sid = done[0]
    p = "/api/scan/" + sid
    tag = get(server, p, **GZ)[1]["ETag"]
    home = get(server, "/api/history", **GZ)[1]["ETag"]
    cand = done[1]["faces"]["back"]["candidates"]
    if cand:
        assert call(server, p + "/label", {"face": "back", "id": cand[0]["id"], "value": "damage"})[0] == 200
    else:
        assert call(server, p + "/grade", {"psa": 9, "company": "PSA", "cert": ""})[0] == 200
    code, head, body = again(server, p, tag, **GZ)
    assert code == 200 and head["ETag"] != tag
    r = json.loads(gzip.decompress(body))["result"]
    assert not cand or r["labels"]["back"][cand[0]["id"]] == "damage"
    assert again(server, p, head["ETag"], **GZ)[0] == 304
    assert get(server, "/api/history", **GZ)[0] == 200 and home


def test_a_recompute_gives_new_pictures_and_new_urls(server, done):
    sid = done[0]
    paths = picture_paths(sid)
    tags = {p: get(server, p)[1]["ETag"] for p in paths + ["/api/scan/" + sid, "/api/cards"]}
    seconds = lambda: [s["seconds"] for c in cards.overview()["cards"] for s in c["scan_list"] if s["id"] == sid] + [
        t["seconds"] for t in cards.overview()["tray"] if t["id"] == sid]
    was = seconds()
    assert call(server, "/api/scan/%s/start" % sid, b"{}")[0] == 200
    code, head, _ = again(server, "/api/scan/" + sid, tags["/api/scan/" + sid])
    assert code == 200                                              # 正在算：馬上看得到
    import time
    while call(server, "/api/scan/" + sid)[1]["state"] in ("queued", "running"):
        time.sleep(0.2)
    for p, tag in tags.items():
        code, head, body = again(server, p, tag)
        assert code == 200 and head["ETag"] != tag and body, p
    assert was and seconds() != was                                 # 圖的網址後面的記號跟著換
    s = cards.scan_summary(sid)
    assert s["thumb"].endswith("_thumb.jpg?v=%s" % s["seconds"])


def test_a_new_scan_and_a_card_change_show_at_once(http_):
    tags = {p: get(http_, p)[1]["ETag"] for p in ("/api/history", "/api/cards")}
    sid = new_scan()
    store.save(sid, result(sid))
    for p, tag in tags.items():
        code, head, _ = again(http_, p, tag)
        assert code == 200 and head["ETag"] != tag, p
    cid = cards.assign(sid, {"new": True})["id"]
    p = "/api/card/" + cid
    tag = get(http_, p)[1]["ETag"]
    assert again(http_, p, tag)[0] == 304
    assert get(http_, p, "POST", json.dumps({"note": "換過卡套"}).encode())[0] == 200
    code, _, body = again(http_, p, tag)
    assert code == 200 and json.loads(body)["note"] == "換過卡套"


def test_a_file_replaced_with_the_same_size_is_new(http_, tmp_path, monkeypatch):
    sid = new_scan()
    f = store.path(sid) / "img" / "front_thumb.jpg"
    f.parent.mkdir()
    web = tmp_path / "web"
    web.mkdir()
    monkeypatch.setattr(phone_server, "WEB", web)
    for file, p in ((f, "/api/scan/%s/img/front_thumb.jpg" % sid), (web / "app.js", "/static/app.js"), (web / "index.html", "/")):
        file.write_bytes(b"a" * 5000)
        tag = get(http_, p, **GZ)[1]["ETag"]
        assert again(http_, p, tag, **GZ)[0] == 304
        os.replace(_same_size(tmp_path), file)
        code, head, body = again(http_, p, tag, **GZ)
        assert code == 200 and head["ETag"] != tag
        assert (gzip.decompress(body) if head["Content-Encoding"] else body) == b"b" * 5000


def test_a_file_replaced_while_it_is_being_sent_is_asked_for_again(http_, tmp_path, monkeypatch):
    # 讀到一半檔案被換掉：這一次的記號要是舊的那一份的，下一次問才會拿到新的
    monkeypatch.setattr(phone_server, "WEB", tmp_path)
    f = tmp_path / "app.js"
    f.write_bytes(b"a" * 5000)
    real = open

    class Slow:
        def __init__(self, f): self.f = f
        def __enter__(self): return self
        def __exit__(self, *a): self.f.close()
        def fileno(self): return self.f.fileno()
        def read(self):
            body = self.f.read()
            with real(f, "r+b") as g:
                g.write(b"b" * 5000)
            os.utime(f, ns=(1, 1))
            return body
    monkeypatch.setattr(phone_server, "open", lambda p, m: Slow(real(p, m)), raising=False)
    _, head, body = get(http_, "/static/app.js")
    monkeypatch.undo()
    monkeypatch.setattr(phone_server, "WEB", tmp_path)
    assert body == b"a" * 5000 and again(http_, "/static/app.js", head["ETag"])[::2] == (200, b"b" * 5000)


def test_the_history_carries_the_mark_of_the_run(http_):
    sid = new_scan()
    store.save(sid, dict(result(sid), seconds=12.5))
    assert [s["seconds"] for s in json.loads(get(http_, "/api/history")[2])["scans"] if s["id"] == sid] == [12.5]


def _same_size(folder):
    f = folder / "new"
    f.write_bytes(b"b" * 5000)
    return f


# ---------------------------------------------------------------- R2：壓縮

def test_text_is_compressed_only_when_accepted(server, done):
    for p in ("/static/app.js", "/static/app.css", "/", "/api/scan/" + done[0]):
        _, plain, raw = get(server, p)
        _, head, body = get(server, p, **GZ)
        assert plain["Content-Encoding"] is None and head["Content-Encoding"] == "gzip" and gzip.decompress(body) == raw, p
        assert int(head["Content-Length"]) == len(body) < len(raw) * 0.6 and head["Vary"] == plain["Vary"] == "Accept-Encoding"
        assert head["ETag"] != plain["ETag"]
        assert again(server, p, head["ETag"], **GZ)[0] == 304 and again(server, p, plain["ETag"], **GZ)[0] == 200 == again(server, p, head["ETag"])[0]
        for no in ("identity", "gzip;q=0", "gzip; q=0.0, br", "br"):
            assert get(server, p, Accept_Encoding=no)[1]["Content-Encoding"] is None, no
        assert get(server, p, Accept_Encoding="br;q=1.0, gzip;q=0.8")[1]["Content-Encoding"] == "gzip"


def test_small_text_and_pictures_and_ranges_are_not_compressed(server, done):
    small = get(server, "/api/scan/20260101-000000-dead", **GZ)
    assert small[0] == 404 and small[1]["Content-Encoding"] is None and json.loads(small[2])["error"]
    for p in picture_paths(done[0]):
        assert get(server, p, **GZ)[1]["Content-Encoding"] is None
    code, head, body = get(server, "/static/app.js", Range="bytes=0-99", **GZ)          # 這台伺服器不切段（也沒有送影片的網址）：照舊整份、不壓縮
    assert code == 200 and head["Content-Encoding"] is None and body == (phone_server.WEB / "app.js").read_bytes()


def test_a_big_answer_to_a_post_is_compressed_but_not_kept(server, done):
    code, head, body = get(server, "/api/scan/%s/grade" % done[0], "POST", b'{"psa": 8}', **GZ)
    assert code == 200 and head["Content-Encoding"] == "gzip" and head["Cache-Control"] == "no-store" and json.loads(gzip.decompress(body))


# ---------------------------------------------------------------- R3：頁面

PAGE = """
let app = {kids: [], get firstChild() { return this.kids[0]; }}, calls = [], draws = [], scrolls = [], tags = {}, data = {};
const window = {scrollY: 0, scrollTo(x, y) { this.scrollY = y; scrolls.push(y); }}, location = {hash: '#/'};
const here = () => location.hash.replace(/^#\\/?/, ''), nativeReady = () => {}, pageFresh = () => {}, restoreScroll = () => scrolls.push('restore'), errBox = (e) => e.error;
const put = (el, ...k) => { el.kids = k.flat(3).filter((x) => x != null && x !== false); };
const loadingPage = () => 'loading', failPage = (e) => 'fail', dBar = () => null, hideDrawer = () => {}, cardSub = () => {};
const V = {}, S = {detail: null}, later = [], clearTimeout = () => {};
let gate = null, down = false, timer = null;
const setTimeout = (f, ms) => { if (ms < 1000) return globalThis.setTimeout(f, ms); later.push(f); return later.length; };
const fetch = async (path, opt) => { calls.push((opt.method || 'GET') + ' ' + path); if (down) throw 'net'; if (gate) await gate;
  return {ok: true, status: 200, headers: {get: () => tags[path] || null}, arrayBuffer: async () => 0, json: async () => JSON.parse(JSON.stringify(data[path] || {}))}; };
"""
API = ["VER", "ver", "noteVer", "SEEN", "COL", "api"]


@needs_node
def test_api_gives_back_the_same_object_only_while_the_mac_says_unchanged():
    got = run_async(API, """
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {cards: [{scan_list: [{id: 'a', seconds: 4.5}]}], tray: [{id: 'b', seconds: 2}]};
      const a = await api(p), b = await api(p);
      const v1 = [ver('a'), ver('b'), ver('zz')];
      tags[p] = '"2"'; data[p].cards[0].scan_list[0].seconds = 9;
      const c = await api(p);
      delete tags[p];                                            // 舊的伺服器沒有 ETag：每次都是新的
      const d = await api(p), e = await api(p);
      const n = calls.length;
      data['/api/scan/a'] = {result: {id: 'a', seconds: 11}}; await api('/api/scan/a'); const v2 = ver('a');
      data['/api/history'] = {scans: [{id: 'a', seconds: 12}, {id: 'h', seconds: 3}]}; await api('/api/history');
      return [a === b, b === c, v1, d === e, n, v2, ver('a'), ver('h')];""", PAGE)
    assert got == [True, False, ["?v=4.5", "?v=2", ""], False, 5, "?v=11", "?v=12", "?v=3"]


@needs_node
def test_the_collection_is_put_back_and_only_redrawn_when_it_changed():
    got = run_async(API + ["homePage"], """
      const p = '/api/cards'; tags[p] = '"1"'; data[p] = {cards: []};
      await homePage(); const node = app.firstChild, out = [draws.length, calls.length];
      put(app, 'card page'); let open; gate = new Promise((r) => { open = r; });
      const back = homePage(); out.push(app.firstChild === node);        // 還在問的時候：上次的就在畫面上
      open(); gate = null; await back; out.push(app.firstChild === node, draws.length, calls.length);
      put(app, 'card page'); tags[p] = '"2"'; window.scrollY = 700; await homePage();
      out.push(app.firstChild === node, draws.length, window.scrollY);   // 變了：重畫，捲動位置不動
      put(app, 'card page'); await api('/api/card/c1', {note: 'x'});       // 你改了東西：不放回舊的
      let open2; gate = new Promise((r) => { open2 = r; }); const again = homePage(); out.push(app.firstChild); open2(); gate = null; await again;
      return out.concat(app.firstChild !== 'loading');""",
                    PAGE + "const drawHome = (d) => { const n = {n: draws.length}; put(app, n); draws.push(d); COL.node = app.firstChild; COL.drawn = d; };\n")
    assert got == [1, 1, True, True, 1, 2, False, 2, 700, "loading", True]
    assert "COL.node = app.firstChild; COL.drawn = d;" in fn("drawHome")


@needs_node
def test_the_app_can_ask_the_page_to_refresh_in_place():
    hook = re.search(r"^window\.TCGRefresh = .*?^};", JS, re.M | re.S).group(0)
    got = run_async(API + ["homePage"], hook + """
      const p = '/api/cards', wait = () => new Promise((r) => setTimeout(r, 5)); tags[p] = '"1"';
      const early = window.TCGRefresh(); await homePage(); const node = app.firstChild; window.scrollY = 300; scrolls = [];
      const a = window.TCGRefresh(); await wait(); const same = [app.firstChild === node, scrolls.length, draws.length];
      tags[p] = '"2"'; const b = window.TCGRefresh(); await wait(); const changed = [app.firstChild === node, window.scrollY, draws.length];
      location.hash = '#/card/c1'; return [early, a, same, b, changed, window.TCGRefresh(), calls.length];""",
                    PAGE + "const drawHome = (d) => { put(app, {}); draws.push(d); COL.node = app.firstChild; COL.drawn = d; };\n")
    assert got == [False, True, [True, 0, 1], True, [False, 300, 2], False, 3]


@needs_node
def test_a_hiccup_during_a_quiet_refresh_keeps_the_page_and_asks_again():
    hook = re.search(r"^window\.TCGRefresh = .*?^};", JS, re.M | re.S).group(0)
    got = run_async(API + ["homePage"], hook + """
      const p = '/api/cards', wait = () => new Promise((r) => setTimeout(r, 5)), what = () => app.firstChild === node ? 'kept' : app.firstChild; tags[p] = '"1"';
      await homePage(); const node = app.firstChild, out = [];
      down = true; out.push(window.TCGRefresh()); await wait(); out.push(what(), later.length);     // 更新時連不上：畫面留著，等一下再問
      down = false; tags[p] = '"2"'; later[0](); await wait(); out.push(draws.length);              // Mac 回來了：不用再有人請它更新
      const second = app.firstChild;
      down = true; await homePage(); out.push(app.firstChild);                                      // 自己打開這一頁時連不上：照舊是錯誤頁
      down = false; out.push(window.TCGRefresh()); await wait(); out.push(app.firstChild === second, draws.length);   // 沒有變：放回來
      return out;""",
                    PAGE + "const drawHome = (d) => { put(app, {}); draws.push(d); COL.node = app.firstChild; COL.drawn = d; };\n")
    assert got == [True, "kept", 1, 2, "fail", True, True, 2]


@needs_node
def test_a_collection_drawn_from_older_data_is_redrawn():
    # 送評頁讀到新的收藏以後回來：網路上沒變（和送評頁讀到的一樣），可是留著的那一頁是照更早的畫的
    got = run_async(API + ["homePage"], """
      const p = '/api/cards'; tags[p] = '"1"'; await homePage(); tags[p] = '"2"'; COL.home = await api(p); await homePage(); return draws.length;""",
                    PAGE + "const drawHome = (d) => { put(app, {}); draws.push(d); COL.node = app.firstChild; COL.drawn = d; };\n")
    assert got == 2


CARD_STUBS = PAGE.replace("hideDrawer = () => {}, cardSub = () => {}", "drawer = [], hideDrawer = () => drawer.push('shut'), cardSub = (c, s) => { if (s) drawer.push(s + ' ' + c.name); }") + \
    "const drawPreview = (c) => { put(app, 'preview'); draws.push(c.name); }, redrawCard = (c) => draws.push('re ' + c.name);\n"


@needs_node
def test_a_card_just_seen_is_drawn_at_once_and_checked():
    got = run_async(API + ["CARD_RE", "cardPage"], """
      const p = '/api/card/c1', open = async (h) => { location.hash = h; await cardPage('c1', null, null); };
      tags[p] = '"1"'; data[p] = {id: 'c1', name: 'one', scans: []};
      await open('#/card/c1'); await open('#/card/c1'); const same = draws.slice();
      tags[p] = '"2"'; data[p].name = 'two'; await open('#/card/c1'); const changed = draws.slice(same.length);
      tags[p] = '"3"'; data[p].name = 'three'; const wait = cardPage('c1', null, null); location.hash = '#/card/c1/d/marks'; await wait;   // 等的時候點進細節
      return [same, changed, draws.slice(same.length + changed.length), COL.card.name];""", CARD_STUBS)
    assert got == [["one", "one"], ["one", "re two"], ["two"], "three"]


@needs_node
def test_a_drawer_opened_with_the_card_is_redrawn_when_the_card_changed():
    got = run_async(API + ["CARD_RE", "cardPage"], """
      const p = '/api/card/c1', open = async (h, sub) => { location.hash = h; await cardPage('c1', sub, null); };
      tags[p] = '"1"'; data[p] = {id: 'c1', name: 'old', scans: ['a']}; await open('#/card/c1', null);
      await open('#/card/c1/act', 'act'); const same = drawer.splice(0);
      tags[p] = '"2"'; data[p].name = 'new'; await open('#/card/c1/act', 'act'); const changed = drawer.splice(0);
      down = true; await open('#/card/c1/act', 'act');
      return [same, changed, drawer];""", CARD_STUBS)
    assert got == [["act old"], ["act old", "act new"], ["act new", "shut"]]      # 連不上：錯誤頁上面不留抽屜


@needs_node
def test_an_edit_made_while_the_card_is_checked_is_kept():
    got = run_async(API + ["CARD_RE", "cardPage", "reloadCard"], """
      const p = '/api/card/c1'; let open; location.hash = '#/card/c1';
      tags[p] = '"1"'; data[p] = {id: 'c1', name: 'one', scans: []}; await cardPage('c1', null, null);
      tags[p] = '"2"'; data[p].name = 'before the edit'; gate = new Promise((r) => { open = r; });
      const wait = cardPage('c1', null, null); COL.card = {id: 'c1', name: 'mine', scans: []};              // 等的時候你改了名字
      const n = calls.length; open(); gate = new Promise((r) => { open = r; }); await wait;
      const name = COL.card.name; tags[p] = '"3"'; data[p].name = 'mine, saved'; open(); gate = null; await new Promise((r) => setTimeout(r, 5));
      return [name, calls.length - n, COL.card.name, draws];""", CARD_STUBS)
    assert got == ["mine", 1, "mine, saved", ["one", "one", "re mine, saved"]]      # 改以前的那一份沒有畫出來


DETAIL = ["RES", "resultOf", "CARD_RE", "cardPage", "detailPage"]
DETAIL_STUBS = CARD_STUBS + """
const doneOf = (c) => c.scan_list, bestScan = (c) => c.scan_list[0], cand = () => null, askOf = () => null;
const drawDetail = (c, tab, r, err) => { S.detail = {card: c}; put(app, 'detail'); draws.push([c.name, r && r.labels, err && err.error]); };
"""


@needs_node
def test_details_show_a_mark_made_on_another_phone():
    got = run_async(API + DETAIL, """
      const p = '/api/scan/a', q = '/api/card/c1', open = async () => { S.detail = null; location.hash = '#/card/c1/d/marks'; await detailPage('c1', 'marks', null); };
      tags[p] = tags[q] = '"1"'; data[p] = {state: 'done', result: {id: 'a', seconds: 1, labels: 'none'}}; data[q] = {id: 'c1', name: 'three marks', scans: ['a'], scan_list: [{id: 'a', seconds: 1}]};
      await open(); await open(); const n = calls.length;
      tags[p] = tags[q] = '"2"'; data[p].result.labels = 'damage'; data[q].name = 'four marks';          // 沒有重算：seconds 一樣
      await open(); down = true; await open();
      return [draws, n];""", DETAIL_STUBS)
    assert got == [[["three marks", "none", None]] * 2 + [["four marks", "damage", None], ["four marks", None, "連不上 Mac"]], 4]


@needs_node
def test_a_mark_you_made_while_a_result_is_read_is_not_overwritten():
    got = run_async(API + ["RES", "resultOf"], """
      const p = '/api/scan/a'; let open; data[p] = {state: 'done', result: {id: 'a', labels: 'old'}}; await resultOf('a');
      gate = new Promise((r) => { open = r; }); const wait = resultOf('a'); RES.a = {id: 'a', labels: 'mine'}; open(); gate = null; await wait; return RES.a.labels;""", PAGE)
    assert got == "mine"


@needs_node
def test_going_into_the_details_while_the_card_is_checked():
    # 卡片還在問就點進細節：細節畫的是新的卡片；卡片問不到時不能把錯誤頁蓋在細節上面
    got = run_async(API + DETAIL, """
      const p = '/api/scan/a', q = '/api/card/c1'; let open;
      tags[p] = tags[q] = '"1"'; data[p] = {state: 'done', result: {id: 'a', seconds: 1}}; data[q] = {id: 'c1', name: 'old', scans: ['a'], scan_list: [{id: 'a', seconds: 1}]};
      location.hash = '#/card/c1'; await cardPage('c1', null, null);
      tags[q] = '"2"'; data[q].name = 'new'; const wait = cardPage('c1', null, null); location.hash = '#/card/c1/d/marks';
      await Promise.all([wait, detailPage('c1', 'marks', null)]); const seen = draws[draws.length - 1][0];
      S.detail = null; location.hash = '#/card/c1'; down = true; const bad = cardPage('c1', null, null); location.hash = '#/card/c1/d/marks'; put(app, 'detail'); await bad;
      return [seen, app.firstChild];""", DETAIL_STUBS)
    assert got == ["new", "detail"]


def test_a_slow_answer_for_another_scan_is_not_drawn():
    assert "if (!S.detail || V.scan !== x.id) return; drawDetail(" in fn("drawDetail")


@needs_node
def test_a_result_read_before_a_recompute_is_read_again():
    got = run_async(API + ["RES", "resultOf"], """
      const p = '/api/scan/a'; tags[p] = '"1"'; data[p] = {state: 'done', result: {id: 'a', seconds: 1}};
      const one = await resultOf('a'), same = await resultOf('a'), n = calls.length;
      data['/api/card/c1'] = {id: 'c1', scan_list: [{id: 'a', seconds: 2}]}; tags[p] = '"2"'; data[p].result.seconds = 2;    // 別的地方重算過：卡片上的記號換了
      await api('/api/card/c1');
      return [one === same, n, (await resultOf('a')).seconds];""", PAGE)
    assert got == [True, 2, 2]


def test_the_list_for_merging_is_read_only_when_the_log_is_open():
    assert "if (COL.home == null && V.tab === 'log') api('/api/cards')" in fn("logTab")
    assert "if (k === 'log' && COL.home == null) put(panels.log, logTab(COL.card));" in fn("drawDetail")


def test_turning_the_card_over_does_not_ask_again():
    d = fn("drawPreview")
    assert "S.line && S.line.c === c && S.line.scan === V.scan" in d and "if (!same) fillMergeLine(c, mergeLine);" in d
    assert "S.line = null" in fn("api") and "S.line = null" in fn("cardPage")       # 改了東西、重新打開這張卡：再問


def test_pictures_carry_the_mark_of_the_run_and_nothing_is_stored_on_the_phone():
    for name in ("cornerUrl", "stillUrl", "thumbUrl", "origUrl"):
        assert re.search(r"^const %s = .*\.jpg' \+ ver\(sid\);" % name, JS, re.M), name
    assert fn("compareSection").count("'?v=' + r.seconds + '&c=' + encodeURIComponent((cmp.at || '') + (cmp.with || ''))") == 2      # 換一筆比，圖也換
    assert "historyPage().then(() => { if (here() === 'history') restoreScroll(); })" in fn("route")
    assert "'_thumb.jpg'" not in fn("historyPage") and "no-store" not in JS
    assert "serviceWorker" not in JS and "indexedDB" not in JS and "caches." not in JS
