'use strict';
// 手機頁面：掃描（選照片）→ 計算中 → 結果（第一屏是卡片，點記號或結論再看細節）→ 紀錄。
// 設計：out/design/slab（打樣紙＋深色看板＋判定章），加上 out/design/alive（卡片用掃光影片的真實畫面亮起來、導覽、四角特寫、送評前要注意的事）。
// 所有從伺服器來的文字都用文字節點放進頁面，不組 HTML 字串。
// 判定的字（verdict.state / state_text / reasons / note_items / psa_condition / psa_limits）一律用伺服器給的；
// 舊的 result.json 沒有這些欄位時，照以前的方式顯示 headline 和 notes。

const FACE = {front: '正面', back: '背面'};
const SIDE = {left: '左', right: '右', top: '上', bottom: '下'};
const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};
const VIEW = {original: '原圖', deltaE: '色差', tophat: '細節', relief: '浮雕', roughness: '粗糙度', albedo: '去反光', sweep: '掃光'};
const SRC = {photo: '照片', sweep: '掃光影片', 'back-model': '背面模型', reference: '官方圖', TCGdex: '官方圖', compare: '上次掃描看到的', owner: '你補報的'};
const AI_LABEL = {damage: '傷痕', dust_or_fibre: '灰塵或纖維', print: '正常印刷', glare: '反光', unsure: '看不出來'};
const STATE_ICON = {no10: 'cross', check: 'alert', clear: 'check', insufficient: 'question', graded: 'check'};
// 和上一次比：狀態 → [短字, 長字, 圖示]
const CMP = {
  still: ['還在', '還在', 'equal'],
  gone: ['不見了', '不見了', 'check'],
  new: ['新出現', '新出現', 'plus'],
  unseen: ['這次看不到', '這次看不到（不能算消失）', 'eyeoff'],
  new_unsure: ['這次才列出來', '這次才列出來（上次那裡看不清楚，不一定是新的）', 'question'],
};
const K_SIGMA = 2;                            // 置中判定用「量到的值 ± 2 倍誤差」（rules.py 的 k）
const STRONG = 3;                             // 分數 3.0 以上才算明顯的傷痕候選（grade.BLOCK_SCORE）
const W_MM = 63, H_MM = 88, VB_W = 65, VB_H = 90;   // 卡片 63 × 88 mm；圖的四周各多 1 mm
const DRAG_GAIN = 0.25;                       // 調整框線時，線只走手指的 1/4（放大鏡是 4 倍，看起來剛好跟著手指）
const LOUPE = 132, LOUPE_ZOOM = 4;

const app = document.querySelector('#app');
const S = {r: null, face: null, view: 'original', marks: true, sel: null, ex: null, adj: null, rep: null,
  all: {stain: false}, cap: 'PSA', cmp: {}, lightSubs: new Set(), tour: null, introDone: false};
let timer = null;
const picked = {};
const cmpTried = {};                          // 每一筆只自動比一次（失敗了不要每次重畫都再試）
const cmpPicked = {};                         // 這一頁上自己按了「和這一筆比」的（照片不足的那一筆也照樣顯示比對結果）
// 不是照片沒拍到的註記（滿版卡的置中、看過但不能說乾淨的邊和角）：不算進「沒檢查」的數字。後面兩句是第 14 輪以前的伺服器寫的
const notYet = (n) => /看過了，找到的記號會列出來|程式還不會判滿版閃卡的邊和角|置中還沒有確定（|置中程式還不會量/.test(n.text);

// ---------------------------------------------------------------- 小工具

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat(3)) {
    if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

function put(el, ...kids) {
  // 把一堆節點（可以巢狀、可以有 null）放進 el，取代原來的內容
  el.replaceChildren(...kids.flat(3).filter((k) => k != null && k !== false));
}

function svg(tag, attrs, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
}

const VER = {};      // 掃描 id → 這次計算的記號（result.seconds，重算以後會變）：圖的網址都帶它，同一張圖只傳一次、重算以後一定是新的
const ver = (sid) => (VER[sid] == null ? '' : '?v=' + VER[sid]);
function noteVer(j) {
  for (const c of j.cards || [j]) for (const s of c.scan_list || []) VER[s.id] = s.seconds;
  for (const s of j.scans || []) if (s.id) VER[s.id] = s.seconds;   // /api/history 的每一行（卡片的 scans 只是編號，沒有 .id）
  // 手上的卡片有這一次：照卡片的（卡上的記號是照它畫的）。卡片比較舊的話，舊的記號拿不到圖，整頁會重讀（recomputed）
  if (j.result && !((COL.card || {}).scan_list || []).some((s) => s.id === j.result.id)) VER[j.result.id] = j.result.seconds;
}
const SEEN = {};     // GET 的網址 → 上次的 ETag 和內容：伺服器說沒變就給同一份（不重新解析，頁面也看得出不用重畫）
// 第 23b 輪：Mac 換版以後，手機上開著的這一頁還是舊的程式（新欄位不認得，章會畫成「?」）。載入時記下 app.js 的 ETag，
// 每次讀收藏順便問一次（沒變是 304，不下載）；變了而且人在收藏頁，就整頁重新載入。問不到就算了，不擋任何事
let SCRIPT_TAG = null;
function pageFresh() {
  fetch('/static/app.js', SCRIPT_TAG ? {headers: {'If-None-Match': SCRIPT_TAG}} : {}).then((res) => {
    const tag = res.headers.get('ETag');
    if (!SCRIPT_TAG) SCRIPT_TAG = tag;
    else if (res.status === 200 && tag && tag !== SCRIPT_TAG && here() === '') {
      try { sessionStorage.setItem('tcg.fresh', JSON.stringify({q: V.q, bin: V.bin, y: window.scrollY})); } catch (e) { /* 記不住就從頭開始 */ }   // 第 30 輪：找卡的字、篩選、捲到哪，載好以後放回來（afterFresh）
      location.reload();
    }
  }).catch(() => {});
}
pageFresh();

async function api(path, body, signal) {
  if (body !== undefined) COL.node = S.line = null;               // 你改了東西：留著的收藏那一頁不能先放回來
  // 第 27 輪：讀東西最多等 15 秒（平常不到 1 秒；叫的人自己帶了 signal 就照它的，第 25 輪）。fetch 自己不會停：連上了卻一直沒有回答，頁面會永遠停在「讀取中…」。
  // 改東西的（POST）不設：Mac 可能已經在做了，說「連不上」會讓人再按一次
  const opt = body === undefined ? {signal: signal || AbortSignal.timeout(15000)} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
  const off = {error: '連不上 Mac', advice: '確認手機和 Mac 在同一個 Wi-Fi，而且 Mac 上的程式還在跑'};
  let res;
  try {
    res = await fetch(path, opt);
  } catch (e) {
    throw off;
  }
  const tag = body === undefined && res.ok ? res.headers.get('ETag') : null, was = tag && SEEN[path];
  if (was && was.tag === tag) { await res.arrayBuffer().catch(() => {}); return was.j; }
  let j = null;
  try { j = await res.json(); } catch (e) { if (opt.signal && opt.signal.aborted) throw off; /* 說到一半停了；別的：不是 JSON */ }
  if (signal && res.ok && !j) throw off;                          // 回答到一半就停了
  // status：伺服器有回答（例如 404 沒有這筆掃描）。連不上的錯誤（上面那個）沒有 status，只有那種才值得自動重試
  if (!res.ok) throw Object.assign(j && j.error ? j : {error: '伺服器回了錯誤（' + res.status + '）', advice: '再試一次'}, {status: res.status});
  if (j) noteVer(j);
  if (j && tag) SEEN[path] = {tag, j};
  return j;
}

const fix = (v, n) => (v == null ? '—' : Number(v).toFixed(n));
const pct = (v) => Math.round(100 * v) + '%';
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
// 細節頁（第三層）的段落分在四個分頁裡：要跳去的那一段在別的分頁，先換到那一頁；在收起來的 <details> 裡，先打開
function goTo(el) {
  if (!el) return;
  const panel = el.closest('[data-tab]');
  if (panel && panel.hidden && S.toTab) S.toTab(panel.getAttribute('data-tab'));
  for (let d = el.closest('details'); d; d = d.parentElement && d.parentElement.closest('details')) d.open = true;
  el.scrollIntoView({behavior: reduced() ? 'auto' : 'smooth', block: 'start'});
}
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id);
const imgUrl = (r, f, v) => '/api/scan/' + r.id + '/img/' + f + '_' + v + '.jpg?v=' + r.seconds;
const packUrl = (r, f, name, v) => '/api/scan/' + r.id + '/relight/' + f + '/' + name + (v ? '?v=' + v : '');
const labelsOf = (r, f) => (r.labels || {})[f] || {};

// 第 20 輪 Q-049：圖載不到，而且 Mac 說是因為這一次重新計算過了（409）：畫面上的記號是舊的，整份重讀，不把舊的記號配上新的圖。
// 同一個記號只重讀一次（MOVED）：讀不到也不會一直重來。背景圖沒有 error 事件，bgOf 另外載一次來看（同一個網址，不會多傳）
const MOVED = new Set();
async function recomputed(url) {
  const m = /^\/api\/scan\/([^/]+)\/.*[?&]v=([^&]+)/.exec(url || ''), key = m && m[1] + '|' + m[2];
  const page = () => here().split('/').slice(0, 2).join('/'), at = page();
  if (!m || MOVED.has(key) || at.startsWith('new')) return;       // 正在上傳的那一頁不重畫
  MOVED.add(key);
  const turn = recomputed.n;                                      // 第 27 輪：整份重讀過幾次。一批重算以後，清單上每一張舊的圖都會來這裡（以前連續整份重讀 43 次）
  const code = await fetch(url).then((res) => res.status, () => 0);
  if (code !== 409 || page() !== at) { MOVED.delete(key); return; }   // 別的原因（沒有這張圖、連不上），或已經換頁了
  const sid = m[1], d = S.detail;
  let st;
  try { st = await api('/api/scan/' + sid); } catch (e) { toast('這一次掃描重新計算過了，新的結果讀不到。等一下重新整理這一頁'); return; }
  if (page() !== at) return;
  delete RES[sid];
  if (recomputed.n !== turn) { MOVED.delete(key); return; }       // 等的時候別的圖已經重讀過，整份都換新了。還是舊的話，新畫的那一張會自己再來
  recomputed.n = (turn || 0) + 1;
  COL.card = COL.home = COL.node = S.line = null;
  document.querySelector('#modal').hidden = true;
  if (d && d.sid === sid && st.state !== 'done') replaceTo('#/scan/' + sid);   // 還在算、沒算完：看進度，算好會自己換成新的結果
  else {
    const y = window.scrollY;
    if (d && d.sid) setHashQuiet('#/card/' + d.card.id + '/d/' + V.tab + '/' + d.sid);   // 重讀以後還是看同一次
    SCROLL[location.hash] = y; NAV.dir = 'back';                  // 畫好以後捲回原來的地方（restoreScroll）
    route();
  }
  toast(st.state === 'done' ? '這一次掃描重新計算過了，已經換成新的結果' : st.state === 'queued' || st.state === 'running' ? '這一次掃描正在重新計算，' + (here().startsWith('scan/') ? '算好會換成新的結果' : '圖先看不到，算好以後再打開這一頁') : '這一次掃描重新計算過，但沒有算完');
}
document.addEventListener('error', (e) => { if (e.target && e.target.tagName === 'IMG') recomputed(e.target.getAttribute('src')); }, true);   // 圖的 error 不會往上傳：用 capture 接
const loadImg = (url, onload) => { const im = new Image(); im.onload = () => onload && onload(im); im.onerror = () => recomputed(url); im.src = url; };
const bgOf = (url) => { loadImg(url); return 'background-image:url("' + url + '")'; };

function findCand(r, id, face) {
  // 原因裡的 id 可能沒有寫是哪一面（face = null）：兩面都找
  for (const f of face ? [face, 'front', 'back'] : ['front', 'back']) {
    const c = cand(r, f, id);
    if (c) return {face: f, id};
  }
  return null;
}

// 證書號碼只露末四碼（「證書 ⋯1234」），點一下才顯示整個號碼：截圖分享出去不會把整個號碼帶出去。
// 伺服器的句子（例如「評級盒標籤上讀到：PSA GEM MT 10，證書 xxxxxxxxx」）經過 numText 都會換掉
const CERT_RE = /(證書(?:號碼|編號)?\s*[:：]?\s*)([A-Za-z0-9-]{5,20})/;
function certMask(cert) {
  const full = String(cert), short = '⋯' + full.slice(-4);
  const b = h('button', {type: 'button', class: 'cert-mask num', 'aria-label': '證書號碼末四碼 ' + full.slice(-4) + '，點一下顯示完整號碼', 'aria-pressed': 'false'}, short);
  b.addEventListener('click', (e) => {
    e.preventDefault(); e.stopPropagation();                  // 首頁的卡片整張是連結：點號碼不要換頁
    const open = b.getAttribute('aria-pressed') !== 'true';
    b.textContent = open ? full : short;
    b.setAttribute('aria-pressed', String(open));
  });
  return b;
}

// 不換字型、只換掉證書號碼（原本直接放字串的地方用）
function certText(text) {
  const t = String(text), m = CERT_RE.exec(t);
  if (!m) return t;
  const cut = m.index + m[1].length, rest = t.slice(cut + m[2].length);
  return [t.slice(0, cut), certMask(m[2])].concat(rest ? certText(rest) : []);
}

// 把一段文字裡的數字和英文（PSA 10、56.7 / 43.3、12-18 21:15）包成 .num，用數字字型排。只產生文字節點（證書號碼換成 certMask）。
function numText(text) {
  const m = CERT_RE.exec(String(text));
  if (m) {
    const t = String(text), cut = m.index + m[1].length;
    return [...numText(t.slice(0, cut)), certMask(m[2]), ...(cut + m[2].length < t.length ? numText(t.slice(cut + m[2].length)) : [])];
  }
  return String(text).split(/(\d+(?:[-:]\d+)+|[A-Za-z]+ ?\d+(?:\.\d+)?|\d+(?:\.\d+)?(?: ?\/ ?\d+(?:\.\d+)?)?)/)
    .map((s, i) => (i % 2 ? h('span', {class: 'num'}, s) : s)).filter((s) => s !== '');
}

// 自己畫的線條圖示（24 格）。只放固定的路徑，不放資料。
const ICON = {
  check: 'M5 12.5l4.5 4.5L19 7.5',
  cross: 'M6.5 6.5l11 11M17.5 6.5l-11 11',
  question: 'M9 9.3a3 3 0 1 1 4.7 2.4c-1 .7-1.7 1.3-1.7 2.5M12 17.5v.5',
  alert: 'M12 5.5V14M12 18v.4',
  drop: 'M12 4c3 4 5 6.6 5 9.3a5 5 0 0 1-10 0C7 10.6 9 8 12 4z',
  chev: 'M9 5l7 7-7 7',
  left: 'M15 5l-7 7 7 7',
  right: 'M9 5l7 7-7 7',
  back: 'M15 5l-7 7 7 7',
  down: 'M6 9l6 6 6-6',
  close: 'M6 6l12 12M18 6L6 18',
  target: 'M12 2.5v4M12 17.5v4M2.5 12h4M17.5 12h4M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7z',
  camera: 'M4 8h3.2l1.4-2h6.8l1.4 2H20v11H4zM12 10.6a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
  download: 'M12 4v11M7.5 11l4.5 4.5 4.5-4.5M5 19.5h14',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  equal: 'M6 9.5h12M6 14.5h12',
  eye: 'M2.5 12S6 6 12 6s9.5 6 9.5 6-3.5 6-9.5 6S2.5 12 2.5 12zM12 9.3a2.7 2.7 0 1 0 0 5.4 2.7 2.7 0 0 0 0-5.4z',
  eyeoff: 'M4 4l16 16M9.6 6.3A8.6 8.6 0 0 1 12 6c5 0 8.5 6 8.5 6a14 14 0 0 1-2.6 3.2M6.2 8.2A14.5 14.5 0 0 0 3.5 12s3.5 6 8.5 6c.9 0 1.7-.2 2.5-.4',
  spark: 'M12 3.5l1.9 5 5.1 1.9-5.1 1.9-1.9 5-1.9-5L5 10.4l5.1-1.9z',
  more: 'M6 12h.01M12 12h.01M18 12h.01',
  trash: 'M5 7h14M10 7V4.5h4V7M7 7l1 12.5h8L17 7',
  refresh: 'M19 12a7 7 0 1 1-2.2-5.1M19 4.5V8h-3.5',
  fit: 'M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5',
  frame: 'M5 3v18M19 3v18M3 5h18M3 19h18',
  info: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 11v5.5M12 7.6v.3',
  reg: 'M12 2v20M2 12h20M12 6.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11z',
  undo: 'M9 7L4.5 11.5 9 16M5 11.5h9a5 5 0 0 1 0 10h-2',
  play: 'M8 5.5v13l10.5-6.5z',
  pause: 'M9 5.5v13M15 5.5v13',
  half: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 3.5v17',
  ban: 'M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM6 6l12 12',
};
function icon(name, cls) {
  const s = svg('svg', {viewBox: '0 0 24 24', class: 'ico' + (cls ? ' ' + cls : ''), 'aria-hidden': 'true'});
  s.append(svg('path', {d: ICON[name]}));
  return s;
}

// 每一種意思都有自己的形狀，不只靠顏色：■ 傷痕　□ 很弱的傷痕　○ 污漬　◇ 分不出來　▨ 沒檢查　✓ 沒問題
function glyph(kind) {
  const s = svg('svg', {viewBox: '0 0 14 14', class: 'gly g-' + kind, 'aria-hidden': 'true'});
  if (kind === 'dmg') s.append(svg('rect', {x: 2, y: 2, width: 10, height: 10, class: 'fill'}));
  else if (kind === 'weak') s.append(svg('rect', {x: 2.6, y: 2.6, width: 8.8, height: 8.8}));
  else if (kind === 'stain') s.append(svg('circle', {cx: 7, cy: 7, r: 4.6, 'stroke-dasharray': '2.4 1.6'}));
  else if (kind === 'unsure') s.append(svg('path', {d: 'M7 1.6L12.4 7 7 12.4 1.6 7z'}));
  else if (kind === 'unk') { s.append(svg('rect', {x: 2, y: 2, width: 10, height: 10})); s.append(svg('path', {d: 'M2.5 8.5l6-6M5.5 11.5l6-6'})); }
  else if (kind === 'ok') s.append(svg('path', {d: 'M2.5 7.5l3 3 6-6.5'}));
  else if (kind === 'seen') s.append(svg('path', {d: 'M2 7h10'}));
  else if (kind === 'ref') s.append(svg('circle', {cx: 7, cy: 7, r: 4.4, 'stroke-dasharray': '1.2 1.8'}));
  else if (kind === 'slab') { s.append(svg('rect', {x: 2.5, y: 1.5, width: 9, height: 11})); s.append(svg('rect', {x: 2.5, y: 1.5, width: 9, height: 3, class: 'fill'})); }
  else if (kind === 'print') { s.append(svg('circle', {cx: 7, cy: 7, r: 4.8})); s.append(svg('circle', {cx: 7, cy: 7, r: 1.7, class: 'fill'})); }   // ◉ 印刷瑕疵（出廠就有）
  else if (kind === 'faint') s.append(svg('path', {d: 'M2 6Q7 10.6 12 6M4.3 8.2L3 10M7 9.3v2.2M9.7 8.2L11 10'}));   // 第 12 輪 R12-2：閉著的眼睛＝你看不出來、沒有確認（不是勾、不是綠色）
  return s;
}
// 人標的（伺服器 scan.LABEL_VALUES）：是傷、不是、印刷瑕疵（第 7c 輪）、看不出來（第 10 輪 K-001）。「你標了…」每一種都有自己的字
const LAB_WORD = {damage: '是傷', not: '不是傷', print: '印刷瑕疵（出廠就有）', faint: '看不出來'};
// 第 10 輪 K-001：「看不出來」＝掃光量到一點凸起或凹下，你肉眼看不出來（不是「不是」：不是說那裡沒東西）。伺服器認得才放這個按鈕：
// 一次掃描看判定有沒有 dent_scope_text 這一欄（第 10 輪的判定一定有，null 也算）或 features 有沒有 *_n_label_faint，卡片看 merged.faint_sites 在不在。舊的伺服器會回 400
// 修復輪 R2-4：還沒重算過的舊判定兩個都沒有：伺服器另外帶 label_values（收哪幾種標記）
const faintOk = (r) => 'dent_scope_text' in ((r || {}).verdict || {}) || Object.keys((r || {}).features || {}).some((k) => /_n_label_faint$/.test(k))
  || ((r || {}).label_values || []).includes('faint');
const PRINT_WORD = '印刷瑕疵（出廠就有）';
// 第 10 輪 K-001：「看不出來」的說明（抽屜裡按鈕上面那一行）和按了以後那一句
// 修復輪 R2-3：「不是」能按的地方都能按，有的只有照片看到（角的磨白、切邊的缺口）：這兩句不說成掃光量到的
const FAINT_HELP = '看不出來：程式在這裡量到一點東西，你看過了、肉眼看不出來。不算傷，紀錄留著；看得到的按「是傷」。';
const FAINT_NOTE = '你按了「看不出來」：程式在這裡量到一點東西，你肉眼看不出來。不算傷，紀錄留著；再按一次「看不出來」就取消。';
// 第 12 輪 R12-1：照片上量得很清楚的（伺服器 verdict.sure_alone、site.sure_alone）：「看不出來」只記下來，照樣算。按了以後那一句用伺服器的（verdict.faint_kept 的 text）
const FAINT_HELP_SURE = '看不出來：只記下你肉眼看不出來。這一處照片上量得很清楚，按了也照樣算進去，和沒按一樣。';
const FAINT_UNDO = '再按一次「看不出來」就取消。';
// 抽屜裡第三個選擇的那一行：給第一次看到的人，不用術語
const PRINT_HELP = '印刷瑕疵：印的時候多出來或漏掉的小點，平平的、表面一樣亮。邊或角磨到變白、起毛是磨損，按「是傷」。';
// 「印刷瑕疵」這個選擇只給邊和卡面上的記號（第 7c 輪審查）：角磨白、角的缺口是磨損，壓痕不是墨，按了會把真的傷拿掉。
// 角、壓痕不放第三個按鈕；已經標了印刷瑕疵的照樣放（呼叫的地方另外判），才取消得掉
// 第 7d 輪：伺服器給了 printable（和它收不收「印刷瑕疵」同一條規則）就照它；舊的結果沒有就照上面的規則
const printable = (x) => !!x && (typeof x.printable === 'boolean' ? x.printable : x.zone !== 'corner' && !/dent|pressure/.test(x.kind || ''));
// 程式沒判的角（第 7d 輪，伺服器的 verdict.corner_asks）：你看放大圖自己判「有白邊」或「沒有」。舊的伺服器沒有 corner_asks：這些都不出現
const ASK_WORD = {damage: '有白邊（是傷）', not: '沒有'};
const OWN_WORD = {damage: '你說有白邊', not: '你說沒有'};
const ASK_TIP = '點開看放大圖，自己判有沒有白邊';
const ASK_LOOK = '看角最尖的那一點：磨到的角會發白、起毛或變圓；尖尖的、顏色和旁邊一樣，就是沒有。';
// 被反光擋住的角，有掃光影片（第 7d 輪審查）：放大圖也被反光蓋著，先到影片畫面裡找沒有反光的那一格
const ASK_GLARE_LOOK = '先在影片畫面裡找沒有反光的那一格再判。' + ASK_LOOK;
const askGlare = (r, f, a) => !!a && a.why === 'glare' && !!r && hasVideo(r, f) && !packFailed(r, f);
const askOf = (r, f, k) => ((((r || {}).verdict || {}).corner_asks) || []).find((a) => a.face === f && a.where === k) || null;
const cornerUrl = (sid, f, k) => '/api/scan/' + sid + '/corner/' + f + '/' + k.toLowerCase() + '.jpg' + ver(sid);   // 卡片頁的四角近拍：只有卡片，卡外最多 0.5 mm
// lab = 人標的（labels）：按了「是傷」的就照傷痕畫，和判定的算法一樣（grade：是傷的一定算）
// 隔著評級盒看到的（class slab_ref）：只供參考，不管人怎麼標都不算傷（grade._decisive），畫成自己的灰色記號
const SLAB_REF_TEXT = '隔著評級盒看到的，可能是塑膠上的灰塵、刮痕或反光，只供參考';
const SLAB_CORNER_TEXT = '隔著盒子，只供參考（看到的白可能是塑膠上的灰塵、刮痕或反光，不算磨白）';
// 第 7f 輪：掃光分不出來的記號（候選的 relief_check.verdict = doubt、沒列出來的 quality.rejected）。repair2：句子由伺服器給（規則在 grade.card_merge，
// 句子 grade.DOUBT_WHY、DOUBT_MERGE 在它旁邊）：候選的 doubt_text、doubt_merge_text，掃光那一面的 quality.unlisted_text。沒有這幾個欄位的舊結果不寫。
// 你標過的、反光的不用整張卡的規則（grade._doubt_sightings），抽屜裡只寫原因、不寫整張卡那一句
// repair2：掃光看到的形狀（不是顏色）的「分不出來」（伺服器標 relief）不是污漬：不叫人清潔。
// 第 10 輪 K-001：不叫人另外找光源照（卡主照了也看不出來）：說量到什麼、可能淡到看不出來、按哪一個。舊的伺服器沒有「看不出來」：看不出來就先留著
const RELIEF_TODO = '掃光量到那裡有一點凸起或凹下，可能淡到肉眼看不出來：看得到凹下去就按「是傷」；看過了、看不出來就按「看不出來」。';
const RELIEF_TODO_OLD = '掃光量到那裡有一點凸起或凹下，可能淡到肉眼看不出來：看得到凹下去就按「是傷」，看不出來就先留著。';
const reliefTodo = (r) => (faintOk(r) ? RELIEF_TODO : RELIEF_TODO_OLD);
const stainAdvice = (r, items) => {
  const rel = items.map((s) => !!((((r.faces || {})[s.face] || {}).candidates || []).find((c) => c.id === s.id) || {}).relief);
  return !rel.some(Boolean) ? '這些不算傷痕：清潔後重拍，還在的才當成傷。' : rel.every(Boolean) ? '這些不算傷痕：' + reliefTodo(r)
    : '這些不算傷痕：污漬清潔後重拍，還在的才當成傷；' + reliefTodo(r);
};
// 第 13 輪 R13-1、R13-4：照片上清楚、可是有理由懷疑不是傷的（grade.undecided）：掃光說可能是切邊的反光（glint）、滿版卡的白點可能是印刷（art）。
// 分數再高也畫成空心的「疑似」，不用確定的樣子；你按了「是傷」就照傷畫。舊的伺服器沒有這兩欄：照舊
const UNDEC_WORD = {glint: '可能是反光', art: '可能是印刷'};
const undecOf = (c, lab) => (lab === 'damage' || c.class !== 'damage' ? null : c.art_unknown ? 'art' : (c.glint_check || {}).flagged ? 'glint' : null);
// 第 13 輪 R13-2：掃光看到的卡邊影子（relief_check.shade）：不是傷、不是污漬，那一段的壓痕當成沒有檢查
const isShade = (c) => c.class !== 'slab_ref' && !!(c.relief_check || {}).shade;
const SHADE_RE = /影子或反光|分不出是影子還是壓痕|判不了壓痕|不是閃膜的只有/;   // 第 13b 輪 Q-032：閃膜上判不了壓痕也一樣，不是「拖光自己看」補得到的反光
const candGlyph = (c, lab) => (c.class === 'slab_ref' ? 'ref' : lab === 'damage' ? 'dmg' : lab === 'print' ? 'print' : isShade(c) ? 'unk' : c.class === 'damage' ? (c.score >= STRONG && !undecOf(c, lab) ? 'dmg' : 'weak') : (c.class === 'stain' ? 'stain' : 'unsure'));
const candWord = (c, lab) => (c.class === 'slab_ref' ? '隔著盒子看到的（只供參考）' : lab === 'damage' ? (c.reported ? '你補報的' : '你標了是傷') : lab === 'print' ? '你標了印刷瑕疵' : isShade(c) ? '壓痕沒有檢查' : undecOf(c, lab) ? UNDEC_WORD[undecOf(c, lab)] : c.class === 'damage' ? (c.score >= STRONG ? '疑似傷痕' : '疑似傷痕（弱）') : (c.class === 'stain' ? '疑似污漬' : '分不出來'));
// 確定的證據（verdict.decisive，和標題同一個來源）：照片上清楚的角磨白寫「磨白」，其他的寫「疑似」
const isSure = (r, f, id) => (((r || {}).verdict || {}).decisive || []).some((x) => x.face === f && x.id === id);
// 確定的證據是切邊上的小缺口（why nick）：寫「小缺口」，連同灰塵那一句（和標題一樣），不寫「磨白」
const isNick = (r, f, id) => (((r || {}).verdict || {}).decisive || []).some((x) => x.face === f && x.id === id && x.why === 'nick');
const NICK_HEDGE = '切邊上的灰塵看起來也一樣，把灰塵吹掉再拍一次就能確定';
// 第 12 輪 R12-1：「看不出來」蓋不過照片上量得很清楚的（伺服器 verdict.faint_kept）：當成沒標。角的磨白、缺口標了印刷瑕疵也當成沒標（grade.label_of）。
// 舊的伺服器沒有 faint_kept：照它的（「看不出來」都不算）
const faintKeptOf = (r, f, id) => ((((r || {}).verdict || {}).faint_kept) || []).find((x) => x && x.face === f && x.id === id) || {};
const faintKept = (r, f, id) => !!faintKeptOf(r, f, id).id;
// 第 13b 輪 Q-035：影子那一類的，你按了「是傷」：照原本量到的種類算（伺服器 verdict.owner_kinds 的 kind_zh、text）。舊的伺服器沒有：照候選自己的
const ownerKind = (r, f, c) => ((((r || {}).verdict || {}).owner_kinds) || []).find((x) => x && x.face === f && x.id === c.id) || {};
const sureAlone = (r, f, id) => ((((r || {}).verdict || {}).sure_alone) || []).some((x) => x.face === f && x.id === id);
const RIM_KINDS = ['whitening', 'edge nick'];
const labOf = (r, f, c) => {
  const l = ((((r || {}).labels || {})[f]) || {})[c.id] || null;
  return (l === 'faint' && faintKept(r, f, c.id)) || (l === 'print' && c.zone === 'corner' && RIM_KINDS.includes(c.kind)) ? null : l;
};
const isStrong = (r, f, c) => !['not', 'print', 'faint'].includes(labOf(r, f, c)) && (labOf(r, f, c) === 'damage' || (c.class === 'damage' && c.score >= STRONG && !undecOf(c, null)));
// PSA 卡況上限的字：新的是 cap_text（"7"、"≤5"），舊一點的 cap 本身就是字串
const capText = (pc) => (pc ? (pc.cap_text != null ? pc.cap_text : (pc.cap != null ? String(pc.cap) : null)) : null);

function tagChip(kind, text) {
  return h('span', {class: 'tchip t-' + kind}, glyph(kind), text);
}

function secHead(no, title, aside) {
  return h('header', {class: 'sec-head'}, h('span', {class: 'sec-no num'}, no), h('h2', {}, title), aside ? h('span', {class: 'sec-aside'}, numText(aside)) : null);
}

function meter(value, label) {
  // value 0–1；沒填滿的那一段是斜線（= 沒檢查到）。label：讀出來的字（第 7f 輪：比例由伺服器那一句講時，不再自己四捨五入出一個數字）
  const m = h('div', {class: 'meter', role: 'img', 'aria-label': label || pct(value)});
  m.append(h('i', {style: 'width:' + Math.round(100 * clamp(value, 0, 1)) + '%'}));
  return m;
}

function level(word) {
  const n = {低: 1, 中: 2, 高: 3}[word] || 0;
  return h('span', {class: 'lvl l' + n, role: 'img', 'aria-label': '可信度' + word}, h('i', {}), h('i', {}), h('i', {}));
}

let toastTimer = null;
function toast(text) {
  const t = document.querySelector('#toast');
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 3200);
}

function errBox(e) {
  return h('div', {class: 'err', role: 'alert'}, icon('alert'), h('div', {}, h('b', {}, e && e.error ? e.error : String(e)), e && e.advice ? h('p', {}, e.advice) : null));
}

// 判定章：四種判定各有自己的外框形狀（不只靠顏色）。上不了＝雙線方框（外框 SVG、內框 CSS）、要先確認＝切角框、看不到阻礙＝圓章、照片不足＝虛線框。
function stamp(state, text, small, subs, mark) {
  // subs：章裡面主字下面的小字（一行一個）。有 subs 時章是直排的（.pred）
  // mark：判定的那一行（例如「上不了 PSA 10」）；✕／！／✓ 的記號放在那一行前面，不放在整個章的中間（會看起來是在講旁邊那一行）。
  // 沒給、或不在 subs 裡：記號跟著主字
  const box = svg('svg', {class: 'stamp-frame', viewBox: '0 0 100 40', preserveAspectRatio: 'none', 'aria-hidden': 'true'});
  if (state === 'no10') box.append(svg('rect', {x: 1.5, y: 1.5, width: 97, height: 37}));      // 內框在 CSS（.st-no10::after），不跟著拉伸
  else if (state === 'check') box.append(svg('path', {d: 'M9 1.5H91L98.5 9V31L91 38.5H9L1.5 31V9z'}));
  else if (state === 'clear') box.append(svg('rect', {x: 1.5, y: 1.5, width: 97, height: 37, rx: 18.5}));
  else box.append(svg('rect', {class: 'dash', x: 1.5, y: 1.5, width: 97, height: 37}));
  const lines = (subs || []).filter(Boolean);
  const ico = h('span', {class: 'stamp-ico'}, icon(STATE_ICON[state] || 'question'));
  if (!lines.length) return h('div', {class: 'stamp st-' + state + (small ? ' small' : '')}, box, ico, h('b', {}, numText(text)));
  const onMain = !mark || !lines.includes(mark);
  return h('div', {class: 'stamp st-' + state + (small ? ' small' : '') + ' pred', role: 'img', 'aria-label': [text].concat(lines).join('・')},
    box, h('span', {class: 'stamp-txt'}, h('b', {class: onMain ? 'vl' : null}, onMain ? ico : null, numText(text)),
      lines.map((t) => (!onMain && t === mark ? h('small', {class: 'vl'}, ico, numText(t)) : h('small', {}, numText(t))))));
}

// 結果頁的章：主角是預測的 PSA 分數（verdict.predicted.text，例如 6–7），判定的字放在下面一行，並寫明「預測，未校正」。
// 預測不出來（low 是 null，例如兩面都糊了、照片不足）：照舊寫判定的字，加一行「推不出分數」，不寫任何數字。
// 章上的範圍（low–high）只來自確定的證據和量到的置中；疑似的另外一行小字（worst_text，例如「疑似的也算進去：最低 7」）。
// 舊的結果沒有 predicted：照舊。
function verdictStamp(vv) {
  if (!vv.state) return null;
  // 已經鑑定過（評級盒標籤上讀到分數）：章換成封好的評級盒，寫標籤上的分數；本程式隔著盒子自己估的放在下面一行小字
  if (vv.state === 'graded' && vv.slab && vv.slab.source === 'label') return sealedStamp(vv.slab);
  // 第 23 輪：伺服器給了一定有的那個分數（verdict.estimate）：大字是它，信心和範圍是小字。沒有（一面沒找到、照片沒過、舊的結果）：照舊
  if (vv.estimate) return stamp(vv.state, 'PSA ' + bestText(vv.estimate), false, [trustOf(vv.estimate), vv.state === 'no10' ? vv.state_text : null, '預測，未校正'], vv.state === 'no10' ? vv.state_text : null);
  const p = vv.predicted;
  if (!p) return stamp(vv.state, vv.state_text);
  // 第 8 輪 Q-002：none_text（例如「背面沒有拍」「正面的左上角沒判到」）說是哪裡沒判，所以推不出分數；舊的伺服器沒有：照舊
  if (p.low == null) return stamp(vv.state, vv.state_text, false, ['推不出分數', p.none_text]);    // 為什麼寫在章下面那幾行，章上不重複
  // worst_text：疑似的也算進去時最低幾分（伺服器只在比章上的範圍低時才給），放在數字下面第一行小字；
  // unsupported_text：滿版卡程式還不會判的邊和角（沒有證據，不算進「最低」），放在它後面，同樣的小字
  // centring_text（第 14 輪）：有一面的置中還沒有確定時的短句。舊的結果沒有：不寫
  // through_slab：評級盒裡、標籤沒讀到分數（verdict.slab.source 是 geometry）：這個分數是隔著盒子估的，不是標籤上的，章上要寫
  const thru = p.through_slab ? '隔著評級盒估的（盒子上的灰塵也可能算成傷）' : null;
  // ceiling：有角沒判到、你也還沒按（第 7e 輪 C-1）：只是上限，章上寫「最多 PSA N」，不寫最低
  const top = p.ceiling ? p.ceiling.corners.length + ' 個角沒判到，不說最低幾分' : null;
  return stamp(vv.state, readText(p), false, [top].concat([p.worst_text, p.centring_text, p.unsupported_text, vv.state_text, thru, p.calibrated ? '預測' : '預測，未校正']), vv.state_text);
}
const bestText = (e) => (e.at_most ? '最多 ' : '') + e.grade;         // 有一面的置中沒量到：分數只是上限
const trustOf = (e) => '信心' + e.confidence + '・範圍 ' + e.range_text;
// 一次掃描的分數有沒有下限：有角沒判到（伺服器的 predicted.ceiling）只是上限。伺服器給了 ceiling 這一欄（結果、紀錄和卡片的摘要都有）就照它；
// 舊的伺服器、舊的紀錄摘要沒有這一欄，才看 text 是不是寫成「最多 N」
const ceilOf = (p) => !!(p && p.low != null && ('ceiling' in p ? p.ceiling : /^最多 /.test(p.text || '')));
// 第 7e 輪 L-5：分數只是上限時，按了「有白邊」「沒有」就讓分數確定的那幾個角（伺服器的 ceiling.corners）。別的沒看清楚的角按了也不改分數
const ceilCorners = (p) => (ceilOf(p) && p.ceiling && p.ceiling.corners) || [];
// 第 8 輪 Q-002c：上限是 10 等於什麼都沒說，不印「最多 10」：當成推不出分數。現在的伺服器不會給；第 8 輪以前存的結果、舊的伺服器才會有
const predOf = (p) => (ceilOf(p) && p.high >= 10 ? Object.assign({}, p, {low: null, high: null, text: '看不出來', ceiling: null}) : p);
// 第 10 輪 Q-019d：壓痕沒有檢查的乾淨卡，伺服器把分數寫成「最多 10」（下限也是 10、ceiling 是 null，不是有角沒判到）：
// 章上寫「最多 PSA 10」、小字寫「最多」，不寫「PSA 最多 10」「預估 最多 10」
const upTo = (t) => /^最多 /.test(String(t == null ? '' : t));
const bareOf = (t) => String(t).replace(/^最多 /, '');
const psaText = (cap, t) => (cap || upTo(t) ? '最多 PSA ' + bareOf(t) : 'PSA ' + t);
const phraseOf = (est) => String(est.phrase || '').replace(/^預估 (?=最多 )/, '');
const readText = (p) => (ceilOf(p) ? '最多 PSA ' + p.high : psaText(false, p.text));

// 標籤上讀到分數的評級盒：分數已經定了，不要求重拍（隔著盒子看不清的地方照實說，但不叫人再拍）
const sealedOf = (r) => !!(r.verdict && r.verdict.slab && r.verdict.slab.source === 'label');
function sealedStamp(sl) {
  const g = sl.grade == null ? '?' : String(sl.grade), who = sl.grader || '評級';
  const word = String(sl.grade_text || '').replace(/\s*\d+(\.\d+)?\s*$/, '');      // GEM MT 10 → GEM MT（分數另外大字寫）
  return h('div', {class: 'sealed', role: 'img', 'aria-label': who + ' ' + g + '，標籤上讀到的。' + (sl.tool_text || '')},
    h('div', {class: 'sealed-case'},
      h('div', {class: 'sealed-lab'}, h('small', {}, who, word ? h('br') : null, word || null), h('b', {class: 'num'}, g)),
      h('span', {class: 'sealed-src'}, '標籤上讀到的')),
    sl.tool_text ? h('small', {class: 'sealed-tool'}, numText(sl.tool_text)) : null);
}

// ---------------------------------------------------------------- 判定（伺服器的新欄位；舊的 result.json 退回 headline／notes）

function verdictOf(r) {
  const v = r.verdict || {};
  const modern = !!v.state;
  return {
    modern,
    state: v.state || null,
    state_text: v.state_text || null,
    headline: v.headline || '',
    reason: v.reason || '',
    reasons: v.reasons || [],
    // 舊的結果沒有分類：每一句都留著，不猜它是「沒檢查」還是別的
    note_items: v.note_items || (v.notes || []).map((t) => ({kind: 'old', text: t})),
    psa_condition: v.psa_condition || null,
    predicted: predOf(v.predicted || null),
    estimate: v.estimate || null,                                 // 第 23 輪：{grade, confidence, range_text, why, checked, unchecked, text}。舊的結果沒有
    explained: v.explained || [],                                 // 第 23 輪：程式看過、說得出為什麼不是傷的
    limits: v.psa_limits || null,
    blockers: v.blockers || [], weak: v.weak || [], stains: v.stains || [], sites: v.sites || null,
    slab: v.slab || null, slab_refs: v.slab_refs || [],
    // 你標成印刷瑕疵的（第 7c 輪）：不在傷痕、疑似、污漬裡，自己一組。舊的伺服器沒有 prints：canPrint 是 false，第三個按鈕不出現
    shade: v.shade || [],                                         // 第 13 輪 R13-2：卡邊的影子。舊的伺服器沒有：空的
    prints: v.prints || [], canPrint: Array.isArray(v.prints), print: v.print || null,
    // 只在這張照片看到的小白點（第 7e 輪，伺服器的 verdict.dust = {n, items, text}）：不在疑似污漬裡，收成一行。舊的伺服器沒有：null
    dust: v.dust && v.dust.n ? v.dust : null,
    confidence: v.confidence,
    // 第 10 輪 Q-019e：壓痕這個方法本身查得到多少（只有沒有圖案的地方）。舊的伺服器、還沒重算的結果沒有：不寫
    dent_scope_text: v.dent_scope_text || null,
    canFaint: faintOk(r),                                         // 第 10 輪 K-001：伺服器認得「看不出來」
  };
}

function headlineRest(vv) {
  // 章上已經寫了判定，標題就不再重複「上不了 PSA 10：」這一段
  if (vv.estimate && vv.headline.startsWith(vv.estimate.text + '：')) return vv.headline.slice(vv.estimate.text.length + 1);
  const t = vv.headline;
  const rest = vv.state_text && t.startsWith(vv.state_text) ? t.slice(vv.state_text.length) : null;
  if (rest && rest.startsWith('：')) return rest.slice(1);
  if (rest && rest.startsWith('（')) return rest;
  return t;
}

// ---------------------------------------------------------------- 用網頁上傳照片（#/new；瀏覽器裡沒有 app 的相機時用）

function cropCorners(status) {
  // 四個角外面的裁切記號；status 給了就照每個角的檢查結果畫（見 cornerStatus）：
  // 紅粗線＋分數 = 磨白（分數 3 以上）、紅細線＋分數 = 很弱、灰線＋勾 = 檢查了沒看到、灰線 = 有一點白但沒列成候選、虛線 = 沒檢查
  return ['TL', 'TR', 'BR', 'BL'].map((k) => {
    const st = status && status[k];
    const mark = !st ? null : (st.score ? h('em', {}, fix(st.score, 1)) : (st.k === 'ok' ? icon('check') : null));
    return h('i', {class: 'crop c-' + k + (st ? ' k-' + st.k : ''), 'aria-hidden': 'true'}, mark);
  });
}

function slotBox(face, refresh) {
  const frame = h('label', {class: 'slot-frame'});
  const sweep = h('label', {class: 'slot-sweep'});
  const draw = () => {
    const f = picked[face], s = picked[face + '_sweep'];
    const input = h('input', {type: 'file', accept: 'image/*', 'aria-label': FACE[face] + '照片'});
    input.addEventListener('change', () => { if (input.files[0]) picked[face] = input.files[0]; draw(); refresh(); });
    if (f) {
      const img = h('img', {alt: ''});
      img.addEventListener('error', () => img.remove());      // HEIC 這種瀏覽器畫不出來的，就只留檔名
      img.src = URL.createObjectURL(f);
      put(frame, input, img, h('span', {class: 'slot-file'}, h('b', {}, f.name), (f.size / 1048576).toFixed(1) + ' MB・點一下換'));
    } else {
      put(frame, input, icon('camera', 'big'), h('b', {}, '選照片或拍照'));
    }
    frame.classList.toggle('has', !!f);
    const input2 = h('input', {type: 'file', accept: 'video/*,image/*', 'aria-label': FACE[face] + '掃光影片或第二張照片'});
    input2.addEventListener('change', () => { if (input2.files[0]) picked[face + '_sweep'] = input2.files[0]; draw(); refresh(); });
    put(sweep, input2, s ? icon('check', 'ok') : icon('plus'),
      h('span', {}, h('b', {}, s ? '掃光已選' : '掃光影片'), s ? h('small', {}, s.name + '（' + (s.size / 1048576).toFixed(1) + ' MB）')
        : h('small', {class: 'wrap'}, '3–5 秒；也可以放第二張照片（幫反光和磨白，壓痕不算檢查過）')));   // 第 9 輪 Q-015：第二張照片不能代替影片；字長，換行不截斷
    sweep.classList.toggle('has', !!s);
  };
  draw();
  return h('div', {class: 'slot'}, h('span', {class: 'slot-tag'}, FACE[face]),
    h('div', {class: 'proof'}, frame, cropCorners()), sweep);
}

function upload(id, slot, file, progress) {
  return new Promise((ok, bad) => {
    const x = new XMLHttpRequest();
    x.open('POST', '/api/scan/' + id + '/file/' + slot);
    x.upload.onprogress = (e) => { if (e.lengthComputable) progress(e.loaded / e.total); };
    x.onload = () => {
      let j = {};
      try { j = JSON.parse(x.responseText); } catch (e) { /* 不是 JSON */ }
      if (x.status === 200) ok(j); else bad(j.error ? j : {error: '上傳失敗（' + x.status + '）', advice: '再試一次'});
    };
    x.onerror = () => bad({error: '上傳中斷', advice: '確認 Wi-Fi 以後再試一次'});
    x.send(file);
  });
}

function uploadPage(cardId) {
  // cardId：從卡片頁按「再掃一次這張卡」來的 → 照片傳完再傳一份拍攝紀錄（meta），伺服器把這次掃描放進那張卡
  const card = !cardId ? null : COL.card && COL.card.id === cardId ? COL.card : COL.home ? COL.home.cards.find((c) => c.id === cardId) : null;
  const msg = h('div', {});
  const state = h('p', {class: 'start-state'});
  const bar = h('div', {class: 'meter plain', hidden: true}, h('i', {style: 'width:0%'}));
  const go = h('button', {class: 'btn ink wide', disabled: true}, '開始分析', icon('right'));
  const refresh = () => {
    const names = Object.keys(picked).map((k) => FACE[k.split('_')[0]] + (k.endsWith('_sweep') ? '掃光' : '照片'));
    go.disabled = !(picked.front || picked.back);
    state.textContent = names.length ? '已選：' + names.join('、') : '至少選一面的照片。只拍一面也可以分析，但另一面沒有檢查，不會給分數。';   // 第 8 輪 Q-002：沒拍的那一面是沒檢查，不是沒問題
    put(msg);
  };
  go.addEventListener('click', async () => {
    const slots = Object.keys(picked);
    for (const f of ['front', 'back']) {
      if (picked[f + '_sweep'] && !picked[f]) {
        put(msg, errBox({error: FACE[f] + '只有掃光影片，沒有照片', advice: '先選一張' + FACE[f] + '的照片'}));
        return;
      }
    }
    go.disabled = true;
    bar.hidden = false;
    put(msg);
    let what = null;
    try {
      const {id} = await api('/api/scan', {});
      for (const slot of slots) {
        what = FACE[slot.split('_')[0]] + (slot.endsWith('_sweep') ? '的掃光影片／第二張' : '照片');
        await upload(id, slot, picked[slot], (p) => {
          bar.firstChild.style.width = Math.round(p * 100) + '%';
          state.textContent = '上傳' + what + ' ' + Math.round(p * 100) + '%';
        });
      }
      if (cardId) { what = '要放進哪一張卡'; await upload(id, 'meta', new Blob([JSON.stringify({card: cardId, source: 'web'})], {type: 'application/json'}), () => {}); }
      await api('/api/scan/' + id + '/start', {});
      for (const k of slots) delete picked[k];
      location.hash = '#/scan/' + id;
    } catch (e) {
      put(msg, errBox(what && e && e.error ? Object.assign({}, e, {error: what + '：' + e.error}) : e));   // 寫出是哪一格的檔案
      msg.scrollIntoView({block: 'center', behavior: reduced() ? 'auto' : 'smooth'});                      // 不要被底部選單蓋住
      bar.hidden = true;
      go.disabled = !(picked.front || picked.back);
    }
  });
  if (cardId && !card) api('/api/cards').then((d) => { COL.home = d; if (here() === 'new/' + cardId && d.cards.some((c) => c.id === cardId)) uploadPage(cardId); }).catch(() => {});   // 直接打開網址時補上卡名
  put(app, h('div', {class: 'page home'},
    h('div', {class: 'rbar'}, backBtn(cardId ? '#/card/' + cardId : '#/', cardId ? '回到這張卡' : '回上一頁'),
      h('div', {class: 'rbar-id'}, h('b', {}, '用網頁上傳照片'), cardId ? h('span', {class: 'num'}, card ? '算完放進 ' + card.name : '算完放進這張卡') : null)),
    h('header', {class: 'masthead'}, h('div', {class: 'brand'}, icon('reg'), 'TCG 預評'),
      h('h1', {}, h('span', {}, '這張卡能不能上'), h('span', {class: 'num big'}, 'PSA 10')),
      h('p', {class: 'lede'}, '拍正面和背面，這台 Mac 量置中、找傷痕。')),
    h('div', {class: 'slots'}, slotBox('front', refresh), slotBox('back', refresh)),
    h('section', {class: 'tips'},
      h('h2', {class: 'label'}, '拍法'),
      h('ol', {},
        h('li', {}, h('span', {class: 'num'}, '01'), 'iPhone 內建相機、48MP、1x 主鏡頭'),
        h('li', {}, h('span', {class: 'num'}, '02'), '卡片佔畫面大半，四邊外面留一點背景'),
        h('li', {}, h('span', {class: 'num'}, '03'), '從相簿選的時候，大小選「實際大小」')),
      h('div', {class: 'tip-sweep'}, h('i', {class: 'rake-demo', 'aria-hidden': 'true'}),
        h('p', {}, h('b', {}, '建議加拍掃光影片。'), '慢慢轉動卡片，讓反光掃過整張卡。壓痕是光影，單張照片常常看不到。' +
          '這一格也可以放第二張照片：幫得上反光擋住的地方和只有一張看得到的磨白，但壓痕不算檢查過。'))),   // 第 9 輪 Q-015
    h('div', {class: 'start'}, go, bar, state, msg)));
  refresh();
}

// ---------------------------------------------------------------- 等結果（計算中）

// 沒算完的掃描頁（計算中、還在上傳、沒成功、連不上）下面的選單是藏起來的：上面一定要有一顆回收藏
const scanOut = () => h('div', {class: 'rbar'}, backBtn('#/', '回我的收藏'));

function progressView() {
  // 伺服器只給「現在這一步的文字」和秒數。看過的步驟留下來排成清單，照「正面：xxx」的冒號分組。
  const now = h('h1', {class: 'bench-now'}, '讀取中…');
  const secs = h('b', {class: 'num'}, '0');
  const list = h('div', {class: 'steps'});
  const face = h('b', {class: 'bench-face'});
  const no = h('div', {class: 'bench-no', hidden: true});
  const seen = [];
  const draw = (current) => {
    const groups = {};
    seen.forEach((t) => { const i = t.indexOf('：'), g = i < 0 ? '' : t.slice(0, i), s = i < 0 ? t : t.slice(i + 1); (groups[g] = groups[g] || []).push([s, t !== current]); });
    let n = 0;
    put(list, Object.entries(groups).map(([g, items]) => h('div', {class: 'step-group'}, g ? h('h2', {class: 'label'}, g) : null,
      h('ol', {}, items.map(([s, done]) => h('li', {class: done ? 'done' : 'now'}, h('span', {class: 'num'}, String(++n).padStart(2, '0')), s, done ? icon('check') : h('i', {class: 'dot'})))))));
  };
  return {
    node: h('div', {class: 'page bench'}, scanOut(),
      no,
      h('div', {class: 'label'}, '計算中'),
      h('div', {class: 'bench-top'},
        h('div', {class: 'proof small'}, h('div', {class: 'bench-card', 'aria-hidden': 'true'}, h('i', {class: 'rake loop'})), cropCorners()),
        h('div', {class: 'bench-clock'}, face, h('span', {class: 'bench-secs'}, secs, h('small', {}, '秒')))),
      now, list,
      h('p', {class: 'note'}, '這台 Mac 正在算：每一面約 5–10 秒，有掃光影片的話每段再加約 30 秒。可以先離開這一頁，算完會放進「收藏」。')),
    step: (text, seconds) => {
      if (text && text !== '排隊中' && !seen.includes(text)) seen.push(text);   // 排隊不算一個步驟
      const i = (text || '').indexOf('：');
      now.textContent = i < 0 ? text : text.slice(i + 1);
      face.textContent = i < 0 ? '' : text.slice(0, i);
      secs.textContent = String(Math.round(seconds || 0));
      draw(text);
    },
    wait: (text) => { now.textContent = text; },               // 暫時連不上：只換大字，步驟和秒數留著
    card: (c) => { no.hidden = !c; put(no, c ? noSays(c, c.first) : null); },   // 第 28 輪 C8：收下就有編號，還在算就先講
  };
}

// 剛開的掃描（編號就是 Mac 上的時間）沒有結果、也沒有在排隊：檔案還在路上。伺服器這時回 phase = uploading（還沒開始算）；分不出是還在傳、還是傳到一半就不傳了，所以看開了多久：
// 十四次真的掃描，全部的檔案最多 7 秒傳完；放寬到 10 分鐘（Wi-Fi 斷斷續續），過了還沒開始才給「重新計算」
const arriving = (id) => { const m = /^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)/.exec(id);
  return !!m && Math.abs(Date.now() - new Date(+m[1], m[2] - 1, +m[3], +m[4], +m[5], +m[6])) < 600000; };

function scanPage(id) {
  const at = location.hash;
  const view = progressView();
  put(app, view.node);
  nativeReady();                                              // app 傳完照片打開的就是這一頁：頁面自己有掃描鈕（算完以後在最下面）
  const again = async () => {
    try {
      await api('/api/scan/' + id + '/start', {});
      scanPage(id);
    } catch (e) { put(app, h('div', {class: 'page'}, scanOut(), errBox(e))); }
  };
  let fails = 0;
  const tick = async () => {
    if (location.hash !== at) return;
    let st;
    try {
      st = await api('/api/scan/' + id);
      fails = 0;
    } catch (e) {
      if (e && e.status === 404) {                               // 伺服器回答了「沒有這筆掃描」：重試也不會有，直接說，給一條回收藏的路
        put(app, h('div', {class: 'page pad'}, errBox({error: e.error || '沒有這筆掃描', advice: '可能已經刪掉了，或網址不完整'}),
          h('a', {class: 'btn ink wide', href: '#/'}, icon('back'), '回我的收藏')));
        nativeReady();
        return;
      }
      if (!e || e.status == null) fails++; else fails = 11;     // 伺服器回了別的錯誤：不重試，直接給「再試一次」
      if (fails <= 10) {                                         // Wi-Fi 晃一下（連不上 Mac）：每 3 秒自動再試，最多 30 秒，畫面不動
        view.wait('連不上 Mac，自動重試中（' + fails + '/10）');
        timer = setTimeout(tick, 3000);
        return;
      }
      put(app, h('div', {class: 'page pad'}, scanOut(), errBox(e), h('button', {class: 'btn line wide', onclick: () => scanPage(id)}, icon('refresh'), '再試一次')));
      return;
    }
    if (location.hash !== at) return;
    if (st.state === 'done') {
      // 第 7 輪：放進卡片的掃描是那張卡裡的一次，不是單獨的一頁：換成那張卡的預覽（選了這一次），上一頁不會回到這裡
      if (st.rerun_dropped) toast(st.rerun_dropped);              // 第 8 輪 Q-013：按的重新計算還在排隊時伺服器重開了，沒有算：下面是之前的結果
      if (st.card && st.card.id) { RES[id] = st.result; COL.card = null; replaceTo('#/card/' + st.card.id + '/at/' + id); return; }
      // 收下的掃描一定在一張卡裡（第 28 輪）：到這裡是收藏那邊出問題，只看這一次的結果
      S.place = {card: null, full: null};
      show(st.result, true);
      return;
    }
    if (st.state === 'lost' && !st.text && (!st.phase || st.phase === 'uploading') && arriving(id)) {        // 第 14b 輪：app 一張接一張傳，這一次的檔案還沒傳完、還沒開始算（text 只有重新計算被中斷的才有）
      put(app, h('div', {class: 'page bench'}, scanOut(), h('div', {class: 'label'}, '上傳中'), h('h1', {class: 'bench-now'}, '照片和影片還在上傳'),
        h('p', {class: 'note'}, '傳完會自己開始算。可以先離開這一頁，算完會放進「收藏」。')));
      timer = setTimeout(tick, 3000);
      return;
    }
    if (st.state === 'failed' || st.state === 'lost') {
      put(app, h('div', {class: 'page pad'}, scanOut(), st.card ? h('div', {class: 'bench-no'}, noSays(st.card, st.card.first)) : null, errBox(st), h('button', {class: 'btn ink wide', onclick: again}, icon('refresh'), '重新計算')));
      return;
    }
    if (!view.node.isConnected) put(app, view.node);
    view.card(st.card || null);
    view.step(st.state === 'queued' ? '排隊中' : (st.doing || st.step || '計算中'), st.seconds);   // step 前面有號碼（給 app 的清單看的），這一頁另外寫大的
    timer = setTimeout(tick, 1000);
  };
  tick();
}

// ---------------------------------------------------------------- 置中的數字

function centeringFacts(r) {
  // 每一面、每個方向：量到多少、和 PSA 10 門檻差多少。ok = 加上誤差也在門檻內；bad = 扣掉誤差還是超過；edge = 分不出來
  // 門檻從伺服器的 verdict.psa_limits 來；舊的結果沒有門檻，就不算（回傳空的）
  const lims = verdictOf(r).limits, out = [];
  if (!lims) return out;
  for (const f of ['front', 'back']) {
    const d = r.faces[f];
    if (!d || lims[f] == null) continue;
    const c = d.centering_manual || d.centering;
    if (!c || !c.ok && !c.axes) { out.push({face: f, missing: true, state: 'unk', over: 0, lim: lims[f]}); continue; }
    for (const axis of ['lr', 'tb']) {
      const x = c.ok ? null : c.axes[axis];                      // 第 14 輪：每個方向自己的讀數；只給你看的不和門檻比
      if (x && x.use !== 'cap') { out.push({face: f, axis, missing: true, show: x.use === 'show', state: 'unk', over: 0, lim: lims[f]}); continue; }
      const a = x ? x.pct : axis === 'lr' ? c.left_pct : c.top_pct, sigma = (x ? x.sigma : c[axis + '_sigma']) || 0;
      const big = Math.max(a, 100 - a), lim = lims[f], e = K_SIGMA * sigma;
      out.push({face: f, axis, a, sigma, big, lim, over: big - lim, state: big + e <= lim ? 'ok' : (big - e > lim ? 'bad' : 'edge')});
    }
  }
  return out;
}
const RANK = {bad: 3, edge: 2, unk: 1, ok: 0};
const worstFact = (facts) => facts.slice().sort((a, b) => (RANK[b.state] - RANK[a.state]) || b.over - a.over)[0];
const ST_GLY = {ok: 'ok', edge: 'unsure', bad: 'dmg', unk: 'unk'}, ST_WORD = {ok: '在範圍內', edge: '門檻邊緣', bad: '超過門檻', unk: '量不到'};

function gauge(fact) {
  // 橫的尺：中間 = 50/50，PSA 10 的範圍永遠佔中間一半；菱形 = 量到的位置，橫線 = 誤差範圍（± 2 倍）
  const lim = fact.lim, R = 2 * (lim - 50), lo = 50 - R, hi = 50 + R;
  const W = 320, H = 62, x0 = 14, x1 = W - 14, y = 26, hh = 9;
  const X = (v) => x0 + (clamp(v, lo, hi) - lo) / (hi - lo) * (x1 - x0);
  const e = K_SIGMA * fact.sigma, ends = fact.axis === 'lr' ? ['偏左', '偏右'] : ['偏上', '偏下'];
  const g = svg('svg', {viewBox: '0 0 ' + W + ' ' + H, class: 'gauge st-' + fact.state, role: 'img',
    'aria-label': '量到 ' + fix(fact.a, 1) + ' / ' + fix(100 - fact.a, 1) + '，PSA 10 的範圍 ' + (100 - lim) + ' 到 ' + lim});
  g.append(svg('line', {class: 'g-track', x1: x0, x2: x1, y1: y, y2: y}));
  g.append(svg('rect', {class: 'g-win', x: X(100 - lim), y: y - hh, width: X(lim) - X(100 - lim), height: 2 * hh}));
  for (let v = lo; v <= hi + 0.01; v += R / 4) g.append(svg('line', {class: 'g-tick', x1: X(v), x2: X(v), y1: y + hh + 2, y2: y + hh + 6}));
  g.append(svg('line', {class: 'g-mid', x1: X(50), x2: X(50), y1: y - hh, y2: y + hh}));
  g.append(svg('line', {class: 'g-err', x1: X(fact.a - e), x2: X(fact.a + e), y1: y, y2: y}));
  for (const v of [fact.a - e, fact.a + e]) g.append(svg('line', {class: 'g-cap', x1: X(v), x2: X(v), y1: y - 5, y2: y + 5}));
  const mx = X(fact.a), m = 6.5;
  g.append(svg('path', {class: 'g-mark', d: 'M' + mx + ' ' + (y - m) + 'l' + m + ' ' + m + 'l' + (-m) + ' ' + m + 'l' + (-m) + ' ' + (-m) + 'z'}));
  g.append(svg('text', {class: 'g-lab win', x: X(50), y: 10}, 'PSA 10 的範圍'));
  const t = (x, text, anchor) => g.append(svg('text', {class: 'g-lab', x, y: 58, 'text-anchor': anchor}, text));
  t(x0 - 4, ends[0], 'start'); t(x1 + 4, ends[1], 'end');
  t(X(100 - lim), (100 - lim) + '/' + lim, 'middle'); t(X(lim), lim + '/' + (100 - lim), 'middle');
  return g;
}

// ---------------------------------------------------------------- 看板：卡片圖 + 疊在上面的記號

const FOIL_WHY = '滿版卡：看過了，沒有記號不代表乾淨';   // 第 14 輪 F-7，和 grade.FOIL_TEXT 同一個意思
// 第 7 輪：隔著評級盒拍的，最外圈分不開是盒子的關係（不是背景，也不用重拍）；看不出淡的磨白（grade.FAINT_DE、MIN_RING_PPM，數字和 grade.py 一樣）
const SLAB_OUTER_WHY = '隔著評級盒，卡片最外圈和盒子分不開，是盒子的關係，不用重拍';
const FAINT_WHY = '這張照片在這裡看不出淡的磨白', LOWRES_WHY = '解析度不夠，看不出淡的磨白';
const SLAB_FAINT_WHY = '隔著評級盒看不出淡的磨白，是盒子的關係，不用重拍';    // 第 7d 輪：伺服器的 unchecked 標了 slab 的
const FAINT_DE = 13.0, MIN_RING_PPM = 20.0;
function zoneSkip(st, d) {
  // 和 grade.unchecked 同一條規則：一半以上被反光或閃膜擋住，或最外圈和背景分不開而且沒量到白邊；照片糊了的那一面整面沒檢查；
  // 沒量到白邊、而且這裡要很明顯的白才看得出來（need_de > FAINT_DE）或解析度不到 MIN_RING_PPM：看不出淡的磨白，不能說沒有。
  // 滿版卡那一面（d.full_art，和置中有沒有量到無關）的四個角、四條邊：看過，但不能說乾淨（FOIL_WHY），不管閃膜擋住多少，不叫人重拍（第 5c 輪修正、第 14 輪）
  if (st.skip === 'blur') return '照片糊了';
  if (st.skip === 'covered') return '被手指或東西蓋住';
  if (st.skip === 'edge') return '切邊確認不了';
  if (d && d.full_art) return FOIL_WHY;
  if (st.judged_fraction != null && st.judged_fraction < 0.5) return '反光或閃膜擋住';
  if (st.outer_unjudged_fraction > 0.5 && !st.whitened_mm) return d && d.in_slab ? SLAB_OUTER_WHY : '最外圈和背景分不開';
  const low = d && typeof d.px_per_mm === 'number' && d.px_per_mm > 0 && d.px_per_mm < MIN_RING_PPM;
  if (!st.whitened_mm && (low || (typeof st.need_de === 'number' && st.need_de > FAINT_DE))) return low ? LOWRES_WHY : FAINT_WHY;
  return null;
}
// 第 7d 輪：伺服器給了每一面沒檢查的清單（verdict.unchecked，和判定的文字同一份）就照它，不自己再算一次；舊的伺服器沒有就照 zoneSkip
const SKIP_OF = {glare: () => '反光或閃膜擋住', outer: (u, d) => (d && d.in_slab ? SLAB_OUTER_WHY : '最外圈和背景分不開'), slab_edge: () => SLAB_OUTER_WHY,
  faint: (u, d) => (u.slab || (d && d.in_slab) ? SLAB_FAINT_WHY : /解析度/.test(u.text || '') ? LOWRES_WHY : FAINT_WHY), foil: () => FOIL_WHY, blur: () => '照片糊了', covered: () => '被手指或東西蓋住', edge: () => '切邊確認不了'};
function skipOf(r, d, f, zone, k) {
  const st = d.zones[zone][k], list = (((r || {}).verdict || {}).unchecked || {})[f];
  if (!Array.isArray(list) || st.skip === 'blur') return zoneSkip(st, d);
  const u = list.find((x) => x.where === k);
  return !u ? null : SKIP_OF[u.why] ? SKIP_OF[u.why](u, d) : '沒有判';
}
const FOIL_TIP = '拿起卡片斜著對光，自己看那裡';

// 機器沒判的地方，寫現在可以做什麼（不是「永遠看不到」）：反光擋住 → 拖光在影片畫面裡自己看；糊了 → 重拍
const hasVideo = (r, f) => !!((r.faces || {})[f] || {}).sweep;
// 第 9 輪 Q-014：掃光影片可以用的格不到這個數，sweep.analyse 不列任何記號（sweep.MIN_FRAMES，數字和 sweep.py 一樣）
const SWEEP_MIN_FRAMES = 8;
// 影片畫面還在做／還在載：寫長的（LONG_TIP）；這一面的畫面載好以後換成短的（SHORT_TIP）。已經畫在頁面上的提示是 .gtip，載好時就地換字（refreshTips）
// 影片畫面做不成或載不到（PACK_FAILED）：長的那一句不能一直留著（沒有畫面可以拖），換成 NOPACK_TIP
const LONG_TIP = '影片畫面好了以後左右拖卡片換光，在影片裡自己看那裡', SHORT_TIP = '左右拖卡片換光，在影片裡自己看那裡';
// 第 7e 輪審查：照片看不出來的多半是印刷網點太粗，換角度重拍也一樣；做不成的是影片畫面，再拍一段掃光影片才會有
const NOPACK_TIP = '影片畫面沒有做成，這次看不到那裡：要看的話再拍一段掃光影片';
const GRADED_NOPACK = '影片畫面沒有做成，這次看不到那裡';
const PACK_FAILED = new Set();     // r.id + '|' + 面：這一面的影片畫面做不成或載不到（連不上時 PACKS 裡那一筆會被刪掉重試，失敗記在這裡）
const packLoaded = (r, f) => Object.values(PACKS).some((p) => p.rid === r.id && p.face === f && p.n > 0 && p.loaded > 0 && p.done && !p.err);
const packFailed = (r, f) => PACK_FAILED.has(r.id + '|' + f) && !packLoaded(r, f);
// 已經鑑定過（標籤上讀到分數）的評級盒：只說哪裡沒檢查，不叫人重拍、不叫人換背景；有影片畫面的照樣可以拖光自己看。沒有可以做的就回傳 null
const gradedOf = (r) => sealedOf(r) || (r.verdict || {}).state === 'graded';
function skipTip(r, f, why) {
  if (why === '被手指或東西蓋住' || why === '切邊確認不了') return gradedOf(r) ? null : '可以再掃一次';
  if (why === SLAB_OUTER_WHY || why === SLAB_FAINT_WHY || why === FAINT_WHY) return null;            // 盒子的關係、這張照片看不出淡的：不叫人重拍（整張卡的其他次掃描會補上）
  if (why === LOWRES_WHY) return gradedOf(r) ? null : '拿近一點，讓卡片佔滿畫面再拍一次';
  if (gradedOf(r)) {
    const video = hasVideo(r, f) && !packFailed(r, f) ? (packLoaded(r, f) ? SHORT_TIP : LONG_TIP) : null;
    return why === '照片糊了' || why === '最外圈和背景分不開' ? null : (video || (why === FOIL_WHY ? FOIL_TIP : null));
  }
  if (why === '照片糊了') return '拿穩、等對好焦再拍一次';
  if (why === '最外圈和背景分不開') return null;             // 第 7d 輪：同一張桌子重拍也一樣，不叫人換背景（角：點開放大圖自己判）
  if (why === FOIL_WHY) return hasVideo(r, f) && !packFailed(r, f) ? (packLoaded(r, f) ? SHORT_TIP : LONG_TIP) : FOIL_TIP;
  return hasVideo(r, f) ? (packLoaded(r, f) ? SHORT_TIP : packFailed(r, f) ? NOPACK_TIP : LONG_TIP) : '換個角度再拍、或加拍一段掃光影片，反光就會移開';
}
const glareTip = (r, f) => skipTip(r, f, '反光或閃膜擋住');
// 第 7e 輪：照片的遮罩（glare_percent、glare_grid、unjudged）改成「這裡如果有露出白紙的小白點，照片找不找得到」，伺服器分了原因（zones.glare_kinds）。
// 這一面有 glare_kinds 時，那一片沒檢查什麼、怎麼補看照伺服器那一句（verdict 的註記）：頁面不自己再寫「反光區」「換個角度再拍」（紋理太粗換角度也一樣）
const newMask = (d) => !!(((d || {}).zones || {}).glare_kinds);
// 放進頁面用的提示：還是長的那一句時包一層 .gtip，影片畫面載好以後換字
const tipNode = (r, f, why) => { const t = skipTip(r, f, why || '反光或閃膜擋住'); return t === LONG_TIP ? h('span', {class: 'gtip', 'data-face': f}, t) : t; };
// 有可以做的才接在後面（前面加 sep）；沒有就整段不寫（已經鑑定過的評級盒）
const DO_NOW = '現在可以做的：';
const tipAfter = (sep, r, f, why, end) => { const t = tipNode(r, f, why); return t ? [sep, t, end || null] : null; };
// 伺服器的句子叫你「在影片畫面裡拖光看」：那一面的影片畫面做不成時，句子後面補一句這次拖不了（還在做的時候先藏著，做不成再打開：refreshTips）
const noPackNote = (r, f) => h('span', {class: 'nopack', 'data-face': f, hidden: !packFailed(r, f)}, '（' + FACE[f] + '的影片畫面沒有做成，這次拖不了：要看的話再拍一段掃光影片）');
function noPack(r, text) {
  if (!/拖光/.test(text || '')) return null;
  const vids = Object.keys(r.faces || {}).filter((f) => hasVideo(r, f) && !gradedOf(r)), named = vids.filter((f) => text.includes(FACE[f]));
  return (named.length ? named : vids).map((f) => noPackNote(r, f));
}
// 斜線說明的「拖光可以自己看」：影片畫面做不成就不寫（畫好以後才失敗的，refreshTips 拿掉）
const dragHint = (r, f) => (hasVideo(r, f) && !packFailed(r, f) ? h('span', {class: 'gdrag', 'data-face': f}, '（拖光可以自己看）') : null);
function refreshTips(f, to) {
  // to = SHORT_TIP（畫面載好了）或 NOPACK_TIP（做不成、載不到）。每一面的包好了（或失敗了）就換，不用等人點那一面
  to = to || SHORT_TIP;
  if (to !== SHORT_TIP) {                                  // 做不成、載不到：「拖光可以自己看」拿掉，伺服器那幾句「拖光看」後面補一句這次拖不了
    document.querySelectorAll('.gdrag[data-face="' + f + '"]').forEach((el) => el.remove());
    document.querySelectorAll('.nopack[data-face="' + f + '"]').forEach((el) => { el.hidden = false; });
  }
  document.querySelectorAll('.gtip[data-face="' + f + '"]').forEach((el) => {
    // 已經鑑定過、影片畫面又做不成（GRADED_NOPACK）：不是可以做的事，前面的「現在可以做的：」拿掉（第 7e 輪：評級盒那一行後面什麼都不能做）
    const pre = el.previousSibling;
    if (to === GRADED_NOPACK && pre && pre.nodeType === 3 && pre.nodeValue.endsWith(DO_NOW)) pre.nodeValue = pre.nodeValue.slice(0, -DO_NOW.length);
    el.textContent = to; el.classList.remove('gtip');
  });
  // 第一屏的四個角（.cs-host）和卡片的說明文字（.ex-host）只畫目前這一面，提示混在一整句裡：就地換字（含 aria-label）
  if (!S.r || S.face !== f) return;
  document.querySelectorAll('.cs-host, .ex-host').forEach((root) => {
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) if (n.nodeValue.includes(LONG_TIP)) n.nodeValue = n.nodeValue.split(LONG_TIP).join(to);
    root.querySelectorAll('[aria-label]').forEach((el) => {
      const a = el.getAttribute('aria-label');
      if (a.includes(LONG_TIP)) el.setAttribute('aria-label', a.split(LONG_TIP).join(to));
    });
  });
}

function zoneScore(d, zone, where, r, f) {
  // 第 12 輪 R12-2：r、f 給了就照你標的（和標題同一個規則，labOf）：「不是」、不算的「看不出來」、印刷瑕疵不讓這一格變紅
  return Math.max(0, ...(d.candidates || []).filter((c) => c.class === 'damage' && c.zone === zone && c.where === where
    && !(r && ['not', 'faint', 'print'].includes(labOf(r, f, c)))).map((c) => c.score));
}
// 第 13 輪：這一格沒標掉的傷裡，分數最高的那一個是可能反光／可能印刷，而且沒有別的清楚的傷：回傳是哪一種（glint、art），這一格就不用確定的樣子。不然 null
function zoneUndec(d, zone, where, r, f) {
  const live = (d.candidates || []).filter((c) => c.class === 'damage' && c.zone === zone && c.where === where && !(r && ['not', 'faint', 'print'].includes(labOf(r, f, c))))
    .map((c) => [c.score, undecOf(c, r ? labOf(r, f, c) : null)]).sort((a, b) => b[0] - a[0]);
  return live.length && !live.some(([sc, u]) => !u && sc >= STRONG) ? live[0][1] : null;
}
// 這一格被你標掉的候選（照片或掃光有量到，你說不是／看不出來）：'faint'（有一個看不出來）、'not'、或 null
function zoneOff(d, zone, where, r, f) {
  const labs = (d.candidates || []).filter((c) => c.class === 'damage' && c.zone === zone && c.where === where).map((c) => labOf(r, f, c));
  return labs.includes('faint') ? 'faint' : labs.includes('not') ? 'not' : labs.includes('print') ? 'print' : null;
}
const OFF_WORD = {faint: '你看不出來', not: '你說不是傷', print: '你標了印刷瑕疵'};
const OFF_TEXT = {faint: '程式量到一點東西，你看不出來，沒有確認（不算傷，也不能說沒有）', not: '程式量到的你說不是傷，不算', print: '你標了印刷瑕疵（出廠就有），不算傷'};

function cornerStatus(d, r, f) {
  // 四個角各自的檢查結果，畫在卡片外面的裁切記號上：dmg = 磨白分數 3 以上、weak = 分數不到 3、seen = 有一點白但沒列成候選、unk = 沒檢查、ok = 檢查了沒看到
  const out = {};
  for (const k of Object.keys(CORNER)) {
    const ask = askOf(r, f, k);
    if (ask && ask.value) {                             // 你看放大圖自己判了（第 7d 輪）：照你說的畫，不寫程式的分數
      out[k] = {k: ask.value === 'damage' ? 'dmg' : 'ok', score: 0, skip: null, sure: ask.value === 'damage', nick: false, tip: null, own: ask.value,
        text: CORNER[k] + '：' + (ask.value === 'damage' ? '你看放大圖說有白邊（算傷）' : '你看放大圖說沒有白邊')};
      continue;
    }
    // 第 20 輪 Q-052：這個角確定的只有你補報的
    const mine = (d.candidates || []).filter((c) => c.zone === 'corner' && c.where === k && isSure(r, f, c.id));
    if (mine.length && mine.every((c) => c.reported)) {
      out[k] = {k: 'dmg', score: 0, skip: null, sure: true, nick: false, tip: null, text: CORNER[k] + '：你補報的' + mine.map((c) => c.kind_zh).join('、') + '（算傷）'};
      continue;
    }
    const st = d.zones.corners[k], found = (d.candidates || []).some((c) => c.zone === 'corner' && c.where === k && isSure(r, f, c.id));
    const skip0 = skipOf(r, d, f, 'corners', k), skip = skip0 === FOIL_WHY && found ? null : skip0, sc = zoneScore(d, 'corner', k, r, f);   // 滿版卡：找到的傷照樣畫
    const sure = !skip && found;
    const nick = sure && (d.candidates || []).filter((c) => c.zone === 'corner' && c.where === k && isSure(r, f, c.id))
      .every((c) => isNick(r, f, c.id));
    if (d.in_slab && !skip) {
      // 隔著評級盒拍的這一面：角上看到的白可能是塑膠上的灰塵、刮痕或反光，不當成卡片的磨白寫數字（和卡片頁的「隔著盒子，只供參考」一樣）
      out[k] = {k: 'slab', score: 0, skip: null, sure: false, nick: false, tip: null, text: CORNER[k] + '：' + SLAB_CORNER_TEXT};
      continue;
    }
    // 第 12 輪 R12-2：分數只算你沒標掉的（zoneScore）；標掉的：看不出來＝自己的樣子（faint），不是、印刷瑕疵＝灰線（有東西，不算）
    const off = !skip && !sure && !(sc > 0) ? zoneOff(d, 'corner', k, r, f) : null;
    const undec = !skip && !sure ? zoneUndec(d, 'corner', k, r, f) : null;
    const k2 = skip ? 'unk' : ((sc >= STRONG && !undec) || sure ? 'dmg' : (sc > 0 ? 'weak' : off === 'faint' ? 'faint' : off ? 'seen' : (st.whitened_mm > 0 ? 'seen' : 'ok')));
    const word = sure ? (nick ? '小缺口' : '磨白') : undec ? UNDEC_WORD[undec] + '，還沒確認。照片上的白' : '疑似磨白';
    const tip = skip && ask ? ASK_TIP : skip && r ? skipTip(r, f, skip) : null;    // 可以自己判的角：點開放大圖（不叫人重拍）
    out[k] = {k: k2, score: skip ? 0 : sc, skip, sure, nick, tip, off, undec,
      text: CORNER[k] + '：' + (skip ? '沒檢查（' + skip + '）' + (tip ? '，' + tip : '')
        : (sc > 0 ? word + ' ' + fix(st.whitened_mm, 1) + ' mm，分數 ' + fix(sc, 1) : off ? OFF_TEXT[off] : (st.whitened_mm > 0 ? '有一點白 ' + fix(st.whitened_mm, 1) + ' mm，沒列成候選' : '沒看到磨白')))};
  }
  return out;
}

function glarePath(grid) {
  let p = '';
  (grid || []).forEach((row, y) => {
    for (let x = 0; x < row.length; x++) {
      if (!row[x]) continue;
      let x2 = x;
      while (x2 < row.length && row[x2]) x2++;
      p += 'M' + x + ' ' + y + 'h' + (x2 - x) + 'v1h' + (x - x2) + 'z';
      x = x2;
    }
  });
  return p;
}

function skipPath(z) {
  // 沒檢查的邊和角：沿著卡片邊緣畫一條 2.5 mm 寬的帶子（斜線）
  const c = 7.7, t = 2.5, p = [];
  const E = {top: [c, 0, W_MM - 2 * c, t], bottom: [c, H_MM - t, W_MM - 2 * c, t], left: [0, c, t, H_MM - 2 * c], right: [W_MM - t, c, t, H_MM - 2 * c]};
  const C = {TL: [0, 0], TR: [W_MM - c, 0], BR: [W_MM - c, H_MM - c], BL: [0, H_MM - c]};
  for (const [k, [x, y, w, hh]] of Object.entries(E)) if (zoneSkip(z.edges[k])) p.push('M' + x + ' ' + y + 'h' + w + 'v' + hh + 'h' + (-w) + 'z');
  for (const [k, [x, y]] of Object.entries(C)) if (zoneSkip(z.corners[k])) p.push('M' + x + ' ' + y + 'h' + c + 'v' + c + 'h' + (-c) + 'z');
  return p.join('');
}

function frameOf(d) {
  // 印刷框四條線的位置（卡片 mm）：手動的、自動的、或都沒有時先放在離邊 3 mm
  const m = d.centering_manual;
  if (m) return m.lines_mm;
  const q = d.frame_quad;
  if (q) return {left: (q[0][0] + q[3][0]) / 2, right: (q[1][0] + q[2][0]) / 2, top: (q[0][1] + q[1][1]) / 2, bottom: (q[2][1] + q[3][1]) / 2};
  return {left: 3, right: W_MM - 3, top: 3, bottom: H_MM - 3};
}

function pinLayout(cands, pxPerMm) {
  // 傷痕的編號牌往卡片裡面推一點（不要蓋住傷痕本身），互相擋到就沿著邊錯開。污漬的小記號留在原地。
  const size = 24 / pxPerMm, placed = [], out = {};
  for (const c of cands) {
    if (c.class !== 'damage') { out[c.id] = [c.x_mm, c.y_mm]; continue; }
    const dl = c.x_mm, dr = W_MM - c.x_mm, dt = c.y_mm, db = H_MM - c.y_mm;
    let nx = 0, ny = 0;
    if (Math.min(dl, dr, dt, db) > 8) ny = -1;
    else { if (dl < 8) nx += 1; if (dr < 8) nx -= 1; if (dt < 8) ny += 1; if (db < 8) ny -= 1; }
    const len = Math.hypot(nx, ny) || 1, off = size * 1.1, tx = -ny / len, ty = nx / len;
    let x = c.x_mm + nx / len * off, y = c.y_mm + ny / len * off;
    for (const k of [0, 1, -1, 2, -2, 3, -3, 4, -4]) {
      const px = x + tx * k * size * 1.05, py = y + ty * k * size * 1.05;
      if (placed.every((p) => Math.hypot(p[0] - px, p[1] - py) >= size)) { x = px; y = py; break; }
    }
    placed.push([x, y]);
    out[c.id] = [x, y];
  }
  return out;
}

function overlay(d, f, at, u) {
  // u = 螢幕上 1 個點是卡片上幾 mm（畫選取框用）
  const g = svg('svg', {viewBox: '-1 -1 ' + VB_W + ' ' + VB_H, preserveAspectRatio: 'none', 'aria-hidden': 'true'});
  const id = 'hx-' + f;
  const defs = svg('defs', {}), pat = svg('pattern', {id, width: 1.6, height: 1.6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)'});
  pat.append(svg('rect', {width: 1.6, height: 1.6, class: 'hatch-bg'}), svg('line', {x1: 0, y1: 0, x2: 0, y2: 1.6, class: 'hatch-line'}));
  defs.append(pat);
  g.append(defs);
  if (S.rep && S.rep.face === f && S.rep.x != null) {              // 補報：你點的地方
    const {x, y} = S.rep, a = 5 * u, b = 13 * u;
    for (const cls of ['reticle-case', 'reticle']) g.append(svg('circle', {class: cls, cx: x, cy: y, r: 9 * u}),
      svg('path', {class: cls, d: `M${x - b} ${y}H${x - a}M${x + a} ${y}H${x + b}M${x} ${y - b}V${y - a}M${x} ${y + a}V${y + b}`}));
  }
  if (!S.marks || S.adj) return g;
  const pts = (list) => list.map((p) => p[0] + ',' + p[1]).join(' ');
  const man = d.centering_manual;
  if (d.outline) g.append(svg('polygon', {class: 'edge' + (man ? ' faint' : ''), points: pts(d.outline)}));
  if (d.frame_quad) g.append(svg('polygon', {class: 'frame' + (man ? ' faint' : ''), points: pts(d.frame_quad)}));
  if (man) {
    const l = man.lines_mm;
    g.append(svg('polygon', {class: 'edge man', points: pts(man.corners_mm)}));
    g.append(svg('rect', {class: 'frame man', x: l.left, y: l.top, width: l.right - l.left, height: l.bottom - l.top}));
  }
  if (d.ok && d.zones) {
    const gp = glarePath(d.zones.glare_grid), sp = skipPath(d.zones);
    if (gp) g.append(svg('path', {class: 'zone', d: gp, fill: 'url(#' + id + ')'}));
    if (sp) g.append(svg('path', {class: 'zone skip', d: sp, fill: 'url(#' + id + ')'}));
  }
  for (const c of d.candidates || []) {
    const p = at[c.id];
    if (c.class === 'damage' && Math.hypot(p[0] - c.x_mm, p[1] - c.y_mm) > 0.5) g.append(svg('line', {class: 'lead', x1: c.x_mm, y1: c.y_mm, x2: p[0], y2: p[1]}));
  }
  const sel = S.sel && S.sel.face === f ? (d.candidates || []).find((c) => c.id === S.sel.id) : null;
  if (sel) {
    const pad = 0.3 + 6 * u, len = 7 * u, x0 = sel.x_mm - sel.w_mm / 2 - pad, x1 = sel.x_mm + sel.w_mm / 2 + pad, y0 = sel.y_mm - sel.h_mm / 2 - pad, y1 = sel.y_mm + sel.h_mm / 2 + pad;
    const p = `M${x0} ${y0 + len}V${y0}H${x0 + len}M${x1 - len} ${y0}H${x1}V${y0 + len}M${x1} ${y1 - len}V${y1}H${x1 - len}M${x0 + len} ${y1}H${x0}V${y1 - len}`;
    g.append(svg('path', {class: 'reticle-case', d: p}), svg('path', {class: 'reticle', d: p}));
  }
  return g;
}

// 收成一行的小白點（verdict.dust）：卡上不畫號碼牌（和整張卡收起來的一樣），點開那一個或你標過的才畫
const foldedDust = (r, f) => new Set(((verdictOf(r).dust || {}).items || []).concat(verdictOf(r).explained).filter((x) => x.face === f).map((x) => x.id));
function pinsLayer(r, d, f, at) {
  const pos = (p) => 'left:' + ((p[0] + 1) / VB_W * 100).toFixed(2) + '%;top:' + ((p[1] + 1) / VB_H * 100).toFixed(2) + '%';
  if (!S.marks || S.adj) return h('div', {class: 'pins'});
  const on = S.sel && S.sel.face === f ? S.sel.id : null, lab = labelsOf(r, f), off = foldedDust(r, f);
  return h('div', {class: 'pins', 'aria-hidden': 'true'}, (d.candidates || []).filter((c) => !off.has(c.id) || c.id === on || lab[c.id]).reverse().map((c) =>
    h('span', {class: 'pin p-' + candGlyph(c, lab[c.id]) + (c.id === on ? ' sel' : '') + (labOf(r, f, c) ? ' lab-' + labOf(r, f, c) : ''), style: pos(at[c.id]), 'data-id': c.id}, h('i', {}, candTag(c)))));   // 第 12 輪：照樣算的「看不出來」不畫淡
}
// 一次掃描自己的記號用字母（A、B、C…）：整張卡合起來的記號用數字，兩種號碼指的地方不一樣，不能長得一樣
function candTag(c) {
  let n = c.rank, t = '';
  if (!(n >= 1)) return '';
  while (n > 0) { n -= 1; t = String.fromCharCode(65 + (n % 26)) + t; n = Math.floor(n / 26); }
  return t;
}

function bowAt(d, side) {
  const c = ((d.geom || {}).edge_curve || {})[side];
  return c && c.offset_mm ? c.offset_mm[Math.floor(c.offset_mm.length / 2)] : 0;
}

function adjLayer(d, g, pxPerMm) {
  // 調整框線模式：四個外角（圓點）+ 四條印刷框線。外緣畫成「兩個角的連線 + 自動量到的彎曲量」
  g.replaceChildren();
  const a = S.adj, c = a.corners, r = 15 / pxPerMm;
  const bow = {top: [0, -bowAt(d, 'top')], right: [bowAt(d, 'right'), 0], bottom: [0, bowAt(d, 'bottom')], left: [-bowAt(d, 'left'), 0]};
  let path = 'M' + c[0][0] + ' ' + c[0][1];
  ['top', 'right', 'bottom', 'left'].forEach((s, i) => {
    const p = c[i], q = c[(i + 1) % 4];
    path += 'Q' + ((p[0] + q[0]) / 2 + 2 * bow[s][0]) + ' ' + ((p[1] + q[1]) / 2 + 2 * bow[s][1]) + ' ' + q[0] + ' ' + q[1];
  });
  g.append(svg('path', {class: 'edge man', d: path}));
  const l = a.lines;
  g.append(svg('rect', {class: 'frame man', x: l.left, y: l.top, width: l.right - l.left, height: l.bottom - l.top}));
  c.forEach((p) => g.append(svg('circle', {class: 'handle', cx: p[0], cy: p[1], r})));
  const grip = (x, y) => g.append(svg('rect', {class: 'handle', x: x - r * 0.7, y: y - r * 0.7, width: r * 1.4, height: r * 1.4}));
  grip(l.left, H_MM / 2); grip(l.right, H_MM / 2); grip(W_MM / 2, l.top); grip(W_MM / 2, l.bottom);
}

// ---------------------------------------------------------------- 活的卡片：掃光影片的真實畫面
// /api/scan/<id>/relight/<面>/：manifest.json + 00–23.jpg（伺服器在判定寫好以後才在背景做；還沒做好時回 202）。
// 每一格都是影片裡真的畫面，已經轉正（12 px/mm，和其他轉正圖同一個原點）。「光在哪裡」「某一處在哪一格最明顯（peaks）」是推算的。
// 拖、傾斜、導覽、抽屜裡的曲線，全部只是在選「現在給你看哪一格」。包還沒好或不能用時，頁面和以前一樣只有照片。

const PACKS = {};
const PACK_WAIT_MS = 4000, PACK_WAIT_MAX = 150;     // 包還在做：每 4 秒問一次，最多 10 分鐘（問不到也不算做不成：伺服器回 202 就是還在做）
const PACK_NET_MAX = 5;                              // 連不上 Mac（Wi-Fi 晃一下）：每 4 秒再問，連續 5 次都連不上才停（停了也不算做不成）
// 這一次掃描還在畫面上：結果頁（#/scan/<id>），或卡片細節選了這一次（#/card/<卡>/d/<分頁>/<id>，換分頁只換網址）。
// 第 7e 輪修正：以前只認結果頁的網址，在卡片細節裡第一次問到 202（還在做）就當成離開了，接著寫「影片畫面沒有做成」
const onScan = (id) => location.hash === '#/scan/' + id || !!(S.detail && S.detail.sid === id);

function loadPack(r, f) {
  const key = r.id + '|' + r.seconds + '|' + f;
  if (PACKS[key]) return PACKS[key];
  // 第 27 輪：只留正在看的這一次。一面 24 張解開的圖約 81 MB，以前每看一張卡的細節就多留兩面：看 16 張 1.3 GB，iOS 會把整頁關掉
  for (const [k, old] of Object.entries(PACKS)) {
    if (k.startsWith(r.id + '|' + r.seconds + '|')) continue;
    delete PACKS[k];
    old.gone = true;                                    // 還在載的：停下來，晚到的那幾張也丟掉
    old.subs.clear();
    old.imgs.forEach((im) => im.close && im.close());   // 不等瀏覽器自己收：它不急，圖卻很大
    old.imgs = []; old.loaded = 0;
  }
  const p = PACKS[key] = {rid: r.id, face: f, m: null, imgs: [], n: 0, loaded: 0, err: null, pending: false, done: false, subs: new Set()};
  PACK_FAILED.delete(r.id + '|' + f);                   // 重新載：先當成還在做
  const emit = () => p.subs.forEach((fn) => fn(p));
  if (!hasVideo(r, f)) {                                // 這一面沒有掃光影片（或照片糊了沒用影片）：不去要 manifest（只會拿到 404）
    p.err = (r.faces[f] || {}).damage_checked === false ? '照片糊了，影片畫面沒有做' : '這一面沒有掃光影片'; p.done = true; p.ready = Promise.resolve(null);
    return p;
  }
  const manifest = async () => {
    for (let i = 0, nets = 0; ; i++) {
      let res;
      try { res = await fetch(packUrl(r, f, 'manifest.json')); } catch (e) {
        if (++nets >= PACK_NET_MAX || p.gone || !onScan(r.id)) throw 'net';
        await new Promise((ok) => setTimeout(ok, PACK_WAIT_MS));
        continue;
      }
      nets = 0;
      if (res.status !== 202) { p.pending = false; return res.ok ? res.json() : Promise.reject(res.status); }
      if (!p.pending) { p.pending = true; emit(); }
      if (i >= PACK_WAIT_MAX || p.gone || !onScan(r.id)) throw 'gone';   // 離開這一頁、或問太久了：不再問（還是「還在做」，下次打開再問）
      await new Promise((ok) => setTimeout(ok, PACK_WAIT_MS));
    }
  };
  p.ready = manifest()
    .then((m) => {
      if (p.gone) throw 'gone';
      p.m = m;
      if (!m.usable || !(m.frames || []).length) { p.err = '影片畫面做不成：' + (m.why_unusable || '格數不夠'); return null; }
      p.n = m.frames.length;
      emit();
      // 一格一格載（同時 3 張）。createImageBitmap 在背景解碼好再算「載好了」，拖的時候才不會卡
      let next = 0, active = 0;
      const v = r.seconds + '&p=' + String(m.seconds || '') + '-' + String(m.pack_bytes || '');   // p：同一次計算重做的包，網址也要換
      const one = (url) => (window.createImageBitmap
        ? fetch(url).then((res) => (res.ok ? res.blob() : Promise.reject(res.status))).then((b) => createImageBitmap(b))
        : new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = no; im.src = url; }));
      return new Promise((done) => {
        const pump = () => {
          while (!p.gone && active < 3 && next < p.n) {
            const k = next++;
            active++;
            const fin = (im) => { if (im && p.gone) { if (im.close) im.close(); } else if (im) { p.imgs[k] = im; p.loaded++; } active--; emit(); if ((p.gone || next >= p.n) && !active) done(); else pump(); };
            const url = packUrl(r, f, m.frames[k].file, v);
            one(url).then(fin, () => { fin(null); recomputed(url); });
          }
        };
        pump();
      });
    })
    .catch((e) => {
      if (e === 'gone') { if (PACKS[key] === p) delete PACKS[key]; p.wait = true; p.err = '影片畫面還在做，好了再打開這一頁就能拖光'; return; }   // 不是做不成：提示照舊（還在做）
      if (e === 'net') { if (PACKS[key] === p) delete PACKS[key]; p.wait = true; p.err = '連不上 Mac，影片畫面等一下再載：回到這一頁會再試'; return; }   // 也不是做不成（第 7e 輪審查）
      p.err = e === 404 ? '這一面沒有掃光影片' : '讀不到這一面的影片畫面';
    })
    .finally(() => {
      p.done = true;
      const ok = p.n && p.loaded && !p.err;
      if (p.wait || p.gone) { emit(); return; }                    // 還在做（伺服器一直回 202）、換去看別次了：不能寫成做不成
      if (!ok && hasVideo(r, f)) PACK_FAILED.add(r.id + '|' + f);   // 做不成、載不到、一格都沒載到：長的提示不能留著
      if (S.r && S.r.id === r.id) refreshTips(f, ok ? SHORT_TIP : gradedOf(r) ? GRADED_NOPACK : NOPACK_TIP);   // 已經鑑定過的：不叫人重拍
      emit();
    });
  return p;
}

function cardClip(outline) {
  // 卡片自己的輪廓（往外 0.3 mm）：圖和影片畫面只露出卡片，轉正圖四周那 1 mm 的背景不顯示
  if (!outline || outline.length < 3) return '';
  const cx = W_MM / 2, cy = H_MM / 2, push = 0.3;
  return 'polygon(' + outline.map(([x, y]) => {
    const dx = x - cx, dy = y - cy, l = Math.hypot(dx, dy) || 1;
    return ((x + dx / l * push + 1) / VB_W * 100).toFixed(2) + '% ' + ((y + dy / l * push + 1) / VB_H * 100).toFixed(2) + '%';
  }).join(',') + ')';
}

function landStamp(again) {
  // 判定章「蓋一下」：光掃過一次以後、導覽結束時。章本來就一直在，這只是動畫
  const st = document.querySelector('.verdict .stamp');
  if (!st || !again || reduced()) return;
  st.classList.remove('landed');
  void st.offsetWidth;
  st.classList.add('landed');
}

const LIVE_HINT = 'alive.hint.v1';

function exhibitBox(r, f) {
  const d = r.faces[f];
  if (!d.views.includes(S.view)) S.view = 'original';
  const Z = {s: 1, x: 0, y: 0};
  const clip = S.adj ? '' : cardClip(d.outline);                  // 調整框線時要看得到卡外，才拖得準
  let hi = !!S.adj;                                                // 30 px/mm 的原圖載了沒（第一屏先用 12 px/mm 的 still，放大時才載）
  const viewSrc = (v) => imgUrl(r, f, v === 'original' && !hi ? 'still' : v);
  const img = h('img', {src: viewSrc(S.view), alt: FACE[f] + '的卡片照片（' + (VIEW[S.view] || S.view) + '）', draggable: 'false', style: clip ? 'clip-path:' + clip : null});
  const canvas = h('canvas', {class: 'live', width: 781, height: 1081, 'aria-hidden': 'true', style: clip ? 'clip-path:' + clip : null});
  const ctx = canvas.getContext('2d');
  const adj = svg('svg', {viewBox: '-1 -1 ' + VB_W + ' ' + VB_H, preserveAspectRatio: 'none', class: 'adj', 'aria-hidden': 'true'});
  const stage = h('div', {class: 'ex-stage'}, img, canvas);
  const hint = h('div', {class: 'live-hint', hidden: true, 'aria-hidden': 'true'}, h('i', {}), '左右拖，光會動');
  const box = h('div', {class: 'ex-box' + (S.view === 'sweep' ? ' view-sweep' : ''), role: 'group',
    'aria-label': FACE[f] + '的卡片。左右拖過卡片，光會跟著走；點記號看那一個候選；兩指放大，點兩下放大或縮回。'}, stage, hint);
  const loupe = h('div', {class: 'loupe', hidden: true, 'aria-hidden': 'true'});
  const fitBtn = h('button', {class: 'ex-fit', 'aria-label': '看整張', onclick: () => fit()}, icon('fit'), '看整張');
  const cs = d.ok && d.zones ? cornerStatus(d, r, f) : null;
  const mount = h('div', {class: 'ex-mount'}, box, h('div', {class: 'ex-card-edge'}, cropCorners(cs)), loupe, fitBtn,
    cs ? h('span', {class: 'sr'}, Object.values(cs).map((x) => x.text).join('；')) : null);
  let lines = null, pins = null, at = {}, pack = null;
  const L = {t: 0, target: 0, raf: 0, shown: -1, on: true, anim: null, started: false};
  const ready = () => !!(pack && pack.n && L.started);
  const visible = () => ready() && L.on && S.view === 'original' && !S.adj && !S.rep && !(S.sel && !S.tour);
  const base = () => (box.clientWidth || 260) / VB_W;              // 沒放大時，螢幕上 1 mm 是幾個點

  // ---- 光：t = 第幾格（可以是小數，兩格中間就交叉淡入）
  const nearest = (k) => {
    for (let dd = 0; dd < pack.n; dd++) { if (pack.imgs[k + dd]) return pack.imgs[k + dd]; if (pack.imgs[k - dd]) return pack.imgs[k - dd]; }
    return null;
  };
  const glow = () => {
    if (!pins) return;
    const pk = (pack && pack.m && pack.m.peaks) || {}, on = visible();
    for (const el of pins.children) {
      const q = pk[el.dataset.id];
      const g = on && q && q.frame != null ? clamp(1 - Math.abs(L.t - q.frame) / 1.25, 0, 1) : 0;
      el.style.setProperty('--glow', g.toFixed(2));
      el.classList.toggle('lit', g > 0.5);
    }
  };
  const paint = () => {
    if (!ready()) return;
    const i0 = Math.floor(L.t), fr = L.t - i0, a = nearest(i0), b = fr > 0.02 && i0 + 1 < pack.n ? pack.imgs[i0 + 1] : null;
    if (a) {
      ctx.globalAlpha = 1;
      ctx.drawImage(a, 0, 0, canvas.width, canvas.height);
      if (b) { ctx.globalAlpha = fr; ctx.drawImage(b, 0, 0, canvas.width, canvas.height); }
    }
    glow();
    const k = Math.round(L.t);
    if (k !== L.shown) { L.shown = k; caption(); }
    for (const fn of S.lightSubs) fn(L.t, pack);
  };
  const tick = (now) => {
    L.raf = 0;
    if (L.anim) {
      const u = clamp((now - L.anim.t0) / L.anim.ms, 0, 1), e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      L.t = L.target = L.anim.from + (L.anim.to - L.anim.from) * e;
      if (u >= 1) { const cb = L.anim.done; L.anim = null; if (cb) cb(); }
    } else {
      const dd = L.target - L.t;
      L.t = Math.abs(dd) < 0.003 || reduced() ? L.target : L.t + dd * 0.28;
    }
    paint();
    if (L.anim || L.t !== L.target) L.raf = requestAnimationFrame(tick);
  };
  const kick = () => { if (!L.raf) L.raf = requestAnimationFrame(tick); };
  const setT = (t) => { if (!ready()) return; L.anim = null; L.target = clamp(t, 0, pack.n - 1); kick(); };
  // 手指和陀螺儀照「格數」平均分（光在影片裡走得不平均），光真正在哪裡照樣寫在卡片下面那一行
  const tFromU = (u) => clamp(u, 0, 1) * (pack.n - 1);
  const peakOf = (id) => (pack && pack.m && pack.m.peaks && pack.m.peaks[id]) || null;
  const restFrame = () => {
    // 停在「最嚴重的那個問題推算起來最容易看到」的那一格；這一面沒有的話，停在整張卡反光最少的那一格
    for (const x of verdictOf(r).reasons) {
      for (const id of x.ids || []) {
        const k = findCand(r, id, x.face);
        if (!k || k.face !== f) continue;
        const q = peakOf(id);
        if (q && q.frame != null) return q.frame;
      }
    }
    const fr = pack.m.frames;
    return fr.reduce((bi, x, i) => (x.light_amount < fr[bi].light_amount ? i : bi), 0);
  };
  const showHint = () => {
    try { if (localStorage.getItem(LIVE_HINT)) return; localStorage.setItem(LIVE_HINT, '1'); } catch (e) { /* 私密瀏覽：每次都提示 */ }
    hint.hidden = false;
    clearTimeout(hint._t);
    hint._t = setTimeout(() => { hint.hidden = true; }, 5000);
  };
  const vis = () => { canvas.classList.toggle('on', visible()); mount.classList.toggle('is-live', visible()); glow(); drawNote(); };
  const start = () => {
    if (L.started || !pack || !pack.n || !(pack.loaded === pack.n || (pack.done && pack.loaded > 0))) return;   // 有幾格壞掉也照樣開始，用最近的那一格
    const sz = pack.m.size_px;
    if (sz && sz.length === 2) { canvas.width = sz[0]; canvas.height = sz[1]; }
    L.started = true;
    vis();
    if (S.introDone || reduced() || S.tour || S.sel) { L.t = L.target = restFrame(); paint(); caption(); return; }
    S.introDone = true;                                            // 只在結果打開時亮一次；章一開始就在，光掃過以後再「蓋一下」
    L.t = 0;
    L.anim = {from: 0, to: pack.n - 1, t0: performance.now(), ms: 1900, done: () => { setT(restFrame()); landStamp(true); showHint(); }};
    kick();
  };

  // ---- 卡片下面那一行：現在看到的是什麼
  const capMain = h('b', {}), capSub = h('small', {});
  const capBtn = h('button', {class: 'live-cap', type: 'button', onclick: () => {
    if (!ready()) return;
    if (S.view !== 'original') { pickView('original'); return; }
    L.on = !L.on; vis(); caption();
  }}, h('i', {class: 'live-dot', 'aria-hidden': 'true'}), h('span', {}, capMain, capSub));
  const caption = () => {
    let a, b, st = 'wait';
    if (S.adj || S.rep) { a = '照片'; b = (S.adj ? '調整框線' : '補報') + '時只看照片'; st = 'off'; }
    else if (!pack) { a = '照片'; b = '影片畫面等一下就來'; }
    else if (pack.err) { a = '照片'; b = pack.err; st = 'off'; }
    else if (pack.pending) { a = '照片'; b = '影片畫面還在做，好了就能左右拖光'; }
    else if (!L.started) { a = '照片'; b = '載入影片畫面 ' + pack.loaded + ' / ' + (pack.n || 24); }
    else if (S.view !== 'original') { a = '現在看的是「' + (VIEW[S.view] || S.view) + '」'; b = '點這裡換回影片畫面'; st = 'off'; }
    else if (!L.on) { a = '現在是照片'; b = '點這裡換回影片畫面'; st = 'off'; }
    else {
      const k = Math.round(L.t), x = pack.m.frames[k];
      a = '影片裡的真實畫面・左右拖換光' + (x.card_outside_video > 0.001 ? '・灰＝沒拍到' : '');
      const ax = ((pack.m.axis || {}).name || '+y').slice(-1), at = (x.light_mm || [])[ax === 'x' ? 0 : 1];
      b = '第 ' + String(k + 1).padStart(2, '0') + '/' + pack.n + ' 格・' + (x.light_band_seen === false || at == null ? '這格看不到光帶'
        : '光大約在離' + (ax === 'x' ? '左邊 ' : '上邊 ') + Math.round(at) + ' mm');
      st = 'live';
    }
    capMain.textContent = a; capSub.textContent = b;
    capBtn.className = 'live-cap s-' + st;
    capBtn.disabled = !ready();
    capBtn.setAttribute('aria-label', a + '。' + b);
  };
  caption();
  // 這一面有幾格看不到集中的光帶（閃膜整片在反光）：直接在畫面上說
  const packNote = h('p', {class: 'live-note', hidden: true});
  const drawNote = () => {
    const hid = pack && pack.m && pack.m.quality ? pack.m.quality.light_band_hidden_frames || [] : [];
    packNote.hidden = !(hid.length && ready());
    packNote.textContent = hid.length ? '這一面有 ' + hid.length + ' 格看不到集中的光帶（閃膜整片在反光），拖過那幾格會一亮一暗，那幾格不寫光在哪裡。' : '';
  };

  const apply = () => {
    const bw = box.clientWidth, bh = box.clientHeight;
    Z.s = clamp(Z.s, 1, 16);
    if (Z.s <= 1.001) { Z.s = 1; Z.x = 0; Z.y = 0; } else {
      Z.x = clamp(Z.x, bw * 0.15 - bw * Z.s, bw * 0.85);
      Z.y = clamp(Z.y, bh * 0.15 - bh * Z.s, bh * 0.85);
      upgrade();
    }
    stage.style.transform = 'translate(' + Z.x + 'px,' + Z.y + 'px) scale(' + Z.s + ')';
    stage.style.setProperty('--k', 1 / Z.s);
    stage.classList.toggle('near', Z.s >= 2.5);
    mount.classList.toggle('zoomed', Z.s > 1.01);
    if (S.adj && S.adj.face === f) adjLayer(d, adj, base() * Z.s); else adj.replaceChildren();
    // 上下滑一律交給瀏覽器捲頁面；左右拖才換光。放大或調整框線時，手指是在拖圖或拖線
    box.style.touchAction = Z.s > 1.01 || S.adj ? 'none' : 'pan-y';
  };
  const upgrade = () => {
    if (hi) return;
    hi = true;
    loadImg(imgUrl(r, f, 'original'), (n) => { if (S.view === 'original') img.src = n.src; });
  };
  const draw = () => {
    at = pinLayout(d.candidates || [], base());
    const a = overlay(d, f, at, 1 / (base() * Z.s)), p = pinsLayer(r, d, f, at);
    if (lines) lines.replaceWith(a); else stage.append(a);
    if (pins) pins.replaceWith(p); else stage.append(p);
    if (!adj.parentNode) stage.append(adj);
    lines = a; pins = p;
    apply();
    vis();
  };
  const glide = () => {
    if (reduced()) return;
    stage.classList.add('glide');
    clearTimeout(stage._t);
    stage._t = setTimeout(() => stage.classList.remove('glide'), 380);
  };
  const focus = (c) => {
    // 把這一個候選移到「卡片露出來的那一塊」（底部抽屜或導覽列上面）的正中間，再放大
    const rect = box.getBoundingClientRect(), cover = [...document.querySelectorAll('#sheet,#tour')].find((x) => !x.hidden);
    const sheetTop = cover ? window.innerHeight - cover.offsetHeight : window.innerHeight;   // 用版面高度，不受滑進來的動畫影響
    const top = Math.max(rect.top, 0), bottom = Math.min(rect.bottom, sheetTop);
    const ok = bottom - top > 80;
    const visH = ok ? bottom - top : rect.height;
    const cy = (ok ? (top + bottom) / 2 : (rect.top + rect.bottom) / 2) - rect.top;
    const b = base(), edgy = c.x_mm < 8 || c.x_mm > W_MM - 8 || c.y_mm < 8 || c.y_mm > H_MM - 8;
    // 導覽看的是 12 px/mm 的影片畫面，不放太大；角和邊最多 3 倍，旁邊留得下卡外
    Z.s = clamp(Math.min(box.clientWidth, visH) / (Math.max(c.w_mm, c.h_mm, 2.5) * 6 * b), 2.5, S.tour ? (edgy ? 3 : 4.5) : 8);
    Z.x = box.clientWidth / 2 - (c.x_mm + 1) * b * Z.s;
    Z.y = cy - (c.y_mm + 1) * b * Z.s;
    // 角落的候選不要硬放在正中間：卡片的邊貼住看得到的那一塊的邊；導覽時卡外可以露出 5 mm（深色底），角才不會被擠到最邊上切掉
    const wTop = top - rect.top, wBot = (ok ? bottom : rect.bottom) - rect.top, out = S.tour ? 5 : 0;
    Z.x = clamp(Z.x, box.clientWidth - (W_MM + 1 + out) * b * Z.s, (out - 1) * b * Z.s);
    Z.y = clamp(Z.y, wBot - (H_MM + 1 + out) * b * Z.s, wTop + (out - 1) * b * Z.s);
    if (S.tour && !reduced() && mount.classList.contains('zoomed')) {
      // 導覽換站：淡出、換位置、淡入，不要在放大的狀態下整張甩過去
      stage.classList.add('swap');
      clearTimeout(stage._s);
      stage._s = setTimeout(() => { draw(); stage.classList.remove('swap'); }, 170);
      return;
    }
    glide();
    draw();
  };
  const fit = () => { Z.s = 1; glide(); draw(); };
  const toMm = (e) => {
    const rect = box.getBoundingClientRect();
    return [(e.clientX - rect.left - Z.x) / Z.s / base() - 1, (e.clientY - rect.top - Z.y) / Z.s / base() - 1];
  };
  const zoomTo = (cx, cy, s) => { const k = s / Z.s; Z.x = cx - (cx - Z.x) * k; Z.y = cy - (cy - Z.y) * k; Z.s = s; glide(); draw(); };
  const hit = (e) => {
    // 點到哪一個記號（看編號牌和候選本身，哪個近算哪個）；手指大，給 22 點的範圍。擠在一起的用抽屜的上一個／下一個走過去。
    if (!S.marks || S.adj) return null;
    const [mx, my] = toMm(e), reach = 22 / (base() * Z.s);
    let best = null, bd = reach;
    const off = foldedDust(r, f), lab = labelsOf(r, f), on = S.sel && S.sel.face === f ? S.sel.id : null;   // 和 pinsLayer 畫出來的同一組
    for (const c of (d.candidates || []).filter((x) => !off.has(x.id) || x.id === on || lab[x.id])) {
      const p = at[c.id], dist = Math.min(Math.hypot(p[0] - mx, p[1] - my), Math.hypot(c.x_mm - mx, c.y_mm - my));
      if (dist < bd) { bd = dist; best = c; }
    }
    return best;
  };
  // 調整框線：手指附近有沒有把手
  const grab = (e) => {
    const [mx, my] = toMm(e), reach = 30 / (base() * Z.s), a = S.adj;
    let best = null, bd = reach;
    a.corners.forEach((p, i) => { const dist = Math.hypot(p[0] - mx, p[1] - my); if (dist < bd) { bd = dist; best = {corner: i}; } });
    if (best) return best;
    for (const [s, dist] of [['left', Math.abs(mx - a.lines.left)], ['right', Math.abs(mx - a.lines.right)],
      ['top', Math.abs(my - a.lines.top)], ['bottom', Math.abs(my - a.lines.bottom)]]) {
      if (dist < bd) { bd = dist; best = {line: s}; }
    }
    return best;
  };
  const showLoupe = (e, mm) => {
    const rect = box.getBoundingClientRect(), fx = e.clientX - rect.left, fy = e.clientY - rect.top;
    const m = Math.min(LOUPE_ZOOM, 24 / Z.s), scale = base() * Z.s * m;
    if (loupe.hidden) loadImg(imgUrl(r, f, S.view));
    loupe.hidden = false;
    loupe.style.left = clamp(fx - LOUPE / 2, 0, box.clientWidth - LOUPE) + 'px';
    loupe.style.top = (fy > LOUPE + 70 ? fy - LOUPE - 60 : fy + 60) + 'px';
    loupe.style.backgroundImage = 'url("' + imgUrl(r, f, S.view) + '")';
    loupe.style.backgroundSize = (VB_W * scale) + 'px ' + (VB_H * scale) + 'px';
    loupe.style.backgroundPosition = (LOUPE / 2 - (mm[0] + 1) * scale) + 'px ' + (LOUPE / 2 - (mm[1] + 1) * scale) + 'px';
  };
  const P = new Map();
  let moved = false, lastTap = 0, drag = null, scrub = false;
  box.addEventListener('pointerdown', (e) => {
    if (S.tour) stopTour('keep');                                   // 導覽中碰卡片 = 你要自己看，導覽讓開
    try { box.setPointerCapture(e.pointerId); } catch (err) { /* 合成的事件沒有真的指標 */ }
    P.set(e.pointerId, {x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, t0: L.target});
    moved = false; scrub = false;
    drag = S.adj && P.size === 1 ? grab(e) : null;
    if (drag) e.preventDefault();
  });
  box.addEventListener('pointermove', (e) => {
    const p = P.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    if (drag && P.size === 1) {
      const k = DRAG_GAIN / (base() * Z.s), a = S.adj;
      let pos;
      if (drag.corner != null) {
        const c = a.corners[drag.corner];
        c[0] += dx * k; c[1] += dy * k; pos = c;
      } else if (drag.line === 'left' || drag.line === 'right') {
        a.lines[drag.line] += dx * k; pos = [a.lines[drag.line], toMm(e)[1]];
      } else {
        a.lines[drag.line] += dy * k; pos = [toMm(e)[0], a.lines[drag.line]];
      }
      showLoupe(e, pos);
    } else if (P.size === 1) {
      if (Z.s > 1.01) { Z.x += dx; Z.y += dy; if (Math.abs(dx) + Math.abs(dy) > 2) moved = true; }
      else if (visible() && (scrub || (Math.abs(e.clientX - p.x0) > 6 && Math.abs(e.clientX - p.x0) > Math.abs(e.clientY - p.y0)))) {
        // 一開始橫著動才算拖光：往右拖光往後走，拖過整張卡寬 = 走完全部的格
        scrub = moved = true;
        hint.hidden = true;
        S.dragAt = performance.now();
        setT(p.t0 + (e.clientX - p.x0) / Math.max(box.clientWidth, 1) * (pack.n - 1));
      } else if (Math.abs(dx) + Math.abs(dy) > 2) moved = true;
    } else if (P.size === 2) {
      const o = [...P.entries()].find(([pid]) => pid !== e.pointerId)[1], rect = box.getBoundingClientRect();
      const d0 = Math.hypot(p.x - o.x, p.y - o.y), d1 = Math.hypot(e.clientX - o.x, e.clientY - o.y);
      const cx = (e.clientX + o.x) / 2 - rect.left, cy = (e.clientY + o.y) / 2 - rect.top;
      const s = clamp(Z.s * d1 / Math.max(d0, 1), 1, 16), k = s / Z.s;
      Z.x = cx - (cx - Z.x) * k + dx / 2; Z.y = cy - (cy - Z.y) * k + dy / 2; Z.s = s;
      moved = true;
    }
    p.x = e.clientX; p.y = e.clientY;
    if (!scrub) apply();
  });
  const up = (e) => {
    if (!P.delete(e.pointerId)) return;
    if (drag) { drag = null; loupe.hidden = true; return; }
    if (moved) { if (!P.size) draw(); return; }
    if (P.size) return;
    const now = Date.now(), rect = box.getBoundingClientRect();
    if (S.rep) {                                                    // 補報：點一下就是放在這裡；第一次點順便放大，看得到放得準不準，再點一次就移過去
      const [x, y] = toMm(e);
      if (x < -0.5 || y < -0.5 || x > W_MM + 0.5 || y > H_MM + 0.5) { toast('點到卡片外面了，再點一次卡片上的位置'); return; }
      Object.assign(S.rep, {x, y});
      if (Z.s < 3) zoomTo(e.clientX - rect.left, e.clientY - rect.top, 4); else draw();
      S.drawFoot();
      return;
    }
    const c = hit(e);
    if (c) { lastTap = 0; openSheet({face: f, id: c.id}); return; }
    if (now - lastTap < 320) { zoomTo(e.clientX - rect.left, e.clientY - rect.top, Z.s > 1.5 ? 1 : 4); lastTap = 0; return; }
    lastTap = now;
  };
  box.addEventListener('pointerup', up);
  box.addEventListener('pointercancel', (e) => {                    // 瀏覽器接手捲頁面：不算點了一下
    P.delete(e.pointerId);
    if (drag) { drag = null; loupe.hidden = true; }
    if (moved && !P.size) draw();
  });
  let firstLoad = true;
  img.addEventListener('load', () => {
    draw();
    if (!firstLoad) return;
    firstLoad = false;
    if (S.adj) return;
    if (!onScan(r.id)) return;   // 照片到的時候人已經在看別次了：不載。載了會把正在看的那一次的影片畫面放掉（第 27 輪檢查）
    // 照片畫好以後才開始載影片畫面，第一屏不等它
    pack = loadPack(r, f);
    const onPack = (p) => { caption(); if (p.err) return; start(); };
    pack.subs.add(onPack);
    onPack(pack);
  });
  setTimeout(draw, 0);

  // 卡片右邊的直排：標記開關＋各種圖
  const rail = h('div', {class: 'rail', role: 'tablist', 'aria-label': '換一張圖看', 'aria-orientation': 'vertical'});
  const pickView = (v) => {
    S.view = v;
    box.classList.toggle('view-sweep', v === 'sweep');
    loadImg(viewSrc(v), (next) => { img.src = next.src; img.alt = FACE[f] + '的卡片照片（' + (VIEW[v] || v) + '）'; });   // 先載好再換，位置和放大倍率不變
    if (v === 'original') L.on = true;
    drawRail(); drawHint(); vis(); caption();
  };
  const drawRail = () => put(rail,
    h('button', {class: 'rail-marks' + (S.marks ? ' on' : ''), 'aria-pressed': S.marks ? 'true' : 'false', 'aria-label': S.marks ? '把記號關掉' : '把記號打開',
      onclick: () => { S.marks = !S.marks; drawRail(); draw(); }}, icon(S.marks ? 'eye' : 'eyeoff')),
    d.views.map((v) => h('button', {class: 'rail-v' + ((VIEW[v] || v).length > 2 ? ' long' : '') + (v === S.view ? ' on' : ''), role: 'tab', 'aria-selected': v === S.view ? 'true' : 'false', 'aria-label': VIEW[v] || v, onclick: () => pickView(v)},
      h('span', {}, VIEW[v] || v))));
  const exHint = h('p', {class: 'ex-hint'});
  const drawHint = () => {
    exHint.textContent = S.view === 'sweep' ? '掃光：越紅越黃 = 表面在那裡有起伏；藍色 = 反光沒掃到或是閃膜，機器沒判（換回「原圖」左右拖光，可以在影片畫面裡自己看）。這張圖上的傷痕記號改成白底。' : '';
    exHint.hidden = S.view !== 'sweep';
  };
  drawRail(); drawHint();
  const tourBtn = h('button', {class: 'btn tour-btn', type: 'button', onclick: () => startTour()}, icon('play'), '帶我看一遍');
  const node = h('div', {class: 'exhibit'}, h('div', {class: 'ex-row'}, mount, rail),
    S.adj ? null : h('div', {class: 'live-bar'}, capBtn, tourBtn), packNote, exHint);
  const light = {
    ready, peakOf,
    frame: (k) => { if (ready() && k != null) setT(k); },
    stopIntro: () => { if (L.anim) { L.anim = null; L.target = L.t; } },   // 導覽一開始就把開場的光掃停掉（不然開場結束時會把光和畫面拉走）
    setU: (u) => { if (ready()) setT(tFromU(u)); return ready() ? Math.round(L.target) : null; },
    t: () => L.t,
    pack: () => pack,
    when: (fn) => {                                                 // 影片畫面好了（或確定沒有）再做
      const settled = () => ready() || (pack && pack.err);
      if (settled()) { fn(); return; }
      let fired = false;
      const once = () => { if (!fired && settled()) { fired = true; pack.subs.delete(once); fn(); } };
      const wait = () => { if (S.ex && S.ex.light !== light) return; if (pack) { pack.subs.add(once); once(); } else setTimeout(wait, 60); };   // 包可能早就載好了：先自己看一次
      wait();
    },
  };
  return {node, draw, focus, fit, box, face: f, light, vis, upgrade};
}

// 給 app 外殼（之後的原生 App）用：用陀螺儀推光。u = 0 是光在卡片最上面那一格、1 是最下面那一格。回傳現在要顯示第幾格。
window.setLight = (u) => (S.ex && S.ex.light ? S.ex.light.setU(Number(u)) : null);
if ('DeviceOrientationEvent' in window && typeof DeviceOrientationEvent.requestPermission !== 'function') {
  // 不用先問權限的瀏覽器（Android Chrome）：卡片往前後傾，光就上下走。iOS Safari 要先問，這裡不跳權限框，留給原生 App 呼叫 setLight。
  window.addEventListener('deviceorientation', (e) => {
    if (e.beta == null || !S.ex || S.tour || S.sel || S.adj) return;
    if (S.dragAt && performance.now() - S.dragAt < 2500) { S.tiltBase = e.beta; return; }   // 剛用手指拖過：以現在的角度當新的中間
    if (S.tiltBase == null) S.tiltBase = e.beta;
    const u = 0.5 + (e.beta - S.tiltBase) / 40;
    if (Math.abs(e.beta - S.tiltBase) > 1.5) window.setLight(clamp(u, 0, 1));
  });
}

// ---------------------------------------------------------------- 四角特寫（30 px/mm 的原圖切的，卡外塗灰；伺服器 img/<面>_corner_<角>.jpg）

const CORNER_AT = {TL: [3, 3], TR: [W_MM - 3, 3], BR: [W_MM - 3, H_MM - 3], BL: [3, H_MM - 3]};
const CORNER_WORD = {dmg: '疑似磨白', weak: '很弱', unk: '沒檢查', ok: '沒看到問題', seen: '有一點白', slab: '隔著盒子，只供參考', faint: '你看不出來'};

function cornerWindow(r, f, k, outline) {
  // 10 × 10 mm 的窗（卡外 1 mm + 卡內 9 mm）。裡面放一層整張卡大小的底，用卡片輪廓裁，卡外不露出來
  const left = k === 'TL' || k === 'BL', top = k === 'TL' || k === 'TR', clip = cardClip(outline);
  const pos = (left ? 'left:0;' : 'right:0;') + (top ? 'top:0;' : 'bottom:0;');
  return h('span', {class: 'ct-layer', style: pos + 'width:' + (VB_W * 10) + '%;height:' + (VB_H * 10) + '%;' + (clip ? 'clip-path:' + clip : '')},
    h('img', {src: imgUrl(r, f, 'corner_' + k), alt: '', draggable: 'false', style: pos + 'width:' + (1000 / VB_W).toFixed(3) + '%'}));
}

function cornerBest(d, k) {
  return (d.candidates || []).filter((c) => c.class === 'damage' && c.zone === 'corner' && c.where === k).sort((a, b) => b.score - a.score)[0] || null;
}

function cornerStrip(r, f) {
  const d = r.faces[f];
  if (!d || !d.ok || !d.zones) return null;
  const cs = cornerStatus(d, r, f);
  const tile = (k) => {
    const st = cs[k];
    return h('button', {class: 'ctile k-' + st.k, type: 'button', 'aria-label': FACE[f] + st.text, onclick: () => openCorner(f, k)},
      h('span', {class: 'ct-win'}, cornerWindow(r, f, k, d.outline), h('i', {class: 'crop c-' + k + ' k-' + st.k, 'aria-hidden': 'true'})),
      h('span', {class: 'ct-lab'}, h('b', {}, CORNER[k].replace('角', '')),
        h('span', {class: 'ct-st'}, glyph(st.k === 'slab' ? 'ref' : st.k), (st.own ? OWN_WORD[st.own] : st.sure ? (st.nick ? '小缺口' : '磨白') : st.off ? OFF_WORD[st.off] : st.undec ? UNDEC_WORD[st.undec] : st.skip === FOIL_WHY ? '不能說乾淨' : CORNER_WORD[st.k]) + (st.k === 'unk' && st.skip && st.skip !== FOIL_WHY ? '・' + st.skip.replace('或閃膜擋住', '') : '')),
        st.score ? h('span', {class: 'ct-sc'}, '分數 ', h('em', {class: 'num'}, fix(st.score, 1))) : null));
  };
  const own = Object.values(cs).filter((x) => x.own === 'damage').length;
  const sure = Object.values(cs).filter((x) => x.sure && !x.nick).length - own, bad = Object.values(cs).filter((x) => x.k === 'dmg' && !x.sure).length;
  const nicks = Object.values(cs).filter((x) => x.nick).length, unds = Object.entries(UNDEC_WORD).map(([k, w]) => [Object.values(cs).filter((x) => x.undec === k).length, w]).filter(([n]) => n);
  const unk = Object.values(cs).filter((x) => x.k === 'unk'), tips = [...new Set(unk.map((x) => x.tip))];   // 第 15 輪：沒檢查的原因不一樣，能做的也不一樣：分開講
  // 第 7e 輪 L-5：分數只是上限時，這一面哪幾個角按了分數就確定，寫在最前面
  const firm = ceilCorners((r.verdict || {}).predicted).filter((x) => x.face === f && CORNER[x.where]).map((x) => CORNER[x.where]);
  return h('div', {class: 'cstrip'},
    h('p', {class: 'cs-head'}, h('b', {}, FACE[f] + '四個角'),
      d.in_slab ? h('small', {}, '隔著評級盒拍的：角上看到的白可能是塑膠上的灰塵、刮痕或反光，只供參考，不算磨白' + (unk.length ? '・' + unk.length + ' 個角沒檢查' : '')) : h('small', {}, (firm.length ? firm.join('、') + '按了分數就確定・' : '') + (sure ? sure + ' 個角磨白（照片上看得很清楚）・' : '') + (own ? own + ' 個角你說有白邊・' : '') + (nicks ? nicks + ' 個角的切邊有小缺口（' + NICK_HEDGE + '）・' : '') + (bad ? bad + ' 個角疑似磨白（還沒確認）・' : '') + unds.map(([n, w]) => n + ' 個角' + w + '（還沒確認）・').join('') + (tips.map((t) => unk.filter((x) => x.tip === t).length + ' 個角沒檢查' + (t ? '：' + t : '')).join('・') || 'PSA 10 要四個角都尖'))),
    h('div', {class: 'cs-row'}, ['TL', 'TR', 'BL', 'BR'].map(tile)));
}

function askBody(url, why, cur, video) {
  // 程式沒判的角：一句看什麼、程式為什麼判不了（伺服器那一句）、放大圖（只有卡片）、現在標了什麼。沒有一句叫人重拍。
  // 原因寫在圖上面（第 7d 輪審查：圖的下面和那一句被按鈕蓋住）。video：被反光擋住、有影片畫面的角，到影片畫面的按鈕、連結，或影片畫面本身（url 是 null）
  return [h('p', {class: 'ask-look'}, video ? ASK_GLARE_LOOK : ASK_LOOK),
    why ? h('p', {class: 'note ask-why'}, '程式在這裡判不了：' + why) : null,
    url ? h('div', {class: 'ask-img'}, cardImg([url], '角的放大圖')) : null, video || null,
    cur ? h('p', {class: 'note'}, '你標了：' + ASK_WORD[cur] + '。再按一次取消。') : null];
}
function askRow(cur, on) {
  // 有白邊（是傷）／沒有：亮著的再按一次 = 取消（on 收到同一個值，呼叫的地方送 null）
  const b = (v, cls, mark) => h('button', {class: 'btn pick ' + cls + (cur === v ? ' on' : ''), 'aria-pressed': String(cur === v), onclick: () => on(v)}, mark, ASK_WORD[v]);
  return h('div', {class: 'sh-act'}, b('damage', 'is', glyph('dmg')), b('not', 'not', icon('cross')));
}
async function setCorner(f, k, v) {
  // 一次掃描：你自己判這個角，存到伺服器（判定跟著重算）。伺服器不收（例如程式在這個角已經判過了）就照它的原因說
  const r = S.r, ask = askOf(r, f, k);
  try {
    const j = await api('/api/scan/' + r.id + '/label', {face: f, id: ask.key, value: ask.value === v ? null : v});
    show(labelRes(freshCard(j)));
    openCorner(f, k);
  } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); }
}
function openCorner(f, k, live) {
  // live：被反光擋住的角，按了「在影片畫面裡看這個角」：放大圖換成和候選抽屜一樣的照片／影片畫面對照，下面一條橫條拖光換格
  const r = S.r, d = r.faces[f], best = cornerBest(d, k), ask = askOf(r, f, k);
  if (best && !ask) { openSheet({face: f, id: best.id}); return; }
  // 這個角沒有候選：開一個只講這個角的抽屜
  stopTour('silent');
  if (S.adj || S.rep || f !== S.face) { S.adj = S.rep = null; S.face = f; S.view = 'original'; S.drawHero(); }
  S.sel = null;
  S.lightSubs.clear();
  const st = d.zones.corners[k], cs = cornerStatus(d, r, f)[k], sh = document.querySelector('#sheet'), glare = askGlare(r, f, ask);
  // 程式沒判、可以自己判的角，程式在那裡另外有記號（很弱的磨白、分不出來的點…）：自己判的抽屜裡留一個鈕開那個記號自己的抽屜（第 7e 輪）
  const own = ask ? (d.candidates || []).filter((c) => !c.owner && c.zone === 'corner' && c.where === k).sort((a, b) => b.score - a.score)[0] : null;
  document.documentElement.classList.add('sheet-open');
  if (window.scrollY > 0) window.scrollTo(0, 0);
  put(sh,
    h('div', {class: 'sh-head k-' + cs.k},
      h('span', {}), h('span', {class: 'badge b-' + (cs.k === 'ok' || cs.k === 'seen' || cs.k === 'slab' ? 'ok' : cs.k)}, glyph(cs.k === 'slab' ? 'ref' : cs.k)),
      h('div', {class: 'sh-title'}, h('b', {}, CORNER[k]), h('span', {}, FACE[f] + '・' + (cs.own ? OWN_WORD[cs.own] : cs.off ? OFF_WORD[cs.off] : cs.skip === FOIL_WHY ? '不能說乾淨' : CORNER_WORD[cs.k]))),
      h('span', {}), h('span', {}),
      h('button', {class: 'btn sq', 'aria-label': '關掉', onclick: closeSheet}, icon('close'))),
    ask ? [h('div', {class: 'sh-body ask'}, askBody(glare && live ? null : cornerUrl(r.id, f, k), ask.text, ask.value, !glare ? null
        : live ? h('div', {class: 'ask-video'}, spotPanes(r, f, {x_mm: ask.x_mm, y_mm: ask.y_mm, w_mm: 2, h_mm: 2}),
          h('input', {type: 'range', class: 'ask-scrub', min: 0, max: 100, value: 50, 'aria-label': '換光：左右拖', oninput: (e) => { if (S.ex) S.ex.light.setU(e.target.value / 100); }}))
        : h('button', {class: 'btn line wide', type: 'button', onclick: () => openCorner(f, k, true)}, icon('target'), '在影片畫面裡看這個角')),
        own ? h('button', {class: 'btn line wide ask-cand', type: 'button', onclick: () => openSheet({face: f, id: own.id})},
          '看程式找到的記號：' + own.kind_zh + (candTag(own) ? '（' + candTag(own) + '）' : ''), icon('chev')) : null),
      askRow(ask.value, (v) => setCorner(f, k, v))] : h('div', {class: 'sh-body'},
      h('div', {class: 'corner-big ctile k-' + cs.k}, h('span', {class: 'ct-win'}, cornerWindow(r, f, k, d.outline), h('i', {class: 'crop c-' + k + ' k-' + cs.k, 'aria-hidden': 'true'}))),
      h('p', {class: 'corner-say'}, cs.text),
      h('dl', {class: 'kv'},
        h('dt', {}, '量到的白'), h('dd', {class: cs.k === 'slab' ? null : 'num'}, cs.k === 'slab' ? '隔著盒子，不算' : st.whitened_mm > 0 ? fix(st.whitened_mm, 1) + ' mm' : '沒有'),
        st.judged_fraction != null ? [h('dt', {}, '判得到的部分'), h('dd', {class: 'num'}, pct(st.judged_fraction))] : null),
      h('p', {class: 'note'}, cs.k === 'unk' ? '這個角機器沒有判，不代表沒問題。' + (cs.tip ? DO_NOW + cs.tip + '。' : '')
        : cs.k === 'slab' ? '卡片在評級盒裡：盒子的塑膠會反光、會有灰塵和刮痕，看起來和卡角的白一樣，所以這裡不算磨白、不寫長度，也不用重拍。卡片拿出盒子以後才看得準。'
        : '這個角沒有列成候選，所以沒有分數。圖是 30 px/mm 的原圖，卡外塗灰。')));
  sh.hidden = false;
  sh.setAttribute('aria-label', FACE[f] + ' ' + CORNER[k]);
  const [x, y] = CORNER_AT[k];
  requestAnimationFrame(() => { if (S.ex) S.ex.focus({x_mm: x, y_mm: y, w_mm: 4, h_mm: 4}); });
}

// ---------------------------------------------------------------- 送評前要注意的事（伺服器 result.care = tcg_grader.care 的 summary 和每個候選的 advise）

const CARE_WORD = {ok: '可以處理', grey: '灰色地帶', no: '處理了 PSA 不收', nothing: '沒有辦法'};
const CARE_ICO = {ok: 'check', grey: 'half', no: 'ban', nothing: 'cross'};

function careChip(st) {
  return h('span', {class: 'cchip cs-' + st}, icon(CARE_ICO[st] || 'question'), CARE_WORD[st] || st);
}

function careDetail(e) {
  // 只有完全不碰卡面的事（status = ok：吹塵、戴手套、入套）才有步驟和商品連結；其他只有怎麼確認、風險、不要做什麼，和條款依據
  const ok = e.status === 'ok';
  return h('div', {class: 'care-body'},
    e.check ? h('p', {class: 'care-check'}, icon('info'), h('span', {}, e.check)) : null,
    ok && e.do && e.do.length ? [h('h4', {}, '步驟'), h('ol', {class: 'care-do'}, e.do.map((t) => h('li', {}, t)))] : null,
    e.risk ? h('p', {class: 'care-risk'}, h('b', {}, '風險 '), e.risk) : null,
    e.dont ? h('p', {class: 'care-dont'}, h('b', {}, '不要 '), e.dont) : null,
    ok && e.tools && e.tools.length ? [h('h4', {}, '用得到的東西'), h('ul', {class: 'care-tools'}, e.tools.map((t) =>
      h('li', {}, h('a', {href: t.url, target: '_blank', rel: 'noopener noreferrer'}, h('span', {}, t.name), icon('right')))))] : null,
    e.reason ? h('p', {class: 'care-basis'}, h('b', {}, '依據 '), e.reason) : null);
}

function careLine(r, f, c) {
  const e = ((r.care || {}).advise || {})[f] && r.care.advise[f][c.id];
  if (!e || labelsOf(r, f)[c.id] === 'print') return null;          // 你標了印刷瑕疵：出廠就有，沒有「救」這回事（不寫磨白救不回來）
  if (isShade(c) || undecOf(c, labelsOf(r, f)[c.id])) return null;  // 第 13 輪：卡邊的影子、可能只是反光或印刷：還不知道是不是傷，不講能不能救
  return h('details', {class: 'care-line cs-' + e.status},
    h('summary', {}, h('span', {class: 'care-k'}, '能不能救'), careChip(e.status), h('span', {class: 'care-why'}, e.plain || e.reason), icon('down', 'care-more')),
    careDetail(e));
}

function careSection(r) {
  const list = (r.care || {}).summary || [];
  if (!list.length) return null;
  const can = list.filter((x) => x.status === 'ok').length;
  return h('section', {class: 'sec', id: 'sec-care'}, secHead('+', '送評前要注意的事', can + ' 項不碰卡面就能做'),
    h('p', {class: 'note'}, '照 PSA 的文字整理的，不是保證，沒有用真的送評結果驗證過。處數是機器列的「疑似」，大多還沒經過你確認。我們不教怎麼修卡：PSA 可能把修過的卡退件，評級費照收。'),
    h('div', {class: 'care-list'}, list.map((e) => h('details', {class: 'care-item cs-' + e.status},
      h('summary', {}, careChip(e.status), h('span', {class: 'care-name'}, h('b', {}, e.name), e.found ? h('small', {}, numText(e.found)) : null), icon('down', 'care-more')),
      h('p', {class: 'care-why'}, e.plain || e.reason), careDetail(e)))));
}

// ---------------------------------------------------------------- 抽屜裡：照片 ／ 影片畫面，和光照曲線

function spotWindow(c) {
  const span = Math.min(Math.max(Math.max(c.w_mm, c.h_mm) + 6, 8), 16);
  return {span, x0: clamp(c.x_mm - span / 2, -1, W_MM + 1 - span), y0: clamp(c.y_mm - span / 2, -1, H_MM + 1 - span)};
}

function spotThumb(r, f, c) {
  // 清單的小圖：直接拿卡片的 12 px/mm 圖（第一屏已經載過、卡外塗灰）用背景位置切出來
  const {span, x0, y0} = spotWindow(c);
  return h('span', {class: 'thumb', 'aria-hidden': 'true', style: bgOf(imgUrl(r, f, 'still')) + ';background-size:' + (VB_W / span * 100).toFixed(1) + '% auto;' +
    'background-position:' + ((x0 + 1) / (VB_W - span) * 100).toFixed(2) + '% ' + ((y0 + 1) / (VB_H - span) * 100).toFixed(2) + '%'});
}

function spotPanes(r, f, c) {
  const {span, x0, y0} = spotWindow(c), N = 320, clip = cardClip(r.faces[f].outline);
  const mk = () => h('canvas', {width: N, height: N});
  const a = mk(), b = mk();
  const P = (v, o) => (v - o) / span * N;
  const brk = (ctx) => {
    const pad = 0.4, l = Math.max(P(c.x_mm - c.w_mm / 2 - pad, x0), 2), rr = Math.min(P(c.x_mm + c.w_mm / 2 + pad, x0), N - 2);
    const t = Math.max(P(c.y_mm - c.h_mm / 2 - pad, y0), 2), u = Math.min(P(c.y_mm + c.h_mm / 2 + pad, y0), N - 2);
    const lx = Math.min(26, (rr - l) / 2), ly = Math.min(26, (u - t) / 2);
    const path = () => { ctx.beginPath();
      ctx.moveTo(l, t + ly); ctx.lineTo(l, t); ctx.lineTo(l + lx, t); ctx.moveTo(rr - lx, t); ctx.lineTo(rr, t); ctx.lineTo(rr, t + ly);
      ctx.moveTo(rr, u - ly); ctx.lineTo(rr, u); ctx.lineTo(rr - lx, u); ctx.moveTo(l + lx, u); ctx.lineTo(l, u); ctx.lineTo(l, u - ly); };
    ctx.lineWidth = 7; ctx.strokeStyle = 'rgba(0,0,0,.55)'; path(); ctx.stroke();
    ctx.lineWidth = 3; ctx.strokeStyle = '#5fd4ff'; path(); ctx.stroke();
  };
  const outline = r.faces[f].outline;
  const drawFrom = (cv, im) => {
    const ctx = cv.getContext('2d'), ppm = (im.naturalWidth || im.width) / VB_W;   // 照片是 <img>，影片畫面是 ImageBitmap
    ctx.fillStyle = '#808080'; ctx.fillRect(0, 0, N, N);
    ctx.save();
    if (outline && outline.length > 2 && clip) {                     // 照片切出來的格：卡外塗灰（轉正圖四周有 1 mm 背景）
      ctx.beginPath();
      outline.forEach(([x, y], i) => { const X = P(x, x0), Y = P(y, y0); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); });
      ctx.closePath(); ctx.clip();
    }
    ctx.drawImage(im, (x0 + 1) * ppm, (y0 + 1) * ppm, span * ppm, span * ppm, 0, 0, N, N);
    ctx.restore();
    brk(ctx);
  };
  loadImg(imgUrl(r, f, 'original'), (photo) => drawFrom(a, photo));
  const capB = h('figcaption', {}, '影片畫面');
  const figB = h('figure', {class: 'live-fig'}, b, capB);
  let shown = -1;
  const sub = (t, p) => {
    const k = Math.round(t);
    if (k === shown || !p.imgs[k]) return;
    shown = k;
    drawFrom(b, p.imgs[k]);
    capB.textContent = '影片第 ' + String(k + 1).padStart(2, '0') + ' 格・真實畫面';
  };
  if (S.ex && S.ex.face === f) {
    S.lightSubs.add(sub);
    S.ex.light.when(() => {
      const p = S.ex && S.ex.light.pack();
      if (p && p.err) put(figB, h('span', {class: 'half-none'}, glyph('unk'), p.err), h('figcaption', {}, '沒有影片畫面'));
      else if (p && S.ex.light.ready()) sub(S.ex.light.t(), p);
    });
  }
  return h('div', {class: 'spot2'}, h('figure', {}, a, h('figcaption', {}, '照片・30 px/mm')), figB);
}

function lightCurve(f, c) {
  // 光照曲線：光從卡片一頭掃到另一頭的那幾格裡，這一處和旁邊差多少（relight 的 peaks[id].curve，從影片量的）
  const ex = S.ex;
  if (!ex || ex.face !== f) return null;
  const box = h('div', {class: 'lcurve'});
  const W = 320, H = 58, x0 = 10, x1 = W - 10, yT = 6, yB = H - 18;    // 細的一條，貼在影片畫面下面：拖它，上面那格馬上換
  let X = null, cur = null;
  const build = () => {
    const p = ex.light.pack();
    if (!p || p.err) { put(box, h('p', {class: 'note'}, (p && p.err ? p.err : '這一面沒有掃光影片') + '，沒有光照曲線。')); return; }
    const q = p.m.peaks && p.m.peaks[c.id];
    if (!q || !q.curve) { put(box, h('p', {class: 'note'}, '這一處沒有光照曲線（不在影片量得到的範圍裡）。')); return; }
    X = (i) => x0 + i / Math.max(p.n - 1, 1) * (x1 - x0);              // 照格數平均分，和拖卡片、setLight 一樣
    const cv = q.curve.map((v) => (v == null ? null : v));
    const vmax = Math.max(1, ...cv.filter((v) => v != null).map((v) => Math.abs(v)));
    const Y = (v) => (yT + yB) / 2 - v / vmax * (yB - yT) / 2;
    const vis = new Set(q.frames_visible || []);
    const g = svg('svg', {viewBox: '0 0 ' + W + ' ' + H, class: 'lc-svg', role: 'img',
      'aria-label': q.frame != null ? '光照曲線：推算第 ' + (q.frame + 1) + ' 格比較容易看到，' + p.n + ' 格裡有 ' + vis.size + ' 格看得出來' : '光照曲線：' + (q.why_null || '看不出來')});
    g.append(svg('line', {class: 'lc-zero', x1: x0, x2: x1, y1: Y(0), y2: Y(0)}));
    let seg = [];                                                    // 影片沒拍到這裡的格：斷開，不畫點
    const flush = () => { if (seg.length > 1) g.append(svg('polyline', {class: 'lc-line', points: seg.join(' ')})); seg = []; };
    cv.forEach((v, i) => { if (v == null) flush(); else seg.push(X(i).toFixed(1) + ',' + Y(v).toFixed(1)); });
    flush();
    cv.forEach((v, i) => { if (v != null) g.append(svg('circle', {class: 'lc-dot' + (vis.has(i) ? ' on' : ''), cx: X(i), cy: Y(v), r: vis.has(i) ? 2.6 : 1.8})); });
    if (q.frame != null && cv[q.frame] != null) g.append(svg('circle', {class: 'lc-peak', cx: X(q.frame), cy: Y(cv[q.frame]), r: 5.5}));
    const ends = ((p.m.axis || {}).zh || '→').split('→').map((s) => s.trim());
    g.append(svg('text', {class: 'lc-lab', x: x0, y: H - 4}, '光在' + (ends[0] || '這頭')));
    g.append(svg('text', {class: 'lc-lab', x: x1, y: H - 4, 'text-anchor': 'end'}, '光在' + (ends[1] || '那頭')));
    cur = svg('line', {class: 'lc-cur', x1: 0, x2: 0, y1: yT - 4, y2: yB + 3});
    g.append(cur);
    const scrub = (e) => {
      const rect = g.getBoundingClientRect(), u = ((e.clientX - rect.left) / rect.width * W - x0) / (x1 - x0);
      ex.light.setU(clamp(u, 0, 1));
    };
    let held = false;
    g.addEventListener('pointerdown', (e) => { held = true; try { g.setPointerCapture(e.pointerId); } catch (err) { /* 合成事件 */ } scrub(e); });
    g.addEventListener('pointermove', (e) => { if (held) scrub(e); });
    const letGo = () => { held = false; };
    g.addEventListener('pointerup', letGo);
    g.addEventListener('pointercancel', letGo);
    put(box, g,
      h('p', {class: 'lc-say'}, q.frame != null
        ? '這一處比旁邊亮或暗多少（實心點＝看得出來，圈＝推算比較容易看到的那格）。在線上左右拖，上面的影片畫面跟著換。'
        : (q.why_null || '掃光在這裡看不出東西') + '。'));
    const at = (t) => { cur.setAttribute('x1', X(t)); cur.setAttribute('x2', X(t)); };
    S.lightSubs.add(at);
    if (ex.light.ready()) at(ex.light.t());
  };
  put(box, h('p', {class: 'note'}, '影片畫面載入中…'));
  ex.light.when(build);
  return h('div', {class: 'lc-wrap'}, box);
}

// ---------------------------------------------------------------- 帶我看一遍（導覽）

const TOUR_MAX = 8, TOUR_MS = 3600;

function tourStops(r) {
  // 照「為什麼」的順序（最嚴重的在前），一個記號一站；置中也是一站（看整張卡）
  const out = [], seen = new Set();
  for (const x of verdictOf(r).reasons) {
    if (x.kind === 'centering') { out.push({kind: 'centering', face: x.face || S.face, text: x.text}); continue; }
    for (const id of x.ids || []) {
      const k = findCand(r, id, x.face), key = k ? k.face + '|' + id : null;
      if (!k || seen.has(key)) continue;
      seen.add(key);
      out.push({kind: 'spot', face: k.face, id, c: cand(r, k.face, id)});
    }
  }
  return out;
}

function startTour() {
  if (!S.r) return;
  stopTour('silent');
  closeSheet();
  if (S.adj || S.rep) { S.adj = S.rep = null; S.drawHero(); }
  const all = tourStops(S.r);
  if (S.ex) S.ex.light.stopIntro();
  S.introDone = true;
  S.tour = {stops: all.slice(0, TOUR_MAX), more: Math.max(0, all.length - TOUR_MAX), i: -1, paused: reduced(), timer: 0};   // 減少動態：不自己換站，按「下一個」才換
  document.documentElement.classList.add('touring');
  window.scrollTo({top: 0, behavior: reduced() ? 'auto' : 'smooth'});
  tourGo(0);
}

function tourSchedule() {
  const T = S.tour;
  if (!T) return;
  clearTimeout(T.timer);
  if (!T.paused && T.i < T.stops.length) T.timer = setTimeout(() => tourGo(T.i + 1), TOUR_MS);
}

function tourGo(i) {
  const T = S.tour;
  if (!T) return;
  clearTimeout(T.timer);
  T.i = Math.min(i, T.stops.length);
  if (T.i >= T.stops.length) {
    S.sel = null;
    const home = T.stops.length ? T.stops[0].face : S.face;          // 回到判定說的那一面，章再落一次
    if (home !== S.face) { S.face = home; S.view = 'original'; S.drawHero(); }
    renderTour();
    if (S.ex) S.ex.fit();
    landStamp(true);
    return;
  }
  const st = T.stops[T.i];
  if (st.face !== S.face) { S.face = st.face; S.view = 'original'; S.drawHero(); }
  S.sel = st.kind === 'spot' ? {face: st.face, id: st.id} : null;
  renderTour();
  requestAnimationFrame(() => {
    const ex = S.ex;
    if (!S.tour || !ex) return;
    if (st.kind === 'spot') {
      ex.focus(st.c);
      ex.light.when(() => {
        if (S.tour !== T || T.stops[T.i] !== st) return;
        const q = ex.light.peakOf(st.id);
        if (q && q.frame != null) ex.light.frame(q.frame);
        renderTour();
      });
    } else ex.fit();
  });
  tourSchedule();
}

function tourBar() {
  // 導覽列只建一次：換站只改字、進度和按鈕上的字，按鈕本身不換（焦點不會掉、換站那一刻按「暫停」也按得到）
  const bar = document.querySelector('#tour');
  if (bar._ui) return bar._ui;
  const ui = {prog: h('div', {class: 'tour-prog', 'aria-hidden': 'true'}), no: h('small', {class: 'num'}), main: h('b', {}), sub: h('span', {}),
    act: h('button', {class: 'btn line', type: 'button', onclick: () => {
      const T = S.tour;
      if (!T) return;
      if (T.i >= T.stops.length) { startTour(); return; }
      T.paused = !T.paused; renderTour(); tourSchedule();
    }}),
    next: h('button', {class: 'btn line', type: 'button', onclick: () => { if (S.tour) tourGo(S.tour.i + 1); }}, '下一個', icon('right'))};
  put(bar, ui.prog, h('div', {class: 'tour-txt', 'aria-live': 'polite'}, ui.no, ui.main, ui.sub),
    h('div', {class: 'tour-act'}, ui.act, ui.next, h('button', {class: 'btn sq', type: 'button', 'aria-label': '結束導覽', onclick: () => stopTour()}, icon('close'))));
  bar._ui = ui;
  return ui;
}

function renderTour() {
  const T = S.tour, bar = document.querySelector('#tour');
  if (!T) return;
  const ui = tourBar(), vv = verdictOf(S.r);
  const end = T.i >= T.stops.length, st = T.stops[T.i];
  let main, sub;
  if (end) {
    main = vv.headline;
    sub = T.stops.length ? (T.more ? '還有 ' + T.more + ' 處沒帶你看，在下面的清單裡' : '全部看完了') : '這一次沒有要帶你看的記號';
  } else if (st.kind === 'centering') {
    main = st.text;
    sub = '置中：看整張卡四邊的白邊寬度';
  } else {
    const c = st.c, q = S.ex && S.ex.face === st.face ? S.ex.light.peakOf(st.id) : null;
    const strong = isStrong(S.r, st.face, c);
    main = candTag(c) + ' ' + FACE[st.face] + c.where_zh + '：' + (isSure(S.r, st.face, st.id) || isShade(c) ? '' : '疑似') + c.kind_zh;
    sub = (isShade(c) ? '這一段的壓痕沒有檢查' : undecOf(c, labOf(S.r, st.face, c)) ? UNDEC_WORD[undecOf(c, null)] + '，還沒確認' : strong ? '很明顯' : '有一點') + (q ? (q.frame != null ? '・影片第 ' + (q.frame + 1) + ' 格比較容易看到（推算）' : '・影片裡看不太出來') : '');
  }
  // 進度：格子數不變就只改 class；現在這一格的進度條重新放一次動畫
  if (ui.prog.children.length !== T.stops.length) put(ui.prog, T.stops.map(() => h('i', {})));
  [...ui.prog.children].forEach((el, i) => {
    const now = i === T.i && !end, cls = i < T.i || end ? 'done' : (now ? 'now' + (T.paused ? ' paused' : '') : '');
    if (el.className !== cls || (now && el._at !== T.i)) {
      el.className = cls;
      el._at = now ? T.i : -1;
      put(el, now ? h('b', {style: 'animation-duration:' + TOUR_MS + 'ms'}) : null);
    }
  });
  ui.no.textContent = end ? '看完了' : (T.i + 1) + ' / ' + T.stops.length;
  put(ui.main, numText(main));
  put(ui.sub, numText(sub));
  put(ui.act, end ? [icon('refresh'), '再看一次'] : [icon(T.paused ? 'play' : 'pause'), T.paused ? '繼續' : '暫停']);
  ui.next.hidden = end;
  bar.hidden = false;
}

function stopTour(mode) {
  // mode：'silent' = 換頁時，什麼都不動；'keep' = 你碰了卡片，畫面留在原地；不給 = 按了結束，卡片縮回原狀
  const T = S.tour;
  if (!T) return;
  clearTimeout(T.timer);
  S.tour = null;
  document.querySelector('#tour').hidden = true;                   // 導覽列留著（下次再用同一組按鈕）
  document.documentElement.classList.remove('touring');
  if (mode === 'silent') return;
  S.sel = null;
  if (!S.ex) return;
  if (mode === 'keep') S.ex.draw(); else S.ex.fit();
  landStamp();
}

// ---------------------------------------------------------------- 結果頁第一屏：名牌、判定章、卡片、一排結論

function chipsRow(r) {
  // 滿版卡那一面（full_art）的置中量不到是預期的，判定只看另一面：格子也照另一面寫，不寫「量不到」
  const vv = verdictOf(r), facts = centeringFacts(r), w = worstFact(facts.filter((x) => !(x.missing && r.faces[x.face].full_art))) || worstFact(facts);
  const nUnk = vv.modern ? vv.note_items.filter((n) => n.kind === 'unchecked' && !notYet(n)).length : null;
  // 和上一次比：照片不足（沒有真的檢查過）、或兩筆沒有同一面時寫「—」，不寫「0 還在」（會像「什麼都不在了」）
  const cmpOn = !!(r.compare && r.compare.faces && Object.keys(r.compare.faces).length && (vv.state !== 'insufficient' || cmpPicked[r.id]));
  const still = cmpOn ? Object.values(r.compare.faces).reduce((n, x) => n + ((x.counts || {}).still || 0), 0) : null;
  const aiN = Object.values(r.ai || {}).reduce((n, a) => n + ((a && a.verdicts) || []).length, 0);
  const psaCap = r.caps && r.caps.companies && r.caps.companies.PSA;
  // 和標題同一個順序：左/右、上/下（不是大的在前）
  const center = w ? (w.missing ? [w.show ? '還沒確定' : '量不到', 'unk', 'k-unk'] : [fix(w.a, 1) + '/' + fix(100 - w.a, 1), ST_GLY[w.state], 'k-' + w.state, (w.axis === 'lr' ? '左右' : '上下')])
    : (psaCap ? ['最高 ' + psaCap.grade, null, ''] : ['—', 'unk', '']);
  const none = vv.state === 'insufficient';    // 照片不足：什麼都沒檢查，數字寫 0 會像「沒事」
  const items = [
    ['sec-center', '置中' + (center[3] ? '・' + FACE[w.face] + center[3] : ''), center[0], center[1], center[2]],
    // 傷痕格子數「處」（一個角算一處，和標題「四個角、另有 N 處」同一個單位）；舊結果沒有 sites 時退回候選數並寫明
    ['sec-dmg', vv.sites ? '傷痕・處' : '傷痕・候選', none ? '—' : (vv.sites ? vv.sites.total : vv.blockers.length), 'dmg', vv.blockers.length ? 'k-bad' : ''],
    ['sec-stain', '污漬・分不出', none ? '—' : vv.stains.length, 'stain', ''],
    ['sec-limits', '沒檢查', none ? '全部' : (nUnk == null ? '看註記' : nUnk), 'unk', nUnk === 0 && !none ? '' : 'k-unk'],
    ['sec-cmp', '和上一次比', still == null ? '—' : still + ' 還在', null, ''],
    ['sec-ai', 'AI 複判', aiN ? aiN + ' 個' : '沒送', null, ''],
    ['sec-grade', '實際分數', realOf(r).text, null, ''],
  ];
  return h('nav', {class: 'chips', 'aria-label': '結論，點了跳到那一段'}, items.map(([id, lab, val, gl, cls]) =>
    h('a', {class: 'chip ' + cls + (id === 'sec-center' ? ' c-center' : ''), href: '#' + id, onclick: (e) => { e.preventDefault(); goTo(document.querySelector('#' + id)); }},
      h('small', {}, gl ? glyph(gl) : null, lab), h('b', {}, numText(String(val))))));
}

function adjTools(r) {
  const f = S.adj.face, d = r.faces[f], msg = h('div', {});
  const call = async (body) => {
    try { const j = await api('/api/scan/' + r.id + '/adjust', body); S.adj = null; show(j.result); toast('框線已更新，判定重新算過了'); } catch (e) { put(msg, errBox(e)); }
  };
  return h('div', {class: 'adj-tools'},
    h('div', {class: 'adj-row'},
      h('button', {class: 'btn ink small', onclick: () => call({face: f, corners: S.adj.corners, lines: S.adj.lines})}, icon('check'), '套用'),
      h('button', {class: 'btn line small', onclick: () => { S.adj = null; S.drawHero(); }}, '取消'),
      d.centering_manual ? h('button', {class: 'btn line small', onclick: () => call({face: f, reset: true})}, icon('undo'), '還原成自動') : null),
    h('p', {class: 'note'}, '拖四個角的圓點和四條線上的方塊；線只走手指的 1/4，旁邊會出現放大鏡。先用兩指放大再拖比較準。卡片邊緣的彎曲量沿用自動量到的。'),
    msg);
}

// 第 20 輪 Q-052：程式沒列出來、你自己看到的傷。按「補報傷痕」→ 點卡片上的位置 → 說是哪一種；存進這一次掃描，和你按「是傷」一樣算
const REP_KINDS = [['white', '白點・磨白'], ['scratch', '刮痕'], ['dent', '壓痕'], ['crease', '摺痕'], ['stain', '污漬']];
const canReport = (d) => !!(d && d.ok && d.located && d.damage_checked !== false && !d.in_slab);
function repEntry(r, f) {
  return !canReport(r.faces[f]) ? null : h('button', {class: 'btn line small rep-go', onclick: () => { closeSheet(); stopTour('silent'); S.rep = {face: f, x: null, y: null}; S.drawHero(); }},
    icon('plus'), '補報傷痕', h('small', {}, '沒有列出來的'));
}
function repTools(r) {
  const p = S.rep, msg = h('div', {});
  const send = async (kind) => {
    if (p.busy) return;
    p.busy = true;
    try {
      const j = await api('/api/scan/' + r.id + '/report', {face: p.face, x_mm: p.x, y_mm: p.y, kind});
      const had = new Set((r.faces[p.face].candidates || []).map((c) => c.id));
      S.rep = null;
      show(labelRes(freshCard(j)));
      const c = (j.result.faces[p.face].candidates || []).find((x) => x.reported && !had.has(x.id));
      toast('記下了，判定重新算過了');
      if (c) openSheet({face: p.face, id: c.id});
    } catch (e) {
      p.busy = false;
      if (e.id) { toast(e.error); openSheet({face: p.face, id: e.id}); return; }   // 這裡已經列了一個：打開它，按「是傷」就好
      put(msg, errBox(e));
    }
  };
  return h('div', {class: 'adj-tools rep-tools'},
    h('p', {class: 'note'}, p.x == null ? '點一下卡片上有傷的地方。' : '放在藍圈的地方。不對就再點一次；對了就選是哪一種：'),
    h('div', {class: 'adj-row'},
      p.x == null ? null : REP_KINDS.map(([k, t]) => h('button', {class: 'btn ink small', onclick: () => send(k)}, t)),
      h('button', {class: 'btn line small', onclick: () => { S.rep = null; S.drawHero(); }}, '取消')),
    msg);
}
async function dropReport(key) {
  // 收回你補報的一筆
  try {
    const j = await api('/api/scan/' + S.r.id + '/unreport', {face: key.face, id: key.id});
    closeSheet();
    show(labelRes(freshCard(j)));
    toast('收回了，判定重新算過了');
  } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); }
}

function fitHero() {
  // 第一屏（名牌＋章＋卡片＋一排結論）要在一個畫面裡放得下：先用寬度算卡片，太高就把卡片縮小
  const hero = document.querySelector('.hero');
  if (!hero || S.adj || S.rep) return;
  const mount = hero.querySelector('.ex-mount');
  const wide = window.innerWidth >= 900;
  let w = Math.min(window.innerWidth, 520) - 112;
  if (wide) w = Math.min(w, 408);
  hero.style.setProperty('--card-w', Math.round(w) + 'px');
  if (!mount) return;
  if (S.detail) return;                                           // 細節頁的卡片圖不在第一屏：不用為了擠進一個畫面縮小（以前一律縮到最小，旁邊那排鈕比卡片高，卡片圖被上下拉長）
  const foot = hero.querySelector('.hero-foot') || hero;
  const over = foot.getBoundingClientRect().bottom + window.scrollY - window.innerHeight;
  if (over > 0) hero.style.setProperty('--card-w', Math.round(Math.max(170, w - over * 65 / 90)) + 'px');
}

function heroBox(r) {
  const vv = verdictOf(r), c = r.card || {};
  const faces = ['front', 'back'].filter((f) => r.faces[f]);
  faces.filter((f) => hasVideo(r, f)).forEach((f) => loadPack(r, f));   // 每一面的影片畫面都先載：好了就把那一面的長提示換掉，不用等人點那一面
  const seg = h('div', {class: 'faceseg', role: 'tablist', 'aria-label': '看哪一面'});
  const exHost = h('div', {class: 'ex-host'}), cornerHost = h('div', {class: 'cs-host'});
  const foot = h('div', {class: 'hero-foot'});
  const drawSeg = () => put(seg, faces.length > 1 ? faces.map((f) => {
    const d = r.faces[f], unexamined = !d.ok || d.damage_checked === false;      // 糊掉、沒判的面：不能寫紅色的 0（會被讀成「沒有傷」）
    // 和第一屏的傷痕格子同一個單位（處：一個角算一處）；舊結果沒有 sites.faces 時退回明顯的候選數
    const bySite = vv.sites && vv.sites.faces && vv.sites.faces[f] != null;
    const n = bySite ? vv.sites.faces[f] : (d.candidates || []).filter((x) => isStrong(r, f, x)).length;
    return h('button', {class: f === S.face ? 'on' : '', role: 'tab', 'aria-selected': f === S.face ? 'true' : 'false',
      'aria-label': FACE[f] + '，' + (unexamined ? '傷痕沒有檢查' : n + (bySite ? ' 處傷痕' : ' 個明顯的傷痕候選')), onclick: () => setFace(f)},
      FACE[f], unexamined ? h('span', {class: 'num unk'}, '沒檢查') : h('span', {class: 'num'}, n));
  }) : faces.map((f) => h('span', {class: 'one'}, FACE[f])));
  const drawEx = () => {
    const d = r.faces[S.face];
    S.ex = d.located ? exhibitBox(r, S.face) : null;
    put(exHost, d.error ? errBox({error: FACE[S.face] + '：' + d.error, advice: sealedOf(r) ? null : d.advice}) : null, S.ex ? S.ex.node : null);
    put(cornerHost, d.located && !S.adj && !S.rep ? [repEntry(r, S.face), cornerStrip(r, S.face), exLegend(r, S.face)] : null);
  };
  S.drawFoot = () => put(foot, S.adj ? adjTools(r) : S.rep ? repTools(r) : S.detail ? null : chipsRow(r));
  S.drawHero = () => { drawSeg(); drawEx(); S.drawFoot(); fitHero(); if (S.ex) S.ex.draw(); };
  const rest = firmFirst(headlineRest(vv), vv);
  // 第 7e 輪 C-2：這張卡有兩次以上能用的掃描：主角是整張卡合起來的讀數（點了到卡片頁），這一次自己的分數放在下面一行
  const cm = cardReadOf(r), cardHost = cm ? h('a', {class: 'card-read', href: '#/card/' + S.detail.card.id}) : null;
  S.drawCardRead = cm ? () => { const st = cardStamp(r, vv); put(cardHost, st); cardHost.setAttribute('aria-label', st.getAttribute('aria-label') + '。點了看這張卡'); } : null;
  const node = h('section', {class: 'hero', id: 'sec-top'},
    // 細節頁裡（S.detail）：上面已經有回上一層的箭頭和卡名，這裡只留「這一次」和正反面
    S.detail ? h('div', {class: 'rbar in-card'}, h('div', {class: 'rbar-id'}, h('b', {}, '這一次自己看'), h('span', {class: 'num'}, when(r.created || ''))), seg)
      : h('div', {class: 'rbar'},
        S.place && S.place.card ? h('a', {class: 'btn sq', href: '#/card/' + S.place.card.id, 'aria-label': '回到這張卡：' + S.place.card.name}, icon('back'))
          : h('a', {class: 'btn sq', href: '#/', 'aria-label': '回我的收藏'}, icon('back')),
        h('div', {class: 'rbar-id'}, h('b', {class: 'cardname'}, c.name || '沒認到卡名'), h('span', {class: 'num'}, [c.number, '№ ' + r.id.slice(9)].filter(Boolean).join('  '))),
        seg),
    // 判定章一打開就在（整頁最重要的答案，不等影片畫面）；卡片的光掃過一次以後章再「蓋一下」
    h('div', {class: 'verdict' + (vv.state ? '' : ' old')},
      h('p', {class: 'headline'}, numText(rest), noPack(r, rest)),
      cardHost || verdictStamp(vv)),
    cm ? h('p', {class: 'own-read'}, '這一次單獨看：', h('b', {}, numText(ownRead(vv)))) : null,
    cm && cm.differs && cm.text ? whyLine(cm.text) : null,      // 第 8 輪 Q-005：大字是整張卡的、這一次自己看不一樣：章下面照伺服器的句子說差在哪
    vv.estimate ? estLines(vv.estimate) : firmLine(r, vv, !!cm),
    heroNotes(r, vv, rest),
    exHost, foot, cornerHost);
  drawSeg(); drawEx(); S.drawFoot();
  if (S.drawCardRead) S.drawCardRead();
  return node;
}

// 第 7e 輪 C-2：伺服器只在這張卡有兩次以上能用的掃描時給 card_merge.card_estimate。舊的伺服器沒有、只有一次、標籤上讀到分數的評級盒（章是標籤）：照舊只畫這一次的章
const cardReadOf = (r) => { const cm = r.card_merge; return S.detail && cm && cm.card_estimate && cm.card_id === S.detail.card.id && !sealedOf(r) ? cm : null; };
function cardStamp(r, vv) {
  // 卡片剛重新讀過的（S.detail.card）優先：你在角的抽屜按了「有白邊」「沒有」，整張卡合起來的也會跟著變，不用重新整理
  const c = S.detail.card, cm = r.card_merge, est = c.estimate && c.estimate.kind ? c.estimate : cm.card_estimate;
  // 隔著評級盒（repair2）：分數不是合起來的，是照某一次的估計：伺服器給了 from_text 就照它講（舊的伺服器沒有，照舊）
  const who = est.from_text || '這張卡 ' + (est.n_scans || cm.n_scans) + ' 次掃描合起來';
  const best = c.best || cm.best;
  if (best) return stamp(best.grade < 10 ? 'no10' : 'check', psaText(!!best.at_most, String(best.grade)), false, [who, trustOf(best), '預測，未校正']);   // 第 23 輪
  // 第 8 輪 Q-002c：只有上限而且是 10（舊的伺服器）等於什麼都沒說：和看不出來一樣。none_text 說是哪裡沒判
  if (est.hi == null || (est.kind === 'cap' && est.hi >= 10)) return stamp('insufficient', '看不出來', false, [who, ((c.merged || {}).predicted || {}).none_text]);
  const no10 = est.hi < 10 && vv.state === 'no10' ? vv.state_text : null;      // 判定的字照伺服器的（這一次也上不了 10 才寫）
  // 第 8 輪 Q-011：滿版卡程式還不會判的邊和角（unsupported_text），和這一次自己的章一樣寫在最低那一行後面
  return stamp(est.hi < 10 ? 'no10' : vv.state, psaText(est.kind === 'cap', est.text), false, [who, worstOf(c), est.centring_text, est.unsupported_text, no10, '預測，未校正'], no10);
}
const ownRead = (vv) => { const p = vv.predicted; return vv.estimate ? bestText(vv.estimate) + '（' + trustOf(vv.estimate) + '）' : !p ? vv.state_text || '—' : p.low == null ? '推不出分數' : ceilOf(p) ? '最多 ' + p.high : p.text; };
function whyLine(text) {
  // 第 8 輪 Q-005：這一次和整張卡為什麼不一樣（伺服器的 card_merge.text）。字很長（每一處都列）：和卡片預覽那一句一樣先露四行，點一下看全部
  const p = h('p', {class: 'clamp', role: 'button', tabindex: '0', 'aria-expanded': 'false'}, numText(text));
  const more = h('small', {class: 'more', 'aria-hidden': 'true'}, '展開全部 ▾');
  const flip = () => { const shut = p.classList.toggle('clamp'); p.setAttribute('aria-expanded', String(!shut)); more.textContent = shut ? '展開全部 ▾' : '收起 ▴'; };
  p.addEventListener('click', flip);
  more.addEventListener('click', flip);
  more.hidden = true;                                             // 字沒有超過四行就不用「展開」
  setTimeout(() => { more.hidden = !(p.scrollHeight > p.clientHeight + 2); }, 0);
  return h('div', {class: 'merge-line differs own-why'}, p, more);
}

// 第 7e 輪 L-5：一個「沒看清楚的角」原因裡，沒有一個角會讓分數確定（伺服器的 ceiling 沒有它們：另一面同一個角已經算磨白之類）
const offCeil = (vv, x) => { const cs = ceilCorners(vv.predicted); return !!(cs.length && x.kind === 'unchecked' && x.face && (x.corners || []).length && x.corners.every((k) => !cs.some((y) => y.face === x.face && y.where === k))); };
function firmFirst(rest, vv) {
  // 標題裡叫人去判、但按了也不改分數的角（c886：正面左上、右上，上限看的是背面右下、左下）從標題拿掉，放到下面那幾行（排在讓分數確定的角後面）。
  // 伺服器的句子在標題裡找不到、或拿掉以後標題就空了：照原樣
  for (const x of vv.reasons.filter((y) => offCeil(vv, y))) {
    const cut = rest.includes('；' + x.text) ? rest.replace('；' + x.text, '') : rest.includes(x.text + '；') ? rest.replace(x.text + '；', '') : rest;
    if (cut.trim()) rest = cut;
  }
  return rest;
}
function firmLine(r, vv, own) {
  // 只說得出「最多 N」：第一屏先列按了就讓分數確定的角，點了直接打開那個角的放大圖（own：上面的章是整張卡的，這一行講的是這一次的分數）
  const cs = ceilCorners(vv.predicted).filter((x) => r.faces[x.face] && CORNER[x.where]);
  if (!cs.length) return null;
  return h('p', {class: 'firm'}, '要確定' + (own ? '這一次的' : '') + '分數，先判這 ' + cs.length + ' 個角：',
    cs.map((x) => h('button', {class: 'btn line small', type: 'button', onclick: () => openCorner(x.face, x.where)}, FACE[x.face] + CORNER[x.where])));
}

// 第 23 輪：分數下面兩三行：為什麼是這個分數、檢查了什麼、什麼沒檢查到（都不擋分數，想縮小範圍再去看）
const estLines = (e) => h('p', {class: 'note est-lines'}, [['為什麼：', e.why], ['檢查了：', e.checked], ['沒檢查到：', e.unchecked]]
  .filter(([, l]) => (l || []).length).map(([k, l]) => h('span', {style: 'display:block'}, h('b', {}, k), numText(l.join('；')))));

function heroNotes(r, vv, said = vv.headline || '') {
  // 第一屏的兩行小字：照 PSA 文字的卡況上限（點了跳到 00）；照片本身不好時的提醒（點了跳到 07）
  const pc = vv.psa_condition, cap = capText(pc), jump = (sel) => (e) => { e.preventDefault(); goTo(document.querySelector(sel)); };
  const lines = [];
  // 沒看到的要先講（第一屏、卡片上面）：照片糊了、一面有 2 個角以上沒看清楚、滿版卡正面置中量不到、反光擋住沒判。
  // 標題（said：照 firmFirst 拿掉不改分數的角以後的）已經講過的不重複。反光擋住的，接著寫現在可以做什麼（拖光自己看），不說成永遠看不到。
  // 原因最多 4 個，「沒檢查」常常被擠掉：再從註記裡補——沒檢查到的角和邊、沒有掃光影片或掃光影片可以用的格太少（壓痕沒檢查，第 9 輪 Q-014）、
  // 掃光影片反光只掃過一部分（第 10 輪 Q-019，同一類）、一面有 20% 以上被反光擋住
  const big = (t) => { const m = /有 (\d+)% (這次被反光|的地方就算有露出白紙)/.exec(t); return m && +m[1] >= 20; };
  const extra = vv.note_items.filter((n) => n.kind === 'unchecked' && (/^沒有檢查到的地方|沒有掃光影片|掃光影片只有 \d+ 格可以用|掃光影片反光只掃過約 \d+%|判不了壓痕/.test(n.text) || big(n.text)))
    .map((n) => ({kind: 'unchecked', face: null, text: n.text}));
  const pick = [], seenTxt = new Set();
  const off = vv.reasons.filter((z) => offCeil(vv, z));          // 第 7e 輪 L-5：按了也不改分數的角，排在最後、寫明
  for (const y of vv.reasons.filter((z) => z.kind === 'unchecked').concat(extra)) {
    const key = y.text.replace(/^沒有檢查到(的地方)?：/, '').split('。')[0];
    if (said.includes(y.text) || seenTxt.has(key) || [...seenTxt].some((k) => k.includes(key) || key.includes(k))) continue;
    seenTxt.add(key);
    pick.push(y);
  }
  for (const x of pick.filter((y) => !off.includes(y)).slice(0, 3).concat(pick.filter((y) => off.includes(y)))) {   // 從標題移下來的一定留著
    // 沒寫是哪一面的原因：從句子裡的「正面」「背面」認（提示要跟著那一面的影片畫面換字）；兩面都講到或都沒講才用第一面
    const located = Object.keys(r.faces).filter((f) => r.faces[f].located), named = located.filter((f) => x.text.includes(FACE[f]));
    // 伺服器那一句已經寫了怎麼補看（拖光自己看、加拍掃光影片）：不再接頁面自己的提示（兩句可能講不一樣的事）
    const glare = /反光|閃膜/.test(x.text) && !SHADE_RE.test(x.text) && !/拖光自己看|加拍掃光影片/.test(x.text), faces = x.face ? [x.face] : (named.length ? named : located);
    const tf = glare ? faces.find((f) => glareTip(r, f)) : null, tip = tf ? tipNode(r, tf) : null;
    lines.push(h('a', {class: 'hn unk', href: '#sec-limits', onclick: jump('#sec-limits')}, glyph('unk'),
      h('span', {}, numText(x.text), tip ? h('b', {class: 'hn-tip'}, '・', tip) : null, noPack(r, x.text),
        off.includes(x) ? h('small', {class: 'nofirm'}, '（這幾個角按了也不改' + (cardReadOf(r) ? '這一次的' : '') + '分數）') : null)));
  }
  // 第 10 輪 Q-019e：掃光查壓痕只查得到沒有圖案的地方（方法本身的限制：不是原因、不改分數）。第一屏寫一次，點了到 04
  if (vv.dent_scope_text) lines.push(h('a', {class: 'hn cond', href: '#sec-limits', onclick: jump('#sec-limits')}, icon('info'), h('span', {}, numText(vv.dent_scope_text))));
  if (pc && vv.state !== 'insufficient' && !vv.predicted && (cap || (pc.basis || []).length)) {   // 有預測分數時章上已經寫了
    lines.push(h('a', {class: 'hn cond', href: '#sec-why', onclick: jump('#sec-why')}, icon('info'),
      h('span', {}, cap ? '照 PSA 公布的文字，卡況最多到 ' : '照 PSA 公布的文字，卡況上不了 10，最多幾分推不出來', cap ? h('b', {class: 'num'}, 'PSA ' + cap) : null, '（置中另外算）')));
  }
  if (vv.slab && vv.slab.source !== 'label') {
    // 在評級盒裡，但標籤上的分數沒讀到：一按就去填（放進卡片了就填在卡片上；不在收藏裡就填在這一筆最下面）
    const to = S.place && S.place.card ? '#/card/' + S.place.card.id + '/psa' : null;
    lines.push(h('div', {class: 'hn slabq'}, icon('info'), h('span', {}, numText(vv.slab.text || '在評級盒裡，標籤上的分數沒讀到')),
      h('a', {class: 'btn ink small', href: to || '#sec-grade', onclick: to ? null : jump('#sec-grade')}, '填上標籤的分數')));
  }
  const low = Object.keys(r.faces).filter((f) => (r.faces[f].quality || {}).confidence === '低');
  const wide = Object.keys(r.faces).filter((f) => (r.faces[f].warnings || []).some((w) => w.includes('超廣角')));
  if (low.length || wide.length) {
    lines.push(h('a', {class: 'hn photo', href: '#sec-photo', onclick: jump('#sec-photo')}, icon('alert'),
      h('span', {}, [low.length ? low.map((f) => FACE[f]).join('、') + '照片可信度低' : null, wide.length ? wide.map((f) => FACE[f]).join('、') + '是超廣角拍的，小傷會比較糊' : null].filter(Boolean).join('；'))));
  }
  return lines.length ? h('div', {class: 'hero-notes'}, lines) : null;
}

function exLegend(r, f) {
  // 斜線的原因照這一面真正的情況寫：滿版卡的邊和角是看過但不能說乾淨（重拍也一樣，不叫人重拍）、照片糊了要重拍、其他是反光
  const d = r.faces[f] || {}, foil = zoneSkip({}, d) === FOIL_WHY, blur = !!(d.quality || {}).blurry;
  const done = gradedOf(r);
  const hatch = blur ? '斜線＝照片糊了，機器沒判' + (done ? '' : '（拿穩、等對好焦再拍一次）')
    : foil ? ['斜線＝滿版卡的邊和角：看過了，很淡的磨白可能看漏，沒有記號不代表乾淨', dragHint(r, f)]
      : newMask(d) ? ['斜線＝照片在這裡看不出露出白紙的小白點，沒有看白點和磨白', dragHint(r, f)]
        : ['斜線＝照片上反光，機器沒判', hasVideo(r, f) ? dragHint(r, f) : done ? '' : '（換個角度再拍就看得到）'];
  return h('div', {class: 'ex-legend', 'aria-label': '記號的意思'},
    h('span', {}, glyph('dmg'), '傷痕'), h('span', {}, glyph('weak'), '很弱'), h('span', {}, glyph('stain'), '污漬'),
    h('span', {}, glyph('unsure'), '分不出'), Object.values((r.labels || {})[f] || {}).includes('print') ? h('span', {}, glyph('print'), '印刷瑕疵') : null, h('span', {}, glyph('unk'), hatch),
    h('span', {class: 'lg-row2'}, '四角外：紅＝磨白或疑似磨白，數字是分數／灰線＝有一點白／勾＝沒看到／虛線＝沒檢查'));
}

function setFace(f) {
  if (f === S.face) return;
  stopTour('silent');
  Object.assign(S, {face: f, view: 'original', adj: null, rep: null, sel: null});
  S.drawHero();
}

// ---------------------------------------------------------------- 底部抽屜：一個候選

function findingOrder(r) {
  // 全部候選照判定的順序排：明顯的傷痕 → 很弱的 → 污漬和分不出來（兩面一起），沒列在判定裡的接在最後
  const vv = verdictOf(r), seen = new Set(), out = [];
  const add = (f, id) => { const k = f + '|' + id; if (!seen.has(k) && cand(r, f, id)) { seen.add(k); out.push({face: f, id}); } };
  [...vv.blockers, ...vv.weak, ...vv.prints, ...vv.stains, ...vv.shade, ...vv.explained, ...(vv.dust ? vv.dust.items : [])].forEach((b) => add(b.face, b.id));
  for (const f of ['front', 'back']) for (const c of ((r.faces[f] || {}).candidates || [])) add(f, c.id);
  return out;
}

function scoreBar(score, big) {
  // 分數畫成一條；直線 = 3.0（過了才算明顯的傷痕候選）
  const W = big ? 300 : 44, H = big ? 30 : 6, y = big ? 10 : 1.5, hh = big ? 6 : 3, max = 15;
  const b = svg('svg', {viewBox: '0 0 ' + W + ' ' + H, class: 'scorebar' + (big ? ' big' : ''), 'aria-hidden': 'true'});
  b.append(svg('rect', {class: 'sb-bg', x: 0, y, width: W, height: hh}));
  b.append(svg('rect', {class: 'sb-fill', x: 0, y, width: Math.min(score, max) / max * W, height: hh}));
  const tx = STRONG / max * W;
  b.append(svg('line', {class: 'sb-tick', x1: tx, x2: tx, y1: big ? 4 : 0, y2: big ? y + hh + 4 : 6}));
  if (big) {
    b.append(svg('text', {class: 'sb-lab', x: tx + 4, y: 28}, '3.0 以上算明顯'));
    b.append(svg('text', {class: 'sb-lab', x: W, y: 28, 'text-anchor': 'end'}, '15+'));
  }
  return b;
}

function pickRow(cur, on, withPrint, withFaint) {
  // 標記的按鈕：是傷／不是／印刷瑕疵（第 7c 輪）。再按一次亮著的那個 = 取消（on 收到同一個值，呼叫的地方送 null）。
  // withPrint：伺服器認得「印刷瑕疵」才放第三個（舊的伺服器會回 400）；已經標了印刷瑕疵的照樣放，才取消得掉
  // withFaint：第 10 輪 K-001「看不出來」，放在「不是」旁邊，規則和 withPrint 一樣。四個按鈕排成兩排兩個（375 寬一排四個字會擠）
  const b = (v, cls, mark, word) => h('button', {class: 'btn pick ' + cls + (cur === v ? ' on' : ''), 'aria-pressed': String(cur === v), onclick: () => on(v)}, mark, word);
  return h('div', {class: 'sh-act' + (withPrint && withFaint ? ' four' : withPrint || withFaint ? ' three' : '')},
    b('damage', 'is', glyph('dmg'), '是傷'), b('not', 'not', icon('cross'), '不是'),
    withFaint ? b('faint', 'fnt', icon('eyeoff'), '看不出來') : null,
    withPrint ? b('print', 'prt', glyph('print'), '印刷瑕疵') : null);
}

async function setLabel(key, value) {
  // 是傷／不是：存到伺服器，判定跟著重算；再按一次同一個 = 取消
  const r = S.r, cur = labelsOf(r, key.face)[key.id];
  try {
    const j = await api('/api/scan/' + r.id + '/label', {face: key.face, id: key.id, value: cur === value ? null : value});
    show(labelRes(freshCard(j)));
    if (cand(S.r, key.face, key.id)) openSheet(key); else { closeSheet(); toast('收回了，判定重新算過了'); }   // 你補報的，取消「是傷」就是收回
  } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); }
}

function openSheet(key) {
  const r = S.r, order = findingOrder(r), sh = document.querySelector('#sheet');
  const c = cand(r, key.face, key.id);
  if (!c) return;
  stopTour('silent');
  S.lightSubs.clear();
  if (S.adj || S.rep || key.face !== S.face) { S.adj = S.rep = null; if (key.face !== S.face) { S.face = key.face; S.view = 'original'; } S.drawHero(); }
  S.sel = key;
  document.documentElement.classList.add('sheet-open');
  if (window.scrollY > 0) window.scrollTo(0, 0);                 // 抽屜打開時卡片要在上面露出來
  const f = key.face, i = order.findIndex((k) => k.face === f && k.id === key.id);
  const step = (n) => openSheet(order[(i + n + order.length) % order.length]);
  const ai = (((r.ai || {})[f] || {}).verdicts || []).find((x) => x.id === c.id), lab = labelsOf(r, f)[c.id], g = candGlyph(c, lab);
  const canPrt = (verdictOf(r).canPrint && printable(c)) || lab === 'print';     // 第三個按鈕：伺服器認得、不是角或壓痕；已經標了的照樣放
  const canFnt = verdictOf(r).canFaint || lab === 'faint';                        // 第 10 輪 K-001：「看不出來」伺服器認得才放；已經標了的照樣放
  put(sh,
    h('div', {class: 'sh-head k-' + g},
      h('button', {class: 'btn sq', 'aria-label': '上一個', onclick: () => step(-1)}, icon('left')),
      h('span', {class: 'badge b-' + g}, h('i', {}, candTag(c))),
      // 你標了印刷瑕疵：標題先寫印刷瑕疵，程式原本看成什麼放在小一行（第 7d 輪）
      h('div', {class: 'sh-title'}, h('b', {}, c.where_zh), h('span', {}, FACE[f] + '・' + (lab === 'print' ? PRINT_WORD : ownerKind(r, f, c).kind_zh || c.kind_zh)),
        lab === 'print' ? h('small', {class: 'was'}, '程式原本看成' + c.kind_zh) : null),
      h('span', {class: 'sh-pos num'}, (i + 1) + '/' + order.length),
      h('button', {class: 'btn sq', 'aria-label': '下一個', onclick: () => step(1)}, icon('right')),
      h('button', {class: 'btn sq', 'aria-label': '關掉', onclick: closeSheet}, icon('close'))),
    h('div', {class: 'sh-body'},
      h('div', {class: 'sh-top'},
        h('div', {class: 'sh-pair'}, spotPanes(r, f, c), lightCurve(f, c)),
        h('div', {class: 'sh-score'},
          c.reported ? null : [h('small', {}, '分數'), h('b', {class: 'num'}, fix(c.score, 1))], tagChip(g, candWord(c, lab)))),
      c.class === 'slab_ref' ? h('p', {class: 'note'}, SLAB_REF_TEXT + '。不算傷，也不用重拍；卡片拿出盒子以後才看得準。')
        : lab === 'print' ? h('p', {class: 'note'}, '你標了印刷瑕疵（出廠就有）：不算傷，這裡的分數不用看。')
        : lab === 'faint' && faintKept(r, f, c.id) ? h('p', {class: 'note'}, (faintKeptOf(r, f, c.id).text || FAINT_HELP_SURE.replace(/。$/, '')) + '。' + FAINT_UNDO)
        : lab === 'faint' ? h('p', {class: 'note'}, FAINT_NOTE)
        : isShade(c) && lab !== 'damage' ? h('p', {class: 'note'}, '這一段的壓痕當成沒有檢查：不算傷，也不算檢查過。看得到凹下去才按「是傷」，其他不用按。')
        : ownerKind(r, f, c).text ? h('p', {class: 'note'}, ownerKind(r, f, c).text)
        : c.reported ? h('p', {class: 'note'}, lab === 'damage' ? '你補報的，程式沒有列出來。和你按「是傷」一樣算進分數。' : '你補報的，後來改了答案：不算傷。')
        : c.class === 'damage' ? scoreBar(c.score, true) : h('p', {class: 'note'}, (c.relief ? '掃光看到的形狀分不出來的不算傷痕' : '污漬和分不出來的點不算傷痕')
          + '，分數只是和周圍差多少，沒有「3.0 算明顯」這條線。' + (gradedOf(r) ? '' : c.relief ? reliefTodo(r) : '清潔後重拍還在的，才當成傷。')),
      careLine(r, f, c),
      h('dl', {class: 'kv'},
        h('dt', {}, '大小'), h('dd', {class: 'num'}, c.size_unknown ? '照片上量不出來，當成最小的' : fix(c.w_mm, 1) + ' × ' + fix(c.h_mm, 1) + ' mm' + (c.size_mm ? '・長 ' + fix(c.size_mm, 1) + ' mm' : '')),
        h('dt', {}, '從哪裡看到'), h('dd', {}, (c.sources || []).map((s) => h('span', {class: 'tag'}, SRC[s] || s)),
          c.shots ? h('span', {class: 'tag'}, c.shots.length > 1 ? '兩張都看得到' : (c.shots[0] === 'A' ? '只有第一張看得到' : '只有第二張看得到')) : null),
        c.confidence ? [h('dt', {}, '可信度'), h('dd', {}, c.confidence, level(c.confidence))] : null,
        lab ? [h('dt', {}, '你標了'), h('dd', {}, LAB_WORD[lab] || lab)] : null),
      h('ul', {class: 'factors'}, [c.strength_text, c.print_text, (c.class !== 'damage' || undecOf(c, lab)) && !ownerKind(r, f, c).text ? c.class_text : null, !lab && (c.glint_check || {}).hint || null,   // hint：第 13b 輪 Q-034，影片格數不夠，分不出是不是切邊的反光
        c.class !== 'slab_ref' && c.doubt_text ? c.doubt_text + (lab || c.glare || !c.doubt_merge_text ? '' : '；' + c.doubt_merge_text) : null].filter(Boolean).map((t) => h('li', {}, t))),
      ai ? h('div', {class: 'ai-say'}, icon('spark'), h('p', {}, h('b', {}, 'AI 的看法：' + (AI_LABEL[ai.label] || ai.label)), '（把握 ' + pct(ai.confidence) + '）' + (ai.reason ? '。' + ai.reason : '')))
        : h('a', {class: 'ai-say none', href: '#sec-ai', onclick: (e) => { e.preventDefault(); closeSheet(); goTo(document.querySelector('#sec-ai')); }},
          icon('spark'), h('p', {}, 'AI 還沒看過這一個。要看的話到「AI 複判」送出（可以不用）。')),
      c.reported ? h('button', {class: 'btn line wide', onclick: () => dropReport(key)}, icon('undo'), '收回這個補報') : null,
      c.class !== 'slab_ref' && canPrt && !isShade(c) ? h('p', {class: 'note pick-help'}, glyph('print'), PRINT_HELP) : null,
      c.class !== 'slab_ref' && canFnt && !isShade(c) ? h('p', {class: 'note pick-help'}, icon('eyeoff'), sureAlone(r, f, c.id) ? FAINT_HELP_SURE : FAINT_HELP) : null),
    c.class === 'slab_ref' ? h('div', {class: 'sh-act one'}, h('button', {class: 'btn pick', onclick: closeSheet}, '知道了')) : pickRow(lab, (v) => setLabel(key, v), canPrt, canFnt));
  sh.hidden = false;
  sh.setAttribute('aria-label', FACE[f] + ' ' + candTag(c) + ' ' + c.where_zh);
  requestAnimationFrame(() => { if (S.ex && S.ex.face === f && S.sel === key) S.ex.focus(c); });   // 抽屜在這一格之內就被關掉或換了一個，就不要再放大
  if (S.ex) {
    S.ex.upgrade();
    const ex = S.ex;
    ex.light.when(() => { const q = ex.light.peakOf(c.id); if (S.sel === key && q && q.frame != null) ex.light.frame(q.frame); });   // 光先停在這一處推算起來最容易看到的那一格
  }
  if (S.redrawLists) S.redrawLists();
}

function closeSheet() {
  const sh = document.querySelector('#sheet');
  if (sh.hidden) return;
  sh.hidden = true;
  put(sh);
  S.sel = null;
  S.lightSubs.clear();
  document.documentElement.classList.remove('sheet-open');
  if (S.ex) S.ex.fit();
  if (S.redrawLists) S.redrawLists();
}

function openModal(what) {
  // what = 圖的網址，或一個已經組好的節點（置中的放大圖）
  const m = document.querySelector('#modal');
  put(m.querySelector('.modal-scroll'), typeof what === 'string' ? h('img', {src: what, alt: ''}) : what);
  m.hidden = false;
}
document.querySelector('#modal').addEventListener('click', (e) => { e.currentTarget.hidden = true; });
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') { stopTour(); closeSheet(); document.querySelector('#modal').hidden = true; } });

// ---------------------------------------------------------------- 00 為什麼

function reasonsSection(r) {
  const vv = verdictOf(r);
  const gly = {centering: 'unsure', damage: 'dmg', stain: 'stain', unchecked: 'unk', slab: 'slab', slab_ref: 'ref', print: 'print'};
  // 評級盒的兩行（標籤上讀到的、本程式隔著盒子估的）和隔著盒子看到的：不是「沒檢查的地方」，各有自己的去處
  const toCard = S.place && S.place.card ? '#/card/' + S.place.card.id : null;
  const SUB = {slab: (x) => (/^本程式/.test(x.text) ? '本程式自己估的，只拿來和標籤比' : '標籤上讀到的') + (toCard ? '・點了看這張卡' : '・點了看章'),
    slab_ref: () => '隔著盒子看到的・只供參考，不算傷', print: () => '你標的・出廠就有，不算傷'};
  // 印刷瑕疵那一句（伺服器的 verdict.print.text）：原因最多 4 個，10 還有機會時它是最後一個、常被擠掉。不在原因裡就補在最後，只出現一次
  const reasons = vv.print && vv.print.text && !vv.reasons.some((x) => x.kind === 'print')
    ? vv.reasons.concat([{kind: 'print', face: null, ids: vv.prints.map((p) => p.id), text: vv.print.text, info: true}]) : vv.reasons;
  const facts = centeringFacts(r);
  const jump = (sel) => goTo(document.querySelector(sel));
  const row = (x, i) => {
    const cf = worstFact(facts.filter((ff) => !x.face || ff.face === x.face));
    const kind = x.kind === 'centering' ? ST_GLY[(cf || {}).state || 'unk'] : (gly[x.kind] || 'unk');
    const first = (x.ids || []).map((id) => findCand(r, id, x.face)).find(Boolean);
    const go = (e) => {
      e.preventDefault();
      if (x.kind === 'slab') { if (toCard) location.hash = toCard; else jump('#sec-top'); return; }
      if (x.kind === 'slab_ref' && !first) { jump('#sec-ref'); return; }
      if (first) openSheet(first);
      else jump(x.kind === 'centering' ? '#sec-center' : (x.kind === 'stain' ? '#sec-stain' : (x.kind === 'damage' || x.kind === 'print' ? '#sec-dmg' : '#sec-limits')));
    };
    return h('a', {class: 'reason k-' + x.kind, href: '#', onclick: go},
      h('span', {class: 'reason-no num'}, String(i + 1).padStart(2, '0')), glyph(kind),
      h('span', {class: 'reason-main'}, h('b', {}, numText(x.text), noPack(r, x.text)), h('small', {}, SUB[x.kind] ? SUB[x.kind](x) + (first ? '・' + x.ids.length + ' 個記號' : '') : first ? x.ids.length + ' 個記號・點了從第一個開始看，抽屜裡按下一個'
        : (x.kind === 'centering' ? '看置中' : (/反光|閃膜/.test(x.text) && !SHADE_RE.test(x.text) ? ['看沒檢查的地方', tipAfter('・', r, x.face || S.face)] : '看沒檢查的地方')))),
      icon('chev', 'dim'));
  };
  const nUnk = vv.note_items.filter((n) => n.kind === 'unchecked' && !notYet(n)).length;
  const q = Object.keys(r.faces).map((f) => FACE[f] + ' ' + ((r.faces[f].quality || {}).confidence || '—')).join('・');
  const pc = vv.psa_condition;
  const condBox = pc && vv.state !== 'insufficient' ? h('div', {class: 'cond'},
    h('h3', {class: 'label'}, '照 PSA 公布的分級文字（角、邊、表面，置中另外算）'),
    capText(pc) ? h('p', {class: 'cond-cap'}, '卡況最多到 ', h('b', {class: 'num'}, 'PSA ' + capText(pc)))
      : h('p', {class: 'cond-cap none'}, pc.basis && pc.basis.length ? '上不了 PSA 10，但最多到幾分推不出來' : '沒有確定的卡況問題，推不出上限'),
    pc.basis && pc.basis.length ? h('ul', {class: 'notes'}, pc.basis.map((t) => h('li', {}, t))) : null,
    pc.calibrated ? null : h('p', {class: 'note'}, '這是照 PSA 文字推的卡況上限（置中另外算），還沒有用真實送評的分數校正過。章上的分數是把卡況和置中一起看的預測。')) : null;
  return h('section', {class: 'sec', id: 'sec-why'}, secHead('00', '為什麼', vv.estimate && vv.state === 'check' ? '預估 PSA ' + vv.estimate.grade : vv.state_text || null),
    vv.modern ? h('div', {class: 'reasons'}, reasons.length ? reasons.map(row) : h('p', {class: 'note pad'}, certText(vv.reason)))
      : h('div', {class: 'lim plain'}, h('p', {}, certText(vv.reason)), h('p', {class: 'note'}, '這一筆是舊版程式算的，沒有分成「上不了／要先確認／看不到阻礙」。按最下面的「重新計算這一筆」會照新的方式判。')),
    condBox,
    h('a', {class: 'unk-link', href: '#sec-limits', onclick: (e) => { e.preventDefault(); jump('#sec-limits'); }},
      glyph('unk'), h('span', {}, h('b', {}, vv.state === 'insufficient' ? '照片不足：整張卡都沒有檢查' : (vv.modern ? (nUnk ? nUnk + ' 個地方沒檢查' : '沒有列出沒檢查的地方') : '註記和沒檢查的地方')),
        h('small', {}, '沒檢查不等於沒問題，點這裡看是哪些')), icon('chev')),
    h('p', {class: 'sure'}, h('span', {}, '照片可信度 ', h('b', {}, vv.confidence || '—'), level(vv.confidence)), h('span', {class: 'dim'}, q)));
}

// ---------------------------------------------------------------- 01 置中

function regFigure(r, f) {
  // 卡片照片＋印刷框（照量到的四個點畫，不是畫一個正的方框）＋四邊的邊框寬度
  const d = r.faces[f], a = d.centering, m = d.centering_manual, sides = ((m && m.sides) || a.sides);
  const g = svg('svg', {viewBox: '-1 -1 ' + VB_W + ' ' + VB_H, preserveAspectRatio: 'none', 'aria-hidden': 'true'});
  if (d.outline) g.append(svg('polygon', {class: 'edge', points: d.outline.map((p) => p.join(',')).join(' ')}));
  if (d.frame_quad) g.append(svg('polygon', {class: 'frame', points: d.frame_quad.map((p) => p.join(',')).join(' ')}));
  if (m) {
    const l = m.lines_mm;
    g.append(svg('rect', {class: 'frame man', x: l.left, y: l.top, width: l.right - l.left, height: l.bottom - l.top}));
  }
  const q = d.frame_quad, facts = centeringFacts(r).filter((x) => x.face === f);
  const hot = (ax) => { const x = facts.find((y) => y.axis === ax); return x ? x.state !== 'ok' : false; };
  if (q) {
    // 四邊中點：從卡片邊到印刷框的量測線
    const mid = (i, j) => [(q[i][0] + q[j][0]) / 2, (q[i][1] + q[j][1]) / 2];
    const T = mid(0, 1), B = mid(3, 2), L = mid(0, 3), R = mid(1, 2);
    const dim = (x1, y1, x2, y2, ax) => g.append(svg('line', {class: 'dim' + (hot(ax) ? ' hot' : ''), x1, y1, x2, y2}));
    dim(T[0], 0, T[0], T[1], 'tb'); dim(B[0], B[1], B[0], H_MM, 'tb'); dim(0, L[1], L[0], L[1], 'lr'); dim(R[0], R[1], W_MM, R[1], 'lr');
  }
  const lab = (side, cls) => h('span', {class: 'rf-lab ' + cls + (hot(side === 'top' || side === 'bottom' ? 'tb' : 'lr') ? ' hot' : '')}, h('span', {class: 'num'}, fix(sides[side].width_mm, 2)));
  // 頁面上用 12 px/mm 的小圖（第一屏已經載過），點開放大才載 30 px/mm 的原圖；都只露出卡片
  const clip = cardClip(d.outline);
  const parts = (hi) => [h('div', {class: 'rf-card'}, h('img', {src: imgUrl(r, f, hi ? 'original' : 'still'), alt: FACE[f] + '的卡片和量到的印刷框', loading: 'lazy', style: clip ? 'clip-path:' + clip : null}), g.cloneNode(true)),
    lab('top', 'rf-t'), lab('bottom', 'rf-b'), lab('left', 'rf-l'), lab('right', 'rf-r')];
  // 點一下放大到整個螢幕，自己確認框線有沒有貼著印刷框
  return h('button', {class: 'regfig', 'aria-label': '放大看' + FACE[f] + '的印刷框', onclick: () => openModal(h('div', {class: 'regfig'}, parts(true)))},
    parts(false), icon('fit', 'zoom-ico'));
}

function startAdjust(r, f) {
  const d = r.faces[f], m = d.centering_manual;
  closeSheet();
  Object.assign(S, {face: f, view: 'original', marks: true, rep: null,
    adj: {face: f, corners: m ? m.corners_mm.map((p) => p.slice()) : [[0, 0], [W_MM, 0], [W_MM, H_MM], [0, H_MM]], lines: Object.assign({}, frameOf(d))}});
  if (S.toTab) S.toTab('photo');                                // 細節頁：調框線在「照片」那一頁的卡片上
  window.scrollTo(0, 0);
  S.drawHero();
}

// 和 grade.measured / grade.full_art_text 同一條規則、同一句話（以前的結果，沒有 axes 的）
const measuredCen = (c) => !!(c && c.ok && [c.lr, c.tb, c.worst].every((v) => typeof v === 'number' && v >= 50 && v <= 100));
const fullArtText = (f) => FACE[f] + '是沒有印刷邊框的滿版卡：這一面的置中程式還不會量，置中只看' + (f === 'front' ? '背面' : '正面') + '（PSA 還是會看圖案的位置）';

// 第 14 輪：每個方向自己怎麼量的、算不算進分數（伺服器的 centering.axes[lr|tb]，frameless.py）。以前的結果、手動框線沒有 axes：不畫
const RUNG = {frame: '整條印刷框', partial: '露出來的一段印刷框', picture_frame: '和官方圖比（官方圖有印刷框）', picture: '和官方圖比（官方圖也沒有印刷框）', soft: '漸層邊框'};
const rung = (x) => (x.why === 'uneven' ? '四邊本來就不一樣寬的邊框' : x.why === 'dotted' ? '一點一點的線，不像印刷框' : x.why === 'unchecked' ? '照片裡找到的線' : RUNG[x.source]);   // 第 14b 輪：沒有官方圖核對過的線，不說是印刷框
const USE_WORD = {cap: '算進分數', show: '只給你看，不算進分數', none: '沒有量到'};
const wayLine = (x) => h('p', {class: 'note axis-way'}, '怎麼量的：' + (rung(x) || '沒有量到') + '・' + (USE_WORD[x.use] || ''));
function axisRow(ax, x) {
  // 有一個方向沒算進分數的那一面：一個方向一塊（讀數、怎麼量的、算不算），句子照伺服器的（誤差寫在裡面）
  const has = x.pct != null, st = x.use === 'cap' ? {inside: 'ok', outside: 'bad', unknown: 'edge'}[(x.limits || {})['55']] : null;   // 算進分數的才和 PSA 10 的門檻比
  return h('div', {class: 'axis axis-one' + (x.use === 'cap' ? '' : ' axis-show')},
    h('span', {class: 'axis-lab'}, ax === 'lr' ? '左 / 右' : '上 / 下'),
    has ? h('span', {class: 'axis-val num'}, fix(x.pct, 1), h('i', {}, '/'), h('span', {}, fix(100 - x.pct, 1)))
      : x.mm != null ? h('span', {class: 'axis-val num'}, h('span', {}, fix(Math.abs(x.mm), 2) + ' mm')) : null,
    x.use !== 'cap' ? tagChip('unk', USE_WORD[x.use] || '') : st ? tagChip(ST_GLY[st], ST_WORD[st]) : null,
    x.use === 'none' ? null : h('p', {class: 'axis-sub'}, h('b', {}, (rung(x) || '') + (x.use === 'cap' ? '・' + USE_WORD.cap : ''))),
    h('p', {class: 'note'}, numText(String(x.text || '').replace(/^(左右|上下)：/, ''))));
}
const axisRows = (axes) => h('div', {class: 'axes axes-one'}, ['lr', 'tb'].filter((ax) => axes[ax]).map((ax) => axisRow(ax, axes[ax])),
  ['lr', 'tb'].some((ax) => axes[ax] && axes[ax].use !== 'none') ? h('p', {class: 'note'}, '判斷有沒有超過線，用的是 ± 的兩倍。') : null);
// 各家上限下面那一句：只有一個方向算進去（caps 的 measured 和 assumed 都有這一面），或兩個方向都沒有
const capsOpen = (d, f) => { const n = ['lr', 'tb'].filter((ax) => d.centering.axes[ax].use === 'cap');
  return FACE[f] + (n.length ? '的置中只有' + (n[0] === 'lr' ? '左右' : '上下') + '算進去：上面的上限不看另一個方向，不代表整張卡。' : '的置中沒有算進去：上面的上限只看另一面，不代表整張卡。'); };
const openAxes = (d) => !!(d && !d.centering_manual && d.centering && !d.centering.ok && d.centering.axes);

function centeringSection(r) {
  const facts = centeringFacts(r), lims = verdictOf(r).limits;
  const faceBlock = (f) => {
    const d = r.faces[f], a = d.centering, m = d.centering_manual, c = m || a, lim = lims ? lims[f] : null;
    const want = lim != null ? 'PSA 10 要 ' + lim + ' / ' + (100 - lim) + ' 以內' : '';
    const adjBtn = d.ok && !((d.print_match || {}).lost || []).length ? h('button', {class: 'btn line small', onclick: () => startAdjust(r, f)}, icon('frame'), '線不準？調整框線') : null;
    if (openAxes(d)) {
      return h('div', {class: 'cface'}, h('h3', {class: 'label'}, h('b', {}, FACE[f]), want ? h('span', {}, want) : null), axisRows(a.axes), adjBtn);
    }
    if (d.full_art && !measuredCen(c)) {                 // 以前的結果，滿版卡：程式還不會量這一面的置中（不是照片的問題），和判定的註記同一句
      return h('div', {class: 'cface'}, h('h3', {class: 'label'}, h('b', {}, FACE[f])),
        h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, '置中：滿版卡'), h('span', {}, fullArtText(f)))), adjBtn);
    }
    if (!c || !c.ok) {
      return h('div', {class: 'cface'}, h('h3', {class: 'label'}, h('b', {}, FACE[f]), want ? h('span', {}, want) : null),
        h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, '置中：量不到'), h('span', {}, (a && a.reason) || '這一面不算過關，也不算沒過'))), adjBtn);
    }
    const fact = (ax) => facts.find((x) => x.face === f && x.axis === ax);
    const axisHead = (ax) => {
      const fct = fact(ax), val = ax === 'lr' ? c.left_pct : c.top_pct, st = fct ? fct.state : null;
      return h('div', {class: 'axis' + (st ? ' st-' + st : '')},
        h('span', {class: 'axis-lab'}, ax === 'lr' ? '左 / 右' : '上 / 下'),
        h('span', {class: 'axis-val num'}, fix(val, 1), h('i', {}, '/'), h('span', {}, fix(100 - val, 1))),
        st ? tagChip(ST_GLY[st], ST_WORD[st]) : h('small', {class: 'note'}, '± ' + fix(c[ax + '_sigma'], 2)));
    };
    const axisGauge = (ax) => {
      const fct = fact(ax);
      if (!fct) return null;
      const e = K_SIGMA * fct.sigma;
      return h('div', {class: 'axis-g'},
        h('p', {class: 'axis-sub'}, h('b', {}, ax === 'lr' ? '左右' : '上下'), '　誤差 ± ', h('span', {class: 'num'}, fix(fct.sigma, 2)),
          fct.state === 'ok' ? '' : '。寬的那一邊 ' + fix(fct.big - e, 1) + '–' + fix(fct.big + e, 1) + '（± 的 ' + K_SIGMA + ' 倍），門檻 ' + lim + (fct.state === 'edge' ? '：門檻落在誤差裡，分不出過不過' : '：扣掉誤差還是超過')),
        gauge(fct), !m && a.axes && a.axes[ax] ? wayLine(a.axes[ax]) : null);
    };
    const notes = Object.entries((a && a.sides) || {}).filter(([, s]) => s.notes && s.notes.length);
    return h('div', {class: 'cface'},
      h('h3', {class: 'label'}, h('b', {}, FACE[f]), want ? h('span', {}, want) : null, h('span', {class: 'cconf'}, m ? '手動框線' : ['量測可信度 ' + a.confidence, level(a.confidence)])),
      h('div', {class: 'cface-row'}, regFigure(r, f), h('div', {class: 'axes'}, axisHead('tb'), axisHead('lr'))),
      axisGauge('tb'), axisGauge('lr'),
      !d.frame_quad && !m ? null : h('p', {class: 'note'}, '青色細線 = 量到的印刷框；四邊的數字 = 邊框寬（mm）。紅色 = 這個方向不在範圍內或分不出來。點圖放大。'),
      m && a && a.ok ? h('p', {class: 'note'}, '判定用的是你手動拉的框線；自動量到的是 左右 ' + fix(a.left_pct, 1) + ' / ' + fix(a.right_pct, 1) + '、上下 ' + fix(a.top_pct, 1) + ' / ' + fix(a.bottom_pct, 1) + '。') : null,
      // 評級盒裡（in_slab），或看起來外面有一層塑膠、但不是評級盒（holder）：置中的誤差都放寬了，同一個框講清楚
      (d.in_slab || d.holder) && a && (a.warnings || []).length ? h('div', {class: 'unk-box'}, glyph('unk'), h('span', {},
        h('b', {}, d.in_slab ? '隔著評級盒量的：誤差比較大' : '外面好像有一層塑膠殼：置中的誤差比較大'), a.warnings.map((w) => h('span', {}, w)))) : null,
      a && a.ok && a.confidence !== '高' && notes.length ? h('ul', {class: 'notes'}, notes.map(([k, s]) => s.notes.map((n) => h('li', {}, SIDE[k] + '邊：' + n)))) : null,
      adjBtn);
  };
  return h('section', {class: 'sec', id: 'sec-center'},
    secHead('01', '置中', lims ? 'PSA 10 門檻：正面 ' + lims.front + '/' + (100 - lims.front) + '・背面 ' + lims.back + '/' + (100 - lims.back) : null),
    Object.keys(r.faces).filter((f) => r.faces[f].located).map(faceBlock),
    capsBox(r));
}

function capsBox(r) {
  if (!r.caps || !r.caps.companies) return null;
  if (!r.caps.companies[S.cap]) S.cap = Object.keys(r.caps.companies)[0];
  const detail = h('div', {class: 'cap-detail'});
  const num = (g) => String(g).split(' ')[0];
  const tiles = h('div', {class: 'caps', role: 'tablist'});
  // 第 11 輪 P-301a：有一面的置中沒有量到（caps.assumed）：上限只看量到的那一面，每一格都寫「最多 」，不寫「確定」
  const one = (r.caps.assumed || []).length > 0, half = (r.caps.assumed || []).some((f) => (r.caps.measured || []).includes(f));   // half：第 14 輪，有一面只算進一個方向
  const draw = () => {
    put(tiles, Object.entries(r.caps.companies).map(([name, c]) => h('button', {class: 'cap' + (name === S.cap ? ' on' : ''), role: 'tab', 'aria-selected': name === S.cap ? 'true' : 'false',
      onclick: () => { S.cap = name; draw(); }},
      h('span', {class: 'cap-co'}, name), h('b', {class: 'num'}, one ? h('small', {class: 'cap-max'}, '最多 ') : null, num(c.grade)),
      h('span', {class: 'cap-range'}, half ? '沒有量完' : one ? '只量一面' : c.borderline ? num(c.worst_case) + '–' + num(c.best_case) : '確定'))));   // 修復輪 R3-5：只量一面時範圍也只算那一面，一律寫「只量一面」
    const c = r.caps.companies[S.cap];
    put(detail,
      h('p', {}, h('b', {}, S.cap + ' 置中' + (one ? '最多 ' : '最高 ') + c.grade), c.borderline ? '，在門檻邊緣（' + c.worst_case + ' ～ ' + c.best_case + '）' : ''),
      h('p', {class: 'note'}, c.verified === true ? '門檻是官方公布的。' : (c.verified === 'partial' ? '有幾列門檻對過官方頁面，其餘是第三方整理的（哪幾列見下面）。' : '門檻是第三方整理的，官方沒有確認。')),
      c.source ? h('p', {class: 'note'}, '來源：' + c.source) : null,
      c.note ? h('p', {class: 'note'}, c.note) : null);
  };
  draw();
  return h('div', {class: 'capbox'}, h('h3', {class: 'label'}, '各家的置中上限・只看置中'), tiles, detail,
    (r.caps.assumed || []).filter((f) => openAxes(r.faces[f])).map((f) => h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, capsOpen(r.faces[f], f)))),
    (r.caps.assumed || []).filter((f) => !openAxes(r.faces[f]) && !(r.faces[f] || {}).full_art).length ? h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, r.caps.assumed.filter((f) => !openAxes(r.faces[f]) && !(r.faces[f] || {}).full_art).map((f) => FACE[f]).join('、') + '的置中沒有量到：上面的上限只看量到的那一面，不代表整張卡。')) : null,
    (r.caps.assumed || []).filter((f) => !openAxes(r.faces[f]) && (r.faces[f] || {}).full_art).map((f) => h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, fullArtText(f)))));
}

// ---------------------------------------------------------------- 02 傷痕、03 污漬（清單，點一行打開抽屜）

function findRow(r, f, c) {
  const lab = labelsOf(r, f)[c.id], g = candGlyph(c, lab), on = S.sel && S.sel.face === f && S.sel.id === c.id;
  return h('button', {class: 'frow k-' + g + (on ? ' sel' : '') + (labOf(r, f, c) ? ' lab-' + labOf(r, f, c) : ''), onclick: () => openSheet({face: f, id: c.id})},
    h('span', {class: 'badge b-' + g}, h('i', {}, candTag(c))),
    spotThumb(r, f, c),
    h('span', {class: 'frow-t'}, h('b', {}, FACE[f] + ' ' + c.where_zh), h('small', {}, (undecOf(c, lab) ? UNDEC_WORD[undecOf(c, lab)] + '・' : '') + (ownerKind(r, f, c).kind_zh || c.kind_zh) + '・' + (c.sources || []).map((s) => SRC[s] || s).join('、')),
      lab ? h('em', {}, '你標了：' + (LAB_WORD[lab] || lab) + (lab === 'faint' && faintKept(r, f, c.id) ? '（照片上量得很清楚，照樣算）' : '')) : null),
    c.reported ? h('span', {class: 'frow-s'}) : h('span', {class: 'frow-s'}, h('b', {class: 'num'}, fix(c.score, 1)), c.class === 'damage' ? scoreBar(c.score) : null));
}

// 第 14 輪：掃光影片在沒有反光的格裡、卡邊上多看到的白（伺服器的 faces[面].rim）：不是候選、不算進分數，沒有「是傷／不是」。
// 官方圖那裡也印了淺色的（print）收起來。以前的結果、沒有掃光影片的沒有 rim；一個都沒有也不寫（沒有記號不代表乾淨）
function rimSection(r) {
  const all = ['front', 'back'].flatMap((f) => (((r.faces || {})[f] || {}).rim || []).map((c) => [f, c]));
  if (!all.length) return null;
  const src = (c) => '/api/scan/' + r.id + '/crop/' + c.crop + '?v=' + r.seconds;
  const row = ([f, c]) => h('button', {class: 'frow k-unsure rim', 'aria-label': '放大看' + FACE[f] + c.where_zh, onclick: () => c.crop && openModal(src(c))},
    h('span', {class: 'badge b-unsure'}, glyph('unsure')), spotThumb(r, f, c),
    h('span', {class: 'frow-t'}, h('b', {}, numText(FACE[f] + ' ' + c.where_zh)), h('small', {}, numText('約 ' + fix(Math.max(c.w_mm, c.h_mm), 1) + ' mm・分不出來'))),
    h('span', {class: 'frow-s'}, h('b', {class: 'num'}, fix(c.score, 1))));
  const list = all.filter(([, c]) => !c.print).sort((a, b) => b[1].score - a[1].score), prt = all.filter(([, c]) => c.print), rest = list.slice(4);   // 先露最明顯的 4 個
  return h('section', {class: 'msec rim-sec', id: 'sec-rim'}, h('h3', {class: 'msec-h'}, glyph('unsure'), '掃光影片在卡邊多看到的', h('span', {class: 'num'}, String(list.length)), h('small', {}, '不算進分數')),
    list.length ? [h('p', {class: 'note'}, list[0][1].text + '。點一行看放大圖。'), h('div', {class: 'flist'}, list.slice(0, 4).map(row)),
      rest.length ? h('details', {class: 'fold', id: 'rim-rest'}, h('summary', {}, h('span', {}, '另外 ', h('span', {class: 'num'}, String(rest.length)), ' 處，比較不明顯'), icon('down')), h('div', {class: 'flist'}, rest.map(row))) : null] : null,
    prt.length ? h('details', {class: 'fold', id: 'rim-print'}, h('summary', {}, h('span', {}, '可能是印刷 ', h('span', {class: 'num'}, String(prt.length)), ' 處'), icon('down')),
      h('p', {class: 'note'}, prt[0][1].text + '。'), h('div', {class: 'flist'}, prt.map(row))) : null);
}

function listSections(r) {
  const vv = verdictOf(r);
  const rows = (list) => list.map((b) => { const c = cand(r, b.face, b.id); return c ? findRow(r, b.face, c) : null; });
  const labs = Object.values(r.labels || {}).flatMap((o) => Object.values(o || {}));
  const nIs = labs.filter((x) => x === 'damage').length, nNot = labs.filter((x) => x === 'not').length, nPrt = labs.filter((x) => x === 'print').length;
  const nFnt = labs.filter((x) => x === 'faint').length;       // 第 10 輪 K-001
  const unj = Object.keys(r.faces).map((f) => [f, (r.faces[f].unjudged || []).length]).filter(([, n]) => n);
  // 第 14 輪：照片上分不出來、官方圖那裡也印了淺色的（maybe_print）收起來，個數照算
  const mp = (b) => (cand(r, b.face, b.id) || {}).maybe_print, stAll = vv.stains.filter((b) => !mp(b)), stPrt = vv.stains.filter(mp);
  const stains = S.all.stain ? stAll : stAll.slice(0, 6);
  const none = vv.state === 'insufficient';    // 照片不足：什麼都沒找，數字寫 0 會像「檢查過、很乾淨」
  // 第 13 輪：可能是反光、可能是印刷的：分數高也不算在「明顯」裡
  const nUnd = vv.blockers.filter((b) => { const c = cand(r, b.face, b.id); return c && undecOf(c, labOf(r, b.face, c)); }).length;
  return [
    h('section', {class: 'sec', id: 'sec-dmg'}, secHead('02', '傷痕', none ? '沒有檢查' : (vv.blockers.length - nUnd) + ' 明顯・' + (nUnd ? nUnd + ' 可能不是傷・' : '') + vv.weak.length + ' 很弱'),
      h('p', {class: 'note'}, nIs + nNot + nPrt + nFnt ? '你標了：是傷 ' + nIs + ' 個・不是 ' + nNot + ' 個' + (nFnt ? '・看不出來 ' + nFnt + ' 個' : '') + (nPrt ? '・印刷瑕疵 ' + nPrt + ' 個' : '') + '。'
        : '點一行看放大圖，按「是傷」或「不是」' + (vv.canFaint ? '（看過了、肉眼看不出來按「看不出來」）' : '') + (vv.canPrint ? '（出廠就有的印刷小點按「印刷瑕疵」）' : '') + '。分數 3.0 以上才算明顯。'),
      vv.blockers.length ? h('div', {class: 'flist'}, rows(vv.blockers)) : vv.state === 'insufficient' ? h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, '照片不足，沒有找傷痕。'), h('span', {}, '這不代表沒有傷：照上面的說明重拍再判。')))
        : h('div', {class: 'ok-box'}, glyph('ok'), h('span', {}, h('b', {}, '沒有找到明顯的傷痕候選。'), h('span', {}, '只代表檢查到的地方：沒檢查的列在「沒檢查」。'))),
      vv.weak.length ? [h('h3', {class: 'label sub'}, glyph('weak'), '很弱的（分數不到 3）'), h('div', {class: 'flist'}, rows(vv.weak))] : null,
      // 你標成印刷瑕疵的：不是傷，不算在上面的數字裡；列出來才點得開、取消得掉（PSA 怎麼看那一句在「00 為什麼」，這裡不重複）
      vv.prints.length ? [h('h3', {class: 'label sub', id: 'sec-print'}, glyph('print'), PRINT_WORD + '・不算傷'),
        h('div', {class: 'flist'}, rows(vv.prints))] : null),
    h('section', {class: 'sec', id: 'sec-stain'}, secHead('03', '污漬・分不出來', none ? '沒有檢查' : vv.stains.length + ' 處'),
      gradedOf(r) ? (vv.stains.length ? h('div', {class: 'advice'}, icon('drop'), h('p', {}, '這些不算傷痕，也不影響標籤上的分數。')) : null)
        : h('div', {class: 'advice'}, icon('drop'), h('p', {}, stainAdvice(r, vv.stains))),
      vv.stains.length ? h('div', {class: 'flist'}, rows(stains)) : none ? h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, '照片不足，沒有找污漬。'), h('span', {}, '這不代表沒有污漬。')))
        : h('p', {class: 'note pad'}, '沒有疑似污漬或分不出來的點。'),
      stPrt.length ? h('details', {class: 'fold', id: 'sec-maybe-print'}, h('summary', {}, h('span', {}, '可能是印刷 ', h('span', {class: 'num'}, String(stPrt.length)), ' 處'), icon('down')),
        h('p', {class: 'note'}, cand(r, stPrt[0].face, stPrt[0].id).class_text + '。'), h('div', {class: 'flist'}, rows(stPrt))) : null,
      stAll.length > 6 ? h('button', {class: 'btn line wide', onclick: () => { S.all.stain = !S.all.stain; S.redrawLists(); }},
        S.all.stain ? '只顯示前 6 個' : '顯示全部（還有 ' + (stAll.length - 6) + ' 個）') : null,
      // 只在這張照片看到的小白點（伺服器收成一行，第 7e 輪）：一行字（伺服器那一句，有個數），點開才列；每一行照樣點得開、照樣標
      // 標了一個以後清單重畫：打開著的照樣打開（S.dustOpen = 這一次的 id），連著標下一個不用再點開
      vv.dust ? h('details', {class: 'fold dust-fold', id: 'sec-dust', open: S.dustOpen === r.id, ontoggle: (e) => { S.dustOpen = e.target.open ? r.id : null; }}, h('summary', {}, h('span', {}, numText(vv.dust.text)), icon('down')),
        h('div', {class: 'flist'}, rows(vv.dust.items))) : null,
      // 第 23 輪：說得出為什麼不是傷的（在卡外面、是印刷、是亮粉、是燈光）：一行，點開才列，每一行照樣點得開、照樣標
      vv.explained.length ? h('details', {class: 'fold dust-fold', id: 'sec-explained'}, h('summary', {}, h('span', {}, '看過了，不是傷或多半不是 ', h('span', {class: 'num'}, String(vv.explained.length)), ' 處'), icon('down')),
        h('div', {class: 'flist'}, rows(vv.explained))) : null,
      unj.map(([f, n]) => h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, FACE[f] + '另外有 ' + n + ' 個候選落在' + (newMask(r.faces[f]) ? '照片看不出小白點的地方' : '反光區裡')),
        h('span', {}, '機器在照片上沒判、沒有列出來，也不算沒事。', newMask(r.faces[f]) && !hasVideo(r, f) ? null : tipAfter(DO_NOW, r, f, null, '。')))))),
    // 隔著評級盒看到的：只供參考，預設收起來（不算傷、不用重拍）
    vv.slab_refs.length ? h('section', {class: 'sec', id: 'sec-ref'}, secHead('03+', '隔著評級盒看到的', vv.slab_refs.length + ' 處・只供參考'),
      h('details', {class: 'fold ref-fold'}, h('summary', {}, h('span', {}, glyph('ref'), SLAB_REF_TEXT), icon('down')),
        h('p', {class: 'note'}, '這些不算傷、不影響判定，也不用重拍。卡片拿出評級盒以後再掃，才看得準。'),
        h('div', {class: 'flist'}, rows(vv.slab_refs)))) : null];
}

// ---------------------------------------------------------------- 04 沒檢查：註記、四角四邊的帳、掃光涵蓋

function ledger(r) {
  // 四個角、四條邊 × 兩面：磨白多長，或沒檢查
  const faces = Object.keys(r.faces).filter((f) => r.faces[f].ok && r.faces[f].zones);
  if (!faces.length) return h('p', {class: 'note'}, '沒有一面判成功，四個角、四條邊都沒有檢查。');
  const cell = (d, zone, k) => {
    const f = d === r.faces.front ? 'front' : 'back', ask = zone === 'corners' ? askOf(r, f, k) : null;
    if (ask && ask.value) return h('td', {class: ask.value === 'damage' ? 'found' : 'clear'}, glyph(ask.value === 'damage' ? 'dmg' : 'ok'), h('span', {}, OWN_WORD[ask.value]),
      h('button', {class: 'btn small line ask-go', onclick: () => openCorner(f, k)}, '看放大圖'));
    const mine = (d.candidates || []).filter((c) => c.zone + 's' === zone && c.where === k && isSure(r, f, c.id));   // 第 20 輪 Q-052：這裡確定的只有你補報的
    if (mine.some((c) => c.kind === 'whitening') && mine.every((c) => c.reported)) return h('td', {class: 'found'}, glyph('dmg'), h('span', {}, '你補報的'));
    const st = d.zones[zone][k], skip = skipOf(r, d, f, zone, k), sc = zoneScore(d, zone === 'corners' ? 'corner' : 'edge', k, r, f);
    if (skip && ask) return h('td', {class: 'skip'}, glyph('unk'), h('span', {}, skip === FOIL_WHY ? '不能說乾淨' : '沒檢查'), h('small', {}, skip),
      h('button', {class: 'btn small line ask-go', onclick: () => openCorner(f, k)}, '看放大圖自己判'));   // 程式沒判的角：點開放大圖自己判（第 7d 輪）
    if (skip) return h('td', {class: 'skip'}, glyph('unk'), h('span', {}, skip === FOIL_WHY ? '不能說乾淨' : '沒檢查'), h('small', {}, skip, tipAfter('：', r, f, skip)));
    if (d.in_slab) return h('td', {class: 'seen'}, glyph('ref'), h('span', {}, '只供參考'), h('small', {}, '隔著盒子'));    // 塑膠上的灰塵、刮痕看起來和磨白一樣：不寫長度
    const off = !sc && !(zone === 'corners' && (d.candidates || []).some((c) => c.zone === 'corner' && c.where === k && isSure(r, f, c.id))) ? zoneOff(d, zone === 'corners' ? 'corner' : 'edge', k, r, f) : null;
    if (off) return h('td', {class: off === 'faint' ? 'faint' : 'seen'}, glyph(off === 'faint' ? 'faint' : 'seen'), h('span', {}, OFF_WORD[off]),   // 第 12 輪 R12-2：你標掉的（照標題的規則）
      st.whitened_mm > 0 ? h('small', {class: 'num'}, fix(st.whitened_mm, 1) + ' mm') : null);
    if (!(st.whitened_mm > 0)) return h('td', {class: 'clear'}, glyph('ok'), h('span', {}, '沒看到'), st.judged_fraction != null && st.judged_fraction < 0.95 ? h('small', {}, '只看到 ' + pct(st.judged_fraction)) : null);
    if (!sc) return h('td', {class: 'seen'}, glyph('seen'), h('span', {class: 'num'}, fix(st.whitened_mm, 1) + ' mm'), h('small', {}, '沒列成候選'));
    const undec = zoneUndec(d, zone === 'corners' ? 'corner' : 'edge', k, r, f), red = sc >= STRONG && !undec;
    return h('td', {class: red ? 'found' : 'weak'}, glyph(red ? 'dmg' : 'weak'), h('span', {class: 'num'}, fix(st.whitened_mm, 1) + ' mm'), h('small', {}, (undec ? UNDEC_WORD[undec] + '・' : '') + '分數 ' + fix(sc, 1)));
  };
  return [h('table', {class: 'ledger'},
    h('thead', {}, h('tr', {}, h('th', {}, '磨白長度'), faces.map((f) => h('th', {}, FACE[f])))),
    h('tbody', {},
      Object.keys(CORNER).map((k) => h('tr', {}, h('th', {}, CORNER[k]), faces.map((f) => cell(r.faces[f], 'corners', k)))),
      Object.keys(SIDE).map((k) => h('tr', {}, h('th', {}, SIDE[k] + '邊'), faces.map((f) => cell(r.faces[f], 'edges', k)))))),
    h('div', {class: 'legend lg-corner'}, h('b', {}, '卡片四角外的記號：'),
      h('span', {}, glyph('dmg'), '紅粗線＝磨白，數字是分數'), h('span', {}, glyph('ok'), '勾＝檢查了沒看到'),
      h('span', {}, glyph('seen'), '灰線＝有一點白，沒列成候選'), h('span', {}, glyph('unk'), '虛線＝沒檢查')),
    faces.some((f) => r.faces[f].in_slab) ? h('p', {class: 'note'}, faces.filter((f) => r.faces[f].in_slab).map((f) => FACE[f]).join('、') + '是隔著評級盒拍的：盒子的塑膠會反光、有灰塵和刮痕，看起來和磨白一樣，所以角和邊只寫「只供參考」，不寫長度。') : null,
    faces.map((f) => r.faces[f].in_slab ? null : h('p', {class: 'note'}, FACE[f] + '粗糙區總面積 ' + fix(r.faces[f].zones.rough_area_mm2, 0) + ' mm²（和背面模型比；模型的卡還很少時只能參考）；' +
      (newMask(r.faces[f]) ? '照片看不出露出白紙的小白點的地方佔卡面 ' : '反光區佔卡面 ') + fix(r.faces[f].glare_percent, 0) + '%。'))];
}

function limitsSection(r) {
  const vv = verdictOf(r), by0 = (k) => vv.note_items.filter((n) => n.kind === k);
  const by = (k) => by0(k).filter((n) => k !== 'unchecked' || !notYet(n)), yet = by0('unchecked').filter(notYet);   // 程式判不完整的另外一組
  const group = (title, list, cls, ic) => (list.length ? h('div', {class: 'lim ' + cls}, h('h3', {}, ic, title), h('ul', {}, list.map((n) => h('li', {}, certText(n.text), noPack(r, n.text))))) : null);
  const faces = Object.keys(r.faces);
  // 「反光擋住的地方怎麼補看」只寫判過的那一面（沒判的那一面不是反光的問題），句子有寫是哪一面就只寫那一面；沒有可以做的（已經鑑定過）就不寫
  const glare = by('unchecked').filter((n) => /反光|閃膜/.test(n.text) && !SHADE_RE.test(n.text));   // 卡邊的影子不是反光擋住：拖光也看不到
  const glareFaces = faces.filter((f) => r.faces[f].located && r.faces[f].ok && !newMask(r.faces[f])
    && glare.some((n) => n.text.includes(FACE[f]) || !Object.values(FACE).some((w) => n.text.includes(w))) && skipTip(r, f, '反光或閃膜擋住'));
  // 第 13 輪 R13-5：不是英文寶可夢的卡背：花紋沒有比對用的基準（伺服器的 reference.notes）。也是沒檢查的地方，不能只收在「照片資訊和參考比對」裡
  const noRef = faces.filter((f) => ![null, undefined, 'pokemon-en'].includes((r.faces[f].identify || {}).back_design))
    .flatMap((f) => ((r.faces[f].reference || {}).notes || []).map((t) => ({text: FACE[f] + '：' + t})));
  const sweepFor = (f) => {
    const d = r.faces[f], s = d.sweep;
    // 第 7f 輪：掃了多少、哪一段沒檢查，只照伺服器那一句（swept_text：比例無條件捨去、點名沒掃到的邊框段）講一次；有那一句時橫條只畫長短，
    // 不再自己四捨五入寫數字（2bb3 背面以前橫條寫 100%，下面那一句說下邊框（中間）沒有檢查）。閃膜、圖案上面沒檢查，伺服器的提醒（warnings）已經講了，頁面不再自己寫
    const own = !s || !s.swept_text;
    const bar = (name, val) => h('div', {class: 'cover'}, h('span', {class: 'cover-name'}, name), own ? h('b', {class: 'num'}, pct(val)) : null, meter(val, own ? null : name));
    if (s && !s.ok) return errBox({error: FACE[f] + '掃光：' + s.error});
    // 第 9 輪 Q-014：影片打得開、可以用的格太少（不到 sweep.MIN_FRAMES）：沒有列任何記號，不是檢查過。不畫涵蓋的橫條和比例（那是「檢查了多少」），
    // 和伺服器的原因同一句話。格數和 grade._sweep_frames 一樣讀（沒有 frames_used 看 quality 的）；都沒有記的舊結果照舊
    const nf = s ? (typeof s.frames_used === 'number' ? s.frames_used : (s.quality || {}).frames_used) : null;
    if (typeof nf === 'number' && nf < SWEEP_MIN_FRAMES) {
      return h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, FACE[f] + '的掃光影片只有 ' + nf + ' 格可以用'),
        h('span', {}, '壓痕、指甲痕這一面沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）。')));
    }
    if (s) {
      const q = s.quality || {}, rej = d.in_slab ? null : q.unlisted_text;   // repair2：伺服器數（含 lost 的）、伺服器講；隔著評級盒的不用整張卡的規則，不寫
      return h('div', {class: 'cov'}, h('h4', {}, FACE[f], typeof nf === 'number' ? h('small', {}, '用了 ' + nf + ' 格' + (q.frames_total ? '（共 ' + q.frames_total + ' 格）' : '')) : null),
        q.swept_fraction != null ? bar('反光掃過卡面', q.swept_fraction) : null,
        q.checkable_fraction != null ? bar('判得了壓痕的地方', q.checkable_fraction) : null,
        s.swept_text ? h('p', {class: 'note'}, s.swept_text) : null,
        rej ? h('p', {class: 'note'}, rej) : null,
        hasVideo(r, f) && !gradedOf(r) ? noPackNote(r, f) : null,
        (s.warnings || []).length ? h('ul', {class: 'notes'}, s.warnings.map((w) => h('li', {}, w))) : null);
    }
    // 第 9 輪 Q-015：兩張照片幫得上反光和只有一張看得到的磨白，不算檢查過壓痕（兩張的光線有沒有不同沒有量）
    if (d.shots > 1) return h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, FACE[f] + '拍了兩張照片、沒有掃光影片'),
      h('span', {}, '兩張的光線有沒有不同沒有量，壓痕、指甲痕不算檢查過，要加拍一段掃光影片。清單裡會寫每個候選是哪一張看得到的。')));
    return h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, FACE[f] + '沒有掃光影片'), h('span', {}, '壓痕是光影，只有一張照片時看不到，不能排除。')));
  };
  return h('section', {class: 'sec', id: 'sec-limits'}, secHead('04', '沒檢查', vv.state === 'insufficient' ? '全部沒檢查' : (vv.modern ? by('unchecked').length + ' 項' : null)),
    h('p', {class: 'note'}, '這些地方這次沒有檢查。沒檢查不等於沒問題；每一項寫了怎麼補看。'),
    group('沒檢查', by('unchecked'), 'unk', glyph('unk')),
    group('程式判不完整的（不是照片的問題）', yet.concat(noRef), 'plain', icon('info')),
    // 第 13 輪 R13-2：掃光看到的卡邊影子：那幾段的壓痕沒有檢查，一段一行，點得開
    vv.shade.length ? h('div', {class: 'flist', id: 'sec-shade'}, vv.shade.map((b) => { const c = cand(r, b.face, b.id); return c ? findRow(r, b.face, c) : null; })) : null,
    glareFaces.length ? h('p', {class: 'note'}, '反光或閃膜擋住的地方不是永遠看不到：',
      glareFaces.flatMap((f, i) => [i ? '；' : '', FACE[f] + '・', tipNode(r, f)]), '。') : null,
    group('註記（舊版結果，沒有分類；裡面有沒檢查的地方）', by('old'), 'unk', glyph('unk')),
    h('div', {class: 'panel'}, h('h3', {class: 'label'}, '四個角、四條邊'), ledger(r)),
    h('div', {class: 'panel', id: 'sec-sweep'}, h('h3', {class: 'label'}, '掃光涵蓋・斜線 = 沒檢查到'), faces.map(sweepFor)),
    group('還要做的事', by('todo'), 'plain', icon('drop')),
    group('其他', by('other').filter((n) => !(vv.print && n.text === vv.print.text)), 'plain', icon('info')),   // 印刷瑕疵那一句已經在「00 為什麼」
    vv.modern ? h('div', {class: 'lim plain'}, h('h3', {}, icon('info'), '這個判定怎麼來的'), h('p', {}, certText(vv.reason))) : null);
}

// ---------------------------------------------------------------- 05 和上一次比（伺服器的比對資料）

function cmpGlyph(status) {
  return h('span', {class: 'cmp-ico c-' + status}, icon(CMP[status][2]));
}

function compareSection(r) {
  // 這一筆照片不足（沒有真的檢查過）：不自動比，伺服器自動比的結果也不顯示；自己挑一筆比的照樣顯示
  const vv = verdictOf(r), blind = vv.state === 'insufficient' && !cmpPicked[r.id];
  const cmp = blind ? null : r.compare;
  const body = h('div', {}, h('p', {class: 'note'}, '讀取中…'));
  const sec = h('section', {class: 'sec', id: 'sec-cmp'}, secHead('05', '和上一次比', cmp && cmp.with_created ? cmp.with_created.slice(5, 16) : null), body);
  const run = async (other, auto) => {
    if (!auto) cmpPicked[r.id] = true;
    put(body, h('p', {class: 'note'}, '比對中…（可能要一兩分鐘；這台 Mac 正在算別的掃描時會更久）'));   // 第 8 輪 Q-013：伺服器先等別的掃描算完（最多 120 秒）才比，以前的字說得太快
    try { const j = await api('/api/scan/' + r.id + '/compare', other ? {with: other} : {}); show(j.result); } catch (e) { put(body, errBox(e)); }
  };
  const cleaned = async (f, undo) => {
    try {
      const j = await api('/api/scan/' + r.id + (undo ? '/uncleaned' : '/cleaned'), {face: f});
      show(j.result);
      toast(undo ? '已取消，回到按之前' : '還在的已經算成傷，判定重新算過了');
      const back = () => { const el = document.querySelector('#cmp-' + f); if (el) el.scrollIntoView({block: 'start'}); };
      back(); setTimeout(back, 300);                              // 比對那一段是非同步畫的：畫好再捲一次，停在剛剛按的那一面
    } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); }
  };
  const faceBox = (f, d) => {
    const items = d.items || [], n = d.counts || {}, done = (cmp.confirmed || {})[f];
    const filt = S.cmp[f] || null;
    // 第 13 輪修復 P1：影子、外緣位置不確定的那一邊的缺口，擦過還在也不算傷（伺服器 scan._never_wear 同一個規則）
    const never = (i) => { const c = (i.new ? cand(r, f, i.new) : i.carry) || {}; return isShade(c) || !!c.edge_unsure; };
    const todo = items.filter((i) => i.status === 'still' && i.class !== 'damage' && !never(i));
    const half = (label) => h('span', {class: 'cmp-half'}, label);
    const item = (i) => {
      const key = i.new && cand(r, f, i.new) ? {face: f, id: i.new} : null;
      return h('article', {class: 'cmp c-' + i.status},
        i.crop ? h('button', {class: 'cmp-pair', 'aria-label': '放大看上次和這次', onclick: () => openModal('/api/scan/' + r.id + '/crop/' + i.crop + '?v=' + r.seconds + '&c=' + encodeURIComponent((cmp.at || '') + (cmp.with || '')))},
          h('img', {src: '/api/scan/' + r.id + '/crop/' + i.crop + '?v=' + r.seconds + '&c=' + encodeURIComponent((cmp.at || '') + (cmp.with || '')), alt: '上次和這次的放大圖', loading: 'lazy'}),
          half('上次'), h('span', {class: 'cmp-half r'}, '這次・' + (i.view_zh || ''))) : null,
        h('div', {class: 'cmp-info'},
          h('span', {class: 'cmp-head'}, cmpGlyph(i.status), h('b', {}, CMP[i.status] ? CMP[i.status][1] : i.status)),
          h('b', {class: 'cmp-where'}, FACE[f] + i.where_zh), h('small', {}, i.kind_zh),
          h('small', {class: 'num'}, [i.old_rank ? '上次 #' + i.old_rank : '上次沒列', i.new_rank ? '這次 #' + i.new_rank : '這次沒列'].join('・')),
          h('p', {class: 'note'}, i.text)),
        key ? h('button', {class: 'btn sq line', 'aria-label': '在卡片上看這次的 #' + i.new_rank, onclick: () => openSheet(key)}, icon('target')) : null);
    };
    const order = ['still', 'gone', 'new', 'unseen', 'new_unsure'];
    const shown = filt ? items.filter((i) => i.status === filt) : items.filter((i) => ['still', 'gone', 'new'].includes(i.status));
    const rest = filt ? [] : items.filter((i) => !['still', 'gone', 'new'].includes(i.status));
    const LIMIT = 6, all = S.cmp[f + ':all'], cut = !all && shown.length > LIMIT;  // 「還在」常常十幾個：先看前 6 個
    return h('div', {class: 'cmp-face', id: 'cmp-' + f},
      h('h3', {class: 'label'}, h('b', {}, FACE[f])),
      h('div', {class: 'cmp-tally'}, order.map((s) => h('button', {class: 'tally c-' + s + (filt === s ? ' on' : ''), 'aria-pressed': filt === s ? 'true' : 'false',
        onclick: () => { S.cmp[f] = filt === s ? null : s; drawBody(); }}, h('b', {class: 'num'}, n[s] || 0), h('span', {}, cmpGlyph(s), CMP[s][0])))),
      filt ? h('p', {class: 'note'}, '現在只看「' + CMP[filt][0] + '」，再點一次看全部。') : null,
      (d.notes || []).length ? h('ul', {class: 'notes'}, d.notes.map((t) => h('li', {}, t))) : null,
      (cut ? shown.slice(0, LIMIT) : shown).map(item),
      shown.length > LIMIT ? h('button', {class: 'btn line wide', onclick: () => { S.cmp[f + ':all'] = !all; drawBody(); }},
        all ? '只顯示前 ' + LIMIT + ' 個' : '顯示全部（還有 ' + (shown.length - LIMIT) + ' 個）') : null,
      !filt && !shown.length ? h('p', {class: 'note pad'}, '沒有「還在」「不見了」「新出現」的。') : null,
      rest.length ? h('details', {class: 'fold'}, h('summary', {}, '這次看不到、不確定是不是新的（' + rest.length + '）', icon('down')), rest.map(item)) : null,
      h('div', {class: 'clean-act'},
        done ? [h('p', {class: 'note mark'}, glyph('dmg'), '已經把還在的 ' + done.length + ' 處標成傷，判定照這個算。'),
          h('button', {class: 'btn line wide', onclick: () => cleaned(f, true)}, icon('undo'), '取消（回到按之前）')]
          : (todo.length ? [h('button', {class: 'btn line bad wide', onclick: () => cleaned(f, false)}, '我清潔過了：還在的算傷（' + todo.length + ' 處）'),
            h('p', {class: 'note'}, '比對本身不會改判定；按了這個按鈕，還在的污漬和分不出來的點才會算成傷（可以取消）。「這次看不到」的不會動。')]
            : h('p', {class: 'note'}, '沒有「還在」的污漬或分不出來的點，不用按什麼。'))));
  };
  let info = null;
  const drawBody = () => {
    const choices = (info && info.choices) || [];
    const sel = h('select', {'aria-label': '和哪一筆比'}, choices.map((c) => h('option', {value: c.id, selected: cmp && cmp.with === c.id ? true : null},
      c.created + (c.card && (c.card.name || c.card.number) ? '　' + [c.card.name, c.card.number].filter(Boolean).join(' ') : '') + (c.same ? '（同一張卡）' : '') + (c.examined === false ? '（照片不足）' : ''))));
    const pick = choices.length ? h('div', {class: 'cmp-pick'}, sel, h('button', {class: 'btn line small', onclick: () => run(sel.value)}, cmp ? '改和這一筆比' : '和這一筆比')) : null;
    if (!cmp) {
      // 同一張卡以前只有照片不足的（examined false）：沒有真的檢查過，不自動比，講明
      const sameOnly = choices.some((c) => c.same) && !choices.some((c) => c.same && c.examined !== false);
      put(body, h('p', {class: 'note'}, blind ? '這一次照片不足（沒有真的檢查過），不自動和上一次比。要比的話自己挑一筆：' : sameOnly ? '同一張卡以前的掃描都是照片不足（沒有真的檢查過），沒有可以比的上一次。要比的話自己挑一筆：'
        : choices.length ? '這張卡以前有沒有掃過，機器認不出來（正面的卡號沒認到，或只拍了背面）。是同一張卡的話，自己挑一筆來比：' : '沒有更早的掃描可以比。'), pick);
      return;
    }
    const faces = Object.keys(r.faces).filter((f) => (cmp.faces || {})[f]);
    put(body,
      h('p', {class: 'note'}, '和 ' + (cmp.with_created || cmp.with) + ' 那一次比。每一個都回到這次的圖上，在同一個位置直接量過。「不見了」只有那個位置這次真的看得清楚才會說；反光、太糊、光線差太多的，一律算「這次看不到」。'),
      cmp.error ? errBox({error: '比對失敗：' + cmp.error, advice: '可以換一筆比，或重新計算這一筆'}) : null,
      faces.length ? faces.map((f) => faceBox(f, cmp.faces[f])) : (cmp.error ? null : h('p', {class: 'note'}, '比的那一筆和這一筆沒有同一面。')),
      pick);
  };
  api('/api/scan/' + r.id + '/previous').then((j) => {
    info = j;
    const auto = j.choices.find((c) => c.same && c.examined !== false);     // 照片不足的那幾次跳過，和最近一次真的檢查過的比
    if (!cmp && !blind && auto && !cmpTried[r.id]) { cmpTried[r.id] = true; run(auto.id, true); return; }
    drawBody();
  }).catch((e) => { if (cmp) drawBody(); else put(body, errBox(e)); });
  return sec;
}

// ---------------------------------------------------------------- 06 AI 複判

function aiSection(r) {
  const host = h('div', {class: 'ai-faces'});
  const faces = Object.keys(r.faces).filter((f) => r.faces[f].ok);
  const sec = h('section', {class: 'sec', id: 'sec-ai'}, secHead('06', 'AI 複判', '可以不用'),
    h('p', {class: 'note'}, '機器已經判完了。按下去才會把分數最高的幾個候選的小圖（只有卡片，卡片外緣外面最多留 0.4 mm）送給 AI 看；AI 的看法只是文字意見，不會改判定。'), host);
  if (!faces.length) { put(host, h('p', {class: 'note'}, '沒有判成功的一面，沒有東西可以送。')); return sec; }
  put(host, h('p', {class: 'note'}, '讀取中…'));
  Promise.all(faces.map((f) => api('/api/scan/' + r.id + '/ai?face=' + f).then((info) => [f, info], (e) => [f, {err: e}]))).then((list) => put(host, list.map(([f, info]) => {
    if (info.err) return errBox(info.err);
    const a = info.available || {}, est = info.estimate || {}, done = (r.ai || {})[f];
    if (!info.n) return h('p', {class: 'note'}, FACE[f] + '沒有可以送給 AI 看的候選。');
    const msg = h('div', {});
    const btn = h('button', {class: 'btn line wide', disabled: !a.ok}, icon('spark'), (done ? '再送一次' : '送') + FACE[f] + '的 ' + info.n + ' 個候選');
    const label = btn.textContent;
    btn.addEventListener('click', async () => {
      if (!window.confirm('把' + FACE[f] + '的 ' + info.n + ' 張小圖（只有卡片）送到外面的 AI 看，' + cost + '。要送嗎？')) return;
      btn.disabled = true; btn.textContent = 'AI 判讀中…（可能要一兩分鐘；這台 Mac 正在算別的掃描時會更久）';   // 第 8 輪 Q-013：先等別的掃描（最多 120 秒），AI 本身也可能等到 2 分鐘
      try { const j = await api('/api/scan/' + r.id + '/ai', {face: f}); show(j.result); goTo(document.querySelector('#sec-ai')); } catch (e) { put(msg, errBox(e)); btn.disabled = false; btn.textContent = label; }
    });
    const cost = est.est_cost_usd == null ? '費用不明' : '大約 ' + est.est_cost_usd.toFixed(3) + ' 美元' + (est.max_cost_usd ? '（最多 ' + est.max_cost_usd.toFixed(2) + '）' : '');
    const tally = {};
    if (done && done.verdicts) for (const v of done.verdicts) tally[v.label] = (tally[v.label] || 0) + 1;
    return h('div', {class: 'aiface'},
      h('h3', {class: 'label'}, h('b', {}, FACE[f]), h('span', {}, (a.provider || '—') + '・' + (a.model || '—')), h('span', {}, '這一次' + cost)),
      !a.ok ? h('p', {class: 'note'}, '現在不能用（這台 Mac 沒有設定 AI）：' + a.reason + '。不用也沒關係，判定不靠它。') : null,
      done ? h('div', {class: 'ai-done'}, Object.keys(tally).length ? h('div', {class: 'tags'}, Object.entries(tally).map(([k, n]) => h('span', {class: 'tag'}, (AI_LABEL[k] || k) + ' ' + n))) : null,
        h('p', {class: 'note'}, '上次複判 ' + done.at + '：' + (done.error ? '失敗，' + done.error : done.verdicts.length + ' 個候選') +
          (done.usage ? '；用了 ' + done.usage.input_tokens + ' + ' + done.usage.output_tokens + ' token' + (done.usage.est_cost_usd != null ? '，約 ' + done.usage.est_cost_usd.toFixed(3) + ' 美元' : '') : '') + '。每個候選的看法在它的抽屜裡。')) : null,
      btn, msg);
  })));
  return sec;
}

// ---------------------------------------------------------------- 07 照片：註記、警告（含超廣角）、照片資訊、參考比對

function photoSection(r) {
  const vv = verdictOf(r), photo = vv.note_items.filter((n) => n.kind === 'photo');
  const faces = Object.keys(r.faces);
  const cap = r.capture, shots = (cap && cap.shots) || {};
  const SHOT = {front: '正面', back: '背面', front_sweep: '正面掃光', back_sweep: '背面掃光', front_fringe: '正面條紋', back_fringe: '背面條紋'};
  return h('section', {class: 'sec', id: 'sec-photo'}, secHead('07', '照片', null),
    photo.length ? h('ul', {class: 'notes'}, photo.map((n) => h('li', {}, n.text))) : null,
    // app 傳來的拍攝紀錄（result.capture）：用哪個鏡頭、預期幾 px/mm、放大、裁切、留下來那張的清晰度
    cap ? h('details', {class: 'fold'}, h('summary', {}, 'app 的拍攝紀錄', icon('down')),
      h('dl', {class: 'kv'}, cap.app_build ? [h('dt', {}, 'app 版本'), h('dd', {class: 'num'}, cap.app_build)] : null,
        cap.device_model ? [h('dt', {}, '手機'), h('dd', {}, cap.device_model)] : null,
        Object.entries(shots).map(([k, x]) => [h('dt', {}, SHOT[k] || k), h('dd', {}, [x.lens ? '鏡頭 ' + x.lens : null,
          x.expected_px_per_mm != null ? '預期 ' + fix(x.expected_px_per_mm, 1) + ' px/mm' : null,
          x.zoom != null ? '放大 ' + fix(x.zoom, 1) + '×' : null, x.crop ? '裁切 ' + (typeof x.crop === 'string' ? x.crop : '有') : null,
          x.sharpness != null ? '清晰度 ' + fix(x.sharpness, 1) : null].filter(Boolean).join('・') || '—')]))) : null,
    faces.map((f) => {
      const d = r.faces[f], ref = d.reference || {}, bm = d.back_model, idn = d.identify || {};
      const warn = (d.warnings || []).concat((d.quality || {}).warn || []);
      return h('div', {class: 'pface'},
        h('h3', {class: 'label'}, h('b', {}, FACE[f]), d.quality && d.quality.confidence ? h('span', {}, '照片可信度 ' + d.quality.confidence) : null),
        !d.located || d.error ? errBox({error: FACE[f] + '：' + (d.error || '找不到卡片'), advice: sealedOf(r) ? null : d.advice}) : null,
        warn.length ? h('ul', {class: 'warn'}, warn.map((w) => h('li', {}, icon('alert'), h('span', {}, w)))) : h('p', {class: 'note'}, '這一面的照片沒有警告。'),
        h('details', {class: 'fold'}, h('summary', {}, '照片資訊和參考比對', icon('down')),
          h('dl', {class: 'kv'}, (d.photo_info || []).map(([k, val]) => [h('dt', {}, k), h('dd', {}, val)])),
          h('p', {class: 'note'}, ref.source ? '參考：' + (SRC[ref.source] || ref.source) + (ref.align ? '，印刷對齊誤差 ' + fix(ref.align.residual_mm, 3) + ' mm' : '') : '這一面沒有可以比的參考。'),
          (ref.notes || []).map((n) => h('p', {class: 'note'}, n)),
          d.px_per_mm ? h('p', {class: 'note'}, '解析度：卡片上約 ' + fix(d.px_per_mm, 1) + ' px/mm' + (d.in_slab ? '（隔著評級盒拍的）' : '')) : null,
          idn.name || idn.number ? h('p', {class: 'note'}, '認到的卡：' + [GAME_WORD[idn.game] ? GAME_WORD[idn.game] + '・' : idn.game === null && idn.face === 'front' ? GAME_NONE + '・' : null, idn.name, idn.number, idn.mark].filter(Boolean).join(' ')) : null,
          d.rotated180 ? h('p', {class: 'note'}, '照片裡的卡片是上下顛倒的，已經轉正再量。') : null,
          bm ? h('p', {class: 'note'}, bm.added ? '這張背面已加進背面模型（現在 ' + bm.samples + ' 張照片、' + bm.cards + ' 張不同的卡）。'
            : /背面模型/.test(bm.why || '') ? bm.why : '沒有加進背面模型：' + bm.why) : null));   // 伺服器那一句自己講了沒加進背面模型：不再前後各講一次
    }));
}

// ---------------------------------------------------------------- 08 實際分數
// 實際分數只有一個來源：卡片上的 psa（填的，或評級盒標籤上讀到的）。這次掃描放進卡片了，結果頁、紀錄頁都只顯示那張卡的分數，
// 改分數到卡片頁的抽屜（#/card/<id>/psa）。單筆的 /grade 表格只留給還沒放進收藏的掃描（第 6 輪審查：兩個地方各存一個分數，畫面互相矛盾）。

// 這一筆的實際分數：{text, grade, source, card}。放進卡片了就是卡片上的（標籤讀到的也已經自動填在卡片上；使用者改過的以卡片為準），
// 卡片讀不到或不在收藏裡時才看這一筆自己的：標籤上讀到的，或以前單獨填過的舊分數
function realOf(r) {
  const vv = verdictOf(r), card = S.place && S.place.card, full = S.place && S.place.full;
  const num = (g) => (Number.isInteger(g) ? String(g) : Number(g).toFixed(1));
  if (card && full) return full.psa ? {text: num(full.psa.grade), grade: full.psa.grade, source: full.psa.source, grader: full.psa.grader || 'PSA', card} : {text: '—', grade: null, source: null, card};
  if (vv.slab && vv.slab.source === 'label' && vv.slab.grade != null) return {text: num(vv.slab.grade), grade: vv.slab.grade, source: 'label', grader: vv.slab.grader || 'PSA', card};
  if (card) return {text: '?', grade: null, source: null, card, unknown: true};     // 卡片讀不到：不說「還沒有」
  const g = r.grade || {};
  return g.psa != null ? {text: num(g.psa), grade: g.psa, source: 'scan', grader: g.company || 'PSA', card: null} : {text: '—', grade: null, source: null, card: null};
}

function gradeSection(r) {
  const re = realOf(r), card = re.card, full = S.place && S.place.full;
  const head = secHead('08', '實際分數', card ? '記在這張卡上' : re.source === 'label' ? '標籤上讀到的' : '送評回來以後填');
  if (!card && re.source !== 'label') {
    // 還沒放進收藏：照舊在這一筆填（放進卡片以後，分數改記在卡片上）
    return h('section', {class: 'sec', id: 'sec-grade'}, head, gradeForm(r),
      h('p', {class: 'note'}, '這個分數就是以後用來校正判定的答案。分數 1–10，每 0.5 一格。這次掃描放進收藏以後，分數改記在那張卡上。'));
  }
  const psaHref = card ? '#/card/' + card.id + '/psa' : null;
  const big = h('div', {class: 'real-one'},
    h('div', {class: 'grade-box'}, h('small', {}, re.grade == null ? '實際分數' : re.grader + (re.source === 'label' ? ' 標籤' : ' 實際')), h('b', {class: 'grade-num num'}, re.text)),
    h('p', {}, re.unknown ? '這次讀不到卡片 ' + card.name + ' 的資料，實際分數到卡片頁看。' : re.grade == null ? (card ? '這張卡還沒有實際分數。PSA 回來以後在卡片頁填，這張卡的每一次掃描都共用這一個分數。' : '')
      : re.source === 'label' ? '評級盒標籤上讀到的分數。' + (card ? '記在卡片 ' + card.name + ' 上；讀錯了在卡片頁改。' : '這次掃描還沒放進收藏。')
        : '記在卡片 ' + card.name + ' 上，這張卡的每一次掃描都共用這一個分數。'));
  const legacy = card && (!full || !full.psa) && (r.grade || {}).psa != null
    ? h('p', {class: 'note'}, numText('這一次掃描以前單獨記過實際分數 ' + r.grade.psa + '（舊的記法）。現在分數記在卡片上：要用這個分數，在卡片頁填一次。')) : null;
  return h('section', {class: 'sec', id: 'sec-grade'}, head, big, legacy,
    psaHref ? h('a', {class: 'btn ' + (re.grade == null ? 'ink' : 'line') + ' wide', href: psaHref},
      re.unknown ? '到卡片頁看實際分數' : re.grade == null ? '到卡片頁填實際分數' : re.source === 'label' ? '標籤讀錯了？到卡片頁改' : '到卡片頁改實際分數') : null,
    h('p', {class: 'note'}, '這個分數就是以後用來校正判定的答案。'));
}

function gradeForm(scan, compact) {
  const g = Object.assign({}, scan.grade || {});
  const big = h('b', {class: 'grade-num num'});
  const draw = () => { big.textContent = g.psa == null ? '—' : (Number.isInteger(g.psa) ? String(g.psa) : g.psa.toFixed(1)); };
  const step = (d) => { g.psa = g.psa == null ? (d > 0 ? 10 : 9.5) : clamp(g.psa + d, 1, 10); draw(); };
  const cos = h('div', {class: 'seg five', role: 'group', 'aria-label': '評級公司'});
  const drawCo = () => put(cos, ['PSA', 'BGS', 'CGC', 'SGC', 'TAG'].map((c) => h('button', {class: g.company === c ? 'on' : '', 'aria-pressed': g.company === c ? 'true' : 'false', onclick: () => { g.company = g.company === c ? '' : c; drawCo(); }}, c)));
  const cert = h('input', {type: 'text', placeholder: '證書號碼（可不填）', value: g.cert || '', maxlength: 20, autocapitalize: 'off', autocomplete: 'off', 'aria-label': '證書號碼'});
  const msg = h('span', {class: 'note', role: 'status'});
  draw(); drawCo();
  return h('div', {class: 'gradeform' + (compact ? ' compact' : '')},
    h('div', {class: 'grade-step'},
      h('button', {class: 'btn sq line', 'aria-label': '少 0.5 分', onclick: () => step(-0.5)}, icon('minus')),
      h('div', {class: 'grade-box'}, h('small', {}, '實際分數'), big),
      h('button', {class: 'btn sq line', 'aria-label': '多 0.5 分', onclick: () => step(0.5)}, icon('plus')),
      h('button', {class: 'btn line small', onclick: () => { g.psa = null; draw(); }}, '清掉')),
    cos,
    h('div', {class: 'grade-save'}, cert, h('button', {class: 'btn ink small', onclick: async () => {
      try {
        const j = await api('/api/scan/' + scan.id + '/grade', {psa: g.psa == null ? null : g.psa, company: g.company || '', cert: cert.value.trim()});
        if (j && j.card_id) {                                   // 這次掃描已經放進一張卡（例如在別的頁面剛歸位）：伺服器把分數記在卡片上
          COL.card = null; COL.home = null;
          put(msg, '已存在卡片上・', h('a', {href: '#/card/' + j.card_id}, '看這張卡'));
          return;
        }
        scan.grade = (j && j.result && j.result.grade) || {psa: g.psa, company: g.company || '', cert: cert.value.trim()};
        msg.textContent = '已存';
      } catch (e) { msg.textContent = e.error + (e.advice ? '：' + e.advice : ''); }
    }}, '存')),
    msg);
}

// ---------------------------------------------------------------- 結果頁：組起來

function prepScan(r, fresh) {
  // 這一次掃描要畫出來之前：選好先看哪一面（結果頁和細節頁共用）
  S.r = r;
  const faces = ['front', 'back'].filter((f) => r.faces[f]);
  const vv = verdictOf(r);
  if (fresh) Object.assign(S, {face: null, view: 'original', sel: null, adj: null, rep: null, all: {stain: false}, cmp: {}});
  stopTour('silent');
  S.lightSubs.clear();
  // 第一眼看最嚴重的那一面：第一個原因在哪一面就先看哪一面
  const first = (vv.reasons[0] || {}).face;
  const most = faces.filter((f) => r.faces[f].located).sort((a, b) =>
    (r.faces[b].candidates || []).filter((c) => isStrong(r, b, c)).length - (r.faces[a].candidates || []).filter((c) => isStrong(r, a, c)).length)[0];
  if (!S.face || !r.faces[S.face]) S.face = first && r.faces[first] && r.faces[first].located ? first : (most || faces[0]);
}

function show(r, fresh) {
  // 這次掃描放在一張卡的細節頁裡（第三層）：結果變了（標了是傷、調了框線、比對、AI）就在原地重畫那一頁，不換成單獨的結果頁
  if (S.detail) { S.detail.redraw(r); return; }
  prepScan(r, fresh);
  const listHost = h('div', {});
  S.redrawLists = () => put(listHost, listSections(r));
  document.body.classList.add('on-result');
  put(app, h('div', {class: 'page report'},
    heroBox(r),
    reasonsSection(r), careSection(r), centeringSection(r), listHost, rimSection(r), limitsSection(r), compareSection(r), aiSection(r), photoSection(r),
    gradeSection(r),
    h('div', {class: 'foot-act'},
      h('button', {class: 'btn line wide', onclick: async (e) => {
        try { await api('/api/scan/' + r.id + '/start', {}); scanPage(r.id); } catch (err) { e.target.closest('.foot-act').prepend(errBox(err)); }
      }}, icon('refresh'), '重新計算這一筆'),
      h('a', {class: 'btn line wide', href: '#/new', 'data-scan': ''}, icon('camera'), '掃描下一張'),
      h('a', {class: 'btn line wide', href: S.place && S.place.card ? '#/card/' + S.place.card.id : '#/'}, S.place && S.place.card ? '回到這張卡（' + S.place.card.name + '）' : '回我的收藏'),
      h('p', {class: 'note'}, '章上的分數是預測（照 PSA 文字推的，還沒有用真實送評分數校正過）。「看不到阻礙」的意思是：這幾張照片裡，機器找不到會擋住 10 分的東西。'))));
  S.redrawLists();
  fitHero();
  if (S.ex) S.ex.draw();
}

// ---------------------------------------------------------------- 紀錄

async function historyPage() {
  put(app, h('div', {class: 'page'}, h('p', {class: 'note pad'}, '讀取中…')));
  let scans, col = null;
  try {
    const [hh, cc] = await Promise.all([api('/api/history'), api('/api/cards').catch(() => null)]);   // 收藏讀不到：紀錄照樣給，只是不知道哪一筆在哪張卡
    scans = hh.scans; col = cc;
  } catch (e) { put(app, h('div', {class: 'page pad'}, errBox(e), h('button', {class: 'btn line wide', onclick: historyPage}, icon('refresh'), '再試一次'))); return; }
  if (here() !== 'history') return;
  // 實際分數只有一個來源：卡片上的 psa。放進卡片的掃描顯示那張卡的分數、到卡片頁改；不在收藏裡的才在這裡填（第 6 輪審查）
  const cardOf = {};
  if (col) for (const c of col.cards) for (const sid of c.scans) cardOf[sid] = c;
  const num = (g) => (Number.isInteger(g) ? String(g) : Number(g).toFixed(1));
  const realChip = (who, word, g, cert, attrs) => h(attrs.href ? 'a' : 'button', Object.assign({class: 'graded' + (attrs.href ? ' link' : '')}, attrs),
    h('small', {}, who + ' ' + word), h('b', {class: 'num'}, num(g)), cert ? h('span', {class: 'num'}, '證書 ', certMask(cert)) : null);
  // 還沒有結果的那一行：伺服器的 phase 說在哪一步。排隊中的不能寫成可以刪掉
  const waiting = (s) => s.phase === 'queued' ? '在這台 Mac 上排隊，輪到就會算' : s.phase === 'computing' ? '正在算，點進去看進度'
    : s.phase === 'failed' ? '沒有算成，點進去可以重新計算。' + (s.error || '') : s.phase === 'lost' ? '沒有完整的結果，點進去按「重新計算」'
    : arriving(s.id) ? '還在上傳或計算，點進去看進度' : '上傳了照片，但還沒有結果。點「更多」可以刪掉。';
  const item = (s) => {
    const extra = h('div', {class: 'hist-extra'});
    const c = cardOf[s.id];
    const name = s.card && (s.card.name || s.card.number) ? s.card.name || s.card.number : (s.status === 'pending' ? '還沒算完' : '沒認到卡名');
    const g = s.grade || {};
    const main = [
      h('span', {class: 'hist-thumb'}, s.thumb ? h('img', {src: thumbUrl(s.id, s.thumb), alt: '', loading: 'lazy'}) : null),
      h('span', {class: 'hist-text'},
        h('span', {class: 'hist-top'}, c ? noTag(c) : null, h('b', {class: 'cardname'}, name), s.card && s.card.name && s.card.number ? h('span', {class: 'num'}, s.card.number) : null,
          h('span', {class: 'num time'}, (s.created || '').slice(11, 16))),
        s.state && s.state_text ? (s.estimate || predOf(s.predicted) && predOf(s.predicted).low != null ? scanMark(s) : stamp(s.state, s.state_text, true)) : null,   // 有分數：和收藏一樣的「預估」章
        h('span', {class: 'hist-line'}, numText((s.headline && s.state_text ? headlineRest(s) : s.headline) || (s.status === 'pending' ? waiting(s) : '沒有結果'))),
        h('span', {class: 'hist-meta'}, (s.faces || []).map((f) => FACE[f]).join('＋')))];
    const del = s.phase === 'queued' || s.phase === 'computing' ? h('p', {class: 'note'}, '算完才能刪') : h('button', {class: 'btn line bad wide', onclick: async () => {
      if (!confirm('刪掉這一筆？照片和結果都會刪掉，救不回來。')) return;
      try { await api('/api/scan/' + s.id + '/delete', {}); toast('已刪掉'); historyPage(); } catch (e) { del.after(errBox(e)); }
    }}, icon('trash'), '刪除這一筆');
    return h('article', {class: 'hist'},
      h('a', {class: 'hist-main', href: '#/scan/' + s.id}, main),
      h('div', {class: 'hist-foot'},
        s.status !== 'done' ? h('span', {})
          : c ? (c.psa
            ? realChip(c.psa.grader || 'PSA', c.psa.source === 'label' ? '標籤' : '實際', c.psa.grade, '', {href: '#/card/' + c.id + '/psa', 'aria-label': '卡片 ' + c.name + ' 的實際分數 ' + c.psa.grade + '，點了到卡片頁改'})
            : h('a', {class: 'btn line small', href: '#/card/' + c.id + '/psa'}, '填實際分數', h('small', {}, '・記在 ' + c.name)))
          : !col ? h('a', {class: 'btn line small', href: '#/scan/' + s.id}, '看實際分數')
          : g.psa != null
            ? realChip(g.company || 'PSA', '實際', g.psa, g.cert, {'aria-label': '改實際分數', onclick: () => put(extra, extra.firstChild ? null : gradeForm(s, true))})
            : h('button', {class: 'btn line small', onclick: () => put(extra, extra.firstChild ? null : gradeForm(s, true))}, '填實際分數'),
        h('button', {class: 'btn sq', 'aria-label': '更多（刪除）', onclick: () => put(extra, extra.firstChild ? null : del)}, icon('more', 'dots'))),
      extra);
  };
  const days = {};
  for (const s of scans) { const day = (s.created || '').slice(0, 10) || '還沒算完'; (days[day] = days[day] || []).push(s); }
  // 有實際分數的卡（一張卡一筆，和首頁「PSA 實際分數 N 筆」同一個單位）＋不在收藏裡、自己有分數的掃描
  const graded = col ? col.cards.filter((c) => c.psa).length + scans.filter((s) => !cardOf[s.id] && (s.grade || {}).psa != null).length : null;
  put(app, h('div', {class: 'page'},
    h('div', {class: 'rbar'}, backBtn('#/', '回上一頁'), h('div', {class: 'rbar-id'}, h('b', {}, '掃描紀錄'))),
    h('header', {class: 'masthead small'}, h('div', {class: 'brand'}, icon('reg'), 'TCG 預評'),
      h('h1', {}, '紀錄'), h('p', {class: 'counts'}, h('span', {}, h('b', {class: 'num'}, scans.length), '次掃描'), graded == null ? null : h('span', {}, h('b', {class: 'num'}, graded), '筆實際分數'))),
    h('a', {class: 'csv', href: '/api/export.csv', download: ''},
      icon('download'), h('span', {}, h('b', {}, '匯出 CSV'), h('small', {}, '每次掃描的數字 + 你填的分數')), icon('chev', 'dim')),
    scans.length ? Object.entries(days).map(([day, list]) => h('section', {class: 'day'},
      h('h2', {class: 'day-head'}, /^\d/.test(day) ? [h('span', {class: 'num'}, day.slice(5).replace('-', '·')), h('small', {class: 'num'}, day.slice(0, 4))] : day), list.map(item)))
      : h('p', {class: 'note pad'}, '還沒有掃描紀錄。')));
}

// ================================================================ 收藏：三層（收藏 → 卡片預覽 → 細節）、送評、「是同一張嗎？」
// 第 7 輪（卡主：「收藏裡可以做九宮格或是 list，點進去先給卡片預覽，顯示傷口等等，再往裡面才是給細節」）：
//   第一層 收藏（#/）：九宮格或清單（記住選哪一個），上面用分數篩選；「下一步」直接到那張卡要做的地方。
//   第二層 卡片預覽（#/card/<id>，選了某一次掃描是 #/card/<id>/at/<掃描>）：大卡、卡上畫傷痕記號、章、一句為什麼、幾處、一個下一步。點記號浮出一張抽屜。
//   第三層 細節（#/card/<id>/d/<傷痕|置中|照片|紀錄>[/<掃描>]）：四個分頁；以前結果頁的九段都在這裡或抽屜裡。
//   #/scan/<id>：放進卡片的掃描直接到那張卡的預覽（選了那一次）。
// 分數、組別、下一步、為什麼、整張卡合起來的證據（merged，合約 G）都是伺服器算好的（tcg_grader/cards.py），頁面只負責畫。
// 往裡面一層從右邊滑進來，一處的細節從下面浮上來；返回（箭頭、瀏覽器、app 的滑動）一律回上一層、捲到原來的位置。底部選單只在最上層。
// iPhone app 裡（window.TCGNative 存在）：掃描鈕導到 tcggrader://capture（再掃一次這張卡帶 ?card=<編號>），
// 頁面第一次畫好以後告訴 app 一聲（ready），app 就不再自己放掃描鈕。瀏覽器裡掃描鈕打開網頁上傳（#/new）。

const NATIVE = !!window.TCGNative;
const GROUP = {
  '10': {name: '10', label: '有機會 10'}, '9': {name: '9', label: '最多到 9'}, '8': {name: '8', label: '8 以下'},
  q: {name: '?', label: '還看不清'}, graded: {name: 'PSA', label: '已鑑定'},
};
const GROUP_ORDER = ['10', '9', '8', 'q', 'graded'];
// 第 23b 輪：同一格裡照分數排（分數高的在前）；同分時先放不是「最多」的、信心高的、範圍窄的，最後才照入藏編號。沒有預估的（已鑑定、還看不清）照入藏編號
const CONF_RANK = {'高': 0, '中': 1, '低': 2};
const byGrade = (x, y) => {
  const a = x.best, b = y.best, rank = (e) => (e.confidence in CONF_RANK ? CONF_RANK[e.confidence] : 3);
  if (!a || !b) return (a ? 0 : 1) - (b ? 0 : 1) || x.no - y.no;
  return b.grade - a.grade || (a.at_most ? 1 : 0) - (b.at_most ? 1 : 0) || rank(a) - rank(b) || b.low - a.low || x.no - y.no;
};
const LIFE = {scanned: 1, send: 1, fix: 1, skip: 1, sent: 2, back: 3};
const DECIDE = [
  {k: 'send', t: '值得送評', s: '準備寄給 PSA'},
  {k: 'fix', t: '先處理', s: '清潔或壓平後再掃'},
  {k: 'skip', t: '不送', s: '留著自己收'},
];
// 修復（第 12 輪審查 R12-2）：faint＝你按了「看不出來」、不算的角磨白（伺服器 cards._corner_status）：不寫成沒有磨白
const CWORD = {dmg: '磨白', weak: '輕微', unk: '看不清楚', ok: '沒有磨白', slab: '隔著盒子，只供參考', faint: '你看不出來', excluded: '你說不是'};
// 沒判的角（k = unk）照真正的原因寫（cards.py 給的 why，和 grade.unchecked 同一套）：不是每一個都是「看不清楚」。
// 滿版卡的角看過、但不能說乾淨（重拍也一樣）；沒給原因的（例如那一面照片不合格）只說沒有判，不猜原因、不叫人重拍
// slab_edge：評級盒裡的卡，切邊貼著盒子的內框（grade.unchecked）。是盒子的關係，不叫人重拍
const UNK_WORD = {foil: '不能說乾淨', glare: '被反光擋住', outer: '和背景分不開', blur: '照片糊了', faint: '看不出淡的磨白',
  slab_edge: '隔著評級盒看不到最外圈，不用重拍', covered: '被東西蓋住', edge: '切邊確認不了'};
const SLAB_EDGE_SHORT = '隔著盒子，不用重拍';                 // 角的小方塊放不下整句
const SLAB_UNSEEN = '隔著評級盒看不到最外圈，是盒子的關係，不用重拍';
// 收起來的那幾處：伺服器的 fold 有 gone（之後那次沒有）和 not_before（之前那次沒有）兩種，這句兩種都對
const FOLD_WORD = '只有一次看到、別次看清楚卻沒有';
// 第 7e 輪多兩種：dust（只有一次看到的小點，多半是灰塵）、veil（每一次都在邊框反光的那一片裡）。FOLD_WORD 對這兩種不對：
// 有這兩種時照種類各寫幾處（每一行的原因是伺服器那一句 fold_text）；只有舊的兩種時照舊寫 FOLD_WORD
const FOLD_SHORT = {dust: '只看到一次的小點（多半是灰塵）', veil: '在邊框反光那一片裡', print: '可能是印刷（官方圖那裡也印了淺色）'};   // print：第 14 輪
function foldLine(list) {
  // 收起來的那幾處照種類各幾處（「22 處只看到一次的小點（多半是灰塵）、8 處別次看清楚卻沒有」）；只有舊的兩種時回傳 null
  if (list.every((s) => !FOLD_SHORT[s.fold])) return null;
  const parts = [];
  for (const s of list) { const w = FOLD_SHORT[s.fold] || '別次看清楚卻沒有'; const x = parts.find((y) => y[0] === w); if (x) x[1] += 1; else parts.push([w, 1]); }
  return parts.map(([w, k]) => k + ' 處' + w).join('、');
}
// 第 13 輪：by not＝程式量到、你按了「不是」；why glint／art＝照片上是白的，可能是反光、可能是印刷，沒有確認
const cornerWord = (s) => (!s ? '' : s.by === 'not' ? '你說不是' : s.k === 'weak' && UNDEC_WORD[s.why] ? UNDEC_WORD[s.why] : s.k === 'unk' ? (s.why === 'slab_edge' ? SLAB_EDGE_SHORT : UNK_WORD[s.why] || '沒有判') : CWORD[s.k] || '');
function cornerSum(f, st, blurry) {
  // 一次掃描、一面的四個角（細節頁「紀錄」的每一次）
  const ks = ['TL', 'TR', 'BR', 'BL'];
  if (ks.every((k) => st[k].k === 'slab')) return FACE[f] + '：隔著評級盒，四個角只供參考';
  const dm = ks.filter((k) => st[k].k === 'dmg'), u = ks.filter((k) => st[k].k === 'unk');
  const why = (k) => (st[k].why && UNK_WORD[st[k].why] ? st[k].why : blurry ? 'blur' : '');
  const whys = [...new Set(u.map(why))];
  if (u.length === 4) {
    if (whys.length === 1 && whys[0] === 'foil') return FACE[f] + '：滿版卡的四個角看過了，沒有記號不代表乾淨，沒有算進去';
    if (whys.length === 1 && whys[0] === 'slab_edge') return FACE[f] + '：四個角隔著評級盒看不到最外圈，是盒子的關係，不用重拍';
    if (whys.length === 1 && whys[0]) return FACE[f] + '：四個角都' + UNK_WORD[whys[0]] + '，沒有判';
    return FACE[f] + '：這次四個角都沒有判（原因看這次的照片）';
  }
  const parts = whys.map((w) => u.filter((k) => why(k) === w).length + ' 個角' + (UNK_WORD[w] || '沒有判'));
  const fa = ks.filter((k) => st[k].k === 'faint');            // 修復（第 12 輪審查）：你看不出來的角另外講，不算在「沒有磨白」裡
  if (fa.length) parts.push(fa.map((k) => CORNER[k]).join('、') + '你看不出來，沒有確認');
  const no = ks.filter((k) => st[k].by === 'not');              // 第 13 輪：你按了「不是」的角另外講，不算在「沒有磨白」裡
  if (no.length) parts.push(no.map((k) => CORNER[k]).join('、') + '程式量到東西，你說不是');
  const und = Object.keys(UNDEC_WORD).map((w) => [w, ks.filter((k) => st[k].k === 'weak' && st[k].why === w)]).filter(([, l]) => l.length);
  for (const [w, l] of und) parts.push(l.map((k) => CORNER[k]).join('、') + UNDEC_WORD[w] + '，沒有確認');
  return FACE[f] + '：' + (dm.length ? dm.map((k) => CORNER[k]).join('、') + '磨白' : fa.length || no.length || und.length ? '沒有確定的磨白' : '沒有磨白') + (parts.length ? '（' + parts.join('、') + '）' : '');
}
// 最近一次 /api/cards、/api/card/<id> 的結果。node、drawn = 畫好的收藏那一頁和它照哪一份資料畫的（回來時放回去）
const COL = {home: null, card: null, node: null, drawn: null};
const RES = {};                             // 掃描 id → 這一次的完整結果（細節頁、抽屜用；標了是傷就換新的）
const V = {face: 'front', wipeFace: 'front', wipeA: null, wipeB: null, next: 0, bin: null, pick: null, half: false, cert: '', q: '',
  scan: null, tab: 'marks', openCand: null, view: null};
const drawer = document.querySelector('#drawer');
const scrim = document.querySelector('#scrim');
let lastHash = location.hash, readySent = false;
// 第 10 輪 N-001：卡的短標籤（伺服器的 card.label_short：印的系列代號＋編號，再接系列名或註記，最多約 30 字）取代以前的流水號（卡主看不出是哪一張）。
// 舊的伺服器沒有：照片上讀到的編號（card.sub），也沒有就不寫
const cardLabel = (c) => (c ? (typeof c.label_short === 'string' ? c.label_short : c.sub || '') : '');
const cardWho = (c) => 'Nº ' + c.no + ' ' + c.name + (cardLabel(c) ? '（' + cardLabel(c) + '）' : '');
// 第 28 輪 C8：內部編號（收下掃描就給、不再用第二次）：卡主寫在貼紙上認實體卡用的，一樣的卡靠它分
const noTag = (c) => h('span', {class: 'no-tag', 'aria-label': '編號 ' + c.no}, 'Nº', h('b', {class: 'num'}, String(c.no)));
const copyOf = (c) => [c.copy_text, c.copy_note].filter(Boolean).join('・');                   // 「第 2 張・左邊那張」：同一個印刷只有一張、沒寫註記就是空的
const noSays = (c, first) => [h('span', {class: 'no-big', 'aria-label': '編號 ' + c.no}, h('small', {}, 'Nº'), h('b', {class: 'num'}, String(c.no))),
  h('span', {class: 'no-say'}, first ? [h('b', {}, '貼紙寫 ' + c.no), h('small', {}, '貼在卡套外面，不要直接貼在卡片上')] : [h('b', {}, '放進 Nº ' + c.no), h('small', {}, '同一張卡再掃一次：貼紙不用換')])];
const when = (c) => (c ? c.slice(5, 10).replace('-', '·') + ' ' + c.slice(11, 16) : '');
const stillUrl = (sid, f) => '/api/scan/' + sid + '/img/' + f + '_still.jpg' + ver(sid);
const thumbUrl = (sid, f) => '/api/scan/' + sid + '/img/' + f + '_thumb.jpg' + ver(sid);
const origUrl = (sid, f) => '/api/scan/' + sid + '/img/' + f + '_original.jpg' + ver(sid);
const here = () => location.hash.replace(/^#\/?/, '');
Object.assign(ICON, {
  mail: 'M3.5 6.5h17v11h-17zM3.5 7l8.5 6.5L20.5 7', split: 'M12 3v6M12 9l-6 6v6M12 9l6 6v6', merge: 'M6 3v6l6 6v6M18 3v6l-6 6',
  gear: 'M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M5.3 18.7l2.1-2.1M16.6 7.4l2.1-2.1',
  pen: 'M4 20h4L19 9l-4-4L4 16zM13.5 6.5l4 4',
  grid: 'M4 4h6.5v6.5H4zM13.5 4H20v6.5h-6.5zM4 13.5h6.5V20H4zM13.5 13.5H20V20h-6.5z',
  rows: 'M4 5h4v5H4zM11 6h9M11 9h6M4 14h4v5H4zM11 15h9M11 18h6',
});

// ---------------------------------------------------------------- 和 app 約好的事（window.TCGNative）
function nativeReady() {
  // 只說一次：頁面畫好了、自己有掃描鈕
  if (readySent || !NATIVE) return;
  readySent = true;
  try { window.webkit.messageHandlers.tcg.postMessage({ready: true}); } catch (e) { /* 舊版 app 沒有這個通道：它會自己放掃描鈕 */ }
}
function startCapture(cardId) {
  // 要在按鈕的 click 裡呼叫：app 只接受主框架、使用者按出來的導向
  if (NATIVE) { location.href = 'tcggrader://capture' + (cardId ? '?card=' + encodeURIComponent(cardId) : ''); return; }
  location.hash = '#/new' + (cardId ? '/' + cardId : '');
}
// 每一個掃描鈕（底部中間、下一步的「重拍」、卡片的「再掃一次」）都帶 data-scan（值 = 卡片編號，空的 = 新的一張）
document.addEventListener('click', (e) => {
  const a = e.target.closest('[data-scan]');
  if (!a || e.defaultPrevented || e.button) return;
  e.preventDefault();
  startCapture(a.getAttribute('data-scan') || null);
});
document.addEventListener('click', (e) => {
  const a = e.target.closest('[data-settings]');
  if (!a) return;
  e.preventDefault();
  location.href = 'tcggrader://settings';
});

// ---------------------------------------------------------------- 換頁：往裡面一層、回上一層、捲動位置
// NAV.stack = 這個分頁裡走過的網址（瀏覽器的上一頁／下一頁也照這個判斷）；SCROLL = 離開每一頁時捲到哪
const NAV = {stack: [location.hash || '#/'], dir: 'none', replacing: false, level: 0};
const SCROLL = {};
try { history.scrollRestoration = 'manual'; } catch (e) { /* 舊的瀏覽器 */ }
// 第幾層：收藏、送評 = 1；卡片預覽、單一次掃描、紀錄、上傳 = 2；細節 = 3
function levelOf(hash) {
  const p = (hash || '#/').replace(/^#\/?/, '').split('/').filter(Boolean);
  if (!p.length || p[0] === 'send') return 1;
  if (p[0] === 'card' && p[2] === 'd') return 3;
  return 2;
}
function replaceTo(hash) {
  // 換網址但不多一筆紀錄（例如 #/scan/<id> 換成那張卡的預覽）：上一頁不會回到換掉的那一頁
  if (hash === location.hash) { route(); return; }
  NAV.replacing = true;
  location.replace(hash);
}
function setHashQuiet(hash) {
  // 同一頁裡換分頁、換看哪一次：網址跟著改（重新整理會回到這裡），但不重畫、不多一筆紀錄
  if (hash === location.hash) return;
  history.replaceState(null, '', hash);
  lastHash = hash;
  NAV.stack[NAV.stack.length - 1] = hash;
}
function goBack(parent) {
  // 返回＝回上一層。上一頁就是上一層（或從送評、紀錄點進來的卡）時用瀏覽器的上一頁，捲動位置照舊；
  // 直接打開網址、或從別的地方跳進來的，換成上一層（不會回到不相干的頁）
  const prev = NAV.stack[NAV.stack.length - 2];
  const up = prev && (prev === parent || prev.startsWith(parent + '/') || (levelOf(location.hash) === 2 && levelOf(prev) === 1) || (levelOf(location.hash) === 2 && prev === '#/history'));
  if (up) history.back();
  else replaceTo(parent);
}
function restoreScroll() {
  // 回上一層時捲回離開時的位置（頁面畫完才捲：高度要先有）
  if (NAV.dir !== 'back' || SCROLL[location.hash] == null) return;
  const y = SCROLL[location.hash];
  window.scrollTo(0, y);
  requestAnimationFrame(() => window.scrollTo(0, y));             // 圖片撐開高度以後再對一次
}
function afterFresh() {
  // 第 30 輪：Mac 換版、整頁自己重新載入（pageFresh）以後，找卡的字、篩選、捲到哪都放回來。只用一次
  let was = null;
  try { was = JSON.parse(sessionStorage.getItem('tcg.fresh')); sessionStorage.removeItem('tcg.fresh'); } catch (e) { /* 沒有就從頭開始 */ }
  if (!was || here() !== '') return;
  V.q = was.q; V.bin = was.bin;
  SCROLL[location.hash] = was.y; NAV.dir = 'back';                // 畫好以後捲回原來的地方（restoreScroll）
}
function backBtn(parent, label) {
  return h('a', {class: 'btn sq', href: parent, 'aria-label': label || '回上一層', onclick: (e) => { e.preventDefault(); goBack(parent); }}, icon('back'));
}

// ---------------------------------------------------------------- 共用元件
function cardImg(srcs, alt, cls) {
  // srcs：先試第一張（例如 12 px/mm 的 still），載不到就換下一張（縮圖）；全部載不到就留空的卡框，不出現破圖
  const list = srcs.filter(Boolean);
  if (!list.length) return null;
  const im = h('img', {src: list[0], alt: alt || '', loading: 'lazy', decoding: 'async', class: cls || null});
  let i = 0;
  im.addEventListener('error', () => { if (++i < list.length) im.src = list[i]; else im.remove(); });
  return im;
}
const scansOf = (c) => (c.scan_list || []).slice().sort((a, b) => a.created.localeCompare(b.created));
function scanNo(c, x, i) {
  // 看哪一次的「第 N 次」：和伺服器一樣只數合進來的（merged.scans_used）；沒合進來的那次不編號，寫「沒合進來」。舊的伺服器沒有 merged：照順序
  const used = (c.merged || {}).scans_used;
  if (!used) return '第 ' + (i + 1) + ' 次・';
  const k = used.indexOf(x.id);
  return k < 0 ? '沒合進來・' : '第 ' + (k + 1) + ' 次・';
}
function scanCount(c) {
  // 卡片頁上面的「N 次掃描」：和伺服器「第 N 次」「N 次掃描合起來」數同一批（merged.scans_used）；有沒合進來的就說合了幾次（第 7d 輪）
  const n = scansOf(c).length, used = ((c.merged || {}).scans_used || []).length;
  return n + ' 次掃描' + (c.merged && used < n ? '・' + used + ' 次合起來' : '');
}
const doneOf = (c) => scansOf(c).filter((s) => s.status !== 'pending');
// 拿來代表這張卡的那一次：判得出來的最近一次（照片糊掉的那次不當封面），沒有就最近一次
const bestScan = (c) => { const d = doneOf(c); return d.filter((s) => s.usable).slice(-1)[0] || d.slice(-1)[0] || null; };
const faceSrcs = (s, f, big) => (s && (s.faces || []).includes(f) ? [big ? stillUrl(s.id, f) : null, thumbUrl(s.id, f)] : []);
// 疑似的也算進去時最低幾分：整張卡合起來的（merged）優先，沒有就用代表的那一次。收藏不要比它摘要的結果還樂觀（第 6 輪審查）。已經有實際分數的卡不寫
// 第 23 輪：整張卡一定給的那個分數（伺服器的 best）排在 estimate 前面：大字是那一個數字，範圍是 lo–hi。有實際分數的、舊的伺服器：照 estimate
const estOf = (c) => (c.best && !c.psa ? {kind: 'range', lo: c.best.low, hi: c.best.high, text: bestText(c.best), word: '預估', phrase: '預估 ' + bestText(c.best), n_scans: c.best.n_scans, best: c.best} : c.estimate || {});
const worstOf = (c) => {
  const s = bestScan(c), p = s && s.predicted, est = c.estimate || {};
  if (c.psa || est.kind !== 'range' || c.best) return null;      // 第 23 輪：有範圍那一行就不再講「最低」
  if (est.worst_text !== undefined) return est.worst_text || null;
  return p && p.low != null && p.worst_text ? p.worst_text : null;
};
function tileSrcs(c, big) {
  const s = bestScan(c);
  return s ? faceSrcs(s, (s.faces || []).includes('front') ? 'front' : 'back', big) : [c.thumb];
}
function crops(status) {
  // 卡片外面的裁切記號；status = 四角（k：dmg 磨白｜weak 輕微｜unk 看不清楚｜ok 沒有｜slab 隔著評級盒）
  const K = {dmg: 'dmg', weak: 'weak', unk: 'unk', ok: 'ok', slab: 'seen', fold: 'seen', print: 'seen', excluded: 'seen', faint: 'faint'};   // 你說不是的（第 13b 輪）、收起來的、印刷瑕疵：灰線（有東西，沒算成傷）；你看不出來：自己的點線（第 12 輪）
  return ['TL', 'TR', 'BR', 'BL'].map((k) => {
    const st = status && status[k];
    return h('i', {class: 'crop c-' + k + (st ? ' k-' + (K[st.k] || 'ok') : ''), 'aria-hidden': 'true'}, st && st.score != null && st.k === 'dmg' ? h('em', {}, fix(st.score, 1)) : null);
  });
}
// 分數章：形狀跟著組別（10 圓章、9 切角框、8 以下雙線框、看不清 虛線框）；上面一行小字說這個數字是什麼（預估／最多）
function gstamp(c) {
  // 第 8 輪 Q-002c：只有上限而且是 10（舊的伺服器）等於什麼都沒說：畫成看不清，不寫「最多 10」
  const est = estOf(c), b = est.best ? binOf(est.best.grade) : c.bin || 'q', st = est.best ? est : c.stamp || {}, none = est.hi == null || (est.kind === 'cap' && est.hi >= 10);
  const box = svg('svg', {viewBox: '0 0 100 40', preserveAspectRatio: 'none', 'aria-hidden': 'true'});
  if (none) box.append(svg('rect', {class: 'dash', x: 1.5, y: 1.5, width: 97, height: 37}));
  else if (b === '10') box.append(svg('rect', {x: 1.5, y: 1.5, width: 97, height: 37, rx: 18.5}));
  else if (b === '9') box.append(svg('path', {d: 'M9 1.5H91L98.5 9V31L91 38.5H9L1.5 31V9z'}));
  else box.append(svg('rect', {x: 1.5, y: 1.5, width: 97, height: 37}));
  const t = none ? '?' : bareOf(st.text), w = none ? '' : upTo(st.text) ? '最多' : st.word;   // 第 10 輪 Q-019d：「最多 10」
  return h('div', {class: 'gst k-' + (none ? 'q' : b), role: 'img', 'aria-label': none ? '還看不清' : w + ' ' + t}, box, w ? h('span', {class: 'w'}, w) : null, h('b', {}, t));
}
// 每一次掃描的分數（紀錄、全部掃描紀錄）：和收藏的章同一套顏色、同一個字「預估」。組別和 cards.grade_bin 一樣
const binOf = (g) => (g == null ? 'q' : g >= 10 ? '10' : g > 8 ? '9' : '8');
function scanMark(s) {
  const lab = s.label && s.label.grade != null, e = lab ? null : s.estimate, p = e ? {low: e.low, high: e.grade, text: String(e.grade)} : predOf(s.predicted || null);   // 第 23 輪：有 estimate 就寫它的那個數字
  const g = lab ? s.label.grade : p && p.low != null ? p.high : null;
  const b = binOf(g);
  const box = svg('svg', {viewBox: '0 0 100 40', preserveAspectRatio: 'none', 'aria-hidden': 'true'});
  if (b === 'q') box.append(svg('rect', {class: 'dash', x: 1.5, y: 1.5, width: 97, height: 37}));
  else if (b === '10') box.append(svg('rect', {x: 1.5, y: 1.5, width: 97, height: 37, rx: 18.5}));
  else if (b === '9') box.append(svg('path', {d: 'M9 1.5H91L98.5 9V31L91 38.5H9L1.5 31V9z'}));
  else box.append(svg('rect', {x: 1.5, y: 1.5, width: 97, height: 37}));
  const cap = !!(e && e.at_most) || ceilOf(p) || upTo(p && p.text);   // 第 23 輪最終檢查：estimate 的「最多」這裡也要寫出來                   // 第 10 輪 Q-019d：壓痕沒檢查的「最多 10」也一樣
  const w = lab ? (s.label.grader || 'PSA') + ' 標籤' : g == null ? '推不出分數' : cap ? '最多' : '預估';   // 有角沒判到：和收藏的 cap 章一樣「最多」
  const t = lab ? String(s.label.grade).replace(/\.0$/, '') : g == null ? '?' : cap ? String(p.high) : p.text;
  return h('div', {class: 'gst tl-gst k-' + b, role: 'img', 'aria-label': w + ' ' + t}, box, h('span', {class: 'w'}, w), h('b', {}, t));
}
// 評級盒的標籤（PSA 實際分數）：蓋在卡片上面，卡片大小不變
function slabLabel(c) {
  const p = c.psa;
  return h('div', {class: 'slabbox'}, h('div', {class: 'slab-lab'},
    h('small', {}, p.grader || 'PSA', h('br'), p.source === 'label' ? '標籤' : '實際'), h('b', {}, String(p.grade))));
}
function dBar(back, title, sub, extra) {
  // back：上一層的網址（返回優先回到從哪裡來）
  return h('div', {class: 'd-bar'}, backBtn(back),
    h('div', {class: 'rbar-id'}, h('span', {class: 'cardname'}, title), sub ? h('span', {class: 'num'}, sub) : null), extra || null);
}
function topBar(extra) {
  return h('div', {class: 'c-top'}, h('span', {class: 'brand'}, icon('target'), 'TCG 預評'), extra || null,
    NATIVE ? h('a', {class: 'btn sq', href: '#', 'data-settings': '', 'aria-label': '設定（Mac 的位址）'}, icon('gear')) : null);
}
function loadingPage(cls, back) {
  // back：第二、三層（下面沒有選單）要有回上一層的箭頭，放在和畫好以後同一個地方：Mac 沒有回答時才走得掉（第 27 輪）
  return h('div', {class: 'c-page ' + (cls || '')}, back ? dBar(back, 'TCG 預評') : topBar(), h('div', {class: 'c-loading', role: 'status'}, h('i'), h('span', {}, '讀取中…')));
}
function failPage(e, again) {
  return h('div', {class: 'c-page'}, topBar(), errBox(e), h('button', {class: 'btn line wide', onclick: again}, icon('refresh'), '再試一次'),
    h('a', {class: 'btn wide', href: '#/new', 'data-scan': ''}, icon('camera'), '先掃一張卡'));
}

// ---------------------------------------------------------------- 整張卡的證據（merged，合約 G）：畫在卡上、數幾處
// 背面的左上角就是正面的右上角（grade._physical）：「幾個角磨白」照實體的角數，和伺服器那一句一樣
const MIRROR = {TL: 'TR', TR: 'TL', BR: 'BL', BL: 'BR'};
const physCorner = (s) => (s.zone === 'corner' && CORNER[s.where] ? (s.face === 'back' ? MIRROR[s.where] : s.where) : null);
const RIM = new Set(['whitening', 'edge nick']);
// 你看放大圖說「有白邊」的角（第 7d 輪）：每一次的記號都只有你標的那一個（伺服器的 site.ids 是 corner:角），程式自己沒有分數
const ownOnly = (s) => s.zone === 'corner' && Object.keys(s.ids || {}).length > 0 && Object.values(s.ids).every((ids) => ids.length && ids.every((id) => id === 'corner:' + s.where));
function askScans(c, s) {
  // 整張卡的這個角可以讓你自己判的那幾次（伺服器的 askable_in）：每一次都沒看清楚的角、你說過沒有的角；你說有白邊的角是有標的那幾次。
  // 隔著評級盒、舊的伺服器（沒有 askable_in）：空的，抽屜照舊
  if ((c.merged || {}).through_slab || s.zone !== 'corner' || !CORNER[s.where]) return [];
  if (s.status === 'unseen' || ((s.status === 'clean' || s.status === 'excluded') && (s.owner_not_in || []).length)) return s.askable_in || [];
  return s.status === 'decisive' && ownOnly(s) ? Object.keys(s.ids) : [];
}
function siteGroups(m) {
  // 每一處照狀態分組：確定的傷、疑似、污漬、沒看清楚、看過沒有。隔著評級盒的（through_slab）全部只供參考（ref）。
  // fold：伺服器收起來的疑似／污漬（只有一次看到，另一次在同一個地方看得一樣清楚卻沒有）：不畫在卡上、不算進疑似和污漬，另外一組。
  // 舊的伺服器沒有 fold：這一組是空的，其他照舊
  // print：你標成印刷瑕疵的（第 7c 輪，伺服器的 status print）：不是傷、不是疑似、不是污漬，自己一組。舊的伺服器沒有：空的
  // faint：第 10 輪 K-001，你按了「看不出來」、別次也沒有算的那一處（伺服器的 status faint）：不算、不畫，清單和抽屜照 merged.faint_sites（faintSites）
  const g = {sure: [], maybe: [], stain: [], unseen: [], clean: [], ref: [], fold: [], print: [], faint: []};
  for (const s of (m && m.sites) || []) {
    if (s.status === 'faint') g.faint.push(s);
    else if (s.fold && (s.status === 'suspect' || s.status === 'stain')) g.fold.push(s);       // 隔著評級盒的也一樣（第 7e 輪：只看到一次的小點），和伺服器的 counts.folded 同一組
    else if (m.through_slab && s.status !== 'clean' && s.status !== 'unseen') g.ref.push(s);
    else if (s.status === 'print') g.print.push(s);
    else if (s.status === 'decisive') g.sure.push(s);
    else if (s.status === 'suspect') g.maybe.push(s);
    else if (s.status === 'stain') g.stain.push(s);
    else if (s.status === 'unseen') g.unseen.push(s);
    else g.clean.push(s);
  }
  return g;
}
function sureGroups(m) {
  // 確定的傷一處一組：同一個實體的角正反面都看到磨白，兩面合成一組（一個號碼、一行）；別的一處一組。正面先、背面後
  const g = siteGroups(m), out = [], at = {};
  for (const f of ['front', 'back']) for (const s of g.sure.filter((x) => x.face === f)) {
    const k = physCorner(s) && RIM.has(s.kind) ? physCorner(s) : null;
    if (k && at[k]) at[k].push(s);
    else { const grp = [s]; out.push(grp); if (k) at[k] = grp; }
  }
  return out;
}
function mergedCounts(m) {
  // 預覽頁那一排：確定 N（照實體的角算，一個角兩面都看到算一處）・疑似 N・污漬 N・沒檢查 N（每一次都沒看清楚的角）
  // 確定 N＝細節清單的行數＝卡上紅色記號的不同號碼數（第 7 輪審查：寫 8、列 10 行、號碼跳到 16）
  // 數字從列出來的那幾組數（和伺服器的 merged.counts 同一條規則，fold 也是伺服器給的）：畫面上的數字一定等於清單的行數
  const g = siteGroups(m);
  return {sure: sureGroups(m).length, maybe: g.maybe.length, stain: g.stain.length, unseen: g.unseen.length, ref: g.ref.length, fold: g.fold.length, print: g.print.length};
}
function faceSure(m) {
  // 每一面有幾處確定的傷（卡上紅色記號的個數）：預覽先開哪一面、正面／背面切換上的小紅字
  const out = {front: 0, back: 0};
  for (const s of siteGroups(m).sure) if (s.face in out) out[s.face] += 1;
  return out;
}
function openFace(m, faces) {
  // 卡片預覽先開確定的傷比較多的那一面；一樣多或都沒有：正面（第 7b 輪：Sylveon 7 處都在背面，卻打開正面）
  const n = faceSure(m), f = n.back > n.front ? 'back' : 'front';
  return faces.includes(f) ? f : faces[0];
}
// 角上的記號種類的短字（角的小方塊放得下的）：磨白、缺口、壓痕
const CORNER_KIND = {whitening: '磨白', 'edge nick': '缺口', 'pressure mark / dent': '壓痕', dent: '壓痕'};
function cornerMarks(c, f) {
  // 一面四個角的裁切記號（整張卡合起來）：確定的磨白＝紅粗線＋分數；疑似＝細紅線；每一次都沒看清楚＝虛線；看過沒有＝灰線
  // 收起來的磨白（fold）、印刷瑕疵（print）：卡上不畫成疑似或傷，但也不是「沒有」（第 7b 輪審查：抽屜寫磨白、分數很高，角卻寫沒有）。
  // site＝這個角點開要看的那一處，what＝角的小方塊上的字（照那一處是什麼寫）
  const m = c.merged, out = {};
  if (!m) return null;
  if (m.through_slab) { for (const k of Object.keys(CORNER)) out[k] = {k: 'slab'}; return out; }
  for (const k of Object.keys(CORNER)) {
    const at = m.sites.filter((s) => s.face === f && s.zone === 'corner' && s.where === k);
    const top = (list) => list.slice().sort((a, b) => (b.score || 0) - (a.score || 0))[0];
    const sure = at.filter((s) => s.status === 'decisive' && RIM.has(s.kind));
    const anySure = top(at.filter((s) => s.status === 'decisive'));
    const weak = top(at.filter((s) => s.status === 'suspect' && !s.fold && RIM.has(s.kind)));
    const maybe = top(at.filter((s) => s.status === 'suspect' && !s.fold));
    const prt = top(at.filter((s) => s.status === 'print'));
    const fold = top(at.filter((s) => s.fold && (s.status === 'suspect' || s.status === 'stain')));
    const kw = (s) => CORNER_KIND[s.kind] || '';
    const said = saidSite(m, at.find((s) => s.status === 'clean' || s.status === 'excluded'));   // 第 13 輪：你按了「不是」的那一處（取消得掉）
    const fnt = (w) => faintSites(m).find((s) => s.face === f && s.zone === 'corner' && s.where === w && !s.counted);
    if (sure.length) { const s = top(sure), own = sure.every(ownOnly);      // 只有你說有白邊（程式沒有分數）：不寫分數
      out[k] = {k: 'dmg', score: own ? null : Math.max(...sure.map((x) => x.score || 0)), site: s, what: own ? OWN_WORD.damage : kw(s) || '磨白'}; }
    else if (weak) out[k] = {k: 'weak', site: weak, what: UNDEC_WORD[weak.undecided] || '疑似' + kw(weak)};
    else if (anySure) out[k] = {k: 'ok', site: anySure, what: kw(anySure) || '有傷'};          // 角上確定的傷不是磨白（例如壓痕）：卡角不畫，字照實寫
    else if (maybe) out[k] = {k: 'ok', site: maybe, what: '疑似' + kw(maybe)};
    else if (prt) out[k] = {k: 'print', site: prt, what: '印刷瑕疵'};
    else if (fold) out[k] = {k: 'fold', site: fold, what: fold.fold === 'veil' ? '在反光裡' : '看到一次'};   // veil 可能看到好幾次，每次都在邊框反光裡
    else if (fnt(k)) out[k] = {k: 'faint', site: fnt(k), what: '你看不出來'};   // 第 10 輪 K-001：你按了「看不出來」（不算）：點開的是 faint_sites 那一處，取消得掉。第 12 輪 R12-2：自己的樣子，不畫成「沒有」
    else if (at.some((s) => s.status === 'unseen')) out[k] = {k: 'unk', site: at.find((s) => s.status === 'unseen')};
    else if (said) out[k] = {k: 'excluded', site: said, what: '你說不是'};   // 第 13b 輪：不畫成「看過，沒有」的勾
    else { const cl = at.find((s) => s.status === 'clean') || null; out[k] = {k: 'ok', site: cl, what: cl && (cl.owner_not_in || []).length ? OWN_WORD.not : '沒有'}; }
  }
  return out;
}
// not：你說「不是」的那一處（伺服器的 sites 裡沒有它：抽屜裡、細節「傷痕」最後收起來的那一列，取消得掉）
// faint、faintkept：第 10 輪 K-001，你按了「看不出來」的那一處（和不是一樣：別次還看得到的照樣算）
// 第 12 輪 R12-2：faint 是自己的樣子（閉著的眼睛，不是勾、不是綠色）：程式量到東西、你看不出來，沒有確認；
// faintsure：照片上量得很清楚、照樣算的那一處（伺服器 faint_sites[].sure）
const STATUS_WORD = {decisive: '確定的傷', suspect: '疑似', stain: '污漬或分不出來', unseen: '沒看清楚', clean: '看過，沒有', ref: '隔著盒子看到的', print: '印刷瑕疵，不算傷', not: '你說不是傷，不算', notkept: '你說不是，別次還看得到，照樣算', excluded: '你說不是傷，不算',
  faint: '你看不出來，沒有確認（不算傷）', faintkept: '你看不出來，別次還看得到，照樣算', faintsure: '你看不出來，照片上量得很清楚，照樣算', shade: '這裡的壓痕沒有檢查'};
const STATUS_GLY = {decisive: 'dmg', suspect: 'weak', stain: 'stain', unseen: 'unk', clean: 'ok', ref: 'ref', print: 'print', not: 'ok', excluded: 'seen', notkept: 'weak', faint: 'faint', faintkept: 'weak', faintsure: 'dmg', shade: 'unk'};
// 第 9 輪審查 R1-1：標了「不是」、別次掃描在同一處還看得到（伺服器的 not_sites[].counted）：整張卡照樣算，不畫成「不算」。「看不出來」一樣
const siteStatus = (c, s) => (c.merged && c.merged.through_slab && s.status !== 'clean' && s.status !== 'unseen' ? 'ref'
  : s.status === 'faint' && s.counted && s.sure === true ? 'faintsure' : (s.status === 'not' || s.status === 'faint') && s.counted ? s.status + 'kept' : s.status);
// 第 9 輪 P-1：你標了「不是」的地方（伺服器的 merged.not_sites，sites 裡沒有它們）：換成一處的樣子，清單和抽屜照常用。
// 要標、要取消的 id 只照伺服器的 labels（只有標了「不是」的；別次的是傷、印刷瑕疵不在裡面，取消不會清掉它們）。舊的伺服器沒有：空的
// v = 'faint'：第 10 輪 K-001，你按了「看不出來」的地方（伺服器的 merged.faint_sites，同一個形狀，labels 只有「看不出來」的 id）
function notSites(m, v = 'not') {
  return ((m || {})[v + '_sites'] || []).map((ns) => {
    const label_ids = {};
    for (const l of ns.labels || []) (label_ids[l.scan] = label_ids[l.scan] || []).push(l.id);
    return Object.assign({}, ns, {status: v, label_ids, seen_in: (ns.seen_in || []).length ? ns.seen_in : Object.keys(label_ids)});
  });
}
const faintSites = (m) => notSites(m, 'faint');
// 第 13 輪：四個角「看過，沒有磨白」那一列裡，有幾次是程式量到東西、你按了「不是」（伺服器的 said_not_in）：打開的是你標了「不是」的那一處，取消得掉。
// 舊的伺服器沒有 said_not_in：null，照舊
const saidSite = (m, s) => (s && (s.status === 'clean' || s.status === 'excluded') && (s.said_not_in || []).length
  ? notSites(m).find((x) => x.face === s.face && x.zone === 'corner' && x.where === s.where && !x.counted) || s : null);
// 第 13 輪 R13-2：掃光看到的卡邊影子（伺服器的 merged.shade）：不是傷、不是疑似、不算處數，那裡的壓痕沒有檢查。checked_in＝別次的掃光照到這裡、沒有這種影子。
// 換成一處的樣子，清單和抽屜照常用；隔著評級盒的、舊的伺服器：空的
const shadeSites = (m) => (!m || m.through_slab ? [] : m.shade || []).map((s, i) => Object.assign({}, s, {status: 'shade', key: 'shade-' + i, seen_in: s.scans || [], not_seen_in: s.checked_in || [], label_ids: {}}));
// 沒看清楚的角：真正的原因從各次掃描的摘要讀（滿版卡是看過但不能說乾淨，不是沒看清楚）
function unseenWhy(c, s) {
  const whys = scansOf(c).filter((x) => (s.unseen_in || []).includes(x.id)).map((x) => (((x.corners || {})[s.face] || {})[s.where] || {}).why).filter(Boolean);
  return whys.length && whys.every((w) => w === whys[0]) ? whys[0] : null;
}
function siteWhere(s) { return FACE[s.face] + (s.where_zh || CORNER[s.where] || ''); }
function siteWhat(c, s) {
  if (s.status === 'unseen' && c.merged && c.merged.through_slab) return SLAB_UNSEEN;   // 評級盒裡的卡：每一次的角都是 slab（或沒給原因）
  if (s.status === 'unseen') { const w = unseenWhy(c, s); return w === 'foil' ? '看過了，很淡的磨白可能看漏：沒有記號不代表乾淨' : w === 'slab_edge' ? '隔著評級盒看不到最外圈，是盒子的關係，不用重拍' : w && UNK_WORD[w] ? '沒有判：' + UNK_WORD[w] + (w === 'covered' || w === 'edge' ? '，放大圖也看不出來，可以再掃一次' : '') : '每一次都沒看清楚'; }
  if (s.status === 'shade') return '影子或反光，分不出是不是壓痕';
  if (s.status === 'excluded' || s.status === 'clean' && (s.said_not_in || []).length) return '程式量到東西，你說不是（不算傷）';
  if (s.status === 'suspect' && UNDEC_WORD[s.undecided]) return UNDEC_WORD[s.undecided] + '（照片上是' + (s.kind === 'edge nick' ? '切邊的小白點' : '白的') + '）';
  if (s.status === 'clean') return (s.owner_not_in || []).length ? '你看過放大圖，說沒有白邊' : '看過，沒有磨白';
  if (ownOnly(s)) return '你看過放大圖，說有白邊（算傷）';
  // 印刷瑕疵：程式本來看成什麼也寫（伺服器的 seen_as），一眼知道是哪一個記號被改了
  if (s.status === 'print') return PRINT_WORD + (s.seen_as ? '・程式原本看成' + s.seen_as : '');
  return (s.kind_zh || '傷') + (s.reported ? '・你補報的' : '');
}
function seenLine(c, s) {
  // 「N 次掃描都看到」：一眼看出這一處是幾次掃描合起來的。收起來的：伺服器那一句（第幾次看到、第幾次沒有）
  if (s.fold && s.fold_text) return s.fold_text;
  const n = ((c.merged || {}).scans_used || []).length, k = (s.seen_in || []).length;
  if (s.status === 'shade') return k + ' 次掃描在這裡沒有檢查到壓痕' + ((s.checked_in || []).length ? '，別次沒有看到這種影子' : '');
  if (s.status === 'clean' || s.status === 'excluded') {   // excluded：第 13b 輪，你按過「不是」的角（以前也叫 clean）
    const looks = (s.not_seen_in || []).length, no = (s.said_not_in || []).length;   // 第 13 輪：你按了「不是」的那幾次不算「看過，沒有」
    return [looks || !no ? looks + ' 次掃描看過，都沒有' : null, no ? no + ' 次掃描程式量到東西，你按了「不是」' : null].filter(Boolean).join('・');
  }
  // 第 9 輪審查 R1-1：你標了「不是」的那一處，seen_in 是你標的那幾次（不是「只有幾次看到」：別次可能看得很清楚）
  if (s.status === 'not') return '你在 ' + k + ' 次掃描標了「不是」' + (k < n ? '（共 ' + n + ' 次）' : '');
  if (s.status === 'faint') return '你在 ' + k + ' 次掃描按了「看不出來」' + (k < n ? '（共 ' + n + ' 次）' : '');
  if (ownOnly(s)) return '程式沒判，你看了 ' + k + ' 次掃描的放大圖';
  // 有幾次是你看放大圖說有白邊的（那幾次的記號只有你標的 corner:角）：分開寫，不算成程式看到（第 7d 輪審查）
  const own = s.zone === 'corner' ? (s.seen_in || []).filter((sid) => ((s.ids || {})[sid] || []).length && s.ids[sid].every((id) => id === 'corner:' + s.where)).length : 0;
  if (own) return (k - own) + ' 次掃描看到・' + own + ' 次是你看放大圖說的' + (k < n ? '（共 ' + n + ' 次）' : '');
  // 滿版卡的角看過了、只是不能說乾淨，不是照片沒拍清楚：這裡不能又說沒看清楚（第 7d 輪審查）
  if (s.status === 'unseen') return n + (c.merged && c.merged.through_slab ? ' 次掃描都隔著評級盒' : unseenWhy(c, s) === 'foil' ? ' 次掃描都是滿版卡的角' : ' 次掃描都沒看清楚');
  if (n <= 1) return '只有 1 次掃描';
  return k >= 2 ? k + ' 次掃描都看到' + (k < n ? '（共 ' + n + ' 次）' : '') : '只有 1 次看到（共 ' + n + ' 次）';
}
function siteThumb(c, s) {
  // 清單的小圖：看到這一處的那一次（照時間最早、解析度通常最高）的 12 px/mm 圖切 10 mm 見方
  const sid = (s.seen_in || [])[0] || (s.not_seen_in || [])[0] || (bestScan(c) || {}).id;
  if (!sid) return h('span', {class: 'thumb'});
  const span = 10, x0 = clamp(s.x_mm - span / 2, -1, W_MM + 1 - span), y0 = clamp(s.y_mm - span / 2, -1, H_MM + 1 - span);
  return h('span', {class: 'thumb', 'aria-hidden': 'true', style: bgOf(stillUrl(sid, s.face)) + ';background-size:' + (VB_W / span * 100).toFixed(1) + '% auto;' +
    'background-position:' + ((x0 + 1) / (VB_W - span) * 100).toFixed(2) + '% ' + ((y0 + 1) / (VB_H - span) * 100).toFixed(2) + '%'});
}
function marksLayer(c, f) {
  // 卡上的記號：確定的傷＝紅色實心、疑似＝黃色空心、污漬＝很小的點、沒看清楚的角＝虛線方框、印刷瑕疵＝紫色的圈和點（不是紅、不是黃框，沒有號碼）。編號和細節頁的清單一樣
  const g = siteGroups(c.merged), pos = (s) => 'left:' + ((clamp(s.x_mm, 0, W_MM) + 1) / VB_W * 100).toFixed(2) + '%;top:' + ((clamp(s.y_mm, 0, H_MM) + 1) / VB_H * 100).toFixed(2) + '%';
  const no = siteNumbers(c);
  const list = [...g.stain, ...g.ref, ...shadeSites(c.merged).filter((s) => !(s.checked_in || []).length), ...g.unseen, ...g.maybe, ...g.sure, ...g.print].filter((s) => s.face === f);   // 印刷瑕疵的圈畫在最上面：不被角上的號碼蓋住（第 7d 輪）
  return h('div', {class: 'mk', 'aria-hidden': 'true'}, list.map((s) => {
    const st = siteStatus(c, s);
    return h('span', {class: 'mk-' + (st === 'shade' ? 'unseen' : st), style: pos(s)}, st === 'decisive' || st === 'suspect' ? h('i', {}, no[s.key]) : null);
  }));
}
function siteNumbers(c) {
  // 編號：確定的 1…N（同一個角正反面同一個號碼），疑似接著編；各自正面先、背面後（預覽的記號、細節的清單、抽屜用同一個號碼）
  const g = siteGroups(c.merged), out = {};
  let n = 0;
  for (const grp of sureGroups(c.merged)) { n += 1; for (const s of grp) out[s.key] = n; }
  for (const f of ['front', 'back']) for (const s of g.maybe.filter((x) => x.face === f)) out[s.key] = ++n;
  return out;
}
function nearestSite(c, f, x, y) {
  // 手指點在卡上的位置（mm）→ 最近的一處：記號很密（污漬幾十個），用距離挑，不靠手指剛好按到小點
  const all = ((c.merged || {}).sites || []).filter((s) => s.face === f && !s.fold && s.status !== 'faint');    // 收起來的、你看不出來的沒畫在卡上：點不到
  const d = (s) => Math.hypot(clamp(s.x_mm, 0, W_MM) - x, clamp(s.y_mm, 0, H_MM) - y);
  const big = all.filter((s) => ['decisive', 'suspect', 'print'].includes(s.status)).sort((a, b) => d(a) - d(b))[0];
  if (big && d(big) <= 6) return big;
  const any = all.concat(shadeSites(c.merged).filter((s) => s.face === f && !(s.checked_in || []).length)).sort((a, b) => d(a) - d(b))[0];
  return any && d(any) <= 5 ? any : null;
}
function tapSite(c, f, x, y, ppx) {
  // 點卡片（第 7d 輪）：點在確定／疑似的號碼方塊上（半邊 9 px）就是那一處；再來是印刷瑕疵的圈，44 px 見方都算點到（圈很小、常在角的號碼旁邊）；
  // 都不是才挑最近的一處。ppx = 畫面上一 mm 幾 px
  const all = ((c.merged || {}).sites || []).filter((s) => s.face === f && !s.fold && s.status !== 'faint' && siteStatus(c, s) !== 'ref');
  const d = (s) => Math.hypot(clamp(s.x_mm, 0, W_MM) - x, clamp(s.y_mm, 0, H_MM) - y);
  const box = (s, half) => Math.abs(clamp(s.x_mm, 0, W_MM) - x) * ppx <= half && Math.abs(clamp(s.y_mm, 0, H_MM) - y) * ppx <= half;
  const pick = (list) => list.sort((a, b) => d(a) - d(b))[0] || null;
  return pick(all.filter((s) => (s.status === 'decisive' || s.status === 'suspect') && box(s, 9)))
    || pick(all.filter((s) => s.status === 'print' && box(s, 22))) || nearestSite(c, f, x, y);
}

// ---------------------------------------------------------------- 第一層：收藏（一次 /api/cards 就畫完）
async function homePage(quiet) {
  const kept = COL.node;                                          // 上次畫好的，之後你什麼都沒改：先放回來（圖、捲到哪都在），同時問伺服器有沒有變
  if (kept && quiet === true) { /* 就在畫面上：不動，變了才重畫 */ } else if (kept) { put(app, kept); restoreScroll(); } else put(app, loadingPage('home'));
  let d;
  try { d = await api('/api/cards'); } catch (e) {
    if (here() !== '') return;
    if (quiet === true) { clearTimeout(timer); timer = setTimeout(window.TCGRefresh, 5000); return; }   // app 請它更新時剛好連不上：畫面留著，過一下再問（換頁時 timer 會停）
    put(app, failPage(e, homePage));
    nativeReady();
    return;
  }
  if (here() !== '') return;
  pageFresh();
  COL.home = d;
  if (COL.node && COL.drawn === d) {                              // COL.node 不是 kept：等的時候 sync 或你按的篩選可能已經重畫過，那一份才是新的
    if (app.firstChild !== COL.node) { put(app, COL.node); restoreScroll(); }   // 沒變，可是上一次沒連上、畫面上是錯誤頁：放回來
    return;
  }
  const y = window.scrollY;
  drawHome(d);
  nativeReady();
  if (kept) window.scrollTo(0, y); else restoreScroll();
}

// app 請頁面更新（背景傳的卡算好了、拍攝畫面關掉了）：停在收藏就問一次伺服器，變了才重畫，捲動位置不動。false = 沒有做，app 會整頁重新載入
window.TCGRefresh = () => {
  if (here() !== '' || !COL.node) return false;
  homePage(true);
  return true;
};

// 九宮格或清單：記在這台手機上（下次打開還是同一種）
function homeView() {
  if (V.view) return V.view;
  try { V.view = localStorage.getItem('tcg.view') === 'list' ? 'list' : 'grid'; } catch (e) { V.view = 'grid'; }
  return V.view;
}
function setHomeView(v) {
  V.view = v;
  try { localStorage.setItem('tcg.view', v); } catch (e) { /* 私密瀏覽：這一次記得就好 */ }
}
const FILTERS = [['all', '全部'], ['10', '有機會 10'], ['9', '最多到 9'], ['8', '8 以下'], ['q', '還看不清'], ['graded', '已鑑定']];

// 第 28 輪 C5：提醒在收藏裡也看得到，點進去才決定
const twinMark = (c) => ((c.maybe_same || []).length ? h('span', {class: 'copyq'}, '可能和 Nº ' + c.maybe_same[0].no + ' 同一張') : (c.odd_scans || []).length ? h('span', {class: 'copyq'}, '裡面有一次可能不是同一張') : null);
function findCards(d, q) {
  // 第 28 輪 C8：打號碼 → 那一張（併掉的號碼 → 它現在在的那張）；打字 → 卡名、卡號、註記裡有的。say = 要多說的一句
  const t = q.trim().toLowerCase(), n = /^(?:nº|no\.?|n°|#)?\s*(\d+)$/.exec(t);
  if (n) {
    const no = +n[1], hit = d.cards.find((c) => c.no === no), into = hit ? null : d.cards.find((c) => (c.nos || []).includes(no));
    if (hit || into) return {list: [hit || into], say: into ? 'Nº ' + no + ' 併進 Nº ' + into.no + ' 了' : null};
  }
  const list = d.cards.filter((c) => [c.name, cardLabel(c), c.sub, c.copy_note].some((x) => (x || '').toLowerCase().includes(t)));
  const gone = n && +n[1] > 0 && (+n[1] < d.next_no ? 'Nº ' + n[1] + ' 已經不在收藏裡了（刪掉的號碼不會再用）' : '還沒有 Nº ' + n[1]);
  return {list, say: gone ? gone + (list.length ? '。卡名或卡號裡有 ' + n[1] + ' 的：' : '') : list.length ? null : '找不到「' + q.trim() + '」'};
}

function gridTile(c) {
  // 九宮格的一格：卡片正面、分數章蓋在上面，名字在下面
  return h('a', {class: 'gtile' + (c.psa ? ' slabbed' : ''), href: '#/card/' + c.id},
    h('span', {class: 'proofc'}, cardImg(tileSrcs(c, false), ''), c.psa ? slabLabel(c) : gstamp(c)),
    h('span', {class: 'gt-no'}, noTag(c), copyOf(c) ? h('span', {class: 'copyn'}, numText(copyOf(c))) : null, twinMark(c)),
    h('span', {class: 'gt-name'}, c.name),
    h('span', {class: 'gt-sub'}, cardLabel(c) ? h('span', {class: 'gt-lab'}, numText(cardLabel(c))) : null, c.tag ? h('span', {class: 'lf' + (c.reshoot || c.stage === 'send' || c.needs_grade ? ' hot' : '')}, c.tag) : null));
}
function listRow(c) {
  // 清單的一行：小圖、卡名、預估、一句為什麼、送評走到哪
  const est = estOf(c), worst = worstOf(c);
  const why0 = (c.why || []).filter((t) => !(c.psa && /隔著盒子估/.test(t)))[0];
  return h('a', {class: 'crow' + (c.psa ? ' slabbed' : ''), href: '#/card/' + c.id},
    h('span', {class: 'cr-img'}, cardImg(tileSrcs(c, false), '')),
    h('span', {class: 'cr-main'},
      h('span', {class: 'cr-top'}, noTag(c), h('b', {class: 'nm'}, c.name)),
      copyOf(c) || twinMark(c) ? h('span', {class: 'cr-copy'}, numText(copyOf(c)), copyOf(c) && twinMark(c) ? ' ' : null, twinMark(c)) : null,
      cardLabel(c) ? h('span', {class: 'cr-lab'}, numText(cardLabel(c))) : null,
      why0 ? h('span', {class: 'cr-why'}, numText(why0)) : null,
      worst ? h('span', {class: 'cr-worst'}, numText(worst)) : null,
      h('span', {class: 'cr-stage'}, h('i', {class: 'lf' + (c.reshoot || c.stage === 'send' || c.needs_grade ? ' hot' : '')}, c.tag || c.stage_text))),
    h('span', {class: 'cr-grade k-' + (c.psa ? 'psa' : c.bin || 'q')},
      h('small', {}, c.psa ? (c.psa.grader || 'PSA') + (c.psa.source === 'label' ? ' 標籤' : ' 實際') : est.hi == null ? '還看不清' : upTo(est.text) ? '最多' : est.word),
      h('b', {class: 'num'}, c.psa ? String(c.psa.grade) : est.hi == null ? '?' : bareOf(est.text))));
}

function drawHome(d) {
  const cs = d.cards, byId = Object.fromEntries(cs.map((c) => [c.id, c]));
  const acts = d.next || [];

  // 下一步：整條是一個按鈕，直接到那張卡要做的地方；右邊的方塊換下一件（1/2）
  let next = null;
  if (cs.length) {
    if (!acts.length) next = h('div', {class: 'next calm'}, h('small', {}, '下一步'), h('b', {}, '都處理好了，有新卡再掃'), h('span'));
    else {
      const i = V.next % acts.length, a = acts[i];
      next = h('div', {class: 'next' + (acts.length > 1 ? ' has-more' : '')},
        h('a', {class: 'go', href: a.href, 'data-scan': /\/scan$/.test(a.href) ? a.card : null}, h('small', {}, '下一步' + (a.no ? '・Nº ' + a.no : '')), h('b', {}, numText(a.text)), icon('right')),
        acts.length > 1 ? h('button', {class: 'more', 'aria-label': `第 ${i + 1} 件，共 ${acts.length} 件；換下一件`, onclick: () => { V.next++; drawHome(d); }},
          h('span', {class: 'num'}, (i + 1) + '/' + acts.length), h('small', {}, '換一件')) : null);
    }
  }

  const groups = d.groups.map((g) => Object.assign({}, g, {list: g.cards.map((id) => byId[id]).filter(Boolean).sort(byGrade)}));
  const count = (k) => (k === 'all' ? cs.length : (groups.find((g) => g.key === k) || {list: []}).list.length);
  if (V.bin && !count(V.bin)) V.bin = null;
  const view = homeView();

  let board, tools = null, viewsw = null, find = null;
  if (!cs.length) {
    // 第一次打開：收藏是空的。講清楚第一步要做什麼、做完會看到什麼
    board = h('section', {class: 'board'}, h('div', {class: 'empty'},
      h('div', {class: 'proof'}, h('div', {class: 'slot'}), crops(null)),
      h('h2', {}, '收藏還是空的'),
        [h('p', {}, '掃第一張卡。掃完它會放在這裡，給一個編號，蓋上預估能到幾分；以後每次重拍、送評、PSA 回來的分數都記在這張卡上。'),
          h('ol', {class: 'first-steps'},
            h('li', {}, h('span', {class: 'num'}, '1'), '拍正面，再拍背面（app 會一步一步帶你拍）'),
            h('li', {}, h('span', {class: 'num'}, '2'), '這台 Mac 量置中、找角和邊的傷，大約一兩分鐘'),
            h('li', {}, h('span', {class: 'num'}, '3'), '卡片出現在這裡：點進去看傷在哪、值不值得送'))],
      h('a', {class: 'btn first', href: '#/new', 'data-scan': ''}, icon('camera'), '掃第一張卡')));
  } else {
    // 篩選（分數組）和九宮格／清單的切換
    tools = h('div', {class: 'c-tools'},
      h('div', {class: 'chips2', role: 'group', 'aria-label': '只看哪一組'}, FILTERS.filter(([k]) => k === 'all' || count(k)).map(([k, t]) =>
        h('button', {class: (V.bin || 'all') === k ? 'on' : '', 'aria-pressed': String((V.bin || 'all') === k), onclick: () => { V.bin = k === 'all' ? null : k; drawHome(d); }},
          t, h('span', {class: 'num'}, String(count(k)))))));
    viewsw = h('div', {class: 'viewsw', role: 'group', 'aria-label': '排法'},
        h('button', {class: view === 'grid' ? 'on' : '', 'aria-pressed': String(view === 'grid'), 'aria-label': '九宮格', onclick: () => { setHomeView('grid'); drawHome(d); }}, icon('grid')),
        h('button', {class: view === 'list' ? 'on' : '', 'aria-pressed': String(view === 'list'), 'aria-label': '清單', onclick: () => { setHomeView('list'); drawHome(d); }}, icon('rows')));
    const shown = groups.filter((g) => g.list.length && (!V.bin || g.key === V.bin)).sort((a, b) => GROUP_ORDER.indexOf(a.key) - GROUP_ORDER.indexOf(b.key));
    const heads = shown.length > 1;              // 只有一組時不用組名（篩選鈕已經寫了）
    const grid = (list) => h('section', {class: 'board grid', 'aria-label': '收藏'}, h('div', {class: 'gwrap'}, list.map(gridTile)));
    // 九宮格不分段（章的形狀和顏色已經是組別，分段會讓一組一張的收藏稀稀落落）：照組別、編號排成一片
    const whole = () => (view === 'grid' ? grid(shown.flatMap((g) => g.list))
      : h('section', {class: 'clist', 'aria-label': '收藏'}, shown.map((g) => [
        heads ? h('h2', {class: 'l-head sw-' + g.key}, h('i', {class: 'sw'}), GROUP[g.key].label, h('span', {class: 'num'}, String(g.list.length))) : null,
        g.list.map(listRow)])));
    // 第 28 輪 C8：打貼紙上的號碼找卡（也可以打卡名）。打字時只換下面那一塊，欄位不重畫；找的時候不照篩選、上面的「下一步」收起來
    board = h('div', {});
    const look = () => {
      const q = V.q.trim(), got = q ? findCards(d, q) : null;
      if (tools) tools.hidden = !!got;
      put(board, !got ? whole() : [h('p', {class: 'find-say', role: 'status'}, numText(got.say || '找到 ' + got.list.length + ' 張')),
        !got.list.length ? null : view === 'grid' ? grid(got.list) : h('section', {class: 'clist', 'aria-label': '找到的卡'}, got.list.map(listRow))]);
      return got;
    };
    const box = h('input', {type: 'text', value: V.q, placeholder: '打編號或卡名', 'aria-label': '找卡：打貼紙上的編號或卡名', autocomplete: 'off', autocapitalize: 'off', spellcheck: 'false', enterkeyhint: 'search'});
    box.addEventListener('input', () => { V.q = box.value; look(); });
    find = h('form', {class: 'find', role: 'search', onsubmit: (e) => {
      e.preventDefault();
      const got = V.q.trim() ? look() : null;
      box.blur();
      if (got && got.list.length === 1) location.hash = '#/card/' + got.list[0].id;     // 打完號碼按「搜尋」：直接到那一張
    }}, h('span', {class: 'find-no', 'aria-hidden': 'true'}, 'Nº'), box,
      h('button', {type: 'button', class: 'btn sq', 'aria-label': '清掉', onclick: () => { V.q = box.value = ''; look(); }}, icon('close')));
    look();
  }

  // 第 28 輪 C8：剛掃的（一天內第一次掃的）：照掃的順序倒著排，號碼寫大的，一疊卡掃完回來照著貼貼紙
  const fresh = cs.filter((c) => Date.now() - new Date((c.created || '').replace(' ', 'T')).getTime() < 864e5).sort((a, b) => b.no - a.no).slice(0, 30);
  const tray = fresh.length ? h('section', {class: 'tray', 'aria-label': '剛掃的，照編號貼貼紙'},
    h('div', {class: 'tray-head'}, h('b', {}, '剛掃的'), h('small', {}, '最新的在最前面。照編號寫貼紙，貼在卡套外面')),
    h('div', {class: 'tray-row'}, fresh.map((c) => h('a', {class: 'tray-item', href: '#/card/' + c.id},
      h('span', {class: 'tray-img'}, cardImg([c.thumb], '', null)),
      h('span', {class: 'tray-t'}, noTag(c), h('b', {}, c.busy ? '還在算' : c.name), h('span', {class: 'num'}, when(c.created))))))) : null;

  // 搬家的說明（第一次開新版時）：看過就收起來
  const mig = d.migrated && d.migrated.text;
  let seen = null;
  try { seen = localStorage.getItem('tcg.migrated'); } catch (e) { /* 私密瀏覽 */ }
  const notice = mig && seen !== d.migrated.at ? h('div', {class: 'notice'}, icon('info'), h('p', {}, mig),
    h('button', {class: 'btn small', onclick: (e) => { try { localStorage.setItem('tcg.migrated', d.migrated.at); } catch (err) { /* 私密瀏覽 */ } e.currentTarget.closest('.notice').remove(); }}, '知道了')) : null;

  // 刊頭的一句話：最重要的事實直接寫（有沒有機會 10、PSA 實際分數有幾筆）
  const n10 = (groups.find((g) => g.key === '10') || {list: []}).list.length;
  // 伺服器的第一句「目前沒有一張有機會 10」只講還沒鑑定的卡：收藏裡已經有 PSA 10（例如評級盒）時照實寫（第 6 輪審查）
  const g10 = cs.filter((c) => c.psa && c.psa.grade >= 10).length, nGraded = cs.filter((c) => c.psa).length;
  let fact = (d.fact || []).slice();
  if (cs.length && !n10 && nGraded && fact.length) fact[0] = nGraded === cs.length ? '每一張都鑑定過了' : '還沒鑑定的卡裡，沒有一張有機會 10';
  if (g10) fact = ['已有 ' + g10 + ' 張 PSA 10'].concat(fact);
  const red = (t) => /沒有一張有機會 10/.test(t);
  put(app, h('div', {class: 'c-page home'},
    topBar(viewsw),
    h('div', {class: 'c-mast'},
      h('h1', {}, '我的收藏', fact.map((t, i) => h('small', {class: (i && !red(t) ? 'f2' : 'f1') + (red(t) ? ' none' : '')}, numText(t)))),
      h('div', {class: 'c-count'}, h('span', {class: 'num'}, String(d.n_cards).padStart(2, '0')),
        h('span', {}, h('b', {}, '張卡'), h('span', {}, d.n_scans + ' 次掃描')))),
    notice, next, tray, find, tools, board,
    h('div', {class: 'c-foot'},
      h('p', {}, '卡片上的預估是照 PSA 公開的文字規則和量到的數字推的，', d.n_real ? 'PSA 實際分數只有 ' + d.n_real + ' 筆，還不夠校正，' : '還沒有用任何一張真的 PSA 分數對過，', '不是保證。'),
      h('div', {class: 'foot-links'},
        h('a', {class: 'btn line small', href: '#/history'}, '全部掃描紀錄'),
        h('a', {class: 'btn line small', href: '/api/export.csv', download: ''}, icon('download'), '匯出 CSV'),
        NATIVE ? h('a', {class: 'btn line small', href: '#', 'data-settings': ''}, icon('gear'), '設定') : null))));
  COL.node = app.firstChild; COL.drawn = d;
}

// ---------------------------------------------------------------- 第二層：卡片預覽
async function cardPage(id, sub, sid) {
  const had = COL.card && COL.card.id === id ? COL.card : null;   // 剛剛看過的這張卡（從細節回來）：先照手上的畫，同時問伺服器有沒有變
  const inDetail = () => !!(CARD_RE.exec(location.hash) || [])[4];
  const first = (c) => {
    COL.card = c;
    S.line = null;
    V.scan = sid && c.scans.includes(sid) ? sid : null;
    drawPreview(c);
    cardSub(c, sub);
    nativeReady();
    restoreScroll();
  };
  if (had) first(had); else put(app, loadingPage('report', '#/'));
  let c;
  try { c = await api('/api/card/' + id); } catch (e) {
    if (!here().startsWith('card/' + id) || (had && inDetail())) return;
    hideDrawer();
    put(app, h('div', {class: 'c-page'}, dBar('#/', '找不到這張卡'), errBox(e), h('a', {class: 'btn line wide', href: '#/'}, '回我的收藏')));
    nativeReady();
    return;
  }
  if (!here().startsWith('card/' + id)) return;
  if (c.id !== id) { movedTo(c); return; }
  if (!had) { first(c); return; }
  if (c === had || c === COL.card) return;                        // 沒變
  if (COL.card !== had) { reloadCard(id); return; }               // 等的時候你改了東西：這一份可能是改以前的，再讀一次
  COL.card = c;
  if (S.detail || !inDetail()) redrawCard(c);                     // 已經點進細節、還在讀的：detailPage 畫的時候會用新的
  const open = (CARD_RE.exec(location.hash) || [])[2];
  if (open) cardSub(c, open);                                     // 開著的抽屜（填分數、決定送不送）也是照舊的畫的
}
function movedTo(c) {
  // 第 28 輪 C3：這個編號併進別張了（舊的網址、舊的分頁）：換成它現在在的那張，網址後面的照舊
  toast('這張併進 Nº ' + c.no + ' 了');
  COL.card = c;
  replaceTo(location.hash.replace(/^#\/card\/c\d+/, '#/card/' + c.id));
}
function cardSub(c, sub) {
  if (sub === 'psa') psaDrawer(c);
  else if (sub === 'scan') scanDrawer(c);
  else if (sub === 'act') actDrawer(c);
  else hideDrawer();
}
async function cardPost(c, body, okText) {
  try {
    const j = await api('/api/card/' + c.id, body);
    if (okText) toast(okText);
    COL.card = Object.assign({}, c, j.card, {scan_list: c.scan_list, merged: c.merged});   // 掃描的摘要、合起來的證據沒變
    return COL.card;
  } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); return null; }
}
function redrawCard(c) {
  // 卡片的資料變了（決定送不送、改名、標了是傷）：在原地重畫現在這一層，捲動位置不變
  const y = window.scrollY;
  if (S.detail && S.detail.card.id === c.id) S.detail.again(c);
  else drawPreview(c);
  window.scrollTo(0, y);
}
async function reloadCard(id) {
  try { const c = await api('/api/card/' + id); COL.card = c; COL.home = null; if (here().startsWith('card/' + id)) redrawCard(c); return c; } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); return null; }
}

function previewScan(c) {
  // 預覽要用哪一次的照片：選了某一次就用那一次；沒選就用判得出來的最近一次
  const list = scansOf(c);
  return (V.scan && list.find((s) => s.id === V.scan)) || bestScan(c);
}
function primaryStep(c) {
  // 卡片預覽上唯一的主要按鈕：照這張卡現在走到哪，給下一件事
  const life = LIFE[c.stage] || 1, est = estOf(c);
  const wait = scansOf(c).slice(-1)[0];
  if (wait && !scansOf(c).some((s) => s.status !== 'pending' && s.status !== 'lost')) return h('a', {class: 'btn ink wide', href: '#/scan/' + wait.id}, c.busy ? '看計算進度' : '沒有算成，重新計算');   // 第 28 輪：收下就有卡，還沒有結果
  if (c.needs_grade) return h('a', {class: 'btn ink wide', href: '#/card/' + c.id + '/psa'}, '填上標籤的分數');
  if (c.reshoot && life === 1) return h('a', {class: 'btn ink wide', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), '重拍這張卡');
  if (c.stage === 'scanned' && est.hi == null) return h('a', {class: 'btn ink wide', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), '再掃一次這張卡');
  if (c.stage === 'scanned') return h('a', {class: 'btn ink wide', href: '#/card/' + c.id + '/act'}, '決定送不送');
  if (c.stage === 'send') return h('button', {class: 'btn ink wide', onclick: async () => { const n = await cardPost(c, {stage: 'sent'}, '記下了：今天寄出'); if (n) redrawCard(n); }}, icon('mail'), '我寄出了');
  if (c.stage === 'fix') return h('a', {class: 'btn ink wide', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), '處理完了，再掃一次');
  if (c.stage === 'sent') return h('a', {class: 'btn ink wide', href: '#/card/' + c.id + '/psa'}, 'PSA 回來了，填實際分數');
  if (c.stage === 'skip') return h('a', {class: 'btn line wide', href: '#/card/' + c.id + '/act'}, '不送了・改主意？');
  if (c.stage === 'back' && c.psa) return h('button', {class: 'btn line wide', onclick: () => vsDrawer(c)}, '對照：本程式估的和' + (c.psa.source === 'label' ? '標籤' : '實際') + '分數');
  return null;
}

// 第 28 輪 C8、C2：卡片頁最上面的編號（大的）、同一個印刷的第幾張、你寫的註記。剛掃完打開的（#/card/<id>/at/<掃描>）講貼紙
function noBar(c) {
  const fresh = /\/at\//.test(location.hash);
  return h('section', {class: 'no-bar', 'aria-label': '編號'},
    fresh ? noSays(c, c.scans.length === 1) : h('span', {class: 'no-big', 'aria-label': '編號 ' + c.no}, h('small', {}, 'Nº'), h('b', {class: 'num'}, String(c.no))),
    h('button', {class: 'no-note', 'aria-label': '改這一張的註記', onclick: () => noteDrawer(c)}, icon('pen'), h('span', {}, numText(copyOf(c) || '加註記'))));
}
function noteDrawer(c) {
  const box = h('input', {type: 'text', value: c.copy_note || '', maxlength: 30, placeholder: '例如：左邊那張、盒子裡的', 'aria-label': '這一張的註記', autocomplete: 'off'});
  openDrawer('', h('h2', {}, 'Nº ' + c.no + ' 的註記'),
    h('p', {}, '寫在編號旁邊，分得出一樣的卡。最多 30 個字。'),
    h('form', {class: 'rename', onsubmit: async (e) => {
      e.preventDefault();
      const n = await cardPost(c, {copy_note: box.value.trim()}, '記下了');
      if (n) { COL.home = null; hideDrawer(); redrawCard(n); }
    }}, h('span', {}, '註記'), box, h('button', {class: 'btn ink small'}, '存')));
}
// 第 28 輪 C3–C5：同一張實體卡的事：提醒（可能是同一張、可能不是同一張；只提醒，按了才做）、併進來的號碼和還原、同一個印刷的別張
const WHY_SAME = {cert: '評級盒標籤上的證書號碼一樣', edges: '四邊留白的比例幾乎一樣'};
const WHY_ODD = {print: '認出來的是另一張卡', edges: '四邊留白的比例和別次差很多'};
function copyBox(c) {
  const rows = [];
  const ask = (text, sub, ...btns) => rows.push(h('div', {class: 'copy-row ask'}, icon('question'), h('div', {}, h('b', {}, numText(text)), h('small', {}, sub)), h('div', {class: 'copy-act'}, btns)));
  const done = async (path, body, okText) => {
    try { await api('/api/card/' + c.id + path, body); toast(okText); COL.home = null; reloadCard(c.id); } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); }
  };
  for (const o of c.maybe_same || []) {
    ask('和 Nº ' + o.no + ' 可能是同一張', (WHY_SAME[o.why] || '') + '。是不是，看實體卡決定',
      h('button', {class: 'btn ink small', onclick: () => mergeDrawer(c, o.id)}, '是同一張，合併'),
      h('button', {class: 'btn line small', onclick: () => done('/apart', {other: o.id}, '記下了：是兩張')}, '不是'));
  }
  for (const o of c.odd_scans || []) {
    const s = scansOf(c).find((x) => x.id === o.scan);
    if (!s) continue;
    ask(when(s.created) + ' 那一次可能不是同一張', WHY_ODD[o.why] || '',
      h('button', {class: 'btn ink small', onclick: () => splitAsk(c, s)}, '不是同一張，分出去'),
      h('button', {class: 'btn line small', onclick: () => done('', {sure_same: true}, '記下了：都是這一張')}, '是同一張'));
  }
  for (const j of c.joined || []) {
    rows.push(h('div', {class: 'copy-row'}, icon('merge'), h('div', {}, h('b', {}, numText('原本的 Nº ' + j.no + ' 併進來了')),
      j.dropped.map((r) => h('small', {}, numText('沒有用到的' + r.what + '：' + r.drop + '（還原就回來）')))),
    h('div', {class: 'copy-act'}, h('button', {class: 'btn line small', onclick: () => undoAsk(c, j)}, '還原'))));
  }
  const hinted = new Set((c.maybe_same || []).map((o) => o.id)), rest = (c.twins || []).filter((o) => !hinted.has(o.id));
  if (rest.length) {
    rows.push(h('div', {class: 'copy-row'}, icon('grid'), h('div', {}, h('b', {}, numText('同樣的卡還有 ' + rest.map((o) => 'Nº ' + o.no).join('、')))),
      h('div', {class: 'copy-act'}, h('button', {class: 'btn line small', onclick: () => mergeDrawer(c)}, '這是同一張'))));
  }
  return rows.length ? h('section', {class: 'copy-box', 'aria-label': '同一張卡'}, rows) : null;
}

function drawPreview(c) {
  S.detail = null;
  const m = c.merged, list = scansOf(c), pic = previewScan(c), est = estOf(c);
  const faces = pic ? (pic.faces || []) : [];
  // 剛打開這張卡（V.face 是 null）：先開確定的傷比較多的那一面；之後照卡主自己按的
  if (faces.length && !faces.includes(V.face)) V.face = V.face == null && m ? openFace(m, faces) : faces[0];
  const face = V.face || 'front', sel = V.scan ? list.find((s) => s.id === V.scan) : null;
  const perFace = m && !m.through_slab ? faceSure(m) : {front: 0, back: 0};
  const faceseg = faces.length > 1 ? h('div', {class: 'faceseg', role: 'group', 'aria-label': '看哪一面'},
    ['front', 'back'].map((f) => h('button', {class: face === f ? 'on' : '', 'aria-pressed': String(face === f),
      'aria-label': FACE[f] + (perFace[f] ? '：' + perFace[f] + ' 處確定的傷' : ''), onclick: () => { V.face = f; redrawCard(c); }},
    FACE[f], perFace[f] ? h('span', {class: 'num'}, String(perFace[f])) : null))) : null;
  const cardBox = h('div', {class: 'proofc'}, cardImg(faceSrcs(pic, face, true), c.name + ' ' + FACE[face]), c.psa ? slabLabel(c) : null, m ? marksLayer(c, face) : null);
  // 點卡片：挑離手指最近的那一處，浮出那一處的抽屜
  cardBox.addEventListener('click', (e) => {
    const r = cardBox.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * VB_W - 1, y = (e.clientY - r.top) / r.height * VB_H - 1;
    const s = m ? tapSite(c, face, x, y, r.width / VB_W) : null;
    if (s) markDrawer(c, saidSite(m, s) || s);
  });
  const worst = worstOf(c);
  const side = c.psa
    ? [h('span', {class: 'label'}, (c.psa.grader || 'PSA') + (c.psa.source === 'label' ? ' 標籤' : ' 實際')), h('span', {class: 'd-pred'}, String(c.psa.grade)),
      c.own ? h('p', {}, numText(c.own)) : null, c.vs && c.vs.k ? h('p', {class: c.vs.k}, VS_MARK[c.vs.k] + c.vs.t) : null]
    : [gstamp(c), est.from_text ? h('p', {class: 'n-scans'}, numText(est.from_text)) : est.n_scans > 1 ? h('p', {class: 'n-scans'}, numText(est.n_scans + ' 次掃描合起來')) : est.hi != null ? h('p', {class: 'n-scans'}, '只有 1 次掃描') : null,
      // 第 8 輪：看不出來時哪裡沒判（none_text，Q-002）；滿版卡程式還不會判的邊和角（unsupported_text，Q-011）：和掃描頁的章一樣寫在章下面
      c.best ? h('p', {class: 'n-scans'}, numText(trustOf(c.best))) : null,
      !c.best && est.hi == null && m && m.predicted && m.predicted.none_text ? h('p', {class: 'n-scans'}, numText(m.predicted.none_text)) : null,
      worst ? h('p', {class: 'worst'}, numText(worst)) : null, est.centring_text ? h('p', {class: 'n-scans'}, numText(est.centring_text)) : null, est.unsupported_text ? h('p', {class: 'n-scans'}, numText(est.unsupported_text)) : null];
  // 第 8 輪 Q-003：壓痕沒檢查（沒有掃光影片）的那一句，不靠「最低」那一行，章下面一定寫
  // 第 14 輪 L-4：章旁邊只放短的（unchecked_short），整句在「為什麼」的抽屜裡（whyDrawer）；舊的伺服器只有整句
  if (m && m.unchecked_text) side.push(h('p', {class: 'worst'}, numText(m.unchecked_short || m.unchecked_text)));
  // 第 13 輪 Q-029：幾次合起來的置中和分數用的那一次分級不一樣：章下面直接寫，不收起來
  const split = ((m || {}).centring || {}).split_text, two = ((m || {}).centring || {}).split;
  // 第 13b 輪：兩個讀數並排放在主分旁邊（伺服器的 split：分數用的那一次、幾次合起來的）
  if (two && two.used && two.combined) side.push(h('p', {class: 'n-scans'}, '置中最多幾分'), h('dl', {class: 'cen2'}, [['分數用的', two.used], ['合起來的', two.combined]].map(([t, x]) =>
    h('div', {}, h('dt', {}, t), h('dd', {}, h('b', {class: 'num'}, String(x.grade)), String(x.text).split(/[ 、；]/).map((w) => h('small', {}, numText(w))))))));
  if (split) side.push(h('p', {class: 'worst'}, numText(split)));
  // 第 10 輪 Q-019e：壓痕只查得到沒有圖案的地方（伺服器的 merged.dent_scope_text，照檢查得最多的那一次）：章下面一小行，不是原因。舊的伺服器沒有：不寫
  if (m && m.dent_scope_text) side.push(h('p', {class: 'n-scans scope'}, numText(m.dent_scope_text)));
  const hero = h('section', {class: 'd-hero pv'},
    // 背後的大字只給鑑定過的卡（就是實際分數）。沒鑑定的卡不畫：組別的名字（8）不是預估，卡主會讀成「變成 8 分」
    c.psa ? h('span', {class: 'ghost', 'aria-hidden': 'true'}, String(c.psa.grade)) : null,
    h('div', {class: 'd-stage'},
      h('div', {class: 'd-card' + (c.psa ? ' slabbed' : ''), role: 'button', tabindex: '0', 'aria-label': '卡片' + FACE[face] + '：點卡上的記號看那一處'}, cardBox, crops(cornerMarks(c, face))),
      h('div', {class: 'd-side'}, side, faceseg)));
  // 選了某一次：寫明現在看的是哪一次的照片，一個鈕回到整張卡
  const selBar = sel ? h('div', {class: 'selbar'}, h('span', {}, '照片是 ', h('b', {class: 'num'}, when(sel.created)), ' 那一次'),
    h('button', {class: 'btn small', onclick: () => { V.scan = null; setHashQuiet('#/card/' + c.id); drawPreview(c); }}, '看整張卡')) : null;
  const n = mergedCounts(m);
  const why0 = (c.why || []).filter((t) => !(c.psa && /隔著盒子估/.test(t)))[0];
  const toMarks = (grp) => (e) => { e.preventDefault(); V.focusGroup = grp; location.hash = '#/card/' + c.id + '/d/marks' + (V.scan ? '/' + V.scan : ''); };
  const count = (k, t, v, cls) => h('a', {class: 'cnt ' + cls, href: '#/card/' + c.id + '/d/marks', onclick: toMarks(k)}, h('b', {class: 'num'}, String(v)), h('small', {}, t));
  const same = S.line && S.line.c === c && S.line.scan === V.scan;   // 同一張卡換一面看：那一行是整張卡的，照舊放回來，不再問一次
  const mergeLine = same ? S.line.el : h('div', {class: 'merge-line', hidden: true});
  S.line = {c, scan: V.scan, el: mergeLine};
  const step = primaryStep(c);
  // 收起來的（只有一次看到、別次看清楚卻沒有；之前或之後都算）：不是第五格，數字下面一行小字，點了到細節那一段
  // 字包在一個 span 裡：numText 切出來的幾段如果直接放進 flex，每一段會變成一欄（375 寬「另有／8／處…」斷成三欄）
  const kinds = m ? foldLine(siteGroups(m).fold) : null;
  const folded = m && !m.through_slab && n.fold ? h('a', {class: 'cnt-fold', href: '#/card/' + c.id + '/d/marks', onclick: toMarks('fold')},
    h('span', {}, numText(kinds ? '另有 ' + n.fold + ' 處先收起來：' + kinds : '另有 ' + n.fold + ' 處' + FOLD_WORD + '，先收起來')), icon('chev', 'dim')) : null;
  // 印刷瑕疵（第 7c 輪）：也不是第五格，和收起來的同一種小字，點了到細節那一段。舊的伺服器沒有：n.print 是 0
  const printed = m && !m.through_slab && n.print ? h('a', {class: 'cnt-fold cnt-print', href: '#/card/' + c.id + '/d/marks', onclick: toMarks('print')},
    h('span', {}, glyph('print'), numText('另有 ' + n.print + ' 處' + PRINT_WORD + '，不算傷')), icon('chev', 'dim')) : null;
  const hint = hintBox(c, m, step);
  put(app, h('div', {class: 'c-page report cardp pv-page'},
    dBar('#/', c.name, [cardLabel(c), scanCount(c)].filter(Boolean).join(' · ')),
    noBar(c),
    hero, selBar,
    h('div', {class: 'pv-body'},
      copyBox(c),
      conflictLine(c),
      why0 ? h('button', {class: 'pv-why', onclick: () => whyDrawer(c)}, h('span', {}, numText(why0)), icon('chev', 'dim')) : null,
      mergeLine,
      m ? h('nav', {class: 'counts', 'aria-label': '幾處，點了看清單'},
        m.through_slab ? h('a', {class: 'cnt c-ref', href: '#/card/' + c.id + '/d/marks', onclick: toMarks('ref')}, h('small', {}, '隔著盒子看到的記號：只供參考，不算傷'), icon('chev', 'dim'))
          : [count('sure', '確定', n.sure, 'c-sure'), count('maybe', '疑似', n.maybe, 'c-maybe'), count('stain', '污漬', n.stain, 'c-stain'), count('unseen', '沒檢查', n.unseen, 'c-unseen')]) : null,
      printed, folded, hint,
      step,
      blackBlock(c),
      h('a', {class: 'btn line wide go-detail', href: '#/card/' + c.id + '/d/marks' + (V.scan ? '/' + V.scan : '')},
        h('span', {}, h('b', {}, '看細節'), h('small', {}, '傷痕・置中・照片・紀錄')), icon('chev')),
      identityBox(c))));
  if (!same) fillMergeLine(c, mergeLine);
}

// 第 10 輪 N-001：這張卡是哪一張（伺服器的 card.identity）：正式卡名、系列、編號、稀有度、年份、怎麼確認的；本程式自己加的註記寫明是自己的、附來源。
// 資料庫找不到的（confirmed_by 是 null）：卡名和編號是照片上讀到的，不叫「正式卡名」。你自己填了卡名（name_by user）：上面的卡名是你的，這裡的資料庫結果只是參考。
// 舊的伺服器、還沒重算過的卡沒有 identity：不畫
const ID_HOW = {picture: '照片和官方圖對得上', 'number+name': '資料庫用編號和卡名找到的，資料庫沒有這張的官方圖可以比', owner: '你自己填的'};
// 修復輪 R3-5：版本不知道的不一定是資料庫找不到（伺服器的 identity.unknown_why）：照片對得上、只是編號沒讀到；這次沒有連上資料庫查
// 第 12 輪 R12-4：unread＝照片上的卡名或編號沒讀到（沒有拿去查）；null＝查了、找不到：伺服器只查英文的 TCGdex（reference.TCGDEX），講明日文和其他語言的卡不在裡面，讀錯也會查不到
// 第 15 輪 P-1：資料庫沒有圖，可是另一個網站有，而且拿來和照片比過（掃描摘要的 pic_compared）
const ID_HOW_PIC = '資料庫用編號和卡名找到的。資料庫沒有這張的官方圖，另一個網站的有，和照片對得上：只拿來看正面的置中，沒有拿來確認版本';
const ID_UNKNOWN = {picture: '照片和官方圖對得上，可是卡上的編號沒讀到（或讀到的對不上），是哪一次印刷不知道', offline: '這次沒有連上資料庫查，版本不知道',
  unread: '照片上的卡名或編號沒讀到，所以沒有拿去資料庫查，版本不知道',
  // 第 13 輪 R13-3：日文寶可夢、海賊王的卡
  kind: '卡名和編號是從卡面讀的，但看不出是哪一種卡，所以沒有拿去查，版本沒有核對',
  game: '卡名和編號是從卡面讀的。沒有用資料庫核對版本（官方圖只拿來量置中）'};
const GAME_WORD = {'pokemon-en': '英文寶可夢', 'pokemon-ja': '日文寶可夢', onepiece: '海賊王（One Piece）', ja: '日文的卡，看不出是哪一種'};
// 第 13b 輪 Q-036：看不出是哪一種卡：不當成英文寶可夢
const GAME_NONE = '看不出是哪一種卡';
const ID_NOT_FOUND = '資料庫找不到這張，版本不知道。本程式只查英文的卡片資料庫（TCGdex）：日文或其他語言的卡不在裡面，查不到；照片上的卡名或編號讀錯一個字，也會查不到';
const hostOf = (u) => String(u).replace(/^https:\/\//, '').split('/')[0].replace(/^www\./, '');
const linkOf = (u, t) => (/^https:\/\/[^\s]+$/.test(u || '') ? h('a', {href: u, target: '_blank', rel: 'noopener noreferrer'}, t || hostOf(u)) : null);   // 只連 https
function identityBox(c) {
  const id = c.identity;
  if (!id || typeof id !== 'object') return null;
  const db = id.confirmed_by === 'picture' || id.confirmed_by === 'number+name', own = id.confirmed_by === 'owner', mine = c.name_by === 'user';
  const row = (k, v) => (v == null || v === '' ? null : [h('dt', {}, k), h('dd', {}, numText(String(v)))]);
  // 第 13b 輪 Q-036：整張卡是哪一種由伺服器決定（card_read：可信度高的那一次），不拿最近一次的。舊的伺服器沒有：照舊
  const game = 'card_read' in c ? c.card_read || {} : (c.scan_list || []).filter((s) => s.game).sort((a, b) => a.created.localeCompare(b.created)).pop() || {};         // 掃描摘要的 game、mark。舊的伺服器沒有：不寫
  const srcs = (id.note_sources || []).map((u) => linkOf(u)).filter(Boolean);
  return h('section', {class: 'idbox'}, h('h3', {class: 'msec-h'}, '這張卡是哪一張', mine && db ? h('small', {}, '資料庫找到的，給你參考') : null),
    h('dl', {class: 'kv'},
      game.game && game.game !== 'pokemon-en' ? row('哪一種卡', GAME_WORD[game.game]) : game.unknown === true ? row('哪一種卡', GAME_NONE) : null,
      row(db ? '正式卡名' : own ? '你填的卡名' : id.unknown_why === 'picture' ? '卡名' : '照片上讀到的卡名', id.name),
      mine && db && id.name !== c.name ? row('你填的卡名', c.name) : null,
      row('系列', id.set_name ? id.set_name + (id.set_code ? '（' + id.set_code + '）' : '') : null),
      row(db ? '編號' : own && c.sub_by === 'user' ? '你填的編號' : '照片上讀到的編號', id.number),
      game.mark ? row('卡面上的標記', game.mark) : null,
      row('稀有度', id.rarity), row('年份', id.year == null ? null : id.year + (id.year_by === 'note' ? '（本程式自己加的註記，資料庫裡沒有）' : '')),   // 修復輪 R3-3
      row('怎麼確認的', id.confirmed_by === 'number+name' && (c.scan_list || []).some((s) => s.pic_compared) ? ID_HOW_PIC : ID_HOW[id.confirmed_by] || ID_UNKNOWN[id.unknown_why] || ID_NOT_FOUND)),
    id.note ? h('p', {class: 'note'}, '本程式自己加的註記（資料庫裡沒有）：', numText(id.note),
      srcs.length ? ['。來源：', srcs.flatMap((a, i) => (i ? ['、', a] : [a]))] : null) : null,
    db && linkOf(id.source_url) ? h('p', {class: 'note'}, '卡片資料是從公開的卡片資料庫查的：', linkOf(id.source_url, '打開資料庫的這一筆')) : null);
}

function conflictLine(c) {
  // 第 13b 輪 Q-036：幾次掃描讀到的卡種或編號不一樣（伺服器的 card_read.conflict，第一個是現在用的那一次）。只有你選過是哪一種讀法（answered）才不再問：改卡名不算
  const cf = (c.card_read || {}).conflict;
  return cf && cf.text && !cf.answered ? h('div', {class: 'pv-hint pv-conflict'}, h('p', {}, numText(cf.text)),
    h('a', {class: 'btn small line', href: '#/card/' + c.id + '/d/log'}, icon('pen'), '核對')) : null;
}
// 紀錄那一頁：同一句，每一種讀法一個按鈕（卡名、編號、哪一種卡一起換；伺服器的 choices，舊的伺服器沒有就只有那一句）。核對過的也留著，選錯了可以再換
function readPick(c, after) {
  const cf = (c.card_read || {}).conflict;
  if (!cf || !cf.text) return null;
  return h('div', {class: 'read-pick'}, h('p', {class: 'note'}, numText(cf.answered ? '幾次掃描讀到的卡不一樣，你核對過了。選錯了可以再換：' : cf.text)),
    (cf.choices || []).map((x) => h('button', {class: 'btn line small', disabled: !!cf.answered && x.scan === cf.used, onclick: async () => {
      const n = await cardPost(c, {read: x.scan}, '改好了');
      if (n) after(n);
    }}, h('span', {}, '是這張：', numText(x.text)))));
}
function hintBox(c, m, step) {
  // 只有一次掃描、記號很多（伺服器的 merged.hint）：一句話＋再掃一次（app 裡打開相機，瀏覽器到上傳頁）。主要按鈕已經是再掃一次：不放第二個
  if (!m || !m.hint) return null;
  return h('div', {class: 'pv-hint'}, h('p', {}, m.hint),
    step && step.getAttribute('data-scan') ? null : h('a', {class: 'btn small line', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), '再掃一次'));
}

// 第 11 輪 P-301：第二段黑標檢查（伺服器的 merged.blacklabel）。只有第一段剛好 10、沒有確定或疑似的傷才會跑（ran true）：
// 第一屏四格和下一步下面自己一塊（修復輪 R3-2：不把第一段的四格和下一步擠到第一屏外面），每一家一行：狀態的字、決定狀態的理由；要求和量到的、沒檢查的收起來。
// 「不是預測」那一句放在標題下面、每一家前面（修復輪 R3-1：375 寬的手機不捲也看得到，不會先看到兩行像過關的字）。
// 三種狀態的字照伺服器的，顏色：不夠格＝傷的紅框、還不能判＝污漬的黃框、找不到擋住的理由＝墨色的字、沒有框（不像章，不是判定）。不用綠色、不打勾
const BL_ST = {out: 'st-out', unsure: 'st-unsure', open: 'st-open'};
function blackBlock(c) {
  const bl = (c.merged || {}).blacklabel;
  if (!bl || bl.ran !== true || !Array.isArray(bl.companies) || !bl.companies.length) return null;   // 沒跑、舊的伺服器：第一屏什麼都不放
  const row = (co) => {
    const rs = co.reasons || [], top = rs.filter((x) => !x.state || x.state === co.state), rest = rs.filter((x) => x.state && x.state !== co.state);
    const basis = co.basis || [], unchecked = co.unchecked || [], n = basis.length + unchecked.length + rest.length;
    // 修復輪 R3-3：沒檢查的另外數，不和要求、量到的混成一個數字
    const counts = [unchecked.length ? '沒檢查的 ' + unchecked.length + ' 條' : null, basis.length ? '要求和量到的 ' + basis.length + ' 條' : null,
      rest.length ? '另外 ' + rest.length + ' 條' : null].filter(Boolean).join('・');
    return h('div', {class: 'bl-row ' + (BL_ST[co.state] || 'st-open'), 'data-k': co.key},
      h('p', {class: 'bl-head'}, h('b', {}, co.name || co.key), h('span', {class: 'bl-st'}, co.state_text || '')),
      top.length ? h('ul', {class: 'bl-why'}, top.map((x) => h('li', {}, numText(x.text)))) : null,
      n ? h('details', {class: 'fold bl-fold'}, h('summary', {}, h('span', {}, numText(counts)), icon('down')),
        rest.length ? [h('p', {class: 'label'}, '另外'), h('ul', {class: 'notes'}, rest.map((x) => h('li', {}, numText(x.text))))] : null,
        basis.length ? [h('p', {class: 'label'}, '要求和量到的'), h('ul', {class: 'notes'}, basis.map((t) => h('li', {}, numText(t))))] : null,
        unchecked.length ? [h('p', {class: 'label'}, '本程式沒檢查、確認不了的'), h('ul', {class: 'notes'}, unchecked.map((t) => h('li', {}, numText(t))))] : null) : null);
  };
  return h('section', {class: 'blk', 'aria-label': '黑標檢查'},
    h('h3', {class: 'blk-h'}, '黑標檢查', h('small', {}, '第二段')),
    bl.note ? h('p', {class: 'blk-note'}, numText(bl.note)) : null,
    bl.companies.map(row));
}
// 黑標檢查沒有跑（ran false）：細節「傷痕」最上面一行小字（伺服器的 gate_text）。舊的伺服器沒有：不寫
const gateLine = (m) => (m && m.blacklabel && m.blacklabel.ran === false && m.blacklabel.gate_text ? h('p', {class: 'note bl-gate'}, numText(m.blacklabel.gate_text)) : null);
// 整張卡合起來的置中（伺服器的 merged.centring，每一面一句）：細節「置中」最上面。舊的伺服器沒有：不畫
function cardCentring(c) {
  const ce = (c.merged || {}).centring;
  if (!ce || typeof ce !== 'object') return null;
  // 第 14 輪：沒有整面量到的那一面（why）有每個方向自己的讀數時，一個方向一塊，不寫成一長句
  const open = ['front', 'back'].filter((f) => ce[f] && ce[f].why && ce[f].axes && ['lr', 'tb'].some((ax) => (ce[f].axes[ax] || {}).use !== 'cap'));
  const some = (f) => ['lr', 'tb'].some((ax) => (ce[f].axes[ax] || {}).use !== 'none');   // 至少一個方向有讀數，才說「讀數在下面」
  const one = (f) => open.includes(f) && !['lr', 'tb'].some((ax) => (ce[f].axes[ax] || {}).n > 1);   // 只有一次掃描：讀數就在下面那一次，不畫兩遍
  const lines = ['front', 'back'].map((f) => (one(f) ? h('li', {}, numText(FACE[f] + '只有 1 次掃描：置中還沒有確定，' + (some(f) ? '兩個方向的讀數在下面' : '原因在下面'))) : ce[f] && ce[f].text && !open.includes(f) ? h('li', {}, numText(ce[f].text)) : null)).filter(Boolean);
  // 第 13 輪 Q-029：分數用的是哪一次、量到多少；和合起來的分級不一樣時再一句。舊的伺服器沒有：不寫
  if (lines.length) for (const t of [ce.psa_text, ce.split_text]) if (t) lines.push(h('li', {}, numText(t)));
  return lines.length || open.length ? h('section', {class: 'msec cc-card'}, h('h3', {class: 'msec-h'}, '整張卡合起來'), lines.length ? h('ul', {class: 'notes'}, lines) : null,
    open.filter((f) => !one(f)).map((f) => h('div', {class: 'cface'}, h('h3', {class: 'label'}, h('b', {}, FACE[f])), axisRows(ce[f].axes)))) : null;
}

async function fillMergeLine(c, host) {
  // 這一次自己看和整張卡合起來不一樣時（合約 G 的 card_merge），章下面寫一句為什麼。沒選哪一次時看最近一次
  const sid = V.scan || (doneOf(c).slice(-1)[0] || {}).id;
  if (!sid || !c.merged) return;
  const was = RES[sid];
  let st;
  try { st = await api('/api/scan/' + sid); } catch (e) { return; }
  if (!st.result || !document.body.contains(host)) return;
  if (RES[sid] === was) RES[sid] = st.result;                     // 等的時候你標了記號：那一份比較新，照它寫（第 20 輪 Q-050）
  const cm = (RES[sid] || st.result).card_merge;
  if (!cm || !cm.text || (!cm.differs && !V.scan)) return;
  const s = scansOf(c).find((x) => x.id === sid);
  // 字很長（每一處都列）：先露三行，點一下看全部
  const p = h('p', {class: 'clamp', role: 'button', tabindex: '0', 'aria-expanded': 'false'}, h('b', {}, V.scan ? '這一次（' + when(s && s.created) + '）' : '最近一次（' + when(s && s.created) + '）'), numText(cm.text));
  const more = h('small', {class: 'more', 'aria-hidden': 'true'}, '展開全部 ▾');
  const flip = () => { const shut = p.classList.toggle('clamp'); p.setAttribute('aria-expanded', String(!shut)); more.textContent = shut ? '展開全部 ▾' : '收起 ▴'; };
  p.addEventListener('click', flip);
  more.addEventListener('click', flip);
  put(host, p, more);
  more.hidden = true;                                             // 字沒有超過四行就不用「展開」
  setTimeout(() => { more.hidden = !(p.scrollHeight > p.clientHeight + 2); }, 0);
  host.classList.toggle('differs', !!cm.differs);
  host.hidden = false;
}

// ---------------------------------------------------------------- 抽屜：一處（點卡上的記號、細節頁的一行）
function closeUp(sid, s) {
  // 一次掃描在這一處的樣子：30 px/mm 原圖切 10 mm 見方（只露卡片附近），中間的框是這一處
  const span = 10, x0 = clamp(s.x_mm - span / 2, -1, W_MM + 1 - span), y0 = clamp(s.y_mm - span / 2, -1, H_MM + 1 - span);
  return h('span', {class: 'cu-img', style: bgOf(origUrl(sid, s.face)) + ';background-size:' + (VB_W / span * 100).toFixed(1) + '% auto;' +
    'background-position:' + ((x0 + 1) / (VB_W - span) * 100).toFixed(2) + '% ' + ((y0 + 1) / (VB_H - span) * 100).toFixed(2) + '%'},
  h('i', {style: 'left:' + ((s.x_mm - x0) / span * 100).toFixed(1) + '%;top:' + ((s.y_mm - y0) / span * 100).toFixed(1) + '%'}));
}
function matchCand(r, s) {
  // 整張卡的一處 → 這一次掃描裡同一個地方的候選（同一面、同一區，2.5 mm 以內最近的那一個）
  const list = (((r || {}).faces || {})[s.face] || {}).candidates || [];
  const d = (c) => Math.hypot(c.x_mm - s.x_mm, c.y_mm - s.y_mm);
  const same = list.filter((c) => (s.zone === 'corner' && c.zone === 'corner' ? c.where === s.where : c.zone === s.zone) && d(c) <= 2.5).sort((a, b) => d(a) - d(b));
  return same[0] || list.filter((c) => d(c) <= 1.2).sort((a, b) => d(a) - d(b))[0] || null;
}
async function resultOf(sid, signal) {
  // 每次都問：別的手機標了記號，這次計算的記號（seconds）不會變。沒變只回 304，給同一份
  const was = RES[sid], at = resultOf.n = (resultOf.n || 0) + 1, reads = resultOf.reads = resultOf.reads || new WeakMap();   // reads：讀來的每一份是第幾次問的（你標記以後伺服器回的那一份不在裡面）
  const st = await api('/api/scan/' + sid, undefined, signal);
  if (st.state === 'lost') throw Object.assign({lost: true}, st);   // 第 8 輪 Q-013：重新計算被中斷，舊的結果不完整：當成讀不到（不畫舊的章），給重新計算的鈕
  if (!st.result) return null;
  // 第 20 輪 Q-050：等的時候你標了記號、或比較晚問的先回來了：手上那一份比較新，留著它，畫面也畫它（以前只留著，畫的還是舊的）
  if (RES[sid] === was || reads.get(RES[sid]) < at) { RES[sid] = st.result; reads.set(st.result, at); }
  return RES[sid] || st.result;
}
// 標了、按了角以後伺服器回的結果沒有 card_merge（只有 GET /api/scan 才有）：沿用原本的；原本沒讀過的不存（要用時再讀一次，才有 card_merge）。
// 第 8 輪 Q-005：現在的伺服器標記的回應帶回新的 card_merge（不在卡片裡、或合不起來時是 null）：照它，不沿用舊的
// 第 7f 輪：以前直接換掉，換到照片、傷痕分頁時第一屏只剩這一次的章（整張卡的章和「這一次單獨看」那一行不見了），要重新整理才回來
const keepRes = (sid, nr) => { const o = RES[sid]; if (o && o.card_merge && !('card_merge' in nr)) RES[sid] = Object.assign({}, nr, {card_merge: o.card_merge}); else if (o) RES[sid] = nr; };
const labelRes = (j) => ('card_merge' in j ? Object.assign({}, j.result, {card_merge: j.card_merge}) : j.result);   // 舊的伺服器沒有這一欄：照舊
// 第 8 輪審查 R2-1：標記的回應帶了整張卡新的讀數（card_merge.card_estimate）：整張卡的章馬上用它，不等再讀一次卡片（讀不到也不會留著舊的數字）
const freshCard = (j) => { const cm = j && j.card_merge, d = S.detail;
  if (d && cm && cm.card_estimate && cm.card_id === d.card.id) d.card = Object.assign({}, d.card, {estimate: Object.assign({}, d.card.estimate, cm.card_estimate)});
  return j; };
// 整張卡的一處在某一次掃描裡是哪幾個候選：伺服器給了 site.ids 就照它（第 7c 輪），舊的伺服器用位置找最近的那一個
function siteCands(r, s, sid) {
  const ids = (s.ids || {})[sid];
  if (ids && ids.length) return ids.map((id) => cand(r || {}, s.face, id)).filter(Boolean);
  const cd = matchCand(r, s);
  return cd ? [cd] : [];
}
// repair4：是傷／不是要標在哪幾個 id：伺服器給了 site.label_ids 就照它（含掃光沒列出來的記號：那些不是候選、沒有圖，siteCands 找不到），舊的伺服器照 siteCands
function siteLabelIds(r, s, sid) {
  if (s.label_ids) return (s.label_ids[sid] || []).slice();
  return siteCands(r, s, sid).map((cd) => cd.id);
}
// 伺服器說這一處每一次都沒有可以標的 id：不放是傷／不是（按了也標不上），改寫這一句
const NO_LABEL_TEXT = '這一處在每一次掃描裡都沒有記號的編號可以存你的答案，所以這裡不能按是傷或不是';
const canAnswer = (s) => !s.label_ids || (s.seen_in || []).some((sid) => (s.label_ids[sid] || []).length > 0);
// 蓋掉別的答案、按了那一處就從清單拿掉的兩種（伺服器 scan.OVERRIDES）：再按一次取消前要重讀卡片
const OVER_WORD = {not: '不是', faint: '看不出來'};
async function labelSite(c, s, value) {
  // 是傷／不是／印刷瑕疵：標在每一次看到這一處的掃描上（只標一次的話，別次還是會看到），再按一次同一個 = 取消
  const inSheet = !drawer.hidden;                                 // 從抽屜按的：標完留在抽屜（換成新的狀態）；從清單按的：留在清單
  try {
    // 第 9 輪審查 R2-2：取消「不是」用的是頁面讀過的卡片和結果；別的視窗、別的手機後來改過的話會清錯：先重讀，id 照伺服器現在的 not_sites
    // 第 10 輪 K-001：取消「看不出來」一樣，id 照伺服器現在的 faint_sites
    const over = OVER_WORD[value];
    if (over && s.status === value && s.key && ((c.merged || {})[value + '_sites'])) {   // 舊的伺服器沒有 not_sites：照舊
      for (const sid of s.seen_in || []) delete RES[sid];
      const fresh = await api('/api/card/' + c.id);
      const now = notSites(fresh.merged, value).find((x) => x.key === s.key);
      if (!now) { toast('這一處現在沒有標「' + over + '」了'); await reloadCard(c.id); hideDrawer(); return; }
      s = now; c = fresh;
    }
    const hits = [];
    for (const sid of s.seen_in || []) { const r = await resultOf(sid); for (const id of siteLabelIds(r, s, sid)) hits.push([sid, id]); }
    if (!hits.length) { toast('掃描裡找不到這一處的記號，沒有標'); return; }
    const all = hits.every(([sid, id]) => labelsOf(RES[sid], s.face)[id] === value);
    const took = all && value === 'damage' && hits.some(([sid, id]) => (cand(RES[sid], s.face, id) || {}).reported);   // 你補報的，取消「是傷」就是收回
    for (const [sid, id] of hits) {
      const j = await api('/api/scan/' + sid + '/label', {face: s.face, id, value: all ? null : value});
      if (j && j.result) keepRes(sid, labelRes(j));
    }
    const n = new Set(hits.map(([sid]) => sid)).size, where = n > 1 ? '（' + n + ' 次掃描都標了）' : '';
    toast(took ? '收回了你補報的' : all ? '取消了' : '記下了：' + (LAB_WORD[value] || value) + where);
    const nc = await reloadCard(c.id);
    if (!nc || !inSheet) return;
    // 第 9 輪 P-1：抽屜接著開的那一處照剛標的 id 找（同一個 key、同一個位置在「不是」之後可能是另一處：看過沒有的那一列、旁邊的污漬）
    const m2 = nc.merged || {}, done = new Set(hits.map(([sid, id]) => sid + '|' + id));
    const near = (x) => Math.hypot(x.x_mm - s.x_mm, x.y_mm - s.y_mm);
    const mine = (x) => Object.entries(x.label_ids || x.ids || {}).filter(([sid, ids]) => (ids || []).some((id) => done.has(sid + '|' + id))).length;
    const pick = (list) => list.filter(mine).sort((a, b) => mine(b) - mine(a) || near(a) - near(b))[0];
    if (over && !all) {
      // 按了「不是」：伺服器的 not_sites 有這一處就開它（狀態、取消的 id 都照伺服器）；舊的伺服器沒有：抽屜留著原來那一處（不是亮著、寫再按一次取消）
      // 按了「看不出來」：一樣，照 faint_sites
      markDrawer(nc, (m2[value + '_sites'] && pick(notSites(m2, value))) || Object.assign({}, s, {status: value, fold: null, fold_text: null}));
      return;
    }
    const again = pick((m2.sites || []).filter((x) => x.face === s.face))
      || (m2.sites || []).filter((x) => x.face === s.face && x.zone === s.zone && near(x) <= 2.5).sort((a, b) => near(a) - near(b))[0];   // 舊的伺服器沒有 id：照位置
    if (again) markDrawer(nc, again);
    else hideDrawer();
  } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); }
}
function sharpest(s, rs) {
  // 「在照片上換光看這一處」要去哪一次：看到它的那幾次裡解析度最高的（seen），和看過這裡卻沒看到、解析度又比它高的那一次（best）。
  // 第 7 輪審查：只在看到的裡面挑，卻寫「解析度最高」，把人送到最糊的那一次（22 px/mm），比它清楚的那次（40 px/mm）其實沒看到
  const ppm = (sid) => ((((rs[sid] || {}).faces || {})[s.face] || {}).px_per_mm) || 0;
  const by = (ids) => ids.filter((sid) => ppm(sid) > 0).map((sid) => [sid, ppm(sid)]).sort((a, b) => b[1] - a[1])[0] || null;
  const seen = by((s.seen_in || []).filter((sid) => rs[sid] && matchCand(rs[sid], s)));
  const best = by(s.not_seen_in || []);
  return {seen, best: best && seen && best[1] > seen[1] + 0.5 ? best : null};
}
async function askDrawer(c, s, sids) {
  // 整張卡的一個角，程式每一次都判不了（或你已經判過）：最清楚那一次的放大圖、看什麼、為什麼判不了、有白邊（是傷）／沒有
  const f = s.face, k = s.where, host = h('div', {class: 'ask-host'}, h('p', {class: 'note'}, '讀取放大圖…'));
  openDrawer('mark', h('div', {class: 'mk-head'}, h('span', {class: 'badge b-unk'}, glyph('unk')),
    h('div', {}, h('h2', {}, numText(siteWhere(s))), h('p', {class: 'mk-what'}, '程式在這個角判不了，你看放大圖自己判'))), host);
  const rs = await Promise.all(sids.map((sid) => resultOf(sid).catch(() => null)));
  if (!document.body.contains(host)) return;
  const asks = sids.map((sid, i) => [sid, askOf(rs[i], f, k), rs[i]]).filter((x) => x[1]);
  if (!asks.length) { put(host, h('p', {class: 'note'}, '這幾次掃描的結果讀不到，等一下再打開一次')); return; }
  const ppm = (r) => (((r.faces || {})[f] || {}).px_per_mm) || 0;
  const [sid, a, r] = asks.slice().sort((x, y) => ppm(y[2]) - ppm(x[2]))[0];
  const cur = asks.every((x) => x[1].value === a.value) ? a.value : null;
  const sc = scansOf(c).find((x) => x.id === sid);
  // 被反光擋住、那一次有掃光影片的：到那一次的照片，直接打開這個角的影片畫面（第 7d 輪審查）
  const gl = asks.filter((x) => askGlare(x[2], f, x[1])).sort((x, y) => ppm(y[2]) - ppm(x[2]))[0];
  const video = gl ? h('a', {class: 'btn line wide', href: '#/card/' + c.id + '/d/photo/' + gl[0], onclick: () => { V.openCorner = {face: f, where: k}; hideDrawer(); }},
    icon('target'), '在影片畫面裡看這個角') : null;
  put(host, askBody(cornerUrl(sid, f, k), a.text, cur, video),
    h('p', {class: 'note'}, '圖是 ' + when(sc && sc.created) + ' 那一次（' + Math.round(ppm(r)) + ' px/mm，最清楚的一次）' + (asks.length > 1 ? '；按了會標在程式判不了的 ' + asks.length + ' 次掃描上' : '')),
    askRow(cur, (v) => askSite(c, s, asks.map((x) => x[0]), cur, v)));
}
async function askSite(c, s, sids, cur, v) {
  // 標在每一次程式判不了的掃描上；再按一次亮著的 = 取消。伺服器不收就照它的原因說。標完卡片重算，抽屜換成這個角現在的樣子
  const val = cur === v ? null : v;
  try {
    for (const sid of sids) {
      const j = await api('/api/scan/' + sid + '/label', {face: s.face, id: 'corner:' + s.where, value: val});
      if (j && j.result) keepRes(sid, labelRes(j));
    }
    toast(val ? '記下了：' + ASK_WORD[val] + (sids.length > 1 ? '（' + sids.length + ' 次掃描都標了）' : '') : '取消了');
  } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); }
  const nc = await reloadCard(c.id);
  if (!nc || drawer.hidden) return;
  const again = ((nc.merged || {}).sites || []).find((x) => x.face === s.face && x.zone === 'corner' && x.where === s.where && askScans(nc, x).length);
  if (again) markDrawer(nc, again); else hideDrawer();
}
function markDrawer(c, s) {
  const asks = askScans(c, s);
  if (asks.length) { askDrawer(c, s, asks); return; }
  const m = c.merged || {}, st = siteStatus(c, s), no = siteNumbers(c)[s.key];
  const used = scansOf(c).filter((x) => (m.scans_used || []).includes(x.id) && (x.faces || []).includes(s.face));
  const say = (x) => (OVER_WORD[s.status] ? ((s.seen_in || []).includes(x.id) ? ['seen', '你標了「' + OVER_WORD[s.status] + '」'] : ['unseen', '沒有標「' + OVER_WORD[s.status] + '」'])   // 第 9 輪審查 R1-1：不說別次「沒看清楚」
    : s.status === 'shade' ? ((s.seen_in || []).includes(x.id) ? ['unseen', '壓痕沒有檢查'] : (s.not_seen_in || []).includes(x.id) ? ['clean', '沒有看到這種影子'] : ['unseen', '沒有檢查到'])
    : (s.said_not_in || []).includes(x.id) ? ['clean', '你按了「不是」']
    : (s.seen_in || []).includes(x.id) ? ['seen', '看到了'] : (s.not_seen_in || []).includes(x.id) ? ['clean', '看過，沒有']
    : ['unseen', m.through_slab ? '隔著盒子' : '這次沒看清楚']);
  const labHost = h('div', {class: 'mk-lab'});
  // not：你剛按了「不是」的那一處（伺服器把它拿掉了，labelSite 用原來的那一處帶 status not 打開）：照樣有按鈕，才取消得掉
  const canLabel = !m.through_slab && ['decisive', 'suspect', 'stain', 'print', 'not', 'faint'].includes(s.status) && (s.seen_in || []).length;
  const noIds = canLabel && !canAnswer(s);                       // repair4：伺服器說每一次都沒有可以標的 id：不放按鈕，寫原因（NO_LABEL_TEXT）
  // 第三個選擇（印刷瑕疵）：伺服器認得才放（merged.counts 有 print），角和壓痕不放（printable）；已經是印刷瑕疵的一定放，才取消得掉
  const canPrint = ('print' in (m.counts || {}) && printable(s)) || s.status === 'print';
  // 第 10 輪 K-001：「看不出來」伺服器認得才放（merged.faint_sites 在）；已經是看不出來的一定放
  const canFaint = Array.isArray(m.faint_sites) || s.status === 'faint';
  const btns = (cur) => pickRow(cur, (v) => labelSite(c, s, v), canPrint || cur === 'print', canFaint || cur === 'faint');
  const help = [canFaint ? h('p', {class: 'note pick-help'}, icon('eyeoff'), s.sure_alone === true || s.sure === true ? FAINT_HELP_SURE : FAINT_HELP) : null, canPrint ? h('p', {class: 'note pick-help'}, glyph('print'), PRINT_HELP) : null];
  const deeper = h('div', {class: 'mk-go'});
  openDrawer('mark',
    h('div', {class: 'mk-head'},
      no ? h('span', {class: 'badge b-' + STATUS_GLY[st]}, h('i', {}, no)) : h('span', {class: 'badge b-' + STATUS_GLY[st]}, glyph(STATUS_GLY[st])),
      h('div', {}, h('h2', {}, numText(siteWhere(s))), h('p', {class: 'mk-what'}, numText(siteWhat(c, s))))),
    h('p', {class: 'mk-status k-' + st}, tagChip(STATUS_GLY[st], m.through_slab && st === 'unseen' ? '隔著盒子' : STATUS_WORD[st]), h('span', {}, numText(seenLine(c, s)))),
    // 收起來的：上面那一句（seenLine）已經是伺服器的原因；不再放污漬／疑似那一句（兩句講相反的事）
    s.text && !s.fold && !['unseen', 'clean', 'excluded'].includes(s.status) && (s.status !== 'not' || s.counted) ? h('p', {class: 'mk-text'}, numText(s.text + (s.faint_kept === true ? '。' + FAINT_UNDO : ''))) : null,   // 照樣算的「不是」：伺服器那一句講為什麼
    s.score != null && !s.reported && ['decisive', 'suspect'].includes(s.status) ? h('p', {class: 'mk-score'}, '最高分數 ', h('b', {class: 'num'}, fix(s.score, 1)), '（3 以上算明顯）') : null,
    used.length ? h('div', {class: 'mk-scans' + (st === 'print' ? ' is-print' : '')}, h('h3', {class: 'label'}, '每一次掃描在這裡看到的'),
      h('div', {class: 'mk-row'}, used.map((x) => {
        const [k, t] = say(x);
        return h('figure', {class: 'k-' + k}, closeUp(x.id, s), h('figcaption', {}, h('b', {class: 'num'}, when(x.created)), h('small', {}, t)));
      }))) : null,
    canLabel && !noIds ? [h('p', {class: 'note'}, '你看得出來就直接說：是傷就算進分數；不是（例如反光、灰塵、卡上圖案本來就有的字和線）就不算' +
      (canFaint ? '；看過了、肉眼看不出來就按「看不出來」' : '') + (canPrint ? '；印刷瑕疵是出廠就有的，另外記、不算傷' : '') + '。標在每一次看到它的掃描上。'), labHost] : noIds ? h('p', {class: 'note'}, NO_LABEL_TEXT) : null,
    deeper);
  if (canLabel && !noIds) {
    put(labHost, btns(['print', 'not', 'faint'].includes(s.status) ? s.status : null), help);
    // 現在標了什麼：每一次都標了一樣的才算
    const ids = s.seen_in.concat(s.not_seen_in || []);
    Promise.all(ids.map((sid) => resultOf(sid).catch(() => null))).then((all) => {
      const byId = {}; ids.forEach((sid, i) => { byId[sid] = all[i]; });
      const labs = s.seen_in.flatMap((sid) => { const ls = siteLabelIds(byId[sid], s, sid); return ls.length ? ls.map((id) => labelsOf(byId[sid] || {}, s.face)[id] || null) : s.label_ids ? [] : [null]; });
      const cur = labs.length && labs.every((x) => x && x === labs[0]) ? labs[0] : null;
      // 你按了「看不出來」、伺服器那一句已經寫了怎麼取消（faint_sites 的 text）：不再重複一句
      const said = cur === 'faint' && (s.status === 'faint' || s.faint_kept === true) && s.text;   // 第 12 輪：照樣算的那一處，伺服器那一句（text）已經講了
      if (document.body.contains(labHost)) put(labHost, btns(cur), help, cur && !said ? h('p', {class: 'note'}, '你標了：' + (LAB_WORD[cur] || cur) + '。再按一次取消。') : null);
      // 再往裡面：在那一次的照片上換光看這一處（舊的單次結果抽屜：影片畫面、分數條、AI 的看法）
      const pk = sharpest(s, byId), at = (sid) => when((scansOf(c).find((x) => x.id === sid) || {}).created);
      if (pk.seen && document.body.contains(deeper)) {
        const cd = matchCand(byId[pk.seen[0]], s), one = s.seen_in.length === 1;
        const said = at(pk.seen[0]) + ' 那一次（' + Math.round(pk.seen[1]) + ' px/mm）' + (pk.best ? (one ? '，唯一看到它的一次' : '，看到它的幾次裡最清楚') : one ? '' : '，最清楚的一次');
        put(deeper, h('a', {class: 'btn line wide', href: '#/card/' + c.id + '/d/photo/' + pk.seen[0], onclick: () => { V.openCand = {face: s.face, id: cd.id}; hideDrawer(); }},
          icon('target'), h('span', {}, '在照片上換光看這一處', h('small', {}, said))),
          pk.best ? h('a', {class: 'btn line wide', href: '#/card/' + c.id + '/d/photo/' + pk.best[0], onclick: hideDrawer},
            icon('target'), h('span', {}, '看解析度更高的那一次', h('small', {}, at(pk.best[0]) + '（' + Math.round(pk.best[1]) + ' px/mm）在這裡沒看到'))) : null);
      }
    });
  } else if (s.status === 'shade' && used.length) {
    put(deeper, h('a', {class: 'btn line wide', href: '#/card/' + c.id + '/d/photo/' + s.seen_in[0], onclick: hideDrawer}, icon('target'), '在照片上看這一面'));
  } else if (s.zone === 'corner' && used.length) {
    put(deeper, h('a', {class: 'btn line wide', href: '#/card/' + c.id + '/d/photo/' + used[used.length - 1].id, onclick: hideDrawer}, icon('target'), '在照片上看這個角'));
  }
}

// 為什麼是這個分數（預覽頁那一句，點了浮上來）
function countsLine(c) {
  // 預覽那一排格子的數字寫成一行（為什麼的抽屜用）：伺服器的 merged.counts 和格子同一條規則（第 7c 輪起依據裡的處數也一樣），
  // 有就用它；舊的伺服器沒有就用格子自己數的。收起來的、印刷瑕疵另外寫，和格子下面那兩行一樣
  const m = c.merged;
  if (!m || m.through_slab) return null;
  const n = mergedCounts(m), sc = m.counts || {}, pick = (a, b) => (typeof sc[a] === 'number' ? sc[a] : n[b]);
  const parts = ['確定 ' + pick('decisive', 'sure'), '疑似 ' + pick('suspect', 'maybe'), '污漬 ' + pick('stain', 'stain'), '沒檢查 ' + pick('unseen', 'unseen')];
  const more = [pick('print', 'print') ? pick('print', 'print') + ' 處' + PRINT_WORD + '，不算傷' : null, pick('folded', 'fold') ? pick('folded', 'fold') + ' 處先收起來' : null].filter(Boolean);
  return parts.join('・') + (more.length ? '；另有 ' + more.join('、') : '');
}
function whyDrawer(c) {
  const m = c.merged || {}, p = m.predicted || {}, est = estOf(c);
  // 印刷瑕疵那一句：上面的清單（c.why）已經有了，下面兩段收起來的不再重複同一句（詳細的那幾條照留）
  const why = c.why || [], once = (list) => (list || []).filter((t) => !(why.includes(t) && /印刷瑕疵/.test(t)));
  const basis = c.best && p.low == null ? [] : once(p.basis), notes = once(m.notes), cl = countsLine(c);
  openDrawer('',
    h('h2', {}, c.psa ? (c.psa.grader || 'PSA') + ' ' + c.psa.grade + '：' + (c.psa.source === 'label' ? '標籤上讀到的' : '你填的實際分數') : est.hi == null ? '為什麼還看不清' : '為什麼是' + phraseOf(est).replace(/^預估/, '')),
    h('ul', {class: 'notes big'}, why.map((t) => h('li', {}, numText(t)))),
    cl ? h('p', {class: 'note why-counts'}, numText(cl)) : null,
    worstOf(c) ? h('p', {class: 'mk-text'}, numText(worstOf(c))) : null,
    // 第 8 輪 Q-003：壓痕沒檢查（沒有掃光影片）的那一句，不靠「最低」那一行；上面的清單已經有同一句就不再寫
    m.unchecked_text && !why.includes(m.unchecked_text) ? h('p', {class: 'mk-text'}, numText(m.unchecked_text)) : null,
    (m.centring || {}).split_text ? h('p', {class: 'mk-text'}, numText(m.centring.split_text)) : null,   // 第 13 輪 Q-029：不收在下面兩段裡
    // 第 9 輪 Q-014：有掃光影片的那幾面，壓痕實際檢查了多少（伺服器的 merged.dent_coverage_text，照檢查得最多的那一次講）。只寫在這裡一次，舊的伺服器沒有：不寫
    m.dent_coverage_text ? h('p', {class: 'note'}, numText(m.dent_coverage_text)) : null,
    basis.length ? h('details', {class: 'fold'}, h('summary', {}, '照 PSA 文字怎麼推的（' + basis.length + ' 條）', icon('down')),
      h('ul', {class: 'notes'}, basis.map((t) => h('li', {}, numText(t))))) : null,
    notes.length ? h('details', {class: 'fold'}, h('summary', {}, '幾次掃描怎麼合起來的', icon('down')),
      h('ul', {class: 'notes'}, notes.map((t) => h('li', {}, numText(t))))) : null,
    h('p', {class: 'note'}, '章上的分數是照 PSA 公開的文字和量到的數字推的，還沒有用真的送評分數校正過，不是保證。'),
    h('a', {class: 'btn line wide', href: '#/card/' + c.id + '/d/marks', onclick: hideDrawer}, '看每一處傷痕', icon('chev')));
}

// ---------------------------------------------------------------- 送評走到哪（預覽的「決定送不送」抽屜、細節「紀錄」共用）
function stageBox(c) {
  const life = LIFE[c.stage] || 1, est = estOf(c);
  const list = scansOf(c), done = doneOf(c), last = done[done.length - 1] || list[list.length - 1] || null;
  const lastUnclear = !!last && last.status !== 'pending' && !last.usable && done.some((s) => s.usable);
  const decided = ['send', 'fix', 'skip'].includes(c.stage) || life > 1;
  const lifeTrack = h('ol', {class: 'life'},
    h('li', {class: 'done'}, h('b', {}, '掃描過'), h('small', {}, numText(c.scans.length + ' 次'))),
    h('li', {class: decided && life > 1 ? 'done' : 'now'}, h('b', {}, decided ? (life > 1 ? (c.in_slab && c.stage === 'back' && !c.sent_at ? '已鑑定' : '值得送評') : c.stage_text) : '決定'), h('small', {}, decided ? '' : '送不送？')),
    h('li', {class: c.stage === 'sent' ? 'now' : life > 2 && c.sent_at ? 'done' : ''}, h('b', {}, '已寄出'), h('small', {}, c.sent_at ? numText(when(c.sent_at).slice(0, 5)) : '')),
    h('li', {class: c.stage === 'back' ? 'now' : ''}, h('b', {}, 'PSA 回來了'), h('small', {}, c.psa ? numText((c.psa.source === 'label' ? '標籤 ' : '實際 ') + c.psa.grade) : '')));
  const act = h('div', {class: 'd-act'});
  const after = (n) => { if (n) { redrawCard(n); if (!drawer.hidden && drawer.classList.contains('act')) actDrawer(n); } };
  if (c.needs_grade) {
    act.append(h('p', {class: 'note'}, numText((c.why || [])[0] || '在評級盒裡，標籤上的分數沒讀到')),
      h('button', {class: 'btn ink wide', onclick: () => psaDrawer(c)}, '填上標籤的分數'));
  } else if (c.reshoot && life === 1) {
    act.append(h('a', {class: 'btn ink wide', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), '重拍這張卡'));
  } else if (lastUnclear && life === 1 && (est.hi || 0) < 10) {
    act.append(h('p', {class: 'note'}, numText(`最近一次（${when(last.created)}）判不了。之前的掃描已經確定上不了 10，重拍不會讓它變成值得送；要不要送，現在就可以決定。`)));
  }
  if (life === 1 && !c.needs_grade) {
    act.append(h('div', {class: 'decide'}, DECIDE.map((x) => h('button', {class: c.stage === x.k ? 'on' : '', 'aria-pressed': String(c.stage === x.k),
      onclick: async () => after(await cardPost(c, {stage: c.stage === x.k ? 'scanned' : x.k}))}, x.t, h('small', {}, x.s)))));
    if (c.stage === 'send') act.append(h('button', {class: 'btn ink wide', onclick: async () => after(await cardPost(c, {stage: 'sent'}, '記下了：今天寄出'))}, icon('mail'), '我寄出了'));
    if (c.stage === 'fix') act.append(h('a', {class: 'btn line wide', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), '處理完了，再掃一次'));
  } else if (c.stage === 'sent') {
    act.append(h('button', {class: 'btn ink wide', onclick: () => psaDrawer(c)}, 'PSA 回來了，填實際分數'),
      h('button', {class: 'btn small', onclick: async () => after(await cardPost(c, {stage: 'send', sent_at: null}))}, '還沒寄，改回去'));
  } else if (c.stage === 'back' && c.psa) {
    act.append(vsBox(c), h('button', {class: 'btn line wide', onclick: () => psaDrawer(c)}, c.psa.source === 'label' ? '標籤讀錯了？改分數' : '改實際分數'));
  }
  return [lifeTrack, act];
}
function actDrawer(c) {
  // 印刷瑕疵（第 7c 輪）：決定送不送時要知道，寫伺服器那一句一次（不是傷，不用紅字）
  const m = c.merged || {}, pt = m.through_slab ? null : m.print_text || (m.predicted || {}).print_text || null;
  openDrawer('act', h('h2', {}, (LIFE[c.stage] || 1) === 1 && !c.needs_grade ? '送不送？' : '這張卡走到哪'),
    h('p', {}, numText(c.name + '：' + (estOf(c).hi == null ? '還看不清' : phraseOf(estOf(c))) + '。')),
    pt ? h('p', {class: 'note print-say'}, glyph('print'), h('span', {}, numText(pt))) : null, stageBox(c));
}
function vsDrawer(c) {
  openDrawer('', h('h2', {}, '本程式估的和實際分數'), vsBox(c),
    h('button', {class: 'btn line wide', style: 'margin-top:12px', onclick: () => psaDrawer(c)}, c.psa.source === 'label' ? '標籤讀錯了？改分數' : '改實際分數'));
}

// ---------------------------------------------------------------- 第三層：細節（四個分頁）
const TABS = [['marks', '傷痕'], ['center', '置中'], ['photo', '照片'], ['log', '紀錄']];
async function detailPage(id, tab, sid) {
  const had = COL.card && COL.card.id === id ? COL.card : null;
  let c = had;
  if (!c) {
    put(app, loadingPage('report', '#/card/' + id));
    try { c = await api('/api/card/' + id); } catch (e) {
      if (!here().startsWith('card/' + id)) return;
      put(app, h('div', {class: 'c-page'}, dBar('#/', '找不到這張卡'), errBox(e), h('a', {class: 'btn line wide', href: '#/'}, '回我的收藏')));
      nativeReady();
      return;
    }
    if (!here().startsWith('card/' + id)) return;
    if (c.id !== id) { movedTo(c); return; }
    COL.card = c;
  }
  const done = doneOf(c);
  const pick = (sid && done.find((s) => s.id === sid)) || (V.scan && done.find((s) => s.id === V.scan)) || bestScan(c);
  V.scan = pick ? pick.id : null;
  V.tab = tab;
  let r = null, err = null;
  if (had || pick) {
    put(app, loadingPage('report', '#/card/' + id));
    // 手上的卡片也再問一次（清單上的傷痕是照它畫的），和這一次的結果一起問，不多等
    const card = had && api('/api/card/' + id).then((n) => { if (COL.card === had) COL.card = n; });
    try { [r] = await Promise.all([pick ? resultOf(pick.id) : null, card]); } catch (e) { err = e; }
    if (!here().startsWith('card/' + id + '/d/')) return;
    if (COL.card && COL.card.id === id) c = COL.card;             // 等的時候卡片讀到新的
    if (r && RES[pick.id]) r = RES[pick.id];                      // 結果先到、還在等卡片的時候你標了記號
  }
  const focus = V.focusGroup;                                     // 從預覽的數字點進來：捲到那一組，不捲回上次離開的位置
  drawDetail(c, tab, r, err, true);
  nativeReady();
  if (!focus) restoreScroll();
  if (V.openCand && r) { const k = V.openCand; V.openCand = null; if (cand(r, k.face, k.id)) openSheet(k); }
  if (V.openCorner && r) { const k = V.openCorner; V.openCorner = null; if (askOf(r, k.face, k.where)) openCorner(k.face, k.where, true); }
}

function drawDetail(c, tab, r, err, fresh) {
  const done = doneOf(c), sid = V.scan, s = done.find((x) => x.id === sid) || null;
  S.detail = {card: c, sid,
    // 標了、按了角以後伺服器回的結果沒有 card_merge（只有 GET /api/scan 才有）：沿用這一次原本的，第一屏才不會換回只有這一次的章
    redraw: (nr) => { if (r && r.card_merge && !('card_merge' in nr)) nr = Object.assign({}, nr, {card_merge: r.card_merge}); RES[sid] = nr; const y = window.scrollY; drawDetail(S.detail.card, V.tab, nr, null, false); window.scrollTo(0, y);
      api('/api/card/' + c.id).then((n) => { COL.card = n; if (S.detail && S.detail.card.id === n.id) { S.detail.card = n; S.detail.redrawCardParts(); } }).catch(() => {}); },
    // 第 7f 輪：這一次的結果剛換過（角的抽屜按了、標了記號：keepRes）就用新的，「這一次單獨看」那一行才跟著變
    again: (nc) => { drawDetail(nc, V.tab, RES[sid] || r, err, false); },
    redrawCardParts: () => {}};
  S.place = {card: {id: c.id, no: c.no, name: c.name}, full: c};
  Object.assign(S, {ex: null, drawHero: null, drawCardRead: null, redrawLists: null});
  if (r) prepScan(r, fresh);
  const panels = {};
  for (const [k] of TABS) panels[k] = h('section', {class: 'dpanel', 'data-tab': k, hidden: k !== tab});
  const tabsNav = h('nav', {class: 'dtabs', role: 'tablist', 'aria-label': '細節'}, TABS.map(([k, t]) =>
    h('button', {role: 'tab', 'aria-selected': String(k === tab), class: k === tab ? 'on' : '', 'data-k': k, onclick: () => S.toTab(k)}, t)));
  S.toTab = (k) => {
    if (!panels[k]) return;
    V.tab = k;
    for (const [kk, p] of Object.entries(panels)) p.hidden = kk !== k;
    tabsNav.querySelectorAll('button').forEach((b) => { const on = b.getAttribute('data-k') === k; b.classList.toggle('on', on); b.setAttribute('aria-selected', String(on)); });
    setHashQuiet('#/card/' + c.id + '/d/' + k + (V.scan ? '/' + V.scan : ''));
    stripHost.hidden = k === 'log' || k === 'marks';              // 紀錄、傷痕的清單是整張卡的；傷痕裡只看一次的那一段自己有一排
    const top = tabsNav.getBoundingClientRect().top + window.scrollY - 8;
    if (window.scrollY > top) window.scrollTo(0, top);
    if (k === 'photo') requestAnimationFrame(() => { fitHero(); if (S.ex) S.ex.draw(); });
  };
  // 看哪一次：細節裡跟著某一次掃描的部分（置中、照片、傷痕下面「只看一次掃描」那一段）用這一次。
  // 傷痕上面的清單是整張卡合起來的，換哪一次不會變：那一排不放在傷痕的最上面，放進「只看一次掃描」裡（第 7 輪審查：按了看不到任何變化）
  // 每一格的字照卡片最新讀到的（S.detail.card）：你按了角、標了記號以後卡片重新讀過，這一排跟著重畫（第 7e 輪 L-6：以前要重新打開這一頁才會變）
  const mkStrip = () => { const cc = S.detail.card, dn = doneOf(cc); return dn.length > 1 ? h('div', {class: 'sstrip', role: 'group', 'aria-label': '看哪一次掃描'},
    h('span', {class: 'label'}, '看哪一次'),
    h('div', {class: 'ss-row'}, dn.map((x, i) => h('button', {class: x.id === sid ? 'on' : '', 'aria-pressed': String(x.id === sid),
      onclick: async () => { if (x.id === sid) return; V.scan = x.id; setHashQuiet('#/card/' + c.id + '/d/' + V.tab + '/' + x.id); let nr = null, e2 = null; try { nr = await resultOf(x.id); } catch (e) { e2 = e; } if (!S.detail || V.scan !== x.id) return; drawDetail(S.detail.card, V.tab, nr, e2, true); const ps = V.tab === 'marks' && document.getElementById('per-scan'); if (ps) goTo(ps); }},
    h('b', {class: 'num'}, when(x.created)), h('small', {}, scanNo(cc, x, i) + (x.status === 'lost' ? (x.broken ? '結果檔壞了' : '重新計算被中斷') : x.usable ? (predOf(x.predicted) && predOf(x.predicted).low != null ? '自己看 ' + x.predicted.text : x.cap != null ? '最多 ' + x.cap : '看不出來') : x.blurry && x.blurry.length ? '照片糊了' : '判不了')))))) : null; };
  const stripHost = h('div', {class: 'strip-host', hidden: tab === 'log' || tab === 'marks'}, mkStrip()), scanStrip = h('div', {}, mkStrip());
  // 第 8 輪 Q-013：這一次的重新計算被中斷（resultOf 丟出 lost）：伺服器那一句和重新計算的鈕，不畫舊的結果
  const lost = () => h('div', {class: 'foot-act'}, errBox(err), h('button', {class: 'btn ink wide', onclick: async (e) => {
    try { await api('/api/scan/' + sid + '/start', {}); location.hash = '#/scan/' + sid; } catch (er) { e.target.closest('.foot-act').prepend(errBox(er)); }
  }}, icon('refresh'), '重新計算'));
  const noScan = (what) => err && err.lost ? lost() : h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, err ? '這一次的結果讀不到' : '還沒有判得出來的掃描'), h('span', {}, err ? (err.error || '') + (err.advice ? '：' + err.advice : '') : what)));
  const scanHead = (title) => (r && s ? h('p', {class: 'scan-head'}, h('b', {}, title), '・', h('span', {class: 'num'}, when(s.created)), done.length > 1 ? '（上面可以換別次）' : '') : null);

  // 傷痕：整張卡合起來的清單；下面收著只看這一次的（舊結果頁的 02、03、送評前要注意、和上一次比、AI 複判）
  const cardList = h('div', {});
  const drawCardList = () => put(cardList, marksTab(S.detail.card));
  S.detail.redrawCardParts = () => { drawCardList(); put(stripHost, mkStrip()); put(scanStrip, mkStrip()); if (S.drawCardRead) S.drawCardRead(); };   // 第一屏整張卡的章、看哪一次那一排也跟著卡片重畫
  drawCardList();
  const listHost = h('div', {});
  if (r) S.redrawLists = () => put(listHost, listSections(r));
  put(panels.marks, cardList,
    r ? h('div', {class: 'per-scan', id: 'per-scan'}, h('h2', {class: 'ps-head'}, '只看一次掃描', h('span', {class: 'num'}, when(s && s.created))), scanStrip, rimSection(r),
      h('details', {class: 'fold scanfold'}, h('summary', {}, h('span', {}, h('b', {}, '這一次自己找到的每一處'), h('small', {}, '分數、從哪裡看到、隔著盒子看到的')), icon('down')), listHost),
      h('details', {class: 'fold scanfold'}, h('summary', {}, h('span', {}, h('b', {}, '送評前要注意的事'), h('small', {}, '哪些不碰卡面就能處理')), icon('down')), careSection(r) || h('p', {class: 'note pad'}, '這一次沒有要注意的事。')),
      h('details', {class: 'fold scanfold'}, h('summary', {}, h('span', {}, h('b', {}, '和上一次比'), h('small', {}, '還在、不見了、新出現；清潔過以後用')), icon('down')), compareSection(r)),
      h('details', {class: 'fold scanfold'}, h('summary', {}, h('span', {}, h('b', {}, '請 AI 再看一次'), h('small', {}, '可以不用；會送出小圖、要花一點錢')), icon('down')), aiSection(r))) : err && err.lost ? lost() : null);
  if (r) S.redrawLists();
  // 置中
  // 第 11 輪 P-301b：整張卡合起來的置中（每一面一句）放在最上面，下面照舊是這一次的
  put(panels.center, cardCentring(c), r ? [scanHead('置中量的是這一次'), centeringSection(r)] : noScan('掃一次判得出來的，這裡會出現置中。'));
  // 照片：這一次的卡（換光、色差、浮雕、四個角特寫）、為什麼、沒檢查的地方、照片本身
  put(panels.photo, r ? [heroBox(r), reasonsSection(r), limitsSection(r), photoSection(r),
    h('div', {class: 'foot-act'}, h('button', {class: 'btn line wide', onclick: async (e) => {
      try { await api('/api/scan/' + r.id + '/start', {}); location.hash = '#/scan/' + r.id; } catch (er) { e.target.closest('.foot-act').prepend(errBox(er)); }
    }}, icon('refresh'), '重新計算這一次'))] : noScan('掃一次判得出來的，這裡會出現照片。'));
  // 紀錄
  put(panels.log, logTab(c));
  put(app, h('div', {class: 'c-page report dpage'},
    dBar('#/card/' + c.id, c.name, [cardLabel(c), '細節'].filter(Boolean).join(' · ')),
    tabsNav, stripHost, Object.values(panels), h('div', {style: 'height:30px'})));
  if (r && S.drawHero) { fitHero(); if (S.ex && tab === 'photo') S.ex.draw(); }
  if (V.focusGroup && tab === 'marks') { const el = document.querySelector('#grp-' + V.focusGroup); V.focusGroup = null; if (el) { if (el.tagName === 'DETAILS') el.open = true; requestAnimationFrame(() => goTo(el)); } }
}

function siteRow(c, s, no, quick, twin, note) {
  // 細節「傷痕」的一行：小圖、在哪、是什麼、N 次掃描都看到；疑似的直接按是傷／不是／印刷瑕疵。twin：同一個實體的角另一面也看到（合成一行）
  // 第三個（印刷瑕疵）只在伺服器認得時放（merged.counts 有 print）：375 寬三個一排各約 100 px，一行放得下
  // note：接在「是什麼」後面的一小句（沒看清楚的角按了分數會不會確定）
  const st = siteStatus(c, s), canPrint = 'print' in (((c.merged || {}).counts) || {}) && printable(s);   // 角、壓痕不放（printable）
  const canFaint = Array.isArray((c.merged || {}).faint_sites);       // 第 10 輪 K-001：「看不出來」伺服器認得才放
  // 第 7e 輪 P-1(a)：另一面同一個位置看到的（伺服器的 site.with）併在這一處，一行寫明是同一處，不另外列。舊的伺服器沒有 with：照舊
  const other = (s.with || []).find((w) => w.face !== s.face && FACE[w.face]);
  note = [other ? FACE[other.face] + '同一個位置也看得到，是同一處' : null, note].filter(Boolean).join('・');
  return h('div', {class: 'srow k-' + st},
    h('button', {class: 'srow-main', onclick: () => markDrawer(c, s)},
      no ? h('span', {class: 'badge b-' + STATUS_GLY[st]}, h('i', {}, no)) : h('span', {class: 'badge b-' + STATUS_GLY[st]}, glyph(STATUS_GLY[st])),
      siteThumb(c, s),
      h('span', {class: 'srow-t'}, h('b', {}, numText(siteWhere(s) + (twin ? '・' + siteWhere(twin) : ''))),
        h('small', {}, numText((st === 'ref' ? '看起來像' + siteWhat(c, s).replace(/^疑似/, '') : siteWhat(c, s)) + (twin ? '（同一個角，正反面都看到）' : '') + (note ? '・' + note : ''))), h('em', {}, numText(seenLine(c, s)))),
      // 隔著評級盒的（ref）：只供參考，不寫分數（第 7d 輪審查：PSA 10 的卡一行一行寫「摺痕 16.5」像傷的清單）
      s.score != null && st !== 'clean' && st !== 'print' && st !== 'ref' && !ownOnly(s) && !s.reported ? h('span', {class: 'srow-s num'}, fix(s.score, 1)) : h('span')),
    quick && !canAnswer(s) ? h('p', {class: 'note'}, NO_LABEL_TEXT) :   // repair4：按了也標不上的不放按鈕
    quick ? h('div', {class: 'srow-q' + (canPrint && canFaint ? ' four' : canPrint || canFaint ? ' three' : '')},
      h('button', {class: 'btn small line', onclick: () => labelSite(c, s, 'damage')}, '是傷'),
      h('button', {class: 'btn small line', onclick: () => labelSite(c, s, 'not')}, '不是'),
      canFaint ? h('button', {class: 'btn small line fnt', onclick: () => labelSite(c, s, 'faint')}, '看不出來') : null,
      canPrint ? h('button', {class: 'btn small line prt', onclick: () => labelSite(c, s, 'print')}, '印刷瑕疵') : null) : null);
}
function marksTab(c) {
  const m = c.merged, est = estOf(c);
  if (!m) return h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, '還沒有可以合起來看的掃描'), h('span', {}, (c.why || [])[0] || '')));
  const g = siteGroups(m), sg = sureGroups(m), no = siteNumbers(c), n = mergedCounts(m), nots = notSites(m), fnts = faintSites(m), shades = shadeSites(m);
  const STAIN_MAX = 6, stains = V.allStain ? g.stain : g.stain.slice(0, STAIN_MAX);
  const corners = ['front', 'back'].filter((f) => m.sites.some((s) => s.face === f && s.zone === 'corner'));
  // 印刷瑕疵那一句（伺服器的 merged.print_text）：寫在自己那一段，下面的註記不再重複
  const printText = m.print_text || (m.predicted || {}).print_text || null, canPrint = 'print' in (m.counts || {});
  // 第 7e 輪 L-5：整張卡的分數只是上限時（伺服器的 merged.predicted.ceiling），沒檢查的角裡按了分數就確定的排前面、寫明；別的寫按了也不改分數
  const cc = m.through_slab ? [] : ceilCorners(m.predicted), firm = (s) => cc.some((x) => x.face === s.face && x.where === s.where);
  const unseen = g.unseen.filter(firm).concat(g.unseen.filter((s) => !firm(s))), firmN = g.unseen.filter(firm).length;
  const cornerTile = (f, k) => {
    // 字和點開的那一處都照 cornerMarks（同一個角：字寫什麼，點開就是那一處）。舊的形狀（沒有 site）退回這個角的任何一處
    const st = (cornerMarks(c, f) || {})[k] || {k: 'ok'}, site = st.site !== undefined ? st.site
      : m.sites.find((s) => s.face === f && s.zone === 'corner' && s.where === k && (s.status === 'decisive' || s.status === 'unseen' || s.status === 'clean'))
      || m.sites.find((s) => s.face === f && s.zone === 'corner' && s.where === k);
    const sc = scansOf(c), from = site ? ((site.seen_in || [])[0] || (site.not_seen_in || [])[0]) : null, sum = sc.find((x) => x.id === from) || bestScan(c);
    const url = (((sum || {}).corner_img || {})[f] || {})[k] && cornerUrl(sum.id, f, k);
    const word = st.k === 'unk' ? cornerWord({k: 'unk', why: site && unseenWhy(c, site)}) : st.k === 'slab' ? '只供參考' : st.what || (st.k === 'dmg' ? '磨白' : st.k === 'weak' ? '疑似' : '沒有');
    const tk = st.k === 'ok' && site && (site.status === 'decisive' || site.status === 'suspect') ? 'weak' : st.k;   // 角上的壓痕之類：卡角不畫，方塊照疑似的樣子
    return h('button', {class: 'cz k-' + tk + ' c-' + k, onclick: () => site && markDrawer(c, site), 'aria-label': FACE[f] + CORNER[k] + '：' + word + (tk === 'faint' ? '，沒有確認' : '')},
      h('span', {class: 'win'}, url ? cardImg([url], '') : null), h('small', {}, CORNER[k].replace('角', ''), h('b', {}, word)));
  };
  return [
    h('div', {class: 'mt-head'},
      h('p', {class: 'mt-sum'}, c.psa ? numText((c.psa.grader || 'PSA') + ' ' + c.psa.grade + (c.psa.source === 'label' ? '（標籤）' : '（實際）'))
        : numText((est.hi == null ? '還看不清' : phraseOf(est)))),
      h('p', {class: 'note'}, m.through_slab ? '隔著評級盒拍的：盒子上的灰塵、刮痕、反光看起來和傷一樣，每一處都只供參考，不算傷。'
        : m.n_scans_used > 1 ? '這張卡 ' + m.n_scans_used + ' 次掃描合起來看：傷不會自己好，任何一次看得很清楚的都算；同一個地方後來看得一樣清楚卻沒看到的，降成疑似。' : '目前只有 1 次掃描。再掃一次，兩次都看到的疑似會變成確定的' + ((m.sites || []).some((x) => x.status === 'suspect' && x.undecided) ? '（寫「可能是反光」「可能是印刷」的不會，看到幾次都一樣）。' : '。')),
      gateLine(m)),
    corners.length && !m.through_slab ? h('section', {class: 'msec', id: 'grp-corners'}, h('h3', {class: 'msec-h'}, '四個角', h('small', {}, '照實體的角，正反面各看一次')),
      corners.map((f) => h('div', {class: 'cz-face'}, h('span', {class: 'label'}, FACE[f]), h('div', {class: 'corners four'}, ['TL', 'TR', 'BL', 'BR'].map((k) => cornerTile(f, k)))))) : null,
    // 隔著評級盒（第 7d 輪）：只列伺服器留下來的記號（有兩次以上掃描時，是同一個位置兩次以上都看到的），不寫數字（不像傷的處數）；
    // 伺服器那一句（另有幾處只有一次看到、沒有列出來）寫在清單上面
    m.through_slab ? h('section', {class: 'msec', id: 'grp-ref'}, h('h3', {class: 'msec-h'}, glyph('ref'), '隔著盒子看到的記號'),
      (m.notes || []).length ? h('ul', {class: 'notes'}, m.notes.map((t) => h('li', {}, numText(t)))) : null,
      g.ref.length ? h('details', {class: 'fold'}, h('summary', {}, h('span', {}, SLAB_REF_TEXT), icon('down')), g.ref.slice(0, 30).map((s) => siteRow(c, s, null, false))) : null) : [
      h('section', {class: 'msec', id: 'grp-sure'}, h('h3', {class: 'msec-h'}, glyph('dmg'), '確定的傷', h('span', {class: 'num'}, String(n.sure)), sg.some((x) => x.some((y) => y.face !== x[0].face)) ? h('small', {}, '同一個角正反面都看到，算一處') : null),
        sg.length ? sg.map((x) => siteRow(c, x[0], no[x[0].key], false, x.find((y) => y.face !== x[0].face))) : h('p', {class: 'note pad'}, '沒有確定的傷。只代表看得到的地方；沒看清楚的另外列。')),
      // 印刷瑕疵（出廠就有）：你標的，不是傷、不算在確定／疑似／污漬裡。舊的伺服器沒有這種：這一段不出現
      g.print.length ? h('section', {class: 'msec', id: 'grp-print'}, h('h3', {class: 'msec-h'}, glyph('print'), PRINT_WORD, h('span', {class: 'num'}, String(n.print)), h('small', {}, '你標的，不算傷')),
        printText ? h('p', {class: 'note print-say'}, h('span', {}, numText(printText))) : null,
        g.print.map((s) => siteRow(c, s, null, false))) : null,
      h('section', {class: 'msec', id: 'grp-maybe'}, h('h3', {class: 'msec-h'}, glyph('weak'), '疑似', h('span', {class: 'num'}, String(n.maybe)), h('small', {}, '看得出來就直接按：是傷／不是' + (Array.isArray(m.faint_sites) ? '／看不出來' : '') + (canPrint ? '／印刷瑕疵' : ''))),
        g.maybe.length ? g.maybe.slice().sort((a, b) => no[a.key] - no[b.key]).map((s) => siteRow(c, s, no[s.key], true)) : h('p', {class: 'note pad'}, '沒有疑似的。')),
      h('section', {class: 'msec', id: 'grp-stain'}, h('h3', {class: 'msec-h'}, glyph('stain'), '污漬・分不出來', h('span', {class: 'num'}, String(n.stain)), h('small', {}, '不算傷；擦掉再掃還在的，按「是傷」')),
        stains.map((s) => siteRow(c, s, null, false)),
        g.stain.length > STAIN_MAX ? h('button', {class: 'btn line wide', onclick: () => { V.allStain = !V.allStain; S.detail.redrawCardParts(); }}, V.allStain ? '只顯示前 ' + STAIN_MAX + ' 個' : '顯示全部（還有 ' + (g.stain.length - STAIN_MAX) + ' 個）') : null,
        !g.stain.length ? h('p', {class: 'note pad'}, '沒有。') : null),
      h('section', {class: 'msec', id: 'grp-unseen'}, h('h3', {class: 'msec-h'}, glyph('unk'), g.unseen.some((s) => unseenWhy(c, s) === 'foil') ? '沒檢查・不能說乾淨' : '沒檢查', h('span', {class: 'num'}, String(n.unseen)), h('small', {}, (firmN ? '其中 ' + firmN + ' 個角按了分數就確定・' : '') + (g.unseen.some((s) => askScans(c, s).length) ? '點一行看放大圖，自己判有沒有白邊' : '沒檢查不等於沒問題'))),
        g.unseen.length ? unseen.map((s) => siteRow(c, s, null, false, null, cc.length ? (firm(s) ? '按了分數就確定' : '按了也不改分數') : null)) : h('p', {class: 'note pad'}, '每個角至少有一次看清楚了。'),
        // 第 13 輪 R13-2：卡邊的影子：那裡的壓痕沒有檢查（不算在上面角的數字裡，也不是疑似）
        shades.length ? [h('h4', {class: 'label sub'}, '壓痕沒有檢查的地方'), shades.map((s) => siteRow(c, s, null, false))] : null)],
    !m.through_slab && (m.notes || []).filter((t) => !(g.print.length && t === printText)).length
      ? h('ul', {class: 'notes'}, m.notes.filter((t) => !(g.print.length && t === printText)).map((t) => h('li', {}, numText(t)))) : null,
    // 收起來的：只有一次看到、另一次在同一個地方看得一樣清楚卻沒有。收在最後面，每一行照樣點得開、照樣按是傷／不是
    g.fold.length ? h('details', {class: 'msec fold scanfold fold-blk', id: 'grp-fold'},
      h('summary', {}, h('span', {}, h('b', {}, (foldLine(g.fold) ? '先收起來' : FOLD_WORD) + '的 ', h('span', {class: 'num'}, String(n.fold)), ' 處'),
        h('small', {}, numText((foldLine(g.fold) ? foldLine(g.fold) + '。' : '') + (g.fold.every((s) => s.fold === 'print') ? '' : '灰塵和光線每次不一樣，真的傷每次都在。') + '這幾處沒算進疑似和污漬'))), icon('down')),
      g.fold.map((s) => siteRow(c, s, null, !m.through_slab))) : null,
    // 第 9 輪 P-1：你標了「不是」的地方：清單裡不算，但點得開（同一個抽屜，再按一次「不是」就取消）。舊的伺服器沒有 not_sites：不出現
    nots.length && !m.through_slab ? h('details', {class: 'msec fold scanfold fold-blk', id: 'grp-not'},
      h('summary', {}, h('span', {}, h('b', {}, '你標了「不是」的 ', h('span', {class: 'num'}, String(nots.length)), ' 處'),
        h('small', {}, (nots.some((s) => s.counted) ? '' : '不算傷。') + '點一行打開，再按一次「不是」就取消')), icon('down')),   // 有一處別次還看得到（照樣算）：不說「不算傷」
      nots.map((s) => siteRow(c, s, null, false))) : null,
    // 第 10 輪 K-001：你看過、肉眼看不出來的地方（伺服器的 merged.faint_sites）：和「不是」那一列一樣收起來，點得開、再按一次「看不出來」就取消。舊的伺服器沒有：不出現
    fnts.length && !m.through_slab ? h('details', {class: 'msec fold scanfold fold-blk', id: 'grp-faint'},
      h('summary', {}, h('span', {}, h('b', {}, '你看過、看不出來的 ', h('span', {class: 'num'}, String(fnts.length)), ' 處'),
        h('small', {}, (fnts.some((s) => s.counted) ? '' : '不算傷，紀錄留著。') + '點一行打開，再按一次「看不出來」就取消')), icon('down')),
      fnts.map((s) => siteRow(c, s, null, false))) : null];
}

function nameNote(c) {
  // 卡名從哪裡來（第 7d 輪）：照片的印刷對得上官方卡圖（掃描摘要有 official_id）才說是官方的；只讀了照片上的字的，講明沒對過、可以改。你自己改過的不說
  // 舊的伺服器（掃描摘要沒有 official_id 這一欄）：不知道卡名從哪裡來，不說
  if (c.name_by === 'user' || !scansOf(c).some((s) => 'official_id' in s)) return null;
  // 第 7e 輪：對得上的是哪一張官方卡（official_id = 系列-編號，例如 xyp-XY04）照伺服器給的寫出來
  const ids = [...new Set(scansOf(c).map((s) => s.official_id).filter(Boolean))];
  const which = ids.map((id) => { const k = id.lastIndexOf('-'); return k > 0 ? '系列 ' + id.slice(0, k) + '・編號 ' + id.slice(k + 1) : id; }).join('、');
  return ids.length ? '卡名：照片上的印刷對得上這張官方卡的圖（' + which + '）' : '卡名是從照片上的字讀出來的，沒有用官方卡圖對過：讀錯了就在上面改';
}
function logTab(c) {
  // 紀錄：送評走到哪、實際分數、每一次掃描（換看哪一次、分出去）、前後對照、筆記、整理
  const list = scansOf(c), done = doneOf(c), life = LIFE[c.stage] || 1;
  const tl = h('ol', {class: 'tl'}, list.slice().reverse().map((s, i) => {
    const pending = s.status === 'pending', cc = s.corners || {};
    return h('li', {class: 'tl-row' + (i === 0 ? ' latest' : '') + (s.id === V.scan ? ' sel' : '')},
      h('i', {class: 'tl-dot'}),
      h('span', {class: 'tl-thumb'}, cardImg([s.thumb], '')),
      h('span', {class: 'tl-main'},
        h('span', {class: 'when num'}, when(s.created), i === list.length - 1 ? h('small', {}, '第一次') : null),
        pending ? h('p', {}, '還在算') : s.status === 'lost' ? h('p', {}, s.failed ? '沒有算成：' + s.failed : s.broken ? '結果檔壞了，要重新計算' : '重新計算被中斷，結果不完整') : scanMark(s),   // 第 8 輪審查 R2-3：不畫舊的章
        !pending && s.predicted && s.predicted.through_slab && s.predicted.low != null && !(s.label && s.label.grade != null) ? h('p', {}, '隔著評級盒估的') : null,
        s.blurry && s.blurry.length && !s.usable ? h('p', {}, s.blurry.map((f) => FACE[f]).join('、') + '照片糊了，沒算進分數') : null,
        !pending ? ['back', 'front'].filter((f) => cc[f]).map((f) => h('p', {class: 'tl-c'}, numText(cornerSum(f, cc[f], (s.blurry || []).includes(f))))) : null,
        !pending ? h('a', {href: '#/card/' + c.id + '/d/photo/' + s.id}, '看這一次的照片', icon('right')) : h('a', {href: '#/scan/' + s.id}, '看計算進度', icon('right'))),
      list.length > 1 ? h('button', {class: 'btn sq', 'aria-label': '這次掃的不是這張卡，分出去', onclick: () => splitAsk(c, s)}, icon('split')) : h('span'));
  }));
  const withImg = done.filter((s) => (s.faces || []).length);
  const ta = h('textarea', {'aria-label': '筆記', placeholder: '例如：哪裡買的、清潔過沒、套什麼卡套', maxlength: 2000});
  ta.value = c.note || '';
  const saved = h('small', {role: 'status'}, '自動存在這台 Mac 上');
  let noteT = null;
  const saveNote = async () => {
    clearTimeout(noteT);
    if (ta.value === (COL.card.note || '')) return;
    saved.textContent = '存檔中…';
    const n = await cardPost(COL.card, {note: ta.value});
    saved.textContent = n ? '已存' : '沒存到，等一下再改一次';
  };
  ta.addEventListener('input', () => { clearTimeout(noteT); noteT = setTimeout(saveNote, 900); });
  ta.addEventListener('blur', saveNote);
  const nameIn = h('input', {type: 'text', value: c.name, maxlength: 60, 'aria-label': '卡名', autocomplete: 'off'});
  return [
    h('section', {class: 'lsec', id: 'act'}, h('h3', {class: 'msec-h'}, '這張卡走到哪', h('small', {}, c.reshoot && life === 1 ? '要重拍' : c.stage_text)), stageBox(c)),
    h('section', {class: 'lsec'}, h('h3', {class: 'msec-h'}, '掃描紀錄', h('span', {class: 'num'}, String(list.length))), tl,
      withImg.length > 1 ? wipeBox(c, withImg) : h('p', {class: 'note', style: 'margin-top:8px'}, '再掃一次（例如清潔以後），這裡會出現前後對照。'),
      life === 1 && !c.reshoot ? h('a', {class: 'btn line wide', style: 'margin-top:12px', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), '再掃一次這張卡') : null),
    h('section', {class: 'lsec'}, h('h3', {class: 'msec-h'}, '筆記'), h('div', {class: 'notebox'}, ta, saved)),
    h('section', {class: 'lsec'}, h('h3', {class: 'msec-h'}, '整理'),
      h('div', {class: 'org'}, readPick(c, redrawCard),
        h('label', {class: 'rename'}, h('span', {}, '卡名'), nameIn,
          h('button', {class: 'btn line small', onclick: async () => {
            const v = nameIn.value.trim();
            if (!v || v === c.name) return;
            const n = await cardPost(c, {name: v}, '改好了');
            if (n) redrawCard(n);
          }}, icon('pen'), '改名')),
        nameNote(c) ? h('p', {class: 'note'}, nameNote(c)) : null,
        h('p', {class: 'note'}, '這張其實和另一個編號是同一張實體卡？併在一起，之後隨時可以還原。某一次掃的不是這張？在上面的紀錄按', icon('split'), '分出去。'),
        h('button', {class: 'btn line wide', onclick: () => mergeDrawer(c)}, icon('merge'), '這是同一張'),
        // 沒有掃描的卡（掃描都分出去、刪掉了，只剩筆記或填的分數）：可以刪掉整張卡
        !c.scans.length ? h('button', {class: 'btn line bad wide', onclick: () => deleteAsk(c)}, icon('trash'), '刪掉這張卡') : null)),
    h('div', {class: 'foot-links', style: 'margin-top:18px'},
      h('a', {class: 'btn line small', href: '#/history'}, '全部掃描紀錄'),
      h('a', {class: 'btn line small', href: '/api/export.csv', download: ''}, icon('download'), '匯出 CSV'))];
}

// 第 8 輪 Q-004a：只有上限、實際沒有超過（伺服器的 vs.k 是 cap）不算命中也不算沒中：不打勾也不打叉，字照伺服器的
const VS_MARK = {hit: '✓ ', miss: '✗ ', cap: ''};
// 第 8 輪 Q-004b：「當初」是記實際分數（或標成已寄出）那一刻存下來的整張卡預測（card.frozen_estimate），之後再掃、程式再改都不變。
// 舊的卡、舊的伺服器沒有存：用現在的整張卡預測，寫明是現在的程式算的
const LIVE_EST = '現在的程式算的（記分數的當時沒有存）';
function wasEst(c) {
  const f = c.frozen_estimate, e = c.estimate || {};
  if (f && typeof f === 'object') return {frozen: true, kind: f.kind, lo: f.low, hi: f.high, word: f.kind === 'range' && !upTo(f.text) ? '預估' : f.high == null ? '' : '最多',   // 第 10 輪 Q-019d：「最多 10」
    text: f.high == null ? null : String(f.text || '').replace(/^最多 /, ''), through_slab: !!f.through_slab};
  return {frozen: false, kind: e.kind, lo: e.lo, hi: e.hi, word: upTo(e.text) ? '最多' : e.word || '預估', text: e.hi == null ? null : bareOf(e.text), through_slab: !!e.through_slab};
}
// 第 8 輪審查 R2-6：隔著盒子估的只有上限時一樣寫「最多」（text 已經拿掉「最多 」）
const slabWas = (w) => '本程式隔著盒子估' + (w.word === '最多' ? ' 最多' : '');
const wasLabel = (w) => (w.frozen ? (w.through_slab ? slabWas(w) : '當初' + w.word) : LIVE_EST + '：' + (w.through_slab ? slabWas(w) : w.word));
function vsBox(c) {
  const est = wasEst(c), g = c.psa.grade, vs = c.vs || {k: '', t: ''};
  const sc = svg('svg', {class: 'scale', viewBox: '0 0 300 46', preserveAspectRatio: 'none', 'aria-hidden': 'true'});
  const x = (v) => 10 + (v - 1) * (280 / 9);
  if (est.hi != null) {
    const lo = est.kind === 'range' && est.lo != null ? est.lo : 1;
    sc.append(svg('rect', {x: x(lo) - 8, y: 6, width: x(est.hi) - x(lo) + 16, height: 16, fill: 'rgba(10,111,146,.15)', stroke: '#0a6f92', 'stroke-width': 1.5}));
  }
  for (let v = 1; v <= 10; v++) sc.append(svg('line', {class: 'tk', x1: x(v), x2: x(v), y1: 26, y2: 30}), svg('text', {x: x(v), y: 44}, String(v)));
  sc.append(svg('path', {class: 'real', d: `M${x(g)} 26 l-6 -10 h12z`}));
  const was = wasLabel(est);
  return h('div', {class: 'vs'},
    h('div', {}, h('span', {class: 'label'}, was), h('span', {class: 'num big' + (est.hi == null ? ' none' : '')}, est.hi == null ? '看不出來' : est.text)),
    h('span', {class: 'arrow'}, '→'),
    h('div', {}, h('span', {class: 'label'}, (c.psa.grader || 'PSA') + (c.psa.source === 'label' ? ' 標籤' : ' 實際')), h('span', {class: 'num big'}, String(g))),
    sc,
    h('p', {class: 'verdict-txt ' + vs.k}, vs.t + '。', h('span', {class: 'vs-sub'}, '筆數夠多以後才看得出預估準不準；這一輪只記下來，沒有拿它調任何門檻。')));
}

function wipeBox(c, list) {
  // 前後對照：兩次掃描各自拉正的圖，拉中間那條線（沒有逐點對齊）
  const f0 = V.wipeFace;
  const has = (s) => (s.faces || []).includes(f0);
  const pool = list.filter(has).length > 1 ? list.filter(has) : list;
  const f = pool.every(has) ? f0 : (pool[0].faces || ['front'])[0];
  const ok = pool.filter((s) => s.usable), dflt = ok.length > 1 ? ok : pool;     // 預設比判得出來的第一次和最近一次（糊掉的那次不拿來比）
  const a = pool.find((s) => s.id === V.wipeA) || dflt[0];
  const b = pool.find((s) => s.id === V.wipeB) || dflt[dflt.length - 1];
  const box = h('div', {class: 'wipe', style: '--x:50%', role: 'img', 'aria-label': '前後對照：左邊 ' + when(a.created) + '，右邊 ' + when(b.created)},
    cardImg(faceSrcs(a, f, true), ''), cardImg(faceSrcs(b, f, true), '', 'after'),
    h('i', {class: 'bar'}), h('span', {class: 'knob', 'aria-hidden': 'true'}, '⇆'),
    h('span', {class: 'tagl'}, when(a.created)), h('span', {class: 'tagr'}, when(b.created)));
  const move = (e) => { const r = box.getBoundingClientRect(); box.style.setProperty('--x', clamp((e.clientX - r.left) / r.width * 100, 0, 100) + '%'); };
  box.addEventListener('pointerdown', (e) => { try { box.setPointerCapture(e.pointerId); } catch (err) { /* 合成的事件 */ } move(e); });
  box.addEventListener('pointermove', (e) => { if (box.hasPointerCapture && box.hasPointerCapture(e.pointerId)) move(e); });
  const pick = (which) => h('div', {class: 'seg', role: 'group', 'aria-label': which === 'A' ? '左邊是哪一次' : '右邊是哪一次'}, pool.map((s) => h('button', {class: (which === 'A' ? a : b).id === s.id ? 'on' : '',
    onclick: () => { V['wipe' + which] = s.id; redrawCard(c); }}, when(s.created).slice(6))));
  const word = (s) => (!s ? '—' : s.k === 'dmg' || s.k === 'weak' ? (UNDEC_WORD[s.why] || CWORD[s.k]) + ' ' + fix(s.score, 1) : cornerWord(s) || '—');
  const ca = (a.corners || {})[f], cb = (b.corners || {})[f];
  return h('div', {class: 'wipe-wrap'},
    h('h3', {class: 'label sub'}, '前後對照：左右拉中間那條線'),
    box,
    h('div', {class: 'wipe-pick'}, h('div', {class: 'faceseg'}, ['front', 'back'].map((x) => h('button', {class: f === x ? 'on' : '', 'aria-pressed': String(f === x), onclick: () => { V.wipeFace = x; redrawCard(c); }}, FACE[x])))),
    h('div', {class: 'wipe-pick'}, h('span', {class: 'label'}, '左'), pick('A')),
    h('div', {class: 'wipe-pick'}, h('span', {class: 'label'}, '右'), pick('B')),
    ca && cb ? h('div', {class: 'delta'}, ['TL', 'TR', 'BL', 'BR'].map((k) => h('div', {}, h('span', {}, CORNER[k]),
      h('b', {}, word(ca[k]) === word(cb[k]) ? word(cb[k]) : word(ca[k]) + ' → ' + word(cb[k]))))) : null,
    h('p', {class: 'note', style: 'margin-top:6px'}, '兩次的照片各自拉正，沒有逐點對齊；看大概的變化，細節看各次的完整結果。'));
}

// 合併、還原、分出去：抽屜裡確認（不用瀏覽器的確認視窗）
function mergeDrawer(c, oid, keep) {
  // 第 28 輪 C3：挑另一張（同一個印刷的列出來，別的打編號）→ 先問伺服器會變怎樣（dry），哪一邊的資料留下來、分數從多少變多少都看得到 → 才併。keep = 留哪一個 id（沒說就留小的號碼）
  const body = h('div', {class: 'mg'});
  const pick = (id) => mergeDrawer(c, id);
  const box = h('input', {type: 'text', inputmode: 'numeric', maxlength: 6, placeholder: '編號', 'aria-label': '另一張的編號', autocomplete: 'off'});
  openDrawer('merge', h('h2', {}, 'Nº ' + c.no + ' 和哪一張是同一張？'),
    (c.twins || []).length ? h('div', {class: 'mg-pick'}, c.twins.map((o) => h('button', {class: o.id === oid ? 'on' : '', 'aria-pressed': String(o.id === oid), onclick: () => pick(o.id)},
      h('span', {class: 'lthumb'}, cardImg([o.thumb], '')), h('span', {}, noTag(o), h('small', {}, numText(copyOf(o) || o.name)))))) : null,
    h('form', {class: 'rename', onsubmit: (e) => { e.preventDefault(); const n = /\d+/.exec(box.value); if (n) pick('c' + String(+n[0]).padStart(3, '0')); }},
      h('span', {}, (c.twins || []).length ? '別的編號' : '另一張的編號'), box, h('button', {class: 'btn line small'}, '選這張')),
    body);
  if (!oid) return;
  const into = keep || (+oid.slice(1) < c.no ? oid : c.id), from = into === c.id ? oid : c.id;
  put(body, h('p', {class: 'note'}, '看看會變怎樣…'));
  const fail = (e) => put(body, errBox(e));
  api('/api/card/' + from + '/merge', {into, dry: true}).then(({plan: p}) => {
    if (!body.isConnected) return;
    const s = p.score;
    put(body,
      h('p', {class: 'mg-keep'}, numText('留 Nº ' + p.into.no + '，Nº ' + p.gone.no + ' 併進去'), h('small', {}, numText('貼紙照 Nº ' + p.into.no + '。' + p.gone.no + ' 這個號碼不會給別張，之後打 ' + p.gone.no + ' 也找得到這張。'))),
      p.warn.map((t) => h('p', {class: 'mg-warn'}, icon('alert'), h('span', {}, numText(t)))),
      h('dl', {class: 'mg-rows'},
        h('div', {}, h('dt', {}, '整張卡的分數'), h('dd', {}, numText('Nº ' + p.into.no + ' ' + s.into + '、Nº ' + p.gone.no + ' ' + s.gone + ' → 合起來 ' + s.now), s.note ? h('small', {}, s.note) : null, h('small', {}, numText('把 ' + p.n_scans + ' 次掃描的結果合起來重新給分；每一次掃描自己的結果不會重算、不會變。')))),
        p.rows.map((r) => h('div', {}, h('dt', {}, r.what), h('dd', {}, numText('留 ' + r.keep), r.drop ? h('small', {}, numText('沒有用到：' + r.drop + '。會留著，還原就回來')) : null)))),
      h('div', {class: 'dr-act'},
        h('button', {class: 'btn ink wide', onclick: async (e) => {
          const b = e.currentTarget;
          b.disabled = true;
          try { const j = await api('/api/card/' + from + '/merge', {into}); hideDrawer(); COL.home = null; COL.card = null; toast('併好了：Nº ' + j.card.no); replaceTo('#/card/' + j.card.id); }
          catch (err) { b.disabled = false; toast(err.error + (err.advice ? '：' + err.advice : '')); }
        }}, icon('merge'), '是同一張，合併'),
        h('button', {class: 'btn line wide', onclick: () => mergeDrawer(c, oid, from)}, '改成留 Nº ' + p.gone.no),
        h('button', {class: 'btn line wide', onclick: hideDrawer}, '取消')));
  }).catch((e) => { if (body.isConnected) fail(e); });
}
function undoAsk(c, j) {
  openDrawer('',
    h('h2', {}, 'Nº ' + j.no + ' 分回去？'),
    h('p', {}, numText('Nº ' + c.no + ' 和 Nº ' + j.no + ' 都回到併之前：編號、掃描、筆記、分數、進度。併了以後才加的留在 Nº ' + c.no + '。')),
    h('div', {class: 'dr-act'},
      h('button', {class: 'btn ink wide', onclick: async (e) => {
        const b = e.currentTarget;
        b.disabled = true;
        try { await api('/api/card/' + c.id + '/unmerge', {no: j.no}); hideDrawer(); COL.home = null; COL.card = null; toast('還原了：Nº ' + c.no + ' 和 Nº ' + j.no); replaceTo('#/card/' + c.id); }
        catch (err) { b.disabled = false; toast(err.error + (err.advice ? '：' + err.advice : '')); }
      }}, icon('split'), '還原'),
      h('button', {class: 'btn line wide', onclick: hideDrawer}, '取消')));
}
function deleteAsk(c) {
  openDrawer('',
    h('h2', {}, '刪掉這張卡？'),
    h('p', {}, numText(`${cardWho(c)} 已經沒有掃描了。刪掉以後筆記和填的分數都會不見，救不回來。`)),
    h('div', {class: 'dr-act'},
      h('button', {class: 'btn ink wide', onclick: async (e) => {
        e.currentTarget.disabled = true;
        try { await api('/api/card/' + c.id + '/delete', {}); hideDrawer(); COL.home = null; COL.card = null; toast('刪掉了：' + c.name); replaceTo('#/'); }
        catch (err) { e.currentTarget.disabled = false; toast(err.error + (err.advice ? '：' + err.advice : '')); }
      }}, icon('trash'), '刪掉'),
      h('button', {class: 'btn line wide', onclick: hideDrawer}, '取消')));
}
function splitAsk(c, s) {
  const has = (j) => j.scans.filter((x) => c.scans.includes(x));
  const js = c.joined || [], whole = js.find((j) => has(j).length === 1 && has(j)[0] === s.id) || js.find((j) => !has(j).includes(s.id) && has(j).length === c.scans.length - 1);
  if (whole) { undoAsk(c, whole); return; }             // 分完剛好就是併之前的兩張：還原，原本的編號回來（伺服器的 split 也是）
  const from = (c.joined || []).find((j) => j.scans.includes(s.id));
  openDrawer('',
    h('h2', {}, '這次掃的不是這張卡？'),
    h('p', {}, numText(`${when(s.created)} 那一次分出去，變成收藏裡新的一張，有自己的新編號。選錯了之後可以再合併回來。`)),
    from ? h('p', {class: 'note'}, numText(`這一次是 Nº ${from.no} 併進來的。整張 Nº ${from.no} 都不是的話，還原就拿回原本的編號。`)) : null,
    h('div', {class: 'dr-act'},
      from ? h('button', {class: 'btn ink wide', onclick: () => undoAsk(c, from)}, '還原 Nº ' + from.no) : null,
      h('button', {class: 'btn wide ' + (from ? 'line' : 'ink'), onclick: async (e) => {
        e.currentTarget.disabled = true;
        try { const j = await api('/api/card/' + c.id + '/split', {scan: s.id}); hideDrawer(); COL.home = null; COL.card = null; toast('分出去了：新的編號 Nº ' + j.card.no); location.hash = '#/card/' + j.card.id; }
        catch (err) { e.currentTarget.disabled = false; toast(err.error + (err.advice ? '：' + err.advice : '')); }
      }}, icon('split'), '分出去'),
      h('button', {class: 'btn line wide', onclick: hideDrawer}, '取消')));
}

// ---------------------------------------------------------------- 抽屜：再掃一次、填 PSA 分數、確認
function openDrawer(cls, ...kids) {
  put(drawer, h('button', {class: 'btn sq dr-x', 'aria-label': '關掉', onclick: closeDrawer}, icon('close')), h('div', {class: 'dr-pad'}, kids));
  drawer.className = cls || '';
  drawer.hidden = false; scrim.hidden = false;
  document.documentElement.classList.add('sheet-open');
}
function hideDrawer() {
  if (drawer.hidden) return;
  drawer.hidden = true; scrim.hidden = true;
  put(drawer);
  document.documentElement.classList.remove('sheet-open');
}
function closeDrawer() {
  // 抽屜是網址帶出來的（#/card/<id>/psa、/scan、/act）：關掉時回到卡片預覽的網址（從預覽點進來的就退一步，不多留一筆紀錄）
  hideDrawer();
  const m = /^#\/card\/(c\d+)\/(psa|scan|act)$/.exec(location.hash);
  if (!m) return;
  if (NAV.stack.length > 1 && NAV.stack[NAV.stack.length - 2] === '#/card/' + m[1]) history.back();
  else setHashQuiet('#/card/' + m[1]);
}
scrim.addEventListener('click', closeDrawer);
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !drawer.hidden) closeDrawer(); });

function scanDrawer(c) {
  openDrawer('',
    h('h2', {}, '再掃一次這張卡'),
    h('p', {}, numText(NATIVE ? `打開相機，照順序拍完；算完會放進 ${c.name}。` : `瀏覽器裡沒有 app 的相機：用網頁上傳照片，算完會放進 ${c.name}。`)),
    h('a', {class: 'btn ink wide', href: '#/new/' + c.id, 'data-scan': c.id}, icon('camera'), NATIVE ? '打開相機' : '用網頁上傳照片'));
}

function psaDrawer(c) {
  const est = estOf(c);
  if (V.pick == null && c.psa) { V.pick = Math.floor(c.psa.grade); V.half = c.psa.grade % 1 !== 0; V.cert = c.psa.cert || ''; }
  const lo = est.kind === 'range' && est.lo != null ? est.lo : 1;
  const draw = () => {
    const w = V.pick, g = w == null ? null : w + (V.half && w < 9 ? 0.5 : 0);     // PSA 的半分只有 1.5–8.5
    const cert = h('input', {type: 'text', inputmode: 'numeric', autocomplete: 'off', maxlength: 20, placeholder: '可以不填', 'aria-label': '證書號碼（可以不填）', value: V.cert || ''});
    cert.addEventListener('input', () => { V.cert = cert.value.trim(); });
    const msg = h('div', {});
    openDrawer('',
      h('h2', {}, c.needs_grade || (c.in_slab && !c.psa) ? '標籤上寫幾分？' : 'PSA 回來了：實際幾分？'),
      // 第 8 輪 Q-004b：已經記過分數的卡，「當初」是那時存下來的（frozen_estimate）；那時沒有存的寫明是現在的程式算的
      h('p', {}, numText(`${cardWho(c)}。` + (c.psa && c.frozen_estimate ? (wasEst(c).hi == null ? '本程式當時看不出來。' : wasLabel(wasEst(c)) + ' ' + wasEst(c).text + '。')
        : (c.psa ? LIVE_EST + '：' : '') + (est.hi != null ? (est.through_slab ? '本程式隔著盒子估 ' : c.psa ? '' : '當初') + phraseOf(est) + '。' : '本程式當時看不出來。')))),
      h('div', {class: 'pickg', role: 'group', 'aria-label': 'PSA 分數'}, Array.from({length: 10}, (_, i) => i + 1).map((v) =>
        h('button', {class: (w === v ? 'on' : '') + (est.hi != null && v >= lo && v <= est.hi ? ' in' : ''), 'aria-pressed': String(w === v), onclick: () => { V.pick = v; if (v >= 9) V.half = false; draw(); }},
          String(v), w === v && V.half && v < 9 ? h('small', {}, '.5') : null))),
      h('div', {class: 'pickg-row'},
        h('button', {class: 'halfbtn' + (V.half ? ' on' : ''), 'aria-pressed': String(!!V.half), disabled: w != null && w >= 9, onclick: () => { V.half = !V.half; draw(); }}, h('i'), '半分（例如 8.5）'),
        est.hi != null ? h('p', {class: 'pickg-key'}, h('i'), est.kind === 'range' ? '藍框＝本程式的預估範圍' : '藍框＝本程式的上限以內') : null),
      h('label', {class: 'certf'}, h('span', {}, '證書號碼'), cert),
      msg,
      h('button', {class: 'btn ink wide save', disabled: g == null, onclick: async (e) => {
        e.currentTarget.disabled = true;
        try {
          await api('/api/card/' + c.id, {psa: {grade: g, cert: V.cert || ''}});
          V.pick = null; V.half = false; V.cert = '';
          toast('存好了：實際 ' + g);
          COL.home = null;
          closeDrawer();
          reloadCard(c.id);
        } catch (err) { e.currentTarget.disabled = false; put(msg, errBox(err)); }
      }}, g == null ? '選一個分數' : '存：實際 ' + g),
      c.psa ? h('button', {class: 'btn line wide', style: 'margin-top:8px', onclick: async () => {
        try { await api('/api/card/' + c.id, {psa: null}); V.pick = null; toast('分數清掉了'); COL.home = null; closeDrawer(); reloadCard(c.id); }
        catch (err) { put(msg, errBox(err)); }
      }}, '清掉分數') : null);
  };
  draw();
}

// ---------------------------------------------------------------- 送評
async function sendPage() {
  put(app, loadingPage());
  let d;
  try { d = await api('/api/cards'); } catch (e) {
    if (here() !== 'send') return;
    put(app, failPage(e, sendPage)); nativeReady(); return;
  }
  if (here() !== 'send') return;
  COL.home = d;
  const cs = d.cards;
  const est = estOf;
  const lane = (title, list, right, empty) => h('section', {class: 'lane'},
    h('div', {class: 'lane-head'}, h('span', {class: 'num'}, String(list.length)), h('h2', {}, title)),
    list.length ? list.map((c) => h('a', {class: 'lrow', href: '#/card/' + c.id},
      h('span', {class: 'lthumb'}, cardImg(tileSrcs(c, false), '')),
      h('span', {}, h('span', {class: 'nm'}, noTag(c), ' ', c.name), copyOf(c) ? h('small', {}, numText(copyOf(c))) : null, cardLabel(c) ? h('small', {}, numText(cardLabel(c))) : null),
      right(c))) : h('p', {class: 'lane-empty'}, empty));
  const days = (c) => (c.sent_at ? Math.max(0, Math.round((Date.now() - new Date(c.sent_at.replace(' ', 'T')).getTime()) / 864e5)) : 0);
  const real = cs.filter((c) => c.psa);
  const calib = h('section', {class: 'calib'},
    h('h2', {}, h('span', {class: 'num'}, String(real.length)), '筆實際分數'),
    h('p', {}, real.length
      ? '本程式的估計和實際分數放在一起。筆數還少，看不出整體準不準；這一輪只記下來，沒有拿它調任何門檻。'
      : '還沒有任何一張卡的 PSA 分數回來。在那之前，卡片上每一個分數都只是照 PSA 公開的文字推的，沒有校正過。卡回來以後在卡片頁填實際分數，這裡會開始累積。'),
    // 手機寬度放不下四欄：卡名自己一行（整行寬），下面一行是 本程式估｜實際｜對照 三欄，欄名不會擠成一個字一行
    real.length ? h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, '本程式估'), h('th', {}, '實際'), h('th', {}, '對照'))),
      real.map((c) => h('tbody', {},
        h('tr', {class: 'cal-name'}, h('td', {colspan: 3}, numText(cardWho(c)))),
        h('tr', {},
          // 第 8 輪 Q-004b：當初存下來的整張卡預測（frozen_estimate）；沒有存的寫明是現在的程式算的
          h('td', {}, wasEst(c).hi == null ? '看不出來' : h('span', {class: 'num'}, (wasEst(c).word === '最多' ? '最多 ' : '') + wasEst(c).text),
            wasEst(c).frozen ? (wasEst(c).through_slab ? h('small', {}, '隔著盒子估的') : null) : h('small', {}, LIVE_EST + (wasEst(c).through_slab ? '，隔著盒子估的' : ''))),
          h('td', {}, h('span', {class: 'num'}, String(c.psa.grade)), c.psa.source === 'label' ? h('small', {}, '標籤上讀到的') : null),
          h('td', {class: c.vs && VS_MARK[c.vs.k] != null ? c.vs.k : ''}, c.vs ? c.vs.t : ''))))) : null);   // cap：只有上限，不是命中也不是沒中（自己的樣子）
  const r1 = (c) => h('span', {class: 'r'}, est(c).hi == null ? '?' : est(c).text, h('small', {}, est(c).word || '還看不清'));
  put(app, h('div', {class: 'c-page'},
    topBar(),
    h('div', {class: 'c-mast'}, h('h1', {}, '送評', h('small', {}, '值得送 → 寄出 → 回來'))),
    calib,
    lane('待決定', cs.filter((c) => c.stage === 'scanned'), r1, '每一張都決定好了。'),
    lane('值得送評', cs.filter((c) => c.stage === 'send'), r1, '還沒有決定要送的卡。在卡片頁按「值得送評」。'),
    lane('已寄出', cs.filter((c) => c.stage === 'sent'), (c) => h('span', {class: 'r'}, String(days(c)), h('small', {}, '天')), '沒有在 PSA 的卡。'),
    // 第 8 輪審查 R2-2：和上面的表一樣用當初存下來的（wasEst）；沒有存的寫明是現在的程式算的
    lane('PSA 回來了', cs.filter((c) => c.stage === 'back'), (c) => { const w = wasEst(c); return h('span', {class: 'r'}, (w.hi == null ? '?' : (w.word === '最多' ? '最多 ' : '') + w.text) + '→' + c.psa.grade,
      h('small', {}, (w.through_slab ? '隔著盒子估' : w.frozen ? '當初' : '預估') + '→' + (c.psa.source === 'label' ? '標籤' : '實際')), w.frozen ? null : h('small', {}, LIVE_EST)); }, '還沒有回來的卡。'),
    lane('先處理／不送', cs.filter((c) => c.stage === 'fix' || c.stage === 'skip'), (c) => h('span', {class: 'r small'}, c.stage_text), '沒有。'),
    h('div', {style: 'height:30px'})));
  nativeReady();
  restoreScroll();
}

// ---------------------------------------------------------------- 換頁
const CARD_RE = /^#\/card\/(c\d+)(?:\/(psa|scan|act)|\/at\/([0-9a-f-]+)|\/d\/(marks|center|photo|log)(?:\/([0-9a-f-]+))?)?$/;
function route() {
  const hash = location.hash || '#/';
  const mc = CARD_RE.exec(hash);
  // 同一張卡的預覽裡開關抽屜（#/card/<id> ↔ /psa、/scan、/act）：不重畫、不捲回頂端
  if (mc && !mc[4] && !mc[3] && COL.card && COL.card.id === mc[1] && document.querySelector('.pv-page') && !S.detail) {
    if (mc[2] !== 'psa') { V.pick = null; V.half = false; V.cert = ''; }
    cardSub(COL.card, mc[2]);
    return;
  }
  clearTimeout(timer);
  stopTour('silent');
  closeSheet();
  hideDrawer();
  Object.assign(S, {ex: null, adj: null, drawHero: null, drawCardRead: null, redrawLists: null, introDone: false, place: null, detail: null, toTab: null});
  S.lightSubs.clear();
  document.body.classList.remove('on-result');
  const p = hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  const m = hash.match(/^#\/scan\/([0-9a-f-]+)(?:\/ask)?$/);   // /ask：以前的頁面留下的網址
  // 底部選單只在最上層（收藏、送評）
  const level = levelOf(hash);
  document.body.classList.toggle('no-dock', level > 1);
  document.querySelector('#nav-home').classList.toggle('on', !p.length);
  document.querySelector('#nav-send').classList.toggle('on', p[0] === 'send');
  document.querySelector('#nav-scan').classList.toggle('on', p[0] === 'new');
  // 往裡面一層從右邊滑進來，回上一層從左邊；同一層不動
  app.classList.remove('in-fwd', 'in-back');
  if (NAV.level && level !== NAV.level && !reduced()) { void app.offsetWidth; app.classList.add(level > NAV.level ? 'in-fwd' : 'in-back'); }
  NAV.level = level;
  if (!mc) { V.face = null; V.wipeA = V.wipeB = null; V.pick = null; V.half = false; V.cert = ''; V.scan = null; V.allStain = false; }
  else if (!COL.card || COL.card.id !== mc[1]) { V.face = null; V.wipeA = V.wipeB = null; V.scan = null; V.allStain = false; }
  window.scrollTo(0, 0);
  if (m) scanPage(m[1]);
  else if (p[0] === 'history') { historyPage().then(() => { if (here() === 'history') restoreScroll(); }); nativeReady(); }
  else if (p[0] === 'new') { uploadPage(/^c\d+$/.test(p[1] || '') ? p[1] : null); nativeReady(); }
  else if (mc && mc[4]) detailPage(mc[1], mc[4], mc[5] || null);
  else if (mc) cardPage(mc[1], mc[2], mc[3] || null);
  else if (p[0] === 'send') sendPage();
  else { if (hash !== '#/' && hash !== '#' && hash !== '') history.replaceState(null, '', '#/'); homePage(); }
}
let rsz = null;
window.addEventListener('resize', () => { clearTimeout(rsz); rsz = setTimeout(() => { fitHero(); if (S.ex) S.ex.draw(); }, 120); });
window.addEventListener('hashchange', () => {
  SCROLL[lastHash] = window.scrollY;                              // 離開的那一頁捲到哪（回來時捲回去）
  const to = location.hash || '#/';
  if (NAV.replacing) { NAV.replacing = false; NAV.stack[NAV.stack.length - 1] = to; NAV.dir = 'none'; }
  else if (NAV.stack.length > 1 && NAV.stack[NAV.stack.length - 2] === to) { NAV.stack.pop(); NAV.dir = 'back'; }
  else { NAV.stack.push(to); NAV.dir = 'fwd'; }
  lastHash = location.hash; route();
});
afterFresh();
route();

// ---------------------------------------------------------------- 第 25 輪：另一支手機加的卡、改的東西，這一頁自己會看到
// 回到前面時、停在收藏的時候每 20 秒、在 app 裡下拉時，再問一次 Mac。沒有變（304，api 給同一份）就什麼都不動；變了才在原地重畫
const SYNC_MS = 20000;
const syncHold = () => {
  // 正在打字、選東西，抽屜或放大圖開著，正在調框線、補報、帶著看：先不重畫（不記成看過了，下一次再畫）
  const a = document.activeElement;
  return !!(S.adj || S.rep || S.tour || ['#drawer', '#sheet', '#modal'].some((q) => !document.querySelector(q).hidden) || (a && /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName))
    || (here() !== '' && [...app.querySelectorAll('input[type=text], textarea')].some((el) => el.value !== (el.tagName === 'TEXTAREA' ? (COL.card || {}).note || '' : el.defaultValue)))   // 收藏的搜尋框不算：打的字記在 V.q，重畫照樣在
    || [...app.querySelectorAll('select')].some((el) => el.selectedIndex !== Math.max(0, [...el.options].findIndex((o) => o.defaultSelected))));   // 選好了、還沒按（合併到哪一張、和哪一筆比）
};
function keepPlace(draw) {
  // 重畫，可是畫面不跳：載好的圖接著用（不閃）、打開的段落照樣開著、手指下面的那張卡留在原來的高度（上面多了一排也一樣）
  const all = (q) => [...app.querySelectorAll(q)], tops = '.gtile, .crow', pics = '.proofc > img, .cr-img > img', rows = '.chips2, .tray-row';
  const y = window.scrollY, at = y > 0 && all(tops).find((a) => a.getBoundingClientRect().bottom > 0), top = at && at.getBoundingClientRect().top;
  const had = new Map(all(pics).filter((im) => im.complete && im.naturalWidth).map((im) => [im.getAttribute('src'), im]));
  const open = all('details').map((d) => d.open), left = new Map(all(rows).map((e) => [e.className, e.scrollLeft]));
  draw();
  for (const im of all(pics)) { const old = had.get(im.getAttribute('src')); if (old) { had.delete(im.getAttribute('src')); im.replaceWith(old); } }
  const folds = all('details');
  if (folds.length === open.length) folds.forEach((d, i) => { d.open = open[i]; });
  for (const e of all(rows)) e.scrollLeft = left.get(e.className) || 0;
  const now = at && all(tops).find((a) => a.getAttribute('href') === at.getAttribute('href'));
  const to = y + (now ? now.getBoundingClientRect().top + window.scrollY - y - top : 0);
  if (Math.abs(window.scrollY - to) > 1) window.scrollTo(0, to);
}
async function syncPage(pulled, signal) {
  const at = here(), m = CARD_RE.exec(location.hash);
  if (at === '') {
    const d = await api('/api/cards', undefined, signal);
    if (here() !== '') return;
    if (!syncHold()) pageFresh();                                   // 一直停在收藏的也會換成新版（整頁重新載入，所以正在打字、抽屜開著的時候先不問）
    if (!COL.node) { COL.home = d; drawHome(d); nativeReady(); restoreScroll(); }   // 畫面上是「連不上」：現在連得上了
    else if (COL.drawn !== d && !syncHold()) keepPlace(() => { COL.home = d; drawHome(d); });
  } else if (m && COL.card && COL.card.id === m[1] && (!m[4] || S.detail)) {
    if (syncHold()) return;
    const had = COL.card, sid = S.detail ? S.detail.sid : null, was = RES[sid];
    const [c] = await Promise.all([api('/api/card/' + m[1], undefined, signal).catch((e) => { if (e.status === 404) return null; throw e; }),
      sid && resultOf(sid, signal).catch((e) => { if (signal.aborted) throw e; })]);
    if (COL.card !== had || (S.detail ? S.detail.sid : null) !== sid || !here().startsWith('card/' + m[1]) || syncHold()) return;   // 等的時候換了頁、改了東西
    if (!c) { COL.card = null; route(); }                           // 另一支手機把它合併掉、刪掉了：重開這一頁，照平常寫「找不到這張卡」
    else if (c !== had || RES[sid] !== was) keepPlace(() => { COL.card = c; redrawCard(c); });
  } else if (pulled && (at === 'send' || at === 'history')) route();
}
const SYNC_LIMIT = 4500;                                           // 一次最多等幾毫秒（app 的下拉最多轉 5 秒）。沒有上限的話，卡住的那一次（Mac 睡著、換 Wi-Fi）會擋住後面每一次
let syncing = null, covered = false;                               // covered：app 的拍攝畫面蓋在上面（網頁自己不知道），先不問，不和相機搶
const inFront = () => !document.hidden && !covered;
function sync(now, pulled) {
  // now：剛回到前面、或他自己拉的：沒連上的話 5 秒後再問一次（Wi-Fi 常常還沒接上）。之後、和每 20 秒自己問的那些，等下一個 20 秒就好
  let one = syncing;
  if (one && Date.now() - one.since >= SYNC_LIMIT) { one.stop.abort(); one = null; }       // 在背景時計時停著：回來時上一次早就過期了
  if (one) { one.now = one.now || now; one.pulled = one.pulled || pulled; return one.done; }
  one = syncing = {now, pulled, since: Date.now(), stop: new AbortController()};
  const limit = setTimeout(() => one.stop.abort(), SYNC_LIMIT);
  one.done = syncPage(pulled, one.stop.signal).catch((e) => {
    if (syncing !== one) return;                                   // 已經換成新的一次在問
    if (one.pulled) toast(e.error + (e.advice ? '：' + e.advice : ''));
    if (one.now && here() === '') { clearTimeout(timer); timer = setTimeout(() => { if (inFront()) sync(); }, 5000); }   // 換頁時 timer 會停
  }).finally(() => { clearTimeout(limit); if (syncing === one) syncing = null; });
  return one.done;
}
window.TCGSync = () => sync(true, true);                           // app 的下拉：轉圈轉到這個 Promise 好了
window.TCGCover = (on) => { covered = on; if (inFront()) sync(true); };  // app 打開、關掉拍攝畫面時叫
document.addEventListener('visibilitychange', () => { if (inFront()) sync(true); });
setInterval(() => { if (inFront() && here() === '') sync(); }, SYNC_MS);
