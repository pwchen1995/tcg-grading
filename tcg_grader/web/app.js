'use strict';
// 手機頁面：掃描（選照片）→ 計算中 → 結果（第一屏是卡片，點記號或結論再看細節）→ 紀錄。
// 設計：out/design/slab（打樣紙＋深色看板＋判定章）。所有從伺服器來的文字都用文字節點放進頁面，不組 HTML 字串。
// 判定的字（verdict.state / state_text / reasons / note_items / psa_condition / psa_limits）一律用伺服器給的；
// 舊的 result.json 沒有這些欄位時，照以前的方式顯示 headline 和 notes。

const FACE = {front: '正面', back: '背面'};
const SIDE = {left: '左', right: '右', top: '上', bottom: '下'};
const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};
const VIEW = {original: '原圖', deltaE: '色差', tophat: '細節', relief: '浮雕', roughness: '粗糙度', albedo: '去反光', sweep: '掃光'};
const SRC = {photo: '照片', sweep: '掃光影片', 'back-model': '背面模型', reference: '官方圖', TCGdex: '官方圖', compare: '上次掃描看到的'};
const AI_LABEL = {damage: '傷痕', dust_or_fibre: '灰塵或纖維', print: '正常印刷', glare: '反光', unsure: '看不出來'};
const STATE_ICON = {no10: 'cross', check: 'alert', clear: 'check', insufficient: 'question'};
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
const S = {r: null, face: null, view: 'original', marks: true, sel: null, ex: null, raked: false, adj: null,
  all: {stain: false}, cap: 'PSA', cmp: {}};
let timer = null;
const picked = {};
const cmpTried = {};                          // 每一筆只自動比一次（失敗了不要每次重畫都再試）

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

async function api(path, body) {
  const opt = body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
  let res;
  try {
    res = await fetch(path, opt);
  } catch (e) {
    throw {error: '連不上 Mac', advice: '確認手機和 Mac 在同一個 Wi-Fi，而且 Mac 上的程式還在跑'};
  }
  let j = null;
  try { j = await res.json(); } catch (e) { /* 不是 JSON */ }
  if (!res.ok) throw (j && j.error ? j : {error: '伺服器回了錯誤（' + res.status + '）', advice: '再試一次'});
  return j;
}

const fix = (v, n) => (v == null ? '—' : Number(v).toFixed(n));
const pct = (v) => Math.round(100 * v) + '%';
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const goTo = (el) => el && el.scrollIntoView({behavior: reduced() ? 'auto' : 'smooth', block: 'start'});
const cand = (r, f, id) => (((r.faces || {})[f] || {}).candidates || []).find((c) => c.id === id);
const imgUrl = (r, f, v) => '/api/scan/' + r.id + '/img/' + f + '_' + v + '.jpg?v=' + r.seconds;
const cropUrl = (r, name) => '/api/scan/' + r.id + '/crop/' + name + '?v=' + r.seconds;
const labelsOf = (r, f) => (r.labels || {})[f] || {};

function findCand(r, id, face) {
  // 原因裡的 id 可能沒有寫是哪一面（face = null）：兩面都找
  for (const f of face ? [face, 'front', 'back'] : ['front', 'back']) {
    const c = cand(r, f, id);
    if (c) return {face: f, id};
  }
  return null;
}

// 把一段文字裡的數字和英文（PSA 10、56.7 / 43.3、12-18 21:15）包成 .num，用數字字型排。只產生文字節點。
function numText(text) {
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
  return s;
}
// lab = 人標的（labels）：按了「是傷」的就照傷痕畫，和判定的算法一樣（grade：是傷的一定算）
const candGlyph = (c, lab) => (lab === 'damage' ? 'dmg' : c.class === 'damage' ? (c.score >= STRONG ? 'dmg' : 'weak') : (c.class === 'stain' ? 'stain' : 'unsure'));
const candWord = (c, lab) => (lab === 'damage' ? '你標了是傷' : c.class === 'damage' ? (c.score >= STRONG ? '疑似傷痕' : '疑似傷痕（弱）') : (c.class === 'stain' ? '疑似污漬' : '分不出來'));
const isStrong = (r, f, c) => labelsOf(r, f)[c.id] !== 'not' && (labelsOf(r, f)[c.id] === 'damage' || (c.class === 'damage' && c.score >= STRONG));
// PSA 卡況上限的字：新的是 cap_text（"7"、"≤5"），舊一點的 cap 本身就是字串
const capText = (pc) => (pc ? (pc.cap_text != null ? pc.cap_text : (pc.cap != null ? String(pc.cap) : null)) : null);

function tagChip(kind, text) {
  return h('span', {class: 'tchip t-' + kind}, glyph(kind), text);
}

function secHead(no, title, aside) {
  return h('header', {class: 'sec-head'}, h('span', {class: 'sec-no num'}, no), h('h2', {}, title), aside ? h('span', {class: 'sec-aside'}, numText(aside)) : null);
}

function meter(value) {
  // value 0–1；沒填滿的那一段是斜線（= 沒檢查到）
  const m = h('div', {class: 'meter', role: 'img', 'aria-label': pct(value)});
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
function stamp(state, text, small) {
  const box = svg('svg', {class: 'stamp-frame', viewBox: '0 0 100 40', preserveAspectRatio: 'none', 'aria-hidden': 'true'});
  if (state === 'no10') box.append(svg('rect', {x: 1.5, y: 1.5, width: 97, height: 37}));      // 內框在 CSS（.st-no10::after），不跟著拉伸
  else if (state === 'check') box.append(svg('path', {d: 'M9 1.5H91L98.5 9V31L91 38.5H9L1.5 31V9z'}));
  else if (state === 'clear') box.append(svg('rect', {x: 1.5, y: 1.5, width: 97, height: 37, rx: 18.5}));
  else box.append(svg('rect', {class: 'dash', x: 1.5, y: 1.5, width: 97, height: 37}));
  return h('div', {class: 'stamp st-' + state + (small ? ' small' : '')},
    box, h('span', {class: 'stamp-ico'}, icon(STATE_ICON[state] || 'question')), h('b', {}, numText(text)));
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
    limits: v.psa_limits || null,
    blockers: v.blockers || [], weak: v.weak || [], stains: v.stains || [],
    confidence: v.confidence,
  };
}

function headlineRest(vv) {
  // 章上已經寫了判定，標題就不再重複「上不了 PSA 10：」這一段
  const t = vv.headline;
  const rest = vv.state_text && t.startsWith(vv.state_text) ? t.slice(vv.state_text.length) : null;
  if (rest && rest.startsWith('：')) return rest.slice(1);
  if (rest && rest.startsWith('（')) return rest;
  return t;
}

// ---------------------------------------------------------------- 首頁（掃描）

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
      h('span', {}, h('b', {}, s ? '掃光已選' : '掃光影片'), h('small', {}, s ? s.name + '（' + (s.size / 1048576).toFixed(1) + ' MB）' : '3–5 秒，或第二張照片')));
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

function home() {
  const msg = h('div', {});
  const state = h('p', {class: 'start-state'});
  const bar = h('div', {class: 'meter plain', hidden: true}, h('i', {style: 'width:0%'}));
  const go = h('button', {class: 'btn ink wide', disabled: true}, '開始分析', icon('right'));
  const refresh = () => {
    const names = Object.keys(picked).map((k) => FACE[k.split('_')[0]] + (k.endsWith('_sweep') ? '掃光' : '照片'));
    go.disabled = !(picked.front || picked.back);
    state.textContent = names.length ? '已選：' + names.join('、') : '至少選一面的照片。只拍一面也可以分析。';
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
  put(app, h('div', {class: 'page home'},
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
        h('p', {}, h('b', {}, '建議加拍掃光影片。'), '慢慢轉動卡片，讓反光掃過整張卡。壓痕是光影，單張照片常常看不到。'))),
    h('div', {class: 'start'}, go, bar, state, msg)));
  refresh();
}

// ---------------------------------------------------------------- 等結果（計算中）

function progressView() {
  // 伺服器只給「現在這一步的文字」和秒數。看過的步驟留下來排成清單，照「正面：xxx」的冒號分組。
  const now = h('h1', {class: 'bench-now'}, '讀取中…');
  const secs = h('b', {class: 'num'}, '0');
  const list = h('div', {class: 'steps'});
  const face = h('b', {class: 'bench-face'});
  const seen = [];
  const draw = (current) => {
    const groups = {};
    seen.forEach((t) => { const i = t.indexOf('：'), g = i < 0 ? '' : t.slice(0, i), s = i < 0 ? t : t.slice(i + 1); (groups[g] = groups[g] || []).push([s, t !== current]); });
    let n = 0;
    put(list, Object.entries(groups).map(([g, items]) => h('div', {class: 'step-group'}, g ? h('h2', {class: 'label'}, g) : null,
      h('ol', {}, items.map(([s, done]) => h('li', {class: done ? 'done' : 'now'}, h('span', {class: 'num'}, String(++n).padStart(2, '0')), s, done ? icon('check') : h('i', {class: 'dot'})))))));
  };
  return {
    node: h('div', {class: 'page bench'},
      h('div', {class: 'label'}, '計算中'),
      h('div', {class: 'bench-top'},
        h('div', {class: 'proof small'}, h('div', {class: 'bench-card', 'aria-hidden': 'true'}, h('i', {class: 'rake loop'})), cropCorners()),
        h('div', {class: 'bench-clock'}, face, h('span', {class: 'bench-secs'}, secs, h('small', {}, '秒')))),
      now, list,
      h('p', {class: 'note'}, '這台 Mac 正在算：每一面約 5–10 秒，有掃光影片的話每段再加約 30 秒。可以先離開這一頁，結果會留在「紀錄」。')),
    step: (text, seconds) => {
      if (text && text !== '排隊中' && !seen.includes(text)) seen.push(text);   // 排隊不算一個步驟
      const i = (text || '').indexOf('：');
      now.textContent = i < 0 ? text : text.slice(i + 1);
      face.textContent = i < 0 ? '' : text.slice(0, i);
      secs.textContent = String(Math.round(seconds || 0));
      draw(text);
    },
    wait: (text) => { now.textContent = text; },               // 暫時連不上：只換大字，步驟和秒數留著
  };
}

function scanPage(id) {
  const view = progressView();
  put(app, view.node);
  const again = async () => {
    try {
      await api('/api/scan/' + id + '/start', {});
      scanPage(id);
    } catch (e) { put(app, h('div', {class: 'page'}, errBox(e))); }
  };
  let fails = 0;
  const tick = async () => {
    if (location.hash !== '#/scan/' + id) return;
    let st;
    try {
      st = await api('/api/scan/' + id);
      fails = 0;
    } catch (e) {
      if (++fails <= 10) {                                       // Wi-Fi 晃一下：每 3 秒自動再試，最多 30 秒，畫面不動
        view.wait('連不上 Mac，自動重試中（' + fails + '/10）');
        timer = setTimeout(tick, 3000);
        return;
      }
      put(app, h('div', {class: 'page pad'}, errBox(e), h('button', {class: 'btn line wide', onclick: () => scanPage(id)}, icon('refresh'), '再試一次')));
      return;
    }
    if (location.hash !== '#/scan/' + id) return;
    if (st.state === 'done') { show(st.result, true); return; }
    if (st.state === 'failed' || st.state === 'lost') {
      put(app, h('div', {class: 'page pad'}, errBox(st), h('button', {class: 'btn ink wide', onclick: again}, icon('refresh'), '重新計算')));
      return;
    }
    view.step(st.state === 'queued' ? '排隊中' : (st.step || '計算中'), st.seconds);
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
    if (!c || !c.ok) { out.push({face: f, missing: true, state: 'unk', over: 0, lim: lims[f]}); continue; }
    for (const axis of ['lr', 'tb']) {
      const a = axis === 'lr' ? c.left_pct : c.top_pct, sigma = c[axis + '_sigma'] || 0;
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

function zoneSkip(st) {
  // 和 grade.unchecked 同一條規則：一半以上被反光或閃膜擋住，或最外圈和背景分不開而且沒量到白邊
  return (st.judged_fraction != null && st.judged_fraction < 0.5) ? '反光或閃膜擋住'
    : (st.outer_unjudged_fraction > 0.5 && !st.whitened_mm) ? '最外圈和背景分不開' : null;
}

function zoneScore(d, zone, where) {
  return Math.max(0, ...(d.candidates || []).filter((c) => c.class === 'damage' && c.zone === zone && c.where === where).map((c) => c.score));
}

function cornerStatus(d) {
  // 四個角各自的檢查結果，畫在卡片外面的裁切記號上：dmg = 磨白分數 3 以上、weak = 分數不到 3、seen = 有一點白但沒列成候選、unk = 沒檢查、ok = 檢查了沒看到
  const out = {};
  for (const k of Object.keys(CORNER)) {
    const st = d.zones.corners[k], skip = zoneSkip(st), sc = zoneScore(d, 'corner', k);
    const k2 = skip ? 'unk' : (sc >= STRONG ? 'dmg' : (sc > 0 ? 'weak' : (st.whitened_mm > 0 ? 'seen' : 'ok')));
    out[k] = {k: k2, score: skip ? 0 : sc, text: CORNER[k] + '：' + (skip ? '沒檢查（' + skip + '）'
      : (sc > 0 ? '磨白 ' + fix(st.whitened_mm, 1) + ' mm，分數 ' + fix(sc, 1) : (st.whitened_mm > 0 ? '有一點白 ' + fix(st.whitened_mm, 1) + ' mm，沒列成候選' : '沒看到磨白')))};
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

function pinsLayer(r, d, f, at) {
  const pos = (p) => 'left:' + ((p[0] + 1) / VB_W * 100).toFixed(2) + '%;top:' + ((p[1] + 1) / VB_H * 100).toFixed(2) + '%';
  if (!S.marks || S.adj) return h('div', {class: 'pins'});
  const on = S.sel && S.sel.face === f ? S.sel.id : null, lab = labelsOf(r, f);
  return h('div', {class: 'pins', 'aria-hidden': 'true'}, (d.candidates || []).slice().reverse().map((c) =>
    h('span', {class: 'pin p-' + candGlyph(c, lab[c.id]) + (c.id === on ? ' sel' : '') + (lab[c.id] ? ' lab-' + lab[c.id] : ''), style: pos(at[c.id])}, h('i', {}, c.rank))));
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

function exhibitBox(r, f) {
  const d = r.faces[f];
  if (!d.views.includes(S.view)) S.view = 'original';
  const Z = {s: 1, x: 0, y: 0};
  const img = h('img', {src: imgUrl(r, f, S.view), alt: FACE[f] + '的卡片照片（' + (VIEW[S.view] || S.view) + '）', draggable: 'false'});
  const adj = svg('svg', {viewBox: '-1 -1 ' + VB_W + ' ' + VB_H, preserveAspectRatio: 'none', class: 'adj', 'aria-hidden': 'true'});
  const stage = h('div', {class: 'ex-stage'}, img);
  const rake = h('i', {class: 'rake', 'aria-hidden': 'true'});
  const box = h('div', {class: 'ex-box' + (S.view === 'sweep' ? ' view-sweep' : ''), role: 'group', 'aria-label': FACE[f] + '的卡片。點記號看那一個候選，兩指放大，點兩下放大或縮回。'}, stage, rake);
  const loupe = h('div', {class: 'loupe', hidden: true, 'aria-hidden': 'true'});
  const fitBtn = h('button', {class: 'ex-fit', 'aria-label': '看整張', onclick: () => fit()}, icon('fit'), '看整張');
  const cs = d.ok && d.zones ? cornerStatus(d) : null;
  const mount = h('div', {class: 'ex-mount'}, box, h('div', {class: 'ex-card-edge'}, cropCorners(cs)), loupe, fitBtn,
    cs ? h('span', {class: 'sr'}, Object.values(cs).map((x) => x.text).join('；')) : null);
  let lines = null, pins = null, at = {};
  const base = () => (box.clientWidth || 260) / VB_W;              // 沒放大時，螢幕上 1 mm 是幾個點
  const apply = () => {
    const bw = box.clientWidth, bh = box.clientHeight;
    Z.s = clamp(Z.s, 1, 16);
    if (Z.s <= 1.001) { Z.s = 1; Z.x = 0; Z.y = 0; } else {
      Z.x = clamp(Z.x, bw * 0.15 - bw * Z.s, bw * 0.85);
      Z.y = clamp(Z.y, bh * 0.15 - bh * Z.s, bh * 0.85);
    }
    stage.style.transform = 'translate(' + Z.x + 'px,' + Z.y + 'px) scale(' + Z.s + ')';
    stage.style.setProperty('--k', 1 / Z.s);
    stage.classList.toggle('near', Z.s >= 2.5);
    mount.classList.toggle('zoomed', Z.s > 1.01);
    if (S.adj && S.adj.face === f) adjLayer(d, adj, base() * Z.s); else adj.replaceChildren();
    box.style.touchAction = Z.s > 1.01 || S.adj ? 'none' : 'pan-y';   // 沒放大時讓手指可以從圖上把頁面往下滑
  };
  const draw = () => {
    at = pinLayout(d.candidates || [], base());
    const a = overlay(d, f, at, 1 / (base() * Z.s)), p = pinsLayer(r, d, f, at);
    if (lines) lines.replaceWith(a); else stage.append(a);
    if (pins) pins.replaceWith(p); else stage.append(p);
    if (!adj.parentNode) stage.append(adj);
    lines = a; pins = p;
    apply();
  };
  const glide = () => {
    if (reduced()) return;
    stage.classList.add('glide');
    clearTimeout(stage._t);
    stage._t = setTimeout(() => stage.classList.remove('glide'), 380);
  };
  const focus = (c) => {
    // 把這一個候選移到「卡片露出來的那一塊」（底部抽屜上面）的正中間，再放大
    const rect = box.getBoundingClientRect(), sh = document.querySelector('#sheet');
    const sheetTop = sh.hidden ? window.innerHeight : window.innerHeight - sh.offsetHeight;   // 用版面高度，不受抽屜滑進來的動畫影響
    const top = Math.max(rect.top, 0), bottom = Math.min(rect.bottom, sheetTop);
    const ok = bottom - top > 80;
    const visH = ok ? bottom - top : rect.height;
    const cy = (ok ? (top + bottom) / 2 : (rect.top + rect.bottom) / 2) - rect.top;
    const b = base();
    Z.s = clamp(Math.min(box.clientWidth, visH) / (Math.max(c.w_mm, c.h_mm, 2.5) * 6 * b), 2.5, 8);
    Z.x = box.clientWidth / 2 - (c.x_mm + 1) * b * Z.s;
    Z.y = cy - (c.y_mm + 1) * b * Z.s;
    // 角落的候選不要硬放在正中間：卡片的邊貼住看得到的那一塊的邊，不留一大片黑
    const wTop = top - rect.top, wBot = (ok ? bottom : rect.bottom) - rect.top;
    Z.x = clamp(Z.x, box.clientWidth - (W_MM + 1) * b * Z.s, -b * Z.s);
    Z.y = clamp(Z.y, wBot - (H_MM + 1) * b * Z.s, wTop - b * Z.s);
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
    for (const c of d.candidates || []) {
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
    loupe.hidden = false;
    loupe.style.left = clamp(fx - LOUPE / 2, 0, box.clientWidth - LOUPE) + 'px';
    loupe.style.top = (fy > LOUPE + 70 ? fy - LOUPE - 60 : fy + 60) + 'px';
    loupe.style.backgroundImage = 'url("' + imgUrl(r, f, S.view) + '")';
    loupe.style.backgroundSize = (VB_W * scale) + 'px ' + (VB_H * scale) + 'px';
    loupe.style.backgroundPosition = (LOUPE / 2 - (mm[0] + 1) * scale) + 'px ' + (LOUPE / 2 - (mm[1] + 1) * scale) + 'px';
  };
  const P = new Map();
  let moved = false, lastTap = 0, drag = null;
  box.addEventListener('pointerdown', (e) => {
    box.setPointerCapture(e.pointerId);
    P.set(e.pointerId, {x: e.clientX, y: e.clientY});
    moved = false;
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
      if (Z.s > 1.01) { Z.x += dx; Z.y += dy; }
      if (Math.abs(dx) + Math.abs(dy) > 2) moved = true;
    } else if (P.size === 2) {
      const o = [...P.entries()].find(([pid]) => pid !== e.pointerId)[1], rect = box.getBoundingClientRect();
      const d0 = Math.hypot(p.x - o.x, p.y - o.y), d1 = Math.hypot(e.clientX - o.x, e.clientY - o.y);
      const cx = (e.clientX + o.x) / 2 - rect.left, cy = (e.clientY + o.y) / 2 - rect.top;
      const s = clamp(Z.s * d1 / Math.max(d0, 1), 1, 16), k = s / Z.s;
      Z.x = cx - (cx - Z.x) * k + dx / 2; Z.y = cy - (cy - Z.y) * k + dy / 2; Z.s = s;
      moved = true;
    }
    p.x = e.clientX; p.y = e.clientY;
    apply();
  });
  const up = (e) => {
    if (!P.delete(e.pointerId)) return;
    if (drag) { drag = null; loupe.hidden = true; return; }
    if (moved) { if (!P.size) draw(); return; }
    if (P.size) return;
    const now = Date.now(), rect = box.getBoundingClientRect();
    const c = hit(e);
    if (c) { lastTap = 0; openSheet({face: f, id: c.id}); return; }
    if (now - lastTap < 320) { zoomTo(e.clientX - rect.left, e.clientY - rect.top, Z.s > 1.5 ? 1 : 4); lastTap = 0; return; }
    lastTap = now;
  };
  box.addEventListener('pointerup', up);
  box.addEventListener('pointercancel', up);
  img.addEventListener('load', () => {
    draw();
    if (!S.raked && !reduced()) { S.raked = true; rake.classList.add('go'); }  // 結果打開時，光從卡面掃過一次
  });
  setTimeout(draw, 0);

  // 卡片右邊的直排：標記開關＋各種圖
  const rail = h('div', {class: 'rail', role: 'tablist', 'aria-label': '換一張圖看', 'aria-orientation': 'vertical'});
  const drawRail = () => put(rail,
    h('button', {class: 'rail-marks' + (S.marks ? ' on' : ''), 'aria-pressed': S.marks ? 'true' : 'false', 'aria-label': S.marks ? '把記號關掉' : '把記號打開',
      onclick: () => { S.marks = !S.marks; drawRail(); draw(); }}, icon(S.marks ? 'eye' : 'eyeoff')),
    d.views.map((v) => h('button', {class: 'rail-v' + ((VIEW[v] || v).length > 2 ? ' long' : '') + (v === S.view ? ' on' : ''), role: 'tab', 'aria-selected': v === S.view ? 'true' : 'false', onclick: () => {
      S.view = v;
      box.classList.toggle('view-sweep', v === 'sweep');
      const next = new Image();
      next.onload = () => { img.src = next.src; img.alt = FACE[f] + '的卡片照片（' + (VIEW[v] || v) + '）'; };   // 先載好再換，位置和放大倍率不變
      next.src = imgUrl(r, f, v);
      drawRail(); drawHint();
    }}, h('span', {}, VIEW[v] || v))));
  const hint = h('p', {class: 'ex-hint'});
  const drawHint = () => {
    hint.textContent = S.view === 'sweep' ? '掃光：越紅越黃 = 表面在那裡有起伏；藍色 = 反光沒掃到或是閃膜，沒有檢查。這張圖上的傷痕記號改成白底。' : '';
    hint.hidden = S.view !== 'sweep';
  };
  drawRail(); drawHint();
  const legend = h('div', {class: 'ex-legend', 'aria-label': '記號的意思'},
    h('span', {}, glyph('dmg'), '傷痕'), h('span', {}, glyph('weak'), '很弱'), h('span', {}, glyph('stain'), '污漬'),
    h('span', {}, glyph('unsure'), '分不出'), h('span', {}, glyph('unk'), '沒檢查・反光'),
    h('span', {class: 'lg-row2'}, '四角外：紅＝磨白，數字是分數／勾＝沒看到／虛線＝沒檢查'));
  const node = h('div', {class: 'exhibit'}, h('div', {class: 'ex-row'}, mount, rail), hint, legend);
  return {node, draw, focus, fit, box, face: f};
}

// ---------------------------------------------------------------- 結果頁第一屏：名牌、判定章、卡片、一排結論

function chipsRow(r) {
  const vv = verdictOf(r), facts = centeringFacts(r), w = worstFact(facts);
  const nUnk = vv.modern ? vv.note_items.filter((n) => n.kind === 'unchecked').length : null;
  let still = null;
  if (r.compare && r.compare.faces) still = Object.values(r.compare.faces).reduce((n, x) => n + ((x.counts || {}).still || 0), 0);
  const aiN = Object.values(r.ai || {}).reduce((n, a) => n + ((a && a.verdicts) || []).length, 0);
  const g = r.grade || {};
  const psaCap = r.caps && r.caps.companies && r.caps.companies.PSA;
  // 和標題同一個順序：左/右、上/下（不是大的在前）
  const center = w ? (w.missing ? ['量不到', 'unk', 'k-unk'] : [fix(w.a, 1) + '/' + fix(100 - w.a, 1), ST_GLY[w.state], 'k-' + w.state, (w.axis === 'lr' ? '左右' : '上下')])
    : (psaCap ? ['最高 ' + psaCap.grade, null, ''] : ['—', 'unk', '']);
  const none = vv.state === 'insufficient';    // 照片不足：什麼都沒檢查，數字寫 0 會像「沒事」
  const items = [
    ['sec-center', '置中' + (center[3] ? '・' + FACE[w.face] + center[3] : ''), center[0], center[1], center[2]],
    ['sec-dmg', '傷痕', none ? '—' : vv.blockers.length, 'dmg', vv.blockers.length ? 'k-bad' : ''],
    ['sec-stain', '污漬・分不出', none ? '—' : vv.stains.length, 'stain', ''],
    ['sec-limits', '沒檢查', none ? '全部' : (nUnk == null ? '看註記' : nUnk), 'unk', nUnk === 0 && !none ? '' : 'k-unk'],
    ['sec-cmp', '和上一次比', still == null ? '—' : still + ' 還在', null, ''],
    ['sec-ai', 'AI 複判', aiN ? aiN + ' 個' : '沒送', null, ''],
    ['sec-grade', '實際分數', g.psa != null ? g.psa : '—', null, ''],
  ];
  return h('nav', {class: 'chips', 'aria-label': '結論，點了跳到那一段'}, items.map(([id, lab, val, gl, cls]) =>
    h('a', {class: 'chip ' + cls, href: '#' + id, onclick: (e) => { e.preventDefault(); goTo(document.querySelector('#' + id)); }},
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

function fitHero() {
  // 第一屏（名牌＋章＋卡片＋一排結論）要在一個畫面裡放得下：先用寬度算卡片，太高就把卡片縮小
  const hero = document.querySelector('.hero');
  if (!hero || S.adj) return;
  const mount = hero.querySelector('.ex-mount');
  const wide = window.innerWidth >= 900;
  let w = Math.min(window.innerWidth, 520) - 112;
  if (wide) w = Math.min(w, 408);
  hero.style.setProperty('--card-w', Math.round(w) + 'px');
  if (!mount) return;
  const over = hero.getBoundingClientRect().bottom + window.scrollY - window.innerHeight;
  if (over > 0) hero.style.setProperty('--card-w', Math.round(Math.max(170, w - over * 65 / 90)) + 'px');
}

function heroBox(r) {
  const vv = verdictOf(r), c = r.card || {};
  const faces = ['front', 'back'].filter((f) => r.faces[f]);
  const seg = h('div', {class: 'faceseg', role: 'tablist', 'aria-label': '看哪一面'});
  const exHost = h('div', {class: 'ex-host'});
  const foot = h('div', {class: 'hero-foot'});
  const drawSeg = () => put(seg, faces.length > 1 ? faces.map((f) => {
    const n = (r.faces[f].candidates || []).filter((x) => isStrong(r, f, x)).length;
    return h('button', {class: f === S.face ? 'on' : '', role: 'tab', 'aria-selected': f === S.face ? 'true' : 'false', 'aria-label': FACE[f] + '，' + n + ' 個明顯的傷痕候選', onclick: () => setFace(f)},
      FACE[f], h('span', {class: 'num'}, n));
  }) : faces.map((f) => h('span', {class: 'one'}, FACE[f])));
  const drawEx = () => {
    const d = r.faces[S.face];
    S.ex = d.located ? exhibitBox(r, S.face) : null;
    put(exHost, d.error ? errBox({error: FACE[S.face] + '：' + d.error, advice: d.advice}) : null, S.ex ? S.ex.node : null);
  };
  S.drawHero = () => { drawSeg(); drawEx(); put(foot, S.adj ? adjTools(r) : chipsRow(r)); fitHero(); if (S.ex) S.ex.draw(); };
  const rest = headlineRest(vv);
  const node = h('section', {class: 'hero', id: 'sec-top'},
    h('div', {class: 'rbar'},
      h('a', {class: 'btn sq', href: '#/history', 'aria-label': '回紀錄'}, icon('back')),
      h('div', {class: 'rbar-id'}, h('b', {class: 'cardname'}, c.name || '沒認到卡名'), h('span', {class: 'num'}, [c.number, '№ ' + r.id.slice(9)].filter(Boolean).join('  '))),
      seg),
    h('div', {class: 'verdict' + (vv.state ? '' : ' old')},
      vv.state ? stamp(vv.state, vv.state_text) : null,
      h('p', {class: 'headline'}, numText(rest))),
    heroNotes(r, vv),
    exHost, foot);
  drawSeg(); drawEx(); put(foot, S.adj ? adjTools(r) : chipsRow(r));
  return node;
}

function heroNotes(r, vv) {
  // 第一屏的兩行小字：照 PSA 文字的卡況上限（點了跳到 00）；照片本身不好時的提醒（點了跳到 07）
  const pc = vv.psa_condition, cap = capText(pc), jump = (sel) => (e) => { e.preventDefault(); goTo(document.querySelector(sel)); };
  const lines = [];
  if (pc && vv.state !== 'insufficient' && (cap || (pc.basis || []).length)) {
    lines.push(h('a', {class: 'hn cond', href: '#sec-why', onclick: jump('#sec-why')}, icon('info'),
      h('span', {}, cap ? '照 PSA 公布的文字，卡況最多到 ' : '照 PSA 公布的文字，卡況上不了 10，最多幾分推不出來', cap ? h('b', {class: 'num'}, 'PSA ' + cap) : null, '（置中另外算）')));
  }
  const low = Object.keys(r.faces).filter((f) => (r.faces[f].quality || {}).confidence === '低');
  const wide = Object.keys(r.faces).filter((f) => (r.faces[f].warnings || []).some((w) => w.includes('超廣角')));
  if (low.length || wide.length) {
    lines.push(h('a', {class: 'hn photo', href: '#sec-photo', onclick: jump('#sec-photo')}, icon('alert'),
      h('span', {}, [low.length ? low.map((f) => FACE[f]).join('、') + '照片可信度低' : null, wide.length ? wide.map((f) => FACE[f]).join('、') + '是超廣角拍的，小傷會比較糊' : null].filter(Boolean).join('；'))));
  }
  return lines.length ? h('div', {class: 'hero-notes'}, lines) : null;
}

function setFace(f) {
  if (f === S.face) return;
  Object.assign(S, {face: f, view: 'original', adj: null});
  S.drawHero();
}

// ---------------------------------------------------------------- 底部抽屜：一個候選

function findingOrder(r) {
  // 全部候選照判定的順序排：明顯的傷痕 → 很弱的 → 污漬和分不出來（兩面一起），沒列在判定裡的接在最後
  const vv = verdictOf(r), seen = new Set(), out = [];
  const add = (f, id) => { const k = f + '|' + id; if (!seen.has(k) && cand(r, f, id)) { seen.add(k); out.push({face: f, id}); } };
  [...vv.blockers, ...vv.weak, ...vv.stains].forEach((b) => add(b.face, b.id));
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

function cropBrackets(c) {
  // 放大圖左半格（原圖）上畫和卡片上一樣的青色角括號。右半格伺服器已經畫了洋紅色角標。
  // 小圖的範圍照 aijudge._crop 算：每邊多 3 mm、最多 16 mm、盡量留在卡片內。掃光切出來的小圖範圍不一樣，不畫。
  if (!/^左：(原圖|第二張照片)/.test(c.crop_text || '')) return null;
  const span = Math.min(Math.max(c.w_mm, c.h_mm) + 6, 16), cx = c.x_mm + 1, cy = c.y_mm + 1, lo = 0.2, hi = 1.8;
  const x0 = Math.min(Math.max(cx - span / 2, lo), Math.max(W_MM + hi - span, lo)), y0 = Math.min(Math.max(cy - span / 2, lo), Math.max(H_MM + hi - span, lo));
  const hw = c.w_mm / 2 + 0.4, hh = c.h_mm / 2 + 0.4;
  const X = (v) => (v - x0) / span, Y = (v) => (v - y0) / span;             // 左半格是 0–1（整張圖是 0–2 × 0–1）
  const a = X(cx - hw), b = X(cx + hw), t = Y(cy - hh), u = Y(cy + hh), lx = Math.min(0.1, (b - a) / 2), ly = Math.min(0.1, (u - t) / 2);
  const d = `M${a} ${t + ly}V${t}H${a + lx}M${b - lx} ${t}H${b}V${t + ly}M${b} ${u - ly}V${u}H${b - lx}M${a + lx} ${u}H${a}V${u - ly}`;
  const s = svg('svg', {class: 'brk', viewBox: '0 0 2 1', preserveAspectRatio: 'none', 'aria-hidden': 'true'});
  s.append(svg('path', {class: 'bk', d}), svg('path', {class: 'bc', d}));
  return s;
}

async function setLabel(key, value) {
  // 是傷／不是：存到伺服器，判定跟著重算；再按一次同一個 = 取消
  const r = S.r, cur = labelsOf(r, key.face)[key.id];
  try {
    const j = await api('/api/scan/' + r.id + '/label', {face: key.face, id: key.id, value: cur === value ? null : value});
    show(j.result);
    openSheet(key);
  } catch (e) { toast(e.error + (e.advice ? '：' + e.advice : '')); }
}

function openSheet(key) {
  const r = S.r, order = findingOrder(r), sh = document.querySelector('#sheet');
  const c = cand(r, key.face, key.id);
  if (!c) return;
  if (S.adj || key.face !== S.face) { S.adj = null; if (key.face !== S.face) { S.face = key.face; S.view = 'original'; } S.drawHero(); }
  S.sel = key;
  document.documentElement.classList.add('sheet-open');
  if (window.scrollY > 0) window.scrollTo(0, 0);                 // 抽屜打開時卡片要在上面露出來
  const f = key.face, i = order.findIndex((k) => k.face === f && k.id === key.id);
  const step = (n) => openSheet(order[(i + n + order.length) % order.length]);
  const ai = (((r.ai || {})[f] || {}).verdicts || []).find((x) => x.id === c.id), lab = labelsOf(r, f)[c.id], g = candGlyph(c, lab);
  const halves = /^左：(.+?)\s+右：(.+)$/.exec((c.crop_text || '').replace(/　/g, ' '));
  put(sh,
    h('div', {class: 'sh-head k-' + g},
      h('button', {class: 'btn sq', 'aria-label': '上一個', onclick: () => step(-1)}, icon('left')),
      h('span', {class: 'badge b-' + g}, h('i', {}, c.rank)),
      h('div', {class: 'sh-title'}, h('b', {}, c.where_zh), h('span', {}, FACE[f] + '・' + c.kind_zh)),
      h('span', {class: 'sh-pos num'}, (i + 1) + '/' + order.length),
      h('button', {class: 'btn sq', 'aria-label': '下一個', onclick: () => step(1)}, icon('right')),
      h('button', {class: 'btn sq', 'aria-label': '關掉', onclick: closeSheet}, icon('close'))),
    h('div', {class: 'sh-body'},
      h('div', {class: 'sh-top'},
        c.crop ? h('button', {class: 'shot', 'aria-label': '放大看這張圖', onclick: () => openModal(cropUrl(r, c.crop))},
          h('img', {src: cropUrl(r, c.crop), alt: FACE[f] + c.where_zh + '的放大圖'}), cropBrackets(c),
          halves ? [h('span', {class: 'crop-l'}, halves[1]), h('span', {class: 'crop-r'}, halves[2])] : null)
          : h('div', {class: 'shot none'}, '沒有放大圖'),
        h('div', {class: 'sh-score'},
          h('small', {}, '分數'), h('b', {class: 'num'}, fix(c.score, 1)), tagChip(g, candWord(c, lab)))),
      c.class === 'damage' ? scoreBar(c.score, true) : h('p', {class: 'note'}, '污漬和分不出來的點不算傷痕，分數只是和周圍差多少，沒有「3.0 算明顯」這條線。清潔後重拍還在的，才當成傷。'),
      h('dl', {class: 'kv'},
        h('dt', {}, '大小'), h('dd', {class: 'num'}, fix(c.w_mm, 1) + ' × ' + fix(c.h_mm, 1) + ' mm' + (c.size_mm ? '・長 ' + fix(c.size_mm, 1) + ' mm' : '')),
        h('dt', {}, '從哪裡看到'), h('dd', {}, (c.sources || []).map((s) => h('span', {class: 'tag'}, SRC[s] || s)),
          c.shots ? h('span', {class: 'tag'}, c.shots.length > 1 ? '兩張都看得到' : (c.shots[0] === 'A' ? '只有第一張看得到' : '只有第二張看得到')) : null),
        c.confidence ? [h('dt', {}, '可信度'), h('dd', {}, c.confidence, level(c.confidence))] : null,
        lab ? [h('dt', {}, '你標了'), h('dd', {}, lab === 'damage' ? '是傷' : '不是傷')] : null),
      h('ul', {class: 'factors'}, [c.strength_text, c.print_text, c.class !== 'damage' ? c.class_text : null].filter(Boolean).map((t) => h('li', {}, t))),
      ai ? h('div', {class: 'ai-say'}, icon('spark'), h('p', {}, h('b', {}, 'AI 的看法：' + (AI_LABEL[ai.label] || ai.label)), '（把握 ' + pct(ai.confidence) + '）' + (ai.reason ? '。' + ai.reason : '')))
        : h('a', {class: 'ai-say none', href: '#sec-ai', onclick: (e) => { e.preventDefault(); closeSheet(); goTo(document.querySelector('#sec-ai')); }},
          icon('spark'), h('p', {}, 'AI 還沒看過這一個。要看的話到「AI 複判」送出（可以不用）。'))),
    h('div', {class: 'sh-act'},
      h('button', {class: 'btn pick is' + (lab === 'damage' ? ' on' : ''), 'aria-pressed': lab === 'damage' ? 'true' : 'false', onclick: () => setLabel(key, 'damage')}, glyph('dmg'), '是傷'),
      h('button', {class: 'btn pick not' + (lab === 'not' ? ' on' : ''), 'aria-pressed': lab === 'not' ? 'true' : 'false', onclick: () => setLabel(key, 'not')}, icon('cross'), '不是')));
  sh.hidden = false;
  sh.setAttribute('aria-label', FACE[f] + ' #' + c.rank + ' ' + c.where_zh);
  requestAnimationFrame(() => { if (S.ex && S.ex.face === f && S.sel === key) S.ex.focus(c); });   // 抽屜在這一格之內就被關掉或換了一個，就不要再放大
  if (S.redrawLists) S.redrawLists();
}

function closeSheet() {
  const sh = document.querySelector('#sheet');
  if (sh.hidden) return;
  sh.hidden = true;
  put(sh);
  S.sel = null;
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
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') { closeSheet(); document.querySelector('#modal').hidden = true; } });

// ---------------------------------------------------------------- 00 為什麼

function reasonsSection(r) {
  const vv = verdictOf(r);
  const gly = {centering: 'unsure', damage: 'dmg', stain: 'stain', unchecked: 'unk'};
  const facts = centeringFacts(r);
  const jump = (sel) => goTo(document.querySelector(sel));
  const row = (x, i) => {
    const cf = worstFact(facts.filter((ff) => !x.face || ff.face === x.face));
    const kind = x.kind === 'centering' ? ST_GLY[(cf || {}).state || 'unk'] : (gly[x.kind] || 'unk');
    const first = (x.ids || []).map((id) => findCand(r, id, x.face)).find(Boolean);
    const go = (e) => {
      e.preventDefault();
      if (first) openSheet(first);
      else jump(x.kind === 'centering' ? '#sec-center' : (x.kind === 'stain' ? '#sec-stain' : (x.kind === 'damage' ? '#sec-dmg' : '#sec-limits')));
    };
    return h('a', {class: 'reason k-' + x.kind, href: '#', onclick: go},
      h('span', {class: 'reason-no num'}, String(i + 1).padStart(2, '0')), glyph(kind),
      h('span', {class: 'reason-main'}, h('b', {}, numText(x.text)), h('small', {}, first ? x.ids.length + ' 個記號・點了從第一個開始看，抽屜裡按下一個' : (x.kind === 'centering' ? '看置中' : '看沒檢查的地方'))),
      icon('chev', 'dim'));
  };
  const nUnk = vv.note_items.filter((n) => n.kind === 'unchecked').length;
  const q = Object.keys(r.faces).map((f) => FACE[f] + ' ' + ((r.faces[f].quality || {}).confidence || '—')).join('・');
  const pc = vv.psa_condition;
  const condBox = pc && vv.state !== 'insufficient' ? h('div', {class: 'cond'},
    h('h3', {class: 'label'}, '照 PSA 公布的分級文字（角、邊、表面，置中另外算）'),
    capText(pc) ? h('p', {class: 'cond-cap'}, '卡況最多到 ', h('b', {class: 'num'}, 'PSA ' + capText(pc)))
      : h('p', {class: 'cond-cap none'}, pc.basis && pc.basis.length ? '上不了 PSA 10，但最多到幾分推不出來' : '沒有確定的卡況問題，推不出上限'),
    pc.basis && pc.basis.length ? h('ul', {class: 'notes'}, pc.basis.map((t) => h('li', {}, t))) : null,
    pc.calibrated ? null : h('p', {class: 'note'}, '這是照文字推的，還沒有用真實送評的分數校正過，不是預測分數。')) : null;
  return h('section', {class: 'sec', id: 'sec-why'}, secHead('00', '為什麼', vv.state_text || null),
    vv.modern ? h('div', {class: 'reasons'}, vv.reasons.length ? vv.reasons.map(row) : h('p', {class: 'note pad'}, vv.reason))
      : h('div', {class: 'lim plain'}, h('p', {}, vv.reason), h('p', {class: 'note'}, '這一筆是舊版程式算的，沒有分成「上不了／要先確認／看不到阻礙」。按最下面的「重新計算這一筆」會照新的方式判。')),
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
  const parts = () => [h('div', {class: 'rf-card'}, h('img', {src: imgUrl(r, f, 'original'), alt: FACE[f] + '的卡片和量到的印刷框', loading: 'lazy'}), g.cloneNode(true)),
    lab('top', 'rf-t'), lab('bottom', 'rf-b'), lab('left', 'rf-l'), lab('right', 'rf-r')];
  // 點一下放大到整個螢幕，自己確認框線有沒有貼著印刷框
  return h('button', {class: 'regfig', 'aria-label': '放大看' + FACE[f] + '的印刷框', onclick: () => openModal(h('div', {class: 'regfig'}, parts()))},
    parts(), icon('fit', 'zoom-ico'));
}

function startAdjust(r, f) {
  const d = r.faces[f], m = d.centering_manual;
  closeSheet();
  Object.assign(S, {face: f, view: 'original', marks: true,
    adj: {face: f, corners: m ? m.corners_mm.map((p) => p.slice()) : [[0, 0], [W_MM, 0], [W_MM, H_MM], [0, H_MM]], lines: Object.assign({}, frameOf(d))}});
  window.scrollTo(0, 0);
  S.drawHero();
}

function centeringSection(r) {
  const facts = centeringFacts(r), lims = verdictOf(r).limits;
  const faceBlock = (f) => {
    const d = r.faces[f], a = d.centering, m = d.centering_manual, c = m || a, lim = lims ? lims[f] : null;
    const want = lim != null ? 'PSA 10 要 ' + lim + ' / ' + (100 - lim) + ' 以內' : '';
    const adjBtn = d.ok ? h('button', {class: 'btn line small', onclick: () => startAdjust(r, f)}, icon('frame'), '線不準？調整框線') : null;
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
        gauge(fct));
    };
    const notes = Object.entries((a && a.sides) || {}).filter(([, s]) => s.notes && s.notes.length);
    return h('div', {class: 'cface'},
      h('h3', {class: 'label'}, h('b', {}, FACE[f]), want ? h('span', {}, want) : null, h('span', {class: 'cconf'}, m ? '手動框線' : ['量測可信度 ' + a.confidence, level(a.confidence)])),
      h('div', {class: 'cface-row'}, regFigure(r, f), h('div', {class: 'axes'}, axisHead('tb'), axisHead('lr'))),
      axisGauge('tb'), axisGauge('lr'),
      h('p', {class: 'note'}, '青色細線 = 量到的印刷框；四邊的數字 = 邊框寬（mm）。紅色 = 這個方向不在範圍內或分不出來。點圖放大。'),
      m && a && a.ok ? h('p', {class: 'note'}, '判定用的是你手動拉的框線；自動量到的是 左右 ' + fix(a.left_pct, 1) + ' / ' + fix(a.right_pct, 1) + '、上下 ' + fix(a.top_pct, 1) + ' / ' + fix(a.bottom_pct, 1) + '。') : null,
      a && a.ok && a.confidence !== '高' && notes.length ? h('ul', {class: 'notes'}, notes.map(([k, s]) => s.notes.map((n) => h('li', {}, SIDE[k] + '邊：' + n)))) : null,
      adjBtn);
  };
  return h('section', {class: 'sec', id: 'sec-center'},
    secHead('01', '置中', lims ? '正面 ' + lims.front + '/' + (100 - lims.front) + '・背面 ' + lims.back + '/' + (100 - lims.back) : null),
    Object.keys(r.faces).filter((f) => r.faces[f].located).map(faceBlock),
    capsBox(r));
}

function capsBox(r) {
  if (!r.caps || !r.caps.companies) return null;
  if (!r.caps.companies[S.cap]) S.cap = Object.keys(r.caps.companies)[0];
  const detail = h('div', {class: 'cap-detail'});
  const num = (g) => String(g).split(' ')[0];
  const tiles = h('div', {class: 'caps', role: 'tablist'});
  const draw = () => {
    put(tiles, Object.entries(r.caps.companies).map(([name, c]) => h('button', {class: 'cap' + (name === S.cap ? ' on' : ''), role: 'tab', 'aria-selected': name === S.cap ? 'true' : 'false',
      onclick: () => { S.cap = name; draw(); }},
      h('span', {class: 'cap-co'}, name), h('b', {class: 'num'}, num(c.grade)),
      h('span', {class: 'cap-range'}, c.borderline ? num(c.worst_case) + '–' + num(c.best_case) : '確定'))));
    const c = r.caps.companies[S.cap];
    put(detail,
      h('p', {}, h('b', {}, S.cap + ' 置中最高 ' + c.grade), c.borderline ? '，在門檻邊緣（' + c.worst_case + ' ～ ' + c.best_case + '）' : ''),
      h('p', {class: 'note'}, c.verified === true ? '門檻是官方公布的。' : (c.verified === 'partial' ? '10 分的門檻是官方的，9 分以下是第三方整理的。' : '門檻是第三方整理的，官方沒有確認。')),
      c.source ? h('p', {class: 'note'}, '來源：' + c.source) : null,
      c.note ? h('p', {class: 'note'}, c.note) : null);
  };
  draw();
  return h('div', {class: 'capbox'}, h('h3', {class: 'label'}, '各家的置中上限・只看置中'), tiles, detail,
    (r.caps.assumed || []).length ? h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, r.caps.assumed.map((f) => FACE[f]).join('、') + '的置中沒有量到：上面的上限只看量到的那一面，不代表整張卡。')) : null);
}

// ---------------------------------------------------------------- 02 傷痕、03 污漬（清單，點一行打開抽屜）

function findRow(r, f, c) {
  const lab = labelsOf(r, f)[c.id], g = candGlyph(c, lab), on = S.sel && S.sel.face === f && S.sel.id === c.id;
  return h('button', {class: 'frow k-' + g + (on ? ' sel' : '') + (lab ? ' lab-' + lab : ''), onclick: () => openSheet({face: f, id: c.id})},
    h('span', {class: 'badge b-' + g}, h('i', {}, c.rank)),
    c.crop ? h('img', {class: 'thumb', src: cropUrl(r, c.crop), alt: '', loading: 'lazy'}) : h('span', {class: 'thumb'}),
    h('span', {class: 'frow-t'}, h('b', {}, FACE[f] + ' ' + c.where_zh), h('small', {}, c.kind_zh + '・' + (c.sources || []).map((s) => SRC[s] || s).join('、')),
      lab ? h('em', {}, lab === 'damage' ? '你標了：是傷' : '你標了：不是傷') : null),
    h('span', {class: 'frow-s'}, h('b', {class: 'num'}, fix(c.score, 1)), c.class === 'damage' ? scoreBar(c.score) : null));
}

function listSections(r) {
  const vv = verdictOf(r);
  const rows = (list) => list.map((b) => { const c = cand(r, b.face, b.id); return c ? findRow(r, b.face, c) : null; });
  const labs = Object.values(r.labels || {}).flatMap((o) => Object.values(o || {}));
  const nIs = labs.filter((x) => x === 'damage').length, nNot = labs.filter((x) => x === 'not').length;
  const unj = Object.keys(r.faces).map((f) => [f, (r.faces[f].unjudged || []).length]).filter(([, n]) => n);
  const stains = S.all.stain ? vv.stains : vv.stains.slice(0, 6);
  const none = vv.state === 'insufficient';    // 照片不足：什麼都沒找，數字寫 0 會像「檢查過、很乾淨」
  return [
    h('section', {class: 'sec', id: 'sec-dmg'}, secHead('02', '傷痕', none ? '沒有檢查' : vv.blockers.length + ' 明顯・' + vv.weak.length + ' 很弱'),
      h('p', {class: 'note'}, nIs + nNot ? '你標了：是傷 ' + nIs + ' 個・不是 ' + nNot + ' 個。' : '點一行看放大圖，按「是傷」或「不是」。分數 3.0 以上才算明顯。'),
      vv.blockers.length ? h('div', {class: 'flist'}, rows(vv.blockers)) : vv.state === 'insufficient' ? h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, '照片不足，沒有找傷痕。'), h('span', {}, '這不代表沒有傷：照上面的說明重拍再判。')))
        : h('div', {class: 'ok-box'}, glyph('ok'), h('span', {}, h('b', {}, '沒有找到明顯的傷痕候選。'), h('span', {}, '只代表檢查到的地方：沒檢查的列在「沒檢查」。'))),
      vv.weak.length ? [h('h3', {class: 'label sub'}, glyph('weak'), '很弱的（分數不到 3）'), h('div', {class: 'flist'}, rows(vv.weak))] : null),
    h('section', {class: 'sec', id: 'sec-stain'}, secHead('03', '污漬・分不出來', none ? '沒有檢查' : vv.stains.length + ' 處'),
      h('div', {class: 'advice'}, icon('drop'), h('p', {}, '這些不算傷痕：清潔後重拍，還在的才當成傷。')),
      vv.stains.length ? h('div', {class: 'flist'}, rows(stains)) : none ? h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, '照片不足，沒有找污漬。'), h('span', {}, '這不代表沒有污漬。')))
        : h('p', {class: 'note pad'}, '沒有疑似污漬或分不出來的點。'),
      vv.stains.length > 6 ? h('button', {class: 'btn line wide', onclick: () => { S.all.stain = !S.all.stain; S.redrawLists(); }},
        S.all.stain ? '只顯示前 6 個' : '顯示全部（還有 ' + (vv.stains.length - 6) + ' 個）') : null,
      unj.map(([f, n]) => h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, FACE[f] + '另外有 ' + n + ' 個候選落在反光區裡'), h('span', {}, '那裡判不了，沒有列出來，也不算沒事。')))))];
}

// ---------------------------------------------------------------- 04 沒檢查：註記、四角四邊的帳、掃光涵蓋

function ledger(r) {
  // 四個角、四條邊 × 兩面：磨白多長，或沒檢查
  const faces = Object.keys(r.faces).filter((f) => r.faces[f].ok && r.faces[f].zones);
  if (!faces.length) return h('p', {class: 'note'}, '沒有一面判成功，四個角、四條邊都沒有檢查。');
  const cell = (d, zone, k) => {
    const st = d.zones[zone][k], skip = zoneSkip(st), sc = zoneScore(d, zone === 'corners' ? 'corner' : 'edge', k);
    if (skip) return h('td', {class: 'skip'}, glyph('unk'), h('span', {}, '沒檢查'), h('small', {}, skip));
    if (!(st.whitened_mm > 0)) return h('td', {class: 'clear'}, glyph('ok'), h('span', {}, '沒看到'), st.judged_fraction != null && st.judged_fraction < 0.95 ? h('small', {}, '只看到 ' + pct(st.judged_fraction)) : null);
    if (!sc) return h('td', {class: 'seen'}, glyph('seen'), h('span', {class: 'num'}, fix(st.whitened_mm, 1) + ' mm'), h('small', {}, '沒列成候選'));
    return h('td', {class: sc >= STRONG ? 'found' : 'weak'}, glyph(sc >= STRONG ? 'dmg' : 'weak'), h('span', {class: 'num'}, fix(st.whitened_mm, 1) + ' mm'), h('small', {}, '分數 ' + fix(sc, 1)));
  };
  return [h('table', {class: 'ledger'},
    h('thead', {}, h('tr', {}, h('th', {}, '磨白長度'), faces.map((f) => h('th', {}, FACE[f])))),
    h('tbody', {},
      Object.keys(CORNER).map((k) => h('tr', {}, h('th', {}, CORNER[k]), faces.map((f) => cell(r.faces[f], 'corners', k)))),
      Object.keys(SIDE).map((k) => h('tr', {}, h('th', {}, SIDE[k] + '邊'), faces.map((f) => cell(r.faces[f], 'edges', k)))))),
    h('div', {class: 'legend lg-corner'}, h('b', {}, '卡片四角外的記號：'),
      h('span', {}, glyph('dmg'), '紅粗線＝磨白，數字是分數'), h('span', {}, glyph('ok'), '勾＝檢查了沒看到'),
      h('span', {}, glyph('seen'), '灰線＝有一點白，沒列成候選'), h('span', {}, glyph('unk'), '虛線＝沒檢查')),
    faces.map((f) => h('p', {class: 'note'}, FACE[f] + '粗糙區總面積 ' + fix(r.faces[f].zones.rough_area_mm2, 0) + ' mm²（和背面模型比；模型的卡還很少時只能參考）；反光區佔卡面 ' + fix(r.faces[f].glare_percent, 0) + '%。'))];
}

function limitsSection(r) {
  const vv = verdictOf(r), by = (k) => vv.note_items.filter((n) => n.kind === k);
  const group = (title, list, cls, ic) => (list.length ? h('div', {class: 'lim ' + cls}, h('h3', {}, ic, title), h('ul', {}, list.map((n) => h('li', {}, n.text)))) : null);
  const faces = Object.keys(r.faces);
  const sweepFor = (f) => {
    const d = r.faces[f], s = d.sweep;
    const bar = (name, val, note) => h('div', {class: 'cover'}, h('span', {class: 'cover-name'}, name), h('b', {class: 'num'}, pct(val)), meter(val), note ? h('small', {}, note) : null);
    if (s && !s.ok) return errBox({error: FACE[f] + '掃光：' + s.error});
    if (s) {
      const q = s.quality || {};
      return h('div', {class: 'cov'}, h('h4', {}, FACE[f], h('small', {}, '用了 ' + s.frames_used + ' 格' + (q.frames_total ? '（共 ' + q.frames_total + ' 格）' : ''))),
        q.swept_fraction != null ? bar('反光掃過卡面', q.swept_fraction, q.foil_fraction > 0.005 ? '其餘是閃膜或被擋住，掃光判不了' : null) : null,
        q.checkable_fraction != null ? bar('判得了壓痕的地方', q.checkable_fraction, '只有沒印刷圖案的地方判得了') : null,
        s.swept_text ? h('p', {class: 'note'}, s.swept_text) : null,
        (s.warnings || []).length ? h('ul', {class: 'notes'}, s.warnings.map((w) => h('li', {}, w))) : null);
    }
    if (d.shots > 1) return h('p', {class: 'note'}, FACE[f] + '用了兩張照片一起判，清單裡會寫每個候選是哪一張看得到的。');
    return h('div', {class: 'unk-box'}, glyph('unk'), h('span', {}, h('b', {}, FACE[f] + '沒有掃光影片'), h('span', {}, '壓痕是光影，只有一張照片時看不到，不能排除。')));
  };
  return h('section', {class: 'sec', id: 'sec-limits'}, secHead('04', '沒檢查', vv.state === 'insufficient' ? '全部沒檢查' : (vv.modern ? by('unchecked').length + ' 項' : null)),
    h('p', {class: 'note'}, '這些地方機器沒有看，或看了判不了。沒檢查不等於沒問題。'),
    group('沒檢查', by('unchecked'), 'unk', glyph('unk')),
    group('註記（舊版結果，沒有分類；裡面有沒檢查的地方）', by('old'), 'unk', glyph('unk')),
    h('div', {class: 'panel'}, h('h3', {class: 'label'}, '四個角、四條邊'), ledger(r)),
    h('div', {class: 'panel', id: 'sec-sweep'}, h('h3', {class: 'label'}, '掃光涵蓋・斜線 = 沒檢查到'), faces.map(sweepFor)),
    group('還要做的事', by('todo'), 'plain', icon('drop')),
    group('其他', by('other'), 'plain', icon('info')),
    vv.modern ? h('div', {class: 'lim plain'}, h('h3', {}, icon('info'), '這個判定怎麼來的'), h('p', {}, vv.reason)) : null);
}

// ---------------------------------------------------------------- 05 和上一次比（伺服器的比對資料）

function cmpGlyph(status) {
  return h('span', {class: 'cmp-ico c-' + status}, icon(CMP[status][2]));
}

function compareSection(r) {
  const cmp = r.compare;
  const body = h('div', {}, h('p', {class: 'note'}, '讀取中…'));
  const sec = h('section', {class: 'sec', id: 'sec-cmp'}, secHead('05', '和上一次比', cmp && cmp.with_created ? cmp.with_created.slice(5, 16) : null), body);
  const run = async (other) => {
    put(body, h('p', {class: 'note'}, '比對中…（幾秒鐘）'));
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
    const todo = items.filter((i) => i.status === 'still' && i.class !== 'damage');
    const half = (label) => h('span', {class: 'cmp-half'}, label);
    const item = (i) => {
      const key = i.new && cand(r, f, i.new) ? {face: f, id: i.new} : null;
      return h('article', {class: 'cmp c-' + i.status},
        i.crop ? h('button', {class: 'cmp-pair', 'aria-label': '放大看上次和這次', onclick: () => openModal('/api/scan/' + r.id + '/crop/' + i.crop + '?v=' + encodeURIComponent(cmp.at || ''))},
          h('img', {src: '/api/scan/' + r.id + '/crop/' + i.crop + '?v=' + encodeURIComponent(cmp.at || ''), alt: '上次和這次的放大圖', loading: 'lazy'}),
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
      c.created + (c.card && (c.card.name || c.card.number) ? '　' + [c.card.name, c.card.number].filter(Boolean).join(' ') : '') + (c.same ? '（同一張卡）' : ''))));
    const pick = choices.length ? h('div', {class: 'cmp-pick'}, sel, h('button', {class: 'btn line small', onclick: () => run(sel.value)}, cmp ? '改和這一筆比' : '和這一筆比')) : null;
    if (!cmp) {
      put(body, h('p', {class: 'note'}, choices.length ? '這張卡以前有沒有掃過，機器認不出來（正面的卡號沒認到，或只拍了背面）。是同一張卡的話，自己挑一筆來比：' : '沒有更早的掃描可以比。'), pick);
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
    if (!cmp && j.choices.length && j.choices[0].same && !cmpTried[r.id]) { cmpTried[r.id] = true; run(); return; }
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
      btn.disabled = true; btn.textContent = 'AI 判讀中…（最多 2 分鐘）';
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
  return h('section', {class: 'sec', id: 'sec-photo'}, secHead('07', '照片', null),
    photo.length ? h('ul', {class: 'notes'}, photo.map((n) => h('li', {}, n.text))) : null,
    faces.map((f) => {
      const d = r.faces[f], ref = d.reference || {}, bm = d.back_model, idn = d.identify || {};
      const warn = (d.warnings || []).concat((d.quality || {}).warn || []);
      return h('div', {class: 'pface'},
        h('h3', {class: 'label'}, h('b', {}, FACE[f]), d.quality && d.quality.confidence ? h('span', {}, '照片可信度 ' + d.quality.confidence) : null),
        !d.located || d.error ? errBox({error: FACE[f] + '：' + (d.error || '找不到卡片'), advice: d.advice}) : null,
        warn.length ? h('ul', {class: 'warn'}, warn.map((w) => h('li', {}, icon('alert'), h('span', {}, w)))) : h('p', {class: 'note'}, '這一面的照片沒有警告。'),
        h('details', {class: 'fold'}, h('summary', {}, '照片資訊和參考比對', icon('down')),
          h('dl', {class: 'kv'}, (d.photo_info || []).map(([k, val]) => [h('dt', {}, k), h('dd', {}, val)])),
          h('p', {class: 'note'}, ref.source ? '參考：' + (SRC[ref.source] || ref.source) + (ref.align ? '，印刷對齊誤差 ' + fix(ref.align.residual_mm, 3) + ' mm' : '') : '這一面沒有可以比的參考。'),
          (ref.notes || []).map((n) => h('p', {class: 'note'}, n)),
          idn.name || idn.number ? h('p', {class: 'note'}, '認到的卡：' + [idn.name, idn.number].filter(Boolean).join(' ')) : null,
          d.rotated180 ? h('p', {class: 'note'}, '照片裡的卡片是上下顛倒的，已經轉正再量。') : null,
          bm ? h('p', {class: 'note'}, bm.added ? '這張背面已加進背面模型（現在 ' + bm.samples + ' 張照片、' + bm.cards + ' 張不同的卡）。' : '沒有加進背面模型：' + bm.why) : null));
    }));
}

// ---------------------------------------------------------------- 08 實際分數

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
        scan.grade = (j && j.result && j.result.grade) || {psa: g.psa, company: g.company || '', cert: cert.value.trim()};
        msg.textContent = '已存';
      } catch (e) { msg.textContent = e.error + (e.advice ? '：' + e.advice : ''); }
    }}, '存')),
    msg);
}

// ---------------------------------------------------------------- 結果頁：組起來

function show(r, fresh) {
  S.r = r;
  const faces = ['front', 'back'].filter((f) => r.faces[f]);
  const vv = verdictOf(r);
  if (fresh) Object.assign(S, {face: null, view: 'original', sel: null, adj: null, all: {stain: false}, cmp: {}});
  // 第一眼看最嚴重的那一面：第一個原因在哪一面就先看哪一面
  const first = (vv.reasons[0] || {}).face;
  const most = faces.filter((f) => r.faces[f].located).sort((a, b) =>
    (r.faces[b].candidates || []).filter((c) => isStrong(r, b, c)).length - (r.faces[a].candidates || []).filter((c) => isStrong(r, a, c)).length)[0];
  if (!S.face || !r.faces[S.face]) S.face = first && r.faces[first] && r.faces[first].located ? first : (most || faces[0]);
  const listHost = h('div', {});
  S.redrawLists = () => put(listHost, listSections(r));
  document.body.classList.add('on-result');
  put(app, h('div', {class: 'page report'},
    heroBox(r),
    reasonsSection(r), centeringSection(r), listHost, limitsSection(r), compareSection(r), aiSection(r), photoSection(r),
    h('section', {class: 'sec', id: 'sec-grade'}, secHead('08', '實際分數', '送評回來以後填'), gradeForm(r),
      h('p', {class: 'note'}, '這個分數就是以後用來校正判定的答案。分數 1–10，每 0.5 一格。')),
    h('div', {class: 'foot-act'},
      h('button', {class: 'btn line wide', onclick: async (e) => {
        try { await api('/api/scan/' + r.id + '/start', {}); scanPage(r.id); } catch (err) { e.target.closest('.foot-act').prepend(errBox(err)); }
      }}, icon('refresh'), '重新計算這一筆'),
      h('a', {class: 'btn line wide', href: '#/'}, icon('camera'), '掃描下一張'),
      h('p', {class: 'note'}, '這不是預測分數。「看不到阻礙」的意思是：這幾張照片裡，機器找不到會擋住 10 分的東西。'))));
  S.redrawLists();
  fitHero();
  if (S.ex) S.ex.draw();
}

// ---------------------------------------------------------------- 紀錄

async function historyPage() {
  put(app, h('div', {class: 'page'}, h('p', {class: 'note pad'}, '讀取中…')));
  let scans;
  try { scans = (await api('/api/history')).scans; } catch (e) { put(app, h('div', {class: 'page pad'}, errBox(e), h('button', {class: 'btn line wide', onclick: historyPage}, icon('refresh'), '再試一次'))); return; }
  const item = (s) => {
    const extra = h('div', {class: 'hist-extra'});
    const name = s.card && (s.card.name || s.card.number) ? s.card.name || s.card.number : (s.status === 'pending' ? '還沒算完' : '沒認到卡名');
    const g = s.grade || {};
    const main = [
      h('span', {class: 'hist-thumb'}, s.thumb ? h('img', {src: '/api/scan/' + s.id + '/img/' + s.thumb + '_thumb.jpg', alt: '', loading: 'lazy'}) : null),
      h('span', {class: 'hist-text'},
        h('span', {class: 'hist-top'}, h('b', {class: 'cardname'}, name), s.card && s.card.name && s.card.number ? h('span', {class: 'num'}, s.card.number) : null,
          h('span', {class: 'num time'}, (s.created || '').slice(11, 16))),
        s.state && s.state_text ? stamp(s.state, s.state_text, true) : null,
        h('span', {class: 'hist-line'}, numText(s.headline || (s.status === 'pending' ? '上傳了照片，但還沒有結果。點「更多」可以刪掉。' : '沒有結果'))),
        h('span', {class: 'hist-meta'}, (s.faces || []).map((f) => FACE[f]).join('＋')))];
    const del = h('button', {class: 'btn line bad wide', onclick: async () => {
      if (!confirm('刪掉這一筆？照片和結果都會刪掉，救不回來。')) return;
      try { await api('/api/scan/' + s.id + '/delete', {}); toast('已刪掉'); historyPage(); } catch (e) { del.after(errBox(e)); }
    }}, icon('trash'), '刪除這一筆');
    return h('article', {class: 'hist'},
      h('a', {class: 'hist-main', href: '#/scan/' + s.id}, main),
      h('div', {class: 'hist-foot'},
        s.status !== 'done' ? h('span', {}) : (g.psa != null
          ? h('button', {class: 'graded', 'aria-label': '改實際分數', onclick: () => put(extra, extra.firstChild ? null : gradeForm(s, true))}, h('small', {}, g.company || '實際'), h('b', {class: 'num'}, g.psa), g.cert ? h('span', {class: 'num'}, '№ ' + g.cert) : null)
          : h('button', {class: 'btn line small', onclick: () => put(extra, extra.firstChild ? null : gradeForm(s, true))}, '填實際分數')),
        h('button', {class: 'btn sq', 'aria-label': '更多（刪除）', onclick: () => put(extra, extra.firstChild ? null : del)}, icon('more', 'dots'))),
      extra);
  };
  const days = {};
  for (const s of scans) { const day = (s.created || '').slice(0, 10) || '還沒算完'; (days[day] = days[day] || []).push(s); }
  const graded = scans.filter((s) => (s.grade || {}).psa != null).length;
  put(app, h('div', {class: 'page'},
    h('header', {class: 'masthead small'}, h('div', {class: 'brand'}, icon('reg'), 'TCG 預評'),
      h('h1', {}, '紀錄'), h('p', {class: 'counts'}, h('span', {}, h('b', {class: 'num'}, scans.length), '次掃描'), h('span', {}, h('b', {class: 'num'}, graded), '筆填了實際分數'))),
    h('a', {class: 'csv', href: '/api/export.csv', download: ''},
      icon('download'), h('span', {}, h('b', {}, '匯出 CSV'), h('small', {}, '每次掃描的數字 + 你填的分數')), icon('chev', 'dim')),
    scans.length ? Object.entries(days).map(([day, list]) => h('section', {class: 'day'},
      h('h2', {class: 'day-head'}, /^\d/.test(day) ? [h('span', {class: 'num'}, day.slice(5).replace('-', '·')), h('small', {class: 'num'}, day.slice(0, 4))] : day), list.map(item)))
      : h('p', {class: 'note pad'}, '還沒有掃描紀錄。')));
}

// ---------------------------------------------------------------- 換頁

function route() {
  clearTimeout(timer);
  closeSheet();
  Object.assign(S, {ex: null, raked: false, adj: null, drawHero: null, redrawLists: null});
  document.body.classList.remove('on-result');
  const hash = location.hash;
  const m = hash.match(/^#\/scan\/([0-9a-f-]+)$/);
  document.querySelector('#nav-home').classList.toggle('on', !m && hash !== '#/history');
  document.querySelector('#nav-history').classList.toggle('on', hash === '#/history' || !!m);
  window.scrollTo(0, 0);
  if (m) scanPage(m[1]);
  else if (hash === '#/history') historyPage();
  else home();
}
let rsz = null;
window.addEventListener('resize', () => { clearTimeout(rsz); rsz = setTimeout(() => { fitHero(); if (S.ex) S.ex.draw(); }, 120); });
window.addEventListener('hashchange', route);
route();
