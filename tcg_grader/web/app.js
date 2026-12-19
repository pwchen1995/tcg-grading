'use strict';
// 手機頁面：首頁（選照片）→ 結果頁（判定、卡片圖、置中、傷痕清單）→ 紀錄。
// 所有從伺服器來的文字都用 textContent 放進頁面，不組 HTML 字串。

const FACE = {front: '正面', back: '背面'};
const SIDE = {left: '左', right: '右', top: '上', bottom: '下'};
const CORNER = {TL: '左上角', TR: '右上角', BR: '右下角', BL: '左下角'};
const VIEW = {original: '原圖', deltaE: '色差', tophat: '細節', relief: '浮雕', roughness: '粗糙度', sweep: '掃光', albedo: '去反光'};
const SRC = {photo: '照片', sweep: '掃光影片', 'back-model': '背面模型', reference: '官方圖'};
const AI_LABEL = {damage: '傷痕', dust_or_fibre: '灰塵或纖維', print: '正常印刷', glare: '反光', unsure: '看不出來'};
const W_MM = 63, H_MM = 88, VB_W = 65, VB_H = 90;
const DRAG_GAIN = 0.25;   // 調整框線時，線只走手指的 1/4（放大鏡是 4 倍，看起來剛好跟著手指）
const LOUPE = 132, LOUPE_ZOOM = 4;

const app = document.querySelector('#app');
const S = {r: null, face: null, view: 'original', marks: true, all: false, sel: null, adj: null, z: {s: 1, x: 0, y: 0}};
let timer = null;
const picked = {};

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

function errBox(e) {
  return h('div', {class: 'err'}, h('b', {}, e && e.error ? e.error : String(e)), e && e.advice ? h('p', {}, e.advice) : null);
}

const fix = (v, n) => (v == null ? '—' : Number(v).toFixed(n));

// ---------------------------------------------------------------- 首頁

function slotBox(face, refresh) {
  const pick = (slot, accept, label, cls) => {
    const name = h('div', {class: 'name'}, picked[slot] ? picked[slot].name : '還沒選');
    const input = h('input', {type: 'file', accept});
    input.addEventListener('change', () => {
      const f = input.files[0];
      if (f) {
        picked[slot] = f;
        name.textContent = f.name + '（' + (f.size / 1048576).toFixed(1) + ' MB）';
      }
      refresh();
    });
    return [h('label', {class: 'btn ' + cls}, label, input), name];
  };
  return h('div', {class: 'box slot'}, h('b', {}, FACE[face]),
    pick(face, 'image/*', '選照片或拍照', ''),
    pick(face + '_sweep', 'video/*,image/*', '掃光影片（3–5 秒）或第二張照片', 'blue'),
    h('div', {class: 'dim'}, '建議加拍掃光影片：慢慢轉動卡片，讓反光掃過整張卡。壓痕是光影，單張照片常常看不到。'));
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
  const bar = h('progress', {max: 1, value: 0, hidden: true});
  const go = h('button', {disabled: true}, '開始分析');
  const refresh = () => { go.disabled = !(picked.front || picked.back); };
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
    try {
      const {id} = await api('/api/scan', {});
      for (const slot of slots) {
        const what = FACE[slot.split('_')[0]] + (slot.endsWith('_sweep') ? '的掃光影片／第二張' : '照片');
        await upload(id, slot, picked[slot], (p) => {
          bar.value = p;
          msg.textContent = '上傳' + what + ' ' + Math.round(p * 100) + '%';
        });
      }
      await api('/api/scan/' + id + '/start', {});
      for (const k of slots) delete picked[k];
      location.hash = '#/scan/' + id;
    } catch (e) {
      put(msg, errBox(e));
      bar.hidden = true;
      refresh();
    }
  });
  put(app, 
    h('p', {class: 'dim'}, '拍法：iPhone 內建相機、48MP、1x 主鏡頭，卡片佔畫面大半、四邊外面留一點背景；從相簿選的時候大小選「實際大小」。只拍一面也可以分析。'),
    slotBox('front', refresh), slotBox('back', refresh), go, bar, msg);
  refresh();
}

// ---------------------------------------------------------------- 等結果

function scanPage(id) {
  const step = h('p', {class: 'center'}, '計算中…');
  put(app, h('div', {class: 'spin'}), step,
    h('p', {class: 'center dim'}, '這台 Mac 正在算：每一面約 5–10 秒，有掃光影片的話每段再加約 30 秒。可以先離開這一頁，結果會留在「紀錄」。'));
  const again = async () => {
    try {
      await api('/api/scan/' + id + '/start', {});
      scanPage(id);
    } catch (e) { put(app, errBox(e)); }
  };
  const tick = async () => {
    if (location.hash !== '#/scan/' + id) return;
    let st;
    try {
      st = await api('/api/scan/' + id);
    } catch (e) {
      put(app, errBox(e), h('button', {class: 'sec', onclick: () => scanPage(id)}, '再試一次'));
      return;
    }
    if (st.state === 'done') { show(st.result, true); return; }
    if (st.state === 'failed' || st.state === 'lost') {
      put(app, errBox(st), h('button', {onclick: again}, '重新計算'));
      return;
    }
    step.textContent = (st.state === 'queued' ? '排隊中' : '計算中：' + (st.step || '')) + '（' + Math.round(st.seconds) + ' 秒）';
    timer = setTimeout(tick, 1000);
  };
  tick();
}

// ---------------------------------------------------------------- 結果頁

function show(r, fresh) {
  S.r = r;
  const faces = ['front', 'back'].filter((f) => r.faces[f]);
  if (fresh) Object.assign(S, {face: null, view: 'original', all: false, sel: null, adj: null, z: {s: 1, x: 0, y: 0}});
  if (!S.face || !r.faces[S.face]) S.face = faces.find((f) => r.faces[f].located) || faces[0];
  const v = r.verdict;
  const card = r.card && (r.card.name || r.card.number) ? '卡片：' + [r.card.name, r.card.number].filter(Boolean).join(' ') : null;
  const tabs = faces.length > 1 ? h('div', {class: 'tabs'}, faces.map((f) => h('button', {
    class: 'sec' + (f === S.face ? ' on' : ''),
    onclick: () => { Object.assign(S, {face: f, view: 'original', sel: null, adj: null, z: {s: 1, x: 0, y: 0}}); show(S.r); },
  }, FACE[f]))) : null;
  put(app, 
    h('div', {class: 'banner ' + v.code + (v.borderline ? ' edge' : '')}, h('h1', {}, v.headline), h('div', {}, v.reason), card ? h('div', {class: 'dim'}, card) : null,
      h('ul', {}, v.notes.map((n) => h('li', {}, n)))),
    capsBox(r), tabs, faceSection(r, S.face), gradeForm(r),
    h('button', {class: 'sec', onclick: async () => {
      try { await api('/api/scan/' + r.id + '/start', {}); scanPage(r.id); } catch (e) { app.prepend(errBox(e)); }
    }}, '重新計算這一筆'));
}

function capsBox(r) {
  if (!r.caps) return null;
  const rows = Object.entries(r.caps.companies).map(([name, c]) => h('tr', {},
    h('td', {}, name), h('td', {}, h('b', {}, c.grade)),
    h('td', {class: 'dim'}, [c.borderline ? '在門檻邊緣（' + c.worst_case + ' ～ ' + c.best_case + '）' : '', c.verified === true ? '' : (c.verified === 'partial' ? '10 分的門檻是官方的，9 分以下是第三方整理的' : '門檻是第三方整理的，官方沒有確認')].filter(Boolean).join('；'))));
  return h('details', {}, h('summary', {}, '各家的置中上限（只看置中，PSA ' + r.caps.companies.PSA.grade + '）'),
    h('table', {}, h('tr', {}, h('th', {}, '公司'), h('th', {}, '置中最高'), h('th', {}, '')), rows),
    r.caps.assumed.length ? h('p', {class: 'dim'}, r.caps.assumed.map((f) => FACE[f]).join('、') + '的置中沒有量到：上面的上限只看量到的那一面，不代表整張卡。') : null);
}

function faceSection(r, f) {
  const d = r.faces[f];
  if (!d.located) return [errBox({error: FACE[f] + '：' + d.error, advice: d.advice}), infoBox(d)];
  const out = [];
  if (d.error) out.push(errBox({error: FACE[f] + '：' + d.error, advice: d.advice}));
  out.push(viewerBox(r, f));
  if (!d.ok) return out.concat(infoBox(d));
  if (d.warnings.length || d.quality.warn.length) {
    out.push(h('ul', {class: 'notes'}, d.warnings.concat(d.quality.warn).map((w) => h('li', {}, w))));
  }
  out.push(centeringBox(d), zoneBox(d), sweepBox(d), candBox(r, f), aiBox(r, f), refBox(d), infoBox(d));
  return out;
}

function infoBox(d) {
  return h('details', {}, h('summary', {}, '照片資訊'),
    h('table', {}, (d.photo_info || []).map(([k, v]) => h('tr', {}, h('td', {class: 'dim'}, k), h('td', {}, v)))));
}

// ---------------------------------------------------------------- 卡片圖 + 疊在上面的線

function glarePath(grid) {
  let p = '';
  grid.forEach((row, y) => {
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

function glareLabel(grid) {
  // 「反光區」三個字放哪：找每一列最長的一段反光，取最長的那幾列的中間那一列；不到 8 mm 寬就不寫字（只留顏色）
  const runs = [];
  grid.forEach((row, y) => {
    let best = [0, 0];
    for (let x = 0; x < row.length; x++) {
      if (!row[x]) continue;
      let x2 = x;
      while (x2 < row.length && row[x2]) x2++;
      if (x2 - x > best[0]) best = [x2 - x, x];
      x = x2;
    }
    runs.push([best[0], best[1], y]);
  });
  const longest = Math.max(...runs.map((r) => r[0]));
  if (longest < 8) return null;
  const good = runs.filter((r) => r[0] >= 0.8 * longest);
  const [n, x0, y] = good[Math.floor(good.length / 2)];
  return [Math.min(Math.max(x0 + n / 2, 14), W_MM - 14), y + 1];
}

function frameOf(d) {
  // 印刷框四條線的位置（卡片 mm）：手動的、自動的、或都沒有時先放在離邊 3 mm
  const m = d.centering_manual;
  if (m) return m.lines_mm;
  const q = d.frame_quad;
  if (q) return {left: (q[0][0] + q[3][0]) / 2, right: (q[1][0] + q[2][0]) / 2, top: (q[0][1] + q[1][1]) / 2, bottom: (q[2][1] + q[3][1]) / 2};
  return {left: 3, right: W_MM - 3, top: 3, bottom: H_MM - 3};
}

function overlay(d, f) {
  const g = svg('svg', {viewBox: '-1 -1 ' + VB_W + ' ' + VB_H, preserveAspectRatio: 'none'});
  if (!S.marks) return g;
  const pts = (list) => list.map((p) => p[0] + ',' + p[1]).join(' ');
  const man = d.centering_manual;
  if (d.ok && !S.adj) {
    const path = glarePath(d.zones.glare_grid);
    if (path) {
      g.append(svg('path', {class: 'glare', d: path}));
      const at = glareLabel(d.zones.glare_grid);
      if (at) g.append(svg('text', {class: 'num', x: at[0], y: at[1]}, '反光區，這裡判不了'));
    }
  }
  if (!S.adj) {
    g.append(svg('polygon', {class: 'edge' + (man ? ' faint' : ''), points: pts(d.outline)}));
    if (d.frame_quad) g.append(svg('polygon', {class: 'frame' + (man ? ' faint' : ''), points: pts(d.frame_quad)}));
    if (man) {
      const l = man.lines_mm;
      g.append(svg('polygon', {class: 'edge man', points: pts(man.corners_mm)}));
      g.append(svg('rect', {class: 'frame man', x: l.left, y: l.top, width: l.right - l.left, height: l.bottom - l.top}));
    }
    const c = man || d.centering;
    if (c && c.ok) {
      const l = frameOf(d);
      const t = (x, y, v) => g.append(svg('text', {class: 'pct', x, y}, v.toFixed(1)));
      t(l.left + 5, H_MM / 2, c.left_pct); t(l.right - 5, H_MM / 2, c.right_pct);
      t(W_MM / 2, l.top + 4, c.top_pct); t(W_MM / 2, l.bottom - 2, c.bottom_pct);
    }
    for (const c of (d.candidates || [])) {
      const cls = (c.class === 'damage' ? 'dmg' : 'stn') + (c.shape === 'area' ? ' area' : '') + (c.id === S.sel ? ' sel' : '');
      const pad = 0.5;
      g.append(svg('rect', {class: cls, x: c.x_mm - c.w_mm / 2 - pad, y: c.y_mm - c.h_mm / 2 - pad, width: c.w_mm + 2 * pad, height: c.h_mm + 2 * pad, rx: 0.3}));
      const ty = c.y_mm - c.h_mm / 2 - pad - 0.4;
      g.append(svg('text', {class: 'num', x: Math.min(Math.max(c.x_mm, 1.5), W_MM - 1.5), y: ty < 1.5 ? c.y_mm + c.h_mm / 2 + pad + 2.4 : ty}, c.rank));
    }
  }
  return g;
}

function bowAt(d, side) {
  const c = d.geom.edge_curve[side];
  return c.offset_mm[Math.floor(c.offset_mm.length / 2)];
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

function viewerBox(r, f) {
  const d = r.faces[f];
  const url = (v) => '/api/scan/' + r.id + '/img/' + f + '_' + v + '.jpg?v=' + r.seconds;
  if (!d.views.includes(S.view)) S.view = 'original';
  const img = h('img', {src: url(S.view), alt: ''});
  let marks = overlay(d, f);
  const adj = svg('svg', {viewBox: '-1 -1 ' + VB_W + ' ' + VB_H, preserveAspectRatio: 'none'});
  const stage = h('div', {class: 'stage'}, img, marks, adj);
  const loupe = h('div', {class: 'loupe', hidden: true});
  const box = h('div', {class: 'viewer'}, stage, loupe);
  const Z = S.z;
  const base = () => box.clientWidth / VB_W;                    // 沒放大時，螢幕上 1 mm 是幾個點
  const apply = () => {
    const w = box.clientWidth, hh = box.clientHeight;
    Z.s = Math.min(Math.max(Z.s, 1), 16);
    Z.x = Math.min(0, Math.max(w - w * Z.s, Z.x));
    Z.y = Math.min(0, Math.max(hh - hh * Z.s, Z.y));
    stage.style.transform = 'translate(' + Z.x + 'px,' + Z.y + 'px) scale(' + Z.s + ')';
    stage.style.setProperty('--k', 1 / Z.s);
    if (S.adj) adjLayer(d, adj, base() * Z.s); else adj.replaceChildren();
    box.style.touchAction = Z.s > 1.01 || S.adj ? 'none' : 'pan-y';   // 沒放大時讓手指可以從圖上把頁面往下滑（以前整張圖會把捲動吃掉）
  };
  const redraw = () => { const next = overlay(d, f); marks.replaceWith(next); marks = next; apply(); };
  const toMm = (e) => {
    const rect = box.getBoundingClientRect();
    return [(e.clientX - rect.left - Z.x) / Z.s / base() - 1, (e.clientY - rect.top - Z.y) / Z.s / base() - 1];
  };
  const zoomTo = (cx, cy, s) => { const k = s / Z.s; Z.x = cx - (cx - Z.x) * k; Z.y = cy - (cy - Z.y) * k; Z.s = s; apply(); };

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
    loupe.style.left = Math.min(Math.max(fx - LOUPE / 2, 0), box.clientWidth - LOUPE) + 'px';
    loupe.style.top = (fy > LOUPE + 70 ? fy - LOUPE - 60 : fy + 60) + 'px';
    loupe.style.backgroundImage = 'url(' + url(S.view) + ')';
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
      let at;
      if (drag.corner != null) {
        const c = a.corners[drag.corner];
        c[0] += dx * k; c[1] += dy * k; at = c;
      } else if (drag.line === 'left' || drag.line === 'right') {
        a.lines[drag.line] += dx * k; at = [a.lines[drag.line], toMm(e)[1]];
      } else {
        a.lines[drag.line] += dy * k; at = [toMm(e)[0], a.lines[drag.line]];
      }
      showLoupe(e, at);
    } else if (P.size === 1) {
      Z.x += dx; Z.y += dy;
      if (Math.abs(dx) + Math.abs(dy) > 2) moved = true;
    } else if (P.size === 2) {
      const o = [...P.entries()].find(([id]) => id !== e.pointerId)[1];
      const rect = box.getBoundingClientRect();
      const d0 = Math.hypot(p.x - o.x, p.y - o.y), d1 = Math.hypot(e.clientX - o.x, e.clientY - o.y);
      const cx = (e.clientX + o.x) / 2 - rect.left, cy = (e.clientY + o.y) / 2 - rect.top;
      const s = Math.min(Math.max(Z.s * d1 / Math.max(d0, 1), 1), 16), k = s / Z.s;
      Z.x = cx - (cx - Z.x) * k + dx / 2; Z.y = cy - (cy - Z.y) * k + dy / 2; Z.s = s;
      moved = true;
    }
    p.x = e.clientX; p.y = e.clientY;
    apply();
  });
  const up = (e) => {
    if (!P.delete(e.pointerId)) return;
    if (drag) { drag = null; loupe.hidden = true; return; }
    if (moved || P.size) return;
    const now = Date.now(), rect = box.getBoundingClientRect();
    if (now - lastTap < 320) { zoomTo(e.clientX - rect.left, e.clientY - rect.top, Z.s > 1.5 ? 1 : 5); lastTap = 0; } else lastTap = now;
  };
  box.addEventListener('pointerup', up);
  box.addEventListener('pointercancel', up);
  img.addEventListener('load', apply);
  setTimeout(apply, 0);
  S.focus = (c) => {                                             // 清單裡按「在卡片上看」
    S.sel = c.id; S.marks = true;
    const s = 6, b = base();
    Z.s = s; Z.x = box.clientWidth / 2 - (c.x_mm + 1) * b * s; Z.y = box.clientHeight / 2 - (c.y_mm + 1) * b * s;
    redraw();
    box.scrollIntoView({behavior: 'smooth', block: 'center'});
  };

  const viewBtn = (v) => h('button', {class: 'small sec' + (v === S.view ? ' on' : ''), onclick: (e) => {
    S.view = v;
    const next = new Image();
    next.onload = () => { img.src = next.src; };                 // 先載好再換，位置和放大倍率不變
    next.src = url(v);
    for (const b of e.target.parentNode.children) b.classList.toggle('on', b === e.target);
  }}, VIEW[v] || v);
  const controls = h('div', {class: 'row'}, d.views.map(viewBtn));
  const tools = h('div', {class: 'row'});
  const drawTools = () => {
    if (S.adj) {
      put(tools, 
        h('button', {class: 'small', onclick: async () => {
          try { const j = await api('/api/scan/' + r.id + '/adjust', {face: f, corners: S.adj.corners, lines: S.adj.lines}); S.adj = null; show(j.result); } catch (e) { tools.after(errBox(e)); }
        }}, '套用'),
        h('button', {class: 'small sec', onclick: () => { S.adj = null; redraw(); drawTools(); }}, '取消'),
        d.centering_manual ? h('button', {class: 'small sec', onclick: async () => {
          try { const j = await api('/api/scan/' + r.id + '/adjust', {face: f, reset: true}); S.adj = null; show(j.result); } catch (e) { tools.after(errBox(e)); }
        }}, '還原成自動') : null,
        h('div', {class: 'dim'}, '拖四個角的圓點和四條虛線上的方塊；線只走手指的 1/4，旁邊會出現放大鏡。先用兩指放大再拖比較準。卡片邊緣的彎曲量沿用自動量到的。'));
    } else {
      put(tools, 
        h('button', {class: 'small sec', onclick: () => { S.marks = !S.marks; redraw(); }}, '標記 開／關'),
        d.ok ? h('button', {class: 'small sec', onclick: () => {
          const m = d.centering_manual;
          S.adj = {corners: m ? m.corners_mm.map((p) => p.slice()) : [[0, 0], [W_MM, 0], [W_MM, H_MM], [0, H_MM]], lines: Object.assign({}, frameOf(d))};
          S.marks = true; redraw(); drawTools();
        }}, '調整框線') : null,
        h('button', {class: 'small sec', onclick: () => zoomTo(0, 0, 1)}, '看整張'));
    }
  };
  drawTools();
  return [box, controls, tools,
    h('div', {class: 'legend'}, h('i', {}), '卡片外緣', h('i', {class: 'd'}), '印刷框', h('i', {class: 'g'}), '反光區（判不了）',
      h('i', {class: 'r'}), '疑似傷痕', h('i', {class: 'y'}), '疑似污漬', '　兩指放大，點兩下放大／縮回')];
}

// ---------------------------------------------------------------- 置中、各區數字、掃光

function centeringBox(d) {
  const a = d.centering, m = d.centering_manual;
  if (!a || !a.ok) return h('div', {class: 'box'}, h('b', {}, '置中：量不到'), h('p', {class: 'dim'}, (a && a.reason) || ''), m ? centeringRows(m, '手動框線') : null);
  return h('div', {class: 'box'}, m ? centeringRows(m, '手動框線（判定用這一組）') : null, centeringRows(a, m ? '自動量測' : '置中'),
    a.confidence !== '高' ? h('p', {class: 'dim'}, '自動量測可信度「' + a.confidence + '」：' +
      Object.entries(a.sides).filter(([, s]) => s.notes && s.notes.length).map(([k, s]) => SIDE[k] + '邊' + s.notes.join('、')).join('；')) : null);
}

function centeringRows(c, title) {
  const w = (s) => fix(c.sides[s].width_mm, 2);
  return [h('b', {}, title),
    h('table', {},
      h('tr', {}, h('td', {class: 'dim'}, '左 / 右'), h('td', {class: 'big'}, fix(c.left_pct, 1) + ' / ' + fix(c.right_pct, 1)), h('td', {class: 'dim'}, '± ' + fix(c.lr_sigma, 2))),
      h('tr', {}, h('td', {class: 'dim'}, '上 / 下'), h('td', {class: 'big'}, fix(c.top_pct, 1) + ' / ' + fix(c.bottom_pct, 1)), h('td', {class: 'dim'}, '± ' + fix(c.tb_sigma, 2)))),
    h('p', {class: 'dim'}, '邊框寬 mm：左 ' + w('left') + '　右 ' + w('right') + '　上 ' + w('top') + '　下 ' + w('bottom'))];
}

function zoneBox(d) {
  const z = d.zones;
  const score = (zone, where) => Math.max(0, ...d.candidates.filter((c) => c.class === 'damage' && c.zone === zone && c.where === where).map((c) => c.score));
  // 沒檢查到的角、邊不能寫成 0.0 mm：一半以上被反光或閃膜擋住，或最外圈和背景分不開而且沒量到白邊（和 grade.unchecked 同一條規則）
  const skip = (st) => (st.judged_fraction != null && st.judged_fraction < 0.5) ? '沒檢查（反光或閃膜擋住）'
    : (st.outer_unjudged_fraction > 0.5 && !st.whitened_mm) ? '沒檢查（最外圈和背景分不開）' : null;
  const row = (name, st, sc) => skip(st)
    ? h('tr', {}, h('td', {}, name), h('td', {colspan: 3, class: 'amber'}, skip(st)))
    : h('tr', {}, h('td', {}, name), h('td', {}, fix(st.whitened_mm, 1)), h('td', {}, st.whitened_fraction == null ? '—' : Math.round(100 * st.whitened_fraction) + '%'), h('td', {}, fix(sc, 1)));
  return h('details', {}, h('summary', {}, '四個角和四邊的白邊'),
    h('table', {}, h('tr', {}, h('th', {}, '位置'), h('th', {}, '白邊長 mm'), h('th', {}, '佔比'), h('th', {}, '分數')),
      Object.keys(CORNER).map((k) => row(CORNER[k], z.corners[k], score('corner', k))),
      Object.keys(SIDE).map((k) => row(SIDE[k] + '邊', z.edges[k], score('edge', k)))),
    h('p', {class: 'dim'}, '粗糙區總面積：' + fix(z.rough_area_mm2, 0) + ' mm²（和背面模型比；模型的卡還很少時只能參考）。反光區佔卡面 ' + fix(d.glare_percent, 0) + '%。'));
}

function sweepBox(d) {
  const s = d.sweep;
  if (!s) return d.shots > 1 ? h('p', {class: 'dim'}, '這一面用了兩張照片一起判，清單裡會寫每個候選是哪一張看得到的。') : null;
  if (!s.ok) return errBox({error: s.error});
  return h('div', {class: 'box'}, h('b', {}, '掃光影片（用了 ' + s.frames_used + ' 格）'), h('p', {}, s.swept_text),
    h('p', {class: 'dim'}, '「掃光」那張圖：越紅越黃 = 表面在那裡有起伏；藍色 = 反光沒掃到或是閃膜，沒有檢查。'));
}

// ---------------------------------------------------------------- 傷痕清單

function candBox(r, f) {
  const d = r.faces[f], lab = (r.labels || {})[f] || {};
  const ai = {};
  for (const v of ((r.ai || {})[f] || {}).verdicts || []) ai[v.id] = v;
  const dmg = d.candidates.filter((c) => c.class === 'damage'), other = d.candidates.filter((c) => c.class !== 'damage');
  const setLabel = async (c, value) => {
    try {
      const j = await api('/api/scan/' + r.id + '/label', {face: f, id: c.id, value: lab[c.id] === value ? null : value});
      show(j.result);
    } catch (e) { app.prepend(errBox(e)); }
  };
  const item = (c) => h('div', {class: 'cand' + (c.id === S.sel ? ' sel' : '')},
    h('div', {class: 'head'}, h('span', {}, '#' + c.rank + '　' + c.where_zh + '・' + c.kind_zh), h('span', {}, '分數 ' + fix(c.score, 1))),
    h('div', {class: 'f'}, fix(c.w_mm, 1) + ' × ' + fix(c.h_mm, 1) + ' mm' + (c.size_mm ? '，長 ' + fix(c.size_mm, 1) + ' mm' : '')),
    h('div', {}, h('span', {class: 'tag ' + (c.class === 'damage' ? (c.score >= 3 ? 'red' : '') : 'amber')}, c.class === 'damage' ? (c.score >= 3 ? '疑似傷痕' : '疑似傷痕（弱）') : (c.class === 'stain' ? '疑似污漬' : '污漬或小凹點')),
      c.sources.map((s) => h('span', {class: 'tag'}, SRC[s] || s)),
      c.shots ? h('span', {class: 'tag'}, c.shots.length > 1 ? '兩張都看得到' : (c.shots[0] === 'A' ? '只有第一張看得到' : '只有第二張看得到')) : null,
      c.confidence ? h('span', {class: 'tag'}, '可信度 ' + c.confidence) : null),
    c.crop ? h('img', {src: '/api/scan/' + r.id + '/crop/' + c.crop + '?v=' + r.seconds, loading: 'lazy', alt: '', onclick: (e) => openModal(e.target.src)}) : null,
    c.crop ? h('div', {class: 'dim'}, c.crop_text + '（點圖放大）') : null,
    h('div', {class: 'f'}, c.strength_text), h('div', {class: 'f'}, c.print_text),
    c.class !== 'damage' ? h('div', {class: 'f'}, c.class_text) : null,
    ai[c.id] ? h('div', {class: 'ai'}, 'AI 的看法：' + (AI_LABEL[ai[c.id].label] || ai[c.id].label) + '（把握 ' + Math.round(100 * ai[c.id].confidence) + '%）' + (ai[c.id].reason ? '。' + ai[c.id].reason : '')) : null,
    h('div', {}, h('button', {class: 'small ' + (lab[c.id] === 'damage' ? 'on' : 'sec'), onclick: () => setLabel(c, 'damage')}, '是傷'),
      h('button', {class: 'small ' + (lab[c.id] === 'not' ? 'on' : 'sec'), onclick: () => setLabel(c, 'not')}, '不是'),
      h('button', {class: 'small sec', onclick: () => S.focus(c)}, '在卡片上看')));
  const cut = (list, n) => (S.all ? list : list.slice(0, n));
  const hidden = dmg.length + other.length - cut(dmg, 10).length - cut(other, 5).length;
  return [
    h('h2', {}, '疑似傷痕（' + dmg.length + '）'),
    dmg.length ? cut(dmg, 10).map(item) : h('p', {class: 'dim'}, '這一面沒有找到傷痕候選。'),
    other.length ? h('h2', {}, '疑似污漬或分不出來（' + other.length + '）') : null,
    other.length ? h('p', {class: 'dim'}, '這些不算傷痕：清潔後重拍，還在的才當成傷。') : null,
    cut(other, 5).map(item),
    hidden > 0 || S.all ? h('button', {class: 'sec', onclick: () => { S.all = !S.all; show(S.r); }}, S.all ? '只顯示前幾個' : '顯示全部（還有 ' + hidden + ' 個）') : null,
    d.unjudged.length ? h('p', {class: 'dim'}, '另外有 ' + d.unjudged.length + ' 個候選落在反光區裡，那裡判不了，沒有列出來。') : null];
}

function openModal(src) {
  const m = document.querySelector('#modal');
  m.querySelector('img').src = src;
  m.hidden = false;
}
document.querySelector('#modal').addEventListener('click', (e) => { e.currentTarget.hidden = true; });

// ---------------------------------------------------------------- AI 複判、參考、實際分數

function aiBox(r, f) {
  const box = h('div', {class: 'box'}, h('b', {}, 'AI 複判（可以不用）'), h('p', {class: 'dim'}, '讀取中…'));
  const done = (r.ai || {})[f];
  api('/api/scan/' + r.id + '/ai?face=' + f).then((info) => {
    const a = info.available, est = info.estimate;
    if (!info.n) { put(box, h('b', {}, 'AI 複判（可以不用）'), h('p', {class: 'dim'}, '這一面沒有可以送給 AI 看的候選。')); return; }
    const btn = h('button', {class: 'blue', disabled: !a.ok}, 'AI 複判');
    btn.addEventListener('click', async () => {
      btn.disabled = true; btn.textContent = 'AI 判讀中…（最多 2 分鐘）';
      try { const j = await api('/api/scan/' + r.id + '/ai', {face: f}); show(j.result); } catch (e) { box.append(errBox(e)); btn.disabled = false; btn.textContent = 'AI 複判'; }
    });
    const cost = est.est_cost_usd == null ? '費用不明' : '大約 ' + est.est_cost_usd.toFixed(3) + ' 美元' + (est.max_cost_usd ? '（最多 ' + est.max_cost_usd.toFixed(2) + '）' : '');
    put(box, h('b', {}, 'AI 複判（可以不用）'),
      h('p', {class: 'dim'}, '機器已經判完了。按下去才會把分數最高的 ' + info.n + ' 個候選的小圖（只有卡片，卡片外緣外面最多留 0.4 mm）送給 AI 看；AI 的看法只是文字意見，不會改判定。'),
      h('p', {class: 'dim'}, '供應者：' + (a.provider || '—') + '　模型：' + (a.model || '—') + '　這一次' + cost),
      !a.ok ? h('p', {}, '現在不能用（這台 Mac 沒有設定 AI）：' + a.reason + '。不用也沒關係，上面的判定不靠它。') : null, btn,
      done ? h('p', {class: 'dim'}, '上次複判 ' + done.at + '：' + (done.error ? '失敗，' + done.error : done.verdicts.length + ' 個候選') +
        '；用了 ' + done.usage.input_tokens + ' + ' + done.usage.output_tokens + ' token' + (done.usage.est_cost_usd != null ? '，約 ' + done.usage.est_cost_usd.toFixed(3) + ' 美元' : '')) : null);
  }).catch((e) => put(box, h('b', {}, 'AI 複判'), errBox(e)));
  return box;
}

function refBox(d) {
  const ref = d.reference || {}, bm = d.back_model, idn = d.identify || {};
  return h('details', {}, h('summary', {}, '參考比對'),
    h('p', {class: 'dim'}, ref.source ? '參考：' + (SRC[ref.source] || ref.source) + (ref.align ? '，印刷對齊誤差 ' + fix(ref.align.residual_mm, 3) + ' mm' : '') : '這一面沒有可以比的參考。'),
    (ref.notes || []).map((n) => h('p', {class: 'dim'}, n)),
    idn.name || idn.number ? h('p', {class: 'dim'}, '認到的卡：' + [idn.name, idn.number].filter(Boolean).join(' ')) : null,
    d.rotated180 ? h('p', {class: 'dim'}, '照片裡的卡片是上下顛倒的，已經轉正再量。') : null,
    bm ? h('p', {class: 'dim'}, bm.added ? '這張背面已加進背面模型（現在 ' + bm.samples + ' 張照片、' + bm.cards + ' 張不同的卡）。' : '沒有加進背面模型：' + bm.why) : null);
}

function gradeForm(scan) {
  const g = scan.grade || {};
  const opt = (v, text, cur) => h('option', {value: v, selected: String(cur == null ? '' : cur) === String(v)}, text);
  const psa = h('select', {}, opt('', '實際分數', g.psa), [10, 9.5, 9, 8.5, 8, 7.5, 7, 6.5, 6, 5.5, 5, 4.5, 4, 3.5, 3, 2.5, 2, 1.5, 1].map((n) => opt(n, String(n), g.psa)));
  const company = h('select', {}, ['', 'PSA', 'BGS', 'CGC', 'SGC', 'TAG'].map((c) => opt(c, c || '評級公司', g.company)));
  const cert = h('input', {type: 'text', placeholder: '證書號碼（可不填）', value: g.cert || '', maxlength: 20, autocapitalize: 'off', autocomplete: 'off'});
  const msg = h('span', {class: 'dim'});
  const save = h('button', {class: 'small sec', onclick: async () => {
    try {
      await api('/api/scan/' + scan.id + '/grade', {psa: psa.value === '' ? null : Number(psa.value), company: company.value, cert: cert.value.trim()});
      msg.textContent = '已存';
    } catch (e) { msg.textContent = e.error + (e.advice ? '：' + e.advice : ''); }
  }}, '存');
  return h('div', {class: 'box'}, h('b', {}, '送評回來以後填'), h('div', {}, psa, company, cert, save, msg),
    h('div', {class: 'dim'}, '這個分數就是以後用來校正判定的答案。'));
}

// ---------------------------------------------------------------- 紀錄

async function historyPage() {
  put(app, h('p', {class: 'dim'}, '讀取中…'));
  let j;
  try { j = await api('/api/history'); } catch (e) { put(app, errBox(e)); return; }
  const item = (s) => h('div', {class: 'box'},
    h('a', {class: 'hist', href: '#/scan/' + s.id, style: 'color:inherit;text-decoration:none'},
      s.thumb ? h('img', {src: '/api/scan/' + s.id + '/img/' + s.thumb + '_thumb.jpg', alt: '', loading: 'lazy'}) : h('div', {style: 'width:64px'}),
      h('div', {}, h('b', {}, s.headline || (s.status === 'pending' ? '還沒算完' : '沒有結果')),
        h('div', {class: 'dim'}, (s.created || s.id) + '　' + s.faces.map((f) => FACE[f]).join('＋')),
        s.card && (s.card.name || s.card.number) ? h('div', {class: 'dim'}, [s.card.name, s.card.number].filter(Boolean).join(' ')) : null)),
    s.status === 'done' ? gradeForm(s) : null,
    h('button', {class: 'small sec', onclick: async (ev) => {
      if (!confirm('刪掉這一筆？照片和結果都會刪掉，救不回來。')) return;
      try { await api('/api/scan/' + s.id + '/delete', {}); historyPage(); } catch (e) { ev.target.after(errBox(e)); }
    }}, '刪除這一筆'));
  put(app, 
    h('a', {class: 'btn sec', href: '/api/export.csv', download: ''}, '匯出 CSV（每次掃描的數字 + 你填的分數）'),
    j.scans.length ? j.scans.map(item) : h('p', {class: 'dim'}, '還沒有掃描紀錄。'));
}

// ---------------------------------------------------------------- 換頁

function route() {
  clearTimeout(timer);
  const m = location.hash.match(/^#\/scan\/([0-9a-f-]+)$/);
  document.querySelector('#nav-home').classList.toggle('on', !m && location.hash !== '#/history');
  document.querySelector('#nav-history').classList.toggle('on', location.hash === '#/history');
  window.scrollTo(0, 0);
  if (m) scanPage(m[1]);
  else if (location.hash === '#/history') historyPage();
  else home();
}
window.addEventListener('hashchange', route);
route();
