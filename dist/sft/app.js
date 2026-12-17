'use strict';
// le2b SFT monitor. Every number comes from the read-only API of scripts/monitor/server.py on sxx106, reached through
// an ssh tunnel (ssh -N -L 28390:127.0.0.1:28390 sxx106); this page stores no training data of its own.

const MONO = '"JetBrains Mono","SF Mono",ui-monospace,Menlo,Consolas,monospace';
const TZ = 'Asia/Shanghai';
const POLL_MS = 5000;
const BLUE = '#5b96ff', ORANGE = '#e8743b', GREEN = '#2fb380', PURPLE = '#a571f2', PINK = '#e0559a', YELLOW = '#d9a521';
const PALETTE = [BLUE, ORANGE, GREEN, PURPLE, PINK, YELLOW];
const DOMAINS = [['all', null, '全部'], ['math', BLUE, '数学'], ['code', ORANGE, '代码'], ['general', PURPLE, '通用'],
  ['if', GREEN, '指令'], ['tool', PINK, '工具']];
const BENCHES = [['gsm8k', 'GSM8K'], ['math500', 'MATH-500'], ['humaneval_plus', 'HE+'], ['ifeval', 'IFEval'], ['bfcl', 'BFCL AST']];
const GEN_BENCHES = BENCHES.slice(0, 4);
const REF_MAIN = 'Qwen3.5-0.8B 非思考';
const REF_LINES = [['Qwen3.5-0.8B 非思考', 'Qwen 0.8B'], ['LFM3-1.7B', 'LFM3']];

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[c]);
const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const enc = encodeURIComponent;
const lastOf = a => { for (let i = a.length - 1; i >= 0; i--) if (a[i] != null) return a[i]; return null; };
const back = (a, k) => a.length ? a[Math.max(0, a.length - 1 - k)] : null;
const median = a => { const s = a.filter(x => x != null).sort((x, y) => x - y); return s.length ? s[s.length >> 1] : null; };

const qs = new URLSearchParams(location.search);
const SAME_ORIGIN = location.port === '28390';
let API = qs.get('api') ?? localStorage.getItem('le2b.api') ?? (SAME_ORIGIN ? '' : 'http://localhost:28390');
if (qs.get('api') != null) localStorage.setItem('le2b.api', API);

const S = {
  runs: [], runsAt: 0, run: localStorage.getItem('le2b.run'),
  gpu: [], gpuIds: [], gpuSince: 0, gpuWin: +localStorage.getItem('le2b.gpuwin') || 6 * 3600,
  evals: null, evalsAt: 0, evalsRun: null,
  smooth: localStorage.getItem('le2b.smooth') != null ? +localStorage.getItem('le2b.smooth') : 0.9,
  xmode: localStorage.getItem('le2b.xmode') || 'step', ylog: localStorage.getItem('le2b.ylog') === '1',
  online: null, okAt: 0, skew: 0,
  sample: {ckpt: null, bench: 'gsm8k', filter: 'all', seed: 1},
  mixMetric: localStorage.getItem('le2b.mixmetric') || 'tok', mixLevel: localStorage.getItem('le2b.mixlevel') || 'domain',
  mixWin: +localStorage.getItem('le2b.mixwin') || 1, mixIdx: null,
};
let R = null;  // run payload from the server; train columns accumulate across polls
let V = null;  // chart view of R: one row per step, x values for the current axis mode
const now = () => Date.now() / 1000 + S.skew;  // server clock

const fmt = {
  n: (v, d = 3) => v == null || !isFinite(v) ? '–' : (+v).toFixed(d),
  loss: v => fmt.n(v, 4),
  lr: v => v == null ? '–' : v === 0 ? '0' : v.toExponential(2),
  int: v => v == null ? '–' : Math.round(v).toLocaleString('en-US'),
  big: v => v == null || !isFinite(v) ? '–' : v >= 1e9 ? (v / 1e9).toFixed(2) + 'B' : v >= 1e6 ? (v / 1e6).toFixed(1) + 'M'
    : v >= 1e3 ? (v / 1e3).toFixed(1) + 'K' : String(Math.round(v)),
  dur: s => {
    if (s == null || !isFinite(s)) return '–';
    s = Math.max(0, Math.round(s));
    const p = n => String(n).padStart(2, '0'), d = Math.floor(s / 86400);
    return (d ? d + 'd ' : '') + `${p(Math.floor(s % 86400 / 3600))}:${p(Math.floor(s % 3600 / 60))}:${p(s % 60)}`;
  },
  span: s => s == null ? '–' : s >= 3600 ? (s / 3600).toFixed(1) + 'h' : s >= 60 ? Math.round(s / 60) + 'm' : Math.round(s) + 's',
  clock: (t, sec = false) => new Intl.DateTimeFormat('en-GB', {timeZone: TZ, hour: '2-digit', minute: '2-digit',
    ...(sec ? {second: '2-digit'} : {}), hour12: false}).format(new Date(t * 1000)),
  date: t => t == null ? '–' : new Intl.DateTimeFormat('sv-SE', {timeZone: TZ, year: 'numeric', month: '2-digit',
    day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false}).format(new Date(t * 1000)),
};

function delta(v, ref, d = 3, lowerIsBetter = true) {
  if (v == null || ref == null) return '';
  const x = v - ref;
  if (Math.abs(x) < Math.pow(10, -d) / 2) return '<span class="dl">±0</span>';
  const good = lowerIsBetter ? x < 0 : x > 0;
  return `<span class="dl ${good ? 'good' : 'bad'}">${x > 0 ? '▲' : '▼'}${Math.abs(x).toFixed(d)}</span>`;
}

// Debiased EMA, as TensorBoard and wandb smooth their curves.
function ema(ys, a) {
  const out = new Array(ys.length);
  let m = 0, n = 0;
  for (let i = 0; i < ys.length; i++) {
    const y = ys[i];
    if (y == null || !isFinite(y)) { out[i] = null; continue; }
    m = a * m + (1 - a) * y;
    n++;
    out[i] = a > 0 ? m / (1 - Math.pow(a, n)) : y;
  }
  return out;
}

function runColor(name) {
  let h = 0;
  for (const c of name || '') h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return PALETTE[h % PALETTE.length];
}

// ---------- data ----------

async function api(path) {
  const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), 15000);
  try {
    const r = await fetch(API + path, {cache: 'no-store', signal: ctl.signal});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return await r.json();
  } finally {
    clearTimeout(t);
  }
}

async function loadRuns() {
  const d = await api('/api/runs');
  S.runs = d.runs;
  S.runsAt = Date.now();
  S.skew = d.now - Date.now() / 1000;
  if (!S.runs.some(r => r.name === S.run)) S.run = (S.runs.find(r => r.status === 'running') || S.runs[0] || {}).name || null;
  renderRuns();
}

async function loadRun() {
  if (!S.run) return;
  const since = R && R.name === S.run ? R.n : 0;
  const d = await api(`/api/run?name=${enc(S.run)}&since=${since}`);
  if (d.name !== S.run) return;
  S.skew = d.now - Date.now() / 1000;
  if (!R || R.name !== d.name || d.since === 0) {
    R = d;
  } else if (d.n < d.since) {  // metrics file was rewritten: start over next poll
    R = null;
    return;
  } else {
    const train = R.train;
    for (const k in d.train) train[k].push(...d.train[k]);
    R = Object.assign(d, {train});
  }
  V = buildView();
  renderRun();
}

async function loadEvals(force) {
  if (!S.run || (!force && S.evalsRun === S.run && Date.now() - S.evalsAt < 60000)) return;
  const run = S.run, d = await api(`/api/evals?run=${enc(run)}`);
  if (run !== S.run) return;
  S.evals = d;
  S.evalsAt = Date.now();
  S.evalsRun = run;
  renderEvals();
  syncSampleCkpts();
}

async function loadGpu() {
  const d = await api(`/api/gpu?since=${S.gpuSince}`);
  S.gpuIds = d.gpus;
  if (d.samples.length) {
    S.gpu.push(...d.samples);
    S.gpuSince = d.samples[d.samples.length - 1].t;
  }
  renderMem();
  const cut = now() - 24 * 3600;
  let i = 0;
  while (i < S.gpu.length && S.gpu[i].t < cut) i++;
  if (i) S.gpu.splice(0, i);
  renderGpu();
}

let busy = false;
async function refresh() {
  if (busy) return;
  busy = true;
  try {
    if (!S.runs.length || Date.now() - S.runsAt > 30000) await loadRuns();
    await loadRun();
    await loadMix();
    await loadEvals(false);
    await loadGpu();
    setOnline(true);
  } catch (e) {
    console.warn('refresh failed', e);
    setOnline(false);
  } finally {
    busy = false;
  }
}

function buildView() {
  const T = R.train, keep = [];
  // A resumed run logs the steps after its last save again: keep the last copy of each step.
  for (let i = 0; i < T.step.length; i++) {
    while (keep.length && T.step[keep[keep.length - 1]] >= T.step[i]) keep.pop();
    keep.push(i);
  }
  const v = {};
  for (const k of ['step', 't', 'lr', 'loss', 'gnorm', 'secs', 'tokens', 'loss_tokens', 'anneal']) v[k] = keep.map(i => T[k][i]);
  v.tps = v.tokens.map((x, i) => x / v.secs[i]);
  v.t0 = R.started ?? v.t[0] ?? 0;
  v.idx = new Map(v.step.map((s, i) => [s, i]));
  v.x = S.xmode === 'step' ? v.step : v.t.map(t => (t - v.t0) / 3600);
  const vm = new Map();
  for (const x of R.val) vm.set(x.step, x);
  v.val = [...vm.values()].sort((a, b) => a.step - b.step);
  return v;
}

function xOfStep(s) {
  if (S.xmode === 'step') return s;
  if (s === 0) return 0;
  const i = V.idx.get(s);
  return i == null ? null : (V.t[i] - V.t0) / 3600;
}

// ---------- charts ----------

function stepTick(v) { return Math.abs(v) >= 1000 ? (v / 1000).toFixed(v % 1000 ? 1 : 0) + 'k' : String(Math.round(v)); }
function numTick(v) {
  if (v == null) return '';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e6) return (v / 1e6).toFixed(1) + 'M';
  if (a >= 1e3) return (v / 1e3).toFixed(a >= 1e4 ? 0 : 1) + 'K';
  if (a < 1e-3) return v.toExponential(0);
  return String(+v.toPrecision(3));
}

class Card {
  constructor(grid, cfg) {
    this.cfg = cfg;
    this.u = null;
    this.zoomed = false;
    this.hover = false;
    this.el = document.createElement('div');
    this.el.className = 'card';
    this.el.innerHTML = `<div class="card-h"><span class="card-t">${esc(cfg.title)}</span><span class="card-v"></span></div>`
      + '<div class="plot"><div class="empty-plot" hidden>暂无数据</div></div>';
    grid.appendChild(this.el);
    this.vEl = $('.card-v', this.el);
    this.plot = $('.plot', this.el);
    this.emptyEl = $('.empty-plot', this.el);
    this.plot.style.height = (cfg.height || 210) + 'px';
    new ResizeObserver(() => this.u && this.u.setSize(this.size())).observe(this.plot);
  }

  size() { return {width: Math.max(160, this.plot.clientWidth), height: this.cfg.height || 210}; }

  head(html) { this.vEl.innerHTML = html || ''; }

  destroy() {
    if (this.u) this.u.destroy();
    this.u = null;
    this.zoomed = false;
  }

  set(data) {
    const empty = !data || !data[0] || !data[0].length;
    this.emptyEl.hidden = !empty;
    if (empty) data = [[], ...this.cfg.series().map(() => [])];
    if (!this.u) this.create(data);
    else this.u.setData(data, !this.zoomed);
  }

  create(data) {
    const cfg = this.cfg, self = this, muted = cssv('--muted'), grid = cssv('--grid');
    this.series = cfg.series();
    const axis = {stroke: muted, grid: {stroke: grid, width: 1}, ticks: {show: false}, font: `11px ${MONO}`, gap: 5};
    const xvals = cfg.time ? (u, vs) => vs.map(v => fmt.clock(v))
      : (u, vs) => vs.map(v => cfg.xstep || S.xmode === 'step' ? stepTick(v) : (+v.toFixed(2)) + 'h');
    let y = {};
    if (S.ylog && cfg.log) y = {distr: 3, log: 10};
    else if (cfg.yrange) y = {range: cfg.yrange};
    const opts = {
      ...this.size(),
      padding: [10, cfg.end ? 62 : 14, 0, 0],
      legend: {show: false},
      cursor: {sync: cfg.sync ? {key: cfg.sync} : undefined, points: {show: !cfg.bands, size: 6, width: 1.5}, drag: {x: true, y: false},
               focus: {prox: cfg.bands ? -1 : 30}},  // focus would dim all but one layer of a stack
      scales: {x: {time: !!cfg.time}, y},
      axes: [{...axis, values: xvals}, {...axis, size: 50, values: (u, vs) => vs.map(cfg.tick || numTick)}],
      series: [{}, ...this.series.map(s => ({label: s.label, stroke: s.color, width: s.width ?? 1.5, dash: s.dash, fill: s.fill,
        spanGaps: !!s.span, points: {show: !!s.points, size: 5, fill: s.color, stroke: s.color}}))],
      bands: cfg.bands ? cfg.bands() : undefined,
      hooks: {
        draw: [u => self.draw(u)],
        setCursor: [u => self.tip(u)],
        setSelect: [u => { if (u.select.width > 0) self.zoomed = true; }],
      },
    };
    if (cfg.time) opts.tzDate = ts => uPlot.tzDate(new Date(ts * 1e3), TZ);
    this.u = new uPlot(opts, data, this.plot);
    this.tipEl = document.createElement('div');
    this.tipEl.className = 'tip';
    this.u.over.appendChild(this.tipEl);
    this.u.over.addEventListener('mouseenter', () => { this.hover = true; });
    this.u.over.addEventListener('mouseleave', () => { this.hover = false; this.tipEl.style.display = 'none'; });
    this.u.over.addEventListener('dblclick', () => { this.zoomed = false; });
  }

  draw(u) {
    const c = this.cfg;
    if (c.marks) drawMarks(u);
    if (c.hline) drawHLine(u, ...c.hline);
    if (c.refs) for (const [v, label] of c.refs()) drawHLine(u, v, label, true);
    if (c.end) drawEnd(u, c.end, c.fmt || numTick, this.series[c.end - 1].color);
    if (c.drawx) c.drawx(u);
  }

  tip(u) {
    const i = u.cursor.idx, el = this.tipEl;
    if (this.cfg.onCursor) this.cfg.onCursor(i);
    if (!el || this.cfg.notip) return;
    if (i == null || !this.hover) { el.style.display = 'none'; return; }
    const c = this.cfg, f = c.fmt || numTick;
    let rows = '';
    this.series.forEach((s, k) => {
      const v = u.data[k + 1][i];
      if (v == null) return;
      rows += `<div class="tr"><i style="background:${s.color}"></i><span>${esc(s.label)}</span><b>${esc(f(v))}</b></div>`;
    });
    if (!rows) { el.style.display = 'none'; return; }
    const x = u.data[0][i];
    el.innerHTML = `<div class="tx">${esc(c.tipx ? c.tipx(x, i) : x)}</div>${rows}`;
    el.style.display = 'block';
    const W = u.over.clientWidth, w = el.offsetWidth, L = u.cursor.left;
    el.style.left = (L + 16 + w > W ? Math.max(0, L - w - 16) : L + 16) + 'px';
    el.style.top = Math.max(0, Math.min(u.cursor.top - 14, u.over.clientHeight - el.offsetHeight)) + 'px';
  }
}

function drawMarks(u) {
  if (!R || !V || !V.step.length) return;
  const ctx = u.ctx, {left, top, width, height} = u.bbox, k = devicePixelRatio || 1, right = left + width;
  ctx.save();
  if (R.n_main && V.step[V.step.length - 1] > R.n_main) {
    const xv = xOfStep(R.n_main);
    if (xv != null) {
      const px = Math.max(left, u.valToPos(xv, 'x', true));
      if (px < right) {
        ctx.fillStyle = cssv('--anneal');
        ctx.fillRect(px, top, right - px, height);
        ctx.fillStyle = cssv('--muted');
        ctx.font = `${10 * k}px ${MONO}`;
        ctx.fillText('anneal', px + 5 * k, top + 12 * k);
      }
    }
  }
  ctx.strokeStyle = cssv('--mark');
  ctx.lineWidth = k;
  ctx.setLineDash([3 * k, 4 * k]);
  for (const s of R.saves) {
    const xv = xOfStep(s);
    if (xv == null) continue;
    const px = Math.round(u.valToPos(xv, 'x', true)) + 0.5;
    if (px < left || px > right) continue;
    ctx.beginPath();
    ctx.moveTo(px, top);
    ctx.lineTo(px, top + height);
    ctx.stroke();
  }
  ctx.restore();
}

function drawHLine(u, val, label, quiet) {
  const {left, top, width, height} = u.bbox, k = devicePixelRatio || 1;
  const py = Math.round(u.valToPos(val, 'y', true)) + 0.5;
  if (py < top || py > top + height) return;
  const ctx = u.ctx;
  ctx.save();
  ctx.strokeStyle = quiet ? cssv('--muted') : cssv('--bad');
  ctx.globalAlpha = quiet ? 0.6 : 0.7;
  ctx.lineWidth = k;
  ctx.setLineDash([4 * k, 4 * k]);
  ctx.beginPath();
  ctx.moveTo(left, py);
  ctx.lineTo(left + width, py);
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.fillStyle = cssv('--muted');
  ctx.font = `${10 * k}px ${MONO}`;
  ctx.fillText(label, left + 4 * k, py - 4 * k);
  ctx.restore();
}

// Latest point of a series: a dot with its value next to it, as on mimo.xiaomi.com/rl.
function drawEnd(u, si, f, color) {
  const ys = u.data[si], xs = u.data[0];
  let i = ys.length - 1;
  while (i >= 0 && ys[i] == null) i--;
  if (i < 0) return;
  const {left, top, width, height} = u.bbox, k = devicePixelRatio || 1;
  const x = u.valToPos(xs[i], 'x', true), y = u.valToPos(ys[i], 'y', true);
  if (x < left - 1 || x > left + width + 1 || y < top - 1 || y > top + height + 1) return;
  const ctx = u.ctx;
  ctx.save();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, 3.2 * k, 0, 2 * Math.PI);
  ctx.fill();
  ctx.fillStyle = cssv('--text');
  ctx.font = `${11 * k}px ${MONO}`;
  ctx.textBaseline = 'middle';
  ctx.fillText(f(ys[i]), x + 7 * k, Math.max(top + 6 * k, Math.min(y, top + height - 6 * k)));
  ctx.restore();
}

const cards = {};
function card(gridSel, cfg) {
  const c = cards[cfg.id] || (cards[cfg.id] = new Card($(gridSel), cfg));
  c.cfg = cfg;
  return c;
}

function resetCharts(prefix) {
  for (const [id, c] of Object.entries(cards)) if (!prefix || id.startsWith(prefix)) c.destroy();
}

// ---------- training ----------

let valShown = [];  // val points on the chart, for its tooltip
function trainDefs() {
  const raw = () => ({label: 'raw', color: cssv('--raw'), width: 1});
  const L = ema(V.loss, S.smooth), G = ema(V.gnorm, S.smooth), SE = ema(V.secs, S.smooth), TP = ema(V.tps, S.smooth);
  const tipx = (x, i) => S.xmode === 'step' ? `step ${x}` : `step ${V.step[i]} · ${x.toFixed(2)}h`;
  const base = {marks: true, sync: 'train', tipx};
  return [
    {...base, id: 'loss', title: 'train/loss', log: true, fmt: fmt.loss, end: 2,
      series: () => [raw(), {label: 'smoothed', color: BLUE, width: 2}],
      data: () => [V.x, V.loss, L],
      head: () => `<b>${fmt.loss(lastOf(L))}</b>${delta(lastOf(L), back(L, 100), 4)}<span class="vs">vs 100 步前</span>`},
    {...base, id: 'val', title: 'val/loss', log: true, fmt: fmt.loss, end: 1,
      tipx: (x, i) => `step ${valShown[i] ? valShown[i].step : '–'}`,
      series: () => DOMAINS.map(([d, c, zh]) => ({label: zh, color: c || cssv('--text'), width: d === 'all' ? 2.2 : 1.3,
        points: true, span: true})),
      data: () => {
        const vs = valShown = V.val.filter(v => xOfStep(v.step) != null);
        const xs = vs.map(v => xOfStep(v.step)), cols = DOMAINS.map(([d]) => vs.map(v => v[d] ?? null));
        const lastX = V.x[V.x.length - 1];
        if (lastX != null && (!xs.length || lastX > xs[xs.length - 1])) {  // empty point: same x range as the train charts
          xs.push(lastX);
          cols.forEach(c => c.push(null));
          valShown = vs.concat([{step: V.step[V.step.length - 1]}]);
        }
        return [xs, ...cols];
      },
      head: () => {
        const v = V.val;
        if (!v.length) return '<span class="vs">暂无</span>';
        const a = v[v.length - 1].all;
        return `<b>${fmt.loss(a)}</b>` + (v.length > 1 ? delta(a, v[0].all, 4) + '<span class="vs">vs step 0</span>'
          : `<span class="vs">step ${v[0].step} · 每个存档点算一次</span>`);
      }},
    {...base, id: 'lr', title: 'train/lr', fmt: fmt.lr, tick: v => v === 0 ? '0' : v.toExponential(0), end: 1,
      series: () => [{label: 'lr', color: YELLOW, width: 1.6}], data: () => [V.x, V.lr],
      head: () => `<b>${fmt.lr(lastOf(V.lr))}</b><span class="vs">${lastOf(V.anneal) ? 'anneal' : 'main'} · peak ${fmt.lr(R.meta.lr)}</span>`},
    {...base, id: 'gnorm', title: 'train/grad_norm', log: true, fmt: v => v.toFixed(3), end: 2, hline: [1, 'clip 1.0'],
      series: () => [raw(), {label: 'smoothed', color: PURPLE, width: 2}], data: () => [V.x, V.gnorm, G],
      head: () => `<b>${fmt.n(lastOf(G), 3)}</b><span class="vs">raw ${fmt.n(lastOf(V.gnorm), 3)}</span>`},
    {...base, id: 'secs', title: 'perf/sec_per_step', fmt: v => v.toFixed(2) + 's', end: 2,
      series: () => [raw(), {label: 'smoothed', color: GREEN, width: 2}], data: () => [V.x, V.secs, SE],
      head: () => `<b>${fmt.n(median(V.secs.slice(-50)), 2)}s</b><span class="vs">近 50 步中位数</span>`},
    {...base, id: 'tps', title: 'perf/tokens_per_sec', fmt: v => fmt.big(v), end: 2,
      series: () => [raw(), {label: 'smoothed', color: ORANGE, width: 2}], data: () => [V.x, V.tps, TP],
      head: () => `<b>${fmt.big(lastOf(TP))}</b><span class="vs">tok/s · 4 卡合计</span>`},
  ];
}

function renderRun() {
  renderRunCard();
  mixTick();
  renderUtil();
  if (!V) return;
  for (const d of trainDefs()) {
    const c = card('#train-grid', d);
    c.set(d.data());
    c.head(d.head());
  }
}

function cell(k, v, s) {
  return `<div class="cell"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s || '&nbsp;'}</div></div>`;
}

function renderRunCard() {
  const el = $('#runcard');
  if (!R || !V) { el.innerHTML = '<div class="empty-box">还没有数据</div>'; return; }
  const n = V.step.length, last = R.step, total = R.total || 1;
  const L = ema(V.loss, S.smooth), G = ema(V.gnorm, S.smooth), TP = ema(V.tps, S.smooth);
  const val = V.val, vLast = val[val.length - 1], vFirst = val[0];
  const end = R.status === 'running' ? now() : R.updated;
  const status = {running: '训练中', finished: '已完成', stopped: '已停止'}[R.status] || R.status;
  const phase = lastOf(V.anneal) ? 'anneal' : 'main';
  const tokens = V.tokens.reduce((a, b) => a + b, 0), lossTok = V.loss_tokens.reduce((a, b) => a + b, 0);
  const model = (R.meta.model || '').split('/').pop().replace(/^Qwen__/, '');
  const ticks = R.saves.map(s => `<i class="${s <= last ? 'done' : ''}" style="left:${s / total * 100}%" title="存档 step ${s}"></i>`).join('');
  const eta = R.eta ? `<div class="big">${fmt.clock(now() + R.eta)}</div><div class="lab">预计完成 · 还剩 ${fmt.span(R.eta)}</div>`
    : `<div class="big">${R.status === 'finished' ? fmt.clock(R.updated) : '–'}</div><div class="lab">${R.status === 'finished' ? '完成于 ' + fmt.date(R.updated) : '已停止更新'}</div>`;
  el.innerHTML = `
    <div class="rc-top">
      <div>
        <div class="rc-name"><span class="dot" style="background:${runColor(R.name)}"></span><b>${esc(R.name)}</b><span class="pill ${R.status}">${status}</span></div>
        <div class="rc-sub">${esc(model)} · lr ${fmt.lr(R.meta.lr)} · ${fmt.big(R.meta.row_len * R.meta.rows_per_step)} tok/步 · ${phase}</div>
      </div>
      <div><div class="big">step ${last}<small> / ${R.total}</small></div><div class="lab">${(last / total * 100).toFixed(1)}% · 第 ${R.saves.filter(s => s <= last).length}/${R.saves.length} 个存档</div></div>
      <div><div class="big">${fmt.dur(end - R.started)}</div><div class="lab">开始于 ${fmt.date(R.started)}</div></div>
      <div>${eta}</div>
    </div>
    <div class="prog"><div class="prog-fill" style="width:${Math.min(100, last / total * 100)}%"></div>${ticks}
      ${R.n_main && R.n_main < total ? `<i class="anneal" style="left:${R.n_main / total * 100}%" title="退火开始 step ${R.n_main}"></i>` : ''}</div>
    <div class="prog-lab"><span style="left:0">0</span>${R.n_main && R.n_main < total ? `<span style="left:${R.n_main / total * 100}%">anneal ${R.n_main}</span>` : ''}<span style="left:100%">${R.total}</span></div>
    <div class="strip">
      ${cell('train loss · 平滑', fmt.loss(lastOf(L)), delta(lastOf(L), back(L, 100), 4) + '<span class="vs">vs 100 步前</span>')}
      ${cell('val loss · 全部', fmt.loss(vLast && vLast.all), val.length > 1 ? delta(vLast.all, vFirst.all, 4) + '<span class="vs">vs step 0</span>' : vLast ? `step ${vLast.step}` : '')}
      ${cell('learning rate', fmt.lr(lastOf(V.lr)), phase)}
      ${cell('grad norm · 平滑', fmt.n(lastOf(G), 3), `raw ${fmt.n(lastOf(V.gnorm), 3)}`)}
      ${cell('sec / step', fmt.n(median(V.secs.slice(-50)), 2) + 's', `${fmt.big(lastOf(TP))} tok/s`)}
      ${cell('tokens', fmt.big(tokens), `loss token ${tokens ? (lossTok / tokens * 100).toFixed(0) : '–'}%`)}
      ${cell('显存峰值 / 卡', R.mem != null ? R.mem.toFixed(1) + 'G' : '–', '24G 卡')}
      ${cell('数据更新', `<span id="rc-age">${fmt.span(now() - R.updated)}</span>`, `前 · ${n} 行`)}
    </div>`;
}

// ---------- evals ----------

// ---------- batch mix ----------

let M = null;  // per-step task mix of the selected run (/api/mix), fetched once per run
const DOM_ORDER = ['tool', 'math', 'code', 'general', 'if'];  // stack order, top first
const MIX_KEYS = {domain: {tok: 'tok', loss: 'loss', n: 'n'}, source: {tok: 'src_tok', loss: 'src_loss', n: 'src_n'}};

async function loadMix() {
  if (!S.run || (M && M.run === S.run)) return;
  const run = S.run;
  let d;
  try {
    d = await api(`/api/mix?run=${enc(run)}`);
  } catch (e) {
    if (!String(e.message).includes('404')) throw e;
    d = {run, missing: true};
  }
  if (run !== S.run) return;
  M = d;
  M.run = run;
  if (!M.missing) mixPrep();
  renderMix();
  renderUtil();
}

function rgba(hex, a, toward = null, t = 0) {
  const p = h => [16, 8, 0].map(s => (parseInt(h.slice(1), 16) >> s) & 255);
  const c = p(hex), b = toward ? p(toward) : c;
  return `rgba(${c.map((x, i) => Math.round(x * (1 - t) + b[i] * t)).join(',')},${a})`;
}

// Stack layers for the current level, top first; a source is drawn as a shade of its domain's color.
function mixGroups() {
  const dz = Object.fromEntries(DOMAINS.map(([d, c, zh]) => [d, {c, zh}]));
  const doms = DOM_ORDER.filter(d => M.domains.includes(d)).concat(M.domains.filter(d => !DOM_ORDER.includes(d)));
  const K = MIX_KEYS[S.mixLevel], bg = cssv('--bg');
  const vals = x => ({tok: M[K.tok][x], loss: M[K.loss] ? M[K.loss][x] : null, n: M[K.n][x]});
  if (S.mixLevel === 'domain')
    return doms.map(d => ({key: d, label: dz[d] ? dz[d].zh : d, color: rgba(dz[d] ? dz[d].c : '#888888', 1),
      fill: rgba(dz[d] ? dz[d].c : '#888888', 0.85), vals: vals(d)}));
  const out = [];
  for (const d of doms) {
    const srcs = M.sources.filter(x => M.src_domain[x] === d).sort((a, b) => M.tok_total[b] - M.tok_total[a]);
    srcs.forEach((x, j) => {
      const t = srcs.length > 1 ? 0.45 * j / (srcs.length - 1) : 0, base = dz[d] ? dz[d].c : '#888888';
      out.push({key: x, label: x, domain: d, color: rgba(base, 1, bg, t), fill: rgba(base, 0.88, bg, t), vals: vals(x)});
    });
  }
  return out;
}

// Per-source token totals (for ordering) and, per phase, each layer's share of the phase.
function mixPrep() {
  M.tok_total = {};
  for (const x of M.sources) M.tok_total[x] = M.src_tok[x].reduce((a, b) => a + b, 0);
}

function mixPhase(i) { return i < M.n_main ? [0, M.n_main] : [M.n_main, M.steps]; }

function mixPhaseAvg(groups, key, i) {
  const [a, b] = mixPhase(i), sums = groups.map(g => { let s = 0; for (let k = a; k < b; k++) s += g.vals[key][k]; return s; });
  const tot = sums.reduce((x, y) => x + y, 0);
  return sums.map(s => tot ? 100 * s / tot : 0);
}

// Share of each layer per step (window = centered moving sum inside the step's phase), stacked from the bottom.
function mixData(groups) {
  const N = M.steps, w = S.mixWin, key = groups[0] && groups[0].vals[S.mixMetric] ? S.mixMetric : 'tok';
  const P = groups.map(g => { const p = new Float64Array(N + 1); for (let i = 0; i < N; i++) p[i + 1] = p[i] + g.vals[key][i]; return p; });
  const share = groups.map(() => new Array(N));
  for (let i = 0; i < N; i++) {
    const [a, b] = mixPhase(i), lo = Math.max(a, i - (w >> 1)), hi = Math.min(b, lo + w);
    let tot = 0;
    for (const p of P) tot += p[hi] - p[lo];
    P.forEach((p, j) => { share[j][i] = tot ? 100 * (p[hi] - p[lo]) / tot : 0; });
  }
  const cum = new Array(groups.length);
  let acc = new Array(N).fill(0);
  for (let j = groups.length - 1; j >= 0; j--) cum[j] = acc = acc.map((v, i) => v + share[j][i]);
  return [Array.from({length: N}, (_, i) => i + 1), ...cum];
}

// Last step the model has trained on (all of them once the run is finished).
function mixCur() {
  if (!M || !R || R.name !== M.run) return 0;
  if (R.status === 'finished') return M.steps;
  return V && V.step.length ? V.step[V.step.length - 1] : 0;
}

function canvasLabel(ctx, text, x, y, k) {
  const w = ctx.measureText(text).width;
  ctx.fillStyle = cssv('--panel');
  ctx.globalAlpha = 0.85;
  ctx.fillRect(x - 3 * k, y - 10 * k, w + 6 * k, 14 * k);
  ctx.globalAlpha = 1;
  ctx.fillStyle = cssv('--text');
  ctx.fillText(text, x, y);
}

function drawMix(u) {
  if (!M || M.missing) return;
  const {left, top, width, height} = u.bbox, k = devicePixelRatio || 1, ctx = u.ctx, right = left + width;
  const line = (x, dash) => {
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, top + height);
    ctx.stroke();
  };
  ctx.save();
  ctx.font = `${10 * k}px ${MONO}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.lineWidth = k;
  ctx.strokeStyle = cssv('--text');
  const cur = mixCur();
  if (cur < M.steps) {  // steps not trained yet: dimmed
    const x = Math.max(left, Math.round(u.valToPos(cur + 0.5, 'x', true)) + 0.5);
    if (x < right) {
      ctx.fillStyle = cssv('--bg');
      ctx.globalAlpha = 0.6;
      ctx.fillRect(x, top, right - x, height);
      ctx.globalAlpha = 1;
      line(x, []);
      canvasLabel(ctx, `step ${cur} · 当前`, x + 5 * k, top + 13 * k, k);
    }
  }
  if (M.n_main < M.steps) {
    const x = Math.round(u.valToPos(M.n_main + 0.5, 'x', true)) + 0.5;
    if (x > left && x < right) {
      line(x, [4 * k, 3 * k]);
      canvasLabel(ctx, 'anneal', x + 5 * k, top + height - 6 * k, k);
    }
  }
  ctx.restore();
}

function mixDef(groups) {
  const unit = {tok: 'token', loss: 'loss token', n: '样本数'}[S.mixMetric];
  return {
    id: 'mix', title: `batch/${S.mixMetric === 'n' ? 'samples' : S.mixMetric === 'loss' ? 'loss_tokens' : 'tokens'}_share`,
    height: 320, yrange: [0, 100], tick: v => v + '%', xstep: true, notip: true,
    sync: S.xmode === 'step' ? 'train' : undefined,
    series: () => groups.map((g, j) => ({label: g.label, color: g.color, width: 0.6, fill: j === groups.length - 1 ? g.fill : undefined})),
    bands: () => groups.slice(0, -1).map((g, j) => ({series: [j + 1, j + 2], fill: g.fill})),
    drawx: drawMix,
    onCursor: i => { S.mixIdx = i; renderMixStep(); },
    head: () => S.mixLevel === 'domain'
      ? '<span class="legend">' + groups.map(g => `<span><i class="swatch" style="background:${g.color}"></i>${esc(g.label)}</span>`).join('') + '</span>'
      : `<span class="vs">按${unit}计 · ${groups.length} 个数据源，同色系 = 同领域，深→浅按总量排序</span>`,
  };
}

function renderMix() {
  const hint = $('#mix-hint');
  if (!M || M.run !== S.run || M.missing) {
    if (cards.mix) cards.mix.destroy();
    $('#mix-grid').hidden = true;
    hint.textContent = '';
    $('#mix-step').innerHTML = `<div class="empty-box">${M && M.missing
      ? '这个 run 还没有 batch mix 数据：在服务器上运行 scripts/monitor/batch_mix.py &lt;run 目录&gt;' : '加载中…'}</div>`;
    return;
  }
  $('#mix-grid').hidden = false;
  hint.textContent = `每步 ${M.rows_per_step} 行 × ${M.row_len / 1024}K token；按训练器的打包顺序离线重算，已与日志逐步核对。`
    + (S.xmode === 'step' ? '悬停 loss 等训练曲线，右侧同步显示那一步' : '切到 step 轴后可与训练曲线联动');
  const groups = mixGroups();
  if (S.mixMetric === 'loss' && !groups[0].vals.loss) S.mixMetric = 'tok';
  const def = mixDef(groups), c = card('#mix-grid', def);
  $('.card-t', c.el).textContent = def.title;
  M.groups = groups;
  c.set(mixData(groups));
  c.head(def.head());
  renderMixStep();
}

function mixTick() {
  if (!M || M.missing || M.run !== S.run) return;
  if (cards.mix && cards.mix.u) cards.mix.u.redraw(false, false);
  if (S.mixIdx == null) renderMixStep();
}

function renderMixStep() {
  const el = $('#mix-step');
  if (!M || M.missing || !M.groups) return;
  const cur = mixCur(), i = S.mixIdx != null ? S.mixIdx : Math.max(0, Math.min(cur, M.steps) - 1), s = i + 1;
  const G = M.groups, pick = key => G.map(g => g.vals[key] ? g.vals[key][i] : 0);
  const tok = pick('tok'), los = pick('loss'), n = pick('n');
  const sum = a => a.reduce((x, y) => x + y, 0), T = sum(tok), LT = sum(los), NT = sum(n);
  const avg = mixPhaseAvg(G, 'tok', i), phase = i < M.n_main ? 'main' : 'anneal';
  const vi = V && R && R.name === M.run ? V.idx.get(s) : null, loss = vi != null ? V.loss[vi] : null;
  const st = s <= cur ? (loss != null ? `已训练 · loss <b>${fmt.loss(loss)}</b>` : '已训练') : s === cur + 1 ? '下一步' : '未训练（计划）';
  const pct = (a, t) => t ? 100 * a / t : 0;
  const bar = (a, t) => '<div class="ms-bar">' + G.map((g, j) => a[j] ? `<i style="width:${pct(a[j], t)}%;background:${g.color}" title="${esc(g.label)} ${pct(a[j], t).toFixed(1)}%"></i>` : '').join('') + '</div>';
  const rows = G.map((g, j) => ({g, j})).filter(r => S.mixLevel === 'domain' || n[r.j] > 0).map(({g, j}) => {
    const p = pct(tok[j], T), d = p - avg[j];
    return `<tr><td><i class="swatch" style="background:${g.color}"></i>${esc(g.label)}</td><td>${n[j]}</td><td>${fmt.big(tok[j])}</td>`
      + `<td>${p.toFixed(1)}<sup>${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(1)}</sup></td><td>${pct(los[j], LT).toFixed(1)}</td></tr>`;
  }).join('');
  el.innerHTML = `<div class="ms-h"><span>step ${s} <span class="st">/ ${M.steps} · ${phase}</span></span><span class="st">${st}</span></div>
    <div class="ms-sub">${NT} 条样本 · ${fmt.big(T)} token · 填充 ${(100 * T / (M.rows_per_step * M.row_len)).toFixed(1)}% · loss ${fmt.big(LT)}</div>
    ${bar(tok, T)}<div class="ms-cap">token 占比</div>${bar(los, LT)}<div class="ms-cap">loss token 占比（决定梯度里各任务的权重）</div>
    <table class="tbl"><thead><tr><th>${S.mixLevel === 'domain' ? '领域' : '数据源'}</th><th>样本</th><th>token</th><th>token %</th><th>loss %</th></tr></thead>
    <tbody>${rows}</tbody></table>
    <div class="foot">上标 = 本步 token 占比减去 ${phase} 阶段的平均占比。${S.mixIdx == null ? '悬停图表看任意一步' : ''}</div>`;
}

function avgScore(sc) {
  const v = BENCHES.map(([b]) => sc[b] && sc[b].acc);
  return v.every(x => x != null) ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

function nextSaveText() {
  if (!R || R.status !== 'running') return '还没有评测结果。';
  const s = R.saves.find(x => x > R.step), med = median(V.secs.slice(-50));
  const when = s && med ? `下一个存档在 step ${s}，约 ${fmt.clock(now() + (s - R.step) * med)}。` : '';
  return `还没有评测结果。${when}训练占满 GPU 3–6，中间存档等训练结束后再评测；训练结束会自动评测 main_end 和 final。`;
}

function renderEvals() {
  const E = S.evals, box = $('#score-table'), hbox = $('#health-table');
  if (!E) { box.innerHTML = hbox.innerHTML = ''; return; }
  const ref = E.refs.find(r => r.label === REF_MAIN);
  const cols = [...BENCHES.map(([b]) => b), 'avg'];
  const td = (sc, b, cmp) => {
    const v = b === 'avg' ? avgScore(sc) : sc[b] && sc[b].acc;
    if (v == null) return '<td class="na">–</td>';
    let sup = '';
    if (cmp && ref) {
      const r = b === 'avg' ? avgScore(ref.scores) : ref.scores[b] && ref.scores[b].acc;
      if (r != null) { const x = v - r; sup = `<sup class="${x >= 0 ? 'good' : 'bad'}">${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(1)}</sup>`; }
    }
    return `<td>${v.toFixed(1)}${sup}</td>`;
  };
  const done = new Set(E.rows.map(r => r.ckpt));
  const pending = ((R && R.name === S.evalsRun && R.ckpts) || []).filter(c => !done.has(c.name));
  let rows = E.rows.map(r => `<tr><td>${esc(r.ckpt)}</td><td>${r.step ?? '–'}</td>${cols.map(b => td(r.scores, b, true)).join('')}</tr>`).join('');
  rows += pending.map(c => `<tr class="pending"><td>${esc(c.name)}</td><td>${c.step ?? '–'}</td><td colspan="${cols.length}" class="na">待评测</td></tr>`).join('');
  if (!rows) rows = `<tr><td colspan="${cols.length + 2}" class="empty">${nextSaveText()}</td></tr>`;
  rows += `<tr class="sep"><td colspan="${cols.length + 2}">参照（官方模型，同一套评测脚本）</td></tr>`
    + E.refs.map(r => `<tr class="ref"><td>${esc(r.label)}</td><td></td>${cols.map(b => td(r.scores, b, false)).join('')}</tr>`).join('');
  box.innerHTML = `<table class="tbl"><thead><tr><th>checkpoint</th><th>step</th>${BENCHES.map(([, l]) => `<th>${l}</th>`).join('')}<th>平均</th></tr></thead><tbody>${rows}</tbody></table>`;

  // Score against step, one small chart per benchmark, with two reference lines.
  const grid = $('#eval-grid');
  grid.hidden = E.rows.length < 2;
  if (E.rows.length >= 2) {
    for (const [b, label] of BENCHES) {
      const pts = E.rows.filter(r => r.scores[b] && r.step != null);
      const refs = () => REF_LINES.map(([full, short]) => { const r = E.refs.find(x => x.label === full); return r && r.scores[b] ? [r.scores[b].acc, short] : null; }).filter(Boolean);
      const cfg = {id: 'ev_' + b, title: label, height: 150, xstep: true, fmt: v => v.toFixed(1), end: 1,
        tipx: x => `step ${x}`, refs,
        yrange: (u, mn, mx) => {
          const vs = refs().map(r => r[0]).concat(mn ?? [], mx ?? []);
          return vs.length ? [Math.floor(Math.min(...vs) - 3), Math.ceil(Math.max(...vs) + 3)] : [0, 100];
        },
        series: () => [{label: S.run, color: BLUE, width: 1.8, points: true, span: true}]};
      const c = card('#eval-grid', cfg);
      c.set([pts.map(r => r.step), pts.map(r => r.scores[b].acc)]);
      c.head(pts.length ? `<b>${pts[pts.length - 1].scores[b].acc.toFixed(1)}</b>` : '');
    }
  }

  // Health: truncation, tail repetition and </think> closure per benchmark.
  const hcell = (s, color) => {
    if (!s) return '<td class="na gl">–</td><td class="na">–</td><td class="na">–</td>';
    const c = (v, w, bad, inv, first) => {
      const cls = (first ? 'gl ' : '') + (v == null ? 'na' : !color ? '' : inv ? (v < bad ? 'bad' : v < w ? 'warn' : '') : (v >= bad ? 'bad' : v >= w ? 'warn' : ''));
      return `<td class="${cls}">${v == null ? '–' : v.toFixed(1)}</td>`;
    };
    return c(s.truncated_pct, 5, 15, false, true) + c(s.tail_rep_pct, 3, 10) + c(s.think_closed_pct, 95, 80, true);
  };
  const hrow = (name, step, sc, cls, color) => `<tr class="${cls}"><td>${esc(name)}</td><td>${step ?? ''}</td>${GEN_BENCHES.map(([b]) => hcell(sc[b], color)).join('')}</tr>`;
  let hrows = E.rows.map(r => hrow(r.ckpt, r.step, r.scores, '', true)).join('');
  if (!hrows) hrows = `<tr><td colspan="14" class="empty">还没有评测结果。</td></tr>`;
  hrows += '<tr class="sep"><td colspan="14">参照（非思考模式没有 &lt;/think&gt;，闭合比例不适用）</td></tr>'
    + E.refs.map(r => hrow(r.label, '', r.scores, 'ref', false)).join('');
  hbox.innerHTML = `<table class="tbl"><thead>
    <tr><th rowspan="2">checkpoint</th><th rowspan="2">step</th>${GEN_BENCHES.map(([, l]) => `<th colspan="3" class="grp">${l}</th>`).join('')}</tr>
    <tr>${GEN_BENCHES.map(() => '<th class="gl">截断</th><th>复读</th><th>闭合</th>').join('')}</tr>
    </thead><tbody>${hrows}</tbody></table>`;
}

// ---------- samples ----------

function syncSampleCkpts() {
  const sel = $('#s-ckpt'), opts = S.evals ? S.evals.rows.filter(r => r.samples).map(r => r.ckpt) : [];
  const prev = S.sample.ckpt;
  if (!opts.includes(S.sample.ckpt)) S.sample.ckpt = opts.length ? opts[opts.length - 1] : null;
  sel.innerHTML = opts.length ? opts.map(o => `<option ${o === S.sample.ckpt ? 'selected' : ''}>${esc(o)}</option>`).join('') : '<option>无评测输出</option>';
  sel.disabled = !opts.length;
  if (S.sample.ckpt !== prev || !$('#sample-list').innerHTML) loadSamples();
}

async function loadSamples() {
  const box = $('#sample-list'), s = S.sample, meta = $('#sample-meta');
  if (!s.ckpt) {
    meta.textContent = '';
    box.innerHTML = '<div class="panel empty-box">这个 run 还没有评测输出。训练结束后会评测 main_end 和 final；三个扫描 run 现在就能看。</div>';
    return;
  }
  box.classList.add('loading');
  try {
    const d = await api(`/api/samples?run=${enc(S.run)}&ckpt=${enc(s.ckpt)}&bench=${s.bench}&filter=${s.filter}&n=6&seed=${s.seed}`);
    meta.textContent = `${d.total} 条符合 · 随机抽 ${d.items.length} 条` + (d.graded ? '' : ' · 这个存档没有逐条判分，对错未知');
    box.innerHTML = d.items.map(sampleCard).join('') || '<div class="panel empty-box">没有符合条件的样本</div>';
  } catch (e) {
    box.innerHTML = `<div class="panel empty-box">读取失败：${esc(e.message)}</div>`;
  }
  box.classList.remove('loading');
}

function sampleCard(x) {
  const badge = x.ok == null ? '<span class="badge na">未判</span>' : x.ok ? '<span class="badge ok">对</span>' : '<span class="badge no">错</span>';
  const cut = x.text.indexOf('</think>');
  const think = (cut >= 0 ? x.text.slice(0, cut) : x.text).replace(/^\s*<think>\s*/, '');
  const ans = cut >= 0 ? x.text.slice(cut + 8).trim() : '';
  const hl = t => esc(t).replace(/\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}/g, '<mark>\\boxed{$1}</mark>');
  const prompt = x.prompt || '', preview = prompt.replace(/\s+/g, ' ').slice(0, 160);
  return `<div class="sm">
    <div class="sm-h"><span class="id">${esc(S.sample.bench)} #${esc(x.id)}</span>${badge}<span>${fmt.int(x.toks)} tok</span>
      <span class="${x.finish === 'length' ? 'bad' : ''}">${x.finish === 'length' ? '截断' : esc(x.finish)}</span>
      ${x.rep ? '<span class="badge warn">复读</span>' : ''}${x.cut ? '<span>过长，中间省略</span>' : ''}</div>
    <details class="sm-q"><summary>${esc(preview)}${prompt.length > 160 ? '…' : ''}</summary><pre>${esc(prompt)}</pre></details>
    ${x.gold != null ? `<div class="sm-gold">标准答案<code>${esc(x.gold)}</code></div>` : ''}
    <details class="think" ${cut < 0 ? 'open' : ''}><summary>思考 · ${fmt.int(think.length)} 字符${cut < 0 ? ' · 没有闭合' : ''}</summary><pre>${hl(think)}</pre></details>
    ${cut >= 0 ? `<pre class="ans">${hl(ans) || '<span class="muted">（空）</span>'}</pre>` : ''}
  </div>`;
}

// ---------- system ----------

function gpuDefs() {
  const ids = S.gpuIds;
  const lastG = (g, k) => { for (let i = S.gpu.length - 1; i >= 0; i--) { const r = S.gpu[i].g[g]; if (r) return r[k]; } return null; };
  const mk = (id, title, k, f, yrange) => ({id: 'gpu_' + id, title, time: true, sync: 'gpu', fmt: f, yrange, height: 180,
    tipx: x => fmt.date(x).slice(5) + ':' + fmt.clock(x, true).slice(-2),
    series: () => ids.map((g, j) => ({label: 'GPU ' + g, color: PALETTE[j % PALETTE.length], width: 1.4})),
    data: () => {
      const cut = now() - S.gpuWin, rows = S.gpu.filter(r => r.t >= cut);
      return [rows.map(r => r.t), ...ids.map(g => rows.map(r => r.g[g] ? r.g[g][k] : null))];
    },
    head: () => ids.map((g, j) => `<span class="sw" style="color:${PALETTE[j % PALETTE.length]}">●</span>${esc(f(lastG(g, k)))}`).join('')});
  return [
    mk('util', 'gpu/utilization', 0, v => v == null ? '–' : Math.round(v) + '%', [0, 100]),
    mk('mem', 'gpu/memory', 1, v => v == null ? '–' : v.toFixed(1) + 'G', [0, 24]),
    mk('temp', 'gpu/temperature', 3, v => v == null ? '–' : Math.round(v) + '°C'),
    mk('power', 'gpu/power', 4, v => v == null ? '–' : Math.round(v) + 'W'),
  ];
}

function renderGpu() {
  if (!S.gpuIds.length) return;
  for (const d of gpuDefs()) {
    const c = card('#gpu-grid', d);
    c.set(d.data());
    c.head(d.head());
  }
}

// ---------- utilization ----------

// Ring chart: segments drawn clockwise from 12 o'clock over a track; values are fractions of the whole ring.
function donut(segs, center, sub, size = 124, w = 14) {
  const c = size / 2, r = (size - w) / 2, C = 2 * Math.PI * r;
  let off = 0, arcs = '';
  for (const s of segs) {
    const len = Math.max(0, Math.min(1, s.v)) * C;
    if (len > 0.5) arcs += `<circle cx="${c}" cy="${c}" r="${r}" fill="none" stroke="${s.color}" stroke-width="${w}"
      stroke-dasharray="${len.toFixed(2)} ${(C - len).toFixed(2)}" stroke-dashoffset="${(-off).toFixed(2)}"><title>${esc(s.label)}</title></circle>`;
    off += len;
  }
  return `<svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
    <g transform="rotate(-90 ${c} ${c})"><circle cx="${c}" cy="${c}" r="${r}" fill="none" stroke="var(--line)" stroke-width="${w}"/>${arcs}</g>
    <text x="${c}" y="${c + 2}" text-anchor="middle" class="dn-c">${esc(center)}</text>
    <text x="${c}" y="${c + 19}" text-anchor="middle" class="dn-s">${esc(sub)}</text></svg>`;
}

const lgRow = (color, label, value, note = '') =>
  `<div class="r"><i class="swatch" style="background:${color}"></i>${esc(label)}<b>${value}</b>${note ? `<span class="s">${note}</span>` : ''}</div>`;

// Latest SM clock per GPU (MHz) from the newest GPU sample that has it.
function smClock() {
  for (let i = S.gpu.length - 1; i >= 0; i--) {
    const v = Object.values(S.gpu[i].g).map(r => r[5]).filter(x => x != null);
    if (v.length) return v.reduce((a, b) => a + b, 0) / v.length;
  }
  return null;
}

// Per-step MFU / HFU (%) from the planned FLOPs of each step and its measured time.
function utilView() {
  if (!M || M.missing || M.run !== S.run || !M.gflops || !V || !R || !R.hw || R.name !== M.run || !V.step.length) return null;
  const peak = R.hw.tflops * 1e3 * (R.meta.world || 1);  // GFLOP/s of all GPUs
  const pct = (g, i) => g[V.step[i] - 1] != null ? 100 * g[V.step[i] - 1] / (V.secs[i] * peak) : null;
  const mfu = V.step.map((s, i) => pct(M.gflops, i)), hfu = V.step.map((s, i) => pct(M.gflops_hw, i));
  const agg = (g, from) => {
    let f = 0, t = 0;
    for (let i = from; i < V.step.length; i++) if (g[V.step[i] - 1] != null) { f += g[V.step[i] - 1]; t += V.secs[i]; }
    return t ? 100 * f / (t * peak) : null;
  };
  const k = Math.max(0, V.step.length - 50);
  return {mfu, hfu, mfu50: agg(M.gflops, k), hfu50: agg(M.gflops_hw, k), mfuAll: agg(M.gflops, 0), peak,
    tflops50: agg(M.gflops, k) / 100 * R.hw.tflops};
}

function renderUtil() {
  renderMfu();
  renderTime();
  renderMem();
}

function renderMfu() {
  const el = $('#u-mfu'), U = utilView();
  if (!U) {
    el.innerHTML = `<div class="util-h"><span>算力利用率 · MFU</span></div><div class="empty-box">${M && M.missing
      ? '需要这个 run 的 batch mix 数据（scripts/monitor/batch_mix.py 会一并算出每步 FLOPs）' : '等待训练数据…'}</div>`;
    if (cards.mfu) cards.mfu.destroy();
    $('#mfu-grid').hidden = true;
    return;
  }
  const hw = R.hw, fm = M.flops, clk = smClock(), m = U.mfu50, h = U.hfu50;
  el.innerHTML = `<div class="util-h"><span>算力利用率 · MFU</span><span class="st">近 50 步</span></div>
    <div class="util-body">${donut([{v: m / 100, color: BLUE, label: '有效计算'}, {v: (h - m) / 100, color: rgba(PURPLE, 0.75), label: '激活重算'}],
      m.toFixed(1) + '%', 'MFU')}
    <div class="lg">${lgRow(BLUE, '有效计算 MFU', m.toFixed(1) + '%', U.tflops50.toFixed(1) + ' TFLOPS/卡')}
      ${lgRow(rgba(PURPLE, 0.75), '激活重算', (h - m).toFixed(1) + '%', `HFU ${h.toFixed(1)}%`)}
      ${lgRow(cssv('--line'), '未用上的峰值', (100 - h).toFixed(1) + '%')}
      ${lgRow('transparent', '全程 MFU', U.mfuAll.toFixed(1) + '%')}
      ${clk ? lgRow('transparent', 'SM 频率', (clk / 1000).toFixed(2) + ' GHz', `按实际频率 MFU ≈ ${(m * hw.boost_mhz / clk).toFixed(1)}%`) : ''}</div></div>
    <div class="foot">峰值 ${hw.tflops} TFLOPS/卡：${esc(hw.name)} bf16 稠密、FP32 累加，按 ${hw.boost_mhz} MHz 加速频率（${esc(hw.src)}）。
      FLOPs = 6 × ${(fm.n_matmul / 1e6).toFixed(1)}M 矩阵权重 × token，加 ${fm.n_full_attn} 层全注意力的 causal 注意力项；
      线性注意力的递推部分（约占几个百分点）没算，所以略偏低。HFU 另加每层激活检查点的一次前向重算。</div>`;
  $('#mfu-grid').hidden = false;
  const raw = {label: 'MFU · 每步', color: cssv('--raw'), width: 1};
  const sm = ema(U.mfu, S.smooth), sh = ema(U.hfu, S.smooth);
  const def = {id: 'mfu', title: 'perf/mfu', height: 170, fmt: v => v.toFixed(1) + '%', end: 2, marks: true, sync: 'train',
    tipx: (x, i) => S.xmode === 'step' ? `step ${x}` : `step ${V.step[i]} · ${x.toFixed(2)}h`,
    series: () => [raw, {label: 'MFU', color: BLUE, width: 2}, {label: 'HFU（含重算）', color: PURPLE, width: 1.3, dash: [4, 3]}],
    data: () => [V.x, U.mfu, sm, sh]};
  const c = card('#mfu-grid', def);
  c.set(def.data());
  c.head(`<b>${fmt.n(lastOf(sm), 1)}%</b><span class="vs">平滑 MFU · HFU ${fmt.n(lastOf(sh), 1)}%</span>`);
}

function renderTime() {
  const el = $('#u-time'), T = R && R.timeline;
  if (!T || T.startup == null) {
    el.innerHTML = `<div class="util-h"><span>时间去向</span></div><div class="empty-box">${R ? '日志里找不到启动时间' : '等待训练数据…'}</div>`;
    return;
  }
  const save = T.saves.reduce((a, p) => a + p.secs, 0), tot = T.train + save + T.startup;
  const segs = [[GREEN, '训练步', T.train], [YELLOW, '存档与验证', save], [cssv('--dim'), '启动与其他', T.startup]];
  const pc = v => (100 * v / tot).toFixed(1) + '%';
  const done = R.status === 'finished';
  el.innerHTML = `<div class="util-h"><span>时间去向</span><span class="st">${done ? '全程' : '截至最新一步'} · ${fmt.dur(tot)}</span></div>
    <div class="util-body">${donut(segs.map(([c, l, v]) => ({v: v / tot, color: c, label: l})), pc(T.train), '在训练')}
    <div class="lg">${segs.map(([c, l, v]) => lgRow(c, l, fmt.dur(v), pc(v))).join('')}
      ${T.saves.length ? lgRow('transparent', '存档次数', T.saves.length, `平均 ${Math.round(save / T.saves.length)}s / 次`) : ''}
      ${!done && R.eta ? lgRow('transparent', '还剩', fmt.dur(R.eta)) : ''}</div></div>
    <div class="foot">从启动（日志里第一行 torchrun 时间）到最后一次写指标。存档与验证 = 每次存档时训练停下的时间（验证、导出 HF、断点续训存档），
      由导出目录的文件时间和每步耗时倒推，合计是准的；但验证在导出之前、没有文件时间可对，每次存档的验证会记到前一段，
      所以有一次验证（约 40 秒）记在了“启动与其他”里。启动与其他含读数据、加载模型、第一次验证，以及中途停机。</div>`;
}

function renderMem() {
  const el = $('#u-mem');
  const row = S.gpu.length ? S.gpu[S.gpu.length - 1] : null;
  if (!row) {
    el.innerHTML = `<div class="util-h"><span>显存</span></div><div class="empty-box">等待 GPU 采样…</div>`;
    return;
  }
  const ids = S.gpuIds.length ? S.gpuIds : Object.keys(row.g);
  const rings = ids.map((g, j) => {
    const r = row.g[g];
    if (!r) return '';
    const [used, total] = [r[1], r[2]], f = used / total;
    const color = f > 0.92 ? cssv('--bad') : f > 0.8 ? YELLOW : PALETTE[j % PALETTE.length];
    return `<div>${donut([{v: f, color, label: `已用 ${used.toFixed(1)}G`}], used.toFixed(1) + 'G', `/ ${total}G`, 92, 10)}
      <div class="cap">GPU ${esc(g)} · 余 ${(total - used).toFixed(1)}G</div></div>`;
  }).join('');
  const rm = R && R.mem != null ? R.mem : null;
  el.innerHTML = `<div class="util-h"><span>显存</span><span class="st">nvidia-smi · ${fmt.clock(row.t, true)}</span></div>
    <div class="mem-row">${rings}</div>
    <div class="foot">${rm != null ? `训练进程 rank 0 的 PyTorch 峰值分配 ${rm.toFixed(1)}G；nvidia-smi 读数更高，多出的是 PyTorch 缓存池和 CUDA 上下文。` : ''}
      超过 80% 标黄，超过 92% 标红。</div>`;
}

// ---------- chrome ----------

function renderRuns() {
  $('#runs').innerHTML = S.runs.map(r => `<button class="run ${r.name === S.run ? 'on' : ''}" data-run="${esc(r.name)}">
    <span class="dot" style="background:${runColor(r.name)}"></span>${esc(r.name)}<span class="st ${r.status}">${r.status}</span></button>`).join('');
}

function selectRun(name) {
  if (!name || name === S.run) return;
  S.run = name;
  localStorage.setItem('le2b.run', name);
  R = V = M = null;
  S.mixIdx = null;
  S.evals = null;
  S.evalsRun = null;
  S.sample.ckpt = null;
  $('#sample-list').innerHTML = '';
  resetCharts('');
  for (const id of Object.keys(cards)) if (id.startsWith('ev_')) { cards[id].el.remove(); delete cards[id]; }
  renderRuns();
  renderRunCard();
  renderMix();
  refresh();
}

function setOnline(ok) {
  if (ok) S.okAt = Date.now();
  S.online = ok;
  const live = $('#live');
  live.classList.toggle('on', ok);
  live.classList.toggle('off', !ok);
  $('#offline').hidden = ok || (S.okAt > 0 && Date.now() - S.okAt < 20000);
}

function tickClock() {
  $('#clock').textContent = fmt.clock(now(), true);
  $('#live-text').textContent = S.online == null ? 'connecting' : S.online ? `live · ${fmt.span((Date.now() - S.okAt) / 1000)}` : 'offline';
  const age = $('#rc-age');
  if (age && R) age.textContent = fmt.span(now() - R.updated);
}

function seg(id, value, onPick) {
  const el = $('#' + id);
  const mark = v => $$('button', el).forEach(b => b.classList.toggle('on', b.dataset.v === String(v)));
  mark(value);
  el.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    mark(b.dataset.v);
    onPick(b.dataset.v);
  });
}

function rerenderAll() {
  resetCharts('');
  if (R) { V = buildView(); renderRun(); }
  renderMix();
  renderUtil();
  renderEvals();
  renderGpu();
}

function init() {
  document.documentElement.dataset.theme = localStorage.getItem('le2b.theme') || 'dark';
  $('#theme').addEventListener('click', () => {
    const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t;
    localStorage.setItem('le2b.theme', t);
    rerenderAll();
  });
  $('#runs').addEventListener('click', e => { const b = e.target.closest('.run'); if (b) selectRun(b.dataset.run); });
  seg('xmode', S.xmode, v => {
    S.xmode = v;
    localStorage.setItem('le2b.xmode', v);
    for (const id of ['loss', 'val', 'lr', 'gnorm', 'secs', 'tps', 'mix', 'mfu']) cards[id] && cards[id].destroy();
    if (R) { V = buildView(); renderRun(); }
    renderMix();
  });
  seg('ymode', S.ylog ? 'log' : 'linear', v => { S.ylog = v === 'log'; localStorage.setItem('le2b.ylog', S.ylog ? '1' : '0'); rerenderAll(); });
  const mixSeg = (id, key, store) => seg(id, S[key], v => {
    S[key] = key === 'mixWin' ? +v : v;
    localStorage.setItem(store, v);
    cards.mix && cards.mix.destroy();
    renderMix();
  });
  mixSeg('mix-metric', 'mixMetric', 'le2b.mixmetric');
  mixSeg('mix-level', 'mixLevel', 'le2b.mixlevel');
  mixSeg('mix-win', 'mixWin', 'le2b.mixwin');
  seg('gpuwin', S.gpuWin, v => { S.gpuWin = +v; localStorage.setItem('le2b.gpuwin', v); resetCharts('gpu_'); renderGpu(); });
  seg('s-bench', S.sample.bench, v => { S.sample.bench = v; loadSamples(); });
  seg('s-filter', S.sample.filter, v => { S.sample.filter = v; loadSamples(); });
  $('#s-ckpt').addEventListener('change', e => { S.sample.ckpt = e.target.value; loadSamples(); });
  $('#s-more').addEventListener('click', () => { S.sample.seed++; loadSamples(); });
  const sm = $('#smooth');
  sm.value = S.smooth;
  $('#smooth-v').textContent = S.smooth.toFixed(2);
  sm.addEventListener('input', () => {
    S.smooth = +sm.value;
    $('#smooth-v').textContent = S.smooth.toFixed(2);
    localStorage.setItem('le2b.smooth', sm.value);
    if (R) renderRun();
  });
  $('#api-show').textContent = API || location.origin;
  $('#foot-api').textContent = 'api ' + (API || location.origin);
  $('#api-in').value = API;
  $('#api-set').addEventListener('click', () => {
    API = $('#api-in').value.trim().replace(/\/$/, '');
    localStorage.setItem('le2b.api', API);
    location.reload();
  });
  const secs = $$('main section[id]').filter(s => s.id !== 'offline');
  const io = new IntersectionObserver(es => {
    for (const e of es) if (e.isIntersecting) $$('#nav a').forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id));
  }, {rootMargin: '-70px 0px -60% 0px'});
  secs.forEach(s => io.observe(s));
  setInterval(tickClock, 1000);
  tickClock();
  refresh();
  setInterval(refresh, POLL_MS);
}

init();
