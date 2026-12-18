"use strict";
// FWF training monitor. Data comes from branch `live` of the site repo (written every minute by the server's
// collector) through the GitHub contents API; on localhost or with ?local it reads ./live/ instead.

const REPO = "heyxingxing/heyxingxing.github.io";
const BRANCH = "live";
const LOCAL = /^(localhost|127\.0\.0\.1)$/.test(location.hostname) || new URLSearchParams(location.search).has("local");
const POLL_MS = LOCAL ? 30000 : 120000;
const MODEL_COLORS = { base: "#9ca3af", ckpt100: "#a78bfa", ckpt196: "#f97316" };
const RUN_COLORS = ["#f97316", "#3b82f6", "#22c55e", "#a78bfa", "#eab308", "#ec4899"];
const S = { summary: null, data: null, x: "step", scale: "linear", smooth: 0.6, hidden: new Set(), strata: "generator", metric: "ba",
  strataSet: null, outcome: "", seen: null, dsLimit: 60, error: null };

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (x, d = 1) => (x == null ? "-" : (x * 100).toFixed(d) + "%");
const num = (x, d = 3) => (x == null ? "-" : Number(x).toFixed(d));
const BJ = new Intl.DateTimeFormat("zh-CN", { timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
const BJ_HM = new Intl.DateTimeFormat("zh-CN", { timeZone: "Asia/Shanghai", hour: "2-digit", minute: "2-digit", hour12: false });
const BJ_DHM = new Intl.DateTimeFormat("zh-CN", { timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", hour12: false });
const bj = (t) => (t ? BJ.format(new Date(t * 1000)) : "-");
const bjShort = (t) => (t ? BJ_DHM.format(new Date(t * 1000)) : "-");
function dur(s) {
  if (s == null || !isFinite(s)) return "-";
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d ? `${d}d ${String(h).padStart(2, "0")}h` : h ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m ${String(s % 60).padStart(2, "0")}s`;
}
const modelColor = (m) => MODEL_COLORS[m] || "#22c55e";

// ---------------------------------------------------------------- data access

function url(path) {
  return LOCAL ? `live/${path}` : `https://api.github.com/repos/${REPO}/contents/live/${path}?ref=${BRANCH}`;
}
async function getJSON(path) {
  let res = await fetch(url(path), { cache: "no-cache", headers: LOCAL ? {} : { Accept: "application/vnd.github.v3.raw" } });
  if (!LOCAL && (res.status === 403 || res.status === 429)) {
    // Out of unauthenticated API calls: raw files are not rate-limited but may be up to ~5 minutes stale.
    const raw = await fetch(`https://raw.githubusercontent.com/${REPO}/${BRANCH}/live/${path}`).catch(() => null);
    if (raw && raw.ok) return raw.json();
  }
  if (!res.ok) {
    const err = new Error(`HTTP ${res.status}`);
    err.status = res.status;
    err.reset = res.headers.get("x-ratelimit-reset");
    throw err;
  }
  return res.json();
}
function showError(err) {
  const b = $("#banner");
  if (!err) { b.hidden = true; return; }
  b.hidden = false;
  if (err.status === 403 || err.status === 429) {
    const at = err.reset ? BJ_HM.format(new Date(err.reset * 1000)) : "一小时内";
    b.textContent = `GitHub API 的免登录访问次数用完了（每个 IP 每小时 60 次），${at} 后恢复。下面是上次取到的数据。`;
  } else {
    b.textContent = `取数据失败（${err.message}），稍后自动重试。下面是上次取到的数据。`;
  }
}

async function poll() {
  try {
    S.summary = await getJSON("summary.json");
    S.error = null;
    render();
  } catch (err) {
    S.error = err;
  }
  showError(S.error);
}
async function loadData() {
  try {
    S.data = await getJSON("data.json");
    renderData();
  } catch (err) {
    $("#ds-list").innerHTML = `<div class="empty">训练数据没取到：${esc(err.message)}</div>`;
  }
}

// ---------------------------------------------------------------- charts

function ema(ys, w) {
  if (!w) return ys;
  let acc = 0, n = 0;
  return ys.map((v) => {
    if (v == null || !isFinite(v)) return null;
    acc = acc * w + (1 - w) * v;
    n += 1;
    return acc / (1 - Math.pow(w, n));
  });
}
function niceTicks(lo, hi, count) {
  if (!(hi > lo)) { hi = lo + 1; }
  const raw = (hi - lo) / count, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}
function fmtTick(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(0) + "k";
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return +v.toFixed(2) + "";
  if (a === 0) return "0";
  if (a < 1e-3) return v.toExponential(0);
  return +v.toPrecision(2) + "";
}
function bisect(xs, x) {
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] < x) lo = mid; else hi = mid; }
  return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
}

// spec: {title, series: [{name, color, x, y, dash, points}], time, log, smooth, yfmt, note}
function lineChart(el, spec) {
  el.className = "chart";
  const series = spec.series.filter((s) => s.x.length);
  const last = series[0] ? series[0].y.filter((v) => v != null).slice(-1)[0] : null;
  el.innerHTML = `<div class="ctitle"><span>${esc(spec.title)}${spec.note ? ` <span class="dim">${esc(spec.note)}</span>` : ""}</span>` +
    `<span class="last">${last == null ? "" : (spec.yfmt || fmtTick)(last)}</span></div>`;
  if (!series.length) { el.insertAdjacentHTML("beforeend", `<div class="empty">还没有数据</div>`); return; }
  const W = Math.max(300, el.clientWidth - 24), H = 190, L = 46, R = 10, T = 8, B = 22;
  const log = spec.log;
  const smoothW = spec.smooth || 0;
  const drawn = series.map((s) => ({ ...s, ys: s.points ? s.y : ema(s.y, smoothW) }));
  let xs = [], ys = [];
  drawn.forEach((s) => { xs = xs.concat(s.x); ys = ys.concat(s.y, s.ys); });
  ys = ys.filter((v) => v != null && isFinite(v) && (!log || v > 0));
  let x0 = Math.min(...xs), x1 = Math.max(...xs);
  if (x1 === x0) { x0 -= 1; x1 += 1; }
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (spec.yMin != null) y0 = Math.min(y0, spec.yMin);
  if (spec.yMax != null) y1 = Math.max(y1, spec.yMax);
  if (y1 === y0) { y0 -= Math.abs(y0) * 0.1 || 1; y1 += Math.abs(y1) * 0.1 || 1; }
  const pad = (y1 - y0) * 0.06;
  if (!log) { y0 -= pad; y1 += pad; }
  const ly = (v) => (log ? Math.log10(v) : v);
  const Y0 = ly(y0), Y1 = ly(y1);
  const px = (x) => L + ((x - x0) / (x1 - x0)) * (W - L - R);
  const py = (y) => T + (1 - (ly(y) - Y0) / (Y1 - Y0)) * (H - T - B);
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  const yt = log ? (() => { const t = []; for (let e = Math.floor(Y0); e <= Math.ceil(Y1); e++) [1, 2, 5].forEach((m) => { const v = m * Math.pow(10, e); if (v >= y0 && v <= y1) t.push(v); }); return t; })()
    : niceTicks(y0, y1, 4);
  yt.forEach((v) => { svg += `<line class="gridline" x1="${L}" x2="${W - R}" y1="${py(v)}" y2="${py(v)}"/><text x="${L - 6}" y="${py(v) + 3}" text-anchor="end">${fmtTick(v)}</text>`; });
  if (spec.mark) svg += `<line class="mark" x1="${px(spec.mark.x)}" x2="${px(spec.mark.x)}" y1="${T}" y2="${H - B}"/>` +
    `<text x="${px(spec.mark.x) - 4}" y="${T + 10}" text-anchor="end">${esc(spec.mark.label)}</text>`;
  const xt = spec.time ? niceTimeTicks(x0, x1) : niceTicks(x0, x1, 5);
  xt.forEach((v) => {
    const label = spec.time ? (x1 - x0 > 86400 ? bjShort(v) : BJ_HM.format(new Date(v * 1000))) : fmtTick(v);
    svg += `<text x="${px(v)}" y="${H - 6}" text-anchor="middle">${label}</text>`;
  });
  const path = (x, y) => {
    let d = "", pen = false;
    for (let i = 0; i < x.length; i++) {
      const v = y[i];
      if (v == null || !isFinite(v) || (log && v <= 0)) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${px(x[i]).toFixed(1)},${py(v).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  drawn.forEach((s) => {
    if (smoothW && !s.points) svg += `<path d="${path(s.x, s.y)}" fill="none" stroke="${s.color}" stroke-opacity=".22" stroke-width="1"/>`;
    svg += `<path d="${path(s.x, s.ys)}" fill="none" stroke="${s.color}" stroke-width="1.6" ${s.dash ? 'stroke-dasharray="4 3"' : ""}/>`;
    if (s.points || s.x.length < 30) s.x.forEach((x, i) => { if (s.ys[i] != null) svg += `<circle cx="${px(x)}" cy="${py(s.ys[i])}" r="2.6" fill="${s.color}"/>`; });
  });
  svg += `<line class="cross" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/>`;
  svg += `<rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/></svg>`;
  el.insertAdjacentHTML("beforeend", svg);
  const svgEl = el.querySelector("svg"), cross = svgEl.querySelector(".cross"), tip = $("#tip");
  svgEl.addEventListener("mousemove", (ev) => {
    const r = svgEl.getBoundingClientRect();
    const sx = ((ev.clientX - r.left) / r.width) * W;
    if (sx < L || sx > W - R) return;
    const xv = x0 + ((sx - L) / (W - L - R)) * (x1 - x0);
    let near = null, lines = [];
    drawn.forEach((s) => {
      const i = bisect(s.x, xv);
      if (near == null || Math.abs(s.x[i] - xv) < Math.abs(near - xv)) near = s.x[i];
      const raw = s.y[i], sm = s.ys[i];
      if (raw == null) return;
      const fmt = spec.yfmt || ((v) => (+v).toPrecision(4));
      lines.push(`<div><span class="sw" style="background:${s.color}"></span>${esc(s.name)}: ${fmt(raw)}${smoothW && !s.points && sm != null ? ` <span class="dim">平滑 ${fmt(sm)}</span>` : ""}</div>`);
    });
    if (near == null) return;
    cross.setAttribute("x1", px(near)); cross.setAttribute("x2", px(near)); cross.setAttribute("visibility", "visible");
    const head = spec.time ? bj(near) : `step ${near}`;
    tip.innerHTML = `<div class="dim">${head}</div>${lines.join("")}`;
    tip.hidden = false;
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = ev.clientY + 14 + "px";
  });
  svgEl.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; });
}
function niceTimeTicks(t0, t1) {
  const span = t1 - t0;
  const steps = [300, 600, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800];
  const step = steps.find((s) => span / s <= 6) || 172800;
  const off = 8 * 3600; // align to Beijing hours
  const out = [];
  for (let t = Math.ceil((t0 + off) / step) * step - off; t <= t1; t += step) out.push(t);
  return out;
}

// ---------------------------------------------------------------- header, cards

function renderHeader() {
  const s = S.summary;
  const c = s.cost;
  $("#cost-cny").textContent = "¥" + Math.round(c.teacher_cny).toLocaleString();
  $("#cost-cny").title = c.teacher_runs.map((r) => `${r.run} (${r.model}): ${r.trajectories} 条, ¥${r.cny}`).join("\n");
  $("#cost-gpu").textContent = c.gpu_hours.toFixed(1);
  $("#cost-gpu").title = c.gpu_parts.map((p) => `${p.what}: ${p.hours} 卡时`).join("\n");
}
function tickClock() {
  $("#clock").textContent = BJ_HM.format(new Date()) + ":" + String(new Date().getSeconds()).padStart(2, "0");
  if (S.summary) {
    const age = Date.now() / 1000 - S.summary.updated;
    const f = $("#fresh");
    f.textContent = age < 90 ? `${Math.round(age)}s 前` : `${dur(age)} 前`;
    f.style.color = age > 600 ? "var(--accent)" : "";
  }
}
function delta(now, first, lowerIsBetter) {
  if (now == null || first == null) return "";
  const d = now - first, good = lowerIsBetter ? d < 0 : d > 0;
  return `<span class="${good ? "up" : "down"}">${d < 0 ? "▼" : "▲"}${Math.abs(d).toFixed(3)}</span>`;
}
function renderRuns() {
  const box = $("#runs");
  box.innerHTML = S.summary.train.map((r, k) => {
    const color = RUN_COLORS[k % RUN_COLORS.length];
    const elapsed = (r.ended || Date.now() / 1000) - (r.started || 0);
    const p = r.max_steps ? r.step / r.max_steps : 0;
    const recipe = r.recipe ? Object.entries(r.recipe).map(([k2, v]) => `<tr><td>${esc(k2)}</td><td>${esc(v)}</td></tr>`).join("") : "";
    const trainable = (r.params || "").match(/\(([\d.]+M) Trainable \[([\d.]+%)\]/);
    return `<div class="card">
      <div class="head"><span><span class="dot" style="background:${color}"></span><span class="name">${esc(r.name)}</span></span>
        <span class="pill ${r.status}">${esc({ running: "训练中", finished: "已完成", failed: "失败", stopped: "已停止" }[r.status] || r.status)}</span>
        <span class="big">step ${r.step}<span class="dim">/${r.max_steps ?? "?"}</span></span>
        <span class="dim">${dur(elapsed)} · ${bjShort(r.started)} 起${r.ended ? ` · ${bjShort(r.ended)} 止` : ""}</span></div>
      <div class="bar"><i style="width:${(p * 100).toFixed(1)}%;background:${color}"></i></div>
      <div class="kv">
        <div><span class="k">eval loss · 对比第一次</span><span class="v">${num(r.last.eval_loss)}${delta(r.last.eval_loss, r.first.eval_loss, true)}</span></div>
        <div><span class="k">train loss · 对比 step 1</span><span class="v">${num(r.last.loss)}${delta(r.last.loss, r.first.loss, true)}</span></div>
        <div><span class="k">eval token acc</span><span class="v">${pct(r.last.eval_token_acc)}</span></div>
        <div><span class="k">最好的检查点</span><span class="v">${r.best ? `step ${r.best.step}` : "-"}</span></div>
        <div><span class="k">${r.status === "running" ? "预计剩余" : "epoch"}</span><span class="v">${r.status === "running" ? dur(r.eta_s) : num(r.epoch, 2)}</span></div>
        <div><span class="k">可训练参数</span><span class="v">${trainable ? `${trainable[1]} · ${trainable[2]}` : "-"}</span></div>
        <div><span class="k">启动次数</span><span class="v">${r.attempts}</span></div>
        <div><span class="k">GPU</span><span class="v">${r.gpus ?? "-"} × RTX 3090</span></div>
      </div>
      ${recipe ? `<details class="recipe"><summary>配方</summary><table>${recipe}</table></details>` : ""}
    </div>`;
  }).join("");
}
function renderLanes() {
  const lanes = [];
  S.summary.eval.sets.forEach((set) => set.models.forEach((m) => lanes.push({ set, m })));
  let show = lanes.filter((l) => l.m.status === "running" || l.m.status === "paused");
  if (!show.length) show = lanes.filter((l) => l.m.status === "done").sort((a, b) => (b.m.last || 0) - (a.m.last || 0)).slice(0, 2);
  $("#lanes").innerHTML = show.map(({ set, m }) => {
    const p = m.total ? m.done / m.total : 0;
    return `<div class="card">
      <div class="head"><span><span class="dot" style="background:${modelColor(m.model)}"></span><span class="name">${esc(set.name)} · ${esc(m.name)}</span></span>
        <span class="pill ${m.status === "running" ? "running" : ""}">${esc({ running: "评测中", paused: "暂停", done: "已完成", waiting: "排队" }[m.status] || m.status)}</span></div>
      <div class="bar"><i style="width:${(p * 100).toFixed(1)}%;background:${modelColor(m.model)}"></i></div>
      <div class="kv">
        <div><span class="k">完成</span><span class="v">${m.done}<span class="dim">/${m.total}</span></span></div>
        <div><span class="k">平衡准确率</span><span class="v">${pct(m.ba)}</span></div>
        <div><span class="k">每分钟</span><span class="v">${m.rate_per_min ?? "-"}</span></div>
        <div><span class="k">预计剩余</span><span class="v">${m.eta_s ? dur(m.eta_s) : "-"}</span></div>
        <div><span class="k">真 / 假召回</span><span class="v"><span class="real">${pct(ratio(m.real), 0)}</span> / <span class="fake">${pct(ratio(m.fake), 0)}</span></span></div>
        <div><span class="k">无结论</span><span class="v">${m.no_verdict ?? "-"}</span></div>
      </div></div>`;
  }).join("");
}
const ratio = (pair) => (pair && pair[1] ? pair[0] / pair[1] : null);

// ---------------------------------------------------------------- metric grid

function renderMetrics() {
  const runs = S.summary.train;
  $("#legend").innerHTML = runs.map((r, k) => `<label><input type="checkbox" data-run="${esc(r.id)}" ${S.hidden.has(r.id) ? "" : "checked"}>
    <span class="dot" style="background:${RUN_COLORS[k % RUN_COLORS.length]}"></span>${esc(r.name)}</label>`).join("");
  $("#legend").querySelectorAll("input").forEach((i) => i.addEventListener("change", () => {
    i.checked ? S.hidden.delete(i.dataset.run) : S.hidden.add(i.dataset.run);
    renderMetrics();
  }));
  const visible = runs.map((r, k) => ({ r, color: RUN_COLORS[k % RUN_COLORS.length] })).filter(({ r }) => !S.hidden.has(r.id));
  const xi = S.x === "step" ? 0 : 1;
  const mk = (key, col, opts = {}) => visible.map(({ r, color }) => {
    const rows = r.series[key];
    return { name: opts.label ? `${r.name} ${opts.label}` : r.name, color: opts.color || color, dash: opts.dash,
      x: rows.map((row) => row[xi]), y: rows.map((row) => row[col]), points: opts.points };
  });
  const panels = [
    { title: "train/loss", series: mk("train", 2) },
    { title: "eval/loss", series: mk("eval", 2, { points: true }), note: "84 条 val 轨迹" },
    { title: "token_acc", series: [...mk("train", 3, { label: "train" }), ...mk("eval", 3, { label: "eval", color: "#3b82f6", points: true })], yfmt: (v) => pct(v) },
    { title: "train/grad_norm", series: mk("train", 4) },
    { title: "train/learning_rate", series: mk("train", 5), noSmooth: true },
    { title: "perf/秒每步", series: mk("speed", 2), note: "含 eval 的那一步会跳高" },
    { title: "perf/显存峰值 GiB", series: mk("train", 6), noSmooth: true, note: "swift 报告的单卡峰值" },
  ];
  const grid = $("#grid");
  grid.innerHTML = "";
  panels.forEach((p) => {
    const el = document.createElement("div");
    grid.appendChild(el);
    lineChart(el, { ...p, time: S.x === "time", log: S.scale === "log", smooth: p.noSmooth ? 0 : S.smooth });
  });
  const sys = S.summary.system;
  const col = (key, name, color) => ({ name, color, x: sys.t, y: sys[key] });
  const sysPanels = [
    { title: "gpu/利用率 %", series: [col("gpu0_util", "GPU0", "#f97316"), col("gpu1_util", "GPU1", "#3b82f6")], yMin: 0, yMax: 100 },
    { title: "gpu/显存 GiB", series: [col("gpu0_mem", "GPU0", "#f97316"), col("gpu1_mem", "GPU1", "#3b82f6")], yMin: 0, yMax: 24, note: "上限 24" },
    { title: "容器/常驻内存 GiB", series: [col("rss", "RSS", "#22c55e")], yMin: 0, yMax: 48, note: "上限 48" },
  ];
  const sg = $("#grid-sys");
  sg.innerHTML = "";
  sysPanels.forEach((p) => {
    const el = document.createElement("div");
    sg.appendChild(el);
    lineChart(el, { ...p, time: true, smooth: 0, yfmt: (v) => (+v).toFixed(1) });
  });
}

// ---------------------------------------------------------------- eval

function mini(r, color) {
  return r == null ? "" : `<span class="mini"><i style="width:${(r * 100).toFixed(0)}%;background:${color}"></i></span>`;
}
// better: 1 = higher is better, -1 = lower is better, 0 = neither (deltas stay neutral)
const METRICS = {
  ba: { get: (m) => m.ba, pct: true, better: 1, note: "平衡准确率 = (真片召回 + 假片召回) / 2，不受真假比例影响；没给结论的算错。" },
  real: { get: (m) => ratio(m.real), pct: true, better: 1, note: "真片召回 = 真视频里判成真的比例。" },
  fake: { get: (m) => ratio(m.fake), pct: true, better: 1, note: "假片召回 = 假视频里判成假的比例。" },
  nv: { get: (m) => (m.done ? (m.no_verdict || 0) / m.done : null), pct: true, better: -1, note: "无结论率 = 没给出真/假判断的比例，越低越好，所以下降标绿。" },
  calls: { get: (m) => m.calls_mean, digits: 2, unit: "次", better: 0, note: "每条视频平均调用几次工具。" },
  sec: { get: (m) => m.sec_median, digits: 0, unit: "秒", better: 0, note: "每条视频用时的中位数。" },
};
const metricFmt = (M) => (v) => (v == null ? "—" : M.pct ? (v * 100).toFixed(1) : v.toFixed(M.digits));
function barChart(el, spec) {
  if (!spec.groups.length) { el.innerHTML = `<div class="empty">还没有数据</div>`; return; }
  const W = Math.max(320, el.clientWidth), H = 220, L = spec.left || 44, R = 0, T = 18, B = 24;
  const vals = spec.groups.flatMap((g) => g.bars.map((b) => b.v)).filter((v) => v != null);
  const top = spec.max || Math.max(...vals, 0) * 1.15 || 1;
  const py = (v) => T + (1 - v / top) * (H - T - B);
  const gw = (W - L - R) / spec.groups.length, n = Math.max(1, ...spec.groups.map((g) => g.bars.length)), gap = 4;
  const bw = Math.min(44, (gw * 0.7 - gap * (n - 1)) / n);
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  niceTicks(0, top, 4).forEach((v) => {
    svg += `<line class="gridline" x1="${L}" x2="${W - R}" y1="${py(v)}" y2="${py(v)}"/><text x="${L - 6}" y="${py(v) + 3}" text-anchor="end">${spec.tick(v)}</text>`;
  });
  spec.groups.forEach((g, i) => {
    const cx = L + gw * (i + 0.5), x0 = cx - (g.bars.length * bw + (g.bars.length - 1) * gap) / 2;
    g.bars.forEach((b, j) => {
      if (b.v == null) return;
      const x = x0 + j * (bw + gap), y = py(b.v);
      svg += `<rect x="${x}" y="${y}" width="${bw}" height="${Math.max(0, py(0) - y)}" rx="2" fill="${b.color}" opacity="${b.partial ? 0.5 : 1}"><title>${esc(b.tip)}</title></rect>`;
      svg += `<text class="bv" x="${x + bw / 2}" y="${y - 5}" text-anchor="middle">${spec.fmt(b.v)}</text>`;
    });
    svg += `<text class="bl" x="${cx}" y="${H - 6}" text-anchor="middle">${esc(g.label)}</text>`;
  });
  el.innerHTML = svg + `<line class="axis" x1="${L}" x2="${W - R}" y1="${py(0)}" y2="${py(0)}"/></svg>`;
}
function renderEval() {
  const all = S.summary.eval.sets;
  const sets = all.filter((s) => s.models.some((m) => m.done));
  const M = METRICS[S.metric], fmt = metricFmt(M);
  const order = new Map();
  sets.forEach((s) => s.models.forEach((m) => { if (!order.has(m.model)) order.set(m.model, m.name); }));
  const models = [...order].map(([model, name]) => ({ model, name }));
  const find = (set, key) => set.models.find((m) => m.model === key && m.done);
  const label = (s) => `${s.name}（${s.n.toLocaleString()}）`;

  // bars: only models evaluated on every set, so each group has the same bars
  const onAll = models.filter((x) => sets.every((s) => find(s, x.model)));
  const shown = onAll.length ? onAll : models;
  // On wide screens the table's first column is as wide as the chart's left margin, so each set column sits under its bars.
  const W = $("#eval-bars").clientWidth, left = W >= 760 ? Math.round(Math.min(260, W * 0.24)) : 0;
  $("#eval-legend").innerHTML = shown.map((x) => `<span><i class="sw" style="background:${modelColor(x.model)}"></i>${esc(x.name)}</span>`).join("");
  barChart($("#eval-bars"), {
    fmt, left, max: M.pct ? 1 : null, tick: (v) => (M.pct ? (v * 100).toFixed(0) + "%" : fmtTick(v)),
    groups: sets.map((s) => ({ label: W >= 600 ? label(s) : s.name, bars: shown.map((x) => {
      const m = find(s, x.model);
      return { color: modelColor(x.model), v: m ? M.get(m) : null, partial: m && m.done < m.total,
        tip: m ? `${x.name} · ${s.name}: ${fmt(M.get(m))}${M.unit || "%"}${m.done < m.total ? `（${m.done}/${m.total}，未跑完）` : ""}` : "" };
    }) })),
  });

  // paper-style table: change vs the step-0 model as small text, best per column in bold
  let html = `<table class="t paper${left ? " cols" : ""}">${left ? `<colgroup><col style="width:${left}px"></colgroup>` : ""}<tr><th>模型（${M.unit || "%"}）</th>${sets.map((s) => `<th class="num" title="${esc(s.about || "")}">${esc(label(s))}</th>`).join("")}</tr>`;
  const best = sets.map((s) => {
    if (!M.better) return null;
    const vs = s.models.filter((m) => m.done).map(M.get).filter((v) => v != null);
    return vs.length > 1 ? (M.better > 0 ? Math.max(...vs) : Math.min(...vs)) : null;
  });
  models.forEach((x) => {
    html += `<tr><td><span class="dot" style="background:${modelColor(x.model)}"></span>${esc(x.name)}</td>`;
    sets.forEach((s, i) => {
      const m = find(s, x.model), v = m ? M.get(m) : null;
      if (v == null) { html += `<td class="num dim">—</td>`; return; }
      const b = s.models.find((y) => y.step === 0 && y.done && y !== m);
      let d = "";
      if (b && M.get(b) != null) {
        const dv = v - M.get(b), shownD = M.pct ? dv * 100 : dv, tone = Math.abs(shownD) < 0.05 || !M.better ? "" : dv * M.better > 0 ? "up" : "dn";
        d = `<sub class="${tone}">${shownD > 0 ? "+" : ""}${shownD.toFixed(M.pct ? 1 : M.digits)}</sub>`;
      }
      const prog = m.done < m.total ? `<span class="prog">${m.done}/${m.total}</span>` : "";
      html += `<td class="num${best[i] != null && v === best[i] ? " best" : ""}">${fmt(v)}${d}${prog}</td>`;
    });
    html += "</tr>";
  });
  $("#eval-table").innerHTML = html + "</table>";
  let note = M.note + (sets.some((s) => s.models.some((m) => m.step === 0)) ? " 小字是相对底座（step 0）的变化。" : "");
  if (S.metric === "ba") sets.forEach((s) => {
    const off = s.models.filter((m) => m.done && m.official && m.official.macro != null);
    if (off.length) note += ` ${s.name} 官方口径（${Object.keys(off[0].official.groups).length} 组宏平均）：${off.map((m) => `${m.name} ${pct(m.official.macro)}`).join("，")}。`;
  });
  $("#eval-note").textContent = note;
  $("#eval-about").innerHTML = all.map((s) => `<div><b>${esc(s.name)}</b>：${esc(s.about || "")}</div>`).join("");

  // checkpoint curve on the checkpoint-choosing set
  const val = sets.find((s) => s.id === "val300");
  const ck = $("#ckpt-chart");
  const lines = [
    { name: "平衡准确率", color: "#f97316", get: (m) => m.ba },
    { name: "真片召回", color: "#3b82f6", get: (m) => ratio(m.real), dash: true },
    { name: "假片召回", color: "#ef4444", get: (m) => ratio(m.fake), dash: true },
  ];
  $("#ckpt-legend").innerHTML = lines.map((l) => `<span><i class="ln${l.dash ? " dash" : ""}" style="border-color:${l.color}"></i>${l.name}</span>`).join("");
  if (val) {
    const ms = val.models.filter((m) => m.done === m.total).sort((a, b) => a.step - b.step);
    const pick = ms.filter((m) => m.step > 0).sort((a, b) => b.ba - a.ba)[0];
    lineChart(ck, { title: `${val.name}（${val.n} 条）`, time: false, yfmt: (v) => pct(v), yMin: 0.3, yMax: 0.9,
      mark: pick && { x: pick.step, label: `val 最高：step ${pick.step}` },
      series: lines.map((l) => ({ name: l.name, color: l.color, dash: l.dash, points: true, x: ms.map((m) => m.step), y: ms.map(l.get) })) });
  }
  renderBaselines();
  renderStrata();
  renderOfficial();
}
const balanced = (r, f) => (r && f && r[1] && f[1] ? (r[0] / r[1] + f[0] / f[1]) / 2 : null);
function renderBaselines() {
  const sets = S.summary.eval.sets, base = S.summary.eval.baselines;
  const dev = sets.find((s) => s.id === "dev200");
  // Prefer balanced accuracy; fall back to what the source reports, and say so on the row.
  const theirs = (b, paper) => {
    const v = balanced(b.real, b.fake);
    return { name: b.model, v: v ?? b.macro ?? b.acc, note: b.note, paper, tag: v == null && b.macro == null ? "准确率" : "" };
  };
  const ours = (pick) => (dev ? dev.models : []).filter((m) => m.done && m.subsets && m.subsets[pick]).map((m) => {
    const sub = m.subsets[pick], v = balanced(sub.real, sub.fake);
    return { name: m.name, model: m.model, v: v ?? sub.acc, tag: v == null ? "准确率" : "", note: `${sub.n} 条` };
  });
  const groups = [];
  [["chosen96", "chosen96（开发集里的 96 条）"], ["clean100", "clean100（开发集里的 100 条）"]].forEach(([id, title]) =>
    groups.push({ title, rows: [...ours(id), ...base.filter((b) => b.set === id).map((b) => theirs(b, false))] }));
  ["gbpp", "mintvid"].forEach((id) => {
    const set = sets.find((s) => s.id === id);
    if (!set) return;
    const rows = set.models.filter((m) => m.done).map((m) => {
      const official = id === "mintvid" && m.official && m.official.macro != null;
      return { name: m.name, model: m.model, v: official ? m.official.macro : m.ba, tag: id === "mintvid" && !official ? "平衡准确率" : "",
        note: `${m.done}/${m.total} 条${m.done < m.total ? "（未跑完）" : ""}${official ? " · 官方宏平均" : ""}` };
    });
    base.filter((b) => b.set === id).forEach((b) => rows.push(theirs(b, true)));
    groups.push({ title: `${set.name}（${set.n.toLocaleString()} 条）`, rows });
  });
  $("#baselines").innerHTML = groups.map((g) => `<div class="group-title">${esc(g.title)}</div>` + g.rows.map((r) => {
    const color = r.model ? modelColor(r.model) : "var(--teal)";
    return `<div class="hbar" title="${esc(r.note || "")}"><span class="lab">${esc(r.name)}${r.tag ? ` <span class="dim">${r.tag}</span>` : ""}</span>
      <span class="track ${r.paper ? "paper" : ""}"><i style="width:${((r.v || 0) * 100).toFixed(1)}%;background:${color};opacity:${r.paper ? 0.45 : 1}"></i></span>
      <span class="val">${pct(r.v)}</span></div>`;
  }).join("")).join("");
}
function renderStrata() {
  const sets = S.summary.eval.sets.filter((s) => s.models.some((m) => m.done));
  const sel = $("#strata-set");
  if (!S.strataSet || !sets.find((s) => s.id === S.strataSet)) S.strataSet = (sets.find((s) => s.id === "dev200") || sets[0] || {}).id;
  sel.innerHTML = sets.map((s) => `<option value="${s.id}" ${s.id === S.strataSet ? "selected" : ""}>${esc(s.name)}</option>`).join("");
  const set = sets.find((s) => s.id === S.strataSet);
  if (!set) { $("#strata").innerHTML = ""; return; }
  const models = set.models.filter((m) => m.done);
  const keys = new Set();
  models.forEach((m) => Object.keys(m.strata[S.strata] || {}).forEach((k) => keys.add(k)));
  const rows = [...keys].map((k) => {
    const cells = models.map((m) => (m.strata[S.strata] || {})[k]);
    const n = cells.reduce((a, c) => Math.max(a, c ? c.real[1] + c.fake[1] : 0), 0);
    return { k, cells, n };
  }).sort((a, b) => b.n - a.n);
  const cell = (pair, color) => (pair && pair[1] ? `${pair[0]}/${pair[1]} <span class="dim">${pct(pair[0] / pair[1], 0)}</span>${mini(pair[0] / pair[1], color)}` : `<span class="dim">-</span>`);
  let html = `<table class="t"><tr><th>${esc({ generator: "真假 · 生成器", duration: "时长", fps: "源帧率", dataset: "真假 · 来源" }[S.strata])}</th><th class="num">条数</th>`;
  models.forEach((m) => { html += `<th><span class="dot" style="background:${modelColor(m.model)}"></span>${esc(m.name)} 真片召回</th><th>假片召回</th>`; });
  html += "</tr>";
  rows.forEach((r) => {
    html += `<tr><td>${esc(r.k)}</td><td class="num">${r.n}</td>`;
    r.cells.forEach((c) => { html += `<td>${cell(c && c.real, "var(--real)")}</td><td>${cell(c && c.fake, "var(--fake)")}</td>`; });
    html += "</tr>";
  });
  $("#strata").innerHTML = html + "</table>" + (S.strata !== "generator" && S.strata !== "dataset" ? `<div class="dim" style="margin-top:6px">时长和帧率来自视频文件头；"?" 表示还没读到。</div>` : "");
}
function renderOfficial() {
  const set = S.summary.eval.sets.find((s) => s.models.some((m) => m.official));
  if (!set) { $("#official").innerHTML = ""; return; }
  const models = set.models.filter((m) => m.official && m.done);
  if (!models.length) { $("#official").innerHTML = ""; return; }
  const groups = Object.keys(models[0].official.groups);
  let html = `<div class="panel"><div class="ptitle">${esc(set.name)} 官方口径：每个生成器一组（真片在各组复用），组内准确率，再取 6 组平均</div><table class="t"><tr><th>组</th>`;
  models.forEach((m) => { html += `<th><span class="dot" style="background:${modelColor(m.model)}"></span>${esc(m.name)}</th>`; });
  html += "</tr>";
  groups.forEach((g) => {
    html += `<tr><td>${esc(g)}</td>`;
    models.forEach((m) => { const c = m.official.groups[g]; html += `<td>${pct(c.acc)} <span class="dim">${c.n}/${c.expected}</span></td>`; });
    html += "</tr>";
  });
  html += `<tr><td>宏平均</td>${models.map((m) => `<td>${m.official.macro == null ? '<span class="dim">跑完后才有</span>' : pct(m.official.macro)}</td>`).join("")}</tr>`;
  $("#official").innerHTML = html + "</table></div>";
}

// ---------------------------------------------------------------- feed

function renderFeed() {
  const s = S.summary;
  const setSel = $("#feed-set"), modelSel = $("#feed-model");
  const setNames = Object.fromEntries(s.eval.sets.map((x) => [x.id, x.name]));
  const models = [...new Set(s.feed.map((f) => f[2]))];
  const keep = (sel, opts, first) => {
    const v = sel.value;
    sel.innerHTML = `<option value="">${first}</option>` + opts.map(([id, name]) => `<option value="${esc(id)}">${esc(name)}</option>`).join("");
    sel.value = v;
  };
  keep(setSel, s.eval.sets.map((x) => [x.id, x.name]), "全部集合");
  keep(modelSel, models.map((m) => [m, nameOf(m)]), "全部模型");
  const rows = s.feed.filter((f) => (!setSel.value || f[1] === setSel.value) && (!modelSel.value || f[2] === modelSel.value) &&
    (!S.outcome || outcome(f) === S.outcome));
  const fresh = S.seen;
  S.seen = new Set(s.feed.map((f) => f[8]));
  $("#feed-count").textContent = `显示 ${Math.min(rows.length, 300)} / 最近 ${s.feed.length} 条（共完成 ${s.feed_total} 条）`;
  $("#feed-list").innerHTML = rows.slice(0, 300).map((f) => {
    const o = outcome(f);
    return `<div class="row ${fresh && !fresh.has(f[8]) ? "new" : ""}" data-file="${esc(f[8])}">
      <span class="dim">${bj(f[0])}</span><span>${esc(setNames[f[1]] || f[1])}</span>
      <span><span class="dot" style="background:${modelColor(f[2])}"></span>${esc(f[2])}</span>
      <span class="dim">${esc(f[3])}</span><span class="dim" style="overflow:hidden;text-overflow:ellipsis">${esc(f[9] || "")}</span>
      <span class="${f[4]}">${f[4] === "fake" ? "假" : "真"}</span>
      <span class="${o === "right" ? "ok" : o === "wrong" ? "bad" : "none"}">${f[5] ? (f[5] === "fake" ? "判假" : "判真") : "无结论"}</span>
      <span class="dim">${f[6]} 次 · ${Math.round(f[7] || 0)}s</span></div>`;
  }).join("") || `<div class="empty">没有符合条件的轨迹</div>`;
}
const outcome = (f) => (!f[5] ? "none" : f[5] === f[4] ? "right" : "wrong");
const nameOf = (m) => {
  for (const set of S.summary.eval.sets) for (const x of set.models) if (x.model === m) return x.name;
  return m;
};

// ---------------------------------------------------------------- training data

function renderData() {
  const d = S.data;
  if (!d) return;
  const rows = d.samples.map((r) => Object.fromEntries(d.columns.map((c, i) => [c, r[i]])));
  const count = (f) => rows.filter(f).length;
  const tokens = rows.map((r) => r.tokens_est).filter((v) => v != null).sort((a, b) => a - b);
  const calls = rows.map((r) => r.tool_calls).filter((v) => v != null).sort((a, b) => a - b);
  const med = (a) => (a.length ? a[Math.floor(a.length / 2)] : null);
  $("#data-cards").innerHTML = `<div class="card"><div class="kv">
    <div><span class="k">轨迹</span><span class="v">${rows.length.toLocaleString()}</span></div>
    <div><span class="k">train / val</span><span class="v">${count((r) => r.split === "train")} / ${count((r) => r.split === "val")}</span></div>
    <div><span class="k">假 / 真</span><span class="v"><span class="fake">${count((r) => r.label === "fake")}</span> / <span class="real">${count((r) => r.label === "real")}</span></span></div>
    <div><span class="k">中位长度</span><span class="v">${med(tokens) ? med(tokens).toLocaleString() : "-"} tok</span></div>
    <div><span class="k">最长</span><span class="v">${tokens.length ? tokens[tokens.length - 1].toLocaleString() : "-"} tok</span></div>
    <div><span class="k">中位工具调用</span><span class="v">${med(calls) ?? "-"}</span></div>
    <div><span class="k">图片</span><span class="v">${rows.reduce((a, r) => a + (r.images || 0), 0).toLocaleString()}</span></div>
    <div><span class="k">老师</span><span class="v">${esc([...new Set(rows.map((r) => r.teacher || "qwen4-max"))].join(", "))}</span></div></div></div>`;
  // sources
  const by = {};
  rows.forEach((r) => {
    const k = [r.source, r.dataset, r.generator].filter(Boolean).join(" · ");
    by[k] = by[k] || { fake: 0, real: 0 };
    by[k][r.label] += 1;
  });
  const items = Object.entries(by).sort((a, b) => b[1].fake + b[1].real - (a[1].fake + a[1].real));
  const top = Math.max(...items.map(([, v]) => v.fake + v.real));
  $("#data-sources").innerHTML = items.map(([k, v]) => `<div class="hbar"><span class="lab" title="${esc(k)}">${esc(k)}</span>
    <span class="track"><i style="width:${(v.fake / top) * 100}%;background:var(--fake)"></i><i style="width:${(v.real / top) * 100}%;background:var(--real)"></i></span>
    <span class="val">${v.fake + v.real}</span></div>`).join("");
  histogram($("#data-calls"), calls, (v) => v, 1);
  histogram($("#data-tokens"), tokens, (v) => Math.floor(v / 2000) * 2000, 2000);
  renderSamples(rows);
}
function histogram(el, values, binOf, width) {
  const bins = {};
  values.forEach((v) => { const b = binOf(v); bins[b] = (bins[b] || 0) + 1; });
  const keys = Object.keys(bins).map(Number).sort((a, b) => a - b);
  const top = Math.max(...Object.values(bins));
  el.innerHTML = keys.map((k) => `<div class="hbar"><span class="lab">${width === 1 ? k : `${(k / 1000).toFixed(0)}k-${((k + width) / 1000).toFixed(0)}k`}</span>
    <span class="track"><i style="width:${(bins[k] / top) * 100}%;background:var(--accent)"></i></span><span class="val">${bins[k]}</span></div>`).join("");
}
function renderSamples(rows) {
  const split = $("#ds-split").value, label = $("#ds-label").value, q = $("#ds-q").value.trim().toLowerCase();
  const hit = rows.filter((r) => (!split || r.split === split) && (!label || r.label === label) &&
    (!q || [r.source, r.dataset, r.generator].join(" ").toLowerCase().includes(q)));
  $("#ds-count").textContent = `${hit.length} 条`;
  $("#ds-list").innerHTML = hit.slice(0, S.dsLimit).map((r) => `<div class="drow" data-file="${esc(r.file)}">
    <span class="dim">#${r.n}</span><span>${esc(r.split)}</span><span style="overflow:hidden;text-overflow:ellipsis">${esc([r.source, r.dataset, r.generator].filter(Boolean).join(" · "))}</span>
    <span class="${r.label}">${r.label === "fake" ? "假" : "真"}</span><span class="dim">${r.tool_calls} 次</span>
    <span class="dim">${r.tokens_est ? r.tokens_est.toLocaleString() + " tok" : ""}</span><span class="dim">${r.images ?? ""} 图</span></div>`).join("");
  $("#ds-more").innerHTML = hit.length > S.dsLimit ? `<button id="ds-more-btn">再显示 60 条</button>` : "";
  const more = $("#ds-more-btn");
  if (more) more.onclick = () => { S.dsLimit += 60; renderSamples(rows); };
}

// ---------------------------------------------------------------- trajectory drawer

async function openTraj(file) {
  const drawer = $("#drawer");
  drawer.hidden = false;
  $("#dtitle").textContent = "加载中…";
  $("#dbody").innerHTML = "";
  let t;
  try {
    t = await getJSON(file);
  } catch (err) {
    $("#dtitle").textContent = "没取到这条轨迹";
    $("#dbody").innerHTML = `<div class="empty">${esc(err.message)}</div>`;
    showError(err);
    return;
  }
  const isEval = !!t.set;
  const verdict = t.verdict ?? (t.answer && t.answer.verdict);
  const right = verdict && verdict === t.label;
  $("#dtitle").innerHTML = isEval
    ? `<div><b>${esc(t.set_name)} · ${esc(t.model_name)}</b> <span class="dim">${esc(t.vid)}</span></div>
       <div class="dim">真实标签 <span class="${t.label}">${t.label === "fake" ? "假" : "真"}</span>${t.generator ? ` · ${esc(t.generator)}` : t.dataset ? ` · ${esc(t.dataset)}` : ""}
       · 结论 <span class="${right ? "ok" : "bad"}" style="color:var(--${right ? "green" : "red"})">${verdict ? (verdict === "fake" ? "判假" : "判真") : "无结论"}</span>
       · ${t.tool_calls} 次工具 · ${Math.round(t.seconds || 0)}s · ${bj(t.ended)}${t.video && t.video.fps ? ` · 视频 ${t.video.seconds}s ${Math.round(t.video.fps)}fps ${t.video.width}×${t.video.height}` : ""}</div>`
    : `<div><b>训练轨迹 #${esc(file.match(/(\d+)\.json$/)[1])}</b> <span class="dim">${esc(t.id)}</span></div>
       <div class="dim">${esc(t.split)} · 标签 <span class="${t.label}">${t.label === "fake" ? "假" : "真"}</span> · ${esc([t.source, t.dataset, t.generator].filter(Boolean).join(" · "))}
       · 老师 ${esc(t.teacher)} · ${t.tool_calls} 次工具${t.tokens_est ? ` · 约 ${t.tokens_est.toLocaleString()} tok` : ""}</div>`;
  const parts = t.messages.map((m) => {
    const who = { user: "用户（harness）", assistant: isEval ? "模型" : "老师", tool: `工具 · ${m.tool || ""}` }[m.role] || m.role;
    const calls = (m.calls || []).map((c) => `<div class="call">${esc(c.name)} ${esc(JSON.stringify(c.args))}</div>`).join("");
    return `<div class="msg ${m.role}"><div class="who"><span>${esc(who)}</span><span>${m.t ? bj(m.t) : ""}${m.images ? ` · ${m.images} 张图未展示` : ""}</span></div>${esc(m.text)}${calls}</div>`;
  });
  if (isEval && t.answer && t.answer.evidence) {
    parts.push(`<div class="msg assistant"><div class="who"><span>最终证据</span></div>${t.answer.evidence.map((e) =>
      `<div class="ev"><span class="dim">进度 ${e.progress} · ${esc(e.angle || "")} · 框 ${esc(JSON.stringify(e.box))}</span><br>${esc(e.observation)}</div>`).join("")}</div>`);
  }
  $("#dbody").innerHTML = parts.join("");
}

// ---------------------------------------------------------------- wiring

function render() {
  if (!S.summary) return;
  renderHeader();
  renderRuns();
  renderLanes();
  renderMetrics();
  renderEval();
  renderFeed();
  tickClock();
}
function wireSeg(name, key, after) {
  document.querySelectorAll(`.seg[data-ctl="${name}"] button`).forEach((b) => b.addEventListener("click", () => {
    b.parentElement.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    S[key] = b.dataset.v;
    after();
  }));
}
function init() {
  const theme = localStorage.getItem("fwf-monitor-theme");
  if (theme) document.documentElement.dataset.theme = theme;
  $("#theme").onclick = () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("fwf-monitor-theme", next);
  };
  wireSeg("x", "x", renderMetrics);
  wireSeg("scale", "scale", renderMetrics);
  wireSeg("strata", "strata", renderStrata);
  wireSeg("metric", "metric", renderEval);
  wireSeg("outcome", "outcome", renderFeed);
  $("#smooth").addEventListener("input", (e) => { S.smooth = +e.target.value; $("#smooth-v").textContent = S.smooth.toFixed(2); renderMetrics(); });
  $("#strata-set").addEventListener("change", (e) => { S.strataSet = e.target.value; renderStrata(); });
  $("#feed-set").addEventListener("change", renderFeed);
  $("#feed-model").addEventListener("change", renderFeed);
  ["#ds-split", "#ds-label"].forEach((s) => $(s).addEventListener("change", () => { S.dsLimit = 60; renderData(); }));
  $("#ds-q").addEventListener("input", () => { S.dsLimit = 60; renderData(); });
  document.addEventListener("click", (e) => {
    const row = e.target.closest("[data-file]");
    if (row) openTraj(row.dataset.file);
  });
  $("#dclose").onclick = () => { $("#drawer").hidden = true; };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#drawer").hidden = true; });
  let timer = null;
  addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(() => { if (S.summary) { renderMetrics(); renderEval(); } }, 200); });
  setInterval(tickClock, 1000);
  poll();
  loadData();
  setInterval(poll, POLL_MS);
  setInterval(loadData, 30 * 60 * 1000);
}
init();
