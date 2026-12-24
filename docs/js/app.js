/* ==========================================================================
   AETHER Markets — application controller
   Sections: data boot · live console (WS + field inference) · performance ·
             research lab · models · methodology
   ========================================================================== */
import { FieldEngine, computeCoreFeatures, sigmoid } from "./field.js";
import {
  drawCandles, drawLineChart, drawHorizonBars, drawCalibration, drawModelLines,
  drawMiniHistogram, CHART_COLORS as C, fmtNum, fmtCompact,
} from "./charts.js";

/* ----------------------------- utilities ----------------------------- */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 1) => v == null || !isFinite(v) ? "—" : (v * 100).toFixed(d) + "%";
const pp = (v, d = 2) => v == null || !isFinite(v) ? "—" : (v >= 0 ? "+" : "") + (v * 100).toFixed(d) + " pp";
const fmtBps = (v, d = 1) => v == null || !isFinite(v) ? "—" : (v >= 0 ? "+" : "") + v.toFixed(d) + " bps";
const fmtSignedPct = (v, d = 2) => v == null || !isFinite(v) ? "—" : (v >= 0 ? "+" : "") + v.toFixed(d) + "%";
const fmtPrice = (v) => {
  if (v == null || !isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1000) return v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (a >= 10) return v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 4 });
  if (a >= 1) return v.toLocaleString("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 5 });
  return v.toLocaleString("en-US", { minimumFractionDigits: 5, maximumFractionDigits: 7 });
};
const fmtUTC = (ms, date = true) => {
  if (!ms) return "—";
  const s = new Date(Number(ms)).toISOString();
  return date ? s.slice(5, 10) + " " + s.slice(11, 19) + " UTC" : s.slice(11, 19) + " UTC";
};
const fmtDay = (ms) => new Date(Number(ms)).toISOString().slice(0, 10);
const fmtCountdown = (ms) => {
  if (ms <= 0) return "resolving…";
  const s = Math.ceil(ms / 1000);
  if (s < 60) return `0:${String(s).padStart(2, "0")}`;
  const m = Math.floor(s / 60), rs = s % 60;
  if (m < 60) return `${m}m ${String(rs).padStart(2, "0")}s`;
  const h = Math.floor(m / 60), rm = m % 60;
  if (h < 24) return `${h}h ${String(rm).padStart(2, "0")}m`;
  const d = Math.floor(h / 24), rh = h % 24;
  return `${d}d ${rh}h`;
};
const fmtSci = (p) => p == null || !isFinite(p) ? "—" : p < 1e-4 ? "<0.0001" : p.toFixed(4);
function niceFeature(name) {
  const exact = { ret_1: "1-bar return", clv: "Close location value", vol_ratio: "Volatility ratio (short/long)", fng_c: "Fear & Greed regime z", rsi_14: "RSI (14)", macd_hist: "MACD histogram", accel: "Trend acceleration", ofi_z_20: "Order-flow imbalance z (20)", amihud_rel_20: "Illiquidity (Amihud, relative)" };
  if (exact[name]) return exact[name];
  let m;
  if ((m = name.match(/^mom_(\d+)$/))) return `Momentum z (${m[1]} bars)`;
  if ((m = name.match(/^taker_imb_(\d+)$/))) return `Taker buy imbalance (${m[1]})`;
  if ((m = name.match(/^obv_(\d+)$/))) return `Signed volume OBV (${m[1]})`;
  if ((m = name.match(/^vwap_dev_(\d+)$/))) return `VWAP deviation (${m[1]})`;
  if ((m = name.match(/^hurst_(\d+)$/))) return `Hurst exponent (${m[1]})`;
  if ((m = name.match(/^entropy_(\d+)$/))) return `Sign entropy (${m[1]})`;
  if ((m = name.match(/^ou_z_(\d+)$/))) return `OU displacement (${m[1]})`;
  if ((m = name.match(/^eff_(\d+)$/))) return `Efficiency ratio (${m[1]})`;
  if ((m = name.match(/^autocorr(\d+)_(\d+)$/))) return `Autocorrelation lag ${m[1]} (${m[2]})`;
  if ((m = name.match(/^vol_(\d+)$/))) return `Realized vol (${m[1]})`;
  if ((m = name.match(/^ret_(\d+)$/))) return `Return (${m[1]} bars)`;
  return name.replace(/_/g, " ");
}
const AVATAR_GRADIENTS = [
  "linear-gradient(135deg,#fbbf24,#f97316)", "linear-gradient(135deg,#a5b4fc,#818cf8)",
  "linear-gradient(135deg,#5eead4,#2dd4bf)", "linear-gradient(135deg,#f0abfc,#c084fc)",
  "linear-gradient(135deg,#93c5fd,#3b82f6)", "linear-gradient(135deg,#fda4af,#fb7185)",
  "linear-gradient(135deg,#86efac,#22c55e)", "linear-gradient(135deg,#fde68a,#facc15)",
];
function avatarStyle(base) {
  let h = 0; for (let i = 0; i < base.length; i++) h = (h * 31 + base.charCodeAt(i)) >>> 0;
  return AVATAR_GRADIENTS[h % AVATAR_GRADIENTS.length];
}
function avatarHtml(coin, extra = "") {
  return `<span class="coin-avatar ${extra}" style="background:${avatarStyle(coin.base)}">${esc(coin.base.slice(0, 1))}</span>`;
}

/* ----------------------------- global state ----------------------------- */
const state = {
  meta: null, perf: null, models: null, field: null, live: null, research: null, cache: null, evolution: null,
  fieldEngine: null, universe: [], coins: {}, hzMeta: {}, hzList: [],
  selectedSymbol: "BTCUSDT", selectedHz: "15s", chartTf: "1s",
  tickers: {}, prices: {}, prevPrices: {},
  liveBars: { "1s": [], "1m": [], "1h": [] }, chartBars: {}, chartTfData: [],
  predictions: {}, pendingLocal: [], tracker: { stats: {}, recent: [] },
  ws: null, wsDepth: null, wsConnected: false, wsReconnectTimer: null, lastWsMsg: 0, pollTimer: null, pollFallback: false,
  timeOffset: 0, fngC: 0, depth: null, spots: { coinbase: null, okx: null },
  loadToken: 0, loadPromise: null, serverNow: 0,
  calibHz: "1h", equityHz: "1h", equityCoin: "ALL", selectedCell: null,
  modelsActive: new Set(["AETHER", "QAI", "GBM", "MLP", "AvgEnsemble"]), liveCoinHz: "1m",
  hyps: [], hypFiltered: [], hypPage: 0, hypFamily: "all", hypVerdict: "all", hypSearch: "",
  chartsReady: false, uiTick: 0,
};
const serverNow = () => Date.now() + state.timeOffset;
const HZ_ORDER = ["5s", "10s", "15s", "30s", "60s", "1m", "5m", "15m", "30m", "1h", "2h", "4h", "8h", "12h", "24h", "3d", "7d"];
const TRACKER_KEY = "aether_field_tracker_v2";

function loadTracker() {
  try {
    const raw = localStorage.getItem(TRACKER_KEY);
    if (raw) {
      const t = JSON.parse(raw);
      state.tracker = { stats: t.stats || {}, recent: Array.isArray(t.recent) ? t.recent : [] };
      state.pendingLocal = (Array.isArray(t.pending) ? t.pending : []).filter((p) => p && p.cadence !== "1s" && p.resolves_at > Date.now() - 3 * 86400000);
    }
  } catch (e) { /* storage unavailable */ }
}
function saveTracker() {
  try {
    const pending = state.pendingLocal.filter((p) => p.cadence !== "1s" && p.resolves_at > Date.now() - 3 * 86400000).slice(-160);
    localStorage.setItem(TRACKER_KEY, JSON.stringify({ stats: state.tracker.stats, recent: state.tracker.recent.slice(0, 24), pending }));
  } catch (e) { /* ignore */ }
}

async function fetchJSON(path) {
  const r = await fetch(path + (path.includes("?") ? "&" : "?") + "v=" + Date.now(), { cache: "no-store" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

function ensureTip(canvas) {
  const wrap = canvas.closest(".chart-wrap");
  if (!wrap) return null;
  let tip = wrap.querySelector(".chart-tooltip.dyn");
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "chart-tooltip dyn";
    wrap.appendChild(tip);
  }
  return tip;
}
function showToast(msg) {
  const el = $("#toast"); if (!el) return;
  el.textContent = msg; el.classList.add("show");
  clearTimeout(showToast._t); showToast._t = setTimeout(() => el.classList.remove("show"), 2800);
}

/* ----------------------------- boot ----------------------------- */
async function init() {
  loadTracker();
  bindNav();
  const names = ["meta", "performance", "models", "field_models", "live", "research", "evolution", "market_cache"];
  const paths = { meta: "data/meta.json", performance: "data/performance.json", models: "data/models.json", field_models: "data/field_models.json", live: "data/live.json", research: "data/research.json", evolution: "data/evolution.json", market_cache: "data/market_cache.json" };
  const res = await Promise.allSettled(names.map((n) => fetchJSON(paths[n])));
  const got = {};
  res.forEach((r, i) => { got[names[i]] = r.status === "fulfilled" ? r.value : null; if (r.status === "rejected") console.warn("AETHER data missing:", names[i], r.reason); });
  state.meta = got.meta; state.perf = got.performance; state.models = got.models; state.field = got.field_models;
  state.live = got.live; state.research = got.research; state.evolution = got.evolution; state.cache = got.market_cache;
  if (!state.meta || !state.perf || !state.field) {
    document.body.insertAdjacentHTML("afterbegin", `<div style="padding:18px 24px;background:#3b0d18;color:#fecdd3;font-family:monospace">AETHER data files are still being generated. Run the engine pipeline and reload.</div>`);
  }
  state.universe = state.meta?.universe || [];
  state.universe.forEach((c) => { state.coins[c.symbol] = c; });
  (state.meta?.horizons || []).forEach((h) => { state.hzMeta[h.id] = h; });
  state.hzList = (state.meta?.horizons || []).map((h) => h.id);
  if (state.field) state.fieldEngine = new FieldEngine(state.field);
  // seed tickers from server cache
  const ct = state.cache?.tickers || {};
  for (const c of state.universe) {
    if (ct[c.symbol]) state.tickers[c.symbol] = { ...ct[c.symbol] };
  }
  state.fngC = state.cache?.fng ? clamp((state.cache.fng.value - 50) / 50, -1, 1) : 0;
  renderStatic();
  renderModels();
  renderPerformance();
  renderResearch();
  renderEvolution();
  renderMethodology();
  buildHorizonBoard();
  renderAssetChips();
  seedTape();
  initConsole();
  window.addEventListener("resize", debounce(() => { redrawAllCharts(); }, 180));
  // periodic cross-venue refresh
  setInterval(() => refreshCrossVenue(), 45000);
  setInterval(() => { refreshLiveState(); }, 60000);
  setInterval(updateTimers, 250);
}
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

function bindNav() {
  const wrap = $(".nav-wrap");
  window.addEventListener("scroll", () => { wrap?.classList.toggle("scrolled", window.scrollY > 16); }, { passive: true });
  const burger = $("#navBurger"), links = $("#navLinks");
  burger?.addEventListener("click", () => links?.classList.toggle("open"));
  $$("#navLinks a").forEach((a) => a.addEventListener("click", () => links?.classList.remove("open")));
  const sections = ["console", "performance", "research", "models", "methodology"].map((id) => document.getElementById(id)).filter(Boolean);
  const obs = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) {
      $$("#navLinks a").forEach((a) => a.classList.toggle("active", a.dataset.nav === e.target.id));
    }
  }, { rootMargin: "-30% 0px -58% 0px", threshold: 0.01 });
  sections.forEach((s) => obs.observe(s));
}

/* ----------------------------- static / hero / KPI ----------------------------- */
function renderStatic() {
  const t = state.perf?.target || {};
  const bf = t.best_full_coverage_horizon, bs = t.best_selective_cell;
  if (bf) {
    const acc = bf.accuracy;
    $("#gaugeBestFull").textContent = pct(acc, 1);
    const ring = $("#ringValue");
    const circ = 2 * Math.PI * 64;
    ring.style.strokeDasharray = circ;
    ring.style.strokeDashoffset = circ * (1 - clamp(acc / 0.90, 0, 0.999));
    ring.style.stroke = acc >= 0.9 ? C.green : C.cyan;
    $("#tbBestHz").textContent = `${bf.hz} · ${pct(acc, 2)} raw · ${pct(bf.balanced_accuracy, 2)} bal · base ${pct(bf.majority_baseline, 2)}`;
  }
  if (bs) $("#tbBestSel").textContent = `${bs.symbol.replace("USDT", "")} ${bs.hz} · ${pct(bs.accuracy, 1)} raw · ${pct(bs.balanced_accuracy, 1)} bal @ ${pct(bs.coverage, 1)} cov`;
  const sh = state.perf?.summary || {};
  $("#tbNote").textContent = (t.statement || "") + (sh.weighted_balanced_accuracy != null ? ` Weighted: ${pct(sh.weighted_accuracy, 2)} raw, ${pct(sh.weighted_balanced_accuracy, 2)} balanced vs ${pct(sh.weighted_majority_baseline, 2)} majority-class baseline.` : "");
  $("#tbWeighted").textContent = pct(sh.weighted_accuracy, 2);
  $("#tbWeighted").title = `balanced ${pct(sh.weighted_balanced_accuracy, 2)} vs majority baseline ${pct(sh.weighted_majority_baseline, 2)}`;
  $("#tbPreds").textContent = (state.perf?.summary?.oos_predictions || 0).toLocaleString();
  $("#tbCells").textContent = state.perf?.summary?.cells_evaluated ?? "—";
  $("#targetChip").textContent = t.achieved ? "ACHIEVED" : "NOT ACHIEVED";
  $("#targetChip").className = "status-chip " + (t.achieved ? "status-ok" : "status-warn");
  $("#kpiAssets").textContent = state.meta?.counts?.coins ?? 20;
  $("#kpiHorizons").textContent = state.meta?.counts?.horizons ?? 17;
  $("#kpiExperts").textContent = 7;
  const nh = state.research?.n_hypotheses;
  $("#kpiHyps").textContent = nh ? nh.toLocaleString() : "—";
  const live = state.live?.meta;
  if (live) {
    const resolved = Object.values(state.live.metrics || {}).reduce((s, m) => s + (m?.metrics?.n || 0), 0);
    $("#kpiLive").textContent = resolved.toLocaleString();
    $("#kpiLiveSub").textContent = `${live.pending || 0} pending · server cycles ${live.cycles || 1}`;
  } else {
    $("#kpiLive").textContent = "0"; $("#kpiLiveSub").textContent = "awaiting first live cycle";
  }
  const stamp = state.meta?.generated_at ? new Date(state.meta.generated_at).toISOString().slice(0, 16).replace("T", " ") + " UTC" : "";
  $("#footerStamp").textContent = `v${state.meta?.version || "1.0.0"} · research build ${stamp}`;
  // server live status pill
  const ls = $("#serverStatus");
  if (ls) {
    const upd = state.live?.updated_at_ms;
    const age = upd ? Date.now() - upd : Infinity;
    ls.innerHTML = `<span class="dot ${upd && age < 20 * 60000 ? "dot-live" : "dot-amber"}"></span> server cycle ${upd ? fmtUTC(upd, false).replace(" UTC", "") : "—"}`;
    ls.title = state.live?.updated_at ? "Server Deep Ensemble last updated " + state.live.updated_at : "";
  }
  const nf = $("#navStatus span:last-child"); if (nf) nf.textContent = "live engine ready";
  const liveResolved = Object.values(state.live?.metrics || {}).reduce((s, m) => s + (m?.metrics?.n || 0), 0);
  if ($("#liveResolvedKpi")) $("#liveResolvedKpi").textContent = liveResolved;
}

/* ----------------------------- market tape / WS ----------------------------- */
function seedTape() {
  for (const sym of ["BTCUSDT", "ETHUSDT", "SOLUSDT"]) updateTapeSym(sym);
  const fng = state.cache?.fng;
  if (fng) $("#tapeFng").innerHTML = `FEAR &amp; GREED <b>${fng.value}</b> · ${esc(fng.label)}`;
  const fr = state.cache?.funding?.BTCUSDT;
  if (fr) $("#tapeFunding").innerHTML = `BTC FUNDING <b>${(fr.fundingRate * 100).toFixed(4)}%</b>`;
  tickClock();
  setInterval(tickClock, 1000);
}
function tickClock() {
  const d = new Date(serverNow());
  const el = $("#tapeClock"); if (el) el.textContent = "UTC " + d.toISOString().slice(11, 19);
}
function updateTapeSym(sym) {
  const t = state.tickers[sym]; if (!t) return;
  const id = sym === "BTCUSDT" ? "#tapeBtc" : sym === "ETHUSDT" ? "#tapeEth" : "#tapeSol";
  const el = $(id); if (!el) return;
  const up = t.change24h >= 0;
  el.innerHTML = `${state.coins[sym]?.base || sym} <b>$${fmtPrice(t.price)}</b> <span class="${up ? "up" : "down"}">${up ? "▲" : "▼"} ${Math.abs(t.change24h).toFixed(2)}%</span>`;
}

function connectWS() {
  if (state.ws) { try { state.ws.onclose = null; state.ws.close(); } catch (e) {} }
  const syms = state.universe.map((c) => c.symbol.toLowerCase());
  const streams = [];
  syms.forEach((s) => { streams.push(`${s}@kline_1s`); streams.push(`${s}@ticker`); });
  const sel = state.selectedSymbol.toLowerCase();
  streams.push(`${sel}@kline_1m`, `${sel}@kline_1h`);
  const url = `wss://stream.binance.com:9443/stream?streams=${streams.join("/")}`;
  let ws;
  try { ws = new WebSocket(url); } catch (e) { scheduleReconnect(); return; }
  state.ws = ws;
  setWsStatus("connecting");
  ws.onopen = () => {
    if (ws !== state.ws) return;
    state.wsConnected = true; state.lastWsMsg = Date.now();
    setWsStatus("connected");
    startRestFallbackTimer();
  };
  ws.onmessage = (evt) => {
    if (ws !== state.ws) return;
    state.lastWsMsg = Date.now();
    let msg; try { msg = JSON.parse(evt.data); } catch (e) { return; }
    if (!msg.data || !msg.stream) return;
    handleStream(msg.stream, msg.data);
  };
  ws.onclose = () => { if (ws === state.ws) { state.wsConnected = false; setWsStatus("reconnecting"); scheduleReconnect(); } };
  ws.onerror = () => { if (ws === state.ws) setWsStatus("degraded"); };
}
function scheduleReconnect() {
  clearTimeout(state.wsReconnectTimer);
  state.wsReconnectTimer = setTimeout(() => { if (!state.wsConnected) { connectWS(); connectDepth(state.selectedSymbol); } }, 3500);
}
function setWsStatus(mode) {
  const el = $("#wsStatus"); if (!el) return;
  const map = {
    connected: ["dot-live", "Binance stream live"], connecting: ["dot-amber", "connecting to Binance…"],
    reconnecting: ["dot-amber", "reconnecting…"], degraded: ["dot-amber", "stream degraded · REST fallback"],
    fallback: ["dot-amber", "REST polling fallback"], offline: ["dot-muted", "stream offline"],
  };
  const [dot, text] = map[mode] || map.connecting;
  el.innerHTML = `<span class="dot ${dot}"></span> ${text}`;
  const feed = $("#feedStatus");
  if (feed) feed.textContent = mode === "connected" ? "Live 1s klines · depth · tickers streaming" : mode === "connecting" ? "Connecting to Binance market stream…" : mode === "fallback" ? "Fallback polling active · WebSocket unavailable" : "Reconnecting to market stream…";
}

function parseRestBar(row) {
  return { t: Number(row[0]), o: +row[1], h: +row[2], l: +row[3], c: +row[4], v: +row[5], qv: +row[7], tr: +row[8], tb: +row[9], tq: +row[10], ct: Number(row[6]) };
}
function parseKline(k) {
  return { t: Number(k.t), o: +k.o, h: +k.h, l: +k.l, c: +k.c, v: +k.v, qv: +k.q, tr: +k.n, tb: +k.V, tq: +k.Q, ct: Number(k.T), closed: !!k.x };
}

function handleStream(stream, d) {
  if (stream.endsWith("@ticker")) {
    if (d.E) state.timeOffset = Number(d.E) - Date.now();
    const sym = d.s; if (!state.coins[sym]) return;
    const prev = state.tickers[sym]?.price;
    state.tickers[sym] = { price: +d.c, change24h: +d.P, volume24h: +d.q, high24h: +d.h, low24h: +d.l, source: "Binance" };
    updateChipLive(sym);
    updateTapeSym(sym);
    if (sym === state.selectedSymbol) updatePriceHeader(sym, prev);
    return;
  }
  if (stream.includes("@kline_")) {
    const k = parseKline(d.k); const sym = d.s;
    if (!k.closed) {
      if (sym === state.selectedSymbol) {
        const prev = state.tickers[sym]?.price;
        if (!state.tickers[sym]) state.tickers[sym] = { change24h: +d.k.P || 0, volume24h: 0, high24h: 0, low24h: 0 };
        state.tickers[sym].price = k.c;
        if (d.k.P != null) state.tickers[sym].change24h = +d.k.P;
        if (d.k.q != null) state.tickers[sym].volume24h = +d.k.q;
        if (d.k.h != null) state.tickers[sym].high24h = +d.k.h;
        if (d.k.l != null) state.tickers[sym].low24h = +d.k.l;
        updateChipLive(sym); updateTapeSym(sym); updatePriceHeader(sym, prev);
      }
      return;
    }
    if (sym !== state.selectedSymbol) return;
    if (stream.endsWith("@kline_1s")) { appendClosedBar("1s", k); }
    else if (stream.endsWith("@kline_1m")) { appendClosedBar("1m", k); }
    else if (stream.endsWith("@kline_1h")) { appendClosedBar("1h", k); }
  }
}

/* ----------------------------- REST helpers / fallback ----------------------------- */
async function binance(path, params) {
  const qs = new URLSearchParams(params || {}).toString();
  const ctl = new AbortController(); const to = setTimeout(() => ctl.abort(), 7000);
  try {
    const r = await fetch(`https://api.binance.com${path}${qs ? "?" + qs : ""}`, { signal: ctl.signal, cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    return await r.json();
  } finally { clearTimeout(to); }
}
async function fetchKlines(symbol, interval, limit = 180, endTime = null) {
  const p = { symbol, interval, limit };
  if (endTime) p.endTime = Math.floor(endTime);
  return (await binance("/api/v3/klines", p)).map(parseRestBar);
}
async function fetchRecentBars(symbol, interval, need) {
  let rows = await fetchKlines(symbol, interval, Math.min(1000, need));
  if (rows.length >= need - 1) return rows.slice(-need);
  if (rows.length) {
    const more = await fetchKlines(symbol, interval, Math.min(1000, need - rows.length), rows[0].t - 1);
    rows = more.concat(rows);
  }
  const seen = new Set(); return rows.filter((b) => { if (seen.has(b.t)) return false; seen.add(b.t); return true; }).sort((a, b) => a.t - b.t).slice(-need);
}
function startRestFallbackTimer() {
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    if (state.wsConnected && Date.now() - state.lastWsMsg < 16000) { state.pollFallback = false; return; }
    if (state.wsConnected && Date.now() - state.lastWsMsg >= 16000) { state.wsConnected = false; setWsStatus("fallback"); }
    if (state.pollFallback) return;
    state.pollFallback = true;
    try {
      const sym = state.selectedSymbol;
      const tk = await binance("/api/v3/ticker/24hr", { symbols: JSON.stringify(state.universe.map((c) => c.symbol)) });
      tk.forEach((t) => { state.tickers[t.symbol] = { price: +t.lastPrice, change24h: +t.priceChangePercent, volume24h: +t.quoteVolume, high24h: +t.highPrice, low24h: +t.lowPrice }; updateChipLive(t.symbol); updateTapeSym(t.symbol); });
      updatePriceHeader(sym, null);
      setWsStatus("fallback");
    } catch (e) { setWsStatus("degraded"); }
    finally { state.pollFallback = false; }
  }, 5000);
}

/* ----------------------------- console rendering ----------------------------- */
function buildHorizonBoard() {
  const board = $("#horizonBoard"); if (!board) return;
  const groups = [
    ["seconds", "SECONDS · 1s cadence · sampled every 5s", "cols-3"],
    ["minutes", "MINUTES · 1m cadence", "cols-4"],
    ["hours", "HOURS · 1m cadence", "cols-3"],
    ["long", "LONG TERM · 1h cadence", "cols-2"],
  ];
  let html = "";
  for (const [grp, title, cls] of groups) {
    const hzs = (state.meta?.horizons || []).filter((h) => h.group === grp);
    if (!hzs.length) continue;
    html += `<div class="hz-group"><div class="hz-group-title">${title}</div><div class="hz-grid ${cls}" ${cls === "cols-2" ? 'style="grid-template-columns:repeat(2,1fr)"' : ""}>`;
    for (const h of hzs) {
      html += `<button class="hz-tile pending" data-hz="${h.id}" id="tile-${h.id}" type="button" aria-label="${esc(h.label)} forecast">
        <div class="hz-top"><span class="hz-name">${esc(h.label.toUpperCase())}</span><span class="hz-src"></span></div>
        <div class="hz-mid"><span class="hz-dir">—</span><span class="hz-conf">—</span></div>
        <div class="hz-bar"><i style="width:0%"></i></div>
        <div class="hz-foot"><span class="hz-count">awaiting</span><span class="hz-deep"></span></div>
      </button>`;
    }
    html += `</div></div>`;
  }
  board.innerHTML = html;
  board.addEventListener("click", (e) => {
    const tile = e.target.closest(".hz-tile"); if (!tile) return;
    selectHz(tile.dataset.hz);
  });
}
function renderAssetChips() {
  const el = $("#assetChips"); if (!el) return;
  el.innerHTML = state.universe.map((c) => {
    const t = state.tickers[c.symbol]; const up = (t?.change24h || 0) >= 0;
    return `<button class="asset-chip ${c.symbol === state.selectedSymbol ? "active" : ""}" data-symbol="${c.symbol}" id="chip-${c.symbol}" type="button">
      ${avatarHtml(c)}<span class="chip-base">${esc(c.base)}</span>
      <span class="chip-price">${t ? "$" + fmtPrice(t.price) : "—"}</span>
      <span class="chip-change ${up ? "up" : "down"}">${t ? (up ? "+" : "") + t.change24h.toFixed(2) + "%" : ""}</span>
    </button>`;
  }).join("");
  el.addEventListener("click", (e) => { const b = e.target.closest(".asset-chip"); if (b) selectSymbol(b.dataset.symbol); });
  const search = $("#assetSearch"), dd = $("#searchDropdown");
  const showDd = (q) => {
    const ql = q.trim().toLowerCase();
    const list = state.universe.filter((c) => !ql || c.symbol.toLowerCase().includes(ql) || c.base.toLowerCase().includes(ql) || c.name.toLowerCase().includes(ql));
    dd.innerHTML = list.length ? list.map((c) => `<button class="search-opt" data-symbol="${c.symbol}" type="button">${avatarHtml(c)}<b>${esc(c.base)}</b><span>${esc(c.name)}</span><small>${esc(c.symbol)}</small></button>`).join("") : `<div class="empty-row">No asset found</div>`;
    dd.classList.add("open");
  };
  search?.addEventListener("focus", () => showDd(search.value));
  search?.addEventListener("input", () => showDd(search.value));
  search?.addEventListener("keydown", (e) => { if (e.key === "Enter") { const first = dd.querySelector(".search-opt"); if (first) { selectSymbol(first.dataset.symbol); search.value = ""; dd.classList.remove("open"); search.blur(); } } if (e.key === "Escape") dd.classList.remove("open"); });
  dd?.addEventListener("click", (e) => { const b = e.target.closest(".search-opt"); if (b) { selectSymbol(b.dataset.symbol); search.value = ""; dd.classList.remove("open"); } });
  document.addEventListener("click", (e) => { if (!e.target.closest(".asset-search")) dd?.classList.remove("open"); });
}
function updateChipLive(sym) {
  const el = document.getElementById("chip-" + sym); const t = state.tickers[sym]; if (!el || !t) return;
  const p = el.querySelector(".chip-price"), c = el.querySelector(".chip-change");
  if (p) p.textContent = "$" + fmtPrice(t.price);
  if (c) { const up = t.change24h >= 0; c.className = "chip-change " + (up ? "up" : "down"); c.textContent = (up ? "+" : "") + t.change24h.toFixed(2) + "%"; }
}
function updatePriceHeader(sym, prev) {
  const t = state.tickers[sym]; if (!t) return;
  const el = $("#selPrice"); if (!el) return;
  el.textContent = "$" + fmtPrice(t.price);
  if (prev != null && t.price !== prev) { el.classList.remove("tick-up", "tick-down"); el.classList.add(t.price > prev ? "tick-up" : "tick-down"); clearTimeout(updatePriceHeader._t); updatePriceHeader._t = setTimeout(() => el.classList.remove("tick-up", "tick-down"), 650); }
  const ch = $("#selChange"); const up = t.change24h >= 0;
  ch.className = "price-change " + (up ? "up" : "down"); ch.textContent = `${up ? "▲" : "▼"} ${up ? "+" : ""}${(t.change24h || 0).toFixed(2)}% 24h`;
  $("#statHigh").textContent = t.high24h ? "$" + fmtPrice(t.high24h) : "—";
  $("#statLow").textContent = t.low24h ? "$" + fmtPrice(t.low24h) : "—";
  $("#statVol").textContent = t.volume24h ? "$" + fmtCompact(t.volume24h) : "—";
}
function updateSessionStat() {
  const scored = Object.values(state.tracker.stats || {}).reduce((s, v) => s + (v.n || 0), 0);
  const pending = state.pendingLocal.filter((p) => p.symbol === state.selectedSymbol).length;
  const el = $("#statSession"); if (el) el.textContent = scored ? `${scored} scored · ${pending} open` : `${pending} open · 0 scored`;
}

async function selectSymbol(symbol) {
  if (!state.coins[symbol] || symbol === state.selectedSymbol) return;
  state.selectedSymbol = symbol;
  const c = state.coins[symbol];
  $$(".asset-chip").forEach((el) => el.classList.toggle("active", el.dataset.symbol === symbol));
  // clear transient state for the previous asset
  state.predictions = {}; state.chartBars = {}; state.liveBars = { "1s": [], "1m": [], "1h": [] };
  state.pendingLocal = state.pendingLocal.filter((p) => p.cadence !== "1s" && p.symbol !== symbol ? p.cadence !== "1s" : p.symbol === symbol && p.cadence !== "1s");
  state.pendingLocal = state.pendingLocal.filter((p) => p.cadence !== "1s");
  state.depth = null; state.spots = { coinbase: null, okx: state.cache?.okx?.[symbol] || null };
  $("#selName").textContent = c.name; $("#selTicker").textContent = `${c.base} / USDT`;
  const av = $("#selAvatar"), sav = $("#sdAvatar"); av.textContent = c.base.slice(0, 1); av.style.background = avatarStyle(c.base); sav.textContent = c.base.slice(0, 1); sav.style.background = avatarStyle(c.base);
  $$("#horizonBoard .hz-tile").forEach((t) => { t.className = "hz-tile pending"; t.querySelector(".hz-dir").textContent = "—"; t.querySelector(".hz-conf").textContent = "—"; t.querySelector(".hz-count").textContent = "awaiting"; t.querySelector(".hz-deep").textContent = ""; t.querySelector(".hz-bar i").style.width = "0%"; });
  updatePriceHeader(symbol, null); renderVenueStrip(); renderSignalDetail(); updateSessionStat();
  connectWS(); connectDepth(symbol);
  await loadSymbolData(symbol);
}
async function refreshCrossVenue() {
  const sym = state.selectedSymbol, c = state.coins[sym]; if (!c) return;
  const okx = state.cache?.okx?.[sym] || null; state.spots.okx = okx;
  try {
    const r = await fetch(`https://api.exchange.coinbase.com/products/${c.base}-USD/ticker`, { cache: "no-store" });
    if (r.ok) { const j = await r.json(); state.spots.coinbase = { price: parseFloat(j.price), bid: parseFloat(j.bid), ask: parseFloat(j.ask) }; } else state.spots.coinbase = null;
  } catch (e) { state.spots.coinbase = null; }
  renderVenueStrip();
}
function renderVenueStrip() {
  const grid = $("#venueGrid"); if (!grid) return;
  const sym = state.selectedSymbol, bn = state.tickers[sym]?.price;
  const cb = state.spots.coinbase?.price, okxP = state.spots.okx;
  const cell = (name, price, sub, ref, live) => {
    let prem = (price && ref) ? ((price / ref - 1) * 10000) : null;
    const cls = prem == null ? "" : prem >= 0 ? "pos" : "neg";
    return `<div class="venue-cell"><span>${name}</span><b>${price ? "$" + fmtPrice(price) : "—"}</b><small class="${cls}" title="${prem == null ? "" : "vs Binance"}">${prem == null ? sub : (prem >= 0 ? "+" : "") + prem.toFixed(1) + " bps"}</small></div>`;
  };
  grid.innerHTML = cell("Binance", bn, "stream", null, true) + cell("Coinbase", cb, "n/a", bn, false) + cell("OKX", okxP, "cached", bn, false);
  const meta = $("#selSource"); if (meta) meta.textContent = state.wsConnected ? "live stream" : "rest / cached";
}

/* ----------------------------- symbol data load ----------------------------- */
async function loadSymbolData(symbol) {
  const token = ++state.loadToken;
  const c = state.coins[symbol];
  try { showChartLoading(true, "Loading candles…"); } catch (e) {}
  try {
    const tkP = binance("/api/v3/ticker/24hr", { symbol }).catch(() => null);
    const depthP = binance("/api/v3/depth", { symbol, limit: 20 }).catch(() => null);
    const [b1s, b1m, b1h, tk, dep] = await Promise.all([
      fetchRecentBars(symbol, "1s", 1000).catch(() => []),
      fetchRecentBars(symbol, "1m", 1600).catch(() => []),
      fetchRecentBars(symbol, "1h", 620).catch(() => []),
      tkP, depthP,
    ]);
    if (token !== state.loadToken) return;
    const now = serverNow();
    state.liveBars["1s"] = b1s.filter((b) => (b.ct || b.t + 999) < now - 50).slice(-1000);
    state.liveBars["1m"] = b1m.filter((b) => (b.ct || b.t + 59999) < now - 50).slice(-1600);
    state.liveBars["1h"] = b1h.filter((b) => (b.ct || b.t + 3599999) < now - 50).slice(-620);
    if (tk) { state.tickers[symbol] = { price: +tk.lastPrice, change24h: +tk.priceChangePercent, volume24h: +tk.quoteVolume, high24h: +tk.highPrice, low24h: +tk.lowPrice, source: "Binance" }; updateChipLive(symbol); updatePriceHeader(symbol, null); }
    if (dep) updateDepthFromSnapshot(dep);
    showChartLoading(false);
    await loadChartTf(state.chartTf);
    if (token !== state.loadToken) return;
    // initial field forecasts from the latest closed bars
    if (state.liveBars["1m"].length >= 1500) issueCadence("1m", state.liveBars["1m"], false);
    if (state.liveBars["1h"].length >= 360) issueCadence("1h", state.liveBars["1h"], false);
    if (state.liveBars["1s"].length >= 320) issueCadence("1s", state.liveBars["1s"], false);
    updateSessionStat();
    refreshCrossVenue();
  } catch (e) {
    console.warn("loadSymbolData", e); showChartLoading(false);
    showToast("Binance REST unavailable — waiting for stream or cached server forecasts.");
  }
}
function showChartLoading(show, text) {
  const el = $("#chartLoading"); if (!el) return;
  if (text) el.textContent = text;
  el.classList.toggle("hidden", !show);
}
function updateDepthFromSnapshot(dep) {
  try {
    const bids = dep.bids.map((b) => [+b[0], +b[1]]), asks = dep.asks.map((a) => [+a[0], +a[1]]);
    setDepth(bids, asks);
  } catch (e) {}
}
function setDepth(bids, asks) {
  const bq = bids.reduce((s, x) => s + x[1], 0), aq = asks.reduce((s, x) => s + x[1], 0);
  const bn = bids.reduce((s, x) => s + x[0] * x[1], 0), an = asks.reduce((s, x) => s + x[0] * x[1], 0);
  const bestBid = bids[0]?.[0], bestAsk = asks[0]?.[0];
  state.depth = { ts: Date.now(), imbQty: (bq - aq) / (bq + aq + 1e-12), imbNotional: (bn - an) / (bn + an + 1e-12), spreadBps: bestBid && bestAsk ? (bestAsk - bestBid) / ((bestAsk + bestBid) / 2) * 10000 : null };
  if (state.uiTick % 4 === 0) renderSignalDetail();
}
function connectDepth(symbol) {
  if (state.wsDepth) { try { state.wsDepth.onclose = null; state.wsDepth.close(); } catch (e) {} }
  try {
    const ws = new WebSocket(`wss://stream.binance.com:9443/ws/${symbol.toLowerCase()}@depth20@100ms`);
    state.wsDepth = ws;
    ws.onmessage = (evt) => {
      if (ws !== state.wsDepth) return;
      try {
        const d = JSON.parse(evt.data);
        if (d.bids && d.asks) setDepth(d.bids.map((x) => [+x[0], +x[1]]), d.asks.map((x) => [+x[0], +x[1]]));
      } catch (e) {}
    };
  } catch (e) {}
}

/* ----------------------------- chart ----------------------------- */
async function loadChartTf(tf) {
  const symbol = state.selectedSymbol; const token = state.loadToken;
  if (tf === "1s") { state.chartTfData = state.liveBars["1s"].slice(-180); }
  else if (tf === "1m") { state.chartTfData = state.liveBars["1m"].slice(-180); }
  else {
    try { showChartLoading(true, "Loading candles…"); const rows = await fetchKlines(symbol, tf, 180); if (token === state.loadToken && tf === state.chartTf) { state.chartBars[tf] = rows; state.chartTfData = rows; showChartLoading(false); } } catch (e) { showChartLoading(false); }
  }
  drawPriceChart();
}
function drawPriceChart() {
  const canvas = $("#priceChart"); if (!canvas) return;
  let bars = [];
  if (state.chartTf === "1s") bars = state.liveBars["1s"].slice(-180);
  else if (state.chartTf === "1m") bars = state.liveBars["1m"].slice(-180);
  else bars = (state.chartBars[state.chartTf] || []).slice(-180);
  drawCandles(canvas, bars, { tf: state.chartTf, tooltipEl: $("#chartTooltip") });
}

/* ----------------------------- prediction engine (browser) ----------------------------- */
function issueCadence(cadence, bars, liveEvent = true) {
  if (!state.fieldEngine || !bars || !bars.length) return;
  const sym = state.selectedSymbol;
  const hzs = state.fieldEngine.horizons(cadence);
  const last = bars[bars.length - 1];
  const cadenceMs = cadence === "1s" ? 1000 : cadence === "1m" ? 60000 : 3600000;
  const issued_at = liveEvent ? last.t + cadenceMs : last.t + cadenceMs;
  // For live seconds, issue only at 5-second boundaries; initial REST issue is immediate.
  for (const hz of hzs) {
    const hm = state.hzMeta[hz]; if (!hm) continue;
    let out;
    try { out = state.fieldEngine.predict(cadence, hz, sym, bars, state.fngC); } catch (e) { console.warn("field predict", hz, e); continue; }
    const p = out.p, dir = p >= 0.5 ? "UP" : "DOWN";
    const resolves_at = issued_at + hm.seconds * 1000;
    const rec = {
      id: `${sym}-${hz}-${issued_at}`, symbol: sym, hz, cadence, seconds: hm.seconds, label: hm.label,
      issued_at, resolves_at, issued_price: last.c, p_up: p, direction: dir,
      confidence: Math.max(p, 1 - p), experts: out.experts, features: out.features,
      source: "FIELD", server: state.live?.latest?.[sym]?.[hz] || null,
    };
    state.predictions[hz] = rec;
    if (!state.pendingLocal.some((x) => x.id === rec.id)) {
      state.pendingLocal.push({ id: rec.id, symbol: sym, hz, cadence, seconds: hm.seconds, label: hm.label, issued_at, resolves_at, issued_price: rec.issued_price, p_up: p, direction: dir, confidence: rec.confidence, experts: out.experts });
    }
    updateTile(hz, rec, true);
  }
  saveTracker();
  if (state.predictions[state.selectedHz]) renderSignalDetail();
  updateSessionStat();
  renderLocalLedger();
}

function appendClosedBar(cadence, k) {
  const sym = state.selectedSymbol;
  const buf = state.liveBars[cadence];
  const idx = buf.findIndex((b) => b.t === k.t);
  if (idx >= 0) buf[idx] = k; else buf.push(k);
  if (buf.length > (cadence === "1s" ? 1000 : cadence === "1m" ? 1600 : 620)) buf.splice(0, buf.length - (cadence === "1s" ? 1000 : cadence === "1m" ? 1600 : 620));
  const closeTime = k.ct || k.t + (cadence === "1s" ? 1000 : cadence === "1m" ? 60000 : 3600000);
  // 1) resolve pending predictions whose horizon closed at/before this bar close
  resolvePending(cadence, closeTime, k.c);
  // 2) update market ticker / chart
  if (!state.tickers[sym]) state.tickers[sym] = { price: k.c, change24h: 0, volume24h: 0, high24h: 0, low24h: 0 };
  if (cadence === "1s") state.tickers[sym].price = k.c;
  updateChipLive(sym); updateTapeSym(sym);
  if (cadence === "1m") { const t = state.tickers[sym]; t.price = state.tickers[sym].price || k.c; }
  updatePriceHeader(sym, null);
  if (state.chartTf === "1s" && cadence === "1s") drawPriceChart();
  if (state.chartTf === "1m" && cadence === "1m") drawPriceChart();
  // 3) issue fresh forecasts at cadence boundaries
  if (cadence === "1s") {
    // align sampling to 5-second boundaries; initial issue handled at load time
    if (buf.length >= 330 && Math.round(closeTime / 1000) % 5 === 0) issueCadence("1s", buf, true);
  } else if (cadence === "1m") {
    if (buf.length >= 1500) issueCadence("1m", buf, true);
  } else if (cadence === "1h") {
    if (buf.length >= 360) issueCadence("1h", buf, true);
  }
}

function resolvePending(cadence, barCloseTime, price) {
  if (!state.pendingLocal.length) return;
  const keep = []; let changed = false;
  for (const rec of state.pendingLocal) {
    if (rec.cadence === cadence && rec.symbol === state.selectedSymbol && rec.resolves_at <= barCloseTime + 5) {
      if (rec.resolves_at <= barCloseTime - (cadence === "1s" ? 4000 : cadence === "1m" ? 180000 : 7200000)) { changed = true; continue; }
      const outcome = price > rec.issued_price ? "UP" : "DOWN";
      const correct = outcome === rec.direction;
      const st = state.tracker.stats[rec.hz] || { n: 0, correct: 0 };
      st.n += 1; if (correct) st.correct += 1; state.tracker.stats[rec.hz] = st;
      state.tracker.recent.unshift({
        id: rec.id, symbol: rec.symbol, hz: rec.hz, direction: rec.direction, correct, p_up: rec.p_up,
        issued_price: rec.issued_price, resolve_price: price, resolved_at: rec.resolves_at,
        actual_return: price / rec.issued_price - 1,
      });
      if (state.tracker.recent.length > 30) state.tracker.recent.length = 30;
      changed = true;
    } else keep.push(rec);
  }
  state.pendingLocal = keep;
  if (changed) { saveTracker(); renderLocalLedger(); renderRecentFeed(); updateSessionStat(); if (state.predictions[state.selectedHz]) renderSignalDetail(); }
}

function updateTile(hz, rec, flash = false) {
  const tile = document.getElementById("tile-" + hz); if (!tile) return;
  if (!rec) { tile.className = "hz-tile pending"; tile.querySelector(".hz-dir").textContent = "—"; tile.querySelector(".hz-conf").textContent = "—"; tile.querySelector(".hz-count").textContent = "awaiting"; tile.querySelector(".hz-deep").textContent = ""; tile.querySelector(".hz-bar i").style.width = "0%"; return; }
  const up = rec.p_up >= 0.5;
  const cls = `hz-tile ${up ? "up" : "down"}${hz === state.selectedHz ? " active" : ""}${flash ? " flash" : ""}`;
  tile.className = cls;
  tile.querySelector(".hz-dir").textContent = up ? "▲ UP" : "▼ DOWN";
  tile.querySelector(".hz-conf").textContent = (Math.max(rec.p_up, 1 - rec.p_up) * 100).toFixed(1) + "%";
  tile.querySelector(".hz-bar i").style.width = (rec.p_up * 100).toFixed(1) + "%";
  tile.querySelector(".hz-count").textContent = fmtCountdown(rec.resolves_at - serverNow());
  const srv = state.live?.latest?.[rec.symbol]?.[hz];
  const deep = tile.querySelector(".hz-deep");
  if (srv && hz !== "5s" && hz !== "10s" && hz !== "15s" && hz !== "30s" && hz !== "60s") { const su = srv.p_up >= 0.5 ? "▲" : "▼"; deep.textContent = `DEEP ${su} ${(srv.p_up * 100).toFixed(1)}%`; deep.style.color = (srv.p_up >= 0.5) === up ? "rgba(167,139,250,.85)" : "var(--amber)"; }
  else deep.textContent = "";
  if (flash) setTimeout(() => tile.classList.remove("flash"), 600);
}
function updateAllTiles() {
  for (const hz of state.hzList) updateTile(hz, state.predictions[hz] || null, false);
}
function selectHz(hz) {
  if (!state.hzMeta[hz]) return;
  state.selectedHz = hz;
  $$("#horizonBoard .hz-tile").forEach((t) => t.classList.toggle("active", t.dataset.hz === hz));
  renderSignalDetail();
}

function renderSignalDetail() {
  const sym = state.selectedSymbol, coin = state.coins[sym], hz = state.selectedHz, hm = state.hzMeta[hz];
  if (!coin || !hm) return;
  const rec = state.predictions[hz];
  const title = $("#sdTitle"); title.textContent = `${coin.name} · ${hm.label}`;
  const badge = $("#sdDir");
  if (!rec) {
    badge.className = "dir-badge"; badge.textContent = "AWAITING DATA";
    $("#sdDesc").textContent = "Waiting for the live field buffers to warm up. Seconds need ~5 minutes of 1s bars; minutes need 1,500 1m bars; long horizons need 360 hourly bars.";
    $("#sdProb").textContent = "—"; $("#sdPdown").textContent = "—"; $("#sdScaleFill").style.width = "0%";
    $("#sdExperts").innerHTML = ""; $("#sdRegime").innerHTML = ""; $("#sdDrivers").innerHTML = ""; $("#sdMiniStats").innerHTML = "";
    return;
  }
  const up = rec.direction === "UP", conf = rec.confidence;
  badge.className = "dir-badge " + (up ? "up" : "down");
  badge.textContent = `${up ? "▲ UP" : "▼ DOWN"} · ${(conf * 100).toFixed(1)}% CONF`;
  const srv = rec.server || state.live?.latest?.[sym]?.[hz];
  const deepNote = srv ? ` Server Deep Ensemble (${(srv.p_up * 100).toFixed(1)}% UP, ${srv.direction}) ${up === (srv.p_up >= 0.5) ? "agrees" : "disagrees"} with the field read.` : "";
  $("#sdDesc").innerHTML = (hm.group === "seconds"
    ? "Inferred in-browser from live 1-second klines and taker flow using the exported field experts. Refreshed on every 5-second boundary."
    : `Inferred in-browser from live 1-minute/1-hour candles with the validation-calibrated field model; refreshed whenever a new ${hm.cadence} bar closes.`) + deepNote;
  // expert bars
  const exp = rec.experts || {};
  const rows = [["Core Linear", exp.CLM], ["QAI Interference", exp.QAI], ["Deep MLP", exp.MLP]];
  $("#sdExperts").innerHTML = rows.map(([name, p]) => {
    const pu = p ?? 0.5, u = pu >= 0.5;
    return `<div class="expert-bar-row ${u ? "up" : "down"}"><span class="lbl">${name}</span><span class="expert-bar-track"><i style="width:${(pu * 100).toFixed(1)}%"></i></span><span class="val">${p == null ? "—" : (pu * 100).toFixed(1) + "%"}</span></div>`;
  }).join("");
  $("#sdProb").textContent = (rec.p_up * 100).toFixed(2) + "%";
  $("#sdPdown").textContent = `P(DOWN) ${((1 - rec.p_up) * 100).toFixed(2)}%`;
  $("#sdScaleFill").style.width = (rec.p_up * 100).toFixed(1) + "%";
  const srvText = srv ? `${(srv.p_up * 100).toFixed(1)}% ${srv.direction}` : "—";
  $("#sdMiniStats").innerHTML = `<span>Confidence <b>${(conf * 100).toFixed(1)}%</b></span><span>Server Deep <b>${srvText}</b></span><span>Horizon <b>${hm.label}</b></span>`;
  // regime chips
  const f = rec.features || {};
  const chips = [
    ["HURST", (f.hurst_60 ?? 0.5).toFixed(2)], ["VOL RATIO", (f.vol_ratio ?? 0).toFixed(2)],
    ["ENTROPY", (f.entropy_60 ?? 0).toFixed(2)], ["TAKER IMB", (f.taker_imb_20 >= 0 ? "+" : "") + (f.taker_imb_20 ?? 0).toFixed(2)],
    ["OU Z", (f.ou_z_60 >= 0 ? "+" : "") + (f.ou_z_60 ?? 0).toFixed(2)], ["FNG", (f.fng_c >= 0 ? "+" : "") + (f.fng_c ?? 0).toFixed(2)],
  ];
  if (sym === state.selectedSymbol && state.depth && Date.now() - state.depth.ts < 5000) {
    chips.push(["BOOK IMB", (state.depth.imbNotional >= 0 ? "+" : "") + (state.depth.imbNotional * 100).toFixed(0) + "%"]);
    if (state.depth.spreadBps != null) chips.push(["SPREAD", state.depth.spreadBps.toFixed(2) + " bps"]);
  }
  $("#sdRegime").innerHTML = chips.map(([k, v]) => `<span class="regime-chip">${k} <b>${v}</b></span>`).join("");
  // drivers from field linear expert
  let drivers = [];
  try {
    const fh = state.field?.cadences?.[hm.cadence]?.horizons?.[hz];
    const clm = fh?.models?.CLM, names = state.field?.cadences?.[hm.cadence]?.raw_features;
    if (clm && names) {
      names.forEach((n, i) => {
        const z = ((rec.features[n] ?? 0) - clm.mean[i]) / (clm.scale[i] || 1);
        drivers.push({ name: n, contrib: z * clm.coef[i] });
      });
      drivers.sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
      drivers = drivers.slice(0, 4);
    }
  } catch (e) {}
  $("#sdDrivers").innerHTML = drivers.length ? `<span class="kicker" style="margin-bottom:2px">TOP FIELD DRIVERS</span>` + drivers.map((d) => `<div class="driver-row"><span class="drv-name">${esc(niceFeature(d.name))}</span><span class="drv-val ${d.contrib >= 0 ? "pos" : "neg"}">${d.contrib >= 0 ? "+" : ""}${d.contrib.toFixed(3)}</span></div>`).join("") : "";
  $("#sdIssued").textContent = fmtUTC(rec.issued_at, false);
  $("#sdResolves").textContent = fmtUTC(rec.resolves_at, false);
  $("#sdCountdown").textContent = fmtCountdown(rec.resolves_at - serverNow());
  const st = state.tracker.stats[hz];
  $("#sdHit").textContent = st && st.n ? `${((st.correct / st.n) * 100).toFixed(1)}% (${st.correct}/${st.n})` : "—";
  $("#sdEngineNote").textContent = `Entry $${fmtPrice(rec.issued_price)} · ${hm.cadence} cadence · Field experts: CLM + QAI + DeepMLP, calibrated per coin on validation data. ${srv ? "Server Deep Ensemble uses 7 experts on 75 features." : ""}`;
  const agreeEl = $("#agreeMeter");
  if (agreeEl && srv) agreeEl.textContent = `Field vs Deep: ${(rec.p_up >= 0.5) === (srv.p_up >= 0.5) ? "aligned" : "divergent"} (${((rec.p_up - srv.p_up) * 100).toFixed(1)} pp)`;
  else if (agreeEl) agreeEl.textContent = "Field engine · live";
}

/* ----------------------------- timers / local ledger ----------------------------- */
function updateTimers() {
  state.uiTick++;
  const now = serverNow();
  for (const hz of state.hzList) {
    const rec = state.predictions[hz]; if (!rec) continue;
    const tile = document.getElementById("tile-" + hz); if (!tile) continue;
    const c = tile.querySelector(".hz-count"); if (c) c.textContent = fmtCountdown(rec.resolves_at - now);
  }
  const rec = state.predictions[state.selectedHz];
  if (rec) { const el = $("#sdCountdown"); if (el) el.textContent = fmtCountdown(rec.resolves_at - now); }
  // expire pending from storage occasionally
  if (state.uiTick % 40 === 0) {
    const before = state.pendingLocal.length;
    state.pendingLocal = state.pendingLocal.filter((p) => p.cadence === "1s" || p.resolves_at > now - 3 * 86400000);
    if (state.pendingLocal.length !== before) saveTracker();
    updateSessionStat();
  }
}
function renderLocalLedger() {
  const body = $("#localLedgerBody"); if (!body) return;
  const rows = HZ_ORDER.filter((hz) => state.tracker.stats[hz]?.n > 0);
  if (!rows.length) { body.innerHTML = `<tr><td colspan="5" class="empty-row">Waiting for first resolutions… forecasts resolve automatically when their horizon closes.</td></tr>`; return; }
  body.innerHTML = rows.map((hz) => {
    const s = state.tracker.stats[hz], rec = state.predictions[hz];
    const rate = s.correct / s.n;
    return `<tr><td>${esc(state.hzMeta[hz]?.label || hz)}</td><td>${s.n}</td><td>${s.correct}</td><td class="${rate >= 0.5 ? "pos" : "neg"}">${(rate * 100).toFixed(1)}%</td><td>${rec ? `<span class="${rec.direction === "UP" ? "pos" : "neg"}">${rec.direction === "UP" ? "▲" : "▼"} ${(rec.p_up * 100).toFixed(1)}%</span>` : "—"}</td></tr>`;
  }).join("");
}
function renderRecentFeed() {
  const el = $("#recentFeed"); if (!el) return;
  const rc = state.tracker.recent || [];
  const countEl = $("#recentCount"); if (countEl) countEl.textContent = rc.length ? `last ${rc.length} resolutions` : "";
  if (!rc.length) { el.innerHTML = `<div class="empty-row">No resolutions yet in this session.</div>`; return; }
  el.innerHTML = rc.slice(0, 14).map((r) => {
    const c = state.coins[r.symbol]; const ok = r.correct;
    return `<div class="feed-item">${c ? avatarHtml(c) : ""}<div class="fi-main"><div class="fi-title">${esc(c?.base || r.symbol)} · ${esc(state.hzMeta[r.hz]?.label || r.hz)} <span class="muted-small">${r.direction} ${(r.p_up * 100).toFixed(1)}%</span></div><div class="fi-sub">$${fmtPrice(r.issued_price)} → $${fmtPrice(r.resolve_price)} · ${fmtUTC(r.resolved_at, true)}</div></div><div class="fi-result"><span class="${ok ? "ok" : "miss"}">${ok ? "✓ HIT" : "✕ MISS"}</span><br>${fmtSignedPct(r.actual_return * 100, 2)}</div></div>`;
  }).join("");
}

/* ----------------------------- performance section ----------------------------- */
function renderPerformance() {
  const perf = state.perf; if (!perf) return;
  const hzs = HZ_ORDER.filter((h) => perf.horizons[h]);
  const sh = perf.summary || {};
  const chips = $("#perfSummaryChips");
  if (chips) chips.innerHTML = `<span class="status-chip status-neutral">Weighted raw <b style="color:var(--text);margin-left:4px">${pct(sh.weighted_accuracy, 2)}</b></span><span class="status-chip status-neutral">Balanced <b style="color:var(--text);margin-left:4px">${pct(sh.weighted_balanced_accuracy, 2)}</b> · base ${pct(sh.weighted_majority_baseline, 2)}</span><span class="status-chip status-warn">90% target unmet</span>`;
  // horizon balanced accuracy bars
  drawHorizonBars($("#horizonChart"), hzs.map((hz) => ({ hz, accuracy: perf.horizons[hz].balanced_accuracy, n: perf.horizons[hz].n })));
  // table
  const tb = $("#horizonTableBody");
  if (tb) {
    tb.innerHTML = hzs.map((hz) => {
      const r = perf.horizons[hz];
      const sel = r.selective["0.65"];
      const p60 = r.paper["0.60"], p55 = r.paper["0.55"];
      const sig = r.balanced_p < 0.05 && r.balanced_edge > 0;
      const verdict = (r.balanced_edge <= 0) ? `<span class="verdict-pill no">NO SKILL</span>` : sig ? `<span class="verdict-pill sup">BAL. SKILL · p&lt;.05</span>` : `<span class="verdict-pill no">WEAK</span>`;
      return `<tr>
        <td>${esc(r.label)} <span class="muted-small">${r.cadence}</span></td>
        <td>${r.n.toLocaleString()}</td>
        <td class="${r.accuracy >= r.majority_baseline ? "pos" : "neg"}">${pct(r.accuracy, 2)}</td>
        <td>${pct(r.majority_baseline, 2)} <span class="muted-small">↑${(r.up_rate * 100).toFixed(1)}% up</span></td>
        <td class="${r.balanced_edge > 0 ? "pos" : "neg"}">${pct(r.balanced_accuracy, 2)}</td>
        <td class="${r.skill_vs_majority > 0 ? "pos" : "neg"}">${pp(r.skill_vs_majority, 2)}</td>
        <td>${(r.ci95[0] * 100).toFixed(2)}–${(r.ci95[1] * 100).toFixed(2)}%</td>
        <td>${r.brier.toFixed(4)}</td><td>${r.log_loss.toFixed(4)}</td><td>${(r.ece * 100).toFixed(2)}%</td>
        <td>${sel.accuracy == null ? "—" : `${pct(sel.accuracy, 2)} <span class="muted-small">@ ${pct(sel.coverage, 1)} cov</span>`}</td>
        <td>${p60.n_trades > 0 ? `<span class="${p60.total_net_pct >= 0 ? "pos" : "neg"}">${fmtSignedPct(p60.total_net_pct, 2)}</span> <span class="muted-small">· ${fmtBps(p60.avg_net_bps, 1)}/trade</span>` : `<span class="muted-small">conf≥0.60: no trades · conf≥0.55: ${fmtSignedPct(p55.total_net_pct, 2)}</span>`}</td>
        <td>${verdict}</td></tr>`;
    }).join("");
  }
  // calibration selector
  const csel = $("#calibSelect");
  if (csel) {
    csel.innerHTML = hzs.map((hz) => `<option value="${hz}">${esc(perf.horizons[hz].label)} · ${perf.horizons[hz].cadence}</option>`).join("");
    state.calibHz = hzs.includes("1h") ? "1h" : hzs[0];
    csel.value = state.calibHz;
    csel.onchange = () => { state.calibHz = csel.value; drawCalibChart(); };
    drawCalibChart();
  }
  renderHeatmap();
  // default cell
  const defSym = state.perf.per_coin?.BTCUSDT?.["1h"] ? "BTCUSDT" : Object.keys(state.perf.per_coin || {})[0];
  if (defSym) selectCell(defSym, state.perf.per_coin[defSym]["1h"] ? "1h" : Object.keys(state.perf.per_coin[defSym])[0], false);
  // equity tabs
  const etabs = $("#equityTabs");
  if (etabs) {
    state.equityHz = hzs.includes("1h") ? "1h" : hzs[0];
    etabs.innerHTML = hzs.map((hz) => `<button data-eq="${hz}" class="${hz === state.equityHz ? "active" : ""}">${hz}</button>`).join("");
    etabs.onclick = (e) => { const b = e.target.closest("button[data-eq]"); if (!b) return; state.equityHz = b.dataset.eq; state.equityCoin = "ALL"; const cs = $("#equityCoinSelect"); if (cs) cs.value = "ALL"; $$("#equityTabs button").forEach((x) => x.classList.toggle("active", x === b)); drawEquity(); };
    const cs = $("#equityCoinSelect");
    if (cs) {
      cs.innerHTML = `<option value="ALL">Equal-weight universe</option>` + state.universe.map((c) => `<option value="${c.symbol}">${esc(c.name)} (${esc(c.base)})</option>`).join("");
      cs.onchange = () => { state.equityCoin = cs.value; drawEquity(); };
    }
    drawEquity();
  }
  renderLiveTracker();
}
function drawCalibChart() {
  const perf = state.perf; if (!perf) return; const r = perf.horizons[state.calibHz]; const cv = $("#calibChart"); if (!r || !cv) return;
  drawCalibration(cv, r.reliability, r.ece, { tooltipEl: ensureTip(cv) });
  const note = $("#calibNote");
  if (note) note.textContent = `${r.label}: ECE ${(r.ece * 100).toFixed(2)}% · mean confidence ${(r.mean_confidence * 100).toFixed(2)}% · observed accuracy ${(r.accuracy * 100).toFixed(2)}%. Points near the diagonal are well calibrated.`;
}
function heatColor(edge) {
  const strength = clamp(Math.abs(edge) / 0.025, 0.08, 1);
  if (edge >= 0) return `rgba(45,212,191,${(strength * 0.5).toFixed(3)})`;
  return `rgba(251,113,133,${(strength * 0.46).toFixed(3)})`;
}
function renderHeatmap() {
  const wrap = $("#coinHeatmap"); if (!wrap || !state.perf) return;
  const hzs = HZ_ORDER.filter((h) => state.perf.horizons[h]);
  let html = `<div class="hm-row"><div class="hm-label"></div>${hzs.map((hz) => `<div class="hm-head">${hz}</div>`).join("")}</div>`;
  for (const coin of state.universe) {
    const row = state.perf.per_coin[coin.symbol] || {};
    html += `<div class="hm-row"><div class="hm-label">${avatarHtml(coin)}<b>${esc(coin.base)}</b></div>`;
    for (const hz of hzs) {
      const c = row[hz];
      if (!c) { html += `<div class="hm-cell empty" title="Not evaluated for ${esc(coin.base)} · ${hz}">—</div>`; continue; }
      const edge = c.balanced_accuracy - 0.5;
      html += `<button class="hm-cell" data-sym="${coin.symbol}" data-hz="${hz}" style="background:${heatColor(edge)}" title="${esc(coin.base)} · ${hz} — balanced accuracy ${(c.balanced_accuracy * 100).toFixed(2)}% (${(edge * 100 >= 0 ? "+" : "") + (edge * 100).toFixed(2)} pp) · raw ${(c.accuracy * 100).toFixed(2)}% vs majority base ${(c.majority_baseline * 100).toFixed(2)}% · n=${c.n.toLocaleString()} · ECE ${(c.ece * 100).toFixed(2)}%" type="button">${(c.balanced_accuracy * 100).toFixed(1)}</button>`;
    }
    html += `</div>`;
  }
  wrap.innerHTML = html;
  wrap.onclick = (e) => { const b = e.target.closest(".hm-cell[data-sym]"); if (b) selectCell(b.dataset.sym, b.dataset.hz, true); };
}
function wilson(k, n) {
  if (!n) return [0, 0]; const z = 1.96, p = k / n, den = 1 + z * z / n;
  const c = (p + z * z / (2 * n)) / den, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}
function selectCell(sym, hz, updateChartOnly = false) {
  const c = state.perf?.per_coin?.[sym]?.[hz]; if (!c) return;
  state.selectedCell = { sym, hz };
  $$(".hm-cell.selected").forEach((x) => x.classList.remove("selected"));
  const el = document.querySelector(`.hm-cell[data-sym="${sym}"][data-hz="${hz}"]`); if (el) { el.classList.add("selected"); if (updateChartOnly) el.scrollIntoView({ block: "nearest", inline: "center", behavior: "smooth" }); }
  const coin = state.coins[sym], hm = state.hzMeta[hz];
  $("#cellTitle").textContent = `${coin?.name || sym} · ${hm?.label || hz}`;
  $("#cellCadence").textContent = `${c.cadence} cadence · OOS test`;
  const k = Math.round(c.accuracy * c.n); const [lo, hi] = wilson(k, c.n);
  const cellPaper = c.paper || null;
  const bestPaper = cellPaper ? (cellPaper["0.60"]?.n_trades > 0 ? ["0.60", cellPaper["0.60"]] : cellPaper["0.55"]?.n_trades > 0 ? ["0.55", cellPaper["0.55"]] : ["—", null]) : null;
  $("#cellStats").innerHTML = `<div class="cell-grid">
    <div class="cell-stat"><span>Raw OOS accuracy</span><b class="${c.accuracy >= c.majority_baseline ? "pos" : "neg"}">${pct(c.accuracy, 2)}</b></div>
    <div class="cell-stat"><span>Majority-class baseline · UP rate</span><b>${pct(c.majority_baseline, 2)} · ${pct(c.up_rate, 1)}</b></div>
    <div class="cell-stat"><span>Balanced accuracy</span><b class="${c.balanced_edge > 0 ? "pos" : "neg"}">${pct(c.balanced_accuracy, 2)} <span class="muted-small">(${pp(c.balanced_edge, 2)})</span></b></div>
    <div class="cell-stat"><span>Skill vs majority baseline</span><b class="${c.skill_vs_majority > 0 ? "pos" : "neg"}">${pp(c.skill_vs_majority, 2)}</b></div>
    <div class="cell-stat"><span>95% Wilson CI (raw) · N</span><b>${(lo * 100).toFixed(2)}–${(hi * 100).toFixed(2)}% · ${c.n.toLocaleString()}</b></div>
    <div class="cell-stat"><span>ECE · Brier · MCC</span><b>${(c.ece * 100).toFixed(2)}% · ${c.brier.toFixed(4)} · ${c.mcc?.toFixed(3) ?? "—"}</b></div>
  </div>
  <div class="cell-thresholds">${["0.55", "0.60", "0.65", "0.70"].map((th) => { const s = c.selective?.[th]; return s && s.accuracy != null ? `<span class="cell-th">conf≥${th}: <b>${pct(s.accuracy, 2)}</b> raw / ${pct(s.balanced_accuracy, 2)} bal @ ${pct(s.coverage, 1)} cov</span>` : ""; }).join("")}</div>
  ${bestPaper && bestPaper[1] ? `<p class="chart-note" style="margin-top:9px">Fee-aware paper at conf≥${bestPaper[0]}: ${bestPaper[1].n_trades} trades · win ${pct(bestPaper[1].win_rate, 1)} · avg ${fmtBps(bestPaper[1].avg_net_bps, 1)} · net ${fmtSignedPct(bestPaper[1].total_net_pct, 2)}. Balanced p-value for directional skill: ${fmtSci(c.balanced_p)}.</p>` : ""}`;
  const cv = $("#cellHistChart"); if (cv) drawMiniHistogram(cv, c.reliability, c.balanced_edge >= 0 ? C.cyan : C.rose);
}

function eqCurveFor(hz, coin) {
  const eq = state.perf?.equity?.[hz]; if (!eq) return null;
  if (coin === "ALL") return eq;
  return state.perf?.equity_by_coin?.[hz]?.[coin] || null;
}
function drawEquity() {
  const perf = state.perf; const hz = state.equityHz; if (!perf?.horizons?.[hz]) return;
  const cv = $("#equityChart"); if (!cv) return;
  const curve = eqCurveFor(hz, state.equityCoin);
  const r = perf.horizons[hz];
  let paper, pth;
  if (state.equityCoin === "ALL") {
    paper = r.paper[curve?.threshold || "0.60"]; pth = curve?.threshold || "0.60";
    if (!paper || paper.n_trades === 0) { paper = r.paper["0.55"]; pth = "0.55"; }
  } else {
    const c = perf.per_coin[state.equityCoin]?.[hz]; pth = (c?.paper?.["0.60"]?.n_trades > 0) ? "0.60" : "0.55";
    paper = c?.paper?.[pth] || { n_trades: 0 };
  }
  if (!curve) {
    drawLineChart(cv, { labels: [], series: [], emptyText: "No trades for this selection — confidence threshold never triggered." });
    ["#eqThreshold", "#eqNet", "#eqDd", "#eqSharpe", "#eqTrades", "#eqAvg"].forEach((s) => { const el = $(s); if (el) el.textContent = "—"; });
    const tt = $("#thresholdTable"); if (tt) tt.innerHTML = "";
    return;
  }
  const labels = curve.dates.map((d) => d.slice(5));
  drawLineChart(cv, {
    labels,
    series: [
      { name: "AETHER strategy", color: C.cyan, values: curve.strategy, fill: true, fillTop: "rgba(94,234,212,0.2)", width: 2.2 },
      { name: "Buy & hold", color: C.violet, values: curve.benchmark, dash: [5, 4], width: 1.7 },
    ],
    yFormat: (v) => v.toFixed(2) + "×", pad: 0.12, xTicks: 7, zeroLine: null, tooltipEl: ensureTip(cv),
  });
  $("#eqThreshold").textContent = `conf ≥ ${pth}`;
  $("#eqNet").textContent = fmtSignedPct(paper?.total_net_pct, 2);
  $("#eqNet").className = (paper?.total_net_pct || 0) >= 0 ? "pos" : "neg";
  $("#eqDd").textContent = paper?.max_drawdown_pct != null ? paper.max_drawdown_pct.toFixed(2) + "%" : "—";
  $("#eqSharpe").textContent = paper?.sharpe != null ? paper.sharpe.toFixed(2) : "—";
  $("#eqTrades").textContent = paper?.n_trades ? `${paper.n_trades} · ${pct(paper.win_rate, 1)}` : "0 trades";
  $("#eqAvg").textContent = paper?.avg_net_bps != null ? fmtBps(paper.avg_net_bps, 1) : "—";
  // threshold mini table
  const src = state.equityCoin === "ALL" ? r.paper : (perf.per_coin[state.equityCoin]?.[hz]?.paper || {});
  $("#thresholdTable").innerHTML = `<div class="th-row head"><span>Conf</span><span>Trades</span><span>Avg net</span><span>Total net</span></div>` + ["0.55", "0.60", "0.65"].map((th) => {
    const p = src[th] || {};
    return `<div class="th-row"><span>≥ ${th}</span><span>${p.n_trades ?? 0}</span><span>${p.avg_net_bps != null ? fmtBps(p.avg_net_bps, 1) : "—"}</span><b class="${(p.total_net_pct || 0) >= 0 ? "pos" : "neg"}">${p.n_trades ? fmtSignedPct(p.total_net_pct, 2) : "—"}</b></div>`;
  }).join("");
}

function renderLiveTracker() {
  const live = state.live; const statsEl = $("#liveStats"), tb = $("#liveTableBody");
  if (!live) { if (statsEl) statsEl.innerHTML = `<div class="empty-row">Live tracker starts with the first scheduled cycle.</div>`; return; }
  const m = live.metrics || {};
  const rows = HZ_ORDER.filter((hz) => m[hz]?.metrics?.n > 0);
  const totalN = rows.reduce((s, hz) => s + m[hz].metrics.n, 0);
  const totalK = rows.reduce((s, hz) => s + Math.round(m[hz].metrics.accuracy * m[hz].metrics.n), 0);
  const totalBal = totalN ? rows.reduce((s, hz) => s + (m[hz].metrics.balanced_accuracy ?? 0.5) * m[hz].metrics.n, 0) / totalN : 0;
  const totalBase = totalN ? rows.reduce((s, hz) => s + (m[hz].metrics.majority_baseline ?? 0.5) * m[hz].metrics.n, 0) / totalN : 0;
  const meta = live.meta || {};
  if (statsEl) statsEl.innerHTML = `
    <div class="live-stat"><span>Resolved forecasts</span><b>${totalN.toLocaleString()}</b><small>${(meta.pending || 0).toLocaleString()} pending resolution</small></div>
    <div class="live-stat"><span>Live raw accuracy</span><b class="${totalN && totalK / totalN >= totalBase ? "pos" : "neg"}">${totalN ? pct(totalK / totalN, 2) : "—"}</b><small>${totalN ? `majority base ${pct(totalBase, 2)}` : "collecting outcomes"}</small></div>
    <div class="live-stat"><span>Live balanced accuracy</span><b class="${totalN && totalBal >= 0.5 ? "pos" : "neg"}">${totalN ? pct(totalBal, 2) : "—"}</b><small>${totalN ? `${pp(totalBal - 0.5, 2)} vs coin flip` : "no resolved outcomes yet"}</small></div>
    <div class="live-stat"><span>Last server cycle</span><b style="font-size:15px">${live.updated_at_ms ? fmtUTC(live.updated_at_ms, true) : "—"}</b><small>${(meta.cycles || 0).toLocaleString()} cycles · ${esc(meta.exchange || "—")} · ${meta.last_cycle_seconds ?? "—"}s</small></div>`;
  if (tb) {
    tb.innerHTML = rows.length ? rows.map((hz) => {
      const r = m[hz], mm = r.metrics, pp2 = r.paper || {};
      const sel = mm.selective?.["0.60"] || {};
      return `<tr><td>${esc(state.hzMeta[hz]?.label || hz)}</td><td>${mm.n}</td><td class="${mm.accuracy >= (mm.majority_baseline ?? 0.5) ? "pos" : "neg"}">${pct(mm.accuracy, 2)}</td><td>${pct(mm.majority_baseline ?? 0.5, 2)}</td><td class="${(mm.balanced_accuracy ?? 0.5) >= 0.5 ? "pos" : "neg"}">${pct(mm.balanced_accuracy ?? 0.5, 2)}</td><td>${mm.brier.toFixed(4)}</td><td>${sel.accuracy != null ? `${pct(sel.accuracy, 2)} @ ${pct(sel.coverage, 1)}` : "—"}</td><td>${pp2.n_trades ?? 0}</td><td class="${(pp2.total_net_pct || 0) >= 0 ? "pos" : "neg"}">${pp2.n_trades ? fmtSignedPct(pp2.total_net_pct, 2) : "—"}</td></tr>`;
    }).join("") : `<tr><td colspan="9" class="empty-row">No forecast horizons have resolved yet. The server cycle stores snapshots now and resolves them at each horizon close.</td></tr>`;
  }
  const tr = $("#liveTrackRecord");
  if (tr) tr.textContent = totalN ? `${totalN.toLocaleString()} resolved · ${pct(totalK / totalN, 2)} raw, majority base ${pct(totalBase, 2)}, balanced ${pct(totalBal, 2)} — small-sample, ongoing` : `collecting evidence · ${meta.pending || 0} forecasts pending`;
  $("#liveUpdated").textContent = live.updated_at ? `updated ${fmtUTC(live.updated_at_ms, true)}` : "";
}
async function refreshLiveState() {
  try {
    const live = await fetchJSON("data/live.json");
    if (live?.updated_at_ms && live.updated_at_ms >= (state.live?.updated_at_ms || 0)) {
      state.live = live; renderLiveTracker(); renderStatic(); updateAllTiles(); if (state.predictions[state.selectedHz]) renderSignalDetail();
    }
  } catch (e) {}
  try {
    const evo = await fetchJSON("data/evolution.json");
    if (evo?.generated_at && evo.generated_at !== state.evolution?.generated_at) { state.evolution = evo; renderEvolution(); }
  } catch (e) {}
}

/* ----------------------------- research lab ----------------------------- */
const FAMILY_META = {
  ensemble_cell: { title: "Ensemble cell edge", icon: "Σ", color: C.cyan, desc: "Does the Deep Ensemble beat a coin flip on each coin × horizon hold-out cell?" },
  expert_model: { title: "Expert model edge", icon: "Ω", color: C.violet, desc: "Pooled out-of-sample edge of each base expert and the equal-weight baseline." },
  feature_signal: { title: "Physical feature signals", icon: "∂", color: C.blue, desc: "Top univariate features selected on train; directional rule scored on validation." },
  structural: { title: "Structural claims", icon: "Δ", color: C.amber, desc: "Meta-stacking, selective confidence, horizon decay and calibration claims." },
  fee_aware: { title: "Fee-aware viability", icon: "₣", color: C.green, desc: "Can daily portfolio returns survive 24 bps round-trip costs after confidence gating?" },
};
function renderResearch() {
  const r = state.research;
  const chips = $("#researchSummaryChips");
  if (!r) {
    if (chips) chips.innerHTML = `<span class="status-chip status-neutral">Research audit pending</span>`;
    return;
  }
  const hyps = r.hypotheses || []; state.hyps = hyps; state.hypFiltered = hyps;
  const fams = r.families || {};
  if (chips) chips.innerHTML = `<span class="status-chip status-neutral"><b style="color:var(--text)">${(r.n_hypotheses || hyps.length).toLocaleString()}</b>&nbsp;hypotheses</span><span class="status-chip status-ok"><b>${r.n_fdr_supported ?? 0}</b>&nbsp;FDR-supported</span><span class="status-chip status-warn"><b>${r.n_not_supported ?? 0}</b>&nbsp;not supported</span>`;
  const grid = $("#familyGrid");
  if (grid) {
    grid.innerHTML = Object.entries(FAMILY_META).map(([key, meta]) => {
      const f = fams[key] || { n: 0, supported: 0, rejected: 0 };
      const supPct = f.n ? f.supported / f.n : 0;
      return `<div class="fam-card" data-family="${key}">
        <div class="fam-icon" style="color:${meta.color};background:${meta.color}18;border:1px solid ${meta.color}33">${meta.icon}</div>
        <h4>${esc(meta.title)}</h4><p>${esc(meta.desc)}</p>
        <div class="fam-stats"><span><b>${f.n}</b> tests</span><span class="sup"><b>${f.supported}</b> supported</span></div>
        <div class="fam-bar"><i style="width:${(supPct * 100).toFixed(1)}%"></i></div>
      </div>`;
    }).join("");
    grid.onclick = (e) => {
      const card = e.target.closest(".fam-card"); if (!card) return;
      const fam = card.dataset.family;
      $$(".fam-card").forEach((x) => x.classList.toggle("active", x === card));
      state.hypFamily = fam; state.hypPage = 0; const fsel = $("#hypFamily"); if (fsel) fsel.value = fam;
      applyHypFilters(); document.querySelector(".research-grid")?.scrollIntoView({ behavior: "smooth", block: "start" });
    };
  }
  // filter selects
  const fsel = $("#hypFamily");
  if (fsel) {
    fsel.innerHTML = `<option value="all">All families</option>` + Object.entries(FAMILY_META).map(([k, m]) => `<option value="${k}">${esc(m.title)} (${fams[k]?.n ?? 0})</option>`).join("");
    fsel.onchange = () => { state.hypFamily = fsel.value; state.hypPage = 0; $$(".fam-card").forEach((x) => x.classList.toggle("active", x.dataset.family === fsel.value)); applyHypFilters(); };
  }
  const vsel = $("#hypVerdict"); if (vsel) vsel.onchange = () => { state.hypVerdict = vsel.value; state.hypPage = 0; applyHypFilters(); };
  const hs = $("#hypSearch"); if (hs) hs.oninput = () => { state.hypSearch = hs.value.toLowerCase(); state.hypPage = 0; applyHypFilters(); };
  $("#hypPrev")?.addEventListener("click", () => { state.hypPage = Math.max(0, state.hypPage - 1); renderHypPage(); });
  $("#hypNext")?.addEventListener("click", () => { const max = Math.max(0, Math.ceil(state.hypFiltered.length / 25) - 1); state.hypPage = Math.min(max, state.hypPage + 1); renderHypPage(); });
  applyHypFilters();
  // notebook
  const nb = $("#notebook");
  if (nb) nb.innerHTML = (r.notebook || []).map((n) => `<div class="nb-item ${n.tone || ""}"><div class="nb-time">${esc(n.tag || "NOTE")}</div><b>${esc(n.title)}</b><p>${esc(n.text)}</p></div>`).join("") || `<div class="empty-row">No notebook entries.</div>`;
  const fl = $("#failList");
  if (fl) fl.innerHTML = (r.failed_examples || []).map((f) => `<li><span><b>${esc(f.title)}</b> — ${esc(f.text)}</span></li>`).join("");
}
function applyHypFilters() {
  const { hypFamily, hypVerdict, hypSearch } = state;
  state.hypFiltered = state.hyps.filter((h) => {
    if (hypFamily !== "all" && h.family !== hypFamily) return false;
    if (hypVerdict === "supported" && h.verdict !== "supported") return false;
    if (hypVerdict === "not_supported" && h.verdict === "supported") return false;
    if (hypSearch) { const t = `${h.id} ${h.family} ${h.hypothesis} ${h.scope || ""} ${h.metric_label || ""}`.toLowerCase(); if (!t.includes(hypSearch)) return false; }
    return true;
  });
  renderHypPage();
}
function renderHypPage() {
  const tb = $("#hypTableBody"); if (!tb) return;
  const pageSize = 25, start = state.hypPage * pageSize, rows = state.hypFiltered.slice(start, start + pageSize);
  tb.innerHTML = rows.length ? rows.map((h) => {
    const v = h.verdict;
    const pill = v === "supported" ? `<span class="verdict-pill sup">SUPPORTED</span>` : v === "contrarian" ? `<span class="verdict-pill neg">CONTRARIAN</span>` : `<span class="verdict-pill no">NOT SUPPORTED</span>`;
    return `<tr><td>${esc(h.id)}</td><td class="dim">${esc((FAMILY_META[h.family]?.title || h.family).replace(" ", "\n"))}</td><td class="wrap">${esc(h.hypothesis)}${h.scope ? `<br><span class="muted-small">${esc(h.scope)}</span>` : ""}</td><td>${h.n != null ? Number(h.n).toLocaleString() : "—"}</td><td>${esc(h.metric_label || "")}</td><td>${fmtSci(h.p_value)}</td><td>${fmtSci(h.q_value)}</td><td>${pill}</td></tr>`;
  }).join("") : `<tr><td colspan="8" class="empty-row">No hypotheses match these filters.</td></tr>`;
  const pages = Math.max(1, Math.ceil(state.hypFiltered.length / pageSize));
  $("#hypPageInfo").textContent = `${state.hypPage + 1} / ${pages} · ${state.hypFiltered.length.toLocaleString()} hypotheses`;
}

/* ----------------------------- autonomous evolution panel ----------------------------- */
const EVO_FAMILY = { rl_allocator: "RL-Hedge allocator", derivatives_flow: "Derivatives flow", onchain_macro: "On-chain macro", live_tracking: "Live ledger", research_scan: "Research scan", orderbook_micro: "Order-book micro", live_rl_promotion: "Live RL promotion", live_altdata: "Live alt-data audit" };
function renderEvolution() {
  const e = state.evolution; if (!e) return;
  const by = e.db?.predictions_by_role || {}; const tb = e.db?.tables || {};
  const last = e.last_run || {};
  const stats = [
    ["Live resolved", (by.live_snapshot?.resolved ?? 0).toLocaleString(), `${(by.live_snapshot?.pending ?? 0).toLocaleString()} pending`],
    ["Shadow replay", (by.replay?.resolved ?? 0).toLocaleString(), "post-snapshot forecasts"],
    ["SQLite predictions", (tb.predictions ?? 0).toLocaleString(), "live + replay rows"],
    ["Paper trades", (tb.paper_trades ?? 0).toLocaleString(), "fee-aware, 24 bps"],
    ["Hypotheses stored", (tb.hypotheses ?? 0).toLocaleString(), "FDR-audited"],
    ["Retrain events", (tb.retrain_events ?? 0).toLocaleString(), `last ${last.cadence || "—"} · ${last.seconds ?? "—"}s`],
  ];
  const statsEl = $("#evoStats");
  if (statsEl) {
    const pbh = e.live?.pending_by_hz || {};
    const pkeys = HZ_ORDER.filter((h) => pbh[h]);
    const pendingHtml = pkeys.length ? `<div class="evo-pending"><span>Pending live resolutions</span>${pkeys.map((h) => `<b>${esc(h)} <i>${pbh[h].pending.toLocaleString()}</i>${pbh[h].next_resolves_at ? ` · next ${fmtCountdown(pbh[h].next_resolves_at - Date.now())}` : ""}</b>`).join("")}</div>` : "";
    statsEl.innerHTML = stats.map(([k, v, s]) => `<div class="evo-stat"><span>${k}</span><b>${v}</b><small>${s}</small></div>`).join("") + pendingHtml;
  }
  // retrain table
  const rbody = $("#retrainBody"); const evs = e.retrain_events || [];
  const rmeta = $("#retrainMeta"); if (rmeta) rmeta.textContent = last.run_id ? `${last.run_id} · ${last.n_hypotheses ?? 0} new hypotheses` : "—";
  if (rbody) {
    rbody.innerHTML = evs.length ? evs.slice(0, 14).map((r) => {
      const d = String(r.decision || ""); const good = ["promote", "retain", "promote_live", "retain_live"].includes(d); const bad = ["demote", "demote_live"].includes(d);
      const cls = good ? "sup" : bad ? "neg" : d === "skipped_overlap" ? "skip" : "no";
      const label = d === "skipped_overlap" ? "SKIPPED · OVERLAP" : d.replace(/_/g, " ").toUpperCase();
      const ts = r.created_at ? new Date(Number(r.created_at)).toISOString().slice(5, 16).replace("T", " ") : "—";
      const delta = r.baseline_logloss != null && r.challenger_logloss != null ? r.baseline_logloss - r.challenger_logloss : null;
      const dacc = r.baseline_acc != null && r.challenger_acc != null ? r.challenger_acc - r.baseline_acc : null;
      return `<tr title="${esc(r.reason || "")}"><td>${ts}</td><td>${esc(r.cadence)} · ${esc(r.hz)}</td><td>${esc(r.challenger)}</td><td>${r.baseline_logloss != null ? r.baseline_logloss.toFixed(4) : "—"}</td><td>${r.challenger_logloss != null ? r.challenger_logloss.toFixed(4) : "—"}</td><td class="${delta == null ? "dim" : delta > 0 ? "pos" : "neg"}">${delta == null ? "—" : (delta >= 0 ? "+" : "") + delta.toFixed(4)}</td><td class="${dacc == null ? "dim" : dacc >= 0 ? "pos" : "neg"}">${dacc == null ? "—" : (dacc >= 0 ? "+" : "") + (dacc * 100).toFixed(2) + " pp"}</td><td><span class="verdict-pill ${cls}">${label}</span></td></tr>`;
    }).join("") : `<tr><td colspan="8" class="empty-row">No retrain events yet.</td></tr>`;
  }
  // RL summary
  const rl = e.rl || {}; const enabled = rl.enabled_cells || [];
  const chip = $("#rlEnabledChip"); if (chip) { chip.textContent = `${enabled.length} promoted`; chip.title = enabled.join(", ") || "No cell passed the causal walk-forward gate yet"; }
  const rsum = $("#rlSummary");
  if (rsum) rsum.innerHTML = `<div class="rl-card"><span>Promoted live cells</span><b>${enabled.length ? esc(enabled.join(", ")) : "none yet"}</b></div><div class="rl-card"><span>Policy updates applied</span><b>${(rl.updates_total ?? 0).toLocaleString()}</b></div><div class="rl-card"><span>Champion prior</span><b>simplex + temperature</b></div><div class="rl-card"><span>Learner</span><b>exp-gradient (Hedge), prior-shrunk</b></div>`;
  const rlBody = $("#rlTableBody");
  if (rlBody) rlBody.innerHTML = (rl.policies || []).length ? rl.policies.map((p) => `<tr><td>${esc(p.cadence)}</td><td>${esc(p.hz)}</td><td>${p.n}</td><td>${p.updates ?? 0}</td><td>${p.enabled ? `<span class="verdict-pill sup">LIVE</span>` : `<span class="verdict-pill no">STATIC</span>`}</td></tr>`).join("") : `<tr><td colspan="5" class="empty-row">Policy registry initialising…</td></tr>`;
  // cohort readiness (long-horizon live evidence pipeline)
  const cohorts = e.live?.cohorts || {};
  const cmeta = $("#cohortMeta"), cbody = $("#cohortBody");
  if (cbody) {
    const ckeys = HZ_ORDER.filter((h) => cohorts[h]);
    if (ckeys.length) {
      const nAwait = ckeys.filter((h) => cohorts[h].gate_status === "awaiting").length;
      const nObs = ckeys.filter((h) => cohorts[h].gate_status === "observing").length;
      const nElig = ckeys.filter((h) => cohorts[h].gate_status === "eligible").length;
      const nProm = ckeys.filter((h) => cohorts[h].gate_status === "promoted").length;
      if (cmeta) cmeta.textContent = `${nProm} promoted · ${nElig} eligible · ${nObs} observing · ${nAwait} awaiting outcomes`;
      cbody.innerHTML = ckeys.map((h) => {
        const c = cohorts[h]; const g = c.gate_status;
        const cls = (g === "promoted" || g === "eligible") ? "sup" : g === "observing" ? "ret" : g === "awaiting" ? "skip" : "no";
        const lbl = g === "promoted" ? "PROMOTED" : g === "eligible" ? "ELIGIBLE" : g === "observing" ? "OBSERVING" : g === "awaiting" ? "AWAITING" : "NO DATA";
        const eta = c.next_resolves_at ? fmtCountdown(c.next_resolves_at - Date.now()) : "—";
        const last = c.last_live_decision ? `${String(c.last_live_decision.decision || "").replace(/_/g, " ")} (n=${c.last_live_decision.n_eval})` : "—";
        return `<tr><td>${esc(state.hzMeta[h]?.label || h)} <span class="muted-small">${esc(c.cadence)}</span></td><td>${(c.resolved || 0).toLocaleString()}</td><td>${(c.pending || 0).toLocaleString()}</td><td>${(c.shadow_resolved || 0).toLocaleString()}${c.shadow_pending ? ` <span class="muted-small">+${c.shadow_pending} pend</span>` : ""}</td><td>${eta}</td><td>${esc(last)}</td><td><span class="verdict-pill ${cls}">${lbl}</span></td></tr>`;
      }).join("");
    } else {
      cbody.innerHTML = `<tr><td colspan="7" class="empty-row">Cohort readiness loads with the next evolution run.</td></tr>`;
    }
  }
  // live per-coin x horizon ledger
  const coinData = e.live?.per_coin || {};
  const ctab = $("#liveCoinTabs"), cgrid = $("#liveCoinGrid");
  if (ctab && cgrid) {
    const khz = HZ_ORDER.filter((h) => coinData[h] && Object.keys(coinData[h]).length);
    if (khz.length) {
      if (!khz.includes(state.liveCoinHz)) state.liveCoinHz = khz.includes("1m") ? "1m" : khz[0];
      const paintCoins = (hz) => {
        const rows = Object.entries(coinData[hz] || {}).sort((a, b) => b[1].balanced_accuracy - a[1].balanced_accuracy);
        cgrid.innerHTML = rows.map(([sym, s]) => {
          const coin = state.coins[sym] || { base: sym.replace("USDT", ""), name: sym };
          const pos = s.balanced_accuracy >= 0.5;
          const base = s.majority_baseline ?? Math.max(s.up_rate ?? 0.5, 1 - (s.up_rate ?? 0.5));
          return `<div class="live-coin-cell" title="${esc(coin.name)} · n=${s.n} · balanced ${(s.balanced_accuracy * 100).toFixed(2)}% · raw ${(s.accuracy * 100).toFixed(2)}% vs majority base ${(base * 100).toFixed(2)}% (${((s.accuracy - base) * 100 >= 0 ? "+" : "") + ((s.accuracy - base) * 100).toFixed(2)} pp) · UP rate ${(s.up_rate * 100).toFixed(1)}% · predicted-UP rate ${(s.pred_up_rate * 100).toFixed(1)}%"><div class="lcc-id"><span class="coin-avatar" style="width:22px;height:22px;font-size:9px;background:${avatarStyle(coin.base)}">${esc(coin.base.slice(0, 1))}</span>${esc(coin.base)}</div><div class="lcc-stats"><b class="${pos ? "pos" : "neg"}">bal ${(s.balanced_accuracy * 100).toFixed(1)}%</b><small>raw ${(s.accuracy * 100).toFixed(1)}% / base ${(base * 100).toFixed(1)}% · n=${s.n}</small></div></div>`;
        }).join("");
      };
      ctab.innerHTML = khz.map((h) => `<button data-lchz="${h}" class="${h === state.liveCoinHz ? "active" : ""}">${esc(h)}</button>`).join("");
      ctab.onclick = (ev) => { const b = ev.target.closest("button[data-lchz]"); if (!b) return; state.liveCoinHz = b.dataset.lchz; Array.from(ctab.children).forEach((x) => x.classList.toggle("active", x === b)); paintCoins(state.liveCoinHz); };
      paintCoins(state.liveCoinHz);
    } else {
      ctab.innerHTML = ""; cgrid.innerHTML = `<div class="empty-row">Per-coin live stats appear after forecasts resolve.</div>`;
    }
  }
  // shadow replay
  const rp = e.shadow_replay; const rsumm = rp?.summary || null;
  const rmetaEl = $("#replayMeta"); const rst = $("#replayStats"); const rtbody = $("#replayBody");
  if (rsumm) {
    const hzRows = HZ_ORDER.filter((h) => rsumm.per_hz?.[h]);
    const nAll = hzRows.reduce((s, h) => s + rsumm.per_hz[h].n, 0);
    const accAll = nAll ? hzRows.reduce((s, h) => s + rsumm.per_hz[h].accuracy * rsumm.per_hz[h].n, 0) / nAll : 0;
    const balAll = nAll ? hzRows.reduce((s, h) => s + rsumm.per_hz[h].balanced_accuracy * rsumm.per_hz[h].n, 0) / nAll : 0;
    const paper = rsumm.paper || {}; const pt = Object.values(paper).reduce((s, p) => s + (p.n_trades || 0), 0);
    const pnet = Object.values(paper).reduce((s, p) => s + (p.total_net_pct || 0), 0);
    const hours = ((rsumm.window_end - rsumm.window_start) / 3600000).toFixed(1);
    if (rmetaEl) rmetaEl.textContent = `run ${rp.run_id} · ${fmtUTC(rsumm.window_start, true)} → ${fmtUTC(rsumm.window_end, true)} · every ${rsumm.step_minutes} min · post-snapshot (not live)`;
    if (rst) rst.innerHTML = `<div class="replay-stat"><span>Resolved forecasts</span><b>${(rsumm.n_resolved || 0).toLocaleString()}</b><small>${hours} h window</small></div><div class="replay-stat"><span>Weighted raw accuracy</span><b>${pct(accAll, 2)}</b><small>across ${hzRows.length} horizons</small></div><div class="replay-stat"><span>Weighted balanced accuracy</span><b>${pct(balAll, 2)}</b><small>${pp(balAll - 0.5, 2)} vs coin flip</small></div><div class="replay-stat"><span>Paper trades · conf ≥ 0.60</span><b>${pt.toLocaleString()}</b><small>${Number(rsumm.cost_bps).toFixed(0)} bps round trip</small></div><div class="replay-stat"><span>Sum of horizon net %</span><b class="${pnet >= 0 ? "pos" : "neg"}">${fmtSignedPct(pnet, 2)}</b><small>paper only · not live</small></div>`;
    if (rtbody) rtbody.innerHTML = hzRows.map((hz) => {
      const m = rsumm.per_hz[hz]; const p = paper[hz] || {};
      return `<tr><td>${esc(state.hzMeta[hz]?.label || hz)}</td><td>${m.n.toLocaleString()}</td><td class="${m.accuracy >= m.majority_baseline ? "pos" : "neg"}">${pct(m.accuracy, 2)}</td><td>${pct(m.majority_baseline, 2)}</td><td class="${m.balanced_accuracy >= 0.5 ? "pos" : "neg"}">${pct(m.balanced_accuracy, 2)}</td><td class="${m.balanced_edge >= 0 ? "pos" : "neg"}">${pp(m.balanced_edge, 2)}</td><td>${p.n_trades ?? 0}</td><td>${p.win_rate != null ? pct(p.win_rate, 1) : "—"}</td><td class="${(p.total_net_pct || 0) >= 0 ? "pos" : "neg"}">${p.n_trades ? fmtSignedPct(p.total_net_pct, 2) : "—"}</td></tr>`;
    }).join("");
  } else {
    if (rmetaEl) rmetaEl.textContent = "awaiting first shadow replay";
    if (rst) rst.innerHTML = `<div class="empty-row">Shadow replay runs with the first evolution cycle (or every 12h).</div>`;
  }
  // evolution hypotheses
  const hyps = (e.research?.hypotheses || []).slice().reverse().slice(0, 18);
  const hbody = $("#evoHypBody"); const hmeta = $("#evoHypMeta");
  if (hmeta) hmeta.textContent = `${e.db?.tables?.research_runs ?? 0} autonomous runs stored · ${e.db?.tables?.hypotheses ?? 0} DB hypotheses`;
  if (hbody) hbody.innerHTML = hyps.length ? hyps.map((h) => {
    const v = h.verdict; const pill = v === "supported" ? `<span class="verdict-pill sup">SUPPORTED</span>` : v === "contrarian" ? `<span class="verdict-pill neg">CONTRARIAN</span>` : `<span class="verdict-pill no">NOT SUPPORTED</span>`;
    return `<tr><td class="dim">${esc((h.run_id || "").split("-")[1] || h.run_id || "—")}</td><td>${esc(h.id)}</td><td class="dim">${esc(EVO_FAMILY[h.family] || h.family)}</td><td class="wrap">${esc(h.hypothesis)}${h.scope ? `<br><span class="muted-small">${esc(h.scope)}</span>` : ""}</td><td>${h.n != null ? Number(h.n).toLocaleString() : "—"}</td><td>${esc(h.metric_label || "")}</td><td>${fmtSci(h.p_value)}</td><td>${fmtSci(h.q_value)}</td><td>${pill}</td></tr>`;
  }).join("") : `<tr><td colspan="9" class="empty-row">No evolution hypotheses recorded yet.</td></tr>`;
}

/* ----------------------------- models section ----------------------------- */
function modelOverall(id) { return state.models?.overall?.[id] || null; }
function renderModels() {
  const m = state.models; if (!m) return;
  const grid = $("#modelGrid"); if (!grid) return;
  const ens = modelOverall("AETHER");
  const cards = [];
  cards.push(`<div class="model-card featured" style="--mc:#e8eef8">
    <div class="mc-head"><span class="mc-id" style="color:#06131a;background:linear-gradient(135deg,#99f6e4,#7dd3fc);border:0">AETHER</span><span class="mc-family">Per-coin Bayesian stack</span></div>
    <h4>AETHER Deep Ensemble</h4>
    <p>A per-coin convex blend of the seven expert logits: simplex weights and temperature fit on validation only, with zero intercept and no regime-context extrapolation. It cannot invert the expert panel and stays a balanced-prior directional probability.</p>
    <div class="mc-stats"><div class="mc-stat"><span>OOS accuracy</span><b class="hl">${ens ? pct(ens.accuracy, 2) : "—"}</b></div><div class="mc-stat"><span>Log loss</span><b>${ens ? ens.log_loss.toFixed(4) : "—"}</b></div><div class="mc-stat"><span>Evaluated</span><b>${ens ? fmtCompact(ens.total_n) : "—"}</b></div></div>
  </div>`);
  for (const info of m.models) {
    const o = modelOverall(info.id);
    cards.push(`<div class="model-card" style="--mc:${info.color}">
      <div class="mc-head"><span class="mc-id">${esc(info.id)}</span><span class="mc-family">${esc(info.family)}</span></div>
      <h4>${esc(info.name)}</h4><p>${esc(info.description)}</p>
      <div class="mc-stats"><div class="mc-stat"><span>OOS accuracy</span><b class="hl">${o ? pct(o.accuracy, 2) : "—"}</b></div><div class="mc-stat"><span>Log loss</span><b>${o ? o.log_loss.toFixed(4) : "—"}</b></div><div class="mc-stat"><span>Best horizons</span><b>${o ? o.horizons_best : "—"}</b></div></div>
    </div>`);
  }
  grid.innerHTML = cards.join("");
  // toggles
  const ids = ["AETHER", ...m.models.map((x) => x.id)];
  const colorOf = (id) => id === "AETHER" ? "#f8fafc" : (m.models.find((x) => x.id === id)?.color || C.cyan);
  const tg = $("#modelToggles");
  if (tg) {
    tg.innerHTML = ids.map((id) => `<button class="m-toggle ${state.modelsActive.has(id) ? "active" : "inactive"}" data-model="${id}" style="--mc:${colorOf(id)}"><i></i>${id}</button>`).join("");
    tg.onclick = (e) => {
      const b = e.target.closest(".m-toggle"); if (!b) return; const id = b.dataset.model;
      if (state.modelsActive.has(id)) { if (state.modelsActive.size > 1) state.modelsActive.delete(id); } else state.modelsActive.add(id);
      $$(".m-toggle", tg).forEach((x) => { const on = state.modelsActive.has(x.dataset.model); x.classList.toggle("active", on); x.classList.toggle("inactive", !on); });
      drawModelChart();
    };
  }
  drawModelChart();
  // architecture experts
  const ag = $("#archExperts");
  if (ag) ag.innerHTML = m.models.filter((x) => x.id !== "AvgEnsemble").map((x) => `<div class="arch-mini" style="--mc:${x.color}"><span><i></i>${x.id}</span><span style="color:var(--muted);font-weight:400">${esc(x.family.split(" ")[0])}</span></div>`).join("");
  const ff = $("#featureFamilies");
  if (ff) ff.innerHTML = (m.feature_families || []).map((f) => `<div class="ff-card"><b>${esc(f.name)}</b><code>${esc(f.examples)}</code></div>`).join("");
}
function drawModelChart() {
  const m = state.models; const cv = $("#modelChart"); if (!m || !cv) return;
  const hzs = HZ_ORDER.filter((hz) => m.comparison?.[hz]);
  const colorOf = (id) => id === "AETHER" ? "#f8fafc" : (m.models.find((x) => x.id === id)?.color || C.cyan);
  const series = ["AETHER", ...state.modelsActive].filter((v, i, a) => a.indexOf(v) === i).filter((id) => id === "AETHER" || state.modelsActive.has(id)).map((id) => ({
    name: id, color: colorOf(id), width: id === "AETHER" ? 2.8 : 1.6,
    values: hzs.map((hz) => { const a = m.comparison[hz][id]?.accuracy; return a == null ? null : a * 100; }),
  }));
  drawModelLines(cv, hzs, series, ensureTip(cv));
}

/* ----------------------------- methodology ----------------------------- */
function renderMethodology() {
  const perf = state.perf, meta = state.meta;
  const sp = meta?.splits || {};
  $("#mSplit1s").textContent = sp["1s"] ? `train < ${sp["1s"].train_end} · val ${sp["1s"].train_end}→${sp["1s"].val_end} · test ≥ ${sp["1s"].val_end}` : "—";
  $("#mSplit1m").textContent = sp["1m"] ? `train < ${sp["1m"].train_end} · val ${sp["1m"].train_end}→${sp["1m"].val_end} · test ≥ ${sp["1m"].val_end}` : "—";
  const t = perf?.target;
  if (t) {
    const sh = perf.summary || {};
    $("#integrityHeadline").textContent = `90% target: ${t.achieved ? "achieved" : "not achieved"}. Raw accuracy must be read next to class drift.`;
    const bs = t.best_selective_cell, bh = t.best_full_coverage_horizon;
    $("#integrityText").textContent = `${t.statement} Weighted out-of-sample raw accuracy is ${pct(sh.weighted_accuracy, 2)} over ${Number(sh.oos_predictions || 0).toLocaleString()} forecasts, but the majority-class baseline is ${pct(sh.weighted_majority_baseline, 2)} and weighted balanced accuracy is ${pct(sh.weighted_balanced_accuracy, 2)}. ${bh ? `Best raw horizon (${bh.hz}) reaches ${pct(bh.accuracy, 2)} against a ${pct(bh.majority_baseline, 2)} majority baseline, with balanced accuracy ${pct(bh.balanced_accuracy, 2)}.` : ""} ${bs ? `Best selective balanced-skill cell (${bs.symbol.replace("USDT", "")} ${bs.hz}, confidence ≥ ${bs.threshold}) shows ${pct(bs.accuracy, 2)} raw / ${pct(bs.balanced_accuracy, 2)} balanced at ${pct(bs.coverage, 1)} coverage (n=${bs.n.toLocaleString()}).` : ""} The lab uses balanced accuracy and majority-baseline comparisons for statistical verdicts.`;
  }
}

/* ----------------------------- chart redraw ----------------------------- */
function redrawAllCharts() {
  if (!state.chartsReady) return;
  try { drawPriceChart(); } catch (e) {}
  if (state.perf) {
    drawHorizonBars($("#horizonChart"), HZ_ORDER.filter((h) => state.perf.horizons[h]).map((hz) => ({ hz, accuracy: state.perf.horizons[hz].balanced_accuracy })));
    drawCalibChart(); drawEquity();
    if (state.selectedCell) { const c = state.perf.per_coin?.[state.selectedCell.sym]?.[state.selectedCell.hz]; if (c) drawMiniHistogram($("#cellHistChart"), c.reliability, c.balanced_edge >= 0 ? C.cyan : C.rose); }
  }
  if (state.models) drawModelChart();
}

/* ----------------------------- console init ----------------------------- */
async function initConsole() {
  state.selectedSymbol = "BTCUSDT";
  const c = state.coins["BTCUSDT"] || state.universe[0];
  if (c) {
    state.selectedSymbol = c.symbol;
    $("#selName").textContent = c.name; $("#selTicker").textContent = `${c.base} / USDT`;
    const av = $("#selAvatar"), sav = $("#sdAvatar"); av.textContent = c.base.slice(0, 1); av.style.background = avatarStyle(c.base); sav.textContent = c.base.slice(0, 1); sav.style.background = avatarStyle(c.base);
  }
  state.selectedHz = "15s";
  $$("#horizonBoard .hz-tile").forEach((t) => t.classList.toggle("active", t.dataset.hz === "15s"));
  // chart timeframe tabs
  const tabs = $("#tfTabs");
  tabs?.addEventListener("click", async (e) => {
    const b = e.target.closest("button[data-tf]"); if (!b) return;
    state.chartTf = b.dataset.tf; $$("#tfTabs button").forEach((x) => x.classList.toggle("active", x === b));
    await loadChartTf(state.chartTf);
  });
  $("#resetLocal")?.addEventListener("click", () => {
    state.tracker = { stats: {}, recent: [] }; state.pendingLocal = state.pendingLocal.filter((p) => p.symbol !== state.selectedSymbol || p.cadence !== "1s"); saveTracker(); renderLocalLedger(); renderRecentFeed(); updateSessionStat(); renderSignalDetail(); showToast("Local session tracker reset");
  });
  renderLocalLedger(); renderRecentFeed(); updateSessionStat(); renderSignalDetail();
  state.chartsReady = true;
  connectWS(); connectDepth(state.selectedSymbol);
  await loadSymbolData(state.selectedSymbol);
  renderStatic();
  updateAllTiles();
}

init().catch((e) => { console.error("AETHER init failed", e); });
