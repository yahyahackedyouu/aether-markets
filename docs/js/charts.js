/* AETHER — lightweight dependency-free canvas charting (crisp on HiDPI). */
const C = {
  cyan: "#5eead4", blue: "#60a5fa", violet: "#a78bfa", rose: "#fb7185",
  green: "#34d399", amber: "#fbbf24", muted: "#7b8aa3", faint: "#4b5a72",
  grid: "rgba(148,163,184,0.10)", text: "#aab7cc", strong: "#e8eef8",
};
const FONT = '"JetBrains Mono", Consolas, monospace';

function fitCanvas(canvas) {
  const parent = canvas.parentElement;
  const rect = parent.getBoundingClientRect();
  const w = Math.max(120, Math.round(rect.width));
  const h = Math.max(90, Math.round(rect.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  canvas.style.width = w + "px"; canvas.style.height = h + "px";
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function rr(ctx, x, y, w, h, r) {
  const rad = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y); ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad); ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad); ctx.closePath();
}

function niceRange(min, max, pad = 0.08) {
  if (!isFinite(min) || !isFinite(max)) return { min: 0, max: 1 };
  if (min === max) { min -= 1; max += 1; }
  const d = max - min;
  return { min: min - d * pad, max: max + d * pad };
}

function tooltipShow(el, x, y, html, boundsW, boundsH) {
  if (!el) return;
  el.innerHTML = html; el.style.display = "block";
  const tw = el.offsetWidth, th = el.offsetHeight;
  let px = x + 14, py = y - th - 10;
  if (px + tw > boundsW - 6) px = x - tw - 14;
  if (px < 6) px = 6;
  if (py < 4) py = y + 16;
  if (py + th > boundsH - 4) py = boundsH - th - 4;
  el.style.left = px + "px"; el.style.top = py + "px";
}
function tooltipHide(el) { if (el) el.style.display = "none"; }

function hoverXY(canvas, evt) {
  const r = canvas.getBoundingClientRect();
  return { x: evt.clientX - r.left, y: evt.clientY - r.top };
}

/* ---------------- Candlestick + volume + EMA ---------------- */
function fmtNum(v) {
  if (v == null || !isFinite(v)) return "—";
  if (Math.abs(v) >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (Math.abs(v) >= 10) return v.toFixed(2);
  if (Math.abs(v) >= 1) return v.toFixed(3);
  if (Math.abs(v) >= 0.01) return v.toFixed(4);
  return v.toFixed(6);
}
function fmtCompact(v) {
  if (v == null || !isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1e12) return (v / 1e12).toFixed(2) + "T";
  if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return v.toFixed(2);
}
function fmtTime(ms, tf) {
  const d = new Date(ms);
  if (tf === "1s") return d.toISOString().slice(11, 19);
  if (tf === "1m" || tf === "5m" || tf === "15m") return d.toISOString().slice(5, 16).replace("T", " ");
  return d.toISOString().slice(5, 13).replace("T", " ");
}

export function drawCandles(canvas, bars, opts = {}) {
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  const tf = opts.tf || "1m";
  if (!bars || bars.length < 2) {
    ctx.fillStyle = C.muted; ctx.font = `500 11px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText("Waiting for candles…", w / 2, h / 2);
    canvas._meta = null; return;
  }
  bars = bars.slice(-opts.maxBars || -240);
  const pad = { l: 6, r: 78, t: 10, b: 20 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const volH = Math.max(26, ph * 0.17);
  const priceH = ph - volH - 8;
  // EMA20
  const ema = []; let k = 2 / 21, prev = null;
  for (const b of bars) { prev = prev == null ? b.c : b.c * k + prev * (1 - k); ema.push(prev); }
  let lo = Infinity, hi = -Infinity, vmax = 0;
  for (let i = 0; i < bars.length; i++) {
    lo = Math.min(lo, bars[i].l, ema[i]); hi = Math.max(hi, bars[i].h, ema[i]);
    vmax = Math.max(vmax, bars[i].v || 0);
  }
  const rng = niceRange(lo, hi, 0.07); lo = rng.min; hi = rng.max;
  const xOf = (i) => pad.l + (i + 0.5) * (pw / bars.length);
  const yOf = (p) => pad.t + priceH - ((p - lo) / (hi - lo)) * priceH;
  // grid + y labels
  ctx.font = `500 9.5px ${FONT}`; ctx.textBaseline = "middle";
  const gridN = 5;
  for (let g = 0; g <= gridN; g++) {
    const y = pad.t + (priceH * g) / gridN;
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, Math.round(y) + 0.5); ctx.lineTo(pad.l + pw, Math.round(y) + 0.5); ctx.stroke();
    const price = hi - ((hi - lo) * g) / gridN;
    ctx.fillStyle = C.muted; ctx.textAlign = "left";
    ctx.fillText(fmtNum(price), pad.l + pw + 7, y);
  }
  // volume
  const volTop = pad.t + priceH + 8;
  for (let i = 0; i < bars.length; i++) {
    const b = bars[i]; const bw = Math.max(1.2, (pw / bars.length) * 0.62);
    const vh = vmax > 0 ? ((b.v || 0) / vmax) * volH : 0;
    const up = b.c >= b.o;
    ctx.fillStyle = up ? "rgba(52,211,153,0.30)" : "rgba(251,113,133,0.30)";
    ctx.fillRect(xOf(i) - bw / 2, volTop + volH - vh, bw, vh);
  }
  // candles
  const bw = Math.max(1.6, Math.min(11, (pw / bars.length) * 0.64));
  for (let i = 0; i < bars.length; i++) {
    const b = bars[i]; const x = xOf(i); const up = b.c >= b.o;
    const col = up ? C.green : C.rose;
    ctx.strokeStyle = col; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, yOf(b.h)); ctx.lineTo(Math.round(x) + 0.5, yOf(b.l)); ctx.stroke();
    const yo = yOf(b.o), yc = yOf(b.c);
    const top = Math.min(yo, yc), bh = Math.max(1.2, Math.abs(yc - yo));
    ctx.fillStyle = up ? "rgba(52,211,153,0.88)" : "rgba(251,113,133,0.88)";
    ctx.fillRect(x - bw / 2, top, bw, bh);
  }
  // EMA line
  ctx.beginPath(); ctx.strokeStyle = C.amber; ctx.lineWidth = 1.25;
  for (let i = 0; i < bars.length; i++) { const x = xOf(i), y = yOf(ema[i]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
  ctx.stroke();
  // last price line + tag
  const last = bars[bars.length - 1]; const lp = yOf(last.c);
  ctx.setLineDash([3, 3]); ctx.strokeStyle = last.c >= last.o ? "rgba(52,211,153,0.65)" : "rgba(251,113,133,0.65)";
  ctx.beginPath(); ctx.moveTo(pad.l, lp); ctx.lineTo(pad.l + pw, lp); ctx.stroke(); ctx.setLineDash([]);
  const tag = fmtNum(last.c);
  ctx.font = `600 9.5px ${FONT}`; const tw = ctx.measureText(tag).width + 10;
  const boxW = Math.min(tw + 4, pad.r - 6);
  ctx.fillStyle = last.c >= last.o ? "#0f766e" : "#9f1239"; rr(ctx, pad.l + pw + 4, lp - 8, boxW, 16, 4); ctx.fill();
  ctx.fillStyle = "#fff"; ctx.textAlign = "left"; ctx.fillText(tag, pad.l + pw + 8, lp + 0.5);
  // x labels
  ctx.fillStyle = C.muted; ctx.font = `500 9px ${FONT}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
  const nLab = Math.min(5, bars.length);
  for (let j = 0; j < nLab; j++) {
    const idx = Math.round((j / (nLab - 1 || 1)) * (bars.length - 1));
    const tx = clipNum(xOf(idx), pad.l + 34, pad.l + pw - 34);
    ctx.fillText(fmtTime(bars[idx].t, tf), tx, h - 3);
  }
  canvas._meta = { type: "candle", bars, n: bars.length, pad, pw, ph, priceH, volH, volTop, xOf, yOf, w, h, ema };
  attachCandleHover(canvas, opts.tooltipEl);
}
const clipNum = (v, a, b) => Math.max(a, Math.min(b, v));
function attachCandleHover(canvas, tip) {
  if (canvas._hoverBound) { canvas._tipEl = tip; return; }
  canvas._hoverBound = true; canvas._tipEl = tip;
  canvas.addEventListener("mousemove", (evt) => {
    const m = canvas._meta; const el = canvas._tipEl;
    if (!m || m.type !== "candle" || !el) return;
    const { x, y } = hoverXY(canvas, evt);
    if (x < m.pad.l || x > m.pad.l + m.pw || y > m.h) { tooltipHide(el); return; }
    const idx = clipNum(Math.floor((x - m.pad.l) / (m.pw / m.n)), 0, m.n - 1);
    const b = m.bars[idx]; const d = new Date(b.t);
    const chg = b.o ? ((b.c / b.o - 1) * 100) : 0;
    tooltipShow(el, x, y,
      `<b>${d.toISOString().slice(11, 19)} UTC</b><br>O ${fmtNum(b.o)} · H ${fmtNum(b.h)}<br>L ${fmtNum(b.l)} · C ${fmtNum(b.c)}<br>Vol ${fmtCompact(b.v)} · <span style="color:${chg >= 0 ? C.green : C.rose}">${chg >= 0 ? "+" : ""}${chg.toFixed(3)}%</span>`,
      m.w, m.h);
  });
  canvas.addEventListener("mouseleave", () => tooltipHide(canvas._tipEl));
}

/* ---------------- Generic line chart ---------------- */
export function drawLineChart(canvas, cfg) {
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  const series = (cfg.series || []).filter((s) => s && s.values && s.values.length);
  if (!series.length) {
    ctx.fillStyle = C.muted; ctx.font = `500 11px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText(cfg.emptyText || "No data yet", w / 2, h / 2); canvas._meta = null; return;
  }
  const labels = cfg.labels || series[0].values.map((_, i) => String(i));
  const L = cfg.padLeft ?? 48, R = 14, T = 14, B = 26;
  const pw = w - L - R, ph = h - T - B;
  let lo = Infinity, hi = -Infinity;
  for (const s of series) for (const v of s.values) if (v != null && isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  if (cfg.yMin != null) lo = cfg.yMin; if (cfg.yMax != null) hi = cfg.yMax;
  const rng = niceRange(lo, hi, cfg.pad ?? 0.1); lo = rng.min; hi = rng.max;
  const n = labels.length;
  const xOf = (i) => L + (n <= 1 ? pw / 2 : (i / (n - 1)) * pw);
  const yOf = (v) => T + ph - ((v - lo) / (hi - lo)) * ph;
  ctx.font = `500 9.5px ${FONT}`; ctx.textBaseline = "middle";
  const ticks = cfg.yTicks || 5;
  for (let g = 0; g <= ticks; g++) {
    const y = T + (ph * g) / ticks;
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, Math.round(y) + 0.5); ctx.lineTo(L + pw, Math.round(y) + 0.5); ctx.stroke();
    const val = hi - ((hi - lo) * g) / ticks;
    ctx.fillStyle = C.muted; ctx.textAlign = "right";
    ctx.fillText(cfg.yFormat ? cfg.yFormat(val) : val.toFixed(2), L - 7, y);
  }
  if (cfg.zeroLine != null && cfg.zeroLine >= lo && cfg.zeroLine <= hi) {
    const y = yOf(cfg.zeroLine);
    ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(148,163,184,0.5)"; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke(); ctx.setLineDash([]);
  }
  if (cfg.baseline != null && cfg.baseline >= lo && cfg.baseline <= hi) {
    const y = yOf(cfg.baseline);
    ctx.setLineDash([5, 4]); ctx.strokeStyle = "rgba(251,191,36,0.55)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke(); ctx.setLineDash([]);
  }
  // x labels
  ctx.fillStyle = C.muted; ctx.font = `500 9px ${FONT}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
  const xTicks = Math.min(cfg.xTicks || 6, n);
  for (let j = 0; j < xTicks; j++) {
    const i = Math.round((j / (xTicks - 1 || 1)) * (n - 1));
    ctx.fillText(String(labels[i]), clipNum(xOf(i), L + 18, L + pw - 18), h - 4);
  }
  for (const s of series) {
    const vals = s.values;
    if (s.fill) {
      const grad = ctx.createLinearGradient(0, T, 0, T + ph);
      grad.addColorStop(0, s.fillTop || "rgba(94,234,212,0.22)"); grad.addColorStop(1, "rgba(94,234,212,0)");
      ctx.beginPath(); let started = false, firstX = null, lastX = null;
      for (let i = 0; i < n; i++) {
        const v = vals[i]; if (v == null || !isFinite(v)) continue;
        const x = xOf(i), y = yOf(v);
        if (!started) { ctx.moveTo(x, y); started = true; firstX = x; } else ctx.lineTo(x, y);
        lastX = x;
      }
      if (started) { ctx.lineTo(lastX, T + ph); ctx.lineTo(firstX, T + ph); ctx.closePath(); ctx.fillStyle = grad; ctx.fill(); }
    }
    ctx.beginPath(); ctx.strokeStyle = s.color || C.cyan; ctx.lineWidth = s.width || 2;
    if (s.dash) ctx.setLineDash(s.dash);
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = vals[i]; if (v == null || !isFinite(v)) continue;
      const x = xOf(i), y = yOf(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke(); ctx.setLineDash([]);
    if (s.dots) for (let i = 0; i < n; i++) {
      const v = vals[i]; if (v == null || !isFinite(v)) continue;
      ctx.beginPath(); ctx.arc(xOf(i), yOf(v), s.dotR || 3.2, 0, Math.PI * 2); ctx.fillStyle = s.color || C.cyan; ctx.fill();
    }
  }
  canvas._meta = { type: "line", labels, series, L, R, T, B, pw, ph, xOf, yOf, n, w, h, yFormat: cfg.yFormat };
  attachLineHover(canvas, cfg.tooltipEl, cfg.tooltipFormatter);
}
function attachLineHover(canvas, tip, formatter) {
  if (canvas._lineBound) { canvas._tipEl = tip; canvas._formatter = formatter; return; }
  canvas._lineBound = true; canvas._tipEl = tip; canvas._formatter = formatter;
  canvas.addEventListener("mousemove", (evt) => {
    const m = canvas._meta; const el = canvas._tipEl;
    if (!m || m.type !== "line" || !el) return;
    const { x, y } = hoverXY(canvas, evt);
    if (x < m.L - 4 || x > m.L + m.pw + 4) { tooltipHide(el); return; }
    const idx = clipNum(Math.round(((x - m.L) / m.pw) * (m.n - 1)), 0, m.n - 1);
    if (canvas._formatter) {
      tooltipShow(el, x, y, canvas._formatter(idx, m), m.w, m.h);
    } else {
      let html = `<b>${m.labels[idx]}</b>`;
      for (const s of m.series) {
        const v = s.values[idx];
        html += `<br><span style="color:${s.color || C.cyan}">●</span> ${s.name || ""}: <b>${v == null || !isFinite(v) ? "—" : (m.yFormat ? m.yFormat(v) : Number(v).toFixed(3))}</b>`;
      }
      tooltipShow(el, x, y, html, m.w, m.h);
    }
  });
  canvas.addEventListener("mouseleave", () => tooltipHide(canvas._tipEl));
}

/* ---------------- Horizon horizontal accuracy bars ---------------- */
export function drawHorizonBars(canvas, rows) {
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  if (!rows || !rows.length) return;
  const L = 54, R = 48, T = 10, B = 22;
  const pw = w - L - R, ph = h - T - B;
  const xMin = 47.5, xMax = 91.5;
  const xOf = (v) => L + ((v - xMin) / (xMax - xMin)) * pw;
  const rowH = ph / rows.length;
  // grid
  ctx.font = `500 9px ${FONT}`; ctx.textBaseline = "middle";
  for (let v = 50; v <= 90; v += 5) {
    const x = xOf(v);
    ctx.strokeStyle = v === 50 ? "rgba(148,163,184,0.36)" : C.grid;
    if (v === 90) { ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(251,191,36,0.6)"; }
    ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, T + ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = v === 90 ? C.amber : C.muted; ctx.textAlign = "center";
    ctx.fillText(v + "%", x, T + ph + 12);
  }
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]; const y = T + i * rowH + rowH / 2;
    ctx.fillStyle = C.text; ctx.font = `500 9.5px ${FONT}`; ctx.textAlign = "right";
    ctx.fillText(r.hz, L - 9, y);
    const x0 = xOf(50), x1 = xOf(Math.max(r.accuracy * 100, 50.05));
    const bh = Math.max(5, Math.min(11, rowH * 0.5));
    ctx.fillStyle = "rgba(148,163,184,0.13)"; rr(ctx, x0, y - bh / 2, xOf(90) - x0, bh, 3); ctx.fill();
    const grad = ctx.createLinearGradient(x0, 0, Math.max(x1, x0 + 5), 0);
    const tone = r.accuracy >= 0.52 ? [C.cyan, C.blue] : r.accuracy >= 0.5 ? ["#38bdf8", "#818cf8"] : [C.rose, "#e879f9"];
    grad.addColorStop(0, tone[0]); grad.addColorStop(1, tone[1]);
    ctx.fillStyle = grad; rr(ctx, x0, y - bh / 2, Math.max(2, x1 - x0), bh, 3); ctx.fill();
    ctx.fillStyle = C.strong; ctx.font = `600 9.5px ${FONT}`; ctx.textAlign = "left";
    ctx.fillText((r.accuracy * 100).toFixed(2) + "%", Math.min(x1 + 5, w - R + 14), y);
  }
  canvas._meta = { type: "bars", rows, L, R, T, B, pw, ph, xOf, xMin, xMax, w, h };
}

/* ---------------- Calibration reliability ---------------- */
export function drawCalibration(canvas, bins, ece, opts = {}) {
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  if (!bins || !bins.length) {
    ctx.fillStyle = C.muted; ctx.font = `500 11px ${FONT}`; ctx.textAlign = "center"; ctx.fillText("No calibration data", w / 2, h / 2); return;
  }
  const square = opts.square || false;
  const L = 46, R = 16, T = 14, B = 30;
  let pw = w - L - R, ph = h - T - B;
  if (square) { const s = Math.min(pw, ph); pw = s; ph = s; }
  const xOf = (v) => L + v * pw, yOf = (v) => T + ph - v * ph;
  ctx.font = `500 9px ${FONT}`; ctx.textBaseline = "middle";
  for (let g = 0; g <= 5; g++) {
    const f = g / 5, x = xOf(f), y = yOf(f);
    ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(L, Math.round(y) + 0.5); ctx.lineTo(L + pw, Math.round(y) + 0.5); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, T); ctx.lineTo(Math.round(x) + 0.5, T + ph); ctx.stroke();
    ctx.fillStyle = C.muted; ctx.textAlign = "right"; ctx.fillText((f * 100).toFixed(0) + "%", L - 7, y);
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText((f * 100).toFixed(0) + "%", x, T + ph + 7); ctx.textBaseline = "middle";
  }
  // diagonal
  ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(148,163,184,0.45)"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(xOf(0), yOf(0)); ctx.lineTo(xOf(1), yOf(1)); ctx.stroke(); ctx.setLineDash([]);
  // histogram of bin counts at bottom (subtle)
  const maxN = Math.max(...bins.map((b) => b.n || 0), 1);
  for (const b of bins) {
    if (!b.n) continue;
    const cx = (b.lo + b.hi) / 2; const bw = (b.hi - b.lo) * pw * 0.68;
    const bh = (b.n / maxN) * ph * 0.16;
    ctx.fillStyle = "rgba(96,165,250,0.15)";
    ctx.fillRect(xOf(cx) - bw / 2, T + ph - bh, bw, bh);
  }
  const pts = bins.filter((b) => b.n > 0 && b.p != null && b.acc != null);
  if (pts.length) {
    ctx.beginPath(); ctx.strokeStyle = C.cyan; ctx.lineWidth = 2;
    pts.forEach((b, i) => { const x = xOf(b.p), y = yOf(b.acc); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.stroke();
    for (const b of pts) {
      const x = xOf(b.p), y = yOf(b.acc), err = Math.abs(b.acc - b.p);
      ctx.beginPath(); ctx.arc(x, y, 3.6 + Math.min(2.4, Math.log10(b.n + 1) * 0.6), 0, Math.PI * 2);
      ctx.fillStyle = err > 0.06 ? C.amber : C.cyan; ctx.fill();
      ctx.strokeStyle = "#07101d"; ctx.lineWidth = 1.5; ctx.stroke();
    }
  }
  if (ece != null) {
    ctx.font = `600 9.5px ${FONT}`; ctx.textAlign = "left"; ctx.fillStyle = C.strong;
    ctx.fillText(`ECE ${(ece * 100).toFixed(2)}%`, L + 6, T + 10);
  }
  canvas._meta = { type: "calib", bins, L, R, T, B, pw, ph, xOf, yOf, w, h, square };
  attachCalibHover(canvas, opts.tooltipEl);
}
function attachCalibHover(canvas, tip) {
  if (canvas._calibBound) { canvas._tipEl = tip; return; }
  canvas._calibBound = true; canvas._tipEl = tip;
  canvas.addEventListener("mousemove", (evt) => {
    const m = canvas._meta; const el = canvas._tipEl;
    if (!m || m.type !== "calib" || !el) return;
    const { x, y } = hoverXY(canvas, evt);
    if (x < m.L || x > m.L + m.pw || y < m.T || y > m.T + m.ph) { tooltipHide(el); return; }
    const p = clipNum((x - m.L) / m.pw, 0, 1);
    const pts = m.bins.filter((b) => b.n > 0 && b.p != null);
    if (!pts.length) return;
    const b = pts.reduce((a, c) => Math.abs(c.p - p) < Math.abs(a.p - p) ? c : a, pts[0]);
    tooltipShow(el, x, y, `<b>Confidence ${(b.lo * 100).toFixed(0)}–${(b.hi * 100).toFixed(0)}%</b><br>Predicted mean ${(b.p * 100).toFixed(2)}%<br>Observed ${(b.acc * 100).toFixed(2)}%<br>Observations ${b.n.toLocaleString()}`, m.w, m.h);
  });
  canvas.addEventListener("mouseleave", () => tooltipHide(canvas._tipEl));
}

/* ---------------- Multi-line model comparison ---------------- */
export function drawModelLines(canvas, labels, series, tooltipEl) {
  drawLineChart(canvas, {
    labels, series, yFormat: (v) => v.toFixed(1) + "%", yMin: 49.0, yMax: null,
    padLeft: 46, pad: 0.06, xTicks: 17, tooltipEl,
    tooltipFormatter: (idx, m) => {
      const rows = m.series.map((s) => `<br><span style="color:${s.color}">●</span> ${s.name}: <b>${s.values[idx] == null ? "—" : s.values[idx].toFixed(2) + "%"}</b>`).join("");
      return `<b>${m.labels[idx]}</b>${rows}`;
    },
  });
}

export function drawMiniHistogram(canvas, bins, color = C.cyan) {
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  const data = (bins || []).filter((b) => b && b.n > 0 && b.p != null);
  if (!data.length) {
    ctx.fillStyle = C.muted; ctx.font = `500 10px ${FONT}`; ctx.textAlign = "center"; ctx.fillText("No bin data", w / 2, h / 2); canvas._meta = null; return;
  }
  const L = 42, R = 10, T = 12, B = 22, pw = w - L - R, ph = h - T - B;
  const xOf = (v) => L + v * pw, yOf = (v) => T + ph - v * ph;
  ctx.font = `500 9px ${FONT}`;
  for (let g = 0; g <= 4; g++) {
    const f = g / 4, y = yOf(f);
    ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke();
    ctx.fillStyle = C.muted; ctx.textAlign = "right"; ctx.fillText((f * 100).toFixed(0) + "%", L - 6, y + 3);
  }
  ctx.setLineDash([3, 3]); ctx.strokeStyle = "rgba(148,163,184,0.45)"; ctx.beginPath(); ctx.moveTo(xOf(0), yOf(0)); ctx.lineTo(xOf(1), yOf(1)); ctx.stroke(); ctx.setLineDash([]);
  ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2;
  data.forEach((b, i) => { const x = xOf(b.p), y = yOf(b.acc); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }); ctx.stroke();
  data.forEach((b) => { ctx.beginPath(); ctx.arc(xOf(b.p), yOf(b.acc), 3.2, 0, Math.PI * 2); ctx.fillStyle = Math.abs(b.acc - b.p) > 0.05 ? C.amber : color; ctx.fill(); });
  ctx.fillStyle = C.muted; ctx.textAlign = "center"; ctx.fillText("Predicted P(UP) →", L + pw / 2, h - 5);
  ctx.save(); ctx.translate(11, T + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("Observed", 0, 0); ctx.restore();
}

export { C as CHART_COLORS, fmtNum, fmtCompact };
