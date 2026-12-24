/* AETHER Live Field Engine — browser inference.
 * Compact causal features + Core-Linear (CLM), Quantum-inspired Amplitude
 * Interference (QAI, strictly classical simulation), and Deep MLP (24-12).
 * Mirrors engine/features.py & engine/models.py. No lookahead: only closed bars.
 */
const EPS = 1e-12;
const CORE_MOM = { "1s": [5, 30], "1m": [5, 60], "1h": [6, 24] };
const CORE_VOL = { "1s": [5, 60], "1m": [5, 60], "1h": [6, 24] };
const CADENCE_MS = { "1s": 1000, "1m": 60000, "1h": 3600000 };

const clip = (x, a, b) => (x < a ? a : x > b ? b : x);
const mean = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s / a.length; };
function std(a) {
  if (a.length < 2) return 0;
  const m = mean(a);
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - m; s += d * d; }
  return Math.sqrt(s / (a.length - 1));
}
function ewmRecursive(arr, alpha) {
  const out = new Array(arr.length);
  out[0] = arr[0];
  for (let i = 1; i < arr.length; i++) out[i] = (1 - alpha) * out[i - 1] + alpha * arr[i];
  return out;
}
const sigmoid = (x) => 1 / (1 + Math.exp(-clip(x, -35, 35)));

export function computeCoreFeatures(cadence, bars, fngC = 0) {
  const n = bars.length;
  if (n < 65) throw new Error("insufficient bars for field features");
  const i = n - 1;
  const c = bars.map((b) => b.c), o = bars.map((b) => b.o), h = bars.map((b) => b.h), l = bars.map((b) => b.l);
  const v = bars.map((b) => Math.max(0, b.v)), qv = bars.map((b) => Math.max(0, b.qv)), tb = bars.map((b) => Math.max(0, b.tb));
  const logc = c.map((x) => Math.log(Math.max(x, EPS)));
  const r1 = new Array(n).fill(0);
  for (let k = 1; k < n; k++) r1[k] = logc[k] - logc[k - 1];
  const sl = (a, len, off = 0) => a.slice(i - len + 1 - off, i + 1 - off);
  const std60 = std(sl(r1, 60));
  const sigma60 = std60; // live warmup is always > 60 bars; pandas rolling sigma1 == rolling std(60)
  const sigma = sigma60 + EPS;
  const [m0, m2] = CORE_MOM[cadence];
  const [v0, v2] = CORE_VOL[cadence];
  const retW = (w) => logc[i] - logc[i - w];
  const mom = (w) => clip(retW(w) / (sigma * Math.sqrt(w) + EPS), -5, 5);
  const volW = (w) => std(sl(r1, w));
  // RSI 14 (Wilder smoothing, adjust=False semantics)
  const delta = new Array(n).fill(0);
  for (let k = 1; k < n; k++) delta[k] = c[k] - c[k - 1];
  const gains = delta.map((d) => Math.max(d, 0)), losses = delta.map((d) => Math.max(-d, 0));
  const ag = ewmRecursive(gains, 1 / 14), al = ewmRecursive(losses, 1 / 14);
  const rsi = clip((ag[i] - al[i]) / (ag[i] + al[i] + EPS), -1, 1);
  const volRatio = clip(volW(v0) / (volW(v2) + EPS), 0, 10);
  const sum = (a, len) => { let s = 0; for (let k = i - len + 1; k <= i; k++) s += a[k]; return s; };
  const sumV5 = sum(v, 5), sumV20 = sum(v, 20);
  const sumTB5 = sum(tb, 5), sumTB20 = sum(tb, 20);
  const takerImb1 = clip((2 * tb[i] - v[i]) / (v[i] + EPS), -1, 1);
  const takerImb5 = clip((2 * sumTB5 - sumV5) / (sumV5 + EPS), -1, 1);
  const takerImb20 = clip((2 * sumTB20 - sumV20) / (sumV20 + EPS), -1, 1);
  const obv20 = clip((2 * sumTB20 - sumV20) / (sumV20 + EPS), -1, 1);
  const sumQV20 = sum(qv, 20);
  const vwap20 = sumQV20 / (sumV20 + EPS);
  const vwapDev20 = clip((c[i] / (vwap20 + EPS) - 1) / (sigma * Math.sqrt(20) + EPS), -5, 5);
  const absR60 = sl(r1, 60).reduce((s, x) => s + Math.abs(x), 0);
  const eff60 = clip(Math.abs(retW(60)) / (absR60 + EPS), 0, 1);
  const rw60 = sl(r1, 60);
  const rw60prev = [];
  for (let k = i - 59; k <= i; k++) rw60prev.push(r1[k] + r1[k - 1]);
  const hurst60 = clip(0.5 * Math.log2((std(rw60prev) ** 2 + EPS) / (std(rw60) ** 2 + EPS)), 0, 1);
  const ups = rw60.filter((x) => x > 0).length / 60;
  const pp = clip(ups, 1e-6, 1 - 1e-6);
  const entropy60 = clip(-(pp * Math.log2(pp) + (1 - pp) * Math.log2(1 - pp)), 0, 1);
  const lc60 = sl(logc, 60);
  const ouZ60 = clip((logc[i] - mean(lc60)) / (std(lc60) + EPS), -5, 5);
  // rolling Pearson corr(r1[t], r1[t-1]) over 60 pairs
  const xs = rw60, ys = [];
  for (let k = i - 59; k <= i; k++) ys.push(r1[k - 1]);
  const mx = mean(xs), my = mean(ys);
  let cov = 0, vx = 0, vy = 0;
  for (let k = 0; k < 60; k++) { cov += xs[k] * ys[k]; vx += xs[k] * xs[k]; vy += ys[k] * ys[k]; }
  cov = cov / 60 - mx * my; vx = vx / 60 - mx * mx; vy = vy / 60 - my * my;
  const autocorr1 = clip(cov / (Math.sqrt(Math.max(vx, 0) * Math.max(vy, 0)) + EPS), -1, 1);
  const rng = h[i] - l[i];
  const clv = clip((((c[i] - l[i]) - (h[i] - c[i])) / (rng + EPS)), -1, 1);
  const ts = new Date(Number(bars[i].t) + CADENCE_MS[cadence]);
  const hourFrac = ts.getUTCHours() + ts.getUTCMinutes() / 60;
  const angle = (2 * Math.PI * hourFrac) / 24;
  const f = {
    ret_1: r1[i],
    ["mom_" + m0]: mom(m0), ["mom_" + m2]: mom(m2),
    rsi_14: rsi, vol_ratio: volRatio,
    taker_imb_1: takerImb1, taker_imb_5: takerImb5, taker_imb_20: takerImb20,
    obv_20: obv20, vwap_dev_20: vwapDev20, eff_60: eff60, hurst_60: hurst60,
    entropy_60: entropy60, ou_z_60: ouZ60, autocorr1_60: autocorr1, clv,
    hour_sin: Math.sin(angle), hour_cos: Math.cos(angle), fng_c: clip(fngC, -1, 1),
  };
  return f;
}

function standardize(vec, mean_, scale_) {
  const out = new Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = (vec[i] - mean_[i]) / scale_[i];
  return out;
}
function linearLogit(model, x) {
  const z = standardize(x, model.mean, model.scale);
  let s = model.intercept;
  for (let i = 0; i < z.length; i++) s += z[i] * model.coef[i];
  return s;
}
function qaiLogit(model, x) {
  const z = standardize(x, model.mean, model.scale);
  const K = model.paths, d = z.length;
  let re = 0, im = 0, ampSum = 0;
  for (let k = 0; k < K; k++) {
    let phase = model.b[k], au = model.a[k];
    const Vk = model.V[k], Uk = model.U[k];
    for (let j = 0; j < d; j++) { phase += z[j] * Vk[j]; au += z[j] * Uk[j]; }
    const amp = (au > 0 ? au : 0) + Math.log1p(Math.exp(-Math.abs(au))) + 1e-4;
    re += amp * Math.cos(phase); im += amp * Math.sin(phase); ampSum += amp;
  }
  let I = (re * re + im * im) / (ampSum * ampSum + 1e-9);
  I = clip(I, 1e-6, 1 - 1e-6);
  return (Math.log(I / (1 - I)) + model.out_bias) * model.temp;
}
function mlpLogit(model, x) {
  let h = standardize(x, model.mean, model.scale);
  const layers = model.layers;
  for (let li = 0; li < layers.length; li++) {
    const W = layers[li].W, b = layers[li].b;
    const out = new Array(W.length).fill(0);
    for (let r = 0; r < W.length; r++) {
      let s = b[r];
      const row = W[r];
      for (let j = 0; j < h.length; j++) s += h[j] * row[j];
      out[r] = li < layers.length - 1 ? 0.5 * s * (1 + Math.tanh(0.7978845608 * (s + 0.044715 * s * s * s))) : s;
    }
    h = out;
  }
  return h[0];
}

export class FieldEngine {
  constructor(fieldJson) {
    this.json = fieldJson;
  }
  get cadences() { return Object.keys(this.json.cadences); }
  horizons(cadence) { return Object.keys(this.json.cadences[cadence]?.horizons || {}); }
  rawNames(cadence) { return this.json.cadences[cadence].raw_features; }
  predict(cadence, hz, symbol, bars, fngC = 0) {
    const hzData = this.json.cadences[cadence]?.horizons?.[hz];
    if (!hzData) throw new Error(`No field model ${cadence}/${hz}`);
    const meta = hzData.coin_meta[symbol];
    if (!meta) throw new Error(`No field calibration for ${symbol}`);
    const fmap = computeCoreFeatures(cadence, bars, fngC);
    const names = this.json.cadences[cadence].raw_features;
    const x = names.map((n) => fmap[n] ?? 0);
    const logits = {
      CLM: linearLogit(hzData.models.CLM, x),
      QAI: qaiLogit(hzData.models.QAI, x),
      MLP: mlpLogit(hzData.models.MLP, x),
    };
    const z = standardize([logits.CLM, logits.QAI, logits.MLP], meta.mean, meta.scale);
    let ensembleLogit = meta.intercept;
    for (let i = 0; i < 3; i++) ensembleLogit += z[i] * meta.coef[i];
    const p = sigmoid(ensembleLogit);
    return {
      p, logit: ensembleLogit,
      experts: { CLM: sigmoid(logits.CLM), QAI: sigmoid(logits.QAI), MLP: sigmoid(logits.MLP) },
      features: fmap,
    };
  }
}

export { sigmoid };
