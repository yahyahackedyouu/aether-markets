# AETHER Markets - Autonomous Crypto Prediction Intelligence

**Live dashboard:** https://yahyahackedyouu.github.io/aether-markets/

AETHER is an autonomous, strictly out-of-sample crypto prediction platform spanning **20 liquid spot assets** and **17 horizons** - from **5 seconds to 7 days**. It combines quantum-inspired interference, statistical mechanics, fractal/chaos features, stochastic calculus, order flow, Bayesian stacking, deep learning and gradient-boosted trees; runs a hypothesis-driven research lab with FDR control; and tracks predictions live with fees and slippage.

> **Honesty first.** The 90% directional accuracy target is **not achieved** (0 of 270 full-coverage coin x horizon cells reached 90% with n >= 100). Across **53.57M untouched out-of-sample forecasts**, raw directional accuracy is **54.79%** and balanced accuracy is **54.55%**, against a **57.12%** majority-class baseline - the test window was strongly bearish, so raw accuracy can look high simply by predicting DOWN. The edge is real but small and regime-dependent: **5s** balanced accuracy is **59.83%** over 6.74M forecasts and **7d** is **63.75%** over 29,780 forecasts; a selective 3d FIL cell reached **92.8% raw / 92.5% balanced** at only 17.5% coverage (n=277, exploratory). Fees still erase paper-trading profits. Every headline is reported next to its **majority-class baseline** and **balanced accuracy**. QAI is a **classical simulation** of quantum-inspired interference mathematics, not quantum hardware. No orders are ever placed, no funds are touched.

---

## What is deployed

| Layer | Implementation |
|---|---|
| Frontend | Static single-page institutional dashboard (`docs/`) - vanilla ES modules, dependency-free canvas charts, custom design system |
| Live Field Engine (browser) | Exported **CLM + QAI + DeepMLP** on 19 compact causal features across all 17 horizons. Seconds refresh every 5s from WebSocket 1s klines + live order book; minutes/hours/long refresh as candles close |
| Server Deep Ensemble | 7 base experts on 72-75 features + per-coin convex balanced stacker, refreshed every 5 minutes by the autonomous live cycle (local scheduled task here; GitHub Actions template included) |
| Live ledger | Exact-close resolution, snapshot cohorts (5m/15m/1h/6h buckets), live accuracy, Brier, balanced accuracy and fee-aware paper trading |
| Research lab | 496 hypotheses in 5 families with Benjamini-Hochberg FDR control; failures kept on the record |
| Optional API | `engine/server.py` FastAPI wrapper exposing the same JSON artifacts and `/api/forecast/{symbol}/{hz}` |

## Prediction engine

### Horizon matrix
- **Seconds (1s cadence, 6 majors):** 5s, 10s, 15s, 30s, 60s
- **Minutes / hours (1m cadence, 20 coins):** 1m, 5m, 15m, 30m, 1h, 2h, 4h, 8h, 12h, 24h
- **Long term (1h cadence, 20 coins):** 3d, 7d
- **Assets:** BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, LTC, DOT, TRX, BCH, SUI, AAVE, NEAR, ATOM, FIL, ARB, APT (all USDT spot pairs)

### Seven base experts (pooled across coins, fit on training only)
1. **LMR** - L2 logistic model over all 72-75 features with balanced class weights
2. **QAI** - Quantum-inspired Amplitude Interference: four latent paths carry learned amplitudes and phases; `P(UP)` follows Born's rule from `|sum r_k e^(i theta_k)|^2 / (sum r_k)^2`. Trained as a classical neural network. No quantum hardware is used or claimed.
3. **TSM** - Thermodynamic Ising order parameters (magnetization, energy asymmetry, temperature/vol ratio, entropy, jump energy)
4. **CFE** - Chaos & fractal dynamics (rolling Hurst exponents, sign entropy, autocorrelation, efficiency ratio, vol-of-vol)
5. **BSE** - Bayesian SDE / Ornstein-Uhlenbeck displacement, drift z-scores, disequilibrium oscillators
6. **MLP** - PyTorch 19->24->12->1 GELU network on compact core features (exported to browser)
7. **GBM** - LightGBM interaction trees over all features

### Ensemble head
A per-coin **convex balanced stacker** over the seven expert logits: simplex weights + positive temperature fit on validation only, validation-std scaling, zero mean and zero intercept, L2 toward uniform weights. This design was chosen after validation diagnostics showed that richer meta-models with regime context/interactions and free intercepts extrapolated catastrophically across the Oct-Dec 2026 regime shift (an early 7d model predicted UP with 97% confidence while the market fell). The convex, intercept-free head cannot invert the expert panel. Outputs are **balanced-prior directional probabilities**. The browser field engine uses the identical three-expert convex head on CLM/QAI/MLP.

## Data & features

- **1-minute OHLCV + taker-buy flow:** Binance Vision spot klines, `2025-11-01 -> 2026-12-22` (UTC), 20 symbols, ~501k bars each (600,480 rows after boundary padding)
- **1-second order-flow klines:** `2026-11-01 -> 2026-12-22`, BTC/ETH/SOL/BNB/XRP/DOGE, ~4.49M bars each
- **Hourly bars:** resampled from 1m for 3d/7d models (10,008 bars/coin)
- **Macro / derivatives:** Binance USD-M 8h funding rates; alternative.me Fear & Greed daily
- **72-75 causal features** across 7 families: returns/momentum, volatility & statistical mechanics, order flow/microstructure, chaos & information theory, stochastic calculus, candle geometry/time, macro regime
- **Lookahead tests:** automated future-perturbation test (`engine.features.validate_no_lookahead`); backward as-of macro joins; JS/Python feature parity test in CI

## Evaluation protocol

| Cadence | Train | Validation | Untouched test |
|---|---|---|---|
| 1s | 2026-11-01 -> 2026-12-01 | 2026-12-01 -> 2026-12-10 | 2026-12-10 -> 2026-12-22 |
| 1m | 2025-11-01 -> 2026-08-15 | 2026-08-15 -> 2026-10-15 | 2026-10-15 -> 2026-12-22 |
| 1h | 2025-11-01 -> 2026-08-15 | 2026-08-15 -> 2026-10-15 | 2026-10-15 -> 2026-12-22 |

- Targets in a split must **resolve inside that split** (purged boundaries).
- Standardizers and base experts fit on train only; per-coin stackers and browser field calibrators fit on validation only; test scored once.
- **Costs:** 10 bps taker fee + 2 bps slippage per side = **24 bps round trip** on every paper trade.
- **Metrics:** raw directional accuracy, majority-class baseline, skill vs baseline, balanced accuracy (mean of UP/DOWN recall), Wilson CI, Brier, log loss, ECE, reliability curves, confidence-threshold coverage/accuracy, fee-aware non-overlapping paper trading, per-coin x horizon cells.
- **Multiple testing:** every hypothesis has a p-value and Benjamini-Hochberg q-value. Significance does not imply profitability.

### Untouched-test snapshot (generated by `engine/report.py`)

| Slice | OOS N | Raw acc | Majority baseline | Balanced acc | Balanced edge | Notes |
|---|---:|---:|---:|---:|---:|---|
| All 17 horizons weighted | 53,566,770 | 54.79% | 57.12% | 54.55% | +4.55 pp | Below majority baseline by 2.33 pp |
| 5s | 6,739,176 | 60.60% | 64.70% | **59.83%** | +9.83 pp | Conf >= 0.65: 84.2% acc @ 1.27% coverage |
| 1m | 1,987,200 | 52.00% | 58.61% | 55.97% | +5.97 pp | Conf >= 0.65: 83.3% @ 6.76% coverage |
| 1h | 1,986,020 | 51.55% | 53.23% | 51.87% | +1.87 pp | Near coin flip |
| 24h | 1,958,420 | 53.62% | 58.67% | 52.62% | +2.62 pp | Conf >= 0.65: 47.9% @ 0.53% coverage |
| 3d | 31,700 | 58.23% | 67.42% | 55.59% | +5.59 pp | Every coin has ~1,500 test forecasts |
| 7d | 29,780 | 60.92% | 79.18% | **63.75%** | +13.75 pp | Strongest full-coverage balanced skill |
| Best selective cell | 277 | **92.78%** | 76.34% | **92.48%** | +42.48 pp | FIL x 3d x conf >= 0.55 x 17.5% coverage - exploratory, see FDR |

Research audit (`engine/research.py`): **286 / 496** hypotheses pass Benjamini-Hochberg FDR at q < 0.05 - 244 ensemble cells, 41 train-selected feature signals, 1 structural claim (confidence >= 0.65 lift), **0 expert models beating majority baselines**, and **0 fee-aware horizons profitable after 24 bps costs**. The convex stacker did **not** beat the best single expert on log loss or the equal-weight average on accuracy, and horizon-decay / 1s-superiority structural claims were not supported. These failures are displayed on the dashboard.

> Full per-coin x horizon numbers are in [`docs/data/performance.json`](docs/data/performance.json), and all 496 hypotheses with p/q-values are in [`docs/data/research.json`](docs/data/research.json); both are generated directly by the engine and never hand-edited.

## Research laboratory

`engine/research.py` generates and audits five hypothesis families on every research run:

| Family | Tests | What is tested | FDR supported |
|---|---|---|---|
| `ensemble_cell` | 270 | Balanced directional skill per coin x horizon on untouched test | 244 |
| `expert_model` | 136 | Each expert beats the horizon's majority-class baseline | 0 |
| `feature_signal` | 68 | Top train-selected physical features scored on validation outcomes | 41 |
| `structural` | 5 | Stacking vs best expert log loss, stacking vs equal-weight accuracy, confidence filtering, horizon decay, 1s vs slower edge | 1 |
| `fee_aware` | 17 | Confidence >= 0.60 paper strategy produces positive daily net returns after 24 bps | 0 |

The lab keeps failures on the record: target 90 not achieved, class-drift caveats, fee drag at short horizons, stacker disappointments and QAI limitations. See `docs/data/research.json` for all hypotheses, q-values, notebook entries and failed examples.

## Deployment & autonomy

- **Live site:** GitHub Pages serves `main /docs`: https://yahyahackedyouu.github.io/aether-markets/
- **Browser autonomy:** every visitor gets the Live Field Engine computing all 17 horizons from the exported CLM/QAI/DeepMLP weights on live WebSocket candles and order book — no server round trip required.
- **Server Deep Ensemble tracking:** `engine/live_cycle.py` runs on a 5-minute cycle.
  - On this deployment the available GitHub OAuth token has `repo`, `gist`, `read:org` scopes but **not** the `workflow` scope, so GitHub refuses pushes that add `.github/workflows/*`. The ready-to-use workflows are stored in `automation/github-workflows/` instead.
  - A registered Windows Scheduled Task named **AETHER Live Cycle** (`scripts/live_daemon.ps1`) runs `live_cycle.py` every 5 minutes while the user is logged in, stores forecasts/resolutions locally, and pushes to GitHub every ~10 minutes to respect GitHub Pages legacy build limits. Remove it with `schtasks /Delete /TN "AETHER Live Cycle" /F`.
  - To switch to cloud GitHub Actions when a `workflow`-scoped token is available: `mkdir -p .github/workflows && cp automation/github-workflows/*.yml .github/workflows/`, commit, push, and delete the local task.
- **Exchange fallback:** Binance public API is primary; Coinbase candles are a normalized fallback (neutral taker flow when unavailable). OKX spot tickers are cached in the market snapshot as a third reference venue.

## Quick start

```bash
python -m venv .venv && . .venv/Scripts/activate    # Windows
pip install -r requirements.txt

# 1) Download + normalize public data (UTC)
python engine/data_pipeline.py 1m
python engine/data_pipeline.py 1s
python -m engine.features                 # causality smoke test

# 2) Train + untouched test per cadence
python engine/train.py --cadence 1m --workers 2
python engine/train.py --cadence 1h --workers 4
python engine/train.py --cadence 1s --workers 1   # memory-heavy: 1 worker

# 3) Aggregate evidence + research audit
python engine/report.py
python engine/research.py

# 4) One live cycle (writes docs/data/live.json + market_cache.json)
python engine/live_cycle.py

# 5) Local dashboard
python -m http.server 8000 --directory docs
# open http://localhost:8000

# Optional FastAPI backend
uvicorn engine.server:app --port 8000
```

Tests: `python -m unittest discover -s tests -v` and `python tests/validate_artifacts.py`.

## Repository map

```
engine/
  config.py          universe, horizons, splits, costs
  data_pipeline.py   Binance Vision + funding + F&G ingestion
  features.py        causal feature foundry + lookahead test
  models.py          QAI, DeepMLP, linear experts, GBM, convex stacker
  train.py           chronological training + untouched test + field export
  report.py          aggregation, calibration, paper trading, target audit
  research.py        hypothesis registry + BH-FDR
  live_cycle.py      autonomous 5-minute forecast/resolution loop
  exchange.py        Binance primary + Coinbase fallback + market snapshot
  server.py          optional FastAPI wrapper
docs/
  index.html, styles.css, js/{app,field,charts}.js
  data/              generated artifacts served statically
tests/               causality, JS/Python parity, artifact schema/integrity
.github/workflows/   live cycle + engine tests
```

## Limitations

- Modest edge, if any, is fragile across regimes; transaction costs dominate short-horizon trading.
- Second-level history is 52 days for six majors; longer-horizon sample sizes are small (~1,500 test forecasts per coin).
- Coinbase fallback supplies neutral taker flow, so order-flow features are weaker if the fallback path is active.
- Paper trading assumes fills at candle closes and compounds full equity; real execution has latency, impact and risk controls.
- Confidence filtering improves accuracy on small subsets but reduces coverage and is vulnerable to selection effects; FDR q-values and Wilson intervals are reported.
- Nothing here is financial advice. Research and paper-trading use only.
