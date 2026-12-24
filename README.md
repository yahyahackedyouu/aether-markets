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
| Live ledger | Exact-close resolution, snapshot cohorts (intraday 5m / swing 15m-1h / long 6h), live accuracy, Brier, balanced accuracy and fee-aware paper trading |
| Persistence | **SQLite (`data/aether.db`, WAL)** as durable system of record: live forecasts, resolutions, paper trades, equity snapshots, hypotheses, retrain events, model registry, RL policies, derivatives/order-book snapshots, shadow replay |
| Autonomous evolution | `engine/evolve.py` every 30 minutes: walk-forward RL-Hedge challenger audit + automatic live-evidence promotion/demotion; derivatives, on-chain, order-book & live-ledger hypotheses; Benjamini-Hochberg FDR; DB + `docs/data/evolution.json` |
| 1-minute intraday loop | `engine/live_intraday.py` snapshots and resolves 1m/5m/15m forecasts across all 20 coins every minute, directly against SQLite, updating RL-Hedge policy state from each realized outcome |
| Alternative data | Binance USD-M open interest, top-trader account/position long-short ratios, taker buy/sell ratio, global long-short ratio, liquidation-cascade proxy; DeFiLlama DeFi TVL & stablecoin supply; live order-book top-20 snapshots |
| Shadow replay | `engine/replay.py` re-scores the frozen champion every 15 minutes over post-snapshot data (2026-12-23 onward): 16k+ resolved forecasts, separate from live |
| Research lab | 496 static hypotheses + a continuously growing evolution batch in SQLite, all with Benjamini-Hochberg FDR control |
| Optional API | `engine/server.py` FastAPI wrapper exposing the JSON artifacts, `/api/evolution`, and `/api/forecast/{symbol}/{hz}` |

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

### Autonomous evolution loop (SQLite-backed)

`engine/evolve.py` runs every 30 minutes (and on demand). Each run rotates one cadence (`1m` -> `1s` -> `1h`) and performs:

1. **Causal RL-Hedge walk-forward audit.** For every coin x horizon, a periodic-refit simplex stacker is fit on the first 55% of validation, then an online exponentiated-gradient (Hedge) allocator is initialized from its weights and updated prequentially on the later 45%. Cells are promoted only if (a) their horizon labels **do not overlap** the next sampled validation row (real-time label availability) and (b) log loss improves by >= 0.0004 with positive accuracy delta and cell-level p < 0.05. Overlapping labels (30m+ from the 1m validation pool; 3d/7d from the 1h pool) are explicitly skipped and **never promoted on leaky evidence**. Walk-forward validation alone has **0 promoted cells**: the challenger is rejected on all 1s horizons and 1m/5m/15m and skipped on overlapping cells. Promotion comes only from the live-evidence gate below.
2. **Alternative-data hypotheses.** Derivatives-flow tests use pooled Binance USD-M positioning (OI change, top-account & top-position long/short ratios, taker ratio, global long/short, liquidation-cascade proxy) with train-period sign selection and a later 45% evaluation split. On-chain-macro tests use DeFiLlama DeFi TVL and stablecoin supply changes against next-day BTC/ETH/SOL direction. These are stored per run with FDR q-values.
3. **Live-ledger & live alternative-data hypotheses.** Live balanced accuracy per horizon, high- vs lower-confidence hit rates, and RL-overlay vs static champion log loss are recomputed from the complete SQLite ledger each run. Each raw high-confidence hit-rate claim is reported together with the outcome UP-rate, predicted-UP rate and a **class-balanced companion test** (LV-009), because a raw gap can be a base-rate artefact: at run 20 high-confidence forecasts hit 82.76% raw vs 53.83% lower, but the sample was only 18.0% UP and the model predicted almost all DOWN; class-balanced accuracy was 53.99% vs 53.77% (+0.22 pp, q=0.62, **not supported**). Order-book and derivatives snapshots are joined backward **as-of forecast issuance** (no future snapshots) and tested against resolved live outcomes with train-sign → later-half evaluation.
4. **Promotion/demotion audit trail & cohort readiness.** Every decision is written to `retrain_events` and `model_registry`; only promoted cells can change live probabilities (`v1.1-rl`). The dashboard's **Live Cohort Readiness** table reports per horizon: resolved/pending counts, causal shadow pairs, next-resolve countdown and promotion gate (`AWAITING`, `OBSERVING`, `ELIGIBLE`, `PROMOTED`), and the **Live Per-Coin Ledger** reports evaluated count, raw accuracy and balanced accuracy for every coin × horizon with resolved live forecasts. Verified 3d/7d hourly cohort growth: both grew from 80 to 100 pending with 40 shadow pairs after the first hourly cycle, and continue adding one 20-coin cohort per hour.
5. **Automatic live-evidence promotion / demotion.** Every live forecast stores three probabilities: `p_static` (champion), `p_rl_shadow` (causal RL-Hedge policy updated only with *previously resolved* outcomes) and served `p_up`. Once at least 150 live outcomes exist for a cell, the RL overlay is promoted only if shadow probabilities beat static in live log loss (`p < 0.01`, non-inferior accuracy); an active overlay is demoted if 80+ live outcomes show significantly negative delta. Decisions are written to `retrain_events` / `model_registry` with `source=live_ledger`. Before the promotion gate the served probability remains `p_static`, so live evidence accumulates without risking the champion.
   - **First live-evidence promotion (scheduled 04:36 UTC evolution run):** cell `1m:30m` was promoted at 04:37:11 UTC after 300 resolved live forecasts with causal shadow-RL pairs showed log loss 0.682831 -> 0.682327 (+0.00050), accuracy 57.00% -> 58.00%, p = 9.8e-06, passing every gate. The 04:48 UTC run retained it with 340 live pairs (+0.00045). New 30m forecasts are now emitted as `v1.1-rl` with `p_up = p_rl_shadow` distinct from `p_static` (e.g. BTC 0.50707 vs 0.50601; ETH 0.50107 vs 0.49939). All other cells remain `live_observe`.
   - **Retention at run 20 (scheduled 08:55:53 UTC):** `1m:30m` retained with 520 live causal pairs: log loss 0.682499 -> 0.682056 (+0.00044), raw accuracy 58.85% -> 59.23%, balanced accuracy 57.95% -> 58.34%, q=0.0007; all seven 1m-cadence cells remain audited each run and only `1m:30m` is enabled. 5m has the largest shadow log-loss gain (+0.00120, n=3060, q=0.055) but fails the p<0.01 gate, so it stays `live_observe`.
   - **First 8h live resolutions (08:50 UTC):** 20 forecasts resolved, 5/20 correct raw (25.0%); all 20 outcomes were UP, so this first cohort predates the shadow-RL fields and carries no paired evidence. The first 8h shadow pairs resolve from 10:05 UTC at 20 per 15-minute slot and reach the 150-pair promotion gate around 11:15-11:30 UTC Dec 24.
   - **Live volume at 08:56 UTC / 11:56 local:** 12,740 live forecasts resolved, 3,580 pending; 1m 3,380, 5m 3,300, 15m 3,140, 30m 740, 1h 720, 2h 720, 4h 720, 8h 20 resolved. 4h has 500 causal shadow pairs but the RL shadow equals static on 4h (delta 0.00000) so it stays `live_observe`; 4h balanced accuracy is 55.30% (+5.30 pp, q=0.0375) while raw accuracy is 38.89% because 85.9% of 4h outcomes were UP and the model mostly predicted DOWN. 3d/7d pending reached 120 each with 60 shadow pairs each, growing hourly.
6. **Shadow replay.** Every 12 hours `engine/replay.py` re-scores the frozen v1.0 champion every 15 minutes on data after the 2026-12-23 00:00 UTC training snapshot, resolving against later closes and storing paper trades with 24 bps costs. It is explicitly labelled **post-snapshot shadow replay, not live**.

The live ledger is persisted in **SQLite (`data/aether.db`, WAL)** as the durable system of record (forecasts, resolutions, paper trades, equity snapshots, research runs, hypotheses, retrain events, model registry, RL policies, derivatives/order-book snapshots, replay runs). The static dashboard JSON is exported from the same state. Intraday horizons (1m/5m/15m) snapshot every minute through the fast intraday loop; 30m/1h every 5 minutes; 2h-24h every 15 minutes; 3d/7d every hour so each long-horizon cohort accumulates hundreds of live forecasts per coin before its first resolution. The full 5-minute cycle handles 30m-7d forecasts, derivatives/order-book capture, metrics, paper trades and JSON export.

## Deployment & autonomy

- **Live site:** GitHub Pages serves `main /docs`: https://yahyahackedyouu.github.io/aether-markets/
- **Browser autonomy:** every visitor gets the Live Field Engine computing all 17 horizons from the exported CLM/QAI/DeepMLP weights on live WebSocket candles and order book — no server round trip required.
- **Server Deep Ensemble tracking:** `engine/live_cycle.py` runs on a 5-minute cycle.
  - On this deployment the available GitHub OAuth token has `repo`, `gist`, `read:org` scopes but **not** the `workflow` scope, so GitHub refuses pushes that add `.github/workflows/*`. The ready-to-use workflows are stored in `automation/github-workflows/` instead.
  - A registered Windows Scheduled Task named **AETHER Live Cycle** (`scripts/live_daemon.ps1`) runs `live_cycle.py` every 5 minutes and `evolve.py --if-due --interval 1800` while the user is logged in, stores everything in SQLite, exports `live.json` + `evolution.json`, and pushes to GitHub about every 10 minutes to respect GitHub Pages legacy build limits. A second task **AETHER Intraday Loop** runs `live_intraday.py` every minute to resolve 1m/5m/15m forecasts into SQLite. Both tasks launch through `wscript.exe` hidden wrappers (`scripts/live_daemon_hidden.vbs` and `scripts/run_intraday_hidden.vbs`; `WshShell.Run(..., 0, True)`), so Task Scheduler never opens a visible cmd/PowerShell console on the desktop and overlap protection (`MultipleInstances=IgnoreNew`) still applies. Remove them with `schtasks /Delete /TN "AETHER Live Cycle" /F` and `schtasks /Delete /TN "AETHER Intraday Loop" /F`.
  - To switch to cloud GitHub Actions when a `workflow`-scoped token is available: `mkdir -p .github/workflows && cp automation/github-workflows/*.yml .github/workflows/`, commit, push, and delete the local task.
- **Exchange fallback:** Binance public API is primary; Coinbase candles are a normalized fallback (neutral taker flow when unavailable). OKX spot tickers are cached in the market snapshot as a third reference venue.
- **Derivatives & order-book capture:** every live cycle stores 5m USD-M open-interest/positioning snapshots for the six majors and top-20 spot depth snapshots for all 20 coins in SQLite. Raw liquidation feeds are not freely available here, so the lab uses an explicit liquidation-cascade proxy (price drop + OI contraction).
- **1-minute intraday ledger:** a second scheduled task (`engine/live_intraday.py`) issues and resolves 1m/5m/15m forecasts across 20 coins every minute straight into SQLite, updating RL-Hedge policy state on every realized outcome. It does not publish JSON; the 5-minute full cycle exports the aggregated ledger and keeps GitHub Pages push cadence bounded.
- **Browser field engine & countdowns:** the deployed page streams Binance 1s/1m/1h klines and top-20 depth, computes all 17 horizons in-browser, prints live countdowns and persists local session outcomes in `localStorage`.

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

# 4) Live cycle + autonomous evolution (SQLite-backed)
python engine/live_cycle.py              # 5-min forecasts, resolutions, DB persistence, JSON export
python engine/live_intraday.py           # 1-min intraday ledger (1m/5m/15m), DB only
python engine/evolve.py --force          # RL audit + alt-data + order-book + live hypotheses + evolution.json
python engine/replay.py                  # post-snapshot shadow replay paper trading
# Scheduled task runs: live_cycle every 5m; evolve --if-due every 30m; replay every 12h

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
  live_cycle.py      autonomous 5-minute forecast/resolution loop + SQLite persistence
  live_intraday.py   1-minute intraday paper-trading ledger (1m/5m/15m)
  db.py              SQLite schema & helpers (predictions, trades, research, policies, snapshots)
  rl.py              RL-style exponentiated-gradient Hedge allocator with champion prior
  evolve.py          autonomous walk-forward retrain audit + research batch + promotion
  altdata.py         Binance USD-M derivatives/positioning + liquidation proxy + DeFiLlama on-chain macro
  replay.py          post-snapshot 15-minute shadow replay paper-trading ledger
  exchange.py        Binance primary + Coinbase fallback + derivatives/depth/market snapshots
  server.py          optional FastAPI wrapper
scripts/
  live_daemon.ps1    scheduled task: live cycle -> evolve -> cadence-limited commit/push
  run_intraday.cmd   scheduled task wrapper for the 1-minute intraday loop
docs/
  index.html, styles.css, js/{app,field,charts}.js
  data/              generated artifacts served statically (incl. evolution.json)
data/macro_seed/     committed macro parquet fallback for cloud/clean checkouts
tests/               causality, JS/Python parity, DB/RL, evolution & artifact integrity
automation/          ready-to-copy GitHub workflow templates (workflow-scope blocked here)
```

## Limitations

- Modest edge, if any, is fragile across regimes; transaction costs dominate short-horizon trading.
- Second-level history is 52 days for six majors; longer-horizon sample sizes are small (~1,500 test forecasts per coin).
- RL-Hedge did **not** pass the causal walk-forward gate on any tested cadence (rejected on non-overlapping 1s/1m cells, skipped where labels overlap), so live probabilities remain on the static champion; the allocator continues to learn offline-safe policy state for future audits.
- Derivatives and on-chain tests use short public histories (about 41 hours of 5m positioning; daily DeFi TVL/stablecoin macro) and are exploratory; no raw liquidation feed is available from a reliable free source, so a cascade proxy is used.
- Shadow replay is post-snapshot evidence, not live trading, and overlapping horizons share information across forecast rows.
- Coinbase fallback supplies neutral taker flow, so order-flow features are weaker if the fallback path is active.
- Paper trading assumes fills at candle closes and compounds full equity; real execution has latency, impact and risk controls.
- Confidence filtering improves accuracy on small subsets but reduces coverage and is vulnerable to selection effects; FDR q-values and Wilson intervals are reported.
- Nothing here is financial advice. Research and paper-trading use only.
