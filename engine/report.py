"""Aggregate out-of-sample test evaluations into dashboard-ready datasets."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.config import (  # noqa: E402
    ALL_HORIZONS, ARTIFACTS, CADENCE_HORIZONS, COIN_META, DATA_PROCESSED, DOCS_DATA,
    FEE_BPS, HORIZONS, RNG_SEED, SECOND_SYMBOLS, SLIPPAGE_BPS, SPLITS, SYMBOLS,
)
from engine.train import COST, EXPERT_ORDER, sigmoid

CADENCES = ["1s", "1m", "1h"]
HZ_META = {
    "5s": ("5 sec", 5, "seconds", "1s"), "10s": ("10 sec", 10, "seconds", "1s"),
    "15s": ("15 sec", 15, "seconds", "1s"), "30s": ("30 sec", 30, "seconds", "1s"),
    "60s": ("60 sec", 60, "seconds", "1s"), "1m": ("1 min", 60, "minutes", "1m"),
    "5m": ("5 min", 300, "minutes", "1m"), "15m": ("15 min", 900, "minutes", "1m"),
    "30m": ("30 min", 1800, "minutes", "1m"), "1h": ("1 hour", 3600, "hours", "1m"),
    "2h": ("2 hours", 7200, "hours", "1m"), "4h": ("4 hours", 14400, "hours", "1m"),
    "8h": ("8 hours", 28800, "hours", "1m"), "12h": ("12 hours", 43200, "hours", "1m"),
    "24h": ("24 hours", 86400, "hours", "1m"), "3d": ("3 days", 259200, "long", "1h"),
    "7d": ("7 days", 604800, "long", "1h"),
}
MODEL_INFO = [
    {"id": "LMR", "name": "Logistic Momentum–Reversion", "family": "Linear statistical",
     "color": "#6ea8fe", "description": "L2-regularized logistic model over 70+ causal features spanning multi-scale momentum, mean reversion, liquidity and volatility."},
    {"id": "QAI", "name": "Quantum-Inspired Amplitude Interference", "family": "Quantum-inspired (classical simulation)",
     "color": "#a78bfa", "description": "Four latent probability paths carry learnable amplitudes and phases; P(UP) follows Born's rule from |Σ rₖe^{iθₖ}|². Strictly classical tensor math — not quantum hardware."},
    {"id": "TSM", "name": "Thermodynamic Ising Order Parameters", "family": "Statistical mechanics",
     "color": "#f59e0b", "description": "Trained on physical order parameters: magnetization (multi-scale sign alignment), energy asymmetry, temperature (volatility ratio), entropy and jump energy."},
    {"id": "CFE", "name": "Chaos & Fractal Dynamics", "family": "Nonlinear dynamics",
     "color": "#34d399", "description": "Exploits rolling Hurst exponents, binary sign entropy, autocorrelation structure, efficiency ratio, range and vol-of-vol."},
    {"id": "BSE", "name": "Bayesian SDE / Ornstein–Uhlenbeck", "family": "Stochastic calculus & Bayesian",
     "color": "#22d3ee", "description": "Uses displacement from OU equilibrium, drift z-scores, accelerations and RSI/Bollinger disequilibrium; regularized as a Bayesian MAP estimator."},
    {"id": "MLP", "name": "Deep Neural Field Network", "family": "Deep learning",
     "color": "#fb7185", "description": "PyTorch 19→24→12→1 GELU network on compact core features, trained with cosine-annealed AdamW. Exported to the browser for live inference."},
    {"id": "GBM", "name": "Gradient Boosted Interaction Trees", "family": "Machine learning",
     "color": "#facc15", "description": "LightGBM over the full feature set to capture nonlinear interactions and regime thresholds."},
    {"id": "AvgEnsemble", "name": "Equal-Weight Probability Mean", "family": "Baseline ensemble",
     "color": "#94a3b8", "description": "Unweighted average of the seven expert probabilities — the baseline the stacked ensemble must beat."},
]


def _wavg(pairs):
    num = sum(a * b for a, b in pairs if a is not None and b is not None and np.isfinite(b))
    den = sum(a for a, b in pairs if a is not None and b is not None and np.isfinite(b))
    return float(num / den) if den > 0 else None


def _wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def _binomial_p(k, n):
    if n <= 0:
        return 1.0
    z = (k - n / 2) / math.sqrt(n * 0.25)
    return float(2 * stats.norm.sf(abs(z)))


def load_raw():
    raw = {}
    for cad in CADENCES:
        p = ARTIFACTS / "eval" / cad / "raw_eval.joblib"
        if p.exists():
            raw[cad] = joblib.load(p)
    return raw


def buy_hold_daily():
    """Equal-weight and per-coin buy & hold benchmark from 1m test period onward."""
    start_ms = int(datetime.fromisoformat(SPLITS["1m"]["val_end"]).replace(tzinfo=timezone.utc).timestamp() * 1000)
    frames = []
    coins = {}
    for sym in SYMBOLS:
        p = DATA_PROCESSED / "klines_1m" / f"{sym}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["open_time", "close"])
        df = df[df.open_time >= start_ms]
        if df.empty:
            continue
        dt = pd.to_datetime(df.open_time, unit="ms", utc=True).dt.strftime("%Y-%m-%d")
        s = df.groupby(dt)["close"].last()
        s = s / s.iloc[0]
        frames.append(s.rename(sym))
        coins[sym] = {str(d): float(v) for d, v in s.items()}
    if not frames:
        return {}, {}
    bh = pd.concat(frames, axis=1).sort_index().ffill().dropna(how="all")
    ser = bh.mean(axis=1, skipna=True)
    return {str(d): float(v) for d, v in ser.items()}, coins


def build():
    raw = load_raw()
    if not raw:
        raise RuntimeError("No evaluation data. Run engine.train for cadences first.")
    perf_hz = {}
    per_coin = defaultdict(dict)
    equity = {}
    paper_equity = {}
    # ---------- Per-coin cells and per-horizon pooled metrics ----------
    horizon_cadence = {h: cad for cad in CADENCES for h in CADENCE_HORIZONS[cad]}
    horizon_raw = defaultdict(list)  # hz -> list of (sym, cell, cadence)
    for cad, syms in raw.items():
        for sym, data in syms.items():
            for hz, cell in data["horizons"].items():
                horizon_raw[hz].append((sym, cell, cad))
                m = cell["metrics"]
                per_coin[sym][hz] = {
                    "n": m["n"], "accuracy": round(m["accuracy"], 6), "edge": round(m["edge"], 6),
                    "up_rate": round(m.get("up_rate", 0.0), 6),
                    "majority_baseline": round(m.get("majority_baseline", 0.5), 6),
                    "skill_vs_majority": round(m.get("skill_vs_majority", 0.0), 6),
                    "balanced_accuracy": round(m.get("balanced_accuracy", 0.5), 6),
                    "balanced_edge": round(m.get("balanced_edge", 0.0), 6),
                    "balanced_p": m.get("balanced_p", 1.0), "majority_p": m.get("majority_p", 1.0),
                    "mcc": round(m.get("mcc", 0.0), 6),
                    "brier": round(m["brier"], 6), "log_loss": round(m["log_loss"], 6),
                    "ece": round(m["ece"], 6), "mean_confidence": round(m["mean_confidence"], 6),
                    "binom_p": m["binom_p"],
                    "selective": {k: {"coverage": v["coverage"], "accuracy": v["accuracy"],
                                      "balanced_accuracy": v.get("balanced_accuracy"), "n": v["n"]}
                                  for k, v in m["selective"].items()},
                    "reliability": m["reliability"],
                    "paper": {k: {kk: vv for kk, vv in v.items() if kk != "daily"} for k, v in cell["paper"].items()},
                    "cadence": cad, "window_start": cell["first_test_open"], "window_end": cell["last_resolved"],
                }
    for hz in ALL_HORIZONS:
        items = horizon_raw.get(hz, [])
        if not items:
            continue
        cad = horizon_cadence[hz]
        n = sum(c["metrics"]["n"] for _, c, _ in items)
        k = sum(round(c["metrics"]["accuracy"] * c["metrics"]["n"]) for _, c, _ in items)
        acc = k / n
        up_count = sum(round(c["metrics"].get("up_rate", 0.0) * c["metrics"]["n"]) for _, c, _ in items)
        dn_count = n - up_count
        up_rate = up_count / n if n else 0.0
        majority = max(up_rate, 1.0 - up_rate)
        tp_up = sum(c["metrics"].get("recall_up", 0.5) * c["metrics"].get("up_rate", 0.0) * c["metrics"]["n"] for _, c, _ in items)
        tp_dn = sum(c["metrics"].get("recall_down", 0.5) * (1 - c["metrics"].get("up_rate", 0.0)) * c["metrics"]["n"] for _, c, _ in items)
        bal_acc = (tp_up / up_count + tp_dn / dn_count) / 2 if up_count > 0 and dn_count > 0 else 0.5
        ru_pool = tp_up / up_count if up_count else 0.5
        rd_pool = tp_dn / dn_count if dn_count else 0.5
        se_bal = 0.5 * math.sqrt(ru_pool * (1 - ru_pool) / max(up_count, 1) + rd_pool * (1 - rd_pool) / max(dn_count, 1))
        balanced_p = float(stats.norm.sf((bal_acc - 0.5) / (se_bal + 1e-12)))
        majority_p = float(stats.norm.sf((acc - majority) / math.sqrt(majority * (1 - majority) / max(n, 1) + 1e-12)))
        mcc = _wavg([(c["metrics"]["n"], c["metrics"].get("mcc", 0.0)) for _, c, _ in items])
        brier = _wavg([(c["metrics"]["n"], c["metrics"]["brier"]) for _, c, _ in items])
        logloss = _wavg([(c["metrics"]["n"], c["metrics"]["log_loss"]) for _, c, _ in items])
        conf = _wavg([(c["metrics"]["n"], c["metrics"]["mean_confidence"]) for _, c, _ in items])
        # Calibration pooled from per-coin reliability bins
        bins = []
        for bi in range(10):
            cnt = 0; psum = 0.0; ysum = 0.0
            for _, c, _ in items:
                r = c["metrics"]["reliability"][bi]
                if r["n"] > 0 and r["p"] is not None:
                    cnt += r["n"]; psum += r["p"] * r["n"]; ysum += r["acc"] * r["n"]
            if cnt > 0:
                bins.append({"lo": bi / 10, "hi": (bi + 1) / 10, "n": int(cnt),
                             "p": psum / cnt, "acc": ysum / cnt})
            else:
                bins.append({"lo": bi / 10, "hi": (bi + 1) / 10, "n": 0, "p": None, "acc": None})
        ece = sum((b["n"] / n) * abs(b["p"] - b["acc"]) for b in bins if b["n"] > 0) if n else None
        # Selective thresholds pooled
        selective = {}
        for th in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
            key = f"{th:.2f}"
            ns = sum(c["metrics"]["selective"][key]["n"] for _, c, _ in items)
            ks = sum(round((c["metrics"]["selective"][key]["accuracy"] or 0) * c["metrics"]["selective"][key]["n"])
                     for _, c, _ in items)
            bals = _wavg([(c["metrics"]["selective"][key]["n"], c["metrics"]["selective"][key].get("balanced_accuracy"))
                          for _, c, _ in items])
            selective[key] = {"n": int(ns), "coverage": float(ns / n),
                              "accuracy": float(ks / ns) if ns > 0 else None,
                              "balanced_accuracy": float(bals) if bals is not None else None}
        # Expert comparison pooled
        experts = {}
        model_names = set()
        for _, c, _ in items:
            model_names.update(c["expert_metrics"].keys())
        for nm in [m for m in EXPERT_ORDER + ["AvgEnsemble"] if m in model_names] + sorted(model_names - set(EXPERT_ORDER + ["AvgEnsemble"])):
            ne = sum(c["metrics"]["n"] for _, c, _ in items)
            ke = sum(c["expert_metrics"][nm]["accuracy"] * c["metrics"]["n"] for _, c, _ in items if nm in c["expert_metrics"])
            experts[nm] = {
                "accuracy": float(ke / ne), "edge": float(ke / ne - 0.5),
                "log_loss": _wavg([(c["metrics"]["n"], c["expert_metrics"][nm]["log_loss"]) for _, c, _ in items if nm in c["expert_metrics"]]),
                "brier": _wavg([(c["metrics"]["n"], c["expert_metrics"][nm]["brier"]) for _, c, _ in items if nm in c["expert_metrics"]]),
                "n": int(ne),
            }
        experts["AETHER"] = {"accuracy": acc, "edge": acc - 0.5, "log_loss": logloss, "brier": brier, "n": int(n)}
        # Paper trading aggregated per threshold (daily equal-weight active-coin portfolio)
        paper = {}
        daily_curves = {}
        for conf_s in ["0.55", "0.60", "0.65"]:
            ntr = sum(c["paper"][conf_s]["n_trades"] for _, c, _ in items)
            win = sum((c["paper"][conf_s]["win_rate"] or 0) * c["paper"][conf_s]["n_trades"] for _, c, _ in items)
            avg_bps = _wavg([(c["paper"][conf_s]["n_trades"], c["paper"][conf_s]["avg_net_bps"]) for _, c, _ in items])
            daily_by_coin = {sym: c["daily"].get(conf_s, {}) for sym, c, _ in items}
            all_dates = sorted({d for dd in daily_by_coin.values() for d in dd})
            eq = 1.0
            curve_dates, curve_eq, daily_rets = [], [], []
            for d in all_dates:
                vals = [dd[d] for dd in daily_by_coin.values() if d in dd]
                if not vals:
                    continue
                r_d = float(np.mean(vals))
                eq *= (1.0 + r_d)
                curve_dates.append(d); curve_eq.append(round(eq, 6)); daily_rets.append(r_d)
            max_dd = 0.0
            if curve_eq:
                peak = np.maximum.accumulate(np.asarray(curve_eq))
                max_dd = float((np.asarray(curve_eq) / peak - 1.0).min() * 100.0)
            sharpe = None
            if len(daily_rets) > 2 and np.std(daily_rets) > 0:
                sharpe = float(np.mean(daily_rets) / np.std(daily_rets) * math.sqrt(365))
            paper[conf_s] = {
                "n_trades": int(ntr), "win_rate": float(win / ntr) if ntr else None,
                "avg_net_bps": float(avg_bps) if avg_bps is not None else None,
                "total_net_pct": float((eq - 1.0) * 100.0), "max_drawdown_pct": max_dd,
                "sharpe": sharpe,
            }
            daily_curves[conf_s] = {"dates": curve_dates, "strategy": curve_eq}
        paper_equity[hz] = daily_curves

        perf_hz[hz] = {
            "cadence": cad, "label": HZ_META[hz][0], "seconds": HZ_META[hz][1], "group": HZ_META[hz][2],
            "n": int(n), "accuracy": acc, "edge": acc - 0.5, "ci95": _wilson(k, n),
            "up_rate": float(up_rate), "majority_baseline": float(majority),
            "skill_vs_majority": float(acc - majority), "balanced_accuracy": float(bal_acc),
            "balanced_edge": float(bal_acc - 0.5), "balanced_p": balanced_p, "majority_p": majority_p,
            "mcc": mcc, "brier": brier, "log_loss": logloss, "ece": ece, "mean_confidence": conf,
            "binom_p": _binomial_p(k, n), "selective": selective, "reliability": bins,
            "experts": experts, "paper": paper, "coins": len(items),
            "window_start": min(c["first_test_open"] for _, c, _ in items),
            "window_end": max(c["last_resolved"] for _, c, _ in items),
        }

    # ---------- Equity curves aligned with equal-weight buy & hold ----------
    bh, bh_coin = buy_hold_daily()
    bh_dates = sorted(bh.keys())
    equity = {}
    equity_by_coin = {}
    for hz in ALL_HORIZONS:
        if hz not in perf_hz:
            continue
        # Primary displayed fee-aware strategy: 0.60 if it trades, otherwise 0.55
        conf_s = "0.60" if perf_hz[hz]["paper"]["0.60"]["n_trades"] > 0 else "0.55"
        cur = paper_equity[hz][conf_s]
        dates = cur["dates"]
        strat = cur["strategy"]
        if not dates:
            dates = [d for d in bh_dates if d >= datetime.fromtimestamp(perf_hz[hz]["window_start"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")][:2]
            strat = [1.0] * len(dates)
        # buy & hold equal-weight on the same date grid (last-known)
        bench = []
        for d in dates:
            eligible = [x for x in bh_dates if x <= d]
            bench.append(round(bh[eligible[-1]], 6) if eligible else 1.0)
        equity[hz] = {"threshold": conf_s, "dates": dates, "strategy": strat, "benchmark": bench}
        # Per-coin curves for the interactive equity selector
        eqc = {}
        for sym, cell, _cad in horizon_raw[hz]:
            dd = cell["daily"].get(conf_s, {})
            cdates = sorted(dd.keys())
            eq = 1.0; seq = []
            for d in cdates:
                eq *= (1.0 + dd[d]); seq.append(round(eq, 6))
            cbench = []
            for d in cdates:
                elig = [x for x in sorted(bh_coin.get(sym, {}).keys()) if x <= d]
                cbench.append(round(bh_coin[sym][elig[-1]], 6) if elig else 1.0)
            eqc[sym] = {"threshold": conf_s, "dates": cdates, "strategy": seq, "benchmark": cbench}
        equity_by_coin[hz] = eqc

    # ---------- Model comparison ----------
    model_comparison = {}
    model_overall = {}
    for hz, row in perf_hz.items():
        model_comparison[hz] = {m: {"accuracy": v["accuracy"], "log_loss": v["log_loss"],
                                    "brier": v["brier"], "n": v["n"]}
                                for m, v in row["experts"].items()}
    for nm in [m["id"] for m in MODEL_INFO]:
        accs = [(perf_hz[hz]["experts"][nm]["n"], perf_hz[hz]["experts"][nm]["accuracy"]) for hz in perf_hz if nm in perf_hz[hz]["experts"]]
        lls = [(perf_hz[hz]["experts"][nm]["n"], perf_hz[hz]["experts"][nm]["log_loss"]) for hz in perf_hz if nm in perf_hz[hz]["experts"]]
        model_overall[nm] = {
            "accuracy": _wavg(accs), "log_loss": _wavg(lls), "total_n": int(sum(a for a, _ in accs)),
            "horizons_best": sum(1 for hz in perf_hz if nm in perf_hz[hz]["experts"] and
                                 perf_hz[hz]["experts"][nm]["accuracy"] == max(v["accuracy"] for v in perf_hz[hz]["experts"].values())),
        }
    # AETHER ensemble overall (weighted by horizon test n)
    a_acc = [(perf_hz[hz]["n"], perf_hz[hz]["accuracy"]) for hz in perf_hz]
    a_ll = [(perf_hz[hz]["n"], perf_hz[hz]["log_loss"]) for hz in perf_hz]
    model_overall["AETHER"] = {
        "accuracy": _wavg(a_acc), "log_loss": _wavg(a_ll), "total_n": int(sum(a for a, _ in a_acc)),
        "horizons_best": sum(1 for hz in perf_hz if perf_hz[hz]["accuracy"] == max(v["accuracy"] for v in perf_hz[hz]["experts"].values())),
    }

    # ---------- Research target (honest evidence, drift-aware) ----------
    best_full_hz = max(perf_hz.items(), key=lambda kv: kv[1]["accuracy"]) if perf_hz else None
    best_bal_hz = max(perf_hz.items(), key=lambda kv: kv[1]["balanced_accuracy"]) if perf_hz else None
    selective_candidates = []
    cell_candidates = []
    for sym, hzmap in per_coin.items():
        for hz, cell in hzmap.items():
            cell_candidates.append((sym, hz, "full", 1.0, cell["n"], cell["accuracy"], cell["balanced_accuracy"],
                                    cell["majority_baseline"], cell["balanced_p"]))
            for th, s in cell["selective"].items():
                if s["accuracy"] is not None and s["n"] >= 100 and s["coverage"] >= 0.01:
                    selective_candidates.append((sym, hz, th, s["coverage"], s["n"], s["accuracy"],
                                                 s.get("balanced_accuracy") or 0.0, cell["majority_baseline"]))
    best_sel = max(selective_candidates, key=lambda x: x[6]) if selective_candidates else None
    best_sel_raw = max(selective_candidates, key=lambda x: x[5]) if selective_candidates else None
    large_cells = [c for c in cell_candidates if c[4] >= 500]
    best_cell = max(large_cells, key=lambda x: x[6]) if large_cells else None
    best_cell_raw = max(large_cells, key=lambda x: x[5]) if large_cells else None
    # Global selective threshold from pooled metrics
    pooled_sel = []
    for hz, row in perf_hz.items():
        for th, s in row["selective"].items():
            if s["accuracy"] is not None:
                pooled_sel.append((hz, th, s["coverage"], s["n"], s["accuracy"], s.get("balanced_accuracy") or 0.0))
    up_1m = perf_hz.get("1m", {}).get("up_rate")
    up_5m = perf_hz.get("5m", {}).get("up_rate")
    drift_note = ""
    if up_1m is not None:
        drift_note = (f" The test window was strongly bearish at short horizons "
                      f"(UP rate {up_1m*100:.1f}% at 1m, {up_5m*100:.1f}% at 5m), so raw accuracy can beat 50% simply by "
                      f"predicting DOWN; majority-class baseline and balanced accuracy are reported beside every headline.")
    target = {
        "goal": 0.90, "achieved": bool(best_full_hz and best_full_hz[1]["accuracy"] >= 0.90),
        "best_full_coverage_horizon": ({"hz": best_full_hz[0], "accuracy": best_full_hz[1]["accuracy"],
                                        "balanced_accuracy": best_full_hz[1]["balanced_accuracy"],
                                        "majority_baseline": best_full_hz[1]["majority_baseline"],
                                        "up_rate": best_full_hz[1]["up_rate"],
                                        "n": best_full_hz[1]["n"], "ci95": best_full_hz[1]["ci95"]}
                                       if best_full_hz else None),
        "best_balanced_horizon": ({"hz": best_bal_hz[0], "balanced_accuracy": best_bal_hz[1]["balanced_accuracy"],
                                   "accuracy": best_bal_hz[1]["accuracy"], "majority_baseline": best_bal_hz[1]["majority_baseline"],
                                   "n": best_bal_hz[1]["n"]} if best_bal_hz else None),
        "best_selective_cell": ({"symbol": best_sel[0], "hz": best_sel[1], "threshold": best_sel[2],
                                 "coverage": best_sel[3], "n": best_sel[4], "accuracy": best_sel[5],
                                 "balanced_accuracy": best_sel[6], "majority_baseline": best_sel[7],
                                 "ci95": _wilson(round(best_sel[5] * best_sel[4]), best_sel[4]),
                                 "note": "Highest balanced accuracy among selective cells (n>=100, coverage>=1%); raw accuracy and majority baseline shown. Exploratory across many cells — see FDR q-values."}
                                if best_sel else None),
        "best_selective_raw_cell": ({"symbol": best_sel_raw[0], "hz": best_sel_raw[1], "threshold": best_sel_raw[2],
                                     "coverage": best_sel_raw[3], "n": best_sel_raw[4], "accuracy": best_sel_raw[5],
                                     "balanced_accuracy": best_sel_raw[6], "majority_baseline": best_sel_raw[7]}
                                    if best_sel_raw else None),
        "best_full_cell": ({"symbol": best_cell[0], "hz": best_cell[1], "n": best_cell[4],
                            "accuracy": best_cell[5], "balanced_accuracy": best_cell[6],
                            "majority_baseline": best_cell[7], "ci95": _wilson(round(best_cell[5] * best_cell[4]), best_cell[4])}
                           if best_cell else None),
        "best_full_cell_raw": ({"symbol": best_cell_raw[0], "hz": best_cell_raw[1], "n": best_cell_raw[4],
                                "accuracy": best_cell_raw[5], "balanced_accuracy": best_cell_raw[6],
                                "majority_baseline": best_cell_raw[7]} if best_cell_raw else None),
        "cells_reaching_90": sum(1 for c in cell_candidates if c[5] >= 0.90 and c[4] >= 100),
        "cells_with_balanced_skill_p05": sum(1 for c in cell_candidates if c[8] < 0.05 and c[6] > 0.5),
        "selective_tradeoff": [{"hz": h, "threshold": t, "coverage": cov, "accuracy": acc, "balanced_accuracy": bal, "n": nn}
                               for h, t, cov, nn, acc, bal in sorted([x for x in pooled_sel if x[3] >= 100], key=lambda x: -x[5])[:8]],
        "statement": ("90% directional accuracy was not achieved. Full-coverage out-of-sample accuracy is near the "
                      "coin-flip / majority-class baseline; selective subsets can be higher but carry lower coverage, "
                      "class-drift and multiple-testing risk. All numbers are out-of-sample and unedited." + drift_note),
    }
    total_n = sum(row["n"] for row in perf_hz.values())
    correct = sum(round(row["accuracy"] * row["n"]) for row in perf_hz.values())
    w_acc = correct / total_n if total_n else None
    w_bal = _wavg([(row["n"], row["balanced_accuracy"]) for row in perf_hz.values()])
    w_base = _wavg([(row["n"], row["majority_baseline"]) for row in perf_hz.values()])
    summary = {
        "horizons_evaluated": len(perf_hz), "cells_evaluated": len(cell_candidates),
        "oos_predictions": int(total_n), "weighted_accuracy": float(w_acc) if w_acc is not None else None,
        "weighted_edge": float(w_acc - 0.5) if w_acc is not None else None,
        "weighted_balanced_accuracy": float(w_bal) if w_bal is not None else None,
        "weighted_majority_baseline": float(w_base) if w_base is not None else None,
        "weighted_skill_vs_majority": float(w_acc - w_base) if (w_acc is not None and w_base is not None) else None,
        "best_hz": best_full_hz[0] if best_full_hz else None,
        "best_hz_accuracy": best_full_hz[1]["accuracy"] if best_full_hz else None,
        "best_balanced_hz": best_bal_hz[0] if best_bal_hz else None,
        "best_balanced_accuracy": best_bal_hz[1]["balanced_accuracy"] if best_bal_hz else None,
        "target_90_achieved": target["achieved"],
    }
    performance = {
        "summary": summary, "horizons": perf_hz, "per_coin": dict(per_coin),
        "equity": equity, "equity_by_coin": equity_by_coin, "target": target, "buy_hold": bh,
        "costs": {"fee_bps_per_side": FEE_BPS, "slippage_bps_per_side": SLIPPAGE_BPS,
                  "round_trip_bps": round(COST * 10_000, 2)},
    }
    models = {
        "models": MODEL_INFO, "comparison": model_comparison, "overall": model_overall,
        "feature_families": [
            {"name": "Returns & momentum", "examples": "ret_w, mom_w, accel, rsi_14, macd_hist, bb_pos_20, stoch_60, atr_14"},
            {"name": "Volatility & statistical mechanics", "examples": "vol_w, vol_ratio, jump_60, jump_energy, energy_asym_60"},
            {"name": "Order flow & microstructure", "examples": "taker_imb_1/5/20/60, ofi_z_20, obv_20/60, amihud_rel_20, vwap_dev_20/60"},
            {"name": "Chaos & information theory", "examples": "hurst_60/240, entropy_60, autocorr1/5, eff_10/60, ret_skew_60, vol_of_vol_60"},
            {"name": "Stochastic calculus", "examples": "ou_z_60/240, SDE drift z-scores, jump energy"},
            {"name": "Candle geometry & time", "examples": "body, upper_wick, lower_wick, clv, range_1, hour/dow sin-cos"},
            {"name": "Macro regime", "examples": "fear & greed z, funding rate, funding change"},
        ],
        "architecture": {
            "base_experts": EXPERT_ORDER,
            "meta": "Per-coin convex simplex blend plus temperature over the seven expert logits (validation std scaling, L2 toward uniform weights, zero mean, zero intercept). Regime context/interactions were removed after diagnostics exposed extrapolation risk; the frozen expert panel cannot be inverted.",
            "field_engine": "Browser Live Core: CLM + QAI + MLP on 19 compact features, calibrated per coin on validation.",
        },
    }
    feature_counts = {}
    for cad in CADENCES:
        pp = ARTIFACTS / f"pools_{cad}.joblib"
        if pp.exists():
            try:
                feature_counts[cad] = len(joblib.load(pp)[0]["names"])
            except Exception:
                pass
    meta = {
        "brand": "AETHER", "product": "Autonomous Crypto Prediction Intelligence", "version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_snapshot": {
            "source": "Binance Vision spot klines (UTC), Binance USD-M funding, alternative.me Fear & Greed",
            "minute_history": {"start": "2025-11-01", "end": "2026-12-22", "symbols": len(SYMBOLS)},
            "second_history": {"start": "2026-11-01", "end": "2026-12-22", "symbols": len(SECOND_SYMBOLS)},
            "feature_count": feature_counts,
        },
        "universe": [{"symbol": s, "name": COIN_META[s][0], "base": COIN_META[s][1],
                      "has_seconds": s in SECOND_SYMBOLS} for s in SYMBOLS],
        "horizons": [{"id": h, "label": HZ_META[h][0], "seconds": HZ_META[h][1], "group": HZ_META[h][2],
                      "cadence": HZ_META[h][3]} for h in ALL_HORIZONS],
        "splits": SPLITS,
        "counts": {"coins": len(SYMBOLS), "seconds_coins": len(SECOND_SYMBOLS), "horizons": len(ALL_HORIZONS),
                   "cells": len(cell_candidates)},
        "costs": performance["costs"],
        "target_90": {"goal": 0.90, "achieved": target["achieved"],
                      "statement": "Research target, not achieved. We report raw accuracy, majority-class baseline and balanced accuracy together rather than hiding the gap."},
    }
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    (DOCS_DATA / "performance.json").write_text(json.dumps(performance, separators=(",", ":")), encoding="utf-8")
    (DOCS_DATA / "models.json").write_text(json.dumps(models, separators=(",", ":")), encoding="utf-8")
    (DOCS_DATA / "meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    print("Summary:", json.dumps(summary, indent=2))
    print("Target:", json.dumps(target, indent=2)[:1800])
    for hz in ALL_HORIZONS:
        if hz in perf_hz:
            r = perf_hz[hz]
            print(f"  {hz:4s} n={r['n']:>9,d} acc={r['accuracy']*100:6.2f}%  AUC-edge={r['edge']*1e4:+6.1f}bp  "
                  f"ece={r['ece']*100:5.2f}%  sel65={r['selective']['0.65']['accuracy'] and round(r['selective']['0.65']['accuracy']*100,2)}%"
                  f"@{r['selective']['0.65']['coverage']*100:.1f}%")
    return performance, models, meta


if __name__ == "__main__":
    build()
