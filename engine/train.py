"""Train AETHER's global expert ensemble and evaluate strictly out-of-sample.

Protocol
--------
* Chronological train / validation / test splits with purged boundaries:
  targets in a split must resolve inside that split, so no outcome overlaps the
  next split. Test is never used for fitting, early stopping or selection.
* Base experts are pooled across coins (more data, lower variance).
* Per-coin stacking (meta) layers and field calibrators are fit on validation.
* Test is touched once for final metrics, calibration, fee-aware paper trading
  and hypothesis tests.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.config import (  # noqa: E402
    ARTIFACTS, CADENCE_HORIZONS, CADENCE_SECONDS, DATA_PROCESSED, DOCS_DATA,
    FEE_BPS, HORIZONS, RNG_SEED, SLIPPAGE_BPS, SPLITS, SYMBOLS,
)
from engine.features import (  # noqa: E402
    CADENCE_WINDOWS, attach_macro, compute_features, core_feature_names,
)
from engine.models import (  # noqa: E402
    GBMExpert, LinearExpert, MLPExpert, QAIExpert, apply_meta, fit_field_meta,
    fit_meta, sigmoid,
)

warnings.filterwarnings("ignore")

EXPERT_ORDER = ["LMR", "QAI", "TSM", "CFE", "BSE", "MLP", "GBM"]
FIELD_ORDER = ["CLM", "QAI", "MLP"]
CTX_NAMES = ["vol_ratio", "hurst_60", "entropy_60", "ou_z_60", "fng_c"]
COST = 2.0 * (FEE_BPS + SLIPPAGE_BPS) / 10_000.0  # round-trip taker + slippage
PAPER_CONFS = [0.55, 0.60, 0.65]


def ms(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


def resolve_times(open_time: np.ndarray, h: int, cadence_ms: int) -> np.ndarray:
    return open_time + (h + 1) * cadence_ms


def subset_indices(names: list[str], prefixes: tuple[str, ...]) -> list[int]:
    return [i for i, n in enumerate(names) if any(n == p or n.startswith(p) for p in prefixes)]


TSM_PREFIXES = ("energy_asym_", "jump_energy", "entropy_60", "vol_ratio", "hurst_",
                "taker_imb_20", "taker_imb_5", "ou_z_60", "fng_c", "mom_")
CFE_PREFIXES = ("hurst_", "entropy_60", "autocorr", "eff_", "ret_skew_60",
                "vol_of_vol_60", "range_1", "jump_60", "ou_z_", "ret1_z", "energy_asym")
BSE_PREFIXES = ("ou_z_", "mom_", "rsi_14", "bb_pos_20", "macd_hist", "accel",
                "vwap_dev_20", "ret_1", "ret_2", "ret_3", "vol_ratio", "fng_chg",
                "funding_", "ret_skew_60")


def _even_sample(idx: np.ndarray, max_n: int) -> np.ndarray:
    if len(idx) <= max_n:
        return idx
    take = np.linspace(0, len(idx) - 1, max_n).round().astype(int)
    return idx[take]


def _load_bars(cadence: str, symbol: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA_PROCESSED / f"klines_{cadence}" / f"{symbol}.parquet")
    df["symbol"] = symbol
    return df


# --------------------------------------------------------------------------
# Pass A: per-coin feature computation and compact train / validation pools
# --------------------------------------------------------------------------
def build_pool(args):
    cadence, symbol = args
    t0 = time.time()
    split = SPLITS[cadence]
    train_end_ms, val_end_ms = ms(split["train_end"]), ms(split["val_end"])
    cadence_ms = CADENCE_SECONDS[cadence] * 1000
    df = _load_bars(cadence, symbol)
    df = df[df["open_time"] < val_end_ms].reset_index(drop=True)
    df = attach_macro(df, cadence)
    names, X = compute_features(df, cadence)
    ot = df["open_time"].to_numpy("int64")
    close = df["close"].to_numpy("float64")
    n = len(df)
    warmup = CADENCE_WINDOWS[cadence]["warmup"]
    decision = ot + cadence_ms
    hlist = [h for _, h in HORIZONS[cadence]]
    Y = np.full((n, len(hlist)), np.nan, dtype=np.float32)
    F = np.full((n, len(hlist)), np.nan, dtype=np.float32)
    for k, h in enumerate(hlist):
        fut = np.full(n, np.nan)
        fut[:n - h] = close[h:] / close[:n - h] - 1.0
        F[:, k] = np.where(np.isfinite(fut) & (resolve_times(ot, h, cadence_ms) <= val_end_ms), fut, np.nan)
        Y[:, k] = np.where(np.isfinite(F[:, k]), (F[:, k] > 0).astype(np.float32), np.nan)
    base_train = np.where((np.arange(n) >= warmup) & (decision < train_end_ms) & (decision >= 0))[0]
    base_val = np.where((np.arange(n) >= warmup) & (decision >= train_end_ms) & (decision <= val_end_ms))[0]
    n_tr = 7000 if cadence == "1h" else 11000
    n_va = 100000 if cadence == "1h" else 4500
    tr_idx = base_train[::2] if cadence == "1h" and len(base_train) > 18000 else base_train
    va_idx = base_val[::2] if cadence == "1h" and len(base_val) > 14000 else base_val
    tr_idx = _even_sample(tr_idx, n_tr)
    va_idx = _even_sample(va_idx, n_va)
    ctx_idx = [names.index(c) for c in CTX_NAMES]
    core_idx = [names.index(c) for c in core_feature_names(cadence)]
    meta = {
        "symbol": symbol, "n": n, "rows": int(n), "features": len(names),
        "train_pool": int(len(tr_idx)), "val_pool": int(len(va_idx)),
        "first": int(ot[0]), "last": int(ot[-1]), "seconds": round(time.time() - t0, 1),
    }
    return {
        "symbol": symbol, "names": names, "ctx_idx": ctx_idx, "core_idx": core_idx,
        "X_train": X[tr_idx], "Y_train": Y[tr_idx], "X_val": X[va_idx], "Y_val": Y[va_idx],
        "meta": meta,
    }


# --------------------------------------------------------------------------
# Base expert training
# --------------------------------------------------------------------------
def _subsample(X, y, max_n, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    if n > max_n:
        idx = rng.choice(n, size=max_n, replace=False)
        return X[idx], y[idx]
    return X, y


def train_and_save_horizon(cadence, hname, h, pools, names, core_idx, ctx_idx, out_dir, fi):
    t0 = time.time()
    n_hz = len(HORIZONS[cadence])
    Xtr = np.concatenate([p["X_train"] for p in pools], axis=0)
    Ytr = np.concatenate([p["Y_train"] for p in pools], axis=0)[:, fi]
    Xva = np.concatenate([p["X_val"] for p in pools], axis=0)
    Yva = np.concatenate([p["Y_val"] for p in pools], axis=0)[:, fi]
    coin_va = np.concatenate([np.full(len(p["X_val"]), i, dtype=np.int32) for i, p in enumerate(pools)])
    tr_ok = np.isfinite(Ytr)
    va_ok = np.isfinite(Yva)
    Xtr, ytr = Xtr[tr_ok], Ytr[tr_ok].astype(np.int64)
    Xva_all, yva_all, coin_va_all = Xva, Yva, coin_va
    val_known = va_ok

    seed = RNG_SEED + fi
    tsm_idx = subset_indices(names, TSM_PREFIXES)
    cfe_idx = subset_indices(names, CFE_PREFIXES)
    bse_idx = subset_indices(names, BSE_PREFIXES)
    Xcore = Xtr[:, core_idx]
    Xva_core = Xva_all[:, core_idx]

    # 1) Linear momentum/reversion on all features
    Xa, ya = _subsample(Xtr, ytr, 65000, seed + 1)
    lmr = LinearExpert("LMR", C=0.04).fit(Xa, ya)
    # 2) Quantum-inspired interference on compact core features
    Xq, yq = _subsample(Xcore, ytr, 26000, seed + 2)
    qai = QAIExpert("QAI", paths=4, epochs=44, seed=seed + 2).fit(Xq, yq)
    # 3) Thermodynamic / Ising order-parameter expert
    Xp, yp = _subsample(Xtr[:, tsm_idx], ytr, 40000, seed + 3)
    tsm = LinearExpert("TSM", C=0.08).fit(Xp, yp)
    # 4) Chaos / fractal / information expert
    Xc, yc = _subsample(Xtr[:, cfe_idx], ytr, 40000, seed + 4)
    cfe = LinearExpert("CFE", C=0.08).fit(Xc, yc)
    # 5) Bayesian SDE / mean-reversion expert
    Xb, yb = _subsample(Xtr[:, bse_idx], ytr, 40000, seed + 5)
    bse = LinearExpert("BSE", C=0.08).fit(Xb, yb)
    # 6) Deep neural network on core features
    Xm, ym = _subsample(Xcore, ytr, 30000, seed + 6)
    mlp = MLPExpert("MLP", hidden=(24, 12), epochs=32, seed=seed + 6).fit(Xm, ym)
    # 7) Gradient boosted trees on all features
    Xg, yg = _subsample(Xtr, ytr, 55000, seed + 7)
    gbm = GBMExpert("GBM", n_estimators=130, seed=seed + 7).fit(Xg, yg)
    # Field linear expert (compact core)
    Xf, yf = _subsample(Xcore, ytr, 38000, seed + 8)
    clm = LinearExpert("CLM", C=0.08).fit(Xf, yf)

    experts = {"LMR": lmr, "QAI": qai, "TSM": tsm, "CFE": cfe, "BSE": bse, "MLP": mlp, "GBM": gbm}
    field = {"CLM": clm, "QAI": qai, "MLP": mlp}

    def full_logits(X: np.ndarray, expert_dict=experts, order=EXPERT_ORDER) -> np.ndarray:
        cols = []
        for nm in order:
            m = expert_dict[nm]
            if nm in ("QAI", "MLP"):
                cols.append(m.decision(X[:, core_idx]))
            elif nm == "CLM":
                cols.append(m.decision(X[:, core_idx]))
            elif nm == "TSM":
                cols.append(m.decision(X[:, tsm_idx]))
            elif nm == "CFE":
                cols.append(m.decision(X[:, cfe_idx]))
            elif nm == "BSE":
                cols.append(m.decision(X[:, bse_idx]))
            else:
                cols.append(m.decision(X))
        return np.stack(cols, axis=1).astype(np.float32)

    # Validation base logits
    logits_va = full_logits(Xva_all)
    field_va = full_logits(Xva_all, field, FIELD_ORDER)
    for nm, ix in (("TSM", tsm_idx), ("CFE", cfe_idx), ("BSE", bse_idx)):
        pass
    meta_by_coin = {}
    field_meta = {}
    for ci, sym in enumerate([p["symbol"] for p in pools]):
        mask = (coin_va_all == ci) & val_known
        if mask.sum() < 80:
            continue
        meta_by_coin[sym] = fit_meta(logits_va[mask], None, yva_all[mask].astype(np.int64),
                                     l2=0.05 if cadence == "1h" else 0.02)
    field_meta_all = fit_field_meta(field_va[val_known], yva_all[val_known].astype(np.int64),
                                    coin_va_all[val_known], n_coins=len(pools),
                                    l2=0.04 if cadence == "1h" else 0.02)
    for ci, sym in enumerate([p["symbol"] for p in pools]):
        if str(ci) in field_meta_all:
            field_meta[sym] = field_meta_all[str(ci)]

    # Validation metrics for model comparison
    p_val = sigmoid(logits_va[val_known])
    yv = yva_all[val_known].astype(np.int64)
    val_acc = {nm: float(((p_val[:, j] >= 0.5).astype(int) == yv).mean()) for j, nm in enumerate(EXPERT_ORDER)}

    art = {
        "cadence": cadence, "horizon": hname, "horizon_bars": h,
        "feature_names": names, "core_names": core_feature_names(cadence),
        "core_idx": core_idx, "ctx_idx": ctx_idx, "tsm_idx": tsm_idx,
        "cfe_idx": cfe_idx, "bse_idx": bse_idx, "experts": experts,
        "expert_order": EXPERT_ORDER, "field_order": FIELD_ORDER, "field": field,
        "meta": meta_by_coin, "field_meta": field_meta,
        "train_n": int(len(ytr)), "val_n": int(val_known.sum()),
        "val_acc": val_acc, "trained_seconds": round(time.time() - t0, 1),
    }
    path = out_dir / f"{hname}.joblib"
    joblib.dump(art, path, compress=3)
    return {
        "horizon": hname, "path": str(path), "train_n": art["train_n"],
        "val_n": art["val_n"], "val_acc": val_acc, "seconds": art["trained_seconds"],
        "field_export": {
            "core_names": art["core_names"],
            "models": {nm: (field[nm].export() if nm != "QAI" else qai.export()) for nm in FIELD_ORDER},
            "coin_meta": field_meta,
        },
        "tsm_n": len(tsm_idx), "cfe_n": len(cfe_idx), "bse_n": len(bse_idx),
    }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10):
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    rel = []
    n = len(y)
    for b in range(bins):
        m = (p >= edges[b]) & (p < edges[b + 1] if b < bins - 1 else p <= 1.0)
        cnt = int(m.sum())
        if cnt == 0:
            rel.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": 0, "p": None, "acc": None})
            continue
        mp = float(p[m].mean())
        my = float(y[m].mean())
        ece += cnt / n * abs(mp - my)
        rel.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": cnt, "p": mp, "acc": my})
    return float(ece), rel


def binom_p(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    z = (k - n / 2.0) / np.sqrt(n * 0.25)
    return float(2 * stats.norm.sf(abs(z)))


def compute_core_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    """Directional metrics that explicitly separate skill from class drift.

    accuracy          — raw hit rate (what a trader experiences)
    majority_baseline — accuracy of always predicting the period's majority class
    balanced_accuracy — mean of UP-recall and DOWN-recall (0.5 = no directional skill)
    """
    n = int(len(y))
    pred = (p >= 0.5).astype(np.int8)
    yb = (y >= 0.5)
    acc = float((pred == yb).mean())
    n_up = int(yb.sum()); n_dn = n - n_up
    up_rate = n_up / n if n else 0.0
    majority = max(up_rate, 1.0 - up_rate)
    rec_up = float((pred[yb] == 1).mean()) if n_up else 0.5
    rec_dn = float((pred[~yb] == 0).mean()) if n_dn else 0.5
    bal_acc = 0.5 * (rec_up + rec_dn)
    se_bal = 0.5 * math.sqrt(rec_up * (1 - rec_up) / max(n_up, 1) + rec_dn * (1 - rec_dn) / max(n_dn, 1))
    balanced_p = float(stats.norm.sf((bal_acc - 0.5) / (se_bal + 1e-12)))
    majority_p = float(stats.norm.sf((acc - majority) / math.sqrt(majority * (1 - majority) / max(n, 1) + 1e-12)))
    tp = int(((pred == 1) & yb).sum()); tn = int(((pred == 0) & ~yb).sum())
    fp = int(((pred == 1) & ~yb).sum()); fn = int(((pred == 0) & yb).sum())
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float((tp * tn - fp * fn) / denom) if denom > 0 else 0.0
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    brier = float(np.mean((pc - yb) ** 2))
    logloss = float(-np.mean(yb * np.log(pc) + (1 - yb) * np.log(1 - pc)))
    ece, rel = expected_calibration_error(p, yb.astype(np.float64))
    k = int((pred == yb).sum())
    sel = {}
    for th in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        m = np.maximum(p, 1 - p) >= th
        if m.sum() > 0:
            pm = pred[m]; ym = yb[m]
            n_um = int(ym.sum()); n_dm = int(m.sum() - n_um)
            ru = float((pm[ym] == 1).mean()) if n_um else 0.5
            rd = float((pm[~ym] == 0).mean()) if n_dm else 0.5
            sel[f"{th:.2f}"] = {
                "coverage": float(m.mean()), "accuracy": float((pm == ym).mean()),
                "balanced_accuracy": 0.5 * (ru + rd), "n": int(m.sum()),
            }
        else:
            sel[f"{th:.2f}"] = {"coverage": 0.0, "accuracy": None, "balanced_accuracy": None, "n": 0}
    return {
        "n": n, "accuracy": acc, "edge": acc - 0.5, "up_rate": float(up_rate),
        "majority_baseline": float(majority), "skill_vs_majority": float(acc - majority),
        "balanced_accuracy": float(bal_acc), "balanced_edge": float(bal_acc - 0.5),
        "balanced_p": balanced_p, "majority_p": majority_p, "mcc": mcc,
        "recall_up": rec_up, "recall_down": rec_dn,
        "brier": brier, "log_loss": logloss,
        "ece": ece, "binom_p": binom_p(k, n), "mean_confidence": float(np.maximum(p, 1 - p).mean()),
        "selective": sel, "reliability": rel,
    }


def paper_trades(ot: np.ndarray, close: np.ndarray, p: np.ndarray, y: np.ndarray, fwd: np.ndarray,
                 h: int, cadence_ms: int, conf: float):
    """Sequential non-overlapping fee-aware paper trades for one coin/horizon."""
    n = len(p)
    side = np.where(p >= 0.5, 1.0, -1.0)
    confidence = np.maximum(p, 1 - p)
    elig = np.where(confidence >= conf)[0]
    trades = []
    nxt = 0
    exit_t, rets = [], []
    for i in elig:
        if i < nxt:
            continue
        j = i + h
        if j >= n:
            break
        gross = side[i] * (close[j] / close[i] - 1.0)
        ret = gross - COST
        exit_ms = int(ot[i] + (h + 1) * cadence_ms)
        exit_t.append(exit_ms)
        rets.append(float(ret))
        nxt = j + 1
    if not rets:
        return {"n_trades": 0, "win_rate": None, "avg_net_bps": None, "total_net_pct": 0.0,
                "gross_avg_bps": None, "sharpe": None, "max_drawdown": 0.0, "daily": {}}
    rets = np.asarray(rets, dtype=np.float64)
    eq = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(eq)
    dd = float((eq / peak - 1.0).min())
    # Sharpe proxy: per-trade mean/std, annualized by trades per day * 365 (capped display)
    days = max(1.0, (exit_t[-1] - exit_t[0]) / 86_400_000.0)
    tpy = len(rets) / days * 365.0
    sharpe = float(rets.mean() / (rets.std() + 1e-12) * np.sqrt(min(tpy, 365 * 24)))
    # Daily compounded returns
    dd_keys = [datetime.fromtimestamp(t / 1000, tz=timezone.utc).strftime("%Y-%m-%d") for t in exit_t]
    daily = {}
    for d, r in zip(dd_keys, rets):
        daily.setdefault(d, []).append(r)
    daily_c = {d: float(np.prod(1.0 + np.asarray(v)) - 1.0) for d, v in daily.items()}
    return {
        "n_trades": int(len(rets)), "win_rate": float((rets > 0).mean()),
        "avg_net_bps": float(rets.mean() * 1e4), "total_net_pct": float((eq[-1] - 1.0) * 100.0),
        "gross_avg_bps": float((rets.mean() + COST) * 1e4), "sharpe": sharpe,
        "max_drawdown": dd * 100.0, "daily": daily_c,
    }


# --------------------------------------------------------------------------
# Pass B: full test evaluation per coin
# --------------------------------------------------------------------------
def evaluate_coin(args):
    cadence, symbol = args
    out_dir = ARTIFACTS / "models" / cadence
    t0 = time.time()
    split = SPLITS[cadence]
    train_end_ms, val_end_ms = ms(split["train_end"]), ms(split["val_end"])
    cadence_ms = CADENCE_SECONDS[cadence] * 1000
    hlist = HORIZONS[cadence]
    warmup = CADENCE_WINDOWS[cadence]["warmup"]
    df = _load_bars(cadence, symbol)
    test_end_ms = int(df["open_time"].iloc[-1]) + cadence_ms
    trim_start = val_end_ms - (warmup + 5) * cadence_ms
    df = df[df["open_time"] >= trim_start].reset_index(drop=True)
    df = attach_macro(df, cadence)
    names, X = compute_features(df, cadence)
    ot = df["open_time"].to_numpy("int64")
    close = df["close"].to_numpy("float64")
    decision = ot + cadence_ms
    n = len(df)
    out = {"symbol": symbol, "horizons": {}, "date": None}
    for hname, h in hlist:
        art = joblib.load(out_dir / f"{hname}.joblib")
        cols = []
        ex = art["experts"]
        core = art["core_idx"]
        for nm in art["expert_order"]:
            m = ex[nm]
            if nm in ("QAI", "MLP"):
                cols.append(m.decision(X[:, core]))
            elif nm == "TSM":
                cols.append(m.decision(X[:, art["tsm_idx"]]))
            elif nm == "CFE":
                cols.append(m.decision(X[:, art["cfe_idx"]]))
            elif nm == "BSE":
                cols.append(m.decision(X[:, art["bse_idx"]]))
            else:
                cols.append(m.decision(X))
        logits = np.stack(cols, axis=1).astype(np.float32)
        # Field logits (for bookkeeping and cost of full server path check)
        mask = (np.arange(n) >= warmup) & (decision >= val_end_ms) & (resolve_times(ot, h, cadence_ms) <= test_end_ms)
        idx = np.where(mask)[0]
        idx = idx[idx + h < n]
        if len(idx) == 0:
            continue
        p_meta = art["meta"].get(symbol)
        if p_meta is None:
            continue
        ctx = X[idx][:, art["ctx_idx"]]
        logit_ens = apply_meta(p_meta, logits[idx], ctx)
        p = sigmoid(logit_ens)
        fwd = close[idx + h] / close[idx] - 1.0
        y = (fwd > 0).astype(np.int8)
        m = compute_core_metrics(p, y.astype(np.float32))
        # Expert test metrics
        expert_metrics = {}
        for j, nm in enumerate(art["expert_order"]):
            pj = sigmoid(logits[idx, j].astype(np.float64))
            pj = np.clip(pj, 1e-6, 1 - 1e-6)
            expert_metrics[nm] = {
                "accuracy": float(((pj >= 0.5).astype(np.int8) == y).mean()),
                "log_loss": float(-np.mean(y * np.log(pj) + (1 - y) * np.log(1 - pj))),
                "brier": float(np.mean((pj - y) ** 2)),
            }
        # Simple probability average baseline
        pj_all = sigmoid(logits[idx].astype(np.float64))
        p_avg = pj_all.mean(axis=1)
        expert_metrics["AvgEnsemble"] = {
            "accuracy": float(((p_avg >= 0.5).astype(np.int8) == y).mean()),
            "log_loss": float(-np.mean(y * np.log(np.clip(p_avg, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - p_avg, 1e-6, 1 - 1e-6)))),
            "brier": float(np.mean((p_avg - y) ** 2)),
        }
        # Paper trading at multiple thresholds
        paper = {}
        daily_by_conf = {}
        for conf in PAPER_CONFS:
            p_pr = paper_trades(ot[idx], close, p, y, fwd, h, cadence_ms, conf)
            daily_by_conf[f"{conf:.2f}"] = p_pr.pop("daily")
            paper[f"{conf:.2f}"] = p_pr
        # Reliability from this coin (weights computed later by n)
        m["n_coin"] = int(len(idx))
        out["horizons"][hname] = {
            "metrics": m, "expert_metrics": expert_metrics, "paper": paper,
            "daily": daily_by_conf,
            "last_issued": int(ot[idx[-1]] + cadence_ms),
            "last_resolved": int(resolve_times(ot[idx[-1]], h, cadence_ms)),
            "first_test_open": int(ot[idx[0]]),
            "last_test_open": int(ot[idx[-1]]),
        }
        out["_series"] = out.get("_series", {})
        sidx = np.unique(np.concatenate([
            _even_sample(np.arange(len(idx)), 3000),
            np.arange(max(0, len(idx) - 1500), len(idx)),
        ]))
        out["_series"][hname] = {
            "open_time": ot[idx][sidx], "close": close[idx][sidx],
            "p": p[sidx].astype(np.float32), "y": y[sidx],
            "fwd": fwd[sidx].astype(np.float32),
        }
    out["seconds"] = round(time.time() - t0, 1)
    return out


def build_field_export(cadence: str, hzs: dict, out_path: Path):
    """Merge one cadence's field models into docs/data/field_models.json."""
    if out_path.exists():
        try:
            field = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            field = {}
    else:
        field = {}
    field.update({
        "version": "1.0.0", "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": "Classical browser inference for Core-Linear, QAI and DeepMLP field experts. Not quantum hardware.",
    })
    field.setdefault("cadences", {})
    core_names = next(iter(hzs.values()))["core_names"]
    cad_obj = {"raw_features": core_names, "horizons": {}}
    for hname, data in hzs.items():
        cad_obj["horizons"][hname] = {"models": data["models"], "coin_meta": data["coin_meta"]}
    field["cadences"][cadence] = cad_obj
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(field, separators=(",", ":")), encoding="utf-8")
    return out_path.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadence", default="1m", choices=["1s", "1m", "1h"])
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    cadence = args.cadence
    t_start = time.time()
    out_dir = ARTIFACTS / "models" / cadence
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = ARTIFACTS / "eval" / cadence
    eval_dir.mkdir(parents=True, exist_ok=True)
    workers = args.workers or {"1m": 6, "1s": 2, "1h": 6}[cadence]
    symbols = SYMBOLS
    if cadence == "1s":
        from engine.config import SECOND_SYMBOLS
        symbols = SECOND_SYMBOLS
    print(f"[{cadence}] Pass A: building feature pools for {len(symbols)} symbols...", flush=True)
    pools_path = ARTIFACTS / f"pools_{cadence}.joblib"
    if pools_path.exists():
        pools = joblib.load(pools_path)
        print(f"[{cadence}] loaded cached pools ({len(pools)})", flush=True)
    else:
        pools = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = {ex.submit(build_pool, (cadence, s)): s for s in symbols}
            for fut in as_completed(results):
                r = fut.result()
                pools.append(r)
                print(f"  pool {r['symbol']:10s} rows={r['meta']['rows']:,} "
                      f"train_pool={r['meta']['train_pool']:,} val_pool={r['meta']['val_pool']:,} "
                      f"({r['meta']['seconds']}s)", flush=True)
        order = {s: i for i, s in enumerate(symbols)}
        pools.sort(key=lambda p: order[p["symbol"]])
        joblib.dump(pools, pools_path, compress=3)
    names = pools[0]["names"]
    core_idx = pools[0]["core_idx"]
    ctx_idx = pools[0]["ctx_idx"]
    print(f"[{cadence}] features: {len(names)}  core: {len(core_idx)}  pooled train rows: {sum(len(p['X_train']) for p in pools):,}", flush=True)
    horizon_exports = {}
    train_summary = {}
    for fi, (hname, h) in enumerate(HORIZONS[cadence]):
        res = train_and_save_horizon(cadence, hname, h, pools, names, core_idx, ctx_idx, out_dir, fi)
        horizon_exports[hname] = res.pop("field_export")
        train_summary[hname] = res
        print(f"  trained {hname:4s} n={res['train_n']:,} val_acc={ {k: round(v, 4) for k, v in res['val_acc'].items()} } ({res['seconds']}s)", flush=True)
    (out_dir / "train_summary.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    # Field model export
    field_path = DOCS_DATA / "field_models.json"
    size = build_field_export(cadence, horizon_exports, field_path)
    print(f"[{cadence}] field_models.json {size/1024:.1f} KB", flush=True)
    # Pass B: test evaluation (parallel per coin; each worker loads artifacts once per coin)
    print(f"[{cadence}] Pass B: untouched test evaluation...", flush=True)
    eval_workers = {"1m": 5, "1s": 2, "1h": 5}[cadence]
    eval_results = {}
    with ProcessPoolExecutor(max_workers=eval_workers) as ex:
        futs = {ex.submit(evaluate_coin, (cadence, s)): s for s in symbols}
        for fut in as_completed(futs):
            r = fut.result()
            sym = r["symbol"]
            eval_results[sym] = r
            print(f"  test {sym:10s} {list(r['horizons'].keys())} ({r['seconds']}s)", flush=True)
    joblib.dump(eval_results, eval_dir / "raw_eval.joblib", compress=3)
    print(f"[{cadence}] DONE in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
