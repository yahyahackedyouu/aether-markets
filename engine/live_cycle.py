"""Autonomous live prediction cycle.

Runs every 5 minutes (GitHub Actions) or locally:
  1. Fetch latest closed candles for 20 coins (Binance primary, Coinbase fallback).
  2. Compute causal features and run the trained Deep Ensemble for 1m..7d.
  3. Store latest forecasts per coin/horizon and snapshot cohorts into a queue.
  4. Resolve matured forecasts against exact closing prices.
  5. Update live accuracy, calibration and fee-aware paper-trading metrics.
  6. Refresh market_cache.json for instant dashboard paint.

Outputs: docs/data/live.json and docs/data/market_cache.json
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.config import (  # noqa: E402
    ALL_HORIZONS, ARTIFACTS, COIN_META, DOCS_DATA, FEE_BPS, HORIZON_SECONDS,
    SYMBOLS, SLIPPAGE_BPS,
)
from engine.exchange import fetch_close_range, fetch_latest_klines, fetch_market_snapshot
from engine.features import attach_macro, compute_features
from engine.models import apply_meta, sigmoid

COST = 2.0 * (FEE_BPS + SLIPPAGE_BPS) / 10_000.0
LIVE_PATH = DOCS_DATA / "live.json"
CACHE_PATH = DOCS_DATA / "market_cache.json"
HISTORY_CAP = 1800


def now_ms() -> int:
    return int(time.time() * 1000)


def load_artifacts():
    arts = {}
    for cadence in ["1m", "1h"]:
        d = ARTIFACTS / "models" / cadence
        arts[cadence] = {}
        for hname in [h for h in ALL_HORIZONS if (HORIZON_SECONDS[h] < 259200 if cadence == "1m" else HORIZON_SECONDS[h] >= 259200)]:
            p = d / f"{hname}.joblib"
            if p.exists():
                arts[cadence][hname] = joblib.load(p)
    return arts


def compute_logits(art, X):
    ex = art["experts"]
    cols = []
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
    return np.stack(cols, axis=1).astype(np.float32)


def drivers_for(art, row, p_up):
    try:
        lmr = art["experts"]["LMR"]
        names = art["feature_names"]
        z = (row - lmr.mean_) / lmr.std_
        contrib = z * lmr.coef_
        top = np.argsort(-np.abs(contrib))[:4]
        return [{"feature": names[j], "contribution": round(float(contrib[j]), 4),
                 "value": round(float(row[j]), 5)} for j in top]
    except Exception:
        return []


def snapshot_bucket(hz: str) -> int:
    h = HORIZON_SECONDS[hz]
    if h <= 300:
        return 300
    if h <= 1800:
        return 900
    if h <= 86400:
        return 3600
    return 21600


def predict_symbol(symbol: str, arts: dict, snapshot: dict, session=None, now: int | None = None):
    """Return list of latest prediction dicts for one symbol (12 horizons)."""
    obs = []
    dfs = {}
    exchanges = {}
    for cadence, interval, limit in [("1m", "1m", 1600), ("1h", "1h", 620)]:
        try:
            df, ex = fetch_latest_klines(symbol, interval, limit, session)
            ex_name = ex
        except Exception as exc:
            print(f"  [warn] {symbol} {interval} fetch failed: {exc}", flush=True)
            continue
        # Drop the still-forming candle; predictions are made only on closed bars.
        df = df[df["close_time"] <= now].reset_index(drop=True)
        if len(df) < 200:
            continue
        df["symbol"] = symbol
        df = attach_macro(df, cadence)
        # Overlay freshest macro snapshot on the final closed bar (known at decision time).
        fng = (snapshot or {}).get("fng")
        if fng:
            df.loc[df.index[-1], "fng_c"] = max(-1.0, min(1.0, (fng["value"] - 50.0) / 50.0))
            prev = fng.get("prev")
            if prev is not None:
                df.loc[df.index[-1], "fng_chg"] = max(-1.0, min(1.0, (fng["value"] - prev) / 100.0))
        fr = ((snapshot or {}).get("funding") or {}).get(symbol)
        if fr and "fundingRate" in fr:
            df.loc[df.index[-1], "funding_bps"] = max(-25.0, min(25.0, fr["fundingRate"] * 10_000.0))
        names, X = compute_features(df, cadence)
        last = len(df) - 1
        ot = int(df["open_time"].iloc[-1])
        close = float(df["close"].iloc[-1])
        cadence_ms = 60_000 if interval == "1m" else 3_600_000
        issued_at = ot + cadence_ms
        # Headline market price uses the latest 1m close (already closed).
        if interval == "1m":
            last_price = close
        feats = {n: float(X[last, i]) for i, n in enumerate(names)}
        for hz, art in arts[cadence].items():
            h = HORIZON_SECONDS[hz]
            logits = compute_logits(art, X[last:last + 1])
            meta = art["meta"].get(symbol)
            if meta is None:
                continue
            ctx = X[last:last + 1][:, art["ctx_idx"]]
            logit = float(apply_meta(meta, logits, ctx)[0])
            p_up = float(sigmoid(logit))
            direction = "UP" if p_up >= 0.5 else "DOWN"
            conf = max(p_up, 1.0 - p_up)
            resolves_at = issued_at + h * 1000
            vol = float(feats.get("ewma_vol", 0.0) or 0.0)
            h_bars = max(1, int(h / (60 if interval == "1m" else 3600)))
            name, base = COIN_META.get(symbol, (symbol, symbol.replace("USDT", "")))
            rec = {
                "id": f"{symbol}-{hz}-{issued_at}",
                "symbol": symbol, "name": name, "base": base, "exchange": ex_name,
                "hz": hz, "horizon_seconds": h,
                "issued_at": issued_at, "resolves_at": resolves_at,
                "issued_price": close, "p_up": round(p_up, 5),
                "direction": direction, "confidence": round(conf, 5),
                "sigma_move_bps": round(vol * math.sqrt(h_bars) * 10_000.0, 2),
                "model": "AETHER Deep Ensemble v1",
                "drivers": drivers_for(art, X[last], p_up),
                "regime": {
                    "vol_ratio": round(feats.get("vol_ratio", 0.0), 3),
                    "hurst_60": round(feats.get("hurst_60", 0.5), 3),
                    "entropy_60": round(feats.get("entropy_60", 0.0), 3),
                    "taker_imb_20": round(feats.get("taker_imb_20", 0.0), 3),
                    "fng_c": round(feats.get("fng_c", 0.0), 3),
                },
            }
            obs.append(rec)
    return obs, last_price if "last_price" in locals() else None


def _binomial_p(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    z = (k - n / 2) / math.sqrt(n * 0.25)
    return float(2 * stats.norm.sf(abs(z)))


def compute_live_metrics(history: list[dict]) -> dict:
    out = {}
    for hz in ALL_HORIZONS:
        rows = [r for r in history if r.get("hz") == hz]
        if not rows:
            out[hz] = {"n": 0}
            continue
        p = np.asarray([r["p_up"] for r in rows], dtype=float)
        y = np.asarray([1 if r["outcome"] == "UP" else 0 for r in rows], dtype=float)
        pred_up = (p >= 0.5).astype(int)
        yb = y >= 0.5
        correct = (pred_up == y.astype(int))
        n = len(rows)
        n_up = int(yb.sum()); n_dn = n - n_up
        up_rate = n_up / n if n else 0.0
        base = max(up_rate, 1.0 - up_rate)
        rec_up = float((pred_up[yb] == 1).mean()) if n_up else 0.5
        rec_dn = float((pred_up[~yb] == 0).mean()) if n_dn else 0.5
        bal = 0.5 * (rec_up + rec_dn)
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        sel = {}
        for th in [0.55, 0.60, 0.65, 0.70]:
            m = np.maximum(p, 1 - p) >= th
            sel[f"{th:.2f}"] = {"coverage": float(m.mean()),
                               "accuracy": float(correct[m].mean()) if m.any() else None,
                               "n": int(m.sum())}
        metrics = {
            "n": n, "accuracy": float(correct.mean()), "edge": float(correct.mean() - 0.5),
            "up_rate": float(up_rate), "majority_baseline": float(base),
            "balanced_accuracy": float(bal), "balanced_edge": float(bal - 0.5),
            "skill_vs_majority": float(correct.mean() - base),
            "brier": float(np.mean((pc - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            "binom_p": _binomial_p(int(correct.sum()), n),
            "mean_confidence": float(np.maximum(p, 1 - p).mean()),
            "selective": sel,
        }
        # Fee-aware live paper trading (non-overlapping sequential, conf >= 0.60)
        by_coin = {}
        for r in sorted(rows, key=lambda x: x["issued_at"]):
            by_coin.setdefault(r["symbol"], []).append(r)
        trades = []
        for sym, rr in by_coin.items():
            next_ok = 0
            for r in rr:
                if r["issued_at"] < next_ok:
                    continue
                if max(r["p_up"], 1 - r["p_up"]) < 0.60:
                    continue
                side = 1.0 if r["p_up"] >= 0.5 else -1.0
                net = side * float(r.get("actual_return", 0.0)) - COST
                trades.append((r["resolves_at"], net, r["issued_at"], r["symbol"]))
                next_ok = r["resolves_at"]
        paper = {"threshold": 0.60, "n_trades": len(trades)}
        if trades:
            trades.sort()
            tr = np.asarray([t[1] for t in trades], dtype=float)
            eq = np.cumprod(1 + tr)
            peak = np.maximum.accumulate(eq)
            curve = []
            for i, (t, net, _, _) in enumerate(trades):
                curve.append({"t": int(t), "eq": round(float(eq[i]), 5)})
                peak_i = max(peak[i], 1e-9)
            paper.update({
                "win_rate": float((tr > 0).mean()), "avg_net_bps": float(tr.mean() * 1e4),
                "total_net_pct": float((eq[-1] - 1) * 100.0),
                "max_drawdown_pct": float((eq / peak - 1).min() * 100.0),
                "curve": curve[-400:],
            })
        out[hz] = {"metrics": metrics, "paper": paper}
    return out


def run_cycle(docs_data: Path | None = None, offline_test: bool = False):
    global LIVE_PATH, CACHE_PATH
    if docs_data is not None:
        LIVE_PATH = docs_data / "live.json"
        CACHE_PATH = docs_data / "market_cache.json"
    t0 = time.time()
    now = now_ms()
    arts = load_artifacts()
    if not arts["1m"]:
        raise RuntimeError("No trained artifacts found. Run engine.train first.")
    if LIVE_PATH.exists():
        try:
            state = json.loads(LIVE_PATH.read_text(encoding="utf-8"))
        except Exception:
            state = {}
    else:
        state = {}
    state.setdefault("latest", {})
    state.setdefault("pending", [])
    state.setdefault("history", [])
    state.setdefault("meta", {"created_at": now, "cycles": 0})

    mark = fetch_market_snapshot(SYMBOLS)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps({
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "updated_at_ms": now, "source": mark.get("source"),
        "fng": mark.get("fng"), "tickers": mark.get("tickers"),
        "funding": mark.get("funding"), "okx": mark.get("okx"),
        "universe": [{"symbol": s, "name": COIN_META[s][0], "base": COIN_META[s][1]} for s in SYMBOLS],
    }, separators=(",", ":")), encoding="utf-8")

    all_new = []
    ok_symbols = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(predict_symbol, sym, arts, mark, None, now): sym for sym in SYMBOLS}
        for fut in as_completed(futs):
            sym = futs[fut]
            try:
                results[sym] = fut.result()[0]
            except Exception as exc:
                print(f"  [warn] {sym}: {exc}", flush=True)
                results[sym] = []
    for sym in SYMBOLS:
        obs = results.get(sym, [])
        if obs:
            ok_symbols += 1
        all_new.extend(obs)

    pending = state["pending"]
    history = state["history"]
    # Snapshot cohorts (bounded frequency); latest map always refreshed.
    pending_keys = {(p["symbol"], p["hz"], p["issued_at"] // snapshot_bucket(p["hz"])) for p in pending}
    hist_keys = set()
    for h in history[-800:]:
        hist_keys.add((h["symbol"], h["hz"], h.get("issued_at", 0) // snapshot_bucket(h["hz"])))
    added = 0
    for rec in all_new:
        state["latest"].setdefault(rec["symbol"], {})[rec["hz"]] = rec
        key = (rec["symbol"], rec["hz"], rec["issued_at"] // snapshot_bucket(rec["hz"]))
        if key in pending_keys or key in hist_keys:
            continue
        pending_keys.add(key)
        item = dict(rec)
        item["bucket"] = snapshot_bucket(rec["hz"])
        pending.append(item)
        added += 1

    # Resolve matured cohorts against exact historical closes.
    now2 = now_ms()
    due = [p for p in pending if p["resolves_at"] <= now2]
    still_pending = [p for p in pending if p["resolves_at"] > now2]
    due_groups = {}
    for p in due:
        interval = "1m" if p["horizon_seconds"] < 259200 else "1h"
        due_groups.setdefault((p["symbol"], interval), []).append(p)
    resolved_count = 0
    unresolved_due = []

    def _resolve_group(sym, interval, group):
        step = 60_000 if interval == "1m" else 3_600_000
        targets = [p["resolves_at"] - step for p in group]
        close_map, src = fetch_close_range(sym, interval, min(targets), max(targets),
                                           prefer=group[0].get("exchange", "Binance"))
        out_rows, left = [], []
        for p in group:
            t_open = p["resolves_at"] - step
            px = close_map.get(t_open)
            if px is None:
                left.append(p); continue
            outcome = "UP" if px > p["issued_price"] else "DOWN"
            r = dict(p)
            r["resolved_at"] = p["resolves_at"]
            r["resolve_price"] = round(float(px), 8)
            r["outcome"] = outcome
            r["correct"] = bool(outcome == p["direction"])
            r["actual_return"] = float(px / p["issued_price"] - 1.0)
            r["resolve_source"] = src
            out_rows.append(r)
        return out_rows, left

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_resolve_group, sym, interval, group) for (sym, interval), group in due_groups.items()]
        for fut in as_completed(futs):
            try:
                rows, left = fut.result()
                history.extend(rows); unresolved_due.extend(left); resolved_count += len(rows)
            except Exception as exc:
                print(f"  [warn] resolution: {exc}", flush=True)
    pending = still_pending + unresolved_due
    history.sort(key=lambda r: (r.get("resolves_at", 0), r["symbol"], r["hz"]))
    if len(history) > HISTORY_CAP:
        history = history[-HISTORY_CAP:]
    state["pending"] = pending
    state["history"] = history
    state["metrics"] = compute_live_metrics(history)
    state["version"] = "1.0"
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    state["updated_at_ms"] = now2
    state["meta"]["cycles"] = int(state["meta"].get("cycles", 0)) + 1
    state["meta"]["last_cycle_seconds"] = round(time.time() - t0, 2)
    state["meta"]["symbols_ok"] = ok_symbols
    state["meta"]["new_snapshots"] = added
    state["meta"]["resolved_this_cycle"] = resolved_count
    state["meta"]["pending"] = len(pending)
    state["meta"]["history"] = len(history)
    state["meta"]["exchange"] = all_new[0]["exchange"] if all_new else "n/a"
    state["meta"]["horizons_server"] = [h for h in ALL_HORIZONS if h not in ("5s", "10s", "15s", "30s", "60s")]
    LIVE_PATH.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
    print(f"[live] cycle done in {time.time()-t0:.1f}s | ok={ok_symbols} new={len(all_new)} "
          f"snapshots+={added} pending={len(pending)} resolved+={resolved_count} history={len(history)}", flush=True)
    with_hist = [(hz, m["metrics"]["n"], round(m["metrics"]["accuracy"], 4))
                 for hz, m in state["metrics"].items() if m.get("metrics", {}).get("n", 0) > 0]
    print("[live] resolved metrics:", with_hist, flush=True)
    return state


if __name__ == "__main__":
    try:
        run_cycle()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
