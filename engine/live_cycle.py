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
from engine import db as DB  # noqa: E402
from engine import rl as RL  # noqa: E402
from engine.config import (  # noqa: E402
    ALL_HORIZONS, ARTIFACTS, COIN_META, DOCS_DATA, FEE_BPS, HORIZON_SECONDS,
    SECOND_SYMBOLS, SYMBOLS, SLIPPAGE_BPS,
)
from engine.exchange import (
    fetch_close_range, fetch_derivatives_snapshot, fetch_latest_klines,
    fetch_market_snapshot, fetch_orderbook_snapshot,
)
from engine.features import attach_macro, compute_features
from engine.models import apply_meta, sigmoid

COST = 2.0 * (FEE_BPS + SLIPPAGE_BPS) / 10_000.0
LIVE_PATH = DOCS_DATA / "live.json"
CACHE_PATH = DOCS_DATA / "market_cache.json"
HISTORY_CAP = 2000  # JSON export cap; SQLite retains the complete ledger
PENDING_EXPORT_CAP = 6000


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
    """Cohort cadence.

    * 1m / 5m / 15m: every minute (fast intraday loop + full cycle)
    * 30m / 1h: every 5 minutes (full cycle)
    * 2h / 4h / 8h / 12h / 24h: every 15 minutes (full cycle)
    * 3d / 7d: every hour, so a 3-day or 7-day horizon accumulates hundreds of
      live forecasts per coin before its first cohort resolves.
    """
    h = HORIZON_SECONDS[hz]
    if h <= 900:
        return 60
    if h <= 3600:
        return 300
    if h <= 86400:
        return 900
    return 3600


def forecast_from_df(symbol: str, cadence: str, interval: str, df: pd.DataFrame, ex_name: str,
                     cadence_arts: dict, snapshot: dict | None, rl_policies: dict | None,
                     now: int, hz_filter: set | None = None):
    """Compute the latest closed-bar forecasts for one symbol/cadence from a kline frame."""
    if df is None or len(df) < 200:
        return [], None
    df = df[df["close_time"] <= now].reset_index(drop=True)
    if len(df) < 200:
        return [], None
    df = df.copy()
    df["symbol"] = symbol
    df = attach_macro(df, cadence)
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
    last_price = close if interval == "1m" else None
    feats = {n: float(X[last, i]) for i, n in enumerate(names)}
    obs = []
    for hz, art in cadence_arts.items():
        if hz_filter is not None and hz not in hz_filter:
            continue
        h = HORIZON_SECONDS[hz]
        logits = compute_logits(art, X[last:last + 1])
        meta = art["meta"].get(symbol)
        if meta is None:
            continue
        logit_static = float(apply_meta(meta, logits, None)[0])
        mean = np.asarray(meta["mean"], dtype=np.float32)
        scale = np.asarray(meta["scale"], dtype=np.float32)
        scaled = ((logits[0] - mean) / scale).astype(np.float32)
        pol = (rl_policies or {}).get((symbol, hz))
        weights_ok = bool(pol and len(pol.get("weights", [])) == len(scaled))
        p_static = float(sigmoid(logit_static))
        if weights_ok:
            logit_shadow = float(np.dot(scaled, np.asarray(pol["weights"], dtype=np.float32)))
            p_shadow = float(sigmoid(logit_shadow))
        else:
            logit_shadow = logit_static
            p_shadow = p_static
        rl_used = bool(weights_ok and pol.get("enabled") and pol.get("n_updates", 0) > 0)
        p_up = p_shadow if rl_used else p_static
        model_version = "v1.1-rl" if rl_used else "v1.0"
        direction = "UP" if p_up >= 0.5 else "DOWN"
        conf = max(p_up, 1.0 - p_up)
        resolves_at = issued_at + h * 1000
        vol = float(feats.get("ewma_vol", 0.0) or 0.0)
        h_bars = max(1, int(h / (60 if interval == "1m" else 3600)))
        name, base = COIN_META.get(symbol, (symbol, symbol.replace("USDT", "")))
        rec = {
            "id": f"{symbol}-{hz}-{issued_at}",
            "symbol": symbol, "name": name, "base": base, "exchange": ex_name,
            "cadence": "1m" if interval == "1m" else "1h",
            "hz": hz, "horizon_seconds": h,
            "issued_at": issued_at, "resolves_at": resolves_at,
            "issued_price": close, "p_up": round(p_up, 5), "p_static": round(p_static, 5),
            "p_rl_shadow": round(p_shadow, 5),
            "direction": direction, "confidence": round(conf, 5),
            "sigma_move_bps": round(vol * math.sqrt(h_bars) * 10_000.0, 2),
            "model": f"AETHER Deep Ensemble {model_version}",
            "model_version": model_version,
            "scaled_logits": [round(float(x), 5) for x in scaled],
            "rl_weights": ([round(float(x), 5) for x in pol["weights"]] if rl_used else None),
            "rl_updates": int(pol["n_updates"]) if pol else 0,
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
    return obs, last_price


def predict_symbol(symbol: str, arts: dict, snapshot: dict, session=None, now: int | None = None, rl_policies: dict | None = None):
    """Return list of latest prediction dicts for one symbol (12 horizons)."""
    obs = []
    last_price = None
    for cadence, interval, limit in [("1m", "1m", 1600), ("1h", "1h", 620)]:
        try:
            df, ex = fetch_latest_klines(symbol, interval, limit, session)
        except Exception as exc:
            print(f"  [warn] {symbol} {interval} fetch failed: {exc}", flush=True)
            continue
        recs, lp = forecast_from_df(symbol, cadence, interval, df, ex, arts[cadence], snapshot, rl_policies, now)
        obs.extend(recs)
        if cadence == "1m" and lp is not None:
            last_price = lp
    return obs, last_price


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
            paper.update({
                "win_rate": float((tr > 0).mean()), "avg_net_bps": float(tr.mean() * 1e4),
                "total_net_pct": float((eq[-1] - 1) * 100.0),
                "max_drawdown_pct": float((eq / peak - 1).min() * 100.0),
                "curve": curve[-400:],
            })
        out[hz] = {"metrics": metrics, "paper": paper}
    return out


def run_cycle(docs_data: Path | None = None, offline_test: bool = False, db_path=None):
    global LIVE_PATH, CACHE_PATH
    if docs_data is not None:
        LIVE_PATH = docs_data / "live.json"
        CACHE_PATH = docs_data / "market_cache.json"
    t0 = time.time()
    now = now_ms()
    arts = load_artifacts()
    if not arts["1m"]:
        raise RuntimeError("No trained artifacts found. Run engine.train first.")

    conn = DB.connect(db_path)
    DB.init_db(conn)
    db_state = DB.load_live_state(conn)
    from_db = db_state is not None
    if from_db:
        state = db_state
        state["meta"] = DB.kv_get(conn, "live_meta", {"created_at": now, "cycles": 0, "created_at_ms": now})
    else:
        if LIVE_PATH.exists():
            try:
                state = json.loads(LIVE_PATH.read_text(encoding="utf-8"))
            except Exception:
                state = {}
        else:
            state = {}
        state.setdefault("meta", {"created_at": now, "cycles": 0})
    state.setdefault("latest", {})
    state.setdefault("pending", [])
    state.setdefault("history", [])
    state.setdefault("metrics", {})
    state["meta"].setdefault("created_at", now)

    # --- RL-Hedge policy registry (champion weights as prior; enabled only for promoted cells) ---
    enabled_cells = set(DB.kv_get(conn, "rl_enabled_cells", []))
    policy_map = DB.load_all_rl_policies(conn)
    policy_changed = False
    for cadence in ("1m", "1h"):
        for hz, art in arts[cadence].items():
            want_enabled = f"{cadence}:{hz}" in enabled_cells
            for sym, meta in art["meta"].items():
                key = (sym, hz)
                if key not in policy_map:
                    policy_map[key] = DB.ensure_rl_policy(conn, sym, cadence, hz, meta["coef"], enabled=want_enabled)
                    policy_changed = True
                elif bool(policy_map[key].get("enabled")) != want_enabled:
                    policy_map[key]["enabled"] = want_enabled
                    DB.upsert_rl_policy(conn, policy_map[key])
                    policy_changed = True
    if policy_changed:
        conn.commit()

    # --- Market, derivatives and order-book snapshots ---
    from concurrent.futures import ThreadPoolExecutor, as_completed
    mark = fetch_market_snapshot(SYMBOLS)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps({
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "updated_at_ms": now, "source": mark.get("source"),
        "fng": mark.get("fng"), "tickers": mark.get("tickers"),
        "funding": mark.get("funding"), "okx": mark.get("okx"),
        "universe": [{"symbol": s, "name": COIN_META[s][0], "base": COIN_META[s][1]} for s in SYMBOLS],
    }, separators=(",", ":")), encoding="utf-8")

    deriv, books = {}, {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        fd = {ex.submit(fetch_derivatives_snapshot, s): s for s in SECOND_SYMBOLS}
        fb = {ex.submit(fetch_orderbook_snapshot, s): s for s in SYMBOLS}
        for fut in as_completed(fd):
            try:
                deriv[fd[fut]] = fut.result()
            except Exception:
                pass
        for fut in as_completed(fb):
            try:
                books[fb[fut]] = fut.result()
            except Exception:
                pass
    for sym, d in deriv.items():
        fr = ((mark.get("funding") or {}).get(sym) or {}).get("fundingRate")
        if fr is not None:
            d["funding_rate"] = fr
    DB.save_derivatives_snapshots(conn, now, deriv)
    DB.save_orderbook_snapshots(conn, now, books)
    conn.commit()

    all_new = []
    ok_symbols = 0
    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(predict_symbol, sym, arts, mark, None, now, policy_map): sym for sym in SYMBOLS}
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
    hist_keys = {(h["symbol"], h["hz"], h.get("issued_at", 0) // snapshot_bucket(h["hz"])) for h in history}
    pending_keys = {(p["symbol"], p["hz"], p["issued_at"] // snapshot_bucket(p["hz"])) for p in pending}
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

    # --- Resolve matured cohorts against exact historical closes ---
    now2 = now_ms()
    due = [p for p in pending if p["resolves_at"] <= now2]
    still_pending = [p for p in pending if p["resolves_at"] > now2]
    due_groups = {}
    for p in due:
        interval = "1m" if p["horizon_seconds"] < 259200 else "1h"
        due_groups.setdefault((p["symbol"], interval), []).append(p)
    newly_resolved = []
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
                history.extend(rows); newly_resolved.extend(rows); unresolved_due.extend(left)
            except Exception as exc:
                print(f"  [warn] resolution: {exc}", flush=True)
    pending = still_pending + unresolved_due
    history.sort(key=lambda r: (r.get("resolves_at", 0), r["symbol"], r["hz"]))
    resolved_count = len(newly_resolved)

    # --- Compute metrics on the complete ledger, persist, update RL policies ---
    metrics_all = compute_live_metrics(history)
    now_iso = datetime.now(timezone.utc).isoformat()
    state["metrics"] = metrics_all
    state["version"] = "1.1"
    state["updated_at"] = now_iso
    state["updated_at_ms"] = now2
    state["meta"]["cycles"] = int(state["meta"].get("cycles", 0)) + 1
    state["meta"]["last_cycle_seconds"] = round(time.time() - t0, 2)
    state["meta"]["symbols_ok"] = ok_symbols
    state["meta"]["new_snapshots"] = added
    state["meta"]["new_forecasts"] = len(all_new)
    state["meta"]["resolved_this_cycle"] = resolved_count
    state["meta"]["pending"] = len(pending)
    state["meta"]["history"] = len(history)
    state["meta"]["exchange"] = all_new[0]["exchange"] if all_new else "n/a"
    state["meta"]["horizons_server"] = [h for h in ALL_HORIZONS if h not in ("5s", "10s", "15s", "30s", "60s")]
    state["meta"]["storage"] = "SQLite + exported JSON"
    current_model = "v1.1-rl" if enabled_cells else "v1.0"
    state["meta"]["model_version"] = current_model

    DB.save_latest(conn, state["latest"], now2)
    for rec in pending:
        DB.save_prediction(conn, rec, role="live_snapshot", now=now2)
    to_save_hist = history if not from_db else newly_resolved
    for rec in to_save_hist:
        DB.save_prediction(conn, rec, role="live_snapshot", now=now2)
    conn.commit()
    DB.rebuild_paper_trades(conn, role="live_snapshot", mode="live", threshold=0.60, cost=COST)
    for hz, m in metrics_all.items():
        if m.get("metrics", {}).get("n", 0) > 0:
            DB.record_equity_snapshot(conn, now2, current_model, hz, m["metrics"], m.get("paper", {}), mode="live")
    rl_updated = DB.apply_new_resolutions_to_rl(conn, current_model)
    state["meta"]["rl"] = {
        "enabled_cells": sorted(enabled_cells), "policies": len(policy_map),
        "policy_updates_total": DB.kv_get(conn, "rl_updates_total", 0) + rl_updated,
        "policy_updates_last_cycle": rl_updated,
    }
    DB.kv_set(conn, "rl_updates_total", state["meta"]["rl"]["policy_updates_total"])
    DB.kv_set(conn, "live_meta", state["meta"])
    DB.kv_set(conn, "last_live_cycle_at", now2)
    conn.commit()
    try:
        state["meta"]["db_counts"] = DB.db_summary(conn)["tables"]
    except Exception:
        pass

    # --- Export bounded JSON for the static dashboard (DB keeps the full ledger) ---
    full_history_count = len(history)
    export_pending = sorted(pending, key=lambda r: (r.get("resolves_at", 0), r["symbol"], r["hz"]))[:PENDING_EXPORT_CAP]
    state["pending"] = export_pending
    state["history"] = history[-HISTORY_CAP:]
    state["meta"]["pending_total"] = len(pending)
    state["meta"]["history_total"] = full_history_count
    LIVE_PATH.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
    conn.close()

    print(f"[live] cycle done in {time.time()-t0:.1f}s | ok={ok_symbols} new={len(all_new)} "
          f"snapshots+={added} pending={len(pending)} resolved+={resolved_count} history={full_history_count} "
          f"rl_updates+={rl_updated}", flush=True)
    with_hist = [(hz, m["metrics"]["n"], round(m["metrics"]["accuracy"], 4))
                 for hz, m in metrics_all.items() if m.get("metrics", {}).get("n", 0) > 0]
    print("[live] resolved metrics:", with_hist, flush=True)
    return state


if __name__ == "__main__":
    try:
        run_cycle()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
