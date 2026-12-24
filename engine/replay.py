"""Post-snapshot shadow replay paper-trading ledger.

All models were trained on data through 2026-12-22. This module fetches 1-minute
candles after that snapshot (2026-12-23 onward), computes causal features, and
replays the frozen champion Deep Ensemble every 15 minutes for all 20 coins and
the ten 1m-cadence horizons (1m..24h). Every prediction is stored in SQLite
(role='replay') and scored against the actual later close. Clearly labelled as
shadow replay, not live paper trading; it complements the live ledger with a
large out-of-snapshot sample and never touches the original test metrics.
"""
from __future__ import annotations

import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import db as DB  # noqa: E402
from engine.config import ARTIFACTS, CADENCE_SECONDS, DATA_PROCESSED, DOCS_DATA, HORIZONS, SYMBOLS  # noqa: E402
from engine.data_pipeline import fetch_macro  # noqa: E402
from engine.features import compute_features  # noqa: E402
from engine.models import apply_meta, sigmoid  # noqa: E402

BINANCE = "https://api.binance.com"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base", "taker_buy_quote"]
STEP_MINUTES = 15
COST = 0.0024
SNAP_MS = 1797984000000  # 2026-12-23 00:00 UTC: first minute after training data snapshot


def _norm_t(v):
    v = pd.to_numeric(v, errors="coerce").astype("int64")
    if len(v) and int(v.iloc[len(v) // 2]) > 10**14:
        v = v // 1000
    return v


def fetch_range(session, symbol, start_ms, end_ms, interval="1m"):
    rows = []
    cursor = int(start_ms)
    step = 60_000 if interval == "1m" else 3_600_000
    while cursor < end_ms:
        r = session.get(f"{BINANCE}/api/v3/klines", params={
            "symbol": symbol, "interval": interval, "startTime": cursor, "endTime": int(end_ms), "limit": 1000
        }, timeout=25)
        if r.status_code != 200:
            raise RuntimeError(f"klines {symbol} HTTP {r.status_code}")
        data = r.json()
        if not data:
            break
        rows.extend(data)
        last = int(data[-1][0])
        if last > 10**14:
            last //= 1000
        nxt = last + step
        if nxt <= cursor or len(data) < 1000:
            break
        cursor = nxt
        time.sleep(0.04)
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows).iloc[:, :11]
    df.columns = COLS
    df["open_time"] = _norm_t(df["open_time"]); df["close_time"] = _norm_t(df["close_time"])
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["trades"] = pd.to_numeric(df["trades"], errors="coerce").fillna(0).astype("int64")
    return df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)


def _expert_logits(art, X):
    cols = []
    for nm in art["expert_order"]:
        m = art["experts"][nm]
        if nm in ("QAI", "MLP", "CLM"):
            cols.append(m.decision(X[:, art["core_idx"]]))
        elif nm == "TSM":
            cols.append(m.decision(X[:, art["tsm_idx"]]))
        elif nm == "CFE":
            cols.append(m.decision(X[:, art["cfe_idx"]]))
        elif nm == "BSE":
            cols.append(m.decision(X[:, art["bse_idx"]]))
        else:
            cols.append(m.decision(X))
    return np.stack(cols, axis=1).astype(np.float32)


def _calc_metrics(p, y):
    p = np.asarray(p, float); y = np.asarray(y, int)
    pred = (p >= 0.5).astype(int); n = len(y)
    acc = float((pred == y).mean())
    up = y == 1; nu = int(up.sum()); nd = n - nu; ur = nu / n if n else 0.0
    base = max(ur, 1 - ur)
    ru = float((pred[up] == 1).mean()) if nu else 0.5
    rd = float((pred[~up] == 0).mean()) if nd else 0.5
    bal = 0.5 * (ru + rd)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"n": n, "accuracy": acc, "up_rate": ur, "majority_baseline": base,
            "skill_vs_majority": acc - base, "balanced_accuracy": bal,
            "balanced_edge": bal - 0.5, "brier": float(np.mean((pc - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))}


def run_replay(db_path=None, step_minutes=STEP_MINUTES, refresh_macro=True):
    t0 = time.time()
    now_ms = int(time.time() * 1000) - 60_000  # require closed candles
    conn = DB.connect(db_path); DB.init_db(conn)
    run_id = "RP-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(f"[replay] {run_id} fetching post-snapshot 1m candles...", flush=True)
    if refresh_macro:
        try:
            fetch_macro(SYMBOLS)
        except Exception as exc:
            print("[replay] macro refresh warning:", exc, flush=True)
    session = requests.Session(); session.headers["User-Agent"] = "AetherMarkets-replay/1.0"
    arts = {hz: joblib.load(ARTIFACTS / "models" / "1m" / f"{hz}.joblib") for hz in [h for h, _ in HORIZONS["1m"]]}
    hz_bars = {h: bars for h, bars in HORIZONS["1m"]}
    conn.execute("DELETE FROM predictions WHERE role='replay'")
    conn.commit()
    n_forecasts = 0; n_resolved = 0; window_start = None; window_end = None; ok_symbols = 0
    for sym in SYMBOLS:
        try:
            if (DATA_PROCESSED / "klines_1m" / f"{sym}.parquet").exists():
                hist = pd.read_parquet(DATA_PROCESSED / "klines_1m" / f"{sym}.parquet")
                hist = hist[hist["open_time"] < SNAP_MS].tail(1600).reset_index(drop=True)
            else:
                # Cloud runner without processed history: fetch warm-up candles from the public API.
                hist = fetch_range(session, sym, SNAP_MS - 1600 * 60_000, SNAP_MS, "1m")
                hist = hist[hist["open_time"] < SNAP_MS].tail(1600).reset_index(drop=True)
            new = fetch_range(session, sym, SNAP_MS, now_ms, "1m")
            if new.empty:
                continue
            new = new[new["open_time"] + 60_000 <= now_ms]
            df = pd.concat([hist[COLS], new[COLS]], ignore_index=True).drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
            df["symbol"] = sym
            names, X = compute_features(df, "1m")
            ot = df["open_time"].to_numpy("int64"); close = df["close"].to_numpy(float)
            row_by_close = {int(ot[i] + 60_000): i for i in range(len(df))}
            first_issue = int(math.ceil((SNAP_MS + 60_000) / (step_minutes * 60_000)) * step_minutes * 60_000)
            if window_start is None:
                window_start = first_issue
            issues = list(range(first_issue, now_ms, step_minutes * 60_000))
            dec_rows = [(t, row_by_close.get(t)) for t in issues if row_by_close.get(t) is not None]
            if not dec_rows:
                continue
            issue_ts = np.asarray([t for t, _ in dec_rows], dtype=np.int64)
            row_idx = np.asarray([i for _, i in dec_rows], dtype=np.int64)
            Xdec = X[row_idx]
            ok_symbols += 1
            for hz, hbars in hz_bars.items():
                art = arts[hz]
                meta = art["meta"].get(sym)
                if meta is None:
                    continue
                logits = _expert_logits(art, Xdec)
                p = sigmoid(apply_meta(meta, logits, None).astype(np.float64))
                res_ms = issue_ts + hbars * 60_000
                for j, t in enumerate(issue_ts):
                    rt = int(res_ms[j])
                    ri = row_by_close.get(rt)
                    if ri is None:
                        continue
                    ip = float(close[row_idx[j]]); rp = float(close[ri])
                    if not (ip > 0 and rp > 0):
                        continue
                    outcome = "UP" if rp > ip else "DOWN"
                    pj = float(p[j]); direction = "UP" if pj >= 0.5 else "DOWN"
                    rec = {
                        "id": f"replay-{sym}-{hz}-{int(t)}", "symbol": sym, "hz": hz, "cadence": "1m",
                        "horizon_seconds": hbars * 60, "issued_at": int(t), "resolves_at": rt,
                        "issued_price": ip, "p_up": round(pj, 5), "p_static": round(pj, 5),
                        "direction": direction, "confidence": round(max(pj, 1 - pj), 5),
                        "model": "AETHER Deep Ensemble v1.0 (shadow replay)", "model_version": "v1.0-replay",
                        "exchange": "Binance", "resolved_at": rt, "resolve_price": round(rp, 8),
                        "outcome": outcome, "correct": outcome == direction,
                        "actual_return": float(rp / ip - 1.0), "resolve_source": "replay_binance_1m",
                    }
                    DB.save_prediction(conn, rec, role="replay", now=now_ms)
                    n_forecasts += 1; n_resolved += 1
                conn.commit()
            print(f"[replay] {sym} bars={len(df)} new={len(new)} issues={len(issue_ts)} elapsed={time.time()-t0:.0f}s", flush=True)
        except Exception as exc:
            print(f"[replay] {sym} skipped: {exc}", flush=True)
            conn.rollback()
            continue
    if window_end is None:
        window_end = now_ms
    # metrics per horizon from DB
    per_hz = {}
    for hz in [h for h, _ in HORIZONS["1m"]]:
        rows = conn.execute("SELECT p_up, outcome, actual_return, issued_price, resolve_price FROM predictions WHERE role='replay' AND hz=? AND status='resolved'", (hz,)).fetchall()
        if not rows:
            continue
        p = np.asarray([r["p_up"] for r in rows], float)
        y = np.asarray([1 if r["outcome"] == "UP" else 0 for r in rows], int)
        per_hz[hz] = _calc_metrics(p, y)
    DB.rebuild_paper_trades(conn, role="replay", mode="replay", threshold=0.60, cost=COST)
    paper = DB.paper_summary_from_trades(conn, "replay")
    summary = {"run_id": run_id, "window_start": int(window_start or SNAP_MS), "window_end": int(now_ms),
               "step_minutes": int(step_minutes), "n_forecasts": n_forecasts, "n_resolved": n_resolved,
               "symbols_ok": ok_symbols, "per_hz": per_hz, "paper": paper, "cost_bps": COST * 1e4,
               "threshold": 0.60, "label": "post-snapshot shadow replay (not live)",
               "snapshot_end_ms": SNAP_MS, "seconds": round(time.time() - t0, 1)}
    DB.save_replay_run(conn, run_id, int(time.time() * 1000), int(window_start or SNAP_MS), int(now_ms),
                       step_minutes, n_forecasts, n_resolved, summary)
    DB.kv_set(conn, "last_replay_at", int(time.time() * 1000))
    DB.kv_set(conn, "last_replay_summary", summary)
    conn.commit(); conn.close()
    print(f"[replay] DONE {n_forecasts:,} resolved forecasts in {time.time()-t0:.1f}s | hz=" +
          ", ".join(f"{h}:{v['n']}@{v['accuracy']*100:.1f}%/{v['balanced_accuracy']*100:.1f}%bal" for h, v in per_hz.items()), flush=True)
    return summary


if __name__ == "__main__":
    run_replay()
