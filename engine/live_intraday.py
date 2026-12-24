"""Fast 1-minute live paper-trading loop for intraday horizons.

Focuses on 1m, 5m and 15m forecasts across all 20 coins (the full 5-minute cycle
handles 30m..7d plus market/derivatives/order-book snapshots and JSON export).
Runs every minute via the AETHER Intraday Loop scheduled task, stores directly
into SQLite, resolves matured forecasts against exact closing candles and
updates the RL-Hedge policy state from every realized outcome. A lock file
prevents overlapping intraday runs.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import db as DB  # noqa: E402
from engine.config import COIN_META, DOCS_DATA, ROOT, SYMBOLS  # noqa: E402
from engine.exchange import fetch_close_range, fetch_latest_klines  # noqa: E402
from engine.live_cycle import (  # noqa: E402
    COST, forecast_from_df, load_artifacts, now_ms, snapshot_bucket,
)

INTRA_HZ = {"1m", "5m", "15m"}
LOCK_PATH = ROOT / "data" / "live_intraday.lock"


def _snapshot_cache():
    p = DOCS_DATA / "market_cache.json"
    if p.exists():
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            return {"fng": j.get("fng"), "funding": j.get("funding")}
        except Exception:
            pass
    return {}


def _ensure_policies(conn, arts, policies, enabled_cells):
    changed = False
    for hz, art in arts["1m"].items():
        want = "1m:" + hz in enabled_cells
        for sym, meta in art["meta"].items():
            key = (sym, hz)
            if key not in policies:
                policies[key] = DB.ensure_rl_policy(conn, sym, "1m", hz, meta["coef"], enabled=want)
                changed = True
            elif bool(policies[key].get("enabled")) != want:
                policies[key]["enabled"] = want
                DB.upsert_rl_policy(conn, policies[key]); changed = True
    if changed:
        conn.commit()


def run_intraday_cycle():
    if LOCK_PATH.exists() and (time.time() - LOCK_PATH.stat().st_mtime) < 75:
        print("[intraday] previous run still active; skipping", flush=True)
        return None
    LOCK_PATH.write_text(str(int(time.time() * 1000)), encoding="utf-8")
    t0 = time.time()
    try:
        conn = DB.connect(); DB.init_db(conn)
        now = now_ms()
        arts = load_artifacts()
        arts1 = {"1m": {hz: art for hz, art in arts["1m"].items() if hz in INTRA_HZ}}
        enabled_cells = set(DB.kv_get(conn, "rl_enabled_cells", []))
        policies = DB.load_all_rl_policies(conn)
        _ensure_policies(conn, arts1, policies, enabled_cells)
        snap = _snapshot_cache()
        pending = DB.load_pending_for(conn, list(INTRA_HZ))
        existing = {(r["symbol"], r["hz"], r["issued_at"]) for r in pending}
        # Also protect against re-issuing a snapshot that resolved within the last two minutes.
        for r in conn.execute("SELECT symbol, hz, issued_at FROM predictions WHERE role='live_snapshot' AND issued_at >= ?", (now - 1_500_000,)):
            existing.add((r["symbol"], r["hz"], r["issued_at"]))

        def fetch_predict(sym):
            try:
                df, ex = fetch_latest_klines(sym, "1m", 1600, None)
                recs, _ = forecast_from_df(sym, "1m", "1m", df, ex, arts1["1m"], snap, policies, now,
                                           hz_filter=INTRA_HZ)
                return sym, recs
            except Exception as exc:
                return sym, []

        results, ok = {}, 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(fetch_predict, s) for s in SYMBOLS]
            for fut in as_completed(futs):
                try:
                    sym, recs = fut.result(); results[sym] = recs
                    if recs:
                        ok += 1
                except Exception:
                    pass
        added_recs, added_pending = [], []
        for sym in SYMBOLS:
            for rec in results.get(sym, []):
                key = (rec["symbol"], rec["hz"], rec["issued_at"])
                if key in existing:
                    continue
                existing.add(key)
                item = dict(rec); item["bucket"] = snapshot_bucket(rec["hz"])
                added_recs.append(item); added_pending.append(item)
        pending_all = pending + added_pending
        now2 = now_ms()
        due = [p for p in pending_all if p["resolves_at"] <= now2]
        still = [p for p in pending_all if p["resolves_at"] > now2]
        by_sym = {}
        for p in due:
            by_sym.setdefault(p["symbol"], []).append(p)
        newly_resolved, left = [], []

        def resolve_sym(sym, group):
            targets = [p["resolves_at"] - 60_000 for p in group]
            close_map, src = fetch_close_range(sym, "1m", min(targets), max(targets),
                                               prefer=group[0].get("exchange", "Binance"))
            rows, hold = [], []
            for p in group:
                px = close_map.get(p["resolves_at"] - 60_000)
                if px is None:
                    hold.append(p); continue
                outcome = "UP" if px > p["issued_price"] else "DOWN"
                r = dict(p)
                r["resolved_at"] = p["resolves_at"]; r["resolve_price"] = round(float(px), 8)
                r["outcome"] = outcome; r["correct"] = bool(outcome == p["direction"])
                r["actual_return"] = float(px / p["issued_price"] - 1.0); r["resolve_source"] = src
                rows.append(r)
            return rows, hold

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(resolve_sym, s, g) for s, g in by_sym.items()]
            for fut in as_completed(futs):
                try:
                    rows, hold = fut.result()
                    newly_resolved.extend(rows); left.extend(hold)
                except Exception:
                    pass
        # Persist latest, newly issued snapshots and newly resolved rows.
        latest_new = {}
        for rec in added_recs:
            latest_new.setdefault(rec["symbol"], {})[rec["hz"]] = rec
        if latest_new:
            DB.save_latest(conn, latest_new, now2)
        for rec in added_pending:
            DB.save_prediction(conn, rec, role="live_snapshot", now=now2)
        for rec in newly_resolved:
            DB.save_prediction(conn, rec, role="live_snapshot", now=now2)
        conn.commit()
        rl_updates = DB.apply_new_resolutions_to_rl(conn)
        DB.kv_set(conn, "last_intraday_at", now2)
        conn.commit()
        conn.close()
        print(f"[intraday] {datetime.now(timezone.utc).isoformat()} done in {time.time()-t0:.1f}s "
              f"ok={ok}/20 new={len(added_pending)} resolved={len(newly_resolved)} rl_updates={rl_updates}", flush=True)
        return {"new": len(added_pending), "resolved": len(newly_resolved), "rl_updates": rl_updates}
    finally:
        try:
            if LOCK_PATH.exists():
                LOCK_PATH.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        run_intraday_cycle()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
