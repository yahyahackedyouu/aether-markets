"""SQLite persistence for AETHER Markets.

The database is the durable system of record for live forecasts, resolutions,
paper trades, research hypotheses, champion-challenger retrain events, RL-Hedge
allocator policies, derivatives/order-book snapshots and shadow-replay runs.
Dashboard JSON artifacts are exported from the same state each cycle.

Path: data/aether.db (override with AETHER_DB_PATH). WAL mode is enabled.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

from .config import COIN_META, DATA_PROCESSED, ROOT
from . import rl

DB_PATH = Path(os.environ.get("AETHER_DB_PATH", str(ROOT / "data" / "aether.db")))
SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
  key TEXT PRIMARY KEY, value TEXT, updated_at INTEGER
);
CREATE TABLE IF NOT EXISTS live_latest (
  symbol TEXT NOT NULL, hz TEXT NOT NULL, issued_at INTEGER, payload_json TEXT NOT NULL,
  updated_at INTEGER, PRIMARY KEY (symbol, hz)
);
CREATE TABLE IF NOT EXISTS predictions (
  id TEXT PRIMARY KEY, role TEXT NOT NULL DEFAULT 'live_snapshot',
  symbol TEXT NOT NULL, hz TEXT NOT NULL, cadence TEXT, horizon_seconds INTEGER,
  issued_at INTEGER, resolves_at INTEGER, issued_price REAL, p_up REAL, p_static REAL,
  p_rl_shadow REAL,
  direction TEXT, confidence REAL, model_version TEXT, exchange TEXT, sigma_move_bps REAL,
  scaled_logits_json TEXT, drivers_json TEXT, regime_json TEXT, experts_json TEXT,
  bucket INTEGER, status TEXT NOT NULL DEFAULT 'pending',
  resolve_price REAL, outcome TEXT, correct INTEGER, actual_return REAL,
  resolved_at INTEGER, resolve_source TEXT,
  rl_weights_json TEXT, rl_updates INTEGER, rl_applied INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER, updated_at INTEGER
);
CREATE INDEX IF NOT EXISTS idx_pred_role_status ON predictions(role, status, resolves_at);
CREATE INDEX IF NOT EXISTS idx_pred_sym_hz ON predictions(symbol, hz, issued_at);
CREATE TABLE IF NOT EXISTS paper_trades (
  trade_id TEXT PRIMARY KEY, prediction_id TEXT, mode TEXT NOT NULL,
  symbol TEXT, hz TEXT, issued_at INTEGER, resolves_at INTEGER, side INTEGER,
  confidence REAL, entry_price REAL, exit_price REAL, gross_return REAL, cost REAL,
  net_return REAL, threshold REAL, model_version TEXT, created_at INTEGER
);
CREATE INDEX IF NOT EXISTS idx_trades_mode_hz ON paper_trades(mode, hz, resolves_at);
CREATE TABLE IF NOT EXISTS equity_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, model_version TEXT, hz TEXT,
  mode TEXT, threshold REAL, n_resolved INTEGER, n_trades INTEGER, accuracy REAL,
  balanced_accuracy REAL, brier REAL, paper_total_net_pct REAL, paper_equity REAL,
  UNIQUE(ts, model_version, hz, mode)
);
CREATE TABLE IF NOT EXISTS research_runs (
  run_id TEXT PRIMARY KEY, created_at INTEGER, trigger TEXT, cadence TEXT,
  n_hypotheses INTEGER, n_supported INTEGER, n_not_supported INTEGER, summary_json TEXT
);
CREATE TABLE IF NOT EXISTS hypotheses (
  run_id TEXT, id TEXT, family TEXT, hypothesis TEXT, scope TEXT, n INTEGER,
  metric_label TEXT, metric_value REAL, p_value REAL, q_value REAL, verdict TEXT,
  extra_json TEXT, created_at INTEGER, PRIMARY KEY (run_id, id)
);
CREATE INDEX IF NOT EXISTS idx_hyp_family ON hypotheses(family, created_at);
CREATE TABLE IF NOT EXISTS retrain_events (
  run_id TEXT, event_id TEXT, created_at INTEGER, cadence TEXT, hz TEXT,
  challenger TEXT, baseline_logloss REAL, challenger_logloss REAL,
  baseline_acc REAL, challenger_acc REAL, n_eval INTEGER, decision TEXT,
  reason TEXT, metrics_json TEXT, source TEXT DEFAULT 'validation_walkforward',
  PRIMARY KEY (run_id, event_id)
);
CREATE TABLE IF NOT EXISTS model_registry (
  model_version TEXT, cadence TEXT, hz TEXT, symbol TEXT, status TEXT,
  updated_at INTEGER, metrics_json TEXT, notes TEXT,
  PRIMARY KEY (model_version, cadence, hz, symbol)
);
CREATE TABLE IF NOT EXISTS rl_policies (
  symbol TEXT, cadence TEXT, hz TEXT, model_version TEXT,
  prior_json TEXT, weights_json TEXT, loss_sums_json TEXT,
  n_updates INTEGER DEFAULT 0, enabled INTEGER DEFAULT 0, updated_at INTEGER,
  PRIMARY KEY (symbol, cadence, hz)
);
CREATE TABLE IF NOT EXISTS derivatives_snapshots (
  ts INTEGER, symbol TEXT, open_interest REAL, oi_value REAL,
  long_short_ratio REAL, top_account_long REAL, top_position_ratio REAL,
  taker_ratio REAL, global_long_short REAL, funding_rate REAL,
  PRIMARY KEY (ts, symbol)
);
CREATE TABLE IF NOT EXISTS orderbook_snapshots (
  ts INTEGER, symbol TEXT, bid_qty REAL, ask_qty REAL, imbalance REAL,
  notional_imbalance REAL, spread_bps REAL, best_bid REAL, best_ask REAL,
  PRIMARY KEY (ts, symbol)
);
CREATE TABLE IF NOT EXISTS replay_runs (
  run_id TEXT PRIMARY KEY, created_at INTEGER, window_start INTEGER, window_end INTEGER,
  step_minutes INTEGER, n_forecasts INTEGER, n_resolved INTEGER, summary_json TEXT
);
"""


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    p = Path(path) if path else DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=45.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=45000")
    return conn


def _ensure_column(conn, table: str, col: str, decl: str):
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    # Lightweight forward migrations for existing runtime ledgers.
    _ensure_column(conn, "predictions", "p_rl_shadow", "REAL")
    _ensure_column(conn, "retrain_events", "source", "TEXT DEFAULT 'validation_walkforward'")
    conn.execute("INSERT OR IGNORE INTO kv(key, value, updated_at) VALUES ('schema_version', ?, ?)",
                 (str(SCHEMA_VERSION), int(time.time() * 1000)))
    conn.commit()


def kv_set(conn, key, value):
    conn.execute("INSERT INTO kv(key, value, updated_at) VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                 (key, json.dumps(value, separators=(",", ":")), int(time.time() * 1000)))


def kv_get(conn, key, default=None):
    r = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    if not r:
        return default
    try:
        return json.loads(r["value"])
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Prediction serialization
# ---------------------------------------------------------------------------
def _dumps(obj):
    return json.dumps(obj, separators=(",", ":")) if obj is not None else None


def _loads(s):
    if s is None:
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _pred_to_params(rec: dict, role: str, now: int):
    resolved = rec.get("resolved_at") is not None or rec.get("outcome") is not None
    status = "resolved" if resolved else "pending"
    actual_return = rec.get("actual_return")
    if actual_return is None and resolved and rec.get("resolve_price") and rec.get("issued_price"):
        actual_return = float(rec["resolve_price"]) / float(rec["issued_price"]) - 1.0
    correct = rec.get("correct")
    if correct is not None:
        correct = 1 if correct else 0
    return {
        "id": rec.get("id") or f"{role}-{rec.get('symbol')}-{rec.get('hz')}-{rec.get('issued_at')}",
        "role": role, "symbol": rec.get("symbol"), "hz": rec.get("hz"),
        "cadence": rec.get("cadence") or rec.get("bucket_cadence"),
        "horizon_seconds": rec.get("horizon_seconds"), "issued_at": rec.get("issued_at"),
        "resolves_at": rec.get("resolves_at"), "issued_price": rec.get("issued_price"),
        "p_up": rec.get("p_up"), "p_static": rec.get("p_static"), "p_rl_shadow": rec.get("p_rl_shadow"),
        "direction": rec.get("direction"), "confidence": rec.get("confidence"),
        "model_version": rec.get("model_version") or rec.get("model") or "v1.0",
        "exchange": rec.get("exchange"), "sigma_move_bps": rec.get("sigma_move_bps"),
        "scaled_logits_json": _dumps(rec.get("scaled_logits")),
        "drivers_json": _dumps(rec.get("drivers")), "regime_json": _dumps(rec.get("regime")),
        "experts_json": _dumps(rec.get("experts")),
        "bucket": rec.get("bucket"), "status": status,
        "resolve_price": rec.get("resolve_price"), "outcome": rec.get("outcome"),
        "correct": correct, "actual_return": actual_return,
        "resolved_at": rec.get("resolved_at"), "resolve_source": rec.get("resolve_source"),
        "rl_weights_json": _dumps(rec.get("rl_weights")), "rl_updates": rec.get("rl_updates"),
        "created_at": now, "updated_at": now,
    }


PRED_COLS = [
    "id", "role", "symbol", "hz", "cadence", "horizon_seconds", "issued_at", "resolves_at",
    "issued_price", "p_up", "p_static", "p_rl_shadow", "direction", "confidence", "model_version", "exchange",
    "sigma_move_bps", "scaled_logits_json", "drivers_json", "regime_json", "experts_json",
    "bucket", "status", "resolve_price", "outcome", "correct", "actual_return", "resolved_at",
    "resolve_source", "rl_weights_json", "rl_updates", "created_at", "updated_at",
]


def save_prediction(conn, rec: dict, role: str = "live_snapshot", now: int | None = None, commit: bool = False):
    now = now or int(time.time() * 1000)
    p = _pred_to_params(rec, role, now)
    # Preserve rl_applied flag on conflict; reset to 0 only if the record just resolved with fresh logits
    existing = conn.execute("SELECT rl_applied, status FROM predictions WHERE id=?", (p["id"],)).fetchone()
    p["rl_applied"] = 0
    if existing is not None and existing["status"] == "resolved":
        p["rl_applied"] = existing["rl_applied"]
    cols = PRED_COLS + ["rl_applied"]
    vals = [p[c] for c in PRED_COLS] + [p["rl_applied"]]
    q = f"INSERT INTO predictions({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) ON CONFLICT(id) DO UPDATE SET " + \
        ",".join(f"{c}=excluded.{c}" for c in cols if c not in ("id", "created_at"))
    conn.execute(q, vals)
    if commit:
        conn.commit()
    return p["id"]


def row_to_pred(row: sqlite3.Row) -> dict:
    d = dict(row)
    sym = d.get("symbol")
    if sym in COIN_META:
        d["name"], d["base"] = COIN_META[sym]
    d["model"] = d.get("model_version") or "v1.0"
    d["scaled_logits"] = _loads(d.pop("scaled_logits_json", None))
    d["drivers"] = _loads(d.pop("drivers_json", None)) or []
    d["regime"] = _loads(d.pop("regime_json", None)) or {}
    d["experts"] = _loads(d.pop("experts_json", None))
    d["rl_weights"] = _loads(d.pop("rl_weights_json", None))
    for k in ("created_at", "updated_at", "role", "rl_applied", "status"):
        d.pop(k, None)
    if d.get("correct") is not None:
        d["correct"] = bool(d["correct"])
    return d


def load_live_state(conn) -> dict | None:
    any_live = conn.execute("SELECT 1 FROM live_latest LIMIT 1").fetchone()
    any_hist = conn.execute("SELECT 1 FROM predictions WHERE role='live_snapshot' LIMIT 1").fetchone()
    if not any_live and not any_hist:
        return None
    latest = {}
    for r in conn.execute("SELECT symbol, hz, payload_json FROM live_latest"):
        rec = _loads(r["payload_json"])
        if rec:
            latest.setdefault(r["symbol"], {})[r["hz"]] = rec
    pending = [row_to_pred(r) for r in conn.execute(
        "SELECT * FROM predictions WHERE role='live_snapshot' AND status='pending' ORDER BY issued_at")]
    history = [row_to_pred(r) for r in conn.execute(
        "SELECT * FROM predictions WHERE role='live_snapshot' AND status='resolved' ORDER BY resolves_at")]
    return {"latest": latest, "pending": pending, "history": history}


def load_pending_for(conn, hzs):
    qs = ",".join("?" * len(hzs))
    return [row_to_pred(r) for r in conn.execute(
        f"SELECT * FROM predictions WHERE role='live_snapshot' AND status='pending' AND hz IN ({qs}) ORDER BY issued_at", tuple(hzs))]


def prediction_exists(conn, pid: str) -> bool:
    return conn.execute("SELECT 1 FROM predictions WHERE id=? LIMIT 1", (pid,)).fetchone() is not None


def save_latest(conn, latest: dict, now: int):
    for sym, hzmap in latest.items():
        for hz, rec in hzmap.items():
            conn.execute("INSERT INTO live_latest(symbol, hz, issued_at, payload_json, updated_at) VALUES (?,?,?,?,?) "
                         "ON CONFLICT(symbol, hz) DO UPDATE SET issued_at=excluded.issued_at, payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                         (sym, hz, rec.get("issued_at"), _dumps(rec), now))


# ---------------------------------------------------------------------------
# RL policy persistence
# ---------------------------------------------------------------------------
def ensure_rl_policy(conn, symbol, cadence, hz, prior, enabled=False, commit=False):
    prior = [float(x) for x in prior]
    r = conn.execute("SELECT * FROM rl_policies WHERE symbol=? AND cadence=? AND hz=?", (symbol, cadence, hz)).fetchone()
    if r:
        return row_to_policy(r)
    pol = {"symbol": symbol, "cadence": cadence, "hz": hz, "model_version": "v1.1-rl",
           "prior": prior, "weights": prior[:], "loss_sums": [0.0] * len(prior),
           "n_updates": 0, "enabled": 1 if enabled else 0}
    upsert_rl_policy(conn, pol, commit=commit)
    return pol


def row_to_policy(row):
    return {
        "symbol": row["symbol"], "cadence": row["cadence"], "hz": row["hz"],
        "model_version": row["model_version"] or "v1.1-rl",
        "prior": _loads(row["prior_json"]) or [], "weights": _loads(row["weights_json"]) or [],
        "loss_sums": _loads(row["loss_sums_json"]) or [], "n_updates": row["n_updates"] or 0,
        "enabled": bool(row["enabled"]),
    }


def upsert_rl_policy(conn, pol: dict, commit: bool = False):
    conn.execute(
        "INSERT INTO rl_policies(symbol, cadence, hz, model_version, prior_json, weights_json, loss_sums_json, n_updates, enabled, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(symbol, cadence, hz) DO UPDATE SET "
        "model_version=excluded.model_version, prior_json=excluded.prior_json, weights_json=excluded.weights_json, "
        "loss_sums_json=excluded.loss_sums_json, n_updates=excluded.n_updates, enabled=excluded.enabled, updated_at=excluded.updated_at",
        (pol["symbol"], pol["cadence"], pol["hz"], pol.get("model_version", "v1.1-rl"),
         _dumps([float(x) for x in pol["prior"]]), _dumps([float(x) for x in pol["weights"]]),
         _dumps([float(x) for x in pol["loss_sums"]]), int(pol["n_updates"]),
         1 if pol.get("enabled") else 0, int(time.time() * 1000)))
    if commit:
        conn.commit()


def load_all_rl_policies(conn) -> dict:
    out = {}
    for r in conn.execute("SELECT * FROM rl_policies"):
        p = row_to_policy(r)
        out[(p["symbol"], p["hz"])] = p
    return out


def apply_new_resolutions_to_rl(conn, model_version="v1.1-rl") -> int:
    """Update RL-Hedge policies from newly resolved live predictions with logits.

    Uses BEGIN IMMEDIATE so concurrent full and intraday loops cannot apply the
    same resolved observation twice.
    """
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE role='live_snapshot' AND status='resolved' AND rl_applied=0 "
            "AND scaled_logits_json IS NOT NULL ORDER BY resolved_at, id").fetchall()
        updated = 0
        cache = {}
        for r in rows:
            sym, hz = r["symbol"], r["hz"]
            key = (sym, hz)
            if key not in cache:
                pr = conn.execute("SELECT * FROM rl_policies WHERE symbol=? AND hz=?", (sym, hz)).fetchone()
                cache[key] = row_to_policy(pr) if pr else None
            pol = cache[key]
            z = _loads(r["scaled_logits_json"])
            y = 1.0 if (r["outcome"] == "UP") else 0.0
            if pol is not None and z is not None and len(z) == len(pol["weights"]):
                pol = rl.update_policy(pol, z, y)
                cache[key] = pol
                upsert_rl_policy(conn, pol)
                updated += 1
            conn.execute("UPDATE predictions SET rl_applied=1 WHERE id=?", (r["id"],))
        conn.commit()
        return updated
    except Exception:
        conn.rollback()
        raise


# ---------------------------------------------------------------------------
# Paper trades and equity
# ---------------------------------------------------------------------------
def rebuild_paper_trades(conn, role="live_snapshot", mode="live", threshold=0.60, cost=0.0024):
    rows = conn.execute(
        "SELECT id, symbol, hz, issued_at, resolves_at, p_up, issued_price, resolve_price, actual_return, confidence, model_version "
        "FROM predictions WHERE role=? AND status='resolved' ORDER BY symbol, hz, issued_at", (role,)).fetchall()
    conn.execute("DELETE FROM paper_trades WHERE mode=?", (mode,))
    by_key = {}
    for r in rows:
        by_key.setdefault((r["symbol"], r["hz"]), []).append(r)
    now = int(time.time() * 1000)
    out = []
    for (sym, hz), seq in by_key.items():
        next_ok = 0
        for r in seq:
            if (r["issued_at"] or 0) < next_ok:
                continue
            conf = r["confidence"] if r["confidence"] is not None else max(r["p_up"], 1 - r["p_up"])
            if conf is None or conf < threshold:
                continue
            side = 1 if r["p_up"] >= 0.5 else -1
            gross = side * float(r["actual_return"] if r["actual_return"] is not None else 0.0)
            net = gross - cost
            tid = f"{mode}-{r['id']}"
            conn.execute(
                "INSERT OR REPLACE INTO paper_trades(trade_id, prediction_id, mode, symbol, hz, issued_at, resolves_at, side, confidence, entry_price, exit_price, gross_return, cost, net_return, threshold, model_version, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (tid, r["id"], mode, sym, hz, r["issued_at"], r["resolves_at"], side, conf,
                 r["issued_price"], r["resolve_price"], gross, cost, net, threshold, r["model_version"], now))
            out.append({"trade_id": tid, "symbol": sym, "hz": hz, "issued_at": r["issued_at"],
                        "resolves_at": r["resolves_at"], "side": side, "gross": gross, "net": net})
            next_ok = r["resolves_at"] or 0
    return out


def paper_summary_from_trades(conn, mode="live"):
    out = {}
    for r in conn.execute("SELECT hz, net_return, resolves_at, symbol, issued_at, threshold, model_version FROM paper_trades WHERE mode=? ORDER BY resolves_at", (mode,)):
        d = out.setdefault(r["hz"], {"n_trades": 0, "wins": 0, "net_sum": 0.0, "daily": {}})
        d["n_trades"] += 1
        if r["net_return"] > 0:
            d["wins"] += 1
        d["net_sum"] += r["net_return"]
        day = datetime.fromtimestamp((r["resolves_at"] or 0) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        d["daily"].setdefault(day, []).append(r["net_return"])
    res = {}
    for hz, d in out.items():
        daily_ret = {day: float(np.prod([1.0 + x for x in vals]) - 1.0) for day, vals in d["daily"].items()}
        eq = 1.0
        curve = []
        for day in sorted(daily_ret):
            eq *= (1.0 + daily_ret[day]); curve.append({"d": day, "eq": round(eq, 6)})
        peak = 1.0; maxdd = 0.0
        for c in curve:
            peak = max(peak, c["eq"]); maxdd = min(maxdd, c["eq"] / peak - 1.0)
        res[hz] = {"n_trades": d["n_trades"], "win_rate": d["wins"] / d["n_trades"] if d["n_trades"] else None,
                   "avg_net_bps": (d["net_sum"] / d["n_trades"] * 1e4) if d["n_trades"] else None,
                   "total_net_pct": (eq - 1.0) * 100.0, "max_drawdown_pct": maxdd * 100.0,
                   "curve": curve[-120:]}
    return res


def record_equity_snapshot(conn, ts: int, model_version: str, hz: str, metrics: dict, paper: dict, mode="live"):
    if not metrics or metrics.get("n", 0) == 0:
        return
    n_trades = paper.get("n_trades", 0)
    eq = 1.0
    if n_trades:
        eq = max(0.0, 1.0 + (paper.get("total_net_pct") or 0.0) / 100.0)
    conn.execute(
        "INSERT OR REPLACE INTO equity_snapshots(ts, model_version, hz, mode, threshold, n_resolved, n_trades, accuracy, balanced_accuracy, brier, paper_total_net_pct, paper_equity) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (ts, model_version, hz, mode, 0.60, int(metrics.get("n", 0)), int(n_trades),
         metrics.get("accuracy"), metrics.get("balanced_accuracy"), metrics.get("brier"),
         paper.get("total_net_pct"), eq))


# ---------------------------------------------------------------------------
# Snapshots: derivatives and order book
# ---------------------------------------------------------------------------
def save_derivatives_snapshots(conn, ts: int, rows: dict):
    for sym, d in (rows or {}).items():
        if not d:
            continue
        conn.execute(
            "INSERT OR REPLACE INTO derivatives_snapshots(ts, symbol, open_interest, oi_value, long_short_ratio, top_account_long, top_position_ratio, taker_ratio, global_long_short, funding_rate) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (ts, sym, d.get("open_interest"), d.get("oi_value"), d.get("long_short_ratio"),
             d.get("top_account_long"), d.get("top_position_ratio"), d.get("taker_ratio"),
             d.get("global_long_short"), d.get("funding_rate")))


def save_orderbook_snapshots(conn, ts: int, rows: dict):
    for sym, d in (rows or {}).items():
        if not d:
            continue
        conn.execute(
            "INSERT OR REPLACE INTO orderbook_snapshots(ts, symbol, bid_qty, ask_qty, imbalance, notional_imbalance, spread_bps, best_bid, best_ask) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (ts, sym, d.get("bid_qty"), d.get("ask_qty"), d.get("imbalance"),
             d.get("notional_imbalance"), d.get("spread_bps"), d.get("best_bid"), d.get("best_ask")))


# ---------------------------------------------------------------------------
# Research / retrain / registry / replay
# ---------------------------------------------------------------------------
def save_research_run(conn, run_id: str, trigger: str, cadence: str, hypotheses: list, summary: dict, now: int | None = None):
    now = now or int(time.time() * 1000)
    n_sup = sum(1 for h in hypotheses if h.get("verdict") == "supported")
    n_contr = sum(1 for h in hypotheses if h.get("verdict") == "contrarian")
    conn.execute("INSERT OR REPLACE INTO research_runs(run_id, created_at, trigger, cadence, n_hypotheses, n_supported, n_not_supported, summary_json) VALUES (?,?,?,?,?,?,?,?)",
                 (run_id, now, trigger, cadence, len(hypotheses), n_sup, len(hypotheses) - n_sup, _dumps(summary)))
    for h in hypotheses:
        extra = {k: v for k, v in h.items() if k not in ("id", "family", "hypothesis", "scope", "n", "metric_label", "metric_value", "p_value", "q_value", "verdict")}
        conn.execute("INSERT OR REPLACE INTO hypotheses(run_id, id, family, hypothesis, scope, n, metric_label, metric_value, p_value, q_value, verdict, extra_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (run_id, h.get("id"), h.get("family"), h.get("hypothesis"), h.get("scope"), h.get("n"),
                      h.get("metric_label"), h.get("metric_value"), h.get("p_value"), h.get("q_value"),
                      h.get("verdict"), _dumps(extra), now))


def save_retrain_events(conn, run_id: str, events: list, now: int | None = None):
    now = now or int(time.time() * 1000)
    for i, e in enumerate(events):
        eid = e.get("id") or f"RT-{i+1:03d}"
        metrics = {k: v for k, v in e.items() if k not in ("cadence", "hz", "challenger", "baseline_logloss", "challenger_logloss", "baseline_acc", "challenger_acc", "n_eval", "decision", "reason")}
        source = e.get("source") or "validation_walkforward"
        conn.execute("INSERT OR REPLACE INTO retrain_events(run_id, event_id, created_at, cadence, hz, challenger, baseline_logloss, challenger_logloss, baseline_acc, challenger_acc, n_eval, decision, reason, metrics_json, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (run_id, eid, now, e.get("cadence"), e.get("hz"), e.get("challenger"),
                      e.get("baseline_logloss"), e.get("challenger_logloss"), e.get("baseline_acc"),
                      e.get("challenger_acc"), e.get("n_eval"), e.get("decision"), e.get("reason"), _dumps(metrics), source))


def register_model(conn, model_version, cadence, hz, symbol, status, metrics=None, notes=""):
    conn.execute("INSERT INTO model_registry(model_version, cadence, hz, symbol, status, updated_at, metrics_json, notes) VALUES (?,?,?,?,?,?,?,?) "
                 "ON CONFLICT(model_version, cadence, hz, symbol) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at, metrics_json=excluded.metrics_json, notes=excluded.notes",
                 (model_version, cadence, hz, symbol, status, int(time.time() * 1000), _dumps(metrics or {}), notes))


def save_replay_run(conn, run_id, created_at, window_start, window_end, step_minutes, n_forecasts, n_resolved, summary):
    conn.execute("INSERT OR REPLACE INTO replay_runs(run_id, created_at, window_start, window_end, step_minutes, n_forecasts, n_resolved, summary_json) VALUES (?,?,?,?,?,?,?,?)",
                 (run_id, created_at, window_start, window_end, step_minutes, n_forecasts, n_resolved, _dumps(summary)))


def db_summary(conn) -> dict:
    def one(q, args=()):
        return conn.execute(q, args).fetchone()[0]
    by_role = {r["role"]: {"n": r["n"], "resolved": r["resolved"], "pending": r["pending"]}
               for r in conn.execute("SELECT role, COUNT(*) n, SUM(CASE WHEN status='resolved' THEN 1 ELSE 0 END) resolved, SUM(CASE WHEN status='pending' THEN 1 ELSE 0 END) pending FROM predictions GROUP BY role")}
    tables = {}
    for t in ["predictions", "paper_trades", "equity_snapshots", "research_runs", "hypotheses", "retrain_events",
              "model_registry", "rl_policies", "derivatives_snapshots", "orderbook_snapshots", "replay_runs"]:
        tables[t] = int(one(f"SELECT COUNT(*) FROM {t}"))
    return {
        "path": str(DB_PATH), "schema_version": int(kv_get(conn, "schema_version", SCHEMA_VERSION)),
        "predictions_by_role": by_role, "tables": tables,
        "last_evolve_at": kv_get(conn, "last_evolve_at"),
    }


def resolve_short(symbol: str) -> str:
    return COIN_META.get(symbol, (symbol, symbol.replace("USDT", "")))[1]
