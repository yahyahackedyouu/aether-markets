"""Autonomous evolution loop: research, RL-Hedge walk-forward audit, promotion.

Each invocation (usually every 20 minutes, triggered by the live daemon or cron):
  1. Rotates through 1m / 1s / 1h cadences for a walk-forward challenger audit.
  2. Fits a periodic-refit baseline stacker on the first 55% of validation for
     every coin x horizon cell and evaluates on the later 45%; races it against
     an online RL-Hedge (exponentiated-gradient) allocator initialized from that
     baseline. Decisions are stored in retrain_events and promote/demote cells
     in the live RL overlay registry.
  3. Generates fresh hypotheses: RL allocator, derivatives positioning and
     liquidation-proxy tests, DeFi TVL / stablecoin on-chain macro tests, and
     live-ledger hypotheses derived from newly resolved forecasts.
  4. Applies Benjamini-Hochberg FDR within the run, stores everything in SQLite,
     and exports docs/data/evolution.json for the dashboard.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import altdata, db as DB, replay as REPLAY, rl as RL  # noqa: E402
from engine.config import (  # noqa: E402
    ALL_HORIZONS, ARTIFACTS, CADENCE_HORIZONS, CADENCE_SECONDS, DATA_PROCESSED,
    DOCS_DATA, HORIZONS, SPLITS, SYMBOLS,
)
from engine.features import CADENCE_WINDOWS  # noqa: E402
from engine.models import apply_meta, fit_meta, sigmoid  # noqa: E402
import pandas as pd  # noqa: E402

EVOLVE_INTERVAL_DEFAULT = 1800
REPLAY_INTERVAL_MS = 12 * 3600 * 1000
FAMILY_PREFIX = {"rl_allocator": "RL", "derivatives_flow": "DV", "onchain_macro": "OC",
                 "live_tracking": "LV", "research_scan": "RS", "orderbook_micro": "OB",
                 "live_rl_promotion": "LP", "live_altdata": "LA"}


def _logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _ttest_greater(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.std(x) == 0:
        return 1.0
    return float(stats.ttest_1samp(x, 0.0, alternative="greater").pvalue)


def _bh(hyps):
    if not hyps:
        return hyps
    p = np.asarray([h["p_value"] for h in hyps], dtype=float)
    order = np.argsort(p); m = len(p); q = np.empty(m); prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * m / (rank + 1)); q[i] = min(1.0, prev)
    for h, qq in zip(hyps, q):
        h["q_value"] = float(qq)
        val = h.get("metric_value") or 0.0
        if qq < 0.05 and val > 0:
            h["verdict"] = "supported"
        elif qq < 0.05 and val < 0:
            h["verdict"] = "contrarian"
        else:
            h["verdict"] = "not_supported"
    # assign stable IDs per family
    counts = defaultdict(int)
    for h in hyps:
        fam = h["family"]; counts[fam] += 1
        h["id"] = f"{FAMILY_PREFIX.get(fam, fam[:2].upper())}-{counts[fam]:03d}"
    return hyps


def _ms(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _val_issue_times(cadence: str, symbol: str) -> np.ndarray:
    """Reconstruct exact issue timestamps of the sampled validation pool rows.

    build_pool() samples validation rows deterministically (_even_sample) from
    base_val rows before validation end; this mirrors that indexing so the RL
    audit can check label availability in real time.
    """
    split = SPLITS[cadence]
    train_end_ms, val_end_ms = _ms(split["train_end"]), _ms(split["val_end"])
    cms = CADENCE_SECONDS[cadence] * 1000
    df = pd.read_parquet(DATA_PROCESSED / f"klines_{cadence}" / f"{symbol}.parquet", columns=["open_time"])
    ot = df["open_time"].to_numpy("int64")
    ot = ot[ot < val_end_ms]
    n = len(ot); dec = ot + cms; warm = CADENCE_WINDOWS[cadence]["warmup"]
    base_val = np.where((np.arange(n) >= warm) & (dec >= train_end_ms) & (dec <= val_end_ms))[0]
    if cadence == "1h" and len(base_val) > 14000:
        base_val = base_val[::2]
    n_va = 100000 if cadence == "1h" else 4500
    if len(base_val) > n_va:
        take = np.linspace(0, len(base_val) - 1, n_va).round().astype(int)
        va_idx = base_val[take]
    else:
        va_idx = base_val
    return ot[va_idx] + cms


def _expert_logits(art, X):
    ex = art["experts"]; cols = []
    for nm in art["expert_order"]:
        m = ex[nm]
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


def _ensure_policies(conn, cadence, arts_dir, enabled_cells):
    pm = DB.load_all_rl_policies(conn)
    for hz in CADENCE_HORIZONS[cadence]:
        p = arts_dir / f"{hz}.joblib"
        if not p.exists():
            continue
        art = joblib.load(p)
        want = f"{cadence}:{hz}" in enabled_cells
        for sym, meta in art["meta"].items():
            key = (sym, hz)
            if key not in pm:
                pm[key] = DB.ensure_rl_policy(conn, sym, cadence, hz, meta["coef"], enabled=want)
            elif bool(pm[key].get("enabled")) != want:
                pm[key]["enabled"] = want; DB.upsert_rl_policy(conn, pm[key])
    conn.commit()
    return pm


def audit_rl_allocator(conn, cadence, enabled_cells, run_id):
    """Walk-forward RL-Hedge challenger versus periodic-refit baseline."""
    t0 = time.time()
    pp = ARTIFACTS / f"pools_{cadence}.joblib"
    art_dir = ARTIFACTS / "models" / cadence
    if not pp.exists():
        return [], [], {"skipped": "pools missing"}
    pools = joblib.load(pp)
    pm = _ensure_policies(conn, cadence, art_dir, enabled_cells)
    events, hyps, cell_rows = [], [], []
    hz_list = HORIZONS[cadence]
    for fi, (hz, _h) in enumerate(hz_list):
        ap = art_dir / f"{hz}.joblib"
        if not ap.exists():
            continue
        art = joblib.load(ap)
        Xva = np.concatenate([p["X_val"] for p in pools], axis=0)
        L = _expert_logits(art, Xva)
        base_ll_weighted = 0.0; rl_ll_weighted = 0.0; base_acc_w = 0.0; rl_acc_w = 0.0
        n_eval = 0; diffs_ll = []; diffs_acc = []; cells = 0; skipped_overlap = 0; skipped_short = 0
        start = 0
        l2 = 0.04 if cadence == "1h" else 0.02
        h_bars = dict(HORIZONS[cadence])[hz]
        cadence_ms = CADENCE_SECONDS[cadence] * 1000
        for p in pools:
            nv = len(p["X_val"])
            yv = p["Y_val"][:, fi]
            idx = np.where(np.isfinite(yv))[0]
            Lc = L[start:start + nv][idx]; start += nv
            y = yv[idx].astype(np.int64)
            # Strict real-time causality: only horizons whose outcomes resolve before
            # the next sampled validation issue can be simulated sequentially.
            try:
                times = _val_issue_times(cadence, p["symbol"])
                if len(times) != nv:
                    raise ValueError("timestamp length mismatch")
                tsel = times[idx]
                gap = float(np.median(np.diff(tsel))) if len(tsel) > 2 else 0.0
                if gap < h_bars * cadence_ms:
                    skipped_overlap += 1
                    continue
            except Exception:
                skipped_overlap += 1
                continue
            if len(y) < 180:
                skipped_short += 1
                continue
            cut = max(80, int(len(y) * 0.55))
            if len(y) - cut < 60:
                skipped_short += 1
                continue
            Ltr, Lte = Lc[:cut], Lc[cut:]
            ytr, yte = y[:cut], y[cut:]
            meta = fit_meta(Ltr, None, ytr, l2=l2)
            b_logit = apply_meta(meta, Lte, None).astype(np.float64)
            b_p = sigmoid(b_logit)
            b_ll = _logloss(b_p, yte); b_acc = float(((b_p >= 0.5).astype(int) == yte).mean())
            Zte = (Lte - np.asarray(meta["mean"], dtype=np.float32)) / np.asarray(meta["scale"], dtype=np.float32)
            sim = RL.simulate_prequential(Zte, yte, np.asarray(meta["coef"], dtype=np.float64),
                                          eta=RL.ETA_DEFAULT, prior_strength=RL.PRIOR_STRENGTH_DEFAULT)
            ne = len(yte)
            n_eval += ne
            base_ll_weighted += b_ll * ne; rl_ll_weighted += sim["log_loss"] * ne
            base_acc_w += b_acc * ne; rl_acc_w += sim["accuracy"] * ne
            diffs_ll.append(b_ll - sim["log_loss"])
            diffs_acc.append(sim["accuracy"] - b_acc)
            cells += 1
            cell_rows.append({"symbol": p["symbol"], "hz": hz, "n_eval": ne,
                              "baseline_logloss": round(b_ll, 6), "rl_logloss": round(sim["log_loss"], 6),
                              "acc_delta": round(sim["accuracy"] - b_acc, 6)})
        key = f"{cadence}:{hz}"
        was = key in enabled_cells
        if skipped_overlap > 0 and cells == 0:
            # Overlapping forecast labels: sequential RL updates would see outcomes
            # that are not yet known in real time. Never promote *or demote* on
            # leaky validation evidence: leave live-evidence promotion state intact.
            ev = {
                "cadence": cadence, "hz": hz, "challenger": "rl_hedge_online",
                "baseline_logloss": None, "challenger_logloss": None, "baseline_acc": None,
                "challenger_acc": None, "n_eval": 0, "decision": "skipped_overlap",
                "reason": f"Validation rows overlap at {hz} (horizon resolves after next sampled row); walk-forward sequential RL would leak unresolved outcomes. Deferred to live causal ledger and non-overlapping horizons."
                          + (" Live-evidence promotion retained (validation cannot overturn it)." if was else ""),
                "cells": 0, "skipped_overlap": skipped_overlap, "skipped_short": skipped_short,
                "live_enabled_preserved": bool(was),
            }
            events.append(ev)
            DB.register_model(conn, "v1.1-rl", cadence, hz, "*", "skipped_overlap", ev,
                              "overlapping labels: deferred to live causal ledger")
            for p in pools:
                pol = pm.get((p["symbol"], hz))
                if pol is not None and bool(pol.get("enabled")) != (key in enabled_cells):
                    pol["enabled"] = key in enabled_cells; DB.upsert_rl_policy(conn, pol)
            continue
        if n_eval < 300:
            continue
        b_ll = base_ll_weighted / n_eval; r_ll = rl_ll_weighted / n_eval
        b_acc = base_acc_w / n_eval; r_acc = rl_acc_w / n_eval
        delta = b_ll - r_ll
        p_ll = _ttest_greater(diffs_ll)
        # Promotion gate: meaningful log-loss improvement with positive accuracy delta.
        passes = (delta >= 0.0004) and (r_acc >= b_acc - 0.0005) and (p_ll < 0.05)
        if passes:
            enabled_cells.add(key); decision = "retain" if was else "promote"
            reason = f"RL-Hedge improved walk-forward log loss by {delta:.5f} (p={p_ll:.2g}); accuracy delta {r_acc-b_acc:+.4f}"
        else:
            if was:
                enabled_cells.discard(key)
            decision = "demote" if was else "reject"
            reason = f"No promotion: log-loss delta {delta:+.5f} (need >= +0.0004, p<.05), accuracy delta {r_acc-b_acc:+.4f}"
        ev = {
            "cadence": cadence, "hz": hz, "challenger": "rl_hedge_online",
            "baseline_logloss": round(b_ll, 6), "challenger_logloss": round(r_ll, 6),
            "baseline_acc": round(b_acc, 6), "challenger_acc": round(r_acc, 6),
            "n_eval": int(n_eval), "decision": decision, "reason": reason,
            "cells": cells, "logloss_improvement": round(delta, 6),
            "accuracy_improvement": round(r_acc - b_acc, 6), "p_value": p_ll,
            "eta": RL.ETA_DEFAULT, "prior_strength": RL.PRIOR_STRENGTH_DEFAULT,
        }
        events.append(ev)
        hyps.append({
            "family": "rl_allocator",
            "hypothesis": f"Online RL-Hedge allocator lowers walk-forward log loss vs periodic refit at {hz} ({cadence} cadence).",
            "scope": f"{hz} · {cells} coin cells · first 55% fit / later 45% walk-forward",
            "n": int(n_eval),
            "metric_label": f"log-loss improvement {delta:+.5f} · acc delta {r_acc-b_acc:+.4f} · {decision}",
            "metric_value": round(delta, 6), "p_value": p_ll,
            "extra": {"cadence": cadence, "hz": hz, "decision": decision},
        })
        # keep policies' enabled flag in sync for next live cycle
        for p in pools:
            pol = pm.get((p["symbol"], hz))
            if pol is not None and bool(pol.get("enabled")) != (key in enabled_cells):
                pol["enabled"] = key in enabled_cells; DB.upsert_rl_policy(conn, pol)
        DB.register_model(conn, "v1.1-rl", cadence, hz, "*",
                          "champion_overlay" if key in enabled_cells else "challenger_rejected",
                          ev, "walk-forward RL-Hedge audit")
    DB.save_retrain_events(conn, run_id, events)
    conn.commit()
    summary = {"cadence": cadence, "seconds": round(time.time() - t0, 1), "horizons": len(events),
               "promoted_or_retained": [f"{e['hz']}:{e['decision']}" for e in events]}
    return events, hyps, summary


def _live_balanced(rows, key="p_up"):
    """Class-balanced accuracy for live ledger rows (None if a class is absent)."""
    if not rows:
        return None
    y = np.asarray([1 if r.get("outcome") == "UP" else 0 for r in rows], dtype=int)
    p = np.asarray([float(r.get(key, 0.5)) for r in rows])
    pred = (p >= 0.5).astype(int)
    n_up = int((y == 1).sum()); n_dn = int((y == 0).sum())
    if n_up == 0 or n_dn == 0:
        return None
    ru = float((pred[y == 1] == 1).mean()); rd = float((pred[y == 0] == 0).mean())
    return {"n": len(rows), "n_up": n_up, "n_dn": n_dn, "ru": ru, "rd": rd,
            "bal": 0.5 * (ru + rd), "raw": float((pred == y).mean()),
            "pred_up_rate": float(pred.mean())}


def live_ledger_hypotheses(conn, history):
    """Hypotheses derived from the live ledger (where sufficient data exists)."""
    out = []
    by_hz = defaultdict(list)
    for r in history:
        by_hz[r.get("hz")].append(r)
    for hz, rows in by_hz.items():
        if len(rows) < 20:
            continue
        y = np.asarray([1 if r.get("outcome") == "UP" else 0 for r in rows], dtype=int)
        p = np.asarray([float(r.get("p_up", 0.5)) for r in rows])
        pred = (p >= 0.5).astype(int)
        up = y == 1; n_up = int(up.sum()); n_dn = len(y) - n_up
        if n_up == 0 or n_dn == 0:
            continue
        ru = float((pred[up] == 1).mean()); rd = float((pred[~up] == 0).mean())
        bal = 0.5 * (ru + rd)
        se = 0.5 * math.sqrt(ru * (1 - ru) / n_up + rd * (1 - rd) / n_dn)
        pval = float(stats.norm.sf((bal - 0.5) / (se + 1e-12)))
        raw = float((pred == y).mean()); up_rate = n_up / len(rows)
        base = max(up_rate, 1.0 - up_rate)
        p_raw = float(stats.norm.sf((raw - base) / math.sqrt(base * (1 - base) / len(rows) + 1e-12)))
        out.append({
            "family": "live_tracking",
            "hypothesis": f"Live Deep Ensemble shows balanced directional skill above 50% at {hz} on resolved paper forecasts.",
            "scope": f"live ledger · {hz} · n={len(rows)} resolved · outcome UP rate {up_rate*100:.1f}%",
            "n": len(rows),
            "metric_label": f"live balanced {bal*100:.2f}% ({bal*100-50:+.2f} pp) · raw {raw*100:.2f}% vs majority base {base*100:.2f}% ({(raw-base)*100:+.2f} pp)",
            "metric_value": round(bal - 0.5, 6), "p_value": pval,
            "extra": {"hz": hz, "live": True, "metric": "balanced_skill"},
        })
        out.append({
            "family": "live_tracking",
            "hypothesis": f"Live Deep Ensemble raw accuracy beats the live majority-class baseline at {hz} (raw hit rate can be dominated by the UP/DOWN base rate; compare the balanced-skill test).",
            "scope": f"live ledger · {hz} · n={len(rows)} resolved · outcome UP rate {up_rate*100:.1f}% · majority baseline {base*100:.2f}%",
            "n": len(rows),
            "metric_label": f"raw {raw*100:.2f}% vs majority baseline {base*100:.2f}% ({((raw-base)*100):+.2f} pp) · balanced {bal*100:.2f}%",
            "metric_value": round(raw - base, 6), "p_value": p_raw,
            "extra": {"hz": hz, "live": True, "metric": "majority_baseline"},
        })
    # high vs low confidence live forecasts: report BOTH raw hit rate and the
    # class-balanced accuracy. Raw hit rate alone can be driven by a one-sided
    # DOWN/UP prediction mix during a trending window (base-rate artefact).
    hi = [r for r in history if max(float(r.get("p_up", 0.5)), 1 - float(r.get("p_up", 0.5))) >= 0.60]
    lo = [r for r in history if max(float(r.get("p_up", 0.5)), 1 - float(r.get("p_up", 0.5))) < 0.60]
    if len(hi) >= 20 and len(lo) >= 20:
        bh = _live_balanced(hi); bl = _live_balanced(lo)
        kh = sum(1 for r in hi if (float(r.get("p_up", 0.5)) >= 0.5) == (r.get("outcome") == "UP"))
        kl = sum(1 for r in lo if (float(r.get("p_up", 0.5)) >= 0.5) == (r.get("outcome") == "UP"))
        ph = kh / len(hi); pl = kl / len(lo); pp = (kh + kl) / (len(hi) + len(lo))
        se = math.sqrt(max(pp * (1 - pp) * (1 / len(hi) + 1 / len(lo)), 1e-12))
        z = (ph - pl) / se
        up_hi = bh["n_up"] / len(hi) if bh else float("nan")
        up_lo = bl["n_up"] / len(lo) if bl else float("nan")
        bal_note = (f" · balanced {bh['bal']*100:.2f}% vs {bl['bal']*100:.2f}%"
                    if bh and bl else " · balanced unavailable (one class absent)")
        out.append({
            "family": "live_tracking",
            "hypothesis": "High-confidence live forecasts (>=0.60) have higher raw hit rate than lower-confidence forecasts. Raw hit rate is composition-sensitive: check the companion class-balanced test and the outcome UP-rate.",
            "scope": f"live ledger · {len(hi)} high vs {len(lo)} lower-confidence resolved · outcome UP rate {up_hi*100:.1f}% vs {up_lo*100:.1f}% · predicted-UP rate {bh['pred_up_rate']*100 if bh else float('nan'):.1f}% vs {bl['pred_up_rate']*100 if bl else float('nan'):.1f}%",
            "n": len(hi) + len(lo),
            "metric_label": f"raw high-conf {ph*100:.2f}% vs lower {pl*100:.2f}% (delta {(ph-pl)*100:+.2f} pp){bal_note}",
            "metric_value": float(ph - pl), "p_value": float(stats.norm.sf(z)),
            "extra": {"live": True, "high_n": len(hi), "low_n": len(lo), "metric": "raw"},
        })
        if bh and bl and min(bh["n_up"], bh["n_dn"], bl["n_up"], bl["n_dn"]) >= 5:
            d = bh["bal"] - bl["bal"]
            var = 0.0
            for s in (bh, bl):
                var += 0.25 * (s["ru"] * (1 - s["ru"]) / s["n_up"] + s["rd"] * (1 - s["rd"]) / s["n_dn"])
            p_bal = float(stats.norm.sf(d / math.sqrt(max(var, 1e-12))))
            out.append({
                "family": "live_tracking",
                "hypothesis": "High-confidence live forecasts (>=0.60) have higher class-balanced accuracy than lower-confidence forecasts (class-imbalance-robust check of whether confidence carries directional skill).",
                "scope": f"live ledger · {len(hi)} high vs {len(lo)} lower-confidence resolved · outcome UP rate {up_hi*100:.1f}% vs {up_lo*100:.1f}%",
                "n": len(hi) + len(lo),
                "metric_label": f"balanced high-conf {bh['bal']*100:.2f}% vs lower {bl['bal']*100:.2f}% (delta {d*100:+.2f} pp)",
                "metric_value": float(d), "p_value": p_bal,
                "extra": {"live": True, "high_n": len(hi), "low_n": len(lo), "metric": "balanced"},
            })
    # RL overlay live impact
    paired = [r for r in history if r.get("p_static") is not None and r.get("p_up") is not None and r.get("rl_updates", 0) > 0]
    if len(paired) >= 15:
        y = np.asarray([1.0 if r.get("outcome") == "UP" else 0.0 for r in paired])
        p_rl = np.clip(np.asarray([float(r["p_up"]) for r in paired]), 1e-6, 1 - 1e-6)
        p_st = np.clip(np.asarray([float(r["p_static"]) for r in paired]), 1e-6, 1 - 1e-6)
        ll_rl = -(y * np.log(p_rl) + (1 - y) * np.log(1 - p_rl))
        ll_st = -(y * np.log(p_st) + (1 - y) * np.log(1 - p_st))
        diff = ll_st - ll_rl
        out.append({
            "family": "live_tracking",
            "hypothesis": "The RL-Hedge overlay improves live log loss over the static champion on forecasts issued after updates.",
            "scope": f"live ledger · {len(paired)} resolved forecasts with RL updates",
            "n": len(paired),
            "metric_label": f"mean log-loss improvement {diff.mean():+.5f} nats",
            "metric_value": float(diff.mean()), "p_value": _ttest_greater(diff),
            "extra": {"live": True, "rl_pairs": len(paired)},
        })
    return out


def orderbook_hypotheses(conn, min_pairs=60):
    """Test live top-20 order-book imbalance/spread against the next snapshot's mid return.

    Uses only collected live order-book snapshots (no historical depth backfill is
    available). Consecutive snapshots 2-15 minutes apart form non-overlapping-ish
    pairs; the first half selects sign, the later half evaluates.
    """
    rows = conn.execute("SELECT symbol, ts, imbalance, notional_imbalance, spread_bps, best_bid, best_ask "
                        "FROM orderbook_snapshots WHERE best_bid IS NOT NULL AND best_ask IS NOT NULL "
                        "ORDER BY symbol, ts").fetchall()
    by = defaultdict(list)
    for r in rows:
        by[r["symbol"]].append(r)
    pairs = []
    for sym, seq in by.items():
        for a, b in zip(seq[:-1], seq[1:]):
            dt = int(b["ts"]) - int(a["ts"])
            if dt < 120_000 or dt > 900_000:
                continue
            m1 = 0.5 * (a["best_bid"] + a["best_ask"]); m2 = 0.5 * (b["best_bid"] + b["best_ask"])
            if m1 <= 0 or m2 <= 0:
                continue
            pairs.append({"ts": int(a["ts"]), "symbol": sym, "imbalance": a["imbalance"],
                          "notional_imbalance": a["notional_imbalance"], "spread_bps": a["spread_bps"],
                          "ret": m2 / m1 - 1.0})
    if len(pairs) < min_pairs:
        return []
    pairs.sort(key=lambda x: x["ts"]); cut = int(len(pairs) * 0.5)
    tr, ev = pairs[:cut], pairs[cut:]
    out = []
    for feat in ("imbalance", "notional_imbalance", "spread_bps"):
        xt = np.asarray([p[feat] for p in tr], float); yt = (np.asarray([p["ret"] for p in tr], float) > 0).astype(float)
        xe = np.asarray([p[feat] for p in ev], float); ye = (np.asarray([p["ret"] for p in ev], float) > 0).astype(float)
        ok = np.isfinite(xt) & np.isfinite(yt) & np.isfinite(xe) & np.isfinite(ye)
        xt, yt, xe, ye = xt[ok], yt[ok], xe[ok], ye[ok]
        if len(xt) < 15 or len(xe) < 15 or np.std(xt) < 1e-12 or np.std(xe) < 1e-12:
            continue
        ic = float(np.corrcoef(xt, yt)[0, 1])
        pred = (np.sign(ic) * xe) > 0
        n = len(ye); nu = int(ye.sum()); nd = n - nu
        if nu == 0 or nd == 0:
            continue
        ru = float(pred[ye == 1].mean()); rd = float((~pred[ye == 0]).mean())
        bal = 0.5 * (ru + rd); se = 0.5 * math.sqrt(ru * (1 - ru) / nu + rd * (1 - rd) / nd)
        p = float(stats.norm.sf((bal - 0.5) / (se + 1e-12)))
        base = max(nu, nd) / n
        raw = float((pred == ye.astype(bool)).mean())
        out.append({
            "family": "orderbook_micro",
            "hypothesis": f"Top-20 order-book `{feat}` predicts the next 2-15 minute mid-price direction (live snapshots).",
            "scope": f"{len(pairs)} live snapshot pairs · first-half sign → later-half eval",
            "n": n,
            "metric_label": f"balanced {bal*100:.2f}% ({bal*100-50:+.2f} pp) · raw {raw*100:.2f}% vs base {base*100:.2f}% · train corr {ic:+.3f}",
            "metric_value": round(bal - 0.5, 6), "p_value": p,
            "extra": {"feature": feat, "pairs": len(pairs), "train_corr": round(ic, 5), "source": "live_orderbook_snapshots"},
        })
    return out


def live_evidence_decisions(conn, enabled_cells, min_promote=150, min_demote=80):
    """Automatic promotion/demotion of the RL overlay from the live causal ledger.

    Every live snapshot stores p_static (champion), p_up (served) and
    p_rl_shadow (causal RL-Hedge probability computed at issuance from policy
    state updated only with previously resolved outcomes). Once enough live
    outcomes exist, a cell is promoted if the shadow RL probabilities beat the
    static champion in live log loss with p<0.01 and non-inferior accuracy;
    an active cell is demoted if live evidence turns significantly negative.
    """
    rows = conn.execute(
        "SELECT symbol, hz, cadence, p_static, p_rl_shadow, p_up, outcome, resolved_at "
        "FROM predictions WHERE role='live_snapshot' AND status='resolved' AND outcome IS NOT NULL "
        "AND p_static IS NOT NULL AND p_rl_shadow IS NOT NULL ORDER BY resolved_at").fetchall()
    by_cell = defaultdict(list)
    for r in rows:
        cad = r["cadence"] or "1m"
        by_cell[(cad, r["hz"])].append(r)
    events, hyps = [], []
    for (cad, hz), rr in sorted(by_cell.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        n = len(rr)
        if n < 20:
            continue
        y = np.asarray([1.0 if r["outcome"] == "UP" else 0.0 for r in rr])
        ps = np.clip(np.asarray([float(r["p_static"]) for r in rr]), 1e-6, 1 - 1e-6)
        psh = np.clip(np.asarray([float(r["p_rl_shadow"]) for r in rr]), 1e-6, 1 - 1e-6)
        ll_s = -(y * np.log(ps) + (1 - y) * np.log(1 - ps))
        ll_sh = -(y * np.log(psh) + (1 - y) * np.log(1 - psh))
        diff = ll_s - ll_sh  # positive: RL shadow better
        mean_d = float(diff.mean())
        p_greater = float(stats.ttest_1samp(diff, 0.0, alternative="greater").pvalue) if len(diff) > 2 and np.std(diff) > 0 else 1.0
        p_less = float(stats.ttest_1samp(diff, 0.0, alternative="less").pvalue) if len(diff) > 2 and np.std(diff) > 0 else 1.0
        acc_s = float(((ps >= 0.5).astype(int) == y.astype(int)).mean())
        acc_sh = float(((psh >= 0.5).astype(int) == y.astype(int)).mean())
        key = f"{cad}:{hz}"
        was = key in enabled_cells
        if was:
            if n >= min_demote and mean_d < -0.002 and p_less < 0.05:
                enabled_cells.discard(key); decision = "demote_live"
                reason = f"Live evidence negative: RL-shadow log-loss delta {mean_d:+.5f} (p_less={p_less:.2g}) over {n} resolved live forecasts"
            else:
                decision = "retain_live"
                reason = f"RL overlay active; live delta {mean_d:+.5f} over {n} resolved (no demotion trigger)"
        else:
            if n >= min_promote and mean_d > 0.0005 and p_greater < 0.01 and acc_sh >= acc_s - 0.002:
                enabled_cells.add(key); decision = "promote_live"
                reason = f"Live evidence positive: RL-shadow improves log loss by {mean_d:+.5f}/forecast (p={p_greater:.2g}, n={n}), accuracy {acc_sh*100:.2f}% vs {acc_s*100:.2f}%"
            else:
                decision = "live_observe"
                reason = f"Observing live evidence: n={n}, RL-shadow log-loss delta {mean_d:+.5f}, p={p_greater:.2g}"
        conn.execute("UPDATE rl_policies SET enabled=? WHERE cadence=? AND hz=?", (1 if key in enabled_cells else 0, cad, hz))
        ev = {
            "id": f"LIVE-{cad}-{hz}", "cadence": cad, "hz": hz, "challenger": "rl_hedge_online",
            "baseline_logloss": float(ll_s.mean()), "challenger_logloss": float(ll_sh.mean()),
            "baseline_acc": acc_s, "challenger_acc": acc_sh, "n_eval": int(n),
            "decision": decision, "reason": reason, "source": "live_ledger",
            "logloss_improvement": mean_d, "accuracy_improvement": acc_sh - acc_s,
            "p_value": p_greater, "cells": len({r["symbol"] for r in rr}),
        }
        events.append(ev)
        DB.register_model(conn, "v1.1-rl", cad, hz, "*",
                          decision, ev, "live-evidence promotion/demotion audit")
        hyps.append({
            "family": "live_rl_promotion",
            "hypothesis": f"Live causal RL-shadow probabilities beat the static champion in log loss at {hz} ({cad} cadence).",
            "scope": f"live ledger · {n} resolved forecasts · {ev['cells']} coins · decision {decision}",
            "n": int(n),
            "metric_label": f"live log-loss delta {mean_d:+.5f} · acc delta {(acc_sh-acc_s)*100:+.2f} pp · {decision}",
            "metric_value": mean_d, "p_value": p_greater,
            "extra": {"cadence": cad, "hz": hz, "decision": decision, "source": "live_ledger"},
        })
    conn.commit()
    return enabled_cells, events, hyps


def live_altdata_hypotheses(conn, min_n=140, max_out=6):
    """Re-audit order-book and derivatives features against resolved live forecasts.

    Snapshots are attached with a strict backward as-of join (latest snapshot
    observed at or before forecast issuance), so no future order-book or
    positioning information can enter the feature. First half selects sign,
    later half evaluates balanced accuracy.
    """
    preds = pd.read_sql_query(
        "SELECT id, symbol, hz, issued_at, outcome FROM predictions WHERE role='live_snapshot' "
        "AND status='resolved' AND outcome IS NOT NULL AND issued_at IS NOT NULL", conn)
    if len(preds) < min_n:
        return []
    ob = pd.read_sql_query("SELECT ts, symbol, imbalance AS book_imb, notional_imbalance AS book_notional, "
                           "spread_bps AS book_spread FROM orderbook_snapshots ORDER BY ts", conn)
    dv = pd.read_sql_query("SELECT ts, symbol, open_interest, long_short_ratio, top_account_long, "
                           "top_position_ratio, taker_ratio, global_long_short FROM derivatives_snapshots ORDER BY ts", conn)
    if len(ob) == 0 and len(dv) == 0:
        return []
    preds = preds.sort_values("issued_at").reset_index(drop=True)
    merged = preds.copy()
    if len(ob):
        ob = ob.sort_values("ts")
        merged = pd.merge_asof(merged.sort_values("issued_at"), ob, left_on="issued_at", right_on="ts",
                               by="symbol", direction="backward", tolerance=3600_000)
        merged = merged.drop(columns=["ts"], errors="ignore")
    if len(dv):
        dv = dv.sort_values(["symbol", "ts"]).copy()
        dv["oi_chg"] = dv.groupby("symbol")["open_interest"].pct_change(fill_method=None).clip(-0.3, 0.3)
        dv = dv.sort_values("ts")
        merged = pd.merge_asof(merged.sort_values("issued_at"), dv, left_on="issued_at", right_on="ts",
                               by="symbol", direction="backward", tolerance=3600_000)
        merged = merged.drop(columns=["ts"], errors="ignore")
    merged["y"] = (merged["outcome"] == "UP").astype(float)
    feats = ["book_imb", "book_notional", "book_spread", "taker_ratio", "long_short_ratio",
             "top_position_ratio", "global_long_short", "oi_chg"]
    cands = []
    for feat in feats:
        if feat not in merged.columns:
            continue
        for hz in ["1m", "5m", "15m", "30m", "1h", "2h", "4h"]:
            sub = merged[(merged["hz"] == hz)][["issued_at", "y", feat]].dropna()
            if len(sub) < min_n:
                continue
            # aggregate duplicate feature values within a minute? rows are distinct snapshots; fine
            cut_t = sub["issued_at"].median()
            tr = sub[sub["issued_at"] <= cut_t]; ev = sub[sub["issued_at"] > cut_t]
            if len(tr) < 35 or len(ev) < 35:
                continue
            xt = tr[feat].to_numpy(float); yt = tr["y"].to_numpy(float)
            xe = ev[feat].to_numpy(float); ye = ev["y"].to_numpy(float)
            if np.std(xt) < 1e-12 or np.std(xe) < 1e-12 or len(set(yt)) < 2:
                continue
            ic = float(np.corrcoef(xt, yt)[0, 1])
            if not np.isfinite(ic):
                continue
            pred = (np.sign(ic) * xe) > 0
            n = len(ye); nu = int(ye.sum()); nd = n - nu
            if nu < 8 or nd < 8:
                continue
            ru = float(pred[ye == 1].mean()); rd = float((~pred[ye == 0]).mean())
            bal = 0.5 * (ru + rd); se = 0.5 * math.sqrt(ru * (1 - ru) / nu + rd * (1 - rd) / nd)
            p = float(stats.norm.sf((bal - 0.5) / (se + 1e-12)))
            base = max(nu, nd) / n; raw = float((pred == ye.astype(bool)).mean())
            is_book = feat.startswith("book_")
            cands.append({
                "family": "live_altdata",
                "hypothesis": f"Live {'order-book' if is_book else 'derivatives'} feature `{feat}` shows balanced skill at {hz} on resolved live forecasts.",
                "scope": f"live ledger · {hz} · backward as-of snapshot join · train sign → later-half eval (n_eval={n})",
                "n": int(n),
                "metric_label": f"balanced {bal*100:.2f}% ({bal*100-50:+.2f} pp) · raw {raw*100:.2f}% vs base {base*100:.2f}% · train corr {ic:+.3f}",
                "metric_value": round(bal - 0.5, 6), "p_value": p,
                "extra": {"feature": feat, "hz": hz, "train_corr": round(ic, 5), "source": "live_ledger_asof"},
            })
    cands.sort(key=lambda h: -abs(h["extra"]["train_corr"]))
    # dedupe: max one hypothesis per feature to encourage breadth
    out, seen = [], set()
    for h in cands:
        if h["extra"]["feature"] in seen:
            continue
        seen.add(h["extra"]["feature"]); out.append(h)
        if len(out) >= max_out:
            break
    return out


def live_cohorts(conn, enabled_cells) -> dict:
    """Per-horizon live evidence pipeline readiness (resolved, pending, gate status)."""
    now = int(time.time() * 1000)
    rows = conn.execute(
        "SELECT hz, MIN(cadence) cadence, COUNT(*) total, "
        "SUM(CASE WHEN status='resolved' THEN 1 ELSE 0 END) resolved, "
        "SUM(CASE WHEN status='pending' THEN 1 ELSE 0 END) pending, "
        "SUM(CASE WHEN status='resolved' AND p_rl_shadow IS NOT NULL THEN 1 ELSE 0 END) shadow_resolved, "
        "SUM(CASE WHEN status='pending' AND p_rl_shadow IS NOT NULL THEN 1 ELSE 0 END) shadow_pending, "
        "MIN(CASE WHEN status='pending' THEN resolves_at END) first_pending, "
        "MAX(CASE WHEN status='resolved' THEN resolved_at END) last_resolved "
        "FROM predictions WHERE role='live_snapshot' GROUP BY hz").fetchall()
    last_dec = {}
    for r in conn.execute("SELECT hz, decision, created_at, n_eval FROM retrain_events WHERE source='live_ledger' ORDER BY created_at ASC"):
        last_dec[r["hz"]] = {"decision": r["decision"], "at": r["created_at"], "n_eval": r["n_eval"]}
    out = {}
    for r in rows:
        hz = r["hz"]; cad = r["cadence"] or "1m"; key = f"{cad}:{hz}"
        sr = int(r["shadow_resolved"] or 0); pend = int(r["pending"] or 0)
        if key in enabled_cells:
            gate = "promoted"; gate_label = "RL overlay promoted (live evidence)"
        elif sr >= 150:
            gate = "eligible"; gate_label = "Eligible — evaluated every evolve run"
        elif sr >= 20:
            gate = "observing"; gate_label = f"Observing live evidence ({sr}/150)"
        elif pend > 0:
            gate = "awaiting"; gate_label = f"Awaiting outcomes ({sr}/150 shadow pairs)"
        else:
            gate = "no_data"; gate_label = "No live data"
        next_ms = int(r["first_pending"]) if r["first_pending"] else None
        out[hz] = {
            "hz": hz, "cadence": cad, "total": int(r["total"]), "resolved": int(r["resolved"] or 0),
            "pending": pend, "shadow_resolved": sr, "shadow_pending": int(r["shadow_pending"] or 0),
            "promotion_min_n": 150, "gate_status": gate, "gate_label": gate_label,
            "next_resolves_at": next_ms,
            "next_resolve_in_seconds": round((next_ms - now) / 1000.0, 1) if next_ms else None,
            "last_resolved_at": r["last_resolved"], "last_live_decision": last_dec.get(hz),
        }
    return out


def live_coin_stats(conn) -> dict:
    """Resolved live accuracy/balanced accuracy per coin x horizon from SQLite."""
    out = {}
    rows = conn.execute(
        "SELECT symbol, hz, COUNT(*) n, SUM(correct) k, "
        "SUM(CASE WHEN outcome='UP' THEN 1 ELSE 0 END) n_up, "
        "SUM(CASE WHEN p_up>=0.5 AND outcome='UP' THEN 1 ELSE 0 END) tp_up, "
        "SUM(CASE WHEN p_up<0.5 AND outcome='DOWN' THEN 1 ELSE 0 END) tn_dn, "
        "SUM(CASE WHEN p_up>=0.5 THEN 1 ELSE 0 END) n_pred_up "
        "FROM predictions WHERE role='live_snapshot' AND status='resolved' GROUP BY symbol, hz").fetchall()
    for r in rows:
        n = int(r["n"] or 0)
        if n == 0:
            continue
        n_up = int(r["n_up"] or 0); n_dn = n - n_up
        tp = int(r["tp_up"] or 0); tn = int(r["tn_dn"] or 0)
        ru = tp / n_up if n_up else 0.5
        rd = tn / n_dn if n_dn else 0.5
        acc = (r["k"] or 0) / n
        up_rate = n_up / n
        base = max(up_rate, 1.0 - up_rate)
        out.setdefault(r["hz"], {})[r["symbol"]] = {
            "n": n, "accuracy": round(acc, 6),
            "balanced_accuracy": round(0.5 * (ru + rd), 6),
            "majority_baseline": round(base, 6), "skill_vs_majority": round(acc - base, 6),
            "up_rate": round(up_rate, 6), "pred_up_rate": round((r["n_pred_up"] or 0) / n, 6),
        }
    return out


def _normalize_alt(h):
    d = {k: v for k, v in h.items() if k != "extra"}
    if "extra" in h:
        d.update(h["extra"])
    return d


def build_evolution_export(conn, run_meta, new_hyps, events, rl_summary, alt_summary):
    docs = DOCS_DATA; docs.mkdir(parents=True, exist_ok=True)
    summary = DB.db_summary(conn)
    # latest events from DB
    ev_rows = []
    for r in conn.execute("SELECT * FROM retrain_events ORDER BY created_at DESC, rowid DESC LIMIT 40"):
        d = dict(r); d["metrics"] = DB._loads(d.pop("metrics_json", None)); ev_rows.append(d)
    hyp_rows = []
    for r in conn.execute("SELECT * FROM hypotheses ORDER BY created_at DESC, rowid DESC LIMIT 80"):
        d = dict(r); extra = DB._loads(d.pop("extra_json", None)) or {}; d.update(extra); hyp_rows.append(d)
    hyp_rows.reverse()
    run_rows = []
    for r in conn.execute("SELECT run_id, created_at, trigger, cadence, n_hypotheses, n_supported, n_not_supported, summary_json FROM research_runs ORDER BY created_at DESC LIMIT 12"):
        d = dict(r); d["summary"] = DB._loads(d.pop("summary_json", None)); run_rows.append(d)
    # RL policy stats
    pol_rows = list(conn.execute("SELECT hz, cadence, COUNT(*) n, SUM(n_updates) updates, SUM(enabled) enabled FROM rl_policies GROUP BY cadence, hz ORDER BY cadence, hz"))
    rl_policies = [dict(r) for r in pol_rows]
    # live ledger metrics (recompute via existing live.json export since it carries all metrics)
    live_doc = {}
    lp = docs / "live.json"
    if lp.exists():
        try:
            lj = json.loads(lp.read_text(encoding="utf-8"))
            live_doc = {"updated_at": lj.get("updated_at"), "meta": lj.get("meta"), "metrics": lj.get("metrics")}
        except Exception:
            pass
    # shadow replay latest
    replay = None
    rr = conn.execute("SELECT * FROM replay_runs ORDER BY created_at DESC LIMIT 1").fetchone()
    if rr:
        replay = dict(rr); replay["summary"] = DB._loads(replay.pop("summary_json", None))
    # live paper summary from DB
    paper_live = DB.paper_summary_from_trades(conn, "live")
    paper_replay = DB.paper_summary_from_trades(conn, "replay")
    pending_by_hz = {}
    for r in conn.execute("SELECT hz, COUNT(*) n, MIN(resolves_at) next_resolve FROM predictions "
                          "WHERE role='live_snapshot' AND status='pending' GROUP BY hz ORDER BY hz"):
        pending_by_hz[r["hz"]] = {"pending": int(r["n"]), "next_resolves_at": r["next_resolve"]}
    # alt data latest counts
    alt_new = [h for h in new_hyps if h["family"] in ("derivatives_flow", "onchain_macro")]
    cohorts = live_cohorts(conn, set(DB.kv_get(conn, "rl_enabled_cells", [])))
    coin_live = live_coin_stats(conn)
    health = {"last_live_cycle_at": DB.kv_get(conn, "last_live_cycle_at"),
              "last_intraday_at": DB.kv_get(conn, "last_intraday_at"),
              "last_evolve_at": DB.kv_get(conn, "last_evolve_at"),
              "last_replay_at": DB.kv_get(conn, "last_replay_at")}
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "interval_seconds": EVOLVE_INTERVAL_DEFAULT,
        "health": health,
        "last_run": run_meta,
        "db": summary,
        "rl": {"enabled_cells": sorted(DB.kv_get(conn, "rl_enabled_cells", [])),
               "audit": rl_summary, "policies": rl_policies,
               "updates_total": DB.kv_get(conn, "rl_updates_total", 0)},
        "retrain_events": ev_rows,
        "research": {"n_hypotheses": len(new_hyps), "n_supported": sum(h["verdict"] == "supported" for h in new_hyps),
                     "hypotheses": hyp_rows, "runs": run_rows},
        "live": {"updated_at": live_doc.get("updated_at"), "meta": live_doc.get("meta"),
                 "metrics": live_doc.get("metrics"), "paper": paper_live,
                 "pending_by_hz": pending_by_hz, "cohorts": cohorts, "per_coin": coin_live},
        "shadow_replay": replay, "shadow_replay_paper": paper_replay,
        "altdata": alt_summary,
        "latest_derivatives_hypotheses": [h for h in alt_new if h["family"] == "derivatives_flow"][:12],
        "latest_onchain_hypotheses": [h for h in alt_new if h["family"] == "onchain_macro"][:8],
    }
    (docs / "evolution.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return out


def run_evolve(trigger="manual", db_path=None, force_cadence=None, skip_altdata=False, force_replay=False):
    t0 = time.time()
    conn = DB.connect(db_path)
    DB.init_db(conn)
    now = int(time.time() * 1000)
    # Shadow replay refresh (post-snapshot 15-minute cadence replay) every 12h or on demand.
    last_rep = int(DB.kv_get(conn, "last_replay_at", 0) or 0)
    replay_summary = {"skipped": "fresh", "age_seconds": int((now - last_rep) / 1000) if last_rep else None}
    if force_replay or (now - last_rep) >= REPLAY_INTERVAL_MS:
        try:
            replay_summary = REPLAY.run_replay(db_path=db_path, refresh_macro=False)
        except Exception as exc:
            replay_summary = {"error": str(exc)}
            print("[evolve] shadow replay skipped:", exc, flush=True)
    slot = int(DB.kv_get(conn, "evolve_slot", 0))
    cadence = force_cadence or ["1m", "1s", "1h"][slot % 3]
    run_id = "EV-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{slot}"
    enabled_cells = set(DB.kv_get(conn, "rl_enabled_cells", []))
    print(f"[evolve] run={run_id} cadence={cadence} slot={slot}", flush=True)

    # 1) RL-Hedge audit (walk-forward on validation)
    events, rl_hyps, rl_summary = audit_rl_allocator(conn, cadence, enabled_cells, run_id)
    DB.kv_set(conn, "rl_enabled_cells", sorted(enabled_cells))
    print(f"[evolve] RL audit: {rl_summary}", flush=True)

    # 2) Alternative data research
    alt_hyps, alt_summary = [], {"derivatives": 0, "onchain": 0, "seconds": 0}
    if not skip_altdata:
        ta = time.time()
        try:
            dh = altdata.evaluate_derivatives()
            groups = [(1, 3), (6, 12), (24,)]
            allow = set(groups[slot % 3])
            dh = [h for h in dh if h["extra"]["forward_bars"] in allow][:8]
            alt_hyps.extend(_normalize_alt(h) for h in dh)
            alt_summary["derivatives"] = len(dh)
        except Exception as exc:
            print("[evolve] derivatives research skipped:", exc, flush=True)
        try:
            oh = altdata.evaluate_onchain()[:4]
            alt_hyps.extend(_normalize_alt(h) for h in oh)
            alt_summary["onchain"] = len(oh)
        except Exception as exc:
            print("[evolve] onchain research skipped:", exc, flush=True)
        alt_summary["seconds"] = round(time.time() - ta, 1)

    # 2b) Order-book microstructure hypotheses from collected live depth snapshots
    ob_hyps = []
    if not skip_altdata:
        try:
            ob_hyps = orderbook_hypotheses(conn)
            alt_summary["orderbook"] = len(ob_hyps)
        except Exception as exc:
            print("[evolve] orderbook research skipped:", exc, flush=True)
            alt_summary["orderbook"] = 0

    # 3) Live-evidence RL promotion/demotion + live-ledger hypotheses
    enabled_cells, live_rl_events, live_rl_hyps = live_evidence_decisions(conn, enabled_cells)
    DB.kv_set(conn, "rl_enabled_cells", sorted(enabled_cells))
    if live_rl_events:
        DB.save_retrain_events(conn, run_id, live_rl_events)
        conn.commit()
    state = DB.load_live_state(conn) or {"history": []}
    live_hyps = live_ledger_hypotheses(conn, state.get("history", []))
    live_alt_hyps = []
    if not skip_altdata:
        try:
            live_alt_hyps = live_altdata_hypotheses(conn)
        except Exception as exc:
            print("[evolve] live altdata audit skipped:", exc, flush=True)

    all_hyps = rl_hyps + alt_hyps + ob_hyps + live_hyps + live_rl_hyps + live_alt_hyps
    all_hyps = _bh(all_hyps)
    summary = {"cadence": cadence, "slot": slot,
               "families": {fam: sum(1 for h in all_hyps if h["family"] == fam) for fam in set(h["family"] for h in all_hyps)},
               "rl_audit": rl_summary, "altdata": alt_summary,
               "live_rl_decisions": [f"{e['cadence']}:{e['hz']}:{e['decision']}" for e in live_rl_events]}
    DB.save_research_run(conn, run_id, trigger, cadence, all_hyps, summary, now=now)
    DB.kv_set(conn, "evolve_slot", slot + 1)
    DB.kv_set(conn, "last_evolve_at", now)
    DB.kv_set(conn, "last_evolve_run", run_id)
    conn.commit()

    run_meta = {"run_id": run_id, "slot": slot, "cadence": cadence, "trigger": trigger,
                "started_at_ms": now, "seconds": round(time.time() - t0, 1),
                "n_hypotheses": len(all_hyps),
                "n_supported": sum(1 for h in all_hyps if h["verdict"] == "supported"),
                "families": summary["families"],
                "live_rl_decisions": [f"{e['cadence']}:{e['hz']}:{e['decision']}" for e in live_rl_events]}
    out = build_evolution_export(conn, run_meta, all_hyps, events, rl_summary, alt_summary)
    conn.close()
    print(f"[evolve] done in {time.time()-t0:.1f}s | hypotheses={len(all_hyps)} supported={run_meta['n_supported']} | "
          f"alt={alt_summary} | enabled_cells={sorted(enabled_cells)}", flush=True)
    for h in all_hyps:
        if h["verdict"] != "not_supported":
            print(f"  [{h['verdict']}] {h['id']} {h['family']}: {h['metric_label']} · q={h['q_value']:.3g}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--if-due", action="store_true")
    ap.add_argument("--interval", type=int, default=EVOLVE_INTERVAL_DEFAULT)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cadence", default=None, choices=["1m", "1s", "1h"])
    ap.add_argument("--skip-altdata", action="store_true")
    ap.add_argument("--force-replay", action="store_true")
    ap.add_argument("--db-path", default=None)
    args = ap.parse_args()
    if args.if_due and not args.force:
        conn = DB.connect(args.db_path); DB.init_db(conn)
        last = int(DB.kv_get(conn, "last_evolve_at", 0) or 0)
        conn.close()
        if int(time.time() * 1000) - last < args.interval * 1000:
            print(f"[evolve] not due (last={last})", flush=True)
            sys.exit(0)
    out = run_evolve(trigger="scheduled" if args.if_due else "manual", db_path=args.db_path,
                     force_cadence=args.cadence, skip_altdata=args.skip_altdata,
                     force_replay=args.force_replay)
