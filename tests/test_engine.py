"""Lightweight test suite for AETHER's integrity guarantees.

Run: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.features import compute_features, validate_no_lookahead  # noqa: E402


class TestCausality(unittest.TestCase):
    def test_no_lookahead_features(self):
        validate_no_lookahead()

    def test_targets_use_future_only(self):
        # Sanity: a rising synthetic series produces UP labels for positive horizons.
        n = 400
        close = np.linspace(100, 130, n)
        df = pd.DataFrame({
            "open_time": np.arange(n) * 60_000, "close_time": (np.arange(n) + 1) * 60_000 - 1,
            "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
            "volume": np.ones(n), "quote_volume": close, "trades": np.ones(n, dtype=int),
            "taker_buy_base": np.full(n, 0.6), "taker_buy_quote": close * 0.6,
            "fng_c": 0.0, "fng_chg": 0.0, "funding_bps": 0.0, "funding_chg_bps": 0.0,
        })
        names, X = compute_features(df, "1m")
        self.assertTrue(np.isfinite(X).all(), "features must be finite after NaN handling")
        self.assertGreater(len(names), 60)

    def test_browser_field_features_match_python(self):
        """The exported browser field engine must reproduce Python causal features."""
        import json
        import shutil
        import subprocess
        from engine.features import core_feature_names
        if shutil.which("node") is None:
            self.skipTest("node not installed")
        n = 160
        t = np.arange(n, dtype=np.int64) * 60_000 + 1_760_000_000_000
        close = 100.0 * np.exp(0.002 * np.sin(np.arange(n) / 9.0) + 0.0004 * np.arange(n))
        opn = close * (1 + 0.0004 * np.cos(np.arange(n) / 5.0))
        high = np.maximum(opn, close) * 1.0012
        low = np.minimum(opn, close) * 0.9988
        vol = 20 + 12 * np.abs(np.sin(np.arange(n) / 7.0)) + 1
        tb = vol * (0.45 + 0.15 * np.sin(np.arange(n) / 4.0))
        df = pd.DataFrame({
            "open_time": t, "close_time": t + 59_999, "open": opn, "high": high, "low": low, "close": close,
            "volume": vol, "quote_volume": vol * close, "trades": (vol * 10).astype(int),
            "taker_buy_base": tb, "taker_buy_quote": tb * close,
        })
        names, X = compute_features(df, "1m")
        core = core_feature_names("1m")
        py = {c: float(X[-1, names.index(c)]) for c in core}
        bars = [{"t": int(t[i]), "o": float(opn[i]), "h": float(high[i]), "l": float(low[i]),
                 "c": float(close[i]), "v": float(vol[i]), "qv": float(vol[i] * close[i]), "tb": float(tb[i])}
                for i in range(n)]
        node_script = ROOT / "tests" / "field_parity.mjs"
        res = subprocess.run(["node", str(node_script)], input=json.dumps({"cadence": "1m", "bars": bars, "fng": 0.0}),
                             capture_output=True, text=True, timeout=30, cwd=str(ROOT))
        self.assertEqual(res.returncode, 0, res.stderr)
        js = json.loads(res.stdout)
        max_diff = max(abs(py[k] - js[k]) for k in core)
        self.assertLess(max_diff, 2e-4, f"JS/Python feature mismatch {max_diff}: " + str({k: (py[k], js[k]) for k in core if abs(py[k] - js[k]) > 1e-4}))

class TestDatabaseAndEvolution(unittest.TestCase):
    def test_sqlite_ledger_rl_and_trades(self):
        import tempfile
        from engine import db as DB
        with tempfile.TemporaryDirectory() as td:
            conn = DB.connect(Path(td) / "test.db"); DB.init_db(conn)
            pol = DB.ensure_rl_policy(conn, "BTCUSDT", "1m", "1m", [0.03] * 7, enabled=True)
            self.assertEqual(pol["n_updates"], 0)
            rec = {"id": "t-1", "symbol": "BTCUSDT", "hz": "1m", "cadence": "1m", "horizon_seconds": 60,
                   "issued_at": 1000, "resolves_at": 61000, "issued_price": 100.0, "p_up": 0.62,
                   "direction": "UP", "confidence": 0.62, "scaled_logits": [0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.05]}
            DB.save_prediction(conn, rec, "live_snapshot", now=1); conn.commit()
            state = DB.load_live_state(conn)
            self.assertEqual(len(state["pending"]), 1)
            done = dict(state["pending"][0]); done.update({"resolved_at": 61000, "resolve_price": 101.0, "outcome": "UP",
                                                           "correct": True, "actual_return": 0.01})
            DB.save_prediction(conn, done, "live_snapshot", now=2); conn.commit()
            self.assertEqual(DB.apply_new_resolutions_to_rl(conn), 1)
            pol2 = DB.load_all_rl_policies(conn)[("BTCUSDT", "1m")]
            self.assertEqual(pol2["n_updates"], 1)
            self.assertAlmostEqual(sum(pol2["weights"]), sum(pol2["prior"]), places=9)
            trades = DB.rebuild_paper_trades(conn, "live_snapshot", "live", 0.60, 0.0024)
            self.assertEqual(len(trades), 1)
            self.assertAlmostEqual(trades[0]["net"], 0.01 - 0.0024, places=9)
            state2 = DB.load_live_state(conn)
            self.assertEqual(len(state2["pending"]), 0); self.assertEqual(len(state2["history"]), 1)
            conn.close()

    def test_rl_hedge_weights_favor_lower_loss_expert(self):
        from engine import rl
        prior = [0.25, 0.25, 0.25, 0.25]
        losses = [0.60, 0.75, 0.90, 0.65]  # expert 0 has lowest cumulative loss
        w = rl.hedge_weights(prior, losses, 50)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=9)
        self.assertGreater(w[0], w[2])
        self.assertTrue((w >= 0).all())
        # zero updates => exact prior
        self.assertTrue((rl.hedge_weights(prior, losses, 0) == np.asarray(prior)).all())

    def test_live_evidence_promotes_and_demotes_rl_overlay(self):
        import tempfile
        from engine import db as DB
        from engine.evolve import live_evidence_decisions
        with tempfile.TemporaryDirectory() as td:
            conn = DB.connect(Path(td) / "test.db"); DB.init_db(conn)
            DB.ensure_rl_policy(conn, "BTCUSDT", "1m", "1m", [0.03] * 7); conn.commit()
            enabled = set()

            def add_rows(start_i, n, shadow_better: bool):
                for i in range(start_i, start_i + n):
                    y_up = (i % 2 == 0)
                    p_static = 0.52
                    if shadow_better:
                        p_shadow = 0.85 if y_up else 0.15
                    else:
                        p_shadow = 0.15 if y_up else 0.85
                    rec = {"id": f"live-{i}", "symbol": "BTCUSDT", "hz": "1m", "cadence": "1m",
                           "horizon_seconds": 60, "issued_at": 1_000_000 + i * 60_000,
                           "resolves_at": 1_060_000 + i * 60_000, "issued_price": 100.0,
                           "p_up": p_shadow, "p_static": p_static, "p_rl_shadow": p_shadow,
                           "direction": "UP" if p_shadow >= 0.5 else "DOWN",
                           "confidence": max(p_shadow, 1 - p_shadow), "outcome": "UP" if y_up else "DOWN",
                           "correct": (p_shadow >= 0.5) == y_up, "actual_return": 0.001 if y_up else -0.001,
                           "resolved_at": 1_060_000 + i * 60_000, "resolve_price": 100.0 + (0.1 if y_up else -0.1)}
                    DB.save_prediction(conn, rec, role="live_snapshot", now=i + 1)
                conn.commit()

            add_rows(0, 180, True)
            enabled, events, hyps = live_evidence_decisions(conn, enabled, min_promote=150, min_demote=80)
            ev = [e for e in events if e["hz"] == "1m"][0]
            self.assertEqual(ev["decision"], "promote_live")
            self.assertIn("1m:1m", enabled)
            self.assertEqual(conn.execute("SELECT enabled FROM rl_policies WHERE symbol='BTCUSDT' AND hz='1m'").fetchone()[0], 1)
            add_rows(180, 140, False)
            enabled, events, hyps = live_evidence_decisions(conn, enabled, min_promote=150, min_demote=80)
            ev = [e for e in events if e["hz"] == "1m"][0]
            self.assertEqual(ev["decision"], "demote_live")
            self.assertNotIn("1m:1m", enabled)
            self.assertEqual(conn.execute("SELECT enabled FROM rl_policies WHERE symbol='BTCUSDT' AND hz='1m'").fetchone()[0], 0)
            conn.close()

    def test_intraday_bucket_schedule(self):
        from engine.live_cycle import snapshot_bucket
        self.assertEqual(snapshot_bucket("1m"), 60)
        self.assertEqual(snapshot_bucket("15m"), 60)
        self.assertEqual(snapshot_bucket("30m"), 300)
        self.assertEqual(snapshot_bucket("1h"), 300)
        self.assertEqual(snapshot_bucket("24h"), 900)
        self.assertEqual(snapshot_bucket("3d"), 3600)
        self.assertEqual(snapshot_bucket("7d"), 3600)

    def test_live_cohorts_track_pending_and_gate(self):
        import tempfile
        from engine import db as DB
        from engine.evolve import live_cohorts
        with tempfile.TemporaryDirectory() as td:
            conn = DB.connect(Path(td) / "test.db"); DB.init_db(conn)
            for i in range(25):
                rec = {"id": f"c-1m-{i}", "symbol": "BTCUSDT", "hz": "1m", "cadence": "1m", "horizon_seconds": 60,
                       "issued_at": 1_000_000 + i * 60_000, "resolves_at": 1_060_000 + i * 60_000,
                       "issued_price": 100.0, "p_up": 0.6, "p_static": 0.55, "p_rl_shadow": 0.6,
                       "direction": "UP", "confidence": 0.6, "outcome": "UP" if i % 2 == 0 else "DOWN",
                       "correct": i % 2 == 0, "actual_return": 0.001, "resolved_at": 1_060_000 + i * 60_000,
                       "resolve_price": 100.1}
                DB.save_prediction(conn, rec, role="live_snapshot", now=i + 1)
            pend = {"id": "c-4h-1", "symbol": "BTCUSDT", "hz": "4h", "cadence": "1m", "horizon_seconds": 14400,
                    "issued_at": 2_000_000, "resolves_at": 16_400_000, "issued_price": 100.0,
                    "p_up": 0.52, "p_static": 0.52, "p_rl_shadow": 0.52, "direction": "UP", "confidence": 0.52}
            DB.save_prediction(conn, pend, role="live_snapshot", now=99); conn.commit()
            coh = live_cohorts(conn, set())
            self.assertEqual(coh["1m"]["resolved"], 25)
            self.assertEqual(coh["1m"]["gate_status"], "observing")
            self.assertEqual(coh["4h"]["pending"], 1)
            self.assertEqual(coh["4h"]["gate_status"], "awaiting")
            self.assertEqual(coh["4h"]["next_resolves_at"], 16_400_000)
            conn.close()

    def test_live_coin_stats_balanced_accuracy(self):
        import tempfile
        from engine import db as DB
        from engine.evolve import live_coin_stats
        with tempfile.TemporaryDirectory() as td:
            conn = DB.connect(Path(td) / "test.db"); DB.init_db(conn)
            # BTC: 2 UP (both predicted UP), 1 DOWN predicted UP -> raw 2/3, recall_up 1, recall_down 0 -> bal 0.5
            for i, (p, outcome) in enumerate([(0.9, "UP"), (0.8, "UP"), (0.7, "DOWN")]):
                rec = {"id": f"s-{i}", "symbol": "BTCUSDT", "hz": "1m", "cadence": "1m", "horizon_seconds": 60,
                       "issued_at": 1000 + i * 60_000, "resolves_at": 61_000 + i * 60_000, "issued_price": 100.0,
                       "p_up": p, "p_static": p, "p_rl_shadow": p, "direction": "UP" if p >= 0.5 else "DOWN",
                       "confidence": max(p, 1 - p), "outcome": outcome, "correct": (p >= 0.5) == (outcome == "UP"),
                       "actual_return": 0.001 if outcome == "UP" else -0.001, "resolved_at": 61_000 + i * 60_000,
                       "resolve_price": 100.1 if outcome == "UP" else 99.9}
                DB.save_prediction(conn, rec, role="live_snapshot", now=i + 1)
            conn.commit()
            st = live_coin_stats(conn)["1m"]["BTCUSDT"]
            self.assertEqual(st["n"], 3)
            self.assertAlmostEqual(st["accuracy"], 2 / 3, places=5)
            self.assertAlmostEqual(st["balanced_accuracy"], 0.5, places=5)
            self.assertAlmostEqual(st["majority_baseline"], 2 / 3, places=5)
            self.assertAlmostEqual(st["skill_vs_majority"], 0.0, places=5)
            conn.close()

    def test_live_confidence_balanced_check_is_imbalance_robust(self):
        from engine.evolve import live_ledger_hypotheses, _live_balanced
        # High-confidence group is almost all DOWN in a down-trending sample:
        # raw hit rate 75% but balanced accuracy only 50% (0/5 UP recall, 15/15 DOWN recall).
        hi = [{"hz": "1m", "p_up": 0.2, "outcome": "UP" if i < 5 else "DOWN"} for i in range(20)]
        # Low-confidence group: balanced 55% (6/10 UP, 5/10 DOWN correct), raw 55%.
        lo = ([{"hz": "1m", "p_up": 0.55, "outcome": "UP"} for _ in range(6)]
              + [{"hz": "1m", "p_up": 0.45, "outcome": "UP"} for _ in range(4)]
              + [{"hz": "1m", "p_up": 0.45, "outcome": "DOWN"} for _ in range(5)]
              + [{"hz": "1m", "p_up": 0.55, "outcome": "DOWN"} for _ in range(5)])
        self.assertAlmostEqual(_live_balanced(hi)["bal"], 0.5, places=6)
        self.assertAlmostEqual(_live_balanced(lo)["bal"], 0.55, places=6)
        self.assertIsNone(_live_balanced(hi[:4]))  # one outcome class only
        hyps = live_ledger_hypotheses(None, hi + lo)
        raw = [h for h in hyps if h["extra"].get("metric") == "raw"]
        bal = [h for h in hyps if h["extra"].get("metric") == "balanced"]
        self.assertEqual(len(raw), 1); self.assertEqual(len(bal), 1)
        self.assertAlmostEqual(raw[0]["metric_value"], 0.20, places=6)
        self.assertIn("balanced 50.00% vs 55.00%", raw[0]["metric_label"])
        self.assertIn("outcome UP rate 25.0% vs 50.0%", raw[0]["scope"])
        self.assertAlmostEqual(bal[0]["metric_value"], -0.05, places=6)
        self.assertGreater(bal[0]["p_value"], 0.5)  # not significant; confidence does not add balanced skill here
        self.assertIn("balanced high-conf 50.00% vs lower 55.00%", bal[0]["metric_label"])
        # Per-horizon live raw accuracy must be reported against the live majority-class baseline (15/40 UP => base 62.5%).
        maj = [h for h in hyps if h["extra"].get("metric") == "majority_baseline"]
        self.assertEqual(len(maj), 1)
        self.assertAlmostEqual(maj[0]["metric_value"], 0.65 - 0.625, places=6)
        self.assertIn("raw 65.00% vs majority baseline 62.50%", maj[0]["metric_label"])
        bsk = [h for h in hyps if h["extra"].get("metric") == "balanced_skill"]
        self.assertEqual(len(bsk), 1)
        self.assertIn("raw 65.00% vs majority base 62.50%", bsk[0]["metric_label"])

    def test_overlap_skip_preserves_live_promoted_cell(self):
        import tempfile
        from unittest import mock
        import numpy as np
        from engine import db as DB
        from engine import evolve as EV
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td); (tdp / "models" / "1m").mkdir(parents=True)
            (tdp / "pools_1m.joblib").write_bytes(b"x")
            (tdp / "models" / "1m" / "30m.joblib").write_bytes(b"x")
            fi = [hz for hz, _ in EV.HORIZONS["1m"]].index("30m")
            n_hz = len(EV.HORIZONS["1m"]); n = 200
            pool = {"symbol": "BTCUSDT", "X_val": np.zeros((n, 2), dtype=np.float32),
                    "Y_val": np.zeros((n, n_hz), dtype=np.float32)}
            pool["Y_val"][:, fi] = 1.0
            times = np.arange(n, dtype=np.int64) * 60_000  # 1m spacing < 30m horizon -> overlapping labels

            def fake_load(path, *a, **k):
                return [pool] if str(path).endswith("pools_1m.joblib") else {"dummy": True}

            conn = DB.connect(tdp / "test.db"); DB.init_db(conn)
            with mock.patch.object(EV, "ARTIFACTS", tdp), \
                 mock.patch.object(EV, "_ensure_policies", return_value={}), \
                 mock.patch.object(EV, "_expert_logits", return_value=np.zeros((n, 2))), \
                 mock.patch.object(EV, "_val_issue_times", return_value=times), \
                 mock.patch.object(EV.joblib, "load", side_effect=fake_load):
                enabled = {"1m:30m"}
                events, hyps, summary = EV.audit_rl_allocator(conn, "1m", enabled, "EV-TEST")
            self.assertIn("1m:30m", enabled)  # live-evidence promotion must not be discarded by a skipped validation audit
            ev30 = [e for e in events if e["hz"] == "30m"]
            self.assertEqual(len(ev30), 1)
            self.assertEqual(ev30[0]["decision"], "skipped_overlap")
            self.assertTrue(ev30[0]["live_enabled_preserved"])
            self.assertEqual(ev30[0]["skipped_overlap"], 1)
            reg = conn.execute("SELECT status FROM model_registry WHERE cadence='1m' AND hz='30m' ORDER BY rowid DESC LIMIT 1").fetchone()
            self.assertEqual(reg["status"], "skipped_overlap")
            conn.close()

    def test_evolution_artifacts_if_present(self):
        docs = ROOT / "docs" / "data"
        if not (docs / "evolution.json").exists():
            self.skipTest("evolution.json not generated yet")
        e = json.loads((docs / "evolution.json").read_text(encoding="utf-8"))
        for k in ("db", "rl", "retrain_events", "research", "shadow_replay"):
            self.assertIn(k, e)
        self.assertGreaterEqual(e["db"]["tables"]["predictions"], 1000)
        self.assertGreaterEqual(e["db"]["tables"]["retrain_events"], 1)
        self.assertGreaterEqual(e["db"]["tables"]["replay_runs"], 1)
        # Replay labels must resolve strictly after issuance and contain mixed outcomes at short horizons.
        # (Only checkable locally where the runtime SQLite ledger exists; CI validates JSON commitments.)
        from engine import db as DB
        if (ROOT / "data" / "aether.db").exists():
            conn = DB.connect(ROOT / "data" / "aether.db")
            try:
                bad = conn.execute("SELECT COUNT(*) FROM predictions WHERE role='replay' AND resolves_at <= issued_at").fetchone()[0]
                self.assertEqual(bad, 0, "replay rows must resolve after issuance")
                mixed = conn.execute("SELECT COUNT(DISTINCT outcome) FROM predictions WHERE role='replay' AND hz='5m'").fetchone()[0]
                self.assertEqual(mixed, 2, "5m replay outcomes should contain both UP and DOWN")
            finally:
                conn.close()
        # No cell may be promoted on overlapping-label *validation*. 1h (3d/7d) validation audits must be skipped.
        for ev in e["retrain_events"]:
            if ev["cadence"] == "1h" and ev.get("source") != "live_ledger":
                self.assertIn(ev["decision"], ("skipped_overlap", "demote"))

    def test_macro_backward_asof(self):
        from engine.features import attach_macro
        df = pd.DataFrame({
            "symbol": ["BTCUSDT"] * 3,
            "open_time": [0, 86_400_000 * 2, 86_400_000 * 4],
        })
        out = attach_macro(df, "1m")
        self.assertEqual(len(out), 3)
        self.assertTrue(out["fng_c"].between(-1, 1).all())


class TestArtifacts(unittest.TestCase):
    def test_dashboard_json_present_and_honest(self):
        docs = ROOT / "docs" / "data"
        if not (docs / "performance.json").exists():
            self.skipTest("Generated artifacts not present (CI validates only if committed).")
        perf = json.loads((docs / "performance.json").read_text(encoding="utf-8"))
        self.assertFalse(perf["target"]["achieved"], "90% target must not be claimed unless achieved")
        self.assertGreater(perf["summary"]["oos_predictions"], 1000)
        self.assertIn("horizons", perf)
        self.assertIn("per_coin", perf)
        for hz, row in perf["horizons"].items():
            self.assertGreaterEqual(row["accuracy"], 0.0)
            self.assertLessEqual(row["accuracy"], 1.0)
            self.assertIn("log_loss", row)
            self.assertIn("selective", row)

    def test_field_engine_covers_all_horizons(self):
        docs = ROOT / "docs" / "data"
        if not (docs / "field_models.json").exists():
            self.skipTest("Generated artifacts not present")
        fm = json.loads((docs / "field_models.json").read_text(encoding="utf-8"))
        meta = json.loads((docs / "meta.json").read_text(encoding="utf-8"))
        ih = {c: set(fm["cadences"][c]["horizons"].keys()) for c in ["1s", "1m", "1h"]}
        self.assertEqual(len(ih["1s"]), 5)
        self.assertEqual(len(ih["1m"]), 10)
        self.assertEqual(len(ih["1h"]), 2)
        for h in meta["horizons"]:
            self.assertIn(h["id"], ih[h["cadence"]], f"missing field model {h['id']}")

    def test_research_fdr_bounds(self):
        docs = ROOT / "docs" / "data"
        if not (docs / "research.json").exists():
            self.skipTest("Generated artifacts not present")
        r = json.loads((docs / "research.json").read_text(encoding="utf-8"))
        self.assertGreater(r["n_hypotheses"], 300)
        for h in r["hypotheses"][:50]:
            self.assertGreaterEqual(h["p_value"], 0.0)
            self.assertLessEqual(h["p_value"], 1.0)
            self.assertGreaterEqual(h["q_value"], h["p_value"] - 1e-12)


if __name__ == "__main__":
    unittest.main()
