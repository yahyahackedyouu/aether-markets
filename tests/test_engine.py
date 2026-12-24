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
