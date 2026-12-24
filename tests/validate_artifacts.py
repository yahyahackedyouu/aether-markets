"""Validate committed dashboard artifacts for schema integrity and honesty."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "data"


def main():
    required = ["meta.json", "performance.json", "models.json", "field_models.json", "research.json", "live.json", "evolution.json", "market_cache.json"]
    missing = [f for f in required if not (DOCS / f).exists()]
    if missing:
        print("Missing required artifacts:", missing)
        sys.exit(1)
    perf = json.loads((DOCS / "performance.json").read_text(encoding="utf-8"))
    meta = json.loads((DOCS / "meta.json").read_text(encoding="utf-8"))
    research = json.loads((DOCS / "research.json").read_text(encoding="utf-8"))
    live = json.loads((DOCS / "live.json").read_text(encoding="utf-8"))
    evo = json.loads((DOCS / "evolution.json").read_text(encoding="utf-8"))
    assert not perf["target"]["achieved"], "90% target cannot be marked achieved without evidence"
    assert perf["summary"]["cells_evaluated"] == meta["counts"]["cells"]
    assert research["n_hypotheses"] == len(research["hypotheses"]) > 300
    assert isinstance(live.get("latest"), dict) and len(live["latest"]) > 0
    assert evo["db"]["tables"]["predictions"] >= 1000, "SQLite-backed ledger should hold live + replay predictions"
    assert evo["db"]["tables"]["retrain_events"] >= 1, "evolution loop should have recorded retrain decisions"
    assert evo["db"]["tables"]["replay_runs"] >= 1, "shadow replay should have at least one run"
    assert "cohorts" in evo.get("live", {}) and "4h" in evo["live"]["cohorts"], "live cohort readiness missing"
    assert "per_coin" in evo.get("live", {}), "live per-coin ledger missing"
    any_coin = next((c for h in evo["live"]["per_coin"].values() for c in h.values()), None)
    assert any_coin and "majority_baseline" in any_coin and "skill_vs_majority" in any_coin, "per-coin majority baseline missing"
    hz_hyps = [h for h in evo["research"]["hypotheses"] if h.get("family") == "live_tracking"]
    def _metric(h):
        return h.get("metric") or (h.get("extra") or {}).get("metric")
    assert any(_metric(h) == "majority_baseline" for h in hz_hyps), "live majority-baseline hypothesis missing"
    assert any(_metric(h) == "balanced" for h in hz_hyps), "balanced confidence companion hypothesis missing"
    for ev in evo["retrain_events"]:
        if ev.get("cadence") == "1h" and ev.get("source") != "live_ledger":
            assert ev.get("decision") in ("skipped_overlap", "demote"), "overlapping 1h horizons must never be promoted on leaky validation"
    for hz, row in perf["horizons"].items():
        assert row["n"] == sum(1 for _ in [0]) or row["n"] > 0
        assert 0.3 < row["accuracy"] < 0.7, f"implausible accuracy {hz}: {row['accuracy']} — check for leakage"
    print(f"Artifacts OK · horizons={len(perf['horizons'])} · cells={perf['summary']['cells_evaluated']} · hypotheses={research['n_hypotheses']} · live_updated={live.get('updated_at')}")


if __name__ == "__main__":
    main()
