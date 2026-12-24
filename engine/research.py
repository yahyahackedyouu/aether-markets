"""Autonomous research laboratory: hypothesis registry + FDR audit.

Families
--------
* ensemble_cell  — 270 coin × horizon directional-edge tests on untouched test.
* expert_model   — 136 pooled expert edge tests across 17 horizons.
* feature_signal — 68 train-selected physical features scored on validation.
* structural     — meta-stacking, confidence filtering, horizon decay, regime.
* fee_aware      — 17 fee-adjusted live-style portfolio viability tests.

Every hypothesis gets a one/two-sided p-value and a Benjamini–Hochberg q-value.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.config import ALL_HORIZONS, ARTIFACTS, CADENCE_HORIZONS, DOCS_DATA, SECOND_SYMBOLS, SYMBOLS  # noqa: E402
from engine.report import HZ_META, load_raw  # noqa: E402
from engine.train import EXPERT_ORDER  # noqa: E402

CADENCES = ["1s", "1m", "1h"]


def _norm_p(z: float) -> float:
    return float(2 * stats.norm.sf(abs(z)))


def _binom_p(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    return _norm_p((k - n / 2.0) / math.sqrt(n * 0.25))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = pvals[i] * m / (rank + 1)
        prev = min(prev, val)
        q[i] = min(1.0, prev)
    return q.tolist()


def _ttest_greater(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.std(x) == 0:
        return 1.0
    return float(stats.ttest_1samp(x, 0.0, alternative="greater").pvalue)


def build():
    raw = load_raw()
    perf = json.loads((DOCS_DATA / "performance.json").read_text(encoding="utf-8"))
    meta_doc = json.loads((DOCS_DATA / "meta.json").read_text(encoding="utf-8"))
    hyps: list[dict] = []
    counter = defaultdict(int)

    _prefix = {"ensemble_cell": "EC", "expert_model": "EM", "feature_signal": "FS", "structural": "ST", "fee_aware": "FA"}
    def add(family, hypothesis, scope, n, metric_label, metric_value, p_value, counter_key=None, direction="positive", extra=None):
        counter[family] += 1
        hyp = {
            "id": f"{_prefix.get(family, family[:2].upper())}-{counter[family]:03d}", "family": family,
            "hypothesis": hypothesis, "scope": scope, "n": int(n) if n is not None else None,
            "metric_label": metric_label, "metric_value": float(metric_value) if metric_value is not None else None,
            "p_value": float(max(0.0, min(1.0, p_value))), "direction": direction,
        }
        if extra:
            hyp.update(extra)
        hyps.append(hyp)

    # ---------------- 1) Ensemble cells ----------------
    cells = []
    for cad, syms in raw.items():
        for sym, data in syms.items():
            for hz, cell in data["horizons"].items():
                cells.append((cad, sym, hz, cell))
    cells.sort(key=lambda x: (ALL_HORIZONS.index(x[2]), SYMBOLS.index(x[1]) if x[1] in SYMBOLS else 99))
    for cad, sym, hz, cell in cells:
        m = cell["metrics"]
        base = sym.replace("USDT", "")
        add("ensemble_cell", f"Balanced directional skill (>50%) on {base} · {HZ_META[hz][0]} in the untouched test.",
            f"{base} · {hz} · {cad} cadence · OOS test", m["n"],
            f"balanced {m['balanced_accuracy']*100:.2f}% ({(m['balanced_accuracy']-0.5)*100:+.2f} pp) · raw {m['accuracy']*100:.2f}% vs majority {m['majority_baseline']*100:.2f}%",
            m["balanced_accuracy"] - 0.5, m["balanced_p"],
            extra={"raw_accuracy": round(m["accuracy"], 5), "balanced_accuracy": round(m["balanced_accuracy"], 5),
                   "majority_baseline": round(m["majority_baseline"], 5), "hz": hz, "cadence": cad, "symbol": sym})

    # ---------------- 2) Expert pooled edge per horizon ----------------
    for hz in ALL_HORIZONS:
        row = perf["horizons"].get(hz)
        if not row:
            continue
        n = row["n"]; base = row["majority_baseline"]
        for nm, em in row["experts"].items():
            if nm == "AETHER":
                continue
            acc = em["accuracy"]; k = round(acc * n)
            p_maj = float(stats.norm.sf((acc - base) / math.sqrt(base * (1 - base) / max(n, 1) + 1e-12)))
            add("expert_model", f"{nm} beats the majority-class baseline at {HZ_META[hz][0]} (pooled OOS).",
                f"{nm} · {hz} · {row['coins']} coins · majority baseline {base*100:.2f}%", n,
                f"{acc*100:.2f}% raw accuracy (vs majority {(acc-base)*100:+.2f} pp)",
                acc - base, p_maj, extra={"model": nm, "hz": hz})

    # ---------------- 3) Feature signal scan (train-selected → validation-scored) ----------------
    for cad in CADENCES:
        pp = ARTIFACTS / f"pools_{cad}.joblib"
        if not pp.exists():
            continue
        pools = joblib.load(pp)
        for fi, (hz, _h) in enumerate([(h, d) for h, d in zip(CADENCE_HORIZONS[cad], [None] * len(CADENCE_HORIZONS[cad]))]):
            Xtr = np.concatenate([p["X_train"] for p in pools], axis=0)
            Ytr = np.concatenate([p["Y_train"] for p in pools], axis=0)[:, fi]
            Xva = np.concatenate([p["X_val"] for p in pools], axis=0)
            Yva = np.concatenate([p["Y_val"] for p in pools], axis=0)[:, fi]
            names = pools[0]["names"]
            tr_ok = np.isfinite(Ytr); va_ok = np.isfinite(Yva)
            Xt = Xtr[tr_ok].astype(np.float64); yt = Ytr[tr_ok].astype(np.float64)
            Xv = Xva[va_ok].astype(np.float64); yv = Yva[va_ok].astype(np.float64)
            yt_c = yt - yt.mean(); yv_c = yv - yv.mean()
            ics = []
            for j in range(Xt.shape[1]):
                x = Xt[:, j]
                sx = x.std()
                if sx < 1e-9:
                    ics.append(0.0); continue
                ics.append(float(np.mean((x - x.mean()) * yt_c) / (sx * (yt_c.std() + 1e-12))))
            order = np.argsort(-np.abs(np.array(ics)))[:4]
            for j in order:
                ic = ics[j]
                if abs(ic) < 1e-5:
                    continue
                pred = (np.sign(ic) * Xv[:, j]) > 0
                yb = yv > 0.5
                n = len(yv); acc = float((pred == yb).mean())
                n_up = int(yb.sum()); n_dn = n - n_up
                ru = float((pred[yb]).mean()) if n_up else 0.5
                rd = float((~pred[~yb]).mean()) if n_dn else 0.5
                bal = 0.5 * (ru + rd)
                se = 0.5 * math.sqrt(ru * (1 - ru) / max(n_up, 1) + rd * (1 - rd) / max(n_dn, 1))
                p_bal = float(stats.norm.sf((bal - 0.5) / (se + 1e-12)))
                base_rate = max(n_up, n_dn) / n
                add("feature_signal", f"Train-selected `{names[j]}` rule shows balanced skill at {HZ_META[hz][0]} (unseen validation).",
                    f"{names[j]} · {hz} · {cad} · sign from train IC, scored on validation", n,
                    f"balanced {bal*100:.2f}% ({(bal-0.5)*100:+.2f} pp) · raw {acc*100:.2f}% vs majority {base_rate*100:.2f}% · train IC {ic:+.4f}",
                    bal - 0.5, p_bal, extra={"feature": names[j], "hz": hz, "cadence": cad, "train_ic": round(ic, 5)})

    # ---------------- 4) Structural hypotheses ----------------
    ll_diff, acc_diff_vs_avg = [], []
    sel_diffs, sel_weights = [], []
    edge_1s, edge_other = [], []
    for cad, sym, hz, cell in cells:
        m = cell["metrics"]
        ex = cell["expert_metrics"]
        best_expert_ll = min(ex[nm]["log_loss"] for nm in EXPERT_ORDER if nm in ex)
        ll_diff.append(best_expert_ll - m["log_loss"])  # positive => stacker better
        if "AvgEnsemble" in ex:
            acc_diff_vs_avg.append(m["accuracy"] - ex["AvgEnsemble"]["accuracy"])
        s65 = m["selective"]["0.65"]
        if s65["accuracy"] is not None and s65["n"] >= 30:
            sel_diffs.append(s65["accuracy"] - m["accuracy"]); sel_weights.append(s65["n"])
        (edge_1s if cad == "1s" else edge_other).append(m["balanced_edge"])
    ll_diff = np.asarray(ll_diff); acc_diff_vs_avg = np.asarray(acc_diff_vs_avg)
    add("structural", "Per-coin Bayesian stacking lowers log loss versus the best single base expert in most coin × horizon cells.",
        "paired across all evaluated cells on untouched test", len(ll_diff),
        f"mean log-loss improvement {ll_diff.mean()*100:+.3f} (×10⁻²) · {int((ll_diff>0).sum())}/{len(ll_diff)} cells better",
        float(ll_diff.mean()), _ttest_greater(ll_diff), extra={"unit": "logloss_improvement"})
    add("structural", "Per-coin stacking beats the equal-weight probability average in directional accuracy.",
        "paired across all evaluated cells on untouched test", len(acc_diff_vs_avg),
        f"mean accuracy delta {acc_diff_vs_avg.mean()*100:+.3f} pp · {int((acc_diff_vs_avg>0).sum())}/{len(acc_diff_vs_avg)} cells better",
        float(acc_diff_vs_avg.mean()), _ttest_greater(acc_diff_vs_avg), extra={"unit": "accuracy_delta"})
    if sel_diffs:
        sd = np.asarray(sel_diffs); sw = np.asarray(sel_weights, dtype=float)
        wmean = float(np.sum(sd * sw) / sw.sum())
        add("structural", "Filtering to confidence ≥ 0.65 improves directional accuracy over full coverage.",
            "confidence-gated cells with ≥30 selective predictions", len(sd),
            f"weighted accuracy lift {wmean*100:+.2f} pp across {len(sd)} cells", wmean, _ttest_greater(sd))
    hz_edges = [(math.log10(HZ_META[hz][1]), perf["horizons"][hz]["balanced_edge"]) for hz in ALL_HORIZONS if hz in perf["horizons"]]
    if len(hz_edges) >= 5:
        xs = np.array([a for a, _ in hz_edges]); ys = np.array([b for _, b in hz_edges])
        rho, p2 = stats.spearmanr(xs, ys)
        p_one = (p2 / 2) if rho < 0 else 1 - p2 / 2
        add("structural", "Balanced directional edge decays as the forecast horizon lengthens (negative rank correlation between log horizon and pooled balanced edge).",
            "17 horizons · pooled OOS test balanced edge", len(hz_edges), f"Spearman ρ = {rho:+.3f}", float(rho), float(p_one), direction="negative")
    e1 = np.asarray(edge_1s); eo = np.asarray(edge_other)
    if len(e1) >= 3 and len(eo) >= 3:
        p_w = float(stats.ttest_ind(e1, eo, equal_var=False, alternative="greater").pvalue)
        add("structural", "1-second order-flow cells exhibit higher balanced directional edge than 1-minute-or-longer cells.",
            f"{len(e1)} seconds cells vs {len(eo)} minute/hour/long cells", len(e1) + len(eo),
            f"mean balanced edge {e1.mean()*100:+.3f} pp vs {eo.mean()*100:+.3f} pp", float(e1.mean() - eo.mean()), p_w)

    # ---------------- 5) Fee-aware viability per horizon ----------------
    for hz in ALL_HORIZONS:
        items = [(sym, cell) for cad, sym, hzz, cell in cells if hzz == hz]
        if not items:
            continue
        by_coin = {sym: cell["daily"].get("0.60", {}) for sym, cell in items}
        dates = sorted({d for dd in by_coin.values() for d in dd})
        daily = []
        for d in dates:
            vals = [dd[d] for dd in by_coin.values() if d in dd]
            if vals:
                daily.append(float(np.mean(vals)))
        daily = np.asarray(daily)
        if len(daily) == 0:
            add("fee_aware", f"After 24 bps round-trip costs, the confidence ≥ 0.60 paper strategy is profitable at {HZ_META[hz][0]}.",
                f"{hz} · conf≥0.60 · no threshold triggers on test", len(items), "0 trades · 0.00% net", 0.0, 1.0)
            continue
        eq = float(np.prod(1 + daily) - 1.0)
        p = _ttest_greater(daily)
        add("fee_aware", f"After 24 bps round-trip costs, the confidence ≥ 0.60 paper strategy produces positive daily returns at {HZ_META[hz][0]}.",
            f"{hz} · conf≥0.60 · equal-weight active-coin daily portfolio", len(daily),
            f"{eq*100:+.2f}% total net over {len(daily)} trading days ({daily.mean()*1e4:+.1f} bps/day mean)", eq, p)

    # ---------------- FDR + verdicts ----------------
    qs = bh_fdr([h["p_value"] for h in hyps])
    for h, q in zip(hyps, qs):
        h["q_value"] = float(q)
        val = h["metric_value"] if h["metric_value"] is not None else 0.0
        right_sign = (val > 0) if h.get("direction", "positive") == "positive" else (val < 0)
        if q < 0.05 and right_sign:
            h["verdict"] = "supported"
        elif q < 0.05 and not right_sign:
            h["verdict"] = "contrarian"
        else:
            h["verdict"] = "not_supported"
    for h in hyps:
        h.pop("direction", None)

    families = {}
    for key, label in [("ensemble_cell", "Ensemble cells"), ("expert_model", "Expert models"),
                       ("feature_signal", "Physical features"), ("structural", "Structural claims"),
                       ("fee_aware", "Fee-aware viability")]:
        rows = [h for h in hyps if h["family"] == key]
        families[key] = {
            "n": len(rows), "supported": sum(h["verdict"] == "supported" for h in rows),
            "contrarian": sum(h["verdict"] == "contrarian" for h in rows),
            "not_supported": sum(h["verdict"] == "not_supported" for h in rows),
            "min_q": min((h["q_value"] for h in rows), default=None),
        }
    n_sup = sum(h["verdict"] == "supported" for h in hyps)
    n_con = sum(h["verdict"] == "contrarian" for h in hyps)
    n_not = sum(h["verdict"] == "not_supported" for h in hyps)

    # Top supported discoveries: rank by effect size (not p-value), with diversity
    def effect_size(h):
        val = abs(h.get("metric_value") or 0.0)
        if h["family"] == "feature_signal":
            return val * 1.25  # out-of-sample train-selected physical signal
        if h["family"] == "structural":
            return val * 0.75
        if h["family"] == "ensemble_cell":
            return val
        return val * 0.5
    supported = [h for h in hyps if h["verdict"] == "supported"]
    top = sorted(supported, key=lambda h: (-effect_size(h), h["q_value"]))[:12]

    # Failed examples: concrete, honest
    fail_examples = []
    target = perf.get("target", {})
    fail_examples.append({"title": "The 90% accuracy goal is unmet — and drift can flatter raw accuracy",
                          "text": f"Best full-coverage horizon is {target.get('best_full_coverage_horizon',{}).get('hz','—')} at {target.get('best_full_coverage_horizon',{}).get('accuracy',0)*100:.2f}% raw, but its majority-class baseline is {target.get('best_full_coverage_horizon',{}).get('majority_baseline',0.5)*100:.2f}% and balanced accuracy is {target.get('best_full_coverage_horizon',{}).get('balanced_accuracy',0.5)*100:.2f}%. Only {target.get('cells_reaching_90',0)} of {perf['summary']['cells_evaluated']} cells reached 90% on n≥100."})
    fee_rows = [h for h in hyps if h["family"] == "fee_aware"]
    fee_sup = sum(h["verdict"] == "supported" for h in fee_rows)
    fail_examples.append({"title": f"Fees erase most short-horizon paper edges",
                          "text": f"At confidence ≥ 0.60 and 24 bps round-trip costs, {fee_sup}/{len(fee_rows)} horizons show statistically positive daily paper returns. Short horizons trade often and are dominated by costs."})
    decay = [h for h in hyps if h["family"] == "structural" and "decays" in h["hypothesis"]]
    if decay:
        h = decay[0]
        fail_examples.append({"title": "Edge does not survive long horizons reliably",
                              "text": f"Rank correlation between log horizon and edge: ρ={h['metric_value']:+.3f} (q={h['q_value']:.3g}). The verdict is '{h['verdict'].replace('_',' ')}'."})
    stack = [h for h in hyps if h["family"] == "structural" and "lowers log loss" in h["hypothesis"]]
    if stack:
        h = stack[0]
        fail_examples.append({"title": "Stacking is not universally superior",
                              "text": f"Stacker–best-expert log-loss deltas: {h['metric_label']} (q={h['q_value']:.3g}). Simple experts remain competitive in several regimes."})
    fail_examples.append({"title": "QAI is not quantum hardware",
                          "text": "The quantum-inspired interference expert is a classical network. It contributes one vote among seven; it does not outperform every classical baseline at every horizon."})

    notebook = [
        {"tag": "DATA SNAPSHOT", "title": f"{len(SYMBOLS)} spot assets · {len(ALL_HORIZONS)} horizons · 17 months of 1-minute history",
         "text": f"1-minute klines from {meta_doc['data_snapshot']['minute_history']['start']} to {meta_doc['data_snapshot']['minute_history']['end']} and 1-second order-flow klines for {len(SECOND_SYMBOLS)} majors from {meta_doc['data_snapshot']['second_history']['start']} to {meta_doc['data_snapshot']['second_history']['end']}, merged with 8-hour funding rates and daily Fear & Greed using backward as-of joins.", "tone": ""},
        {"tag": "FEATURE FOUNDRY", "title": "Causal feature families, lookahead-tested",
         "text": f"{' / '.join(f'{v} ({k})' for k, v in meta_doc['data_snapshot']['feature_count'].items())} features across momentum, order flow, volatility, fractal Hurst exponents, sign entropy, Ornstein–Uhlenbeck displacement, liquidity and macro regime. An automated test perturbs future bars and asserts past features are bit-identical.", "tone": "violet"},
        {"tag": "TRAIN / VALIDATION", "title": "Seven experts pooled across coins; per-coin Bayesian stacker",
         "text": "Base experts were fit on the training region only. Per-coin meta-stackers and browser field calibrators were fit on validation (train_end → val_end). The untouched test window was evaluated once.", "tone": ""},
        {"tag": "OUT-OF-SAMPLE TEST", "title": f"Weighted accuracy {perf['summary']['weighted_accuracy']*100:.2f}% over {perf['summary']['oos_predictions']:,} forecasts",
         "text": f"Best full-coverage horizon: {target.get('best_full_coverage_horizon',{}).get('hz','—')} at {target.get('best_full_coverage_horizon',{}).get('accuracy',0)*100:.2f}%. Every coin × horizon cell is reported independently; no failed cells were removed.", "tone": "amber"},
        {"tag": "HYPOTHESIS AUDIT", "title": f"{len(hyps):,} hypotheses · {n_sup} supported after BH-FDR · {n_not} not supported",
         "text": "Families: 270 ensemble cells, 136 expert edge tests, 68 train-selected physical feature rules on validation, structural meta/filter/decay claims, and 17 fee-aware viability tests. FDR significance does not imply economic profitability.", "tone": "violet"},
        {"tag": "TARGET 90", "title": "Not achieved — evidence preserved",
         "text": target.get("statement", ""), "tone": "amber"},
        {"tag": "NEXT EXPERIMENTS", "title": "What the lab is testing next",
         "text": "Deeper order-book state (queue imbalance, microprice, cancellation intensity), cross-asset lead-lag networks, regime-conditional expert re-training, asymmetric payoff calibration and longer live paper-trading cohorts before any claim is upgraded.", "tone": ""},
    ]

    doc = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_hypotheses": len(hyps), "n_fdr_supported": n_sup, "n_contrarian": n_con, "n_not_supported": n_not,
        "fdr_method": "Benjamini–Hochberg (q < 0.05)",
        "families": families, "hypotheses": hyps, "notebook": notebook,
        "failed_examples": fail_examples, "top_discoveries": top,
        "target_summary": target,
    }
    (DOCS_DATA / "research.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    # Update KPI in meta
    meta_doc["research"] = {"n_hypotheses": len(hyps), "n_fdr_supported": n_sup, "families": len(families)}
    (DOCS_DATA / "meta.json").write_text(json.dumps(meta_doc, separators=(",", ":")), encoding="utf-8")
    print(f"[research] {len(hyps)} hypotheses · supported={n_sup} · contrarian={n_con} · not_supported={n_not}")
    for k, v in families.items():
        print(f"  {k:15s} n={v['n']:>3} supported={v['supported']:>3} min_q={v['min_q']:.3g}")
    print("Top discoveries:")
    for h in top[:8]:
        print(f"  {h['id']} [{h['family']}] {h['metric_label']} · q={h['q_value']:.3g} · {h['hypothesis'][:100]}")
    return doc


if __name__ == "__main__":
    build()
