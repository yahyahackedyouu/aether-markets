"""Alternative data: derivatives positioning, liquidation proxy and on-chain macro.

Sources (all public, no keys):
  * Binance USD-M futures data endpoints (open interest, top-trader long/short
    account & position ratios, taker buy/sell ratio, global long/short ratio)
  * DeFiLlama historical total DeFi TVL and stablecoin circulating supply
  * Binance Vision spot 1m klines (already processed) for forward returns
  * Binance USD-M funding history (already processed macro parquet)

Raw liquidation feeds are not publicly available here; we test an explicit
liquidation-cascade *proxy*: price drop combined with open-interest contraction.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats

from .config import DATA_PROCESSED, SECOND_SYMBOLS, SYMBOLS

FAPI = "https://fapi.binance.com"
UA = {"User-Agent": "AetherMarkets-research/1.0"}
DERIV_DIR = DATA_PROCESSED / "derivatives"
ONCHAIN_DIR = DATA_PROCESSED / "onchain"
ENDPOINTS = {
    "oi": f"{FAPI}/futures/data/openInterestHist",
    "acct": f"{FAPI}/futures/data/topLongShortAccountRatio",
    "pos": f"{FAPI}/futures/data/topLongShortPositionRatio",
    "taker": f"{FAPI}/futures/data/takerlongshortRatio",
    "glob": f"{FAPI}/futures/data/globalLongShortAccountRatio",
}


def _get(session, url, params, tries=3):
    for k in range(tries):
        try:
            r = session.get(url, params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                time.sleep(2 + 2 * k)
                continue
            return None
        except Exception:
            time.sleep(0.6 * (k + 1))
    return None


def fetch_derivatives_history(symbols=None, period="5m", limit=500, max_age_hours=6.0):
    """Download / refresh 5m futures positioning snapshots for each symbol."""
    symbols = symbols or SYMBOLS
    DERIV_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session(); session.headers.update(UA)
    written = []
    for sym in symbols:
        path = DERIV_DIR / f"{sym}_{period}.parquet"
        if path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600:
            continue
        merged = {}
        for key, url in ENDPOINTS.items():
            rows = _get(session, url, {"symbol": sym, "period": period, "limit": min(limit, 500)})
            if not rows:
                continue
            for x in rows:
                ts = int(x.get("timestamp", 0) or 0)
                if ts <= 0:
                    continue
                rec = merged.setdefault(ts, {"symbol": sym, "ts": ts})
                if key == "oi":
                    rec["open_interest"] = float(x.get("sumOpenInterest", 0) or 0)
                    rec["oi_value"] = float(x.get("sumOpenInterestValue", 0) or 0)
                elif key == "acct":
                    rec["acct_long"] = float(x.get("longAccount", 0) or 0)
                    rec["acct_longshort"] = float(x.get("longShortRatio", 0) or 0)
                elif key == "pos":
                    rec["pos_long"] = float(x.get("longAccount", 0) or 0)
                    rec["pos_longshort"] = float(x.get("longShortRatio", 0) or 0)
                elif key == "taker":
                    rec["taker_ratio"] = float(x.get("buySellRatio", 0) or 0)
                elif key == "glob":
                    rec["glob_longshort"] = float(x.get("longShortRatio", 0) or 0)
            time.sleep(0.05)
        if merged:
            df = pd.DataFrame(sorted(merged.values(), key=lambda x: x["ts"]))
            # attach most recent 8h funding rate known at or before each 5m timestamp
            fp = DATA_PROCESSED / "macro" / f"funding_{sym}.parquet"
            if fp.exists():
                fr = pd.read_parquet(fp).sort_values("funding_time")[["funding_time", "funding_rate"]]
                df = pd.merge_asof(df.sort_values("ts"), fr, left_on="ts", right_on="funding_time", direction="backward")
            df.to_parquet(path, index=False)
            written.append(sym)
    return written


def fetch_onchain_macro(max_age_hours=12.0):
    """Daily DeFi TVL and stablecoin supply from DeFiLlama (public, no key)."""
    ONCHAIN_DIR.mkdir(parents=True, exist_ok=True)
    out = ONCHAIN_DIR / "defillama_daily.parquet"
    if out.exists() and (time.time() - out.stat().st_mtime) < max_age_hours * 3600:
        return False
    s = requests.Session(); s.headers.update(UA)
    try:
        tvl_rows = s.get("https://api.llama.fi/v2/historicalChainTvl", timeout=40).json()
    except Exception:
        tvl_rows = []
    try:
        st_rows = s.get("https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=1", timeout=40).json()
    except Exception:
        st_rows = []
    tvl = {int(r["date"]): float(r.get("tvl", 0) or 0) for r in tvl_rows if r.get("date")}
    stab = {}
    for r in st_rows:
        try:
            ts = int(r["date"])
            v = r.get("totalCirculating", {}).get("peggedUSD")
            if v is None:
                v = r.get("totalCirculatingUSD", {}).get("peggedUSD", 0)
            stab[ts] = float(v or 0)
        except Exception:
            continue
    dates = sorted(set(tvl) | set(stab))
    if not dates:
        return False
    df = pd.DataFrame({"ts": dates,
                       "tvl": [tvl.get(d, np.nan) for d in dates],
                       "stablecoin_usd": [stab.get(d, np.nan) for d in dates]}).sort_values("ts")
    df["date"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    df.to_parquet(out, index=False)
    return True


def _returns_5m_frame(symbols):
    frames = []
    for sym in symbols:
        p = DATA_PROCESSED / "klines_1m" / f"{sym}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["open_time", "close"])
        df["ts"] = (df["open_time"] // 300_000) * 300_000
        g = df.groupby("ts")["close"].last().sort_index()
        frames.append(pd.DataFrame({"ts": g.index, "close": g.values, "symbol": sym}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _balanced_eval(pred_up, y):
    n = len(y); n_up = int(y.sum()); n_dn = n - n_up
    ru = float((pred_up[y == 1]).mean()) if n_up else 0.5
    rd = float((~pred_up[y == 0]).mean()) if n_dn else 0.5
    acc = float((pred_up == y.astype(bool)).mean())
    bal = 0.5 * (ru + rd)
    base = max(n_up, n_dn) / n if n else 0.5
    se = 0.5 * math.sqrt(ru * (1 - ru) / max(n_up, 1) + rd * (1 - rd) / max(n_dn, 1))
    p = float(stats.norm.sf((bal - 0.5) / (se + 1e-12)))
    return {"n": n, "accuracy": acc, "balanced_accuracy": bal, "majority_baseline": base,
            "edge": bal - 0.5, "p_value": p, "recall_up": ru, "recall_down": rd}


def evaluate_derivatives(symbols=None, max_hypotheses=36):
    """Causal train-sign → eval-split tests on derivatives / liquidation proxy features."""
    fetch_derivatives_history(symbols or SYMBOLS)
    symbols = symbols or SYMBOLS
    rets = _returns_5m_frame(symbols)
    if rets.empty:
        return []
    df = rets.sort_values(["symbol", "ts"]).reset_index(drop=True)
    for h in (1, 3, 6, 12, 24):  # 5m, 15m, 30m, 1h, 2h
        df[f"fwd_{h}"] = df.groupby("symbol")["close"].shift(-h) / df["close"] - 1.0
    df["ret_1"] = df.groupby("symbol")["close"].pct_change(fill_method=None)
    # merge positioning
    parts = []
    for sym in symbols:
        p = DERIV_DIR / f"{sym}_5m.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            if len(d):
                parts.append(d)
    if not parts:
        return []
    pos = pd.concat(parts, ignore_index=True).sort_values(["symbol", "ts"])
    df = df.merge(pos, on=["symbol", "ts"], how="inner", suffixes=("", "_pos"))
    if len(df) < 500:
        return []
    # feature engineering per symbol (trailing / causal only)
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
    feats = {}
    g = df.groupby("symbol")
    for w in (1, 3, 12):
        feats[f"oi_chg_{w}"] = g["open_interest"].pct_change(w, fill_method=None).clip(-0.2, 0.2)
    for name in ("acct_longshort", "pos_longshort", "taker_ratio", "glob_longshort"):
        if name not in df.columns:
            continue
        x = np.log(df[name].clip(1e-4, 1e4))
        mu = x.groupby(df["symbol"]).transform(lambda s: s.rolling(48, min_periods=12).mean())
        sd = x.groupby(df["symbol"]).transform(lambda s: s.rolling(48, min_periods=12).std())
        feats[f"{name}_z48"] = ((x - mu) / (sd + 1e-9)).clip(-4, 4)
        feats[f"{name}_chg_3"] = x.groupby(df["symbol"]).diff(3).clip(-3, 3)
    # liquidation proxy: price drop with OI contraction (forced deleveraging flush)
    feats["liq_flush"] = ((-df["ret_1"]).clip(lower=0) * (-feats["oi_chg_1"]).clip(lower=0)) ** 0.5
    feats["oi_price_div"] = feats["oi_chg_3"].fillna(0) * np.sign(df["ret_1"].fillna(0))
    for k, v in feats.items():
        df[k] = v
    feature_names = [k for k in feats if k in df.columns]
    rng = np.random.default_rng(20261224)
    hyps = []
    # chronological split within each symbol: first 55% train (sign selection), last 45% eval
    split = df.groupby("symbol")["ts"].transform(lambda s: s.quantile(0.55))
    df["_is_eval"] = df["ts"] > split
    for horizon in (1, 3, 6, 12, 24):
        ycol = f"fwd_{horizon}"
        for feat in feature_names:
            sub = df[[feat, ycol, "_is_eval", "symbol"]].dropna()
            if len(sub) < 800:
                continue
            tr = sub[~sub["_is_eval"]]; ev = sub[sub["_is_eval"]]
            if len(tr) < 300 or len(ev) < 300:
                continue
            x_tr = tr[feat].to_numpy(float); y_tr = (tr[ycol].to_numpy(float) > 0).astype(float)
            if np.std(x_tr) < 1e-9:
                continue
            ic_train = float(np.corrcoef(x_tr, y_tr)[0, 1])
            if abs(ic_train) < 0.01:
                continue
            x_ev = ev[feat].to_numpy(float); y_ev = (ev[ycol].to_numpy(float) > 0).astype(int)
            pred = (np.sign(ic_train) * x_ev) > 0
            m = _balanced_eval(pred, y_ev)
            hyps.append({
                "family": "derivatives_flow",
                "hypothesis": f"`{feat}` shows balanced directional skill on {horizon*5}m forward returns (Binance USD-M positioning).",
                "scope": f"pooled {sub['symbol'].nunique()} symbols · 5m bars · train sign → later 45% eval",
                "n": m["n"],
                "metric_label": f"balanced {m['balanced_accuracy']*100:.2f}% ({m['edge']*100:+.2f} pp) · raw {m['accuracy']*100:.2f}% vs base {m['majority_baseline']*100:.2f}% · train corr {ic_train:+.3f}",
                "metric_value": round(m["edge"], 6), "p_value": m["p_value"],
                "extra": {"feature": feat, "forward_bars": horizon, "forward_minutes": horizon * 5,
                          "train_corr": round(ic_train, 5), "raw_accuracy": round(m["accuracy"], 5),
                          "majority_baseline": round(m["majority_baseline"], 5), "source": "binance_usdm_positioning"},
            })
    # keep strongest per horizon to bound batch size, diverse features
    hyps.sort(key=lambda h: abs(h["extra"]["train_corr"]), reverse=True)
    selected, per_h = [], {}
    for h in hyps:
        fh = h["extra"]["forward_bars"]
        if per_h.get(fh, 0) >= 6:
            continue
        per_h[fh] = per_h.get(fh, 0) + 1
        selected.append(h)
        if len(selected) >= max_hypotheses:
            break
    return selected


def evaluate_onchain(max_hypotheses=15):
    """Test DeFi TVL / stablecoin supply changes against next-day major returns."""
    fetch_onchain_macro()
    p = ONCHAIN_DIR / "defillama_daily.parquet"
    if not p.exists():
        return []
    oc = pd.read_parquet(p).sort_values("date").reset_index(drop=True)
    for col in ("tvl", "stablecoin_usd"):
        oc[f"{col}_chg1"] = oc[col].pct_change(1)
        oc[f"{col}_chg7"] = oc[col].pct_change(7)
    out = []
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        fp = DATA_PROCESSED / "klines_1m" / f"{sym}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp, columns=["open_time", "close"])
        df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
        daily = df.groupby("date")["close"].last().reset_index()
        daily["fwd_ret"] = daily["close"].shift(-1) / daily["close"] - 1.0
        m = daily.merge(oc, on="date", how="left").dropna(subset=["fwd_ret"]).sort_values("date").reset_index(drop=True)
        cut = int(len(m) * 0.70)
        m["_is_eval"] = np.arange(len(m)) >= cut
        for feat in ("tvl_chg1", "tvl_chg7", "stablecoin_usd_chg1", "stablecoin_usd_chg7"):
            sub = m[[feat, "fwd_ret", "_is_eval"]].dropna()
            tr = sub[~sub["_is_eval"]]; ev = sub[sub["_is_eval"]]
            if len(tr) < 80 or len(ev) < 30:
                continue
            x_tr = tr[feat].to_numpy(float); y_tr = (tr["fwd_ret"].to_numpy(float) > 0).astype(float)
            if np.std(x_tr) < 1e-12:
                continue
            ic = float(np.corrcoef(x_tr, y_tr)[0, 1])
            if abs(ic) < 0.01:
                continue
            x_ev = ev[feat].to_numpy(float); y_ev = (ev["fwd_ret"].to_numpy(float) > 0).astype(int)
            mm = _balanced_eval((np.sign(ic) * x_ev) > 0, y_ev)
            out.append({
                "family": "onchain_macro",
                "hypothesis": f"`{feat}` (DeFiLlama daily on-chain macro) shows balanced skill on next-day {sym[:-4]} direction.",
                "scope": f"{sym} · daily · train 70% sign → last 30% eval",
                "n": mm["n"],
                "metric_label": f"balanced {mm['balanced_accuracy']*100:.2f}% ({mm['edge']*100:+.2f} pp) · raw {mm['accuracy']*100:.2f}% vs base {mm['majority_baseline']*100:.2f}% · train corr {ic:+.3f}",
                "metric_value": round(mm["edge"], 6), "p_value": mm["p_value"],
                "extra": {"feature": feat, "symbol": sym, "train_corr": round(ic, 5), "source": "defillama_daily"},
            })
    out.sort(key=lambda h: -abs(h["extra"]["train_corr"]))
    return out[:max_hypotheses]


if __name__ == "__main__":
    t0 = time.time()
    w = fetch_derivatives_history(max_age_hours=0)
    oc = fetch_onchain_macro(max_age_hours=0)
    dh = evaluate_derivatives()
    oh = evaluate_onchain()
    print(json.dumps({"deriv_updated": len(w), "onchain_updated": oc, "deriv_hypotheses": len(dh),
                      "onchain_hypotheses": len(oh), "seconds": round(time.time() - t0, 1),
                      "top_deriv": [h["metric_label"] for h in dh[:3]],
                      "top_onchain": [h["metric_label"] for h in oh[:3]]}, indent=2))
