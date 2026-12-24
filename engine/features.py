"""Causal, strictly no-lookahead feature engineering for AETHER.

Every feature at decision time t uses only bars with close_time <= t. Macro data
(Fear & Greed at 00:00 UTC, funding at funding timestamps) is attached with a
backward as-of join so a bar never sees a future print.

Three native cadences share the same physics / information-theoretic vocabulary:
  * 1s  -> microstructure (order flow, taker imbalance, short-horizon entropy)
  * 1m  -> intraday (momentum, mean reversion, volatility, liquidity)
  * 1h  -> swing / macro (multi-day drift, Hurst persistence, macro regime)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED, ROOT, SYMBOLS

EPS = 1e-12

CADENCE_WINDOWS = {
    "1s": {
        "ret": [1, 2, 3, 5, 10, 15, 20, 30, 60, 120, 300],
        "mom": [5, 15, 30, 60, 120, 300],
        "vol": [5, 15, 60, 300],
        "volrel": [5, 20, 60],
        "accel": (5, 20),
        "warmup": 320,
    },
    "1m": {
        "ret": [1, 2, 3, 5, 10, 15, 20, 30, 60, 120, 240, 720, 1440],
        "mom": [5, 20, 60, 240, 720],
        "vol": [5, 15, 60, 240, 1440],
        "volrel": [5, 20, 60],
        "accel": (5, 20),
        "warmup": 1460,
    },
    "1h": {
        "ret": [1, 2, 3, 6, 12, 24, 48, 72, 168, 336],
        "mom": [6, 12, 24, 72, 168, 336],
        "vol": [6, 24, 72, 336],
        "volrel": [6, 24, 72],
        "accel": (6, 24),
        "warmup": 350,
    },
}

# Compact subset implemented identically in the browser Live Core (docs/app.js)
# and exported to docs/data/field_models.json.
def core_feature_names(cadence: str) -> list[str]:
    w = CADENCE_WINDOWS[cadence]
    m = w["mom"]
    return [
        "ret_1", f"mom_{m[0]}", f"mom_{m[2]}", "rsi_14", "vol_ratio",
        "taker_imb_1", "taker_imb_5", "taker_imb_20", "obv_20",
        "vwap_dev_20", "eff_60", "hurst_60", "entropy_60", "ou_z_60",
        "autocorr1_60", "clv", "hour_sin", "hour_cos", "fng_c",
    ]


def _roll_corr(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    mx = x.rolling(window, min_periods=max(5, window // 2)).mean()
    my = y.rolling(window, min_periods=max(5, window // 2)).mean()
    mxy = (x * y).rolling(window, min_periods=max(5, window // 2)).mean()
    cov = mxy - mx * my
    vx = (x * x).rolling(window, min_periods=max(5, window // 2)).mean() - mx * mx
    vy = (y * y).rolling(window, min_periods=max(5, window // 2)).mean() - my * my
    return (cov / (np.sqrt(vx.clip(lower=0) * vy.clip(lower=0)) + EPS)).clip(-1, 1)


def _binary_entropy(p: pd.Series) -> pd.Series:
    p = p.clip(1e-6, 1 - 1e-6)
    return (-(p * np.log2(p) + (1 - p) * np.log2(1 - p))).clip(0, 1)


def attach_macro(df: pd.DataFrame, cadence: str) -> pd.DataFrame:
    """Backward as-of join of daily Fear & Greed and 8h funding rates."""
    df = df.copy()
    df["fng_c"] = 0.0
    df["fng_chg"] = 0.0
    df["funding_bps"] = 0.0
    df["funding_chg_bps"] = 0.0
    if "symbol" not in df.columns or len(df) == 0:
        return df
    sym = str(df["symbol"].iloc[0])
    macro_base = DATA_PROCESSED / "macro"
    if not (macro_base / "fng.parquet").exists():
        macro_base = ROOT / "data" / "macro_seed"
    # --- Fear & Greed (daily, timestamped 00:00 UTC) ---
    fng_path = macro_base / "fng.parquet"
    if fng_path.exists():
        fng = pd.read_parquet(fng_path).sort_values("date")
        fng["t"] = pd.to_datetime(fng["date"], utc=True).astype("int64") // 10**6
        # A value stamped on day D is only assumed public at 00:00 UTC of day D.
        fng["fng_c"] = ((fng["fng"] - 50.0) / 50.0).clip(-1, 1)
        fng["fng_chg"] = fng["fng_c"].diff().fillna(0.0).clip(-1, 1)
        bar_days = (df["open_time"].to_numpy() // 86_400_000) * 86_400_000
        j = np.searchsorted(fng["t"].to_numpy(), bar_days, side="right") - 1
        valid = j >= 0
        df.loc[valid, "fng_c"] = fng["fng_c"].to_numpy()[j[valid]]
        df.loc[valid, "fng_chg"] = fng["fng_chg"].to_numpy()[j[valid]]
    # --- Funding rates (8h) ---
    fpath = macro_base / f"funding_{sym}.parquet"
    if fpath.exists():
        fr = pd.read_parquet(fpath).sort_values("funding_time")
        if len(fr) > 0:
            fr["funding_bps"] = (fr["funding_rate"] * 10_000).clip(-25, 25)
            fr["funding_chg_bps"] = fr["funding_bps"].diff().fillna(0).clip(-25, 25)
            j = np.searchsorted(fr["funding_time"].to_numpy(), df["open_time"].to_numpy(), side="right") - 1
            valid = j >= 0
            df.loc[valid, "funding_bps"] = fr["funding_bps"].to_numpy()[j[valid]]
            df.loc[valid, "funding_chg_bps"] = fr["funding_chg_bps"].to_numpy()[j[valid]]
    return df


def compute_features(df: pd.DataFrame, cadence: str) -> tuple[list[str], np.ndarray]:
    """Return (feature_names, X float32 [n_bars, n_features]). NaN -> 0.

    Caller uses row index >= warmup as the valid training region.
    """
    cfg = CADENCE_WINDOWS[cadence]
    if "symbol" in df.columns:
        df = attach_macro(df, cadence)
    else:
        df = df.copy()
        for c in ["fng_c", "fng_chg", "funding_bps", "funding_chg_bps"]:
            if c not in df.columns:
                df[c] = 0.0
    o = df["open"].astype("float64")
    h = df["high"].astype("float64")
    l = df["low"].astype("float64")
    c = df["close"].astype("float64")
    v = df["volume"].clip(lower=0).astype("float64")
    qv = df["quote_volume"].clip(lower=0).astype("float64")
    tr = df["trades"].clip(lower=0).astype("float64")
    tb = df["taker_buy_base"].clip(lower=0).astype("float64")
    tbq = df["taker_buy_quote"].clip(lower=0).astype("float64")

    logc = np.log(c.clip(lower=EPS))
    r1 = logc.diff().fillna(0.0)
    sigma1 = r1.rolling(60, min_periods=10).std()
    sigma60 = sigma1.fillna(r1.ewm(span=60, min_periods=5).std()).fillna(0.0)
    feats: dict[str, pd.Series] = {}

    # 1) Multi-scale returns and drift z-scores
    for w in cfg["ret"]:
        rw = logc.diff(w)
        feats[f"ret_{w}"] = rw
        feats[f"_ret_{w}"] = rw
    for w in cfg["mom"]:
        m = feats[f"_ret_{w}"] / (sigma60 * np.sqrt(w) + EPS)
        feats[f"mom_{w}"] = m.clip(-5, 5)

    # 2) Oscillators / trend
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    feats["rsi_14"] = ((gain - loss) / (gain + loss + EPS)).clip(-1, 1)
    ema12 = logc.ewm(span=12, adjust=False).mean()
    ema26 = logc.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    feats["macd_hist"] = ((macd - macd_sig) / (sigma60 * np.sqrt(12) + EPS)).clip(-5, 5)
    sma20 = c.rolling(20, min_periods=5).mean()
    std20 = c.rolling(20, min_periods=5).std()
    feats["bb_pos_20"] = ((c - sma20) / (2 * std20 + EPS)).clip(-3, 3)
    low60 = l.rolling(60, min_periods=10).min()
    high60 = h.rolling(60, min_periods=10).max()
    feats["stoch_60"] = ((c - low60) / (high60 - low60 + EPS) - 0.5).clip(-0.5, 0.5)
    prev_c = c.shift(1)
    tr_ = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    feats["atr_14"] = (tr_.rolling(14, min_periods=5).mean() / (c + EPS)).clip(0, 0.2)

    # 3) Volatility / statistical mechanics (temperature, energy, jumps)
    vols = {}
    for w in cfg["vol"]:
        vols[w] = r1.rolling(w, min_periods=max(5, w // 3)).std().fillna(sigma60)
        feats[f"vol_{w}"] = vols[w]
    feats["vol_ratio"] = (vols[cfg["vol"][0]] / (vols[cfg["vol"][2]] + EPS)).clip(0, 10)
    feats["ewma_vol"] = r1.ewm(span=60, min_periods=5).std().fillna(0)
    feats["jump_60"] = (r1.abs().rolling(60, min_periods=10).max() / (sigma60 + EPS)).clip(0, 20)
    r2_ = r1 + r1.shift(1).fillna(0.0)
    v1_ = r1.rolling(60, min_periods=20).var()
    v2_ = r2_.rolling(60, min_periods=20).var()
    # Energy concentration ("temperature" proxy): |return| in units of local vol
    feats["jump_energy"] = (r1.abs() / (sigma60 + EPS)).clip(0, 10)
    # positive/negative energy asymmetry ("entropy production" proxy)
    pos_e = (r1.clip(lower=0) ** 2).rolling(60, min_periods=10).sum()
    neg_e = (r1.clip(upper=0) ** 2).rolling(60, min_periods=10).sum()
    feats["energy_asym_60"] = ((pos_e - neg_e) / (pos_e + neg_e + EPS)).clip(-1, 1)

    # 4) Candle geometry
    rng = (h - l)
    feats["range_1"] = (rng / (c + EPS)).clip(0, 0.3)
    feats["body"] = ((c - o) / (rng + EPS)).clip(-1, 1)
    feats["upper_wick"] = ((h - pd.concat([o, c], axis=1).max(axis=1)) / (rng + EPS)).clip(0, 1)
    feats["lower_wick"] = ((pd.concat([o, c], axis=1).min(axis=1) - l) / (rng + EPS)).clip(0, 1)
    feats["clv"] = (((c - l) - (h - c)) / (rng + EPS)).clip(-1, 1)
    feats["ret1_z"] = (r1 / (sigma60 + EPS)).clip(-8, 8)
    a_s, a_l = cfg["accel"]
    feats["accel"] = (
        feats[f"_ret_{a_s}"] / (sigma60 * np.sqrt(a_s) + EPS)
        - feats[f"_ret_{a_l}"] / (sigma60 * np.sqrt(a_l) + EPS)
    ).clip(-5, 5)

    # 5) Volume, liquidity and order flow
    v_nz = v + EPS
    for w in cfg["volrel"]:
        feats[f"vol_rel_{w}"] = np.log(v_nz / (v.rolling(w, min_periods=5).mean() + EPS)).clip(-6, 6)
    feats["trades_rel_20"] = np.log((tr + 1) / (tr.rolling(20, min_periods=5).mean() + 1)).clip(-6, 6)
    avg_trade = qv / (tr + 1)
    feats["avg_trade_rel_20"] = np.log((avg_trade + EPS) / (avg_trade.rolling(20, min_periods=5).mean() + EPS)).clip(-6, 6)
    taker_signed = 2 * tb - v  # positive = aggressive buys
    feats["taker_imb_1"] = (taker_signed / (v + EPS)).clip(-1, 1)
    for w in [5, 20, 60]:
        sum_v = v.rolling(w, min_periods=3).sum()
        feats[f"taker_imb_{w}"] = ((2 * tb.rolling(w, min_periods=3).sum() - sum_v) / (sum_v + EPS)).clip(-1, 1)
    ti5 = feats["taker_imb_5"]
    feats["ofi_z_20"] = ((ti5 - ti5.rolling(60, min_periods=10).mean()) / (ti5.rolling(60, min_periods=10).std() + 1e-6)).clip(-5, 5)
    for w in [20, 60]:
        sum_v = v.rolling(w, min_periods=5).sum()
        feats[f"obv_{w}"] = (taker_signed.rolling(w, min_periods=5).sum() / (sum_v + EPS)).clip(-1, 1)
    amihud = r1.abs() / (qv + 1.0)
    feats["amihud_rel_20"] = np.log((amihud.rolling(20, min_periods=5).mean() + 1e-15) /
                                    (amihud.rolling(240, min_periods=30).mean() + 1e-15)).clip(-6, 6)
    for w in [20, 60]:
        vwap = qv.rolling(w, min_periods=5).sum() / (v.rolling(w, min_periods=5).sum() + EPS)
        feats[f"vwap_dev_{w}"] = ((c / (vwap + EPS) - 1.0) / (sigma60 * np.sqrt(w) + EPS)).clip(-5, 5)

    # 6) Chaos / fractals / information theory
    absr = r1.abs()
    for w in [10, 60]:
        feats[f"eff_{w}"] = (logc.diff(w).abs() / (absr.rolling(w, min_periods=5).sum() + EPS)).clip(0, 1)
    for w in [60, 240]:
        v1 = r1.rolling(w, min_periods=20).var()
        r2w = r1 + r1.shift(1).fillna(0.0)
        v2 = r2w.rolling(w, min_periods=20).var()
        feats[f"hurst_{w}"] = (0.5 * np.log2((v2 + EPS) / (v1 + EPS))).clip(0, 1)
    up_ind = (r1 > 0).astype("float64")
    feats["entropy_60"] = _binary_entropy(up_ind.rolling(60, min_periods=20).mean())
    for lag, w in [(1, 60), (5, 60), (1, 240)]:
        feats[f"autocorr{lag}_{w}"] = _roll_corr(r1, r1.shift(lag).fillna(0.0), w)

    # 7) Stochastic differential / Ornstein-Uhlenbeck
    for w in [60, 240]:
        mu = logc.rolling(w, min_periods=20).mean()
        sd = logc.rolling(w, min_periods=20).std()
        feats[f"ou_z_{w}"] = ((logc - mu) / (sd + EPS)).clip(-5, 5)
    feats["ret_skew_60"] = r1.rolling(60, min_periods=20).skew().fillna(0).clip(-5, 5)
    feats["vol_of_vol_60"] = (sigma60.rolling(60, min_periods=20).std() / (sigma60.rolling(60, min_periods=20).mean() + EPS)).clip(0, 10)

    # 8) Cyclical time encodings (UTC)
    cadence_s = {"1s": 1, "1m": 60, "1h": 3600}[cadence]
    ts = pd.to_datetime(df["open_time"] + cadence_s * 1000, unit="ms", utc=True)
    angle_h = 2 * np.pi * (ts.dt.hour + ts.dt.minute / 60.0) / 24.0
    angle_d = 2 * np.pi * ts.dt.dayofweek / 7.0
    feats["hour_sin"] = pd.Series(np.sin(angle_h), index=df.index)
    feats["hour_cos"] = pd.Series(np.cos(angle_h), index=df.index)
    feats["dow_sin"] = pd.Series(np.sin(angle_d), index=df.index)
    feats["dow_cos"] = pd.Series(np.cos(angle_d), index=df.index)

    # 9) Macro regime
    feats["fng_c"] = df["fng_c"].clip(-1, 1).reset_index(drop=True)
    feats["fng_chg"] = df["fng_chg"].clip(-1, 1).reset_index(drop=True)
    feats["funding_bps"] = df["funding_bps"].clip(-25, 25).reset_index(drop=True)
    feats["funding_chg_bps"] = df["funding_chg_bps"].clip(-25, 25).reset_index(drop=True)

    # Preserve defined feature order, drop private helpers
    names = [k for k in feats if not k.startswith("_")]
    X = np.empty((len(df), len(names)), dtype=np.float32)
    for j, k in enumerate(names):
        X[:, j] = np.nan_to_num(feats[k].to_numpy(dtype="float64"), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return names, X


def load_bars(cadence: str, symbol: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA_PROCESSED / f"klines_{cadence}" / f"{symbol}.parquet")
    df["symbol"] = symbol
    return df


def validate_no_lookahead() -> None:
    """Smoke test: perturbing future bars must not change past features."""
    n = 600
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    df = pd.DataFrame({
        "open_time": np.arange(n) * 60_000, "close_time": (np.arange(n) + 1) * 60_000 - 1,
        "open": close * 0.999, "high": close * 1.001, "low": close * 0.998, "close": close,
        "volume": rng.random(n) * 10, "quote_volume": rng.random(n) * 1000,
        "trades": rng.integers(1, 100, n), "taker_buy_base": rng.random(n) * 5,
        "taker_buy_quote": rng.random(n) * 500, "fng_c": 0.0, "fng_chg": 0.0,
        "funding_bps": 0.0, "funding_chg_bps": 0.0,
    })
    names, x1 = compute_features(df, "1m")
    df2 = df.copy()
    df2.loc[500:, ["open", "high", "low", "close", "volume", "quote_volume"]] *= 1.7
    _, x2 = compute_features(df2, "1m")
    # Features at rows <= 499 may only use bars through that row, so perturbing 500+
    # must leave rows 400..499 bit-identical.
    assert np.allclose(x1[400:500], x2[400:500], atol=1e-7), "Lookahead detected in features"


if __name__ == "__main__":
    validate_no_lookahead()
    print("Feature causality test passed")
