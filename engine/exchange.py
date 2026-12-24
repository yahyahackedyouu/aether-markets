"""Public market-data adapters with Binance primary and Coinbase fallback.

No API keys are needed. All endpoints are public, read-only market data.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

BINANCE = "https://api.binance.com"
BINANCE_FAPI = "https://fapi.binance.com"
COINBASE = "https://api.exchange.coinbase.com"
UA = {"User-Agent": "AetherMarkets/1.0 (+https://github.com/yahyahackedyouu/aether-markets)"}
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]


def _session():
    s = requests.Session()
    s.headers.update(UA)
    return s


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_time(series: pd.Series) -> pd.Series:
    v = pd.to_numeric(series, errors="coerce").astype("int64")
    if len(v) and int(v.iloc[len(v) // 2]) > 10**14:
        v = v // 1000
    return v


def _binance_klines(symbol: str, interval: str, limit: int = 1500, session=None) -> pd.DataFrame:
    s = session or _session()
    r = s.get(f"{BINANCE}/api/v3/klines", params={"symbol": symbol, "interval": interval, "limit": 1000}, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"binance {r.status_code}: {r.text[:120]}")
    rows = r.json()
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("binance empty response")
    df = df.iloc[:, :11]
    df.columns = COLS
    df["open_time"] = _normalize_time(df["open_time"])
    df["close_time"] = _normalize_time(df["close_time"])
    if len(df) >= 1000 and limit > 1000:
        end_ms = int(df["open_time"].iloc[0]) - 1
        r2 = s.get(f"{BINANCE}/api/v3/klines", params={
            "symbol": symbol, "interval": interval, "limit": min(1000, limit - len(df) + 50), "endTime": end_ms
        }, timeout=20)
        if r2.status_code == 200:
            d2 = pd.DataFrame(r2.json())
            if not d2.empty:
                d2 = d2.iloc[:, :11]
                d2.columns = COLS
                d2["open_time"] = _normalize_time(d2["open_time"])
                d2["close_time"] = _normalize_time(d2["close_time"])
                df = pd.concat([d2, df], ignore_index=True)
    df = df.drop_duplicates("open_time").sort_values("open_time").tail(limit).reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["trades"] = pd.to_numeric(df["trades"], errors="coerce").fillna(0).astype("int64")
    return df[COLS]


def _coinbase_range(symbol: str, granularity: int, start_ms: int, end_ms: int, session=None) -> pd.DataFrame:
    s = session or _session()
    product = symbol.replace("USDT", "-USD")
    frames = []
    cur_end = end_ms
    # Coinbase allows max 300 candles per request.
    guard = 0
    while cur_end > start_ms and guard < 40:
        guard += 1
        cur_start = max(start_ms, cur_end - 300 * granularity * 1000)
        try:
            r = s.get(f"{COINBASE}/products/{product}/candles", params={
                "granularity": granularity, "start": _iso(cur_start), "end": _iso(cur_end)
            }, timeout=20)
            if r.status_code != 200:
                break
            rows = r.json()
        except Exception:
            break
        if not rows:
            break
        d = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
        frames.append(d)
        cur_end = int(d["t"].min()) * 1000 - 1
        if len(d) < 290:
            # Possibly reached listing start or API cap; try one more only if range remains
            time.sleep(0.05)
        time.sleep(0.09)
    if not frames:
        raise RuntimeError("coinbase empty response")
    d = pd.concat(frames, ignore_index=True).drop_duplicates("t").sort_values("t")
    ot = d["t"].astype("int64") * 1000
    df = pd.DataFrame({
        "open_time": ot.to_numpy(), "open": d["open"].astype(float).to_numpy(),
        "high": d["high"].astype(float).to_numpy(), "low": d["low"].astype(float).to_numpy(),
        "close": d["close"].astype(float).to_numpy(), "volume": d["volume"].astype(float).to_numpy(),
        "close_time": ot.to_numpy() + granularity * 1000 - 1,
        "quote_volume": (d["volume"].astype(float) * d["close"].astype(float)).to_numpy(),
        "trades": np.zeros(len(d), dtype=np.int64),
        "taker_buy_base": (d["volume"].astype(float) * 0.5).to_numpy(),
        "taker_buy_quote": (d["volume"].astype(float) * d["close"].astype(float) * 0.5).to_numpy(),
    })
    df = df[(df.open_time >= start_ms) & (df.open_time <= end_ms - granularity * 1000 + 1)]
    return df.reset_index(drop=True)


def fetch_latest_klines(symbol: str, interval: str = "1m", limit: int = 1600, session=None):
    """Return (DataFrame, exchange_name). Binance first, Coinbase fallback."""
    s = session or _session()
    try:
        df = _binance_klines(symbol, interval, limit, s)
        if len(df) >= 250:
            return df, "Binance"
    except Exception:
        pass
    gran = 60 if interval == "1m" else 3600
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - (limit + 5) * gran * 1000
    df = _coinbase_range(symbol, gran, start_ms, now_ms, s).tail(limit).reset_index(drop=True)
    if len(df) < 100:
        raise RuntimeError(f"no candles for {symbol} {interval}")
    return df, "Coinbase"


def fetch_close_range(symbol: str, interval: str, start_open_ms: int, end_open_ms: int,
                      session=None, prefer: str = "Binance"):
    """Return (dict open_time_ms -> close, exchange) covering target resolution bars."""
    s = session or _session()

    def from_binance():
        r = s.get(f"{BINANCE}/api/v3/klines", params={
            "symbol": symbol, "interval": interval, "startTime": int(start_open_ms),
            "endTime": int(end_open_ms) + (60_000 if interval == "1m" else 3_600_000), "limit": 1000
        }, timeout=20)
        if r.status_code != 200:
            raise RuntimeError(f"binance {r.status_code}")
        rows = r.json()
        if not rows:
            raise RuntimeError("empty")
        out = {}
        for row in rows:
            t = int(row[0])
            if t > 10**14:
                t //= 1000
            out[t] = float(row[4])
        return out

    def from_coinbase():
        gran = 60 if interval == "1m" else 3600
        df = _coinbase_range(symbol, gran, start_open_ms, end_open_ms + gran * 1000, s)
        return {int(t): float(c) for t, c in zip(df["open_time"], df["close"])}

    order = [from_coinbase, from_binance] if prefer == "Coinbase" else [from_binance, from_coinbase]
    for i, fn in enumerate(order):
        try:
            out = fn()
            if out:
                return out, ("Coinbase" if (fn is from_coinbase) else "Binance")
        except Exception:
            continue
    return {}, prefer


def fetch_derivatives_snapshot(symbol: str, session=None) -> dict:
    """Latest Binance USD-M futures positioning snapshot (5m period endpoints)."""
    s = session or _session()
    out = {}
    jobs = [
        ("oi", f"{BINANCE_FAPI}/futures/data/openInterestHist"),
        ("acct", f"{BINANCE_FAPI}/futures/data/topLongShortAccountRatio"),
        ("pos", f"{BINANCE_FAPI}/futures/data/topLongShortPositionRatio"),
        ("taker", f"{BINANCE_FAPI}/futures/data/takerlongshortRatio"),
        ("glob", f"{BINANCE_FAPI}/futures/data/globalLongShortAccountRatio"),
    ]
    for key, url in jobs:
        try:
            r = s.get(url, params={"symbol": symbol, "period": "5m", "limit": 1}, timeout=12)
            if r.status_code != 200:
                continue
            rows = r.json()
            if not rows:
                continue
            x = rows[-1]
            if key == "oi":
                out["open_interest"] = float(x.get("sumOpenInterest", 0) or 0)
                out["oi_value"] = float(x.get("sumOpenInterestValue", 0) or 0)
                out["ts"] = int(x.get("timestamp", 0) or 0)
            elif key == "acct":
                out["top_account_long"] = float(x.get("longAccount", 0) or 0)
                out["long_short_ratio"] = float(x.get("longShortRatio", 0) or 0)
            elif key == "pos":
                out["top_position_ratio"] = float(x.get("longShortRatio", 0) or 0)
            elif key == "taker":
                out["taker_ratio"] = float(x.get("buySellRatio", 0) or 0)
            elif key == "glob":
                out["global_long_short"] = float(x.get("longShortRatio", 0) or 0)
        except Exception:
            continue
    return out


def fetch_orderbook_snapshot(symbol: str, session=None) -> dict:
    """Top-20 Binance spot order book liquidity snapshot."""
    s = session or _session()
    try:
        r = s.get(f"{BINANCE}/api/v3/depth", params={"symbol": symbol, "limit": 20}, timeout=12)
        if r.status_code != 200:
            return {}
        j = r.json()
        bids = [(float(p), float(q)) for p, q in j.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in j.get("asks", [])]
        if not bids or not asks:
            return {}
        bq = sum(q for _, q in bids); aq = sum(q for _, q in asks)
        bn = sum(p * q for p, q in bids); an = sum(p * q for p, q in asks)
        bb, ba = bids[0][0], asks[0][0]
        return {"bid_qty": bq, "ask_qty": aq, "imbalance": (bq - aq) / (bq + aq + 1e-12),
                "notional_imbalance": (bn - an) / (bn + an + 1e-12),
                "spread_bps": (ba - bb) / ((ba + bb) / 2.0) * 10000.0,
                "best_bid": bb, "best_ask": ba}
    except Exception:
        return {}


def fetch_market_snapshot(symbols: list[str], session=None) -> dict:
    """24h tickers, funding and Fear & Greed. Degrades gracefully."""
    s = session or _session()
    out = {"tickers": {}, "funding": {}, "fng": None, "okx": {}, "source": "Binance"}
    try:
        r = s.get(f"{BINANCE}/api/v3/ticker/24hr", timeout=20)
        r.raise_for_status()
        want = set(symbols)
        for t in r.json():
            if t["symbol"] in want:
                out["tickers"][t["symbol"]] = {
                    "price": float(t["lastPrice"]), "change24h": float(t["priceChangePercent"]),
                    "volume24h": float(t["quoteVolume"]), "high24h": float(t["highPrice"]),
                    "low24h": float(t["lowPrice"]), "weightedAvg": float(t["weightedAvgPrice"]),
                }
    except Exception:
        out["source"] = "Coinbase"
        for sym in symbols:
            try:
                df, _ = fetch_latest_klines(sym, "1m", 1600, s)
                last = float(df["close"].iloc[-1])
                day_ago = float(df["close"].iloc[max(0, len(df) - 1441)])
                out["tickers"][sym] = {
                    "price": last, "change24h": (last / day_ago - 1) * 100,
                    "volume24h": float(df["quote_volume"].tail(1440).sum()),
                    "high24h": float(df["high"].tail(1440).max()),
                    "low24h": float(df["low"].tail(1440).min()),
                }
            except Exception:
                pass
    try:
        r = s.get("https://fapi.binance.com/fapi/v1/premiumIndex", timeout=15)
        if r.status_code == 200:
            want = set(symbols)
            for x in r.json():
                if x.get("symbol") in want:
                    out["funding"][x["symbol"]] = {
                        "fundingRate": float(x.get("lastFundingRate", 0) or 0),
                        "markPrice": float(x.get("markPrice", 0) or 0),
                    }
    except Exception:
        pass
    try:
        r = s.get("https://api.alternative.me/fng/?limit=2", timeout=15)
        if r.status_code == 200:
            rows = r.json().get("data", [])
            if rows:
                out["fng"] = {"value": int(rows[0]["value"]), "label": rows[0]["value_classification"],
                              "prev": int(rows[1]["value"]) if len(rows) > 1 else None}
    except Exception:
        pass
    # OKX public spot reference (cached for browser display; OKX does not send CORS headers)
    try:
        r = s.get("https://www.okx.com/api/v5/market/tickers?instType=SPOT", timeout=15)
        if r.status_code == 200:
            for x in r.json().get("data", []):
                inst = x.get("instId", "")
                if inst.endswith("-USDT"):
                    sym = inst.replace("-", "")
                    if sym in symbols:
                        out["okx"][sym] = float(x.get("last", 0) or 0)
    except Exception:
        pass
    return out


if __name__ == "__main__":
    now = int(time.time() * 1000)
    for sym in ["BTCUSDT", "SOLUSDT"]:
        df, ex = fetch_latest_klines(sym, "1m", 1600)
        print(sym, ex, len(df), datetime.fromtimestamp(df.open_time.iloc[0] / 1000, tz=timezone.utc),
              datetime.fromtimestamp(df.open_time.iloc[-1] / 1000, tz=timezone.utc), df.close.iloc[-1])
        closes, ex2 = fetch_close_range(sym, "1m", int(df.open_time.iloc[-3]), int(df.open_time.iloc[-1]))
        print("   range", ex2, len(closes))
