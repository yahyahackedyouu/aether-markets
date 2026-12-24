"""Download and normalize Binance Vision klines + macro data.

Sources:
  * Spot klines: https://data.binance.vision (public, free, UTC, no key required)
  * Funding rates: Binance USD-M futures public API
  * Fear & Greed: alternative.me public API

Raw archives are parsed in memory and never retained; normalized Parquet is written
to data/processed. All timestamps are UTC milliseconds.
"""
from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.config import (  # noqa: E402
    DATA_PROCESSED, DATA_RAW, MINUTE_END, MINUTE_START, SECOND_END, SECOND_START,
    SECOND_SYMBOLS, SYMBOLS,
)

VISION = "https://data.binance.vision/data/spot"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def _month_iter(start: str, end: str):
    s = date.fromisoformat(start).replace(day=1)
    e = date.fromisoformat(end)
    y, m = s.year, s.month
    while (y, m) <= (e.year, e.month):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m > 12:
            y, m = y + 1, 1


def _dates(start: str, end: str):
    d = date.fromisoformat(start)
    e = date.fromisoformat(end)
    while d <= e:
        yield d.isoformat()
        d += timedelta(days=1)


def _fetch(url: str, session: requests.Session, tries: int = 4) -> bytes | None:
    for attempt in range(tries):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def _parse_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        name = zf.namelist()[0]
        raw = zf.read(name)
    first = raw[:200].split(b"\n", 1)[0]
    has_header = b"open_time" in first or b"Open time" in first
    df = pd.read_csv(
        io.BytesIO(raw), header=0 if has_header else None,
        names=None if has_header else COLS, usecols=range(11),
    )
    df = df.iloc[:, :11]
    df.columns = COLS[:11]
    return df


def fetch_klines(symbol: str, cadence: str, start: str, end: str,
                 out_dir: Path, session: requests.Session | None = None) -> dict:
    """Download a date range of klines. Monthly archives + daily archives."""
    session = session or requests.Session()
    session.headers["User-Agent"] = "AetherMarkets-research/1.0"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    months = [m for m in _month_iter(start, end) if m < end[:7]]
    month_set = set(months)
    # Daily files: from start until end of the month *only if* end is in that month;
    # otherwise full months are fetched monthly and remaining days daily.
    daily_dates = []
    for d in _dates(start, end):
        if d[:7] in month_set:
            # If start isn't the first of the month, monthly archive includes earlier
            # days (harmless but wasteful); still fetch monthly and skip dailies.
            continue
        daily_dates.append(d)
    # For the start month not fully covered, monthly still contains extra days.
    miss = 0
    for m in months:
        url = f"{VISION}/monthly/klines/{symbol}/{cadence}/{symbol}-{cadence}-{m}.zip"
        content = _fetch(url, session)
        if content is None:
            miss += 1
            continue
        frames.append(_parse_zip(content))
    for d in daily_dates:
        url = f"{VISION}/daily/klines/{symbol}/{cadence}/{symbol}-{cadence}-{d}.zip"
        content = _fetch(url, session)
        if content is None:
            miss += 1
            continue
        frames.append(_parse_zip(content))
    if not frames:
        raise RuntimeError(f"No klines for {symbol} {cadence}")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("open_time").sort_values("open_time")
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["trades"] = pd.to_numeric(df["trades"], errors="coerce").fillna(0).astype("int64")
    # Binance Vision switched many archives to microsecond timestamps; normalize to ms.
    ot = pd.to_numeric(df["open_time"], errors="coerce").astype("int64")
    ct = pd.to_numeric(df["close_time"], errors="coerce").astype("int64")
    if ot.iloc[len(ot) // 2] > 10**14:
        ot = ot // 1000
        ct = ct // 1000
    df["open_time"] = ot
    df["close_time"] = ct
    # Keep only the requested UTC date range.
    start_ms = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int((datetime.fromisoformat(end) + timedelta(days=1)).replace(tzinfo=timezone.utc).timestamp() * 1000)
    df = df[(df.open_time >= start_ms) & (df.open_time < end_ms)].reset_index(drop=True)
    # Drop obviously empty bars (no trades and zero OHLC).
    df = df[df["close"] > 0].reset_index(drop=True)
    path = out_dir / f"{symbol}.parquet"
    df.to_parquet(path, index=False, compression="zstd")
    return {"symbol": symbol, "cadence": cadence, "rows": int(len(df)),
            "start": int(df.open_time.iloc[0]), "end": int(df.open_time.iloc[-1]),
            "missing_archives": miss, "path": str(path)}


def _job(args):
    symbol, cadence, start, end, out_dir = args
    try:
        return fetch_klines(symbol, cadence, start, end, Path(out_dir))
    except Exception as exc:  # noqa: BLE001
        return {"symbol": symbol, "cadence": cadence, "error": str(exc)}


def fetch_macro(symbols: list[str]) -> dict:
    """Funding-rate history (8h) and Fear & Greed history (daily)."""
    out = DATA_PROCESSED / "macro"
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "AetherMarkets-research/1.0"
    # Fear & Greed: full daily history.
    try:
        r = session.get("https://api.alternative.me/fng/?limit=0&format=json", timeout=30)
        r.raise_for_status()
        rows = [{"date": datetime.fromtimestamp(int(x["timestamp"]), tz=timezone.utc).strftime("%Y-%m-%d"),
                 "fng": float(x["value"])} for x in r.json()["data"]]
        fng = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
        fng.to_parquet(out / "fng.parquet", index=False)
    except Exception as exc:  # noqa: BLE001
        print("FNG fetch failed:", exc)
    start_ms = int(datetime(2025, 10, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime(2026, 12, 31, tzinfo=timezone.utc).timestamp() * 1000)
    for sym in symbols:
        frames = []
        cursor = start_ms
        try:
            while cursor < end_ms:
                url = ("https://fapi.binance.com/fapi/v1/fundingRate?symbol=" + sym +
                       f"&startTime={cursor}&endTime={end_ms}&limit=1000")
                r = session.get(url, timeout=30)
                if r.status_code == 429:
                    time.sleep(5)
                    continue
                r.raise_for_status()
                data = r.json()
                if not data:
                    break
                frames.extend(data)
                nxt = int(data[-1]["fundingTime"]) + 1
                if nxt <= cursor or len(data) < 1000:
                    break
                cursor = nxt
            if frames:
                fdf = pd.DataFrame(frames)
                fdf = pd.DataFrame({
                    "funding_time": fdf["fundingTime"].astype("int64"),
                    "funding_rate": fdf["fundingRate"].astype(float),
                    "mark_price": fdf["markPrice"].astype(float),
                }).drop_duplicates("funding_time").sort_values("funding_time")
                fdf.to_parquet(out / f"funding_{sym}.parquet", index=False)
        except Exception as exc:  # noqa: BLE001
            print(f"Funding fetch failed {sym}: {exc}")
        time.sleep(0.15)
    return {"macro_dir": str(out)}


def run(cadence: str, symbols: list[str], start: str, end: str, workers: int = 8):
    out_dir = DATA_PROCESSED / f"klines_{cadence}"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, cadence, start, end, str(out_dir)) for s in symbols]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_job, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if "error" in res:
                print(f"  [FAIL] {res['symbol']}: {res['error']}", flush=True)
            else:
                print(f"  [OK] {res['symbol']:10s} {res['rows']:>9,d} rows  missing={res['missing_archives']}", flush=True)
    manifest_path = DATA_PROCESSED / f"manifest_{cadence}.json"
    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def resample_hourly():
    """Aggregate 1-minute parquet into UTC 1-hour bars for long-horizon models."""
    out_dir = DATA_PROCESSED / "klines_1h"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sym in SYMBOLS:
        src = DATA_PROCESSED / "klines_1m" / f"{sym}.parquet"
        if not src.exists():
            continue
        df = pd.read_parquet(src)
        df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df = df.set_index("dt")
        agg = df.resample("1h", label="left", closed="left").agg({
            "open_time": "first", "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum", "close_time": "last",
            "quote_volume": "sum", "trades": "sum", "taker_buy_base": "sum",
            "taker_buy_quote": "sum",
        }).dropna(subset=["close"])
        for c in ["open_time", "close_time", "trades"]:
            agg[c] = agg[c].astype("int64")
        agg = agg.reset_index(drop=True)
        agg.to_parquet(out_dir / f"{sym}.parquet", index=False, compression="zstd")
        print(f"  [1h] {sym}: {len(agg):,} bars", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "1m"
    if mode == "1m":
        run("1m", SYMBOLS, MINUTE_START, MINUTE_END, workers=8)
        resample_hourly()
        fetch_macro(SYMBOLS)
    elif mode == "1s":
        run("1s", SECOND_SYMBOLS, SECOND_START, SECOND_END, workers=6)
    elif mode == "macro":
        fetch_macro(SYMBOLS)
    elif mode == "1h":
        resample_hourly()
