"""AETHER Markets — shared configuration."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
DOCS = ROOT / "docs"
DOCS_DATA = DOCS / "data"

# 20 liquid spot pairs on Binance. All OHLCV is from Binance Vision (UTC).
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "TRXUSDT", "BCHUSDT", "SUIUSDT", "AAVEUSDT",
    "NEARUSDT", "ATOMUSDT", "FILUSDT", "ARBUSDT", "APTUSDT",
]

# Symbols with 1-second historical order-flow bars (top liquid majors).
SECOND_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]

COIN_META = {
    "BTCUSDT": ("Bitcoin", "BTC"), "ETHUSDT": ("Ethereum", "ETH"),
    "SOLUSDT": ("Solana", "SOL"), "BNBUSDT": ("BNB", "BNB"),
    "XRPUSDT": ("XRP", "XRP"), "DOGEUSDT": ("Dogecoin", "DOGE"),
    "ADAUSDT": ("Cardano", "ADA"), "AVAXUSDT": ("Avalanche", "AVAX"),
    "LINKUSDT": ("Chainlink", "LINK"), "LTCUSDT": ("Litecoin", "LTC"),
    "DOTUSDT": ("Polkadot", "DOT"), "TRXUSDT": ("TRON", "TRX"),
    "BCHUSDT": ("Bitcoin Cash", "BCH"), "SUIUSDT": ("Sui", "SUI"),
    "AAVEUSDT": ("Aave", "AAVE"), "NEARUSDT": ("NEAR Protocol", "NEAR"),
    "ATOMUSDT": ("Cosmos", "ATOM"), "FILUSDT": ("Filecoin", "FIL"),
    "ARBUSDT": ("Arbitrum", "ARB"), "APTUSDT": ("Aptos", "APT"),
}

# History windows (UTC). Binance Vision publishes a day's file after UTC midnight.
MINUTE_START = "2025-11-01"
MINUTE_END = "2026-12-22"
SECOND_START = "2026-11-01"
SECOND_END = "2026-12-22"

# Horizons in seconds, grouped by native bar cadence.
HORIZONS = {
    "1s": [("5s", 5), ("10s", 10), ("15s", 15), ("30s", 30), ("60s", 60)],
    "1m": [
        ("1m", 1), ("5m", 5), ("15m", 15), ("30m", 30),
        ("1h", 60), ("2h", 120), ("4h", 240), ("8h", 480),
        ("12h", 720), ("24h", 1440),
    ],
    "1h": [("3d", 72), ("7d", 168)],
}

HORIZON_SECONDS = {
    "5s": 5, "10s": 10, "15s": 15, "30s": 30, "60s": 60,
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400, "8h": 28800,
    "12h": 43200, "24h": 86400, "3d": 259200, "7d": 604800,
}
ALL_HORIZONS = ["5s", "10s", "15s", "30s", "60s", "1m", "5m", "15m", "30m",
                "1h", "2h", "4h", "8h", "12h", "24h", "3d", "7d"]
SHORT_HORIZONS = ["5s", "10s", "15s", "30s", "60s"]

CADENCE_SECONDS = {"1s": 1, "1m": 60, "1h": 3600}
CADENCE_HORIZONS = {k: [name for name, _ in v] for k, v in HORIZONS.items()}

# Chronological split boundaries (UTC) — never randomly shuffled.
SPLITS = {
    "1m": {"train_end": "2026-08-15", "val_end": "2026-10-15"},
    "1h": {"train_end": "2026-08-15", "val_end": "2026-10-15"},
    "1s": {"train_end": "2026-12-01", "val_end": "2026-12-10"},
}

# Backtest trading costs (binance spot taker both legs, bps) + slippage (bps).
FEE_BPS = 10.0
SLIPPAGE_BPS = 2.0

RNG_SEED = 20261224

def env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)
