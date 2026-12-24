"""Optional FastAPI backend for AETHER Markets.

The public GitHub Pages deployment is fully static (JSON artifacts refreshed by
the autonomous GitHub Action / engine.live_cycle). This tiny API exposes the
same artifacts for local or containerised deployments and serves the dashboard.

Run:  uvicorn engine.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.config import DOCS, DOCS_DATA  # noqa: E402

app = FastAPI(title="AETHER Markets API", version="1.0.0",
              description="Autonomous multi-horizon crypto prediction intelligence. Research use only; not financial advice.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


def _read(name: str):
    p = DOCS_DATA / name
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"{name} not generated yet")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    live = _read("live.json") if (DOCS_DATA / "live.json").exists() else {}
    return {"status": "ok", "service": "aether-markets", "version": "1.0.0",
            "live_updated_at": live.get("updated_at"), "cycles": live.get("meta", {}).get("cycles")}


@app.get("/api/meta")
def meta(): return _read("meta.json")


@app.get("/api/performance")
def performance(): return _read("performance.json")


@app.get("/api/models")
def models(): return _read("models.json")


@app.get("/api/research")
def research(): return _read("research.json")


@app.get("/api/live")
def live(): return _read("live.json")


@app.get("/api/market")
def market(): return _read("market_cache.json")


@app.get("/api/evolution")
def evolution(): return _read("evolution.json")


@app.get("/api/forecast/{symbol}/{hz}")
def forecast(symbol: str, hz: str):
    state = _read("live.json")
    sym = symbol.upper().replace("-", "")
    rec = state.get("latest", {}).get(sym, {}).get(hz)
    if not rec:
        raise HTTPException(status_code=404, detail="No live forecast for that symbol/horizon yet (seconds horizons are computed in-browser by the Live Field Engine).")
    return rec


app.mount("/", StaticFiles(directory=str(DOCS), html=True), name="dashboard")
