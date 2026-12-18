"""Production FastAPI REST Service exposing Quant Terminal analytics & live BSM pricing.

Run:
    pip install fastapi uvicorn
    uvicorn api.main:app --reload --port 8000
Docs:
    http://localhost:8000/docs
"""

from __future__ import annotations

import json
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.config import PROCESSED_DIR
from src.options_greeks_lab import bsm_price_and_greeks, solve_implied_vol

app = FastAPI(
    title="Quantitative Equity & Portfolio Intelligence API",
    version="2.0.0",
    description="REST API serving multi-factor equity screening, optimal weights, risk desk metrics, stat-arb pairs, yield curve & real-time Black-Scholes Greeks.",
)


class BSMRequest(BaseModel):
    spot: float = Field(..., gt=0, examples=[32000.0])
    strike: float = Field(..., gt=0, examples=[32500.0])
    days_to_expiry: float = Field(..., gt=0, le=3650, examples=[30.0])
    risk_free_rate: float = Field(0.068, ge=0, le=0.5)
    volatility: float = Field(..., gt=0.01, le=2.5, examples=[0.145])
    option_type: Literal["call", "put"] = "call"


def _load_csv_records(fname: str) -> list[dict]:
    p = PROCESSED_DIR / fname
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"{fname} not found. Run `python run_pipeline.py` first.")
    return pd.read_csv(p).to_dict(orient="records")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "quant-portfolio-intelligence-api", "version": "2.0.0"}


@app.get("/api/v1/screener")
def get_screener(sector: str | None = Query(None, description="Optional sector filter")) -> list[dict]:
    rows = _load_csv_records("asset_screener.csv")
    if sector:
        rows = [r for r in rows if r["sector"].lower() == sector.lower()]
    return rows


@app.get("/api/v1/optimizer/weights")
def get_optimal_weights() -> dict:
    return {
        "summary": _load_csv_records("optimizer_summary.csv"),
        "weights": _load_csv_records("optimal_weights.csv"),
    }


@app.get("/api/v1/backtest/leaderboard")
def get_backtest_leaderboard() -> list[dict]:
    return _load_csv_records("backtest_leaderboard.csv")


@app.get("/api/v1/risk/metrics")
def get_risk_metrics() -> dict:
    return {
        "portfolio_metrics": _load_csv_records("risk_desk_metrics.csv"),
        "euler_component_var": _load_csv_records("component_var.csv"),
        "stress_tests": _load_csv_records("macro_stress_tests.csv"),
    }


@app.get("/api/v1/stat-arb/pairs")
def get_stat_arb_pairs() -> dict:
    s_path = PROCESSED_DIR / "stat_arb_summary.json"
    summary = json.loads(s_path.read_text(encoding="utf-8")) if s_path.exists() else {}
    return {"summary": summary, "top_pairs": _load_csv_records("stat_arb_top_pairs.csv")}


@app.get("/api/v1/fixed-income/yield-curve")
def get_yield_curve() -> dict:
    p_path = PROCESSED_DIR / "nelson_siegel_params.json"
    params = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else {}
    return {"parameters": params, "curve": _load_csv_records("yield_curve_nelson_siegel.csv")}


@app.post("/api/v1/options/bsm")
def price_bsm_option(req: BSMRequest) -> dict:
    T = req.days_to_expiry / 365.0
    greeks = bsm_price_and_greeks(req.spot, req.strike, T, req.risk_free_rate, req.volatility, req.option_type)
    iv_check = solve_implied_vol(greeks["price"], req.spot, req.strike, T, req.risk_free_rate, req.option_type)
    return {
        **{k: round(v, 5) for k, v in greeks.items()},
        "iv_roundtrip_check": round(iv_check, 5),
    }
