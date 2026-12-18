"""Optional multi-page Streamlit Quantitative Terminal.

Run after installing optional dependencies:
    pip install streamlit plotly yfinance
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DIR  # noqa: E402

st.set_page_config(page_title="Quant Portfolio Intelligence Terminal", layout="wide")


@st.cache_data
def load_all() -> dict:
    return {
        "lb": pd.read_csv(PROCESSED_DIR / "backtest_leaderboard.csv"),
        "eq": pd.read_csv(PROCESSED_DIR / "backtest_equity_curves.csv", index_col=0, parse_dates=True),
        "scr": pd.read_csv(PROCESSED_DIR / "asset_screener.csv"),
        "opt": pd.read_csv(PROCESSED_DIR / "optimizer_summary.csv"),
        "weights": pd.read_csv(PROCESSED_DIR / "optimal_weights.csv"),
        "reg": pd.read_csv(PROCESSED_DIR / "regime_summary.csv"),
        "risk": pd.read_csv(PROCESSED_DIR / "risk_desk_metrics.csv"),
        "mc": pd.read_csv(PROCESSED_DIR / "monte_carlo_fan.csv"),
        "mc_sum": json.loads((PROCESSED_DIR / "monte_carlo_summary.json").read_text(encoding="utf-8")),
        "ml": pd.read_csv(PROCESSED_DIR / "alpha_ml_summary.csv"),
        "stress": pd.read_csv(PROCESSED_DIR / "macro_stress_tests.csv"),
        "anom": pd.read_csv(PROCESSED_DIR / "market_anomalies.csv"),
    }


if not (PROCESSED_DIR / "backtest_leaderboard.csv").exists():
    st.error("Run `python run_pipeline.py` first.")
    st.stop()

d = load_all()
st.title("Quantitative Equity & Portfolio Intelligence Terminal")
st.caption("Ledoit-Wolf · Black-Litterman · EM Regimes · Walk-Forward Backtest · 10,000-Path Monte Carlo · ML Alpha Lab")

t1, t2, t3, t4, t5 = st.tabs(["Backtest & Frontier", "Equity Screener", "Risk & Regimes", "Monte Carlo", "ML Alpha & Surveillance"])

with t1:
    top = d["lb"].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top Strategy", str(top["strategy"]))
    c2.metric("Out-of-Sample CAGR", f"{top['cagr_pct']}%", f"{top['excess_cagr_pp']:+.2f} pp vs BM")
    c3.metric("Sharpe Ratio", f"{top['sharpe_ratio']}")
    c4.metric("Max Drawdown", f"{top['max_drawdown_pct']}%")
    st.plotly_chart(px.line(d["eq"], title="Walk-Forward Equity Curves (Net of 15 bps Tx Costs)"), use_container_width=True)
    st.dataframe(d["lb"], use_container_width=True)

with t2:
    sec_sel = st.multiselect("Filter Sectors", sorted(d["scr"]["sector"].unique()), default=sorted(d["scr"]["sector"].unique()))
    st.dataframe(d["scr"][d["scr"]["sector"].isin(sec_sel)], use_container_width=True)

with t3:
    st.dataframe(d["risk"], use_container_width=True)
    st.plotly_chart(px.bar(d["stress"], x="scenario", y=["portfolio_impact_pct", "benchmark_impact_pct"], barmode="group", title="Macro Crisis Stress Tests"), use_container_width=True)
    st.dataframe(d["reg"], use_container_width=True)

with t4:
    ms = d["mc_sum"]
    k1, k2, k3 = st.columns(3)
    k1.metric("5Y Median Wealth (₹10L)", f"₹{ms['terminal_median']/1e5:.1f} L")
    k2.metric("Prob. of Doubling", f"{ms['prob_double_pct']}%")
    k3.metric("Prob. of Loss", f"{ms['prob_loss_pct']}%")
    st.plotly_chart(px.line(d["mc"], x="year", y=["p05", "p25", "p50", "p75", "p95"], title="10,000-Path Correlated GBM Fan Chart"), use_container_width=True)

with t5:
    st.dataframe(d["ml"], use_container_width=True)
    st.dataframe(d["anom"].head(25), use_container_width=True)
