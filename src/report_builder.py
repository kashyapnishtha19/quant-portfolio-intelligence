"""Generate dynamic Institutional Investment Committee Memo from pipeline outputs."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import EXEC_SUMMARY_PATH, ensure_directories


def _lakhs(v: float) -> str:
    return f"₹{v / 1e5:.2f} L"


def build_executive_summary(
    sql_res: dict[str, pd.DataFrame],
    factor_res: dict[str, Any],
    reg_res: dict[str, Any],
    opt_res: dict[str, Any],
    risk_res: dict[str, Any],
    bt_res: dict[str, Any],
    mc_res: dict[str, Any],
    ml_res: dict[str, Any],
    anom_res: dict[str, Any],
    etl_report: dict[str, Any],
) -> None:
    ensure_directories()
    lb = bt_res["leaderboard"]
    top_bt = lb.iloc[0]
    bm_bt = lb[lb["strategy"] == "NIFTY50 Benchmark"].iloc[0]
    blm = risk_res["bl_metrics"]
    mcs = mc_res["summary"]
    ml_s = ml_res["summary"]
    top_ml = ml_s.iloc[0]
    reg_s = reg_res["summary"]
    fa = risk_res["factor_attribution"]
    alpha_row = fa[fa["factor"] == "Alpha (Ann. %)"].iloc[0]
    stress = risk_res["stress_tests"]
    worst_st = stress.sort_values("portfolio_impact_pct").iloc[0]
    top_qvm = factor_res["screener"].iloc[0]
    pead = sql_res["earnings_surprise_pead"]
    audit = etl_report["cleaning_audit"]
    integ = etl_report["warehouse_integrity"]

    lb_md = "\n".join(
        f"| {r.strategy} | {r.cagr_pct:.2f}% | {r.excess_cagr_pp:+.2f} pp | {r.ann_vol_pct:.2f}% | {r.sharpe_ratio:.3f} | {r.max_drawdown_pct:.2f}% | {r.ann_turnover_pct:.1f}% |"
        for r in lb.itertuples(index=False)
    )
    reg_md = "\n".join(
        f"| {r.detected_regime} | {r.days} ({r.time_share_pct:.1f}%) | {r.ann_return_pct:+.2f}% | {r.ann_vol_pct:.2f}% | {r.avg_vix:.1f} | {r.sharpe:.2f} |"
        for r in reg_s.itertuples(index=False)
    )
    ml_md = "\n".join(
        f"| {r.model} | {r.mean_rank_ic:+.4f} | {r.mean_roc_auc:.4f} | {r.mean_hit_rate_pct:.1f}% | {r.mean_ls_spread_ann_pct:+.2f}% |"
        for r in ml_s.itertuples(index=False)
    )

    md = f"""# Investment Committee Memo — Quantitative Equity & Portfolio Intelligence Terminal

*Generated automatically by `run_pipeline.py` covering 20 multi-sector equities + NIFTY50 benchmark (2021–2026), Ledoit-Wolf shrinkage covariance, Black-Litterman allocation, EM regime switching, walk-forward backtesting (15 bps tx costs), 10,000-path correlated Monte Carlo, and cross-sectional ML alpha modeling.*

---

## Executive Highlights

| Metric | Value |
| :--- | :--- |
| **Top Walk-Forward Strategy** | **{top_bt['strategy']}** (`CAGR {top_bt['cagr_pct']}%`, `Sharpe {top_bt['sharpe_ratio']}`) |
| **NIFTY50 Benchmark (OOS)** | `CAGR {bm_bt['cagr_pct']}%`, `Sharpe {bm_bt['sharpe_ratio']}`, `MaxDD {bm_bt['max_drawdown_pct']}%` |
| **Black-Litterman Risk Profile** | `MaxDD {blm['max_drawdown_pct']}%`, `Sortino {blm['sortino_ratio']}`, `Calmar {blm['calmar_ratio']}`, `Beta {blm['beta']}` |
| **1-Day 95% VaR / CVaR (ES)** | Hist `{blm['var_95_hist_pct']}%` / CF `{blm['var_95_cf_pct']}%` / CVaR `{blm['cvar_95_pct']}%` |
| **Ledoit-Wolf Shrinkage Intensity** | `{opt_res['shrinkage']:.4f}` |
| **5Y Monte Carlo (₹10L Start)** | Median **{_lakhs(mcs['terminal_median'])}** (`P(2x)={mcs['prob_double_pct']}%`, `P(Loss)={mcs['prob_loss_pct']}%`) |
| **Top ML Alpha Model (5-Fold OOS)** | **{top_ml['model']}** (Rank IC `{top_ml['mean_rank_ic']:+.4f}`, AUC `{top_ml['mean_roc_auc']:.4f}`) |
| **#1 QVM Factor Leader** | **{top_qvm['ticker']}** ({top_qvm['sector']}, Score `{top_qvm['qvm_alpha_score']}`) |
| **Surveillance Anomalies Flagged** | `{anom_res['summary']['total_anomalies_flagged']}` (Peak avg corr `{anom_res['summary']['peak_pairwise_corr']}`) |

---

## Walk-Forward Out-of-Sample Backtest Leaderboard (Net of 15 bps Tx Costs)

| Strategy | CAGR | Excess vs BM | Ann. Vol | Sharpe | Max DD | Ann. Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{lb_md}

---

## Detected Market Regimes (3-State Gaussian EM)

| Regime | Trading Days (%) | Ann. Return | Ann. Vol | Avg VIX | Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: |
{reg_md}

---

## Multi-Factor Attribution & Crisis Stress Tests

- **Black-Litterman Annualized Alpha:** `{alpha_row['exposure']:+.2f}%` (`t = {alpha_row['t_stat']:+.2f}`, `R² = {alpha_row['model_r2']:.3f}`).
- **Worst Macro Crisis Scenario:** **{worst_st['scenario']}** → Portfolio `{worst_st['portfolio_impact_pct']:+.2f}%` vs. Benchmark `{worst_st['benchmark_impact_pct']:+.2f}%` (relative cushion: **`{worst_st['relative_cushion_pp']:+.2f} pp`**).
- **Exact Euler Risk Additivity:** Sum of `component_var_95_pct` equals total parametric 95% portfolio VaR.

---

## Cross-Sectional Walk-Forward ML Alpha Lab (5 Expanding Folds)

| Model | Mean Rank IC | Mean ROC-AUC | Hit Rate | L/S Quintile Spread (Ann.) |
| :--- | :---: | :---: | :---: | :---: |
{ml_md}

---

## Post-Earnings Announcement Drift (SQL Query Highlights)

- Strong Beat bucket mean 5d return: **{pead.iloc[0]['avg_post_5d_ret_pct']:+.2f}%** ({pead.iloc[0]['positive_drift_pct']}% positive drift)
- Strong Miss bucket mean 5d return: **{pead.iloc[-1]['avg_post_5d_ret_pct']:+.2f}%** ({pead.iloc[-1]['positive_drift_pct']}% positive drift)

---

## ETL Feed Audit & Star-Schema Warehouse Integrity

- Duplicate price bars removed: **{audit['duplicate_bars_removed']}**
- Missing closing prices repaired (ffill/bfill): **{audit['missing_closes_repaired']}**
- Negative/sentinel volumes repaired: **{audit['negative_volumes_repaired']}**
- Missing fundamentals imputed (`P/E`, `ROE`): **{audit['missing_pe_imputed']}**, **{audit['missing_roe_imputed']}**
- Warehouse integrity: **{integ['fk_violations']}** foreign-key violations across **{integ['rows_daily_prices']:,}** OHLCV bars, **{integ['rows_fundamentals']}** quarterly filings, **{integ['rows_earnings']}** earnings events, and **{integ['rows_macro']:,}** macro observations.

---

*Open `reports/dashboard.html` for the 10-tab interactive Bloomberg-style terminal, live Equity Screener, and SIP Wealth Simulator.*
"""
    EXEC_SUMMARY_PATH.write_text(md, encoding="utf-8")
