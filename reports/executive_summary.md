# Investment Committee Memo — Quantitative Equity & Portfolio Intelligence Terminal

*Generated automatically by `run_pipeline.py` covering 20 multi-sector equities + NIFTY50 benchmark (2021–2026), Ledoit-Wolf shrinkage covariance, Black-Litterman allocation, EM regime switching, walk-forward backtesting (15 bps tx costs), 10,000-path correlated Monte Carlo, and cross-sectional ML alpha modeling.*

---

## Executive Highlights

| Metric | Value |
| :--- | :--- |
| **Top Walk-Forward Strategy** | **WF Max Sharpe** (`CAGR 14.06%`, `Sharpe 0.445`) |
| **NIFTY50 Benchmark (OOS)** | `CAGR 10.46%`, `Sharpe 0.236`, `MaxDD -22.82%` |
| **Black-Litterman Risk Profile** | `MaxDD -23.76%`, `Sortino 0.528`, `Calmar 0.612`, `Beta 0.897` |
| **1-Day 95% VaR / CVaR (ES)** | Hist `1.44%` / CF `1.45%` / CVaR `1.97%` |
| **Ledoit-Wolf Shrinkage Intensity** | `0.0075` |
| **5Y Monte Carlo (₹10L Start)** | Median **₹18.64 L** (`P(2x)=41.5%`, `P(Loss)=2.63%`) |
| **Top ML Alpha Model (5-Fold OOS)** | **Ridge Regression** (Rank IC `+0.0611`, AUC `0.5404`) |
| **#1 QVM Factor Leader** | **WIPRO** (IT, Score `0.789`) |
| **Surveillance Anomalies Flagged** | `48` (Peak avg corr `0.702`) |

---

## Walk-Forward Out-of-Sample Backtest Leaderboard (Net of 15 bps Tx Costs)

| Strategy | CAGR | Excess vs BM | Ann. Vol | Sharpe | Max DD | Ann. Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| WF Max Sharpe | 14.06% | +3.61 pp | 16.34% | 0.445 | -19.05% | 242.2% |
| Momentum Top-8 | 11.34% | +0.88 pp | 15.86% | 0.286 | -22.26% | 425.4% |
| NIFTY50 Benchmark | 10.46% | +0.00 pp | 15.50% | 0.236 | -22.82% | 0.0% |
| Equal Weight | 10.03% | -0.43 pp | 15.23% | 0.212 | -19.92% | 27.7% |
| WF Risk Parity | 9.65% | -0.81 pp | 14.41% | 0.198 | -18.03% | 33.9% |
| WF Min Variance | 8.35% | -2.11 pp | 12.64% | 0.123 | -18.68% | 92.3% |

---

## Detected Market Regimes (3-State Gaussian EM)

| Regime | Trading Days (%) | Ann. Return | Ann. Vol | Avg VIX | Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bull / Low-Vol | 882 (57.1%) | +14.20% | 11.19% | 11.4 | 0.66 |
| Sideways / Transition | 512 (33.1%) | +24.67% | 16.00% | 15.8 | 1.12 |
| Bear / High-Vol Crisis | 152 (9.8%) | -16.10% | 26.74% | 25.8 | -0.86 |

---

## Multi-Factor Attribution & Crisis Stress Tests

- **Black-Litterman Annualized Alpha:** `+1.21%` (`t = +0.53`, `R² = 0.855`).
- **Worst Macro Crisis Scenario:** **Global Liquidity Crash** → Portfolio `-18.71%` vs. Benchmark `-21.30%` (relative cushion: **`+2.59 pp`**).
- **Exact Euler Risk Additivity:** Sum of `component_var_95_pct` equals total parametric 95% portfolio VaR.

---

## Cross-Sectional Walk-Forward ML Alpha Lab (5 Expanding Folds)

| Model | Mean Rank IC | Mean ROC-AUC | Hit Rate | L/S Quintile Spread (Ann.) |
| :--- | :---: | :---: | :---: | :---: |
| Ridge Regression | +0.0611 | 0.5404 | 53.4% | +10.72% |
| L2 Logistic | +0.0589 | 0.5377 | 52.4% | +13.49% |
| Gradient Boosted Trees | +0.0384 | 0.5275 | 51.7% | +6.43% |

---

## Post-Earnings Announcement Drift (SQL Query Highlights)

- Strong Beat bucket mean 5d return: **+2.77%** (87.5% positive drift)
- Strong Miss bucket mean 5d return: **-2.51%** (13.51% positive drift)

---

## ETL Feed Audit & Star-Schema Warehouse Integrity

- Duplicate price bars removed: **85**
- Missing closing prices repaired (ffill/bfill): **50**
- Negative/sentinel volumes repaired: **40**
- Missing fundamentals imputed (`P/E`, `ROE`): **14**, **14**
- Warehouse integrity: **0** foreign-key violations across **32,676** OHLCV bars, **480** quarterly filings, **460** earnings events, and **1,556** macro observations.

---

*Open `reports/dashboard.html` for the 10-tab interactive Bloomberg-style terminal, live Equity Screener, and SIP Wealth Simulator.*
