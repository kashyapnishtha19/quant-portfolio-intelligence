# Quantitative Equity & Portfolio Intelligence Terminal

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kashyapnishtha19/quant-portfolio-intelligence/blob/main/notebooks/02_Google_Colab_One_Click_Terminal.ipynb)

An **institutional-grade, 18-technology Quantitative Finance & Data Engineering capstone** combining **Python · SQL (SQLite + PostgreSQL) · Excel (.xlsx) · Power BI · Tableau · Looker/LookML · MATLAB/Octave · R · Jupyter · Google Colab · dbt · Apache Spark (PySpark) · Apache Airflow · FastAPI · Docker/Compose · HTML/JS/SVG · Streamlit · PDF Factsheet · GitHub Actions CI**.

> **Zero fragile runtime dependencies:** Runs 100% locally out of the box with just `numpy`, `pandas`, `scipy`, `matplotlib`, and Python's standard library — plus an optional live NSE connector (`yfinance`) and interactive `streamlit` app.

---

## System Architecture

```mermaid
flowchart TB
    A["Multi-Sector Market Feeds<br/>(OHLCV, Fundamentals, Macro, Earnings)"] --> B["ETL & Feed Repair Pipeline<br/>(Dedupe, FFill, Envelope Check)"]
    B --> C["SQLite Star-Schema Warehouse<br/>(6 Tables, Strict FKs, Indexes)"]
    C --> D["10 Institutional SQL Queries<br/>(PEAD, ADV, Valuation, Regimes)"]
    C --> E["Factor Engine<br/>(20+ Tech, Liq & QVM Factors)"]
    C --> F["3-State EM Regime Model<br/>(Bull / Sideways / Crisis)"]
    C --> G["Portfolio Optimizer<br/>(LW, MinVar, MaxSR, ERC, CVaR, BL)"]
    G --> H["Risk Desk Engine<br/>(VaR/CVaR, Euler RC, Factor OLS, Stress)"]
    C --> I["Walk-Forward Backtester<br/>(5 Strategies, 15 bps Tx Costs)"]
    G --> J["10,000-Path Monte Carlo<br/>(Cholesky GBM Fan Chart)"]
    E --> K["Cross-Sectional ML Alpha Lab<br/>(5 Folds: Ridge, L2 LR, NumPy GBT)"]
    C --> L["Anomaly Surveillance<br/>(Volume Shocks, Tail Z, Corr)"]
    D & F & H & I & J & K & L --> M["10-Tab Interactive Terminal<br/>+ 12 PNGs + IC Memo + Streamlit"]
```

---

## Full Module Suite

| Module | Institutional Capabilities |
| :--- | :--- |
| **`sql/schema.sql` & `sql/analytics_queries.sql`** | 6-table normalized star schema + 10 CTE/window-function SQL queries (valuation multiples, sector summary, annual rankings, ADV liquidity quartiles, Post-Earnings Announcement Drift, regime benchmark stats, composite QVM leaders, volume shock days). |
| **`src/etl_pipeline.py`** | Audits & fixes duplicate bars, missing closes (`ffill/bfill`), negative volumes, OHLC envelope violations, and missing fundamental ratios. |
| **`src/live_yfinance_connector.py`** | Optional live Yahoo Finance NSE data connector (`python run_pipeline.py --live`). |
| **`src/factor_engine.py`** | RSI-14, MACD, Bollinger %B, Parkinson volatility, 12-1 momentum, Amihud illiquidity, 52W high distance, Sharpe, CAPM Beta/Alpha, and composite **Quality–Value–Momentum (QVM)** score. |
| **`src/regime_detection.py`** | Unsupervised pure-NumPy **3-State Gaussian EM Regime Model** with posterior state probabilities & Markov transition matrix. |
| **`src/portfolio_optimizer.py`** | **Ledoit-Wolf shrinkage covariance**, Min Variance, Max Sharpe (Tangency), **Risk Parity (ERC)**, Min CVaR (95%), **Black-Litterman** (equilibrium prior + 3 views), and 45-point Efficient Frontier. |
| **`src/risk_analytics.py`** | Historical, Parametric & **Cornish-Fisher VaR**, CVaR/ES, **exact Euler Component VaR**, **Multi-Factor OLS Attribution** (t-stats, p-values, R²), 4 crisis stress scenarios, Sortino, Calmar, Omega, Up/Down Capture. |
| **`src/backtesting_engine.py`** | Zero-lookahead **monthly walk-forward backtester** (252d trailing window, **15 bps one-way transaction costs**, turnover tracking, SQLite rebalance snapshots). |
| **`src/monte_carlo_engine.py`** | **10,000-path correlated GBM** using Cholesky decomposition of the Ledoit-Wolf covariance matrix. |
| **`src/alpha_ml_model.py`** | **5-fold expanding walk-forward ML lab** comparing Ridge, L2 Logistic, and custom **pure-NumPy Gradient Boosted Trees** on Spearman Rank IC, ROC-AUC, Hit Rate, and L/S Quintile Spread. |
| **`src/anomaly_detection.py`** | Surveillance flagging volume-price shocks, fat-tail outliers (`|Z| ≥ 3.8`), and rolling 63d systemic correlation spikes. |
| **`src/stat_arb_pairs.py`** | **Statistical Arbitrage:** Scans all **190 equity pairs** for Engle-Granger cointegration (ADF t-stat), OU half-life, Hurst exponent & causal Z-score L/S backtest (10 bps/leg). |
| **`src/options_greeks_lab.py`** | **Derivatives Desk:** Exact Black-Scholes-Merton pricing, 5 analytical Greeks, Newton-Raphson **Implied Volatility Smile/Term Structure**, and 4 multi-leg payoff strategies. |
| **`src/yield_curve_engine.py`** | **Fixed Income Desk:** 4-parameter **Nelson-Siegel yield curve** fit (11 G-Sec tenors), Macaulay/Modified Duration, Convexity, DV01 & +100 bps shock analysis. |
| **`src/tearsheet_pdf.py`** | Exports a polished **4-page institutional PDF fund factsheet** (`reports/institutional_fund_tearsheet.pdf`). |
| **`reports/dashboard.html`** | **13-tab dark Bloomberg-style interactive terminal** with live sortable **Equity Screener**, interactive **SIP Wealth Planner**, and live **Black-Scholes-Merton Greeks Calculator**! |

---

## Visual Preview

![Walk-Forward Equity Curves](reports/figures/01_equity_curves.png)

![Efficient Frontier & Black-Litterman](reports/figures/02_efficient_frontier.png)

![3-State EM Regime Detection](reports/figures/03_regime_timeline.png)

![10,000-Path Monte Carlo Wealth Fan](reports/figures/06_monte_carlo_fan.png)

---

## Quickstart

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. Run the full 10-stage institutional pipeline
python run_pipeline.py

# (Optional) Pull live NSE Nifty large-cap data via yfinance
python run_pipeline.py --live

# 3. Run all 15 unit & integration tests
python -m unittest discover -s tests -v

# 4. Open reports/dashboard.html in any browser!
```

*(Optional) Launch the interactive Python Streamlit terminal:*

```bash
streamlit run app/streamlit_app.py
```

See [reports/executive_summary.md](reports/executive_summary.md) for the complete generated Investment Committee Memo.

## License

MIT
