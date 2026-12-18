# Power BI Desktop Setup Guide — Quant Portfolio Terminal

1. **Run the Python pipeline first:** `python run_pipeline.py` (populates `data/processed/*.csv`).
2. **Apply the custom Bloomberg Dark theme:**
   - Open Power BI Desktop → **View → Themes → Browse for themes** → select [`theme_bloomberg_dark.json`](theme_bloomberg_dark.json).
3. **Import Star-Schema Tables:**
   - **Home → Get Data → Blank Query → Advanced Editor**, paste [`power_query_m.pq`](power_query_m.pq), and update `DataFolder` to your local path.
   - Recommended CSVs: `asset_screener.csv`, `optimal_weights.csv`, `backtest_equity_curves.csv`, `regime_timeline.csv`, `component_var.csv`, `options_chain_30d.csv`, `yield_curve_nelson_siegel.csv`, `stat_arb_top_pairs.csv`.
4. **Create Star-Schema Relationships (Model View):**
   - `dim_securities[ticker]` (1) → (*) `fact_screener[ticker]`, `fact_weights[ticker]`, `fact_component_var[ticker]`
   - `dim_date[Date]` (1) → (*) `fact_backtest_equity[trade_date]`, `fact_regimes[trade_date]`
5. **Add DAX Measures:**
   - Paste measures from [`measures_dax.dax`](measures_dax.dax) into a `_Measures` table for live KPI cards, regime slicers, and drawdown visuals.
6. **Suggested 4 Dashboard Pages:**
   - *Page 1 — Executive Alpha:* Equity curve line chart, Backtest Leaderboard matrix, Top QVM card.
   - *Page 2 — Factor Screener:* Sector slicer, Value vs. Quality scatter bubble chart, Sharpe heatmap.
   - *Page 3 — Risk & Regimes:* Regime-colored index trend, Euler VaR treemap, Crisis Stress bar chart.
   - *Page 4 — Derivatives & Rates:* IV Smile curve, Option Chain matrix, Nelson-Siegel yield curve.
