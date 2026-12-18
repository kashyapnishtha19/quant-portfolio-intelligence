# Tableau Desktop Calculated Fields & Dashboard Blueprint

## Data Sources
Connect Tableau Desktop to `data/processed/`:
- `asset_screener.csv`
- `backtest_equity_curves.csv`
- `regime_timeline.csv`
- `optimal_weights.csv`
- `component_var.csv`
- `options_chain_30d.csv`
- `yield_curve_nelson_siegel.csv`

## Ready-to-Paste Tableau Calculated Fields (incl. LOD Expressions)

```tableau
// Parameter: [Risk Free Rate %] (Float, default 6.8)

// Sharpe Ratio (Parameterized)
([Ann Return Pct] - [Risk Free Rate %]) / NULLIF([Ann Vol Pct], 0)

// Sector Average ROE (FIXED LOD)
{ FIXED [Sector] : AVG([Roe Pct]) }

// Excess Quality vs Sector Peers (LOD)
[Roe Pct] - { FIXED [Sector] : AVG([Roe Pct]) }

// Market-Cap Weighted Sector Share %
SUM([Mcap Lakh Cr]) / TOTAL(SUM([Mcap Lakh Cr]))

// Dynamic QVM Alpha Tier
IF [Qvm Alpha Score] >= 0.50 THEN "Top Conviction"
ELSEIF [Qvm Alpha Score] >= 0.00 THEN "Core Hold"
ELSE "Underweight"
END

// Rolling Peak & Drawdown (Table Calc)
([NIFTY50 Benchmark] - RUNNING_MAX(MAX([NIFTY50 Benchmark])))
/ RUNNING_MAX(MAX([NIFTY50 Benchmark]))

// Crisis Regime Flag
IF [Detected Regime] = "Bear / High-Vol Crisis" THEN "Crisis" ELSE "Normal" END
```

## Recommended 4-Dashboard Story
1. **Executive Alpha Overview:** Equity curve dual-axis, KPI banner, top-N ticker filter.
2. **Factor Quadrant:** Value vs. Quality scatter (size = Market Cap, color = Sector, tooltip = fundamentals).
3. **Risk & Stress Lab:** Regime-shaded benchmark area chart, Euler VaR treemap, crisis bar chart.
4. **Derivatives & Fixed Income:** IV Smile curves by expiry + Nelson-Siegel yield curve with duration tooltips.
