-- 10 Institutional Quantitative SQL Analytics Queries
-- Demonstrates CTEs, Window Functions (LAG, AVG OVER, RANK, NTILE), Star-Schema Joins

-- [QUERY: universe_latest_valuation]
WITH latest_q AS (
    SELECT ticker, MAX(quarter) AS max_q
    FROM quarterly_fundamentals
    GROUP BY ticker
),
latest_p AS (
    SELECT ticker, MAX(trade_date) AS max_d
    FROM daily_prices
    GROUP BY ticker
)
SELECT
    s.ticker,
    s.company_name,
    s.sector,
    s.market_cap_lakh_cr,
    ROUND(dp.close_price, 2) AS last_close,
    qf.quarter,
    ROUND(qf.pe_ratio, 2) AS pe_ratio,
    ROUND(qf.pb_ratio, 2) AS pb_ratio,
    ROUND(qf.roe_pct, 2) AS roe_pct,
    ROUND(qf.debt_to_equity, 2) AS debt_to_equity,
    ROUND(qf.fcf_yield_pct, 2) AS fcf_yield_pct,
    ROUND(qf.eps_growth_yoy_pct, 2) AS eps_growth_yoy_pct,
    ROUND(qf.dividend_yield_pct, 2) AS dividend_yield_pct
FROM securities s
JOIN latest_q lq ON s.ticker = lq.ticker
JOIN quarterly_fundamentals qf ON qf.ticker = lq.ticker AND qf.quarter = lq.max_q
JOIN latest_p lp ON s.ticker = lp.ticker
JOIN daily_prices dp ON dp.ticker = lp.ticker AND dp.trade_date = lp.max_d
WHERE s.is_benchmark = 0
ORDER BY s.market_cap_lakh_cr DESC;

-- [QUERY: sector_summary_metrics]
WITH latest_q AS (
    SELECT ticker, MAX(quarter) AS max_q
    FROM quarterly_fundamentals
    GROUP BY ticker
),
ann_perf AS (
    SELECT
        dp.ticker,
        AVG(dp.daily_return) * 252.0 * 100.0 AS ann_return_pct,
        AVG(dp.turnover_cr) AS avg_daily_turnover_cr
    FROM daily_prices dp
    WHERE dp.daily_return IS NOT NULL
    GROUP BY dp.ticker
)
SELECT
    s.sector,
    COUNT(*) AS stocks,
    ROUND(SUM(s.market_cap_lakh_cr), 2) AS sector_mcap_lakh_cr,
    ROUND(AVG(ap.ann_return_pct), 2) AS avg_ann_return_pct,
    ROUND(AVG(qf.pe_ratio), 2) AS avg_pe,
    ROUND(AVG(qf.roe_pct), 2) AS avg_roe_pct,
    ROUND(AVG(qf.ebitda_margin_pct), 2) AS avg_ebitda_margin_pct,
    ROUND(SUM(ap.avg_daily_turnover_cr), 1) AS total_adv_cr
FROM securities s
JOIN latest_q lq ON s.ticker = lq.ticker
JOIN quarterly_fundamentals qf ON qf.ticker = lq.ticker AND qf.quarter = lq.max_q
JOIN ann_perf ap ON ap.ticker = s.ticker
WHERE s.is_benchmark = 0
GROUP BY s.sector
ORDER BY avg_ann_return_pct DESC;

-- [QUERY: annual_ticker_returns]
WITH yr_bounds AS (
    SELECT
        strftime('%Y', trade_date) AS year,
        ticker,
        MIN(trade_date) AS first_d,
        MAX(trade_date) AS last_d
    FROM daily_prices
    GROUP BY year, ticker
)
SELECT
    yb.year,
    yb.ticker,
    s.sector,
    ROUND(100.0 * (p_end.close_price / p_start.close_price - 1.0), 2) AS calendar_return_pct,
    RANK() OVER (PARTITION BY yb.year ORDER BY (p_end.close_price / p_start.close_price) DESC) AS yearly_rank
FROM yr_bounds yb
JOIN daily_prices p_start ON p_start.ticker = yb.ticker AND p_start.trade_date = yb.first_d
JOIN daily_prices p_end   ON p_end.ticker = yb.ticker   AND p_end.trade_date = yb.last_d
JOIN securities s ON s.ticker = yb.ticker
WHERE s.is_benchmark = 0
ORDER BY yb.year DESC, yearly_rank ASC;

-- [QUERY: liquidity_and_adv_screen]
SELECT
    s.ticker,
    s.sector,
    COUNT(*) AS trading_days,
    ROUND(AVG(dp.volume) / 1e5, 2) AS avg_volume_lakhs,
    ROUND(AVG(dp.turnover_cr), 2) AS avg_daily_turnover_cr,
    ROUND(MAX(dp.turnover_cr), 2) AS peak_turnover_cr,
    NTILE(4) OVER (ORDER BY AVG(dp.turnover_cr) DESC) AS liquidity_quartile
FROM daily_prices dp
JOIN securities s ON s.ticker = dp.ticker
WHERE s.is_benchmark = 0
GROUP BY s.ticker, s.sector
ORDER BY avg_daily_turnover_cr DESC;

-- [QUERY: earnings_surprise_pead]
SELECT
    CASE
        WHEN surprise_pct >= 5.0 THEN 'Strong Beat (>= +5%)'
        WHEN surprise_pct >= 0.5 THEN 'Mild Beat (+0.5% to +5%)'
        WHEN surprise_pct > -0.5 THEN 'In-Line'
        WHEN surprise_pct > -5.0 THEN 'Mild Miss (-5% to -0.5%)'
        ELSE 'Strong Miss (<= -5%)'
    END AS surprise_bucket,
    COUNT(*) AS events,
    ROUND(AVG(surprise_pct), 2) AS avg_surprise_pct,
    ROUND(AVG(post_5d_return_pct), 2) AS avg_post_5d_ret_pct,
    ROUND(100.0 * SUM(CASE WHEN post_5d_return_pct > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS positive_drift_pct
FROM earnings_events
GROUP BY surprise_bucket
ORDER BY avg_surprise_pct DESC;

-- [QUERY: macro_regime_benchmark_stats]
SELECT
    m.true_regime AS regime,
    COUNT(*) AS trading_days,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS time_share_pct,
    ROUND(AVG(m.india_vix), 2) AS avg_vix,
    ROUND(AVG(m.cpi_inflation_pct), 2) AS avg_cpi_pct,
    ROUND(AVG(dp.daily_return) * 252.0 * 100.0, 2) AS ann_benchmark_ret_pct,
    ROUND(AVG(dp.daily_return * dp.daily_return) * 10000.0, 2) AS avg_sq_ret_bps
FROM macro_indicators m
JOIN daily_prices dp ON m.trade_date = dp.trade_date
WHERE dp.ticker = 'NIFTY50' AND dp.daily_return IS NOT NULL
GROUP BY m.true_regime
ORDER BY ann_benchmark_ret_pct DESC;

-- [QUERY: quality_value_growth_leaders]
WITH latest_q AS (
    SELECT ticker, MAX(quarter) AS max_q
    FROM quarterly_fundamentals
    GROUP BY ticker
)
SELECT
    s.ticker,
    s.sector,
    ROUND(qf.roe_pct, 1) AS roe_pct,
    ROUND(qf.pe_ratio, 1) AS pe_ratio,
    ROUND(qf.debt_to_equity, 2) AS debt_to_equity,
    ROUND(qf.eps_growth_yoy_pct, 1) AS eps_growth_pct,
    ROUND(qf.fcf_yield_pct, 2) AS fcf_yield_pct,
    ROUND(
        (qf.roe_pct / 25.0) * 0.35
        + (1.0 / (qf.pe_ratio / 25.0)) * 0.30
        + (qf.eps_growth_yoy_pct / 15.0) * 0.20
        + (1.0 / (1.0 + qf.debt_to_equity)) * 0.15,
        3
    ) AS composite_qvg_score
FROM securities s
JOIN latest_q lq ON s.ticker = lq.ticker
JOIN quarterly_fundamentals qf ON qf.ticker = lq.ticker AND qf.quarter = lq.max_q
WHERE s.is_benchmark = 0
ORDER BY composite_qvg_score DESC;

-- [QUERY: rolling_volume_shock_days]
WITH vol_stats AS (
    SELECT
        trade_date,
        ticker,
        volume,
        daily_return * 100.0 AS ret_pct,
        AVG(volume) OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_vol_20d
    FROM daily_prices
    WHERE ticker != 'NIFTY50'
)
SELECT
    trade_date,
    ticker,
    volume,
    ROUND(avg_vol_20d, 0) AS avg_vol_20d,
    ROUND(volume / NULLIF(avg_vol_20d, 0), 2) AS volume_ratio,
    ROUND(ret_pct, 2) AS daily_ret_pct
FROM vol_stats
WHERE avg_vol_20d > 0 AND (volume / avg_vol_20d) >= 3.2
ORDER BY volume_ratio DESC
LIMIT 25;

-- [QUERY: fundamental_growth_trend]
SELECT
    quarter,
    COUNT(*) AS companies,
    ROUND(AVG(revenue_cr), 0) AS avg_revenue_cr,
    ROUND(AVG(ebitda_margin_pct), 2) AS avg_ebitda_margin_pct,
    ROUND(AVG(roe_pct), 2) AS avg_roe_pct,
    ROUND(AVG(pe_ratio), 2) AS avg_pe_ratio,
    ROUND(AVG(eps_growth_yoy_pct), 2) AS avg_eps_growth_pct
FROM quarterly_fundamentals
GROUP BY quarter
ORDER BY quarter;

-- [QUERY: benchmark_monthly_returns]
WITH m_bounds AS (
    SELECT
        strftime('%Y-%m', trade_date) AS ym,
        MIN(trade_date) AS first_d,
        MAX(trade_date) AS last_d
    FROM daily_prices
    WHERE ticker = 'NIFTY50'
    GROUP BY ym
)
SELECT
    mb.ym,
    ROUND(p0.close_price, 2) AS open_level,
    ROUND(p1.close_price, 2) AS close_level,
    ROUND(100.0 * (p1.close_price / p0.close_price - 1.0), 2) AS monthly_return_pct
FROM m_bounds mb
JOIN daily_prices p0 ON p0.ticker = 'NIFTY50' AND p0.trade_date = mb.first_d
JOIN daily_prices p1 ON p1.ticker = 'NIFTY50' AND p1.trade_date = mb.last_d
ORDER BY mb.ym;
