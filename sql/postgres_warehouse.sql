-- ============================================================================
-- Enterprise PostgreSQL / TimescaleDB Production Migration Schema
-- Mirrors our SQLite Star-Schema Warehouse with Materialized Views & Indexes
-- ============================================================================

CREATE SCHEMA IF NOT EXISTS quant;

CREATE TABLE IF NOT EXISTS quant.securities (
    ticker             VARCHAR(20) PRIMARY KEY,
    company_name       TEXT NOT NULL,
    sector             VARCHAR(40) NOT NULL,
    market_cap_lakh_cr NUMERIC(10, 2) NOT NULL CHECK (market_cap_lakh_cr > 0),
    is_benchmark       BOOLEAN NOT NULL DEFAULT FALSE,
    currency           CHAR(3) NOT NULL DEFAULT 'INR'
);

CREATE TABLE IF NOT EXISTS quant.daily_prices (
    trade_date         DATE NOT NULL,
    ticker             VARCHAR(20) NOT NULL REFERENCES quant.securities(ticker),
    open_price         NUMERIC(14, 4) NOT NULL CHECK (open_price > 0),
    high_price         NUMERIC(14, 4) NOT NULL CHECK (high_price > 0),
    low_price          NUMERIC(14, 4) NOT NULL CHECK (low_price > 0),
    close_price        NUMERIC(14, 4) NOT NULL CHECK (close_price > 0),
    volume             BIGINT NOT NULL CHECK (volume >= 0),
    daily_return       DOUBLE PRECISION,
    turnover_cr        NUMERIC(14, 2) NOT NULL DEFAULT 0,
    PRIMARY KEY (trade_date, ticker)
);

CREATE INDEX IF NOT EXISTS idx_pg_prices_ticker_dt ON quant.daily_prices (ticker, trade_date DESC);

-- Materialized View: Rolling 21D & 63D Momentum + Realized Volatility
CREATE MATERIALIZED VIEW IF NOT EXISTS quant.mv_rolling_factors AS
SELECT
    trade_date,
    ticker,
    close_price,
    daily_return,
    (close_price / NULLIF(LAG(close_price, 21) OVER w, 0) - 1.0) * 100.0 AS ret_21d_pct,
    (close_price / NULLIF(LAG(close_price, 63) OVER w, 0) - 1.0) * 100.0 AS ret_63d_pct,
    STDDEV_SAMP(daily_return) OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW)
        * SQRT(252.0) * 100.0 AS vol_21d_ann_pct
FROM quant.daily_prices
WHERE ticker <> 'NIFTY50'
WINDOW w AS (PARTITION BY ticker ORDER BY trade_date);

-- Example refresh command for scheduled Airflow / dbt job:
-- REFRESH MATERIALIZED VIEW CONCURRENTLY quant.mv_rolling_factors;
