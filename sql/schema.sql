-- Institutional Quantitative Financial Warehouse Schema (SQLite Star-Schema)

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS portfolio_snapshots;
DROP TABLE IF EXISTS earnings_events;
DROP TABLE IF EXISTS quarterly_fundamentals;
DROP TABLE IF EXISTS daily_prices;
DROP TABLE IF EXISTS macro_indicators;
DROP TABLE IF EXISTS securities;

CREATE TABLE securities (
    ticker            TEXT PRIMARY KEY,
    company_name      TEXT NOT NULL,
    sector            TEXT NOT NULL,
    market_cap_lakh_cr REAL NOT NULL CHECK (market_cap_lakh_cr > 0),
    is_benchmark      INTEGER NOT NULL CHECK (is_benchmark IN (0, 1)),
    currency          TEXT NOT NULL DEFAULT 'INR'
);

CREATE TABLE daily_prices (
    trade_date        DATE NOT NULL,
    ticker            TEXT NOT NULL,
    open_price        REAL NOT NULL CHECK (open_price > 0),
    high_price        REAL NOT NULL CHECK (high_price > 0),
    low_price         REAL NOT NULL CHECK (low_price > 0),
    close_price       REAL NOT NULL CHECK (close_price > 0),
    volume            INTEGER NOT NULL CHECK (volume >= 0),
    daily_return      REAL,
    turnover_cr       REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (trade_date, ticker),
    FOREIGN KEY (ticker) REFERENCES securities (ticker)
);

CREATE TABLE quarterly_fundamentals (
    quarter           TEXT NOT NULL,
    ticker            TEXT NOT NULL,
    revenue_cr        REAL NOT NULL,
    ebitda_margin_pct REAL NOT NULL,
    roe_pct           REAL NOT NULL,
    pe_ratio          REAL NOT NULL CHECK (pe_ratio > 0),
    pb_ratio          REAL NOT NULL CHECK (pb_ratio > 0),
    debt_to_equity    REAL NOT NULL CHECK (debt_to_equity >= 0),
    fcf_yield_pct     REAL NOT NULL,
    eps_growth_yoy_pct REAL NOT NULL,
    dividend_yield_pct REAL NOT NULL CHECK (dividend_yield_pct >= 0),
    PRIMARY KEY (quarter, ticker),
    FOREIGN KEY (ticker) REFERENCES securities (ticker)
);

CREATE TABLE macro_indicators (
    trade_date        DATE PRIMARY KEY,
    india_vix         REAL NOT NULL CHECK (india_vix > 0),
    repo_rate_pct     REAL NOT NULL,
    cpi_inflation_pct REAL NOT NULL,
    usd_inr           REAL NOT NULL CHECK (usd_inr > 0),
    gsec_10y_pct      REAL NOT NULL,
    true_regime       TEXT NOT NULL
);

CREATE TABLE earnings_events (
    event_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_date        DATE NOT NULL,
    ticker            TEXT NOT NULL,
    quarter           TEXT NOT NULL,
    eps_actual        REAL NOT NULL,
    eps_estimate      REAL NOT NULL,
    surprise_pct      REAL NOT NULL,
    post_5d_return_pct REAL NOT NULL,
    FOREIGN KEY (ticker) REFERENCES securities (ticker)
);

CREATE TABLE portfolio_snapshots (
    rebalance_date    DATE NOT NULL,
    strategy          TEXT NOT NULL,
    ticker            TEXT NOT NULL,
    weight            REAL NOT NULL CHECK (weight >= 0 AND weight <= 1.0001),
    PRIMARY KEY (rebalance_date, strategy, ticker),
    FOREIGN KEY (ticker) REFERENCES securities (ticker)
);

CREATE INDEX idx_prices_ticker_date ON daily_prices (ticker, trade_date);
CREATE INDEX idx_prices_date        ON daily_prices (trade_date);
CREATE INDEX idx_fund_ticker        ON quarterly_fundamentals (ticker, quarter);
CREATE INDEX idx_earn_ticker_date   ON earnings_events (ticker, event_date);
