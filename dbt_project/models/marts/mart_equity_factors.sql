WITH base AS (
    SELECT
        trade_date,
        ticker,
        close_price,
        volume,
        close_price / NULLIF(LAG(close_price, 1) OVER (PARTITION BY ticker ORDER BY trade_date), 0) - 1.0 AS daily_return
    FROM {{ ref('stg_daily_prices') }}
    WHERE ticker <> 'NIFTY50'
)
SELECT
    trade_date,
    ticker,
    close_price,
    daily_return,
    (close_price / NULLIF(LAG(close_price, 21) OVER w, 0) - 1.0) * 100.0 AS ret_21d_pct,
    (close_price / NULLIF(LAG(close_price, 63) OVER w, 0) - 1.0) * 100.0 AS ret_63d_pct,
    STDDEV_SAMP(daily_return) OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW)
        * SQRT(252.0) * 100.0 AS vol_21d_ann_pct,
    AVG(volume) OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS adv_20d
FROM base
WINDOW w AS (PARTITION BY ticker ORDER BY trade_date)
