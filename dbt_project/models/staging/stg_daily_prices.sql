WITH source AS (
    SELECT * FROM {{ source('quant_raw', 'daily_prices') }}
),
deduped AS (
    SELECT
        CAST(trade_date AS DATE) AS trade_date,
        UPPER(TRIM(ticker)) AS ticker,
        open_price,
        GREATEST(high_price, open_price, close_price) AS high_price,
        LEAST(low_price, open_price, close_price) AS low_price,
        close_price,
        GREATEST(volume, 0) AS volume,
        ROW_NUMBER() OVER (PARTITION BY trade_date, ticker ORDER BY trade_date) AS rn
    FROM source
    WHERE close_price IS NOT NULL AND close_price > 0
)
SELECT
    trade_date,
    ticker,
    open_price,
    high_price,
    low_price,
    close_price,
    volume,
    (close_price * volume) / 1e7 AS turnover_cr
FROM deduped
WHERE rn = 1
