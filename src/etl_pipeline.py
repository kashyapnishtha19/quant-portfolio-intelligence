"""ETL Pipeline: Market feed audit, deduplication, forward-fill repair & Star-Schema SQLite load."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR, SCHEMA_SQL, ensure_directories


def run_etl() -> dict[str, Any]:
    ensure_directories()
    audit: dict[str, Any] = {}

    securities = pd.read_csv(RAW_DIR / "securities.csv").drop_duplicates(subset=["ticker"])
    prices = pd.read_csv(RAW_DIR / "daily_prices.csv")
    fundamentals = pd.read_csv(RAW_DIR / "quarterly_fundamentals.csv").drop_duplicates(subset=["quarter", "ticker"])
    macro = pd.read_csv(RAW_DIR / "macro_indicators.csv").drop_duplicates(subset=["trade_date"])
    earnings = pd.read_csv(RAW_DIR / "earnings_events.csv")

    # 1. Deduplicate daily price bars
    raw_len = len(prices)
    prices = prices.drop_duplicates(subset=["trade_date", "ticker"], keep="first").copy()
    audit["duplicate_bars_removed"] = raw_len - len(prices)

    # 2. Sort & forward-fill/back-fill missing close prices per ticker
    prices["trade_date"] = pd.to_datetime(prices["trade_date"]).dt.strftime("%Y-%m-%d")
    prices = prices.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    null_closes = int(prices["close_price"].isna().sum())
    audit["missing_closes_repaired"] = null_closes
    prices["close_price"] = prices.groupby("ticker")["close_price"].transform(lambda s: s.ffill().bfill())

    # 3. Repair negative / sentinel volumes with per-ticker median
    neg_vols = int((prices["volume"] < 0).sum())
    audit["negative_volumes_repaired"] = neg_vols
    prices.loc[prices["volume"] < 0, "volume"] = np.nan
    med_vol = prices.groupby("ticker")["volume"].transform("median")
    prices["volume"] = prices["volume"].fillna(med_vol).round().astype(int)

    # 4. Enforce OHLC envelope consistency
    prices["high_price"] = np.maximum.reduce([prices["high_price"], prices["open_price"], prices["close_price"]])
    prices["low_price"] = np.minimum.reduce([prices["low_price"], prices["open_price"], prices["close_price"]])

    # 5. Compute daily return & turnover (₹ Crores)
    prices["daily_return"] = prices.groupby("ticker")["close_price"].pct_change().round(6)
    prices["turnover_cr"] = np.round((prices["close_price"] * prices["volume"]) / 1e7, 2)

    # 6. Impute missing quarterly fundamentals using ticker median
    null_pe = int(fundamentals["pe_ratio"].isna().sum())
    null_roe = int(fundamentals["roe_pct"].isna().sum())
    audit["missing_pe_imputed"] = null_pe
    audit["missing_roe_imputed"] = null_roe
    for col in ("pe_ratio", "roe_pct"):
        fundamentals[col] = fundamentals.groupby("ticker")[col].transform(lambda s: s.fillna(s.median()))
        fundamentals[col] = fundamentals[col].fillna(fundamentals[col].median())

    # 7. Load Star-Schema SQLite Warehouse cleanly
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA_SQL.read_text(encoding="utf-8"))
        conn.execute("PRAGMA foreign_keys = ON;")

        securities.to_sql("securities", conn, if_exists="append", index=False)
        prices.to_sql("daily_prices", conn, if_exists="append", index=False)
        fundamentals.to_sql("quarterly_fundamentals", conn, if_exists="append", index=False)
        macro.to_sql("macro_indicators", conn, if_exists="append", index=False)
        earnings.to_sql("earnings_events", conn, if_exists="append", index=False)
        conn.commit()

        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise ValueError(f"Foreign key violations detected: {fk_violations[:5]}")

        integrity = {
            "fk_violations": 0,
            "rows_securities": int(conn.execute("SELECT COUNT(*) FROM securities").fetchone()[0]),
            "rows_daily_prices": int(conn.execute("SELECT COUNT(*) FROM daily_prices").fetchone()[0]),
            "rows_fundamentals": int(conn.execute("SELECT COUNT(*) FROM quarterly_fundamentals").fetchone()[0]),
            "rows_macro": int(conn.execute("SELECT COUNT(*) FROM macro_indicators").fetchone()[0]),
            "rows_earnings": int(conn.execute("SELECT COUNT(*) FROM earnings_events").fetchone()[0]),
        }

    report = {"cleaning_audit": audit, "warehouse_integrity": integrity}
    (PROCESSED_DIR / "etl_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_returns_matrix() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load wide aligned daily returns matrix (equities), benchmark series & securities meta."""
    from contextlib import closing
    with closing(sqlite3.connect(DB_PATH)) as conn:
        px = pd.read_sql_query("SELECT trade_date, ticker, close_price FROM daily_prices ORDER BY trade_date", conn)
        sec = pd.read_sql_query("SELECT * FROM securities", conn)
    piv = px.pivot(index="trade_date", columns="ticker", values="close_price")
    piv.index = pd.to_datetime(piv.index)
    rets = piv.pct_change().dropna(how="all")
    bm = rets["NIFTY50"].dropna()
    eq = rets.drop(columns=["NIFTY50"]).loc[bm.index].fillna(0.0)
    return eq, bm, sec


if __name__ == "__main__":
    print(json.dumps(run_etl(), indent=2))
