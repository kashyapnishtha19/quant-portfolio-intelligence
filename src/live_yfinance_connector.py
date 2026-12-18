"""Optional Live Market Data Connector using Yahoo Finance (yfinance).

Run with internet access:
    pip install yfinance
    python -m src.live_yfinance_connector

Downloads real NSE Nifty 50 large-cap daily bars into data/raw/daily_prices.csv
compatible with the rest of the ETL & quantitative pipeline.
"""

from __future__ import annotations

import pandas as pd

from src.config import BENCHMARK_TICKER, END_DATE, RAW_DIR, START_DATE, UNIVERSE_META, ensure_directories


def fetch_live_nse_data() -> dict[str, int]:
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install yfinance first: pip install yfinance") from exc

    ensure_directories()
    ticker_map = {t: f"{t}.NS" for t, *_ in UNIVERSE_META}
    ticker_map[BENCHMARK_TICKER] = "^NSEI"

    frames = []
    for clean_sym, yf_sym in ticker_map.items():
        df = yf.download(yf_sym, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)
        if df.empty:
            continue
        df = df.reset_index()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        frames.append(
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d"),
                    "ticker": clean_sym,
                    "open_price": df["Open"].round(2),
                    "high_price": df["High"].round(2),
                    "low_price": df["Low"].round(2),
                    "close_price": df["Close"].round(2),
                    "volume": df["Volume"].fillna(0).astype(int),
                }
            )
        )

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(RAW_DIR / "daily_prices.csv", index=False)
    return {"daily_prices_live": len(out), "tickers": len(frames)}


if __name__ == "__main__":
    print(fetch_live_nse_data())
