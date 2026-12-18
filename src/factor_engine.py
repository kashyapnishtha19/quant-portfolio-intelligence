"""Quantitative Factor Engine: 20+ technical, liquidity & fundamental alpha factors."""

from __future__ import annotations

import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RISK_FREE_ANNUAL, TRADING_DAYS_YEAR, ensure_directories


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_all_factors() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        prices = pd.read_sql_query(
            "SELECT * FROM daily_prices WHERE ticker != 'NIFTY50' ORDER BY ticker, trade_date",
            conn,
        )
        bm = pd.read_sql_query(
            "SELECT trade_date, daily_return AS bm_ret FROM daily_prices WHERE ticker = 'NIFTY50' ORDER BY trade_date",
            conn,
        )
        funds = pd.read_sql_query("SELECT * FROM quarterly_fundamentals ORDER BY ticker, quarter", conn)
        sec = pd.read_sql_query("SELECT * FROM securities WHERE is_benchmark = 0", conn)

    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    bm["trade_date"] = pd.to_datetime(bm["trade_date"])
    prices = prices.merge(bm, on="trade_date", how="left")

    panel_frames = []
    for ticker, g in prices.groupby("ticker", sort=True):
        g = g.sort_values("trade_date").copy()
        c = g["close_price"]
        h = g["high_price"]
        l = g["low_price"]
        v = g["volume"]
        r = g["daily_return"].fillna(0.0)

        # Multi-horizon momentum returns
        g["ret_5d"] = c.pct_change(5)
        g["ret_21d"] = c.pct_change(21)
        g["ret_63d"] = c.pct_change(63)
        g["ret_126d"] = c.pct_change(126)
        g["ret_252d"] = c.pct_change(252)
        g["mom_12_1"] = c.shift(21) / c.shift(252) - 1.0  # Classic Fama-French 12-1 momentum

        # Volatility measures
        g["vol_21d"] = r.rolling(21).std() * np.sqrt(TRADING_DAYS_YEAR)
        g["vol_63d"] = r.rolling(63).std() * np.sqrt(TRADING_DAYS_YEAR)
        g["parkinson_vol_21d"] = (
            np.sqrt((1.0 / (4.0 * np.log(2.0))) * (np.log(h / l.replace(0, np.nan)) ** 2).rolling(21).mean())
            * np.sqrt(TRADING_DAYS_YEAR)
        )

        # Trend & mean-reversion oscillators
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        g["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
        g["rsi_14"] = _compute_rsi(c, 14)

        sma20 = c.rolling(20).mean()
        sma50 = c.rolling(50).mean()
        sma200 = c.rolling(200).mean()
        std20 = c.rolling(20).std().replace(0, np.nan)
        g["bb_pct_b"] = (c - (sma20 - 2 * std20)) / (4 * std20)
        g["ma50_200_ratio"] = sma50 / sma200 - 1.0
        g["dist_52w_high"] = c / c.rolling(252, min_periods=40).max() - 1.0

        # Liquidity & volume surprise
        adv20 = v.rolling(20).mean().replace(0, np.nan)
        g["vol_ratio_20d"] = v / adv20
        turnover_rs = (c * v).replace(0, np.nan)
        g["amihud_illiq"] = (r.abs() / turnover_rs).rolling(21).mean() * 1e9

        # Risk-adjusted momentum z-score
        g["sharpe_63d"] = (r.rolling(63).mean() * TRADING_DAYS_YEAR - RISK_FREE_ANNUAL) / g["vol_63d"].replace(0, np.nan)

        # Forward 21-day target return (strictly for ML evaluation — never used as a feature!)
        g["fwd_21d_ret"] = c.shift(-21) / c - 1.0
        panel_frames.append(g)

    panel = pd.concat(panel_frames, ignore_index=True)

    # Latest Asset Screener combining Technicals + Fundamentals + CAPM Beta/Sharpe
    latest_f = funds.sort_values("quarter").groupby("ticker").tail(1).copy()
    screener_rows = []
    for ticker, g in panel.groupby("ticker"):
        r = g["daily_return"].dropna()
        bm_r = g.loc[r.index, "bm_ret"].fillna(0.0)
        ann_ret = float((1.0 + r.mean()) ** TRADING_DAYS_YEAR - 1.0)
        ann_vol = float(r.std() * np.sqrt(TRADING_DAYS_YEAR))
        sharpe = (ann_ret - RISK_FREE_ANNUAL) / max(ann_vol, 1e-6)
        cov = np.cov(r, bm_r)[0, 1]
        var_bm = np.var(bm_r)
        beta = float(cov / max(var_bm, 1e-8))
        alpha_ann = float(ann_ret - (RISK_FREE_ANNUAL + beta * (bm_r.mean() * TRADING_DAYS_YEAR - RISK_FREE_ANNUAL)))
        cum = (1.0 + r).cumprod()
        max_dd = float((cum / cum.cummax() - 1.0).min())
        last = g.iloc[-1]
        meta = sec[sec["ticker"] == ticker].iloc[0]
        f_row = latest_f[latest_f["ticker"] == ticker].iloc[0]

        screener_rows.append(
            {
                "ticker": ticker,
                "company_name": meta["company_name"],
                "sector": meta["sector"],
                "mcap_lakh_cr": float(meta["market_cap_lakh_cr"]),
                "last_close": round(float(last["close_price"]), 2),
                "ann_return_pct": round(ann_ret * 100, 2),
                "ann_vol_pct": round(ann_vol * 100, 2),
                "sharpe": round(sharpe, 2),
                "beta": round(beta, 2),
                "capm_alpha_pct": round(alpha_ann * 100, 2),
                "max_drawdown_pct": round(max_dd * 100, 2),
                "rsi_14": round(float(last["rsi_14"]) if pd.notna(last["rsi_14"]) else 50.0, 1),
                "mom_63d_pct": round(float(last["ret_63d"] * 100) if pd.notna(last["ret_63d"]) else 0.0, 2),
                "pe_ratio": round(float(f_row["pe_ratio"]), 1),
                "pb_ratio": round(float(f_row["pb_ratio"]), 2),
                "roe_pct": round(float(f_row["roe_pct"]), 1),
                "debt_to_equity": round(float(f_row["debt_to_equity"]), 2),
                "eps_growth_pct": round(float(f_row["eps_growth_yoy_pct"]), 1),
                "fcf_yield_pct": round(float(f_row["fcf_yield_pct"]), 2),
                "div_yield_pct": round(float(f_row["dividend_yield_pct"]), 2),
            }
        )

    screener = pd.DataFrame(screener_rows)
    # Cross-sectional factor z-scores -> Composite QVM (Quality-Value-Momentum) Alpha Score
    def _z(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / max(float(s.std()), 1e-8)

    screener["value_score"] = (-_z(screener["pe_ratio"]) - _z(screener["pb_ratio"]) + _z(screener["fcf_yield_pct"])) / 3.0
    screener["quality_score"] = (_z(screener["roe_pct"]) - _z(screener["debt_to_equity"]) + _z(screener["eps_growth_pct"])) / 3.0
    screener["momentum_score"] = (_z(screener["mom_63d_pct"]) + _z(screener["sharpe"])) / 2.0
    screener["qvm_alpha_score"] = np.round(
        0.30 * screener["value_score"] + 0.35 * screener["quality_score"] + 0.35 * screener["momentum_score"],
        3,
    )
    screener[["value_score", "quality_score", "momentum_score"]] = screener[
        ["value_score", "quality_score", "momentum_score"]
    ].round(3)
    screener = screener.sort_values("qvm_alpha_score", ascending=False).reset_index(drop=True)

    panel.to_csv(PROCESSED_DIR / "factor_panel.csv", index=False)
    screener.to_csv(PROCESSED_DIR / "asset_screener.csv", index=False)
    return {"panel": panel, "screener": screener}


if __name__ == "__main__":
    out = compute_all_factors()
    print(f"Factor panel: {out['panel'].shape} | Top 5 QVM Alpha Leaders:")
    print(out["screener"][["ticker", "sector", "sharpe", "beta", "pe_ratio", "roe_pct", "qvm_alpha_score"]].head(5).to_string(index=False))
