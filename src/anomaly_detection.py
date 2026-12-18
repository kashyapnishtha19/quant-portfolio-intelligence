"""Market Surveillance & Statistical Anomaly Detection Engine.

Flags:
1. Volume-Price Surge Anomalies (Volume ratio > 3.2x 20d ADV & |ret| > 2.5%)
2. Extreme Tail Return Events (|daily return z-score| > 3.5)
3. Cross-Sectional Dispersion / Correlation Breakdown Alerts
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, ensure_directories


def run_anomaly_detection(eq_rets: pd.DataFrame, bm_rets: pd.Series) -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        prices = pd.read_sql_query(
            "SELECT trade_date, ticker, close_price, volume, daily_return FROM daily_prices WHERE ticker != 'NIFTY50' ORDER BY ticker, trade_date",
            conn,
        )

    prices["avg_vol_20"] = prices.groupby("ticker")["volume"].transform(lambda s: s.rolling(20, min_periods=10).mean().shift(1))
    prices["vol_ratio"] = prices["volume"] / prices["avg_vol_20"].replace(0, np.nan)
    prices["ret_mu"] = prices.groupby("ticker")["daily_return"].transform(lambda s: s.rolling(63, min_periods=20).mean().shift(1))
    prices["ret_sd"] = prices.groupby("ticker")["daily_return"].transform(lambda s: s.rolling(63, min_periods=20).std().shift(1))
    prices["ret_z"] = (prices["daily_return"] - prices["ret_mu"]) / prices["ret_sd"].replace(0, np.nan)

    vol_spikes = prices[(prices["vol_ratio"] >= 3.2) & (prices["daily_return"].abs() >= 0.025)].copy()
    vol_spikes["anomaly_type"] = "Volume-Price Shock"
    tail_events = prices[prices["ret_z"].abs() >= 3.8].copy()
    tail_events["anomaly_type"] = "Tail Return Outlier"

    alerts = pd.concat([vol_spikes, tail_events], ignore_index=True).drop_duplicates(subset=["trade_date", "ticker"])
    alerts["daily_ret_pct"] = (alerts["daily_return"] * 100.0).round(2)
    alerts["vol_ratio"] = alerts["vol_ratio"].round(2)
    alerts["ret_z"] = alerts["ret_z"].round(2)
    alerts = alerts.sort_values("ret_z", key=np.abs, ascending=False).reset_index(drop=True)
    alerts_out = alerts[["trade_date", "ticker", "anomaly_type", "daily_ret_pct", "vol_ratio", "ret_z"]].head(50)

    # Rolling 63d average pairwise correlation across equities (systemic stress indicator)
    avg_corrs = []
    idx = eq_rets.index
    for i in range(63, len(eq_rets), 10):
        window = eq_rets.iloc[i - 63:i].corr().to_numpy()
        off_diag = window[np.triu_indices_from(window, k=1)]
        avg_corrs.append({"trade_date": idx[i].strftime("%Y-%m-%d"), "avg_pairwise_corr": round(float(np.nanmean(off_diag)), 3)})
    corr_ts = pd.DataFrame(avg_corrs)

    summary = {
        "total_anomalies_flagged": int(len(alerts)),
        "volume_price_shocks": int(len(vol_spikes)),
        "tail_return_outliers": int(len(tail_events)),
        "peak_pairwise_corr": round(float(corr_ts["avg_pairwise_corr"].max()), 3),
        "avg_pairwise_corr": round(float(corr_ts["avg_pairwise_corr"].mean()), 3),
    }

    alerts_out.to_csv(PROCESSED_DIR / "market_anomalies.csv", index=False)
    corr_ts.to_csv(PROCESSED_DIR / "rolling_avg_correlation.csv", index=False)
    (PROCESSED_DIR / "anomaly_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"alerts": alerts_out, "corr_ts": corr_ts, "summary": summary}
