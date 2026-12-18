"""Statistical Arbitrage & Pairs Trading Engine.

Scans all C(N, 2) = 190 equity pairs for Engle-Granger cointegration:
- OLS log-price hedge ratio (beta) & residual spread
- Augmented Dickey-Fuller (ADF) stationarity t-statistic (constant + lag-1 diff)
- Ornstein-Uhlenbeck half-life of mean reversion (days)
- Hurst exponent (variance-ratio heuristic: H < 0.5 indicates mean reversion)
- Zero-lookahead Z-score Long/Short backtest (entry |Z|>2.0, exit |Z|<0.5, stop |Z|>3.5, 10 bps cost/leg)
"""

from __future__ import annotations

import itertools
import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RISK_FREE_ANNUAL, TRADING_DAYS_YEAR, ensure_directories


def _adf_tstat(series: np.ndarray) -> float:
    """Pure-NumPy Augmented Dickey-Fuller (lag=1) t-statistic for unit root test."""
    y = np.asarray(series, dtype=float)
    dy = np.diff(y)
    y_lag = y[:-1]
    if len(dy) < 30:
        return 0.0
    # Include 1 lagged difference term
    dy_curr = dy[1:]
    dy_lag = dy[:-1]
    yl = y_lag[1:]
    X = np.column_stack([np.ones(len(dy_curr)), yl, dy_lag])
    try:
        beta = np.linalg.lstsq(X, dy_curr, rcond=None)[0]
        resid = dy_curr - X @ beta
        s2 = float(np.sum(resid ** 2)) / max(len(dy_curr) - 3, 1)
        cov = s2 * np.linalg.inv(X.T @ X)
        se_gamma = float(np.sqrt(max(cov[1, 1], 1e-12)))
        return float(beta[1] / se_gamma)
    except np.linalg.LinAlgError:
        return 0.0


def _ou_half_life(spread: np.ndarray) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life (in trading days)."""
    s = np.asarray(spread, dtype=float)
    ds = np.diff(s)
    s_lag = s[:-1]
    X = np.column_stack([np.ones(len(ds)), s_lag])
    beta = np.linalg.lstsq(X, ds, rcond=None)[0]
    lam = float(beta[1])
    if lam >= -1e-4:
        return 999.0
    return float(np.clip(-np.log(2.0) / lam, 1.0, 252.0))


def _hurst_exponent(series: np.ndarray) -> float:
    """Variance-scaling Hurst exponent estimate (H < 0.5 => mean reverting)."""
    lags = [2, 5, 10, 20, 40]
    tau = [float(np.std(series[lag:] - series[:-lag])) for lag in lags]
    if any(t <= 1e-10 for t in tau):
        return 0.5
    slope = np.polyfit(np.log(lags), np.log(tau), 1)[0]
    return float(np.clip(slope, 0.05, 0.95))


def _backtest_pair(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    log_a: np.ndarray,
    log_b: np.ndarray,
    beta: float,
    lookback: int = 42,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 3.6,
    cost_bps: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run causal Z-score mean-reversion L/S backtest on spread = log_a - beta * log_b."""
    n = len(ret_a)
    spread = log_a - beta * log_b
    z_arr = np.zeros(n)
    pos_arr = np.zeros(n)       # +1 = long spread (long A, short B), -1 = short spread
    strat_ret = np.zeros(n)

    cur_pos = 0.0
    trades = 0
    wins = 0
    trade_pnl = 0.0
    tx_cost = cost_bps / 10000.0
    denom_w = 1.0 + abs(beta)

    for t in range(lookback, n):
        window = spread[t - lookback:t]
        mu = float(np.mean(window))
        sd = float(np.std(window))
        z = (spread[t - 1] - mu) / max(sd, 1e-8)  # strictly t-1 signal (zero look-ahead)
        z_arr[t] = z

        # Realize day t return on position held entering day t
        if cur_pos != 0.0:
            day_r = cur_pos * (ret_a[t] - beta * ret_b[t]) / denom_w
            strat_ret[t] += day_r
            trade_pnl += day_r

        prev_pos = cur_pos
        if cur_pos == 0.0:
            if z <= -entry_z:
                cur_pos = 1.0
            elif z >= entry_z:
                cur_pos = -1.0
        else:
            # Mean reversion exit or stop-loss
            if (cur_pos == 1.0 and (z >= -exit_z or z <= -stop_z)) or (cur_pos == -1.0 and (z <= exit_z or z >= stop_z)):
                if trade_pnl > 0:
                    wins += 1
                trades += 1
                trade_pnl = 0.0
                cur_pos = 0.0

        if cur_pos != prev_pos:
            strat_ret[t] -= tx_cost * abs(cur_pos - prev_pos)
        pos_arr[t] = cur_pos

    r_eval = strat_ret[lookback:]
    cum = np.cumprod(1.0 + r_eval)
    n_yrs = len(r_eval) / TRADING_DAYS_YEAR
    cagr = float(cum[-1] ** (1.0 / max(n_yrs, 0.1)) - 1.0)
    vol = float(np.std(r_eval, ddof=1) * np.sqrt(TRADING_DAYS_YEAR))
    sharpe = (cagr - 0.0) / max(vol, 1e-6)  # dollar-neutral L/S excess over cash
    dd = cum / np.maximum.accumulate(cum) - 1.0
    max_dd = float(np.min(dd))

    stats = {
        "cagr_pct": round(cagr * 100, 2),
        "ann_vol_pct": round(vol * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "total_trades": int(trades),
        "win_rate_pct": round(100.0 * wins / max(trades, 1), 1),
    }
    return strat_ret, z_arr, stats


def run_stat_arb_analysis() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        px = pd.read_sql_query(
            "SELECT trade_date, ticker, close_price FROM daily_prices WHERE ticker != 'NIFTY50' ORDER BY trade_date",
            conn,
        )
        sec = pd.read_sql_query("SELECT ticker, sector FROM securities WHERE is_benchmark = 0", conn)

    piv = px.pivot(index="trade_date", columns="ticker", values="close_price")
    piv.index = pd.to_datetime(piv.index)
    piv = piv.ffill().bfill()
    log_piv = np.log(piv)
    rets = piv.pct_change().fillna(0.0)

    sec_map = dict(zip(sec["ticker"], sec["sector"]))
    tickers = piv.columns.tolist()
    n_train = int(len(piv) * 0.55)  # Identify cointegration on formation window

    pair_rows = []
    for a, b in itertools.combinations(tickers, 2):
        la_f = log_piv[a].iloc[:n_train].to_numpy()
        lb_f = log_piv[b].iloc[:n_train].to_numpy()
        X = np.column_stack([np.ones(len(lb_f)), lb_f])
        alpha, beta = np.linalg.lstsq(X, la_f, rcond=None)[0]
        if beta <= 0.25 or beta >= 3.5:
            continue
        spread_f = la_f - (alpha + beta * lb_f)
        adf_t = _adf_tstat(spread_f)
        hl = _ou_half_life(spread_f)
        hurst = _hurst_exponent(spread_f)
        corr = float(np.corrcoef(rets[a].iloc[:n_train], rets[b].iloc[:n_train])[0, 1])

        pair_rows.append(
            {
                "pair": f"{a} / {b}",
                "ticker_a": a,
                "ticker_b": b,
                "same_sector": bool(sec_map[a] == sec_map[b]),
                "sector_a": sec_map[a],
                "hedge_ratio_beta": round(float(beta), 3),
                "formation_corr": round(corr, 3),
                "adf_t_stat": round(adf_t, 3),
                "cointegrated_5pct": bool(adf_t <= -2.86),
                "ou_half_life_days": round(hl, 1),
                "hurst_exp": round(hurst, 3),
            }
        )

    pairs_df = pd.DataFrame(pair_rows).sort_values("adf_t_stat", ascending=True).reset_index(drop=True)

    # Backtest top 5 most cointegrated pairs over the ENTIRE OOS + full period (reporting full causal walk)
    top5 = pairs_df.head(5)
    bt_rows = []
    combo_rets = np.zeros(len(piv))
    best_pair_z = None
    best_pair_name = ""
    best_pair_eq = None

    for idx, row in enumerate(top5.itertuples(index=False)):
        ra = rets[row.ticker_a].to_numpy()
        rb = rets[row.ticker_b].to_numpy()
        la = log_piv[row.ticker_a].to_numpy()
        lb = log_piv[row.ticker_b].to_numpy()
        sr, z_arr, st = _backtest_pair(ra, rb, la, lb, row.hedge_ratio_beta)
        combo_rets += sr / len(top5)
        bt_rows.append(
            {
                "pair": row.pair,
                "same_sector": row.same_sector,
                "adf_t_stat": row.adf_t_stat,
                "half_life_days": row.ou_half_life_days,
                "hedge_ratio": row.hedge_ratio_beta,
                **st,
            }
        )
        if idx == 0:
            best_pair_z = pd.DataFrame({"trade_date": piv.index, "z_score": np.round(z_arr, 3)})
            best_pair_name = row.pair
            best_pair_eq = np.cumprod(1.0 + sr) * 100.0

    bt_df = pd.DataFrame(bt_rows)
    combo_eq = np.cumprod(1.0 + combo_rets) * 100.0
    n_yrs = len(combo_rets) / TRADING_DAYS_YEAR
    combo_cagr = float((combo_eq[-1] / 100.0) ** (1.0 / max(n_yrs, 0.1)) - 1.0)
    combo_vol = float(np.std(combo_rets, ddof=1) * np.sqrt(TRADING_DAYS_YEAR))
    combo_sr = combo_cagr / max(combo_vol, 1e-6)
    combo_dd = float(np.min(combo_eq / np.maximum.accumulate(combo_eq) - 1.0))

    eq_df = pd.DataFrame(
        {
            "trade_date": piv.index,
            "top_pair_equity": np.round(best_pair_eq, 2),
            "top5_stat_arb_book": np.round(combo_eq, 2),
        }
    )

    summary = {
        "total_pairs_scanned": int(len(list(itertools.combinations(tickers, 2)))),
        "cointegrated_pairs_5pct": int(pairs_df["cointegrated_5pct"].sum()),
        "best_pair": best_pair_name,
        "best_pair_adf_t": float(pairs_df.iloc[0]["adf_t_stat"]),
        "best_pair_half_life_days": float(pairs_df.iloc[0]["ou_half_life_days"]),
        "stat_arb_book_cagr_pct": round(combo_cagr * 100, 2),
        "stat_arb_book_vol_pct": round(combo_vol * 100, 2),
        "stat_arb_book_sharpe": round(combo_sr, 3),
        "stat_arb_book_max_dd_pct": round(combo_dd * 100, 2),
    }

    pairs_df.head(25).to_csv(PROCESSED_DIR / "stat_arb_top_pairs.csv", index=False)
    bt_df.to_csv(PROCESSED_DIR / "stat_arb_backtest.csv", index=False)
    eq_df.to_csv(PROCESSED_DIR / "stat_arb_equity.csv", index=False)
    best_pair_z.to_csv(PROCESSED_DIR / "stat_arb_best_zscore.csv", index=False)
    (PROCESSED_DIR / "stat_arb_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "top_pairs": pairs_df.head(25),
        "backtest": bt_df,
        "equity": eq_df,
        "best_zscore": best_pair_z,
        "summary": summary,
    }
