"""Walk-Forward Out-of-Sample Backtesting Engine (zero look-ahead bias, realistic tx costs).

Simulates 5 monthly-rebalanced institutional strategies over 2022–2026 using only
trailing 252-day data at every rebalance date:
1. Walk-Forward Max Sharpe (Ledoit-Wolf covariance)
2. Walk-Forward Risk Parity (ERC)
3. Walk-Forward Minimum Variance
4. Multi-Factor Momentum Top-8 (63d momentum + inverse-vol weighting)
5. Equal-Weight Rebalanced
vs. NIFTY50 Benchmark Buy & Hold.
"""

from __future__ import annotations

import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RISK_FREE_ANNUAL, TRADING_DAYS_YEAR, TX_COST_BPS, ensure_directories
from src.portfolio_optimizer import _solve_max_sharpe, _solve_min_var, _solve_risk_parity, ledoit_wolf_shrinkage


def _strategy_perf_metrics(ret_s: pd.Series, bm_s: pd.Series, avg_turnover_ann: float) -> dict[str, Any]:
    r = ret_s.to_numpy(dtype=float)
    b = bm_s.loc[ret_s.index].to_numpy(dtype=float)
    cum = np.cumprod(1.0 + r)
    bm_cum = np.cumprod(1.0 + b)
    n_years = len(r) / TRADING_DAYS_YEAR
    cagr = float(cum[-1] ** (1.0 / max(n_years, 0.1)) - 1.0)
    bm_cagr = float(bm_cum[-1] ** (1.0 / max(n_years, 0.1)) - 1.0)
    vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS_YEAR))
    dd = cum / np.maximum.accumulate(cum) - 1.0
    max_dd = float(np.min(dd))
    sharpe = (cagr - RISK_FREE_ANNUAL) / max(vol, 1e-6)
    rf_d = RISK_FREE_ANNUAL / TRADING_DAYS_YEAR
    dn = r[r < rf_d] - rf_d
    sortino = (cagr - RISK_FREE_ANNUAL) / max(float(np.sqrt(np.mean(dn ** 2)) * np.sqrt(TRADING_DAYS_YEAR)), 1e-6)
    calmar = cagr / max(abs(max_dd), 1e-6)
    win_rate = float(np.mean(r > 0) * 100.0)
    pf = float(np.sum(r[r > 0]) / max(abs(np.sum(r[r < 0])), 1e-8))
    return {
        "total_return_pct": round(float((cum[-1] - 1.0) * 100), 2),
        "cagr_pct": round(cagr * 100, 2),
        "excess_cagr_pp": round((cagr - bm_cagr) * 100, 2),
        "ann_vol_pct": round(vol * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "calmar_ratio": round(calmar, 3),
        "win_day_pct": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "ann_turnover_pct": round(avg_turnover_ann * 100, 1),
    }


def run_walk_forward_backtest(eq_rets: pd.DataFrame, bm_rets: pd.Series) -> dict[str, Any]:
    ensure_directories()
    lookback = 252
    dates = eq_rets.index
    tickers = eq_rets.columns.tolist()
    n_assets = len(tickers)
    tx_rate = TX_COST_BPS / 10000.0

    # Identify monthly rebalance indices starting after lookback
    bt_dates = dates[lookback:]
    month_ends = pd.Series(range(len(bt_dates)), index=bt_dates).groupby(bt_dates.to_period("M")).first().to_list()
    rebal_set = set(month_ends)

    strat_names = [
        "WF Max Sharpe",
        "WF Risk Parity",
        "WF Min Variance",
        "Momentum Top-8",
        "Equal Weight",
    ]
    cur_w = {s: np.full(n_assets, 1.0 / n_assets) for s in strat_names}
    turnover_log = {s: [] for s in strat_names}
    ret_log = {s: np.zeros(len(bt_dates)) for s in strat_names}
    snap_rows = []

    R_all = eq_rets.to_numpy(dtype=float)

    for step, dt in enumerate(bt_dates):
        abs_idx = lookback + step
        if step in rebal_set:
            # Strictly historical window [abs_idx - lookback : abs_idx] -> ZERO look-ahead!
            hist = R_all[abs_idx - lookback:abs_idx]
            cov_d, _ = ledoit_wolf_shrinkage(hist)
            cov_a = cov_d * TRADING_DAYS_YEAR
            mu_a = hist.mean(axis=0) * TRADING_DAYS_YEAR

            # Momentum Top-8 (63d return / vol inverse weighting)
            mom63 = np.prod(1.0 + hist[-63:], axis=0) - 1.0
            vol63 = np.maximum(np.std(hist[-63:], axis=0), 1e-4)
            top8 = np.argsort(-mom63)[:8]
            w_mom = np.zeros(n_assets)
            inv_v = 1.0 / vol63[top8]
            w_mom[top8] = inv_v / inv_v.sum()

            new_ws = {
                "WF Max Sharpe": _solve_max_sharpe(mu_a, cov_a),
                "WF Risk Parity": _solve_risk_parity(cov_a),
                "WF Min Variance": _solve_min_var(cov_a),
                "Momentum Top-8": w_mom,
                "Equal Weight": np.full(n_assets, 1.0 / n_assets),
            }
            for s in strat_names:
                to = float(np.sum(np.abs(new_ws[s] - cur_w[s])) * 0.5)
                turnover_log[s].append(to)
                cost = to * tx_rate * 2.0  # buy + sell leg
                cur_w[s] = new_ws[s]
                ret_log[s][step] -= cost

            # Log snapshots of WF Risk Parity & WF Max Sharpe to SQLite
            if step % 3 == 0 or step == month_ends[0]:
                dt_str = dt.strftime("%Y-%m-%d")
                for strat_key in ("WF Max Sharpe", "WF Risk Parity"):
                    for t_i, tkr in enumerate(tickers):
                        snap_rows.append((dt_str, strat_key, tkr, round(float(cur_w[strat_key][t_i]), 5)))

        day_r = R_all[abs_idx]
        for s in strat_names:
            r_net = float(cur_w[s] @ day_r)
            ret_log[s][step] += r_net
            # Drift weights naturally with market move
            drifted = cur_w[s] * (1.0 + day_r)
            cur_w[s] = drifted / max(float(drifted.sum()), 1e-12)

    bm_bt = bm_rets.loc[bt_dates]
    equity_df = pd.DataFrame(index=bt_dates)
    equity_df["NIFTY50 Benchmark"] = (1.0 + bm_bt).cumprod() * 100.0
    dd_df = pd.DataFrame(index=bt_dates)
    dd_df["NIFTY50 Benchmark"] = (equity_df["NIFTY50 Benchmark"] / equity_df["NIFTY50 Benchmark"].cummax() - 1.0) * 100.0

    lb_rows = []
    for s in strat_names:
        s_ret = pd.Series(ret_log[s], index=bt_dates)
        equity_df[s] = (1.0 + s_ret).cumprod() * 100.0
        dd_df[s] = (equity_df[s] / equity_df[s].cummax() - 1.0) * 100.0
        ann_to = float(np.mean(turnover_log[s]) * 12.0)
        lb_rows.append({"strategy": s, **_strategy_perf_metrics(s_ret, bm_bt, ann_to)})

    lb_rows.append({"strategy": "NIFTY50 Benchmark", **_strategy_perf_metrics(bm_bt, bm_bt, 0.0)})
    leaderboard = pd.DataFrame(lb_rows).sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)

    # Persist rebalance snapshots into SQLite warehouse
    if snap_rows:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM portfolio_snapshots;")
            conn.executemany(
                "INSERT OR REPLACE INTO portfolio_snapshots (rebalance_date, strategy, ticker, weight) VALUES (?, ?, ?, ?)",
                snap_rows,
            )
            conn.commit()

    equity_df.to_csv(PROCESSED_DIR / "backtest_equity_curves.csv")
    dd_df.to_csv(PROCESSED_DIR / "backtest_drawdowns.csv")
    leaderboard.to_csv(PROCESSED_DIR / "backtest_leaderboard.csv", index=False)

    return {
        "equity_curves": equity_df,
        "drawdowns": dd_df,
        "leaderboard": leaderboard,
        "bt_returns": {s: pd.Series(ret_log[s], index=bt_dates) for s in strat_names},
    }
