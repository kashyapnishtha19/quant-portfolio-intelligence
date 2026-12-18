"""Unsupervised 3-State Gaussian EM Market Regime Switching Model (pure NumPy).

Classifies every trading day into:
- Bull / Low-Vol
- Sideways / Transition
- Bear / High-Vol Crisis
using rolling benchmark return & realized volatility features, then estimates the
empirical Markov transition probability matrix and regime-conditional statistics.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RANDOM_SEED, TRADING_DAYS_YEAR, ensure_directories


def _fit_gaussian_mixture_em(X: np.ndarray, k: int = 3, max_iter: int = 60, seed: int = RANDOM_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Fit diagonal-covariance Gaussian Mixture Model via EM."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    # Initialize means by quantiles of volatility feature (col 1) for deterministic convergence
    q_pts = np.quantile(X[:, 1], [0.22, 0.58, 0.88])
    means = np.array([X[np.argmin(np.abs(X[:, 1] - q))] for q in q_pts], dtype=float)
    vars_ = np.tile(np.var(X, axis=0) + 1e-4, (k, 1))
    weights = np.full(k, 1.0 / k)

    resp = np.zeros((n, k))
    for _ in range(max_iter):
        # E-step (log-space for numerical stability)
        log_prob = np.zeros((n, k))
        for j in range(k):
            diff = X - means[j]
            log_gauss = -0.5 * (np.sum(np.log(2.0 * np.pi * vars_[j])) + np.sum((diff ** 2) / vars_[j], axis=1))
            log_prob[:, j] = np.log(max(weights[j], 1e-12)) + log_gauss

        max_lp = log_prob.max(axis=1, keepdims=True)
        exp_lp = np.exp(log_prob - max_lp)
        new_resp = exp_lp / np.maximum(exp_lp.sum(axis=1, keepdims=True), 1e-12)
        if np.max(np.abs(new_resp - resp)) < 1e-4:
            resp = new_resp
            break
        resp = new_resp

        # M-step
        nk = np.maximum(resp.sum(axis=0), 1e-8)
        weights = nk / n
        means = (resp.T @ X) / nk[:, None]
        for j in range(k):
            diff = X - means[j]
            vars_[j] = (resp[:, j:j + 1] * (diff ** 2)).sum(axis=0) / nk[j] + 1e-4

    labels = np.argmax(resp, axis=1)
    return labels, resp


def run_regime_detection() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        bm = pd.read_sql_query(
            "SELECT trade_date, close_price, daily_return FROM daily_prices WHERE ticker='NIFTY50' ORDER BY trade_date",
            conn,
        )
        macro = pd.read_sql_query("SELECT trade_date, india_vix, true_regime FROM macro_indicators ORDER BY trade_date", conn)

    df = bm.merge(macro, on="trade_date", how="left").dropna(subset=["daily_return"]).copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    r = df["daily_return"]
    df["roll_ret_21d"] = r.rolling(21, min_periods=10).mean() * TRADING_DAYS_YEAR
    df["roll_vol_21d"] = r.rolling(21, min_periods=10).std() * np.sqrt(TRADING_DAYS_YEAR)
    df = df.dropna(subset=["roll_ret_21d", "roll_vol_21d"]).reset_index(drop=True)

    # Features: 21d annualized return, 21d annualized realized volatility, standardized VIX
    raw = df[["roll_ret_21d", "roll_vol_21d", "india_vix"]].to_numpy(dtype=float)
    X_std = (raw - raw.mean(axis=0)) / np.maximum(raw.std(axis=0), 1e-8)
    raw_labels, resp = _fit_gaussian_mixture_em(X_std, k=3)

    # Order states by volatility ascending -> Bull Low-Vol, Sideways Transition, Bear High-Vol
    state_vol = {j: float(df.loc[raw_labels == j, "roll_vol_21d"].mean()) for j in range(3)}
    ordered = sorted(state_vol, key=lambda j: state_vol[j])
    label_names = {
        ordered[0]: "Bull / Low-Vol",
        ordered[1]: "Sideways / Transition",
        ordered[2]: "Bear / High-Vol Crisis",
    }
    df["detected_regime"] = [label_names[j] for j in raw_labels]
    df["prob_bull"] = np.round(resp[:, ordered[0]], 4)
    df["prob_sideways"] = np.round(resp[:, ordered[1]], 4)
    df["prob_bear"] = np.round(resp[:, ordered[2]], 4)

    # Summary statistics per detected regime
    summary = (
        df.groupby("detected_regime")
        .agg(
            days=("trade_date", "count"),
            ann_return_pct=("daily_return", lambda s: round(float(s.mean() * TRADING_DAYS_YEAR * 100), 2)),
            ann_vol_pct=("daily_return", lambda s: round(float(s.std() * np.sqrt(TRADING_DAYS_YEAR) * 100), 2)),
            avg_vix=("india_vix", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
    )
    summary["time_share_pct"] = (100.0 * summary["days"] / summary["days"].sum()).round(1)
    summary["sharpe"] = ((summary["ann_return_pct"] - 6.8) / np.maximum(summary["ann_vol_pct"], 0.1)).round(2)

    order_list = ["Bull / Low-Vol", "Sideways / Transition", "Bear / High-Vol Crisis"]
    summary["ord"] = summary["detected_regime"].map({k: i for i, k in enumerate(order_list)})
    summary = summary.sort_values("ord").drop(columns=["ord"]).reset_index(drop=True)

    # Markov transition matrix
    trans = pd.crosstab(df["detected_regime"].iloc[:-1].values, df["detected_regime"].iloc[1:].values, normalize="index") * 100.0
    trans = trans.reindex(index=order_list, columns=order_list).fillna(0.0).round(2)

    df.to_csv(PROCESSED_DIR / "regime_timeline.csv", index=False)
    summary.to_csv(PROCESSED_DIR / "regime_summary.csv", index=False)
    trans.to_csv(PROCESSED_DIR / "regime_transition_matrix.csv")

    return {"timeline": df, "summary": summary, "transition_matrix": trans}


if __name__ == "__main__":
    out = run_regime_detection()
    print(out["summary"].to_string(index=False))
    print("\nTransition Matrix (%):")
    print(out["transition_matrix"].to_string())
