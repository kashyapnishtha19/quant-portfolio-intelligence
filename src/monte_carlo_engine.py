"""Correlated Monte Carlo Wealth Simulation Engine (Cholesky GBM, 10,000 paths).

Simulates 10,000 correlated 5-year daily paths using Cholesky decomposition of the
Ledoit-Wolf shrunk daily covariance matrix applied to the Black-Litterman portfolio.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import MC_HORIZON_YEARS, MC_SIMULATIONS, PROCESSED_DIR, RANDOM_SEED, TRADING_DAYS_YEAR, ensure_directories


def run_monte_carlo(
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    weights: np.ndarray,
    initial_capital: float = 1000000.0,  # ₹10 Lakhs starting corpus
) -> dict[str, Any]:
    ensure_directories()
    rng = np.random.default_rng(RANDOM_SEED)

    n_assets = len(weights)
    n_steps = MC_HORIZON_YEARS * 12  # monthly granularity for fast 10,000 correlated paths
    dt = 1.0 / 12.0

    cov_m = cov_ann * dt
    eig_min = float(np.min(np.linalg.eigvalsh(cov_m)))
    if eig_min < 1e-10:
        cov_m += (1e-10 - eig_min) * np.eye(n_assets)
    L = np.linalg.cholesky(cov_m)

    # Monthly drift vector (Ito-corrected log-normal GBM)
    diag_var = np.diag(cov_ann)
    drift_m = (mu_ann - 0.5 * diag_var) * dt

    # Vectorized simulation: (n_sims, n_steps + 1)
    port_paths = np.empty((MC_SIMULATIONS, n_steps + 1), dtype=float)
    port_paths[:, 0] = initial_capital

    # Simulate correlated asset log-returns & aggregate via fixed-rebalanced portfolio
    for m in range(1, n_steps + 1):
        z = rng.standard_normal((MC_SIMULATIONS, n_assets))
        correlated_log_r = drift_m + z @ L.T
        asset_simple_r = np.exp(correlated_log_r) - 1.0
        port_r = asset_simple_r @ weights
        port_paths[:, m] = port_paths[:, m - 1] * np.maximum(1.0 + port_r, 0.05)

    months = np.arange(0, n_steps + 1)
    pcts = {
        "month": months,
        "year": np.round(months / 12.0, 2),
        "p05": np.round(np.percentile(port_paths, 5, axis=0), 0),
        "p25": np.round(np.percentile(port_paths, 25, axis=0), 0),
        "p50": np.round(np.percentile(port_paths, 50, axis=0), 0),
        "p75": np.round(np.percentile(port_paths, 75, axis=0), 0),
        "p95": np.round(np.percentile(port_paths, 95, axis=0), 0),
    }
    fan_df = pd.DataFrame(pcts)

    terminal = port_paths[:, -1]
    summary = {
        "n_simulations": MC_SIMULATIONS,
        "horizon_years": MC_HORIZON_YEARS,
        "initial_capital": initial_capital,
        "terminal_p05": round(float(np.percentile(terminal, 5)), 0),
        "terminal_p25": round(float(np.percentile(terminal, 25)), 0),
        "terminal_median": round(float(np.median(terminal)), 0),
        "terminal_mean": round(float(np.mean(terminal)), 0),
        "terminal_p75": round(float(np.percentile(terminal, 75)), 0),
        "terminal_p95": round(float(np.percentile(terminal, 95)), 0),
        "prob_loss_pct": round(float(np.mean(terminal < initial_capital) * 100), 2),
        "prob_double_pct": round(float(np.mean(terminal >= initial_capital * 2.0) * 100), 2),
        "cagr_median_pct": round(float(((np.median(terminal) / initial_capital) ** (1.0 / MC_HORIZON_YEARS) - 1.0) * 100), 2),
        "var_95_terminal_loss_pct": round(float(max(0.0, (initial_capital - np.percentile(terminal, 5)) / initial_capital * 100)), 2),
    }

    fan_df.to_csv(PROCESSED_DIR / "monte_carlo_fan.csv", index=False)
    (PROCESSED_DIR / "monte_carlo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {"fan_df": fan_df, "terminal": terminal, "summary": summary}
