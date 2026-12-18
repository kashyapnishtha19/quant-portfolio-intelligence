"""Institutional Portfolio Optimization Suite:
- Ledoit-Wolf Shrinkage Covariance Estimator (stabilizes noisy sample covariances)
- Minimum Variance Portfolio (MVP)
- Maximum Sharpe (Tangency) Portfolio
- Equal Risk Contribution (Risk Parity / ERC)
- CVaR / Expected Shortfall Minimization
- Black-Litterman Model (Equilibrium Prior + Quantitative Investor Views)
- 55-point Efficient Frontier Generator
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import MAX_WEIGHT_CAP, PROCESSED_DIR, RISK_FREE_ANNUAL, TRADING_DAYS_YEAR, ensure_directories


def ledoit_wolf_shrinkage(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrink sample covariance toward scaled identity matrix (Oracle-like shrinkage)."""
    X = returns - returns.mean(axis=0, keepdims=True)
    n, p = X.shape
    sample_cov = (X.T @ X) / max(n - 1, 1)
    mu_trace = np.trace(sample_cov) / p
    target = mu_trace * np.eye(p)

    # Estimate optimal shrinkage intensity delta (Ledoit & Wolf 2004 simplified estimator)
    delta_num = 0.0
    for i in range(n):
        xi = X[i:i + 1].T @ X[i:i + 1]
        delta_num += float(np.sum((xi - sample_cov) ** 2))
    delta_num /= (n ** 2)
    denom = float(np.sum((sample_cov - target) ** 2))
    shrink = float(np.clip(delta_num / max(denom, 1e-12), 0.0, 1.0))

    shrunk = (1.0 - shrink) * sample_cov + shrink * target
    # Guarantee strict positive-definiteness
    eig_min = float(np.min(np.linalg.eigvalsh(shrunk)))
    if eig_min < 1e-8:
        shrunk += (1e-8 - eig_min) * np.eye(p)
    return shrunk, shrink


def portfolio_stats(w: np.ndarray, mu_ann: np.ndarray, cov_ann: np.ndarray) -> tuple[float, float, float]:
    ret = float(w @ mu_ann)
    vol = float(np.sqrt(max(w @ cov_ann @ w, 1e-12)))
    sharpe = (ret - RISK_FREE_ANNUAL) / max(vol, 1e-8)
    return ret, vol, sharpe


def _solve_min_var(cov_ann: np.ndarray, cap: float = MAX_WEIGHT_CAP) -> np.ndarray:
    n = cov_ann.shape[0]
    bounds = [(0.0, cap)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(lambda w: float(w @ cov_ann @ w), np.full(n, 1.0 / n), method="SLSQP", bounds=bounds, constraints=cons)
    return np.clip(res.x, 0.0, 1.0) / np.sum(np.clip(res.x, 0.0, 1.0))


def _solve_max_sharpe(mu_ann: np.ndarray, cov_ann: np.ndarray, cap: float = MAX_WEIGHT_CAP) -> np.ndarray:
    n = cov_ann.shape[0]
    bounds = [(0.0, cap)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w: np.ndarray) -> float:
        r, v, _ = portfolio_stats(w, mu_ann, cov_ann)
        return -(r - RISK_FREE_ANNUAL) / max(v, 1e-8)

    res = minimize(neg_sharpe, np.full(n, 1.0 / n), method="SLSQP", bounds=bounds, constraints=cons)
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _solve_risk_parity(cov_ann: np.ndarray, cap: float = MAX_WEIGHT_CAP) -> np.ndarray:
    """Equal Risk Contribution (ERC): every asset contributes equal % of total variance."""
    n = cov_ann.shape[0]
    bounds = [(0.005, cap)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def objective(w: np.ndarray) -> float:
        p_var = float(w @ cov_ann @ w)
        marginal = cov_ann @ w
        rc = w * marginal
        target = p_var / n
        return float(np.sum((rc - target) ** 2))

    res = minimize(objective, np.full(n, 1.0 / n), method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 400})
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _solve_min_cvar(returns_daily: np.ndarray, alpha: float = 0.05, cap: float = MAX_WEIGHT_CAP) -> np.ndarray:
    """Minimize 95% empirical Conditional Value-at-Risk (Expected Shortfall)."""
    n = returns_daily.shape[1]
    bounds = [(0.0, cap)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def cvar_obj(w: np.ndarray) -> float:
        p_ret = returns_daily @ w
        cutoff = np.quantile(p_ret, alpha)
        tail = p_ret[p_ret <= cutoff]
        return float(-np.mean(tail)) if len(tail) else float(-cutoff)

    res = minimize(cvar_obj, np.full(n, 1.0 / n), method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 250})
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _black_litterman_posterior(
    tickers: list[str],
    mcap_weights: np.ndarray,
    cov_ann: np.ndarray,
    risk_aversion: float = 2.8,
    tau: float = 0.05,
) -> np.ndarray:
    """Black-Litterman equilibrium prior + 3 institutional views."""
    pi = risk_aversion * (cov_ann @ mcap_weights) + RISK_FREE_ANNUAL

    # View 1: Pharma defensives +3% absolute over equilibrium
    # View 2: Banking outperforms Energy by 2.0%
    # View 3: High-quality IT outperforms Auto by 1.5%
    n = len(tickers)
    idx = {t: i for i, t in enumerate(tickers)}
    P = np.zeros((3, n))
    Q = np.array([0.165, 0.020, 0.015])

    for t in ("SUNPHARMA", "DRREDDY", "CIPLA"):
        if t in idx:
            P[0, idx[t]] = 1.0 / 3.0
    for t in ("ICICIBANK", "HDFCBANK"):
        if t in idx:
            P[1, idx[t]] = 0.5
    for t in ("ONGC", "NTPC"):
        if t in idx:
            P[1, idx[t]] = -0.5
    for t in ("TCS", "INFY"):
        if t in idx:
            P[2, idx[t]] = 0.5
    for t in ("MARUTI", "TATAMOTORS"):
        if t in idx:
            P[2, idx[t]] = -0.5

    tau_cov = tau * cov_ann
    omega = np.diag(np.diag(P @ tau_cov @ P.T)) + 1e-6 * np.eye(3)
    inv_tc = np.linalg.inv(tau_cov)
    inv_om = np.linalg.inv(omega)
    post_mu = np.linalg.inv(inv_tc + P.T @ inv_om @ P) @ (inv_tc @ pi + P.T @ inv_om @ Q)
    return post_mu


def _build_efficient_frontier(mu_ann: np.ndarray, cov_ann: np.ndarray, n_pts: int = 45) -> pd.DataFrame:
    n = len(mu_ann)
    w_min = _solve_min_var(cov_ann, cap=0.40)
    r_min = float(w_min @ mu_ann)
    r_max = float(np.quantile(mu_ann, 0.92))
    targets = np.linspace(r_min, r_max, n_pts)
    bounds = [(0.0, 0.45)] * n
    rows = []
    for tgt in targets:
        cons = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=tgt: float(w @ mu_ann) - t},
        ]
        res = minimize(lambda w: float(w @ cov_ann @ w), w_min, method="SLSQP", bounds=bounds, constraints=cons)
        if res.success:
            w = np.clip(res.x, 0.0, 1.0)
            w /= w.sum()
            rr, vv, ss = portfolio_stats(w, mu_ann, cov_ann)
            rows.append({"ann_return_pct": round(rr * 100, 2), "ann_vol_pct": round(vv * 100, 2), "sharpe": round(ss, 3)})
    return pd.DataFrame(rows)


def run_portfolio_optimization(eq_rets: pd.DataFrame, sec_meta: pd.DataFrame) -> dict[str, Any]:
    ensure_directories()
    tickers = eq_rets.columns.tolist()
    R = eq_rets.to_numpy(dtype=float)

    cov_daily_lw, shrink_alpha = ledoit_wolf_shrinkage(R)
    cov_ann = cov_daily_lw * TRADING_DAYS_YEAR
    mu_ann = R.mean(axis=0) * TRADING_DAYS_YEAR

    mcap_map = sec_meta.set_index("ticker")["market_cap_lakh_cr"]
    mcap_vec = np.array([float(mcap_map[t]) for t in tickers])
    w_mcap = mcap_vec / mcap_vec.sum()
    w_eq = np.full(len(tickers), 1.0 / len(tickers))

    bl_mu = _black_litterman_posterior(tickers, w_mcap, cov_ann)

    portfolios = {
        "Max Sharpe (Tangency)": _solve_max_sharpe(mu_ann, cov_ann),
        "Black-Litterman": _solve_max_sharpe(bl_mu, cov_ann),
        "Risk Parity (ERC)": _solve_risk_parity(cov_ann),
        "Minimum Variance": _solve_min_var(cov_ann),
        "Min CVaR (95%)": _solve_min_cvar(R),
        "Equal Weight": w_eq,
        "Market-Cap Weight": w_mcap,
    }

    weights_df = pd.DataFrame({"ticker": tickers})
    summary_rows = []
    for name, w in portfolios.items():
        weights_df[name] = np.round(w, 4)
        rr, vv, ss = portfolio_stats(w, mu_ann, cov_ann)
        eff_n = 1.0 / float(np.sum(w ** 2))
        max_w = float(np.max(w))
        summary_rows.append(
            {
                "portfolio": name,
                "expected_return_pct": round(rr * 100, 2),
                "expected_vol_pct": round(vv * 100, 2),
                "sharpe_ratio": round(ss, 3),
                "max_weight_pct": round(max_w * 100, 1),
                "effective_n_assets": round(eff_n, 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)
    frontier_df = _build_efficient_frontier(mu_ann, cov_ann)

    # Individual asset risk-return points for scatter overlay
    asset_pts = pd.DataFrame(
        {
            "ticker": tickers,
            "sector": [sec_meta.set_index("ticker").loc[t, "sector"] for t in tickers],
            "ann_return_pct": np.round(mu_ann * 100, 2),
            "ann_vol_pct": np.round(np.sqrt(np.diag(cov_ann)) * 100, 2),
        }
    )

    corr_df = eq_rets.corr().round(3)

    weights_df.to_csv(PROCESSED_DIR / "optimal_weights.csv", index=False)
    summary_df.to_csv(PROCESSED_DIR / "optimizer_summary.csv", index=False)
    frontier_df.to_csv(PROCESSED_DIR / "efficient_frontier.csv", index=False)
    corr_df.to_csv(PROCESSED_DIR / "correlation_matrix.csv")
    (PROCESSED_DIR / "shrinkage_meta.json").write_text(
        json.dumps({"ledoit_wolf_shrinkage": round(shrink_alpha, 4), "n_assets": len(tickers), "n_obs": len(R)}, indent=2),
        encoding="utf-8",
    )

    return {
        "weights_df": weights_df,
        "summary_df": summary_df,
        "frontier_df": frontier_df,
        "asset_pts": asset_pts,
        "corr_df": corr_df,
        "portfolios": portfolios,
        "mu_ann": mu_ann,
        "cov_ann": cov_ann,
        "shrinkage": shrink_alpha,
    }
