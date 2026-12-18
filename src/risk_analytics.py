"""Institutional Risk Desk Engine:
- Historical, Parametric & Cornish-Fisher VaR (95%/99%) + CVaR / Expected Shortfall
- Exact Euler Component VaR & Marginal VaR Contribution
- Multi-Factor Attribution Regression (Market, Value, Quality, Momentum) with t-stats & R²
- 4 Macro Crisis Stress Test Scenarios
- Full Downside & Capture Metrics (Sortino, Calmar, Omega, Up/Down Capture)
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import PROCESSED_DIR, RISK_FREE_ANNUAL, TRADING_DAYS_YEAR, ensure_directories


def _cornish_fisher_var(returns: np.ndarray, alpha: float = 0.05) -> float:
    """Skewness & kurtosis adjusted VaR (Cornish-Fisher expansion)."""
    mu = float(np.mean(returns))
    sig = float(np.std(returns, ddof=1))
    s = float(stats.skew(returns))
    k = float(stats.kurtosis(returns))  # excess kurtosis
    z = float(stats.norm.ppf(alpha))
    z_cf = (
        z
        + (z ** 2 - 1) * s / 6.0
        + (z ** 3 - 3 * z) * k / 24.0
        - (2 * z ** 3 - 5 * z) * (s ** 2) / 36.0
    )
    return float(-(mu + z_cf * sig))


def _compute_metrics(port_r: pd.Series, bm_r: pd.Series) -> dict[str, Any]:
    r = port_r.dropna().to_numpy(dtype=float)
    b = bm_r.loc[port_r.dropna().index].to_numpy(dtype=float)
    rf_d = RISK_FREE_ANNUAL / TRADING_DAYS_YEAR

    ann_ret = float((1.0 + np.mean(r)) ** TRADING_DAYS_YEAR - 1.0)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS_YEAR))
    downside = r[r < rf_d] - rf_d
    down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_YEAR)) if len(downside) else 1e-6

    cum = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(cum)
    dd = cum / peak - 1.0
    max_dd = float(np.min(dd))

    sharpe = (ann_ret - RISK_FREE_ANNUAL) / max(ann_vol, 1e-6)
    sortino = (ann_ret - RISK_FREE_ANNUAL) / max(down_dev, 1e-6)
    calmar = ann_ret / max(abs(max_dd), 1e-6)

    gains = float(np.sum(np.maximum(r - rf_d, 0.0)))
    losses = float(np.sum(np.maximum(rf_d - r, 0.0)))
    omega = gains / max(losses, 1e-8)

    # VaR & CVaR (1-day loss positive convention)
    var95_hist = float(-np.quantile(r, 0.05))
    var99_hist = float(-np.quantile(r, 0.01))
    var95_param = float(-(np.mean(r) + stats.norm.ppf(0.05) * np.std(r, ddof=1)))
    var95_cf = _cornish_fisher_var(r, 0.05)
    cvar95 = float(-np.mean(r[r <= np.quantile(r, 0.05)]))
    cvar99 = float(-np.mean(r[r <= np.quantile(r, 0.01)]))

    # Beta, Alpha, Capture ratios
    beta = float(np.cov(r, b)[0, 1] / max(np.var(b), 1e-8))
    bm_ann = float((1.0 + np.mean(b)) ** TRADING_DAYS_YEAR - 1.0)
    alpha = ann_ret - (RISK_FREE_ANNUAL + beta * (bm_ann - RISK_FREE_ANNUAL))
    te = float(np.std(r - b, ddof=1) * np.sqrt(TRADING_DAYS_YEAR))
    info_ratio = (ann_ret - bm_ann) / max(te, 1e-6)

    up_m = b > 0
    dn_m = b < 0
    up_cap = float(100.0 * np.mean(r[up_m]) / max(np.mean(b[up_m]), 1e-8))
    dn_cap = float(100.0 * np.mean(r[dn_m]) / min(np.mean(b[dn_m]), -1e-8))

    return {
        "ann_return_pct": round(ann_ret * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "omega_ratio": round(omega, 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "var_95_hist_pct": round(var95_hist * 100, 2),
        "var_95_param_pct": round(var95_param * 100, 2),
        "var_95_cf_pct": round(var95_cf * 100, 2),
        "var_99_hist_pct": round(var99_hist * 100, 2),
        "cvar_95_pct": round(cvar95 * 100, 2),
        "cvar_99_pct": round(cvar99 * 100, 2),
        "beta": round(beta, 3),
        "capm_alpha_pct": round(alpha * 100, 2),
        "information_ratio": round(info_ratio, 3),
        "up_capture_pct": round(up_cap, 1),
        "down_capture_pct": round(dn_cap, 1),
        "skewness": round(float(stats.skew(r)), 3),
        "excess_kurtosis": round(float(stats.kurtosis(r)), 3),
    }


def _euler_component_var(tickers: list[str], w: np.ndarray, cov_daily: np.ndarray, z: float = 1.64485) -> pd.DataFrame:
    """Exact Euler decomposition of Parametric 95% VaR: sum(Component VaR) == Total VaR."""
    port_vol = float(np.sqrt(max(w @ cov_daily @ w, 1e-12)))
    total_var = z * port_vol
    marginal_var = z * (cov_daily @ w) / port_vol
    comp_var = w * marginal_var
    df = pd.DataFrame(
        {
            "ticker": tickers,
            "weight_pct": np.round(w * 100, 2),
            "marginal_var_95_pct": np.round(marginal_var * 100, 3),
            "component_var_95_pct": np.round(comp_var * 100, 3),
            "risk_share_pct": np.round(100.0 * comp_var / max(total_var, 1e-12), 2),
        }
    ).sort_values("risk_share_pct", ascending=False).reset_index(drop=True)
    return df


def _factor_attribution_ols(port_r: pd.Series, bm_r: pd.Series, eq_rets: pd.DataFrame, screener: pd.DataFrame) -> pd.DataFrame:
    """Construct long-short Value, Quality & Momentum factor proxies and run OLS attribution."""
    scr = screener.set_index("ticker")

    def _ls_factor(col: str) -> pd.Series:
        top = scr.nlargest(5, col).index.tolist()
        bot = scr.nsmallest(5, col).index.tolist()
        return eq_rets[top].mean(axis=1) - eq_rets[bot].mean(axis=1)

    factors = pd.DataFrame(
        {
            "Market (MKT)": bm_r - RISK_FREE_ANNUAL / TRADING_DAYS_YEAR,
            "Value (VAL)": _ls_factor("value_score"),
            "Quality (QUAL)": _ls_factor("quality_score"),
            "Momentum (MOM)": _ls_factor("momentum_score"),
        }
    ).loc[port_r.index]

    y = (port_r - RISK_FREE_ANNUAL / TRADING_DAYS_YEAR).to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(y)), factors.to_numpy(dtype=float)])
    beta_hat, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta_hat
    n, k = X.shape
    s2 = float(np.sum(resid ** 2)) / max(n - k, 1)
    cov_b = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov_b), 1e-12))
    t_stats = beta_hat / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=max(n - k, 1)))
    r2 = 1.0 - float(np.sum(resid ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)

    names = ["Alpha (Ann. %)"] + list(factors.columns)
    vals = [beta_hat[0] * TRADING_DAYS_YEAR * 100.0] + list(beta_hat[1:])
    return pd.DataFrame(
        {
            "factor": names,
            "exposure": np.round(vals, 4),
            "t_stat": np.round(t_stats, 2),
            "p_value": np.round(p_vals, 5),
            "significant_5pct": [bool(p < 0.05) for p in p_vals],
            "model_r2": round(r2, 4),
        }
    )


def _historical_stress_tests(w: np.ndarray, tickers: list[str], sec_meta: pd.DataFrame) -> pd.DataFrame:
    """Apply 4 institutional crisis shock vectors by sector."""
    sec_map = sec_meta.set_index("ticker")["sector"].to_dict()
    scenarios = {
        "Global Liquidity Crash": {"IT": -0.22, "Banking": -0.30, "FMCG": -0.10, "Pharma": -0.06, "Energy": -0.26, "Auto": -0.32, "Infra": -0.28},
        "Aggressive Rate Hike (+200bps)": {"IT": -0.18, "Banking": -0.08, "FMCG": -0.12, "Pharma": -0.05, "Energy": -0.04, "Auto": -0.16, "Infra": -0.14},
        "Stagflation & Oil Shock": {"IT": -0.11, "Banking": -0.17, "FMCG": -0.09, "Pharma": -0.02, "Energy": 0.14, "Auto": -0.22, "Infra": -0.16},
        "Defensive Flight-to-Quality": {"IT": 0.06, "Banking": -0.12, "FMCG": 0.11, "Pharma": 0.14, "Energy": -0.09, "Auto": -0.15, "Infra": -0.10},
    }
    rows = []
    for name, shocks in scenarios.items():
        s_vec = np.array([shocks.get(sec_map[t], -0.15) for t in tickers])
        p_loss_pct = float((w @ s_vec) * 100.0)
        # Benchmark rough shock = average sector shock
        bm_loss_pct = float(np.mean(s_vec) * 100.0)
        rows.append(
            {
                "scenario": name,
                "portfolio_impact_pct": round(p_loss_pct, 2),
                "benchmark_impact_pct": round(bm_loss_pct, 2),
                "relative_cushion_pp": round(p_loss_pct - bm_loss_pct, 2),
                "loss_on_1cr_lakhs": round(p_loss_pct, 2),  # 1% of ₹1 Cr = ₹1 Lakh!
            }
        )
    return pd.DataFrame(rows)


def run_risk_analytics(
    eq_rets: pd.DataFrame,
    bm_rets: pd.Series,
    sec_meta: pd.DataFrame,
    opt_res: dict[str, Any],
    screener: pd.DataFrame,
) -> dict[str, Any]:
    ensure_directories()
    tickers = eq_rets.columns.tolist()
    w_bl = opt_res["portfolios"]["Black-Litterman"]
    w_rp = opt_res["portfolios"]["Risk Parity (ERC)"]
    w_ms = opt_res["portfolios"]["Max Sharpe (Tangency)"]

    bl_series = pd.Series(eq_rets.to_numpy() @ w_bl, index=eq_rets.index, name="Black-Litterman")
    rp_series = pd.Series(eq_rets.to_numpy() @ w_rp, index=eq_rets.index, name="Risk Parity")
    ms_series = pd.Series(eq_rets.to_numpy() @ w_ms, index=eq_rets.index, name="Max Sharpe")

    metrics_bl = _compute_metrics(bl_series, bm_rets)
    metrics_rp = _compute_metrics(rp_series, bm_rets)
    metrics_ms = _compute_metrics(ms_series, bm_rets)
    metrics_bm = _compute_metrics(bm_rets, bm_rets)

    cov_daily = opt_res["cov_ann"] / TRADING_DAYS_YEAR
    cvar_df = _euler_component_var(tickers, w_bl, cov_daily)
    factor_df = _factor_attribution_ols(bl_series, bm_rets, eq_rets, screener)
    stress_df = _historical_stress_tests(w_bl, tickers, sec_meta)

    risk_table = pd.DataFrame(
        [
            {"portfolio": "Black-Litterman", **metrics_bl},
            {"portfolio": "Max Sharpe (Tangency)", **metrics_ms},
            {"portfolio": "Risk Parity (ERC)", **metrics_rp},
            {"portfolio": "NIFTY50 Benchmark", **metrics_bm},
        ]
    )

    risk_table.to_csv(PROCESSED_DIR / "risk_desk_metrics.csv", index=False)
    cvar_df.to_csv(PROCESSED_DIR / "component_var.csv", index=False)
    factor_df.to_csv(PROCESSED_DIR / "factor_attribution.csv", index=False)
    stress_df.to_csv(PROCESSED_DIR / "macro_stress_tests.csv", index=False)
    (PROCESSED_DIR / "bl_risk_summary.json").write_text(json.dumps(metrics_bl, indent=2), encoding="utf-8")

    return {
        "risk_table": risk_table,
        "component_var": cvar_df,
        "factor_attribution": factor_df,
        "stress_tests": stress_df,
        "bl_daily_returns": bl_series,
        "bl_metrics": metrics_bl,
    }
