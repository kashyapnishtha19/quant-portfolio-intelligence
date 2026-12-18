"""Fixed Income & Term Structure Engine: Nelson-Siegel Yield Curve, Duration, Convexity & DV01."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import DB_PATH, PROCESSED_DIR, ensure_directories


def nelson_siegel(t: np.ndarray, b0: float, b1: float, b2: float, tau: float) -> np.ndarray:
    x = np.maximum(t, 1e-4) / max(tau, 1e-4)
    term1 = (1.0 - np.exp(-x)) / x
    term2 = term1 - np.exp(-x)
    return b0 + b1 * term1 + b2 * term2


def _bond_analytics(maturity_yrs: float, coupon_rate: float, ytm: float, face: float = 1000.0, freq: int = 2) -> dict[str, float]:
    n_cf = int(round(maturity_yrs * freq))
    n_cf = max(n_cf, 1)
    times = np.arange(1, n_cf + 1) / freq
    cf = np.full(n_cf, face * coupon_rate / freq)
    cf[-1] += face
    disc = np.power(1.0 + ytm / freq, -times * freq)
    pv_cf = cf * disc
    price = float(np.sum(pv_cf))
    mac_dur = float(np.sum(times * pv_cf) / max(price, 1e-8))
    mod_dur = mac_dur / (1.0 + ytm / freq)
    convexity = float(np.sum(times * (times + 1.0 / freq) * pv_cf) / (max(price, 1e-8) * (1.0 + ytm / freq) ** 2))
    dv01 = mod_dur * price * 0.0001  # ₹ price move per 1 bp yield change
    return {
        "price": round(price, 2),
        "macaulay_dur": round(mac_dur, 2),
        "modified_dur": round(mod_dur, 2),
        "convexity": round(convexity, 2),
        "dv01_per_1k": round(dv01, 4),
    }


def run_yield_curve_engine() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        m = pd.read_sql_query("SELECT repo_rate_pct, gsec_10y_pct FROM macro_indicators ORDER BY trade_date DESC LIMIT 1", conn)

    repo = float(m["repo_rate_pct"].iloc[0])
    g10 = float(m["gsec_10y_pct"].iloc[0])

    # Realistic Indian G-Sec benchmark curve maturities (years)
    maturities = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    observed_y = np.array([
        repo + 0.12, repo + 0.24, repo + 0.36, repo + 0.49,
        repo + 0.62, g10 - 0.14, g10 - 0.05, g10,
        g10 + 0.14, g10 + 0.22, g10 + 0.28,
    ]) + np.array([0.02, -0.01, 0.03, -0.02, 0.01, 0.02, -0.01, 0.0, 0.02, -0.01, 0.01])

    # Fit 4-parameter Nelson-Siegel curve via least squares
    def loss(params: np.ndarray) -> float:
        b0, b1, b2, tau = params
        if tau <= 0.15 or tau > 12.0:
            return 1e6
        pred = nelson_siegel(maturities, b0, b1, b2, tau)
        return float(np.sum((pred - observed_y) ** 2))

    res = minimize(loss, np.array([g10 + 0.35, -1.2, 0.6, 2.4]), method="Nelder-Mead")
    b0, b1, b2, tau = [float(x) for x in res.x]
    fitted_y = nelson_siegel(maturities, b0, b1, b2, tau)
    rmse_bps = float(np.sqrt(np.mean((fitted_y - observed_y) ** 2)) * 100.0)

    bond_rows = []
    for t, oy, fy in zip(maturities, observed_y, fitted_y):
        ytm = fy / 100.0
        coupon = max(ytm - 0.002, 0.04) if t >= 1.0 else 0.0
        ba = _bond_analytics(t, coupon, ytm)
        # Duration + convexity price change for +100 bps shock
        shock = 0.01
        pct_shock_100 = (-ba["modified_dur"] * shock + 0.5 * ba["convexity"] * (shock ** 2)) * 100.0
        bond_rows.append(
            {
                "maturity_yrs": t,
                "observed_yield_pct": round(float(oy), 3),
                "ns_fitted_yield_pct": round(float(fy), 3),
                "residual_bps": round(float((oy - fy) * 100.0), 2),
                **ba,
                "shock_plus100bps_pct": round(pct_shock_100, 2),
            }
        )

    curve_df = pd.DataFrame(bond_rows)
    params_meta = {
        "beta0_level": round(b0, 3),
        "beta1_slope": round(b1, 3),
        "beta2_curvature": round(b2, 3),
        "tau_decay": round(tau, 3),
        "fit_rmse_bps": round(rmse_bps, 2),
        "spread_10y_2y_bps": round(float((fitted_y[maturities == 10.0][0] - fitted_y[maturities == 2.0][0]) * 100.0), 1),
    }

    curve_df.to_csv(PROCESSED_DIR / "yield_curve_nelson_siegel.csv", index=False)
    (PROCESSED_DIR / "nelson_siegel_params.json").write_text(json.dumps(params_meta, indent=2), encoding="utf-8")
    return {"curve": curve_df, "params": params_meta}
