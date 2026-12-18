"""Derivatives Desk: Black-Scholes-Merton Pricing, Analytical Greeks, IV Smile & Payoff Strategies."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import DB_PATH, PROCESSED_DIR, RISK_FREE_ANNUAL, ensure_directories


def bsm_price_and_greeks(S: float, K: float, T: float, r: float, sigma: float, opt_type: str = "call") -> dict[str, float]:
    """Exact Black-Scholes-Merton European option price & all 5 Greeks."""
    T = max(T, 1e-5)
    sigma = max(sigma, 1e-4)
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = float(norm.pdf(d1))

    if opt_type == "call":
        price = S * float(norm.cdf(d1)) - K * np.exp(-r * T) * float(norm.cdf(d2))
        delta = float(norm.cdf(d1))
        theta = (-(S * pdf_d1 * sigma) / (2 * sqrt_t) - r * K * np.exp(-r * T) * float(norm.cdf(d2))) / 365.0
        rho = (K * T * np.exp(-r * T) * float(norm.cdf(d2))) / 100.0
    else:
        price = K * np.exp(-r * T) * float(norm.cdf(-d2)) - S * float(norm.cdf(-d1))
        delta = float(norm.cdf(d1)) - 1.0
        theta = (-(S * pdf_d1 * sigma) / (2 * sqrt_t) + r * K * np.exp(-r * T) * float(norm.cdf(-d2))) / 365.0
        rho = (-K * T * np.exp(-r * T) * float(norm.cdf(-d2))) / 100.0

    gamma = pdf_d1 / (S * sigma * sqrt_t)
    vega = (S * pdf_d1 * sqrt_t) / 100.0  # per 1% vol move

    return {
        "price": float(price),
        "delta": float(delta),
        "gamma": float(gamma),
        "theta_per_day": float(theta),
        "vega_per_1pct": float(vega),
        "rho_per_1pct": float(rho),
    }


def solve_implied_vol(market_price: float, S: float, K: float, T: float, r: float, opt_type: str = "call") -> float:
    """Newton-Raphson Implied Volatility solver."""
    sigma = 0.20
    for _ in range(40):
        res = bsm_price_and_greeks(S, K, T, r, sigma, opt_type)
        diff = res["price"] - market_price
        if abs(diff) < 1e-6:
            return float(sigma)
        vega_raw = res["vega_per_1pct"] * 100.0
        if vega_raw < 1e-6:
            break
        sigma = float(np.clip(sigma - diff / vega_raw, 0.02, 2.5))
    return float(sigma)


def run_options_greeks_lab() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        last_bm = pd.read_sql_query(
            "SELECT close_price FROM daily_prices WHERE ticker='NIFTY50' ORDER BY trade_date DESC LIMIT 1",
            conn,
        )
        vix_row = pd.read_sql_query("SELECT india_vix FROM macro_indicators ORDER BY trade_date DESC LIMIT 1", conn)

    S0 = round(float(last_bm["close_price"].iloc[0]) / 100.0) * 100.0
    atm_iv = float(np.clip(vix_row["india_vix"].iloc[0] / 100.0, 0.12, 0.35))
    r = RISK_FREE_ANNUAL

    # 1. Option Chain & Greeks + Volatility Smile Surface across 4 tenors
    moneyness_grid = np.array([0.88, 0.92, 0.95, 0.98, 1.00, 1.02, 1.05, 1.08, 1.12])
    tenors_days = [14, 30, 60, 120]
    surface_rows = []

    for td in tenors_days:
        T = td / 365.0
        for m in moneyness_grid:
            K = round(S0 * m / 50.0) * 50.0
            # Realistic equity index smirk: steep downside put skew + mild upside wing
            skew_adj = -0.34 * (m - 1.0) + 1.85 * ((m - 1.0) ** 2) * np.sqrt(30.0 / td)
            true_iv = float(np.clip(atm_iv + skew_adj, 0.09, 0.65))
            call_g = bsm_price_and_greeks(S0, K, T, r, true_iv, "call")
            put_g = bsm_price_and_greeks(S0, K, T, r, true_iv, "put")
            # Verify Newton-Raphson inversion accuracy
            solved_iv = solve_implied_vol(call_g["price"], S0, K, T, r, "call")
            surface_rows.append(
                {
                    "tenor_days": td,
                    "strike": K,
                    "moneyness": round(float(K / S0), 3),
                    "implied_vol_pct": round(solved_iv * 100, 2),
                    "call_price": round(call_g["price"], 2),
                    "put_price": round(put_g["price"], 2),
                    "call_delta": round(call_g["delta"], 3),
                    "put_delta": round(put_g["delta"], 3),
                    "gamma_x1e4": round(call_g["gamma"] * 1e4, 3),
                    "call_theta": round(call_g["theta_per_day"], 2),
                    "vega": round(call_g["vega_per_1pct"], 2),
                }
            )

    surface_df = pd.DataFrame(surface_rows)
    chain_30d = surface_df[surface_df["tenor_days"] == 30].copy().reset_index(drop=True)

    # 2. Multi-Leg Institutional Strategy Payoffs (30-day expiry)
    T30 = 30.0 / 365.0
    s_grid = np.linspace(S0 * 0.85, S0 * 1.15, 121)

    def _p(K: float, typ: str) -> float:
        m = K / S0
        iv = float(np.clip(atm_iv - 0.34 * (m - 1.0) + 1.85 * ((m - 1.0) ** 2), 0.09, 0.65))
        return bsm_price_and_greeks(S0, K, T30, r, iv, typ)["price"]

    k_atm = S0
    k_otm_c = round(S0 * 1.04 / 50.0) * 50.0
    k_wing_c = round(S0 * 1.08 / 50.0) * 50.0
    k_otm_p = round(S0 * 0.96 / 50.0) * 50.0
    k_wing_p = round(S0 * 0.92 / 50.0) * 50.0

    # Long Straddle
    straddle_cost = _p(k_atm, "call") + _p(k_atm, "put")
    pay_straddle = np.maximum(s_grid - k_atm, 0) + np.maximum(k_atm - s_grid, 0) - straddle_cost

    # Short Iron Condor (collect net credit)
    ic_credit = (_p(k_otm_c, "call") - _p(k_wing_c, "call")) + (_p(k_otm_p, "put") - _p(k_wing_p, "put"))
    pay_ic = (
        ic_credit
        - np.maximum(s_grid - k_otm_c, 0) + np.maximum(s_grid - k_wing_c, 0)
        - np.maximum(k_otm_p - s_grid, 0) + np.maximum(k_wing_p - s_grid, 0)
    )

    # Bull Call Spread
    bcs_cost = _p(k_atm, "call") - _p(k_wing_c, "call")
    pay_bcs = np.maximum(s_grid - k_atm, 0) - np.maximum(s_grid - k_wing_c, 0) - bcs_cost

    # Protective Collar (Long stock + Long OTM Put - Short OTM Call)
    col_net = _p(k_otm_p, "put") - _p(k_otm_c, "call")
    pay_collar = (s_grid - S0) + np.maximum(k_otm_p - s_grid, 0) - np.maximum(s_grid - k_otm_c, 0) - col_net

    payoffs_df = pd.DataFrame(
        {
            "expiry_spot": np.round(s_grid, 1),
            "long_straddle": np.round(pay_straddle, 2),
            "iron_condor": np.round(pay_ic, 2),
            "bull_call_spread": np.round(pay_bcs, 2),
            "protective_collar": np.round(pay_collar, 2),
        }
    )

    strat_summary = pd.DataFrame(
        [
            {"strategy": "Long Straddle (ATM)", "net_debit_credit": round(-straddle_cost, 2), "max_profit": "Unlimited", "max_loss": round(float(pay_straddle.min()), 2)},
            {"strategy": "Short Iron Condor", "net_debit_credit": round(ic_credit, 2), "max_profit": round(float(pay_ic.max()), 2), "max_loss": round(float(pay_ic.min()), 2)},
            {"strategy": "Bull Call Spread", "net_debit_credit": round(-bcs_cost, 2), "max_profit": round(float(pay_bcs.max()), 2), "max_loss": round(float(pay_bcs.min()), 2)},
            {"strategy": "Protective Collar", "net_debit_credit": round(-col_net, 2), "max_profit": round(float(pay_collar.max()), 2), "max_loss": round(float(pay_collar.min()), 2)},
        ]
    )

    meta = {"spot_price": S0, "atm_iv_pct": round(atm_iv * 100, 2), "risk_free_pct": round(r * 100, 2), "strikes_evaluated": int(len(surface_df))}

    surface_df.to_csv(PROCESSED_DIR / "options_iv_surface.csv", index=False)
    chain_30d.to_csv(PROCESSED_DIR / "options_chain_30d.csv", index=False)
    payoffs_df.to_csv(PROCESSED_DIR / "options_strategy_payoffs.csv", index=False)
    strat_summary.to_csv(PROCESSED_DIR / "options_strategy_summary.csv", index=False)
    (PROCESSED_DIR / "options_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "surface": surface_df,
        "chain_30d": chain_30d,
        "payoffs": payoffs_df,
        "strategy_summary": strat_summary,
        "meta": meta,
    }
