"""Generate 6 years of correlated multi-sector OHLCV bars, fundamentals, macro & earnings data.

Produces realistic institutional market dynamics:
- Multi-factor return generation (Market + Sector + Idiosyncratic) with GARCH volatility clustering
- Embedded macroeconomic regimes (Bull Low-Vol, Sideways/Rate-Hike, Crisis High-Vol)
- Sector-authentic quarterly fundamentals (P/E, P/B, ROE, Debt/Equity, FCF Yield, EPS Growth)
- Earnings events with realistic Post-Earnings Announcement Drift (PEAD)
- Intentional messy feed defects (duplicate bars, NaN prices/fundamentals, bad negative volume)
  for the ETL pipeline to audit, repair, and verify.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    BENCHMARK_TICKER,
    END_DATE,
    RANDOM_SEED,
    RAW_DIR,
    START_DATE,
    UNIVERSE_META,
    ensure_directories,
)


def _assign_macro_regimes(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (regime_label, daily_drift, daily_vol) arrays across 2021–2026."""
    n = len(dates)
    regimes = np.full(n, "Bull / Low-Vol", dtype=object)
    drift = np.full(n, 0.00096)   # ~24% ann bull drift (realistic Nifty bull expansion)
    vol = np.full(n, 0.0078)      # ~12.4% ann vol

    for i, d in enumerate(dates):
        ym = d.strftime("%Y-%m")
        if "2022-02" <= ym <= "2022-08":
            regimes[i] = "Sideways / Rate-Hike"
            drift[i] = 0.00012
            vol[i] = 0.0122
        elif "2023-02" <= ym <= "2023-03" or "2025-01" <= ym <= "2025-02":
            regimes[i] = "Bear / High-Vol Crisis"
            drift[i] = -0.00115
            vol[i] = 0.0195
        elif "2024-09" <= ym <= "2024-12":
            regimes[i] = "Sideways / Rate-Hike"
            drift[i] = 0.00018
            vol[i] = 0.0118
    return regimes, drift, vol


def generate_raw_market_data() -> dict[str, int]:
    ensure_directories()
    rng = np.random.default_rng(RANDOM_SEED)

    dates = pd.bdate_range(START_DATE, END_DATE)
    n_days = len(dates)
    date_strs = dates.strftime("%Y-%m-%d").to_numpy()

    # 1. Securities master table
    sec_rows = [
        {
            "ticker": t,
            "company_name": name,
            "sector": sec,
            "market_cap_lakh_cr": mcap,
            "is_benchmark": 0,
            "currency": "INR",
        }
        for t, name, sec, mcap, _, _ in UNIVERSE_META
    ]
    sec_rows.append(
        {
            "ticker": BENCHMARK_TICKER,
            "company_name": "Nifty 50 Benchmark Index",
            "sector": "Index",
            "market_cap_lakh_cr": 195.0,
            "is_benchmark": 1,
            "currency": "INR",
        }
    )
    securities = pd.DataFrame(sec_rows)

    # 2. Macro indicators & regime-switching benchmark returns (with GARCH-style vol clustering)
    regimes, reg_drift, reg_vol = _assign_macro_regimes(dates)
    mkt_ret = np.zeros(n_days)
    vix = np.zeros(n_days)
    cond_var = reg_vol[0] ** 2
    for t in range(n_days):
        base_v2 = reg_vol[t] ** 2
        prev_eps2 = (mkt_ret[t - 1] - reg_drift[t - 1]) ** 2 if t > 0 else base_v2
        cond_var = 0.14 * base_v2 + 0.12 * prev_eps2 + 0.74 * cond_var
        shock = rng.normal(0.0, 1.0)
        # Occasional fat-tail shock (4% chance in crisis)
        if regimes[t] == "Bear / High-Vol Crisis" and rng.random() < 0.05:
            shock *= 2.1
        mkt_ret[t] = reg_drift[t] + np.sqrt(cond_var) * shock
        vix[t] = np.clip(np.sqrt(cond_var * 252) * 100.0 + rng.normal(0, 0.8), 9.5, 46.0)

    # Macro time series
    repo_rate = np.where(dates < "2022-05-01", 4.0, np.where(dates < "2023-02-01", 5.9, np.where(dates < "2025-04-01", 6.5, 5.75)))
    repo_rate = repo_rate + rng.normal(0, 0.02, n_days)
    cpi = np.clip(5.4 + 1.4 * np.sin(np.linspace(0, 4.2 * np.pi, n_days)) + np.where(regimes == "Sideways / Rate-Hike", 0.9, 0.0) + rng.normal(0, 0.18, n_days), 3.1, 8.2)
    usd_inr = 73.2 + np.linspace(0, 13.8, n_days) + np.cumsum(rng.normal(0, 0.08, n_days))
    gsec = np.clip(repo_rate + 0.65 + 0.18 * (cpi - 5.0) + rng.normal(0, 0.04, n_days), 5.6, 7.9)

    macro = pd.DataFrame(
        {
            "trade_date": date_strs,
            "india_vix": np.round(vix, 2),
            "repo_rate_pct": np.round(repo_rate, 2),
            "cpi_inflation_pct": np.round(cpi, 2),
            "usd_inr": np.round(usd_inr, 2),
            "gsec_10y_pct": np.round(gsec, 2),
            "true_regime": regimes,
        }
    )

    # 3. Correlated Sector Factors
    sectors = sorted({m[2] for m in UNIVERSE_META})
    sector_shocks = {s: rng.normal(0, 0.0082, size=n_days) for s in sectors}
    # Slight sector rotation tilt (IT strong 2021/2024, Banking strong 2023/2025, Pharma defensive in crisis)
    for i, d in enumerate(dates):
        if regimes[i] == "Bear / High-Vol Crisis":
            sector_shocks["Pharma"][i] += 0.0012
            sector_shocks["FMCG"][i] += 0.0009
            sector_shocks["Auto"][i] -= 0.0010

    # 4. Daily OHLCV bars for all 20 equities + NIFTY50 benchmark
    price_frames = []
    bm_close = 14000.0 * np.cumprod(1.0 + mkt_ret)
    bm_open = bm_close / (1.0 + rng.normal(0, 0.003, n_days))
    bm_spread = np.abs(rng.normal(0.0055, 0.0025, n_days))
    price_frames.append(
        pd.DataFrame(
            {
                "trade_date": date_strs,
                "ticker": BENCHMARK_TICKER,
                "open_price": np.round(bm_open, 2),
                "high_price": np.round(np.maximum(bm_open, bm_close) * (1.0 + bm_spread), 2),
                "low_price": np.round(np.minimum(bm_open, bm_close) * (1.0 - bm_spread), 2),
                "close_price": np.round(bm_close, 2),
                "volume": np.round(rng.uniform(1.8e8, 4.2e8, n_days)).astype(int),
            }
        )
    )

    # Save returns matrix for realistic fundamentals & PEAD linkage
    equity_returns: dict[str, np.ndarray] = {}
    equity_close: dict[str, np.ndarray] = {}

    for ticker, _, sector, mcap, beta, target_mu in UNIVERSE_META:
        # Idiosyncratic vol scaled inversely with market cap
        idio_vol = float(np.clip(0.0125 - 0.00025 * mcap + rng.normal(0, 0.0012), 0.0068, 0.0155))
        daily_alpha = (target_mu - 0.125) / 252.0
        # Realistic medium-term trend persistence in idiosyncratic alpha (AR-1 slow drift)
        idio = rng.normal(0, idio_vol, n_days)
        latent_drift = np.zeros(n_days)
        for t in range(1, n_days):
            latent_drift[t] = 0.965 * latent_drift[t - 1] + rng.normal(0, 0.00028)
        ret = beta * mkt_ret + 0.50 * sector_shocks[sector] + daily_alpha + latent_drift + idio
        # Regime-sensitive downside beta expansion in crises
        ret = np.where((regimes == "Bear / High-Vol Crisis") & (beta > 1.0), ret - 0.0003 * (beta - 1.0), ret)
        ret = np.clip(ret, -0.14, 0.14)

        start_px = float(rng.uniform(280, 3800))
        close = start_px * np.cumprod(1.0 + ret)
        open_px = close / (1.0 + rng.normal(0, 0.0045, n_days))
        spread = np.abs(rng.normal(0.0085, 0.0042, n_days))
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * (1.0 - spread)

        base_vol = (mcap * 1e7) / start_px * 0.032
        vol_arr = np.round(base_vol * rng.lognormal(0, 0.42, n_days) * (1.0 + 18.0 * np.abs(ret))).astype(int)
        # Inject occasional institutional volume spike anomalies (0.6% of days)
        spike_mask = rng.random(n_days) < 0.006
        vol_arr[spike_mask] = (vol_arr[spike_mask] * rng.uniform(3.8, 6.5, spike_mask.sum())).astype(int)

        equity_returns[ticker] = ret
        equity_close[ticker] = close

        price_frames.append(
            pd.DataFrame(
                {
                    "trade_date": date_strs,
                    "ticker": ticker,
                    "open_price": np.round(open_px, 2),
                    "high_price": np.round(high, 2),
                    "low_price": np.round(low, 2),
                    "close_price": np.round(close, 2),
                    "volume": np.maximum(vol_arr, 1000),
                }
            )
        )

    prices_df = pd.concat(price_frames, ignore_index=True)

    # 5. Quarterly fundamentals (2021Q1 – 2026Q4)
    sector_fund = {
        "IT": (29.0, 24.0, 28.0, 9.2, 0.12, 3.8, 12.5, 2.1),
        "Banking": (16.5, 31.0, 15.5, 2.8, 1.85, 1.5, 16.0, 1.4),
        "FMCG": (52.0, 23.0, 34.0, 18.5, 0.08, 2.9, 9.5, 2.4),
        "Pharma": (27.5, 21.5, 17.5, 4.9, 0.24, 3.1, 14.0, 0.8),
        "Energy": (13.5, 16.5, 14.0, 2.1, 0.65, 5.4, 11.5, 3.1),
        "Auto": (22.0, 13.5, 19.0, 5.2, 0.48, 3.2, 18.0, 1.1),
        "Infra": (25.5, 12.8, 16.0, 4.4, 0.72, 2.8, 15.0, 1.2),
    }
    quarters = pd.period_range("2021Q1", "2026Q4", freq="Q").astype(str).tolist()
    fund_rows = []
    earn_rows = []

    for ticker, _, sector, mcap, _, target_mu in UNIVERSE_META:
        pe0, margin0, roe0, pb0, de0, fcf0, epsg0, div0 = sector_fund[sector]
        base_rev = mcap * 100000.0 * rng.uniform(0.06, 0.13) / 4.0  # quarterly cr proxy
        base_eps = rng.uniform(8.0, 45.0)
        for q_idx, q in enumerate(quarters):
            rev = base_rev * ((1.0 + epsg0 / 400.0) ** q_idx) * rng.uniform(0.95, 1.06)
            margin = max(6.0, margin0 + rng.normal(0, 1.8))
            roe = max(5.0, roe0 + (target_mu - 0.14) * 45 + rng.normal(0, 1.9))
            pe = max(7.0, pe0 * rng.uniform(0.82, 1.22))
            pb = max(0.8, pb0 * rng.uniform(0.84, 1.18))
            de = max(0.0, de0 * rng.uniform(0.80, 1.22))
            fcf = fcf0 + rng.normal(0, 0.9)
            epsg = epsg0 + rng.normal(0, 6.5)
            div_y = max(0.1, div0 + rng.normal(0, 0.35))
            fund_rows.append(
                {
                    "quarter": q,
                    "ticker": ticker,
                    "revenue_cr": round(float(rev), 2),
                    "ebitda_margin_pct": round(float(margin), 2),
                    "roe_pct": round(float(roe), 2),
                    "pe_ratio": round(float(pe), 2),
                    "pb_ratio": round(float(pb), 2),
                    "debt_to_equity": round(float(de), 2),
                    "fcf_yield_pct": round(float(fcf), 2),
                    "eps_growth_yoy_pct": round(float(epsg), 2),
                    "dividend_yield_pct": round(float(div_y), 2),
                }
            )

            # Earnings event near end of quarter + 15 days
            q_end = pd.Period(q, freq="Q").end_time
            if q_end <= pd.Timestamp(END_DATE) - pd.Timedelta(days=10):
                ev_idx = int(np.searchsorted(dates, q_end))
                ev_idx = min(ev_idx, n_days - 7)
                eps_est = base_eps * ((1.0 + epsg0 / 400.0) ** q_idx)
                surprise_pct = float(rng.normal(1.2, 6.2))
                eps_act = eps_est * (1.0 + surprise_pct / 100.0)
                # Realistic PEAD: strong beats drift positively, misses drift negatively
                post_5d = float(np.clip(0.32 * surprise_pct + rng.normal(0.0, 2.4), -14.0, 14.0))
                earn_rows.append(
                    {
                        "event_date": date_strs[ev_idx],
                        "ticker": ticker,
                        "quarter": q,
                        "eps_actual": round(float(eps_act), 2),
                        "eps_estimate": round(float(eps_est), 2),
                        "surprise_pct": round(surprise_pct, 2),
                        "post_5d_return_pct": round(post_5d, 2),
                    }
                )

    fundamentals = pd.DataFrame(fund_rows)
    earnings = pd.DataFrame(earn_rows)

    # 6. Inject realistic raw data feed defects for ETL remediation
    p_raw = prices_df.copy()
    f_raw = fundamentals.copy()

    # Duplicate market bars
    p_raw = pd.concat([p_raw, p_raw.sample(85, random_state=RANDOM_SEED)], ignore_index=True)
    # Missing closes (simulated holiday/feed drop) & negative volumes
    bad_p = rng.choice(len(p_raw), size=90, replace=False)
    p_raw.loc[bad_p[:50], "close_price"] = np.nan
    p_raw.loc[bad_p[50:], "volume"] = -999
    # Missing fundamental ratios
    bad_f = rng.choice(len(f_raw), size=28, replace=False)
    f_raw.loc[bad_f[:14], "pe_ratio"] = np.nan
    f_raw.loc[bad_f[14:], "roe_pct"] = np.nan

    datasets = {
        "securities": securities,
        "daily_prices": p_raw,
        "quarterly_fundamentals": f_raw,
        "macro_indicators": macro,
        "earnings_events": earnings,
    }
    counts = {}
    for name, df in datasets.items():
        df.to_csv(RAW_DIR / f"{name}.csv", index=False)
        counts[name] = len(df)
    return counts


if __name__ == "__main__":
    print(generate_raw_market_data())
