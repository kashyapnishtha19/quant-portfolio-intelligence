"""Render 4 advanced desk charts: Stat-Arb Pairs, Options IV Smile, Multi-Leg Payoffs & Yield Curve."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, PALETTE, ensure_directories
from src.yield_curve_engine import nelson_siegel


def plot_stat_arb_pairs(sa_res: dict[str, Any], out_path: Path) -> None:
    eq = sa_res["equity"].copy()
    z = sa_res["best_zscore"].copy()
    eq["trade_date"] = pd.to_datetime(eq["trade_date"])
    z["trade_date"] = pd.to_datetime(z["trade_date"])
    s = sa_res["summary"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ax1.plot(eq["trade_date"], eq["top5_stat_arb_book"], color=PALETTE["success"], linewidth=2.2, label=f"Top-5 Pairs Book (CAGR={s['stat_arb_book_cagr_pct']}%, SR={s['stat_arb_book_sharpe']})")
    ax1.plot(eq["trade_date"], eq["top_pair_equity"], color=PALETTE["secondary"], linewidth=1.6, linestyle="--", label=f"Top Pair: {s['best_pair']}")
    ax1.axhline(100, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax1.set_ylabel("Growth of ₹100 (L/S Net)")
    ax1.set_title("Statistical Arbitrage — Engle-Granger Cointegrated Pairs Backtest (10 bps/leg)", pad=12, color=PALETTE["primary"])
    ax1.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(z["trade_date"], z["z_score"], color=PALETTE["primary"], linewidth=1.1, label=f"{s['best_pair']} Spread Z-Score (t={s['best_pair_adf_t']}, HL={s['best_pair_half_life_days']}d)")
    ax2.axhline(2.0, color=PALETTE["danger"], linestyle="--", linewidth=1.2, label="Entry Short (+2σ)")
    ax2.axhline(-2.0, color=PALETTE["success"], linestyle="--", linewidth=1.2, label="Entry Long (-2σ)")
    ax2.axhline(0.0, color="#64748B", linewidth=0.9)
    ax2.fill_between(z["trade_date"], 2.0, z["z_score"], where=(z["z_score"] >= 2.0), color="#FCA5A5", alpha=0.5)
    ax2.fill_between(z["trade_date"], -2.0, z["z_score"], where=(z["z_score"] <= -2.0), color="#6EE7B7", alpha=0.5)
    ax2.set_ylabel("Spread Z-Score")
    ax2.set_ylim(-4.5, 4.5)
    ax2.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax2.legend(loc="upper left", ncol=3, fontsize=7.8, frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=155)
    plt.close(fig)


def plot_options_iv_smile(opt_lab: dict[str, Any], out_path: Path) -> None:
    surf = opt_lab["surface"]
    ch30 = opt_lab["chain_30d"]
    meta = opt_lab["meta"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    colors = {14: "#EF4444", 30: "#0B1F3A", 60: "#1E6091", 120: "#10B981"}
    for td, grp in surf.groupby("tenor_days"):
        ax1.plot(grp["moneyness"] * 100, grp["implied_vol_pct"], marker="o", markersize=4.5, linewidth=2.1, color=colors[td], label=f"{td}D Expiry")
    ax1.axvline(100, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Moneyness (Strike / Spot %)")
    ax1.set_ylabel("Implied Volatility (%)")
    ax1.set_title(f"Newton-Raphson Volatility Smile & Term Structure (Spot={meta['spot_price']:.0f})")
    ax1.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(ch30["strike"], ch30["call_delta"], marker="o", linewidth=2.1, color=PALETTE["success"], label="Call Delta (Δ)")
    ax2.plot(ch30["strike"], ch30["put_delta"], marker="s", linewidth=2.1, color=PALETTE["danger"], label="Put Delta (Δ)")
    ax2_t = ax2.twinx()
    ax2_t.bar(ch30["strike"], ch30["gamma_x1e4"], width=meta["spot_price"] * 0.015, color="#F59E0B", alpha=0.35, label="Gamma (×1e4)")
    ax2.axhline(0, color="#64748B", linewidth=0.8)
    ax2.set_xlabel("Strike Price")
    ax2.set_ylabel("Option Delta")
    ax2_t.set_ylabel("Gamma (×1e4)", color="#B45309")
    ax2.set_title("30-Day Option Greeks Profile (Delta & Gamma Peak)")
    ax2.spines["top"].set_visible(False)
    ax2_t.spines["top"].set_visible(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle("Derivatives Desk — Implied Volatility Surface & Analytical Greeks", fontsize=13.5, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def plot_options_payoffs(opt_lab: dict[str, Any], out_path: Path) -> None:
    pf = opt_lab["payoffs"]
    spot = opt_lab["meta"]["spot_price"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.2), sharex=True)
    specs = [
        ("long_straddle", "Long Straddle (ATM Vol Buy)", PALETTE["primary"]),
        ("iron_condor", "Short Iron Condor (Theta Credit)", PALETTE["success"]),
        ("bull_call_spread", "Bull Call Spread (Defined Upside)", PALETTE["secondary"]),
        ("protective_collar", "Protective Collar (Equity Hedge)", PALETTE["purple"]),
    ]
    for ax, (col, title, col_hex) in zip(axes.flat, specs):
        y = pf[col]
        ax.plot(pf["expiry_spot"], y, color=col_hex, linewidth=2.2)
        ax.fill_between(pf["expiry_spot"], 0, y, where=(y >= 0), color="#6EE7B7", alpha=0.35)
        ax.fill_between(pf["expiry_spot"], 0, y, where=(y < 0), color="#FCA5A5", alpha=0.35)
        ax.axhline(0, color="#334155", linewidth=0.9)
        ax.axvline(spot, color="#64748B", linestyle="--", linewidth=0.9)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("P&L at Expiry (pts)")
        ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1, 0].set_xlabel("NIFTY50 Level at Expiry")
    axes[1, 1].set_xlabel("NIFTY50 Level at Expiry")
    fig.suptitle("Multi-Leg Institutional Options Strategy Payoff Diagrams (30D Expiry)", fontsize=13.5, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def plot_yield_curve(yc_res: dict[str, Any], out_path: Path) -> None:
    df = yc_res["curve"]
    p = yc_res["params"]
    t_smooth = np.linspace(0.25, 30.0, 120)
    y_smooth = nelson_siegel(t_smooth, p["beta0_level"], p["beta1_slope"], p["beta2_curvature"], p["tau_decay"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax1.scatter(df["maturity_yrs"], df["observed_yield_pct"], s=65, color=PALETTE["danger"], zorder=5, label="Observed G-Sec Yields")
    ax1.plot(t_smooth, y_smooth, color=PALETTE["primary"], linewidth=2.4, label=f"Nelson-Siegel Fit (RMSE={p['fit_rmse_bps']} bps)")
    ax1.set_xlabel("Maturity (Years)")
    ax1.set_ylabel("Yield to Maturity (%)")
    ax1.set_title(f"Nelson-Siegel Yield Curve (10Y-2Y Spread = {p['spread_10y_2y_bps']:+.0f} bps)")
    ax1.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.bar(df["maturity_yrs"].astype(str), df["modified_dur"], color=PALETTE["secondary"], width=0.62, label="Modified Duration (yrs)")
    ax2_t = ax2.twinx()
    ax2_t.plot(np.arange(len(df)), df["shock_plus100bps_pct"], color=PALETTE["danger"], marker="o", linewidth=2.0, label="+100bps Price Shock (%)")
    ax2.set_xlabel("Tenor (Years)")
    ax2.set_ylabel("Modified Duration (Years)", color=PALETTE["secondary"])
    ax2_t.set_ylabel("Price Impact for +100 bps (%)", color=PALETTE["danger"])
    ax2.set_title("Interest Rate Sensitivity (Duration & +100 bps Shock)")
    ax2.tick_params(axis="x", rotation=35)
    ax2.spines["top"].set_visible(False)
    ax2_t.spines["top"].set_visible(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center left", fontsize=7.9, frameon=True, facecolor="white")

    fig.suptitle("Fixed Income Desk — Term Structure Modeling & Duration Risk", fontsize=13.5, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def generate_advanced_charts(sa_res: dict[str, Any], opt_lab: dict[str, Any], yc_res: dict[str, Any]) -> list[Path]:
    ensure_directories()
    paths = [
        FIGURES_DIR / "13_stat_arb_pairs.png",
        FIGURES_DIR / "14_options_greeks_smile.png",
        FIGURES_DIR / "15_options_payoffs.png",
        FIGURES_DIR / "16_yield_curve_nelson_siegel.png",
    ]
    plot_stat_arb_pairs(sa_res, paths[0])
    plot_options_iv_smile(opt_lab, paths[1])
    plot_options_payoffs(opt_lab, paths[2])
    plot_yield_curve(yc_res, paths[3])
    return paths
