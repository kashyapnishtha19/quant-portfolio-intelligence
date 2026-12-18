"""Institutional Visualization Suite (12 PNGs) & 10-Tab Bloomberg-Style HTML Terminal."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DASHBOARD_HTML_PATH, FIGURES_DIR, PALETTE, SECTOR_COLORS, ensure_directories

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _inr_short(val: float) -> str:
    av = abs(val)
    sign = "-" if val < 0 else ""
    if av >= 1e7:
        return f"{sign}₹{av / 1e7:.2f}Cr"
    if av >= 1e5:
        return f"{sign}₹{av / 1e5:.1f}L"
    return f"{sign}₹{av:,.0f}"


def _fig_01_equity_curves(bt_res: dict[str, Any], out: Path) -> None:
    eq = bt_res["equity_curves"]
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    styles = [
        ("WF Max Sharpe", "#0B1F3A", "-", 2.3),
        ("WF Risk Parity", "#10B981", "-", 2.2),
        ("WF Min Variance", "#06B6D4", "--", 1.9),
        ("Momentum Top-8", "#F59E0B", "-", 1.8),
        ("Equal Weight", "#7C3AED", ":", 1.7),
        ("NIFTY50 Benchmark", "#94A3B8", "--", 2.0),
    ]
    for col, color, ls, lw in styles:
        if col in eq.columns:
            ax.plot(eq.index, eq[col], color=color, linestyle=ls, linewidth=lw, label=f"{col} ({eq[col].iloc[-1]:.1f})")
    ax.set_ylabel("Growth of ₹100 (Net of 15 bps Tx Costs)")
    ax.set_title("Walk-Forward Out-of-Sample Equity Curves (Monthly Rebalanced, 2022–2026)", pad=12, color=PALETTE["primary"])
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=8.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out, dpi=155)
    plt.close(fig)


def _fig_02_efficient_frontier(opt_res: dict[str, Any], out: Path) -> None:
    fr = opt_res["frontier_df"]
    ap = opt_res["asset_pts"]
    sm = opt_res["summary_df"].set_index("portfolio")

    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    # Individual equities colored by sector
    for sec, grp in ap.groupby("sector"):
        ax.scatter(grp["ann_vol_pct"], grp["ann_return_pct"], s=65, alpha=0.75, color=SECTOR_COLORS.get(sec, "#64748B"), edgecolors="#0F172A", linewidths=0.5, label=sec)
        for row in grp.itertuples(index=False):
            ax.annotate(row.ticker, (row.ann_vol_pct, row.ann_return_pct), xytext=(4, 2), textcoords="offset points", fontsize=6.5, color="#334155")

    ax.plot(fr["ann_vol_pct"], fr["ann_return_pct"], color=PALETTE["primary"], linewidth=2.6, label="Efficient Frontier (LW Covariance)")

    markers = [
        ("Max Sharpe (Tangency)", "*", 230, "#F59E0B"),
        ("Black-Litterman", "D", 105, "#10B981"),
        ("Risk Parity (ERC)", "s", 95, "#7C3AED"),
        ("Minimum Variance", "^", 110, "#06B6D4"),
    ]
    for name, mk, sz, col in markers:
        if name in sm.index:
            r = sm.loc[name]
            ax.scatter(r["expected_vol_pct"], r["expected_return_pct"], marker=mk, s=sz, color=col, edgecolors="#0B1F3A", linewidths=0.9, zorder=6, label=f"{name} (SR={r['sharpe_ratio']:.2f})")

    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Expected Annualized Return (%)")
    ax.set_title("Efficient Frontier, Black-Litterman & Risk Parity Portfolios (Ledoit-Wolf Shrinkage)", pad=12, color=PALETTE["primary"])
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=7.8, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out, dpi=155, bbox_inches="tight")
    plt.close(fig)


def _fig_03_regime_timeline(reg_res: dict[str, Any], out: Path) -> None:
    df = reg_res["timeline"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    color_map = {
        "Bull / Low-Vol": "#D1FAE5",
        "Sideways / Transition": "#FEF3C7",
        "Bear / High-Vol Crisis": "#FEE2E2",
    }
    ax1.plot(df["trade_date"], df["close_price"], color=PALETTE["primary"], linewidth=1.7, label="NIFTY50 Index")
    for reg, col in color_map.items():
        mask = df["detected_regime"] == reg
        ax1.fill_between(df["trade_date"], df["close_price"].min() * 0.94, df["close_price"].max() * 1.04, where=mask, color=col, alpha=0.65, label=reg)
    ax1.set_ylim(df["close_price"].min() * 0.95, df["close_price"].max() * 1.05)
    ax1.set_ylabel("Index Level")
    ax1.set_title("Unsupervised 3-State Gaussian EM Market Regime Detection (2021–2026)", pad=12, color=PALETTE["primary"])
    ax1.legend(loc="upper left", ncol=4, fontsize=8.3, frameon=True, facecolor="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(df["trade_date"], df["india_vix"], color=PALETTE["danger"], linewidth=1.3, label="India VIX")
    ax2.plot(df["trade_date"], df["roll_vol_21d"] * 100, color=PALETTE["secondary"], linewidth=1.3, linestyle="--", label="21d Realized Vol (%)")
    ax2.set_ylabel("Volatility (%)")
    ax2.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out, dpi=155)
    plt.close(fig)


def _fig_04_drawdowns(bt_res: dict[str, Any], out: Path) -> None:
    dd = bt_res["drawdowns"]
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    ax.fill_between(dd.index, dd["NIFTY50 Benchmark"], 0, color="#FCA5A5", alpha=0.45, label=f"NIFTY50 (MaxDD={dd['NIFTY50 Benchmark'].min():.1f}%)")
    ax.plot(dd.index, dd["WF Risk Parity"], color="#10B981", linewidth=1.8, label=f"WF Risk Parity (MaxDD={dd['WF Risk Parity'].min():.1f}%)")
    ax.plot(dd.index, dd["WF Max Sharpe"], color="#0B1F3A", linewidth=1.6, linestyle="--", label=f"WF Max Sharpe (MaxDD={dd['WF Max Sharpe'].min():.1f}%)")
    ax.set_ylabel("Drawdown from Peak (%)")
    ax.set_title("Underwater Drawdown Comparison (Out-of-Sample)", pad=12, color=PALETTE["primary"])
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out, dpi=155)
    plt.close(fig)


def _fig_05_correlation_heatmap(corr_df: pd.DataFrame, out: Path) -> None:
    mat = corr_df.to_numpy(dtype=float)
    labels = corr_df.columns.tolist()
    fig, ax = plt.subplots(figsize=(10.2, 8.4))
    im = ax.imshow(mat, cmap=plt.cm.RdYlBu_r, vmin=-0.1, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.8, fontweight="bold")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.8, fontweight="bold")
    ax.set_title("20-Equity Multi-Sector Return Correlation Matrix (2021–2026)", pad=14, color=PALETTE["primary"])
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            if abs(v) >= 0.45 or r == c:
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.0, color="white" if v >= 0.72 else "#0F172A")
    fig.colorbar(im, ax=ax, shrink=0.82, label="Pearson Correlation")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _fig_06_monte_carlo(mc_res: dict[str, Any], out: Path) -> None:
    fan = mc_res["fan_df"]
    term = mc_res["terminal"] / 1e5
    ms = mc_res["summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.55, 1]})

    y = fan["year"]
    ax1.fill_between(y, fan["p05"] / 1e5, fan["p95"] / 1e5, color="#BFDBFE", alpha=0.55, label="P5–P95 (90% CI)")
    ax1.fill_between(y, fan["p25"] / 1e5, fan["p75"] / 1e5, color="#60A5FA", alpha=0.65, label="P25–P75 (IQR)")
    ax1.plot(y, fan["p50"] / 1e5, color=PALETTE["primary"], linewidth=2.6, label=f"Median: ₹{ms['terminal_median']/1e5:.1f}L")
    ax1.axhline(ms["initial_capital"] / 1e5, color=PALETTE["danger"], linestyle="--", linewidth=1.2, label="Initial Capital (₹10L)")
    ax1.set_xlabel("Horizon (Years)")
    ax1.set_ylabel("Portfolio Value (₹ Lakhs)")
    ax1.set_title(f"10,000-Path Correlated GBM Fan Chart (Cholesky)")
    ax1.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

    ax2.hist(np.clip(term, 0, np.percentile(term, 99)), bins=42, color=PALETTE["secondary"], alpha=0.82, edgecolor="white")
    ax2.axvline(ms["terminal_median"] / 1e5, color=PALETTE["primary"], linewidth=2.2, label=f"Median ₹{ms['terminal_median']/1e5:.1f}L")
    ax2.axvline(ms["terminal_p05"] / 1e5, color=PALETTE["danger"], linestyle="--", linewidth=1.8, label=f"P5 VaR ₹{ms['terminal_p05']/1e5:.1f}L")
    ax2.set_xlabel("Terminal Wealth (₹ Lakhs)")
    ax2.set_ylabel("Simulated Paths")
    ax2.set_title(f"5Y Distribution (P(2x)={ms['prob_double_pct']}%, P(Loss)={ms['prob_loss_pct']}%)")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Black-Litterman Monte Carlo Wealth Simulation (10,000 Paths, 5 Years)", fontsize=13.5, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=155, bbox_inches="tight")
    plt.close(fig)


def _fig_07_factor_attribution(risk_res: dict[str, Any], out: Path) -> None:
    fa = risk_res["factor_attribution"]
    sub = fa[fa["factor"] != "Alpha (Ann. %)"].copy()
    alpha_row = fa[fa["factor"] == "Alpha (Ann. %)"].iloc[0]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    cols = [PALETTE["success"] if s else "#94A3B8" for s in sub["significant_5pct"]]
    bars = ax.barh(sub["factor"], sub["exposure"], color=cols, height=0.55)
    ax.axvline(0, color="#334155", linewidth=1.0)
    for b, exp, ts in zip(bars, sub["exposure"], sub["t_stat"]):
        xpos = exp + (0.025 if exp >= 0 else -0.025)
        ha = "left" if exp >= 0 else "right"
        ax.text(xpos, b.get_y() + b.get_height() / 2, f"{exp:+.3f} (t={ts:+.1f})", va="center", ha=ha, fontsize=9, fontweight="bold")
    ax.set_title(
        f"Multi-Factor OLS Attribution — Black-Litterman Portfolio\n"
        f"(Ann. Alpha = {alpha_row['exposure']:+.2f}%, t={alpha_row['t_stat']:+.2f}, R² = {alpha_row['model_r2']:.3f})",
        pad=12,
        color=PALETTE["primary"],
    )
    ax.set_xlabel("Factor Exposure (Beta)   [Green = Significant at p < 0.05]")
    ax.set_xlim(min(sub["exposure"].min() - 0.35, -0.4), max(sub["exposure"].max() + 0.38, 1.2))
    ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=155)
    plt.close(fig)


def _fig_08_var_and_risk_contrib(risk_res: dict[str, Any], out: Path) -> None:
    r = risk_res["bl_daily_returns"].to_numpy() * 100.0
    m = risk_res["bl_metrics"]
    cv = risk_res["component_var"].head(12).sort_values("risk_share_pct")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    ax1.hist(r, bins=55, color=PALETTE["secondary"], alpha=0.75, edgecolor="white")
    ax1.axvline(-m["var_95_hist_pct"], color=PALETTE["accent"], linewidth=2.2, linestyle="--", label=f"VaR 95% (-{m['var_95_hist_pct']:.2f}%)")
    ax1.axvline(-m["cvar_95_pct"], color=PALETTE["danger"], linewidth=2.2, label=f"CVaR 95% (-{m['cvar_95_pct']:.2f}%)")
    ax1.axvline(-m["var_99_hist_pct"], color="#7F1D1D", linewidth=1.6, linestyle=":", label=f"VaR 99% (-{m['var_99_hist_pct']:.2f}%)")
    ax1.set_xlabel("Daily Portfolio Return (%)")
    ax1.set_ylabel("Trading Days")
    ax1.set_title(f"Return Tail Risk (Skew={m['skewness']:.2f}, Ex.Kurt={m['excess_kurtosis']:.2f})")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.barh(cv["ticker"], cv["risk_share_pct"], color=PALETTE["primary"], height=0.62)
    for idx_y, (rs, wt) in enumerate(zip(cv["risk_share_pct"], cv["weight_pct"])):
        ax2.text(rs + 0.25, idx_y, f"{rs:.1f}% (wt {wt:.1f}%)", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_xlim(0, cv["risk_share_pct"].max() * 1.40)
    ax2.set_xlabel("Euler Component VaR Contribution (%)")
    ax2.set_title("Top 12 Assets by Exact Risk Contribution")
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Institutional Tail-Risk & Euler Component VaR Decomposition", fontsize=13.5, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=155, bbox_inches="tight")
    plt.close(fig)


def _fig_09_strategy_weights(opt_res: dict[str, Any], sec_meta: pd.DataFrame, out: Path) -> None:
    wdf = opt_res["weights_df"].merge(sec_meta[["ticker", "sector"]], on="ticker")
    strats = ["Max Sharpe (Tangency)", "Black-Litterman", "Risk Parity (ERC)", "Minimum Variance", "Min CVaR (95%)"]
    sec_w = wdf.groupby("sector")[strats].sum() * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    bottom = np.zeros(len(strats))
    x = np.arange(len(strats))
    for sec in sec_w.index:
        vals = sec_w.loc[sec].to_numpy()
        ax.bar(x, vals, bottom=bottom, width=0.58, label=sec, color=SECTOR_COLORS.get(sec, "#64748B"), edgecolor="white", linewidth=0.6)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(strats, fontweight="bold", fontsize=8.8)
    ax.set_ylabel("Sector Weight (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Sector Allocation Comparison Across 5 Quantitative Optimizers", pad=12, color=PALETTE["primary"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=7, frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=155, bbox_inches="tight")
    plt.close(fig)


def _fig_10_ml_alpha(ml_res: dict[str, Any], out: Path) -> None:
    folds = ml_res["folds"]
    imp = ml_res["importance"].head(10).sort_values("logistic_weight")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    piv = folds.pivot(index="fold", columns="model", values="rank_ic")
    piv.plot(kind="bar", ax=ax1, width=0.72, color=["#10B981", "#1E6091", "#F59E0B"])
    ax1.axhline(0, color="#334155", linewidth=0.9)
    ax1.set_ylabel("Spearman Rank IC (Out-of-Sample)")
    ax1.set_xlabel("")
    ax1.set_title("Walk-Forward Information Coefficient (5 Folds)")
    ax1.tick_params(axis="x", rotation=0)
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.legend(fontsize=8.0, frameon=True, facecolor="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    cols = [PALETTE["success"] if v > 0 else PALETTE["danger"] for v in imp["logistic_weight"]]
    ax2.barh(imp["feature"], imp["logistic_weight"], color=cols, height=0.6)
    ax2.axvline(0, color="#334155", linewidth=0.9)
    ax2.set_xlabel("Standardized Log-Odds Weight")
    ax2.set_title("Top Alpha Signals (Latest Expanding Fold)")
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Cross-Sectional ML Alpha Lab (Next-21d Outperformance)", fontsize=13.5, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=155, bbox_inches="tight")
    plt.close(fig)


def _fig_11_stress_tests(stress_df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    x = np.arange(len(stress_df))
    w = 0.35
    b1 = ax.bar(x - w / 2, stress_df["portfolio_impact_pct"], width=w, color=PALETTE["primary"], label="Black-Litterman Portfolio")
    b2 = ax.bar(x + w / 2, stress_df["benchmark_impact_pct"], width=w, color="#94A3B8", label="Equal-Sector Benchmark")
    ax.axhline(0, color="#334155", linewidth=1.0)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.55 if v >= 0 else -0.55
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.1f}%", ha="center", va=va, fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stress_df["scenario"], rotation=12, ha="right", fontweight="bold", fontsize=8.8)
    ax.set_ylabel("Shock Impact (%)")
    ax.set_ylim(min(stress_df[["portfolio_impact_pct", "benchmark_impact_pct"]].min().min(), -25) - 4.5, max(stress_df["portfolio_impact_pct"].max(), 3) + 4.5)
    ax.set_title("Historical Macro Crisis Stress Test Impact (Portfolio vs. Benchmark)", pad=12, color=PALETTE["primary"])
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.legend(frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=155)
    plt.close(fig)


def _fig_12_qvm_quadrant(screener: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for sec, grp in screener.groupby("sector"):
        ax.scatter(
            grp["value_score"],
            grp["quality_score"],
            s=grp["mcap_lakh_cr"] * 22 + 55,
            color=SECTOR_COLORS.get(sec, "#64748B"),
            alpha=0.80,
            edgecolors="#0F172A",
            linewidths=0.7,
            label=sec,
        )
        for row in grp.itertuples(index=False):
            ax.annotate(row.ticker, (row.value_score, row.quality_score), xytext=(5, 3), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#1E293B")
    ax.axhline(0, color="#64748B", linestyle="--", linewidth=0.9)
    ax.axvline(0, color="#64748B", linestyle="--", linewidth=0.9)
    ax.text(0.98, 0.96, "Value + Quality\n(Compounders)", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, fontweight="bold", color="#047857", bbox={"facecolor": "#ECFDF5", "edgecolor": "#A7F3D0", "boxstyle": "round,pad=0.35"})
    ax.set_xlabel("Value Factor Z-Score (Cheaper P/E, P/B, Higher FCF Yield →)")
    ax.set_ylabel("Quality Factor Z-Score (Higher ROE, EPS Growth, Lower D/E →)")
    ax.set_title("Fundamental Equity Quadrant — Value vs. Quality (Bubble Size = Market Cap)", pad=12, color=PALETTE["primary"])
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax.legend(loc="lower left", ncol=2, fontsize=8.2, frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=155)
    plt.close(fig)


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _df_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    sub = df.head(max_rows)
    th = "".join(f"<th>{html.escape(str(c).replace('_', ' ').title())}</th>" for c in sub.columns)
    trs = []
    for row in sub.itertuples(index=False):
        tds = "".join(f"<td>{html.escape(str(v))}</td>" for v in row)
        trs.append(f"<tr>{tds}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"


def _build_html_terminal(
    sql_res: dict[str, pd.DataFrame],
    factor_res: dict[str, Any],
    reg_res: dict[str, Any],
    opt_res: dict[str, Any],
    risk_res: dict[str, Any],
    bt_res: dict[str, Any],
    mc_res: dict[str, Any],
    ml_res: dict[str, Any],
    anom_res: dict[str, Any],
    etl_report: dict[str, Any],
) -> Path:
    names = [
        "01_equity_curves", "02_efficient_frontier", "03_regime_timeline", "04_drawdowns",
        "05_correlation_heatmap", "06_monte_carlo_fan", "07_factor_attribution", "08_var_risk_contrib",
        "09_strategy_weights", "10_ml_alpha_lab", "11_macro_stress_tests", "12_qvm_quadrant",
    ]
    imgs = {n: _img_b64(FIGURES_DIR / f"{n}.png") for n in names}

    lb_top = bt_res["leaderboard"].iloc[0]
    bm_row = bt_res["leaderboard"][bt_res["leaderboard"]["strategy"] == "NIFTY50 Benchmark"].iloc[0]
    blm = risk_res["bl_metrics"]
    mcs = mc_res["summary"]
    ml_top = ml_res["summary"].iloc[0]
    ans = anom_res["summary"]

    # Export data for interactive JS Screener & SIP Simulator
    screener_json = json.dumps(factor_res["screener"].to_dict(orient="records"))
    opt_stats_json = json.dumps(opt_res["summary_df"].set_index("portfolio").to_dict(orient="index"))
    opt_weights_json = json.dumps(opt_res["weights_df"].to_dict(orient="records"))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quantitative Equity &amp; Portfolio Intelligence Terminal</title>
<style>
  :root {{
    --bg: #0B1220; --surface: #111A2E; --card: #16223A; --border: #243454;
    --text: #E2E8F0; --muted: #94A3B8; --accent: #F59E0B; --green: #10B981;
    --cyan: #38BDF8; --red: #EF4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ background: linear-gradient(125deg, #070C17 0%, #102444 65%, #12314A 100%); padding: 24px 32px 18px; border-bottom: 1px solid var(--border); }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; letter-spacing: 0.2px; color: #F8FAFC; }}
  header .sub {{ color: var(--cyan); font-size: 13px; font-weight: 500; }}
  .tabs {{ display: flex; gap: 2px; padding: 0 22px; background: var(--surface); border-bottom: 1px solid var(--border); overflow-x: auto; }}
  .tab-btn {{ background: none; border: none; padding: 13px 14px; font-size: 12.8px; font-weight: 600; color: var(--muted); cursor: pointer; border-bottom: 3px solid transparent; white-space: nowrap; }}
  .tab-btn:hover {{ color: #F8FAFC; }}
  .tab-btn.active {{ color: var(--accent); border-bottom-color: var(--accent); }}
  main {{ max-width: 1380px; margin: 20px auto; padding: 0 22px 48px; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .kpi .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); font-weight: 700; }}
  .kpi .v {{ font-size: 23px; font-weight: 800; color: #F8FAFC; margin: 6px 0 3px; }}
  .kpi .d {{ font-size: 12px; color: var(--green); font-weight: 600; }}
  .kpi .d.warn {{ color: var(--red); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px; margin-bottom: 18px; }}
  .card h2 {{ margin: 0 0 12px; font-size: 15.5px; color: #F8FAFC; border-left: 3px solid var(--accent); padding-left: 10px; }}
  .chart-img {{ width: 100%; height: auto; border-radius: 6px; background: white; padding: 4px; display: block; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 920px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.4px; }}
  th {{ background: #0E172A; color: var(--cyan); text-align: left; padding: 9px 11px; border-bottom: 1px solid var(--border); white-space: nowrap; cursor: pointer; }}
  td {{ padding: 8px 11px; border-bottom: 1px solid #1E2C47; white-space: nowrap; color: #CBD5E1; }}
  tr:hover td {{ background: #1B2B48; color: #F8FAFC; }}
  input[type="text"], select {{ background: #0E172A; color: #F8FAFC; border: 1px solid var(--border); border-radius: 6px; padding: 8px 12px; font-size: 13px; }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .sim-grid {{ display: grid; grid-template-columns: 1fr 1.35fr; gap: 20px; }}
  @media (max-width: 900px) {{ .sim-grid {{ grid-template-columns: 1fr; }} }}
  .ctrl {{ margin-bottom: 14px; }}
  .ctrl label {{ display: flex; justify-content: space-between; font-size: 12.8px; font-weight: 600; color: #CBD5E1; margin-bottom: 4px; }}
  .sip-box {{ background: #0E172A; border: 1px solid var(--border); border-radius: 10px; padding: 18px; }}
  .sip-kpis {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px; }}
  .sip-stat {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px; text-align: center; }}
  .sip-stat .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; font-weight: 700; }}
  .sip-stat .val {{ font-size: 19px; font-weight: 800; color: var(--green); margin-top: 4px; }}
  .w-bar {{ display: flex; align-items: center; gap: 10px; margin: 6px 0; font-size: 12.2px; }}
  .w-track {{ flex: 1; height: 10px; background: #1E2C47; border-radius: 99px; overflow: hidden; }}
  .w-fill {{ height: 100%; background: linear-gradient(90deg, var(--cyan), var(--green)); }}
  footer {{ text-align: center; padding: 18px; color: var(--muted); font-size: 12px; border-top: 1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <h1>Quantitative Equity &amp; Portfolio Intelligence Terminal</h1>
  <div class="sub">20 Blue-Chip Equities &middot; 6 Years Daily OHLCV &middot; Ledoit-Wolf + Black-Litterman &middot; 3-State EM Regime Model &middot; Walk-Forward Backtester &middot; 10,000-Path Monte Carlo &middot; ML Alpha Lab</div>
</header>

<nav class="tabs">
  <button class="tab-btn active" onclick="showTab('overview', this)">Overview</button>
  <button class="tab-btn" onclick="showTab('screener', this)">Equity Screener</button>
  <button class="tab-btn" onclick="showTab('sip', this)">Live Wealth Simulator</button>
  <button class="tab-btn" onclick="showTab('backtest', this)">Backtest Lab</button>
  <button class="tab-btn" onclick="showTab('frontier', this)">Frontier &amp; Weights</button>
  <button class="tab-btn" onclick="showTab('regimes', this)">Market Regimes</button>
  <button class="tab-btn" onclick="showTab('risk', this)">Risk Desk &amp; Factors</button>
  <button class="tab-btn" onclick="showTab('mc', this)">Monte Carlo</button>
  <button class="tab-btn" onclick="showTab('ml', this)">ML Alpha &amp; Stress</button>
  <button class="tab-btn" onclick="showTab('audit', this)">Surveillance &amp; SQL</button>
</nav>

<main>
  <!-- 1. OVERVIEW -->
  <section id="overview" class="panel active">
    <div class="kpi-grid">
      <div class="kpi"><div class="k">Top Walk-Forward Strategy</div><div class="v" style="font-size:16px;padding-top:4px;">{html.escape(str(lb_top['strategy']))}</div><div class="d">CAGR: {lb_top['cagr_pct']}% (BM: {bm_row['cagr_pct']}%) | SR: {lb_top['sharpe_ratio']}</div></div>
      <div class="kpi"><div class="k">Black-Litterman Max DD</div><div class="v">{blm['max_drawdown_pct']}%</div><div class="d">Sortino: {blm['sortino_ratio']} | Calmar: {blm['calmar_ratio']}</div></div>
      <div class="kpi"><div class="k">1-Day 95% VaR / CVaR</div><div class="v">{blm['var_95_hist_pct']}%</div><div class="d warn">CVaR (ES): {blm['cvar_95_pct']}% | Beta: {blm['beta']}</div></div>
      <div class="kpi"><div class="k">5Y Median Wealth (₹10L)</div><div class="v">{_inr_short(mcs['terminal_median'])}</div><div class="d">P(2x): {mcs['prob_double_pct']}% | P(Loss): {mcs['prob_loss_pct']}%</div></div>
      <div class="kpi"><div class="k">Top ML Alpha Model</div><div class="v" style="font-size:15px;padding-top:5px;">{html.escape(str(ml_top['model']))}</div><div class="d">Rank IC: {ml_top['mean_rank_ic']:+.4f} | AUC: {ml_top['mean_roc_auc']:.3f}</div></div>
      <div class="kpi"><div class="k">Surveillance Alerts</div><div class="v">{ans['total_anomalies_flagged']}</div><div class="d">LW Shrinkage: {opt_res['shrinkage']:.3f}</div></div>
    </div>
    <div class="card"><h2>Walk-Forward Out-of-Sample Equity Curves (Net of 15 bps Tx Costs)</h2><img class="chart-img" src="data:image/png;base64,{imgs['01_equity_curves']}" /></div>
    <div class="card"><h2>Fundamental Value vs. Quality Quadrant</h2><img class="chart-img" src="data:image/png;base64,{imgs['12_qvm_quadrant']}" /></div>
  </section>

  <!-- 2. INTERACTIVE SCREENER -->
  <section id="screener" class="panel">
    <div class="card">
      <h2>Interactive Multi-Factor Equity Screener (Click Headers to Sort)</h2>
      <div style="display:flex;gap:12px;margin-bottom:14px;flex-wrap:wrap;">
        <input type="text" id="scr_search" placeholder="Search ticker or company..." oninput="renderScreener()" />
        <select id="scr_sector" onchange="renderScreener()">
          <option value="ALL">All Sectors</option>
          <option>IT</option><option>Banking</option><option>FMCG</option><option>Pharma</option><option>Energy</option><option>Auto</option><option>Infra</option>
        </select>
      </div>
      <div class="table-wrap"><table id="scr_table"><thead><tr>
        <th onclick="sortScreener('ticker')">Ticker</th><th onclick="sortScreener('sector')">Sector</th>
        <th onclick="sortScreener('last_close')">Close (₹)</th><th onclick="sortScreener('ann_return_pct')">Ann Ret %</th>
        <th onclick="sortScreener('ann_vol_pct')">Vol %</th><th onclick="sortScreener('sharpe')">Sharpe</th>
        <th onclick="sortScreener('beta')">Beta</th><th onclick="sortScreener('max_drawdown_pct')">MaxDD %</th>
        <th onclick="sortScreener('rsi_14')">RSI-14</th><th onclick="sortScreener('pe_ratio')">P/E</th>
        <th onclick="sortScreener('roe_pct')">ROE %</th><th onclick="sortScreener('qvm_alpha_score')">QVM Alpha</th>
      </tr></thead><tbody id="scr_body"></tbody></table></div>
    </div>
  </section>

  <!-- 3. LIVE WEALTH & SIP SIMULATOR -->
  <section id="sip" class="panel">
    <div class="card">
      <h2>Interactive Portfolio Allocation &amp; SIP Wealth Planner</h2>
      <div class="sim-grid">
        <div>
          <div class="ctrl"><label>Portfolio Strategy</label>
            <select id="sip_strat" onchange="updateSip()">
              <option value="Black-Litterman">Black-Litterman (Equilibrium + Views)</option>
              <option value="Max Sharpe (Tangency)">Max Sharpe (Tangency)</option>
              <option value="Risk Parity (ERC)">Risk Parity (Equal Risk Contribution)</option>
              <option value="Minimum Variance">Minimum Variance</option>
              <option value="Min CVaR (95%)">Min CVaR (95% Tail Hedge)</option>
            </select>
          </div>
          <div class="ctrl"><label>Initial Lump Sum <span id="lbl_lump">₹5,00,000</span></label><input id="sip_lump" type="range" min="0" max="5000000" step="50000" value="500000" oninput="updateSip()" /></div>
          <div class="ctrl"><label>Monthly SIP <span id="lbl_sip">₹25,000</span></label><input id="sip_monthly" type="range" min="5000" max="200000" step="5000" value="25000" oninput="updateSip()" /></div>
          <div class="ctrl"><label>Investment Horizon <span id="lbl_yrs">10 Years</span></label><input id="sip_yrs" type="range" min="3" max="25" value="10" oninput="updateSip()" /></div>
          <div class="ctrl"><label>Expected Inflation <span id="lbl_inf">5.5%</span></label><input id="sip_inf" type="range" min="2" max="9" step="0.5" value="5.5" oninput="updateSip()" /></div>
          <div class="sip-box" style="margin-top:16px;">
            <div style="font-size:12px;font-weight:700;color:var(--cyan);margin-bottom:8px;">TOP 8 HOLDINGS FOR SELECTED OPTIMIZER</div>
            <div id="sip_weights"></div>
          </div>
        </div>
        <div class="sip-box">
          <div class="sip-kpis">
            <div class="sip-stat"><div class="lbl">Total Invested</div><div class="val" style="color:#CBD5E1;" id="out_inv">--</div></div>
            <div class="sip-stat"><div class="lbl">Median Corpus (P50)</div><div class="val" id="out_p50">--</div></div>
            <div class="sip-stat"><div class="lbl">Inflation-Adjusted Real</div><div class="val" style="color:var(--cyan);" id="out_real">--</div></div>
          </div>
          <div class="sip-kpis">
            <div class="sip-stat"><div class="lbl">Downside (P10)</div><div class="val" style="color:var(--red);" id="out_p10">--</div></div>
            <div class="sip-stat"><div class="lbl">Upside (P90)</div><div class="val" style="color:var(--accent);" id="out_p90">--</div></div>
            <div class="sip-stat"><div class="lbl">Exp. Return / Vol</div><div class="val" style="font-size:15px;color:#F8FAFC;" id="out_rv">--</div></div>
          </div>
          <svg id="sip_svg" viewBox="0 0 600 260" style="width:100%;height:auto;background:#09101D;border-radius:8px;border:1px solid var(--border);"></svg>
        </div>
      </div>
    </div>
  </section>

  <!-- 4. BACKTEST LAB -->
  <section id="backtest" class="panel">
    <div class="card"><h2>Strategy Performance Leaderboard (Out-of-Sample, Net of 15 bps Costs)</h2>{_df_table(bt_res['leaderboard'])}</div>
    <div class="card"><h2>Underwater Drawdown Curves</h2><img class="chart-img" src="data:image/png;base64,{imgs['04_drawdowns']}" /></div>
  </section>

  <!-- 5. FRONTIER & WEIGHTS -->
  <section id="frontier" class="panel">
    <div class="card"><h2>Efficient Frontier &amp; Optimal Portfolios</h2><img class="chart-img" src="data:image/png;base64,{imgs['02_efficient_frontier']}" /></div>
    <div class="card"><h2>Optimizer Comparison Summary</h2>{_df_table(opt_res['summary_df'])}</div>
    <div class="card"><h2>Sector Allocation Across 5 Optimizers</h2><img class="chart-img" src="data:image/png;base64,{imgs['09_strategy_weights']}" /></div>
  </section>

  <!-- 6. REGIMES -->
  <section id="regimes" class="panel">
    <div class="card"><h2>3-State Gaussian EM Market Regime Timeline</h2><img class="chart-img" src="data:image/png;base64,{imgs['03_regime_timeline']}" /></div>
    <div class="grid-2">
      <div class="card"><h2>Regime-Conditional Performance</h2>{_df_table(reg_res['summary'])}</div>
      <div class="card"><h2>Markov Regime Transition Matrix (%)</h2>{_df_table(reg_res['transition_matrix'].reset_index())}</div>
    </div>
  </section>

  <!-- 7. RISK DESK & FACTORS -->
  <section id="risk" class="panel">
    <div class="card"><h2>Tail Risk (VaR / CVaR) &amp; Exact Euler Risk Contribution</h2><img class="chart-img" src="data:image/png;base64,{imgs['08_var_risk_contrib']}" /></div>
    <div class="card"><h2>Institutional Risk Desk Table</h2>{_df_table(risk_res['risk_table'])}</div>
    <div class="grid-2">
      <div class="card"><h2>Multi-Factor OLS Attribution</h2><img class="chart-img" src="data:image/png;base64,{imgs['07_factor_attribution']}" /></div>
      <div class="card"><h2>20-Equity Correlation Matrix</h2><img class="chart-img" src="data:image/png;base64,{imgs['05_correlation_heatmap']}" /></div>
    </div>
  </section>

  <!-- 8. MONTE CARLO -->
  <section id="mc" class="panel">
    <div class="card"><h2>10,000-Path Correlated GBM Simulation (Cholesky Decomposition)</h2><img class="chart-img" src="data:image/png;base64,{imgs['06_monte_carlo_fan']}" /></div>
    <div class="card"><h2>Monte Carlo Terminal Percentiles (Starting ₹10L)</h2>{_df_table(pd.DataFrame([mcs]))}</div>
  </section>

  <!-- 9. ML ALPHA & STRESS -->
  <section id="ml" class="panel">
    <div class="card"><h2>Cross-Sectional Walk-Forward ML Alpha Lab</h2><img class="chart-img" src="data:image/png;base64,{imgs['10_ml_alpha_lab']}" /></div>
    <div class="card"><h2>ML Alpha 5-Fold Out-of-Sample Summary</h2>{_df_table(ml_res['summary'])}</div>
    <div class="card"><h2>Historical Macro Crisis Stress Tests</h2><img class="chart-img" src="data:image/png;base64,{imgs['11_macro_stress_tests']}" /></div>
  </section>

  <!-- 10. SURVEILLANCE & SQL AUDIT -->
  <section id="audit" class="panel">
    <div class="card">
      <h2>ETL Data Feed Audit &amp; Star-Schema Integrity</h2>
      <div class="grid-2">
        <ul>{''.join(f'<li><strong>{html.escape(k.replace("_", " ").title())}:</strong> {v}</li>' for k, v in etl_report['cleaning_audit'].items())}</ul>
        <ul>{''.join(f'<li><strong>{html.escape(k.replace("_", " ").title())}:</strong> {v:,}</li>' for k, v in etl_report['warehouse_integrity'].items())}</ul>
      </div>
    </div>
    <div class="card"><h2>Post-Earnings Announcement Drift (SQL PEAD Query)</h2>{_df_table(sql_res['earnings_surprise_pead'])}</div>
    <div class="card"><h2>Top Market Surveillance Anomalies (Volume Shocks &amp; Tail Outliers)</h2>{_df_table(anom_res['alerts'], max_rows=20)}</div>
  </section>
</main>

<footer>Generated automatically by <code>run_pipeline.py</code> &middot; Quantitative Equity &amp; Portfolio Intelligence Terminal</footer>

<script>
const SCREENER = {screener_json};
const OPT_STATS = {opt_stats_json};
const OPT_WEIGHTS = {opt_weights_json};
let sortKey = 'qvm_alpha_score', sortAsc = false;

function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}

function sortScreener(key) {{
  if (sortKey === key) sortAsc = !sortAsc;
  else {{ sortKey = key; sortAsc = (key === 'ticker' || key === 'sector'); }}
  renderScreener();
}}

function renderScreener() {{
  const q = document.getElementById('scr_search').value.toLowerCase();
  const sec = document.getElementById('scr_sector').value;
  let rows = SCREENER.filter(r => (sec === 'ALL' || r.sector === sec) && (r.ticker.toLowerCase().includes(q) || r.company_name.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[sortKey], vb = b[sortKey];
    if (typeof va === 'string') return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  }});
  document.getElementById('scr_body').innerHTML = rows.map(r => `<tr>
    <td><strong>${{r.ticker}}</strong></td><td>${{r.sector}}</td><td>${{r.last_close.toFixed(1)}}</td>
    <td style="color:${{r.ann_return_pct>=10?'#10B981':'#CBD5E1'}}">${{r.ann_return_pct.toFixed(1)}}%</td>
    <td>${{r.ann_vol_pct.toFixed(1)}}%</td><td>${{r.sharpe.toFixed(2)}}</td><td>${{r.beta.toFixed(2)}}</td>
    <td style="color:#F87171">${{r.max_drawdown_pct.toFixed(1)}}%</td><td>${{r.rsi_14.toFixed(1)}}</td>
    <td>${{r.pe_ratio.toFixed(1)}}</td><td>${{r.roe_pct.toFixed(1)}}%</td>
    <td style="color:${{r.qvm_alpha_score>=0?'#38BDF8':'#F87171'}};font-weight:700">${{r.qvm_alpha_score.toFixed(3)}}</td>
  </tr>`).join('');
}}

function fmtINR(v) {{
  if (v >= 1e7) return '₹' + (v / 1e7).toFixed(2) + 'Cr';
  if (v >= 1e5) return '₹' + (v / 1e5).toFixed(1) + 'L';
  return '₹' + Math.round(v).toLocaleString('en-IN');
}}

function projectPath(lump, sip, yrs, mu, sig, z) {{
  const pts = [];
  let val = lump;
  const dt = 1/12, rM = (mu - 0.5*sig*sig)*dt + z*sig*Math.sqrt(dt);
  const g = Math.exp(rM) - 1;
  pts.push(val);
  for (let m = 1; m <= yrs*12; m++) {{
    val = Math.max(0, val * (1 + g) + sip);
    if (m % 6 === 0 || m === yrs*12) pts.push(val);
  }}
  return pts;
}}

function updateSip() {{
  const strat = document.getElementById('sip_strat').value;
  const lump = +document.getElementById('sip_lump').value;
  const sip = +document.getElementById('sip_monthly').value;
  const yrs = +document.getElementById('sip_yrs').value;
  const inf = +document.getElementById('sip_inf').value / 100;

  document.getElementById('lbl_lump').textContent = fmtINR(lump);
  document.getElementById('lbl_sip').textContent = fmtINR(sip);
  document.getElementById('lbl_yrs').textContent = yrs + ' Years';
  document.getElementById('lbl_inf').textContent = (inf * 100).toFixed(1) + '%';

  const st = OPT_STATS[strat];
  const mu = st.expected_return_pct / 100, sig = st.expected_vol_pct / 100;
  const invested = lump + sip * yrs * 12;
  // Exact analytical log-normal quantile approximation scaled across horizon
  const p50Arr = [], p10Arr = [], p90Arr = [], invArr = [];
  for (let y = 0; y <= yrs; y++) {{
    const n = y * 12, t = Math.max(y, 0.001);
    const inv = lump + sip * n;
    invArr.push(inv);
    const r = mu / 12;
    const base = y === 0 ? lump : lump * Math.pow(1 + mu, y) + sip * ((Math.pow(1 + r, n) - 1) / r);
    const spread = Math.exp(1.2816 * sig * Math.sqrt(t * 0.65));
    p50Arr.push(base);
    p10Arr.push(base / spread);
    p90Arr.push(base * spread);
  }}

  const p50End = p50Arr[yrs], realEnd = p50End / Math.pow(1 + inf, yrs);
  document.getElementById('out_inv').textContent = fmtINR(invested);
  document.getElementById('out_p50').textContent = fmtINR(p50End);
  document.getElementById('out_real').textContent = fmtINR(realEnd);
  document.getElementById('out_p10').textContent = fmtINR(p10Arr[yrs]);
  document.getElementById('out_p90').textContent = fmtINR(p90Arr[yrs]);
  document.getElementById('out_rv').textContent = st.expected_return_pct + '% / ' + st.expected_vol_pct + '%';

  // Top 8 holdings bars
  const sortedW = [...OPT_WEIGHTS].sort((a,b) => b[strat] - a[strat]).slice(0, 8);
  const maxW = Math.max(sortedW[0][strat], 0.01);
  document.getElementById('sip_weights').innerHTML = sortedW.map(r => `<div class="w-bar"><span style="width:86px;font-weight:700">${{r.ticker}}</span><div class="w-track"><div class="w-fill" style="width:${{(r[strat]/maxW)*100}}%"></div></div><span style="width:46px;text-align:right">${{(r[strat]*100).toFixed(1)}}%</span></div>`).join('');

  // Render crisp inline SVG fan chart
  const W = 600, H = 260, pad = 44;
  const maxY = p90Arr[yrs] * 1.06;
  const sx = i => pad + (i / yrs) * (W - pad - 18);
  const sy = v => (H - 30) - (v / maxY) * (H - 52);
  const poly = arr => arr.map((v,i) => `${{sx(i).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(' ');
  const area = p90Arr.map((v,i) => `${{sx(i).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(' ') + ' ' + [...p10Arr].reverse().map((v,i) => `${{sx(yrs-i).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(' ');

  document.getElementById('sip_svg').innerHTML = `
    <polygon points="${{area}}" fill="#1E40AF" opacity="0.32"></polygon>
    <polyline points="${{poly(p90Arr)}}" fill="none" stroke="#F59E0B" stroke-width="1.6" stroke-dasharray="4,3"></polyline>
    <polyline points="${{poly(p50Arr)}}" fill="none" stroke="#10B981" stroke-width="2.8"></polyline>
    <polyline points="${{poly(p10Arr)}}" fill="none" stroke="#EF4444" stroke-width="1.6" stroke-dasharray="4,3"></polyline>
    <polyline points="${{poly(invArr)}}" fill="none" stroke="#94A3B8" stroke-width="1.6"></polyline>
    <text x="${{pad}}" y="20" fill="#94A3B8" font-size="11">P90 (Amber) · P50 Median (Green) · P10 (Red) · Invested (Gray)</text>
    <text x="${{pad}}" y="${{H-10}}" fill="#94A3B8" font-size="11">Year 0</text>
    <text x="${{W-58}}" y="${{H-10}}" fill="#94A3B8" font-size="11">Year ${{yrs}}</text>
    <text x="6" y="${{sy(maxY*0.92)+4}}" fill="#94A3B8" font-size="10">${{fmtINR(maxY)}}</text>
  `;
}}

renderScreener();
updateSip();
</script>
</body>
</html>
"""
    DASHBOARD_HTML_PATH.write_text(html_doc, encoding="utf-8")
    return DASHBOARD_HTML_PATH


def generate_all_visuals(
    sql_res: dict[str, pd.DataFrame],
    factor_res: dict[str, Any],
    reg_res: dict[str, Any],
    opt_res: dict[str, Any],
    risk_res: dict[str, Any],
    bt_res: dict[str, Any],
    mc_res: dict[str, Any],
    ml_res: dict[str, Any],
    anom_res: dict[str, Any],
    etl_report: dict[str, Any],
    sec_meta: pd.DataFrame,
) -> list[Path]:
    ensure_directories()
    paths = [FIGURES_DIR / f"{n}.png" for n in [
        "01_equity_curves", "02_efficient_frontier", "03_regime_timeline", "04_drawdowns",
        "05_correlation_heatmap", "06_monte_carlo_fan", "07_factor_attribution", "08_var_risk_contrib",
        "09_strategy_weights", "10_ml_alpha_lab", "11_macro_stress_tests", "12_qvm_quadrant",
    ]]
    _fig_01_equity_curves(bt_res, paths[0])
    _fig_02_efficient_frontier(opt_res, paths[1])
    _fig_03_regime_timeline(reg_res, paths[2])
    _fig_04_drawdowns(bt_res, paths[3])
    _fig_05_correlation_heatmap(opt_res["corr_df"], paths[4])
    _fig_06_monte_carlo(mc_res, paths[5])
    _fig_07_factor_attribution(risk_res, paths[6])
    _fig_08_var_and_risk_contrib(risk_res, paths[7])
    _fig_09_strategy_weights(opt_res, sec_meta, paths[8])
    _fig_10_ml_alpha(ml_res, paths[9])
    _fig_11_stress_tests(risk_res["stress_tests"], paths[10])
    _fig_12_qvm_quadrant(factor_res["screener"], paths[11])
    dash = _build_html_terminal(sql_res, factor_res, reg_res, opt_res, risk_res, bt_res, mc_res, ml_res, anom_res, etl_report)
    paths.append(dash)
    return paths
