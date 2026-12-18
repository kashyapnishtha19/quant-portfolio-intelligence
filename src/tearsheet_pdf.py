"""Automated Multi-Page Institutional PDF Fund Factsheet Generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.config import FIGURES_DIR, REPORTS_DIR, ensure_directories

PDF_PATH = REPORTS_DIR / "institutional_fund_tearsheet.pdf"


def _add_image_page(pdf: PdfPages, title: str, img_top: Path, img_bot: Path, page_num: int) -> None:
    fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
    fig.text(0.05, 0.955, title, fontsize=15, fontweight="bold", color="#0B1F3A")
    fig.text(0.95, 0.955, f"Page {page_num} of 4  |  Quant Portfolio Intelligence", fontsize=8.5, color="#64748B", ha="right")
    line = plt.Line2D([0.05, 0.95], [0.94, 0.94], transform=fig.transFigure, color="#F59E0B", linewidth=1.6)
    fig.add_artist(line)

    ax1 = fig.add_axes([0.05, 0.50, 0.90, 0.41])
    ax1.imshow(mpimg.imread(img_top))
    ax1.axis("off")

    ax2 = fig.add_axes([0.05, 0.05, 0.90, 0.41])
    ax2.imshow(mpimg.imread(img_bot))
    ax2.axis("off")

    pdf.savefig(fig)
    plt.close(fig)


def build_pdf_tearsheet(
    bt_res: dict[str, Any],
    risk_res: dict[str, Any],
    mc_res: dict[str, Any],
    sa_res: dict[str, Any],
    opt_lab: dict[str, Any],
    yc_res: dict[str, Any],
    ml_res: dict[str, Any],
) -> Path:
    ensure_directories()
    lb_top = bt_res["leaderboard"].iloc[0]
    blm = risk_res["bl_metrics"]
    mcs = mc_res["summary"]
    sas = sa_res["summary"]
    ml_top = ml_res["summary"].iloc[0]
    ycp = yc_res["params"]

    with PdfPages(PDF_PATH) as pdf:
        # PAGE 1: Executive Cover Factsheet + Headline Equity Curve
        fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
        ax_hdr = fig.add_axes([0.0, 0.80, 1.0, 0.20])
        ax_hdr.set_facecolor("#0B1F3A")
        ax_hdr.set_xticks([])
        ax_hdr.set_yticks([])
        for sp in ax_hdr.spines.values():
            sp.set_visible(False)
        ax_hdr.text(0.05, 0.62, "QUANTITATIVE EQUITY & MULTI-ASSET TERMINAL", fontsize=21, fontweight="bold", color="white", transform=ax_hdr.transAxes)
        ax_hdr.text(0.05, 0.34, "Institutional Research Factsheet  ·  Equities · Stat-Arb · Derivatives · Fixed Income · ML Alpha", fontsize=11.5, color="#38BDF8", transform=ax_hdr.transAxes)
        ax_hdr.text(0.05, 0.12, "Universe: 20 Blue-Chip Equities + NIFTY50  |  Window: 2021–2026  |  Tx Costs: 15 bps", fontsize=9.2, color="#CBD5E1", transform=ax_hdr.transAxes)

        # KPI Strip (6 cards)
        kpis = [
            ("Top WF Strategy", f"{lb_top['strategy']}", f"CAGR {lb_top['cagr_pct']}% | SR {lb_top['sharpe_ratio']}"),
            ("BL 95% VaR / CVaR", f"{blm['var_95_hist_pct']}% / {blm['cvar_95_pct']}%", f"MaxDD {blm['max_drawdown_pct']}%"),
            ("5Y Monte Carlo", f"₹{mcs['terminal_median']/1e5:.1f}L", f"P(2x)={mcs['prob_double_pct']}% | ₹10L start"),
            ("Stat-Arb Book", f"SR {sas['stat_arb_book_sharpe']}", f"{sas['cointegrated_pairs_5pct']} cointegrated pairs"),
            ("ML Alpha Rank IC", f"{ml_top['mean_rank_ic']:+.4f}", f"5-Fold OOS ({ml_top['model'][:14]})"),
            ("10Y-2Y Yield Spread", f"{ycp['spread_10y_2y_bps']:+.0f} bps", f"NS RMSE {ycp['fit_rmse_bps']} bps"),
        ]
        for i, (lbl, val, sub) in enumerate(kpis):
            col = i % 3
            row = i // 3
            x0 = 0.05 + col * 0.305
            y0 = 0.65 - row * 0.125
            box = plt.Rectangle((x0, y0), 0.285, 0.105, transform=fig.transFigure, facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.9)
            fig.add_artist(box)
            fig.text(x0 + 0.015, y0 + 0.075, lbl.upper(), fontsize=7.8, fontweight="bold", color="#64748B")
            fig.text(x0 + 0.015, y0 + 0.040, val, fontsize=13.5, fontweight="bold", color="#0B1F3A")
            fig.text(x0 + 0.015, y0 + 0.013, sub, fontsize=7.8, color="#047857", fontweight="bold")

        ax_img = fig.add_axes([0.05, 0.06, 0.90, 0.44])
        ax_img.imshow(mpimg.imread(FIGURES_DIR / "01_equity_curves.png"))
        ax_img.axis("off")

        fig.text(0.50, 0.02, "Page 1 of 4  |  Generated automatically by src/tearsheet_pdf.py  |  Reproducible Quantitative Research", ha="center", fontsize=8, color="#64748B")
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 2: Optimization & Wealth Simulation
        _add_image_page(pdf, "Portfolio Optimization & 10,000-Path Monte Carlo", FIGURES_DIR / "02_efficient_frontier.png", FIGURES_DIR / "06_monte_carlo_fan.png", 2)

        # PAGE 3: Regimes, Tail Risk & Factors
        _add_image_page(pdf, "Market Regimes, Tail Risk & Euler Risk Decomposition", FIGURES_DIR / "03_regime_timeline.png", FIGURES_DIR / "08_var_risk_contrib.png", 3)

        # PAGE 4: Stat-Arb, Options Smile & Fixed Income Yield Curve
        fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
        fig.text(0.05, 0.955, "Multi-Asset Desks: Stat-Arb Pairs · Derivatives Smile · Fixed Income Curve", fontsize=14, fontweight="bold", color="#0B1F3A")
        fig.text(0.95, 0.955, "Page 4 of 4  |  Quant Portfolio Intelligence", fontsize=8.5, color="#64748B", ha="right")
        fig.add_artist(plt.Line2D([0.05, 0.95], [0.94, 0.94], transform=fig.transFigure, color="#F59E0B", linewidth=1.6))

        ax_a = fig.add_axes([0.05, 0.50, 0.90, 0.41])
        ax_a.imshow(mpimg.imread(FIGURES_DIR / "13_stat_arb_pairs.png"))
        ax_a.axis("off")

        ax_b = fig.add_axes([0.04, 0.06, 0.45, 0.40])
        ax_b.imshow(mpimg.imread(FIGURES_DIR / "14_options_greeks_smile.png"))
        ax_b.axis("off")

        ax_c = fig.add_axes([0.51, 0.06, 0.45, 0.40])
        ax_c.imshow(mpimg.imread(FIGURES_DIR / "16_yield_curve_nelson_siegel.png"))
        ax_c.axis("off")

        pdf.savefig(fig)
        plt.close(fig)

    return PDF_PATH
