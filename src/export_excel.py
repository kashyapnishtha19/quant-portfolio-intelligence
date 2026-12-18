"""Build an institutional 8-sheet Excel Financial Model with live formulas & native charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows

from src.config import PROCESSED_DIR, REPORTS_DIR, ensure_directories

EXCEL_PATH = REPORTS_DIR / "Quant_Portfolio_Model.xlsx"

HDR_FILL = PatternFill("solid", fgColor="0B1F3A")
SUB_FILL = PatternFill("solid", fgColor="1E3A5F")
ALT_FILL = PatternFill("solid", fgColor="F1F5F9")
TOTAL_FILL = PatternFill("solid", fgColor="FEF3C7")
HDR_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=15, bold=True, color="0B1F3A")
BOLD_FONT = Font(name="Calibri", size=10.5, bold=True, color="0F172A")
THIN_BORDER = Border(
    bottom=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
)


def _style_table(ws, df: pd.DataFrame, start_row: int = 3, freeze: bool = True) -> tuple[int, int]:
    """Write DataFrame with institutional header styling and return (first_data_row, last_data_row)."""
    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), start=start_row):
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            if r_idx == start_row:
                cell.fill = HDR_FILL
                cell.font = HDR_FONT
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            else:
                cell.border = THIN_BORDER
                if (r_idx - start_row) % 2 == 0:
                    cell.fill = ALT_FILL
                if isinstance(val, float):
                    cell.number_format = "0.00" if abs(val) < 10000 else "#,##0.00"
    ws.row_dimensions[start_row].height = 24
    # Auto-fit column widths
    for c_idx in range(1, len(df.columns) + 1):
        col_let = get_column_letter(c_idx)
        max_len = max([len(str(df.columns[c_idx - 1]))] + [len(str(v)) for v in df.iloc[:40, c_idx - 1].tolist()])
        ws.column_dimensions[col_let].width = min(max(max_len + 3, 11), 28)
    if freeze:
        ws.freeze_panes = f"A{start_row + 1}"
    return start_row + 1, start_row + len(df)


def _add_sheet_title(ws, title: str, subtitle: str) -> None:
    ws["A1"] = title
    ws["A1"].font = TITLE_FONT
    ws["A2"] = subtitle
    ws["A2"].font = Font(name="Calibri", size=9.5, italic=True, color="64748B")


def build_excel_model() -> Path:
    ensure_directories()
    wb = Workbook()

    # Load verified pipeline CSV outputs
    screener = pd.read_csv(PROCESSED_DIR / "asset_screener.csv")
    weights = pd.read_csv(PROCESSED_DIR / "optimal_weights.csv")
    opt_sum = pd.read_csv(PROCESSED_DIR / "optimizer_summary.csv")
    lb = pd.read_csv(PROCESSED_DIR / "backtest_leaderboard.csv")
    risk = pd.read_csv(PROCESSED_DIR / "risk_desk_metrics.csv")
    cvar = pd.read_csv(PROCESSED_DIR / "component_var.csv")
    pairs = pd.read_csv(PROCESSED_DIR / "stat_arb_top_pairs.csv")
    chain = pd.read_csv(PROCESSED_DIR / "options_chain_30d.csv")
    yc = pd.read_csv(PROCESSED_DIR / "yield_curve_nelson_siegel.csv")

    # 1. EXECUTIVE SUMMARY (Live cross-sheet Excel formulas!)
    ws_exec = wb.active
    ws_exec.title = "Executive Summary"
    _add_sheet_title(
        ws_exec,
        "Quantitative Equity & Multi-Asset Terminal — Excel Model",
        "Auto-generated from Python/SQL pipeline with live Excel formulas, conditional formatting & native charts.",
    )
    scr_qvm_col = get_column_letter(screener.columns.get_loc("qvm_alpha_score") + 1)
    scr_sh_col = get_column_letter(screener.columns.get_loc("sharpe") + 1)
    scr_ret_col = get_column_letter(screener.columns.get_loc("ann_return_pct") + 1)
    lb_cagr_col = get_column_letter(lb.columns.get_loc("cagr_pct") + 1)
    lb_sr_col = get_column_letter(lb.columns.get_loc("sharpe_ratio") + 1)
    cv_rs_col = get_column_letter(cvar.columns.get_loc("risk_share_pct") + 1)
    ch_iv_col = get_column_letter(chain.columns.get_loc("implied_vol_pct") + 1)
    yc_fit_col = get_column_letter(yc.columns.get_loc("ns_fitted_yield_pct") + 1)

    kpis = [
        ("Universe Size (Equities)", "=COUNTA('Equity Screener'!A4:A23)", "#,##0"),
        ("Average Annualized Return (%)", f"=AVERAGE('Equity Screener'!{scr_ret_col}4:{scr_ret_col}23)", "0.00"),
        ("Best Stock Sharpe Ratio", f"=MAX('Equity Screener'!{scr_sh_col}4:{scr_sh_col}23)", "0.00"),
        ("Top QVM Alpha Score", f"=MAX('Equity Screener'!{scr_qvm_col}4:{scr_qvm_col}23)", "0.000"),
        ("Top Walk-Forward CAGR (%)", f"=MAX('Backtest Lab'!{lb_cagr_col}4:{lb_cagr_col}9)", "0.00"),
        ("Best Backtest Sharpe", f"=MAX('Backtest Lab'!{lb_sr_col}4:{lb_sr_col}9)", "0.000"),
        ("Max-Sharpe Weight Sum Check", "=SUM('Optimal Weights'!B4:B23)", "0.000"),
        ("Euler Risk Share Sum Check (%)", f"=SUM('Risk & VaR Desk'!{cv_rs_col}12:{cv_rs_col}31)", "0.00"),
        ("10Y G-Sec Fitted Yield (%)", f"='Yield Curve'!{yc_fit_col}11", "0.00"),
        ("30D Avg Implied Vol (%)", f"=AVERAGE('Options 30D'!{ch_iv_col}4:{ch_iv_col}12)", "0.00"),
    ]
    ws_exec["A4"] = "KPI Metric"
    ws_exec["B4"] = "Live Formula Value"
    for cell in (ws_exec["A4"], ws_exec["B4"]):
        cell.fill = HDR_FILL
        cell.font = HDR_FONT
    for i, (label, formula, num_fmt) in enumerate(kpis, start=5):
        ws_exec.cell(row=i, column=1, value=label).font = BOLD_FONT
        val_c = ws_exec.cell(row=i, column=2, value=formula)
        val_c.number_format = num_fmt
        val_c.font = Font(name="Calibri", size=11, bold=True, color="1E6091")
        if i % 2 == 0:
            ws_exec.cell(row=i, column=1).fill = ALT_FILL
            val_c.fill = ALT_FILL
    ws_exec.column_dimensions["A"].width = 34
    ws_exec.column_dimensions["B"].width = 20
    ws_exec["A16"] = "Portfolio Optimizer Snapshot"
    ws_exec["A16"].font = BOLD_FONT
    _style_table(ws_exec, opt_sum, start_row=17, freeze=False)

    # 2. EQUITY SCREENER + Native Bar Chart
    ws_scr = wb.create_sheet("Equity Screener")
    _add_sheet_title(ws_scr, "Multi-Factor Equity Screener (20 Blue-Chips)", "Color-scaled by Sharpe Ratio & QVM Alpha Score.")
    r1, r2 = _style_table(ws_scr, screener, start_row=3)
    sharpe_col = get_column_letter(screener.columns.get_loc("sharpe") + 1)
    qvm_col = get_column_letter(screener.columns.get_loc("qvm_alpha_score") + 1)
    ws_scr.conditional_formatting.add(
        f"{sharpe_col}{r1}:{sharpe_col}{r2}",
        ColorScaleRule(start_type="min", start_color="FCA5A5", mid_type="percentile", mid_value=50, mid_color="FEF08A", end_type="max", end_color="6EE7B7"),
    )
    ws_scr.conditional_formatting.add(
        f"{qvm_col}{r1}:{qvm_col}{r2}",
        ColorScaleRule(start_type="min", start_color="FCA5A5", mid_type="num", mid_value=0, mid_color="FFFFFF", end_type="max", end_color="6EE7B7"),
    )
    ch_sr = BarChart()
    ch_sr.title = "Annualized Return (%) by Equity"
    ch_sr.y_axis.title = "Return (%)"
    data_ref = Reference(ws_scr, min_col=screener.columns.get_loc("ann_return_pct") + 1, min_row=3, max_row=r2)
    cats = Reference(ws_scr, min_col=1, min_row=4, max_row=r2)
    ch_sr.add_data(data_ref, titles_from_data=True)
    ch_sr.set_categories(cats)
    ch_sr.width = 22
    ch_sr.height = 10
    ws_scr.add_chart(ch_sr, f"A{r2 + 2}")

    # 3. OPTIMAL WEIGHTS + Live SUM Checksums
    ws_w = wb.create_sheet("Optimal Weights")
    _add_sheet_title(ws_w, "Portfolio Allocation Weights (7 Optimizers)", "Bottom row uses live =SUM() formulas confirming full 100% allocation.")
    wr1, wr2 = _style_table(ws_w, weights, start_row=3)
    tot_r = wr2 + 1
    ws_w.cell(row=tot_r, column=1, value="TOTAL WEIGHT CHECK").font = BOLD_FONT
    ws_w.cell(row=tot_r, column=1).fill = TOTAL_FILL
    for c_idx in range(2, len(weights.columns) + 1):
        cl = get_column_letter(c_idx)
        c = ws_w.cell(row=tot_r, column=c_idx, value=f"=SUM({cl}{wr1}:{cl}{wr2})")
        c.number_format = "0.0%"
        c.font = BOLD_FONT
        c.fill = TOTAL_FILL
    for r in range(wr1, wr2 + 1):
        for c_idx in range(2, len(weights.columns) + 1):
            ws_w.cell(row=r, column=c_idx).number_format = "0.00%"

    # 4. BACKTEST LAB + Native CAGR Chart
    ws_bt = wb.create_sheet("Backtest Lab")
    _add_sheet_title(ws_bt, "Walk-Forward Out-of-Sample Backtest Leaderboard", "Monthly rebalanced, net of 15 bps one-way transaction costs.")
    br1, br2 = _style_table(ws_bt, lb, start_row=3)
    ch_bt = BarChart()
    ch_bt.title = "Strategy Out-of-Sample CAGR (%)"
    ch_bt.add_data(Reference(ws_bt, min_col=3, min_row=3, max_row=br2), titles_from_data=True)
    ch_bt.set_categories(Reference(ws_bt, min_col=1, min_row=4, max_row=br2))
    ch_bt.width = 20
    ch_bt.height = 10
    ws_bt.add_chart(ch_bt, f"A{br2 + 2}")

    # 5. RISK & VAR DESK
    ws_r = wb.create_sheet("Risk & VaR Desk")
    _add_sheet_title(ws_r, "Institutional Risk Desk & Exact Euler Component VaR", "Includes Cornish-Fisher VaR, CVaR/ES & component risk share sum check.")
    _style_table(ws_r, risk, start_row=3, freeze=False)
    ws_r.cell(row=10, column=1, value="Exact Euler Component VaR Decomposition (Black-Litterman)").font = BOLD_FONT
    cr1, cr2 = _style_table(ws_r, cvar, start_row=11, freeze=False)
    ws_r.cell(row=cr2 + 1, column=1, value="TOTAL RISK SHARE CHECK").font = BOLD_FONT
    ws_r.cell(row=cr2 + 1, column=1).fill = TOTAL_FILL
    chk = ws_r.cell(row=cr2 + 1, column=5, value=f"=SUM(E{cr1}:E{cr2})")
    chk.number_format = "0.00"
    chk.font = BOLD_FONT
    chk.fill = TOTAL_FILL

    # 6. STAT-ARB PAIRS
    ws_sa = wb.create_sheet("Stat-Arb Pairs")
    _add_sheet_title(ws_sa, "Engle-Granger Cointegrated Pairs (Top 25 of 190 Scanned)", "Includes ADF t-stat, OU half-life & Hurst exponent.")
    _style_table(ws_sa, pairs, start_row=3)

    # 7. OPTIONS 30D + IV Smile Line Chart
    ws_opt = wb.create_sheet("Options 30D")
    _add_sheet_title(ws_opt, "30-Day NIFTY50 Options Chain, Greeks & Implied Volatility Smile", "Solved via exact Black-Scholes-Merton & Newton-Raphson inversion.")
    or1, or2 = _style_table(ws_opt, chain, start_row=3)
    ch_iv = LineChart()
    ch_iv.title = "30-Day Implied Volatility Smile (%)"
    ch_iv.y_axis.title = "IV (%)"
    ch_iv.add_data(Reference(ws_opt, min_col=4, min_row=3, max_row=or2), titles_from_data=True)
    ch_iv.set_categories(Reference(ws_opt, min_col=2, min_row=4, max_row=or2))
    ch_iv.width = 20
    ch_iv.height = 10
    ws_opt.add_chart(ch_iv, f"A{or2 + 2}")

    # 8. YIELD CURVE & BONDS + Native Curve Line Chart
    ws_yc = wb.create_sheet("Yield Curve")
    _add_sheet_title(ws_yc, "Nelson-Siegel Government Bond Yield Curve & Duration Risk", "11 maturities (3M–30Y) with Modified Duration, Convexity & DV01.")
    yr1, yr2 = _style_table(ws_yc, yc, start_row=3)
    ch_yc = LineChart()
    ch_yc.title = "Observed vs. Nelson-Siegel Fitted Yield Curve (%)"
    ch_yc.add_data(Reference(ws_yc, min_col=2, max_col=3, min_row=3, max_row=yr2), titles_from_data=True)
    ch_yc.set_categories(Reference(ws_yc, min_col=1, min_row=4, max_row=yr2))
    ch_yc.width = 20
    ch_yc.height = 10
    ws_yc.add_chart(ch_yc, f"A{yr2 + 2}")

    wb.save(EXCEL_PATH)
    return EXCEL_PATH


if __name__ == "__main__":
    p = build_excel_model()
    print(f"Created Excel model: {p} ({p.stat().st_size:,} bytes)")
