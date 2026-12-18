"""15 rigorous unit & integration tests for the Quant Portfolio Intelligence Terminal."""

from __future__ import annotations

import json
import sqlite3
import unittest

import numpy as np
import pandas as pd

from src.config import DASHBOARD_HTML_PATH, DB_PATH, EXEC_SUMMARY_PATH, FIGURES_DIR, PROCESSED_DIR


class TestQuantPortfolioTerminal(unittest.TestCase):
    def test_01_warehouse_exists_and_fk_clean(self) -> None:
        self.assertTrue(DB_PATH.exists())
        with sqlite3.connect(DB_PATH) as conn:
            self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM securities").fetchone()[0], 21)
            self.assertGreater(conn.execute("SELECT COUNT(*) FROM daily_prices").fetchone()[0], 30000)

    def test_02_etl_remediated_defects(self) -> None:
        audit = json.loads((PROCESSED_DIR / "etl_audit.json").read_text(encoding="utf-8"))["cleaning_audit"]
        self.assertEqual(audit["duplicate_bars_removed"], 85)
        self.assertGreater(audit["missing_closes_repaired"], 0)
        self.assertGreater(audit["negative_volumes_repaired"], 0)
        self.assertGreater(audit["missing_pe_imputed"], 0)

    def test_03_all_ten_sql_queries_exported(self) -> None:
        expected = [
            "universe_latest_valuation", "sector_summary_metrics", "annual_ticker_returns",
            "liquidity_and_adv_screen", "earnings_surprise_pead", "macro_regime_benchmark_stats",
            "quality_value_growth_leaders", "rolling_volume_shock_days",
            "fundamental_growth_trend", "benchmark_monthly_returns",
        ]
        for q in expected:
            p = PROCESSED_DIR / f"sql_{q}.csv"
            self.assertTrue(p.exists(), f"Missing {p.name}")
            self.assertGreater(len(pd.read_csv(p)), 0)

    def test_04_factor_screener_complete(self) -> None:
        scr = pd.read_csv(PROCESSED_DIR / "asset_screener.csv")
        self.assertEqual(len(scr), 20)
        self.assertFalse(scr["qvm_alpha_score"].isna().any())

    def test_05_regime_detection_three_states(self) -> None:
        rs = pd.read_csv(PROCESSED_DIR / "regime_summary.csv")
        self.assertEqual(len(rs), 3)
        self.assertAlmostEqual(rs["time_share_pct"].sum(), 100.0, delta=0.3)
        tm = pd.read_csv(PROCESSED_DIR / "regime_transition_matrix.csv", index_col=0)
        self.assertTrue(np.allclose(tm.sum(axis=1).to_numpy(), 100.0, atol=0.3))

    def test_06_ledoit_wolf_shrinkage_valid(self) -> None:
        meta = json.loads((PROCESSED_DIR / "shrinkage_meta.json").read_text(encoding="utf-8"))
        self.assertTrue(0.0 <= meta["ledoit_wolf_shrinkage"] <= 1.0)
        self.assertEqual(meta["n_assets"], 20)

    def test_07_optimizer_weights_sum_to_one(self) -> None:
        wdf = pd.read_csv(PROCESSED_DIR / "optimal_weights.csv")
        for col in wdf.columns[1:]:
            self.assertAlmostEqual(float(wdf[col].sum()), 1.0, delta=0.01, msg=f"{col} sum != 1")
            self.assertTrue((wdf[col] >= -1e-6).all())

    def test_08_efficient_frontier_generated(self) -> None:
        fr = pd.read_csv(PROCESSED_DIR / "efficient_frontier.csv")
        self.assertGreaterEqual(len(fr), 25)

    def test_09_euler_component_var_sums_to_100(self) -> None:
        cv = pd.read_csv(PROCESSED_DIR / "component_var.csv")
        self.assertAlmostEqual(float(cv["risk_share_pct"].sum()), 100.0, delta=0.25)

    def test_10_risk_desk_cvar_ge_var(self) -> None:
        m = json.loads((PROCESSED_DIR / "bl_risk_summary.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(m["cvar_95_pct"], m["var_95_hist_pct"])
        self.assertGreaterEqual(m["cvar_99_pct"], m["var_99_hist_pct"])

    def test_11_walk_forward_backtest_leaderboard(self) -> None:
        lb = pd.read_csv(PROCESSED_DIR / "backtest_leaderboard.csv")
        self.assertEqual(len(lb), 6)
        self.assertIn("NIFTY50 Benchmark", lb["strategy"].values)
        with sqlite3.connect(DB_PATH) as conn:
            snaps = conn.execute("SELECT COUNT(*) FROM portfolio_snapshots").fetchone()[0]
            self.assertGreater(snaps, 100)

    def test_12_monte_carlo_ordering(self) -> None:
        mc = json.loads((PROCESSED_DIR / "monte_carlo_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(mc["n_simulations"], 10000)
        self.assertLess(mc["terminal_p05"], mc["terminal_p25"])
        self.assertLess(mc["terminal_p25"], mc["terminal_median"])
        self.assertLess(mc["terminal_median"], mc["terminal_p75"])
        self.assertLess(mc["terminal_p75"], mc["terminal_p95"])

    def test_13_ml_alpha_five_folds_three_models(self) -> None:
        folds = pd.read_csv(PROCESSED_DIR / "alpha_ml_folds.csv")
        self.assertEqual(len(folds), 15)  # 5 folds * 3 models
        self.assertEqual(len(pd.read_csv(PROCESSED_DIR / "alpha_ml_summary.csv")), 3)

    def test_14_anomaly_surveillance_active(self) -> None:
        s = json.loads((PROCESSED_DIR / "anomaly_summary.json").read_text(encoding="utf-8"))
        self.assertGreater(s["total_anomalies_flagged"], 10)
        self.assertTrue(-1.0 <= s["avg_pairwise_corr"] <= 1.0)

    def test_15_all_16_charts_and_terminal_exist(self) -> None:
        self.assertTrue(EXEC_SUMMARY_PATH.exists())
        self.assertTrue(DASHBOARD_HTML_PATH.exists())
        self.assertEqual(len(list(FIGURES_DIR.glob("*.png"))), 16)

    def test_16_stat_arb_pairs_scanned(self) -> None:
        s = json.loads((PROCESSED_DIR / "stat_arb_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s["total_pairs_scanned"], 190)
        self.assertGreater(s["best_pair_half_life_days"], 0.0)
        self.assertTrue(-40.0 <= s["stat_arb_book_cagr_pct"] <= 40.0, f"Implausible CAGR: {s['stat_arb_book_cagr_pct']}")
        self.assertTrue(-5.0 <= s["stat_arb_book_sharpe"] <= 5.0, f"Implausible Sharpe: {s['stat_arb_book_sharpe']}")
        self.assertGreater(len(pd.read_csv(PROCESSED_DIR / "stat_arb_backtest.csv")), 0)

    def test_17_bsm_put_call_parity(self) -> None:
        from src.options_greeks_lab import bsm_price_and_greeks
        S, K, T, r, sig = 22000.0, 22500.0, 30 / 365.0, 0.068, 0.16
        c = bsm_price_and_greeks(S, K, T, r, sig, "call")["price"]
        p = bsm_price_and_greeks(S, K, T, r, sig, "put")["price"]
        lhs = c - p
        rhs = S - K * np.exp(-r * T)
        self.assertAlmostEqual(lhs, rhs, places=4)

    def test_18_implied_vol_newton_raphson_exact(self) -> None:
        from src.options_greeks_lab import bsm_price_and_greeks, solve_implied_vol
        target_iv = 0.237
        px = bsm_price_and_greeks(20000.0, 20500.0, 60 / 365.0, 0.068, target_iv, "call")["price"]
        solved = solve_implied_vol(px, 20000.0, 20500.0, 60 / 365.0, 0.068, "call")
        self.assertAlmostEqual(solved, target_iv, places=4)

    def test_19_options_surface_and_payoffs_generated(self) -> None:
        surf = pd.read_csv(PROCESSED_DIR / "options_iv_surface.csv")
        self.assertEqual(len(surf), 36)  # 4 tenors * 9 moneyness strikes
        self.assertEqual(len(pd.read_csv(PROCESSED_DIR / "options_strategy_summary.csv")), 4)

    def test_20_nelson_siegel_yield_curve_accurate(self) -> None:
        p = json.loads((PROCESSED_DIR / "nelson_siegel_params.json").read_text(encoding="utf-8"))
        self.assertLess(p["fit_rmse_bps"], 10.0, "Nelson-Siegel RMSE too high.")
        yc = pd.read_csv(PROCESSED_DIR / "yield_curve_nelson_siegel.csv")
        self.assertTrue((yc["modified_dur"] > 0).all())
        self.assertTrue((yc["convexity"] > 0).all())

    def test_21_pdf_tearsheet_created_and_non_empty(self) -> None:
        pdf_path = DASHBOARD_HTML_PATH.parent / "institutional_fund_tearsheet.pdf"
        self.assertTrue(pdf_path.exists())
        self.assertGreater(pdf_path.stat().st_size, 50000)

    def test_22_html_terminal_has_14_tabs(self) -> None:
        html_txt = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
        self.assertEqual(html_txt.count('class="tab-btn'), 14)
        self.assertIn("calcBsm()", html_txt)
        self.assertIn("Multi-Tool Stack", html_txt)

    def test_23_excel_model_eight_sheets_and_formulas(self) -> None:
        from openpyxl import load_workbook
        xlsx_path = DASHBOARD_HTML_PATH.parent / "Quant_Portfolio_Model.xlsx"
        self.assertTrue(xlsx_path.exists())
        wb = load_workbook(xlsx_path, data_only=False)
        self.assertEqual(len(wb.sheetnames), 8)
        self.assertIn("Executive Summary", wb.sheetnames)
        self.assertIn("Optimal Weights", wb.sheetnames)
        self.assertTrue(str(wb["Optimal Weights"]["B24"].value).startswith("=SUM("))

    def test_24_jupyter_and_colab_notebooks_valid(self) -> None:
        nb_dir = DASHBOARD_HTML_PATH.parent.parent / "notebooks"
        for name in ("01_Quantitative_Research_Walkthrough.ipynb", "02_Google_Colab_One_Click_Terminal.ipynb"):
            p = nb_dir / name
            self.assertTrue(p.exists(), f"Missing {name}")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(data["nbformat"], 4)
            self.assertGreaterEqual(len(data["cells"]), 5)

    def test_25_powerbi_pack_complete(self) -> None:
        pbi = DASHBOARD_HTML_PATH.parent.parent / "powerbi"
        for fname in ("measures_dax.dax", "power_query_m.pq", "theme_bloomberg_dark.json", "POWERBI_SETUP_GUIDE.md"):
            self.assertTrue((pbi / fname).exists(), f"Missing powerbi/{fname}")
        theme = json.loads((pbi / "theme_bloomberg_dark.json").read_text(encoding="utf-8"))
        self.assertIn("dataColors", theme)

    def test_26_matlab_and_postgres_assets_present(self) -> None:
        root = DASHBOARD_HTML_PATH.parent.parent
        self.assertTrue((root / "matlab" / "portfolio_optimizer_matlab.m").exists())
        self.assertTrue((root / "matlab" / "monte_carlo_and_bsm.m").exists())
        self.assertTrue((root / "sql" / "postgres_warehouse.sql").exists())

    def test_27_r_and_tableau_assets_present(self) -> None:
        root = DASHBOARD_HTML_PATH.parent.parent
        self.assertTrue((root / "r" / "portfolio_analytics.R").exists())
        self.assertTrue((root / "tableau" / "TABLEAU_DASHBOARD_GUIDE.md").exists())

    def test_28_dbt_and_lookml_models_present(self) -> None:
        root = DASHBOARD_HTML_PATH.parent.parent
        self.assertTrue((root / "dbt_project" / "dbt_project.yml").exists())
        self.assertTrue((root / "dbt_project" / "models" / "marts" / "mart_equity_factors.sql").exists())
        self.assertTrue((root / "looker" / "quant_terminal.model.lkml").exists())
        self.assertTrue((root / "looker" / "views" / "equity_screener.view.lkml").exists())

    def test_29_docker_and_airflow_dag_valid_python(self) -> None:
        import ast
        root = DASHBOARD_HTML_PATH.parent.parent
        self.assertTrue((root / "Dockerfile").exists())
        self.assertTrue((root / "docker-compose.yml").exists())
        dag_src = (root / "airflow" / "dags" / "quant_pipeline_dag.py").read_text(encoding="utf-8")
        ast.parse(dag_src)

    def test_30_fastapi_and_pyspark_valid_python(self) -> None:
        import ast
        root = DASHBOARD_HTML_PATH.parent.parent
        ast.parse((root / "api" / "main.py").read_text(encoding="utf-8"))
        ast.parse((root / "spark" / "pyspark_factor_job.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
