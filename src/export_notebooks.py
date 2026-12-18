"""Generate valid Jupyter (.ipynb) & Google Colab walkthrough notebooks."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import BASE_DIR

NB_DIR = BASE_DIR / "notebooks"


def _md(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def _code(lines: list[str]) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def _notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": cells,
    }


def build_notebooks() -> list[Path]:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Deep Local Jupyter Walkthrough Notebook
    nb_local = _notebook([
        _md([
            "# Quantitative Equity & Portfolio Intelligence — Research Walkthrough",
            "",
            "End-to-end interactive Jupyter notebook covering **SQLite Star-Schema Warehouse**, **Factor Analytics**, **3-State EM Regimes**, **Ledoit-Wolf + Black-Litterman**, **Walk-Forward Backtesting**, **10,000-Path Monte Carlo**, **Stat-Arb Cointegration**, **Options Greeks / IV Smile**, and **Nelson-Siegel Yield Curve**.",
        ]),
        _code([
            "import sys, sqlite3, json",
            "from pathlib import Path",
            "import numpy as np, pandas as pd",
            "import matplotlib.pyplot as plt",
            "",
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()",
            "if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))",
            "print('Workspace root:', ROOT)",
        ]),
        _md(["## 1. Run Full 13-Stage Pipeline (Skip if already executed)"]),
        _code([
            "from src.config import DB_PATH, PROCESSED_DIR",
            "if not DB_PATH.exists():",
            "    import run_pipeline",
            "    run_pipeline.main()",
            "else:",
            "    print('Warehouse already built:', DB_PATH)",
        ]),
        _md(["## 2. Query the Star-Schema SQLite Warehouse Directly"]),
        _code([
            "with sqlite3.connect(DB_PATH) as conn:",
            "    tables = pd.read_sql_query(\"SELECT name FROM sqlite_master WHERE type='table'\", conn)",
            "    pead = pd.read_sql_query('''",
            "        SELECT CASE WHEN surprise_pct >= 5 THEN 'Strong Beat' WHEN surprise_pct <= -5 THEN 'Strong Miss' ELSE 'Middle' END AS bucket,",
            "               COUNT(*) AS events, ROUND(AVG(post_5d_return_pct), 2) AS avg_5d_ret_pct",
            "        FROM earnings_events GROUP BY bucket ORDER BY avg_5d_ret_pct DESC",
            "    ''', conn)",
            "display(tables)",
            "display(pead)",
        ]),
        _md(["## 3. Multi-Factor Equity Screener (Quality × Value × Momentum)"]),
        _code([
            "screener = pd.read_csv(PROCESSED_DIR / 'asset_screener.csv')",
            "screener[['ticker', 'sector', 'ann_return_pct', 'ann_vol_pct', 'sharpe', 'beta', 'pe_ratio', 'roe_pct', 'qvm_alpha_score']].head(10)",
        ]),
        _md(["## 4. Portfolio Optimization & Walk-Forward Backtest Leaderboard"]),
        _code([
            "display(pd.read_csv(PROCESSED_DIR / 'optimizer_summary.csv'))",
            "display(pd.read_csv(PROCESSED_DIR / 'backtest_leaderboard.csv'))",
            "eq = pd.read_csv(PROCESSED_DIR / 'backtest_equity_curves.csv', index_col=0, parse_dates=True)",
            "eq.plot(figsize=(11, 4.5), title='Walk-Forward Out-of-Sample Equity Curves (Net of 15 bps)')",
            "plt.ylabel('Growth of ₹100'); plt.grid(alpha=0.3); plt.show()",
        ]),
        _md(["## 5. Multi-Asset Desks: Stat-Arb, Options Greeks & Nelson-Siegel Curve"]),
        _code([
            "display(pd.read_csv(PROCESSED_DIR / 'stat_arb_backtest.csv'))",
            "display(pd.read_csv(PROCESSED_DIR / 'options_chain_30d.csv'))",
            "yc = pd.read_csv(PROCESSED_DIR / 'yield_curve_nelson_siegel.csv')",
            "yc.plot(x='maturity_yrs', y=['observed_yield_pct', 'ns_fitted_yield_pct'], marker='o', figsize=(9, 4), title='Nelson-Siegel Yield Curve')",
            "plt.grid(alpha=0.3); plt.show()",
        ]),
        _md(["## 6. Quick Black-Scholes-Merton Sandbox"]),
        _code([
            "from src.options_greeks_lab import bsm_price_and_greeks, solve_implied_vol",
            "res = bsm_price_and_greeks(S=32000, K=32500, T=30/365, r=0.068, sigma=0.145, opt_type='call')",
            "iv_check = solve_implied_vol(res['price'], 32000, 32500, 30/365, 0.068, 'call')",
            "print('BSM Greeks:', {k: round(v, 4) for k, v in res.items()})",
            "print('Newton-Raphson Recovered IV:', round(iv_check * 100, 3), '%')",
        ]),
    ])

    # 2. One-Click Google Colab Notebook
    nb_colab = _notebook([
        _md([
            "# Quantitative Equity & Portfolio Intelligence — Google Colab Runner",
            "",
            "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kashyapnishtha19/quant-portfolio-intelligence/blob/main/notebooks/02_Google_Colab_One_Click_Terminal.ipynb)",
            "",
            "Run the **entire 13-stage institutional quant pipeline** in Google Colab with zero local setup — including all 16 charts, the 8-sheet Excel model, and the 4-page PDF institutional tearsheet!",
        ]),
        _code([
            "# 1. Clone repo & install dependencies in Colab",
            "!git clone https://github.com/kashyapnishtha19/quant-portfolio-intelligence.git 2>/dev/null || echo 'Repo already present'",
            "%cd quant-portfolio-intelligence",
            "!pip install -q numpy pandas scipy matplotlib openpyxl",
        ]),
        _code([
            "# 2. Execute the full 13-stage multi-asset quant pipeline",
            "!python run_pipeline.py",
        ]),
        _code([
            "# 3. Verify all 26 unit & integration tests",
            "!python -m unittest discover -s tests -v",
        ]),
        _code([
            "# 4. Preview key rendered charts inline inside Colab",
            "from IPython.display import Image, display",
            "for img in ['01_equity_curves.png', '02_efficient_frontier.png', '03_regime_timeline.png', '06_monte_carlo_fan.png', '14_options_greeks_smile.png', '16_yield_curve_nelson_siegel.png']:",
            "    display(Image(filename=f'reports/figures/{img}', width=860))",
        ]),
        _code([
            "# 5. Optional: Download Excel model & 4-page PDF factsheet directly from Colab",
            "try:",
            "    from google.colab import files",
            "    files.download('reports/Quant_Portfolio_Model.xlsx')",
            "    files.download('reports/institutional_fund_tearsheet.pdf')",
            "except ImportError:",
            "    print('Run inside Google Colab to trigger browser downloads.')",
        ]),
    ])

    p1 = NB_DIR / "01_Quantitative_Research_Walkthrough.ipynb"
    p2 = NB_DIR / "02_Google_Colab_One_Click_Terminal.ipynb"
    p1.write_text(json.dumps(nb_local, indent=2), encoding="utf-8")
    p2.write_text(json.dumps(nb_colab, indent=2), encoding="utf-8")
    return [p1, p2]


if __name__ == "__main__":
    print(build_notebooks())
