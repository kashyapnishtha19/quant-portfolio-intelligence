"""Single-command orchestrator for the Multi-Asset Quantitative Intelligence Terminal (13 stages).

Usage:
    python run_pipeline.py          # Full reproducible offline run
    python run_pipeline.py --live   # Fetch live NSE prices via yfinance first
"""

from __future__ import annotations

import argparse
import time

from src.alpha_ml_model import run_alpha_ml_lab
from src.anomaly_detection import run_anomaly_detection
from src.backtesting_engine import run_walk_forward_backtest
from src.etl_pipeline import load_returns_matrix, run_etl
from src.export_excel import build_excel_model
from src.export_notebooks import build_notebooks
from src.factor_engine import compute_all_factors
from src.generate_market_data import generate_raw_market_data
from src.monte_carlo_engine import run_monte_carlo
from src.options_greeks_lab import run_options_greeks_lab
from src.portfolio_optimizer import run_portfolio_optimization
from src.regime_detection import run_regime_detection
from src.report_builder import build_executive_summary
from src.risk_analytics import run_risk_analytics
from src.sql_analytics import run_sql_analytics
from src.stat_arb_pairs import run_stat_arb_analysis
from src.tearsheet_pdf import build_pdf_tearsheet
from src.visualization import generate_all_visuals
from src.visualization_advanced import generate_advanced_charts
from src.yield_curve_engine import run_yield_curve_engine


def _inject_advanced_tabs_into_html(sa_res: dict, opt_lab: dict, yc_res: dict) -> None:
    """Append 3 interactive multi-asset desk tabs (Stat-Arb, Options+Live BSM, Yield Curve) into dashboard.html."""
    import base64
    import html
    from src.config import DASHBOARD_HTML_PATH, FIGURES_DIR

    def b64(name: str) -> str:
        return base64.b64encode((FIGURES_DIR / f"{name}.png").read_bytes()).decode("ascii")

    def tbl(df, max_rows: int = 15) -> str:
        sub = df.head(max_rows)
        th = "".join(f"<th>{html.escape(str(c).replace('_', ' ').title())}</th>" for c in sub.columns)
        trs = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>" for row in sub.itertuples(index=False))
        return f"<div class='table-wrap'><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>"

    doc = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    new_btns = (
        '<button class="tab-btn" onclick="showTab(\'statarb\', this)">Stat-Arb Pairs</button>'
        '<button class="tab-btn" onclick="showTab(\'options\', this)">Options &amp; BSM Lab</button>'
        '<button class="tab-btn" onclick="showTab(\'rates\', this)">Yield Curve</button>'
        '<button class="tab-btn" onclick="showTab(\'tools\', this)">Multi-Tool Hub</button>'
        "\n</nav>"
    )
    doc = doc.replace("</nav>", new_btns, 1)

    spot0 = opt_lab["meta"]["spot_price"]
    iv0 = opt_lab["meta"]["atm_iv_pct"]
    r0 = opt_lab["meta"]["risk_free_pct"]
    sa_s = sa_res["summary"]
    yc_p = yc_res["params"]

    new_panels = f"""
  <!-- 11. STAT-ARB PAIRS -->
  <section id="statarb" class="panel">
    <div class="kpi-grid">
      <div class="kpi"><div class="k">Pairs Scanned</div><div class="v">{sa_s['total_pairs_scanned']}</div><div class="d">{sa_s['cointegrated_pairs_5pct']} cointegrated (ADF ≤ -2.86)</div></div>
      <div class="kpi"><div class="k">Best Pair</div><div class="v" style="font-size:17px;padding-top:4px;">{html.escape(sa_s['best_pair'])}</div><div class="d">ADF t={sa_s['best_pair_adf_t']} | HL={sa_s['best_pair_half_life_days']}d</div></div>
      <div class="kpi"><div class="k">Top-5 Pairs Book</div><div class="v">{sa_s['stat_arb_book_cagr_pct']}%</div><div class="d">Sharpe: {sa_s['stat_arb_book_sharpe']} | MaxDD: {sa_s['stat_arb_book_max_dd_pct']}%</div></div>
    </div>
    <div class="card"><h2>Cointegrated Pairs L/S Backtest &amp; Spread Z-Score</h2><img class="chart-img" src="data:image/png;base64,{b64('13_stat_arb_pairs')}" /></div>
    <div class="card"><h2>Top-5 Backtested Pairs (Net of 10 bps/leg)</h2>{tbl(sa_res['backtest'])}</div>
    <div class="card"><h2>Top 15 Cointegrated Candidates (Engle-Granger Scan)</h2>{tbl(sa_res['top_pairs'], 15)}</div>
  </section>

  <!-- 12. OPTIONS & LIVE BSM LAB -->
  <section id="options" class="panel">
    <div class="card">
      <h2>Live Black-Scholes-Merton Pricer &amp; Analytical Greeks Calculator</h2>
      <div class="sim-grid">
        <div>
          <div class="ctrl"><label>Spot Price (S) <span id="bsm_ls">{spot0:.0f}</span></label><input id="bsm_s" type="range" min="{int(spot0*0.7)}" max="{int(spot0*1.3)}" step="50" value="{int(spot0)}" oninput="calcBsm()" /></div>
          <div class="ctrl"><label>Strike Price (K) <span id="bsm_lk">{spot0:.0f}</span></label><input id="bsm_k" type="range" min="{int(spot0*0.7)}" max="{int(spot0*1.3)}" step="50" value="{int(spot0)}" oninput="calcBsm()" /></div>
          <div class="ctrl"><label>Implied Volatility (%) <span id="bsm_lv">{iv0:.1f}%</span></label><input id="bsm_v" type="range" min="8" max="60" step="0.5" value="{iv0:.1f}" oninput="calcBsm()" /></div>
          <div class="grid-2">
            <div class="ctrl"><label>Days to Expiry <span id="bsm_lt">30d</span></label><input id="bsm_t" type="range" min="1" max="365" value="30" oninput="calcBsm()" /></div>
            <div class="ctrl"><label>Risk-Free Rate <span id="bsm_lr">{r0:.1f}%</span></label><input id="bsm_r" type="range" min="2" max="12" step="0.2" value="{r0:.1f}" oninput="calcBsm()" /></div>
          </div>
        </div>
        <div class="sip-box">
          <div class="sip-kpis" style="grid-template-columns:1fr 1fr;">
            <div class="sip-stat"><div class="lbl">Call Price</div><div class="val" id="bsm_cp">--</div></div>
            <div class="sip-stat"><div class="lbl">Put Price</div><div class="val" style="color:var(--red);" id="bsm_pp">--</div></div>
          </div>
          <div class="sip-kpis" style="grid-template-columns:repeat(5,1fr);gap:8px;">
            <div class="sip-stat"><div class="lbl">Δ Call</div><div class="val" style="font-size:14px;color:var(--cyan);" id="bsm_dc">--</div></div>
            <div class="sip-stat"><div class="lbl">Δ Put</div><div class="val" style="font-size:14px;color:var(--accent);" id="bsm_dp">--</div></div>
            <div class="sip-stat"><div class="lbl">Gamma×1e4</div><div class="val" style="font-size:14px;color:#F8FAFC;" id="bsm_gm">--</div></div>
            <div class="sip-stat"><div class="lbl">Theta/d</div><div class="val" style="font-size:14px;color:var(--red);" id="bsm_th">--</div></div>
            <div class="sip-stat"><div class="lbl">Vega/1%</div><div class="val" style="font-size:14px;color:var(--green);" id="bsm_vg">--</div></div>
          </div>
        </div>
      </div>
    </div>
    <div class="card"><h2>Implied Volatility Smile &amp; 30-Day Greeks Profile</h2><img class="chart-img" src="data:image/png;base64,{b64('14_options_greeks_smile')}" /></div>
    <div class="card"><h2>Multi-Leg Strategy Payoffs (Straddle · Iron Condor · Spread · Collar)</h2><img class="chart-img" src="data:image/png;base64,{b64('15_options_payoffs')}" /></div>
    <div class="card"><h2>30-Day Option Chain Snapshot</h2>{tbl(opt_lab['chain_30d'], 12)}</div>
  </section>

  <!-- 13. FIXED INCOME & YIELD CURVE -->
  <section id="rates" class="panel">
    <div class="kpi-grid">
      <div class="kpi"><div class="k">NS Level (β₀)</div><div class="v">{yc_p['beta0_level']:.2f}%</div><div class="d">Long-run yield anchor</div></div>
      <div class="kpi"><div class="k">NS Slope (β₁)</div><div class="v">{yc_p['beta1_slope']:+.2f}%</div><div class="d">10Y-2Y: {yc_p['spread_10y_2y_bps']:+.0f} bps</div></div>
      <div class="kpi"><div class="k">NS Curvature (β₂)</div><div class="v">{yc_p['beta2_curvature']:+.2f}%</div><div class="d">Decay τ = {yc_p['tau_decay']:.2f} yrs</div></div>
      <div class="kpi"><div class="k">Curve Fit RMSE</div><div class="v">{yc_p['fit_rmse_bps']} bps</div><div class="d">11 G-Sec maturities</div></div>
    </div>
    <div class="card"><h2>Nelson-Siegel Term Structure &amp; Duration Risk</h2><img class="chart-img" src="data:image/png;base64,{b64('16_yield_curve_nelson_siegel')}" /></div>
    <div class="card"><h2>Government Bond Analytics (Duration, Convexity &amp; DV01)</h2>{tbl(yc_res['curve'], 15)}</div>
  </section>

  <!-- 14. MULTI-TOOL ECOSYSTEM HUB -->
  <section id="tools" class="panel">
    <div class="card">
      <h2>Enterprise Multi-Tool Stack — 18 Integrated Technologies</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Tool / Platform</th><th>Artifact Path</th><th>What It Delivers</th></tr></thead>
        <tbody>
          <tr><td><strong>Python + NumPy/SciPy</strong></td><td><code>src/</code> (13 modules)</td><td>Ledoit-Wolf, Black-Litterman, EM regimes, GBT ML, Euler VaR, 10k-path Monte Carlo, BSM &amp; Stat-Arb</td></tr>
          <tr><td><strong>Excel (.xlsx)</strong></td><td><code>reports/Quant_Portfolio_Model.xlsx</code></td><td>8 formatted sheets, live <code>=SUM</code>/<code>=AVERAGE</code>/<code>=MAX</code> formulas, color scales &amp; 4 native charts</td></tr>
          <tr><td><strong>Power BI</strong></td><td><code>powerbi/</code></td><td>20+ DAX measures, Power Query M ETL + Date dimension, custom Bloomberg Dark JSON theme &amp; guide</td></tr>
          <tr><td><strong>Tableau</strong></td><td><code>tableau/TABLEAU_DASHBOARD_GUIDE.md</code></td><td>FIXED LOD expressions, parameterized Sharpe, table-calc drawdowns &amp; 4-dashboard story blueprint</td></tr>
          <tr><td><strong>Looker / LookML</strong></td><td><code>looker/</code></td><td>Semantic model &amp; equity screener view with typed dimensions &amp; measures</td></tr>
          <tr><td><strong>MATLAB / Octave</strong></td><td><code>matlab/</code></td><td>Markowitz Efficient Frontier, 3D BSM Call/Delta mesh surfaces, 5k-path GBM &amp; Nelson-Siegel curve</td></tr>
          <tr><td><strong>R Analytics</strong></td><td><code>r/portfolio_analytics.R</code></td><td>Cross-sectional OLS regression, Shapiro-Wilk normality, VaR/CVaR &amp; sector Sharpe ANOVA</td></tr>
          <tr><td><strong>Jupyter Notebook</strong></td><td><code>notebooks/01_Quantitative_Research_Walkthrough.ipynb</code></td><td>Interactive SQL, factor, optimizer, stat-arb, derivatives &amp; fixed-income research notebook</td></tr>
          <tr><td><strong>Google Colab</strong></td><td><code>notebooks/02_Google_Colab_One_Click_Terminal.ipynb</code></td><td>One-click cloud runner that clones repo, runs all 13 stages &amp; downloads Excel/PDF</td></tr>
          <tr><td><strong>SQL (SQLite + Postgres)</strong></td><td><code>sql/schema.sql</code>, <code>sql/postgres_warehouse.sql</code></td><td>6-table star schema, 10 CTE/window queries &amp; PostgreSQL materialized rolling-factor views</td></tr>
          <tr><td><strong>dbt</strong></td><td><code>dbt_project/</code></td><td>Staging/mart SQL Jinja models + schema data-quality tests (<code>unique</code>, <code>not_null</code>)</td></tr>
          <tr><td><strong>Apache Spark / PySpark</strong></td><td><code>spark/pyspark_factor_job.py</code></td><td>Distributed Window-function ETL computing momentum, volatility, ADV &amp; Parquet partitions</td></tr>
          <tr><td><strong>Apache Airflow</strong></td><td><code>airflow/dags/quant_pipeline_dag.py</code></td><td>Scheduled weekday post-market orchestration DAG with retries &amp; test quality gates</td></tr>
          <tr><td><strong>FastAPI REST Service</strong></td><td><code>api/main.py</code></td><td>7 typed REST endpoints + live <code>POST /api/v1/options/bsm</code> pricer with Swagger UI</td></tr>
          <tr><td><strong>Docker &amp; Compose</strong></td><td><code>Dockerfile</code>, <code>docker-compose.yml</code></td><td>Multi-service container stack (Streamlit UI + FastAPI + PostgreSQL 16 warehouse)</td></tr>
          <tr><td><strong>HTML / JS / SVG</strong></td><td><code>reports/dashboard.html</code></td><td>This 14-tab dark terminal with live Screener, SIP Planner &amp; Black-Scholes Greeks Calculator</td></tr>
          <tr><td><strong>Streamlit + Plotly</strong></td><td><code>app/streamlit_app.py</code></td><td>Optional live multi-page dashboard app for interactive team deployment</td></tr>
          <tr><td><strong>PDF Factsheet &amp; CI</strong></td><td><code>reports/institutional_fund_tearsheet.pdf</code></td><td>Automated 4-page executive tearsheet + GitHub Actions CI running 30 tests on every push</td></tr>
        </tbody>
      </table></div>
    </div>
  </section>
</main>"""
    doc = doc.replace("</main>", new_panels, 1)

    bsm_js = """
function normCdf(x) {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989423 * Math.exp(-x * x / 2);
  let p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return x > 0 ? 1 - p : p;
}
function calcBsm() {
  const S = +document.getElementById('bsm_s').value;
  const K = +document.getElementById('bsm_k').value;
  const sig = +document.getElementById('bsm_v').value / 100;
  const days = +document.getElementById('bsm_t').value;
  const r = +document.getElementById('bsm_r').value / 100;
  const T = days / 365;
  document.getElementById('bsm_ls').textContent = S;
  document.getElementById('bsm_lk').textContent = K;
  document.getElementById('bsm_lv').textContent = (sig * 100).toFixed(1) + '%';
  document.getElementById('bsm_lt').textContent = days + 'd';
  document.getElementById('bsm_lr').textContent = (r * 100).toFixed(1) + '%';
  const sq = Math.sqrt(T);
  const d1 = (Math.log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * sq);
  const d2 = d1 - sig * sq;
  const pdf = Math.exp(-0.5 * d1 * d1) / Math.sqrt(2 * Math.PI);
  const call = S * normCdf(d1) - K * Math.exp(-r * T) * normCdf(d2);
  const put = K * Math.exp(-r * T) * normCdf(-d2) - S * normCdf(-d1);
  const dc = normCdf(d1), dp = dc - 1;
  const gamma = (pdf / (S * sig * sq)) * 1e4;
  const theta = (-(S * pdf * sig) / (2 * sq) - r * K * Math.exp(-r * T) * normCdf(d2)) / 365;
  const vega = (S * pdf * sq) / 100;
  document.getElementById('bsm_cp').textContent = '₹' + call.toFixed(1);
  document.getElementById('bsm_pp').textContent = '₹' + put.toFixed(1);
  document.getElementById('bsm_dc').textContent = dc.toFixed(3);
  document.getElementById('bsm_dp').textContent = dp.toFixed(3);
  document.getElementById('bsm_gm').textContent = gamma.toFixed(2);
  document.getElementById('bsm_th').textContent = theta.toFixed(1);
  document.getElementById('bsm_vg').textContent = vega.toFixed(1);
}
calcBsm();
</script>"""
    doc = doc.replace("</script>", bsm_js, 1)
    DASHBOARD_HTML_PATH.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Asset Quantitative Intelligence Terminal")
    parser.add_argument("--live", action="store_true", help="Pull live NSE bars via yfinance before ETL")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[1/13] Generating 6-year multi-sector OHLCV, fundamentals, macro & earnings feeds...")
    raw_counts = generate_raw_market_data()
    if args.live:
        from src.live_yfinance_connector import fetch_live_nse_data
        print("       Overlaying live NSE data via yfinance:", fetch_live_nse_data())
    print("       Raw counts:", raw_counts)

    print("[2/13] Running ETL repair & loading Star-Schema SQLite warehouse...")
    etl_report = run_etl()
    print("       Audit:", etl_report["cleaning_audit"])

    print("[3/13] Executing 10 institutional SQL analytics queries...")
    sql_res = run_sql_analytics()

    print("[4/13] Computing 20+ technical, liquidity & fundamental alpha factors...")
    factor_res = compute_all_factors()

    print("[5/13] Fitting 3-state Gaussian EM market regime switching model...")
    reg_res = run_regime_detection()

    print("[6/13] Solving Ledoit-Wolf + 7 optimizers (incl. Black-Litterman, ERC, Min-CVaR)...")
    eq_rets, bm_rets, sec_meta = load_returns_matrix()
    opt_res = run_portfolio_optimization(eq_rets, sec_meta)
    print(f"       LW Shrinkage: {opt_res['shrinkage']:.4f} | Top Opt: {opt_res['summary_df'].iloc[0]['portfolio']}")

    print("[7/13] Running Risk Desk (VaR/CVaR, Euler RC, Factor OLS, Crisis Stress Tests)...")
    risk_res = run_risk_analytics(eq_rets, bm_rets, sec_meta, opt_res, factor_res["screener"])

    print("[8/13] Executing zero-lookahead Walk-Forward Backtest (5 strategies, 15 bps costs)...")
    bt_res = run_walk_forward_backtest(eq_rets, bm_rets)
    print(f"       Winner: {bt_res['leaderboard'].iloc[0]['strategy']} (CAGR={bt_res['leaderboard'].iloc[0]['cagr_pct']}%)")

    print("[9/13] Running 10,000-path Cholesky Monte Carlo, ML Alpha Lab & Anomaly Surveillance...")
    mc_res = run_monte_carlo(opt_res["mu_ann"], opt_res["cov_ann"], opt_res["portfolios"]["Black-Litterman"])
    ml_res = run_alpha_ml_lab(factor_res["panel"])
    anom_res = run_anomaly_detection(eq_rets, bm_rets)

    print("[10/13] Running Stat-Arb 190-pair Cointegration Scan & Z-Score L/S Backtest...")
    sa_res = run_stat_arb_analysis()
    print(f"        Best Pair: {sa_res['summary']['best_pair']} | Cointegrated: {sa_res['summary']['cointegrated_pairs_5pct']}")

    print("[11/13] Pricing Options Chain, Analytical Greeks, Newton-Raphson IV Smile & Payoffs...")
    opt_lab = run_options_greeks_lab()
    print(f"        Spot={opt_lab['meta']['spot_price']:.0f} | ATM IV={opt_lab['meta']['atm_iv_pct']}%")

    print("[12/13] Fitting Nelson-Siegel Yield Curve, Duration, Convexity & DV01...")
    yc_res = run_yield_curve_engine()
    print(f"        Fit RMSE={yc_res['params']['fit_rmse_bps']} bps | 10Y-2Y={yc_res['params']['spread_10y_2y_bps']:+.0f} bps")

    print("[13/13] Rendering 16 PNGs, 14-tab HTML terminal, Excel model, notebooks, PDF & IC memo...")
    generate_all_visuals(sql_res, factor_res, reg_res, opt_res, risk_res, bt_res, mc_res, ml_res, anom_res, etl_report, sec_meta)
    generate_advanced_charts(sa_res, opt_lab, yc_res)
    _inject_advanced_tabs_into_html(sa_res, opt_lab, yc_res)
    build_executive_summary(sql_res, factor_res, reg_res, opt_res, risk_res, bt_res, mc_res, ml_res, anom_res, etl_report)
    pdf_path = build_pdf_tearsheet(bt_res, risk_res, mc_res, sa_res, opt_lab, yc_res, ml_res)
    xlsx_path = build_excel_model()
    nb_paths = build_notebooks()

    elapsed = time.perf_counter() - t0
    print(f"\nCOMPLETE in {elapsed:.2f}s!")
    print(f"  HTML Terminal : reports/dashboard.html (14 interactive tabs)")
    print(f"  Excel Model   : reports/{xlsx_path.name} (8 sheets, live formulas & charts)")
    print(f"  PDF Factsheet : reports/{pdf_path.name} (4 institutional pages)")
    print(f"  Notebooks     : {[p.name for p in nb_paths]}")


if __name__ == "__main__":
    main()
