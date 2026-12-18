"""Centralized configuration for the Quantitative Portfolio Intelligence Terminal."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = PROCESSED_DIR / "quant_warehouse.db"

SQL_DIR = BASE_DIR / "sql"
SCHEMA_SQL = SQL_DIR / "schema.sql"
ANALYTICS_SQL = SQL_DIR / "analytics_queries.sql"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXEC_SUMMARY_PATH = REPORTS_DIR / "executive_summary.md"
DASHBOARD_HTML_PATH = REPORTS_DIR / "dashboard.html"

# Simulation & institutional assumptions
RANDOM_SEED = 2026
START_DATE = "2021-01-01"
END_DATE = "2026-12-18"
BENCHMARK_TICKER = "NIFTY50"
RISK_FREE_ANNUAL = 0.068          # 6.8% Indian 10Y G-Sec yield proxy
TRADING_DAYS_YEAR = 252
TX_COST_BPS = 15.0                # 15 bps one-way (brokerage + STT + slippage)
MC_SIMULATIONS = 10000
MC_HORIZON_YEARS = 5
MAX_WEIGHT_CAP = 0.20             # 20% single-stock concentration cap

# Institutional equity universe (20 liquid multi-sector large/mid-caps)
UNIVERSE_META = [
    ("TCS", "Tata Consultancy Services", "IT", 14.8, 0.92, 0.14),
    ("INFY", "Infosys Ltd", "IT", 7.1, 1.01, 0.15),
    ("HCLTECH", "HCL Technologies", "IT", 4.4, 0.95, 0.16),
    ("WIPRO", "Wipro Ltd", "IT", 2.9, 1.08, 0.10),
    ("HDFCBANK", "HDFC Bank", "Banking", 13.5, 1.06, 0.13),
    ("ICICIBANK", "ICICI Bank", "Banking", 9.2, 1.14, 0.18),
    ("SBIN", "State Bank of India", "Banking", 7.4, 1.28, 0.16),
    ("KOTAKBANK", "Kotak Mahindra Bank", "Banking", 3.9, 0.97, 0.12),
    ("HINDUNILVR", "Hindustan Unilever", "FMCG", 5.8, 0.54, 0.09),
    ("ITC", "ITC Ltd", "FMCG", 5.5, 0.62, 0.15),
    ("NESTLEIND", "Nestle India", "FMCG", 2.4, 0.48, 0.12),
    ("SUNPHARMA", "Sun Pharmaceutical", "Pharma", 4.3, 0.68, 0.17),
    ("DRREDDY", "Dr. Reddy's Labs", "Pharma", 1.2, 0.64, 0.13),
    ("CIPLA", "Cipla Ltd", "Pharma", 1.4, 0.60, 0.14),
    ("RELIANCE", "Reliance Industries", "Energy", 19.6, 1.10, 0.14),
    ("ONGC", "Oil & Natural Gas Corp", "Energy", 3.4, 1.18, 0.15),
    ("NTPC", "NTPC Ltd", "Energy", 3.8, 0.88, 0.16),
    ("MARUTI", "Maruti Suzuki", "Auto", 3.9, 0.96, 0.15),
    ("TATAMOTORS", "Tata Motors", "Auto", 3.3, 1.38, 0.21),
    ("LT", "Larsen & Toubro", "Infra", 4.9, 1.12, 0.17),
]

SECTOR_COLORS = {
    "IT": "#38BDF8",
    "Banking": "#34D399",
    "FMCG": "#FBBF24",
    "Pharma": "#A78BFA",
    "Energy": "#FB923C",
    "Auto": "#F87171",
    "Infra": "#2DD4BF",
}

PALETTE = {
    "primary": "#0B1F3A",
    "secondary": "#1E6091",
    "accent": "#F59E0B",
    "success": "#10B981",
    "danger": "#EF4444",
    "purple": "#7C3AED",
    "cyan": "#06B6D4",
    "muted": "#64748B",
    "grid": "#E2E8F0",
}


def ensure_directories() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
