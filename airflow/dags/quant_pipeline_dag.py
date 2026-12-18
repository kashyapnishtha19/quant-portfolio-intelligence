"""Apache Airflow DAG: Daily Quant Pipeline Orchestration.

Schedule: Weekdays after market close (17:00 IST / 11:30 UTC).
"""

from __future__ import annotations

from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.bash import BashOperator
except ImportError:
    DAG = None  # Allows syntax validation without Airflow installed

PROJECT_ROOT = "/opt/airflow/dags/quant-portfolio-intelligence"

default_args = {
    "owner": "quant-research-desk",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

if DAG is not None:
    with DAG(
        dag_id="quant_portfolio_daily_pipeline",
        default_args=default_args,
        description="End-to-end multi-asset ETL, quant modeling, Excel/PDF export & test suite",
        schedule_interval="30 11 * * 1-5",
        start_date=datetime(2025, 1, 1),
        catchup=False,
        tags=["quant", "finance", "etl", "ml"],
    ) as dag:
        t_etl = BashOperator(
            task_id="ingest_and_clean_warehouse",
            bash_command=f"cd {PROJECT_ROOT} && python -m src.generate_market_data && python -m src.etl_pipeline",
        )
        t_sql = BashOperator(
            task_id="run_sql_analytics",
            bash_command=f"cd {PROJECT_ROOT} && python -m src.sql_analytics",
        )
        t_factors = BashOperator(
            task_id="compute_alpha_factors_and_regimes",
            bash_command=f"cd {PROJECT_ROOT} && python -m src.factor_engine && python -m src.regime_detection",
        )
        t_full_report = BashOperator(
            task_id="run_optimizers_backtest_reports",
            bash_command=f"cd {PROJECT_ROOT} && python run_pipeline.py",
        )
        t_tests = BashOperator(
            task_id="validate_pipeline_quality_gates",
            bash_command=f"cd {PROJECT_ROOT} && python -m unittest discover -s tests -v",
        )

        t_etl >> [t_sql, t_factors] >> t_full_report >> t_tests
