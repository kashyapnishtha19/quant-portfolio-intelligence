"""Distributed Big-Data Factor Engineering Job (Apache Spark / PySpark).

Scales rolling momentum, realized volatility, ADV & volume Z-score computations
across millions of tick/daily market bars in a distributed Spark cluster.

Run:
    spark-submit spark/pyspark_factor_job.py
"""

from __future__ import annotations


def run_spark_factor_pipeline(
    input_path: str = "data/raw/daily_prices.csv",
    output_path: str = "data/processed/spark_factor_mart_parquet",
) -> None:
    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F

    spark = (
        SparkSession.builder
        .appName("QuantPortfolioFactorPipeline")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    df = (
        spark.read.option("header", True).option("inferSchema", True).csv(input_path)
        .filter((F.col("close_price") > 0) & (F.col("volume") >= 0))
        .dropDuplicates(["trade_date", "ticker"])
    )

    w_ticker = Window.partitionBy("ticker").orderBy("trade_date")
    w_20d = w_ticker.rowsBetween(-20, -1)
    w_21d = w_ticker.rowsBetween(-20, 0)

    factors = (
        df.withColumn("prev_close", F.lag("close_price", 1).over(w_ticker))
        .withColumn("daily_return", (F.col("close_price") / F.col("prev_close")) - 1.0)
        .withColumn("ret_21d_pct", ((F.col("close_price") / F.lag("close_price", 21).over(w_ticker)) - 1.0) * 100.0)
        .withColumn("ret_63d_pct", ((F.col("close_price") / F.lag("close_price", 63).over(w_ticker)) - 1.0) * 100.0)
        .withColumn("vol_21d_ann_pct", F.stddev("daily_return").over(w_21d) * F.sqrt(F.lit(252.0)) * 100.0)
        .withColumn("adv_20d", F.avg("volume").over(w_20d))
        .withColumn("volume_ratio_20d", F.col("volume") / F.when(F.col("adv_20d") > 0, F.col("adv_20d")))
        .withColumn("turnover_cr", (F.col("close_price") * F.col("volume")) / 1e7)
    )

    factors.write.mode("overwrite").partitionBy("ticker").parquet(output_path)
    spark.stop()


if __name__ == "__main__":
    run_spark_factor_pipeline()
