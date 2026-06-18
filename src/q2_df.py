from __future__ import annotations

import argparse
import time

from pyspark.sql import Window
from pyspark.sql import functions as F

from common import K, WINDOW_HOURS, build_spark, load_2015


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q2 on the 2015 dataset using the DataFrame API.")
    p.add_argument("--input", required=True, help="2015 path (local or hdfs://...).")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark(f"q2_df_{args.format}", args.master)

    df = load_2015(spark, args.input, args.format)
    df = df.filter(F.col("pickup_hour").isin(WINDOW_HOURS)).filter(
        (F.col("trip_distance") > 0) & (F.col("fare_amount") > 0)
    )
    df = df.withColumn("tip_per_mile", F.col("tip_amount") / F.col("trip_distance"))

    started = time.time()
    per_day = df.groupBy("VendorID", "pickup_date").agg(
        F.avg("tip_per_mile").alias("avg_tip_per_mile")
    )
    ranked = per_day.withColumn(
        "rn",
        F.row_number().over(
            Window.partitionBy("VendorID").orderBy(F.col("avg_tip_per_mile").desc())
        ),
    )
    result = (
        ranked.filter(F.col("rn") <= K)
        .orderBy("VendorID", "rn")
        .select("VendorID", F.col("pickup_date").alias("date"), "avg_tip_per_mile")
    )
    result.show(50, truncate=False)
    print(f"format={args.format} elapsed_sec={time.time() - started:.3f}")
    result.explain("formatted")

    spark.stop()


if __name__ == "__main__":
    main()
