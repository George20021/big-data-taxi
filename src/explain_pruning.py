from __future__ import annotations

import argparse

from pyspark.sql import functions as F

from common import DAYS, build_spark, load_2024


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Show partition pruning on the partitioned 2024 Parquet (look for PartitionFilters).",
    )
    p.add_argument("--trips", required=True, help="2024 partitioned Parquet path.")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark("explain_pruning_2024", args.master)

    df = load_2024(spark, args.trips, "parquet").filter(F.col("pickup_day").isin(DAYS))
    aggregated = df.groupBy("pickup_day").agg(F.count(F.lit(1)).alias("Trips")).orderBy("pickup_day")

    aggregated.explain("formatted")
    aggregated.show()

    spark.stop()


if __name__ == "__main__":
    main()
