from __future__ import annotations

import argparse
import time

from common import K, WINDOW_HOURS, build_spark, load_2015


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q2 on the 2015 dataset using Spark SQL (window functions).")
    p.add_argument("--input", required=True, help="2015 path (local or hdfs://...).")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark(f"q2_sql_{args.format}", args.master)

    load_2015(spark, args.input, args.format).createOrReplaceTempView("trips2015")
    hours = ", ".join(str(h) for h in WINDOW_HOURS)

    query = f"""
        WITH filtered AS (
            SELECT VendorID,
                   pickup_date AS date,
                   tip_amount / trip_distance AS tip_per_mile
            FROM trips2015
            WHERE pickup_hour IN ({hours})
              AND trip_distance > 0
              AND fare_amount > 0
        ),
        per_day AS (
            SELECT VendorID, date, AVG(tip_per_mile) AS avg_tip_per_mile
            FROM filtered
            GROUP BY VendorID, date
        ),
        ranked AS (
            SELECT VendorID, date, avg_tip_per_mile,
                   ROW_NUMBER() OVER (PARTITION BY VendorID ORDER BY avg_tip_per_mile DESC) AS rn
            FROM per_day
        )
        SELECT VendorID, date, avg_tip_per_mile
        FROM ranked
        WHERE rn <= {K}
        ORDER BY VendorID, rn
    """

    started = time.time()
    result = spark.sql(query)
    result.show(50, truncate=False)
    print(f"format={args.format} elapsed_sec={time.time() - started:.3f}")
    result.explain("formatted")

    spark.stop()


if __name__ == "__main__":
    main()
