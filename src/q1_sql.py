from __future__ import annotations

import argparse
import time

from common import WINDOW_HOURS, build_spark, load_2015


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q1 on the 2015 dataset using Spark SQL.")
    p.add_argument("--input", required=True, help="2015 path (local or hdfs://...).")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark(f"q1_sql_{args.format}", args.master)

    load_2015(spark, args.input, args.format).createOrReplaceTempView("trips2015")
    hours = ", ".join(str(h) for h in WINDOW_HOURS)

    a_expr = (
        "pow(sin(radians(dlat - plat) / 2), 2) + "
        "cos(radians(plat)) * cos(radians(dlat)) * pow(sin(radians(dlon - plon) / 2), 2)"
    )
    haversine = f"2 * 6371.0 * atan2(sqrt({a_expr}), sqrt(1 - ({a_expr})))"

    query = f"""
        WITH cleaned AS (
            SELECT pickup_hour,
                   (unix_timestamp(dropoff_ts) - unix_timestamp(pickup_ts)) / 60.0 AS duration_min,
                   pickup_latitude  AS plat, pickup_longitude  AS plon,
                   dropoff_latitude AS dlat, dropoff_longitude AS dlon
            FROM trips2015
            WHERE pickup_hour IN ({hours})
        ),
        valid AS (
            SELECT pickup_hour, duration_min, {haversine} AS haversine_km
            FROM cleaned
            WHERE duration_min > 0
              AND plat <> 0 AND plon <> 0 AND dlat <> 0 AND dlon <> 0
              AND plat BETWEEN -90 AND 90 AND dlat BETWEEN -90 AND 90
              AND plon BETWEEN -180 AND 180 AND dlon BETWEEN -180 AND 180
        )
        SELECT pickup_hour AS hour,
               COUNT(*) AS Trips,
               AVG(duration_min) AS AvgDurationMin,
               percentile_approx(haversine_km, 0.9) AS P90HaversineKm
        FROM valid
        GROUP BY pickup_hour
        ORDER BY pickup_hour
    """

    started = time.time()
    result = spark.sql(query)
    result.show(truncate=False)
    print(f"format={args.format} elapsed_sec={time.time() - started:.3f}")
    result.explain("formatted")

    spark.stop()


if __name__ == "__main__":
    main()
