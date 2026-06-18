from __future__ import annotations

import argparse
import time

from common import DAYS, WINDOW_HOURS, build_spark, load_2024, load_zone


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q4: stats per pickup borough (2024) using Spark SQL.")
    p.add_argument("--trips", required=True, help="2024 path (local or hdfs://...).")
    p.add_argument("--zones", required=True, help="taxi_zone_lookup path.")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv", help="Format of --trips.")
    p.add_argument("--zone-format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark(f"q4_sql_{args.format}", args.master)

    load_2024(spark, args.trips, args.format).createOrReplaceTempView("trips2024")
    load_zone(spark, args.zones, args.zone_format).createOrReplaceTempView("zones")
    days = ", ".join(str(d) for d in DAYS)
    hours = ", ".join(str(h) for h in WINDOW_HOURS)

    query = f"""
        SELECT z.Borough AS PickupBorough,
               COUNT(*) AS Trips,
               AVG(CASE WHEN t.payment_type = 1 THEN 1.0 ELSE 0.0 END) AS card_share,
               AVG(CASE WHEN t.payment_type = 1 AND t.fare_amount > 0
                        THEN t.tip_amount / t.fare_amount END) AS avg_tip_rate_card
        FROM trips2024 t
        JOIN zones z ON t.PULocationID = z.LocationID
        WHERE t.pickup_day IN ({days})
          AND t.pickup_hour IN ({hours})
        GROUP BY z.Borough
        ORDER BY avg_tip_rate_card DESC
    """

    started = time.time()
    result = spark.sql(query)
    result.show(50, truncate=False)
    print(f"format={args.format} elapsed_sec={time.time() - started:.3f}")
    result.explain("formatted")

    spark.stop()


if __name__ == "__main__":
    main()
