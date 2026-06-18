from __future__ import annotations

import argparse
import time

from pyspark.sql import functions as F

from common import DAYS, WINDOW_HOURS, build_spark, load_2024, load_zone


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q6: revenue/congestion share per (VendorID, service_zone) (2024).")
    p.add_argument("--trips", required=True, help="2024 path (local or hdfs://...).")
    p.add_argument("--zones", required=True, help="taxi_zone_lookup path.")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv", help="Format of --trips.")
    p.add_argument("--zone-format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--master", help="Spark master, e.g. local[*] or local-cluster[2,4,8192].")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark(f"q6_df_{args.format}", args.master)

    trips = load_2024(spark, args.trips, args.format).filter(
        F.col("pickup_day").isin(DAYS) & F.col("pickup_hour").isin(WINDOW_HOURS)
    )
    zones = load_zone(spark, args.zones, args.zone_format).select("LocationID", "service_zone")

    started = time.time()
    joined = trips.join(zones, trips.PULocationID == zones.LocationID)
    congestion_airport = F.coalesce(F.col("congestion_surcharge"), F.lit(0.0)) + F.coalesce(
        F.col("Airport_fee"), F.lit(0.0)
    )
    grouped = joined.groupBy("VendorID", "service_zone").agg(
        F.count(F.lit(1)).alias("Trips"),
        F.sum("total_amount").alias("TotalRevenue"),
        F.sum(congestion_airport).alias("CongestionAirport"),
    )
    result = (
        grouped.withColumn(
            "Share",
            F.when(F.col("TotalRevenue") > 0, F.col("CongestionAirport") / F.col("TotalRevenue")),
        )
        .withColumn("AvgRevenuePerTrip", F.col("TotalRevenue") / F.col("Trips"))
        .orderBy("VendorID", "service_zone")
    )
    result.show(50, truncate=False)
    print(f"format={args.format} master={args.master} elapsed_sec={time.time() - started:.3f}")
    result.explain("formatted")

    spark.stop()


if __name__ == "__main__":
    main()
