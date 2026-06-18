from __future__ import annotations

import argparse
import time

from pyspark.sql import functions as F

from common import DAYS, K, WINDOW_HOURS, build_spark, load_2024, load_zone


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q3: Borough->Borough flow (2024) using the DataFrame API.")
    p.add_argument("--trips", required=True, help="2024 path (local or hdfs://...).")
    p.add_argument("--zones", required=True, help="taxi_zone_lookup path.")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv", help="Format of --trips.")
    p.add_argument("--zone-format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark(f"q3_df_{args.format}", args.master)

    trips = load_2024(spark, args.trips, args.format).filter(
        F.col("pickup_day").isin(DAYS) & F.col("pickup_hour").isin(WINDOW_HOURS)
    )
    zones = load_zone(spark, args.zones, args.zone_format).select("LocationID", "Borough")
    pickup_zones = zones.withColumnRenamed("LocationID", "PULocationID").withColumnRenamed(
        "Borough", "PickupBorough"
    )
    dropoff_zones = zones.withColumnRenamed("LocationID", "DOLocationID").withColumnRenamed(
        "Borough", "DropoffBorough"
    )

    started = time.time()
    flow = (
        trips.join(pickup_zones, "PULocationID")
        .join(dropoff_zones, "DOLocationID")
        .filter(F.col("PickupBorough") != F.col("DropoffBorough"))
        .groupBy("PickupBorough", "DropoffBorough")
        .agg(F.count(F.lit(1)).alias("Trips"))
        .orderBy(F.col("Trips").desc())
        .limit(K)
    )
    flow.show(50, truncate=False)
    print(f"format={args.format} elapsed_sec={time.time() - started:.3f}")
    flow.explain("formatted")

    spark.stop()


if __name__ == "__main__":
    main()
