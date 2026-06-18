from __future__ import annotations

import argparse
import time

from pyspark.sql import functions as F

from common import DAYS, K, WINDOW_HOURS, build_spark, load_2024, load_zone


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q5: per-zone pickup/dropoff imbalance (2024) using the DataFrame API.")
    p.add_argument("--trips", required=True, help="2024 path (local or hdfs://...).")
    p.add_argument("--zones", required=True, help="taxi_zone_lookup path.")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv", help="Format of --trips.")
    p.add_argument("--zone-format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    p.add_argument("--no-broadcast", action="store_true", help="Disable broadcast joins (Run B).")
    p.add_argument("--aqe-off", action="store_true", help="Disable Adaptive Query Execution (Run B).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    conf = {}
    if args.no_broadcast:
        conf["spark.sql.autoBroadcastJoinThreshold"] = -1
    if args.aqe_off:
        conf["spark.sql.adaptive.enabled"] = "false"
    spark = build_spark(f"q5_df_{args.format}", args.master, conf)

    trips = load_2024(spark, args.trips, args.format).filter(
        F.col("pickup_day").isin(DAYS) & F.col("pickup_hour").isin(WINDOW_HOURS)
    )
    zones = load_zone(spark, args.zones, args.zone_format).select("LocationID", "Borough", "Zone")

    pickups = (
        trips.join(zones, trips.PULocationID == zones.LocationID)
        .groupBy("Borough", "Zone")
        .agg(F.count(F.lit(1)).alias("pickups"))
    )
    dropoffs = (
        trips.join(zones, trips.DOLocationID == zones.LocationID)
        .groupBy("Borough", "Zone")
        .agg(F.count(F.lit(1)).alias("dropoffs"))
    )

    started = time.time()
    joined = (
        pickups.join(dropoffs, ["Borough", "Zone"], "full_outer")
        .withColumn("pickups", F.coalesce("pickups", F.lit(0)))
        .withColumn("dropoffs", F.coalesce("dropoffs", F.lit(0)))
    )
    result = (
        joined.withColumn(
            "imbalance",
            F.greatest("pickups", "dropoffs")
            / F.greatest(F.lit(1), F.least("pickups", "dropoffs")),
        )
        .orderBy(F.col("imbalance").desc())
        .limit(K)
        .select("Borough", "Zone", "pickups", "dropoffs", "imbalance")
    )
    result.show(50, truncate=False)
    print(f"format={args.format} no_broadcast={args.no_broadcast} aqe_off={args.aqe_off} elapsed_sec={time.time() - started:.3f}")
    result.explain("formatted")

    spark.stop()


if __name__ == "__main__":
    main()
