from __future__ import annotations

import argparse
import time

from pyspark.sql import functions as F

from common import DAYS, WINDOW_HOURS, build_spark, load_2024, load_zone


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Part 1B: optimizer study - join a small lookup with the 2024 dataset and inspect the join strategy.",
    )
    p.add_argument("--trips", required=True, help="2024 path (local or hdfs://...).")
    p.add_argument("--zones", required=True, help="taxi_zone_lookup path.")
    p.add_argument("--format", choices=["csv", "parquet"], default="parquet", help="Format of --trips.")
    p.add_argument("--zone-format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--limit", type=int, default=50, help="Rows kept from the lookup table.")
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
    spark = build_spark(f"q1b_optimizer_{args.format}", args.master, conf)

    trips = load_2024(spark, args.trips, args.format).filter(
        F.col("pickup_day").isin(DAYS) & F.col("pickup_hour").isin(WINDOW_HOURS)
    )
    small_zones = load_zone(spark, args.zones, args.zone_format).limit(args.limit)

    joined = trips.join(small_zones, trips.PULocationID == small_zones.LocationID).select(
        "PULocationID", "Borough", "Zone", "service_zone"
    )

    print(f"no_broadcast={args.no_broadcast} aqe_off={args.aqe_off} limit={args.limit}")
    joined.explain("formatted")

    started = time.time()
    count = joined.count()
    print(f"joined_rows={count} elapsed_sec={time.time() - started:.3f}")

    spark.stop()


if __name__ == "__main__":
    main()
