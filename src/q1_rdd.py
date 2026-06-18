from __future__ import annotations

import argparse
import math
import time
from datetime import datetime

from common import WINDOW_HOURS, build_spark, coords_valid, haversine_km

WINDOW = set(WINDOW_HOURS)


def parse_line(line: str):
    parts = line.split(",")
    if len(parts) < 19 or parts[0] == "VendorID":
        return None
    try:
        pickup = datetime.strptime(parts[1], "%Y-%m-%d %H:%M:%S")
        dropoff = datetime.strptime(parts[2], "%Y-%m-%d %H:%M:%S")
        hour = pickup.hour
        if hour not in WINDOW:
            return None
        duration_min = (dropoff - pickup).total_seconds() / 60.0
        if duration_min <= 0:
            return None
        plon, plat = float(parts[5]), float(parts[6])
        dlon, dlat = float(parts[9]), float(parts[10])
        if not coords_valid(plat, plon, dlat, dlon):
            return None
        return (hour, (duration_min, haversine_km(plat, plon, dlat, dlon)))
    except (ValueError, IndexError):
        return None


def nearest_rank_p90(distances: list[float]) -> float:
    distances.sort()
    index = max(0, math.ceil(0.90 * len(distances)) - 1)
    return distances[index]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q1 on the 2015 dataset using the RDD API (MapReduce).")
    p.add_argument("--input", required=True, help="2015 CSV path (local or hdfs://...).")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark("q1_rdd", args.master)
    sc = spark.sparkContext

    base = sc.textFile(args.input).map(parse_line).filter(lambda x: x is not None).cache()

    started = time.time()
    counts = (
        base.mapValues(lambda v: (1, v[0]))
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
    )
    p90 = base.map(lambda kv: (kv[0], kv[1][1])).groupByKey().mapValues(
        lambda it: nearest_rank_p90(list(it))
    )

    counts_map = dict(counts.collect())
    p90_map = dict(p90.collect())
    rows = []
    for hour in sorted(WINDOW):
        if hour in counts_map:
            trips, sum_duration = counts_map[hour]
            rows.append((hour, trips, sum_duration / trips, p90_map.get(hour)))
    elapsed_cold = time.time() - started

    print(f"personalization: hours={sorted(WINDOW)}")
    print("hour  Trips  AvgDurationMin  P90HaversineKm")
    for hour, trips, avg_duration, p90_value in rows:
        print(hour, trips, avg_duration, p90_value)
    print(f"elapsed_sec_cold={elapsed_cold:.3f}")

    started_warm = time.time()
    counts.count()
    p90.count()
    print(f"elapsed_sec_warm={time.time() - started_warm:.3f}")

    spark.stop()


if __name__ == "__main__":
    main()
