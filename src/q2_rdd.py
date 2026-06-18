from __future__ import annotations

import argparse
import time

from common import K, WINDOW_HOURS, build_spark

WINDOW = set(WINDOW_HOURS)


def parse_line(line: str):
    parts = line.split(",")
    if len(parts) < 19 or parts[0] == "VendorID":
        return None
    try:
        hour = int(parts[1][11:13])
        if hour not in WINDOW:
            return None
        trip_distance = float(parts[4])
        fare_amount = float(parts[12])
        tip_amount = float(parts[15])
        if trip_distance <= 0 or fare_amount <= 0:
            return None
        vendor = int(parts[0])
        date = parts[1][:10]
        return ((vendor, date), (tip_amount / trip_distance, 1))
    except (ValueError, IndexError):
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q2 on the 2015 dataset using the RDD API.")
    p.add_argument("--input", required=True, help="2015 CSV path (local or hdfs://...).")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark("q2_rdd", args.master)
    sc = spark.sparkContext

    started = time.time()
    sums = (
        sc.textFile(args.input)
        .map(parse_line)
        .filter(lambda x: x is not None)
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
    )
    per_vendor = sums.map(lambda kv: (kv[0][0], (kv[0][1], kv[1][0] / kv[1][1])))
    topk = per_vendor.groupByKey().flatMap(
        lambda kv: [
            (kv[0], date, avg)
            for date, avg in sorted(kv[1], key=lambda x: -x[1])[:K]
        ]
    )
    results = sorted(topk.collect(), key=lambda r: (r[0], -r[2]))
    elapsed = time.time() - started

    print(f"K={K} hours={sorted(WINDOW)}")
    print("VendorID  date  avg_tip_per_mile")
    for vendor, date, avg in results:
        print(vendor, date, avg)
    print(f"elapsed_sec={elapsed:.3f}")

    spark.stop()


if __name__ == "__main__":
    main()
