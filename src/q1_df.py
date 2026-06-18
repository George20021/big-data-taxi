from __future__ import annotations

import argparse
import time

from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from common import (
    TS_FMT_2015,
    WINDOW_HOURS,
    YELLOW_2015_SCHEMA,
    build_spark,
    haversine_km,
)


def load(spark, path: str, fmt: str):
    if fmt == "parquet":
        return spark.read.parquet(path)
    df = spark.read.csv(path, header=True, schema=YELLOW_2015_SCHEMA)
    return (
        df.withColumn("pickup_ts", F.to_timestamp("tpep_pickup_datetime", TS_FMT_2015))
        .withColumn("dropoff_ts", F.to_timestamp("tpep_dropoff_datetime", TS_FMT_2015))
        .withColumn("pickup_hour", F.hour("pickup_ts"))
    )


def haversine_builtin(plat, plon, dlat, dlon):
    r = F.lit(6371.0)
    phi1, phi2 = F.radians(plat), F.radians(dlat)
    dphi = F.radians(dlat - plat)
    dlambda = F.radians(dlon - plon)
    a = F.pow(F.sin(dphi / 2.0), 2) + F.cos(phi1) * F.cos(phi2) * F.pow(F.sin(dlambda / 2.0), 2)
    return F.lit(2.0) * r * F.atan2(F.sqrt(a), F.sqrt(F.lit(1.0) - a))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Q1 on the 2015 dataset using the DataFrame API.")
    p.add_argument("--input", required=True, help="2015 path (local or hdfs://...).")
    p.add_argument("--format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--udf", action="store_true", help="Compute Haversine with a Python UDF.")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    label = "udf" if args.udf else "noudf"
    spark = build_spark(f"q1_df_{label}_{args.format}", args.master)

    df = load(spark, args.input, args.format)
    df = df.filter(F.col("pickup_hour").isin(WINDOW_HOURS))
    df = df.withColumn(
        "duration_min",
        (F.col("dropoff_ts").cast("long") - F.col("pickup_ts").cast("long")) / 60.0,
    ).filter(F.col("duration_min") > 0)

    valid = (
        (F.col("pickup_longitude") != 0)
        & (F.col("pickup_latitude") != 0)
        & (F.col("dropoff_longitude") != 0)
        & (F.col("dropoff_latitude") != 0)
        & F.col("pickup_latitude").between(-90, 90)
        & F.col("dropoff_latitude").between(-90, 90)
        & F.col("pickup_longitude").between(-180, 180)
        & F.col("dropoff_longitude").between(-180, 180)
    )
    df = df.filter(valid)

    if args.udf:
        haversine_udf = F.udf(haversine_km, DoubleType())
        df = df.withColumn(
            "haversine_km",
            haversine_udf("pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"),
        )
    else:
        df = df.withColumn(
            "haversine_km",
            haversine_builtin(
                F.col("pickup_latitude"),
                F.col("pickup_longitude"),
                F.col("dropoff_latitude"),
                F.col("dropoff_longitude"),
            ),
        )

    started = time.time()
    result = (
        df.groupBy("pickup_hour")
        .agg(
            F.count(F.lit(1)).alias("Trips"),
            F.avg("duration_min").alias("AvgDurationMin"),
            F.expr("percentile_approx(haversine_km, 0.9)").alias("P90HaversineKm"),
        )
        .orderBy("pickup_hour")
    )
    result.show()
    print(f"mode={label} format={args.format} elapsed_sec={time.time() - started:.3f}")
    result.explain("formatted")

    spark.stop()


if __name__ == "__main__":
    main()
