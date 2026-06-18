from __future__ import annotations

import argparse
import time

from pyspark.sql.functions import col, dayofmonth, hour, to_timestamp

from common import (
    TS_FMT_2015,
    TS_FMT_2024,
    YELLOW_2015_SCHEMA,
    YELLOW_2024_SCHEMA,
    ZONE_SCHEMA,
    build_spark,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert a lab CSV dataset to Parquet (schema enforced).")
    p.add_argument("--dataset", required=True, choices=["2024", "2015", "zone"])
    p.add_argument("--input", required=True, help="CSV path (local or hdfs://...).")
    p.add_argument("--output", required=True, help="Parquet output path (local or hdfs://...).")
    p.add_argument("--master", help="Spark master, e.g. local[*]. Omit on the cluster.")
    p.add_argument("--timestamp-format", help="Override the pickup/dropoff timestamp format.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spark = build_spark(f"q0_csv_to_parquet_{args.dataset}", args.master)

    started = time.time()

    if args.dataset == "zone":
        df = spark.read.csv(args.input, header=True, schema=ZONE_SCHEMA)
        df.write.mode("overwrite").parquet(args.output)

    elif args.dataset == "2024":
        ts_fmt = args.timestamp_format or TS_FMT_2024
        df = spark.read.csv(args.input, header=True, schema=YELLOW_2024_SCHEMA)
        df = (
            df.withColumn("pickup_ts", to_timestamp(col("tpep_pickup_datetime"), ts_fmt))
            .withColumn("dropoff_ts", to_timestamp(col("tpep_dropoff_datetime"), ts_fmt))
            .withColumn("pickup_day", dayofmonth(col("pickup_ts")))
            .withColumn("pickup_hour", hour(col("pickup_ts")))
        )
        df.write.mode("overwrite").partitionBy("pickup_day").parquet(args.output)

    else:
        ts_fmt = args.timestamp_format or TS_FMT_2015
        df = spark.read.csv(args.input, header=True, schema=YELLOW_2015_SCHEMA)
        df = (
            df.withColumn("pickup_ts", to_timestamp(col("tpep_pickup_datetime"), ts_fmt))
            .withColumn("dropoff_ts", to_timestamp(col("tpep_dropoff_datetime"), ts_fmt))
            .withColumn("pickup_hour", hour(col("pickup_ts")))
        )
        df.write.mode("overwrite").partitionBy("pickup_hour").parquet(args.output)

    elapsed = time.time() - started
    written = spark.read.parquet(args.output)
    print(f"dataset={args.dataset} rows={written.count()} elapsed_sec={elapsed:.2f}")
    print("schema of the Parquet output:")
    written.printSchema()

    spark.stop()


if __name__ == "__main__":
    main()
