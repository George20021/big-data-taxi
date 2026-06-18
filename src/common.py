from __future__ import annotations

import math
import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

AM = 2121060
H = AM % 24
L = 4
D = (AM % 25) + 1
K = (AM % 11) + 10
WINDOW_HOURS = [(H + i) % 24 for i in range(L)]
DAYS = [D + i for i in range(3) if (D + i) <= 28]

HDFS_NN = "hdfs://hdfs-namenode.default.svc.cluster.local:9000"
DATA_DIR = f"{HDFS_NN}/data"
USER_DATA = f"{HDFS_NN}/user/georgpapadopoulos/data"
PARQUET_DIR = f"{USER_DATA}/parquet_v2"

TS_FMT_2024 = "yyyy-MM-dd'T'HH:mm:ss.SSS"
TS_FMT_2015 = "yyyy-MM-dd HH:mm:ss"


YELLOW_2024_SCHEMA = StructType([
    StructField("VendorID", IntegerType()),
    StructField("tpep_pickup_datetime", StringType()),
    StructField("tpep_dropoff_datetime", StringType()),
    StructField("passenger_count", IntegerType()),
    StructField("trip_distance", DoubleType()),
    StructField("RatecodeID", IntegerType()),
    StructField("store_and_fwd_flag", StringType()),
    StructField("PULocationID", IntegerType()),
    StructField("DOLocationID", IntegerType()),
    StructField("payment_type", IntegerType()),
    StructField("fare_amount", DoubleType()),
    StructField("extra", DoubleType()),
    StructField("mta_tax", DoubleType()),
    StructField("tip_amount", DoubleType()),
    StructField("tolls_amount", DoubleType()),
    StructField("improvement_surcharge", DoubleType()),
    StructField("total_amount", DoubleType()),
    StructField("congestion_surcharge", DoubleType()),
    StructField("Airport_fee", DoubleType()),
])

YELLOW_2015_SCHEMA = StructType([
    StructField("VendorID", IntegerType()),
    StructField("tpep_pickup_datetime", StringType()),
    StructField("tpep_dropoff_datetime", StringType()),
    StructField("passenger_count", IntegerType()),
    StructField("trip_distance", DoubleType()),
    StructField("pickup_longitude", DoubleType()),
    StructField("pickup_latitude", DoubleType()),
    StructField("RateCodeID", IntegerType()),
    StructField("store_and_fwd_flag", StringType()),
    StructField("dropoff_longitude", DoubleType()),
    StructField("dropoff_latitude", DoubleType()),
    StructField("payment_type", IntegerType()),
    StructField("fare_amount", DoubleType()),
    StructField("extra", DoubleType()),
    StructField("mta_tax", DoubleType()),
    StructField("tip_amount", DoubleType()),
    StructField("tolls_amount", DoubleType()),
    StructField("improvement_surcharge", DoubleType()),
    StructField("total_amount", DoubleType()),
])

ZONE_SCHEMA = StructType([
    StructField("LocationID", IntegerType()),
    StructField("Borough", StringType()),
    StructField("Zone", StringType()),
    StructField("service_zone", StringType()),
])


def build_spark(app_name: str, master: str | None = None, conf: dict | None = None) -> SparkSession:
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)
    builder = builder.config("spark.sql.session.timeZone", "America/New_York")
    for key, value in (conf or {}).items():
        builder = builder.config(key, str(value))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def coords_valid(plat: float, plon: float, dlat: float, dlon: float) -> bool:
    if plat == 0.0 or plon == 0.0 or dlat == 0.0 or dlon == 0.0:
        return False
    return (
        -90.0 <= plat <= 90.0
        and -90.0 <= dlat <= 90.0
        and -180.0 <= plon <= 180.0
        and -180.0 <= dlon <= 180.0
    )


def load_2015(spark, path: str, fmt: str):
    if fmt == "parquet":
        df = spark.read.parquet(path)
    else:
        df = spark.read.csv(path, header=True, schema=YELLOW_2015_SCHEMA)
        df = df.withColumn(
            "pickup_ts", F.to_timestamp("tpep_pickup_datetime", TS_FMT_2015)
        ).withColumn("dropoff_ts", F.to_timestamp("tpep_dropoff_datetime", TS_FMT_2015))
    return df.withColumn("pickup_hour", F.hour("pickup_ts")).withColumn(
        "pickup_date", F.to_date("pickup_ts")
    )


def load_2024(spark, path: str, fmt: str):
    if fmt == "parquet":
        return spark.read.parquet(path)
    df = spark.read.csv(path, header=True, schema=YELLOW_2024_SCHEMA)
    df = df.withColumn(
        "pickup_ts", F.to_timestamp("tpep_pickup_datetime", TS_FMT_2024)
    ).withColumn("dropoff_ts", F.to_timestamp("tpep_dropoff_datetime", TS_FMT_2024))
    return df.withColumn("pickup_day", F.dayofmonth("pickup_ts")).withColumn(
        "pickup_hour", F.hour("pickup_ts")
    )


def load_zone(spark, path: str, fmt: str = "csv"):
    if fmt == "parquet":
        return spark.read.parquet(path)
    return spark.read.csv(path, header=True, schema=ZONE_SCHEMA)
