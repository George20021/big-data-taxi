import argparse
from common import build_spark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--format", default="parquet")
    parser.add_argument("--cols", default=None)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--master", default=None)
    args = parser.parse_args()

    spark = build_spark("peek", args.master)
    df = spark.read.format(args.format).load(args.input)
    df.printSchema()
    if args.cols:
        df = df.select(*[c.strip() for c in args.cols.split(",")])
    df.show(args.n, truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
