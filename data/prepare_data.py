"""Step 1: Clean raw Oct/Nov 2019 eCommerce CSVs into date-partitioned Parquet.

What this script does:
1. Reads each large CSV in chunks (1M rows at a time) so it fits easily in RAM.
2. Drops rows with missing/empty `user_session`.
3. Fills missing `brand` and `category_code` with "unknown".
4. Keeps zero-price rows and adds a boolean `is_zero_price` column.
5. Writes staged chunks grouped by `event_date` (UTC).
6. Consolidates each `event_date` partition into one Snappy Parquet file while
   removing ALL exact duplicates across the whole day (even across chunk edges).
7. Writes a separate 10% user sample using a deterministic SplitMix64 hash of
   `user_id`, keeping every user's sessions whole.
8. Saves a JSON summary with exact row counts before, removed (by reason), and after.

Note: `event_date` is stored ONLY as the Hive partition folder name
(`event_date=YYYY-MM-DD`) so AWS Athena reads it cleanly without duplicate columns.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_FILES = ("2019-Oct.csv", "2019-Nov.csv")
DEFAULT_OUT_FULL = Path("data/processed/events")
DEFAULT_OUT_SAMPLE = Path("data/sample/events")
DEFAULT_STAGE_DIR = Path("data/tmp/events_staged")
DEFAULT_SUMMARY = Path("data/cleaning_summary.json")

EXPECTED_COLUMNS = [
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
]

OUTPUT_SCHEMA = pa.schema(
    [
        ("event_time", pa.timestamp("ms")),
        ("event_type", pa.string()),
        ("product_id", pa.int64()),
        ("category_id", pa.int64()),
        ("category_code", pa.string()),
        ("brand", pa.string()),
        ("price", pa.float64()),
        ("user_id", pa.int64()),
        ("user_session", pa.string()),
        ("is_zero_price", pa.bool_()),
    ]
)

OUTPUT_COLUMNS = OUTPUT_SCHEMA.names


def stable_user_bucket(user_ids: np.ndarray, num_buckets: int = 100) -> np.ndarray:
    """Deterministic 64-bit mixing hash (SplitMix64) on user_id -> [0, num_buckets).

    Same user_id always gets the same bucket across runs, machines, and Python versions.
    """
    with np.errstate(over="ignore"):
        x = np.asarray(user_ids, dtype=np.uint64)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
        return (x % np.uint64(num_buckets)).astype(np.uint8)


def clean_chunk(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Apply Step 1 row-level cleaning rules to one DataFrame chunk.

    Returns:
        cleaned_df: DataFrame matching OUTPUT_COLUMNS (no duplicates dropped yet).
        event_dates: Series of 'YYYY-MM-DD' strings aligned with cleaned_df.
        stats: counts of raw rows and rows dropped for missing user_session.
    """
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    raw_rows = len(df)

    # Drop rows with null or blank user_session
    session_str = df["user_session"].astype("string")
    valid_session_mask = session_str.notna() & (session_str.str.strip() != "")
    removed_missing_session = int((~valid_session_mask).sum())
    df = df.loc[valid_session_mask].copy()

    # Fill missing brand and category_code with "unknown"
    df["brand"] = df["brand"].astype("string").fillna("unknown")
    df.loc[df["brand"].str.strip() == "", "brand"] = "unknown"

    df["category_code"] = df["category_code"].astype("string").fillna("unknown")
    df.loc[df["category_code"].str.strip() == "", "category_code"] = "unknown"

    # Parse UTC event_time and convert to timezone-naive UTC millisecond timestamp
    parsed_time = pd.to_datetime(
        df["event_time"].astype("string"),
        format="%Y-%m-%d %H:%M:%S UTC",
        utc=True,
    )
    event_dates = parsed_time.dt.strftime("%Y-%m-%d")
    df["event_time"] = parsed_time.dt.tz_localize(None).astype("datetime64[ms]")

    # Keep zero-price rows and flag them
    df["price"] = df["price"].astype("float64")
    df["is_zero_price"] = df["price"] == 0.0

    # Ensure consistent types
    df["event_type"] = df["event_type"].astype("string")
    df["product_id"] = df["product_id"].astype("int64")
    df["category_id"] = df["category_id"].astype("int64")
    df["user_id"] = df["user_id"].astype("int64")
    df["user_session"] = df["user_session"].astype("string")

    stats = {
        "raw_rows": raw_rows,
        "removed_missing_session": removed_missing_session,
    }
    return df[OUTPUT_COLUMNS], event_dates, stats


def _df_to_table(df: pd.DataFrame) -> pa.Table:
    """Convert cleaned DataFrame to a PyArrow Table with the exact Athena schema."""
    return pa.Table.from_pandas(df[OUTPUT_COLUMNS], schema=OUTPUT_SCHEMA, preserve_index=False)


def process_datasets(
    csv_paths: list[Path],
    out_full: Path,
    out_sample: Path,
    stage_dir: Path,
    summary_path: Path,
    chunksize: int = 1_000_000,
    sample_pct: int = 10,
) -> dict:
    """Run full two-pass chunked cleaning + exact per-day deduplication."""
    t0 = time.time()

    # Clean previous outputs so reruns are reproducible
    for d in (out_full, out_sample, stage_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    totals = {
        "raw_rows": 0,
        "removed_missing_session": 0,
        "removed_exact_duplicates": 0,
        "clean_rows": 0,
        "zero_price_rows": 0,
        "negative_price_rows": 0,
        "sample_rows": 0,
    }
    per_file_raw: dict[str, dict[str, int]] = {}
    part_counter = 0

    # Pass 1: Read CSVs in chunks and stage by event_date
    dtypes = {
        "event_time": "string",
        "event_type": "string",
        "product_id": "int64",
        "category_id": "int64",
        "category_code": "string",
        "brand": "string",
        "price": "float64",
        "user_id": "int64",
        "user_session": "string",
    }

    for csv_path in csv_paths:
        print(f"\n[Pass 1] Reading {csv_path} in chunks of {chunksize:,}...")
        file_raw = 0
        file_missing_sess = 0
        reader = pd.read_csv(
            csv_path,
            chunksize=chunksize,
            dtype=dtypes,
            usecols=EXPECTED_COLUMNS,
            low_memory=False,
        )
        for chunk_idx, chunk in enumerate(reader, start=1):
            cleaned, event_dates, stats = clean_chunk(chunk)
            file_raw += stats["raw_rows"]
            file_missing_sess += stats["removed_missing_session"]

            # Pre-dedup inside chunk to reduce disk I/O in staging
            before_chunk_dedup = len(cleaned)
            keep_mask = ~cleaned.duplicated()
            totals["removed_exact_duplicates"] += int((~keep_mask).sum())
            cleaned = cleaned.loc[keep_mask]
            event_dates = event_dates.loc[keep_mask]

            # Write one small staged file per date present in this chunk
            for event_date, group in cleaned.groupby(event_dates, sort=True):
                part_dir = stage_dir / f"event_date={event_date}"
                part_dir.mkdir(parents=True, exist_ok=True)
                part_counter += 1
                pq.write_table(
                    _df_to_table(group),
                    part_dir / f"part-{part_counter:06d}.parquet",
                    compression="snappy",
                )

            if chunk_idx % 10 == 0:
                print(
                    f"  chunk {chunk_idx:>3}: processed {file_raw:,} rows "
                    f"(dropped {file_missing_sess:,} missing session, "
                    f"{before_chunk_dedup - len(cleaned):,} dups in chunk)"
                )

        per_file_raw[csv_path.name] = {
            "raw_rows": file_raw,
            "removed_missing_session": file_missing_sess,
        }
        totals["raw_rows"] += file_raw
        totals["removed_missing_session"] += file_missing_sess
        print(f"  Finished {csv_path.name}: {file_raw:,} raw rows.")

    # Pass 2: Consolidate each date partition, remove any remaining cross-chunk dups
    print("\n[Pass 2] Consolidating date partitions and removing cross-chunk duplicates...")
    date_dirs = sorted(p for p in stage_dir.iterdir() if p.is_dir() and p.name.startswith("event_date="))
    per_date_counts: dict[str, int] = {}
    sample_users: set[int] = set()
    full_min_time = None
    full_max_time = None

    for idx, ddir in enumerate(date_dirs, start=1):
        event_date = ddir.name.split("=", 1)[1]
        tables = [pq.read_table(fp, schema=OUTPUT_SCHEMA) for fp in sorted(ddir.glob("*.parquet"))]
        day_df = pa.concat_tables(tables).to_pandas()

        before_day = len(day_df)
        day_df = day_df.drop_duplicates()
        cross_dups = before_day - len(day_df)
        totals["removed_exact_duplicates"] += cross_dups

        # Sort chronologically inside each day for neat compression & scans
        day_df = day_df.sort_values(["event_time", "user_id", "user_session"], kind="mergesort")

        totals["clean_rows"] += len(day_df)
        totals["zero_price_rows"] += int(day_df["is_zero_price"].sum())
        totals["negative_price_rows"] += int((day_df["price"] < 0).sum())
        per_date_counts[event_date] = len(day_df)

        if len(day_df) > 0:
            dmin = str(day_df["event_time"].min())
            dmax = str(day_df["event_time"].max())
            full_min_time = dmin if full_min_time is None else min(full_min_time, dmin)
            full_max_time = dmax if full_max_time is None else max(full_max_time, dmax)

        # Write full clean day file
        out_day_dir = out_full / f"event_date={event_date}"
        out_day_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(_df_to_table(day_df), out_day_dir / "data.parquet", compression="snappy")

        # Write 10% stable-hash user sample day file (separate location!)
        buckets = stable_user_bucket(day_df["user_id"].to_numpy())
        sample_df = day_df.loc[buckets < sample_pct]
        if len(sample_df) > 0:
            sample_day_dir = out_sample / f"event_date={event_date}"
            sample_day_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(_df_to_table(sample_df), sample_day_dir / "data.parquet", compression="snappy")
            totals["sample_rows"] += len(sample_df)
            sample_users.update(sample_df["user_id"].unique().tolist())

        if idx % 10 == 0 or idx == len(date_dirs):
            print(f"  [{idx:>2}/{len(date_dirs)}] {event_date}: {len(day_df):,} clean rows (cross-chunk dups removed: {cross_dups:,})")

    # Remove staging temp directory
    shutil.rmtree(stage_dir, ignore_errors=True)

    elapsed = round(time.time() - t0, 1)
    summary = {
        "input_files": [str(p) for p in csv_paths],
        "per_file_raw": per_file_raw,
        "totals": totals,
        "num_date_partitions": len(date_dirs),
        "min_event_time_utc": full_min_time,
        "max_event_time_utc": full_max_time,
        "sample_pct_target": sample_pct,
        "sample_pct_actual_rows": round(totals["sample_rows"] / totals["clean_rows"] * 100, 2)
        if totals["clean_rows"] > 0
        else 0.0,
        "sample_unique_users": len(sample_users),
        "per_date_counts": per_date_counts,
        "elapsed_seconds": elapsed,
        "outputs": {
            "full_parquet_dir": str(out_full),
            "sample_parquet_dir": str(out_sample),
        },
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Sanity invariant: raw = removed_missing_session + removed_exact_duplicates + clean_rows
    accounted = (
        totals["removed_missing_session"]
        + totals["removed_exact_duplicates"]
        + totals["clean_rows"]
    )
    assert accounted == totals["raw_rows"], (
        f"Row count mismatch! raw={totals['raw_rows']} vs accounted={accounted}"
    )

    print("\n=== CLEANING SUMMARY ===")
    print(f"Rows before (raw):            {totals['raw_rows']:,}")
    print(f"Removed (missing session):    {totals['removed_missing_session']:,}")
    print(f"Removed (exact duplicates):   {totals['removed_exact_duplicates']:,}")
    print(f"Rows after (clean full):      {totals['clean_rows']:,}")
    print(f"Zero-price rows (kept):       {totals['zero_price_rows']:,}")
    print(f"Negative-price rows (kept):   {totals['negative_price_rows']:,}")
    print(
        f"10% sample rows:              {totals['sample_rows']:,} "
        f"({summary['sample_pct_actual_rows']}% of clean rows)"
    )
    print(f"Date partitions created:      {len(date_dirs)}")
    print(f"UTC range:                    {full_min_time}  to  {full_max_time}")
    print(f"Elapsed time:                 {elapsed}s")
    print(f"Saved summary:                {summary_path}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean Oct/Nov 2019 CSVs to Parquet.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--files", nargs="+", default=list(DEFAULT_FILES))
    parser.add_argument("--out-full", type=Path, default=DEFAULT_OUT_FULL)
    parser.add_argument("--out-sample", type=Path, default=DEFAULT_OUT_SAMPLE)
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--sample-pct", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_paths = [args.raw_dir / name for name in args.files]
    for p in csv_paths:
        if not p.exists():
            raise FileNotFoundError(f"CSV file not found: {p}")
    process_datasets(
        csv_paths=csv_paths,
        out_full=args.out_full,
        out_sample=args.out_sample,
        stage_dir=args.stage_dir,
        summary_path=args.summary,
        chunksize=args.chunksize,
        sample_pct=args.sample_pct,
    )


if __name__ == "__main__":
    main()
