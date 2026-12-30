"""Unit tests for Step 1 data cleaning (data/prepare_data.py)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.prepare_data import OUTPUT_COLUMNS, clean_chunk, process_datasets, stable_user_bucket


def test_stable_user_bucket_is_deterministic_and_balanced():
    user_ids = np.arange(500_000_000, 500_010_000, dtype=np.int64)
    b1 = stable_user_bucket(user_ids)
    b2 = stable_user_bucket(user_ids)
    assert np.array_equal(b1, b2)
    assert b1.min() >= 0 and b1.max() < 100
    # Roughly 10% should fall in buckets 0..9 (allow generous margin for 10k users)
    share = (b1 < 10).mean()
    assert 0.08 < share < 0.12


def test_clean_chunk_rules():
    raw = pd.DataFrame(
        [
            {
                "event_time": "2019-10-01 00:00:01 UTC",
                "event_type": "view",
                "product_id": 1,
                "category_id": 100,
                "category_code": None,
                "brand": None,
                "price": 0.0,
                "user_id": 42,
                "user_session": "sess-1",
            },
            {
                "event_time": "2019-10-01 00:00:02 UTC",
                "event_type": "view",
                "product_id": 2,
                "category_id": 100,
                "category_code": "electronics.phone",
                "brand": "acme",
                "price": 199.99,
                "user_id": 43,
                "user_session": None,  # should be dropped
            },
            {
                "event_time": "2019-10-01 00:00:03 UTC",
                "event_type": "purchase",
                "product_id": 3,
                "category_id": 200,
                "category_code": " ",
                "brand": "",
                "price": 50.0,
                "user_id": 44,
                "user_session": "   ",  # should be dropped
            },
        ]
    )

    cleaned, dates, stats = clean_chunk(raw)
    assert list(cleaned.columns) == OUTPUT_COLUMNS
    assert stats == {"raw_rows": 3, "removed_missing_session": 2}
    assert len(cleaned) == 1
    assert dates.iloc[0] == "2019-10-01"
    assert cleaned["brand"].iloc[0] == "unknown"
    assert cleaned["category_code"].iloc[0] == "unknown"
    assert bool(cleaned["is_zero_price"].iloc[0]) is True


def test_process_datasets_deduplicates_across_chunks(tmp_path: Path):
    csv_path = tmp_path / "mini.csv"
    rows = [
        # Duplicate pair split across chunk boundary (chunksize=2)
        ("2019-10-01 00:00:01 UTC", "view", 1, 10, "", "", 0.0, 101, "s1"),
        ("2019-10-01 00:00:02 UTC", "view", 2, 10, "cat.a", "b1", 10.0, 102, "s2"),
        ("2019-10-01 00:00:01 UTC", "view", 1, 10, "", "", 0.0, 101, "s1"),  # cross-chunk dup
        ("2019-10-02 01:00:00 UTC", "purchase", 3, 20, "cat.b", "b2", 25.5, 103, ""),  # missing session
    ]
    df = pd.DataFrame(rows, columns=[
        "event_time", "event_type", "product_id", "category_id",
        "category_code", "brand", "price", "user_id", "user_session",
    ])
    df.to_csv(csv_path, index=False)

    summary = process_datasets(
        csv_paths=[csv_path],
        out_full=tmp_path / "full",
        out_sample=tmp_path / "sample",
        stage_dir=tmp_path / "stage",
        summary_path=tmp_path / "summary.json",
        chunksize=2,
        sample_pct=10,
    )

    assert summary["totals"]["raw_rows"] == 4
    assert summary["totals"]["removed_missing_session"] == 1
    assert summary["totals"]["removed_exact_duplicates"] == 1
    assert summary["totals"]["clean_rows"] == 2
    assert summary["totals"]["zero_price_rows"] == 1

    # Verify event_date partition folder exists and column is NOT duplicated inside parquet
    part_file = tmp_path / "full" / "event_date=2019-10-01" / "data.parquet"
    assert part_file.exists()
    table = pq.read_table(part_file)
    assert table.num_rows == 2
    assert "event_date" not in table.column_names
    assert "is_zero_price" in table.column_names
