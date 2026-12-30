"""Quick inspection script for a sample of the October 2019 CSV.

Reads only the first N rows (default: 500,000) so it runs fast and uses
very little RAM, checking schema, missing values, duplicates, and zero prices.
"""

from pathlib import Path
import pandas as pd

CSV_PATH = Path("data/raw/2019-Oct.csv")
SAMPLE_ROWS = 500_000


def main() -> None:
    print(f"Reading first {SAMPLE_ROWS:,} rows from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH, nrows=SAMPLE_ROWS)

    print("\n=== SHAPE & COLUMNS ===")
    print(f"Rows: {len(df):,}, Columns: {len(df.columns)}")
    print(df.dtypes.to_string())

    print("\n=== FIRST 5 ROWS ===")
    print(df.head(5).to_string())

    print("\n=== MISSING VALUES ===")
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    summary = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    print(summary.to_string())

    print("\n=== DUPLICATES ===")
    exact_dups = int(df.duplicated().sum())
    print(f"Exact duplicate rows: {exact_dups:,} ({exact_dups / len(df) * 100:.2f}%)")

    print("\n=== EVENT TYPES ===")
    print(df["event_type"].value_counts(dropna=False).to_string())

    print("\n=== PRICE CHECK ===")
    zero_price = int((df["price"] == 0).sum())
    neg_price = int((df["price"] < 0).sum())
    print(f"Zero price rows:     {zero_price:,} ({zero_price / len(df) * 100:.2f}%)")
    print(f"Negative price rows: {neg_price:,} ({neg_price / len(df) * 100:.2f}%)")
    print(f"Min / Median / Max price: {df['price'].min():.2f} / {df['price'].median():.2f} / {df['price'].max():.2f}")

    print("\n=== DATE RANGE IN SAMPLE ===")
    print(f"Min event_time: {df['event_time'].min()}")
    print(f"Max event_time: {df['event_time'].max()}")

    print("\n=== USERS & SESSIONS IN SAMPLE ===")
    print(f"Unique user_id:      {df['user_id'].nunique():,}")
    print(f"Unique user_session: {df['user_session'].nunique():,}")
    print(f"Rows with null session: {int(df['user_session'].isna().sum()):,}")


if __name__ == "__main__":
    main()
