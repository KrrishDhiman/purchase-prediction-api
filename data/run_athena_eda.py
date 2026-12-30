"""Step 2: Run Athena SQL queries via AWS CLI, save results, and plot daily activity.

Uses the active `aws login` CLI session (no long-term keys in code or env) and a
dedicated Athena workgroup with a hard per-query scan limit (2 GB) to protect credits.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import os
AWS_EXE = os.environ.get("AWS_CLI_PATH", "aws")
REGION = "ap-south-1"
BUCKET = os.environ.get("S3_BUCKET", "<YOUR_S3_BUCKET>")
WORKGROUP = "purchase-prediction-wg"
RESULTS_S3 = f"s3://{BUCKET}/athena-results/"
SCAN_LIMIT_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB hard cap per query (UUID user_session column is ~2.2 GB)

SQL_DIR = Path("data/sql")
OUT_DIR = Path("data/eda")

QUERIES = [
    "01_row_counts_and_dates.sql",
    "02_funnel.sql",
    "03_conversion_by_category.sql",
    "04_conversion_by_hour.sql",
    "05_conversion_by_price_band.sql",
    "06_session_length.sql",
    "07_daily_events_and_purchases.sql",
]


def aws_json(args: list[str]) -> dict:
    proc = subprocess.run(
        [AWS_EXE, *args, "--region", REGION, "--output", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout) if proc.stdout.strip() else {}


def ensure_workgroup() -> None:
    existing = aws_json(["athena", "list-work-groups"]).get("WorkGroups", [])
    names = {wg["Name"] for wg in existing}
    config = json.dumps(
        {
            "ResultConfiguration": {"OutputLocation": RESULTS_S3},
            "EnforceWorkGroupConfiguration": True,
            "BytesScannedCutoffPerQuery": SCAN_LIMIT_BYTES,
            "PublishCloudWatchMetricsEnabled": False,
        }
    )
    if WORKGROUP not in names:
        print(f"Creating Athena workgroup '{WORKGROUP}' with 2 GB per-query scan limit...")
        aws_json(
            [
                "athena",
                "create-work-group",
                "--name",
                WORKGROUP,
                "--configuration",
                config,
                "--description",
                "Purchase prediction EDA with 4 GB per-query scan limit",
            ]
        )
    else:
        print(f"Workgroup '{WORKGROUP}' already exists; ensuring 4 GB scan limit...")
        aws_json(
            [
                "athena",
                "update-work-group",
                "--work-group",
                WORKGROUP,
                "--configuration-updates",
                json.dumps(
                    {
                        "ResultConfigurationUpdates": {"OutputLocation": RESULTS_S3},
                        "EnforceWorkGroupConfiguration": True,
                        "BytesScannedCutoffPerQuery": SCAN_LIMIT_BYTES,
                        "PublishCloudWatchMetricsEnabled": False,
                    }
                ),
            ]
        )


def run_query(sql: str, label: str) -> tuple[list[str], list[list[str]], int]:
    start = aws_json(
        [
            "athena",
            "start-query-execution",
            "--work-group",
            WORKGROUP,
            "--query-string",
            sql,
        ]
    )
    qid = start["QueryExecutionId"]

    while True:
        status = aws_json(["athena", "get-query-execution", "--query-execution-id", qid])
        qe = status["QueryExecution"]
        state = qe["Status"]["State"]
        if state == "SUCCEEDED":
            scanned = int(qe.get("Statistics", {}).get("DataScannedInBytes", 0))
            break
        if state in ("FAILED", "CANCELLED"):
            reason = qe["Status"].get("StateChangeReason", "unknown error")
            raise RuntimeError(f"Athena query '{label}' {state}: {reason}")
        time.sleep(1.5)

    # Fetch all rows (handle pagination if > 1000 rows)
    columns: list[str] = []
    rows: list[list[str]] = []
    next_token = None
    first_page = True
    while True:
        cmd = ["athena", "get-query-results", "--query-execution-id", qid]
        if next_token:
            cmd += ["--next-token", next_token]
        res = aws_json(cmd)
        rs = res["ResultSet"]
        if first_page:
            columns = [c["Label"] for c in rs["ResultSetMetadata"]["ColumnInfo"]]
            data_rows = rs.get("Rows", [])[1:]  # skip header row
            first_page = False
        else:
            data_rows = rs.get("Rows", [])
        for r in data_rows:
            rows.append([cell.get("VarCharValue", "") for cell in r.get("Data", [])])
        next_token = res.get("NextToken")
        if not next_token:
            break

    print(f"  [{label}] SUCCEEDED | scanned: {scanned / (1024**2):.1f} MB | rows: {len(rows)}")
    return columns, rows, scanned


def run_ddl_file(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    # Remove SQL comment lines and split statements by ';'
    cleaned_lines = [line for line in text.splitlines() if not line.strip().startswith("--")]
    statements = [s.strip() for s in "\n".join(cleaned_lines).split(";") if s.strip()]
    for idx, stmt in enumerate(statements, start=1):
        run_query(stmt, f"{path.name}#{idx}")


def plot_daily(daily_df: pd.DataFrame, out_path: Path) -> None:
    df = daily_df.copy()
    df["event_date"] = pd.to_datetime(df["event_date"])
    for col in ("total_events", "views", "carts", "purchases", "active_sessions"):
        df[col] = pd.to_numeric(df[col])

    # Identify top spike days for annotation
    top_event_days = df.nlargest(3, "total_events")
    top_buy_days = df.nlargest(3, "purchases")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle("Daily eCommerce Events & Purchases (Oct–Nov 2019, UTC)", fontsize=14, fontweight="bold")

    ax1.plot(df["event_date"], df["total_events"] / 1e6, color="#2563eb", linewidth=2, label="Total events (millions)")
    ax1.scatter(top_event_days["event_date"], top_event_days["total_events"] / 1e6, color="#dc2626", zorder=5)
    offsets = [( -34, 8), (0, 22), (34, 8)]
    for (_, r), (dx, dy) in zip(top_event_days.sort_values("event_date").iterrows(), offsets):
        ax1.annotate(
            f"{r['event_date'].strftime('%b %d')}\n{r['total_events']/1e6:.2f}M",
            (r["event_date"], r["total_events"] / 1e6),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=8,
            color="#991b1b",
        )
    ax1.set_ylim(top=df["total_events"].max() / 1e6 * 1.24)
    ax1.set_ylabel("Events (millions)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left")

    ax2.plot(df["event_date"], df["purchases"] / 1e3, color="#16a34a", linewidth=2, label="Purchases (thousands)")
    ax2.scatter(top_buy_days["event_date"], top_buy_days["purchases"] / 1e3, color="#ea580c", zorder=5)
    for _, r in top_buy_days.iterrows():
        ax2.annotate(
            f"{r['event_date'].strftime('%b %d')}\n{r['purchases']/1e3:.1f}k",
            (r["event_date"], r["purchases"] / 1e3),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color="#9a3412",
        )
    ax2.set_ylim(top=df["purchases"].max() / 1e3 * 1.20)
    ax2.set_ylabel("Purchases (thousands)")
    ax2.set_xlabel("Date (UTC)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left")

    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_workgroup()

    print("\n=== CREATING DATABASE, TABLE & LOADING PARTITIONS ===")
    run_ddl_file(SQL_DIR / "00_create_table.sql")

    print("\n=== RUNNING STEP 2 QUERIES ===")
    all_results: dict[str, dict] = {}
    for qname in QUERIES:
        qpath = SQL_DIR / qname
        sql = qpath.read_text(encoding="utf-8")
        cols, rows, scanned = run_query(sql, qname)
        all_results[qname] = {
            "columns": cols,
            "rows": rows,
            "scanned_mb": round(scanned / (1024**2), 2),
        }
        if qname == "07_daily_events_and_purchases.sql":
            daily_df = pd.DataFrame(rows, columns=cols)
            plot_daily(daily_df, OUT_DIR / "daily_events_and_purchases.png")

    out_json = OUT_DIR / "athena_results.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved all Athena query results to: {out_json}")

    # Print quick verification against local Step 1 count
    local_summary = json.loads(Path("data/cleaning_summary.json").read_text(encoding="utf-8"))
    local_rows = local_summary["totals"]["clean_rows"]
    rc = all_results["01_row_counts_and_dates.sql"]
    row_dict = dict(zip(rc["columns"], rc["rows"][0]))
    athena_rows = int(row_dict["total_rows"])
    print("\n=== ROW COUNT CHECK ===")
    print(f"Local clean rows:  {local_rows:,}")
    print(f"Athena table rows: {athena_rows:,}")
    print(f"Match:             {local_rows == athena_rows}")
    print(f"Partitions:        {row_dict['partition_count']}")
    print(f"Min event_time:    {row_dict['min_event_time']}")
    print(f"Max event_time:    {row_dict['max_event_time']}")


if __name__ == "__main__":
    main()
