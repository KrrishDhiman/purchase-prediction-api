# Step 2 EDA Findings (AWS Athena over Full Oct–Nov 2019 Dataset)

Verified exact match between local Parquet and Athena:
- **Rows:** `109,819,992` (exact match with `data/cleaning_summary.json`)
- **Partitions:** `61` (`2019-10-01` through `2019-11-30`)
- **UTC timestamp range:** `2019-10-01 00:00:00.000` to `2019-11-30 23:59:59.000`
- **Zero-price rows kept:** `256,657` (`is_zero_price = true`)
- **Athena guardrail:** workgroup `purchase-prediction-wg` enforces a **4 GB** per-query scan limit.

![Daily eCommerce Events & Purchases (Oct–Nov 2019, UTC)](daily_events_and_purchases.png)

## Five Key Findings (with Numbers)

1. **One in three buying sessions has NO cart event.**  
   Out of `23,016,650` total sessions, `2,316,432` (`10.06%`) had a cart event and `1,402,758` (`6.09%`) ended in a purchase. Among buying sessions, **`462,538` (`32.97%`) bought without any logged `cart` event**, so our model cannot rely on cart alone.

2. **Most 1-event sessions bounce, while 3+ event sessions buy ~12% of the time.**  
   **`8,268,654` sessions (`35.92%`) contain only 1 event** and convert just **`0.05%`** (`3,830` buying sessions). By `3–5` events (`5,484,049` sessions, `23.83%`), the buy rate jumps to **`11.72%`**, staying near `11.5%–13.1%` for longer sessions (`13.06%` at `51+` events).

3. **Electronics dominates both volume and conversion.**  
   `electronics` accounts for `37,024,955` views and **`916,616` purchases** (**`2.48` purchases per 100 views**). That is more than double `unknown` (`1.20` per 100 views, `407,625` purchases) and nearly **5×** higher than `apparel` (`0.50` per 100 views, `22,217` purchases).

4. **Mid-priced items ($100–$249.99) convert best, and shopping peaks at a different hour than buying.**  
   Excluding zero-price rows, **`$100–$249.99`** leads with **`575,004` purchases** and **`1.86` purchases per 100 views** (next: `$1000+` at `1.75`, lowest: `under $25` at `1.18`). By hour (UTC), browsing peaks at **`16:00 UTC`** (`7,557,227` events), while conversion peaks at **`09:00 UTC`** (`2.25` purchases per 100 views — over **3×** the `01:00 UTC` low of `0.72`).

5. **Massive mid-November sale/tracking anomaly (Nov 15–17) plus Black Friday bump (Nov 29).**  
   Normal days average ~`1.3–2.0M` events and ~`20–26k` purchases. Traffic jumped to **`3.06M`** on Nov 14, then exploded to **`6.21M` (Nov 15), `6.49M` (Nov 16), and `6.38M` (Nov 17)**. Strikingly, **Nov 15 recorded `468,262` carts and `0` purchases**, followed by `68,247` purchases on Nov 16 and **`185,195` on Nov 17** (~7× normal) — strongly suggesting a purchase-logging outage/backlog during a major sale. **Nov 29 (Black Friday)** showed a smaller bump (`1.85M` events, `32,107` purchases). Cart logging also jumped ~4× starting **Nov 8** (`18,908` on Nov 7 → `74,953` on Nov 8).
