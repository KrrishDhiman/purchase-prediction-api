-- Conversion rate by price band, excluding zero-price rows.
-- What it showed: Excluding zero prices, $100-$249.99 has both the most purchases (575,004) and highest conversion (1.86 per 100 views), followed by $1000+ (1.75).
WITH banded AS (
    SELECT
        event_type,
        CASE
            WHEN price < 25 THEN '1. under $25'
            WHEN price < 50 THEN '2. $25-$49.99'
            WHEN price < 100 THEN '3. $50-$99.99'
            WHEN price < 250 THEN '4. $100-$249.99'
            WHEN price < 500 THEN '5. $250-$499.99'
            WHEN price < 1000 THEN '6. $500-$999.99'
            ELSE '7. $1000+'
        END AS price_band
    FROM purchase_prediction.events
    WHERE price > 0 AND NOT is_zero_price
)
SELECT
    price_band,
    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
    ROUND(100.0 * SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 2) AS purchase_per_100_views
FROM banded
GROUP BY 1
ORDER BY 1;
