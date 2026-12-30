-- Event counts and view-to-purchase conversion rate by top-level category.
-- What it showed: Electronics leads both volume (916,616 purchases) and conversion (2.48 purchases per 100 views), over 2x unknown (1.20) and nearly 5x apparel (0.50).
SELECT
    CASE
        WHEN category_code = 'unknown' THEN 'unknown'
        ELSE split_part(category_code, '.', 1)
    END AS top_category,
    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
    ROUND(100.0 * SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 2) AS purchase_per_100_views,
    ROUND(100.0 * SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 2) AS cart_per_100_views
FROM purchase_prediction.events
GROUP BY 1
ORDER BY purchases DESC;
