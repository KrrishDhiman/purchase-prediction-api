-- Events, views, carts, purchases, and conversion rate by hour of day (UTC).
-- What it showed: Traffic peaks at 16:00 UTC (7.56M events), while purchase conversion peaks earlier at 09:00 UTC (2.25 purchases per 100 views) vs 0.72 at 01:00 UTC.
SELECT
    HOUR(event_time) AS hour_utc,
    COUNT(*) AS total_events,
    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
    ROUND(100.0 * SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 2) AS purchase_per_100_views
FROM purchase_prediction.events
GROUP BY 1
ORDER BY 1;
