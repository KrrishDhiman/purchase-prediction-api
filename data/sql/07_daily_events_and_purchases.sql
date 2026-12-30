-- Daily events, views, carts, purchases, and buying sessions across Oct-Nov 2019.
-- What it showed: Major anomaly on Nov 15-17 (~6.2-6.5M events/day, 0 purchases logged on Nov 15 followed by 185,195 on Nov 17); Nov 29 (Black Friday) peaked at 32,107 purchases.
SELECT
    event_date,
    COUNT(*) AS total_events,
    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
    COUNT(DISTINCT user_session) AS active_sessions,
    ROUND(100.0 * SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 2) AS purchase_per_100_views
FROM purchase_prediction.events
GROUP BY event_date
ORDER BY event_date;
