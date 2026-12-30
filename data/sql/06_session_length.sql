-- Distribution of session lengths (number of events per session) and purchase rate.
-- What it showed: 35.92% of sessions have only 1 event and buy just 0.05% of the time; buy rate jumps sharply to 11.72% at 3-5 events and peaks at 13.06% for 51+.
WITH session_stats AS (
    SELECT
        user_session,
        COUNT(*) AS session_events,
        MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS has_purchase
    FROM purchase_prediction.events
    GROUP BY user_session
)
SELECT
    CASE
        WHEN session_events = 1 THEN '1. 1 event'
        WHEN session_events = 2 THEN '2. 2 events'
        WHEN session_events BETWEEN 3 AND 5 THEN '3. 3-5 events'
        WHEN session_events BETWEEN 6 AND 10 THEN '4. 6-10 events'
        WHEN session_events BETWEEN 11 AND 20 THEN '5. 11-20 events'
        WHEN session_events BETWEEN 21 AND 50 THEN '6. 21-50 events'
        ELSE '7. 51+ events'
    END AS length_bucket,
    COUNT(*) AS sessions,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_sessions,
    SUM(has_purchase) AS buying_sessions,
    ROUND(100.0 * SUM(has_purchase) / COUNT(*), 2) AS session_buy_rate_pct
FROM session_stats
GROUP BY 1
ORDER BY 1;
