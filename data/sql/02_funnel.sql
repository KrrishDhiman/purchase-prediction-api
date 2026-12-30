-- Event-level and session-level view/cart/purchase funnel (no strict order assumed).
-- What it showed: Out of 23,016,650 sessions, 10.06% had a cart and 6.09% had a purchase — and 32.97% of buying sessions (462,538) had no cart event.
WITH session_flags AS (
    SELECT
        user_session,
        MAX(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS has_view,
        MAX(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS has_cart,
        MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS has_purchase
    FROM purchase_prediction.events
    GROUP BY user_session
)
SELECT
    COUNT(*) AS total_sessions,
    SUM(has_view) AS sessions_with_view,
    SUM(has_cart) AS sessions_with_cart,
    SUM(has_purchase) AS sessions_with_purchase,
    SUM(CASE WHEN has_view = 1 AND has_cart = 1 THEN 1 ELSE 0 END) AS view_and_cart_sessions,
    SUM(CASE WHEN has_cart = 1 AND has_purchase = 1 THEN 1 ELSE 0 END) AS cart_and_purchase_sessions,
    SUM(CASE WHEN has_cart = 0 AND has_purchase = 1 THEN 1 ELSE 0 END) AS purchase_without_cart_sessions,
    ROUND(100.0 * SUM(has_cart) / COUNT(*), 2) AS pct_sessions_with_cart,
    ROUND(100.0 * SUM(has_purchase) / COUNT(*), 2) AS pct_sessions_with_purchase,
    ROUND(100.0 * SUM(CASE WHEN has_cart = 0 AND has_purchase = 1 THEN 1 ELSE 0 END) / NULLIF(SUM(has_purchase), 0), 2) AS pct_purchases_without_cart
FROM session_flags;
