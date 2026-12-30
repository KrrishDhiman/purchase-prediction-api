-- Verify total row count, partition count, timestamp parsing, and zero-price rows.
-- What it showed: Athena matched local cleaning exactly (109,819,992 rows, 61 partitions, 2019-10-01 00:00:00 to 2019-11-30 23:59:59 UTC, 256,657 zero-price rows).
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT event_date) AS partition_count,
    MIN(event_time) AS min_event_time,
    MAX(event_time) AS max_event_time,
    MIN(event_date) AS min_event_date,
    MAX(event_date) AS max_event_date,
    SUM(CASE WHEN is_zero_price THEN 1 ELSE 0 END) AS zero_price_rows
FROM purchase_prediction.events;
