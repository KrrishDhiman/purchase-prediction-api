-- Create database and external Hive-partitioned table over cleaned S3 Parquet data.
-- Note: event_date is the partition folder name (not duplicated inside Parquet files).
CREATE DATABASE IF NOT EXISTS purchase_prediction;

CREATE EXTERNAL TABLE IF NOT EXISTS purchase_prediction.events (
    event_time TIMESTAMP,
    event_type STRING,
    product_id BIGINT,
    category_id BIGINT,
    category_code STRING,
    brand STRING,
    price DOUBLE,
    user_id BIGINT,
    user_session STRING,
    is_zero_price BOOLEAN
)
PARTITIONED BY (event_date STRING)
STORED AS PARQUET
LOCATION 's3://<YOUR_S3_BUCKET>/events/'
TBLPROPERTIES ('parquet.compression'='SNAPPY');

MSCK REPAIR TABLE purchase_prediction.events;
