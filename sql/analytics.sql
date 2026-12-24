-- FraudLens transaction and risk analytics (DuckDB).
-- Input table: transactions (cleaned, one row per transaction; columns txn_id, Time, V1..V28, Amount, Class,
-- log_amount, hour, day, split). Each statement is preceded by "-- name: <query_name>".

-- name: overview
-- Class balance and amount profile.
SELECT CASE WHEN Class = 1 THEN 'Fraud' ELSE 'Legitimate' END AS class,
       COUNT(*) AS transactions,
       COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS share_of_transactions,
       SUM(Amount) AS total_amount,
       SUM(Amount) / SUM(SUM(Amount)) OVER () AS share_of_amount,
       AVG(Amount) AS mean_amount,
       MEDIAN(Amount) AS median_amount,
       QUANTILE_CONT(Amount, 0.95) AS p95_amount,
       MAX(Amount) AS max_amount,
       COUNT(*) FILTER (WHERE Amount = 0) AS zero_amount_transactions
FROM transactions
GROUP BY 1
ORDER BY 1;

-- name: hourly
-- Volume and fraud rate per hour since the first transaction (0-47), with a 3-hour centred rolling fraud rate.
WITH h AS (
    SELECT CAST(FLOOR(Time / 3600) AS INT) AS hour_index,
           COUNT(*) AS transactions,
           SUM(Class) AS frauds,
           SUM(Amount) FILTER (WHERE Class = 1) AS fraud_amount
    FROM transactions GROUP BY 1
)
SELECT hour_index,
       hour_index % 24 AS hour_of_cycle,
       hour_index // 24 + 1 AS day,
       transactions, frauds,
       COALESCE(fraud_amount, 0) AS fraud_amount,
       frauds * 1.0 / transactions AS fraud_rate,
       SUM(frauds) OVER w * 1.0 / SUM(transactions) OVER w AS fraud_rate_rolling_3h
FROM h
WINDOW w AS (ORDER BY hour_index ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING)
ORDER BY hour_index;

-- name: amount_bands
-- Fraud rate by fixed amount band (amounts are in the dataset's own units; the currency is not stated).
WITH b AS (
    SELECT CASE WHEN Amount = 0 THEN '0'
                WHEN Amount <= 1 THEN '0-1'
                WHEN Amount <= 10 THEN '1-10'
                WHEN Amount <= 50 THEN '10-50'
                WHEN Amount <= 100 THEN '50-100'
                WHEN Amount <= 500 THEN '100-500'
                WHEN Amount <= 1000 THEN '500-1,000'
                ELSE '1,000+' END AS band,
           CASE WHEN Amount = 0 THEN 0 WHEN Amount <= 1 THEN 1 WHEN Amount <= 10 THEN 2 WHEN Amount <= 50 THEN 3
                WHEN Amount <= 100 THEN 4 WHEN Amount <= 500 THEN 5 WHEN Amount <= 1000 THEN 6 ELSE 7 END AS band_order,
           Class, Amount
    FROM transactions
)
SELECT band, band_order,
       COUNT(*) AS transactions, SUM(Class) AS frauds,
       SUM(Class) * 1.0 / COUNT(*) AS fraud_rate,
       SUM(Class) * 1.0 / SUM(SUM(Class)) OVER () AS share_of_all_frauds,
       SUM(Amount) FILTER (WHERE Class = 1) AS fraud_amount
FROM b GROUP BY band, band_order ORDER BY band_order;

-- name: amount_deciles
-- Equal-count amount deciles (NTILE) and the fraud rate in each.
WITH d AS (SELECT Class, Amount, NTILE(10) OVER (ORDER BY Amount, txn_id) AS decile FROM transactions)
SELECT decile, MIN(Amount) AS min_amount, MAX(Amount) AS max_amount, COUNT(*) AS transactions,
       SUM(Class) AS frauds, SUM(Class) * 1.0 / COUNT(*) AS fraud_rate
FROM d GROUP BY decile ORDER BY decile;

-- name: fraud_amount_concentration
-- How much of the fraud value sits in the largest fraudulent transactions (cumulative share by rank).
WITH f AS (
    SELECT Amount, ROW_NUMBER() OVER (ORDER BY Amount DESC, txn_id) AS rnk,
           COUNT(*) OVER () AS n, SUM(Amount) OVER () AS total
    FROM transactions WHERE Class = 1
)
SELECT top_share,
       MAX(rnk) AS frauds_included,
       SUM(Amount) / ANY_VALUE(total) AS share_of_fraud_amount
FROM f CROSS JOIN (VALUES (0.05), (0.10), (0.20), (0.50)) t(top_share)
WHERE rnk <= CEIL(top_share * n)
GROUP BY top_share ORDER BY top_share;

-- name: split_summary
-- What each chronological split contains.
SELECT split,
       COUNT(*) AS transactions, SUM(Class) AS frauds, AVG(Class) AS fraud_rate,
       MIN(Time) / 3600.0 AS from_hour, MAX(Time) / 3600.0 AS to_hour,
       SUM(Amount) FILTER (WHERE Class = 1) AS fraud_amount
FROM transactions
GROUP BY split
ORDER BY MIN(Time);
