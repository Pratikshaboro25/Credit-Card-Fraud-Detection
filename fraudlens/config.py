"""Paths, seeds and every analysis choice in one place."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"

SEED = 42

# Source: ULB Machine Learning Group & Worldline, https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Licence: Database Contents License (DbCL) v1.0. MD5 of creditcard.csv as published on the Zenodo mirror
# (https://zenodo.org/records/7395559), used only to verify the file you supply.
RAW_CSV = RAW_DIR / "creditcard.csv"
RAW_ZIP = RAW_DIR / "creditcardfraud.zip"
RAW_MD5 = "e90efcb83d69faf99fcab8b0255024de"
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLS = ["Time", *V_COLS, "Amount", "Class"]

# Model features. Raw `Time` (seconds since the first transaction) is not used directly: in a chronological split
# it only increases, so a model would learn the calendar position of the training window. We keep the hour within
# a 24-hour cycle measured from the first transaction (the true clock time is not published).
FEATURES = [*V_COLS, "log_amount", "hour"]

# Chronological split on Time: first 60% of transactions train, next 20% validation, last 20% test.
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)

# Default decision policy assumptions (editable in the dashboard). Amount units are as in the source data;
# the dataset does not state the currency.
COST_DEFAULTS = {
    "review_cost": 5.0,          # cost to manually review one transaction
    "false_decline_cost": 25.0,  # customer friction / lost margin when a legitimate transaction is declined
    "fraud_loss_share": 1.0,     # share of a missed fraud's amount that is lost
    "review_catch_rate": 1.0,    # share of reviewed frauds that the analyst correctly stops
}
