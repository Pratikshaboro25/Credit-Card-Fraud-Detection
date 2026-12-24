"""Load, verify and validate the raw transactions; derive modelling columns; split chronologically."""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def locate_raw() -> Path:
    """Return the CSV path, extracting creditcard.csv from the Kaggle zip if only the zip is present."""
    if C.RAW_CSV.exists():
        return C.RAW_CSV
    if C.RAW_ZIP.exists():
        with zipfile.ZipFile(C.RAW_ZIP) as z:
            z.extract("creditcard.csv", C.RAW_DIR)
        return C.RAW_CSV
    raise FileNotFoundError(
        "data/raw/creditcard.csv not found. Download it from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
        "(free Kaggle account) and place creditcard.csv or creditcardfraud.zip in data/raw/."
    )


def load_raw(verify: bool = True) -> pd.DataFrame:
    path = locate_raw()
    if verify:
        digest = md5(path)
        if digest != C.RAW_MD5:
            raise ValueError(f"creditcard.csv MD5 {digest} does not match the published {C.RAW_MD5}")
    return pd.read_csv(path)


@dataclass
class Validation:
    rows: int
    frauds: int
    missing_values: int
    duplicate_rows: int
    duplicate_frauds: int
    negative_amounts: int
    zero_amounts: int
    time_min: float
    time_max: float
    time_monotonic: bool

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def validate(df: pd.DataFrame) -> Validation:
    """Schema and quality checks. Raises on anything that would make the analysis wrong."""
    missing_cols = [c for c in C.RAW_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    if not set(df["Class"].unique()) <= {0, 1}:
        raise ValueError("Class must be 0 or 1")
    dup = df.duplicated(keep="first")
    return Validation(
        rows=len(df), frauds=int(df["Class"].sum()), missing_values=int(df[C.RAW_COLS].isna().sum().sum()),
        duplicate_rows=int(dup.sum()), duplicate_frauds=int((dup & (df["Class"] == 1)).sum()),
        negative_amounts=int((df["Amount"] < 0).sum()), zero_amounts=int((df["Amount"] == 0).sum()),
        time_min=float(df["Time"].min()), time_max=float(df["Time"].max()),
        time_monotonic=bool(df["Time"].is_monotonic_increasing),
    )


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows (identical on all 31 columns, including Time), keep original order, add an id."""
    out = df.drop_duplicates(keep="first").copy()
    out.insert(0, "txn_id", out.index.astype(int))   # row number in the source file
    return out.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level transforms only (no statistics learned from data), so they cannot leak across splits."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["Amount"])
    out["hour"] = ((out["Time"] // 3600) % 24).astype(int)   # hour since the first transaction, mod 24
    out["day"] = (out["Time"] // 86_400).astype(int) + 1     # 1 or 2
    return out


def chronological_split(df: pd.DataFrame, fractions=C.SPLIT_FRACTIONS) -> pd.DataFrame:
    """Label rows train / valid / test by Time order. Ties at a boundary stay in the earlier split."""
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    d = df.sort_values(["Time", "txn_id"], kind="stable").reset_index(drop=True)
    n = len(d)
    t1 = d["Time"].iloc[int(n * fractions[0]) - 1]
    t2 = d["Time"].iloc[int(n * (fractions[0] + fractions[1])) - 1]
    d["split"] = np.where(d["Time"] <= t1, "train", np.where(d["Time"] <= t2, "valid", "test"))
    return d
