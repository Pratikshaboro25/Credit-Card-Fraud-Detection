import numpy as np
import pandas as pd
import pytest

from fraudlens import config as C
from fraudlens import data
from tests.fixtures import fake_transactions


def test_validate_counts_duplicates_and_quality():
    df = fake_transactions(500, seed=1)
    df = pd.concat([df, df.iloc[:7]], ignore_index=True)
    df.loc[100, "Amount"] = 0.0
    r = data.validate(df)
    assert r.rows == 507 and r.duplicate_rows == 7 and r.missing_values == 0 and r.zero_amounts >= 1


def test_validate_rejects_bad_schema():
    df = fake_transactions(50)
    with pytest.raises(ValueError):
        data.validate(df.drop(columns="V3"))
    bad = df.copy()
    bad.loc[0, "Class"] = 2
    with pytest.raises(ValueError):
        data.validate(bad)


def test_clean_drops_exact_duplicates_only():
    df = fake_transactions(200, seed=2)
    near = df.iloc[[5]].copy()
    near["Amount"] += 0.01                  # not an exact duplicate: kept
    df2 = pd.concat([df, df.iloc[[5]], near], ignore_index=True)
    out = data.clean(df2)
    assert len(out) == 201 and out["txn_id"].is_unique


def test_features_are_row_level():
    df = data.add_features(data.clean(fake_transactions(300, seed=3)))
    assert np.allclose(df["log_amount"], np.log1p(df["Amount"]))
    assert df["hour"].between(0, 23).all() and set(df["day"]) <= {1, 2}
    # Computing features on a subset gives the same values: no statistics shared across rows.
    sub = data.add_features(data.clean(fake_transactions(300, seed=3)).iloc[100:150])
    pd.testing.assert_frame_equal(sub.reset_index(drop=True), df.iloc[100:150].reset_index(drop=True))


def test_chronological_split_order_and_proportions():
    df = data.chronological_split(data.add_features(data.clean(fake_transactions(5000, seed=4))))
    t = df.groupby("split")["Time"].agg(["min", "max"])
    assert t.loc["train", "max"] < t.loc["valid", "min"] and t.loc["valid", "max"] < t.loc["test", "min"]
    share = df["split"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.6, abs=0.01) and share["test"] == pytest.approx(0.2, abs=0.01)


def test_split_keeps_equal_times_together():
    df = fake_transactions(100, seed=5)
    df["Time"] = np.repeat(np.arange(10), 10).astype(float)   # many ties
    out = data.chronological_split(data.add_features(data.clean(df)))
    assert out.groupby("Time")["split"].nunique().max() == 1


def test_md5_check(tmp_path, monkeypatch):
    p = tmp_path / "creditcard.csv"
    fake_transactions(20).to_csv(p, index=False)
    monkeypatch.setattr(C, "RAW_CSV", p)
    with pytest.raises(ValueError, match="MD5"):
        data.load_raw(verify=True)
    assert len(data.load_raw(verify=False)) == 20


def test_missing_file_message(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW_CSV", tmp_path / "nope.csv")
    monkeypatch.setattr(C, "RAW_ZIP", tmp_path / "nope.zip")
    with pytest.raises(FileNotFoundError, match="kaggle"):
        data.locate_raw()
