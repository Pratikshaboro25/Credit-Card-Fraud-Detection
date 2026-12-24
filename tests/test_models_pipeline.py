import json

import numpy as np
import pandas as pd
import pytest

from fraudlens import analytics, data, models, pipeline
from fraudlens import config as C
from tests.fixtures import fake_transactions


def test_smote_only_applies_during_fit():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, len(C.FEATURES)))
    y = (rng.random(600) < 0.05).astype(int)
    m = models.candidates()["Logistic Regression + SMOTE"]
    m.fit(x, y)
    # Scoring never resamples: one score per input row, and the same rows always get the same score.
    p1 = m.predict_proba(x[:50])[:, 1]
    assert len(p1) == 50 and np.allclose(p1, m.predict_proba(x[:50])[:, 1])
    smote = m.named_steps["smote"]
    _, y_res = smote.fit_resample(x, y)
    assert y_res.mean() == pytest.approx(0.5)  # balanced inside training only


def test_baseline_uses_only_amount_and_hour():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, len(C.FEATURES)))
    y = (rng.random(300) < 0.1).astype(int)
    b = models.AmountTimeBaseline().fit(x, y)
    x2 = x.copy()
    x2[:, :28] = rng.normal(size=(300, 28))       # change every V feature
    assert np.allclose(b.predict_proba(x)[:, 1], b.predict_proba(x2)[:, 1])


def test_sql_analytics_on_fixture():
    df = data.chronological_split(data.add_features(data.clean(fake_transactions(3000, seed=7))))
    t = analytics.run(df)
    ov = t["overview"].set_index("class")
    assert ov["transactions"].sum() == len(df)
    assert ov.loc["Fraud", "transactions"] == df["Class"].sum()
    assert t["amount_bands"]["transactions"].sum() == len(df)
    assert t["amount_bands"]["share_of_all_frauds"].sum() == pytest.approx(1)
    assert t["hourly"]["transactions"].sum() == len(df)
    assert set(t["split_summary"]["split"]) == {"train", "valid", "test"}
    conc = t["fraud_amount_concentration"]["share_of_fraud_amount"]
    assert conc.is_monotonic_increasing and conc.iloc[-1] <= 1


@pytest.mark.slow
def test_pipeline_end_to_end_is_reproducible(tmp_path):
    df = fake_transactions(6000, fraud_rate=0.03, seed=11)
    r1 = pipeline.run(df, out_dir=tmp_path / "a", verbose=False)
    r2 = pipeline.run(df, out_dir=tmp_path / "b", verbose=False)
    pd.testing.assert_frame_equal(r1["metrics"].drop(columns="fit_seconds"), r2["metrics"].drop(columns="fit_seconds"))
    s = json.loads((tmp_path / "a" / "summary.json").read_text())
    # Selection is made on validation; the reported test row belongs to the selected model.
    val = r1["metrics"][r1["metrics"]["split"] == "valid"].set_index("model")
    assert s["selected_model"] == val["average_precision"].idxmax()
    assert s["policy"]["t_review"] <= (s["policy"]["t_reject"] or float("inf"))
    test_ids = set(pd.read_parquet(tmp_path / "a" / "test_scores.parquet")["txn_id"])
    split = r1["df"].set_index("txn_id")["split"]
    assert set(split[split == "test"].index) == test_ids
    ex = pd.read_parquet(tmp_path / "a" / "test_explanations.parquet")
    assert set(ex["txn_id"]) == test_ids and ex.groupby("txn_id").size().eq(6).all()


@pytest.mark.parametrize("name", ["Logistic Regression + class weights", "Random Forest + class weights", "LightGBM"])
def test_explanations_add_up_to_the_score(name):
    from fraudlens import explain
    rng = np.random.default_rng(3)
    x = rng.normal(size=(800, len(C.FEATURES)))
    y = (x[:, 13] < -1.2).astype(int)
    m = models.candidates()[name].fit(x, y)
    c = explain.contributions(m, x[:40])
    p = m.predict_proba(x[:40])[:, 1]
    if explain.units(m) == explain.RISK_SCORE:
        bias = p - c.sum(1)
        assert np.allclose(bias, bias[0], atol=1e-9)            # one shared base value
    else:
        logit = np.log(p / (1 - p))
        bias = logit - c.sum(1)
        assert np.allclose(bias, bias[0], atol=1e-6)
    assert np.argmax(np.abs(c).mean(0)) == 13                    # V14 drives this synthetic target
