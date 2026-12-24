import numpy as np
import pandas as pd

from fraudlens import report


def _inputs():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.02).astype(int)
    good = np.clip(y * 0.6 + rng.random(4000) * 0.5, 0, 1)
    noise = rng.random(4000)
    test = pd.DataFrame({"Class": y, "score__Good": good, "score__Noise": noise})
    metrics = pd.DataFrame({"model": ["Good", "Noise"] * 2, "split": ["valid", "valid", "test", "test"], "threshold": [0.6, 0.5, 0.6, 0.5]})
    summary = {"selected_model": "Good", "policy": {"t_review": 0.4, "t_reject": 0.7}}
    return test, summary, metrics


def test_bootstrap_intervals_are_ordered_and_reproducible():
    test, summary, metrics = _inputs()
    a = report.bootstrap(test, summary, metrics, n=200)
    b = report.bootstrap(test, summary, metrics, n=200)
    assert a == b
    for key in ["selected_average_precision", "selected_recall_at_f1_threshold", "policy_fraud_flagged_rate"]:
        assert 0 <= a[key]["low"] <= a[key]["high"] <= 1 + 1e-9


def test_bootstrap_detects_a_clearly_better_model():
    test, summary, metrics = _inputs()
    d = report.bootstrap(test, summary, metrics, n=200)["ap_difference_vs"]["Noise"]
    assert d["low"] > 0 and d["share_selected_better"] == 1.0


def test_no_reject_tier_is_supported():
    test, summary, metrics = _inputs()
    summary["policy"]["t_reject"] = None
    assert report.bootstrap(test, summary, metrics, n=50)["policy_fraud_flagged_rate"]["high"] <= 1
