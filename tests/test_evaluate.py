import itertools

import numpy as np
import pytest

from fraudlens import evaluate as ev

Y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
AMT = np.array([100.0, 50.0, 10.0, 20.0, 20.0, 20.0, 20.0, 20.0])
S = np.array([0.95, 0.60, 0.20, 0.90, 0.50, 0.10, 0.05, 0.01])
COSTS = {"review_cost": 2.0, "false_decline_cost": 10.0, "fraud_loss_share": 1.0, "review_catch_rate": 1.0}


def test_decide_tiers():
    assert ev.decide(S, 0.5, 0.9).tolist() == ["reject", "review", "approve", "reject", "review", "approve", "approve", "approve"]
    with pytest.raises(ValueError):
        ev.decide(S, 0.9, 0.5)


def test_policy_outcome_hand_calculated():
    o = ev.policy_outcome(Y, AMT, S, 0.5, 0.9, COSTS)
    assert (o["fraud_rejected"], o["fraud_reviewed"], o["fraud_approved"]) == (1, 1, 1)
    assert (o["legit_rejected"], o["legit_reviewed"]) == (1, 1)
    assert o["cost_fraud_loss"] == 10.0          # the 10-unit fraud was approved
    assert o["cost_reviews"] == 4.0              # 2 reviews x 2
    assert o["cost_false_declines"] == 10.0
    assert o["cost_total"] == 24.0 and o["cost_no_model"] == 160.0


def test_review_catch_rate_and_loss_share():
    o = ev.policy_outcome(Y, AMT, S, 0.5, 0.9, {**COSTS, "review_catch_rate": 0.5, "fraud_loss_share": 0.5})
    assert o["fraud_amount_missed"] == pytest.approx(10 + 0.5 * 50)
    assert o["cost_fraud_loss"] == pytest.approx(0.5 * 35)


@pytest.mark.parametrize("bad", [{"review_cost": -1}, {"fraud_loss_share": 1.5}, {"review_catch_rate": -0.1}])
def test_invalid_costs(bad):
    with pytest.raises(ValueError):
        ev.policy_outcome(Y, AMT, S, 0.5, 0.9, bad)


def test_choose_policy_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.05).astype(int)
    s = np.clip(rng.normal(0.2 + 0.5 * y, 0.15), 0, 1)
    a = rng.lognormal(3, 1, 400)
    got = ev.choose_policy(y, a, s, COSTS)
    cand = np.append(np.unique(s), np.inf)
    best = min((ev.policy_outcome(y, a, s, tr, tj, COSTS)["cost_total"], tr, tj)
               for tr, tj in itertools.combinations_with_replacement(cand, 2) if tr <= tj)
    assert got["validation_outcome"]["cost_total"] == pytest.approx(best[0])


def test_metrics_and_threshold():
    t = ev.best_f1_threshold(Y, S)
    m = ev.threshold_metrics(Y, S, t)
    assert m["tp"] + m["fn"] == 3 and m["fp"] + m["tn"] == 5
    r = ev.ranking_metrics(Y, S)
    assert 0 < r["average_precision"] <= 1 and r["prevalence"] == pytest.approx(3 / 8)


def test_policy_outcome_prevented_plus_missed_equals_frauds():
    y = np.array([1, 1, 1, 1, 0, 0, 0])
    amount = np.array([10.0, 20, 30, 40, 5, 5, 5])
    score = np.array([0.9, 0.5, 0.5, 0.1, 0.6, 0.2, 0.05])
    o = ev.policy_outcome(y, amount, score, 0.4, 0.8, {"review_catch_rate": 0.25})
    assert o["fraud_flagged"] == 3                       # historical routing ignores the reviewer assumption
    assert o["fraud_prevented_expected"] == pytest.approx(1 + 0.25 * 2)
    assert o["fraud_missed_expected"] == pytest.approx(1 + 0.75 * 2)
    assert o["fraud_prevented_expected"] + o["fraud_missed_expected"] == pytest.approx(4)
    assert o["fraud_amount_missed"] == pytest.approx(40 + 0.75 * 50)


@pytest.mark.parametrize("t_reject", [0.0, 1e-9, 0.3, 1.0, float("inf")])
def test_tradeoff_grid_never_empty_and_capped(t_reject):
    score = np.linspace(0.001, 0.99, 5000)
    g = ev.tradeoff_grid(score, t_reject)
    assert len(g) >= 1
    assert g.max() <= min(t_reject, 1.0)
    assert np.all(np.diff(g) > 0)
