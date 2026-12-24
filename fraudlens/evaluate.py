"""Metrics, threshold selection and the three-way decision policy."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config as C


def threshold_metrics(y, score, threshold: float) -> dict:
    pred = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn), "flagged": int(tp + fp)}


def ranking_metrics(y, score) -> dict:
    return {"average_precision": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score)),
            "prevalence": float(np.mean(y))}


def best_f1_threshold(y, score) -> float:
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)[:-1]
    return float(thr[int(np.argmax(f1))])


def decide(score, t_review: float, t_reject: float) -> np.ndarray:
    """approve < t_review <= review < t_reject <= reject."""
    if t_review > t_reject:
        raise ValueError("review threshold must not exceed the reject threshold")
    s = np.asarray(score)
    return np.where(s >= t_reject, "reject", np.where(s >= t_review, "review", "approve"))


def policy_outcome(y, amount, score, t_review: float, t_reject: float, costs: dict | None = None) -> dict:
    """Counts from historical labels, plus HYPOTHETICAL costs under the given assumptions.

    approve + fraud  -> missed fraud, loss = amount x fraud_loss_share
    review + fraud   -> stopped with probability review_catch_rate; otherwise lost like a missed fraud
    review           -> review_cost per transaction
    reject + legit   -> false decline, false_decline_cost each
    reject + fraud   -> fraud stopped, no loss
    """
    c = {**C.COST_DEFAULTS, **(costs or {})}
    for k in ("review_cost", "false_decline_cost"):
        if c[k] < 0:
            raise ValueError(f"{k} cannot be negative")
    for k in ("fraud_loss_share", "review_catch_rate"):
        if not 0 <= c[k] <= 1:
            raise ValueError(f"{k} must be between 0 and 1")
    y = np.asarray(y).astype(int)
    amount = np.asarray(amount, dtype=float)
    d = decide(score, t_review, t_reject)
    fraud = y == 1
    n_fraud = int(fraud.sum())
    approve_f, review_f, reject_f = (d == "approve") & fraud, (d == "review") & fraud, (d == "reject") & fraud
    review_l, reject_l = (d == "review") & ~fraud, (d == "reject") & ~fraud
    missed_amount = amount[approve_f].sum() + (1 - c["review_catch_rate"]) * amount[review_f].sum()
    flagged = int(reject_f.sum() + review_f.sum())                     # historical: label-based routing
    prevented = reject_f.sum() + c["review_catch_rate"] * review_f.sum()  # expected under the reviewer assumption
    missed = approve_f.sum() + (1 - c["review_catch_rate"]) * review_f.sum()
    loss = missed_amount * c["fraud_loss_share"]
    review_total = (d == "review").sum() * c["review_cost"]
    decline_total = reject_l.sum() * c["false_decline_cost"]
    all_fraud_amount = amount[fraud].sum()
    return {
        "transactions": int(len(y)), "frauds": n_fraud,
        "approved": int((d == "approve").sum()), "reviewed": int((d == "review").sum()), "rejected": int((d == "reject").sum()),
        "fraud_approved": int(approve_f.sum()), "fraud_reviewed": int(review_f.sum()), "fraud_rejected": int(reject_f.sum()),
        "legit_reviewed": int(review_l.sum()), "legit_rejected": int(reject_l.sum()),
        "fraud_flagged": flagged, "fraud_flagged_rate": float(flagged / n_fraud) if n_fraud else float("nan"),
        "fraud_prevented_expected": float(prevented), "fraud_missed_expected": float(missed),
        "fraud_prevented_rate_expected": float(prevented / n_fraud) if n_fraud else float("nan"),
        "fraud_amount_total": float(all_fraud_amount),
        "fraud_amount_missed": float(missed_amount),
        "cost_fraud_loss": float(loss), "cost_reviews": float(review_total), "cost_false_declines": float(decline_total),
        "cost_total": float(loss + review_total + decline_total),
        "cost_no_model": float(all_fraud_amount * c["fraud_loss_share"]),   # approve everything
    }


def tradeoff_grid(score, t_reject: float, n: int = 120) -> np.ndarray:
    """Review thresholds for the simulator's trade-off charts: upper score quantiles, capped at the rejection threshold.

    The rejection threshold itself is always included (review band empty), so the grid is never empty; it has fewer
    than two points only when the rejection threshold sits at or below the lowest quantile used.
    """
    s = np.asarray(score, dtype=float)
    grid = np.unique(np.quantile(s, np.linspace(0.95, 0.99995, n)))
    t = min(float(t_reject), 1.0)
    return np.unique(np.append(grid[grid <= t], t))


def choose_policy(y, amount, score, costs: dict | None = None, max_candidates: int = 400) -> dict:
    """Pick (t_review, t_reject) minimising hypothetical total cost on VALIDATION data.

    Exact for the candidate thresholds considered: transactions are sorted by score, and prefix sums give the
    cost of every (review, reject) pair in one vectorised step. Candidates are every fraud's score plus score
    quantiles in the top 10% of the distribution.
    """
    c = {**C.COST_DEFAULTS, **(costs or {})}
    y = np.asarray(y).astype(int)
    a = np.asarray(amount, dtype=float)
    s = np.asarray(score, dtype=float)
    cand = np.unique(np.concatenate([s[y == 1], np.quantile(s, np.linspace(0.90, 1.0, 200))]))
    if len(cand) > max_candidates:
        cand = cand[np.unique(np.linspace(0, len(cand) - 1, max_candidates).astype(int))]
    cand = np.append(cand, np.inf)                       # "never" (e.g. no reject tier)
    order = np.argsort(-s, kind="stable")
    ss, fy, fa = s[order], y[order], a[order]
    cum_fraud_amt = np.concatenate([[0.0], np.cumsum(fa * fy)])
    cum_legit = np.concatenate([[0], np.cumsum(1 - fy)])
    k = np.array([np.searchsorted(-ss, -t, side="right") for t in cand])  # number of rows with score >= t
    total_fraud = cum_fraud_amt[-1]
    ki, kj = k[:, None], k[None, :]                      # rows: review threshold, cols: reject threshold
    loss = c["fraud_loss_share"] * (total_fraud - cum_fraud_amt[ki] + (1 - c["review_catch_rate"]) * (cum_fraud_amt[ki] - cum_fraud_amt[kj]))
    cost = loss + c["review_cost"] * (ki - kj) + c["false_decline_cost"] * cum_legit[kj]
    valid = cand[:, None] <= cand[None, :]               # t_review <= t_reject
    cost = np.where(valid, cost, np.inf)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    t_review, t_reject = float(cand[i]), float(cand[j])
    return {"t_review": t_review, "t_reject": t_reject,
            "validation_outcome": policy_outcome(y, a, s, t_review, t_reject, c)}


def curves(y, score, max_points: int = 400) -> dict[str, pd.DataFrame]:
    from sklearn.metrics import roc_curve
    p, r, _ = precision_recall_curve(y, score)
    fpr, tpr, _ = roc_curve(y, score)
    def thin(df):
        if len(df) <= max_points:
            return df
        return df.iloc[np.unique(np.linspace(0, len(df) - 1, max_points).astype(int))]
    return {"pr": thin(pd.DataFrame({"recall": r, "precision": p})), "roc": thin(pd.DataFrame({"fpr": fpr, "tpr": tpr}))}
