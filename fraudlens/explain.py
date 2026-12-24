"""Global and per-transaction explanations.

* Logistic regression: exact per-feature contribution to the log-odds = coefficient x standardised value.
* LightGBM: TreeSHAP contributions from LightGBM itself (predict(..., pred_contrib=True)), no extra library.
* Random forest: path decomposition ("Saabas" / treeinterpreter): along each tree's decision path, the change in
  the node's fraud share at every split is credited to that split's feature, then averaged over trees. It is
  fast and exact in the sense that bias + contributions = the forest's score, but unlike SHAP it can over-credit
  features split on near the root. Units: change in the forest's risk score. The score is the average leaf fraud
  share over trees (with class weights); it is NOT calibrated, so it ranks risk but is not a reliable probability.
Contributions are relative to the model's average prediction. V1-V28 are anonymised PCA components: an explanation
can say "V14 pushed the score up", never what V14 means in the real world.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C

RISK_SCORE = "uncalibrated risk score"


def _final_step(model):
    return model.steps[-1][1] if hasattr(model, "steps") else model


def units(model) -> str:
    est = _final_step(model)
    return RISK_SCORE if est.__class__.__name__ == "RandomForestClassifier" else "log-odds"


def _forest_path_contributions(rf, x: np.ndarray) -> np.ndarray:
    from scipy import sparse
    out = np.zeros((x.shape[0], x.shape[1]))
    for tree in rf.estimators_:
        t = tree.tree_
        frac = t.value[:, 0, :] / t.value[:, 0, :].sum(axis=1, keepdims=True)
        p1 = frac[:, 1]
        parent = np.full(t.node_count, -1)
        for side in (t.children_left, t.children_right):
            kids = np.where(side >= 0)[0]
            parent[side[kids]] = kids
        rows = np.where(parent >= 0)[0]
        m = sparse.csr_matrix((p1[rows] - p1[parent[rows]], (rows, t.feature[parent[rows]])), shape=(t.node_count, x.shape[1]))
        out += np.asarray((tree.decision_path(x.astype(np.float32)) @ m).todense())
    return out / len(rf.estimators_)


def contributions(model, x: np.ndarray) -> np.ndarray:
    """(n, n_features) array of additive contributions (see `units`)."""
    est = _final_step(model)
    if hasattr(est, "coef_"):
        scaler = model.named_steps["scale"]
        return (x - scaler.mean_) / scaler.scale_ * est.coef_[0]
    if est.__class__.__name__ == "LGBMClassifier":
        return est.predict(x, pred_contrib=True, raw_score=True)[:, :-1]
    return _forest_path_contributions(est, x)


def top_contributions(contrib: np.ndarray, k: int = 6) -> pd.DataFrame:
    """Long table: row, rank, feature, contribution (largest absolute contributions first)."""
    idx = np.argsort(-np.abs(contrib), axis=1)[:, :k]
    rows = np.repeat(np.arange(len(contrib)), k)
    feats = idx.ravel()
    return pd.DataFrame({"row": rows, "rank": np.tile(np.arange(1, k + 1), len(contrib)),
                         "feature": np.array(C.FEATURES)[feats], "contribution": contrib[rows, feats]})


def permutation(model, x: np.ndarray, y: np.ndarray, seed: int = C.SEED, repeats: int = 3) -> pd.DataFrame:
    r = permutation_importance(model, x, y, scoring="average_precision", n_repeats=repeats, random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": C.FEATURES, "ap_drop_mean": r.importances_mean, "ap_drop_std": r.importances_std})
            .sort_values("ap_drop_mean", ascending=False).reset_index(drop=True))
