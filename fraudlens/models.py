"""Candidate models. Every candidate is a pipeline fitted on the training split only.

Imbalance strategies compared: none, class weighting, SMOTE oversampling. SMOTE sits inside an imblearn Pipeline,
so it is applied only when fitting (training data) and never to validation or test rows.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

BASELINE_FEATURES = ["log_amount", "hour"]


class AmountTimeBaseline:
    """Simple baseline: logistic regression on amount and hour only (no anonymised V features).
    Answers: how far can you get with the two features a business analyst can see?"""

    def __init__(self, seed: int = C.SEED):
        self.model = Pipeline([("scale", StandardScaler()),
                               ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed))])
        self.cols = [C.FEATURES.index(c) for c in BASELINE_FEATURES]

    def fit(self, x, y):
        self.model.fit(np.asarray(x)[:, self.cols], y)
        return self

    def predict_proba(self, x):
        return self.model.predict_proba(np.asarray(x)[:, self.cols])


def _lr(class_weight=None, smote=False, seed=C.SEED):
    steps = [("scale", StandardScaler())]
    if smote:
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("lr", LogisticRegression(class_weight=class_weight, max_iter=2000, random_state=seed)))
    return ImbPipeline(steps) if smote else Pipeline(steps)


def _rf(class_weight=None, smote=False, seed=C.SEED):
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt", class_weight=class_weight,
                                n_jobs=1, random_state=seed)
    if smote:
        return ImbPipeline([("smote", SMOTE(random_state=seed)), ("rf", rf)])
    return rf


def _lgbm(seed=C.SEED):
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              scale_pos_weight=10.0, random_state=seed, n_jobs=1, verbose=-1, deterministic=True,
                              force_row_wise=True)


def candidates(seed: int = C.SEED) -> dict[str, object]:
    return {
        "Baseline (amount + hour)": AmountTimeBaseline(seed),
        "Logistic Regression": _lr(seed=seed),
        "Logistic Regression + class weights": _lr("balanced", seed=seed),
        "Logistic Regression + SMOTE": _lr(smote=True, seed=seed),
        "Random Forest": _rf(seed=seed),
        "Random Forest + class weights": _rf("balanced_subsample", seed=seed),
        "Random Forest + SMOTE": _rf(smote=True, seed=seed),
        "LightGBM": _lgbm(seed),
    }


FAMILY = {
    "Baseline (amount + hour)": "Baseline",
    "Logistic Regression": "Logistic Regression", "Logistic Regression + class weights": "Logistic Regression",
    "Logistic Regression + SMOTE": "Logistic Regression",
    "Random Forest": "Random Forest", "Random Forest + class weights": "Random Forest", "Random Forest + SMOTE": "Random Forest",
    "LightGBM": "LightGBM",
}
IMBALANCE = {
    "Baseline (amount + hour)": "class weights",
    "Logistic Regression": "none", "Logistic Regression + class weights": "class weights", "Logistic Regression + SMOTE": "SMOTE",
    "Random Forest": "none", "Random Forest + class weights": "class weights", "Random Forest + SMOTE": "SMOTE",
    "LightGBM": "scale_pos_weight = 10",
}
