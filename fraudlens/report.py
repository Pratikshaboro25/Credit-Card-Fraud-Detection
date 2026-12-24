"""Uncertainty for the test-period results (bootstrap), computed from the saved test scores.

The test period contains few frauds (74), so point estimates alone overstate certainty. The resampling treats
transactions as independent draws from the test window: it reflects sampling noise only, not temporal drift,
dependence between transactions of the same card, or how results would differ in another period. We resample test
transactions with replacement (1,000 times, fixed seed) and report 95% percentile intervals, including paired
differences between models (same resample for both), which show whether one model is reliably better.

Run:  python -m fraudlens.report   (also called at the end of the pipeline)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config as C
from . import evaluate as ev

N_BOOT = 1000


def _ci(values) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5))}


def bootstrap(test: pd.DataFrame, summary: dict, metrics: pd.DataFrame, n: int = N_BOOT, seed: int = C.SEED) -> dict:
    sel = summary["selected_model"]
    y = test["Class"].to_numpy()
    rng = np.random.default_rng(seed)
    others = [m for m in metrics["model"].unique() if m != sel]
    thr = float(metrics[(metrics["model"] == sel) & (metrics["split"] == "valid")]["threshold"].iloc[0])
    pol = summary["policy"]
    t_rej = pol["t_reject"] if pol["t_reject"] is not None else np.inf
    s_sel = test[f"score__{sel}"].to_numpy()
    ap_sel, recall, precision, flagged = [], [], [], []
    diffs = {m: [] for m in others}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.sum() == 0:
            continue
        a = average_precision_score(yb, s_sel[idx])
        ap_sel.append(a)
        tm = ev.threshold_metrics(yb, s_sel[idx], thr)
        recall.append(tm["recall"])
        precision.append(tm["precision"] if tm["flagged"] else np.nan)
        d = ev.decide(s_sel[idx], pol["t_review"], t_rej)
        flagged.append(((d != "approve") & (yb == 1)).sum() / yb.sum())
        for m in others:
            diffs[m].append(a - average_precision_score(yb, test[f"score__{m}"].to_numpy()[idx]))
    return {
        "n_resamples": n, "seed": seed, "test_frauds": int(y.sum()),
        "selected_average_precision": _ci(ap_sel),
        "selected_recall_at_f1_threshold": _ci(recall),
        "selected_precision_at_f1_threshold": _ci(precision),
        "policy_fraud_flagged_rate": _ci(flagged),
        "ap_difference_vs": {m: {**_ci(v), "share_selected_better": float(np.mean(np.asarray(v) > 0))} for m, v in diffs.items()},
    }


def add_uncertainty(out_dir=C.PROCESSED_DIR) -> dict:
    summary = json.loads((out_dir / "summary.json").read_text())
    test = pd.read_parquet(out_dir / "test_scores.parquet")
    metrics = pd.read_csv(out_dir / "model_metrics.csv")
    summary["uncertainty"] = bootstrap(test, summary, metrics)
    from .pipeline import _clean_json
    (out_dir / "summary.json").write_text(json.dumps(_clean_json(summary), indent=2), encoding="utf-8")
    return summary["uncertainty"]


if __name__ == "__main__":
    print(json.dumps(add_uncertainty(), indent=2))
