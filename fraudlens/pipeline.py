"""End-to-end, reproducible FraudLens pipeline.

  raw CSV (verified MD5) -> validate -> drop exact duplicates -> row-level features -> chronological split
  -> DuckDB analytics -> fit every candidate on TRAIN -> choose model + thresholds on VALIDATION
  -> evaluate once on TEST -> explanations -> data/processed/

Run:  python -m fraudlens.pipeline
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

from . import analytics, data, explain, models
from . import config as C
from . import evaluate as ev


def _clean_json(o):
    if isinstance(o, dict):
        return {k: _clean_json(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean_json(v) for v in o]
    if isinstance(o, float | np.floating):
        return None if (math.isnan(o) or math.isinf(o)) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run(df_raw: pd.DataFrame, out_dir=C.PROCESSED_DIR, seed: int = C.SEED, verbose: bool = True) -> dict:
    t0 = time.time()
    log = (lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)) if verbose else (lambda *a: None)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = data.validate(df_raw)
    df = data.chronological_split(data.add_features(data.clean(df_raw)))
    log("rows", report.rows, "duplicates dropped", report.duplicate_rows, "kept", len(df))

    tables = analytics.run(df)
    for name, t in tables.items():
        t.to_csv(out_dir / f"sql_{name}.csv", index=False)

    parts = {s: df[df["split"] == s] for s in ("train", "valid", "test")}
    X = {s: p[C.FEATURES].to_numpy(float) for s, p in parts.items()}
    Y = {s: p["Class"].to_numpy(int) for s, p in parts.items()}

    fitted, scores, rows = {}, {"valid": {}, "test": {}}, []
    for name, m in models.candidates(seed).items():
        t = time.time()
        m.fit(X["train"], Y["train"])
        fitted[name] = m
        for s in ("valid", "test"):
            scores[s][name] = m.predict_proba(X[s])[:, 1]
        # F1-optimal threshold chosen on validation, then applied unchanged to test.
        thr = ev.best_f1_threshold(Y["valid"], scores["valid"][name])
        for s in ("valid", "test"):
            rows.append({"model": name, "family": models.FAMILY[name], "imbalance": models.IMBALANCE[name], "split": s,
                         **ev.ranking_metrics(Y[s], scores[s][name]), **ev.threshold_metrics(Y[s], scores[s][name], thr),
                         "fit_seconds": round(time.time() - t, 1)})
        log(f"{name}: valid AP {rows[-2]['average_precision']:.4f}")
    metrics = pd.DataFrame(rows)
    val = metrics[metrics["split"] == "valid"].set_index("model")
    selected = str(val["average_precision"].idxmax())       # selection uses validation only
    log("selected", selected)

    # Decision policy on validation (hypothetical default costs), evaluated once on test.
    pol = ev.choose_policy(Y["valid"], parts["valid"]["Amount"], scores["valid"][selected])
    test_policy = ev.policy_outcome(Y["test"], parts["test"]["Amount"], scores["test"][selected], pol["t_review"], pol["t_reject"])

    # Explanations for the selected model.
    imp = explain.permutation(fitted[selected], X["valid"], Y["valid"], seed=seed)
    contrib = explain.contributions(fitted[selected], X["test"])
    top = explain.top_contributions(contrib)
    top["txn_id"] = parts["test"]["txn_id"].to_numpy()[top["row"]]
    lr_name = "Logistic Regression + class weights"
    lr_coef = pd.DataFrame({"feature": C.FEATURES, "coefficient": fitted[lr_name].named_steps["lr"].coef_[0]})
    log("explanations done")

    # Outputs.
    metrics.to_csv(out_dir / "model_metrics.csv", index=False)
    imp.to_csv(out_dir / "feature_importance.csv", index=False)
    lr_coef.to_csv(out_dir / "lr_coefficients.csv", index=False)
    top.drop(columns="row").to_parquet(out_dir / "test_explanations.parquet", index=False)
    test = parts["test"][["txn_id", "Time", "Amount", "Class", "hour", "day"]].copy()
    for name in fitted:
        test[f"score__{name}"] = scores["test"][name].astype("float32")
    test.to_parquet(out_dir / "test_scores.parquet", index=False)
    curves = []
    for name in fitted:
        for kind, c in ev.curves(Y["test"], scores["test"][name]).items():
            curves.append(c.assign(model=name, curve=kind))
    pd.concat(curves).to_parquet(out_dir / "test_curves.parquet", index=False)

    summary = {
        "dataset": {"source": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud", "licence": "DbCL v1.0",
                    "md5": C.RAW_MD5, "validation": report.as_dict(), "rows_after_dedup": len(df)},
        "splits": tables["split_summary"].to_dict("records"),
        "selected_model": selected,
        "selection_rule": "highest validation Average Precision",
        "explanation_units": explain.units(fitted[selected]),
        "f1_threshold": float(val.loc[selected, "threshold"]),
        "policy": {"t_review": pol["t_review"], "t_reject": pol["t_reject"], "costs": C.COST_DEFAULTS,
                   "validation": pol["validation_outcome"], "test": test_policy},
        "test_metrics_selected": metrics[(metrics["model"] == selected) & (metrics["split"] == "test")].iloc[0].to_dict(),
        "seed": seed,
    }
    summary = _clean_json(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from .report import add_uncertainty
    summary["uncertainty"] = add_uncertainty(out_dir)
    log("done")
    return {"summary": summary, "metrics": metrics, "fitted": fitted, "df": df, "scores": scores}


def main() -> None:
    run(data.load_raw())


if __name__ == "__main__":
    main()
