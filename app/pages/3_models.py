import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import GREY, SERIES, chart, download, load_csv, load_parquet, note, num, pct, setup, summary, tag

setup("Model Comparison", "Every model is trained on the training period only. Model choice and thresholds use the "
      "validation period; the test period is scored once at the end.")
S = summary()
m = load_csv("model_metrics")
models = list(dict.fromkeys(m["model"]))
COL = dict(zip(models, SERIES, strict=False))
sel = S["selected_model"]

split = st.segmented_control("Results on", ["validation", "test"], default="test", required=True)
show = m[m["split"] == ("valid" if split == "validation" else "test")].copy()
show["selected"] = np.where(show["model"] == sel, "✓", "")
tag("hist")
st.dataframe(show, hide_index=True, column_order=["selected", "model", "imbalance", "average_precision", "roc_auc", "precision",
                                                   "recall", "f1", "tp", "fp", "fn", "threshold", "fit_seconds"],
             column_config={"selected": " ", "model": "Model", "imbalance": "Imbalance handling",
                            "average_precision": st.column_config.NumberColumn("Average Precision", format="%.3f"),
                            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                            "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
                            "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                            "f1": st.column_config.NumberColumn("F1", format="%.3f"),
                            "tp": st.column_config.NumberColumn("TP", format="%d"), "fp": st.column_config.NumberColumn("FP", format="%d"),
                            "fn": st.column_config.NumberColumn("FN", format="%d"),
                            "threshold": st.column_config.NumberColumn("Threshold (F1-best on validation)", format="%.4f"),
                            "fit_seconds": st.column_config.NumberColumn("Fit (s)", format="%.0f")})
prev = show["prevalence"].iloc[0]
note(f"Precision, recall and F1 use each model's threshold that maximises F1 on validation, applied unchanged to {split}. "
     f"Fraud prevalence in this period is {pct(prev, 3)}: a model that ranks at random scores about that Average Precision, "
     "and 0.5 ROC-AUC. "
     "Accuracy is not shown: predicting 'legitimate' for everything is about 99.8% accurate and catches nothing.")
download(m, "fraudlens_model_metrics.csv", "Download all metrics")

U = S.get("uncertainty")


def verdict(v: dict) -> str:
    if v["low"] <= 0 <= v["high"]:
        return "no"
    return "barely" if min(abs(v["low"]), abs(v["high"])) < 0.005 else "yes"


if U:
    st.subheader("How certain are the test results?")
    ap = U["selected_average_precision"]
    st.markdown(f"The test period has only **{U['test_frauds']} frauds**, so single numbers move a lot with a few cases. "
                f"Resampling test transactions {num(U['n_resamples'])} times gives a 95% range for the selected model's Average Precision "
                f"of **{ap['low']:.3f} to {ap['high']:.3f}**. The table compares it with each alternative on the same resamples.")
    rows = [{"Compared with": k, "AP difference (selected − other), 95% range": f"{v['low']:+.3f} to {v['high']:+.3f}",
             "Resamples where selected is better": pct(v["share_selected_better"], 1),
             "Reliably different?": verdict(v)} for k, v in U["ap_difference_vs"].items()]
    st.dataframe(rows, hide_index=True)
    note("A range that includes zero means the test data cannot separate the two models. The resampling treats test transactions "
         "as independent, so the ranges show sampling noise only: they do not capture drift over time, links between transactions "
         "of the same card, or how the models would do in another period. Selection was made on validation "
         "before looking at test, so a model that happens to score higher on test was not switched in afterwards.")

curves = load_parquet("test_curves")
pick = st.multiselect("Models on the curves (test period)", models, default=[x for x in models if x in (sel, models[0], models[2])])
left, right = st.columns(2)
with left:
    fig = go.Figure()
    for name in pick:
        c = curves[(curves["model"] == name) & (curves["curve"] == "pr")]
        fig.add_scatter(x=c["recall"], y=c["precision"], mode="lines", name=name, line=dict(color=COL[name], width=2.5 if name == sel else 1.5),
                        hovertemplate=f"{name}<br>Recall %{{x:.2f}}<br>Precision %{{y:.2f}}<extra></extra>")
    fig.update_layout(title="Precision–recall curve (test)", xaxis_title="Recall (share of frauds flagged)", yaxis_title="Precision",
                      legend=dict(orientation="v", y=0.02, yanchor="bottom", x=0.02, xanchor="left"))
    chart(fig, "pr", 400)
with right:
    fig = go.Figure()
    for name in pick:
        c = curves[(curves["model"] == name) & (curves["curve"] == "roc")]
        fig.add_scatter(x=c["fpr"], y=c["tpr"], mode="lines", name=name, line=dict(color=COL[name], width=2.5 if name == sel else 1.5),
                        hovertemplate=f"{name}<br>FPR %{{x:.4f}}<br>TPR %{{y:.2f}}<extra></extra>")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dot", width=1), showlegend=False, hoverinfo="skip")
    fig.update_layout(title="ROC curve (test)", xaxis_title="False positive rate", yaxis_title="True positive rate", showlegend=False)
    chart(fig, "roc", 400)
note("ROC-AUC does not depend on the fraud rate: it measures how well frauds are ranked above legitimate transactions across "
     "all thresholds. With about 770 legitimate transactions per fraud in the test period, though, a false-positive rate that looks tiny on the ROC "
     "curve can still mean many false alarms per fraud found. Precision–recall curves show that directly, so they say more about "
     "the fraud class and review workload here. Straight segments mean many transactions share the same score: "
     "the weighted logistic regressions push many frauds (and a few legitimate transactions) to a probability of exactly 1.0, "
     "which is also why their F1-best threshold is 1.0.")

st.subheader("Class weights vs SMOTE (validation Average Precision)")
v = m[(m["split"] == "valid") & m["family"].isin(["Logistic Regression", "Random Forest"])]
fig = go.Figure()
for i, strat in enumerate(["none", "class weights", "SMOTE"]):
    d = v[v["imbalance"] == strat]
    fig.add_bar(x=d["family"], y=d["average_precision"], name=strat, marker_color=SERIES[i],
                hovertemplate=f"{strat}<br>%{{x}}: AP %{{y:.3f}}<extra></extra>")
fig.update_layout(barmode="group", yaxis_title="Average Precision (validation)", yaxis_range=[0, 1])
chart(fig, "imb", 320)
note("SMOTE creates synthetic frauds only inside the training data (inside the pipeline), never in validation or test.")

st.subheader(f"What drives the selected model ({sel})")
imp = load_csv("feature_importance").head(12).iloc[::-1]
fig = go.Figure(go.Bar(x=imp["ap_drop_mean"], y=imp["feature"], orientation="h", marker_color=SERIES[0],
                       error_x=dict(type="data", array=imp["ap_drop_std"], color=GREY, thickness=1),
                       hovertemplate="%{y}: AP drops by %{x:.3f} when shuffled<extra></extra>"))
fig.update_layout(title="Permutation importance on validation (drop in Average Precision when a feature is shuffled)")
chart(fig, "imp", 420)
note("V1–V28 are anonymised principal components released by the data owner. We can say which components matter, "
     "not what they mean (for example, no component can be read as 'merchant' or 'location').")
_ = num
