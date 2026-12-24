import plotly.graph_objects as go
import streamlit as st
from common import DECISION_COLORS, FRAUD, LEGIT, chart, download, load_parquet, note, num, pct, score_col, setup, summary, tag

from fraudlens import evaluate as ev

S = summary()
sel = S["selected_model"]
pol = S["policy"]
setup("Fraud Risk Scoring", f"Historical model evaluation: saved scores from the selected model ({sel}) for the test-period "
      "transactions, routed by the decision policy chosen on the validation period. This page does not score new transactions "
      "live. Pick a transaction to see what pushed its score up or down.")
tag("hist")

test = load_parquet("test_scores")
expl = load_parquet("test_explanations")
t_rev = pol["t_review"]
t_rej = pol["t_reject"] if pol["t_reject"] is not None else float("inf")
test = test.assign(score=test[score_col(sel)], decision=ev.decide(test[score_col(sel)], t_rev, t_rej),
                   label=test["Class"].map({0: "Legitimate", 1: "Fraud"}))

c = st.columns(3)
for col, d in zip(c, ["approve", "review", "reject"], strict=True):
    sub = test[test["decision"] == d]
    col.metric({"approve": "Approve", "review": "Manual review", "reject": "Flag for potential rejection"}[d],
               num(len(sub)), f"{num(sub['Class'].sum())} actual frauds", delta_color="off", delta_arrow="off", border=True)
note(f"Policy: approve below {t_rev:.4f}; manual review from {t_rev:.4f}"
     + (f"; flag for rejection from {t_rej:.4f}." if pol["t_reject"] is not None else "; no automatic rejection tier."))

f1, f2, f3, f4 = st.columns([1.2, 1, 1, 1])
dec = f1.multiselect("Decision", ["approve", "review", "reject"], default=["review", "reject"])
lab = f2.multiselect("Actual label", ["Fraud", "Legitimate"], default=["Fraud", "Legitimate"])
min_amt = f3.number_input("Minimum amount", min_value=0.0, value=0.0, step=10.0)
search = f4.text_input("Transaction id", placeholder="e.g. 271234").strip()
view = test[test["decision"].isin(dec) & test["label"].isin(lab) & (test["Amount"] >= min_amt)]
if search:
    if not search.isdigit():
        st.warning("Transaction ids are whole numbers.")
        view = view.iloc[0:0]
    else:
        view = test[test["txn_id"] == int(search)]
        if view.empty:
            st.warning(f"No test-period transaction with id {search}.")
view = view.sort_values("score", ascending=False)
st.caption(f"{num(len(view))} transactions shown (highest risk first)")
table = view[["txn_id", "hour", "Amount", "score", "decision", "label"]]
st.dataframe(table.head(1000), hide_index=True, column_config={
    "txn_id": st.column_config.NumberColumn("Transaction id", format="%d"), "hour": "Hour of cycle",
    "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
    "score": st.column_config.ProgressColumn("Risk score (uncalibrated)", format="%.4f", min_value=0.0, max_value=1.0,
                                             help="Relative risk from the model; not a calibrated fraud probability"),
    "decision": "Decision", "label": "Actual label"})
download(table, "fraudlens_scored_transactions.csv", "Download these transactions")

if not view.empty:
    pick = st.selectbox("Explain a transaction", view["txn_id"].head(200).tolist(),
                        format_func=lambda i: f"#{i} · score {float(view.loc[view['txn_id'] == i, 'score'].iloc[0]):.4f}")
    row = test[test["txn_id"] == pick].iloc[0]
    e = expl[expl["txn_id"] == pick].sort_values("rank", ascending=False)
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f"**Transaction #{pick}**")
        st.metric("Risk score (uncalibrated)", f"{row['score']:.4f}", border=True)
        st.metric("Decision", row["decision"].capitalize(), border=True)
        st.metric("Amount", f"{row['Amount']:,.2f}", border=True)
        st.markdown(f"Actual label: **{row['label']}**")
    with b:
        fig = go.Figure(go.Bar(x=e["contribution"], y=e["feature"], orientation="h",
                               marker_color=[FRAUD if v > 0 else LEGIT for v in e["contribution"]],
                               hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
        u = S.get("explanation_units", "log-odds")
        fig.update_layout(title=f"Top factors behind this score (contribution to {u})", xaxis_title="← lowers risk · raises risk →")
        chart(fig, "ex", 330)
    note("Contributions are relative to the model's average prediction and add up (with the base value) to this transaction's "
         f"score, in {S.get('explanation_units', 'log-odds')} units. Only the six largest are shown. V-features are anonymised PCA "
         "components, so explanations name components, not real-world causes."
         + (" For the random forest, contributions come from decision-path decomposition, which is fast and additive but can "
            "over-credit features used near the top of the trees. The forest's score ranks risk but is not calibrated: read it as a "
            "relative risk score, not as the probability that a transaction is fraud."
            if S.get("explanation_units", "").startswith("uncalibrated") else ""))
_ = (DECISION_COLORS, pct)
