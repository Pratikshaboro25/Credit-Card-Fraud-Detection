import plotly.graph_objects as go
import streamlit as st
from common import FRAUD, LEGIT, amt, chart, load_csv, load_parquet, note, num, pct, score_col, setup, summary, tag

from fraudlens import evaluate as ev

S = summary()
setup("Executive Risk Overview",
      "Two days of real (anonymised) card transactions from September 2013. Transactions are put in time order and split by count: "
      "models are trained on the first 60%, tuned on the next 20% and evaluated once on the last 20%.")
ov = load_csv("sql_overview").set_index("class")
hourly = load_csv("sql_hourly")
test = load_parquet("test_scores")
sel = S["selected_model"]
pol = S["policy"]
tm = S["test_metrics_selected"]

U = S.get("uncertainty", {}).get("selected_average_precision")
ci = f" 95% bootstrap range {U['low']:.3f}–{U['high']:.3f}." if U else ""
total = ov["transactions"].sum()
c = st.columns(5)
c[0].metric("Transactions", num(total), border=True, help="After removing 1,081 exact duplicate rows")
c[1].metric("Fraud rate", pct(ov.loc["Fraud", "transactions"] / total, 3), border=True,
            help=f"{num(ov.loc['Fraud', 'transactions'])} frauds")
c[2].metric("Fraud share of amount", pct(ov.loc["Fraud", "share_of_amount"], 2), border=True)
short = sel.replace("Random Forest", "RF").replace("Logistic Regression", "LR").replace("class weights", "weights")
c[3].metric("Selected model", short, border=True,
            help=f"{sel}. {S['selection_rule']}")
c[4].metric("Test Average Precision", f"{tm['average_precision']:.3f}", border=True,
            help=f"Fraud prevalence in test = {pct(tm['prevalence'], 3)}, which is what a random ranking scores. "
                 f"ROC-AUC {tm['roc_auc']:.3f}.{ci}")

st.subheader("What the decision policy did on the test period")
tag("hist")
o = pol["test"]
k = st.columns(5)
k[0].metric("Frauds flagged", f"{num(o['fraud_flagged'])} of {num(o['frauds'])}", border=True,
            help="Actual frauds sent to review or rejection. How many would be stopped depends on reviewers; see the simulator.")
k[1].metric("Frauds approved", num(o["fraud_approved"]), border=True)
k[2].metric("Sent to manual review", num(o["reviewed"]), border=True, help=f"{num(o['legit_reviewed'])} of them legitimate")
k[3].metric("Flagged for rejection", num(o["rejected"]), border=True, help=f"{num(o['legit_rejected'])} of them legitimate")
k[4].metric("Legit flagged", num(o["legit_reviewed"] + o["legit_rejected"]), border=True,
            help=f"out of {num(o['transactions'] - o['frauds'])} legitimate test transactions")
note(f"Thresholds were chosen on the validation period: review if score ≥ {pol['t_review']:.4f}"
     + (f", flag for rejection if score ≥ {pol['t_reject']:.4f}." if pol["t_reject"] is not None else "; no rejection tier.")
     + f" The test period covers about {(test['Time'].max() - test['Time'].min()) / 3600:.1f} hours and {num(o['frauds'])} frauds, so treat these "
     "counts as indicative. They come from real labels. Frauds prevented and costs depend on assumptions (simulator).")

left, right = st.columns(2)
with left:
    fig = go.Figure(go.Bar(x=hourly["hour_index"], y=hourly["transactions"], marker_color=LEGIT,
                           hovertemplate="Hour %{x}<br>%{y:,} transactions<extra></extra>"))
    fig.update_layout(title="Transactions per hour since the first transaction", xaxis_title="Hours since start (0–47)")
    chart(fig, "vol", 320)
with right:
    fig = go.Figure(go.Bar(x=hourly["hour_index"], y=hourly["frauds"], marker_color=FRAUD,
                           hovertemplate="Hour %{x}<br>%{y} frauds<extra></extra>"))
    fig.update_layout(title="Frauds per hour", xaxis_title="Hours since start (0–47)")
    chart(fig, "fr", 320)
note("Clock time is not published: hour 0 is the first transaction, not midnight. Volume drops in a regular "
     "night-like trough while fraud counts do not, so the fraud rate rises in those hours (see Transaction Analytics).")

st.subheader("Data splits")
sp = load_csv("sql_split_summary")
st.dataframe(sp, hide_index=True, column_config={
    "split": "Split", "transactions": st.column_config.NumberColumn("Transactions", format="%d"),
    "frauds": st.column_config.NumberColumn("Frauds", format="%d"),
    "fraud_rate": st.column_config.NumberColumn("Fraud rate", format="%.4f"),
    "from_hour": st.column_config.NumberColumn("From hour", format="%.1f"),
    "to_hour": st.column_config.NumberColumn("To hour", format="%.1f"),
    "fraud_amount": st.column_config.NumberColumn("Fraud amount", format="%.0f")})
_ = (amt, score_col, ev)
