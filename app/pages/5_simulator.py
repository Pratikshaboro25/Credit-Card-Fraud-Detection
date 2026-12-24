import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import FRAUD, SERIES, amt, chart, download, load_parquet, note, num, pct, score_col, setup, summary, tag

from fraudlens import config as C
from fraudlens import evaluate as ev
from fraudlens.evaluate import tradeoff_grid

S = summary()
sel = S["selected_model"]
pol = S["policy"]
setup("Threshold & Cost Simulator", "Move the thresholds and cost assumptions to see the trade-off between frauds flagged, "
      "legitimate customers flagged and review workload on the test period, using the saved test-period scores.")
test = load_parquet("test_scores")
score = test[score_col(sel)].to_numpy()
y, amount = test["Class"].to_numpy(), test["Amount"].to_numpy()
hours = (test["Time"].max() - test["Time"].min()) / 3600

if "t_review" not in st.session_state or st.session_state.get("reset"):
    st.session_state.t_review = float(pol["t_review"])
    st.session_state.t_reject = float(pol["t_reject"]) if pol["t_reject"] is not None else 1.0
    st.session_state.reset = False

st.subheader("1 · Decision thresholds (risk score)")
a, b, c = st.columns([1, 1, 0.7])
t_rev = a.number_input("Send to manual review at score ≥", 0.0, 1.0, key="t_review", step=0.001, format="%.4f")
t_rej = b.number_input("Flag for potential rejection at score ≥", 0.0, 1.0, key="t_reject", step=0.001, format="%.4f",
                       help="Set to 1.0 to switch off the rejection tier (every flagged transaction is reviewed)")
if c.button("Reset to validation-chosen policy", icon=":material/restart_alt:"):
    st.session_state.reset = True
    st.rerun()

st.subheader("2 · Cost assumptions")
tag("hypo")
d = st.columns(4)
review_cost = d[0].number_input("Cost per manual review", 0.0, 10_000.0, C.COST_DEFAULTS["review_cost"], 1.0)
decline_cost = d[1].number_input("Cost per legitimate transaction declined", 0.0, 10_000.0, C.COST_DEFAULTS["false_decline_cost"], 5.0)
loss_share = d[2].slider("Share of a missed fraud's amount lost", 0, 100, int(C.COST_DEFAULTS["fraud_loss_share"] * 100), format="%d%%") / 100
catch = d[3].slider("Reviewers catch this share of reviewed frauds", 0, 100, int(C.COST_DEFAULTS["review_catch_rate"] * 100), format="%d%%") / 100
costs = {"review_cost": review_cost, "false_decline_cost": decline_cost, "fraud_loss_share": loss_share, "review_catch_rate": catch}

if t_rev > t_rej:
    st.error("The review threshold must be at or below the rejection threshold.")
    st.stop()
o = ev.policy_outcome(y, amount, score, t_rev, t_rej if t_rej < 1.0 else np.inf, costs)

st.subheader("3 · Outcome on the test period")
tag("hist")
flagged = o["fraud_flagged"]
k = st.columns(5)
k[0].metric("Frauds flagged", f"{num(flagged)} of {num(o['frauds'])}", pct(o["fraud_flagged_rate"]), delta_color="off", delta_arrow="off",
            border=True, help="Actual frauds the policy sent to review or rejection (from historical labels)")
k[1].metric("Frauds approved", num(o["fraud_approved"]), border=True, help="Actual frauds the policy let through without review")
k[2].metric("Legit flagged", num(o["legit_reviewed"] + o["legit_rejected"]),
            f"{num(o['legit_rejected'])} declined", delta_color="off", delta_arrow="off", border=True)
k[3].metric("Manual reviews", num(o["reviewed"]), f"≈ {o['reviewed'] / hours * 24:,.0f} per day", delta_color="off", delta_arrow="off", border=True,
            help=f"The test period covers {hours:.1f} hours; the per-day figure simply scales that window")
k[4].metric("Precision of flags", pct(flagged / max(o["reviewed"] + o["rejected"], 1)), border=True,
            help="Share of reviewed or rejected transactions that were actually fraud")

tag("hypo")
e = st.columns(2)
e[0].metric("Expected frauds prevented", f"{o['fraud_prevented_expected']:.1f} of {num(o['frauds'])}", pct(o["fraud_prevented_rate_expected"]),
            delta_color="off", delta_arrow="off", border=True,
            help=f"Rejected frauds ({num(o['fraud_rejected'])}) + reviewed frauds ({num(o['fraud_reviewed'])}) × reviewer catch rate ({pct(catch, 0)})")
e[1].metric("Expected frauds missed", f"{o['fraud_missed_expected']:.1f}", border=True,
            help=f"Approved frauds ({num(o['fraud_approved'])}) + reviewed frauds that reviewers would let through "
                 f"({num(o['fraud_reviewed'])} × {pct(1 - catch, 0)})")
h = st.columns(4)
h[0].metric("Estimated fraud loss", amt(o["cost_fraud_loss"]), border=True)
h[1].metric("Review cost", amt(o["cost_reviews"]), border=True)
h[2].metric("False-decline cost", amt(o["cost_false_declines"]), border=True)
h[3].metric("Total vs approving everything", amt(o["cost_total"]), f"{amt(o['cost_total'] - o['cost_no_model'])} vs {amt(o['cost_no_model'])}",
            delta_color="inverse", border=True)
note("Flagged counts are measured on historical labels. Prevented and missed counts and all amounts depend on the assumptions above, "
     "in the dataset's own amount units. They are not measured savings: the dataset has no review outcomes, costs, chargeback data or "
     "customer-impact data.")

# Trade-off curves: vary the review threshold up to the rejection threshold, keep the rejection threshold fixed.
reject_at = t_rej if t_rej < 1.0 else np.inf
grid = tradeoff_grid(score, t_rej)
rows = []
for t in grid:
    r = ev.policy_outcome(y, amount, score, float(t), reject_at, costs)
    rows.append({"t_review": float(t), "reviews": r["reviewed"], "frauds_flagged": r["fraud_flagged"],
                 "prevented_expected": r["fraud_prevented_expected"], "total_cost": r["cost_total"]})
tr = pd.DataFrame(rows, columns=["t_review", "reviews", "frauds_flagged", "prevented_expected", "total_cost"])
if len(tr) < 2:
    st.info("With the rejection threshold this low there is no review band left to vary, so the trade-off charts are not shown. "
            "Raise the rejection threshold to see them.")
else:
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Scatter(x=tr["reviews"], y=tr["frauds_flagged"], mode="lines", line=dict(color=SERIES[0], width=2),
                                   customdata=tr["t_review"],
                                   hovertemplate="%{x:,} reviews → %{y:.0f} frauds flagged<br>review threshold %{customdata:.4f}<extra></extra>"))
        fig.add_scatter(x=[o["reviewed"]], y=[flagged], mode="markers", marker=dict(size=11, color=SERIES[1], line=dict(color="#fff", width=2)),
                        name="current", hoverinfo="skip")
        fig.update_layout(title="Review workload vs frauds flagged (historical)", xaxis_title="Manual reviews (test period)",
                          yaxis_title="Frauds flagged", showlegend=False)
        chart(fig, "work", 340)
    with right:
        fig = go.Figure(go.Scatter(x=tr["t_review"], y=tr["total_cost"], mode="lines", line=dict(color=FRAUD, width=2),
                                   hovertemplate="Review at ≥ %{x:.4f}: total %{y:,.0f}<extra></extra>"))
        log_x = bool((tr["t_review"] > 0).all())
        if not log_x or t_rev > 0:
            fig.add_vline(x=t_rev, line=dict(color=SERIES[1], dash="dot"))
        fig.update_layout(title="Hypothetical total cost by review threshold", xaxis_title="Review threshold (score)", yaxis_title="Total cost")
        if log_x:
            fig.update_layout(xaxis_type="log", xaxis_dtick=1, xaxis_tickformat=".3~f")
        chart(fig, "cost", 340)
scen = pd.DataFrame([{**costs, "t_review": t_rev, "t_reject": t_rej, **o}])
download(scen, "fraudlens_scenario.csv", "Download this scenario")
