import plotly.graph_objects as go
import streamlit as st
from common import FRAUD, LEGIT, chart, download, load_csv, load_parquet, note, num, pct, setup, summary

setup("Transaction Analytics", "Fraud prevalence, amounts and time patterns. Aggregates are computed with DuckDB SQL "
      "(sql/analytics.sql) over all transactions after removing exact duplicates.")
S = summary()
v = S["dataset"]["validation"]

c = st.columns(4)
c[0].metric("Source rows", num(v["rows"]), border=True)
c[1].metric("Exact duplicate rows removed", num(v["duplicate_rows"]), border=True, help=f"{v['duplicate_frauds']} of them labelled fraud")
c[2].metric("Missing values", num(v["missing_values"]), border=True)
c[3].metric("Zero-amount rows (source)", num(v["zero_amounts"]), border=True)

hourly = load_csv("sql_hourly")
f1, f2 = st.columns([1, 2])
day = f1.segmented_control("Day", ["Both", "Day 1", "Day 2"], default="Both", required=True)
h = hourly if day == "Both" else hourly[hourly["day"] == int(day[-1])]
fig = go.Figure()
fig.add_scatter(x=h["hour_index"], y=h["fraud_rate"], mode="markers", name="Hourly fraud rate",
                marker=dict(color=FRAUD, size=7, opacity=0.5),
                customdata=h[["frauds", "transactions"]].to_numpy(),
                hovertemplate="Hour %{x}: %{y:.3%}<br>%{customdata[0]} frauds / %{customdata[1]:,}<extra></extra>")
fig.add_scatter(x=h["hour_index"], y=h["fraud_rate_rolling_3h"], mode="lines", name="3-hour rolling rate",
                line=dict(color=FRAUD, width=2), hovertemplate="Hour %{x}: %{y:.3%} (3-h rolling)<extra></extra>")
fig.update_layout(title="Fraud rate by hour since the first transaction", yaxis_tickformat=".2%", xaxis_title="Hours since start")
chart(fig, "rate", 340)
note("Rates in low-volume hours rest on few transactions, so single hours are noisy; the rolling line smooths this.")

left, right = st.columns(2)
bands = load_csv("sql_amount_bands")
with left:
    fig = go.Figure(go.Bar(x=bands["band"], y=bands["fraud_rate"], marker_color=FRAUD,
                           customdata=bands[["frauds", "transactions"]].to_numpy(),
                           hovertemplate="Amount %{x}<br>Fraud rate %{y:.3%}<br>%{customdata[0]} / %{customdata[1]:,}<extra></extra>"))
    fig.update_layout(title="Fraud rate by transaction amount", xaxis_title="Amount band (dataset units)", yaxis_tickformat=".2%",
                      xaxis_type="category")
    chart(fig, "band", 330)
with right:
    fig = go.Figure(go.Bar(x=bands["band"], y=bands["share_of_all_frauds"], marker_color=LEGIT,
                           hovertemplate="Amount %{x}<br>%{y:.1%} of all frauds<extra></extra>"))
    fig.update_layout(title="Where the frauds are: share of all frauds by amount", xaxis_title="Amount band", yaxis_tickformat=".0%",
                      xaxis_type="category")
    chart(fig, "share", 330)

st.subheader("Amount profile by class")
ov = load_csv("sql_overview")
st.dataframe(ov, hide_index=True, column_config={
    "class": "Class", "transactions": st.column_config.NumberColumn("Transactions", format="%d"),
    "share_of_transactions": st.column_config.NumberColumn("% of transactions", format="percent"),
    "total_amount": st.column_config.NumberColumn("Total amount", format="%.0f"),
    "share_of_amount": st.column_config.NumberColumn("% of amount", format="percent"),
    "mean_amount": st.column_config.NumberColumn("Mean", format="%.2f"), "median_amount": st.column_config.NumberColumn("Median", format="%.2f"),
    "p95_amount": st.column_config.NumberColumn("95th pct", format="%.2f"), "max_amount": st.column_config.NumberColumn("Max", format="%.2f"),
    "zero_amount_transactions": st.column_config.NumberColumn("Zero-amount", format="%d")})
conc = load_csv("sql_fraud_amount_concentration")
note("Fraud value is concentrated: " + "; ".join(f"the largest {pct(r.top_share, 0)} of frauds carry {pct(r.share_of_fraud_amount, 0)} of fraud value"
                                                 for r in conc.itertuples()) + ".")

st.subheader("Explore test-period transactions")
test = load_parquet("test_scores")[["txn_id", "Time", "hour", "Amount", "Class"]]
a1, a2, a3 = st.columns(3)
cls = a1.multiselect("Class", ["Legitimate", "Fraud"], default=["Legitimate", "Fraud"])
amin, amax = float(test["Amount"].min()), float(test["Amount"].max())
lo, hi = a2.slider("Amount range", amin, amax, (amin, amax))
hrs = a3.slider("Hour of cycle", 0, 23, (0, 23))
view = test[test["Class"].map({0: "Legitimate", 1: "Fraud"}).isin(cls) & test["Amount"].between(lo, hi) & test["hour"].between(*hrs)]
if view.empty:
    st.info("No transactions match these filters.")
else:
    st.caption(f"{num(len(view))} transactions, {num(view['Class'].sum())} frauds ({pct(view['Class'].mean(), 3)})")
    st.caption("Showing the first 500 in time order; the download contains all matching rows.")
    st.dataframe(view.head(500).assign(Class=view["Class"].head(500).map({0: "Legitimate", 1: "Fraud"})), hide_index=True,
                 column_config={"txn_id": st.column_config.NumberColumn("Transaction id", format="%d"),
                                "Time": st.column_config.NumberColumn("Seconds since start", format="%d"),
                                "hour": "Hour of cycle", "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
                                "Class": "Actual label"})
    download(view, "fraudlens_transactions_filtered.csv", "Download filtered transactions")
dl1, dl2 = st.columns(2)
with dl1:
    download(hourly, "fraudlens_hourly.csv", "Download hourly table", key="dl_h")
with dl2:
    download(bands, "fraudlens_amount_bands.csv", "Download amount bands", key="dl_b")
