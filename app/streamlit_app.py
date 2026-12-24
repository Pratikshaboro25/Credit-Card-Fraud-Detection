"""FraudLens: credit card fraud detection and risk decisioning."""

import streamlit as st

st.set_page_config(page_title="FraudLens", page_icon=":material/shield:", layout="wide")

pages = [
    st.Page("pages/1_overview.py", title="Executive Risk Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_transactions.py", url_path="transactions", title="Transaction Analytics", icon=":material/receipt_long:"),
    st.Page("pages/3_models.py", url_path="models", title="Model Comparison", icon=":material/compare:"),
    st.Page("pages/4_scoring.py", url_path="scoring", title="Fraud Risk Scoring", icon=":material/policy:"),
    st.Page("pages/5_simulator.py", url_path="simulator", title="Threshold & Cost Simulator", icon=":material/tune:"),
]
nav = st.navigation(pages)
with st.sidebar:
    st.caption(
        "Data: ULB Machine Learning Group & Worldline credit card transactions (Sept 2013, two days), "
        "DbCL v1.0. Amounts are in the dataset's own units. "
        "Built by [Pratiksha Boro](https://github.com/Pratikshaboro25)."
    )
nav.run()
