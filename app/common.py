"""Shared data loading, theme and UI helpers for the FraudLens dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "processed"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FRAUD, LEGIT, GREY = "#ec4647", "#257de0", "#9aa0a8"
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#eceef1", "#ffffff"
DECISION_COLORS = {"approve": "#00b894", "review": "#f2a600", "reject": "#ec4647"}

pio.templates["fraudlens"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=TEXT),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES,
    margin=dict(l=10, r=10, t=64, b=10),
    xaxis=dict(automargin=True, gridcolor=GRID, linecolor="#d0d3d8", zeroline=False, tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2)),
    yaxis=dict(automargin=True, gridcolor=GRID, linecolor="#d0d3d8", zeroline=False, tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2)),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right", font=dict(color=TEXT_2), title_text=""),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor="#d0d3d8", font=dict(color=TEXT, size=12)),
    title=dict(font=dict(size=14, color=TEXT), x=0.005, xanchor="left", y=0.98, yanchor="top"),
    bargap=0.25,
))
pio.templates.default = "fraudlens"

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
h1 {font-size: 1.6rem !important; font-weight: 650 !important; letter-spacing: -0.01em;}
h2, h3 {font-weight: 600 !important;}
[data-testid="stMetricValue"] {font-size: 1.5rem; font-weight: 600;}
[data-testid="stMetricLabel"] p {color: #555; font-size: 0.82rem;}
.fl-note {color: #5f6368; font-size: 0.85rem; line-height: 1.45;}
.fl-tag {display:inline-block; padding:2px 8px; border-radius:4px; font-size:0.78rem; font-weight:600; margin: 0 6px 6px 0;}
.fl-hist {background:#eaf2fd; color:#1757ac;}
.fl-hypo {background:#fff4e0; color:#8a5300;}
</style>
"""


def setup(title: str, subtitle: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<div class='fl-note'>{subtitle}</div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f"<div class='fl-note'>{text}</div>", unsafe_allow_html=True)


def tag(kind: str) -> None:
    """kind: 'hist' (measured on historical labelled data) or 'hypo' (depends on editable assumptions)."""
    label = {"hist": "HISTORICAL EVALUATION · measured on labelled test data",
             "hypo": "HYPOTHETICAL · depends on cost assumptions, not measured business impact"}[kind]
    st.markdown(f"<span class='fl-tag fl-{kind}'>{label}</span>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


@st.cache_data(show_spinner=False)
def summary() -> dict:
    return json.loads((DATA / "summary.json").read_text(encoding="utf-8"))


def num(x, d: int = 0) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:,.{d}f}"


def pct(x, d: int = 1) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.{d}f}%"


def amt(x, d: int = 0) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:,.{d}f}"


def chart(fig: go.Figure, key: str | None = None, height: int | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def download(df: pd.DataFrame, filename: str, label: str = "Download CSV", key: str | None = None) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv",
                       key=key or f"dl_{filename}", icon=":material/download:")


def score_col(model: str) -> str:
    return f"score__{model}"
