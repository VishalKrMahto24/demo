from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models import (
    BATTERY, CYCLE, FEATURES, MEASUREMENTS, TARGET, TEST_BATTERY, TRAIN_BATTERIES,
    train_models, train_rul_model, training_range_violations, validate_cycles,
    validate_measurements,
)


ROOT = Path(__file__).resolve().parent
PAGES = {"predict": ("⌁", "Predict SoH"), "dashboard": ("▦", "Battery Dashboard"),
         "performance": ("▥", "Model Performance")}
BLUE = "#0866ef"
GREEN = "#00ba91"
ORANGE = "#ef801c"
PREDICTED = "Predicted SoH"
ACTUAL = "Actual SoH"

PAGE_MENU_CSS = """
.page-menu { display: block; width: min(100%, 16rem); margin-bottom: 0.9rem; }
.page-menu summary {
    display: flex;
    align-items: center;
    justify-content: space-between;
    min-height: 44px;
    padding: 0.5rem 0.9rem;
    border-radius: 9px;
    background: #065fd8;
    color: #fff;
    font-size: 1rem;
    font-weight: 700;
    cursor: pointer;
    list-style: none;
}
.page-menu summary::-webkit-details-marker { display: none; }
.page-menu summary:focus-visible, .page-menu a:focus-visible {
    outline: 3px solid #0b2d65;
    outline-offset: 3px;
}
.page-menu summary .menu-indicator { width: 0.55rem; height: 0.55rem;
    border: solid currentColor; border-width: 0 2px 2px 0;
    transform: rotate(45deg); margin: 0 0.15rem 0.25rem 0.7rem;
}
.page-menu[open] summary .menu-indicator {
    transform: rotate(225deg); margin-bottom: 0;
}
.page-menu nav {
    border: 1px solid #cfdaeb;
    border-radius: 9px;
    background: #fff;
    padding: 0.35rem;
    margin-top: 0.4rem;
}
.page-menu nav a:not(.selected) { color: #0b1a3b; }
.page-menu nav a:not(.selected):hover { background: #e4efff; }
@media (max-width: 600px) {
    .page-menu { width: 100%; }
}
"""


@st.cache_data
def read_dataset():
    return pd.read_csv(ROOT / "NASA_Battery_SOH_RUL_Dataset.csv")


@st.cache_resource
def fit_models(data):
    return train_models(data), train_rul_model(data)


def heading(title, subtitle="", accent=False):
    prefix = " class='accent'" if accent else ""
    st.html(f"<div class='page-title'><h1{prefix}>{title}</h1><p>{subtitle}</p></div>")


def chart_title(title):
    st.html(f"<h2 class='chart-title'>{title}</h2>")


def line_chart(data, series, legend=False):
    figure = go.Figure()
    for name, column, color, dash in series:
        figure.add_scatter(
            x=data[CYCLE], y=data[column], mode="lines" if len(data) > 1 else "markers",
            name=name, line=dict(color=color, width=2.5, dash=dash),
            hovertemplate="Cycle %{x}<br>SoH %{y:.2f}%<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        height=310, margin=dict(l=57, r=20, t=36 if legend else 12, b=49),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
        font=dict(color="#142546", family="Arial"),
