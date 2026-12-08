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
        xaxis=dict(title="Discharge Cycle", gridcolor="#dce5f0"),
        yaxis=dict(title="SoH (%)", gridcolor="#dce5f0"),
        showlegend=legend, legend=dict(orientation="h", y=1.15, x=1, xanchor="right"),
    )
    st.plotly_chart(figure, theme=None, config={"displayModeBar": False})


def sidebar(page):
    if page == "predict":
        title = "Battery State-of-Health<br>Estimator"
        icon = ""
    elif page == "dashboard":
        title = "Battery Degradation<br>Monitoring"
        icon = "<b class='battery-icon'>ϟ</b>"
    else:
        title = "Battery SoH<small>Machine Learning Project</small>"
        icon = "<b class='battery-icon'>▥</b>"
    links = "".join(
        f'<a href="?page={key}" class="{"selected" if key == page else ""}" '
        f'target="_self"{" aria-current=page" if key == page else ""}><span>{symbol}</span>{label}</a>'
        for key, (symbol, label) in PAGES.items()
    )
    with st.sidebar:
        st.html(f'<div class="brand">{icon}<div>{title}</div></div><nav>{links}</nav>')


def predict_page(models, scores, data, soh_bounds, rul_bundle):
    heading("Battery State-of-Health Estimator",
            "Estimate SoH from the first 60 seconds of discharge")
    best = scores.iloc[0]["Model"]
    demo_cycles = data.loc[data[BATTERY].eq(TRAIN_BATTERIES[0])].sort_values(CYCLE)
    sample = demo_cycles.iloc[min(24, len(demo_cycles) - 1)]
    rul_model, rul_errors, rul_bounds = rul_bundle
    inputs, result = st.columns([1.12, 1], gap="medium")
    with inputs:
        st.caption(f"Prefilled example from training cell {sample[BATTERY]}, cycle {sample[CYCLE]}.")
        with st.form("measurements", border=False):
            values = []
            for (label, unit, _), icon, start in zip(MEASUREMENTS, ("ϟ", "∿", "♨"), (0, 3, 6)):
                with st.container(key=f"sensor_{label}", border=True):
                    st.html(f"<h2 class='sensor-title'><i aria-hidden='true'>{icon}</i>{label} ({unit})</h2>")
                    for offset, (column, stat) in enumerate(zip(
