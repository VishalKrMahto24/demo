from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models import BATTERY, CYCLE, FEATURES, MEASUREMENTS, TARGET, TEST_BATTERY
from models import train_models, validate_cycles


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
    return train_models(data)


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


def predict_page(models, scores, test):
    heading("Battery State-of-Health Estimator",
            "Estimate SoH from the first 60 seconds of discharge")
    sample = test.iloc[24][FEATURES]
    inputs, result = st.columns([1.12, 1], gap="medium")
    with inputs:
        with st.form("measurements", border=False):
            values = []
            for (label, unit, _), icon, start in zip(MEASUREMENTS, ("ϟ", "∿", "♨"), (0, 3, 6)):
                with st.container(key=f"sensor_{label}", border=True):
                    st.html(f"<h2 class='sensor-title'><i aria-hidden='true'>{icon}</i>{label} ({unit})</h2>")
                    for offset, (column, stat) in enumerate(zip(
                        st.columns(3), ("Mean", "Minimum", "Maximum")
                    )):
                        feature = FEATURES[start + offset]
                        values.append(column.number_input(
                            stat, value=float(sample[feature]), step=0.001,
                            format="%.3f", key=feature,
                        ))
            st.form_submit_button("Predict Battery SoH", type="primary", width="stretch")

    with result:
        with st.container(key="prediction", border=True):
            selected = st.selectbox("Model", list(models), key="prediction_model")
            invalid = [
                label for (label, _, _), start in zip(MEASUREMENTS, (0, 3, 6))
                if not values[start + 1] <= values[start] <= values[start + 2]
            ]
            if invalid:
                st.error("Mean must be between the minimum and maximum for " + ", ".join(invalid) + ".")
                return
            estimate = float(models[selected].predict(pd.DataFrame([values], columns=FEATURES))[0])
            if estimate >= 90:
                condition, color = "Excellent", GREEN
            elif estimate >= 80:
                condition, color = "Healthy", GREEN
            elif estimate >= 70:
                condition, color = "Degraded", ORANGE
            else:
                condition, color = "Critical", "#c92e45"
            fill = max(0, min(100, estimate))
            mae = scores.set_index("Model").at[selected, "MAE"]
            st.html(f"""
                <div class="gauge" style="--fill:{fill:.3f}%;--ring:{color}">
                  <div><small>Estimated SoH</small><strong>{estimate:.1f}%</strong></div>
                </div>
                <div class="badge-row"><span class="condition" style="--ring:{color}">{condition}</span></div>
                <div class="predict-meta"><b>Model:</b> {selected}<br>
                  <b>Test MAE:</b> {mae:.2f} percentage points on {TEST_BATTERY}</div>
            """)


def dashboard_page(data, models):
    heading("Battery Cycle Dashboard", accent=True)
    with st.container(key="filters", border=True):
        upload_column, battery_column, model_column = st.columns([1.75, 1, 1])
        upload = upload_column.file_uploader("Upload battery-cycle CSV", type="csv")
        if upload is not None:
            try:
                data = validate_cycles(pd.read_csv(upload, dtype={BATTERY: "string"}))
            except (ValueError, UnicodeError) as error:
                st.error(str(error))
                return
        batteries = sorted(data[BATTERY].unique())
        default = batteries.index(TEST_BATTERY) if TEST_BATTERY in batteries else 0
        battery = battery_column.selectbox("Select Battery", batteries, index=default)
        model = model_column.selectbox("Select Model", list(models))
    cycles = data[data[BATTERY].eq(battery)].sort_values(CYCLE).copy()
    cycles[PREDICTED] = models[model].predict(cycles[FEATURES])
    first = cycles[PREDICTED].iloc[0]
    last = cycles[PREDICTED].iloc[-1]
    change = first - last
    cards = (
        ("▤", "Current SoH estimate", f"{last:.1f}%", "blue"),
        ("▣", "Initial SoH estimate", f"{first:.1f}%", "cyan"),
        ("↓" if change >= 0 else "↑", "Estimated SoH reduction" if change >= 0
         else "Estimated SoH increase", f"{abs(change):.1f} points", "orange"),
        ("▱", "Cycles Analysed", str(len(cycles)), "navy"),
    )
    for column, (icon, name, value, color) in zip(st.columns(4), cards):
        column.html(f'<div class="kpi {color}"><i>{icon}</i><div>{name}<b>{value}</b></div></div>')
    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        with st.container(key="degradation_chart", border=True):
            chart_title("SoH Degradation Across Discharge Cycles")
            line_chart(cycles, [(PREDICTED, PREDICTED, BLUE, "solid")])
    with right:
        with st.container(key="comparison_chart", border=True):
            chart_title("Actual vs. Predicted SoH")
            if TARGET in cycles and cycles[TARGET].notna().any():
                line_chart(cycles, [(ACTUAL, TARGET, BLUE, "solid"),
                                    (PREDICTED, PREDICTED, ORANGE, "dash")], legend=True)
            else:
                st.info(f"Include measured SoH in the {TARGET} CSV column to compare both series.")


def performance_page(scores, models, test):
    heading("Model Performance", f"Final test battery <b class='test-chip'>{TEST_BATTERY}</b>", accent=True)
    best = scores.iloc[0]["Model"]
    left, right = st.columns([1, 1.12], gap="medium")
    with left:
        with st.container(key="scores", border=True):
            rows = "".join(
                f'<tr class="{"best" if name == best else ""}"><td>{name}</td>'
                f"<td>{mae:.2f}</td><td>{mse:.2f}</td></tr>"
                for name, mae, mse in scores.itertuples(index=False, name=None)
            )
            st.html("<table class='score-table'><thead><tr><th>Model</th><th>MAE</th>"
                    f"<th>MSE</th></tr></thead><tbody>{rows}</tbody></table>")
            st.caption("MAE in SoH percentage points. MSE in squared percentage points.")
    with right:
        with st.container(key="mae_chart", border=True):
            chart_title("MAE Comparison")
            colors = ["#13b85c" if name == best else BLUE for name in scores["Model"]]
            figure = go.Figure(go.Bar(
                x=scores["MAE"], y=scores["Model"], orientation="h", marker_color=colors,
                text=scores["MAE"].map("{:.2f}".format), textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>MAE %{x:.2f} percentage points<extra></extra>",
            ))
            figure.update_layout(
                height=216, margin=dict(l=115, r=32, t=5, b=44),
                xaxis=dict(title="MAE", range=[0, scores["MAE"].max() * 1.14], gridcolor="#dce5f0"),
                yaxis=dict(autorange="reversed"), font=dict(color="#142546", family="Arial"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
            )
            st.plotly_chart(figure, theme=None, config={"displayModeBar": False})
    left, right = st.columns([1.32, 1], gap="medium")
    with left:
        with st.container(key="test_chart", border=True):
            chart_title("Actual vs Predicted SoH")
            selected = st.selectbox("Model to plot", list(models), index=list(models).index(best))
            plotted = test.assign(**{PREDICTED: models[selected].predict(test[FEATURES])})
            line_chart(plotted, [(ACTUAL, TARGET, BLUE, "solid"),
                                (PREDICTED, PREDICTED, GREEN, "dash")], legend=True)
    with right:
        with st.container(key="best_model", border=True):
            st.html(f"<div class='winner'>♜ &nbsp; Best Model <strong>{best}</strong></div>")
            st.html("<div class='parameters'><b>Random Forest parameters</b><p>"
                    "50 trees · max depth 5 · minimum leaf samples 6</p></div>")


def main():
    st.set_page_config(page_title="Battery State-of-Health Estimator", layout="wide",
                       initial_sidebar_state="expanded", page_icon="🔋")
    page = st.query_params.get("page", "predict")
    if page not in PAGES:
        page = "predict"
    st.html(f'<div id="page-{page}" hidden></div><style>{(ROOT / "style.css").read_text()}</style>')
    sidebar(page)
    data = read_dataset()
    models, scores, test = fit_models(data)
    if page == "predict":
        predict_page(models, scores, test)
    elif page == "dashboard":
        dashboard_page(data, models)
    else:
        performance_page(scores, models, test)


if __name__ == "__main__":
    main()
