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
    with st.sidebar:
        st.html(f'<div class="brand">{icon}<div>{title}</div></div>{navigation_links(page)}')


def navigation_links(page):
    links = "".join(
        f'<a href="?page={key}" class="{"selected" if key == page else ""}" '
        f'target="_self"{" aria-current=page" if key == page else ""}><span aria-hidden="true">'
        f'{symbol}</span>{label}</a>'
        for key, (symbol, label) in PAGES.items()
    )
    return f'<nav aria-label="Battery estimator pages">{links}</nav>'


def select_page(page):
    st.query_params["page"] = page
    st.session_state["page_menu_open"] = False


def toggle_page_menu():
    st.session_state["page_menu_open"] = not st.session_state.get("page_menu_open", False)


def page_menu(page):
    is_open = st.session_state.get("page_menu_open", False)
    label = "Close Menu" if is_open else "☰ Menu"
    st.button(label, key="page_menu_toggle", type="primary", on_click=toggle_page_menu)

    if is_open:
        with st.container(border=True):
            for key, (_, label) in PAGES.items():
                st.button(
                    label,
                    key=f"page_menu_{key}",
                    type="primary" if key == page else "secondary",
                    width="stretch",
                    on_click=select_page,
                    args=(key,),
                )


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
                        st.columns(3), ("Mean", "Minimum", "Maximum")
                    )):
                        feature = FEATURES[start + offset]
                        values.append(column.number_input(
                            stat, value=float(sample[feature]), step=0.001,
                            format="%.3f", key=feature,
                        ))
            actual_soh = st.number_input(
                "Measured SoH (%) · optional",
                min_value=0.0, value=None, step=0.1, format="%.2f",
                key="measured_soh",
                help="Enter the measured SoH for the same cycle as the sensor readings.",
            )
            st.form_submit_button("Predict Battery SoH", type="primary", width="stretch")

    with result:
        with st.container(key="prediction", border=True):
            selected = st.selectbox(
                "SoH model", list(models), index=list(models).index(best), key="prediction_model"
            )
            measurements = pd.DataFrame([values], columns=FEATURES)
            try:
                validate_measurements(measurements)
            except ValueError as error:
                st.error(str(error))
                return
            if training_range_violations(measurements, soh_bounds).any():
                st.warning("Some readings are outside the SoH model’s training range. Treat this estimate as extrapolation.")
            try:
                estimate = float(models[selected].predict(measurements)[0])
            except ValueError:
                st.error("The readings could not be evaluated. Check the sensor values and units.")
                return
            if estimate < 0:
                st.error(f"The model returned {estimate:.1f}% SoH. Check the sensor inputs and their units.")
                return
            if estimate > 100:
                st.info("SoH is relative to the rated 2 Ah capacity. The gauge ends at 100% of rated capacity.")
            if estimate >= 90:
                condition, color = "Excellent", GREEN
            elif estimate >= 80:
                condition, color = "Healthy", GREEN
            elif estimate >= 70:
                condition, color = "Degraded", ORANGE
            else:
                condition, color = "Critical", "#c92e45"
            fill = max(0, min(100, estimate))
            mae = scores.set_index("Model").at[selected, "Test MAE"]
            st.html(f"""
                <div class="gauge" style="--fill:{fill:.3f}%;--ring:{color}">
                  <div><small>Estimated SoH</small><strong>{estimate:.1f}%</strong></div>
                </div>
                <div class="badge-row"><span class="condition" style="--ring:{color}">{condition}</span></div>
                <div class="predict-meta"><b>Model:</b> {selected}<br>
                  <b>Test MAE:</b> {mae:.2f} percentage points on {TEST_BATTERY}</div>
            """)

            actual_source = "Measured SoH entered above."
            if actual_soh is None and values == sample[FEATURES].tolist():
                actual_soh = float(sample[TARGET])
                actual_source = f"Recorded SoH for training cell {sample[BATTERY]}, cycle {sample[CYCLE]}."
            show_soh_comparison(estimate, actual_soh, actual_source)

            st.caption("Health bands are display categories based on estimated SoH.")
            if selected == "Linear Regression":
                st.caption("Linear Regression estimates have a 100% upper limit.")
            if training_range_violations(measurements, rul_bounds).any():
                st.info("RUL estimate unavailable. Some readings are outside the observed training range for RUL.")
            else:
                remaining = float(rul_model.predict(measurements)[0])
                st.metric("Estimated cycles to 1.4 Ah", f"{remaining:.0f}")
                st.caption(
                    f"Exploratory RUL estimate. Battery-held-out validation MAE averaged "
                    f"{rul_errors.mean():.1f} cycles across three cells. The estimate applies before end of life."
                )


def capacity_loss_label(soh):
    loss_pct = max(0.0, 100.0 - soh)
    return f"{loss_pct / 100:.3f} ({loss_pct:.1f}%)"


def show_soh_comparison(estimate, actual_soh, actual_source):
    if actual_soh is None:
        st.metric("Capacity loss coefficient", capacity_loss_label(estimate))
        st.caption("Enter measured SoH for this cycle to compare it with the prediction.")
        return

    st.markdown("**Prediction vs Actual**")
    st.table(
        pd.DataFrame({
            "Metric": ["SoH", "Capacity loss coefficient"],
            "Predicted": [f"{estimate:.2f}%", capacity_loss_label(estimate)],
            "Actual": [f"{actual_soh:.2f}%", capacity_loss_label(actual_soh)],
        }),
        hide_index=True,
    )
    st.caption(f"Absolute SoH error: {abs(estimate - actual_soh):.2f} percentage points. {actual_source}")


def dashboard_page(data, models, scores, soh_bounds):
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
        best = scores.iloc[0]["Model"]
        model = model_column.selectbox("Select SoH model", list(models), index=list(models).index(best))
    cycles = data[data[BATTERY].eq(battery)].sort_values(CYCLE).copy()
    outside = int(training_range_violations(cycles, soh_bounds).sum())
    if outside:
        st.warning(f"{outside} of {len(cycles)} cycles contain readings outside the SoH training range.")
    try:
        cycles[PREDICTED] = models[model].predict(cycles[FEATURES])
    except ValueError:
        st.error("The readings could not be evaluated. Check the CSV sensor values and units.")
        return
    if cycles[PREDICTED].lt(0).any():
        st.warning("The model returned negative SoH for some cycles. Check those readings and units.")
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


def performance_page(scores, models, test, parameters, rul_errors):
    heading("Model Performance", f"Reference test battery <b class='test-chip'>{TEST_BATTERY}</b>", accent=True)
    best = scores.iloc[0]["Model"]
    left, right = st.columns([1, 1.12], gap="medium")
    with left:
        with st.container(key="scores", border=True):
            rows = "".join(
                f'<tr class="{"best" if name == best else ""}"><td>{name}</td>'
                f"<td>{cv_mae:.2f}</td><td>{test_mae:.2f}</td><td>{mse:.2f}</td></tr>"
                for name, cv_mae, test_mae, mse in scores.itertuples(index=False, name=None)
            )
            st.html("<table class='score-table'><thead><tr><th>Model</th><th>CV MAE</th><th>Test MAE</th>"
                    f"<th>Test MSE</th></tr></thead><tbody>{rows}</tbody></table>")
            st.caption(
                "CV holds out one training battery per fold. B0007 provides the reference test. "
                "MAE is in SoH percentage points and MSE in squared percentage points."
            )
    with right:
        with st.container(key="mae_chart", border=True):
            chart_title("Grouped Validation MAE")
            colors = ["#13b85c" if name == best else BLUE for name in scores["Model"]]
            figure = go.Figure(go.Bar(
                x=scores["CV MAE"], y=scores["Model"], orientation="h", marker_color=colors,
                text=scores["CV MAE"].map("{:.2f}".format), textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>MAE %{x:.2f} percentage points<extra></extra>",
            ))
            figure.update_layout(
                height=216, margin=dict(l=115, r=32, t=5, b=44),
                xaxis=dict(title="MAE", range=[0, scores["CV MAE"].max() * 1.14], gridcolor="#dce5f0"),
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
            st.html(f"<div class='winner'>Lowest CV MAE <strong>{best}</strong></div>")
            chosen = " · ".join(f"{key}={value}" for key, value in parameters[best].items())
            st.html(f"<div class='parameters'><b>{best} settings</b><p>{chosen}</p></div>")
    chart_title("Remaining Useful Life")
    st.caption(
        "The RUL model estimates cycles to 1.4 Ah. B0007 did not reach 1.4 Ah during the test, "
        "so the table reports validation only on batteries that reached the threshold."
    )
    st.dataframe(
        rul_errors.round(2).rename_axis("Validation battery").reset_index(), hide_index=True
    )


def main():
    st.set_page_config(page_title="Battery State-of-Health Estimator", layout="wide",
                       initial_sidebar_state="expanded", page_icon="🔋")
    page = st.query_params.get("page", "predict")
    if page not in PAGES:
        page = "predict"
    styles = (ROOT / "style.css").read_text()
    st.html(f'<div id="page-{page}" hidden></div><style>{styles}</style>')
    page_menu(page)
    sidebar(page)
    data = read_dataset()
    (models, scores, test, parameters, soh_bounds), rul_bundle = fit_models(data)
    if page == "predict":
        predict_page(models, scores, data, soh_bounds, rul_bundle)
    elif page == "dashboard":
        dashboard_page(data, models, scores, soh_bounds)
    else:
        performance_page(scores, models, test, parameters, rul_bundle[1])


if __name__ == "__main__":
    main()
