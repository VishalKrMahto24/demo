# Battery State-of-Health Estimator

## Run locally

Extract the ZIP and open a terminal in the folder containing `app.py`. Use Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL Streamlit prints. The bundled project CSV is loaded automatically, and all four models train on the first launch. On Streamlit Community Cloud, use `app.py` as the entry point.

## Pages

- **Predict SoH** accepts nine first-minute measurements. Random Forest is selected initially. Switch to SVR, AdaBoost or Linear Regression in the results panel. Signed current follows the project CSV, where discharge current readings can be negative. The condition labels are display bands based on the estimated SoH.
- **Battery Dashboard** displays the bundled cycles or an uploaded CSV. Use `battery_id`, `discharge_cycle`, and the nine `discharge_first_60s_*` feature columns from the bundled file. Include `soh_pct_rated` to plot measured values against predictions. The displayed initial and current estimates refer to the first and last available cycles.
- **Model Performance** computes MAE and MSE from the actual B0007 holdout and displays its per-cycle predictions. The comparison uses the notebook's chosen parameters with a fixed AdaBoost seed for repeatability.

The four estimators train on B0005, B0006 and B0018. B0007 is reserved for evaluation. The app estimates SoH and visualizes degradation. Version (5) uses `soh_pct_rated` as the target, so the app has no trained remaining-useful-life estimator.
