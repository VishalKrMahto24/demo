import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


MEASUREMENTS = (
    ("Voltage", "V", "voltage_v"),
    ("Current", "A", "current_a"),
    ("Temperature", "°C", "temperature_c"),
)
STATS = ("mean", "min", "max")
FEATURES = [
    f"discharge_first_60s_{stat}_{suffix}"
    for _, _, suffix in MEASUREMENTS
    for stat in STATS
]
TARGET = "soh_pct_rated"
CYCLE = "discharge_cycle"
BATTERY = "battery_id"
TRAIN_BATTERIES = ("B0005", "B0006", "B0018")
TEST_BATTERY = "B0007"
RF_PARAMETERS = {
    "n_estimators": 50,
    "max_depth": 5,
    "min_samples_split": 2,
    "min_samples_leaf": 6,
    "random_state": 42,
}


def train_models(data):
    train = data[data[BATTERY].isin(TRAIN_BATTERIES)]
    test = data[data[BATTERY].eq(TEST_BATTERY)].sort_values(CYCLE).copy()
    models = {
        "Random Forest": RandomForestRegressor(**RF_PARAMETERS),
        "SVR": make_pipeline(StandardScaler(), SVR(C=15, kernel="linear")),
        "AdaBoost": AdaBoostRegressor(n_estimators=150, learning_rate=0.01, random_state=42),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    }
    scores = []
    for name, model in models.items():
        model.fit(train[FEATURES], train[TARGET])
        predicted = model.predict(test[FEATURES])
        scores.append({
            "Model": name,
            "MAE": mean_absolute_error(test[TARGET], predicted),
            "MSE": mean_squared_error(test[TARGET], predicted),
        })
    return models, pd.DataFrame(scores).sort_values("MAE", ignore_index=True), test


def validate_cycles(data):
    missing = [column for column in [BATTERY, CYCLE, *FEATURES] if column not in data]
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))
    if data.empty:
        raise ValueError("Add at least one discharge cycle to the CSV.")
    data = data.copy()
    data[BATTERY] = data[BATTERY].astype("string").str.strip()
    if data[BATTERY].fillna("").eq("").any():
        raise ValueError("Every cycle needs a battery ID.")
    numeric = [CYCLE, *FEATURES]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Use finite numbers for cycle and sensor values.")
    cycles = data[CYCLE]
    if ((cycles < 1) | (cycles % 1 != 0)).any():
        raise ValueError("Discharge cycle numbers must be positive whole numbers.")
    if data.duplicated([BATTERY, CYCLE]).any():
        raise ValueError("Each battery can have only one row per discharge cycle.")
    if TARGET in data:
        actual = pd.to_numeric(data[TARGET], errors="coerce")
        if (data[TARGET].notna() & ~np.isfinite(actual)).any():
            raise ValueError("Measured SoH must be numeric or blank.")
        data[TARGET] = actual
    return data
