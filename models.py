import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, cross_val_score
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
RUL_TARGET = "rul_to_1_4ah_cycles"
CYCLE = "discharge_cycle"
BATTERY = "battery_id"
TRAIN_BATTERIES = ("B0005", "B0006", "B0018")
TEST_BATTERY = "B0007"
MAE_SCORER = "neg_mean_absolute_error"


class BoundedSoHLinearRegression(LinearRegression):
    def predict(self, X):
        return np.minimum(super().predict(X), 100.0)


def train_models(data):
    train = data.loc[data[BATTERY].isin(TRAIN_BATTERIES)]
    test = data.loc[data[BATTERY].eq(TEST_BATTERY)].sort_values(CYCLE).copy()
    missing_train = set(TRAIN_BATTERIES) - set(train[BATTERY])
    if missing_train or test.empty:
        raise ValueError("The dataset must include B0005, B0006, B0018, and B0007.")
    candidates = {
        "Random Forest": (
            RandomForestRegressor(random_state=42),
            {"n_estimators": [50, 100], "max_depth": [5, 10], "min_samples_leaf": [2, 6]},
        ),
        "SVR": (
            make_pipeline(StandardScaler(), SVR()),
            {"svr__C": [1, 15, 50], "svr__kernel": ["linear", "rbf"]},
        ),
        "AdaBoost": (
            AdaBoostRegressor(random_state=42),
            {"n_estimators": [50, 150], "learning_rate": [0.01, 0.1, 1.0]},
        ),
        "Linear Regression": (
            make_pipeline(StandardScaler(), BoundedSoHLinearRegression()),
            {"boundedsohlinearregression__fit_intercept": [True, False]},
        ),
    }
    models, parameters, scores = {}, {}, []
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(
            estimator, grid, scoring=MAE_SCORER, cv=LeaveOneGroupOut(), error_score="raise"
        )
        search.fit(train[FEATURES], train[TARGET], groups=train[BATTERY])
        models[name] = search.best_estimator_
        parameters[name] = {key.split("__")[-1]: value for key, value in search.best_params_.items()}
        predicted = models[name].predict(test[FEATURES])
        scores.append({
            "Model": name,
            "CV MAE": -search.best_score_,
            "Test MAE": mean_absolute_error(test[TARGET], predicted),
            "Test MSE": mean_squared_error(test[TARGET], predicted),
        })
    ranked = pd.DataFrame(scores).sort_values("CV MAE", ignore_index=True)
    return models, ranked, test, parameters, train[FEATURES].agg(["min", "max"])


def train_rul_model(data):
    # Use cycles up to the first observed end of life. Censored rows have no exact target.
    labeled = data.loc[
        data[BATTERY].isin(TRAIN_BATTERIES)
        & data["rul_status"].isin(["before_eol", "at_eol"])
        & data[RUL_TARGET].notna()
    ]
    estimator = RandomForestRegressor(
        n_estimators=100, max_depth=5, min_samples_leaf=6, random_state=42
    )
    fold_mae = -cross_val_score(
        estimator, labeled[FEATURES], labeled[RUL_TARGET],
        groups=labeled[BATTERY], cv=LeaveOneGroupOut(), scoring=MAE_SCORER,
        error_score="raise",
    )
    estimator.fit(labeled[FEATURES], labeled[RUL_TARGET])
    errors = pd.Series(fold_mae, index=sorted(labeled[BATTERY].unique()), name="RUL MAE (cycles)")
