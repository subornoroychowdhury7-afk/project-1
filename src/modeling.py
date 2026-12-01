"""Model training, chronological validation, tuning, evaluation, and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from xgboost import XGBRegressor


def chronological_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "Close",
    train_ratio: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split time-ordered data strictly chronologically without shuffling.

    Drops leading rows with NaNs introduced by lagging/rolling before splitting
    so every model receives identical clean train/test indices.
    """
    required_cols = list(dict.fromkeys(["Date", *feature_cols, target_col]))
    clean_df = df[required_cols].dropna().reset_index(drop=True)

    split_idx = int(len(clean_df) * train_ratio)
    if split_idx <= 0 or split_idx >= len(clean_df):
        raise ValueError(f"Invalid split index {split_idx} for {len(clean_df)} rows.")

    train_df = clean_df.iloc[:split_idx].copy()
    test_df = clean_df.iloc[split_idx:].copy()

    return (
        train_df[feature_cols],
        test_df[feature_cols],
        train_df[target_col],
        test_df[target_col],
        train_df["Date"],
        test_df["Date"],
    )


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    n_features: int,
) -> Dict[str, float]:
    """Compute comprehensive regression metrics including Adjusted R2 and MAPE."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    n = len(y_true_arr)
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    mape = float(mean_absolute_percentage_error(y_true_arr, y_pred_arr) * 100.0)
    evs = float(explained_variance_score(y_true_arr, y_pred_arr))

    if n - n_features - 1 > 0:
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))
    else:
        adj_r2 = float("nan")

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "Adj_R2": round(adj_r2, 4),
        "MAPE_Pct": round(mape, 4),
        "Explained_Var": round(evs, 4),
    }


def make_scaled_pipeline(
    estimator: Any,
    scaler_name: str = "standard",
    log_target: bool = False,
    log_features: bool = False,
) -> Pipeline | TransformedTargetRegressor:
    """Build a leakage-safe sklearn Pipeline with optional log1p transforms."""
    scaler = StandardScaler() if scaler_name == "standard" else MinMaxScaler()
    steps = []
    if log_features:
        steps.append(("log1p", FunctionTransformer(np.log1p, validate=False)))
    steps.extend([("scaler", scaler), ("model", estimator)])
    pipe = Pipeline(steps)
    if log_target:
        return TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1
        )
    return pipe


def evaluate_model_suite(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, np.ndarray]]:
    """Train baseline and regularized/ensemble models, tune with TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=5)
    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}
    predictions: Dict[str, np.ndarray] = {}

    def _record(name: str, model: Any, stage: str) -> None:
        model.fit(X_train, y_train)
        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)
        tr_m = compute_regression_metrics(y_train, pred_train, X_train.shape[1])
        te_m = compute_regression_metrics(y_test, pred_test, X_test.shape[1])
        results.append(
            {
                "Model": name,
                "Stage": stage,
                "Train_RMSE": tr_m["RMSE"],
                "Train_R2": tr_m["R2"],
                "Test_MAE": te_m["MAE"],
                "Test_RMSE": te_m["RMSE"],
                "Test_R2": te_m["R2"],
                "Test_Adj_R2": te_m["Adj_R2"],
                "Test_MAPE_Pct": te_m["MAPE_Pct"],
            }
        )
        fitted_models[name] = model
        predictions[name] = pred_test

    # 1. Baseline Linear Regression (StandardScaler)
    _record(
        "LinearRegression_Baseline",
        make_scaled_pipeline(LinearRegression(), "standard"),
        "Baseline",
    )

    # 2. Ridge Regression (L2) + GridSearchCV with TimeSeriesSplit
    ridge_grid = GridSearchCV(
        make_scaled_pipeline(Ridge(), "standard"),
        param_grid={"model__alpha": np.logspace(-4, 3, 25)},
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_grid.fit(X_train, y_train)
    _record("Ridge_Tuned", ridge_grid.best_estimator_, "Tuned (GridSearchCV)")

    # 3. Lasso Regression (L1) + GridSearchCV with TimeSeriesSplit
    lasso_grid = GridSearchCV(
        make_scaled_pipeline(
            Lasso(max_iter=100000, tol=1e-4, random_state=42), "standard"
        ),
        param_grid={"model__alpha": np.logspace(-2, 2, 20)},
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    lasso_grid.fit(X_train, y_train)
    _record("Lasso_Tuned", lasso_grid.best_estimator_, "Tuned (GridSearchCV)")

    # 4. ElasticNet Regression (L1 + L2) + GridSearchCV
    enet_grid = GridSearchCV(
        make_scaled_pipeline(
            ElasticNet(max_iter=100000, tol=1e-4, random_state=42), "standard"
        ),
        param_grid={
            "model__alpha": np.logspace(-2, 1, 12),
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        },
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    enet_grid.fit(X_train, y_train)
    _record("ElasticNet_Tuned", enet_grid.best_estimator_, "Tuned (GridSearchCV)")

    # 5. Log-Log Target & Feature Conditioned Ridge (only when all features >= 0)
    if (X_train.min().min() >= 0) and (X_test.min().min() >= 0):
        log_ridge_grid = GridSearchCV(
            make_scaled_pipeline(
                Ridge(), "standard", log_target=True, log_features=True
            ),
            param_grid={"regressor__model__alpha": np.logspace(-4, 2, 15)},
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        log_ridge_grid.fit(X_train, y_train)
        _record(
            "Ridge_LogLog_Tuned",
            log_ridge_grid.best_estimator_,
            "Target-Conditioned (Log-Log)",
        )

    # 6. Random Forest Regressor (Baseline & Tuned)
    _record(
        "RandomForest_Baseline",
        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Baseline",
    )
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_distributions={
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [3, 5, 8, 12, None],
            "min_samples_split": [2, 4, 6],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.7, 1.0],
        },
        n_iter=25,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    _record("RandomForest_Tuned", rf_search.best_estimator_, "Tuned (RandomizedSearchCV)")

    # 7. XGBoost Regressor (Baseline & Tuned)
    _record(
        "XGBoost_Baseline",
        XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42, n_jobs=-1
        ),
        "Baseline",
    )
    xgb_search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1),
        param_distributions={
            "n_estimators": [100, 200, 300, 400],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "max_depth": [2, 3, 4, 5],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "reg_alpha": [0.0, 0.1, 1.0],
            "reg_lambda": [0.5, 1.0, 5.0],
        },
        n_iter=25,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    xgb_search.fit(X_train, y_train)
    _record("XGBoost_Tuned", xgb_search.best_estimator_, "Tuned (RandomizedSearchCV)")

    # 8. Gradient Boosting Regressor (Tuned)
    gbr_grid = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid={
            "n_estimators": [100, 200],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [2, 3, 4],
            "subsample": [0.8, 1.0],
        },
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    gbr_grid.fit(X_train, y_train)
    _record("GradientBoosting_Tuned", gbr_grid.best_estimator_, "Tuned (GridSearchCV)")

    summary_df = (
        pd.DataFrame(results)
        .sort_values("Test_RMSE", ascending=True)
        .reset_index(drop=True)
    )
    return summary_df, fitted_models, predictions


def save_model_artifact(model: Any, output_path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> Path:
    """Persist trained model bundle using joblib."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "metadata": metadata or {}}
    joblib.dump(payload, out_path)
    return out_path


def load_model_artifact(model_path: str | Path) -> Dict[str, Any]:
    """Load persisted model bundle from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model artifact not found: {path}")
    return joblib.load(path)
