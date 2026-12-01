"""Model training, chronological CV selection, evaluation, block bootstrap, and persistence."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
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
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from xgboost import XGBRegressor

from src.features import engineer_features


class LogReturnTargetRegressor(BaseEstimator, RegressorMixin):
    """Wrap a regressor to predict stationary log-returns relative to an anchor column.

    Trained target: ``r_t = ln(Close_t / X[anchor_col])``.
    Predicted price: ``Close_hat_t = X[anchor_col] * exp(r_hat_t)``.
    This preserves time-series stationarity during expanding CV while enabling
    tree ensembles to extrapolate smoothly across unseen price levels.
    """

    def __init__(self, estimator: Any = None, anchor_col: str = "Prev_Close") -> None:
        self.estimator = estimator
        self.anchor_col = anchor_col

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LogReturnTargetRegressor":
        if not isinstance(X, pd.DataFrame) or self.anchor_col not in X.columns:
            raise ValueError(f"X must be a DataFrame containing '{self.anchor_col}'.")
        anchor = X[self.anchor_col].to_numpy(dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if np.any(anchor <= 0) or np.any(y_arr <= 0):
            raise ValueError("Anchor and target prices must be strictly positive.")

        y_log_return = np.log(y_arr / anchor)
        base = self.estimator if self.estimator is not None else Ridge(alpha=1.0)
        self.estimator_ = clone(base)
        self.estimator_.fit(X, y_log_return)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame) or self.anchor_col not in X.columns:
            raise ValueError(f"X must be a DataFrame containing '{self.anchor_col}'.")
        anchor = X[self.anchor_col].to_numpy(dtype=float)
        pred_log_ret = np.asarray(self.estimator_.predict(X), dtype=float)
        # Clip extreme log-returns defensively to avoid numerical overflow
        pred_log_ret = np.clip(pred_log_ret, -3.0, 3.0)
        return anchor * np.exp(pred_log_ret)


def chronological_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "Close",
    train_ratio: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split time-ordered data strictly chronologically without shuffling."""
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


def moving_block_bootstrap_ci(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    block_size: int = 3,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Compute 95% Moving Block Bootstrap confidence intervals for time-series test errors.

    Preserves consecutive monthly residual autocorrelation across contiguous blocks
    of length ``block_size`` instead of assuming i.i.d. single-month draws.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    n = len(y_t)
    if block_size < 1 or block_size > n:
        raise ValueError(f"block_size must be in [1, {n}], got {block_size}.")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    rmses = np.empty(n_boot, dtype=float)
    maes = np.empty(n_boot, dtype=float)
    mapes = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        err = y_t[idx] - y_p[idx]
        rmses[b] = np.sqrt(np.mean(err ** 2))
        maes[b] = np.mean(np.abs(err))
        mapes[b] = np.mean(np.abs(err / y_t[idx])) * 100.0

    return {
        "RMSE_95_CI": (round(float(np.percentile(rmses, 2.5)), 2), round(float(np.percentile(rmses, 97.5)), 2)),
        "MAE_95_CI": (round(float(np.percentile(maes, 2.5)), 2), round(float(np.percentile(maes, 97.5)), 2)),
        "MAPE_95_CI": (round(float(np.percentile(mapes, 2.5)), 2), round(float(np.percentile(mapes, 97.5)), 2)),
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
    include_return_models: bool = False,
    fast: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, np.ndarray]]:
    """Train, cross-validate, select strictly via TimeSeriesSplit CV_RMSE, and evaluate once on test.

    Crucially, models are ranked and selected strictly by ``CV_RMSE`` computed
    within ``X_train``. Held-out ``Test_*`` metrics are computed post-selection
    for unbiased assessment and diagnostic transparency.
    """
    tscv = TimeSeriesSplit(n_splits=5)
    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}
    predictions: Dict[str, np.ndarray] = {}

    def _record_baseline(name: str, estimator: Any, stage: str = "Baseline") -> None:
        cv_scores = cross_val_score(
            estimator,
            X_train,
            y_train,
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        cv_rmse = float(-cv_scores.mean())
        fitted = clone(estimator).fit(X_train, y_train)
        _append_result(name, fitted, stage, cv_rmse)

    def _record_search(name: str, search_obj: Any, stage: str) -> None:
        search_obj.fit(X_train, y_train)
        cv_rmse = float(-search_obj.best_score_)
        _append_result(name, search_obj.best_estimator_, stage, cv_rmse)

    def _append_result(name: str, model: Any, stage: str, cv_rmse: float) -> None:
        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)
        tr_m = compute_regression_metrics(y_train, pred_train, X_train.shape[1])
        te_m = compute_regression_metrics(y_test, pred_test, X_test.shape[1])
        results.append(
            {
                "Model": name,
                "Stage": stage,
                "CV_RMSE": round(cv_rmse, 4),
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
    _record_baseline(
        "LinearRegression_Baseline",
        make_scaled_pipeline(LinearRegression(), "standard"),
    )

    # 2. Ridge Regression (L2) + GridSearchCV with TimeSeriesSplit
    _record_search(
        "Ridge_Tuned",
        GridSearchCV(
            make_scaled_pipeline(Ridge(), "standard"),
            param_grid={"model__alpha": np.logspace(-4, 3, 25)},
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        ),
        "Tuned (GridSearchCV)",
    )

    # 3. Lasso Regression (L1) + GridSearchCV with TimeSeriesSplit
    _record_search(
        "Lasso_Tuned",
        GridSearchCV(
            make_scaled_pipeline(
                Lasso(max_iter=100000, tol=1e-4, random_state=42), "standard"
            ),
            param_grid={"model__alpha": np.logspace(-2, 2, 20)},
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        ),
        "Tuned (GridSearchCV)",
    )

    # 4. ElasticNet Regression (L1 + L2) + GridSearchCV
    _record_search(
        "ElasticNet_Tuned",
        GridSearchCV(
            make_scaled_pipeline(
                ElasticNet(max_iter=100000, tol=1e-4, random_state=42), "standard"
            ),
            param_grid={
                "model__alpha": np.logspace(-2, 1, 12),
                "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
            },
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        ),
        "Tuned (GridSearchCV)",
    )

    # 5. Log-Log Target & Feature Conditioned Ridge (only when all features >= 0)
    if (X_train.min().min() >= 0) and (X_test.min().min() >= 0):
        _record_search(
            "Ridge_LogLog_Tuned",
            GridSearchCV(
                make_scaled_pipeline(
                    Ridge(), "standard", log_target=True, log_features=True
                ),
                param_grid={"regressor__model__alpha": np.logspace(-4, 2, 15)},
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=1,
            ),
            "Target-Conditioned (Log-Log)",
        )

    # 6. Random Forest Regressor (Baseline & Tuned)
    _record_baseline(
        "RandomForest_Baseline",
        RandomForestRegressor(n_estimators=100 if fast else 200, random_state=42, n_jobs=1),
    )
    rf_n_iter = 3 if fast else 12
    _record_search(
        "RandomForest_Tuned",
        RandomizedSearchCV(
            RandomForestRegressor(random_state=42, n_jobs=1),
            param_distributions={
                "n_estimators": [50, 100] if fast else [100, 200, 300],
                "max_depth": [3, 5, 8, None],
                "min_samples_split": [2, 4, 6],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", 0.7, 1.0],
            },
            n_iter=rf_n_iter,
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            random_state=42,
            n_jobs=1,
        ),
        "Tuned (RandomizedSearchCV)",
    )

    # 7. XGBoost Regressor (Baseline & Tuned)
    _record_baseline(
        "XGBoost_Baseline",
        XGBRegressor(
            n_estimators=100 if fast else 200, learning_rate=0.05, max_depth=4, random_state=42, n_jobs=1
        ),
    )
    xgb_n_iter = 3 if fast else 12
    _record_search(
        "XGBoost_Tuned",
        RandomizedSearchCV(
            XGBRegressor(random_state=42, n_jobs=1),
            param_distributions={
                "n_estimators": [50, 100] if fast else [100, 200, 300],
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "max_depth": [2, 3, 4, 5],
                "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "reg_alpha": [0.0, 0.1, 1.0],
                "reg_lambda": [0.5, 1.0, 5.0],
            },
            n_iter=xgb_n_iter,
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            random_state=42,
            n_jobs=1,
        ),
        "Tuned (RandomizedSearchCV)",
    )

    # 8. Gradient Boosting Regressor (Tuned)
    gbr_grid_params = (
        {"n_estimators": [50], "learning_rate": [0.05], "max_depth": [3]}
        if fast
        else {
            "n_estimators": [100, 200],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [2, 3],
            "subsample": [0.8, 1.0],
        }
    )
    _record_search(
        "GradientBoosting_Tuned",
        GridSearchCV(
            GradientBoostingRegressor(random_state=42),
            param_grid=gbr_grid_params,
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        ),
        "Tuned (GridSearchCV)",
    )

    # 9. Stationary Log-Return Target Models for Genuine Forecasting (Track C)
    if include_return_models and "Prev_Close" in X_train.columns:
        _record_search(
            "Return_XGBoost_Tuned",
            GridSearchCV(
                LogReturnTargetRegressor(
                    estimator=XGBRegressor(
                        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                        random_state=42, n_jobs=1,
                    ),
                    anchor_col="Prev_Close",
                ),
                param_grid={
                    "estimator__n_estimators": [50, 100, 150],
                    "estimator__max_depth": [2, 3],
                    "estimator__learning_rate": [0.01, 0.03, 0.05],
                },
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=1,
            ),
            "Log-Return Target (GridSearchCV)",
        )
        _record_search(
            "Return_Lasso_Tuned",
            GridSearchCV(
                LogReturnTargetRegressor(
                    estimator=make_scaled_pipeline(
                        Lasso(max_iter=100000, tol=1e-4, random_state=42), "standard"
                    ),
                    anchor_col="Prev_Close",
                ),
                param_grid={"estimator__model__alpha": np.logspace(-4, 0, 12)},
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=1,
            ),
            "Log-Return Target (GridSearchCV)",
        )

    # Sort strictly by CV_RMSE (training folds only) to prevent test-set leakage
    summary_df = (
        pd.DataFrame(results)
        .sort_values("CV_RMSE", ascending=True)
        .reset_index(drop=True)
    )
    summary_df["Selected_By_CV"] = summary_df.index == 0
    return summary_df, fitted_models, predictions


def build_next_month_feature_row(history_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Timestamp]:
    """Construct strictly causal Track C features for month (t+1) using shared feature logic.

    Delegates directly to ``engineer_features()`` after appending an unpopulated
    placeholder row for ``next_date``, guaranteeing exact parity between
    training features and live inference features with zero formula drift.
    """
    req = {"Date", "Open", "High", "Low", "Close"}
    missing = req.difference(history_df.columns)
    if missing:
        raise ValueError(f"history_df missing required columns: {sorted(missing)}")

    hist = history_df[list(req)].sort_values("Date").reset_index(drop=True).copy()
    hist["Date"] = pd.to_datetime(hist["Date"])
    if len(hist) < 13:
        raise ValueError(f"At least 13 historical months required; got {len(hist)}.")

    next_date = hist["Date"].iloc[-1] + pd.DateOffset(months=1)
    placeholder = pd.DataFrame(
        [{"Date": next_date, "Open": np.nan, "High": np.nan, "Low": np.nan, "Close": np.nan}]
    )
    combined = pd.concat([hist, placeholder], ignore_index=True)
    engineered = engineer_features(combined)
    return engineered.iloc[[-1]].reset_index(drop=True), next_date


def walk_forward_track_c_evaluation(
    df: pd.DataFrame,
    feature_cols: List[str],
    train_ratio: float = 0.80,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, np.ndarray]]:
    """Run expanding-window walk-forward (rolling-origin) 1-month-ahead Track C evaluation.

    At each step t in the held-out horizon, models are re-fitted strictly on
    all observations < t and produce a single 1-month-ahead forecast for Close_t.
    This puts ML models on an apples-to-apples footing with Rolling ARIMA(1,1,1)
    and Naive Persistence.
    """
    clean_df = (
        df[["Date", *feature_cols, "Close"]]
        .sort_values("Date")
        .dropna()
        .reset_index(drop=True)
    )
    split_idx = int(len(clean_df) * train_ratio)
    test_dates = clean_df["Date"].iloc[split_idx:].reset_index(drop=True)
    y_true = clean_df["Close"].iloc[split_idx:].to_numpy(dtype=float)

    full_close = df.sort_values("Date").set_index("Date")["Close"]

    preds: Dict[str, List[float]] = {
        "Naive_Persistence": list(clean_df["Prev_Close"].iloc[split_idx:].to_numpy(dtype=float)),
        "WF_ARIMA(1,1,1)": [],
        "WF_Return_Ridge(alpha=10)": [],
        "WF_Return_Lasso(alpha=0.01)": [],
        "WF_Return_XGBoost(50,d=2,lr=0.01)": [],
        "WF_Level_XGBoost(200,d=4,lr=0.05)": [],
    }

    for idx in range(split_idx, len(clean_df)):
        X_tr = clean_df[feature_cols].iloc[:idx]
        y_tr = clean_df["Close"].iloc[:idx]
        X_step = clean_df[feature_cols].iloc[idx : idx + 1]
        dt = clean_df["Date"].iloc[idx]

        hist_ar = full_close[full_close.index < dt].to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds["WF_ARIMA(1,1,1)"].append(
                float(ARIMA(hist_ar, order=(1, 1, 1)).fit().forecast(steps=1)[0])
            )

        m_ridge = LogReturnTargetRegressor(
            estimator=make_scaled_pipeline(Ridge(alpha=10.0), "standard"),
            anchor_col="Prev_Close",
        ).fit(X_tr, y_tr)
        preds["WF_Return_Ridge(alpha=10)"].append(float(m_ridge.predict(X_step)[0]))

        m_lasso = LogReturnTargetRegressor(
            estimator=make_scaled_pipeline(
                Lasso(alpha=0.01, max_iter=50000, random_state=42), "standard"
            ),
            anchor_col="Prev_Close",
        ).fit(X_tr, y_tr)
        preds["WF_Return_Lasso(alpha=0.01)"].append(float(m_lasso.predict(X_step)[0]))

        m_rxgb = LogReturnTargetRegressor(
            estimator=XGBRegressor(
                n_estimators=50,
                max_depth=2,
                learning_rate=0.01,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=1,
            ),
            anchor_col="Prev_Close",
        ).fit(X_tr, y_tr)
        preds["WF_Return_XGBoost(50,d=2,lr=0.01)"].append(float(m_rxgb.predict(X_step)[0]))

        m_lxgb = XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=1
        ).fit(X_tr, y_tr)
        preds["WF_Level_XGBoost(200,d=4,lr=0.05)"].append(float(m_lxgb.predict(X_step)[0]))

    pred_arrays = {k: np.asarray(v, dtype=float) for k, v in preds.items()}
    rows = []
    for name, p_arr in pred_arrays.items():
        n_feat = 1 if name == "Naive_Persistence" else (2 if "ARIMA" in name else len(feature_cols))
        m = compute_regression_metrics(y_true, p_arr, n_feat)
        rows.append(
            {
                "Model": name,
                "WF_MAE": m["MAE"],
                "WF_RMSE": m["RMSE"],
                "WF_R2": m["R2"],
                "WF_MAPE_Pct": m["MAPE_Pct"],
            }
        )

    wf_df = pd.DataFrame(rows).sort_values("WF_RMSE", ascending=True).reset_index(drop=True)
    return wf_df, test_dates, pred_arrays


def forecast_next_month_close(
    forecast_bundle: Dict[str, Any], history_df: pd.DataFrame
) -> Dict[str, Any]:
    """Run genuine 1-month-ahead forecasting from a saved Track C model bundle."""
    model = forecast_bundle["model"]
    features = forecast_bundle["metadata"]["features"]
    X_next, next_date = build_next_month_feature_row(history_df)
    X_next = X_next[features]
    pred_close = float(model.predict(X_next)[0])
    prev_close = float(X_next["Prev_Close"].iloc[0])
    implied_ret = ((pred_close - prev_close) / prev_close) * 100.0
    return {
        "forecast_month": next_date.strftime("%b-%Y"),
        "last_known_close": round(prev_close, 2),
        "predicted_close": round(pred_close, 2),
        "implied_return_pct": round(implied_ret, 2),
        "features_used": features,
    }


def evaluate_h1_price_continuity(
    df: pd.DataFrame,
    block_size: int = 3,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate Hypothesis 1 (Close[n] vs Open[n+1]) using stationary gap and return inference.

    Level correlations (Prev_Close vs Open) are returned strictly as descriptive
    statistics because trending price levels violate i.i.d. correlation test
    assumptions. Formal inference uses stationary opening gaps and month-over-month
    return continuity with Newey-West HAC SEs, moving-block bootstrap CIs, and
    moving-block permutation tests.
    """
    work = df.sort_values("Date").copy()
    if "Prev_Close" not in work.columns:
        work["Prev_Close"] = work["Close"].shift(1)
    if "Monthly_Return_Pct" not in work.columns:
        work["Monthly_Return_Pct"] = work["Close"].pct_change(fill_method=None) * 100.0

    work["Open_Gap_Pct"] = ((work["Open"] - work["Prev_Close"]) / work["Prev_Close"]) * 100.0
    work["Open_Return_Pct"] = work["Open"].pct_change(fill_method=None) * 100.0
    work["Prev_Close_Return_Pct"] = work["Monthly_Return_Pct"].shift(1)

    lvl_df = work[["Prev_Close", "Open"]].dropna()
    level_r = float(stats.pearsonr(lvl_df["Prev_Close"], lvl_df["Open"]).statistic)
    level_rho = float(stats.spearmanr(lvl_df["Prev_Close"], lvl_df["Open"]).statistic)

    gap_series = work["Open_Gap_Pct"].dropna().to_numpy(dtype=float)
    ret_df = work[["Prev_Close_Return_Pct", "Open_Return_Pct", "Open_Gap_Pct"]].dropna()
    prev_ret = ret_df["Prev_Close_Return_Pct"].to_numpy(dtype=float)
    open_ret = ret_df["Open_Return_Pct"].to_numpy(dtype=float)
    monthly_ret_std = float(work["Monthly_Return_Pct"].dropna().std(ddof=1))

    adf_gap = adfuller(gap_series, result_object=True)
    adf_open_ret = adfuller(open_ret, result_object=True)

    hac_gap = sm.OLS(gap_series, np.ones((len(gap_series), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": block_size}
    )
    hac_gap_mom = sm.OLS(ret_df["Open_Gap_Pct"], sm.add_constant(prev_ret)).fit(
        cov_type="HAC", cov_kwds={"maxlags": block_size}
    )
    hac_ret = sm.OLS(open_ret, sm.add_constant(prev_ret)).fit(
        cov_type="HAC", cov_kwds={"maxlags": block_size}
    )

    ret_pearson_r = float(stats.pearsonr(prev_ret, open_ret).statistic)
    ret_spearman_rho = float(stats.spearmanr(prev_ret, open_ret).statistic)

    rng = np.random.default_rng(seed)
    n_g = len(gap_series)
    n_r = len(prev_ret)
    k_g = int(np.ceil(n_g / block_size))
    k_r = int(np.ceil(n_r / block_size))
    boot_gap_means = np.empty(n_boot, dtype=float)
    boot_ret_r = np.empty(n_boot, dtype=float)
    blocks = [np.arange(i, min(i + block_size, n_r)) for i in range(0, n_r, block_size)]
    perm_exceed = 0

    for idx_b in range(n_boot):
        s_g = rng.integers(0, n_g - block_size + 1, size=k_g)
        idx_g = np.concatenate([np.arange(s, s + block_size) for s in s_g])[:n_g]
        boot_gap_means[idx_b] = float(np.mean(gap_series[idx_g]))

        s_r = rng.integers(0, n_r - block_size + 1, size=k_r)
        idx_r = np.concatenate([np.arange(s, s + block_size) for s in s_r])[:n_r]
        boot_ret_r[idx_b] = float(np.corrcoef(prev_ret[idx_r], open_ret[idx_r])[0, 1])

        perm_idx = np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])
        perm_r = float(np.corrcoef(prev_ret, open_ret[perm_idx])[0, 1])
        if abs(perm_r) >= abs(ret_pearson_r):
            perm_exceed += 1

    gap_std = float(np.std(gap_series, ddof=1))
    var_ratio_pct = ((gap_std ** 2) / (monthly_ret_std ** 2)) * 100.0
    perm_p = float((perm_exceed + 1) / (n_boot + 1))

    return {
        "n_level_obs": int(len(lvl_df)),
        "level_pearson_r_descriptive": round(level_r, 6),
        "level_spearman_rho_descriptive": round(level_rho, 6),
        "n_gap_obs": int(n_g),
        "open_gap_pct_mean": round(float(np.mean(gap_series)), 4),
        "open_gap_pct_median": round(float(np.median(gap_series)), 4),
        "open_gap_pct_std": round(gap_std, 4),
        "monthly_return_pct_std": round(monthly_ret_std, 4),
        "gap_to_monthly_variance_pct": round(var_ratio_pct, 4),
        "adf_open_gap_stat": round(float(adf_gap.statistic), 4),
        "adf_open_gap_pvalue": float(adf_gap.pvalue),
        "hac_open_gap_mean_se": round(float(np.asarray(hac_gap.bse)[0]), 4),
        "hac_open_gap_mean_pvalue": float(np.asarray(hac_gap.pvalues)[0]),
        "block_boot_open_gap_mean_95_ci": (
            round(float(np.percentile(boot_gap_means, 2.5)), 4),
            round(float(np.percentile(boot_gap_means, 97.5)), 4),
        ),
        "hac_gap_on_prev_return_beta": round(float(np.asarray(hac_gap_mom.params)[1]), 4),
        "hac_gap_on_prev_return_pvalue": float(np.asarray(hac_gap_mom.pvalues)[1]),
        "n_return_obs": int(n_r),
        "adf_open_return_stat": round(float(adf_open_ret.statistic), 4),
        "adf_open_return_pvalue": float(adf_open_ret.pvalue),
        "return_pearson_r": round(ret_pearson_r, 6),
        "return_spearman_rho": round(ret_spearman_rho, 6),
        "block_boot_return_r_95_ci": (
            round(float(np.percentile(boot_ret_r, 2.5)), 6),
            round(float(np.percentile(boot_ret_r, 97.5)), 6),
        ),
        "hac_return_slope": round(float(np.asarray(hac_ret.params)[1]), 4),
        "hac_return_se": round(float(np.asarray(hac_ret.bse)[1]), 4),
        "hac_return_t": round(float(np.asarray(hac_ret.tvalues)[1]), 2),
        "hac_return_pvalue": float(np.asarray(hac_ret.pvalues)[1]),
        "block_perm_return_pvalue": round(perm_p, 6),
    }


def save_model_artifact(
    model: Any,
    output_path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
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
