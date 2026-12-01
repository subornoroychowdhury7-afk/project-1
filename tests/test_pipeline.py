"""Unit tests for data loading, non-leaky feature engineering, CV selection, and inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from src.data_loader import load_yesbank_data
from src.features import compute_vif, engineer_features, get_feature_sets
from src.modeling import (
    LogReturnTargetRegressor,
    chronological_split,
    compute_regression_metrics,
    evaluate_model_suite,
    forecast_next_month_close,
    load_model_artifact,
    make_scaled_pipeline,
    moving_block_bootstrap_ci,
    save_model_artifact,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data_YesBank_StockPrices.csv"


class TestYesBankPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_raw, cls.audit = load_yesbank_data(DATA_PATH)
        cls.df = engineer_features(cls.df_raw)
        cls.fsets = get_feature_sets()

    def test_data_integrity_and_continuity(self) -> None:
        self.assertEqual(self.audit["clean_shape"], (185, 5))
        self.assertEqual(sum(self.audit["null_counts"].values()), 0)
        self.assertEqual(self.audit["duplicate_rows"], 0)
        self.assertEqual(self.audit["duplicate_dates"], 0)
        self.assertEqual(self.audit["ohlc_violations"], 0)
        self.assertEqual(self.audit["missing_month_gaps"], 0)
        self.assertTrue(self.df_raw["Date"].is_monotonic_increasing)

    def test_causal_features_have_no_target_leakage(self) -> None:
        np.testing.assert_allclose(
            self.df["Prev_Close"].iloc[1:].to_numpy(),
            self.df["Close"].iloc[:-1].to_numpy(),
        )
        perturbed = self.df_raw.copy()
        perturbed.loc[180:, "Close"] = 9999.0
        eng_perturbed = engineer_features(perturbed)
        np.testing.assert_allclose(
            self.df["MA_3"].iloc[5:180].to_numpy(),
            eng_perturbed["MA_3"].iloc[5:180].to_numpy(),
        )

    def test_decollinearized_vif_below_threshold(self) -> None:
        vif_decol = compute_vif(self.df, self.fsets["ohlc_decollinearized"])
        self.assertLess(vif_decol["VIF"].max(), 5.0)

    def test_chronological_split_and_cv_sorted_selection(self) -> None:
        X_tr, X_te, y_tr, y_te, d_tr, d_te = chronological_split(
            self.df, self.fsets["ohlc_base"], train_ratio=0.80
        )
        self.assertEqual(len(X_tr) + len(X_te), 185)
        self.assertLess(d_tr.max(), d_te.min())

        summary, models, _ = evaluate_model_suite(X_tr, X_te, y_tr, y_te, fast=True)
        # Ensure ranking is strictly ascending by CV_RMSE (never Test_RMSE)
        self.assertTrue(summary["CV_RMSE"].is_monotonic_increasing)
        self.assertTrue(bool(summary.iloc[0]["Selected_By_CV"]))
        self.assertEqual(summary.iloc[0]["Model"], "Ridge_LogLog_Tuned")

        ci = moving_block_bootstrap_ci(y_te, models["Ridge_LogLog_Tuned"].predict(X_te), block_size=3, n_boot=300)
        self.assertLess(ci["RMSE_95_CI"][0], ci["RMSE_95_CI"][1])

    def test_track_c_forecast_pipeline_and_artifact_roundtrip(self) -> None:
        X_tr, X_te, y_tr, y_te, _, _ = chronological_split(
            self.df, self.fsets["causal_lag_forecast"], train_ratio=0.80
        )
        model = LogReturnTargetRegressor(
            estimator=make_scaled_pipeline(Ridge(alpha=10.0), "standard"),
            anchor_col="Prev_Close",
        )
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        metrics = compute_regression_metrics(y_te, preds, X_tr.shape[1])
        self.assertGreater(metrics["R2"], 0.85)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved = save_model_artifact(
                model,
                Path(tmpdir) / "forecast_model.joblib",
                metadata={"model_name": "Return_Ridge", "features": self.fsets["causal_lag_forecast"]},
            )
            loaded = load_model_artifact(saved)
            out = forecast_next_month_close(loaded, self.df_raw.iloc[:-1])
            self.assertEqual(out["forecast_month"], "Nov-2020")
            self.assertGreater(out["predicted_close"], 0.0)


if __name__ == "__main__":
    unittest.main()
