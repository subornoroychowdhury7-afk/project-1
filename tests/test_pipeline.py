"""Unit tests for data loading, non-leaky feature engineering, and modeling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data_loader import load_yesbank_data
from src.features import compute_vif, engineer_features, get_feature_sets
from src.modeling import (
    chronological_split,
    compute_regression_metrics,
    load_model_artifact,
    make_scaled_pipeline,
    save_model_artifact,
)
from sklearn.linear_model import Ridge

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
        # Prev_Close at row i must strictly equal Close at row i - 1
        np.testing.assert_allclose(
            self.df["Prev_Close"].iloc[1:].to_numpy(),
            self.df["Close"].iloc[:-1].to_numpy(),
        )
        # Mutating future Close rows must not alter earlier MA_3 or Prev_Close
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

    def test_chronological_split_and_artifact_roundtrip(self) -> None:
        X_tr, X_te, y_tr, y_te, d_tr, d_te = chronological_split(
            self.df, self.fsets["ohlc_base"], train_ratio=0.80
        )
        self.assertEqual(len(X_tr) + len(X_te), 185)
        self.assertLess(d_tr.max(), d_te.min())

        pipe = make_scaled_pipeline(Ridge(alpha=0.1), "standard", log_target=True, log_features=True)
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        metrics = compute_regression_metrics(y_te, preds, X_tr.shape[1])
        self.assertGreater(metrics["R2"], 0.98)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved = save_model_artifact(pipe, Path(tmpdir) / "test_model.joblib")
            loaded = load_model_artifact(saved)
            np.testing.assert_allclose(preds, loaded["model"].predict(X_te))


if __name__ == "__main__":
    unittest.main()
