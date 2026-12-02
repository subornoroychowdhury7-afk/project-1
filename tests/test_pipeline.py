"""Unit tests for fail-fast validation, causal leakage checks, CV selection, and inference."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from streamlit.testing.v1 import AppTest

from src.data_loader import load_yesbank_data
from src.features import compute_vif, engineer_features, get_feature_sets
from src.modeling import (
    LogReturnTargetRegressor,
    build_next_month_feature_row,
    chronological_split,
    compute_regression_metrics,
    evaluate_h1_price_continuity,
    evaluate_model_suite,
    forecast_next_month_close,
    load_model_artifact,
    make_scaled_pipeline,
    moving_block_bootstrap_ci,
    save_model_artifact,
    walk_forward_track_c_evaluation,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data_YesBank_StockPrices.csv"


class TestYesBankPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_raw, cls.audit = load_yesbank_data(DATA_PATH, strict=True)
        cls.df = engineer_features(cls.df_raw)
        cls.fsets = get_feature_sets()

    def test_data_integrity_and_fail_fast_validation(self) -> None:
        self.assertEqual(self.audit["clean_shape"], (185, 5))
        self.assertEqual(sum(self.audit["null_counts"].values()), 0)
        self.assertEqual(self.audit["ohlc_violations"], 0)
        self.assertTrue(self.df_raw["Date"].is_monotonic_increasing)

        # Verify strict=True raises ValueError on corrupted CSVs
        base_csv = pd.read_csv(DATA_PATH)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Missing/Null value
            df_null = base_csv.copy()
            df_null.loc[5, "Close"] = np.nan
            p_null = tmp / "null.csv"
            df_null.to_csv(p_null, index=False)
            with self.assertRaises(ValueError):
                load_yesbank_data(p_null, strict=True)

            # 2. Duplicate date
            df_dup = pd.concat([base_csv.iloc[:5], base_csv.iloc[[4]]], ignore_index=True)
            p_dup = tmp / "dup.csv"
            df_dup.to_csv(p_dup, index=False)
            with self.assertRaises(ValueError):
                load_yesbank_data(p_dup, strict=True)

            # 3. OHLC consistency violation (Low > High)
            df_ohlc = base_csv.copy()
            df_ohlc.loc[10, "Low"] = df_ohlc.loc[10, "High"] + 5.0
            p_ohlc = tmp / "ohlc.csv"
            df_ohlc.to_csv(p_ohlc, index=False)
            with self.assertRaises(ValueError):
                load_yesbank_data(p_ohlc, strict=True)

            # 4. Missing month interval
            df_gap = base_csv.drop(index=12).reset_index(drop=True)
            p_gap = tmp / "gap.csv"
            df_gap.to_csv(p_gap, index=False)
            with self.assertRaises(ValueError):
                load_yesbank_data(p_gap, strict=True)

    def test_causal_features_at_and_after_mutation_plus_inference_parity(self) -> None:
        causal_cols = self.fsets["causal_lag_forecast"]

        # Mutate row 180 completely: causal features AT row 180 must be 100% unchanged!
        pert_180 = self.df_raw.copy()
        pert_180.loc[180, ["Open", "High", "Low", "Close"]] = 9999.0
        eng_180 = engineer_features(pert_180)
        np.testing.assert_allclose(
            self.df.loc[180, causal_cols].to_numpy(dtype=float),
            eng_180.loc[180, causal_cols].to_numpy(dtype=float),
        )
        # Forward causality: AT row 181, Prev_Close must reflect row 180's mutation (9999.0),
        # while Close_Lag2 at row 181 remains row 179's original close!
        self.assertEqual(float(eng_180.loc[181, "Prev_Close"]), 9999.0)
        self.assertEqual(float(eng_180.loc[181, "Close_Lag2"]), float(self.df_raw.loc[179, "Close"]))

        # Mutate final row 184: causal features at AND up to 184 remain invariant
        pert_184 = self.df_raw.copy()
        pert_184.loc[184, ["Open", "High", "Low", "Close"]] = 8888.0
        eng_184 = engineer_features(pert_184)
        np.testing.assert_allclose(
            self.df.loc[180:184, causal_cols].to_numpy(dtype=float),
            eng_184.loc[180:184, causal_cols].to_numpy(dtype=float),
        )

        # Training-inference parity: build_next_month_feature_row(df_raw.iloc[:k]) == engineer_features(df_raw).iloc[k]
        for k in (180, 181, 184):
            inf_row, next_dt = build_next_month_feature_row(self.df_raw.iloc[:k])
            self.assertEqual(next_dt, self.df_raw.loc[k, "Date"])
            np.testing.assert_allclose(
                inf_row[causal_cols].to_numpy(dtype=float).ravel(),
                self.df.loc[k, causal_cols].to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
            )

    def test_volatility_definitions_and_vif(self) -> None:
        # Verify Return_Volatility_3M is std of prior 3 monthly returns, not price levels
        idx = 50
        expected_ret_vol = float(self.df["Monthly_Return_Pct"].iloc[idx - 3 : idx].std(ddof=1))
        expected_lvl_std = float(self.df["Close"].iloc[idx - 3 : idx].std(ddof=1))
        self.assertAlmostEqual(float(self.df.loc[idx, "Return_Volatility_3M"]), expected_ret_vol, places=10)
        self.assertAlmostEqual(float(self.df.loc[idx, "Close_Level_Std_3M"]), expected_lvl_std, places=10)

        vif_decol = compute_vif(self.df, self.fsets["ohlc_decollinearized"])
        self.assertLess(vif_decol["VIF"].max(), 5.0)

    def test_chronological_split_and_cv_sorted_selection(self) -> None:
        X_tr, X_te, y_tr, y_te, d_tr, d_te = chronological_split(
            self.df, self.fsets["ohlc_base"], train_ratio=0.80
        )
        self.assertEqual(len(X_tr) + len(X_te), 185)
        self.assertLess(d_tr.max(), d_te.min())

        summary, models, _ = evaluate_model_suite(X_tr, X_te, y_tr, y_te, fast=True)
        self.assertTrue(summary["CV_RMSE"].is_monotonic_increasing)
        self.assertTrue(bool(summary.iloc[0]["Selected_By_CV"]))
        self.assertEqual(summary.iloc[0]["Model"], "Ridge_LogLog_Tuned")

        ci = moving_block_bootstrap_ci(y_te, models["Ridge_LogLog_Tuned"].predict(X_te), block_size=3, n_boot=300)
        self.assertLess(ci["RMSE_95_CI"][0], ci["RMSE_95_CI"][1])

    def test_track_c_forecast_and_walk_forward_consistency(self) -> None:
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

        wf_df, wf_dates, _ = walk_forward_track_c_evaluation(
            self.df, self.fsets["causal_lag_forecast"], train_ratio=0.80
        )
        self.assertEqual(len(wf_dates), len(X_te))
        self.assertIn("Naive_Persistence", set(wf_df["Model"]))

    def test_h1_stationary_continuity_and_hac(self) -> None:
        h1 = evaluate_h1_price_continuity(self.df, block_size=3, n_boot=300, seed=42)
        self.assertGreater(h1["level_pearson_r_descriptive"], 0.999)
        self.assertLess(h1["adf_open_gap_pvalue"], 0.01)
        self.assertLess(h1["adf_open_return_pvalue"], 0.01)
        self.assertLess(h1["gap_to_monthly_variance_pct"], 2.0)
        self.assertGreater(h1["block_boot_return_r_95_ci"][0], 0.98)
        self.assertAlmostEqual(h1["hac_return_slope"], 1.0, delta=0.05)
        self.assertLess(h1["block_perm_return_pvalue"], 0.01)

    def test_streamlit_predictor_app(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        self.assertFalse(at.exception)
        metric_values = {m.label: m.value for m in at.metric}
        self.assertIn("Naive Persistence (Baseline)", metric_values)
        self.assertIn("Track C ML Forecast", metric_values)
        self.assertIn("Ridge_LogLog_Tuned (CV #1)", metric_values)
        self.assertEqual(metric_values["Horizon Status"], "Out-of-Sample")

    def test_multiformat_dates_and_in_memory_csv_upload(self) -> None:
        base_csv = pd.read_csv(DATA_PATH)
        iso_df = base_csv.copy()
        iso_df["Date"] = self.df_raw["Date"].dt.strftime("%Y-%m-%d")

        ym_df = base_csv.copy()
        ym_df["Date"] = self.df_raw["Date"].dt.strftime("%Y-%m")

        # 1. Standard ISO YYYY-MM-DD in-memory BytesIO upload
        iso_bytes = io.BytesIO(iso_df.to_csv(index=False).encode("utf-8"))
        loaded_iso, audit_iso = load_yesbank_data(iso_bytes, strict=True)
        self.assertEqual(audit_iso["clean_shape"], (185, 5))
        self.assertTrue((loaded_iso["Date"] == self.df_raw["Date"]).all())

        # 2. ISO YYYY-MM in-memory StringIO upload
        ym_str = io.StringIO(ym_df.to_csv(index=False))
        loaded_ym, audit_ym = load_yesbank_data(ym_str, strict=True)
        self.assertEqual(audit_ym["clean_shape"], (185, 5))
        self.assertTrue((loaded_ym["Date"] == self.df_raw["Date"]).all())

        # 3. Supplied Jul-05 (%b-%y) in-memory upload
        raw_bytes = io.BytesIO(base_csv.to_csv(index=False).encode("utf-8"))
        loaded_b, audit_b = load_yesbank_data(raw_bytes, strict=True)
        self.assertEqual(audit_b["clean_shape"], (185, 5))

        # 4. Invalid date strings must still fail fast
        bad_df = iso_df.iloc[:15].copy()
        bad_df.loc[3, "Date"] = "not-a-valid-date"
        bad_buf = io.BytesIO(bad_df.to_csv(index=False).encode("utf-8"))
        with self.assertRaises(ValueError):
            load_yesbank_data(bad_buf, strict=True)

        # 5. Two dates in the same month must fail fast via monthly continuity check
        same_month_df = iso_df.iloc[:15].copy()
        same_month_df.loc[1, "Date"] = "2005-07-15"
        same_month_buf = io.BytesIO(same_month_df.to_csv(index=False).encode("utf-8"))
        with self.assertRaises(ValueError):
            load_yesbank_data(same_month_buf, strict=True)


if __name__ == "__main__":
    unittest.main()
