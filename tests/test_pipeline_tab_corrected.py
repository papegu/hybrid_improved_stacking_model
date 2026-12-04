import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = ROOT / "scripts" / "pipeline_tab_corrected.py"
SPEC = importlib.util.spec_from_file_location("pipeline_tab_corrected", PIPELINE_PATH)
PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)


def make_frame(years=16):
    rows = []
    for zone_number, zone in enumerate(("North", "South")):
        for offset in range(years):
            yield_value = 0.8 + zone_number * 0.25 + offset * 0.04
            rows.append({
                "zone": zone,
                "year": 2000 + offset,
                "date": pd.Timestamp(2000 + offset, 12, 31),
                "yield": yield_value,
                "Yield_kg_ha": yield_value * 1000,
                "yield_t_ha": yield_value,
                "anomaly": offset * 0.01,
                "anomaly_pct": offset * 0.1,
                "yield_ma3": yield_value - 0.02,
                "yield_lag1": yield_value - 0.04,
                "rainfall_mm": np.nan if offset == 0 else 20.0 + offset,
                "good_year_indicator": offset % 2,
            })
    return pd.DataFrame(rows)


def make_dataset():
    dataset = PIPELINE.TabSeqDataset(
        make_frame(), seq_len=4, stride=4
    )
    train_idx, val_idx = PIPELINE.split_temporal_by_zone(
        dataset, split_ratio=0.2, verbose=False
    )
    train_idx, val_idx = PIPELINE.build_common_valid_indices(
        dataset, train_idx, val_idx, label="test split"
    )
    return dataset, train_idx, val_idx


class PipelineClassicalBaselineTests(unittest.TestCase):
    def test_corrected_paired_ttest_compares_per_zone_mae(self):
        result = PIPELINE.corrected_paired_ttest(
            y_true=np.zeros(6),
            y_pred_mlp=np.asarray([1, 1, 2, 2, 3, 3], dtype=float),
            y_pred_plr=np.ones(6),
            zone_ids=np.asarray(["East", "East", "North", "North", "West", "West"]),
        )

        self.assertEqual(result["n_zones"], 3)
        self.assertEqual(result["df"], 2)
        self.assertAlmostEqual(result["mean_mae_mlp"], 2.0)
        self.assertAlmostEqual(result["mean_mae_plr"], 1.0)
        self.assertAlmostEqual(result["mean_diff"], 1.0)
        self.assertEqual(result["zone_ids"], ["East", "North", "West"])

    def test_corrected_paired_ttest_rejects_misaligned_inputs(self):
        with self.assertRaisesRegex(ValueError, "exactly the same length"):
            PIPELINE.corrected_paired_ttest(
                np.zeros(2), np.zeros(2), np.zeros(1), np.asarray(["A", "B"])
            )

    def test_common_indices_and_ar3_use_exactly_three_past_yields(self):
        dataset, train_idx, val_idx = make_dataset()

        self.assertEqual(len(train_idx), 6)
        self.assertEqual(len(val_idx), 2)
        self.assertFalse(set(train_idx) & set(val_idx))
        self.assertNotIn("yield", [name.lower() for name in dataset.tab_cols])

        index = int(train_idx[0])
        values = dataset[index]["yield"].numpy()
        extracted = PIPELINE._extract_classical_samples(
            dataset, np.asarray([index])
        )
        np.testing.assert_array_equal(
            extracted["X_ar3"][0], values[-4:-1]
        )
        self.assertEqual(extracted["y"][0], values[-1])
        self.assertEqual(extracted["X_ar3"].shape, (1, 3))

    def test_invalid_target_window_is_removed_from_common_split(self):
        dataset, train_idx, val_idx = make_dataset()
        zone, start, _, _ = dataset.index[int(val_idx[0])]
        dataset.groups[zone].loc[start + dataset.seq_len - 1, "yield"] = np.nan

        kept_train, kept_val = PIPELINE.build_common_valid_indices(
            dataset, train_idx, val_idx, label="invalid-target test"
        )

        self.assertEqual(kept_train.tolist(), train_idx.tolist())
        self.assertEqual(len(kept_val), len(val_idx) - 1)

    def test_target_derived_features_are_zeroed_at_prediction_step(self):
        dataset, train_idx, val_idx = make_dataset()
        with tempfile.TemporaryDirectory() as temp_dir:
            PIPELINE.audit_predictor_roles(
                dataset, np.concatenate([train_idx, val_idx]), Path(temp_dir)
            )
        sample = dataset[int(train_idx[0])]["tabular"].numpy()
        feature_indices = {
            name.lower(): index for index, name in enumerate(dataset.tab_cols)
        }
        for name in ("anomaly", "anomaly_pct", "yield_ma3"):
            self.assertNotIn(name, feature_indices)
        for name in PIPELINE.TARGET_LEAKAGE_LAST_STEP:
            if name in feature_indices:
                self.assertEqual(sample[-1, feature_indices[name]], 0.0)
        self.assertEqual(dataset.groups["North"].loc[0, "rainfall_mm"], 0.0)

    def test_classical_models_write_full_sample_outputs(self):
        dataset, train_idx, val_idx = make_dataset()
        with tempfile.TemporaryDirectory() as temp_dir:
            results = PIPELINE.evaluate_classical_baselines(
                dataset, train_idx, val_idx, Path(temp_dir)
            )
            result_path = Path(temp_dir) / "classical_baselines_results.csv"
            prediction_path = Path(temp_dir) / "classical_baselines_predictions.csv"

            self.assertTrue(result_path.is_file())
            self.assertTrue(prediction_path.is_file())
            self.assertTrue({"AR(3)", "Ridge", "RandomForest"}.issubset(
                set(results["model"])
            ))
            for result in results[results["status"] == "ok"].to_dict("records"):
                self.assertEqual(result["n"], len(val_idx))
            predictions = pd.read_csv(prediction_path)
            for _, group in predictions.groupby("model"):
                self.assertEqual(len(group), len(val_idx))

    def test_missing_xgboost_does_not_skip_other_baselines(self):
        dataset, train_idx, val_idx = make_dataset()
        with patch.object(PIPELINE, "XGBOOST_AVAILABLE", False), patch.object(
            PIPELINE, "XGBOOST_IMPORT_ERROR", "not installed"
        ):
            results = PIPELINE.evaluate_classical_baselines(
                dataset, train_idx, val_idx, Path(tempfile.gettempdir()),
                write_outputs=False, verbose=False
            )

        self.assertIn("XGBoost", set(results["model"]))
        self.assertEqual(
            results.loc[results["model"] == "XGBoost", "status"].item(),
            "unavailable"
        )
        self.assertTrue(
            (results.loc[results["model"] != "XGBoost", "status"] == "ok").all()
        )

    def test_t4_architecture_uses_only_available_spectral_bins_and_scales(self):
        args = SimpleNamespace(
            fedformer_modes=0,
            timesnet_top_k=3,
            timesnet_channels=4,
            timemixer_scales=2,
            temporal_layers=1,
            d_model=8,
            dropout=0.1,
        )
        models = PIPELINE.build_base_neural_models(
            in_dim=3, seq_len=4, args=args, device=torch.device("cpu")
        )

        self.assertEqual(models["TimesNet"].blocks[0].top_k, 2)
        self.assertEqual(models["FEDformerLite"].blocks[0].attn.n_modes, 3)
        lengths = [
            layer[0].in_features
            for layer in models["TimeMixer"].blocks[0].temporal_mlps
        ]
        self.assertEqual(lengths, [4, 2])

        sample = torch.zeros(2, 4, 3)
        for model in models.values():
            prediction, _ = model(sample)
            self.assertEqual(tuple(prediction.shape), (2, 4))
            self.assertTrue(torch.isfinite(prediction).all())

    def test_nonfinite_predictions_are_not_scored(self):
        metrics = PIPELINE.checked_metrics_perf(
            np.asarray([1.0, 2.0]), np.asarray([1.0, np.inf])
        )
        self.assertEqual(metrics["status"], "invalid_predictions")
        self.assertEqual(metrics["n"], 0)
        self.assertTrue(np.isnan(metrics["RMSE"]))


if __name__ == "__main__":
    unittest.main()
