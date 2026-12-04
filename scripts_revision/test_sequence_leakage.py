#!/usr/bin/env python3
"""Focused test for target-derived feature exclusion in the sequence builder."""

import importlib.util
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "simulation_corrected_sklearn",
    ROOT / "simulation_corrected_sklearn.py",
)
SIMULATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SIMULATION)


class SequenceLeakageTests(unittest.TestCase):
    def test_target_aliases_are_excluded_and_current_target_is_masked(self) -> None:
        frame = pd.DataFrame({
            "zone": ["A"] * 4,
            "year": [2000, 2001, 2002, 2003],
            "date": pd.date_range("2000-12-31", periods=4, freq="YE"),
            "yield": [1.0, 2.0, 3.0, 4.0],
            "yield_kg_ha": [1000.0, 2000.0, 3000.0, 4000.0],
            "yield_t_ha": [1.0, 2.0, 3.0, 4.0],
            "region_yield_synth": [1.0, 2.0, 3.0, 4.0],
            "baseline_yield": [1.0, 1.5, 2.0, 2.5],
            "anomaly": [0.0, 0.5, 1.0, 1.5],
            "anomaly_pct": [0.0, 33.3, 50.0, 60.0],
            "yield_ma3": [1.0, 1.5, 2.0, 2.5],
            "good_year_indicator": [0, 0, 1, 1],
            "drought_indicator": [0, 0, 0, 0],
            "national_yield": [1.0, 2.0, 3.0, 4.0],
            "yield_lag1": [0.0, 1.0, 2.0, 3.0],
            "rainfall_mm": [10.0, 11.0, 12.0, 13.0],
        })

        sequence = SIMULATION.build_sequences(frame, seq_len=4, stride=4)[0]
        features = sequence["feat_cols"]

        for excluded in SIMULATION.EXCLUDED_TARGET_DERIVED_FEATURES:
            self.assertNotIn(excluded, features)
        target_index = features.index("yield_kg_ha")
        self.assertEqual(sequence["X"][-1, target_index], 0.0)
        self.assertEqual(sequence["X"][-2, target_index], 3000.0)
        self.assertEqual(sequence["X"][-1, features.index("yield_lag1")], 3.0)
        self.assertIn("rainfall_mm", features)


if __name__ == "__main__":
    unittest.main()
