"""
Central configuration for IEEE reviewer experiments (R2-R7).

This module defines paths, seeds, parameters, and constants for all
reproducible experiments addressing reviewer recommendations.

IMPORTANT: All experiments must use these centralized settings to ensure
reproducibility and consistency.
"""

import json
from pathlib import Path
from datetime import datetime

# ============================================================================
# ROOT PATHS
# ============================================================================

ROOT = Path(__file__).resolve().parents[2]  # repository root
DATASET_DIR = ROOT / "dataset_paper_12"
REVIEW_OUTPUTS = DATASET_DIR / "review_outputs"
REAL_DATA_DIR = ROOT / "processed"
SYNTHETIC_DIR = ROOT / "synthetic"
OUTPUTS_DIR = ROOT / "outputs"

# Data paths
REAL_SENEGAL_DATA = REAL_DATA_DIR / "complete_dataset.csv"
TRAIN_DATA = REAL_DATA_DIR / "train_data.csv"
TEST_DATA = REAL_DATA_DIR / "test_data.csv"

# Output subdirectories (auto-created)
OUTPUT_SUBDIR = {
    "statistical": REVIEW_OUTPUTS / "R2_statistical_rigor",
    "sequence": REVIEW_OUTPUTS / "R3_sequence_length",
    "synthetic": REVIEW_OUTPUTS / "R4_synthetic_validation",
    "meta_learner": REVIEW_OUTPUTS / "R5_meta_learner",
    "baselines": REVIEW_OUTPUTS / "R6_baselines_ablations",
    "leakage": REVIEW_OUTPUTS / "R7_leakage_audit",
    "regional": REVIEW_OUTPUTS / "R8_regional_performance",
    "diagnostics": REVIEW_OUTPUTS / "diagnostics"
}

# ============================================================================
# REPRODUCIBILITY: SEEDS & RANDOM STATES
# ============================================================================

GLOBAL_SEED = 42
NUMPY_SEED = 42
TENSORFLOW_SEED = 42
PYTORCH_SEED = 42
SCIKIT_SEED = 42

# Multiple seeds for robustness
RANDOM_SEEDS = [0, 1, 2]  # Match existing pipeline

# ============================================================================
# R2: STATISTICAL RIGOR PARAMETERS
# ============================================================================

R2_CONFIG = {
    "n_bootstrap_samples": 5000,
    "ci_method": "percentile",  # or 'bca' for bias-corrected-accelerated
    "ci_alpha": 0.05,  # 95% CI
    "permutation_n": 10000,
    "seed": GLOBAL_SEED,
    "metrics": ["r2", "rmse", "mae"],
    "quantile_percentiles": [10, 50, 90]
}

# ============================================================================
# R3: SEQUENCE LENGTH PARAMETERS
# ============================================================================

R3_CONFIG = {
    "sequence_lengths": [4, 6, 8],  # T values to compare
    "default_sequence": 4,
    "stride_strategy": "non_overlapping",  # stride = T
    "models_to_test": [
        "xgboost",
        "mlp_stacking",
        "timesnet",
        "fedformer_lite",
        "timemixer",
        "ridge",
        "elastic_net"
    ],
    "seed": GLOBAL_SEED
}

# Note: T=8 may not be feasible on real Senegal data (only 21 years, 14 regions)
# In that case, use simulated data clearly labeled as "controlled_simulation"

# ============================================================================
# R4: SYNTHETIC INDIA VALIDATION PARAMETERS
# ============================================================================

R4_CONFIG = {
    "dataset_name": "controlled_synthetic_india",
    "n_regions": 32,
    "n_years": 27,
    "baseline_yield_mu": 1200,  # kg/ha
    "baseline_yield_sigma": 200,
    "rainfall_mu": 600,  # mm
    "rainfall_sigma": 150,
    "rainfall_anomaly_sigma": 0.15,
    "functional_form": "cubic_polynomial",
    "poly_coefficients": {
        "a0": 1.0,  # baseline
        "a1": 0.8,  # linear response to anomaly
        "a2": 0.3,  # quadratic (diminishing returns)
        "a3": -0.05  # cubic (saturation)
    },
    "noise_std": 0.1,
    "train_test_split": 0.7,
    "seed": GLOBAL_SEED,
    "models_to_test": [
        "xgboost",
        "mlp_stacking",
        "ridge",
        "elastic_net",
        "random_forest"
    ]
}

# ============================================================================
# R5: META-LEARNER COMPARISON PARAMETERS
# ============================================================================

R5_CONFIG = {
    "meta_learner_variants": {
        "ridge": {"alpha": 0.01},
        "elastic_net": {"alpha": 1.0, "l1_ratio": 0.5},
        "mlp": {
            "hidden_layers": [64, 32],
            "activation": "relu",
            "lr": 0.001,
            "epochs": 50,
            "batch_size": 32,
            "early_stopping_patience": 5
        }
    },
    "base_learners": [
        "timesnet",
        "fedformer_lite",
        "timemixer"
    ],
    "track_learning_curves": True,  # Log train/val loss per epoch
    "seed": GLOBAL_SEED
}

# ============================================================================
# R6: BASELINES & ABLATIONS PARAMETERS
# ============================================================================

R6_CONFIG = {
    "baselines": {
        "mean": {},  # baseline = mean of training set
        "naive_last": {},  # y_pred = y_previous
        "ar1": {},  # Autoregressive(1)
        "ar4": {},  # Autoregressive(4) if data permits
        "arima_100": {},  # ARIMA(1,0,0)
        "arima_100_exog": {}  # ARIMA(1,0,0) with exogenous rainfall
    },
    "xgboost_ablations": {
        "lags_only": {
            "description": "Only lag features (yield_lag1, yield_lag2, etc.)"
        },
        "no_lags": {
            "description": "All features except lags"
        },
        "all_features": {
            "description": "Complete feature set (default)"
        }
    },
    "stacking_ablations": {
        "n_base_learners": [1, 2, 3],  # How many base learners to ensemble
        "selection_strategy": "sequential"  # Select first n in order
    },
    "seed": GLOBAL_SEED
}

# ============================================================================
# R7: LEAKAGE AUDIT PARAMETERS
# ============================================================================

R7_CONFIG = {
    "meta_feature_audit": {
        "enabled": True,
        "suspicious_keywords": [
            "yield", "target", "anomaly", "future", "lead",
            "next", "harvest", "label", "ground_truth"
        ],
        "required_checks": [
            "is_baseline_only",
            "no_future_info",
            "no_test_leakage",
            "no_target_derived"
        ]
    },
    "target_derived_audit": {
        "enabled": True,
        "common_targets": [
            "yield_kg_ha", "yield_t_ha", "yield",
            "anomaly", "anomaly_pct"
        ]
    },
    "output_format": "csv"  # meta_feature_leakage_audit.csv
}

# ============================================================================
# R8: REGIONAL PERFORMANCE PARAMETERS
# ============================================================================

R8_CONFIG = {
    "groupby_column": "region",
    "metrics": ["r2", "rmse", "mae", "bias_mean", "mae_by_quantile"],
    "geographic_analysis": {
        "use_latitude": True,
        "use_longitude": True,
        "use_rainfall": True
    },
    "seed": GLOBAL_SEED
}

# ============================================================================
# REPRODUCIBILITY & ENVIRONMENT TRACKING
# ============================================================================

EXECUTION_CONFIG = {
    "timestamp": datetime.now().isoformat(),
    "version": "1.0",
    "author": "IEEE Reviewer Experiments",
    "description": "Rigorous reproducible experiments for R2-R7 recommendations"
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def ensure_output_dirs():
    """Create all output subdirectories."""
    REVIEW_OUTPUTS.mkdir(parents=True, exist_ok=True)
    for subdir in OUTPUT_SUBDIR.values():
        subdir.mkdir(parents=True, exist_ok=True)
    return OUTPUT_SUBDIR


def get_output_path(category: str, filename: str) -> Path:
    """
    Get full path for output file in specific category.

    Args:
        category: Key in OUTPUT_SUBDIR (e.g., 'statistical', 'sequence')
        filename: Name of output file (e.g., 'senegal_bootstrap_ci.csv')

    Returns:
        Full Path to output file
    """
    if category not in OUTPUT_SUBDIR:
        raise ValueError(f"Unknown category: {category}. Available: {list(OUTPUT_SUBDIR.keys())}")
    return OUTPUT_SUBDIR[category] / filename


def save_config_snapshot(experiment_name: str):
    """
    Save a snapshot of the current configuration for reproducibility.

    Args:
        experiment_name: Name of the experiment (e.g., 'r2_statistical')
    """
    ensure_output_dirs()
    config_dict = {
        "experiment": experiment_name,
        "timestamp": EXECUTION_CONFIG["timestamp"],
        "seeds": {
            "global": GLOBAL_SEED,
            "numpy": NUMPY_SEED,
            "tensorflow": TENSORFLOW_SEED,
            "pytorch": PYTORCH_SEED,
            "scikit": SCIKIT_SEED,
            "multiple": RANDOM_SEEDS
        },
        "r2": R2_CONFIG,
        "r3": R3_CONFIG,
        "r4": R4_CONFIG,
        "r5": R5_CONFIG,
        "r6": R6_CONFIG,
        "r7": R7_CONFIG,
        "r8": R8_CONFIG
    }

    config_path = get_output_path("diagnostics", f"{experiment_name}_config.json")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)

    return config_path


def log_experiment_info(category: str, message: str):
    """Log experiment execution info."""
    print(f"[{category.upper()}] {message}")


# ============================================================================
# VALIDATION ON MODULE LOAD
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("EXPERIMENT CONFIGURATION SNAPSHOT")
    print("=" * 80)
    print()
    print(f"Root directory: {ROOT}")
    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Review outputs: {REVIEW_OUTPUTS}")
    print()
    print(f"Real Senegal data: {REAL_SENEGAL_DATA}")
    print(f"  Exists: {REAL_SENEGAL_DATA.exists()}")
    print()
    print("Output subdirectories:")
    for name, path in OUTPUT_SUBDIR.items():
        print(f"  {name:20s} -> {path}")
    print()
    print(f"Seeds (reproducibility):")
    print(f"  Global: {GLOBAL_SEED}")
    print(f"  Random seeds: {RANDOM_SEEDS}")
    print()
    print(f"Bootstrap samples (R2): {R2_CONFIG['n_bootstrap_samples']}")
    print(f"Sequence lengths (R3): {R3_CONFIG['sequence_lengths']}")
    print()
    print("Creating output directories...")
    ensure_output_dirs()
    print("[OK] All output directories created")
    print()
    print(f"Execution timestamp: {EXECUTION_CONFIG['timestamp']}")
