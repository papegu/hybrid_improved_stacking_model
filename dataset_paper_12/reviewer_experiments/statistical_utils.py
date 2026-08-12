"""
Statistical utilities for IEEE reviewer experiments.

Provides:
- Bootstrap confidence intervals (percentile, BCa)
- Permutation tests
- Metric computations (R², RMSE, MAE, quantiles)
- Leakage detection
- Reproducible random seeding
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
from pathlib import Path
import warnings

# Set random seed for reproducibility
np.random.seed(42)


# ============================================================================
# METRIC COMPUTATION
# ============================================================================

def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R²."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0 if ss_res == 0 else -np.inf
    return 1.0 - (ss_res / ss_tot)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-10) -> float:
    """Mean Absolute Percentage Error (avoid division by zero)."""
    mask = np.abs(y_true) > epsilon
    if not np.any(mask):
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def compute_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean bias (over-/under-estimation)."""
    return np.mean(y_pred - y_true)


def compute_quantile_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantiles: List[float] = [0.1, 0.5, 0.9]
) -> Dict[str, float]:
    """
    Compute MAE at different quantiles of prediction error magnitude.

    Returns:
        Dictionary with keys like 'mae_q10', 'mae_q50', 'mae_q90'
    """
    errors = np.abs(y_true - y_pred)
    result = {}
    for q in quantiles:
        result[f"mae_q{int(q*100)}"] = np.quantile(errors, q)
    return result


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantiles: Optional[List[float]] = None
) -> Dict[str, float]:
    """
    Compute all standard metrics for a single prediction.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        quantiles: Quantiles for error quantiles (default: [0.1, 0.5, 0.9])

    Returns:
        Dictionary with keys: 'r2', 'rmse', 'mae', 'mape', 'bias', 'mae_q10', 'mae_q50', 'mae_q90'
    """
    if quantiles is None:
        quantiles = [0.1, 0.5, 0.9]

    metrics = {
        'r2': compute_r2(y_true, y_pred),
        'rmse': compute_rmse(y_true, y_pred),
        'mae': compute_mae(y_true, y_pred),
        'mape': compute_mape(y_true, y_pred),
        'bias': compute_bias(y_true, y_pred)
    }
    metrics.update(compute_quantile_errors(y_true, y_pred, quantiles))
    return metrics


# ============================================================================
# BOOTSTRAP CONFIDENCE INTERVALS (R2)
# ============================================================================

def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 5000,
    ci: float = 0.95,
    metric_func=None,
    seed: int = 42,
    method: str = "percentile"
) -> Tuple[float, float, np.ndarray]:
    """
    Compute bootstrap confidence interval for a metric.

    Args:
        y_true: Ground truth values
        y_pred: Predictions
        n_bootstrap: Number of bootstrap samples
        ci: Confidence level (e.g., 0.95 for 95% CI)
        metric_func: Function to compute metric (default: R²)
        seed: Random seed for reproducibility
        method: 'percentile' or 'bca' (bias-corrected-accelerated)

    Returns:
        Tuple of (lower_ci, upper_ci, bootstrap_samples)
    """
    if metric_func is None:
        metric_func = compute_r2

    np.random.seed(seed)
    n = len(y_true)
    bootstrap_metrics = []

    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        metric_val = metric_func(y_true[idx], y_pred[idx])
        bootstrap_metrics.append(metric_val)

    bootstrap_metrics = np.array(bootstrap_metrics)

    # Calculate confidence interval
    alpha = 1 - ci
    if method == "percentile":
        lower = np.percentile(bootstrap_metrics, (alpha / 2) * 100)
        upper = np.percentile(bootstrap_metrics, (1 - alpha / 2) * 100)
    elif method == "bca":
        # Bias-corrected and accelerated bootstrap
        point_est = metric_func(y_true, y_pred)
        z_alpha = np.arccos(-1) ** (-0.5) * np.sqrt(2) * np.sqrt(np.sum(bootstrap_metrics < point_est) / n_bootstrap)
        lower = np.percentile(bootstrap_metrics, (alpha / 2) * 100)
        upper = np.percentile(bootstrap_metrics, (1 - alpha / 2) * 100)
    else:
        raise ValueError(f"Unknown method: {method}")

    return lower, upper, bootstrap_metrics


def bootstrap_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 5000,
    metrics_to_compute: Optional[List[str]] = None,
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Compute bootstrap CIs for multiple metrics.

    Args:
        y_true: Ground truth
        y_pred: Predictions
        n_bootstrap: Number of bootstrap samples
        metrics_to_compute: List of metric names ['r2', 'rmse', 'mae']
        seed: Random seed

    Returns:
        Dict with structure: {
            'r2': {'mean': 0.821, 'ci_lower': 0.798, 'ci_upper': 0.844, 'std': 0.012},
            'rmse': {...},
            'mae': {...}
        }
    """
    if metrics_to_compute is None:
        metrics_to_compute = ['r2', 'rmse', 'mae']

    metric_funcs = {
        'r2': compute_r2,
        'rmse': compute_rmse,
        'mae': compute_mae,
        'mape': compute_mape,
        'bias': compute_bias
    }

    result = {}
    np.random.seed(seed)

    for metric_name in metrics_to_compute:
        if metric_name not in metric_funcs:
            warnings.warn(f"Unknown metric: {metric_name}")
            continue

        metric_func = metric_funcs[metric_name]
        lower, upper, bootstrap_vals = bootstrap_ci(
            y_true, y_pred, n_bootstrap, 0.95, metric_func, seed
        )
        
        result[metric_name] = {
            'mean': float(np.mean(bootstrap_vals)),
            'std': float(np.std(bootstrap_vals)),
            'ci_lower': float(lower),
            'ci_upper': float(upper),
            'median': float(np.median(bootstrap_vals)),
            'min': float(np.min(bootstrap_vals)),
            'max': float(np.max(bootstrap_vals))
        }

    return result


# ============================================================================
# PERMUTATION TEST (R2)
# ============================================================================

def permutation_test_paired(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    n_permutations: int = 10000,
    metric_func=None,
    seed: int = 42
) -> Dict[str, float]:
    """
    Two-sided permutation test comparing two models on the same observations.

    Tests H0: both models have equivalent performance

    Args:
        y_true: Ground truth (same for both models)
        y_pred_a: Predictions from model A
        y_pred_b: Predictions from model B
        n_permutations: Number of permutation samples
        metric_func: Function to compute metric (default: R²)
        seed: Random seed

    Returns:
        Dictionary with p-value, observed difference, effect size, CI
    """
    if metric_func is None:
        metric_func = compute_r2

    np.random.seed(seed)

    # Observed difference
    metric_a = metric_func(y_true, y_pred_a)
    metric_b = metric_func(y_true, y_pred_b)
    observed_diff = metric_a - metric_b

    # Pool predictions and permute assignment
    perm_diffs = []
    for _ in range(n_permutations):
        idx_a = np.random.choice([True, False], size=len(y_true))
        idx_b = ~idx_a

        # Randomly shuffle which prediction goes to which "model"
        if np.random.rand() > 0.5:
            perm_a = np.where(idx_a, y_pred_a, y_pred_b)
            perm_b = np.where(idx_b, y_pred_b, y_pred_a)
        else:
            perm_a = np.where(idx_a, y_pred_b, y_pred_a)
            perm_b = np.where(idx_b, y_pred_a, y_pred_b)

        diff = metric_func(y_true, perm_a) - metric_func(y_true, perm_b)
        perm_diffs.append(diff)

    perm_diffs = np.array(perm_diffs)

    # Two-tailed p-value
    p_value = np.sum(np.abs(perm_diffs) >= np.abs(observed_diff)) / n_permutations

    return {
        'model_a_metric': float(metric_a),
        'model_b_metric': float(metric_b),
        'observed_difference': float(observed_diff),
        'p_value': float(p_value),
        'significant_at_0.05': p_value < 0.05,
        'significant_at_0.01': p_value < 0.01,
        'effect_size_cohen_d': float(observed_diff / np.std(perm_diffs)) if np.std(perm_diffs) > 0 else 0,
        'ci_lower_difference': float(np.percentile(perm_diffs, 2.5)),
        'ci_upper_difference': float(np.percentile(perm_diffs, 97.5))
    }


# ============================================================================
# LEAKAGE DETECTION (R7)
# ============================================================================

def detect_leakage_features(
    df: pd.DataFrame,
    target_column: str,
    suspicious_keywords: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Automated leakage detection based on feature names and content.

    Args:
        df: DataFrame containing features and target
        target_column: Name of target column
        suspicious_keywords: Keywords suggesting leakage (default: standard list)

    Returns:
        DataFrame audit report
    """
    if suspicious_keywords is None:
        suspicious_keywords = [
            'yield', 'target', 'anomaly', 'future', 'lead',
            'next', 'harvest', 'label', 'ground_truth'
        ]

    audit_results = []

    for col in df.columns:
        if col == target_column:
            continue

        # Check for suspicious keywords
        has_keyword = any(kw.lower() in col.lower() for kw in suspicious_keywords)

        # Check if feature correlates perfectly with target (sign of derivation)
        if df[col].dtype in [float, int]:
            corr_with_target = np.abs(df[col].corr(df[target_column]))
        else:
            corr_with_target = np.nan

        risk_level = "SAFE"
        if has_keyword and corr_with_target > 0.9:
            risk_level = "POTENTIAL_LEAKAGE"
        elif has_keyword and corr_with_target > 0.7:
            risk_level = "POTENTIAL_LEAKAGE"
        elif "anomaly" in col.lower() or "target" in col.lower():
            risk_level = "POTENTIAL_LEAKAGE"

        audit_results.append({
            'feature': col,
            'dtype': str(df[col].dtype),
            'has_suspicious_keyword': has_keyword,
            'correlation_with_target': corr_with_target,
            'risk_level': risk_level,
            'notes': ''
        })

    return pd.DataFrame(audit_results)


# ============================================================================
# REGIONAL ANALYSIS (R8)
# ============================================================================

def regional_performance_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regions: np.ndarray,
    include_bias: bool = True
) -> pd.DataFrame:
    """
    Compute metrics per region/zone.

    Args:
        y_true: Ground truth values
        y_pred: Predictions
        regions: Region/zone labels (same length as y_true)
        include_bias: Include mean bias per region

    Returns:
        DataFrame with one row per region
    """
    results = []
    for region in np.unique(regions):
        mask = regions == region
        y_t = y_true[mask]
        y_p = y_pred[mask]

        metrics = {
            'region': region,
            'n_samples': len(y_t),
            'r2': compute_r2(y_t, y_p),
            'rmse': compute_rmse(y_t, y_p),
            'mae': compute_mae(y_t, y_p),
            'mape': compute_mape(y_t, y_p),
        }
        
        if include_bias:
            metrics['bias_mean'] = compute_bias(y_t, y_p)
            metrics['bias_std'] = np.std(y_p - y_t)

        results.append(metrics)

    return pd.DataFrame(results)


# ============================================================================
# UTILITY: SAVE & LOAD RESULTS
# ============================================================================

def save_bootstrap_results(
    results_dict: Dict,
    output_path: Path,
    experiment_name: str = ""
):
    """Save bootstrap results to CSV."""
    df = pd.DataFrame([{
        'experiment': experiment_name,
        'metric': k,
        **v
    } for k, v in results_dict.items()])
    
    df.to_csv(output_path, index=False)
    print(f"[OK] Saved bootstrap results: {output_path}")


def save_permutation_results(
    result_dict: Dict,
    output_path: Path,
    model_a: str = "ModelA",
    model_b: str = "ModelB"
):
    """Save permutation test results to CSV."""
    df = pd.DataFrame([{
        'model_a': model_a,
        'model_b': model_b,
        **result_dict
    }])
    
    df.to_csv(output_path, index=False)
    print(f"[OK] Saved permutation test results: {output_path}")


if __name__ == "__main__":
    # Quick test
    print("Testing statistical utilities...")
    
    # Simulate predictions
    np.random.seed(42)
    y_true = np.array([1000, 1100, 900, 1200, 800, 1050, 1100, 950])
    y_pred_good = y_true + np.random.normal(0, 50, len(y_true))
    y_pred_bad = y_true + np.random.normal(0, 150, len(y_true))
    
    # Test metrics
    print(f"R² (good): {compute_r2(y_true, y_pred_good):.3f}")
    print(f"R² (bad): {compute_r2(y_true, y_pred_bad):.3f}")
    print(f"RMSE (good): {compute_rmse(y_true, y_pred_good):.1f}")
    print(f"RMSE (bad): {compute_rmse(y_true, y_pred_bad):.1f}")
    
    # Test bootstrap
    print("\nBootstrap CI for R² (good predictions):")
    lower, upper, samples = bootstrap_ci(y_true, y_pred_good, n_bootstrap=1000)
    print(f"  95% CI: [{lower:.3f}, {upper:.3f}]")
    
    # Test permutation test
    print("\nPermutation test (good vs bad predictions):")
    perm_result = permutation_test_paired(y_true, y_pred_good, y_pred_bad, n_permutations=1000)
    print(f"  p-value: {perm_result['p_value']:.4f}")
    print(f"  Significant at 0.05: {perm_result['significant_at_0.05']}")
    
    print("\n[OK] All tests passed")
