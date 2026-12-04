
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STATISTICAL ANALYSIS FOR SCIENTIFIC REPORTS
Major Comment 8:
- Paired statistical comparisons
- Cluster bootstrap by geographical unit
- Confidence intervals for MAE, RMSE and R2
- Distribution of paired errors
- Bootstrap visualization
- CSV and PNG outputs

No model training is performed.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(".")
INPUT_DIR = BASE_DIR / "revision_inputs"
OUTPUT_DIR = BASE_DIR / "dataset_paper_12" / "revision_outputs"
FIG_DIR = BASE_DIR / "dataset_paper_12" / "figs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 10000
CONFIDENCE = 0.95
RANDOM_SEED = 42

# Input files
SENEGAL_FILE = INPUT_DIR / "senegal_predictions.csv"
SYNTHETIC_FILE = INPUT_DIR / "synthetic_predictions.csv"


# ============================================================
# 2. METRIC FUNCTIONS
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }


def paired_error_test(y_true, pred_a, pred_b, cluster_ids):
    """
    Paired t-test on cluster-level mean absolute errors.

    One paired observation per geographical cluster.
    Difference = MAE_A - MAE_B.
    """

    data = pd.DataFrame({
        "y_true": y_true,
        "pred_a": pred_a,
        "pred_b": pred_b,
        "cluster": cluster_ids
    })

    data["error_a"] = abs(data["y_true"] - data["pred_a"])
    data["error_b"] = abs(data["y_true"] - data["pred_b"])

    cluster_errors = data.groupby("cluster").agg(
        MAE_A=("error_a", "mean"),
        MAE_B=("error_b", "mean")
    )

    differences = (
        cluster_errors["MAE_A"] - cluster_errors["MAE_B"]
    ).dropna()

    if len(differences) < 3:
        raise ValueError("Insufficient clusters for paired t-test.")

    result = stats.ttest_1samp(differences, popmean=0)

    return {
        "n_clusters": len(differences),
        "mean_difference": differences.mean(),
        "std_difference": differences.std(ddof=1),
        "t_statistic": result.statistic,
        "degrees_freedom": len(differences) - 1,
        "p_value": result.pvalue,
        "shapiro_p": (
            stats.shapiro(differences).pvalue
            if 3 <= len(differences) <= 5000 else np.nan
        )
    }, differences


# ============================================================
# 3. CLUSTER BOOTSTRAP
# ============================================================

def cluster_bootstrap(
    df,
    cluster_col,
    target_col,
    pred_a_col,
    pred_b_col,
    n_bootstrap=10000,
    confidence=0.95,
    seed=42
):
    """
    Resample complete geographical clusters with replacement.

    Paired predictions are retained for each sampled observation.
    """

    required = [
        cluster_col,
        target_col,
        pred_a_col,
        pred_b_col
    ]

    data = df[required].copy()

    data = data.dropna()

    clusters = data[cluster_col].unique()
    n_clusters = len(clusters)

    if n_clusters < 5:
        raise ValueError("Too few geographical clusters.")

    rng = np.random.default_rng(seed)

    # Original performance
    y = data[target_col].to_numpy()
    a = data[pred_a_col].to_numpy()
    b = data[pred_b_col].to_numpy()

    metrics_a = calculate_metrics(y, a)
    metrics_b = calculate_metrics(y, b)

    observed = {
        "MAE_A": metrics_a["MAE"],
        "MAE_B": metrics_b["MAE"],
        "RMSE_A": metrics_a["RMSE"],
        "RMSE_B": metrics_b["RMSE"],
        "R2_A": metrics_a["R2"],
        "R2_B": metrics_b["R2"]
    }

    observed["Delta_MAE"] = (
        observed["MAE_A"] - observed["MAE_B"]
    )
    observed["Delta_RMSE"] = (
        observed["RMSE_A"] - observed["RMSE_B"]
    )
    observed["Delta_R2"] = (
        observed["R2_A"] - observed["R2_B"]
    )

    # Keep complete cluster data
    cluster_data = {
        cluster: data[data[cluster_col] == cluster]
        for cluster in clusters
    }

    bootstrap_results = []

    for iteration in range(n_bootstrap):

        sampled_clusters = rng.choice(
            clusters,
            size=n_clusters,
            replace=True
        )

        # A repeated cluster is repeated as a complete block
        sampled = pd.concat(
            [cluster_data[c] for c in sampled_clusters],
            ignore_index=True
        )

        yt = sampled[target_col].to_numpy()
        pa = sampled[pred_a_col].to_numpy()
        pb = sampled[pred_b_col].to_numpy()

        ma = calculate_metrics(yt, pa)
        mb = calculate_metrics(yt, pb)

        bootstrap_results.append({
            "Delta_MAE": ma["MAE"] - mb["MAE"],
            "Delta_RMSE": ma["RMSE"] - mb["RMSE"],
            "Delta_R2": ma["R2"] - mb["R2"]
        })

    boot = pd.DataFrame(bootstrap_results)

    alpha = 1 - confidence

    results = []

    for metric in [
        "Delta_MAE",
        "Delta_RMSE",
        "Delta_R2"
    ]:

        values = boot[metric].dropna()

        results.append({
            "Metric": metric,
            "Observed_difference": observed[metric],
            "CI_lower": values.quantile(alpha / 2),
            "CI_upper": values.quantile(1 - alpha / 2),
            "Bootstrap_SE": values.std(ddof=1),
            "N_bootstrap": len(values),
            "Confidence_level": confidence
        })

    return (
        observed,
        pd.DataFrame(results),
        boot
    )


# ============================================================
# 4. VISUALIZATION
# ============================================================

def plot_bootstrap_distribution(boot, title, filename):

    metrics = [
        "Delta_MAE",
        "Delta_RMSE",
        "Delta_R2"
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, metric in zip(axes, metrics):

        values = boot[metric].dropna()

        ax.hist(
            values,
            bins=40,
            edgecolor="black",
            alpha=0.75
        )

        ax.axvline(
            0,
            linestyle="--",
            linewidth=2
        )

        ax.axvline(
            values.median(),
            linestyle="-",
            linewidth=2
        )

        ax.set_title(metric)
        ax.set_xlabel("Model A - Model B")
        ax.set_ylabel("Bootstrap frequency")
        ax.grid(alpha=0.25)

    fig.suptitle(title)
    plt.tight_layout()

    plt.savefig(
        FIG_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_paired_errors(differences, title, filename):

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        differences,
        bins="auto",
        edgecolor="black",
        alpha=0.75
    )

    ax.axvline(0, linestyle="--", linewidth=2)

    ax.axvline(
        differences.mean(),
        linestyle="-",
        linewidth=2
    )

    ax.set_title(title)
    ax.set_xlabel("Cluster MAE difference (A - B)")
    ax.set_ylabel("Number of clusters")
    ax.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        FIG_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 5. COMPLETE ANALYSIS
# ============================================================

def run_analysis(
    filename,
    experiment_name,
    cluster_col,
    target_col,
    pred_a_col,
    pred_b_col
):

    print("\n" + "=" * 75)
    print("EXPERIMENT:", experiment_name)
    print("=" * 75)

    if not filename.exists():
        print("Input file not found:", filename)
        return

    df = pd.read_csv(filename)

    required = [
        cluster_col,
        target_col,
        pred_a_col,
        pred_b_col
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        print("Missing columns:", missing)
        return

    df = df[required].dropna().copy()

    print("Observations:", len(df))
    print("Clusters:", df[cluster_col].nunique())

    # Paired cluster-level t-test
    test_result, differences = paired_error_test(
        df[target_col],
        df[pred_a_col],
        df[pred_b_col],
        df[cluster_col]
    )

    print("\nPAIRED T-TEST")
    for key, value in test_result.items():
        print(f"{key}: {value}")

    # Cluster bootstrap
    observed, ci, boot = cluster_bootstrap(
        df=df,
        cluster_col=cluster_col,
        target_col=target_col,
        pred_a_col=pred_a_col,
        pred_b_col=pred_b_col,
        n_bootstrap=N_BOOTSTRAP,
        confidence=CONFIDENCE,
        seed=RANDOM_SEED
    )

    print("\nORIGINAL PERFORMANCE")
    print(pd.Series(observed).to_string())

    print("\nBOOTSTRAP CONFIDENCE INTERVALS")
    print(ci.to_string(index=False))

    # Save results
    prefix = experiment_name.lower().replace(" ", "_")

    pd.DataFrame([test_result]).to_csv(
        OUTPUT_DIR / f"{prefix}_paired_ttest.csv",
        index=False
    )

    ci.to_csv(
        OUTPUT_DIR / f"{prefix}_bootstrap_ci.csv",
        index=False
    )

    boot.to_csv(
        OUTPUT_DIR / f"{prefix}_bootstrap_samples.csv",
        index=False
    )

    pd.Series(observed).to_csv(
        OUTPUT_DIR / f"{prefix}_original_metrics.csv",
        header=["value"]
    )

    pd.DataFrame({
        "cluster": differences.index,
        "MAE_difference": differences.values
    }).to_csv(
        OUTPUT_DIR / f"{prefix}_cluster_errors.csv",
        index=False
    )

    # Figures
    plot_bootstrap_distribution(
        boot,
        f"{experiment_name}: Cluster Bootstrap",
        f"{prefix}_bootstrap_distributions.png"
    )

    plot_paired_errors(
        differences,
        f"{experiment_name}: Paired Cluster Errors",
        f"{prefix}_paired_cluster_errors.png"
    )

    print("\nSaved statistical outputs for:", experiment_name)


# ============================================================
# 6. SENEGAL EXPERIMENT
# ============================================================

run_analysis(
    filename=SENEGAL_FILE,
    experiment_name="Senegal",
    cluster_col="region",
    target_col="y_true",
    pred_a_col="pred_mlp",
    pred_b_col="pred_xgb"
)


# ============================================================
# 7. SYNTHETIC EXPERIMENT
# ============================================================

run_analysis(
    filename=SYNTHETIC_FILE,
    experiment_name="Synthetic",
    cluster_col="state_id",
    target_col="y_true",
    pred_a_col="pred_hybrid",
    pred_b_col="pred_xgb"
)


# ============================================================
# 8. FINISH
# ============================================================

print("\n" + "=" * 75)
print("STATISTICAL ANALYSIS COMPLETED")
print("=" * 75)

print("Outputs:")
print(" - Paired t-test results")
print(" - Cluster bootstrap confidence intervals")
print(" - Bootstrap distributions")
print(" - Cluster-level paired error tables")
print(" - Original model performance")
