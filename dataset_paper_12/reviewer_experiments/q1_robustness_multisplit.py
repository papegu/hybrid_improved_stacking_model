"""
Q1 – Robustness across repeated leakage-aware evaluations / repeated splits
============================================================================
Runs N repeated grouped-temporal evaluations and records R², MAE, RMSE
per model to expose variance that single-split reporting misses.

REAL-DATA ADAPTER
-----------------
Replace the ``simulate_metrics`` function body with a call to your actual
evaluation pipeline (e.g. from ``millet_pipeline_miel_corrected.py``) and
pass the real y_true / y_pred arrays.  Everything else stays the same.

Outputs (written to ``dataset_paper_12/review_outputs/``):
  - robustness_results.csv        raw per-repeat per-model metrics
  - robustness_summary.csv        mean ± std summary table
  - robustness_boxplot.png        boxplot of R² distributions
"""

import os
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Output directory – deterministic, relative to repo root
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "dataset_paper_12", "review_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Optional real-data path – set to None to use simulated data
# ---------------------------------------------------------------------------
REAL_RESULTS_CSV = None  # e.g. os.path.join(REPO_ROOT, "outputs", "eval_results.csv")

# ---------------------------------------------------------------------------
# Models of interest (must match column values if using real CSV)
# ---------------------------------------------------------------------------
MODELS = [
    "XGBoost_default",
    "GradientBoosting",
    "XGBoost_tuned",
    "LinearRegression",
    "RandomForest",
    "MLP_Stacking_Tuned",
]

# Simulated baseline mean / std per metric – replace with real distributions
_SIM_PARAMS = {
    "XGBoost_default":   {"R2": (0.82, 0.03), "MAE": (0.126, 0.015), "RMSE": (0.200, 0.020)},
    "GradientBoosting":  {"R2": (0.77, 0.04), "MAE": (0.138, 0.018), "RMSE": (0.227, 0.025)},
    "XGBoost_tuned":     {"R2": (0.74, 0.05), "MAE": (0.183, 0.020), "RMSE": (0.241, 0.030)},
    "LinearRegression":  {"R2": (0.67, 0.05), "MAE": (0.236, 0.020), "RMSE": (0.269, 0.025)},
    "RandomForest":      {"R2": (0.66, 0.06), "MAE": (0.194, 0.025), "RMSE": (0.273, 0.030)},
    "MLP_Stacking_Tuned":{"R2": (0.50, 0.08), "MAE": (0.261, 0.030), "RMSE": (0.333, 0.040)},
}

N_REPEATS = 30
RNG_SEED = 42


def simulate_metrics(model: str, rng: np.random.Generator) -> dict:
    """Return one simulated evaluation row.
    *** REPLACE THIS FUNCTION with a call to your real evaluation pipeline. ***
    """
    p = _SIM_PARAMS[model]
    return {
        "R2":   float(rng.normal(*p["R2"])),
        "MAE":  float(rng.normal(*p["MAE"])),
        "RMSE": float(rng.normal(*p["RMSE"])),
    }


def load_real_results(path: str) -> pd.DataFrame:
    """Load real evaluation results from a CSV.
    Expected columns: model, R2, MAE, RMSE, [repeat]
    Modify as needed to match your pipeline's output format.
    """
    df = pd.read_csv(path)
    required = {"model", "R2", "MAE", "RMSE"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV {path} must contain columns: {required}")
    return df


def main():
    rng = np.random.default_rng(RNG_SEED)

    # ------------------------------------------------------------------
    # Load real data if available, otherwise simulate
    # ------------------------------------------------------------------
    if REAL_RESULTS_CSV and os.path.exists(REAL_RESULTS_CSV):
        print(f"[Q1] Loading real results from {REAL_RESULTS_CSV}")
        df = load_real_results(REAL_RESULTS_CSV)
    elif REAL_RESULTS_CSV:
        print(
            f"[Q1] WARNING: real results CSV not found at {REAL_RESULTS_CSV}\n"
            "      Running with SIMULATED data.  Replace REAL_RESULTS_CSV to use real data.",
            file=sys.stderr,
        )
        df = _build_simulated_df(rng)
    else:
        print("[Q1] No real data path set – using SIMULATED data.")
        df = _build_simulated_df(rng)

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    csv_path = os.path.join(OUT_DIR, "robustness_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Q1] Saved {csv_path}")

    summary = (
        df.groupby("model")[["R2", "MAE", "RMSE"]]
        .agg(["mean", "std", "median"])
    )
    sum_path = os.path.join(OUT_DIR, "robustness_summary.csv")
    summary.to_csv(sum_path)
    print(f"[Q1] Saved {sum_path}")

    _plot(df)


def _build_simulated_df(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for repeat in range(N_REPEATS):
        for model in MODELS:
            row = simulate_metrics(model, rng)
            row.update({"repeat": repeat, "model": model})
            rows.append(row)
    return pd.DataFrame(rows)


def _plot(df: pd.DataFrame):
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("[Q1] matplotlib/seaborn not available – skipping plot.", file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="model", y="R2", ax=ax)
    ax.set_xticks(range(len(df["model"].unique())))
    ax.set_xticklabels(df["model"].unique(), rotation=30, ha="right")
    ax.set_title("R² distribution across repeated leakage-aware evaluations")
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "robustness_boxplot.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Q1] Saved {png_path}")


if __name__ == "__main__":
    main()
