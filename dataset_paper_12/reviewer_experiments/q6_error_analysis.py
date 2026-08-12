"""
Q6 – Error analysis / residual diagnostics
===========================================
Examines where the best model fails: by yield magnitude, by rainfall,
and across the temporal range.  Provides residual histograms, Q-Q plots,
and a scatter of absolute error vs key covariates.

REAL-DATA ADAPTER
-----------------
Set REAL_PREDICTIONS_CSV to a CSV with at minimum: y_true, y_pred.
Optional extra columns that will be used automatically if present:
  rainfall_mm, year, region

Outputs (written to ``dataset_paper_12/review_outputs/``):
  - error_analysis.csv          per-sample residual table
  - error_vs_target.png         scatter: |error| vs true yield
  - residual_histogram.png      histogram of residuals
  - residual_qq.png             Q-Q plot of residuals
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "dataset_paper_12", "review_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

REAL_PREDICTIONS_CSV = None  # e.g. "outputs/xgboost_test_predictions.csv"
RNG_SEED = 42
N_SIM = 200


def simulate_predictions(rng: np.random.Generator) -> pd.DataFrame:
    """Simulate predictions with heteroscedastic errors for illustration.
    *** Replace with real CSV when available. ***
    """
    y_true    = rng.normal(1.5, 0.5, N_SIM)
    # larger errors for extreme yields (heteroscedastic)
    noise_std = 0.15 + 0.10 * np.abs(y_true - y_true.mean())
    y_pred    = y_true + rng.normal(0, noise_std, N_SIM)
    rainfall  = rng.normal(600, 120, N_SIM)
    year      = rng.integers(2000, 2022, N_SIM)
    return pd.DataFrame({
        "y_true": y_true, "y_pred": y_pred,
        "rainfall_mm": rainfall, "year": year,
    })


def main():
    rng = np.random.default_rng(RNG_SEED)

    if REAL_PREDICTIONS_CSV:
        if os.path.exists(REAL_PREDICTIONS_CSV):
            print(f"[Q6] Loading predictions from {REAL_PREDICTIONS_CSV}")
            df = pd.read_csv(REAL_PREDICTIONS_CSV)
        else:
            print(
                f"[Q6] WARNING: {REAL_PREDICTIONS_CSV} not found – using simulated data.",
                file=sys.stderr,
            )
            df = simulate_predictions(rng)
    else:
        print("[Q6] No real predictions CSV set – using simulated data.")
        df = simulate_predictions(rng)

    df["residual"]  = df["y_true"] - df["y_pred"]
    df["abs_error"] = df["residual"].abs()

    csv_path = os.path.join(OUT_DIR, "error_analysis.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Q6] Saved {csv_path}")

    _plot_error_vs_target(df)
    _plot_residual_hist(df)
    _plot_qq(df)


def _plot_error_vs_target(df: pd.DataFrame):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Q6] matplotlib not available.", file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(df["y_true"], df["abs_error"], alpha=0.6,
                    c=df.get("year", df.index), cmap="plasma")
    if "year" in df.columns:
        plt.colorbar(sc, ax=ax, label="Year")
    ax.set_xlabel("True yield (t/ha)")
    ax.set_ylabel("|Error| (t/ha)")
    ax.set_title("Absolute error vs true yield")
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "error_vs_target.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Q6] Saved {png_path}")


def _plot_residual_hist(df: pd.DataFrame):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["residual"], bins=25, edgecolor="white", color="#1f77b4")
    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel("Residual (t/ha)")
    ax.set_ylabel("Count")
    ax.set_title("Residual distribution")
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "residual_histogram.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Q6] Saved {png_path}")


def _plot_qq(df: pd.DataFrame):
    try:
        import matplotlib.pyplot as plt
        from scipy import stats as sp
    except ImportError:
        print("[Q6] scipy not available – skipping Q-Q plot.", file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(5, 5))
    sp.probplot(df["residual"], dist="norm", plot=ax)
    ax.set_title("Q-Q plot of residuals")
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "residual_qq.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Q6] Saved {png_path}")


if __name__ == "__main__":
    main()
