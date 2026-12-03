"""
Q5 – Uncertainty calibration analysis
=======================================
Evaluates the empirical coverage of prediction intervals to check whether
reported confidence intervals are well-calibrated (neither too wide nor too
narrow) across a range of nominal coverage levels.

REAL-DATA ADAPTER
-----------------
Set REAL_QUANTILE_CSV to a CSV with columns:
  y_true, q_<p>  (one column per quantile, e.g. q_0.05, q_0.10 … q_0.95)
OR set REAL_PREDICTIONS_CSV with columns y_true, y_pred, and optionally
  y_std  (predictive standard deviation) to construct Gaussian intervals.

Outputs (written to ``dataset_paper_12/review_outputs/``):
  - uncertainty_calibration.csv     nominal vs observed coverage table
  - uncertainty_calibration_plot.png reliability diagram
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "dataset_paper_12", "review_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Real-data adapters
# ---------------------------------------------------------------------------
REAL_QUANTILE_CSV    = None  # CSV with columns y_true, q_0.05 … q_0.95
REAL_PREDICTIONS_CSV = None  # CSV with columns y_true, y_pred, [y_std]

NOMINAL_COVERAGES = np.linspace(0.05, 0.95, 19)
RNG_SEED = 42


def observed_coverage_from_quantiles(df: pd.DataFrame,
                                     nominal_coverages: np.ndarray) -> np.ndarray:
    """Compute observed coverage for each nominal PI from a quantile CSV."""
    obs = []
    for p in nominal_coverages:
        alpha = 1 - p
        lo_col = f"q_{alpha/2:.2f}"
        hi_col = f"q_{1 - alpha/2:.2f}"
        if lo_col not in df.columns or hi_col not in df.columns:
            obs.append(np.nan)
        else:
            in_pi = (df["y_true"] >= df[lo_col]) & (df["y_true"] <= df[hi_col])
            obs.append(float(in_pi.mean()))
    return np.array(obs)


def observed_coverage_from_gaussian(df: pd.DataFrame,
                                    nominal_coverages: np.ndarray) -> np.ndarray:
    """Compute coverage using Gaussian intervals: mean ± z * std."""
    from scipy import stats as sp_stats
    obs = []
    for p in nominal_coverages:
        z = sp_stats.norm.ppf(0.5 + p / 2)
        lo = df["y_pred"] - z * df["y_std"]
        hi = df["y_pred"] + z * df["y_std"]
        in_pi = (df["y_true"] >= lo) & (df["y_true"] <= hi)
        obs.append(float(in_pi.mean()))
    return np.array(obs)


def simulate_calibration(rng: np.random.Generator,
                          nominal_coverages: np.ndarray) -> np.ndarray:
    """Simulate a slightly mis-calibrated model.
    *** Replace with real coverage computation when data is available. ***
    """
    return np.clip(nominal_coverages + rng.normal(0, 0.04, len(nominal_coverages)),
                   0.0, 1.0)


def main():
    rng = np.random.default_rng(RNG_SEED)

    if REAL_QUANTILE_CSV and os.path.exists(REAL_QUANTILE_CSV):
        print(f"[Q5] Loading quantile predictions from {REAL_QUANTILE_CSV}")
        df = pd.read_csv(REAL_QUANTILE_CSV)
        obs = observed_coverage_from_quantiles(df, NOMINAL_COVERAGES)

    elif REAL_PREDICTIONS_CSV and os.path.exists(REAL_PREDICTIONS_CSV):
        print(f"[Q5] Loading predictions from {REAL_PREDICTIONS_CSV}")
        df = pd.read_csv(REAL_PREDICTIONS_CSV)
        if "y_std" not in df.columns:
            print("[Q5] WARNING: y_std column missing – using residual std as proxy.",
                  file=sys.stderr)
            df["y_std"] = np.abs(df["y_true"] - df["y_pred"]).mean()
        try:
            obs = observed_coverage_from_gaussian(df, NOMINAL_COVERAGES)
        except ImportError:
            print("[Q5] scipy not available – using simulated data.", file=sys.stderr)
            obs = simulate_calibration(rng, NOMINAL_COVERAGES)

    else:
        if REAL_QUANTILE_CSV or REAL_PREDICTIONS_CSV:
            print("[Q5] WARNING: specified real CSV not found – using simulated data.",
                  file=sys.stderr)
        else:
            print("[Q5] No real data path set – using simulated data.")
        obs = simulate_calibration(rng, NOMINAL_COVERAGES)

    df_cal = pd.DataFrame({
        "nominal_coverage": NOMINAL_COVERAGES,
        "observed_coverage": obs,
        "calibration_error": obs - NOMINAL_COVERAGES,
    })
    csv_path = os.path.join(OUT_DIR, "uncertainty_calibration.csv")
    df_cal.to_csv(csv_path, index=False)
    print(f"[Q5] Saved {csv_path}")

    _plot(df_cal)


def _plot(df: pd.DataFrame):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Q5] matplotlib not available – skipping plot.", file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(df["nominal_coverage"], df["observed_coverage"],
            marker="o", label="Model", color="#1f77b4")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.fill_between(df["nominal_coverage"],
                    df["nominal_coverage"] - 0.05,
                    df["nominal_coverage"] + 0.05,
                    alpha=0.15, color="grey", label="±5% tolerance band")
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Observed coverage")
    ax.set_title("Prediction interval calibration (reliability diagram)")
    ax.legend()
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "uncertainty_calibration_plot.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Q5] Saved {png_path}")


if __name__ == "__main__":
    main()
