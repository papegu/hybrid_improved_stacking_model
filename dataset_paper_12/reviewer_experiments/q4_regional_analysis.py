"""
Q4 – Regional heterogeneity analysis
======================================
Computes per-region predictive performance to detect whether a good global
average masks strong spatial heterogeneity across Senegal's 14 departments.

REAL-DATA ADAPTER
-----------------
Set REAL_PREDICTIONS_CSV to a CSV containing at least the columns:
  region, y_true, y_pred
(column names configurable via REGION_COL / Y_TRUE_COL / Y_PRED_COL).

Outputs (written to ``dataset_paper_12/review_outputs/``):
  - regional_performance.csv     per-region R², MAE, RMSE, n_samples
  - regional_r2_barplot.png      sorted bar chart of per-region R²
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "dataset_paper_12", "review_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Real-data adapter – point at a CSV with region / y_true / y_pred columns
# ---------------------------------------------------------------------------
REAL_PREDICTIONS_CSV = None  # e.g. "outputs/predictions_xgboost.csv"
REGION_COL = "region"
Y_TRUE_COL = "y_true"
Y_PRED_COL = "y_pred"

REGIONS = [
    "Dakar", "Diourbel", "Fatick", "Kaffrine", "Kaolack", "Kedougou",
    "Kolda", "Louga", "Matam", "Saint-Louis", "Sedhiou", "Tambacounda",
    "Thies", "Ziguinchor",
]

RNG_SEED = 42


def compute_regional_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute R², MAE, RMSE per region from prediction dataframe."""
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    rows = []
    for region, grp in df.groupby(REGION_COL):
        if len(grp) < 2:
            continue
        yt, yp = grp[Y_TRUE_COL].values, grp[Y_PRED_COL].values
        rows.append({
            "region": region,
            "n": len(grp),
            "R2":   float(r2_score(yt, yp)),
            "MAE":  float(mean_absolute_error(yt, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        })
    return pd.DataFrame(rows).sort_values("R2", ascending=False)


def simulate_regional_data(rng: np.random.Generator) -> pd.DataFrame:
    """Generate synthetic per-region predictions.
    *** Replace with real prediction CSV when available. ***
    """
    rows = []
    for region in REGIONS:
        n = rng.integers(8, 25)
        y_true = rng.normal(1.5, 0.45, n)
        noise  = rng.normal(0, 0.20 + rng.uniform(0, 0.15), n)
        y_pred = y_true + noise
        for yt, yp in zip(y_true, y_pred):
            rows.append({REGION_COL: region, Y_TRUE_COL: yt, Y_PRED_COL: yp})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(RNG_SEED)

    if REAL_PREDICTIONS_CSV:
        if os.path.exists(REAL_PREDICTIONS_CSV):
            print(f"[Q4] Loading predictions from {REAL_PREDICTIONS_CSV}")
            df_pred = pd.read_csv(REAL_PREDICTIONS_CSV)
        else:
            print(
                f"[Q4] WARNING: {REAL_PREDICTIONS_CSV} not found – using simulated data.",
                file=sys.stderr,
            )
            df_pred = simulate_regional_data(rng)
    else:
        print("[Q4] No real predictions CSV set – using simulated data.")
        df_pred = simulate_regional_data(rng)

    try:
        df_metrics = compute_regional_metrics(df_pred)
    except ImportError:
        print(
            "[Q4] scikit-learn not available – computing metrics manually.",
            file=sys.stderr,
        )
        df_metrics = _manual_metrics(df_pred)

    csv_path = os.path.join(OUT_DIR, "regional_performance.csv")
    df_metrics.to_csv(csv_path, index=False)
    print(f"[Q4] Saved {csv_path}")

    _plot(df_metrics)


def _manual_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, grp in df.groupby(REGION_COL):
        yt = grp[Y_TRUE_COL].values
        yp = grp[Y_PRED_COL].values
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - yt.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        rows.append({
            "region": region, "n": len(grp),
            "R2": r2,
            "MAE":  float(np.mean(np.abs(yt - yp))),
            "RMSE": float(np.sqrt(np.mean((yt - yp) ** 2))),
        })
    return pd.DataFrame(rows).sort_values("R2", ascending=False)


def _plot(df: pd.DataFrame):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Q4] matplotlib not available – skipping plot.", file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d62728" if v < 0.5 else "#2ca02c" for v in df["R2"]]
    ax.bar(df["region"], df["R2"], color=colors)
    ax.axhline(df["R2"].mean(), linestyle="--", color="navy", label=f"Mean R²={df['R2'].mean():.3f}")
    ax.set_xticks(range(len(df["region"])))
    ax.set_xticklabels(df["region"], rotation=45, ha="right")
    ax.set_ylabel("R²")
    ax.set_title("Regional model performance heterogeneity")
    ax.legend()
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "regional_r2_barplot.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Q4] Saved {png_path}")


if __name__ == "__main__":
    main()
