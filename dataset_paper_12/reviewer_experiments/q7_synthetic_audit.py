"""
Q7 – Synthetic-vs-real audit for the calibrated synthetic validation
=====================================================================
Compares the distributional properties of the calibrated synthetic
(India-based) validation set to the real Senegal dataset.  Checks:
  - marginal yield distribution (KDE)
  - mean, std, skewness, kurtosis
  - Kolmogorov-Smirnov test p-value
  - covariate distributions (rainfall, temperature) if available

REAL-DATA ADAPTER
-----------------
Set REAL_SENEGAL_CSV and REAL_SYNTHETIC_CSV to the corresponding CSVs.
Both must have a column matching YIELD_COL.  Optional covariate columns
listed in COVARIATE_COLS will be compared if present in both CSVs.

Outputs (written to ``dataset_paper_12/review_outputs/``):
  - synthetic_audit.csv                    merged sample-level table
  - synthetic_audit_statistics.csv         distributional comparison table
  - synthetic_vs_real_distribution.png     overlapping KDE plot
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "dataset_paper_12", "review_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

REAL_SENEGAL_CSV   = None   # e.g. "outputs/senegal_features.csv"
REAL_SYNTHETIC_CSV = None   # e.g. "outputs/india_calibrated_synthetic.csv"
YIELD_COL          = "yield_ton_ha"
COVARIATE_COLS     = ["rainfall_mm", "temperature_mean_c", "ndvi_mean"]

RNG_SEED = 42
N_REAL = 300
N_SYN  = 300


def simulate_datasets(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate real and synthetic datasets for illustration.
    *** Replace with real CSV loading when available. ***
    """
    real = pd.DataFrame({
        YIELD_COL:          rng.normal(1.4, 0.45, N_REAL),
        "rainfall_mm":      rng.normal(620, 115, N_REAL),
        "temperature_mean_c": rng.normal(28.5, 1.8, N_REAL),
    })
    syn = pd.DataFrame({
        YIELD_COL:          rng.normal(1.45, 0.50, N_SYN),
        "rainfall_mm":      rng.normal(610, 130, N_SYN),
        "temperature_mean_c": rng.normal(29.0, 2.0, N_SYN),
    })
    return real, syn


def distribution_stats(arr: np.ndarray) -> dict:
    from scipy import stats as sp
    return {
        "mean":     float(np.mean(arr)),
        "std":      float(np.std(arr, ddof=1)),
        "median":   float(np.median(arr)),
        "skewness": float(sp.skew(arr)),
        "kurtosis": float(sp.kurtosis(arr)),
        "min":      float(np.min(arr)),
        "max":      float(np.max(arr)),
    }


def main():
    rng = np.random.default_rng(RNG_SEED)

    # Load or simulate datasets
    if REAL_SENEGAL_CSV and REAL_SYNTHETIC_CSV:
        missing = [p for p in (REAL_SENEGAL_CSV, REAL_SYNTHETIC_CSV)
                   if not os.path.exists(p)]
        if missing:
            print(f"[Q7] WARNING: missing files {missing} – using simulated data.",
                  file=sys.stderr)
            df_real, df_syn = simulate_datasets(rng)
        else:
            print(f"[Q7] Loading real datasets.")
            df_real = pd.read_csv(REAL_SENEGAL_CSV)
            df_syn  = pd.read_csv(REAL_SYNTHETIC_CSV)
    else:
        print("[Q7] No real CSV paths set – using simulated data.")
        df_real, df_syn = simulate_datasets(rng)

    # Merged sample table
    df_merged = pd.concat([
        df_real.assign(source="real_senegal").reset_index(drop=True),
        df_syn.assign(source="synthetic_india_calibrated").reset_index(drop=True),
    ], ignore_index=True)
    csv_path = os.path.join(OUT_DIR, "synthetic_audit.csv")
    df_merged.to_csv(csv_path, index=False)
    print(f"[Q7] Saved {csv_path}")

    # Statistical comparison
    try:
        from scipy import stats as sp
        ks_stat, ks_p = sp.ks_2samp(df_real[YIELD_COL].dropna(),
                                     df_syn[YIELD_COL].dropna())
    except ImportError:
        ks_stat, ks_p = float("nan"), float("nan")
        print("[Q7] scipy not available – KS test skipped.", file=sys.stderr)

    cols_to_compare = [YIELD_COL] + [c for c in COVARIATE_COLS
                                      if c in df_real.columns and c in df_syn.columns]
    stat_rows = []
    for col in cols_to_compare:
        r_stats = distribution_stats(df_real[col].dropna().values)
        s_stats = distribution_stats(df_syn[col].dropna().values)
        stat_rows.append({"variable": col, "source": "real_senegal",   **r_stats})
        stat_rows.append({"variable": col, "source": "synthetic_india", **s_stats})

    df_stats = pd.DataFrame(stat_rows)
    if YIELD_COL in cols_to_compare:
        df_stats.loc[df_stats["variable"] == YIELD_COL, "ks_stat"] = ks_stat
        df_stats.loc[df_stats["variable"] == YIELD_COL, "ks_pvalue"] = ks_p

    stats_path = os.path.join(OUT_DIR, "synthetic_audit_statistics.csv")
    df_stats.to_csv(stats_path, index=False)
    print(f"[Q7] Saved {stats_path}")

    _plot(df_merged)


def _plot(df: pd.DataFrame):
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("[Q7] matplotlib/seaborn not available – skipping plot.", file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.kdeplot(data=df, x=YIELD_COL, hue="source",
                fill=True, common_norm=False, alpha=0.4, ax=ax)
    ax.set_xlabel("Yield (t/ha)")
    ax.set_title("Distribution audit: real Senegal vs calibrated synthetic yields")
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "synthetic_vs_real_distribution.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Q7] Saved {png_path}")


if __name__ == "__main__":
    main()
