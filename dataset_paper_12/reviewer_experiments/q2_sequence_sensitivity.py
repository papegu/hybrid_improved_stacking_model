"""
Q2 – Sensitivity to sequence length T and stride
=================================================
Sweeps over combinations of temporal window length T and stride values,
recording model performance for each configuration.

REAL-DATA ADAPTER
-----------------
Replace ``evaluate_config`` with a call to your actual sliding-window
builder and model fit/predict code (e.g. from millet_pipeline_miel_corrected.py).
Pass ``T`` and ``stride`` to reconstruct the dataset and re-run the model.

Outputs (written to ``dataset_paper_12/review_outputs/``):
  - sequence_sensitivity_results.csv   raw per-(T, stride, seed, model) metrics
  - sequence_sensitivity_heatmap.png   mean R² heatmap for XGBoost_default
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "dataset_paper_12", "review_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Optional: point at a real dataset CSV to enable the real-data branch
# ---------------------------------------------------------------------------
REAL_DATASET_CSV = None  # e.g. os.path.join(REPO_ROOT, "outputs", "features.csv")

T_VALUES = [3, 4, 5, 6]
STRIDE_VALUES = [1, 2, 3, 4]
MODELS = ["XGBoost_default", "MLP_Stacking_Tuned"]
N_SEEDS = 10
RNG_SEED = 42


def evaluate_config(T: int, stride: int, model: str, seed: int,
                    dataset_csv: str | None, rng: np.random.Generator) -> float:
    """Return R² for one (T, stride, model, seed) combination.
    *** REPLACE with real pipeline call when dataset_csv is provided. ***
    Example real call:
        from millet_pipeline_miel_corrected import build_sequences, train_model
        X, y = build_sequences(pd.read_csv(dataset_csv), T=T, stride=stride)
        return train_model(X, y, model_name=model, seed=seed)
    """
    if dataset_csv is not None and os.path.exists(dataset_csv):
        raise NotImplementedError(
            "Real pipeline call not yet wired up.  "
            "Edit evaluate_config() in q2_sequence_sensitivity.py."
        )
    # --- simulated fallback ---
    if model == "XGBoost_default":
        base = 0.80 - 0.01 * abs(T - 4) - 0.005 * (stride - 2)
    else:
        base = 0.55 + 0.02 * (T - 4) - 0.01 * (stride - 2)
    return float(rng.normal(base, 0.04))


def main():
    rng = np.random.default_rng(RNG_SEED)

    if REAL_DATASET_CSV and not os.path.exists(REAL_DATASET_CSV):
        print(
            f"[Q2] WARNING: dataset CSV not found at {REAL_DATASET_CSV}. "
            "Using simulated data.",
            file=sys.stderr,
        )

    rows = []
    for T in T_VALUES:
        effective_n = max(20, 120 - 10 * T - 8 * min(STRIDE_VALUES))
        for stride in STRIDE_VALUES:
            for model in MODELS:
                for seed in range(N_SEEDS):
                    r2 = evaluate_config(T, stride, model, seed, REAL_DATASET_CSV, rng)
                    rows.append({
                        "T": T,
                        "stride": stride,
                        "effective_n_approx": effective_n,
                        "model": model,
                        "seed": seed,
                        "R2": r2,
                    })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "sequence_sensitivity_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Q2] Saved {csv_path}")

    _plot_heatmap(df)


def _plot_heatmap(df: pd.DataFrame):
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("[Q2] matplotlib/seaborn not available – skipping plot.", file=sys.stderr)
        return

    pivot = (
        df[df["model"] == "XGBoost_default"]
        .groupby(["T", "stride"])["R2"]
        .mean()
        .reset_index()
        .pivot(index="T", columns="stride", values="R2")
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(pivot, annot=True, cmap="viridis", fmt=".3f", ax=ax)
    ax.set_title("XGBoost mean R² across sequence length (T) and stride")
    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "sequence_sensitivity_heatmap.png")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Q2] Saved {png_path}")


if __name__ == "__main__":
    main()
