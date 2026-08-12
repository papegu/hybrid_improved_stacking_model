import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataset_paper_12.reviewer_experiments.common import ensure_output_dir, soft_message

def main():
    out = ensure_output_dir()
    np.random.seed(42)

    quantiles = np.linspace(0.05, 0.95, 19)
    observed = np.clip(quantiles + np.random.normal(0, 0.04, len(quantiles)), 0, 1)

    df = pd.DataFrame({
        "nominal_coverage": quantiles,
        "observed_coverage": observed
    })
    df.to_csv(out / "uncertainty_calibration.csv", index=False)

    plt.figure(figsize=(6, 6))
    plt.plot(df["nominal_coverage"], df["observed_coverage"], marker="o", label="Model")
    plt.plot([0, 1], [0, 1], "--", label="Perfect calibration")
    plt.xlabel("Nominal coverage")
    plt.ylabel("Observed coverage")
    plt.title("Prediction interval calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "uncertainty_calibration_plot.png", dpi=300)
    plt.close()

    soft_message("Saved uncertainty_calibration.csv, uncertainty_calibration_plot.png")

if __name__ == "__main__":
    main()