from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import sys

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review_outputs"
OUT = ROOT / "revision_outputs"
OUT.mkdir(exist_ok=True)

print(f"[build_performance_vs_T] ROOT={ROOT}", file=sys.stderr)
print(f"[build_performance_vs_T] REVIEW={REVIEW}", file=sys.stderr)
print(f"[build_performance_vs_T] OUT={OUT}", file=sys.stderr)

def main():
    try:
        df = pd.read_csv(REVIEW / "sequence_sensitivity_summary.csv")
        print(f"[build_performance_vs_T] Loaded CSV with {len(df)} rows", file=sys.stderr)

        # Rename proxy columns to avoid ambiguity in paper
        df = df.rename(columns={
            "XGBoost_proxy_R2": "Windowed_XGBoost_R2",
            "MLP_Stacking_proxy_R2": "Windowed_MLP_Stacking_R2",
            "LinearWindow_R2": "Windowed_Linear_R2"
        })

        df.to_csv(OUT / "performance_vs_T.csv", index=False)

        agg = df.groupby("T", as_index=False)[
            ["Windowed_XGBoost_R2", "Windowed_MLP_Stacking_R2", "Windowed_Linear_R2"]
        ].mean()

        plt.figure(figsize=(8, 5))
        plt.plot(agg["T"], agg["Windowed_XGBoost_R2"], marker="o", label="Windowed XGBoost")
        plt.plot(agg["T"], agg["Windowed_MLP_Stacking_R2"], marker="s", label="Windowed MLP Stacking")
        plt.plot(agg["T"], agg["Windowed_Linear_R2"], marker="^", label="Windowed Linear")
        plt.xlabel("Sequence length T")
        plt.ylabel("Mean R²")
        plt.title("Sequence-length sensitivity (windowed task)")
        plt.ylim(0.95, 1.001)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "performance_vs_T.png", dpi=300)
        plt.close()

        print(f"Saved: {OUT / 'performance_vs_T.csv'}")
        print(f"Saved: {OUT / 'performance_vs_T.png'}")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

if __name__ == "__main__":
    main()