from pathlib import Path
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review_outputs"
OUT = ROOT / "revision_outputs"
OUT.mkdir(exist_ok=True, parents=True)

print(f"[master_metrics] ROOT={ROOT}", file=sys.stderr)
print(f"[master_metrics] REVIEW={REVIEW}", file=sys.stderr)
print(f"[master_metrics] OUT={OUT}", file=sys.stderr)

def load_csv(name):
    path = REVIEW / name
    print(f"[master_metrics] Loading {path}...", file=sys.stderr)
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)

def main():
    rows = []

    # Main benchmark / simple baselines
    simple = load_csv("simple_baselines.csv")
    for _, r in simple.iterrows():
        rows.append({
            "section": "validated_benchmark",
            "table_id": "mainmodels",
            "model": r["model"],
            "metric_MAE": r.get("MAE", None),
            "metric_RMSE": r.get("RMSE", None),
            "metric_R2": r.get("R2", None),
            "source_file": "simple_baselines.csv",
            "note": "Primary validated benchmark"
        })

    # Leakage ablation
    leak = load_csv("leakage_ablation_results.csv")
    for _, r in leak.iterrows():
        rows.append({
            "section": "leakage_ablation",
            "table_id": "ablation",
            "model": r.get("ablation", "N/A"),
            "metric_MAE": r.get("MAE", None),
            "metric_RMSE": r.get("RMSE", None),
            "metric_R2": r.get("R2", None),
            "source_file": "leakage_ablation_results.csv",
            "note": f"n_features={r.get('n_features', 'N/A')}; removed={r.get('removed_features', 'N/A')}"
        })

    # Regional performance
    regional = load_csv("regional_performance.csv")
    for _, r in regional.iterrows():
        rows.append({
            "section": "regional_performance",
            "table_id": "regional",
            "model": r.get("region", "N/A"),
            "metric_MAE": r.get("MAE_proxy", None),
            "metric_RMSE": r.get("RMSE_proxy", None),
            "metric_R2": r.get("R2_proxy", None),
            "source_file": "regional_performance.csv",
            "note": f"n_obs={r.get('n_obs', 'N/A')}; target_mean={r.get('target_mean', 'N/A')}"
        })

    master = pd.DataFrame(rows)
    master.to_csv(OUT / "master_metrics.csv", index=False)

    # Handy consistency extract for manuscript tables
    master[["section", "table_id", "model", "metric_MAE", "metric_RMSE", "metric_R2", "source_file"]].to_csv(
        OUT / "manuscript_numbers_check.csv", index=False
    )

    print(f"Saved: {OUT / 'master_metrics.csv'}")
    print(f"Saved: {OUT / 'manuscript_numbers_check.csv'}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)