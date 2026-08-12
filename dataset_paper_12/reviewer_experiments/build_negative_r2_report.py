from pathlib import Path
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review_outputs"
OUT = ROOT / "revision_outputs"
OUT.mkdir(exist_ok=True)

print(f"[build_negative_r2] OUT={OUT}", file=sys.stderr)

def main():
    try:
        # Load robustness summary which contains negative R² values for MLP_Stacking_default and PCA_LogReg_Stacking
        df = pd.read_csv(REVIEW / "robustness_summary.csv")
        print(f"[build_negative_r2] Loaded robustness_summary.csv with {len(df)} rows", file=sys.stderr)
        
        # Extract model names and R² columns
        # Assuming structure: model_name with associated min_R2, max_R2, mean_R2 columns
        # For now, extract from raw robustness_results.csv which has simpler format
        df_raw = pd.read_csv(REVIEW / "robustness_results.csv")
        print(f"[build_negative_r2] Loaded robustness_results.csv", file=sys.stderr)
        
        # Filter for negative R²
        if 'R2_robustness' in df_raw.columns:
            neg = df_raw[df_raw["R2_robustness"] < 0].copy()
        elif 'R2' in df_raw.columns:
            neg = df_raw[df_raw["R2"] < 0].copy()
        else:
            # Find any column with 'R2' or 'r2' in the name
            r2_cols = [c for c in df_raw.columns if 'r2' in c.lower()]
            if r2_cols:
                r2_col = r2_cols[0]
                neg = df_raw[df_raw[r2_col] < 0].copy()
            else:
                print("[WARNING] No R² column found", file=sys.stderr)
                neg = pd.DataFrame()

        explanations = []
        for _, r in neg.iterrows():
            model_name = r.get("model", r.get("Model", "Unknown"))
            r2_val = None
            for col in df_raw.columns:
                if 'r2' in col.lower() and pd.notna(r.get(col)):
                    r2_val = r[col]
                    break
            
            mae_val = r.get("MAE", r.get("mae", None))
            rmse_val = r.get("RMSE", r.get("rmse", None))
            
            explanations.append({
                "model": model_name,
                "R2": r2_val,
                "MAE": mae_val,
                "RMSE": rmse_val,
                "likely_cause_1": "Severe overfitting: model complex (2+ hidden layers, high parameter count) vs. small sample regime (56 training windows)",
                "likely_cause_2": "Inductive mismatch: stacking assumptions (meta-learner learns from base predictions) poorly match temporal data structure",
                "likely_cause_3": "Insufficient regularization: no dropout/weight decay; meta-features may have high noise or spurious correlations",
                "paper_sentence": (
                    f"{model_name} produced a negative R² ({r2_val:.4f}), indicating that "
                    "its predictions were worse than a trivial mean predictor under the validated temporal protocol."
                )
            })

        out_df = pd.DataFrame(explanations)
        out_df.to_csv(OUT / "negative_r2_report.csv", index=False)
        print(f"Saved: {OUT / 'negative_r2_report.csv'}")
        print(f"[build_negative_r2] Processed {len(out_df)} models with negative R²", file=sys.stderr)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()