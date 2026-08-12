from pathlib import Path
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision_outputs"
OUT.mkdir(exist_ok=True)

print(f"[build_hyperparams] OUT={OUT}", file=sys.stderr)

def main():
    try:
        rows = [
            {"model": "XGBoost_default", "hyperparameters": "FILL_ME", "source": "validated benchmark config"},
            {"model": "XGBoost_tuned", "hyperparameters": "FILL_ME", "source": "tuned search result"},
            {"model": "GradientBoosting", "hyperparameters": "FILL_ME", "source": "validated benchmark config"},
            {"model": "RandomForest", "hyperparameters": "FILL_ME", "source": "validated benchmark config"},
            {"model": "LinearRegression", "hyperparameters": "No tuned hyperparameters", "source": "sklearn"},
            {"model": "Ridge", "hyperparameters": "FILL_ME", "source": "validated benchmark config"},
            {"model": "PCA_LogReg_Stacking", "hyperparameters": "FILL_ME", "source": "stacking config"},
            {"model": "MLP_Stacking_default", "hyperparameters": "FILL_ME", "source": "stacking config"},
            {"model": "MLP_Stacking_Tuned", "hyperparameters": "FILL_ME", "source": "tuned search result"},
        ]
        pd.DataFrame(rows).to_csv(OUT / "hyperparameters_table.csv", index=False)
        print(f"Saved: {OUT / 'hyperparameters_table.csv'}")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

if __name__ == "__main__":
    main()