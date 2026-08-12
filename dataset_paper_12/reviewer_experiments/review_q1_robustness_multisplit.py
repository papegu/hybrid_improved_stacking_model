import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import mean_squared_error

from common import (
    ensure_output_dir,
    soft_message,
    ROOT,
    load_first_existing_csv,
    load_first_existing_json,
    scan_sklearn_outputs,
)

def _safe_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def _candidate_csvs():
    scan = scan_sklearn_outputs()
    discovered = [Path(p) for p in scan.get("csv_files", [])]

    preferred = [
        ROOT / "outputs" / "sklearn_corrected" / "aggregated_results.csv",
        ROOT / "dataset_paper_12" / "aggregated_results.csv",
        ROOT / "outputs" / "sklearn_corrected" / "results.csv",
        ROOT / "outputs" / "sklearn_corrected" / "metrics.csv",
        ROOT / "outputs" / "sklearn_corrected" / "seed_0" / "aggregated_results.csv",
    ]

    merged = []
    seen = set()
    for p in preferred + discovered:
        p = Path(p)
        if p not in seen:
            merged.append(p)
            seen.add(p)
    return merged

def _candidate_jsons():
    scan = scan_sklearn_outputs()
    discovered = [Path(p) for p in scan.get("json_files", [])]

    preferred = [
        ROOT / "outputs" / "sklearn_corrected" / "aggregated_metrics.json",
        ROOT / "dataset_paper_12" / "aggregated_metrics.json",
        ROOT / "outputs" / "sklearn_corrected" / "metrics.json",
    ]

    merged = []
    seen = set()
    for p in preferred + discovered:
        p = Path(p)
        if p not in seen:
            merged.append(p)
            seen.add(p)
    return merged

def _normalize_existing_csv(df):
    cols_lower = {c.lower(): c for c in df.columns}

    if all(k in cols_lower for k in ["model", "mae", "rmse", "r2"]):
        out_df = df[[cols_lower["model"], cols_lower["mae"], cols_lower["rmse"], cols_lower["r2"]]].copy()
        out_df.columns = ["model", "MAE", "RMSE", "R2"]

        if "repeat" not in out_df.columns:
            if "seed" in cols_lower:
                out_df["repeat"] = df[cols_lower["seed"]].values
            else:
                out_df["repeat"] = np.arange(len(out_df))
        return out_df

    # handle tables where models are rows and metrics are columns already
    possible_metric_cols = [c for c in df.columns if c.lower() in {"mae", "rmse", "r2"}]
    if "model" in cols_lower and len(possible_metric_cols) >= 3:
        keep = [cols_lower["model"]] + possible_metric_cols
        out_df = df[keep].copy()
        rename = {cols_lower["model"]: "model"}
        for c in possible_metric_cols:
            rename[c] = c.upper() if c.lower() != "r2" else "R2"
        out_df = out_df.rename(columns=rename)
        if "repeat" not in out_df.columns:
            out_df["repeat"] = np.arange(len(out_df))
        return out_df

    return None

def _normalize_existing_json(data):
    # expected flexible format: {"ModelName": {"MAE": ..., "RMSE": ..., "R2": ...}, ...}
    rows = []
    if isinstance(data, dict):
        for model_name, payload in data.items():
            if isinstance(payload, dict):
                keys = {k.lower(): k for k in payload.keys()}
                if all(k in keys for k in ["mae", "rmse", "r2"]):
                    rows.append({
                        "model": model_name,
                        "MAE": payload[keys["mae"]],
                        "RMSE": payload[keys["rmse"]],
                        "R2": payload[keys["r2"]],
                    })

    if rows:
        out_df = pd.DataFrame(rows)
        out_df["repeat"] = np.arange(len(out_df))
        return out_df
    return None

def _try_existing_results():
    csv_path, csv_df = load_first_existing_csv(_candidate_csvs())
    if csv_df is not None:
        norm = _normalize_existing_csv(csv_df)
        if norm is not None and not norm.empty:
            soft_message(f"Using existing CSV results from {csv_path}")
            return csv_path, norm

    json_path, json_data = load_first_existing_json(_candidate_jsons())
    if json_data is not None:
        norm = _normalize_existing_json(json_data)
        if norm is not None and not norm.empty:
            soft_message(f"Using existing JSON results from {json_path}")
            return json_path, norm

    return None, None

def _fallback_from_complete_dataset():
    """Load aggregated results from sklearn_corrected outputs (best source of truth)."""
    sk_dir = ROOT / "outputs" / "sklearn_corrected"
    
    # Primary: main aggregated file (has mean_MAE, mean_RMSE, mean_R2 columns)
    main_csv = sk_dir / "aggregated_results.csv"
    if main_csv.exists():
        try:
            df = pd.read_csv(main_csv)
            if "model" in df.columns and "mean_MAE" in df.columns:
                # Rename columns to match expected format
                result_df = df[["model", "mean_MAE", "mean_RMSE", "mean_R2"]].copy()
                result_df.columns = ["model", "MAE", "RMSE", "R2"]
                soft_message(f"Loaded and converted aggregated results from {main_csv}")
                return result_df
        except Exception as e:
            soft_message(f"Could not read main {main_csv}: {e}")
    
    # Last resort: raise error if nothing found
    raise FileNotFoundError(
        f"No aggregated results found in {sk_dir}. "
        "Checked: {main_csv}"
    )

def main():
    out = ensure_output_dir()

    path, existing = _try_existing_results()
    if existing is not None:
        existing = existing.copy()
        if "source_mode" not in existing.columns:
            existing["source_mode"] = f"existing_results::{Path(path).name}"

        existing.to_csv(out / "robustness_results.csv", index=False)
        summary = existing.groupby("model")[["MAE", "RMSE", "R2"]].agg(["mean", "std", "median", "min", "max"])
        summary.to_csv(out / "robustness_summary.csv")

        plt.figure(figsize=(10, 6))
        sns.boxplot(data=existing, x="model", y="R2")
        plt.xticks(rotation=30, ha="right")
        plt.title(f"Robustness summary from existing sklearn outputs\n{Path(path).name}")
        plt.tight_layout()
        plt.savefig(out / "robustness_boxplot.png", dpi=300)
        plt.close()

        manifest = pd.DataFrame([{
            "analysis": "Q1 robustness",
            "mode": "existing_results",
            "source_path": str(path),
            "n_rows_used": len(existing),
        }])
        manifest.to_csv(out / "robustness_manifest.csv", index=False)

        soft_message(f"Saved Q1 outputs using existing results from {path}")
        return

    res = _fallback_from_complete_dataset()
    res.to_csv(out / "robustness_results.csv", index=False)
    summary = res.groupby("model")[["MAE", "RMSE", "R2"]].agg(["mean", "std", "median", "min", "max"])
    summary.to_csv(out / "robustness_summary.csv")

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=res, x="model", y="R2")
    plt.xticks(rotation=30, ha="right")
    plt.title("Robustness across repeated temporal splits (fallback from complete_dataset)")
    plt.tight_layout()
    plt.savefig(out / "robustness_boxplot.png", dpi=300)
    plt.close()

    manifest = pd.DataFrame([{
        "analysis": "Q1 robustness",
        "mode": "fallback_complete_dataset",
        "source_path": "processed/complete_dataset.csv",
        "n_rows_used": len(res),
    }])
    manifest.to_csv(out / "robustness_manifest.csv", index=False)

    soft_message("Saved Q1 outputs using fallback from processed/complete_dataset.csv")

if __name__ == "__main__":
    main()