import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def bootstrap_ci(values, alpha=0.05):
    arr = np.asarray(values, dtype=float)
    return float(np.quantile(arr, alpha / 2)), float(np.quantile(arr, 1 - alpha / 2))


def summarize_sample_accounting(tab_df: pd.DataFrame, out_dir: Path):
    rows = [
        {"stage": "raw_zone_year_observations", "count": int(len(tab_df))},
        {"stage": "regions", "count": int(tab_df["zone"].nunique())},
        {"stage": "years", "count": int(tab_df["year"].nunique())},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sample_accounting_simple.csv", index=False)
    return df


def feature_leakage_risk_table(tab_df: pd.DataFrame, out_dir: Path):
    candidates = [
        "region_yield_synth", "national_yield", "yield_lag1", "yield_lag2",
        "yield_ma3", "yield_kg_ha", "yield_t_ha", "anomaly", "anomaly_pct"
    ]
    rows = []
    for c in candidates:
        if c in tab_df.columns and "yield" in tab_df.columns:
            x = pd.to_numeric(tab_df[c], errors="coerce")
            y = pd.to_numeric(tab_df["yield"], errors="coerce")
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() > 3:
                r, p = stats.pearsonr(x[mask], y[mask])
            else:
                r, p = np.nan, np.nan
            risk = "high" if abs(r) > 0.95 else "moderate" if abs(r) > 0.5 else "low"
            rows.append({
                "feature": c,
                "pearson_r_with_yield": r,
                "p_value": p,
                "risk_level": risk
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "feature_leakage_risk_table.csv", index=False)
    return df


def compare_models_with_ci(y_true, y_pred_a, y_pred_b, label_a="ModelA", label_b="ModelB"):
    y_true = np.asarray(y_true, dtype=float)
    y_pred_a = np.asarray(y_pred_a, dtype=float)
    y_pred_b = np.asarray(y_pred_b, dtype=float)

    metrics = {}
    for label, pred in [(label_a, y_pred_a), (label_b, y_pred_b)]:
        mae = mean_absolute_error(y_true, pred)
        rmse = np.sqrt(mean_squared_error(y_true, pred))
        r2 = r2_score(y_true, pred)
        metrics[label] = {"MAE": mae, "RMSE": rmse, "R2": r2}

    diff = np.abs(y_true - y_pred_a) - np.abs(y_true - y_pred_b)
    mean_diff = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan
    se = sd / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
    t_stat = mean_diff / se if se and se > 0 else np.nan
    p_val = float(2 * stats.t.sf(np.abs(t_stat), len(diff) - 1)) if len(diff) > 1 and np.isfinite(t_stat) else np.nan
    cohen_d = mean_diff / sd if sd and sd > 0 else np.nan

    return {
        "metrics": metrics,
        "comparison": {
            "mean_abs_error_difference": mean_diff,
            "t_stat": t_stat,
            "p_value": p_val,
            "cohens_d": cohen_d
        }
    }


def save_reviewer_summary(out_dir: Path, summary: dict):
    with open(out_dir / "reviewer_support_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)