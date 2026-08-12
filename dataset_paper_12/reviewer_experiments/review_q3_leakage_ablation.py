import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from dataset_paper_12.reviewer_experiments.common import (
    ensure_output_dir, soft_message, load_real_senegal, infer_columns
)

def _safe_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def find_leakage_candidates(df, target_col):
    cols = df.columns.tolist()
    found = []

    exact_patterns = [
        "yield_kg_ha",
        "yield_t_ha",
        "anomaly",
        "anomaly_pct",
        "yield",
        "target",
    ]

    for c in cols:
        cl = c.lower()
        if c == target_col:
            continue
        if any(p in cl for p in exact_patterns):
            found.append(c)

    found = [c for c in found if pd.api.types.is_numeric_dtype(df[c])]
    found = sorted(list(dict.fromkeys(found)))
    return found

def evaluate_split(train_df, test_df, target_col, feature_cols):
    y_train = train_df[target_col].values
    y_test = test_df[target_col].values

    if len(feature_cols) == 0:
        pred = np.full(len(test_df), y_train.mean())
    else:
        X_train = train_df[feature_cols].copy().fillna(train_df[feature_cols].median(numeric_only=True))
        X_test = test_df[feature_cols].copy().fillna(train_df[feature_cols].median(numeric_only=True))
        model = LinearRegression().fit(X_train, y_train)
        pred = model.predict(X_test)

    return {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": _safe_rmse(y_test, pred),
        "R2": r2_score(y_test, pred),
    }

def main():
    out = ensure_output_dir()
    df = load_real_senegal()

    if df is None:
        raise FileNotFoundError("processed/complete_dataset.csv is required for Q3.")

    meta = infer_columns(df)
    year_col = meta["year"]
    target_col = meta["target"]

    if year_col is None or target_col is None:
        raise ValueError(f"Could not infer required columns. Inferred: {meta}")

    df = df.dropna(subset=[year_col, target_col]).copy()
    df = df.sort_values(year_col)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_features = [c for c in numeric_cols if c != target_col]

    leakage_cols = find_leakage_candidates(df, target_col)
    leakage_cols = [c for c in leakage_cols if c in all_features]

    if not leakage_cols:
        corr = df[numeric_cols].corr(numeric_only=True)[target_col].abs().sort_values(ascending=False)
        leakage_cols = [c for c in corr.index if c != target_col][:5]

    years = sorted(df[year_col].unique())
    split_year = years[int(0.7 * len(years))]
    train_df = df[df[year_col] <= split_year].copy()
    test_df = df[df[year_col] > split_year].copy()

    if len(test_df) < 5:
        split_year = years[-3]
        train_df = df[df[year_col] < split_year].copy()
        test_df = df[df[year_col] >= split_year].copy()

    scenarios = {"All_features": all_features}
    for col in leakage_cols:
        scenarios[f"Remove_{col}"] = [c for c in all_features if c != col]
    scenarios["Remove_all_leaky_features"] = [c for c in all_features if c not in leakage_cols]

    rows = []
    for scenario, feats in scenarios.items():
        metrics = evaluate_split(train_df, test_df, target_col, feats)
        rows.append({
            "ablation": scenario,
            "n_features": len(feats),
            "removed_features": ",".join(sorted(set(all_features) - set(feats))),
            **metrics
        })

    res = pd.DataFrame(rows).sort_values("R2", ascending=False)
    res.to_csv(out / "leakage_ablation_results.csv", index=False)

    summary = pd.DataFrame({
        "candidate_leaky_features": leakage_cols
    })
    summary.to_csv(out / "leakage_ablation_summary.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.bar(res["ablation"], res["R2"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("R²")
    plt.title("Leakage-feature ablation")
    plt.tight_layout()
    plt.savefig(out / "leakage_ablation_plot.png", dpi=300)
    plt.close()

    soft_message("Saved leakage_ablation_results.csv, leakage_ablation_summary.csv, leakage_ablation_plot.png")
    soft_message(f"Detected leakage candidates: {leakage_cols}")

if __name__ == "__main__":
    main()