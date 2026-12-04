#!/usr/bin/env python3
"""Audit target-derived inputs and run small, explicitly diagnostic causal-feature tests."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs_revision"
DATA = ROOT / "processed" / "complete_dataset.csv"
SEED = 42

TARGET_COLUMNS = {
    "yield_kg_ha", "yield_t_ha", "anomaly", "anomaly_pct", "yield_ma3",
    "good_year_indicator", "drought_indicator",
}
POSSIBLE_MERGED_LEAKS = {"national_yield", "region_yield_synth"}


def build_causal_panel(frame: pd.DataFrame) -> pd.DataFrame:
    """Create target-history predictors using values no later than year t-1."""
    pieces = []
    for _, group in frame.sort_values(["region", "year"]).groupby("region", sort=False):
        group = group.copy()
        yield_kg = pd.to_numeric(group["yield_kg_ha"], errors="raise")
        previous = yield_kg.shift(1)
        baseline = previous.expanding(min_periods=1).mean()
        group["yield_lag1"] = previous
        group["yield_lag2"] = yield_kg.shift(2)
        group["baseline_yield"] = baseline
        group["anomaly"] = previous - baseline
        group["anomaly_pct"] = 100.0 * group["anomaly"] / baseline.replace(0, np.nan)
        group["yield_ma3"] = previous.rolling(3, min_periods=1).mean()
        for column in ("good_year_indicator", "drought_indicator"):
            if column in group.columns:
                group[column] = pd.to_numeric(group[column], errors="coerce").shift(1)
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True)


def correlation(left: pd.Series, right: pd.Series) -> float | None:
    values = pd.concat([left, right], axis=1).dropna()
    if len(values) < 2 or values.iloc[:, 0].nunique() < 2:
        return None
    result = values.iloc[:, 0].corr(values.iloc[:, 1])
    return None if pd.isna(result) else float(result)


def rank_correlation(left: pd.Series, right: pd.Series) -> float | None:
    values = pd.concat([left, right], axis=1).dropna()
    if len(values) < 2 or values.iloc[:, 0].nunique() < 2:
        return None
    result = spearmanr(values.iloc[:, 0], values.iloc[:, 1]).statistic
    return None if pd.isna(result) else float(result)


def metric_row(name: str, actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "analysis": name,
        "n_validation": int(len(actual)),
        "MAE_kg_ha": float(mean_absolute_error(actual, predicted)),
        "RMSE_kg_ha": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)
    if not {"region", "year", "yield_kg_ha"}.issubset(frame.columns):
        raise ValueError("Expected region, year and yield_kg_ha columns.")
    frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)
    frame["yield_kg_ha"] = pd.to_numeric(frame["yield_kg_ha"], errors="raise")
    frame = frame.sort_values(["region", "year"]).reset_index(drop=True)
    target = frame["yield_kg_ha"]

    audit_rows = []
    for column in frame.select_dtypes(include=np.number).columns:
        if column == "yield_kg_ha":
            status, formula, info_year = "LEAK", "Current-year target; excluded from predictors", "t"
        elif column == "year":
            status, formula, info_year = "SAFE", "Year identifier used for temporal splitting, not as a predictor", "t"
        elif column in TARGET_COLUMNS:
            status, formula, info_year = "LEAK", "Current-year target-derived field; formula not fully verified", "t / unknown"
        elif column in POSSIBLE_MERGED_LEAKS:
            status, formula, info_year = "CHECK", "Merged synthetic/current-year yield lineage not verified", "unknown"
        elif column in {"yield_lag1", "yield_lag2"}:
            lag = 1 if column.endswith("1") else 2
            expected = frame.groupby("region")["yield_kg_ha"].shift(lag)
            observed = pd.to_numeric(frame[column], errors="coerce")
            valid = expected.notna()
            matches = np.isclose(
                observed.loc[valid].to_numpy(),
                expected.loc[valid].to_numpy(),
                rtol=1e-4,
                atol=1e-2,
            ).all()
            status = "SAFE" if matches else "CHECK"
            zero_filled = int((~valid & observed.eq(0)).sum())
            formula = (
                f"Compared with within-region yield shift({lag}); "
                f"match on available history={matches}; zero-filled initial rows={zero_filled}"
            )
            info_year = f"t-{lag}"
        elif column == "baseline_yield":
            status, formula, info_year = "CHECK", "Compared with expanding mean through t-1 in outputs; stored formula not proven", "unknown"
        else:
            status, formula, info_year = "CHECK", "Source formula/timing not documented; check before operational use", "t or unknown"
        audit_rows.append({
            "feature": column,
            "formula_or_check": formula,
            "latest_information_year": info_year,
            "pearson_r_with_current_yield": correlation(frame[column], target),
            "spearman_r_with_current_yield": rank_correlation(frame[column], target),
            "status": status,
        })

    regional_files = sorted((ROOT / "synthetic" / "by_region").glob("*.csv"))
    simulation_tree = ast.parse(
        (ROOT / "simulation_corrected_sklearn.py").read_text(encoding="utf-8")
    )
    excluded_features = set()
    for node in simulation_tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target_node, ast.Name)
            and target_node.id == "EXCLUDED_TARGET_DERIVED_FEATURES"
            for target_node in node.targets
        ):
            excluded_features = set(ast.literal_eval(node.value))
            break
    builder_excludes_regional_copy = "region_yield_synth" in excluded_features
    regional_copy_test = {
        "files_found": len(regional_files),
        "rows_matched": 0,
        "rows_total": 0,
        "exact_target_copies": 0,
        "correlation_with_target": None,
        "excluded_by_corrected_sequence_builder": builder_excludes_regional_copy,
    }
    if regional_files:
        regional_parts = []
        for path in regional_files:
            regional = pd.read_csv(path)
            if {"region", "year", "yield_kg_ha"}.issubset(regional.columns):
                regional_parts.append(regional[["region", "year", "yield_kg_ha"]])
        if regional_parts:
            regional = pd.concat(regional_parts, ignore_index=True)
            regional["region_yield_synth"] = pd.to_numeric(
                regional["yield_kg_ha"], errors="raise"
            ) / 1000.0
            joined = frame[["region", "year", "yield_kg_ha"]].merge(
                regional[["region", "year", "region_yield_synth"]],
                on=["region", "year"],
                how="inner",
                validate="one_to_one",
            )
            target_t_ha = joined["yield_kg_ha"] / 1000.0
            synthetic_yield = joined["region_yield_synth"]
            regional_copy_test = {
                "files_found": len(regional_files),
                "rows_matched": int(len(joined)),
                "rows_total": int(len(frame)),
                "exact_target_copies": int(
                    np.isclose(synthetic_yield, target_t_ha, rtol=0, atol=1e-12).sum()
                ),
                "correlation_with_target": float(synthetic_yield.corr(target_t_ha)),
                "included_by_corrected_sequence_builder": not builder_excludes_regional_copy,
                "included_by_original_sequence_builder": True,
                "excluded_by_corrected_sequence_builder": builder_excludes_regional_copy,
            }
            audit_rows.append({
                "feature": "region_yield_synth",
                "formula_or_check": (
                    "Merged from synthetic/by_region using yield_kg_ha / 1000; "
                    f"exact copies of target={regional_copy_test['exact_target_copies']}/{len(joined)}"
                ),
                "latest_information_year": "t",
                "pearson_r_with_current_yield": regional_copy_test["correlation_with_target"],
                "spearman_r_with_current_yield": rank_correlation(
                    synthetic_yield, target_t_ha
                ),
                "status": "LEAK SOURCE; EXCLUDED BY CORRECTED BUILDER"
            })

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUTPUT / "feature_audit.csv", index=False)

    causal = build_causal_panel(frame)
    causal.to_csv(OUTPUT / "causal_features_diagnostic.csv", index=False)
    climate_vegetation = [
        column for column in causal.select_dtypes(include=np.number).columns
        if any(token in column.lower() for token in (
            "rain", "temp", "vpd", "ndvi", "evi", "savi", "ndwi", "image",
            "latitude", "longitude", "region_id", "year_normalized",
        ))
    ]
    history = [
        "yield_lag1", "yield_lag2", "baseline_yield", "anomaly",
        "anomaly_pct", "yield_ma3", "good_year_indicator", "drought_indicator",
    ]
    safe_features = [name for name in climate_vegetation + history if name in causal.columns]
    climate_features = [name for name in climate_vegetation if name in causal.columns]
    causal["target_kg_ha"] = causal["yield_kg_ha"]
    train_mask = causal["year"] < 2016
    validation_mask = causal["year"] >= 2016
    validation = causal.loc[validation_mask].dropna(subset=["target_kg_ha"])
    results = []
    predictions = []

    scaler_fit_verified = False

    def fit_eval(features: list[str], name: str, train_targets: np.ndarray | None = None):
        nonlocal scaler_fit_verified
        train = causal.loc[train_mask]
        x_train = train[features]
        y_train = train["target_kg_ha"].to_numpy() if train_targets is None else train_targets
        x_val = validation[features]
        y_val = validation["target_kg_ha"].to_numpy()
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=1.0),
        )
        model.fit(x_train, y_train)
        if train_targets is None and not scaler_fit_verified:
            imputer = SimpleImputer(strategy="median")
            imputed_train = imputer.fit_transform(x_train)
            expected_mean = StandardScaler().fit(imputed_train).mean_
            scaler_fit_verified = bool(np.allclose(
                model.named_steps["standardscaler"].mean_, expected_mean
            ))
            if not scaler_fit_verified:
                raise AssertionError("The scaler was not fitted on training rows only.")
        pred = model.predict(x_val)
        results.append(metric_row(name, y_val, pred))
        if train_targets is None:
            predictions.extend({
                "analysis": name,
                "region": region,
                "year": int(year),
                "y_true_kg_ha": float(actual),
                "y_pred_kg_ha": float(estimate),
            } for region, year, actual, estimate in zip(
                validation["region"], validation["year"], y_val, pred
            ))
        return y_val, pred

    y_val, _ = fit_eval(safe_features, "causal_features_with_yield_history")
    fit_eval(climate_features, "climate_vegetation_geography_only")

    train = causal.loc[train_mask]
    y_train = train["target_kg_ha"].to_numpy()
    y_val = validation["target_kg_ha"].to_numpy()
    permutation_rows = []
    for replicate in range(100):
        rng = np.random.default_rng(SEED + replicate)
        permuted = y_train.copy()
        for _, indices in train.groupby("region").groups.items():
            local_positions = train.index.get_indexer(indices)
            permuted[local_positions] = rng.permutation(permuted[local_positions])
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=1.0),
        )
        model.fit(train[safe_features], permuted)
        prediction = model.predict(validation[safe_features])
        permutation_rows.append({
            "replicate": replicate,
            "seed": SEED + replicate,
            "validation_R2": float(r2_score(y_val, prediction)),
        })
    permutation_frame = pd.DataFrame(permutation_rows)
    permutation_frame.to_csv(OUTPUT / "within_region_label_permutation.csv", index=False)
    permuted_r2_mean = float(permutation_frame["validation_R2"].mean())
    permuted_r2_median = float(permutation_frame["validation_R2"].median())

    tests = {
        "source_rows": int(len(frame)),
        "train_rows": int(train_mask.sum()),
        "validation_rows": int(validation_mask.sum()),
        "temporal_cutoff": "train years < 2016; validation years >= 2016",
        "label_permutation": {
            "replicates": len(permutation_frame),
            "seed_range": [SEED, SEED + len(permutation_frame) - 1],
            "mean_R2": permuted_r2_mean,
            "median_R2": permuted_r2_median,
            "quantile_05_R2": float(permutation_frame["validation_R2"].quantile(0.05)),
            "quantile_95_R2": float(permutation_frame["validation_R2"].quantile(0.95)),
            "fraction_R2_at_most_zero": float((permutation_frame["validation_R2"] <= 0).mean()),
            "expected_mean_R2_at_most_zero": True,
            "passed": bool(permuted_r2_mean <= 0),
        },
        "regional_synthetic_target_copy": regional_copy_test,
        "final_timestep_leakage_test": {
            "expected_no_unmasked_current_target_copy": True,
            "region_yield_synth_correlation": regional_copy_test["correlation_with_target"],
            "region_yield_synth_excluded_by_corrected_script": builder_excludes_regional_copy,
            "passed": bool(
                regional_copy_test.get("correlation_with_target") is not None
                and abs(regional_copy_test["correlation_with_target"]) >= 0.99
                and builder_excludes_regional_copy
            ),
        },
        "feature_family_ablation": {
            "same_rows_and_estimator": True,
            "features_with_yield_history": safe_features,
            "climate_vegetation_geography_only": climate_features,
            "warning": "Diagnostic row-level Ridge evaluation; not comparable with the paper's sequence-model scores.",
        },
        "scaler_fit": {
            "description": "Training-only fit verified by comparing scaler means with an independently fitted train-only transform.",
            "passed": scaler_fit_verified,
        },
        "causal_feature_rules": "All yield-history features at year t use only target values dated before t.",
        "provenance_warning": "The authors attribute the yield series to DAPSA; its archived source-table version is not packaged with the panel. Climate/vegetation source and information timing remain unverified.",
    }
    (OUTPUT / "leakage_tests.json").write_text(
        json.dumps(tests, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(results).to_csv(OUTPUT / "leakage_diagnostic_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUTPUT / "leakage_diagnostic_predictions.csv", index=False)
    print(json.dumps(tests, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
