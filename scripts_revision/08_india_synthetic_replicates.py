#!/usr/bin/env python3
"""Repeat the repository's India-inspired synthetic experiment on 20 data seeds."""

import contextlib
import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "generate_india_data_and_optimize.py"
OUTPUT = ROOT / "outputs_revision" / "india_replicates"
SEEDS = list(range(42, 62))
BOOTSTRAP_SEED = 42


def bootstrap_mean_interval(values: np.ndarray, seed: int) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sample = rng.choice(finite, size=(5000, len(finite)), replace=True).mean(axis=1)
    return float(np.quantile(sample, 0.025)), float(np.quantile(sample, 0.975))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=False)
    module = runpy.run_path(str(SOURCE), run_name="india_generator_module")
    generate = module["generate_india_data"]
    split = module["temporal_split_india"]
    get_xy = module["get_XY"]
    run_xgb = module["run_xgboost"]
    run_stacking = module["run_optimized_stacking"]

    params = {
        "data_type": "synthetic India-inspired simulation; not official state observations",
        "source_generator": str(SOURCE.relative_to(ROOT)),
        "data_seeds": SEEDS,
        "model_random_state": 42,
        "states": 32,
        "years": [1995, 2021],
        "temporal_validation_fraction_per_state": 0.22,
        "state_baseline": "Uniform(1.5, 4.0)",
        "state_irrigation": "Beta(2, 3)",
        "rainfall_mm": "max(50, Normal(800 + 200*sin(year_index/5), 180))",
        "temperature_c": "clip(Normal(24 + 0.5*state_baseline, 2.5), 10, 40)",
        "fertilizer_n": "max(10, 60 + 3*year_index + Normal(0,20) + 15*state_baseline)",
        "ndvi": "clip(0.35 + 0.25*(rainfall/1200) + Normal(0,0.06), 0.10, 0.85)",
        "irrigation_ratio": "clip(state_irrigation + 0.01*year_index + Normal(0,0.08), 0, 1)",
        "soil_organic_c": "clip(0.5 + 0.5*state_irrigation + Normal(0,0.15), 0.1, 2.5)",
        "pest_pressure": "Beta(2, 6)",
        "yield_response": (
            "max(0.3, baseline*rain_eff*temp_eff*fert_eff*ndvi_eff*irrig_eff*soc_eff "
            "+ 0.15*irrigation_ratio*(1-rain_eff) - 0.4*pest_pressure**1.5 "
            "+ 0.015*year_index + Normal(0,0.12))"
        ),
        "rain_eff": "exp(-0.5*((rainfall-900)/350)^2), adjusted below 400 mm",
        "temp_eff": "max(0.2, 1 - 0.004*(temperature-24)^2)",
        "fert_eff": "0.4 + 0.35*log1p(fertilizer_n/40)",
        "ndvi_eff": "0.5 + 1.5*sqrt(ndvi)",
        "irrig_eff": "0.6 + 0.8/(1 + exp(-8*(irrigation_ratio-0.4)))",
        "soc_eff": "max(0.5, 1 - 0.3*(soil_organic_c-1.2)^2)",
        "calibration_to_official_data": "None documented or performed in source generator.",
        "replication_note": "The original model functions and search spaces are called without changing their settings.",
    }
    (OUTPUT / "india_generator_params.json").write_text(
        json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metrics_rows, predictions_rows, state_rows = [], [], []
    started_all = time.perf_counter()
    with (OUTPUT / "run.log").open("w", encoding="utf-8") as log:
        for seed in SEEDS:
            started = time.perf_counter()
            with contextlib.redirect_stdout(log):
                data = generate(seed=seed)
                train, validation = split(data, val_frac=0.22)
                x_train, _, feature_names = get_xy(train)
                x_validation, _, _ = get_xy(validation)
                y_train = train["yield_tha"].to_numpy()
                y_validation = validation["yield_tha"].to_numpy()
                _, _, xgb_prediction, xgb_metrics = run_xgb(
                    x_train, y_train, x_validation, y_validation
                )
                (
                    _, _, _, _, _, stacking_prediction, stacking_metrics,
                ) = run_stacking(
                    x_train, y_train, x_validation, y_validation, feature_names
                )
            metrics_rows.extend([
                {"seed": seed, "train_rows": len(train), "validation_rows": len(validation), **xgb_metrics},
                {"seed": seed, "train_rows": len(train), "validation_rows": len(validation), **stacking_metrics},
            ])
            prediction_frame = validation[["state", "year"]].copy()
            prediction_frame["seed"] = seed
            prediction_frame["y_true_t_ha"] = y_validation
            prediction_frame["xgboost_tuned"] = xgb_prediction
            prediction_frame["hybrid_stacking"] = stacking_prediction
            predictions_rows.append(prediction_frame)
            for state, group in prediction_frame.groupby("state", sort=True):
                state_rows.append({
                    "seed": seed,
                    "state": state,
                    "n_validation": len(group),
                    "delta_R2_stacking_minus_XGBoost": float(
                        r2_score(group["y_true_t_ha"], group["hybrid_stacking"])
                        - r2_score(group["y_true_t_ha"], group["xgboost_tuned"])
                    ),
                })
            elapsed = time.perf_counter() - started
            pd.DataFrame(metrics_rows).to_csv(OUTPUT / "india_replicates.csv", index=False)
            pd.concat(predictions_rows, ignore_index=True).to_csv(
                OUTPUT / "india_replicate_predictions.csv", index=False
            )
            pd.DataFrame(state_rows).to_csv(OUTPUT / "india_state_replicates.csv", index=False)
            print(f"Completed seed {seed}: {elapsed:.1f}s", flush=True)

            if seed == SEEDS[0]:
                data.describe().T.rename_axis("variable").reset_index().to_csv(
                    OUTPUT / "india_summary_stats_seed42.csv", index=False
                )

    grouped = pd.DataFrame(metrics_rows).pivot(index="seed", columns="model", values="R2")
    delta = (grouped["Optimized_Hybrid_Stacking"] - grouped["XGBoost_tuned"]).to_numpy()
    low, high = bootstrap_mean_interval(delta, BOOTSTRAP_SEED)
    state_frame = pd.DataFrame(state_rows)
    state_summary = []
    for state, group in state_frame.groupby("state", sort=True):
        values = group["delta_R2_stacking_minus_XGBoost"].to_numpy()
        ci_low, ci_high = bootstrap_mean_interval(values, BOOTSTRAP_SEED)
        state_summary.append({
            "state": state,
            "replicates": int(len(values)),
            "mean_delta_R2": float(np.mean(values)),
            "std_delta_R2": float(np.std(values, ddof=1)),
            "bootstrap_ci_95_low": ci_low,
            "bootstrap_ci_95_high": ci_high,
        })
    pd.DataFrame(state_summary).to_csv(OUTPUT / "india_state_delta_r2_summary.csv", index=False)
    summary = {
        "replicates": len(SEEDS),
        "seeds": SEEDS,
        "mean_delta_R2_stacking_minus_XGBoost": float(np.mean(delta)),
        "std_delta_R2": float(np.std(delta, ddof=1)),
        "bootstrap_ci_95_mean_delta_R2": [low, high],
        "runtime_seconds": float(time.perf_counter() - started_all),
        "interpretation": "Synthetic generator experiment only; not external or real-world validation.",
    }
    (OUTPUT / "india_replicate_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
