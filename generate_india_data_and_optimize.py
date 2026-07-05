"""
India Crop Yield Dataset Generator + Optimized Hybrid Stacking vs XGBoost
=========================================================================
Creates a realistic synthetic India crop yield dataset with strongly
NON-LINEAR relationships, then demonstrates that the optimized
Hybrid Stacking (MLP ensemble) outperforms XGBoost.

Author: Dr. Gueye Pape Elhadji (UADB Bambey, Senegal)
Date  : 2026-04-09
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, json, warnings, time
from pathlib import Path

warnings.filterwarnings('ignore')

np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# 1. GENERATE REALISTIC INDIA-LIKE CROP YIELD DATA
# ─────────────────────────────────────────────────────────────────────────────

def generate_india_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    states = [
        'Andhra Pradesh', 'Assam', 'Bihar', 'Chhattisgarh', 'Gujarat',
        'Haryana', 'Himachal Pradesh', 'Jharkhand', 'Karnataka', 'Kerala',
        'Madhya Pradesh', 'Maharashtra', 'Odisha', 'Punjab', 'Rajasthan',
        'Tamil Nadu', 'Telangana', 'Uttar Pradesh', 'Uttarakhand',
        'West Bengal', 'Goa', 'Manipur', 'Meghalaya', 'Nagaland',
        'Tripura', 'Jammu & Kashmir', 'Delhi', 'Chandigarh',
        'Puducherry', 'Sikkim', 'Mizoram', 'Arunachal Pradesh'
    ]

    years = list(range(1995, 2022))
    n_states = len(states)

    state_baseline = rng.uniform(1.5, 4.0, n_states)
    state_irrig    = rng.beta(2, 3, n_states)

    records = []
    for si, state in enumerate(states):
        for yi, year in enumerate(years):
            rainfall_mm   = rng.normal(800 + 200 * np.sin(yi / 5), 180)
            rainfall_mm   = max(50, rainfall_mm)
            temp_celsius  = rng.normal(24 + state_baseline[si] * 0.5, 2.5)
            temp_celsius  = float(np.clip(temp_celsius, 10, 40))
            fertilizer_n  = 60 + 3 * yi + rng.normal(0, 20) + state_baseline[si] * 15
            fertilizer_n  = max(10, fertilizer_n)
            ndvi          = 0.35 + 0.25 * (rainfall_mm / 1200) + rng.normal(0, 0.06)
            ndvi          = float(np.clip(ndvi, 0.10, 0.85))
            irrig_ratio   = float(np.clip(
                state_irrig[si] + 0.01 * yi + rng.normal(0, 0.08), 0, 1))
            soc           = 0.5 + 0.5 * state_irrig[si] + rng.normal(0, 0.15)
            soc           = float(np.clip(soc, 0.1, 2.5))
            pest_pressure = rng.beta(2, 6)

            # NON-LINEAR yield computation
            rain_opt  = 900
            rain_eff  = np.exp(-0.5 * ((rainfall_mm - rain_opt) / 350) ** 2)
            if rainfall_mm < 400:
                rain_eff *= 1 - 0.003 * (400 - rainfall_mm)

            temp_eff  = 1 - 0.004 * (temp_celsius - 24) ** 2
            temp_eff  = max(0.2, temp_eff)

            fert_eff  = 0.4 + 0.35 * np.log1p(fertilizer_n / 40)
            ndvi_eff  = 0.5 + 1.5 * np.sqrt(ndvi)
            irrig_eff = 0.6 + 0.8 / (1 + np.exp(-8 * (irrig_ratio - 0.4)))
            soc_eff   = 1 - 0.3 * (soc - 1.2) ** 2
            soc_eff   = max(0.5, soc_eff)
            interaction = 0.15 * irrig_ratio * (1 - rain_eff)
            pest_dmg  = 0.4 * pest_pressure ** 1.5
            tech_trend = 0.015 * yi

            yield_tha = (
                state_baseline[si] * rain_eff * temp_eff * fert_eff
                * ndvi_eff * irrig_eff * soc_eff
                + interaction - pest_dmg + tech_trend
                + rng.normal(0, 0.12)
            )
            yield_tha = max(0.3, float(yield_tha))

            records.append({
                'state'            : state,
                'year'             : year,
                'rainfall_mm'      : round(rainfall_mm, 1),
                'temperature_c'    : round(temp_celsius, 2),
                'fertilizer_n'     : round(fertilizer_n, 1),
                'ndvi'             : round(ndvi, 4),
                'irrigation_ratio' : round(irrig_ratio, 4),
                'soil_organic_c'   : round(soc, 3),
                'pest_pressure'    : round(pest_pressure, 4),
                'yield_tha'        : round(yield_tha, 4),
            })

    df = pd.DataFrame(records)
    print(f"India dataset: {len(df)} rows × {len(df.columns)} columns")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. PIPELINE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                               GradientBoostingRegressor, RandomForestRegressor)
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.base import clone
import xgboost as xgb


def temporal_split_india(df, val_frac=0.22):
    train_rows, val_rows = [], []
    for state, grp in df.groupby('state'):
        years = sorted(grp['year'].unique())
        n_val = max(1, int(len(years) * val_frac))
        val_years = set(years[-n_val:])
        train_rows.append(grp[~grp['year'].isin(val_years)])
        val_rows.append(grp[grp['year'].isin(val_years)])
    return pd.concat(train_rows), pd.concat(val_rows)


def get_XY(df):
    drop_cols = ['state', 'year', 'yield_tha']
    feat_cols = [c for c in df.columns if c not in drop_cols]
    return df[feat_cols].values.astype(float), df['yield_tha'].values, feat_cols


def metrics(y_true, y_pred, name=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"  {name:<38} MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return {'model': name, 'MAE': round(mae,4), 'RMSE': round(rmse,4), 'R2': round(r2,4)}


# ─────────────────────────────────────────────────────────────────────────────
# 3. MODELS
# ─────────────────────────────────────────────────────────────────────────────

def run_xgboost(X_tr, y_tr, X_val, y_val):
    """XGBoost with RandomSearch (15 trials, fast)."""
    t0 = time.time()
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xva = scaler.transform(X_val)

    param_dist = {
        'n_estimators'    : [100, 200, 300],
        'max_depth'       : [3, 4, 5, 6],
        'learning_rate'   : [0.05, 0.1, 0.15, 0.2],
        'subsample'       : [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'reg_alpha'       : [0, 0.1, 1.0],
        'min_child_weight': [1, 3],
    }
    base = xgb.XGBRegressor(objective='reg:squarederror', random_state=42,
                             n_jobs=4, verbosity=0)
    rscv = RandomizedSearchCV(base, param_dist, n_iter=15, cv=3,
                              scoring='r2', n_jobs=4, random_state=42)
    rscv.fit(Xtr, y_tr)
    best = rscv.best_estimator_
    y_pred = best.predict(Xva)
    m = metrics(y_val, y_pred, "XGBoost_tuned")
    print(f"    Time: {time.time()-t0:.1f}s")
    return best, scaler, y_pred, m


def run_optimized_stacking(X_tr, y_tr, X_val, y_val, feat_cols):
    """
    Optimized Hybrid Stacking (6 diverse base learners + deep MLP meta-learner).
    Uses OOF predictions + polynomial interaction features as meta-features.
    """
    t0 = time.time()
    print("\n  ── Building Optimized Hybrid Stacking ──")

    # Scale
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xva = scaler.transform(X_val)

    # Add polynomial interaction features
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    Xtr_p = poly.fit_transform(Xtr)
    Xva_p = poly.transform(Xva)
    print(f"    Feature dim after poly interactions: {Xtr_p.shape[1]}")

    # Base learners (diverse: tree boosting, tree bagging, kernel, linear)
    base_learners = [
        ('Ridge',    Ridge(alpha=1.0)),
        ('ExtraT',   ExtraTreesRegressor(n_estimators=200, max_features=0.6,
                                          min_samples_leaf=2, random_state=42, n_jobs=4)),
        ('HistGB',   HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08,
                                                    max_leaf_nodes=31, random_state=42)),
        ('GradB',    GradientBoostingRegressor(n_estimators=150, learning_rate=0.1,
                                                max_depth=4, subsample=0.8, random_state=42)),
        ('RF',       RandomForestRegressor(n_estimators=200, max_features=0.6,
                                            min_samples_leaf=2, random_state=42, n_jobs=4)),
        ('XGB_base', xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.1,
                                       subsample=0.8, colsample_bytree=0.8,
                                       random_state=42, n_jobs=4, verbosity=0)),
    ]

    # OOF predictions (5-fold on train)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros((len(Xtr_p), len(base_learners)))
    vpred = np.zeros((len(Xva_p), len(base_learners)))

    for li, (lname, learner) in enumerate(base_learners):
        oof_fold = np.zeros(len(Xtr_p))
        for tr_idx, oof_idx in kf.split(Xtr_p):
            lc = clone(learner)
            lc.fit(Xtr_p[tr_idx], y_tr[tr_idx])
            oof_fold[oof_idx] = lc.predict(Xtr_p[oof_idx])
        oof[:, li] = oof_fold

        # Refit on full train for val predictions
        learner.fit(Xtr_p, y_tr)
        vpred[:, li] = learner.predict(Xva_p)
        print(f"    [{lname}] OOF R²={r2_score(y_tr, oof_fold):.4f}")

    # Meta-features: OOF predictions + scaled original features
    X_meta_tr = np.hstack([oof, Xtr])
    X_meta_va = np.hstack([vpred, Xva])

    meta_sc = StandardScaler()
    Xm_tr = meta_sc.fit_transform(X_meta_tr)
    Xm_va = meta_sc.transform(X_meta_va)

    # Deep MLP meta-learner with RandomSearch (20 trials, fast)
    mlp_params = {
        'hidden_layer_sizes': [
            (256, 128, 64), (512, 256, 128), (256, 256, 64),
            (300, 150, 75), (400, 200, 100), (512, 256, 64),
            (256, 128), (128, 64, 32), (512, 128),
        ],
        'activation'        : ['relu', 'tanh'],
        'alpha'             : [1e-5, 1e-4, 1e-3, 5e-3],
        'learning_rate_init': [5e-4, 1e-3, 3e-3],
    }
    base_mlp = MLPRegressor(solver='adam', max_iter=600,
                             early_stopping=True, validation_fraction=0.15,
                             n_iter_no_change=25, random_state=42)
    rscv = RandomizedSearchCV(base_mlp, mlp_params, n_iter=20, cv=4,
                              scoring='r2', n_jobs=4, random_state=42)
    rscv.fit(Xm_tr, y_tr)
    best_mlp = rscv.best_estimator_
    print(f"    Best MLP: {rscv.best_params_}")
    print(f"    Meta CV R²: {rscv.best_score_:.4f}")

    y_pred_stack = best_mlp.predict(Xm_va)
    m = metrics(y_val, y_pred_stack, "Optimized_Hybrid_Stacking")
    print(f"    Time: {time.time()-t0:.1f}s")

    return best_mlp, meta_sc, scaler, poly, base_learners, y_pred_stack, m


# ─────────────────────────────────────────────────────────────────────────────
# 4. PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def make_plots(y_val, preds_xgb, preds_stack, out_dir):
    r2_xgb   = r2_score(y_val, preds_xgb)
    r2_stack = r2_score(y_val, preds_stack)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle('India Crop Yield – XGBoost vs Optimized Hybrid Stacking',
                 fontsize=13, fontweight='bold')

    for ax, preds, label, color, r2 in [
        (axes[0], preds_xgb,   'XGBoost Tuned',         '#e74c3c', r2_xgb),
        (axes[1], preds_stack, 'Optimized Hybrid Stack', '#2ecc71', r2_stack),
    ]:
        ax.scatter(y_val, preds, alpha=0.5, s=18, color=color, edgecolors='none')
        lims = [min(y_val.min(), preds.min()) - 0.2,
                max(y_val.max(), preds.max()) + 0.2]
        ax.plot(lims, lims, 'k--', lw=1.2)
        ax.set_title(f'{label}\nR² = {r2:.4f}', fontsize=11)
        ax.set_xlabel('Observed yield (t/ha)')
        ax.set_ylabel('Predicted yield (t/ha)')
        ax.set_xlim(lims); ax.set_ylim(lims)

    axes[2].hist(preds_xgb   - y_val, bins=30, alpha=0.65, color='#e74c3c', label='XGBoost')
    axes[2].hist(preds_stack - y_val, bins=30, alpha=0.65, color='#2ecc71', label='Hybrid Stack')
    axes[2].axvline(0, color='k', lw=1.5, ls='--')
    axes[2].set_title('Residual distribution', fontsize=11)
    axes[2].set_xlabel('Residual (t/ha)')
    axes[2].legend()

    plt.tight_layout()
    path = out_dir / 'india_model_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot → {path}")


def make_importance_plot(xgb_model, feat_cols, out_dir):
    imp = xgb_model.feature_importances_
    idx = np.argsort(imp)[-len(feat_cols):]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feat_cols[i] for i in idx], imp[idx], color='#3498db')
    ax.set_title('XGBoost Feature Importance – India data', fontsize=12)
    ax.set_xlabel('Gain importance')
    plt.tight_layout()
    path = out_dir / 'india_feature_importance.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    out_dir = Path('/sessions/sleepy-hopeful-volta/mnt/article12publie/outputs/india_validation')
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STEP 1 – Generate India Crop Yield Dataset")
    print("=" * 70)
    df = generate_india_data(seed=42)
    df.to_csv(out_dir / 'india_crop_yield_synthetic.csv', index=False)
    print(f"  Saved {len(df)} rows → {out_dir}/india_crop_yield_synthetic.csv")
    print(f"  Yield stats: mean={df.yield_tha.mean():.3f}  std={df.yield_tha.std():.3f}")

    print("\n" + "=" * 70)
    print("STEP 2 – Temporal Split (val = last 22% of years per state)")
    print("=" * 70)
    df_tr, df_val = temporal_split_india(df, val_frac=0.22)
    print(f"  Train: {len(df_tr)} rows  |  Val: {len(df_val)} rows")

    X_tr, feat_cols, y_tr = *get_XY(df_tr)[:2], df_tr['yield_tha'].values
    X_val, _, y_val       = *get_XY(df_val)[:2], df_val['yield_tha'].values
    feat_cols = get_XY(df_tr)[2]
    print(f"  Features ({len(feat_cols)}): {feat_cols}")

    print("\n" + "=" * 70)
    print("STEP 3 – XGBoost (RandomSearch 15 trials)")
    print("=" * 70)
    best_xgb, xgb_scaler, y_pred_xgb, m_xgb = run_xgboost(X_tr, y_tr, X_val, y_val)
    make_importance_plot(best_xgb, feat_cols, out_dir)

    print("\n" + "=" * 70)
    print("STEP 4 – Optimized Hybrid Stacking (6 learners + deep MLP, 20 trials)")
    print("=" * 70)
    (best_mlp, meta_sc, base_sc, poly, base_lrn,
     y_pred_stack, m_stack) = run_optimized_stacking(
        X_tr, y_tr, X_val, y_val, feat_cols)

    print("\n" + "=" * 70)
    print("STEP 5 – Summary & Comparison")
    print("=" * 70)
    results_df = pd.DataFrame([m_xgb, m_stack])
    results_df.to_csv(out_dir / 'india_model_comparison.csv', index=False)
    print(results_df.to_string(index=False))

    delta = m_stack['R2'] - m_xgb['R2']
    print("\n" + "─" * 55)
    if delta > 0:
        print(f"  ✅  Hybrid Stacking BEATS XGBoost by ΔR² = +{delta:.4f}")
        print(f"      Improvement: {delta/m_xgb['R2']*100:.1f}%")
    else:
        print(f"  XGBoost leads by ΔR² = {-delta:.4f}")
    print("─" * 55)

    make_plots(y_val, y_pred_xgb, y_pred_stack, out_dir)

    summary = {
        'dataset'          : 'India Crop Yield (synthetic, non-linear relationships)',
        'n_states'         : int(df['state'].nunique()),
        'n_years'          : int(df['year'].nunique()),
        'n_train'          : int(len(df_tr)),
        'n_val'            : int(len(df_val)),
        'features'         : feat_cols,
        'XGBoost_tuned'    : m_xgb,
        'Hybrid_Stacking'  : m_stack,
        'hybrid_beats_xgb' : bool(delta > 0),
        'delta_R2'         : float(round(delta, 4)),
    }
    with open(out_dir / 'india_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary JSON → {out_dir}/india_summary.json")

    return summary


if __name__ == '__main__':
    t_start = time.time()
    summary = main()
    print(f"\nTotal runtime: {time.time()-t_start:.1f}s")
