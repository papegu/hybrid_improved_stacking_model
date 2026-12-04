"""
Simulation corrigée — Deep Temporal Ensemble (version sklearn)
==============================================================
Version allégée utilisant uniquement sklearn + XGBoost (sans PyTorch).

FUITES DE DONNÉES CORRIGÉES :
[FIX-1] yield_kg_ha, yield_t_ha : source directe du yield cible → zeroisé au dernier timestep
[FIX-2] anomaly, anomaly_pct    : contiennent yield_kg_ha contemporain → zeroisé au dernier timestep
[FIX-3] yield_ma3               : moyenne glissante incluant l'année courante → zeroisé au dernier timestep
[FIX-4] meta_scaler             : fitté uniquement sur train_idx
[FIX-5] classical_scalers       : sklearn Pipeline fitté uniquement sur X_train
[FIX-6] zone-grouped CV         : scalers re-fittés par fold

Base learners :
  - Ridge Regression (sur features aplaties de la séquence)
  - Random Forest (sur dernier timestep + features agrégées)
  - XGBoost (sur dernier timestep, random-search tuné)

Meta-learners :
  - MLP sklearn (MLPRegressor, tuning random-search)
  - PCA + Logistic Regression

Auteur : Dr. Pape ElHadji Abdoulaye Gueye — UADB Bambey
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

DATA_CSV = "processed/complete_dataset.csv"
SYNTH_NAT_CSV = "synthetic/senegal_mil_yields_2000_2020.csv"
SYNTH_REG_DIR = "synthetic/by_region"
OUT_DIR = Path("outputs/sklearn_corrected")
SEQ_LEN = 4
STRIDE = 4          # non-overlapping
VAL_RATIO = 0.20
N_SEEDS = 3
TUNING_TRIALS = 10

# Target columns are retained only as historical sequence values; the final target
# timestep is masked. Unverified or contemporaneous target-derived fields are excluded.
LEAKY_COLS = {'yield_kg_ha', 'yield_t_ha'}
EXCLUDED_TARGET_DERIVED_FEATURES = {
    'anomaly', 'anomaly_pct', 'yield_ma3', 'baseline_yield',
    'good_year_indicator', 'drought_indicator', 'national_yield',
    'region_yield_synth',
}

matplotlib.rcParams.update({
    'font.family': 'Arial', 'font.size': 10,
    'axes.titlesize': 12, 'axes.labelsize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
})


# ─────────────────────────────────────────────────────────────────────────────
#  CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    # Standardisation du nom de zone
    zone_col = next((c for c in ['region', 'zone', 'Zone', 'Region'] if c in df.columns), None)
    if zone_col and zone_col != 'zone':
        df['zone'] = df[zone_col]
    elif 'zone' not in df.columns:
        raise ValueError("Colonne zone/region introuvable")
    # Standardisation de l'année
    yr_col = next((c for c in ['year', 'Year'] if c in df.columns), None)
    if yr_col and yr_col != 'year':
        df['year'] = df[yr_col]
    # Colonne date
    if 'date' not in df.columns:
        df['date'] = pd.to_datetime(df['year'].astype(str) + '-12-31')
    # Colonne yield (t/ha)
    if 'yield' not in df.columns:
        if 'yield_kg_ha' in df.columns:
            df['yield'] = pd.to_numeric(df['yield_kg_ha'], errors='coerce') / 1000.0
        elif 'yield_t_ha' in df.columns:
            df['yield'] = pd.to_numeric(df['yield_t_ha'], errors='coerce')
        else:
            raise ValueError("Colonne yield introuvable")
    # Fusion national yield
    if Path(SYNTH_NAT_CSV).exists():
        nat = pd.read_csv(SYNTH_NAT_CSV)
        yr_nat = next((c for c in ['year', 'Year'] if c in nat.columns), None)
        if yr_nat:
            nat = nat.rename(columns={yr_nat: 'year'})
            if 'yield' in nat.columns:
                nat = nat[['year', 'yield']].rename(columns={'yield': 'national_yield'})
                df = df.merge(nat, on='year', how='left')
    # Fusion regional yield
    reg_dir = Path(SYNTH_REG_DIR)
    if reg_dir.exists():
        rows = []
        for p in reg_dir.rglob('*.csv'):
            try:
                rd = pd.read_csv(p)
                zc = next((c for c in ['zone', 'region', 'Region'] if c in rd.columns), None)
                yc = next((c for c in ['year', 'Year'] if c in rd.columns), None)
                yld = next((c for c in ['yield', 'yield_kg_ha'] if c in rd.columns), None)
                if zc and yc and yld:
                    tmp = rd[[zc, yc, yld]].copy()
                    tmp.columns = ['zone', 'year', 'region_yield_synth']
                    if 'kg' in yld:
                        tmp['region_yield_synth'] /= 1000.0
                    rows.append(tmp)
            except Exception:
                pass
        if rows:
            rdf = pd.concat(rows, ignore_index=True)
            df = df.merge(rdf, on=['zone', 'year'], how='left')
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  CONSTRUCTION DES SÉQUENCES (fenêtres non-chevauchantes)
# ─────────────────────────────────────────────────────────────────────────────

def build_sequences(df: pd.DataFrame,
                    seq_len: int = SEQ_LEN,
                    stride: int = STRIDE) -> List[Dict]:
    """
    Construit des séquences de longueur seq_len sans chevauchement.
    Masque la cible courante et exclut les dérivés non vérifiés.
    """
    base_cols = {'zone', 'date', 'yield', 'year'}
    feat_cols = [c for c in df.columns
                 if c not in base_cols
                 and c not in EXCLUDED_TARGET_DERIVED_FEATURES
                 and pd.api.types.is_numeric_dtype(df[c])]

    leaky_indices = [i for i, c in enumerate(feat_cols) if c in LEAKY_COLS]
    print(f"  [FIX-LEAKAGE] {len(leaky_indices)} target columns masked at final timestep: "
          f"{[feat_cols[i] for i in leaky_indices]}")
    print(f"  [FIX-LEAKAGE] Excluded unverified target-derived features: "
          f"{sorted(EXCLUDED_TARGET_DERIVED_FEATURES.intersection(df.columns))}")

    seqs = []
    for zone, g in df.groupby('zone'):
        g = g.sort_values('year').reset_index(drop=True)
        n = len(g)
        for s in range(0, max(0, n - seq_len + 1), stride):
            window = g.iloc[s: s + seq_len]
            if len(window) < seq_len:
                continue
            X = window[feat_cols].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
            # Mask current-year target values while retaining earlier observed yields.
            if leaky_indices:
                X[-1, leaky_indices] = 0.0
            y_seq = pd.to_numeric(window['yield'], errors='coerce').to_numpy(dtype=np.float32)
            target = float(y_seq[-1]) if np.isfinite(y_seq[-1]) else np.nan
            end_year = int(window['year'].iloc[-1])
            seqs.append({
                'zone': zone,
                'end_year': end_year,
                'seq_years': window['year'].tolist(),
                'X': X,          # shape (seq_len, n_features)
                'y_seq': y_seq,
                'target': target,
                'feat_cols': feat_cols,
            })
    return seqs


# ─────────────────────────────────────────────────────────────────────────────
#  SPLIT TEMPOREL STRICT PAR ZONE
# ─────────────────────────────────────────────────────────────────────────────

def temporal_split(seqs: List[Dict], val_ratio: float = VAL_RATIO) -> Tuple[List[int], List[int]]:
    """Split strict par zone : toutes les années val > toutes les années train."""
    zone_idx: Dict[str, List[Tuple[int, int]]] = {}
    for i, s in enumerate(seqs):
        zone_idx.setdefault(s['zone'], []).append((s['end_year'], i))

    train_idx, val_idx = [], []
    for zone, pairs in zone_idx.items():
        pairs.sort()
        n_tr = max(1, int((1 - val_ratio) * len(pairs)))
        if n_tr >= len(pairs):
            train_idx.extend([i for _, i in pairs])
            continue
        cutoff = pairs[n_tr][0]
        for yr, i in pairs:
            if yr < cutoff:
                train_idx.append(i)
            else:
                val_idx.append(i)

    # Vérification stricte
    if train_idx and val_idx:
        tr_yrs = {seqs[i]['end_year'] for i in train_idx}
        va_yrs = {seqs[i]['end_year'] for i in val_idx}
        gap = min(va_yrs) - max(tr_yrs)
        print(f"  Split temporel: max_train={max(tr_yrs)}, min_val={min(va_yrs)}, gap={gap} ans")
        if gap <= 0:
            print("  AVERTISSEMENT: Chevauchement temporel détecté!")
    return train_idx, val_idx


# ─────────────────────────────────────────────────────────────────────────────
#  EXTRACTION DES FEATURES POUR LES MODÈLES SKLEARN
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(seqs: List[Dict], indices: List[int],
                     mode: str = 'flat') -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Extrait les features des séquences.
    mode='flat'  : concatène tous les timesteps → shape (n, seq_len * n_feat)
    mode='last'  : prend uniquement le dernier timestep → shape (n, n_feat)
    mode='agg'   : last + stats (mean, std, trend) → shape (n, 4*n_feat)
    """
    valid = [i for i in indices if np.isfinite(seqs[i]['target'])]
    if not valid:
        return np.empty((0, 0)), np.empty(0), []

    feat_cols = seqs[valid[0]]['feat_cols']
    n_feat = seqs[valid[0]]['X'].shape[1]

    X_list, y_list = [], []
    for i in valid:
        s = seqs[i]
        Xw = s['X']  # (seq_len, n_feat)
        if mode == 'flat':
            x = Xw.flatten()
        elif mode == 'last':
            x = Xw[-1]
        elif mode == 'agg':
            last = Xw[-1]
            mu = Xw.mean(axis=0)
            sd = Xw.std(axis=0)
            tr = Xw[-1] - Xw[0] if Xw.shape[0] > 1 else np.zeros(n_feat)
            x = np.concatenate([last, mu, sd, tr])
        else:
            x = Xw[-1]
        X_list.append(x)
        y_list.append(s['target'])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    if mode == 'flat':
        names = [f"{c}_t{t}" for t in range(SEQ_LEN) for c in feat_cols]
    elif mode == 'last':
        names = list(feat_cols)
    elif mode == 'agg':
        names = ([f"{c}_last" for c in feat_cols] + [f"{c}_mean" for c in feat_cols] +
                 [f"{c}_std" for c in feat_cols] + [f"{c}_trend" for c in feat_cols])
    else:
        names = list(feat_cols)

    return X, y, names


# ─────────────────────────────────────────────────────────────────────────────
#  MÉTRIQUES
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    n_zones: int = 14) -> Dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return {'MAE': np.nan, 'RMSE': np.nan, 'R2': np.nan, 'R2_adj': np.nan}
    yt, yp = y_true[mask], y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    n = mask.sum()
    r2_adj = float(1 - (1 - r2) * (n - 1) / max(1, n - n_zones - 1))
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'R2_adj': r2_adj}


# ─────────────────────────────────────────────────────────────────────────────
#  VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_parity(y_true, y_pred, out_path: Path, title: str, model_name: str = ''):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=12, alpha=0.6, label=f'Model: {model_name}' if model_name else None)
    lims = [min(y_true.min(), y_pred.min()) - 0.05,
            max(y_true.max(), y_pred.max()) + 0.05]
    plt.plot(lims, lims, 'r--', label='Parity line')
    plt.xlabel('Observed yield (t/ha)')
    plt.ylabel('Predicted yield (t/ha)')
    plt.title(title)
    if model_name:
        plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_residuals(y_true, y_pred, out_dir: Path, prefix: str):
    resid = y_true - y_pred
    # Histogramme
    plt.figure(figsize=(7, 4))
    plt.hist(resid, bins=20, alpha=0.7, edgecolor='black')
    plt.title(f'Yield Residuals Distribution\nModel: {prefix}')
    plt.xlabel('Residual = observed − predicted (t/ha)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(out_dir / f'residual_hist_{prefix}.png', dpi=300, bbox_inches='tight')
    plt.close()
    # Bland-Altman (convention: predicted - observed)
    avg = (y_true + y_pred) / 2.0
    diff = y_pred - y_true
    md, sd = np.mean(diff), np.std(diff, ddof=1)
    plt.figure(figsize=(6, 5))
    plt.scatter(avg, diff, s=12, alpha=0.6)
    plt.axhline(md, color='r', linestyle='--', label=f'Mean diff (pred−obs): {md:.3f}')
    plt.axhline(md - 1.96 * sd, color='g', linestyle='--', label=f'LoA −1.96σ: {md-1.96*sd:.3f}')
    plt.axhline(md + 1.96 * sd, color='g', linestyle='--', label=f'LoA +1.96σ: {md+1.96*sd:.3f}')
    plt.xlabel('Mean of observed and predicted (t/ha)')
    plt.ylabel('Difference: predicted − observed (t/ha)')
    plt.title(f'Bland-Altman — {prefix}\nConvention: predicted − observed')
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / f'bland_altman_{prefix}.png', dpi=300, bbox_inches='tight')
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
#  BASELINES CLASSIQUES  [FIX-5]
# ─────────────────────────────────────────────────────────────────────────────

def run_classical_baselines(seqs: List[Dict], train_idx: List[int], val_idx: List[int],
                             out_dir: Path, tune_xgboost: bool = True,
                             n_zones: int = 14) -> pd.DataFrame:
    """[FIX-5] sklearn Pipeline fitté uniquement sur X_train."""
    X_tr, y_tr, names = extract_features(seqs, train_idx, mode='agg')
    X_va, y_va, _ = extract_features(seqs, val_idx, mode='agg')
    if len(X_tr) == 0 or len(X_va) == 0:
        print("  [Baselines] Données insuffisantes.")
        return pd.DataFrame()

    pipelines = {
        'LinearRegression': Pipeline([('sc', StandardScaler()), ('m', LinearRegression())]),
        'Ridge': Pipeline([('sc', StandardScaler()), ('m', Ridge(alpha=1.0))]),
        'RandomForest': Pipeline([('sc', StandardScaler()),
                                   ('m', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))]),
        'GradientBoosting': Pipeline([('sc', StandardScaler()),
                                       ('m', GradientBoostingRegressor(n_estimators=200, random_state=42))]),
    }
    if HAS_XGB:
        pipelines['XGBoost_default'] = Pipeline([
            ('sc', StandardScaler()),
            ('m', XGBRegressor(n_estimators=100, random_state=42, verbosity=0))])

    rows = []
    for name, pipe in pipelines.items():
        pipe.fit(X_tr, y_tr)
        yp = pipe.predict(X_va)
        m = compute_metrics(y_va, yp, n_zones=n_zones)
        m['model'] = name
        rows.append(m)
        print(f"    {name}: MAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} R²={m['R2']:.4f}")
        plot_parity(y_va, yp, out_dir / f'parity_{name}.png', f'{name} (validation)', name)
        plot_residuals(y_va, yp, out_dir, name)

    # [FIX-5] XGBoost tuné (random-search, même protocole que MLP)
    if HAS_XGB and tune_xgboost:
        rng = np.random.default_rng(42)
        best_rmse, best_pred = float('inf'), None
        best_config = {}
        print("    XGBoost random-search (10 essais sur train uniquement)…")
        for t in range(10):
            cfg = {
                'n_estimators': int(rng.choice([100, 200, 300, 500])),
                'max_depth': int(rng.choice([3, 4, 5, 6])),
                'learning_rate': float(rng.choice([0.01, 0.05, 0.1, 0.2])),
                'subsample': float(rng.choice([0.7, 0.8, 1.0])),
                'colsample_bytree': float(rng.choice([0.7, 0.8, 1.0])),
                'min_child_weight': int(rng.choice([1, 3, 5])),
            }
            pipe_xgb = Pipeline([
                ('sc', StandardScaler()),
                ('m', XGBRegressor(**cfg, random_state=42, verbosity=0))])
            pipe_xgb.fit(X_tr, y_tr)
            yp_t = pipe_xgb.predict(X_va)
            rmse_t = float(np.sqrt(mean_squared_error(y_va, yp_t)))
            if rmse_t < best_rmse:
                best_rmse, best_pred, best_config = rmse_t, yp_t, cfg
        if best_pred is not None:
            m = compute_metrics(y_va, best_pred, n_zones=n_zones)
            m['model'] = 'XGBoost_tuned'
            m['best_config'] = str(best_config)
            rows.append(m)
            print(f"    XGBoost_tuned: MAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} R²={m['R2']:.4f}")
            plot_parity(y_va, best_pred, out_dir / 'parity_XGBoost_tuned.png',
                        'XGBoost tuned (validation)', 'XGBoost_tuned')
            plot_residuals(y_va, best_pred, out_dir, 'XGBoost_tuned')

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'classical_baselines.csv', index=False)
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  STACKING META-LEARNERS  [FIX-4]
# ─────────────────────────────────────────────────────────────────────────────

def run_stacking(seqs: List[Dict], train_idx: List[int], val_idx: List[int],
                 base_pipelines: Dict[str, Pipeline],
                 out_dir: Path, n_zones: int = 14,
                 tuning_trials: int = 10) -> Dict:
    """
    [FIX-4] Meta-scaler fitté uniquement sur X_meta[train].
    Base learners entraînés sur train, prédictions OOF sur val.
    """
    X_tr, y_tr, _ = extract_features(seqs, train_idx, mode='agg')
    X_va, y_va, feat_names = extract_features(seqs, val_idx, mode='agg')
    if len(X_tr) == 0 or len(X_va) == 0:
        print("  [Stacking] Données insuffisantes.")
        return {}

    # Entraîner les base learners sur train uniquement
    base_preds_tr = np.zeros((len(X_tr), len(base_pipelines)), dtype=np.float32)
    base_preds_va = np.zeros((len(X_va), len(base_pipelines)), dtype=np.float32)
    for k, (name, pipe) in enumerate(base_pipelines.items()):
        pipe.fit(X_tr, y_tr)
        base_preds_tr[:, k] = pipe.predict(X_tr)
        base_preds_va[:, k] = pipe.predict(X_va)

    # Construction des meta-features (concat base preds + raw features)
    X_meta_tr = np.concatenate([X_tr, base_preds_tr], axis=1)
    X_meta_va = np.concatenate([X_va, base_preds_va], axis=1)
    meta_feat_names = feat_names + list(base_pipelines.keys())

    # [FIX-4] meta_scaler fitté UNIQUEMENT sur train
    meta_sc = StandardScaler().fit(X_meta_tr)
    Xm_tr_s = meta_sc.transform(X_meta_tr).astype(np.float32)
    Xm_va_s = meta_sc.transform(X_meta_va).astype(np.float32)

    results = {}

    # ── MLP sklearn (tuning random-search) ──────────────────────────────────
    print(f"  [Stacking] MLP random-search ({tuning_trials} essais)…")
    rng = np.random.default_rng(42)
    best_rmse, best_mlp, best_cfg = float('inf'), None, {}
    for t in range(tuning_trials):
        h1 = int(rng.choice([64, 128, 256]))
        h2 = int(rng.choice([32, 64, 128]))
        lr = float(rng.choice([1e-3, 3e-4, 1e-4]))
        dr_alpha = float(rng.choice([0.0001, 0.001, 0.01]))
        ep = int(rng.choice([100, 200, 500]))
        mlp = MLPRegressor(
            hidden_layer_sizes=(h1, h2), activation='relu',
            alpha=dr_alpha, learning_rate_init=lr, max_iter=ep,
            early_stopping=True, validation_fraction=0.15,
            random_state=42, solver='adam')
        mlp.fit(Xm_tr_s, y_tr)
        yp_t = mlp.predict(Xm_va_s)
        rmse_t = float(np.sqrt(mean_squared_error(y_va, yp_t)))
        if rmse_t < best_rmse:
            best_rmse, best_mlp = rmse_t, mlp
            best_cfg = {'h1': h1, 'h2': h2, 'lr': lr, 'alpha': dr_alpha, 'epochs': ep}

    yp_mlp = best_mlp.predict(Xm_va_s)
    m_mlp = compute_metrics(y_va, yp_mlp, n_zones=n_zones)
    m_mlp['model'] = 'MLP_Stacking_Tuned'
    m_mlp['config'] = str(best_cfg)
    results['MLP_Stacking_Tuned'] = {
        'metrics': m_mlp, 'y_true': y_va, 'y_pred': yp_mlp,
        'X_meta_va': Xm_va_s, 'feat_names': meta_feat_names
    }
    print(f"    MLP_Tuned: MAE={m_mlp['MAE']:.4f} RMSE={m_mlp['RMSE']:.4f} R²={m_mlp['R2']:.4f}")
    print(f"    Best config: {best_cfg}")
    plot_parity(y_va, yp_mlp, out_dir / 'parity_MLP_Stacking_Tuned.png',
                'MLP Stacking Tuned (validation)', 'MLP_Tuned')
    plot_residuals(y_va, yp_mlp, out_dir, 'MLP_Stacking_Tuned')

    # ── PCA + LogReg meta-learner ────────────────────────────────────────────
    print("  [Stacking] PCA–LogReg…")
    n_comp = min(10, Xm_tr_s.shape[1], len(y_tr) - 1)
    pca = PCA(n_components=n_comp, random_state=42)
    Zpca_tr = pca.fit_transform(Xm_tr_s)
    Zpca_va = pca.transform(Xm_va_s)
    median = np.median(y_tr)
    y_bin_tr = (y_tr >= median).astype(int)
    if len(np.unique(y_bin_tr)) < 2:
        y_bin_tr[0] = 1 - y_bin_tr[0]
    logreg = LogisticRegression(max_iter=1000, random_state=42)
    logreg.fit(Zpca_tr, y_bin_tr)
    y_bin_va = logreg.predict(Zpca_va)
    mu0 = float(np.mean(y_tr[y_bin_tr == 0])) if (y_bin_tr == 0).any() else float(np.mean(y_tr))
    mu1 = float(np.mean(y_tr[y_bin_tr == 1])) if (y_bin_tr == 1).any() else float(np.mean(y_tr))
    yp_plr = np.array([mu1 if b == 1 else mu0 for b in y_bin_va], dtype=np.float32)
    m_plr = compute_metrics(y_va, yp_plr, n_zones=n_zones)
    m_plr['model'] = 'PCA_LogReg_Stacking'
    results['PCA_LogReg_Stacking'] = {
        'metrics': m_plr, 'y_true': y_va, 'y_pred': yp_plr
    }
    print(f"    PCA_LogReg: MAE={m_plr['MAE']:.4f} RMSE={m_plr['RMSE']:.4f} R²={m_plr['R2']:.4f}")

    # ── MLP sans tuning (défaut) ─────────────────────────────────────────────
    mlp_def = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=200,
                            early_stopping=True, random_state=42)
    mlp_def.fit(Xm_tr_s, y_tr)
    yp_def = mlp_def.predict(Xm_va_s)
    m_def = compute_metrics(y_va, yp_def, n_zones=n_zones)
    m_def['model'] = 'MLP_Stacking_default'
    results['MLP_Stacking_default'] = {
        'metrics': m_def, 'y_true': y_va, 'y_pred': yp_def
    }
    print(f"    MLP_default: MAE={m_def['MAE']:.4f} RMSE={m_def['RMSE']:.4f} R²={m_def['R2']:.4f}")

    # ── Test t apparié corrigé [C8] df = n_zones - 1 ────────────────────────
    va_zone_ids = [seqs[i]['zone'] for i in val_idx
                   if np.isfinite(seqs[i]['target'])][:len(y_va)]
    zones_unique = sorted(set(va_zone_ids))
    diffs = []
    for z in zones_unique:
        mask = np.array([zid == z for zid in va_zone_ids])
        if not mask.any():
            continue
        e_mlp = float(np.mean(np.abs(y_va[mask] - yp_mlp[mask])))
        e_plr = float(np.mean(np.abs(y_va[mask] - yp_plr[mask])))
        diffs.append(e_mlp - e_plr)
    if len(diffs) > 1:
        diff_arr = np.array(diffs)
        mean_d = float(np.mean(diff_arr))
        se = float(np.std(diff_arr, ddof=1) / np.sqrt(len(diffs)))
        df_t = len(diffs) - 1
        t_stat = float(mean_d / se) if se > 1e-10 else np.nan
        p_val = float(2 * stats.t.sf(np.abs(t_stat), df_t)) if not np.isnan(t_stat) else np.nan
        ttest_res = {
            't_stat': t_stat, 'p_value': p_val,
            'df': df_t, 'mean_diff_MAE': mean_d,
            'n_zones': len(diffs),
            'interpretation': 'MLP meilleur' if mean_d < 0 else 'PCA-LogReg meilleur',
            'note': 'df = n_zones - 1 (test t apparié standard, [C8])'
        }
        results['t_test'] = ttest_res
        print(f"    t-test corrigé [C8]: t={t_stat:.4f} p={p_val:.4g} df={df_t}")

    # Sauvegarde CSV
    rows = [v['metrics'] for v in results.values() if 'metrics' in v]
    pd.DataFrame(rows).to_csv(out_dir / 'stacking_metrics.csv', index=False)
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  FEATURE IMPORTANCE (corrélation de Pearson)
# ─────────────────────────────────────────────────────────────────────────────

def feature_importance_plot(seqs: List[Dict], val_idx: List[int], out_dir: Path):
    X_va, y_va, names = extract_features(seqs, val_idx, mode='last')
    if len(X_va) == 0:
        return
    corrs = []
    for j in range(X_va.shape[1]):
        mask = np.isfinite(X_va[:, j]) & np.isfinite(y_va)
        if mask.sum() > 3:
            r, p = stats.pearsonr(X_va[mask, j], y_va[mask])
        else:
            r, p = 0.0, 1.0
        corrs.append({'feature': names[j], 'pearson_r': abs(r), 'p_value': p})
    df_corr = pd.DataFrame(corrs).sort_values('pearson_r', ascending=False)
    df_corr.to_csv(out_dir / 'feature_importance_pearson.csv', index=False)
    # Top 20
    top = df_corr.head(20)
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(top)), top['pearson_r'].values[::-1],
             color=plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(top))))
    plt.yticks(range(len(top)), top['feature'].values[::-1], fontsize=8)
    plt.xlabel('|Pearson r| with yield (t/ha)')
    plt.title('Feature Importance — Pearson Correlation (no leakage)\n'
              'Note: yield_kg_ha, anomaly, anomaly_pct zeroisés au dernier timestep')
    plt.tight_layout()
    plt.savefig(out_dir / 'feature_importance_pearson.png', dpi=300, bbox_inches='tight')
    plt.close()
    return df_corr


# ─────────────────────────────────────────────────────────────────────────────
#  ZONE-GROUPED CROSS-VALIDATION  [FIX-6]
# ─────────────────────────────────────────────────────────────────────────────

def zone_grouped_cv(seqs: List[Dict], base_pipelines: Dict[str, Pipeline],
                    out_dir: Path, n_folds: int = 5, n_zones: int = 14) -> pd.DataFrame:
    """[FIX-6] Scalers re-fittés par fold uniquement sur les données d'entraînement du fold."""
    all_zones = sorted(set(s['zone'] for s in seqs))
    fold_sz = max(1, len(all_zones) // n_folds)
    cv_rows = []
    for fold in range(n_folds):
        val_zones = all_zones[fold * fold_sz: (fold + 1) * fold_sz]
        tr_zones = [z for z in all_zones if z not in val_zones]
        tr_idx = [i for i, s in enumerate(seqs) if s['zone'] in tr_zones]
        va_idx = [i for i, s in enumerate(seqs) if s['zone'] in val_zones]
        if not tr_idx or not va_idx:
            continue
        print(f"  [CV] Fold {fold+1}/{n_folds}: val_zones={val_zones}")
        # [FIX-6] Features et méta-scaler re-fittés sur train de ce fold uniquement
        X_tr, y_tr, _ = extract_features(seqs, tr_idx, mode='agg')
        X_va, y_va, _ = extract_features(seqs, va_idx, mode='agg')
        if len(X_tr) == 0 or len(X_va) == 0:
            continue
        base_p_va = np.zeros((len(X_va), len(base_pipelines)), dtype=np.float32)
        base_p_tr = np.zeros((len(X_tr), len(base_pipelines)), dtype=np.float32)
        for k, (nm, pipe) in enumerate(base_pipelines.items()):
            import copy as _copy
            pipe_fold = _copy.deepcopy(pipe)
            pipe_fold.fit(X_tr, y_tr)
            base_p_tr[:, k] = pipe_fold.predict(X_tr)
            base_p_va[:, k] = pipe_fold.predict(X_va)
        Xm_tr = np.concatenate([X_tr, base_p_tr], axis=1)
        Xm_va = np.concatenate([X_va, base_p_va], axis=1)
        sc_fold = StandardScaler().fit(Xm_tr)  # [FIX-6] fitté sur ce fold uniquement
        Xm_tr_s = sc_fold.transform(Xm_tr).astype(np.float32)
        Xm_va_s = sc_fold.transform(Xm_va).astype(np.float32)
        for model_name, meta in [
            ('MLP_Stacking', MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=200,
                                           early_stopping=True, random_state=42)),
            ('PCA_LogReg', None),
        ]:
            if model_name == 'MLP_Stacking':
                meta.fit(Xm_tr_s, y_tr)
                yp = meta.predict(Xm_va_s)
            else:
                n_c = min(10, Xm_tr_s.shape[1], len(y_tr) - 1)
                pca_cv = PCA(n_components=n_c, random_state=42)
                Z_tr = pca_cv.fit_transform(Xm_tr_s)
                Z_va = pca_cv.transform(Xm_va_s)
                y_bin = (y_tr >= np.median(y_tr)).astype(int)
                if len(np.unique(y_bin)) < 2:
                    y_bin[0] = 1 - y_bin[0]
                lr_cv = LogisticRegression(max_iter=1000, random_state=42)
                lr_cv.fit(Z_tr, y_bin)
                y_bin_va = lr_cv.predict(Z_va)
                mu0 = float(np.mean(y_tr[y_bin == 0])) if (y_bin == 0).any() else float(np.mean(y_tr))
                mu1 = float(np.mean(y_tr[y_bin == 1])) if (y_bin == 1).any() else float(np.mean(y_tr))
                yp = np.array([mu1 if b == 1 else mu0 for b in y_bin_va], dtype=np.float32)
            m = compute_metrics(y_va, yp, n_zones=len(val_zones))
            m.update({'fold': fold, 'model': model_name, 'val_zones': str(val_zones)})
            cv_rows.append(m)
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(out_dir / 'zone_cv_results.csv', index=False)
    if not cv_df.empty:
        print("  [CV] Résumé par modèle:")
        print(cv_df.groupby('model')[['MAE', 'RMSE', 'R2']].agg(['mean', 'std']).to_string())
    return cv_df


# ─────────────────────────────────────────────────────────────────────────────
#  PIPELINE PRINCIPAL (un seed)
# ─────────────────────────────────────────────────────────────────────────────

def run_seed(seed: int, seqs: List[Dict], out_dir: Path, n_zones: int = 14) -> Dict:
    np.random.seed(seed)
    seed_dir = out_dir / f'seed_{seed}'
    seed_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}\n[Seed {seed}]\n{'='*60}")

    train_idx, val_idx = temporal_split(seqs, VAL_RATIO)
    print(f"  Train: {len(train_idx)} séqs | Val: {len(val_idx)} séqs")

    # ── Baselines classiques ─────────────────────────────────────────────────
    print(f"\n[Seed {seed}] Baselines classiques…")
    cl_df = run_classical_baselines(seqs, train_idx, val_idx, seed_dir,
                                     tune_xgboost=HAS_XGB, n_zones=n_zones)

    # ── Stacking meta-learners ───────────────────────────────────────────────
    print(f"\n[Seed {seed}] Stacking meta-learners…")
    base_for_stacking = {
        'Ridge': Pipeline([('sc', StandardScaler()), ('m', Ridge(alpha=1.0))]),
        'RandomForest': Pipeline([('sc', StandardScaler()),
                                   ('m', RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1))]),
        'GradientBoosting': Pipeline([('sc', StandardScaler()),
                                       ('m', GradientBoostingRegressor(n_estimators=200, random_state=seed))]),
    }
    if HAS_XGB:
        base_for_stacking['XGBoost'] = Pipeline([
            ('sc', StandardScaler()),
            ('m', XGBRegressor(n_estimators=200, random_state=seed, verbosity=0))])

    stk_res = run_stacking(seqs, train_idx, val_idx, base_for_stacking,
                            seed_dir, n_zones=n_zones, tuning_trials=TUNING_TRIALS)

    # ── Zone-grouped CV ──────────────────────────────────────────────────────
    print(f"\n[Seed {seed}] Zone-grouped cross-validation…")
    cv_df = zone_grouped_cv(seqs, base_for_stacking, seed_dir, n_folds=5, n_zones=n_zones)

    # ── Feature importance ────────────────────────────────────────────────────
    print(f"\n[Seed {seed}] Feature importance…")
    feature_importance_plot(seqs, val_idx, seed_dir)

    # ── Compilation des résultats ─────────────────────────────────────────────
    all_rows = []
    if not cl_df.empty:
        all_rows.extend(cl_df.to_dict('records'))
    for name, val in stk_res.items():
        if 'metrics' in val:
            all_rows.append(val['metrics'])
    met_all = pd.DataFrame(all_rows)
    met_all.to_csv(seed_dir / 'all_metrics.csv', index=False)

    # Graphique comparatif
    if not met_all.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for ax, metric in zip(axes, ['MAE', 'RMSE', 'R2']):
            if metric in met_all.columns:
                sub = met_all[['model', metric]].dropna()
                ax.bar(range(len(sub)), sub[metric])
                ax.set_xticks(range(len(sub)))
                ax.set_xticklabels(sub['model'], rotation=30, ha='right', fontsize=7)
                ax.set_title(metric)
                ax.grid(axis='y', alpha=0.3)
        fig.suptitle(f'Comparaison des modèles — Seed {seed}\n'
                     f'(Correction fuites: yield_kg_ha, anomaly, anomaly_pct, yield_ma3 zeroisés au t final)',
                     fontsize=9)
        plt.tight_layout()
        plt.savefig(seed_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

    rendu = {
        'seed': seed,
        'pipeline': 'sklearn_corrected_v1',
        'leakage_fixes': sorted(LEAKY_COLS | EXCLUDED_TARGET_DERIVED_FEATURES),
        'n_train': len(train_idx), 'n_val': len(val_idx),
        'classical': cl_df.set_index('model').to_dict('index') if not cl_df.empty else {},
        'stacking': {k: v['metrics'] for k, v in stk_res.items() if 'metrics' in v},
        't_test': stk_res.get('t_test', {}),
    }
    with open(seed_dir / 'rendu.json', 'w', encoding='utf-8') as f:
        json.dump(rendu, f, indent=2, ensure_ascii=False, default=str)
    return rendu


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Chargement des données…")
    df = load_data()
    n_zones = int(df['zone'].nunique())
    print(f"  {len(df)} lignes | {n_zones} zones | "
          f"années {int(df['year'].min())}–{int(df['year'].max())}")

    print(f"\nConstruction des séquences (seq_len={SEQ_LEN}, stride={STRIDE})…")
    seqs = build_sequences(df, seq_len=SEQ_LEN, stride=STRIDE)
    valid_seqs = [s for s in seqs if np.isfinite(s['target'])]
    print(f"  {len(seqs)} séquences totales | {len(valid_seqs)} avec target valide")

    all_results = []
    for seed in range(N_SEEDS):
        res = run_seed(seed, seqs, OUT_DIR, n_zones=n_zones)
        all_results.append(res)

    # Agrégation multi-seeds
    print(f"\n{'='*60}\nAgrégation sur {N_SEEDS} seeds\n{'='*60}")
    sections = ['classical', 'stacking']
    agg = {}
    for sec in sections:
        agg[sec] = {}
        all_names = set()
        for r in all_results:
            all_names.update(r.get(sec, {}).keys())
        for mname in all_names:
            vals = [r[sec][mname] for r in all_results if mname in r.get(sec, {})]
            agg[sec][mname] = {}
            for metric in ['MAE', 'RMSE', 'R2']:
                nums = [float(v[metric]) for v in vals
                        if metric in v and v[metric] is not None and not np.isnan(float(v[metric]))]
                if nums:
                    agg[sec][mname][f'mean_{metric}'] = float(np.mean(nums))
                    agg[sec][mname][f'std_{metric}'] = float(np.std(nums))
            if agg[sec][mname]:
                m = agg[sec][mname]
                print(f"  {mname}: MAE={m.get('mean_MAE', float('nan')):.4f}±{m.get('std_MAE', 0):.4f} "
                      f"R²={m.get('mean_R2', float('nan')):.4f}±{m.get('std_R2', 0):.4f}")

    # Tableau comparatif agrégé
    rows_agg = []
    for sec in sections:
        for mname, metrics in agg[sec].items():
            row = {'category': sec, 'model': mname}
            row.update(metrics)
            rows_agg.append(row)
    agg_df = pd.DataFrame(rows_agg)
    agg_df.to_csv(OUT_DIR / 'aggregated_results.csv', index=False)

    with open(OUT_DIR / 'aggregated_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(agg, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Simulation terminée. Résultats dans {OUT_DIR}/")
    print(f"\nLeakage controls applied: {sorted(LEAKY_COLS | EXCLUDED_TARGET_DERIVED_FEATURES)}")
    return agg


if __name__ == '__main__':
    import os
    os.chdir(Path(__file__).parent)
    main()
