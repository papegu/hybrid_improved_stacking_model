import argparse
import copy
import hashlib
import hmac
import json
import random
import secrets
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    HAS_SK_ENSEMBLE = True
except ImportError:
    HAS_SK_ENSEMBLE = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

matplotlib.rcParams['font.family'] = 'Arial'
matplotlib.rcParams['font.size'] = 10
warnings.filterwarnings("ignore")


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    ap = argparse.ArgumentParser(description="Geocarto revision pipeline")
    ap.add_argument("--out-patches", type=str, default="outputs")
    ap.add_argument("--yields-csv", type=str, default="processed/complete_dataset.csv")
    ap.add_argument("--synthetic-by-region-dir", type=str, default="synthetic/by_region")
    ap.add_argument("--synthetic-total-csv", type=str, default="synthetic/senegal_mil_yields_2000_2020.csv")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--temporal-layers", type=int, default=1)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--run-ablation", action="store_true")
    ap.add_argument("--run-tuning", action="store_true")
    ap.add_argument("--run-lag-ablation", action="store_true")
    ap.add_argument("--tuning-trials", type=int, default=20)
    ap.add_argument("--run-dyn-cv", action="store_true")
    ap.add_argument("--dyn-cv-folds", type=int, default=5)
    ap.add_argument("--dyn-cv-epochs", type=int, default=20)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--timesnet-top-k", type=int, default=3)
    ap.add_argument("--timesnet-channels", type=int, default=64)
    ap.add_argument("--fedformer-modes", type=int, default=0)
    ap.add_argument("--timemixer-scales", type=int, default=2)
    ap.add_argument("--stacking-mode", type=str, default="both",
                    choices=["mlp", "pca_logreg", "both"])
    ap.add_argument("--tune-xgboost", action="store_true")
    ap.add_argument("--drop-lag-yield", action="store_true")
    ap.add_argument("--enable-provenance", action="store_true")
    return ap.parse_args()


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def create_region_yield_blockchain(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (_, r) in enumerate(df.iterrows(), start=1):
        payload = json.dumps({
            "zone": str(r.get("zone")),
            "year": int(r.get("year")) if pd.notna(r.get("year")) else None
        }, sort_keys=True).encode("utf-8")
        digest = _sha256(payload)
        secret = secrets.token_hex(16)
        sig = hmac.new(secret.encode(), digest.encode(), hashlib.sha256).hexdigest()
        rows.append({
            "block_no": i,
            "zone": r.get("zone"),
            "year": r.get("year"),
            "data_hash": digest,
            "signature": sig
        })
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "blockchain_records_tab.csv", index=False)
    return out


def _standardize_yield_col(df: pd.DataFrame) -> pd.DataFrame:
    if 'yield' in df.columns:
        return df
    for cand in ['yield_kg_ha', 'yield_t_ha', 'rendement', 'Yield', 'Rendement']:
        if cand in df.columns:
            df['yield'] = (pd.to_numeric(df[cand], errors='coerce') / 1000.0
                           if cand == 'yield_kg_ha'
                           else pd.to_numeric(df[cand], errors='coerce'))
            return df
    df['yield'] = np.nan
    return df


def load_tabular(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path.as_posix())
    cols = set(df.columns)
    zone_col = next((c for c in ['zone', 'region', 'region_id', 'region_name', 'Zone', 'Region'] if c in cols), None)
    if zone_col != 'zone':
        df['zone'] = df[zone_col]
    date_col = next((c for c in ['date', 'Date', 'DATE'] if c in cols), None)
    year_col = next((c for c in ['year', 'Year', 'YEAR'] if c in cols), None)
    if date_col is None:
        df['date'] = pd.to_datetime(df[year_col].astype(int).astype(str) + '-12-31', errors='coerce')
    else:
        df['date'] = pd.to_datetime(df[date_col], errors='coerce')
    df = _standardize_yield_col(df)
    return df


class TabSeqDataset(Dataset):
    LEAKY_AT_LAST_STEP = {'yield_kg_ha', 'yield_t_ha', 'anomaly', 'anomaly_pct', 'yield_ma3'}

    def __init__(self, tab_df: pd.DataFrame, seq_len: int, stride: Optional[int] = None,
                 excluded_features: Optional[Set[str]] = None):
        self.seq_len = int(seq_len)
        self.stride = stride if stride is not None else seq_len
        self.tab_df = tab_df.copy()
        excluded_features = excluded_features or set()

        if 'year' not in self.tab_df.columns:
            self.tab_df['year'] = pd.to_datetime(self.tab_df['date']).dt.year

        base_cols = {'zone', 'date', 'yield'}
        self.tab_cols = [
            c for c in self.tab_df.columns
            if c not in base_cols
            and c not in excluded_features
            and pd.api.types.is_numeric_dtype(self.tab_df[c])
        ]

        self._leaky_col_indices = [i for i, c in enumerate(self.tab_cols) if c in self.LEAKY_AT_LAST_STEP]

        self.groups = {}
        for z, g in self.tab_df.groupby('zone'):
            gg = g.sort_values('date').reset_index(drop=True)
            self.groups[z] = gg

        self.index = []
        for z, g in self.groups.items():
            n = len(g)
            for s in range(0, max(0, n - self.seq_len + 1), self.stride):
                seq_years = g['year'].iloc[s:s + self.seq_len].tolist()
                end_year = seq_years[-1]
                self.index.append((z, s, end_year, seq_years))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        z, s, end_year, seq_years = self.index[idx]
        g = self.groups[z].iloc[s:s+self.seq_len]
        tab = g[self.tab_cols].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
        if self._leaky_col_indices:
            tab[-1, self._leaky_col_indices] = 0.0
        y = pd.to_numeric(g['yield'], errors='coerce').astype(np.float32).to_numpy()
        return {
            "tabular": torch.from_numpy(tab),
            "yield": torch.from_numpy(y),
            "zone": z,
            "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in g["date"].tolist()],
            "end_year": end_year,
            "seq_years": seq_years
        }


def split_temporal_by_zone(dataset: TabSeqDataset, split_ratio: float = 0.2):
    train_idx, val_idx = [], []
    zone_samples = {}
    for idx, (z, _, end_year, _) in enumerate(dataset.index):
        zone_samples.setdefault(z, []).append((end_year, idx))

    for z, pairs in zone_samples.items():
        pairs.sort(key=lambda x: x[0])
        years = [y for y, _ in pairs]
        n_train = max(1, int((1.0 - split_ratio) * len(pairs)))
        if n_train >= len(pairs):
            train_idx.extend([i for _, i in pairs])
            continue
        cutoff_year = years[n_train]
        for yr, idx in pairs:
            if yr < cutoff_year:
                train_idx.append(idx)
            else:
                val_idx.append(idx)
    return np.array(train_idx, dtype=int), np.array(val_idx, dtype=int)


def export_sample_accounting(tab_df, dataset, train_idx, val_idx, out_dir: Path):
    rows = [
        {"stage": "raw_zone_year_observations", "count": int(len(tab_df))},
        {"stage": "n_regions", "count": int(tab_df['zone'].nunique())},
        {"stage": "n_years", "count": int(tab_df['year'].nunique())},
        {"stage": "constructed_windows_total", "count": int(len(dataset))},
        {"stage": "constructed_windows_train", "count": int(len(train_idx))},
        {"stage": "constructed_windows_validation", "count": int(len(val_idx))},
        {"stage": "seq_len", "count": int(dataset.seq_len)},
        {"stage": "stride", "count": int(dataset.stride)},
    ]
    pd.DataFrame(rows).to_csv(out_dir / "sample_accounting.csv", index=False)
    with open(out_dir / "sample_accounting.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


def fit_scalers(dataset: TabSeqDataset, train_idx: np.ndarray):
    tabs, y_last = [], []
    for i in train_idx:
        s = dataset[int(i)]
        tabs.append(s["tabular"].numpy())
        y = s["yield"].numpy()
        if y.size > 0 and np.isfinite(y[-1]):
            y_last.append(float(y[-1]))
    tab_scaler = StandardScaler().fit(np.concatenate(tabs, axis=0)) if tabs else None
    yield_scaler = StandardScaler().fit(np.array(y_last).reshape(-1, 1)) if y_last else None
    return tab_scaler, yield_scaler


def bootstrap_metrics_ci(y_true, y_pred, n_boot=2000, alpha=0.05, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    maes, rmses, r2s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        maes.append(mean_absolute_error(yt, yp))
        rmses.append(np.sqrt(mean_squared_error(yt, yp)))
        r2s.append(r2_score(yt, yp))

    def ci(arr):
        return float(np.quantile(arr, alpha / 2)), float(np.quantile(arr, 1 - alpha / 2))

    return {
        "MAE_ci_low": ci(maes)[0], "MAE_ci_high": ci(maes)[1],
        "RMSE_ci_low": ci(rmses)[0], "RMSE_ci_high": ci(rmses)[1],
        "R2_ci_low": ci(r2s)[0], "R2_ci_high": ci(r2s)[1],
    }


def metrics_perf(y_true, y_pred, n_zones=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    out = {"MAE": mae, "RMSE": rmse, "R2": r2}
    out.update(bootstrap_metrics_ci(y_true, y_pred))
    if n_zones is not None and n_zones > 1:
        n = len(y_true)
        out["R2_adjusted"] = float(1 - (1 - r2) * (n - 1) / max(1, n - n_zones - 1))
    return out


def evaluate_classical_baselines(dataset, train_idx, val_idx, yield_scaler, out_dir, tune_xgboost=False):
    def extract(indices):
        X, y = [], []
        for idx in indices:
            s = dataset[int(idx)]
            X.append(s["tabular"].numpy()[-1].copy())
            yt = float(s["yield"].numpy()[-1])
            y.append(yt)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    X_train, y_train = extract(train_idx)
    X_val, y_val = extract(val_idx)

    models = {
        "LinearRegression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    }

    if HAS_SK_ENSEMBLE:
        models["RandomForest"] = Pipeline([("scaler", StandardScaler()), ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))])
        models["GradientBoosting"] = Pipeline([("scaler", StandardScaler()), ("model", GradientBoostingRegressor(random_state=42))])

    if HAS_XGB:
        models["XGBoost_default"] = Pipeline([("scaler", StandardScaler()), ("model", XGBRegressor(n_estimators=100, random_state=42, verbosity=0))])

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        m = metrics_perf(y_val, y_pred, n_zones=dataset.tab_df["zone"].nunique())
        m["model"] = name
        rows.append(m)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "classical_baselines_metrics.csv", index=False)
    return df


def run_lag_ablation(tab_df: pd.DataFrame, args, out_dir: Path):
    rows = []
    for drop_lag in [False, True]:
        excluded = {"yield_lag1", "yield_lag2"} if drop_lag else set()
        dataset = TabSeqDataset(tab_df, seq_len=args.seq_len, stride=args.seq_len, excluded_features=excluded)
        train_idx, val_idx = split_temporal_by_zone(dataset, split_ratio=0.2)
        _, yield_scaler = fit_scalers(dataset, train_idx)
        res = evaluate_classical_baselines(dataset, train_idx, val_idx, yield_scaler, out_dir, tune_xgboost=args.tune_xgboost)
        if not res.empty:
            res["feature_set"] = "no_lag_yield" if drop_lag else "full"
            rows.append(res)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out_dir / "lag_ablation_results.csv", index=False)


def run_single_seed(seed, args, device, out_dir: Path):
    set_global_seed(seed)
    reports_dir = out_dir / f"seed_{seed}"
    reports_dir.mkdir(parents=True, exist_ok=True)

    tab_df = load_tabular(Path(args.yields_csv))
    tab_df["year"] = tab_df["date"].dt.year

    if args.enable_provenance:
        create_region_yield_blockchain(tab_df, reports_dir)

    excluded = {"yield_lag1", "yield_lag2"} if args.drop_lag_yield else set()
    dataset = TabSeqDataset(tab_df, seq_len=args.seq_len, stride=args.seq_len, excluded_features=excluded)
    train_idx, val_idx = split_temporal_by_zone(dataset, split_ratio=0.2)

    export_sample_accounting(tab_df, dataset, train_idx, val_idx, reports_dir)

    _, yield_scaler = fit_scalers(dataset, train_idx)
    classical = evaluate_classical_baselines(dataset, train_idx, val_idx, yield_scaler, reports_dir, tune_xgboost=args.tune_xgboost)

    if args.run_lag_ablation:
        run_lag_ablation(tab_df, args, reports_dir)

    return {"classical_baselines": classical.to_dict("records") if not classical.empty else []}


def main():
    args = parse_args()
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out_patches)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for seed in range(args.n_seeds):
        res = run_single_seed(seed, args, device, out_dir)
        all_results.append(res)

    with open(out_dir / "geocarto_revision_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()