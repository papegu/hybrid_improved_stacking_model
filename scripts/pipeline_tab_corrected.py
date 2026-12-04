#!/usr/bin/env python
"""
Tab-only pipeline: TimesNet + FEDformerLite + TimeMixer + MLP / PCA-LogReg stacking.

Corrected version. Main changes w.r.t. the previous script:
  1. No many-to-many merge: the "synthetic" yield files are NOT merged into the model
     table any more (they are copies/aggregates of the target). They are only audited
     (audit_supplementary) and the row count is asserted to be unchanged.
  2. Target-derived columns (yield_*, baseline_yield, anomaly*, good_year_indicator,
     region_yield_synth, national_yield*) and identifiers (region_id, year) are excluded
     from the model inputs. good_year_indicator is only used as auxiliary target.
  3. Base-model metrics are computed on the VALIDATION sequences with correctly scaled
     inputs (the old evaluate_base_models fed unscaled data and inverse-transformed
     unscaled targets, and evaluated on train+val together).
  4. Paired t-test: df = n_zones - 1 (was n - 2); sign of the interpretation fixed.
  5. Adjusted R2 uses n = number of samples and p = number of predictors (was n_zones, p = 1).
  6. Zone-grouped CV: all zones are used (np.array_split), scalers are re-fitted per fold,
     early stopping uses an inner temporal split of the TRAINING zones only.
  7. Stacking MLP trained with mini-batches and without epoch selection on validation.
  8. Zone-mean baseline added; sample_size_report.json written (numbers for Section 3.1).
  9. Pruning is evaluated on validation data only. Dead code removed.
 10. Blockchain provenance layer is optional (--blockchain); it never affects predictions.
"""
import argparse
import copy
import hashlib
import hmac
import json
import logging
import random
import secrets
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['axes.titlesize'] = 12
matplotlib.rcParams['axes.labelsize'] = 11
matplotlib.rcParams['xtick.labelsize'] = 9
matplotlib.rcParams['ytick.labelsize'] = 9
matplotlib.rcParams['legend.fontsize'] = 9

warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`",
    module="sklearn.utils.parallel",
)

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
    XGBOOST_IMPORT_ERROR = None
except (ImportError, OSError) as exc:
    XGBOOST_AVAILABLE = False
    XGBOOST_IMPORT_ERROR = str(exc)
# Columns that must never be model inputs
NON_FEATURE_EXACT = {"zone", "date", "year", "region_id", "region", "region_name"}
TARGET_DERIVED_PREFIX = ("yield", "rendement", "anomaly", "baseline", "good_year_indicator",
                         "region_yield", "national_yield")


def is_target_derived(col: str) -> bool:
    return col.lower().startswith(TARGET_DERIVED_PREFIX)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ── Arguments ───────────────────────────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(
        description="Tab-only pipeline: TimesNet + FEDformerLite + TimeMixer + MLP/PCA-LogReg stacking")
    ap.add_argument("--out-patches", type=str, default="outputs")
    ap.add_argument("--yields-csv", type=str, default="processed/complete_dataset.csv")
    ap.add_argument("--synthetic-by-region-dir", type=str, default="synthetic/by_region")
    ap.add_argument("--synthetic-total-csv", type=str,
                    default="synthetic/senegal_mil_yields_2000_2020.csv")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=4)
    ap.add_argument("--stride", type=int, default=0, help="0 = seq_len (non-overlapping)")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--temporal-layers", type=int, default=1)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-ablation", action="store_true")
    ap.add_argument("--run-tuning", action="store_true")
    ap.add_argument("--tuning-trials", type=int, default=5)
    ap.add_argument("--run-pruning", action="store_true")
    ap.add_argument("--run-dyn-cv", action="store_true",
                    help="zone-grouped CV (use --dyn-cv-folds 14 for leave-one-zone-out)")
    ap.add_argument("--dyn-cv-folds", type=int, default=5)
    ap.add_argument("--dyn-cv-epochs", type=int, default=30)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--blockchain", action="store_true",
                    help="optional provenance layer (does not affect predictions)")
    ap.add_argument("--timesnet-top-k", type=int, default=3)
    ap.add_argument("--timesnet-channels", type=int, default=64)
    ap.add_argument("--fedformer-modes", type=int, default=0)
    ap.add_argument("--timemixer-scales", type=int, default=2)
    ap.add_argument("--stacking-mode", type=str, default="mlp",
                    choices=["mlp", "pca_logreg", "both"])
    return ap.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _standardize_yield_col(df: pd.DataFrame) -> pd.DataFrame:
    if 'yield' in df.columns:
        return df
    for cand in ['yield_kg_ha', 'yield_t_ha', 'rendement', 'Yield', 'Rendement']:
        if cand in df.columns:
            v = pd.to_numeric(df[cand], errors='coerce')
            df['yield'] = v / 1000.0 if cand == 'yield_kg_ha' else v
            return df
    df['yield'] = np.nan
    return df


def load_tabular(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Tabular CSV not found: {csv_path}")
    df = pd.read_csv(csv_path.as_posix())
    cols = set(df.columns)
    zone_col = next((c for c in ['zone', 'region', 'region_id', 'region_name', 'Zone', 'Region']
                     if c in cols), None)
    if zone_col is None:
        raise ValueError("CSV must include a zone/region column")
    if zone_col != 'zone':
        df['zone'] = df[zone_col]
    date_col = next((c for c in ['date', 'Date', 'DATE'] if c in cols), None)
    year_col = next((c for c in ['year', 'Year', 'YEAR'] if c in cols), None)
    if date_col is None and year_col is None:
        raise ValueError("CSV must include 'date' or 'year' column")
    if date_col is None:
        df['date'] = pd.to_datetime(df[year_col].astype(int).astype(str) + '-12-31', errors='coerce')
    else:
        df['date'] = pd.to_datetime(df[date_col], errors='coerce')
    return _standardize_yield_col(df)


def load_synth_by_region(dir_path: Path) -> pd.DataFrame:
    """One row per (zone, year): duplicates are averaged so the key is unique."""
    rows = []
    if not dir_path.exists():
        return pd.DataFrame()
    for p in dir_path.rglob('*.csv'):
        try:
            df = pd.read_csv(p.as_posix())
        except Exception:
            continue
        cols = set(df.columns)
        zone_col = next((c for c in ['zone', 'region', 'region_id', 'region_name', 'Zone', 'Region']
                         if c in cols), None)
        zone_name = str(df[zone_col].iloc[0]).strip() if zone_col and len(df) > 0 else p.stem
        yr_col = next((c for c in ['year', 'Year', 'YEAR'] if c in cols), None)
        if yr_col is None and 'date' in cols:
            df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year
            yr_col = 'year'
        if yr_col is None:
            continue
        df = _standardize_yield_col(df)
        dd = df[[yr_col, 'yield']].copy()
        dd.columns = ['year', 'yield']
        dd['zone'] = zone_name
        rows.append(dd)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out.groupby(['zone', 'year'], as_index=False)['yield'].mean()


def load_national_total(csv_path: Path) -> pd.DataFrame:
    """One row per year (mean over regions if the file is per-region)."""
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path.as_posix())
    yr_col = next((c for c in ['year', 'Year', 'YEAR'] if c in df.columns), None)
    if yr_col is None and 'date' in df.columns:
        df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year
        yr_col = 'year'
    if yr_col is None:
        return pd.DataFrame()
    df = _standardize_yield_col(df)
    out = df[[yr_col, 'yield']].copy()
    out.columns = ['year', 'national_yield']
    return out.groupby('year', as_index=False)['national_yield'].mean()


def audit_supplementary(tab_df: pd.DataFrame, synth_reg: pd.DataFrame,
                        synth_nat: pd.DataFrame, out_dir: Path) -> Dict:
    """Documents how close the supplementary yield series are to the target.
    They are NOT merged into the model table."""
    rep: Dict[str, Dict] = {}
    base = tab_df[['zone', 'year', 'yield']]
    if not synth_reg.empty:
        m = base.merge(synth_reg.rename(columns={'yield': 'region_yield_synth'}),
                       on=['zone', 'year'], how='left', validate='1:1')
        d = (m['yield'] - m['region_yield_synth']).abs()
        rep['region_yield_synth'] = {
            'max_abs_diff_vs_yield': float(d.max()),
            'pearson_r_vs_yield': float(m[['yield', 'region_yield_synth']].corr().iloc[0, 1]),
            'n_missing': int(m['region_yield_synth'].isna().sum()),
        }
    if not synth_nat.empty:
        m = base.merge(synth_nat, on='year', how='left', validate='m:1')
        rep['national_yield_mean_of_regions'] = {
            'pearson_r_vs_yield': float(m[['yield', 'national_yield']].corr().iloc[0, 1]),
            'n_missing': int(m['national_yield'].isna().sum()),
        }
    (out_dir / 'supplementary_yield_audit.json').write_text(json.dumps(rep, indent=2))
    for k, v in rep.items():
        print(f"  [Audit] {k}: {v}")
    return rep


# ── Optional blockchain provenance layer (does NOT affect predictions) ──────────
def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _ensure_owner_registry(out_dir: Path, zones: List[str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    reg_path = out_dir / "owners_registry.json"
    registry = {}
    if reg_path.exists():
        try:
            registry = json.loads(reg_path.read_text(encoding='utf-8'))
        except Exception:
            registry = {}
    for z in zones:
        if z not in registry:
            registry[z] = {"owner_id": str(uuid.uuid4()), "name": f"Owner-{z}",
                           "email": f"{z.lower()}@example.org", "org": "OrgAgri",
                           "secret": secrets.token_hex(32)}
    reg_path.write_text(json.dumps(registry, indent=2), encoding='utf-8')
    return reg_path


def create_region_yield_blockchain(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    zones = sorted(df['zone'].dropna().unique().tolist())
    registry = json.loads(_ensure_owner_registry(out_dir, zones).read_text(encoding='utf-8'))
    num_cols = [c for c in df.columns if c not in ['zone', 'date', 'year']
                and pd.api.types.is_numeric_dtype(df[c])]
    records = []
    for block_no, ((z, yr), g) in enumerate(df.groupby(['zone', 'year'], dropna=True), start=1):
        agg = g[num_cols].mean(numeric_only=True)
        indices = {k: float(v) for k, v in agg.items() if np.isfinite(v)}
        can_df = pd.DataFrame([{'zone': z, 'year': int(yr), **indices}])
        h = _sha256(can_df.to_csv(index=False).encode('utf-8'))
        owner = registry.get(z)
        secret = bytes.fromhex(owner['secret']) if owner else secrets.token_bytes(32)
        records.append({
            'tx_id': str(uuid.uuid4()), 'block_no': block_no, 'data_hash': h,
            'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
            'sensor_or_sat_id': 'TAB-' + uuid.uuid4().hex[:12],
            'owner_id': owner['owner_id'] if owner else '', 'zone': z,
            'data_type': 'TabAnnual', 'year': int(yr), 'indices_json': indices,
            'signature': hmac.new(secret, h.encode('utf-8'), hashlib.sha256).hexdigest(),
        })
    df_rec = pd.DataFrame(records)
    if not df_rec.empty:
        df_rec.to_csv((out_dir / 'blockchain_records_tab.csv').as_posix(), index=False)
        (out_dir / 'blockchain_records_tab.json').write_text(
            json.dumps(records, indent=2), encoding='utf-8')
    return df_rec

'''
# ═══════════════════════════════════════════════════════════════════════════════
#  DATASET, TEMPORAL SPLIT, LEAKAGE CHECKS
# ═══════════════════════════════════════════════════════════════════════════════

class TabSeqDataset(Dataset):
    """Windows of length seq_len per zone; label = yield of the last year of the window."""

    def __init__(self, tab_df: pd.DataFrame, seq_len: int, stride: Optional[int] = None):
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride else self.seq_len
        self.tab_df = tab_df.copy()
        num_cols = [c for c in self.tab_df.columns
                    if pd.api.types.is_numeric_dtype(self.tab_df[c])]
        self.excluded_cols: List[str] = [c for c in num_cols
                                         if c.lower() in NON_FEATURE_EXACT or is_target_derived(c)]
        self.tab_cols: List[str] = [c for c in num_cols if c not in self.excluded_cols]
        self.good_year_col: Optional[str] = next(
            (c for c in num_cols if 'good_year_indicator' in c.lower()), None)
        self.groups: Dict[str, pd.DataFrame] = {
            z: g.sort_values('date').reset_index(drop=True)
            for z, g in self.tab_df.groupby('zone')}
        self.index: List[Tuple[str, int, int, List[int]]] = []  # (zone, start, end_year, years)
        for z, g in self.groups.items():
            n = len(g)
            for s in range(0, max(0, n - self.seq_len + 1), self.stride):
                yrs = [int(y) for y in g.iloc[s:s + self.seq_len]['year'].tolist()]
                self.index.append((z, s, yrs[-1], yrs))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int):
        z, s, end_year, seq_years = self.index[idx]
        g = self.groups[z].iloc[s:s + self.seq_len]
        tab = g[self.tab_cols].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
        y = pd.to_numeric(g['yield'], errors='coerce').to_numpy(dtype=np.float32)
        if self.good_year_col is not None:
            gy = pd.to_numeric(g[self.good_year_col], errors='coerce').to_numpy(dtype=np.float32)
        else:
            gy = np.full(len(g), np.nan, dtype=np.float32)
        dates = [pd.Timestamp(d).strftime('%Y-%m-%d') for d in g['date']]
        return {'tabular': torch.from_numpy(tab), 'yield': torch.from_numpy(y),
                'good_year': torch.from_numpy(gy), 'zone': z, 'dates': dates,
                'end_year': end_year, 'seq_years': seq_years}


def split_temporal_by_zone(dataset: TabSeqDataset, split_ratio: float = 0.2,
                           subset: Optional[np.ndarray] = None,
                           verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Per zone, the latest sequences go to validation (strictly later than all training ones)."""
    candidates = range(len(dataset)) if subset is None else [int(i) for i in subset]
    zone_samples: Dict[str, List[Tuple[int, int]]] = {}
    for idx in candidates:
        z, _, end_year, _ = dataset.index[idx]
        zone_samples.setdefault(z, []).append((end_year, idx))
    tr, va = [], []
    for z, pairs in zone_samples.items():
        pairs.sort(key=lambda x: x[0])
        n_train = int((1.0 - split_ratio) * len(pairs))
        if n_train == 0 or n_train == len(pairs):
            tr.extend(i for _, i in pairs)
            continue
        tr.extend(i for _, i in pairs[:n_train])
        va.extend(i for _, i in pairs[n_train:])
    if verbose:
        print(f"  Temporal split by zone: {len(tr)} train / {len(va)} val sequences")
    return np.array(tr, dtype=int), np.array(va, dtype=int)


def verify_no_data_leakage(dataset: TabSeqDataset, train_idx: np.ndarray,
                           val_idx: np.ndarray, out_dir: Path) -> List[Dict]:
    """Per zone: every validation window is later than every training window and the
    sets of calendar years covered by train and val windows are disjoint."""
    violations = []
    for z in dataset.groups:
        tr = [i for i in train_idx if dataset.index[i][0] == z]
        va = [i for i in val_idx if dataset.index[i][0] == z]
        if not tr or not va:
            continue
        tr_years = {y for i in tr for y in dataset.index[i][3]}
        va_years = {y for i in va for y in dataset.index[i][3]}
        overlap = sorted(tr_years & va_years)
        if max(dataset.index[i][2] for i in tr) >= min(dataset.index[i][2] for i in va) or overlap:
            violations.append({'zone': z, 'overlap_years': overlap})
    if violations:
        print(f"  WARNING: temporal leakage in {len(violations)} zone(s): {violations[:3]} ...")
    else:
        print("  No temporal leakage detected (train/val windows disjoint and ordered).")
    (out_dir / 'data_leakage_report.json').write_text(
        json.dumps(violations if violations else {"status": "OK"}, indent=2, default=_json_default))
    return violations

 '''

# ═══════════════════════════════════════════════════════════════════════════════
# DATASET, TEMPORAL SPLIT, LEAKAGE CHECKS
# Aligned with Sections 6, 7.2 and Appendix A
# ═══════════════════════════════════════════════════════════════════════════════

# Five target-derived variables identified in Appendix A.5.
# Historical values are retained only if their computation is causal.
# Their values at the prediction timestep are set to zero.
TARGET_LEAKAGE_LAST_STEP = {
    "yield_kg_ha",
    "yield_t_ha",
    "anomaly",
    "anomaly_pct",
    "yield_ma3",
}

# Variables that must never be used as model predictors.
# They can still be retained as metadata or auxiliary labels.
ALWAYS_EXCLUDE_FROM_FEATURES = {
    "yield",
    "good_year_indicator",
    "drought_indicator",
    "national_yield",
    "region_yield",
    "baseline_yield",
    "anomaly",
    "anomaly_pct",
    "yield_ma3",
}

# Only raw past yields and lag columns verified against chronological
# within-zone shifts are permitted; unverified derived summaries are excluded.
CAUSAL_HISTORICAL_FEATURES = {
    "yield_kg_ha",
    "yield_t_ha",
    "yield_lag1",
    "yield_lag2",
}


class TabSeqDataset(Dataset):
    """
    Creates non-overlapping temporal windows for each zone.

    Input:
        T consecutive annual observations per zone.

    Target:
        Yield sequence of the T observations.
        The model can use the final output timestep for prediction.

    Leakage correction:
        Current-year copies of yield are zeroed at T-1. Unverified
        anomaly and moving-average columns are excluded as predictors.
    """

    def __init__(
        self,
        tab_df: pd.DataFrame,
        seq_len: int,
        stride: Optional[int] = None
    ):
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len

        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2.")

        # Appendix A.1: non-overlapping windows.
        if self.stride != self.seq_len:
            raise ValueError(
                "Appendix A.1 requires stride == seq_len. "
                f"Received stride={self.stride}, seq_len={self.seq_len}."
            )

        self.tab_df = tab_df.copy()

        required_cols = {"zone", "year", "date", "yield"}
        missing = required_cols - set(self.tab_df.columns)

        if missing:
            raise ValueError(
                f"Missing required dataset columns: {sorted(missing)}"
            )

        # Normalize temporal and target columns.
        self.tab_df["year"] = pd.to_numeric(
            self.tab_df["year"], errors="coerce"
        )

        self.tab_df["date"] = pd.to_datetime(
            self.tab_df["date"], errors="coerce"
        )

        self.tab_df["yield"] = pd.to_numeric(
            self.tab_df["yield"], errors="coerce"
        )

        self.tab_df = self.tab_df.dropna(
            subset=["zone", "year", "date", "yield"]
        ).copy()

        self.tab_df["year"] = self.tab_df["year"].astype(int)
        self.tab_df["zone"] = self.tab_df["zone"].astype(str)

        # Reject duplicate annual observations.
        duplicates = self.tab_df.duplicated(
            subset=["zone", "year"], keep=False
        )

        if duplicates.any():
            examples = self.tab_df.loc[
                duplicates, ["zone", "year"]
            ].head(10)

            raise ValueError(
                "Duplicate zone-year observations detected. "
                "Aggregate the data to one observation per zone-year "
                "before creating temporal windows.\n"
                f"{examples.to_string(index=False)}"
            )

        num_cols = [
            c for c in self.tab_df.columns
            if pd.api.types.is_numeric_dtype(self.tab_df[c])
        ]

        # Identify auxiliary good-year label.
        self.good_year_col = next(
            (
                c for c in num_cols
                if "good_year_indicator" in c.lower()
            ),
            None
        )

        # Select verified features; unverified target-derived summaries are excluded.
        self.tab_cols = []

        for c in num_cols:
            name = c.lower()

            if name in ALWAYS_EXCLUDE_FROM_FEATURES:
                continue

            if name in NON_FEATURE_EXACT:
                continue

            if (
                is_target_derived(c)
                and name not in CAUSAL_HISTORICAL_FEATURES
            ):
                continue

            self.tab_cols.append(c)

        if not self.tab_cols:
            raise ValueError("No valid input features were selected.")

        self.excluded_cols = [
            c for c in num_cols if c not in self.tab_cols
        ]

        # Group observations by zone and sort chronologically.
        self.groups = {}

        for z, group in self.tab_df.groupby("zone"):
            g = group.sort_values(
                ["year", "date"]
            ).reset_index(drop=True).copy()

            # Causal forward imputation only.
            # No backward fill: future observations must not fill past gaps.
            g[self.tab_cols] = (
                g[self.tab_cols]
                .replace([np.inf, -np.inf], np.nan)
                .ffill()
                .fillna(0.0)
            )

            self.groups[z] = g

        # Window index: (zone, start, end_year, years)
        self.index = []

        for z, g in self.groups.items():
            n = len(g)

            for s in range(
                0,
                max(0, n - self.seq_len + 1),
                self.stride
            ):
                window = g.iloc[s:s + self.seq_len]

                yrs = window["year"].astype(int).tolist()

                # Require consecutive annual observations.
                if len(yrs) != self.seq_len:
                    continue

                if any(
                    yrs[j + 1] != yrs[j] + 1
                    for j in range(len(yrs) - 1)
                ):
                    continue

                self.index.append(
                    (z, s, yrs[-1], yrs)
                )

        if not self.index:
            raise ValueError(
                "No valid temporal windows were created. "
                "Check the number of annual observations per zone."
            )

        print(
            f"  Dataset initialized: {len(self.index)} windows | "
            f"T={self.seq_len} | stride={self.stride}"
        )

        print(
            f"  Selected features: {len(self.tab_cols)} | "
            f"Excluded features: {len(self.excluded_cols)}"
        )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int):

        z, s, end_year, seq_years = self.index[idx]

        g = self.groups[z].iloc[
            s:s + self.seq_len
        ]

        # Input feature matrix.
        tab = g[self.tab_cols].to_numpy(
            dtype=np.float32
        ).copy()

        # Mask any permitted raw target aliases at prediction time T-1.
        feature_indices = {
            col.lower(): i for i, col in enumerate(self.tab_cols)
        }

        for col in TARGET_LEAKAGE_LAST_STEP:

            col_idx = feature_indices.get(col.lower())

            if col_idx is not None:
                tab[-1, col_idx] = 0.0

        # Keep the original sequence target shape.
        y = pd.to_numeric(
            g["yield"], errors="coerce"
        ).to_numpy(dtype=np.float32)

        if not np.isfinite(y).all():
            raise ValueError(
                f"Invalid yield values in zone {z}, "
                f"window ending in {end_year}."
            )

        # Auxiliary target, never used as an input feature.
        if self.good_year_col is not None:

            gy = pd.to_numeric(
                g[self.good_year_col], errors="coerce"
            ).to_numpy(dtype=np.float32)

        else:

            gy = np.full(
                self.seq_len,
                np.nan,
                dtype=np.float32
            )

        dates = [
            pd.Timestamp(d).strftime("%Y-%m-%d")
            for d in g["date"]
        ]

        return {
            "tabular": torch.from_numpy(tab),
            "yield": torch.from_numpy(y),
            "good_year": torch.from_numpy(gy),
            "zone": z,
            "dates": dates,
            "end_year": end_year,
            "seq_years": seq_years
        }


def split_temporal_by_zone(
    dataset: TabSeqDataset,
    split_ratio: float = 0.2,
    subset: Optional[np.ndarray] = None,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strict chronological split by zone.

    Training windows:
        Entirely before or at the temporal cutoff.

    Validation windows:
        Entirely after the temporal cutoff.

    Windows crossing the cutoff are discarded.
    """

    if not 0.0 < split_ratio < 1.0:
        raise ValueError("split_ratio must be between 0 and 1.")

    candidates = (
        list(range(len(dataset)))
        if subset is None
        else [int(i) for i in subset]
    )

    if any(i < 0 or i >= len(dataset) for i in candidates):
        raise IndexError("Invalid dataset index in subset.")

    zone_samples = {}

    for idx in candidates:

        z, _, _, years = dataset.index[idx]

        zone_samples.setdefault(z, []).append(
            (idx, years)
        )

    train_idx = []
    val_idx = []
    discarded_idx = []

    for z, samples in zone_samples.items():

        # Determine cutoff from distinct years represented
        # in the candidate windows for this zone.
        unique_years = sorted({
            year
            for _, years in samples
            for year in years
        })

        if len(unique_years) < 2:
            discarded_idx.extend(
                idx for idx, _ in samples
            )
            continue

        cutoff_pos = int(
            np.floor((1.0 - split_ratio) * len(unique_years))
        )

        cutoff_pos = min(
            max(cutoff_pos, 1),
            len(unique_years) - 1
        )

        cutoff_year = unique_years[cutoff_pos - 1]

        for idx, years in samples:

            first_year = years[0]
            last_year = years[-1]

            if last_year <= cutoff_year:

                train_idx.append(idx)

            elif first_year > cutoff_year:

                val_idx.append(idx)

            else:

                # Window crosses the temporal boundary.
                discarded_idx.append(idx)

    if not train_idx or not val_idx:
        raise ValueError(
            "Temporal split produced an empty training or validation set. "
            "Check the number of annual windows per zone or adjust "
            "the temporal split ratio."
        )

    train_idx = np.array(sorted(train_idx), dtype=int)
    val_idx = np.array(sorted(val_idx), dtype=int)

    if verbose:

        print(
            f"  Temporal split by zone: "
            f"{len(train_idx)} train / "
            f"{len(val_idx)} validation windows"
        )

        print(
            f"  Discarded boundary windows: {len(discarded_idx)}"
        )

    return train_idx, val_idx


def verify_no_data_leakage(
    dataset: TabSeqDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    out_dir: Path
) -> List[Dict]:
    """
    Appendix A leakage checks:

    1. No common samples between train and validation.
    2. No overlapping calendar years within a zone.
    3. Every validation window is chronologically later.
    4. Every window has the expected length and consecutive years.
    5. Raw yield aliases are masked at T-1; unverified derived summaries are excluded.
    """

    violations = []

    train_set = set(map(int, train_idx))
    val_set = set(map(int, val_idx))

    common_idx = sorted(train_set & val_set)

    if common_idx:
        violations.append({
            "check": "train_validation_index_overlap",
            "overlapping_indices": common_idx
        })

    if (
        len(train_set) != len(train_idx)
        or len(val_set) != len(val_idx)
    ):
        violations.append({
            "check": "duplicate_indices",
            "message": "Duplicate indices detected."
        })

    # Check temporal separation zone by zone.
    for z in dataset.groups:

        tr = [
            i for i in train_set
            if dataset.index[i][0] == z
        ]

        va = [
            i for i in val_set
            if dataset.index[i][0] == z
        ]

        if not tr or not va:
            continue

        tr_years = {
            year
            for i in tr
            for year in dataset.index[i][3]
        }

        va_years = {
            year
            for i in va
            for year in dataset.index[i][3]
        }

        overlap = sorted(tr_years & va_years)

        max_train_year = max(
            dataset.index[i][2] for i in tr
        )

        min_val_year = min(
            dataset.index[i][3][0] for i in va
        )

        if overlap or max_train_year >= min_val_year:

            violations.append({
                "zone": z,
                "check": "temporal_separation",
                "overlap_years": overlap,
                "last_train_year": max_train_year,
                "first_validation_year": min_val_year
            })

    # Verify every window.
    for idx in sorted(train_set | val_set):

        z, s, end_year, years = dataset.index[idx]

        if len(years) != dataset.seq_len:

            violations.append({
                "zone": z,
                "window": idx,
                "check": "window_length"
            })

        if any(
            years[j + 1] != years[j] + 1
            for j in range(len(years) - 1)
        ):

            violations.append({
                "zone": z,
                "window": idx,
                "check": "non_consecutive_years",
                "years": years
            })

        # Verify last-timestep leakage correction.
        sample = dataset[idx]["tabular"].numpy()

        feature_indices = {
            col.lower(): i for i, col in enumerate(dataset.tab_cols)
        }

        for col in TARGET_LEAKAGE_LAST_STEP:

            col_idx = feature_indices.get(col.lower())

            if col_idx is not None:

                if sample[-1, col_idx] != 0.0:

                    violations.append({
                        "zone": z,
                        "window": idx,
                        "check": "target_leakage_last_timestep",
                        "feature": col
                    })

    # Save audit report.
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "status": "FAILED" if violations else "PASSED",
        "seq_len": dataset.seq_len,
        "stride": dataset.stride,
        "train_windows": len(train_idx),
        "validation_windows": len(val_idx),
        "train_validation_common_indices": common_idx,
        "target_leakage_features": sorted(
            TARGET_LEAKAGE_LAST_STEP
        ),
        "target_leakage_correction": (
            "Current-year yield aliases are zeroed at T-1; unverified "
            "target-derived summaries are excluded from predictors"
        ),
        "violations": violations
    }

    (out_dir / "data_leakage_report.json").write_text(
        json.dumps(
            report,
            indent=2,
            default=_json_default
        ),
        encoding="utf-8"
    )

    if violations:

        print(
            f"  WARNING: {len(violations)} leakage "
            f"or integrity violation(s) detected."
        )

        print("  First violations:", violations[:3])

    else:

        print(
            "  Leakage checks PASSED: "
            "temporal separation, non-overlapping windows, "
            "consecutive years and final-timestep correction."
        )

    return violations


# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL ARCHITECTURES
# ═══════════════════════════════════════════════════════════════════════════════

class SeriesDecompBlock(nn.Module):
    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor):
        trend = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)[:, :x.shape[1], :]
        return trend, x - trend


class FourierAttention(nn.Module):
    def __init__(self, d_model: int, n_modes: int = 16):
        super().__init__()
        self.n_modes = n_modes
        self.W_re = nn.Linear(d_model, d_model, bias=False)
        self.W_im = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        xf = torch.fft.rfft(x, dim=1)
        # With T=4, rFFT provides only three bins (DC, one interior bin,
        # and Nyquist); these bins cannot represent long-period behavior.
        modes = min(self.n_modes, xf.shape[1])
        re = self.W_re(xf[:, :modes, :].real)
        im = self.W_im(xf[:, :modes, :].imag)
        xf_out = torch.zeros_like(xf)
        xf_out[:, :modes, :] = torch.complex(re, im)
        return self.out_proj(torch.fft.irfft(xf_out, n=T, dim=1))


class FEDformerLiteBlock(nn.Module):
    def __init__(self, d_model: int, n_modes: int = 16, dropout_rate: float = 0.1):
        super().__init__()
        self.decomp1 = SeriesDecompBlock()
        self.decomp2 = SeriesDecompBlock()
        self.attn = FourierAttention(d_model, n_modes)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout_rate),
                                nn.Linear(d_model * 4, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, res1 = self.decomp1(x)
        x = self.norm1(x + self.drop(self.attn(res1)))
        _, res2 = self.decomp2(x)
        return self.norm2(x + self.drop(self.ff(res2)))


class _TwoHeadModel(nn.Module):
    """proj -> blocks -> dropout -> (yield head, good-year head)."""

    def __init__(self, in_dim: int, d_model: int, blocks: nn.ModuleList, dropout_rate: float):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.blocks = blocks
        self.dropout = nn.Dropout(dropout_rate)
        self.head_yield = nn.Linear(d_model, 1)
        self.head_goodyear = nn.Linear(d_model, 1)

    def forward(self, tab: torch.Tensor):
        x = self.proj(tab)
        for blk in self.blocks:
            x = blk(x)
        x = self.dropout(x)
        return self.head_yield(x).squeeze(-1), self.head_goodyear(x).squeeze(-1)


class FEDformerLiteModel(_TwoHeadModel):
    def __init__(self, in_dim: int, d_model: int = 64, n_modes: int = 16,
                 n_layers: int = 2, dropout_rate: float = 0.3):
        super().__init__(in_dim, d_model, nn.ModuleList(
            [FEDformerLiteBlock(d_model, n_modes, dropout_rate) for _ in range(n_layers)]),
            dropout_rate)


class PastDecomposableMixing(nn.Module):
    def __init__(self, seq_len: int, d_model: int, n_scales: int = 2, dropout_rate: float = 0.1):
        super().__init__()
        self.temporal_mlps = nn.ModuleList()
        for m in range(n_scales):
            Lm = max(1, seq_len // (2 ** m))
            self.temporal_mlps.append(nn.Sequential(nn.Linear(Lm, Lm), nn.GELU(),
                                                    nn.Dropout(dropout_rate)))
        self.channel_mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                         nn.Dropout(dropout_rate), nn.Linear(d_model * 2, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        out = torch.zeros_like(x)
        for m, mlp in enumerate(self.temporal_mlps):
            Lm = max(1, T // (2 ** m))
            xm = F.interpolate(x.permute(0, 2, 1), size=Lm, mode='linear',
                               align_corners=False).permute(0, 2, 1)
            xm_mix = mlp(xm.permute(0, 2, 1)).permute(0, 2, 1)
            out = out + F.interpolate(xm_mix.permute(0, 2, 1), size=T, mode='linear',
                                      align_corners=False).permute(0, 2, 1)
        return self.norm(x + self.channel_mlp(out))


class TimeMixerModel(_TwoHeadModel):
    def __init__(self, in_dim: int, seq_len: int, d_model: int = 64, n_scales: int = 2,
                 n_layers: int = 2, dropout_rate: float = 0.3):
        super().__init__(in_dim, d_model, nn.ModuleList(
            [PastDecomposableMixing(seq_len, d_model, n_scales, dropout_rate)
             for _ in range(n_layers)]), dropout_rate)


class TimesBlock(nn.Module):
    def __init__(self, d_model: int, top_k: int = 3, channels: int = 64, dropout_rate: float = 0.1):
        super().__init__()
        self.top_k = top_k
        self.conv2d = nn.Sequential(nn.Conv2d(d_model, channels, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(channels, d_model, 3, padding=1))
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xf = torch.fft.rfft(x.permute(0, 2, 1), dim=-1)
        amplitude = xf.abs().mean(dim=0).mean(dim=0)
        top_k = min(self.top_k, amplitude.shape[0] - 1)
        if top_k == 0:
            return x
        top_freqs = amplitude[1:].topk(top_k).indices + 1
        period = max(2, int(round(T / top_freqs[0].item())))
        pad_len = (period - T % period) % period
        xp = F.pad(x, (0, 0, 0, pad_len))
        Tp = xp.shape[1]
        x2d = xp.reshape(B, Tp // period, period, D).permute(0, 3, 1, 2)
        x2d = self.conv2d(x2d)
        x_out = x2d.permute(0, 2, 3, 1).reshape(B, Tp, D)[:, :T, :]
        return self.norm(x + self.dropout(x_out))


class TimesNetModel(_TwoHeadModel):
    def __init__(self, in_dim: int, d_model: int = 64, top_k: int = 3, channels: int = 64,
                 n_layers: int = 2, dropout_rate: float = 0.3):
        super().__init__(in_dim, d_model, nn.ModuleList(
            [TimesBlock(d_model, top_k, channels, dropout_rate) for _ in range(n_layers)]),
            dropout_rate)


class StackingMLPModel(nn.Module):
    def __init__(self, in_dim: int, hidden_mult: int = 2, dropout_rate: float = 0.3):
        super().__init__()
        h1 = max(64, in_dim * hidden_mult)
        h2 = max(32, in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.LayerNorm(h1), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(h1, h2), nn.LayerNorm(h2), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(h2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════════
#  SCALING, TRAINING, PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════

def fit_scalers(dataset: TabSeqDataset, train_idx: np.ndarray):
    tabs, y_last = [], []
    for i in train_idx:
        s = dataset[int(i)]
        tab = s['tabular'].numpy()
        if tab.ndim == 2 and tab.shape[1] > 0:
            tabs.append(tab)
        y = s['yield'].numpy()
        if y.size > 0 and np.isfinite(y[-1]):
            y_last.append(float(y[-1]))
    tab_scaler = StandardScaler().fit(np.concatenate(tabs, axis=0)) if tabs else None
    yield_scaler = StandardScaler().fit(np.array(y_last).reshape(-1, 1)) if y_last else None
    return tab_scaler, yield_scaler


class SubScaled(Dataset):
    def __init__(self, base: TabSeqDataset, idxs: np.ndarray,
                 tab_scaler: Optional[StandardScaler], yield_scaler: Optional[StandardScaler]):
        self.base, self.idxs = base, np.asarray(idxs, dtype=int)
        self.tab_scaler, self.yield_scaler = tab_scaler, yield_scaler

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        s = self.base[int(self.idxs[i])]
        tab = s['tabular'].numpy().astype(np.float32)
        if self.tab_scaler is not None and tab.shape[1] > 0:
            tab = self.tab_scaler.transform(tab).astype(np.float32)
        y = s['yield'].numpy().astype(np.float32)
        if self.yield_scaler is not None and y.size > 0:
            y = self.yield_scaler.transform(y.reshape(-1, 1)).reshape(-1).astype(np.float32)
        return {'tabular': torch.from_numpy(tab), 'yield': torch.from_numpy(y),
                'good_year': s['good_year'], 'zone': s['zone'], 'dates': s['dates']}


def make_loaders(dataset, train_idx, val_idx, tab_scaler, yield_scaler, batch_size):
    tr = SubScaled(dataset, train_idx, tab_scaler, yield_scaler)
    va = SubScaled(dataset, val_idx, tab_scaler, yield_scaler)
    return (DataLoader(tr, batch_size=batch_size, shuffle=True),
            DataLoader(va, batch_size=batch_size, shuffle=False))


def _yield_loss(yp_last, y_last):
    mask = torch.isfinite(y_last)
    if not mask.any():
        return None
    return F.l1_loss(yp_last[mask], y_last[mask]) + 0.5 * F.mse_loss(yp_last[mask], y_last[mask])


def train(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
          device: torch.device, epochs: int, lr: float, weight_decay: float = 5e-4,
          patience: int = 5, verbose: bool = True,
          return_best_epoch: bool = False) -> Union[float, Tuple[float, int]]:
    """Early stopping uses val_loader; callers must pass a split that is NOT the final test set."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    bce = nn.BCEWithLogitsLoss()
    has_val = len(val_loader.dataset) > 0
    best_v, best_state, no_imp, best_epoch = float('inf'), None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, n = 0.0, 0
        for b in train_loader:
            tab, y, g = b['tabular'].to(device), b['yield'].to(device), b['good_year'].to(device)
            opt.zero_grad()
            y_pred, g_pred = model(tab)
            loss = _yield_loss(y_pred[:, -1], y[:, -1])
            if loss is None:
                continue
            m2 = torch.isfinite(g[:, -1])
            if m2.any():
                loss = loss + bce(g_pred[:, -1][m2], g[:, -1][m2].float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * tab.size(0)
            n += tab.size(0)
        tr_loss /= max(1, n)
        v_loss = float('nan')
        if has_val:
            model.eval()
            tot, vn = 0.0, 0
            with torch.no_grad():
                for b in val_loader:
                    tab, y = b['tabular'].to(device), b['yield'].to(device)
                    y_pred, _ = model(tab)
                    l = _yield_loss(y_pred[:, -1], y[:, -1])
                    if l is not None:
                        tot += l.item() * tab.size(0)
                        vn += tab.size(0)
            v_loss = tot / max(1, vn)
        sched.step()
        if has_val:
            if v_loss < best_v - 1e-4:
                best_v = v_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
        if verbose:
            print(f"  Epoch {ep}/{epochs}: train={tr_loss:.4f}  val={v_loss:.4f}")
        if has_val and no_imp >= patience:
            if verbose:
                print(f"  Early stop at epoch {ep}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if return_best_epoch:
        return best_v, best_epoch
    return best_v


def predict_last(model: nn.Module, ds: Dataset, yield_scaler: Optional[StandardScaler],
                 device: torch.device):
    """Return (y_true, y_pred, zones) for the last time step of every sequence, in t/ha."""
    model.eval()
    yt, yp, zs = [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            s = ds[i]
            out, _ = model(s['tabular'].unsqueeze(0).to(device))
            p, t = float(out[0, -1].cpu()), float(s['yield'][-1])
            if yield_scaler is not None:
                if np.isfinite(p):
                    p = float(yield_scaler.inverse_transform([[p]])[0, 0])
                if np.isfinite(t):
                    t = float(yield_scaler.inverse_transform([[t]])[0, 0])
            yt.append(t)
            yp.append(p)
            zs.append(s['zone'])
    return np.array(yt, float), np.array(yp, float), np.array(zs)


def build_base_neural_models(in_dim: int, seq_len: int, args, device) -> Dict[str, nn.Module]:
    rfft_bins = seq_len // 2 + 1
    requested_modes = max(4, seq_len // 2) if args.fedformer_modes == 0 else max(4, args.fedformer_modes)
    n_modes = min(requested_modes, rfft_bins)
    timesnet_top_k = min(max(0, args.timesnet_top_k), max(0, rfft_bins - 1))
    timemixer_scales = max(1, args.timemixer_scales)
    scale_lengths = [
        max(1, seq_len // (2 ** scale)) for scale in range(timemixer_scales)
    ]
    print(
        f"  Temporal capacity at T={seq_len}: "
        f"{rfft_bins} rFFT bins ({max(0, rfft_bins - 1)} non-DC), "
        f"TimesNet top-k={timesnet_top_k}, "
        f"FEDformerLite modes={n_modes}, "
        f"TimeMixer scale lengths={scale_lengths}."
    )
    if seq_len == 4:
        print(
            "  Note: T=4 supports only a few spectral bins and scales; "
            "these models are not evidence of long-periodicity capture."
        )
    layers = max(1, args.temporal_layers)
    return {
        'TimesNet': TimesNetModel(in_dim, args.d_model, timesnet_top_k, args.timesnet_channels,
                                  layers, args.dropout).to(device),
        'FEDformerLite': FEDformerLiteModel(in_dim, args.d_model, n_modes, layers,
                                            args.dropout).to(device),
        'TimeMixer': TimeMixerModel(in_dim, seq_len, args.d_model, timemixer_scales,
                                    layers, args.dropout).to(device),
    }


def train_base_models(base_models, train_loader, val_loader, device, args, verbose=True):
    out = {}
    for name, model in base_models.items():
        if verbose:
            print(f"  [Base] Training {name}…")
        out[name] = train(model, train_loader, val_loader, device, epochs=args.epochs,
                          lr=args.lr, weight_decay=args.weight_decay, verbose=verbose)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  METRICS & PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

def metrics_perf(y_true, y_pred, n_features: Optional[int] = None) -> Dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    n = len(y_true)
    r2 = float(r2_score(y_true, y_pred)) if n >= 2 else float('nan')
    out = {"MAE": float(mean_absolute_error(y_true, y_pred)),
           "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))), "R2": r2, "n": int(n)}
    if n_features is not None:
        dof = n - n_features - 1
        out["R2_adjusted"] = float(1 - (1 - r2) * (n - 1) / dof) if dof > 0 else float('nan')
    return out


def checked_metrics_perf(y_true, y_pred, n_features: Optional[int] = None) -> Dict[str, float]:
    """Calculate metrics only when the full requested prediction set is valid."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    expected_n = len(y_true)

    if not np.isfinite(y_true).all():
        return {
            "MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"),
            "n": 0, "n_expected": expected_n, "status": "invalid_targets"
        }

    if len(y_pred) != expected_n or not np.isfinite(y_pred).all():
        invalid_n = abs(expected_n - len(y_pred)) + int((~np.isfinite(y_pred)).sum())
        return {
            "MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"),
            "n": 0, "n_expected": expected_n, "n_invalid": invalid_n,
            "status": "invalid_predictions"
        }

    result = metrics_perf(y_true, y_pred, n_features)
    result["status"] = "ok"
    return result


def plot_parity(y_true, y_pred, out: Path, title: str, model_name=None):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=12, alpha=0.6, label=f"Model: {model_name}" if model_name else None)
    lims = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
    plt.plot(lims, lims, 'r--', label='Parity line')
    plt.xlabel('Observed yield (t/ha)')
    plt.ylabel('Predicted yield (t/ha)')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()


def plot_residuals(y_true, y_pred, out_hist: Path, out_qq: Path, out_bland: Path, model_name=None):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    resid = y_true - y_pred
    tag = dict(ha='right', va='top', fontsize=8,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.figure(figsize=(7, 4))
    plt.hist(resid, bins=min(20, max(5, len(resid) // 2)), alpha=0.7, edgecolor='black')
    plt.title('Yield Residuals Distribution')
    plt.xlabel('Residual (t/ha)')
    plt.ylabel('Frequency')
    if model_name:
        plt.text(0.98, 0.97, f"Model: {model_name}", transform=plt.gca().transAxes, **tag)
    plt.tight_layout()
    plt.savefig(out_hist.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()
    plt.figure(figsize=(5, 5))
    stats.probplot(resid, dist="norm", plot=plt)
    plt.title('Normal Q-Q Plot of Residuals')
    plt.tight_layout()
    plt.savefig(out_qq.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()
    avg, diff = (y_true + y_pred) / 2.0, y_true - y_pred
    md, sd = np.mean(diff), np.std(diff)
    plt.figure(figsize=(6, 5))
    plt.scatter(avg, diff, s=12, alpha=0.6)
    plt.axhline(md, color='r', linestyle='--', label=f'Mean diff: {md:.3f}')
    plt.axhline(md - 1.96 * sd, color='g', linestyle='--', label=f'LoA -1.96σ: {md - 1.96 * sd:.3f}')
    plt.axhline(md + 1.96 * sd, color='g', linestyle='--', label=f'LoA +1.96σ: {md + 1.96 * sd:.3f}')
    plt.xlabel('Mean of observed and predicted (t/ha)')
    plt.ylabel('Difference (t/ha)')
    plt.title('Bland-Altman Plot')
    plt.legend()
    if model_name:
        plt.text(0.98, 0.97, f"Model: {model_name}", transform=plt.gca().transAxes, **tag)
    plt.tight_layout()
    plt.savefig(out_bland.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()


def plot_model_comparison(met_df: pd.DataFrame, out: Path, title: str = 'Model Comparison'):
    plt.figure(figsize=(max(8, len(met_df) * 1.5), 5))
    sns.barplot(data=met_df.melt(id_vars=['model'], value_vars=['MAE', 'RMSE', 'R2']),
                x='model', y='value', hue='variable')
    plt.title(title)
    plt.ylabel('Metric Value')
    plt.xlabel('Model')
    plt.xticks(rotation=20, ha='right')
    plt.legend(title='Metric')
    plt.tight_layout()
    plt.savefig(out.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()


def plot_single_metric_comparison(
    comparison: pd.DataFrame,
    metric: str,
    out: Path,
    title: str
) -> None:
    valid = comparison[
        (comparison.get("status", "ok") == "ok")
        & np.isfinite(pd.to_numeric(comparison[metric], errors="coerce"))
    ].sort_values(metric, ascending=True)
    if valid.empty:
        print(f"  Cannot plot {metric}: no valid model metrics.")
        return

    fig, ax = plt.subplots(figsize=(max(8, len(valid) * 1.2), 5))
    sns.barplot(data=valid, x="model", y=metric, ax=ax, color="#4C72B0")
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", labelrotation=25)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    fig.tight_layout()
    fig.savefig(out.as_posix(), dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_input_data(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        'n_rows': len(df), 'n_cols': len(df.columns),
        'n_zones': int(df['zone'].nunique()),
        'date_min': str(df['date'].min()), 'date_max': str(df['date'].max()),
    }]).to_csv((out_dir / 'dataset_overview.csv').as_posix(), index=False)
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        return
    df[num_cols].describe().T.reset_index().rename(columns={'index': 'feature'}).to_csv(
        (out_dir / 'feature_summary.csv').as_posix(), index=False)
    miss = df[num_cols].isna().mean().reset_index()
    miss.columns = ['feature', 'missing_rate']
    miss.to_csv((out_dir / 'missingness.csv').as_posix(), index=False)
    corr = df[num_cols].corr(numeric_only=True)
    corr.to_csv((out_dir / 'correlations.csv').as_posix())
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap='coolwarm', center=0, annot=False)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig((out_dir / 'correlation_heatmap.png').as_posix(), dpi=300, bbox_inches='tight')
    plt.close()


def corrected_paired_ttest(
    y_true,
    y_pred_mlp,
    y_pred_plr,
    zone_ids
):
    """
    Paired statistical comparison of MLP and PCA-LogReg
    using per-zone Mean Absolute Error (MAE).

    Each zone is treated as one statistical unit.
    The test is a two-sided paired Student's t-test.

    H0: Mean difference in per-zone MAE = 0
    H1: Mean difference in per-zone MAE != 0

    Difference = MAE_MLP - MAE_PCA_LogReg
    Negative difference favors MLP.
    Positive difference favors PCA-LogReg.
    """
    import numpy as np
    from scipy import stats

    y_true = np.asarray(y_true).reshape(-1)
    y_pred_mlp = np.asarray(y_pred_mlp).reshape(-1)
    y_pred_plr = np.asarray(y_pred_plr).reshape(-1)
    zone_ids = np.asarray(zone_ids).reshape(-1)

    lengths = {
        len(y_true),
        len(y_pred_mlp),
        len(y_pred_plr),
        len(zone_ids)
    }
    if len(lengths) != 1:
        raise ValueError(
            "y_true, y_pred_mlp, y_pred_plr and zone_ids "
            "must have exactly the same length."
        )
    if len(y_true) == 0:
        raise ValueError("Empty arrays: statistical test cannot be performed.")

    valid = (
        np.isfinite(y_true)
        & np.isfinite(y_pred_mlp)
        & np.isfinite(y_pred_plr)
    )
    y_true = y_true[valid]
    y_pred_mlp = y_pred_mlp[valid]
    y_pred_plr = y_pred_plr[valid]
    zone_ids = zone_ids[valid]

    if len(y_true) == 0:
        raise ValueError("No valid observations remain after filtering.")

    zone_mae_mlp = []
    zone_mae_plr = []
    valid_zones = []

    for zone in np.unique(zone_ids):
        mask = zone_ids == zone
        if np.sum(mask) == 0:
            continue

        zone_mae_mlp.append(
            np.mean(np.abs(y_true[mask] - y_pred_mlp[mask]))
        )
        zone_mae_plr.append(
            np.mean(np.abs(y_true[mask] - y_pred_plr[mask]))
        )
        valid_zones.append(zone)

    zone_mae_mlp = np.asarray(zone_mae_mlp, dtype=float)
    zone_mae_plr = np.asarray(zone_mae_plr, dtype=float)
    n_zones = len(zone_mae_mlp)

    if n_zones < 2:
        raise ValueError(
            "At least two zones are required for a paired t-test."
        )

    differences = zone_mae_mlp - zone_mae_plr
    mean_diff = float(np.mean(differences))
    std_diff = float(np.std(differences, ddof=1))
    df = n_zones - 1

    if np.allclose(differences, differences[0]):
        if np.isclose(mean_diff, 0.0):
            t_stat = 0.0
            p_value = 1.0
        else:
            t_stat = np.sign(mean_diff) * np.inf
            p_value = 0.0
    else:
        test_result = stats.ttest_rel(
            zone_mae_mlp,
            zone_mae_plr,
            alternative="two-sided"
        )
        t_stat = float(test_result.statistic)
        p_value = float(test_result.pvalue)

    standard_error = std_diff / np.sqrt(n_zones)
    if std_diff == 0:
        ci_lower = mean_diff
        ci_upper = mean_diff
    else:
        critical_t = stats.t.ppf(0.975, df)
        margin = critical_t * standard_error
        ci_lower = mean_diff - margin
        ci_upper = mean_diff + margin

    if std_diff == 0:
        cohens_dz = (
            float(np.sign(mean_diff) * np.inf)
            if mean_diff != 0 else 0.0
        )
    else:
        cohens_dz = mean_diff / std_diff

    alpha = 0.05
    if p_value < alpha:
        if mean_diff < 0:
            interpretation = (
                "MLP has significantly lower MAE than PCA-LogReg."
            )
        else:
            interpretation = (
                "PCA-LogReg has significantly lower MAE than MLP."
            )
    else:
        interpretation = (
            "No statistically significant difference in MAE "
            "between MLP and PCA-LogReg."
        )

    return {
        "n_zones": n_zones,
        "df": df,
        "mean_mae_mlp": float(np.mean(zone_mae_mlp)),
        "mean_mae_plr": float(np.mean(zone_mae_plr)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "ci_95_lower": float(ci_lower),
        "ci_95_upper": float(ci_upper),
        "cohens_dz": float(cohens_dz),
        "alpha": alpha,
        "significant": bool(p_value < alpha),
        "interpretation": interpretation,
        "zone_ids": [str(zone) for zone in valid_zones]
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  BASE-MODEL EVALUATION (on a given index set, with proper scaling)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_base_models(base_models: Dict[str, nn.Module], dataset: TabSeqDataset,
                         idx: np.ndarray, tab_scaler, yield_scaler, device, out_dir: Path,
                         split: str, n_features: Optional[int] = None, plots: bool = True,
                         tag: str = '') -> pd.DataFrame:
    ds = SubScaled(dataset, idx, tab_scaler, yield_scaler)
    metric_rows, pred_rows = [], []
    for name, model in base_models.items():
        yt, yp, zs = predict_last(model, ds, yield_scaler, device)
        m = checked_metrics_perf(yt, yp, n_features)
        m.update({'model': name, 'split': split})
        metric_rows.append(m)
        if m["status"] != "ok":
            message = (
                f"{name} produced invalid {split} predictions; metrics withheld "
                f"for all {len(idx)} observations."
            )
            print(f"  ERROR: {message}")
            logging.getLogger(__name__).error(message)
            continue
        pred_rows.append(pd.DataFrame({'zone': zs, 'yield_true': yt,
                                       'yield_pred': yp, 'model': name, 'split': split}))
        if plots and split == 'val':
            plot_parity(yt, yp, out_dir / f'yield_parity_{name}{tag}.png',
                        f'Yield Prediction: {name} (validation)', model_name=name)
            plot_residuals(yt, yp, out_dir / f'yield_residual_hist_{name}{tag}.png',
                           out_dir / f'yield_residual_qq_{name}{tag}.png',
                           out_dir / f'yield_bland_altman_{name}{tag}.png', model_name=name)
    if pred_rows:
        pd.concat(pred_rows, ignore_index=True).to_csv(
            (out_dir / f'predictions_base_models_{split}{tag}.csv').as_posix(), index=False)
    return pd.DataFrame(metric_rows)
# ═══════════════════════════════════════════════════════════════════════════════
# CLASSICAL BASELINES: AR(3), RIDGE, RANDOM FOREST, XGBOOST
# ═══════════════════════════════════════════════════════════════════════════════

def build_common_valid_indices(
    dataset: TabSeqDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    label: str = "Main split"
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep only windows valid for every neural and classical model."""
    if dataset.seq_len < 4:
        raise ValueError(
            "AR(3) requires at least four timesteps: three historical yields "
            "plus the prediction-year target. Use --seq-len 4."
        )

    train_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)

    if len(set(train_idx.tolist())) != len(train_idx):
        raise ValueError(f"{label}: duplicate training indices.")
    if len(set(val_idx.tolist())) != len(val_idx):
        raise ValueError(f"{label}: duplicate validation indices.")
    if set(train_idx.tolist()) & set(val_idx.tolist()):
        raise ValueError(f"{label}: training and validation indices overlap.")

    leakage_feature_indices = {
        col.lower(): i for i, col in enumerate(dataset.tab_cols)
    }
    leakage_indices = [
        leakage_feature_indices[name]
        for name in TARGET_LEAKAGE_LAST_STEP
        if name.lower() in leakage_feature_indices
    ]

    def is_common_valid(index: int) -> bool:
        if index < 0 or index >= len(dataset):
            raise IndexError(f"{label}: dataset index {index} is out of range.")

        zone, start, _, _ = dataset.index[index]
        group = dataset.groups[zone].iloc[start:start + dataset.seq_len]
        tab = group[dataset.tab_cols].to_numpy(dtype=np.float64).copy()
        yields = pd.to_numeric(group["yield"], errors="coerce").to_numpy(dtype=float)

        if tab.shape != (dataset.seq_len, len(dataset.tab_cols)):
            return False
        if yields.shape != (dataset.seq_len,):
            return False
        if not np.isfinite(tab).all() or not np.isfinite(yields).all():
            return False
        if not np.isfinite(yields[-4:-1]).all() or len(yields[-4:-1]) != 3:
            return False

        # Match the neural dataset's final-timestep leakage correction.
        if leakage_indices:
            tab[-1, leakage_indices] = 0.0
        return np.isfinite(tab).all()

    common_train = np.asarray(
        [i for i in train_idx if is_common_valid(int(i))], dtype=int
    )
    common_val = np.asarray(
        [i for i in val_idx if is_common_valid(int(i))], dtype=int
    )
    dropped_train = len(train_idx) - len(common_train)
    dropped_val = len(val_idx) - len(common_val)

    if not len(common_train) or not len(common_val):
        message = (
            f"{label}: no usable common observations remain "
            f"(train={len(common_train)}, validation={len(common_val)})."
        )
        logging.getLogger(__name__).error(message)
        raise ValueError(message)

    print(
        f"  {label} common observations: train={len(common_train)} "
        f"(excluded {dropped_train}), validation={len(common_val)} "
        f"(excluded {dropped_val})."
    )
    return common_train, common_val


def audit_predictor_roles(
    dataset: TabSeqDataset,
    common_indices: np.ndarray,
    out_dir: Path
) -> Dict:
    """Audit target aliases without dropping legitimate causal history."""
    feature_names = [name.lower() for name in dataset.tab_cols]
    if "yield" in feature_names:
        raise ValueError("The target column 'yield' must not be a model predictor.")

    noncausal_target_features = [
        name for name in dataset.tab_cols
        if is_target_derived(name)
        and name.lower() not in CAUSAL_HISTORICAL_FEATURES
    ]
    if noncausal_target_features:
        raise ValueError(
            "Non-causal target-derived features selected as predictors: "
            f"{noncausal_target_features}"
        )

    feature_indices = {
        name.lower(): i for i, name in enumerate(dataset.tab_cols)
    }
    checked_windows = 0
    for index in common_indices:
        tab = dataset[int(index)]["tabular"].numpy()
        for column in TARGET_LEAKAGE_LAST_STEP:
            feature_index = feature_indices.get(column.lower())
            if feature_index is not None and tab[-1, feature_index] != 0.0:
                raise ValueError(
                    f"Target-derived feature {column!r} is not neutralized "
                    f"at the prediction timestep in window {int(index)}."
                )
        checked_windows += 1

    historical_target_features = [
        name for name in dataset.tab_cols
        if name.lower() in CAUSAL_HISTORICAL_FEATURES
    ]
    report = {
        "status": "PASSED",
        "target_column": "yield",
        "target_is_predictor": False,
        "historical_target_derived_features": historical_target_features,
        "neutralized_at_prediction_timestep": sorted(
            name for name in TARGET_LEAKAGE_LAST_STEP
            if name.lower() in feature_indices
        ),
        "excluded_unverified_target_derived_features": sorted(
            name for name in (
                "anomaly", "anomaly_pct", "yield_ma3", "baseline_yield"
            )
            if name in {
                column.lower() for column in dataset.excluded_cols
            }
        ),
        "checked_common_windows": checked_windows,
        "predictor_columns": dataset.tab_cols
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classical_predictor_audit.json").write_text(
        json.dumps(report, indent=2, default=_json_default),
        encoding="utf-8"
    )
    print(
        "  Predictor audit passed: target excluded; current-year yield copies "
        "masked at T-1; unverified anomaly/rolling summaries excluded."
    )
    return report


def write_common_sample_manifest(
    dataset: TabSeqDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    out_dir: Path
) -> None:
    rows = []
    for split, indices in (("train", train_idx), ("val", val_idx)):
        for index in indices:
            zone, _, target_year, years = dataset.index[int(index)]
            rows.append({
                "window_index": int(index),
                "split": split,
                "zone": zone,
                "target_year": int(target_year),
                "sequence_years": ",".join(map(str, years))
            })
    pd.DataFrame(rows).to_csv(
        (out_dir / "common_sample_indices.csv").as_posix(), index=False
    )


def _extract_classical_samples(
    dataset: TabSeqDataset,
    indices: np.ndarray
) -> Dict[str, np.ndarray]:
    tabular, ar3, targets, zones, years = [], [], [], [], []
    for index in np.asarray(indices, dtype=int):
        sample = dataset[int(index)]
        tab = sample["tabular"].numpy().astype(np.float32)
        yields = sample["yield"].numpy().astype(np.float64)
        if (
            tab.shape != (dataset.seq_len, len(dataset.tab_cols))
            or yields.shape != (dataset.seq_len,)
            or not np.isfinite(tab).all()
            or not np.isfinite(yields).all()
            or not np.isfinite(yields[-4:-1]).all()
        ):
            raise ValueError(
                f"Common sample {int(index)} became invalid before classical fitting."
            )
        tabular.append(tab.reshape(-1))
        ar3.append(yields[-4:-1])
        targets.append(float(yields[-1]))
        zones.append(sample["zone"])
        years.append(int(dataset.index[int(index)][2]))
    return {
        "X": np.asarray(tabular, dtype=np.float32),
        "X_ar3": np.asarray(ar3, dtype=np.float32),
        "y": np.asarray(targets, dtype=np.float64),
        "zones": np.asarray(zones),
        "years": np.asarray(years, dtype=int)
    }


def evaluate_classical_baselines(
    dataset: TabSeqDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    out_dir: Path,
    *,
    write_outputs: bool = True,
    split: str = "val",
    verbose: bool = True
) -> pd.DataFrame:
    """
    Compare AR(3), Ridge, Random Forest and XGBoost.

    All models use exactly the same temporal windows and the same
    training/validation indices as the advanced neural architectures.

    Target: yield at the last timestep of each sequence.

    AR(3): uses the three previous annual yields.
    Other models: use all tabular features from the four-year window.
    """

    if dataset.seq_len < 4:
        raise ValueError("AR(3) requires --seq-len 4 or greater.")

    train_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    if not len(train_idx) or not len(val_idx):
        raise ValueError("Classical baselines require non-empty train and validation sets.")

    train_data = _extract_classical_samples(dataset, train_idx)
    val_data = _extract_classical_samples(dataset, val_idx)
    X_train, X_ar_train, y_train = train_data["X"], train_data["X_ar3"], train_data["y"]
    X_val, X_ar_val, y_val = val_data["X"], val_data["X_ar3"], val_data["y"]
    zone_val, year_val = val_data["zones"], val_data["years"]

    if verbose:
        print("\n[Classical baselines]")
        print(f"  Training observations:   {len(y_train)}")
        print(f"  Validation observations: {len(y_val)}")
        print(f"  Temporal sequence length: {dataset.seq_len}")
        print(f"  Flattened feature count: {X_train.shape[1]}")

    # ---------------------------------------------------------
    # 2. Define the classical models
    # ---------------------------------------------------------

    models = {
        "AR(3)": LinearRegression(),

        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),

        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
    else:
        if verbose:
            print(
                "  WARNING: XGBoost is unavailable "
                f"({XGBOOST_IMPORT_ERROR}). Other models will continue."
            )
        logging.getLogger(__name__).warning(
            "XGBoost unavailable; continuing with the other classical models: %s",
            XGBOOST_IMPORT_ERROR
        )

    # ---------------------------------------------------------
    # 3. Train and evaluate
    # ---------------------------------------------------------

    metric_rows = []
    prediction_rows = []

    for name, model in models.items():

        if verbose:
            print(f"  Training {name}...")

        # AR uses historical yields only.
        if name == "AR(3)":
            Xtr = X_ar_train
            Xva = X_ar_val
        else:
            Xtr = X_train
            Xva = X_val

        model.fit(Xtr, y_train)
        y_pred = np.asarray(model.predict(Xva), dtype=float)

        metrics = checked_metrics_perf(y_val, y_pred)
        if metrics["status"] != "ok":
            message = (
                f"{name} produced invalid predictions; metrics withheld for all "
                f"{len(y_val)} validation observations."
            )
            print(f"  ERROR: {message}")
            logging.getLogger(__name__).error(message)
        elif verbose:
            print(
                f"    MAE={metrics['MAE']:.4f} | "
                f"RMSE={metrics['RMSE']:.4f} | "
                f"R2={metrics['R2']:.4f}"
            )

        metrics.update({
            "model": name,
            "split": split,
            "n_train": len(y_train),
            "n_val": len(y_val),
            "n_observations": metrics["n"]
        })

        metric_rows.append(metrics)

        prediction_values = (
            y_pred if len(y_pred) == len(y_val)
            else np.full(len(y_val), np.nan, dtype=float)
        )
        prediction_rows.append(
            pd.DataFrame({
                "zone": zone_val,
                "target_year": year_val,
                "window_index": val_idx,
                "yield_true": y_val,
                "yield_pred": prediction_values,
                "model": name,
                "split": split,
                "status": metrics["status"]
            })
        )

    if not XGBOOST_AVAILABLE:
        metric_rows.append({
            "MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"),
            "n": 0, "n_expected": len(y_val), "status": "unavailable",
            "model": "XGBoost", "split": split,
            "n_train": len(y_train), "n_val": len(y_val), "n_observations": 0
        })

    # ---------------------------------------------------------
    # 4. Save results
    # ---------------------------------------------------------

    results = pd.DataFrame(metric_rows)

    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        results.sort_values("RMSE", na_position="last").to_csv(
            (out_dir / "classical_baselines_results.csv").as_posix(),
            index=False
        )
    if write_outputs and prediction_rows:
        predictions = pd.concat(
            prediction_rows,
            ignore_index=True
        )

        predictions.to_csv(
            (out_dir / "classical_baselines_predictions.csv").as_posix(),
            index=False
        )

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  STACKING
# ═══════════════════════════════════════════════════════════════════════════════

def _fit_mlp(model: StackingMLPModel, X: np.ndarray, y: np.ndarray, device, epochs: int,
             lr: float, wd: float, batch_size: int = 16) -> StackingMLPModel:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(X).float().to(device)
    Yt = torch.from_numpy(y).float().to(device)
    n = len(Xt)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            out = model(Xt[b])
            loss = F.l1_loss(out, Yt[b]) + 0.5 * F.mse_loss(out, Yt[b])
            loss.backward()
            opt.step()
    model.eval()
    return model


def train_stacking_mlp(X_train, y_train, device, hidden_mult=2, dropout_rate=0.3, epochs=30,
                       lr=1e-3, weight_decay=1e-4) -> StackingMLPModel:
    model = StackingMLPModel(X_train.shape[1], hidden_mult, dropout_rate).to(device)
    return _fit_mlp(model, X_train, y_train, device, epochs, lr, weight_decay)


class PCALogRegStacking:
    """PCA + logistic regression on a high/low-yield label; the regression output is the
    mean training yield of the predicted class (coarse by construction: two values only)."""

    def __init__(self, n_components: int = 10):
        self.n_components = n_components
        self.logreg = LogisticRegression(max_iter=1000, random_state=42)
        self._fitted = False

    def fit(self, X: np.ndarray, y_reg: np.ndarray):
        n_comp = min(self.n_components, X.shape[1], X.shape[0] - 1)
        self.pca = PCA(n_components=n_comp, random_state=42)
        X_pca = self.pca.fit_transform(X)
        y_bin = (y_reg >= np.median(y_reg)).astype(int)
        if len(np.unique(y_bin)) < 2:
            y_bin[0] = 1 - y_bin[0]
        self.logreg.fit(X_pca, y_bin)
        self._class_means = {c: float(np.mean(y_reg[y_bin == c])) if (y_bin == c).any()
                             else float(np.mean(y_reg)) for c in (0, 1)}
        self._fitted = True
        return self

    def predict(self, X: np.ndarray):
        if not self._fitted:
            raise RuntimeError("PCALogRegStacking is not fitted")
        X_pca = self.pca.transform(X)
        proba = self.logreg.predict_proba(X_pca)[:, 1]
        labels = self.logreg.predict(X_pca)
        return (np.array([self._class_means[int(l)] for l in labels], dtype=np.float32),
                proba.astype(np.float32))


def build_meta_table(base_models, dataset, train_idx, val_idx, tab_scaler, yield_scaler, device):
    """Meta-features = last-step scaled inputs + base-model predictions (t/ha)."""
    ds = SubScaled(dataset, np.arange(len(dataset)), tab_scaler, yield_scaler)
    raw = np.array([ds[i]['tabular'].numpy()[-1] for i in range(len(ds))], dtype=np.float32)
    preds, y_true, zones = [], None, None
    for name, m in base_models.items():
        yt, yp, zs = predict_last(m, ds, yield_scaler, device)
        if len(yp) != len(ds) or not np.isfinite(yp).all():
            raise ValueError(
                f"Cannot build stacking features: {name} has non-finite "
                "or incomplete predictions."
            )
        preds.append(yp)
        y_true, zones = yt, zs
    X = np.concatenate([raw, np.column_stack(preds).astype(np.float32)], axis=1)
    mask = np.isfinite(y_true)
    pos = np.where(mask)[0]
    tr_set, va_set = set(int(i) for i in train_idx), set(int(i) for i in val_idx)
    return {'X': X[mask], 'y': y_true[mask].astype(np.float32), 'zones': zones[mask],
            'tr': np.array([k for k, o in enumerate(pos) if int(o) in tr_set], dtype=int),
            'va': np.array([k for k, o in enumerate(pos) if int(o) in va_set], dtype=int)}


def run_stacking_comparison(base_models, dataset, train_idx, val_idx, tab_scaler, yield_scaler,
                            device, out_dir: Path, stacking_mode: str = 'both', epochs: int = 30,
                            make_plots: bool = True) -> Dict[str, Dict]:
    """NOTE: the meta-learner is trained on in-sample predictions of the base models.
    Out-of-fold base predictions would be cleaner; see the notes of the revision."""
    t = build_meta_table(base_models, dataset, train_idx, val_idx, tab_scaler, yield_scaler, device)
    X, y, zones, tr, va = t['X'], t['y'], t['zones'], t['tr'], t['va']
    results: Dict[str, Dict] = {}
    if len(tr) < 3 or len(va) == 0:
        return results
    X_tr, y_tr, X_va, y_va = X[tr], y[tr], X[va], y[va]
    p = X.shape[1]

    # Zone-mean baseline (training mean of each zone)
    zm = {z: float(np.mean(y_tr[zones[tr] == z])) for z in np.unique(zones[tr])}
    gm = float(np.mean(y_tr))
    yh_b = np.array([zm.get(z, gm) for z in zones[va]], dtype=np.float32)
    mb = checked_metrics_perf(y_va, yh_b)
    mb['model'] = 'ZoneMean_Baseline'
    results['ZoneMean_Baseline'] = {'metrics': mb, 'y_true_val': y_va, 'y_pred_val': yh_b,
                                    'zones_val': zones[va]}

    if stacking_mode in ('mlp', 'both'):
        print("  [Stacking] Training MLP meta-learner (default config)...")
        sc = StandardScaler().fit(X_tr)
        X_tr_s, X_va_s = sc.transform(X_tr).astype(np.float32), sc.transform(X_va).astype(np.float32)
        X_all_s = sc.transform(X).astype(np.float32)
        mlp = train_stacking_mlp(X_tr_s, y_tr, device, epochs=epochs)
        with torch.no_grad():
            yh_va = mlp(torch.from_numpy(X_va_s).to(device)).cpu().numpy()
            yh_all = mlp(torch.from_numpy(X_all_s).to(device)).cpu().numpy()
        m = checked_metrics_perf(y_va, yh_va, p)
        m['model'] = 'MLP_Stacking'
        results['MLP_Stacking'] = {
            'metrics': m, 'y_true_val': y_va, 'y_pred_val': yh_va, 'zones_val': zones[va],
            'y_true_all': y, 'y_pred_all': yh_all, 'model': mlp, 'meta_scaler': sc,
            'X_tr_scaled': X_tr_s, 'y_true_tr': y_tr, 'X_val_scaled': X_va_s,
            'X_all_scaled': X_all_s, 'n_features': p}
        if make_plots and m["status"] == "ok":
            plot_parity(y_va, yh_va, out_dir / 'yield_parity_MLP_Stacking_val.png',
                        'MLP Stacking (validation)', model_name='MLP_Stacking')
            plot_residuals(y_va, yh_va, out_dir / 'yield_residual_hist_MLP_Stacking_val.png',
                           out_dir / 'yield_residual_qq_MLP_Stacking_val.png',
                           out_dir / 'yield_bland_altman_MLP_Stacking_val.png',
                           model_name='MLP_Stacking')

    if stacking_mode in ('pca_logreg', 'both'):
        print("  [Stacking] Training PCA+LogReg meta-learner…")
        pl = PCALogRegStacking(n_components=10).fit(X_tr, y_tr)
        yh_va, _ = pl.predict(X_va)
        yh_all, _ = pl.predict(X)
        m = checked_metrics_perf(y_va, yh_va, p)
        m['model'] = 'PCA_LogReg_Stacking'
        results['PCA_LogReg_Stacking'] = {
            'metrics': m, 'y_true_val': y_va, 'y_pred_val': yh_va, 'zones_val': zones[va],
            'y_true_all': y, 'y_pred_all': yh_all}
        if make_plots and m["status"] == "ok":
            plot_parity(y_va, yh_va, out_dir / 'yield_parity_PCA_LogReg_val.png',
                        'PCA+LogReg Stacking (validation)', model_name='PCA_LogReg_Stacking')
            plot_residuals(y_va, yh_va, out_dir / 'yield_residual_hist_PCA_LogReg_val.png',
                           out_dir / 'yield_residual_qq_PCA_LogReg_val.png',
                           out_dir / 'yield_bland_altman_PCA_LogReg_val.png',
                           model_name='PCA_LogReg_Stacking')
    return results


def tune_stacking_mlp(X_tr_s, y_tr, X_va_s, y_va, X_all_s, y_all, out_dir: Path, device,
                      trials: int = 10, n_features: Optional[int] = None) -> Dict:
    """Random search. WARNING: configurations are selected on the validation set, so the
    reported validation score of the tuned model is optimistic (use the zone-grouped CV
    for an unbiased estimate)."""
    rng = np.random.default_rng(42)
    rows, best = [], None
    print(f"  [Tuning MLP] Starting {trials} trials...")
    for i in range(trials):
        cfg = {'hidden_mult': int(rng.choice([1, 2, 3])), 'dropout': float(rng.choice([0.2, 0.3, 0.5])),
               'lr': float(rng.choice([1e-3, 3e-4, 1e-4])), 'weight_decay': float(rng.choice([1e-4, 5e-4, 1e-3])),
               'epochs': int(rng.choice([20, 30, 50]))}
        print(f"    Trial {i + 1}: {cfg}")
        model = StackingMLPModel(X_tr_s.shape[1], cfg['hidden_mult'], cfg['dropout']).to(device)
        model = _fit_mlp(model, X_tr_s, y_tr, device, cfg['epochs'], cfg['lr'], cfg['weight_decay'])
        with torch.no_grad():
            yh = model(torch.from_numpy(X_va_s).to(device)).cpu().numpy()
        m = checked_metrics_perf(y_va, yh, n_features)
        rows.append({**m, **cfg})
        if m["status"] != "ok":
            print("    WARNING: invalid validation predictions; trial excluded.")
            continue
        if best is None or m['RMSE'] < best['m']['RMSE']:
            best = {'model': model, 'cfg': cfg, 'm': m, 'yh': yh}
    pd.DataFrame(rows).to_csv((out_dir / 'tuning_results.csv').as_posix(), index=False)
    if best is None:
        raise RuntimeError("All MLP tuning trials produced invalid validation predictions.")
    with torch.no_grad():
        yh_all = best['model'](torch.from_numpy(X_all_s).to(device)).cpu().numpy()
    return {'model': best['model'], 'config': best['cfg'], 'metrics_val': best['m'],
            'y_pred_val': best['yh'], 'y_true_val': y_va, 'y_pred_all': yh_all,
            'y_true_all': y_all, 'X_val_scaled': X_va_s, 'X_all_scaled': X_all_s}


# ═══════════════════════════════════════════════════════════════════════════════
#  ZONE-GROUPED CROSS-VALIDATION (use --dyn-cv-folds 14 for leave-one-zone-out)
# ═══════════════════════════════════════════════════════════════════════════════

def dynamic_zone_grouped_cv(dataset: TabSeqDataset, args, out_dir: Path, device) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    zones = sorted(dataset.groups.keys())
    n_folds = max(2, min(args.dyn_cv_folds, len(zones)))
    folds = np.array_split(np.array(zones), n_folds)
    rows, pooled = [], {}

    def record_result(
        fold, name, metrics, val_zones, n_train, n_val,
        y_true=None, y_pred=None, pool=True
    ):
        rows.append({
            **metrics,
            "fold": fold,
            "model": name,
            "n_train": n_train,
            "n_val": n_val,
            "n_observations": metrics.get("n", 0),
            "val_zones": str(val_zones)
        })
        if not pool:
            return
        data = pooled.setdefault(name, {"t": [], "p": [], "valid": True})
        if metrics.get("status") != "ok" or y_true is None or y_pred is None:
            data["valid"] = False
            return
        data["t"].extend(np.asarray(y_true, dtype=float).tolist())
        data["p"].extend(np.asarray(y_pred, dtype=float).tolist())

    for k, vz in enumerate(folds):
        vz = list(vz)
        tr_idx = np.array([i for i, (z, *_) in enumerate(dataset.index) if z not in vz], dtype=int)
        va_idx = np.array([i for i, (z, *_) in enumerate(dataset.index) if z in vz], dtype=int)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        tr_idx, va_idx = build_common_valid_indices(
            dataset, tr_idx, va_idx, label=f"CV fold {k + 1}"
        )
        print(
            f"  CV fold {k + 1}/{n_folds}: held-out zones = {vz}; "
            f"train={len(tr_idx)}, validation={len(va_idx)}"
        )
        # Select epochs on training zones only, fitting inner scalers on inner-train.
        in_tr, in_va = split_temporal_by_zone(dataset, 0.2, subset=tr_idx, verbose=False)
        inner_tab_sc, inner_y_sc = fit_scalers(dataset, in_tr)
        trl, val = make_loaders(
            dataset, in_tr, in_va, inner_tab_sc, inner_y_sc, args.batch_size
        )
        base = build_base_neural_models(len(dataset.tab_cols), dataset.seq_len, args, device)
        initial_states, selected_epochs = {}, {}
        for name, model in base.items():
            initial_states[name] = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            _, best_epoch = train(
                model, trl, val, device, epochs=args.epochs, lr=args.lr,
                weight_decay=args.weight_decay, verbose=False,
                return_best_epoch=True
            )
            if best_epoch < 1:
                raise RuntimeError(
                    f"Could not select a valid training epoch for {name} "
                    f"in spatial CV fold {k + 1}."
                )
            selected_epochs[name] = best_epoch

        # Refit every advanced base model on the complete outer training fold.
        tab_sc, y_sc = fit_scalers(dataset, tr_idx)
        full_train_loader, empty_val_loader = make_loaders(
            dataset, tr_idx, np.array([], dtype=int), tab_sc, y_sc, args.batch_size
        )
        for name, model in base.items():
            model.load_state_dict(initial_states[name])
            train(
                model, full_train_loader, empty_val_loader, device,
                epochs=selected_epochs[name], lr=args.lr,
                weight_decay=args.weight_decay, verbose=False
            )

        val_ds = SubScaled(dataset, va_idx, tab_sc, y_sc)
        for name, model in base.items():
            y_true, y_pred, _ = predict_last(model, val_ds, y_sc, device)
            metrics = checked_metrics_perf(y_true, y_pred)
            if metrics["status"] != "ok":
                message = (
                    f"{name} produced invalid predictions in CV fold {k + 1}; "
                    f"metrics withheld for all {len(va_idx)} observations."
                )
                print(f"  ERROR: {message}")
                logging.getLogger(__name__).error(message)
            record_result(
                k + 1, name, metrics, vz, len(tr_idx), len(va_idx), y_true, y_pred
            )

        res = run_stacking_comparison(base, dataset, tr_idx, va_idx, tab_sc, y_sc, device, out_dir,
                                      stacking_mode=args.stacking_mode, epochs=args.dyn_cv_epochs,
                                      make_plots=False)
        for name, r in res.items():
            record_result(
                k + 1, name, r["metrics"], vz, len(tr_idx), len(va_idx),
                r["y_true_val"], r["y_pred_val"]
            )

        classical = evaluate_classical_baselines(
            dataset, tr_idx, va_idx, out_dir, write_outputs=False,
            split="spatial_cv", verbose=False
        )
        for result in classical.to_dict(orient="records"):
            record_result(
                k + 1, result["model"], result, vz, len(tr_idx), len(va_idx),
                pool=False
            )

    cv_df = pd.DataFrame(rows)
    if not cv_df.empty:
        cv_df = cv_df.sort_values(["fold", "RMSE"], na_position="last")
    cv_df.to_csv((out_dir / 'zone_cv_results.csv').as_posix(), index=False)
    cv_df.to_csv((out_dir / 'spatial_cv_comparison.csv').as_posix(), index=False)
    if cv_df.empty:
        print("  No CV results.")
        return cv_df
    valid_cv = cv_df[cv_df["status"] == "ok"]
    summary = valid_cv.groupby('model').agg({
        'MAE': ['mean', 'std'], 'RMSE': ['mean', 'std'], 'R2': ['mean', 'std']
    })
    summary.to_csv((out_dir / 'zone_cv_summary.csv').as_posix())
    pooled_rows = []
    for name, d in pooled.items():
        if d["valid"] and d["t"]:
            m = checked_metrics_perf(d["t"], d["p"])
        else:
            m = {
                "MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"),
                "n": 0, "status": "incomplete_or_invalid_folds"
            }
        m['model'] = name
        pooled_rows.append(m)
    pooled_df = pd.DataFrame(pooled_rows).sort_values("RMSE", na_position="last")
    pooled_df.to_csv((out_dir / 'zone_cv_pooled.csv').as_posix(), index=False)
    print("  Zone-grouped CV (per-fold mean/std):\n", summary)
    print("  Zone-grouped CV (pooled over folds):\n", pooled_df)
    return cv_df


# ═══════════════════════════════════════════════════════════════════════════════
#  EXPLAINABILITY (MLP meta-learner)
# ═══════════════════════════════════════════════════════════════════════════════

def explain_mlp_stacking(mlp_model: nn.Module, X_all_scaled: np.ndarray, feature_names: List[str],
                         tab_df: pd.DataFrame, out_dir: Path, device, n_background: int = 100):
    out_dir.mkdir(parents=True, exist_ok=True)
    mlp_model.eval()
    n_feat = X_all_scaled.shape[1]
    mean_abs_shap = np.zeros(n_feat)

    if HAS_SHAP:
        print("  [SHAP] Computing SHAP values for MLP meta-learner…")
        try:
            def _predict(x):
                with torch.no_grad():
                    return mlp_model(torch.from_numpy(x.astype(np.float32)).to(device)).cpu().numpy()
            rng = np.random.default_rng(0)
            bg = X_all_scaled[rng.choice(len(X_all_scaled), min(n_background, len(X_all_scaled)), replace=False)]
            X_exp = X_all_scaled[rng.choice(len(X_all_scaled), min(200, len(X_all_scaled)), replace=False)]
            shap_vals = shap.KernelExplainer(_predict, bg).shap_values(X_exp, nsamples=50)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]
            shap_vals = np.array(shap_vals)
            mean_abs_shap = np.abs(shap_vals).mean(axis=0)
            pd.DataFrame(shap_vals, columns=feature_names).to_csv(
                (out_dir / 'shap_values_mlp.csv').as_posix(), index=False)
            top_n = min(30, n_feat)
            order = np.argsort(mean_abs_shap)[::-1][:top_n]
            fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.32)))
            ax.barh(range(top_n), mean_abs_shap[order][::-1],
                    color=plt.cm.RdYlGn(np.linspace(0.2, 0.9, top_n)))
            ax.set_yticks(range(top_n))
            ax.set_yticklabels([feature_names[i] for i in order[::-1]], fontsize=8)
            ax.set_xlabel('Mean |SHAP value|')
            ax.set_title('SHAP Global Feature Importance — MLP Meta-Learner')
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig((out_dir / 'shap_feature_importance_mlp.png').as_posix(), dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"  [SHAP] Failed: {e}")
    else:
        print("  [SHAP] shap not installed — skipping (pip install shap)")

    saliency = np.zeros(n_feat)
    try:
        X_sal = torch.from_numpy(X_all_scaled).float().to(device).requires_grad_(True)
        grad = torch.autograd.grad(mlp_model(X_sal).sum(), X_sal)[0]
        saliency = grad.abs().detach().cpu().numpy().mean(axis=0)
        pd.DataFrame({'feature': feature_names, 'saliency': saliency}).sort_values(
            'saliency', ascending=False).to_csv((out_dir / 'saliency_values_mlp.csv').as_posix(), index=False)
    except Exception as e:
        print(f"  [Saliency] Failed: {e}")

    try:
        yield_vals = pd.to_numeric(tab_df['yield'], errors='coerce').values
        rows = []
        for fi, fname in enumerate(feature_names):
            pr = sr = pp = np.nan
            if fname in tab_df.columns and pd.api.types.is_numeric_dtype(tab_df[fname]):
                fv = pd.to_numeric(tab_df[fname], errors='coerce').values
                ok = np.isfinite(fv) & np.isfinite(yield_vals)
                if ok.sum() > 3 and np.std(fv[ok]) > 0:
                    pr, pp = stats.pearsonr(fv[ok], yield_vals[ok])
                    sr, _ = stats.spearmanr(fv[ok], yield_vals[ok])
            rows.append({'feature': fname, 'mean_abs_SHAP': float(mean_abs_shap[fi]),
                         'saliency': float(saliency[fi]), 'pearson_r': pr, 'p_pearson': pp,
                         'spearman_r': sr})
        comp = pd.DataFrame(rows)
        comp['rank_SHAP'] = comp['mean_abs_SHAP'].rank(ascending=False).astype(int)
        comp['rank_saliency'] = comp['saliency'].rank(ascending=False).astype(int)
        comp['rank_|pearson|'] = comp['pearson_r'].abs().rank(ascending=False)
        comp.sort_values('rank_SHAP').to_csv((out_dir / 'shap_vs_corr_table.csv').as_posix(), index=False)
    except Exception as e:
        print(f"  [Interpret] Comparison table failed: {e}")
    print("  [Interpret] Done.")


# ═══════════════════════════════════════════════════════════════════════════════
#  ABLATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_ablation(dataset, train_loader, val_loader, device, out_dir: Path, in_dim: int,
                 d_model: int, seq_len: int, args, tab_scaler, yield_scaler, train_idx, val_idx):
    builders = {
        'TimesNet_only': lambda: TimesNetModel(in_dim, d_model, 3, 32, 1, 0.3),
        'FEDformerLite_only': lambda: FEDformerLiteModel(in_dim, d_model, max(4, seq_len // 2), 1, 0.3),
        'TimeMixer_only': lambda: TimeMixerModel(in_dim, seq_len, d_model, 2, 1, 0.3),
    }
    variants = {}
    for name, build in builders.items():
        print(f"  [Ablation] Training {name}…")
        m = build().to(device)
        train(m, train_loader, val_loader, device, epochs=args.epochs, lr=args.lr,
              weight_decay=args.weight_decay, verbose=False)
        variants[name] = m
    met = evaluate_base_models(variants, dataset, val_idx, tab_scaler, yield_scaler, device,
                               out_dir, split='val', n_features=in_dim, plots=False, tag='_ablation')
    rows = met.to_dict('records')
    print("  [Ablation] Training Full_Ensemble (MLP stacking on ablation models)…")
    stk = run_stacking_comparison(variants, dataset, train_idx, val_idx, tab_scaler, yield_scaler,
                                  device, out_dir, stacking_mode='mlp', epochs=30, make_plots=False)
    if 'MLP_Stacking' in stk:
        r = dict(stk['MLP_Stacking']['metrics'])
        r['model'] = 'Full_Ensemble'
        rows.append(r)
    if rows:
        ab = pd.DataFrame(rows)
        ab.to_csv((out_dir / 'ablation_metrics.csv').as_posix(), index=False)
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for ax, metric in zip(axes, ['MAE', 'RMSE', 'R2']):
            ax.bar(ab['model'], ab[metric],
                   color=['#DD8452' if 'Ensemble' in m else '#4C72B0' for m in ab['model']])
            ax.set_title(metric)
            plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=8)
            ax.grid(axis='y', alpha=0.3)
        fig.suptitle('Ablation Study (validation): Base Models vs Full Ensemble', fontsize=13)
        plt.tight_layout()
        plt.savefig((out_dir / 'ablation_metrics.png').as_posix(), dpi=300, bbox_inches='tight')
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device('cuda' if (args.device == 'cuda' or
                                     (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    reports_dir = Path(args.out_patches) / 'reports_tab'
    reports_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=(reports_dir / "pipeline.log").as_posix(),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf-8"
    )
    logging.info("Starting tabular yield pipeline with args: %s", vars(args))

    # ── 1. Load data (NO merge of target-derived yield series) ───────────────────
    print('[1] Loading tabular agroecological data…')
    tab_df = load_tabular(Path(args.yields_csv))
    tab_df['year'] = tab_df['date'].dt.year
    tab_df['zone'] = tab_df['zone'].astype(str).str.strip()
    n_rows = len(tab_df)
    dup = int(tab_df.duplicated(['zone', 'year']).sum())
    if dup:
        raise ValueError(f"{dup} duplicated (zone, year) keys in {args.yields_csv}")
    print(f"  Rows: {n_rows} | zones: {tab_df['zone'].nunique()} | years: {tab_df['year'].nunique()}")
    synth_reg = load_synth_by_region(Path(args.synthetic_by_region_dir))
    synth_nat = load_national_total(Path(args.synthetic_total_csv))
    audit_supplementary(tab_df, synth_reg, synth_nat, reports_dir)
    assert len(tab_df) == n_rows, "row count changed during loading"

    # ── 2. Blockchain (optional) ─────────────────────────────────────────────────
    if args.blockchain:
        print('[2] Creating blockchain records (optional)…')
        print(f"  Blockchain records: {len(create_region_yield_blockchain(tab_df, reports_dir))}")

    # ── 3. Dataset & strict temporal split ───────────────────────────────────────
    stride = args.stride if args.stride > 0 else args.seq_len
    print(f'[3] Building sequences (T={args.seq_len}, stride={stride})…')
    dataset = TabSeqDataset(tab_df, seq_len=args.seq_len, stride=stride)
    if len(dataset) == 0:
        print('Empty dataset.')
        return
    train_idx, val_idx = split_temporal_by_zone(dataset, split_ratio=0.2)
    if len(val_idx) == 0:
        print('No validation sequences: reduce --seq-len or --stride.')
        return
    train_idx, val_idx = build_common_valid_indices(
        dataset, train_idx, val_idx, label="Main temporal split"
    )
    predictor_audit = audit_predictor_roles(
        dataset, np.concatenate([train_idx, val_idx]), reports_dir
    )
    write_common_sample_manifest(dataset, train_idx, val_idx, reports_dir)
    verify_no_data_leakage(dataset, train_idx, val_idx, reports_dir)
    in_dim, seq_len = len(dataset.tab_cols), dataset.seq_len

    yv = pd.to_numeric(tab_df['yield'], errors='coerce')
    suspicious = {}
    for c in dataset.tab_cols:
        r = pd.to_numeric(tab_df[c], errors='coerce').corr(yv)
        if pd.notna(r) and abs(r) > 0.95:
            suspicious[c] = float(r)
    if suspicious:
        print(f"  WARNING: input columns almost collinear with the target: {suspicious}")
    covered = sorted({y for (_, _, _, ys) in dataset.index for y in ys})
    all_years = sorted(int(y) for y in tab_df['year'].dropna().unique())
    report = {
        'n_rows_zone_year': n_rows, 'n_zones': int(tab_df['zone'].nunique()),
        'years': [all_years[0], all_years[-1]], 'years_not_covered_by_windows': sorted(set(all_years) - set(covered)),
        'seq_len': seq_len, 'stride': stride, 'n_sequences': len(dataset),
        'n_train_sequences': int(len(train_idx)), 'n_val_sequences': int(len(val_idx)),
        'common_train_observations': int(len(train_idx)),
        'common_validation_observations': int(len(val_idx)),
        'predictor_audit_status': predictor_audit['status'],
        'n_input_features': in_dim, 'input_features': dataset.tab_cols,
        'excluded_columns': dataset.excluded_cols, 'good_year_aux_target': dataset.good_year_col,
        'n_columns_in_table': int(tab_df.shape[1]), 'suspicious_collinear_inputs': suspicious,
    }
    (reports_dir / 'sample_size_report.json').write_text(json.dumps(report, indent=2, default=_json_default))
    print(f"  Sequences: {len(dataset)} (train {len(train_idx)}, val {len(val_idx)}) | in_dim={in_dim}")

    tab_scaler, yield_scaler = fit_scalers(dataset, train_idx)
    train_loader, val_loader = make_loaders(dataset, train_idx, val_idx, tab_scaler, yield_scaler,
                                            args.batch_size)

    # ── 4. Base models ───────────────────────────────────────────────────────────
    print('[4] Training base models: TimesNet, FEDformerLite, TimeMixer…')
    base_models = build_base_neural_models(in_dim, seq_len, args, device)
    train_base_models(base_models, train_loader, val_loader, device, args)

    # ── 5. Evaluate base models: validation (reported) + train (diagnostic) ──────
    print('[5] Evaluating base models…')
    met_val = evaluate_base_models(base_models, dataset, val_idx, tab_scaler, yield_scaler, device,
                                   reports_dir, 'val', in_dim)
    met_tr = evaluate_base_models(base_models, dataset, train_idx, tab_scaler, yield_scaler, device,
                                  reports_dir, 'train', in_dim, plots=False)
    met_base = pd.concat([met_val, met_tr], ignore_index=True)
    if not met_base.empty:
        met_base.to_csv((reports_dir / 'metrics_base_models.csv').as_posix(), index=False)
    if not met_val.empty:
        plot_model_comparison(met_val, reports_dir / 'model_comparison_base.png',
                              'Base Models (validation)')

    # ── 5b. Classical baselines on the exact same common windows ─────────────────
    classical_results = evaluate_classical_baselines(
        dataset, train_idx, val_idx, reports_dir, write_outputs=True
    )

    # ── 6. Stacking ──────────────────────────────────────────────────────────────
    print('[6] Running stacking comparison…')
    stk_results = run_stacking_comparison(base_models, dataset, train_idx, val_idx, tab_scaler,
                                          yield_scaler, device, reports_dir,
                                          stacking_mode=args.stacking_mode, epochs=30)

    # ── 7. Tuning (selection on validation: optimistic, flagged) ─────────────────
    feature_names = list(dataset.tab_cols) + list(base_models.keys())
    if args.run_tuning and 'MLP_Stacking' in stk_results:
        print('[7] Hyperparameter tuning for MLP stacking (selected on validation → optimistic)…')
        b = stk_results['MLP_Stacking']
        best = tune_stacking_mlp(b['X_tr_scaled'], b['y_true_tr'], b['X_val_scaled'], b['y_true_val'],
                                 b['X_all_scaled'], b['y_true_all'], reports_dir, device,
                                 trials=args.tuning_trials, n_features=b['n_features'])
        mt = dict(best['metrics_val'])
        mt['model'] = 'MLP_Stacking_Tuned'
        stk_results['MLP_Stacking_Tuned'] = {
            'metrics': mt, 'y_true_val': best['y_true_val'], 'y_pred_val': best['y_pred_val'],
            'zones_val': b['zones_val'], 'y_true_all': best['y_true_all'],
            'y_pred_all': best['y_pred_all'], 'model': best['model'],
            'X_val_scaled': best['X_val_scaled'], 'X_all_scaled': best['X_all_scaled'],
            'config': best['config']}
        print(f"    Best config: {best['config']}")
        print(f"    Val MAE={mt['MAE']:.4f} RMSE={mt['RMSE']:.4f} R2={mt['R2']:.4f}")
        plot_parity(best['y_true_val'], best['y_pred_val'],
                    reports_dir / 'yield_parity_MLP_Stacking_Tuned_val.png',
                    'Tuned MLP Stacking (validation)', model_name='MLP_Tuned')
        plot_residuals(best['y_true_val'], best['y_pred_val'],
                       reports_dir / 'yield_residual_hist_MLP_Tuned_val.png',
                       reports_dir / 'yield_residual_qq_MLP_Tuned_val.png',
                       reports_dir / 'yield_bland_altman_MLP_Tuned_val.png', model_name='MLP_Tuned')

    # ── 8. All validation metrics ────────────────────────────────────────────────
    rows = met_val.to_dict('records') if not met_val.empty else []
    for name, v in stk_results.items():
        r = dict(v['metrics'])
        r['model'], r['split'] = name, 'val'
        rows.append(r)
    rows.extend(classical_results.to_dict(orient='records'))
    met_all = pd.DataFrame(rows)
    if not met_all.empty:
        met_all['n_observations'] = pd.to_numeric(
            met_all.get('n', 0), errors='coerce'
        ).fillna(0).astype(int)
        valid_comparison = met_all[met_all.get('status', 'ok') == 'ok']
        if not valid_comparison.empty and (
            valid_comparison['n_observations'] != len(val_idx)
        ).any():
            raise RuntimeError(
                "Validation comparison is not using the same observations "
                "for every valid model."
            )
        met_all = met_all.sort_values('RMSE', ascending=True, na_position='last')
        met_all.to_csv(
            (reports_dir / 'advanced_vs_classical_comparison.csv').as_posix(),
            index=False
        )
        met_all.to_csv(
            (reports_dir / 'model_comparison_metrics_all.csv').as_posix(),
            index=False
        )
        plot_model_comparison(met_all, reports_dir / 'model_comparison_all.png',
                              'All Models (validation): Advanced + Classical')
        plot_single_metric_comparison(
            met_all, 'RMSE', reports_dir / 'model_comparison.png',
            'Advanced vs Classical Models — Validation RMSE'
        )
        plot_single_metric_comparison(
            met_all, 'MAE', reports_dir / 'model_comparison_mae.png',
            'Advanced vs Classical Models — Validation MAE'
        )

    # ── 9. Paired t-test (unit = zone, df = n_zones - 1) ─────────────────────────
    if 'MLP_Stacking_Tuned' in stk_results and 'PCA_LogReg_Stacking' in stk_results:
        a, c = stk_results['MLP_Stacking_Tuned'], stk_results['PCA_LogReg_Stacking']
        t_res = corrected_paired_ttest(
            a['y_true_val'], a['y_pred_val'], c['y_pred_val'], a['zones_val']
        )
        print(f"  Paired t-test (MLP_Tuned vs PCA+LogReg): {t_res}")
        (reports_dir / 'corrected_ttest_mlp_tuned_vs_pcalogreg.json').write_text(
            json.dumps(t_res, indent=2, default=_json_default))

    # ── 10. Explainability ───────────────────────────────────────────────────────
    expl_key = 'MLP_Stacking_Tuned' if 'MLP_Stacking_Tuned' in stk_results else 'MLP_Stacking'
    if args.explain and expl_key in stk_results:
        print(f'[10] SHAP / saliency for {expl_key}…')
        explain_mlp_stacking(stk_results[expl_key]['model'], stk_results[expl_key]['X_all_scaled'],
                             feature_names, tab_df, reports_dir, device)

    # ── 11. Pruning (evaluated on validation only) ───────────────────────────────
    if args.run_pruning and 'MLP_Stacking_Tuned' in stk_results:
        from torch.nn.utils import prune as _prune
        print('[11] Weight pruning of the tuned MLP (validation)…')
        r = stk_results['MLP_Stacking_Tuned']
        X_va_s, y_va, model = r['X_val_scaled'], r['y_true_val'], r['model']
        p_feat = X_va_s.shape[1]
        with torch.no_grad():
            yh = model(torch.from_numpy(X_va_s).to(device)).cpu().numpy()
        pr_rows = [{'prune_amount': 0.0, 'n_params': sum(p.numel() for p in model.parameters()),
                    **metrics_perf(y_va, yh, p_feat)}]
        for amt in [0.1, 0.2, 0.3, 0.5, 0.7]:
            pm = copy.deepcopy(model).to(device)
            for m in pm.modules():
                if isinstance(m, nn.Linear):
                    _prune.l1_unstructured(m, name='weight', amount=amt)
            n_nz = sum(int(m.weight_mask.sum()) for m in pm.modules() if isinstance(m, nn.Linear))
            pm.eval()
            with torch.no_grad():
                yh = pm(torch.from_numpy(X_va_s).to(device)).cpu().numpy()
            perf = metrics_perf(y_va, yh, p_feat)
            pr_rows.append({'prune_amount': amt, 'n_params': n_nz, **perf})
            print(f"    sparsity={amt:.0%} → MAE={perf['MAE']:.4f} R²={perf['R2']:.4f}")
        pr_df = pd.DataFrame(pr_rows)
        pr_df.to_csv((reports_dir / 'pruning_results_tuned.csv').as_posix(), index=False)
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax2 = ax1.twinx()
        ax1.plot(pr_df['prune_amount'] * 100, pr_df['MAE'], marker='o', color='#4C72B0', label='MAE')
        ax2.plot(pr_df['prune_amount'] * 100, pr_df['R2'], marker='s', color='#DD8452',
                 linestyle='--', label='R²')
        ax1.set_xlabel('Sparsity (% weights pruned)')
        ax1.set_ylabel('MAE (t/ha)', color='#4C72B0')
        ax2.set_ylabel('R²', color='#DD8452')
        l1, b1 = ax1.get_legend_handles_labels()
        l2, b2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, b1 + b2, loc='upper left')
        plt.title('Tuned MLP Pruning (validation)')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig((reports_dir / 'pruning_results_tuned.png').as_posix(), dpi=300, bbox_inches='tight')
        plt.close()

    # ── 12. Input statistics ─────────────────────────────────────────────────────
    try:
        analyze_input_data(tab_df, reports_dir)
    except Exception as e:
        print(f"  Data stats failed: {e}")

    # ── 13. Zone-grouped CV ──────────────────────────────────────────────────────
    if args.run_dyn_cv:
        print('[13] Zone-grouped cross-validation…')
        dynamic_zone_grouped_cv(dataset, args, reports_dir, device)

    # ── 14. Ablation ─────────────────────────────────────────────────────────────
    if args.run_ablation:
        print('[14] Ablation study…')
        run_ablation(dataset, train_loader, val_loader, device, reports_dir, in_dim, args.d_model,
                     seq_len, args, tab_scaler, yield_scaler, train_idx, val_idx)

    # ── 15. rendu.json ───────────────────────────────────────────────────────────
    print('[15] Exporting summary to rendu.json…')
    rendu = {'args': vars(args), 'dataset': report,
             'base_models': met_base.to_dict(orient='records') if not met_base.empty else [],
             'stacking': {}}
    for name, v in stk_results.items():
        rendu['stacking'][name] = dict(v['metrics'])
        if 'config' in v:
            rendu['stacking'][name]['best_config'] = v['config']
    for key, fname, kind in [('classical_baselines', 'classical_baselines_results.csv', 'csv'),
                             ('advanced_vs_classical', 'advanced_vs_classical_comparison.csv', 'csv'),
                             ('ablation', 'ablation_metrics.csv', 'csv'),
                             ('tuning', 'tuning_results.csv', 'csv'),
                             ('pruning', 'pruning_results_tuned.csv', 'csv'),
                             ('dynamic_cv_pooled', 'zone_cv_pooled.csv', 'csv'),
                             ('spatial_cv_comparison', 'spatial_cv_comparison.csv', 'csv'),
                             ('paired_ttest', 'corrected_ttest_mlp_tuned_vs_pcalogreg.json', 'json')]:
        pth = reports_dir / fname
        if pth.exists():
            rendu[key] = (pd.read_csv(pth).to_dict(orient='records') if kind == 'csv'
                          else json.loads(pth.read_text()))
    (reports_dir / 'rendu.json').write_text(json.dumps(rendu, indent=2, ensure_ascii=False,
                                                       default=_json_default), encoding='utf-8')
    print(f'    → {reports_dir / "rendu.json"}')
    print(f'\n[Done] Reports written to: {reports_dir}')


if __name__ == '__main__':
    main()