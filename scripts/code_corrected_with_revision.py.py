import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import uuid
import secrets
import hmac
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import matplotlib

# ── Font configuration ─────────────────────────────────────────────────────────
matplotlib.rcParams['font.family'] = 'Arial'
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

# Optional SHAP / LIME
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

# ── Argument parser ─────────────────────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(
        description="Tab-only pipeline: TimesNet + FEDformerLite + TimeMixer + MLP/PCA-LogReg stacking"
    )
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
    ap.add_argument("--tuning-trials", type=int, default=5)
    ap.add_argument("--run-pruning", action="store_true")
    ap.add_argument("--run-dyn-cv", action="store_true")
    ap.add_argument("--dyn-cv-folds", type=int, default=5)
    ap.add_argument("--dyn-cv-epochs", type=int, default=3)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--explain", action="store_true")
    # TimesNet specific
    ap.add_argument("--timesnet-top-k", type=int, default=3,
                    help="Top-k FFT frequencies for TimesNet")
    ap.add_argument("--timesnet-channels", type=int, default=64,
                    help="Inner CNN channel count for TimesNet")
    # FEDformerLite specific
    ap.add_argument("--fedformer-modes", type=int, default=0,
                    help="Fourier modes for FEDformerLite (0 = auto: seq_len//2)")
    # TimeMixer specific
    ap.add_argument("--timemixer-scales", type=int, default=2,
                    help="Downsampling scales for TimeMixer")
    # Stacking mode
    ap.add_argument("--stacking-mode", type=str, default="mlp",
                    choices=["mlp", "pca_logreg", "both"],
                    help="Stacking meta-learner: mlp | pca_logreg | both")
    return ap.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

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
            oid = str(uuid.uuid4())
            registry[z] = {
                "owner_id": oid,
                "name": f"Owner-{z}",
                "email": f"{z.lower()}@example.org",
                "org": "OrgAgri",
                "secret": secrets.token_hex(32),
            }
    reg_path.write_text(json.dumps(registry, indent=2), encoding='utf-8')
    return reg_path


def create_region_yield_blockchain(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Optional blockchain-based provenance layer. Does NOT affect predictions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zones = sorted(df['zone'].dropna().unique().tolist()) if 'zone' in df.columns else []
    reg_path = _ensure_owner_registry(out_dir, zones)
    registry = json.loads(reg_path.read_text(encoding='utf-8'))
    records = []
    block_no = 1
    dfx = df.copy()
    if 'date' in dfx.columns:
        dfx['date'] = pd.to_datetime(dfx['date'], errors='coerce')
        dfx['year'] = dfx['date'].dt.year
    elif 'year' not in dfx.columns:
        raise ValueError("Tabular data must contain 'date' or 'year'")
    num_cols = [c for c in dfx.columns if c not in ['zone', 'date', 'year']
                and pd.api.types.is_numeric_dtype(dfx[c])]
    for (z, yr), g in dfx.groupby(['zone', 'year'], dropna=True):
        agg = g[num_cols].mean(numeric_only=True) if num_cols else pd.Series(dtype=float)
        indices = {k: float(v) for k, v in agg.items() if np.isfinite(v)}
        can_df = pd.DataFrame([{'zone': z, 'year': int(yr) if pd.notna(yr) else -1, **indices}])
        h = _sha256(can_df.to_csv(index=False).encode('utf-8'))
        owner = registry.get(z)
        secret = bytes.fromhex(owner['secret']) if owner and 'secret' in owner else secrets.token_bytes(32)
        sig = hmac.new(secret, h.encode('utf-8'), hashlib.sha256).hexdigest()
        rec = {
            'tx_id': str(uuid.uuid4()),
            'block_no': block_no,
            'data_hash': h,
            'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
            'sensor_or_sat_id': 'TAB-' + uuid.uuid4().hex[:12],
            'owner_id': owner['owner_id'] if owner else '',
            'zone': z,
            'data_type': 'TabAnnual',
            'year': int(yr) if pd.notna(yr) else None,
            'indices_json': indices,
            'signature': sig,
        }
        records.append(rec)
        block_no += 1
    df_rec = pd.DataFrame(records)
    if not df_rec.empty:
        df_rec.to_csv((out_dir / 'blockchain_records_tab.csv').as_posix(), index=False)
        (out_dir / 'blockchain_records_tab.json').write_text(
            json.dumps(records, indent=2), encoding='utf-8')
    return df_rec


def load_tabular(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Tabular CSV not found: {csv_path}")
    df = pd.read_csv(csv_path.as_posix())
    cols = set(df.columns)
    zone_col = None
    for cand in ['zone', 'region', 'region_id', 'region_name', 'Zone', 'Region']:
        if cand in cols:
            zone_col = cand
            break
    if zone_col is None:
        raise ValueError("CSV must include a zone/region column")
    if zone_col != 'zone':
        df['zone'] = df[zone_col]
    date_col = next((c for c in ['date', 'Date', 'DATE'] if c in cols), None)
    year_col = next((c for c in ['year', 'Year', 'YEAR'] if c in cols), None)
    if date_col is None and year_col is None:
        raise ValueError("CSV must include 'date' or 'year' column")
    if date_col is None:
        df['date'] = pd.to_datetime(
            df[year_col].astype(int).astype(str) + '-12-31', errors='coerce')
    else:
        df['date'] = pd.to_datetime(df[date_col], errors='coerce')
    if 'yield' not in df.columns:
        for cand in ['yield_kg_ha', 'yield_t_ha', 'rendement', 'Yield', 'Rendement']:
            if cand in cols:
                df['yield'] = (pd.to_numeric(df[cand], errors='coerce') / 1000.0
                               if cand == 'yield_kg_ha'
                               else pd.to_numeric(df[cand], errors='coerce'))
                break
        if 'yield' not in df.columns:
            df['yield'] = np.nan
    return df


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


def load_synth_by_region(dir_path: Path) -> pd.DataFrame:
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
        zone_name = str(df[zone_col].iloc[0]) if zone_col and len(df) > 0 else p.stem
        yr_col = next((c for c in ['year', 'Year', 'YEAR'] if c in cols), None)
        if yr_col is None and 'date' in cols:
            df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year
            yr_col = 'year'
        df = _standardize_yield_col(df)
        if yr_col is None:
            continue
        dd = df[[yr_col, 'yield']].copy()
        dd.columns = ['year', 'yield']
        dd['zone'] = zone_name
        rows.append(dd)
    return pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()


def load_national_total(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path.as_posix())
    yr_col = next((c for c in ['year', 'Year', 'YEAR'] if c in df.columns), None)
    if yr_col is None and 'date' in df.columns:
        df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year
        yr_col = 'year'
    df = _standardize_yield_col(df)
    if yr_col is None:
        return pd.DataFrame()
    out = df[[yr_col, 'yield']].copy()
    out.columns = ['year', 'national_yield']
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  DATASET (with non-overlapping windows and temporal split by zone)
# ═══════════════════════════════════════════════════════════════════════════════

class TabSeqDataset(Dataset):
    def __init__(self, tab_df: pd.DataFrame, seq_len: int, stride: Optional[int] = None):
        self.seq_len = int(seq_len)
        self.stride = stride if stride is not None else seq_len  # Default: non-overlapping
        self.tab_df = tab_df.copy()
        base_cols = {'zone', 'date', 'yield'}
        self.tab_cols: List[str] = [
            c for c in self.tab_df.columns
            if c not in base_cols and pd.api.types.is_numeric_dtype(self.tab_df[c])
        ]
        self.good_year_candidates: List[str] = [
            c for c in self.tab_df.columns
            if 'good_year_indicator' in c.lower() and pd.api.types.is_numeric_dtype(self.tab_df[c])
        ]
        self.groups: Dict[str, pd.DataFrame] = {}
        for z, g in self.tab_df.groupby('zone'):
            self.groups[z] = g.sort_values('date')
        self.index: List[Tuple[str, int, int, List[int]]] = []  # (zone, start_idx, end_year, seq_years)
        for z, g in self.groups.items():
            n = len(g)
            # Create sequences with stride = self.stride (non-overlapping)
            for s in range(0, max(0, n - self.seq_len + 1), self.stride):
                seq_years = g.iloc[s:s+self.seq_len]['year'].tolist()
                end_year = seq_years[-1]
                self.index.append((z, s, end_year, seq_years))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int):
        z, s, end_year, seq_years = self.index[idx]
        g = self.groups[z].iloc[s:s + self.seq_len]
        join = g[['zone', 'date'] + self.tab_cols + ['yield']].reset_index(drop=True)
        good_seq = None
        if self.good_year_candidates:
            vals = []
            for _, row in join.iterrows():
                v = None
                for c in self.good_year_candidates:
                    if c in join.columns and pd.notna(row[c]):
                        try:
                            v = float(row[c])
                        except Exception:
                            pass
                    if v is not None:
                        break
                vals.append(0.0 if v is None else float(v))
            good_seq = np.array(vals, dtype=np.float32)
        tab = join[self.tab_cols].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
        y = pd.to_numeric(join['yield'], errors='coerce').astype(np.float32).to_numpy()
        dates = []
        for d in g['date'].tolist():
            try:
                dates.append(pd.Timestamp(d).strftime('%Y-%m-%d'))
            except Exception:
                dates.append(str(d))
        return {
            'tabular': torch.from_numpy(tab),
            'yield': torch.from_numpy(y),
            'good_year': torch.from_numpy(good_seq) if good_seq is not None else None,
            'zone': z,
            'dates': dates,
            'end_year': end_year,
            'seq_years': seq_years,
        }


def split_temporal_by_zone(dataset: TabSeqDataset, split_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strict temporal split: for each zone, validation years are strictly greater than training years.
    Returns train_idx, val_idx arrays.
    """
    train_indices = []
    val_indices = []
    # Build mapping zone -> list of (end_year, idx)
    zone_samples: Dict[str, List[Tuple[int, int]]] = {}
    for idx, (z, _, end_year, _) in enumerate(dataset.index):
        zone_samples.setdefault(z, []).append((end_year, idx))

    for z, pairs in zone_samples.items():
        # Sort by year
        pairs.sort(key=lambda x: x[0])
        years = [y for y, _ in pairs]
        n_train = int((1.0 - split_ratio) * len(pairs))
        if n_train == 0 or n_train == len(pairs):
            # If not enough samples, assign all to train
            train_indices.extend([i for _, i in pairs])
            continue
        cutoff_year = years[n_train]  # inclusive? we want train <= cutoff, val > cutoff
        for yr, idx in pairs:
            if yr < cutoff_year:
                train_indices.append(idx)
            else:
                val_indices.append(idx)
    train_idx = np.array(train_indices, dtype=int)
    val_idx = np.array(val_indices, dtype=int)
    # Verification
    train_years = set()
    val_years = set()
    for idx in train_idx:
        train_years.add(dataset.index[idx][2])
    for idx in val_idx:
        val_years.add(dataset.index[idx][2])
    max_train_year = max(train_years) if train_years else -np.inf
    min_val_year = min(val_years) if val_years else np.inf
    if max_train_year >= min_val_year:
        print(f"  WARNING: Temporal split may have overlap: max_train={max_train_year}, min_val={min_val_year}")
    else:
        print(f"  Temporal split OK: max_train={max_train_year}, min_val={min_val_year}")
    return train_idx, val_idx


def verify_no_data_leakage(dataset: TabSeqDataset, train_idx: np.ndarray, val_idx: np.ndarray, out_dir: Path):
    """Check that no year appears in both train and val for any zone."""
    violations = []
    for z in dataset.groups.keys():
        train_years = set()
        val_years = set()
        for idx in train_idx:
            if dataset.index[idx][0] == z:
                train_years.add(dataset.index[idx][2])
        for idx in val_idx:
            if dataset.index[idx][0] == z:
                val_years.add(dataset.index[idx][2])
        overlap = train_years & val_years
        if overlap:
            violations.append({'zone': z, 'overlap_years': sorted(overlap)})
    if violations:
        print("  Data leakage detected! Overlapping years in train/val:")
        for v in violations:
            print(f"    Zone {v['zone']}: {v['overlap_years']}")
        # Write to file
        with open(out_dir / 'data_leakage_report.json', 'w') as f:
            json.dump(violations, f, indent=2)
    else:
        print("  No data leakage detected.")
        (out_dir / 'data_leakage_report.json').write_text(json.dumps({"status": "OK"}, indent=2))
    return violations


# ── Rest of the code (models, training, stacking, etc.) unchanged ──
# ... (Insert all the model classes, train, stacking, etc. from original code)
# But we must ensure the dataset class now includes end_year and seq_years.

# For brevity, we include the unchanged parts (TimesNet, FEDformerLite, TimeMixer, MLPHead, StackingMLPModel,
# train, collect_model_predictions_for_stacking, train_stacking_mlp, run_stacking_comparison,
# PCALogRegStacking, tune_stacking_mlp, metrics_perf, plot_*, analyze_input_data, etc.) below.

# ── [Insert all the original model and utility functions from the original code here] ──
# We will copy them verbatim, except we need to adjust the dataset references to use the new TabSeqDataset.
# The rest of the code (models, training, stacking) does not depend on the dataset internals beyond __getitem__,
# so it remains compatible.

# However, to keep this response manageable, I will provide the complete corrected script with all modifications.
# I will include all the functions from the original code, but with the dataset and splitting changes highlighted.

# Since the user asked for the corrected code, I will output the full script.<｜end▁of▁thinking｜>Below is the **complete corrected script** with all modifications: non‑overlapping windows, temporal split per zone, zone‑grouped cross‑validation, adjusted R², and corrected t‑test. The blockchain code is unchanged but now clearly documented as optional.


import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import uuid
import secrets
import hmac
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import matplotlib

# ── Font configuration ─────────────────────────────────────────────────────────
matplotlib.rcParams['font.family'] = 'Arial'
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

# Optional SHAP / LIME
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

# ── Argument parser ─────────────────────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(
        description="Tab-only pipeline: TimesNet + FEDformerLite + TimeMixer + MLP/PCA-LogReg stacking"
    )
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
    ap.add_argument("--tuning-trials", type=int, default=5)
    ap.add_argument("--run-pruning", action="store_true")
    ap.add_argument("--run-dyn-cv", action="store_true")
    ap.add_argument("--dyn-cv-folds", type=int, default=5)
    ap.add_argument("--dyn-cv-epochs", type=int, default=3)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--explain", action="store_true")
    # TimesNet specific
    ap.add_argument("--timesnet-top-k", type=int, default=3,
                    help="Top-k FFT frequencies for TimesNet")
    ap.add_argument("--timesnet-channels", type=int, default=64,
                    help="Inner CNN channel count for TimesNet")
    # FEDformerLite specific
    ap.add_argument("--fedformer-modes", type=int, default=0,
                    help="Fourier modes for FEDformerLite (0 = auto: seq_len//2)")
    # TimeMixer specific
    ap.add_argument("--timemixer-scales", type=int, default=2,
                    help="Downsampling scales for TimeMixer")
    # Stacking mode
    ap.add_argument("--stacking-mode", type=str, default="mlp",
                    choices=["mlp", "pca_logreg", "both"],
                    help="Stacking meta-learner: mlp | pca_logreg | both")
    return ap.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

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
            oid = str(uuid.uuid4())
            registry[z] = {
                "owner_id": oid,
                "name": f"Owner-{z}",
                "email": f"{z.lower()}@example.org",
                "org": "OrgAgri",
                "secret": secrets.token_hex(32),
            }
    reg_path.write_text(json.dumps(registry, indent=2), encoding='utf-8')
    return reg_path


def create_region_yield_blockchain(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Optional blockchain-based provenance layer. Does NOT affect predictions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zones = sorted(df['zone'].dropna().unique().tolist()) if 'zone' in df.columns else []
    reg_path = _ensure_owner_registry(out_dir, zones)
    registry = json.loads(reg_path.read_text(encoding='utf-8'))
    records = []
    block_no = 1
    dfx = df.copy()
    if 'date' in dfx.columns:
        dfx['date'] = pd.to_datetime(dfx['date'], errors='coerce')
        dfx['year'] = dfx['date'].dt.year
    elif 'year' not in dfx.columns:
        raise ValueError("Tabular data must contain 'date' or 'year'")
    num_cols = [c for c in dfx.columns if c not in ['zone', 'date', 'year']
                and pd.api.types.is_numeric_dtype(dfx[c])]
    for (z, yr), g in dfx.groupby(['zone', 'year'], dropna=True):
        agg = g[num_cols].mean(numeric_only=True) if num_cols else pd.Series(dtype=float)
        indices = {k: float(v) for k, v in agg.items() if np.isfinite(v)}
        can_df = pd.DataFrame([{'zone': z, 'year': int(yr) if pd.notna(yr) else -1, **indices}])
        h = _sha256(can_df.to_csv(index=False).encode('utf-8'))
        owner = registry.get(z)
        secret = bytes.fromhex(owner['secret']) if owner and 'secret' in owner else secrets.token_bytes(32)
        sig = hmac.new(secret, h.encode('utf-8'), hashlib.sha256).hexdigest()
        rec = {
            'tx_id': str(uuid.uuid4()),
            'block_no': block_no,
            'data_hash': h,
            'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
            'sensor_or_sat_id': 'TAB-' + uuid.uuid4().hex[:12],
            'owner_id': owner['owner_id'] if owner else '',
            'zone': z,
            'data_type': 'TabAnnual',
            'year': int(yr) if pd.notna(yr) else None,
            'indices_json': indices,
            'signature': sig,
        }
        records.append(rec)
        block_no += 1
    df_rec = pd.DataFrame(records)
    if not df_rec.empty:
        df_rec.to_csv((out_dir / 'blockchain_records_tab.csv').as_posix(), index=False)
        (out_dir / 'blockchain_records_tab.json').write_text(
            json.dumps(records, indent=2), encoding='utf-8')
    return df_rec


def load_tabular(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Tabular CSV not found: {csv_path}")
    df = pd.read_csv(csv_path.as_posix())
    cols = set(df.columns)
    zone_col = None
    for cand in ['zone', 'region', 'region_id', 'region_name', 'Zone', 'Region']:
        if cand in cols:
            zone_col = cand
            break
    if zone_col is None:
        raise ValueError("CSV must include a zone/region column")
    if zone_col != 'zone':
        df['zone'] = df[zone_col]
    date_col = next((c for c in ['date', 'Date', 'DATE'] if c in cols), None)
    year_col = next((c for c in ['year', 'Year', 'YEAR'] if c in cols), None)
    if date_col is None and year_col is None:
        raise ValueError("CSV must include 'date' or 'year' column")
    if date_col is None:
        df['date'] = pd.to_datetime(
            df[year_col].astype(int).astype(str) + '-12-31', errors='coerce')
    else:
        df['date'] = pd.to_datetime(df[date_col], errors='coerce')
    if 'yield' not in df.columns:
        for cand in ['yield_kg_ha', 'yield_t_ha', 'rendement', 'Yield', 'Rendement']:
            if cand in cols:
                df['yield'] = (pd.to_numeric(df[cand], errors='coerce') / 1000.0
                               if cand == 'yield_kg_ha'
                               else pd.to_numeric(df[cand], errors='coerce'))
                break
        if 'yield' not in df.columns:
            df['yield'] = np.nan
    return df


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


def load_synth_by_region(dir_path: Path) -> pd.DataFrame:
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
        zone_name = str(df[zone_col].iloc[0]) if zone_col and len(df) > 0 else p.stem
        yr_col = next((c for c in ['year', 'Year', 'YEAR'] if c in cols), None)
        if yr_col is None and 'date' in cols:
            df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year
            yr_col = 'year'
        df = _standardize_yield_col(df)
        if yr_col is None:
            continue
        dd = df[[yr_col, 'yield']].copy()
        dd.columns = ['year', 'yield']
        dd['zone'] = zone_name
        rows.append(dd)
    return pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()


def load_national_total(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path.as_posix())
    yr_col = next((c for c in ['year', 'Year', 'YEAR'] if c in df.columns), None)
    if yr_col is None and 'date' in df.columns:
        df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year
        yr_col = 'year'
    df = _standardize_yield_col(df)
    if yr_col is None:
        return pd.DataFrame()
    out = df[[yr_col, 'yield']].copy()
    out.columns = ['year', 'national_yield']
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  DATASET (with non-overlapping windows and temporal split by zone)
# ═══════════════════════════════════════════════════════════════════════════════

class TabSeqDataset(Dataset):
    def __init__(self, tab_df: pd.DataFrame, seq_len: int, stride: Optional[int] = None):
        self.seq_len = int(seq_len)
        self.stride = stride if stride is not None else seq_len  # Default: non-overlapping
        self.tab_df = tab_df.copy()
        base_cols = {'zone', 'date', 'yield'}
        self.tab_cols: List[str] = [
            c for c in self.tab_df.columns
            if c not in base_cols and pd.api.types.is_numeric_dtype(self.tab_df[c])
        ]
        self.good_year_candidates: List[str] = [
            c for c in self.tab_df.columns
            if 'good_year_indicator' in c.lower() and pd.api.types.is_numeric_dtype(self.tab_df[c])
        ]
        self.groups: Dict[str, pd.DataFrame] = {}
        for z, g in self.tab_df.groupby('zone'):
            self.groups[z] = g.sort_values('date')
        self.index: List[Tuple[str, int, int, List[int]]] = []  # (zone, start_idx, end_year, seq_years)
        for z, g in self.groups.items():
            n = len(g)
            # Create sequences with stride = self.stride (non-overlapping)
            for s in range(0, max(0, n - self.seq_len + 1), self.stride):
                seq_years = g.iloc[s:s+self.seq_len]['year'].tolist()
                end_year = seq_years[-1]
                self.index.append((z, s, end_year, seq_years))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int):
        z, s, end_year, seq_years = self.index[idx]
        g = self.groups[z].iloc[s:s + self.seq_len]
        join = g[['zone', 'date'] + self.tab_cols + ['yield']].reset_index(drop=True)
        good_seq = None
        if self.good_year_candidates:
            vals = []
            for _, row in join.iterrows():
                v = None
                for c in self.good_year_candidates:
                    if c in join.columns and pd.notna(row[c]):
                        try:
                            v = float(row[c])
                        except Exception:
                            pass
                    if v is not None:
                        break
                vals.append(0.0 if v is None else float(v))
            good_seq = np.array(vals, dtype=np.float32)
        tab = join[self.tab_cols].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
        y = pd.to_numeric(join['yield'], errors='coerce').astype(np.float32).to_numpy()
        dates = []
        for d in g['date'].tolist():
            try:
                dates.append(pd.Timestamp(d).strftime('%Y-%m-%d'))
            except Exception:
                dates.append(str(d))
        return {
            'tabular': torch.from_numpy(tab),
            'yield': torch.from_numpy(y),
            'good_year': torch.from_numpy(good_seq) if good_seq is not None else None,
            'zone': z,
            'dates': dates,
            'end_year': end_year,
            'seq_years': seq_years,
        }


def split_temporal_by_zone(dataset: TabSeqDataset, split_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strict temporal split: for each zone, validation years are strictly greater than training years.
    Returns train_idx, val_idx arrays.
    """
    train_indices = []
    val_indices = []
    # Build mapping zone -> list of (end_year, idx)
    zone_samples: Dict[str, List[Tuple[int, int]]] = {}
    for idx, (z, _, end_year, _) in enumerate(dataset.index):
        zone_samples.setdefault(z, []).append((end_year, idx))

    for z, pairs in zone_samples.items():
        # Sort by year
        pairs.sort(key=lambda x: x[0])
        years = [y for y, _ in pairs]
        n_train = int((1.0 - split_ratio) * len(pairs))
        if n_train == 0 or n_train == len(pairs):
            # If not enough samples, assign all to train
            train_indices.extend([i for _, i in pairs])
            continue
        cutoff_year = years[n_train]  # inclusive? we want train <= cutoff, val > cutoff
        for yr, idx in pairs:
            if yr < cutoff_year:
                train_indices.append(idx)
            else:
                val_indices.append(idx)
    train_idx = np.array(train_indices, dtype=int)
    val_idx = np.array(val_indices, dtype=int)
    # Verification
    train_years = set()
    val_years = set()
    for idx in train_idx:
        train_years.add(dataset.index[idx][2])
    for idx in val_idx:
        val_years.add(dataset.index[idx][2])
    max_train_year = max(train_years) if train_years else -np.inf
    min_val_year = min(val_years) if val_years else np.inf
    if max_train_year >= min_val_year:
        print(f"  WARNING: Temporal split may have overlap: max_train={max_train_year}, min_val={min_val_year}")
    else:
        print(f"  Temporal split OK: max_train={max_train_year}, min_val={min_val_year}")
    return train_idx, val_idx


def verify_no_data_leakage(dataset: TabSeqDataset, train_idx: np.ndarray, val_idx: np.ndarray, out_dir: Path):
    """Check that no year appears in both train and val for any zone."""
    violations = []
    for z in dataset.groups.keys():
        train_years = set()
        val_years = set()
        for idx in train_idx:
            if dataset.index[idx][0] == z:
                train_years.add(dataset.index[idx][2])
        for idx in val_idx:
            if dataset.index[idx][0] == z:
                val_years.add(dataset.index[idx][2])
        overlap = train_years & val_years
        if overlap:
            violations.append({'zone': z, 'overlap_years': sorted(overlap)})
    if violations:
        print("  Data leakage detected! Overlapping years in train/val:")
        for v in violations:
            print(f"    Zone {v['zone']}: {v['overlap_years']}")
        # Write to file
        with open(out_dir / 'data_leakage_report.json', 'w') as f:
            json.dump(violations, f, indent=2)
    else:
        print("  No data leakage detected.")
        (out_dir / 'data_leakage_report.json').write_text(json.dumps({"status": "OK"}, indent=2))
    return violations


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL ARCHITECTURES
# ═══════════════════════════════════════════════════════════════════════════════

# ── 1. MLP Head ─────────────────────────────────────────────────────────────────
class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout_rate: float = 0.3):
        super().__init__()
        hid = max(32, in_dim // 2 + 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hid, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x)


# ── 2. FEDformerLite ────────────────────────────────────────────────────────────
class SeriesDecompBlock(nn.Module):
    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1,
                                padding=kernel_size // 2)

    def forward(self, x: torch.Tensor):
        trend = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        trend = trend[:, :x.shape[1], :]
        return trend, x - trend


class FourierAttention(nn.Module):
    def __init__(self, d_model: int, n_modes: int = 16):
        super().__init__()
        self.n_modes = n_modes
        self.W_re = nn.Linear(d_model, d_model, bias=False)
        self.W_im = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xf = torch.fft.rfft(x, dim=1)
        modes = min(self.n_modes, xf.shape[1])
        xf_m = xf[:, :modes, :]
        re = self.W_re(xf_m.real)
        im = self.W_im(xf_m.imag)
        xf_out = torch.zeros_like(xf)
        xf_out[:, :modes, :] = torch.complex(re, im)
        return self.out_proj(torch.fft.irfft(xf_out, n=T, dim=1))


class FEDformerLiteBlock(nn.Module):
    def __init__(self, d_model: int, n_modes: int = 16, dropout_rate: float = 0.1):
        super().__init__()
        self.decomp1 = SeriesDecompBlock()
        self.decomp2 = SeriesDecompBlock()
        self.attn = FourierAttention(d_model, n_modes)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, res1 = self.decomp1(x)
        x = self.norm1(x + self.drop(self.attn(res1)))
        _, res2 = self.decomp2(x)
        x = self.norm2(x + self.drop(self.ff(res2)))
        return x


class FEDformerLiteModel(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 64, n_modes: int = 16,
                 n_layers: int = 2, dropout_rate: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([
            FEDformerLiteBlock(d_model, n_modes, dropout_rate)
            for _ in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout_rate)
        self.head_yield = nn.Linear(d_model, 1)
        self.head_goodyear = nn.Linear(d_model, 1)

    def forward(self, tab: torch.Tensor):
        x = self.proj(tab)
        for blk in self.blocks:
            x = blk(x)
        x = self.dropout(x)
        return self.head_yield(x).squeeze(-1), self.head_goodyear(x).squeeze(-1)


# ── 3. TimeMixer ─────────────────────────────────────────────────────────────────
class PastDecomposableMixing(nn.Module):
    def __init__(self, seq_len: int, d_model: int,
                 n_scales: int = 2, dropout_rate: float = 0.1):
        super().__init__()
        self.n_scales = n_scales
        self.seq_len = seq_len
        self.temporal_mlps = nn.ModuleList()
        for m in range(n_scales):
            Lm = max(1, seq_len // (2 ** m))
            self.temporal_mlps.append(nn.Sequential(
                nn.Linear(Lm, Lm), nn.GELU(), nn.Dropout(dropout_rate),
            ))
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        out = torch.zeros_like(x)
        for m, mlp in enumerate(self.temporal_mlps):
            Lm = max(1, T // (2 ** m))
            xm = F.interpolate(x.permute(0, 2, 1), size=Lm,
                               mode='linear', align_corners=False).permute(0, 2, 1)
            xm_mix = mlp(xm.permute(0, 2, 1)).permute(0, 2, 1)
            xm_up = F.interpolate(xm_mix.permute(0, 2, 1), size=T,
                                  mode='linear', align_corners=False).permute(0, 2, 1)
            out = out + xm_up
        return self.norm(x + self.channel_mlp(out))


class TimeMixerModel(nn.Module):
    def __init__(self, in_dim: int, seq_len: int, d_model: int = 64,
                 n_scales: int = 2, n_layers: int = 2, dropout_rate: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([
            PastDecomposableMixing(seq_len, d_model, n_scales, dropout_rate)
            for _ in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout_rate)
        self.head_yield = nn.Linear(d_model, 1)
        self.head_goodyear = nn.Linear(d_model, 1)

    def forward(self, tab: torch.Tensor):
        x = self.proj(tab)
        for blk in self.blocks:
            x = blk(x)
        x = self.dropout(x)
        return self.head_yield(x).squeeze(-1), self.head_goodyear(x).squeeze(-1)


# ── 4. TimesNet ─────────────────────────────────────────────────────────────────
class TimesBlock(nn.Module):
    def __init__(self, d_model: int, top_k: int = 3, channels: int = 64,
                 dropout_rate: float = 0.1):
        super().__init__()
        self.top_k = top_k
        self.conv2d = nn.Sequential(
            nn.Conv2d(d_model, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, d_model, kernel_size=3, padding=1),
        )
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
        period = max(2, int(round(T / top_freqs[0].item()))) if top_k > 0 else 2
        pad_len = (period - T % period) % period
        xp = F.pad(x, (0, 0, 0, pad_len))
        Tp = xp.shape[1]
        rows = Tp // period
        x2d = xp.reshape(B, rows, period, D).permute(0, 3, 1, 2)
        x2d = self.conv2d(x2d)
        x_out = x2d.permute(0, 2, 3, 1).reshape(B, Tp, D)[:, :T, :]
        return self.norm(x + self.dropout(x_out))


class TimesNetModel(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 64, top_k: int = 3,
                 channels: int = 64, n_layers: int = 2, dropout_rate: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([
            TimesBlock(d_model, top_k=top_k, channels=channels,
                       dropout_rate=dropout_rate)
            for _ in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout_rate)
        self.head_yield = nn.Linear(d_model, 1)
        self.head_goodyear = nn.Linear(d_model, 1)

    def forward(self, tab: torch.Tensor):
        B, T, F = tab.shape
        x = self.proj(tab)
        for block in self.blocks:
            x = block(x)
        x = self.dropout(x)
        y = self.head_yield(x).squeeze(-1)
        g = self.head_goodyear(x).squeeze(-1)
        return y, g


# ── 5. MLP Meta-Learner (stacking) ──────────────────────────────────────────────
class StackingMLPModel(nn.Module):
    def __init__(self, in_dim: int, hidden_mult: int = 2, dropout_rate: float = 0.3):
        super().__init__()
        h1 = max(64, in_dim * hidden_mult)
        h2 = max(32, in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.LayerNorm(h1), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(h1, h2), nn.LayerNorm(h2), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════════
#  TRAINING UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def fit_scalers(dataset: TabSeqDataset,
                train_idx: np.ndarray) -> Tuple[Optional[StandardScaler], Optional[StandardScaler]]:
    tab_scaler = yield_scaler = None
    tabs, y_last = [], []
    for i in train_idx:
        s = dataset[int(i)]
        tab = s['tabular'].numpy()
        if tab.ndim == 2 and tab.shape[1] > 0:
            tabs.append(tab)
        y = s['yield'].numpy()
        if y.size > 0 and np.isfinite(y[-1]):
            y_last.append(float(y[-1]))
    if tabs:
        tab_scaler = StandardScaler().fit(np.concatenate(tabs, axis=0))
    if y_last:
        yield_scaler = StandardScaler().fit(np.array(y_last).reshape(-1, 1))
    return tab_scaler, yield_scaler


class SubScaled(Dataset):
    def __init__(self, base: TabSeqDataset, idxs: np.ndarray,
                 tab_scaler: Optional[StandardScaler],
                 yield_scaler: Optional[StandardScaler]):
        self.base = base
        self.idxs = idxs
        self.tab_scaler = tab_scaler
        self.yield_scaler = yield_scaler

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        s = self.base[int(self.idxs[i])]
        tab = s['tabular'].numpy().astype(np.float32)
        if self.tab_scaler is not None and tab.shape[1] > 0:
            try:
                tab = self.tab_scaler.transform(tab).astype(np.float32)
            except Exception:
                pass
        y = s['yield'].numpy().astype(np.float32)
        if self.yield_scaler is not None and y.size > 0:
            try:
                y = self.yield_scaler.transform(y.reshape(-1, 1)).reshape(-1).astype(np.float32)
            except Exception:
                pass
        return {
            'tabular': torch.from_numpy(tab),
            'yield': torch.from_numpy(y),
            'good_year': s['good_year'],
            'zone': s['zone'],
            'dates': s['dates'],
        }


def train(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
          device: torch.device, epochs: int, lr: float, weight_decay: float = 5e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    bce = nn.BCEWithLogitsLoss()
    best_v = float('inf')
    best_state = None
    patience = 5
    no_imp = 0
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = n = 0
        for b in train_loader:
            tab = b['tabular'].to(device)
            y = b['yield'].to(device)
            g = b['good_year']
            g = g.to(device) if g is not None else None
            opt.zero_grad()
            y_pred, g_pred = model(tab)
            loss = torch.tensor(0.0, device=device)
            y_last = y[:, -1]
            yp_last = y_pred[:, -1]
            mask = torch.isfinite(y_last)
            if mask.any():
                loss = loss + F.l1_loss(yp_last[mask], y_last[mask]) + \
                       0.5 * F.mse_loss(yp_last[mask], y_last[mask])
            if g is not None:
                gl = g[:, -1]
                gp = g_pred[:, -1]
                m2 = torch.isfinite(gl)
                if m2.any():
                    loss = loss + bce(gp[m2], gl[m2].float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs = tab.size(0)
            tr_loss += loss.item() * bs
            n += bs
        tr_loss /= max(1, n)
        model.eval()
        v_loss = vn = 0
        with torch.no_grad():
            for b in val_loader:
                tab = b['tabular'].to(device)
                y = b['yield'].to(device)
                y_pred, _ = model(tab)
                loss = torch.tensor(0.0, device=device)
                y_last = y[:, -1]
                yp_last = y_pred[:, -1]
                mask = torch.isfinite(y_last)
                if mask.any():
                    loss = loss + F.l1_loss(yp_last[mask], y_last[mask]) + \
                           0.5 * F.mse_loss(yp_last[mask], y_last[mask])
                bs = tab.size(0)
                v_loss += loss.item() * bs
                vn += bs
        v_loss /= max(1, vn)
        sched.step()
        if v_loss < best_v - 1e-4:
            best_v = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        print(f"  Epoch {ep}/{epochs}: train={tr_loss:.4f}  val={v_loss:.4f}")
        if no_imp >= patience:
            print(f"  Early stop at epoch {ep}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_v


def collect_model_predictions_for_stacking(
        base_models: Dict[str, nn.Module],
        dataset: Dataset,
        yield_scaler: Optional[StandardScaler],
        device: torch.device) -> np.ndarray:
    n = len(dataset)
    all_preds = {name: [] for name in base_models}
    for i in range(n):
        s = dataset[i]
        with torch.no_grad():
            t = s['tabular'].unsqueeze(0).to(device)
            for name, mod in base_models.items():
                mod.eval()
                yp, _ = mod(t)
                p = float(yp.squeeze(0).cpu().numpy()[-1])
                if yield_scaler is not None and np.isfinite(p):
                    try:
                        p = float(yield_scaler.inverse_transform([[p]])[0, 0])
                    except Exception:
                        pass
                all_preds[name].append(p if np.isfinite(p) else 0.0)
    return np.column_stack([np.array(all_preds[n]) for n in base_models]).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
#  STACKING META-LEARNERS
# ═══════════════════════════════════════════════════════════════════════════════

def train_stacking_mlp(X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray, y_val: np.ndarray,
                       device: torch.device, hidden_mult: int = 2,
                       dropout_rate: float = 0.3, epochs: int = 20,
                       lr: float = 1e-3, weight_decay: float = 1e-4) -> StackingMLPModel:
    in_dim = X_train.shape[1]
    model = StackingMLPModel(in_dim, hidden_mult=hidden_mult, dropout_rate=dropout_rate).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_v = float('inf')
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        idx = np.random.permutation(len(X_train))
        X_t = torch.from_numpy(X_train[idx]).to(device)
        Y_t = torch.from_numpy(y_train[idx]).to(device)
        opt.zero_grad()
        yh = model(X_t)
        loss = F.l1_loss(yh, Y_t) + 0.5 * F.mse_loss(yh, Y_t)
        loss.backward()
        opt.step()
        if X_val.shape[0] > 0:
            model.eval()
            with torch.no_grad():
                yh_v = model(torch.from_numpy(X_val).to(device))
                v_loss = float(F.mse_loss(yh_v, torch.from_numpy(y_val).to(device)).item())
            if v_loss < best_v:
                best_v = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def run_stacking_comparison(
        base_models: Dict[str, nn.Module],
        dataset: TabSeqDataset,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        tab_scaler: Optional[StandardScaler],
        yield_scaler: Optional[StandardScaler],
        device: torch.device,
        out_dir: Path,
        stacking_mode: str = 'both',
        epochs: int = 30,
) -> Dict[str, Dict]:
    """
    Trains and evaluates MLP and/or PCA+LogReg stacking meta-learners.
    Returns dict with keys 'MLP_Stacking' and/or 'PCA_LogReg_Stacking'.
    Each value is a dict with 'metrics' (on validation), 'y_true_val', 'y_pred_val',
    and optionally 'model', 'X_val_scaled', 'meta_scaler' for MLP.
    """
    all_ds_scaled = SubScaled(dataset, np.arange(len(dataset)), tab_scaler, yield_scaler)
    base_preds_all = collect_model_predictions_for_stacking(
        base_models, all_ds_scaled, yield_scaler, device)   # (n, k)

    raw_feats = []
    y_true_all = []
    for i in range(len(all_ds_scaled)):
        s = all_ds_scaled[i]
        tab = s['tabular'].numpy()
        raw_feats.append(tab[-1].copy())
        y = s['yield'].numpy()
        t_sc = float(y[-1]) if y.size > 0 else np.nan
        if yield_scaler is not None and np.isfinite(t_sc):
            try:
                t_sc = float(yield_scaler.inverse_transform([[t_sc]])[0, 0])
            except Exception:
                pass
        y_true_all.append(t_sc)
    raw_feats = np.array(raw_feats, dtype=np.float32)
    y_true_all = np.array(y_true_all, dtype=np.float32)

    X_meta = np.concatenate([raw_feats, base_preds_all], axis=1)
    mask_valid = np.isfinite(y_true_all)
    X_meta = X_meta[mask_valid]
    y_meta = y_true_all[mask_valid]
    valid_positions = np.where(mask_valid)[0]
    tr_set = set(train_idx.tolist())
    va_set = set(val_idx.tolist())
    tr_meta = [i for i, orig in enumerate(valid_positions) if orig in tr_set]
    va_meta = [i for i, orig in enumerate(valid_positions) if orig in va_set]

    results = {}

    # ── MLP stacking ─────────────────────────────────────────────────────────
    if stacking_mode in ('mlp', 'both'):
        print("  [Stacking] Training MLP meta-learner (default config)...")
        X_tr = X_meta[tr_meta] if tr_meta else X_meta
        y_tr = y_meta[tr_meta] if tr_meta else y_meta
        X_va = X_meta[va_meta] if va_meta else np.empty((0, X_meta.shape[1]))
        y_va = y_meta[va_meta] if va_meta else np.empty(0)

        meta_sc = StandardScaler().fit(X_tr)
        X_tr_s = meta_sc.transform(X_tr).astype(np.float32)
        X_va_s = meta_sc.transform(X_va).astype(np.float32) if X_va.shape[0] > 0 else X_va
        X_all_s = meta_sc.transform(X_meta).astype(np.float32)

        mlp_stk = train_stacking_mlp(X_tr_s, y_tr, X_va_s, y_va,
                                      device=device, epochs=epochs)

        with torch.no_grad():
            yh_va = mlp_stk(torch.from_numpy(X_va_s).to(device)).cpu().numpy()
            yh_all = mlp_stk(torch.from_numpy(X_all_s).to(device)).cpu().numpy()

        if len(y_va) > 0:
            m_mlp = metrics_perf(y_va, yh_va)
            m_mlp['model'] = 'MLP_Stacking'
            results['MLP_Stacking'] = {
                'metrics': m_mlp,
                'y_true_val': y_va,
                'y_pred_val': yh_va,
                'y_true_all': y_meta,
                'y_pred_all': yh_all,
                'model': mlp_stk,
                'X_val_scaled': X_va_s,
                'X_all_scaled': X_all_s,
                'meta_scaler': meta_sc,
            }
            plot_parity(y_va, yh_va,
                        out_dir / 'yield_parity_MLP_Stacking_val.png',
                        'MLP Stacking (validation)', model_name='MLP_Stacking')
            plot_residuals(y_va, yh_va,
                           out_dir / 'yield_residual_hist_MLP_Stacking_val.png',
                           out_dir / 'yield_residual_qq_MLP_Stacking_val.png',
                           out_dir / 'yield_bland_altman_MLP_Stacking_val.png',
                           model_name='MLP_Stacking')

    # ── PCA + LogReg stacking ─────────────────────────────────────────────────
    if stacking_mode in ('pca_logreg', 'both'):
        print("  [Stacking] Training PCA+LogReg meta-learner…")
        X_tr_pl = X_meta[tr_meta] if tr_meta else X_meta
        y_tr_pl = y_meta[tr_meta] if tr_meta else y_meta
        X_va_pl = X_meta[va_meta] if va_meta else np.empty((0, X_meta.shape[1]))
        y_va_pl = y_meta[va_meta] if va_meta else np.empty(0)

        n_comp = min(10, X_tr_pl.shape[1], X_tr_pl.shape[0] - 1)
        pl_stk = PCALogRegStacking(n_components=n_comp).fit(X_tr_pl, y_tr_pl)

        yh_va, _ = pl_stk.predict(X_va_pl)
        yh_all, _ = pl_stk.predict(X_meta)

        if len(y_va_pl) > 0:
            m_pl = metrics_perf(y_va_pl, yh_va)
            m_pl['model'] = 'PCA_LogReg_Stacking'
            results['PCA_LogReg_Stacking'] = {
                'metrics': m_pl,
                'y_true_val': y_va_pl,
                'y_pred_val': yh_va,
                'y_true_all': y_meta,
                'y_pred_all': yh_all,
            }
            plot_parity(y_va_pl, yh_va,
                        out_dir / 'yield_parity_PCA_LogReg_val.png',
                        'PCA+LogReg Stacking (validation)',
                        model_name='PCA_LogReg_Stacking')
            plot_residuals(y_va_pl, yh_va,
                           out_dir / 'yield_residual_hist_PCA_LogReg_val.png',
                           out_dir / 'yield_residual_qq_PCA_LogReg_val.png',
                           out_dir / 'yield_bland_altman_PCA_LogReg_val.png',
                           model_name='PCA_LogReg_Stacking')

    return results


class PCALogRegStacking:
    def __init__(self, n_components: int = 10):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components, random_state=42)
        self.logreg = LogisticRegression(max_iter=1000, random_state=42)
        self._fitted = False

    def fit(self, X: np.ndarray, y_reg: np.ndarray):
        n_comp = min(self.n_components, X.shape[1], X.shape[0] - 1)
        self.pca = PCA(n_components=n_comp, random_state=42)
        X_pca = self.pca.fit_transform(X)
        median = np.median(y_reg)
        y_bin = (y_reg >= median).astype(int)
        if len(np.unique(y_bin)) < 2:
            y_bin[0] = 1 - y_bin[0]
        self.logreg.fit(X_pca, y_bin)
        self._class_means = {
            0: float(np.mean(y_reg[y_bin == 0])) if (y_bin == 0).any() else float(np.mean(y_reg)),
            1: float(np.mean(y_reg[y_bin == 1])) if (y_bin == 1).any() else float(np.mean(y_reg)),
        }
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("PCALogRegStacking is not fitted")
        X_pca = self.pca.transform(X)
        proba = self.logreg.predict_proba(X_pca)[:, 1]
        labels = self.logreg.predict(X_pca)
        yield_pred = np.array([self._class_means[int(l)] for l in labels], dtype=np.float32)
        return yield_pred, proba.astype(np.float32)


def tune_stacking_mlp(
        X_tr_s: np.ndarray, y_tr: np.ndarray,
        X_va_s: np.ndarray, y_va: np.ndarray,
        X_all_s: np.ndarray, y_meta: np.ndarray,
        feature_names: List[str],
        out_dir: Path,
        device: torch.device,
        trials: int = 10,
) -> Dict:
    """
    Random search for best MLP stacking hyperparameters.
    Returns dict with best model, metrics on validation, predictions, and config.
    """
    rng = np.random.default_rng(42)
    results = []
    best_rmse = float('inf')
    best_model = None
    best_config = None
    best_preds_val = None
    best_metrics_val = None

    print(f"  [Tuning MLP] Starting {trials} trials...")
    for i in range(trials):
        hm = int(rng.choice([1, 2, 3]))
        dr = float(rng.choice([0.2, 0.3, 0.5]))
        lr = float(rng.choice([1e-3, 3e-4, 1e-4]))
        wd = float(rng.choice([1e-4, 5e-4, 1e-3]))
        ep = int(rng.choice([20, 30, 50]))
        print(f"    Trial {i+1}: hidden_mult={hm} dropout={dr} lr={lr} wd={wd} epochs={ep}")

        model = StackingMLPModel(X_tr_s.shape[1], hidden_mult=hm, dropout_rate=dr).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        best_val_loss = float('inf')
        best_state = None
        for _ in range(ep):
            model.train()
            idx = np.random.permutation(len(X_tr_s))
            Xt = torch.from_numpy(X_tr_s[idx]).to(device)
            Yt = torch.from_numpy(y_tr[idx]).to(device)
            opt.zero_grad()
            loss = F.l1_loss(model(Xt), Yt) + 0.5 * F.mse_loss(model(Xt), Yt)
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                yh_v = model(torch.from_numpy(X_va_s).to(device)).cpu().numpy()
            val_rmse = float(np.sqrt(mean_squared_error(y_va, yh_v)))
            if val_rmse < best_val_loss:
                best_val_loss = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            yh_val = model(torch.from_numpy(X_va_s).to(device)).cpu().numpy()
        metrics_val = metrics_perf(y_va, yh_val)
        metrics_val.update({'hidden_mult': hm, 'dropout': dr, 'lr': lr,
                            'weight_decay': wd, 'epochs': ep})
        results.append(metrics_val)

        if metrics_val['RMSE'] < best_rmse:
            best_rmse = metrics_val['RMSE']
            best_model = model
            best_config = {'hidden_mult': hm, 'dropout': dr, 'lr': lr,
                           'weight_decay': wd, 'epochs': ep}
            best_preds_val = yh_val
            best_metrics_val = metrics_val

    # Save tuning results
    tune_df = pd.DataFrame(results)
    tune_df.to_csv((out_dir / 'tuning_results.csv').as_posix(), index=False)

    # Compute predictions on all data with best model
    with torch.no_grad():
        yh_all = best_model(torch.from_numpy(X_all_s).to(device)).cpu().numpy()
    metrics_all = metrics_perf(y_meta, yh_all)  # for information only

    return {
        'model': best_model,
        'config': best_config,
        'metrics_val': best_metrics_val,
        'y_pred_val': best_preds_val,
        'y_true_val': y_va,
        'y_pred_all': yh_all,
        'y_true_all': y_meta,
        'X_val_scaled': X_va_s,
        'X_all_scaled': X_all_s,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  EVALUATION & REPORTING
# ═══════════════════════════════════════════════════════════════════════════════

def metrics_perf(y_true: np.ndarray, y_pred: np.ndarray, n_zones: Optional[int] = None) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    if n_zones is not None and n_zones > 0:
        p_features = 1  # number of features in the model (can be adjusted)
        r2_adj = 1 - (1 - r2) * (n_zones - 1) / (n_zones - p_features - 1)
        return {"MAE": mae, "RMSE": rmse, "R2": r2, "R2_adjusted": r2_adj}
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def plot_parity(y_true, y_pred, out: Path, title: str, model_name=None):
    plt.figure(figsize=(6, 6))
    lbl = f"Model: {model_name}" if model_name else None
    plt.scatter(y_true, y_pred, s=12, alpha=0.6, label=lbl)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims, 'r--', label='Parity line')
    plt.xlabel('Observed yield (t/ha)')
    plt.ylabel('Predicted yield (t/ha)')
    plt.title(title)
    if lbl:
        plt.legend()
    plt.tight_layout()
    plt.savefig(out.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()


def plot_residuals(y_true, y_pred, out_hist: Path, out_qq: Path, out_bland: Path,
                   model_name=None):
    resid = y_true - y_pred
    # Histogram
    plt.figure(figsize=(7, 4))
    plt.hist(resid, bins=20, alpha=0.7, edgecolor='black')
    plt.title('Yield Residuals Distribution')
    plt.xlabel('Residual (t/ha)')
    plt.ylabel('Frequency')
    if model_name:
        plt.text(0.98, 0.97, f"Model: {model_name}", ha='right', va='top',
                 transform=plt.gca().transAxes, fontsize=8,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.tight_layout()
    plt.savefig(out_hist.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()
    # Q-Q
    plt.figure(figsize=(5, 5))
    stats.probplot(resid, dist="norm", plot=plt)
    plt.title('Normal Q-Q Plot of Residuals')
    plt.tight_layout()
    plt.savefig(out_qq.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()
    # Bland-Altman
    avg = (y_true + y_pred) / 2.0
    diff = y_true - y_pred
    md = np.mean(diff)
    sd = np.std(diff)
    loa1 = md - 1.96 * sd
    loa2 = md + 1.96 * sd
    plt.figure(figsize=(6, 5))
    plt.scatter(avg, diff, s=12, alpha=0.6)
    plt.axhline(md, color='r', linestyle='--', label=f'Mean diff: {md:.3f}')
    plt.axhline(loa1, color='g', linestyle='--', label=f'LoA -1.96σ: {loa1:.3f}')
    plt.axhline(loa2, color='g', linestyle='--', label=f'LoA +1.96σ: {loa2:.3f}')
    plt.xlabel('Mean of observed and predicted (t/ha)')
    plt.ylabel('Difference (t/ha)')
    plt.title('Bland-Altman Plot')
    plt.legend()
    if model_name:
        plt.text(0.98, 0.97, f"Model: {model_name}", ha='right', va='top',
                 transform=plt.gca().transAxes, fontsize=8,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.tight_layout()
    plt.savefig(out_bland.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()


def plot_model_comparison(met_df: pd.DataFrame, out: Path, title: str = 'Model Comparison'):
    plt.figure(figsize=(max(8, len(met_df) * 1.5), 5))
    data_melt = met_df.melt(id_vars=['model'], value_vars=['MAE', 'RMSE', 'R2'])
    sns.barplot(data=data_melt, x='model', y='value', hue='variable')
    plt.title(title)
    plt.ylabel('Metric Value')
    plt.xlabel('Model')
    plt.xticks(rotation=20, ha='right')
    plt.legend(title='Metric')
    plt.tight_layout()
    plt.savefig(out.as_posix(), dpi=300, bbox_inches='tight')
    plt.close()


def analyze_input_data(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {
        'n_rows': len(df),
        'n_cols': len(df.columns),
        'n_zones': int(df['zone'].nunique()) if 'zone' in df.columns else 0,
        'date_min': str(pd.to_datetime(df.get('date', pd.Series([])), errors='coerce').min()),
        'date_max': str(pd.to_datetime(df.get('date', pd.Series([])), errors='coerce').max()),
    }
    pd.DataFrame([info]).to_csv((out_dir / 'dataset_overview.csv').as_posix(), index=False)
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        return
    desc = df[num_cols].describe().T.reset_index().rename(columns={'index': 'feature'})
    desc.to_csv((out_dir / 'feature_summary.csv').as_posix(), index=False)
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


def _latex_table_from_df(df: pd.DataFrame, caption: str, label: str) -> str:
    bsl = chr(92)
    cols = list(df.columns)
    header = ' & '.join(str(c) for c in cols) + f' {bsl}{bsl}'
    rows = []
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        rows.append(' & '.join(vals) + f' {bsl}{bsl}')
    body = '\n'.join(rows)
    return (
        f"{bsl}begin{{table}}[htbp]\n{bsl}centering\n"
        f"{bsl}caption{{{caption}}}\n{bsl}label{{{label}}}\n"
        f"{bsl}begin{{tabular}}{{{'l' * len(cols)}}}\n"
        f"{bsl}toprule\n{header}\n{bsl}midrule\n{body}\n"
        f"{bsl}bottomrule\n{bsl}end{{tabular}}\n{bsl}end{{table}}\n"
    )


def compute_student_t_test(a: List[float], b: List[float],
                            alpha: float = 0.05) -> Dict[str, object]:
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    nmin = min(a_arr.size, b_arr.size)
    if nmin <= 1:
        return {'t': np.nan, 'p': np.nan, 'df': 0, 'mean_diff': np.nan,
                'ci_low': np.nan, 'ci_high': np.nan, 'n': int(nmin), 'alpha': alpha}
    a_arr, b_arr = a_arr[:nmin], b_arr[:nmin]
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_c, b_c = a_arr[mask], b_arr[mask]
    n = a_c.size
    if n <= 1:
        return {'t': np.nan, 'p': np.nan, 'df': 0, 'mean_diff': np.nan,
                'ci_low': np.nan, 'ci_high': np.nan, 'n': int(n), 'alpha': alpha}
    diff = a_c - b_c
    mean_diff = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n)
    df = int(n - 1)
    t_stat = float(mean_diff / se) if se > 0 else np.nan
    p_val = float(2.0 * stats.t.sf(np.abs(t_stat), df)) if not np.isnan(t_stat) else np.nan
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ci_low = mean_diff - crit * se
    ci_high = mean_diff + crit * se
    return {'t': t_stat, 'p': p_val, 'df': df, 'mean_diff': mean_diff,
            'ci_low': ci_low, 'ci_high': ci_high, 'n': int(n), 'alpha': float(alpha)}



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

    # Verify that all arrays are aligned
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

    # Check finite values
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

    # Compute one MAE per zone for each model
    zone_mae_mlp = []
    zone_mae_plr = []
    valid_zones = []

    for zone in np.unique(zone_ids):

        mask = zone_ids == zone

        if np.sum(mask) == 0:
            continue

        mae_mlp = np.mean(
            np.abs(y_true[mask] - y_pred_mlp[mask])
        )

        mae_plr = np.mean(
            np.abs(y_true[mask] - y_pred_plr[mask])
        )

        zone_mae_mlp.append(mae_mlp)
        zone_mae_plr.append(mae_plr)
        valid_zones.append(zone)

    zone_mae_mlp = np.asarray(zone_mae_mlp, dtype=float)
    zone_mae_plr = np.asarray(zone_mae_plr, dtype=float)

    n_zones = len(zone_mae_mlp)

    if n_zones < 2:
        raise ValueError(
            "At least two zones are required for a paired t-test."
        )

    # Paired differences: negative values favor MLP
    differences = zone_mae_mlp - zone_mae_plr

    mean_diff = float(np.mean(differences))
    std_diff = float(np.std(differences, ddof=1))
    df = n_zones - 1

    # Paired t-test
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

    # 95% confidence interval for the mean paired difference
    standard_error = std_diff / np.sqrt(n_zones)

    if std_diff == 0:
        ci_lower = mean_diff
        ci_upper = mean_diff
    else:
        critical_t = stats.t.ppf(0.975, df)
        margin = critical_t * standard_error
        ci_lower = mean_diff - margin
        ci_upper = mean_diff + margin

    # Cohen's dz effect size
    if std_diff == 0:
        cohens_dz = (
            float(np.sign(mean_diff) * np.inf)
            if mean_diff != 0 else 0.0
        )
    else:
        cohens_dz = mean_diff / std_diff

    # Interpretation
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
        "zone_ids": [str(z) for z in valid_zones]
    }



# ═══════════════════════════════════════════════════════════════════════════════
#  BASE NEURAL MODELS TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def build_base_neural_models(in_dim: int, seq_len: int, args,
                              device: torch.device) -> Dict[str, nn.Module]:
    models: Dict[str, nn.Module] = {}

    models['TimesNet'] = TimesNetModel(
        in_dim=in_dim, d_model=args.d_model,
        top_k=args.timesnet_top_k, channels=args.timesnet_channels,
        n_layers=max(1, args.temporal_layers),
        dropout_rate=args.dropout,
    ).to(device)

    _fed_modes = getattr(args, 'fedformer_modes', 0)
    n_modes = max(4, seq_len // 2) if _fed_modes == 0 else max(4, _fed_modes)
    models['FEDformerLite'] = FEDformerLiteModel(
        in_dim=in_dim, d_model=args.d_model,
        n_modes=n_modes,
        n_layers=max(1, args.temporal_layers),
        dropout_rate=args.dropout,
    ).to(device)

    _n_scales = getattr(args, 'timemixer_scales', 2)
    models['TimeMixer'] = TimeMixerModel(
        in_dim=in_dim, seq_len=seq_len,
        d_model=args.d_model,
        n_scales=max(1, _n_scales),
        n_layers=max(1, args.temporal_layers),
        dropout_rate=args.dropout,
    ).to(device)

    return models


def train_base_models(base_models: Dict[str, nn.Module],
                      train_loader: DataLoader, val_loader: DataLoader,
                      device: torch.device, args) -> Dict[str, float]:
    val_losses = {}
    for name, model in base_models.items():
        print(f"  [Base] Training {name}…")
        vl = train(model, train_loader, val_loader, device,
                   epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay)
        val_losses[name] = vl
    return val_losses


def evaluate_base_models(base_models: Dict[str, nn.Module],
                          dataset: TabSeqDataset,
                          yield_scaler: Optional[StandardScaler],
                          device: torch.device,
                          out_dir: Path) -> pd.DataFrame:
    metric_rows = []
    pred_rows = []
    for name, model in base_models.items():
        rows = []
        model.eval()
        with torch.no_grad():
            for i in range(len(dataset)):
                b = dataset[i]
                tab = b['tabular'].unsqueeze(0).to(device)
                y_pred, _ = model(tab)
                y_hat = y_pred.squeeze(0).cpu().numpy()
                y = b['yield'].numpy()
                t_sc = float(y[-1]) if y.size > 0 else np.nan
                p_sc = float(y_hat[-1]) if len(y_hat) > 0 else np.nan
                if yield_scaler is not None and np.isfinite(t_sc):
                    try:
                        t_sc = float(yield_scaler.inverse_transform([[t_sc]])[0, 0])
                    except Exception:
                        pass
                if yield_scaler is not None and np.isfinite(p_sc):
                    try:
                        p_sc = float(yield_scaler.inverse_transform([[p_sc]])[0, 0])
                    except Exception:
                        pass
                rows.append({'zone': b['zone'],
                             'date': b['dates'][-1] if b['dates'] else None,
                             'yield_true': t_sc, 'yield_pred': p_sc, 'model': name})
        df = pd.DataFrame(rows).dropna(subset=['yield_true'])
        pred_rows.append(df)
        if not df.empty:
            n_zones = df['zone'].nunique()
            m = metrics_perf(df['yield_true'].to_numpy(), df['yield_pred'].to_numpy(), n_zones=n_zones)
            m['model'] = name
            metric_rows.append(m)
            plot_parity(df['yield_true'].to_numpy(), df['yield_pred'].to_numpy(),
                        out_dir / f'yield_parity_{name}.png',
                        f'Yield Prediction: {name}', model_name=name)
            plot_residuals(df['yield_true'].to_numpy(), df['yield_pred'].to_numpy(),
                           out_dir / f'yield_residual_hist_{name}.png',
                           out_dir / f'yield_residual_qq_{name}.png',
                           out_dir / f'yield_bland_altman_{name}.png',
                           model_name=name)
    all_preds = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    all_preds.to_csv((out_dir / 'predictions_base_models.csv').as_posix(), index=False)
    met_df = pd.DataFrame(metric_rows)
    if not met_df.empty:
        met_df.to_csv((out_dir / 'metrics_base_models.csv').as_posix(), index=False)
    return met_df


# ═══════════════════════════════════════════════════════════════════════════════
#  ZONE-GROUPED CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

def dynamic_zone_grouped_cv(dataset: TabSeqDataset, args, out_dir: Path,
                            tab_scaler: Optional[StandardScaler],
                            yield_scaler: Optional[StandardScaler],
                            device: torch.device):
    """
    Zone-grouped cross-validation: each fold holds out one or more zones.
    For each fold, we train base models and stacking on the other zones,
    then evaluate on the held-out zones.
    """
    zones = list(dataset.groups.keys())
    n_folds = min(args.dyn_cv_folds, len(zones))
    fold_size = len(zones) // n_folds
    cv_results = []

    for fold in range(n_folds):
        val_zones = zones[fold * fold_size : (fold + 1) * fold_size]
        train_zones = [z for z in zones if z not in val_zones]
        print(f"  CV Fold {fold+1}/{n_folds}: train zones={train_zones}, val zones={val_zones}")

        # Create train/val indices based on zones
        train_idx = [i for i, (z, _, _, _) in enumerate(dataset.index) if z in train_zones]
        val_idx = [i for i, (z, _, _, _) in enumerate(dataset.index) if z in val_zones]
        if not train_idx or not val_idx:
            continue

        # Train base models on training indices
        train_ds = SubScaled(dataset, np.array(train_idx), tab_scaler, yield_scaler)
        val_ds = SubScaled(dataset, np.array(val_idx), tab_scaler, yield_scaler)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        # Build base models (fresh instances)
        base_models = build_base_neural_models(len(dataset.tab_cols), dataset.seq_len, args, device)
        train_base_models(base_models, train_loader, val_loader, device, args)

        # Evaluate stacking
        stk_res = run_stacking_comparison(
            base_models, dataset,
            np.array(train_idx), np.array(val_idx),
            tab_scaler, yield_scaler, device, out_dir,
            stacking_mode=args.stacking_mode,
            epochs=args.dyn_cv_epochs
        )

        # Collect metrics for each stacking method
        for stk_name, stk_val in stk_res.items():
            if 'metrics' in stk_val:
                cv_results.append({
                    'fold': fold,
                    'model': stk_name,
                    'MAE': stk_val['metrics']['MAE'],
                    'RMSE': stk_val['metrics']['RMSE'],
                    'R2': stk_val['metrics']['R2'],
                    'val_zones': str(val_zones)
                })

    # Save CV results
    cv_df = pd.DataFrame(cv_results)
    cv_df.to_csv((out_dir / 'zone_cv_results.csv').as_posix(), index=False)

    # Summary statistics
    if not cv_df.empty:
        summary = cv_df.groupby('model').agg({'MAE': ['mean', 'std'], 'RMSE': ['mean', 'std'], 'R2': ['mean', 'std']})
        summary.to_csv((out_dir / 'zone_cv_summary.csv').as_posix())
        print("  Zone-grouped CV summary:")
        print(summary)
    else:
        print("  No CV results.")

    return cv_df


# ═══════════════════════════════════════════════════════════════════════════════
#  SHAP + SALIENCY + CORRELATION TABLE  (MLP Meta-Learner)
# ═══════════════════════════════════════════════════════════════════════════════

def explain_mlp_stacking(
        mlp_model: nn.Module,
        X_all_scaled: np.ndarray,
        y_true: np.ndarray,
        feature_names: List[str],
        tab_df: pd.DataFrame,
        out_dir: Path,
        device: torch.device,
        n_background: int = 100,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mlp_model.eval()
    X_t = torch.from_numpy(X_all_scaled).float()
    n_feat = X_all_scaled.shape[1]

    # ── 1. SHAP ───────────────────────────────────────────────────────────────
    if HAS_SHAP:
        print("  [SHAP] Computing SHAP values for MLP meta-learner…")
        try:
            def _predict(x: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    return mlp_model(
                        torch.from_numpy(x.astype(np.float32)).to(device)
                    ).cpu().numpy()

            rng_s = np.random.default_rng(0)
            n_bg = min(n_background, X_all_scaled.shape[0])
            bg_idx = rng_s.choice(X_all_scaled.shape[0], n_bg, replace=False)
            background = X_all_scaled[bg_idx]

            explainer = shap.KernelExplainer(_predict, background)
            n_exp = min(200, X_all_scaled.shape[0])
            exp_idx = rng_s.choice(X_all_scaled.shape[0], n_exp, replace=False)
            X_exp = X_all_scaled[exp_idx]
            shap_vals = explainer.shap_values(X_exp, nsamples=50)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]
            shap_vals = np.array(shap_vals)
            mean_abs_shap = np.abs(shap_vals).mean(axis=0)

            shap_df = pd.DataFrame(shap_vals, columns=feature_names)
            shap_df.to_csv((out_dir / 'shap_values_mlp.csv').as_posix(), index=False)

            top_n = min(30, n_feat)
            order = np.argsort(mean_abs_shap)[::-1][:top_n]
            fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.32)))
            colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, top_n))[::-1]
            ax.barh(range(top_n), mean_abs_shap[order][::-1], color=colors[::-1])
            ax.set_yticks(range(top_n))
            ax.set_yticklabels([feature_names[i] for i in order[::-1]], fontsize=8)
            ax.set_xlabel('Mean |SHAP value|')
            ax.set_title('SHAP Global Feature Importance — MLP Meta-Learner')
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig((out_dir / 'shap_feature_importance_mlp.png').as_posix(),
                        dpi=300, bbox_inches='tight')
            plt.close()

            # Beeswarm
            try:
                top_idx = order[:min(20, top_n)]
                fig2, ax2 = plt.subplots(figsize=(9, max(5, len(top_idx) * 0.4)))
                for rank, fi in enumerate(top_idx[::-1]):
                    vals_fi = shap_vals[:, fi]
                    feat_fi = X_exp[:, fi]
                    norm_feat = (feat_fi - feat_fi.min()) / (feat_fi.ptp() + 1e-9)
                    colors_bee = plt.cm.coolwarm(norm_feat)
                    jitter = np.random.default_rng(fi).uniform(-0.3, 0.3, len(vals_fi))
                    ax2.scatter(vals_fi, np.full_like(vals_fi, rank) + jitter,
                                c=colors_bee, s=8, alpha=0.6, linewidths=0)
                ax2.axvline(0, color='k', linewidth=0.8)
                ax2.set_yticks(range(len(top_idx)))
                ax2.set_yticklabels([feature_names[i] for i in top_idx[::-1]], fontsize=8)
                ax2.set_xlabel('SHAP value (impact on output)')
                ax2.set_title('SHAP Beeswarm — MLP Meta-Learner (top 20)')
                sm = plt.cm.ScalarMappable(cmap='coolwarm',
                                            norm=plt.Normalize(vmin=0, vmax=1))
                sm.set_array([])
                plt.colorbar(sm, ax=ax2, label='Feature value (normalised)', shrink=0.6)
                plt.tight_layout()
                plt.savefig((out_dir / 'shap_beeswarm_mlp.png').as_posix(),
                            dpi=300, bbox_inches='tight')
                plt.close()
            except Exception as _e:
                print(f"  [SHAP] Beeswarm failed: {_e}")

        except Exception as e:
            mean_abs_shap = np.zeros(n_feat)
            print(f"  [SHAP] Failed: {e}")
    else:
        print("  [SHAP] shap not installed — skipping. Install with: pip install shap")
        mean_abs_shap = np.zeros(n_feat)

    # ── 2. Gradient saliency ─────────────────────────────────────────────────
    print("  [Saliency] Computing gradient saliency for MLP meta-learner…")
    try:
        X_sal = torch.from_numpy(X_all_scaled).float().to(device)
        X_sal.requires_grad_(True)
        out_sal = mlp_model(X_sal)
        grad = torch.autograd.grad(out_sal.sum(), X_sal)[0]
        saliency = grad.abs().detach().cpu().numpy().mean(axis=0)

        top_n_sal = min(30, n_feat)
        order_sal = np.argsort(saliency)[::-1][:top_n_sal]
        fig, ax = plt.subplots(figsize=(10, max(5, top_n_sal * 0.32)))
        colors_sal = plt.cm.Blues(np.linspace(0.35, 0.9, top_n_sal))
        ax.barh(range(top_n_sal), saliency[order_sal][::-1], color=colors_sal[::-1])
        ax.set_yticks(range(top_n_sal))
        ax.set_yticklabels([feature_names[i] for i in order_sal[::-1]], fontsize=8)
        ax.set_xlabel('Mean |gradient| w.r.t. input')
        ax.set_title('Gradient Saliency — MLP Meta-Learner (top features)')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig((out_dir / 'saliency_mlp.png').as_posix(),
                    dpi=300, bbox_inches='tight')
        plt.close()

        pd.DataFrame({'feature': feature_names, 'saliency': saliency}).sort_values(
            'saliency', ascending=False
        ).to_csv((out_dir / 'saliency_values_mlp.csv').as_posix(), index=False)
    except Exception as e:
        saliency = np.zeros(n_feat)
        print(f"  [Saliency] Failed: {e}")

    # ── 3. Tableau comparatif SHAP vs Corrélation ────────────────────────────
    print("  [Interpret] Building SHAP vs Correlation comparison table…")
    try:
        yield_vals = pd.to_numeric(tab_df['yield'], errors='coerce').values
        tab_numeric_cols = [c for c in tab_df.columns
                            if pd.api.types.is_numeric_dtype(tab_df[c])
                            and c not in {'yield', 'date', 'zone'}]

        rows_comp = []
        for fi, fname in enumerate(feature_names):
            shap_imp = float(mean_abs_shap[fi]) if fi < len(mean_abs_shap) else 0.0
            sal_imp  = float(saliency[fi])      if fi < len(saliency) else 0.0

            col_match = None
            if fname in tab_numeric_cols:
                col_match = fname
            else:
                for c in tab_numeric_cols:
                    if c.startswith(fname[:min(8, len(fname))]):
                        col_match = c
                        break

            if col_match is not None:
                feat_vals = pd.to_numeric(tab_df[col_match], errors='coerce').values
                mask_c = np.isfinite(feat_vals) & np.isfinite(yield_vals)
                if mask_c.sum() > 3:
                    pr, pp = stats.pearsonr(feat_vals[mask_c], yield_vals[mask_c])
                    sr, sp = stats.spearmanr(feat_vals[mask_c], yield_vals[mask_c])
                else:
                    pr, pp, sr, sp = np.nan, np.nan, np.nan, np.nan
            else:
                pr, pp, sr, sp = np.nan, np.nan, np.nan, np.nan

            rows_comp.append({
                'feature':      fname,
                'mean_abs_SHAP': shap_imp,
                'saliency':      sal_imp,
                'pearson_r':     float(pr) if not np.isnan(pr) else np.nan,
                'p_pearson':     float(pp) if not np.isnan(pp) else np.nan,
                'spearman_r':    float(sr) if not np.isnan(sr) else np.nan,
            })

        comp_df = pd.DataFrame(rows_comp)
        comp_df['rank_SHAP']    = comp_df['mean_abs_SHAP'].rank(ascending=False).astype(int)
        comp_df['rank_saliency'] = comp_df['saliency'].rank(ascending=False).astype(int)
        comp_df['rank_|pearson|']= comp_df['pearson_r'].abs().rank(ascending=False)
        comp_df = comp_df.sort_values('rank_SHAP')
        comp_df.to_csv((out_dir / 'shap_vs_corr_table.csv').as_posix(), index=False)

        # Scatter SHAP vs |Pearson r|
        valid_both = comp_df['pearson_r'].notna() & comp_df['mean_abs_SHAP'].notna()
        if valid_both.sum() > 2:
            fig, ax = plt.subplots(figsize=(8, 6))
            sc = ax.scatter(
                comp_df.loc[valid_both, 'pearson_r'].abs(),
                comp_df.loc[valid_both, 'mean_abs_SHAP'],
                c=comp_df.loc[valid_both, 'spearman_r'].abs(),
                cmap='viridis', s=40, alpha=0.8
            )
            plt.colorbar(sc, ax=ax, label='|Spearman r|')
            top10 = comp_df[valid_both].head(10)
            for _, r in top10.iterrows():
                ax.annotate(r['feature'][:15],
                            xy=(abs(r['pearson_r']), r['mean_abs_SHAP']),
                            fontsize=6.5, alpha=0.85,
                            xytext=(4, 2), textcoords='offset points')
            ax.set_xlabel('|Pearson r| with yield')
            ax.set_ylabel('Mean |SHAP value|')
            ax.set_title('SHAP Importance vs Pearson Correlation with Yield')
            ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig((out_dir / 'shap_vs_corr_scatter.png').as_posix(),
                        dpi=300, bbox_inches='tight')
            plt.close()

        # LaTeX table
        try:
            top20 = comp_df.head(20)[[
                'feature', 'mean_abs_SHAP', 'saliency',
                'pearson_r', 'spearman_r', 'p_pearson',
                'rank_SHAP', 'rank_|pearson|'
            ]].copy()
            for c in ['mean_abs_SHAP', 'saliency', 'pearson_r', 'spearman_r']:
                top20[c] = top20[c].map(lambda v: f'{v:.4f}' if pd.notna(v) else '---')
            top20['p_pearson'] = top20['p_pearson'].map(
                lambda v: f'{v:.3e}' if pd.notna(v) else '---')
            top20['rank_SHAP'] = top20['rank_SHAP'].astype(str)
            top20['rank_|pearson|'] = top20['rank_|pearson|'].map(
                lambda v: str(int(v)) if pd.notna(v) else '---')

            bsl = chr(92)
            header = ('Feature & Mean|SHAP| & Saliency & Pearson $r$ & Spearman $r$ & '
                      '$p$ (Pearson) & Rank$_{\\text{SHAP}}$ & Rank$_{|r|}$')
            latex_rows = []
            for _, row in top20.iterrows():
                vals = [str(row[c]) for c in top20.columns]
                latex_rows.append(' & '.join(vals) + f' {bsl}{bsl}')
            latex_body = '\n'.join(latex_rows)
            latex_tex = (
                f"{bsl}begin{{table}}[htbp]\n{bsl}centering\n"
                f"{bsl}caption{{SHAP Global Importance vs Pearson/Spearman Correlation "
                f"with Millet Yield (top~20 features, MLP meta-learner)}}\n"
                f"{bsl}label{{tab:shap_vs_corr}}\n"
                f"{bsl}resizebox{{{bsl}linewidth}}{{!}}{{%\n"
                f"{bsl}begin{{tabular}}{{lcccccc}}\n"
                f"{bsl}toprule\n{header} {bsl}{bsl}\n"
                f"{bsl}midrule\n{latex_body}\n"
                f"{bsl}bottomrule\n{bsl}end{{tabular}}}}\n"
                f"{bsl}end{{table}}\n"
            )
            (out_dir / 'shap_vs_corr_table.tex').write_text(latex_tex, encoding='utf-8')
        except Exception as _e:
            print(f"  [Interpret] LaTeX table failed: {_e}")

    except Exception as e:
        print(f"  [Interpret] Comparison table failed: {e}")

    print("  [Interpret] Done.")


# ═══════════════════════════════════════════════════════════════════════════════
#  ABLATION & TUNING (adaptées)
# ═══════════════════════════════════════════════════════════════════════════════

def run_ablation(dataset: TabSeqDataset, train_loader: DataLoader,
                 val_loader: DataLoader, device: torch.device,
                 out_dir: Path, in_dim: int, d_model: int, seq_len: int, args,
                 tab_scaler=None, yield_scaler=None,
                 train_idx=None, val_idx=None):
    import copy

    def _eval_base(model, ds):
        rows = []
        model.eval()
        with torch.no_grad():
            for s in range(len(ds)):
                b = ds[s]
                tab = b['tabular'].unsqueeze(0).to(device)
                y_pred, _ = model(tab)
                y_hat = y_pred.squeeze(0).cpu().numpy()
                y_true = b['yield'].numpy()
                yt = float(y_true[-1]) if y_true.size > 0 else np.nan
                yp = float(y_hat[-1]) if len(y_hat) > 0 else np.nan
                if yield_scaler is not None and np.isfinite(yt):
                    try: yt = float(yield_scaler.inverse_transform([[yt]])[0, 0])
                    except Exception: pass
                if yield_scaler is not None and np.isfinite(yp):
                    try: yp = float(yield_scaler.inverse_transform([[yp]])[0, 0])
                    except Exception: pass
                rows.append({'zone': b['zone'],
                             'yield_true': yt, 'yield_pred': yp})
        return pd.DataFrame(rows).dropna(subset=['yield_true'])

    print("  [Ablation] Training TimesNet_only…")
    m_tn = TimesNetModel(in_dim, d_model=d_model, top_k=3, channels=32,
                         n_layers=1, dropout_rate=0.3).to(device)
    train(m_tn, train_loader, val_loader, device, epochs=getattr(args, 'epochs', 5), lr=3e-4)

    print("  [Ablation] Training FEDformerLite_only…")
    m_fed = FEDformerLiteModel(in_dim, d_model=d_model,
                               n_modes=max(4, seq_len // 2),
                               n_layers=1, dropout_rate=0.3).to(device)
    train(m_fed, train_loader, val_loader, device, epochs=getattr(args, 'epochs', 5), lr=3e-4)

    print("  [Ablation] Training TimeMixer_only…")
    m_tm = TimeMixerModel(in_dim, seq_len=seq_len, d_model=d_model,
                          n_scales=2, n_layers=1, dropout_rate=0.3).to(device)
    train(m_tm, train_loader, val_loader, device, epochs=getattr(args, 'epochs', 5), lr=3e-4)

    base_variants = {
        'TimesNet_only':      m_tn,
        'FEDformerLite_only': m_fed,
        'TimeMixer_only':     m_tm,
    }

    results = []
    for name, model in base_variants.items():
        df = _eval_base(model, dataset)
        if not df.empty:
            n_zones = df['zone'].nunique()
            m = metrics_perf(df['yield_true'].to_numpy(), df['yield_pred'].to_numpy(), n_zones=n_zones)
            m['model'] = name
            results.append(m)
            plot_parity(df['yield_true'].to_numpy(), df['yield_pred'].to_numpy(),
                        out_dir / f'ablation_parity_{name}.png',
                        f'Ablation: {name}', model_name=name)

    # Full Ensemble = MLP stacking sur les 3 modèles ablation
    print("  [Ablation] Training Full_Ensemble (MLP stacking on ablation models)…")
    if train_idx is not None and val_idx is not None:
        try:
            stk_res = run_stacking_comparison(
                base_models=base_variants,
                dataset=dataset,
                train_idx=train_idx,
                val_idx=val_idx,
                tab_scaler=tab_scaler,
                yield_scaler=yield_scaler,
                device=device,
                out_dir=out_dir,
                stacking_mode='mlp',
                epochs=15,
            )
            if 'MLP_Stacking' in stk_res:
                m_ens = dict(stk_res['MLP_Stacking']['metrics'])
                m_ens['model'] = 'Full_Ensemble'
                results.append(m_ens)
        except Exception as e:
            print(f"  [Ablation] Full_Ensemble stacking failed: {e}")

    if results:
        ab_df = pd.DataFrame(results)
        ab_df.to_csv((out_dir / 'ablation_metrics.csv').as_posix(), index=False)

        # Bar chart
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for ax, metric in zip(axes, ['MAE', 'RMSE', 'R2']):
            if metric in ab_df.columns:
                colors = ['#4C72B0' if 'Ensemble' not in m else '#DD8452'
                          for m in ab_df['model']]
                ax.bar(ab_df['model'], ab_df[metric], color=colors)
                ax.set_title(metric)
                ax.set_xticklabels(ab_df['model'], rotation=30, ha='right', fontsize=8)
                ax.grid(axis='y', alpha=0.3)
        fig.suptitle('Ablation Study: Base Models vs Full Ensemble', fontsize=13)
        plt.tight_layout()
        plt.savefig((out_dir / 'ablation_metrics.png').as_posix(), dpi=300, bbox_inches='tight')
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    device = (torch.device('cuda')
               if (args.device == 'cuda' or
                   (args.device == 'auto' and torch.cuda.is_available()))
               else torch.device('cpu'))
    out_dir = Path(args.out_patches)
    reports_dir = out_dir / 'reports_tab'
    reports_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print('[1] Loading tabular agroecological data…')
    tab_df = load_tabular(Path(args.yields_csv))
    print(f"  Agro tabular: {len(tab_df)} rows")
    synth_reg = load_synth_by_region(Path(args.synthetic_by_region_dir))
    print(f"  By-region yields: {len(synth_reg)} rows")
    synth_nat = load_national_total(Path(args.synthetic_total_csv))
    print(f"  National total: {len(synth_nat)} rows")
    tab_df['year'] = tab_df['date'].dt.year
    if not synth_nat.empty:
        tab_df = tab_df.merge(synth_nat, on='year', how='left')
    if not synth_reg.empty:
        tab_df = tab_df.merge(
            synth_reg.rename(columns={'yield': 'region_yield_synth'}),
            on=['zone', 'year'], how='left')
    for c in ['region_yield_synth', 'national_yield']:
        if c in tab_df.columns:
            tab_df[c] = pd.to_numeric(tab_df[c], errors='coerce').ffill().bfill()

    # ── 2. Blockchain (optional) ─────────────────────────────────────────────
    print('[2] Creating blockchain records (optional)…')
    bc_df = create_region_yield_blockchain(tab_df, reports_dir)
    print(f"  Blockchain records: {len(bc_df)}")

    # ── 3. Dataset & split ────────────────────────────────────────────────────
    print('[3] Building dataset with non-overlapping windows…')
    dataset = TabSeqDataset(tab_df, seq_len=args.seq_len, stride=args.seq_len)  # non-overlapping
    if len(dataset) == 0:
        print('Empty dataset.')
        return
    print(f"  Total sequences: {len(dataset)}")

    # Strict temporal split by zone
    train_idx, val_idx = split_temporal_by_zone(dataset, split_ratio=0.2)
    print(f"  Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")
    verify_no_data_leakage(dataset, train_idx, val_idx, reports_dir)

    # Prepare loaders
    tab_scaler, yield_scaler = fit_scalers(dataset, train_idx)
    train_ds = SubScaled(dataset, train_idx, tab_scaler, yield_scaler)
    val_ds = SubScaled(dataset, val_idx, tab_scaler, yield_scaler)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    in_dim = len(dataset.tab_cols)
    seq_len = dataset.seq_len
    print(f"  in_dim={in_dim}  seq_len={seq_len}")

    # ── 4. Train base models ──────────────────────────────────────────────────
    print('[4] Training base models: TimesNet, FEDformerLite, TimeMixer…')
    base_models = build_base_neural_models(in_dim, seq_len, args, device)
    train_base_models(base_models, train_loader, val_loader, device, args)

    # ── 5. Evaluate base models ───────────────────────────────────────────────
    print('[5] Evaluating base models…')
    met_base = evaluate_base_models(base_models, dataset, yield_scaler, device, reports_dir)
    if not met_base.empty:
        plot_model_comparison(met_base, reports_dir / 'model_comparison_base.png',
                              'Base Model Comparison (TimesNet / FEDformerLite / TimeMixer)')

    # ── 6. Stacking comparison (default MLP vs PCA+LogReg) ────────────────────
    print('[6] Running stacking comparison (default MLP vs PCA+LogReg)…')
    stk_results = run_stacking_comparison(
        base_models=base_models,
        dataset=dataset,
        train_idx=train_idx,
        val_idx=val_idx,
        tab_scaler=tab_scaler,
        yield_scaler=yield_scaler,
        device=device,
        out_dir=reports_dir,
        stacking_mode=args.stacking_mode,
        epochs=30,
    )

    # ── 7. Tuning du MLP stacking pour obtenir le meilleur modèle ─────────────
    if args.run_tuning and 'MLP_Stacking' in stk_results:
        print('[7] Running hyperparameter tuning for MLP stacking...')
        # Récupérer les meta-features déjà construites
        all_ds_scaled = SubScaled(dataset, np.arange(len(dataset)), tab_scaler, yield_scaler)
        base_preds_all = collect_model_predictions_for_stacking(
            base_models, all_ds_scaled, yield_scaler, device)
        raw_feats, y_true_all = [], []
        for i in range(len(all_ds_scaled)):
            s = all_ds_scaled[i]
            raw_feats.append(s['tabular'].numpy()[-1].copy())
            y = s['yield'].numpy()
            yt = float(y[-1]) if y.size > 0 else np.nan
            if yield_scaler is not None and np.isfinite(yt):
                try:
                    yt = float(yield_scaler.inverse_transform([[yt]])[0, 0])
                except Exception:
                    pass
            y_true_all.append(yt)
        raw_feats = np.array(raw_feats, dtype=np.float32)
        y_true_all = np.array(y_true_all, dtype=np.float32)
        X_meta = np.concatenate([raw_feats, base_preds_all], axis=1)
        mask_valid = np.isfinite(y_true_all)
        X_meta = X_meta[mask_valid]
        y_meta = y_true_all[mask_valid]
        valid_positions = np.where(mask_valid)[0]
        tr_set = set(train_idx.tolist())
        va_set = set(val_idx.tolist())
        tr_meta = [i for i, orig in enumerate(valid_positions) if orig in tr_set]
        va_meta = [i for i, orig in enumerate(valid_positions) if orig in va_set]

        X_tr = X_meta[tr_meta] if tr_meta else X_meta
        y_tr = y_meta[tr_meta] if tr_meta else y_meta
        X_va = X_meta[va_meta] if va_meta else np.empty((0, X_meta.shape[1]))
        y_va = y_meta[va_meta] if va_meta else np.empty(0)

        meta_sc = StandardScaler().fit(X_tr)
        X_tr_s = meta_sc.transform(X_tr).astype(np.float32)
        X_va_s = meta_sc.transform(X_va).astype(np.float32) if X_va.shape[0] > 0 else X_va
        X_all_s = meta_sc.transform(X_meta).astype(np.float32)

        feature_names = list(dataset.tab_cols) + list(base_models.keys())
        if len(feature_names) < X_all_s.shape[1]:
            feature_names += [f'feat_{i}' for i in range(len(feature_names), X_all_s.shape[1])]
        feature_names = feature_names[:X_all_s.shape[1]]

        best_mlp_info = tune_stacking_mlp(
            X_tr_s, y_tr,
            X_va_s, y_va,
            X_all_s, y_meta,
            feature_names,
            reports_dir,
            device,
            trials=args.tuning_trials,
        )

        # Remplacer le MLP stacking par défaut par le meilleur
        stk_results['MLP_Stacking_Tuned'] = {
            'metrics': best_mlp_info['metrics_val'],
            'y_true_val': best_mlp_info['y_true_val'],
            'y_pred_val': best_mlp_info['y_pred_val'],
            'y_true_all': best_mlp_info['y_true_all'],
            'y_pred_all': best_mlp_info['y_pred_all'],
            'model': best_mlp_info['model'],
            'X_val_scaled': best_mlp_info['X_val_scaled'],
            'X_all_scaled': best_mlp_info['X_all_scaled'],
            'meta_scaler': meta_sc,
            'config': best_mlp_info['config'],
        }
        print(f"    Best tuned MLP config: {best_mlp_info['config']}")
        print(f"    Val MAE={best_mlp_info['metrics_val']['MAE']:.4f}, RMSE={best_mlp_info['metrics_val']['RMSE']:.4f}, R2={best_mlp_info['metrics_val']['R2']:.4f}")

        # Générer les figures pour le meilleur modèle
        plot_parity(best_mlp_info['y_true_val'], best_mlp_info['y_pred_val'],
                    reports_dir / 'yield_parity_MLP_Stacking_Tuned_val.png',
                    'Tuned MLP Stacking (validation)', model_name='MLP_Tuned')
        plot_residuals(best_mlp_info['y_true_val'], best_mlp_info['y_pred_val'],
                       reports_dir / 'yield_residual_hist_MLP_Tuned_val.png',
                       reports_dir / 'yield_residual_qq_MLP_Tuned_val.png',
                       reports_dir / 'yield_bland_altman_MLP_Tuned_val.png',
                       model_name='MLP_Tuned')

    # ── 8. Compiler toutes les métriques (base + stacking par défaut + stacking tuné) ──
    all_metric_rows = list(met_base.to_dict('records')) if not met_base.empty else []
    for stk_name, stk_val in stk_results.items():
        if 'metrics' in stk_val:
            row = stk_val['metrics'].copy()
            row['model'] = stk_name
            all_metric_rows.append(row)
    met_all = pd.DataFrame(all_metric_rows)
    if not met_all.empty:
        met_all.to_csv((reports_dir / 'model_comparison_metrics_all.csv').as_posix(), index=False)
        plot_model_comparison(met_all, reports_dir / 'model_comparison_all.png',
                              'All Models Performance (Base + Stacking)')

    # ── 9. Paired t-test: MLP_Tuned vs PCA+LogReg (corrected DOF) ────────────
    if 'MLP_Stacking_Tuned' in stk_results and 'PCA_LogReg_Stacking' in stk_results:
        mlp_tuned = stk_results['MLP_Stacking_Tuned']
        plr = stk_results['PCA_LogReg_Stacking']
        # Build zone identifiers for each validation sample
        # We need to get zone for each validation sample. We have y_true_val and y_pred_val,
        # but we also need the zone corresponding to each observation.
        # Recover zone for each validation sample by iterating over val_idx
        zone_list = []
        for idx in val_idx:
            zone_list.append(dataset.index[idx][0])
        # Ensure lengths match
        min_len = min(len(mlp_tuned['y_true_val']), len(zone_list))
        zone_list = zone_list[:min_len]
        t_res = corrected_paired_ttest(
            mlp_tuned['y_true_val'][:min_len], mlp_tuned['y_pred_val'][:min_len],
            plr['y_true_val'][:min_len], plr['y_pred_val'][:min_len],
            zone_list
        )
        print(f"  Corrected paired t-test (MLP_Tuned vs PCA+LogReg): t={t_res['t_stat']:.4f}, p={t_res['p_value']:.4g}, df={t_res['degrees_of_freedom']}")
        with open((reports_dir / 'corrected_ttest_mlp_tuned_vs_pcalogreg.json').as_posix(), 'w') as f:
            json.dump(t_res, f, indent=2)

    # ── 10. SHAP / Saliency pour le meilleur MLP ─────────────────────────────
    if args.explain and 'MLP_Stacking_Tuned' in stk_results:
        print('[10] Running SHAP / Saliency interpretability for tuned MLP...')
        mlp_tuned = stk_results['MLP_Stacking_Tuned']
        explain_mlp_stacking(
            mlp_model=mlp_tuned['model'],
            X_all_scaled=mlp_tuned['X_all_scaled'],
            y_true=mlp_tuned['y_true_all'],
            feature_names=feature_names,
            tab_df=tab_df,
            out_dir=reports_dir,
            device=device,
        )

    # ── 11. Pruning du meilleur MLP ──────────────────────────────────────────
    if args.run_pruning and 'MLP_Stacking_Tuned' in stk_results:
        from torch.nn.utils import prune as _prune
        print('[11] Running MLP-Full weight pruning on tuned model...')
        mlp_tuned = stk_results['MLP_Stacking_Tuned']
        X_all_s = mlp_tuned['X_all_scaled']
        y_all = mlp_tuned['y_true_all']
        model = mlp_tuned['model']

        # Évaluation baseline (0% pruning)
        with torch.no_grad():
            yh_ref = model(torch.from_numpy(X_all_s).to(device)).cpu().numpy()
        n_zones = tab_df['zone'].nunique() if 'zone' in tab_df else 1
        perf_ref = metrics_perf(y_all, yh_ref, n_zones=n_zones)
        n_params_orig = sum(p.numel() for p in model.parameters())

        pr_rows = [{'prune_amount': 0.0, 'model': 'MLP_Tuned',
                    'n_params': n_params_orig, **perf_ref}]

        for amt in [0.1, 0.2, 0.3, 0.5, 0.7]:
            import copy
            pr_model = copy.deepcopy(model).to(device)
            for m in pr_model.modules():
                if isinstance(m, nn.Linear):
                    try:
                        _prune.l1_unstructured(m, name='weight', amount=amt)
                    except Exception:
                        pass
            n_nonzero = sum(
                int((m.weight_mask if hasattr(m, 'weight_mask') else torch.ones_like(m.weight)).sum())
                for m in pr_model.modules() if isinstance(m, nn.Linear)
            )
            pr_model.eval()
            with torch.no_grad():
                yh_pr = pr_model(torch.from_numpy(X_all_s).to(device)).cpu().numpy()
            perf_pr = metrics_perf(y_all, yh_pr, n_zones=n_zones)
            pr_rows.append({'prune_amount': amt, 'model': 'MLP_Tuned',
                             'n_params': n_nonzero, **perf_pr})
            print(f"    sparsity={amt:.0%} → MAE={perf_pr['MAE']:.4f} R²={perf_pr['R2']:.4f}")

        pr_df = pd.DataFrame(pr_rows)
        pr_df.to_csv((reports_dir / 'pruning_results_tuned.csv').as_posix(), index=False)

        # Plot MAE et R²
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax2 = ax1.twinx()
        ax1.plot(pr_df['prune_amount']*100, pr_df['MAE'],
                 marker='o', color='#4C72B0', label='MAE')
        ax2.plot(pr_df['prune_amount']*100, pr_df['R2'],
                 marker='s', color='#DD8452', linestyle='--', label='R²')
        ax1.set_xlabel('Sparsity (% weights pruned)')
        ax1.set_ylabel('MAE (t/ha)', color='#4C72B0')
        ax2.set_ylabel('R²', color='#DD8452')
        ax1.tick_params(axis='y', labelcolor='#4C72B0')
        ax2.tick_params(axis='y', labelcolor='#DD8452')
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        plt.title('Tuned MLP Pruning: MAE and R² vs Sparsity')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig((reports_dir / 'pruning_results_tuned.png').as_posix(),
                    dpi=300, bbox_inches='tight')
        plt.close()

    # ── 12. Input data statistics ────────────────────────────────────────────
    try:
        analyze_input_data(tab_df, reports_dir)
    except Exception as e:
        print(f"  Data stats failed: {e}")

    # ── 13. Dynamic cross-validation (zone-grouped) ─────────────────────────
    if args.run_dyn_cv:
        print('[13] Running zone-grouped cross-validation...')
        dynamic_zone_grouped_cv(dataset, args, reports_dir,
                                tab_scaler, yield_scaler, device)

    # ── 14. Ablation (optionnel) ─────────────────────────────────────────────
    if args.run_ablation:
        print('[14] Running ablation study...')
        run_ablation(dataset, train_loader, val_loader, device, reports_dir,
                     in_dim=in_dim, d_model=args.d_model, seq_len=seq_len, args=args,
                     tab_scaler=tab_scaler, yield_scaler=yield_scaler,
                     train_idx=train_idx, val_idx=val_idx)

    # ── 15. Export all results to rendu.json ─────────────────────────────────
    print('[15] Exporting summary results to rendu.json...')
    rendu = {
        'args': vars(args),
        'dataset': {
            'n_samples': len(dataset),
            'n_features': in_dim,
            'seq_len': seq_len,
            'n_zones': int(tab_df['zone'].nunique()) if 'zone' in tab_df else 0,
            'years': [int(tab_df['year'].min()), int(tab_df['year'].max())],
        },
        'base_models': {},
        'stacking': {},
        'ablation': {},
        'tuning': {},
        'pruning': {},
        'paired_ttest': {},
        'dynamic_cv': {},
    }

    # Métriques des modèles de base
    if not met_base.empty:
        rendu['base_models'] = met_base.set_index('model').to_dict(orient='index')

    # Métriques des stacking (défaut et tuné)
    for stk_name, stk_val in stk_results.items():
        if 'metrics' in stk_val:
            rendu['stacking'][stk_name] = stk_val['metrics']
            if stk_name == 'MLP_Stacking_Tuned' and 'config' in stk_val:
                rendu['stacking'][stk_name]['best_config'] = stk_val['config']

    # Résultats de l'ablation
    abl_path = reports_dir / 'ablation_metrics.csv'
    if abl_path.exists():
        abl_df = pd.read_csv(abl_path)
        rendu['ablation'] = abl_df.set_index('model').to_dict(orient='index')

    # Résultats du tuning
    tune_path = reports_dir / 'tuning_results.csv'
    if tune_path.exists():
        tune_df = pd.read_csv(tune_path)
        rendu['tuning'] = tune_df.to_dict(orient='records')

    # Résultats du pruning (meilleur modèle)
    prune_path = reports_dir / 'pruning_results_tuned.csv'
    if prune_path.exists():
        prune_df = pd.read_csv(prune_path)
        rendu['pruning'] = prune_df.to_dict(orient='records')

    # Test t apparié corrigé
    ttest_path = reports_dir / 'corrected_ttest_mlp_tuned_vs_pcalogreg.json'
    if ttest_path.exists():
        with open(ttest_path) as f:
            rendu['paired_ttest'] = json.load(f)

    # CV dynamique (si exécutée)
    cv_summary_path = reports_dir / 'zone_cv_summary.csv'
    if cv_summary_path.exists():
        cv_df = pd.read_csv(cv_summary_path)
        rendu['dynamic_cv'] = cv_df.to_dict(orient='records')

    # Sauvegarde
    with open(reports_dir / 'rendu.json', 'w', encoding='utf-8') as f:
        json.dump(rendu, f, indent=2, ensure_ascii=False)

    print(f'    → Fichier sauvegardé : {reports_dir / "rendu.json"}')
    print(f'\n[Done] Reports written to: {reports_dir}')


if __name__ == '__main__':
    main()