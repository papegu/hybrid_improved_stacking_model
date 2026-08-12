from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = ROOT / "dataset_paper_12"
OUTPUT_DIR = BASE_DIR / "review_outputs"

REAL_DATA = ROOT / "processed" / "complete_dataset.csv"
SYNTH_NATIONAL = ROOT / "synthetic" / "senegal_mil_yields_2000_2020.csv"
SYNTH_BY_REGION = ROOT / "synthetic" / "by_region"

INDIA_REAL = ROOT / "dataset_paper_12" / "data" / "india_crop_yield.csv"
INDIA_SYNTH = ROOT / "dataset_paper_12" / "data" / "india_crop_yield_synthetic.csv"

SK_OUT = ROOT / "outputs" / "sklearn_corrected"
INDIA_OUT = ROOT / "outputs" / "india_validation"

def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR

def soft_message(msg: str):
    print(f"[reviewer-experiments] {msg}")
<<<<<<< Updated upstream

=======
>>>>>>> Stashed changes
def warn_missing_input(name: str, expected_hint: str, hard_fail: bool = False):
    msg = (
        f"Input '{name}' not found. "
        f"Expected location: {expected_hint}"
    )
    if hard_fail:
        raise FileNotFoundError(msg)
    print(f"[reviewer-experiments][WARNING] {msg}")
<<<<<<< Updated upstream
=======

def find_existing(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None
>>>>>>> Stashed changes

def load_real_senegal():
    if REAL_DATA.exists():
        df = pd.read_csv(REAL_DATA)
        soft_message(f"Loaded Senegal real data: {REAL_DATA} shape={df.shape}")
        return df
    warn_missing_input("processed/complete_dataset.csv", str(REAL_DATA))
    return None

def load_synth_senegal():
    if SYNTH_NATIONAL.exists():
        df = pd.read_csv(SYNTH_NATIONAL)
        soft_message(f"Loaded Senegal synthetic data: {SYNTH_NATIONAL} shape={df.shape}")
        return df
    warn_missing_input("synthetic/senegal_mil_yields_2000_2020.csv", str(SYNTH_NATIONAL))
    return None

def load_india_pair():
    real_df = pd.read_csv(INDIA_REAL) if INDIA_REAL.exists() else None
    synth_df = pd.read_csv(INDIA_SYNTH) if INDIA_SYNTH.exists() else None

    if real_df is not None:
        soft_message(f"Loaded India real data: {INDIA_REAL} shape={real_df.shape}")
    else:
        warn_missing_input("dataset_paper_12/data/india_crop_yield.csv", str(INDIA_REAL))

    if synth_df is not None:
        soft_message(f"Loaded India synthetic data: {INDIA_SYNTH} shape={synth_df.shape}")
    else:
        warn_missing_input("dataset_paper_12/data/india_crop_yield_synthetic.csv", str(INDIA_SYNTH))

    return real_df, synth_df

def infer_columns(df):
    if df is None:
        return {}

    cols = {c.lower(): c for c in df.columns}
    result = {"zone": None, "region": None, "year": None, "target": None}

    for candidate in ["zone", "zones", "district", "area"]:
        if candidate in cols:
            result["zone"] = cols[candidate]
            break

    for candidate in ["region", "admin_region", "state"]:
        if candidate in cols:
            result["region"] = cols[candidate]
            break

    for candidate in ["year", "annee", "date"]:
        if candidate in cols:
            result["year"] = cols[candidate]
            break

    for candidate in ["yield", "yield_kg_ha", "yield_t_ha", "yield_tha", "target"]:
        if candidate in cols:
            result["target"] = cols[candidate]
            break

    return result

def scan_sklearn_outputs():
    found = {
        "base_dir_exists": SK_OUT.exists(),
        "csv_files": [],
        "json_files": [],
        "png_files": [],
    }
    if not SK_OUT.exists():
        return found

    for p in SK_OUT.rglob("*"):
        if p.is_file():
            if p.suffix.lower() == ".csv":
                found["csv_files"].append(str(p))
            elif p.suffix.lower() == ".json":
                found["json_files"].append(str(p))
            elif p.suffix.lower() == ".png":
                found["png_files"].append(str(p))
    return found

def load_first_existing_csv(candidates):
    for c in candidates:
        p = Path(c)
        if p.exists():
            try:
                df = pd.read_csv(p)
                soft_message(f"Loaded existing results CSV: {p} shape={df.shape}")
                return p, df
            except Exception as e:
                soft_message(f"Could not read {p}: {e}")
    return None, None

def load_first_existing_json(candidates):
    for c in candidates:
        p = Path(c)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                soft_message(f"Loaded existing results JSON: {p}")
                return p, data
            except Exception as e:
                soft_message(f"Could not read {p}: {e}")
    return None, None
