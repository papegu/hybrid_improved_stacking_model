import os
import sys
import json
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent

CANDIDATE_INPUTS = [
    "processed/complete_dataset.csv",
    "synthetic/senegal_mil_yields_2000_2020.csv",
    "synthetic/by_region",
    "outputs/sklearn_corrected/millet_pipeline_miel_corrected.py",
    "outputs/sklearn_corrected/simulation_corrected_sklearn.py",
    "outputs/india_validation/generate_india_data_and_optimize.py",
]

def print_header(title: str):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def safe_exists(relpath: str):
    return (ROOT / relpath).exists()

def scan_repository():
    print_header("1) SCAN DU REPOSITORY")
    summary = {
        "root": str(ROOT),
        "timestamp": datetime.now().isoformat(),
        "found": {},
        "top_level": [],
    }

    for p in sorted(ROOT.iterdir()):
        summary["top_level"].append(p.name)

    for rel in CANDIDATE_INPUTS:
        summary["found"][rel] = safe_exists(rel)

    print("Top-level entries:")
    for name in summary["top_level"]:
        print(f"  - {name}")

    print("\nRequired / useful files:")
    for rel, ok in summary["found"].items():
        print(f"  [{'OK' if ok else 'MISSING'}] {rel}")

    out = ROOT / "repository_scan_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out}")
    return summary

def inspect_csv(path: Path, max_cols=20):
    print(f"\nInspecting CSV: {path}")
    import pandas as pd
    df = pd.read_csv(path)
    print(f"  shape = {df.shape}")
    print(f"  columns = {list(df.columns)[:max_cols]}")
    if "zone" in df.columns:
        print(f"  n_zones = {df['zone'].nunique()}")
    if "year" in df.columns:
        print(f"  years = {df['year'].min()} -> {df['year'].max()}")
    if "yield" in df.columns:
        print(f"  yield mean/std = {df['yield'].mean():.4f} / {df['yield'].std():.4f}")
    elif "yield_kg_ha" in df.columns:
        print(f"  yield_kg_ha mean/std = {df['yield_kg_ha'].mean():.4f} / {df['yield_kg_ha'].std():.4f}")
    return {
        "path": str(path),
        "shape": list(df.shape),
        "columns": list(df.columns),
    }

def inspect_inputs():
    print_header("2) INSPECTION DES DONNÉES D’ENTRÉE")
    report = {}
    main_csv = ROOT / "processed" / "complete_dataset.csv"
    nat_csv = ROOT / "synthetic" / "senegal_mil_yields_2000_2020.csv"

    if main_csv.exists():
        report["complete_dataset"] = inspect_csv(main_csv)
    else:
        print("Missing processed/complete_dataset.csv")

    if nat_csv.exists():
        report["national_synth"] = inspect_csv(nat_csv)
    else:
        print("Missing synthetic/senegal_mil_yields_2000_2020.csv")

    reg_dir = ROOT / "synthetic" / "by_region"
    if reg_dir.exists():
        files = sorted(reg_dir.rglob("*.csv"))
        print(f"\nFound {len(files)} regional synthetic CSV files in {reg_dir}")
        report["regional_csv_count"] = len(files)
        if files:
            report["first_regional_csv"] = inspect_csv(files[0])
    else:
        print("Missing synthetic/by_region")

    out = ROOT / "input_data_inspection.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out}")
    return report

def run_cmd(cmd, cwd=None, env=None):
    print("\n>>> RUNNING")
    print(" ".join(map(str, cmd)))
    result = subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        env=env,
        text=True,
    )
    print(f"<<< EXIT CODE: {result.returncode}")
    return result.returncode

def copy_script_if_needed(src: Path, dst: Path):
    if not src.exists():
        raise FileNotFoundError(src)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
        print(f"Copied {src} -> {dst}")

def rerun_pytorch_pipeline():
    print_header("3) RELANCE DU PIPELINE PYTORCH COMPLET")
    src = ROOT / "outputs" / "sklearn_corrected" / "millet_pipeline_miel_corrected.py"
    dst = ROOT / "millet_pipeline_miel_corrected.py"
    copy_script_if_needed(src, dst)

    cmd = [
        sys.executable, str(dst),
        "--out-patches", "rerun_outputs/pytorch_full",
        "--yields-csv", "processed/complete_dataset.csv",
        "--synthetic-by-region-dir", "synthetic/by_region",
        "--synthetic-total-csv", "synthetic/senegal_mil_yields_2000_2020.csv",
        "--n-seeds", "3",
        "--run-tuning",
        "--tune-xgboost",
        "--run-ablation",
        "--run-dyn-cv",
        "--dyn-cv-folds", "5",
        "--dyn-cv-epochs", "20",
        "--explain",
    ]
    return run_cmd(cmd)

def rerun_sklearn_pipeline():
    print_header("4) RELANCE DU PIPELINE SKLEARN CORRIGÉ")
    src = ROOT / "outputs" / "sklearn_corrected" / "simulation_corrected_sklearn.py"
    dst = ROOT / "simulation_corrected_sklearn.py"
    copy_script_if_needed(src, dst)

    cmd = [sys.executable, str(dst)]
    return run_cmd(cmd)

def rerun_india_validation():
    print_header("5) RELANCE DE LA VALIDATION INDE")
    src = ROOT / "outputs" / "india_validation" / "generate_india_data_and_optimize.py"
    dst = ROOT / "generate_india_data_and_optimize.py"
    copy_script_if_needed(src, dst)

    cmd = [sys.executable, str(dst)]
    return run_cmd(cmd)

def summarize_outputs():
    print_header("6) RÉSUMÉ DES FICHIERS GÉNÉRÉS")
    targets = [
        ROOT / "rerun_outputs",
        ROOT / "outputs" / "sklearn_corrected",
        ROOT / "outputs" / "india_validation",
    ]
    summary = {}

    for t in targets:
        if t.exists():
            files = [str(p.relative_to(ROOT)) for p in t.rglob("*") if p.is_file()]
            summary[str(t.relative_to(ROOT))] = files
            print(f"\n[{t.relative_to(ROOT)}] {len(files)} files")
            for f in files[:40]:
                print("  -", f)
            if len(files) > 40:
                print("  ...")
        else:
            summary[str(t.relative_to(ROOT))] = []
            print(f"\n[{t.relative_to(ROOT)}] MISSING")

    out = ROOT / "rerun_output_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out}")
    return summary

def main():
    scan_repository()
    inspect_inputs()

    rc1 = rerun_pytorch_pipeline()
    rc2 = rerun_sklearn_pipeline()
    rc3 = rerun_india_validation()

    summarize_outputs()

    final = {
        "pytorch_pipeline_exit_code": rc1,
        "sklearn_pipeline_exit_code": rc2,
        "india_validation_exit_code": rc3,
    }
    out = ROOT / "rerun_execution_status.json"
    out.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print_header("7) STATUT FINAL")
    print(json.dumps(final, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()