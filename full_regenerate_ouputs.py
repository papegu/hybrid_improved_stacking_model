import os
import sys
import json
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent

SRC_SKLEARN = ROOT / "simulation_corrected_sklearn.py"
SRC_INDIA = ROOT / "generate_india_data_and_optimize.py"

BACKUP_DIR = ROOT / "scripts_rerun"
OUT_DIR = ROOT / "outputs"
SK_OUT = OUT_DIR / "sklearn_corrected"
INDIA_OUT = OUT_DIR / "india_validation"
FIGS_DIR = ROOT / "dataset_paper_12" / "figs"

REQUIRED_INPUTS = [
    ROOT / "processed" / "complete_dataset.csv",
    ROOT / "synthetic" / "senegal_mil_yields_2000_2020.csv",
    ROOT / "synthetic" / "by_region",
    SRC_SKLEARN,
    SRC_INDIA,
]

FIGURES_TO_COPY = [
    ("outputs/sklearn_corrected/seed_0/model_comparison.png", "model_comparison.png"),
    ("outputs/sklearn_corrected/seed_0/parity_XGBoost_default.png", "parity_XGBoost_default.png"),
    ("outputs/sklearn_corrected/seed_0/bland_altman_XGBoost_default.png", "bland_altman_XGBoost_default.png"),
    ("outputs/sklearn_corrected/seed_0/residual_hist_XGBoost_default.png", "residual_hist_XGBoost_default.png"),
    ("outputs/sklearn_corrected/seed_0/parity_MLP_Stacking_Tuned.png", "parity_MLP_Stacking_Tuned.png"),
    ("outputs/sklearn_corrected/seed_0/bland_altman_MLP_Stacking_Tuned.png", "bland_altman_MLP_Stacking_Tuned.png"),
    ("outputs/sklearn_corrected/seed_0/residual_hist_MLP_Stacking_Tuned.png", "residual_hist_MLP_Stacking_Tuned.png"),
    ("outputs/sklearn_corrected/seed_0/feature_importance_pearson.png", "feature_importance_pearson.png"),
    ("outputs/india_validation/india_model_comparison.png", "india_model_comparison.png"),
    ("outputs/india_validation/india_feature_importance.png", "india_feature_importance.png"),
]

def header(msg):
    print("\n" + "=" * 100)
    print(msg)
    print("=" * 100)

def run_cmd(cmd, cwd=None):
    print("\n>>>", " ".join(map(str, cmd)))
    result = subprocess.run(cmd, cwd=str(cwd or ROOT))
    print("<<< exit code =", result.returncode)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(map(str, cmd))}")
    return result.returncode

def check_inputs():
    header("1) CHECK INPUT FILES")
    missing = []
    for p in REQUIRED_INPUTS:
        ok = p.exists()
        print(f"[{'OK' if ok else 'MISSING'}] {p}")
        if not ok:
            missing.append(str(p))
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

def backup_scripts():
    header("2) BACKUP RERUN SCRIPTS")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for src in [SRC_SKLEARN, SRC_INDIA]:
        dst = BACKUP_DIR / src.name
        shutil.copy2(src, dst)
        print(f"Copied: {src} -> {dst}")

def clean_outputs():
    header("3) CLEAN OUTPUTS")
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
        print(f"Removed: {OUT_DIR}")
    SK_OUT.mkdir(parents=True, exist_ok=True)
    INDIA_OUT.mkdir(parents=True, exist_ok=True)
    print(f"Created: {SK_OUT}")
    print(f"Created: {INDIA_OUT}")

def rerun_sklearn():
    header("4) RUN CORRECTED SKLEARN PIPELINE")
    run_cmd([sys.executable, str(SRC_SKLEARN)])

def rerun_india():
    header("5) RUN INDIA SYNTHETIC VALIDATION")
    run_cmd([sys.executable, str(SRC_INDIA)])

def copy_figures():
    header("6) COPY FIGURES FOR LATEX")
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    missing = []

    for rel_src, dst_name in FIGURES_TO_COPY:
        src = ROOT / rel_src
        dst = FIGS_DIR / dst_name
        if src.exists():
            shutil.copy2(src, dst)
            copied.append(dst_name)
            print(f"Copied: {src} -> {dst}")
        else:
            missing.append(rel_src)
            print(f"[MISSING FIGURE] {src}")

    return {"copied": copied, "missing": missing}

def build_summary(fig_summary):
    header("7) BUILD SUMMARY")
    summary = {
        "timestamp": datetime.now().isoformat(),
        "outputs_generated": {},
        "figures": fig_summary,
    }

    for folder in [SK_OUT, INDIA_OUT, FIGS_DIR]:
        if folder.exists():
            files = sorted(
                str(p.relative_to(ROOT))
                for p in folder.rglob("*")
                if p.is_file()
            )
            summary["outputs_generated"][str(folder.relative_to(ROOT))] = files
            print(f"\n[{folder.relative_to(ROOT)}] {len(files)} files")
            for f in files[:30]:
                print(" -", f)
            if len(files) > 30:
                print(" - ...")

    out = ROOT / "full_regenerate_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary: {out}")

def main():
    check_inputs()
    backup_scripts()
    clean_outputs()
    rerun_sklearn()
    rerun_india()
    fig_summary = copy_figures()
    build_summary(fig_summary)

    header("DONE")
    print("All outputs regenerated successfully.")
    print("You can now review outputs/, compile the LaTeX manuscript, and push to GitHub.")

if __name__ == "__main__":
    main()