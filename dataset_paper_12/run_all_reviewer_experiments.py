"""
Master runner – executes all reviewer-response experiments sequentially.

Usage (from repo root):
    python dataset_paper_12/run_all_reviewer_experiments.py

Each sub-script is called as an independent module.  Failures in one script
are caught and reported so the remaining scripts still execute.

All outputs are written to:  dataset_paper_12/review_outputs/
"""

import importlib
import os
import sys
import traceback

# Ensure the reviewer_experiments package is importable when running from repo root
_REPO_ROOT = os.path.abspath(os.path.dirname(__file__) if "__file__" in dir()
                             else os.getcwd())
_PKG_DIR = os.path.join(_REPO_ROOT, "reviewer_experiments")
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

OUT_DIR = os.path.join(_REPO_ROOT, "review_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

SCRIPTS = [
    ("Q1 – Robustness multi-split",       "reviewer_experiments.q1_robustness_multisplit"),
    ("Q2 – Sequence / stride sensitivity", "reviewer_experiments.q2_sequence_sensitivity"),
    ("Q3 – Leakage-feature ablation",      "reviewer_experiments.q3_leakage_ablation"),
    ("Q4 – Regional heterogeneity",        "reviewer_experiments.q4_regional_analysis"),
    ("Q5 – Uncertainty calibration",       "reviewer_experiments.q5_uncertainty_calibration"),
    ("Q6 – Error / residual analysis",     "reviewer_experiments.q6_error_analysis"),
    ("Q7 – Synthetic-vs-real audit",       "reviewer_experiments.q7_synthetic_audit"),
    ("Q8 – Simple baselines comparison",   "reviewer_experiments.q8_simple_baselines"),
]


def main():
    print("=" * 70)
    print("  Reviewer-Response Experiment Suite")
    print(f"  Output directory: {OUT_DIR}")
    print("=" * 70)

    passed, failed = [], []

    for label, module_path in SCRIPTS:
        print(f"\n{'─'*60}")
        print(f"  Running: {label}")
        print(f"{'─'*60}")
        try:
            mod = importlib.import_module(module_path)
            # Re-import to pick up any state if runner is called twice
            importlib.reload(mod)
            mod.main()
            passed.append(label)
            print(f"  ✓ {label} completed successfully.")
        except Exception as exc:  # noqa: BLE001
            failed.append((label, exc))
            print(f"  ✗ {label} FAILED: {exc}", file=sys.stderr)
            traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"  Summary: {len(passed)} passed, {len(failed)} failed")
    if failed:
        print("  Failed scripts:")
        for lbl, err in failed:
            print(f"    • {lbl}: {err}")
    print(f"\n  All outputs are in: {OUT_DIR}")
    print("=" * 70)

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
