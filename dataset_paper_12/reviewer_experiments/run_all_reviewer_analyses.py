import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "review_q1_robustness_multisplit.py",
    "review_q2_sequence_sensitivity.py",
    "review_q3_leakage_ablation.py",
    "review_q4_regional_analysis.py",
    "review_q5_uncertainty_calibration.py",
    "review_q6_error_analysis.py",
    "review_q7_synthetic_audit.py",
    "review_q8_simple_baselines.py",
]

def main():
    here = Path(__file__).resolve().parent
    python = sys.executable

    print("[runner] Starting all reviewer analyses...")
    for script in SCRIPTS:
        script_path = here / script
        print(f"[runner] Running {script_path.name}")
        result = subprocess.run([python, str(script_path)], cwd=str(here.parent.parent))
        if result.returncode != 0:
            print(f"[runner] WARNING: {script} exited with code {result.returncode}")
        else:
            print(f"[runner] Completed {script}")
    print("[runner] All reviewer analyses finished.")

if __name__ == "__main__":
    main()