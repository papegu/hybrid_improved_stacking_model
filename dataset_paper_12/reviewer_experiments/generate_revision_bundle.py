import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "build_master_metrics.py",
    "build_performance_vs_T.py",
    "build_hyperparams_table.py",
    "build_india_validation_summary.py",
    "build_negative_r2_report.py",
    "build_response_to_reviewers.py",
]

def main():
    here = Path(__file__).resolve().parent
    py = sys.executable

    for script in SCRIPTS:
        print(f"[revision] Running {script}")
        subprocess.run([py, str(here / script)], check=True)

    print("[revision] Revision bundle generated successfully.")

if __name__ == "__main__":
    main()