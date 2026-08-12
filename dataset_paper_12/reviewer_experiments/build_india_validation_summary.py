from pathlib import Path
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review_outputs"
OUT = ROOT / "revision_outputs"
OUT.mkdir(exist_ok=True)

print(f"[build_india] OUT={OUT}", file=sys.stderr)

def main():
    try:
        synth = pd.read_csv(REVIEW / "synthetic_audit_summary.csv")
        print(f"[build_india] Loaded synthetic_audit_summary.csv", file=sys.stderr)

        # If you later add India model comparison CSV, append it here.
        summary = [{
            "claim_level": "proof_of_concept_only",
            "reason_1": "India validation is synthetic/calibrated rather than fully observed real deployment data",
            "reason_2": "Aggregate first-order distributional agreement does not prove structural equivalence",
            "reason_3": "Synthetic validation should not override real-data Senegal benchmark conclusions"
        }]

        pd.DataFrame(summary).to_csv(OUT / "india_validation_summary.csv", index=False)
        print(f"Saved: {OUT / 'india_validation_summary.csv'}")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

if __name__ == "__main__":
    main()