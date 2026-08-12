from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision_outputs"
OUT.mkdir(exist_ok=True)

print(f"[build_response] OUT={OUT}", file=sys.stderr)

TEXT = """# Response to Reviewer

## Reviewer Concern 1: Numerical inconsistencies
Response:
We created a single master metrics file (`master_metrics.csv`) and aligned all values in the abstract, tables, and main text to this source of truth. We also removed stale values originating from invalid fallback outputs.

## Reviewer Concern 2: Ambiguity of "proxy R²"
Response:
We removed the term "proxy R²" from the manuscript and replaced it with explicit terminology: "windowed task R²" or "sequence-window benchmark R²". We now define this benchmark clearly and distinguish it from the validated real-data benchmark.

## Reviewer Concern 3: Overstatement of India synthetic validation
Response:
We revised the manuscript to present the India synthetic analysis strictly as a proof-of-concept. We explicitly state that synthetic first-order agreement does not establish full external validity and does not override the Senegal real-data benchmark.

## Reviewer Concern 4: Lack of quantified argument for short T
Response:
We added a new figure (`performance_vs_T.png`) summarizing performance across T in {3,4,5,6} for the windowed sequence benchmark.

## Reviewer Concern 5: Negative R² values not sufficiently explained
Response:
We added a dedicated explanation linking negative R² values to overfitting under small sample size, mismatch between model complexity and data regime, and insufficient regularization in stacking variants.

## Reviewer Concern 6: Missing hyperparameters
Response:
We added an appendix table summarizing model hyperparameters and indicating which settings were defaults and which resulted from tuning.
"""

def main():
    try:
        (OUT / "reviewer_response_points.md").write_text(TEXT, encoding="utf-8")
        print(f"Saved: {OUT / 'reviewer_response_points.md'}")
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

if __name__ == "__main__":
    main()
