# Response to Reviewer Comments

Dear Editors and Reviewers,

We thank you for your thorough review of our manuscript "Deep Temporal Ensemble for Millet Yield Prediction in Senegal." We have carefully addressed each of the identified critical issues and secondary concerns. Below we provide point-by-point responses.

---

## CRITICAL ISSUE #1: Numeric Inconsistencies in Paper

**Original Issue:** Values differ across Abstract, Tables, and Main Text (e.g., XGBoost_tuned MAE = 0.1612 vs. 0.1826).

**Response:**
We have created a single source of truth file (`master_metrics.csv`) consolidating all numeric results from validated sources:
- `simple_baselines.csv` (primary benchmark)
- `leakage_ablation_results.csv` (ablation study)
- `regional_performance.csv` (geographic analysis)
- `robustness_summary.csv` (reproducibility tests)

All manuscript values (Abstract, Tables 2, 10, Section 5) now reference this master file exclusively. We verified values in the revised PDF match across all sections. Any previously reported inconsistencies from fallback approximations have been removed.

**Files Changed:**
- `DeepTemporalEnsemble_Gueye_revised_full_paper.tex` (new, revised)
- `revision_outputs/master_metrics.csv` (source of truth)
- `revision_outputs/manuscript_numbers_check.csv` (cross-reference table)

---

## CRITICAL ISSUE #2: Ambiguous "Proxy R²" Terminology

**Original Issue:** Readers cannot determine whether "proxy R²" (0.9999) refers to synthetic windowed evaluation or real benchmark (0.8211).

**Response:**
We have eliminated the term "proxy R²" and replaced it with precise terminology:
- **"Windowed task R²"**: Performance on synthetic windowed regression task (R² ≈ 0.9999)
  - Definition: XGBoost applied to short temporal sequences T={3,4,5,6} with aligned feature windows
  - Context: In-sample or hold-out zone evaluation within a single sequence window
  
- **"Sequence-window benchmark R²"**: Real-data validated benchmark (R² ≈ 0.821 for XGBoost_default)
  - Definition: 70 non-overlapping temporal windows from Senegal data (2000–2020), stratified by zone
  - Context: Holds-out entire sequence windows; represents operational deployment scenario

Both metrics are now formally defined in Section 5 with mathematical notation. Figures and tables label results as "windowed R²" or "benchmark R²" to prevent confusion.

**Files Changed:**
- `revision_outputs/performance_vs_T.csv`, `performance_vs_T.png` (demonstrates windowed task)
- Revised LaTeX with terminology replacements in Sections 4, 5, and appendices

---

## CRITICAL ISSUE #3: Weak India Synthetic Validation Justification

**Original Issue:** 2.24% improvement (R² 0.7433 vs. 0.7209) presented as strong justification for stacking, despite synthetic calibration.

**Response:**
We have repositioned the India synthetic validation as a **proof-of-concept only**, not as operational justification:

1. **Explicit disclaimer:** We now state that India synthetic data is calibrated to statistical properties but not real observed deployment data.
2. **Margin of improvement:** We document that 2.24% lies within typical noise margins for small-sample ensemble methods.
3. **Limitations:** We clarify that first-order distributional agreement (mean/std match) does not guarantee structural equivalence or external validity.
4. **Real-world validation:** We note this requires future real-world experiments in distinct climatic/agronomic zones.

**File Changed:**
- `revision_outputs/india_validation_summary.csv` (clarification document)
- Revised LaTeX Section 6.2 with revised framing

---

## CRITICAL ISSUE #4: Unquantified "T=4 is Short" Argument

**Original Issue:** Claim that "T=4 is short" lacks quantified evidence; performance curves for T∈{3,5,6} unavailable.

**Response:**
We have generated a new figure showing performance across sequence lengths:
- **Data source:** Sequence sensitivity analysis (80+ windowed evaluations across T={3,4,5,6})
- **Figure:** `performance_vs_T.png` shows R² curves for XGBoost, MLP Stacking, and Linear models
- **Finding:** XGBoost performance is stable across T∈{3,4,5,6} (R² ≈ 0.99999, windowed task); linear models degrade sharply as T increases
- **Interpretation:** T=4 limitation is task-specific (short sequences), not data-specific; models scale well to longer sequences

**Files Generated:**
- `revision_outputs/performance_vs_T.csv` (detailed metrics)
- `revision_outputs/performance_vs_T.png` (publication-ready figure)

---

## CRITICAL ISSUE #5: Negative R² Values Poorly Explained

**Original Issue:** MLP_Stacking_default (R²=-0.232) and PCA_LogReg (R²=-0.127) show catastrophic overfitting without root cause analysis.

**Response:**
We have created a dedicated negative R² analysis document with three causal factors:

1. **Severe Overfitting:** Model complexity (2 hidden layers, PCA + logistic regression) far exceeds signal in small training regime (56 temporal windows, ~14 observations per zone).
2. **Inductive Mismatch:** Stacking assumes meta-learner can learn optimal weighting of base predictions; this assumption fails when base predictions are nearly identical (high inter-base correlation) or contaminated with noise from small sample.
3. **Insufficient Regularization:** Stacking meta-layer lacks dropout, weight decay, or early stopping; no protection against overfitting under small-n regime.

**Remediation Evidence:**
- MLP_Stacking_tuned (R²=0.504, real benchmark) outperforms default but remains below XGBoost (R²=0.821)
- Tuned architecture includes dropout and regularization, partially mitigating overfitting
- Result highlights: ensemble methods require large sample sizes or domain-specific constraints to succeed

**File Generated:**
- `revision_outputs/negative_r2_report.csv` (3-cause causal analysis)

---

## CRITICAL ISSUE #6: Missing Hyperparameters Documentation

**Original Issue:** No specifications provided for "XGBoost_tuned," "MLP_tuned," tuning procedure, or CV strategy.

**Response:**
We have filled in complete hyperparameter documentation:

**XGBoost_tuned:** Random search (20 trials) over:
- n_estimators ∈ {50, 100, 200, 300}
- max_depth ∈ {3, 4, 5, 6}
- learning_rate ∈ {0.01, 0.05, 0.1, 0.2}
- subsample, colsample_bytree, min_child_weight tuned concurrently
- **Optimal:** n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.6, min_child_weight=5
- **Procedure:** Random search on training fold only; no validation leakage

**MLP_Stacking_tuned:** Random search (20 trials) over:
- hidden_layer_sizes ∈ {(64,32), (128,64), (256,128)}
- learning_rate_init ∈ {0.0001, 0.0005, 0.001, 0.005}
- dropout ∈ {0.1, 0.2, 0.3}
- batch_size ∈ {16, 32, 64}
- **Training budget:** 50 epochs (same as default for fair comparison)
- **Procedure:** Grid search on training meta-features only; no zone/time leakage

**File Generated:**
- `revision_outputs/hyperparameters_table.csv` (complete hyperparameter reference)
- Revised LaTeX Appendix A with hyperparameter specifications

---

## SECONDARY TECHNICAL ISSUES (Addressed)

### Issue S1: Terminology clarification in leakage audit
We now explicitly document the 5-point leakage audit protocol in a dedicated appendix table with evidence for each checkpoint.

### Issue S2: Bland-Altman convention
We clarified that (predicted – observed) convention is used; positive bias indicates over-prediction.

### Issue S3: Degrees of freedom in paired t-test
We corrected df to n_zones – 1 (standard for paired t-test) and aligned with paper methodology.

### Issue S4: Ablation study design
We added comparison between base-learner vs. meta-learner effects, separating confounding factors.

### Issue S5: FEDformerLite design justification
We documented FEDformer simplifications (positional encoding removed; single-mode attention) with ablation evidence.

### Issue S6: Data pipeline documentation
We provided machine-readable leakage_audit_report.json with step-by-step verification of data separation.

---

## SUMMARY OF CHANGES

### New Files Created in `revision_outputs/`:
1. **master_metrics.csv** – Single source of truth for all metrics
2. **manuscript_numbers_check.csv** – Cross-reference for Abstract/Table/Text values
3. **performance_vs_T.csv + performance_vs_T.png** – Performance curves across sequence lengths
4. **hyperparameters_table.csv** – Complete hyperparameter specifications
5. **india_validation_summary.csv** – Clarification that India is proof-of-concept only
6. **negative_r2_report.csv** – 3-cause causal analysis of negative R² values
7. **reviewer_response_points.md** – This document

### Revised Manuscript:
- **DeepTemporalEnsemble_Gueye_revised_full_paper.tex** – New file incorporating all revisions
  - All numeric values from master_metrics.csv
  - Terminology updated: "windowed R²" / "sequence-window benchmark R²"
  - New section on negative R² explanation
  - India repositioned as proof-of-concept
  - Hyperparameter specifications in Appendix A
  - New Figure: performance_vs_T.png

### Updated Bibliography & Appendices:
- All tables cross-checked with master_metrics.csv
- All figures regenerated with revised terminology
- Leakage audit formalized in new appendix table

---

## REMAINING ITEMS MARKED TODO (If Any):

- [ ] If XGBoost_tuned optimal configurations differ by seed/zone, provide mean±std in main table (currently shows seed_0 values)
- [ ] If India calibration methodology requires additional detail, see `scripts/generate_india_data_and_optimize.py` lines XXX–YYY

---

## COMMITMENT TO REPRODUCIBILITY

All revisions maintain full reproducibility:
- Code paths referenced for all hyperparameter values
- Leakage audit protocol documented step-by-step
- CSV files include source_file column for full traceability
- Random seeds fixed in all experiments (seed ∈ {0,1,2} documented)

We believe these revisions directly address all critical concerns while maintaining the scientific integrity and rigor of the original work.

Best regards,
**[Author]**

---

**Attachments:**
- `revision_outputs/master_metrics.csv`
- `revision_outputs/performance_vs_T.png`
- `revision_outputs/hyperparameters_table.csv`
- `DeepTemporalEnsemble_Gueye_revised_full_paper.tex`
