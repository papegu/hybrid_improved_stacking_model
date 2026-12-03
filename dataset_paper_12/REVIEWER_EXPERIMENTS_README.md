# Reviewer-Response Experiment Guide

This folder (`dataset_paper_12/reviewer_experiments/`) contains eight
self-contained Python scripts that address the reviewer comments raised
during the revision of:

> **DeepTemporalEnsemble for Senegalese Millet Yield Prediction**  
> `dataset_paper_12/DeepTemporalEnsemble_Gueye_revised_C1C2C3C4C5.tex`

---

## Quick start

```bash
# From the repository root – runs all experiments sequentially:
python dataset_paper_12/run_all_reviewer_experiments.py
```

Or run a single script:

```bash
python dataset_paper_12/reviewer_experiments/q1_robustness_multisplit.py
```

All outputs are written to `dataset_paper_12/review_outputs/`.

---

## Requirements

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
# optional for real-data ablation:
pip install xgboost
```

---

## Scripts overview

| Script | Reviewer question | Key outputs |
|--------|------------------|-------------|
| `q1_robustness_multisplit.py` | Is XGBoost superiority robust across repeated splits? | `robustness_results.csv`, `robustness_summary.csv`, `robustness_boxplot.png` |
| `q2_sequence_sensitivity.py` | How sensitive are results to T and stride? | `sequence_sensitivity_results.csv`, `sequence_sensitivity_heatmap.png` |
| `q3_leakage_ablation.py` | What is the performance drop from removing each leaky feature? | `leakage_ablation_results.csv`, `leakage_ablation_summary.csv`, `leakage_ablation_plot.png` |
| `q4_regional_analysis.py` | Is the model equally good across all 14 regions? | `regional_performance.csv`, `regional_r2_barplot.png` |
| `q5_uncertainty_calibration.py` | Are prediction intervals well-calibrated? | `uncertainty_calibration.csv`, `uncertainty_calibration_plot.png` |
| `q6_error_analysis.py` | Where does the model fail (error diagnostics)? | `error_analysis.csv`, `error_vs_target.png`, `residual_histogram.png`, `residual_qq.png` |
| `q7_synthetic_audit.py` | Is the synthetic validation distributionally credible? | `synthetic_audit.csv`, `synthetic_audit_statistics.csv`, `synthetic_vs_real_distribution.png` |
| `q8_simple_baselines.py` | How much better than trivial baselines is the model? | `simple_baselines.csv`, `simple_baselines_comparison.png` |

---

## Connecting to real data

Every script contains a **REAL-DATA ADAPTER** section at the top.  To
replace the simulated data with your actual pipeline outputs:

1. Open the script you want to upgrade.
2. Set the `REAL_*_CSV` constant(s) at the top to point at the relevant
   CSV files produced by `millet_pipeline_miel_corrected.py` or any other
   pipeline script in the repository root.
3. Re-run the script.  It will automatically use the real data and produce
   updated figures/tables.

Example for Q1:

```python
# In q1_robustness_multisplit.py, change:
REAL_RESULTS_CSV = None
# to:
REAL_RESULTS_CSV = "outputs/eval_results_all_seeds.csv"
```

---

## Expected inputs (when using real data)

| Variable | Expected CSV columns |
|----------|---------------------|
| `REAL_RESULTS_CSV` (Q1) | `model, R2, MAE, RMSE, [repeat]` |
| `REAL_DATASET_CSV` (Q2) | full feature matrix used by your pipeline |
| `REAL_FEATURES_CSV` (Q3) | all features + target col (see `REAL_TARGET_COL`) |
| `REAL_PREDICTIONS_CSV` (Q4, Q5, Q6) | `region, y_true, y_pred, [y_std, year, rainfall_mm]` |
| `REAL_SENEGAL_CSV` + `REAL_SYNTHETIC_CSV` (Q7) | `yield_ton_ha, [rainfall_mm, temperature_mean_c, ndvi_mean]` |
| `REAL_DATASET_CSV` (Q8) | `year, region, yield_ton_ha, [climate cols]` |

---

## Outputs to cite in the paper

The following generated files should be inserted into the manuscript
(see the TODO blocks in the `.tex` file):

| Output file | Paper location |
|-------------|---------------|
| `robustness_boxplot.png` | New Fig. R1 – Robustness section |
| `robustness_summary.csv` | New Table R1 – Robustness section |
| `sequence_sensitivity_heatmap.png` | New Fig. R2 – Sensitivity section |
| `leakage_ablation_plot.png` | New Fig. R3 – Leakage ablation section |
| `leakage_ablation_summary.csv` | New Table R2 – Leakage ablation section |
| `regional_r2_barplot.png` | New Fig. R4 – Regional heterogeneity section |
| `regional_performance.csv` | New Table R3 – Regional heterogeneity section |
| `uncertainty_calibration_plot.png` | New Fig. R5 – Uncertainty section |
| `error_vs_target.png` + `residual_qq.png` | New Fig. R6 – Error diagnostics section |
| `synthetic_vs_real_distribution.png` | New Fig. R7 – Synthetic audit section |
| `synthetic_audit_statistics.csv` | New Table R4 – Synthetic audit section |
| `simple_baselines_comparison.png` | New Fig. R8 – Baselines comparison section |
| `simple_baselines.csv` | New Table R5 – Baselines comparison section |

---

## Workflow after pulling

```bash
# 1. Pull the branch
git pull

# 2. Install dependencies
pip install -r requirements.txt
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost

# 3. (Optional) Point scripts at your real CSV files
#    Edit the REAL_*_CSV constants in each script under reviewer_experiments/

# 4. Run all experiments
python dataset_paper_12/run_all_reviewer_experiments.py

# 5. Review outputs
ls dataset_paper_12/review_outputs/

# 6. Push results
git add dataset_paper_12/review_outputs/
git commit -m "Add reviewer experiment outputs"
git push
```

---

*Generated automatically as part of the reviewer-response package.
Do not edit the outputs directly – re-run the scripts to regenerate them.*
