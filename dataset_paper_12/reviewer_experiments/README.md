# Reviewer Experiments Package

This folder contains reproducible reviewer-oriented analyses to strengthen the manuscript:

`dataset_paper_12/DeepTemporalEnsemble_Gueye_revised_C1C2C3C4C5.tex`

## Goals

These scripts generate CSV summaries and PNG figures for:
1. repeated-split robustness
2. sequence length / stride sensitivity
3. leakage-feature ablation
4. regional heterogeneity
5. uncertainty calibration
6. residual diagnostics
7. synthetic-vs-real audit
8. simple honest baselines

## Important note

Current scripts are **self-contained placeholders** using simulated data so they run immediately.
You should later replace the simulated sections with:
- real held-out predictions,
- real split-level metrics,
- real regional group outputs,
- real synthetic-validation outputs.

Each script contains comments showing where to substitute real pipeline data.

## Output location

All scripts write outputs to:

```text
dataset_paper_12/review_outputs/
```

## How to run

From the repository root:

```bash
python dataset_paper_12/reviewer_experiments/run_all_reviewer_analyses.py
```

Or run one script individually, e.g.:

```bash
python dataset_paper_12/reviewer_experiments/review_q1_robustness_multisplit.py
```

## Expected outputs

- `robustness_results.csv`
- `robustness_summary.csv`
- `robustness_boxplot.png`

- `sequence_sensitivity_results.csv`
- `sequence_sensitivity_heatmap.png`

- `leakage_ablation_results.csv`
- `leakage_ablation_summary.csv`
- `leakage_ablation_plot.png`

- `regional_performance.csv`
- `regional_r2_barplot.png`

- `uncertainty_calibration.csv`
- `uncertainty_calibration_plot.png`

- `error_analysis.csv`
- `error_vs_target.png`

- `synthetic_audit.csv`
- `synthetic_vs_real_distribution.png`

- `simple_baselines.csv`
- `simple_baselines_comparison.png`

## Suggested manuscript integration

Later, when real outputs are generated:
- Use robustness CSV + boxplot in a new robustness subsection.
- Use sequence sensitivity heatmap in a new T/stride subsection.
- Use leakage ablation table/plot to quantify performance inflation.
- Use regional metrics figure to discuss spatial heterogeneity.
- Use uncertainty calibration figure to qualify deployment reliability.
- Use synthetic audit figure to justify the “calibrated synthetic” framing.
- Use simple baselines table to show honest comparator strength.

## Recommended next workflow

1. Create/copy these files.
2. Run the master script.
3. Verify that `dataset_paper_12/review_outputs/` contains all CSV and PNG outputs.
4. Commit and push the outputs.
5. Return to Copilot/ChatGPT with the generated CSV results and I will rewrite the paper sections accordingly.