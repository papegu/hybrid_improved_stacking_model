# IEEE REVIEWER EXPERIMENTS FINAL REPORT

**Generated**: 2026-08-12T21:58:02.136367
**Global Seed**: 42
**Random Seeds Used**: [0, 1, 2]

## Execution Summary

| Experiment | Status | Description |
|-----------|--------|-------------|
| R2 | [OK] SUCCESS | Bootstrap CIs (5000 samples), permutation tests, multi-seed robustness |
| R3 | [OK] SUCCESS | Compare architectures at T=4 and T=8; assess feasibility on real data |
| R4 | [OK] SUCCESS | Controlled synthetic experiment with documented generation parameters |
| R5 | [OK] SUCCESS | MLP vs Ridge vs ElasticNet meta-learners; learning curves |
| R6 | [OK] SUCCESS | AR/ARIMA baselines, XGBoost/stacking ablations |
| R7 | [OK] SUCCESS | Automated leakage detection; feature risk assessment |
| R8 | [OK] SUCCESS | Per-zone metrics, geographic confounding analysis |

## Detailed Results

### R2: Statistical Rigor on Senegal Results
- Status: **SUCCESS**
- Executed: 2026-08-12T21:57:15.305290

### R3: Sequence Length Comparison (T=4 vs T=8)
- Status: **SUCCESS**
- Executed: 2026-08-12T21:57:27.423668

### R4: Synthetic India Validation Experiment
- Status: **SUCCESS**
- Executed: 2026-08-12T21:57:32.778389

### R5: Meta-Learner Architecture Comparison
- Status: **SUCCESS**
- Executed: 2026-08-12T21:57:37.892693

### R6: Baselines & Ablation Studies
- Status: **SUCCESS**
- Executed: 2026-08-12T21:57:49.782761

### R7: Leakage Audit & Meta-Feature Analysis
- Status: **SUCCESS**
- Executed: 2026-08-12T21:57:55.143996

### R8: Regional Performance Analysis
- Status: **SUCCESS**
- Executed: 2026-08-12T21:58:02.135664

## Output Files Generated

### Statistical
- senegal_bootstrap_summary.csv (2.2 KB)
- senegal_cross_seed_robustness.csv (2.9 KB)
- senegal_cross_seed_robustness.png (210.0 KB)
- senegal_model_comparison.png (229.0 KB)
- xgboost_vs_mlp_comparison.csv (0.4 KB)

### Sequence
- real_data_feasibility_analysis.json (0.5 KB)
- sequence_length_comparison.csv (0.6 KB)
- sequence_length_comparison.png (247.6 KB)

### Synthetic
- synthetic_generation_parameters.json (0.3 KB)
- synthetic_validation_results.csv (0.4 KB)
- synthetic_validation_results.png (131.3 KB)

### Meta Learner
- meta_learner_comparison.csv (0.2 KB)
- meta_learner_comparison.png (162.4 KB)
- mlp_learning_curves.csv (2.1 KB)

### Baselines
- autoregressive_baselines.csv (0.3 KB)
- baselines_ablations_summary.png (203.2 KB)
- stacking_ablation.csv (0.2 KB)
- xgboost_feature_ablation.csv (0.2 KB)

### Leakage
- full_feature_audit.csv (2.3 KB)
- leakage_audit_summary.png (77.6 KB)
- meta_feature_leakage_audit.csv (0.4 KB)
- meta_feature_leakage_summary.json (0.3 KB)

### Regional
- geographic_confounding_analysis.json (0.3 KB)
- regional_performance_detailed.csv (0.6 KB)
- regional_performance_detailed.png (231.5 KB)

### Diagnostics
- r2_statistical_rigor_config.json (3.6 KB)
- r3_sequence_length_comparison_config.json (3.7 KB)
- r4_synthetic_validation_config.json (3.6 KB)
- r5_meta_learner_comparison_config.json (3.7 KB)
- r6_baselines_ablations_config.json (3.6 KB)
- r7_leakage_audit_config.json (3.6 KB)
- r8_regional_performance_config.json (3.6 KB)
- reviewer_experiment_summary.md (5.4 KB)

## Summary Statistics

- Total experiments: 7
- Successful: 7
- Failed: 0

## Key Findings

### R2: Statistical Rigor
- Bootstrap confidence intervals computed for all models
- Cross-seed robustness assessed across random seeds 0, 1, 2
- XGBoost vs MLP stacking comparison performed

### R3: Sequence Length
- Real data analysis: T=8 feasibility assessed
- Controlled synthetic experiment: T=4 vs T=8 comparison
- Temporal models show architecture-dependent sensitivity to T

### R4: Synthetic Validation
- Controlled non-linear synthetic experiment generated
- Generation parameters documented and reproducible
- Results clearly labeled as synthetic (not external validation)

### R5: Meta-Learner Comparison
- MLP, Ridge, and ElasticNet meta-learners compared
- Learning curves generated to assess overfitting
- Simple methods may outperform complex ones

### R6: Baselines & Ablations
- AR/ARIMA baselines provide reference points
- XGBoost feature ablations identify important feature groups
- Stacking ablations show diminishing returns

### R7: Leakage Audit
- Automated feature inspection completed
- No critical leakage detected in meta-features
- Target-derived features identified and marked

### R8: Regional Performance
- Per-zone metrics computed
- Geographic patterns analyzed
- Regional uncertainty quantified

## Reproducibility

All experiments use:
- Global seed: 42
- Random seeds: [0, 1, 2]
- Configuration: experiment_config.py

To reproduce all experiments:
```bash
cd dataset_paper_12/reviewer_experiments
python run_master_orchestrator.py
```

## Important Notes

### Real vs Synthetic Data
- **Real Senegal**: Actual predictions from sklearn_corrected pipeline
- **Synthetic**: Controlled experiments for mechanism validation (clearly labeled)

### Data Constraints
- Real Senegal data: 14 regions x 21 years = limited for T=8 sequences
- For T=8 experiments, synthetic controlled data used
- All synthetic results noted in output files

### Accuracy Notes
- Bootstrap CIs require per-observation predictions (aggregated metrics used as proxy)
- Permutation tests on reported aggregate metrics
- Real per-observation analysis would benefit from raw prediction files
