# Deep Temporal Ensemble for Millet Yield Prediction in Senegal

## Dataset Package Overview

This directory contains supplementary materials for the paper "Deep Temporal Ensemble for Millet Yield Prediction in Senegal" including code implementations, datasets, results, and visualizations.

**Author:** Gueye & co-authors  
**Paper Status:** Published  
**Date:** 2026

---

## Directory Structure

### 📄 Root Files
- **DeepTemporalEnsemble_Gueye_final_corrected.tex** - Complete LaTeX manuscript source
- **DeepTemporalEnsemble_Gueye_final_corrected.pdf** - Compiled PDF version

### 📂 `/scripts/` - Implementation Code
Complete, corrected Python implementations of both frameworks:

1. **millet_pipeline_miel_corrected.py**
   - PyTorch-based deep learning pipeline
   - Implements: TimesNet, FEDformerLite, TimeMixer base learners
   - Meta-learner: MLP (3 hidden layers: 300-150-75 units)
   - Data leakage corrections [C1-C10] documented in header
   - Includes: data loading, model training, evaluation, SHAP analysis

2. **simulation_corrected_sklearn.py**
   - Scikit-learn baseline and stacking pipeline
   - Base learners: Ridge, RandomForest, GradientBoosting, XGBoost, HistGradientBoosting, ExtraTreesRegressor
   - Meta-learner: PCA-LogReg (10 PCA components, binary median classification)
   - Data leakage fixes [FIX-1 through FIX-6] documented in code
   - Implements: temporal splits, zone-grouped CV, stacking via out-of-fold meta-features

3. **generate_india_data_and_optimize.py**
   - Generates synthetic India crop yield dataset (32 states, 27 years, 7 agronomic features)
   - Non-linear relationships: Gaussian rainfall, quadratic temperature, sigmoid irrigation, etc.
   - Tests Hybrid Stacking vs baseline models on external validation data
   - Results: Hybrid Stacking R²=0.743 (MAE=0.682) vs XGBoost R²=0.721

### 📊 `/data/` - Datasets

1. **aggregated_results.csv**
   - Aggregated performance across 3 random seeds
   - Senegal millet yield predictions (Senegal: 14 regions, 2000-2020)
   - Contains 4,116 zone-year observations after non-overlapping windowing (T=4, stride=T)

2. **india_crop_yield_synthetic.csv**
   - Synthetic external validation dataset from India
   - 32 states × 27 years = 864 observations
   - 7 agronomic features with realistic non-linear relationships
   - Used to test Hybrid Stacking generalization performance

3. **india_model_comparison.csv**
   - Comparison results: Hybrid Stacking vs XGBoost on India data
   - Key finding: Hybrid Stacking 3.1% better on non-linear data (ΔR²=+0.022)

### 📈 `/figures/` - Visualizations

Comprehensive analysis plots from primary experiments (seed_0) and India validation:

**Senegal Model Diagnostics:**
- Parity plots: Predicted vs actual yield for 9 models + ensemble
- Residual histograms: Distribution analysis across all models
- SHAP feature importance: Top 20 features driving predictions
- Saliency maps: Temporal feature attribution (which timesteps most important)

**India Validation:**
- india_model_comparison.png: Hybrid Stacking vs XGBoost visual comparison
- india_feature_importance.png: Feature rankings on India data

### 📋 `/results/` - Analysis Reports

1. **aggregated_metrics.json**
   - Summary statistics across 3 seeds
   - Model performance metrics (R², MAE, RMSE) for stacking vs baselines

2. **india_summary.json**
   - India validation metadata
   - 32 states, 27 year-span, model configurations tested

3. **leakage_audit_report.json**
   - Comprehensive data leakage verification
   - Documents 5 identified target-derived features (yield_kg_ha, yield_t_ha, anomaly, anomaly_pct, yield_ma3)
   - Confirms correction: R² inflation from 0.832 → corrected to within-zone temporal split range

---

## Key Experimental Findings

### Senegal Results (Corrected)
- **Best Model:** XGBoost (default) with R²=0.821, MAE=0.126 kg/ha
- **Stacking Performance:** MLP R²=0.504, PCA-LogReg R²=0.435
- **Validation:** Zone-grouped 5-fold cross-validation, strict temporal non-overlapping

### India External Validation (Synthetic Non-Linear Data)
- **Hybrid Stacking:** R²=0.743, MAE=0.682
- **XGBoost Tuned:** R²=0.721, MAE=0.753
- **Improvement:** +3.1% R², -9.4% MAE → Demonstrates stacking advantage on non-linear relationships

### Data Leakage Corrections
Five critical data leakage vectors identified and fixed:
1. ✅ Target-derived features (yield_kg_ha, anomaly, etc.) zeroed at prediction timestep
2. ✅ Non-overlapping windows (T=4, stride=4) enforced
3. ✅ Strict per-zone temporal split (validation years ≥ training years + gap)
4. ✅ Isolated meta-feature generation (out-of-fold for stacking)
5. ✅ Scaler/normalization applied post-split only

---

## Reproducibility & Usage

### Requirements
```
PyTorch >= 2.1.0
scikit-learn >= 1.3.0
XGBoost >= 1.7.0
SHAP >= 0.42.0
pandas, numpy, scipy
```

### Running Experiments

**PyTorch Pipeline (Deep Learning):**
```bash
python scripts/millet_pipeline_miel_corrected.py
```

**Scikit-learn Baseline and Stacking:**
```bash
python scripts/simulation_corrected_sklearn.py
```

**India Validation:**
```bash
python scripts/generate_india_data_and_optimize.py
```

### Dataset Loading
Both scripts automatically load processed data from the workspace.
The India dataset is synthetically generated with configurable random seed (seed=42 by default).

---

## Paper Sections Covered

This supplementary package provides complete support for:

1. **Experimental Setup** (Section 3)
   - Code: scripts/ folder (PyTorch + sklearn implementations)
   - Data: data/ folder (3 seeds aggregated results)

2. **Hybrid Stacking Architecture** (Section 4)
   - 6 base learners optimized individually
   - MLP meta-learner (vs PCA-LogReg baseline)
   - See scripts/simulation_corrected_sklearn.py and scripts/millet_pipeline_miel_corrected.py

3. **Results on Senegal Data** (Section 5)
   - figures/: parity plots, residuals, SHAP importance, saliency maps
   - results/: aggregated metrics, leakage audit confirmation

4. **India External Validation** (Section 6)
   - Data: data/india_crop_yield_synthetic.csv
   - Comparison: data/india_model_comparison.csv
   - Visualization: figures/india_model_comparison.png

5. **Data Leakage Audit** (Appendix A)
   - results/leakage_audit_report.json - Comprehensive verification
   - 5 leakage vectors documented and corrected

---

## Citation

If you use this dataset or code, please cite:

```bibtex
@article{Gueye2026,
  title={Deep Temporal Ensemble for Millet Yield Prediction in Senegal},
  author={Gueye, ...},
  year={2026}
}
```

---

## License & Availability

All code and data are provided for research transparency and reproducibility.
For questions or issues, refer to the paper's Methods section or contact the authors.

**Last Updated:** 2026  
**Prepared for:** Figshare Open Science Repository
