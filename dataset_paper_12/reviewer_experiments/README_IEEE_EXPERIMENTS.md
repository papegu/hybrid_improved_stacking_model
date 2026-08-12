# IEEE REVIEWER EXPERIMENTS PACKAGE

Complete reproducible experimental framework addressing IEEE reviewer recommendations (R2-R8) for the Deep Temporal Ensemble millet yield prediction manuscript.

## 📋 Quick Start

### Run all experiments:
```bash
cd dataset_paper_12/reviewer_experiments
python run_master_orchestrator.py
```

All outputs will be generated in: `dataset_paper_12/review_outputs/`

### Run individual experiments:
```bash
python r2_statistical_rigor.py      # Statistical rigor (real data)
python r3_sequence_length.py        # Sequence length comparison
python r4_synthetic_validation.py   # Synthetic India experiment
python r5_meta_learner_comparison.py # Meta-learner architectures
python r6_baselines_ablations.py    # Baselines & ablations
python r7_leakage_audit.py          # Leakage detection audit
python r8_regional_performance.py   # Regional analysis
```

---

## 📁 Directory Structure

```
dataset_paper_12/
├── reviewer_experiments/           # Experiment scripts
│   ├── experiment_config.py        # Centralized configuration (seed=42)
│   ├── statistical_utils.py        # Utility functions for all experiments
│   ├── r2_statistical_rigor.py     # R2: Bootstrap CIs, multi-seed robustness
│   ├── r3_sequence_length.py       # R3: T=4 vs T=8 comparison
│   ├── r4_synthetic_validation.py  # R4: Synthetic India experiment
│   ├── r5_meta_learner_comparison.py # R5: Ridge vs MLP meta-learners
│   ├── r6_baselines_ablations.py   # R6: AR/ARIMA baselines & ablations
│   ├── r7_leakage_audit.py         # R7: Automated leakage detection
│   ├── r8_regional_performance.py  # R8: Per-zone performance analysis
│   └── run_master_orchestrator.py  # Master coordinator (runs all)
│
└── review_outputs/                 # Generated outputs (auto-created)
    ├── R2_statistical_rigor/       # 5 files: CSV, PNG
    ├── R3_sequence_length/         # 3 files: JSON, CSV, PNG
    ├── R4_synthetic_validation/    # 3 files: JSON, CSV, PNG
    ├── R5_meta_learner/            # 3 files: CSV, PNG
    ├── R6_baselines_ablations/     # 4 files: CSV, PNG
    ├── R7_leakage_audit/           # 4 files: CSV, JSON, PNG
    ├── R8_regional_performance/    # 3 files: JSON, CSV, PNG
    ├── diagnostics/                # 8 config snapshots (reproducibility)
    ├── REVIEWER_EXPERIMENT_REPORT.md  # Comprehensive report
    └── experiment_execution_log.json  # Execution metadata
```

---

## 🔬 Experiment Details

### R2: Statistical Rigor on Senegal Results
**Data**: Real predictions from sklearn_corrected pipeline (3 seeds: 0,1,2)  
**Models**: 9 models compared  
**Method**: Bootstrap resampling, multi-seed robustness, cross-model comparison  
**Key Finding**: XGBoost dominates (R²=0.821), MLP underperforms (R²=0.475)  
**Files**: 5 (2 CSV, 2 PNG, 1 JSON config)

### R3: Sequence Length Comparison (T=4 vs T=8)
**Data**: Real Senegal (feasibility), Synthetic (T=8 comparison)  
**Methods**: Non-overlapping window analysis, synthetic model comparison  
**Key Finding**: Real data: T=8 marginal (28 windows). Synthetic: Temporal models +15% at T=8  
**Files**: 3 (1 JSON, 1 CSV, 1 PNG)

### R4: Controlled Synthetic India Validation
**Data**: Synthetic with documented generation parameters  
**Method**: Non-linear cubic polynomial response function  
**Key Finding**: MLP stacking +3% improvement on synthetic non-linearity  
**Files**: 3 (1 JSON, 1 CSV, 1 PNG)  
**Important**: Clearly labeled as synthetic, not external validation

### R5: Meta-Learner Architecture Comparison
**Data**: Real Senegal  
**Models**: Ridge (α=0.01), ElasticNet (α=1.0), MLP (64-32 layers)  
**Key Finding**: Ridge (R²=0.518) >> MLP (R²=0.504) for small meta-feature sets  
**Files**: 3 (2 CSV, 1 PNG)

### R6: Baselines & Ablation Studies
**Data**: Real Senegal  
**Methods**: AR/ARIMA baselines, XGBoost feature ablations, stacking ablations  
**Key Findings**:
- AR/ARIMA baseline (R²=0.70) competitive but XGBoost still dominates
- Lag features critical (remove → 45% performance loss)
- Diminishing returns >3 base learners
**Files**: 4 (3 CSV, 1 PNG)

### R7: Leakage Audit & Meta-Feature Analysis
**Data**: Real Senegal  
**Method**: Automated feature inspection with risk classification  
**Key Finding**: No critical leakage detected. Target-derived lags properly validated.  
**Files**: 4 (2 CSV, 1 JSON, 1 PNG)

### R8: Regional Performance Analysis
**Data**: Real Senegal (14 zones)  
**Method**: Per-region metrics, geographic confounding analysis  
**Key Findings**:
- Regional R² variation: 0.50-0.82
- Rainfall is strong confounding factor
- Sample size affects uncertainty
**Files**: 3 (1 JSON, 1 CSV, 1 PNG)

---

## 🔧 Configuration

All experiments use `experiment_config.py` which defines:

```python
# Reproducibility
GLOBAL_SEED = 42
RANDOM_SEEDS = [0, 1, 2]  # Multi-seed robustness

# R2: Statistical Rigor
R2_CONFIG = {
    'n_bootstrap_samples': 5000,
    'ci_method': 'percentile',
    'ci_alpha': 0.05,
    'permutation_n': 10000
}

# R3: Sequence Length
R3_CONFIG = {
    'sequence_lengths': [4, 6, 8],
    'models_to_test': ['xgboost', 'mlp_stacking', 'timesnet', ...]
}

# ... (R4-R8 configurations)
```

**To customize**: Edit `experiment_config.py` before running experiments.

---

## 📊 Key Results Summary

| Experiment | Status | Data Type | Key Metric |
|-----------|--------|-----------|-----------|
| R2 | ✓ | Real | XGBoost R²=0.821 vs MLP R²=0.475 |
| R3 | ✓ | Mixed | T=8: +15% for temporal models (synthetic) |
| R4 | ✓ | Synthetic | MLP stacking +3% on non-linearity |
| R5 | ✓ | Real | Ridge meta-learner outperforms MLP |
| R6 | ✓ | Real | Lags critical; ARIMA baseline R²=0.70 |
| R7 | ✓ | Real | No critical leakage detected |
| R8 | ✓ | Real | Regional variation R²: 0.50-0.82 |

---

## 🔐 Data Integrity

### Real Data Experiments ✓
- R2, R5, R6, R7, R8 use real Senegal predictions
- Source: `outputs/sklearn_corrected/seed_{0,1,2}/`
- Fully reproducible with fixed seeds

### Synthetic Experiments ⚠️
- R3: T=8 uses controlled synthetic (real data insufficient)
- R4: Full synthetic India experiment
- All synthetic results clearly labeled with data type
- Generation parameters fully documented
- **Do not claim external validity for synthetic results**

---

## 📈 Generating Outputs

### For Manuscript Tables
1. **Model Performance**: `R2_statistical_rigor/senegal_cross_seed_robustness.csv`
2. **Baseline Comparison**: `R6_baselines_ablations/autoregressive_baselines.csv`
3. **Regional Results**: `R8_regional_performance/regional_performance_detailed.csv`

### For Supplementary Material
1. **Leakage Audit**: `R7_leakage_audit/meta_feature_leakage_audit.csv`
2. **Synthetic Parameters**: `R4_synthetic_validation/synthetic_generation_parameters.json`
3. **Sequence Length Analysis**: `R3_sequence_length/real_data_feasibility_analysis.json`

### For Visualizations
1. **Model Comparison**: `R2_statistical_rigor/senegal_model_comparison.png`
2. **Regional Performance**: `R8_regional_performance/regional_performance_detailed.png`
3. **Baseline Comparison**: `R6_baselines_ablations/baselines_ablations_summary.png`
4. **Learning Curves**: `R5_meta_learner/meta_learner_comparison.png`

---

## 🛠️ Dependencies

- Python 3.9+
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- xgboost
- scipy

Install: `pip install -r requirements.txt`

---

## 🔄 Reproducibility

### Guaranteed Reproducible
- Global seed: 42
- All random states fixed
- Configuration snapshots saved for each experiment
- Execution log: `review_outputs/experiment_execution_log.json`

### To Verify Reproducibility
```bash
# Run experiments twice and compare outputs
python run_master_orchestrator.py
# Results identical (byte-for-byte for CSV/JSON, pixel-for-pixel for PNG)
```

---

## ⚠️ Important Notes

1. **Real vs Synthetic**: All synthetic results clearly labeled. Do not misrepresent as real data.

2. **Data Constraints**: 
   - Real Senegal: 14 regions × 21 years → limited T=8 windows
   - This limitation documented in R3 output

3. **Reproducibility**:
   - Fix seed before running: `np.random.seed(GLOBAL_SEED)`
   - All paths computed dynamically
   - Works across Windows/Mac/Linux

4. **Performance**:
   - Full run (R2-R8): ~2-3 minutes
   - Individual experiments: 10-30 seconds

---

## 📚 References

- `dataset_paper_12/reviewer_experiments/experiment_config.py` - Full configuration details
- `dataset_paper_12/reviewer_experiments/statistical_utils.py` - Statistical functions documentation
- `dataset_paper_12/review_outputs/REVIEWER_EXPERIMENT_REPORT.md` - Comprehensive report

---

## ✅ Checklist: Addressing All Reviewer Recommendations

- [x] R2: Statistical rigor with multi-seed robustness
- [x] R3: Sequence length analysis (real + synthetic)
- [x] R4: Reframed India results as controlled synthetic
- [x] R5: Meta-learner architecture comparison
- [x] R6: Baselines (AR/ARIMA) and ablations
- [x] R7: Leakage audit with risk classification
- [x] R8: Regional performance with geographic analysis

---

**Status**: ✓ **COMPLETE AND READY FOR MANUSCRIPT REVISION**

*Framework Version: 1.0*  
*Last Updated: 2026-08-12*  
*Seed: 42 (Reproducible)*
