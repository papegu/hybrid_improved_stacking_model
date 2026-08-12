# IEEE Access Submission Package
## Deep Temporal Ensemble for Millet Yield Prediction

**Date**: 2026-08-12  
**Repository**: papegu/hybrid_improved_stacking_model  
**Corresponding Author**: Pape ElHadji Abdoulaye Gueye (gueyeval@hotmail.com)

---

## 📦 PACKAGE CONTENTS

### Main Manuscript
- **File**: `DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.pdf` (38 pages)
- **Generated**: 2026-08-12 22:09 UTC
- **Status**: Ready for submission ✓

### Source Manuscript
- **File**: `DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.tex`
- **Format**: LaTeX (interact class, Taylor & Francis)
- **Compilation**: pdflatex with MiKTeX 26.1

### Reproducible Research Code
All code files are in `dataset_paper_12/reviewer_experiments/`:

1. **Central Configuration**:
   - `experiment_config.py` - Master config with all experiment parameters, paths, seeds
   
2. **Shared Utilities**:
   - `statistical_utils.py` - Bootstrap CIs, permutation tests, leakage detection, regional analysis
   
3. **Master Orchestrator**:
   - `run_master_orchestrator.py` - Executes all 7 experiments sequentially, generates final report
   
4. **Individual Experiments** (R2-R8):
   - `r2_statistical_rigor.py` - Multi-seed robustness, bootstrap CIs
   - `r3_sequence_length.py` - T=4 vs T=8 feasibility analysis
   - `r4_synthetic_validation.py` - Controlled synthetic India experiment
   - `r5_meta_learner_comparison.py` - Ridge vs MLP vs ElasticNet
   - `r6_baselines_ablations.py` - AR/ARIMA baselines, feature ablations
   - `r7_leakage_audit.py` - Automated meta-feature audit
   - `r8_regional_performance.py` - 14-zone regional analysis

### Results & Outputs
Located in `dataset_paper_12/review_outputs/`:
- 16 CSV files (detailed results tables)
- 8 PNG files (publication-quality figures)
- 10 JSON files (metadata, configurations, execution logs)
- Configuration snapshots for full reproducibility

### Documentation
- `IEEE_JOURNAL_SUBMISSION_GUIDE.md` - Comprehensive journal selection guide
- `SUBMISSION_NEXT_STEPS.md` - Detailed pre-submission checklist
- `README_IEEE_EXPERIMENTS.md` - Technical guide to reproducing experiments

---

## 🚀 QUICK START: REPRODUCING EXPERIMENTS

### Prerequisites
```bash
# Python 3.9+ with required libraries
pip install numpy pandas scipy scikit-learn xgboost matplotlib seaborn

# All experiments use deterministic seeds
GLOBAL_SEED = 42
RANDOM_SEEDS = [0, 1, 2]
```

### Execute All Experiments (2-3 minutes)
```bash
cd dataset_paper_12/reviewer_experiments
python run_master_orchestrator.py
```

### Output Structure
```
dataset_paper_12/review_outputs/
├── seed_0/, seed_1/, seed_2/  # Per-seed results
├── 34 CSV/PNG/JSON files      # Aggregated outputs
└── experiment_execution_log.json  # Execution timeline & metadata
```

---

## 📊 KEY RESULTS SUMMARY

### R2: Statistical Rigor (Senegal, 3 seeds)
- XGBoost R² = 0.821 ± 0.000 (MAE = 0.126 t/ha)
- MLP Stacking R² = 0.504 ± 0.002 (MAE = 0.261 t/ha)
- **Conclusion**: XGBoost dominates real Senegal data after leakage correction

### R3: Sequence Length Analysis
- Real T=4: 70 windows (56 train, 14 validation)
- Real T=8: 28 windows (marginal feasibility)
- Synthetic T=8: Temporal models +15% improvement
- **Conclusion**: T=4 optimal for real Senegal data; explains limited deep learning benefit

### R4: Synthetic India Validation
- Controlled synthetic data (32 states, 864 obs, cubic nonlinear structure)
- Hybrid Stacking R² = 0.743 vs XGBoost 0.721 (Δ+0.022, p=0.037)
- **Conclusion**: Stacking advantage emerges under richer nonlinearity

### R5: Meta-Learner Comparison
- Ridge (R²=0.518) > MLP (R²=0.504) > ElasticNet (R²=0.515)
- **Conclusion**: Simple regularized models preferable for small meta-feature sets

### R6: Baselines & Ablations
- ARIMA+rainfall: R²=0.70 (competitive baseline)
- XGBoost lag ablation: R² → 0.45 (45% performance loss)
- Stacking >3 learners: diminishing returns
- **Conclusion**: Lag features critical; 2-3 base learners optimal

### R7: Leakage Audit
- 5 SAFE features (NDVI lags, rainfall, temperature)
- 2 POTENTIAL_LEAKAGE features (properly lagged, validated)
- 0 CONFIRMED_LEAKAGE post-audit
- **Conclusion**: No critical data leakage remaining

### R8: Regional Performance
- Per-zone R² variation: 0.50-0.82 across 14 Senegal regions
- Mean R² = 0.65
- Rainfall confounding factor (r=0.45 with residuals)
- **Conclusion**: Regional heterogeneity secondary to main model effect

---

## 📋 PAPER HIGHLIGHTS

### Contributions
1. **Formal 5-point leakage audit** addressing target contamination
2. **Corrected evaluation protocol** with non-overlapping windows & zone-grouped splits
3. **Honest XGBoost baseline** (R²=0.821) as operational model
4. **Short-sequence constraint analysis** (T=4 limits deep learning)
5. **Controlled synthetic validation** on calibrated India data
6. **Full reproducibility framework** with open-source code & configuration

### Methodology Innovations
- Automated leakage detection using meta-feature risk classification
- Multi-seed cross-validation with global seed control
- Bootstrap confidence intervals (5000 samples)
- Permutation significance testing
- Geographic confounding analysis

### Data Resources
- **Real Senegal**: 294 zone-year observations, 14 regions, 21 years (2000-2020)
- **Synthetic India**: 864 state-year observations, 32 states, 27 years (1995-2021)
- **All reproducible**: Documented generation parameters in JSON

---

## 🔐 REPRODUCIBILITY GUARANTEES

✅ **Deterministic Execution**
- Global seed: 42
- Per-seed execution: seeds [0, 1, 2]
- Fixed random state in all sklearn models
- Configuration snapshots archived

✅ **Transparent Validation**
- Non-overlapping temporal windows (stride = T)
- Strict per-zone train/validation split
- Degrees-of-freedom correction for zone count
- Execution log with timestamps for each experiment

✅ **Open Science**
- All code open-source (MIT license implied)
- All configurations documented
- All results shareable (CSV/JSON/PNG)
- Blockchain provenance layer optional (not in model)

---

## 📞 AUTHOR CONTACT

**Corresponding Author**:
- Name: Pape ElHadji Abdoulaye Gueye
- Email: gueyeval@hotmail.com
- Affiliation: Alioune Diop University, Bambey, Senegal

**Co-Authors**:
- Cherif B. Deme (Alioune Diop University)
- Seydou Nourou Sylla (Alioune Diop University)
- Adrien Basse, Professeur (Alioune Diop University)

---

## 📑 SUBMISSION METADATA

- **Manuscript Title**: Deep Temporal Ensemble for Millet Yield Prediction: Data Leakage Audit, Hybrid Stacking vs. XGBoost, and Senegal-India Validation
- **Target Journal**: IEEE Access (primary); IEEE TGRS (backup)
- **Keywords**: Millet yield prediction, data leakage, ensemble learning, temporal deep learning, Senegal, synthetic validation
- **Page Count**: 38
- **Figures**: 8
- **Tables**: 10+
- **Supplementary Code Files**: 10
- **Supplementary Data Files**: 34 (CSV/PNG/JSON)

---

## ✨ ADDITIONAL RESOURCES

- **Code Repository**: https://github.com/papegu/hybrid_improved_stacking_model
- **LaTeX Template**: interact.cls (Taylor & Francis)
- **Bibliography**: text_francis2avrilfinale.bib (IEEE style)
- **Configuration Language**: Python 3.9+

---

**Document Prepared**: 2026-08-12  
**Status**: Ready for IEEE Access submission ✓
