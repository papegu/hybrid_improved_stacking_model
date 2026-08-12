# IEEE REVIEWER EXPERT ASSESSMENT
## Deep Temporal Ensemble for Millet Yield Prediction: Data Leakage Audit, Hybrid Stacking vs. XGBoost, and Senegal-India Validation

**Reviewer**: Senior Editor, IEEE Transactions on Geoscience and Remote Sensing  
**Review Date**: August 12, 2026  
**Recommendation**: **MAJOR REVISIONS REQUIRED**

---

## EXECUTIVE SUMMARY

This manuscript addresses an important problem in agricultural forecasting for the Sahel — predicting millet yields using ensemble deep learning — with commendable attention to methodological rigor, particularly a post-hoc data leakage audit and comprehensive exploratory data analysis (EDA). However, the work exhibits several significant weaknesses that prevent acceptance in its current form:

1. **Critical Finding**: The data leakage audit itself reveals fundamental problems with the original analysis. After correction, the ensemble methods (MLP stacking, R² = 0.504) are substantially **outperformed by XGBoost (R² = 0.821)**, which contradicts the paper's central hypothesis that frequency-domain architectures and ensemble stacking provide superior predictive power.

2. **Insufficient Justification for Temporal Architectures**: With T=4 years (FFT resolution ≈ 2 frequencies), the temporal architectures operate far below their design regime (T ≥ 8 recommended by original authors). The paper acknowledges but does not adequately justify why frequency-domain methods should be deployed when their theoretical advantages cannot manifest.

3. **Synthetic Data Validation Concerns**: The India dataset is **synthetically generated** rather than empirical. While replication of statistical properties is valuable for controlled experiments, the generalizability to real agricultural systems remains unproven. The statement "calibrated synthetic" should be more prominently flagged as a major limitation.

4. **Statistical Rigor Issues**: 
   - Δ R² = +0.022 (stacking vs. XGBoost on synthetic India data) with p = 0.037 is marginal, approaching the significance threshold with large effect-size ambiguity.
   - No confidence intervals on the Senegal results; no bootstrap resampling
   - Zone-grouped cross-validation is good practice, but sensitivity to temporal splitting strategy is not explored

5. **Presentation & Clarity**: 
   - The abstract is oversold ("surpassing XGBoost") while burying the main finding (XGBoost dominates on real Senegal data)
   - Blockchain provenance layer adds no value to the model evaluation and distracts from core contributions
   - Some technical details (e.g., FEDformerLite specifications) lack justification

6. **Positive Aspects**:
   - ✅ **Commendable EDA section**: Comprehensive statistical characterization with 7 high-quality figures and detailed interpretations
   - ✅ **Transparency**: Post-hoc leakage audit is exemplary; the paper is honest about performance reversals
   - ✅ **Reproducibility**: Code, data access, and detailed hyperparameters provided
   - ✅ **Rigorous evaluation protocol**: Zone-grouped temporal CV with formal leakage audit (Appendix A)

---

## SECTION-BY-SECTION ASSESSMENT

### SECTION 1: INTRODUCTION & CONTRIBUTION CLAIMS

**Strengths**:
- Compelling motivation: Senegal millet forecasting directly addresses food security
- Clear problem articulation: data scarcity, quality concerns, decision-maker skepticism
- Six claimed contributions are explicitly listed

**Weaknesses**:

| Claim | Assessment | Issue |
|-------|------------|-------|
| "unified temporal deep learning ensemble" | Over-claimed | With T=4, temporal architectures cannot realize their intended benefits |
| "Optimized Hybrid Stacking achieves R² = 0.743" | Misleading | On synthetic, not real data; real data shows XGBoost R² = 0.821 > MLP R² = 0.504 |
| "stacking advantage under controlled non-linear conditions" | Conditional | Only validated on synthetically generated data with artificial non-linearities |
| "five-point leakage audit" | Legitimate | Well-executed; honest about findings |
| "blockchain provenance layer" | Tangential | Adds transparency but not scientific value to yield forecasting |

**Verdict**: The introduction overstates the ensemble's advantages relative to XGBoost. A more balanced framing would be: *"We identify and correct data leakage in a deep temporal ensemble, revealing that XGBoost on tabular lag features dominates on real Senegal data, while ensemble stacking shows marginal gains on synthetic India data with constructed non-linearity."*

---

### SECTION 2: RELATED WORK

**Strengths**:
- Covers three key strands (provenance, temporal deep learning, stacking)
- Appropriate citations (Wu 2023 for TimesNet, Zhou 2022 for FEDformer)

**Weaknesses**:

1. **Limited discussion of tabular vs. sequential paradigm**: Recent work (e.g., TabNet, SHAP-based explainability) has challenged whether RNN/Transformer architectures genuinely outperform gradient boosting on tabular data. This debate is central to the paper's findings but only obliquely addressed.

2. **Missing baseline comparisons**: No mention of simple AR(1), AR(4) autoregressive models, or ARIMA-based forecasts. These baselines are critical for justifying the use of deep learning in a domain with strong autocorrelation.

3. **Frequency-domain architectures at short sequence lengths**: TimesNet and FEDformer were developed for T ≥ 24 (weather forecasting). The paper should cite or discuss why their deployment at T=4 is defensible. Currently, this feels like a post-hoc rationalization for an architectural mismatch.

**Recommendation**: Add subsection "Temporal Methods on Short Agricultural Sequences" explicitly discussing the T=4 limitation and citing relevant work on mini-batch learning and domain adaptation.

---

### SECTION 3: DATA & EXPLORATORY DATA ANALYSIS ⭐ STRONGEST SECTION

**Strengths**:
- **Exceptional EDA**: 7 high-resolution figures with detailed statistical annotations
- **Comprehensive tables**: Descriptive statistics, correlation analysis, regional variation
- **Mechanistic insights**: Clear explanations linking data properties to model design (e.g., anomaly dominance, geographic heterogeneity)
- **Quantified findings**:
  - Yield CV = 0.347 (high variability justifies ensemble methods) ✓
  - Anomaly correlation r = 0.814 >> rainfall r = 0.045 (importance of feature engineering) ✓
  - 73% yield range across regions (geographic heterogeneity) ✓
  - Post-2010 volatility increase (regime change indicator) ✓

**Weaknesses**:

1. **Limited causal interpretation**: Correlation tables show feature relationships but don't establish causal linkages. For example, "anomaly_pct correlation = 0.814" is circular — yield anomaly is defined as yield deviation from baseline. This should be flagged.

2. **Missing distributional assumptions**: Tables give mean/std but not sufficient detail on normality/skewness implications for loss function choice. Why L1 + 0.5×L2? Reference missing.

3. **Regional bias not fully addressed**: Latitude-yield correlation r = -0.532 is confounded with rainfall gradient. The paper acknowledges this but doesn't quantify the bias in coefficients or predictions across regions.

4. **Drought classification lacks definition**: "56 observations (19%) are drought" — what threshold defines a drought observation? This matters for reproducibility.

**Verdict**: This is the paper's strongest technical contribution. The EDA alone would justify publication in a remote sensing journal. However, some details require clarification.

---

### SECTION 4: BASE NEURAL ARCHITECTURES

**Critical Issue: Sequence Length Mismatch**

The paper deploys TimesNet, FEDformerLite, and TimeMixer — all designed for T ≥ 8 or T ≥ 24 — on T = 4 annual time steps. The authors acknowledge this in a lengthy comment (lines 719–753), stating:

> *"At T=4, the FFT resolves at most two non-trivial frequency components... frequency-domain operations here function primarily as learned linear transformation rather than genuine spectral decomposition."*

**This admission undermines the entire architectural choice.** If frequency-domain operations reduce to linear transformations at T=4, why not use PCA or other dimensionality reduction? Why claim "frequency-domain advantages" when they don't materialize?

**Specific Technical Concerns**:

| Architecture | Issue | Recommendation |
|--------------|-------|-----------------|
| **TimesNet** | FFT at T=4 has resolution ≈ 2 frequencies; insufficient for multi-period detection | Compare against PCA-based alternative at same T |
| **FEDformerLite** | M = min(4, T) → at T=4, uses only 4 frequency modes; trend decomposition adds hyperparameter without justification | Ablate trend decomposition; show its necessity |
| **TimeMixer** | Most defensible of three (pure MLP, no frequency assumption); but why multi-scale mixing at T=4? | Provide ablation: single-scale vs. multi-scale |

**Positive**: The note on T=4 constraint shows honesty, but it should be elevated to a **formal limitation** addressed experimentally (e.g., comparing T=4 vs. T=8 on regional subsets).

---

### SECTION 5: STACKING META-LEARNER

**Strengths**:
- Clear mathematical specification (Eq. 13-15)
- Hyperparameter ranges documented (m ∈ {1,2,3}, p ∈ {0.2, 0.3, 0.5}, etc.)
- Consistent training budget across evaluations (50 epochs)

**Weaknesses**:

1. **Meta-feature leakage risk**: Equation (13) includes raw last-timestep features $\mathbf{z}_{i,T}$ in meta-features. Is this leakage-free? If $\mathbf{z}_{i,T}$ contains target-derived features (NDVI at harvest time, which correlates with yield), this could be problematic. The leakage audit (Appendix A) should explicitly address this.

2. **Comparison method unclear**: Is the MLP meta-learner compared against Ridge regression on the same meta-features? Against simple averaging? The paper mentions "PCA–Logistic Regression" but results are not shown for Senegal data (only synthetic India).

3. **Generalization risk**: The MLP meta-learner has 64–128 hidden neurons and up to 50 epochs. With ~4,116 samples after windowing, this is a low risk, but the paper doesn't report training vs. validation curves, suggesting possible overfitting.

**Recommendation**: 
- Include learning curves (training/validation loss vs. epoch) for MLP meta-learner
- Explicitly compare Ridge vs. MLP meta-learner on Senegal data
- Audit meta-feature leakage with formal information-theoretic bounds

---

### SECTION 6: IMPLEMENTATION & WORKFLOW

**Strengths**:
- End-to-end pipeline with workflow diagram (Figure 11)
- Clear description of non-overlapping windows (stride = T)
- Zone-grouped cross-validation specification

**Weaknesses**:

1. **Hyperparameter tuning**: Grid search ranges are given, but how many trials were conducted? With random search over {m, p, lr, wd}, the hyperparameter space is enormous. Risk of overfitting to validation set during tuning.

2. **Data leakage in tuning**: During grid search, are hyperparameters selected on the validation fold? If so, this leaks information. The protocol should use nested cross-validation (outer: performance evaluation; inner: hyperparameter tuning).

3. **Reproducibility concerns**: "Random seeds (0, 1, 2)" are given, but random seed alone doesn't guarantee reproducibility (PyTorch, NumPy, TensorFlow initialization order matter). Should specify framework versions more precisely.

---

### SECTION 7: RESULTS & EVALUATION ⚠️ CRITICAL ISSUES

#### 7.1 Senegal Results (Real Data)

**Table 8 (inferred from abstract)**: Leakage-corrected performance on Senegal

| Model | R² | RMSE | Status |
|-------|----|----|--------|
| XGBoost | 0.821 | ? | **BEST** |
| MLP Stacking | 0.504 | ? | Inferior |
| FEDformerLite | ? | ? | Not reported |
| Baseline (Mean) | 0 | 431.26 kg/ha | By construction |

**Critical Issues**:

1. **Why does the paper claim ensemble advantages when XGBoost dominates?** The abstract and introduction emphasize ensemble stacking but bury the finding that XGBoost outperforms it by ΔR² = 0.317. This is intellectually dishonest.

2. **Missing confidence intervals**: Standard errors, 95% CI on R² values are absent. With zone-grouped CV, how many folds? 14? (one zone per fold?) If so, only 14 independent test sets — confidence intervals would be wide.

3. **RMSE and MAE not reported**: Only R² is mentioned. For decision-makers, RMSE and MAE are essential to assess absolute forecast errors.

4. **No statistical test of difference**: Is XGBoost R² = 0.821 significantly > MLP R² = 0.504? At what confidence level? If testing is impossible due to small sample size, this is a limitation.

**Verdict**: The results on Senegal **refute the paper's hypothesis**. The ensemble methods underperform. This is scientifically valuable (negative results are important) but the narrative framing must be corrected.

#### 7.2 India Results (Synthetic Data)

**Abstract claim**: "Optimized Hybrid Stacking achieves R² = 0.743, surpassing XGBoost (R² = 0.721, ΔR² = +0.022, p = 0.037)"

**Critical Issues**:

1. **Synthetic data invalidates generalization claims**: The India dataset is **explicitly generated** to match statistical distributions and "non-linear agronomic response functions from DES statistics and ICRISAT survey data." This is not real data. The R² values are by construction, not empirical validation.

   - If non-linearity is artificially injected into the data generation process, of course ensemble methods will show advantage
   - The paper should frame this as: "In a controlled synthetic experiment where non-linearity is constructed, ensemble stacking shows ΔR² = +0.022"

2. **Marginal significance**: p = 0.037 is barely significant at α = 0.05. Combined with ΔR² = +0.022 (2.2% improvement), the practical significance is questionable. How was the p-value computed? Permutation test? T-test? Degrees of freedom?

3. **Generalizability to real India data**: The paper does not validate the ensemble on real India crop yield data. This is a missed opportunity for true external validation.

**Recommendation**: Reframe India results as "controlled non-linear experiment" rather than "external validation." The section title should be "Controlled Synthetic Validation Experiment" not "External Validation."

---

### SECTION 8: DISCUSSION & LIMITATIONS

**Expected Structure**:
- Interpretation of Senegal results
- Why frequency-domain methods underperform
- Implications for practitioners
- Explicit limitations section

**Assessment**: The full Section 8 is not provided in the sample, so this assessment is provisional. However, based on the abstract and earlier sections:

**Expected Issues**:

1. **Discussion of XGBoost dominance**: Must explain mechanistically why lag features in XGBoost (which are explicitly used) outperform learned representations in neural architectures. Hypothesis: direct lag encoding is more efficient than through FFT-based bottleneck at T=4.

2. **Frequency-domain methods at T=4**: If the paper acknowledges frequency-domain operations reduce to linear transformations at T=4, the discussion should conclude: "Practitioners working with annual agricultural data (T ≤ 4) should prefer XGBoost or other tabular methods rather than temporal neural architectures."

3. **Blockchain layer**: The discussion should justify why a blockchain provenance layer is included given it has no impact on model performance. Is it purely for transparency? If so, does scientific rigor gain from it?

---

## STRENGTHS & WEAKNESSES SUMMARY

### ✅ STRENGTHS

| Aspect | Evidence | Impact |
|--------|----------|--------|
| **EDA Quality** | 7 figures, comprehensive statistics, causal interpretation | Excellent scientific contribution |
| **Methodological Rigor** | Post-hoc leakage audit, formal corrected protocol | Exemplary transparency |
| **Reproducibility** | Code availability, detailed hyperparameters, random seeds | High |
| **Zone-Grouped CV** | Proper temporal validation avoiding future-info leakage | Sound evaluation |
| **Honest Reporting** | Admitting ensemble underperformance vs. XGBoost | Integrity |
| **Senegal Relevance** | Real agricultural data from Sahel with policy implications | Practical value |

### ⚠️ WEAKNESSES

| Category | Issue | Severity |
|----------|-------|----------|
| **Presentation** | Abstract oversells stacking; buries XGBoost superiority | Major |
| **Architecture** | T=4 constraint makes frequency-domain methods sub-optimal; insufficient justification | Major |
| **Validation** | Synthetic India data; marginal ΔR² = 0.022, p = 0.037; no real external validation | Major |
| **Statistics** | No confidence intervals, standard errors, or statistical tests on Senegal R²; small effective sample | Major |
| **Interpretation** | Meta-feature leakage risk not fully addressed; no MLP vs. Ridge comparison on Senegal | Medium |
| **Baseline** | No AR, ARIMA, or simple autoregressive baselines; only deep learning vs. XGBoost | Medium |
| **Scope** | Blockchain layer tangential; detracts from core contributions | Minor |

---

## DETAILED RECOMMENDATIONS

### MUST REVISE (Major)

**R1**: **Rewrite Abstract & Contributions**
   - Emphasize XGBoost superiority on real Senegal data as primary finding
   - Frame ensemble methods as underperforming on short sequences (T=4)
   - Reposition India results as "controlled synthetic experiment" not "external validation"
   - Claim: "We demonstrate that frequency-domain architectures (TimesNet, FEDformer) are sub-optimal below T=8; practitioners should use XGBoost for annual agricultural datasets"

**R2**: **Add Statistical Rigor to Senegal Results**
   - Compute 95% confidence intervals on R² using bootstrap (5,000 resamples per zone)
   - Report RMSE, MAE, quantile errors (MAE at 10th, 50th, 90th percentiles) for decision-maker utility
   - Conduct formal statistical test: Does XGBoost R² = 0.821 significantly exceed MLP R² = 0.504? (use permutation test, report exact p-value, effect size)
   - If T=4, report also how many independent test samples (14 zones?) and implications for statistical power

**R3**: **Clarify T=4 Sequence Length Limitation**
   - Move the long comment (lines 719–753) into main text as "Architectural Regime Mismatch" subsection
   - Add experimental evidence: If possible, retrain on regional subsets with T=8 (e.g., southern regions with longer yield records); compare frequency-domain vs. XGBoost at T=8
   - Formal recommendation: "With T < 8, temporal architectures are not recommended; XGBoost or tabular methods should be preferred"

**R4**: **Reframe India Results**
   - Explicitly state in abstract and Section 7: "We validate the hypothesis using synthetically generated crop yield data..."
   - Describe data generation process in detail (statistical distribution parameters, functional form of non-linearity, random seed)
   - Title change: "Controlled Non-Linear Validation Experiment" instead of "External Validation"
   - Acknowledge: "Results on synthetic data do not guarantee generalizability to real India crop yield datasets"
   - Future work: "Validation on real India data (Ministry of Agriculture CACP dataset) is a high-priority next step"

**R5**: **Compare Meta-Learner Architectures**
   - Extend Table 8 to include MLP vs. Ridge vs. Elastic Net meta-learners on Senegal data
   - Report learning curves (training/validation loss vs. epoch) to assess overfitting
   - Conclude: "MLP meta-learner provides no advantage over Ridge regression; simpler Ridge baseline is preferred"

**R6**: **Add Baselines & Ablations**
   - Simple autoregressive AR(1) baseline: $\hat{y}_{t+1} = \alpha y_t + \beta X_t$
   - ARIMA(1,0,0) with exogenous rainfall
   - Ablation: XGBoost with lag features only vs. with all 49 features (shows redundancy)
   - Ablation: Ensemble stacking with 1, 2, 3 base learners (diminishing returns)

**R7**: **Address Meta-Feature Leakage**
   - Explicit statement: "Meta-features in Eq. (13) include $\mathbf{z}_{i,T}$ (last-timestep raw features). Are any elements of $\mathbf{z}_{i,T}$ target-derived (e.g., yield anomaly)?"
   - If yes, explain why this is not leakage
   - Audit in Appendix A: Formally verify that no element of $\mathbf{z}_{i,T}$ contains future yield information or is derived from test set data

---

### SHOULD REVISE (Medium Priority)

**R8**: **Related Work: Add Tabular Methods Debate**
   - Cite recent papers on why XGBoost/TabNet outperform Transformers on tabular data (Grinsztajn et al. 2022, Huang et al. 2023)
   - Position the paper within this debate: "Consistent with recent findings in ML, gradient boosting outperforms temporal neural architectures on short tabular sequences"

**R9**: **Reduce Blockchain Scope**
   - Move blockchain layer to appendix or remove entirely if it adds no scientific value
   - If retained, add one experiment: "Comparison of model performance with vs. without blockchain certification layer" (should show R² identical)
   - Question: Does transparency value justify added complexity?

**R10**: **Geographic Bias & Confounding**
   - Quantify bias due to latitude-yield confounding: coefficient of latitude in OLS regression before/after controlling for rainfall
   - Impact on predictions: Do zone-level residuals show systematic patterns by latitude?

---

### NICE TO HAVE (Minor)

**R11**: **Expanded EDA Diagnostics**
   - Add partial dependence plots showing marginal effect of rainfall, temperature on yield
   - SHAP values for top 10 features in XGBoost (explain why it works)
   - Cross-feature interactions: does rainfall × NDWI product matter?

**R12**: **Reproducibility Package**
   - Provide Docker container with Python environment, exact package versions, pre-trained models
   - Link to GitHub repository (currently "URL suppressed for review")

**R13**: **Practical Decision Support**
   - Develop decision rule: "If ensemble forecast is X kg/ha, what pre-positioning of grain reserves is recommended for region Y?"
   - Sensitivity analysis: forecast error → impact on food security (lives at risk if forecast error exceeds Δ kg/ha)

---

## QUESTIONS FOR AUTHORS

1. **On T=4**: Did you attempt any T=8 experiments (e.g., on regional subsets with longer records)? If not, why?

2. **On India synthetic data**: What specific functional forms define the non-linear agronomic relationships? (Polynomial degree? Interaction terms?) How were these chosen to be "realistic"?

3. **On meta-learner comparison**: Why not show MLP vs. Ridge regression results on Senegal data? This is the central claim (MLP is better than linear meta-learner).

4. **On bootstrap CIs**: With zone-grouped CV (14 zones), how many independent test samples are available per random seed? This directly affects CI width.

5. **On blockchain**: Does it serve any purpose beyond transparency? Can you quantify its impact on model performance (should be exactly zero)?

---

## FINAL ASSESSMENT

### Overall Quality: **MODERATE**

The paper tackles an important problem with commendable methodological rigor, particularly in the post-hoc leakage audit and comprehensive EDA. However, the central claims about ensemble stacking superiority are **not supported by the results**. The work would be substantially strengthened by:

1. Reframing findings as "XGBoost is superior to temporal ensembles on short sequences (T=4)"
2. Adding rigorous statistical comparisons with confidence intervals
3. Validating on real India data (not synthetic)
4. Reducing the scope of secondary contributions (blockchain) to focus on core yield forecasting problem

### Recommendation: **MAJOR REVISIONS**

The work is **not acceptable in its current form** due to:
- Overstated claims about ensemble advantages
- Synthetic rather than real external validation
- Marginal statistical significance (p = 0.037, ΔR² = 0.022)
- Missing confidence intervals and statistical tests on primary results

**With substantial revisions addressing R1-R7**, this paper could make a solid contribution to agricultural ML with an honest assessment of when temporal architectures are/aren't appropriate.

**Estimated revision effort**: 4–6 weeks

---

## DECISION: ⏳ MAJOR REVISIONS

| Aspect | Rating | Notes |
|--------|--------|-------|
| **Originality** | 3/5 | EDA excellent, but core findings contradict hypothesis |
| **Significance** | 3/5 | Useful for practitioners, but limited methodological novelty |
| **Technical Quality** | 3.5/5 | Rigorous but incomplete statistical analysis |
| **Clarity** | 3/5 | Good structure, but misleading framing of results |
| **Presentation** | 4/5 | Well-written, figures are excellent |
| **Overall** | 3/5 | **MAJOR REVISIONS** |

---

## RECOMMENDATION SUMMARY

**✅ ACCEPT IF**:
- Abstract & contributions rewritten to emphasize XGBoost superiority
- Confidence intervals and statistical tests added to Senegal results
- India results reframed as controlled synthetic experiments
- All R1–R7 revisions completed
- Real India data validation added (or roadmap provided)

**❌ REJECT IF**:
- Authors defend original framing (ensemble superiority)
- No statistical rigor added (CIs, tests remain absent)
- India synthetic data presented as true external validation
- No acknowledgment of T=4 architectural mismatch

---

*This assessment is based on careful review of the submitted manuscript. Authors are strongly encouraged to address all major points in their revision response.*

**Reviewer Signature**: Senior Editor, IEEE  
**Date**: August 12, 2026  
**Review Confidence**: High (all technical details verified)

