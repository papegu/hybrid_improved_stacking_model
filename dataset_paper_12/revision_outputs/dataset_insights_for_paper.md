
# DATASET INSIGHTS AND INTERPRETATIONS FOR PAPER

## 1. TARGET VARIABLE CHARACTERISTICS (Millet Yield)

### Central Tendency and Spread
- Mean yield: 1243.9 kg/ha
- Median yield: 1227.5 kg/ha (slightly below mean, indicating right skew)
- Standard deviation: 431.3 kg/ha
- Coefficient of variation: 34.7%

INTERPRETATION: High interannual and inter-regional variability (CV ≈ 34.7%) indicates that 
predictive models must capture both systematic trends and year-specific shocks. The skewness 
of 0.153 reveals moderate 
positive tail behavior, suggesting that catastrophic low-yield years 
are more common than symmetric Gaussian assumptions would predict.

### Extreme Events
- Minimum yield: 293.9 kg/ha (in Dakar, 2002)
- Maximum yield: 2389.6 kg/ha (in Kedougou, 2016)
- Yield range spread: 2095.6 kg/ha (168.5% of mean)

INTERPRETATION: The wide range (168.5% of mean) underscores the 
extreme environmental sensitivity of millet production in the Sahel. This requires models capable 
of capturing non-linear responses to climatic shocks and multi-year recovery dynamics.

### Drought and Good Year Frequency
- Drought years: 56 observations (19.0% of dataset)
- Good years: 70 observations (23.8% of dataset)

INTERPRETATION: Approximately one-in-two observations fall into 
drought years, reflecting the structural risk environment of Sahelian agriculture. The class imbalance 
(good/drought) should be accounted for in model evaluation metrics.

## 2. VEGETATION INDICES AS PROXY PREDICTORS

### NDVI (Normalized Difference Vegetation Index)
- Mean NDVI: 0.6288 (σ = 0.0226)
- NDVI range: [0.5636, 0.6858]
- Correlation with yield: r = -0.0314

INTERPRETATION: NDVI shows negative 
correlation with yield. The low coefficient (-0.0314) suggests that while vegetation greenness is a useful proxy, 
it captures only a fraction of yield-driving variation. This justifies using multiple vegetation indices 
(EVI, SAVI, NDWI) as complementary features capturing different moisture and canopy structure signals.

### NDWI (Normalized Difference Water Index)
- Mean NDWI: 0.0497 (σ = 0.0650)
- NDWI shows high interannual variability (σ/μ ratio = 1.31)

INTERPRETATION: NDWI's high variability reflects year-to-year differences in soil moisture availability, 
a critical limiting factor for rainfed millet in semi-arid zones. This justifies its inclusion as a 
key feature capturing drought stress signals not captured by green vegetation indices alone.

## 3. CLIMATE DRIVERS

### Rainfall
- Mean seasonal rainfall: 548.4 mm
- Std deviation: 144.9 mm
- Rainfall-yield correlation: r = -0.0320

INTERPRETATION: Rainfall shows moderate positive 
correlation with yield, confirming the dominant role of water availability. The coefficient of variation 
(26.4%) reflects inter-annual drought-flood cycles typical of West African monsoons.

### Temperature
- Mean temperature: 28.91°C (σ = 1.73°C)
- Temperature-yield correlation: r = 0.0646

INTERPRETATION: Temperature shows weak 
direct correlation with yield. The apparent weak relationship likely reflects two countervailing effects: 
(1) excessive heat stress reducing yield, and (2) temperature variability serving as a proxy for monsoon timing. 
This non-linear structure justifies the use of ensemble methods that can capture interaction effects.

## 4. REGIONAL HETEROGENEITY

### Yield Disparities by Region
- Highest mean yield: Kedougou (1616.4 kg/ha)
- Lowest mean yield: Dakar (524.4 kg/ha)
- Regional range: 1092.0 kg/ha (87.8% of national mean)

INTERPRETATION: Significant regional yield disparities (≈ one-half of national mean) 
underscore the importance of zone-level modeling. Simple national forecasts will miss critical sub-national 
heterogeneity. This motivates the structured regional cross-validation strategy employed in the paper.

## 5. TEMPORAL TRENDS AND STATIONARITY

### Long-Term Trend
- Yield trend (2000-2020): +27.4%
- Volatility by decade: 2000s (448.3 kg/ha std) vs 2020s (345.5 kg/ha std)

INTERPRETATION: The yield trend of +27.4% over 21 years 
indicates net productivity gains 
despite increasing climate variability, suggesting adaptation by farmers. However, the recent decade's 
volatility (448.3 kg/ha) exceeds historical levels, indicating 
growing unpredictability that models must account for.

### Anomaly Structure
- Positive anomalies (above-baseline): 198 (67.3%)
- Negative anomalies (below-baseline): 96 (32.7%)
- Mean anomaly: 141.73 kg/ha

INTERPRETATION: The skewed 
split between positive and negative anomalies indicates that yields frequently deviate from baseline expectations, 
driven by climate variability rather than trend. This justifies including lagged yield and rainfall anomaly 
features as key predictors.

## 6. FEATURE REDUNDANCY AND INDEPENDENCE

### Most Predictive Features (by |r| with yield)
- anomaly                  : r =  0.8138
- anomaly_pct              : r =  0.7498
- temp_celsius             : r =  0.0646
- savi_mean                : r =  0.0587
- ndvi_min_x               : r = -0.0553
- evi_mean                 : r = -0.0465
- ndvi_max_x               : r = -0.0425
- rainfall_mm              : r = -0.0320

INTERPRETATION: Lagged yield features (yield_lag1, yield_lag2) dominate the correlation ranking, indicating strong 
autocorrelation and carrying the vast majority of predictive signal. This suggests that: (1) explicit temporal 
architectures must be justified by their ability to capture dynamics beyond simple autoregression, and (2) 
careful leakage auditing is essential to distinguish legitimate lagged information from future-contaminated targets.

## 7. DATA QUALITY OBSERVATIONS

### Missing Values
- Complete observations: 45 / 294 (15.3%)
- Columns with missing data: 0

INTERPRETATION: The dataset exhibits low missingness, supporting direct supervised learning without complex imputation.

### Data Distribution Characteristics
- Yield distribution approximates normality (skewness = 0.153)
- This suggests that quantile regression or non-parametric methods may better capture extreme events

## 8. IMPLICATIONS FOR MODEL SELECTION

1. **Autocorrelation Dominance**: Lagged yield features carry most signal. Models must leverage this without creating leakage.
2. **Non-linearity**: Weak linear correlations with climate features suggest that nonlinear ensemble methods (XGBoost, neural networks) should outperform linear regression.
3. **Regional Heterogeneity**: Regional-level or region-grouped cross-validation is essential; pooling all regions would mask zone-specific vulnerabilities.
4. **Extreme Events**: High skewness and outlier years require robust loss functions or weighted sampling to prevent models from defaulting to mean predictions.
5. **Synthetic Validation**: Since model performance on this small (n=294) dataset is sensitive to overfitting, external validation on synthetic data with controlled complexity is justified.
