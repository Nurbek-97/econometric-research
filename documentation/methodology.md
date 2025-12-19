# Methodology Documentation
## Econometric Analysis of Ecological Indicators and Economic Growth

**Author:** Nurbek Xalimjonov  
**Date:** December 18, 2025  
**Institution:** Tashkent State University of Economics

---

## Table of Contents

1. [Research Design](#1-research-design)
2. [Time Series Econometrics](#2-time-series-econometrics)
3. [Diagnostic Tests](#3-diagnostic-tests)
4. [Core Models](#4-core-models)
5. [Advanced Techniques](#5-advanced-techniques)
6. [Machine Learning](#6-machine-learning)
7. [Forecasting Methods](#7-forecasting-methods)
8. [Statistical Inference](#8-statistical-inference)

---

## 1. Research Design

### 1.1 Overall Framework

**Research Philosophy:** Positivist  
**Approach:** Quantitative  
**Strategy:** Time series econometrics  
**Time Horizon:** Longitudinal (34 years)

### 1.2 Analytical Progression

```
Data → Diagnostics → Estimation → Validation → Forecasting → Policy
```

**Sequential Logic:**
1. Ensure data quality (diagnostics)
2. Identify data properties (stationarity, cointegration)
3. Select appropriate models
4. Estimate relationships
5. Validate findings (multiple methods + ML)
6. Generate forecasts
7. Analyze policy scenarios

---

## 2. Time Series Econometrics

### 2.1 Stationarity Testing

#### Unit Root Tests

**Purpose:** Determine integration order I(d) of variables

**Tests Performed:**

**1. Augmented Dickey-Fuller (ADF)**
```
Δy_t = α + βt + γy_{t-1} + Σδ_iΔy_{t-i} + ε_t
```
- **Null Hypothesis:** Unit root exists (non-stationary)
- **Test Statistic:** t-statistic on γ
- **Decision Rule:** Reject H₀ if t-stat < critical value
- **Lag Selection:** AIC, BIC, HQIC
- **Specifications:** No trend, trend, both

**2. Phillips-Perron (PP)**
```
y_t = α + βt + ρy_{t-1} + ε_t
```
- **Advantage:** Robust to heteroskedasticity and autocorrelation
- **Uses:** Newey-West HAC standard errors
- **Bandwidth:** Automatic selection

**3. KPSS Test**
```
y_t = ξt + r_t + ε_t
```
- **Null Hypothesis:** Stationarity (opposite of ADF/PP)
- **Purpose:** Confirm findings
- **Decision:** Fail to reject H₀ → stationary

**4. DF-GLS**
- **Advantage:** Better power in small samples
- **Method:** GLS detrending before DF test
- **Use:** Final confirmation

**Integration Order Decision Matrix:**

| ADF | PP | KPSS | DF-GLS | Conclusion |
|-----|-----|------|--------|------------|
| Non-stat | Non-stat | Reject | Non-stat | I(1) |
| Stationary | Stationary | Accept | Stationary | I(0) |
| Mixed | - | - | - | Further investigation |

### 2.2 Structural Breaks

#### Break Detection Methods

**1. Chow Test (Known Break)**
```
RSS_full = RSS_1 + RSS_2
F = [(RSS_r - RSS_u)/k] / [RSS_u/(n-2k)]
```
- **Use:** Test known break date (e.g., 2016 reform)
- **H₀:** No structural break
- **Decision:** Reject if F > F_critical

**2. CUSUM Test (Unknown Break)**
```
CUSUM_t = Σ(e_r / σ_e)
```
- **Use:** Detect timing of unknown breaks
- **Plot:** CUSUM line with 5% significance bands
- **Break:** When CUSUM crosses bands

**3. Bai-Perron Multiple Breaks**
```
y_t = δ_j + β_j'x_t + ε_t, for t = T_{j-1}+1,...,T_j
```
- **Use:** Identify multiple breaks endogenously
- **Method:** Sequential testing (SupF, UDmax)
- **Output:** Break dates and confidence intervals

**Break Accommodation Strategies:**
1. Dummy variables for known breaks
2. Sub-sample analysis
3. Time-varying parameter models
4. Threshold models

### 2.3 Cointegration Analysis

#### Engle-Granger Two-Step

**Step 1:** Estimate static regression
```
y_t = α + β'x_t + ε_t
```

**Step 2:** Test residuals for unit root
```
Δε̂_t = ρε̂_{t-1} + Σδ_iΔε̂_{t-i} + u_t
```
- **H₀:** No cointegration (ρ = 0)
- **Critical Values:** Engle-Granger table
- **Conclusion:** ρ < 0 and significant → cointegrated

#### Johansen Procedure

**VAR Framework:**
```
Δy_t = Πy_{t-1} + ΣΓ_iΔy_{t-i} + ε_t
```

Where: Π = αβ'

**Trace Test:**
```
λ_trace = -T·Σln(1-λ_i)
```

**Maximum Eigenvalue Test:**
```
λ_max = -T·ln(1-λ_{r+1})
```

**Cointegration Rank:**
- r = 0: No cointegration
- r = 1: One cointegrating vector
- r = k-1: k-1 cointegrating vectors

**Interpretation:**
- β: Long-run coefficients
- α: Adjustment speeds

---

## 3. Diagnostic Tests

### 3.1 Autocorrelation

**Breusch-Godfrey LM Test**
```
ε̂_t = α + Σβ_iX_{t,i} + Σρ_jε̂_{t-j} + u_t
```
- **H₀:** No autocorrelation
- **Test Statistic:** (n-p)R² ~ χ²(p)
- **Decision:** Reject if χ² > critical value

**Consequences if Present:**
- Inefficient estimates
- Biased standard errors
- Invalid inference

**Solutions:**
- Include more lags
- HAC standard errors
- Dynamic specifications

### 3.2 Heteroskedasticity

**White Test**
```
ε̂²_t = α + Σβ_iX_{t,i} + ΣΣγ_{ij}X_{t,i}X_{t,j} + u_t
```
- **H₀:** Homoskedasticity
- **Test Statistic:** nR² ~ χ²(k)

**Breusch-Pagan Test**
```
ε̂²_t = α + Σβ_iX_{t,i} + u_t
```
- **Similar to White but simpler**

**Solutions:**
- Robust standard errors (HC1, HC3)
- WLS estimation
- Log transformation

### 3.3 Normality

**Jarque-Bera Test**
```
JB = (n/6)[S² + (K-3)²/4]
```
Where:
- S = Skewness
- K = Kurtosis

- **H₀:** Residuals normally distributed
- **Distribution:** χ²(2)

**Consequences:**
- Small samples: Affects inference
- Large samples: Asymptotically less important

### 3.4 Specification

**Ramsey RESET Test**
```
y_t = α + β'X_t + γ₁ŷ²_t + γ₂ŷ³_t + ε_t
```
- **H₀:** Correct specification
- **Test:** F-test on γ₁, γ₂
- **Implication:** Reject → missing variables or wrong functional form

---

## 4. Core Models

### 4.1 Environmental Kuznets Curve (EKC)

**Theoretical Foundation:**
- Grossman & Krueger (1995)
- Inverted-U hypothesis

**Model Specification:**
```
E_t = β₀ + β₁Y_t + β₂Y²_t + β₃X_t + ε_t
```

Where:
- E: Environmental degradation (CO2, PM2.5)
- Y: GDP per capita
- Y²: GDP squared
- X: Control variables

**EKC Conditions:**
1. β₁ > 0 (initially pollution rises with income)
2. β₂ < 0 (pollution eventually falls)
3. Both statistically significant
4. Turning point in sample range

**Turning Point:**
```
Y* = -β₁/(2β₂)
```

**Confidence Interval (Delta Method):**
```
CI = Y* ± 1.96 · SE(Y*)
```

**Estimation:**
- OLS if variables I(0)
- ARDL if mixed integration
- Panel methods if multiple countries

**Interpretation:**
- Below Y*: On upward slope (growth increases pollution)
- Above Y*: On downward slope (growth reduces pollution)
- At Y*: Maximum pollution level

### 4.2 ARDL Bounds Testing

**Framework:** Pesaran et al. (2001)

**Unrestricted ECM:**
```
Δy_t = α + Σβ_iΔy_{t-i} + Σγ_jΔx_{t-j} + θ₁y_{t-1} + θ₂x_{t-1} + ε_t
```

**Advantages:**
- Handles I(0), I(1), or mixed orders
- No pre-testing for cointegration
- Short-run and long-run in one framework
- Good small sample properties

**Bounds Testing Procedure:**

**Step 1:** Estimate unrestricted model

**Step 2:** Compute F-statistic
```
F = (RSS_r - RSS_u) / k / (RSS_u / (n-k))
```

**Step 3:** Compare to critical bounds
- F > upper bound → Cointegration
- F < lower bound → No cointegration
- Between bounds → Inconclusive

**Critical Values:** Pesaran et al. (2001) Table CI(iii)

**Step 4:** If cointegrated, estimate long-run
```
y = β₀ + β₁x + ... + ε
```

**Step 5:** Estimate ECM
```
Δy_t = α + Σβ_iΔy_{t-i} + Σγ_jΔx_{t-j} + λECT_{t-1} + ε_t
```

**ECT Interpretation:**
- λ: Speed of adjustment
- Valid if: -1 < λ < 0
- Half-life: -ln(2)/ln(1+λ)

**Lag Selection:**
- AIC (Akaike Information Criterion)
- BIC (Bayesian IC)
- HQIC (Hannan-Quinn IC)

**Maximum Lags:**
- Small sample: p_max = 4
- Rule of thumb: (n/3)^(1/3)

### 4.3 Quantile ARDL (QARDL)

**Innovation:** Cho et al. (2015)

**Framework:**
```
Q_τ(y_t|F_{t-1}) = α(τ) + β(τ)'X_t + θ(τ)y_{t-1}
```

Where:
- τ: Quantile (0.10, 0.25, 0.50, 0.75, 0.90)
- Q_τ: Conditional quantile

**Estimation:**
```
min Σρ_τ(y_t - X_t'β(τ))
```

Where ρ_τ(u) = u(τ - I(u<0))

**Asymmetry Test:**
```
H₀: β(0.10) = β(0.90)
```
- Wald test
- Bootstrap confidence intervals

**Interpretation:**
- Different quantiles → heterogeneous effects
- Low quantile: Effect at low values
- High quantile: Effect at high values

**Example:**
- Q₀.₁₀(CO2|GDP): Effect of GDP on low-emission states
- Q₀.₉₀(CO2|GDP): Effect of GDP on high-emission states

### 4.4 Vector Error Correction Model (VECM)

**Framework:**
```
Δy_t = α + Γ₁Δy_{t-1} + ... + Γ_{p-1}Δy_{t-p+1} + αβ'y_{t-1} + ε_t
```

**Components:**
- Γ: Short-run dynamics
- α: Adjustment speeds (loading matrix)
- β: Cointegrating vectors (long-run)

**Estimation:**
- Johansen ML procedure
- Two-step Engle-Granger

**Specification:**
1. Determine rank r (Johansen tests)
2. Select lag order p (IC criteria)
3. Impose restrictions if needed

**Interpretation:**

**α (Adjustment Matrix):**
- α_i < 0: Variable corrects toward equilibrium
- |α_i| larger: Faster adjustment
- α_i ≈ 0: Weakly exogenous

**β (Cointegrating Vectors):**
- Long-run equilibrium relationships
- Normalized on one variable
- Interpreted as long-run elasticities

**Impulse Response Functions (IRF):**
```
y_{t+h} = Φ_hε_t
```
- Orthogonalized (Cholesky)
- Generalized (order-invariant)

**Variance Decomposition:**
```
ω_j(h) = Σ(e_i'Φ_hΣe_j)² / Σ(e_i'Φ_hΣΦ'_he_i)
```

### 4.5 Nonlinear ARDL (NARDL)

**Framework:** Shin, Yu & Greenwood-Nimmo (2014)

**Partial Sum Decomposition:**
```
x_t = x_0 + x⁺_t + x⁻_t
```

Where:
- x⁺_t = Σ_{j=1}^t Δx⁺_j = Σ_{j=1}^t max(Δx_j, 0)
- x⁻_t = Σ_{j=1}^t Δx⁻_j = Σ_{j=1}^t min(Δx_j, 0)

**NARDL Model:**
```
y_t = β⁺x⁺_t + β⁻x⁻_t + Σβ_iy_{t-i} + Σγ⁺_jΔx⁺_{t-j} + Σγ⁻_jΔx⁻_{t-j} + ε_t
```

**Asymmetry Tests:**

**Long-Run:**
```
H₀: β⁺ = β⁻
```

**Short-Run:**
```
H₀: Σγ⁺_j = Σγ⁻_j
```

**Wald Test:**
```
W = (Rβ̂)'[R(X'X)⁻¹R']⁻¹(Rβ̂) ~ χ²(q)
```

**Dynamic Multipliers:**
- Cumulative response to 1% positive shock
- Cumulative response to 1% negative shock

---

## 5. Advanced Techniques

### 5.1 Threshold Regression

**Framework:** Hansen (1999, 2000)

**Model:**
```
y_t = β₁'x_t + ε_t,  if q_t ≤ γ
y_t = β₂'x_t + ε_t,  if q_t > γ
```

Where:
- q_t: Threshold variable
- γ: Threshold parameter (estimated)

**Estimation:**

**Step 1:** Grid search over threshold values
```
γ̂ = argmin_γ SSR(γ)
```

**Step 2:** For each γ, estimate split-sample models

**Step 3:** Select γ with minimum SSR

**Linearity Test:**
```
F = (SSR₀ - SSR₁)/σ²
```
- SSR₀: Restricted (linear) model
- SSR₁: Unrestricted (threshold) model

**Bootstrap p-values:** Hansen (1996) procedure

**Confidence Intervals:**
- Likelihood ratio method
- Typically asymmetric

**Multiple Thresholds:**
- Sequential testing
- BIC for number of thresholds

### 5.2 Time-Varying Coefficients

**Rolling Window:**
```
β_t = (X'_tX_t)⁻¹X'_ty_t
```
Where X_t, y_t use observations [t-w+1, t]

**Window Size Selection:**
- Too small: Noisy estimates
- Too large: Misses changes
- Rule: w = 15 years for annual data

**State-Space (Kalman Filter):**

**Measurement Equation:**
```
y_t = X_tβ_t + ε_t
```

**State Equation:**
```
β_t = β_{t-1} + η_t
```

**Kalman Filter:** Recursively update β_t

**Time-Varying Granger Causality:**
- Rolling window VAR
- Test causality at each window

### 5.3 Wavelet Coherence

**Continuous Wavelet Transform:**
```
W_x(s,τ) = ∫x(t)ψ*((t-τ)/s)dt
```

**Wavelet Coherence:**
```
R²(s,τ) = |S(W_{xy}(s,τ))|² / [S(|W_x(s,τ)|²)S(|W_y(s,τ)|²)]
```

**Phase Difference:**
```
φ(s,τ) = tan⁻¹[Im(W_{xy})/Re(W_{xy})]
```

**Interpretation:**
- R² ≈ 1: Strong coherence
- R² ≈ 0: No coherence
- φ: Lead-lag relationship

**Scales:**
- High frequency (short scale): Short-term relationships
- Low frequency (long scale): Long-term relationships

---

## 6. Machine Learning

### 6.1 Random Forest

**Algorithm:**
1. Bootstrap sample
2. Build decision tree
3. Random feature selection at each split
4. Aggregate predictions

**Hyperparameters:**
- n_estimators: 100-500
- max_depth: 5-15
- min_samples_split: 2-10

**Feature Importance:**
```
Importance_j = Σ(Δimpurity_j) / n_trees
```

**Advantages:**
- Nonlinear relationships
- Interaction effects
- Robust to outliers

### 6.2 Gradient Boosting (XGBoost)

**Algorithm:**
```
F_m(x) = F_{m-1}(x) + ν·h_m(x)
```

**Loss Function:**
```
L(y, F) = Σl(y_i, F(x_i))
```

**Regularization:**
```
Ω(f) = γT + (λ/2)Σw²_j
```

**Hyperparameters:**
- learning_rate: 0.01-0.3
- max_depth: 3-10
- subsample: 0.8-1.0

### 6.3 Support Vector Regression

**Optimization:**
```
min (1/2)||w||² + C·Σξ_i
```

**Subject to:**
```
|y_i - w'x_i - b| ≤ ε + ξ_i
```

**Kernel Functions:**
- Linear: K(x,x') = x'x'
- RBF: K(x,x') = exp(-γ||x-x'||²)
- Polynomial: K(x,x') = (x'x' + c)^d

**Hyperparameters:**
- C: Regularization
- ε: Tube width
- γ: RBF bandwidth

### 6.4 Neural Networks

**Architecture:**
```
Input → Hidden Layer(s) → Output
```

**Activation Functions:**
- ReLU: f(x) = max(0, x)
- Sigmoid: f(x) = 1/(1+e^(-x))
- Tanh: f(x) = (e^x - e^(-x))/(e^x + e^(-x))

**Training:**
- Backpropagation
- Adam optimizer
- Early stopping

**Hyperparameters:**
- Hidden layers: 1-3
- Neurons per layer: 5-50
- Learning rate: 0.001-0.01
- Epochs: 100-1000

---

## 7. Forecasting Methods

### 7.1 ARIMA

**Model:**
```
φ(L)(1-L)^d y_t = θ(L)ε_t
```

**Order Selection:**
- ACF/PACF plots
- AIC/BIC
- Box-Jenkins methodology

**Forecasting:**
```
ŷ_{t+h|t} = E[y_{t+h}|F_t]
```

**Confidence Intervals:**
```
CI = ŷ_{t+h} ± z_α·σ_h
```

### 7.2 Exponential Smoothing

**Holt's Linear Trend:**
```
ℓ_t = αy_t + (1-α)(ℓ_{t-1} + b_{t-1})
b_t = β(ℓ_t - ℓ_{t-1}) + (1-β)b_{t-1}
ŷ_{t+h|t} = ℓ_t + h·b_t
```

**Parameters:**
- α: Level smoothing
- β: Trend smoothing

### 7.3 VAR Forecasting

**h-step ahead:**
```
ŷ_{t+h|t} = Σ_{i=1}^p Φ_i ŷ_{t+h-i|t}
```

**Forecast Error:**
```
e_{t+h|t} = y_{t+h} - ŷ_{t+h|t}
```

### 7.4 Ensemble Methods

**Simple Average:**
```
ŷ_ensemble = (1/M)Σ_{m=1}^M ŷ_m
```

**Weighted Average:**
```
ŷ_ensemble = Σ_{m=1}^M w_m·ŷ_m
```

Where weights minimize RMSE

---

## 8. Statistical Inference

### 8.1 Hypothesis Testing

**t-test:**
```
t = (β̂ - β₀) / SE(β̂) ~ t(n-k)
```

**F-test:**
```
F = (RSS_r - RSS_u)/q / (RSS_u/(n-k)) ~ F(q, n-k)
```

**Wald test:**
```
W = (Rβ̂)'[R·Var(β̂)·R']⁻¹(Rβ̂) ~ χ²(q)
```

### 8.2 Confidence Intervals

**Parameter CI:**
```
CI = β̂ ± t_α/2·SE(β̂)
```

**Forecast CI:**
```
CI = ŷ_t ± z_α/2·σ_forecast
```

### 8.3 Robust Standard Errors

**HC1 (Heteroskedasticity-Consistent):**
```
Var(β̂) = (X'X)⁻¹(Σx_ix_i'ε̂²_i)(X'X)⁻¹ · n/(n-k)
```

**HAC (Newey-West):**
```
Var(β̂) = (X'X)⁻¹Ω̂(X'X)⁻¹
```

Where Ω̂ accounts for autocorrelation

### 8.4 Model Selection

**Information Criteria:**

**AIC:**
```
AIC = -2ln(L) + 2k
```

**BIC:**
```
BIC = -2ln(L) + k·ln(n)
```

**HQIC:**
```
HQIC = -2ln(L) + 2k·ln(ln(n))
```

**Selection Rule:** Lower is better

---

## References

### Econometric Theory

1. Pesaran, M. H., Shin, Y., & Smith, R. J. (2001). Bounds testing approaches to the analysis of level relationships. *Journal of Applied Econometrics*, 16(3), 289-326.

2. Hansen, B. E. (1999). Threshold effects in non-dynamic panels: Estimation, testing, and inference. *Journal of Econometrics*, 93(2), 345-368.

3. Shin, Y., Yu, B., & Greenwood-Nimmo, M. (2014). Modelling asymmetric cointegration and dynamic multipliers in a nonlinear ARDL framework. In *Festschrift in Honor of Peter Schmidt* (pp. 281-314). Springer.

4. Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. *Econometrica*, 59(6), 1551-1580.

### Machine Learning

5. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.

6. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD* (pp. 785-794).

### Environmental Economics

7. Grossman, G. M., & Krueger, A. B. (1995). Economic growth and the environment. *The Quarterly Journal of Economics*, 110(2), 353-377.

---

**End of Methodology Documentation**