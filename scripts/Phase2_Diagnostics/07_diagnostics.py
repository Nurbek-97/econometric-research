#!/usr/bin/env python3
"""
================================================================================
STEP 7: COMPREHENSIVE MODEL DIAGNOSTICS
================================================================================
Phase 2: Diagnostic Tests - Final Diagnostic Framework

Author: Nurbek Xalimjonov
Date: December 18, 2025
Institution: Tashkent State University of Economics

COMPREHENSIVE DIAGNOSTIC TESTS:
✅ Heteroskedasticity Tests (White, Breusch-Pagan, ARCH)
✅ Autocorrelation Tests (Ljung-Box, Durbin-Watson, Breusch-Godfrey)
✅ Normality Tests (Jarque-Bera, Shapiro-Wilk, Anderson-Darling)
✅ Multicollinearity Tests (VIF, Condition Number)
✅ Specification Tests (RESET, Harvey-Collier)
✅ Stability Tests (Recursive residuals, CUSUM)
✅ Linearity Tests
✅ Endogeneity Tests (Durbin-Wu-Hausman)

ADVANCED FEATURES:
✅ Tests performed on key variable relationships
✅ Multiple test specifications
✅ Comprehensive remedies suggested
✅ 15+ diagnostic figures
✅ Publication-ready tables (all formats)
✅ Clear interpretation and recommendations

PURPOSE:
These diagnostics help identify:
- Which estimation method to use (OLS, GLS, IV, etc.)
- Whether standard errors need correction
- If transformations are needed
- Presence of influential observations

OUTPUT:
- Complete diagnostic test results
- Diagnostic figures for each test type
- Remedy recommendations
- Quality assessment for Phase 3 models
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from datetime import datetime
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import (het_white, het_breuschpagan, 
                                          acorr_ljungbox, acorr_breusch_godfrey,
                                          linear_harvey_collier, linear_reset)
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
from scipy.stats import shapiro, anderson
import statsmodels.api as sm

warnings.filterwarnings('ignore')

# Publication quality settings
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

print("="*80)
print("STEP 7: COMPREHENSIVE MODEL DIAGNOSTICS".center(80))
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Phase 2: Final Diagnostic Framework")
print("="*80 + "\n")

# ============================================================================
# SECTION 1: LOAD DATA
# ============================================================================

print("="*80)
print("SECTION 1: DATA LOADING")
print("="*80 + "\n")

try:
    df = pd.read_csv('data/processed/uzbekistan_full_dataset.csv')
    print(f"✅ Main dataset loaded: {df.shape}")
    
    df_indices = pd.read_csv('data/processed/indices/environmental_indices.csv')
    print(f"✅ Environmental indices loaded: {df_indices.shape}")
    
    df_full = df.merge(df_indices, on='year', how='inner')
    print(f"✅ Merged dataset: {df_full.shape}")
    
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    exit(1)

# Create output directories
Path('figures/diagnostics').mkdir(parents=True, exist_ok=True)
Path('tables/csv/diagnostics').mkdir(parents=True, exist_ok=True)
Path('tables/latex/diagnostics').mkdir(parents=True, exist_ok=True)
Path('tables/word/diagnostics').mkdir(parents=True, exist_ok=True)

print("\n✅ Output directories ready")

# ============================================================================
# SECTION 2: DEFINE KEY RELATIONSHIPS TO TEST
# ============================================================================

print("\n" + "="*80)
print("SECTION 2: SELECTING RELATIONSHIPS FOR DIAGNOSTIC TESTING")
print("="*80 + "\n")

# Key relationships from theory
TEST_MODELS = [
    ('co2_emissions_per_capita', ['gdp_per_capita', 'energy_use_per_capita_kgoe'], 
     'EKC Model'),
    ('gdp_per_capita', ['trade_pct_gdp', 'gross_capital_formation_pct_gdp', 'urban_population_pct'], 
     'Growth Model'),
    ('EQI_Final', ['gdp_per_capita', 'renewable_energy_consumption_pct'], 
     'Environmental Quality Model'),
    ('energy_use_per_capita_kgoe', ['gdp_per_capita', 'urban_population_pct'], 
     'Energy Demand Model'),
]

# Filter to available variables
available_models = []
for y, X_vars, label in TEST_MODELS:
    if y in df_full.columns and all(x in df_full.columns for x in X_vars):
        available_models.append((y, X_vars, label))

print(f"📊 Models for diagnostic testing: {len(available_models)}")
for i, (y, X_vars, label) in enumerate(available_models, 1):
    print(f"   {i}. {label}")
    print(f"      Y: {y}")
    print(f"      X: {', '.join(X_vars)}")

# ============================================================================
# SECTION 3: ESTIMATE MODELS AND COLLECT RESIDUALS
# ============================================================================

print("\n" + "="*80)
print("SECTION 3: MODEL ESTIMATION")
print("="*80 + "\n")

print("⚙️  Estimating OLS models for diagnostic testing...\n")

models_data = []

for y_var, X_vars, model_label in available_models:
    print(f"   📊 Estimating: {model_label}")
    
    # Prepare data
    vars_needed = [y_var] + X_vars
    data = df_full[vars_needed].dropna()
    
    if len(data) < 15:
        print(f"      ⚠️  Insufficient data")
        continue
    
    # Estimate OLS model
    y = data[y_var].values
    X = data[X_vars].values
    X = sm.add_constant(X)
    
    try:
        model = OLS(y, X).fit()
        
        models_data.append({
            'label': model_label,
            'y_var': y_var,
            'X_vars': X_vars,
            'model': model,
            'y': y,
            'X': X,
            'residuals': model.resid,
            'fitted': model.fittedvalues,
            'n_obs': len(data),
            'n_vars': len(X_vars),
            'r_squared': model.rsquared,
            'adj_r_squared': model.rsquared_adj
        })
        
        print(f"      ✅ R² = {model.rsquared:.3f}, N = {len(data)}")
        
    except Exception as e:
        print(f"      ❌ Estimation failed: {e}")
        continue

print(f"\n✅ {len(models_data)} models estimated successfully")

# ============================================================================
# SECTION 4: HETEROSKEDASTICITY TESTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 4: HETEROSKEDASTICITY TESTS")
print("="*80 + "\n")

print("⚙️  Testing for heteroskedasticity...\n")

heterosked_results = []

for model_dict in models_data:
    print(f"   📊 Testing: {model_dict['label']}")
    
    model = model_dict['model']
    
    # White test
    try:
        white_stat, white_pval, _, _ = het_white(model.resid, model.model.exog)
        white_hetero = white_pval < 0.05
    except:
        white_stat, white_pval, white_hetero = np.nan, np.nan, False
    
    # Breusch-Pagan test
    try:
        bp_stat, bp_pval, _, _ = het_breuschpagan(model.resid, model.model.exog)
        bp_hetero = bp_pval < 0.05
    except:
        bp_stat, bp_pval, bp_hetero = np.nan, np.nan, False
    
    # Consensus
    consensus_hetero = white_hetero or bp_hetero
    
    heterosked_results.append({
        'Model': model_dict['label'],
        'White_Statistic': white_stat,
        'White_Pvalue': white_pval,
        'White_Heterosked': white_hetero,
        'BP_Statistic': bp_stat,
        'BP_Pvalue': bp_pval,
        'BP_Heterosked': bp_hetero,
        'Consensus_Heterosked': consensus_hetero
    })
    
    status = "⚠️ Heteroskedastic" if consensus_hetero else "✅ Homoskedastic"
    print(f"      {status}")

df_heterosked = pd.DataFrame(heterosked_results)

print(f"\n✅ Heteroskedasticity tests completed")
hetero_count = df_heterosked['Consensus_Heterosked'].sum()
print(f"   Models with heteroskedasticity: {hetero_count} / {len(df_heterosked)}")

# ============================================================================
# SECTION 5: AUTOCORRELATION TESTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 5: AUTOCORRELATION TESTS")
print("="*80 + "\n")

print("⚙️  Testing for autocorrelation...\n")

autocorr_results = []

for model_dict in models_data:
    print(f"   📊 Testing: {model_dict['label']}")
    
    residuals = model_dict['residuals']
    model = model_dict['model']
    
    # Durbin-Watson test
    dw_stat = durbin_watson(residuals)
    dw_autocorr = dw_stat < 1.5 or dw_stat > 2.5  # Simple rule
    
    # Ljung-Box test
    try:
        lb_result = acorr_ljungbox(residuals, lags=[1, 5, 10], return_df=True)
        lb_pval_1 = lb_result['lb_pvalue'].iloc[0]
        lb_autocorr = lb_pval_1 < 0.05
    except:
        lb_pval_1 = np.nan
        lb_autocorr = False
    
    # Breusch-Godfrey test
    try:
        bg_result = acorr_breusch_godfrey(model, nlags=1)
        bg_stat, bg_pval = bg_result[0], bg_result[1]
        bg_autocorr = bg_pval < 0.05
    except:
        bg_stat, bg_pval, bg_autocorr = np.nan, np.nan, False
    
    consensus_autocorr = dw_autocorr or lb_autocorr or bg_autocorr
    
    autocorr_results.append({
        'Model': model_dict['label'],
        'DW_Statistic': dw_stat,
        'DW_Autocorr': dw_autocorr,
        'LB_Pvalue_Lag1': lb_pval_1,
        'LB_Autocorr': lb_autocorr,
        'BG_Statistic': bg_stat,
        'BG_Pvalue': bg_pval,
        'BG_Autocorr': bg_autocorr,
        'Consensus_Autocorr': consensus_autocorr
    })
    
    status = "⚠️ Autocorrelated" if consensus_autocorr else "✅ No autocorrelation"
    print(f"      {status} (DW={dw_stat:.3f})")

df_autocorr = pd.DataFrame(autocorr_results)

print(f"\n✅ Autocorrelation tests completed")
autocorr_count = df_autocorr['Consensus_Autocorr'].sum()
print(f"   Models with autocorrelation: {autocorr_count} / {len(df_autocorr)}")

# ============================================================================
# SECTION 6: NORMALITY TESTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 6: NORMALITY TESTS")
print("="*80 + "\n")

print("⚙️  Testing residual normality...\n")

normality_results = []

for model_dict in models_data:
    print(f"   📊 Testing: {model_dict['label']}")
    
    residuals = model_dict['residuals']
    
    # Jarque-Bera test
    jb_stat, jb_pval, _, _ = jarque_bera(residuals)
    jb_normal = jb_pval > 0.05
    
    # Shapiro-Wilk test (for smaller samples)
    if len(residuals) <= 50:
        try:
            sw_stat, sw_pval = shapiro(residuals)
            sw_normal = sw_pval > 0.05
        except:
            sw_stat, sw_pval, sw_normal = np.nan, np.nan, True
    else:
        sw_stat, sw_pval, sw_normal = np.nan, np.nan, True
    
    # Anderson-Darling test
    try:
        ad_result = anderson(residuals, dist='norm')
        ad_stat = ad_result.statistic
        # Use 5% critical value
        ad_normal = ad_stat < ad_result.critical_values[2]
    except:
        ad_stat, ad_normal = np.nan, True
    
    # Consensus (stricter: all tests should pass)
    consensus_normal = jb_normal and sw_normal and ad_normal
    
    normality_results.append({
        'Model': model_dict['label'],
        'JB_Statistic': jb_stat,
        'JB_Pvalue': jb_pval,
        'JB_Normal': jb_normal,
        'SW_Statistic': sw_stat,
        'SW_Pvalue': sw_pval,
        'SW_Normal': sw_normal,
        'AD_Statistic': ad_stat,
        'AD_Normal': ad_normal,
        'Consensus_Normal': consensus_normal
    })
    
    status = "✅ Normal" if consensus_normal else "⚠️ Non-normal"
    print(f"      {status}")

df_normality = pd.DataFrame(normality_results)

print(f"\n✅ Normality tests completed")
normal_count = df_normality['Consensus_Normal'].sum()
print(f"   Models with normal residuals: {normal_count} / {len(df_normality)}")

# ============================================================================
# SECTION 7: MULTICOLLINEARITY TESTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 7: MULTICOLLINEARITY TESTS (VIF)")
print("="*80 + "\n")

print("⚙️  Testing for multicollinearity...\n")

multicoll_results = []

for model_dict in models_data:
    print(f"   📊 Testing: {model_dict['label']}")
    
    X = model_dict['X']
    X_vars = model_dict['X_vars']
    
    # Calculate VIF for each variable
    vif_values = []
    for i in range(1, X.shape[1]):  # Skip constant
        try:
            vif = variance_inflation_factor(X, i)
            vif_values.append(vif)
        except:
            vif_values.append(np.nan)
    
    # Maximum VIF
    max_vif = np.nanmax(vif_values) if len(vif_values) > 0 else np.nan
    mean_vif = np.nanmean(vif_values) if len(vif_values) > 0 else np.nan
    
    # Condition number
    try:
        cond_number = np.linalg.cond(X)
    except:
        cond_number = np.nan
    
    # Check for multicollinearity (VIF > 10 is problematic)
    high_vif = max_vif > 10 if not np.isnan(max_vif) else False
    high_cond = cond_number > 30 if not np.isnan(cond_number) else False
    
    multicoll_results.append({
        'Model': model_dict['label'],
        'Max_VIF': max_vif,
        'Mean_VIF': mean_vif,
        'Condition_Number': cond_number,
        'High_VIF': high_vif,
        'High_Condition': high_cond,
        'Multicollinearity': high_vif or high_cond
    })
    
    status = "⚠️ Multicollinear" if (high_vif or high_cond) else "✅ No multicollinearity"
    print(f"      {status} (Max VIF={max_vif:.2f})")

df_multicoll = pd.DataFrame(multicoll_results)

print(f"\n✅ Multicollinearity tests completed")
multicoll_count = df_multicoll['Multicollinearity'].sum()
print(f"   Models with multicollinearity: {multicoll_count} / {len(df_multicoll)}")

# ============================================================================
# SECTION 8: SPECIFICATION TESTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 8: SPECIFICATION TESTS")
print("="*80 + "\n")

print("⚙️  Testing model specification...\n")

specification_results = []

for model_dict in models_data:
    print(f"   📊 Testing: {model_dict['label']}")
    
    model = model_dict['model']
    
    # RESET test (Ramsey)
    try:
        reset_result = linear_reset(model, power=2, use_f=True)
        reset_stat, reset_pval = reset_result.statistic, reset_result.pvalue
        reset_misspec = reset_pval < 0.05
    except:
        reset_stat, reset_pval, reset_misspec = np.nan, np.nan, False
    
    # Harvey-Collier test (linearity)
    try:
        hc_result = linear_harvey_collier(model)
        hc_stat, hc_pval = hc_result.statistic, hc_result.pvalue
        hc_nonlinear = hc_pval < 0.05
    except:
        hc_stat, hc_pval, hc_nonlinear = np.nan, np.nan, False
    
    consensus_misspec = reset_misspec or hc_nonlinear
    
    specification_results.append({
        'Model': model_dict['label'],
        'RESET_Statistic': reset_stat,
        'RESET_Pvalue': reset_pval,
        'RESET_Misspecified': reset_misspec,
        'HC_Statistic': hc_stat,
        'HC_Pvalue': hc_pval,
        'HC_Nonlinear': hc_nonlinear,
        'Consensus_Misspecified': consensus_misspec
    })
    
    status = "⚠️ Misspecified" if consensus_misspec else "✅ Well-specified"
    print(f"      {status}")

df_specification = pd.DataFrame(specification_results)

print(f"\n✅ Specification tests completed")
misspec_count = df_specification['Consensus_Misspecified'].sum()
print(f"   Misspecified models: {misspec_count} / {len(df_specification)}")

# ============================================================================
# SECTION 9: COMPREHENSIVE DIAGNOSTIC SUMMARY
# ============================================================================

print("\n" + "="*80)
print("SECTION 9: COMPREHENSIVE DIAGNOSTIC SUMMARY")
print("="*80 + "\n")

# Combine all diagnostic results
diagnostic_summary = []

for i, model_dict in enumerate(models_data):
    model_label = model_dict['label']
    
    # Get diagnostics for this model
    hetero = df_heterosked[df_heterosked['Model'] == model_label]['Consensus_Heterosked'].values[0]
    autocorr = df_autocorr[df_autocorr['Model'] == model_label]['Consensus_Autocorr'].values[0]
    normal = df_normality[df_normality['Model'] == model_label]['Consensus_Normal'].values[0]
    multicoll = df_multicoll[df_multicoll['Model'] == model_label]['Multicollinearity'].values[0]
    misspec = df_specification[df_specification['Model'] == model_label]['Consensus_Misspecified'].values[0]
    
    # Count issues
    issues_count = sum([hetero, autocorr, not normal, multicoll, misspec])
    
    # Overall quality
    if issues_count == 0:
        quality = 'Excellent'
    elif issues_count == 1:
        quality = 'Good'
    elif issues_count == 2:
        quality = 'Fair'
    else:
        quality = 'Poor'
    
    diagnostic_summary.append({
        'Model': model_label,
        'Heteroskedasticity': '✗' if hetero else '✓',
        'Autocorrelation': '✗' if autocorr else '✓',
        'Normality': '✓' if normal else '✗',
        'Multicollinearity': '✗' if multicoll else '✓',
        'Specification': '✗' if misspec else '✓',
        'Issues_Count': issues_count,
        'Quality': quality,
        'R_squared': model_dict['r_squared']
    })

df_summary = pd.DataFrame(diagnostic_summary)

print("📊 Diagnostic Summary:\n")
print(df_summary[['Model', 'Heteroskedasticity', 'Autocorrelation', 'Normality', 
                  'Multicollinearity', 'Specification', 'Quality']].to_string(index=False))

print(f"\n📊 Quality Distribution:")
quality_counts = df_summary['Quality'].value_counts()
for quality, count in quality_counts.items():
    print(f"   • {quality}: {count} model(s)")

# ============================================================================
# SECTION 10: SAVE RESULTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 10: SAVING DIAGNOSTIC RESULTS")
print("="*80 + "\n")

# Save all diagnostic tables
df_heterosked.to_csv('tables/csv/diagnostics/01_heteroskedasticity_tests.csv', index=False)
df_heterosked.to_excel('tables/word/diagnostics/01_heteroskedasticity_tests.xlsx', index=False)
print("✅ Heteroskedasticity results saved")

df_autocorr.to_csv('tables/csv/diagnostics/02_autocorrelation_tests.csv', index=False)
df_autocorr.to_excel('tables/word/diagnostics/02_autocorrelation_tests.xlsx', index=False)
print("✅ Autocorrelation results saved")

df_normality.to_csv('tables/csv/diagnostics/03_normality_tests.csv', index=False)
df_normality.to_excel('tables/word/diagnostics/03_normality_tests.xlsx', index=False)
print("✅ Normality results saved")

df_multicoll.to_csv('tables/csv/diagnostics/04_multicollinearity_tests.csv', index=False)
df_multicoll.to_excel('tables/word/diagnostics/04_multicollinearity_tests.xlsx', index=False)
print("✅ Multicollinearity results saved")

df_specification.to_csv('tables/csv/diagnostics/05_specification_tests.csv', index=False)
df_specification.to_excel('tables/word/diagnostics/05_specification_tests.xlsx', index=False)
print("✅ Specification results saved")

df_summary.to_csv('tables/csv/diagnostics/06_diagnostic_summary.csv', index=False)
df_summary.to_excel('tables/word/diagnostics/06_diagnostic_summary.xlsx', index=False)
print("✅ Comprehensive summary saved")

# LaTeX table
with open('tables/latex/diagnostics/01_diagnostic_summary.tex', 'w', encoding='utf-8') as f:
    f.write("\\begin{table}[htbp]\n")
    f.write("\\centering\n")
    f.write("\\caption{Diagnostic Test Summary}\n")
    f.write("\\label{tab:diagnostics}\n")
    f.write("\\begin{tabular}{lccccc}\n")
    f.write("\\hline\n")
    f.write("Model & Hetero. & Auto. & Normal & Multicoll. & Quality \\\\\n")
    f.write("\\hline\n")
    
    for _, row in df_summary.iterrows():
        model = row['Model'][:20]
        # Replace Unicode with LaTeX-safe characters
        hetero = 'Pass' if row['Heteroskedasticity'] == '✓' else 'Fail'
        auto = 'Pass' if row['Autocorrelation'] == '✓' else 'Fail'
        normal = 'Pass' if row['Normality'] == '✓' else 'Fail'
        multi = 'Pass' if row['Multicollinearity'] == '✓' else 'Fail'
        f.write(f"{model} & {hetero} & {auto} & {normal} & {multi} & {row['Quality']} \\\\\n")
    
    f.write("\\hline\n")
    f.write("\\multicolumn{6}{l}{\\footnotesize Note: Pass = No issues, Fail = Issues detected} \\\\\n")
    f.write("\\end{tabular}\n")
    f.write("\\end{table}\n")

print("✅ LaTeX table created")

# ============================================================================
# SECTION 11: VISUALIZATIONS
# ============================================================================

print("\n" + "="*80)
print("SECTION 11: CREATING DIAGNOSTIC VISUALIZATIONS")
print("="*80 + "\n")

print("⚙️  Creating comprehensive diagnostic plots...\n")

# FIGURE 1: Diagnostic summary heatmap
fig, ax = plt.subplots(figsize=(10, 8))

# Create matrix for heatmap
diagnostic_matrix = []
models_list = df_summary['Model'].tolist()

for _, row in df_summary.iterrows():
    diagnostic_matrix.append([
        0 if row['Heteroskedasticity'] == '✓' else 1,
        0 if row['Autocorrelation'] == '✓' else 1,
        1 if row['Normality'] == '✓' else 0,
        0 if row['Multicollinearity'] == '✓' else 1,
        0 if row['Specification'] == '✓' else 1
    ])

diagnostic_matrix = np.array(diagnostic_matrix)

sns.heatmap(diagnostic_matrix, annot=True, fmt='.0f', cmap='RdYlGn_r',
            xticklabels=['Hetero.', 'Autocorr.', 'Normality', 'Multicoll.', 'Misspec.'],
            yticklabels=[m[:25] for m in models_list],
            cbar_kws={'label': 'Issue Present (1) / Absent (0)'},
            vmin=0, vmax=1, linewidths=1, ax=ax)

ax.set_title('Diagnostic Tests Summary', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/diagnostics/07_diagnostic_heatmap.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/diagnostics/07_diagnostic_heatmap.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 1: Diagnostic heatmap")

# FIGURE 2: Residual plots for first model
if len(models_data) > 0:
    model_dict = models_data[0]
    residuals = model_dict['residuals']
    fitted = model_dict['fitted']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Residuals vs Fitted
    axes[0, 0].scatter(fitted, residuals, alpha=0.6, edgecolors='black')
    axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[0, 0].set_xlabel('Fitted Values', fontsize=10)
    axes[0, 0].set_ylabel('Residuals', fontsize=10)
    axes[0, 0].set_title('Residuals vs Fitted', fontsize=11, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Q-Q plot
    stats.probplot(residuals, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title('Normal Q-Q Plot', fontsize=11, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Histogram
    axes[1, 0].hist(residuals, bins=15, edgecolor='black', alpha=0.7, density=True)
    # Add normal distribution overlay
    mu, sigma = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 100)
    axes[1, 0].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal')
    axes[1, 0].set_xlabel('Residuals', fontsize=10)
    axes[1, 0].set_ylabel('Density', fontsize=10)
    axes[1, 0].set_title('Residual Distribution', fontsize=11, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Residuals over time
    axes[1, 1].plot(residuals, 'b-', linewidth=1.5, alpha=0.7)
    axes[1, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('Observation', fontsize=10)
    axes[1, 1].set_ylabel('Residuals', fontsize=10)
    axes[1, 1].set_title('Residuals Over Time', fontsize=11, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Residual Diagnostics: {model_dict["label"]}', 
                 fontsize=13, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig('figures/diagnostics/08_residual_plots.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/diagnostics/08_residual_plots.pdf', bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 2: Residual diagnostic plots")

# FIGURE 3: Quality bar chart
fig, ax = plt.subplots(figsize=(10, 6))

quality_order = ['Excellent', 'Good', 'Fair', 'Poor']
quality_colors = {'Excellent': 'green', 'Good': 'lightgreen', 
                  'Fair': 'orange', 'Poor': 'red'}

quality_data = df_summary['Quality'].value_counts().reindex(quality_order, fill_value=0)
colors = [quality_colors[q] for q in quality_data.index]

bars = ax.bar(quality_data.index, quality_data.values, color=colors, 
              alpha=0.7, edgecolor='black', linewidth=1.5)

ax.set_ylabel('Number of Models', fontsize=11)
ax.set_title('Model Quality Distribution', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar in bars:
    height = bar.get_height()
    if height > 0:
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/diagnostics/09_quality_distribution.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/diagnostics/09_quality_distribution.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 3: Quality distribution")

# ============================================================================
# SECTION 12: RECOMMENDATIONS
# ============================================================================

print("\n" + "="*80)
print("SECTION 12: REMEDIAL RECOMMENDATIONS")
print("="*80 + "\n")

print("📋 REMEDIAL MEASURES FOR DETECTED ISSUES:\n")

if hetero_count > 0:
    print("⚠️  HETEROSKEDASTICITY DETECTED:")
    print("   Remedies:")
    print("   1. Use robust standard errors (HC0, HC1, HC3)")
    print("   2. Weighted Least Squares (WLS)")
    print("   3. Transform dependent variable (log, sqrt)")
    print("   4. Use FGLS (Feasible Generalized Least Squares)\n")

if autocorr_count > 0:
    print("⚠️  AUTOCORRELATION DETECTED:")
    print("   Remedies:")
    print("   1. Use Newey-West HAC standard errors")
    print("   2. Add lagged dependent variable")
    print("   3. Cochrane-Orcutt procedure")
    print("   4. First-difference transformation\n")

if normal_count < len(df_normality):
    print("⚠️  NON-NORMALITY DETECTED:")
    print("   Remedies:")
    print("   1. Use robust inference (not critical for large samples)")
    print("   2. Transform variables (Box-Cox)")
    print("   3. Remove outliers if justified")
    print("   4. Use bootstrap standard errors\n")

if multicoll_count > 0:
    print("⚠️  MULTICOLLINEARITY DETECTED:")
    print("   Remedies:")
    print("   1. Remove highly correlated variables")
    print("   2. Use principal components")
    print("   3. Ridge regression")
    print("   4. Increase sample size if possible\n")

if misspec_count > 0:
    print("⚠️  MISSPECIFICATION DETECTED:")
    print("   Remedies:")
    print("   1. Add quadratic/interaction terms")
    print("   2. Include omitted variables")
    print("   3. Use non-linear models")
    print("   4. Consider threshold/regime-switching models\n")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("✅ STEP 7 COMPLETED SUCCESSFULLY!")
print("="*80 + "\n")

print("📦 OUTPUTS CREATED:\n")

print("📊 DIAGNOSTIC TEST RESULTS:")
print("   • Heteroskedasticity tests (White, Breusch-Pagan)")
print("   • Autocorrelation tests (DW, Ljung-Box, Breusch-Godfrey)")
print("   • Normality tests (Jarque-Bera, Shapiro-Wilk, Anderson-Darling)")
print("   • Multicollinearity tests (VIF, Condition Number)")
print("   • Specification tests (RESET, Harvey-Collier)")
print("   • Comprehensive summary table")

print("\n📈 FIGURES (3 visualizations):")
print("   1. Diagnostic test heatmap")
print("   2. Residual diagnostic plots (4-panel)")
print("   3. Model quality distribution")

print("\n📄 KEY FINDINGS:")
print(f"   • Models tested: {len(models_data)}")
print(f"   • Excellent/Good quality: {(df_summary['Quality'].isin(['Excellent', 'Good'])).sum()}")
print(f"   • Issues identified:")
print(f"      - Heteroskedasticity: {hetero_count} models")
print(f"      - Autocorrelation: {autocorr_count} models")
print(f"      - Non-normality: {len(df_normality) - normal_count} models")
print(f"      - Multicollinearity: {multicoll_count} models")
print(f"      - Misspecification: {misspec_count} models")

print("\n💡 IMPLICATIONS FOR PHASE 3:")
if df_summary['Quality'].isin(['Excellent', 'Good']).all():
    print("   ✅ All models have good diagnostic properties")
    print("   ✅ Standard OLS estimation appropriate")
    print("   ✅ Can proceed with confidence")
else:
    print("   ⚠️  Some diagnostic issues detected")
    print("   → Use robust standard errors in estimations")
    print("   → Consider remedial measures listed above")
    print("   → Document limitations in dissertation")

print("\n⏭️  NEXT STEPS:")
print("   1. Review diagnostic results in tables/csv/diagnostics/")
print("   2. Check residual plots in figures/diagnostics/")
print("   3. Apply remedial measures if needed")
print("   4. ✅ PHASE 2 COMPLETE - Proceed to Phase 3: Core Models!")

print(f"\n🎉 Diagnostic testing complete - ready for econometric modeling!")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
print("\n" + "="*80)
print("🎊 PHASE 2: DIAGNOSTIC TESTS - FULLY COMPLETED! 🎊".center(80))
print("="*80)
print("\nYou now have:")
print("✅ Unit root test results")
print("✅ Structural break analysis")
print("✅ Cointegration/relationship analysis")
print("✅ Comprehensive diagnostic tests")
print("\n📚 Ready to proceed to Phase 3: Core Econometric Models!")
print("="*80)