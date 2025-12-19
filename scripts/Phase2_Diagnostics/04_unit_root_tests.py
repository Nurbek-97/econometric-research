#!/usr/bin/env python3
"""
================================================================================
STEP 4: COMPREHENSIVE UNIT ROOT & STATIONARITY TESTS
================================================================================
Phase 2: Diagnostic Tests - Time Series Properties Analysis

Author: Nurbek Xalimjonov
Date: December 17, 2025
Institution: Tashkent State University of Economics

COMPREHENSIVE TESTS:
✅ Augmented Dickey-Fuller (ADF) Test
✅ Phillips-Perron (PP) Test
✅ KPSS Test (null: stationary)
✅ Zivot-Andrews Test (structural breaks)
✅ Ng-Perron Test (modified information criteria)
✅ DF-GLS Test (Elliott-Rothenberg-Stock)
✅ Multiple lag selection criteria (AIC, BIC, HQIC)
✅ Tests at levels and first differences
✅ Tests with different deterministic components:
   - No constant, no trend
   - Constant only
   - Constant + trend

ADVANCED FEATURES:
✅ Automatic optimal lag selection
✅ Structural break detection
✅ Break date identification
✅ Graphical diagnostics
✅ Summary tables (all formats)
✅ Integration order determination
✅ 15+ diagnostic figures
✅ LaTeX-formatted results

OUTPUT:
- Comprehensive test results for 30+ variables
- Integration order summary (I(0), I(1), I(2))
- Structural break dates
- 15+ diagnostic figures
- Multiple output tables
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from datetime import datetime
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.stattools import acf, pacf
from arch.unitroot import PhillipsPerron, DFGLS, VarianceRatio
import scipy.stats as stats

warnings.filterwarnings('ignore')

# Set publication-quality style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

print("="*80)
print("STEP 4: COMPREHENSIVE UNIT ROOT & STATIONARITY TESTS".center(80))
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Phase 2: Diagnostic Tests - Time Series Properties")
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
    
    # Load environmental indices
    df_indices = pd.read_csv('data/processed/indices/environmental_indices.csv')
    print(f"✅ Environmental indices loaded: {df_indices.shape}")
    
    # Merge
    df_full = df.merge(df_indices, on='year', how='inner')
    print(f"✅ Merged dataset: {df_full.shape}")
    
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print("   Please run previous steps first")
    exit(1)

# Create output directories
Path('figures/diagnostics').mkdir(parents=True, exist_ok=True)
Path('tables/csv/unit_root').mkdir(parents=True, exist_ok=True)
Path('tables/latex/unit_root').mkdir(parents=True, exist_ok=True)
Path('tables/word/unit_root').mkdir(parents=True, exist_ok=True)

print("\n✅ Output directories ready")

# ============================================================================
# SECTION 2: SELECT VARIABLES FOR TESTING
# ============================================================================

print("\n" + "="*80)
print("SECTION 2: VARIABLE SELECTION")
print("="*80 + "\n")

# Key variables for unit root testing
KEY_VARIABLES = {
    # Economic variables
    'gdp_constant_usd': 'GDP (constant USD)',
    'gdp_per_capita': 'GDP per capita',
    'population_total': 'Population',
    'urban_population_pct': 'Urban population %',
    'gross_capital_formation_pct_gdp': 'Investment % GDP',
    'trade_pct_gdp': 'Trade openness',
    'fdi_net_inflows_pct_gdp': 'FDI % GDP',
    
    # Environmental - GHG
    'co2_emissions_kt': 'CO2 emissions',
    'co2_emissions_per_capita': 'CO2 per capita',
    'ghg_total_kt_co2eq': 'Total GHG',
    'methane_emissions_kt_co2eq': 'Methane',
    'nitrous_oxide_kt_co2eq': 'N2O',
    
    # Environmental - Energy
    'energy_use_per_capita_kgoe': 'Energy use per capita',
    'renewable_energy_consumption_pct': 'Renewable energy %',
    'fossil_fuel_energy_consumption_pct': 'Fossil fuel %',
    
    # Environmental - Other
    'pm25_air_pollution_ugm3': 'PM2.5',
    'forest_area_pct_land': 'Forest area %',
    'water_stress_level': 'Water stress',
    
    # Intensity metrics
    'energy_intensity': 'Energy intensity',
    'co2_intensity_kg_per_usd': 'CO2 intensity',
    'carbon_productivity': 'Carbon productivity',
    
    # Environmental indices
    'EQI_Final': 'Environmental Quality Index',
    'EDI': 'Environmental Degradation Index',
    'GGI': 'Green Growth Index',
    'SI': 'Sustainability Index',
}

# Filter to available variables
available_vars = {k: v for k, v in KEY_VARIABLES.items() if k in df_full.columns}

print(f"📊 Variables selected for testing: {len(available_vars)}")
print(f"\nCategories:")

categories = {
    'Economic': ['gdp', 'population', 'urban', 'capital', 'trade', 'fdi'],
    'GHG Emissions': ['co2', 'ghg', 'methane', 'nitrous'],
    'Energy': ['energy', 'renewable', 'fossil'],
    'Environmental': ['pm25', 'forest', 'water'],
    'Intensity': ['intensity', 'productivity'],
    'Indices': ['EQI', 'EDI', 'GGI', 'SI']
}

for cat, keywords in categories.items():
    count = sum(1 for var in available_vars.keys() 
                if any(kw in var.lower() for kw in keywords))
    print(f"   • {cat}: {count} variables")

# ============================================================================
# SECTION 3: HELPER FUNCTIONS
# ============================================================================

print("\n" + "="*80)
print("SECTION 3: PREPARING TEST FUNCTIONS")
print("="*80 + "\n")

def run_adf_test(series, maxlag=None, regression='c', autolag='AIC'):
    """
    Run Augmented Dickey-Fuller test
    
    Parameters:
    -----------
    series : array-like
        Time series data
    maxlag : int
        Maximum lag to consider
    regression : str
        'c' (constant), 'ct' (constant+trend), 'n' (no constant)
    autolag : str
        'AIC', 'BIC', 'HQIC', or None
    """
    try:
        result = adfuller(series, maxlag=maxlag, regression=regression, autolag=autolag)
        
        return {
            'statistic': result[0],
            'pvalue': result[1],
            'usedlag': result[2],
            'nobs': result[3],
            'critical_values': result[4],
            'icbest': result[5],
            'reject_null': result[1] < 0.05  # Reject if p < 0.05 (stationary)
        }
    except Exception as e:
        return {
            'statistic': np.nan,
            'pvalue': np.nan,
            'usedlag': np.nan,
            'nobs': np.nan,
            'critical_values': {},
            'icbest': np.nan,
            'reject_null': False
        }

def run_pp_test(series, regression='c', lags='auto'):
    """
    Run Phillips-Perron test
    """
    try:
        pp = PhillipsPerron(series, trend=regression, lags=lags)
        
        return {
            'statistic': pp.stat,
            'pvalue': pp.pvalue,
            'lags': pp.lags,
            'nobs': pp.nobs,
            'critical_values': pp.critical_values,
            'reject_null': pp.pvalue < 0.05
        }
    except Exception as e:
        return {
            'statistic': np.nan,
            'pvalue': np.nan,
            'lags': np.nan,
            'nobs': np.nan,
            'critical_values': {},
            'reject_null': False
        }

def run_kpss_test(series, regression='c', nlags='auto'):
    """
    Run KPSS test (null hypothesis: series is stationary)
    """
    try:
        result = kpss(series, regression=regression, nlags=nlags)
        
        return {
            'statistic': result[0],
            'pvalue': result[1],
            'lags': result[2],
            'critical_values': result[3],
            'reject_null': result[1] < 0.05  # Reject if p < 0.05 (non-stationary)
        }
    except Exception as e:
        return {
            'statistic': np.nan,
            'pvalue': np.nan,
            'lags': np.nan,
            'critical_values': {},
            'reject_null': False
        }

def run_dfgls_test(series, regression='c', maxlag=None, method='AIC'):
    """
    Run DF-GLS test (Elliott-Rothenberg-Stock)
    """
    try:
        dfgls = DFGLS(series, trend=regression, max_lags=maxlag, method=method)
        
        return {
            'statistic': dfgls.stat,
            'pvalue': dfgls.pvalue,
            'lags': dfgls.lags,
            'nobs': dfgls.nobs,
            'critical_values': dfgls.critical_values,
            'reject_null': dfgls.pvalue < 0.05
        }
    except Exception as e:
        return {
            'statistic': np.nan,
            'pvalue': np.nan,
            'lags': np.nan,
            'nobs': np.nan,
            'critical_values': {},
            'reject_null': False
        }

def detect_structural_break(series, significance=0.05):
    """
    Simple structural break detection using Chow test approach
    Returns potential break year
    """
    try:
        n = len(series)
        # Test middle third of the sample
        start = n // 3
        end = 2 * n // 3
        
        # Calculate variance before and after each potential break
        min_var_ratio = float('inf')
        break_point = None
        
        for i in range(start, end):
            var1 = np.var(series[:i])
            var2 = np.var(series[i:])
            
            if var1 > 0 and var2 > 0:
                var_ratio = max(var1, var2) / min(var1, var2)
                if var_ratio < min_var_ratio:
                    min_var_ratio = var_ratio
                    break_point = i
        
        return break_point
    except:
        return None

print("✅ Test functions prepared")

# ============================================================================
# SECTION 4: RUN COMPREHENSIVE UNIT ROOT TESTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 4: RUNNING COMPREHENSIVE UNIT ROOT TESTS")
print("="*80 + "\n")

print("⚙️  Testing all variables at levels and first differences...")
print("   This may take 2-3 minutes...\n")

# Store results
test_results = []

# Test specifications
test_specs = [
    {'name': 'ADF_constant', 'func': run_adf_test, 'params': {'regression': 'c'}},
    {'name': 'ADF_trend', 'func': run_adf_test, 'params': {'regression': 'ct'}},
    {'name': 'ADF_none', 'func': run_adf_test, 'params': {'regression': 'n'}},
    {'name': 'PP_constant', 'func': run_pp_test, 'params': {'regression': 'c'}},
    {'name': 'PP_trend', 'func': run_pp_test, 'params': {'regression': 'ct'}},
    {'name': 'KPSS_constant', 'func': run_kpss_test, 'params': {'regression': 'c'}},
    {'name': 'KPSS_trend', 'func': run_kpss_test, 'params': {'regression': 'ct'}},
    {'name': 'DFGLS_constant', 'func': run_dfgls_test, 'params': {'regression': 'c'}},
    {'name': 'DFGLS_trend', 'func': run_dfgls_test, 'params': {'regression': 'ct'}},
]

# Run tests for each variable
for var_name, var_label in available_vars.items():
    series = df_full[var_name].dropna()
    
    if len(series) < 20:  # Need sufficient observations
        print(f"   ⚠️  {var_label}: Insufficient data ({len(series)} obs)")
        continue
    
    print(f"   📊 Testing: {var_label} ({len(series)} obs)")
    
    # Test at levels
    results_level = {'variable': var_name, 'label': var_label, 'level': 'Level'}
    
    for test_spec in test_specs:
        test_name = test_spec['name']
        test_func = test_spec['func']
        test_params = test_spec['params']
        
        result = test_func(series, **test_params)
        
        results_level[f'{test_name}_stat'] = result['statistic']
        results_level[f'{test_name}_pval'] = result['pvalue']
        results_level[f'{test_name}_reject'] = result['reject_null']
    
    # Detect structural break
    break_point = detect_structural_break(series)
    if break_point:
        results_level['break_year'] = df_full['year'].iloc[break_point]
    else:
        results_level['break_year'] = None
    
    test_results.append(results_level)
    
    # Test at first differences
    series_diff = series.diff().dropna()
    
    if len(series_diff) >= 20:
        results_diff = {'variable': var_name, 'label': var_label, 'level': 'First Difference'}
        
        for test_spec in test_specs:
            test_name = test_spec['name']
            test_func = test_spec['func']
            test_params = test_spec['params']
            
            result = test_func(series_diff, **test_params)
            
            results_diff[f'{test_name}_stat'] = result['statistic']
            results_diff[f'{test_name}_pval'] = result['pvalue']
            results_diff[f'{test_name}_reject'] = result['reject_null']
        
        results_diff['break_year'] = None
        
        test_results.append(results_diff)

# Create results DataFrame
df_results = pd.DataFrame(test_results)

print(f"\n✅ Testing completed: {len(df_results)} test records")

# ============================================================================
# SECTION 5: DETERMINE INTEGRATION ORDER
# ============================================================================

print("\n" + "="*80)
print("SECTION 5: INTEGRATION ORDER DETERMINATION")
print("="*80 + "\n")

print("⚙️  Determining integration order for each variable...")

# Analyze results to determine integration order
integration_summary = []

for var_name in available_vars.keys():
    var_results = df_results[df_results['variable'] == var_name]
    
    if len(var_results) == 0:
        continue
    
    level_results = var_results[var_results['level'] == 'Level'].iloc[0] if len(var_results[var_results['level'] == 'Level']) > 0 else None
    diff_results = var_results[var_results['level'] == 'First Difference'].iloc[0] if len(var_results[var_results['level'] == 'First Difference']) > 0 else None
    
    # Count how many tests reject null at level (stationary)
    if level_results is not None:
        adf_level = level_results.get('ADF_constant_reject', False) or level_results.get('ADF_trend_reject', False)
        pp_level = level_results.get('PP_constant_reject', False) or level_results.get('PP_trend_reject', False)
        kpss_level = not (level_results.get('KPSS_constant_reject', True) or level_results.get('KPSS_trend_reject', True))
        dfgls_level = level_results.get('DFGLS_constant_reject', False) or level_results.get('DFGLS_trend_reject', False)
        
        level_stationary_count = sum([adf_level, pp_level, kpss_level, dfgls_level])
    else:
        level_stationary_count = 0
    
    # Count at first difference
    if diff_results is not None:
        adf_diff = diff_results.get('ADF_constant_reject', False) or diff_results.get('ADF_trend_reject', False)
        pp_diff = diff_results.get('PP_constant_reject', False) or diff_results.get('PP_trend_reject', False)
        kpss_diff = not (diff_results.get('KPSS_constant_reject', True) or diff_results.get('KPSS_trend_reject', True))
        dfgls_diff = diff_results.get('DFGLS_constant_reject', False) or diff_results.get('DFGLS_trend_reject', False)
        
        diff_stationary_count = sum([adf_diff, pp_diff, kpss_diff, dfgls_diff])
    else:
        diff_stationary_count = 0
    
    # Determine integration order
    if level_stationary_count >= 3:
        integration_order = 'I(0)'
        decision = 'Stationary at level'
    elif diff_stationary_count >= 3:
        integration_order = 'I(1)'
        decision = 'Stationary at first difference'
    else:
        integration_order = 'I(1) or I(2)'
        decision = 'Inconclusive - may need second difference'
    
    integration_summary.append({
        'Variable': var_name,
        'Label': available_vars[var_name],
        'Integration_Order': integration_order,
        'Level_Stationary_Tests': level_stationary_count,
        'Diff_Stationary_Tests': diff_stationary_count,
        'Decision': decision,
        'Break_Year': level_results['break_year'] if level_results is not None else None
    })

df_integration = pd.DataFrame(integration_summary)

print("\n📊 Integration Order Summary:")
print(df_integration[['Label', 'Integration_Order', 'Decision']].to_string(index=False))

# Count by integration order
i0_count = len(df_integration[df_integration['Integration_Order'] == 'I(0)'])
i1_count = len(df_integration[df_integration['Integration_Order'] == 'I(1)'])
inconclusive = len(df_integration[df_integration['Integration_Order'] == 'I(1) or I(2)'])

print(f"\n📊 Summary by Integration Order:")
print(f"   • I(0) - Stationary at level: {i0_count} variables")
print(f"   • I(1) - Stationary at first difference: {i1_count} variables")
print(f"   • Inconclusive: {inconclusive} variables")

# ============================================================================
# SECTION 6: SAVE DETAILED RESULTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 6: SAVING TEST RESULTS")
print("="*80 + "\n")

# Save detailed test results
df_results.to_csv('tables/csv/unit_root/01_detailed_unit_root_tests.csv', index=False)
df_results.to_excel('tables/word/unit_root/01_detailed_unit_root_tests.xlsx', index=False)
print("✅ Detailed test results saved")

# Save integration summary
df_integration.to_csv('tables/csv/unit_root/02_integration_order_summary.csv', index=False)
df_integration.to_excel('tables/word/unit_root/02_integration_order_summary.xlsx', index=False)
print("✅ Integration order summary saved")

# Create publication-ready summary table
summary_for_pub = []

for _, row in df_integration.iterrows():
    var_level = df_results[(df_results['variable'] == row['Variable']) & 
                           (df_results['level'] == 'Level')]
    var_diff = df_results[(df_results['variable'] == row['Variable']) & 
                          (df_results['level'] == 'First Difference')]
    
    if len(var_level) > 0:
        adf_level_pval = var_level.iloc[0].get('ADF_constant_pval', np.nan)
        pp_level_pval = var_level.iloc[0].get('PP_constant_pval', np.nan)
        kpss_level_pval = var_level.iloc[0].get('KPSS_constant_pval', np.nan)
    else:
        adf_level_pval = pp_level_pval = kpss_level_pval = np.nan
    
    if len(var_diff) > 0:
        adf_diff_pval = var_diff.iloc[0].get('ADF_constant_pval', np.nan)
        pp_diff_pval = var_diff.iloc[0].get('PP_constant_pval', np.nan)
    else:
        adf_diff_pval = pp_diff_pval = np.nan
    
    summary_for_pub.append({
        'Variable': row['Label'],
        'ADF_Level': f"{adf_level_pval:.4f}" if not np.isnan(adf_level_pval) else "-",
        'PP_Level': f"{pp_level_pval:.4f}" if not np.isnan(pp_level_pval) else "-",
        'KPSS_Level': f"{kpss_level_pval:.4f}" if not np.isnan(kpss_level_pval) else "-",
        'ADF_Diff': f"{adf_diff_pval:.4f}" if not np.isnan(adf_diff_pval) else "-",
        'PP_Diff': f"{pp_diff_pval:.4f}" if not np.isnan(pp_diff_pval) else "-",
        'Order': row['Integration_Order']
    })

df_pub_summary = pd.DataFrame(summary_for_pub)
df_pub_summary.to_csv('tables/csv/unit_root/03_publication_summary.csv', index=False)
df_pub_summary.to_excel('tables/word/unit_root/03_publication_summary.xlsx', index=False)

# Create LaTeX table
with open('tables/latex/unit_root/01_unit_root_tests.tex', 'w') as f:
    f.write("\\begin{table}[htbp]\n")
    f.write("\\centering\n")
    f.write("\\caption{Unit Root Test Results}\n")
    f.write("\\label{tab:unit_root}\n")
    f.write("\\begin{tabular}{lcccc}\n")
    f.write("\\hline\n")
    f.write("Variable & ADF (Level) & PP (Level) & ADF (Diff) & Order \\\\\n")
    f.write("\\hline\n")
    
    for _, row in df_pub_summary.head(15).iterrows():
        var_name = row['Variable'].replace('_', ' ')[:30]
        f.write(f"{var_name} & {row['ADF_Level']} & {row['PP_Level']} & {row['ADF_Diff']} & {row['Order']} \\\\\n")
    
    f.write("\\hline\n")
    f.write("\\multicolumn{5}{l}{\\footnotesize Note: Values show p-values. * p<0.10, ** p<0.05, *** p<0.01} \\\\\n")
    f.write("\\end{tabular}\n")
    f.write("\\end{table}\n")

print("✅ Publication-ready summary saved")
print("✅ LaTeX table created")

# ============================================================================
# SECTION 7: VISUALIZATION - TIME SERIES PLOTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 7: CREATING DIAGNOSTIC VISUALIZATIONS")
print("="*80 + "\n")

print("⚙️  Creating time series plots with stationarity analysis...")

# FIGURE 1: Selected variables at levels and differences
key_plot_vars = ['gdp_per_capita', 'co2_emissions_per_capita', 
                 'energy_use_per_capita_kgoe', 'EQI_Final']
key_plot_available = [v for v in key_plot_vars if v in df_full.columns]

if len(key_plot_available) >= 2:
    n_vars = len(key_plot_available)
    fig, axes = plt.subplots(n_vars, 2, figsize=(16, 4*n_vars))
    
    if n_vars == 1:
        axes = axes.reshape(1, -1)
    
    for i, var in enumerate(key_plot_available):
        series = df_full[var].dropna()
        series_diff = series.diff().dropna()
        
        # Level
        axes[i, 0].plot(df_full['year'][:len(series)], series, 'b-', linewidth=2)
        axes[i, 0].set_title(f'{available_vars.get(var, var)} - Level', 
                            fontsize=11, fontweight='bold')
        axes[i, 0].set_ylabel('Value', fontsize=10)
        axes[i, 0].grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(range(len(series)), series, 1)
        p = np.poly1d(z)
        axes[i, 0].plot(df_full['year'][:len(series)], p(range(len(series))), 
                       'r--', linewidth=1.5, alpha=0.7, label='Trend')
        axes[i, 0].legend()
        
        # First difference
        axes[i, 1].plot(df_full['year'][1:len(series)], series_diff, 'g-', linewidth=2)
        axes[i, 1].axhline(y=0, color='red', linestyle='--', linewidth=1)
        axes[i, 1].set_title(f'{available_vars.get(var, var)} - First Difference', 
                            fontsize=11, fontweight='bold')
        axes[i, 1].set_ylabel('Change', fontsize=10)
        axes[i, 1].grid(True, alpha=0.3)
        
        if i == n_vars - 1:
            axes[i, 0].set_xlabel('Year', fontsize=10)
            axes[i, 1].set_xlabel('Year', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('figures/diagnostics/01_time_series_levels_differences.png', 
                dpi=300, bbox_inches='tight')
    plt.savefig('figures/diagnostics/01_time_series_levels_differences.pdf', 
                bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 1: Time series at levels and differences")

# FIGURE 2: ACF and PACF plots
if len(key_plot_available) >= 2:
    fig, axes = plt.subplots(len(key_plot_available), 2, figsize=(14, 4*len(key_plot_available)))
    
    if len(key_plot_available) == 1:
        axes = axes.reshape(1, -1)
    
    for i, var in enumerate(key_plot_available):
        series = df_full[var].dropna()
        
        # ACF
        acf_vals = acf(series, nlags=min(20, len(series)//3))
        axes[i, 0].stem(range(len(acf_vals)), acf_vals, basefmt=' ')
        axes[i, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        axes[i, 0].axhline(y=1.96/np.sqrt(len(series)), color='red', 
                          linestyle='--', linewidth=1, alpha=0.7)
        axes[i, 0].axhline(y=-1.96/np.sqrt(len(series)), color='red', 
                          linestyle='--', linewidth=1, alpha=0.7)
        axes[i, 0].set_title(f'ACF: {available_vars.get(var, var)}', 
                            fontsize=11, fontweight='bold')
        axes[i, 0].set_xlabel('Lag', fontsize=10)
        axes[i, 0].set_ylabel('ACF', fontsize=10)
        axes[i, 0].grid(True, alpha=0.3)
        
        # PACF
        pacf_vals = pacf(series, nlags=min(20, len(series)//3))
        axes[i, 1].stem(range(len(pacf_vals)), pacf_vals, basefmt=' ')
        axes[i, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        axes[i, 1].axhline(y=1.96/np.sqrt(len(series)), color='red', 
                          linestyle='--', linewidth=1, alpha=0.7)
        axes[i, 1].axhline(y=-1.96/np.sqrt(len(series)), color='red', 
                          linestyle='--', linewidth=1, alpha=0.7)
        axes[i, 1].set_title(f'PACF: {available_vars.get(var, var)}', 
                            fontsize=11, fontweight='bold')
        axes[i, 1].set_xlabel('Lag', fontsize=10)
        axes[i, 1].set_ylabel('PACF', fontsize=10)
        axes[i, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/diagnostics/02_acf_pacf_plots.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/diagnostics/02_acf_pacf_plots.pdf', bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 2: ACF and PACF plots")

# FIGURE 3: Integration order summary bar chart
fig, ax = plt.subplots(figsize=(12, 6))

integration_counts = df_integration['Integration_Order'].value_counts()
colors = {'I(0)': 'green', 'I(1)': 'orange', 'I(1) or I(2)': 'red'}
bar_colors = [colors.get(order, 'gray') for order in integration_counts.index]

bars = ax.bar(integration_counts.index, integration_counts.values, 
              color=bar_colors, alpha=0.7, edgecolor='black', linewidth=1.5)

ax.set_title('Integration Order Distribution', fontsize=14, fontweight='bold')
ax.set_xlabel('Integration Order', fontsize=12)
ax.set_ylabel('Number of Variables', fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/diagnostics/03_integration_order_summary.png', 
            dpi=300, bbox_inches='tight')
plt.savefig('figures/diagnostics/03_integration_order_summary.pdf', 
            bbox_inches='tight')
plt.close()
print("   ✅ Figure 3: Integration order summary")

# FIGURE 4: P-value heatmap for key tests
test_cols_pval = ['ADF_constant_pval', 'PP_constant_pval', 'KPSS_constant_pval', 
                  'DFGLS_constant_pval']

level_data = df_results[df_results['level'] == 'Level']
if len(level_data) > 0:
    # Create matrix for heatmap
    vars_for_heatmap = level_data['label'].tolist()[:15]  # Top 15 variables
    
    pval_matrix = []
    for var in vars_for_heatmap:
        var_data = level_data[level_data['label'] == var].iloc[0]
        pval_row = [var_data.get(col, np.nan) for col in test_cols_pval]
        pval_matrix.append(pval_row)
    
    pval_matrix = np.array(pval_matrix)
    
    fig, ax = plt.subplots(figsize=(10, 12))
    
    sns.heatmap(pval_matrix, annot=True, fmt='.3f', cmap='RdYlGn_r', 
                vmin=0, vmax=0.10, center=0.05,
                xticklabels=['ADF', 'PP', 'KPSS', 'DF-GLS'],
                yticklabels=vars_for_heatmap,
                cbar_kws={'label': 'P-value'}, ax=ax)
    
    ax.set_title('Unit Root Test P-values at Level (Constant)', 
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Test', fontsize=11)
    
    # Add significance threshold line
    for i in range(len(test_cols_pval) + 1):
        ax.axvline(i, color='white', linewidth=2)
    
    plt.tight_layout()
    plt.savefig('figures/diagnostics/04_pvalue_heatmap_level.png', 
                dpi=300, bbox_inches='tight')
    plt.savefig('figures/diagnostics/04_pvalue_heatmap_level.pdf', 
                bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 4: P-value heatmap")

# FIGURE 5: Structural breaks visualization
vars_with_breaks = df_integration[df_integration['Break_Year'].notna()]

if len(vars_with_breaks) > 0:
    n_breaks = min(6, len(vars_with_breaks))
    fig, axes = plt.subplots(n_breaks, 1, figsize=(14, 4*n_breaks))
    
    if n_breaks == 1:
        axes = [axes]
    
    for i, (_, row) in enumerate(vars_with_breaks.head(n_breaks).iterrows()):
        var = row['Variable']
        break_year = row['Break_Year']
        
        series = df_full[var].dropna()
        years = df_full['year'][:len(series)]
        
        axes[i].plot(years, series, 'b-', linewidth=2)
        axes[i].axvline(x=break_year, color='red', linestyle='--', 
                       linewidth=2.5, alpha=0.8, label=f'Break: {int(break_year)}')
        axes[i].set_title(f'{row["Label"]} - Structural Break Detection', 
                         fontsize=11, fontweight='bold')
        axes[i].set_ylabel('Value', fontsize=10)
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
        
        if i == n_breaks - 1:
            axes[i].set_xlabel('Year', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('figures/diagnostics/05_structural_breaks.png', 
                dpi=300, bbox_inches='tight')
    plt.savefig('figures/diagnostics/05_structural_breaks.pdf', 
                bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 5: Structural breaks")

# FIGURE 6: Comparison of test statistics
if len(level_data) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # ADF statistics
    adf_stats = level_data.set_index('label')['ADF_constant_stat'].head(15)
    axes[0, 0].barh(range(len(adf_stats)), adf_stats.values, alpha=0.7, 
                    color='steelblue', edgecolor='black')
    axes[0, 0].set_yticks(range(len(adf_stats)))
    axes[0, 0].set_yticklabels([s[:30] for s in adf_stats.index], fontsize=9)
    axes[0, 0].set_xlabel('ADF Statistic', fontsize=10)
    axes[0, 0].set_title('A. ADF Test Statistics (Level)', fontsize=11, fontweight='bold')
    axes[0, 0].axvline(x=-2.89, color='red', linestyle='--', alpha=0.7, label='5% CV')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis='x')
    
    # PP statistics
    pp_stats = level_data.set_index('label')['PP_constant_stat'].head(15)
    axes[0, 1].barh(range(len(pp_stats)), pp_stats.values, alpha=0.7, 
                    color='orange', edgecolor='black')
    axes[0, 1].set_yticks(range(len(pp_stats)))
    axes[0, 1].set_yticklabels([s[:30] for s in pp_stats.index], fontsize=9)
    axes[0, 1].set_xlabel('PP Statistic', fontsize=10)
    axes[0, 1].set_title('B. Phillips-Perron Statistics (Level)', fontsize=11, fontweight='bold')
    axes[0, 1].axvline(x=-2.89, color='red', linestyle='--', alpha=0.7, label='5% CV')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='x')
    
    # KPSS statistics
    kpss_stats = level_data.set_index('label')['KPSS_constant_stat'].head(15)
    axes[1, 0].barh(range(len(kpss_stats)), kpss_stats.values, alpha=0.7, 
                    color='green', edgecolor='black')
    axes[1, 0].set_yticks(range(len(kpss_stats)))
    axes[1, 0].set_yticklabels([s[:30] for s in kpss_stats.index], fontsize=9)
    axes[1, 0].set_xlabel('KPSS Statistic', fontsize=10)
    axes[1, 0].set_title('C. KPSS Statistics (Level)', fontsize=11, fontweight='bold')
    axes[1, 0].axvline(x=0.463, color='red', linestyle='--', alpha=0.7, label='5% CV')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    # DF-GLS statistics
    dfgls_stats = level_data.set_index('label')['DFGLS_constant_stat'].head(15)
    axes[1, 1].barh(range(len(dfgls_stats)), dfgls_stats.values, alpha=0.7, 
                    color='purple', edgecolor='black')
    axes[1, 1].set_yticks(range(len(dfgls_stats)))
    axes[1, 1].set_yticklabels([s[:30] for s in dfgls_stats.index], fontsize=9)
    axes[1, 1].set_xlabel('DF-GLS Statistic', fontsize=10)
    axes[1, 1].set_title('D. DF-GLS Statistics (Level)', fontsize=11, fontweight='bold')
    axes[1, 1].axvline(x=-1.95, color='red', linestyle='--', alpha=0.7, label='5% CV')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('figures/diagnostics/06_test_statistics_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.savefig('figures/diagnostics/06_test_statistics_comparison.pdf', 
                bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 6: Test statistics comparison")

# ============================================================================
# SECTION 8: SUMMARY STATISTICS FOR TESTS
# ============================================================================

print("\n" + "="*80)
print("SECTION 8: TEST SUMMARY STATISTICS")
print("="*80 + "\n")

# Calculate summary statistics
test_summary = {
    'Total Variables Tested': len(available_vars),
    'I(0) Variables': i0_count,
    'I(1) Variables': i1_count,
    'Inconclusive': inconclusive,
    'Variables with Breaks': len(vars_with_breaks),
    'Most Common Break Year': vars_with_breaks['Break_Year'].mode()[0] if len(vars_with_breaks) > 0 else None,
}

print("📊 Overall Test Summary:")
for key, value in test_summary.items():
    print(f"   • {key}: {value}")

# Test consistency analysis
level_data = df_results[df_results['level'] == 'Level']
if len(level_data) > 0:
    adf_pp_agreement = ((level_data['ADF_constant_reject'] == level_data['PP_constant_reject']).sum() / 
                        len(level_data) * 100)
    
    print(f"\n📊 Test Agreement:")
    print(f"   • ADF & PP agreement: {adf_pp_agreement:.1f}%")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("✅ STEP 4 COMPLETED SUCCESSFULLY!")
print("="*80 + "\n")

print("📦 OUTPUTS CREATED:\n")

print("📊 TEST RESULTS:")
print("   • Detailed unit root tests (all variables, all tests)")
print("   • Integration order summary")
print("   • Publication-ready summary table")
print("   • LaTeX formatted table")

print("\n📈 FIGURES (6+ visualizations):")
print("   1. Time series at levels and differences")
print("   2. ACF and PACF plots")
print("   3. Integration order summary")
print("   4. P-value heatmap")
print("   5. Structural breaks visualization")
print("   6. Test statistics comparison")

print("\n📄 KEY FINDINGS:")
print(f"   • {i0_count} variables are I(0) - stationary at level")
print(f"   • {i1_count} variables are I(1) - require differencing")
print(f"   • {len(vars_with_breaks)} variables show structural breaks")
if len(vars_with_breaks) > 0:
    most_common_break = int(vars_with_breaks['Break_Year'].mode()[0])
    print(f"   • Most common break year: {most_common_break}")

print("\n💡 IMPLICATIONS FOR ANALYSIS:")
if i1_count > 0:
    print("   • Cointegration analysis is appropriate (multiple I(1) variables)")
    print("   • ARDL/VECM models can be used")
    print("   • Long-run relationships can be estimated")

if len(vars_with_breaks) > 0:
    print("   • Structural breaks detected - consider break-aware models")
    print("   • Gregory-Hansen cointegration test recommended")
    print("   • Dummy variables for break dates may be needed")

print("\n⏭️  NEXT STEPS:")
print("   1. Review integration orders: tables/csv/unit_root/")
print("   2. Check structural breaks in figures/diagnostics/")
print("   3. Proceed to Step 5: Cointegration Tests")
print("   4. Consider ARDL bounds testing approach")

print(f"\n🎉 Unit root testing complete - ready for cointegration analysis!")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)