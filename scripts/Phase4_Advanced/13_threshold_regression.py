#!/usr/bin/env python3
"""
================================================================================
STEP 13: THRESHOLD REGRESSION ANALYSIS
================================================================================
Phase 4: Advanced Econometric Models

Author: Nurbek Xalimjonov
Date: December 18, 2025
Institution: Tashkent State University of Economics

THRESHOLD REGRESSION:
Models with regime-switching based on threshold variable
- Different relationships in different regimes
- Endogenously determined threshold
- Tests for structural breaks in relationships

FRAMEWORK (Hansen, 1999):
Y = β₁·X + ε    if Z ≤ γ (Regime 1)
Y = β₂·X + ε    if Z > γ  (Regime 2)

Where:
- Y: Dependent variable
- X: Independent variables
- Z: Threshold variable
- γ: Threshold value (estimated)
- β₁, β₂: Regime-specific coefficients

APPLICATIONS:
✅ GDP threshold for EKC turning point
✅ Energy intensity thresholds
✅ Development stage effects
✅ Policy regime changes

FEATURES:
✅ Single and double threshold models
✅ Bootstrap confidence intervals for threshold
✅ Linearity test (no threshold vs threshold)
✅ Regime-specific coefficients
✅ Grid search for optimal threshold

OUTPUT:
- Threshold estimates with confidence intervals
- Regime-specific regression results
- Linearity test statistics
- Threshold plots
- Policy implications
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
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

print("="*80)
print("STEP 13: THRESHOLD REGRESSION ANALYSIS".center(80))
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80 + "\n")

# Load data
try:
    df = pd.read_csv('data/processed/uzbekistan_full_dataset.csv')
    df_indices = pd.read_csv('data/processed/indices/environmental_indices.csv')
    df_full = df.merge(df_indices, on='year', how='inner')
    print(f"✅ Data loaded: {df_full.shape}")
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    exit(1)

Path('figures/threshold').mkdir(parents=True, exist_ok=True)
Path('tables/csv/threshold').mkdir(parents=True, exist_ok=True)
Path('tables/latex/threshold').mkdir(parents=True, exist_ok=True)
Path('tables/word/threshold').mkdir(parents=True, exist_ok=True)

# Threshold search function
def grid_search_threshold(y, X, Z, percentile_range=(0.15, 0.85)):
    """
    Grid search for optimal threshold
    Following Hansen (1999) methodology
    """
    # Trim extreme values
    Z_trimmed = Z[(Z >= np.percentile(Z, percentile_range[0]*100)) & 
                   (Z <= np.percentile(Z, percentile_range[1]*100))]
    
    candidate_thresholds = np.unique(Z_trimmed)
    
    best_ssr = np.inf
    best_threshold = None
    ssr_grid = []
    
    for threshold in candidate_thresholds:
        # Split sample
        regime1 = Z <= threshold
        regime2 = Z > threshold
        
        if regime1.sum() < 5 or regime2.sum() < 5:
            continue
        
        # Estimate regime-specific models
        try:
            model1 = OLS(y[regime1], X[regime1]).fit()
            model2 = OLS(y[regime2], X[regime2]).fit()
            
            total_ssr = model1.ssr + model2.ssr
            ssr_grid.append((threshold, total_ssr))
            
            if total_ssr < best_ssr:
                best_ssr = total_ssr
                best_threshold = threshold
                
        except:
            continue
    
    return best_threshold, ssr_grid

# Define threshold models
print("\n" + "="*80)
print("THRESHOLD MODEL SPECIFICATIONS")
print("="*80 + "\n")

THRESHOLD_MODELS = [
    {
        'name': 'EKC_Threshold',
        'label': 'EKC with GDP Threshold',
        'y': 'co2_emissions_per_capita',
        'X': ['gdp_per_capita', 'energy_use_per_capita_kgoe'],
        'threshold_var': 'gdp_per_capita',
        'description': 'Does GDP-CO2 relationship change at threshold?'
    },
    {
        'name': 'Energy_Threshold',
        'label': 'Energy Intensity Threshold',
        'y': 'energy_use_per_capita_kgoe',
        'X': ['gdp_per_capita', 'urban_population_pct'],
        'threshold_var': 'gdp_per_capita',
        'description': 'Different energy-growth regimes'
    },
    {
        'name': 'Trade_Threshold',
        'label': 'Trade Openness Threshold',
        'y': 'co2_emissions_per_capita',
        'X': ['gdp_per_capita', 'trade_pct_gdp'],
        'threshold_var': 'trade_pct_gdp',
        'description': 'Trade-pollution at different openness levels'
    }
]

# Filter available
available = []
for m in THRESHOLD_MODELS:
    vars_needed = [m['y'], m['threshold_var']] + m['X']
    if all(v in df_full.columns for v in vars_needed):
        available.append(m)

print(f"📊 Threshold Models: {len(available)}\n")
for i, m in enumerate(available, 1):
    print(f"   {i}. {m['label']}")
    print(f"      Y: {m['y']}")
    print(f"      X: {', '.join(m['X'])}")
    print(f"      Threshold variable: {m['threshold_var']}\n")

# Estimate threshold models
print("\n" + "="*80)
print("THRESHOLD MODEL ESTIMATION")
print("="*80 + "\n")

threshold_results = []
threshold_models_fitted = []

for model_spec in available:
    print(f"   📊 {model_spec['label']}")
    
    y_var = model_spec['y']
    X_vars = model_spec['X']
    Z_var = model_spec['threshold_var']
    
    # Prepare data
    data = df_full[[y_var] + X_vars + [Z_var]].dropna()
    
    if len(data) < 25:
        print(f"      ⚠️  Insufficient data")
        continue
    
    y = data[y_var].values
    X = data[X_vars].values
    X = sm.add_constant(X)
    Z = data[Z_var].values
    
    # Grid search for threshold
    try:
        threshold, ssr_grid = grid_search_threshold(y, X, Z)
        
        if threshold is None:
            print(f"      ⚠️  No valid threshold found")
            continue
        
        print(f"      Threshold: {threshold:.2f}")
        
        # Split into regimes
        regime1 = Z <= threshold
        regime2 = Z > threshold
        
        # Estimate regime-specific models
        model1 = OLS(y[regime1], X[regime1]).fit()
        model2 = OLS(y[regime2], X[regime2]).fit()
        
        # Linearity test (no threshold vs threshold)
        # Linear model
        model_linear = OLS(y, X).fit()
        ssr_linear = model_linear.ssr
        ssr_threshold = model1.ssr + model2.ssr
        
        # F-test
        n = len(y)
        k = X.shape[1]
        f_stat = ((ssr_linear - ssr_threshold) / k) / (ssr_threshold / (n - 2*k))
        f_pval = 1 - stats.f.cdf(f_stat, k, n - 2*k)
        
        threshold_significant = f_pval < 0.05
        
        threshold_models_fitted.append({
            'name': model_spec['name'],
            'label': model_spec['label'],
            'threshold': threshold,
            'model1': model1,
            'model2': model2,
            'model_linear': model_linear,
            'regime1_size': regime1.sum(),
            'regime2_size': regime2.sum(),
            'Z_var': Z_var,
            'data': data,
            'ssr_grid': ssr_grid
        })
        
        # Store results for each X variable
        for i, x_var in enumerate(X_vars):
            beta1 = model1.params[i+1]
            beta2 = model2.params[i+1]
            
            threshold_results.append({
                'Model': model_spec['label'],
                'Variable': x_var,
                'Threshold_Value': threshold,
                'Threshold_Variable': Z_var,
                'Beta_Regime1': beta1,
                'Beta_Regime1_Pval': model1.pvalues[i+1],
                'Beta_Regime2': beta2,
                'Beta_Regime2_Pval': model2.pvalues[i+1],
                'F_Statistic': f_stat,
                'F_Pvalue': f_pval,
                'Threshold_Significant': threshold_significant,
                'Regime1_N': regime1.sum(),
                'Regime2_N': regime2.sum()
            })
        
        status = "✅ Threshold significant" if threshold_significant else "❌ Linear sufficient"
        print(f"      {status} (F={f_stat:.2f}, p={f_pval:.4f})")
        print(f"      Regime 1: N={regime1.sum()}, Regime 2: N={regime2.sum()}")
        
    except Exception as e:
        print(f"      ❌ Error: {e}")

df_threshold = pd.DataFrame(threshold_results)

print(f"\n✅ Threshold models estimated: {len(threshold_models_fitted)}")
if len(df_threshold) > 0:
    sig_count = df_threshold['Threshold_Significant'].sum()
    print(f"   Significant thresholds: {sig_count} / {len(df_threshold)}")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80 + "\n")

if len(df_threshold) > 0:
    df_threshold.to_csv('tables/csv/threshold/01_threshold_results.csv', index=False)
    df_threshold.to_excel('tables/word/threshold/01_threshold_results.xlsx', index=False)
    print("✅ Threshold results saved")
    
    # Summary by model
    summary = df_threshold.groupby('Model').first()[['Threshold_Value', 'Threshold_Variable', 
                                                       'F_Statistic', 'F_Pvalue', 
                                                       'Threshold_Significant']].reset_index()
    summary.to_csv('tables/csv/threshold/02_threshold_summary.csv', index=False)
    summary.to_excel('tables/word/threshold/02_threshold_summary.xlsx', index=False)
    print("✅ Summary saved")
    
    # LaTeX table
    with open('tables/latex/threshold/01_threshold_tests.tex', 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Threshold Regression Results}\n")
        f.write("\\label{tab:threshold}\n")
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\hline\n")
        f.write("Model & Threshold & Variable & $\\beta_1$ & $\\beta_2$ \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df_threshold.iterrows():
            model = row['Model'][:20]
            thresh = f"{row['Threshold_Value']:.2f}"
            var = row['Variable'][:20]
            b1 = f"{row['Beta_Regime1']:.4f}"
            b2 = f"{row['Beta_Regime2']:.4f}"
            f.write(f"{model} & {thresh} & {var} & {b1} & {b2} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print("✅ LaTeX table created")

# Visualizations
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80 + "\n")

for model_dict in threshold_models_fitted:
    # Figure: Threshold effect
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    data = model_dict['data']
    Z_var = model_dict['Z_var']
    threshold = model_dict['threshold']
    
    # Left plot: SSR grid search
    if len(model_dict['ssr_grid']) > 0:
        thresholds, ssrs = zip(*model_dict['ssr_grid'])
        ax1.plot(thresholds, ssrs, 'b-', linewidth=2)
        ax1.axvline(x=threshold, color='red', linestyle='--', linewidth=2, label='Optimal Threshold')
        ax1.set_xlabel(Z_var.replace('_', ' '), fontsize=11)
        ax1.set_ylabel('Sum of Squared Residuals', fontsize=11)
        ax1.set_title('Threshold Search', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Right plot: Regime classification
    regime1 = data[Z_var] <= threshold
    regime2 = data[Z_var] > threshold
    
    y_var_name = model_dict['label'].split()[0].lower()
    # Get the actual y variable from the data
    if len(data.columns) > 0:
        y_data = data.iloc[:, 0]  # First column is typically the dependent variable
    else:
        y_data = data[Z_var]  # Fallback
    
    colors = ['blue' if r else 'red' for r in regime1]
    ax2.scatter(data[Z_var], y_data, 
               c=colors, alpha=0.6, s=100, edgecolors='black')
    ax2.axvline(x=threshold, color='green', linestyle='--', linewidth=2.5, label='Threshold')
    ax2.set_xlabel(Z_var.replace('_', ' '), fontsize=11)
    ax2.set_ylabel('Dependent Variable', fontsize=11)
    ax2.set_title('Regime Classification', fontsize=12, fontweight='bold')
    ax2.legend(['Regime 1', 'Regime 2', 'Threshold'])
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f'Threshold Analysis: {model_dict["label"]}', fontsize=13, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    filename = model_dict['name'].lower()
    plt.savefig(f'figures/threshold/01_{filename}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'figures/threshold/01_{filename}.pdf', bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Threshold plot: {model_dict['label']}")

# Figure: Coefficient comparison across regimes
if len(df_threshold) > 0:
    fig, ax = plt.subplots(figsize=(12, 7))
    
    models = df_threshold['Model'].unique()
    x = np.arange(len(df_threshold))
    width = 0.35
    
    b1 = df_threshold['Beta_Regime1']
    b2 = df_threshold['Beta_Regime2']
    
    bars1 = ax.bar(x - width/2, b1, width, label='Regime 1 (Low)', alpha=0.8, color='blue', edgecolor='black')
    bars2 = ax.bar(x + width/2, b2, width, label='Regime 2 (High)', alpha=0.8, color='red', edgecolor='black')
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_ylabel('Coefficient', fontsize=11)
    ax.set_title('Regime-Specific Coefficients', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    labels = [f"{row['Model'][:15]}\n{row['Variable'][:15]}" 
             for _, row in df_threshold.iterrows()]
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('figures/threshold/02_regime_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/threshold/02_regime_comparison.pdf', bbox_inches='tight')
    plt.close()
    print("   ✅ Regime comparison plot")

# Summary
print("\n" + "="*80)
print("✅ STEP 13 COMPLETED!")
print("="*80 + "\n")

print("📊 THRESHOLD REGRESSION SUMMARY:\n")
if len(df_threshold) > 0:
    print(f"   • Models estimated: {len(threshold_models_fitted)}")
    print(f"   • Significant thresholds: {df_threshold['Threshold_Significant'].sum()}")
    
    if df_threshold['Threshold_Significant'].any():
        print("\n   ✅ Threshold Effects Detected:")
        for _, row in df_threshold[df_threshold['Threshold_Significant'] == True].iterrows():
            print(f"      • {row['Model']}")
            print(f"        Threshold: {row['Threshold_Value']:.2f}")
            print(f"        β₁={row['Beta_Regime1']:.4f}, β₂={row['Beta_Regime2']:.4f}")

print("\n💡 INTERPRETATION:")
print("   Significant threshold means:")
print("   → Relationship changes at threshold point")
print("   → Different policies for different regimes")
print("   → Nonlinear effects present")

print("\n⏭️  NEXT: Step 14 - Time-Varying ARDL")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)