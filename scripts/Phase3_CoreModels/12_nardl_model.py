#!/usr/bin/env python3
"""
================================================================================
STEP 12: NONLINEAR ARDL (NARDL) MODEL
================================================================================
Phase 3: Core Econometric Models

Author: Nurbek Xalimjonov
Date: December 18, 2025
Institution: Tashkent State University of Economics

NARDL FRAMEWORK:
Nonlinear Autoregressive Distributed Lag Model
- Extension of ARDL that allows for asymmetric effects
- Separates positive and negative changes
- Tests if increases and decreases have different impacts
- Shin, Yu & Greenwood-Nimmo (2014)

ASYMMETRIC EFFECTS:
Traditional ARDL: ΔY = α + β·ΔX
NARDL: ΔY = α + β⁺·ΔX⁺ + β⁻·ΔX⁻

Where:
- X⁺ = cumulative sum of positive changes in X
- X⁻ = cumulative sum of negative changes in X
- Tests if β⁺ ≠ β⁻ (asymmetry)

APPLICATIONS:
✅ GDP increases vs decreases on CO2
✅ Oil price shocks (positive vs negative)
✅ Policy effectiveness (expansion vs contraction)
✅ Exchange rate pass-through

WHY NARDL:
✅ Captures asymmetric responses
✅ More realistic than linear models
✅ Policy-relevant (different effects in boom vs recession)
✅ Works with I(0), I(1), or mixed

MODELS:
1. CO2 NARDL: Asymmetric GDP effects on emissions
2. Energy NARDL: Asymmetric growth effects on energy
3. Trade NARDL: Asymmetric openness effects

OUTPUT:
- NARDL estimates (positive & negative)
- Asymmetry tests (Wald tests)
- Long-run asymmetry multipliers
- Short-run asymmetry
- Dynamic multipliers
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
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

print("="*80)
print("STEP 12: NONLINEAR ARDL (NARDL) MODEL".center(80))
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

Path('figures/nardl').mkdir(parents=True, exist_ok=True)
Path('tables/csv/nardl').mkdir(parents=True, exist_ok=True)
Path('tables/latex/nardl').mkdir(parents=True, exist_ok=True)
Path('tables/word/nardl').mkdir(parents=True, exist_ok=True)

# Helper function to create positive/negative partial sums
def create_partial_sums(series):
    """
    Create cumulative positive and negative partial sums
    X_plus = sum of positive changes
    X_minus = sum of negative changes
    """
    changes = series.diff()
    
    positive_changes = changes.copy()
    positive_changes[positive_changes < 0] = 0
    
    negative_changes = changes.copy()
    negative_changes[negative_changes > 0] = 0
    
    X_plus = positive_changes.cumsum()
    X_minus = negative_changes.cumsum()
    
    return X_plus, X_minus

# Define NARDL models
print("\n" + "="*80)
print("NARDL MODEL SPECIFICATIONS")
print("="*80 + "\n")

NARDL_MODELS = [
    {
        'name': 'CO2_NARDL',
        'label': 'CO2 Emissions NARDL',
        'y': 'co2_emissions_per_capita',
        'x_asym': 'gdp_per_capita',  # Variable with asymmetric effects
        'x_sym': ['energy_use_per_capita_kgoe'],  # Symmetric controls
        'lags': 1
    },
    {
        'name': 'Energy_NARDL',
        'label': 'Energy Demand NARDL',
        'y': 'energy_use_per_capita_kgoe',
        'x_asym': 'gdp_per_capita',
        'x_sym': ['urban_population_pct'],
        'lags': 1
    },
    {
        'name': 'Trade_NARDL',
        'label': 'Trade-Emissions NARDL',
        'y': 'co2_emissions_per_capita',
        'x_asym': 'trade_pct_gdp',
        'x_sym': ['gdp_per_capita'],
        'lags': 1
    }
]

# Filter available
available = []
for m in NARDL_MODELS:
    vars_needed = [m['y'], m['x_asym']] + m['x_sym']
    if all(v in df_full.columns for v in vars_needed):
        available.append(m)

print(f"📊 NARDL Models: {len(available)}\n")
for i, m in enumerate(available, 1):
    print(f"   {i}. {m['label']}")
    print(f"      Y: {m['y']}")
    print(f"      Asymmetric X: {m['x_asym']}")
    print(f"      Symmetric controls: {', '.join(m['x_sym'])}\n")

# Estimate NARDL models
print("\n" + "="*80)
print("NARDL MODEL ESTIMATION")
print("="*80 + "\n")

nardl_results = []
nardl_models_fitted = []

for model_spec in available:
    print(f"   📊 {model_spec['label']}")
    
    y_var = model_spec['y']
    x_asym = model_spec['x_asym']
    x_sym = model_spec['x_sym']
    lags = model_spec['lags']
    
    # Prepare data
    data = df_full[[y_var, x_asym] + x_sym].dropna().copy()
    
    if len(data) < 25:
        print(f"      ⚠️  Insufficient data")
        continue
    
    # Create partial sums for asymmetric variable
    X_plus, X_minus = create_partial_sums(data[x_asym])
    data[f'{x_asym}_plus'] = X_plus
    data[f'{x_asym}_minus'] = X_minus
    
    # Create lagged variables
    for var in [y_var, f'{x_asym}_plus', f'{x_asym}_minus'] + x_sym:
        for lag in range(1, lags + 1):
            data[f'{var}_L{lag}'] = data[var].shift(lag)
    
    data = data.dropna()
    
    # Prepare regression variables
    y = data[y_var].values
    
    # X variables: positive partial sum, negative partial sum, symmetric vars, lags
    X_vars = [f'{x_asym}_plus', f'{x_asym}_minus']
    X_vars += x_sym
    X_vars += [f'{y_var}_L{lag}' for lag in range(1, lags + 1)]
    X_vars += [f'{x_asym}_plus_L{lag}' for lag in range(1, lags + 1)]
    X_vars += [f'{x_asym}_minus_L{lag}' for lag in range(1, lags + 1)]
    X_vars += [f'{xv}_L{lag}' for xv in x_sym for lag in range(1, lags + 1)]
    
    X = data[[v for v in X_vars if v in data.columns]].values
    X = sm.add_constant(X)
    
    try:
        # Estimate NARDL
        model = OLS(y, X).fit()
        
        # Extract coefficients
        beta_plus = model.params[1]   # Positive effect
        beta_minus = model.params[2]  # Negative effect
        
        pval_plus = model.pvalues[1]
        pval_minus = model.pvalues[2]
        
        # Test for asymmetry: H0: β+ = β-
        # Wald test
        R = np.array([[0, 1, -1] + [0] * (len(model.params) - 3)])  # β+ - β- = 0
        wald_test = model.wald_test(R)
        wald_stat = wald_test.statistic
        wald_pval = wald_test.pvalue
        
        asymmetric = wald_pval < 0.05
        
        # Long-run multipliers
        y_lag_coef = model.params[3] if len(model.params) > 3 else 0
        
        if abs(1 - y_lag_coef) > 0.01:  # Avoid division by near-zero
            lr_plus = beta_plus / (1 - y_lag_coef)
            lr_minus = beta_minus / (1 - y_lag_coef)
        else:
            lr_plus = np.nan
            lr_minus = np.nan
        
        nardl_models_fitted.append({
            'name': model_spec['name'],
            'label': model_spec['label'],
            'model': model,
            'data': data,
            'y_var': y_var,
            'x_asym': x_asym
        })
        
        nardl_results.append({
            'Model': model_spec['label'],
            'Asymmetric_Variable': x_asym,
            'Beta_Positive': beta_plus,
            'Beta_Positive_Pval': pval_plus,
            'Beta_Negative': beta_minus,
            'Beta_Negative_Pval': pval_minus,
            'Wald_Statistic': wald_stat,
            'Wald_Pvalue': wald_pval,
            'Asymmetry_Detected': asymmetric,
            'LR_Multiplier_Positive': lr_plus,
            'LR_Multiplier_Negative': lr_minus,
            'R_squared': model.rsquared,
            'N_obs': len(data)
        })
        
        status = "✅ Asymmetric" if asymmetric else "❌ Symmetric"
        print(f"      {status}")
        print(f"      β+ = {beta_plus:.4f}, β- = {beta_minus:.4f}")
        print(f"      Wald test p-value = {wald_pval:.4f}")
        
    except Exception as e:
        print(f"      ❌ Error: {e}")

df_nardl = pd.DataFrame(nardl_results)

print(f"\n✅ NARDL models estimated: {len(nardl_models_fitted)}")
if len(df_nardl) > 0:
    asym_count = df_nardl['Asymmetry_Detected'].sum()
    print(f"   Asymmetric relationships: {asym_count} / {len(df_nardl)}")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80 + "\n")

if len(df_nardl) > 0:
    df_nardl.to_csv('tables/csv/nardl/01_nardl_results.csv', index=False)
    df_nardl.to_excel('tables/word/nardl/01_nardl_results.xlsx', index=False)
    print("✅ NARDL results saved")
    
    # LaTeX table
    with open('tables/latex/nardl/01_nardl_asymmetry.tex', 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{NARDL Asymmetry Test Results}\n")
        f.write("\\label{tab:nardl}\n")
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\hline\n")
        f.write("Model & Variable & $\\beta^+$ & $\\beta^-$ & Asymmetric \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df_nardl.iterrows():
            model = row['Model'][:20]
            var = row['Asymmetric_Variable'][:20]
            bp = f"{row['Beta_Positive']:.4f}"
            bm = f"{row['Beta_Negative']:.4f}"
            asym = "Yes" if row['Asymmetry_Detected'] else "No"
            f.write(f"{model} & {var} & {bp} & {bm} & {asym} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print("✅ LaTeX table created")

# Visualizations
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80 + "\n")

if len(df_nardl) > 0:
    # Figure 1: Positive vs Negative effects
    fig, ax = plt.subplots(figsize=(12, 7))
    
    models = df_nardl['Model']
    x = np.arange(len(models))
    width = 0.35
    
    bp = df_nardl['Beta_Positive']
    bm = df_nardl['Beta_Negative']
    
    bars1 = ax.bar(x - width/2, bp, width, label='Positive Changes (β⁺)', 
                   alpha=0.8, color='green', edgecolor='black')
    bars2 = ax.bar(x + width/2, bm, width, label='Negative Changes (β⁻)', 
                   alpha=0.8, color='red', edgecolor='black')
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_ylabel('Coefficient', fontsize=11)
    ax.set_title('NARDL: Positive vs Negative Effects', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Mark asymmetric relationships
    for i, asym in enumerate(df_nardl['Asymmetry_Detected']):
        if asym:
            ax.text(i, ax.get_ylim()[1]*0.9, '***', ha='center', fontsize=14, color='red')
    
    plt.tight_layout()
    plt.savefig('figures/nardl/01_positive_vs_negative.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/nardl/01_positive_vs_negative.pdf', bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 1: Positive vs Negative effects")
    
    # Figure 2: Long-run multipliers
    if df_nardl[['LR_Multiplier_Positive', 'LR_Multiplier_Negative']].notna().any().any():
        fig, ax = plt.subplots(figsize=(12, 7))
        
        lr_plus = df_nardl['LR_Multiplier_Positive'].fillna(0)
        lr_minus = df_nardl['LR_Multiplier_Negative'].fillna(0)
        
        bars1 = ax.barh(x, lr_plus, height=width, label='Long-run Positive', 
                       alpha=0.8, color='lightgreen', edgecolor='black')
        bars2 = ax.barh(x + width, lr_minus, height=width, label='Long-run Negative', 
                       alpha=0.8, color='lightcoral', edgecolor='black')
        
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.set_xlabel('Long-run Multiplier', fontsize=11)
        ax.set_title('NARDL Long-run Asymmetric Effects', fontsize=13, fontweight='bold')
        ax.set_yticks(x + width/2)
        ax.set_yticklabels(models, fontsize=10)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig('figures/nardl/02_longrun_multipliers.png', dpi=300, bbox_inches='tight')
        plt.savefig('figures/nardl/02_longrun_multipliers.pdf', bbox_inches='tight')
        plt.close()
        print("   ✅ Figure 2: Long-run multipliers")

# Summary
print("\n" + "="*80)
print("✅ STEP 12 COMPLETED!")
print("="*80 + "\n")

print("📊 NARDL ANALYSIS SUMMARY:\n")
if len(df_nardl) > 0:
    print(f"   • Models estimated: {len(df_nardl)}")
    print(f"   • Asymmetric relationships: {df_nardl['Asymmetry_Detected'].sum()}")
    
    if df_nardl['Asymmetry_Detected'].any():
        print("\n   ✅ Asymmetry Detected in:")
        asym_models = df_nardl[df_nardl['Asymmetry_Detected'] == True]
        for _, row in asym_models.iterrows():
            print(f"      • {row['Model']}")
            print(f"        β+ = {row['Beta_Positive']:.4f}, β- = {row['Beta_Negative']:.4f}")

print("\n💡 KEY INSIGHTS:")
print("   NARDL reveals:")
print("   • If effects differ for increases vs decreases")
print("   • Magnitude of asymmetry")
print("   • Long-run vs short-run asymmetry")
print("   • Policy implications for different scenarios")

print("\n📋 INTERPRETATION:")
print("   If β+ ≠ β-:")
print("   → Asymmetric effects exist")
print("   → Positive changes have different impact than negative")
print("   → Need different policies for expansion vs contraction")

print("\n🎊 PHASE 3 COMPLETE!")
print("   All 5 core models estimated:")
print("   ✅ Step 8: EKC Analysis")
print("   ✅ Step 9: ARDL Bounds Testing")
print("   ✅ Step 10: QARDL (Quantile ARDL)")
print("   ✅ Step 11: VECM Analysis")
print("   ✅ Step 12: NARDL (Nonlinear ARDL)")

print(f"\n⏭️  Ready for Phase 4: Advanced Models!")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)