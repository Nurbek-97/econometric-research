#!/usr/bin/env python3
"""
================================================================================
STEP 10: QUANTILE ARDL (QARDL) MODEL
================================================================================
Phase 3: Core Econometric Models

Author: Nurbek Xalimjonov
Date: December 18, 2025
Institution: Tashkent State University of Economics

QUANTILE ARDL:
Extension of ARDL that examines relationships at different quantiles
- Traditional ARDL: Focuses on mean relationship
- QARDL: Examines relationships at 10th, 25th, 50th, 75th, 90th percentiles
- Reveals asymmetric effects across distribution

ADVANTAGES:
✅ Captures heterogeneous effects
✅ Shows if relationships differ at low vs high levels
✅ Identifies vulnerable vs resilient conditions
✅ More robust to outliers
✅ Policy-relevant for extreme scenarios

MODELS:
1. CO2 QARDL: Effects differ at low vs high emissions?
2. Energy QARDL: Asymmetric GDP-energy relationship?
3. Growth QARDL: Investment effects at different growth levels?

OUTPUT:
- QARDL estimates at 5 quantiles
- Comparison with standard ARDL
- Quantile-specific policy recommendations
- Comprehensive visualizations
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
from statsmodels.regression.quantile_regression import QuantReg
import statsmodels.api as sm

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

print("="*80)
print("STEP 10: QUANTILE ARDL (QARDL) MODEL".center(80))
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

Path('figures/qardl').mkdir(parents=True, exist_ok=True)
Path('tables/csv/qardl').mkdir(parents=True, exist_ok=True)
Path('tables/latex/qardl').mkdir(parents=True, exist_ok=True)
Path('tables/word/qardl').mkdir(parents=True, exist_ok=True)

# Define quantiles
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
QUANTILE_LABELS = {0.10: '10th', 0.25: '25th', 0.50: 'Median', 0.75: '75th', 0.90: '90th'}

print("\n" + "="*80)
print("QUANTILE ARDL SPECIFICATIONS")
print("="*80 + "\n")

# Define models
QARDL_MODELS = [
    {
        'name': 'CO2_QARDL',
        'label': 'CO2 Emissions QARDL',
        'y': 'co2_emissions_per_capita',
        'x': ['gdp_per_capita', 'energy_use_per_capita_kgoe'],
        'lags': 1
    },
    {
        'name': 'Energy_QARDL',
        'label': 'Energy Demand QARDL',
        'y': 'energy_use_per_capita_kgoe',
        'x': ['gdp_per_capita', 'urban_population_pct'],
        'lags': 1
    },
    {
        'name': 'Growth_QARDL',
        'label': 'Economic Growth QARDL',
        'y': 'gdp_per_capita',
        'x': ['gross_capital_formation_pct_gdp', 'trade_pct_gdp'],
        'lags': 1
    }
]

# Filter available
available = []
for m in QARDL_MODELS:
    vars_needed = [m['y']] + m['x']
    if all(v in df_full.columns for v in vars_needed):
        available.append(m)

print(f"📊 QARDL Models: {len(available)}\n")
for i, m in enumerate(available, 1):
    print(f"   {i}. {m['label']}")
    print(f"      Y: {m['y']}")
    print(f"      X: {', '.join(m['x'])}")

# Estimate QARDL models
print("\n" + "="*80)
print("QARDL MODEL ESTIMATION")
print("="*80 + "\n")

qardl_results = []
qardl_models_fitted = []

for model_spec in available:
    print(f"   📊 {model_spec['label']}")
    
    y_var = model_spec['y']
    x_vars = model_spec['x']
    lags = model_spec['lags']
    
    # Prepare data with lags
    data = df_full[[y_var] + x_vars].dropna()
    
    if len(data) < 25:
        print(f"      ⚠️  Insufficient data")
        continue
    
    # Create lagged variables
    for var in [y_var] + x_vars:
        for lag in range(1, lags + 1):
            data[f'{var}_L{lag}'] = data[var].shift(lag)
    
    data = data.dropna()
    
    # Current and lagged variables
    y = data[y_var].values
    X_vars_all = x_vars + [f'{y_var}_L{lag}' for lag in range(1, lags + 1)]
    X_vars_all += [f'{xv}_L{lag}' for xv in x_vars for lag in range(1, lags + 1)]
    
    X = data[X_vars_all].values
    X = sm.add_constant(X)
    
    # Estimate at each quantile
    quantile_coefs = {}
    
    for q in QUANTILES:
        try:
            qr_model = QuantReg(y, X)
            qr_fit = qr_model.fit(q=q)
            
            # Store coefficients
            coefs = {}
            for i, var in enumerate(['const'] + X_vars_all):
                coefs[var] = qr_fit.params[i]
            
            quantile_coefs[q] = coefs
            
            # Store results
            for var in x_vars:
                qardl_results.append({
                    'Model': model_spec['label'],
                    'Variable': var,
                    'Quantile': q,
                    'Quantile_Label': QUANTILE_LABELS[q],
                    'Coefficient': coefs.get(var, np.nan),
                    'Pseudo_R2': qr_fit.prsquared
                })
            
        except Exception as e:
            print(f"      ⚠️  Q={q:.2f} failed: {e}")
            continue
    
    # Also estimate standard OLS for comparison
    try:
        ols_model = OLS(y, X).fit()
        
        qardl_models_fitted.append({
            'name': model_spec['name'],
            'label': model_spec['label'],
            'quantile_models': quantile_coefs,
            'ols_model': ols_model,
            'data': data,
            'y_var': y_var,
            'x_vars': x_vars
        })
        
        print(f"      ✅ Estimated at {len(quantile_coefs)} quantiles")
        
    except Exception as e:
        print(f"      ❌ Error: {e}")

df_qardl = pd.DataFrame(qardl_results)

print(f"\n✅ QARDL models estimated: {len(qardl_models_fitted)}")
if len(df_qardl) > 0:
    print(f"   Total quantile regressions: {len(df_qardl)}")

# Analysis: Compare across quantiles
print("\n" + "="*80)
print("QUANTILE COMPARISON ANALYSIS")
print("="*80 + "\n")

for model_dict in qardl_models_fitted:
    print(f"   📊 {model_dict['label']}")
    
    # Get coefficient ranges across quantiles
    for var in model_dict['x_vars']:
        var_results = df_qardl[(df_qardl['Model'] == model_dict['label']) & 
                               (df_qardl['Variable'] == var)]
        
        if len(var_results) > 0:
            min_coef = var_results['Coefficient'].min()
            max_coef = var_results['Coefficient'].max()
            range_coef = max_coef - min_coef
            
            print(f"      {var}:")
            print(f"         Range: [{min_coef:.4f}, {max_coef:.4f}]")
            print(f"         Spread: {range_coef:.4f}")
            
            # Check if signs differ
            signs = var_results['Coefficient'].apply(lambda x: 'positive' if x > 0 else 'negative')
            if signs.nunique() > 1:
                print(f"         ⚠️  Sign changes across quantiles!")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80 + "\n")

if len(df_qardl) > 0:
    df_qardl.to_csv('tables/csv/qardl/01_qardl_results.csv', index=False)
    df_qardl.to_excel('tables/word/qardl/01_qardl_results.xlsx', index=False)
    print("✅ QARDL results saved")
    
    # Summary by model
    summary = df_qardl.groupby(['Model', 'Variable']).agg({
        'Coefficient': ['min', 'max', 'mean', 'std']
    }).reset_index()
    summary.columns = ['Model', 'Variable', 'Min_Coef', 'Max_Coef', 'Mean_Coef', 'Std_Coef']
    
    summary.to_csv('tables/csv/qardl/02_qardl_summary.csv', index=False)
    summary.to_excel('tables/word/qardl/02_qardl_summary.xlsx', index=False)
    print("✅ Summary statistics saved")
    
    # LaTeX table
    with open('tables/latex/qardl/01_qardl_results.tex', 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Quantile ARDL Results}\n")
        f.write("\\label{tab:qardl}\n")
        f.write("\\begin{tabular}{llccccc}\n")
        f.write("\\hline\n")
        f.write("Model & Variable & 10th & 25th & Median & 75th & 90th \\\\\n")
        f.write("\\hline\n")
        
        for model_name in df_qardl['Model'].unique():
            model_data = df_qardl[df_qardl['Model'] == model_name]
            
            for var in model_data['Variable'].unique():
                var_data = model_data[model_data['Variable'] == var].sort_values('Quantile')
                
                coefs = []
                for q in QUANTILES:
                    q_data = var_data[var_data['Quantile'] == q]
                    if len(q_data) > 0:
                        coefs.append(f"{q_data['Coefficient'].iloc[0]:.3f}")
                    else:
                        coefs.append("-")
                
                model_short = model_name[:15]
                var_short = var[:20]
                f.write(f"{model_short} & {var_short} & {' & '.join(coefs)} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print("✅ LaTeX table created")

# Visualizations
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80 + "\n")

if len(qardl_models_fitted) > 0:
    # Figure 1: Coefficient paths across quantiles
    for model_dict in qardl_models_fitted:
        model_name = model_dict['label']
        model_data = df_qardl[df_qardl['Model'] == model_name]
        
        if len(model_data) == 0:
            continue
        
        n_vars = len(model_dict['x_vars'])
        fig, axes = plt.subplots(1, n_vars, figsize=(7*n_vars, 6))
        
        if n_vars == 1:
            axes = [axes]
        
        for i, var in enumerate(model_dict['x_vars']):
            var_data = model_data[model_data['Variable'] == var].sort_values('Quantile')
            
            if len(var_data) == 0:
                continue
            
            quantiles = var_data['Quantile'].values
            coefs = var_data['Coefficient'].values
            
            # Plot quantile path
            axes[i].plot(quantiles, coefs, 'bo-', linewidth=2.5, markersize=10, label='QARDL')
            
            # Add OLS comparison (horizontal line)
            ols_coef = model_dict['ols_model'].params[1 + i]  # Adjust index
            axes[i].axhline(y=ols_coef, color='red', linestyle='--', linewidth=2, label='OLS')
            
            axes[i].axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
            
            axes[i].set_xlabel('Quantile', fontsize=11)
            axes[i].set_ylabel('Coefficient', fontsize=11)
            axes[i].set_title(var.replace('_', ' '), fontsize=12, fontweight='bold')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xticks(QUANTILES)
            axes[i].set_xticklabels([QUANTILE_LABELS[q] for q in QUANTILES], rotation=45)
        
        plt.suptitle(f'Quantile Coefficients: {model_name}', fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        filename = model_name.replace(' ', '_').lower()
        plt.savefig(f'figures/qardl/01_{filename}_quantile_path.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'figures/qardl/01_{filename}_quantile_path.pdf', bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Quantile path: {model_name}")

# Summary
print("\n" + "="*80)
print("✅ STEP 10 COMPLETED!")
print("="*80 + "\n")

print("📊 QARDL ANALYSIS SUMMARY:\n")
if len(df_qardl) > 0:
    print(f"   • Models estimated: {len(qardl_models_fitted)}")
    print(f"   • Quantiles analyzed: {len(QUANTILES)}")
    print(f"   • Total regressions: {len(df_qardl)}")
    
    print("\n💡 KEY INSIGHTS:")
    print("   QARDL reveals:")
    print("   • How effects differ at low vs high levels")
    print("   • Asymmetric responses to shocks")
    print("   • Vulnerable vs resilient conditions")
    print("   • Quantile-specific policy needs")

print("\n📋 POLICY IMPLICATIONS:")
print("   • Different policies for different scenarios")
print("   • Target interventions by quantile")
print("   • Address extremes separately")

print("\n⏭️  NEXT: Step 11 - VECM Analysis")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)   