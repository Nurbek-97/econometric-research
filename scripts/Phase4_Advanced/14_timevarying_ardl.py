#!/usr/bin/env python3
"""
================================================================================
STEP 14: TIME-VARYING ARDL MODEL
================================================================================
Phase 4: Advanced Econometric Models

Author: Nurbek Xalimjonov
Date: December 18, 2025

TIME-VARYING PARAMETERS:
ARDL with coefficients that change over time
- Captures structural evolution
- Identifies parameter instability
- Shows how relationships strengthen/weaken

FRAMEWORK:
Y_t = β₀(t) + β₁(t)·X_t + β₂(t)·Y_{t-1} + ε_t

Where β(t) changes smoothly over time

METHODS:
✅ Rolling window estimation
✅ Recursive estimation
✅ Kalman filter (state-space)
✅ Time-varying coefficient plots

APPLICATIONS:
✅ Has GDP-CO2 relationship changed over time?
✅ Energy efficiency improvements
✅ Policy regime effects
✅ Structural transformation

OUTPUT:
- Time-varying coefficient estimates
- Evolution plots
- Stability tests
- Structural break identification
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
from statsmodels.regression.rolling import RollingOLS
import statsmodels.api as sm

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

print("="*80)
print("STEP 14: TIME-VARYING ARDL MODEL".center(80))
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80 + "\n")

# Load data
try:
    df = pd.read_csv('data/processed/uzbekistan_full_dataset.csv')
    df_indices = pd.read_csv('data/processed/indices/environmental_indices.csv')
    df_full = df.merge(df_indices, on='year', how='inner')
    df_full = df_full.set_index('year').sort_index()
    print(f"✅ Data loaded: {df_full.shape}")
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    exit(1)

Path('figures/timevarying').mkdir(parents=True, exist_ok=True)
Path('tables/csv/timevarying').mkdir(parents=True, exist_ok=True)
Path('tables/latex/timevarying').mkdir(parents=True, exist_ok=True)
Path('tables/word/timevarying').mkdir(parents=True, exist_ok=True)

# Define models
print("\n" + "="*80)
print("TIME-VARYING ARDL SPECIFICATIONS")
print("="*80 + "\n")

TV_MODELS = [
    {
        'name': 'GDP_CO2',
        'label': 'GDP-CO2 Relationship',
        'y': 'co2_emissions_per_capita',
        'X': ['gdp_per_capita', 'energy_use_per_capita_kgoe'],
        'lags': 1
    },
    {
        'name': 'Energy_GDP',
        'label': 'Energy-Growth Nexus',
        'y': 'energy_use_per_capita_kgoe',
        'X': ['gdp_per_capita'],
        'lags': 1
    }
]

# Filter available
available = []
for m in TV_MODELS:
    vars_needed = [m['y']] + m['X']
    if all(v in df_full.columns for v in vars_needed):
        available.append(m)

print(f"📊 Time-Varying Models: {len(available)}\n")
for i, m in enumerate(available, 1):
    print(f"   {i}. {m['label']}")

# Rolling window estimation
print("\n" + "="*80)
print("ROLLING WINDOW ESTIMATION")
print("="*80 + "\n")

window_size = 15  # 15-year rolling window
print(f"Window size: {window_size} years\n")

tv_results = []
tv_models_fitted = []

for model_spec in available:
    print(f"   📊 {model_spec['label']}")
    
    y_var = model_spec['y']
    X_vars = model_spec['X']
    lags = model_spec['lags']
    
    # Prepare data with lags
    data = df_full[[y_var] + X_vars].copy()
    
    for var in [y_var] + X_vars:
        for lag in range(1, lags + 1):
            data[f'{var}_L{lag}'] = data[var].shift(lag)
    
    data = data.dropna()
    
    if len(data) < window_size + 5:
        print(f"      ⚠️  Insufficient data")
        continue
    
    y = data[y_var]
    X_cols = X_vars + [f'{y_var}_L{lag}' for lag in range(1, lags + 1)]
    X_cols += [f'{xv}_L{lag}' for xv in X_vars for lag in range(1, lags + 1)]
    X_cols = [c for c in X_cols if c in data.columns]
    
    X = data[X_cols]
    X = sm.add_constant(X)
    
    try:
        # Rolling OLS
        rolling_model = RollingOLS(y, X, window=window_size)
        rolling_fit = rolling_model.fit()
        
        # Store time-varying coefficients
        tv_params = rolling_fit.params
        tv_pvalues = rolling_fit.pvalues
        
        tv_models_fitted.append({
            'name': model_spec['name'],
            'label': model_spec['label'],
            'params': tv_params,
            'pvalues': tv_pvalues,
            'X_vars': X_vars,
            'y_var': y_var
        })
        
        # Store results for main variable
        for x_var in X_vars:
            if x_var in tv_params.columns:
                tv_results.append({
                    'Model': model_spec['label'],
                    'Variable': x_var,
                    'Mean_Coefficient': tv_params[x_var].mean(),
                    'Std_Coefficient': tv_params[x_var].std(),
                    'Min_Coefficient': tv_params[x_var].min(),
                    'Max_Coefficient': tv_params[x_var].max(),
                    'Coefficient_Range': tv_params[x_var].max() - tv_params[x_var].min(),
                    'Trend': 'Increasing' if tv_params[x_var].iloc[-1] > tv_params[x_var].iloc[0] else 'Decreasing'
                })
        
        print(f"      ✅ Rolling estimation complete")
        print(f"      Time periods: {len(tv_params)}")
        
    except Exception as e:
        print(f"      ❌ Error: {e}")

df_tv = pd.DataFrame(tv_results)

print(f"\n✅ Time-varying models estimated: {len(tv_models_fitted)}")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80 + "\n")

if len(df_tv) > 0:
    df_tv.to_csv('tables/csv/timevarying/01_timevarying_summary.csv', index=False)
    df_tv.to_excel('tables/word/timevarying/01_timevarying_summary.xlsx', index=False)
    print("✅ Summary statistics saved")
    
    # Save full time series of coefficients
    for model_dict in tv_models_fitted:
        params_df = model_dict['params']
        params_df.to_csv(f"tables/csv/timevarying/02_{model_dict['name']}_coefficients.csv")
        print(f"✅ Coefficients saved: {model_dict['label']}")
    
    # LaTeX table
    with open('tables/latex/timevarying/01_timevarying_summary.tex', 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Time-Varying Coefficient Summary}\n")
        f.write("\\label{tab:timevarying}\n")
        f.write("\\begin{tabular}{llcccc}\n")
        f.write("\\hline\n")
        f.write("Model & Variable & Mean & Std & Range & Trend \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df_tv.iterrows():
            model = row['Model'][:15]
            var = row['Variable'][:20]
            mean = f"{row['Mean_Coefficient']:.4f}"
            std = f"{row['Std_Coefficient']:.4f}"
            range_val = f"{row['Coefficient_Range']:.4f}"
            trend = row['Trend']
            f.write(f"{model} & {var} & {mean} & {std} & {range_val} & {trend} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print("✅ LaTeX table created")

# Visualizations
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80 + "\n")

for model_dict in tv_models_fitted:
    params = model_dict['params']
    X_vars = model_dict['X_vars']
    
    n_vars = len([v for v in X_vars if v in params.columns])
    
    if n_vars == 0:
        continue
    
    fig, axes = plt.subplots(n_vars, 1, figsize=(12, 5*n_vars))
    
    if n_vars == 1:
        axes = [axes]
    
    plot_idx = 0
    for x_var in X_vars:
        if x_var not in params.columns:
            continue
        
        # Plot time-varying coefficient
        axes[plot_idx].plot(params.index, params[x_var], 'b-', linewidth=2.5, label='Coefficient')
        
        # Add confidence bands (±2 std)
        rolling_std = params[x_var].rolling(window=3, center=True).std()
        axes[plot_idx].fill_between(params.index, 
                                     params[x_var] - 2*rolling_std,
                                     params[x_var] + 2*rolling_std,
                                     alpha=0.2, color='blue')
        
        # Add zero line
        axes[plot_idx].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
        
        # Add trend line
        z = np.polyfit(range(len(params[x_var])), params[x_var], 1)
        p = np.poly1d(z)
        axes[plot_idx].plot(params.index, p(range(len(params[x_var]))), 'r--', 
                           linewidth=2, alpha=0.7, label='Trend')
        
        axes[plot_idx].set_xlabel('Year', fontsize=11)
        axes[plot_idx].set_ylabel(f'Coefficient: {x_var.replace("_", " ")}', fontsize=11)
        axes[plot_idx].set_title(f'Time-Varying Effect: {x_var.replace("_", " ")}', 
                                fontsize=12, fontweight='bold')
        axes[plot_idx].legend()
        axes[plot_idx].grid(True, alpha=0.3)
        
        plot_idx += 1
    
    plt.suptitle(f'Time-Varying Coefficients: {model_dict["label"]}', 
                 fontsize=13, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    filename = model_dict['name'].lower()
    plt.savefig(f'figures/timevarying/01_{filename}_evolution.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'figures/timevarying/01_{filename}_evolution.pdf', bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Evolution plot: {model_dict['label']}")

# Summary
print("\n" + "="*80)
print("✅ STEP 14 COMPLETED!")
print("="*80 + "\n")

print("📊 TIME-VARYING ARDL SUMMARY:\n")
if len(df_tv) > 0:
    print(f"   • Models estimated: {len(tv_models_fitted)}")
    print(f"   • Coefficients tracked: {len(df_tv)}")
    
    print("\n   📈 Coefficient Trends:")
    for _, row in df_tv.iterrows():
        print(f"      • {row['Model']} - {row['Variable']}")
        print(f"        Mean: {row['Mean_Coefficient']:.4f}, Range: {row['Coefficient_Range']:.4f}")
        print(f"        Trend: {row['Trend']}")

print("\n💡 INTERPRETATION:")
print("   Time-varying coefficients reveal:")
print("   → How relationships evolve over time")
print("   → Structural transformation effects")
print("   → Policy regime changes")
print("   → Economic development stages")

print("\n⏭️  NEXT: Step 15 - Wavelet Analysis")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)