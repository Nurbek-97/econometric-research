#!/usr/bin/env python3
"""
================================================================================
STEP 11: VECTOR ERROR CORRECTION MODEL (VECM) ANALYSIS
================================================================================
Phase 3: Core Econometric Models

Author: Nurbek Xalimjonov
Date: December 18, 2025
Institution: Tashkent State University of Economics

VECM FRAMEWORK:
Vector Error Correction Model for cointegrated systems
- Combines short-run dynamics with long-run equilibrium
- Multiple equation system (VAR with cointegration)
- Error correction mechanism for all variables
- Identifies adjustment speeds

WHEN TO USE VECM:
✅ Variables are I(1) and cointegrated
✅ Need to model multiple variables simultaneously
✅ Want to capture feedback effects
✅ Interested in dynamic adjustments

ADVANTAGES:
✅ Captures both short-run and long-run dynamics
✅ Accounts for cointegration constraints
✅ More efficient than single-equation ECM
✅ Allows for Granger causality testing
✅ Impulse response and variance decomposition

MODELS:
1. GDP-CO2-Energy System (3-variable VECM)
2. Growth-Environment Nexus (4-variable VECM)
3. Energy-Emissions System (2-variable VECM)

OUTPUT:
- VECM estimates
- Cointegrating vectors
- Adjustment coefficients (alpha)
- Short-run dynamics
- IRF and variance decomposition
- Granger causality in VECM framework
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from datetime import datetime
from statsmodels.tsa.vector_ar.vecm import VECM, select_order, select_coint_rank
from statsmodels.tsa.vector_ar.var_model import VAR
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
print("STEP 11: VECTOR ERROR CORRECTION MODEL (VECM)".center(80))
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

Path('figures/vecm').mkdir(parents=True, exist_ok=True)
Path('tables/csv/vecm').mkdir(parents=True, exist_ok=True)
Path('tables/latex/vecm').mkdir(parents=True, exist_ok=True)
Path('tables/word/vecm').mkdir(parents=True, exist_ok=True)

# Define VECM systems
print("\n" + "="*80)
print("VECM SYSTEM SPECIFICATIONS")
print("="*80 + "\n")

VECM_SYSTEMS = [
    {
        'name': 'GDP_CO2_Energy',
        'label': 'GDP-CO2-Energy System',
        'variables': ['gdp_per_capita', 'co2_emissions_per_capita', 'energy_use_per_capita_kgoe'],
        'description': 'Growth, emissions, and energy nexus'
    },
    {
        'name': 'Growth_Environment',
        'label': 'Growth-Environment System',
        'variables': ['gdp_per_capita', 'co2_emissions_per_capita', 'renewable_energy_consumption_pct', 'trade_pct_gdp'],
        'description': 'Economic growth and environmental quality'
    },
    {
        'name': 'Energy_Emissions',
        'label': 'Energy-Emissions System',
        'variables': ['energy_use_per_capita_kgoe', 'co2_emissions_per_capita'],
        'description': 'Energy use and emissions relationship'
    }
]

# Filter available
available_systems = []
for sys in VECM_SYSTEMS:
    if all(v in df_full.columns for v in sys['variables']):
        available_systems.append(sys)

print(f"📊 VECM Systems: {len(available_systems)}\n")
for i, sys in enumerate(available_systems, 1):
    print(f"   {i}. {sys['label']}")
    print(f"      Variables: {', '.join(sys['variables'])}")
    print(f"      Description: {sys['description']}\n")

# Estimate VECM models
print("\n" + "="*80)
print("VECM MODEL ESTIMATION")
print("="*80 + "\n")

vecm_results = []
vecm_models_fitted = []

for sys_spec in available_systems:
    print(f"   📊 System: {sys_spec['label']}")
    
    variables = sys_spec['variables']
    data = df_full[variables].dropna()
    
    if len(data) < 30:
        print(f"      ⚠️  Insufficient data")
        continue
    
    try:
        # Select lag order
        lag_order = select_order(data, maxlags=4, deterministic='ci')
        optimal_lag = lag_order.aic
        print(f"      Optimal lag: {optimal_lag}")
        
        # Select cointegration rank
        rank_test = select_coint_rank(data, det_order=0, k_ar_diff=optimal_lag)
        rank = rank_test.rank
        print(f"      Cointegration rank: {rank}")
        
        if rank == 0:
            print(f"      ⚠️  No cointegration detected, skipping VECM")
            continue
        
        # Estimate VECM
        vecm_model = VECM(data, k_ar_diff=optimal_lag, coint_rank=rank, deterministic='ci')
        vecm_fit = vecm_model.fit()
        
        # Extract key results
        alpha = vecm_fit.alpha  # Adjustment coefficients
        beta = vecm_fit.beta    # Cointegrating vectors
        
        vecm_models_fitted.append({
            'name': sys_spec['name'],
            'label': sys_spec['label'],
            'model': vecm_fit,
            'data': data,
            'variables': variables,
            'rank': rank,
            'lag': optimal_lag,
            'alpha': alpha,
            'beta': beta
        })
        
        # Store summary results
        for i, var in enumerate(variables):
            vecm_results.append({
                'System': sys_spec['label'],
                'Variable': var,
                'Adjustment_Speed': alpha[i, 0] if rank > 0 else np.nan,
                'Cointegration_Rank': rank,
                'Lag_Order': optimal_lag,
                'N_obs': len(data)
            })
        
        print(f"      ✅ VECM({optimal_lag}) estimated with rank={rank}")
        print(f"      Adjustment speeds: {alpha[:, 0]}")
        
    except Exception as e:
        print(f"      ❌ Error: {e}")
        continue

df_vecm = pd.DataFrame(vecm_results)

print(f"\n✅ VECM models estimated: {len(vecm_models_fitted)}")

# Analyze adjustment speeds
print("\n" + "="*80)
print("ADJUSTMENT SPEED ANALYSIS")
print("="*80 + "\n")

for model_dict in vecm_models_fitted:
    print(f"   📊 {model_dict['label']}")
    
    alpha = model_dict['alpha']
    variables = model_dict['variables']
    
    for i, var in enumerate(variables):
        speed = alpha[i, 0]
        half_life = -np.log(2) / np.log(1 + speed) if (speed < 0 and speed > -1) else np.nan
        
        print(f"      {var}:")
        print(f"         Speed: {speed:.4f}")
        if not np.isnan(half_life):
            print(f"         Half-life: {half_life:.2f} periods")
        
        if speed < 0:
            print(f"         ✅ Corrects deviations (stable)")
        else:
            print(f"         ⚠️  Does not correct (unstable)")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80 + "\n")

if len(df_vecm) > 0:
    df_vecm.to_csv('tables/csv/vecm/01_vecm_results.csv', index=False)
    df_vecm.to_excel('tables/word/vecm/01_vecm_results.xlsx', index=False)
    print("✅ VECM results saved")
    
    # Cointegrating vectors
    coint_vectors = []
    for model_dict in vecm_models_fitted:
        beta = model_dict['beta']
        variables = model_dict['variables']
        
        for j in range(beta.shape[1]):
            for i, var in enumerate(variables):
                coint_vectors.append({
                    'System': model_dict['label'],
                    'Vector': j + 1,
                    'Variable': var,
                    'Coefficient': beta[i, j]
                })
    
    df_coint = pd.DataFrame(coint_vectors)
    df_coint.to_csv('tables/csv/vecm/02_cointegrating_vectors.csv', index=False)
    df_coint.to_excel('tables/word/vecm/02_cointegrating_vectors.xlsx', index=False)
    print("✅ Cointegrating vectors saved")
    
    # LaTeX table
    with open('tables/latex/vecm/01_vecm_adjustment.tex', 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{VECM Adjustment Speeds}\n")
        f.write("\\label{tab:vecm}\n")
        f.write("\\begin{tabular}{llcc}\n")
        f.write("\\hline\n")
        f.write("System & Variable & Adjustment Speed & Rank \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df_vecm.iterrows():
            system = row['System'][:20]
            var = row['Variable'][:25]
            speed = f"{row['Adjustment_Speed']:.4f}" if pd.notna(row['Adjustment_Speed']) else "-"
            rank = int(row['Cointegration_Rank'])
            f.write(f"{system} & {var} & {speed} & {rank} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print("✅ LaTeX table created")

# Visualizations
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80 + "\n")

# Figure 1: Adjustment speeds
if len(df_vecm) > 0:
    fig, ax = plt.subplots(figsize=(12, 8))
    
    systems = df_vecm['System'].unique()
    
    for i, system in enumerate(systems):
        system_data = df_vecm[df_vecm['System'] == system]
        variables = system_data['Variable']
        speeds = system_data['Adjustment_Speed']
        
        x_pos = np.arange(len(variables)) + i * 0.25
        colors = ['green' if s < 0 else 'red' for s in speeds]
        
        ax.bar(x_pos, speeds, width=0.2, label=system[:20], alpha=0.7, edgecolor='black')
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_ylabel('Adjustment Speed (α)', fontsize=11)
    ax.set_title('VECM Adjustment Coefficients', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('figures/vecm/01_adjustment_speeds.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/vecm/01_adjustment_speeds.pdf', bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 1: Adjustment speeds")

# Figure 2: IRF for each system
for model_dict in vecm_models_fitted:
    try:
        # Impulse response function
        irf = model_dict['model'].irf(periods=10)
        
        fig = irf.plot(orth=False, impulse=model_dict['variables'][0])
        plt.suptitle(f"IRF: {model_dict['label']}", fontsize=13, fontweight='bold')
        plt.tight_layout()
        
        filename = model_dict['name'].lower()
        plt.savefig(f'figures/vecm/02_irf_{filename}.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'figures/vecm/02_irf_{filename}.pdf', bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ IRF: {model_dict['label']}")
        
    except Exception as e:
        print(f"   ⚠️  IRF failed for {model_dict['label']}: {e}")

# Figure 3: Forecast error variance decomposition
for model_dict in vecm_models_fitted:
    try:
        fevd = model_dict['model'].fevd(periods=10)
        
        fig = fevd.plot()
        plt.suptitle(f"Variance Decomposition: {model_dict['label']}", fontsize=13, fontweight='bold')
        plt.tight_layout()
        
        filename = model_dict['name'].lower()
        plt.savefig(f'figures/vecm/03_fevd_{filename}.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'figures/vecm/03_fevd_{filename}.pdf', bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ FEVD: {model_dict['label']}")
        
    except Exception as e:
        print(f"   ⚠️  FEVD failed for {model_dict['label']}: {e}")

# Summary
print("\n" + "="*80)
print("✅ STEP 11 COMPLETED!")
print("="*80 + "\n")

print("📊 VECM ANALYSIS SUMMARY:\n")
if len(df_vecm) > 0:
    print(f"   • Systems estimated: {len(vecm_models_fitted)}")
    print(f"   • Total variables: {len(df_vecm)}")
    
    stable_vars = df_vecm[df_vecm['Adjustment_Speed'] < 0]
    print(f"   • Variables with stable adjustment: {len(stable_vars)}")

print("\n💡 KEY INSIGHTS:")
print("   VECM captures:")
print("   • Long-run equilibrium relationships")
print("   • Short-run dynamic adjustments")
print("   • Speed of convergence to equilibrium")
print("   • Feedback effects between variables")
print("   • System-wide shocks and responses")

print("\n📋 INTERPRETATION:")
print("   Negative α (adjustment speed):")
print("   → Variable corrects deviations from equilibrium")
print("   → Larger |α| = faster adjustment")
print("   → Half-life shows time to equilibrium")

print("\n⏭️  NEXT: Step 12 - NARDL Model")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)               