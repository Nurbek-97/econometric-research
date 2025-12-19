#!/usr/bin/env python3
"""
================================================================================
STEP 9: ENVIRONMENTAL KUZNETS CURVE (EKC) ANALYSIS
================================================================================
Phase 3: Core Econometric Models

Author: Nurbek Xalimjonov
Date: December 18, 2025

EKC HYPOTHESIS:
Inverted-U relationship between GDP per capita and pollution
- Rising phase: Pollution increases with GDP growth
- Turning point: Peak pollution level
- Declining phase: Pollution decreases as GDP continues growing

MODELS:
1. CO2 Basic EKC: CO2 = β₀ + β₁·GDP + β₂·GDP²
2. CO2 Extended: + Energy + Trade + Urbanization
3. PM2.5 EKC
4. N2O EKC

OUTPUT:
- EKC coefficient estimates
- Turning points with confidence intervals
- EKC curve visualizations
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
print("STEP 9: ENVIRONMENTAL KUZNETS CURVE (EKC) ANALYSIS".center(80))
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

Path('figures/ekc').mkdir(parents=True, exist_ok=True)
Path('tables/csv/ekc').mkdir(parents=True, exist_ok=True)
Path('tables/latex/ekc').mkdir(parents=True, exist_ok=True)
Path('tables/word/ekc').mkdir(parents=True, exist_ok=True)

# Create GDP squared
print("\n" + "="*80)
print("CREATING GDP POLYNOMIAL TERMS")
print("="*80 + "\n")

if 'gdp_per_capita' in df_full.columns:
    df_full['gdp_pc_sq'] = df_full['gdp_per_capita'] ** 2
    df_full['gdp_pc_cu'] = df_full['gdp_per_capita'] ** 3
    print("✅ GDP squared and cubed terms created")

# Define models
EKC_MODELS = [
    {
        'name': 'CO2_Basic',
        'label': 'CO2 Basic EKC',
        'y': 'co2_emissions_per_capita',
        'x': ['gdp_per_capita', 'gdp_pc_sq'],
        'controls': []
    },
    {
        'name': 'CO2_Extended',
        'label': 'CO2 Extended EKC',
        'y': 'co2_emissions_per_capita',
        'x': ['gdp_per_capita', 'gdp_pc_sq'],
        'controls': ['energy_use_per_capita_kgoe', 'trade_pct_gdp', 'urban_population_pct']
    },
    {
        'name': 'PM25',
        'label': 'PM2.5 EKC',
        'y': 'pm25_air_pollution_ugm3',
        'x': ['gdp_per_capita', 'gdp_pc_sq'],
        'controls': ['urban_population_pct']
    }
]

# Filter available
available = []
for m in EKC_MODELS:
    vars_needed = [m['y']] + m['x'] + m['controls']
    if all(v in df_full.columns for v in vars_needed):
        available.append(m)

print(f"\n📊 EKC Models: {len(available)}\n")
for i, m in enumerate(available, 1):
    print(f"   {i}. {m['label']}")

# Estimate models
print("\n" + "="*80)
print("EKC MODEL ESTIMATION")
print("="*80 + "\n")

results = []
models_fitted = []

for model_spec in available:
    print(f"   📊 {model_spec['label']}")
    
    y_var = model_spec['y']
    x_vars = model_spec['x'] + model_spec['controls']
    
    data = df_full[[y_var] + x_vars + ['year']].dropna()
    
    if len(data) < 20:
        print(f"      ⚠️  Insufficient data")
        continue
    
    y = data[y_var].values
    X = data[x_vars].values
    X = sm.add_constant(X)
    
    try:
        model = OLS(y, X).fit()
        
        # Extract coefficients
        beta1 = model.params[1]  # GDP
        beta2 = model.params[2]  # GDP²
        
        p1 = model.pvalues[1]
        p2 = model.pvalues[2]
        
        # EKC test: β₁ > 0, β₂ < 0
        ekc_holds = (beta1 > 0 and beta2 < 0 and p1 < 0.1 and p2 < 0.1)
        
        # Turning point
        if beta2 != 0:
            tp = -beta1 / (2 * beta2)
            gdp_min = data['gdp_per_capita'].min()
            gdp_max = data['gdp_per_capita'].max()
            tp_valid = gdp_min <= tp <= gdp_max
        else:
            tp = np.nan
            tp_valid = False
        
        models_fitted.append({
            'name': model_spec['name'],
            'label': model_spec['label'],
            'model': model,
            'data': data,
            'y_var': y_var
        })
        
        results.append({
            'Model': model_spec['label'],
            'GDP_Coef': beta1,
            'GDP_Pvalue': p1,
            'GDP_Sq_Coef': beta2,
            'GDP_Sq_Pvalue': p2,
            'Turning_Point': tp,
            'TP_Valid': tp_valid,
            'EKC_Confirmed': ekc_holds,
            'R_squared': model.rsquared,
            'N_obs': len(data)
        })
        
        status = "✅ EKC Confirmed" if ekc_holds else "❌ EKC Not Confirmed"
        print(f"      {status}")
        if tp_valid:
            print(f"      Turning point: ${tp:,.0f} per capita")
        
    except Exception as e:
        print(f"      ❌ Error: {e}")

df_results = pd.DataFrame(results)

print(f"\n✅ Models estimated: {len(models_fitted)}")
if len(df_results) > 0:
    ekc_count = df_results['EKC_Confirmed'].sum()
    print(f"   EKC confirmed: {ekc_count} / {len(df_results)}")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80 + "\n")

if len(df_results) > 0:
    df_results.to_csv('tables/csv/ekc/01_ekc_results.csv', index=False)
    df_results.to_excel('tables/word/ekc/01_ekc_results.xlsx', index=False)
    print("✅ Results saved")
    
    # LaTeX table
    with open('tables/latex/ekc/01_ekc_results.tex', 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Environmental Kuznets Curve Test Results}\n")
        f.write("\\label{tab:ekc}\n")
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\hline\n")
        f.write("Model & GDP Coef & GDP² Coef & Turning Point & EKC \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df_results.iterrows():
            model = row['Model'][:20]
            b1 = f"{row['GDP_Coef']:.4f}" if pd.notna(row['GDP_Coef']) else "-"
            b2 = f"{row['GDP_Sq_Coef']:.2e}" if pd.notna(row['GDP_Sq_Coef']) else "-"
            tp = f"\\${row['Turning_Point']:,.0f}" if pd.notna(row['Turning_Point']) and row['TP_Valid'] else "N/A"
            ekc = "Yes" if row['EKC_Confirmed'] else "No"
            f.write(f"{model} & {b1} & {b2} & {tp} & {ekc} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print("✅ LaTeX table created")

# Visualizations
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80 + "\n")

if len(models_fitted) > 0:
    # Figure 1: EKC curves
    n_models = len(models_fitted)
    fig, axes = plt.subplots(1, n_models, figsize=(7*n_models, 6))
    
    if n_models == 1:
        axes = [axes]
    
    for i, model_dict in enumerate(models_fitted):
        data = model_dict['data']
        model = model_dict['model']
        
        # Scatter actual data
        axes[i].scatter(data['gdp_per_capita'], data[model_dict['y_var']], 
                       alpha=0.6, s=80, edgecolors='black', label='Actual')
        
        # Plot fitted curve
        gdp_range = np.linspace(data['gdp_per_capita'].min(), 
                               data['gdp_per_capita'].max(), 100)
        
        # Predict (simplified - using GDP terms only)
        beta0 = model.params[0]
        beta1 = model.params[1]
        beta2 = model.params[2]
        
        y_pred = beta0 + beta1 * gdp_range + beta2 * (gdp_range ** 2)
        
        axes[i].plot(gdp_range, y_pred, 'r-', linewidth=2.5, label='EKC Curve')
        
        # Mark turning point
        result = df_results[df_results['Model'] == model_dict['label']]
        if len(result) > 0 and result['TP_Valid'].iloc[0]:
            tp = result['Turning_Point'].iloc[0]
            tp_y = beta0 + beta1 * tp + beta2 * (tp ** 2)
            axes[i].plot(tp, tp_y, 'go', markersize=12, label=f'Turning Point\n${tp:,.0f}')
        
        axes[i].set_xlabel('GDP per capita (USD)', fontsize=11)
        axes[i].set_ylabel(model_dict['y_var'].replace('_', ' '), fontsize=11)
        axes[i].set_title(model_dict['label'], fontsize=12, fontweight='bold')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/ekc/01_ekc_curves.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/ekc/01_ekc_curves.pdf', bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 1: EKC curves")
    
    # Figure 2: Coefficient comparison
    if len(df_results) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        models = df_results['Model']
        
        # GDP coefficients
        colors1 = ['green' if b > 0 else 'red' for b in df_results['GDP_Coef']]
        ax1.barh(range(len(models)), df_results['GDP_Coef'], 
                color=colors1, alpha=0.7, edgecolor='black')
        ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax1.set_xlabel('GDP Coefficient', fontsize=11)
        ax1.set_title('Linear Term (β₁)', fontsize=12, fontweight='bold')
        ax1.set_yticks(range(len(models)))
        ax1.set_yticklabels(models, fontsize=10)
        ax1.grid(True, alpha=0.3, axis='x')
        
        # GDP² coefficients
        colors2 = ['green' if b < 0 else 'red' for b in df_results['GDP_Sq_Coef']]
        ax2.barh(range(len(models)), df_results['GDP_Sq_Coef'],
                color=colors2, alpha=0.7, edgecolor='black')
        ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax2.set_xlabel('GDP² Coefficient', fontsize=11)
        ax2.set_title('Quadratic Term (β₂)', fontsize=12, fontweight='bold')
        ax2.set_yticks(range(len(models)))
        ax2.set_yticklabels(models, fontsize=10)
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig('figures/ekc/02_coefficient_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig('figures/ekc/02_coefficient_comparison.pdf', bbox_inches='tight')
        plt.close()
        print("   ✅ Figure 2: Coefficient comparison")

# Summary
print("\n" + "="*80)
print("✅ STEP 9 COMPLETED!")
print("="*80 + "\n")

print("📊 EKC ANALYSIS SUMMARY:\n")
if len(df_results) > 0:
    print(f"   • Models tested: {len(df_results)}")
    print(f"   • EKC confirmed: {df_results['EKC_Confirmed'].sum()}")
    
    confirmed = df_results[df_results['EKC_Confirmed'] == True]
    if len(confirmed) > 0:
        print("\n   ✅ EKC Confirmed for:")
        for _, row in confirmed.iterrows():
            print(f"      • {row['Model']}")
            if row['TP_Valid']:
                print(f"        Turning point: ${row['Turning_Point']:,.0f} per capita")
    
    not_confirmed = df_results[df_results['EKC_Confirmed'] == False]
    if len(not_confirmed) > 0:
        print("\n   ❌ EKC Not Confirmed for:")
        for _, row in not_confirmed.iterrows():
            print(f"      • {row['Model']}")

print("\n💡 POLICY IMPLICATIONS:")
if len(confirmed) > 0:
    print("   ✅ Inverted-U relationship exists")
    print("   → Economic growth can eventually reduce pollution")
    print("   → Need policies to reach turning point faster")
    print("   → Promote clean technology adoption")
else:
    print("   ⚠️  No clear EKC pattern")
    print("   → Pollution may continue rising with growth")
    print("   → Urgent need for environmental policies")

print("\n⏭️  NEXT: Step 10 - Granger Causality & IRF")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)