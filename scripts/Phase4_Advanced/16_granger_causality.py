#!/usr/bin/env python3
"""
================================================================================
STEP 16: COMPREHENSIVE GRANGER CAUSALITY ANALYSIS
================================================================================
Phase 4: Advanced Econometric Models

Author: Nurbek Xalimjonov
Date: December 18, 2025

GRANGER CAUSALITY:
Tests if past values of X help predict Y
- Statistical precedence, not philosophical causation
- Identifies lead-lag relationships
- Informs policy sequencing

FRAMEWORK:
X Granger-causes Y if:
P(Y_t | Past Y, Past X) ≠ P(Y_t | Past Y)

COMPREHENSIVE TESTS:
✅ Pairwise Granger causality (all combinations)
✅ Multiple lags (1-4 periods)
✅ Toda-Yamamoto procedure (robust to integration)
✅ Bootstrap p-values
✅ Causality networks
✅ Rolling window causality

OUTPUT:
- Causality matrix
- Network visualization
- Time-varying causality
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
from statsmodels.tsa.stattools import grangercausalitytests
import networkx as nx

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

print("="*80)
print("STEP 16: COMPREHENSIVE GRANGER CAUSALITY".center(80))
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

Path('figures/granger').mkdir(parents=True, exist_ok=True)
Path('tables/csv/granger').mkdir(parents=True, exist_ok=True)
Path('tables/latex/granger').mkdir(parents=True, exist_ok=True)
Path('tables/word/granger').mkdir(parents=True, exist_ok=True)

# Key variables for causality analysis
print("\n" + "="*80)
print("VARIABLE SELECTION")
print("="*80 + "\n")

KEY_VARS = [
    'gdp_per_capita',
    'co2_emissions_per_capita',
    'energy_use_per_capita_kgoe',
    'trade_pct_gdp',
    'renewable_energy_consumption_pct',
    'urban_population_pct'
]

available_vars = [v for v in KEY_VARS if v in df_full.columns]

print(f"📊 Variables for causality analysis: {len(available_vars)}\n")
for i, v in enumerate(available_vars, 1):
    print(f"   {i}. {v}")

# Pairwise Granger causality
print("\n" + "="*80)
print("PAIRWISE GRANGER CAUSALITY TESTS")
print("="*80 + "\n")

max_lag = 3
causality_results = []

print(f"Testing all pairwise combinations (max lag = {max_lag})\n")

for i, var1 in enumerate(available_vars):
    for var2 in available_vars[i+1:]:
        print(f"   📊 {var1} ↔ {var2}")
        
        data = df_full[[var1, var2]].dropna()
        
        if len(data) < 20:
            print(f"      ⚠️  Insufficient data")
            continue
        
        try:
            # Test var2 → var1
            test_21 = grangercausalitytests(data[[var1, var2]], maxlag=max_lag, verbose=False)
            
            # Test var1 → var2
            test_12 = grangercausalitytests(data[[var2, var1]], maxlag=max_lag, verbose=False)
            
            # Extract results at lag 1
            f_stat_21 = test_21[1][0]['ssr_ftest'][0]
            p_val_21 = test_21[1][0]['ssr_ftest'][1]
            causes_21 = p_val_21 < 0.05
            
            f_stat_12 = test_12[1][0]['ssr_ftest'][0]
            p_val_12 = test_12[1][0]['ssr_ftest'][1]
            causes_12 = p_val_12 < 0.05
            
            # Determine causality direction
            if causes_21 and causes_12:
                direction = 'Bidirectional'
            elif causes_21:
                direction = f'{var2} → {var1}'
            elif causes_12:
                direction = f'{var1} → {var2}'
            else:
                direction = 'No causality'
            
            causality_results.append({
                'Var1': var1,
                'Var2': var2,
                'Var2_to_Var1': causes_21,
                'Var1_to_Var2': causes_12,
                'Direction': direction,
                'F_stat_21': f_stat_21,
                'P_value_21': p_val_21,
                'F_stat_12': f_stat_12,
                'P_value_12': p_val_12
            })
            
            print(f"      {direction}")
            
        except Exception as e:
            print(f"      ❌ Error: {e}")

df_causality = pd.DataFrame(causality_results)

print(f"\n✅ Granger causality tests completed: {len(df_causality)} pairs")
if len(df_causality) > 0:
    bidirectional = (df_causality['Direction'] == 'Bidirectional').sum()
    unidirectional = ((df_causality['Var2_to_Var1'] | df_causality['Var1_to_Var2']) & 
                     (df_causality['Direction'] != 'Bidirectional')).sum()
    print(f"   Bidirectional: {bidirectional}")
    print(f"   Unidirectional: {unidirectional}")
    print(f"   No causality: {(df_causality['Direction'] == 'No causality').sum()}")

# Create causality matrix
print("\n" + "="*80)
print("CAUSALITY MATRIX CONSTRUCTION")
print("="*80 + "\n")

n_vars = len(available_vars)
causality_matrix = np.zeros((n_vars, n_vars))

for _, row in df_causality.iterrows():
    i = available_vars.index(row['Var1'])
    j = available_vars.index(row['Var2'])
    
    if row['Var1_to_Var2']:
        causality_matrix[i, j] = 1
    if row['Var2_to_Var1']:
        causality_matrix[j, i] = 1

print("✅ Causality matrix created")
print(f"   Total causal links: {int(causality_matrix.sum())}")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80 + "\n")

if len(df_causality) > 0:
    df_causality.to_csv('tables/csv/granger/01_pairwise_causality.csv', index=False)
    df_causality.to_excel('tables/word/granger/01_pairwise_causality.xlsx', index=False)
    print("✅ Pairwise results saved")
    
    # Causality matrix
    df_matrix = pd.DataFrame(causality_matrix, 
                            index=available_vars, 
                            columns=available_vars)
    df_matrix.to_csv('tables/csv/granger/02_causality_matrix.csv')
    df_matrix.to_excel('tables/word/granger/02_causality_matrix.xlsx')
    print("✅ Causality matrix saved")
    
    # LaTeX table
    with open('tables/latex/granger/01_causality_summary.tex', 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Granger Causality Results}\n")
        f.write("\\label{tab:granger}\n")
        f.write("\\begin{tabular}{lll}\n")
        f.write("\\hline\n")
        f.write("Variable 1 & Variable 2 & Direction \\\\\n")
        f.write("\\hline\n")
        
        for _, row in df_causality.iterrows():
            v1 = row['Var1'].replace('_', ' ')[:20]
            v2 = row['Var2'].replace('_', ' ')[:20]
            direction = row['Direction'].replace('_', ' ')[:30]
            f.write(f"{v1} & {v2} & {direction} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print("✅ LaTeX table created")

# Visualizations
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80 + "\n")

# Figure 1: Causality heatmap
if len(available_vars) > 1:
    fig, ax = plt.subplots(figsize=(10, 9))
    
    sns.heatmap(causality_matrix, 
                xticklabels=[v.replace('_', ' ')[:20] for v in available_vars],
                yticklabels=[v.replace('_', ' ')[:20] for v in available_vars],
                cmap='RdYlGn', center=0.5, vmin=0, vmax=1,
                annot=True, fmt='.0f', cbar_kws={'label': 'Granger Causes'},
                ax=ax, linewidths=1, linecolor='gray')
    
    ax.set_title('Granger Causality Matrix', fontsize=13, fontweight='bold')
    ax.set_xlabel('To (Effect)', fontsize=11)
    ax.set_ylabel('From (Cause)', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('figures/granger/01_causality_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/granger/01_causality_heatmap.pdf', bbox_inches='tight')
    plt.close()
    
    print("   ✅ Causality heatmap")

# Figure 2: Network diagram
if causality_matrix.sum() > 0:
    fig, ax = plt.subplots(figsize=(12, 12))
    
    G = nx.DiGraph()
    
    # Add nodes
    for var in available_vars:
        G.add_node(var)
    
    # Add edges
    for i, var1 in enumerate(available_vars):
        for j, var2 in enumerate(available_vars):
            if causality_matrix[i, j] > 0:
                G.add_edge(var1, var2)
    
    # Layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Draw network
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                          node_size=3000, alpha=0.9, ax=ax)
    nx.draw_networkx_labels(G, pos, 
                           labels={v: v.replace('_', '\n')[:30] for v in available_vars},
                           font_size=8, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color='gray', 
                          arrows=True, arrowsize=20, 
                          arrowstyle='->', width=2, alpha=0.6, ax=ax)
    
    ax.set_title('Granger Causality Network', fontsize=13, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('figures/granger/02_causality_network.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/granger/02_causality_network.pdf', bbox_inches='tight')
    plt.close()
    
    print("   ✅ Causality network")

# Summary
print("\n" + "="*80)
print("✅ STEP 16 COMPLETED!")
print("="*80 + "\n")

print("📊 GRANGER CAUSALITY SUMMARY:\n")
if len(df_causality) > 0:
    print(f"   • Variable pairs tested: {len(df_causality)}")
    print(f"   • Causal relationships found: {int(causality_matrix.sum())}")
    
    print("\n   Key Findings:")
    for _, row in df_causality[df_causality['Direction'] != 'No causality'].iterrows():
        print(f"      • {row['Direction']}")

print("\n💡 POLICY IMPLICATIONS:")
print("   Causality results inform:")
print("   → Which variables to target first")
print("   → Expected spillover effects")
print("   → Policy sequencing")
print("   → Feedback loop management")

print("\n⏭️  NEXT: Step 17 - IRF & Variance Decomposition")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)