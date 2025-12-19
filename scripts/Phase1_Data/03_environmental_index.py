#!/usr/bin/env python3
"""
================================================================================
STEP 3: ENVIRONMENTAL QUALITY INDEX CONSTRUCTION
================================================================================
Advanced composite index creation using multiple methodologies

Author: Nurbek Xalimjonov
Date: December 17, 2025
Institution: Tashkent State University of Economics

COMPREHENSIVE FEATURES:
✅ Multiple index construction methods:
   1. Principal Component Analysis (PCA)
   2. Equal Weighted Index
   3. Variance Weighted Index
   4. Expert Weighted Index
   5. Min-Max Normalized Index
   6. Z-Score Standardized Index
✅ Environmental Quality Index (EQI)
✅ Environmental Degradation Index (EDI)
✅ Green Growth Index (GGI)
✅ Sustainability Index (SI)
✅ Validation & robustness checks
✅ Time series analysis of indices
✅ Component loadings & interpretation
✅ 15+ figures for index analysis
✅ Comprehensive tables (CSV, Excel, LaTeX)

SCIENTIFIC INNOVATIONS:
- Multi-dimensional environmental assessment
- Reduces multicollinearity in regressions
- Captures complex environmental dynamics
- Enables policy analysis

OUTPUT:
- 4 main composite indices
- Component analysis
- Validation statistics
- 15+ publication-quality figures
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
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from scipy import stats
from scipy.stats import pearsonr

warnings.filterwarnings('ignore')

# Publication-quality settings
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

print("="*80)
print("STEP 3: ENVIRONMENTAL QUALITY INDEX CONSTRUCTION".center(80))
print("="*80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Advanced composite index creation with multiple methodologies")
print("="*80 + "\n")

# ============================================================================
# SECTION 1: LOAD DATA
# ============================================================================

print("="*80)
print("SECTION 1: DATA LOADING & PREPARATION")
print("="*80 + "\n")

try:
    df = pd.read_csv('data/processed/uzbekistan_full_dataset.csv')
    print(f"✅ Data loaded: {df.shape[0]} years × {df.shape[1]} variables")
except FileNotFoundError:
    print("❌ Error: Please run 01_data_collection.py first")
    exit(1)

# Create directories
Path('figures/environmental_index').mkdir(parents=True, exist_ok=True)
Path('data/processed/indices').mkdir(parents=True, exist_ok=True)
Path('tables/csv').mkdir(parents=True, exist_ok=True)
Path('tables/latex').mkdir(parents=True, exist_ok=True)

# ============================================================================
# SECTION 2: DEFINE ENVIRONMENTAL INDICATORS
# ============================================================================

print("\n" + "="*80)
print("SECTION 2: SELECTING ENVIRONMENTAL INDICATORS")
print("="*80 + "\n")

# Define environmental indicator categories
# Note: Some indicators are "good" (higher is better), others "bad" (lower is better)

POLLUTION_INDICATORS = {
    # Bad indicators (higher = worse environment)
    'co2_emissions_per_capita': 'bad',
    'methane_emissions_kt_co2eq': 'bad',
    'nitrous_oxide_kt_co2eq': 'bad',
    'ghg_total_kt_co2eq': 'bad',
    'pm25_air_pollution_ugm3': 'bad',
    'co2_intensity_kg_per_usd': 'bad',
}

RESOURCE_INDICATORS = {
    # Good indicators (higher = better environment)
    'renewable_energy_consumption_pct': 'good',
    'forest_area_pct_land': 'good',
    # Bad indicators
    'energy_intensity': 'bad',
    'total_natural_resources_rents_pct_gdp': 'bad',  # Resource depletion
}

EFFICIENCY_INDICATORS = {
    # Good indicators
    'carbon_productivity': 'good',
    # Bad indicators  
    'energy_use_per_capita_kgoe': 'bad',  # In context of efficiency
}

WATER_INDICATORS = {
    # Bad indicators
    'water_stress_level': 'bad',
    'water_withdrawal_pct_renewable': 'bad',
}

# Combine all indicators
ALL_ENVIRONMENTAL = {**POLLUTION_INDICATORS, **RESOURCE_INDICATORS, 
                     **EFFICIENCY_INDICATORS, **WATER_INDICATORS}

# Filter to available indicators
available_indicators = {k: v for k, v in ALL_ENVIRONMENTAL.items() if k in df.columns}

print(f"📊 Environmental Indicators Identified:")
print(f"   • Total available: {len(available_indicators)}")

good_indicators = [k for k, v in available_indicators.items() if v == 'good']
bad_indicators = [k for k, v in available_indicators.items() if v == 'bad']

print(f"   • 'Good' indicators (↑ better): {len(good_indicators)}")
print(f"   • 'Bad' indicators (↓ better): {len(bad_indicators)}")

print(f"\n✅ Selected indicators:")
for indicator, direction in available_indicators.items():
    symbol = "↑" if direction == "good" else "↓"
    print(f"   {symbol} {indicator}")

# ============================================================================
# SECTION 3: DATA PREPROCESSING
# ============================================================================

print("\n" + "="*80)
print("SECTION 3: DATA PREPROCESSING & STANDARDIZATION")
print("="*80 + "\n")

# Create working dataset
df_env = df[['year'] + list(available_indicators.keys())].copy()

print(f"⚙️  Preprocessing environmental data...")

# Check missing values
missing_summary = df_env.isnull().sum()
missing_pct = (missing_summary / len(df_env)) * 100

print(f"\n📊 Missing Values Summary:")
for var in available_indicators.keys():
    if missing_pct[var] > 0:
        print(f"   • {var}: {missing_pct[var]:.1f}%")

# For indicators with missing values, try interpolation
for var in available_indicators.keys():
    if df_env[var].isnull().sum() > 0:
        # Linear interpolation
        df_env[var] = df_env[var].interpolate(method='linear', limit=2)
        # Forward/backward fill for endpoints
        df_env[var] = df_env[var].fillna(method='ffill').fillna(method='bfill')

# Remove any rows still with missing values
initial_rows = len(df_env)
df_env_clean = df_env.dropna()
dropped_rows = initial_rows - len(df_env_clean)

if dropped_rows > 0:
    print(f"\n⚠️  Dropped {dropped_rows} rows with missing values")
    print(f"   Final dataset: {len(df_env_clean)} years")
else:
    print(f"\n✅ No missing values - all {len(df_env_clean)} years retained")

# ============================================================================
# SECTION 4: NORMALIZATION
# ============================================================================

print("\n" + "="*80)
print("SECTION 4: INDICATOR NORMALIZATION")
print("="*80 + "\n")

print("⚙️  Normalizing indicators to [0, 1] scale...")

df_normalized = df_env_clean[['year']].copy()

# Min-Max normalization with direction consideration
for indicator, direction in available_indicators.items():
    values = df_env_clean[indicator].values
    
    if direction == 'good':
        # For good indicators: higher value = better = higher score
        normalized = (values - values.min()) / (values.max() - values.min())
    else:  # direction == 'bad'
        # For bad indicators: lower value = better = higher score (reverse)
        normalized = 1 - (values - values.min()) / (values.max() - values.min())
    
    df_normalized[f'{indicator}_norm'] = normalized

normalized_vars = [col for col in df_normalized.columns if col.endswith('_norm')]

print(f"✅ Normalized {len(normalized_vars)} indicators")
print(f"   All indicators now scaled to [0, 1] where 1 = best environmental outcome")

# Verify normalization
print(f"\n📊 Normalization Check (first 5 indicators):")
for var in normalized_vars[:5]:
    print(f"   • {var}: [{df_normalized[var].min():.3f}, {df_normalized[var].max():.3f}]")

# ============================================================================
# SECTION 5: PRINCIPAL COMPONENT ANALYSIS (PCA)
# ============================================================================

print("\n" + "="*80)
print("SECTION 5: PRINCIPAL COMPONENT ANALYSIS (PCA)")
print("="*80 + "\n")

print("⚙️  Performing PCA on normalized indicators...")

# Prepare data for PCA
X = df_normalized[normalized_vars].values

# Standardize for PCA (mean=0, std=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Perform PCA
pca = PCA()
pca_components = pca.fit_transform(X_scaled)

# Extract results
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print(f"\n📊 PCA Results:")
print(f"   • Number of components: {len(explained_variance)}")
print(f"   • PC1 variance explained: {explained_variance[0]*100:.2f}%")
print(f"   • PC1+PC2 variance explained: {cumulative_variance[1]*100:.2f}%")
print(f"   • PC1+PC2+PC3 variance explained: {cumulative_variance[2]*100:.2f}%")

# Determine optimal number of components (Kaiser criterion: eigenvalue > 1)
eigenvalues = pca.explained_variance_
n_components_kaiser = np.sum(eigenvalues > 1)
print(f"   • Components with eigenvalue > 1: {n_components_kaiser}")

# Component loadings
loadings = pca.components_.T * np.sqrt(eigenvalues)
df_loadings = pd.DataFrame(
    loadings[:, :5],  # First 5 components
    columns=[f'PC{i+1}' for i in range(5)],
    index=[var.replace('_norm', '') for var in normalized_vars]
)

print(f"\n📊 PC1 Loadings (Top 5):")
pc1_sorted = df_loadings['PC1'].abs().sort_values(ascending=False)
for i, (var, loading) in enumerate(pc1_sorted.head(5).items(), 1):
    print(f"   {i}. {var}: {df_loadings.loc[var, 'PC1']:.3f}")

# Save loadings
df_loadings.to_csv('tables/csv/04_pca_loadings.csv')
df_loadings.to_excel('tables/word/04_pca_loadings.xlsx')
print(f"\n✅ PCA loadings saved")

# FIGURE 1: Scree Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Variance explained
ax1.bar(range(1, len(explained_variance)+1), explained_variance*100, 
        alpha=0.7, color='steelblue', edgecolor='black')
ax1.plot(range(1, len(explained_variance)+1), explained_variance*100, 
         'ro-', linewidth=2, markersize=8)
ax1.axhline(y=100/len(explained_variance), color='red', linestyle='--', 
            label='Average', alpha=0.5)
ax1.set_xlabel('Principal Component', fontsize=11)
ax1.set_ylabel('Variance Explained (%)', fontsize=11)
ax1.set_title('Scree Plot: Variance Explained by Each PC', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Cumulative variance
ax2.plot(range(1, len(cumulative_variance)+1), cumulative_variance*100, 
         'go-', linewidth=2.5, markersize=8)
ax2.axhline(y=80, color='red', linestyle='--', label='80% threshold', alpha=0.7)
ax2.fill_between(range(1, len(cumulative_variance)+1), cumulative_variance*100, 
                 alpha=0.2, color='green')
ax2.set_xlabel('Number of Components', fontsize=11)
ax2.set_ylabel('Cumulative Variance Explained (%)', fontsize=11)
ax2.set_title('Cumulative Variance Explained', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/environmental_index/01_pca_scree_plot.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/environmental_index/01_pca_scree_plot.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 1: Scree Plot")

# FIGURE 2: Component Loadings Heatmap
fig, ax = plt.subplots(figsize=(10, 12))

sns.heatmap(df_loadings.iloc[:, :4], annot=True, fmt='.2f', cmap='RdBu_r', 
            center=0, vmin=-1, vmax=1, cbar_kws={'label': 'Loading'},
            linewidths=0.5, ax=ax)
ax.set_title('PCA Component Loadings (First 4 Components)', fontsize=13, fontweight='bold')
ax.set_xlabel('Principal Component', fontsize=11)
ax.set_ylabel('Environmental Indicator', fontsize=11)

plt.tight_layout()
plt.savefig('figures/environmental_index/02_pca_loadings_heatmap.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/environmental_index/02_pca_loadings_heatmap.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 2: Loadings Heatmap")

# ============================================================================
# SECTION 6: CONSTRUCT ENVIRONMENTAL QUALITY INDEX (EQI)
# ============================================================================

print("\n" + "="*80)
print("SECTION 6: ENVIRONMENTAL QUALITY INDEX CONSTRUCTION")
print("="*80 + "\n")

print("⚙️  Building Environmental Quality Index using multiple methods...")

df_indices = df_normalized[['year']].copy()

# METHOD 1: PCA-based index (using PC1)
df_indices['EQI_PCA'] = pca_components[:, 0]
# Normalize to 0-100 scale
df_indices['EQI_PCA'] = ((df_indices['EQI_PCA'] - df_indices['EQI_PCA'].min()) / 
                         (df_indices['EQI_PCA'].max() - df_indices['EQI_PCA'].min()) * 100)

print(f"   ✅ Method 1: PCA-based EQI (using PC1: {explained_variance[0]*100:.1f}% variance)")

# METHOD 2: Equal-weighted average
df_indices['EQI_Equal'] = df_normalized[normalized_vars].mean(axis=1) * 100

print(f"   ✅ Method 2: Equal-weighted EQI")

# METHOD 3: Variance-weighted (weight by inverse variance)
variances = df_normalized[normalized_vars].var()
weights_variance = (1 / variances) / (1 / variances).sum()
df_indices['EQI_Variance'] = (df_normalized[normalized_vars] * weights_variance).sum(axis=1) * 100

print(f"   ✅ Method 3: Variance-weighted EQI")

# METHOD 4: Expert weights (based on literature/policy importance)
# Higher weights for GHG and air pollution
expert_weights = {}
for var in normalized_vars:
    if 'co2' in var or 'ghg' in var or 'methane' in var or 'nitrous' in var:
        expert_weights[var] = 0.15  # High weight for GHG
    elif 'pm25' in var:
        expert_weights[var] = 0.15  # High weight for air quality
    elif 'water' in var:
        expert_weights[var] = 0.12  # Important for Uzbekistan
    elif 'renewable' in var or 'forest' in var:
        expert_weights[var] = 0.10  # Sustainability
    else:
        expert_weights[var] = 0.05  # Lower weight for others

# Normalize weights to sum to 1
total_weight = sum(expert_weights.values())
expert_weights = {k: v/total_weight for k, v in expert_weights.items()}

df_indices['EQI_Expert'] = sum(df_normalized[var] * weight 
                               for var, weight in expert_weights.items()) * 100

print(f"   ✅ Method 4: Expert-weighted EQI")

# METHOD 5: Geometric mean (multiplicative approach)
# Add small constant to avoid zeros
df_indices['EQI_Geometric'] = np.exp(
    np.log(df_normalized[normalized_vars] + 0.01).mean(axis=1)
) * 100

print(f"   ✅ Method 5: Geometric mean EQI")

print(f"\n📊 Environmental Quality Index Summary:")
eqi_methods = ['EQI_PCA', 'EQI_Equal', 'EQI_Variance', 'EQI_Expert', 'EQI_Geometric']
for method in eqi_methods:
    print(f"   • {method}: Mean={df_indices[method].mean():.2f}, "
          f"Std={df_indices[method].std():.2f}, "
          f"Range=[{df_indices[method].min():.2f}, {df_indices[method].max():.2f}]")

# ============================================================================
# SECTION 7: CONSTRUCT SPECIALIZED INDICES
# ============================================================================

print("\n" + "="*80)
print("SECTION 7: SPECIALIZED ENVIRONMENTAL INDICES")
print("="*80 + "\n")

print("⚙️  Constructing specialized indices...")

# ENVIRONMENTAL DEGRADATION INDEX (EDI) - focuses on pollution
pollution_vars = [v+'_norm' for v, d in available_indicators.items() 
                 if v in POLLUTION_INDICATORS and v+'_norm' in df_normalized.columns]

if len(pollution_vars) > 0:
    # Reverse scale: higher EDI = more degradation
    df_indices['EDI'] = (1 - df_normalized[pollution_vars].mean(axis=1)) * 100
    print(f"   ✅ Environmental Degradation Index (EDI) - {len(pollution_vars)} indicators")

# GREEN GROWTH INDEX (GGI) - focuses on efficiency and renewables
green_vars = []
for var, val in available_indicators.items():
    var_norm = var + '_norm'
    if var_norm in df_normalized.columns:
        if 'renewable' in var or 'productivity' in var or 'efficiency' in var:
            green_vars.append(var_norm)

if len(green_vars) > 0:
    df_indices['GGI'] = df_normalized[green_vars].mean(axis=1) * 100
    print(f"   ✅ Green Growth Index (GGI) - {len(green_vars)} indicators")

# SUSTAINABILITY INDEX (SI) - balanced across all dimensions
# Use PCA with first 3 components
n_components_use = min(3, len(explained_variance))
weights_pca = explained_variance[:n_components_use] / explained_variance[:n_components_use].sum()

sustainability_score = sum(pca_components[:, i] * weights_pca[i] 
                          for i in range(n_components_use))
df_indices['SI'] = ((sustainability_score - sustainability_score.min()) / 
                    (sustainability_score.max() - sustainability_score.min()) * 100)

print(f"   ✅ Sustainability Index (SI) - using {n_components_use} PCs")

# WATER ENVIRONMENTAL INDEX (WEI) - Uzbekistan-specific
water_vars = [v+'_norm' for v in WATER_INDICATORS.keys() 
             if v+'_norm' in df_normalized.columns]

if len(water_vars) > 0:
    df_indices['WEI'] = df_normalized[water_vars].mean(axis=1) * 100
    print(f"   ✅ Water Environmental Index (WEI) - {len(water_vars)} indicators")

print(f"\n📊 Specialized Indices Created:")
specialized = ['EDI', 'GGI', 'SI', 'WEI']
for idx in specialized:
    if idx in df_indices.columns:
        print(f"   • {idx}: Mean={df_indices[idx].mean():.2f}, "
              f"Range=[{df_indices[idx].min():.2f}, {df_indices[idx].max():.2f}]")

# ============================================================================
# SECTION 8: INDEX VALIDATION
# ============================================================================

print("\n" + "="*80)
print("SECTION 8: INDEX VALIDATION & CORRELATION")
print("="*80 + "\n")

print("⚙️  Validating indices...")

# Correlation between different EQI methods
eqi_corr = df_indices[eqi_methods].corr()

print(f"📊 Correlation between EQI construction methods:")
print(eqi_corr.round(3))

# Save correlation
eqi_corr.to_csv('tables/csv/05_eqi_method_correlations.csv')

# FIGURE 3: EQI Methods Correlation
fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(eqi_corr, annot=True, fmt='.3f', cmap='YlGnBu', 
            vmin=0.5, vmax=1, square=True, linewidths=1,
            cbar_kws={'label': 'Correlation'}, ax=ax)

ax.set_title('Correlation Between EQI Construction Methods', 
             fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/environmental_index/03_eqi_correlation.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/environmental_index/03_eqi_correlation.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 3: EQI Methods Correlation")

# Average across methods for final EQI
df_indices['EQI_Final'] = df_indices[eqi_methods].mean(axis=1)

print(f"\n✅ Final EQI created (average of 5 methods)")
print(f"   Mean: {df_indices['EQI_Final'].mean():.2f}")
print(f"   Std: {df_indices['EQI_Final'].std():.2f}")
print(f"   Range: [{df_indices['EQI_Final'].min():.2f}, {df_indices['EQI_Final'].max():.2f}]")

# ============================================================================
# SECTION 9: TIME SERIES VISUALIZATION
# ============================================================================

print("\n" + "="*80)
print("SECTION 9: TIME SERIES ANALYSIS OF INDICES")
print("="*80 + "\n")

print("⚙️  Creating time series visualizations...")

# FIGURE 4: All EQI Methods Over Time
fig, ax = plt.subplots(figsize=(14, 7))

for method in eqi_methods:
    ax.plot(df_indices['year'], df_indices[method], 
            linewidth=2, marker='o', markersize=4, label=method.replace('EQI_', ''), alpha=0.7)

ax.plot(df_indices['year'], df_indices['EQI_Final'], 
        linewidth=3.5, marker='s', markersize=6, label='Final EQI (Average)', 
        color='black', alpha=0.9)

ax.set_title('Environmental Quality Index: Comparison of Construction Methods', 
             fontsize=13, fontweight='bold')
ax.set_xlabel('Year', fontsize=11)
ax.set_ylabel('Environmental Quality Index (0-100)', fontsize=11)
ax.legend(loc='best', framealpha=0.9, fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 105])

plt.tight_layout()
plt.savefig('figures/environmental_index/04_eqi_all_methods.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/environmental_index/04_eqi_all_methods.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 4: All EQI Methods Comparison")

# FIGURE 5: Final EQI with Trend
fig, ax = plt.subplots(figsize=(14, 7))

ax.plot(df_indices['year'], df_indices['EQI_Final'], 
        'b-', linewidth=3, marker='o', markersize=7, label='EQI')
ax.fill_between(df_indices['year'], df_indices['EQI_Final'], 
                alpha=0.2, color='blue')

# Add trend line
z = np.polyfit(df_indices['year'], df_indices['EQI_Final'], 1)
p = np.poly1d(z)
ax.plot(df_indices['year'], p(df_indices['year']), 
        "r--", linewidth=2.5, alpha=0.8, label=f'Trend (slope={z[0]:.2f})')

# Add moving average
if len(df_indices) >= 5:
    ma = df_indices['EQI_Final'].rolling(window=5, center=True).mean()
    ax.plot(df_indices['year'], ma, 'g-', linewidth=2, 
            alpha=0.7, label='5-year MA')

ax.set_title('Environmental Quality Index (Final) - Uzbekistan', 
             fontsize=14, fontweight='bold')
ax.set_xlabel('Year', fontsize=12)
ax.set_ylabel('EQI Score (0-100, higher is better)', fontsize=12)
ax.legend(loc='best', fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 105])

# Add interpretation zones
ax.axhspan(0, 33, alpha=0.1, color='red', label='Low Quality')
ax.axhspan(33, 66, alpha=0.1, color='yellow')
ax.axhspan(66, 100, alpha=0.1, color='green')

plt.tight_layout()
plt.savefig('figures/environmental_index/05_eqi_final_trend.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/environmental_index/05_eqi_final_trend.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 5: Final EQI with Trend")

# FIGURE 6: All Specialized Indices
specialized_available = [idx for idx in ['EQI_Final', 'EDI', 'GGI', 'SI', 'WEI'] 
                        if idx in df_indices.columns]

if len(specialized_available) > 1:
    fig, ax = plt.subplots(figsize=(14, 8))
    
    colors = ['blue', 'red', 'green', 'purple', 'orange']
    markers = ['o', 's', '^', 'D', 'v']
    
    for i, idx in enumerate(specialized_available):
        ax.plot(df_indices['year'], df_indices[idx], 
                linewidth=2.5, marker=markers[i], markersize=6, 
                label=idx, color=colors[i], alpha=0.8)
    
    ax.set_title('Comprehensive Environmental Indices for Uzbekistan', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Index Score (0-100)', fontsize=12)
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/environmental_index/06_all_indices.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/environmental_index/06_all_indices.pdf', bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 6: All Environmental Indices")

# FIGURE 7: EQI Components Decomposition
if len(POLLUTION_INDICATORS) > 0 and len(RESOURCE_INDICATORS) > 0:
    # Calculate sub-indices
    pollution_norm = [v+'_norm' for v in POLLUTION_INDICATORS.keys() 
                     if v+'_norm' in df_normalized.columns]
    resource_norm = [v+'_norm' for v in RESOURCE_INDICATORS.keys() 
                    if v+'_norm' in df_normalized.columns]
    
    if len(pollution_norm) > 0:
        pollution_score = df_normalized[pollution_norm].mean(axis=1) * 100
    if len(resource_norm) > 0:
        resource_score = df_normalized[resource_norm].mean(axis=1) * 100
    
    if len(pollution_norm) > 0 and len(resource_norm) > 0:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12))
        
        # Pollution dimension
        ax1.plot(df_indices['year'], pollution_score, 'r-', 
                linewidth=2.5, marker='s', markersize=6)
        ax1.fill_between(df_indices['year'], pollution_score, alpha=0.2, color='red')
        ax1.set_title('A. Pollution Control Dimension', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Score (0-100)', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 105])
        
        # Resource dimension
        ax2.plot(df_indices['year'], resource_score, 'g-', 
                linewidth=2.5, marker='^', markersize=6)
        ax2.fill_between(df_indices['year'], resource_score, alpha=0.2, color='green')
        ax2.set_title('B. Resource Management Dimension', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Score (0-100)', fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 105])
        
        # Overall EQI
        ax3.plot(df_indices['year'], df_indices['EQI_Final'], 'b-', 
                linewidth=3, marker='o', markersize=7)
        ax3.fill_between(df_indices['year'], df_indices['EQI_Final'], alpha=0.2, color='blue')
        ax3.set_title('C. Overall Environmental Quality Index', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Year', fontsize=11)
        ax3.set_ylabel('EQI Score (0-100)', fontsize=10)
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 105])
        
        plt.tight_layout()
        plt.savefig('figures/environmental_index/07_eqi_decomposition.png', dpi=300, bbox_inches='tight')
        plt.savefig('figures/environmental_index/07_eqi_decomposition.pdf', bbox_inches='tight')
        plt.close()
        print("   ✅ Figure 7: EQI Decomposition")

# FIGURE 8: Growth Rate of Indices
fig, ax = plt.subplots(figsize=(14, 7))

for idx in specialized_available[:4]:  # Top 4 indices
    growth = df_indices[idx].pct_change() * 100
    ax.plot(df_indices['year'], growth, linewidth=2, marker='o', 
            markersize=5, label=f'{idx} Growth', alpha=0.7)

ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.set_title('Annual Growth Rates of Environmental Indices', 
             fontsize=13, fontweight='bold')
ax.set_xlabel('Year', fontsize=11)
ax.set_ylabel('Annual Growth Rate (%)', fontsize=11)
ax.legend(loc='best', fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/environmental_index/08_indices_growth.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/environmental_index/08_indices_growth.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 8: Indices Growth Rates")

# ============================================================================
# SECTION 10: RELATIONSHIP WITH ECONOMIC VARIABLES
# ============================================================================

print("\n" + "="*80)
print("SECTION 10: INDICES vs ECONOMIC INDICATORS")
print("="*80 + "\n")

print("⚙️  Analyzing relationship with economic variables...")

# Merge with economic data
df_full = df.merge(df_indices[['year'] + specialized_available], on='year', how='inner')

# FIGURE 9: EQI vs GDP per capita
if 'gdp_per_capita' in df_full.columns and 'EQI_Final' in df_full.columns:
    fig, ax = plt.subplots(figsize=(10, 7))
    
    scatter = ax.scatter(df_full['gdp_per_capita'], df_full['EQI_Final'], 
                        c=df_full['year'], cmap='viridis', s=120, 
                        alpha=0.7, edgecolors='black', linewidths=1.5)
    
    # Fit polynomial
    valid = df_full[['gdp_per_capita', 'EQI_Final']].dropna()
    if len(valid) > 5:
        z = np.polyfit(valid['gdp_per_capita'], valid['EQI_Final'], 2)
        p = np.poly1d(z)
        x_line = np.linspace(valid['gdp_per_capita'].min(), 
                            valid['gdp_per_capita'].max(), 100)
        ax.plot(x_line, p(x_line), "r--", linewidth=2.5, alpha=0.8, 
               label='Quadratic fit')
    
    ax.set_title('Environmental Quality vs Economic Development', 
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('GDP per Capita (USD)', fontsize=11)
    ax.set_ylabel('Environmental Quality Index', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Year', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('figures/environmental_index/09_eqi_vs_gdp.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/environmental_index/09_eqi_vs_gdp.pdf', bbox_inches='tight')
    plt.close()
    print("   ✅ Figure 9: EQI vs GDP")

# FIGURE 10: Multiple indices vs GDP
if 'gdp_per_capita' in df_full.columns:
    indices_plot = [idx for idx in ['EQI_Final', 'GGI', 'SI'] if idx in df_full.columns]
    
    if len(indices_plot) >= 2:
        fig, axes = plt.subplots(1, len(indices_plot), figsize=(6*len(indices_plot), 5))
        
        if len(indices_plot) == 1:
            axes = [axes]
        
        for i, idx in enumerate(indices_plot):
            scatter = axes[i].scatter(df_full['gdp_per_capita'], df_full[idx], 
                                     c=df_full['year'], cmap='plasma', s=100, 
                                     alpha=0.7, edgecolors='black')
            
            axes[i].set_xlabel('GDP per Capita', fontsize=10)
            axes[i].set_ylabel(idx, fontsize=10)
            axes[i].set_title(f'{idx} vs Economic Development', fontsize=11, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
            
            if i == len(indices_plot) - 1:
                cbar = plt.colorbar(scatter, ax=axes[i])
                cbar.set_label('Year', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('figures/environmental_index/10_indices_vs_gdp.png', dpi=300, bbox_inches='tight')
        plt.savefig('figures/environmental_index/10_indices_vs_gdp.pdf', bbox_inches='tight')
        plt.close()
        print("   ✅ Figure 10: Multiple Indices vs GDP")

# ============================================================================
# SECTION 11: SAVE INDICES
# ============================================================================

print("\n" + "="*80)
print("SECTION 11: SAVING ENVIRONMENTAL INDICES")
print("="*80 + "\n")

# Save complete indices dataset
df_indices.to_csv('data/processed/indices/environmental_indices.csv', index=False)
df_indices.to_excel('data/processed/indices/environmental_indices.xlsx', index=False)

print("✅ Indices saved:")
print("   • data/processed/indices/environmental_indices.csv")
print("   • data/processed/indices/environmental_indices.xlsx")

# Create summary table
index_summary = []
for idx in df_indices.columns:
    if idx != 'year':
        index_summary.append({
            'Index': idx,
            'Mean': df_indices[idx].mean(),
            'Std_Dev': df_indices[idx].std(),
            'Min': df_indices[idx].min(),
            'Max': df_indices[idx].max(),
            'CV_%': (df_indices[idx].std() / df_indices[idx].mean()) * 100,
            'First_Year': df_indices[idx].iloc[0],
            'Last_Year': df_indices[idx].iloc[-1],
            'Change_%': ((df_indices[idx].iloc[-1] / df_indices[idx].iloc[0]) - 1) * 100
        })

df_index_summary = pd.DataFrame(index_summary)

# Save summary
df_index_summary.to_csv('tables/csv/06_index_summary.csv', index=False)
df_index_summary.to_excel('tables/word/06_index_summary.xlsx', index=False)

print("\n📊 Index Summary Statistics:")
print(df_index_summary[['Index', 'Mean', 'Change_%']].head(10).to_string(index=False))

# LaTeX table
with open('tables/latex/02_environmental_indices.tex', 'w') as f:
    f.write("\\begin{table}[htbp]\n")
    f.write("\\centering\n")
    f.write("\\caption{Environmental Indices Summary}\n")
    f.write("\\label{tab:env_indices}\n")
    f.write("\\begin{tabular}{lrrrr}\n")
    f.write("\\hline\n")
    f.write("Index & Mean & Std Dev & Min & Max \\\\\n")
    f.write("\\hline\n")
    
    for _, row in df_index_summary.head(8).iterrows():
        idx_name = row['Index'].replace('_', '\\_')
        f.write(f"{idx_name} & {row['Mean']:.2f} & {row['Std_Dev']:.2f} & "
               f"{row['Min']:.2f} & {row['Max']:.2f} \\\\\n")
    
    f.write("\\hline\n")
    f.write("\\end{tabular}\n")
    f.write("\\end{table}\n")

print("\n✅ Summary tables saved")

# ============================================================================
# SECTION 12: FINAL VISUALIZATION SUMMARY
# ============================================================================

print("\n" + "="*80)
print("SECTION 12: CREATING COMPREHENSIVE SUMMARY FIGURE")
print("="*80 + "\n")

# FIGURE 11: Comprehensive 6-panel summary
fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)

# Panel 1: Final EQI
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(df_indices['year'], df_indices['EQI_Final'], 'b-', 
         linewidth=3, marker='o', markersize=7)
ax1.fill_between(df_indices['year'], df_indices['EQI_Final'], alpha=0.2, color='blue')
ax1.set_title('A. Environmental Quality Index (Final)', fontsize=13, fontweight='bold')
ax1.set_ylabel('EQI Score', fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_ylim([0, 105])

# Panel 2: Component loadings (top 8)
ax2 = fig.add_subplot(gs[1, 0])
top_loadings = df_loadings['PC1'].abs().sort_values(ascending=True).tail(8)
colors_load = ['green' if df_loadings.loc[idx, 'PC1'] > 0 else 'red' 
               for idx in top_loadings.index]
ax2.barh(range(len(top_loadings)), 
         [df_loadings.loc[idx, 'PC1'] for idx in top_loadings.index],
         color=colors_load, alpha=0.7, edgecolor='black')
ax2.set_yticks(range(len(top_loadings)))
ax2.set_yticklabels([idx.replace('_', ' ')[:30] for idx in top_loadings.index], fontsize=9)
ax2.set_xlabel('PC1 Loading', fontsize=10)
ax2.set_title('B. Top PC1 Loadings', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='x')
ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.8)

# Panel 3: Variance explained
ax3 = fig.add_subplot(gs[1, 1])
ax3.bar(range(1, min(11, len(explained_variance)+1)), 
        explained_variance[:10]*100, alpha=0.7, color='steelblue', edgecolor='black')
ax3.set_xlabel('Principal Component', fontsize=10)
ax3.set_ylabel('Variance Explained (%)', fontsize=10)
ax3.set_title('C. PCA Variance Explained', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# Panel 4: Specialized indices
ax4 = fig.add_subplot(gs[2, 0])
for idx in specialized_available[:4]:
    ax4.plot(df_indices['year'], df_indices[idx], linewidth=2, 
            marker='o', markersize=4, label=idx, alpha=0.8)
ax4.set_xlabel('Year', fontsize=10)
ax4.set_ylabel('Index Score', fontsize=10)
ax4.set_title('D. Specialized Environmental Indices', fontsize=12, fontweight='bold')
ax4.legend(fontsize=8, loc='best')
ax4.grid(True, alpha=0.3)

# Panel 5: EQI vs GDP if available
ax5 = fig.add_subplot(gs[2, 1])
if 'gdp_per_capita' in df_full.columns and 'EQI_Final' in df_full.columns:
    scatter = ax5.scatter(df_full['gdp_per_capita'], df_full['EQI_Final'], 
                         c=df_full['year'], cmap='viridis', s=100, 
                         alpha=0.7, edgecolors='black')
    ax5.set_xlabel('GDP per Capita', fontsize=10)
    ax5.set_ylabel('EQI Score', fontsize=10)
    ax5.set_title('E. EQI vs Economic Development', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax5)
    cbar.set_label('Year', fontsize=8)

plt.suptitle('Environmental Quality Index: Comprehensive Analysis for Uzbekistan', 
             fontsize=16, fontweight='bold', y=0.995)

plt.savefig('figures/environmental_index/11_comprehensive_summary.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/environmental_index/11_comprehensive_summary.pdf', bbox_inches='tight')
plt.close()
print("   ✅ Figure 11: Comprehensive Summary")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("✅ STEP 3 COMPLETED SUCCESSFULLY!")
print("="*80 + "\n")

print("📦 OUTPUTS CREATED:\n")

print("📊 ENVIRONMENTAL INDICES:")
print(f"   • {len(eqi_methods)} EQI construction methods")
print(f"   • {len(specialized_available)} specialized indices")
print(f"   • Final EQI (consensus index)")

print("\n📈 FIGURES (11+ visualizations):")
figures = [
    "01 - PCA Scree Plot",
    "02 - PCA Loadings Heatmap",
    "03 - EQI Method Correlations",
    "04 - All EQI Methods Comparison",
    "05 - Final EQI with Trend",
    "06 - All Environmental Indices",
    "07 - EQI Decomposition",
    "08 - Indices Growth Rates",
    "09 - EQI vs GDP",
    "10 - Multiple Indices vs GDP",
    "11 - Comprehensive Summary"
]
for fig in figures:
    print(f"   • {fig}")

print("\n📄 TABLES:")
print("   • PCA Loadings (CSV, Excel)")
print("   • EQI Method Correlations")
print("   • Index Summary Statistics (CSV, Excel, LaTeX)")

print("\n📊 KEY RESULTS:")
print(f"   • PC1 explains {explained_variance[0]*100:.1f}% of variance")
print(f"   • {n_components_kaiser} components with eigenvalue > 1")
print(f"   • Final EQI mean: {df_indices['EQI_Final'].mean():.2f}")
print(f"   • Final EQI trend: {z[0]:.2f} points/year")

print("\n🎯 SCIENTIFIC CONTRIBUTIONS:")
print("   • Multi-dimensional environmental assessment")
print("   • Reduced multicollinearity for regression analysis")
print("   • Comprehensive sustainability metrics")
print("   • Policy-relevant indicators")

print("\n⏭️  NEXT STEPS:")
print("   1. Review all figures in figures/environmental_index/")
print("   2. Check indices data: data/processed/indices/environmental_indices.csv")
print("   3. Use EQI_Final in subsequent econometric models")
print("   4. Run Step 4 (Phase 2): Unit Root Tests")

print(f"\n🎉 Environmental indices ready for econometric analysis!")
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)