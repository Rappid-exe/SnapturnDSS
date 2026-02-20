"""
Feature Importance Analysis for Airport Turnaround Time Prediction
Compares feature importance across Overall, Peak, and Off-Peak models
"""
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output directory
os.makedirs('outputs/feature_analysis', exist_ok=True)

print("="*80)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*80)

# Load models and data
print("\n1. Loading models and data...")
with open('outputs/models/rf_overall.pkl', 'rb') as f:
    rf_overall = pickle.load(f)
with open('outputs/models/rf_peak.pkl', 'rb') as f:
    rf_peak = pickle.load(f)
with open('outputs/models/rf_offpeak.pkl', 'rb') as f:
    rf_offpeak = pickle.load(f)
with open('outputs/processed_data/processed_data.pkl', 'rb') as f:
    data = pickle.load(f)

feature_names = data['feature_names']
print(f"   Loaded 3 models with {len(feature_names)} features")

# Extract feature importances
print("\n2. Extracting feature importances...")
importances_overall = rf_overall.feature_importances_
importances_peak = rf_peak.feature_importances_
importances_offpeak = rf_offpeak.feature_importances_

# Create DataFrames for analysis
df_importance = pd.DataFrame({
    'Feature': feature_names,
    'Overall': importances_overall,
    'Peak': importances_peak,
    'Off-Peak': importances_offpeak
})

# Sort by overall importance
df_importance = df_importance.sort_values('Overall', ascending=False)

print("   Top 10 most important features (Overall model):")
for idx, row in df_importance.head(10).iterrows():
    print(f"     {row['Feature']}: {row['Overall']:.4f}")

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n3. Creating feature importance visualizations...")

# 1. Top 20 features comparison
top_n = 20
df_top = df_importance.head(top_n)

fig, ax = plt.subplots(figsize=(12, 10))

y_pos = np.arange(len(df_top))
width = 0.25

bars1 = ax.barh(y_pos - width, df_top['Overall'], width, label='Overall', color='steelblue', alpha=0.8)
bars2 = ax.barh(y_pos, df_top['Peak'], width, label='Peak', color='coral', alpha=0.8)
bars3 = ax.barh(y_pos + width, df_top['Off-Peak'], width, label='Off-Peak', color='skyblue', alpha=0.8)

ax.set_yticks(y_pos)
ax.set_yticklabels(df_top['Feature'], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
ax.set_title(f'Top {top_n} Features Comparison: Overall vs Peak vs Off-Peak Models', 
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/feature_analysis/top_features_comparison.png', dpi=300, bbox_inches='tight')
print("   Saved: outputs/feature_analysis/top_features_comparison.png")
plt.close()

# 2. Feature importance heatmap
fig, ax = plt.subplots(figsize=(10, 12))

# Prepare data for heatmap
heatmap_data = df_importance.head(25)[['Overall', 'Peak', 'Off-Peak']].T
heatmap_data.columns = df_importance.head(25)['Feature']

sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd', 
            cbar_kws={'label': 'Importance'}, ax=ax, linewidths=0.5)
ax.set_title('Feature Importance Heatmap (Top 25 Features)', fontsize=13, fontweight='bold')
ax.set_ylabel('Model Type', fontsize=12, fontweight='bold')
ax.set_xlabel('')

plt.tight_layout()
plt.savefig('outputs/feature_analysis/importance_heatmap.png', dpi=300, bbox_inches='tight')
print("   Saved: outputs/feature_analysis/importance_heatmap.png")
plt.close()

# 3. Peak vs Off-Peak importance difference
df_importance['Peak_vs_OffPeak_Diff'] = df_importance['Peak'] - df_importance['Off-Peak']
df_diff = df_importance.sort_values('Peak_vs_OffPeak_Diff', key=abs, ascending=False).head(20)

fig, ax = plt.subplots(figsize=(12, 8))

colors = ['coral' if x > 0 else 'skyblue' for x in df_diff['Peak_vs_OffPeak_Diff']]
bars = ax.barh(range(len(df_diff)), df_diff['Peak_vs_OffPeak_Diff'], color=colors, alpha=0.8, edgecolor='black')

ax.set_yticks(range(len(df_diff)))
ax.set_yticklabels(df_diff['Feature'], fontsize=9)
ax.invert_yaxis()
ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
ax.set_xlabel('Importance Difference (Peak - Off-Peak)', fontsize=12, fontweight='bold')
ax.set_title('Features with Largest Importance Differences\n(Positive = More important in Peak, Negative = More important in Off-Peak)', 
             fontsize=12, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='coral', label='More important in Peak'),
                  Patch(facecolor='skyblue', label='More important in Off-Peak')]
ax.legend(handles=legend_elements, fontsize=10)

plt.tight_layout()
plt.savefig('outputs/feature_analysis/peak_vs_offpeak_difference.png', dpi=300, bbox_inches='tight')
print("   Saved: outputs/feature_analysis/peak_vs_offpeak_difference.png")
plt.close()

# ============================================================================
# SAVE RESULTS
# ============================================================================
print("\n4. Saving feature importance results...")

# Save detailed feature importance table
df_importance.to_csv('outputs/feature_analysis/feature_importances.csv', index=False)
print("   Saved: outputs/feature_analysis/feature_importances.csv")

# Create detailed report
with open('outputs/feature_analysis/feature_analysis_report.txt', 'w') as f:
    f.write("="*80 + "\n")
    f.write("FEATURE IMPORTANCE ANALYSIS REPORT\n")
    f.write("="*80 + "\n\n")
    
    f.write("1. TOP 15 FEATURES - OVERALL MODEL\n")
    f.write("-"*80 + "\n")
    for idx, row in df_importance.head(15).iterrows():
        f.write(f"{row['Feature']:40s} {row['Overall']:.6f}\n")
    
    f.write("\n2. TOP 15 FEATURES - PEAK MODEL\n")
    f.write("-"*80 + "\n")
    for idx, row in df_importance.sort_values('Peak', ascending=False).head(15).iterrows():
        f.write(f"{row['Feature']:40s} {row['Peak']:.6f}\n")
    
    f.write("\n3. TOP 15 FEATURES - OFF-PEAK MODEL\n")
    f.write("-"*80 + "\n")
    for idx, row in df_importance.sort_values('Off-Peak', ascending=False).head(15).iterrows():
        f.write(f"{row['Feature']:40s} {row['Off-Peak']:.6f}\n")
    
    f.write("\n4. FEATURES WITH LARGEST PEAK VS OFF-PEAK DIFFERENCES\n")
    f.write("-"*80 + "\n")
    f.write("Features more important in PEAK periods:\n")
    for idx, row in df_diff[df_diff['Peak_vs_OffPeak_Diff'] > 0].head(10).iterrows():
        f.write(f"  {row['Feature']:40s} +{row['Peak_vs_OffPeak_Diff']:.6f}\n")
    
    f.write("\nFeatures more important in OFF-PEAK periods:\n")
    for idx, row in df_diff[df_diff['Peak_vs_OffPeak_Diff'] < 0].head(10).iterrows():
        f.write(f"  {row['Feature']:40s} {row['Peak_vs_OffPeak_Diff']:.6f}\n")

print("   Saved: outputs/feature_analysis/feature_analysis_report.txt")

print("\n" + "="*80)
print("FEATURE IMPORTANCE ANALYSIS COMPLETE!")
print("="*80)
print("\nKey insights:")
print(f"  - Feature importance extracted from all 3 models")
print(f"  - Comparative visualizations created")
print(f"  - Peak vs Off-Peak differences identified")
print(f"\nAll results saved to outputs/feature_analysis/")
