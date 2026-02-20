"""
Quick Model Evaluation - Generates key metrics and visualizations
"""
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
import os

os.makedirs('outputs/evaluation', exist_ok=True)

print("="*80)
print("MODEL EVALUATION")
print("="*80)

# Load predictions
with open('outputs/models/predictions.pkl', 'rb') as f:
    predictions = pickle.load(f)

y_test = predictions['overall']['y_test']
y_pred_overall = predictions['overall']['y_pred']
peak_test = predictions['overall']['peak_indicator']

y_test_peak = predictions['peak']['y_test']
y_pred_peak = predictions['peak']['y_pred']

y_test_offpeak = predictions['offpeak']['y_test']
y_pred_offpeak = predictions['offpeak']['y_pred']

# Calculate metrics
def calc_metrics(y_true, y_pred):
    return {
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred),
        'MAPE': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    }

print("\n1. Calculating metrics...")
overall_m = calc_metrics(y_test, y_pred_overall)
peak_m = calc_metrics(y_test_peak, y_pred_peak)
offpeak_m = calc_metrics(y_test_offpeak, y_pred_offpeak)

print(f"\nOVERALL: RMSE={overall_m['RMSE']:.2f}, MAE={overall_m['MAE']:.2f}, R2={overall_m['R2']:.4f}")
print(f"PEAK:    RMSE={peak_m['RMSE']:.2f}, MAE={peak_m['MAE']:.2f}, R2={peak_m['R2']:.4f}")
print(f"OFFPEAK: RMSE={offpeak_m['RMSE']:.2f}, MAE={offpeak_m['MAE']:.2f}, R2={offpeak_m['R2']:.4f}")

# Statistical test
t_stat, p_value = stats.ttest_ind(y_test_peak, y_test_offpeak)
print(f"\nPeak vs Off-Peak T-test: t={t_stat:.4f}, p={p_value:.4e}")
print(f"Peak mean: {y_test_peak.mean():.2f}, Off-peak mean: {y_test_offpeak.mean():.2f}")
print(f"Difference: {y_test_peak.mean() - y_test_offpeak.mean():.2f} minutes")

# Create visualizations
print("\n2. Creating visualizations...")

# Actual vs Predicted
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ax = axes[0]
ax.scatter(y_test, y_pred_overall, alpha=0.4, s=15)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel('Actual (min)', fontweight='bold')
ax.set_ylabel('Predicted (min)', fontweight='bold')
ax.set_title(f'Overall Model (R2={overall_m["R2"]:.3f})', fontweight='bold')
ax.grid(alpha=0.3)

ax = axes[1]
ax.scatter(y_test_peak, y_pred_peak, alpha=0.5, s=15, color='coral')
ax.plot([y_test_peak.min(), y_test_peak.max()], [y_test_peak.min(), y_test_peak.max()], 'r--', lw=2)
ax.set_xlabel('Actual (min)', fontweight='bold')
ax.set_ylabel('Predicted (min)', fontweight='bold')
ax.set_title(f'Peak Model (R2={peak_m["R2"]:.3f})', fontweight='bold')
ax.grid(alpha=0.3)

ax = axes[2]
ax.scatter(y_test_offpeak, y_pred_offpeak, alpha=0.5, s=15, color='skyblue')
ax.plot([y_test_offpeak.min(), y_test_offpeak.max()], [y_test_offpeak.min(), y_test_offpeak.max()], 'r--', lw=2)
ax.set_xlabel('Actual (min)', fontweight='bold')
ax.set_ylabel('Predicted (min)', fontweight='bold')
ax.set_title(f'Off-Peak Model (R2={offpeak_m["R2"]:.3f})', fontweight='bold')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/evaluation/actual_vs_predicted.png', dpi=300)
print("   Saved: actual_vs_predicted.png")
plt.close()

# Metrics comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

models = ['Overall', 'Peak', 'Off-Peak']
for idx, metric in enumerate(['RMSE', 'MAE', 'R2']):
    values = [overall_m[metric], peak_m[metric], offpeak_m[metric]]
    axes[idx].bar(models, values, color=['steelblue', 'coral', 'skyblue'], alpha=0.7, edgecolor='black')
    axes[idx].set_ylabel(metric, fontweight='bold')
    axes[idx].set_title(f'{metric} Comparison', fontweight='bold')
    axes[idx].grid(axis='y', alpha=0.3)
    for i, v in enumerate(values):
        axes[idx].text(i, v, f'{v:.2f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/evaluation/metrics_comparison.png', dpi=300)
print("   Saved: metrics_comparison.png")
plt.close()

# Residual plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

res_overall = y_test - y_pred_overall
res_peak = y_test_peak - y_pred_peak
res_offpeak = y_test_offpeak - y_pred_offpeak

axes[0].scatter(y_pred_overall, res_overall, alpha=0.4, s=15)
axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0].set_xlabel('Predicted (min)', fontweight='bold')
axes[0].set_ylabel('Residuals (min)', fontweight='bold')
axes[0].set_title('Overall Model Residuals', fontweight='bold')
axes[0].grid(alpha=0.3)

axes[1].scatter(y_pred_peak, res_peak, alpha=0.5, s=15, color='coral')
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted (min)', fontweight='bold')
axes[1].set_ylabel('Residuals (min)', fontweight='bold')
axes[1].set_title('Peak Model Residuals', fontweight='bold')
axes[1].grid(alpha=0.3)

axes[2].scatter(y_pred_offpeak, res_offpeak, alpha=0.5, s=15, color='skyblue')
axes[2].axhline(y=0, color='r', linestyle='--', lw=2)
axes[2].set_xlabel('Predicted (min)', fontweight='bold')
axes[2].set_ylabel('Residuals (min)', fontweight='bold')
axes[2].set_title('Off-Peak Model Residuals', fontweight='bold')
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/evaluation/residual_plots.png', dpi=300)
print("   Saved: residual_plots.png")
plt.close()

# Save report
with open('outputs/evaluation/metrics_summary.txt', 'w') as f:
    f.write("MODEL EVALUATION SUMMARY\n")
    f.write("="*80 + "\n\n")
    
    f.write("OVERALL MODEL:\n")
    for k, v in overall_m.items():
        f.write(f"  {k}: {v:.4f}\n")
    
    f.write("\nPEAK MODEL:\n")
    for k, v in peak_m.items():
        f.write(f"  {k}: {v:.4f}\n")
    
    f.write("\nOFF-PEAK MODEL:\n")
    for k, v in offpeak_m.items():
        f.write(f"  {k}: {v:.4f}\n")
    
    f.write(f"\n\nSTATISTICAL ANALYSIS:\n")
    f.write(f"Peak mean turnaround time: {y_test_peak.mean():.2f} min\n")
    f.write(f"Off-peak mean turnaround time: {y_test_offpeak.mean():.2f} min\n")
    f.write(f"Difference: {y_test_peak.mean() - y_test_offpeak.mean():.2f} min\n")
    f.write(f"T-statistic: {t_stat:.4f}\n")
    f.write(f"P-value: {p_value:.4e}\n")
    if p_value < 0.05:
        f.write("Result: Statistically significant (p < 0.05)\n")

print("   Saved: metrics_summary.txt")

print("\n" + "="*80)
print("EVALUATION COMPLETE!")
print("="*80)
