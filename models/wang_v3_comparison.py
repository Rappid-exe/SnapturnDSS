"""
WANG METHOD V3 - THREE MODEL COMPARISON
Random Forest, Gradient Boosting, and Linear Regression
All using the same v3 feature set for fair comparison
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import os
from datetime import timedelta

os.makedirs('wang_v3_comparison', exist_ok=True)
os.makedirs('wang_v3_comparison/visualizations', exist_ok=True)

print("="*80)
print("WANG METHOD V3 - THREE MODEL COMPARISON")
print("="*80)
print("\nModels: Random Forest, Gradient Boosting, Linear Regression")

# Load dataset
df = pd.read_csv('master_turnaround_dataset_v2.csv', low_memory=False)
TARGET = 'turnaround_time_minutes'

df = df.dropna(subset=[TARGET])
df = df[(df[TARGET] >= 15) & (df[TARGET] <= 180)]

if 'land_time' in df.columns:
    df['arrival_time'] = pd.to_datetime(df['land_time'], errors='coerce')
else:
    df['arrival_time'] = pd.to_datetime(df['start_datetime'], errors='coerce')

df = df.dropna(subset=['arrival_time']).sort_values('arrival_time').reset_index(drop=True)
print(f"\nDataset: {len(df):,} flights (15-180 min)")

feature_list = []

print("\n" + "="*80)
print("WANG V3 FEATURE SET")
print("="*80)

# ============================================================================
# ORIGINAL FEATURES
# ============================================================================
print("\n>>> ORIGINAL FEATURES <<<")

# Weather
for col in ['temp_c', 'dewpoint_c', 'wind_speed_kt', 'wind_dir_deg', 'pressure_hpa', 'viz_m']:
    if col in df.columns and df[col].notna().sum() > len(df)*0.3:
        df[col] = df[col].fillna(df[col].median())
        feature_list.append(col)
print("  Weather: temp_c, dewpoint_c, wind_speed_kt, wind_dir_deg, pressure_hpa, viz_m")

# Time
df['hour'] = df['arrival_time'].dt.hour
df['day_of_week'] = df['arrival_time'].dt.dayofweek
df['month'] = df['arrival_time'].dt.month
feature_list.extend(['hour', 'day_of_week', 'month'])
print("  Time: hour, day_of_week, month")

# ============================================================================
# ENGINEERED FEATURES
# ============================================================================
print("\n>>> ENGINEERED FEATURES <<<")

# Aircraft
wide_body = ['A330', 'A332', 'A333', 'A350', 'A359', 'A380', 'A388',
             'B744', 'B748', 'B772', 'B773', 'B777', 'B77W', 'B787', 'B788', 'B789']
df['is_wide_body'] = df['actype'].isin(wide_body).astype(int)
feature_list.append('is_wide_body')
print(f"  Aircraft: is_wide_body ({df['is_wide_body'].sum()} wide-body)")

# Congestion
print("  Computing congestion features...")
rates = []
for idx, row in df.iterrows():
    window = row['arrival_time'] - timedelta(minutes=60)
    rate = len(df[(df['arrival_time'] >= window) & (df['arrival_time'] < row['arrival_time'])])
    rates.append(rate)
    if idx % 3000 == 0:
        print(f"    {idx}/{len(df)}...", end='\r')
df['arrival_rate_60min'] = rates
feature_list.append('arrival_rate_60min')

hourly_counts = df.groupby(df['arrival_time'].dt.floor('H')).size()
df['hourly_traffic'] = df['arrival_time'].dt.floor('H').map(hourly_counts)
feature_list.append('hourly_traffic')
print("\n  Congestion: arrival_rate_60min, hourly_traffic")

# Peak & Weekend
df['is_peak_hour'] = (df['hour'].between(7, 9) | df['hour'].between(17, 20)).astype(int)
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
feature_list.extend(['is_peak_hour', 'is_weekend'])
print("  Time flags: is_peak_hour, is_weekend")

# Route frequency
if 'origin' in df.columns:
    df['origin_freq'] = df['origin'].map(df['origin'].value_counts(normalize=True)).fillna(0)
    feature_list.append('origin_freq')
if 'dest' in df.columns:
    df['dest_freq'] = df['dest'].map(df['dest'].value_counts(normalize=True)).fillna(0)
    feature_list.append('dest_freq')
print("  Route: origin_freq, dest_freq")

print(f"\nTotal features: {len(feature_list)}")

# ============================================================================
# PREPARE DATA
# ============================================================================
X = df[feature_list].fillna(0)
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ============================================================================
# MODEL 1: RANDOM FOREST
# ============================================================================
print("\n" + "="*80)
print("MODEL 1: RANDOM FOREST")
print("="*80)

rf = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5, 
                           min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(X_train_s, y_train)
rf_pred = rf.predict(X_test_s)

rf_r2 = r2_score(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_mae = mean_absolute_error(y_test, rf_pred)

print(f"R²: {rf_r2:.4f}, RMSE: {rf_rmse:.2f}, MAE: {rf_mae:.2f}")

rf_imp = pd.DataFrame({'Feature': feature_list, 'Importance': rf.feature_importances_})
rf_imp = rf_imp.sort_values('Importance', ascending=False)

# ============================================================================
# MODEL 2: GRADIENT BOOSTING
# ============================================================================
print("\n" + "="*80)
print("MODEL 2: GRADIENT BOOSTING")
print("="*80)

gb = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1,
                                min_samples_split=10, min_samples_leaf=5, random_state=42)
gb.fit(X_train_s, y_train)
gb_pred = gb.predict(X_test_s)

gb_r2 = r2_score(y_test, gb_pred)
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_pred))
gb_mae = mean_absolute_error(y_test, gb_pred)

print(f"R²: {gb_r2:.4f}, RMSE: {gb_rmse:.2f}, MAE: {gb_mae:.2f}")

gb_imp = pd.DataFrame({'Feature': feature_list, 'Importance': gb.feature_importances_})
gb_imp = gb_imp.sort_values('Importance', ascending=False)

# ============================================================================
# MODEL 3: LINEAR REGRESSION (with Ridge regularization)
# ============================================================================
print("\n" + "="*80)
print("MODEL 3: LINEAR REGRESSION (Ridge)")
print("="*80)

lr = Ridge(alpha=1.0)
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)

lr_r2 = r2_score(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_mae = mean_absolute_error(y_test, lr_pred)

print(f"R²: {lr_r2:.4f}, RMSE: {lr_rmse:.2f}, MAE: {lr_mae:.2f}")

# Linear Regression coefficient importance (absolute values normalized)
lr_coefs = np.abs(lr.coef_)
lr_coefs_norm = lr_coefs / lr_coefs.sum()
lr_imp = pd.DataFrame({'Feature': feature_list, 'Importance': lr_coefs_norm})
lr_imp = lr_imp.sort_values('Importance', ascending=False)

# ============================================================================
# SAVE RESULTS
# ============================================================================
rf_imp.to_csv('wang_v3_comparison/rf_feature_importance.csv', index=False)
gb_imp.to_csv('wang_v3_comparison/gb_feature_importance.csv', index=False)
lr_imp.to_csv('wang_v3_comparison/lr_feature_importance.csv', index=False)

with open('wang_v3_comparison/rf_model.pkl', 'wb') as f:
    pickle.dump(rf, f)
with open('wang_v3_comparison/gb_model.pkl', 'wb') as f:
    pickle.dump(gb, f)
with open('wang_v3_comparison/lr_model.pkl', 'wb') as f:
    pickle.dump(lr, f)

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("MODEL COMPARISON SUMMARY")
print("="*80)
print(f"\n{'Model':<20} {'R²':>10} {'RMSE':>10} {'MAE':>10}")
print("-" * 55)
print(f"{'Random Forest':<20} {rf_r2:>10.4f} {rf_rmse:>10.2f} {rf_mae:>10.2f}")
print(f"{'Gradient Boosting':<20} {gb_r2:>10.4f} {gb_rmse:>10.2f} {gb_mae:>10.2f}")
print(f"{'Linear Regression':<20} {lr_r2:>10.4f} {lr_rmse:>10.2f} {lr_mae:>10.2f}")

# ============================================================================
# VISUALIZATION
# ============================================================================
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Row 1: Feature Importance for each model
for idx, (imp_df, title, ax) in enumerate([
    (rf_imp, 'Random Forest', axes[0, 0]),
    (gb_imp, 'Gradient Boosting', axes[0, 1]),
    (lr_imp, 'Linear Regression', axes[0, 2])
]):
    colors = ['coral' if 'wide' in f or 'low_cost' in f else 
              'gold' if 'arrival' in f or 'traffic' in f or 'peak' in f else 
              'steelblue' for f in imp_df['Feature']]
    ax.barh(range(len(imp_df)), imp_df['Importance'], color=colors, edgecolor='black')
    ax.set_yticks(range(len(imp_df)))
    ax.set_yticklabels(imp_df['Feature'], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Importance', fontweight='bold')
    ax.set_title(f'{title}\nFeature Importance', fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    for i, val in enumerate(imp_df['Importance']):
        ax.text(val, i, f' {val*100:.1f}%', va='center', fontsize=7)
    
    # Add legend only to first plot
    if idx == 0:
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='coral', edgecolor='black', label='Aircraft'),
            Patch(facecolor='gold', edgecolor='black', label='Congestion'),
            Patch(facecolor='steelblue', edgecolor='black', label='Other')
        ]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

# Row 2: Actual vs Predicted for ALL 3 models

# Random Forest
ax = axes[1, 0]
ax.scatter(y_test, rf_pred, alpha=0.3, s=10, c='steelblue')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel('Actual TAT (min)', fontweight='bold')
ax.set_ylabel('Predicted TAT (min)', fontweight='bold')
ax.set_title(f'Random Forest\nR² = {rf_r2:.4f}', fontweight='bold')
ax.grid(alpha=0.3)

# Gradient Boosting
ax = axes[1, 1]
ax.scatter(y_test, gb_pred, alpha=0.3, s=10, c='coral')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel('Actual TAT (min)', fontweight='bold')
ax.set_ylabel('Predicted TAT (min)', fontweight='bold')
ax.set_title(f'Gradient Boosting\nR² = {gb_r2:.4f}', fontweight='bold')
ax.grid(alpha=0.3)

# Linear Regression - NOW INCLUDED
ax = axes[1, 2]
ax.scatter(y_test, lr_pred, alpha=0.3, s=10, c='gold')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel('Actual TAT (min)', fontweight='bold')
ax.set_ylabel('Predicted TAT (min)', fontweight='bold')
ax.set_title(f'Linear Regression\nR² = {lr_r2:.4f}', fontweight='bold')
ax.grid(alpha=0.3)

plt.suptitle('Wang Method V3 - Three Model Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('wang_v3_comparison/visualizations/model_comparison.png', dpi=200)
print("Saved: model_comparison.png")
plt.close()

# Create summary file
with open('wang_v3_comparison/MODEL_SUMMARY.txt', 'w') as f:
    f.write("WANG METHOD V3 - THREE MODEL COMPARISON\n")
    f.write("="*60 + "\n\n")
    f.write(f"Dataset: {len(df):,} flights (15-180 min)\n")
    f.write(f"Features: {len(feature_list)}\n")
    f.write(f"Train: {len(X_train):,}, Test: {len(X_test):,}\n\n")
    
    f.write("MODEL PERFORMANCE\n")
    f.write("-"*60 + "\n")
    f.write(f"{'Model':<20} {'R²':>10} {'RMSE':>10} {'MAE':>10}\n")
    f.write(f"{'Random Forest':<20} {rf_r2:>10.4f} {rf_rmse:>10.2f} {rf_mae:>10.2f}\n")
    f.write(f"{'Gradient Boosting':<20} {gb_r2:>10.4f} {gb_rmse:>10.2f} {gb_mae:>10.2f}\n")
    f.write(f"{'Linear Regression':<20} {lr_r2:>10.4f} {lr_rmse:>10.2f} {lr_mae:>10.2f}\n\n")
    
    f.write("FEATURE IMPORTANCE (Random Forest)\n")
    f.write("-"*60 + "\n")
    for _, row in rf_imp.iterrows():
        f.write(f"  {row['Feature']:25s} {row['Importance']*100:5.1f}%\n")

print("\nSaved to: wang_v3_comparison/")
print(f"\nBest Model: {'Random Forest' if rf_r2 >= max(gb_r2, lr_r2) else 'Gradient Boosting' if gb_r2 >= lr_r2 else 'Linear Regression'}")
