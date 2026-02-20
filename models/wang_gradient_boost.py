"""
WANG METHOD - GRADIENT BOOSTING
Using v3 balanced features with Gradient Boosting
Goal: Better R² while maintaining balanced feature importance
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import os
from datetime import timedelta

os.makedirs('wang_gradient_boost', exist_ok=True)
os.makedirs('wang_gradient_boost/visualizations', exist_ok=True)

print("="*80)
print("WANG METHOD - GRADIENT BOOSTING")
print("="*80)
print("Using v3 balanced features")

# Load dataset
df = pd.read_csv('master_turnaround_dataset_v2.csv', low_memory=False)
TARGET = 'turnaround_time_minutes'
df = df.dropna(subset=[TARGET])
df = df[(df[TARGET] >= df[TARGET].quantile(0.05)) & (df[TARGET] <= df[TARGET].quantile(0.95))]

# Datetime
if 'land_time' in df.columns:
    df['arrival_time'] = pd.to_datetime(df['land_time'], errors='coerce')
else:
    df['arrival_time'] = pd.to_datetime(df['start_datetime'], errors='coerce')

df = df.dropna(subset=['arrival_time']).sort_values('arrival_time').reset_index(drop=True)
print(f"Dataset: {len(df):,} rows")

feature_list = []

print("\n" + "="*80)
print("V3 BALANCED FEATURES")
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
        print(f"  + {col}")

# Time (raw)
df['hour'] = df['arrival_time'].dt.hour
df['day_of_week'] = df['arrival_time'].dt.dayofweek
df['month'] = df['arrival_time'].dt.month
feature_list.extend(['hour', 'day_of_week', 'month'])
print("  + hour, day_of_week, month")

# ============================================================================
# ENGINEERED FEATURES
# ============================================================================
print("\n>>> ENGINEERED FEATURES <<<")

# Aircraft - is_wide_body
wide_body = ['A330', 'A332', 'A333', 'A350', 'A359', 'A380', 'A388',
             'B744', 'B748', 'B772', 'B773', 'B777', 'B77W', 'B787', 'B788', 'B789']
df['is_wide_body'] = df['actype'].isin(wide_body).astype(int)
feature_list.append('is_wide_body')
print(f"  + is_wide_body")

# Congestion
print("  Computing arrival_rate_60min...")
rates = []
for idx, row in df.iterrows():
    window = row['arrival_time'] - timedelta(minutes=60)
    rate = len(df[(df['arrival_time'] >= window) & (df['arrival_time'] < row['arrival_time'])])
    rates.append(rate)
    if idx % 3000 == 0:
        print(f"    {idx}/{len(df)}...", end='\r')
df['arrival_rate_60min'] = rates
feature_list.append('arrival_rate_60min')

# Hourly traffic
hourly_counts = df.groupby(df['arrival_time'].dt.floor('H')).size()
df['hourly_traffic'] = df['arrival_time'].dt.floor('H').map(hourly_counts)
feature_list.append('hourly_traffic')
print("\n  + arrival_rate_60min, hourly_traffic")

# Peak indicators
df['is_peak_hour'] = df['hour'].between(7, 9) | df['hour'].between(17, 20)
df['is_peak_hour'] = df['is_peak_hour'].astype(int)
feature_list.append('is_peak_hour')

# Weekend
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
feature_list.append('is_weekend')
print("  + is_peak_hour, is_weekend")

# Route frequency
if 'origin' in df.columns:
    df['origin_freq'] = df['origin'].map(df['origin'].value_counts(normalize=True)).fillna(0)
    feature_list.append('origin_freq')
if 'dest' in df.columns:
    df['dest_freq'] = df['dest'].map(df['dest'].value_counts(normalize=True)).fillna(0)
    feature_list.append('dest_freq')
print("  + origin_freq, dest_freq")

print(f"\nTotal features: {len(feature_list)}")

# Prepare data
X = df[feature_list].fillna(0)
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")

# Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ============================================================================
# GRADIENT BOOSTING
# ============================================================================
print("\n" + "="*80)
print("TRAINING GRADIENT BOOSTING")
print("="*80)

gb = GradientBoostingRegressor(
    n_estimators=200,
    max_depth=5,          # Shallow trees for better generalization
    learning_rate=0.1,
    min_samples_split=10,
    min_samples_leaf=5,
    subsample=0.8,        # Stochastic gradient boosting
    random_state=42,
    verbose=1
)

print("\nTraining...")
gb.fit(X_train_s, y_train)

y_pred = gb.predict(X_test_s)
y_pred_train = gb.predict(X_train_s)

# Metrics
test_r2 = r2_score(y_test, y_pred)
train_r2 = r2_score(y_train, y_pred_train)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)

print("\n" + "="*80)
print("RESULTS")
print("="*80)
print(f"Train R²: {train_r2:.4f}")
print(f"Test R²:  {test_r2:.4f}")
print(f"RMSE:     {test_rmse:.2f} min")
print(f"MAE:      {test_mae:.2f} min")

# Save model
with open('wang_gradient_boost/gb_model.pkl', 'wb') as f:
    pickle.dump(gb, f)

# Feature importance
imp = pd.DataFrame({'Feature': feature_list, 'Importance': gb.feature_importances_})
imp = imp.sort_values('Importance', ascending=False)
imp.to_csv('wang_gradient_boost/feature_importances.csv', index=False)

print("\n" + "="*80)
print("FEATURE IMPORTANCE")
print("="*80)

max_imp = imp['Importance'].max() * 100
for _, row in imp.iterrows():
    pct = row['Importance'] * 100
    bar = '|' * int(pct)
    print(f"{row['Feature']:25s} {pct:5.1f}% {bar}")

print(f"\nMax importance: {max_imp:.1f}%")
if max_imp <= 30:
    print("EXCELLENT: Well-balanced (max <= 30%)")
elif max_imp <= 40:
    print("GOOD: Acceptable (max <= 40%)")

# ============================================================================
# VISUALIZATION
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Feature importance
ax = axes[0, 0]
colors = ['coral' if 'wide' in f or 'peak' in f else 
          'gold' if 'arrival' in f or 'traffic' in f else
          'steelblue' for f in imp['Feature']]
ax.barh(range(len(imp)), imp['Importance'], color=colors, edgecolor='black')
ax.set_yticks(range(len(imp)))
ax.set_yticklabels(imp['Feature'], fontsize=9)
ax.invert_yaxis()
ax.axvline(x=0.30, color='red', linestyle='--', label='30% threshold')
ax.set_xlabel('Importance', fontweight='bold')
ax.set_title(f'Gradient Boosting Feature Importance\nMax: {max_imp:.1f}%', fontweight='bold')
ax.legend()
ax.grid(axis='x', alpha=0.3)

for i, val in enumerate(imp['Importance']):
    ax.text(val, i, f' {val*100:.1f}%', va='center', fontsize=8)

# 2. Actual vs Predicted
ax = axes[0, 1]
ax.scatter(y_test, y_pred, alpha=0.3, s=10, c='steelblue')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel('Actual TAT (min)', fontweight='bold')
ax.set_ylabel('Predicted TAT (min)', fontweight='bold')
ax.set_title(f'R² = {test_r2:.4f}, RMSE = {test_rmse:.1f} min', fontweight='bold')
ax.grid(alpha=0.3)

# 3. Residuals
ax = axes[1, 0]
residuals = y_test - y_pred
ax.hist(residuals, bins=50, color='steelblue', edgecolor='navy', alpha=0.7)
ax.axvline(x=0, color='red', linestyle='--', lw=2)
ax.set_xlabel('Residual (min)', fontweight='bold')
ax.set_ylabel('Frequency', fontweight='bold')
ax.set_title(f'Residuals: Mean={residuals.mean():.1f}, Std={residuals.std():.1f}', fontweight='bold')

# 4. Comparison: RF vs GB
ax = axes[1, 1]
# Load v3 RF results for comparison
v3_r2 = 0.49  # From v3 results
metrics = ['RF v3\n(balanced)', 'Gradient\nBoosting']
r2_vals = [v3_r2, test_r2]
colors_bar = ['coral', 'steelblue']
bars = ax.bar(metrics, r2_vals, color=colors_bar, edgecolor='black')
ax.axhline(y=0.7, color='green', linestyle='--', lw=2, label='Target: 0.70')
ax.set_ylabel('Test R²', fontweight='bold')
ax.set_title('Model Comparison', fontweight='bold')
ax.legend()
ax.set_ylim([0, 1])

for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.3f}', 
            ha='center', fontweight='bold')

plt.suptitle('Gradient Boosting vs Random Forest', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('wang_gradient_boost/visualizations/comparison.png', dpi=200)
plt.close()

print("\nSaved to: wang_gradient_boost/")
print(f"\nSUMMARY:")
print(f"  Gradient Boosting R²: {test_r2:.4f}")
print(f"  Max feature importance: {max_imp:.1f}%")
print(f"  Improvement over RF v3: {(test_r2 - v3_r2)*100:.1f} percentage points")
