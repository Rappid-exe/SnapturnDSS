"""
WANG METHOD V3 ENHANCED
User-specified improvements:
1. Filter 15-180 minutes (operational turnarounds)
2. Add airline context (is_low_cost)
3. Add stand_encoded (target encoding)
4. Add avg_turnaround_last_5 (Wang's flow feature)
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import os
from datetime import timedelta

os.makedirs('wang_v3_enhanced', exist_ok=True)
os.makedirs('wang_v3_enhanced/visualizations', exist_ok=True)

print("="*80)
print("WANG METHOD V3 ENHANCED")
print("="*80)
print("\nUser-specified improvements:")
print("  1. Filter 15-180 min (operational turnarounds)")
print("  2. Add is_low_cost (airline context)")
print("  3. Add stand_encoded (target encoding)")
print("  4. Add avg_turnaround_last_5 (Wang flow feature)")

# Load dataset
df = pd.read_csv('master_turnaround_dataset_v2.csv', low_memory=False)
TARGET = 'turnaround_time_minutes'

print(f"\nOriginal dataset: {len(df):,} rows")

# ============================================================================
# 1. FILTER OUTLIERS: 15-180 minutes
# ============================================================================
print("\n1. Filtering to 15-180 minutes...")
df = df.dropna(subset=[TARGET])
df = df[(df[TARGET] >= 15) & (df[TARGET] <= 180)]
print(f"   After filtering: {len(df):,} rows")

# Datetime
if 'land_time' in df.columns:
    df['arrival_time'] = pd.to_datetime(df['land_time'], errors='coerce')
else:
    df['arrival_time'] = pd.to_datetime(df['start_datetime'], errors='coerce')

df = df.dropna(subset=['arrival_time']).sort_values('arrival_time').reset_index(drop=True)

feature_list = []

print("\n" + "="*80)
print("FEATURE ENGINEERING")
print("="*80)

# ============================================================================
# ORIGINAL FEATURES (from v3)
# ============================================================================
print("\n>>> ORIGINAL FEATURES <<<")

# Weather
for col in ['temp_c', 'dewpoint_c', 'wind_speed_kt', 'wind_dir_deg', 'pressure_hpa', 'viz_m']:
    if col in df.columns and df[col].notna().sum() > len(df)*0.3:
        df[col] = df[col].fillna(df[col].median())
        feature_list.append(col)
        print(f"  + {col}")

# Time
df['hour'] = df['arrival_time'].dt.hour
df['day_of_week'] = df['arrival_time'].dt.dayofweek
df['month'] = df['arrival_time'].dt.month
feature_list.extend(['hour', 'day_of_week', 'month'])
print("  + hour, day_of_week, month")

# ============================================================================
# ENGINEERED FEATURES (v3 + new)
# ============================================================================
print("\n>>> ENGINEERED FEATURES <<<")

# Aircraft - is_wide_body
wide_body = ['A330', 'A332', 'A333', 'A350', 'A359', 'A380', 'A388',
             'B744', 'B748', 'B772', 'B773', 'B777', 'B77W', 'B787', 'B788', 'B789']
df['is_wide_body'] = df['actype'].isin(wide_body).astype(int)
feature_list.append('is_wide_body')
print(f"  + is_wide_body: {df['is_wide_body'].sum()} wide-body flights")

# ============================================================================
# 2. AIRLINE CONTEXT - is_low_cost
# ============================================================================
print("\n2. Adding airline context...")

# Low-cost carriers (common ones)
low_cost_indicators = ['RYR', 'EZY', 'EZS', 'WZZ', 'FR', 'U2', 'W6', 'W9']

# Check for callsign or airline column
if 'callsign' in df.columns:
    df['is_low_cost'] = df['callsign'].str[:3].isin(low_cost_indicators).astype(int)
    feature_list.append('is_low_cost')
    print(f"   + is_low_cost (from callsign): {df['is_low_cost'].sum()} low-cost flights")
elif 'airline' in df.columns:
    df['is_low_cost'] = df['airline'].isin(low_cost_indicators).astype(int)
    feature_list.append('is_low_cost')
    print(f"   + is_low_cost (from airline): {df['is_low_cost'].sum()} low-cost flights")
else:
    # Infer from aircraft type (low-cost typically use A320/B737)
    lc_aircraft = ['B738', 'B737', 'A320', 'A319', 'A20N', 'B38M']
    df['is_low_cost'] = df['actype'].isin(lc_aircraft).astype(int)
    feature_list.append('is_low_cost')
    print(f"   + is_low_cost (inferred from actype): {df['is_low_cost'].sum()} likely low-cost")

# ============================================================================
# 3. STAND/GATE CONTEXT - Target Encoding
# ============================================================================
print("\n3. Adding stand context (target encoding)...")

stand_col = None
for possible in ['stand', 'Stand_ID', 'gate', 'Gate']:
    if possible in df.columns:
        stand_col = possible
        break

if stand_col:
    # Target encoding: mean turnaround time per stand
    stand_means = df.groupby(stand_col)[TARGET].mean()
    df['stand_encoded'] = df[stand_col].map(stand_means)
    df['stand_encoded'] = df['stand_encoded'].fillna(df['stand_encoded'].median())
    feature_list.append('stand_encoded')
    print(f"   + stand_encoded: {df[stand_col].nunique()} unique stands")
else:
    print("   ! No stand column found")

# ============================================================================
# 4. WANG'S FLOW FEATURE - avg_turnaround_last_5
# ============================================================================
print("\n4. Adding Wang's flow feature...")
print("   Computing avg_turnaround_last_5...")

# Rolling average of last 5 departures' turnaround times
avg_tat_last_5 = []
tat_values = df[TARGET].values

for i in range(len(df)):
    if i < 5:
        avg_tat_last_5.append(tat_values[:i].mean() if i > 0 else tat_values[0])
    else:
        avg_tat_last_5.append(tat_values[i-5:i].mean())
    if i % 3000 == 0:
        print(f"   {i}/{len(df)}...", end='\r')

df['avg_turnaround_last_5'] = avg_tat_last_5
feature_list.append('avg_turnaround_last_5')
print(f"\n   + avg_turnaround_last_5: mean={df['avg_turnaround_last_5'].mean():.1f}")

# ============================================================================
# CONGESTION FEATURES (from v3)
# ============================================================================
print("\n5. Congestion features...")

# Arrival rate
rates = []
for idx, row in df.iterrows():
    window = row['arrival_time'] - timedelta(minutes=60)
    rate = len(df[(df['arrival_time'] >= window) & (df['arrival_time'] < row['arrival_time'])])
    rates.append(rate)
    if idx % 3000 == 0:
        print(f"   {idx}/{len(df)}...", end='\r')
df['arrival_rate_60min'] = rates
feature_list.append('arrival_rate_60min')

# Hourly traffic
hourly_counts = df.groupby(df['arrival_time'].dt.floor('H')).size()
df['hourly_traffic'] = df['arrival_time'].dt.floor('H').map(hourly_counts)
feature_list.append('hourly_traffic')
print(f"\n   + arrival_rate_60min, hourly_traffic")

# Peak and weekend
df['is_peak_hour'] = (df['hour'].between(7, 9) | df['hour'].between(17, 20)).astype(int)
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
feature_list.extend(['is_peak_hour', 'is_weekend'])
print("   + is_peak_hour, is_weekend")

# Route frequency
if 'origin' in df.columns:
    df['origin_freq'] = df['origin'].map(df['origin'].value_counts(normalize=True)).fillna(0)
    feature_list.append('origin_freq')
if 'dest' in df.columns:
    df['dest_freq'] = df['dest'].map(df['dest'].value_counts(normalize=True)).fillna(0)
    feature_list.append('dest_freq')
print("   + origin_freq, dest_freq")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print(f"TOTAL FEATURES: {len(feature_list)}")
print("="*80)
for f in feature_list:
    print(f"  - {f}")

# Prepare data
X = df[feature_list].fillna(0)
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTrain: {len(X_train):,}, Test: {len(X_test):,}")

# Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ============================================================================
# TRAIN RANDOM FOREST
# ============================================================================
print("\n" + "="*80)
print("TRAINING RANDOM FOREST")
print("="*80)

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1,
    verbose=1
)

rf.fit(X_train_s, y_train)

y_pred = rf.predict(X_test_s)
y_pred_train = rf.predict(X_train_s)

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

# Save
with open('wang_v3_enhanced/rf_model.pkl', 'wb') as f:
    pickle.dump(rf, f)

# Feature importance
imp = pd.DataFrame({'Feature': feature_list, 'Importance': rf.feature_importances_})
imp = imp.sort_values('Importance', ascending=False)
imp.to_csv('wang_v3_enhanced/feature_importances.csv', index=False)

print("\n" + "="*80)
print("FEATURE IMPORTANCE")
print("="*80)

max_imp = imp['Importance'].max() * 100
for _, row in imp.iterrows():
    pct = row['Importance'] * 100
    bar = '|' * int(pct)
    print(f"{row['Feature']:25s} {pct:5.1f}% {bar}")

print(f"\nMax importance: {max_imp:.1f}%")

# ============================================================================
# VISUALIZATION
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Feature importance
ax = axes[0, 0]
colors = ['coral' if 'wide' in f or 'low_cost' in f else 
          'gold' if 'arrival' in f or 'traffic' in f or 'avg_turnaround' in f else
          'lightgreen' if 'stand' in f else
          'steelblue' for f in imp['Feature']]
ax.barh(range(len(imp)), imp['Importance'], color=colors, edgecolor='black')
ax.set_yticks(range(len(imp)))
ax.set_yticklabels(imp['Feature'], fontsize=8)
ax.invert_yaxis()
ax.axvline(x=0.30, color='red', linestyle='--', label='30% threshold')
ax.set_xlabel('Importance', fontweight='bold')
ax.set_title(f'Feature Importance (Max: {max_imp:.1f}%)\nCoral=Aircraft, Gold=Congestion, Green=Stand', fontweight='bold')
ax.legend()
ax.grid(axis='x', alpha=0.3)

for i, val in enumerate(imp['Importance']):
    ax.text(val, i, f' {val*100:.1f}%', va='center', fontsize=7)

# 2. Actual vs Predicted
ax = axes[0, 1]
ax.scatter(y_test, y_pred, alpha=0.3, s=10, c='steelblue')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax.set_xlabel('Actual TAT (min)', fontweight='bold')
ax.set_ylabel('Predicted TAT (min)', fontweight='bold')
ax.set_title(f'R² = {test_r2:.4f}, RMSE = {test_rmse:.1f} min', fontweight='bold', fontsize=12)
ax.grid(alpha=0.3)

# 3. Residuals
ax = axes[1, 0]
residuals = y_test - y_pred
ax.hist(residuals, bins=50, color='steelblue', edgecolor='navy', alpha=0.7)
ax.axvline(x=0, color='red', linestyle='--', lw=2)
ax.set_xlabel('Residual (min)', fontweight='bold')
ax.set_ylabel('Frequency', fontweight='bold')
ax.set_title(f'Residuals: Mean={residuals.mean():.1f}, Std={residuals.std():.1f}', fontweight='bold')

# 4. Comparison with original v3
ax = axes[1, 1]
v3_original_r2 = 0.49
metrics = ['V3 Original', 'V3 Enhanced']
r2_vals = [v3_original_r2, test_r2]
colors_bar = ['coral', 'steelblue']
bars = ax.bar(metrics, r2_vals, color=colors_bar, edgecolor='black')
ax.axhline(y=0.7, color='green', linestyle='--', lw=2, label='Target: 0.70')
ax.set_ylabel('Test R²', fontweight='bold')
ax.set_title('Improvement over Original V3', fontweight='bold')
ax.legend()
ax.set_ylim([0, 1])

for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.3f}', 
            ha='center', fontweight='bold')

improvement = (test_r2 - v3_original_r2) * 100
ax.text(0.5, 0.15, f'+{improvement:.1f}%\nimprovement', transform=ax.transAxes,
        fontsize=14, ha='center', fontweight='bold', color='green')

plt.suptitle('Wang Method V3 Enhanced\n(with stand encoding + flow feature)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('wang_v3_enhanced/visualizations/results.png', dpi=200)
plt.close()

print(f"\nSaved to: wang_v3_enhanced/")
print(f"\nIMPROVEMENT: {improvement:.1f} percentage points over original V3!")
