import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import os

# Import peak configuration
from peak_config import PEAK_HOURS, TURNAROUND_COL, DATETIME_COL

# Create output directory
os.makedirs('outputs/processed_data', exist_ok=True)

print("="*80)
print("DATA PREPROCESSING PIPELINE")
print("="*80)

# Load dataset
print("\n1. Loading dataset...")
df = pd.read_csv('master_turnaround_dataset_v2.csv')
print(f"   Original dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

# Convert datetime column
print(f"\n2. Processing datetime column: '{DATETIME_COL}'")
df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL], errors='coerce')

# Extract temporal features
print("\n3. Creating temporal features...")
df['hour'] = df[DATETIME_COL].dt.hour
df['day_of_week'] = df[DATETIME_COL].dt.dayofweek  # 0=Monday, 6=Sunday
df['month'] = df[DATETIME_COL].dt.month
df['day_of_month'] = df[DATETIME_COL].dt.day
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['is_peak'] = df['hour'].isin(PEAK_HOURS).astype(int)

print(f"   ✓ Created: hour, day_of_week, month, day_of_month, is_weekend, is_peak")

# Filter dataset to rows with valid turnaround time
print(f"\n4. Filtering valid turnaround time data...")
df_clean = df.dropna(subset=[TURNAROUND_COL]).copy()
print(f"   Rows with valid turnaround time: {len(df_clean):,} ({len(df_clean)/len(df)*100:.1f}%)")

# Remove outliers (optional - using IQR method)
print(f"\n5. Handling outliers in turnaround time...")
Q1 = df_clean[TURNAROUND_COL].quantile(0.25)
Q3 = df_clean[TURNAROUND_COL].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 3 * IQR
upper_bound = Q3 + 3 * IQR

before_outlier_removal = len(df_clean)
df_clean = df_clean[(df_clean[TURNAROUND_COL] >= lower_bound) & 
                     (df_clean[TURNAROUND_COL] <= upper_bound)]
print(f"   Removed {before_outlier_removal - len(df_clean):,} outliers (IQR method)")
print(f"   Final dataset: {len(df_clean):,} rows")
print(f"   Turnaround time range: {df_clean[TURNAROUND_COL].min():.2f} - {df_clean[TURNAROUND_COL].max():.2f} minutes")

# Select features for modeling
print(f"\n6. Selecting features for modeling...")

# Identify categorical columns
categorical_cols = ['actype', 'origin', 'dest']  # Aircraft type, origin, destination
categorical_cols = [col for col in categorical_cols if col in df_clean.columns]

# Identify numerical columns (weather, etc.)
numerical_cols = []
for col in df_clean.columns:
    if df_clean[col].dtype in ['int64', 'float64']:
        # Skip ID columns, datetime-related, and target
        if col not in [TURNAROUND_COL, 'hour', 'day_of_week', 'month', 'day_of_month', 
                       'is_weekend', 'is_peak', 'mode_s_hex'] and 'error' not in col.lower():
            # Check if column has reasonable data
            if df_clean[col].notna().sum() > len(df_clean) * 0.5:  # At least 50% non-null
                numerical_cols.append(col)

# Temporal features
temporal_cols = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_peak']

print(f"   Categorical features ({len(categorical_cols)}): {categorical_cols[:5]}{'...' if len(categorical_cols) > 5 else ''}")
print(f"   Numerical features ({len(numerical_cols)}): {numerical_cols[:5]}{'...' if len(numerical_cols) > 5 else ''}")
print(f"   Temporal features ({len(temporal_cols)}): {temporal_cols}")

# Handle missing values in selected features
print(f"\n7. Handling missing values...")

# For numerical columns: fill with median
for col in numerical_cols:
    if df_clean[col].isnull().any():
        median_val = df_clean[col].median()
        df_clean[col].fillna(median_val, inplace=True)

# For categorical columns: fill with mode or 'Unknown'
for col in categorical_cols:
    if df_clean[col].isnull().any():
        mode_val = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown'
        df_clean[col].fillna(mode_val, inplace=True)

print(f"   ✓ Missing values handled")

# Encode categorical variables
print(f"\n8. Encoding categorical variables...")
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df_clean[f'{col}_encoded'] = le.fit_transform(df_clean[col].astype(str))
    label_encoders[col] = le
    print(f"   ✓ Encoded '{col}': {len(le.classes_)} unique values")

# Create feature matrix
feature_cols = [f'{col}_encoded' for col in categorical_cols] + numerical_cols + temporal_cols
X = df_clean[feature_cols].copy()
y = df_clean[TURNAROUND_COL].copy()

print(f"\n9. Final feature matrix:")
print(f"   Features: {X.shape[1]} columns")
print(f"   Samples: {X.shape[0]:,} rows")
print(f"   Target (turnaround time): Mean = {y.mean():.2f}, Std = {y.std():.2f}")

# Check peak/off-peak distribution
peak_count = df_clean['is_peak'].sum()
offpeak_count = len(df_clean) - peak_count
print(f"\n   Peak samples: {peak_count:,} ({peak_count/len(df_clean)*100:.1f}%)")
print(f"   Off-peak samples: {offpeak_count:,} ({offpeak_count/len(df_clean)*100:.1f}%)")

# Split data - stratified by peak/off-peak
print(f"\n10. Creating train/test split (80/20, stratified by peak/off-peak)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=df_clean['is_peak']
)

print(f"    Training set: {X_train.shape[0]:,} samples")
print(f"    Test set: {X_test.shape[0]:,} samples")

# Also create the peak/off-peak indicators for train/test
train_indices = X_train.index
test_indices = X_test.index

peak_train = df_clean.loc[train_indices, 'is_peak'].values
peak_test = df_clean.loc[test_indices, 'is_peak'].values

print(f"    Training - Peak: {peak_train.sum():,}, Off-peak: {(peak_train == 0).sum():,}")
print(f"    Test - Peak: {peak_test.sum():,}, Off-peak: {(peak_test == 0).sum():,}")

# Feature scaling
print(f"\n11. Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"    ✓ Features scaled using StandardScaler")

# Convert back to DataFrames for easier handling
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

# Save processed data
print(f"\n12. Saving processed datasets...")

# Save as pickle for Python
with open('outputs/processed_data/processed_data.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'peak_train': peak_train,
        'peak_test': peak_test,
        'feature_names': feature_cols,
        'scaler': scaler,
        'label_encoders': label_encoders
    }, f)
print("    ✓ Saved: outputs/processed_data/processed_data.pkl")

# Also save feature information
with open('outputs/processed_data/feature_info.txt', 'w') as f:
    f.write("FEATURE INFORMATION\n")
    f.write("="*80 + "\n\n")
    f.write(f"Total features: {len(feature_cols)}\n\n")
    f.write("Categorical features (encoded):\n")
    for col in categorical_cols:
        f.write(f"  - {col}_encoded\n")
    f.write(f"\nNumerical features ({len(numerical_cols)}):\n")
    for col in numerical_cols:
        f.write(f"  - {col}\n")
    f.write(f"\nTemporal features:\n")
    for col in temporal_cols:
        f.write(f"  - {col}\n")

print("    ✓ Saved: outputs/processed_data/feature_info.txt")

# Save summary statistics
summary_stats = {
    'total_samples': len(df_clean),
    'training_samples': len(X_train),
    'test_samples': len(X_test),
    'num_features': X.shape[1],
    'peak_samples': int(peak_count),
    'offpeak_samples': int(offpeak_count),
    'target_mean': float(y.mean()),
    'target_std': float(y.std()),
    'target_min': float(y.min()),
    'target_max': float(y.max())
}

with open('outputs/processed_data/data_summary.txt', 'w') as f:
    f.write("DATA PREPROCESSING SUMMARY\n")
    f.write("="*80 + "\n\n")
    for key, value in summary_stats.items():
        f.write(f"{key}: {value}\n")

print("    ✓ Saved: outputs/processed_data/data_summary.txt")

print("\n" + "="*80)
print("PREPROCESSING COMPLETE!")
print("="*80)
print("\nReady for model training.")
print("\nDataset prepared:")
print(f"  - {X_train.shape[0]:,} training samples")
print(f"  - {X_test.shape[0]:,} test samples")
print(f"  - {X.shape[1]} features")
print(f"  - Target: {TURNAROUND_COL}")
print(f"  - Peak hours: {PEAK_HOURS}")
