"""
RAW FEATURES ONLY - Data Preprocessing
Uses ONLY existing columns from dataset, NO feature engineering
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import os

os.makedirs('raw_features_only/processed_data', exist_ok=True)
os.makedirs('raw_features_only/models', exist_ok=True)

print("="*80)
print("RAW FEATURES ONLY - DATA PREPROCESSING")
print("="*80)
print("\nNO FEATURE ENGINEERING - Using only existing columns")

# Load dataset
print("\n1. Loading dataset...")
df = pd.read_csv('master_turnaround_dataset_v2.csv', low_memory=False)
print(f"   Dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

# Target variable
TARGET_COL = 'turnaround_time_minutes'

# Filter to rows with valid target
print(f"\n2. Filtering valid turnaround time data...")
df_clean = df.dropna(subset=[TARGET_COL]).copy()
print(f"   Valid rows: {len(df_clean):,}")

# Remove outliers
Q1 = df_clean[TARGET_COL].quantile(0.25)
Q3 = df_clean[TARGET_COL].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 3 * IQR
upper = Q3 + 3 * IQR
df_clean = df_clean[(df_clean[TARGET_COL] >= lower) & (df_clean[TARGET_COL] <= upper)]
print(f"   After outlier removal: {len(df_clean):,} rows")

# Identify usable raw features
print(f"\n3. Identifying usable RAW features...")

# Exclude columns
exclude_cols = [
    TARGET_COL,  # Target
    'mode_s_hex', 'ufid', 'callsign', 'fdpid', 'trackids',  # IDs
    'geometry',  # Geometry data
    'datetime', 'datetime_utc', 'datetime_weather', 'date',  # Datetime columns (can't use directly)
    'start_datetime', 'end_datetime', 'land_time', 'takeoff_time',  # More datetime
]

# Numerical features (existing in dataset)
numerical_cols = []
for col in df_clean.columns:
    if col not in exclude_cols:
        if df_clean[col].dtype in ['int64', 'float64']:
            # Check if has sufficient non-null data
            if df_clean[col].notna().sum() > len(df_clean) * 0.3:  # At least 30% non-null
                numerical_cols.append(col)

# Categorical features
categorical_cols = []
for col in df_clean.columns:
    if col not in exclude_cols and col not in numerical_cols:
        if df_clean[col].dtype == 'object':
            # Only use if not too many unique values
            n_unique = df_clean[col].nunique()
            if 2 <= n_unique <= 100:  # Reasonable for encoding
                if df_clean[col].notna().sum() > len(df_clean) * 0.3:
                    categorical_cols.append(col)

print(f"\n   Numerical features: {len(numerical_cols)}")
print(f"   Categorical features: {len(categorical_cols)}")
print(f"   Total features: {len(numerical_cols) + len(categorical_cols)}")

print(f"\n   Sample numerical features:")
for col in numerical_cols[:10]:
    print(f"     - {col}")

print(f"\n   Sample categorical features:")
for col in categorical_cols[:10]:
    print(f"     - {col}")

# Handle missing values
print(f"\n4. Handling missing values...")
for col in numerical_cols:
    if df_clean[col].isnull().any():
        df_clean[col].fillna(df_clean[col].median(), inplace=True)

for col in categorical_cols:
    if df_clean[col].isnull().any():
        df_clean[col].fillna('Unknown', inplace=True)

# Encode categorical variables
print(f"\n5. Encoding categorical variables...")
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_clean[f'{col}_encoded'] = le.fit_transform(df_clean[col].astype(str))
    label_encoders[col] = le

# Create feature matrix
encoded_cat_cols = [f'{col}_encoded' for col in categorical_cols]
feature_cols = numerical_cols + encoded_cat_cols

X = df_clean[feature_cols].copy()
y = df_clean[TARGET_COL].copy()

print(f"\n6. Final feature matrix:")
print(f"   Features: {X.shape[1]}")
print(f"   Samples: {X.shape[0]:,}")
print(f"   Target mean: {y.mean():.2f} minutes")
print(f"   Target std: {y.std():.2f} minutes")

# Since we don't have hour/peak indicator, create pseudo peak/off-peak based on data distribution
# Use a simple approach: define peak based on datetime if available, or use median split
print(f"\n7. Creating peak/off-peak indicator WITHOUT feature engineering...")
print("   Strategy: Using median turnaround time as threshold")
print("   (Above median = 'peak-like', Below median = 'off-peak-like')")

median_tat = y.median()
is_peak = (y > median_tat).astype(int)
print(f"   Median: {median_tat:.2f} minutes")
print(f"   'Peak-like' samples: {is_peak.sum():,} ({is_peak.sum()/len(is_peak)*100:.1f}%)")
print(f"   'Off-peak-like' samples: {(is_peak==0).sum():,} ({(is_peak==0).sum()/len(is_peak)*100:.1f}%)")

# Train/test split stratified by pseudo-peak
print(f"\n8. Creating train/test split...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=is_peak
)

peak_train = is_peak[X_train.index].values
peak_test = is_peak[X_test.index].values

print(f"   Training: {len(X_train):,} samples")
print(f"   Test: {len(X_test):,} samples")

# Feature scaling
print(f"\n9. Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

# Save
print(f"\n10. Saving processed data...")
with open('raw_features_only/processed_data/data.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'peak_train': peak_train,
        'peak_test': peak_test,
        'feature_names': feature_cols,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols
    }, f)

print("   Saved: raw_features_only/processed_data/data.pkl")

# Save feature list
with open('raw_features_only/FEATURE_LIST.txt', 'w') as f:
    f.write("RAW FEATURES USED (NO ENGINEERING)\n")
    f.write("="*80 + "\n\n")
    f.write(f"Total Features: {len(feature_cols)}\n\n")
    f.write("NUMERICAL FEATURES:\n")
    for col in numerical_cols:
        f.write(f"  - {col}\n")
    f.write(f"\nCATEGORICAL FEATURES (encoded):\n")
    for col in categorical_cols:
        f.write(f"  - {col}_encoded (from {col})\n")

print("   Saved: raw_features_only/FEATURE_LIST.txt")

print("\n" + "="*80)
print("RAW FEATURES PREPROCESSING COMPLETE")
print("="*80)
print(f"\nUsed {len(feature_cols)} RAW features from dataset")
print("No hour, day_of_week, month, or other temporal features created")
print("\nReady for model training!")
