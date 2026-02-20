import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Create output directory
os.makedirs('outputs/exploration', exist_ok=True)

# Load dataset
print("Loading dataset...")
df = pd.read_csv('master_turnaround_dataset_v2.csv')
print(f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns\n")

# Identify turnaround time column
print("="*80)
print("IDENTIFYING TURNAROUND TIME COLUMN")
print("="*80)

# Look for turnaround-related columns
turnaround_candidates = [col for col in df.columns if any(x in col.lower() for x in ['turn', 'tat', 'duration'])]
print(f"\nTurnaround time candidates found: {len(turnaround_candidates)}")
for col in turnaround_candidates:
    non_null = df[col].notna().sum()
    if df[col].dtype in ['int64', 'float64'] and non_null > 0:
        print(f"\n{col}:")
        print(f"  Non-null: {non_null:,} ({non_null/len(df)*100:.1f}%)")
        print(f"  Mean: {df[col].mean():.2f} | Median: {df[col].median():.2f}")
        print(f"  Min: {df[col].min():.2f} | Max: {df[col].max():.2f}")
        print(f"  Std: {df[col].std():.2f}")

# Find the main turnaround time column (assuming it's the one with most data or most logical name)
turnaround_col = None
for col in df.columns:
    if 'turnaround' in col.lower() and 'time' in col.lower():
        turnaround_col = col
        break

# If not found, look for any column with 'turn' in it
if turnaround_col is None:
    for col in turnaround_candidates:
        if df[col].dtype in ['int64', 'float64'] and df[col].notna().sum() > 1000:
            turnaround_col = col
            break

if turnaround_col:
    print(f"\n✓ Selected turnaround time column: '{turnaround_col}'")
else:
    print("\n✗ Could not automatically identify turnaround time column")
    print("Available candidates:")
    for col in turnaround_candidates:
        print(f"  - {col}")

# Identify datetime columns for peak analysis
print("\n" + "="*80)
print("IDENTIFYING TEMPORAL COLUMNS")
print("="*80)

datetime_cols = [col for col in df.columns if any(x in col.lower() for x in ['datetime', 'date', 'time']) 
                 and 'error' not in col.lower() and 'diff' not in col.lower()]

print(f"\nDatetime columns found: {len(datetime_cols)}")
for col in datetime_cols[:10]:  # Show first 10
    print(f"  - {col}: {df[col].notna().sum():,} non-null")

# Try to find the main datetime column
main_datetime_col = None
for col in ['datetime', 'start_datetime', 'arrival_datetime', 'datetime_weather']:
    if col in df.columns:
        main_datetime_col = col
        break

if main_datetime_col:
    print(f"\n✓ Selected datetime column: '{main_datetime_col}'")
else:
    # Use the first non-null datetime column
    for col in datetime_cols:
        if df[col].notna().sum() > 1000:
            main_datetime_col = col
            break
    if main_datetime_col:
        print(f"\n✓ Selected datetime column: '{main_datetime_col}'")

# Analyze hourly flight frequency
if main_datetime_col:
    print("\n" + "="*80)
    print("HOURLY FLIGHT FREQUENCY ANALYSIS")
    print("="*80)
    
    # Convert to datetime
    df[main_datetime_col] = pd.to_datetime(df[main_datetime_col], errors='coerce')
    
    # Extract hour
    df['hour'] = df[main_datetime_col].dt.hour
    
    # Count flights per hour
    hourly_counts = df['hour'].value_counts().sort_index()
    
    print("\nFlights per hour:")
    print(hourly_counts)
    
    # Calculate statistics
    mean_flights = hourly_counts.mean()
    std_flights = hourly_counts.std()
    
    print(f"\nMean flights per hour: {mean_flights:.1f}")
    print(f"Std deviation: {std_flights:.1f}")
    
    # Define peak hours as those above mean + 0.5*std
    peak_threshold = mean_flights + 0.5 * std_flights
    print(f"\nPeak threshold (mean + 0.5*std): {peak_threshold:.1f} flights/hour")
    
    peak_hours = hourly_counts[hourly_counts >= peak_threshold].index.tolist()
    off_peak_hours = hourly_counts[hourly_counts < peak_threshold].index.tolist()
    
    print(f"\n✓ PEAK HOURS: {sorted(peak_hours)}")
    print(f"  Total flights in peak hours: {hourly_counts[peak_hours].sum():,} ({hourly_counts[peak_hours].sum()/len(df)*100:.1f}%)")
    
    print(f"\n✓ OFF-PEAK HOURS: {sorted(off_peak_hours)}")
    print(f"  Total flights in off-peak hours: {hourly_counts[off_peak_hours].sum():,} ({hourly_counts[off_peak_hours].sum()/len(df)*100:.1f}%)")
    
    # Create peak indicator
    df['is_peak'] = df['hour'].isin(peak_hours).astype(int)
    
    # Visualizations
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    # 1. Hourly flight frequency
    plt.figure(figsize=(14, 6))
    bars = plt.bar(hourly_counts.index, hourly_counts.values, color='skyblue', edgecolor='navy', alpha=0.7)
    
    # Color peak hours differently
    for hour in peak_hours:
        if hour in hourly_counts.index:
            idx = list(hourly_counts.index).index(hour)
            bars[idx].set_color('coral')
    
    plt.axhline(y=peak_threshold, color='red', linestyle='--', linewidth=2, label=f'Peak Threshold ({peak_threshold:.0f})')
    plt.axhline(y=mean_flights, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Mean ({mean_flights:.0f})')
    
    plt.xlabel('Hour of Day', fontsize=12, fontweight='bold')
    plt.ylabel('Number of Flights', fontsize=12, fontweight='bold')
    plt.title('Hourly Flight Frequency Distribution - Peak vs Off-Peak', fontsize=14, fontweight='bold')
    plt.xticks(range(24))
    plt.legend(fontsize=10)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/exploration/hourly_flight_frequency.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: outputs/exploration/hourly_flight_frequency.png")
    plt.close()
    
    # 2. Peak vs Off-Peak comparison
    if turnaround_col:
        df_clean = df.dropna(subset=[turnaround_col, 'is_peak'])
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Box plot
        peak_data = df_clean[df_clean['is_peak'] == 1][turnaround_col]
        offpeak_data = df_clean[df_clean['is_peak'] == 0][turnaround_col]
        
        axes[0].boxplot([peak_data, offpeak_data], labels=['Peak', 'Off-Peak'], 
                        patch_artist=True,
                        boxprops=dict(facecolor='lightblue', alpha=0.7),
                        medianprops=dict(color='red', linewidth=2))
        axes[0].set_ylabel('Turnaround Time', fontsize=12, fontweight='bold')
        axes[0].set_title('Turnaround Time: Peak vs Off-Peak', fontsize=13, fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)
        
        # Histogram
        axes[1].hist(peak_data, bins=50, alpha=0.6, label='Peak', color='coral', edgecolor='black')
        axes[1].hist(offpeak_data, bins=50, alpha=0.6, label='Off-Peak', color='skyblue', edgecolor='black')
        axes[1].set_xlabel('Turnaround Time', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[1].set_title('Distribution Comparison', fontsize=13, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/exploration/peak_vs_offpeak_turnaround.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: outputs/exploration/peak_vs_offpeak_turnaround.png")
        plt.close()
        
        # Statistical comparison
        print("\n" + "="*80)
        print("PEAK VS OFF-PEAK TURNAROUND TIME STATISTICS")
        print("="*80)
        
        print("\nPEAK HOURS:")
        print(peak_data.describe())
        
        print("\nOFF-PEAK HOURS:")
        print(offpeak_data.describe())
        
        print(f"\nMean difference: {peak_data.mean() - offpeak_data.mean():.2f}")
        print(f"Median difference: {peak_data.median() - offpeak_data.median():.2f}")
        
        # Save peak hours configuration
        peak_config = {
            'peak_hours': sorted(peak_hours),
            'off_peak_hours': sorted(off_peak_hours),
            'peak_threshold': float(peak_threshold),
            'mean_flights_per_hour': float(mean_flights),
            'std_flights_per_hour': float(std_flights),
            'turnaround_col': turnaround_col,
            'datetime_col': main_datetime_col
        }
        
        # Save as Python config file
        with open('peak_config.py', 'w') as f:
            f.write("# Auto-generated peak time configuration\n")
            f.write(f"PEAK_HOURS = {sorted(peak_hours)}\n")
            f.write(f"OFF_PEAK_HOURS = {sorted(off_peak_hours)}\n")
            f.write(f"PEAK_THRESHOLD = {peak_threshold:.2f}\n")
            f.write(f"TURNAROUND_COL = '{turnaround_col}'\n")
            f.write(f"DATETIME_COL = '{main_datetime_col}'\n")
        
        print("\n✓ Peak configuration saved to peak_config.py")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print("\nNext steps:")
print("1. Review the generated visualizations in outputs/exploration/")
print("2. Verify that the peak hour definition makes sense")
print("3. Proceed to data preprocessing and model training")
