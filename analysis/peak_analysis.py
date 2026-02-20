"""
Peak Time Analysis - VERIFIED
Comparing with dataset and using accurate thresholds
- Daily: Top 10% as peak
- Seasonal: 15% threshold for peak months
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

os.makedirs('peak_analysis', exist_ok=True)

print("="*80)
print("PEAK TIME ANALYSIS - VERIFIED")
print("="*80)

# Load dataset
df = pd.read_csv('master_turnaround_dataset_v2.csv', low_memory=False)
TARGET = 'turnaround_time_minutes'

# Filter valid data
df = df.dropna(subset=[TARGET])
df = df[(df[TARGET] >= 15) & (df[TARGET] <= 180)]

# Datetime
if 'land_time' in df.columns:
    df['arrival_time'] = pd.to_datetime(df['land_time'], errors='coerce')
else:
    df['arrival_time'] = pd.to_datetime(df['start_datetime'], errors='coerce')

df = df.dropna(subset=['arrival_time'])

# Extract time features
df['hour'] = df['arrival_time'].dt.hour
df['month'] = df['arrival_time'].dt.month

print(f"\nTotal flights in dataset: {len(df):,}")

# ============================================================================
# VERIFY RAW DATA - HOURLY
# ============================================================================
print("\n" + "="*80)
print("HOURLY BREAKDOWN (RAW DATA)")
print("="*80)

hourly_counts = df.groupby('hour').size()
total_flights = len(df)

print(f"\n{'Hour':<10} {'Flights':>10} {'Percentage':>12}")
print("-" * 35)
for hour in range(24):
    count = hourly_counts.get(hour, 0)
    pct = count / total_flights * 100
    print(f"{hour:02d}:00      {count:>10,}   {pct:>10.2f}%")

print("-" * 35)
print(f"{'TOTAL':<10} {total_flights:>10,}   {100.00:>10.2f}%")

# ============================================================================
# VERIFY RAW DATA - MONTHLY
# ============================================================================
print("\n" + "="*80)
print("MONTHLY BREAKDOWN (RAW DATA)")
print("="*80)

monthly_counts = df.groupby('month').size()
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

print(f"\n{'Month':<10} {'Flights':>10} {'Percentage':>12}")
print("-" * 35)
for m in range(1, 13):
    count = monthly_counts.get(m, 0)
    pct = count / total_flights * 100
    marker = " **PEAK**" if pct >= 15 else ""
    print(f"{month_names[m-1]:<10} {count:>10,}   {pct:>10.2f}%{marker}")

print("-" * 35)
print(f"{'TOTAL':<10} {total_flights:>10,}   {100.00:>10.2f}%")

# ============================================================================
# PEAK HOURS - Top 10%
# ============================================================================
print("\n" + "="*80)
print("PEAK HOURS IDENTIFICATION (Top 10%)")
print("="*80)

# Sort hours by flight count
hourly_sorted = hourly_counts.sort_values(ascending=False)
top_10_pct_count = int(len(hourly_sorted) * 0.10)  # Top 10% of hours
if top_10_pct_count < 1:
    top_10_pct_count = 1

# Top 10% busiest hours (by count threshold)
threshold_10pct = hourly_sorted.iloc[max(1, int(len(hourly_sorted)*0.1))]
peak_hours = hourly_counts[hourly_counts >= threshold_10pct].index.tolist()

# Alternative: Top 2-3 busiest hours
top_hours = hourly_sorted.head(3).index.tolist()

print(f"\nTop 10% threshold: {threshold_10pct:,} flights")
print(f"Peak hours (above threshold): {sorted(peak_hours)}")
print(f"\nTop 3 busiest hours:")
for h in top_hours:
    print(f"  {h:02d}:00 - {hourly_counts[h]:,} flights ({hourly_counts[h]/total_flights*100:.1f}%)")

# ============================================================================
# PEAK MONTHS - 15% threshold
# ============================================================================
print("\n" + "="*80)
print("PEAK MONTHS IDENTIFICATION (>= 15%)")
print("="*80)

monthly_pct = monthly_counts / total_flights * 100
peak_months = monthly_pct[monthly_pct >= 15].index.tolist()

print(f"\nThreshold: >= 15% of flights")
print(f"Peak months: {[month_names[m-1] for m in peak_months]}")

if peak_months:
    print(f"\nPeak month details:")
    for m in peak_months:
        print(f"  {month_names[m-1]} - {monthly_counts[m]:,} flights ({monthly_pct[m]:.1f}%)")
else:
    print("\nNo single month has >= 15% of flights")
    print("Top 3 months:")
    for m in monthly_counts.nlargest(3).index:
        print(f"  {month_names[m-1]} - {monthly_counts[m]:,} flights ({monthly_pct[m]:.1f}%)")

# ============================================================================
# CREATE VISUALIZATIONS
# ============================================================================
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

# ---------- PEAK HOURS GRAPH ----------
fig, ax = plt.subplots(figsize=(14, 7))

hours = list(range(24))
counts = [hourly_counts.get(h, 0) for h in hours]
pcts = [c/total_flights*100 for c in counts]

# Color: red for peak hours
colors = ['#FF6B6B' if h in peak_hours else '#4ECDC4' for h in hours]

bars = ax.bar(hours, counts, color=colors, edgecolor='black', linewidth=1)

# Threshold line
ax.axhline(y=threshold_10pct, color='red', linestyle='--', linewidth=2, 
           label=f'Top 10% Threshold ({threshold_10pct:,} flights)')

ax.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Flights', fontsize=12, fontweight='bold')
ax.set_title(f'Flight Distribution by Hour of Day (n={total_flights:,})\nPeak Hours Highlighted (Top 10%)', 
             fontsize=14, fontweight='bold')
ax.set_xticks(hours)
ax.set_xticklabels([f'{h:02d}:00' for h in hours], rotation=45, ha='right')
ax.grid(axis='y', alpha=0.3)
ax.legend()

# Add count labels
for i, (count, pct) in enumerate(zip(counts, pcts)):
    if count > 0:
        ax.text(i, count + max(counts)*0.02, f'{count:,}', ha='center', fontsize=7, rotation=90)

# Peak hours annotation
peak_str = ', '.join([f'{h:02d}:00' for h in sorted(peak_hours)])
ax.text(0.02, 0.98, f'Peak Hours: {peak_str}', transform=ax.transAxes, fontsize=10, 
        fontweight='bold', verticalalignment='top', 
        bbox=dict(boxstyle='round', facecolor='#FF6B6B', alpha=0.3))

plt.tight_layout()
plt.savefig('peak_analysis/Peak_Hours_Verified.png', dpi=300, bbox_inches='tight')
print("Saved: Peak_Hours_Verified.png")
plt.close()

# ---------- PEAK MONTHS GRAPH ----------
fig, ax = plt.subplots(figsize=(12, 7))

months = list(range(1, 13))
m_counts = [monthly_counts.get(m, 0) for m in months]
m_pcts = [c/total_flights*100 for c in m_counts]

# Color: red if >= 15%
colors = ['#FF6B6B' if m_pcts[i] >= 15 else '#4ECDC4' for i in range(12)]

bars = ax.bar(range(12), m_counts, color=colors, edgecolor='black', linewidth=1)

# 15% threshold line (as flight count)
threshold_15pct = total_flights * 0.15
ax.axhline(y=threshold_15pct, color='red', linestyle='--', linewidth=2, 
           label=f'15% Threshold ({threshold_15pct:,.0f} flights)')

ax.set_xlabel('Month', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Flights', fontsize=12, fontweight='bold')
ax.set_title(f'Flight Distribution by Month (n={total_flights:,})\nPeak Months Highlighted (>= 15%)', 
             fontsize=14, fontweight='bold')
ax.set_xticks(range(12))
ax.set_xticklabels(month_names, fontsize=11)
ax.grid(axis='y', alpha=0.3)
ax.legend()

# Add percentage labels
for i, (count, pct) in enumerate(zip(m_counts, m_pcts)):
    if count > 0:
        ax.text(i, count + max(m_counts)*0.02, f'{pct:.1f}%', ha='center', fontsize=10, fontweight='bold')

# Peak months annotation
if peak_months:
    peak_str = ', '.join([month_names[m-1] for m in sorted(peak_months)])
    ax.text(0.02, 0.98, f'Peak Months (≥15%): {peak_str}', transform=ax.transAxes, fontsize=10, 
            fontweight='bold', verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='#FF6B6B', alpha=0.3))
else:
    ax.text(0.02, 0.98, 'No month ≥15% (fairly even distribution)', transform=ax.transAxes, fontsize=10, 
            fontweight='bold', verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='#4ECDC4', alpha=0.3))

plt.tight_layout()
plt.savefig('peak_analysis/Peak_Months_Verified.png', dpi=300, bbox_inches='tight')
print("Saved: Peak_Months_Verified.png")
plt.close()

print("\n" + "="*80)
print("VERIFICATION COMPLETE")
print("="*80)
print(f"\nFiles saved to: peak_analysis/")
print(f"  - Peak_Hours_Verified.png")
print(f"  - Peak_Months_Verified.png")
