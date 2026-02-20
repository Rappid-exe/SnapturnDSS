# SnapturnDSS — Aircraft Turnaround Prediction Models

**Research Project:** EMS690U Integrated Design Project  
**Airport:** Manchester Airport (MAN)  
**Objective:** Predict aircraft turnaround times and analyse the impact of peak vs. off-peak operations.

---

## 📁 Project Structure

```
SnapturnDSS/
│
├── models/                        # Predictive model scripts
│   ├── wang_v3_comparison.py      # ⭐ MAIN: 3-model comparison (RF, GB, LR)
│   ├── wang_v3_enhanced.py        # Enhanced RF with airline/stand features
│   └── wang_gradient_boost.py    # Standalone Gradient Boosting model
│
├── data_pipeline/                 # Data loading & feature engineering
│   ├── data_preprocessing.py     # Main preprocessing pipeline
│   ├── preprocess_raw_features.py # Raw feature extraction
│   └── peak_config.py            # Peak hour definitions (10-12, 15:00)
│
├── analysis/                      # Exploratory & evaluation scripts
│   ├── peak_analysis.py          # ⭐ Peak vs. off-peak TAT analysis
│   ├── identify_peak_times.py    # Statistical peak detection (Mean + 1SD)
│   ├── feature_importance_analysis.py  # Feature ranking analysis
│   └── evaluate_models.py        # Model evaluation metrics
│
├── outputs/
│   └── wang_v3_comparison/       # Results, charts, and summary tables
│       ├── model_comparison.png
│       ├── FEATURE_EXPLANATION_TABLE.txt
│       └── DISCUSSION_PEAK_ANALYSIS.txt
│
├── Model_Feature_Recap.md        # Plain-English model & feature notes
└── Model_and_Feature_Summary.md  # Detailed feature selection rationale
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

### 2. Add the Dataset
Place `master_turnaround_dataset_v2.csv` in the **root** of this repo (not included due to size).

### 3. Run the Main Model Comparison
```bash
python models/wang_v3_comparison.py
```
This will:
- Train **Random Forest**, **Gradient Boosting**, and **Linear Regression** on the Wang V3 feature set.  
- Output R², RMSE, MAE metrics.
- Save feature importance charts and scatter plots to `outputs/`.

### 4. Run Peak Time Analysis
```bash
python analysis/peak_analysis.py
python analysis/identify_peak_times.py
```

---

## 📊 Model Performance Summary

| Model | R² | RMSE (min) | MAE (min) |
|---|---|---|---|
| **Random Forest** | **0.5210** | **22.34** | **15.70** |
| Gradient Boosting | 0.4999 | 22.82 | 16.15 |
| Linear Regression | 0.2954 | 27.09 | 20.50 |

---

## 🔑 Key Features (Wang V3 Feature Set)

| Feature | Type | Importance (RF) | Description |
|---|---|---|---|
| `is_wide_body` | Engineered | 28.0% | Twin-aisle aircraft flag |
| `origin_freq` | Engineered | 24.8% | Route frequency (familiarity proxy) |
| `hour` | Original | 9.9% | Arrival hour |
| `month` | Original | 8.3% | Month of year |
| `is_peak_hour` | Engineered | 6.5% | Peak period flag (10-12, 15:00) |
| `arrival_rate_60min` | Engineered | 5.3% | Rolling 60-min traffic count |

---

## 📈 Key Findings

- **Peak hours (10:00-12:00, 15:00)** were defined statistically (Mean + 1 SD threshold = 1315 flights/hour).
- Peak period flights averaged **92.5 min** turnaround vs **75.9 min** off-peak (+16.6 min, +22%).
- **Aircraft type (`is_wide_body`)** is the dominant predictor — wide-body aircraft require more time regardless of congestion.
- **Dynamic congestion (`arrival_rate_60min`)** outperforms static peak flags in tree-based models.

---

## 📝 Dataset

- **Source:** Manchester Airport radar + METAR weather data (via NATS ADS-B)
- **Size:** ~14,012 flights (filtered: 15–180 min turnaround)
- **Period:** Full year of operations
- **Target:** `turnaround_time_minutes`
