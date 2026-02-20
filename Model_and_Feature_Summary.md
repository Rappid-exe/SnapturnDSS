# SnapTurn V2 - Model and Feature Selection Summary

## 1. Project Recap: Model Performance

We developed and compared three predictive models to estimate aircraft turnaround times at Manchester Airport.

| Model | R² Score | RMSE (min) | MAE (min) | Key Characteristic |
| :--- | :--- | :--- | :--- | :--- |
| **Random Forest (Wang V3 Enhanced)** | **0.5210** | **22.34** | **15.70** | **Best Performer.** Captures complex non-linear interactions impacting turnaround operations. |
| **Gradient Boosting** | 0.4999 | 22.82 | 16.15 | Very similar performance to RF. Slightly more sensitive to hyperparameter tuning. |
| **Linear Regression** | 0.2954 | 27.09 | 20.50 | Baseline. Poor performance indicates turnaround times are driven by non-linear factors (e.g., congestion thresholds). |

---

## 2. Feature Selection & Rationale

### **A. Core Candidate Features (Selected)**

These features formed the backbone of our predictive models.

| Feature | Rationale for Selection | Relationship to Prediction |
| :--- | :--- | :--- |
| **`is_wide_body`** | **Operational Physics.** Wide-body aircraft (e.g., A330, B777) physically require more time for disembarking, cleaning, catering, and loading. | **Top Predictor.** Consistently the #1 feature (28-40% importance). Acts as a primary baseline for duration. |
| **`origin_freq`** | **Operational Familiarity.** Proxies for how "routine" a flight is. Frequent origins likely have standardized, efficient ground procedures. | **High Importance.** #2 Predictor. Ground crews handle familiar routes faster. |
| **`hour` / `month`** | **Temporal Context.** Captures time-of-day dynamics (shift changes, fatigue) and seasonality (summer busy season vs. winter). | Moderate importance. Helps model capture cyclical operational variations. |
| **`arrival_rate_60min`** | **Dynamic Congestion.** Measures actual traffic density (rolling count) rather than static schedules. | Essential for capturing delays caused by resource contention (gate/tug availability) during busy periods. |
| **`is_peak_hour`** | **Static Congestion.** Binary flag for conventionally busy times (07-09, 17-20 / 10-12, 15). | Lower importance than dynamic metrics in tree models, but critical for Linear Regression. Shows congestion is nuanced. |
| **`stand_encoded`** | **Spatial Context.** Target encoding of parking stands. | Captures stand-specific constraints (e.g., remote stands vs. airbridges) that affect servicing speed. |
| **`avg_turnaround_last_5`** | **Operational Flow.** Rolling average of the last 5 turnarounds. | **Trend Capture.** Captures real-time airport efficiency state (e.g., "airport is running slow today"). |

### **B. Excluded / Transformed Features**

| Feature | Rationale for Exclusion/Transformation |
| :--- | :--- |
| **Raw `origin` / `dest` / `airline`** | **High Cardinality.** Too many unique categories. | **Action:** Replaced with `origin_freq` (frequency encoding) to capture "popularity" without exploding dimensionality. |
| **Raw `turnaround_time` (Future)** | **Data Leakage.** Using future data to predict the present is invalid. | **Action:** Strictly excluded. Only *past* rolling averages (last 5) were used. |
| **`stand_id` (Raw)** | **High Cardinality.** | **Action:** Replaced with `stand_encoded` (Target Encoding) to capture the *effect* of the stand on duration. |
| **Cyclical Time (`sin`/`cos`)** | **Interpretability.** While mathematically elegant, it made explaining "feature importance" harder for stakeholders. | **Action:** Reverted to raw `hour` for clear operational interpretability. |

---

## 3. How Features Relate to Models

1.  **Non-Linearity is Key:**
    *   The massive gap between Linear Regression (R² 0.29) and Random Forest (R² 0.52) proves that features do not have simple additive effects.
    *   *Example:* `is_peak_hour` + `is_wide_body` doesn't just add two delays; it *multiplies* them (a massive plane during massive congestion causes exponential chaos). Tree models capture this naturally.

2.  **Dominance of Aircraft Type:**
    *   `is_wide_body` is the dominant splitter in our decision trees. The models effectively split the world into "Big Plane" vs. "Small Plane" logic first, then apply congestion/time modifiers.

3.  **Congestion is Continuous:**
    *   Our models preferred `arrival_rate_60min` (continuous) over `is_peak_hour` (binary). This tells us that "peakness" is a sliding scale, not an on/off switch.
