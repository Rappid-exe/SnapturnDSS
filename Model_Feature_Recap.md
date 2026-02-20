
# 2-Minute Recap: Models & Feature Strategy

---

## 🔹 Part 1: Model Recap

We built and compared three models to predict turnaround time.

1.  **Random Forest (The Champion)**
    *   **Performance:** Best R² (0.52), Lowest Error (MAE ~15 min).
    *   **Why it won:** Turnaround operations are complex and non-linear. A wide-body plane at peak time doesn't just add delay; it multiplies confusion. Random Forest captures these "if-this-then-that" interactions naturally.

2.  **Gradient Boosting (The Runner-Up)**
    *   **Performance:** Almost tied with Random Forest (R² 0.50).
    *   **Behavior:** Very similar to RF but slightly more sensitive to tuning. Confirms that tree-based methods are the right approach for this problem.

3.  **Linear Regression (The Baseline)**
    *   **Performance:** Poor (R² 0.29).
    *   **Key Insight:** The poor performance proves that turnaround time is **not** a simple sum of its parts. You can't just adding X minutes for rain and Y minutes for a big plane; the factors interact in complex ways that a straight line cannot capture.

---

## 🔹 Part 2: Feature Selection Strategy (Slide Notes)

### **Slide 1: The "Must-Have" Features (Included)**
*   **`is_wide_body` (Aircraft Type)**
    *   **Rationale:** Basic physics. Big planes = more passengers = more luggage = longer time.
    *   **Impact:** consistently the #1 predictor across all models.
*   **`origin_freq` (Route Familiarity)**
    *   **Rationale:** "Practice makes perfect." Ground crews turn around familiar flights (e.g., daily shuttle from Dublin) faster than rare charters.
    *   **Impact:** #2 predictor. High frequency = faster turnaround.
*   **`arrival_rate_60min` (Dynamic Congestion)**
    *   **Rationale:** Static "peak hours" don't capture real-time chaos. We needed a rolling count of actual planes landing right now.
    *   **Impact:** Proven more valuable than simple clock time.
*   **`avg_turnaround_last_5` (Operational Flow)**
    *   **Rationale:** If the airport is running slow today, it stays slow. This captures the "weather" of the airport operations.

### **Slide 2: The "Cut" Features (Excluded)**
*   **Raw `airline` / `origin` names**
    *   **Why Excluded:** Too many categories (high cardinality).
    *   **Solution:** Replaced with `origin_freq` to capture the "popularity" signal without the noise.
*   **Raw `turnaround_time` (Future)**
    *   **Why Excluded:** Cheating/Data Leakage. You can't use the answer to predict the answer.
    *   **Solution:** Strictly used only *past* averages.
*   **Cyclical Time (`sin`/`cos` hour)**
    *   **Why Excluded:** Hard to explain to stakeholders ("What does hour_sin = 0.5 mean?").
    *   **Solution:** Kept raw `hour` for clarity and interpretability.

---

## 🔹 Part 3: How Features Relate to Models

*   **Tree Models (RF/GB) vs. Features:** They loved `is_wide_body` and split on it first. They effectively learned separate rules for "Big Planes" vs "Small Planes."
*   **Linear Model vs. Features:** It struggled because it tried to force a single average rule for congestion, failing to see that congestion hurts wide-body planes much more than small ones.
