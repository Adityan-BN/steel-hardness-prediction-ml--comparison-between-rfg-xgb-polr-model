# steel-hardness-prediction-ml--comparison-between-rfg-xgb-polr-model
Benchmarking Polynomial Regression, Random Forest, and XGBoost to predict steel hardness, with 5-fold cross-validation, residual diagnostics, and IQR outlier analysis.
# Steel Hardness Prediction (Regression Benchmark)

Benchmarking **Polynomial Regression**, **Random Forest**, and **XGBoost** regressors for predicting steel hardness, complete with 5-fold cross-validation (`GridSearchCV`), residual diagnostics, and IQR-based outlier analysis.

## Model Comparison

| Model | CV R² | Test R² | MAE | MSE | RMSE | Worst Outlier (Row `1419`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Polynomial Regression** | `0.9650` | `0.9599` | `1.9959` | `8.3862` | `2.8959` | `-16.7411` |
| **Random Forest (216 candidates)** | `0.9775` | `0.9743` | `1.5090` | `5.3668` | `2.3166` | `-18.3823` |
| **XGBoost (324 candidates)** | **`0.9906`** | **`0.9842`** | **`1.0731`** | **`3.3054`** | **`1.8181`** | `-16.7521` |

*(Full precision: Polynomial CV R² = `0.96499`, Test R² = `0.95991`; Random Forest CV R² = `0.97750`, Test R² = `0.97434`; XGBoost CV R² = `0.99063`, Test R² = `0.98420`)*

## Key Findings & Error Analysis

1. **XGBoost is the Clear Winner**
   - Moving from Polynomial Regression → Random Forest → XGBoost cut **MAE by 46%** (from `1.9959` down to **`1.0731`**) and reduced **RMSE from `2.8959` to `1.8181`**, achieving a **5-fold CV R² of `0.9906`**.
   - On the test set, **XGBoost** explains **98.42%** of the variance in steel hardness.

2. **Consistent Residual Tightening**
   - **Polynomial Regression:** Widest scatter around the diagonal and zero-residual line (most residuals between **−5 and +5**, with several extending to **±8 to +16**).
   - **Random Forest Regression:** Tighter clustering along the ideal fit (most residuals within **−4 to +5**).
   - **XGBoost Regression:** Tightest band of all three models—almost all predictions sit within **−2.5 to +2.5** of the actual hardness.

3. **Persistent Outlier Diagnosis (`Row 1419`)**
   - All three distinct model families produced nearly the exact same large error on **Row `1419`**:
     - Polynomial Regression: **`-16.7411`**
     - Random Forest: **`-18.3823`**
     - XGBoost: **`-16.7521`**
   - Visually, this outlier sits at **predicted hardness ≈ 21–23** vs. **actual hardness ≈ 4.5** across all three residual plots. Because linear, bagging, and boosting models all miss it identically, it points to an **intrinsic data anomaly / measurement error / unmodeled process condition** in that specific steel sample rather than model underfitting.
   - Other recurring IQR outliers across multiple models include rows **`944`**, **`1285`**, **`578`**, **`950`**, and **`720`**.

## Visualizations
- **Actual vs. Predicted Hardness** — `Polynomial`, `Random Forest`, and `XGBoost` plots comparing model predictions against true hardness from 0 to 70.
- **Predicted Hardness vs. Residual** — confirms zero-centered, unbiased residuals with progressive tightening from Polynomial → Random Forest → XGBoost and clearly isolates Row `1419`.

*(Tip: Place your 6 `.png` charts inside an `images/` folder and embed them here using `![XGBoost Actual vs Predicted](images/xg_boost_hardness_vs_predicted_hardness.png)`.)*

## How to Run
```bash
pip install pandas scikit-learn xgboost matplotlib
python your_script_name.py
