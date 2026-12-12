# ⚙️ Machine Failure Early Warning

An end-to-end machine learning project that predicts whether a machine is at risk of failure from its sensor readings, with a Streamlit app that explains every prediction using SHAP.

> Research prototype trained on a synthetic dataset. Decision support only, not a safety system.

**Demo videos:**
- [Demo 1](https://drive.google.com/file/d/1-_T-t_a1NWHf5XEf43LG0xKVN5gpsWBE/view?usp=drive_link)
- [Demo 2](https://drive.google.com/file/d/1nB-lGgT1ORWEyk3aTRD2rtquNe4Kpm_x/view?usp=drive_link)
---

## 1. Problem

Unplanned machine downtime is expensive. Maintenance teams want an early warning so they can inspect a machine **before** it fails, without inspecting every machine all the time.

- **Task:** binary classification (`Machine failure` = 0 / 1)
- **Intended users:** maintenance engineers and plant supervisors
- **Success criteria:** on the failure class, recall >= 0.75, F1 >= 0.80 and ROC-AUC >= 0.95 (cross-validation, then the untouched test set). Accuracy is not used because failures are rare.

## 2. Dataset

- **Name:** AI4I 2020 Predictive Maintenance Dataset
- **Source:** UCI Machine Learning Repository
- **Size:** 10,000 records, 14 columns, no missing values, no duplicates
- **Nature:** synthetic data that mimics real industrial machines (so results on real machines are not guaranteed)
 - **License:** CC BY 4.0 (https://doi.org/10.24432/C5HS5C)
- **Collection method:** generated synthetically by the dataset author with physical rules (random-walk temperatures, speed derived from a fixed power, normally distributed torque, tool-wear and failure rules); no real machines were measured
 
- **Class balance:** 96.6% normal vs 3.4% failures (339 failures), so the problem is highly imbalanced

**Inputs used:** product `Type` (L/M/H), air temperature, process temperature, rotational speed, torque, tool wear.

**Removed to avoid leakage / noise:**
- `UDI`, `Product ID`: identifiers
- `TWF`, `HDF`, `PWF`, `OSF`, `RNF`: failure-mode columns that almost exactly reconstruct the target (99.73% match), so using them would be target leakage

## 3. Workflow and key findings

### Data cleaning
- No missing values or duplicates; no negative or physically invalid values; process temperature is always above air temperature.
- Outliers (IQR): rotational speed 4.18%, torque 0.69%. They were **kept** because they are real operating conditions, and they are informative (89.9% of torque outliers are failures vs 2.8% for normal torque).

### EDA findings
1. **Torque and tool wear separate failures best.** Mean torque is 50.2 Nm for failures vs 39.6 for normal; mean tool wear is 143.8 vs 106.7 min.
2. **Tool wear above ~200 min is a clear risk zone.** Failure rate jumps from about 2.2% to 15.5%.
3. **Product type matters.** Failure rate is 3.9% for L, 2.8% for M and 2.1% for H.
4. **Rotational speed is heavily skewed** (skew 1.99, kurtosis 7.39) with high-speed outliers.
5. **Multicollinearity is acceptable.** VIF is about 4.3 for the temperature and speed/torque pairs, and 1.0 for tool wear.

 An automated EDA report generated with ydata-profiling is available in `eda_report.html` (download it and open in a browser).

### Feature engineering
Two features were created and justified by physics: `temp_diff` (process minus air temperature) and `power` (torque × rotational speed × 2π/60).
Comparison with and without them (5-fold CV):

| Model | Features | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| LogReg | without | 0.804 | 0.137 | 0.235 | 0.897 |
| LogReg | with new | 0.823 | 0.165 | 0.274 | 0.920 |
| Random Forest | without | 0.377 | 0.897 | 0.530 | 0.962 |
| Random Forest | with new | 0.672 | 0.972 | 0.793 | 0.967 |

The new features clearly helped, especially for Random Forest (F1 0.530 → 0.793).

### Preprocessing
- Stratified 80/20 train/test split (8,000 / 2,000), same failure rate in both (about 3.4%).
- Scaling and one-hot encoding are fitted on training data only, inside a single `sklearn` pipeline.
- Imbalance handled with class weights (no resampling), so validation data stays untouched.

### Models (three different algorithm families)
| Model | Default F1 | Tuned F1 | Tuned recall | Tuned precision | Tuned ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.274 | 0.275 | 0.823 | 0.165 | 0.918 |
| **Random Forest** | 0.793 | **0.828** | 0.768 | 0.904 | 0.979 |
| XGBoost | 0.780 | 0.784 | 0.790 | 0.782 | 0.975 |
**Runtime and complexity**

| Model | Default 5-fold CV time (s) | Tuned configuration | Complexity |
|---|---|---|---|
| Logistic Regression | 0.26 | C = 2.48 | 10 coefficients + intercept |
| Random Forest | 3.59 | 314 trees, max_depth = None, min_samples_leaf = 3, max_features = 0.5 | hundreds of unlimited-depth trees |
| XGBoost | 0.64 | 171 trees, max_depth = 4, learning_rate = 0.254 | 171 shallow boosted trees |

Random Forest is the slowest and most complex, but its tuned F1 (0.828) is clearly higher than Logistic Regression (0.275) and XGBoost (0.784), and the extra cost is only a few seconds.

Tuning used `RandomizedSearchCV` on training data only, with stratified 5-fold CV. Final CV comparison used a different CV seed.

**Selected model: Random Forest.** It has the best tuned F1 and ROC-AUC. The alert threshold (0.503) was chosen from out-of-fold predictions on the training data.

### Final test results (touched once)
| Metric | Value |
|---|---|
| ROC-AUC | 0.965 |
| Failure class precision | 0.933 |
| Failure class recall | 0.824 |
| Failure class F1 | 0.875 |
| Accuracy | 0.992 |

### Error analysis and reliability
- Out-of-fold analysis: 208 failures caught, 63 missed, 22 false alarms. **Missed failures tend to have very high tool wear (about 200 min on average)** with otherwise ordinary readings, so the model is weaker when wear is the only warning sign.
- The model output is a **risk score, not a calibrated probability** (Brier score 0.011 on out-of-fold data; class weights shift the scores). The app labels it accordingly.

### Explainability (SHAP)
- **Global:** SHAP bar and beeswarm plots show which features drive predictions overall: `power`, rotational speed and tool wear are the top three (mean |SHAP| about 0.11 each), followed by torque and `temp_diff`. Both engineered features rank in the top five. Air/process temperature and product type matter little.-
- **Local:** waterfall plots for a caught failure, a missed failure and a normal case. In the missed failure every feature pushes toward "normal". The app shows a waterfall for every prediction.
- **Limitations:** SHAP explains the model's behaviour, not the physical cause of a failure. The data is synthetic, so explanations may not match real machines.

## 4. The app

Built with Streamlit. It:
- loads the full fitted pipeline (preprocessing + model) from `model_bundle.joblib`
- validates inputs: missing fields, allowed ranges, unknown product type, and process temperature must be higher than air temperature
- warns when a value is outside the training range
- shows the risk score, the alert threshold, a High risk / Below threshold message, and a SHAP waterfall with the main factors pushing risk up
- catches errors and shows a friendly message instead of crashing

## 5. How to run locally

Requires Python 3.10+.

```bash
# 1. (optional) create a virtual environment
python -m venv mlenv
mlenv\Scripts\activate          # Windows
# source mlenv/bin/activate     # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. run the app
python -m streamlit run app.py
```

Then open http://localhost:8501.

**Example inputs to try**

| Case | Air [K] | Process [K] | RPM | Torque [Nm] | Wear [min] | Type |
|---|---|---|---|---|---|---|
| Normal | 298 | 308.5 | 1550 | 42 | 50 | M |
| High wear | 300 | 310 | 1500 | 45 | 230 | L |
| High torque | 300 | 310 | 1450 | 70 | 50 | L |

## 6. Repository structure

```
├── app.py                 # Streamlit application
├── features.py            # feature engineering used by the saved pipeline
├── model_bundle.joblib    # fitted pipeline + threshold + metadata
├── requirements.txt       # dependencies (scikit-learn pinned to the training version)
├── MLPROJECT.ipynb        # full workflow: EDA, cleaning, modelling, evaluation, SHAP
├── ai4i+2020+predictive+maintenance+dataset.zip   # raw data (UCI)
└── eda_report.html        # automated EDA report (download and open in a browser)
```
## 7. Limitations

- Trained on synthetic data; real-world performance is not guaranteed.
- Only 339 failure examples, so the failure class estimates are noisy.
- Scores are not calibrated probabilities.
- The model can miss failures that are driven mainly by high tool wear.

## 8. Credits

Dataset: S. Matzka, *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository.
