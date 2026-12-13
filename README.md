# Crop Recommendation Classification (Non-ANN)

Multiclass crop classification across **22 crop varieties** using **classical non-Artificial Neural Network (non-ANN)** machine learning algorithms on soil nutrient and climate features.

## Overview

- **Dataset:** Crop Recommendation Dataset (`2,200` samples, `7` numerical features: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`, and `22` balanced target classes with `100` samples per class; `0` missing values, `0` duplicates).
- **Algorithms Compared (Non-ANN):**
  - Gaussian Naive Bayes
  - Random Forest
  - XGBoost
  - Decision Tree
  - Support Vector Machine (RBF kernel, with `StandardScaler` inside `Pipeline`)
  - Logistic Regression (with `StandardScaler` inside `Pipeline`)
  - K-Nearest Neighbors (with `StandardScaler` inside `Pipeline`)
- **Validation & Leakage Prevention:** Stratified 80/20 hold-out split (`1,760` train / `440` test, `random_state=42`), model comparison and `GridSearchCV` hyperparameter tuning via Stratified 5-Fold Cross-Validation strictly on the training split, and one-time final evaluation on the held-out test set.

---

## Project Structure

```text
ProjectNonANN/
├── data/
│   └── raw/
│       └── Crop_recommendation.csv
├── notebooks/
│   └── crop_recommendation_non_ann.ipynb
├── outputs/
│   ├── figures/                  # 300 dpi visualizations (EDA, CV, CM, Feature Importance, Ablation)
│   ├── models/                   # Tuned best model & label encoder (.joblib)
│   └── tables/                   # CSV & Markdown summary tables
├── src/
│   ├── utils.py                  # Shared constants, split loader, model factory, table exporter
│   ├── 01_eda.py                 # Phase 1: Exploratory Data Analysis & IQR outlier report
│   ├── 02_preprocess_split.py    # Phase 2: Label encoding & stratified 80/20 split
│   ├── 03_compare_models.py      # Phase 3: 7-model Stratified 5-Fold CV comparison
│   ├── 04_tune_best.py           # Phase 4: GridSearchCV tuning of top-2 models
│   ├── 05_evaluate_final.py      # Phase 5: One-time held-out test set evaluation & error analysis
│   └── 06_interpretation.py      # Phase 6: Permutation/impurity importance, ablation, tree rules
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the full pipeline end-to-end
python src/01_eda.py
python src/02_preprocess_split.py
python src/03_compare_models.py
python src/04_tune_best.py
python src/05_evaluate_final.py
python src/06_interpretation.py
```

Or open the pre-executed interactive notebook: [`notebooks/crop_recommendation_non_ann.ipynb`](notebooks/crop_recommendation_non_ann.ipynb).

---

## Key Results

### Stratified 5-Fold Cross-Validation (Training Set, `n=1,760`)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Gaussian Naive Bayes | `0.9949 ± 0.0042` | `0.9951 ± 0.0041` | `0.9949 ± 0.0042` | `0.9949 ± 0.0042` |
| Random Forest | `0.9949 ± 0.0051` | `0.9955 ± 0.0041` | `0.9949 ± 0.0051` | `0.9948 ± 0.0052` |
| XGBoost | `0.9909 ± 0.0065` | `0.9917 ± 0.0058` | `0.9909 ± 0.0065` | `0.9909 ± 0.0065` |
| Decision Tree | `0.9835 ± 0.0086` | `0.9848 ± 0.0082` | `0.9835 ± 0.0086` | `0.9834 ± 0.0087` |
| SVM (RBF) | `0.9824 ± 0.0086` | `0.9848 ± 0.0076` | `0.9824 ± 0.0086` | `0.9824 ± 0.0085` |
| Logistic Regression | `0.9688 ± 0.0090` | `0.9701 ± 0.0085` | `0.9688 ± 0.0090` | `0.9686 ± 0.0090` |
| K-Nearest Neighbors | `0.9670 ± 0.0100` | `0.9713 ± 0.0082` | `0.9670 ± 0.0100` | `0.9669 ± 0.0101` |

### Tuned Model & Final Held-Out Test Evaluation (`n=440`)

- **Best Model:** Tuned **Random Forest** (`criterion="entropy"`, `n_estimators=100`, `max_features="sqrt"`, `min_samples_split=5`, `min_samples_leaf=2`)
- **CV Accuracy (Before → After Tuning):** `0.9949 ± 0.0051` → **`0.9966 ± 0.0042`**
- **Test Set Accuracy:** **`99.55%`** (`438 / 440` correct, `2` misclassifications: `rice → jute` and `blackgram → maize`)
- **Test Macro Precision / Recall / F1:** `0.9957` / `0.9955` / `0.9955`

### Feature Importance & Ablation Insights

- **Top Features (Permutation Importance):** `humidity` (`0.3023`), `N` (`0.2412`), `K` (`0.1986`), `rainfall` (`0.1756`), `P` (`0.1343`).
- **Single-Feature Ablation:** Removing `rainfall` caused the largest single-feature drop (`-2.50` percentage points, test accuracy `97.05%`).
- **Group Ablation:** Removing soil nutrients (`N, P, K`) yielded `97.27%` test accuracy (`-2.27%` pts), whereas removing climate & pH (`temperature, humidity, ph, rainfall`) dropped test accuracy to `62.27%` (`-37.27%` pts).

![Model Comparison CV](outputs/figures/fig_4_6_model_comparison_cv.png)
![Normalized Confusion Matrix](outputs/figures/fig_4_9_confusion_matrix_normalized.png)
![Feature Importance](outputs/figures/fig_4_10_feature_importance.png)
