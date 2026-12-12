# Iris Flower Classification using Machine Learning

A production-style, reproducible Machine Learning project for classifying Iris flower species from sepal and petal measurements, built for **Task 1 of the CodeAlpha Data Science Internship**.

---

## Internship Information

- **Program:** CodeAlpha Data Science Internship
- **Task:** Task 1 — Iris Flower Classification
- **Repository:** [AbishekTech06/CodeAlpha_IrisFlowerClassification](https://github.com/AbishekTech06/CodeAlpha_IrisFlowerClassification)
- **License:** MIT

---

## Project Overview

This repository implements an end-to-end supervised classification pipeline on the classic Fisher/UCI Iris dataset (`150` specimens across `3` species). Rather than stopping at a minimal notebook script, the codebase separates data validation and preprocessing, exploratory data analysis (EDA), cross-validated multi-model benchmarking, artifact persistence, reusable inference with strict input validation, and automated testing with `pytest`.

---

## Problem Statement

Given four continuous morphological measurements of an Iris flower—**Sepal Length**, **Sepal Width**, **Petal Length**, and **Petal Width** (all in centimeters)—predict whether the specimen belongs to:
1. **Iris Setosa**
2. **Iris Versicolor**
3. **Iris Virginica**

Key engineering goals:
- Prevent data leakage by keeping `StandardScaler` encapsulated inside Scikit-learn `Pipeline` objects.
- Select the winning classifier objectively via **5-fold stratified cross-validation** on the training partition (`80%` / `120` samples) before evaluating on the held-out test partition (`20%` / `30` samples).
- Export machine-readable metrics (`.json`, `.csv`), publication-ready visualizations (`.png`), and a reusable CLI/Python prediction module.

---

## Dataset Description

- **Local Dataset Path:** [`dataset/Iris.csv`](dataset/Iris.csv)
- **Total Samples:** `150` (`50` per species — perfectly balanced)
- **Identifier Column:** `Id` (`int64`, excluded prior to feature engineering/modeling)
- **Target Column:** `Species` (`Iris Setosa`, `Iris Versicolor`, `Iris Virginica`)
- **Missing Values:** `0` across all columns
- **Duplicate Measurements:** `1` duplicate measurement row across the 4 features + target (retained so all 150 biological records remain represented; `0` duplicates when including `Id`)

| Feature Column | Description | Unit | Mean | Std | Min | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SepalLengthCm` | Length of the sepal | cm | 5.8433 | 0.8281 | 4.3 | 7.9 |
| `SepalWidthCm` | Width of the sepal | cm | 3.0573 | 0.4359 | 2.0 | 4.4 |
| `PetalLengthCm` | Length of the petal | cm | 3.7580 | 1.7653 | 1.0 | 6.9 |
| `PetalWidthCm` | Width of the petal | cm | 1.1993 | 0.7622 | 0.1 | 2.5 |

---

## Technologies Used

- **Language:** Python 3.11
- **Data Processing:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Interactive Analysis:** `jupyter` / `nbformat` / `nbconvert` / `ipykernel`
- **Testing:** `pytest`

---

## Project Architecture

```text
CodeAlpha_IrisFlowerClassification/
│
├── dataset/
│   └── Iris.csv                              # Local 150-sample Iris dataset
│
├── notebooks/
│   └── Iris_Classification.ipynb             # Executed end-to-end walkthrough notebook
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py                 # Loading, schema/quality validation, 80/20 stratified split, Pipeline builder
│   ├── eda.py                                # Statistical summaries & 7 EDA charts saved to results/
│   ├── train_model.py                        # 5-model stratified CV comparison, selection, evaluation & persistence
│   └── predict.py                            # Reusable IrisPredictor class & validated CLI inference
│
├── models/
│   ├── best_iris_model.joblib                # Serialized winning Scikit-learn Pipeline
│   └── model_metadata.json                   # Winning model metadata & evaluation summary
│
├── results/
│   ├── eda_summary.json                      # Dataset overview, stats, missingness, correlations
│   ├── statistical_summary.csv               # Overall descriptive statistics table
│   ├── model_comparison.csv                  # CV & test metrics across all 5 models
│   ├── best_model_classification_report.csv  # Per-class precision/recall/F1 for best model
│   ├── evaluation_results.json               # Full machine-readable CV + test evaluation payload
│   └── *.png                                 # 10 EDA & model evaluation plots
│
├── tests/
│   ├── __init__.py
│   └── test_iris_pipeline.py                 # Unit & end-to-end integration tests
│
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## EDA Findings

All EDA statistics and charts are computed by [`src/eda.py`](src/eda.py) and saved to [`results/`](results/):

1. **Balanced Classes & Clean Data:** Each species has exactly `50` samples (`33.3%` each) with `0` missing values.
2. **Strong Petal Correlations:** `PetalLengthCm` and `PetalWidthCm` exhibit a very strong positive Pearson correlation (`r = 0.9629`). `SepalLengthCm` also correlates strongly with `PetalLengthCm` (`r = 0.8718`) and `PetalWidthCm` (`r = 0.8179`), whereas `SepalWidthCm` shows a slight negative correlation with `PetalLengthCm` (`r = -0.4284`).
3. **Linearly Separable Iris Setosa:** *Iris Setosa* has substantially smaller petals (mean petal length `1.462 cm`, mean petal width `0.246 cm`) and wider sepals (mean `3.428 cm`), separating cleanly from the other two species.
4. **Versicolor vs. Virginica Overlap Boundary:** *Iris Versicolor* (mean petal length `4.260 cm`, width `1.326 cm`) and *Iris Virginica* (mean petal length `5.552 cm`, width `2.026 cm`) show slight overlap near their boundary, making petal dimensions the strongest discriminators.

---

## Machine Learning Algorithms & Pipeline

Every candidate model is wrapped in an identical leak-free `Pipeline`:

```python
Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", estimator),
])
```

Models benchmarked with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the `120`-sample training split:
1. **Logistic Regression** (`max_iter=1000`, `random_state=42`)
2. **K-Nearest Neighbors** (`n_neighbors=5`)
3. **Decision Tree** (`random_state=42`)
4. **Random Forest** (`n_estimators=100`, `random_state=42`)
5. **Support Vector Machine** (`CalibratedClassifierCV(SVC(kernel="rbf", random_state=42), cv=3, ensemble=False)`)

**Selection Rule:** The best model is chosen solely from 5-fold stratified CV performance (highest CV Macro F1-score, tie-broken by CV Accuracy and lowest CV standard deviation) without inspecting the test set.

---

## Model Comparison & Actual Performance Metrics

### 5-Fold Cross-Validation & Held-Out Test Results (`random_state=42`, `80/20` stratified split)

| Model | CV Accuracy (Mean ± Std) | CV Macro F1 | Test Accuracy | Test Precision (Macro) | Test Recall (Macro) | Test F1 (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine** *(Selected)* | **0.9667 ± 0.0186** | **0.9665** | **0.9667** | **0.9697** | **0.9667** | **0.9666** |
| Logistic Regression | 0.9583 ± 0.0295 | 0.9580 | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| K-Nearest Neighbors | 0.9583 ± 0.0295 | 0.9580 | 0.9333 | 0.9444 | 0.9333 | 0.9327 |
| Decision Tree | 0.9500 ± 0.0186 | 0.9496 | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| Random Forest | 0.9500 ± 0.0349 | 0.9494 | 0.9000 | 0.9024 | 0.9000 | 0.8997 |

### Best Model Classification Report — Support Vector Machine (Test Set, `n = 30`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Iris Setosa** | 1.0000 | 1.0000 | 1.0000 | 10 |
| **Iris Versicolor** | 1.0000 | 0.9000 | 0.9474 | 10 |
| **Iris Virginica** | 0.9091 | 1.0000 | 0.9524 | 10 |
| **Accuracy** | | | **0.9667** | **30** |
| **Macro Avg** | **0.9697** | **0.9667** | **0.9666** | **30** |
| **Weighted Avg** | **0.9697** | **0.9667** | **0.9666** | **30** |

On the held-out 30-sample test set, the selected **Support Vector Machine** pipeline achieved **96.67% accuracy** (`29/30` correct classifications, with `1` *Iris Versicolor* sample predicted as *Iris Virginica*).

---

## Installation Instructions

```bash
# 1. Clone the repository
git clone https://github.com/AbishekTech06/CodeAlpha_IrisFlowerClassification.git
cd CodeAlpha_IrisFlowerClassification

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Execution Instructions

```bash
# Validate dataset & check stratified 80/20 split
python -m src.data_preprocessing

# Generate EDA statistical summaries and visualizations in results/
python -m src.eda

# Train all 5 models, run 5-fold CV, select best model, and export evaluation metrics/plots
python -m src.train_model

# Run automated test suite
pytest -v

# Execute the Jupyter Notebook cleanly (optional)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/Iris_Classification.ipynb
```

---

## Prediction Examples

### Interactive Mode
```bash
python -m src.predict --interactive
```

### Command-Line Inference Examples

**Example 1 — Iris Setosa:**
```bash
python -m src.predict --sepal-length 5.1 --sepal-width 3.5 --petal-length 1.4 --petal-width 0.2 --json
```
```json
{
  "predicted_species": "Iris Setosa",
  "confidence": 0.9756,
  "class_probabilities": {
    "Iris Setosa": 0.9756,
    "Iris Versicolor": 0.0237,
    "Iris Virginica": 0.0007
  },
  "input_features": {
    "SepalLengthCm": 5.1,
    "SepalWidthCm": 3.5,
    "PetalLengthCm": 1.4,
    "PetalWidthCm": 0.2
  },
  "model_name": "Support Vector Machine",
  "warnings": []
}
```

**Example 2 — Iris Versicolor:**
```bash
python -m src.predict --sepal-length 6.0 --sepal-width 2.7 --petal-length 4.2 --petal-width 1.3 --json
```
```json
{
  "predicted_species": "Iris Versicolor",
  "confidence": 0.9333,
  "class_probabilities": {
    "Iris Setosa": 0.0116,
    "Iris Versicolor": 0.9333,
    "Iris Virginica": 0.0551
  },
  "input_features": {
    "SepalLengthCm": 6.0,
    "SepalWidthCm": 2.7,
    "PetalLengthCm": 4.2,
    "PetalWidthCm": 1.3
  },
  "model_name": "Support Vector Machine",
  "warnings": []
}
```

**Example 3 — Iris Virginica:**
```bash
python -m src.predict --sepal-length 6.9 --sepal-width 3.1 --petal-length 5.4 --petal-width 2.1 --json
```
```json
{
  "predicted_species": "Iris Virginica",
  "confidence": 0.959,
  "class_probabilities": {
    "Iris Setosa": 0.0121,
    "Iris Versicolor": 0.0289,
    "Iris Virginica": 0.959
  },
  "input_features": {
    "SepalLengthCm": 6.9,
    "SepalWidthCm": 3.1,
    "PetalLengthCm": 5.4,
    "PetalWidthCm": 2.1
  },
  "model_name": "Support Vector Machine",
  "warnings": []
}
```

---

## Visualizations

### Exploratory Data Analysis
| Species Distribution | Feature Correlation Heatmap |
| :---: | :---: |
| ![Species Distribution](results/species_distribution.png) | ![Correlation Heatmap](results/correlation_heatmap.png) |

| Sepal & Petal Comparison | Feature Distributions |
| :---: | :---: |
| ![Sepal and Petal Comparison](results/sepal_petal_comparison.png) | ![Feature Distributions](results/feature_distributions.png) |

| Feature Boxplots | Feature Pairplot |
| :---: | :---: |
| ![Feature Boxplots](results/feature_boxplots.png) | ![Pairplot](results/pairplot.png) |

### Model Evaluation
| Model Comparison (CV vs. Test) | Confusion Matrix (Best Model — SVM) |
| :---: | :---: |
| ![Model Comparison](results/model_comparison.png) | ![Best Model Confusion Matrix](results/confusion_matrix_best_model.png) |

![All Models Confusion Matrices](results/confusion_matrices_all_models.png)

---

## Learning Outcomes

- Designing a modular, reproducible Data Science codebase with clean separation between validation/preprocessing, EDA, training, evaluation, and inference.
- Preventing feature-scaling data leakage across cross-validation folds and test splits using Scikit-learn `Pipeline`.
- Applying stratified K-fold cross-validation for unbiased model comparison and selection rather than cherry-picking on test accuracy.
- Implementing defensive input validation, structured machine-readable reporting (`.json`/`.csv`), and automated `pytest` verification for ML pipelines.
