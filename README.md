# K-NN and Regression Models Analysis

Machine Learning project implementing K-Nearest Neighbors classification and Linear/Ridge/Lasso regression models, with comprehensive evaluation and analysis.

## 📋 Project Overview

This project contains a Jupyter notebook that demonstrates two main machine learning tasks:

### 1. K-NN Classification (Gamma-Ray Astronomy)
- **Dataset**: `magic04.data` - MAGIC Gamma Telescope dataset
- **Task**: Binary classification of gamma rays (`g`) vs hadrons (`h`)
- **Features**: 10 attributes (fLength, fWidth, fSize, fConc, fConc1, fAsym, fM3Long, fM3Trans, fAlpha, fDist)
- **Preprocessing**: Class balancing (downsampling), 70/15/15 train/validation/test split, StandardScaler
- **Best Model**: K-NN with k=9
- **Test Performance**: Accuracy=76.0%, Precision=72.8%, Recall=83.6%, F1=77.8%

### 2. Regression Models (California Housing)
- **Dataset**: California Housing dataset (kc_house_data.csv)
- **Task**: Predict Median House Value
- **Models**: Linear Regression, Ridge Regression (α=1.0), Lasso Regression (α=0.1)
- **Preprocessing**: 70/15/15 train/validation/test split, StandardScaler
- **Best Model**: Ridge Regression (lowest MSE)
- **Test Performance**: MSE ~4.4B, MAE ~$48,782

## 📁 Files in This Project

```
├── K-NN and Regression models..ipynb    # Main Jupyter notebook
├── Technical_Report_K-Nearest_Neighbors_and_Regression_Models_Analysis.pdf  # Detailed analysis report
├── magic04.data                          # Gamma-ray astronomy dataset
└── README.md                             # This file
```

## 🛠 Requirements

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

## 🚀 Quick Start

### Run the Notebook
```bash
jupyter notebook "K-NN and Regression models..ipynb"
```

### Run the Classification (K-NN)
```python
# The notebook performs:
# 1. Load and balance magic04.data
# 2. Split 70/15/15 with StandardScaler
# 3. Test k=[1,3,5,7,9,11] on validation set
# 4. Best k=9 → evaluate on test set
# 5. Classification report + confusion matrix
```

### Run the Regression
```python
# The notebook performs:
# 1. Load California Housing dataset
# 2. Split 70/15/15 with StandardScaler
# 2. Train Linear, Ridge, Lasso
# 3. Compare MSE and MAE
# 4. Visualize actual vs predicted
```

## 📊 Key Results

### K-NN Classification (k=9)
| Metric | Value |
|--------|-------|
| Accuracy | 0.7603 |
| Precision | 0.7282 |
| Recall | 0.8356 |
| F1-Score | 0.7782 |

**Confusion Matrix:**
| | Predicted g | Predicted h |
|---|---|---|
| **Actual g** | 1024 (TP) | 210 (FN) |
| **Actual h** | 381 (FP) | 745 (TN) |

### Regression Comparison
| Model | MSE | MAE |
|-------|-----|-----|
| Linear Regression | 4,400,953,150.61 | 48,782.03 |
| **Ridge (α=1.0)** | **4,400,540,039.60** | 48,784.33 |
| Lasso (α=0.1) | 4,400,721,834.35 | 48,781.71 |

> **Note**: Lasso produced a ConvergenceWarning - may benefit from increased `max_iter`.

## 📈 Visualizations Included

- **K vs Accuracy plot** - Validation accuracy for k=1,3,5,7,9,11
- **Confusion Matrix** - Heatmap for K-NN classification
- **MSE Comparison Bar Chart** - Linear vs Ridge vs Lasso
- **MAE Comparison Bar Chart** - Linear vs Ridge vs Lasso
- **Actual vs Predicted Scatter Plot** - Ridge regression predictions

## 🔧 Technical Details

### Data Preprocessing
- **Classification**: Balanced classes by downsampling majority class (g → match h count)
- **Encoding**: `g` → 1, `h` → 0
- **Split**: 70% train, 15% validation, 15% test (stratified)
- **Scaling**: StandardScaler (fit on train, transform all)

### K-NN Hyperparameter Tuning
- Tested k values: 1, 3, 5, 7, 9, 11
- Validation accuracy used for selection
- Best k = 9 (accuracy = 0.7672)

### Regression Models
- **Linear Regression**: OLS, no regularization
- **Ridge**: L2 penalty (α=1.0) - handles multicollinearity
- **Lasso**: L1 penalty (α=0.1) - feature selection capability

## 📄 Technical Report

The [PDF report](Technical_Report_K-Nearest_Neighbors_and_Regression_Models_Analysis.pdf) provides:
- Detailed methodology explanation
- Complete results with tables and figures
- Discussion of findings
- Recommendations for improvement:
  - More granular hyperparameter search (GridSearchCV)
  - Feature importance analysis
  - Alternative models (SVM, Random Forest, XGBoost)
  - Lasso convergence fix (increase max_iter)
  - Feature engineering for regression
  - Residual analysis
  - Non-linear regression models

## 🎯 Dataset Information

### magic04.data (Classification)
- **Source**: UCI ML Repository / MAGIC Gamma Telescope
- **Samples**: 19,020 (after balancing: ~2,007 per class for train/val/test)
- **Features**: 10 numeric attributes from Monte Carlo simulations
- **Classes**: `g` (gamma, signal), `h` (hadron, background)

### California Housing / kc_house_data.csv (Regression)
- **Target**: Median_House_Value
- **Features**: 14 attributes (income, age, rooms, bedrooms, population, households, location coordinates, distances to cities)
- **No missing values**



