# 📱 Telecom Customer Churn Prediction & Retention Engine

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-orange.svg)
![CatBoost](https://img.shields.io/badge/CatBoost-GPU%20Accelerated-yellow.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-green.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-Fast%20Training-blueviolet.svg)
![Deployment](https://img.shields.io/badge/Status-Production%20Ready-brightgreen.svg)

## 📌 Project Overview

Customer churn is one of the biggest challenges in the telecom industry. This end-to-end Machine Learning project aims to predict which customers are at high risk of leaving the network, allowing the business to take proactive retention measures.

🔗 **[Download Project Assets, Data & Power BI Dashboard Here](https://alexuuni-my.sharepoint.com/:u:/g/personal/cds_mennaelsayed24613_alexu_edu_eg/IQDKdAbHkMZzRJqyub1OkYUwAeA9AsBRPDOHdZKx0y5xgW4?e=6w1v57)**

Beyond simply building a predictive model, this project focuses on **Business ROI (Return on Investment)** by optimizing decision thresholds to maximize **Recall and F1-Score**, ensuring the retention budget is spent efficiently.

**🎯 Final Model Performance:**
- **AUC-ROC:** 0.6970 (40% better than random guessing)
- **Optimal Threshold:** 0.40 (83% recall, 59% precision, F1: 68.7%)
- **Customers Caught:** 8,227 out of 9,912 churners (83% of actual churners)
- **Business Impact:** Contact 14,036 customers to prevent 8,227 from churning
- **Model Type:** Stacking Ensemble (CatBoost + LightGBM + XGBoost)

---

## 📊 Dataset Structure

### Original Data
- **Client Table:** 100,000 records × 51 features
  - Customer demographics
  - Account information
  - Service details
  
- **Recode (History) Table:** 100,000 records × 49 features
  - Historical aggregated metrics
  - Usage statistics
  - Payment information
  
- **Target Variable:** Churn (Binary: 0/1)
  - Balanced dataset (50.4% churn, 49.6% no-churn)

### Merged Dataset
- **Total Records:** 100,000 customers
- **Total Features:** 100 features
- **Data Quality:** No duplicates, balanced classes

---

## 🔧 Data Preprocessing & Challenges

### Challenge 1: Data Type Issues
**Problem:** Categorical columns stored as pandas 'category' dtype caused CatBoost errors

**Solution:**
```python
# Convert categorical columns to string
categorical_features = ['crclscod', 'area', 'marital', 'ethnic', ...]
for col in categorical_features:
    if X[col].dtype.name == 'category':
        X[col] = X[col].astype(str)
```

### Challenge 2: Non-Numeric Values in Numeric Columns
**Problem:** Numeric columns contained string characters ('N', 'U') that couldn't convert to float

**Solution:**
```python
# Clean numeric columns
numeric_cols = [col for col in X.columns if col not in categorical_features]
for col in numeric_cols:
    X[col] = X[col].astype(str).str.replace('[^0-9.-]', '', regex=True)
    X[col] = pd.to_numeric(X[col], errors='coerce')
    X[col].fillna(X[col].median(), inplace=True)
```

### Challenge 3: Aggregated Data Limitation
**Problem:** Only 1 record per customer in history table = no temporal patterns

**Finding:** Cannot create time-series features (trends, recency, rolling averages) from aggregate data

**Implication:** Maximum model performance ceiling at ~0.70 AUC

---

## 🛠️ Methodology & Techniques Used

### 1. **Data Preprocessing & Cleaning**
* **Handling Missing Values:** Applied robust imputation strategies (median for numerical features, mode for categorical).
* **Data Type Optimization:** Converted string representations ('Y'/'N', 'U'/'T') to numerical formats and proper encoding.
* **Categorical Feature Management:** 18 categorical features properly encoded for tree-based models.
* **Data Quality Assurance:** 
  - ✓ No duplicate records
  - ✓ Balanced dataset (50.4% churn, 49.6% no-churn)
  - ✓ 100,000 valid customer records
  - ✓ 100 features after preprocessing

### 2. **Feature Engineering & Selection**
* **Business-Logic Ratios:** Created domain-specific features:
  - `mou_per_month` (Minutes of Usage per customer tenure)
  - `revenue_per_month` (Spending intensity)
  - `device_tenure_ratio` (Equipment age vs customer tenure)
  - `mou_vs_revenue_ratio` (Usage-to-revenue correlation)

* **Polynomial Features:** Generated non-linear interactions using degree-2 polynomials.

* **Feature Importance Filtering:** Used CatBoost feature importance to reduce from 100 to 35 optimal features, improving training speed and model generalization.

* **Zero Data Leakage:** Strict train-test separation; polynomial transformations fitted only on training set.

### 3. **Advanced Machine Learning Architecture**

#### **Stacking Ensemble (3 Base Models + Meta-Learner)**

**Base Models:**
- **CatBoost:** Optimized for categorical features with GPU acceleration (`task_type='GPU'`)
  - Categorical feature handling without manual encoding
  - Bayesian bootstrap with Bernoulli subsampling
  - Depth: 5-6, Learning rate: 0.02

- **LightGBM:** Leaf-wise tree growth for efficiency
  - Num leaves: 31-63
  - Learning rate: 0.05
  - Optimized for 100+ features

- **XGBoost:** Histogram-based tree method with categorical support
  - Max depth: 6-7
  - Subsample: 0.7-0.9
  - Column sample by tree: 0.8

**Meta-Learner:**
- Logistic Regression for final probability calibration and ensemble prediction combination

### 4. **Hyperparameter Optimization**

**Challenge:** 864 possible combinations × 5 CV folds = 4,320 trainings (8+ hours) ❌

**Solution:** RandomizedSearchCV
- 50 random combinations × 5 CV folds = 250 trainings ✓ 15-20 minutes
- 10x speedup while maintaining solution quality

**Key Parameters Tuned:**
```python
param_dist = {
    'iterations': [500, 1000],
    'learning_rate': [0.01, 0.03, 0.05],
    'depth': [4, 5, 6, 7],
    'l2_leaf_reg': [1, 3, 5, 10],
    'subsample': [0.7, 0.8, 0.9],
    'scale_pos_weight': [0.8, 0.9, 1.0]
}
```

### 5. **Business Strategy & Threshold Optimization**

**The Data Ceiling Challenge:**
- Dataset contains only aggregated metrics (1 record per customer)
- No temporal patterns, transaction history, or time-series data
- Impossible to create trend-based features
- Maximum model performance: ~0.70 AUC

**Strategic Pivot:**
Instead of pursuing marginal AUC improvements, **shifted focus to threshold optimization** for maximum business value.

**Threshold Analysis Results:**

| Threshold | Precision | Recall | F1-Score | Customers to Contact | False Alarms |
|-----------|-----------|--------|----------|-------------------|------------|
| 0.30 | 54.5% | 93.6% | 68.9% | 17,010 | 7,737 |
| **0.40** | **58.6%** | **83.0%** | **68.7%** | **14,036** | **5,809** |
| 0.50 | 63.7% | 64.9% | 64.3% | 10,108 | 3,674 |
| 0.60 | 69.6% | 40.4% | 51.1% | 5,759 | 1,752 |
| 0.70 | 77.1% | 18.0% | 29.1% | 2,309 | 530 |

**Recommendation:** Threshold = **0.40**
- Catch 83% of actual churners (8,227/9,912)
- Contact 14,036 customers (manageable retention budget)
- F1-Score: 68.7% (balanced precision-recall)

### 6. **Model Validation & Cross-Validation**

* **Stratified K-Fold (n_splits=5):** Ensures balanced class distribution across folds
* **Early Stopping:** Monitors validation AUC, stops at 50 iterations without improvement
* **Hold-out Test Set:** 20% of data reserved for final unbiased evaluation
* **Confusion Matrix Analysis:** Detailed TP/TN/FP/FN breakdown

### 7. **What Didn't Work (Lessons Learned)**

✗ **Feature Engineering:** <1% improvement  
✗ **Hyperparameter Tuning:** 0.001-0.005 AUC gain  
✗ **Ensemble Stacking:** 0.007 AUC improvement (diminishing returns)  
✗ **Advanced Models:** Similar performance to simpler baselines  

**Conclusion:** Data structure, not model complexity, determines maximum performance.

---
