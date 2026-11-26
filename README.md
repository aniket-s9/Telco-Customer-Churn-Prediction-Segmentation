# Telco Customer Churn Prediction & Unsupervised Segmentation

A complete, modular, leakage-free end-to-end Machine Learning project implemented exclusively with **Python, NumPy, Pandas, Scikit-learn, Matplotlib, and Seaborn**.

---

## 1. Project Introduction

Customer attrition (**churn**) directly erodes recurring revenue in subscription telecommunications businesses, where acquiring new subscribers costs substantially more than retaining existing ones. This project applies supervised classification, unsupervised customer segmentation, feature selection, dimensionality reduction, stratified cross-validation, and ensemble learning to analyze customer behavior and predict churn probability accurately and reproducibly.

---

## 2. Problem Statement

Given historical demographic, account tenure, subscribed service, contract, and billing attributes for **7,043** telecommunications customers, build an end-to-end machine learning pipeline that:
1. Discovers natural customer segments without supervision using **K-Means** and **DBSCAN**.
2. Identifies the most predictive churn signals via **Filter**, **Wrapper (RFE)**, and **Embedded** feature selection.
3. Compresses correlated high-dimensional features with **Principal Component Analysis (PCA)**.
4. Accurately classifies whether a customer will churn (`Churn = Yes / 1`) or remain (`Churn = No / 0`) using **Stratified 5-Fold Cross-Validation** and **Bagging, Boosting, and Stacking** ensembles, while adhering strictly to Scikit-learn compatible components without data leakage.

---

## 3. Objectives

- Validate the dataset against strict scale and richness requirements ($\ge 5,000$ samples, $\ge 10$ features, mixed numerical/categorical predictors, clear target variable).
- Conduct comprehensive Exploratory Data Analysis (EDA) across univariate, bivariate, multivariate, outlier, and correlation dimensions.
- Construct leak-free Scikit-learn `Pipeline` and `ColumnTransformer` workflows covering cleaning, imputation, encoding, scaling, and stratified splitting.
- Implement and compare **only** the 10 mandated ML algorithms/techniques:
  1. K-Means Clustering
  2. DBSCAN Clustering
  3. Filter Feature Selection (`SelectKBest` with `f_classif`)
  4. Wrapper Feature Selection (`RFE`)
  5. Embedded Feature Selection (`SelectFromModel` with L1 `LogisticRegression`)
  6. Principal Component Analysis (`PCA`)
  7. Stratified K-Fold Cross-Validation ($k = 5$)
  8. Bagging (`BaggingClassifier`)
  9. Boosting (`GradientBoostingClassifier`)
  10. Stacking (`StackingClassifier`)
- Benchmark all feature representations and ensemble approaches uniformly on a hold-out test set and 5-fold stratified CV.

---

## 4. Dataset Description

- **Source File:** `dataset/dataset.csv` (Telco Customer Churn)
- **Dimensions:** **7,043 rows** $\times$ **21 columns** ($\ge 5,000$ samples and $\ge 10$ features verified).
- **Target Variable:** `Churn` — Binary classification (`No` = 5,174 customers / `73.46%`, `Yes` = 1,869 customers / `26.54%`).
- **Predictive Features (19 after dropping unique identifier `customerID`):**
  - **Numerical Features (3):** `tenure` (months stayed), `MonthlyCharges` (monthly bill in USD), `TotalCharges` (cumulative charges in USD; stored as string with 11 blank `' '` entries where `tenure == 0`).
  - **Categorical / Binary Features (16):**
    - *Demographics:* `gender`, `SeniorCitizen` (`0/1` mapped to `'No'/'Yes'`), `Partner`, `Dependents`.
    - *Phone & Internet Services:* `PhoneService`, `MultipleLines`, `InternetService` (`DSL`, `Fiber optic`, `No`).
    - *Service Add-Ons:* `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` (`Yes`, `No`, `No internet service`).
    - *Contract & Billing:* `Contract` (`Month-to-month`, `One year`, `Two year`), `PaperlessBilling`, `PaymentMethod` (`Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`).

---

## 5. Methodology

1. **Validation & Cleaning:** Load `dataset.csv`, verify shape constraints, parse `TotalCharges` to `float64` (coercing 11 whitespace entries to `NaN`), normalize `SeniorCitizen`, verify zero exact duplicate rows, drop `customerID`, and encode `Churn`.
2. **EDA:** Compute descriptive statistics, missing/duplicate audits, IQR outlier bounds, correlation matrix, and 6 multi-panel visualizations.
3. **Stratified Split & Leak-Free Pipelines:** Split 80% Train (`5,634`) / 20% Test (`1,409`) with `stratify=y` and `random_state=42`. Fit all transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, selectors, PCA, classifiers) strictly inside `Pipeline` objects.
4. **Unsupervised Clustering:** Fit standardized `X` (excluding `y`) with `KMeans` (Elbow Method across $k = 2..10$) and `DBSCAN` (grid search across `eps` and `min_samples`).
5. **Feature Selection & PCA:** Tune `k` via 5-fold Stratified CV inside training data for Filter and RFE, fit Embedded L1 `SelectFromModel`, compare selected sets, and analyze PCA variance retention.
6. **Supervised Modeling, Ensembles & Evaluation:** Compare original features, Filter, Wrapper, Embedded, PCA, Bagging, Boosting, and Stacking across Stratified 5-Fold CV and the unseen hold-out test set.

---

## 6. EDA Findings

Key observations extracted directly from `src/eda.py` and `results/visualizations/01_*.png`–`06_*.png`:
- **Class Imbalance:** `73.46%` retained (`No`) vs `26.54%` churned (`Yes`). A naive majority-class baseline yields `73.46%` Accuracy with `0.00` Recall/F1, making Precision, Recall, and F1-Score essential.
- **Hidden Missing Values:** Raw CSV reports 0 `NaN`s, but numeric coercion of `TotalCharges` reveals **11 missing rows** (`0.16%`) occurring exclusively at `tenure == 0`.
- **Zero Duplicate Rows & Zero Extreme Outliers:** Exact duplicate count = `0`; all `7,043` `customerID` values are unique. IQR bounds confirm **0 numerical outliers** across `tenure` (`median=29`), `MonthlyCharges` (`median=$70.35`), and `TotalCharges` (`median=$1,397.47`).
- **Primary Churn Drivers:**
  - **Contract:** `Month-to-month` churn rate is **42.7%** vs **11.3%** (`One year`) and **2.8%** (`Two year`).
  - **Internet Service:** `Fiber optic` exhibits **41.9%** churn vs **19.0%** (`DSL`) and **7.4%** (`No internet`).
  - **Payment Method:** `Electronic check` reaches **45.3%** churn vs `15.2%–19.1%` for other methods.
  - **Tenure & Monthly Cost:** Churned customers have much shorter median tenure (**10 months** vs **38 months**) and higher median monthly bills (**$79.65** vs **$64.43**).
- **Multicollinearity:** `tenure` and `TotalCharges` correlate strongly ($r = 0.83$), `MonthlyCharges` and `TotalCharges` correlate at $r = 0.65$, and the six `*_No internet service` dummy variables share exact collinearity with `InternetService_No`.

---

## 7. Data Preprocessing

Implemented in `src/data_preprocessing.py`:
- **Missing Value Treatment:** Numerical columns use `SimpleImputer(strategy='median')`; categorical columns use `SimpleImputer(strategy='most_frequent')`.
- **Categorical Encoding:** `OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False)` transforms the 19 raw predictors into **40 clean model features** while preserving multi-class interpretability.
- **Feature Scaling:** `StandardScaler()` standardizes numerical features for linear/distance stability; an optional full-matrix `StandardScaler()` (`scale_all_output=True`) ensures all 40 columns have unit variance before PCA and clustering.
- **Leakage Prevention:** Every preprocessing transformer fits exclusively on training folds/splits (`X_train`) before transforming validation folds or `X_test`.

---

## 8. Algorithm Explanations

### Minimal Supervised Base Estimators
To comply with minimal-estimator constraints, only two base estimators are used across the entire supervised workflow:
- **`LogisticRegression`:** Linear classifier used as the unified benchmark across Original, Filter, Wrapper, Embedded, and PCA feature views, as the weight-ranking estimator in `RFE`, as the $L_1$-penalized selector in `SelectFromModel`, and as the meta-learner (`final_estimator`) in `StackingClassifier`.
- **`DecisionTreeClassifier`:** Non-linear tree learner used as the single-tree baseline and the bootstrap base estimator inside `BaggingClassifier` (while `GradientBoostingClassifier` builds sequential residual trees).

### Core Algorithms
1. **K-Means:** Centroid-based partitioning minimizing within-cluster inertia (`k-means++` initialization). Every point is assigned to its nearest centroid; optimal $k$ is selected via the Elbow curve and internal validation metrics.
2. **DBSCAN:** Density-based clustering grouping neighborhoods with $\ge \text{min\_samples}$ points within radius $\varepsilon$, discovering arbitrarily shaped dense regions while isolating outliers as noise (`-1`).
3. **Filter Selection (`SelectKBest` + `f_classif`):** Ranks features independently by univariate ANOVA F-test against `Churn`.
4. **Wrapper Selection (`RFE`):** Iteratively fits `LogisticRegression`, prunes the lowest `|coef_|` feature, and identifies the optimal subset size via training CV.
5. **Embedded Selection (`SelectFromModel` + L1 `LogisticRegression`):** Applies an $L_1$ sparsity penalty (`C=0.1, l1_ratio=1.0, solver='liblinear'`) during training to drive weak/redundant weights to zero.
6. **PCA:** Orthogonal eigendecomposition of standardized features capturing descending directions of maximum variance (`95%` threshold compresses 40 features $\to$ 18 PCs).
7. **Stratified K-Fold ($k=5$):** Preserves the exact `26.54%` churn class ratio across all 5 validation folds and reports per-fold scores plus mean $\pm$ std.
8. **Bagging (`BaggingClassifier`):** Trains 100 regularized `DecisionTreeClassifier` estimators on 80% bootstrap samples (`max_samples=0.8`) and averages predicted probabilities to reduce variance.
9. **Boosting (`GradientBoostingClassifier`):** Sequentially trains 150 shallow trees (`max_depth=3`, `learning_rate=0.05`) on negative gradients of log-loss to reduce bias.
10. **Stacking (`StackingClassifier`):** Trains `LogisticRegression`, `BaggingClassifier`, and `GradientBoostingClassifier`, generating 5-fold out-of-fold probabilities consumed by a `LogisticRegression` meta-learner.

---

## 9. Implementation & Project Structure

```text
machine_learning_project/
├── dataset/
│   └── dataset.csv                  # Telco Customer Churn (7,043 rows x 21 cols)
├── notebooks/
│   └── complete_ml_project.ipynb    # Self-contained, executed end-to-end Scikit-learn notebook
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py        # Loading, validation, cleaning, ColumnTransformer, split
│   ├── eda.py                       # Statistical summaries, IQR outliers, 6 EDA figures
│   ├── clustering.py                # K-Means (Elbow) & DBSCAN (eps/min_samples) + plots
│   ├── feature_selection.py         # Filter, Wrapper (RFE), Embedded (L1) + overlap plots
│   ├── pca_analysis.py              # Standardization + PCA variance, loadings, 2D projection
│   ├── model_training.py            # Original, feature-selected, and PCA Scikit-learn pipelines
│   ├── ensemble_learning.py         # Bagging, GradientBoosting, Stacking pipelines
│   └── evaluation.py                # Stratified 5-Fold CV, test metrics, CSV & comparison charts
├── results/
│   ├── visualizations/              # 16 generated PNG plots (01_* through 16_*)
│   └── model_comparison.csv         # Quantitative benchmark table across all 9 models
├── requirements.txt
└── README.md
```

### Quick Reproduction
```bash
cd machine_learning_project
pip install -r requirements.txt
python3 -m src.eda
python3 -m src.clustering
python3 -m src.pca_analysis
python3 -m src.evaluation
```

---

## 10. Evaluation Results

### A. Unsupervised Clustering Results (7,043 Customers, 40 Standardized Features)
| Algorithm | Clusters Found | Noise Points | Silhouette Score | Davies-Bouldin | Calinski-Harabasz | Scope |
|---|---:|---:|---:|---:|---:|---|
| **K-Means (`k=4`)** | 4 | 0 (0.0%) | **0.2391** | 1.7692 | **1762.09** | All 7,043 samples |
| **DBSCAN (`eps=4.5, min_samples=15`)** | 4 | 275 (3.9%) | 0.2143 | **1.5896** | 1214.56 | Non-noise (6,768 samples); overall Sil = 0.1852 |

- **K-Means (`k=4`)** reveals distinct actionable cohorts: notably **Cluster 2** (2,757 early-tenure Month-to-month Fiber optic customers with **46.50% post-hoc churn**) vs **Cluster 1** (1,526 no-internet customers with **7.40% churn**) and **Cluster 3** (2,078 long-tenured Two-year Fiber customers with **14.63% churn**).
- **DBSCAN (`eps=4.5, min_samples=15`)** isolates **275 atypical/boundary customers (`-1`)** and achieves tighter Davies-Bouldin separation (`1.5896`) among core clusters, including a dense loyal DSL pocket (`95` customers, `1.05%` churn).

### B. Feature Selection & PCA Summary (Training Split)
- **Filter (`SelectKBest f_classif`):** CV-selected `k = 30`; top scores include `Contract_Month-to-month` (`1114.22`), `OnlineSecurity_No` (`767.86`), `tenure` (`763.89`), and `TechSupport_No` (`731.77`), though redundant `*_No internet service` columns occupy multiple top slots.
- **Wrapper (`RFE`):** CV-optimal subset size `k = 20` achieves highest 5-fold CV F1 (`0.5967`) with 50% fewer features.
- **Embedded (`SelectFromModel` L1):** Selects `23` features (`|coef|` largest on `Contract_Two year`, `MonthlyCharges`, `tenure`, `PhoneService_Yes`), automatically zeroing out 5 of the 6 redundant `*_No internet service` columns.
- **Unanimous Consensus Features (10):** `Contract_Month-to-month`, `tenure`, `PaymentMethod_Electronic check`, `Contract_Two year`, `OnlineBackup_No internet service`, `MonthlyCharges`, `PaperlessBilling_Yes`, `TotalCharges`, `OnlineSecurity_Yes`, `InternetService_DSL`.
- **PCA Compression:** Reduces **40 $\to$ 18** components while retaining **95.79%** of variance (losing **4.21%**). First 2 components (`PC1 + PC2`) retain **42.27%** (`27.83% + 14.45%`).

### C. Stratified 5-Fold Cross-Validation Verification
Every training fold maintains the exact `26.53%–26.55%` churn rate (`299` positives per fold out of `1,126–1,127` validation samples), eliminating fold-level class skew.

---

## 11. Model Comparison

Observed metrics from `results/model_comparison.csv` (sorted by Hold-out Test F1-Score):

| Model | Test Accuracy | Test Precision | Test Recall | Test F1-Score | 5-Fold CV Accuracy (Mean ± Std) | 5-Fold CV F1 (Mean ± Std) |
|---|---:|---:|---:|---:|---:|---:|
| **Original Features (LogisticRegression)** | **0.8055** | 0.6572 | **0.5588** | **0.6040** | 0.8023 ± 0.0136 | 0.5929 ± 0.0336 |
| **Embedded Selection (L1 SelectFromModel + LR)** | 0.8041 | 0.6531 | **0.5588** | 0.6023 | 0.8017 ± 0.0124 | 0.5908 ± 0.0311 |
| **Wrapper Selection (RFE k=20 + LR)** | 0.7984 | 0.6380 | 0.5561 | 0.5943 | 0.8021 ± 0.0107 | **0.5967 ± 0.0276** |
| **Stacking (StackingClassifier)** | **0.8055** | 0.6667 | 0.5348 | 0.5935 | **0.8067 ± 0.0127** | 0.5925 ± **0.0266** |
| **Filter Selection (SelectKBest k=30 + LR)** | 0.7984 | 0.6433 | 0.5401 | 0.5872 | 0.8026 ± 0.0124 | 0.5943 ± 0.0297 |
| **Boosting (GradientBoostingClassifier)** | 0.8048 | **0.6713** | 0.5187 | 0.5852 | 0.8056 ± **0.0113** | 0.5901 ± 0.0262 |
| **Bagging (BaggingClassifier)** | 0.7984 | 0.6531 | 0.5134 | 0.5749 | 0.8017 ± 0.0140 | 0.5810 ± 0.0309 |
| **PCA (95% Var + LR)** | 0.7906 | 0.6238 | 0.5321 | 0.5743 | 0.8016 ± 0.0145 | 0.5895 ± 0.0365 |
| **Original Features (DecisionTree)** | 0.7970 | 0.6679 | 0.4679 | 0.5503 | 0.7890 ± 0.0153 | 0.5628 ± 0.0380 |

---

## 12. Conclusion

1. **Best Overall Generalization & Interpretability:** `Original Features (LogisticRegression)` achieves the highest Test F1-Score (**0.6040**) and tied highest Test Accuracy (**0.8055**), while `Embedded Selection (L1 + LR)` matches it closely (**0.6023** F1) using only **23** of 40 features.
2. **Best Cross-Validated Accuracy & Ensemble Stability:** `Stacking (StackingClassifier)` leads 5-fold Stratified CV Accuracy (**0.8067 ± 0.0127**) and ties highest Test Accuracy (**0.8055**), while `GradientBoostingClassifier` delivers top Precision (**0.6713**) and both Bagging (**0.5749** F1) and Boosting (**0.5852** F1) clearly improve over a standalone `DecisionTreeClassifier` (**0.5503** F1).
3. **Best Cross-Validated F1 & Feature Parsimony:** `Wrapper Selection (RFE k=20 + LR)` achieves peak 5-fold CV F1 (**0.5967 ± 0.0276**) using just half of the encoded features.
4. **Why Linear + Ensemble Perform Comparably:** Telco churn follows largely additive log-odds boundaries across tenure, contract commitment, fiber optic service, and billing mode, limiting the advantage of deep interaction trees at default decision thresholds.

---

## 13. Limitations

- **Class Imbalance Impact on Recall:** With `26.54%` positive samples, standard `0.50` probability thresholding yields Recall between `46.8%` and `55.9%`, leaving roughly `44%–49%` of churning customers undetected unless thresholds are tuned.
- **Static Snapshot Data:** The dataset lacks longitudinal billing trends, service outage events, or customer support interaction histories.
- **High-Dimensional Euclidean Distance Concentration:** One-hot encoding spreads binary attributes across 40 orthogonal axes, making `DBSCAN` sensitive to `eps` selection (`eps <= 3.0` labels >30% points as noise; `eps >= 6.0` merges into 2 clusters).

---

## 14. Future Scope

- **Decision Threshold Optimization:** Tune probability cutoffs via Precision-Recall curves aligned to customer retention campaign cost vs Customer Lifetime Value (CLV).
- **Cost-Sensitive Learning:** Evaluate `class_weight='balanced'` in `LogisticRegression` and `DecisionTreeClassifier` when maximizing churn Recall is prioritized over Precision.
- **Temporal & Behavioral Feature Engineering:** Incorporate rolling usage deltas, payment delay counts, and support ticket frequency when longitudinal telemetry becomes available.
