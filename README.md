📊 Telecom Customer Churn Prediction & Customer Segmentation

An end-to-end Machine Learning project to analyze, segment, and predict customer churn using the Telco Customer Churn dataset. This project covers comprehensive Exploratory Data Analysis (EDA), unsupervised customer clustering (K-Means & DBSCAN), feature selection (Filter, Wrapper, Embedded), dimensionality reduction (PCA), and supervised classification using Scikit-Learn pipelines with Stratified 5-Fold Cross-Validation.

📌 Problem Statement

Customer churn (subscribers canceling their service) directly impacts recurring revenue in telecom businesses. Acquiring new customers is often significantly more expensive than retaining existing ones.

The objectives of this project are:

Uncover Churn Drivers: Identify key risk factors through descriptive and exploratory analysis.
Customer Segmentation: Cluster customers into behavioral groups without labels using K-Means and DBSCAN.
Feature Selection & Compression: Reduce dimensionality and eliminate collinear features using Filter (ANOVA), Wrapper (RFE), Embedded (L1 penalty), and PCA.
Predictive Modeling: Train and evaluate multiple machine learning classifiers with hyperparameter considerations, avoiding data leakage via Scikit-Learn Pipelines.
📂 Project Structure
text
├── telecom-communication-churn.ipynb   # Main Jupyter Notebook with code, outputs, and plots
├── complete_ml_project_(1).ipynb       # Working notebook
├── WA_Fn-UseC_-Telco-Customer-Churn.csv # Telco dataset (7,043 rows x 21 columns)
├── README.md                           # Project documentation
└── results/
    ├── model_comparison.csv            # Detailed evaluation metrics for all 11 models
    └── visualizations/                 # High-resolution saved plots
        ├── 01_target_and_missing_analysis.png
        ├── 02_univariate_numerical_distributions.png
        ├── 03_univariate_categorical_distributions.png
        ├── 04_bivariate_churn_analysis.png
        ├── 05_multivariate_and_correlation.png
        ├── 06_outlier_boxplots.png
        ├── 07_kmeans_elbow_and_metrics.png
        ├── 08_dbscan_parameter_tuning.png
        ├── 09_clustering_comparison_kmeans_vs_dbscan.png
        ├── 10_feature_selection_comparison.png
        ├── 11_feature_selection_overlap.png
        ├── 12_pca_explained_variance.png
        ├── 13_pca_2d_projection.png
        ├── 14_stratified_kfold_and_ensembles.png
        ├── 15_confusion_matrices.png
        └── 16_final_model_comparison.png
🔍 Workflow & Methodology
🤖 Models & Techniques Implemented
1. Unsupervised Learning
K-Means Clustering: Evaluated optimal 
𝑘
k (
𝑘
=
3
k=3) using the Elbow method, Silhouette score, Davies-Bouldin index, and Calinski-Harabasz score.
DBSCAN: Density-based clustering with k-distance elbow graph for 
𝜖
ϵ tuning.
2. Feature Selection & Reduction
Filter: SelectKBest using ANOVA F-statistic (f_classif).
Wrapper: Recursive Feature Elimination (RFE) with Logistic Regression base estimator.
Embedded: L1-penalized Logistic Regression (SelectFromModel).
PCA: Principal Component Analysis retaining 95% cumulative explained variance.
3. Supervised Classification
Linear: Logistic Regression
Tree-based: Decision Tree, Random Forest
Ensemble: Bagging Classifier, AdaBoost Classifier
Instance & Margin: K-Nearest Neighbors (KNN), Support Vector Classifier (SVC with RBF kernel)
📈 Model Performance & Comparison

All models were evaluated on the hold-out test set (n = 1,409) after 5-fold stratified cross-validation on the training set:

Model	Test Accuracy	Test Precision	Test Recall	Test F1-Score	5-Fold CV F1
Original Features (LogisticRegression)	80.55%	65.72%	55.88%	0.6040	0.5929
Embedded Selection (L1 + LR)	80.41%	65.31%	55.88%	0.6023	0.5908
Random Forest (RandomForestClassifier)	80.34%	67.02%	51.07%	0.5797	0.5800
Bagging (BaggingClassifier)	79.84%	65.31%	51.34%	0.5749	0.5810
Wrapper Selection (RFE k=20 + LR)	79.84%	63.80%	55.61%	0.5943	0.5967
Filter Selection (SelectKBest k=30 + LR)	79.84%	64.33%	54.01%	0.5872	0.5943
Boosting (AdaBoostClassifier)	79.56%	68.07%	43.32%	0.5294	0.5088
PCA (95% Var + LR)	79.06%	62.38%	53.21%	0.5743	0.5895
SVM (SVC with RBF kernel)	78.78%	62.80%	49.20%	0.5517	0.5749
Decision Tree (DecisionTreeClassifier)	79.70%	66.79%	46.79%	0.5503	0.5628
KNN (KNeighborsClassifier)	76.72%	56.35%	54.55%	0.5543	0.5781
Key Findings:
Best Generalization: LogisticRegression achieved the highest hold-out F1 score (0.6040) and test accuracy (80.55%).
Highest Precision: AdaBoostClassifier reached 68.07% precision, making it optimal when avoiding false alarms is critical.
Tree-based Performance: Random Forest showed strong stability with 80.34% accuracy, significantly outperforming a single Decision Tree baseline.
Feature Selection Efficiency: Embedded L1 and Wrapper RFE retained performance while eliminating half of the redundant encoded columns.
🚀 Getting Started
Prerequisites

Make sure you have Python 3.9+ installed along with the following packages:

bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
Running the Notebook

Clone or download the repository:

bash
git clone <YOUR_REPOSITORY_URL>
cd telecom-communication-churn

Launch Jupyter Notebook or JupyterLab:

bash
jupyter notebook telecom-communication-churn.ipynb

Run all cells sequentially (Cell -> Run All).

🛠 Tech Stack
Language: Python
Core ML Library: Scikit-learn
Data Manipulation: Pandas, NumPy
Visualizations: Matplotlib, Seaborn
Environment: Jupyter Notebook
📜 License

This project is licensed under the MIT License — feel free to use and modify it for your projects and learning!
