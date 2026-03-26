Loan Approval Prediction & Amount Estimation — ML Pipeline
A dual-task machine learning pipeline built on the Kaggle loan dataset that predicts both loan approval (classification) and loan amount (regression) with end-to-end preprocessing, tuning, and evaluation.
Pipeline Overview
Raw data flows through missing value imputation, categorical encoding, and feature scaling before being split into stratified train/test sets. A preprocessing module handles both numerical and categorical columns via sklearn pipelines, ensuring no data leakage.
Models & Results
For classification (approved vs. rejected), Random Forest achieved the best performance with a ROC-AUC of 0.891 after hyperparameter tuning via GridSearchCV and probability calibration using Platt scaling. Logistic Regression and XGBoost were evaluated as baselines.
For regression (loan amount estimation), Gradient Boosting outperformed other models with a MAE of 37.99, with Ridge Regression and Random Forest Regressor serving as comparisons.
Key Features

Hyperparameter tuning with cross-validated grid search
Model calibration for reliable probability outputs
Feature importance analysis using permutation importance and SHAP values
Residual analysis to diagnose regression error patterns
Fairness evaluation across demographic groups (gender, marital status) using demographic parity and equalized odds metrics

Tech Stack
Python · scikit-learn · XGBoost · SHAP · pandas · matplotlib · seaborn
Project Structure
├── data/               # Raw and processed datasets
├── notebooks/          # EDA and experimentation
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── models/             # Saved model artifacts
└── reports/            # Plots and fairness reports


How to Run: 
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
