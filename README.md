Breast Cancer Classification System
1️- Problem Statement
Breast cancer is one of the most common cancers among women worldwide. Early diagnosis significantly increases the chances of successful treatment. This project develops a machine learning-based diagnostic tool to classify tumors as Malignant (1) or Benign (0) based on clinical features extracted from digitized images of fine needle aspirates (FNA) of breast masses.

2️- Dataset Description
The system uses the Breast Cancer Wisconsin (Diagnostic) dataset.

Source: UCI Machine Learning Repository / Kaggle.

Instances: 569.

Features: 30 numerical features (e.g., radius, texture, perimeter, area, smoothness, etc.).

Target: Binary classification — Malignant (M) or Benign (B).

3️ -Models Used
The project implements and compares six diverse classification algorithms to ensure robust diagnostic accuracy:

Logistic Regression: Used as the baseline statistical model.

Decision Tree: Provides a clear rule-based approach to classification.

K-Nearest Neighbors (KNN): A non-parametric method based on feature similarity.

Naive Bayes: A probabilistic classifier based on Bayes' theorem.

Random Forest: An ensemble method using multiple decision trees for higher accuracy.

Gradient Boosting: A powerful boosting technique used as an alternative to XGBoost for macOS compatibility.

