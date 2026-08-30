# Customer Churn Prediction & Retention Analysis

## 📌 Project Overview
Customer churn is a critical challenge in subscription-based telecommunications. This project implements an end-to-end Machine Learning pipeline to identify at-risk customers early, evaluate behavioral patterns, and provide data-driven retention strategies.

---

## 🚀 Key Features & Workflow
- **Exploratory Data Analysis (EDA):** Churn rate correlation across contract types, payment methods, and customer tenure.
- **Data Preprocessing:** Robust numeric type handling, categorical encoding (Label Encoding & One-Hot Encoding), and isolated standard feature scaling to prevent data leakage.
- **Model Benchmarking:** Supervised classification comparing **Logistic Regression**, **Random Forest**, and **XGBoost**.
- **Model Diagnostics:** Multi-metric evaluation focusing on Accuracy, Recall, F1-Score, ROC-AUC, and Confusion Matrices.

---

## 📊 Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | ~0.80 | ~0.65 | ~0.55 | ~0.60 | ~0.84 |
| **Random Forest** | ~0.79 | ~0.63 | ~0.52 | ~0.57 | ~0.83 |
| **XGBoost (Best)** | **~0.81** | **~0.67** | **~0.58** | **~0.62** | **~0.85** |

---

## 🛠️ Project Structure
```text
Customer_Churn_Project/
├── customer_churn_prediction_dataset.csv   # Dataset
├── internship_project.py                   # Modular Python Script
├── customer_churn_notebook.ipynb           # Executed Jupyter Notebook
├── requirements.txt                        # Environment Dependencies
└── README.md                               # Project Documentation