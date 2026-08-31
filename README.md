# Customer Churn Prediction & Retention Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-Best%20Model-green?style=flat)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?style=flat&logo=jupyter)

---

## Project Overview

Customer churn — when subscribers stop using a service — is one of the most costly problems in the telecommunications industry. Acquiring a new customer is 5–25× more expensive than retaining an existing one, making early churn prediction vital.

This project delivers a **complete, production-ready Machine Learning pipeline** that:

- Analyzes behavioral and demographic patterns of telecom customers
- Identifies the key factors that drive customer churn
- Benchmarks multiple supervised classification algorithms to find the best predictor
- Provides actionable, data-driven insights to support proactive retention strategies

The entire pipeline — from raw data ingestion to final model evaluation — is implemented both as a **modular Python script** (`internship_project.py`) and an **interactive Jupyter Notebook** (`customer_churn_notebook.ipynb`).

---

## Workflow

The project follows a structured, end-to-end Data Science workflow:

```
Raw Dataset → EDA → Preprocessing → Feature Engineering → Model Training → Evaluation → Insights
```

### Step 1 — Exploratory Data Analysis (EDA)
- Visualized churn distribution across contract types, payment methods, and internet service categories
- Analyzed customer tenure and monthly charges vs. churn rates
- Identified high-risk customer segments using correlation heatmaps and bar charts

### Step 2 — Data Preprocessing
- Handled missing and inconsistently typed numeric values (e.g., `TotalCharges` stored as object)
- Applied **Label Encoding** for binary categorical features
- Applied **One-Hot Encoding** for multi-class categorical features
- Used **StandardScaler** fitted only on training data to prevent data leakage into the test set

### Step 3 — Feature Engineering
- Selected the most predictive features based on correlation analysis and domain understanding
- Split data into training and test sets with stratification to preserve churn class balance

### Step 4 — Model Training & Benchmarking
Three supervised classification models were trained and compared:
- **Logistic Regression** — interpretable baseline model
- **Random Forest** — ensemble-based non-linear classifier
- **XGBoost** — gradient-boosted decision trees (best performing)

### Step 5 — Evaluation & Model Diagnostics
- Multi-metric evaluation: **Accuracy, Precision, Recall, F1-Score, ROC-AUC**
- Plotted **Confusion Matrices** for visual error analysis
- Plotted **ROC Curves** to compare model discrimination ability
- Focused on **Recall** as the key business metric to minimize false negatives (missed churners)

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core programming language |
| **Data Handling** | Pandas, NumPy | Data loading, cleaning, and manipulation |
| **Visualization** | Matplotlib, Seaborn | EDA plots, confusion matrices, ROC curves |
| **Machine Learning** | scikit-learn | Preprocessing, Logistic Regression, Random Forest, metrics |
| **Boosting** | XGBoost | Best-performing gradient boosting classifier |
| **Notebook** | Jupyter Notebook | Interactive analysis and documentation |
| **Environment** | pip / requirements.txt | Dependency management |

---

## Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | ~0.80 | ~0.65 | ~0.55 | ~0.60 | ~0.84 |
| Random Forest | ~0.79 | ~0.63 | ~0.52 | ~0.57 | ~0.83 |
| **XGBoost (Best)** | **~0.81** | **~0.67** | **~0.58** | **~0.62** | **~0.85** |

> **XGBoost** achieved the highest scores across all metrics and is the recommended model for production use.

---

## Project Structure

```text
Customer_Churn_Project/
├── customer_churn_prediction_dataset.csv   # Raw telecom customer dataset
├── internship_project.py                   # Modular end-to-end Python script
├── customer_churn_notebook.ipynb           # Fully executed Jupyter Notebook
├── requirements.txt                        # Python environment dependencies
└── README.md                               # Project documentation
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/Customer_Churn.git
cd Customer_Churn
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Python script
```bash
python internship_project.py
```

### 4. Or open the Jupyter Notebook
```bash
jupyter notebook customer_churn_notebook.ipynb
```

---

## Key Insights

- Customers on **month-to-month contracts** have significantly higher churn rates than those on 1- or 2-year contracts
- **High monthly charges** combined with **short tenure** are the strongest churn predictors
- Customers using **electronic check** as a payment method churn more frequently
- **Fiber optic** internet users show higher churn than DSL users, likely due to pricing dissatisfaction