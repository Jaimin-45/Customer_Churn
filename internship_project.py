# -*- coding: utf-8 -*-
"""
Customer Churn Prediction & Retention Analysis
Internship Capstone Project
"""

import os
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

# Global Visual & Random Seed Configuration
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (7, 4)
RANDOM_STATE = 42

# -------------------------------------------------------------
# 1. DATA INGESTION & TYPE CLEANING
# -------------------------------------------------------------
csv_filename = 'customer_churn_prediction_dataset.csv'
zip_filename = 'Customer Churn Prediction Dataset (1).zip'

# If dataset is still zipped, extract it automatically
if not os.path.exists(csv_filename) and os.path.exists(zip_filename):
    with zipfile.ZipFile(zip_filename, 'r') as z:
        z.extractall()

df = pd.read_csv(csv_filename)
print("Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

print("\n--- Data Info ---")
df.info()

# Fix whitespace and coerce TotalCharges to numeric
if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

print("\n--- Data Summary Statistics ---")
print(df.describe(include='all').T)

print("\nMissing values per column:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# -------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# -------------------------------------------------------------
churn_counts = df['Churn'].value_counts()
print("\nChurn Counts:\n", churn_counts)
print("\nChurn rate: {:.1f}%".format(100 * churn_counts['Yes'] / len(df)))

# Churn Distribution Plot
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x='Churn', hue='Churn', palette='Set2', legend=False)
plt.title('Churn Distribution')
plt.xlabel('Churn')
plt.ylabel('Number of Customers')
plt.tight_layout()
plt.show()

# Distribution of Numeric Variables by Churn
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col in zip(axes, ['tenure', 'MonthlyCharges', 'TotalCharges']):
    sns.histplot(data=df, x=col, hue='Churn', kde=True, ax=ax, element='step', palette='Set2')
    ax.set_title(f'{col} distribution by Churn')
plt.tight_layout()
plt.show()

# Churn Rate by Contract Type
contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
print("\nChurn Rate by Contract Type (%):\n", contract_churn)

plt.figure(figsize=(6, 4))
contract_churn['Yes'].sort_values(ascending=False).plot(kind='bar', color='indianred')
plt.ylabel('Churn Rate (%)')
plt.title('Churn Rate by Contract Type')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Churn Rate by Internet Service and Payment Method
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

pd.crosstab(df['InternetService'], df['Churn'], normalize='index')['Yes'].sort_values(ascending=False)\
    .plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title('Churn Rate by Internet Service')
axes[0].set_ylabel('Churn Rate')
axes[0].tick_params(axis='x', rotation=20)

pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index')['Yes'].sort_values(ascending=False)\
    .plot(kind='bar', ax=axes[1], color='darkorange')
axes[1].set_title('Churn Rate by Payment Method')
axes[1].set_ylabel('Churn Rate')
axes[1].tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.show()

# Correlation Matrix for Numeric Features
df_corr = df.copy()
df_corr['Churn_flag'] = (df_corr['Churn'] == 'Yes').astype(int)
num_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 'Churn_flag']

plt.figure(figsize=(6, 5))
sns.heatmap(df_corr[num_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

corr_with_churn = df_corr[num_cols].corr()['Churn_flag'].drop('Churn_flag').sort_values(key=abs, ascending=False)
print("\nCorrelation of each numeric feature with Churn:")
print(corr_with_churn)
print("\nStrongest correlation magnitude: {:.3f}".format(corr_with_churn.abs().max()))

# -------------------------------------------------------------
# 3. FEATURE ENGINEERING & PREPROCESSING
# -------------------------------------------------------------
data = df.drop(columns=['customerID'], errors='ignore').copy()

# Encode target
data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0})

# Binary categorical columns -> Label Encoding
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
le = LabelEncoder()
for col in binary_cols:
    if col in data.columns:
        data[col] = le.fit_transform(data[col])

# Multi-category columns -> One-Hot Encoding
multi_cols = [
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaymentMethod'
]
data = pd.get_dummies(data, columns=[c for c in multi_cols if c in data.columns], drop_first=True)

print("\nFinal feature set shape:", data.shape)

# Train/Test Split
X = data.drop(columns=['Churn'])
y = data['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Feature Scaling (Fit on Train only to prevent data leakage)
num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_features] = scaler.fit_transform(X_train[num_features])
X_test_scaled[num_features] = scaler.transform(X_test[num_features])

print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)

# -------------------------------------------------------------
# 4. MODEL TRAINING & BENCHMARKING
# -------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        eval_metric='logloss', random_state=RANDOM_STATE
    ),
}

results = []
roc_data = {}
fitted_models = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": name, "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1-Score": f1, "ROC-AUC": auc
    })
    roc_data[name] = roc_curve(y_test, y_proba)
    fitted_models[name] = model

results_df = pd.DataFrame(results).set_index("Model").round(3)
print("\n--- Model Benchmark Results ---")
print(results_df.sort_values('ROC-AUC', ascending=False))

# -------------------------------------------------------------
# 5. EVALUATION VISUALIZATIONS & METRICS
# -------------------------------------------------------------
# Model Metric Comparison Plot
results_df[['Accuracy', 'Recall', 'ROC-AUC']].plot(kind='bar', figsize=(8, 5), colormap='Set2')
plt.title('Model Comparison: Accuracy vs Recall vs ROC-AUC')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

# ROC Curves
plt.figure(figsize=(6, 5))
for name, (fpr, tpr, _) in roc_data.items():
    auc = results_df.loc[name, 'ROC-AUC']
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
plt.plot([0, 1], [0, 1], 'k--', label='Random guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves — Model Comparison')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

# Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, model) in zip(axes, fitted_models.items()):
    if name == "Logistic Regression":
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
    ax.set_title(name)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.tight_layout()
plt.show()

# Classification Reports
for name, model in fitted_models.items():
    print(f"\n--- Classification Report: {name} ---")
    if name == "Logistic Regression":
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# Feature Importance Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

rf_importance = pd.Series(fitted_models['Random Forest'].feature_importances_, index=X_train.columns)\
    .sort_values(ascending=False).head(10)
rf_importance.sort_values().plot(kind='barh', ax=axes[0], color='seagreen')
axes[0].set_title('Top 10 Features — Random Forest')

xgb_importance = pd.Series(fitted_models['XGBoost'].feature_importances_, index=X_train.columns)\
    .sort_values(ascending=False).head(10)
xgb_importance.sort_values().plot(kind='barh', ax=axes[1], color='mediumpurple')
axes[1].set_title('Top 10 Features — XGBoost')

plt.tight_layout()
plt.show()