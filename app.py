# PROJECT: Predictive Modeling and Risk Scoring
# for Bank Customer Churn

# 1. Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 2. Create Bank Customer Dataset

np.random.seed(42)

n = 1000

data = pd.DataFrame({
    'Customer_ID': range(1, n + 1),
    'Age': np.random.randint(18, 70, n),
    'Balance': np.random.randint(1000, 100000, n),
    'Credit_Score': np.random.randint(300, 850, n),
    'Tenure': np.random.randint(1, 15, n),
    'Products': np.random.randint(1, 5, n),
    'Active_Member': np.random.randint(0, 2, n),
    'Salary': np.random.randint(20000, 150000, n)
})

# 3. Create Churn Target

churn_probability = (
    0.15
    + 0.25 * (data['Active_Member'] == 0)
    + 0.15 * (data['Products'] == 1)
    + 0.15 * (data['Credit_Score'] < 500)
    + 0.10 * (data['Balance'] < 20000)
)

churn_probability = np.clip(
    churn_probability, 0, 0.95
)

data['Churn'] = np.random.binomial(
    1, churn_probability
)

print("Dataset Preview:")
print(data.head())

print("\nDataset Information:")
print(data.info())

# 4. Data Preprocessing

X = data.drop(['Customer_ID', 'Churn'], axis=1)
y = data['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Build Machine Learning Model

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)

model.fit(X_train, y_train)

# 7. Predict Customer Churn

y_pred = model.predict(X_test)

# 8. Model Evaluation

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 9. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Customer Churn Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 10. Feature Importance

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=importance,
    x='Importance',
    y='Feature'
)

plt.title("Important Factors Affecting Customer Churn")
plt.show()

# 11. Customer Risk Scoring

churn_probability_test = model.predict_proba(X_test)[:, 1]

results = pd.DataFrame({
    'Customer_ID': data.loc[
        y_test.index, 'Customer_ID'
    ].values,
    'Actual_Churn': y_test.values,
    'Predicted_Churn': y_pred,
    'Churn_Probability': churn_probability_test
})

results['Risk_Score'] = (
    results['Churn_Probability'] * 100
).round(2)

def risk_category(score):
    if score >= 70:
        return 'High Risk'
    elif score >= 40:
        return 'Medium Risk'
    else:
        return 'Low Risk'

results['Risk_Category'] = results[
    'Risk_Score'
].apply(risk_category)

# 12. Display Final Results

print("\nCustomer Risk Scoring Results:")
print(results.head(20).to_string(index=False))

# 13. Risk Category Distribution

print("\nRisk Category Distribution:")
print(results['Risk_Category'].value_counts())

sns.countplot(
    data=results,
    x='Risk_Category',
    order=['Low Risk', 'Medium Risk', 'High Risk']
)

plt.title("Bank Customer Risk Distribution")
plt.xlabel("Risk Category")
plt.ylabel("Number of Customers")
plt.show()

# 14. Final Summary

print("\nPROJECT SUMMARY")
print("---------------------------")
print("Total Customers:", len(data))
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("High Risk Customers:",
      (results['Risk_Category'] == 'High Risk').sum())
print("Medium Risk Customers:",
      (results['Risk_Category'] == 'Medium Risk').sum())
print("Low Risk Customers:",
      (results['Risk_Category'] == 'Low Risk').sum())

print("\nProject Completed Successfully!")
