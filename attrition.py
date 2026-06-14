import pandas as pd
import sqlite3
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# Connect to database
conn = sqlite3.connect('attrition_db.db')
df = pd.read_sql('SELECT * FROM employees', conn)

print("Data loaded! Shape:", df.shape)

# ── Clean and Encode Data ──
# Convert target: Yes=1, No=0
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

# Convert overtime
df['OverTime'] = df['OverTime'].map({'Yes': 1, 'No': 0})

# Encode categorical columns
le = LabelEncoder()
for col in ['Department', 'JobRole', 'Gender', 'MaritalStatus',
            'BusinessTravel', 'EducationField']:
    df[col] = le.fit_transform(df[col])

# Drop columns not useful for prediction
df.drop(['EmployeeNumber', 'Over18', 'StandardHours',
         'EmployeeCount'], axis=1, inplace=True)

print("Data cleaned! Shape:", df.shape)

# ── Split Data ──
X = df.drop('Attrition', axis=1)
y = df['Attrition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ── Train 3 Models ──
print("\n" + "=" * 50)
print("TRAINING MODELS...")
print("=" * 50)

# Model 1: Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
print("✅ Logistic Regression trained!")

# Model 2: Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print("✅ Random Forest trained!")

# Model 3: XGBoost
xgb = XGBClassifier(learning_rate=0.1, max_depth=5,
                    n_estimators=100, random_state=42)
xgb.fit(X_train, y_train)
print("✅ XGBoost trained!")

# ── Evaluate All Models ──
print("\n" + "=" * 50)
print("MODEL RESULTS")
print("=" * 50)

models = {
    'Logistic Regression': lr,
    'Random Forest': rf,
    'XGBoost': xgb
}

for name, model in models.items():
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"AUC Score: {auc:.4f}")
    # ── IE Integration ──
print("\n" + "=" * 50)
print("IE INTEGRATION")
print("=" * 50)

# Create predictions dataframe
df_pred = X_test.copy()
df_pred['actual_attrition'] = y_test.values
df_pred['predicted_attrition'] = xgb.predict(X_test)
df_pred['MonthlyIncome'] = X_test['MonthlyIncome'].values

# ── 1. Attrition Cost Calculation ──
print("\n--- 1. ATTRITION COST CALCULATION ---")
print("(Industry standard: 1 attrition = 6 months salary)\n")

at_risk = df_pred[df_pred['predicted_attrition'] == 1]
total_cost = (at_risk['MonthlyIncome'] * 6).sum()

print(f"Employees predicted to leave : {len(at_risk)}")
print(f"Estimated cost of attrition  : Rs {total_cost:,.0f}")

# ── 2. Capacity Planning ──
print("\n--- 2. CAPACITY PLANNING ---")

total_employees = len(df_pred)
predicted_leavers = df_pred['predicted_attrition'].sum()
growth_rate = 0.05
growth_need = int(total_employees * growth_rate)
total_hiring = predicted_leavers + growth_need

print(f"Current strength        : {total_employees}")
print(f"Predicted to leave      : {predicted_leavers}")
print(f"Growth hiring need (5%) : {growth_need}")
print(f"Total hiring needed     : {total_hiring}")

# ── 3. Utilization Rate Warning ──
print("\n--- 3. UTILIZATION RATE BY DEPARTMENT ---")

conn = sqlite3.connect('attrition_db.db')
dept_util = pd.read_sql("""
    SELECT 
        Department,
        COUNT(*) AS total,
        SUM(CASE WHEN OverTime = 'Yes' THEN 1 ELSE 0 END) AS overworked,
        ROUND(100.0 * SUM(CASE WHEN OverTime = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS utilization_rate
    FROM employees
    GROUP BY Department
""", conn)

dept_util['status'] = dept_util['utilization_rate'].apply(
        lambda x: '🔴 OVERLOADED' if x > 45 else '🟡 WARNING' if x > 30 else '🟢 NORMAL'
)
# ── Visualizations ──
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "=" * 50)
print("CREATING CHARTS...")
print("=" * 50)

# ── Chart 1: Feature Importance ──
feat_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': xgb.feature_importances_
}).sort_values('Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=feat_imp, x='Importance', y='Feature', palette='Blues_r')
plt.title('Top 10 Factors Causing Employee Attrition')
plt.tight_layout()
plt.savefig('chart1_feature_importance.png')
plt.close()
print("✅ Chart 1 saved!")

# ── Chart 2: Attrition Rate by Department ──
conn = sqlite3.connect('attrition_db.db')
dept_data = pd.read_sql("""
    SELECT 
        Department,
        ROUND(100.0 * SUM(CASE WHEN Attrition = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS attrition_rate
    FROM employees
    GROUP BY Department
""", conn)

plt.figure(figsize=(8, 5))
sns.barplot(data=dept_data, x='Department', y='attrition_rate',
            palette='Reds_r')
plt.title('Attrition Rate by Department (%)')
plt.ylabel('Attrition Rate %')
plt.xlabel('Department')
plt.tight_layout()
plt.savefig('chart2_dept_attrition.png')
plt.close()
print("✅ Chart 2 saved!")

# ── Chart 3: Salary vs Attrition ──
conn = sqlite3.connect('attrition_db.db')
df_viz = pd.read_sql('SELECT MonthlyIncome, Attrition FROM employees', conn)

plt.figure(figsize=(8, 5))
sns.boxplot(data=df_viz, x='Attrition', y='MonthlyIncome',
            palette={'Yes': '#FF4444', 'No': '#44BB44'})
plt.title('Monthly Income vs Attrition')
plt.xlabel('Attrition (Yes = Left, No = Stayed)')
plt.ylabel('Monthly Income (Rs)')
plt.tight_layout()
plt.savefig('chart3_salary_attrition.png')
plt.close()
print("✅ Chart 3 saved!")

# ── Chart 4: Risk Distribution Pie Chart ──
try:
    high_risk = int(df_pred['predicted_attrition'].sum())
    low_risk = int(len(df_pred) - high_risk)

    plt.figure(figsize=(7, 7))
    plt.pie([high_risk, low_risk],
            labels=['High Risk', 'Low Risk'],
            colors=['#FF4444', '#44BB44'],
            autopct='%1.1f%%', startangle=140)
    plt.title('Employee Attrition Risk Distribution')
    plt.tight_layout()
    plt.savefig('chart4_risk_distribution.png')
    plt.close()
    print("✅ Chart 4 saved!")
except Exception as e:
    print("Chart 4 error:", e)