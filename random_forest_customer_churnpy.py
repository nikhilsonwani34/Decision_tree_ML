#%% ==========================================

import pandas as pd
import numpy as np
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# 1. Target Locked: Load Dataset
url = "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(url)
print("🎯 Intel Acquired: Dataset Loaded!")

# 2. Fix the Ammo: Convert TotalCharges to numeric & fill missing with mean
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].mean())

# 3. Drop Dead Weight: Remove customerID
df = df.drop('customerID', axis=1)

# 4. Binary Translation: 1/0 Mapping
yes_no_map = {'Yes': 1, 'No': 0}
gender_map = {'Male': 1, 'Female': 0}

binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
for col in binary_cols:
    df[col] = df[col].map(yes_no_map)
df['gender'] = df['gender'].map(gender_map)

# 5. Multi-Category Translation: One-Hot Encoding
categorical_columns = df.select_dtypes(include=['object']).columns
df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)
df = df.astype(int) # Converts True/False to 1/0

# 6. Leveling the Battlefield: Standardization
scaler = StandardScaler()
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
print("⚙️ Data Polished and Scaled!")

# 7. Divide and Conquer: Train-Test Split
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✅ Base Camp Ready! X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print("🚀 Ready to Deploy Random Forest Battalion!")
#%%
#deploy random forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
rf_model = RandomForestClassifier(n_estimators=100,random_state=42,class_weight='balanced')
#training
rf_model.fit(X_train,y_train)
#prediction
y_pred_rf = rf_model.predict(X_test)
#evaluation
print(classification_report(y_test,y_pred_rf))
#%%
