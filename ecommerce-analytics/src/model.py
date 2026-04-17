import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample

# ======================
# LOAD DATA
# ======================
df = pd.read_csv("../data/features.csv")

# ======================
# CREATE CHURN LABEL
# ======================
df['churn'] = df['total_orders'].apply(lambda x: 1 if x <= 2 else 0)

# ======================
# FEATURE ENGINEERING
# ======================
df['avg_order_value'] = df['total_spent'] / df['total_orders']
df['avg_order_value'] = df['avg_order_value'].fillna(0)

# ======================
# BALANCE DATA
# ======================
df_majority = df[df.churn == 0]
df_minority = df[df.churn == 1]

df_minority_upsampled = resample(df_minority,
                                 replace=True,
                                 n_samples=len(df_majority),
                                 random_state=42)

df_balanced = pd.concat([df_majority, df_minority_upsampled])

# ======================
# FEATURES & TARGET
# ======================
X = df_balanced[['total_orders', 'total_spent', 'avg_order_value']]
y = df_balanced['churn']

# ======================
# TRAIN TEST SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ======================
# TRAIN MODEL
# ======================
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# ======================
# EVALUATION
# ======================
print("Accuracy:", model.score(X_test, y_test))

# ======================
# SAVE MODEL
# ======================
joblib.dump(model, "../app/model.pkl")

print("✅ Model saved successfully")