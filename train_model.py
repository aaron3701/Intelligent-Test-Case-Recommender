# train_model.py
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os

# -------------------------
# 1. Load historical data
# -------------------------
data_path = "data/features/features.csv"   # Your preprocessed features
target_path = "data/features/targets.csv"  # Your labels (importance)
X = pd.read_csv(data_path)
y = pd.read_csv(target_path)


# -------------------------
# 2. Split data
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------
# 3. Train XGBoost
# -------------------------
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric='logloss'
)
model.fit(X_train, y_train)

# -------------------------
# 4. Evaluate
# -------------------------
y_pred = model.predict(X_test)
print("Evaluation on test set:")
print(classification_report(y_test, y_pred))

# -------------------------
# 5. Save trained model
# -------------------------
os.makedirs("models", exist_ok=True)
model.save_model("models/xgboost.json")
print("Model trained and saved at models/xgboost.json")