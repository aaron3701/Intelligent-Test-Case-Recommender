# recommend_cases.py
import pandas as pd
import xgboost as xgb
import os

# -------------------------
# 1. Load new test cases
# -------------------------
new_cases_path = "data/features/new_features.csv"  # Features of untested cases
new_X = pd.read_csv(new_cases_path)

# -------------------------
# 2. Load trained model
# -------------------------
model_path = "models/xgboost.json"
if not os.path.exists(model_path):
    raise FileNotFoundError("Trained model not found. Run train_model.py first!")

model = xgb.XGBClassifier()
model.load_model(model_path)

# -------------------------
# 3. Predict importance scores
# -------------------------
# Use predict_proba to get probability of being "high importance"
importance_scores = model.predict_proba(new_X)[:, 1]  # assuming class 1 = high importance
new_X['importance_score'] = importance_scores

# -------------------------
# 4. Rank and save recommendations
# -------------------------
ranked_cases = new_X.sort_values(by='importance_score', ascending=False)
os.makedirs("outputs", exist_ok=True)
ranked_cases.to_csv("outputs/prioritized_cases.csv", index=False)
print("Recommended test cases saved at outputs/prioritized_cases.csv")