import xgboost as xgb
import pandas as pd

def train_model(feature_file, target_file):
    X = pd.read_csv(feature_file)
    y = pd.read_csv(target_file)

    model = xgb.XGBClassifier()
    model.fit(X, y)
    model.save_model("models/xgboost.json")
    print("Model trained and saved!")