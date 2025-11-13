import joblib
import pandas as pd

model = joblib.load("model/fraud_model.pkl")

try:
    print("Expected input shape:", model.n_features_in_)
except:
    print("Cannot detect shape directly (try model.get_booster() if using XGBoost)")

# If you have your training dataset used to fit the model, check its columns:
df = pd.read_csv("data\creditcard.csv")
print("Feature columns:", df.drop(columns=["Class"]).columns.tolist())
