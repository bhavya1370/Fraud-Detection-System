from fastapi import FastAPI, HTTPException
import joblib, pandas as pd, json, os
from app.llm_utils import async_generate_llm_explanation

app = FastAPI(title="AI-Powered Fraud Detection System")

# Load the ML model
model = joblib.load("model/fraud_model.pkl")

# Load default V1–V28 values
DEFAULT_FEATURES_PATH = os.path.join("app", "sample_features.json")
with open(DEFAULT_FEATURES_PATH, "r") as f:
    default_features = json.load(f)

@app.post("/explain")
async def explain(transaction: dict):
    """
    transaction should contain Time and Amount only.
    We'll auto-fill V1–V28 from default_features.json.
    """
    try:
        # Merge user input with defaults
        merged = default_features.copy()
        merged["Time"] = transaction.get("Time", 0)
        merged["Amount"] = transaction.get("Amount", 0)

        # Ensure proper feature order
        features = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
        df = pd.DataFrame([merged])[features]

        # Predict
        pred = model.predict(df)[0]
        prob = float(model.predict_proba(df)[0][1])
        result = "Fraudulent" if pred == 1 else "Legitimate"

        # LLM explanation
        explanation = await async_generate_llm_explanation(result, prob, merged)

        return {
            "prediction": result,
            "fraud_probability": prob,
            "explanation": explanation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation error: {e}")
