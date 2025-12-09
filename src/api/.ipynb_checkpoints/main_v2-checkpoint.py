from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from pathlib import Path

MODEL_PATH = Path("models/baseline_v3/model.joblib")

print("🔄 Loading ML model...")
model = joblib.load(MODEL_PATH)
print("✅ Model loaded successfully!")

app = FastAPI(title="Transaction Categorization API v2")

# Request schema
class PredictRequest(BaseModel):
    description: str


@app.get("/")
def home():
    return {"message": "Transaction Categorization API v2 is running!"}


@app.post("/predict")
def predict(req: PredictRequest):
    text = req.description
    pred = model.predict([text])[0]
    prob = max(model.predict_proba([text])[0])
    return {
        "input": text,
        "predicted_category": pred,
        "confidence": round(float(prob), 4)
    }


@app.post("/predict_proba")
def predict_proba(req: PredictRequest):
    text = req.description
    probs = model.predict_proba([text])[0]
    classes = model.classes_

    top3 = sorted(
        zip(classes, probs),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    return {
        "input": text,
        "top_3_predictions": [
            {"category": c, "confidence": round(float(p), 4)}
            for c, p in top3
        ]
    }


@app.get("/categories")
def categories():
    return {"categories": list(model.classes_)}
