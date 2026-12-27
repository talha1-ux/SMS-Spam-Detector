import json
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

mlflow.set_tracking_uri("sqlite:///mlflow.db")

if not Path("final_model.json").exists():
    raise SystemExit("No model found. Run: python train.py")

INFO = json.loads(Path("final_model.json").read_text())
model = mlflow.pytorch.load_model(INFO["model_uri"]).eval()
vectorizer = joblib.load("vectorizer.joblib")

app = FastAPI(title="SMS Spam Detector")


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", **INFO}


@app.post("/predict")
def predict(message: Message):
    if not message.text.strip():
        raise HTTPException(422, "Message is empty")
    x = torch.tensor(vectorizer.transform([message.text]).toarray(), dtype=torch.float32)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    return {"label": "spam" if prob >= 0.5 else "ham",
            "spam_probability": round(prob, 4)}
