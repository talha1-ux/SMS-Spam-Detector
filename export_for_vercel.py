"""Run once after train.py. Builds a lightweight 'deploy' folder for Vercel."""
import json
import shutil
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy
import sklearn

APP = '''from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
w = np.load(HERE / "weights.npz")
vectorizer = joblib.load(HERE / "vectorizer.joblib")
app = FastAPI(title="SMS Spam Detector")


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(message: Message):
    if not message.text.strip():
        raise HTTPException(422, "Message is empty")
    x = vectorizer.transform([message.text]).toarray()[0]
    hidden = np.maximum(0, w["net.0.weight"] @ x + w["net.0.bias"])
    logit = (w["net.3.weight"] @ hidden + w["net.3.bias"])[0]
    prob = float(1 / (1 + np.exp(-logit)))
    return {"label": "spam" if prob >= 0.5 else "ham",
            "spam_probability": round(prob, 4)}
'''

mlflow.set_tracking_uri("sqlite:///mlflow.db")
info = json.loads(Path("final_model.json").read_text())
model = mlflow.pytorch.load_model(info["model_uri"])

out = Path("deploy")
(out / "static").mkdir(parents=True, exist_ok=True)
numpy.savez(out / "weights.npz",
            **{k: v.cpu().numpy() for k, v in model.state_dict().items()})
shutil.copy("vectorizer.joblib", out)
shutil.copy("static/index.html", out / "static")
(out / "app.py").write_text(APP)
(out / "requirements.txt").write_text(
    "fastapi\n"
    f"numpy=={numpy.__version__}\n"
    f"scikit-learn=={sklearn.__version__}\n"
    f"joblib=={joblib.__version__}\n")
print("Done. The 'deploy' folder is ready.")
