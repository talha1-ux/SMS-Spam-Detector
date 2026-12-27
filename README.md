# SMS Spam Detector
TF-IDF features + PyTorch MLP, tracked with MLflow, served with FastAPI.

## Run (Python 3.10+)
    python -m venv .venv
    .venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python train.py                 # needs internet the first time (dataset)
    uvicorn app:app --port 8000

- Web page: http://127.0.0.1:8000
- MLflow UI (second terminal, same folder):
  `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`
  then open http://127.0.0.1:5001
- Postman: Import `postman/collection.json`, then send each request.

## What is in MLflow
Experiment `sms-spam-detector`: runs `small`, `medium`, `large` (loss and validation
precision/recall/F1 per epoch) and `final-model` (test metrics, confusion matrix,
vectorizer and the PyTorch model).

## Notes
- Precision: of messages flagged as spam, how many really were.
- Recall: of all real spam, how much was caught.
- The data is an older English SMS collection, so newer scams or Roman Urdu
  messages may be misclassified.
