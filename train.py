import copy
import csv
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from model import SpamMLP

DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
DATA_PATH = Path("data/sms.tsv")
SEED = 42

# Each config becomes one run in the MLflow UI
CONFIGS = [
    {"name": "small", "max_features": 2000, "hidden": 32, "lr": 0.005},
    {"name": "medium", "max_features": 5000, "hidden": 64, "lr": 0.003},
    {"name": "large", "max_features": 8000, "hidden": 128, "lr": 0.001},
]
EPOCHS = 15


def load_data():
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        pd.read_csv(DATA_URL, sep="\t", header=None, quoting=csv.QUOTE_NONE).to_csv(
            DATA_PATH, sep="\t", header=False, index=False, quoting=csv.QUOTE_NONE)
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"],
                     quoting=csv.QUOTE_NONE)
    df = df.dropna().drop_duplicates(subset="text")  # no leakage between splits
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def to_tensor(vectorizer, texts):
    return torch.tensor(vectorizer.transform(texts).toarray(), dtype=torch.float32)


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = (torch.sigmoid(model(x)) >= 0.5).int().numpy()
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f1)}, pred


def train_one(cfg, train, val):
    torch.manual_seed(SEED)
    vec = TfidfVectorizer(max_features=cfg["max_features"], ngram_range=(1, 2))
    vec.fit(train.text)  # fit on training data only
    x_train, x_val = to_tensor(vec, train.text), to_tensor(vec, val.text)
    y_train = torch.tensor(train.y.values, dtype=torch.float32)

    model = SpamMLP(x_train.shape[1], cfg["hidden"])
    # Spam is the minority class, so give it more weight
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best_f1, best_state = -1.0, None

    with mlflow.start_run(run_name=cfg["name"]) as run:
        mlflow.log_params({**cfg, "epochs": EPOCHS, "batch_size": 64, "seed": SEED})
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total = 0.0
            for idx in torch.randperm(len(x_train)).split(64):
                optimizer.zero_grad()
                loss = loss_fn(model(x_train[idx]), y_train[idx])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)
            metrics, _ = evaluate(model, x_val, val.y.values)
            mlflow.log_metrics(
                {"train_loss": total / len(x_train),
                 **{f"val_{k}": v for k, v in metrics.items()}}, step=epoch)
            if metrics["f1"] > best_f1:
                best_f1, best_state = metrics["f1"], copy.deepcopy(model.state_dict())
            print(cfg["name"], epoch, metrics)
        mlflow.log_metric("best_val_f1", best_f1)

    model.load_state_dict(best_state)
    return best_f1, model, vec, cfg, run.info.run_id


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("sms-spam-detector")

    df = load_data()
    train, rest = train_test_split(df, test_size=0.3, stratify=df.y, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.y, random_state=SEED)

    # Choose on validation F1; the test set is used only once, at the end
    _, model, vec, cfg, source_run = max(
        (train_one(c, train, val) for c in CONFIGS), key=lambda r: r[0])

    with mlflow.start_run(run_name="final-model"):
        metrics, pred = evaluate(model, to_tensor(vec, test.text), test.y.values)
        mlflow.log_params({**cfg, "source_run_id": source_run})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        tn, fp, fn, tp = confusion_matrix(test.y, pred).ravel()
        mlflow.log_dict({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                        "confusion_matrix.json")

        joblib.dump(vec, "vectorizer.joblib")
        mlflow.log_artifact("vectorizer.joblib")
        info = mlflow.pytorch.log_model(
            model.eval(), name="model", code_paths=["model.py"],
            serialization_format="pickle")

        Path("final_model.json").write_text(json.dumps(
            {"model_uri": info.model_uri, "test_metrics": metrics}, indent=2))
        print("Final test metrics:", metrics)


if __name__ == "__main__":
    main()
