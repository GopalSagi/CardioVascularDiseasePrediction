"""Aggregate-only evaluation on the published OpenML 53 processed table."""
import hashlib
import io
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = ("https://raw.githubusercontent.com/datasets/openml-datasets/"
       "21b8cd5354ed43d52370e0c0df10e4ab0f7dc151/data/heart-statlog/heart-statlog.csv")
SHA256 = "5ce116f5c0484ff6cc4c6107a1f5dfb11f7636b0de59423e7887c24c62455447"
NUM = ["age", "resting_blood_pressure", "serum_cholestoral",
       "maximum_heart_rate_achieved", "oldpeak", "number_of_major_vessels"]
CAT = ["sex", "chest", "fasting_blood_sugar", "resting_electrocardiographic_results",
       "exercise_induced_angina", "slope", "thal"]
SEED = 42


def parse(payload):
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Unexpected distribution checksum")
    data = pd.read_csv(io.BytesIO(payload))
    if len(data) != 270:
        raise ValueError("Unexpected cohort size")
    return data


def partition(data):
    if set(data.columns) != set(NUM + CAT + ["class"]) or not data.columns.is_unique:
        raise ValueError("Unexpected schema")
    x = data[NUM + CAT].astype(float)
    y = data["class"].map({"absent": 0, "present": 1})
    if not np.isfinite(x.values).all() or set(y) != {0, 1}:
        raise ValueError("Invalid features or labels")
    if x.duplicated().any():
        raise ValueError("Repeated predictor profiles require grouped evaluation")
    return train_test_split(x, y, stratify=y, test_size=0.2, random_state=SEED)


def classifier():
    transform = ColumnTransformer([
        ("continuous", StandardScaler(), NUM),
        ("coded", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return make_pipeline(transform, LogisticRegression(max_iter=1000, random_state=SEED))


def metrics(y, scores):
    predicted = (scores >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, predicted),
                precision=precision_score(y, predicted, zero_division=0),
                recall=recall_score(y, predicted), f1=f1_score(y, predicted),
                roc_auc=roc_auc_score(y, scores), brier=brier_score_loss(y, scores),
                confusion=confusion_matrix(y, predicted, labels=[0, 1]).tolist())


def models():
    return {"prior": DummyClassifier(strategy="prior"), "logistic": classifier()}


def training_cv(train, labels):
    """Share fold boundaries across models, never fitted transformations."""
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = []
    for number, (fit, valid) in enumerate(splitter.split(train, labels), start=1):
        fold = {"fold": number, "fit_rows": len(fit), "validation_rows": len(valid)}
        for name, model in models().items():
            model.fit(train.iloc[fit], labels.iloc[fit])
            scores = model.predict_proba(train.iloc[valid])[:, 1]
            result = metrics(labels.iloc[valid], scores)
            fold[name] = {key: result[key] for key in ("roc_auc", "f1")}
        folds.append(fold)

    summary = {}
    for name in ("prior", "logistic"):
        summary[name] = {}
        for key in ("roc_auc", "f1"):
            values = [fold[name][key] for fold in folds]
            summary[name][key] = dict(mean=np.mean(values), sample_sd=np.std(values, ddof=1))
    return {"folds": folds, "summary": summary}


def benchmark(data):
    train, test, y_train, y_test = partition(data)
    report = {"benchmark": "Statlog Heart / OpenML 53", "seed": SEED,
              "rows": len(data), "duplicate_profiles": int(data[NUM + CAT].duplicated().sum()),
              "missing": int(data.isna().sum().sum())}
    for split, labels in [("train", y_train), ("test", y_test)]:
        report[split] = dict(rows=len(labels), present=int(labels.sum()))
    report["training_cv"] = training_cv(train, y_train)
    for name, model in models().items():
        model.fit(train, y_train)
        report[name] = metrics(y_test, model.predict_proba(test)[:, 1])
    return report


if __name__ == "__main__":
    with urlopen(URL, timeout=30) as response:
        table = parse(response.read())
    print(json.dumps(benchmark(table), indent=2))
