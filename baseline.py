"""Offline educational binary classification experiment."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = "age restingBP serumcholestrol maxheartrate oldpeak".split()
CAT = "gender chestpain fastingbloodsugar restingrelectro exerciseangia slope noofmajorvessels".split()
FEATURES = NUM + CAT
SEED = 42


def synthetic():
    """Arbitrary simulation with intentional repeated profiles for split testing."""
    rng = np.random.default_rng(SEED)
    x = pd.DataFrame(rng.normal(size=(400, len(NUM))), columns=NUM)
    for col, levels in zip(CAT, [2, 4, 2, 3, 2, 3, 4]):
        x[col] = rng.integers(levels, size=len(x))
    signal = x.age - x.maxheartrate + 0.6 * x.exerciseangia
    x["target"] = (signal + rng.normal(size=len(x)) > 0.4).astype(int)
    x["patientid"] = np.arange(len(x))
    return pd.concat([x, x.iloc[:20]], ignore_index=True)


def features(frame):
    if set(frame.columns) != set(FEATURES) or not frame.columns.is_unique:
        raise ValueError("Expected exactly the twelve predictor columns")
    x = frame[FEATURES].astype(float)
    if not np.isfinite(x.values).all():
        raise ValueError("Missing or infinite predictors")
    return x


def split(frame):
    if frame.patientid.isna().any() or set(frame.target) != {0, 1}:
        raise ValueError("Require complete IDs and both binary labels")
    x = features(frame.drop(columns=["patientid", "target"]))
    y = frame.target
    # Connect rows transitively through either an ID or a full feature match.
    parent = list(range(len(x)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    profiles = x.groupby(FEATURES).ngroup()
    for keys in (frame.patientid, profiles):
        first = {}
        for i, key in enumerate(keys):
            parent[root(i)] = root(first.setdefault(key, i))
    groups = [root(i) for i in range(len(x))]
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    train, test = next(folds.split(x, y, groups))
    if min(y.iloc[train].nunique(), y.iloc[test].nunique()) < 2:
        raise ValueError("First fold lacks both classes")
    audit = dict(rows=len(x), groups=len(set(groups)),
                 repeated_ids=int(frame.patientid.duplicated().sum()),
                 repeated_profiles=int(profiles.duplicated().sum()),
                 duplicate_rows=int(frame.duplicated().sum()),
                 conflicting_profiles=int((y.groupby(profiles).nunique() > 1).sum()))
    for name, indices in [("train", train), ("test", test)]:
        audit[name] = dict(rows=len(indices), positives=int(y.iloc[indices].sum()))
    return x, y, train, test, audit


def evaluate(y, p):
    pred = (p >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                roc_auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
                confusion=confusion_matrix(y, pred).tolist())


def train_model(frame):
    x, y, train, test, report = split(frame)
    prep = ColumnTransformer([("numeric", StandardScaler(), NUM),
                              ("category", OneHotEncoder(handle_unknown="ignore"), CAT)])
    model = make_pipeline(prep, LogisticRegression(max_iter=1000, random_state=SEED))
    for name, estimator in [("prior", DummyClassifier(strategy="prior")), ("logistic", model)]:
        estimator.fit(x.iloc[train], y.iloc[train])
        report[name] = evaluate(y.iloc[test], estimator.predict_proba(x.iloc[test])[:, 1])
    return model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "predict"])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--csv", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    args = parser.parse_args()
    if args.action == "train":
        frame = synthetic() if args.synthetic else pd.read_csv(args.csv, dtype={"patientid": str})
        model, report = train_model(frame)
        report["source"] = "synthetic" if args.synthetic else "csv"
        args.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump((report["source"], model), args.model)
        print(json.dumps(report, indent=2))
    else:
        source, model = joblib.load(args.model)
        frame = synthetic()[FEATURES].head(3) if args.synthetic else pd.read_csv(args.csv)
        scores = model.predict_proba(features(frame))[:, 1]
        print(json.dumps(dict(trained_on=source, scores=scores.tolist())))


if __name__ == "__main__":
    main()
