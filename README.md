# Cardiovascular classification • educational baseline

Practice building a reproducible classifier with a grouped holdout. The demo uses **synthetic numbers in arbitrary units**. It cannot diagnose disease, estimate individual risk or guide care.

## Run from the repository root

Use Python 3.12 and a fresh environment. These dependencies cover the CLI, local API and tests.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python baseline.py train --synthetic
python baseline.py predict --synthetic
```

Training replaces `artifacts/model.joblib`. Pass the same `--model PATH` to both commands to change it. Only load your own trusted artifacts because joblib can execute code. Prediction prints class-1 scores for three simulation rows reused for a smoke test. Only the training report measures held-out performance.

Alternatively, run in Docker. The build context excludes the legacy dataset and local models.

```sh
docker build -t cardio-baseline:local .
docker run --rm --network none cardio-baseline:local sh -c 'python -m unittest -v && python baseline.py train --synthetic && python baseline.py predict --synthetic'
```

## What the demo measures

Seed 42 generates 400 profiles plus 20 deliberately duplicated rows. There were 20 repeated IDs, 20 repeated profiles and zero conflicting profiles. Rows sharing an ID or identical predictors stay together, including transitive matches. The first of five stratified group folds held out 84 rows (39 positives), leaving 336 (158 positives) for training. Repeats retain their weight. Scaling and categorical encoding fit on training data only.

| Synthetic holdout | Accuracy | Precision | Recall | F1 | ROC AUC | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Training prevalence | .5357 | .0000 | .0000 | .0000 | .5000 | .2488 |
| Logistic regression | .7976 | .7750 | .7949 | .7848 | .8991 | .1296 |

At threshold 0.5, the prior predicts no positives (precision reported as zero). Logistic regression produced 36 true negatives, 9 false positives, 8 false negatives and 31 true positives. This single split tests a known simulated signal. It provides no evidence about real patients. Near duplicates, downstream measurements and external validity require separate review.

## Data boundary

The original report, notebook, CSV and dashboard are unchanged. Their local paths and training behavior are independent of this CLI. The notebook's saved 96.8% test score has not been reproduced. A [similarly named Mendeley record](https://doi.org/10.17632/dzz48mvjht.1) alone cannot establish the checked-in file's provenance. No training or duplicate analysis was performed on that CSV.

For independently authorized data, replace `--synthetic` with `--csv PATH`. Training expects the twelve columns in `baseline.NUM + baseline.CAT` plus complete `patientid` and binary `target`. Prediction expects just the twelve predictors. Preserve the original column spellings. Predictors must be finite numeric values. Unknown category codes encode as all zeros for that field. Validate units, codes, collection timing and consent before use. Keep inputs, scores and artifacts private.

See the [step-by-step lab](LEARNING.md) for implementation details and exercises.

## Local FastAPI simulation

After installing the requirements, train once and start the server from the repository root.

```sh
python baseline.py train --synthetic --model artifacts/simulation.joblib
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal at the same location, run these checks.

```sh
curl -sS -w ' %{http_code}\n' http://127.0.0.1:8000/health
curl -sS -w ' %{http_code}\n' -H 'Content-Type: application/json' -d @example.json http://127.0.0.1:8000/predict
curl -sS -w ' %{http_code}\n' -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8000/predict
```

Expect 200 (ready), 200 (synthetic class-1 score about 0.2721) and 422 (missing fields). Stop with Ctrl+C. The server loads a trusted local artifact once at startup and rejects CSV models. Restart after retraining. The CLI still supports `--csv` separately.

Use only simulated values. The five continuous inputs accept numbers from −10 to 10 in arbitrary units, an API guardrail for this exercise. Category codes are zero-based integers matching the generator. See [example.json](example.json) for all twelve required fields. Extra fields, strings and nonfinite values are rejected. This unauthenticated localhost exercise cannot provide clinical advice.

For Docker, keep the trained host artifact and stop the local server first. Use the offline build in [LEARNING.md](LEARNING.md) if necessary, substituting the image tag below.

```sh
docker build -t cardio-api:local .
docker run --rm --network none cardio-api:local
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts/simulation.joblib:/app/artifacts/simulation.joblib:ro" cardio-api:local python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

Repeat the same curl checks. Only the simulation artifact is mounted, read-only.
