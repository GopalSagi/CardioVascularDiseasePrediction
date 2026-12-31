# Lab • trace one prediction

Start with the Python setup in the README. Work only with the simulation.

1. **Inspect the generator.** Read `synthetic()` in `baseline.py`. Find the three inputs used to create the noisy label. Run the command below. The three counts should be 420, 400 and 20. Explain why row count overstates the number of distinct examples.

   ```sh
   python -c 'from baseline import synthetic; d=synthetic(); print(len(d), d.patientid.nunique(), d.duplicated().sum())'
   ```

2. **Trace the split.** Read `split()`. If A and B share an ID and B and C have identical features, all three belong together. Run the focused test and inspect how it constructs this case. Stratification tries to preserve class balance subject to the group constraint.

   ```sh
   python -m unittest -v test_baseline.BaselineTests.test_transitive_groups_and_conflicts
   ```

3. **Check what the model sees.** Follow `features()` into `train_model()`. IDs and labels are removed before preprocessing. Continuous fields are standardized and category codes become indicator columns. Run `python -m unittest -v`. The scaling test compares the fitted means with training-only means. Fitting on all rows would leak holdout information.

4. **Read the evaluation.** Run `python baseline.py train --synthetic`. The prior assigns everyone 158/336. Why does predicting zero every time still give 45/84 accuracy? For logistic regression, compute recall as 31/(31+8) and precision as 31/(31+9). ROC AUC measures ranking across thresholds. Brier score averages squared probability errors, so smaller is better.

5. **Reload in a new process.** Run `python baseline.py predict --synthetic` twice. Confirm three identical scores across runs. The stored pipeline reuses its fitted transformations. The demo rows overlap the generated dataset, so never use these scores as a second evaluation.

6. **Design the next experiment.** Before tuning, reserve an untouched grouped test set. Compare regularization strengths on grouped folds within training data and record variation. For any real study, first verify data rights, feature availability at prediction time, label quality and missing-value conventions. A simulation cannot answer those questions.

## Reproducing the offline Docker build

If the build container cannot verify the package index certificate, use a trusted Linux Python 3.12 host matching the target architecture. Keep TLS verification enabled. The temporary build instruction mounts the host downloads only during installation.

```sh
wheels=$(mktemp -d)
python -m pip download -r requirements.txt --only-binary=:all: -d "$wheels"
sed 's|RUN pip install --no-cache-dir|RUN --mount=from=wheels,target=/wheels pip install --no-index --find-links=/wheels|' Dockerfile |
  docker build --build-context wheels="$wheels" -f - -t cardio-baseline:local .
```

Use the README's Docker run command. The image and temporary wheels remain local.

## Follow a request through the API

1. Run the README training command with `--model artifacts/simulation.joblib`. Inspect `create_app` in `api.py`. Its startup hook loads the fitted pipeline once. A missing file or CSV model prevents readiness.
2. Start Uvicorn and check `/health`. Send `example.json` to `/predict`. Trace how the validated fields become a single ordered DataFrame row and pass through the saved scaler, encoder and classifier.
3. Try an empty object or change the simulated slope to 3. Both should return 422 before scoring. Run `python -m unittest -v test_api` to see how a temporary saved model is checked against direct inference. Matching scores verify integration only.
