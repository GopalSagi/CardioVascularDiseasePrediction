# Statlog (Heart) • historical classification benchmark

This educational experiment predicts the recorded binary presence label on a public processed table. It does not estimate future or individual risk. The repository's original CSV, the notebook's unverified 96.8% result and the synthetic API use different inputs and are outside this evaluation.

## Reproduce from the repository root

Use Python 3.12 in an isolated environment. The tests run offline with invented examples. The benchmark requires HTTPS access to the pinned distribution. It reads the processed CSV in memory, prints aggregate JSON and saves neither records nor a model.

```sh
python -m venv /tmp/statlog-env
. /tmp/statlog-env/bin/activate
python -m pip install -r statlog/requirements.txt
python -B -m unittest discover -s statlog -v
python -B statlog/benchmark.py
```

## Source and transformations

- Statlog (Heart) [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C57303](https://doi.org/10.24432/C57303), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [OpenML 53](https://www.openml.org/d/53), distributed by [datasets/openml-datasets](https://github.com/datasets/openml-datasets/tree/21b8cd5354ed43d52370e0c0df10e4ab0f7dc151/data/heart-statlog). Its [package metadata](https://github.com/datasets/openml-datasets/blob/21b8cd5354ed43d52370e0c0df10e4ab0f7dc151/data/heart-statlog/datapackage.json) declares [ODC-PDDL](https://opendatacommons.org/licenses/pddl/). The distribution relabels 1 and 2 as absent and present. We encode these as 0 and 1.
- [Pinned processed CSV](https://raw.githubusercontent.com/datasets/openml-datasets/21b8cd5354ed43d52370e0c0df10e4ab0f7dc151/data/heart-statlog/heart-statlog.csv) with SHA-256 `5ce116f5c0484ff6cc4c6107a1f5dfb11f7636b0de59423e7887c24c62455447`. A checksum mismatch stops execution before parsing.

## Read the run

1. Verify the schema of 13 predictors plus class. All 270 observations passed with zero missing cells and zero repeated predictor profiles. An exact repeat stops the run even if its label differs. There are no identifiers to check person-level overlap.
2. Stratify by class with seed 42, reserving 20% before fitting. Training had 216 rows (96 present), testing had 54 (24 present). Standardize six numeric features including vessel count and one-hot encode seven coded fields including slope. Both transformations fit on training only.
3. Compare training prevalence with default L2 logistic regression at a fixed 0.5 threshold. No tuning or historical cost weighting was applied. Precision is set to zero when there are no positive predictions.

| Held-out model | Accuracy | Precision | Recall | F1 | ROC AUC | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Prevalence | .5556 | .0000 | .0000 | .0000 | .5000 | .2469 |
| Logistic regression | .8704 | .8148 | .9167 | .8627 | .8986 | .1172 |

The prevalence model classified every case as absent. Logistic regression returned 25 true negatives, 5 false positives, 2 false negatives and 22 true positives. One changed classification shifts accuracy by 1.85 percentage points. The single small historical holdout cannot establish external validity, calibration or clinical usefulness. Some inputs reflect diagnostic testing and may be unavailable earlier. No predictions are served.

## Five-fold cross-validation on training data

Both models use the same shuffled stratified folds (seed 42) within the 216 training rows. Each fold fits fresh preprocessing and model parameters. The threshold stays at 0.5. The original 54 test rows remain outside cross-validation.

| Fold | Validation rows | Logistic ROC AUC | Logistic F1 |
|---|---:|---:|---:|
| 1 | 44 | .8917 | .8108 |
| 2 | 43 | .8662 | .7273 |
| 3 | 43 | .9561 | .8372 |
| 4 | 43 | .9452 | .8649 |
| 5 | 43 | .8728 | .7027 |
| Mean ± sample SD | | .9064 ± .0416 | .7886 ± .0704 |

The prevalence baseline scored .5000 ROC AUC and .0000 F1 in every fold (both SDs zero). Means weight each fold equally. The spread describes variation across these splits. See the [learning guide](LEARNING.md) for exercises and interpretation.
