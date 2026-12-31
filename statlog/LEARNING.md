# How to read the Statlog experiment

This lab uses historical observations from OpenML 53. The separate API uses simulated inputs. Neither exercise supports an individual medical decision.

## 1. Check the input

Follow the [README setup](README.md), then run these commands from the repository root.

```sh
python -B -m unittest discover -s statlog -v
python -B statlog/benchmark.py
```

The tests use invented examples. The second command checks the published file's checksum and prints aggregate results. Find the 270 rows and 120 positive labels (96 training plus 24 test). Identical predictor profiles stop the run because copies could otherwise appear on both sides of a split.

## 2. Reserve the test set

Read `partition` in `benchmark.py`. Stratification keeps the proportion of positive labels similar across splits. Set aside 54 rows for the final check. Only the other 216 enter `training_cv`.

**Exercise.** Divide 96 by 216 and 24 by 54. Both shares are about 44.4%. Why might an unstratified split give different proportions?

## 3. Rotate the validation rows

The first fold fits on 172 rows and validates on 44. Each remaining fold fits on 173 and validates on 43. Every training row is used for validation once. A fixed seed repeats the shuffle.

Inside each fold the scaler learns means and scales, the encoder learns categories, and logistic regression learns weights from the fitting rows alone. The prevalence model learns just the fraction labeled present. Fitting the scaler before splitting would let validation values influence training.

**Exercise.** Open `test_training_folds_exclude_holdout_and_refit`. Find the checks that the validation rows cover the training set exactly once and that each scaler learned its own fitting-set means.

## 4. Compare the scores

ROC AUC measures how often a positive example ranks above a negative, counting ties as half. The prevalence model ties every pair. F1 balances precision and recall after applying the fixed 0.5 threshold. The prevalence score stays below that threshold in every fold, so it predicts no positives.

**Exercise.** Average the five logistic F1 values in the README. You should get about 0.789. The sample standard deviation uses the sum of squared deviations divided by four, then takes the square root. The folds share training rows, so this spread is not a confidence interval.

## 5. Read the final holdout once

Fresh models fit all 216 training rows. The unchanged holdout has 22 true positives, 5 false positives and 2 false negatives for logistic regression. Compute F1 as `2 × 22 / (2 × 22 + 5 + 2)` to recover 0.8627. The small test sample can score differently from the fold average. Keep the threshold fixed and avoid selecting models from these test results.
