"""Offline tests with invented values only."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmark import CAT, NUM, benchmark, classifier, parse, partition


class StatlogTests(unittest.TestCase):
    def setUp(self):
        i = np.arange(50)
        self.data = pd.DataFrame({key: i for key in NUM})
        self.data[CAT] = np.zeros((50, len(CAT)))
        self.data["class"] = np.where(i % 2, "present", "absent")

    def test_checksum(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            parse(b"changed")

    def test_duplicate_even_with_conflicting_label(self):
        self.data.loc[1, NUM] = self.data.loc[0, NUM]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            partition(self.data)

    def test_schema_and_values(self):
        for frame in (self.data.assign(identifier=1), self.data.assign(age=np.nan),
                      self.data.assign(**{"class": "unknown"})):
            with self.assertRaises(ValueError):
                partition(frame)

    def test_split_and_preprocessing(self):
        train, test, y, held = partition(self.data)
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertEqual((len(y), len(held), held.sum()), (40, 10, 5))
        self.assertEqual(set(train.columns), set(NUM + CAT))
        model = classifier().fit(train, y)
        scaler = model[0].named_transformers_["continuous"]
        np.testing.assert_allclose(scaler.mean_, train[NUM].mean())
        self.assertEqual(model.predict_proba(test.assign(chest=3)).shape, (10, 2))

    def test_reproducible_prior(self):
        report = benchmark(self.data)
        self.assertEqual(report, benchmark(self.data))
        self.assertEqual(report["prior"]["roc_auc"], 0.5)
        self.assertEqual(report["prior"]["brier"], 0.25)

    def test_training_folds_exclude_holdout_and_refit(self):
        train, held, _, _ = partition(self.data)
        pipelines = []

        def track_pipeline():
            model = classifier()
            pipelines.append(model)
            model.fit = self.enterContext(patch.object(model, "fit", wraps=model.fit))
            model.predict_proba = self.enterContext(
                patch.object(model, "predict_proba", wraps=model.predict_proba))
            return model

        with patch("benchmark.classifier", side_effect=track_pipeline):
            benchmark(self.data)
        self.assertEqual(len(pipelines), 6)
        seen = []
        for model in pipelines[:5]:
            fitted = model.fit.call_args.args[0]
            valid = model.predict_proba.call_args.args[0]
            self.assertTrue(fitted.index.intersection(valid.index).empty)
            self.assertEqual(set(fitted.index) | set(valid.index), set(train.index))
            seen.extend(valid.index)
            scaler = model[0].named_transformers_["continuous"]
            np.testing.assert_allclose(scaler.mean_, fitted[NUM].mean())
        self.assertCountEqual(seen, train.index)
        self.assertTrue(pipelines[-1].fit.call_args.args[0].equals(train))
        self.assertTrue(pipelines[-1].predict_proba.call_args.args[0].equals(held))

    def test_cv_repeats_and_summarizes_folds(self):
        cv = benchmark(self.data)["training_cv"]
        self.assertEqual(cv, benchmark(self.data)["training_cv"])
        self.assertEqual(len(cv["folds"]), 5)
        for name in ("prior", "logistic"):
            for metric in ("roc_auc", "f1"):
                values = [fold[name][metric] for fold in cv["folds"]]
                summary = cv["summary"][name][metric]
                self.assertAlmostEqual(summary["mean"], np.mean(values))
                self.assertAlmostEqual(summary["sample_sd"], np.std(values, ddof=1))
        self.assertEqual(cv["summary"]["prior"]["roc_auc"]["mean"], 0.5)
