"""Offline tests with invented values only."""
import unittest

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
