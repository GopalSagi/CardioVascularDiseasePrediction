import unittest

import numpy as np

from baseline import FEATURES, NUM, features, split, synthetic, train_model


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.df = synthetic()

    def test_transitive_groups_and_conflicts(self):
        # Row 0 shares an ID with 1 and a profile with 400.
        self.df.loc[1, "patientid"] = 0
        self.df.loc[400, "patientid"] = 999
        self.df.loc[400, "target"] = 1 - self.df.loc[0, "target"]
        x, y, a, b, audit = split(self.df)
        self.assertEqual(audit["conflicting_profiles"], 1)
        self.assertEqual(audit["groups"], 399)
        self.assertTrue(set(a).isdisjoint(b))
        self.assertEqual(len(a) + len(b), len(x))
        for keys in [self.df.patientid, x.groupby(FEATURES).ngroup()]:
            self.assertTrue(set(keys.iloc[a]).isdisjoint(keys.iloc[b]))
        for side in (a, b):
            self.assertEqual(set(y.iloc[side]), {0, 1})

    def test_schema(self):
        for bad in (self.df, self.df[FEATURES[:-1]], self.df[FEATURES].assign(age=np.nan)):
            with self.assertRaises(ValueError):
                features(bad)

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            split(self.df.assign(target=1))

    def test_train_only_scaling(self):
        model, report = train_model(self.df)
        x, _, a, _, audit = split(self.df)
        scaler = model[0].named_transformers_["numeric"]
        np.testing.assert_allclose(scaler.mean_, x.iloc[a][NUM].mean())
        self.assertEqual(list(model.feature_names_in_), FEATURES)
        self.assertEqual(audit["duplicate_rows"], 20)
        self.assertEqual(report["prior"]["roc_auc"], 0.5)
        self.assertGreater(report["logistic"]["roc_auc"], 0.75)


if __name__ == "__main__":
    unittest.main()
