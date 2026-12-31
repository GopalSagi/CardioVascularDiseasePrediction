import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from api import create_app
from baseline import features, synthetic, train_model


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name) / "simulation.joblib"
        cls.model, _ = train_model(synthetic())
        joblib.dump(("synthetic", cls.model), cls.path)
        cls.sample = json.loads(Path(__file__).with_name("example.json").read_text())

    def test_loaded_score(self):
        expected = self.model.predict_proba(features(pd.DataFrame([self.sample])))[0, 1]
        with TestClient(create_app(self.path)) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ready", "source": "synthetic"})
            response = client.post("/predict", json=self.sample)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["source"], "synthetic")
            self.assertAlmostEqual(response.json()["class_1_score"], expected)

    def test_invalid_requests(self):
        with TestClient(create_app(self.path)) as client:
            for patch in ({"gender": True}, {"slope": 3}, {"age": "1"},
                          {"age": 11}, {"target": 0}, {"chestpain": 1.2}):
                with self.subTest(patch=patch):
                    result = client.post("/predict", json=self.sample | patch)
                    self.assertEqual(result.status_code, 422)
            for body in ("{}", "{", json.dumps(self.sample).replace("0.4", "NaN")):
                result = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
                self.assertEqual(result.status_code, 422)

    def test_refuses_csv_artifact(self):
        path = self.path.with_name("csv.joblib")
        joblib.dump(("csv", self.model), path)
        with self.assertRaisesRegex(ValueError, "synthetic baseline"):
            with TestClient(create_app(path)):
                self.fail("Unexpected startup")
