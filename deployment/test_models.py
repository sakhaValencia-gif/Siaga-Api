"""Run with python deployment/test_models.py from the repository root."""
import csv
import unittest
from unittest.mock import patch

import app


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.day = "2023-10-03"
        self.rows = app.by_date[self.day]

    def test_history(self):
        for path in ("harian", "prediksi"):
            response = self.client.get(f"/api/{path}?tanggal={self.day}")
            self.assertEqual(response.status_code, 200)
            rows = response.get_json()["hasil"]
            self.assertEqual(len(rows), 14)
            for r in rows:
                self.assertEqual(sum(r["suara_pohon"].values()), 100)
                for field in ("risiko", "xgboost", "aktual_historis"):
                    self.assertIn(r[field], app.model.meta["classes"])

    def test_same_inputs(self):
        data = {"hasil": [{"cuaca": {k: float(row[k]) for k in app.model.features}}
                          for row in self.rows]}
        expected = self.client.get("/api/prediksi?tanggal="+self.day).get_json()["hasil"]
        for source, endpoint in (("latest", "terkini"), ("calculate", "harian?tanggal=2025-01-01")):
            with patch.object(app, source, return_value=data) as fetch:
                result = self.client.get("/api/"+endpoint).get_json()["hasil"]
                fetch.assert_called_once()
                self.assertEqual([r["xgboost"] for r in result], [r["xgboost"] for r in expected])
                self.assertNotIn("xgboost", data["hasil"][0])


if __name__ == "__main__":
    unittest.main()
