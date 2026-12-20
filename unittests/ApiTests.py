import unittest
from app import app


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_index(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("AAVAIL", resp.get_data(as_text=True))

    def test_predict_missing_params(self):
        resp = self.client.get("/predict")
        self.assertEqual(resp.status_code, 400)
