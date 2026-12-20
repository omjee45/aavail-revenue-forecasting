import os
import unittest
from logger import update_train_log, update_predict_log, LOG_DIR


class LoggerTest(unittest.TestCase):
    def test_train_log_created(self):
        update_train_log("all", ("2018-01-01", "2018-12-31"), {"rmse": 100.0}, "00:00:01", 0.1, "test", test=True)
        self.assertTrue(os.path.exists(os.path.join(LOG_DIR, "train-test.log")))

    def test_predict_log_created(self):
        update_predict_log("all", [1000.0], None, "2019-01-05", "00:00:01", 0.1, test=True)
        self.assertTrue(os.path.exists(os.path.join(LOG_DIR, "predict-test.log")))
