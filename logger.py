import csv
import os
import time
import uuid
from datetime import date

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)


def _write_log(log_file, header, row):
    file_exists = os.path.exists(log_file)
    with open(log_file, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)


def update_train_log(tag, date_range, eval_test, runtime, model_version, model_version_note, test=False):
    today = date.today()
    prefix = "train-test" if test else f"train-{today.year}-{today.month:02d}"
    log_file = os.path.join(LOG_DIR, f"{prefix}.log")

    header = ["unique_id", "timestamp", "x_shape", "eval_test", "model_version", "model_version_note", "runtime"]
    row = [uuid.uuid4(), int(time.time()), str(date_range), str(eval_test), model_version, model_version_note, runtime]
    _write_log(log_file, header, row)


def update_predict_log(country, y_pred, y_proba, target_date, runtime, model_version, test=False):
    today = date.today()
    prefix = "predict-test" if test else f"predict-{today.year}-{today.month:02d}"
    log_file = os.path.join(LOG_DIR, f"{prefix}.log")

    header = ["unique_id", "timestamp", "country", "y_pred", "y_proba", "target_date", "model_version", "runtime"]
    row = [uuid.uuid4(), int(time.time()), country, str(y_pred), str(y_proba), target_date, model_version, runtime]
    _write_log(log_file, header, row)
