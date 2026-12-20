import os
from flask import Flask, jsonify, request, send_from_directory
from model import model_train, model_predict, MODEL_VERSION

app = Flask(__name__)


@app.route("/")
def index():
    return jsonify({
        "service": "AAVAIL Revenue Forecasting API",
        "model_version": MODEL_VERSION,
        "endpoints": {
            "train": "/train?mode=prod|test",
            "predict": "/predict?country=all&year=2019&month=01&day=05",
            "logs": "/logs/<filename>"
        }
    })


@app.route("/train", methods=["GET", "POST"])
def train():
    mode = request.args.get("mode", "prod")
    test = mode.lower() == "test"
    try:
        results = model_train(data_dir="cs-train", test=test)
        return jsonify({"status": "success", "results": results})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST" and request.is_json:
        data = request.get_json()
        country = data.get("country", "all")
        year = data.get("year")
        month = data.get("month")
        day = data.get("day")
    else:
        country = request.args.get("country", "all")
        year = request.args.get("year")
        month = request.args.get("month")
        day = request.args.get("day")

    if not all([country, year, month, day]):
        return jsonify({"status": "error", "message": "Required parameters: country, year, month, day"}), 400

    try:
        result = model_predict(country, year, month, day)
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/logs/<filename>", methods=["GET"])
def logs(filename):
    log_dir = os.path.abspath("logs")
    return send_from_directory(log_dir, filename)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8080))
    app.run(host=host, port=port, debug=False)
