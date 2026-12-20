# AAVAIL Monthly Revenue Forecasting Capstone

End-to-end machine learning workflow for predicting 30-day revenue across countries for AAVAIL, built for the **IBM AI Enterprise Workflow Capstone**.

## Project Structure

```
.
├── app.py                  # Flask REST API (/train, /predict, /logs)
├── cslib.py                # Data ingestion & time-series feature engineering
├── model.py                # Model training, persistence, and prediction pipeline
├── logger.py               # Training and prediction logging utilities
├── Dockerfile              # Container definition for deployment
├── requirements.txt        # Python dependencies
├── run-tests.py            # Master test runner
├── unittests/
│   ├── __init__.py
│   ├── ApiTests.py         # Flask API endpoint tests
│   ├── LoggerTests.py      # Logging verification tests
│   └── ModelTests.py       # Model training & prediction tests
├── cs-train/               # Place AAVAIL JSON invoice training files here
├── models/                 # Saved trained model artifacts (.joblib)
└── logs/                   # Generated train and predict CSV logs
```

## Quick Start

### 1. Local Setup
```bash
pip install -r requirements.txt
python app.py
```
The API runs on `http://localhost:8080`.

### 2. API Endpoints
- **`GET /`** – Health check / landing message
- **`GET /train`** – Train models on `cs-train/` JSON data (use `?mode=test` for test mode)
- **`GET /predict?country=united_kingdom&year=2019&month=01&day=05`** – Predict next 30-day revenue (`country=all` for aggregate)
- **`GET /logs/<filename>`** – Download training or prediction log files

### 3. Run Unit Tests
```bash
python run-tests.py
```

### 4. Docker Deployment
```bash
docker build -t aavail-capstone .
docker run -p 8080:8080 aavail-capstone
```
