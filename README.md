# IoT-IDS: ML-Based IoT Network Anomaly & Attack Detection

An industry-structured Machine Learning Intrusion Detection System (IDS) for IoT networks that benchmarks **Random Forest** (supervised) against **Isolation Forest** (unsupervised), tunes thresholds to minimize **False Positive Rate (FPR)**, and recommends a **Two-Stage Hybrid (RF + IF)** architecture for continuous real-world IoT gateway monitoring.

---

## Features
- **Public Dataset Support + Built-in IoT Traffic Benchmark**: Load public CSV datasets (e.g., `CICIoT2023`, `TON_IoT`, `BoT-IoT`) or run immediately with the built-in realistic IoT flow generator (including tricky benign firmware bursts).
- **Zero-Day Attack Holdout Evaluation**: Holds out an unseen attack family (`Mirai_Botnet`) during training to objectively show where Isolation Forest complements Random Forest.
- **False-Positive Minimization**:
  1. Validation-calibrated probability/anomaly score thresholds targeting `FPR <= 1%`.
  2. `WindowedAlertEngine` requiring multiple flagged flows from a source IP within a sliding time window before triggering an alert.
- **Two-Stage Hybrid Engine**:
  - **Stage 1 (Random Forest)**: High-precision detection of known attacks.
  - **Stage 2 (Isolation Forest)**: Inspects traffic cleared by Stage 1 to catch unknown/zero-day anomalies.
- **Live Localhost Network Test & Web Dashboard**: Includes a real `127.0.0.1` TCP traffic simulator and a FastAPI interactive live dashboard.

---

## Quickstart

### 1. Activate Environment
```bash
cd /Users/ninadmande/.gemini/antigravity/scratch/iot-ids
source .venv/bin/activate
export PYTHONPATH=src
```

### 2. Train & Compare Models
Run with the built-in IoT benchmark dataset:
```bash
python -m iot_ids.train
```
Or point to your own public IoT dataset CSV / split folder (e.g., `CICIOT23`):
```bash
python -m iot_ids.train --dataset-dir /path/to/CICIOT23 --train-rows 200000 --val-rows 50000 --test-rows 80000
```
*(Or a single CSV file with `--csv path/to/file.csv --label-col label`.)*

This outputs:
- `models/ids_bundle.joblib` (trained RF, IF, Hybrid + feature schema)
- `reports/evaluation_report.md` & `reports/evaluation_report.json`
- `reports/model_comparison.png`

### Benchmark Results (CICIoT2023, 80,000 Test Flows, `Mirai-greeth_flood` Held Out as Zero-Day)

| Model | Accuracy | Precision | Recall | F1-Score | False Positive Rate | Zero-Day Recall | Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | 99.53% | 99.98% | 99.54% | 99.76% | 0.68% | 100.0% | 0.0005 ms/flow |
| **Isolation Forest** | 97.64% | 99.99% | 97.60% | 98.78% | 0.52% | 99.4% | 0.0031 ms/flow |
| **Hybrid (RF + IF)** | 99.54% | 99.98% | 99.54% | 99.76% | 0.68% | 100.0% | 0.0035 ms/flow |

![Model Comparison](reports/model_comparison.png)

### 3. Test With Real Localhost TCP Traffic
Spins up a harmless local server on `127.0.0.1`, sends normal IoT telemetry + fake port scan + fake flood packets, and scores them live:
```bash
python -m iot_ids.traffic_simulator
```

### 4. Launch the Live Monitoring Dashboard
```bash
uvicorn iot_ids.server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser and click the buttons to send normal traffic, tricky firmware bursts, or simulated attacks and watch the alerts update in real time.

### 5. Run Automated Tests
```bash
pytest
```

### 6. Docker Deployment (Recommended)

Build and start the IoT-IDS server & dashboard (automatically trains the model bundle on first boot if not already present in the volume):
```bash
docker compose up --build -d
```
Open `http://127.0.0.1:8000` in your browser.

To run the test suite and live TCP traffic simulator inside Docker:
```bash
docker compose --profile test run --rm iot-ids-test
```

To train using a public IoT dataset CSV inside Docker, place your CSV in `./data/`, set `IOT_IDS_CSV=/app/data/your_file.csv` and `RETRAIN_ON_START=true` in `docker-compose.yml`, then run:
```bash
docker compose up --build -d
```
