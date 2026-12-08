"""Automated tests for IoT-IDS pipeline, models, alerting, and FastAPI server."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from iot_ids.alerting import WindowedAlertEngine
from iot_ids.dataset import generate_synthetic_iot_dataset, load_public_csv
from iot_ids.entrypoint import ensure_bundle_ready
from iot_ids.features import FLOW_FEATURES, extract_feature_matrix
from iot_ids.models import compute_fpr
from iot_ids.server import create_app
from iot_ids.traffic_simulator import run_localhost_simulation
from iot_ids.train import run_training


def test_feature_extraction_strips_identifiers_and_cleans_invalid():
    df = pd.DataFrame(
        [
            {
                "src_ip": "192.168.1.10",
                "dst_ip": "192.168.1.1",
                "flow_duration_ms": np.inf,
                "protocol": 6,
                "dst_port": 1883,
                "packet_rate": 12.5,
            }
        ]
    )
    X, cols = extract_feature_matrix(df, feature_columns=FLOW_FEATURES)
    assert "src_ip" not in cols
    assert "dst_ip" not in cols
    assert list(X.columns) == FLOW_FEATURES
    assert np.isfinite(X.to_numpy()).all()


def test_windowed_alert_suppresses_single_false_positive():
    engine = WindowedAlertEngine(window_seconds=10.0, min_hits=3, cooldown_seconds=15.0)
    pred = {"is_attack": 1, "stage": "isolation_forest", "label": "Zero_Day_Anomaly", "rf_score": 0.1, "iso_score": 0.2}

    assert engine.process_flow("192.168.1.50", "192.168.1.1", pred, now=100.0) is None
    assert engine.process_flow("192.168.1.50", "192.168.1.1", pred, now=101.0) is None
    alert = engine.process_flow("192.168.1.50", "192.168.1.1", pred, now=102.0)
    assert alert is not None
    assert alert.hit_count == 3
    assert alert.severity == "MEDIUM"

    # Cooldown suppresses immediate duplicate alert
    assert engine.process_flow("192.168.1.50", "192.168.1.1", pred, now=103.0) is None


def test_end_to_end_training_and_benchmark(tmp_path: Path):
    bundle_path = tmp_path / "ids_bundle.joblib"
    reports_dir = tmp_path / "reports"

    summary = run_training(
        n_samples=3_000,
        target_fpr=0.02,
        zero_day_class="Mirai_Botnet",
        bundle_out=bundle_path,
        reports_dir=reports_dir,
        random_state=42,
    )

    assert bundle_path.exists()
    assert (reports_dir / "evaluation_report.json").exists()
    assert (reports_dir / "evaluation_report.md").exists()
    assert (reports_dir / "model_comparison.png").exists()

    by_model = {r["model"]: r for r in summary["results"]}
    assert by_model["Random Forest"]["false_positive_rate"] <= 0.05
    assert by_model["Random Forest"]["f1_score"] > 0.70
    assert by_model["Hybrid (RF + IF)"]["f1_score"] >= by_model["Random Forest"]["f1_score"] - 0.02
    assert by_model["Hybrid (RF + IF)"]["zero_day_recall"] >= by_model["Random Forest"]["zero_day_recall"]


def test_public_csv_loader(tmp_path: Path):
    df = generate_synthetic_iot_dataset(n_samples=200, random_state=7)
    csv_file = tmp_path / "sample_iot.csv"
    df.drop(columns=["is_attack"]).rename(columns={"attack_type": "label"}).to_csv(
        csv_file, index=False
    )

    loaded = load_public_csv(csv_file)
    assert "is_attack" in loaded.columns
    assert set(loaded["is_attack"].unique()).issubset({0, 1})


def test_localhost_simulation_and_dashboard_api(tmp_path: Path):
    bundle_path = tmp_path / "ids_bundle.joblib"
    run_training(
        n_samples=2_500,
        target_fpr=0.02,
        bundle_out=bundle_path,
        reports_dir=tmp_path / "reports",
    )

    sim_res = run_localhost_simulation(str(bundle_path))
    by_name = {s["scenario"]: s for s in sim_res["scenarios"]}
    assert by_name["Normal_IoT_Telemetry"]["alerts_triggered"] == 0
    assert by_name["Fake_Port_Scan"]["flows_flagged"] >= 3
    assert by_name["Fake_Traffic_Flood"]["flows_flagged"] >= 3

    app = create_app(bundle_path)
    client = TestClient(app)

    html = client.get("/").text
    assert "lastIndexOf('\\n')" in html
    assert client.get("/api/health").json()["bundle_exists"] is True

    benign_res = client.post("/api/simulate/benign_telemetry?count=4")
    assert benign_res.status_code == 200
    assert benign_res.json()["new_alerts"] == []

    attack_res = client.post("/api/simulate/ddos_flood?count=5")
    assert attack_res.status_code == 200
    assert len(attack_res.json()["new_alerts"]) >= 1

    stats = client.get("/api/stats").json()
    assert stats["total_flows"] == 9
    assert stats["active_alerts"] >= 1

    # Verify CSV upload scoring endpoint
    csv_header = "src_ip,dst_ip," + ",".join(FLOW_FEATURES)
    benign_row = "192.168.1.14,192.168.1.1,1250,6,1883,9,7,850,520,12.8,1096,94.4,19,74.2,138,32,1,8,0,1,4,1.28"
    attack_row = "192.168.1.245,192.168.1.1,210,6,80,750,0,40500,0,3571,192857,54,2.5,0,0.3,0.1,740,0,0,0,0,750"
    csv_text = "\n".join([csv_header, benign_row, attack_row, attack_row, attack_row])
    csv_res = client.post("/api/score-csv", json={"csv_text": csv_text, "max_rows": 50})
    assert csv_res.status_code == 200
    csv_data = csv_res.json()
    assert csv_data["rows_processed"] == 4
    assert csv_data["benign_count"] == 1
    assert csv_data["flagged_count"] == 3
    assert len(csv_data["new_alerts"]) == 1

    bad_csv_res = client.post("/api/score-csv", json={"csv_text": "   "})
    assert bad_csv_res.status_code == 400


def test_compute_fpr():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 0, 1, 0])
    assert compute_fpr(y_true, y_pred) == 0.25


def test_entrypoint_auto_trains_when_bundle_missing(tmp_path: Path):
    bundle_path = tmp_path / "models" / "ids_bundle.joblib"
    reports_dir = tmp_path / "reports"
    assert not bundle_path.exists()

    resolved = ensure_bundle_ready(bundle_path=bundle_path, reports_dir=reports_dir)
    assert resolved == bundle_path
    assert bundle_path.exists()
    assert (reports_dir / "evaluation_report.json").exists()

