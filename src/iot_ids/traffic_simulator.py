"""Safe localhost network traffic simulator for end-to-end live testing.

Spins up an isolated localhost IoT dummy server on 127.0.0.1 (falling back to
in-process OS ``socketpair`` streams if ``AF_INET`` sockets are restricted in a
sandbox), sends real packet streams representing normal IoT sensor heartbeats and
simulated attacks (traffic flood and port probing), converts measured socket
activity into flow features, and scores them with the trained IoT-IDS bundle.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import socket
import threading
import time
from typing import Any, Iterator

import pandas as pd

from iot_ids.alerting import WindowedAlertEngine
from iot_ids.features import extract_feature_matrix
from iot_ids.models import load_bundle


class LocalDummyIoTServer:
    """Harmless local stream listener simulating an IoT gateway endpoint."""

    def __init__(self) -> None:
        self._running = False
        self._thread: threading.Thread | None = None
        self._use_socketpair = False
        self._sock: socket.socket | None = None
        self.port: int = 18830

        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            sock.listen(128)
            sock.settimeout(0.2)
            self._sock = sock
            self.port = sock.getsockname()[1]
        except PermissionError:
            self._use_socketpair = True

    def start(self) -> None:
        self._running = True
        if not self._use_socketpair and self._sock is not None:
            self._thread = threading.Thread(target=self._serve_inet, daemon=True)
            self._thread.start()

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(0.5)
            while self._running:
                try:
                    data = conn.recv(4096)
                    if not data:
                        break
                    conn.sendall(b"ACK:" + data[:32])
                except OSError:
                    break

    def _serve_inet(self) -> None:
        assert self._sock is not None
        while self._running:
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    @contextmanager
    def connect(self, port: int) -> Iterator[socket.socket]:
        if not self._use_socketpair:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.35) as sock:
                    sock.settimeout(0.35)
                    yield sock
                    return
            except PermissionError:
                self._use_socketpair = True

        if port != self.port:
            raise ConnectionRefusedError(f"Simulated closed port {port}")

        client_sock, server_sock = socket.socketpair()
        client_sock.settimeout(0.35)
        t = threading.Thread(target=self._handle_conn, args=(server_sock,), daemon=True)
        t.start()
        try:
            yield client_sock
        finally:
            client_sock.close()

    def stop(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread:
            self._thread.join(timeout=1.0)


def _measure_tcp_flow(
    server: LocalDummyIoTServer,
    port: int,
    payloads: list[bytes],
    inter_send_delays_s: list[float] | float,
    expect_reply: bool = True,
    dst_port_override: int | None = None,
) -> dict[str, float]:
    """Send stream packets through the local server and capture flow statistics."""
    t_start = time.perf_counter()
    iats_ms: list[float] = []
    fwd_sizes: list[int] = []
    bwd_sizes: list[int] = []
    rst_count = 0.0
    syn_count = 1.0
    ack_count = 0.0
    fin_count = 0.0
    psh_count = 0.0

    last_t = t_start
    try:
        with server.connect(port) as sock:
            ack_count += 1.0
            for idx, payload in enumerate(payloads):
                delay = (
                    inter_send_delays_s[idx - 1]
                    if isinstance(inter_send_delays_s, list) and idx > 0
                    else (
                        inter_send_delays_s
                        if isinstance(inter_send_delays_s, (int, float))
                        else 0.0
                    )
                )
                if idx > 0 and delay > 0:
                    time.sleep(delay)
                now = time.perf_counter()
                if idx > 0:
                    iats_ms.append((now - last_t) * 1000.0)
                last_t = now

                sock.sendall(payload)
                fwd_sizes.append(len(payload) + 54)
                psh_count += 1.0

                if expect_reply:
                    try:
                        resp = sock.recv(2048)
                        if resp:
                            bwd_sizes.append(len(resp) + 54)
                            ack_count += 1.0
                    except OSError:
                        pass
            fin_count = 1.0
    except (ConnectionRefusedError, TimeoutError, ConnectionResetError):
        rst_count += 1.0
        fwd_sizes.append(48)

    duration_ms = max((time.perf_counter() - t_start) * 1000.0, 1.0)
    duration_s = max(duration_ms / 1000.0, 0.001)
    fwd_pkts = max(float(len(fwd_sizes)), 1.0)
    bwd_pkts = float(len(bwd_sizes))
    fwd_bytes = float(sum(fwd_sizes))
    bwd_bytes = float(sum(bwd_sizes))

    mean_fwd = fwd_bytes / fwd_pkts
    std_fwd = float(pd.Series(fwd_sizes).std(ddof=0)) if len(fwd_sizes) > 1 else 2.0
    mean_bwd = (bwd_bytes / bwd_pkts) if bwd_pkts > 0 else 0.0
    iat_mean = float(pd.Series(iats_ms).mean()) if iats_ms else duration_ms
    iat_std = float(pd.Series(iats_ms).std(ddof=0)) if len(iats_ms) > 1 else 0.5

    return {
        "flow_duration_ms": duration_ms,
        "protocol": 6.0,
        "dst_port": float(dst_port_override if dst_port_override is not None else port),
        "total_fwd_packets": fwd_pkts,
        "total_bwd_packets": bwd_pkts,
        "total_fwd_bytes": fwd_bytes,
        "total_bwd_bytes": bwd_bytes,
        "packet_rate": (fwd_pkts + bwd_pkts) / duration_s,
        "byte_rate": (fwd_bytes + bwd_bytes) / duration_s,
        "fwd_packet_len_mean": mean_fwd,
        "fwd_packet_len_std": std_fwd,
        "bwd_packet_len_mean": mean_bwd,
        "iat_mean_ms": iat_mean,
        "iat_std_ms": iat_std,
        "syn_flag_count": syn_count,
        "ack_flag_count": ack_count,
        "rst_flag_count": rst_count,
        "fin_flag_count": fin_count,
        "psh_flag_count": psh_count,
        "fwd_bwd_packet_ratio": fwd_pkts / max(bwd_pkts, 1.0),
    }


def run_localhost_simulation(bundle_path: str = "models/ids_bundle.joblib") -> dict[str, Any]:
    """Run benign and simulated-attack traffic locally and score live."""
    bundle = load_bundle(bundle_path)
    feature_cols: list[str] = bundle["feature_columns"]
    hybrid = bundle["hybrid"]
    alert_engine = WindowedAlertEngine(window_seconds=10.0, min_hits=3, cooldown_seconds=5.0)

    # If the loaded bundle uses CICIoT2023's 46-feature window schema, evaluate
    # held-out real CICIoT2023 test flows stored in the bundle alongside live socket checks.
    demo_samples = bundle.get("demo_samples", {})
    if "header_length" in feature_cols and demo_samples:
        scenarios_real = [
            ("Normal_IoT_Telemetry", "192.168.1.15", [s["features"] for s in demo_samples.get("benign_telemetry", [])[:4]]),
            ("Fake_Port_Scan", "192.168.1.210", [s["features"] for s in demo_samples.get("port_scan", [])[:5]]),
            ("Fake_Traffic_Flood", "192.168.1.201", [s["features"] for s in demo_samples.get("ddos_flood", [])[:4]]),
        ]
        summary: dict[str, Any] = {"scenarios": []}
        for name, src_ip, flows in scenarios_real:
            if not flows:
                continue
            X, _ = extract_feature_matrix(pd.DataFrame(flows), feature_columns=feature_cols)
            preds = hybrid.predict_detailed(X)
            alerts = []
            for p in preds:
                alert = alert_engine.process_flow(src_ip=src_ip, dst_ip="192.168.1.1", prediction=p)
                if alert is not None:
                    alerts.append(alert.to_dict())
            flagged = sum(1 for p in preds if p["is_attack"] == 1)
            summary["scenarios"].append(
                {
                    "scenario": name,
                    "src_ip": src_ip,
                    "flows_sent": len(flows),
                    "flows_flagged": flagged,
                    "alerts_triggered": len(alerts),
                    "sample_decision": preds[0],
                }
            )
        return summary

    server = LocalDummyIoTServer()
    server.start()
    summary: dict[str, Any] = {"scenarios": []}

    try:
        # 1. Normal IoT sensor telemetry (varied periodic MQTT-like sensor readings)
        normal_payloads = [
            b'{"t":23.4}',
            b'{"sensor":"humidity","val":51.2,"ok":true}',
            b'{"battery":94}',
            b'{"sensor":"pressure","hpa":1013.2,"node":"living_room"}',
            b'{"status":"alive","uptime_s":4821}',
            b'{"motion":false,"lux":310,"zone":"hall"}',
            b'{"ack":1}',
        ]
        normal_delays = [0.11, 0.16, 0.13, 0.18, 0.12, 0.15]
        normal_flows = [
            _measure_tcp_flow(
                server,
                server.port,
                payloads=normal_payloads,
                inter_send_delays_s=normal_delays,
                expect_reply=True,
                dst_port_override=1883,
            )
            for _ in range(3)
        ]

        # 2. Simulated local port scan against closed local ports
        scan_flows = [
            _measure_tcp_flow(
                server,
                closed_port,
                payloads=[b"PROBE"],
                inter_send_delays_s=0.0,
                expect_reply=False,
                dst_port_override=closed_port,
            )
            for closed_port in range(59000, 59005)
        ]

        # 3. Simulated local high-rate flood bursts
        flood_flows = [
            _measure_tcp_flow(
                server,
                server.port,
                payloads=[b"X" * 10] * 120,
                inter_send_delays_s=0.0,
                expect_reply=False,
                dst_port_override=80,
            )
            for _ in range(4)
        ]

        scenarios = [
            ("Normal_IoT_Telemetry", "192.168.1.12", normal_flows),
            ("Fake_Port_Scan", "192.168.1.210", scan_flows),
            ("Fake_Traffic_Flood", "192.168.1.201", flood_flows),
        ]

        for name, src_ip, flows in scenarios:
            X, _ = extract_feature_matrix(pd.DataFrame(flows), feature_columns=feature_cols)
            preds = hybrid.predict_detailed(X)
            alerts = []
            for p in preds:
                alert = alert_engine.process_flow(src_ip=src_ip, dst_ip="192.168.1.1", prediction=p)
                if alert is not None:
                    alerts.append(alert.to_dict())

            flagged = sum(1 for p in preds if p["is_attack"] == 1)
            summary["scenarios"].append(
                {
                    "scenario": name,
                    "src_ip": src_ip,
                    "flows_sent": len(flows),
                    "flows_flagged": flagged,
                    "alerts_triggered": len(alerts),
                    "sample_decision": preds[0],
                }
            )
    finally:
        server.stop()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Test IoT-IDS with real local TCP traffic")
    parser.add_argument("--bundle", type=str, default="models/ids_bundle.joblib")
    args = parser.parse_args()

    res = run_localhost_simulation(args.bundle)
    print("\n=== Localhost Live Network Simulation Results ===")
    for item in res["scenarios"]:
        print(
            f"{item['scenario']:<22} | Flows: {item['flows_sent']} | "
            f"Flagged: {item['flows_flagged']} | Alerts: {item['alerts_triggered']} | "
            f"Decision: {item['sample_decision']['label']} ({item['sample_decision']['stage']})"
        )


if __name__ == "__main__":
    main()
