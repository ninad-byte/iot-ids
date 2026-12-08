"""FastAPI real-time IoT-IDS monitoring server and live interactive dashboard."""

from __future__ import annotations

from collections import deque
import io
import os
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
import pandas as pd
from pydantic import BaseModel, Field

from iot_ids.alerting import WindowedAlertEngine
from iot_ids.dataset import (
    _gen_benign_burst,
    _gen_benign_telemetry,
    _gen_brute_force,
    _gen_ddos_syn_flood,
    _gen_mirai_botnet,
    _gen_port_scan,
)
from iot_ids.features import extract_feature_matrix, normalize_column_names
from iot_ids.models import load_bundle

import numpy as np


class FlowPayload(BaseModel):
    src_ip: str = Field(default="192.168.1.50")
    dst_ip: str = Field(default="192.168.1.1")
    features: dict[str, float]


class BatchFlowPayload(BaseModel):
    flows: list[FlowPayload]


class CsvPayload(BaseModel):
    csv_text: str
    max_rows: int = Field(default=200, ge=1, le=500)


class MonitorState:
    def __init__(self, bundle_path: str | Path) -> None:
        self.bundle_path = Path(bundle_path)
        self.bundle: dict[str, Any] | None = None
        self.alert_engine = WindowedAlertEngine(window_seconds=10.0, min_hits=3, cooldown_seconds=8.0)
        self.recent_flows: deque[dict[str, Any]] = deque(maxlen=60)
        self.alerts: deque[dict[str, Any]] = deque(maxlen=40)
        self.total_flows = 0
        self.flagged_flows = 0
        self.benign_flows = 0
        self.rng = np.random.default_rng(123)

    def ensure_loaded(self) -> dict[str, Any]:
        if self.bundle is None:
            if not self.bundle_path.exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Model bundle not found at {self.bundle_path}. Run training first.",
                )
            self.bundle = load_bundle(self.bundle_path)
        return self.bundle

    def reset(self) -> None:
        self.alert_engine = WindowedAlertEngine(window_seconds=10.0, min_hits=3, cooldown_seconds=8.0)
        self.recent_flows.clear()
        self.alerts.clear()
        self.total_flows = 0
        self.flagged_flows = 0
        self.benign_flows = 0

    def score_flows(self, flows: list[FlowPayload]) -> dict[str, Any]:
        bundle = self.ensure_loaded()
        feature_cols: list[str] = bundle["feature_columns"]
        hybrid = bundle["hybrid"]

        rows = [f.features for f in flows]
        X, _ = extract_feature_matrix(pd.DataFrame(rows), feature_columns=feature_cols)
        predictions = hybrid.predict_detailed(X)

        scored = []
        new_alerts = []
        now = time.time()

        for flow_meta, pred in zip(flows, predictions):
            self.total_flows += 1
            if pred["is_attack"] == 1:
                self.flagged_flows += 1
            else:
                self.benign_flows += 1

            alert = self.alert_engine.process_flow(
                src_ip=flow_meta.src_ip,
                dst_ip=flow_meta.dst_ip,
                prediction=pred,
                now=now,
            )
            if alert is not None:
                alert_dict = alert.to_dict()
                self.alerts.appendleft(alert_dict)
                new_alerts.append(alert_dict)

            entry = {
                "timestamp": round(now, 3),
                "src_ip": flow_meta.src_ip,
                "dst_ip": flow_meta.dst_ip,
                "packet_rate": round(float(flow_meta.features.get("packet_rate", 0.0)), 1),
                "dst_port": int(flow_meta.features.get("dst_port", 0)),
                **pred,
            }
            self.recent_flows.appendleft(entry)
            scored.append(entry)

        return {"scored": scored, "new_alerts": new_alerts}


def create_app(bundle_path: str | Path | None = None) -> FastAPI:
    default_bundle = Path(__file__).resolve().parents[2] / "models" / "ids_bundle.joblib"
    resolved = Path(bundle_path or os.environ.get("IOT_IDS_BUNDLE", default_bundle))
    state = MonitorState(resolved)
    app = FastAPI(title="IoT-IDS Real-Time Monitor", version="1.0.0")
    app.state.monitor = state

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return DASHBOARD_HTML

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "bundle_exists": state.bundle_path.exists()}

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        meta = state.ensure_loaded().get("metadata", {}) if state.bundle_path.exists() else {}
        return {
            "total_flows": state.total_flows,
            "benign_flows": state.benign_flows,
            "flagged_flows": state.flagged_flows,
            "active_alerts": len(state.alerts),
            "alerts": list(state.alerts),
            "recent_flows": list(state.recent_flows),
            "metadata": meta,
        }

    @app.post("/api/score")
    def score_batch(payload: BatchFlowPayload) -> dict[str, Any]:
        return state.score_flows(payload.flows)

    @app.post("/api/score-csv")
    def score_csv(payload: CsvPayload) -> dict[str, Any]:
        if not payload.csv_text.strip():
            raise HTTPException(status_code=400, detail="CSV content is empty.")
        try:
            df = pd.read_csv(io.StringIO(payload.csv_text), nrows=payload.max_rows)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

        if df.empty:
            raise HTTPException(status_code=400, detail="CSV contains no data rows.")

        norm_df = normalize_column_names(df)
        feature_cols = state.ensure_loaded()["feature_columns"]
        X, _ = extract_feature_matrix(norm_df, feature_columns=feature_cols)

        flows: list[FlowPayload] = []
        for pos, (_, row) in enumerate(X.iterrows()):
            raw_row = norm_df.iloc[pos]
            src_ip = str(raw_row["src_ip"]) if "src_ip" in norm_df.columns and pd.notna(raw_row["src_ip"]) else "csv-upload"
            dst_ip = str(raw_row["dst_ip"]) if "dst_ip" in norm_df.columns and pd.notna(raw_row["dst_ip"]) else "192.168.1.1"
            flows.append(
                FlowPayload(
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    features={c: float(row[c]) for c in feature_cols},
                )
            )

        res = state.score_flows(flows)
        flagged_count = sum(1 for item in res["scored"] if item["is_attack"] == 1)
        return {
            "rows_processed": len(flows),
            "benign_count": len(flows) - flagged_count,
            "flagged_count": flagged_count,
            **res,
        }

    @app.post("/api/simulate/{scenario}")
    def simulate(scenario: str, count: int = 5) -> dict[str, Any]:
        generators = {
            "benign_telemetry": _gen_benign_telemetry,
            "benign_burst": _gen_benign_burst,
            "ddos_flood": _gen_ddos_syn_flood,
            "port_scan": _gen_port_scan,
            "brute_force": _gen_brute_force,
            "zero_day_mirai": _gen_mirai_botnet,
        }
        if scenario not in generators:
            raise HTTPException(status_code=404, detail=f"Unknown scenario '{scenario}'")

        count = max(1, min(count, 50))
        bundle = state.ensure_loaded()
        demo_samples = bundle.get("demo_samples", {})

        # Prefer real held-out samples from the trained dataset when available
        if scenario in demo_samples and demo_samples[scenario]:
            pool = demo_samples[scenario]
            picked = [pool[int(idx)] for idx in state.rng.integers(0, len(pool), size=count)]
            flows = [
                FlowPayload(src_ip=s["src_ip"], dst_ip=s["dst_ip"], features=s["features"])
                for s in picked
            ]
            return state.score_flows(flows)

        df = generators[scenario](state.rng, count)
        feature_cols = bundle["feature_columns"]
        flows = []
        for _, row in df.iterrows():
            feats = {c: float(row[c]) for c in feature_cols if c in row}
            flows.append(
                FlowPayload(src_ip=str(row["src_ip"]), dst_ip=str(row["dst_ip"]), features=feats)
            )
        return state.score_flows(flows)

    @app.get("/api/sample-csv")
    def sample_csv() -> Response:
        bundle = state.ensure_loaded()
        feature_cols = bundle["feature_columns"]
        demo_samples = bundle.get("demo_samples", {})
        rows: list[dict[str, Any]] = []
        for key in ("benign_telemetry", "ddos_flood", "port_scan", "zero_day_mirai"):
            for item in demo_samples.get(key, [])[:2]:
                rows.append({"src_ip": item["src_ip"], "dst_ip": item["dst_ip"], **item["features"]})

        if not rows:
            df = pd.concat(
                [_gen_benign_telemetry(state.rng, 2), _gen_ddos_syn_flood(state.rng, 3)],
                ignore_index=True,
            )
            csv_data = df[["src_ip", "dst_ip", *feature_cols]].to_csv(index=False)
        else:
            csv_data = pd.DataFrame(rows)[["src_ip", "dst_ip", *feature_cols]].to_csv(index=False)

        return Response(
            content=csv_data,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=sample_iot_flows.csv"},
        )

    @app.post("/api/reset")
    def reset() -> dict[str, str]:
        state.reset()
        return {"status": "reset"}

    return app


app = create_app()


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>IoT-IDS Live Network Monitor</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8; --green: #22c55e; --red: #ef4444; --amber: #f59e0b; --blue: #3b82f6; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; }
    .container { max-width: 1120px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; }
    .subtitle { color: var(--muted); margin-bottom: 20px; }
    .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
    .card { background: var(--card); border-radius: 10px; padding: 16px; border: 1px solid #334155; }
    .stat-label { color: var(--muted); font-size: 0.85rem; }
    .stat-val { font-size: 1.8rem; font-weight: 700; margin-top: 6px; }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 20px; }
    button { border: none; border-radius: 8px; padding: 10px 14px; font-weight: 600; cursor: pointer; color: white; }
    .btn-green { background: #16a34a; }
    .btn-blue { background: #2563eb; }
    .btn-red { background: #dc2626; }
    .btn-amber { background: #d97706; }
    .btn-gray { background: #475569; }
    .panels { display: grid; grid-template-columns: 1fr 1.3fr; gap: 16px; margin-bottom: 20px; }
    .form-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }
    .field label { display: block; color: var(--muted); font-size: 0.75rem; margin-bottom: 4px; }
    .field input { width: 100%; box-sizing: border-box; background: #0f172a; color: var(--text); border: 1px solid #334155; border-radius: 6px; padding: 7px 9px; font-size: 0.85rem; }
    .result-box { margin-top: 10px; padding: 10px 12px; border-radius: 8px; background: #0f172a; border: 1px solid #334155; font-size: 0.85rem; display: none; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid #334155; }
    th { color: var(--muted); }
    .badge { padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
    .badge-ok { background: rgba(34,197,94,0.18); color: #4ade80; }
    .badge-rf { background: rgba(239,68,68,0.2); color: #f87171; }
    .badge-if { background: rgba(245,158,11,0.2); color: #fbbf24; }
  </style>
</head>
<body>
<div class="container">
  <h1>IoT Network Intrusion Detection Monitor</h1>
  <div class="subtitle">Two-Stage Hybrid Engine (Random Forest + Isolation Forest) with Windowed False-Positive Suppression</div>

  <div class="grid">
    <div class="card"><div class="stat-label">Total Flows Analyzed</div><div class="stat-val" id="totalFlows">0</div></div>
    <div class="card"><div class="stat-label">Benign Traffic</div><div class="stat-val" style="color:var(--green)" id="benignFlows">0</div></div>
    <div class="card"><div class="stat-label">Flagged Flows</div><div class="stat-val" style="color:var(--amber)" id="flaggedFlows">0</div></div>
    <div class="card"><div class="stat-label">Confirmed Alerts</div><div class="stat-val" style="color:var(--red)" id="activeAlerts">0</div></div>
  </div>

  <div class="card" style="margin-bottom: 20px;">
    <div class="stat-label" style="margin-bottom:10px;">Quick Simulation (5 flows per click)</div>
    <div class="controls" style="margin-bottom:0;">
      <button class="btn-green" onclick="sim('benign_telemetry')">Normal Sensor Traffic</button>
      <button class="btn-blue" onclick="sim('benign_burst')">Tricky Firmware Burst (Benign)</button>
      <button class="btn-red" onclick="sim('ddos_flood')">Fake SYN Flood Attack</button>
      <button class="btn-red" onclick="sim('port_scan')">Fake Port Scan</button>
      <button class="btn-red" onclick="sim('brute_force')">Fake Brute Force</button>
      <button class="btn-amber" onclick="sim('zero_day_mirai')">Zero-Day Mirai Botnet</button>
      <button class="btn-gray" onclick="resetState()">Reset</button>
    </div>
  </div>

  <div class="panels">
    <div class="card">
      <h3 style="margin-top:0">Test Custom Traffic Input</h3>
      <div class="form-grid">
        <div class="field"><label>Source IP</label><input id="c_src_ip" value="192.168.1.77" /></div>
        <div class="field"><label>Dst Port</label><input id="c_dst_port" type="number" value="1883" /></div>
        <div class="field"><label>Protocol (6=TCP,17=UDP)</label><input id="c_protocol" type="number" value="6" /></div>
        <div class="field"><label>Duration (ms)</label><input id="c_dur" type="number" step="0.1" value="1200" /></div>
        <div class="field"><label>Fwd Packets</label><input id="c_fwd_pkts" type="number" value="8" /></div>
        <div class="field"><label>Bwd Packets</label><input id="c_bwd_pkts" type="number" value="6" /></div>
        <div class="field"><label>Packet Rate (/s)</label><input id="c_pkt_rate" type="number" step="0.1" value="11.6" /></div>
        <div class="field"><label>Mean Pkt Size (B)</label><input id="c_pkt_len" type="number" step="0.1" value="95" /></div>
        <div class="field"><label>IAT Mean (ms)</label><input id="c_iat" type="number" step="0.1" value="140" /></div>
        <div class="field"><label>SYN Flags</label><input id="c_syn" type="number" value="1" /></div>
        <div class="field"><label>RST Flags</label><input id="c_rst" type="number" value="0" /></div>
        <div class="field"><label>ACK Flags</label><input id="c_ack" type="number" value="7" /></div>
      </div>
      <div class="controls" style="margin-bottom:0;">
        <button class="btn-gray" onclick="loadPreset('normal')">Load Normal Preset</button>
        <button class="btn-amber" onclick="loadPreset('attack')">Load Attack Preset</button>
        <button class="btn-blue" onclick="submitCustomFlow(1)">Analyze 1 Flow</button>
        <button class="btn-red" onclick="submitCustomFlow(3)">Send 3x (Test Alert)</button>
      </div>
      <div id="customResult" class="result-box"></div>
    </div>

    <div class="card">
      <h3 style="margin-top:0">Upload CSV Dataset / Flow Batch</h3>
      <p class="stat-label" style="margin-top:0;">Upload a CSV (up to 200 rows per batch) with network flow columns to score every row live.</p>
      <div style="margin-bottom:12px;">
        <input type="file" id="csvFile" accept=".csv" style="color:var(--muted);" />
      </div>
      <div class="controls" style="margin-bottom:0;">
        <button class="btn-blue" onclick="uploadCsv()">Analyze CSV File</button>
        <button class="btn-gray" onclick="downloadSampleCsv()">Download Sample CSV</button>
      </div>
      <div id="csvResult" class="result-box"></div>
    </div>
  </div>

  <div class="panels">
    <div class="card">
      <h3 style="margin-top:0">Confirmed Security Alerts</h3>
      <table>
        <thead><tr><th>Source IP</th><th>Type</th><th>Stage</th><th>Hits</th><th>Severity</th></tr></thead>
        <tbody id="alertsBody"></tbody>
      </table>
    </div>
    <div class="card">
      <h3 style="margin-top:0">Recent Scored Flows</h3>
      <table>
        <thead><tr><th>Source IP</th><th>Port</th><th>Pkt/s</th><th>RF</th><th>IF</th><th>Decision</th></tr></thead>
        <tbody id="flowsBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
function loadPreset(kind) {
  if (kind === 'normal') {
    document.getElementById('c_src_ip').value = '192.168.1.25';
    document.getElementById('c_dst_port').value = 1883;
    document.getElementById('c_protocol').value = 6;
    document.getElementById('c_dur').value = 1200;
    document.getElementById('c_fwd_pkts').value = 8;
    document.getElementById('c_bwd_pkts').value = 6;
    document.getElementById('c_pkt_rate').value = 11.6;
    document.getElementById('c_pkt_len').value = 95;
    document.getElementById('c_iat').value = 140;
    document.getElementById('c_syn').value = 1;
    document.getElementById('c_rst').value = 0;
    document.getElementById('c_ack').value = 7;
  } else {
    document.getElementById('c_src_ip').value = '192.168.1.240';
    document.getElementById('c_dst_port').value = 80;
    document.getElementById('c_protocol').value = 6;
    document.getElementById('c_dur').value = 220;
    document.getElementById('c_fwd_pkts').value = 700;
    document.getElementById('c_bwd_pkts').value = 0;
    document.getElementById('c_pkt_rate').value = 3180;
    document.getElementById('c_pkt_len').value = 54;
    document.getElementById('c_iat').value = 0.4;
    document.getElementById('c_syn').value = 690;
    document.getElementById('c_rst').value = 0;
    document.getElementById('c_ack').value = 0;
  }
}

async function submitCustomFlow(repeatCount) {
  const fwdPkts = parseFloat(document.getElementById('c_fwd_pkts').value) || 1;
  const bwdPkts = parseFloat(document.getElementById('c_bwd_pkts').value) || 0;
  const pktLen = parseFloat(document.getElementById('c_pkt_len').value) || 64;
  const durMs = Math.max(parseFloat(document.getElementById('c_dur').value) || 1, 1);
  const fwdBytes = fwdPkts * pktLen;
  const bwdBytes = bwdPkts * Math.max(pktLen * 0.8, 40);
  const flowObj = {
    src_ip: document.getElementById('c_src_ip').value || '192.168.1.77',
    dst_ip: '192.168.1.1',
    features: {
      flow_duration_ms: durMs,
      protocol: parseFloat(document.getElementById('c_protocol').value) || 6,
      dst_port: parseFloat(document.getElementById('c_dst_port').value) || 80,
      total_fwd_packets: fwdPkts,
      total_bwd_packets: bwdPkts,
      total_fwd_bytes: fwdBytes,
      total_bwd_bytes: bwdBytes,
      packet_rate: parseFloat(document.getElementById('c_pkt_rate').value) || 1,
      byte_rate: (fwdBytes + bwdBytes) / (durMs / 1000.0),
      fwd_packet_len_mean: pktLen,
      fwd_packet_len_std: bwdPkts > 0 ? 18.0 : 2.5,
      bwd_packet_len_mean: bwdPkts > 0 ? Math.max(pktLen * 0.8, 40) : 0,
      iat_mean_ms: parseFloat(document.getElementById('c_iat').value) || 10,
      iat_std_ms: bwdPkts > 0 ? 25.0 : 0.2,
      syn_flag_count: parseFloat(document.getElementById('c_syn').value) || 0,
      ack_flag_count: parseFloat(document.getElementById('c_ack').value) || 0,
      rst_flag_count: parseFloat(document.getElementById('c_rst').value) || 0,
      fin_flag_count: bwdPkts > 0 ? 1 : 0,
      psh_flag_count: bwdPkts > 0 ? 3 : 0,
      fwd_bwd_packet_ratio: fwdPkts / Math.max(bwdPkts, 1)
    }
  };
  const flows = Array.from({length: repeatCount}, () => flowObj);
  const res = await fetch('/api/score', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({flows})
  });
  const data = await res.json();
  const last = data.scored[data.scored.length - 1];
  const box = document.getElementById('customResult');
  box.style.display = 'block';
  box.innerHTML = `<strong>Result:</strong> ${last.label} (${last.stage}) | RF=${last.rf_score.toFixed(3)}, IF=${last.iso_score.toFixed(3)} | Alerts Triggered: ${data.new_alerts.length}`;
  refresh();
}

async function uploadCsv() {
  const input = document.getElementById('csvFile');
  const box = document.getElementById('csvResult');
  box.style.display = 'block';
  if (!input.files.length) {
    box.textContent = 'Please select a .csv file first.';
    return;
  }
  const file = input.files[0];
  box.textContent = `Reading ${file.name} (${(file.size / 1024).toFixed(0)} KB)...`;
  try {
    // Only read the first 256 KB so huge files (like 332 MB CICIoT2023 test.csv)
    // don't freeze the browser before scoring the first 200 rows.
    const MAX_BYTES = 256 * 1024;
    let csvText = await (file.size > MAX_BYTES ? file.slice(0, MAX_BYTES).text() : file.text());
    if (file.size > MAX_BYTES) {
      const lastNl = csvText.lastIndexOf('\n');
      if (lastNl > 0) csvText = csvText.slice(0, lastNl);
    }
    box.textContent = 'Scoring CSV rows...';
    const res = await fetch('/api/score-csv', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({csv_text: csvText, max_rows: 200})
    });
    const text = await res.text();
    let data = {};
    try { data = JSON.parse(text); } catch (_) { data = { detail: text }; }
    if (!res.ok) {
      box.textContent = `Error (${res.status}): ${data.detail || 'Failed to parse CSV'}`;
      return;
    }
    const note = file.size > MAX_BYTES ? ' (sampled first 200 rows from large CSV)' : '';
    box.innerHTML = `<strong>Processed ${data.rows_processed} rows${note}:</strong> ${data.benign_count} Benign, ${data.flagged_count} Flagged, ${data.new_alerts.length} New Alerts.`;
    refresh();
  } catch (err) {
    box.textContent = `Upload failed: ${err && err.message ? err.message : err}`;
  }
}

function downloadSampleCsv() {
  window.location.href = '/api/sample-csv';
}

async function sim(scenario) {
  await fetch(`/api/simulate/${scenario}?count=5`, { method: 'POST' });
  refresh();
}
async function resetState() {
  await fetch('/api/reset', { method: 'POST' });
  refresh();
}
async function refresh() {
  const res = await fetch('/api/stats');
  if (!res.ok) return;
  const data = await res.json();
  document.getElementById('totalFlows').textContent = data.total_flows;
  document.getElementById('benignFlows').textContent = data.benign_flows;
  document.getElementById('flaggedFlows').textContent = data.flagged_flows;
  document.getElementById('activeAlerts').textContent = data.active_alerts;

  document.getElementById('alertsBody').innerHTML = data.alerts.slice(0, 12).map(a => `
    <tr>
      <td>${a.src_ip}</td>
      <td>${a.attack_label}</td>
      <td>${a.stage}</td>
      <td>${a.hit_count}</td>
      <td><span class="badge ${a.severity === 'HIGH' ? 'badge-rf' : 'badge-if'}">${a.severity}</span></td>
    </tr>
  `).join('');

  document.getElementById('flowsBody').innerHTML = data.recent_flows.slice(0, 15).map(f => {
    const cls = f.is_attack === 0 ? 'badge-ok' : (f.stage === 'random_forest' ? 'badge-rf' : 'badge-if');
    return `
      <tr>
        <td>${f.src_ip}</td>
        <td>${f.dst_port}</td>
        <td>${f.packet_rate}</td>
        <td>${f.rf_score.toFixed(2)}</td>
        <td>${f.iso_score.toFixed(2)}</td>
        <td><span class="badge ${cls}">${f.label}</span></td>
      </tr>
    `;
  }).join('');
}
setInterval(refresh, 2000);
refresh();
</script>
</body>
</html>
"""
