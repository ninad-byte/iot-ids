"""Sliding-window alert aggregator to suppress isolated single-flow false positives."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import time
from typing import Any


@dataclass
class AlertRecord:
    """Structured security alert ready for dashboards or SIEM ingestion."""

    timestamp: float
    src_ip: str
    dst_ip: str
    attack_label: str
    stage: str
    hit_count: int
    window_seconds: float
    rf_score: float
    iso_score: float
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "attack_label": self.attack_label,
            "stage": self.stage,
            "hit_count": self.hit_count,
            "window_seconds": self.window_seconds,
            "rf_score": round(self.rf_score, 4),
            "iso_score": round(self.iso_score, 4),
            "severity": self.severity,
        }


@dataclass
class WindowedAlertEngine:
    """Require ``min_hits`` flagged flows from a source within ``window_seconds``.

    This prevents transient benign bursts (single stray packets) from creating
    false alerts in real-world IoT deployments.
    """

    window_seconds: float = 10.0
    min_hits: int = 3
    cooldown_seconds: float = 15.0
    _hits: dict[str, deque[float]] = field(default_factory=lambda: defaultdict(deque))
    _last_alert: dict[str, float] = field(default_factory=dict)

    def process_flow(
        self,
        src_ip: str,
        dst_ip: str,
        prediction: dict[str, Any],
        now: float | None = None,
    ) -> AlertRecord | None:
        """Record a scored flow and emit an alert only when the window threshold is met."""
        ts = time.time() if now is None else float(now)
        if prediction.get("is_attack", 0) != 1:
            return None

        history = self._hits[src_ip]
        history.append(ts)

        cutoff = ts - self.window_seconds
        while history and history[0] < cutoff:
            history.popleft()

        if len(history) < self.min_hits:
            return None

        last_fired = self._last_alert.get(src_ip, 0.0)
        if ts - last_fired < self.cooldown_seconds:
            return None

        self._last_alert[src_ip] = ts
        stage = str(prediction.get("stage", "hybrid"))
        severity = "HIGH" if stage == "random_forest" else "MEDIUM"

        return AlertRecord(
            timestamp=ts,
            src_ip=src_ip,
            dst_ip=dst_ip,
            attack_label=str(prediction.get("label", "Suspicious_Traffic")),
            stage=stage,
            hit_count=len(history),
            window_seconds=self.window_seconds,
            rf_score=float(prediction.get("rf_score", 0.0)),
            iso_score=float(prediction.get("iso_score", 0.0)),
            severity=severity,
        )
