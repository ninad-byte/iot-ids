"""Container entrypoint: ensures a trained model bundle exists, then starts Uvicorn."""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn

from iot_ids.train import run_training


def ensure_bundle_ready(
    bundle_path: str | Path | None = None,
    reports_dir: str | Path = "reports",
    csv_path: str | None = None,
    label_col: str | None = None,
    force_retrain: bool = False,
) -> Path:
    """Train the IoT-IDS bundle if missing (e.g., fresh Docker volume) or forced."""
    resolved = Path(bundle_path or os.environ.get("IOT_IDS_BUNDLE", "models/ids_bundle.joblib"))
    if force_retrain or not resolved.exists():
        run_training(
            csv_path=csv_path or os.environ.get("IOT_IDS_CSV") or None,
            label_col=label_col or os.environ.get("IOT_IDS_LABEL_COL") or None,
            bundle_out=resolved,
            reports_dir=reports_dir,
        )
    return resolved


def main() -> None:
    bundle_path = os.environ.get("IOT_IDS_BUNDLE", "/app/models/ids_bundle.joblib")
    reports_dir = os.environ.get("IOT_IDS_REPORTS", "/app/reports")
    force = os.environ.get("RETRAIN_ON_START", "false").lower() in {"1", "true", "yes"}
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))

    ensure_bundle_ready(
        bundle_path=bundle_path,
        reports_dir=reports_dir,
        force_retrain=force,
    )
    uvicorn.run("iot_ids.server:app", host=host, port=port)


if __name__ == "__main__":
    main()
