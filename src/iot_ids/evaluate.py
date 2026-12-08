"""Evaluation, benchmarking, and recommendation engine for IoT-IDS models."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from iot_ids.models import compute_fpr


def evaluate_single_model(
    name: str,
    model: Any,
    X_test: np.ndarray | pd.DataFrame,
    y_test: np.ndarray,
    attack_types: pd.Series | None = None,
    zero_day_class: str | None = None,
) -> dict[str, Any]:
    """Compute detection quality, false positive rate, zero-day recall, and latency."""
    start = time.perf_counter()
    preds = model.predict(X_test)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    latency_per_flow_ms = elapsed_ms / max(len(X_test), 1)

    scores = model.score(X_test)

    metrics: dict[str, Any] = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1_score": float(f1_score(y_test, preds, zero_division=0)),
        "false_positive_rate": compute_fpr(y_test, preds),
        "roc_auc": float(roc_auc_score(y_test, scores)) if len(np.unique(y_test)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y_test, scores)) if len(np.unique(y_test)) > 1 else 0.0,
        "latency_ms_per_flow": float(latency_per_flow_ms),
    }

    if attack_types is not None and zero_day_class:
        mask = attack_types == zero_day_class
        if mask.any():
            zd_recall = float((preds[mask.to_numpy()] == 1).mean())
            metrics["zero_day_recall"] = zd_recall
        else:
            metrics["zero_day_recall"] = None
    else:
        metrics["zero_day_recall"] = None

    return metrics


def recommend_deployment_strategy(results: list[dict[str, Any]]) -> str:
    """Generate a data-driven deployment recommendation from benchmark metrics."""
    by_name = {r["model"]: r for r in results}
    rf = by_name.get("Random Forest", {})
    iso = by_name.get("Isolation Forest", {})
    hyb = by_name.get("Hybrid (RF + IF)", {})

    lines = []
    if hyb:
        hyb_fpr = hyb["false_positive_rate"] * 100
        rf_fpr = rf.get("false_positive_rate", 0.0) * 100
        iso_fpr = iso.get("false_positive_rate", 0.0) * 100
        lines.append(
            f"Recommended Architecture: Two-Stage Hybrid (RF + IF) at the IoT Gateway/Edge."
        )
        lines.append(
            f"- Random Forest achieves {rf.get('f1_score', 0):.3f} F1 with {rf_fpr:.2f}% FPR on known attacks."
        )
        lines.append(
            f"- Isolation Forest achieves {iso.get('f1_score', 0):.3f} F1 with {iso_fpr:.2f}% FPR without needing attack labels."
        )
        if hyb.get("zero_day_recall") is not None:
            lines.append(
                f"- On unseen zero-day attacks, Random Forest recalled {rf.get('zero_day_recall', 0)*100:.1f}%, "
                f"Isolation Forest recalled {iso.get('zero_day_recall', 0)*100:.1f}%, "
                f"and Hybrid recalled {hyb.get('zero_day_recall', 0)*100:.1f}% at {hyb_fpr:.2f}% FPR."
            )
        lines.append(
            "- Pair the Hybrid engine with the WindowedAlertEngine (e.g., 3+ hits in 10s) and run in Shadow/Monitor mode before enabling automated blocking."
        )
    return "\n".join(lines)


def save_evaluation_artifacts(
    results: list[dict[str, Any]],
    recommendation: str,
    bundle_size_mb: float,
    output_dir: str | Path,
) -> dict[str, str]:
    """Write JSON report, Markdown summary, and PNG comparison chart."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload = {
        "bundle_size_mb": round(bundle_size_mb, 3),
        "results": results,
        "recommendation": recommendation,
    }
    json_path = out / "evaluation_report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown report
    md_lines = [
        "# IoT-IDS Model Comparison Report",
        "",
        f"**Model Bundle Size:** {bundle_size_mb:.2f} MB",
        "",
        "| Model | Accuracy | Precision | Recall | F1-Score | False Positive Rate | Zero-Day Recall | Latency (ms/flow) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        zd = f"{r['zero_day_recall']*100:.1f}%" if r.get("zero_day_recall") is not None else "N/A"
        md_lines.append(
            f"| {r['model']} | {r['accuracy']*100:.2f}% | {r['precision']*100:.2f}% | "
            f"{r['recall']*100:.2f}% | {r['f1_score']*100:.2f}% | "
            f"{r['false_positive_rate']*100:.2f}% | {zd} | {r['latency_ms_per_flow']:.4f} |"
        )
    md_lines.extend(["", "## Deployment Recommendation", "", recommendation, ""])
    md_path = out / "evaluation_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Comparison chart
    chart_path = out / "model_comparison.png"
    _plot_comparison(results, chart_path)

    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "chart": str(chart_path),
    }


def _plot_comparison(results: list[dict[str, Any]], out_path: Path) -> None:
    models = [r["model"] for r in results]
    f1_vals = [r["f1_score"] * 100 for r in results]
    fpr_vals = [r["false_positive_rate"] * 100 for r in results]
    zd_vals = [(r["zero_day_recall"] or 0.0) * 100 for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    x = np.arange(len(models))
    width = 0.34
    axes[0].bar(x - width / 2, f1_vals, width, label="Overall F1 (%)", color="#2563eb")
    axes[0].bar(x + width / 2, zd_vals, width, label="Zero-Day Recall (%)", color="#16a34a")
    axes[0].set_title("Attack Detection Performance")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=12, ha="right")
    axes[0].set_ylim(0, 110)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(models, fpr_vals, color=["#0284c7", "#f59e0b", "#7c3aed"][: len(models)])
    axes[1].set_title("False Positive Rate (Lower is Better)")
    axes[1].set_ylabel("FPR (%)")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
