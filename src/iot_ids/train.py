"""End-to-end training & comparison CLI for IoT-IDS."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from iot_ids.dataset import (
    generate_synthetic_iot_dataset,
    load_dataset_splits,
    load_public_csv,
)
from iot_ids.evaluate import (
    evaluate_single_model,
    recommend_deployment_strategy,
    save_evaluation_artifacts,
)
from iot_ids.features import extract_feature_matrix
from iot_ids.models import (
    HybridDetector,
    IsolationForestDetector,
    RandomForestDetector,
    save_bundle,
)


def _build_demo_samples(
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    zero_day_class: str | None,
) -> dict[str, list[dict[str, Any]]]:
    """Collect a small set of real held-out rows per scenario for dashboard testing."""
    scenarios: dict[str, list[dict[str, Any]]] = {}
    attack_col = test_df["attack_type"].reset_index(drop=True)
    X_reset = X_test.reset_index(drop=True)

    def _pick(mask: pd.Series, default_ip: str, limit: int = 12) -> list[dict[str, Any]]:
        subset = X_reset[mask]
        if subset.empty:
            return []
        picked = subset.head(limit)
        return [
            {
                "src_ip": default_ip,
                "dst_ip": "192.168.1.1",
                "features": {c: float(row[c]) for c in X_reset.columns},
            }
            for _, row in picked.iterrows()
        ]

    scenarios["benign_telemetry"] = _pick(test_df["is_attack"].reset_index(drop=True) == 0, "192.168.1.15")
    scenarios["benign_burst"] = _pick(
        attack_col.str.contains("Burst|Benign", case=False, na=False), "192.168.1.40"
    )
    scenarios["ddos_flood"] = _pick(
        attack_col.str.contains("DDoS|SYN_Flood|Flood", case=False, na=False), "192.168.1.201"
    )
    scenarios["port_scan"] = _pick(
        attack_col.str.contains("PortScan|Scan|Recon", case=False, na=False), "192.168.1.210"
    )
    scenarios["brute_force"] = _pick(
        attack_col.str.contains("Brute", case=False, na=False), "192.168.1.220"
    )
    if zero_day_class:
        scenarios["zero_day_mirai"] = _pick(attack_col == zero_day_class, "192.168.1.230")
    else:
        scenarios["zero_day_mirai"] = _pick(
            attack_col.str.contains("Mirai", case=False, na=False), "192.168.1.230"
        )

    return {k: v for k, v in scenarios.items() if v}


def run_training(
    csv_path: str | None = None,
    dataset_dir: str | None = None,
    label_col: str | None = None,
    n_samples: int = 12_000,
    train_rows: int = 150_000,
    val_rows: int = 40_000,
    test_rows: int = 60_000,
    target_fpr: float = 0.01,
    zero_day_class: str | None = "Mirai_Botnet",
    bundle_out: str | Path = "models/ids_bundle.joblib",
    reports_dir: str | Path = "reports",
    random_state: int = 42,
) -> dict:
    """Train RF, IF, and Hybrid detectors, benchmark them, and persist artifacts."""
    if dataset_dir:
        train_df, val_df, test_df = load_dataset_splits(
            dataset_dir,
            label_col=label_col,
            train_rows=train_rows,
            val_rows=val_rows,
            test_rows=test_rows,
            random_state=random_state,
        )
        source_name = str(dataset_dir)
    else:
        if csv_path:
            df = load_public_csv(csv_path, label_col=label_col, random_state=random_state)
            source_name = str(csv_path)
        else:
            df = generate_synthetic_iot_dataset(n_samples=n_samples, random_state=random_state)
            source_name = "synthetic_iot"

        # Split into train/val/test stratified by attack_type
        train_df, temp_df = train_test_split(
            df, test_size=0.35, stratify=df["attack_type"], random_state=random_state
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.55, stratify=temp_df["attack_type"], random_state=random_state
        )

    # Auto-pick a Mirai zero-day class for CICIoT2023 if default synthetic name isn't present
    available_labels = set(train_df["attack_type"])
    if zero_day_class and zero_day_class not in available_labels:
        if "Mirai-greeth_flood" in available_labels:
            zero_day_class = "Mirai-greeth_flood"
        elif "Recon-PortScan" in available_labels:
            zero_day_class = "Recon-PortScan"
        else:
            zero_day_class = None

    # Hold out zero-day class from training & validation so it is truly unseen!
    if zero_day_class and (train_df["attack_type"] == zero_day_class).any():
        train_fit_df = train_df[train_df["attack_type"] != zero_day_class].reset_index(drop=True)
        val_fit_df = val_df[val_df["attack_type"] != zero_day_class].reset_index(drop=True)
    else:
        train_fit_df = train_df.reset_index(drop=True)
        val_fit_df = val_df.reset_index(drop=True)
        zero_day_class = None

    X_train, feature_cols = extract_feature_matrix(train_fit_df)
    y_train = train_fit_df["is_attack"].to_numpy()

    X_val, _ = extract_feature_matrix(val_fit_df, feature_columns=feature_cols)
    y_val = val_fit_df["is_attack"].to_numpy()

    X_test, _ = extract_feature_matrix(test_df, feature_columns=feature_cols)
    y_test = test_df["is_attack"].to_numpy()

    rf = RandomForestDetector(random_state=random_state).fit(
        X_train, y_train, X_val=X_val, y_val=y_val, target_fpr=target_fpr
    )
    iso = IsolationForestDetector(
        contamination=max(target_fpr, 0.005), random_state=random_state
    ).fit(X_train, y_train, X_val=X_val, y_val=y_val, target_fpr=target_fpr)

    hybrid = HybridDetector(rf=rf, iso=iso, iso_strict_margin=0.02)

    results = [
        evaluate_single_model(
            "Random Forest", rf, X_test, y_test, test_df["attack_type"], zero_day_class
        ),
        evaluate_single_model(
            "Isolation Forest", iso, X_test, y_test, test_df["attack_type"], zero_day_class
        ),
        evaluate_single_model(
            "Hybrid (RF + IF)", hybrid, X_test, y_test, test_df["attack_type"], zero_day_class
        ),
    ]

    recommendation = recommend_deployment_strategy(results)
    demo_samples = _build_demo_samples(test_df, X_test, zero_day_class)

    bundle_path = Path(bundle_out)
    save_bundle(
        bundle_path,
        feature_columns=feature_cols,
        rf=rf,
        iso=iso,
        hybrid=hybrid,
        metadata={
            "target_fpr": target_fpr,
            "zero_day_holdout": zero_day_class,
            "dataset_source": source_name,
            "train_rows": len(X_train),
            "val_rows": len(X_val),
            "test_rows": len(X_test),
            "num_features": len(feature_cols),
        },
        demo_samples=demo_samples,
    )
    bundle_size_mb = bundle_path.stat().st_size / (1024 * 1024)

    artifact_paths = save_evaluation_artifacts(
        results=results,
        recommendation=recommendation,
        bundle_size_mb=bundle_size_mb,
        output_dir=reports_dir,
    )

    return {
        "bundle_path": str(bundle_path),
        "bundle_size_mb": bundle_size_mb,
        "results": results,
        "recommendation": recommendation,
        "artifacts": artifact_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & compare Random Forest vs Isolation Forest IoT IDS")
    parser.add_argument("--csv", type=str, default=None, help="Path to single public IoT CSV dataset")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Dir containing train/validation/test CSV splits")
    parser.add_argument("--label-col", type=str, default=None, help="Label column name in CSV")
    parser.add_argument("--samples", type=int, default=12000, help="Synthetic sample count if --csv/--dataset-dir omitted")
    parser.add_argument("--train-rows", type=int, default=150000, help="Max rows from train split")
    parser.add_argument("--val-rows", type=int, default=40000, help="Max rows from validation split")
    parser.add_argument("--test-rows", type=int, default=60000, help="Max rows from test split")
    parser.add_argument("--target-fpr", type=float, default=0.01, help="Max target false positive rate")
    parser.add_argument("--zero-day-class", type=str, default="Mirai_Botnet", help="Attack class held out as zero-day")
    parser.add_argument("--bundle-out", type=str, default="models/ids_bundle.joblib")
    parser.add_argument("--reports-dir", type=str, default="reports")
    args = parser.parse_args()

    summary = run_training(
        csv_path=args.csv,
        dataset_dir=args.dataset_dir,
        label_col=args.label_col,
        n_samples=args.samples,
        train_rows=args.train_rows,
        val_rows=args.val_rows,
        test_rows=args.test_rows,
        target_fpr=args.target_fpr,
        zero_day_class=args.zero_day_class,
        bundle_out=args.bundle_out,
        reports_dir=args.reports_dir,
    )

    print("\n=== IoT-IDS Training & Benchmark Complete ===")
    for r in summary["results"]:
        zd = f"{r['zero_day_recall']*100:.1f}%" if r["zero_day_recall"] is not None else "N/A"
        print(
            f"{r['model']:<18} | F1: {r['f1_score']*100:6.2f}% | "
            f"FPR: {r['false_positive_rate']*100:5.2f}% | "
            f"Zero-Day: {zd:>6} | {r['latency_ms_per_flow']:.4f} ms/flow"
        )
    print(f"\nBundle saved: {summary['bundle_path']} ({summary['bundle_size_mb']:.2f} MB)")
    print("\nRecommendation:\n" + summary["recommendation"])


if __name__ == "__main__":
    main()
