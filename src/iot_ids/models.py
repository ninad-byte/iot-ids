"""Random Forest, Isolation Forest, and Hybrid IoT Intrusion Detection models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import RobustScaler


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate False Positive Rate: FP / (FP + TN)."""
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    denom = fp + tn
    return float(fp / denom) if denom > 0 else 0.0


def tune_threshold_for_fpr(
    scores: np.ndarray,
    y_true: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """Choose the lowest decision threshold whose validation FPR <= target_fpr.

    Higher ``scores`` must mean more likely to be an attack.
    """
    benign_scores = scores[y_true == 0]
    if len(benign_scores) == 0:
        return 0.5

    # Set baseline threshold at the (1 - target_fpr) quantile of benign validation scores
    quantile = np.clip(1.0 - target_fpr, 0.5, 0.999)
    threshold = float(np.quantile(benign_scores, quantile))

    # Search candidate thresholds anchored to benign score quantiles so class
    # imbalance (e.g., 97% attacks in CICIoT2023) never skips valid low thresholds.
    candidates = np.unique(np.quantile(benign_scores, np.linspace(0.85, 0.999, 120)))
    best_thresh = threshold
    best_recall = -1.0
    positives = max(int((y_true == 1).sum()), 1)

    for cand in candidates:
        preds = (scores >= cand).astype(int)
        fpr = compute_fpr(y_true, preds)
        if fpr <= target_fpr:
            recall = float(((preds == 1) & (y_true == 1)).sum() / positives)
            if recall > best_recall:
                best_recall = recall
                best_thresh = float(cand)

    return best_thresh


@dataclass
class RandomForestDetector:
    """Supervised Random Forest tuned for minimal false positives."""

    n_estimators: int = 150
    max_depth: int | None = 16
    min_samples_leaf: int = 3
    random_state: int = 42
    threshold: float = 0.5

    def __post_init__(self) -> None:
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced",
            n_jobs=-1,
            random_state=self.random_state,
        )

    def fit(
        self,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray,
        X_val: np.ndarray | pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        target_fpr: float = 0.01,
    ) -> "RandomForestDetector":
        self.model.fit(X_train, y_train)
        if X_val is not None and y_val is not None:
            val_scores = self.score(X_val)
            self.threshold = tune_threshold_for_fpr(val_scores, y_val, target_fpr=target_fpr)
        return self

    def score(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Return probability of class 1 (attack)."""
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return (self.score(X) >= self.threshold).astype(int)


@dataclass
class IsolationForestDetector:
    """Unsupervised Isolation Forest trained on benign traffic for anomaly detection."""

    n_estimators: int = 200
    max_samples: str | int = 256
    contamination: float = 0.01
    random_state: int = 42
    threshold: float = 0.0

    def __post_init__(self) -> None:
        self.scaler = RobustScaler()
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            n_jobs=-1,
            random_state=self.random_state,
        )

    @staticmethod
    def _transform_heavy_tails(X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return np.sign(arr) * np.log1p(np.abs(arr))

    def fit(
        self,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray | None = None,
        X_val: np.ndarray | pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        target_fpr: float = 0.01,
    ) -> "IsolationForestDetector":
        # Semi-supervised fit: learn normal IoT traffic baseline from benign flows
        if y_train is not None and (y_train == 0).any():
            X_fit = X_train[y_train == 0]
        else:
            X_fit = X_train

        X_scaled = self.scaler.fit_transform(self._transform_heavy_tails(X_fit))
        self.model.fit(X_scaled)

        if X_val is not None and y_val is not None:
            val_scores = self.score(X_val)
            self.threshold = tune_threshold_for_fpr(val_scores, y_val, target_fpr=target_fpr)
        else:
            # Default threshold at 99th percentile of benign anomaly scores
            train_scores = self.score(X_fit)
            self.threshold = float(np.quantile(train_scores, 1.0 - target_fpr))
        return self

    def score(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Return positive anomaly score (higher = more anomalous)."""
        X_scaled = self.scaler.transform(self._transform_heavy_tails(X))
        return -self.model.decision_function(X_scaled)

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return (self.score(X) >= self.threshold).astype(int)


class HybridDetector:
    """Two-stage detector combining Random Forest and Isolation Forest.

    Stage 1 (Random Forest): Catches known attack patterns with very low FPR.
    Stage 2 (Isolation Forest): Inspects flows cleared by Stage 1 to catch
    zero-day / unseen anomalies without inflating false positives on known traffic.
    """

    def __init__(
        self,
        rf: RandomForestDetector,
        iso: IsolationForestDetector,
        iso_strict_margin: float = 0.02,
    ) -> None:
        self.rf = rf
        self.iso = iso
        self.iso_strict_margin = iso_strict_margin

    def score(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        rf_scores = self.rf.score(X)
        iso_scores = self.iso.score(X)
        # Normalize IF score relative to its threshold into [0, 1]-like range
        iso_norm = np.clip(0.5 + (iso_scores - self.iso.threshold), 0.0, 1.0)
        return np.maximum(rf_scores, iso_norm)

    def predict_detailed(self, X: np.ndarray | pd.DataFrame) -> list[dict[str, Any]]:
        rf_scores = self.rf.score(X)
        iso_scores = self.iso.score(X)
        iso_cutoff = self.iso.threshold + self.iso_strict_margin

        results: list[dict[str, Any]] = []
        for rf_s, iso_s in zip(rf_scores, iso_scores):
            if rf_s >= self.rf.threshold:
                results.append(
                    {
                        "is_attack": 1,
                        "stage": "random_forest",
                        "label": "Known_Attack",
                        "rf_score": float(rf_s),
                        "iso_score": float(iso_s),
                    }
                )
            elif iso_s >= iso_cutoff:
                results.append(
                    {
                        "is_attack": 1,
                        "stage": "isolation_forest",
                        "label": "Zero_Day_Anomaly",
                        "rf_score": float(rf_s),
                        "iso_score": float(iso_s),
                    }
                )
            else:
                results.append(
                    {
                        "is_attack": 0,
                        "stage": "none",
                        "label": "Benign",
                        "rf_score": float(rf_s),
                        "iso_score": float(iso_s),
                    }
                )
        return results

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        rf_pred = self.rf.predict(X)
        iso_pred = (self.iso.score(X) >= (self.iso.threshold + self.iso_strict_margin)).astype(int)
        return np.where((rf_pred == 1) | (iso_pred == 1), 1, 0)


def save_bundle(
    path: str | Path,
    feature_columns: list[str],
    rf: RandomForestDetector,
    iso: IsolationForestDetector,
    hybrid: HybridDetector,
    metadata: dict[str, Any] | None = None,
    demo_samples: dict[str, list[dict[str, Any]]] | None = None,
) -> None:
    """Persist trained models and feature schema into a single joblib bundle."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "feature_columns": feature_columns,
            "rf": rf,
            "iso": iso,
            "hybrid": hybrid,
            "metadata": metadata or {},
            "demo_samples": demo_samples or {},
        },
        out,
    )


def load_bundle(path: str | Path) -> dict[str, Any]:
    """Load a persisted IoT-IDS bundle."""
    return joblib.load(path)
