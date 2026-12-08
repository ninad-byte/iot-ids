"""Canonical IoT network flow feature schema and preprocessing utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Core flow features aligned with common IoT datasets (CICIoT2023 / NFStream)
FLOW_FEATURES: list[str] = [
    "flow_duration_ms",
    "protocol",
    "dst_port",
    "total_fwd_packets",
    "total_bwd_packets",
    "total_fwd_bytes",
    "total_bwd_bytes",
    "packet_rate",
    "byte_rate",
    "fwd_packet_len_mean",
    "fwd_packet_len_std",
    "bwd_packet_len_mean",
    "iat_mean_ms",
    "iat_std_ms",
    "syn_flag_count",
    "ack_flag_count",
    "rst_flag_count",
    "fin_flag_count",
    "psh_flag_count",
    "fwd_bwd_packet_ratio",
]

# Columns that must never be fed into ML models (prevent data leakage)
IDENTIFIER_COLUMNS: set[str] = {
    "flow_id",
    "src_ip",
    "dst_ip",
    "source_ip",
    "destination_ip",
    "src_mac",
    "dst_mac",
    "timestamp",
    "device_id",
    "label",
    "attack_type",
    "is_attack",
}

# Common aliases when loading external public CSV datasets (e.g., CICIoT2023 / TON_IoT)
COLUMN_ALIASES: dict[str, str] = {
    "flow_duration": "flow_duration_ms",
    "protocol_type": "protocol",
    "proto": "protocol",
    "dport": "dst_port",
    "destination_port": "dst_port",
    "tot_fwd_pkts": "total_fwd_packets",
    "tot_bwd_pkts": "total_bwd_packets",
    "totlen_fwd_pkts": "total_fwd_bytes",
    "totlen_bwd_pkts": "total_bwd_bytes",
    "flow_pkts_s": "packet_rate",
    "rate": "packet_rate",
    "flow_byts_s": "byte_rate",
    "fwd_pkt_len_mean": "fwd_packet_len_mean",
    "fwd_pkt_len_std": "fwd_packet_len_std",
    "bwd_pkt_len_mean": "bwd_packet_len_mean",
    "flow_iat_mean": "iat_mean_ms",
    "flow_iat_std": "iat_std_ms",
    "syn_flag_cnt": "syn_flag_count",
    "ack_flag_cnt": "ack_flag_count",
    "rst_flag_cnt": "rst_flag_count",
    "fin_flag_cnt": "fin_flag_count",
    "psh_flag_cnt": "psh_flag_count",
    "down_up_ratio": "fwd_bwd_packet_ratio",
}


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names and map known dataset aliases without collisions."""
    cleaned = [str(col).strip().lower().replace(" ", "_").replace("/", "_") for col in df.columns]
    used: set[str] = set()
    final_cols: list[str] = []

    for col in cleaned:
        candidate = COLUMN_ALIASES.get(col, col)
        if candidate in used:
            candidate = col if col not in used else f"{col}_{len(used)}"
        used.add(candidate)
        final_cols.append(candidate)

    out = df.copy()
    out.columns = final_cols
    return out


def extract_feature_matrix(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Clean dataframe, strip identifiers, and return numeric feature matrix.

    Args:
        df: Raw input dataframe containing flow records.
        feature_columns: Exact ordered list of features to extract. If None, uses
            all numeric non-identifier columns (preferring FLOW_FEATURES order).

    Returns:
        Tuple of (cleaned numeric DataFrame, list of used feature column names).
    """
    work = normalize_column_names(df.copy())

    if feature_columns is None:
        preferred = [c for c in FLOW_FEATURES if c in work.columns]
        extra_numeric = [
            c
            for c in work.select_dtypes(include=[np.number]).columns
            if c not in IDENTIFIER_COLUMNS and c not in preferred
        ]
        cols = preferred + extra_numeric
    else:
        cols = list(feature_columns)
        for col in cols:
            if col not in work.columns:
                work[col] = 0.0

    X = work[cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.astype(np.float64), cols
