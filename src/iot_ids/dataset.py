"""Dataset loaders for public IoT CSVs and realistic IoT flow simulation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from iot_ids.features import FLOW_FEATURES, normalize_column_names

BENIGN_LABELS = {"benign", "benigntraffic", "normal", "0", "false", "legitimate"}


def load_public_csv(
    csv_path: str | Path,
    label_col: str | None = None,
    max_rows: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load a public IoT intrusion dataset CSV and standardize labels.

    Produces ``attack_type`` (string class name) and ``is_attack`` (0=benign, 1=attack).
    """
    df = pd.read_csv(csv_path, nrows=max_rows)
    df = normalize_column_names(df)

    if label_col is not None:
        target = label_col.strip().lower().replace(" ", "_").replace("/", "_")
    else:
        candidates = ["label", "attack_type", "attack_cat", "class", "category", "is_attack"]
        target = next((c for c in candidates if c in df.columns), "")

    if not target or target not in df.columns:
        raise ValueError(
            f"Could not find label column in {csv_path}. Pass --label-col explicitly."
        )

    raw_labels = df[target].astype(str).str.strip()
    is_benign = raw_labels.str.lower().isin(BENIGN_LABELS)

    df["attack_type"] = np.where(is_benign, "Benign", raw_labels)
    df["is_attack"] = np.where(is_benign, 0, 1).astype(int)

    if max_rows is None and len(df) > 250_000:
        df = df.sample(n=250_000, random_state=random_state).reset_index(drop=True)

    return df


def load_dataset_splits(
    dataset_dir: str | Path,
    label_col: str | None = None,
    train_rows: int = 150_000,
    val_rows: int = 40_000,
    test_rows: int = 60_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load pre-split train/validation/test CSVs from a dataset directory (e.g., CICIOT23)."""
    root = Path(dataset_dir)
    train_csv = root / "train" / "train.csv"
    val_csv = root / "validation" / "validation.csv"
    test_csv = root / "test" / "test.csv"

    for p in (train_csv, val_csv, test_csv):
        if not p.exists():
            raise FileNotFoundError(f"Expected split file not found: {p}")

    return (
        load_public_csv(train_csv, label_col=label_col, max_rows=train_rows, random_state=random_state),
        load_public_csv(val_csv, label_col=label_col, max_rows=val_rows, random_state=random_state),
        load_public_csv(test_csv, label_col=label_col, max_rows=test_rows, random_state=random_state),
    )


def generate_synthetic_iot_dataset(
    n_samples: int = 12_000,
    attack_ratio: float = 0.22,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic IoT flow dataset with benign bursts and cyberattacks.

    Includes tricky benign bursts (OTA firmware updates) so models are genuinely
    tested on false-positive suppression, plus 4 distinct attack families including
    Mirai_Botnet (useful as an unseen zero-day holdout class).
    """
    rng = np.random.default_rng(random_state)
    n_attacks = int(n_samples * attack_ratio)
    n_benign = n_samples - n_attacks

    # 85% normal IoT telemetry, 15% tricky benign firmware/camera bursts
    n_telemetry = int(n_benign * 0.85)
    n_burst = n_benign - n_telemetry

    # Split attacks across 4 families
    n_ddos = int(n_attacks * 0.35)
    n_scan = int(n_attacks * 0.25)
    n_brute = int(n_attacks * 0.20)
    n_mirai = n_attacks - (n_ddos + n_scan + n_brute)

    frames = [
        _gen_benign_telemetry(rng, n_telemetry),
        _gen_benign_burst(rng, n_burst),
        _gen_ddos_syn_flood(rng, n_ddos),
        _gen_port_scan(rng, n_scan),
        _gen_brute_force(rng, n_brute),
        _gen_mirai_botnet(rng, n_mirai),
    ]
    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def _assemble_frame(
    rng: np.random.Generator,
    n: int,
    attack_type: str,
    is_attack: int,
    src_ips: list[str],
    dst_ip: str,
    duration_ms: np.ndarray,
    protocol: np.ndarray,
    dst_port: np.ndarray,
    fwd_pkts: np.ndarray,
    bwd_pkts: np.ndarray,
    fwd_mean_len: np.ndarray,
    fwd_std_len: np.ndarray,
    bwd_mean_len: np.ndarray,
    iat_mean_ms: np.ndarray,
    iat_std_ms: np.ndarray,
    syn_cnt: np.ndarray,
    ack_cnt: np.ndarray,
    rst_cnt: np.ndarray,
    fin_cnt: np.ndarray,
    psh_cnt: np.ndarray,
) -> pd.DataFrame:
    duration_s = np.maximum(duration_ms / 1000.0, 0.001)
    fwd_bytes = np.maximum(fwd_pkts * fwd_mean_len, 40.0)
    bwd_bytes = np.maximum(bwd_pkts * bwd_mean_len, 0.0)
    total_pkts = fwd_pkts + bwd_pkts
    total_bytes = fwd_bytes + bwd_bytes

    data = {
        "src_ip": rng.choice(src_ips, size=n),
        "dst_ip": np.full(n, dst_ip),
        "flow_duration_ms": np.clip(duration_ms, 0.5, None),
        "protocol": protocol,
        "dst_port": dst_port,
        "total_fwd_packets": np.maximum(fwd_pkts, 1),
        "total_bwd_packets": np.maximum(bwd_pkts, 0),
        "total_fwd_bytes": fwd_bytes,
        "total_bwd_bytes": bwd_bytes,
        "packet_rate": total_pkts / duration_s,
        "byte_rate": total_bytes / duration_s,
        "fwd_packet_len_mean": np.clip(fwd_mean_len, 20.0, 1500.0),
        "fwd_packet_len_std": np.clip(fwd_std_len, 0.0, 500.0),
        "bwd_packet_len_mean": np.clip(bwd_mean_len, 0.0, 1500.0),
        "iat_mean_ms": np.clip(iat_mean_ms, 0.01, None),
        "iat_std_ms": np.clip(iat_std_ms, 0.0, None),
        "syn_flag_count": np.maximum(syn_cnt, 0),
        "ack_flag_count": np.maximum(ack_cnt, 0),
        "rst_flag_count": np.maximum(rst_cnt, 0),
        "fin_flag_count": np.maximum(fin_cnt, 0),
        "psh_flag_count": np.maximum(psh_cnt, 0),
        "fwd_bwd_packet_ratio": fwd_pkts / np.maximum(bwd_pkts, 1.0),
        "attack_type": np.full(n, attack_type),
        "is_attack": np.full(n, is_attack, dtype=int),
    }
    ordered = ["src_ip", "dst_ip", *FLOW_FEATURES, "attack_type", "is_attack"]
    return pd.DataFrame(data)[ordered]


def _gen_benign_telemetry(rng: np.random.Generator, n: int) -> pd.DataFrame:
    benign_ips = [f"192.168.1.{i}" for i in range(10, 35)]
    fwd_pkts = rng.integers(3, 18, size=n).astype(float)
    bwd_pkts = rng.integers(2, 14, size=n).astype(float)
    return _assemble_frame(
        rng, n, "Benign_Telemetry", 0, benign_ips, "192.168.1.1",
        duration_ms=rng.normal(1200, 450, size=n),
        protocol=rng.choice([6, 17], size=n, p=[0.7, 0.3]),
        dst_port=rng.choice([1883, 8883, 5683, 123, 53], size=n),
        fwd_pkts=fwd_pkts,
        bwd_pkts=bwd_pkts,
        fwd_mean_len=rng.normal(95, 25, size=n),
        fwd_std_len=rng.normal(18, 6, size=n),
        bwd_mean_len=rng.normal(75, 20, size=n),
        iat_mean_ms=rng.normal(140, 50, size=n),
        iat_std_ms=rng.normal(35, 15, size=n),
        syn_cnt=rng.binomial(1, 0.7, size=n).astype(float),
        ack_cnt=np.maximum(fwd_pkts - 1, 1),
        rst_cnt=rng.binomial(1, 0.02, size=n).astype(float),
        fin_cnt=rng.binomial(1, 0.65, size=n).astype(float),
        psh_cnt=rng.integers(1, 5, size=n).astype(float),
    )


def _gen_benign_burst(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """High-throughput legitimate IoT traffic (camera stream / OTA firmware update)."""
    cam_ips = ["192.168.1.40", "192.168.1.41", "192.168.1.42"]
    fwd_pkts = rng.integers(40, 220, size=n).astype(float)
    bwd_pkts = rng.integers(30, 180, size=n).astype(float)
    return _assemble_frame(
        rng, n, "Benign_Firmware_Burst", 0, cam_ips, "192.168.1.1",
        duration_ms=rng.normal(2800, 700, size=n),
        protocol=np.full(n, 6),
        dst_port=rng.choice([443, 8443, 80], size=n),
        fwd_pkts=fwd_pkts,
        bwd_pkts=bwd_pkts,
        fwd_mean_len=rng.normal(820, 180, size=n),
        fwd_std_len=rng.normal(160, 45, size=n),
        bwd_mean_len=rng.normal(640, 150, size=n),
        iat_mean_ms=rng.normal(16, 6, size=n),
        iat_std_ms=rng.normal(8, 3, size=n),
        syn_cnt=np.ones(n),
        ack_cnt=fwd_pkts + bwd_pkts * 0.5,
        rst_cnt=np.zeros(n),
        fin_cnt=np.ones(n),
        psh_cnt=rng.integers(8, 30, size=n).astype(float),
    )


def _gen_ddos_syn_flood(rng: np.random.Generator, n: int) -> pd.DataFrame:
    attacker_ips = ["192.168.1.201", "192.168.1.202"]
    fwd_pkts = rng.integers(250, 1800, size=n).astype(float)
    bwd_pkts = rng.integers(0, 3, size=n).astype(float)
    return _assemble_frame(
        rng, n, "DDoS_SYN_Flood", 1, attacker_ips, "192.168.1.1",
        duration_ms=rng.normal(280, 110, size=n),
        protocol=np.full(n, 6),
        dst_port=rng.choice([80, 443, 1883], size=n),
        fwd_pkts=fwd_pkts,
        bwd_pkts=bwd_pkts,
        fwd_mean_len=rng.normal(54, 6, size=n),
        fwd_std_len=rng.normal(3, 1.5, size=n),
        bwd_mean_len=rng.normal(40, 10, size=n),
        iat_mean_ms=rng.normal(0.4, 0.2, size=n),
        iat_std_ms=rng.normal(0.15, 0.08, size=n),
        syn_cnt=fwd_pkts * rng.uniform(0.85, 1.0, size=n),
        ack_cnt=bwd_pkts,
        rst_cnt=rng.integers(0, 2, size=n).astype(float),
        fin_cnt=np.zeros(n),
        psh_cnt=np.zeros(n),
    )


def _gen_port_scan(rng: np.random.Generator, n: int) -> pd.DataFrame:
    scanner_ips = ["192.168.1.210", "192.168.1.211"]
    fwd_pkts = rng.integers(1, 4, size=n).astype(float)
    bwd_pkts = rng.integers(0, 2, size=n).astype(float)
    return _assemble_frame(
        rng, n, "Port_Scan_Recon", 1, scanner_ips, "192.168.1.15",
        duration_ms=rng.normal(8.0, 4.0, size=n),
        protocol=np.full(n, 6),
        dst_port=rng.integers(1, 10000, size=n),
        fwd_pkts=fwd_pkts,
        bwd_pkts=bwd_pkts,
        fwd_mean_len=rng.normal(48, 5, size=n),
        fwd_std_len=rng.normal(1.5, 0.8, size=n),
        bwd_mean_len=rng.normal(44, 6, size=n),
        iat_mean_ms=rng.normal(2.2, 1.0, size=n),
        iat_std_ms=rng.normal(0.7, 0.3, size=n),
        syn_cnt=fwd_pkts,
        ack_cnt=np.zeros(n),
        rst_cnt=np.maximum(bwd_pkts, 1),
        fin_cnt=np.zeros(n),
        psh_cnt=np.zeros(n),
    )


def _gen_brute_force(rng: np.random.Generator, n: int) -> pd.DataFrame:
    brute_ips = ["192.168.1.220"]
    fwd_pkts = rng.integers(12, 36, size=n).astype(float)
    bwd_pkts = rng.integers(8, 28, size=n).astype(float)
    return _assemble_frame(
        rng, n, "Brute_Force", 1, brute_ips, "192.168.1.1",
        duration_ms=rng.normal(350, 90, size=n),
        protocol=np.full(n, 6),
        dst_port=rng.choice([22, 23, 1883], size=n),
        fwd_pkts=fwd_pkts,
        bwd_pkts=bwd_pkts,
        fwd_mean_len=rng.normal(135, 22, size=n),
        fwd_std_len=rng.normal(38, 10, size=n),
        bwd_mean_len=rng.normal(110, 20, size=n),
        iat_mean_ms=rng.normal(12, 4, size=n),
        iat_std_ms=rng.normal(4, 1.5, size=n),
        syn_cnt=np.ones(n),
        ack_cnt=fwd_pkts * 0.8,
        rst_cnt=rng.integers(1, 4, size=n).astype(float),
        fin_cnt=np.ones(n),
        psh_cnt=rng.integers(6, 18, size=n).astype(float),
    )


def _gen_mirai_botnet(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Botnet C2 + Telnet/UDP burst profile (ideal zero-day holdout class)."""
    bot_ips = ["192.168.1.230", "192.168.1.231"]
    fwd_pkts = rng.integers(80, 420, size=n).astype(float)
    bwd_pkts = rng.integers(1, 10, size=n).astype(float)
    return _assemble_frame(
        rng, n, "Mirai_Botnet", 1, bot_ips, "192.168.1.1",
        duration_ms=rng.normal(150, 50, size=n),
        protocol=rng.choice([6, 17], size=n, p=[0.4, 0.6]),
        dst_port=rng.choice([23, 2323, 5358, 7547], size=n),
        fwd_pkts=fwd_pkts,
        bwd_pkts=bwd_pkts,
        fwd_mean_len=rng.normal(68, 12, size=n),
        fwd_std_len=rng.normal(9, 4, size=n),
        bwd_mean_len=rng.normal(48, 10, size=n),
        iat_mean_ms=rng.normal(0.9, 0.35, size=n),
        iat_std_ms=rng.normal(0.3, 0.1, size=n),
        syn_cnt=fwd_pkts * rng.uniform(0.3, 0.7, size=n),
        ack_cnt=bwd_pkts,
        rst_cnt=rng.integers(2, 12, size=n).astype(float),
        fin_cnt=np.zeros(n),
        psh_cnt=rng.integers(0, 3, size=n).astype(float),
    )
