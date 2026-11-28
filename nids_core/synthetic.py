"""Synthetic CIC-style flows for tests, notebooks and demos.

NOT real traffic. Families differ along a few features and overlap on purpose, so model
code can be exercised end to end. Numbers computed on this data prove the plumbing works
and say nothing about real detection performance.

Timeline mirrors the real dataset's structure: a benign-only first day, then attack
episodes on later days, mostly from one external attacker address.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CONT = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    "Flow IAT Mean", "Flow IAT Std", "Fwd IAT Mean", "Fwd IAT Std", "Active Mean", "Idle Mean",
    "Average Packet Size", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
]
BASE_MU = dict(zip(CONT, [10.5, 1.8, 1.6, 6.0, 6.5, 4.5, 4.8, 9.0, 9.0, 9.2, 8.8, 7.0, 8.0, 4.6, 8.5, 7.5]))

# shifts in log-space relative to benign, per family
SHIFT = {
    "BENIGN": {},
    "DoS": {"Flow Duration": 1.5, "Total Fwd Packets": 1.2, "Total Length of Fwd Packets": 1.0, "Idle Mean": 1.2},
    "DDoS": {"Flow Duration": -1.5, "Total Fwd Packets": 1.6, "Total Length of Fwd Packets": 1.4, "Flow IAT Mean": -2.0},
    "PortScan": {"Flow Duration": -4.0, "Total Fwd Packets": -1.2, "Total Backward Packets": -1.4,
                 "Total Length of Fwd Packets": -3.0, "Total Length of Bwd Packets": -4.0},
    "BruteForce": {"Flow Duration": -0.8, "Total Fwd Packets": 1.0, "Total Length of Fwd Packets": 0.4, "Flow IAT Std": -1.0},
    "WebAttack": {"Total Length of Fwd Packets": 1.1, "Fwd Packet Length Mean": 0.9, "Flow Duration": 0.5},
    "Botnet": {"Flow IAT Std": -3.0, "Fwd IAT Std": -3.0, "Total Length of Fwd Packets": -0.8, "Flow Duration": -0.6},
    "Infiltration": {"Total Length of Bwd Packets": 2.0, "Flow Duration": 2.0, "Total Backward Packets": 1.2},
    "Heartbleed": {"Flow Duration": 3.0, "Total Length of Bwd Packets": 3.0, "Total Backward Packets": 2.5},
}
PORTS = {"BENIGN": [80, 443, 53, 22, 123, 8080], "DoS": [80], "DDoS": [80], "BruteForce": [21, 22],
         "WebAttack": [80], "Botnet": [8080, 443], "Infiltration": [445, 443], "Heartbleed": [443]}
FLAG_LAMBDA = {  # SYN, ACK, RST, FIN, PSH
    "BENIGN": (1, 6, 0.1, 1, 3), "DoS": (2, 9, 0.2, 1, 5), "DDoS": (6, 4, 0.2, 0, 1),
    "PortScan": (1, 0.2, 1, 0, 0), "BruteForce": (1, 8, 0.1, 1, 6), "WebAttack": (1, 9, 0.1, 1, 6),
    "Botnet": (1, 5, 0.1, 1, 2), "Infiltration": (1, 7, 0.1, 1, 4), "Heartbleed": (1, 12, 0, 1, 8),
}

# (family, label as it appears in the corrected CSVs, day offset, minutes into the day, flows, src ips)
EPISODES = [
    ("BruteForce", "FTP-Patator", 1, 60, 220, ["172.16.0.1"]),
    ("BruteForce", "SSH-Patator", 1, 300, 220, ["172.16.0.1"]),
    ("DoS", "DoS Hulk", 2, 60, 300, ["172.16.0.1"]),
    ("DoS", "DoS Slowloris", 2, 200, 200, ["172.16.0.1"]),
    ("DoS", "DoS GoldenEye", 2, 380, 200, ["172.16.0.1"]),
    ("WebAttack", "Web Attack - XSS", 3, 90, 180, ["172.16.0.1"]),
    ("WebAttack", "Web Attack - Brute Force", 3, 260, 180, ["172.16.0.1"]),
    ("Infiltration", "Infiltration", 3, 400, 120, ["192.168.10.8"]),
    ("PortScan", "PortScan", 4, 30, 400, ["172.16.0.1"]),
    ("PortScan", "PortScan", 4, 250, 400, ["172.16.0.1"]),
    ("DDoS", "DDoS", 4, 120, 350, ["172.16.0.1"]),
    ("DDoS", "DDoS", 4, 340, 350, ["172.16.0.1"]),
    ("Botnet", "Botnet", 4, 200, 200, ["192.168.10.5", "192.168.10.9", "192.168.10.14"]),
    ("Botnet", "Botnet", 4, 420, 200, ["192.168.10.5", "192.168.10.9", "192.168.10.14"]),
    ("Heartbleed", "Heartbleed", 3, 470, 25, ["172.16.0.1"]),
]


def _flows(rng, family: str, n: int, difficulty: float) -> pd.DataFrame:
    out = {}
    shift = SHIFT[family]
    for c in CONT:
        mu = BASE_MU[c] + difficulty * shift.get(c, 0.0)
        out[c] = np.exp(rng.normal(mu, 1.0, n))
    df = pd.DataFrame(out)
    zero = rng.random(n) < 0.02
    df.loc[zero, "Flow Duration"] = 0.0
    for c in ("Total Fwd Packets", "Total Backward Packets"):
        df[c] = np.maximum(1, np.round(df[c]))
    dur_s = df["Flow Duration"] / 1e6
    with np.errstate(divide="ignore", invalid="ignore"):
        df["Flow Bytes/s"] = (df["Total Length of Fwd Packets"] + df["Total Length of Bwd Packets"]) / dur_s
        df["Flow Packets/s"] = (df["Total Fwd Packets"] + df["Total Backward Packets"]) / dur_s
    lam = FLAG_LAMBDA[family]
    for name, lam_v in zip(["SYN Flag Count", "ACK Flag Count", "RST Flag Count", "FIN Flag Count", "PSH Flag Count"], lam):
        df[name] = rng.poisson(lam_v, n)
    ports = PORTS.get(family)
    df["Destination Port"] = rng.integers(1, 65535, n) if family == "PortScan" else rng.choice(ports, n)
    df["Protocol"] = 6
    return df


def make_synthetic_flows(seed: int = 0, benign_per_day: int = 1800, difficulty: float = 1.0,
                         naming: str = "corrected", start: str = "2017-07-03 09:00:00") -> pd.DataFrame:
    """Raw frame in corrected-CSV naming (default) or original naming (naming='original')."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start)
    hosts = [f"192.168.10.{i}" for i in range(2, 22)]
    parts = []
    for day in range(5):                               # day 0 is the benign-only "Monday"
        b = _flows(rng, "BENIGN", benign_per_day, difficulty)
        b["Label"] = "BENIGN"
        b["Src IP"] = rng.choice(hosts, benign_per_day)
        b["Dst IP"] = rng.choice(["192.168.10.50", "192.168.10.51", "8.8.8.8"], benign_per_day)
        b["Timestamp"] = t0 + pd.Timedelta(days=day) + pd.to_timedelta(rng.uniform(0, 8 * 3600, benign_per_day), unit="s")
        parts.append(b)
    for fam, label, day, minute, n, ips in EPISODES:
        a = _flows(rng, fam, n, difficulty)
        a["Label"] = label
        a["Src IP"] = rng.choice(ips, n)
        a["Dst IP"] = "192.168.10.50"
        a["Timestamp"] = (t0 + pd.Timedelta(days=day, minutes=minute)
                          + pd.to_timedelta(np.sort(rng.uniform(0, 10 * 60, n)), unit="s"))
        parts.append(a)
    df = pd.concat(parts, ignore_index=True)
    dup = df.sample(frac=0.03, random_state=seed).copy()          # exact feature duplicates, like real captures
    dup["Timestamp"] = dup["Timestamp"] + pd.Timedelta(seconds=2)
    df = pd.concat([df, dup], ignore_index=True).sort_values("Timestamp").reset_index(drop=True)
    df["Flow ID"] = [f"{s}-{d}-{i}" for i, (s, d) in enumerate(zip(df["Src IP"], df["Dst IP"]))]
    df["Attempted Category"] = -1
    if naming == "original":
        df = df.rename(columns={"Src IP": " Source IP", "Dst IP": " Destination IP", "Label": " Label",
                                "Timestamp": " Timestamp", "Destination Port": " Destination Port"})
    return df
