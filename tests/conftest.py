import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nids_core.schema import add_label_columns, load_config  # noqa: E402
from nids_core.splits import assign_episodes  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def make_flows(seed=0):
    """Synthetic flows: benign for 6 hours, three attack families with several episodes."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2017-07-05 09:00:00")
    rows = []
    for i in range(3000):
        rows.append(("BENIGN", f"192.168.10.{rng.integers(2, 30)}", t0 + pd.Timedelta(seconds=int(i * 7)),
                     int(rng.choice([80, 443, 53, 22]))))
    plan = {"DoS Hulk": (2, "172.16.0.1"), "PortScan": (3, "172.16.0.1"), "FTP-Patator": (2, "172.16.0.1")}
    off = 0
    for lab, (n_ep, ip) in plan.items():
        for _ in range(n_ep):
            start = t0 + pd.Timedelta(hours=1 + off)
            off += 1
            for j in range(120):
                rows.append((lab, ip, start + pd.Timedelta(seconds=j), int(rng.integers(1, 65000))))
            off += 1
    df = pd.DataFrame(rows, columns=["Label", "Src IP", "Timestamp", "Dst Port"])
    df["Dst IP"] = "192.168.10.50"
    df["Flow ID"] = [f"f{i}" for i in range(len(df))]
    df["Flow Duration"] = rng.exponential(1000, len(df))
    return df.sort_values("Timestamp").reset_index(drop=True)


@pytest.fixture()
def raw_flows():
    return make_flows()


@pytest.fixture()
def flows(raw_flows, cfg):
    from nids_core.schema import normalize_columns

    df = add_label_columns(normalize_columns(raw_flows), cfg)
    df["episode"] = assign_episodes(df["family"], df["timestamp"], gap_minutes=30, benign_block_minutes=60)
    return df


@pytest.fixture(scope="session")
def processed(cfg):
    """Cleaned, episode-tagged synthetic dataset (small, so model tests stay fast)."""
    from nids_core.data import add_episodes, clean_frame
    from nids_core.synthetic import make_synthetic_flows

    return add_episodes(clean_frame(make_synthetic_flows(seed=3, benign_per_day=500), cfg), cfg)
