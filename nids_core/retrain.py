"""Forward-chaining retraining study.

Time-ordered chunks. At each step the next chunk is the test set. Strategies:
  frozen  train once on the first chunks, never update
  full    retrain from scratch on everything seen so far
  warm    update the previous model with only the newest chunk (cheap)
  window  retrain from scratch on the last W chunks only

Each row records quality AND cost, because the report must say what retraining buys.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .features import Preprocessor
from .models import make_model, preprocess_mode


def time_chunks(df: pd.DataFrame, n_chunks: int) -> list[np.ndarray]:
    order = np.argsort(df["timestamp"].to_numpy(), kind="stable")
    return [c for c in np.array_split(order, n_chunks) if len(c)]


def _xy(df, idx, pre, cidx):
    d = df.iloc[idx]
    d = d.loc[~d["is_duplicate"]]
    return pre.transform(d), d["family"].map(cidx).to_numpy()


def forward_chain(df: pd.DataFrame, feats: list[str], classes: list[str], cfg: dict, model_name: str = "lgbm",
                  n_chunks: int = 6, initial_chunks: int = 2, window: int = 2, params: dict | None = None,
                  strategies=("frozen", "full", "warm", "window")) -> pd.DataFrame:
    cidx = {c: i for i, c in enumerate(classes)}
    benign = cidx[cfg["labels"]["benign_label"]]
    chunks = time_chunks(df, n_chunks)
    seed = cfg.get("seed", 42)
    mode = preprocess_mode(model_name)

    def train(idx, from_model=None, update_idx=None):
        t = time.perf_counter()
        if from_model is None:
            d = df.iloc[idx]
            pre = Preprocessor(feats, mode).fit(d.loc[~d["is_duplicate"]])
            t = time.perf_counter()
            X, y = _xy(df, idx, pre, cidx)
            m = make_model(model_name, len(classes), seed, **(params or {})).fit(X, y)
            fb = False
        else:
            pre, m = from_model
            X, y = _xy(df, update_idx, pre, cidx)
            m.update(X, y)
            fb = bool(getattr(m, "warm_fallback", False))
        return (pre, m), time.perf_counter() - t, fb

    base_idx = np.concatenate(chunks[:initial_chunks])
    frozen, base_s, _ = train(base_idx)
    state = {"warm": frozen}
    rows = []
    for t in range(initial_chunks, len(chunks)):
        test_idx = chunks[t]
        for s in strategies:
            fb, secs = False, 0.0
            if s == "frozen":
                mdl = frozen
            elif s == "full":
                mdl, secs, _ = train(np.concatenate(chunks[:t]))
            elif s == "window":
                mdl, secs, _ = train(np.concatenate(chunks[max(0, t - window):t]))
            elif s == "warm":
                mdl, secs, fb = train(None, from_model=state["warm"], update_idx=chunks[t - 1])
                state["warm"] = mdl
            else:
                raise ValueError(s)
            pre, m = mdl
            X, y = _xy(df, test_idx, pre, cidx)
            pred = m.predict_proba(X).argmax(axis=1)
            present = np.unique(y)
            attack = y != benign
            rows.append({
                "step": t, "strategy": s, "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
                "attack_recall": float((pred[attack] != benign).mean()) if attack.any() else float("nan"),
                "new_families": int(len(set(y.tolist()) - set(np.concatenate([_xy(df, c, pre, cidx)[1] for c in chunks[:t]]).tolist()))),
                "train_s": secs, "warm_fallback": fb, "n_test": int(len(y)),
            })
    return pd.DataFrame(rows)
