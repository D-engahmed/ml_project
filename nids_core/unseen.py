"""Unseen-attack evaluation by leaving out a whole attack family.

This is a proxy for new attacks, not true zero-day detection: the held-out family still
comes from the same testbed and the same capture tooling.

Methods compared at the same false-positive rate on benign validation flows:
  p_attack     the supervised model's own attack probability (closed-set)
  uncertainty  1 - max class probability (rejection of low-confidence flows)
  iforest      Isolation Forest trained on benign flows only
  ae           autoencoder trained on benign flows only (needs torch)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from .features import Preprocessor
from .metrics import cluster_bootstrap_ci
from .models import HAS_TORCH
from .splits import episode_counts, leave_one_family_out
from .train import attack_prob, fit_model

if HAS_TORCH:
    import torch
    from torch import nn


class AutoEncoder:
    """n -> 64 -> 32 -> 16 -> 32 -> 64 -> n, trained on benign rows only. Score = mean squared error."""

    def __init__(self, seed: int = 42, epochs: int = 15, lr: float = 1e-3, batch: int = 512):
        if not HAS_TORCH:
            raise ImportError("AutoEncoder needs torch")
        self.seed, self.epochs, self.lr, self.batch = seed, epochs, lr, batch

    def fit(self, X: np.ndarray) -> AutoEncoder:
        torch.manual_seed(self.seed)
        d = X.shape[1]
        self.net_ = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16),
                                  nn.ReLU(), nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d))
        Xt = torch.as_tensor(X, dtype=torch.float32)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        g = torch.Generator().manual_seed(self.seed)
        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(perm), self.batch):
                b = Xt[perm[i:i + self.batch]]
                opt.zero_grad()
                nn.functional.mse_loss(self.net_(b), b).backward()
                opt.step()
        return self

    def per_feature_error(self, X: np.ndarray) -> np.ndarray:
        self.net_.eval()
        with torch.no_grad():
            Xt = torch.as_tensor(X, dtype=torch.float32)
            return ((self.net_(Xt) - Xt) ** 2).numpy()

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.per_feature_error(X).mean(axis=1)


def _threshold_at_fpr(val_scores: np.ndarray, fpr: float) -> float:
    return float(np.quantile(val_scores, 1.0 - fpr))


def lofo_eval(df: pd.DataFrame, feats: list[str], classes: list[str], cfg: dict, holdouts: list[str] | None = None,
              supervised: str = "lgbm", fpr: float = 0.01, use_ae: bool = True, n_boot: int = 300,
              params: dict | None = None) -> pd.DataFrame:
    """Leave-one-family-out. Threshold per method = (1 - fpr) quantile of benign VALIDATION scores."""
    benign = cfg["labels"]["benign_label"]
    sp = cfg["splits"]
    counts = episode_counts(df["family"], df["episode"])
    holdouts = holdouts or [f for f in classes if f != benign]
    rows = []
    for fam in holdouts:
        if counts.get(fam, 0) < sp["min_episodes_for_holdout"]:
            rows.append({"holdout": fam, "method": "all", "skipped": f"only {counts.get(fam, 0)} episode(s)"})
            continue
        tr, te = leave_one_family_out(df["family"], df["episode"], fam, benign, sp["benign_test_frac"], cfg.get("seed", 42))
        train, test = df.iloc[tr], df.iloc[te]
        b_eps = train.loc[train["family"] == benign, "episode"].unique()
        rng = np.random.default_rng(cfg.get("seed", 42))
        val_eps = rng.choice(b_eps, size=max(1, len(b_eps) // 4), replace=False)
        is_val = (train["family"] == benign) & train["episode"].isin(val_eps)
        fit_df, val_df = train.loc[~is_val], train.loc[is_val]
        val_df = val_df.loc[~val_df["is_duplicate"]]
        test = test.loc[~test["is_duplicate"]]
        pos = test["family"] == fam
        neg = test["family"] == benign

        fit_classes = [c for c in classes if c != fam]
        pre, model, _ = fit_model(supervised, fit_df, feats, fit_classes, cfg, params)
        scores_val, scores_te = {}, {}
        for _split, d, store in (("val", val_df, scores_val), ("test", test, scores_te)):
            proba = model.predict_proba(pre.transform(d))
            store["p_attack"] = attack_prob(proba, fit_classes, benign)
            store["uncertainty"] = 1.0 - proba.max(axis=1)

        benign_fit = fit_df.loc[(fit_df["family"] == benign) & ~fit_df["is_duplicate"]]
        lin = Preprocessor(feats, "linear").fit(benign_fit)
        Xb = lin.transform(benign_fit)
        iso = IsolationForest(n_estimators=100, random_state=cfg.get("seed", 42), n_jobs=-1).fit(Xb)
        scores_val["iforest"] = -iso.score_samples(lin.transform(val_df))
        scores_te["iforest"] = -iso.score_samples(lin.transform(test))
        if use_ae and HAS_TORCH:
            ae = AutoEncoder(cfg.get("seed", 42)).fit(Xb)
            scores_val["ae"] = ae.score(lin.transform(val_df))
            scores_te["ae"] = ae.score(lin.transform(test))

        ep = test.loc[pos, "episode"].to_numpy()
        for method, s in scores_te.items():
            thr = _threshold_at_fpr(scores_val[method], fpr)
            hit = (s[pos.to_numpy()] > thr).astype(float)
            est, lo, hi = cluster_bootstrap_ci(hit, groups=ep, n_boot=n_boot)
            y = pos.to_numpy()[pos.to_numpy() | neg.to_numpy()]
            sc = s[pos.to_numpy() | neg.to_numpy()]
            rows.append({"holdout": fam, "method": method, "recall_at_fpr": est, "ci_low": lo, "ci_high": hi,
                         "auroc": float(roc_auc_score(y, sc)), "n_flows": int(pos.sum()),
                         "n_episodes": int(len(np.unique(ep))), "fpr": fpr, "skipped": ""})
    return pd.DataFrame(rows)
