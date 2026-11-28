"""Training harness: grouped cross-validation, timing, model cards, model comparison.

    python -m nids_core.train compare --data data/processed --out reports

Evaluation rows exclude exact duplicates. Every test row (duplicates included) still gets an
out-of-fold score, because the incident layer needs true flow counts.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .features import Preprocessor
from .metrics import expected_calibration_error
from .models import make_model, preprocess_mode
from .schema import feature_columns, load_config
from .splits import grouped_kfold


def class_list(df: pd.DataFrame, benign: str) -> list[str]:
    fams = sorted(f for f in df["family"].unique() if f != benign)
    return [benign] + fams


def attack_prob(proba: np.ndarray, classes: list[str], benign: str) -> np.ndarray:
    return 1.0 - proba[:, classes.index(benign)]


def fit_model(name: str, df_train: pd.DataFrame, feats: list[str], classes: list[str], cfg: dict,
              params: dict | None = None):
    """Returns (preprocessor, model, fit_seconds). Duplicates are excluded from training."""
    d = df_train.loc[~df_train["is_duplicate"]] if cfg.get("train_on_deduplicated", True) else df_train
    pre = Preprocessor(feats, preprocess_mode(name)).fit(d)
    y = d["family"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    model = make_model(name, len(classes), cfg.get("seed", 42), **(params or {}))
    t = time.perf_counter()
    model.fit(pre.transform(d), y)
    return pre, model, time.perf_counter() - t


def flow_metrics(y_idx: np.ndarray, proba: np.ndarray, classes: list[str], benign: str) -> dict:
    b = classes.index(benign)
    present = np.unique(y_idx)
    pred = proba.argmax(axis=1)
    p_att, is_att = 1.0 - proba[:, b], (y_idx != b).astype(int)
    out = {
        "macro_f1": float(f1_score(y_idx, pred, labels=present, average="macro", zero_division=0)),
        "pr_auc": float(average_precision_score(is_att, p_att)) if is_att.any() else float("nan"),
        "roc_auc": float(roc_auc_score(is_att, p_att)) if 0 < is_att.sum() < len(is_att) else float("nan"),
        "ece": expected_calibration_error(is_att, p_att),
    }
    for i in present:
        out[f"recall_{classes[i]}"] = float((pred[y_idx == i] == i).mean())
    return out


def cross_validate(df: pd.DataFrame, feats: list[str], classes: list[str], names: list[str], cfg: dict,
                   n_splits: int | None = None, params: dict | None = None):
    """Episode-grouped, family-stratified CV.

    Returns (summary, per_fold, oof) where oof[name] is the out-of-fold p(attack) for EVERY row.
    """
    benign = cfg["labels"]["benign_label"]
    n_splits = n_splits or cfg["splits"]["n_splits"]
    cidx = {c: i for i, c in enumerate(classes)}
    y_all = df["family"].map(cidx).to_numpy()
    folds = list(grouped_kfold(df["family"], df["episode"], n_splits, cfg.get("seed", 42)))
    oof = {n: np.full(len(df), np.nan) for n in names}
    rows = []
    for name in names:
        for k, (tr, te) in enumerate(folds):
            pre, model, fit_s = fit_model(name, df.iloc[tr], feats, classes, cfg, (params or {}).get(name))
            te_df = df.iloc[te]
            t = time.perf_counter()
            proba = model.predict_proba(pre.transform(te_df))
            pred_s = time.perf_counter() - t
            oof[name][te] = attack_prob(proba, classes, benign)
            ev = ~te_df["is_duplicate"].to_numpy()
            m = flow_metrics(y_all[te][ev], proba[ev], classes, benign)
            buf = io.BytesIO()
            joblib.dump((pre, model), buf)
            m.update(model=name, fold=k, fit_s=fit_s, ms_per_1000=1000 * pred_s / max(len(te), 1) * 1000,
                     size_mb=buf.tell() / 1e6)
            rows.append(m)
    per_fold = pd.DataFrame(rows)
    num = [c for c in per_fold.columns if c not in ("model", "fold")]
    summary = per_fold.groupby("model")[num].mean().reindex(names)
    summary["macro_f1_std"] = per_fold.groupby("model")["macro_f1"].std().reindex(names)
    return summary, per_fold, oof


def save_model_card(path: str | Path, name: str, feats: list[str], classes: list[str], metrics: dict,
                    data_window: tuple[str, str], cfg: dict, note: str = "") -> None:
    card = {"model": name, "features": feats, "classes": classes, "metrics": metrics,
            "data_window": list(data_window), "seed": cfg.get("seed"), "note": note,
            "created": pd.Timestamp.now().isoformat(timespec="seconds")}
    Path(path).write_text(json.dumps(card, indent=2, default=float), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    from .data import load_dataset
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["compare"])
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--models", default="logreg,rf,lgbm,mlp")
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    df = load_dataset(a.data)
    feats = feature_columns(df, cfg)
    classes = class_list(df, cfg["labels"]["benign_label"])
    summary, per_fold, _ = cross_validate(df, feats, classes, a.models.split(","), cfg, a.folds)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    summary.to_csv(Path(a.out) / "model_comparison.csv")
    per_fold.to_csv(Path(a.out) / "model_comparison_per_fold.csv", index=False)
    print(summary[["macro_f1", "pr_auc", "roc_auc", "ece", "fit_s", "ms_per_1000", "size_mb"]].round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
