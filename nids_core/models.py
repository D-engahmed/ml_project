"""Flow-level models behind one interface.

All models take a feature matrix and integer family labels over a FIXED global class list,
and always return probabilities of width K, so a family that is absent from one training
chunk does not break retraining experiments.

    fit(X, y, sample_weight=None)      train from scratch
    update(X, y, sample_weight=None)   continue from the current state (retraining study)
    predict_proba(X) -> (n, K)
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except Exception:  # pragma: no cover - exercised only when torch is absent
    HAS_TORCH = False

LINEAR_MODE = {"logreg", "mlp"}          # these want signed-log + standardised inputs


def class_weights(y: np.ndarray, k: int, power: float = 0.5) -> np.ndarray:
    """Softened 'balanced' weights per class. Full balancing explodes on tiny families."""
    counts = np.bincount(y, minlength=k).astype("float64")
    w = np.zeros(k)
    present = counts > 0
    w[present] = (len(y) / (present.sum() * counts[present])) ** power
    return w


def _widen(proba: np.ndarray, present: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((proba.shape[0], k), dtype="float64")
    out[:, present] = proba
    return out


class _Base:
    name = "base"

    def __init__(self, n_classes: int, seed: int = 42, **params):
        self.k, self.seed, self.params = n_classes, seed, params

    def update(self, X, y, sample_weight=None):          # default: no warm start, retrain
        self.warm_fallback = True
        return self.fit(X, y, sample_weight)


class LogReg(_Base):
    name = "logreg"

    def fit(self, X, y, sample_weight=None):
        from sklearn.linear_model import LogisticRegression
        w = class_weights(y, self.k)[y]
        self.m_ = LogisticRegression(max_iter=self.params.get("max_iter", 400), C=self.params.get("C", 1.0))
        self.m_.fit(X, y, sample_weight=w if sample_weight is None else w * sample_weight)
        return self

    def predict_proba(self, X):
        return _widen(self.m_.predict_proba(X), self.m_.classes_, self.k)


class RandomForest(_Base):
    name = "rf"

    def fit(self, X, y, sample_weight=None):
        from sklearn.ensemble import RandomForestClassifier
        w = class_weights(y, self.k)[y]
        self.m_ = RandomForestClassifier(
            n_estimators=self.params.get("n_estimators", 150), min_samples_leaf=self.params.get("min_samples_leaf", 2),
            n_jobs=-1, random_state=self.seed)
        self.m_.fit(X, y, sample_weight=w if sample_weight is None else w * sample_weight)
        return self

    def update(self, X, y, sample_weight=None):
        """Warm start adds trees fitted on the NEW data only."""
        add = self.params.get("warm_trees", 50)
        known = set(self.m_.classes_.tolist())
        if not set(np.unique(y).tolist()) <= known:      # a new family cannot be added to existing trees
            self.warm_fallback = True
            return self.fit(X, y, sample_weight)
        self.warm_fallback = False
        self.m_.set_params(warm_start=True, n_estimators=self.m_.n_estimators + add)
        w = class_weights(y, self.k)[y]
        self.m_.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return _widen(self.m_.predict_proba(X), self.m_.classes_, self.k)


class LightGBM(_Base):
    name = "lgbm"

    def _make(self):
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            objective="multiclass", n_estimators=self.params.get("n_estimators", 200),
            learning_rate=self.params.get("learning_rate", 0.1), num_leaves=self.params.get("num_leaves", 31),
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=10,
            random_state=self.seed, n_jobs=-1, verbose=-1)

    def fit(self, X, y, sample_weight=None):
        w = class_weights(y, self.k)[y]
        self.m_ = self._make().fit(X, y, sample_weight=w if sample_weight is None else w * sample_weight)
        return self

    def update(self, X, y, sample_weight=None):
        """Continue boosting from the current trees. A new family changes num_class, so refit instead."""
        if not set(np.unique(y).tolist()) <= set(self.m_.classes_.tolist()) or len(np.unique(y)) != len(self.m_.classes_):
            self.warm_fallback = True
            return self.fit(X, y, sample_weight)
        self.warm_fallback = False
        w = class_weights(y, self.k)[y]
        extra = self._make()
        extra.set_params(n_estimators=self.params.get("warm_trees", 50))
        self.m_ = extra.fit(X, y, sample_weight=w, init_model=self.m_)
        return self

    def predict_proba(self, X):
        return _widen(self.m_.predict_proba(X), self.m_.classes_, self.k)


class TorchMLP(_Base):
    """Two hidden layers, class-weighted loss. Absent classes still own an output unit, so
    fine-tuning on a chunk that contains a new family can learn it."""
    name = "mlp"

    def _net(self, d):
        h = self.params.get("hidden", (128, 64))
        return nn.Sequential(nn.Linear(d, h[0]), nn.BatchNorm1d(h[0]), nn.ReLU(), nn.Dropout(0.1),
                             nn.Linear(h[0], h[1]), nn.ReLU(), nn.Linear(h[1], self.k))

    def _train(self, X, y, epochs, lr, weights):
        torch.manual_seed(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
        loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32))
        opt = torch.optim.Adam(self.net_.parameters(), lr=lr)
        bs = self.params.get("batch", 512)
        self.net_.train()
        for _ in range(epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(perm), bs):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss_fn(self.net_(Xt[b]), yt[b]).backward()
                opt.step()

    def fit(self, X, y, sample_weight=None):
        torch.manual_seed(self.seed)
        self.net_ = self._net(X.shape[1])
        self._train(X, y, self.params.get("epochs", 15), 1e-3, class_weights(y, self.k))
        return self

    def update(self, X, y, sample_weight=None):
        self.warm_fallback = False
        self._train(X, y, self.params.get("warm_epochs", 5), 3e-4, class_weights(y, self.k))
        return self

    def predict_proba(self, X):
        self.net_.eval()
        with torch.no_grad():
            return torch.softmax(self.net_(torch.as_tensor(X, dtype=torch.float32)), dim=1).numpy().astype("float64")


class SklearnMLP(_Base):
    """Fallback when torch is not installed."""
    name = "mlp"

    def fit(self, X, y, sample_weight=None):
        from sklearn.neural_network import MLPClassifier
        self.m_ = MLPClassifier(hidden_layer_sizes=self.params.get("hidden", (128, 64)),
                                max_iter=self.params.get("epochs", 60), early_stopping=True,
                                random_state=self.seed, warm_start=True)
        self.m_.fit(X, y, sample_weight=class_weights(y, self.k)[y])
        return self

    def update(self, X, y, sample_weight=None):
        if not set(np.unique(y).tolist()) <= set(self.m_.classes_.tolist()):
            self.warm_fallback = True
            return self.fit(X, y, sample_weight)
        self.warm_fallback = False
        self.m_.set_params(max_iter=10, early_stopping=False)
        self.m_.fit(X, y, sample_weight=class_weights(y, self.k)[y])
        return self

    def predict_proba(self, X):
        return _widen(self.m_.predict_proba(X), self.m_.classes_, self.k)


def make_model(name: str, n_classes: int, seed: int = 42, force_sklearn_mlp: bool = False, **params) -> _Base:
    if name == "logreg":
        return LogReg(n_classes, seed, **params)
    if name == "rf":
        return RandomForest(n_classes, seed, **params)
    if name == "lgbm":
        return LightGBM(n_classes, seed, **params)
    if name == "mlp":
        return TorchMLP(n_classes, seed, **params) if HAS_TORCH and not force_sklearn_mlp else SklearnMLP(n_classes, seed, **params)
    raise ValueError(f"unknown model {name!r}")


def preprocess_mode(name: str) -> str:
    return "linear" if name in LINEAR_MODE else "tree"
