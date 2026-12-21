"""Learned pairwise matcher: logistic regression trained by gradient descent.

NumPy-only so the production-shaped pipeline (and its tests) run without torch;
``deep_matcher.DeepMatcher`` adds an optional transformer-based scorer behind an
import guard for the stretch goal.
"""

from __future__ import annotations

import numpy as np


class LogisticPairwiseMatcher:
    """P(match) from the feature vector in ``features.FEATURE_NAMES``.

    SGD with L2, sigmoid clipping for stability, and a frequency-weighted class
    balance term because blocking output is ~1-5% positives.
    """

    def __init__(self, l2: float = 1e-3, lr: float = 0.2, epochs: int = 400, seed: int = 3):
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self._scale: tuple[np.ndarray, np.ndarray] | None = None

    # -- helpers ---------------------------------------------------------
    def _fit_scaler(self, X: np.ndarray) -> np.ndarray:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        self._scale = (mu, sd)
        return (X - mu) / sd

    def _apply_scaler(self, X: np.ndarray) -> np.ndarray:
        assert self._scale is not None, "matcher not fitted"
        mu, sd = self._scale
        return (X - mu) / sd

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))), 1e-12, 1 - 1e-12)

    # -- public API ------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticPairwiseMatcher":
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y length mismatch")
        if np.unique(y).size < 2:
            raise ValueError("need both positives and negatives to fit")
        Xs = self._fit_scaler(X.astype(np.float64))
        y = y.astype(np.float64)
        pos, neg = y.sum(), (1 - y).sum()
        w_pos = neg / (pos + neg)
        w_neg = pos / (pos + neg)
        weights = np.where(y == 1, w_pos, w_neg)
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0.0, 0.01, size=Xs.shape[1])
        self.b = 0.0
        n = Xs.shape[0]
        for _ in range(self.epochs):
            margin = Xs @ self.w + self.b
            p = self._sigmoid(margin)
            err = (p - y) * weights
            grad_w = Xs.T @ err / n + self.l2 * self.w
            grad_b = err.mean()
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("matcher not trained")
        return self._sigmoid(self._apply_scaler(X.astype(np.float64)) @ self.w + self.b)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def top_feature_importance(self, k: int = 4) -> list[tuple[str, float]]:
        from entity_resolution.features import FEATURE_NAMES

        if self.w is None:
            return []
        order = np.argsort(-np.abs(self.w))
        return [(FEATURE_NAMES[i], float(self.w[i])) for i in range(min(k, len(order)))]
