"""A small, dependency-light learned outcome surrogate.

The surrogate does *not* try to predict every cell update.  For a cellular
automaton the one-step update is already an exact table lookup; learning it
would be pointless.  What is expensive is the long-horizon, multi-seed,
counterfactual causal evaluation.  The surrogate therefore learns to map a
candidate design (rule + seed family + tessellation context) to the
*outcome* of that evaluation, with an ensemble disagreement estimate.

This is the meaningful place for a learned model in this setting, and it
also makes the failure modes explicit: an optimizer can exploit regions
where the ensemble is confidently wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy.stats import spearmanr

from .evaluation import Evaluation, Evaluator
from .rules import Rule


class _MLP:
    def __init__(
        self,
        d_in: int,
        d_out: int,
        hidden: int = 48,
        rng: np.random.Generator | None = None,
    ):
        rng = rng or np.random.default_rng()
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), size=(d_in, hidden)).astype(np.float64)
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), size=(hidden, d_out)).astype(np.float64)
        self.b2 = np.zeros(d_out)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = X @ self.W1 + self.b1
        h = np.tanh(z)
        out = h @ self.W2 + self.b2
        return out, h

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0]

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epochs: int = 180,
        lr: float = 3e-3,
        batch: int = 32,
        weight_decay: float = 1e-4,
        rng: np.random.Generator | None = None,
    ) -> None:
        rng = rng or np.random.default_rng()
        n = X.shape[0]
        if n == 0:
            return
        params = [self.W1, self.b1, self.W2, self.b2]
        ms = [np.zeros_like(p) for p in params]
        vs = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch):
                idx = order[start : start + batch]
                xb, yb = X[idx], Y[idx]
                out, h = self.forward(xb)
                err = (2.0 / max(1, xb.shape[0])) * (out - yb)
                gW2 = h.T @ err + weight_decay * self.W2
                gb2 = err.sum(axis=0)
                dh = (err @ self.W2.T) * (1.0 - h * h)
                gW1 = xb.T @ dh + weight_decay * self.W1
                gb1 = dh.sum(axis=0)
                grads = [gW1, gb1, gW2, gb2]
                step += 1
                for p, g, m, v in zip(params, grads, ms, vs):
                    m *= b1
                    m += (1 - b1) * g
                    v *= b2
                    v += (1 - b2) * (g * g)
                    mhat = m / (1 - b1**step)
                    vhat = v / (1 - b2**step)
                    p -= lr * mhat / (np.sqrt(vhat) + eps)


@dataclass
class SurrogatePrediction:
    score_mean: float
    score_std: float
    depth_mean: float
    sustained_mean: float
    quality_mean: float
    acquisition: float
    targets: np.ndarray

    def to_dict(self) -> dict:
        return {
            "score_mean": round(float(self.score_mean), 3),
            "score_std": round(float(self.score_std), 3),
            "depth_mean": round(float(self.depth_mean), 3),
            "sustained_mean": round(float(self.sustained_mean), 3),
            "quality_mean": round(float(self.quality_mean), 3),
            "acquisition": round(float(self.acquisition), 3),
        }


class OutcomeSurrogate:
    """Ensemble of MLPs predicting causal-evaluation outcomes."""

    TARGETS = ("score", "depth", "sustained", "quality")

    def __init__(
        self,
        evaluator: Evaluator,
        n_members: int = 5,
        hidden: int = 48,
        seed: int = 0,
        beta: float = 0.6,
        min_samples: int = 8,
        sustained_weight: float = 4.0,
        depth_weight: float = 1.0,
    ):
        self.evaluator = evaluator
        self.n_members = n_members
        self.hidden = hidden
        self.rng = np.random.default_rng(seed)
        self.beta = beta
        self.sustained_weight = sustained_weight
        self.depth_weight = depth_weight
        self.min_samples = min_samples
        self.models: list[_MLP] = []
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None
        self.n_train = 0
        self.history: list[dict] = []
        self.holdout_spearman: float | None = None
        self._train_X: list[np.ndarray] = []
        self._train_Y: list[np.ndarray] = []

    # ------------------------------------------------------------- features
    def features(self, rule: Rule) -> np.ndarray:
        base = rule.features(max_dim=32)
        high = Rule.from_bs({3, 6}, {2, 3})
        if high.table.size == rule.table.size:
            dist = float(np.mean(high.table != rule.table))
        else:
            dist = 1.0
        extra = np.array(
            [
                dist,
                float(rule.density()),
                float(rule.size) / 1024.0,
                1.0 if rule.kind == "count" else 0.0,
                1.0 if self.evaluator.track == "refine" else 0.0,
                1.0 if self.evaluator.seed_family == "replicator" else 0.0,
                1.0 if self.evaluator.tess.kind.startswith("square") else 0.0,
                1.0 if self.evaluator.tess.kind == "hex" else 0.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([base, extra]).astype(np.float32)

    def _targets(self, ev: Evaluation) -> np.ndarray:
        return np.array(
            [
                ev.score,
                float(ev.depth),
                float(ev.metrics.get("sustained_rate", 0.0)),
                float(ev.metrics.get("quality", 0.0)),
            ],
            dtype=np.float64,
        )

    def add(self, rule: Rule, ev: Evaluation) -> None:
        self._train_X.append(self.features(rule))
        self._train_Y.append(self._targets(ev))

    def observe_many(self, pairs: Sequence[tuple[Rule, Evaluation]]) -> None:
        for rule, ev in pairs:
            self.add(rule, ev)

    # --------------------------------------------------------------- fitting
    def fit(self, epochs: int = 180) -> float | None:
        n = len(self._train_X)
        if n < self.min_samples:
            return None
        X = np.stack(self._train_X).astype(np.float64)
        Y = np.stack(self._train_Y).astype(np.float64)
        self.x_mean = X.mean(axis=0)
        self.x_std = X.std(axis=0) + 1e-6
        self.y_mean = Y.mean(axis=0)
        self.y_std = Y.std(axis=0) + 1e-6
        Xn = (X - self.x_mean) / self.x_std
        Yn = (Y - self.y_mean) / self.y_std
        m = X.shape[1]
        k = Y.shape[1]
        models: list[_MLP] = []
        for i in range(self.n_members):
            model = _MLP(m, k, self.hidden, np.random.default_rng(self.rng.integers(0, 2**31)))
            boot = np.random.default_rng(self.rng.integers(0, 2**31)).integers(0, n, size=n)
            model.fit(Xn[boot], Yn[boot], epochs=epochs, rng=self.rng)
            models.append(model)
        self.models = models
        self.n_train = n
        if n >= 20:
            self.holdout_spearman = self._holdout_score(Xn, Yn)
        self.history.append(
            {
                "n": n,
                "holdout_spearman": self.holdout_spearman,
                "n_members": self.n_members,
            }
        )
        return self.holdout_spearman

    def _holdout_score(self, Xn: np.ndarray, Yn: np.ndarray) -> float:
        n = Xn.shape[0]
        idx = np.arange(n)
        self.rng.shuffle(idx)
        cut = max(4, int(0.25 * n))
        test = idx[:cut]
        means = []
        for model in self.models:
            pred = model.predict(Xn[test])
            means.append(pred)
        pred = np.mean(means, axis=0)
        yt = Yn[test, 0]
        yp = pred[:, 0]
        if np.std(yt) < 1e-9 or np.std(yp) < 1e-9:
            return 0.0
        rho = spearmanr(yt, yp).statistic
        return float(0.0 if np.isnan(rho) else rho)

    def predict(self, rule: Rule) -> SurrogatePrediction:
        x = self.features(rule).astype(np.float64)
        if not self.models or self.x_mean is None:
            return SurrogatePrediction(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, np.zeros(4))
        xn = (x - self.x_mean) / self.x_std
        preds = np.stack([m.predict(xn.reshape(1, -1))[0] for m in self.models])
        preds = preds * self.y_std + self.y_mean
        mean = preds.mean(axis=0)
        std = preds.std(axis=0)
        acq = float(
            mean[0]
            + self.beta * std[0]
            + self.sustained_weight * mean[2]
            + self.depth_weight * mean[1]
        )
        return SurrogatePrediction(
            score_mean=float(mean[0]),
            score_std=float(std[0]),
            depth_mean=float(mean[1]),
            sustained_mean=float(mean[2]),
            quality_mean=float(mean[3]),
            acquisition=acq,
            targets=mean,
        )

    def predict_many(self, rules: Sequence[Rule]) -> list[SurrogatePrediction]:
        return [self.predict(r) for r in rules]

    def rank_rules(self, rules: Sequence[Rule]) -> list[int]:
        preds = [self.predict(r).acquisition for r in rules]
        return list(np.argsort(preds)[::-1])

    def diagnostics(self) -> dict:
        return {
            "n_train": self.n_train,
            "n_members": self.n_members,
            "holdout_spearman": self.holdout_spearman,
            "history": self.history[-10:],
        }


def spearman_rank(predicted: Sequence[float], actual: Sequence[float]) -> float:
    if len(predicted) < 3:
        return 0.0
    rho = spearmanr(predicted, actual).statistic
    return float(0.0 if np.isnan(rho) else rho)
