"""Adversarial validation and surrogate-error mining.

Two distinct objectives are kept separate:

* **design adversary** -- find seeds/perturbations on which a proposed
  system fails, so that a discovery is not credited for a lucky seed;
* **surrogate adversary** -- find candidates where the learned outcome
  model is confidently wrong, so the model can be repaired and the
  optimizer cannot exploit its approximation.

The "worst" perturbation is selected by exact evaluation, never by the
surrogate alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .causality import score_seeds
from .evaluation import Evaluation, Evaluator
from .patterns import random_soup, seed_disk
from .rules import Rule
from .surrogate import OutcomeSurrogate


@dataclass
class AdversarialResult:
    base_score: float
    robust_score: float
    worst_score: float
    worst_seed: np.ndarray | None
    n_trials: int
    surrogate_error: float
    kind: str = "seed"

    def to_dict(self) -> dict:
        return {
            "base_score": round(float(self.base_score), 4),
            "robust_score": round(float(self.robust_score), 4),
            "worst_score": round(float(self.worst_score), 4),
            "n_trials": self.n_trials,
            "surrogate_error": round(float(self.surrogate_error), 4),
            "kind": self.kind,
        }


class AdversarialProbe:
    def __init__(
        self,
        evaluator: Evaluator,
        n_trials: int = 6,
        max_flips: int = 3,
        beta: float = 0.5,
        seed: int = 0,
    ):
        self.evaluator = evaluator
        self.n_trials = n_trials
        self.max_flips = max_flips
        self.beta = beta
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------- seed search
    def perturb_seed(self, seed: np.ndarray, trial: int) -> np.ndarray:
        tess = self.evaluator.tess
        out = seed.copy()
        alive = np.flatnonzero(seed)
        mode = trial % 4
        if mode == 0 and alive.size:
            k = int(self.rng.integers(1, self.max_flips + 1))
            cells = self.rng.choice(alive, size=min(k, alive.size), replace=False)
            out[cells] ^= 1
        elif mode == 1 and alive.size:
            # local removal/addition near the parent
            c = tess.coords[alive].mean(axis=0)
            dist = np.linalg.norm(tess.coords - c, axis=1)
            near = np.flatnonzero(dist <= max(3.0, np.sqrt(alive.size)))
            k = int(max(1, min(len(near), self.rng.integers(1, 4))))
            cells = self.rng.choice(near, size=k, replace=False)
            out[cells] ^= 1
        elif mode == 2:
            # relocated copy of the seed (phase/offset stress)
            out[:] = 0
            shift = self.rng.integers(-4, 5, size=2)
            h, w = tess.shape
            ys = (tess.coords[alive, 0].astype(int) + shift[0]) % h
            xs = (tess.coords[alive, 1].astype(int) + shift[1]) % w
            out[ys * w + xs] = seed[alive]
        else:
            # add sparse debris elsewhere
            debris = random_soup(tess, 0.015, self.rng)
            out = (out | debris).astype(np.uint8)
        return out

    def probe_seed(
        self,
        rule: Rule,
        seed: np.ndarray,
        base_score: float | None = None,
        budget=None,
        n_trials: int | None = None,
    ) -> AdversarialResult:
        ev = self.evaluator
        eng = ev.engine(rule)
        n_trials = n_trials or self.n_trials
        scores = []
        worst_seed = None
        worst = float("inf")
        for i in range(n_trials):
            s = self.perturb_seed(seed, i)
            ev.budget.evaluations += 1
            res = score_seeds(
                eng,
                [s],
                ev.causal_config,
                ev.budget,
                seed=int(self.rng.integers(0, 2**31)),
            )
            sc = float(res["score"])
            scores.append(sc)
            if sc < worst:
                worst = sc
                worst_seed = s
        mean = float(np.mean(scores)) if scores else 0.0
        base = float(base_score if base_score is not None else mean)
        return AdversarialResult(
            base_score=base,
            robust_score=float(0.5 * base + 0.5 * (0.5 * mean + 0.5 * worst)),
            worst_score=float(worst),
            worst_seed=worst_seed,
            n_trials=n_trials,
            surrogate_error=0.0,
            kind="seed",
        )

    # --------------------------------------------------- surrogate error search
    def probe_surrogate(
        self,
        rule: Rule,
        surrogate: OutcomeSurrogate,
        budget=None,
        n_trials: int | None = None,
    ) -> AdversarialResult:
        """Find rule perturbations where predicted score exceeds exact score."""
        ev = self.evaluator
        n_trials = n_trials or self.n_trials
        base_pred = surrogate.predict(rule).score_mean
        best_err = -1e9
        best_rule = rule
        best_actual = 0.0
        for _ in range(n_trials):
            cand = rule.mutate(
                self.rng,
                n_mutations=int(self.rng.integers(1, 4)),
                candidate_indices=np.arange(1, rule.table.size),
            )
            pred = surrogate.predict(cand).score_mean
            actual_ev = ev.evaluate(cand)
            err = pred - actual_ev.score
            if err > best_err:
                best_err = err
                best_rule = cand
                best_actual = actual_ev.score
        # always include the candidate itself for a robustness estimate
        base_ev = ev.evaluate(rule)
        robust = min(best_actual, base_ev.score)
        return AdversarialResult(
            base_score=float(base_ev.score),
            robust_score=float(0.5 * base_ev.score + 0.5 * robust),
            worst_score=float(best_actual),
            worst_seed=None,
            n_trials=n_trials,
            surrogate_error=float(max(0.0, best_err)),
            kind="surrogate",
        )
