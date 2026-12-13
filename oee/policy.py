"""Goal-conditioned design policy (REINFORCE) over structured rule edits.

The policy does not choose a whole rule table at once.  It chooses a short
sequence of interpretable edits (flip entries in a region of the table,
randomise a symmetry block, restart from the archive, ...).  This keeps the
search space structured and makes the learned strategy transferable across
rule families and tessellations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .evaluation import Evaluator
from .rules import Rule


class PolicyNet:
    def __init__(
        self,
        d_in: int,
        n_actions: int,
        hidden: int = 64,
        seed: int = 0,
        lr: float = 2e-3,
    ):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), size=(d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), size=(hidden, n_actions))
        self.b2 = np.zeros(n_actions)
        self.lr = lr
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self._t = 0

    @property
    def params(self) -> list[np.ndarray]:
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = x @ self.W1 + self.b1
        h = np.tanh(z)
        logits = h @ self.W2 + self.b2
        return logits, h

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max()
        e = np.exp(z)
        return e / e.sum()

    def act(
        self, x: np.ndarray, rng: np.random.Generator, greedy: bool = False
    ) -> tuple[int, float, float, tuple]:
        logits, h = self.forward(x)
        p = self.softmax(logits)
        entropy = float(-(p * np.log(p + 1e-12)).sum())
        if greedy:
            action = int(np.argmax(p))
        else:
            action = int(rng.choice(p.size, p=p))
        logp = float(np.log(p[action] + 1e-12))
        return action, logp, entropy, (x.copy(), h, action, p)

    def update(
        self,
        caches: Sequence[tuple],
        advantages: Sequence[float],
        entropy_beta: float = 0.01,
    ) -> float:
        if not caches:
            return 0.0
        adv = np.asarray(advantages, dtype=np.float64)
        if adv.std() > 1e-8:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        gW1 = np.zeros_like(self.W1)
        gb1 = np.zeros_like(self.b1)
        gW2 = np.zeros_like(self.W2)
        gb2 = np.zeros_like(self.b2)
        n = len(caches)
        for cache, a in zip(caches, adv):
            x, h, action, p = cache
            logp = np.log(p + 1e-12)
            H = float(-(p * logp).sum())
            onehot = np.zeros_like(p)
            onehot[action] = 1.0
            dlogits = p * (a + entropy_beta * (logp + H)) - a * onehot
            gW2 += np.outer(h, dlogits)
            gb2 += dlogits
            dh = (dlogits @ self.W2.T) * (1.0 - h * h)
            gW1 += np.outer(x, dh)
            gb1 += dh
        grads = [gW1 / n, gb1 / n, gW2 / n, gb2 / n]
        self._t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for p, g, m, v in zip(self.params, grads, self._m, self._v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            mhat = m / (1 - b1**self._t)
            vhat = v / (1 - b2**self._t)
            p -= self.lr * mhat / (np.sqrt(vhat) + eps)
        return float(np.mean(adv))


@dataclass
class ActionContext:
    evaluator: Evaluator
    best: Rule | None = None
    archive: list[Rule] = field(default_factory=list)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())
    last_score: float = 0.0
    best_score: float = 0.0
    start_score: float = 0.0
    evals: int = 0
    budget: int = 100
    since_improvement: int = 0


@dataclass
class Proposal:
    rule: Rule
    logp: float
    entropy: float
    caches: list[tuple]
    actions: list[int]
    base: Rule
    n_edits: int


class DesignPolicy:
    def __init__(
        self,
        evaluator: Evaluator,
        n_actions: int = 32,
        hidden: int = 64,
        seed: int = 0,
        max_edits: int = 3,
        lr: float = 2e-3,
        entropy_beta: float = 0.02,
    ):
        self.evaluator = evaluator
        self.tess = evaluator.tess
        self.n_actions = n_actions
        self.max_edits = max_edits
        self.entropy_beta = entropy_beta
        self.rng = np.random.default_rng(seed)
        self.net = PolicyNet(
            self.feature_dim(), n_actions, hidden=hidden, seed=seed, lr=lr
        )
        self._eligible = np.array(
            [i for i in range(self._n_entries()) if i != 0], dtype=np.int64
        )
        self._buckets = np.array_split(self._eligible, 8)
        self._bucket_lookup = np.empty(self._n_entries(), dtype=np.int64)
        self._bucket_lookup[:] = -1
        for bi, bucket in enumerate(self._buckets):
            self._bucket_lookup[bucket] = bi

    def _n_entries(self) -> int:
        n_states = self.tess.n_states
        if self.evaluator.track == "refine":
            return 18
        return self.tess.count_table_size()

    @staticmethod
    def feature_dim() -> int:
        return 23

    # ------------------------------------------------------------- features
    def featurize(
        self, rule: Rule, ctx: ActionContext, step: int, max_steps: int
    ) -> np.ndarray:
        f = rule.features(max_dim=12)  # 5 summary + up to 12 table dims
        base = np.zeros(23, dtype=np.float64)
        base[: min(17, f.size)] = f[:17]
        base[17] = min(1.0, ctx.evals / max(1, ctx.budget))
        base[18] = np.tanh(ctx.last_score / 20.0)
        base[19] = np.tanh(ctx.best_score / 20.0)
        base[20] = min(1.0, ctx.since_improvement / 30.0)
        base[21] = step / max(1, max_steps)
        base[22] = min(1.0, len(ctx.archive) / 20.0)
        return base

    # --------------------------------------------------------------- actions
    def _restart_rule(self, ctx: ActionContext, mode: int) -> Rule:
        if mode == 24 and ctx.best is not None:
            return ctx.best
        if mode == 25 and ctx.archive:
            return ctx.archive[int(self.rng.integers(0, len(ctx.archive)))]
        if mode == 27:
            return ctx.best if ctx.best is not None else self.evaluator.initial_rule(self.rng)
        if mode == 26:
            return self.evaluator.initial_rule(self.rng)
        return ctx.best if ctx.best is not None else self.evaluator.initial_rule(self.rng)

    def apply_action(self, rule: Rule, action: int, ctx: ActionContext) -> Rule:
        n = self._n_entries()
        if action >= 24:
            base = self._restart_rule(ctx, action)
            if action == 29:
                base = self._randomise_half(base, center=0)
            elif action == 30:
                base = self._randomise_half(base, center=1)
            elif action == 31 and ctx.best is not None:
                base = self._copy_bucket(base, ctx.best, int(self.rng.integers(0, 8)))
            return base
        op = action // 8
        bucket = self._buckets[action % 8]
        if bucket.size == 0:
            return rule
        table = rule.table.copy()
        n_states = rule.n_states
        if op == 0:
            idx = int(self.rng.choice(bucket))
            table[idx] = self._other_value(int(table[idx]), n_states)
        elif op == 1:
            for idx in self.rng.choice(bucket, size=min(2, bucket.size), replace=False):
                table[idx] = self._other_value(int(table[idx]), n_states)
        elif op == 2:
            for idx in self.rng.choice(bucket, size=min(4, bucket.size), replace=False):
                table[idx] = int(self.rng.integers(0, n_states))
        else:
            vals = self.rng.integers(0, n_states, size=bucket.size)
            table[bucket] = vals
        table[0] = 0  # keep the quiescent background quiescent
        return Rule(rule.kind, n_states, table, rule.encoding)

    def _other_value(self, old: int, n_states: int) -> int:
        if n_states <= 1:
            return 0
        new = int(self.rng.integers(0, n_states - 1))
        return new + 1 if new >= old else new

    def _randomise_half(self, rule: Rule, center: int) -> Rule:
        n = self._n_entries()
        table = rule.table.copy()
        if n == 18:
            lo, hi = (9, 18) if center == 1 else (1, 9)
        else:
            half = n // 2
            lo, hi = (half, n) if center == 1 else (1, half)
        table[lo:hi] = self.rng.integers(0, rule.n_states, size=hi - lo)
        table[0] = 0
        return Rule(rule.kind, rule.n_states, table, rule.encoding)

    def _copy_bucket(self, rule: Rule, source: Rule, bucket: int) -> Rule:
        if source.table.size != rule.table.size:
            return rule
        table = rule.table.copy()
        idx = self._buckets[bucket]
        table[idx] = source.table[idx]
        table[0] = 0
        return Rule(rule.kind, rule.n_states, table, rule.encoding)

    # ------------------------------------------------------------- proposals
    def propose(self, ctx: ActionContext, base: Rule | None = None) -> Proposal:
        if base is None:
            u = self.rng.random()
            if ctx.best is not None and u < 0.65:
                base = ctx.best
            elif ctx.archive and u < 0.85:
                base = ctx.archive[int(self.rng.integers(0, len(ctx.archive)))]
            else:
                base = ctx.best or self.evaluator.initial_rule(self.rng)
        rule = base
        caches: list[tuple] = []
        actions: list[int] = []
        logps: list[float] = []
        entropies: list[float] = []
        n_edits = int(self.rng.integers(1, self.max_edits + 1))
        for step in range(n_edits):
            x = self.featurize(rule, ctx, step, n_edits)
            action, logp, ent, cache = self.net.act(x, self.rng)
            rule = self.apply_action(rule, action, ctx)
            caches.append(cache)
            actions.append(action)
            logps.append(logp)
            entropies.append(ent)
        return Proposal(
            rule=rule,
            logp=float(np.sum(logps)),
            entropy=float(np.mean(entropies)),
            caches=caches,
            actions=actions,
            base=base,
            n_edits=n_edits,
        )

    def update(self, proposals: Sequence[Proposal], rewards: Sequence[float]) -> float:
        caches: list[tuple] = []
        advantages: list[float] = []
        for prop, reward in zip(proposals, rewards):
            for c in prop.caches:
                caches.append(c)
                advantages.append(reward)
        return self.net.update(caches, advantages, self.entropy_beta)
