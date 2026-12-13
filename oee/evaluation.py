"""Candidate evaluation, validity gates, seeds, and exact budget accounting."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .causality import (
    Budget,
    CausalConfig,
    CausalReplicationTester,
    score_seeds,
)
from .engine import Engine
from .patterns import pattern_state, random_soup, seed_disk
from .rules import Rule
from .tessellation import Tessellation, square


@dataclass
class Evaluation:
    rule: Rule
    score: float
    raw_score: float
    depth: int
    sustained: bool
    valid: bool
    metrics: dict
    behavior: list[float]
    wall: float = 0.0
    cache_hit: bool = False
    reason: str = ""

    @property
    def variation(self) -> float:
        return float(self.metrics.get("variation", 0.0))

    @property
    def novelty(self) -> float:
        return float(self.metrics.get("novelty", 0.0))

    @property
    def variation_screen(self) -> bool:
        return bool(
            self.sustained
            and self.variation >= 0.05
            and self.novelty >= 0.05
        )

    @property
    def first_parent_size(self) -> int:
        results = self.metrics.get("results", [])
        if not results:
            return 0
        best = int(self.metrics.get("best_seed_index", 0))
        if best >= len(results):
            best = 0
        gens = results[best].get("generations", [])
        return int(gens[0].get("parent_size", 0)) if gens else 0

    def to_dict(self) -> dict:
        return {
            "digest": self.rule.digest,
            "score": round(float(self.score), 4),
            "raw_score": round(float(self.raw_score), 4),
            "depth": int(self.depth),
            "sustained": bool(self.sustained),
            "valid": bool(self.valid),
            "behavior": [round(float(v), 4) for v in self.behavior],
            "wall": round(float(self.wall), 4),
            "reason": self.reason,
            "rule": self.rule.to_bytes().hex(),
            "variation": round(float(self.variation), 4),
            "novelty": round(float(self.novelty), 4),
            "variation_screen": bool(self.variation_screen),
            "first_parent_size": int(self.first_parent_size),
        }


def make_tessellation(
    shape: int = 24, kind: str = "square", n_states: int = 2
) -> Tessellation:
    if kind == "square":
        tess = square(shape, shape, "moore", periodic=True)
    elif kind == "hex":
        from .tessellation import hex_grid

        tess = hex_grid(shape, shape if shape % 2 == 0 else shape + 1)
    elif kind == "triangular":
        from .tessellation import triangular

        tess = triangular(shape // 2, shape // 2)
    else:
        raise ValueError(f"unknown tessellation {kind}")
    if n_states != tess.n_states:
        from dataclasses import replace

        tess = replace(tess, n_states=n_states)
    return tess


def make_seeds(
    family: str,
    tess: Tessellation,
    seed: int = 0,
    n_soup: int = 2,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    if tess.kind == "triangular":
        if family in {"replicator", "compact", "compact4", "disk"}:
            return [seed_disk(tess, r) for r in (1.0, 1.6, 2.2)]
        if family == "soup":
            return [random_soup(tess, 0.08, rng) for _ in range(n_soup)]
        return [
            seed_disk(tess, 1.6),
            random_soup(tess, 0.08, rng),
        ]
    h, w = tess.shape

    def shift(s: np.ndarray, oy: int, ox: int) -> np.ndarray:
        return np.roll(s.reshape(h, w), shift=(oy, ox), axis=(0, 1)).ravel()

    def block(k: int, oy: int = 0, ox: int = 0) -> np.ndarray:
        s = np.zeros(tess.n_cells, dtype=np.uint8)
        cy, cx = h // 2, w // 2
        y0 = cy - k // 2 + oy
        x0 = cx - k // 2 + ox
        for y in range(k):
            for x in range(k):
                s[((y0 + y) % h) * w + ((x0 + x) % w)] = 1
        return s

    oy, ox = 0, 0
    if seed != 0:
        lim = max(1, h // 4)
        oy, ox = (int(rng.integers(-lim, lim + 1)), int(rng.integers(-lim, lim + 1)))

    if family == "replicator":
        base = pattern_state("highlife_replicator", tess)
        seeds = [
            shift(base, oy, ox),
            shift(pattern_state("highlife_replicator", tess, offset=(2, 2)), oy, ox),
        ]
        alive = np.flatnonzero(base)
        for n_flip in (1, 2):
            s = base.copy()
            s[alive[:n_flip]] ^= 1
            seeds.append(shift(s, oy, ox))
        return seeds
    if family == "compact":
        return [shift(block(3), oy, ox), shift(block(2), oy, ox), shift(seed_disk(tess, 2.0, state=1), oy, ox)]
    if family == "compact4":
        return [
            shift(block(3), oy, ox),
            shift(block(2), oy, ox),
            shift(seed_disk(tess, 2.0), oy, ox),
            shift(block(1), oy, ox),
        ]
    if family == "disk":
        return [shift(seed_disk(tess, r), oy, ox) for r in (1.5, 2.0, 3.0)]
    if family == "soup":
        return [random_soup(tess, 0.08, rng) for _ in range(n_soup)]
    if family == "mixed":
        return [
            shift(block(3), oy, ox),
            shift(block(2), oy, ox),
            shift(seed_disk(tess, 2.0), oy, ox),
            random_soup(tess, 0.08, rng),
        ]
    raise ValueError(f"unknown seed family {family}")


class Evaluator:
    """Exact evaluator of rule genomes with caching and validity gates."""

    def __init__(
        self,
        track: str = "scratch",
        shape: int = 24,
        kind: str = "square",
        seed_family: str | None = None,
        causal_config: CausalConfig | None = None,
        eval_seed: int = 0,
        require_quiescent: bool = True,
        n_states: int = 2,
    ):
        self.track = track
        self.n_states = int(n_states)
        self.tess = make_tessellation(shape, kind, self.n_states)
        self.kind = kind
        if seed_family is None:
            seed_family = "replicator" if track == "refine" else "compact"
        self.seed_family = seed_family
        self.seeds = make_seeds(seed_family, self.tess, eval_seed)
        self.causal_config = causal_config or CausalConfig(
            horizon=12,
            max_generations=2,
            n_partial_ablations=1,
            n_scramble_ablations=1,
            n_controls=2,
            locate_radius=10.0,
        )
        self.require_quiescent = require_quiescent
        self.budget = Budget()
        self.cache: dict[str, Evaluation] = {}
        self.cache_hits = 0
        self._quiescent_cache: dict[str, bool] = {}
        self._empty = np.zeros(self.tess.n_cells, dtype=np.uint8)

    # --------------------------------------------------------------- helpers
    def engine(self, rule: Rule) -> Engine:
        return Engine(self.tess, rule)

    def quiescent(self, rule: Rule) -> bool:
        if not self.require_quiescent:
            return True
        key = rule.digest
        if key in self._quiescent_cache:
            return self._quiescent_cache[key]
        try:
            eng = self.engine(rule)
        except ValueError:
            self._quiescent_cache[key] = False
            return False
        steps = 1  # A quiescent background is a fixed point.
        t0 = time.perf_counter()
        out = eng.run(self._empty, steps).final
        self.budget.add(self.tess.n_cells * steps, steps, time.perf_counter() - t0)
        ok = int(np.count_nonzero(out)) == 0
        self._quiescent_cache[key] = ok
        return ok

    def initial_rule(self, rng: np.random.Generator) -> Rule:
        if self.track == "refine":
            if self.n_states != 2:
                raise ValueError("the HighLife refine track requires n_states=2")
            return Rule.from_bs({3, 6}, {2, 3})
        # quiescent random rule: no birth at zero neighbours
        for _ in range(1000):
            rule = Rule.random(self.tess, "count", rng)
            if rule.table.size > 0 and int(rule.table[0]) == 0:
                return rule
        raise RuntimeError("could not sample a quiescent rule")

    def evaluate(self, rule: Rule, count_budget: bool = True) -> Evaluation:
        key = rule.digest
        if key in self.cache:
            self.cache_hits += 1
            ev = self.cache[key]
            return Evaluation(
                **{**ev.__dict__, "cache_hit": True}
            )
        t_start = time.perf_counter()
        self.budget.evaluations += 1
        if not self.quiescent(rule):
            ev = Evaluation(
                rule=rule,
                score=0.0,
                raw_score=0.0,
                depth=0,
                sustained=False,
                valid=False,
                metrics={"reason": "non-quiescent background"},
                behavior=[0.0] * 6,
                wall=time.perf_counter() - t_start,
                reason="non-quiescent background",
            )
            self.cache[key] = ev
            return ev
        try:
            eng = self.engine(rule)
        except ValueError as exc:
            ev = Evaluation(
                rule=rule,
                score=0.0,
                raw_score=0.0,
                depth=0,
                sustained=False,
                valid=False,
                metrics={"reason": str(exc)},
                behavior=[0.0] * 6,
                wall=time.perf_counter() - t_start,
                reason=str(exc),
            )
            self.cache[key] = ev
            return ev

        metrics = score_seeds(
            eng,
            self.seeds,
            self.causal_config,
            self.budget,
            seed=int(rule.digest[:8], 16) % (2**31),
        )
        raw = float(metrics["score"])
        sustained = int(metrics["n_with_depth_ge_2"])
        max_depth = int(metrics["max_depth"])
        score = raw + 3.0 * sustained + 1.5 * max_depth
        ev = Evaluation(
            rule=rule,
            score=float(score),
            raw_score=raw,
            depth=max_depth,
            sustained=sustained > 0,
            valid=True,
            metrics=metrics,
            behavior=list(metrics["behavior"]),
            wall=time.perf_counter() - t_start,
            reason="ok",
        )
        self.cache[key] = ev
        return ev

    def state_dict(self) -> dict:
        return {
            "track": self.track,
            "tessellation": self.tess.describe(),
            "seed_family": self.seed_family,
            "n_seeds": len(self.seeds),
            "causal": self.causal_config.__dict__,
            "budget": self.budget.to_dict(),
            "unique_evaluations": len(self.cache),
            "cache_hits": self.cache_hits,
        }
