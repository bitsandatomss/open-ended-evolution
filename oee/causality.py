"""Causal self-replication scoring and lineage reconstruction.

The central claim of this project is that counting similar-looking patterns
is not evidence of reproduction.  A child is counted only if:

1. it is a spatially distinct structure whose shape matches a phase of the
   parent's own trajectory;
2. ablating (or scrambling) the parent at the parent's time suppresses the
   child; and
3. blank-site sham removals do *not* suppress it. Use oee.assay for
   the stronger live-control protocol.

The test is repeated generation by generation: a confirmed child is
isolated, and must reproduce on its own.  Depth is therefore "validated
generations", not "number of copies seen".

Budget accounting is explicit so that learned surrogates can be compared
against exact search at equal exact-rollout cost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .engine import Engine
from .structures import (
    Component,
    extract_component,
    find_components,
    matches,
    population_stats,
    shape_distance,
    signature_similarity,
    track_parent,
)
from .tessellation import Tessellation


@dataclass
class Budget:
    evaluations: int = 0
    rollouts: int = 0
    cell_updates: int = 0
    steps: int = 0
    wall_time: float = 0.0

    def add(self, cell_updates: int, steps: int, wall: float = 0.0) -> None:
        self.rollouts += 1
        self.cell_updates += cell_updates
        self.steps += steps
        self.wall_time += wall

    def to_dict(self) -> dict:
        return {
            "evaluations": self.evaluations,
            "rollouts": self.rollouts,
            "cell_updates": self.cell_updates,
            "steps": self.steps,
            "wall_time": round(self.wall_time, 4),
        }


@dataclass
class CausalConfig:
    horizon: int = 24
    max_generations: int = 3
    n_partial_ablations: int = 2
    n_scramble_ablations: int = 2
    n_controls: int = 4
    match_similarity: float = 0.85
    min_size_ratio: float = 0.80
    max_parent_fraction: float = 0.20
    min_causal_effect: float = 0.50
    min_control_presence: float = 0.75
    locate_radius: float = 12.0
    noise: float = 0.0
    mutations_per_generation: int = 0
    isolate_offspring: bool = True
    stop_if_extinct: bool = True

    @classmethod
    def fast(cls) -> "CausalConfig":
        return cls(
            horizon=12,
            max_generations=2,
            n_partial_ablations=1,
            n_scramble_ablations=1,
            n_controls=2,
            locate_radius=10.0,
        )

    @classmethod
    def strict(cls) -> "CausalConfig":
        return cls(
            horizon=24,
            max_generations=3,
            n_partial_ablations=3,
            n_scramble_ablations=3,
            n_controls=6,
            locate_radius=14.0,
        )


@dataclass
class GenerationRecord:
    generation: int
    t0: int
    t1: int
    parent_size: int
    child_size: int
    parent_similarity: float
    causal_effect: float
    ablate_presence: float
    control_presence: float
    parent_present: bool
    child_centroid: list[float]
    parent_centroid: list[float]
    child_signature: str
    parent_descriptor: list[float]
    child_descriptor: list[float]
    n_matched_offspring: int
    confirmed: bool
    mutated_cells: int = 0
    reason: str = ""

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        return d


@dataclass
class LineageResult:
    depth: int
    confirmed_events: int
    generations: list[GenerationRecord] = field(default_factory=list)
    score: float = 0.0
    quality: float = 0.0
    inheritance_fidelity: float = 0.0
    variation: float = 0.0
    novelty: float = 0.0
    persistence: float = 0.0
    alive_fraction: float = 0.0
    final_n_components: int = 0
    final_max_component_fraction: float = 0.0
    final_entropy: float = 0.0
    reason: str = ""
    seed_index: int = 0
    frames: list[np.ndarray] | None = None

    @property
    def sustained(self) -> bool:
        """A causal lineage counts as self-replication only at depth >= 2."""
        return self.depth >= 2

    @property
    def behavior(self) -> list[float]:
        return [
            float(min(1.0, max(0.0, self.alive_fraction))),
            float(min(1.0, self.final_n_components / 50.0)),
            float(min(1.0, max(0.0, self.final_max_component_fraction))),
            float(min(1.0, max(0.0, self.final_entropy / np.log(50.0)))),
            float(min(1.0, self.depth / 3.0)),
            float(min(1.0, max(0.0, self.quality))),
        ]

    def to_dict(self, include_frames: bool = False) -> dict:
        return {
            "depth": self.depth,
            "confirmed_events": self.confirmed_events,
            "sustained": self.sustained,
            "score": round(float(self.score), 4),
            "quality": round(float(self.quality), 4),
            "inheritance_fidelity": round(float(self.inheritance_fidelity), 4),
            "variation": round(float(self.variation), 4),
            "novelty": round(float(self.novelty), 4),
            "persistence": round(float(self.persistence), 4),
            "alive_fraction": round(float(self.alive_fraction), 4),
            "reason": self.reason,
            "seed_index": self.seed_index,
            "generations": [g.to_dict() for g in self.generations],
            "frames": (
                [f.astype(np.uint8).tolist() for f in self.frames]
                if include_frames and self.frames is not None
                else None
            ),
        }


def _dilate_mask(mask: np.ndarray, tess: Tessellation, hops: int = 1) -> np.ndarray:
    out = mask.copy()
    frontier = mask.copy()
    for _ in range(hops):
        nb = tess.neighbors[frontier]
        frontier = np.zeros_like(mask)
        for j in range(nb.shape[1]):
            idx = nb[:, j]
            ok = idx >= 0
            frontier[idx[ok]] = True
        frontier &= ~out
        out |= frontier
    return out


class CausalReplicationTester:
    def __init__(
        self, engine: Engine, config: CausalConfig | None = None, seed: int = 0
    ):
        self.engine = engine
        self.tess = engine.tess
        self.cfg = config or CausalConfig()
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ API
    def test_seed(
        self,
        seed_state: np.ndarray,
        budget: Budget | None = None,
        seed_index: int = 0,
        record_frames: bool = False,
    ) -> LineageResult:
        cfg = self.cfg
        state = np.asarray(seed_state, dtype=np.uint8).reshape(-1).copy()
        n_cells = self.tess.n_cells
        if int(np.count_nonzero(state)) == 0:
            return LineageResult(0, 0, reason="empty seed", seed_index=seed_index)
        max_parent_size = max(2, int(cfg.max_parent_fraction * n_cells))

        generations: list[GenerationRecord] = []
        depth = 0
        current = state
        final_state = state
        total_steps = 0
        frames_out: list[np.ndarray] | None = [] if record_frames else None
        if record_frames:
            frames_out.append(state.reshape(self.tess.shape).copy())
        reason = "max generations reached"

        for g in range(cfg.max_generations):
            local_rng = np.random.default_rng(self.rng.integers(0, 2**31 - 1))
            frames = self._run_frames(current, cfg.horizon, budget, local_rng)
            final_state = frames[-1]
            parent_cells = np.flatnonzero(current)
            parent_mask = np.zeros(n_cells, dtype=bool)
            parent_mask[parent_cells] = True
            if parent_cells.size < 2 or parent_cells.size > max_parent_size:
                reason = f"parent size {parent_cells.size} outside [2, {max_parent_size}]"
                break

            tracked = track_parent(frames, self.tess, parent_mask)
            phases = self._parent_phases(frames, tracked)
            if not phases:
                reason = "could not track parent"
                break

            parent_end_mask, parent_present = tracked[-1]
            comps_end = find_components(frames[-1], self.tess)
            parent_centroid = self.tess.coords[parent_cells].mean(axis=0)
            pcoords = self.tess.coords[parent_cells]
            parent_diameter = float(
                np.linalg.norm(pcoords.max(axis=0) - pcoords.min(axis=0))
            )
            min_displacement = max(1.5, 0.25 * parent_diameter)
            candidates = [
                c
                for c in comps_end
                if not np.any(parent_end_mask[c.cells])
                and c.size >= 2
                and c.size <= max_parent_size
                and float(np.linalg.norm(c.centroid - parent_centroid))
                >= min_displacement
            ]
            child, sim, matched_phase = self._best_candidate(candidates, phases, n_cells)
            if child is None:
                reason = "no distinct shape-matched offspring"
                break
            n_matched = sum(
                1
                for c in candidates
                if matches(
                    c,
                    phases,
                    min_size_ratio=cfg.min_size_ratio,
                    min_similarity=cfg.match_similarity,
                    max_parent_fraction=cfg.max_parent_fraction,
                    n_cells=n_cells,
                )[0]
            )
            if not parent_present and n_matched < 2:
                reason = (
                    "offspring at parent's location, or parentless single copy: "
                    "not distinguishable from an oscillator/transient"
                )
                break

            causal = self._causal_test(
                current=current,
                child=child,
                parent_cells=parent_cells,
                phases=phases,
                budget=budget,
                local_rng=local_rng,
            )
            confirmed = (
                causal["effect"] >= cfg.min_causal_effect
                and causal["control_presence"] >= cfg.min_control_presence
                and causal["ablate_presence"] < 0.5
            )
            rec = GenerationRecord(
                generation=g,
                t0=total_steps,
                t1=total_steps + cfg.horizon,
                parent_size=int(parent_cells.size),
                child_size=int(child.size),
                parent_similarity=float(sim),
                causal_effect=float(causal["effect"]),
                ablate_presence=float(causal["ablate_presence"]),
                control_presence=float(causal["control_presence"]),
                parent_present=bool(parent_present),
                child_centroid=[float(v) for v in child.centroid],
                parent_centroid=[float(v) for v in parent_centroid],
                child_signature=child.signature.decode(errors="replace"),
                parent_descriptor=(
                    matched_phase or phases[0]
                ).descriptor(n_cells).tolist(),
                child_descriptor=child.descriptor(n_cells).tolist(),
                n_matched_offspring=int(n_matched),
                confirmed=bool(confirmed),
                reason=causal["reason"],
            )
            generations.append(rec)
            if not confirmed:
                reason = causal["reason"] or "causal test failed"
                if record_frames:
                    frames_out.extend(f.reshape(self.tess.shape) for f in frames[1:])
                break
            depth += 1
            total_steps += cfg.horizon
            if record_frames:
                frames_out.extend(f.reshape(self.tess.shape) for f in frames[1:])
            if not cfg.isolate_offspring:
                # continue in context: keep the original grid and updated t0
                current = frames[-1]
                break
            current = extract_component(frames[-1], child, self.tess)
            if int(np.count_nonzero(current)) < 2:
                reason = "offspring extraction failed"
                break
            if cfg.mutations_per_generation > 0:
                current, changed = self._mutate_offspring(
                    current, child, local_rng, cfg.mutations_per_generation
                )
                rec.mutated_cells = int(changed)
                if int(np.count_nonzero(current)) < 2:
                    reason = "offspring mutation extinct"
                    break

        alive_fraction = float(np.count_nonzero(final_state) / n_cells)
        stats = population_stats(final_state, self.tess)
        result = self._score(generations, depth, stats, reason, seed_index)
        result.frames = frames_out
        return result

    # -------------------------------------------------------------- helpers
    def _run_frames(
        self,
        state: np.ndarray,
        steps: int,
        budget: Budget | None,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        t0 = time.perf_counter()
        frames = self.engine.run_frames(
            state,
            steps,
            flip_prob=self.cfg.noise,
            rng=rng if self.cfg.noise > 0 else None,
        )
        if budget is not None:
            budget.add(self.engine.n_cells * steps, steps, time.perf_counter() - t0)
        return frames

    def _parent_phases(
        self, frames: Sequence[np.ndarray], tracked: Sequence[tuple[np.ndarray, bool]]
    ) -> list[Component]:
        phases: list[Component] = []
        seen: set[bytes] = set()
        for state, (mask, present) in zip(frames, tracked):
            if not present or not mask.any():
                continue
            comps = find_components(np.where(mask, state, 0), self.tess)
            if not comps:
                continue
            comp = max(comps, key=lambda c: c.size)
            if comp.signature not in seen and comp.size >= 2:
                seen.add(comp.signature)
                phases.append(comp)
        return phases

    def _best_candidate(
        self, candidates: Sequence[Component], phases: Sequence[Component], n_cells: int
    ) -> tuple[Component | None, float, Component | None]:
        best: Component | None = None
        best_phase: Component | None = None
        best_sim = 0.0
        for c in candidates:
            for phase in phases:
                ok, sim = matches(
                    c,
                    [phase],
                    min_size_ratio=self.cfg.min_size_ratio,
                    min_similarity=self.cfg.match_similarity,
                    max_parent_fraction=self.cfg.max_parent_fraction,
                    n_cells=n_cells,
                )
                if ok and (sim > best_sim or best is None):
                    best, best_phase, best_sim = c, phase, sim
        return best, best_sim, best_phase

    def _nearby_presence(
        self,
        state: np.ndarray,
        reference: Component,
        phases: Sequence[Component],
        radius: float,
    ) -> tuple[bool, int]:
        comps = find_components(state, self.tess)
        count = 0
        present = False
        for c in comps:
            ok, _ = matches(
                c,
                [reference, *phases],
                min_size_ratio=self.cfg.min_size_ratio,
                min_similarity=self.cfg.match_similarity,
                n_cells=self.tess.n_cells,
            )
            if not ok:
                continue
            count += 1
            if float(np.linalg.norm(c.centroid - reference.centroid)) <= radius:
                present = True
        return present, count

    def _causal_test(
        self,
        current: np.ndarray,
        child: Component,
        parent_cells: np.ndarray,
        phases: Sequence[Component],
        budget: Budget | None,
        local_rng: np.random.Generator,
    ) -> dict:
        cfg = self.cfg
        n_cells = self.tess.n_cells
        parent_mask = np.zeros(n_cells, dtype=bool)
        parent_mask[parent_cells] = True
        exclusion = _dilate_mask(parent_mask, self.tess, hops=2)
        outside = np.flatnonzero(~exclusion)
        n_remove = parent_cells.size

        presence: list[float] = []
        counts: list[int] = []
        # full ablation
        variants: list[np.ndarray] = []
        variants.append(np.zeros(parent_cells.size, dtype=np.uint8))
        for _ in range(cfg.n_partial_ablations):
            keep = local_rng.random(parent_cells.size) < 0.25
            vals = current[parent_cells].copy()
            vals[~keep] = 0
            variants.append(vals)
        for _ in range(cfg.n_scramble_ablations):
            vals = current[parent_cells].copy()
            n_states = self.engine.n_states
            vals = (vals + local_rng.integers(1, max(2, n_states), size=vals.size)) % n_states
            variants.append(vals.astype(np.uint8))

        for vals in variants:
            pert = current.copy()
            pert[parent_cells] = vals
            frames = self._run_frames(pert, cfg.horizon, budget, local_rng)
            present, cnt = self._nearby_presence(
                frames[-1], child, phases, cfg.locate_radius
            )
            presence.append(1.0 if present else 0.0)
            counts.append(cnt)
        ablate_presence = float(np.mean(presence))

        control_presence: list[float] = []
        control_counts: list[int] = []
        for _ in range(cfg.n_controls):
            pert = current.copy()
            if outside.size and n_remove > 0:
                n = min(n_remove, outside.size)
                chosen = local_rng.choice(outside, size=n, replace=False)
                pert[chosen] = 0
            frames = self._run_frames(pert, cfg.horizon, budget, local_rng)
            present, cnt = self._nearby_presence(
                frames[-1], child, phases, cfg.locate_radius
            )
            control_presence.append(1.0 if present else 0.0)
            control_counts.append(cnt)
        control = float(np.mean(control_presence))

        effect = control - ablate_presence
        reason = "confirmed"
        if ablate_presence >= 0.5:
            reason = "parent ablation does not suppress offspring"
        elif control < cfg.min_control_presence:
            reason = "sham replays also suppress offspring"
        elif effect < cfg.min_causal_effect:
            reason = f"causal effect too small ({effect:.2f})"
        return {
            "effect": float(effect),
            "ablate_presence": ablate_presence,
            "control_presence": control,
            "ablate_counts": counts,
            "control_counts": control_counts,
            "reason": reason,
        }

    def _mutate_offspring(
        self,
        state: np.ndarray,
        child: Component,
        rng: np.random.Generator,
        n_mutations: int,
    ) -> tuple[np.ndarray, int]:
        out = state.copy()
        candidates = np.unique(self.tess.nb_idx[child.cells])
        candidates = candidates[candidates < self.tess.n_cells]
        if candidates.size == 0:
            return out, 0
        n = min(int(n_mutations), int(candidates.size))
        chosen = rng.choice(candidates, size=n, replace=False)
        before = out[chosen].copy()
        if self.engine.n_states == 2:
            out[chosen] ^= 1
        else:
            offsets = rng.integers(1, self.engine.n_states, size=chosen.size)
            out[chosen] = (before + offsets) % self.engine.n_states
        changed = int(np.count_nonzero(out[chosen] != before))
        return out, changed

    def _score(
        self,
        generations: list[GenerationRecord],
        depth: int,
        stats: dict,
        reason: str,
        seed_index: int,
    ) -> LineageResult:
        alive_fraction = float(stats["alive_fraction"])
        final_n_components = int(stats["n_components"])
        final_max_component_fraction = float(stats["max_component"] / max(1, self.tess.n_cells))
        final_entropy = float(stats["component_size_entropy"])
        confirmed = [g for g in generations if g.confirmed]
        n = len(confirmed)
        if n == 0:
            return LineageResult(
                0,
                0,
                generations,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                alive_fraction,
                final_n_components,
                final_max_component_fraction,
                final_entropy,
                reason,
                seed_index,
            )
        quality = float(
            np.mean(
                [
                    max(0.0, min(1.0, g.causal_effect)) * g.control_presence
                    for g in confirmed
                ]
            )
        )
        fidelity = float(np.mean([g.parent_similarity for g in confirmed]))
        persistence = float(np.mean([1.0 if g.parent_present else 0.0 for g in confirmed]))
        sigs = {g.child_signature for g in confirmed}
        novelty = float(len(sigs) / max(1, n))
        # variation across confirmed offspring descriptors (zero for exact
        # deterministic lineages; non-zero in noisy or distributed regimes)
        descs = [np.asarray(g.child_descriptor, dtype=np.float32) for g in confirmed]
        if len(descs) > 1:
            d = [
                float(np.linalg.norm(descs[i] - descs[j]))
                for i in range(len(descs))
                for j in range(i + 1, len(descs))
            ]
            variation = float(np.mean(d))
        else:
            variation = 0.0
        depth_fraction = float(depth / max(1, self.cfg.max_generations))
        explosion_penalty = 20.0 * max(0.0, alive_fraction - 0.4)
        trivial_penalty = 0.0
        score = (
            10.0 * depth
            + 4.0 * quality
            + 2.0 * fidelity
            + 1.0 * novelty
            + 1.0 * persistence
            + 0.5 * min(variation, 1.0)
            - explosion_penalty
            - trivial_penalty
        )
        return LineageResult(
            depth=depth,
            confirmed_events=n,
            generations=generations,
            score=float(score),
            quality=quality,
            inheritance_fidelity=fidelity,
            variation=variation,
            novelty=novelty,
            persistence=persistence,
            alive_fraction=alive_fraction,
            final_n_components=final_n_components,
            final_max_component_fraction=final_max_component_fraction,
            final_entropy=final_entropy,
            reason=reason,
            seed_index=seed_index,
        )


def score_seeds(
    engine: Engine,
    seeds: Sequence[np.ndarray],
    config: CausalConfig | None = None,
    budget: Budget | None = None,
    seed: int = 0,
) -> dict:
    """Evaluate a rule on several seeds; returns aggregate and per-seed data."""
    tester = CausalReplicationTester(engine, config, seed=seed)
    results = [
        tester.test_seed(s, budget=budget, seed_index=i) for i, s in enumerate(seeds)
    ]
    depths = np.array([r.depth for r in results], dtype=np.float64)
    scores = np.array([r.score for r in results], dtype=np.float64)
    behaviors = np.array([r.behavior for r in results], dtype=np.float64)
    return {
        "score": float(scores.mean()),
        "best_score": float(scores.max()),
        "max_depth": int(depths.max()) if depths.size else 0,
        "mean_depth": float(depths.mean()) if depths.size else 0.0,
        "n_with_depth_ge_2": int((depths >= 2).sum()),
        "n_with_depth_ge_3": int((depths >= 3).sum()),
        "sustained_rate": float((depths >= 2).mean()) if depths.size else 0.0,
        "quality": float(np.mean([r.quality for r in results])),
        "fidelity": float(np.mean([r.inheritance_fidelity for r in results])),
        "variation": float(np.mean([r.variation for r in results])),
        "novelty": float(np.mean([r.novelty for r in results])),
        "behavior": behaviors.mean(axis=0).tolist() if behaviors.size else [],
        "best_seed_index": int(np.argmax(scores)) if scores.size else 0,
        "results": [r.to_dict() for r in results],
    }
