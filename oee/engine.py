"""Exact cellular-automaton engine.

All rollouts are exact, deterministic (unless noise is requested) and
vectorised over cells.  The engine is deliberately small: the interesting
part of this project is what we do with exact rollouts, not the rollout
itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .rules import Rule, count_indices
from .tessellation import Tessellation


@dataclass
class Trajectory:
    final: np.ndarray
    frames: list[np.ndarray] | None = None
    steps_run: int = 0
    cell_updates: int = 0
    extinct: bool = False

    def frame(self, t: int) -> np.ndarray:
        if self.frames is None:
            raise ValueError("trajectory has no recorded frames")
        return self.frames[t]


class Engine:
    """Vectorised graph-CA engine for a fixed tessellation and rule encoding."""

    def __init__(self, tess: Tessellation, rule: Rule):
        if rule.kind not in {"count", "orbit"}:
            raise ValueError(f"unsupported rule kind {rule.kind}")
        self.tess = tess
        self.rule = rule
        self.n_states = rule.n_states
        self.n_cells = tess.n_cells
        self.degree = tess.degree
        self._padded = np.empty(self.n_cells + 1, dtype=np.uint8)
        self._powers = self.n_states ** np.arange(self.degree, dtype=np.int64)
        self._orbit = tess.orbit_map if rule.kind == "orbit" else None
        expected = self.n_entries
        if rule.size != expected:
            raise ValueError(
                f"rule table has {rule.size} entries, expected {expected} "
                f"for kind={rule.kind}, degree={self.degree}, "
                f"n_states={self.n_states} on {tess.name}"
            )

    @property
    def n_entries(self) -> int:
        if self.rule.kind == "count":
            return self.tess.count_table_size()
        return int(self.tess.n_orbits)

    # ------------------------------------------------------------------ gates
    def step(self, state: np.ndarray) -> np.ndarray:
        self._padded[:-1] = state
        self._padded[-1] = 0
        nb = self._padded[self.tess.nb_idx]
        if self.rule.kind == "orbit":
            raw = state.astype(np.int64) * (self.n_states ** self.degree)
            raw += nb.astype(np.int64) @ self._powers
            return self.rule.table[self._orbit[raw]].astype(np.uint8)
        # count / outer-totalistic encoding
        center = state.astype(np.int64)
        if self.n_states == 2:
            counts = nb.sum(axis=1, dtype=np.int64)
            idx = center * (self.degree + 1) + counts
            return self.rule.table[idx].astype(np.uint8)
        counts = np.stack(
            [(nb == s).sum(axis=1, dtype=np.int64) for s in range(1, self.n_states)],
            axis=1,
        )
        idx = count_indices(center, counts, self.n_states, self.degree)
        return self.rule.table[idx].astype(np.uint8)

    def step_noisy(
        self, state: np.ndarray, flip_prob: float, rng: np.random.Generator
    ) -> np.ndarray:
        nxt = self.step(state)
        if flip_prob > 0.0:
            mask = rng.random(nxt.shape[0]) < flip_prob
            if mask.any():
                nxt = nxt.copy()
                shifted = (nxt[mask] + rng.integers(1, self.n_states, size=mask.sum()))
                nxt[mask] = shifted % self.n_states
        return nxt

    # --------------------------------------------------------------- rollouts
    def run(
        self,
        state: np.ndarray,
        steps: int,
        record: bool = False,
        record_every: int = 1,
        flip_prob: float = 0.0,
        rng: np.random.Generator | None = None,
        stop_if_extinct: bool = True,
        stop_if_saturated: float | None = 0.95,
    ) -> Trajectory:
        state = np.asarray(state, dtype=np.uint8).reshape(-1).copy()
        if state.size != self.n_cells:
            raise ValueError(
                f"state has {state.size} cells, tessellation has {self.n_cells}"
            )
        frames: list[np.ndarray] | None = [state.copy()] if record else None
        cur = state
        extinct = False
        updates = 0
        steps_run = 0
        for t in range(steps):
            if flip_prob > 0.0:
                if rng is None:
                    rng = np.random.default_rng()
                cur = self.step_noisy(cur, flip_prob, rng)
            else:
                cur = self.step(cur)
            updates += self.n_cells
            steps_run = t + 1
            alive = int(np.count_nonzero(cur))
            if stop_if_extinct and alive == 0:
                extinct = True
                if record:
                    while len(frames) - 1 < steps_run:
                        frames.append(cur.copy())
                break
            if stop_if_saturated is not None and alive >= stop_if_saturated * self.n_cells:
                if record:
                    frames.append(cur.copy())
                break
            if record and (steps_run % record_every == 0):
                frames.append(cur.copy())
        if record and (frames is None or len(frames) == 0):
            frames = [cur.copy()]
        return Trajectory(
            final=cur,
            frames=frames,
            steps_run=steps_run,
            cell_updates=updates,
            extinct=extinct,
        )

    def run_frames(
        self,
        state: np.ndarray,
        steps: int,
        flip_prob: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> list[np.ndarray]:
        traj = self.run(
            state,
            steps,
            record=True,
            flip_prob=flip_prob,
            rng=rng,
            stop_if_extinct=False,
            stop_if_saturated=None,
        )
        frames = traj.frames or []
        # pad frames if the run stopped early; callers index by absolute time
        if len(frames) < steps + 1:
            pad = frames[-1] if frames else state
            while len(frames) < steps + 1:
                frames.append(pad.copy())
        return frames


def rollout_steps(engine: Engine, state: np.ndarray, steps: int, **kwargs) -> np.ndarray:
    return engine.run(state, steps, **kwargs).final


def frames_to_array(frames: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    return np.stack([f.reshape(shape) for f in frames], axis=0)
