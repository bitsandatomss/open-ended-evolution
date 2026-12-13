"""Structures: connected components, shape signatures, tracking, novelty.

A "structure" here is a connected component of non-background cells in the
cell graph.  Components are described by translation-invariant shape
signatures (and optionally rotation/reflection invariance) plus coarse
geometric descriptors.  Causal replication is defined at this level: a
child must be a *distinct* component, not merely a new pixel of the parent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .tessellation import Tessellation

D4_2D = [
    lambda y, x: (y, x),
    lambda y, x: (-x, y),
    lambda y, x: (-y, -x),
    lambda y, x: (x, -y),
    lambda y, x: (y, -x),
    lambda y, x: (-y, x),
    lambda y, x: (x, y),
    lambda y, x: (-x, -y),
]

D6_2D = list(D4_2D) + [
    lambda y, x: (0.5 * y + math.sqrt(3) / 2 * x, -math.sqrt(3) / 2 * y + 0.5 * x),
    lambda y, x: (0.5 * y - math.sqrt(3) / 2 * x, math.sqrt(3) / 2 * y + 0.5 * x),
    lambda y, x: (-0.5 * y + math.sqrt(3) / 2 * x, -math.sqrt(3) / 2 * y - 0.5 * x),
    lambda y, x: (-0.5 * y - math.sqrt(3) / 2 * x, math.sqrt(3) / 2 * y - 0.5 * x),
]


def _transform_set(kind: str):
    if kind.startswith("square"):
        return D4_2D
    if kind == "hex":
        return D6_2D
    return [lambda y, x: (y, x)]


def _normalise_offsets(offs: np.ndarray, states: np.ndarray, transform) -> tuple:
    t = np.array([transform(float(y), float(x)) for y, x in offs])
    t = np.round(t - t.min(axis=0), 3)
    order = np.lexsort((t[:, 1], t[:, 0]))
    return tuple(
        (float(t[i, 0]), float(t[i, 1]), int(states[i])) for i in order
    )


@dataclass
class Component:
    label: int
    cells: np.ndarray
    size: int
    centroid: np.ndarray
    coords: np.ndarray
    states: np.ndarray
    canonical: tuple
    signature: bytes
    bbox: tuple[float, float, float, float]
    n_states: int = 2

    def descriptor(self, n_cells: int | None = None) -> np.ndarray:
        c = self.coords - self.coords.mean(axis=0)
        r = np.linalg.norm(c, axis=1)
        h = self.bbox[2] - self.bbox[0] + 1.0
        w = self.bbox[3] - self.bbox[1] + 1.0
        size_feat = self.size / (n_cells if n_cells else 1.0)
        state_fracs = [
            float(np.mean(self.states == s)) for s in range(1, max(2, self.n_states))
        ]
        return np.array(
            [
                size_feat,
                min(h / max(w, 1e-6), 10.0),
                min(w / max(h, 1e-6), 10.0),
                self.size / max(h * w, 1.0),
                float(r.mean()),
                float(r.std()),
                float(self.size) ** 0.5,
                *state_fracs,
            ],
            dtype=np.float32,
        )


def find_components(state: np.ndarray, tess: Tessellation) -> list[Component]:
    active = np.flatnonzero(state)
    if active.size == 0:
        return []
    if tess.kind.startswith("square") and tess.meta.get("offsets") is not None:
        # raster fast path; 8-connectivity for Moore, 4 for von Neumann
        from scipy import ndimage

        h, w = tess.shape
        mask = state.reshape(h, w) != 0
        if tess.degree == 8:
            structure = np.ones((3, 3), dtype=np.int8)
        else:
            structure = ndimage.generate_binary_structure(2, 1)
        lab, n_comp = ndimage.label(mask, structure=structure)
        groups = [np.flatnonzero(lab.ravel() == lid) for lid in range(1, n_comp + 1)]
    else:
        adj = tess.adjacency
        sub = adj[active][:, active]
        n_comp, labels = connected_components(sub, directed=False)
        groups = [active[labels == lid] for lid in range(n_comp)]
    out: list[Component] = []
    for lid, cells in enumerate(groups):
        coords = tess.coords[cells]
        states = state[cells]
        offs = np.round(coords - coords.mean(axis=0), 3)
        sig = repr(
            tuple(
                sorted(
                    (float(y), float(x), int(s))
                    for (y, x), s in zip(offs, states)
                )
            )
        ).encode()
        bbox = (
            float(coords[:, 0].min()),
            float(coords[:, 1].min()),
            float(coords[:, 0].max()),
            float(coords[:, 1].max()),
        )
        out.append(
            Component(
                label=lid,
                cells=cells,
                size=int(cells.size),
                centroid=coords.mean(axis=0),
                coords=coords,
                states=states,
                canonical=(),
                signature=sig,
                bbox=bbox,
                n_states=tess.n_states,
            )
        )
    return out


def signature_similarity(a: Component, b: Component) -> float:
    """Similarity in [0, 1] under translation and tessellation symmetries."""
    if a.size == 0 or b.size == 0:
        return 0.0
    size_ratio = min(a.size, b.size) / max(a.size, b.size)
    transforms = _transform_set("square")  # a superset for shape comparison
    best = 0.0
    for t in transforms:
        sa = set(
            (round(float(y), 2), round(float(x), 2))
            for y, x, _ in _normalise_offsets(a.coords - a.coords.mean(0), a.states, t)
        )
        sb = set(
            (round(float(y), 2), round(float(x), 2))
            for y, x, _ in _normalise_offsets(b.coords - b.coords.mean(0), b.states, t)
        )
        inter = len(sa & sb)
        union = len(sa | sb)
        jaccard = inter / union if union else 1.0
        best = max(best, jaccard)
    return float(size_ratio * best)


def shape_distance(a: Component, b: Component) -> float:
    return float(1.0 - signature_similarity(a, b))


def matches(
    child: Component,
    parent_phases: Sequence[Component],
    min_size_ratio: float = 0.8,
    min_similarity: float = 0.85,
    max_parent_fraction: float = 0.25,
    n_cells: int | None = None,
) -> tuple[bool, float]:
    if child.size < 2:
        return False, 0.0
    if n_cells is not None and child.size > max_parent_fraction * n_cells:
        return False, 0.0
    best = 0.0
    for p in parent_phases:
        if child.size < min_size_ratio * p.size:
            continue
        best = max(best, signature_similarity(child, p))
    return best >= min_similarity, float(best)


@dataclass
class LineageFrame:
    t: int
    components: list[Component]
    parent_mask: np.ndarray
    parent_present: bool
    parent_phases: list[Component]
    parent_centroid: np.ndarray


def track_parent(
    frames: Sequence[np.ndarray], tess: Tessellation, start_mask: np.ndarray
) -> list[tuple[np.ndarray, bool]]:
    """Track the parent's cell mask forward by overlap.

    Returns (mask, present) for each frame.  If the parent splits we follow
    the largest overlapping fragment.  This is used only to define the
    parent's phase set and to exclude it from offspring candidates; the
    causal test itself does not depend on this tracking.
    """
    n = tess.n_cells
    adj = tess.adjacency
    mask = start_mask.copy()
    tracked: list[tuple[np.ndarray, bool]] = []
    prev = mask
    for state in frames:
        active = np.flatnonzero(state)
        if active.size == 0:
            tracked.append((np.zeros(n, dtype=bool), False))
            prev = np.zeros(n, dtype=bool)
            continue
        sub = adj[active][:, active]
        n_comp, labels = connected_components(sub, directed=False)
        best = None
        best_overlap = 0
        prev_idx = np.flatnonzero(prev)
        if prev_idx.size:
            prev_lookup = np.zeros(n, dtype=np.int64)
            for i, p in enumerate(prev_idx):
                prev_lookup[p] = i + 1
            sub_prev = prev_lookup[active]
            for lid in range(n_comp):
                cells = active[labels == lid]
                overlap = int(np.count_nonzero(sub_prev[labels == lid]))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best = cells
        elif active.size:
            best = active
        if best is None or best_overlap == 0:
            tracked.append((np.zeros(n, dtype=bool), False))
            prev = np.zeros(n, dtype=bool)
        else:
            new_mask = np.zeros(n, dtype=bool)
            new_mask[best] = True
            tracked.append((new_mask, True))
            prev = new_mask
    return tracked


def component_from_mask(
    state: np.ndarray, mask: np.ndarray, tess: Tessellation
) -> Component | None:
    comps = find_components(np.where(mask, state, 0), tess)
    if not comps:
        return None
    return max(comps, key=lambda c: c.size)


def extract_component(
    state: np.ndarray, comp: Component, tess: Tessellation, pad: int = 2
) -> np.ndarray:
    """Copy a component onto an otherwise empty grid, roughly centred."""
    out = np.zeros_like(state)
    if tess.kind.startswith("square") or tess.kind == "hex":
        h, w = tess.shape
        rows = np.rint(comp.coords[:, 0]).astype(int)
        cols = np.rint(comp.coords[:, 1]).astype(int)
        cy, cx = int(round(comp.centroid[0])), int(round(comp.centroid[1]))
        ty, tx = h // 2, w // 2
        ny = (rows - cy + ty) % h
        nx = (cols - cx + tx) % w
        out[ny * w + nx] = comp.states
    else:
        shift = tess.coords.mean(axis=0) - comp.centroid
        target = tess.coords + shift
        # nearest cell assignment via a small brute-force KD-tree
        from scipy.spatial import cKDTree

        tree = cKDTree(tess.coords)
        _, idx = tree.query(target, k=1)
        out[:] = 0
        out[idx] = state[comp.cells]
    return out


class NoveltyArchive:
    """k-nearest-neighbour novelty over normalised behaviour descriptors."""

    def __init__(self, k: int = 5, capacity: int = 2000, seed: int = 0):
        self.k = k
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.items: list[np.ndarray] = []
        self.meta: list[dict] = []
        self._mat = np.zeros((0, 0), dtype=np.float32)

    def novelty(self, desc: np.ndarray) -> float:
        if not self.items:
            return 1.0
        d = np.linalg.norm(self._mat - desc.reshape(1, -1), axis=1)
        k = min(self.k, d.size)
        return float(np.mean(np.partition(d, k - 1)[:k]))

    def add(self, desc: np.ndarray, meta: dict | None = None) -> float:
        desc = np.asarray(desc, dtype=np.float32).reshape(-1)
        nov = self.novelty(desc)
        self.items.append(desc)
        self.meta.append(meta or {})
        self._mat = np.stack(self.items)
        if len(self.items) > self.capacity:
            # reservoir-style replacement keeps a spread-out archive
            j = int(self.rng.integers(0, len(self.items)))
            self.items.pop(j)
            self.meta.pop(j)
            self._mat = np.stack(self.items) if self.items else np.zeros((0, desc.size), np.float32)
        return nov


def population_stats(state: np.ndarray, tess: Tessellation) -> dict:
    comps = find_components(state, tess)
    sizes = np.array([c.size for c in comps], dtype=np.float64) if comps else np.zeros(0)
    n = tess.n_cells
    return {
        "alive": int(np.count_nonzero(state)),
        "alive_fraction": float(np.count_nonzero(state) / n),
        "n_components": int(len(comps)),
        "max_component": int(sizes.max()) if sizes.size else 0,
        "mean_component": float(sizes.mean()) if sizes.size else 0.0,
        "component_size_entropy": float(
            -(np.array([s / sizes.sum() for s in sizes]) * np.log(
                np.array([s / sizes.sum() for s in sizes]) + 1e-12
            )).sum()
        )
        if sizes.size
        else 0.0,
        "n_nonzero_states": int(np.unique(state).size),
    }
