"""Tessellations, neighborhoods, and symmetry-reduced rule index maps.

The automata in this project are graph cellular automata.  A tessellation
provides, for every cell, a list of neighbour cell indices (periodic by
default) and a set of symmetry permutations of the neighbour slots.  The
permutations are used to quotient the local rule table by the automorphism
group of the neighbourhood, which is what makes a search over 2**102
"rotationally symmetric" Moore rules possible instead of 2**512.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

D4 = [
    lambda y, x: (y, x),
    lambda y, x: (-x, y),
    lambda y, x: (-y, -x),
    lambda y, x: (x, -y),
    lambda y, x: (y, -x),
    lambda y, x: (-y, x),
    lambda y, x: (x, y),
    lambda y, x: (-x, -y),
]


def _perm_from_offsets(
    offsets: Sequence[tuple[int, int]], transform
) -> np.ndarray:
    lookup = {tuple(o): i for i, o in enumerate(offsets)}
    return np.array([lookup[transform(*o)] for o in offsets], dtype=np.int16)


def _unique_perms(perms: Iterable[np.ndarray], k: int) -> list[np.ndarray]:
    seen: set[tuple[int, ...]] = set()
    out: list[np.ndarray] = []
    identity = tuple(range(k))
    for p in perms:
        key = tuple(int(v) for v in p)
        if key not in seen:
            seen.add(key)
            out.append(np.asarray(p, dtype=np.int16))
    if identity not in seen:
        out.insert(0, np.arange(k, dtype=np.int16))
    return out


@dataclass
class Tessellation:
    """A finite cell complex with a local neighbourhood structure."""

    name: str
    shape: tuple[int, int]
    neighbors: np.ndarray  # (n_cells, degree), -1 means outside the grid
    coords: np.ndarray  # (n_cells, 2) float, used for geometry-aware metrics
    sym_perms: list[np.ndarray] = field(default_factory=list)
    n_states: int = 2
    kind: str = "generic"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.neighbors = np.asarray(self.neighbors, dtype=np.int32)
        self.coords = np.asarray(self.coords, dtype=np.float64)
        if self.neighbors.ndim != 2:
            raise ValueError("neighbors must be a 2D array")
        self.n_cells = int(self.neighbors.shape[0])
        self.degree = int(self.neighbors.shape[1])
        if not self.sym_perms:
            self.sym_perms = [np.arange(self.degree, dtype=np.int16)]
        self.nb_idx = np.where(self.neighbors >= 0, self.neighbors, self.n_cells)
        self.nb_valid = self.neighbors >= 0
        self._orbit_map: np.ndarray | None = None
        self._adjacency = None

    # ------------------------------------------------------------------ rules
    @property
    def n_neighborhoods(self) -> int:
        return int(self.n_states ** (self.degree + 1))

    @property
    def n_orbits(self) -> int:
        return int(self.orbit_map.max()) + 1

    @property
    def orbit_map(self) -> np.ndarray:
        if self._orbit_map is None:
            self._orbit_map = self._build_orbit_map()
        return self._orbit_map

    def _build_orbit_map(self) -> np.ndarray:
        """Map every raw neighbourhood code to a canonical orbit id.

        Codes are base-``n_states`` digits: neighbour slots 0..degree-1 and
        the centre cell at position ``degree``.  Two codes are equivalent if
        a symmetry permutation of the neighbour slots maps one to the other.
        """
        k = self.degree
        n = self.n_states
        powers = n ** np.arange(k + 1, dtype=np.int64)
        n_codes = int(powers[-1]) * n
        if n_codes > 5_000_000:
            raise ValueError(
                f"rule orbit space too large: {n}^{k + 1} codes. "
                "Use a count/totalistic encoding for this tessellation."
            )
        codes = np.arange(n_codes, dtype=np.int64)
        digits = np.empty((n_codes, k + 1), dtype=np.int8)
        tmp = codes.copy()
        for i in range(k + 1):
            digits[:, i] = tmp % n
            tmp //= n
        canon = codes.copy()
        center_part = digits[:, k].astype(np.int64) * powers[k]
        for perm in self.sym_perms:
            nc = center_part + digits[:, perm].astype(np.int64) @ powers[:k]
            np.minimum(canon, nc, out=canon)
        unique_canon, inverse = np.unique(canon, return_inverse=True)
        self._orbit_ids = unique_canon
        return inverse.astype(np.int32)

    def count_table_size(self) -> int:
        # state 0's count is implied by the total, so only n_states-1 counts
        # are independent.
        return int(self.n_states * (self.degree + 1) ** (self.n_states - 1))

    # -------------------------------------------------------------- topology
    @property
    def adjacency(self):
        """Sparse symmetric adjacency matrix of the cell graph."""
        if self._adjacency is None:
            from scipy.sparse import coo_matrix

            n = self.n_cells
            rows = np.repeat(np.arange(n), self.degree)
            cols = self.neighbors.reshape(-1)
            valid = cols >= 0
            rows = rows[valid]
            cols = cols[valid]
            data = np.ones(rows.size, dtype=np.int8)
            self._adjacency = coo_matrix(
                (data, (rows, cols)), shape=(n, n)
            ).tocsr()
        return self._adjacency

    def index_grid(self, state: np.ndarray) -> np.ndarray:
        """Return a 2D view when the tessellation is laid out as a raster."""
        return state.reshape(self.shape)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "shape": list(self.shape),
            "n_cells": self.n_cells,
            "degree": self.degree,
            "symmetry_order": len(self.sym_perms),
            "n_orbits": self.n_orbits,
            "n_states": self.n_states,
        }


def _square(h: int, w: int, neighborhood: str, periodic: bool) -> Tessellation:
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    rr = rr.ravel()
    cc = cc.ravel()
    if neighborhood == "moore":
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    elif neighborhood == "von_neumann":
        offsets = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    else:
        raise ValueError(f"unknown square neighborhood: {neighborhood}")
    nb = np.full((h * w, len(offsets)), -1, dtype=np.int32)
    for j, (dy, dx) in enumerate(offsets):
        y = rr + dy
        x = cc + dx
        if periodic:
            y %= h
            x %= w
            ok = np.ones_like(y, dtype=bool)
        else:
            ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        nb[ok, j] = (y[ok] * w + x[ok]).astype(np.int32)
    perms = [
        _perm_from_offsets(offsets, transform) for transform in D4
    ] if neighborhood == "moore" else [
        _perm_from_offsets(offsets, t)
        for t in [
            lambda y, x: (y, x),
            lambda y, x: (-x, y),
            lambda y, x: (-y, -x),
            lambda y, x: (x, -y),
        ]
    ]
    coords = np.stack([rr, cc], axis=1).astype(np.float64)
    return Tessellation(
        name=f"square_{neighborhood}_{h}x{w}" + ("" if periodic else "_fixed"),
        shape=(h, w),
        neighbors=nb,
        coords=coords,
        sym_perms=_unique_perms(perms, len(offsets)),
        kind=f"square_{neighborhood}",
        meta={"periodic": periodic, "offsets": offsets, "h": h, "w": w},
    )


def _hex(h: int, w: int, periodic: bool) -> Tessellation:
    """Odd-r offset hexagonal tiling; six neighbours around each cell."""
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    rr = rr.ravel()
    cc = cc.ravel()
    even = (rr % 2) == 0
    nb = np.full((h * w, 6), -1, dtype=np.int32)

    def place(j: int, dy: int, dx_even: int, dx_odd: int) -> None:
        y = rr + dy
        x = cc + np.where(even, dx_even, dx_odd)
        if periodic:
            y %= h
            x %= w
            ok = np.ones_like(y, dtype=bool)
        else:
            ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        nb[ok, j] = (y[ok] * w + x[ok]).astype(np.int32)

    # order: E, NE, NW, W, SW, SE (clockwise)
    place(0, 0, 1, 1)
    place(1, -1, 0, 1)
    place(2, -1, -1, 0)
    place(3, 0, -1, -1)
    place(4, 1, -1, 0)
    place(5, 1, 0, 1)

    base = np.arange(6, dtype=np.int16)
    perms = []
    for shift in range(6):
        perms.append(np.roll(base, shift))
        perms.append(np.roll(base[::-1], shift))
    coords = np.stack(
        [cc + 0.5 * (~even).astype(np.float64), rr * np.sqrt(3) / 2.0], axis=1
    )
    return Tessellation(
        name=f"hex_{h}x{w}" + ("" if periodic else "_fixed"),
        shape=(h, w),
        neighbors=nb,
        coords=coords,
        sym_perms=_unique_perms(perms, 6),
        kind="hex",
        meta={"periodic": periodic, "h": h, "w": w, "offset": "odd-r"},
    )


def _lattice_neighbors(h: int, w: int, periodic: bool) -> np.ndarray:
    """Six neighbours of the triangular lattice (odd-r vertices)."""
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    rr = rr.ravel()
    cc = cc.ravel()
    even = (rr % 2) == 0
    nb = np.full((h * w, 6), -1, dtype=np.int32)

    def place(j: int, dy: int, dx_even: int, dx_odd: int) -> None:
        y = rr + dy
        x = cc + np.where(even, dx_even, dx_odd)
        if periodic:
            y %= h
            x %= w
            ok = np.ones_like(y, dtype=bool)
        else:
            ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        nb[ok, j] = (y[ok] * w + x[ok]).astype(np.int32)

    place(0, 0, 1, 1)      # E
    place(1, -1, 0, 1)     # NE
    place(2, -1, -1, 0)    # NW
    place(3, 0, -1, -1)    # W
    place(4, 1, -1, 0)     # SW
    place(5, 1, 0, 1)      # SE
    return nb


def _triangular(rows: int, cols: int, periodic: bool) -> Tessellation:
    """Triangular tiling, represented by its elementary triangles.

    Each cell is an elementary triangle of a triangular lattice.  Two
    triangles are graph-adjacent when they share an edge (3 of them) or only
    a vertex (3 of them), which yields a degree-6 cellular complex.  Rules
    on this tessellation should use the count/totalistic encoding because
    the six contact types are geometrically inequivalent.
    """
    if periodic and (rows % 2 or cols % 2):
        rows += rows % 2
        cols += cols % 2
    vnb = _lattice_neighbors(rows, cols, periodic)
    n_vertices = rows * cols
    tri_map: dict[tuple[int, int, int], int] = {}
    tri_vertices: list[tuple[int, int, int]] = []
    vertex_tris: list[list[int]] = [[] for _ in range(n_vertices)]

    for v in range(n_vertices):
        for i in range(6):
            a = int(vnb[v, i])
            b = int(vnb[v, (i + 1) % 6])
            if a < 0 or b < 0:
                continue
            # discard geometrically degenerate triples on small/fixed grids
            if a == b or a == v or b == v:
                continue
            key = tuple(sorted((v, a, b)))
            if key not in tri_map:
                tid = len(tri_vertices)
                tri_map[key] = tid
                tri_vertices.append(key)
                for u in key:
                    vertex_tris[u].append(tid)

    n_cells = len(tri_vertices)
    edge_to_tri: dict[tuple[int, int], list[int]] = {}
    for tid, verts in enumerate(tri_vertices):
        for i in range(3):
            e = tuple(sorted((verts[i], verts[(i + 1) % 3])))
            edge_to_tri.setdefault(e, []).append(tid)

    neighbors: list[set[int]] = [set() for _ in range(n_cells)]
    for tids in edge_to_tri.values():
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                if tids[i] != tids[j]:
                    neighbors[tids[i]].add(tids[j])
                    neighbors[tids[j]].add(tids[i])
    for v, tids in enumerate(vertex_tris):
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                a, b = tids[i], tids[j]
                if a != b:
                    neighbors[a].add(b)
                    neighbors[b].add(a)
    neighbors = [sorted(s) for s in neighbors]
    deg = max(len(s) for s in neighbors) if neighbors else 0
    nb = np.full((n_cells, deg), -1, dtype=np.int32)
    for i, s in enumerate(neighbors):
        nb[i, : len(s)] = s

    # unwrapped vertex coordinates for plotting/metrics
    idx = np.arange(n_vertices)
    vr = idx // cols if cols else idx
    vc = idx % cols if cols else idx
    vx = vc + 0.5 * (vr % 2)
    vy = vr * np.sqrt(3) / 2.0
    coords = np.zeros((n_cells, 2), dtype=np.float64)
    for tid, (a, b, c) in enumerate(tri_vertices):
        coords[tid] = [(vx[a] + vx[b] + vx[c]) / 3.0, (vy[a] + vy[b] + vy[c]) / 3.0]

    perms = [np.arange(deg, dtype=np.int16)]
    hh, ww = rows, cols
    return Tessellation(
        name=f"triangular_{hh}x{ww}" + ("" if periodic else "_fixed"),
        shape=(1, n_cells),
        neighbors=nb,
        coords=coords,
        sym_perms=perms,
        kind="triangular",
        meta={
            "periodic": periodic,
            "vertex_shape": [rows, cols],
            "elementary_triangles": n_cells,
        },
    )


def square(
    h: int = 32, w: int = 32, neighborhood: str = "moore", periodic: bool = True
) -> Tessellation:
    return _square(h, w, neighborhood, periodic)


def hex_grid(h: int = 32, w: int = 32, periodic: bool = True) -> Tessellation:
    return _hex(h, w, periodic)


def triangular(rows: int = 24, cols: int = 24, periodic: bool = True) -> Tessellation:
    return _triangular(rows, cols, periodic)


def get_tessellation(name: str, **kwargs) -> Tessellation:
    name = name.lower()
    if name in {"square", "moore"}:
        return square(neighborhood="moore", **kwargs)
    if name in {"square_vn", "von_neumann"}:
        return square(neighborhood="von_neumann", **kwargs)
    if name == "hex":
        return hex_grid(**kwargs)
    if name in {"triangular", "triangle", "tri"}:
        return triangular(**kwargs)
    raise ValueError(f"unknown tessellation: {name}")
