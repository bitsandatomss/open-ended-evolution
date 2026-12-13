"""Rule representations and search-space parameterisations.

Three encodings are supported:

``orbit``
    A full lookup table indexed by the symmetry orbit of the local
    neighbourhood (centre + all neighbours).  For a binary Moore
    neighbourhood with the dihedral group this is the 102-entry space used
    in the rotationally-symmetric CA literature (2**102 rules).

``count`` / ``outer_totalistic``
    A table indexed by the centre state and the multiset of neighbour
    states.  For a binary rule this is exactly an outer-totalistic rule
    (e.g. Life is B3/S23), with 2 * (degree + 1) entries.

Both encodings apply to any tessellation.  Rules are immutable and
hashable by their canonical byte representation, so search and caching are
straightforward.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .tessellation import Tessellation


def _canonical_table(kind: str, n_states: int, table: np.ndarray) -> np.ndarray:
    arr = np.asarray(table, dtype=np.uint8).reshape(-1)
    if arr.size == 0:
        raise ValueError("empty rule table")
    if arr.max(initial=0) >= n_states:
        raise ValueError("rule table contains states outside range(n_states)")
    return arr


@dataclass(frozen=True)
class Rule:
    kind: str
    n_states: int
    table: np.ndarray
    encoding: str = ""

    def __post_init__(self) -> None:
        arr = _canonical_table(self.kind, self.n_states, self.table)
        object.__setattr__(self, "table", arr)
        if self.encoding == "":
            object.__setattr__(self, "encoding", self.kind)

    # --------------------------------------------------------------- factory
    @classmethod
    def random(
        cls,
        tess: Tessellation,
        kind: str = "count",
        rng: np.random.Generator | None = None,
        density: float | None = None,
    ) -> "Rule":
        rng = rng or np.random.default_rng()
        if kind == "count":
            n = tess.count_table_size()
        elif kind == "orbit":
            n = tess.n_orbits
        else:
            raise ValueError(f"unknown rule kind: {kind}")
        n_states = tess.n_states
        if density is None:
            target = int(np.round(rng.uniform(0.15, 0.55) * n))
        else:
            target = int(np.round(density * n))
        table = np.zeros(n, dtype=np.uint8)
        if target > 0:
            pos = rng.choice(n, size=min(target, n), replace=False)
            table[pos] = rng.integers(0, n_states, size=pos.size, dtype=np.uint8)
        return cls(kind=kind, n_states=n_states, table=table)

    @classmethod
    def from_bs(cls, birth: Iterable[int], survival: Iterable[int]) -> "Rule":
        """Life-like (binary Moore outer-totalistic) rule from B/S sets."""
        table = np.zeros((2, 9), dtype=np.uint8)
        for s in birth:
            if 0 <= s <= 8:
                table[0, s] = 1
        for s in survival:
            if 0 <= s <= 8:
                table[1, s] = 1
        return cls(kind="count", n_states=2, table=table.reshape(-1), encoding="outer_totalistic")

    @classmethod
    def dead(cls, tess: Tessellation, kind: str = "count") -> "Rule":
        if kind == "count":
            n = tess.count_table_size()
        else:
            n = tess.n_orbits
        return cls(kind=kind, n_states=tess.n_states, table=np.zeros(n, dtype=np.uint8))

    # ------------------------------------------------------------ conversion
    @property
    def size(self) -> int:
        return int(self.table.size)

    def to_bs(self, degree: int = 8) -> tuple[set[int], set[int]]:
        if self.kind not in {"count"} or self.n_states != 2:
            raise ValueError("to_bs requires a binary count rule")
        t = self.table.reshape(2, degree + 1)
        birth = {int(i) for i in np.flatnonzero(t[0])}
        survival = {int(i) for i in np.flatnonzero(t[1])}
        return birth, survival

    def bs_string(self, degree: int = 8) -> str:
        b, s = self.to_bs(degree)
        return "B" + "".join(map(str, sorted(b))) + "/S" + "".join(map(str, sorted(s)))

    @property
    def label(self) -> str:
        if self.kind == "count" and self.n_states == 2:
            return self.bs_string()
        return f"{self.kind}/s{self.n_states}/{self.digest[:10]}"

    def expanded_orbit_table(self, tess: Tessellation) -> np.ndarray:
        """Convert a count rule into the equivalent orbit lookup table."""
        if self.kind == "orbit":
            return self.table.copy()
        n_orbits = tess.n_orbits
        reps = getattr(tess, "_orbit_ids", None)
        if reps is None:
            tess.orbit_map  # force construction
            reps = tess._orbit_ids
        n = tess.n_states
        k = tess.degree
        # decode representative code for each orbit (canonical min code)
        raw = np.asarray(reps[:n_orbits], dtype=np.int64)
        digits = np.empty((n_orbits, k + 1), dtype=np.int64)
        tmp = raw.copy()
        for i in range(k + 1):
            digits[:, i] = tmp % n
            tmp //= n
        if self.kind == "count":
            center = digits[:, k]
            counts = np.stack(
                [(digits[:, :k] == s).sum(axis=1) for s in range(1, n)], axis=1
            )
            idx = count_indices(center, counts, n, k)
            return self.table[idx]
        raise ValueError(f"cannot expand encoding {self.kind}")

    # --------------------------------------------------------------- editing
    def mutate(
        self,
        rng: np.random.Generator,
        n_mutations: int = 1,
        candidate_indices: np.ndarray | None = None,
    ) -> "Rule":
        table = self.table.copy()
        n = table.size
        idxs = (
            np.arange(n)
            if candidate_indices is None
            else np.asarray(candidate_indices, dtype=np.int64)
        )
        if idxs.size == 0:
            return self
        pos = rng.choice(idxs, size=min(n_mutations, idxs.size), replace=False)
        for p in pos:
            old = int(table[p])
            if self.n_states <= 1:
                continue
            new = int(rng.integers(0, self.n_states - 1))
            if new >= old:
                new += 1
            table[p] = new
        return Rule(self.kind, self.n_states, table, self.encoding)

    def with_entry(self, index: int, value: int) -> "Rule":
        table = self.table.copy()
        table[index] = value
        return Rule(self.kind, self.n_states, table, self.encoding)

    def set_bs(self, birth: Iterable[int], survival: Iterable[int]) -> "Rule":
        b, s = set(birth), set(survival)
        table = np.zeros_like(self.table)
        for v in b:
            if 0 <= v < 9:
                table[v] = 1
        for v in s:
            if 0 <= v < 9:
                table[9 + v] = 1
        return Rule(self.kind, self.n_states, table, self.encoding)

    # ------------------------------------------------------------- utilities
    def to_bytes(self) -> bytes:
        header = f"{self.kind}|{self.n_states}|{self.table.size}|".encode()
        return header + self.table.tobytes()

    @classmethod
    def from_bytes(cls, data: bytes) -> "Rule":
        kind_b, n_states_b, size_b, rest = data.split(b"|", 3)
        kind = kind_b.decode()
        n_states = int(n_states_b)
        size = int(size_b)
        table = np.frombuffer(rest, dtype=np.uint8).copy()
        if table.size != size:
            raise ValueError(f"expected {size} table entries, got {table.size}")
        return cls(kind, n_states, table, encoding=kind)

    @property
    def digest(self) -> str:
        return hashlib.blake2b(self.to_bytes(), digest_size=8).hexdigest()

    def density(self) -> float:
        return float(np.count_nonzero(self.table) / max(1, self.table.size))

    def features(self, max_dim: int = 32, seed: int = 0) -> np.ndarray:
        """Compact, deterministic feature vector for learned surrogates."""
        t = self.table.astype(np.float32)
        n = t.size
        nz = float(np.count_nonzero(t)) / n
        vals, counts = np.unique(t, return_counts=True)
        probs = counts / n
        entropy = float(-(probs * np.log2(probs + 1e-12)).sum())
        feats = [nz, entropy, float(t.mean()), float(t.std()), n / 1024.0]
        if n <= max_dim:
            feats.extend(t.tolist())
        else:
            rng = np.random.default_rng(seed)
            proj = rng.normal(0.0, 1.0 / np.sqrt(max_dim), size=(n, max_dim - 5))
            feats.extend((t.reshape(1, -1) @ proj).ravel().tolist())
        return np.asarray(feats, dtype=np.float32)


def count_indices(center: np.ndarray, counts: np.ndarray, n_states: int, degree: int) -> np.ndarray:
    """Mixed-radix index for (centre, neighbour state counts).

    ``counts`` contains counts for states 1..n_states-1; the count of state
    zero is implied by the neighbourhood size.  For n_states == 2 this is
    simply ``centre * (degree + 1) + n_live``.
    """
    base = degree + 1
    idx = np.asarray(center, dtype=np.int64) * (base ** max(n_states - 1, 1))
    counts = np.asarray(counts)
    if n_states == 2:
        c = counts[..., 0] if counts.ndim > 1 else counts
        return idx + c
    for s in range(n_states - 1):
        c = counts[..., s] if counts.ndim > 1 else counts
        idx = idx + c * (base ** s)
    return idx


def rule_feature_dim(kind: str, tess: Tessellation, max_dim: int = 32) -> int:
    if kind == "count":
        n = tess.count_table_size()
    else:
        n = tess.n_orbits
    return n if n <= max_dim else max_dim
