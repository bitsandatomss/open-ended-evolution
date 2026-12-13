"""Initial conditions and benchmark patterns (RLE / plaintext)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tessellation import Tessellation


def parse_rle(text: str) -> np.ndarray:
    """Parse a minimal RLE pattern (b/o/$/! with run counts)."""
    body = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.lower().startswith("x"):
            continue
        body.append(line)
    data = "".join(body)
    rows: list[list[int]] = [[]]
    count = ""
    for ch in data:
        if ch.isdigit():
            count += ch
            continue
        n = int(count) if count else 1
        count = ""
        if ch in "bo":
            rows[-1].extend([1 if ch == "o" else 0] * n)
        elif ch == "$":
            for _ in range(n):
                rows.append([])
        elif ch == "!":
            break
        elif ch.isspace():
            continue
        else:
            raise ValueError(f"unsupported RLE character {ch!r}")
    width = max((len(r) for r in rows), default=0)
    grid = np.zeros((len(rows), width), dtype=np.uint8)
    for i, r in enumerate(rows):
        if r:
            grid[i, : len(r)] = r
    return grid


def place_pattern(
    pattern: np.ndarray,
    tess: Tessellation,
    center: bool = True,
    offset: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Place a 2D pattern into a tessellation state."""
    h, w = tess.shape
    ph, pw = pattern.shape
    if center:
        y0 = (h - ph) // 2
        x0 = (w - pw) // 2
    else:
        y0, x0 = 0, 0
    y0 += offset[0]
    x0 += offset[1]
    state = np.zeros(tess.n_cells, dtype=np.uint8)
    for y in range(ph):
        for x in range(pw):
            yy = (y0 + y) % h
            xx = (x0 + x) % w
            state[yy * w + xx] = pattern[y, x]
    return state


def random_soup(
    tess: Tessellation,
    density: float = 0.1,
    rng: np.random.Generator | None = None,
    n_states: int | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    n_states = n_states or tess.n_states
    state = np.zeros(tess.n_cells, dtype=np.uint8)
    n = int(round(density * tess.n_cells))
    if n > 0:
        pos = rng.choice(tess.n_cells, size=min(n, tess.n_cells), replace=False)
        state[pos] = rng.integers(1, n_states, size=pos.size, dtype=np.uint8)
    return state


def single_cell(tess: Tessellation, state: int = 1) -> np.ndarray:
    out = np.zeros(tess.n_cells, dtype=np.uint8)
    out[tess.n_cells // 2] = state
    return out


def seed_disk(tess: Tessellation, radius: float = 3.0, state: int = 1) -> np.ndarray:
    out = np.zeros(tess.n_cells, dtype=np.uint8)
    c = tess.coords.mean(axis=0)
    d = np.linalg.norm(tess.coords - c, axis=1)
    out[d <= radius] = state
    return out


@dataclass(frozen=True)
class NamedPattern:
    name: str
    rle: str
    note: str = ""


# Nathan Thompson's HighLife replicator (period 12, diagonal).  Source:
# D. Eppstein's CA pattern archive, https://ics.uci.edu/~eppstein/ca/
HIGHLIFE_REPLICATOR = NamedPattern(
    name="highlife_replicator",
    rle="x = 5, y = 5, rule = B36/S23\nbb3o$bobbo$o3bo$obbo$3o!",
    note="5x5 replicator, B36/S23, duplicates every 12 generations",
)

GOSPER_GLIDER_GUN = NamedPattern(
    name="gosper_glider_gun",
    rle=(
        "x = 36, y = 9, rule = B3/S23\n"
        "24bo$22bobo$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o$2o8bo3bob2o4b"
        "obo$10bo5bo7bo$11bo3bo$12b2o!"
    ),
    note="Conway Life gun; a non-replicating positive control for activity metrics",
)

GLIDER = NamedPattern(
    name="glider",
    rle="x = 3, y = 3, rule = B3/S23\nbo$2bo$3o!",
    note="Life spaceship; movement without reproduction",
)

PATTERNS = {p.name: p for p in (HIGHLIFE_REPLICATOR, GOSPER_GLIDER_GUN, GLIDER)}


def pattern_state(
    name: str, tess: Tessellation, offset: tuple[int, int] = (0, 0)
) -> np.ndarray:
    if name not in PATTERNS:
        raise KeyError(f"unknown pattern {name}; available: {sorted(PATTERNS)}")
    return place_pattern(parse_rle(PATTERNS[name].rle), tess, offset=offset)


def benchmark_seeds(
    name: str,
    tess: Tessellation,
    n: int = 3,
    density: float = 0.08,
    seed: int = 0,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    if name == "replicator":
        return [
            pattern_state(
                "highlife_replicator",
                tess,
                offset=(int(rng.integers(-4, 5)), int(rng.integers(-4, 5))),
            )
            for _ in range(n)
        ]
    if name == "soup":
        return [random_soup(tess, density=density, rng=rng) for _ in range(n)]
    if name == "disk":
        return [seed_disk(tess, radius=3.0) for _ in range(n)]
    if name == "single":
        return [single_cell(tess) for _ in range(n)]
    raise ValueError(f"unknown seed family {name}")
