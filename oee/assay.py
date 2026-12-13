"""Conservative, state-resolved reproduction assay on square Moore lattices."""
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy import ndimage

from .causality import Budget
from .engine import Engine
from .patterns import HIGHLIFE_REPLICATOR, parse_rle, place_pattern
from .rules import Rule
from .tessellation import square


def key(tile):
    """Exact state-labelled identity modulo D4. Input must be tightly cropped."""
    return min((a.shape, a.tobytes()) for k in range(4)
               for a in (np.rot90(tile, k), np.rot90(tile.T, k)))


def components(grid, size):
    labels, _ = ndimage.label(grid, structure=np.ones((3, 3)))
    counts = np.bincount(labels.ravel())
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if counts[i] == size:
            tile = np.where(labels[box] == i, grid[box], 0)
            yield tile, [s.start for s in box]


def sample(name):
    if name == "highlife":
        return parse_rle(HIGHLIFE_REPLICATOR.rle)
    if name == "disk":
        return np.array([[0,1,1,0],[1,1,1,1],[1,1,1,1],[0,1,1,0]], dtype=np.uint8)
    if name == "elbow":
        return np.array([[1, 1], [1, 0]], dtype=np.uint8)
    return np.ones(({"block": 2, "large": 3}[name],) * 2, dtype=np.uint8)


def variants(tile, states):
    """Enumerate distinct connected single-site changes, without repeated edits."""
    seen = {key(tile)}
    for site in zip(*np.nonzero(tile)):
        for value in ([0] if states == 2 else range(1, states)):
            changed = tile.copy()
            changed[site] = value
            size = np.count_nonzero(changed)
            if size < 2:
                continue
            for cropped, _ in components(changed, size):
                identity = key(cropped)
                if identity not in seen:
                    seen.add(identity)
                    yield cropped


def additive_rule(states=3):
    # Diagnostic control. At prime-power times the linear map copies its input.
    idx = np.arange(states * 9 ** (states - 1))
    total = sum(s * ((idx // 9 ** (s - 1)) % 9) for s in range(1, states))
    return Rule("count", states, (total % states).astype(np.uint8))


class Assay:
    def __init__(self, horizon=16, generations=3):
        if horizon < 1 or generations < 2:
            raise ValueError("require horizon >= 1 and generations >= 2")
        self.horizon = horizon
        self.generations = generations
        self.budget = Budget()
        self.grids = {}

    def _engine(self, rule, side, copies):
        cache_key = (side, copies, rule.n_states)
        if cache_key not in self.grids:
            self.grids[cache_key] = replace(
                square(side, side * copies, periodic=False), n_states=rule.n_states)
        return Engine(self.grids[cache_key], rule)

    def _event(self, rule, tile, forbidden):
        # One-cell speed limit leaves a blank moat around each inoculum.
        side = max(tile.shape) + 2 * (self.horizon + 2)
        engine = self._engine(rule, side, 1)
        start = place_pattern(tile, engine.tess).reshape(side, side)
        state = start.ravel()
        target = key(tile)
        size = int(np.count_nonzero(tile))
        t0 = perf_counter()
        hits = []
        for step in range(1, self.horizon + 1):
            state = engine.step(state)
            if not state.any():
                break
            grid = state.reshape(side, side)
            if np.count_nonzero(grid) < 2 * size:
                continue
            hits = [(c, pos) for c, pos in components(grid, size)
                    if c.shape in (tile.shape, tile.T.shape) and key(c) == target]
            if len(hits) >= 2:
                self.budget.add(step * engine.n_cells, step, perf_counter() - t0)
                break
        if len(hits) < 2:
            self.budget.add(step * engine.n_cells, step, perf_counter() - t0)
            return None, {"reason": "extinct" if not state.any() else "no double copy",
                          "steps": step, "final_population": int(np.count_nonzero(state))}

        # A second live inoculum makes equal-mass removal possible. Compare
        # full local outcomes, including the background around both children.
        twin = self._engine(rule, side, 2)
        both = np.hstack((start, start))
        left_removed, right_removed = both.copy(), both.copy()
        left_removed[:, :side] = 0
        right_removed[:, side:] = 0

        def replay(initial):
            t0 = perf_counter()
            out = initial.ravel()
            for _ in range(step):
                out = twin.step(out)
            self.budget.add(step * twin.n_cells, step, perf_counter() - t0)
            return out.reshape(side, 2 * side)[:, :side]

        checks = {
            "both_match": np.array_equal(replay(both), grid),
            "parent_removed_empty": not replay(left_removed).any(),
            "control_removed_match": np.array_equal(replay(right_removed), grid),
        }
        specific = forbidden is None or not any(
            key(c) == key(forbidden) for c, _ in components(grid, np.count_nonzero(forbidden)))
        ok = all(checks.values())
        # Follow the most displaced exact copy, resolving ties in raster order.
        child, location = max(hits, key=lambda pair: np.linalg.norm(
            np.asarray(pair[1]) + np.asarray(pair[0].shape) / 2 - side / 2))
        return child if ok else None, {
            "steps": step, "reason": "confirmed" if ok else "intervention failed",
            "side": side, "locations": [p for _, p in hits], "selected": location,
            "child": child.tolist(), "removed_per_arm": size, "checks": checks,
            "specific": specific, "final_population": int(np.count_nonzero(state)),
        }

    def lineage(self, rule, tile, forbidden=None):
        if rule.n_states not in (2, 3) or rule.table[0] != 0:
            raise ValueError("require a quiescent two- or three-state rule")
        if tile.ndim != 2 or tile.dtype != np.uint8 or tile.max() >= rule.n_states:
            raise ValueError("invalid seed for rule")
        size = np.count_nonzero(tile)
        if size < 2 or not any(c.shape == tile.shape for c, _ in components(tile, size)):
            raise ValueError("expected one cropped, connected multi-cell parent")
        events = []
        current = tile
        for _ in range(self.generations):
            current, event = self._event(rule, current, forbidden)
            events.append(event)
            if current is None:
                break
        depth = sum(e["reason"] == "confirmed" for e in events)
        return dict(seed=tile.tolist(), events=events, depth=depth,
                    sustained=depth >= 2, complete=depth == self.generations)

    def evaluate(self, rule, tile):
        self.budget.evaluations += 1
        base = self.lineage(rule, tile)
        pairs = []
        if base["complete"]:
            for edit in variants(tile, rule.n_states):
                mutant = self.lineage(rule, edit, tile)
                # Reject generic pattern factories that also emit the other type.
                reference = self.lineage(rule, tile, edit)
                retained = mutant["complete"] and all(
                    e["specific"] for e in reference["events"] + mutant["events"])
                pairs.append(dict(mutant=mutant, reference_specific=[
                    e["specific"] for e in reference["events"]], retained=retained))
        retained_count = sum(p["retained"] for p in pairs)
        return dict(base=base, pairs=pairs, retained=retained_count,
                    retention_rate=retained_count / len(pairs) if pairs else None)

def census(rule, tile, steps=60, gap=4, edit_index=0):
    """Free-running observations. Counts measure identity, never causal births."""
    if steps < 1 or gap < 1 or rule.table[0] or rule.n_states not in (2, 3):
        raise ValueError("require positive steps and gap, and a quiescent 2/3-state rule")
    edits = list(variants(tile, rule.n_states))
    if not 0 <= edit_index < len(edits):
        raise ValueError(f"choose an edit index from the {len(edits)} variants")
    mutant = edits[edit_index]
    height = max(len(tile), len(mutant)) + 2 * (steps + 2)
    width = tile.shape[1] + mutant.shape[1] + gap + 2 * (steps + 2)
    tess = replace(square(height, width, periodic=False), n_states=rule.n_states)
    engine = Engine(tess, rule)
    left = np.zeros((height, width), dtype=np.uint8)
    right = left.copy()
    y = x = steps + 2
    left[y:y + len(tile), x:x + tile.shape[1]] = tile
    x += tile.shape[1] + gap
    right[y:y + len(mutant), x:x + mutant.shape[1]] = mutant
    targets = [key(tile), key(mutant)]
    sizes = {np.count_nonzero(t) for t in (tile, mutant)}
    budget = Budget(evaluations=1)
    series = {}
    for arm, initial in (("original", left), ("edited", right), ("mixed", left + right)):
        state = initial.ravel()
        series[arm] = []
        start = perf_counter()
        for t in range(steps + 1):
            if t:
                state = engine.step(state)
            counts = [0, 0]
            for size in sizes:
                for c, _ in components(state.reshape(height, width), size):
                    identity = key(c)
                    if identity in targets:
                        counts[targets.index(identity)] += 1
            series[arm].append(dict(step=t, original=counts[0], edited=counts[1],
                                    active=int(np.count_nonzero(state))))
        budget.add(steps * engine.n_cells, steps, perf_counter() - start)
    return dict(protocol="census-v1", rule_hex=rule.to_bytes().hex(), digest=rule.digest,
                original=tile.tolist(), edited=mutant.tolist(), gap=gap, steps=steps,
                edit_index=edit_index, series=series, budget=budget.to_dict())
