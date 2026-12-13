"""In-world ancestry tests for isolated 2x2 blocks on a square Moore torus."""
from collections import Counter
from dataclasses import asdict, replace
from .habitat import advance, stock_digest, first_cycle
from hashlib import sha256
from itertools import product
from time import perf_counter

import numpy as np
from scipy.ndimage import convolve

from .assay import key
from .causality import Budget
from .engine import Engine
from .tessellation import square


def identity(values):
    tile = np.array(values, dtype=np.uint8).reshape(2, 2)
    return ''.join(map(str, key(tile)[1]))


TYPES = {v: identity(v) for v in product((1, 2), repeat=4)}
FOUNDER = '1111'
RING = np.ones((4, 4), dtype=np.uint8)
RING[1:3, 1:3] = 0


def cells(pos, side):
    y, x = pos
    return np.ix_([y, (y + 1) % side], [x, (x + 1) % side])


def blocks(grid):
    """Index exact connected blocks, including those crossing either seam."""
    active = grid != 0
    full = active & np.roll(active, -1, 0)
    full &= np.roll(full, -1, 1)
    if not full.any():
        return {}
    ring = convolve(active.astype(np.uint8), RING, mode="wrap", origin=0)
    positions = np.argwhere(full & (ring == 0)).tolist()
    return {(y, x): TYPES[tuple(grid[cells((y, x), len(grid))].ravel())]
            for y, x in positions}


def distance(p, q, side):
    return max(min(abs(a - b), side - abs(a - b)) for a, b in zip(p, q))


def initial_grid(side, founders, seed):
    rng = np.random.default_rng(seed)
    grid = np.zeros((side, side), dtype=np.uint8)
    positions = []
    for n in rng.permutation(side * side).tolist():
        pos = divmod(n, side)
        if all(distance(pos, other, side) >= 3 for other in positions):
            positions.append(pos)
            grid[cells(pos, side)] = 1
            if len(positions) == founders:
                return grid, positions
    raise ValueError("cannot place requested isolated founders, reduce density")


def population(rule, side=64, founders=6, steps=120, window=15, seed=0,
               replay_limit=2000, habitat=None):
    patches = bool(habitat and habitat.patches)
    if patches != (rule is None):
        raise ValueError("the engineered patch control has its own transition law")
    if not patches and (rule.n_states not in (2, 3) or rule.table[0]):
        raise ValueError("require a quiescent two- or three-state rule")
    if side < 10 or founders < 2 or not 1 <= window <= steps or replay_limit < 0:
        raise ValueError("require side >= 10, founders >= 2, 1 <= window <= steps and nonnegative replay limit")
    start = perf_counter()
    engine = None if patches else Engine(replace(square(side, side), n_states=rule.n_states), rule)
    speed = 1
    if habitat and habitat.patches:
        if (side % 3 or founders > (side//3)**2
                or habitat.capacity != 8):
            raise ValueError("patch control needs capacity 8 and a fitting multiple-of-three side")
        speed = 3
        grid = np.zeros((side, side), dtype=np.uint8)
        indices = np.random.default_rng(seed).permutation((side // 3)**2)[:founders]
        positions = [(3*(i//(side//3)), 3*(i % (side//3))) for i in indices.tolist()]
        for p in positions:
            grid[cells(p, side)] = 1
    else:
        grid, positions = initial_grid(side, founders, seed)
    main, replay = Budget(evaluations=1), Budget()
    # Only the unmodified trajectory is used to generate candidate events.
    frames = [grid]
    stocks = [habitat.initial(grid) if habitat else None]
    resources = [dict(stock=int(stocks[0].sum())) if habitat else {}]
    for _ in range(steps):
        metrics = {}
        frame, stock = advance(engine, frames[-1], habitat, stocks[-1], metrics)
        frames.append(frame)
        stocks.append(stock)
        resources.append(metrics)
    main.add(steps * side**2, steps, perf_counter() - start)
    snapshots = [blocks(f) for f in frames]
    if set(snapshots[0]) != set(positions):
        raise RuntimeError("founder detection failed")
    series = [dict(t=t, **resources[t], counts=dict(Counter(s.values())), active=int(np.count_nonzero(frames[t])))
              for t, s in enumerate(snapshots)]
    first_seen = {}
    for t, s in enumerate(snapshots):
        for label in s.values():
            first_seen.setdefault(label, t)

    def fork(t, changes, length):
        then = perf_counter()
        g = frames[t].copy()
        for p, value in changes:
            g[cells(p, side)] = value
        stock = stocks[t]
        path = []
        for _ in range(length):
            g, stock = advance(engine, g, habitat, stock)
            path.append(blocks(g))
        replay.add(length * side**2, length, perf_counter() - then)
        return path

    events, competition, contrasts = [], [], []
    rejected = Counter()
    # A node is a particular observation at (time, position), never a shape alone.
    roots = {(0, p): 0 for p in positions}
    transmitted = []
    faithful_depth = {}
    for t, current in enumerate(snapshots[:-1]):
        length = min(window, steps - t)
        cache = {}

        def removed(p):
            if p not in cache:
                cache[p] = fork(t, [(p, 0)], length)
            return cache[p]

        for p, label in current.items():
            # Do not re-test an unchanged resident every tick. A child reached
            # through a validated edge is always eligible at its birth time.
            if t and snapshots[t-1].get(p) == label and (t, p) not in roots:
                continue
            # Fixed-lag paired comparison, including failures. Select by the
            # starting observation alone, before looking at offspring.
            reverted = None
            if label != FOUNDER and length == window:
                if replay.rollouts + 1 + int(p not in cache) <= replay_limit:
                    reverted = fork(t, [(p, 1)], length)
                    without = removed(p)[-1]

                    def copies(world, target):
                        return sum(typ == target and q not in current
                                   and 2 <= distance(p, q, side) <= speed * length + 1
                                   and without.get(q) != target for q, typ in world.items())

                    actual = copies(snapshots[t+length], label)
                    ancestral = copies(reverted[-1], FOUNDER)
                    contrasts.append(dict(t=t, pos=p, type=label, actual=actual,
                                          ancestral=ancestral, delta=actual-ancestral))
                else:
                    rejected['replay_limit'] += 1
            candidates = {}
            for dt in range(1, length + 1):
                possible = {q: typ for q, typ in snapshots[t+dt].items()
                            if distance(p, q, side) <= speed * dt + 1
                            and (q == p or q not in current)}
                if len(possible) >= 2 and label in possible.values():
                    candidates[dt] = possible
            if not candidates:
                rejected['no_branch'] += 1
                continue
            if len(current) < 2:
                rejected['no_live_control'] += 1
                continue
            control = max((q for q in current if q != p),
                          key=lambda q: distance(p, q, side))
            rivals = [q for q in current if current[q] != label and q != control
                      and distance(p, q, side) <= 2 * speed * length + 1]
            rival = min(rivals, key=lambda q: distance(p, q, side)) if rivals else None
            # Reserve all arms before starting a test, including optional forks.
            cost = sum(q not in cache for q in (p, control)) + int(label != FOUNDER and reverted is None)
            if rival is not None:
                cost += int(rival not in cache) + 1
            if replay.rollouts + cost > replay_limit:
                rejected['replay_limit'] += 1
                continue
            absent, sham = removed(p), removed(control)
            for dt, possible in candidates.items():
                kept = {q: typ for q, typ in possible.items()
                        if absent[dt-1].get(q) != typ and sham[dt-1].get(q) == typ}
                if len(kept) < 2 or label not in kept.values():
                    continue
                reached = roots.get((t, p))
                children = []
                for q, typ in kept.items():
                    if q == p or distance(p, q, side) < 2:
                        continue
                    children.append(dict(pos=q, type=typ))
                if not children:
                    continue
                if reached is not None:
                    for child in children:
                        node = (t + dt, child['pos'])
                        roots[node] = max(reached + 1, roots.get(node, 0))
                event = dict(t=t, end=t+dt, pos=p, type=label, control=control,
                             parent_depth=reached, children=children,
                             supported_sites=len(kept))
                if label != FOUNDER:
                    if reverted is None:
                        reverted = fork(t, [(p, 1)], dt)
                    faithful = [c['pos'] for c in children if c['type'] == label
                                and reverted[dt-1].get(c['pos']) != label]
                    event['reversion_sensitive'] = faithful
                    if faithful and reached is not None:
                        transmitted.append(len(events))
                        for q in faithful:
                            node = (t + dt, q)
                            faithful_depth[node] = max(faithful_depth.get(node, 0),
                                                       faithful_depth.get((t, p), 0) + 1)
                events.append(event)
                if rival is not None and distance(p, rival, side) <= 2 * speed * dt + 1:
                    # Count exact displaced focal copies dependent on p in both
                    # backgrounds. Hold time fixed to the actual event time.
                    alone = removed(rival)[dt-1]
                    neither = fork(t, [(p, 0), (rival, 0)], dt)[-1]

                    def yield_count(world, without):
                        return sum(typ == label and q not in current
                                   and 2 <= distance(p, q, side) <= speed * dt + 1
                                   and without.get(q) != label for q, typ in world.items())

                    observed = yield_count(snapshots[t+dt], absent[dt-1])
                    released = yield_count(alone, neither)
                    competition.append(dict(event=len(events)-1, rival=rival,
                                            rival_type=current[rival], observed=observed,
                                            released=released, delta=released-observed))
                break
            else:
                rejected['failed_intervention'] += 1

    environment = dict(habitat=asdict(habitat), stock_sha256=stock_digest(stocks)) if habitat else {}
    return dict(protocol='patch-control-v1' if speed == 3 else ('ecology-v1' if habitat else 'population-v1'), **environment,
                rule_hex=None if patches else rule.to_bytes().hex(),
                digest='east-contact-v1' if patches else rule.digest,
                config=dict(side=side, founders=founders, steps=steps, window=window,
                            seed=seed, replay_limit=replay_limit),
                cycle=first_cycle(frames, stocks), founders=positions, first_seen=first_seen, series=series,
                trajectory_sha256=sha256(b''.join(f.tobytes() for f in frames)).hexdigest(),
                events=events, competition=competition, contrasts=contrasts, rejected=dict(rejected),
                summary=dict(types=len(first_seen), branches=len(events),
                             rooted_branches=sum(e['parent_depth'] is not None for e in events),
                             max_depth=max(roots.values()), transmitted_events=transmitted,
                             suppression=sum(c['delta'] > 0 for c in competition),
                             facilitation=sum(c['delta'] < 0 for c in competition),
                             faithful_depth=max(faithful_depth.values(), default=0),
                             paired_sites=len(contrasts),
                             paired_delta=sum(c['delta'] for c in contrasts),
                             truncated=bool(rejected['replay_limit'])),
                main=main.to_dict(), replays=replay.to_dict(), elapsed=perf_counter()-start)

