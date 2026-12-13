"""Known-positive and known-negative controls for the causal lineage test."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .causality import Budget, CausalConfig, CausalReplicationTester
from .engine import Engine
from .evaluation import Evaluator
from .patterns import pattern_state, random_soup, seed_disk
from .rules import Rule
from .tessellation import Tessellation, square


@dataclass
class Control:
    name: str
    rule: Rule
    seed: np.ndarray
    config: CausalConfig
    expected_min: int
    expected_max: int | None = None
    note: str = ""


def _block(tess: Tessellation, k: int) -> np.ndarray:
    h, w = tess.shape
    cy, cx = h // 2, w // 2
    s = np.zeros(tess.n_cells, dtype=np.uint8)
    for y in range(k):
        for x in range(k):
            s[((cy - k // 2 + y) % h) * w + ((cx - k // 2 + x) % w)] = 1
    return s


def _run_case(
    name: str, rule: Rule, seed: np.ndarray, config: CausalConfig,
    tess: Tessellation, expected_min: int, expected_max: int | None,
    note: str = "",
) -> dict:
    budget = Budget()
    result = CausalReplicationTester(Engine(tess, rule), config, seed=0).test_seed(
        seed, budget=budget, seed_index=0
    )
    passed = result.depth >= expected_min and (
        expected_max is None or result.depth <= expected_max
    )
    return {
        "name": name,
        "rule": rule.label,
        "shape": int(tess.shape[0]),
        "horizon": config.horizon,
        "max_generations": config.max_generations,
        "expected": (
            f">={expected_min}" if expected_max is None else f"{expected_min}..{expected_max}"
        ),
        "depth": int(result.depth),
        "score": round(float(result.score), 4),
        "sustained": bool(result.sustained),
        "alive_fraction": round(float(result.alive_fraction), 4),
        "reason": result.reason,
        "budget": budget.to_dict(),
        "passed": bool(passed),
        "note": note,
    }


def _orbit_rule(rule: Rule, tess: Tessellation) -> Rule:
    return Rule("orbit", rule.n_states, rule.expanded_orbit_table(tess), "orbit")


def run_controls(seed: int = 1) -> list[dict]:
    fast = CausalConfig(
        horizon=12, max_generations=2, n_partial_ablations=1,
        n_scramble_ablations=1, n_controls=2, locate_radius=10.0,
    )
    strict = CausalConfig(
        horizon=24, max_generations=3, n_partial_ablations=2,
        n_scramble_ablations=2, n_controls=4, locate_radius=12.0,
    )
    mutated = CausalConfig(
        horizon=12, max_generations=2, n_partial_ablations=1,
        n_scramble_ablations=1, n_controls=2, locate_radius=10.0,
        mutations_per_generation=1,
    )
    t24 = square(24, 24)
    t32 = square(32, 32)
    replicator = pattern_state("highlife_replicator", t24)
    replicator32 = pattern_state("highlife_replicator", t32)
    highlife = Rule.from_bs({3, 6}, {2, 3})
    gol = Rule.from_bs({3}, {2, 3})
    rows: list[dict] = []

    rows.append(
        _run_case("highlife_strict", highlife, replicator, strict, t24, 3, None,
                  "exact 12-step replicator, three causal generations")
    )
    rows.append(
        _run_case("highlife_fast", highlife, replicator, fast, t24, 2, None,
                  "same rule, two generations")
    )
    orbit = _orbit_rule(highlife, t24)
    rows.append(
        _run_case("highlife_orbit", orbit, replicator, fast, t24, 2, None,
                  "orbit encoding must match count encoding")
    )
    rows.append(
        _run_case("b1357_disk", Rule.from_bs({1, 3, 5, 7}, {1, 3, 5, 7}),
                  seed_disk(t32, 2.0), fast, t32, 2, None,
                  "rule 90-like universal replicator; needs the larger torus")
    )
    rows.append(
        _run_case("b368_lowdeath", Rule.from_bs({3, 6, 8}, {2, 3, 8}),
                  replicator, fast, t24, 2, None,
                  "one-bit HighLife neighbour that keeps the replicator")
    )
    rows.append(
        _run_case("b123_2x2", Rule.from_bs({1, 2, 3}, {0, 3, 7}),
                  _block(t24, 2), fast, t24, 2, None,
                  "replicator discovered by evolutionary search from scratch")
    )
    rows.append(
        _run_case("highlife_mutation", highlife, replicator, mutated, t24, 0, 1,
                  "exact HighLife replicator loses the lineage after one inherited edit")
    )
    rows.append(
        _run_case("b1_mutation_robust", Rule.from_bs({1}, {0, 3, 4, 7}),
                  _block(t24, 2), mutated, t24, 2, None,
                  "mutation-robust lineage discovered by novelty search")
    )
    rows.append(
        _run_case("gol_12cell", gol, replicator, fast, t24, 0, 0,
                  "same seed under a non-replicating rule")
    )
    rows.append(
        _run_case("gol_glider", gol, pattern_state("glider", t24), fast, t24, 0, 0,
                  "motion without reproduction must be rejected")
    )
    rows.append(
        _run_case("b167_oscillator", Rule.from_bs({1, 6, 7}, {4, 7}),
                  seed_disk(t24, 2.0), fast, t24, 0, 0,
                  "oscillator must not count as reproduction")
    )
    rows.append(
        _run_case("dead", Rule.dead(t24), replicator, fast, t24, 0, 0,
                  "extinction")
    )
    rows.append(
        _run_case("single_cell", highlife, _block(t24, 1), fast, t24, 0, 0,
                  "a single cell dies under HighLife")
    )

    soups = [
        random_soup(t32, density, np.random.default_rng(seed + i))
        for i, density in enumerate((0.03, 0.08, 0.15))
    ]
    depths = []
    reasons = []
    for i, s in enumerate(soups):
        r = CausalReplicationTester(
            Engine(t32, highlife), CausalConfig(
                horizon=24, max_generations=2, n_partial_ablations=1,
                n_scramble_ablations=1, n_controls=2, locate_radius=10.0,
            ), seed=i
        ).test_seed(s, budget=Budget())
        depths.append(r.depth)
        reasons.append(r.reason)
    rows.append({
        "name": "highlife_soup",
        "rule": "B36/S23",
        "shape": 32,
        "horizon": 24,
        "max_generations": 2,
        "expected": "0..1",
        "depth": int(max(depths)),
        "score": None,
        "sustained": bool(max(depths) >= 2),
        "alive_fraction": None,
        "reason": "; ".join(reasons),
        "budget": None,
        "passed": bool(max(depths) < 2),
        "note": "sparse random soups do not yield a sustained lineage at this horizon",
    })

    ev = Evaluator(track="scratch", shape=24, eval_seed=0)
    b0 = ev.evaluate(Rule.from_bs({0, 3}, {2, 3}))
    rows.append({
        "name": "nonquiescent_b0",
        "rule": b0.rule.bs_string(),
        "shape": 24,
        "horizon": None,
        "max_generations": None,
        "expected": "rejected",
        "depth": 0,
        "score": 0.0,
        "sustained": False,
        "alive_fraction": None,
        "reason": b0.reason,
        "budget": None,
        "passed": not b0.valid,
        "note": "empty background must remain empty; B0 rules are rejected",
    })
    return rows


def controls_json(rows: list[dict]) -> str:
    return json.dumps(rows, indent=2)


def save_controls(rows: list[dict], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(controls_json(rows), encoding="utf-8")
