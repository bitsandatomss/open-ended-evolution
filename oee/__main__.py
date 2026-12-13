"""Command line entry point: python -m oee {controls,search,benchmark,demo}."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .benchmark import DEFAULT_METHODS, BenchmarkConfig, run_benchmark
from .causality import CausalConfig
from .controls import run_controls, save_controls
from .evaluation import Evaluator
from .search import run_search


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--track", choices=("scratch", "refine"), default="scratch")
    p.add_argument("--shape", type=int, default=24)
    p.add_argument("--kind", default="square", choices=("square", "hex", "triangular"))
    p.add_argument("--seed-family", default=None)
    p.add_argument("--eval-seed", type=int, default=0)
    p.add_argument("--mutation", type=int, default=0)
    p.add_argument("--n-states", type=int, default=2)


def _cmd_controls(args: argparse.Namespace) -> None:
    rows = run_controls()
    for r in rows:
        mark = "PASS" if r["passed"] else "FAIL"
        print(
            f"{mark} {r['name']:20s} depth={r['depth']} "
            f"expected={r['expected']:8s} {r['reason'][:60]}"
        )
    if args.save:
        save_controls(rows, args.save)
    if not all(r["passed"] for r in rows):
        raise SystemExit(1)


def _cmd_search(args: argparse.Namespace) -> None:
    config = CausalConfig.fast()
    if args.mutation:
        config = replace(config, mutations_per_generation=args.mutation)
    ev = Evaluator(
        track=args.track,
        shape=args.shape,
        kind=args.kind,
        seed_family=args.seed_family,
        eval_seed=args.eval_seed,
        causal_config=config,
        n_states=args.n_states,
    )
    result = run_search(
        args.method,
        ev,
        budget_evals=args.budget,
        seed=args.seed,
        refit_epochs=args.refit_epochs,
        final_epochs=args.final_epochs,
    )
    print(f"method: {result.method}")
    print(f"best rule: {result.best_eval.rule.label}")
    print(f"score: {result.best_score:.4f}")
    print(f"depth: {result.best_eval.depth}  sustained: {result.best_eval.sustained}")
    print(f"variation screen: {result.best_eval.variation_screen}")
    print(
        f"first parent size: {result.best_eval.first_parent_size}  "
        f"exact evals: {ev.budget.evaluations}"
    )
    print(f"wall: {result.wall:.2f}s")
    if ev.budget.evaluations > 0:
        print(
            f"rollouts: {ev.budget.rollouts}  "
            f"cell updates: {ev.budget.cell_updates:,}"
        )
    if result.diagnostics:
        print(json.dumps(result.diagnostics, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(
            json.dumps(result.to_dict(), indent=2), encoding="utf-8"
        )


def _cmd_benchmark(args: argparse.Namespace) -> None:
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    cfg = BenchmarkConfig(
        track=args.track,
        shape=args.shape,
        kind=args.kind,
        seed_family=args.seed_family,
        budget=args.budget,
        repeats=args.repeats,
        methods=methods,
        eval_seed=args.eval_seed,
        heldout_shape=args.heldout_shape,
        seed_offset=args.seed_offset,
        mutation=args.mutation,
        n_states=args.n_states,
        output_dir=args.output,
        include_controls=not args.no_controls,
        plots=not args.no_plots,
    )
    payload = run_benchmark(cfg)
    print()
    print(f"{'method':16s} {'best':>7s} {'depth':>5s} {'sust':>5s} {'heldout':>8s}")
    for method, s in payload["summary"].items():
        print(
            f"{method:16s} {s['best_score_mean']:7.2f} {s['best_depth_max']:5d} "
            f"{s['sustained_rate']:5.2f} {s['heldout_score_mean']:8.2f}"
        )
    print(f"output: {payload['output_dir']}")
    if not all(r["passed"] for r in payload["controls"]):
        raise SystemExit(1)


def _cmd_demo(args: argparse.Namespace) -> None:
    config = CausalConfig.fast()
    if args.mutation:
        config = replace(config, mutations_per_generation=args.mutation)
    ev = Evaluator(
        track="scratch", shape=args.shape, eval_seed=args.eval_seed,
        causal_config=config,
        n_states=args.n_states,
    )
    result = run_search("evolution", ev, budget_evals=args.budget, seed=args.seed)
    best = result.best_eval
    print(f"best rule: {best.rule.label}")
    print(f"score: {best.score:.2f}  depth: {best.depth}")
    check = Evaluator(
        track="scratch", shape=args.shape, eval_seed=args.eval_seed,
        n_states=args.n_states,
    )
    full = check.evaluate(best.rule)
    for i, res in enumerate(full.metrics["results"]):
        print(
            f"seed {i}: depth={res['depth']} score={res['score']:.2f} "
            f"alive={res['alive_fraction']:.3f} reason={res['reason']}"
        )
        for g in res["generations"]:
            print(
                f"  generation {g['generation']}: parent {g['parent_size']} -> "
                f"child {g['child_size']}  displacement="
                f"{abs(g['child_centroid'][0] - g['parent_centroid'][0]) + abs(g['child_centroid'][1] - g['parent_centroid'][1]):.1f}  "
                f"ablate={g['ablate_presence']:.2f} control={g['control_presence']:.2f} "
                f"effect={g['causal_effect']:.2f}"
            )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="oee",
        description="Causal self-replication and open-ended evolution harness",
    )
    sub = p.add_subparsers(dest="command", required=True)

    from .lab import register
    register(sub)
    c = sub.add_parser("controls", help="run known positive and negative controls")
    c.add_argument("--save", default="results/controls.json")
    c.set_defaults(func=_cmd_controls)

    s = sub.add_parser("search", help="run one search method")
    _add_common(s)
    s.add_argument("--method", default="evolution", choices=DEFAULT_METHODS)
    s.add_argument("--budget", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--refit-epochs", type=int, default=120)
    s.add_argument("--final-epochs", type=int, default=180)
    s.add_argument("--save", default=None)
    s.set_defaults(func=_cmd_search)

    b = sub.add_parser("benchmark", help="matched-budget comparison")
    _add_common(b)
    b.add_argument("--budget", type=int, default=40)
    b.add_argument("--repeats", type=int, default=2)
    b.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    b.add_argument("--heldout-shape", type=int, default=32)
    b.add_argument("--seed-offset", type=int, default=0)
    b.add_argument("--output", default="results")
    b.add_argument("--no-controls", action="store_true")
    b.add_argument("--no-plots", action="store_true")
    b.set_defaults(func=_cmd_benchmark)

    d = sub.add_parser("demo", help="discover and print one causal lineage")
    d.add_argument("--shape", type=int, default=24)
    d.add_argument("--budget", type=int, default=20)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--eval-seed", type=int, default=0)
    d.add_argument("--mutation", type=int, default=0)
    d.add_argument("--n-states", type=int, default=2)
    d.set_defaults(func=_cmd_demo)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

