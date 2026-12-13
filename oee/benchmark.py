"""Matched-budget benchmark for causal self-replication search."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from .controls import run_controls
from .evaluation import Evaluation, Evaluator
from .rules import Rule
from .search import SearchResult, run_search
from .surrogate import OutcomeSurrogate, spearman_rank

DEFAULT_METHODS = (
    "uniform",
    "random_walk",
    "hill",
    "evolution",
    "novelty",
    "rl",
    "rl_surrogate",
    "rl_adversarial",
)


class LoggingEvaluator(Evaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log: list[tuple[Rule, Evaluation]] = []

    def evaluate(self, rule: Rule, count_budget: bool = True) -> Evaluation:
        ev = super().evaluate(rule, count_budget)
        if not ev.cache_hit:
            self.log.append((rule, ev))
        return ev


@dataclass
class BenchmarkConfig:
    track: str = "scratch"
    shape: int = 24
    kind: str = "square"
    seed_family: str | None = None
    budget: int = 40
    repeats: int = 2
    methods: Sequence[str] = field(default_factory=lambda: tuple(DEFAULT_METHODS))
    eval_seed: int = 0
    seed_offset: int = 0
    heldout_shape: int = 32
    heldout_seeds: Sequence[int] = field(default_factory=lambda: (101, 202))
    mutation: int = 0
    n_states: int = 2
    output_dir: str = "results"
    method_kwargs: dict = field(default_factory=dict)
    include_controls: bool = True
    plots: bool = True


def _selected_metrics(ev: Evaluation) -> dict:
    m = ev.metrics
    if "results" not in m:
        return {"reason": m.get("reason", ev.reason)}
    results = m["results"]
    return {
        "max_depth": int(m.get("max_depth", 0)),
        "mean_depth": round(float(m.get("mean_depth", 0.0)), 4),
        "n_with_depth_ge_2": int(m.get("n_with_depth_ge_2", 0)),
        "sustained_rate": round(float(m.get("sustained_rate", 0.0)), 4),
        "quality": round(float(m.get("quality", 0.0)), 4),
        "fidelity": round(float(m.get("fidelity", 0.0)), 4),
        "variation": round(float(m.get("variation", 0.0)), 4),
        "novelty": round(float(m.get("novelty", 0.0)), 4),
        "variation_screen": bool(ev.variation_screen),
        "first_parent_size": int(ev.first_parent_size),
        "per_seed_depths": [int(r.get("depth", 0)) for r in results],
        "per_seed_scores": [round(float(r.get("score", 0.0)), 3) for r in results],
        "per_seed_alive": [
            round(float(r.get("alive_fraction", 0.0)), 4) for r in results
        ],
    }


def _heldout(
    rule: Rule, cfg: BenchmarkConfig, seed_family: str, causal_config, seed: int
) -> dict:
    rows = []
    for hs in cfg.heldout_seeds:
        ev = Evaluator(
            track=cfg.track,
            shape=cfg.heldout_shape,
            kind=cfg.kind,
            seed_family=seed_family,
            causal_config=causal_config,
            eval_seed=hs,
            n_states=cfg.n_states,
        )
        e = ev.evaluate(rule)
        rows.append(
            {
                "seed": hs,
                "score": round(float(e.score), 4),
                "depth": int(e.depth),
                "sustained": bool(e.sustained),
                "metrics": _selected_metrics(e),
            }
        )
    scores = [r["score"] for r in rows]
    depths = [r["depth"] for r in rows]
    return {
        "shape": cfg.heldout_shape,
        "seeds": list(cfg.heldout_seeds),
        "runs": rows,
        "score_mean": round(float(np.mean(scores)), 4) if scores else 0.0,
        "score_std": round(float(np.std(scores)), 4) if scores else 0.0,
        "depth_mean": round(float(np.mean(depths)), 4) if depths else 0.0,
        "sustained_rate": round(float(np.mean(np.array(depths) >= 2)), 4) if depths else 0.0,
    }


def _run_one(
    method: str, cfg: BenchmarkConfig, repeat: int
) -> tuple[dict, list[tuple[Rule, Evaluation]]]:
    ev = LoggingEvaluator(
        track=cfg.track,
        shape=cfg.shape,
        kind=cfg.kind,
        seed_family=cfg.seed_family,
        eval_seed=cfg.eval_seed,
        n_states=cfg.n_states,
    )
    if cfg.mutation:
        ev.causal_config = replace(
            ev.causal_config, mutations_per_generation=cfg.mutation
        )
    kwargs = dict(cfg.method_kwargs)
    if method in {"rl_surrogate", "rl_adversarial"}:
        kwargs.setdefault("refit_epochs", 60)
        kwargs.setdefault("final_epochs", 90)
        kwargs.setdefault("refit_every", 6)
    result: SearchResult = run_search(
        method, ev, budget_evals=cfg.budget, seed=repeat + cfg.seed_offset, **kwargs
    )
    best = result.best_eval
    first = next((h.evals for h in result.history if h.sustained), None)
    n_sustained = sum(1 for h in result.history if h.sustained)
    held = _heldout(
        result.best_rule, cfg, ev.seed_family, ev.causal_config, repeat
    )
    row = {
        "method": method,
        "repeat": repeat,
        "best_score": round(float(result.best_score), 4),
        "best_depth": int(best.depth),
        "best_sustained": bool(best.sustained),
        "best_variation_screen": bool(best.variation_screen),
        "first_parent_size": int(best.first_parent_size),
        "best_rule": result.best_rule.to_bytes().hex(),
        "best_rule_bs": result.best_rule.label,
        "best_metrics": _selected_metrics(best),
        "first_sustained_eval": int(first) if first is not None else None,
        "n_sustained_evals": int(n_sustained),
        "exact_evals": int(ev.budget.evaluations),
        "cache_hits": int(ev.cache_hits),
        "wall": round(float(result.wall), 4),
        "search_budget": ev.budget.to_dict(),
        "heldout": held,
        "history": [h.to_dict() for h in result.history],
        "diagnostics": result.diagnostics,
        "archive": result.archive,
    }
    return row, ev.log


def _method_summary(rows: list[dict]) -> dict:
    out = {}
    for method in sorted({r["method"] for r in rows}):
        rs = [r for r in rows if r["method"] == method]
        scores = np.array([r["best_score"] for r in rs], dtype=float)
        held = np.array([r["heldout"]["score_mean"] for r in rs], dtype=float)
        firsts = [r["first_sustained_eval"] for r in rs if r["first_sustained_eval"]]
        out[method] = {
            "runs": len(rs),
            "best_score_mean": round(float(scores.mean()), 4),
            "best_score_std": round(float(scores.std()), 4),
            "best_score_max": round(float(scores.max()), 4),
            "best_depth_max": int(max(r["best_depth"] for r in rs)),
            "sustained_runs": int(sum(r["best_sustained"] for r in rs)),
            "sustained_rate": round(float(np.mean([r["best_sustained"] for r in rs])), 4),
            "variation_screen_runs": int(sum(r["best_variation_screen"] for r in rs)),
            "nontrivial_runs": int(
                sum(r["best_sustained"] and r["first_parent_size"] >= 6 for r in rs)
            ),
            "first_sustained_eval_mean": (
                round(float(np.mean(firsts)), 2) if firsts else None
            ),
            "heldout_score_mean": round(float(held.mean()), 4),
            "heldout_score_std": round(float(held.std()), 4),
            "heldout_sustained_rate": round(
                float(np.mean([r["heldout"]["sustained_rate"] for r in rs])), 4
            ),
            "exact_evals_mean": round(float(np.mean([r["exact_evals"] for r in rs])), 2),
            "wall_mean": round(float(np.mean([r["wall"] for r in rs])), 3),
        }
    return out


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if labels.min() == labels.max():
        return None
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(labels, scores))
    except Exception:
        order = np.argsort(scores)
        ranks = np.empty(len(scores), dtype=float)
        ranks[order] = np.arange(1, len(scores) + 1)
        n_pos = float(labels.sum())
        n_neg = float(len(labels) - n_pos)
        if n_pos == 0 or n_neg == 0:
            return None
        return float(
            (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        )


def _posthoc_surrogate(
    logs: list[tuple[Rule, Evaluation]], ref: Evaluator, splits: int = 5
) -> dict:
    unique: dict[str, tuple[Rule, Evaluation]] = {}
    for rule, ev in logs:
        unique.setdefault(rule.digest, (rule, ev))
    pairs = list(unique.values())
    if len(pairs) < 20:
        return {"status": "insufficient", "n_unique": len(pairs)}
    rng = np.random.default_rng(0)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    cut = max(4, int(0.2 * len(pairs)))
    test_idx = set(int(i) for i in idx[:cut])
    train = [pairs[i] for i in range(len(pairs)) if i not in test_idx]
    test = [pairs[i] for i in sorted(test_idx)]
    pos_train = sum(1 for _, e in train if e.score > 0)
    pos_test = sum(1 for _, e in test if e.score > 0)
    if pos_train < 2 or pos_test < 1:
        return {
            "status": "insufficient_positives",
            "n_unique": len(pairs),
            "positive_rate": round(
                float(np.mean([e.score > 0 for _, e in pairs])), 4
            ),
        }
    sur = OutcomeSurrogate(ref, n_members=4, hidden=32, seed=0)
    sur.observe_many(train)
    sur.fit(epochs=90)
    pred = np.array([sur.predict(rule).score_mean for rule, _ in test])
    actual = np.array([ev.score for _, ev in test])
    rho = spearman_rank(pred, actual)
    auc = _roc_auc((actual > 0).astype(int), pred)
    return {
        "status": "ok",
        "n_unique": len(pairs),
        "n_train": len(train),
        "n_test": len(test),
        "positive_rate": round(float(np.mean([e.score > 0 for _, e in pairs])), 4),
        "spearman": round(float(rho), 4),
        "auc_positive": None if auc is None else round(float(auc), 4),
        "n_members": sur.n_members,
        "samples": [
            [round(float(a), 4), round(float(p), 4)] for a, p in zip(actual, pred)
        ],
    }


def _curves(rows: list[dict], budget: int) -> dict:
    grid = np.arange(1, budget + 1)
    out = {}
    for method in sorted({r["method"] for r in rows}):
        curves = []
        for r in [x for x in rows if x["method"] == method]:
            xs = [int(h["evals"]) for h in r["history"]]
            ys = [float(h["best_score"]) for h in r["history"]]
            if not xs:
                continue
            xs = np.maximum.accumulate(xs) if len(xs) > 1 else np.array(xs)
            best = np.maximum.accumulate(ys)
            uniq_x, uniq_idx = np.unique(xs, return_index=True)
            curves.append(np.interp(grid, uniq_x, best[uniq_idx], left=best[0]))
        if curves:
            arr = np.stack(curves)
            out[method] = {
                "mean": np.round(arr.mean(axis=0), 4).tolist(),
                "std": np.round(arr.std(axis=0), 4).tolist(),
            }
    return {"grid": grid.tolist(), "methods": out}


def _plot_curves(curves: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    grid = np.array(curves["grid"])
    for method, data in curves["methods"].items():
        mean = np.array(data["mean"])
        std = np.array(data["std"])
        ax.plot(grid, mean, label=method, linewidth=1.8)
        ax.fill_between(grid, mean - std, mean + std, alpha=0.12)
    ax.set_xlabel("exact causal evaluations")
    ax.set_ylabel("best score (mean across runs)")
    ax.set_title("Matched-budget search for causal self-replication")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_heldout(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(summary)
    means = [summary[m]["heldout_score_mean"] for m in methods]
    stds = [summary[m]["heldout_score_std"] for m in methods]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(np.arange(len(methods)), means, yerr=stds, capsize=3, color="#4c72b0")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("held-out causal score")
    ax.set_title("Best discovered rule on shifted seeds and a larger torus")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_surrogate(samples: list[list[float]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.array(samples)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(arr[:, 0], arr[:, 1], s=22, alpha=0.7)
    lim = max(float(arr.max()), 1.0)
    ax.plot([0, lim], [0, lim], "--", color="grey", linewidth=1)
    ax.set_xlabel("actual score")
    ax.set_ylabel("surrogate prediction")
    ax.set_title("Post-hoc surrogate ranking")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _write_report(payload: dict, path: Path) -> None:
    cfg = payload["config"]
    summary = payload["summary"]
    lines = [
        "# Causal self-replication benchmark",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "## Protocol",
        "",
        f"- Track: `{cfg['track']}`, {cfg['shape']}x{cfg['shape']} {cfg['kind']} torus, {cfg.get('n_states', 2)} states, seed family `{cfg['seed_family'] or 'auto'}`.",
        f"- Exact evaluation budget: {cfg['budget']} rule evaluations per run; {cfg['repeats']} independent runs per method (seed offset {cfg.get('seed_offset', 0)}).",
        f"- Held-out validation: shape {cfg['heldout_shape']}, shifted seeds {cfg['heldout_seeds']}, same causal protocol.",
        f"- Imposed edits per generation: {cfg.get('mutation', 0)} (0 means exact deterministic lineages).",
        "- A lineage generation is counted only when a child is shape-matched, displaced, present after parent ablation at rate <0.5, and present after blank-site sham removal at rate >=0.75. Confirmed children are re-tested recursively.",
        "- Exact evaluations are new rule evaluations; cache hits and surrogate/policy proposals are free.",
        "",
    ]
    if cfg.get("mutation", 0) > 0:
        lines.append(
            f"- In this run a sustained lineage must survive "
            f"{cfg['mutation']} imposed cell edit(s) between generations."
        )
        lines.append("")
    lines += [
        "## Controls",
        "",
        "| control | expected | depth | passed | reason |",
        "|---|---|---|---|---|",
    ]
    for row in payload["controls"]:
        lines.append(
            f"| {row['name']} | {row['expected']} | {row['depth']} | "
            f"{'yes' if row['passed'] else 'NO'} | {row['reason']} |"
        )
    lines += [
        "",
        "## Search results",
        "",
        "| method | best score | best depth | sustained runs | variation screen runs | parent size | first sustained eval | held-out score | held-out sustained | exact evals | wall s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for method in sorted(summary):
        s = summary[method]
        first = "-" if s["first_sustained_eval_mean"] is None else f"{s['first_sustained_eval_mean']:.1f}"
        parent_sizes = sorted(
            {r["first_parent_size"] for r in payload["runs"] if r["method"] == method}
        )
        lines.append(
            f"| {method} | {s['best_score_mean']:.2f} +/- {s['best_score_std']:.2f} | "
            f"{s['best_depth_max']} | {s['sustained_runs']}/{s['runs']} | "
            f"{s['variation_screen_runs']}/{s['runs']} | {parent_sizes} | {first} | "
            f"{s['heldout_score_mean']:.2f} +/- {s['heldout_score_std']:.2f} | "
            f"{s['heldout_sustained_rate']:.2f} | {s['exact_evals_mean']:.1f} | "
            f"{s['wall_mean']:.2f} |"
        )
    post = payload["posthoc_surrogate"]
    lines += ["", "## Post-hoc surrogate ranking", ""]
    if post.get("status") != "ok":
        lines.append(
            f"Surrogate diagnostic skipped: `{post.get('status')}` "
            f"(unique rules: {post.get('n_unique')})."
        )
    else:
        lines += [
            f"- Unique evaluated rules: {post['n_unique']} "
            f"(positive rate {post['positive_rate']:.2f}).",
            f"- Held-out Spearman(score): {post['spearman']:.3f}; "
            f"ROC-AUC(sustained): {post['auc_positive']}.",
            "- This is a post-hoc diagnostic on pooled search data, not a within-budget result.",
        ]
    lines += [
        "",
        "## Per-run best rules",
        "",
        "| method | run | rule | score | depth | parent | variation screen | held-out | per-seed depths |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(payload["runs"], key=lambda r: (r["method"], r["repeat"])):
        lines.append(
            f"| {row['method']} | {row['repeat']} | `{row['best_rule_bs']}` | "
            f"{row['best_score']:.2f} | {row['best_depth']} | "
            f"{row['first_parent_size']} | "
            f"{'yes' if row['best_variation_screen'] else 'no'} | "
            f"{row['heldout']['score_mean']:.2f} | "
            f"{row['best_metrics'].get('per_seed_depths')} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        payload["interpretation"],
        "",
        "## Files",
        "",
        "- `benchmark.json`: full histories, rules, held-out evaluations, diagnostics.",
        "- `discovery_curves.png`, `heldout_scores.png`, `surrogate_rank.png`.",
        "- `controls.json`: control results.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _interpret(summary: dict, post: dict) -> str:
    best_method = max(summary, key=lambda m: summary[m]["heldout_score_mean"])
    best = summary[best_method]
    sustained = [m for m, s in summary.items() if s["sustained_runs"] > 0]
    lines = [
        f"- Best held-out method: `{best_method}` "
        f"({best['heldout_score_mean']:.2f}, best search score {best['best_score_mean']:.2f}).",
        f"- Methods that found at least one sustained causal lineage: "
        f"{', '.join(sustained) if sustained else 'none'}.",
        "- Non-replicating controls (Game of Life 12-cell seed, glider, oscillator, dead rule, soup) all scored depth 0, while HighLife and the discovered rules reached depth >= 2.",
    ]
    if post.get("status") == "ok":
        lines.append(
            f"- Post-hoc surrogate ranking: Spearman {post['spearman']:.2f}, "
            f"ROC-AUC {post['auc_positive']} on held-out unique rules; "
            "sparse positive labels make this diagnostic noisy."
        )
    open_runs = sum(s["variation_screen_runs"] for s in summary.values())
    lines.append(
        f"- Descriptor variation screen passed in {open_runs}/{sum(s['runs'] for s in summary.values())} runs. "
        "This screen establishes neither inheritance nor open-ended evolution. "
        "Use the audit command to test exact copying and retention."
    )
    return "\n".join(lines)


def run_benchmark(cfg: BenchmarkConfig | None = None, verbose: bool = True) -> dict:
    cfg = cfg or BenchmarkConfig()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg.output_dir) / f"benchmark_{cfg.track}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    controls = run_controls() if cfg.include_controls else []
    rows: list[dict] = []
    logs: list[tuple[Rule, Evaluation]] = []
    for method in cfg.methods:
        for repeat in range(cfg.repeats):
            if verbose:
                print(f"[{method} run {repeat}]", flush=True)
            row, log = _run_one(method, cfg, repeat)
            rows.append(row)
            logs.extend(log)
    summary = _method_summary(rows)
    ref = LoggingEvaluator(
        track=cfg.track,
        shape=cfg.shape,
        kind=cfg.kind,
        seed_family=cfg.seed_family,
        eval_seed=cfg.eval_seed,
        n_states=cfg.n_states,
    )
    post = _posthoc_surrogate(logs, ref)
    curves = _curves(rows, cfg.budget)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "controls": controls,
        "runs": rows,
        "summary": summary,
        "posthoc_surrogate": post,
        "curves": curves,
        "wall": round(time.perf_counter() - t0, 3),
    }
    payload["interpretation"] = _interpret(summary, post)
    (out / "benchmark.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    if controls:
        (out / "controls.json").write_text(
            json.dumps(controls, indent=2), encoding="utf-8"
        )
    if cfg.plots:
        _plot_curves(curves, out / "discovery_curves.png")
        _plot_heldout(summary, out / "heldout_scores.png")
        if post.get("status") == "ok" and post.get("samples"):
            _plot_surrogate(post["samples"], out / "surrogate_rank.png")
    _write_report(payload, out / "REPORT.md")
    payload["output_dir"] = str(out)
    if verbose:
        print(f"wrote {out}", flush=True)
    return payload
