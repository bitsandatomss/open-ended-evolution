"""Search baselines and surrogate-assisted / RL-guided design.

All methods are compared under the same *exact evaluation* budget.  An
exact evaluation runs the causal lineage test on the same fixed seed suite.
Cheap surrogate predictions and policy proposals do not consume the exact
budget; this is the whole point of the comparison.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .adversary import AdversarialProbe
from .evaluation import Evaluation, Evaluator
from .policy import ActionContext, DesignPolicy, Proposal
from .rules import Rule
from .structures import NoveltyArchive
from .surrogate import OutcomeSurrogate


@dataclass
class SearchRecord:
    iteration: int
    evals: int
    score: float
    raw_score: float
    depth: int
    sustained: bool
    best_score: float
    best_depth: int
    digest: str
    cache_hit: bool
    predicted: float | None = None
    wall: float = 0.0

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["score"] = round(float(self.score), 4)
        d["raw_score"] = round(float(self.raw_score), 4)
        d["best_score"] = round(float(self.best_score), 4)
        d["predicted"] = (
            None if self.predicted is None else round(float(self.predicted), 4)
        )
        d["wall"] = round(float(self.wall), 4)
        return d


@dataclass
class SearchResult:
    method: str
    best_rule: Rule
    best_eval: Evaluation
    history: list[SearchRecord]
    archive: list[dict] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    wall: float = 0.0
    seed: int = 0

    @property
    def best_score(self) -> float:
        return float(self.best_eval.score)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "seed": self.seed,
            "best_score": round(self.best_score, 4),
            "best_depth": int(self.best_eval.depth),
            "best_sustained": bool(self.best_eval.sustained),
            "best_rule_bytes": self.best_eval.rule.to_bytes().hex(),
            "best_eval": self.best_eval.to_dict(),
            "history": [r.to_dict() for r in self.history],
            "archive": self.archive,
            "diagnostics": self.diagnostics,
            "wall": round(float(self.wall), 4),
        }


def _add_archive(archive: list[Rule], rule: Rule, ev: Evaluation, limit: int = 40) -> None:
    if any(r.digest == rule.digest for r in archive):
        return
    if ev.score <= 0 and not ev.sustained and len(archive) >= 10:
        return
    archive.append(rule)
    if len(archive) > limit:
        archive.pop(0)


def run_search(
    method: str,
    evaluator: Evaluator,
    budget_evals: int = 100,
    seed: int = 0,
    **kwargs,
) -> SearchResult:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    dispatch: dict[str, Callable] = {
        "uniform": _uniform,
        "random_walk": _random_walk,
        "hill": _hill,
        "evolution": _evolution,
        "novelty": _novelty,
        "rl": _rl,
        "rl_surrogate": _rl_surrogate,
        "rl_adversarial": _rl_adversarial,
    }
    if method not in dispatch:
        raise ValueError(f"unknown method {method}; available {sorted(dispatch)}")
    result = dispatch[method](
        evaluator, budget_evals=budget_evals, rng=rng, seed=seed, **kwargs
    )
    result.wall = time.perf_counter() - t0
    return result


def _make_result(
    method: str, evaluator: Evaluator, best_rule: Rule, best_ev: Evaluation,
    history: list[SearchRecord], archive: list[Rule], seed: int, diagnostics: dict | None = None
) -> SearchResult:
    return SearchResult(
        method=method,
        best_rule=best_rule,
        best_eval=best_ev,
        history=history,
        archive=[{"digest": r.digest, "bs": _bs(r)} for r in archive[:40]],
        diagnostics=diagnostics or {},
        seed=seed,
    )


def _bs(rule: Rule) -> str:
    return rule.label


def _record(
    history: list[SearchRecord],
    ev: Evaluation,
    iteration: int,
    best: Evaluation,
    cache_hit: bool,
    predicted: float | None = None,
) -> None:
    history.append(
        SearchRecord(
            iteration=iteration,
            evals=evaluator_evals(),
            score=ev.score,
            raw_score=ev.raw_score,
            depth=ev.depth,
            sustained=ev.sustained,
            best_score=best.score,
            best_depth=best.depth,
            digest=ev.rule.digest,
            cache_hit=cache_hit,
            predicted=predicted,
            wall=ev.wall,
        )
    )


# a lightweight hook replaced by each runner via closure
_EVALS = [0]


def evaluator_evals() -> int:
    return _EVALS[0]


def _set_evals(n: int) -> None:
    _EVALS[0] = n


def _seeded(
    evaluator: Evaluator, rule: Rule, history: list[SearchRecord], best: Evaluation,
    iteration: int, predicted: float | None = None
) -> tuple[Evaluation, Evaluation]:
    ev = evaluator.evaluate(rule)
    _set_evals(evaluator.budget.evaluations)
    if ev.score > best.score or (ev.score == best.score and ev.depth > best.depth):
        best = ev
    _record(history, ev, iteration, best, ev.cache_hit, predicted)
    return ev, best


def _uniform(
    evaluator: Evaluator, budget_evals: int, rng: np.random.Generator, seed: int, **kwargs
) -> SearchResult:
    history: list[SearchRecord] = []
    best: Evaluation | None = None
    archive: list[Rule] = []
    it = 0
    guard = 0
    while evaluator.budget.evaluations < max(1, budget_evals) and guard < budget_evals * 20:
        guard += 1
        rule = evaluator.initial_rule(rng)
        ev = evaluator.evaluate(rule)
        _set_evals(evaluator.budget.evaluations)
        if best is None or ev.score > best.score:
            best = ev
        _add_archive(archive, rule, ev)
        _record(history, ev, it, best, ev.cache_hit)
        it += 1
    assert best is not None
    return _make_result("uniform", evaluator, best.rule, best, history, archive, seed)


def _random_walk(
    evaluator: Evaluator, budget_evals: int, rng: np.random.Generator, seed: int, **kwargs
) -> SearchResult:
    history: list[SearchRecord] = []
    cur_rule = evaluator.initial_rule(rng)
    cur = evaluator.evaluate(cur_rule)
    _set_evals(evaluator.budget.evaluations)
    best = cur
    _record(history, cur, 0, best, cur.cache_hit)
    archive: list[Rule] = []
    it = 1
    guard = 0
    while evaluator.budget.evaluations < budget_evals and guard < budget_evals * 20:
        guard += 1
        cand_rule = cur_rule.mutate(
            rng,
            n_mutations=int(rng.integers(1, 4)),
            candidate_indices=np.arange(1, cur_rule.table.size),
        )
        ev = evaluator.evaluate(cand_rule)
        _set_evals(evaluator.budget.evaluations)
        if ev.score > best.score:
            best = ev
        _add_archive(archive, cand_rule, ev)
        _record(history, ev, it, best, ev.cache_hit)
        cur_rule, cur = cand_rule, ev
        it += 1
    return _make_result("random_walk", evaluator, best.rule, best, history, archive, seed)


def _hill(
    evaluator: Evaluator, budget_evals: int, rng: np.random.Generator, seed: int, **kwargs
) -> SearchResult:
    history: list[SearchRecord] = []
    cur_rule = evaluator.initial_rule(rng)
    cur = evaluator.evaluate(cur_rule)
    _set_evals(evaluator.budget.evaluations)
    best = cur
    _record(history, cur, 0, best, cur.cache_hit)
    archive: list[Rule] = []
    since = 0
    it = 1
    guard = 0
    while evaluator.budget.evaluations < budget_evals and guard < budget_evals * 20:
        guard += 1
        if since >= 18:
            cur_rule = best.rule.mutate(
                rng, n_mutations=int(rng.integers(2, 6)),
                candidate_indices=np.arange(1, best.rule.table.size),
            )
            since = 0
        else:
            k = 1 if rng.random() < 0.8 else 2
            cur_rule = cur_rule.mutate(
                rng, n_mutations=k,
                candidate_indices=np.arange(1, cur_rule.table.size),
            )
        ev = evaluator.evaluate(cur_rule)
        _set_evals(evaluator.budget.evaluations)
        _add_archive(archive, cur_rule, ev)
        if ev.score > cur.score + 1e-9 or (
            abs(ev.score - cur.score) < 1e-9 and rng.random() < 0.3
        ):
            cur_rule, cur = cur_rule, ev
            since = 0
        else:
            since += 1
        if ev.score > best.score:
            best = ev
            since = 0
        _record(history, ev, it, best, ev.cache_hit)
        it += 1
    return _make_result("hill", evaluator, best.rule, best, history, archive, seed)


def _evolution(
    evaluator: Evaluator, budget_evals: int, rng: np.random.Generator, seed: int, **kwargs
) -> SearchResult:
    history: list[SearchRecord] = []
    pop_size = int(kwargs.get("pop_size", 6))
    base = evaluator.initial_rule(rng)
    base_ev = evaluator.evaluate(base)
    _set_evals(evaluator.budget.evaluations)
    pop: list[tuple[Rule, Evaluation]] = [(base, base_ev)]
    best = base_ev
    _record(history, base_ev, 0, best, base_ev.cache_hit)
    archive: list[Rule] = []
    it = 1
    guard = 0
    while len(pop) < pop_size and evaluator.budget.evaluations < budget_evals:
        r = base.mutate(
            rng, n_mutations=int(rng.integers(1, 4)),
            candidate_indices=np.arange(1, base.table.size),
        )
        ev = evaluator.evaluate(r)
        _set_evals(evaluator.budget.evaluations)
        pop.append((r, ev))
        if ev.score > best.score:
            best = ev
        _add_archive(archive, r, ev)
        _record(history, ev, it, best, ev.cache_hit)
        it += 1
    while evaluator.budget.evaluations < budget_evals and guard < budget_evals * 20:
        guard += 1
        contestants = rng.choice(len(pop), size=min(3, len(pop)), replace=False)
        parent = pop[int(contestants[np.argmax([pop[i][1].score for i in contestants])])]
        child_rule = parent[0].mutate(
            rng, n_mutations=int(rng.integers(1, 3)),
            candidate_indices=np.arange(1, parent[0].table.size),
        )
        if rng.random() < 0.25 and len(pop) > 1:
            other = pop[int(rng.integers(0, len(pop)))][0]
            child_rule = _crossover(parent[0], other, rng)
        ev = evaluator.evaluate(child_rule)
        _set_evals(evaluator.budget.evaluations)
        worst_i = int(np.argmin([p[1].score for p in pop]))
        if ev.score > pop[worst_i][1].score:
            pop[worst_i] = (child_rule, ev)
        if ev.score > best.score:
            best = ev
        _add_archive(archive, child_rule, ev)
        _record(history, ev, it, best, ev.cache_hit)
        it += 1
    return _make_result("evolution", evaluator, best.rule, best, history, archive, seed)


def _crossover(a: Rule, b: Rule, rng: np.random.Generator) -> Rule:
    if a.table.size != b.table.size:
        return a
    mask = rng.random(a.table.size) < 0.5
    table = a.table.copy()
    table[mask] = b.table[mask]
    table[0] = 0
    return Rule(a.kind, a.n_states, table, a.encoding)


def _novelty(
    evaluator: Evaluator, budget_evals: int, rng: np.random.Generator, seed: int, **kwargs
) -> SearchResult:
    history: list[SearchRecord] = []
    archive_nov = NoveltyArchive(k=5, capacity=500, seed=seed)
    cur_rule = evaluator.initial_rule(rng)
    cur = evaluator.evaluate(cur_rule)
    _set_evals(evaluator.budget.evaluations)
    cur_nov = archive_nov.add(np.asarray(cur.behavior), {"score": cur.score})
    best = cur
    _record(history, cur, 0, best, cur.cache_hit)
    archive: list[Rule] = [cur_rule]
    it = 1
    guard = 0
    while evaluator.budget.evaluations < budget_evals and guard < budget_evals * 20:
        guard += 1
        cand_rule = cur_rule.mutate(
            rng, n_mutations=int(rng.integers(1, 4)),
            candidate_indices=np.arange(1, cur_rule.table.size),
        )
        ev = evaluator.evaluate(cand_rule)
        _set_evals(evaluator.budget.evaluations)
        nov = archive_nov.novelty(np.asarray(ev.behavior))
        accept = nov > cur_nov or ev.score > cur.score + 1e-9 or rng.random() < 0.1
        if accept:
            cur_rule, cur, cur_nov = cand_rule, ev, nov
        archive_nov.add(np.asarray(ev.behavior), {"score": ev.score})
        if ev.score > best.score:
            best = ev
        _add_archive(archive, cand_rule, ev)
        _record(history, ev, it, best, ev.cache_hit)
        it += 1
        if it % 40 == 0 and best.score == 0:
            cur_rule = evaluator.initial_rule(rng)
            cur = evaluator.evaluate(cur_rule)
            _set_evals(evaluator.budget.evaluations)
            cur_nov = archive_nov.add(np.asarray(cur.behavior), {"score": cur.score})
            _add_archive(archive, cur_rule, cur)
            if cur.score > best.score:
                best = cur
            _record(history, cur, it, best, cur.cache_hit)
            it += 1
    diagnostics = {"novelty_archive": len(archive_nov.items)}
    return _make_result("novelty", evaluator, best.rule, best, history, archive, seed, diagnostics)


def _unique_proposal(
    policy: DesignPolicy, ctx: ActionContext, seen: set[str], rng: np.random.Generator,
    attempts: int = 8,
) -> Proposal:
    prop = policy.propose(ctx)
    for _ in range(attempts):
        if prop.rule.digest not in seen:
            return prop
        prop = policy.propose(ctx)
    return prop


def _rl(
    evaluator: Evaluator, budget_evals: int, rng: np.random.Generator, seed: int,
    **kwargs,
) -> SearchResult:
    policy = DesignPolicy(
        evaluator, seed=seed, max_edits=int(kwargs.get("max_edits", 2)), lr=3e-3
    )
    init_rule = evaluator.initial_rule(rng)
    init_ev = evaluator.evaluate(init_rule)
    _set_evals(evaluator.budget.evaluations)
    best = init_ev
    history: list[SearchRecord] = []
    _record(history, init_ev, 0, best, init_ev.cache_hit)
    archive: list[Rule] = [init_rule]
    ctx = ActionContext(
        evaluator=evaluator, best=init_rule, archive=archive, rng=rng,
        best_score=init_ev.score, last_score=init_ev.score, budget=budget_evals,
    )
    pending: list[tuple[Proposal, float]] = []
    seen = {init_rule.digest}
    baseline = init_ev.score
    update_every = int(kwargs.get("update_every", 6))
    it = 1
    guard = 0
    while evaluator.budget.evaluations < budget_evals and guard < budget_evals * 30:
        guard += 1
        prop = _unique_proposal(policy, ctx, seen, rng)
        seen.add(prop.rule.digest)
        ev = evaluator.evaluate(prop.rule)
        _set_evals(evaluator.budget.evaluations)
        ctx.evals = evaluator.budget.evaluations
        ctx.last_score = ev.score
        reward = (ev.score - baseline) / 20.0
        if ev.cache_hit:
            reward -= 0.1
        pending.append((prop, reward))
        _add_archive(archive, prop.rule, ev)
        if ev.score > best.score:
            best = ev
            ctx.best = prop.rule
            ctx.best_score = ev.score
            ctx.since_improvement = 0
        else:
            ctx.since_improvement += 1
        baseline = 0.9 * baseline + 0.1 * ev.score
        _record(history, ev, it, best, ev.cache_hit)
        it += 1
        if len(pending) >= update_every:
            policy.update([p for p, _ in pending], [r for _, r in pending])
            pending = []
    if pending:
        policy.update([p for p, _ in pending], [r for _, r in pending])
    return _make_result(
        "rl", evaluator, best.rule, best, history, archive, seed,
        {"policy_evals": it},
    )


def _rl_surrogate(
    evaluator: Evaluator, budget_evals: int, rng: np.random.Generator, seed: int,
    adversarial: bool = False, **kwargs,
) -> SearchResult:
    method = "rl_adversarial" if adversarial else "rl_surrogate"
    policy = DesignPolicy(
        evaluator, seed=seed + 1, max_edits=int(kwargs.get("max_edits", 2)), lr=3e-3
    )
    surrogate = OutcomeSurrogate(evaluator, seed=seed + 2)
    probe = AdversarialProbe(evaluator, n_trials=2, seed=seed + 3)
    init_rule = evaluator.initial_rule(rng)
    init_ev = evaluator.evaluate(init_rule)
    _set_evals(evaluator.budget.evaluations)
    surrogate.observe_many([(init_rule, init_ev)])
    best = init_ev
    history: list[SearchRecord] = []
    _record(history, init_ev, 0, best, init_ev.cache_hit)
    archive: list[Rule] = [init_rule]
    ctx = ActionContext(
        evaluator=evaluator, best=init_rule, archive=archive, rng=rng,
        best_score=init_ev.score, last_score=init_ev.score, budget=budget_evals,
    )
    exact_seen = {init_rule.digest}
    pairs: list[tuple[Rule, Evaluation]] = [(init_rule, init_ev)]
    baseline = init_ev.score
    it = 1
    batch = int(kwargs.get("batch", 6))
    verify = int(kwargs.get("verify", 2))
    refit_every = int(kwargs.get("refit_every", 4))
    refit_epochs = int(kwargs.get("refit_epochs", 120))
    final_epochs = int(kwargs.get("final_epochs", 180))
    last_fit = 0
    guard = 0
    proposals_total = 0
    while evaluator.budget.evaluations < budget_evals and guard < budget_evals * 30:
        guard += 1
        proposals: list[Proposal] = []
        seen_local: set[str] = set()
        for _ in range(batch):
            prop = _unique_proposal(policy, ctx, exact_seen | seen_local, rng)
            seen_local.add(prop.rule.digest)
            proposals.append(prop)
            proposals_total += 1
        if not proposals:
            break
        preds = surrogate.predict_many([p.rule for p in proposals])
        order = np.argsort([pr.acquisition for pr in preds])[::-1]
        selected = list(order[:verify])
        rewards: list[float] = []
        selected_props: list[Proposal] = []
        for idx in selected:
            if evaluator.budget.evaluations >= budget_evals:
                break
            prop = proposals[int(idx)]
            if prop.rule.digest in exact_seen:
                continue
            pred = preds[int(idx)]
            ev = evaluator.evaluate(prop.rule)
            _set_evals(evaluator.budget.evaluations)
            exact_seen.add(prop.rule.digest)
            pairs.append((prop.rule, ev))
            surrogate.observe_many([(prop.rule, ev)])
            reward = (ev.score - baseline) / 20.0
            robust_bonus = 0.0
            new_best = ev.score > best.score
            remaining = budget_evals - evaluator.budget.evaluations
            if adversarial and new_best and remaining >= 1:
                adv = probe.probe_seed(
                    prop.rule, evaluator.seeds[0], base_score=ev.score,
                    n_trials=1,
                )
                robust_bonus = 0.25 * (adv.robust_score - ev.score) / 20.0
                reward += robust_bonus
                remaining = budget_evals - evaluator.budget.evaluations
                if (
                    adv.worst_seed is not None
                    and ev.score > adv.worst_score
                    and remaining >= 1
                ):
                    # mine the failure for surrogate training
                    ev_fail = _evaluate_seed(evaluator, prop.rule, adv.worst_seed)
                    surrogate.observe_many([(prop.rule, ev_fail)])
            _add_archive(archive, prop.rule, ev)
            if ev.score > best.score:
                best = ev
                ctx.best = prop.rule
                ctx.best_score = ev.score
                ctx.since_improvement = 0
            else:
                ctx.since_improvement += 1
            baseline = 0.9 * baseline + 0.1 * ev.score
            rewards.append(reward)
            selected_props.append(prop)
            _record(history, ev, it, best, ev.cache_hit, predicted=pred.score_mean)
            it += 1
        if selected_props:
            policy.update(selected_props, rewards)
        if evaluator.budget.evaluations - last_fit >= refit_every:
            surrogate.fit(epochs=refit_epochs)
            last_fit = evaluator.budget.evaluations
    surrogate.fit(epochs=final_epochs)
    diagnostics = {
        "surrogate": surrogate.diagnostics(),
        "proposals_total": proposals_total,
        "verify_rate": round(len(pairs) / max(1, proposals_total), 4),
    }
    return _make_result(
        method, evaluator, best.rule, best, history, archive, seed, diagnostics
    )


def _evaluate_seed(evaluator: Evaluator, rule: Rule, s: np.ndarray) -> Evaluation:
    from .causality import score_seeds

    eng = evaluator.engine(rule)
    evaluator.budget.evaluations += 1
    metrics = score_seeds(eng, [s], evaluator.causal_config, evaluator.budget)
    return Evaluation(
        rule=rule,
        score=float(metrics["score"]),
        raw_score=float(metrics["score"]),
        depth=int(metrics["max_depth"]),
        sustained=bool(metrics["n_with_depth_ge_2"] > 0),
        valid=True,
        metrics=metrics,
        behavior=list(metrics["behavior"]),
        reason="adversarial seed",
    )


def _rl_adversarial(
    evaluator: Evaluator, budget_evals: int, rng: np.random.Generator, seed: int,
    **kwargs,
) -> SearchResult:
    return _rl_surrogate(
        evaluator, budget_evals, rng, seed, adversarial=True, **kwargs
    )
