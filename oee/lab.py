"""Search and replay for the state-resolved assay. All archive labels are exact."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .assay import Assay, additive_rule, sample, variants, key, census
from .rules import Rule


def load_rule(source):
    if source == "highlife":
        return Rule.from_bs({3, 6}, {2, 3})
    if source == "additive":
        return additive_rule()
    raw = Path(source).read_text(encoding="utf-8-sig").strip()
    if raw.startswith("{"):
        obj = json.loads(raw)
        raw = obj.get("rule_hex") or obj["best_rule_bytes"]
    return Rule.from_bytes(bytes.fromhex(raw))


def reachable(states):
    # Counts of all nonzero states together cannot exceed eight neighbors.
    indices = np.arange(1, states * 9 ** (states - 1))
    return indices[sum((indices // 9**s) % 9 for s in range(states - 1)) <= 8]


def discover(assay, tile, states, budget, seed, method):
    """Uniform baseline, MAP-Elites, or ensemble-ranked MAP-Elites."""
    if budget < 1 or assay.budget.evaluations:
        raise ValueError("use a fresh assay and a positive budget")
    rng = np.random.default_rng(seed)
    allowed = reachable(states)
    archive, history, seen = {}, [], set()
    model = None
    features, labels = [], []

    def propose():
        if method == "uniform" or not archive or rng.random() < 0.3:
            table = np.zeros(states * 9 ** (states - 1), dtype=np.uint8)
            active = allowed[rng.random(len(allowed)) < rng.uniform(.12, .6)]
            table[active] = rng.integers(1, states, len(active))
            return Rule("count", states, table)
        elite = list(archive.values())[int(rng.integers(len(archive)))]
        return elite[0].mutate(rng, int(rng.integers(1, 5)), allowed)

    for i in range(budget):
        if method == "guided" and i >= 12 and i % 4 == 0:
            from sklearn.ensemble import ExtraTreesRegressor
            model = ExtraTreesRegressor(n_estimators=32, random_state=seed + i)
            model.fit(features, labels)
        ranked = model is not None and i % 5 != 0
        pool = {}
        for _ in range(2000):
            rule = propose()
            if rule.digest not in seen:
                pool[rule.digest] = rule
            if len(pool) >= (32 if ranked else 1):
                break
        if not pool:
            raise RuntimeError("proposal space exhausted")
        candidates = list(pool.values())
        prediction = spread = None
        if ranked:
            x = np.stack([r.table[allowed] for r in candidates])
            preds = np.stack([tree.predict(x) for tree in model.estimators_])
            mean, std = preds.mean(0), preds.std(0)
            index = int(np.argmax(mean + std))
            prediction, spread = float(mean[index]), float(std[index])
            rule = candidates[index]
        seen.add(rule.digest)
        evidence = assay.evaluate(rule, tile)
        base = evidence["base"]
        first = base["events"][0]
        # Keep non-reproducing stepping stones in separate population bins.
        niche = (base["depth"], first["steps"], first["final_population"].bit_length())
        quality = 10 * base["depth"] + 5 * (evidence["retention_rate"] or 0)
        if niche not in archive or quality > archive[niche][1]:
            archive[niche] = (rule, quality, evidence)
        features.append(rule.table[allowed])
        labels.append(quality)
        history.append(dict(digest=rule.digest, niche=niche, score=quality,
                            prediction=prediction, disagreement=spread,
                            cell_updates=assay.budget.cell_updates))
    winner, score, evidence = max(archive.values(), key=lambda x: x[1])
    return dict(method=method, seed=seed, score=score, rule_hex=winner.to_bytes().hex(),
                evidence=evidence, history=history, archive=[
                    dict(niche=k, score=q, rule_hex=r.to_bytes().hex())
                    for k, (r, q, _) in archive.items()])


def check_holdout(train, test, states):
    def identities(tile):
        return {key(tile), *(key(v) for v in variants(tile, states))}
    if identities(train) & identities(test):
        raise ValueError("training and held-out patterns or edits overlap")


def run(args):
    if args.command == "discover":
        check_holdout(sample(args.pattern), sample(args.heldout), args.states)
    start = perf_counter()
    assay = Assay(args.horizon, args.generations)
    tile = sample(args.pattern)
    if args.command == "audit":
        rule = load_rule(args.rule)
        report = dict(rule_hex=rule.to_bytes().hex(), evidence=assay.evaluate(rule, tile))
    else:
        report = discover(assay, tile, args.states, args.budget, args.seed, args.method)
        rule = Rule.from_bytes(bytes.fromhex(report["rule_hex"]))
        heldout = Assay(args.horizon * 2, args.generations + 1)
        report["heldout"] = dict(pattern=args.heldout, horizon=heldout.horizon,
                                 generations=heldout.generations,
                                 evidence=heldout.evaluate(rule, sample(args.heldout)),
                                 budget=heldout.budget.to_dict())
    report.update(protocol="exact-copy-v1", digest=rule.digest, pattern=args.pattern,
                  horizon=args.horizon, generations=args.generations,
                  budget=assay.budget.to_dict(), elapsed=perf_counter() - start)
    path = Path(args.output)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    e = report["evidence"]
    print(f"{rule.digest}  depth {e['base']['depth']}  retained {e['retained']}/{len(e['pairs'])}"
          f"  exact evaluations {assay.budget.evaluations}  {path}")


def run_census(args):
    data = census(load_rule(args.rule), sample(args.pattern), args.steps, args.gap, args.edit)
    data["pattern"] = args.pattern
    path = Path(args.output)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf8")
    for arm, rows in data["series"].items():
        print(arm, rows[-1])


def run_population(args):
    from .population import population
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    path = Path(args.output)
    path.mkdir(parents=True, exist_ok=True)
    summary = []
    rule = load_rule(args.rule)
    for seed in range(args.seed, args.seed + args.repeats):
        data = population(rule, args.side, args.founders, args.steps, args.window,
                          seed, args.replay_limit)
        name = f"{rule.digest}_{seed}.json"
        (path / name).write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        row = dict(seed=seed, file=name, **data["summary"])
        row["transmitted_events"] = len(row["transmitted_events"])
        summary.append(row)
        print(row, flush=True)
    (path / f"{rule.digest}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8")


def register(sub):
    from .ecology import register as register_ecology
    register_ecology(sub)
    from .population_search import run_screen
    screen = sub.add_parser("population-search", help="screen neighboring rules for in-world transmission")
    screen.add_argument("--repeats", type=int, default=3)
    screen.add_argument("--output", required=True)
    screen.set_defaults(func=run_screen)
    pop = sub.add_parser("population", help="trace in-world reproduction from identical founders")
    pop.add_argument("--rule", required=True)
    pop.add_argument("--side", type=int, default=48)
    pop.add_argument("--founders", type=int, default=6)
    pop.add_argument("--steps", type=int, default=120)
    pop.add_argument("--window", type=int, default=15)
    pop.add_argument("--seed", type=int, default=0)
    pop.add_argument("--repeats", type=int, default=1)
    pop.add_argument("--replay-limit", type=int, default=2000)
    pop.add_argument("--output", required=True)
    pop.set_defaults(func=run_population)
    patterns = ("block", "large", "disk", "elbow", "highlife")
    observe = sub.add_parser("census", help="count exact types without isolation")
    observe.add_argument("--rule", required=True)
    observe.add_argument("--pattern", choices=patterns, default="block")
    observe.add_argument("--steps", type=int, default=60)
    observe.add_argument("--gap", type=int, default=4)
    observe.add_argument("--edit", type=int, default=0)
    observe.add_argument("--output", required=True)
    observe.set_defaults(func=run_census)
    audit = sub.add_parser("audit", help="verify exact reproduction and edit retention")
    audit.add_argument("--rule", required=True, help="highlife, additive, .hex or saved JSON")
    search = sub.add_parser("discover", help="search using exact reproduction and retention")
    search.add_argument("--method", choices=("uniform", "map", "guided"), default="guided")
    search.add_argument("--states", type=int, choices=(2, 3), default=2)
    search.add_argument("--budget", type=int, default=40)
    search.add_argument("--seed", type=int, default=0)
    search.add_argument("--heldout", choices=patterns, default="large")
    for cmd in (audit, search):
        cmd.add_argument("--pattern", choices=patterns, default="block")
        cmd.add_argument("--horizon", type=int, default=16)
        cmd.add_argument("--generations", type=int, default=3)
        cmd.add_argument("--output", required=True)
        cmd.set_defaults(func=run)


