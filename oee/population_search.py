"""Screen non-additive one-entry neighbors and validate a frozen winner."""
import json
from pathlib import Path

from .assay import additive_rule
from .population import population


def rank(result):
    s = result['summary']
    if s['truncated']:
        return (-1, -1, -1)
    return (s['faithful_depth'], len(s['transmitted_events']), s['max_depth'])


def run_screen(args):
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    base = additive_rule()
    rows = []
    # All possible single-entry changes to blank centers with 1..8 state-one
    # neighbors and no state-two neighbors. Never edit a running world.
    for index in range(1, 9):
        for value in range(3):
            if value == base.table[index]:
                continue
            rule = base.with_entry(index, value)
            data = population(rule, side=36, steps=54, window=9, seed=0)
            rows.append(dict(index=index, value=value, digest=rule.digest,
                             rule_hex=rule.to_bytes().hex(), rank=rank(data),
                             summary=data['summary'], main=data['main'], replays=data['replays']))
            print(rule.digest, rank(data), flush=True)
    winner = max(rows, key=lambda r: r['rank'])
    if winner['rank'][0] < 0:
        raise RuntimeError("all trials were truncated")
    rule = base.with_entry(winner['index'], winner['value'])
    heldout = []
    for seed in range(101, 101 + args.repeats):
        data = population(rule, side=48, steps=120, window=9, seed=seed)
        name = f"{rule.digest}_{seed}.json"
        (out / name).write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        heldout.append(dict(file=name, rank=rank(data), summary=data["summary"]))
        print(name, rank(data), flush=True)
    report = dict(protocol="population-screen-v1", rule_hex=winner["rule_hex"],
                  discovery=dict(side=36, steps=54, window=9, seed=0, founders=6),
                  winner=winner['digest'], candidates=rows, heldout=heldout)
    (out / 'screen.json').write_text(json.dumps(report, indent=2), encoding='utf8')
