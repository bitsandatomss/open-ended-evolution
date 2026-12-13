"""Matched ecological experiments, with paired founder layouts."""
import json
from pathlib import Path

from .habitat import Habitat
from .population import population


def metrics(data):
    end = data['config']['steps']
    s = data['summary']
    events = [data['events'][i] for i in s['transmitted_events']]
    rooted = [e for e in data['events'] if e['parent_depth'] is not None]
    return dict(last_block=max(r['t'] for r in data['series'] if r['counts']),
                late_block_frames=sum(bool(r['counts']) for r in data['series'] if r['t'] > end//2),
                last_rooted=max((e['end'] for e in rooted), default=None),
                last_transmission=max((e['end'] for e in events), default=None),
                late_transmissions=sum(e['end'] > end//2 for e in events),
                transmissions=len(events), faithful_depth=s['faithful_depth'],
                depth=s['max_depth'], truncated=s['truncated'],
                final_active=data['series'][-1]['active'],
                hungry=sum(r.get('hungry', 0) for r in data['series']),
                crowded=sum(r.get('crowded', 0) for r in data['series']),
                updates=data['main']['cell_updates'] + data['replays']['cell_updates'])


def experiment(args):
    from .lab import load_rule
    rule = load_rule(args.rule)
    if args.repeats < 1:
        raise ValueError('repeats must be positive')
    root = Path(args.output) / rule.digest
    root.mkdir(parents=True, exist_ok=True)
    arms = {'unlimited': None,
            'renewal': Habitat(args.reserve, args.recovery),
            'combined': Habitat(args.reserve, args.recovery, args.capacity)}
    rows = []
    for seed in range(args.seed, args.seed + args.repeats):
        for arm, habitat in arms.items():
            data = population(rule, args.side, args.founders, args.steps, args.window,
                              seed, args.replay_limit, habitat)
            name = f'{arm}_{seed}.json'
            (root / name).write_text(json.dumps(data, allow_nan=False), encoding='utf8')
            row = dict(seed=seed, arm=arm, file=name, **metrics(data))
            rows.append(row)
            print(seed, arm, row['last_block'], row['last_transmission'], row['truncated'], flush=True)
    (root / 'summary.json').write_text(json.dumps(rows, indent=2), encoding='utf8')


def control(args):
    if args.repeats < 1:
        raise ValueError('repeats must be positive')
    root = Path(args.output) / 'patch-control'
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(args.seed, args.seed + args.repeats):
        for recovery in (2, 6):
            data = population(None, side=30, founders=12, steps=args.steps, window=1,
                              seed=seed, replay_limit=30000,
                              habitat=Habitat(2, recovery, patches=True))
            name = f'recovery{recovery}_{seed}.json'
            (root / name).write_text(json.dumps(data, allow_nan=False), encoding='utf8')
            row = dict(seed=seed, recovery=recovery, file=name, **metrics(data))
            rows.append(row)
            print(row, flush=True)
    (root / 'summary.json').write_text(json.dumps(rows, indent=2), encoding='utf8')


def register(sub):
    patch = sub.add_parser('patch-control', help='engineered directional inheritance control')
    patch.add_argument('--output', required=True)
    patch.add_argument('--seed', type=int, default=301)
    patch.add_argument('--repeats', type=int, default=3)
    patch.add_argument('--steps', type=int, default=120)
    patch.set_defaults(func=control)
    parser = sub.add_parser('ecology', help='compare unlimited, renewable and crowd-limited worlds')
    parser.add_argument('--rule', required=True)
    parser.add_argument('--output', required=True)
    for name, default in [('seed', 201), ('repeats', 3), ('side', 48), ('steps', 240),
                          ('founders', 6), ('window', 9), ('replay-limit', 5000),
                          ('reserve', 6), ('recovery', 3), ('capacity', 6)]:
        parser.add_argument('--' + name, type=int, default=default)
    parser.set_defaults(func=experiment)
