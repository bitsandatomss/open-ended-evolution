# Causal self-replication benchmark

Generated: 2026-10-23T10:53:08.008160+00:00

## Protocol

- Track: `scratch`, 24x24 square torus, 3 states, seed family `auto`.
- Exact evaluation budget: 240 rule evaluations per run; 2 independent runs per method.
- Held-out validation: shape 32, shifted seeds (101, 202), same causal protocol.
- Inherited edits per generation: 0 (0 means exact deterministic lineages).
- A lineage generation is counted only when a child is shape-matched, displaced, present after parent ablation at rate <0.5, and absent after matched control ablation at rate >=0.75. Confirmed children are re-tested recursively.
- Exact evaluations are new rule evaluations; cache hits and surrogate/policy proposals are free.

## Controls

| control | expected | depth | passed | reason |
|---|---|---|---|---|
| highlife_strict | >=3 | 3 | yes | max generations reached |
| highlife_fast | >=2 | 2 | yes | max generations reached |
| highlife_orbit | >=2 | 2 | yes | max generations reached |
| b1357_disk | >=2 | 2 | yes | max generations reached |
| b368_lowdeath | >=2 | 2 | yes | max generations reached |
| b123_2x2 | >=2 | 2 | yes | max generations reached |
| highlife_mutation | 0..1 | 1 | yes | no distinct shape-matched offspring |
| b1_mutation_robust | >=2 | 2 | yes | max generations reached |
| gol_12cell | 0..0 | 0 | yes | no distinct shape-matched offspring |
| gol_glider | 0..0 | 0 | yes | no distinct shape-matched offspring |
| b167_oscillator | 0..0 | 0 | yes | no distinct shape-matched offspring |
| dead | 0..0 | 0 | yes | no distinct shape-matched offspring |
| single_cell | 0..0 | 0 | yes | parent size 1 outside [2, 115] |
| highlife_soup | 0..1 | 0 | yes | no distinct shape-matched offspring; no distinct shape-matched offspring; no distinct shape-matched offspring |
| nonquiescent_b0 | rejected | 0 | yes | non-quiescent background |

## Search results

| method | best score | best depth | sustained runs | open-ended runs | parent size | first sustained eval | held-out score | held-out sustained | exact evals | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| novelty | 17.46 +/- 2.63 | 2 | 2/2 | 0/2 | [4, 12] | 125.0 | 17.75 +/- 2.92 | 1.00 | 240.0 | 14.85 |

## Post-hoc surrogate ranking

- Unique evaluated rules: 480 (positive rate 0.20).
- Held-out Spearman(score): 0.581; ROC-AUC(sustained): 0.9195.
- This is a post-hoc diagnostic on pooled search data, not a within-budget result.

## Per-run best rules

| method | run | rule | score | depth | parent | open-ended | held-out | per-seed depths |
|---|---|---|---|---|---|---|---|---|
| novelty | 0 | `count/s3/fbe15d3de1` | 20.09 | 2 | 12 | no | 20.67 | [0, 1, 2] |
| novelty | 1 | `count/s3/4b4e26ddf8` | 14.83 | 2 | 4 | no | 14.83 | [0, 2, 0] |

## Interpretation

- Best held-out method: `novelty` (17.75, best search score 17.46).
- Methods that found at least one sustained causal lineage: novelty.
- Non-replicating controls (Game of Life 12-cell seed, glider, oscillator, dead rule, soup) all scored depth 0, while HighLife and the discovered rules reached depth >= 2.
- Post-hoc surrogate ranking: Spearman 0.58, ROC-AUC 0.9195 on held-out unique rules; sparse positive labels make this diagnostic noisy.
- Sustained lineages with measurable inherited variation (open-ended flag): 0/2 runs. The discovered rules are mostly exact replicators, so causal self-reproduction is demonstrated but open-ended evolution is not yet demonstrated.
- Scores are a causal-lineage proxy, not a formal measure of open-endedness; larger grids, longer horizons, and multi-state rules remain future work.

## Files

- `benchmark.json`: full histories, rules, held-out evaluations, diagnostics.
- `discovery_curves.png`, `heldout_scores.png`, `surrogate_rank.png`.
- `controls.json`: control results.
