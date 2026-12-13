# Causal self-replication benchmark

Generated: 2026-10-23T10:52:07.217907+00:00

## Protocol

- Track: `scratch`, 24x24 square torus, 3 states, seed family `auto`.
- Exact evaluation budget: 120 rule evaluations per run; 2 independent runs per method.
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
| evolution | 0.00 +/- 0.00 | 0 | 0/2 | 0/2 | [0] | - | 0.00 +/- 0.00 | 0.00 | 120.0 | 0.83 |
| novelty | 7.42 +/- 7.42 | 2 | 1/2 | 0/2 | [0, 4] | 101.0 | 7.42 +/- 7.42 | 0.50 | 120.5 | 3.31 |
| random_walk | 11.00 +/- 3.83 | 2 | 1/2 | 0/2 | [4, 12] | 56.0 | 11.00 +/- 3.83 | 0.50 | 120.0 | 4.16 |
| rl | 0.00 +/- 0.00 | 0 | 0/2 | 0/2 | [0] | - | 0.00 +/- 0.00 | 0.00 | 120.0 | 1.23 |
| rl_surrogate | 10.23 +/- 10.23 | 2 | 1/2 | 0/2 | [0, 4] | 76.0 | 0.00 +/- 0.00 | 0.00 | 120.0 | 12.61 |

## Post-hoc surrogate ranking

- Unique evaluated rules: 1185 (positive rate 0.08).
- Held-out Spearman(score): 0.430; ROC-AUC(sustained): 0.9385.
- This is a post-hoc diagnostic on pooled search data, not a within-budget result.

## Per-run best rules

| method | run | rule | score | depth | parent | open-ended | held-out | per-seed depths |
|---|---|---|---|---|---|---|---|---|
| evolution | 0 | `count/s3/d9902977b3` | 0.00 | 0 | 0 | no | 0.00 | [0, 0, 0] |
| evolution | 1 | `count/s3/ccbd1070a6` | 0.00 | 0 | 0 | no | 0.00 | [0, 0, 0] |
| novelty | 0 | `count/s3/d9902977b3` | 0.00 | 0 | 0 | no | 0.00 | [0, 0, 0] |
| novelty | 1 | `count/s3/4b4e26ddf8` | 14.83 | 2 | 4 | no | 14.83 | [0, 2, 0] |
| random_walk | 0 | `count/s3/c6d5049257` | 14.83 | 2 | 4 | no | 14.83 | [0, 2, 0] |
| random_walk | 1 | `count/s3/eab12456c4` | 7.17 | 1 | 12 | no | 7.17 | [0, 0, 1] |
| rl | 0 | `count/s3/d9902977b3` | 0.00 | 0 | 0 | no | 0.00 | [0, 0, 0] |
| rl | 1 | `count/s3/ccbd1070a6` | 0.00 | 0 | 0 | no | 0.00 | [0, 0, 0] |
| rl_surrogate | 0 | `count/s3/5bd301328a` | 20.46 | 2 | 4 | no | 0.00 | [0, 2, 1] |
| rl_surrogate | 1 | `count/s3/ccbd1070a6` | 0.00 | 0 | 0 | no | 0.00 | [0, 0, 0] |

## Interpretation

- Best held-out method: `random_walk` (11.00, best search score 11.00).
- Methods that found at least one sustained causal lineage: novelty, random_walk, rl_surrogate.
- Non-replicating controls (Game of Life 12-cell seed, glider, oscillator, dead rule, soup) all scored depth 0, while HighLife and the discovered rules reached depth >= 2.
- Post-hoc surrogate ranking: Spearman 0.43, ROC-AUC 0.9385 on held-out unique rules; sparse positive labels make this diagnostic noisy.
- Sustained lineages with measurable inherited variation (open-ended flag): 0/10 runs. The discovered rules are mostly exact replicators, so causal self-reproduction is demonstrated but open-ended evolution is not yet demonstrated.
- Scores are a causal-lineage proxy, not a formal measure of open-endedness; larger grids, longer horizons, and multi-state rules remain future work.

## Files

- `benchmark.json`: full histories, rules, held-out evaluations, diagnostics.
- `discovery_curves.png`, `heldout_scores.png`, `surrogate_rank.png`.
- `controls.json`: control results.
