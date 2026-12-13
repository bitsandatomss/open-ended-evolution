# Causal self-replication benchmark

Generated: 2026-10-23T10:37:37.705383+00:00

## Protocol

- Track: `scratch`, 24x24 square torus, seed family `auto`.
- Exact evaluation budget: 40 rule evaluations per run; 2 independent runs per method.
- Held-out validation: shape 32, shifted seeds (101, 202), same causal protocol.
- Inherited edits per generation: 1 (0 means exact deterministic lineages).
- A lineage generation is counted only when a child is shape-matched, displaced, present after parent ablation at rate <0.5, and absent after matched control ablation at rate >=0.75. Confirmed children are re-tested recursively.
- Exact evaluations are new rule evaluations; cache hits and surrogate/policy proposals are free.

- In this run a sustained lineage must survive 1 inherited cell edit(s) between generations.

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
| evolution | 11.17 +/- 3.67 | 2 | 1/2 | 0/2 | [4] | 29.0 | 15.89 +/- 1.06 | 0.75 | 40.0 | 3.29 |
| novelty | 27.33 +/- 0.00 | 2 | 2/2 | 0/2 | [4] | 27.5 | 27.33 +/- 0.00 | 1.00 | 40.0 | 6.87 |
| random_walk | 14.06 +/- 0.56 | 2 | 1/2 | 0/2 | [4] | 15.0 | 20.97 +/- 6.36 | 1.00 | 40.0 | 1.92 |
| rl | 14.17 +/- 0.67 | 2 | 1/2 | 0/2 | [9] | 26.0 | 19.11 +/- 8.22 | 0.75 | 40.0 | 3.30 |
| rl_surrogate | 10.32 +/- 2.82 | 1 | 0/2 | 0/2 | [4, 9] | - | 14.89 +/- 14.89 | 0.50 | 40.0 | 2.92 |

## Post-hoc surrogate ranking

- Unique evaluated rules: 372 (positive rate 0.22).
- Held-out Spearman(score): 0.382; ROC-AUC(sustained): 0.7548.
- This is a post-hoc diagnostic on pooled search data, not a within-budget result.

## Per-run best rules

| method | run | rule | score | depth | parent | open-ended | held-out | per-seed depths |
|---|---|---|---|---|---|---|---|---|
| evolution | 0 | `B127/S037` | 7.50 | 1 | 4 | no | 16.94 | [0, 1, 0] |
| evolution | 1 | `B28/S02578` | 14.83 | 2 | 4 | no | 14.83 | [0, 2, 0] |
| novelty | 0 | `B1/S347` | 27.33 | 2 | 4 | no | 27.33 | [0, 2, 2] |
| novelty | 1 | `B2/S13578` | 27.33 | 2 | 4 | no | 27.33 | [0, 2, 2] |
| random_walk | 0 | `B2457/S01346` | 13.50 | 1 | 4 | no | 27.33 | [0, 1, 1] |
| random_walk | 1 | `B23468/S0123678` | 14.61 | 2 | 4 | no | 14.61 | [0, 2, 0] |
| rl | 0 | `B14678/S078` | 14.83 | 2 | 9 | no | 10.89 | [2, 0, 0] |
| rl | 1 | `B12/S3467` | 13.50 | 1 | 9 | no | 27.33 | [1, 1, 0] |
| rl_surrogate | 0 | `B1378/S028` | 13.15 | 1 | 9 | no | 29.78 | [1, 1, 0] |
| rl_surrogate | 1 | `B2/S348` | 7.50 | 1 | 4 | no | 0.00 | [0, 1, 0] |

## Interpretation

- Best held-out method: `novelty` (27.33, best search score 27.33).
- Methods that found at least one sustained causal lineage: evolution, novelty, random_walk, rl.
- Non-replicating controls (Game of Life 12-cell seed, glider, oscillator, dead rule, soup) all scored depth 0, while HighLife and the discovered rules reached depth >= 2.
- Post-hoc surrogate ranking: Spearman 0.38, ROC-AUC 0.7548 on held-out unique rules; sparse positive labels make this diagnostic noisy.
- Sustained lineages with measurable inherited variation (open-ended flag): 0/10 runs. The discovered rules are mostly exact replicators, so causal self-reproduction is demonstrated but open-ended evolution is not yet demonstrated.
- Scores are a causal-lineage proxy, not a formal measure of open-endedness; larger grids, longer horizons, and multi-state rules remain future work.

## Files

- `benchmark.json`: full histories, rules, held-out evaluations, diagnostics.
- `discovery_curves.png`, `heldout_scores.png`, `surrogate_rank.png`.
- `controls.json`: control results.
