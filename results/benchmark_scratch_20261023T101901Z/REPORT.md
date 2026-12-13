# Causal self-replication benchmark

Generated: 2026-10-23T10:20:32.832629+00:00

## Protocol

- Track: `scratch`, 24x24 square torus, seed family `auto`.
- Exact evaluation budget: 40 rule evaluations per run; 2 independent runs per method.
- Held-out validation: shape 32, shifted seeds (101, 202), same causal protocol.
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
| evolution | 15.00 +/- 0.17 | 2 | 2/2 | 0/2 | [4] | 15.0 | 15.00 +/- 0.17 | 1.00 | 40.0 | 4.96 |
| hill | 0.00 +/- 0.00 | 0 | 0/2 | 0/2 | [0] | - | 0.00 +/- 0.00 | 0.00 | 40.0 | 2.03 |
| novelty | 27.33 +/- 0.00 | 2 | 2/2 | 0/2 | [4] | 11.5 | 27.33 +/- 0.00 | 1.00 | 40.0 | 8.13 |
| random_walk | 20.64 +/- 6.03 | 2 | 2/2 | 0/2 | [4] | 24.5 | 20.75 +/- 6.14 | 1.00 | 40.0 | 3.05 |
| rl | 21.25 +/- 6.08 | 2 | 2/2 | 0/2 | [9] | 12.5 | 27.11 +/- 0.22 | 1.00 | 40.0 | 3.17 |
| rl_adversarial | 17.42 +/- 9.92 | 2 | 1/2 | 0/2 | [4] | 14.0 | 13.67 +/- 13.67 | 0.50 | 40.0 | 6.17 |
| rl_surrogate | 11.33 +/- 3.83 | 2 | 1/2 | 0/2 | [4, 9] | 14.0 | 13.50 +/- 13.50 | 0.50 | 40.0 | 4.25 |
| uniform | 7.50 +/- 0.00 | 1 | 0/2 | 0/2 | [4, 12] | - | 3.75 +/- 3.75 | 0.00 | 40.0 | 1.19 |

## Post-hoc surrogate ranking

- Unique evaluated rules: 530 (positive rate 0.15).
- Held-out Spearman(score): 0.500; ROC-AUC(sustained): 0.9092.
- This is a post-hoc diagnostic on pooled search data, not a within-budget result.

## Per-run best rules

| method | run | rule | score | depth | parent | open-ended | held-out | per-seed depths |
|---|---|---|---|---|---|---|---|---|
| evolution | 0 | `B123/S037` | 15.17 | 2 | 4 | no | 15.17 | [0, 2, 0] |
| evolution | 1 | `B27/S02578` | 14.83 | 2 | 4 | no | 14.83 | [0, 2, 0] |
| hill | 0 | `B134/S7` | 0.00 | 0 | 0 | no | 0.00 | [0, 0, 0] |
| hill | 1 | `B2/S78` | 0.00 | 0 | 0 | no | 0.00 | [0, 0, 0] |
| novelty | 0 | `B1/S0347` | 27.33 | 2 | 4 | no | 27.33 | [0, 2, 2] |
| novelty | 1 | `B2/S13578` | 27.33 | 2 | 4 | no | 27.33 | [0, 2, 2] |
| random_walk | 0 | `B124578/S0134` | 26.67 | 2 | 4 | no | 26.89 | [2, 2, 0] |
| random_walk | 1 | `B23468/S0123678` | 14.61 | 2 | 4 | no | 14.61 | [0, 2, 0] |
| rl | 0 | `B13/S078` | 15.17 | 2 | 9 | no | 26.89 | [2, 0, 0] |
| rl | 1 | `B12/S3467` | 27.33 | 2 | 9 | no | 27.33 | [2, 2, 0] |
| rl_adversarial | 0 | `B1678/S03478` | 27.33 | 2 | 4 | no | 27.33 | [0, 2, 2] |
| rl_adversarial | 1 | `B2/S348` | 7.50 | 1 | 4 | no | 0.00 | [0, 1, 0] |
| rl_surrogate | 0 | `B1378/S078` | 15.17 | 2 | 9 | no | 27.00 | [2, 0, 0] |
| rl_surrogate | 1 | `B2/S348` | 7.50 | 1 | 4 | no | 0.00 | [0, 1, 0] |
| uniform | 0 | `B2/S348` | 7.50 | 1 | 4 | no | 0.00 | [0, 1, 0] |
| uniform | 1 | `B3/S13678` | 7.50 | 1 | 12 | no | 7.50 | [0, 0, 1] |

## Interpretation

- Best held-out method: `novelty` (27.33, best search score 27.33).
- Methods that found at least one sustained causal lineage: evolution, novelty, random_walk, rl, rl_adversarial, rl_surrogate.
- Non-replicating controls (Game of Life 12-cell seed, glider, oscillator, dead rule, soup) all scored depth 0, while HighLife and the discovered rules reached depth >= 2.
- Post-hoc surrogate ranking: Spearman 0.50, ROC-AUC 0.9092 on held-out unique rules; sparse positive labels make this diagnostic noisy.
- Sustained lineages with measurable inherited variation (open-ended flag): 0/16 runs. The discovered rules are mostly exact replicators, so causal self-reproduction is demonstrated but open-ended evolution is not yet demonstrated.
- Scores are a causal-lineage proxy, not a formal measure of open-endedness; larger grids, longer horizons, and multi-state rules remain future work.

## Files

- `benchmark.json`: full histories, rules, held-out evaluations, diagnostics.
- `discovery_curves.png`, `heldout_scores.png`, `surrogate_rank.png`.
- `controls.json`: control results.
