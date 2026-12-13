# Exact-copy experiments

**One three-state winner transmitted the imposed edit in isolation. No
winner copied the held-out pattern.** The guided search showed no advantage
on the retention endpoint in this pilot.

## Search and transfer

Each row pools seeds 0, 1 and 2. Each run evaluated 40 unique rules on the
2x2 block for up to 16 steps per generation and three generations. Counts
refer to the selected winner in each run. Cell updates are totals for the
three searches, excluding validation, rounded to millions.

| States | Method | Full depth | Retained edit | Held-out full depth | Million updates |
|---|---|---:|---:|---:|---:|
| 2 | Random density | 3/3 | 3/3 | 0/3 | 18.37 |
| 2 | MAP-Elites | 3/3 | 3/3 | 0/3 | 23.54 |
| 2 | Guided | 3/3 | 3/3 | 0/3 | 41.85 |
| 3 | Random density | 3/3 | 0/3 | 0/3 | 7.13 |
| 3 | MAP-Elites | 3/3 | 1/3 | 0/3 | 9.20 |
| 3 | Guided | 3/3 | 0/3 | 0/3 | 21.65 |

The held-out seed was a 3x3 block with 32 steps and four generations.
All winners failed at the first generation. The held-out shape tests
generalization to a different structure. Failing this test does not invalidate
a seed-specific replicator. A binary deletion and a ternary recoloring are
different challenges. The 2x2 block has just one distinct edit of each kind.
Three repeats, some shared proposals, tied scores and different simulation
costs preclude a reliable method ranking. The 720 evaluations include rules
that may recur across runs.

## What the three-state winner did

[MAP-Elites, seed 2](ternary/map_2.json) found rule `acc7e3c836ab4c46`
at evaluation 39. A solid block produced four exact blocks at step 5 among
20 active cells. Recoloring one corner produced two exact recolored blocks
at step 15 among 471 active cells. Both repeated after isolation. The large
amount of other activity makes incidental matches a concern.

In the uninterrupted [four-cell gap experiment](census_gap4.json), at step 5
the original alone produced four blocks and the mixed grid contained two.
At step 15 the edited seed alone produced two edited blocks and the mixed
grid contained one. The edited seed alone also produced two original blocks
at step 30, outside the isolation test's scoring window. At step 60 neither
type was visible in any arm, despite thousands of active cells. The
[two-cell](census_gap2.json) and [eight-cell](census_gap8.json) gaps gave
the same final absence. These are component observations. An intermittent
return of a shape cannot establish ancestry.

## Checks against known rules

- [HighLife](highlife.json) copied its 12-cell parent at step 12 for three
  generations. None of four distinct connected deletions passed.
- The [three-state additive control](additive.json) sums neighbor states
  modulo three. It retained the single recoloring. This deliberately
  constructed positive control was excluded from search initialization.
- The historical candidate `b4f90e9f7f67d414` had depth zero within 24
  steps on the [2x2 block](candidate_block.json), [3x3 block](candidate_large.json)
  and [disk](candidate_disk.json). Its historical phase match allowed a
  four-cell parent to produce a two-cell component. The exact test requires
  the whole seed to be reproduced.

## Reproduce from the project root

```powershell
foreach ($states in 2,3) {
  foreach ($seed in 0,1,2) {
    foreach ($method in "uniform","map","guided") {
      python -m oee discover --states $states --method $method --budget 40 --seed $seed --output "runs/$states/${method}_$seed.json"
    }
  }
}
foreach ($gap in 2,4,8) {
  python -m oee census --rule runs/3/map_2.json --gap $gap --steps 60 --output "runs/census_gap$gap.json"
}
foreach ($pattern in "block","large","disk") {
  python -m oee audit --rule results/open_candidate.hex --pattern $pattern --horizon 24 --output "runs/candidate_$pattern.json"
}
```

See the [protocol and controls](../README.md) for scoring and replay details.
