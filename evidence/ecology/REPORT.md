# Can local resource limits sustain lineages?

**No founder-linked transmission occurred after step 54 in the 27 matched worlds.**
For the previously selected rule, resource renewal brought recognizable blocks
back into the second half of all three runs. Their ancestry could not be traced
to the founders under the existing test. Continuing activity alone overstates
how long these lineages persisted.

[Explore the constrained world](61bebc6f31303f83/combined_201.html) or
[inspect the engineered control](patch-control/recovery2_301.html).
Use Show resources to see where consumption left depleted sites.
The small panels compare observed offspring with intervention replays.

## Matched experiment

Each rule ran on the same three founder layouts (201 through 203), in three
conditions, for 240 steps on a periodic 48 by 48 grid. Six identical isolated
blocks start each world. After a short exploratory pilot on seed 0, I chose a
six-tick reserve to allow early reproduction before restricting growth. The
comparison is exploratory. No run reached its replay limit.

Each table entry sums three layouts. Late visibility counts frames with one
or more isolated blocks in steps 121 through 240, out of 360 possible.
Transmission counts use the [existing intervention test](../population/REPORT.md)
with a nine-step window. Each counted parent must connect to a founder and
produce its own non-founder type at a displaced site that fails the reversion
test. Several events may share causes.

| Rule and raw summaries | Condition | Late visibility | Transmissions | Latest transmission |
|---|---|---:|---:|---:|
| [Previous population winner](61bebc6f31303f83/summary.json) | Unlimited | 0 | 26 | 15 |
| Same | Renewal | 103 | 29 | 15 |
| Same | Renewal and crowd limit | 113 | 15 | 15 |
| [Additive](43084291bab8f771/summary.json) | Unlimited | 66 | 62 | 54 |
| Same | Renewal | 114 | 38 | 18 |
| Same | Renewal and crowd limit | 109 | 15 | 15 |
| [Previous isolation winner](acc7e3c836ab4c46/summary.json) | Unlimited | 36 | 0 | None |
| Same | Renewal | 61 | 0 | None |
| Same | Renewal and crowd limit | 55 | 0 | None |

The crowd limit reduced early transmissions for both productive rules.
All nine unlimited runs together recorded 102 late frames with blocks,
compared with 278 under renewal and 277 with both constraints. There were
zero late transmissions in every condition. The detector can miss new
lineages, alternative shapes and delayed births, so these results apply
only to the specified block test.

## Resource accounting and competition

The unlimited condition uses the original transition table. In the renewal
condition every site starts with 18 resource units. The rule proposes a cell
state, then the site admits a nonzero proposal only if it can spend three
units. Vacant sites recover one unit, capped at 18. Rejected proposals leave
the site vacant. In the combined condition a proposal also fails if more than
six of the eight neighbors were occupied. This is local exclusion pressure.
There is no shared global pool, imposed fitness score, or external reseeding.

The observer records total stock, spending, renewal, insufficient stock and
crowding each tick. Hunger takes precedence to avoid double counting.
Each intervention copies the original stock at that instant, edits only the
cells, and evolves its own resource history thereafter. Saved runs include
separate cell and stock hashes. Exact cycle detection compares both full
arrays. No exact cycle occurred within the 27 standard observations.

## Engineered positive control

[Six additional experiments](patch-control/summary.json) check that the
observer can follow a long chain and distinguish it from continued novelty.
This deliberately designed model replaces the original transition table.
A 30 by 30 torus contains 100 patches of size 3 by 3, with one 2 by 2
marker per occupied patch. Twelve founders pay their first occupancy cost
on arrival. Viable markers send a copy east. Residents have priority.
Contact with a state-1 northern neighbor changes a state-1 offspring to
state 2 when the western patch is empty. The direction, copying and contact
rule are built in. The observer uses one-step windows and a three-cell
propagation distance. These results do not enter the rule comparison.

Each patch can fund two occupancy ticks. The fast condition replenishes
one tick of occupancy in two vacant steps. The slow condition takes six.
Each row uses the same starting positions in both conditions.

| Seed | Fast founder depth | Fast consecutive variant depth | Fast cycle start | Slow founder depth | Slow final active cells |
|---|---:|---:|---:|---:|---:|
| 301 | 120 | 119 | 8 | 10 | 0 |
| 302 | 120 | 3 | 8 | 10 | 0 |
| 303 | 120 | 0 | 7 | 10 | 0 |

All three fast worlds entered a ten-step cycle including the resource field.
In layout 301 the observer verified transmissions through step 120, but
those events recur within the same cycle. All three slow worlds reached an
empty, fully replenished fixed point at step 22. Resource renewal mattered
for persistence in this control. There is no evidence here for sustained
adaptive diversification or open-ended evolution.

## Reproduce

Use a fresh output directory when changing settings. The CLI stores each
rule under its digest and names files by condition and seed.

```powershell
python -m oee ecology --rule evidence/population/search/screen.json --output runs/ecology
python -m oee ecology --rule additive --output runs/ecology
python -m oee ecology --rule evidence/ternary/map_2.json --output runs/ecology
python -m oee patch-control --output runs/ecology
python -m oee.replay runs/ecology/patch-control/recovery2_301.json runs/control.html
python -m unittest discover -s tests -v
```

The ecology command accepts --reserve, --recovery, --capacity, --steps,
--side, --seed, --repeats, --window, --founders and --replay-limit.
The summaries include cell updates for the main run and interventions.
Cell updates do not include the cost of computing resource and observer fields.
