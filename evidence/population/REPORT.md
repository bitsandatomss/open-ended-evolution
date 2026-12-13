# Autonomous population experiments

**Identical founders generated variants that passed on their state in a shared world.
This effect was short-lived.** Across five validation layouts of rule
`61bebc6f31303f83`, all 52 qualifying parent events ended by step 18.
The last observed isolated block in any layout appeared at step 23.
Thousands of cell transitions continued after that point.

[Inspect 19 events from layout 104](search/61bebc6f31303f83_104.html)
or open the [machine-readable screening results](search/screen.json).
The HTML runs locally without a server. Select an event to mark its parent,
then jump to its offspring. The four panels compare the same sites and time.

## Design

Six spatially separated 2x2 blocks of state 1 start each periodic square grid.
Only their positions vary with the seed. Each step applies the same deterministic
Moore rule everywhere. No state edits, isolation, reseeding, replacement,
external fitness or changes of rule occur in the main world. Replays operate
on copies after the trajectory is complete. A SHA-256 digest covers the entire
trajectory, including the initial state.

The observer counts only solid 2x2 blocks with a blank one-cell border, including
across periodic seams. Types encode all four cell states modulo rotations and
reflections. This gives at most six nonempty types for a three-state rule.
An absence means no detectable blocks of that kind. Other structures may persist.

- **Branch.** At the first qualifying frame within the window, at least two
  distinct block sites must depend on the focal parent. At least one must
  have the parent's type. Each exact type at its site must disappear or change
  on parent removal and remain on removal of the most distant other live block.
  The latter can still interact in a small world. Only displaced sites at least
  two cells away and unoccupied by a block at the starting time become child
  nodes. A resident can support a branch but cannot extend its own ancestry.
- **Ancestry.** Edges connect actual times and positions. Depth is the longest
  chain from a founder. Joint causes can support more than one incoming edge.
  A branch is a parent event, not a count of uniquely assigned births.
  The observer checks newly visible blocks and reached children. It can miss
  delayed reproduction, intermediate phases and other morphologies.
- **Variant transmission.** A founder-connected non-founder type must produce
  a displaced copy of its own type. Reverting only the parent to state 1
  must remove that exact type at the offspring site. Consecutive qualifying
  edges give faithful depth. The replay tool independently checks the full
  trajectory hash and all four conditions for each marked site.
- **Neighbor effects.** For qualifying branches with another nearby type,
  compare displaced focal copies with and without the nearest eligible
  different-type neighbor. Removing the focal block in each background
  checks dependence. A larger count after neighbor removal is suppression.
  A smaller count is facilitation. These interactions can arise from simple
  interference, including in an additive automaton.
- **Paired output.** For newly observed variants with a full window, compare
  exact displaced own-type copies at the fixed lag with those of a state-1
  replacement at the same site. Both must depend on that site relative to
  removing it. This includes zero-output observations and unrooted sites.
  Counts are dependent and can include shared causes. This is a local measure
  of reproductive differences. It does not establish selection.

## Search and transfer

The starting rule sums neighboring states modulo three. The search tests
both alternative outputs for each of eight transitions with a blank center,
one to eight state-1 neighbors and no state-2 neighbors. Each of 16 trials
uses six founders, seed 0, a 36x36 grid, 54 steps and a nine-step window.
Rank uses faithful depth, then number of variant transmission events, then
founder-connected depth. Eight trials tied for first. Enumeration order broke
the tie. The selected rule changes the output for five state-1 neighbors
from 2 to 0. This is a narrow local search around a hand-designed control.

Validation freezes the rule and uses new 48x48 layouts for 120 steps.
The first differing step compares the full grid against the additive rule
with identical founders. All validation runs completed without replay truncation.

| Layout | First differing step | Founder depth | Faithful depth | Transmissions | Last transmission | Last block | Paired output difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| [101](search/61bebc6f31303f83_101.json) | 5 | 5 | 2 | 5 | 18 | 23 | -4 |
| [102](search/61bebc6f31303f83_102.json) | 12 | 4 | 1 | 12 | 15 | 18 | +36 |
| [103](search/61bebc6f31303f83_103.json) | 6 | 5 | 2 | 11 | 18 | 18 | +6 |
| [104](search/61bebc6f31303f83_104.json) | 13 | 5 | 2 | 19 | 18 | 18 | +26 |
| [105](search/61bebc6f31303f83_105.json) | 6 | 5 | 1 | 5 | 15 | 18 | -13 |

Of 209 neighbor comparisons, 18 showed suppression, 136 facilitation and
55 no change. The 291 paired observations gave 128 variant copies versus 77
ancestral copies. Two layouts favored the ancestral state. Favorable early
output did not translate into sustained persistence.

### Matched additive baseline

The [unchanged additive control](comparison/43084291bab8f771_summary.json)
on the same five layouts gave 71 qualifying transmission events versus 52
for the selected rule. It matched or exceeded the selected rule's faithful
depth in every layout and reached greater founder depth in all five. Neither
set of comparisons hit its replay cap. The search found no improvement over
the additive baseline on these measures.

## Earlier winners

On layouts 0 through 2 at 48x48, 96 steps and a nine-step window,
the [binary winner](4fe93e1be33ab315_summary.json) reached depth 4 to 5
with one detectable type. The [previous ternary winner](acc7e3c836ab4c46_summary.json)
reached depth 1 to 2 with no qualifying variant transmission.
[Extending it to 512 steps and a 15-step window](extended/acc7e3c836ab4c46_summary.json)
produced five or six observed types per run, still with zero qualifying
transmissions. The [additive control](43084291bab8f771_summary.json) alone
reached faithful depth five on one layout, showing why this endpoint cannot
by itself establish adaptation.

## Reproduction

Run from the repository root. Use separate output directories for different
settings. Files are keyed by rule digest and seed. The replay limit counts
counterfactual rollouts per world. A truncated world retains its main
trajectory and incomplete evidence, and cannot win the screen.

```powershell
python -m oee population-search --repeats 5 --output runs/screen
python -m oee population --rule runs/screen/screen.json --seed 101 --repeats 5 --steps 120 --window 9 --output runs/check
python -m oee.replay runs/check/61bebc6f31303f83_104.json runs/inspect.html
python -m oee population --rule additive --seed 101 --repeats 5 --steps 120 --window 9 --replay-limit 5000 --output runs/comparison
python -m oee population --rule evidence/ternary/map_2.json --steps 512 --window 15 --repeats 3 --output runs/extended
```
