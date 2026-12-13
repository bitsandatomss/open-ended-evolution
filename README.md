# Open-ended evolution lab

This Python project searches cellular automaton rules, tests whether an isolated
structure makes exact copies, and measures which imposed changes persist. It
also records what happens when structures share a grid.

## Resource-limited worlds

[Read the ecological comparison](evidence/ecology/REPORT.md),
[inspect the resource field](evidence/ecology/61bebc6f31303f83/combined_201.html)
or [follow the engineered control](evidence/ecology/patch-control/recovery2_301.html).
Renewal increased late block sightings, but no founder-linked variant transmission
survived into the second half of the 27 matched runs. The engineered control
sustained one chain for 119 transmissions in a ten-step cycle.

```powershell
python -m oee ecology --rule evidence/population/search/screen.json --output runs/ecology
python -m oee patch-control --output runs/ecology
```

## Autonomous populations

[Open the interactive replay](evidence/population/search/61bebc6f31303f83_104.html)
or read the [population report](evidence/population/REPORT.md).
Six identical founders evolve on a shared torus. The main world receives no
external interventions. Counterfactual replays test causal branches, state
transmission and neighbor effects. In five held-out worlds the selected
rule transmitted new block types, but all transmissions ended by step 18.

```powershell
python -m oee population --rule evidence/population/search/screen.json --seed 104 --steps 120 --window 9 --output runs/world
python -m oee.replay runs/world/61bebc6f31303f83_104.json runs/inspect.html
python -m oee population-search --repeats 5 --output runs/screen
```

## Isolated reproduction

**See the [experiment report](evidence/REPORT.md).** In 720 exact rule
evaluations, one three-state winner copied a recolored block through three
isolated generations. All 18 winners failed to copy a held-out 3x3 block.
The experiments do not establish open-ended evolution.

## Run from the project root

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

python -m oee audit --rule highlife --pattern highlife --output runs/highlife.json
python -m oee audit --rule additive --pattern block --output runs/additive.json
python -m oee audit --rule results/open_candidate.hex --horizon 24 --output runs/previous.json

python -m oee discover --states 3 --method map --budget 40 --seed 2 --output runs/search.json
python -m oee audit --rule runs/search.json --pattern block --generations 5 --output runs/replay.json
python -m oee census --rule runs/search.json --steps 60 --gap 4 --output runs/census.json
```

Use a fresh output path for each experiment. The JSON files contain the full
rule in hex. Audit and census accept a raw hex file, a candidate with
`rule_hex`, or a saved search with `best_rule_bytes`. Select the pattern
explicitly for replay. The default is a 2x2 block.

## Exact-copy protocol

The commands above support two or three states on a square Moore grid.
The grid has fixed blank boundaries. Padding exceeds the maximum possible
distance a signal can travel during each observation period.

1. Start with one connected, tightly cropped parent. Check every frame up to
   the horizon. Require at least two distinct eight-connected components that
   exactly reproduce the parent, including all cell states, up to translation,
   rotation or reflection. This allows a surviving parent to count as one
   component. A lone moving copy fails.
2. Replay the event on a double-width grid with two live parents far enough apart
   that they cannot interact. Compare the complete focal half with the isolated
   outcome. Removing the remote parent must preserve the outcome. Removing the
   focal parent must leave the focal half blank. Both removals change the same
   number of occupied cells. This controls for spatial dependence. Quiescence
   and separation make it a weak test of mechanism.
3. Isolate the most displaced copy and repeat. Ties use raster order.
   For deterministic symmetric rules these repetitions test replayability.
   They are dependent observations, not independent trials.
4. For complete lineages, test each distinct connected one-cell deletion
   (binary) or occupied-cell recoloring (ternary), collapsing D4 equivalents.
   Both lineages must copy their own type for the requested depth. Reject
   pairs if the other type also appears at a scored birth frame. The two types
   can reproduce at different times. A null retention rate means no edits were
   tested. The experiment measures transmission of an imposed difference.
5. Use `census` to run each type alone and both together without isolation.
   Counts describe exact components at each step. They do not identify parents,
   selection, or extinction of a lineage. A pattern may disappear and return.

The exact test can miss phase-shifted, imperfect or context-dependent
reproducers. A productive expanding pattern can also generate incidental
small copies. Inspect the population counts and free-running census.

## Search design

`discover` searches count tables with a fixed blank state and excludes
impossible neighbor counts. Select `--method uniform`, `map`, or `guided`.
The uniform baseline samples an activation probability uniformly from
0.12 to 0.60 per rule and independent reachable entries conditional on it.
It is a random-rule baseline with a density prior. MAP-Elites samples a
populated bin uniformly, mutates one to four entries, and restarts randomly
with probability 0.3. Bins use depth, first event or stopping time, and
the bit length of the final active population at that time.

The guided method fits 32 extremely randomized regression trees after 12
observations and every four thereafter. It ranks up to 32 proposals by
predicted score plus one ensemble standard deviation. Every fifth index
bypasses ranking. Disagreement is a heuristic, not calibrated uncertainty.
Only exact evaluations enter the archive. Score is ten times confirmed depth
plus five times retention rate, with zero bonus for untested edits. First
arrival breaks ties. Histories include pre-evaluation predictions, exact
scores, digests and cumulative cell updates. The selected rule gets a separate
validation budget, twice the horizon and one extra generation. The held-out
pattern and its edits must be disjoint from training.

## Earlier exploratory workflow

`controls`, `search`, `benchmark` and `demo` retain the earlier phase-matching
screen, policy-gradient methods and alternative geometries. Its blank-site
sham replays do not remove live controls. Its shape and boundary handling are
approximate. Its scores are not comparable with the exact-copy protocol.
New screen reports use `variation_screen` in place of `open_ended`.
The historical results directories use the previous names and thresholds.
The previous three-state candidate and all earlier experiment files are preserved.

```powershell
python -m oee controls --save runs/controls.json
python -m oee benchmark --budget 40 --repeats 2 --output runs/legacy
python -m oee search --method novelty --n-states 3 --budget 40 --save runs/legacy.json
```

## Research basis

- [Sayama's evoloop study](https://pubmed.ncbi.nlm.nih.gov/10829086/) motivates
  examining interactions and naturally arising variation separately from
  isolated copying.
- [Dolson et al., MODES](https://pubmed.ncbi.nlm.nih.gov/30933626/) distinguishes
  change, novelty, complexity and ecological potential. This project does
  not implement the full toolbox or infer open-endedness from a threshold.
- [Gaier, Asteroth and Mouret on surrogate-assisted illumination](https://arxiv.org/abs/1806.05865)
  motivates using a learned model to allocate evaluations across a diverse
  archive. The tree ensemble here is a project-specific implementation.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
