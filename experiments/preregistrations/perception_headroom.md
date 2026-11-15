# Perception headroom: is there a world in which perception is a lever? (pre-registered, written before any run)

Status: diagnostic gate, written at commit 61e0498 before any run. Nothing is run before this file is committed.

## Why
Four closed lines (AST, HOT-2, PP-1, RPT-1) ended with the cheapest reference matching the theory-shaped mechanism. One
candidate reason is that perception is a weak lever in this simulator (3x3 view, resources found by walking and from memory).
Re-running the lines in a "harder" world is only informative if I first show, with a rule fixed now, that perception noise
actually costs the agent something. Without that I would be tuning the world until a theory wins.

## Design
Agent: needs-only workspace (capacity 3, habit/goal specialists off, NEED_THRESHOLD 0.3, memory 10 slots salience/nearest),
frontier exploration, scenario `sites`, 1000 steps, 20 seeds 9100-9119 (unused elsewhere), metric total critical steps,
95% normal CI over seeds, seeds unpaired. Only `config.constants:PERCEPTION_ACCURACY` varies: 1.00 (perfect), 0.95 (default),
0.70, 0.40. No radar, no gate, no new code.
Known limit, stated now: at action time the agent reads the true cell, so noise only damages discovery and memory.
If the gap is small this may be because of that read, not because perception is unimportant; I will say so and not edit the read.

## Decision rule (fixed now, whichever theory it would favour)
- Gap G = critical steps at 0.40 minus at 1.00.
- G >= 150 with the CI excluding 0: perception is a lever at 0.40. The next step is a separate pre-registration that re-runs
  one closed line at accuracy 0.40 with the same headroom check for that line's own oracle.
- 60 <= G < 150: weak lever; I report it and do not build a new world on it.
- G < 60 or CI includes 0: perception is not a lever in this agent; the four closed lines stay closed, and the honest next
  change would be removing the true-cell read, which is a different (larger) experiment.
- 0.95 vs 1.00 is reported as the cost of the current default noise.

## Hypotheses (probabilities committed now)
H1 (G >= 150): 25%. H2 (60 <= G < 150): 30%. H3 (G < 60): 45%.
H4 (critical steps rise monotonically 1.00 -> 0.40 in the point estimates): 80%.
H5 (0.95 vs 1.00 differs by under 40 steps): 85%.

## Limits
One agent type, one world, 20 seeds, no multiple-comparison correction. A passed gate says perception noise costs steps; it
does not say any theory-shaped mechanism would recover them.

## Result (`experiments/results/perception_headroom/`, commit 2e69475, dirty=false, seeds 9100-9119)
| PERCEPTION_ACCURACY | critical steps (mean ± 95% CI) | difference from 1.00 |
|---|---|---|
| 1.00 | 929 ± 47 | - |
| 0.95 (default) | 949 ± 37 | +20 ± 60 |
| 0.70 | 956 ± 51 | +27 ± 69 |
| 0.40 | 974 ± 39 | +46 ± 61 |
- G = +46 ± 61: below 60 and the CI includes 0, so by the rule fixed above this is H3. Perception noise is not a lever in this
  agent, even when 60% of cells are misperceived. The four closed lines stay closed.
- H3 (45%) held; H4 held in the point estimates (929 < 949 < 956 < 974); H5 held (+20). H1 (25%) and H2 (30%) did not.
- Reading, not tested: with the true-cell read at action time, noise only slows discovery, and walking onto a cell shows it anyway.
  The rule says the honest next change is removing that read, a larger experiment that changes the agent's action semantics.
  I did not do it and I am not recommending it automatically: it would change the baseline for everything.
