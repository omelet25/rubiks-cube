# Rubik's Cube solver (two-phase)

An original, dependency-free TypeScript implementation of Herbert
Kociemba's two-phase algorithm, written for make.fun's "Build the best
Rubik's Cube solver, 29 November 2026" bounty.

`main.ts` reads each instance's `cube.txt` (a 54-letter facelet string)
from `MAKEFUN_INPUT_DIR` and writes `solution.txt` (moves in the
half-turn metric) under `MAKEFUN_OUTPUT_DIR`.

How it works:

- Phase 1 searches (IDA*) over twist / flip / slice coordinates into the
  subgroup G1 = <U, D, R2, L2, F2, B2>; phase 2 finishes inside G1 over
  corner / UD-edge / slice permutation coordinates.
- The first solution found is only a starting point: the search keeps
  targeting one move less until a fixed node budget is spent, and every
  cube is attacked from all 48 viewpoints (24 whole-cube rotations x the
  inverse cube), keeping the shortest solution.
- All move and pruning tables are generated deterministically at
  start-up; the budget is counted in search nodes, never in wall-clock
  time, so runs are byte-for-byte reproducible.

Run it with Node 22 or later:

```
MAKEFUN_INPUT_DIR=<dir with i001..i010/cube.txt> \
MAKEFUN_OUTPUT_DIR=<output dir> \
node main.ts
```

MIT licensed; see `LICENSE`.
