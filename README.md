# Nonogram Solver

A Nonogram (picture logic puzzle) solver built for the make.fun
"Build the best nonogram solver, 2 December 2026" bounty.

## How it works

The loose 60–70 puzzles have many solutions (their planted grids are random noise),
so exact line solving barely moves on them. The solver therefore combines exact and
probabilistic methods:

- **Constraint propagation:** for each row and column, an exact dynamic-programming
  line solver computes which cells are the same in every placement consistent with
  the clue and the cells already known, and fixes those cells. This repeats to a
  fixed point.
- **Quick backtracking search:** when propagation stalls, the solver branches over
  the whole placements of the most constrained row or column (fewest feasible
  placements), with a small node budget. This finishes the small, dense puzzles.
- **Belief propagation:** sum-product message passing over each line's clue
  (forward–backward DP, messages clamped to ±30, damped, 100 iterations) gives a
  per-cell log-odds marginal. The MAP grid is already close to a solution.
- **Coordinate descent:** each row and column is re-solved in turn to the placement
  minimizing the total min-flip cost — an exact coordinate step, since a re-solved
  line changes each perpendicular line in at most one cell.
- **Decimation:** the cells whose BP belief is at least T in magnitude are fixed
  to the MAP value, and the rest is exact-solved (propagation + probing + bounded
  search). The threshold starts at T=30; a contradiction goes higher (a confident
  cell was wrong), a failed search goes lower (more cells fixed). A second BP
  configuration runs only if the first one's ladder fails.

The solver is deterministic (fixed iteration/node budgets, seeded PRNG), uses only
the Node.js standard library, and does not access the network or the wall clock.
On the practice set it scores 10/10 (1,000,000) in about 22 seconds.

## Input / output

- Reads `MAKEFUN_INPUT_DIR` (default `/input`): one directory per puzzle, each with
  a `puzzle.txt` (first line `width height`, then the row clues, then the column
  clues; a clue line of `0` means an empty clue).
- Writes `MAKEFUN_OUTPUT_DIR` (default `/output`): `<id>/solution.txt` with one
  line per row, `#` for a filled cell and `.` for an empty cell.

## Run locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
