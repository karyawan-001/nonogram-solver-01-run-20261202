# Nonogram Solver — BP-guided exact search

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/karyawan-001/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/karyawan-001/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Entry for the make.fun bounty — referral: https://make.fun/r/7n7dapse

An exact nonogram solver in a single `main.ts` (Node 22, no dependencies). It
reads every `puzzle.txt` under the input dir and writes one `solution.txt`
per instance (`#` filled, `.` empty). Practice set: **10/10 solved, score
1,000,000, ~21 s** for the whole set (60 s wall), deterministic
(byte-identical across repeated runs).

## How it works

1. **Exact line solving** — forward/backward DP over block placements gives
   every cell that is forced in its row or column; iterated to a fixed
   point through a propagation queue.
2. **Probing** — try both values for cells of the most constrained line;
   a value that contradicts forces the other.
3. **Loopy belief propagation** — each row/column factor sends exact
   weighted-placement messages (the same DP, with the crossing factor's
   message as weights); combined beliefs order the search. Messages are
   warm-started from the parent node, one damped round per node.
4. **Depth-first search** — branch on the most certain unknown cell
   (decimation order), likely value first; in the endgame (≤ 120 unknown
   cells) branch over whole-line placements of the line with the fewest
   placements instead. All budgets are work counts (nodes, rounds), never
   the wall clock, so two executions write identical bytes.

## Run it

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Files

- `main.ts` — the whole solver (entrypoint, run as `node /bot/main.ts`).
- `LICENSE` — MIT, copied verbatim from the kit's starter.
