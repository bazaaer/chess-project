# Capri development status

Work on `alec/search-optimization` in the separate search worktree, based
on `3025811`. The original search and experiment runner baseline is `97eafba`.
Keep the training checkout and running experiments separate.

| Stage | Status and implementation commit |
| --- | --- |
| 0–3 | Automation, collision-checked TT, PV and draw instrumentation, and bounded quiescence. `ce68b7d`, `66a20a4`, `56d01b1`, `875d1f7` |
| 4 | Native scalar and AVX2 accumulator with exact pop restoration. `cd1a8db` |
| 5 | Warm start, atomic best/latest and resumable scheduler state. `451200b` |
| 6–7 | Discovery, tournament and ablation automation, recoverable games, Stockfish annotations and a leakage-checked Parquet overlay. `2c8994d`, `dbc4285` |
| 8 | Integrated CPU and Stockfish workflows, example plans and documentation. See branch tip. |

Verification uses `make integration` (39 passed, two CUDA checks skipped). The existing small Lichess checkpoint
completed the local fixed-depth, fixed-time and fixed-node tournament.
The learning smoke run saved 4 games, 30 labeled placements and 29 novel
teacher positions. Its candidate did not meet the minimum completed games.

An expanded pilot used 12 openings and 216 games at depth 2, 25 ms and
1,500 nodes. The combined search won 8 of 72 head-to-head games, lost 2,
and reached the ply cap in 62. Keep the existing defaults until a deeper
tournament on the full reference checkpoint. Local report:
`data/search-smoke/strength/results/report.json`.

The cloud AMD EPYC pilot measured about 10 µs for native incremental
push/evaluate/pop versus about 41 µs for the Python incremental cycle.
Keep native and search options selectable while assessing strength.
The GPU VM, full checkpoint set and full dataset were unavailable here.
GPU scheduling, target hardware performance and stronger tournament
estimates remain to be verified. Threaded FP32 and CUDA resume cannot
promise bitwise identity.

Resume with `git log -8 --oneline`, `make verify` and `make integration`.
On the training VM, point the example plans at the existing artifacts
and run the checkpoint-only `overnight-comparison.toml` before selecting
an evaluator or initiating a new training run. See RUN.md section 10.
