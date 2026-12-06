# Capri development status

Development is on `alec/teacher-feedback`, based on search commit `c6059ec`.
The branch's standard-position suite started at `a9745de`. The feedback plan,
mixture controls, candidate recovery and CUDA test path correction are in
`0fab4c2`. Preserve the reference model and the separate training checkout.

- Entry point: `configs/experiments/feedback-stockfish-512.toml`.
  It requests 100 paired Capri–Stockfish games, full-strength annotations,
  an overlay mixing new labels with 100,000 original rows and warm-start
  fine-tuning from `overnight-512-128-64.pt`.
- Verification: 43 tests passed and two CUDA tests skipped locally. A CPU
  smoke run with synthetic 512/128/64 weights and real Stockfish replayed
  four legal PGNs. It produced 14 labels, mixed 13 novel labels with 64
  original rows and verified that the source checkpoint was byte-identical.
  Evaluation reused the same report on recovery. The smoke run reached its
  ply cap and provides no playing-strength estimate.
- The full reference, full dataset and CUDA VM were outside the development
  workspace. Run the initial experiment there using the existing interpreter,
  symlinked artifacts and the separate worktree in RUN.md section 11.

Resume with `git log -5 --oneline`, `make verify native` and
`make integration`. Stage outputs and recovery data live under the selected
output directory. Use `make report` to inspect a completed comparison.
