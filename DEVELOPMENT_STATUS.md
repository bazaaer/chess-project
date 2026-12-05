# Capri development status

Branch `alec/search-optimization` in the separate search worktree, based on
`3025811`. The previous search and runner baseline is `97eafba`. Keep the
training checkout and its running experiments separate.

- Stage 0 complete. Existing search, native inference, epoch recovery and the
  tournament runner are the starting point for the follow-up stages.
- Stage 1 complete. TT bounds, verified positions, aging, memory budget and statistics are covered by focused tests. Next: move ordering and draw instrumentation.
- Stage 2 complete. Previous PV, promotion ordering, optional draw claims and detailed search timing are verified. Next: quiescence budgets.
- Stage 3 complete. Configurable quiescence node and forcing-line limits share normal unwind. Next: native accumulator.
- Stage 4 complete. Native incremental FP32, scalar fallback and AVX2 pass equivalence and restoration tests. Next: training continuation.
- Stage 5 complete. Warm start, atomic best/latest, scheduler and epoch resume tested. Next: benchmark discovery and reporting.
- Stage 6 complete. Runner discovery, held-out evaluation, ablations, paired budgets and PGN/JSON/CSV reporting are available. Next: self-play and annotation.
- Stage 7 complete. Game recovery, teacher labeling, leakage-safe overlay and gated candidate loop pass focused tests and a Stockfish smoke run. Next: integration and delivery.
  incremental inference, checkpoint continuation and experiment automation.
- GPU VM and overnight checkpoints are external. Use lightweight fixtures here.
- Baseline verification exposed non-bitwise threaded FP32 reductions. The exact CPU resume test uses one thread.

Resume with `git log -8 --oneline`, `make verify` and `make test`.
