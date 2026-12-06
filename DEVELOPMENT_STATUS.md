# Capri development status

Final consolidation is on `alec/final-consolidation`, based on
`alec/teacher-feedback` at `dc6e179`. The final UCI profile, launcher and
verification tests were added in `ddc2bce`.

- Production entry point is `make capri` or `scripts/capri-uci.sh`.
  `configs/capri-final.toml` selects native-bitboards and the feedback
  checkpoint. It checks the 512/128/64 hidden widths. Select the original
  checkpoint explicitly with `--checkpoint`. See [RUN.md](RUN.md#final-capri).
- [The study guide](docs/STUDY_GUIDE.md) covers the implementation and
  preserves the supplied VM measurements, including the direct paired
  feedback gate and the separate Stockfish comparisons.
- Verification on the cloud ran 47 tests, with 45 passing and two CUDA
  tests skipped. A synthetic 512/128/64 checkpoint exercised UCI play
  from the standard start, randomized FENs, terminal positions, and
  depth, node and time limits. It also played eight legal plies against
  Stockfish 17.1 and delivered mate from an arbitrary FEN.
- The trained candidate and original checkpoint remain on the VM. Link
  both artifacts in the final worktree and reuse the existing Python
  interpreter. The supplied VM result is the basis for the model choice.

For an oral defence, use the [study guide](docs/STUDY_GUIDE.md) and
[architecture map](ARCHITECTURE.md#final-runtime-and-repository-layout).
For a live demonstration, prepare the links and build with `make native`,
then use `make capri` or the En Croissant entry in RUN.md.
