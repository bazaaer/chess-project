# Capri development status

The `alec/final-consolidation` branch selects Supervised V4-C for
production. The 781 → 512 → 128 → 64 → 1 ReLU model is loaded on the CPU
and evaluated by NumPy sparse. The existing search profile retains its
five-second hard time budget. Linux and Windows launchers resolve the project
root when a UCI client starts them elsewhere. [Run Capri](RUN.md#final-capri)

## Verification during consolidation

| Check | Result in the Linux cloud environment |
| --- | --- |
| Full integration suite, including the optional native backend | 47 passed, two CUDA tests skipped |
| Clean CPU installation on Python 3.12 | Imported python-chess, NumPy and CPU-only PyTorch from a fresh environment |
| Independent extraction | Validated the source-only test ZIP, installed it in its own venv and ran four portable launcher and packaging tests |
| UCI and limits | A temporary checkpoint fixture exercised startup, legal moves, randomized FENs, terminal positions and time, depth and node limits from outside the checkout, without Stockfish or a native library |
| Encoding, sparse evaluation and draws | Covered by automated encoding, backend equivalence and search tests |
| Missing production model | Launcher emitted its diagnostic on standard error; packager rejected archive creation |
| Demonstration notebook | All 12 code cells ran with model-dependent work skipped. A separate run exercised those cells using a temporary checkpoint fixture. Optional Stockfish remained disabled. |
| Compact evidence collector | Sample artifacts verified extraction of counts, metrics, options and hashes |

## Submission gate

The actual V4-C file remains on the training VM at
`~/ai-project/data/experiments/supervised-v4-C.pt`. Copy it to
`models/capri-final.pt` and compare SHA-256 hashes. The VM model, real final
ZIP and Windows launcher still require verification. The exact second
feedback count after filtering is pending the matching VM manifest.

Historical experiment results came from the team. See the [VM result
record](evidence/vm-results.json) and [study guide](docs/STUDY_GUIDE.md)
for the measurements and limited strength conclusions. Use the
[installation and archive verification steps](RUN.md#package-and-verify-the-submission)
before handing in the ZIP.
