# Capri neural training and inference

Capri uses the same minimax, alpha-beta pruning, move ordering, iterative
deepening and adaptive stopping with either evaluator. Material remains the
default and requires no PyTorch. The search handles mates and automatic draws
before evaluating a leaf. It reserves ±100,000 centipawns adjusted by ply for
mate scores.


## Final runtime and repository layout

`configs/capri-final.toml` selects Supervised V4-C from `models/capri-final.pt`
and checks the expected 512/128/64 hidden widths. The model was trained using
Adam and Huber loss on White-relative teacher targets. The checkpoint
defines the model architecture, feature encoding and target scale.

The UCI engine accepts a standard start, valid FEN, or position plus game
history. It searches legal moves with minimax, alpha-beta pruning, iterative
deepening, transposition reuse, ordered moves and quiescence. Each move
is subject to a five-second ceiling and any stricter time, depth or node
budget.

| Responsibility | Location |
| --- | --- |
| Production launcher and config | `scripts/capri-uci.sh`, `scripts/capri-uci.bat`, `configs/capri-final.toml`, `Makefile` |
| Legal board state and UCI messages | `fiveaichess/engines/`, using python-chess |
| Minimax, alpha-beta, move ordering, TT and quiescence | `fiveaichess/agents/` |
| Model, checkpoint validation and White-relative scores | `fiveaichess/utilities/` |
| Feature encoding and optional inference backends | `fiveaichess/neural/` |
| Native bitboard evaluator and alternate C++ kernels | `native/capri_inference.cpp` |
| Dataset building, training and resume | `fiveaichess/neural/dataset.py`, `scripts/preprocess_dataset.py`, `scripts/train_neural_model.py` |
| Feedback generation, annotation and overlay | `scripts/learn_from_play.py`, `fiveaichess/neural/iterative_data.py` |
| Benchmarks, reports and historical experiment plans | `scripts/benchmark_*.py`, `scripts/run_experiments.py`, `configs/experiments/` |

PyTorch loads the checkpoint on the CPU. NumPy sparse walks the bitboards
to find active binary features, adds their weight vectors to the first
layer's bias and runs the remaining dense layers in FP32. The native
implementation measured lower latency in earlier VM tests. NumPy sparse
keeps the production implementation readable and maintainable with ordinary
Python packages across platforms. The training data pipeline, CUDA,
Stockfish and the C++ backend remain optional workflows.

The [study guide](docs/STUDY_GUIDE.md) follows the development from
MaterialUtility through V4-C. The [VM result record](evidence/vm-results.json)
keeps the documented historical measurements and test conditions.

## Configuration and reproducibility

| Configuration | Settings |
| --- | --- |
| `configs/preprocessing.toml` | Local input and output, source score convention, format, Parquet compression, depth filter, sample and storage limits, split percentages, seed, workers and batch/shard sizes |
| `configs/training.toml` | Dataset, MLP widths, ReLU, device and precision, optimizer, loss and target units, sampling, batch transfer, checkpoint and early stopping |
| `configs/capri-final.toml` | Production evaluator, CPU sparse backend, bitboard encoder, checkpoint and search budget |
| `configs/inference.toml` | Evaluator, checkpoint, CPU threads, encoder, move budget, adaptive stopping and optional JSONL telemetry |
| `configs/experiments/` | Four matched FP32 architecture configurations and an RTX 3060 mixed-precision experiment |

Each TOML file supplies one stage's top-level keys. A command uses explicit CLI
values first, then values from its TOML file, then the typed defaults in
`fiveaichess/config.py`. Relative paths are resolved from the working directory.
Unknown keys, invalid types, out-of-range settings and unsupported options such
as CUDA inference or neural search control are rejected. Parsing uses `tomllib`
on Python 3.11+ and `tomli` on 3.10.

Every training checkpoint embeds its effective configuration. A separate
`.pt.toml` records it for reruns, including the resolved device and output path.
The dataset benchmark saves effective preprocessing and training TOMLs for each
representation. The engine benchmark saves inference TOMLs for each candidate,
plus the openings and search limits in its JSON report.

## Local dataset and splits

The target source is the [Lichess Stockfish Normalized dataset](https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized)
curated by Mateusz Grzyb under CC BY 4.0, based on the
[Lichess evaluation database](https://database.lichess.org/#evals). It contains
about 316 million positions across about 6.56 GB of Parquet. Prepare a local
subset from a file or directory of Parquet parts. The reader selects
`fen`, `depth`, `cp` and `mate` in bounded Arrow batches. A seeded file and
row-group order plus per-file quotas spreads sampling over the input parts.
Within a selected row group it reads sequentially. This is a reproducible
subset, with no guarantee of uniform row sampling. The manifest records actual
counts when filtering or an exhausted source leaves a subset below the cap.

The operator declares the verified source convention as `white` or
`side-to-move`. Preprocessing negates Black-to-move scores only for the second
convention. With `--verify-stockfish`, it checks agreement with independent
White-relative Stockfish scores on decisive Black-to-move positions and rejects
ambiguous or inconsistent evidence. The check is bounded and records its
agreement count. Missing or non-integral scores, mate labels, out-of-range
signed int16 scores, invalid or terminal positions and rows below the depth
threshold are excluded. FENs with four fields are accepted. Those positions
carry no original clock or repetition history.

A seeded BLAKE2 hash of the canonical piece-placement field assigns rows to
train, validation and test, 90/5/5 by default. Identical piece placements remain
in one split even when turn or rights differ. Positions from the same game
might reach different splits because the source has no game identifier.
Training takes a fixed prefix of each distinct split and reshuffles train
shards per epoch. Validation and the held-out test are used separately.
Keep source revision, filter, split seed and sample limits fixed when comparing
architectures. The existing annotated PGN to CSV workflow retains its game
split and bounded reservoir sampling.

Preprocessing writes split shards and a manifest in a temporary directory, then
publishes the finished directory. The manifest includes source attribution,
optional source revision, file names and sizes, score convention, filters,
rejection counts, splits, shard sizes and a fingerprint over accepted positions
and labels in order. Interrupted preprocessing starts again from the input.
The optional preprocessing process pool bounds outstanding work by the
configured worker count and source batch size.

## Storage and shared input

| Format | On disk |
| --- | --- |
| `fen` | FEN Parquet, with original strings, depth and normalized targets. Re-sharded to compare the same filtered rows as the compact representations. |
| `bitboard-bin` | 100 bytes per record. Twelve little-endian uint64 bitboards, one flags byte, one en passant byte and one little-endian int16 score. |
| `bitboard-parquet` | Twelve uint64 columns, uint8 flags and en passant columns, and int16 centipawns. Parquet compression is configurable. |
| `packed` | 36 bytes per record. Boards occupy 32 bytes, followed by the same four metadata and score bytes as the binary bitboards. |

Packed codes are 0 for empty, 1–6 for White pawn through king and 7–12 for
Black pawn through king. Square 2i is the low nibble of byte i. The flags
byte encodes White to move in bit 0 and KQkq in bits 1–4. The en passant byte
stores the legal square or 255. Binary shards have no alignment padding.

The format-independent model input has exactly 781 FP32 features. It uses
12 piece planes in White-then-Black pawn, knight, bishop, rook, queen, king
order, each from a1 through h8. The remaining features are White to move,
KQkq, and eight one-hot en passant files. The en passant features are set only
when python-chess finds a legal capture. Storage preserves the original
regression target in White-relative centipawns.

At full source scale, uncompressed bitboards alone would occupy about 31.6 GB.
The 36-byte records would occupy about 11.4 GB if every row survived. Raw
source plus packed output would therefore be about 18 GB. The single-output
preprocessor defaults to an 18 GB output cap, and the benchmark defaults to a
25 GB combined raw and generated dataset budget. The benchmark reports the
fastest measured representation whose projected storage fits both caps. Use a
representative local sample to select a format for deployment. Packed is the
default for a bounded pilot.

## Training and checkpoints

A DataLoader reads batches from the selected shards. Binary inputs are mapped
read-only and copied a batch at a time. Parquet is read in Arrow batches. The
training loader can use persistent spawned workers. Compact tensors transfer
to the selected device before decoding by default. PyTorch uses batched
shifts for bitboards and nibble extraction and one-hot comparisons for packed
boards. Set `decode_device = "cpu"` to decode compact batches before transfer.
CUDA admits pinned host memory and non-blocking copies as independent
settings. FEN parsing runs on CPU. VRAM and sampled GPU utilization are
recorded when available.

The default MLP is 781 → 128 → 32 → 1, with ReLU hidden layers and a linear
output. The configuration permits any nonempty list of positive hidden
widths. FP32 and Adam are the defaults. AdamW and CUDA FP16 or BF16 are
additional options, subject to device support. The default Huber delta is
1.0 pawn and MSE is available. The trainer divides White-relative centipawns
by `target_scale_cp` (100 by default). It converts the pawn-unit Huber delta
to that same scale. Optional clipping affects training targets. MAE and RMSE
compare predictions with the original unclipped centipawn labels.

Training selects the checkpoint with the lowest validation MAE. Optional early
stopping counts epochs since the last MAE improvement. Epoch logs include
training loss, phase duration, positions per second, validation MAE and RMSE,
sampled process-tree RSS/CPU use, and CUDA peak allocated and reserved
memory. Test evaluation is an explicit separate command after selection.
The legacy CSV path still builds tensors for the configured reservoir sample.

A versioned checkpoint contains the state dict, hidden widths, activation,
input encoding version, score perspective, target centipawn scale, effective
training configuration, dataset provenance and best validation metrics.
Legacy weight-only state dicts use the original 128/32 ReLU widths and the
100-centipawn scale. Inference configuration has no architecture or encoding
version overrides.

## Inference, search telemetry and benchmarks

`NeuralUtility` loads weights once on CPU, uses `eval()` and
`torch.inference_mode()`, and takes the live python-chess board directly.
The default encoder uses `piece_map()`. A direct bitboard encoder is available
for measured comparisons. Both produce the identical input. Scores are
White-relative centipawns, clamped to ±20,000, with a neutral fallback for NaN.
The training dataset and its storage format play no part in evaluation.

Search telemetry is disabled by default. An enabled engine appends JSONL
iteration and stop records with board pieces and metadata, completed depth,
best move, White score and its signed change, stable transition count, nodes,
elapsed time, remaining time and stop reason. Records flush after the search.
Hard time and node checks still run inside minimax. Fixed-depth, fixed-time
and node-constrained UCI requests retain their existing precedence over
adaptive stopping. Setting `adaptive_stopping = false` disables the early
stop heuristic while leaving hard limits in force.

- `scripts.benchmark_dataset` creates all four representations with one
  fingerprint and measures preprocessing, file size, reading and decoding
  throughput, training positions per second, CPU utilization, RSS and GPU
  metrics. The decoder phase separates input reads from timed decode and
  transfer. It synchronizes CUDA for each timed batch. The training phase
  measures complete batches, including reading and optimization.
- `scripts.benchmark_engine` separates encoder and forward-pass latency,
  measures complete evaluation and search, and runs paired games with
  swapped colors and identical openings. Supply a legacy checkpoint and
  any newly trained models as separate variants. It reports move time,
  nodes per second, completed depths and win/draw/loss/unfinished rates.
  Compare fixed-depth and fixed-time results. A ply-capped unfinished game
  stays unfinished in the outcome rates.

RSS is sampled for the process tree and may count shared pages more than
once. CPU utilization is expressed as a percentage of one core. Reading
benchmarks can use the OS page cache. GPU utilization comes from NVML when
available and is coarse for short runs. Run representative comparisons on
the target SSD and RTX 3060 with the same worker, transfer and precision
settings. Treat synthetic fixtures as functional checks for these tools.

Future experiments after the baseline measurements include INT8 quantization,
incremental first-layer evaluation, CNNs, self-play, reinforcement learning,
neural search control and neural move ordering.

## Single-position CPU backends

All inference backends load the same checkpoint and use its configured score
scale. The material evaluator remains the engine default. When selecting a
neural evaluator, the default backend is PyTorch.

| Backend | Implementation |
| --- | --- |
| `torch` | Reference PyTorch inference. `encoder` selects `piece-map` or `bitboards`. |
| `numpy` | Dense FP32 with reusable feature and activation buffers and single-vector contractions. |
| `sparse` | Select active binary features and sum their first-layer columns. The later layers use the NumPy FP32 path. |
| `incremental` | Keep a first-layer accumulator inside each search. Standalone evaluation uses sparse recomputation. |
| `native-scalar` | Optional C++ sparse first layer and scalar FP32 dot products. |
| `native` | Same native input as `native-scalar`, with runtime AVX2 dispatch in the dense tail. |
| `native-bitboards` | Pass the live bitboards to C++ and let it enumerate active features. The tail uses AVX2 when supported. |
| `int8`, `int16` | Separate experiments using symmetric layer weight quantization and dynamic activation scaling. Dot products accumulate into INT32 or INT64 respectively. |

Sparse and incremental paths use feature indices and first-layer columns
directly. On each search edge the incremental evaluator diffs the twelve
piece planes, castling rights, side to move and legal en passant metadata.
It adds and subtracts the affected columns. Pop restores the exact parent
accumulator from the stack. The existing minimax unwind path pairs each push
with a pop, including after hard time and node limits. Each search starts
from a fresh root accumulator. Reused buffers are scoped to a single
sequential evaluator.

The optional C++ shared library requires a compiler only when selected.
The build uses a generic CPU target. The optional AVX2 kernel is dispatched
only after a runtime CPU check, including on an AMD Ryzen 5 PRO 4650G.
NumPy and PyTorch remain available without a shared library. INT8 and INT16
use the original trained checkpoint and stay opt-in.

`scripts.benchmark_inference` compares one checkpoint across every enabled
backend. It reports per-call latency distributions, encoding, forward,
numerical deviation, CPU and RSS samples, and search throughput. The
incremental results separate cached leaf evaluation from update/restore
and the combined cycle. For `native-bitboards`, Python mask extraction is
counted as encoding and native feature enumeration is included in the
forward call. Search matches pair each backend with the reference at equal
depth and at equal time, with colors swapped. A small or unfinished match
set provides a functional check and a limited sample of playing strength.

## Search optimization and experiment isolation

Each search can enable an incremental Zobrist key, a bounded transposition
table, quiescence and the move-ordering heuristics independently. Baseline
inference configuration leaves these switches off. A transposition table is
local to one move search and survives iterative-deepening iterations. Its key
includes piece placements, turn, castling rights and only legally capturable
en passant. Exact scores and alpha/beta bounds require the same halfmove
clock and reversible-history fingerprint. The history fingerprint retains
multiplicity across repeated positions. A matching position can still supply
a move for ordering across different histories. Mate scores are normalized
on storage and shifted back for the current root ply on lookup.

Quiescence uses stand-pat and searches captures and promotions in quiet
positions. In check it searches all legal evasions, including quiet
evasions beyond the configured tactical depth, until the position quiets
or a terminal result or hard limit intervenes. Main and quiescence nodes
share the same time and node budgets. Checkmate takes priority over
automatic draws. Fivefold repetition and the 75-move rule use the real
board history. The search restores both the position key and evaluator on
every unwind, including when using the existing incremental evaluator.
MVV-LVA sorts captures by victim value, promotion gain and attacker cost.
Killer moves are local to the ply. History scores reward quiet cutoffs by
side and move.

The experiment runner uses named training configurations, standalone
checkpoints and per-engine inference configuration. It includes a material
baseline, accepts a Stockfish UCI executable and runs a round robin with
colors reversed for each opening at each budget. The report records both
finished outcomes and games that reach the ply cap. Stockfish uses one
thread and a fresh UCI game context for each measured move. Search scores
and tournament results depend on openings and budgets.

Training recovery is atomic at epoch boundaries. The recovery file contains
the latest model, optimizer, scaler, random generator state, validation
history and best model. It is separate from the inference checkpoint and
can resume after the last completed epoch. Identical run settings and
dataset provenance are required, with a larger epoch limit allowed by the
standalone trainer. A batch interrupted within an epoch is replayed as
part of that epoch.

## Search diagnostics and repetition

The transposition table checks the full position signature on a Zobrist hit.
Bound reuse also requires matching halfmove clocks and reversible-history
fingerprints. Replacement favors depth within an iterative-deepening
generation and allows old slots to be replaced in the next generation.
`tt_memory_mib` applies a conservative Python allocation estimate, alongside
`tt_entries`. Reported memory is an estimate and excludes the interpreter and
the temporary position-key stack.

`pv_ordering` follows a legal prefix of the previous completed iteration.
`promotion_ordering`, MVV-LVA, killer moves and history each influence ordering
only. A transposition cutoff can shorten the reported PV. Detailed counters
and timers are enabled only with `search_instrumentation` and a telemetry
consumer. The reported branching factor uses main nodes across completed and
interrupted iterations, so it is an estimate. A q-node or forced-evasion cap
aborts the current iteration, allowing the last completed move to stand.

Automatic fivefold and 75-move draws apply independently of claimable
draws. `claim_draws` enables an optional zero score where the side to move can
claim and still lets it search for a win. UCI still emits a legal move, as this
interface has no separate claim action. When the best available result
comes from an intended-move claim, Capri emits the move that enables it. The tournament runner's
`adjudicate_claims` switch controls whether claimable games are automatically
adjudicated by the harness. Compare its two settings when investigating
threefold results. PGNs and reports retain the exact termination reason.

## Native incremental inference and training recovery

`native-incremental` sends board masks and metadata to one native accumulator
per search. C++ applies changed feature columns and copies the parent
accumulator into a contiguous per-ply stack. Pop restores the parent by
moving the stack index. AVX2 accelerates updates and the network tail when
available. `native-incremental-scalar` provides the same algorithm with scalar
operations. At a standalone board both backends use native bitboard
recomputation. Benchmark cached evaluations separately from native push/pop
and the combined cycle. FP32 backends keep the existing checkpoint contract.

Warm start adopts feature scale and layer widths from an inference checkpoint
and starts a new optimizer. Exact resume instead loads the latest epoch's
weights, optimizer, scheduler, scaler and RNG state from `.pt.progress`.
The best inference checkpoint stays in the compatible `.pt` format.
Publication is atomic per file. After an interruption between writes, resume
can recover the best model from its epoch state. Version-1 recovery files
are accepted for the original constant schedule. CPU single-thread
continuation was tested bitwise. Threaded FP32 reductions and GPU kernels can
produce different rounding. Cosine scheduling uses a fixed
`scheduler_period` so extending a run does not change its earlier schedule.
Opt-in batch profiling synchronizes GPU phases and is for diagnosis.

## Iterative learning and experiment reports

Game generation and teacher analysis are separate stages with SQLite
transactions for each completed game or annotation batch. Stored trajectories
include the actual moves, players, opening, turn history and game outcome.
Position selection can include captures, checks, promotions, endgames,
repetition, score swings, systematic samples and shallow-search
disagreements. Annotation consumes the saved trajectory and stores the
teacher's White-relative score, optional mate distance, PV move, binary
identity and limits. It keeps game results separate from regression labels.

The overlay keeps only novel placements assigned to the reference training
partition and scans the original bitboards in bounded batches to exclude
duplicates. It references the original validation and test shards and an
optional prefix of the original training shards. Keep those original files
at the recorded paths. A full reference scan takes time on the full dataset.
The overlay adds new bitboard-Parquet shards only. The acceptance step uses
preconfigured tournament points and a minimum number of completed games.
`decision.json` identifies the selected checkpoint while keeping the
reference checkpoint intact.

The experiment runner measures CPU inference in isolation before optional
parallel tournaments. Worker preflight uses CPU affinity and the container
CPU quota when available. Reports include paired game results, named
terminations, PGNs, effective configs, checkpoint hashes, validation metrics
when recorded and common test metrics when requested. An Elo estimate is
shown only for at least 30 distinct opening pairs without unfinished games
and with finite bootstrap bounds. Determine playing strength with a larger
suite than the supplied pilot.

## The 512-wide teacher feedback experiment

The reference MLP learned by supervised regression. Its inputs describe a
position and each target is a precomputed White-relative Stockfish score.
The feedback experiment adds positions reached by Capri and its opponents.
This changes which positions the model sees, including tactical decisions,
endgames and repeating lines that the earlier dataset may represent
differently. Stockfish analyzes these saved positions and supplies fresh
centipawn targets, a preferred move and separate mate information. The
workflow is teacher-guided fine-tuning: the network learns from fixed
teacher targets, and match outcomes measure the candidate's play.

Game generation uses Stockfish skill 0. Annotation starts a separate
Stockfish process at full skill and reconstructs the original history
before analysis. A game record includes the played moves, the engines'
selected moves before exploration and their White-relative evaluations.
Positions can be selected for tactical moves, changing evaluations on
the same side's turns, repetition, endgames, disagreement with a shallow
search or periodic sampling. A large teacher disagreement is marked after
annotation. It may reflect a tactical mistake, a difference in search
budget, or uncertainty in the teacher's own score.

Warm start loads the reference weights and uses a fresh Adam optimizer.
The 512/128/64 architecture, features, search and inference backend stay
fixed, so the experiment changes the evaluator through its training
examples. A smaller learning rate makes each update more conservative.
Mixing original and feedback positions can reduce catastrophic forgetting
by continuing to train on positions from the earlier distribution. It can
also dilute the new labels, so the dataset manifest reports the realized
mix. The original validation and test shards keep their membership.

Deduplication is by piece placement, including when turn or rights differ.
The overlay excludes placements already found in any original shard.
This keeps the mixture disjoint and can also omit useful corrective labels
for familiar positions. The manifest reports those omissions as
`already_in_reference`. Mate and unusable centipawn labels are counted
separately. The SQLite database retains the complete teacher labels.

A candidate with lower MAE may still play weaker moves. The model's errors
on a few critical positions and their interaction with search matter to the
result of a game. The acceptance decision uses at least 30 finished games
in complete color-swapped pairs and at least 55% of the points against
the reference at the fixed time budget. Equal-depth games and games
against MaterialUtility and Stockfish are also reported. Games that reach
the ply cap stay unfinished. The held-out sample is reported once per
completed comparison and does not enter the acceptance rule. A decision
records the eligible checkpoint and preserves the reference. The small
opening suite, finite teacher budget and results from one reference model
limit what this experiment can establish.
