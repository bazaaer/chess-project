# Capri — Neural Evaluation Architecture

Status: proposed design; not yet implemented or benchmarked.
Scope: add a learned position evaluator to the existing Capri chess engine.

## 1. Objective

Train a small neural network to estimate the strength of a chess position from the complete piece placement and available state metadata. The network replaces the evaluation heuristic, not the search algorithm.

Requirements:

- Keep the existing material evaluator as a reproducible baseline.
- Use the existing Stockfish-labelled dataset for supervised regression.
- Store preprocessed positions using four bits per square; decode batches on the GPU during training.
- Keep local dataset storage within a few tens of GB and avoid storing expanded float tensors.
- Support training on an RTX 3060 12 GB with as few as two VM vCPUs.
- Prioritise fast single-position inference during chess search; a lower validation loss alone is not sufficient.

## 2. Current repository architecture

The following components already exist on main:

| File | Responsibility |
| --- | --- |
| fiveaichess/agents/capri.py | Minimax, alpha-beta pruning, iterative deepening, basic move ordering, time/node/depth limits and terminal positions |
| fiveaichess/utilities/utility.py | Utility interface, board_value(board) |
| fiveaichess/utilities/material_utility.py | Weighted material evaluation in centipawns from White's perspective |
| fiveaichess/engines/capri_engine.py | UCI engine using Capri with MaterialUtility and a five-second move budget |

Material values: pawn 100, knight 320, bishop 330, rook 500, queen 900. The agent handles checkmate and automatic draws separately; its mate score is 100,000, adjusted by ply.

The neural utility must keep the same board_value(board) contract: positive is favourable for White, negative for Black, and zero is neutral. It must not choose moves or alter the board.

```mermaid
flowchart TD
    U[UCI engine] --> A[Capri search]
    A --> T{Terminal position?}
    T -->|Yes| E[Exact mate or draw score]
    T -->|No, evaluation needed| V[Utility interface]
    V --> M[MaterialUtility: baseline]
    V --> N[NeuralUtility: learned evaluation]
    N --> B[Board encoder]
    B --> P[Small neural network]
    P --> C[Score in centipawns]
```

## 3. Dataset

Source: [Lichess Stockfish Normalized](https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized), curated by Mateusz Grzyb, based on the [Lichess evaluation database](https://database.lichess.org/#evals).

The dataset card reports 316,072,343 distinct FEN records, 10 Parquet parts, and 6.56 GB total file size. The curated dataset is CC BY 4.0; preserve attribution. Its fields are:

| Field | Role |
| --- | --- |
| fen | Piece placement, active colour, castling rights and en passant |
| depth | Stockfish search depth; quality/filtering metadata |
| cp | Centipawn evaluation, nullable |
| mate | Signed mate distance, nullable |

The four-field FEN does not preserve the halfmove clock, fullmove number or repetition history. Do not invent these as training features. The search continues to use the real board and its history for rule-based terminal detection.

### Target policy (initial experiment)

- Confirm the source score convention against upstream documentation and a small set of reference Stockfish positions before preprocessing the full dataset. Convert to White's perspective if necessary; never flip a score twice.
- Initially use valid, non-terminal records with a non-null cp and no mate label. Exclude mate-labelled records rather than treating null as zero.
- Start by comparing a minimum search depth of 15 with unfiltered data; record the chosen threshold and number of retained rows.
- Store the original signed centipawn target as int16 after range validation. For the first regression experiment, clip to [-2000, +2000] centipawns and divide by 100 at training time. This is a proposed hyperparameter, not a chess rule. Measure sensitivity to clipping.
- Convert predictions back to centipawns at inference, constrain them to the trained range and reserve exact mate scores for the search.
- Filter malformed or structurally invalid boards using python-chess (including missing kings, invalid castling/en-passant states). Structural checks do not prove historical reachability; inspect unusual positions and report rejection counts.

## 4. One-time preprocessing and compact storage

Do not repeatedly parse FEN strings inside the training loop. Process the source Parquet in bounded batches, validate records, encode and write binary shards. Never load the whole dataset into RAM.

### 4-bit board encoding (format version 1)

Use square indices a1 = 0, b1 = 1, ..., h8 = 63, consistent with python-chess. Each square stores a categorical code, not a numeric piece value.

| Code | Piece | Code | Piece |
| --- | --- | --- | --- |
| 0 | Empty | 7 | Black pawn |
| 1 | White pawn | 8 | Black knight |
| 2 | White knight | 9 | Black bishop |
| 3 | White bishop | 10 | Black rook |
| 4 | White rook | 11 | Black queen |
| 5 | White queen | 12 | Black king |
| 6 | White king | 13–15 | Reserved / invalid |

Two squares occupy one byte: square 2i in the low nibble, square 2i+1 in the high nibble. A board occupies exactly 32 bytes (64 x 4 bits).

Proposed fixed-width record, little-endian:

| Byte offset | Size | Meaning |
| --- | ---: | --- |
| 0–31 | 32 | Packed board |
| 32 | 1 | Flags: bit 0 = White to move; bits 1–4 = K, Q, k, q castling rights; bits 5–7 reserved zero |
| 33 | 1 | En passant square 0–63; 255 = none |
| 34–35 | 2 | Signed int16 White-perspective centipawn target |

Total: **36 bytes per retained position**, without alignment padding. Depth is used for filtering and summarised in the manifest, not stored in v1 records. If later needed per position, introduce a new schema version.

Use binary shards with a manifest containing schema version, source revision, encoding order, score convention, filters, split seed, row counts, shard sizes and checksums. Write atomically and allow resuming at completed shard boundaries. Use a single shared encoding convention for dataset generation and inference.

### Storage budget

Upper bounds assuming every source row is retained; actual size falls after filtering. GB = 10^9 bytes.

| Representation | Bytes per board | Full dataset |
| --- | ---: | ---: |
| 12 x 8 x 8 float32 | 3072 | 970.97 GB |
| 12 packed bitboards | 96 | 30.34 GB |
| 4-bit piece codes | 32 | 10.11 GB |
| Proposed full binary record | 36 | 11.38 GB |

Keeping the original 6.56 GB dataset plus the 11.38 GB binary dataset would require approximately 17.94 GB before checkpoints, caches and temporary files. Target a 25 GB working dataset budget; this is a proposed limit. Avoid duplicated downloads, full uncompressed intermediate files and duplicate train/validation copies. Shards and checkpoints are generated artifacts and must not be committed to Git.

## 5. Sampling and dataset splits

The source has only a train split and the viewer is not a representative random sample. Do not simply take the first million rows.

- Use deterministic seeded hashing of the canonical piece-placement key to assign train/validation/test groups (90/5/5 as a starting point). Keeping equal piece placements in one split prevents leakage through different turn/castling metadata.
- Sample across source shards and inspect the distribution of score, material/game phase and depth. Shuffle training records with bounded memory, e.g. shuffle shards and batches; keep validation and test fixed.
- Select nested training subsets of approximately 100k, 1M, 10M and optionally 50M positions for scaling experiments. Use the full dataset only if justified by the learning curves and hardware benchmark.
- Record all filtering and sampling settings. Positions from the same game may still occur across splits because the source lacks game identifiers. Add independent game-based test positions if possible.

## 6. Training data flow

```mermaid
flowchart TD
    S[Parquet source] --> C[CPU: one-time validation and FEN packing]
    C --> D[SSD: 36-byte records in shards]
    D --> R[CPU: read packed batches]
    R --> G[GPU: unpack nibbles and one-hot encode]
    G --> I[Board tensor and metadata]
    I --> N[MLP forward pass]
    N --> L[Regression loss vs Stockfish target]
    L --> O[Backpropagation and Adam]
    O --> N
```

Transfer compact uint8 records and targets to the GPU in batches. Unpack both nibbles using vectorised bit operations, then compare against codes 1–12 to create the 12 binary piece planes. Empty squares are zero across all planes. Do not feed integer piece IDs as ordinal values.

Model input:

- Board: shape (B, 12, 8, 8); plane order white P,N,B,R,Q,K then black P,N,B,R,Q,K. Rows are ranks 1–8 and columns files a–h.
- Metadata: shape (B, 13): one side-to-move flag, four castling flags, and eight en passant file flags (all zero for none). The side to move determines the en passant rank for standard chess.
- Flattened MLP input: 768 + 13 = **781 features per position**.
- Output: shape (B, 1), one scalar per position.

CPU work during training is mainly reading packed batches rather than repeatedly parsing FEN. GPU decoding is a design choice to benchmark against a vectorised CPU decoder.

## 7. Initial neural network

Start with a small fully connected MLP rather than a large CNN to establish a fast baseline:

```text
781 inputs
    -> Linear(256) + ReLU
    -> Linear(128) + ReLU
    -> Linear(64)  + ReLU
    -> Linear(1)
```

The proposed model has 241,409 trainable parameters including biases (approximately 0.97 MB in FP32). No output activation is required for regression. A CNN or smaller MLP may be compared later. These are candidate architectures, not committed implementations.

| Training setting | Starting choice |
| --- | --- |
| Framework | PyTorch |
| Task | Supervised regression |
| Loss | MSE on targets expressed in pawn units |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | Test 1024, 2048, 4096 |
| Epochs | Up to 10 initially; early stopping on validation loss |
| Precision | FP32 baseline; benchmark CUDA mixed precision |
| Metrics | MAE and RMSE in centipawns; errors by material phase and score range |

Keep the best validation checkpoint and record model architecture, feature schema, target scaling, seed, dataset revision and training metrics. Load the final test split only for evaluation, not hyperparameter selection.

## 8. Hardware and throughput

Target: RTX 3060 12 GB, VM with two vCPUs initially (four if available), SSD-backed storage and approximately 8–16 GB RAM. Use host CPU exposure where appropriate. Start with zero or one DataLoader worker for the two-vCPU configuration, then measure whether additional workers help. Prefer contiguous batch reads, pinned memory and asynchronous transfer where beneficial. Do not assume a vCPU is a dedicated physical core.

Measure preprocessing positions/s separately from end-to-end training positions/s. Use GPU utilisation, CPU utilisation, RAM and disk throughput to identify the bottleneck. Include warm-up, data transfer and batch decoding when timing.

Illustrative training time, excluding preprocessing, validation and checkpoint writes:

| Measured throughput (hypothetical) | 10M positions, 10 epochs | 316M positions, 1 epoch |
| ---: | ---: | ---: |
| 5,000 positions/s | 5.56 h | 17.56 h |
| 20,000 positions/s | 1.39 h | 4.39 h |
| 50,000 positions/s | 0.56 h | 1.76 h |

These are arithmetic scenarios, not measured RTX 3060 or VM performance. Recalculate using the actual retained row count and measured throughput.

## 9. Integration with Capri

Introduce a NeuralUtility implementing the existing Utility interface. Load the chosen checkpoint once at engine startup, set inference/eval mode, and encode the live python-chess board using the same feature ordering as training. Return a finite White-perspective centipawn score. Do not invoke the GPU training decoder or parse FEN for every search node unless benchmarked as beneficial.

Start inference on CPU: individual sequential leaf evaluations may incur more GPU launch/transfer overhead than they save. Benchmark model inference including board encoding, compare CPU and GPU if useful, and consider a lightweight exported runtime or smaller network if latency is excessive. Keep training dependencies optional for the material-only engine.

The search, time constraints and terminal detection remain unchanged. Select MaterialUtility or NeuralUtility when constructing the engine. A future option may combine material with a learned residual, but the first experiment learns the full position evaluation directly.

## 10. Proposed files

These additions are a suggested layout and do not yet exist.

```text
fiveaichess/
  utilities/
    material_utility.py     # existing baseline
    neural_utility.py       # new inference adapter
  neural/
    encoding.py             # shared board/metadata convention
    dataset.py              # packed shard reader and batched decoder
    model.py                # MLP architecture
scripts/
  preprocess_dataset.py     # streamed FEN -> packed shards
  train_neural.py           # training and checkpoints
  benchmark_neural.py       # throughput and evaluation latency
  compare_utilities.py      # match experiments
tests/
  test_encoding.py
  test_neural_utility.py
```

Generated dataset shards, manifests for local runs, model checkpoints and experiment logs belong in ignored local data/output directories or dedicated artifact storage. Keep small example fixtures and reproducible configuration in Git.

## 11. Implementation and verification plan

- [ ] Validate source label perspective and inspect representative positions; document dataset revision.
- [ ] Define encoder/decoder and test round-trip for every piece code and square, both colours, castling, en passant, and invalid input.
- [ ] Check GPU-decoded tensors against a trusted CPU reference and verify live inference encoding matches training encoding exactly.
- [ ] Preprocess a representative pilot subset and verify the 36-byte record size, split separation and manifest.
- [ ] Benchmark preprocessing and training on the two-vCPU VM; tune batch size, worker count and precision.
- [ ] Train the small MLP on 100k–1M positions; compare MAE/RMSE against MaterialUtility on identical targets.
- [ ] Integrate NeuralUtility; test correct score sign, finite output, exact terminal handling in Capri, and UCI operation under time limits.
- [ ] Compare MaterialUtility and NeuralUtility in paired games with balanced colours and diverse opening positions, both fixed-depth and fixed-time.
- [ ] Record wins/draws/losses, nodes/s, evaluation latency, reached depth, elapsed time and validation metrics.
- [ ] Scale to 10M+ positions only if validation and engine strength justify it.

Future experiments: CNN, quantisation or incremental evaluation, self-play with Stockfish labels, and eventually reinforcement learning. None is required for the initial supervised model.

## References

- Mateusz Grzyb (2025), [Lichess Chess Positions: ML-Ready Deduplicated Evaluations](https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized).
- [Lichess open database — evaluation dataset](https://database.lichess.org/#evals).
- Existing Capri repository: [chess-project](https://github.com/bazaaer/chess-project).

All model dimensions, target filters, hyperparameters, storage budget and proposed paths above are initial design decisions to validate experimentally. No training or inference benchmark has yet been performed as part of this document.
