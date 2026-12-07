# Capri study guide

Start with the board and search, then follow a leaf evaluation through the
network. Finish with how the model was trained, tested and selected. The
worked examples use small illustrative numbers. The tables in
[section 17](#17-experimental-results) contain the supplied training VM results.

```mermaid
flowchart LR
    G["GUI sends a position and search limits"] --> B["python-chess Board"]
    B --> S["Capri search"]
    S --> T{"Terminal position?"}
    T -->|Yes| R["Mate or draw score"]
    T -->|No, at an evaluation leaf| N["Bitboards → NumPy sparse FP32 MLP"]
    N --> R
    R --> P["Propagate White-relative scores"]
    P --> M["UCI bestmove"]
```

### Development path

| Stage | What the project learned |
| --- | --- |
| 1. Material evaluation | MaterialUtility gives a transparent baseline by adding White's piece values and subtracting Black's. |
| 2. Minimax and alpha-beta | Alternating legal moves look ahead. Alpha-beta reduces the tree while preserving the backed-up fixed-depth value. |
| 3. Neural evaluation | A ReLU MLP learns a position score from 781 binary inputs and serves as a leaf evaluator. |
| 4. Dataset storage | FEN Parquet, binary bitboards, bitboard Parquet and packed boards were compared on the same filtered positions, trading storage for decode throughput. |
| 5. GPU training | Fixed Stockfish centipawn labels support supervised mini-batch regression. Compact decoding and mixed precision were explored on the RTX 3060. |
| 6. Architecture and hyperparameters | Width, loss, batch size and learning settings affected error and throughput. Wider models generally raised per-position cost. |
| 7. CPU backends | PyTorch, dense NumPy, sparse NumPy, incremental and native inference reused the trained weights. |
| 8. Search optimizations | Transposition reuse, move ordering and quiescence were evaluated at searched depths and real time budgets. |
| 9. Supervised feedback | Games generated candidate positions. Stockfish labeled positions for a warm-started model, with duplicate and held-out filtering. |
| 10. Continued training and mixtures | V2 continued on the original data. V3 and V4 explored proportions of teacher examples and original positions. |
| 11. Final selection | V4-C was selected using held-out error and timed play. NumPy sparse makes the production runtime easier to explain and distribute. |

See the [storage and training architecture](../ARCHITECTURE.md#storage-and-shared-input)
and the [final V4 measurements](#final-v4-model-selection) for implementation
and experimental details.

## 1. Chess state and legal moves

**Purpose.** A search node represents a chess position and the history
needed to apply the rules. Capri relies on python-chess to generate legal
moves, so choices such as a pinned piece moving off its pin are filtered
before search.

**Implementation.** A UCI `position` message sets a standard start or a FEN
and can append a sequence of played moves. The search pushes and pops
legal moves on the same board. The position includes side to move,
castling rights, en passant state and counters. Supplied moves also retain
history for repetition. [UCI adapter](../fiveaichess/engines/uci_engine.py) ·
[Search](../fiveaichess/agents/capri.py)

**Worked example.** After `position startpos moves e2e4 e7e5`, White is on
move, both e-pawns have moved and both sides still have their castling
rights. Capri generates the legal third ply from that state.

**Evidence and limits.** The final-agent test plays consecutive legal
plies from the start and asks the engine to move from randomized FENs.
A standalone FEN carries clocks, while earlier occurrences needed for
repetition require game history. [Final-agent tests](../tests/test_final_agent.py)

**Defence questions**

- Which facts about a position are missing from the piece placement alone?
- Why does a correct undo have to restore more than the moved piece?

## 2. Minimax

**Purpose.** Minimax considers the opponent's replies. Capri maximizes
the White-relative score on White's turn and minimizes it on Black's turn.

**Implementation.** The recursive search evaluates terminal positions
using chess rules and calls the configured utility for static evaluation
at other leaves. Each parent propagates the best child score for its side
and the root returns a move. [Search](../fiveaichess/agents/capri.py) ·
[Material evaluator](../fiveaichess/utilities/material_utility.py)

**Worked example.** White move A allows Black replies scored `+120`
and `−20` cp. Move B allows replies scored `+30` and `+50`. Black selects
the lower score in each case, so White compares `−20` with `+30`.

**Evidence and limits.** The architecture tournament uses the same minimax
framework for material and neural variants. Static scores are estimates
at a limited horizon. A finite tree and exact rule scores for terminals
still leave uncertain leaf values. [Tournament results](#final-architecture-tournament)

**Defence questions**

- What changes in the recurrence when Black is on move?
- Why could the best immediate-looking move differ from the minimax choice?

## 3. Alpha-beta pruning

**Purpose.** Alpha-beta removes branches that cannot change the propagated
decision under the current search window.

**Implementation.** White raises alpha when it finds a better lower bound.
Black lowers beta when it finds a tighter upper bound. Capri stops exploring
siblings once alpha reaches or exceeds beta. The search uses the same
White-relative convention at either kind of node. [Search](../fiveaichess/agents/capri.py)

**Worked example.** White can already secure `+80`. In another branch,
Black finds one reply holding White to `+40`. Black can choose that reply,
so the remaining replies in that branch cannot make it a better choice for
White.

**Evidence and limits.** The move-ordering ablation exercises alpha-beta
under different sibling orders. It gives the same fixed main search depth,
while the number of cutoffs depends on when promising moves are tried.
[Search ablation](#search-ablation)

**Defence questions**

- What do alpha and beta mean before inspecting a child?
- Why can two legal move orders visit very different numbers of nodes?

## 4. Iterative deepening

**Purpose.** Iterative deepening supplies a usable root move when a time
or node limit interrupts a deeper attempt. Earlier iterations also
provide a promising line for the next search.

**Implementation.** Capri starts at depth 1, retains the result of each
completed iteration and checks the search budget inside recursion. It
restores the board as it unwinds. The final configuration also retains
adaptive stopping for clock-managed search. Explicit depth, node and move
time requests suppress that heuristic. [Search and stop reasons](../fiveaichess/agents/capri.py)

**Worked example.** Depths 1 and 2 finish. Depth 3 runs out of time after
only some root moves. The depth-2 best move remains the result of the
last fully compared root iteration.

**Evidence and limits.** The integration tests cover depth, node and
time limits. Fixed-depth tournament results and clock-budget results
answer different questions. Repeated shallow iterations have a cost,
and a requested depth remains subject to the hard time cap.
[Search tests](../tests/test_capri_search.py) · [Results](#17-experimental-results)

**Defence questions**

- Which information from an interrupted iteration can the engine safely use?
- How does a hard time budget affect a fixed-depth benchmark?

## 5. Move ordering

**Purpose.** Move ordering brings promising candidates forward to make
alpha-beta cutoffs arrive earlier.

**Implementation.** Capri prioritizes a matching previous principal
variation, the transposition-table move and the earlier root move.
Tactical ordering uses promotion gain and MVV-LVA (most valuable victim,
least valuable attacker). Quiet moves can be ordered by killers
(quiet cutoffs at the same ply) and history scores (quiet cutoffs indexed by
side and move). Every legal move remains available to the search.
[Move ordering](../fiveaichess/agents/move_ordering.py) ·
[Final configuration](../configs/capri-final.toml)

**Worked example.** When two captures have comparable attackers, the
heuristic tries a capture of a queen before a capture of a pawn. An earlier
known best move can still precede either capture.

**Evidence and limits.** In the supplied depth-4 ablation, move ordering
visited 22,941 nodes versus 50,572 for the original search. Captures that
look good by material value can lose after a recapture. Order affects
ties and the work completed under a budget. [Search ablation](#search-ablation)

**Defence questions**

- When might MVV-LVA rank a losing capture first?
- How do killer and history entries use different information from previous nodes?

## 6. Transposition tables

**Purpose.** Different move orders can reach an equivalent position. A
transposition table reuses a stored move or a valid search result.

**Implementation.** Position keys hash pieces, turn, castling rights and
legal en passant. The table checks the position signature after a hash
match. Reusing an exact, lower or upper score also requires sufficient
depth and compatible halfmove clock and reversible history. Mate scores
are normalized to the node before storage and restored for the current
ply. The table is bounded and scoped to one move search.
[Transpositions](../fiveaichess/agents/transpositions.py) ·
[Lookup and storage](../fiveaichess/agents/capri.py)

**Worked example.** A sufficient-depth lower bound of `+90` meets an
existing beta of `+80`, so it can cause a cutoff. The same lower bound
does not determine the exact score inside a window ending at `+150`.

**Evidence and limits.** TT alone reduced the supplied total to 49,482
nodes from 50,572, while mean move time rose from 368 to 417 ms. Hash
maintenance and Python lookup cost can outweigh saved work. A stored
position can be useful for ordering when its draw context prevents score
reuse. [Search ablation](#search-ablation) ·
[Bounds and repetition tests](../tests/test_search_optimization.py)

**Defence questions**

- What could go wrong if the cache used piece placement as its only key?
- How should a mate-in-three score change when its position is reached at a different ply?

## 7. Quiescence search

**Purpose.** A depth boundary can land in the middle of a tactical exchange.
Quiescence extends selected lines to reduce the resulting horizon effect.

**Implementation.** Outside check, the search can use a static stand-pat
score and considers legal captures and promotions. In check it searches
legal evasions, including quiet ones, instead of standing pat. Configured
quiescence bounds and global limits prevent an unbounded extension.
[Quiescence in Capri](../fiveaichess/agents/capri.py) ·
[Quiescence tests](../tests/test_search_optimization.py)

**Worked example.** At the nominal leaf, White has just captured a pawn
with the queen. If Black can immediately recapture the queen, the extended
line evaluates the position after the recapture instead of rewarding the
temporary material gain.

**Evidence and limits.** Quiescence alone cost 55,524 total nodes and 621 ms
mean move time in the depth-4 ablation. Its nodes include tactical work
beyond the nominal horizon, so the node total describes a different
search workload. Quiet threats can still lie beyond the evaluated tree.
[Search ablation](#search-ablation)

**Defence questions**

- Why is standing pat invalid when the side to move is in check?
- What does a quiescence increase in total nodes tell you about strength by itself?

## 8. Draw handling

**Purpose.** A forced or automatic draw has a rule result even when a
material or neural score strongly favors one side.

**Implementation.** Terminal handling distinguishes checkmate,
stalemate, insufficient material, automatic fivefold repetition and the
75-move rule. An optional `claim_draws` setting represents claimable
threefold and 50-move draws as a zero-score choice and can choose a
move enabling an intended claim. The final configuration uses the default
with claim modeling disabled. Tournament claim adjudication is separately
configurable. [Search and claim logic](../fiveaichess/agents/capri.py) ·
[Tournament rules](../scripts/benchmark_engine.py)

**Worked example.** A repeated position can be available as a claim on its
third occurrence. At its fifth occurrence, the automatic repetition rule
ends a legal game. An identical piece placement with changed castling
rights need not be the same chess position for repetition.

**Evidence and limits.** Search tests exercise draw contexts and mate
handling. UCI reports a move or the null move for a terminal board.
A GUI or tournament harness controls adjudication of claims when playing a
match. [Draw and mate tests](../tests/test_search_optimization.py)

**Defence questions**

- Why distinguish a claimable draw from an automatic draw in search?
- Which history facts change when a pawn moves or a capture occurs?

## 9. Bitboards and the 781 input features

**Purpose.** Bitboards encode sets of squares compactly. The evaluator
also needs metadata that changes the legal options from otherwise
identical piece placements.

**Implementation.** Twelve piece planes represent six piece types for
each color, White first, with squares `a1` through `h8`. The 768 binary
piece-square features are followed by White to move, four castling
flags in KQkq order and eight one-hot en passant files. En passant is
active only when a legal capture exists. Training and inference share
this feature order. [Encoding](../fiveaichess/neural/encoding.py)

**Worked example.** A White pawn on `e4` sets bit 28 in the first
plane. Its White pawn feature is index 28 in zero-based notation.
If Black is to move, feature 768 is zero.

**Evidence and limits.** Encoding tests compare live-board, bitboard and
packed-batch paths. The 781 features omit clocks and repetition history,
so the search handles those rules using the board. [Encoding tests](../tests/test_neural_encoding.py)

**Defence questions**

- Why use a one-hot en passant file instead of a single encoded integer?
- Could two chess states with the same 781-vector receive different search scores?

## 10. Neural network architecture

**Purpose.** The neural evaluator learns effects of a position beyond the
fixed values used by MaterialUtility.

**Implementation.** The selected checkpoint uses a fully connected
781 → 512 → 128 → 64 → 1 MLP, with ReLU in the hidden layers and a
linear scalar output. Learned weights and biases are part of the checkpoint.
The final launch configuration validates the hidden widths.
[Model and checkpoint loader](../fiveaichess/utilities/neural_model.py) ·
[Final configuration](../configs/capri-final.toml)

**Worked example.** The input layer has `781 × 512` weights plus 512
biases. Summing `400,384 + 65,664 + 8,256 + 65` counts all
**474,369 trainable parameters**.

**Evidence and limits.** Screening found a lower test MAE in larger
networks, with increasing median inference latency. This architecture
balances the measured regression accuracy and the cost of evaluating
leaves. The comparison does not isolate a universal optimal width.
[Architecture screening](#architecture-screening)

**Defence questions**

- Why is there no ReLU at the scalar output?
- How would you compute the parameter increase after doubling a hidden width?

## 11. Forward propagation

**Purpose.** A forward pass maps encoded inputs to an evaluation without
updating the model.

**Implementation.** A dense layer computes `z = Wx + b`, then hidden
layers apply `max(0, z)`. The final layer gives a signed prediction.
The utility scales the result to White-relative centipawns, rounds it and
bounds it below mate-score magnitude. [MLP](../fiveaichess/utilities/neural_model.py) ·
[Score conversion](../fiveaichess/utilities/neural_utility.py)

**Worked example.** A neuron with input `(1, 0)`, weights
`(0.7, −0.2)` and bias `−0.5` gives `0.2` after ReLU. If a toy final
layer maps this to `−0.4` pawn units, the reported evaluation is
`−40` cp from White's perspective.

**Evidence and limits.** CPU inference tests compare equivalent forward
passes under different backends. FP32 summation order can create small
rounding differences. Identical predictions also cannot distinguish
states collapsed by the input representation. [Backend tests](../tests/test_cpu_inference.py)

**Defence questions**

- What happens to a negative hidden pre-activation and a negative final output?
- Why should the same board produce the same score regardless of who uses the engine?

## 12. Loss functions

**Purpose.** Training loss tells the optimizer how wrong predictions
are on labeled positions and how strongly to react to errors.

**Implementation.** Training divides centipawn targets by the checkpoint
scale, normally 100, and uses Huber loss in the reported experiments.
Huber loss is quadratic within its delta and linear beyond it. The
trainer also supports MSE. Validation reports MAE and RMSE in cp.
[Training loop and metrics](../scripts/train_neural_model.py)

**Worked example.** With Huber delta 1 pawn, a residual of 0.5 pawns
contributes `0.5 × 0.5² = 0.125`. A residual of 2 pawns contributes
`1 × (2 − 0.5) = 1.5`. The second error still matters, with a gentler
gradient than it gets under MSE.

**Evidence and limits.** Huber was used for both original training and
feedback. The supplied results do not isolate its effect from the rest of
the training configuration. Low average loss leaves room for errors on
positions that decide games. [Training and feedback results](#17-experimental-results)

**Defence questions**

- What does the Huber delta control after centipawn scaling?
- Which of MAE and RMSE responds more strongly to a few large errors?

## 13. Backpropagation and Adam

**Purpose.** Backpropagation computes how each parameter contributes to
the loss. Adam converts those gradients into updates using running
estimates of their mean and squared magnitude.

**Implementation.** The trainer builds an optimizer, clears gradients,
computes a batch loss, calls backward through PyTorch and steps the
optimizer. The original run used Adam at 0.001. The warm-start plan uses
fresh Adam state and 0.0001. Exact resume restores Adam's saved state.
[Optimizer and recovery](../scripts/train_neural_model.py)

**Worked example.** In a toy output `y = w × 2` with `w = 2` and
target 1, the squared-error gradient with respect to `w` is
`2 × (4 − 1) × 2 = 12`. The gradient reaches the weight by the chain
rule. Adam uses its moving statistics rather than applying a raw step of
12 times the learning rate.

**Evidence and limits.** The recovery tests compare resumed and continuous
training with the optimizer restored. The supplied VM runs report their
learning rates, while the effect of Adam versus another optimizer was not
isolated. GPU and multi-threaded floating-point runs can differ in rounding.
[Recovery tests](../tests/test_experiment_resume.py) ·
[Original training](#original-training)

**Defence questions**

- What does the chain rule propagate through a ReLU that is locally inactive?
- Which state is retained by exact resume that a warm start initializes afresh?

## 14. Training and validation

**Purpose.** Training fits weights. Validation selects checkpoints and
controls stopping. A separate held-out test estimates regression error
after selection.

**Implementation.** The dataset partitions by piece placement and streams
existing Parquet shards in batches. The trainer saves the best model by
validation MAE and keeps a separate epoch recovery file. Feedback reuses
the original validation and test shards. [Dataset](../fiveaichess/neural/dataset.py) ·
[Trainer](../scripts/train_neural_model.py) ·
[Feedback overlay](../fiveaichess/neural/iterative_data.py)

**Worked example.** If epoch 34 gives the lowest validation MAE among
40 epochs, epoch 34 supplies the best inference checkpoint. The latest
recovery state can still be from epoch 40.

**Evidence and limits.** The original 512/128/64 run reports
79.91 cp validation MAE and 176.36 cp validation RMSE. The held-out
test results are separate. A deterministic placement split reduces
duplicates across groups but cannot make all nearby positions
statistically independent. [Results](#17-experimental-results)

**Defence questions**

- Why preserve the same test split when comparing reference and candidate?
- Why can the best checkpoint and the latest checkpoint refer to different epochs?

## 15. Sparse CPU inference

**Purpose.** Search evaluates many positions per move, so per-position
latency affects how much of the tree fits in a game clock.

**Implementation.** The production NumPy sparse backend enumerates active
bitboard features and adds the associated weight vectors to the bias.
Remaining layers multiply dense matrices in FP32. Research backends include
an incremental accumulator and native AVX2 kernels. All reuse the checkpoint
weights. [Sparse NumPy code](../fiveaichess/neural/cpu_inference.py) ·
[C++ implementation](../native/capri_inference.cpp)

**Worked example.** If only features 12, 72 and 768 were active in a toy
input, the first pre-activation vector would be
`bias + W[:,12] + W[:,72] + W[:,768]`.

**Evidence and limits.** Native C++ measured lower evaluation latency in
earlier VM trials. NumPy sparse keeps the active-feature operations visible
to students, simplifies maintenance and uses the same portable installer as
the rest of Capri. Inference latency excludes other search costs such as
legal move generation. [Screening](#architecture-screening)

**Defence questions**

- Why can a sparse binary input be evaluated by adding weight columns?
- What is the distinction between rebuilding active features from bitboards and an incremental accumulator?

## 16. Teacher-guided fine-tuning

**Purpose.** Games supply positions that occur under Capri's actual
move-selection policy. A teacher gives fresh regression targets on these
positions, including tactical states or endgames the model encounters.

**Implementation.** The feedback runner plays and annotates games,
stores their histories and teacher scores, and builds an overlay with new
training rows and a configured original sample. Warm start keeps the
architecture and initializes weights from the existing checkpoint. It
then fits fixed Stockfish targets with a smaller learning rate. Match
outcomes are used to evaluate the candidate. All Capri training was
supervised. Reinforcement learning uses rewards to train behavior, and
Capri has not been trained with that method.
[Feedback workflow](../scripts/learn_from_play.py) ·
[Training plan](../configs/experiments/feedback-training-512.toml)

**Worked example.** A saved position gets a teacher label of `+130` cp.
If it passes duplicate and held-out filters, the target is `+1.30`
pawn units at the standard scale. An eventual loss in the game still
remains a separate recorded result.

**Evidence and limits.** The earlier feedback run kept 5,036 new positions and
100,000 original positions. Mixing retains exposure to old states and can
reduce catastrophic forgetting. Placement deduplication can omit
corrective labels for positions already in the corpus. No old-data-only
fine-tuning control was run. [Feedback training](#teacher-guided-fine-tuning)

**Defence questions**

- Which data come from Capri, which from Stockfish, and which change the weights?
- How would an old-data-only warm-start control change what you could infer?

## 17. Experimental results

**Purpose and method.** These tables are the results supplied from the
training VM. Architecture screening compares regression error and CPU
latency, search ablation uses the same weights across search variants,
and tournaments measure play under stated budgets. The runner records
completed and unfinished games and uses color-swapped opening pairs.
[Experiment runner](../scripts/run_experiments.py) ·
[Benchmark and scoring code](../scripts/benchmark_engine.py)

### Original training

The next six subsections cover earlier phases of the VM study.

| Setting or metric | VM result |
| --- | ---: |
| Architecture | 512–128–64 hidden widths |
| Training positions per epoch | 249,253,108 |
| Epochs executed | 40 |
| Best epoch | 34 |
| Loss | HuberLoss |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 8,192 |
| Training duration | 5,901 s |
| Validation MAE | 79.91 cp |
| Validation RMSE | 176.36 cp |

### Architecture screening

| Hidden widths | Test MAE (cp) | Median inference (µs) |
| --- | ---: | ---: |
| 128–32 | 83.76 | 6.39 |
| 256–128–64 | 77.46 | 11.06 |
| **512–128–64** | **73.24** | **14.76** |
| 1024–256–64 | 69.62 | 37.27 |
| 2048–512–128 | 67.55 | 270.40 |

Wider networks improved regression accuracy in this screen while
increasing inference latency. Under a fixed clock a slower evaluation may
reduce search depth. Choose the architecture using playing results under
the intended budget as well as regression error.

### Search ablation

All variants used the same 128–32 checkpoint at fixed depth 4 across
four positions.

| Variant | Nodes | Mean move time (ms) |
| --- | ---: | ---: |
| Original | 50,572 | 368 |
| Transposition table | 49,482 | 417 |
| Move ordering | 22,941 | 241 |
| Quiescence | 55,524 | 621 |
| Combined | 23,448 | 319 |

The TT result shows that fewer visits can still take more wall time.
Quiescence changes the horizon. Its total includes tactical extensions
beyond the nominal depth, so those nodes are not a like-for-like search
workload with the original variant.

### Final architecture tournament

| Agent | Depth 3 score | 100 ms score |
| --- | ---: | ---: |
| MaterialUtility | 13.9% | 18.1% |
| 128-original | 33.3% | 32.9% |
| 128-optimized | 70.8% | 70.0% |
| 512-optimized | 81.9% | 79.2% |

There were 144 scheduled games across the two budgets and 143 completed.

### External Stockfish validation

Against Stockfish **Skill Level 0**, Capri recorded 26 wins, two draws
and zero losses, for **96.43%**. This measures a reduced-skill
configuration of Stockfish. Full-strength performance remains unmeasured.

### Teacher-guided fine-tuning

The recorded generation run used Stockfish **Skill Level 5**. The
initial feedback TOML in the repository uses Skill Level 0. Set
`second.options."Skill Level"` to 5 to match this aspect of the recorded
run. The annotation budget was depth 12.

| Stage | VM result |
| --- | ---: |
| Generated games | 100 (7 wins, 7 draws, 77 losses, 9 unfinished) |
| Positions collected and annotated | 6,312 |
| Mate labels excluded | 711 |
| Held-out partition positions excluded | 549 |
| Duplicate reference positions excluded | 16 |
| New training positions | 5,036 |
| Original training positions | 100,000 |
| Total mixture | 105,036 |
| Initialization | Warm start from existing weights |
| Learning rate | 0.0001 |
| Batch size | 512 |
| Executed epochs | 4 |
| Best epoch | 1 |
| Effective training duration | 2.60 s |
| Early stopping | Enabled |

### Feedback evaluation

| Metric | Reference | Candidate |
| --- | ---: | ---: |
| Test MAE (cp) | 73.24 | 73.06 |
| Test RMSE (cp) | 133.46 | 133.24 |
| Median inference (µs) | 14.90 | 14.93 |
| Depth 3 tournament score | 74.9% | 76.1% |
| 100 ms tournament score | 45.9% | 54.4% |

The full evaluation scheduled 768 games. The preliminary acceptance
decision used **55.83%** against the reference over **60 games from
completed color-balanced pairs**. This is the direct comparison used
by the gate. The table above summarizes the wider tournament.

Direct results against Stockfish **Skill Level 5**:

| Checkpoint and budget | Wins | Draws | Losses | Unfinished |
| --- | ---: | ---: | ---: | ---: |
| Reference, depth 3 | 46 | 9 | 6 | 3 |
| Candidate, depth 3 | 43 | 9 | 10 | 2 |
| Reference, 100 ms | 7 | 6 | 43 | 8 |
| Candidate, 100 ms | 7 | 13 | 35 | 9 |

The candidate scored better at 100 ms in the wider tournament and
earned more draws against Stockfish there. At fixed depth its direct
record against Stockfish was worse. These are descriptive results for
the stated opponents, openings and limits.

**Worked example.** A win is 1 point, a draw is half a point and a loss
is zero. Against Skill Level 0, 26 wins plus two draws gives 27 points
over 28 finished games, or 96.43%.

**Evidence and limits.** Keep positional MAE, tournament score and
direct head-to-head score separate. The supplied results do not establish
statistical significance. The experiment included no old-data-only
fine-tuning control, so it cannot isolate how much of the observed
difference came from feedback data.

**Defence questions**

- Why can the candidate's wider depth-3 score improve while its direct result against Stockfish worsens?
- What is the difference between the 54.4% tournament score and the 55.83% acceptance score?
- What additional controls would you need before attributing the difference to teacher feedback?

### Final V4 model selection

These final tables come from the team's VM and are preserved in
[vm-results.json](../evidence/vm-results.json). The earlier screening and
feedback results above describe separate runs.

**Held-out regression.** All five checkpoints were evaluated on the same
100,000 positions. Values are in centipawns.

| Model | MAE | RMSE |
| --- | ---: | ---: |
| V1 | 73.055329 | 133.241420 |
| V2 | 72.304075 | 132.098873 |
| V3 | 72.321664 | 132.462001 |
| V4-C | 70.599497 | 130.063393 |
| V4-D | 70.303583 | 129.715676 |

V2 warm-started from V1 for 17 additional epochs on 249,253,108 original
training positions. Epoch 13 produced the best validation MAE, 72.094888 cp.

**Second feedback generation.** V2 played 1,000 games at Stockfish
skills 0–5. Stockfish 16 annotated the collected positions at skill 20,
depth 15.

| Opponent skill | Games | Positions collected |
| --- | ---: | ---: |
| 0 | 50 | 2,487 |
| 1 | 100 | 5,716 |
| 2 | 150 | 9,286 |
| 3 | 250 | 16,246 |
| 4 | 200 | 12,843 |
| 5 | 250 | 15,751 |
| Total | 1,000 | 62,329 |

The collection and annotation count precedes deduplication and filtering
against the original dataset and held-out partitions. The actual retained
count is pending the matching VM manifest. The [evidence collector](../evidence/README.md)
documents how to import it when available.

**Feedback mixtures.** All V4 runs warm-started from V2. V4-C and V4-D
each completed 50 epochs. The experiments held onto the feedback examples
while increasing the original training dataset size. Optimizer update counts
changed with the ratio, so the effect of feedback alone remains unresolved.

| Model | Feedback ratio | Validation MAE (cp) | Validation RMSE (cp) |
| --- | ---: | ---: | ---: |
| V3 | 20% | 72.097395 | 126.740090 |
| V4-A | 10% | 72.121282 | 126.767226 |
| V4-B | 5% | 72.059392 | 126.670748 |
| V4-C | 2% | 70.410625 | 124.210154 |
| V4-D | 1% | 70.128204 | 123.817773 |

**Internal play.** The 300-game round robin used 50 starting positions,
both colors, 100 ms per move and four parallel workers.

| Model | Wins | Draws | Losses | Score |
| --- | ---: | ---: | ---: | ---: |
| V2 | 26 | 85 | 89 | 34.25% |
| V4-C | 78 | 93 | 29 | 62.25% |
| V4-D | 60 | 94 | 46 | 53.50% |

V4-C scored 68% against V2, V4-D scored 63.5% against V2, and V4-C scored
56.5% directly against V4-D.

**External play.** V2 and V4-C used the same openings, NumPy sparse
and 100 ms per move. The 240 scheduled games gave each model 20 games
per skill level.

| Stockfish skill | V2 score | V4-C score |
| --- | ---: | ---: |
| 0 | 62.50% | 81.58% |
| 1 | 47.50% | 77.50% |
| 2 | 60.53% | 70.00% |
| 3 | 27.50% | 41.67% |
| 4 | 25.00% | 61.11% |
| 5 | 20.00% | 25.00% |

| Model | Wins | Draws | Losses | Unfinished | Completed-game score |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 | 35 | 26 | 58 | 1 | 40.3361% |
| V4-C | 54 | 29 | 32 | 5 | 59.5652% |

Score equals `(wins + draws/2) / (wins + draws + losses)`. Unfinished
games remain visible in the report and are excluded from both numerator
and denominator. V2 completed 119 games and V4-C completed 115. The
unequal completion rate is relevant when interpreting the score.

V4-D minimized validation and held-out prediction errors among these
candidates. V4-C led the internal tournament, won its direct comparison
with V4-D and beat V2's score at each tested Stockfish level. This supported
selecting V4-C for timed play. The results describe the tested openings,
opponents and settings. They provide no official Elo rating and no isolated
estimate of the effect of teacher feedback.

## 18. Limitations and future work

**Purpose.** State what the experiment supports and what evidence would
make a broader claim defensible.

**Implementation.** The runner records openings, configurations,
checkpoint identity and per-game outcomes. The feedback gate uses
completed color-balanced pairs, while the reports retain unfinished
games. The final runtime selects Supervised V4-C by configuration.
The team compared earlier checkpoints under separate experiment plans.
[Reporting](../scripts/run_experiments.py) · [Feedback gate](../scripts/learn_from_play.py) ·
[Final commands](../RUN.md#final-capri)

**Worked example.** A follow-up study could train one checkpoint on the
same original-only sample and another on the feedback mix, using the
same warm start and schedule. Then both could face an identical, wider
opening suite at the same fixed clocks and be compared by paired result.

**Evidence and limits.** The measured improvements are conditional on the
supplied budgets and opponents. Placement deduplication may discard useful
corrections, finite-depth Stockfish labels are estimates and capped games
limit the evidence available for strength. Generalization to settings outside
these runs remains an empirical question. The native and learning
alternatives remain available for study.

**Defence questions**

- Which measurement would you collect to separate model cost from search effectiveness?
- What variation in openings, budgets and opponents would you need for a stronger conclusion?
- How would a reward-driven study define its objective and differ from the present workflow?

## Presentation and technical discussion

For a five-minute presentation, show a board encoding and leaf score,
walk through one alpha-beta decision, explain the teacher labels and use
the timed-play results to justify V4-C. The [demo notebook](../Capri_Demo.ipynb)
includes examples for each part.

For a ten-minute technical discussion, trace UCI through legal move
generation and the sparse first layer. Use the questions in sections 5–8
to explain ordering, transpositions, tactical horizons and draws. Close
with the fixed-label loss, how held-out positions were kept separate, and
why the feedback mixtures cannot isolate a single training effect.
