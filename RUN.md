# Run Capri

Start in the repository root, where `pyproject.toml` is located. Use Bash on Linux and PowerShell on Windows.

## Final Capri

The final profile uses Supervised V4-C with NumPy sparse inference and a
five-second hard time budget. Python 3.10+ and the `[neural]` extra provide
python-chess, NumPy, CPU PyTorch for checkpoint loading, and the TOML
fallback on Python 3.10. A compiler, CUDA, Stockfish and training data are
required only for their respective optional workflows.

### Install Capri on Linux

Run this from the project root in a checkout or extracted submission.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4'
.venv/bin/python -m pip install -e '.[neural]'
make verify
```

On Ubuntu, install your Python version's venv support if `python3 -m venv`
asks for it. If Make is unavailable, the launcher can be run directly with
`sh scripts/capri-uci.sh`. Set `PYTHON` to an absolute interpreter path for
a venv outside the project. Set `PYTHON` for `make verify` on its command line.
An extracted submission already includes its checkpoint. For a fresh Git
worktree on the training VM, copy it as shown below.

### Install the checkpoint on the VM

Run the following in Bash. The detached worktree keeps the existing VM
checkout and its environment in place. Use a new directory if the given
worktree path already exists.

```bash
(
  set -eu
  cd "$HOME/ai-project"
  git fetch origin alec/final-consolidation
  git worktree add --detach "$HOME/capri-final-run" FETCH_HEAD
  cd "$HOME/capri-final-run"
  source_model="$HOME/ai-project/data/experiments/supervised-v4-C.pt"
  test -f "$source_model"
  test ! -e models/capri-final.pt
  test ! -L models/capri-final.pt
  cp -- "$source_model" models/capri-final.pt
  sha256sum "$source_model" models/capri-final.pt
)
cd "$HOME/capri-final-run"
```

The digests must match. Then [install the Linux runtime](#install-capri-on-linux)
in this worktree. The expected model has 781 inputs, three ReLU hidden layers
of width 512, 128 and 64, and one White-relative output. Startup checks the
checkpoint's encoding and expected hidden widths. The trained checkpoint is
authoritative for its weights, feature semantics and output units.

### Install Capri on Windows

Run these commands in PowerShell from the project root. Install Python
3.12 and use the Python Launcher, or substitute your Python 3.10+ command.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
& $python -m pip install -e ".[neural]"
& $python -c "import chess, numpy, torch; print(chess.__version__, numpy.__version__, torch.__version__)"
```

The extracted submission includes `models\capri-final.pt`. For a Git
checkout, transfer the trained file from the VM. Set `$sourceModel` to
the transferred file, then run these commands from the project root.

```powershell
if (Test-Path "models\capri-final.pt") { throw "Production checkpoint already exists" }
Copy-Item -LiteralPath $sourceModel -Destination "models\capri-final.pt"
Get-FileHash -Algorithm SHA256 $sourceModel, "models\capri-final.pt"
('uci', 'isready', 'quit') | & ".\scripts\capri-uci.bat"
```

Compare the digest to `sha256sum` on the VM. Use `scripts\capri-uci.bat`
to start an interactive UCI session.

### Start and verify the engine

On Linux, use `make capri` or `sh scripts/capri-uci.sh`. To set a smaller
hard time ceiling for one session, use
`make capri ARGS='--time-budget-seconds 0.1'`. A missing checkpoint or
unsupported architecture causes a startup diagnostic on standard error.
In a running UCI session, enter these lines one at a time and wait for
`uciok`, `readyok` and each `bestmove` where applicable.

```text
uci
isready
position startpos
go depth 3
position startpos moves e2e4
go nodes 5000
position fen 7k/5Q2/6K1/8/8/8/8/8 w - - 0 1
go movetime 100
position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1
go depth 1
quit
```

`depth` counts main-search plies. `nodes` also counts quiescence visits.
`movetime` uses milliseconds. All remain subject to the hard time
ceiling. A terminal position returns `bestmove 0000`. Use standard start
plus played moves to expose earlier repetitions. A standalone FEN
supplies only its position and clocks.

Run the portable test suite from the root with
`.venv/bin/python -m unittest discover -s tests -p test_final_agent.py -v`.
On Windows use `& $python -m unittest discover -s tests -p test_final_agent.py -v`.
These tests use temporary fixtures. To verify the actual installed model
from a different directory on Linux, run this from the project root.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import chess
import chess.engine
import torch

assert torch.version.cuda is None
launcher = Path("scripts/capri-uci.sh").resolve()
with TemporaryDirectory() as outside:
    env = {**os.environ, "PYTHON": sys.executable}
    with chess.engine.SimpleEngine.popen_uci(["sh", str(launcher)], cwd=outside, env=env) as engine:
        engine.ping()
        assert "capri-final" in engine.id["name"]
        positions = [
            (chess.Board(), chess.engine.Limit(depth=2)),
            (chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1"), chess.engine.Limit(nodes=200)),
            (chess.Board(), chess.engine.Limit(time=0.1)),
        ]
        for board, limit in positions:
            move = engine.play(board, limit).move
            assert move in board.legal_moves
            print(board.fen(), board.san(move))
        for fen in ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"):
            assert engine.play(chess.Board(fen), chess.engine.Limit(depth=1)).move in (None, chess.Move.null())
print("Real checkpoint: legal moves and terminal UCI replies verified.")
PY
```

### Run the notebook and optional workflows

Install `jupyter` and `matplotlib` in the same venv and open
[Capri_Demo.ipynb](Capri_Demo.ipynb). Run all cells in order. With the
installed model, the default CPU notebook demonstrates evaluation, legal
move selection and the historical results. Optional learning and
Stockfish cells start disabled.

```bash
.venv/bin/python -m pip install jupyter matplotlib
.venv/bin/python -m jupyter notebook Capri_Demo.ipynb
```

Install `.[training]` separately for dataset preprocessing, training and
full dataset tests. For repository tests with an optional native build, use
`make integration`. Stockfish is needed for teacher annotation and
Stockfish matches. For a small optional match, update the local executable
in `configs/experiments/final-stockfish.toml`, then run:

```bash
make experiments ARGS='configs/experiments/final-stockfish.toml data/final-stockfish'
make report ARGS='data/final-stockfish/report.json'
```

### Register Capri in a UCI GUI

Use the absolute launcher path on the machine running the GUI. On Linux,
run `chmod +x scripts/capri-uci.sh` after extraction if executable
permissions were lost. To register the shell wrapper in En Croissant,
close the GUI and append this example object to its
`~/.local/share/org.encroissant.app/engines/engines.json` array. Use the
path printed by `realpath scripts/capri-uci.sh`.

```json
{
  "type": "local",
  "id": "461cb863-68d6-46dd-9285-f89e842f8292",
  "name": "Capri Final",
  "version": "1.0",
  "path": "/absolute/path/to/Capri/scripts/capri-uci.sh",
  "loaded": true,
  "settings": []
}
```

On Windows use the absolute `capri-uci.bat` path. For En Croissant the
corresponding settings directory is
`%APPDATA%\org.encroissant.app\engines`. Escape backslashes in JSON.
Both launchers resolve the project root from their own path. Restart the
GUI to use **Capri Final** for analysis or as a player.

### Package and verify the submission

First [collect the compact VM evidence](evidence/README.md) if the input
artifacts are available. Supply your assigned numeric group when asked.
Run this from the final worktree. Packaging validates the regular model file
and builds a ZIP with normalized entry order, timestamps and permissions.

```bash
read -r -p 'Lab group number: ' GROUP_NUMBER
SOURCE_MODEL="$HOME/ai-project/data/experiments/supervised-v4-C.pt"
DIGEST=$(sha256sum "$SOURCE_MODEL") && DIGEST=${DIGEST%% *}
.venv/bin/python -m scripts.package_submission "$GROUP_NUMBER" --expected-sha256 "$DIGEST"
ARCHIVE="$PWD/lab4_code_group_${GROUP_NUMBER}.zip"
mkdir -p "$HOME/capri-submission-check"
VERIFY_DIR=$(mktemp -d "$HOME/capri-submission-check/extract.XXXXXX")
.venv/bin/python -m zipfile -t "$ARCHIVE"
.venv/bin/python -m zipfile -e "$ARCHIVE" "$VERIFY_DIR"
cd "$VERIFY_DIR"
sha256sum models/capri-final.pt
```

Confirm the hash equals `$DIGEST`. Install a fresh venv in the extracted
directory using the Linux or Windows instructions above. Run the real-model
UCI check and the notebook from that directory. The archive keeps source,
configuration, tests, documentation, compact evidence and the selected
checkpoint. Datasets, intermediate weights, build products, environments
and Git metadata are excluded.

## Framework, earlier configurations and experiments

The sections below cover the original examples and the retained research
workflows. [Academic discussion and VM results](docs/STUDY_GUIDE.md)

## 1. Set up the Python environment

If `uv --version` fails, install uv. Create the virtual environment once per checkout and activate it in each new terminal. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

**Linux (Bash)**

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

**Windows (PowerShell)**

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -e .
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` and try again. This applies only to the current PowerShell window.

## 2. Start and test both engines

The same commands work on Linux and Windows. Run them separately.

```bash
# Capri
python -u -m fiveaichess.engines.capri_engine

# Original example engine
python -u -m fiveaichess.engines.example_engine
```

The engine waits for input. Enter the following UCI commands one at a time. The engine responds to `uci` with its name (`Capri` or `5AIChessAgent`) and `uciok`, to `isready` with `readyok`, and to `go depth 2` with `bestmove` followed by a move.

```text
uci
isready
position startpos
go depth 2
quit
```

### Switch Capri evaluators

```bash
# Material baseline
python -u -m fiveaichess.engines.capri_engine --evaluator material

# Neural evaluator using data/capri_training/capri_mlp.pt
python -u -m fiveaichess.engines.capri_engine --evaluator neural

# Neural evaluator using another saved checkpoint
python -u -m fiveaichess.engines.capri_engine --evaluator neural --checkpoint data/capri_training/another_run.pt
```

For En Croissant, copy the Capri launcher to a separate file for each version
you want to compare. Append the corresponding evaluator and checkpoint arguments
to the command that runs `capri_engine`. Register each launcher with its own
name, UUID, and path in `engines.json` using the steps below.

## 3. Create launchers for En Croissant

Install En Croissant for your platform, open it once, then close it. On Linux, make the AppImage executable with `chmod +x` before launching it. If you already have the local installation, launch it with `~/.local/bin/en-croissant`. On Windows, run the installer and open En Croissant from the Start menu. [Official installation instructions](https://encroissant.org/docs/getting-started)

Create the launchers from the repository root with the virtual environment active. They capture the absolute path to Python so En Croissant can start either engine directly.

**Linux (Bash)**

```bash
mkdir -p "$HOME/.local/bin"
for engine in capri_engine example_engine; do
    launcher="$HOME/.local/bin/$engine-uci"
    cat > "$launcher" <<EOF_LAUNCHER
#!/bin/sh
cd "$PWD" || exit 1
exec "$(command -v python)" -u -m fiveaichess.engines.$engine
EOF_LAUNCHER
    chmod +x "$launcher"
    printf '%s\n' "$launcher"
done
```

Put `#!/bin/sh` on the first line. A blank line before it can cause an `Exec format error` in En Croissant.

**Windows (PowerShell)**

```powershell
$project = (Get-Location).Path
$python = (Get-Command python -CommandType Application).Source
$launcherDir = Join-Path $env:LOCALAPPDATA 'fiveaichess'
New-Item -ItemType Directory -Force -Path $launcherDir | Out-Null

foreach ($engine in 'capri_engine', 'example_engine') {
    $launcher = Join-Path $launcherDir "$engine-uci.bat"
    @"
@echo off
cd /d "$project" || exit /b 1
"$python" -u -m fiveaichess.engines.$engine
"@ | Set-Content -LiteralPath $launcher -Encoding Ascii
    $launcher
}
```

## 4. Register the engines in En Croissant

Close En Croissant before editing `engines.json`.

- **Linux:** `nano ~/.local/share/org.encroissant.app/engines/engines.json`
- **Windows (PowerShell):** `notepad "$env:APPDATA\org.encroissant.app\engines\engines.json"`

Add the engine objects to the existing JSON array. Keep existing entries such as Stockfish and separate the objects with commas. If the file is missing or empty, use the full array below. Create the parent directory first if needed.

```json
[
  {
    "type": "local",
    "id": "1630cdc5-c302-4cbd-991a-23b9de036512",
    "name": "Capri",
    "version": "1.0",
    "path": "/home/USER/.local/bin/capri_engine-uci",
    "loaded": true,
    "settings": []
  },
  {
    "type": "local",
    "id": "8f9cb50e-1cb6-4e57-a73b-a48a75f2144",
    "name": "5AIChessAgent",
    "version": "1.0",
    "path": "/home/USER/.local/bin/example_engine-uci",
    "loaded": true,
    "settings": []
  }
]
```

Replace each `path` with the full path printed by the launcher commands. On Windows, use double backslashes in JSON, for example `"C:\\Users\\USER\\AppData\\Local\\fiveaichess\\capri_engine-uci.bat"`. If an engine is already registered, update the path in its existing entry if needed.

Restart En Croissant and select **Capri** or **5AIChessAgent** as the opponent in a new game.

## 5. Run the helper scripts

These commands work on both platforms.

```bash
# Original example engine against itself
python -m scripts.play_self

# Replay the bundled Kasparov vs. Deep Blue games
python -m scripts.replay_pgn
```

To play the original example engine against Stockfish, use the full path to the Stockfish executable.

**Linux (Bash)**

```bash
UCI_ENGINE_PATH="/absolute/path/to/stockfish" python -m scripts.play_engine
```

**Windows (PowerShell)**

```powershell
$env:UCI_ENGINE_PATH = 'C:\absolute\path\to\stockfish.exe'
python -m scripts.play_engine
```

## 6. Configure neural experiments

Run these commands from the repository root. Existing invocations without
`--config` continue to work. A TOML file supplies settings for one stage, and
explicit CLI options override those values. Paths are relative to the working
directory.

| Stage | Example file | Program |
| --- | --- | --- |
| Preprocessing | `configs/preprocessing.toml` | `python -m scripts.preprocess_dataset` |
| Training | `configs/training.toml` | `python -m scripts.train_neural_model` |
| Inference | `configs/inference.toml` | `python -u -m fiveaichess.engines.capri_engine` |

Install the training extras in the active environment. For CPU-only
development with uv:

```bash
uv pip install --torch-backend cpu -e '.[training]'
```

On an NVIDIA machine with drivers installed, choose a compatible PyTorch
CUDA build. With uv you can use `uv pip install --torch-backend auto -e
'.[training]'`. Verify `python -c "import torch; print(torch.cuda.is_available())"`
before starting the CUDA experiment. For CPU neural inference only,
`uv pip install --torch-backend cpu -e '.[neural]'` is enough.

### Prepare a local Parquet subset

Put the existing Lichess Stockfish Normalized Parquet files under
`data/lichess-stockfish-normalized`, or pass a local Parquet file or directory.
Choose the source score convention only after checking it. The example uses
`white` and asks a local Stockfish executable to verify that choice on
decisive positions. If you have independently verified a side-to-move source,
set `--score-perspective side-to-move`. The output must be a new directory.

```bash
python -m scripts.preprocess_dataset --config configs/preprocessing.toml \
    --score-perspective white --verify-stockfish /usr/games/stockfish \
    --max-positions 100000
```

For already verified data, omit `--verify-stockfish`. The manifest preserves
source attribution, rejects unusable rows, and records the actual split
counts. Add `--source-revision REVISION` to identify a specific snapshot.
A small input may have too few distinct placements to populate every split.
Increase the sample or adjust `split_percentages` before training.

### Train, select and evaluate

```bash
# CPU training using the default FP32 Huber baseline on compact data
python -m scripts.train_neural_model --config configs/experiments/mlp-128-32.toml

# Override selected settings for a separate experiment
python -m scripts.train_neural_model --config configs/experiments/mlp-64-32.toml \
    --output data/capri_experiments/mlp-64-32-mse.pt --loss mse --epochs 3 --clip-cp 2000

# On the RTX 3060, decode compact batches on CUDA using FP16 for the MLP
python -m scripts.train_neural_model --config configs/experiments/rtx3060-fp16.toml

# After selecting a model, evaluate its held-out test split
python -m scripts.train_neural_model \
    --config data/capri_experiments/mlp-128-32.pt.toml \
    --test-checkpoint data/capri_experiments/mlp-128-32.pt
```

Widths, optimizer, learning rate, Huber delta, clipping, target scaling,
sample counts, batch size, workers, device and precision can all be set in
TOML. `clip_cp` is absent in the supplied baseline experiments, so clipping is
disabled. `--no-clip` clears a configured clip limit. Set
`early_stopping_patience` to a positive number of epochs to stop after that
many epochs without validation MAE improvement. With no `test_samples` cap,
final evaluation reads the whole test split. Log output and checkpoints
record the actual settings and counts.

To use the existing CSV workflow:

```bash
python -m scripts.prepare_training_data data/annotated.pgn data/capri_training
python -m scripts.train_neural_model --config configs/training.toml
```

### Run inference with a checkpoint and optional telemetry

```bash
python -u -m fiveaichess.engines.capri_engine --config configs/inference.toml \
    --evaluator neural --checkpoint data/capri_experiments/mlp-128-32.pt \
    --telemetry data/capri_search.jsonl
```

The checkpoint defines the weights, architecture, score scale and feature
version. To compare direct board encoders, use `--encoder bitboards` or
`--encoder piece-map`. The engine still accepts UCI commands over stdin and
emits UCI responses over stdout. `--no-telemetry` clears a log path from TOML.
The telemetry file is separate from the UCI stream.

## 7. Benchmark and test

Start with a small subset. The dataset benchmark uses the same retained
positions and labels for all formats, writes a report and a copy of the
effective per-format configurations, and measures the time and space costs
of each stage.

```bash
python -m scripts.benchmark_dataset data/bench-storage-cpu \
    --preprocessing-config configs/preprocessing.toml --score-perspective white \
    --max-positions 10000 --epochs 1 --train-samples 8000 --validation-samples 500

# On CUDA, compare the default device decoder with --decode-device cpu.
# To isolate transfer settings, compare --pin-memory --non-blocking with
# --no-pin-memory --no-non-blocking in a separate output directory.
python -m scripts.benchmark_dataset data/bench-storage-gpu \
    --preprocessing-config configs/preprocessing.toml --score-perspective white \
    --training-config configs/experiments/rtx3060-fp16.toml \
    --max-positions 1000000 --train-samples 850000 --validation-samples 45000 \
    --epochs 1 --project-positions 316000000
```

The benchmark commands assume White-relative scores have already been
verified for this copy of the dataset. `--project-positions` estimates
deployment storage from the measured subset. Its estimate depends on how
representative that subset is. Measure larger sets only after verifying the
pilot, and use a separate output directory for each run.

Supply an existing weight-only checkpoint and one or more trained
checkpoints to measure encoding, evaluation, search, and paired games:

```bash
python -m scripts.benchmark_engine data/bench-engine --config configs/inference.toml \
    --model legacy=data/legacy_capri.pt \
    --model trained=data/capri_experiments/mlp-128-32.pt \
    --depth 2 --movetime-ms 50 --max-plies 80

python -m unittest discover -s tests -v
```

Both search modes use the same opening positions and switch colors for every
pair. Use `--openings` with a text file containing one FEN per line to select
another opening suite. The output separates finished outcomes from games that
reach the ply cap. Run the tests with the training extra installed. CUDA
checks skip automatically when CUDA is unavailable.

## 8. Select and benchmark a CPU inference backend

The `backend` setting and `--backend` work with existing checkpoints.
For a portable sparse evaluator:

```bash
MODEL=data/hf-pilot/benchmark/packed/model.pt
python -u -m fiveaichess.engines.capri_engine \
    --evaluator neural --checkpoint "$MODEL" --backend sparse
```

Build the optional native library on Linux with GCC or Clang:

```bash
mkdir -p data/inference
c++ -std=c++17 -O3 -fPIC -shared native/capri_inference.cpp -o data/inference/libcapri.so
python -u -m fiveaichess.engines.capri_engine \
    --config configs/experiments/native-cpu-inference.toml --checkpoint "$MODEL"
```

`native-scalar` forces the scalar tail. `native` and `native-bitboards` use
AVX2 where available and otherwise use the scalar tail. The
`int8` and `int16` settings are experimental.

```bash
python -m scripts.benchmark_inference "$MODEL" data/inference/comparison \
    --native-library data/inference/libcapri.so --calls 10000 \
    --depth 2 --movetime-ms 10 --max-plies 80

CAPRI_TEST_NATIVE_LIBRARY="$PWD/data/inference/libcapri.so" \
    OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

Omit `--native-library` to benchmark only portable backends. Run the
benchmark with the training extra installed to collect process RSS.
The report and effective TOMLs record the checkpoint, settings and
openings. Use a fresh output directory for each run. Trials with larger
network widths or different CPU models require their own latency
measurements.

## 9. Search ablations and experiment runner

Run from the search worktree with its own virtual environment. Build the
optional native library as in section 8 and supply an existing checkpoint.

```bash
python -u -m fiveaichess.engines.capri_engine \
    --config configs/experiments/search-optimized.toml \
    --checkpoint data/capri_training/capri_mlp.pt --no-quiescence
```

The independent switches are `--transposition-table`,
`--tt-move-ordering`, `--quiescence`, `--mvv-lva`, `--killer-moves`,
and `--history-heuristic`, each with a matching `--no-…` option.
The TT-move switch can populate and use move hints without enabling bound
reuse. `--tt-entries` sets the table capacity. `--quiescence-depth` caps
tactical continuation from positions outside check.

Run a checkpoint-only experiment using the supplied example plan. The
runner always includes MaterialUtility. Set `stockfish` to a local
UCI executable to add it. Set `openings` to a text file with one FEN
per line, or use the built-in opening suite. All experiment paths are
relative to the worktree root unless given as absolute paths.

```bash
python -m scripts.run_experiments configs/experiments/search-tournament.toml data/search-run
```

Use one or more `[[training]]` entries to opt into training. Each names a
training TOML. An `[[engine]]` can select that job with `training = "my-run"`
in place of `checkpoint`. Training outputs go under the run directory.
Rerunning the same plan in the same directory resumes saved training
progress and reruns the benchmarks. The runner writes `report.json`,
a flattened `report.csv`, the effective inference TOMLs and the input plan
snapshot. For the standalone trainer, add `--save-progress` on the first
run, then add `--resume` to continue from its adjacent `.pt.progress`
file. Use `--epochs` to extend its epoch limit if desired.

## 10. Run the follow-up workflows in a separate checkout

Use a separate worktree and virtual environment on the training VM. Point the
TOML paths at existing models, original Parquet shards and a Stockfish binary.
Keep output paths under the new worktree or a separate experiment directory.

```bash
git fetch origin alec/search-optimization
git worktree add --detach ../capri-search-run FETCH_HEAD
cd ../capri-search-run
uv venv
uv pip install --python .venv/bin/python --torch-backend auto -e '.[training]'
make verify native
make test ARGS='-p test_search_optimization.py'
make integration
```

For search ablations, all available overnight models and native inference:

```bash
make experiments ARGS='configs/experiments/search-ablation.toml data/ablation'
make experiments ARGS='configs/experiments/overnight-comparison.toml data/comparison'
make inference ARGS='data/experiments/full-mlp-128-32.pt data/native-bench --native-library data/inference/libcapri.so --depth 3 --movetime-ms 100'
make report ARGS='data/comparison/report.json'
```

Set `workers` in the plan or use `--workers` to parallelize independent
matchups. For backend comparisons, give two or more `[[engine]]` variants the
same checkpoint and different inference TOMLs. Discovery globs skip absent
models with an explicit reason. A fixed depth can still be interrupted by
the engine safety deadline. Keep `adjudicate_claims` fixed across a comparison
and inspect the termination histogram before interpreting draw rates.
Set `search_instrumentation = true` in an inference config to collect timer
and cutoff telemetry during benchmark searches.

Warm start a new experiment, or resume its interrupted training:

```bash
make train ARGS='--config configs/experiments/warm-training.toml --data-dir data/capri-bitboards-full --warm-start data/experiments/full-mlp-128-32.pt --output data/experiments/warm-128-32.pt'
make train ARGS='--config data/experiments/warm-128-32.pt.toml --resume'
make evaluate ARGS='--config configs/experiments/full-heldout.toml --test-checkpoint data/experiments/warm-128-32.pt'
```

During a first-epoch interruption, use the same original command with
`--resume` once an epoch recovery file exists. With no completed epochs,
restart with the original command. The first successful run of each stage
leaves its recovery data in the selected output location.

Run learning in separate stages to inspect outputs, or run the entire cycle:

```bash
make self-play ARGS='configs/experiments/teacher-learning.toml data/learn-01'
make annotate ARGS='configs/experiments/teacher-learning.toml data/learn-01'
make dataset ARGS='configs/experiments/teacher-learning.toml data/learn-01'
make learn ARGS='configs/experiments/teacher-learning.toml data/learn-01'
make report ARGS='data/learn-01/comparison/report.json'
```

The `learn` target reuses completed games, annotations and dataset output.
It warm-starts or resumes the candidate and runs the acceptance tournament.
The generation and comparison opening suites are separate. Use a season of
distinct, balanced openings and more games for a strength decision. Set a
workspace storage budget and leave room for atomic staging. SQLite can
temporarily allocate a rollback journal. The Parquet overlay reads the
existing reference dataset in place.

## 11. Run the 512/128/64 Stockfish feedback experiment

Set up a separate worktree on the training VM and reuse the CUDA interpreter,
reference model and Parquet dataset from the existing project. Run these
commands for a fresh worktree:

```bash
cd "$HOME/ai-project"
git fetch origin alec/teacher-feedback
git worktree add --detach "$HOME/capri-feedback-run" FETCH_HEAD
cd "$HOME/capri-feedback-run"
mkdir -p data/experiments
ln -s "$HOME/ai-project/data/capri-bitboards-full" data/capri-bitboards-full
ln -s "$HOME/ai-project/data/experiments/overnight-512-128-64.pt" \
    data/experiments/overnight-512-128-64.pt
export PYTHON="$HOME/ai-project/.venv/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
make verify native
make integration
```

Set `PYTHON` to the path of the existing CUDA interpreter if its environment
has another name. If Stockfish lives elsewhere, update `second.uci`,
`teacher.executable` and `candidate.stockfish` in the experiment plan.

The initial plan plays 50 opening pairs from the standard position. Each
pair shares six seeded legal opening plies and reverses the colors. The
160-ply limit includes those six plies. Only Capri explores at 5%. Two CPU
workers generate games at 3,000 nodes per move, and two single-threaded
Stockfish workers annotate at depth 12. The separate evaluation suite
contains the standard position and 15 seeded positions with a different
seed. Stockfish plays at skill 5 during candidate evaluation, configurable
through `candidate.stockfish_skill`.

Run the entire workflow using the same output directory for recovery:

```bash
PLAN=configs/experiments/feedback-stockfish-512.toml
OUT=data/feedback-512
make learn ARGS="$PLAN $OUT"
make report ARGS="$OUT/comparison/report.json"
```

To run or inspect stages separately:

```bash
make self-play ARGS="$PLAN $OUT"
make annotate ARGS="$PLAN $OUT"
make dataset ARGS="$PLAN $OUT"
make feedback-train ARGS="$PLAN $OUT"
make feedback-evaluate ARGS="$PLAN $OUT"
make report ARGS="$OUT/comparison/report.json"
```

The PGN contains the played games and termination reasons. The SQLite file
retains trajectories and teacher labels. `dataset/manifest.json` reports
teacher rows, original rows and exclusions. To control the mixture by ratio,
replace `dataset.original_samples` with `dataset.original_per_teacher`.
The original plan adds up to 100,000 original training rows by reference.
A full duplicate scan reads the existing Parquet shards in bounded batches.

The trainer creates `candidate.pt` and its recovery state under the output
directory. `comparison/report.json` reports evaluation latency, search
depth, matches, terminations, and MAE/RMSE on the common held-out sample
(up to 100,000 test positions). `decision.json` records the acceptance gate.
A completed comparison is reused when the checkpoint and evaluation inputs
still match. Use a fresh output directory for changed experiment settings.
