# Run Capri

Start in the repository root, where `pyproject.toml` is located. Use Bash on Linux and PowerShell on Windows.

## Final Capri

### Prepare the training VM worktree

From the repository at `~/ai-project`, create a separate worktree and link the
two trained checkpoints. The launcher defaults to the existing shared
interpreter at `~/ai-project/.venv/bin/python`. Model files remain at their
original locations. Production inference needs the checkpoints and a
native build, so this setup leaves the training dataset in place.

```bash
cd "$HOME/ai-project"
git fetch origin alec/final-consolidation
git worktree add --detach "$HOME/capri-final-run" FETCH_HEAD
cd "$HOME/capri-final-run"

mkdir -p data/feedback-512 data/experiments
test -r "$HOME/capri-feedback-run/data/feedback-512/candidate.pt"
test -r "$HOME/ai-project/data/experiments/overnight-512-128-64.pt"
ln -s "$HOME/capri-feedback-run/data/feedback-512/candidate.pt" data/feedback-512/candidate.pt
ln -s "$HOME/ai-project/data/experiments/overnight-512-128-64.pt" \
    data/experiments/overnight-512-128-64.pt

export PYTHON="$HOME/ai-project/.venv/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
make verify native
make integration
```

If the original checkpoint has been stored elsewhere, use its actual path as
the link source. Use `PYTHON=/path/to/python make capri` to select another
existing interpreter. A missing selected checkpoint or incompatible
architecture produces a startup error. The final configuration expects
the 781 → 512 → 128 → 64 → 1 network with ReLU and 474,369 parameters.

### Start the candidate or explicitly select the reference

```bash
make capri
make capri ARGS='--checkpoint data/experiments/overnight-512-128-64.pt'
make capri ARGS='--time-budget-seconds 0.1'
```

The first command launches the candidate. Run the alternatives separately
after exiting the engine with `quit`. The same optimized search and native
backend serve both checkpoints. The default hard ceiling is five seconds
per move. A smaller requested move time further restricts that ceiling.

In a running UCI session enter these lines one at a time. Wait for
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
quit
```

`depth` counts plies in the main search and `nodes` also counts
quiescence visits. `movetime` uses milliseconds. All remain subject to
the hard time ceiling. A terminal position returns `bestmove 0000`.
Use standard start plus played moves if you want the engine to see
earlier repetitions. A valid standalone FEN supplies the position and
halfmove clock at game start.

### Play against Stockfish

On Linux, point the `stockfish` setting in
`configs/experiments/final-stockfish.toml` at the local binary if it differs
from `/usr/games/stockfish`. The example runner plays from the standard
position with swapped colors at depth 2 and 100 ms. Its report includes
Stockfish Skill Level 0 and MaterialUtility as an additional baseline.

```bash
make experiments ARGS='configs/experiments/final-stockfish.toml data/final-stockfish'
make report ARGS='data/final-stockfish/report.json'
```

### Register the final engine in En Croissant on Linux

1. On the machine running En Croissant, complete the worktree setup and use
   `printf 'uci\nisready\nquit\n' | ./scripts/capri-uci.sh` to verify the launcher.
   It resolves the checkout from its own location, including when started
   with a different working directory.
2. Run En Croissant once and close it. Print the absolute launcher path
   with `realpath scripts/capri-uci.sh`.
3. Open `~/.local/share/org.encroissant.app/engines/engines.json`. Append the
   object below to the existing JSON array and replace its path with the
   one printed above. If you have no existing engines file, put the object
   in a JSON array with square brackets. Keep a comma between existing
   objects and the new entry.

```json
{
  "type": "local",
  "id": "461cb863-68d6-46dd-9285-f89e842f8292",
  "name": "Capri Final",
  "version": "1.0",
  "path": "/home/USER/capri-final-run/scripts/capri-uci.sh",
  "loaded": true,
  "settings": []
}
```

4. Restart En Croissant and choose **Capri Final** for analysis or as a
   player in a new game. For a match, add the Stockfish executable as a
   second local engine and assign one engine to each color. Set the game
   clock in the GUI. A GUI running on a separate machine needs its own
   executable path and runtime access to the checkpoints. To host the
   reference as a second engine, create an executable wrapper calling
   the same absolute launcher with
   `--checkpoint data/experiments/overnight-512-128-64.pt` and give that
   wrapper a different JSON name and UUID.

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
