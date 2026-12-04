# Run Capri and the example engine

Start in the repository root, where `pyproject.toml` is located. Use Bash on Linux and PowerShell on Windows.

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
