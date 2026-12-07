#!/bin/sh
# Launch from the repository root so UCI clients resolve TOML and data paths.
set -eu
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$project_dir"

interpreter=${PYTHON:-}
if [ -z "$interpreter" ]; then
    if [ -x "$project_dir/.venv/bin/python" ]; then
        interpreter="$project_dir/.venv/bin/python"
    else
        interpreter=python3
    fi
fi
if ! command -v "$interpreter" >/dev/null 2>&1; then
    printf '%s\n' "Capri Python unavailable at $interpreter. Set PYTHON to the existing interpreter." >&2
    exit 1
fi

exec "$interpreter" -u -m fiveaichess.engines.capri_engine --config configs/capri-final.toml "$@"
