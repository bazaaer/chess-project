"""Collect compact metadata from existing VM artifacts for the submission."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fiveaichess.config import tomllib
from scripts.package_submission import file_hash


TRAINING = ("hidden_widths", "activation", "device", "precision", "optimizer", "learning_rate",
            "scheduler", "scheduler_period", "scheduler_patience", "min_learning_rate", "batch_size",
            "epochs", "train_samples", "validation_samples", "test_samples", "workers", "threads",
            "seed", "loss", "huber_delta", "target_scale_cp", "clip_cp", "early_stopping_patience",
            "decode_device", "pin_memory", "non_blocking")
BENCHMARK = ("backend", "encoder", "device", "cpu_threads", "time_budget_seconds",
             "adaptive_stopping", "soft_time_fraction", "stable_transitions", "stable_score_change_cp",
             "transposition_table", "tt_entries", "tt_memory_mib", "tt_move_ordering",
             "quiescence", "quiescence_depth", "quiescence_evasions", "quiescence_nodes",
             "mvv_lva", "killer_moves", "history_heuristic", "pv_ordering", "promotion_ordering",
             "claim_draws", "depth", "movetime_ms", "nodes", "workers", "repeats", "seed", "max_plies", "calls")
STOCKFISH = ("Threads", "Hash", "Skill Level", "UCI_LimitStrength", "UCI_Elo")


def select(value, keys):
    return {key: value[key] for key in keys if key in value}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config(path, keys):
    with path.open("rb") as file:
        document = tomllib.load(file)
    summary = select(document, keys)
    if "stockfish_options" in document:
        summary["stockfish_options"] = select(document["stockfish_options"], STOCKFISH)
    if "openings" in document:
        summary["opening_file"] = Path(document["openings"]).name
    return summary


def training_metrics(document):
    metrics = select(document, ("best_epoch", "training_seconds", "train_positions_per_second",
                                "sha256", "reference_sha256"))
    metrics["best_validation"] = select(document.get("best_validation", {}), ("positions", "mae_cp", "rmse_cp"))
    if isinstance(document.get("epochs"), list):
        metrics["completed_epochs"] = len(document["epochs"])
    return metrics


def manifest(path):
    document = read_json(path)
    summary = select(document, ("format", "compression", "seed", "score_perspective",
                                "content_sha256", "rows", "rejected"))
    summary["shards_per_split"] = {name: len(shards) for name, shards in document.get("shards", {}).items()}
    if "overlay" in document:
        summary["overlay"] = select(document["overlay"], ("reference_sha256", "original_train_rows",
                                                          "teacher_train_rows", "original_per_teacher", "rejected"))
    return summary


def tournament(path):
    document = read_json(path)
    summary = {
        **select(document, ("git_commit", "cpu", "available_cpus")),
        "settings": select(document.get("settings", {}), BENCHMARK),
        "comparisons": {
            mode: [select(pair, ("variants", "game_count", "outcomes", "finished_score_percentage", "termination_counts"))
                   for pair in pairs] for mode, pairs in document.get("matches", {}).items()
        },
        "engines": {name: select(entry, ("sha256", "id")) |
                    ({"test": select(entry["test"], ("positions", "mae_cp", "rmse_cp"))} if "test" in entry else {})
                    for name, entry in document.get("engines", {}).items()},
    }
    if "openings" in document:
        opening_bytes = json.dumps(document["openings"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        summary["opening_entries"] = len(document["openings"])
        summary["openings_sha256"] = hashlib.sha256(opening_bytes).hexdigest()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "training-config", "training-summary", "manifest",
                 "tournament-summary", "benchmark-config"):
        parser.add_argument(f"--{name}", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("evidence/local/vm-artifacts.json"))
    args = parser.parse_args()
    try:
        summary = {
            "source": "Local VM artifacts provided to the collector",
            "checkpoints": [{"file": p.name, "bytes": p.stat().st_size, "sha256": file_hash(p)}
                            for p in args.checkpoint],
            "training_configs": [{"file": p.name, **config(p, TRAINING)} for p in args.training_config],
            "training_summaries": [{"file": p.name, **training_metrics(read_json(p))}
                                   for p in args.training_summary],
            "dataset_manifests": [{"file": p.name, **manifest(p)} for p in args.manifest],
            "tournament_summaries": [{"file": p.name, **tournament(p)} for p in args.tournament_summary],
            "benchmark_configs": [{"file": p.name, **config(p, BENCHMARK)} for p in args.benchmark_config],
        }
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / args.output.name
        stage.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
