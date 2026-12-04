"""Run named training jobs, CPU benchmarks and balanced engine tournaments."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import replace
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import re
from shutil import copyfile

import chess
import chess.engine

from fiveaichess.config import InferenceConfig, TrainingConfig, load_config, save_config, tomllib
from scripts.benchmark_engine import load_openings, play_pair, search, summarize
from scripts.benchmark_inference import make_variant, measurements, position_sample, timing
from scripts.train_neural_model import progress_path, train


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_keys(values, allowed, location):
    if not isinstance(values, dict) or values.keys() - set(allowed):
        raise ValueError(f"{location} contains invalid fields")


def named_rows(values, keys, section):
    if not isinstance(values, list):
        raise ValueError(f"{section} must be an array of tables")
    result = {}
    for value in values:
        validate_keys(value, ("name", *keys), section)
        name = value.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in result:
            raise ValueError(f"Expected a unique alphanumeric name in {section}")
        for key in keys:
            if key in value and (not isinstance(value[key], str) or not value[key].strip()):
                raise ValueError(f"Expected a non-empty string for {section}.{key}")
        result[name] = value
    return result


class StockfishPlayer:
    def __init__(self, process, stats):
        self.process = process
        self.stats = stats

    def calculate_move(self, board, constraints):
        depth = constraints.get("depth")
        movetime = constraints.get("movetime")
        result = self.process.play(
            board, chess.engine.Limit(depth=depth, time=movetime / 1000 if movetime else None),
            game=object(), info=chess.engine.INFO_BASIC,
        )
        self.stats.update(nodes=result.info.get("nodes", 0), depth=result.info.get("depth", 0),
                          reason="uci")
        return result.move


def write_report(output, report):
    flat = []

    def flatten(section, value, label=""):
        if isinstance(value, dict):
            for key, child in value.items():
                flatten(section, child, f"{label}.{key}" if label else key)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                flatten(section, child, f"{label}.{index}")
        else:
            flat.append((section, label, value))

    for section in ("training", "inference", "search", "matches"):
        flatten(section, report[section])
    with (output / "report.csv.tmp").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("section", "metric", "value"))
        writer.writerows(flat)
    (output / "report.csv.tmp").replace(output / "report.csv")
    (output / "report.json.tmp").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "report.json.tmp").replace(output / "report.json")


def run(plan, output):
    with plan.open("rb") as source:
        options = tomllib.load(source)
    validate_keys(options, ("training", "engine", "openings", "seed", "calls", "depth", "movetime_ms",
                            "max_plies", "stockfish"), "experiment")
    training = named_rows(options.get("training", []), ("config",), "training")
    engines = named_rows(options.get("engine", []), ("config", "training", "checkpoint"), "engine")
    if set(engines) & {"material", "stockfish"}:
        raise ValueError("material and stockfish are reserved engine names")
    if "stockfish" in options and (not isinstance(options["stockfish"], str) or not options["stockfish"]):
        raise ValueError("stockfish must name a local UCI executable")
    if "openings" in options and (not isinstance(options["openings"], str) or not options["openings"]):
        raise ValueError("openings must name a local suite")
    settings = {key: options.get(key, default) for key, default in
                (("seed", 42), ("calls", 1000), ("depth", 2), ("movetime_ms", 10), ("max_plies", 80))}
    if any(type(value) is not int or (key != "seed" and value < 1)
           for key, value in settings.items()):
        raise ValueError("Expected integer seed and positive benchmark limits")
    openings = load_openings(Path(options["openings"]) if "openings" in options else None)
    if any("config" not in job for job in training.values()):
        raise ValueError("Each training job requires a config")
    configs = {name: load_config(TrainingConfig, Path(job["config"])) for name, job in training.items()}
    for name, entry in engines.items():
        if "training" in entry and (entry["training"] not in training or "checkpoint" in entry):
            raise ValueError(f"Invalid training reference for engine {name}")

    checkpoints = {name: output / "training" / name / "model.pt" for name in configs}
    variants = {"material": InferenceConfig()}
    for name, entry in engines.items():
        checkpoint = checkpoints.get(entry.get("training"))
        if "checkpoint" in entry:
            checkpoint = Path(entry["checkpoint"])
        overrides = {"checkpoint": checkpoint, "evaluator": "neural"} if checkpoint is not None else {}
        config = load_config(InferenceConfig, Path(entry["config"]) if "config" in entry else None, overrides)
        variants[name] = replace(config, telemetry=None, search_debug=False)

    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "experiment.toml"
    if snapshot.exists() and snapshot.read_bytes() != plan.read_bytes():
        raise ValueError("Use a new output directory for a different experiment plan")
    if not snapshot.exists():
        copyfile(plan, snapshot)
    report = {"plan": options, "settings": settings, "platform": platform.platform(),
              "openings": [{"fen": board.root().fen(), "moves": [m.uci() for m in board.move_stack]}
                           for board in openings],
              "training": {}, "inference": {}, "search": {}, "matches": {}, "engines": {}}
    for name, config in configs.items():
        checkpoint = checkpoints[name]
        config = replace(config, output=checkpoint)
        report["training"][name] = train(config, resume=progress_path(checkpoint).is_file(),
                                         keep_progress=True)

    config_dir = output / "engines"
    config_dir.mkdir(exist_ok=True)
    boards, transitions = position_sample(settings["seed"])
    agents = {}
    for name, config in variants.items():
        save_config(config, config_dir / f"{name}.toml")
        agents[name] = make_variant(config)
        utility = agents[name][0].utility
        if config.evaluator == "neural":
            reference = [utility.predict_torch(board) for board in boards]
            report["inference"][name] = measurements(
                utility, boards, transitions, reference, settings["calls"],
            )
            report["engines"][name] = {"checkpoint": str(config.checkpoint_path),
                                       "sha256": fingerprint(config.checkpoint_path)}
        else:
            report["inference"][name] = {"evaluation": timing(utility.board_value, boards, settings["calls"])}

    with ExitStack() as stack:
        if "stockfish" in options:
            executable = Path(options["stockfish"]).resolve()
            process = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(executable)))
            process.configure({"Threads": 1, "Hash": 16})
            stats = {}
            agents["stockfish"] = StockfishPlayer(process, stats), stats
            report["engines"]["stockfish"] = {"id": process.id, "sha256": fingerprint(executable)}
            stack.callback(process.quit)

        limits = {"depth": {"depth": settings["depth"]},
                  "time": {"movetime": settings["movetime_ms"]}}
        for mode, limit in limits.items():
            report["search"][mode] = {
                name: summarize([search(agent, board, limit, state)[1] for board in openings])
                for name, (agent, state) in agents.items()
            }
            report["matches"][mode] = [
                play_pair(first, second, agents, openings, limit, settings["max_plies"])
                for first, second in combinations(agents, 2)
            ]
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        run(args.plan, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(args.output / "report.json")


if __name__ == "__main__":
    main()
