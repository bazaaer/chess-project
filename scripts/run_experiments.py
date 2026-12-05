"""Run named training jobs, CPU benchmarks and balanced engine tournaments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import replace
from glob import glob
from itertools import combinations
import json
import multiprocessing
import os
from pathlib import Path
import platform
import re
import subprocess
from shutil import copyfile

import chess
import chess.engine
import chess.pgn
import torch

from fiveaichess.config import InferenceConfig, load_config, save_config, tomllib
from scripts.benchmark_engine import load_openings, play_pair, search, summarize
from scripts.benchmark_inference import make_variant, measurements, position_sample, timing
from scripts.train_neural_model import (
    evaluate_test, file_hash, load_training_config, progress_path, train,
)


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
        nodes = constraints.get("nodes")
        result = self.process.play(
            board, chess.engine.Limit(depth=depth, nodes=nodes, time=movetime / 1000 if movetime else None),
            game=object(), info=chess.engine.INFO_BASIC | chess.engine.INFO_SCORE,
        )
        score = result.info.get("score")
        self.stats.update(nodes=result.info.get("nodes", 0), depth=result.info.get("depth", 0),
                          reason="uci", score_cp_white=score.white().score() if score else None)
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

    for section in ("training", "engines", "inference", "search", "matches", "skipped"):
        flatten(section, report[section])
    with (output / "report.csv.tmp").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("section", "metric", "value"))
        writer.writerows(flat)
    (output / "report.csv.tmp").replace(output / "report.csv")
    (output / "report.json.tmp").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "report.json.tmp").replace(output / "report.json")


def available_cpus():
    logical = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    logical = max(1, logical or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            logical = min(logical, max(1, int(quota) // int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return logical


def start_external(stack, executable, options):
    process = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(executable)))
    process.configure(options)
    stack.callback(process.quit)
    state = {}
    return (StockfishPlayer(process, state), state), process.id


def run_pair(job):
    pair, variants, stockfish, options, openings, limit, max_plies, adjudicate = job
    with ExitStack() as stack:
        agents = {}
        for name in pair:
            if name == "stockfish":
                agents[name], _ = start_external(stack, stockfish, options)
            else:
                agents[name] = make_variant(variants[name])
        return play_pair(*pair, agents, openings, limit, max_plies, claim_draw=adjudicate,
                         record_moves=True)


def write_pgn(output, matches, openings):
    with (output / "games.pgn.tmp").open("w", encoding="utf-8") as file:
        for mode, pairs in matches.items():
            for pair in pairs:
                for record in pair["games"]:
                    opening = openings[record["opening"]]
                    game = chess.pgn.Game()
                    game.setup(opening.root())
                    game.headers.update(Event=f"Capri {mode}", White=record["white"],
                                        Black=record["black"], Result=record["result"],
                                        Termination=record["termination"])
                    node = game
                    for move in opening.move_stack:
                        node = node.add_variation(move)
                    for uci in record["moves"]:
                        node = node.add_variation(chess.Move.from_uci(uci))
                    print(game, file=file, end="\n\n")
    (output / "games.pgn.tmp").replace(output / "games.pgn")


def run(plan, output, overrides=None):
    with plan.open("rb") as source:
        options = tomllib.load(source)
    options.update(overrides or {})
    validate_keys(options, ("training", "engine", "openings", "seed", "calls", "depth", "movetime_ms",
                            "max_plies", "stockfish", "stockfish_options", "nodes", "repeats",
                            "workers", "discover", "discovery_config", "heldout_config",
                            "skip_missing", "continue_on_error", "adjudicate_claims", "ablation_reference",
                            "tournaments", "skip_completed"), "experiment")
    training = named_rows(options.get("training", []), ("config",), "training")
    engines = named_rows(options.get("engine", []), ("config", "training", "checkpoint"), "engine")
    if set(engines) & {"material", "stockfish"}:
        raise ValueError("material and stockfish are reserved engine names")
    if "stockfish" in options and (not isinstance(options["stockfish"], str) or not options["stockfish"]):
        raise ValueError("stockfish must name a local UCI executable")
    if "openings" in options and (not isinstance(options["openings"], str) or not options["openings"]):
        raise ValueError("openings must name a local suite")
    settings = {key: options.get(key, default) for key, default in
                (("seed", 42), ("calls", 1000), ("depth", 2), ("movetime_ms", 10), ("max_plies", 80), ("workers", 1),
                 ("repeats", 1), ("nodes", 0))}
    if any(type(value) is not int or (key not in ("seed", "nodes") and value < 1) or (key == "nodes" and value < 0)
           for key, value in settings.items()):
        raise ValueError("Expected integer seed and positive benchmark limits")
    for key in ("skip_missing", "continue_on_error", "adjudicate_claims", "tournaments", "skip_completed"):
        if key in options and type(options[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("discovery_config", "heldout_config"):
        if key in options and (not isinstance(options[key], str) or not options[key]):
            raise ValueError(f"{key} must be a config path")
    openings = load_openings(Path(options["openings"]) if "openings" in options else None) * settings["repeats"]
    discovery = options.get("discover", [])
    if not isinstance(discovery, list) or any(not isinstance(item, str) for item in discovery):
        raise ValueError("discover must contain checkpoint glob patterns")
    skipped = {}
    discovered = set()
    for pattern in discovery:
        paths = sorted(glob(pattern))
        if not paths:
            skipped[pattern] = "no matching checkpoint"
        for path in paths:
            name = re.sub(r"[^a-zA-Z0-9_-]", "-", Path(path).stem)
            if name in engines or name in ("material", "stockfish"):
                skipped[path] = "duplicate engine name"
                continue
            engines[name] = {"checkpoint": path}
            if "discovery_config" in options:
                engines[name]["config"] = options["discovery_config"]
            discovered.add(name)
    if any("config" not in job for job in training.values()):
        raise ValueError("Each training job requires a config")
    configs = {name: load_training_config(Path(job["config"])) for name, job in training.items()}
    for name, entry in engines.items():
        if "training" in entry and (entry["training"] not in training or "checkpoint" in entry):
            raise ValueError(f"Invalid training reference for engine {name}")

    checkpoints = {name: output / "training" / name / "model.pt" for name in configs}
    variants = {"material": InferenceConfig()}
    for name, entry in engines.items():
        checkpoint = checkpoints.get(entry.get("training"))
        if "checkpoint" in entry:
            checkpoint = Path(entry["checkpoint"])
        engine_overrides = {"checkpoint": checkpoint, "evaluator": "neural"} if checkpoint is not None else {}
        config = load_config(InferenceConfig, Path(entry["config"]) if "config" in entry else None, engine_overrides)
        if config.evaluator == "neural" and "training" not in entry and not config.checkpoint_path.is_file():
            if options.get("skip_missing", True):
                skipped[name] = f"missing {config.checkpoint_path}"
                continue
            raise FileNotFoundError(config.checkpoint_path)
        variants[name] = replace(config, telemetry=None, search_debug=False)

    if options.get("ablation_reference"):
        reference = options["ablation_reference"]
        if not isinstance(reference, str) or reference not in variants:
            raise ValueError("ablation_reference must name an available engine")
        config = variants[reference]
        defaults = dict.fromkeys(("transposition_table", "tt_move_ordering", "pv_ordering",
                                 "promotion_ordering", "mvv_lva", "killer_moves",
                                 "history_heuristic", "quiescence"), False)
        ordering = {key: key not in ("transposition_table", "quiescence") for key in defaults}
        for suffix, changes in (("original", {}), ("tt", {"transposition_table": True}),
                                ("ordering", ordering), ("quiescence", {"quiescence": True}),
                                ("combined", dict.fromkeys(defaults, True))):
            name = f"ablation-{suffix}"
            if name in variants:
                raise ValueError(f"{name} is reserved for an ablation")
            variants[name] = replace(config, **(defaults | changes))

    if settings["movetime_ms"] > 1000 * min(config.time_budget_seconds for config in variants.values()):
        raise ValueError("movetime_ms exceeds an engine's configured hard time budget")
    stockfish = Path(options["stockfish"]).resolve() if "stockfish" in options else None
    if stockfish and not stockfish.is_file() and options.get("skip_missing", True):
        skipped["stockfish"] = f"missing {stockfish}"
        stockfish = None
    external = options.get("stockfish_options", {})
    if not isinstance(external, dict) or type(external.get("Threads", 1)) is not int or external.get("Threads", 1) < 1:
        raise ValueError("stockfish_options must be a table with a positive Threads setting")
    stockfish_options = {"Threads": 1, "Hash": 16, **external}
    cpu_budget = available_cpus()
    max_threads = max([stockfish_options["Threads"] if stockfish else 1,
                       *(config.cpu_threads for config in variants.values())])
    benchmark_workers = settings["workers"] if options.get("tournaments", True) else 1
    if benchmark_workers * max_threads > cpu_budget:
        raise ValueError(f"{benchmark_workers} workers × {max_threads} threads exceeds {cpu_budget} CPUs")
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "experiment.toml"
    if snapshot.exists() and snapshot.read_bytes() != plan.read_bytes():
        raise ValueError("Use a new output directory for a different experiment plan")
    if not snapshot.exists():
        copyfile(plan, snapshot)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    cpu = Path("/proc/cpuinfo")
    hardware = next((line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines()
                     if line.startswith("model name")), None) if cpu.is_file() else platform.processor()
    report = {"plan": options, "settings": settings, "platform": platform.platform(),
              "git_commit": git.stdout.strip() if git.returncode == 0 else None,
              "cpu": hardware, "available_cpus": cpu_budget,
              "skipped": skipped,
              "openings": [{"fen": board.root().fen(), "moves": [m.uci() for m in board.move_stack]}
                           for board in openings],
              "training": {}, "inference": {}, "search": {}, "matches": {}, "engines": {}}
    for name, config in configs.items():
        checkpoint = checkpoints[name]
        config = replace(config, output=checkpoint)
        try:
            progress = progress_path(checkpoint)
            report["training"][name] = train(
                config, resume=progress.is_file(), keep_progress=True,
                skip_completed=options.get("skip_completed", True),
            )
        except Exception as exc:
            if not options.get("continue_on_error", False):
                raise
            skipped[name] = f"training failed: {exc}"

    config_dir = output / "engines"
    config_dir.mkdir(exist_ok=True)
    boards, transitions = position_sample(settings["seed"])
    heldout = load_training_config(Path(options["heldout_config"])) if "heldout_config" in options else None
    agents = {}
    for name, config in variants.items():
        save_config(config, config_dir / f"{name}.toml")
        if name in engines and engines[name].get("training") in skipped:
            skipped[name] = "source training failed"
            continue
        try:
            agents[name] = make_variant(config)
        except Exception as exc:
            if name not in discovered and not options.get("continue_on_error", False):
                raise
            skipped[name] = f"could not load engine: {exc}"
            continue
        utility = agents[name][0].utility
        if config.evaluator == "neural":
            reference = [utility.predict_torch(board) for board in boards]
            report["inference"][name] = measurements(
                utility, boards, transitions, reference, settings["calls"],
            )
            report["engines"][name] = {"checkpoint": str(config.checkpoint_path),
                                       "sha256": file_hash(config.checkpoint_path),
                                       "bytes": config.checkpoint_path.stat().st_size,
                                       "parameters": sum(p.numel() for p in utility.model.parameters())}
            raw = torch.load(config.checkpoint_path, map_location="cpu", weights_only=True)
            if raw.get("validation_metrics"):
                report["engines"][name]["validation"] = raw["validation_metrics"]
            del raw
            if heldout is not None:
                report["engines"][name]["test"] = evaluate_test(heldout, config.checkpoint_path)
        else:
            report["inference"][name] = {"evaluation": timing(utility.board_value, boards, settings["calls"])}

    limits = {"depth": {"depth": settings["depth"]}, "time": {"movetime": settings["movetime_ms"]}}
    if settings["nodes"]:
        limits["nodes"] = {"nodes": settings["nodes"]}
    adjudicate = options.get("adjudicate_claims", True)

    with ExitStack() as stack:
        if stockfish is not None:
            agents["stockfish"], engine_id = start_external(stack, stockfish, stockfish_options)
            report["engines"]["stockfish"] = {"id": engine_id, "sha256": file_hash(stockfish)}
        for mode, limit in limits.items():
            report["search"][mode] = {
                name: summarize([search(agent, board, limit, state)[1] for board in openings])
                for name, (agent, state) in agents.items()
            }
        pairs = list(combinations(agents, 2)) if options.get("tournaments", True) else []
        if benchmark_workers == 1:
            for mode, limit in limits.items():
                report["matches"][mode] = [
                    play_pair(*pair, agents, openings, limit, settings["max_plies"],
                              claim_draw=adjudicate, record_moves=True) for pair in pairs
                ]

    if benchmark_workers > 1:
        with ProcessPoolExecutor(settings["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            for mode, limit in limits.items():
                jobs = [(pair, variants, stockfish, stockfish_options, openings, limit,
                         settings["max_plies"], adjudicate) for pair in pairs]
                report["matches"][mode] = list(pool.map(run_pair, jobs))
    write_pgn(output, report["matches"], openings)
    write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    try:
        report = run(args.plan, args.output, {"workers": args.workers} if args.workers is not None else None)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for mode, matches in report["matches"].items():
        print(f"{mode}: {sum(match['game_count'] for match in matches)} games")
    print(f"{len(report['skipped'])} skipped. {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
