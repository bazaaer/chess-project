"""Measure single-position CPU evaluators and pair each one with PyTorch."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import random
from time import perf_counter_ns

import chess
import numpy as np
import torch

from fiveaichess.config import INFERENCE_BACKENDS, InferenceConfig, load_config, save_config
from fiveaichess.engines.capri_engine import make_agent
from fiveaichess.neural.measure import Measurements
from scripts.benchmark_engine import load_openings, play_pair, search, summarize


def position_sample(seed, count=128):
    rng = random.Random(seed)
    board = chess.Board()
    boards = []
    transitions = []
    while len(boards) < count:
        if board.is_game_over():
            board.reset()
        move = rng.choice(list(board.legal_moves))
        transitions.append((board.copy(stack=False), move))
        board.push(move)
        boards.append(board.copy(stack=False))
    return boards, transitions


def timing(function, cases, calls):
    for case in cases:
        function(case)
    samples = np.empty(calls)
    for index in range(calls):
        case = cases[index % len(cases)]
        start = perf_counter_ns()
        function(case)
        samples[index] = perf_counter_ns() - start
    return statistics(samples)


def statistics(samples):
    median, p95, p99 = np.percentile(samples, (50, 95, 99)) / 1000
    return {"mean_us": float(samples.mean() / 1000), "median_us": float(median),
            "p95_us": float(p95), "p99_us": float(p99),
            "per_second": float(1e9 / samples.mean()), "calls": len(samples)}


def paired_timing(push, pop, cases, calls, *, time_first):
    samples = np.empty(calls)
    for index in range(calls):
        case = cases[index % len(cases)]
        start = perf_counter_ns()
        push(case)
        middle = perf_counter_ns()
        pop(case)
        finish = perf_counter_ns()
        samples[index] = middle - start if time_first else finish - middle
    return statistics(samples)


def measurements(utility, boards, transitions, reference, calls):
    cpu = utility.cpu
    prepare = cpu.prepare if cpu else utility.encode
    forward = cpu.forward if cpu else utility.model
    actual = [utility.predict(board) for board in boards]
    errors = (np.array(actual) - reference) * utility.target_scale_cp
    result = {
        "raw_mae_cp": float(np.abs(errors).mean()),
        "raw_max_error_cp": float(np.abs(errors).max()),
        "rounded_disagreements": sum(utility.to_score(a) != utility.to_score(b)
                                     for a, b in zip(actual, reference)),
    }
    with torch.inference_mode(), Measurements() as resource:
        result["evaluation"] = timing(utility.board_value, boards, calls)
        result["encoding"] = timing(prepare, boards, calls)
        # Work buffers are reused within a call. Snapshot them across inputs.
        if utility.backend == "numpy":
            encoded = [prepare(board).copy() for board in boards]
        elif utility.backend in ("native", "native-scalar"):
            # Native indices live in backend scratch space. Separate preparation
            # from the tail on a fixed board to avoid timing copies.
            encoded = [prepare(boards[0])]
        else:
            encoded = [prepare(board) for board in boards]
        result["forward"] = timing(forward, encoded, calls)
        if hasattr(cpu, "avx2"):
            result["avx2_active"] = bool(cpu.avx2)
        if utility.backend == "incremental" or utility.backend.startswith("native-incremental"):
            sessions = [(utility.start_search(board), move) for board, move in transitions]

            def update(case):
                session, move = case
                session.push(move)
                session.pop()

            def edge(case):
                session, move = case
                session.push(move)
                try:
                    return session.evaluate(None)
                finally:
                    session.pop()

            predictions = np.asarray([edge(case) for case in sessions])
            rounded = np.asarray([utility.to_score(value) for value in reference])
            result["incremental_max_rounded_error_cp"] = int(np.abs(predictions - rounded).max())
            result["update_and_restore"] = timing(update, sessions, calls)
            def push_only(case):
                session, move = case
                session.push(move)

            def pop_only(case):
                case[0].pop()

            result["update"] = paired_timing(push_only, pop_only, sessions, calls, time_first=True)
            result["restore"] = paired_timing(push_only, pop_only, sessions, calls, time_first=False)
            result["update_evaluate_restore"] = timing(edge, sessions, calls)
            for session, move in sessions:
                session.push(move)
            result["cached_evaluation"] = timing(lambda case: case[0].evaluate(None), sessions, calls)
            for session, _ in sessions:
                session.pop()
    result["resources"] = resource.report
    return result


def make_variant(config):
    state = {}

    def record(event):
        if event["event"] == "stop":
            state.update(event)

    return make_agent(config, record), state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--openings", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calls", type=int, default=3000)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--movetime-ms", type=int, default=10)
    parser.add_argument("--max-plies", type=int, default=100)
    args = parser.parse_args()
    if min(args.calls, args.depth, args.movetime_ms, args.max_plies) < 1:
        parser.error("Calls and search limits must be positive")

    config = load_config(InferenceConfig, args.config)
    library = args.native_library or config.native_library
    variants = {"torch": ("torch", "piece-map"), "torch-bitboards": ("torch", "bitboards")}
    variants.update({backend: (backend, "bitboards") for backend in INFERENCE_BACKENDS
                     if backend != "torch" and (library or not backend.startswith("native"))})
    boards, transitions = position_sample(args.seed)
    openings = load_openings(args.openings)
    args.output.mkdir(parents=True, exist_ok=False)
    agents = {}
    report = {
        "python": platform.python_version(), "machine": platform.machine(), "torch": str(torch.__version__),
        "numpy": np.__version__, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "seed": args.seed, "positions": [board.fen() for board in boards],
        "openings": [board.fen() for board in openings], "max_plies": args.max_plies,
        "evaluators": {}, "search": {}, "matches": {},
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        report["cpu"] = next((line.split(":", 1)[1].strip()
                              for line in cpuinfo.read_text().splitlines() if line.startswith("model name")),
                             platform.processor())
    for name, (backend, encoder) in variants.items():
        effective = replace(config, evaluator="neural", checkpoint=args.checkpoint,
                            backend=backend, encoder=encoder, native_library=library,
                            telemetry=None, search_debug=False)
        save_config(effective, args.output / f"{name}.toml")
        agents[name] = make_variant(effective)
        if name == "torch":
            reference = np.array([agents[name][0].utility.predict(board) for board in boards])
        report["evaluators"][name] = measurements(
            agents[name][0].utility, boards, transitions, reference, args.calls)
        print(name, report["evaluators"][name]["evaluation"], flush=True)

    for name, limit in (("depth", {"depth": args.depth}), ("time", {"movetime": args.movetime_ms})):
        report["search"][name] = {
            label: summarize([search(agent, board, limit, state)[1] for board in openings])
            for label, (agent, state) in agents.items()
        }
        report["matches"][name] = [play_pair("torch", label, agents, openings, limit, args.max_plies)
                                   for label in agents if label != "torch"]
    report["limits"] = {"depth": args.depth, "movetime_ms": args.movetime_ms}
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
