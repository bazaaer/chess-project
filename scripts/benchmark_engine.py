"""Compare Capri evaluator latency, search and color-balanced games."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
import json
import os
from pathlib import Path
from math import log10
from random import Random
import platform
import re
from time import perf_counter

import chess

from fiveaichess.config import InferenceConfig, load_config, save_config
from fiveaichess.engines.capri_engine import make_agent


DEFAULT_OPENINGS = (
    (),
    ("e2e4", "e7e5", "g1f3", "b8c6"),
    ("d2d4", "d7d5", "c2c4", "e7e6"),
    ("c2c4", "e7e5", "b1c3", "g8f6"),
)


def load_openings(path):
    if path is None:
        openings = []
        for moves in DEFAULT_OPENINGS:
            board = chess.Board()
            for move in moves:
                board.push_uci(move)
            openings.append(board)
    else:
        openings = [chess.Board(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
    if not openings or any(not board.is_valid() or board.is_game_over() for board in openings):
        raise ValueError("Need at least one valid, nonterminal opening")
    return openings


def latency(measure, examples, count):
    for example in examples:
        measure(example)
    start = perf_counter()
    for index in range(count):
        measure(examples[index % len(examples)])
    elapsed = perf_counter() - start
    return {"mean_us": elapsed * 1_000_000 / count, "per_second": count / elapsed, "calls": count}


def measure_evaluation(agent, boards, count):
    utility = agent.utility
    results = {"evaluation": latency(utility.board_value, boards, count)}
    cpu = getattr(utility, "cpu", None)
    if cpu is not None:
        results["encoding"] = latency(cpu.prepare, boards, count)
        results["forward"] = latency(cpu.forward, [cpu.prepare(boards[0])], count)
    elif hasattr(utility, "model"):
        import torch

        from fiveaichess.neural.encoding import encode_board, encode_board_bitboards

        inputs = [utility.encode(board) for board in boards]
        with torch.inference_mode():
            results["piece_map_encoding"] = latency(encode_board, boards, count)
            results["bitboard_encoding"] = latency(encode_board_bitboards, boards, count)
            results["forward"] = latency(utility.model, inputs, count)
    return results


def search(agent, board, constraints, state):
    state.clear()
    start = perf_counter()
    move = agent.calculate_move(board, constraints)
    elapsed = perf_counter() - start
    return move, {"nodes": state["nodes"], "depth": state["depth"], "seconds": elapsed,
                  "stop_reason": state["reason"], "tt_hits": state.get("tt_hits", 0),
                  "qnodes": state.get("qnodes", 0), "main_nodes": state.get("main_nodes", state["nodes"]),
                  "tt_probes": state.get("tt_probes", 0),
                  "effective_branching_factor": state.get("effective_branching_factor"),
                  "beta_cutoffs": state.get("beta_cutoffs", 0),
                  "first_move_cutoffs": state.get("first_move_cutoffs", 0),
                  "evaluation_seconds": state.get("evaluation_seconds", 0.0),
                  "ordering_seconds": state.get("ordering_seconds", 0.0)}


def summarize(searches):
    count = len(searches)
    seconds = sum(record["seconds"] for record in searches)
    nodes = sum(record["nodes"] for record in searches)
    cutoffs = sum(record["beta_cutoffs"] for record in searches)
    probes = sum(record["tt_probes"] for record in searches)
    branching = [record["effective_branching_factor"] for record in searches
                 if record["effective_branching_factor"] is not None]
    return {"searches": count, "nodes": nodes, "nodes_per_second": nodes / seconds if seconds else None,
            "mean_depth": sum(record["depth"] for record in searches) / count if count else None,
            "mean_move_seconds": seconds / count if count else None,
            "first_move_cutoff_rate": sum(record["first_move_cutoffs"] for record in searches) / cutoffs
            if cutoffs else None,
            "tt_useful_hit_rate": sum(record["tt_hits"] for record in searches) / probes if probes else None,
            "mean_effective_branching_factor": sum(branching) / len(branching) if branching else None,
            **{metric: sum(record[metric] for record in searches) for metric in
               ("tt_hits", "tt_probes", "qnodes", "main_nodes", "beta_cutoffs", "first_move_cutoffs",
                "evaluation_seconds", "ordering_seconds")},
            "max_depth": max((record["depth"] for record in searches), default=None),
            "stop_reasons": dict(Counter(record["stop_reason"] for record in searches))}


def play_pair(first, second, variant_agents, openings, constraints, max_plies, *,
              claim_draw=True, record_moves=False):
    games = []
    results = {label: Counter(win=0, draw=0, loss=0, unfinished=0) for label in (first, second)}
    samples = {first: [], second: []}
    for index, opening in enumerate(openings):
        for white, black in ((first, second), (second, first)):
            board = opening.copy()
            plies = 0
            moves = []
            for _ in range(max_plies):
                if board.is_game_over(claim_draw=claim_draw):
                    break
                label = white if board.turn else black
                agent, state = variant_agents[label]
                move, stats = search(agent, board, constraints, state)
                samples[label].append(stats)
                if record_moves:
                    moves.append(move.uci())
                board.push(move)
                plies += 1
            outcome = board.outcome(claim_draw=claim_draw)
            if outcome is None:
                results[white]["unfinished"] += 1
                results[black]["unfinished"] += 1
            elif outcome.winner is None:
                results[white]["draw"] += 1
                results[black]["draw"] += 1
            else:
                winner, loser = (white, black) if outcome.winner else (black, white)
                results[winner]["win"] += 1
                results[loser]["loss"] += 1
            games.append({"opening": index, "white": white, "black": black, "plies": plies,
                          "result": outcome.result() if outcome else "*",
                          "termination": outcome.termination.name if outcome else "ply_cap",
                          **({"moves": moves} if record_moves else {})})
    return {
        "variants": [first, second], "games": games, "outcomes": results,
        "game_count": len(games),
        "termination_counts": dict(Counter(game["termination"] for game in games)),
        "finished_score_percentage": {label: (100 * (counts["win"] + counts["draw"] * 0.5)
            / (len(games) - counts["unfinished"]) if counts["unfinished"] != len(games) else None)
            for label, counts in results.items()},
        "paired_elo": paired_elo(games, first, openings),
        "outcome_rates": {label: {key: count / len(games) for key, count in counts.items()}
                          for label, counts in results.items()},
        "search": {label: summarize(samples[label]) for label in (first, second)},
    }


def paired_elo(games, label, openings):
    groups = defaultdict(list)
    for game in games:
        if game["result"] == "*":
            return None
        score = 0.5 if game["result"] == "1/2-1/2" else float(
            (game["result"] == "1-0") == (game["white"] == label))
        groups[openings[game["opening"]].fen()].append(score)
    # Bootstrap the distinct opening blocks, including both colors and repeats.
    if len(groups) < 30:
        return None
    samples = [sum(block) / len(block) for block in groups.values()]
    score = sum(samples) / len(samples)
    if not 0 < score < 1:
        return None
    rng = Random(42)
    distribution = sorted(sum(rng.choices(samples, k=len(samples))) / len(samples)
                          for _ in range(1200))
    low, high = distribution[30], distribution[1169]
    if not 0 < low <= high < 1:
        return None

    def elo(points):
        return 400 * log10(points / (1 - points))

    return {"variant": label, "estimate": elo(score), "interval_95": [elo(low), elo(high)],
            "distinct_openings": len(groups)}


def benchmark(config, models, openings, output, limits, calls, max_plies):
    baseline = replace(config, evaluator="material", checkpoint=None, telemetry=None, search_debug=False)
    variants = {"material": baseline}
    if config.evaluator == "neural":
        variants["configured"] = replace(config, checkpoint=config.checkpoint_path,
                                         telemetry=None, search_debug=False)
    for model in models:
        label, separator, path = model.partition("=")
        if (not separator or not path or not re.fullmatch(r"[A-Za-z0-9_-]+", label)
                or label in variants):
            raise ValueError(f"Expected a unique LABEL=CHECKPOINT, got {model!r}")
        variants[label] = replace(baseline, evaluator="neural", checkpoint=Path(path))

    def record_stop(state):
        def capture(event):
            if event["event"] == "stop":
                state.update(event)
        return capture

    agents = {}
    for label, variant in variants.items():
        state = {}
        agents[label] = make_agent(variant, record_stop(state)), state

    output.mkdir(parents=True, exist_ok=False)
    for label, variant in variants.items():
        save_config(variant, output / f"{label}.toml")
    report = {
        "machine": {"python": platform.python_version(), "platform": platform.platform(),
                    "cpu_count": os.cpu_count()},
        "openings": [{"fen": board.root().fen(), "moves": [move.uci() for move in board.move_stack]}
                     for board in openings],
        "max_game_plies": max_plies, "search_limits": limits, "latency_calls": calls,
        "search_instrumentation": "In-memory search events with JSONL writing disabled",
        "evaluators": {label: measure_evaluation(agent, openings, calls)
                       for label, (agent, _) in agents.items()},
        "positions": {}, "matches": {},
    }
    for mode, constraints in limits.items():
        report["positions"][mode] = {
            label: summarize([search(agent, board, constraints, state)[1] for board in openings])
            for label, (agent, state) in agents.items()
        }
        report["matches"][mode] = [
            play_pair(first, second, agents, openings, constraints, max_plies)
            for first, second in combinations(agents, 2)
        ]
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, help="Shared CPU inference and search parameters")
    parser.add_argument("--model", action="append", default=[], metavar="LABEL=CHECKPOINT")
    parser.add_argument("--openings", type=Path, help="Optional text file with one opening FEN per line")
    parser.add_argument("--depth", type=int)
    parser.add_argument("--movetime-ms", type=int)
    parser.add_argument("--latency-calls", type=int, default=3000)
    parser.add_argument("--max-plies", type=int, default=160)
    args = parser.parse_args()
    limits = {}
    if args.depth is not None:
        limits["depth"] = {"depth": args.depth}
    if args.movetime_ms is not None:
        limits["movetime"] = {"movetime": args.movetime_ms}
    if not limits:
        limits["depth"] = {"depth": 2}
    if min([args.latency_calls, args.max_plies, *(next(iter(limit.values())) for limit in limits.values())]) < 1:
        parser.error("Search limits, game ply cap and latency calls must be positive")
    try:
        report = benchmark(load_config(InferenceConfig, args.config), args.model,
                           load_openings(args.openings), args.output, limits,
                           args.latency_calls, args.max_plies)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"report": str(args.output / "benchmark.json"), "positions": report["positions"]}))


if __name__ == "__main__":
    main()
