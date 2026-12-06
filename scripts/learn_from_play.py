"""Generate games, label novel positions, and train and gate a candidate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from itertools import islice
import json
from math import isfinite
import multiprocessing
from pathlib import Path
import random
from shutil import disk_usage
import sqlite3

import chess
import chess.engine
import chess.pgn

from fiveaichess.config import InferenceConfig, load_config, tomllib
from fiveaichess.neural.dataset import load_manifest
from fiveaichess.neural.iterative_data import placement_bytes, prepare
from scripts.benchmark_engine import load_openings, search
from scripts.benchmark_inference import make_variant
from scripts.run_experiments import available_cpus, run, start_external, validate_keys
from scripts.train_neural_model import file_hash, load_training_config, progress_path, train


def integer(settings, key, default, minimum=0):
    value = settings.get(key, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def proportion(settings, key, default):
    value = settings.get(key, default)
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{key} must be between zero and one")
    return float(value)


def board_record(board):
    return {"fen": board.root().fen(), "moves": [m.uci() for m in board.move_stack]}


def restore_board(record):
    board = chess.Board(record["fen"])
    for uci in record["moves"]:
        board.push_uci(uci)
    return board


def randomize_opening(opening, rng, plies):
    board = opening.copy()
    for _ in range(plies):
        candidates = list(board.legal_moves)
        while candidates:
            board.push(candidates.pop(rng.randrange(len(candidates))))
            if not board.is_game_over(claim_draw=True):
                break
            board.pop()
        else:
            break
    return board


def setup_db(db, options, output):
    budget = integer(options, "storage_bytes", 256 * 1024**2, 1024**2)
    database = output / "learning.sqlite"
    occupied = sum(path.stat().st_size for path in output.rglob("*")
                   if path.is_file() and path != database)
    current = database.stat().st_size if database.exists() else 0
    free = disk_usage(output).free
    if free < 1024**2 or occupied + current >= budget:
        raise ValueError("Insufficient storage budget or disk space for the learning workspace")
    db_limit = min(budget - occupied, free + current)
    page_size = db.execute("PRAGMA page_size").fetchone()[0]
    db.execute(f"PRAGMA max_page_count = {db_limit // page_size}")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS games (id INTEGER PRIMARY KEY, record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS positions (
            placement BLOB PRIMARY KEY, fen TEXT NOT NULL, game INTEGER NOT NULL,
            ply INTEGER NOT NULL, player TEXT NOT NULL, move TEXT NOT NULL,
            engine_cp INTEGER, reasons TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS labels (
            placement BLOB PRIMARY KEY, depth INTEGER NOT NULL, cp INTEGER, mate INTEGER,
            best_move TEXT
        );
    """)
    return budget


def freeze(db, name, value):
    encoded = json.dumps(value, sort_keys=True)
    record = db.execute("SELECT value FROM metadata WHERE name = ?", (name,)).fetchone()
    if record and record[0] != encoded:
        raise ValueError(f"Learning inputs changed for {name}; use a fresh output directory")
    with db:
        db.execute("INSERT OR IGNORE INTO metadata VALUES (?, ?)", (name, encoded))


def execute_batches(function, jobs, workers):
    if workers == 1:
        yield from map(function, jobs)
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        while batch := list(islice(jobs, 2 * workers)):
            yield from pool.map(function, batch)


def player_spec(raw):
    validate_keys(raw, ("name", "config", "checkpoint", "uci", "options"), "player")
    if "uci" in raw:
        if set(raw) & {"config", "checkpoint"}:
            raise ValueError("Choose either a UCI executable or a Capri configuration")
        options = raw.get("options", {})
        if not isinstance(options, dict):
            raise ValueError("UCI options must be a table")
        return raw.get("name", Path(raw["uci"]).stem), (Path(raw["uci"]).resolve(), options)
    overrides = {"evaluator": "neural", "checkpoint": Path(raw["checkpoint"])} if "checkpoint" in raw else {}
    config = load_config(InferenceConfig, Path(raw["config"]) if "config" in raw else None, overrides)
    return raw.get("name", config.evaluator), config


def initialize_player(stack, spec):
    if isinstance(spec, InferenceConfig):
        return make_variant(spec)
    return start_external(stack, *spec)[0]


def cpu_limit(workers, threads):
    available = available_cpus()
    if workers * threads > available:
        raise ValueError(f"{workers} workers × {threads} threads exceeds {available} CPUs")


def select_position(board, move, previous_cp, score, ply, seen, policy):
    reasons = []
    if policy["tactical"] and (board.is_check() or board.is_capture(move) or move.promotion):
        reasons.append("tactical")
    if policy["endgame_pieces"] and chess.popcount(board.occupied) <= policy["endgame_pieces"]:
        reasons.append("endgame")
    if policy["repetition"] and seen > 1:
        reasons.append("repetition")
    if (policy["swing_cp"] and previous_cp is not None and score is not None
            and abs(previous_cp - score) >= policy["swing_cp"]):
        reasons.append("evaluation_swing")
    if policy["sample_every"] and not ply % policy["sample_every"]:
        reasons.append("systematic_sample")
    return reasons


def generate_game(job):
    game_id, opening, specs, limit, max_plies, seed, exploration, exploration_scope, policy = job
    rng = random.Random(seed)
    board = restore_board(opening)
    moves = []
    features = []
    selected_moves, evaluations = [], []
    previous_cp = [None, None]
    visits = {}
    white, black = specs
    with ExitStack() as stack:
        agents = [initialize_player(stack, spec) for _, spec in specs]
        for ply in range(max_plies):
            if board.is_game_over(claim_draw=True):
                break
            index = 0 if board.turn else 1
            agent, state = agents[index]
            selected, _ = search(agent, board, limit, state)
            if selected not in board.legal_moves:
                raise ValueError(f"{specs[index][0]} returned illegal move {selected} in game {game_id}")
            score = state.get("score_cp_white")
            spec = specs[index][1]
            capri = isinstance(spec, InferenceConfig) and spec.evaluator == "neural"
            move = selected
            if (exploration and (exploration_scope == "all" or capri)
                    and rng.random() < exploration):
                move = rng.choice(list(board.legal_moves))
            selected_moves.append(selected.uci())
            evaluations.append(score)
            fen = board.fen()
            position = " ".join(fen.split()[:4])
            visits[position] = visits.get(position, 0) + 1
            reasons = select_position(board, move, previous_cp[index], score, ply, visits[position], policy)
            if policy["shallow_nodes"] and isinstance(specs[index][1], InferenceConfig):
                shallow, _ = search(agent, board, {"nodes": policy["shallow_nodes"]}, state)
                if shallow != selected:
                    reasons.append("shallow_disagreement")
            if reasons:
                features.append((placement_bytes(board), fen, game_id, ply, specs[index][0],
                                 move.uci(), score, json.dumps(reasons)))
            previous_cp[index] = score
            moves.append(move.uci())
            board.push(move)
    outcome = board.outcome(claim_draw=True)
    return game_id, {
        "opening": opening, "white": white[0], "black": black[0], "moves": moves,
        "selected_moves": selected_moves, "evaluations_cp_white": evaluations,
        "result": outcome.result() if outcome else "*",
        "termination": outcome.termination.name if outcome else "ply_cap",
    }, features


def export_games(db, path, budget):
    size = path.with_name("learning.sqlite").stat().st_size
    staging = path.with_suffix(".tmp")
    try:
        with staging.open("w", encoding="utf-8") as file:
            for (record,) in db.execute("SELECT record FROM games ORDER BY id"):
                row = json.loads(record)
                board = restore_board(row["opening"])
                game = chess.pgn.Game()
                game.setup(board.root())
                game.headers.update(White=row["white"], Black=row["black"], Result=row["result"],
                                    Termination=row["termination"])
                node = game
                for move in (*board.move_stack, *(chess.Move.from_uci(uci) for uci in row["moves"])):
                    node = node.add_variation(move)
                text = str(game) + "\n\n"
                size += len(text.encode("utf-8"))
                if size > budget:
                    raise ValueError("PGN and database exceed learning storage budget")
                file.write(text)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def generate(db, options, output, budget):
    settings = options.get("games", {})
    validate_keys(settings, ("openings", "seed", "repeats", "workers", "max_plies", "depth", "nodes",
                             "movetime_ms", "opening_plies", "exploration", "exploration_scope",
                             "max_plies_includes_opening"), "games")
    selection = options.get("selection", {})
    validate_keys(selection, ("tactical", "endgame_pieces", "repetition", "swing_cp",
                              "sample_every", "shallow_nodes", "teacher_disagreement_cp"), "selection")
    policy = {key: selection.get(key, True) for key in ("tactical", "repetition")}
    for key in policy:
        if type(policy[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    policy.update({key: integer(selection, key, default) for key, default in
                   (("endgame_pieces", 10), ("swing_cp", 100), ("sample_every", 8), ("shallow_nodes", 0))})
    opening_path = settings.get("openings")
    openings = load_openings(Path(opening_path) if opening_path else None)
    a, b = [player_spec(options.get(label, {})) for label in ("first", "second")]
    workers = integer(settings, "workers", 1, 1)
    threads = max(spec.cpu_threads if isinstance(spec, InferenceConfig) else spec[1].get("Threads", 1)
                  for _, spec in (a, b))
    cpu_limit(workers, threads)
    seed = integer(settings, "seed", 42)
    exploration = proportion(settings, "exploration", 0)
    exploration_scope = settings.get("exploration_scope", "all")
    if exploration_scope not in ("all", "capri"):
        raise ValueError("exploration_scope must be all or capri")
    limit = {key: integer(settings, field, 0, 1) for key, field in
             (("depth", "depth"), ("nodes", "nodes"), ("movetime", "movetime_ms")) if field in settings}
    if not limit:
        limit = {"depth": 2}
    repeats = integer(settings, "repeats", 1, 1)
    max_plies = integer(settings, "max_plies", 80, 1)
    max_opening = integer(settings, "opening_plies", 0)
    include_opening = settings.get("max_plies_includes_opening", False)
    if type(include_opening) is not bool:
        raise ValueError("max_plies_includes_opening must be a boolean")
    if include_opening and max_opening + max(len(board.move_stack) for board in openings) >= max_plies:
        raise ValueError("max_plies must leave room for play beyond the opening")
    identities = []
    for name, spec in (a, b):
        if isinstance(spec, InferenceConfig):
            from fiveaichess.config import config_dict

            identities.append([name, config_dict(spec),
                               file_hash(spec.checkpoint_path) if spec.evaluator == "neural" else None])
        else:
            identities.append([name, str(spec[0]), file_hash(spec[0]), spec[1]])
    freeze(db, "generation", {"players": identities, "settings": settings, "policy": policy,
                              "openings": [board_record(board) for board in openings]})

    def jobs():
        rng = random.Random(seed)
        for index, opening in enumerate(openings * repeats):
            board = randomize_opening(opening, rng, max_opening)
            plies = max_plies - len(board.move_stack) if include_opening else max_plies
            for color, pair in enumerate(((a, b), (b, a))):
                game_id = 2 * index + color
                if db.execute("SELECT 1 FROM games WHERE id = ?", (game_id,)).fetchone() is None:
                    yield (game_id, board_record(board), pair, limit, plies, seed + game_id,
                           exploration, exploration_scope, policy)

    for game_id, game, features in execute_batches(generate_game, jobs(), workers):
        with db:
            db.execute("INSERT INTO games VALUES (?, ?)", (game_id, json.dumps(game)))
            db.executemany("""
                INSERT INTO positions VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(placement) DO UPDATE SET reasons = (
                    SELECT json_group_array(value) FROM (
                        SELECT value FROM json_each(positions.reasons)
                        UNION SELECT value FROM json_each(excluded.reasons)
                    )
                )
            """, features)
    export_games(db, output / "games.pgn", budget)


def teacher_options(threads, size):
    return {"Threads": threads, "Hash": size, "Skill Level": 20, "UCI_LimitStrength": False}


def annotate_batch(job):
    executable, threads, size, limit, rows = job
    values = []
    with ExitStack() as stack:
        process = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(executable)))
        stack.callback(process.quit)
        process.configure(teacher_options(threads, size))
        for placement, record, ply in rows:
            game = json.loads(record)
            board = restore_board(game["opening"])
            for move in game["moves"][:ply]:
                board.push_uci(move)
            result = process.analyse(board, limit, game=object())
            score = result["score"].white()
            pv = result.get("pv", [])
            values.append((placement, result.get("depth", 0), score.score(), score.mate(),
                           pv[0].uci() if pv else None))
    return values


def annotate(db, options):
    settings = options.get("teacher", {})
    validate_keys(settings, ("executable", "workers", "threads", "hash_mib", "depth", "nodes",
                             "movetime_ms", "batch_size"), "teacher")
    executable = Path(settings["executable"]).resolve() if "executable" in settings else None
    if executable is None or not executable.is_file():
        raise ValueError("Set teacher.executable to a local Stockfish binary")
    workers = integer(settings, "workers", 1, 1)
    threads = integer(settings, "threads", 1, 1)
    cpu_limit(workers, threads)
    size = integer(settings, "hash_mib", 16, 1)
    batch_size = integer(settings, "batch_size", 32, 1)
    limit_settings = {key: integer(settings, key, 0, 1) for key in ("nodes", "depth", "movetime_ms")
                      if key in settings} or {"depth": 8}
    limit = chess.engine.Limit(depth=limit_settings.get("depth"), nodes=limit_settings.get("nodes"),
                               time=limit_settings["movetime_ms"] / 1000 if "movetime_ms" in limit_settings else None)
    with ExitStack() as stack:
        _, teacher = start_external(stack, executable, teacher_options(threads, size))
    freeze(db, "teacher", {"id": teacher, "sha256": file_hash(executable), "limit": limit_settings,
                            "threads": threads, "hash_mib": size, "perspective": "white"})

    def jobs():
        previous = b""
        while rows := db.execute("""
            SELECT p.placement, g.record, p.ply FROM positions p JOIN games g ON p.game = g.id
            WHERE p.placement > ? AND NOT EXISTS (SELECT 1 FROM labels WHERE labels.placement = p.placement)
            ORDER BY p.placement LIMIT ?
        """, (previous, batch_size)).fetchall():
            previous = rows[-1][0]
            yield executable, threads, size, limit, rows

    threshold = integer(options.get("selection", {}), "teacher_disagreement_cp", 0)
    for values in execute_batches(annotate_batch, jobs(), workers):
        with db:
            db.executemany("INSERT OR IGNORE INTO labels VALUES (?, ?, ?, ?, ?)", values)
            if threshold:
                db.executemany("""
                    UPDATE positions SET reasons = json_insert(reasons, '$[#]', 'teacher_disagreement')
                    WHERE placement = ? AND abs(engine_cp - ?) >= ?
                    AND 'teacher_disagreement' NOT IN (SELECT value FROM json_each(positions.reasons))
                """, ((placement, cp, threshold) for placement, _, cp, mate, _ in values
                      if cp is not None and mate is None))


def dataset(db, options, output, budget):
    settings = options.get("dataset", {})
    validate_keys(settings, ("original", "original_samples", "original_per_teacher", "batch_size",
                             "minimum_disagreement"), "dataset")
    ratio = settings.get("original_per_teacher")
    if ratio is not None and (type(ratio) not in (int, float) or not isfinite(ratio) or ratio < 0):
        raise ValueError("original_per_teacher must be a nonnegative finite number")
    if ratio is not None and "original_samples" in settings:
        raise ValueError("Use either original_samples or original_per_teacher")
    if "original" not in settings:
        raise ValueError("Set dataset.original to the reference bitboard-Parquet dataset")
    generation = db.execute("SELECT value FROM metadata WHERE name = 'generation'").fetchone()
    if generation:
        definition = json.loads(generation[0])
        expected = 2 * len(definition["openings"]) * definition["settings"].get("repeats", 1)
        if db.execute("SELECT COUNT(*) FROM games").fetchone()[0] != expected:
            raise ValueError("Complete game generation before building the feedback dataset")
    if db.execute("SELECT EXISTS(SELECT 1 FROM positions WHERE placement NOT IN (SELECT placement FROM labels))"
                  ).fetchone()[0]:
        raise ValueError("Complete teacher annotation before building the feedback dataset")
    destination = output / "dataset"
    if destination.exists():
        return load_manifest(destination)
    return prepare(
        db, Path(settings["original"]).resolve(), destination,
        original_samples=integer(settings, "original_samples", 0) if "original_samples" in settings else None,
        batch_size=integer(settings, "batch_size", 4096, 1),
        original_per_teacher=ratio,
        max_bytes=budget - sum(path.stat().st_size for path in output.iterdir() if path.is_file()),
        minimum_disagreement=integer(settings, "minimum_disagreement", 0),
    )


def promotion_decision(games, criteria):
    pairs = {}
    for game in games:
        pairs.setdefault(game["opening"], []).append(game)
    complete = [game for pair in pairs.values() if {game["white"] for game in pair} == {"reference", "candidate"}
                and len(pair) == 2 and all(game["result"] != "*" for game in pair) for game in pair]
    finished = len(complete)
    points = sum(0.5 if game["result"] == "1/2-1/2" else
                 (game["result"] == "1-0") == (game["white"] == "candidate") for game in complete)
    score = 100 * points / finished if finished else None
    accepted = (finished >= integer(criteria, "minimum_finished", 30, 2) and score is not None
                and score >= 100 * proportion(criteria, "minimum_score", 0.55))
    return accepted, finished, score


def candidate_settings(options):
    settings = options.get("candidate", {})
    validate_keys(settings, ("training_config", "reference", "inference_config",
                             "depth", "movetime_ms", "nodes", "max_plies", "openings",
                             "calls", "repeats", "seed", "workers", "stockfish",
                             "stockfish_skill", "heldout_config", "adjudicate_claims"), "candidate")
    if not {"reference", "training_config"} <= settings.keys():
        raise ValueError("The learning loop requires candidate.reference and candidate.training_config")
    if "seed" in settings and settings["seed"] == options.get("games", {}).get("seed", 42):
        raise ValueError("Use a different seed for candidate evaluation and game generation")
    if "stockfish_skill" in settings:
        skill = integer(settings, "stockfish_skill", 20)
        if "stockfish" not in settings or skill > 20:
            raise ValueError("stockfish_skill requires a Stockfish executable and a level from 0 to 20")
    return settings


def candidate_paths(settings, output):
    reference, candidate = Path(settings["reference"]), output / "candidate.pt"
    artifacts = (candidate, progress_path(candidate), candidate.with_suffix(".pt.toml"))
    for artifact in artifacts:
        if artifact.resolve() == reference.resolve() or (artifact.exists() and artifact.samefile(reference)):
            raise ValueError("Candidate output and recovery files must be separate from the reference checkpoint")
    return reference, candidate


def write_json(path, result):
    staging = path.with_suffix(".json.tmp")
    staging.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def fit_candidate(db, options, output, manifest, budget):
    settings = candidate_settings(options)
    reference, candidate = candidate_paths(settings, output)
    reference_hash = file_hash(reference)
    freeze(db, "reference", {"path": str(reference.resolve()), "sha256": reference_hash})
    config = load_training_config(Path(settings["training_config"]), {
        "warm_start": reference, "data_dir": output / "dataset",
        "output": candidate, "train_samples": manifest["rows"]["train"],
    })
    widths = (781, *config.hidden_widths, 1)
    parameters = sum((inputs + 1) * outputs for inputs, outputs in zip(widths, widths[1:]))
    existing = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    needed = 40 * parameters + 1024**2  # Best, optimizer recovery state and an atomic staging file.
    if min(budget - existing, disk_usage(output).free) < needed:
        raise ValueError(f"Reserve {needed} bytes for candidate checkpoint and recovery files")
    report = train(config, resume=progress_path(candidate).exists(), skip_completed=True)
    if file_hash(reference) != reference_hash:
        raise ValueError("The reference checkpoint changed during training")
    result = {"checkpoint": str(candidate), "sha256": file_hash(candidate),
              "reference_sha256": reference_hash, "best_epoch": report["best_epoch"],
              "best_validation": report["best_validation"]}
    write_json(output / "candidate-training.json", result)
    return result


def evaluate_candidate(db, options, output):
    settings = candidate_settings(options)
    reference, candidate = candidate_paths(settings, output)
    criteria = options.get("acceptance", {})
    validate_keys(criteria, ("minimum_finished", "minimum_score"), "acceptance")
    integer(criteria, "minimum_finished", 30, 2)
    proportion(criteria, "minimum_score", 0.55)
    training_report = output / "candidate-training.json"
    if not training_report.is_file():
        raise ValueError("Complete the train stage before evaluating the candidate")
    trained = json.loads(training_report.read_text(encoding="utf-8"))
    identities = {"reference": file_hash(reference), "candidate": file_hash(candidate)}
    if (identities["reference"] != trained["reference_sha256"]
            or identities["candidate"] != trained["sha256"]):
        raise ValueError("A checkpoint changed after candidate training")
    if "openings" in settings:
        evaluation = {board.epd() for board in load_openings(Path(settings["openings"]))}
        # Canonical FEN fields exclude the counters, which vary with opening length.
        if any(restore_board(json.loads(record)["opening"]).epd() in evaluation
               for (record,) in db.execute("SELECT record FROM games")):
            raise ValueError("Candidate evaluation openings overlap with game generation")
    paths = ("inference_config", "heldout_config", "openings", "stockfish")
    files = {key: file_hash(Path(settings[key])) for key in paths if key in settings}
    if "heldout_config" in settings:
        heldout = load_training_config(Path(settings["heldout_config"]))
        files["heldout_manifest"] = file_hash(heldout.data_dir / "manifest.json")
    if "inference_config" in settings:
        inference = load_config(InferenceConfig, Path(settings["inference_config"]), {
            "checkpoint": reference, "evaluator": "neural",
        })
        if inference.native_library is not None:
            files["native_library"] = file_hash(inference.native_library)
    freeze(db, "evaluation", {"checkpoints": identities, "files": files})

    league = {key: settings[key] for key in ("depth", "movetime_ms", "nodes", "max_plies", "openings",
              "calls", "repeats", "seed", "workers", "stockfish", "heldout_config", "adjudicate_claims")
              if key in settings}
    lines = [f"{key} = {json.dumps(value)}" for key, value in league.items()]
    if "stockfish" in settings:
        lines.extend(("\n[stockfish_options]", "Threads = 1",
                      f'"Skill Level" = {settings.get("stockfish_skill", 20)}',
                      "UCI_LimitStrength = false"))
    for name, checkpoint in (("reference", reference), ("candidate", candidate)):
        lines.extend(("\n[[engine]]", f"name = {json.dumps(name)}", f"checkpoint = {json.dumps(str(checkpoint))}"))
        if "inference_config" in settings:
            lines.append(f"config = {json.dumps(settings['inference_config'])}")
    tournament = output / "acceptance.toml"
    tournament.write_text("\n".join(lines) + "\n", encoding="utf-8")
    comparison = output / "comparison"
    saved = comparison / "report.json"
    if saved.is_file():
        snapshot = comparison / "experiment.toml"
        report = json.loads(saved.read_text(encoding="utf-8"))
        if (not snapshot.is_file() or snapshot.read_bytes() != tournament.read_bytes()
                or any(report.get("engines", {}).get(name, {}).get("sha256") != digest
                       for name, digest in identities.items())):
            raise ValueError("The saved comparison belongs to different evaluation inputs")
    else:
        report = run(tournament, comparison)
    match = next(pair for pair in report["matches"]["time"] if pair["variants"] == ["reference", "candidate"])
    accepted, finished, score = promotion_decision(match["games"], criteria)
    result = {"accepted": accepted, "checkpoint": str(candidate), "finished_paired_games": finished,
              "selected_checkpoint": str(candidate if accepted else reference),
              "score_percentage": score, "criteria": criteria, "reference": str(reference),
              "reference_sha256": identities["reference"],
              "comparison_report": str(saved)}
    write_json(output / "decision.json", result)
    return result


def run_stage(stage, plan, output):
    with plan.open("rb") as file:
        options = tomllib.load(file)
    validate_keys(options, ("first", "second", "games", "selection", "teacher",
                            "dataset", "storage_bytes", "candidate", "acceptance"), "learning plan")
    output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / "learning.sqlite")) as db:
        budget = setup_db(db, options, output)
        freeze(db, "plan", options)
        if stage in ("generate", "cycle"):
            generate(db, options, output, budget)
        if stage in ("annotate", "cycle"):
            annotate(db, options)
        summary = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                   for table in ("games", "positions", "labels")}
        summary["terminations"] = dict(db.execute("""
            SELECT json_extract(record, '$.termination'), count(*) FROM games GROUP BY 1
        """))
        if stage in ("prepare", "train", "cycle"):
            manifest = (load_manifest(output / "dataset") if stage == "train"
                        else dataset(db, options, output, budget))
            summary["dataset"] = manifest["overlay"]
        if stage in ("train", "cycle"):
            summary["training"] = fit_candidate(db, options, output, manifest, budget)
        if stage in ("evaluate", "cycle"):
            summary["candidate"] = evaluate_candidate(db, options, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "annotate", "prepare", "train", "evaluate", "cycle"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = run_stage(args.stage, args.plan, args.output)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
