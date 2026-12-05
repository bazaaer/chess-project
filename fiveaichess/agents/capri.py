from collections.abc import Callable
import logging
from math import inf
from time import monotonic, perf_counter

import chess

from fiveaichess.agents.agent import Agent
from fiveaichess.agents.move_ordering import MoveOrdering
from fiveaichess.config import InferenceConfig
from fiveaichess.agents.transpositions import (
    Entry, PositionKeys, TranspositionTable, stored_score, usable_bound,
)


logger = logging.getLogger(__name__)


class SearchLimitReached(Exception):
    """The search has exhausted its time or node budget."""


def announced_draw_move(board):
    """Return a move that would make a draw claim possible from this turn."""
    if (board.halfmove_clock < 7 or board.is_repetition(3) or board.is_fifty_moves()
            or not board.can_claim_draw()):
        return None
    for move in board.legal_moves:
        board.push(move)
        try:
            if board.is_repetition(3) or board.is_fifty_moves():
                return move
        finally:
            board.pop()
    return None


class capri(Agent):
    name = "Capri"
    author = "Lander & Alec"
    MATE_SCORE = 100_000
    SOFT_TIME_FRACTION = InferenceConfig.soft_time_fraction
    STABLE_TRANSITIONS = InferenceConfig.stable_transitions
    STABLE_SCORE_CHANGE_CP = InferenceConfig.stable_score_change_cp

    def __init__(
        self, utility, time_limit_move: float, *,
        adaptive_stopping: bool = InferenceConfig.adaptive_stopping,
        soft_time_fraction: float | None = None,
        stable_transitions: int | None = None,
        stable_score_change_cp: int | None = None,
        search_config: InferenceConfig | None = None,
        telemetry: Callable[[dict], None] | None = None,
    ):
        super().__init__(utility, time_limit_move)
        self.adaptive_stopping = adaptive_stopping
        self.soft_time_fraction = self.SOFT_TIME_FRACTION if soft_time_fraction is None else soft_time_fraction
        self.stable_transitions = self.STABLE_TRANSITIONS if stable_transitions is None else stable_transitions
        self.stable_score_change_cp = (
            self.STABLE_SCORE_CHANGE_CP if stable_score_change_cp is None else stable_score_change_cp
        )
        self.telemetry = telemetry
        self.search_config = search_config or InferenceConfig()

    def calculate_move(
        self, board: chess.Board, constraints: dict[str, int] | None = None
    ) -> chess.Move:
        constraints = constraints or {}
        if board.is_game_over():
            if self.telemetry is not None:
                self.telemetry({
                    "event": "stop", "position": self.describe_position(board),
                    "depth": 0, "best_move": None, "score_cp_white": None,
                    "score_change_cp": None, "stable_transitions": 0, "nodes": 0,
                    "elapsed_seconds": 0.0, "remaining_seconds": 0.0, "reason": "terminal",
                })
            return chess.Move.null()

        time_budget = self.time_limit_move
        if "movetime" in constraints:
            time_budget = min(time_budget, constraints["movetime"] / 1000)
        else:
            clock = constraints.get("wtime" if board.turn == chess.WHITE else "btime")
            if clock is not None:
                moves_to_go = max(1, constraints.get("movestogo", 30))
                time_budget = min(time_budget, clock / (1000 * moves_to_go))

        start = monotonic()
        deadline = start + time_budget
        adaptive = self.adaptive_stopping and constraints.keys().isdisjoint(
            ("movetime", "depth", "nodes", "mate")
        )
        soft_deadline = start + time_budget * self.soft_time_fraction
        node_limit = constraints.get("nodes", inf)
        depth_limit = constraints.get("depth", inf)
        if "mate" in constraints:
            depth_limit = min(depth_limit, max(1, 2 * constraints["mate"] - 1))
        nodes = 0
        config = self.search_config
        draw_move = announced_draw_move(board) if config.claim_draws else None
        best_move = draw_move or next(iter(board.legal_moves))

        start_search = getattr(self.utility, "start_search", None)
        evaluator = start_search(board) if start_search else None
        push = evaluator.push if evaluator else board.push
        pop = evaluator.pop if evaluator else board.pop
        static_evaluation = evaluator.evaluate if evaluator else self.utility.board_value

        keys = PositionKeys(board) if config.transposition_table or config.tt_move_ordering else None
        table = TranspositionTable(config.tt_entries, config.tt_memory_mib) if keys is not None else None
        ordering = MoveOrdering(config)
        qnodes = 0
        detailed = config.search_instrumentation and self.telemetry is not None
        track_pv = config.pv_ordering or self.telemetry is not None
        lines = {}
        previous_pv = ()
        evaluations = beta_cutoffs = first_move_cutoffs = 0
        evaluation_seconds = ordering_seconds = 0.0

        def evaluate(position):
            nonlocal evaluations, evaluation_seconds
            if not detailed:
                return static_evaluation(position)
            began = perf_counter()
            score = static_evaluation(position)
            evaluation_seconds += perf_counter() - began
            evaluations += 1
            return score

        evaluate_leaf = evaluate if detailed else static_evaluation

        def details(elapsed, completed):
            result = {"pv": [move.uci() for move in previous_pv],
                      "main_nodes": nodes - qnodes,
                      "nodes_per_second": nodes / elapsed if elapsed > 0 else None,
                      "effective_branching_factor": (nodes - qnodes) ** (1 / completed)
                      if completed else None}
            if detailed:
                result.update(evaluations=evaluations,
                              neural_evaluations=evaluations if hasattr(self.utility, "model") else 0,
                              beta_cutoffs=beta_cutoffs, first_move_cutoffs=first_move_cutoffs,
                              evaluation_seconds=evaluation_seconds, ordering_seconds=ordering_seconds,
                              search_seconds=elapsed)
            return result

        def minimax(
            depth: int, alpha: float, beta: float, ply: int, follow_pv: bool = False
        ) -> tuple[float, chess.Move | None]:
            nonlocal nodes, qnodes, beta_cutoffs, first_move_cutoffs, ordering_seconds
            if monotonic() >= deadline:
                raise SearchLimitReached("time_limit")
            if nodes >= node_limit:
                raise SearchLimitReached("node_limit")
            if depth <= 0 and config.quiescence:
                if config.quiescence_nodes and qnodes >= config.quiescence_nodes:
                    raise SearchLimitReached("quiescence_nodes")
                qnodes += 1
            nodes += 1
            if track_pv:
                lines[ply] = ()

            moves = board.legal_moves
            if not moves:
                if not board.is_check():
                    return 0, None
                mate = self.MATE_SCORE - ply
                return (-mate if board.turn == chess.WHITE else mate), None
            if (
                board.is_insufficient_material()
                or board.is_seventyfive_moves()
                or board.is_fivefold_repetition()
            ):
                return 0, None
            maximizing = board.turn == chess.WHITE
            quiescing = depth <= 0
            best_score = -inf if maximizing else inf
            claim = config.claim_draws and board.halfmove_clock >= 7 and board.can_claim_draw()
            if claim:
                best_score = 0
                if maximizing:
                    alpha = max(alpha, 0)
                else:
                    beta = min(beta, 0)
                if alpha >= beta:
                    return 0, None

            entry = None
            original_alpha, original_beta = alpha, beta
            if quiescing:
                in_check = config.quiescence and board.is_check()
                if not in_check:
                    stand_pat = evaluate_leaf(board)
                    if claim:
                        stand_pat = max(0, stand_pat) if maximizing else min(0, stand_pat)
                    if not config.quiescence:
                        return stand_pat, None
                    best_score = stand_pat
                if in_check and depth <= -(config.quiescence_depth + config.quiescence_evasions):
                    # An unfinished forcing line is not a static score or a mate.
                    raise SearchLimitReached("quiescence_evasions")
                if not in_check:
                    if depth <= -config.quiescence_depth:
                        return best_score, None
                    if maximizing:
                        alpha = max(alpha, best_score)
                    else:
                        beta = min(beta, best_score)
                    if alpha >= beta:
                        return best_score, None
                    moves = (move for move in moves if move.promotion or board.is_capture(move))
            else:
                entry = table.get(keys.key, keys.signature(board.turn)) if table is not None else None
                if config.transposition_table and entry is not None:
                    value = usable_bound(entry, keys.context, board.halfmove_clock,
                                         depth, ply, alpha, beta)
                    if value is not None:
                        table.useful += 1
                        table.cutoffs += entry.bound != "exact"
                        if track_pv and entry.move is not None:
                            lines[ply] = (entry.move,)
                        return value, entry.move

            tt_move = entry.move if config.tt_move_ordering and entry is not None else None
            pv_move = previous_pv[ply] if follow_pv and ply < len(previous_pv) else None
            ordering_started = perf_counter() if detailed else 0
            ordered_moves = ordering.order(board, moves, ply, tt_move,
                                           best_move if ply == 0 else None, pv_move)
            if detailed:
                ordering_seconds += perf_counter() - ordering_started
            track_position = keys is not None and depth > 1
            selected_move = None
            for index, move in enumerate(ordered_moves):
                push(move)
                try:
                    if track_position:
                        keys.advance(board)
                    try:
                        score, _ = minimax(depth - 1, alpha, beta, ply + 1, move == pv_move)
                    finally:
                        if track_position:
                            keys.restore()
                finally:
                    pop()

                improves = score > best_score if maximizing else score < best_score
                if improves or (selected_move is None and claim and score == best_score):
                    best_score, selected_move = score, move
                    if track_pv:
                        lines[ply] = (move, *lines[ply + 1])
                if maximizing:
                    alpha = max(alpha, best_score)
                else:
                    beta = min(beta, best_score)
                if alpha >= beta:
                    if detailed:
                        beta_cutoffs += 1
                        first_move_cutoffs += index == 0
                    if config.killer_moves or config.history_heuristic:
                        ordering.cutoff(board, move, ply, depth)
                    break
            if table is not None and not quiescing:
                bound = ("upper" if best_score <= original_alpha
                         else "lower" if best_score >= original_beta else "exact")
                table.store(Entry(keys.key, keys.context, board.halfmove_clock, depth,
                                  stored_score(best_score, ply), bound, selected_move,
                                  keys.signature(board.turn), table.generation))
            return best_score, selected_move

        previous_score = None
        stable_transitions = 0
        depth = 1
        completed_depth = 0
        score_change = None
        reason = "depth_limit"
        events = [] if self.telemetry is not None else None
        while depth <= depth_limit:
            if table is not None:
                table.generation = depth
            try:
                score, move = minimax(depth, -inf, inf, 0, config.pv_ordering)
            except SearchLimitReached as limit:
                logger.debug("Depth %d interrupted by the hard time or node limit", depth)
                reason = str(limit)
                break

            if (
                previous_score is not None
                and move == best_move
                and abs(score - previous_score) <= self.stable_score_change_cp
            ):
                stable_transitions += 1
            else:
                stable_transitions = 0
            if events is not None:
                score_change = None if previous_score is None else score - previous_score
            previous_score = score
            previous_pv = lines.get(0, ())
            completed_depth = depth
            if move is not None:
                best_move = move
            elif draw_move is not None and score == 0:
                best_move = draw_move

            now = monotonic()
            logger.debug(
                "Depth %d | move %s | White score %+.0f cp | %d nodes | %.3fs | stable transitions %d",
                depth, best_move, score, nodes, now - start, stable_transitions,
            )
            if events is not None:
                events.append({
                    "event": "iteration", "depth": depth, "best_move": best_move.uci(),
                    "score_cp_white": score, "score_change_cp": score_change,
                    "stable_transitions": stable_transitions, "nodes": nodes, "qnodes": qnodes,
                    **(table.diagnostics() if table is not None else {"tt_hits": 0}),
                    "elapsed_seconds": now - start, "remaining_seconds": max(0.0, deadline - now),
                    "reason": None, **details(now - start, depth),
                })
            if abs(score) >= self.MATE_SCORE - depth:
                reason = "mate"
                break
            if adaptive and now >= soft_deadline and stable_transitions >= self.stable_transitions:
                logger.debug("Stopping at depth %d after the soft limit with a stable move", depth)
                reason = "adaptive_stability"
                break
            depth += 1
        if events is not None:
            now = monotonic()
            events.append({
                "event": "stop", "depth": completed_depth, "best_move": best_move.uci(),
                "score_cp_white": previous_score, "score_change_cp": score_change,
                "stable_transitions": stable_transitions, "nodes": nodes, "qnodes": qnodes,
                    **(table.diagnostics() if table is not None else {"tt_hits": 0}),
                "elapsed_seconds": now - start, "remaining_seconds": max(0.0, deadline - now),
                "reason": reason, **details(now - start, completed_depth),
            })
            position = self.describe_position(board)
            for event in events:
                self.telemetry({"position": position, **event})
        return best_move

    @staticmethod
    def describe_position(board: chess.Board) -> dict:
        return {
            "pieces": {chess.square_name(square): piece.symbol()
                       for square, piece in board.piece_map().items()},
            "turn": "white" if board.turn else "black",
            "castling": board.castling_xfen(),
            "ep_square": chess.square_name(board.ep_square) if board.has_legal_en_passant() else None,
            "halfmove_clock": board.halfmove_clock,
            "fullmove_number": board.fullmove_number,
        }
