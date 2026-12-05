from collections.abc import Callable
import logging
from math import inf
from time import monotonic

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
        best_move = next(iter(board.legal_moves))

        start_search = getattr(self.utility, "start_search", None)
        evaluator = start_search(board) if start_search else None
        push = evaluator.push if evaluator else board.push
        pop = evaluator.pop if evaluator else board.pop
        evaluate = evaluator.evaluate if evaluator else self.utility.board_value

        config = self.search_config
        keys = PositionKeys(board) if config.transposition_table or config.tt_move_ordering else None
        table = TranspositionTable(config.tt_entries, config.tt_memory_mib) if keys is not None else None
        ordering = MoveOrdering(config)
        qnodes = 0

        def minimax(
            depth: int, alpha: float, beta: float, ply: int
        ) -> tuple[float, chess.Move | None]:
            nonlocal nodes, qnodes
            if monotonic() >= deadline:
                raise SearchLimitReached("time_limit")
            if nodes >= node_limit:
                raise SearchLimitReached("node_limit")
            nodes += 1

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
            entry = None
            original_alpha, original_beta = alpha, beta
            if quiescing:
                if not config.quiescence:
                    return evaluate(board), None
                qnodes += 1
                if not board.is_check():
                    best_score = evaluate(board)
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
                entry = table.get(keys.key, keys.signature()) if table is not None else None
                if config.transposition_table and entry is not None:
                    value = usable_bound(entry, keys.context, board.halfmove_clock,
                                         depth, ply, alpha, beta)
                    if value is not None:
                        table.useful += 1
                        table.cutoffs += entry.bound != "exact"
                        return value, entry.move

            tt_move = entry.move if config.tt_move_ordering and entry is not None else None
            ordered_moves = ordering.order(board, moves, ply, tt_move, best_move if ply == 0 else None)
            track_position = keys is not None and depth > 1
            selected_move = None
            for move in ordered_moves:
                push(move)
                try:
                    if track_position:
                        keys.advance(board)
                    try:
                        score, _ = minimax(depth - 1, alpha, beta, ply + 1)
                    finally:
                        if track_position:
                            keys.restore()
                finally:
                    pop()

                if maximizing:
                    if score > best_score:
                        best_score, selected_move = score, move
                    alpha = max(alpha, best_score)
                else:
                    if score < best_score:
                        best_score, selected_move = score, move
                    beta = min(beta, best_score)
                if alpha >= beta:
                    if config.killer_moves or config.history_heuristic:
                        ordering.cutoff(board, move, ply, depth)
                    break
            if table is not None and not quiescing:
                bound = ("upper" if best_score <= original_alpha
                         else "lower" if best_score >= original_beta else "exact")
                table.store(Entry(keys.key, keys.context, board.halfmove_clock, depth,
                                  stored_score(best_score, ply), bound, selected_move,
                                  keys.signature(), table.generation))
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
                score, move = minimax(depth, -inf, inf, 0)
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
            completed_depth = depth
            if move is not None:
                best_move = move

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
                    "reason": None,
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
                "reason": reason,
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
