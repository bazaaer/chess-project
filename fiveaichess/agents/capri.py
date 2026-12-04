import logging
from math import inf
from time import monotonic

import chess

from fiveaichess.agents.agent import Agent


logger = logging.getLogger(__name__)


class SearchLimitReached(Exception):
    """The search has exhausted its time or node budget."""


class capri(Agent):
    name = "Capri"
    author = "Lander & Alec"
    MATE_SCORE = 100_000
    SOFT_TIME_FRACTION = 0.5
    STABLE_TRANSITIONS = 2
    STABLE_SCORE_CHANGE_CP = 25

    def calculate_move(
        self, board: chess.Board, constraints: dict[str, int] | None = None
    ) -> chess.Move:
        constraints = constraints or {}
        if board.is_game_over():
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
        adaptive = constraints.keys().isdisjoint(("movetime", "depth", "nodes", "mate"))
        soft_deadline = start + time_budget * self.SOFT_TIME_FRACTION
        node_limit = constraints.get("nodes", inf)
        depth_limit = constraints.get("depth", inf)
        nodes = 0
        best_move = next(iter(board.legal_moves))

        def minimax(
            depth: int, alpha: float, beta: float, ply: int
        ) -> tuple[float, chess.Move | None]:
            nonlocal nodes
            if monotonic() >= deadline or nodes >= node_limit:
                raise SearchLimitReached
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
            if depth == 0:
                return self.utility.board_value(board), None

            # Try the last completed iteration's best root move first.
            ordered_moves = sorted(
                moves,
                key=lambda move: (
                    ply == 0 and move == best_move,
                    bool(move.promotion) or board.is_capture(move),
                ),
                reverse=True,
            )
            maximizing = board.turn == chess.WHITE
            best_score = -inf if maximizing else inf
            selected_move = None
            for move in ordered_moves:
                board.push(move)
                try:
                    score, _ = minimax(depth - 1, alpha, beta, ply + 1)
                finally:
                    board.pop()

                if maximizing:
                    if score > best_score:
                        best_score, selected_move = score, move
                    alpha = max(alpha, best_score)
                else:
                    if score < best_score:
                        best_score, selected_move = score, move
                    beta = min(beta, best_score)
                if alpha >= beta:
                    break
            return best_score, selected_move

        previous_score = None
        stable_transitions = 0
        depth = 1
        while depth <= depth_limit:
            try:
                score, move = minimax(depth, -inf, inf, 0)
            except SearchLimitReached:
                logger.debug("Depth %d interrupted by the hard time or node limit", depth)
                break

            if (
                previous_score is not None
                and move == best_move
                and abs(score - previous_score) <= self.STABLE_SCORE_CHANGE_CP
            ):
                stable_transitions += 1
            else:
                stable_transitions = 0
            previous_score = score
            if move is not None:
                best_move = move

            now = monotonic()
            logger.debug(
                "Depth %d | move %s | White score %+.0f cp | %d nodes | %.3fs | stable transitions %d",
                depth, best_move, score, nodes, now - start, stable_transitions,
            )
            if abs(score) >= self.MATE_SCORE - depth:
                break
            if adaptive and now >= soft_deadline and stable_transitions >= self.STABLE_TRANSITIONS:
                logger.debug("Stopping at depth %d after the soft limit with a stable move", depth)
                break
            depth += 1
        return best_move
