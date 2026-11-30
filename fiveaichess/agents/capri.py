from math import inf
from time import monotonic

import chess

from fiveaichess.agents.agent import Agent


class SearchLimitReached(Exception):
    """The search has exhausted its time or node budget."""


class capri(Agent):
    name = "Capri"
    author = "Lander & Alec"
    MATE_SCORE = 100_000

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

        deadline = monotonic() + time_budget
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

        depth = 1
        while depth <= depth_limit:
            try:
                score, move = minimax(depth, -inf, inf, 0)
            except SearchLimitReached:
                break
            if move is not None:
                best_move = move
            if abs(score) >= self.MATE_SCORE - depth:
                break
            depth += 1
        return best_move
