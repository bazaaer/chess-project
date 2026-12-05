"""Per-search move-ordering heuristics."""

import chess


PIECE_VALUE = (0, 100, 320, 330, 500, 900, 20_000)


def capture_priority(board, move):
    victim = board.piece_type_at(move.to_square)
    if victim is None and board.is_en_passant(move):
        victim = chess.PAWN
    attacker = board.piece_type_at(move.from_square)
    promotion = PIECE_VALUE[move.promotion] - PIECE_VALUE[chess.PAWN] if move.promotion else 0
    return 256 * (PIECE_VALUE[victim or 0] + promotion) - PIECE_VALUE[attacker]


class MoveOrdering:
    def __init__(self, config):
        self.config = config
        self.killers = {}
        self.history = {}

    def order(self, board, moves, ply, tt_move, root_move, pv_move=None):
        killers = self.killers.get(ply, ())

        def priority(move):
            if move == pv_move:
                return 6, 0
            if move == tt_move:
                return 5, 0
            if move == root_move:
                return 4, 0
            if move.promotion or board.is_capture(move):
                if self.config.mvv_lva:
                    return 3, capture_priority(board, move)
                return 3, PIECE_VALUE[move.promotion or 0] if self.config.promotion_ordering else 0
            if move in killers:
                return 2, -killers.index(move)
            return 1, self.history.get((board.turn, move), 0) if self.history else 0

        return sorted(moves, key=priority, reverse=True)

    def cutoff(self, board, move, ply, depth):
        if depth <= 0 or move.promotion or board.is_capture(move):
            return
        if self.config.killer_moves:
            previous = self.killers.get(ply, ())
            self.killers[ply] = (move, *(other for other in previous if other != move))[:2]
        if self.config.history_heuristic:
            key = (board.turn, move)
            self.history[key] = min(16_384, self.history.get(key, 0) + depth * depth)
