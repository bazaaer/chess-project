import chess

from fiveaichess.utilities.utility import Utility


class MaterialUtility(Utility):
    """Score weighted material in centipawns from White's perspective."""

    PIECE_VALUES = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
    }

    def board_value(self, board: chess.Board) -> int:
        return sum(
            value * (
                board.pieces_mask(piece, chess.WHITE).bit_count()
                - board.pieces_mask(piece, chess.BLACK).bit_count()
            )
            for piece, value in self.PIECE_VALUES.items()
        )
