"""Capri's board-only neural evaluation model."""

import chess
import torch
from torch import Tensor, nn


MODEL_WIDTHS = (781, 128, 32, 1)


def encode_board(board: chess.Board) -> Tensor:
    """Encode a board as a flat vector of 781 binary features.

    Piece planes are ordered by color (White first), then pawn through
    king. Each plane lists squares from a1 through h8. The remaining
    features encode White to move, castling rights (KQkq), and the
    legal en passant file (a through h).
    """
    features = [0.0] * MODEL_WIDTHS[0]
    for square, piece in board.piece_map().items():
        color_offset = 0 if piece.color == chess.WHITE else 6
        plane = color_offset + piece.piece_type - 1
        features[plane * 64 + square] = 1.0

    features[768:773] = [
        board.turn == chess.WHITE,
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    ]
    if board.ep_square is not None and board.has_legal_en_passant():
        features[773 + chess.square_file(board.ep_square)] = 1.0

    return torch.tensor(features, dtype=torch.float32)


def build_model() -> nn.Module:
    """Create the MLP with ReLU in both hidden layers.

    The final layer is linear and predicts a White-relative score in pawn units.
    """
    inputs, first_hidden, second_hidden, outputs = MODEL_WIDTHS
    return nn.Sequential(
        nn.Linear(inputs, first_hidden),
        nn.ReLU(),
        nn.Linear(first_hidden, second_hidden),
        nn.ReLU(),
        nn.Linear(second_hidden, outputs),
    )
