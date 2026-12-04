"""Shared feature order and compact record encoders for standard chess."""

import chess
import torch
from torch import Tensor


INPUT_WIDTH = 781
ENCODING_VERSION = 1
NO_EP = 255
PLANES = tuple(
    (color, piece) for color in (chess.WHITE, chess.BLACK) for piece in chess.PIECE_TYPES
)


def board_metadata(board: chess.Board) -> tuple[int, int]:
    """Pack White to move and KQkq in five bits, followed by the legal EP square."""
    rights = (
        board.turn == chess.WHITE,
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    flags = sum(right << bit for bit, right in enumerate(rights))
    ep = board.ep_square if board.has_legal_en_passant() else NO_EP
    return flags, ep


def board_bitboards(board: chess.Board) -> tuple[int, ...]:
    return tuple(board.pieces_mask(piece, color) for color, piece in PLANES)


def board_packed(board: chess.Board) -> bytes:
    packed = bytearray(32)
    for square, piece in board.piece_map().items():
        code = piece.piece_type + (0 if piece.color == chess.WHITE else 6)
        packed[square // 2] |= code << (4 * (square % 2))
    return bytes(packed)


def _live_features(board: chess.Board) -> list[float]:
    features = [0.0] * INPUT_WIDTH
    flags, ep = board_metadata(board)
    features[768:773] = [float((flags >> bit) & 1) for bit in range(5)]
    if ep != NO_EP:
        features[773 + chess.square_file(ep)] = 1.0
    return features


def encode_board(board: chess.Board) -> Tensor:
    """Encode the current board directly using the original piece_map baseline."""
    features = _live_features(board)
    for square, piece in board.piece_map().items():
        plane = piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)
        features[plane * 64 + square] = 1.0
    return torch.tensor(features, dtype=torch.float32)


def encode_board_bitboards(board: chess.Board) -> Tensor:
    """Direct CPU alternative for single-position inference experiments."""
    features = _live_features(board)
    for plane, mask in enumerate(board_bitboards(board)):
        for square in chess.scan_forward(mask):
            features[plane * 64 + square] = 1.0
    return torch.tensor(features, dtype=torch.float32)


def decode_batch(boards: Tensor, metadata: Tensor, packed: bool) -> Tensor:
    """Decode [B,32] uint8 nibble or [B,12] int64 bitboard rows on their device.

    Bitboards are transported as signed int64 bit patterns. Arithmetic right
    shifts followed by masking also recover bit 63 from a negative pattern.
    """
    device = boards.device
    if packed:
        squares = torch.stack((boards & 15, boards >> 4), dim=-1).flatten(1)
        codes = torch.arange(1, 13, device=device, dtype=torch.uint8)
        pieces = squares[:, None, :] == codes[None, :, None]
    else:
        shifts = torch.arange(64, device=device)
        pieces = ((boards[..., None] >> shifts) & 1).bool()

    flags, ep = metadata.unbind(dim=1)
    rights = ((flags[:, None] >> torch.arange(5, device=device)) & 1).bool()
    files = (ep[:, None] & 7) == torch.arange(8, device=device)
    files &= ep[:, None] < 64
    return torch.cat((pieces.flatten(1), rights, files), dim=1).float()
