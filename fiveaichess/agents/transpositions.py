"""Incremental Zobrist keys and a bounded, per-search transposition table."""

from dataclasses import dataclass
from random import Random

import chess


MASK = (1 << 64) - 1
_rng = Random(82901)
PIECES = tuple(tuple(_rng.getrandbits(64) for _ in range(64)) for _ in range(12))
CASTLING = tuple(_rng.getrandbits(64) for _ in range(64))
EN_PASSANT = tuple(_rng.getrandbits(64) for _ in range(8)) + (0,)
WHITE_TO_MOVE = _rng.getrandbits(64)
MATE_THRESHOLD = 90_000


def metadata(board):
    rights = board.clean_castling_rights()
    ep = chess.square_file(board.ep_square) if board.has_legal_en_passant() else 8
    return rights, ep


def masks(board):
    pieces = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    return tuple(piece & board.occupied_co[color] for color in (chess.WHITE, chess.BLACK)
                 for piece in pieces)


def xor_pieces(key, before, after):
    for old, new, keys in zip(before, after, PIECES):
        for square in chess.scan_forward(old ^ new):
            key ^= keys[square]
    return key


def zobrist(board):
    rights, ep = metadata(board)
    key = EN_PASSANT[ep] ^ (WHITE_TO_MOVE if board.turn else 0)
    for square in chess.scan_forward(rights):
        key ^= CASTLING[square]
    return xor_pieces(key, (0,) * 12, masks(board))


def history_token(key):
    # A commutative multiset fingerprint with multiplicity, unlike XOR alone.
    key = ((key ^ (key >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    key = ((key ^ (key >> 27)) * 0x94D049BB133111EB) & MASK
    return key ^ (key >> 31)


class PositionKeys:
    def __init__(self, board):
        self.key = zobrist(board)
        self.pieces = masks(board)
        self.rights, self.ep = metadata(board)
        self.context = history_token(self.key)
        previous = board.copy()
        while previous.move_stack:
            move = previous.pop()
            if previous.is_irreversible(move):
                break
            self.context = (self.context + history_token(zobrist(previous))) & MASK
        self.stack = []

    def advance(self, board):
        pieces = masks(board)
        rights, ep = metadata(board)
        key = xor_pieces(self.key ^ WHITE_TO_MOVE ^ EN_PASSANT[self.ep] ^ EN_PASSANT[ep],
                         self.pieces, pieces)
        for square in chess.scan_forward(self.rights ^ rights):
            key ^= CASTLING[square]
        token = history_token(key)
        context = token
        if board.halfmove_clock and self.rights == rights and self.ep == 8:
            context = (self.context + token) & MASK
        self.stack.append((self.key, self.pieces, self.rights, self.ep, self.context))
        self.key, self.pieces, self.rights, self.ep, self.context = key, pieces, rights, ep, context

    def restore(self):
        self.key, self.pieces, self.rights, self.ep, self.context = self.stack.pop()


def stored_score(score, ply):
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def search_score(score, ply):
    return stored_score(score, -ply)


@dataclass(frozen=True)
class Entry:
    key: int
    context: int
    halfmove: int
    depth: int
    score: float
    bound: str
    move: chess.Move


class TranspositionTable:
    def __init__(self, entries):
        self.entries = [None] * entries

    def get(self, key):
        entry = self.entries[key % len(self.entries)]
        return entry if entry is not None and entry.key == key else None

    def store(self, entry):
        slot = entry.key % len(self.entries)
        previous = self.entries[slot]
        if (previous is None or previous.key != entry.key or previous.context != entry.context
                or previous.halfmove != entry.halfmove or previous.depth <= entry.depth):
            self.entries[slot] = entry
