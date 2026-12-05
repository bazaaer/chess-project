"""Incremental Zobrist keys and a bounded, per-search transposition table."""

from dataclasses import dataclass
from random import Random
from sys import getsizeof

import chess


MASK = (1 << 64) - 1
_rng = Random(82901)
PIECES = tuple(tuple(_rng.getrandbits(64) for _ in range(64)) for _ in range(12))
CASTLING = tuple(_rng.getrandbits(64) for _ in range(64))
EN_PASSANT = tuple(_rng.getrandbits(64) for _ in range(8)) + (0,)
WHITE_TO_MOVE = _rng.getrandbits(64)
MATE_THRESHOLD = 90_000
ENTRY_BUDGET_BYTES = 1024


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

    def signature(self, turn):
        return self.pieces, self.rights, self.ep, turn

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


@dataclass(frozen=True, slots=True)
class Entry:
    key: int
    context: int
    halfmove: int
    depth: int
    score: float
    bound: str
    move: chess.Move | None
    position: tuple | None = None
    generation: int = 0


class TranspositionTable:
    def __init__(self, entries, memory_mib=None):
        if memory_mib is not None:
            entries = min(entries, memory_mib * 1024**2 // ENTRY_BUDGET_BYTES)
        self.entries = [None] * entries
        self.generation = 0
        self.probes = self.hits = self.useful = self.cutoffs = self.replacements = 0
        self.collisions = self.filled = 0

    def get(self, key, position=None):
        self.probes += 1
        entry = self.entries[key % len(self.entries)]
        if entry is None or entry.key != key:
            return None
        if position is not None and entry.position != position:
            self.collisions += 1
            return None
        self.hits += 1
        return entry

    def store(self, entry):
        slot = entry.key % len(self.entries)
        previous = self.entries[slot]
        if previous is None:
            self.filled += 1
        elif previous.depth > entry.depth and previous.generation == entry.generation:
            return
        else:
            self.replacements += 1
        self.entries[slot] = entry

    def diagnostics(self):
        return {
            "tt_probes": self.probes, "tt_position_hits": self.hits,
            "tt_hits": self.useful, "tt_cutoffs": self.cutoffs,
            "tt_collisions": self.collisions, "tt_replacements": self.replacements,
            "tt_capacity": len(self.entries), "tt_filled": self.filled,
            "tt_memory_estimate_bytes": getsizeof(self.entries) + self.filled * (ENTRY_BUDGET_BYTES - 8),
        }


def usable_bound(entry, context, clock, depth, ply, alpha, beta):
    if entry.depth < depth or entry.context != context or entry.halfmove != clock:
        return None
    value = search_score(entry.score, ply)
    if (entry.bound == "exact" or (entry.bound == "lower" and value >= beta)
            or (entry.bound == "upper" and value <= alpha)):
        return value
    return None
