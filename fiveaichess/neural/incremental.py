"""One accumulator per search, with reversible updates for standard chess."""

import chess

from fiveaichess.neural.cpu_inference import active_features
from fiveaichess.neural.encoding import NO_EP, board_bitboards, board_metadata


class IncrementalSearch:
    def __init__(self, utility, board):
        self.utility = utility
        self.board = board
        self.masks = board_bitboards(board)
        self.flags, self.ep = board_metadata(board)
        self.accumulator = utility.cpu.first_layer(active_features(board))
        self.stack = []

    def push(self, move):
        self.board.push(move)
        try:
            masks = board_bitboards(self.board)
            flags, ep = board_metadata(self.board)
            previous = self.accumulator
            updated = previous.copy()
            columns = self.utility.cpu.columns
            for plane, (before, after) in enumerate(zip(self.masks, masks)):
                offset = plane * 64
                for square in chess.scan_forward(before & ~after):
                    updated -= columns[offset + square]
                for square in chess.scan_forward(after & ~before):
                    updated += columns[offset + square]
            for bit in chess.scan_forward(self.flags ^ flags):
                if flags & (1 << bit):
                    updated += columns[768 + bit]
                else:
                    updated -= columns[768 + bit]
            if self.ep != ep:
                if self.ep != NO_EP:
                    updated -= columns[773 + (self.ep & 7)]
                if ep != NO_EP:
                    updated += columns[773 + (ep & 7)]
            self.stack.append((self.masks, self.flags, self.ep, previous))
            self.masks, self.flags, self.ep, self.accumulator = masks, flags, ep, updated
        except BaseException:
            self.board.pop()
            raise

    def pop(self):
        self.board.pop()
        self.masks, self.flags, self.ep, self.accumulator = self.stack.pop()

    def predict(self):
        return self.utility.cpu.tail(self.accumulator)

    def evaluate(self, _board):
        return self.utility.to_score(self.predict())
