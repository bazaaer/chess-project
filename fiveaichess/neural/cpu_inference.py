"""Portable FP32 inference using checkpoint weights and reusable work buffers."""

import chess
import numpy as np
from torch import nn

from fiveaichess.neural.encoding import INPUT_WIDTH, NO_EP, board_bitboards, board_metadata


def active_features(board):
    indices = [
        plane * 64 + square
        for plane, mask in enumerate(board_bitboards(board))
        for square in chess.scan_forward(mask)
    ]
    flags, ep = board_metadata(board)
    indices.extend(768 + bit for bit in chess.scan_forward(flags))
    if ep != NO_EP:
        indices.append(773 + (ep & 7))
    return indices


class NumpyInference:
    def __init__(self, model, sparse=False):
        self.layers = [(layer.weight.detach().numpy().copy(), layer.bias.detach().numpy().copy())
                       for layer in model if isinstance(layer, nn.Linear)]
        self.buffers = [np.empty_like(bias) for _, bias in self.layers]
        self.columns = self.layers[0][0].T.copy() if sparse else None
        self.input = None if sparse else np.zeros(INPUT_WIDTH, dtype=np.float32)

    def prepare(self, board):
        indices = active_features(board)
        if self.input is None:
            return indices
        self.input.fill(0)
        self.input[indices] = 1
        return self.input

    def first_layer(self, indices):
        return self.columns[indices].sum(axis=0) + self.layers[0][1]

    def forward(self, encoded):
        if self.columns is not None:
            return self.tail(self.first_layer(encoded))
        return self.run_layers(encoded, 0)

    def tail(self, accumulator):
        np.maximum(accumulator, 0, out=self.buffers[0])
        return self.run_layers(self.buffers[0], 1)

    def run_layers(self, source, start):
        for index in range(start, len(self.layers)):
            weight, bias = self.layers[index]
            dest = self.buffers[index]
            # This contraction avoids a threaded BLAS launch for a single vector.
            np.einsum("ij,j->i", weight, source, out=dest)
            dest += bias
            if index < len(self.layers) - 1:
                np.maximum(dest, 0, out=dest)
            source = dest
        return float(source[0])
