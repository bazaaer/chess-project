"""Optional C++ FP32 backend with runtime AVX2 dispatch."""

import ctypes as c
import chess

import numpy as np

from fiveaichess.neural.cpu_inference import NumpyInference
from fiveaichess.neural.encoding import NO_EP, board_metadata


class NativeInference(NumpyInference):
    def __init__(self, model, library, use_avx2):
        super().__init__(model, sparse=True)
        self.library = c.CDLL(str(library.resolve()))
        self.library.capri_has_avx2.argtypes = []
        self.library.capri_has_avx2.restype = c.c_int
        self.avx2 = int(use_avx2 and self.library.capri_has_avx2())
        self.predict = self.library.capri_predict
        float_ptr = c.POINTER(c.c_float)
        int_ptr = c.POINTER(c.c_int32)
        self.predict.argtypes = [
            float_ptr, int_ptr, c.c_int, c.POINTER(float_ptr), c.POINTER(float_ptr),
            c.POINTER(float_ptr), int_ptr, c.c_int, c.c_int,
        ]
        self.predict.restype = c.c_float
        pointers = float_ptr * len(self.layers)
        self.weights = pointers(*(w.ctypes.data_as(float_ptr) for w, _ in self.layers))
        self.biases = pointers(*(b.ctypes.data_as(float_ptr) for _, b in self.layers))
        self.scratch = pointers(*(a.ctypes.data_as(float_ptr) for a in self.buffers))
        self.widths = (c.c_int32 * (len(self.layers) + 1))(
            self.layers[0][0].shape[1], *(b.size for _, b in self.layers),
        )
        self.indices = np.empty(70, dtype=np.int32)
        self.index_ptr = self.indices.ctypes.data_as(int_ptr)
        self.column_ptr = self.columns.ctypes.data_as(float_ptr)

    def prepare(self, board):
        indices = super().prepare(board)
        self.indices[:len(indices)] = indices
        return len(indices)

    def forward(self, encoded):
        return self.predict(self.column_ptr, self.index_ptr, encoded, self.weights, self.biases,
                            self.scratch, self.widths, len(self.layers), self.avx2)


class NativeBitboardInference(NativeInference):
    """Pass the live board masks directly across the native boundary."""

    def __init__(self, model, library):
        super().__init__(model, library, use_avx2=True)
        self.predict_bitboards = self.library.capri_predict_bitboards
        signature = self.predict.argtypes
        self.predict_bitboards.argtypes = [*([c.c_uint64] * 7), c.c_int, c.c_int,
                                           signature[0], *signature[3:]]
        self.predict_bitboards.restype = c.c_float

    def prepare(self, board):

        if board.chess960:
            flags, ep = board_metadata(board)
        else:
            rights = board.clean_castling_rights()
            flags = (int(board.turn)
                     | (bool(rights & chess.BB_H1) << 1)
                     | (bool(rights & chess.BB_A1) << 2)
                     | (bool(rights & chess.BB_H8) << 3)
                     | (bool(rights & chess.BB_A8) << 4))
            ep = board.ep_square if board.ep_square is not None and board.has_legal_en_passant() else NO_EP
        return (board.pawns, board.knights, board.bishops, board.rooks, board.queens,
                board.kings, board.occupied_co[chess.WHITE], flags, ep)

    def forward(self, encoded):
        return self.predict_bitboards(*encoded, self.column_ptr, self.weights, self.biases,
                                     self.scratch, self.widths, len(self.layers), self.avx2)
