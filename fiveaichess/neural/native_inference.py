"""Optional C++ FP32 backend with runtime AVX2 dispatch."""

import ctypes as c

import numpy as np

from fiveaichess.neural.cpu_inference import NumpyInference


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
        self.indices = np.empty(781, dtype=np.int32)
        self.index_ptr = self.indices.ctypes.data_as(int_ptr)
        self.column_ptr = self.columns.ctypes.data_as(float_ptr)

    def prepare(self, board):
        indices = super().prepare(board)
        self.indices[:len(indices)] = indices
        return len(indices)

    def forward(self, encoded):
        return self.predict(self.column_ptr, self.index_ptr, encoded, self.weights, self.biases,
                            self.scratch, self.widths, len(self.layers), self.avx2)
