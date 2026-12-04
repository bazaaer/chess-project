"""Experimental symmetric integer weight and activation quantization."""

import numpy as np

from fiveaichess.neural.cpu_inference import NumpyInference


class QuantizedInference(NumpyInference):
    def __init__(self, model, bits):
        super().__init__(model, sparse=True)
        self.limit = (1 << (bits - 1)) - 1
        self.accum_dtype = np.int32 if bits == 8 else np.int64
        self.quantized = []
        storage_dtype = np.int8 if bits == 8 else np.int16
        for weight, bias in self.layers:
            scale = float(np.abs(weight).max()) / self.limit or 1.0
            values = np.rint(weight / scale).clip(-self.limit, self.limit).astype(storage_dtype)
            self.quantized.append((values, scale, bias))
        self.integer_columns = self.quantized[0][0].T.copy()

    def forward(self, encoded):
        _, scale, bias = self.quantized[0]
        acc = self.integer_columns[encoded].sum(axis=0, dtype=self.accum_dtype)
        value = np.maximum(acc * scale + bias, 0)
        for index, (weights, weight_scale, bias) in enumerate(self.quantized[1:], 1):
            activation_scale = float(np.abs(value).max()) / self.limit or 1.0
            activation = np.rint(value / activation_scale).clip(-self.limit, self.limit)
            acc = np.matmul(weights, activation.astype(self.accum_dtype), dtype=self.accum_dtype)
            value = acc * (activation_scale * weight_scale) + bias
            if index < len(self.quantized) - 1:
                np.maximum(value, 0, out=value)
        return float(value[0])
