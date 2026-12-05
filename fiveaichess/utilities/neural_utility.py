from math import isnan
from pathlib import Path

import chess
import torch

from fiveaichess.neural.encoding import encode_board, encode_board_bitboards
from fiveaichess.utilities.neural_model import load_model
from fiveaichess.utilities.utility import Utility


class NeuralUtility(Utility):
    """CPU inference with White-relative scores bounded below Capri's mate scores."""

    MAX_SCORE_CP = 20_000

    def __init__(self, checkpoint: Path, encoder: str = "piece-map", backend: str = "torch", native_library: Path | None = None) -> None:
        self.encode = {"piece-map": encode_board, "bitboards": encode_board_bitboards}[encoder]
        self.model, self.target_scale_cp = load_model(checkpoint)
        self.backend = backend
        self.cpu = None
        if backend.startswith("native"):
            from fiveaichess.neural.native_inference import NativeBitboardInference, NativeInference

            if native_library is None:
                raise ValueError("A native library path is required")
            if backend.startswith("native-incremental"):
                from fiveaichess.neural.native_inference import NativeIncrementalInference

                self.cpu = NativeIncrementalInference(
                    self.model, native_library, use_avx2=backend == "native-incremental")
            elif backend == "native-bitboards":
                self.cpu = NativeBitboardInference(self.model, native_library)
            else:
                self.cpu = NativeInference(self.model, native_library, use_avx2=backend == "native")
        elif backend in ("int8", "int16"):
            from fiveaichess.neural.quantized_inference import QuantizedInference

            self.cpu = QuantizedInference(self.model, bits=int(backend[3:]))
        elif backend != "torch":
            from fiveaichess.neural.cpu_inference import NumpyInference

            self.cpu = NumpyInference(self.model, sparse=backend in ("sparse", "incremental"))

    def start_search(self, board):
        if self.backend.startswith("native-incremental"):
            from fiveaichess.neural.native_inference import NativeSearch

            return NativeSearch(self, board)
        if self.backend == "incremental":
            from fiveaichess.neural.incremental import IncrementalSearch

            return IncrementalSearch(self, board)
        return None

    def board_value(self, board: chess.Board) -> int:
        return self.to_score(self.predict(board))

    def predict(self, board: chess.Board) -> float:
        if self.cpu is not None:
            return self.cpu.forward(self.cpu.prepare(board))
        return self.predict_torch(board)

    @torch.inference_mode()
    def predict_torch(self, board: chess.Board) -> float:
        return self.model(self.encode(board)).item()

    def to_score(self, prediction: float) -> int:
        score = prediction * self.target_scale_cp
        if isnan(score):
            return 0
        return round(max(-self.MAX_SCORE_CP, min(self.MAX_SCORE_CP, score)))
