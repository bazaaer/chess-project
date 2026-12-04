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

    def __init__(self, checkpoint: Path, encoder: str = "piece-map") -> None:
        self.encode = {"piece-map": encode_board, "bitboards": encode_board_bitboards}[encoder]
        self.model, self.target_scale_cp = load_model(checkpoint)

    @torch.inference_mode()
    def board_value(self, board: chess.Board) -> int:
        score = self.model(self.encode(board)).item() * self.target_scale_cp
        if isnan(score):
            return 0
        return round(max(-self.MAX_SCORE_CP, min(self.MAX_SCORE_CP, score)))
