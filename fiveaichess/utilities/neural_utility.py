from math import isnan
from pathlib import Path

import chess
import torch

from fiveaichess.neural.encoding import encode_board
from fiveaichess.utilities.neural_model import CP_PER_PAWN, load_model
from fiveaichess.utilities.utility import Utility


class NeuralUtility(Utility):
    """CPU inference with White-relative scores bounded below Capri's mate scores."""

    MAX_SCORE_CP = 20_000

    def __init__(self, checkpoint: Path) -> None:
        self.model = load_model(checkpoint)

    @torch.inference_mode()
    def board_value(self, board: chess.Board) -> int:
        score = self.model(encode_board(board)).item() * CP_PER_PAWN
        if isnan(score):
            return 0
        return round(max(-self.MAX_SCORE_CP, min(self.MAX_SCORE_CP, score)))
