from pathlib import Path

import chess
import torch

from fiveaichess.utilities.neural_model import build_model, encode_board
from fiveaichess.utilities.utility import Utility


class NeuralUtility(Utility):
    """Evaluate positions in White-relative centipawns with trained weights."""

    def __init__(self, checkpoint: Path) -> None:
        self.model = build_model()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def board_value(self, board: chess.Board) -> int:
        pawns = self.model(encode_board(board)).item()
        return round(pawns * 100)
