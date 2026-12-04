"""Capri's board-only MLP and checkpoint contract."""

from math import isfinite
from pathlib import Path

import torch
from torch import nn

from fiveaichess.neural.encoding import ENCODING_VERSION, INPUT_WIDTH, encode_board


MODEL_WIDTHS = (INPUT_WIDTH, 128, 32, 1)
CHECKPOINT_VERSION = 1
CP_PER_PAWN = 100
SCORE_PERSPECTIVE = "white"


def build_model(hidden_widths: tuple[int, ...] = MODEL_WIDTHS[1:-1]) -> nn.Module:
    """Create an MLP with ReLU hidden layers and a linear pawn-unit output."""
    if not hidden_widths or any(type(width) is not int or width < 1 for width in hidden_widths):
        raise ValueError("Provide at least one positive integer hidden-layer width")
    widths = (INPUT_WIDTH, *hidden_widths, 1)
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(inputs, outputs))
        if index + 1 < len(widths) - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def load_model(checkpoint: Path) -> tuple[nn.Module, float]:
    """Load a versioned checkpoint or the original baseline state dict on CPU."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "checkpoint_version" in payload:
        expected = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "encoding_version": ENCODING_VERSION,
            "score_perspective": SCORE_PERSPECTIVE,
            "activation": "relu",
        }
        for field, value in expected.items():
            if payload.get(field) != value:
                raise ValueError(f"Unsupported checkpoint {field}: {payload.get(field)!r}")
        model = build_model(tuple(payload["hidden_widths"]))
        state = payload["state_dict"]
        scale = payload.get("target_scale_cp")
        if type(scale) not in (int, float) or not isfinite(scale) or scale <= 0:
            raise ValueError(f"Unsupported checkpoint target_scale_cp: {scale!r}")
    else:
        model = build_model()
        state = payload
        scale = CP_PER_PAWN
    model.load_state_dict(state)
    return model.eval(), float(scale)
