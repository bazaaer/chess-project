import time
import random

import chess

from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility

class capri(Agent):

    name = "Capri"
    author = "Lander & Alec"

    def __init__(self, utility: Utility, time_limit_move: float):
        super().__init__(utility, time_limit_move)
        # initialize your agent with additional parameters if needed

    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
