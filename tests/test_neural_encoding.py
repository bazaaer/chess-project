import random
import unittest

import chess
import numpy as np
import torch

from fiveaichess.neural.encoding import (
    board_bitboards,
    board_metadata,
    board_packed,
    decode_batch,
    encode_board,
    encode_board_bitboards,
)


class EncodingTests(unittest.TestCase):
    def test_feature_layout_and_legal_en_passant(self):
        board = chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1")
        features = encode_board(board)
        self.assertEqual(features.shape, (781,))
        self.assertEqual(
            features.nonzero().flatten().tolist(),
            [chess.E5, 3 * 64 + chess.A1, 3 * 64 + chess.H1, 5 * 64 + chess.E1,
             6 * 64 + chess.D5, 9 * 64 + chess.A8, 9 * 64 + chess.H8,
             11 * 64 + chess.E8, 768, 769, 770, 771, 772, 776],
        )
        pinned = chess.Board("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        self.assertFalse(encode_board(pinned)[773:].any())

    def check_batch_encoders(self, device):
        rng = random.Random(42)
        boards = [
            chess.Board(),
            chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1"),
            chess.Board("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"),
            chess.Board("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1"),
        ]
        for _ in range(4):
            board = chess.Board()
            for _ in range(50):
                if board.is_game_over():
                    break
                board.push(rng.choice(list(board.legal_moves)))
                boards.append(board.copy(stack=False))

        live = torch.stack([encode_board(board) for board in boards])
        expected = torch.stack([encode_board(chess.Board(board.fen())) for board in boards])
        metadata = torch.tensor([board_metadata(board) for board in boards], device=device)
        int64_bits = np.asarray([board_bitboards(board) for board in boards], dtype=np.uint64)
        bitboards = torch.from_numpy(int64_bits.view(np.int64)).to(device)
        packed = torch.tensor([list(board_packed(board)) for board in boards],
                              dtype=torch.uint8, device=device)
        torch.testing.assert_close(live, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.stack([encode_board_bitboards(board) for board in boards]), expected,
            rtol=0, atol=0,
        )
        torch.testing.assert_close(decode_batch(bitboards, metadata, False).cpu(), expected,
                                   rtol=0, atol=0)
        torch.testing.assert_close(decode_batch(packed, metadata, True).cpu(), expected,
                                   rtol=0, atol=0)

    def test_cpu_encoders(self):
        self.check_batch_encoders("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_encoders(self):
        self.check_batch_encoders("cuda")
