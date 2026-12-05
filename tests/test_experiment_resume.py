from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import chess
import torch

from fiveaichess.config import TrainingConfig
from scripts.run_experiments import run
from scripts.train_neural_model import progress_path, train


class ExperimentTests(unittest.TestCase):
    def test_epoch_resume_matches_continuous_training_and_validates_settings(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            board = chess.Board()
            rows = []
            for move in ("e2e4", "e7e5", "g1f3", "b8c6"):
                board.push_uci(move)
                rows.append(f"{board.fen()},{len(rows) * 47}\n")
            for split in ("train", "validation"):
                (path / f"{split}.csv").write_text("fen,score_cp_white\n" + "".join(rows), encoding="utf-8")
            config = TrainingConfig(data_dir=path, epochs=1, batch_size=2, seed=19, threads=1)
            train(config, verbose=False, keep_progress=True)
            continued = replace(config, epochs=2)
            result = train(continued, verbose=False, resume=True)
            self.assertEqual([epoch["epoch"] for epoch in result["epochs"]], [1, 2])
            with self.assertRaisesRegex(ValueError, "differ"):
                train(replace(continued, batch_size=3), verbose=False, resume=True)
            continuous = replace(continued, output=path / "continuous.pt")
            train(continuous, verbose=False, keep_progress=True)
            resumed = torch.load(progress_path(config.checkpoint_path), weights_only=True)["model"]
            full = torch.load(progress_path(continuous.checkpoint_path), weights_only=True)["model"]
            for name in resumed:
                torch.testing.assert_close(resumed[name], full[name], atol=0, rtol=0)

    def test_runner_reports_balanced_games_at_both_limits(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            openings = root / "positions.fen"
            openings.write_text(chess.STARTING_FEN + "\n", encoding="utf-8")
            plan = root / "plan.toml"
            plan.write_text(
                f"openings = '{openings.as_posix()}'\n"
                "calls = 2\ndepth = 1\nmovetime_ms = 1\nmax_plies = 2\n"
                "[[engine]]\nname = 'second'\n", encoding="utf-8",
            )
            output = root / "run"
            result = run(plan, output)
            self.assertTrue((output / "report.csv").is_file())
            self.assertTrue((output / "report.json").is_file())
            for mode in ("depth", "time"):
                games = result["matches"][mode][0]["games"]
                self.assertEqual([(g["white"], g["black"]) for g in games],
                                 [("material", "second"), ("second", "material")])

    def test_runner_manages_multiple_checkpoint_jobs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = "fen,score_cp_white\n" + chess.STARTING_FEN + ",120\n"
            for filename in ("train.csv", "validation.csv"):
                (root / filename).write_text(data, encoding="utf-8")
            for name in ("first", "second"):
                (root / f"{name}.toml").write_text(
                    f"data_dir = '{root.as_posix()}'\nepochs = 1\n",
                    encoding="utf-8",
                )
            plan = root / "plan.toml"
            plan.write_text(
                "calls = 1\n" + "".join(
                    f"[[training]]\nname = '{name}'\nconfig = '{(root / (name + '.toml')).as_posix()}'\n"
                    for name in ("first", "second")
                ), encoding="utf-8",
            )
            output = root / "run"
            initial = run(plan, output)
            resumed = run(plan, output)
            self.assertEqual(set(resumed["training"]), {"first", "second"})
            for name, report in resumed["training"].items():
                checkpoint = Path(report["checkpoint"])
                self.assertTrue(checkpoint.is_file())
                self.assertTrue(progress_path(checkpoint).is_file())
                self.assertEqual(initial["training"][name]["epochs"], report["epochs"])
