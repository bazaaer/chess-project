from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess
import torch

from fiveaichess.config import TrainingConfig
from scripts.run_experiments import available_cpus, run
from scripts.train_neural_model import load_training_config, progress_path, save_progress, train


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
            config = TrainingConfig(data_dir=path, epochs=1, batch_size=2, seed=19, threads=1,
                                    scheduler="cosine", scheduler_period=4, min_learning_rate=0.0001)
            train(config, verbose=False, keep_progress=True)
            continued = replace(config, epochs=2)
            result = train(continued, verbose=False, resume=True)
            self.assertEqual([epoch["epoch"] for epoch in result["epochs"]], [1, 2])
            self.assertLess(result["epochs"][1]["learning_rate"], result["epochs"][0]["learning_rate"])
            with self.assertRaises(FileExistsError):
                train(config, verbose=False)
            recorded = progress_path(config.checkpoint_path).read_bytes()
            with patch("scripts.train_neural_model.torch.save", side_effect=OSError("interruption")):
                with self.assertRaises(OSError):
                    save_progress({}, progress_path(config.checkpoint_path))
            self.assertEqual(progress_path(config.checkpoint_path).read_bytes(), recorded)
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

    def test_warm_start_uses_authoritative_architecture(self):
        from fiveaichess.utilities.neural_model import build_model

        with TemporaryDirectory() as temp:
            path = Path(temp)
            source = path / "reference.pt"
            torch.save({
                "checkpoint_version": 1, "encoding_version": 1, "score_perspective": "white",
                "activation": "relu", "target_scale_cp": 120.0, "hidden_widths": (16, 5),
                "state_dict": build_model((16, 5)).state_dict(),
            }, source)
            settings = {"warm_start": source, "data_dir": path, "epochs": 1,
                        "scheduler": "plateau", "profile_batches": 1}
            for split in ("train", "validation"):
                (path / f"{split}.csv").write_text(f"fen,score_cp_white\n{chess.STARTING_FEN},40\n")
            config = load_training_config(overrides=settings)
            self.assertEqual((config.hidden_widths, config.target_scale_cp), ((16, 5), 120))
            with self.assertRaisesRegex(ValueError, "hidden_widths conflicts"):
                load_training_config(overrides={**settings, "hidden_widths": (128, 32)})
            result = train(config, verbose=False)
            self.assertIn("optimizer_seconds", result["epochs"][0]["profile"])
            self.assertEqual(torch.load(config.checkpoint_path, weights_only=True)["hidden_widths"], (16, 5))

    def test_discovery_missing_and_node_limits(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            plan = path / "plan.toml"
            plan.write_text(
                "calls = 1\ndepth = 1\nmovetime_ms = 1\nnodes = 3\nmax_plies = 1\n"
                "ablation_reference = 'material'\ntournaments = false\n"
                "discover = ['missing/*.pt']\n[[engine]]\nname = 'absent'\ncheckpoint = 'missing.pt'\n"
                "[[engine]]\nname = 'material-copy'\n", encoding="utf-8",
            )
            report = run(plan, path / "report")
            self.assertEqual(set(report["matches"]), {"depth", "time", "nodes"})
            self.assertIn("ablation-combined", report["search"]["nodes"])
            self.assertFalse(report["matches"]["nodes"])
            self.assertIn("absent", report["skipped"])
            self.assertIn("missing/*.pt", report["skipped"])
            self.assertTrue((path / "report/games.pgn").is_file())

    def test_interruption_after_latest_recovers_best(self):
        from scripts.train_neural_model import progress_path

        with TemporaryDirectory() as temp:
            path = Path(temp)
            content = f"fen,score_cp_white\n{chess.STARTING_FEN},60\n"
            for split in ("train", "validation"):
                (path / f"{split}.csv").write_text(content, encoding="utf-8")
            config = TrainingConfig(data_dir=path, epochs=1, threads=1)

            def stop_before_best(state, destination):
                if destination == config.checkpoint_path:
                    raise KeyboardInterrupt
                save_progress(state, destination)

            with patch("scripts.train_neural_model.save_progress", side_effect=stop_before_best):
                with self.assertRaises(KeyboardInterrupt):
                    train(config, verbose=False)
            self.assertTrue(progress_path(config.checkpoint_path).is_file())
            self.assertFalse(config.checkpoint_path.exists())
            self.assertTrue(config.checkpoint_path.with_suffix(".pt.toml").is_file())
            result = train(config, verbose=False, resume=True, skip_completed=True)
            self.assertTrue(config.checkpoint_path.is_file())
            self.assertEqual(len(result["epochs"]), 1)

    def test_cpu_count_respects_container_quota(self):
        with patch("scripts.run_experiments.os.sched_getaffinity", return_value=set(range(8)),
                   create=True):
            with patch("scripts.run_experiments.Path.read_text", return_value="200000 100000"):
                self.assertEqual(available_cpus(), 2)
            with patch("scripts.run_experiments.Path.read_text", return_value="max 100000"):
                self.assertEqual(available_cpus(), 8)
