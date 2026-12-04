from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fiveaichess.config import (
    InferenceConfig, PreprocessingConfig, TrainingConfig, load_config, save_config,
)


class ConfigTests(unittest.TestCase):
    def test_defaults_and_precedence(self):
        self.assertEqual(load_config(TrainingConfig).hidden_widths, (128, 32))
        self.assertEqual(load_config(PreprocessingConfig).split_percentages, (90, 5, 5))
        self.assertEqual(load_config(InferenceConfig).time_budget_seconds, 5.0)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "training.toml"
            path.write_text('epochs = 8\nhidden_widths = [64, 32]\nloss = "mse"\n', encoding="utf-8")
            config = load_config(TrainingConfig, path, {"epochs": 3, "loss": "huber"})
            self.assertEqual(config.epochs, 3)
            self.assertEqual(config.loss, "huber")
            self.assertEqual(config.hidden_widths, (64, 32))
            self.assertEqual(config.batch_size, 256)
            save_config(config, path)
            self.assertEqual(load_config(TrainingConfig, path), config)

    def test_invalid_and_unsupported_configuration(self):
        for config_type, key, value in (
            (TrainingConfig, "hidden_widths", [64, 0]),
            (TrainingConfig, "epochs", True),
            (TrainingConfig, "loss", "custom"),
            (TrainingConfig, "activation", "gelu"),
            (TrainingConfig, "clip_cp", float("inf")),
            (TrainingConfig, "huber_delta", 0.0),
            (TrainingConfig, "precision", "fp16"),
            (InferenceConfig, "device", "cuda"),
            (InferenceConfig, "hidden_widths", [128, 32]),
            (InferenceConfig, "neural_stopping", True),
            (InferenceConfig, "soft_time_fraction", 1.1),
            (PreprocessingConfig, "split_percentages", [80, 5, 5]),
            (PreprocessingConfig, "workers", -1),
            (PreprocessingConfig, "compression", "unsupported"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key if key != "precision" else "CUDA"):
                load_config(config_type, overrides={key: value})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "training.toml"
            path.write_text('epochs = "wrong"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "epochs"):
                load_config(TrainingConfig, path, {"epochs": 1})
