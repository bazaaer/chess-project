"""Train Capri's board-only neural evaluator on the prepared CSV splits."""

import argparse
from copy import deepcopy
import csv
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import chess
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fiveaichess.utilities.neural_model import MODEL_WIDTHS, build_model, encode_board


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def load_sample(path: Path, limit: int, seed: int) -> TensorDataset:
    """Uniformly sample rows across the entire CSV using bounded memory."""
    rng = random.Random(seed)
    sample = []
    with path.open(encoding="utf-8", newline="") as source:
        for index, row in enumerate(csv.DictReader(source)):
            if index < limit:
                sample.append((row["fen"], row["score_cp_white"]))
            else:
                slot = rng.randrange(index + 1)
                if slot < limit:
                    sample[slot] = (row["fen"], row["score_cp_white"])

    if not sample:
        raise ValueError(f"No training examples in {path}")

    features = torch.empty((len(sample), MODEL_WIDTHS[0]), dtype=torch.float32)
    targets = torch.empty((len(sample), 1), dtype=torch.float32)
    for index, (fen, score_cp) in enumerate(sample):
        features[index] = encode_board(chess.Board(fen))
        targets[index, 0] = int(score_cp) / 100
    return TensorDataset(features, targets)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    training = load_sample(args.data_dir / "train.csv", args.train_samples, args.seed)
    validation = load_sample(
        args.data_dir / "validation.csv", args.validation_samples, args.seed + 1
    )
    print(f"CPU training on {len(training):,} positions, validating on {len(validation):,}.", flush=True)

    train_batches = DataLoader(training, batch_size=args.batch_size, shuffle=True)
    validation_batches = DataLoader(validation, batch_size=args.batch_size)
    model = build_model()
    loss_function = nn.HuberLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_mae = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for features, targets in train_batches:
            optimizer.zero_grad()
            loss = loss_function(model(features), targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(features)

        model.eval()
        with torch.inference_mode():
            absolute_error = sum(
                (model(features) - targets).abs().sum().item()
                for features, targets in validation_batches
            )
        mae_cp = 100 * absolute_error / len(validation)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train Huber loss {train_loss / len(training):.4f} | "
            f"validation MAE {mae_cp:.1f} cp",
            flush=True,
        )
        if mae_cp < best_mae:
            best_mae = mae_cp
            best_state = deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("Training did not produce a finite validation error.")

    output = args.output or args.data_dir / "capri_mlp.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        checkpoint = Path(temp_dir) / output.name
        torch.save(best_state, checkpoint)
        checkpoint.replace(output)
    print(f"Saved best checkpoint to {output} (validation MAE {best_mae:.1f} cp).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/capri_training"))
    parser.add_argument("--output", type=Path, help="Checkpoint path (default: DATA_DIR/capri_mlp.pt)")
    parser.add_argument("--epochs", type=positive_int, default=5)
    parser.add_argument("--train-samples", type=positive_int, default=10_000)
    parser.add_argument("--validation-samples", type=positive_int, default=2_000)
    parser.add_argument("--batch-size", type=positive_int, default=256)
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
