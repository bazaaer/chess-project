"""Train Capri from a prepared Parquet/binary manifest or the original CSV splits."""

import argparse
import csv
import hashlib
from dataclasses import replace
import json
from math import isfinite, sqrt
from pathlib import Path
import random
from time import perf_counter
from tempfile import TemporaryDirectory
from shutil import disk_usage

import chess
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fiveaichess.config import TrainingConfig, config_dict, load_config, save_config, tomllib
from fiveaichess.neural.encoding import ENCODING_VERSION, INPUT_WIDTH, decode_batch, encode_board
from fiveaichess.neural.measure import Measurements, synchronize
from fiveaichess.utilities.neural_model import (
    CHECKPOINT_VERSION, CP_PER_PAWN, SCORE_PERSPECTIVE, build_model, load_model,
)


def load_sample(path: Path, limit: int, seed: int) -> TensorDataset:
    """Preserve uniform bounded reservoir sampling for the original PGN/CSV pipeline."""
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
    features = torch.empty((len(sample), INPUT_WIDTH), dtype=torch.float32)
    targets = torch.empty((len(sample), 1), dtype=torch.float32)
    for index, (fen, score_cp) in enumerate(sample):
        features[index] = encode_board(chess.Board(fen))
        targets[index, 0] = int(score_cp)
    return TensorDataset(features, targets)


def resolve_device(config: TrainingConfig) -> torch.device:
    selected = config.device
    if selected == "auto":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (
            device.index is not None and device.index >= torch.cuda.device_count()
        ):
            raise ValueError(f"Requested device {device} is unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(device):
            if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
                raise ValueError(f"Device {device} does not support bf16")
    elif config.precision != "fp32" or config.pin_memory or config.non_blocking:
        raise ValueError("Mixed precision, pinned memory and asynchronous transfer require CUDA")
    return device


def make_loader(dataset, config, *, training=False, compact=True):
    return DataLoader(
        dataset, batch_size=None if compact else config.batch_size,
        shuffle=training and not compact, num_workers=config.workers,
        pin_memory=config.pin_memory, persistent_workers=training and config.workers > 0,
        multiprocessing_context="spawn" if config.workers else None,
    )


def prepare_batch(batch, format_name, config, device, mark=None):
    scores = batch[-1]
    if format_name == "csv":
        features = batch[0]
    elif format_name == "fen":
        from fiveaichess.neural.dataset import decode_fens

        features = decode_fens(batch[0])
    else:
        boards, metadata, _ = batch
        if config.decode_device == "device":
            boards = boards.to(device, non_blocking=config.non_blocking)
            metadata = metadata.to(device, non_blocking=config.non_blocking)
            if mark:
                mark("transfer_seconds")
        features = decode_batch(boards, metadata, format_name == "packed")

    if mark:
        mark("decode_seconds")
    if config.pin_memory and features.device.type == "cpu" and not features.is_pinned():
        features = features.pin_memory()
    result = (features.to(device, non_blocking=config.non_blocking),
              scores.to(device, non_blocking=config.non_blocking))
    if mark:
        mark("transfer_seconds")
    return result


def size(dataset):
    return len(dataset) if isinstance(dataset, TensorDataset) else dataset.rows


def training_data(config):
    if (config.data_dir / "manifest.json").is_file():
        from fiveaichess.neural.dataset import PositionBatches, load_manifest

        manifest = load_manifest(config.data_dir)
        training = PositionBatches(config.data_dir, manifest, "train", config.train_samples,
                                   config.batch_size, shuffle_seed=config.seed)
        validation = PositionBatches(config.data_dir, manifest, "validation",
                                     config.validation_samples, config.batch_size)
        dataset = {key: value for key, value in manifest.items() if key != "shards"}
        format_name = manifest["format"]
    else:
        training = load_sample(config.data_dir / "train.csv", config.train_samples, config.seed)
        validation = load_sample(config.data_dir / "validation.csv", config.validation_samples,
                                 config.seed + 1)
        format_name = "csv"
        dataset = {"format": format_name, "split_rule": "existing PGN game split"}
    dataset.update(directory=str(config.data_dir), train_sample_count=size(training),
                   validation_sample_count=size(validation))
    return training, validation, format_name, dataset


@torch.inference_mode()
def evaluate(model, batches, format_name, config, device, target_scale_cp):
    error_sums = torch.zeros(2, dtype=torch.float64, device=device)
    count = 0
    model.eval()
    for batch in batches:
        features, scores = prepare_batch(batch, format_name, config, device)
        errors = model(features).double() * target_scale_cp - scores
        error_sums[0] += errors.abs().sum()
        error_sums[1] += errors.square().sum()
        count += len(scores)
    absolute, squared = error_sums.tolist()
    return {"positions": count, "mae_cp": absolute / count, "rmse_cp": sqrt(squared / count)}


def progress_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".progress")


def save_progress(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staging = Path(temp) / "progress.pt"
        torch.save(state, staging)
        staging.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resume_identity(effective, dataset):
    config = config_dict(effective)
    identity = {key: value for key, value in config.items() if key not in ("epochs", "output")}
    if dataset["format"] == "csv":
        hashes = {split: file_hash(effective.data_dir / f"{split}.csv")
                  for split in ("train", "validation")}
        dataset = {**dataset, "sha256": hashes}
    return {"config": identity, "dataset": dataset}


def model_widths(model):
    return tuple(layer.out_features for layer in model if isinstance(layer, nn.Linear))[:-1]


def load_training_config(path=None, overrides=None):
    raw = {}
    if path is not None:
        with path.open("rb") as file:
            raw.update(tomllib.load(file))
    raw.update(overrides or {})
    config = load_config(TrainingConfig, overrides=raw)
    if config.warm_start is not None:
        model, scale = load_model(config.warm_start)
        widths = model_widths(model)
        if "hidden_widths" in raw and widths != config.hidden_widths:
            raise ValueError("hidden_widths conflicts with the warm-start checkpoint")
        if "target_scale_cp" in raw and scale != config.target_scale_cp:
            raise ValueError("target_scale_cp conflicts with the warm-start checkpoint")
        config = replace(config, hidden_widths=widths, target_scale_cp=scale)
    return config


def make_scheduler(optimizer, config):
    if config.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=config.scheduler_patience, min_lr=config.min_learning_rate)
    if config.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.scheduler_period, eta_min=config.min_learning_rate)
    return None


MIGRATION_FIELDS = ("scheduler", "scheduler_period", "scheduler_patience", "min_learning_rate",
                    "warm_start", "profile_batches")


def compatible_progress(state, identity):
    if state.get("version") == 2:
        return state.get("identity") == identity
    if state.get("version") == 1:
        previous = state["identity"]
        settings = {key: getattr(TrainingConfig(), key) for key in MIGRATION_FIELDS}
        return {**previous, "config": {**previous["config"], **settings}} == identity
    return False


class BatchProfile:
    def __init__(self, device):
        self.device = device
        self.totals = {}
        self.start = perf_counter()

    def mark(self, phase):
        synchronize(self.device)
        now = perf_counter()
        self.totals[phase] = self.totals.get(phase, 0.0) + now - self.start
        self.start = now


def train(config: TrainingConfig, *, verbose: bool = True, resume: bool = False,
          keep_progress: bool = True, skip_completed: bool = False) -> dict:
    device = resolve_device(config)
    effective = replace(config, device=str(device), output=config.checkpoint_path)
    output = effective.checkpoint_path
    progress = progress_path(output)
    if not resume and (output.exists() or progress.exists()):
        raise FileExistsError(f"Experiment already exists at {output}. Use --resume or a new output")
    torch.manual_seed(effective.seed)
    random.seed(effective.seed)
    prepared_at = perf_counter()
    torch.set_num_threads(effective.threads)
    training, validation, format_name, dataset = training_data(effective)
    preparation_seconds = perf_counter() - prepared_at
    compact = format_name != "csv"
    train_batches = make_loader(training, effective, training=True, compact=compact)
    validation_batches = make_loader(validation, effective, compact=compact)
    if effective.warm_start is not None and not resume:
        model, scale = load_model(effective.warm_start)
        if model_widths(model) != effective.hidden_widths or scale != effective.target_scale_cp:
            raise ValueError("Effective architecture or score scale conflicts with the warm-start checkpoint")
        model.to(device)
    else:
        model = build_model(effective.hidden_widths).to(device)
    huber_delta = effective.huber_delta * CP_PER_PAWN / effective.target_scale_cp
    loss_function = nn.HuberLoss(delta=huber_delta) if effective.loss == "huber" else nn.MSELoss()
    optimizer_type = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[effective.optimizer]
    optimizer = optimizer_type(model.parameters(), lr=effective.learning_rate)
    scheduler = make_scheduler(optimizer, effective)
    mixed = effective.precision != "fp32"
    amp_dtype = torch.bfloat16 if effective.precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=effective.precision == "fp16")
    best_state = None
    best_validation = None
    best_epoch = 0
    epochs = []
    output.parent.mkdir(parents=True, exist_ok=True)
    estimated_bytes = 40 * sum(parameter.numel() for parameter in model.parameters())
    if disk_usage(output.parent).free < estimated_bytes:
        raise OSError(f"Insufficient disk space for checkpoint staging at {output.parent}")
    identity = resume_identity(effective, dataset) if resume or keep_progress else None
    if not compact:
        train_batches.sampler.generator = torch.Generator()
    if identity is not None and effective.warm_start is not None:
        identity["warm_start_sha256"] = file_hash(effective.warm_start)
    if resume:
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if not compatible_progress(state, identity):
            raise ValueError(f"Training options or dataset differ from {progress}")
        epochs = state["epochs"]
        if effective.epochs < len(epochs):
            raise ValueError("The epoch limit is below the number of completed epochs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        best_state = state["best_state"]
        best_validation = state["best_validation"]
        best_epoch = state["best_epoch"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    if verbose:
        print(json.dumps({"device": str(device), "dataset": dataset, "training_config": config_dict(effective)}),
              flush=True)

    sidecar = output.with_suffix(output.suffix + ".toml")

    def publish_config():
        with TemporaryDirectory(dir=output.parent) as temp:
            path = Path(temp) / "training.toml"
            save_config(effective, path)
            path.replace(sidecar)

    if not sidecar.exists():
        publish_config()

    def publish_best():
        checkpoint = {
            "checkpoint_version": CHECKPOINT_VERSION, "encoding_version": ENCODING_VERSION,
            "score_perspective": SCORE_PERSPECTIVE, "target_scale_cp": effective.target_scale_cp,
            "hidden_widths": effective.hidden_widths, "activation": effective.activation,
            "training_config": config_dict(effective), "dataset": dataset,
            "validation_metrics": best_validation, "epoch": best_epoch, "state_dict": best_state,
        }
        save_progress(checkpoint, output)

    completed_at_start = len(epochs)
    for epoch in range(completed_at_start + 1, effective.epochs + 1):
        if effective.early_stopping_patience and epoch - 1 - best_epoch >= effective.early_stopping_patience:
            break
        if compact:
            training.set_epoch(epoch)
        else:
            train_batches.sampler.generator.manual_seed((effective.seed + epoch) % 2**64)
        model.train()
        train_loss = torch.zeros((), device=device)
        count = 0
        profile = BatchProfile(device) if effective.profile_batches else None
        learning_rate = optimizer.param_groups[0]["lr"]
        with Measurements(device) as phase:
            for index, batch in enumerate(train_batches):
                mark = profile.mark if profile and index < effective.profile_batches else None
                if mark:
                    mark("data_loading_seconds")
                features, scores = prepare_batch(batch, format_name, effective, device, mark)
                if effective.clip_cp is not None:
                    scores = scores.clamp(-effective.clip_cp, effective.clip_cp)
                targets = scores / effective.target_scale_cp
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=mixed):
                    loss = loss_function(model(features), targets)
                if mark:
                    mark("forward_seconds")
                scaler.scale(loss).backward()
                if mark:
                    mark("backward_seconds")
                scaler.step(optimizer)
                scaler.update()
                if mark:
                    mark("optimizer_seconds")
                train_loss += loss.detach() * len(features)
                count += len(features)
        with Measurements(device) as validation_phase:
            metrics = evaluate(model, validation_batches, format_name, effective, device,
                               effective.target_scale_cp)
        loss_value = train_loss.item() / count
        if not isfinite(loss_value) or not all(isfinite(metrics[key]) for key in ("mae_cp", "rmse_cp")):
            raise RuntimeError(f"Epoch {epoch} produced non-finite loss or validation metrics")
        if effective.scheduler == "plateau":
            scheduler.step(metrics["mae_cp"])
        elif scheduler is not None and epoch <= effective.scheduler_period:
            scheduler.step()
        entry = {
            "epoch": epoch, "train_loss": loss_value, "learning_rate": learning_rate,
            "next_learning_rate": optimizer.param_groups[0]["lr"],
            "train_positions": count, "train_positions_per_second": count / phase.report["seconds"],
            "training": phase.report, "validation": {**metrics, **validation_phase.report},
        }
        if profile is not None:
            entry["profile"] = {"batches": min(index + 1, effective.profile_batches),
                                "one_time_preparation_seconds": preparation_seconds, **profile.totals}
        epochs.append(entry)
        if verbose:
            print(json.dumps(entry), flush=True)
        improved = best_validation is None or metrics["mae_cp"] < best_validation["mae_cp"]
        if improved:
            best_validation = metrics
            best_epoch = epoch
            best_state = {key: value.detach().to(device="cpu", copy=True)
                          for key, value in model.state_dict().items()}
        if identity is not None:
            save_progress({
                "version": 2, "identity": identity, "epochs": epochs, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "python_rng": random.getstate(),
                "best_state": best_state, "best_validation": best_validation, "best_epoch": best_epoch,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }, progress)

        if improved:
            publish_best()

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")
    already_complete = (resume and skip_completed and len(epochs) == completed_at_start
                        and output.is_file() and sidecar.is_file())
    if already_complete:
        published = torch.load(output, map_location="cpu", weights_only=True)
        already_complete = (published.get("epoch") == best_epoch
                            and published.get("training_config") == config_dict(effective))
    if resume and not already_complete:
        # Recover an inference checkpoint if the previous process stopped
        # between publishing its epoch state and publishing the best weights.
        publish_best()
    if not already_complete:
        publish_config()
    duration = sum(epoch["training"]["seconds"] for epoch in epochs)
    report = {"checkpoint": str(output), "best_epoch": best_epoch,
              "best_validation": best_validation, "epochs": epochs, "training_seconds": duration,
              "train_positions_per_second": sum(ep["train_positions"] for ep in epochs) / duration}
    if verbose:
        print(json.dumps({key: value for key, value in report.items() if key != "epochs"}), flush=True)
    return report


def evaluate_test(config, checkpoint):
    from fiveaichess.neural.dataset import PositionBatches, load_manifest

    device = resolve_device(config)
    torch.set_num_threads(config.threads)
    manifest = load_manifest(config.data_dir)
    test = PositionBatches(config.data_dir, manifest, "test", config.test_samples, config.batch_size)
    model, scale = load_model(checkpoint)
    return evaluate(model.to(device), make_loader(test, config), manifest["format"], config, device, scale)


def add_training_options(parser):
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, help="Checkpoint path (default: DATA_DIR/capri_mlp.pt)")
    parser.add_argument("--hidden-widths", type=int, nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--optimizer", choices=("adam", "adamw"))
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--scheduler", choices=("constant", "plateau", "cosine"))
    parser.add_argument("--scheduler-period", type=int)
    parser.add_argument("--scheduler-patience", type=int)
    parser.add_argument("--min-learning-rate", type=float)
    parser.add_argument("--profile-batches", type=int)
    parser.add_argument("--loss", choices=("huber", "mse"))
    parser.add_argument("--huber-delta", type=float)
    parser.add_argument("--target-scale-cp", type=float)
    parser.add_argument("--clip-cp", type=float)
    parser.add_argument("--no-clip", dest="clip_cp", action="store_const", const=None)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--validation-samples", type=int)
    parser.add_argument("--test-samples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--decode-device", choices=("cpu", "device"))
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction)
    parser.add_argument("--non-blocking", action=argparse.BooleanOptionalAction)
    parser.add_argument("--early-stopping-patience", type=int)


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--save-progress", action="store_true", help="Save atomic epoch recovery state")
    parser.add_argument("--resume", action="store_true", help="Resume from the adjacent .pt.progress file")
    parser.add_argument("--test-checkpoint", type=Path, help="Evaluate a selected model on the held-out split")
    add_training_options(parser)
    overrides = vars(parser.parse_args())
    test_checkpoint = overrides.pop("test_checkpoint", None)
    resume = overrides.pop("resume", False)
    overrides.pop("save_progress", None)
    try:
        config = load_training_config(overrides.pop("config", None), overrides)
        if test_checkpoint:
            print(json.dumps({"test": evaluate_test(config, test_checkpoint)}, indent=2))
        else:
            train(config, resume=resume)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
