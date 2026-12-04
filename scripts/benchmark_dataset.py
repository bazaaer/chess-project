"""Measure four representations of the same local dataset subset."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import torch

from fiveaichess.config import FORMATS, PreprocessingConfig, TrainingConfig, load_config, save_config
from fiveaichess.neural.dataset import PositionBatches, source_files
from fiveaichess.neural.measure import Measurements, synchronize
from scripts.preprocess_dataset import run_preprocessing
from scripts.train_neural_model import make_loader, prepare_batch, resolve_device, train


def measure_reading(batches, config):
    positions = 0
    with Measurements() as phase:
        for batch in make_loader(batches, config):
            positions += len(batch[-1])
    return {"positions": positions, "positions_per_second": positions / phase.report["seconds"],
            **phase.report}


def measure_decoding(batches, format_name, config, device):
    positions, elapsed = 0, 0.0
    with Measurements(device) as phase:
        for batch in batches:
            # Warm the first batch. Host parsing/decoding and transfers are timed
            # here, while Arrow reads and worker startup are outside the timer.
            if not positions:
                prepare_batch(batch, format_name, config, device)
                synchronize(device)
            start = perf_counter()
            prepare_batch(batch, format_name, config, device)
            synchronize(device)
            elapsed += perf_counter() - start
            positions += len(batch[-1])
    return {**phase.report, "positions": positions, "decode_and_transfer_seconds": elapsed,
            "positions_per_second": positions / elapsed}


def benchmark(preprocess_config, training_config, output, storage_budget, projected_positions):
    source = preprocess_config.source
    if source.is_dir() and output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Benchmark output must be outside the raw Parquet source directory")
    source_bytes = sum(path.stat().st_size for path in source_files(source))
    if source_bytes >= storage_budget:
        raise ValueError("Raw files already exhaust the benchmark storage budget")
    device = resolve_device(training_config)
    training_config = replace(training_config, device=str(device))
    torch.set_num_threads(training_config.threads)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "machine": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "cpu_count": os.cpu_count(), "device": str(device),
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "storage_budget_bytes": storage_budget, "raw_source_bytes": source_bytes,
        "projected_positions": projected_positions, "formats": {},
    }
    remaining = storage_budget - source_bytes
    fingerprint = None
    for format_name in FORMATS:
        directory = output / format_name
        directory.mkdir()
        prep = replace(preprocess_config, output=directory / "dataset", format=format_name,
                       max_output_bytes=min(preprocess_config.max_output_bytes, remaining))
        training = replace(training_config, data_dir=prep.output, output=directory / "model.pt")
        save_config(prep, directory / "preprocessing.toml")
        with Measurements() as phase:
            manifest = run_preprocessing(prep)
        if fingerprint is not None and manifest["content_sha256"] != fingerprint:
            raise RuntimeError("The benchmark formats contain different positions")
        fingerprint = manifest["content_sha256"]
        data_bytes = sum(path.stat().st_size for path in prep.output.iterdir())
        remaining -= data_bytes
        if remaining <= 0:
            raise ValueError("Benchmark datasets exhaust the storage budget")
        retained = sum(manifest["rows"].values())
        batches = PositionBatches(prep.output, manifest, "train", training.train_samples,
                                  training.batch_size)
        projected_bytes = round(data_bytes * (projected_positions or retained) / retained)
        result = {
            "rows": manifest["rows"], "content_sha256": fingerprint, "dataset_bytes": data_bytes,
            "projected_dataset_bytes": projected_bytes,
            "preprocessing": {**phase.report, "positions_per_second": retained / phase.report["seconds"]},
            "reading": measure_reading(batches, training),
            "decoding": measure_decoding(batches, format_name, training, device),
            "training": train(training, verbose=False),
        }
        report["formats"][format_name] = result
        print(json.dumps({"format": format_name, "dataset_bytes": data_bytes,
                          "train_positions_per_second": result["training"]["train_positions_per_second"]}),
              flush=True)

    fits = [name for name, result in report["formats"].items()
            if result["projected_dataset_bytes"] <= preprocess_config.max_output_bytes
            and source_bytes + result["projected_dataset_bytes"] <= storage_budget]
    report["fastest_within_projected_budget"] = max(
        fits, key=lambda name: report["formats"][name]["training"]["train_positions_per_second"],
        default=None,
    )
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("output_dir", type=Path, help="New directory for all artifacts and the report")
    parser.add_argument("--preprocessing-config", type=Path)
    parser.add_argument("--training-config", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--score-perspective")
    parser.add_argument("--max-positions", type=int)
    parser.add_argument("--storage-budget-bytes", type=int, default=25_000_000_000)
    parser.add_argument("--project-positions", type=int)
    parser.add_argument("--device")
    parser.add_argument("--precision")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--validation-samples", type=int)
    parser.add_argument("--decode-device")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction)
    parser.add_argument("--non-blocking", action=argparse.BooleanOptionalAction)
    args = vars(parser.parse_args())
    output = args.pop("output_dir")
    budget = args.pop("storage_budget_bytes")
    projected = args.pop("project_positions", None)
    prep_path = args.pop("preprocessing_config", None)
    train_path = args.pop("training_config", None)
    prep_overrides = {key: args.pop(key) for key in ("source", "score_perspective", "max_positions")
                      if key in args}
    if train_path is None:
        args.setdefault("epochs", 1)
    try:
        prep = load_config(PreprocessingConfig, prep_path, prep_overrides)
        training = load_config(TrainingConfig, train_path, args)
        if prep.source is None or prep.score_perspective is None:
            raise ValueError("Set the source and verified score perspective")
        if budget < 1 or (projected is not None and projected < 1):
            raise ValueError("Storage budget and projected position count must be positive")
        result = benchmark(prep, training, output, budget, projected)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"report": str(output / "benchmark.json"),
                      "fastest_within_projected_budget": result["fastest_within_projected_budget"]}))


if __name__ == "__main__":
    main()
