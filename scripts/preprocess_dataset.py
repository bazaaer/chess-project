"""Prepare a bounded local Lichess Parquet subset for Capri."""

import argparse
import json
from pathlib import Path

from fiveaichess.config import COMPRESSIONS, FORMATS, PERSPECTIVES, PreprocessingConfig, load_config
from fiveaichess.neural.dataset import preprocess


def add_source_options(parser):
    parser.add_argument("--score-perspective", choices=PERSPECTIVES,
                        help="Verified perspective of the source scores")
    parser.add_argument("--verify-stockfish", type=Path,
                        help="Path to Stockfish for a bounded score-sign cross-check")
    parser.add_argument("--source-revision", help="Source revision or other provenance identifier")
    parser.add_argument("--max-positions", type=int)
    parser.add_argument("--min-depth", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--split-percentages", type=int, nargs=3)
    parser.add_argument("--source-batch-size", type=int)
    parser.add_argument("--shard-rows", type=int)
    parser.add_argument("--max-output-bytes", type=int)
    parser.add_argument("--compression", choices=COMPRESSIONS)


def run_preprocessing(config: PreprocessingConfig) -> dict:
    if config.source is None or config.output is None or config.score_perspective is None:
        raise ValueError("Set source, output and score_perspective in TOML or on the command line")
    return preprocess(
        config.source, config.output, format_name=config.format, perspective=config.score_perspective,
        max_positions=config.max_positions, min_depth=config.min_depth, seed=config.seed,
        source_batch_size=config.source_batch_size, shard_rows=config.shard_rows,
        max_output_bytes=config.max_output_bytes, revision=config.source_revision,
        stockfish=config.verify_stockfish, workers=config.workers, compression=config.compression,
        split_percentages=config.split_percentages,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("source", type=Path, nargs="?", default=None,
                        help="Local Parquet file or directory of parts")
    parser.add_argument("output", type=Path, nargs="?", default=None,
                        help="New directory for shards and manifest")
    parser.add_argument("--format", choices=FORMATS)
    add_source_options(parser)
    overrides = {key: value for key, value in vars(parser.parse_args()).items() if value is not None}
    try:
        config = load_config(PreprocessingConfig, overrides.pop("config", None), overrides)
        manifest = run_preprocessing(config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: manifest[key] for key in ("format", "rows", "rejected", "content_sha256")},
                     indent=2))


if __name__ == "__main__":
    main()
