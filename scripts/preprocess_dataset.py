"""Prepare a bounded local Lichess Parquet subset for Capri."""

import argparse
import json
from pathlib import Path

from fiveaichess.neural.dataset import FORMATS, PERSPECTIVES, preprocess


def add_source_options(parser):
    parser.add_argument("source", type=Path, help="Local Parquet file or directory of Parquet parts")
    parser.add_argument("--score-perspective", choices=PERSPECTIVES, required=True,
                        help="Verified perspective of the source scores")
    parser.add_argument("--verify-stockfish", type=Path,
                        help="Optional path to Stockfish for a bounded score-sign cross-check")
    parser.add_argument("--source-revision", help="Source revision or other provenance identifier")
    parser.add_argument("--max-positions", type=int, default=100_000)
    parser.add_argument("--min-depth", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-batch-size", type=int, default=4096)
    parser.add_argument("--shard-rows", type=int, default=16_384)
    parser.add_argument("--max-output-bytes", type=int, default=18_000_000_000)


def source_options(args):
    return dict(perspective=args.score_perspective, max_positions=args.max_positions,
                min_depth=args.min_depth, seed=args.seed, source_batch_size=args.source_batch_size,
                shard_rows=args.shard_rows, max_output_bytes=args.max_output_bytes,
                revision=args.source_revision, stockfish=args.verify_stockfish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_options(parser)
    parser.add_argument("output", type=Path, help="New directory for shards and manifest")
    parser.add_argument("--format", choices=FORMATS, default="packed")
    args = parser.parse_args()
    manifest = preprocess(args.source, args.output, format_name=args.format, **source_options(args))
    print(json.dumps({key: manifest[key] for key in ("format", "rows", "rejected", "content_sha256")},
                     indent=2))


if __name__ == "__main__":
    main()
