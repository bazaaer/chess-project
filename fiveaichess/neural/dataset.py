"""Bounded preprocessing of local Lichess Parquet and compact batch loading."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from functools import partial
from itertools import islice
import hashlib
import json
from math import isfinite
import multiprocessing
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import NamedTuple

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from fiveaichess.config import FORMATS, PERSPECTIVES, PreprocessingConfig
from fiveaichess.neural.encoding import (
    ENCODING_VERSION,
    board_bitboards,
    board_metadata,
    board_packed,
    encode_board,
)


SPLITS = ("train", "validation", "test")
SCHEMA_VERSION = 1
SOURCE_URL = "https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized"
ATTRIBUTION = "Mateusz Grzyb, Lichess Stockfish Normalized (CC BY 4.0), based on Lichess evaluations"
BIT_COLUMNS = [f"bb_{index}" for index in range(12)]
SOURCE_COLUMNS = ["fen", "depth", "cp", "mate"]
FEN_SCHEMA = pa.schema([("fen", pa.string()), ("depth", pa.int32()), ("cp", pa.int16()),
                        ("mate", pa.int32())])
BITS_SCHEMA = pa.schema([(name, pa.uint64()) for name in BIT_COLUMNS] +
                        [("flags", pa.uint8()), ("ep", pa.uint8()), ("cp", pa.int16())])
RECORDS = {
    "packed": np.dtype([("board", "u1", (32,)), ("flags", "u1"), ("ep", "u1"), ("cp", "<i2")]),
    "bitboard-bin": np.dtype([("board", "<u8", (12,)), ("flags", "u1"), ("ep", "u1"), ("cp", "<i2")]),
}


class Position(NamedTuple):
    fen: str
    depth: int
    cp: int
    board: chess.Board


def split_for(piece_placement: str, seed: int, percentages=PreprocessingConfig.split_percentages) -> str:
    digest = hashlib.blake2b(f"{seed}:{piece_placement}".encode("ascii"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "little") % 100
    train, validation, _ = percentages
    return "train" if bucket < train else ("validation" if bucket < train + validation else "test")


def source_files(source: Path) -> list[Path]:
    paths = [source] if source.is_file() else sorted(source.rglob("*.parquet"))
    if not paths:
        raise ValueError(f"No Parquet input found at {source}")
    return paths


def source_rows(path: Path, batch_size: int, rng: random.Random):
    with pq.ParquetFile(path) as reader:
        for column in SOURCE_COLUMNS:
            index = reader.schema_arrow.get_field_index(column)
            if index < 0:
                raise ValueError(f"{path} requires a single {column!r} column")
            field_type = reader.schema_arrow.field(index).type
            if column == "fen":
                valid = pa.types.is_string(field_type) or pa.types.is_large_string(field_type)
            else:
                valid = (pa.types.is_integer(field_type) or pa.types.is_floating(field_type)
                         or pa.types.is_null(field_type))
            if not valid:
                raise ValueError(f"{path} has incompatible {column!r} type: {field_type}")
        groups = list(range(reader.num_row_groups))
        rng.shuffle(groups)
        for group in groups:
            for batch in reader.iter_batches(
                batch_size=batch_size, row_groups=[group], columns=SOURCE_COLUMNS,
                use_threads=False,
            ):
                yield from batch.to_pylist()


def validate_position(row: dict, perspective: str, min_depth: int, rejected: Counter):
    if row["mate"] is not None:
        rejected["mate"] += 1
        return None
    if row["cp"] is None or not isfinite(row["cp"]):
        rejected["missing_score"] += 1
        return None
    if (row["depth"] is None or not isfinite(row["depth"])
            or not min_depth <= row["depth"] <= 2**31 - 1
            or row["depth"] != int(row["depth"])):
        rejected["depth"] += 1
        return None
    try:
        board = chess.Board(row["fen"]) if isinstance(row["fen"], str) and row["fen"] else None
    except ValueError:
        board = None
    if board is None or not board.is_valid() or board.is_game_over():
        rejected["invalid_or_terminal"] += 1
        return None
    cp = -row["cp"] if perspective == "side-to-move" and board.turn == chess.BLACK else row["cp"]
    if not -32768 <= cp <= 32767 or cp != int(cp):
        rejected["score_out_of_range"] += 1
        return None
    return Position(row["fen"], int(row["depth"]), int(cp), board)


def verify_perspective(paths, perspective, stockfish, source_batch_size, min_depth, seed):
    """Check for a sign inversion on decisive Black-to-move reference positions."""
    import chess.engine

    agreements = []
    seen = set()
    rejected = Counter()
    inspected = 0
    rng = random.Random(seed)
    with chess.engine.SimpleEngine.popen_uci(str(stockfish.resolve()), timeout=30) as engine:
        for path in paths:
            with closing(source_rows(path, source_batch_size, rng)) as rows:
                for row in rows:
                    inspected += 1
                    position = validate_position(row, perspective, min_depth, rejected)
                    if (position and position.board.turn == chess.BLACK
                            and 150 <= abs(position.cp) <= 1500):
                        placement = position.board.board_fen()
                        if placement not in seen:
                            seen.add(placement)
                            result = engine.analyse(position.board, chess.engine.Limit(depth=15))
                            reference = result["score"].white().score()
                            if reference is not None and abs(reference) >= 100:
                                agreements.append((position.cp > 0) == (reference > 0))
                    if len(agreements) == 12 or inspected == 10_000:
                        break
            if len(agreements) == 12 or inspected == 10_000:
                break
    if len(agreements) < 6 or sum(agreements) / len(agreements) < 0.8:
        raise ValueError(f"Score perspective {perspective!r} unverified: "
                         f"{sum(agreements)}/{len(agreements)} reference signs agreed")
    return {"sign_agreements": sum(agreements), "references": len(agreements), "reference_depth": 15}


def check_batch(rows, perspective, min_depth):
    results = []
    for row in rows:
        rejected = Counter()
        results.append((validate_position(row, perspective, min_depth, rejected), rejected))
    return results


def validate_rows(rows, perspective, min_depth, rejected, pool, workers, batch_size):
    if pool is None:
        for row in rows:
            yield validate_position(row, perspective, min_depth, rejected)
        return
    check = partial(check_batch, perspective=perspective, min_depth=min_depth)
    while True:
        work = [list(islice(rows, batch_size)) for _ in range(workers)]
        work = [batch for batch in work if batch]
        if not work:
            break
        for results in pool.map(check, work):
            for position, reasons in results:
                rejected.update(reasons)
                yield position


def write_shard(path: Path, records: list[Position], format_name: str, compression: str) -> None:
    if format_name == "fen":
        rows = [dict(fen=p.fen, depth=p.depth, cp=p.cp, mate=None) for p in records]
        pq.write_table(pa.Table.from_pylist(rows, FEN_SCHEMA), path, compression=compression,
                       row_group_size=len(records))
        return

    dtype = RECORDS["packed" if format_name == "packed" else "bitboard-bin"]
    data = np.empty(len(records), dtype=dtype)
    for index, position in enumerate(records):
        flags, ep = board_metadata(position.board)
        if format_name == "packed":
            board = np.frombuffer(board_packed(position.board), dtype=np.uint8)
        else:
            board = board_bitboards(position.board)
        data[index] = (board, flags, ep, position.cp)

    if format_name == "bitboard-parquet":
        columns = [data["board"][:, i] for i in range(12)]
        columns.extend(data[name] for name in ("flags", "ep", "cp"))
        pq.write_table(pa.Table.from_arrays(columns, schema=BITS_SCHEMA), path, compression=compression,
                       row_group_size=len(records), use_dictionary=False, use_byte_stream_split=True)
    else:
        data.tofile(path)


def preprocess(source: Path, output: Path, *, format_name: str, perspective: str,
               max_positions: int, min_depth: int = PreprocessingConfig.min_depth,
               seed: int = PreprocessingConfig.seed,
               source_batch_size: int = PreprocessingConfig.source_batch_size,
               shard_rows: int = PreprocessingConfig.shard_rows,
               max_output_bytes: int = PreprocessingConfig.max_output_bytes,
               revision: str | None = None, stockfish: Path | None = None,
               split_percentages=PreprocessingConfig.split_percentages,
               compression: str = PreprocessingConfig.compression,
               workers: int = PreprocessingConfig.workers) -> dict:
    if format_name not in FORMATS or perspective not in PERSPECTIVES:
        raise ValueError("Select a supported storage format and explicit source score perspective")
    PreprocessingConfig(format=format_name, compression=compression, min_depth=min_depth,
                        max_positions=max_positions, source_batch_size=source_batch_size,
                        shard_rows=shard_rows, max_output_bytes=max_output_bytes,
                        split_percentages=split_percentages, workers=workers)
    paths = source_files(source)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    evidence = (verify_perspective(paths, perspective, stockfish, source_batch_size, min_depth, seed)
                if stockfish else None)
    root = source if source.is_dir() else source.parent
    input_files = [{"file": str(path.relative_to(root)), "bytes": path.stat().st_size} for path in paths]
    rng = random.Random(seed)
    rng.shuffle(paths)
    counts = dict.fromkeys(SPLITS, 0)
    shards = {split: [] for split in SPLITS}
    buffers = {split: [] for split in SPLITS}
    rejected = Counter()
    digest = hashlib.sha256()
    output_bytes = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    pool_context = (ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
                    if workers else nullcontext())
    with TemporaryDirectory(prefix=".capri-", dir=output.parent) as temp, pool_context as pool:
        staging = Path(temp) / "dataset"
        staging.mkdir()

        def flush(split: str):
            nonlocal output_bytes
            records = buffers[split]
            if not records:
                return
            extension = "bin" if format_name in RECORDS else "parquet"
            filename = f"{split}-{len(shards[split]):06d}.{extension}"
            path = staging / filename
            write_shard(path, records, format_name, compression)
            size = path.stat().st_size
            output_bytes += size
            if output_bytes > max_output_bytes:
                raise ValueError(f"Output exceeds the storage budget of {max_output_bytes:,} bytes")
            shards[split].append({"file": filename, "rows": len(records), "bytes": size})
            records.clear()

        total = 0
        for index, path in enumerate(paths):
            remaining = max_positions - total
            if not remaining:
                break
            files_left = len(paths) - index
            quota = (remaining + files_left - 1) // files_left
            retained = 0
            with closing(source_rows(path, source_batch_size, rng)) as rows:
                validated = validate_rows(rows, perspective, min_depth, rejected, pool, workers,
                                          source_batch_size)
                for position in validated:
                    if position is None:
                        continue
                    split = split_for(position.board.board_fen(), seed, split_percentages)
                    buffers[split].append(position)
                    counts[split] += 1
                    total += 1
                    retained += 1
                    digest.update(f"{split}\t{position.fen}\t{position.cp}\n".encode("utf-8"))
                    if len(buffers[split]) == shard_rows:
                        flush(split)
                    if retained == quota:
                        break

        if not total:
            raise ValueError("No usable positions match the input filters")
        for split in SPLITS:
            flush(split)

        manifest = {
            "schema_version": SCHEMA_VERSION, "encoding_version": ENCODING_VERSION,
            "format": format_name, "compression": compression if format_name not in RECORDS else None,
            "rows": counts, "shards": shards, "content_sha256": digest.hexdigest(),
            "attribution": ATTRIBUTION, "source_url": SOURCE_URL, "source_revision": revision,
            "source_files": input_files, "source_score_perspective": perspective,
            "source_perspective_check": evidence, "score_perspective": "white",
            "seed": seed, "min_depth": min_depth, "max_positions": max_positions,
            "source_batch_size": source_batch_size, "shard_rows": shard_rows,
            "split_percentages": list(split_percentages), "workers": workers,
            "rejected": dict(rejected),
        }
        manifest_text = json.dumps(manifest, indent=2) + "\n"
        if output_bytes + len(manifest_text.encode("utf-8")) > max_output_bytes:
            raise ValueError(f"Output exceeds the storage budget of {max_output_bytes:,} bytes")
        (staging / "manifest.json").write_text(manifest_text, encoding="utf-8")
        staging.rename(output)
    return manifest


def load_manifest(directory: Path) -> dict:
    with (directory / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    if (manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("encoding_version") != ENCODING_VERSION
            or manifest.get("score_perspective") != "white"
            or manifest.get("format") not in FORMATS):
        raise ValueError(f"Unsupported dataset schema at {directory}")
    return manifest


def compact_batch(boards, flags, ep, cp):
    # Copies keep tensors writable and detach them from mappings and Arrow buffers.
    if boards.dtype.itemsize == 8:
        boards = boards.view(np.dtype("i8").newbyteorder(boards.dtype.byteorder))
    return (torch.from_numpy(boards.astype(boards.dtype.newbyteorder("="), copy=True)),
            torch.from_numpy(np.column_stack((flags, ep))),
            torch.from_numpy(np.array(cp, dtype=np.float32, copy=True)).reshape(-1, 1))


def read_batches(directory: Path, format_name: str, shard: dict, count: int, size: int):
    path = directory / shard["file"]
    if path.stat().st_size != shard["bytes"]:
        raise ValueError(f"Shard size mismatch: {path}")
    if format_name in RECORDS:
        mapped = np.memmap(path, dtype=RECORDS[format_name], mode="r", shape=(shard["rows"],))
        for start in range(0, count, size):
            rows = mapped[start:min(start + size, count)]
            yield compact_batch(rows["board"], rows["flags"], rows["ep"], rows["cp"])
        return

    with pq.ParquetFile(path) as reader:
        if reader.metadata.num_rows != shard["rows"]:
            raise ValueError(f"Shard row count mismatch: {path}")
        for batch in reader.iter_batches(batch_size=size, use_threads=False):
            batch = batch.slice(0, min(len(batch), count))
            cp = batch["cp"].to_numpy()
            if format_name == "fen":
                fens = batch["fen"].to_pylist()
                yield fens, torch.tensor(cp.copy(), dtype=torch.float32).reshape(-1, 1)
            else:
                bits = np.column_stack([batch[name].to_numpy() for name in BIT_COLUMNS])
                yield compact_batch(bits, batch["flags"].to_numpy(), batch["ep"].to_numpy(), cp)
            count -= len(batch)
            if not count:
                break


class PositionBatches(IterableDataset):
    """Read an exact deterministic prefix of a split; distribute shards across workers."""

    def __init__(self, directory: Path, manifest: dict, split: str, limit: int | None,
                 batch_size: int, shuffle_seed: int | None = None):
        self.directory = directory
        self.format = manifest["format"]
        self.batch_size = batch_size
        self.shards = []
        self.rows = 0
        count = manifest["rows"][split] if limit is None else limit
        for shard in manifest["shards"][split]:
            selected = min(shard.get("selected_rows", shard["rows"]), count - self.rows)
            if not selected:
                break
            self.shards.append((shard, selected))
            self.rows += selected
        if not self.rows:
            raise ValueError(f"No {split} positions in {directory}")
        self.shuffle_seed = shuffle_seed
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_() if shuffle_seed is not None else None

    def set_epoch(self, epoch: int) -> None:
        if self.epoch is not None:
            self.epoch.fill_(epoch)

    def __iter__(self):
        worker = get_worker_info()
        shards = self.shards
        if self.epoch is not None:
            shards = list(shards)
            random.Random(self.shuffle_seed + self.epoch.item()).shuffle(shards)
        if worker is not None:
            shards = shards[worker.id::worker.num_workers]
        for shard, count in shards:
            yield from read_batches(self.directory, self.format, shard, count, self.batch_size)


def decode_fens(fens):
    return torch.stack([encode_board(chess.Board(fen)) for fen in fens])
