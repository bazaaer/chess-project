"""Build a training-only Parquet overlay without copying the reference dataset."""

from collections import Counter
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
from shutil import disk_usage
import struct
from tempfile import TemporaryDirectory

import chess
import numpy as np
import pyarrow.parquet as pq

from fiveaichess.neural.dataset import BIT_COLUMNS, Position, load_manifest, split_for, write_shard
from fiveaichess.neural.encoding import board_bitboards


def placement_bytes(board):
    return struct.pack("<12Q", *board_bitboards(board))


def relative_shard(original, output, shard):
    return {**shard, "file": os.path.relpath(original / shard["file"], output)}


def placement_filter_indices(rows):
    digest = np.full(len(rows), 14695981039346656037, dtype=np.uint64)
    for index in range(rows.shape[1]):
        digest ^= rows[:, index]
        digest *= np.uint64(1099511628211)
    # A hit is only a prefilter. The SQLite primary key confirms the full placement.
    mask = (1 << 20) - 1
    return digest & mask, (digest >> 32) & mask


def exclude_reference(db, original, manifest):
    # A fixed-size prefilter avoids per-row SQLite lookups on a large reference.
    # SQLite holds the exact candidate placements, never the reference dataset.
    bloom = np.zeros(1 << 20, dtype=np.bool_)
    candidates = db.execute("SELECT placement FROM eligible")
    while chunk := list(islice(candidates, 8192)):
        rows = np.frombuffer(b"".join(row[0] for row in chunk), dtype="<u8").reshape(-1, 12)
        left, right = placement_filter_indices(rows)
        bloom[left] = True
        bloom[right] = True
    for split in ("train", "validation", "test"):
        for shard in manifest["shards"][split]:
            with pq.ParquetFile(original / shard["file"]) as parquet:
                for batch in parquet.iter_batches(columns=BIT_COLUMNS, batch_size=8192, use_threads=False):
                    rows = np.column_stack([column.to_numpy() for column in batch.columns]).astype("<u8", copy=False)
                    left, right = placement_filter_indices(rows)
                    possible = rows[bloom[left] & bloom[right]]
                    db.executemany("DELETE FROM eligible WHERE placement = ?", ((row.tobytes(),) for row in possible))
            if not db.execute("SELECT EXISTS(SELECT 1 FROM eligible)").fetchone()[0]:
                return


def prepare(db, original: Path, output: Path, *, original_samples: int | None,
            batch_size: int, max_bytes: int, minimum_disagreement: int = 0,
            original_per_teacher: float | None = None):
    if output.exists():
        raise FileExistsError(output)
    manifest = load_manifest(original)
    if manifest["format"] != "bitboard-parquet":
        raise ValueError("The reference overlay requires existing bitboard-Parquet shards")
    counts = Counter()
    db.execute("CREATE TEMP TABLE eligible (placement BLOB PRIMARY KEY, fen TEXT, depth INTEGER, cp INTEGER)")
    try:
        labels = db.execute("""
            SELECT p.placement, p.fen, t.depth, t.cp, p.engine_cp, t.mate
            FROM positions p JOIN labels t USING (placement)
        """)
        for placement, fen, depth, cp, prediction, mate in labels:
            if mate is not None:
                counts["mate_labels"] += 1
                continue
            if cp is None or not -32768 <= cp <= 32767:
                counts["missing_or_out_of_range_cp"] += 1
                continue
            board = chess.Board(fen)
            if split_for(board.board_fen(), manifest["seed"], manifest["split_percentages"]) != "train":
                counts["heldout_partition"] += 1
            elif minimum_disagreement and (prediction is None or abs(cp - prediction) < minimum_disagreement):
                counts["below_disagreement"] += 1
            else:
                db.execute("INSERT INTO eligible VALUES (?, ?, ?, ?)", (placement, fen, depth, cp))
        before = db.execute("SELECT COUNT(*) FROM eligible").fetchone()[0]
        if before:
            exclude_reference(db, original, manifest)
        eligible = db.execute("SELECT COUNT(*) FROM eligible").fetchone()[0]
        counts["already_in_reference"] = before - eligible
        if not eligible:
            raise ValueError("No novel training-split teacher positions match the selection")
        output.parent.mkdir(parents=True, exist_ok=True)
        budget = min(max_bytes, disk_usage(output.parent).free)
        written = 0
        shards = []
        digest = hashlib.sha256(manifest["content_sha256"].encode("ascii"))
        with TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp) / "dataset"
            stage.mkdir()
            rows = db.execute("SELECT fen, depth, cp FROM eligible ORDER BY placement")
            while chunk := list(islice(rows, batch_size)):
                positions = [Position(fen, depth, cp, chess.Board(fen)) for fen, depth, cp in chunk]
                filename = f"teacher-{len(shards):06d}.parquet"
                path = stage / filename
                write_shard(path, positions, "bitboard-parquet", "zstd")
                size = path.stat().st_size
                written += size
                if written > budget:
                    raise ValueError("Teacher shards exceed dataset storage budget")
                shards.append({"file": filename, "rows": len(chunk), "bytes": size})
                for fen, depth, cp in chunk:
                    digest.update(f"{fen}\t{depth}\t{cp}\n".encode("utf-8"))
            remaining = manifest["rows"]["train"]
            if original_samples is not None:
                remaining = min(remaining, original_samples)
            elif original_per_teacher is not None:
                # Cap before multiplying, including ratios larger than the available data.
                if original_per_teacher < remaining / eligible:
                    remaining = int(original_per_teacher * eligible)
            original_count = 0
            for source in manifest["shards"]["train"]:
                count = min(source.get("selected_rows", source["rows"]), remaining)
                if count <= 0:
                    break
                shards.append({**relative_shard(original, output, source), "selected_rows": count})
                original_count += count
                remaining -= count
            splits = {split: [relative_shard(original, output, shard) for shard in manifest["shards"][split]]
                      for split in ("validation", "test")}
            splits["train"] = shards
            digest.update(str(original_count).encode("ascii"))
            teacher = db.execute("SELECT value FROM metadata WHERE name = 'teacher'").fetchone()
            combined = {**manifest, "rows": {**manifest["rows"], "train": original_count + eligible},
                        "shards": splits, "content_sha256": digest.hexdigest(),
                        "overlay": {"reference_sha256": manifest["content_sha256"],
                                    "original_train_rows": original_count, "teacher_train_rows": eligible,
                                    "original_per_teacher": original_count / eligible,
                                    "teacher": json.loads(teacher[0]) if teacher else None,
                                    "rejected": dict(counts)}}
            payload = json.dumps(combined, indent=2) + "\n"
            if written + len(payload.encode("utf-8")) > budget:
                raise ValueError("Manifest exceeds dataset storage budget")
            (stage / "manifest.json").write_text(payload, encoding="utf-8")
            stage.rename(output)
        return combined
    finally:
        db.execute("DROP TABLE eligible")
