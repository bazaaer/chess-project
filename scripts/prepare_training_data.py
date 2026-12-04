"""Extract White-relative Stockfish scores from an annotated PGN."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import chess.pgn


VALIDATION_PERCENT = 10
FIELDS = ("game_id", "ply", "fen", "score_cp_white")


def prepare_training_data(pgn_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    split_names = ("train", "validation")
    rows_written = dict.fromkeys(split_names, 0)
    skipped_games = 0

    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        staging = Path(temporary_dir)
        with (
            pgn_path.open(encoding="utf-8-sig") as source,
            (staging / "train.csv").open("w", encoding="utf-8", newline="") as train,
            (staging / "validation.csv").open("w", encoding="utf-8", newline="") as validation,
        ):
            writers = {"train": csv.writer(train), "validation": csv.writer(validation)}
            for writer in writers.values():
                writer.writerow(FIELDS)

            game_number = 0
            while (game := chess.pgn.read_game(source)) is not None:
                game_number += 1
                if game.errors:
                    skipped_games += 1
                    continue
                board = game.board()
                if type(board) is not chess.Board or board.chess960 or not board.is_valid():
                    skipped_games += 1
                    continue

                game_id = game.headers.get("GameURL") or f"{pgn_path.stem}:{game_number}"
                bucket = int.from_bytes(sha256(game_id.encode("utf-8")).digest()[:8], "big") % 100
                split = "validation" if bucket < VALIDATION_PERCENT else "train"

                for node in game.mainline():
                    board.push(node.move)
                    label = node.eval()
                    if label is None:
                        continue
                    centipawns = label.white().score()
                    if centipawns is None:
                        continue
                    writers[split].writerow((game_id, board.ply(), board.fen(), centipawns))
                    rows_written[split] += 1

        if not any(rows_written.values()):
            raise ValueError(f"No usable centipawn labels found in {pgn_path}")

        for split in split_names:
            (staging / f"{split}.csv").replace(output_dir / f"{split}.csv")
            print(f"{split}: {rows_written[split]:,} positions")

    print(f"Skipped {skipped_games:,} invalid or non-standard games.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path, help="Stockfish-annotated PGN")
    parser.add_argument("output_dir", type=Path, help="Directory for train.csv and validation.csv")
    args = parser.parse_args()
    prepare_training_data(args.pgn, args.output_dir)
