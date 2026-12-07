"""Validate the final checkpoint and create a deterministic code submission ZIP."""

import argparse
import hashlib
from pathlib import Path
from pickle import UnpicklingError
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("models/capri-final.pt")
SOURCE_DIRS = ("fiveaichess", "native", "configs", "scripts", "docs", "tests")
SOURCE_EXTENSIONS = {".py", ".cpp", ".toml", ".fen", ".md", ".sh", ".bat", ".txt"}
TOP_LEVEL = ("README.md", "RUN.md", "ARCHITECTURE.md", "DEVELOPMENT_STATUS.md", "Makefile",
             "pyproject.toml", "requirements.txt", "Capri_Demo.ipynb", "fiveaichess.sh", "fiveaichess.bat",
             "data/kasparov-deep-blue-1997.pgn", "models/README.md", "evidence/README.md",
             "evidence/vm-results.json")


def model_path(root):
    path = root / MODEL
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError(f"Install the trained Supervised V4-C model as a regular file at {path}. See RUN.md.")
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model(path):
    from torch import nn
    from fiveaichess.utilities.neural_model import load_model

    model, _ = load_model(path)
    widths = [(layer.in_features, layer.out_features) for layer in model if isinstance(layer, nn.Linear)]
    if widths != [(781, 512), (512, 128), (128, 64), (64, 1)]:
        raise ValueError("The submission requires the 781 → 512 → 128 → 64 → 1 architecture")


def source_paths(root):
    yield from map(Path, TOP_LEVEL)
    for folder in SOURCE_DIRS:
        for path in (root / folder).rglob("*"):
            relative = path.relative_to(root)
            if path.is_file() and path.suffix in SOURCE_EXTENSIONS and all(
                not part.startswith(".") and part != "__pycache__" for part in relative.parts
            ):
                yield relative
    evidence = Path("evidence/local/vm-artifacts.json")
    if (root / evidence).exists():
        if (root / evidence).stat().st_size > 16 * 1024**2:
            raise ValueError("Keep the collected VM summary under 16 MiB")
        yield evidence


def write_archive(root, output, relatives):
    for relative in relatives:
        path = root / relative
        if not path.is_file() or any(
            (root / parent).is_symlink() for parent in (relative, *relative.parents) if parent != Path(".")
        ):
            raise ValueError(f"Archive entry must be a regular file in the project: {relative}")
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        with ZipFile(staged, "w") as archive:
            for relative in sorted(relatives, key=Path.as_posix):
                info = ZipInfo(relative.as_posix())
                info.create_system = 3
                mode = 0o755 if relative.suffix == ".sh" else 0o644
                info.external_attr = (0o100000 | mode) << 16
                archive.writestr(info, (root / relative).read_bytes(), ZIP_DEFLATED, compresslevel=9)
        with ZipFile(staged) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP integrity check failed")
        staged.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", help="Numeric group number")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument("--expected-sha256", help="Optional SHA-256 computed from the trained model on the VM")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+", args.group) or not any(c != "0" for c in args.group):
        parser.error("group must be a positive number")
    try:
        path = model_path(ROOT)
        digest = file_hash(path)
        if args.expected_sha256 is not None and args.expected_sha256.lower() != digest:
            raise ValueError("Production checkpoint differs from the supplied VM SHA-256")
        validate_model(path)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / f"lab4_code_group_{args.group}.zip"
        write_archive(ROOT, output, [*source_paths(ROOT), MODEL])
    except (OSError, ValueError, RuntimeError, EOFError, KeyError, UnpicklingError) as exc:
        parser.error(str(exc))
    print(output)
    print(f"Production checkpoint SHA-256: {digest}")


if __name__ == "__main__":
    main()
