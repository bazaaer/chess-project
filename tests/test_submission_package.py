from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.package_submission import model_path, source_paths, write_archive


class SubmissionPackageTests(unittest.TestCase):
    def test_requires_regular_model(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "models/capri-final.pt"
            model.parent.mkdir()
            with self.assertRaisesRegex(ValueError, "trained Supervised V4-C"):
                model_path(root)
            if not hasattr(Path, "symlink_to"):
                return
            target = root / "outside.pt"
            target.write_bytes(b"packaging fixture")
            try:
                model.symlink_to(target)
            except OSError:
                return
            with self.assertRaisesRegex(ValueError, "regular file"):
                model_path(root)

    def test_code_archive_is_deterministic_and_excludes_generated_paths(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "scripts/capri-uci.sh"
            paths = [script, root / "scripts/bench.json", root / "scripts/build/libcapri.so",
                     root / "scripts/__pycache__/cached.py", root / "data/archive.parquet"]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"packaging fixture")
            entries = [p for p in source_paths(root) if p.parts[0] == "scripts"]
            self.assertEqual(entries, [script.relative_to(root)])
            first, second = root / "first.zip", root / "second.zip"
            write_archive(root, first, entries)
            script.touch()
            write_archive(root, second, entries)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with ZipFile(first) as archive:
                archive.extractall(root / "extracted")
            self.assertEqual((root / "extracted/scripts/capri-uci.sh").read_bytes(), script.read_bytes())
