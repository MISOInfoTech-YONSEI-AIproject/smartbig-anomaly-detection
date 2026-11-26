import hashlib
import json
from pathlib import Path
import unittest


class ManifestTest(unittest.TestCase):
    def test_packaged_files(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "manifest.json").read_text())
        for name, expected in manifest["files_sha256"].items():
            with self.subTest(name=name):
                self.assertEqual(
                    hashlib.sha256((root / name).read_bytes()).hexdigest(), expected
                )
