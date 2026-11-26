"""Install the approved local checkpoint into an extracted code-only team ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/inference.json").read_text())
    folder = root / "weights"
    folder.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as f:
        temp = Path(f.name)
    try:
        shutil.copyfile(args.checkpoint, temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != cfg["weight_sha256"]:
            raise ValueError("Checkpoint hash does not match the approved model.")
        temp.replace(folder / cfg["weight_file"])
    finally:
        temp.unlink(missing_ok=True)
    print("Verified the checkpoint and installed it locally.")


if __name__ == "__main__":
    main()
