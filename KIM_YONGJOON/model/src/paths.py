from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("MODEL_OUTPUT_DIR", ROOT / "results")).resolve()
SOURCE = Path(os.environ.get("MODEL_SOURCE_DIR", ROOT.parents[1] / "KIM_JUYEON/sensor_preprocessing")).resolve()
