"""Read prepared arrays and verify masks, row identities and group splits."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("train", "validation", "test")
DATA_SUFFIX = "KIM_JUYEON/sensor_preprocessing/results/model_input_preparation/latest/"


@dataclass
class SplitData:
    X: np.ndarray
    feature_mask: np.ndarray
    window_ids: np.ndarray
    metadata: list[dict]
    feature_names: list[str]
    y: np.ndarray
    label_mask: np.ndarray


def csv_rows(raw: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def load_prepared_zip(path: str | Path) -> tuple[dict[str, SplitData], dict]:
    path = Path(path)
    with path.open("rb") as source:
        source_zip_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    with zipfile.ZipFile(path) as archive:
        roots = [n[:-len("array_config.json")] for n in archive.namelist()
                 if n.endswith(DATA_SUFFIX + "array_config.json")]
        if len(roots) != 1:
            raise ValueError("ZIP에서 지정 폴더의 array_config.json을 하나만 찾아야 합니다.")
        root = roots[0]
        config = json.loads(archive.read(root + "array_config.json"))
        result, summary = {}, {}
        for split in SPLITS:
            raw = archive.read(root + split + "_arrays.npz")
            with np.load(io.BytesIO(raw), allow_pickle=False) as loaded:
                arrays = {k: loaded[k].copy() for k in loaded.files}
            X, mask = arrays["X"], arrays["feature_mask"]
            ids = arrays["window_ids"].astype(str)
            features = arrays["feature_names"].astype(str).tolist()
            if X.ndim != 3 or X.dtype != np.float32 or not np.isfinite(X).all():
                raise ValueError(f"{split}: X의 차원·자료형·유한값 검사 실패")
            if mask.dtype != bool or mask.shape != X.shape or np.any(X[~mask] != 0):
                raise ValueError(f"{split}: 마스크 또는 무효 위치의 0 검사 실패")
            if len(ids) != len(X) or len(set(ids)) != len(ids):
                raise ValueError(f"{split}: window_id 중복 또는 개수 불일치")
            if features != config["feature_columns"] or len(features) != X.shape[2]:
                raise ValueError(f"{split}: 변수 순서 불일치")
            if list(X.shape) != config["splits"][split]["shape"]:
                raise ValueError(f"{split}: 설정과 배열 크기 불일치")
            rows = csv_rows(archive.read(root + split + "_windows.csv"))
            if len(rows) != len(ids) or [r["window_id"] for r in rows] != ids.tolist():
                raise ValueError(f"{split}: 배열과 후보 정보 순서 불일치")
            if any(r["split"] != split or not r["patient_id"] for r in rows):
                raise ValueError(f"{split}: 환자·분할 정보 오류")
            if arrays["row_ids"].shape != X.shape[:2] or arrays["timestamps"].shape != X.shape[:2]:
                raise ValueError(f"{split}: 원래 행·시각 대응 크기 불일치")
            flat_rows = arrays["row_ids"].astype(str).ravel()
            if len(set(flat_rows)) != len(flat_rows):
                raise ValueError(f"{split}: 후보 사이에 원래 입력 행 중복")
            original_y, original_m = arrays["y"], arrays["label_mask"]
            if original_y.shape != (len(X),) or original_m.shape != (len(X),):
                raise ValueError(f"{split}: 원본 라벨 크기 불일치")
            if original_m.dtype != bool:
                raise ValueError(f"{split}: 원본 라벨 마스크 자료형 오류")
            valid_y = original_y[original_m]
            if not np.isin(valid_y, [0, 1]).all():
                raise ValueError(f"{split}: 원본 유효 라벨이 0/1이 아님")
            safe_y = np.where(original_m, original_y, 0).astype(np.float32)
            result[split] = SplitData(X, mask, ids, rows, features, safe_y[:, None], original_m[:, None])
            summary[split] = {"shape": list(X.shape), "valid_fraction": float(mask.mean()),
                              "usable_labels": int(original_m.sum()),
                              "unknown_label_values": np.unique(original_y[~original_m]).tolist(),
                              "array_sha256": hashlib.sha256(raw).hexdigest()}
        for i, a in enumerate(SPLITS):
            for b in SPLITS[i + 1:]:
                for key, get in [("window_id", lambda d: set(d.window_ids)),
                                 ("patient_id", lambda d: {r["patient_id"] for r in d.metadata})]:
                    if get(result[a]) & get(result[b]):
                        raise ValueError(f"{a}/{b}: {key}가 분할 사이에 중복")
                ra = set(np.load(io.BytesIO(archive.read(root+a+"_arrays.npz")), allow_pickle=False)["row_ids"].ravel())
                rb = set(np.load(io.BytesIO(archive.read(root+b+"_arrays.npz")), allow_pickle=False)["row_ids"].ravel())
                if ra & rb:
                    raise ValueError(f"{a}/{b}: 원래 입력 행이 분할 사이에 중복")
        membership = csv_rows(archive.read(root + "split_membership.csv"))
        if not membership or any(int(r["분할 수"]) != 1 or r["포함 분할"] not in SPLITS for r in membership):
            raise ValueError("환자·장비·분할 그룹 membership 검사 실패")
        report = {"archive_name": path.name, "source_zip_sha256": source_zip_sha256, "source_folder": DATA_SUFFIX,
                  "preprocessing_reapplied": False, "normalization_refit": False,
                  "feature_names": config["feature_columns"], "splits": summary,
                  "membership_rows_checked": len(membership),
                  "split_overlap_checks_passed": True,
                  "labels_confirmed": all(v["usable_labels"] > 0 for v in summary.values())}
        return result, report

