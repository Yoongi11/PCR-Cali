from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

import utils


DISJOINT_TRAIN_SUBJECTS = ["02", "05", "06", "08", "09", "11", "12", "14", "15", "16", "18", "20"]
DISJOINT_VAL_SUBJECTS = ["17", "21", "22", "24"]
DISJOINT_TEST_SUBJECTS = ["01", "03", "04", "07", "10", "13", "19", "23"]

_FRAME_RE = re.compile(r"frame_(\d+)", re.IGNORECASE)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def decode_text(value) -> str:
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="ignore")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8", errors="ignore")
    return str(value)


def canonical_img_file(img_file: str) -> str:
    return decode_text(img_file).replace("\\", "/").strip("/")


def parse_biwi_subject_frame(img_file: str) -> tuple[str, str]:
    text = canonical_img_file(img_file)
    parts = [part for part in text.split("/") if part]
    if not parts:
        raise ValueError(f"Cannot parse BIWI path: {img_file!r}")

    subject = parts[0]
    if subject.isdigit():
        subject = subject.zfill(2)

    stem = Path(parts[-1]).stem
    match = _FRAME_RE.search(stem)
    frame_id = match.group(1) if match else stem
    return subject, frame_id


def normalize_subject_id(value) -> str:
    text = decode_text(value).strip()
    return text.zfill(2) if text.isdigit() else text


def read_subject_list(path: str | Path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        out.append(text.zfill(2) if text.isdigit() else text)
    return out


def write_subject_list(path: str | Path, subjects: Iterable[str]) -> None:
    rows = []
    for subject in subjects:
        text = str(subject)
        rows.append(text.zfill(2) if text.isdigit() else text)
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")


def load_biwi_index_frame(npz_path: str | Path) -> pd.DataFrame:
    with np.load(npz_path, allow_pickle=True) as data:
        img_key = None
        for candidate in ("img_file", "img_files", "img_path", "img_paths", "image_path", "image_paths"):
            if candidate in data.files:
                img_key = candidate
                break
        if img_key is None:
            raise ValueError(f"{npz_path} does not contain img_file/img_path metadata.")

        rows = []
        for index, raw in enumerate(data[img_key]):
            img_file = canonical_img_file(raw)
            subject_id, frame_id = parse_biwi_subject_frame(img_file)
            rows.append(
                {
                    "index": int(index),
                    "img_file": img_file,
                    "subject_id": subject_id,
                    "frame_id": frame_id,
                }
            )

    df = pd.DataFrame(rows)
    df["frame_id_int"] = pd.to_numeric(df["frame_id"], errors="coerce")
    return df


def filter_index_frame(
    index_df: pd.DataFrame,
    *,
    split_type: str,
    subject_list_path: str | Path | None = None,
    split_csv_path: str | Path | None = None,
    split_name: str | None = None,
) -> pd.DataFrame:
    if split_type == "all":
        return index_df.copy()

    if split_type == "subject_list":
        if not subject_list_path:
            raise ValueError("--subject-list is required when --split-type subject_list is used.")
        subjects = set(read_subject_list(subject_list_path))
        return index_df[index_df["subject_id"].isin(subjects)].copy()

    if split_type == "sample_csv":
        if not split_csv_path or not split_name:
            raise ValueError("--split-csv and --split-name are required when --split-type sample_csv is used.")
        split_df = pd.read_csv(split_csv_path)
        need = {"img_file", "split"}
        if not need.issubset(split_df.columns):
            raise ValueError(f"{split_csv_path} must contain columns: {sorted(need)}")
        split_df["img_file"] = split_df["img_file"].map(canonical_img_file)
        wanted = split_df.loc[split_df["split"] == split_name, ["img_file"]].drop_duplicates()
        return index_df.merge(wanted, on="img_file", how="inner").copy()

    raise ValueError(f"Unsupported split_type: {split_type}")


def build_same_subject_frame_split(
    npz_path: str | Path,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> pd.DataFrame:
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be > 0 and train_ratio + val_ratio < 1")

    index_df = load_biwi_index_frame(npz_path)
    rows = []
    for subject_id, group in index_df.groupby("subject_id", sort=True):
        ordered = group.sort_values(["frame_id_int", "frame_id", "index"]).reset_index(drop=True)
        total = len(ordered)
        if total < 3:
            raise ValueError(f"Subject {subject_id} has too few frames ({total}) for 3-way split.")

        train_end = max(1, int(total * train_ratio))
        val_end = max(train_end + 1, int(total * (train_ratio + val_ratio)))
        if val_end >= total:
            val_end = total - 1

        split_values = np.empty(total, dtype=object)
        split_values[:train_end] = "train"
        split_values[train_end:val_end] = "val"
        split_values[val_end:] = "test"
        if not np.any(split_values == "val"):
            split_values[train_end : train_end + 1] = "val"
            split_values[train_end + 1 :] = "test"

        subject_rows = ordered[["index", "img_file", "subject_id", "frame_id"]].copy()
        subject_rows["split"] = split_values
        rows.append(subject_rows)

    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["subject_id", "frame_id", "index"]).reset_index(drop=True)


def default_arcface_model_root() -> Path:
    return Path.home() / ".insightface" / "models" / "buffalo_l"


def rotation_matrix_column_names(prefix: str) -> list[str]:
    return [f"{prefix}_{row}{col}" for row in range(3) for col in range(3)]


def rotation_matrix_to_row(matrix: np.ndarray, prefix: str) -> dict[str, float]:
    array = np.asarray(matrix, dtype=np.float32).reshape(3, 3)
    return {
        f"{prefix}_{row}{col}": float(array[row, col])
        for row in range(3)
        for col in range(3)
    }


def row_to_rotation_matrix(row, prefix: str) -> np.ndarray:
    values = []
    for row_idx in range(3):
        for col_idx in range(3):
            values.append(float(row[f"{prefix}_{row_idx}{col_idx}"]))
    return np.asarray(values, dtype=np.float32).reshape(3, 3)


def infer_aflw2000_mat_path(image_path: str | Path, mat_root: str | Path = "") -> Path:
    image_path = Path(image_path)
    if mat_root:
        return Path(mat_root) / f"{image_path.stem}.mat"
    return image_path.with_suffix(".mat")


def aflw2000_loose_crop_rgb(
    image_rgb: np.ndarray,
    *,
    mat_path: str | Path,
    k: float = 0.20,
) -> np.ndarray:
    pt2d = utils.get_pt2d_from_mat(str(mat_path))
    x_min = float(np.min(pt2d[0, :]))
    y_min = float(np.min(pt2d[1, :]))
    x_max = float(np.max(pt2d[0, :]))
    y_max = float(np.max(pt2d[1, :]))

    x_min -= 2.0 * k * abs(x_max - x_min)
    y_min -= 2.0 * k * abs(y_max - y_min)
    x_max += 2.0 * k * abs(x_max - x_min)
    y_max += 0.6 * k * abs(y_max - y_min)

    crop = Image.fromarray(image_rgb).crop((int(x_min), int(y_min), int(x_max), int(y_max)))
    crop_rgb = np.asarray(crop)
    if crop_rgb.size == 0:
        raise ValueError(f"AFLW2000 loose crop is empty for mat: {mat_path}")
    return np.ascontiguousarray(crop_rgb)
