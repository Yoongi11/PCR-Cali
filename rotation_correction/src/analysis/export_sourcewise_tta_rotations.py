from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
import torch

from rotation_correction.src.analysis.experiment_settings import REPO_ROOT, SETTING_CONFIGS
from rotation_correction.src.analysis.tta_drift_consistency_analysis import (
    DEFAULT_6DREPNET_REPO,
    DEFAULT_6DREPNET_WEIGHTS_AFLW2000,
    DEFAULT_6DREPNET_WEIGHTS_BIWI,
    DEFAULT_TTA_MODEL_PATH,
    _build_transform,
    _get_image_rgb,
    _load_model,
    _load_npz_image_bank,
    _resolve_image_col,
    _to_batch_tensors,
)
from rotation_correction.src.data_utils import canonical_img_file, ensure_dir, rotation_matrix_column_names


DEFAULT_OUT_DIR = REPO_ROOT / "rotation_correction" / "runs" / "artifacts" / "tta_predictions"
BIWI_SPLIT_NPZ = {
    "train": REPO_ROOT / "rotation_correction" / "runs" / "external" / "6drepnet300wlp_biwi_subject_disjoint_train" / "biwi_subset.npz",
    "val": REPO_ROOT / "rotation_correction" / "runs" / "external" / "6drepnet300wlp_biwi_subject_disjoint_val" / "biwi_subset.npz",
    "test": REPO_ROOT / "rotation_correction" / "runs" / "external" / "6drepnet300wlp_biwi_subject_disjoint_test" / "biwi_subset.npz",
}

TTA_VIEW_NAMES = (
    "original",
    "brightness_0.90",
    "brightness_1.10",
    "crop_0.90",
    "crop_0.95",
    "scale_0.95",
    "scale_1.05",
    "shift_left_5%",
    "shift_right_5%",
    "shift_up_5%",
    "shift_down_5%",
    "rotate_-5deg",
    "rotate_+5deg",
    "contrast_0.90",
    "contrast_1.10",
    "blur_light",
    "jpeg_compression",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export source-wise TTA rotation predictions for neighbor_feature_space_calibratability_v1. "
            "The original view is copied from each sample's existing R_pred; augmented views are inferred by the backbone."
        )
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--settings",
        nargs="*",
        default=[setting.name for setting in SETTING_CONFIGS],
        choices=[setting.name for setting in SETTING_CONFIGS],
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tokenhpe-model-path", default=str(DEFAULT_TTA_MODEL_PATH))
    parser.add_argument("--sixdrepnet-repo-root", dest="sixdrepnet_repo_root", default=str(DEFAULT_6DREPNET_REPO))
    parser.add_argument("--sixdrepnet-weights-biwi", default=str(DEFAULT_6DREPNET_WEIGHTS_BIWI))
    parser.add_argument("--sixdrepnet-weights-aflw2000", default=str(DEFAULT_6DREPNET_WEIGHTS_AFLW2000))
    parser.add_argument("--max-samples", type=int, default=0, help="Optional smoke-test cap per setting after de-duplication.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate files that already exist.")
    parser.add_argument("--jpeg-quality", type=int, default=70)
    return parser.parse_args()


def _to_uint8(image_rgb: np.ndarray) -> np.ndarray:
    return np.clip(image_rgb, 0.0, 255.0).astype(np.uint8)


def _brightness_rgb(image_rgb: np.ndarray, factor: float) -> np.ndarray:
    return _to_uint8(image_rgb.astype(np.float32) * float(factor))


def _contrast_rgb(image_rgb: np.ndarray, factor: float) -> np.ndarray:
    return _to_uint8((image_rgb.astype(np.float32) - 127.5) * float(factor) + 127.5)


def _blur_light_rgb(image_rgb: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image_rgb, (3, 3), sigmaX=0.6, sigmaY=0.6)


def _center_crop_resize_rgb(image_rgb: np.ndarray, scale: float) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    crop_h = max(1, int(round(h * float(scale))))
    crop_w = max(1, int(round(w * float(scale))))
    y0 = max(0, (h - crop_h) // 2)
    x0 = max(0, (w - crop_w) // 2)
    crop = image_rgb[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def _scale_canvas_rgb(image_rgb: np.ndarray, scale: float) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    new_h = max(1, int(round(h * float(scale))))
    new_w = max(1, int(round(w * float(scale))))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if scale >= 1.0:
        y0 = max(0, (new_h - h) // 2)
        x0 = max(0, (new_w - w) // 2)
        return resized[y0 : y0 + h, x0 : x0 + w]
    pad_top = (h - new_h) // 2
    pad_bottom = h - new_h - pad_top
    pad_left = (w - new_w) // 2
    pad_right = w - new_w - pad_left
    return cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_REFLECT_101,
    )


def _translate_rgb(image_rgb: np.ndarray, dx_frac: float, dy_frac: float) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    matrix = np.asarray(
        [[1.0, 0.0, float(dx_frac) * w], [0.0, 1.0, float(dy_frac) * h]],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        image_rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _rotate_rgb_raw(image_rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    center = ((w - 1) * 0.5, (h - 1) * 0.5)
    matrix = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    return cv2.warpAffine(
        image_rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _jpeg_compress_rgb(image_rgb: np.ndarray, quality: int) -> np.ndarray:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("cv2.imencode failed for jpeg_compression TTA view.")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("cv2.imdecode failed for jpeg_compression TTA view.")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def _augment_view(image_rgb: np.ndarray, view_name: str, *, jpeg_quality: int) -> np.ndarray:
    if view_name == "original":
        return image_rgb
    if view_name.startswith("brightness_"):
        return _brightness_rgb(image_rgb, float(view_name.split("_", 1)[1]))
    if view_name.startswith("contrast_"):
        return _contrast_rgb(image_rgb, float(view_name.split("_", 1)[1]))
    if view_name.startswith("crop_"):
        return _center_crop_resize_rgb(image_rgb, float(view_name.rsplit("_", 1)[1]))
    if view_name.startswith("scale_"):
        return _scale_canvas_rgb(image_rgb, float(view_name.split("_", 1)[1]))
    if view_name == "shift_left_5%":
        return _translate_rgb(image_rgb, -0.05, 0.0)
    if view_name == "shift_right_5%":
        return _translate_rgb(image_rgb, 0.05, 0.0)
    if view_name == "shift_up_5%":
        return _translate_rgb(image_rgb, 0.0, -0.05)
    if view_name == "shift_down_5%":
        return _translate_rgb(image_rgb, 0.0, 0.05)
    if view_name.startswith("rotate_") and view_name.endswith("deg"):
        angle_text = view_name[len("rotate_") : -len("deg")]
        return _rotate_rgb_raw(image_rgb, float(angle_text))
    if view_name == "blur_light":
        return _blur_light_rgb(image_rgb)
    if view_name == "jpeg_compression":
        return _jpeg_compress_rgb(image_rgb, quality=jpeg_quality)
    raise ValueError(f"Unknown TTA view: {view_name}")


def _load_rotation_array(df: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = rotation_matrix_column_names(prefix)
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing rotation columns for {prefix}: {missing}")
    return df[cols].to_numpy(dtype=np.float32).reshape(-1, 3, 3)


def _sample_key(row: pd.Series) -> str:
    for col in ("img_file", "img_path", "image_path"):
        if col in row.index and str(row.get(col, "")).strip():
            return canonical_img_file(row.get(col, ""))
    if "index" in row.index:
        return str(row.get("index"))
    return ""


def _collect_setting_rows(config) -> pd.DataFrame:
    parts = []
    for fold_id, paths in enumerate(config.fold_paths, start=1):
        for split_name in ("train", "val", "test"):
            path = getattr(paths, split_name)
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df["tta_source_split"] = split_name
            df["tta_fold"] = int(fold_id)
            parts.append(df)
    if not parts:
        raise FileNotFoundError(f"No fold split per_sample.csv files found for {config.name}.")
    df = pd.concat(parts, ignore_index=True)
    df["_sample_key"] = df.apply(_sample_key, axis=1)
    df = df[df["_sample_key"].astype(str) != ""].copy()
    df = df.drop_duplicates("_sample_key", keep="first").reset_index(drop=True)
    return df


def _project_to_so3_stack(mats: np.ndarray) -> np.ndarray:
    flat = np.asarray(mats, dtype=np.float32).reshape(-1, 3, 3)
    out = np.empty_like(flat)
    for idx, mat in enumerate(flat):
        u, _s, vt = np.linalg.svd(mat)
        r = u @ vt
        if np.linalg.det(r) < 0:
            u[:, -1] *= -1.0
            r = u @ vt
        out[idx] = r.astype(np.float32, copy=False)
    return out.reshape(np.asarray(mats).shape)


def _infer_augmented_rotations(
    df: pd.DataFrame,
    *,
    config,
    args: argparse.Namespace,
    model,
    npz_images: np.ndarray | None,
    npz_path_to_index: dict[str, int],
    image_col: str,
) -> np.ndarray:
    device = torch.device(args.device)
    transform_fn = _build_transform(250 if config.backbone.lower() == "tokenhpe" else 256, 224)
    view_names = [name for name in TTA_VIEW_NAMES if name != "original"]
    all_rots = {name: np.zeros((len(df), 3, 3), dtype=np.float32) for name in view_names}

    with torch.no_grad():
        for start in range(0, len(df), args.batch_size):
            end = min(start + args.batch_size, len(df))
            batch_rows = df.iloc[start:end]
            base_images = []
            for row in batch_rows.itertuples(index=False):
                row_s = pd.Series(row._asdict())
                base_images.append(
                    _get_image_rgb(
                        row_s,
                        npz_images=npz_images,
                        npz_path_to_index=npz_path_to_index,
                        image_root="",
                        image_col=image_col,
                        index_col="index",
                    )
                )

            for view_name in view_names:
                view_images = [_augment_view(image, view_name, jpeg_quality=args.jpeg_quality) for image in base_images]
                batch_tensor = _to_batch_tensors(view_images, transform_fn).to(device)
                if config.backbone.lower() == "tokenhpe":
                    rot_pred, _ = model(batch_tensor)
                else:
                    rot_pred = model(batch_tensor)
                all_rots[view_name][start:end] = rot_pred.detach().cpu().numpy().astype(np.float32, copy=False)

            print(f"  {config.name}: {end}/{len(df)}", flush=True)

    original = _load_rotation_array(df, "R_pred")
    stack = np.stack([original, *[all_rots[name] for name in view_names]], axis=1)
    return _project_to_so3_stack(stack)


def _split_npz_for_rows(split_name: str) -> tuple[np.ndarray, dict[str, int]]:
    npz_path = BIWI_SPLIT_NPZ[split_name]
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing BIWI image bank for {split_name}: {npz_path}")
    return _load_npz_image_bank(npz_path)


def _infer_setting_rotations(df: pd.DataFrame, *, config, args: argparse.Namespace) -> np.ndarray:
    model = _load_model(config, args)
    if config.dataset.lower() != "biwi":
        image_col = _resolve_image_col(df)
        return _infer_augmented_rotations(
            df,
            config=config,
            args=args,
            model=model,
            npz_images=None,
            npz_path_to_index={},
            image_col=image_col,
        )

    parts = []
    for split_name in ("train", "val", "test"):
        split_df = df[df["tta_source_split"] == split_name].copy()
        if split_df.empty:
            continue
        npz_images, npz_path_to_index = _split_npz_for_rows(split_name)
        image_col = _resolve_image_col(split_df)
        split_stack = _infer_augmented_rotations(
            split_df,
            config=config,
            args=args,
            model=model,
            npz_images=npz_images,
            npz_path_to_index=npz_path_to_index,
            image_col=image_col,
        )
        parts.append((split_df.index.to_numpy(dtype=np.int64), split_stack))

    if not parts:
        raise ValueError(f"No BIWI rows were available for {config.name}.")
    stack = np.empty((len(df), len(TTA_VIEW_NAMES), 3, 3), dtype=np.float32)
    for indices, split_stack in parts:
        stack[indices] = split_stack
    return stack


def _save_npz(path: Path, df: pd.DataFrame, rotations: np.ndarray) -> None:
    save_kwargs = {
        "view_names": np.asarray(TTA_VIEW_NAMES, dtype=object),
        "rotations": rotations.astype(np.float32, copy=False),
        "index": df["index"].to_numpy() if "index" in df.columns else np.arange(len(df), dtype=np.int64),
        "sample_key": df["_sample_key"].astype(str).to_numpy(dtype=object),
        "tta_source_split": df["tta_source_split"].astype(str).to_numpy(dtype=object),
        "tta_fold": df["tta_fold"].to_numpy(dtype=np.int32),
    }
    for col in ("img_file", "img_path", "image_path", "subject_id", "frame_id"):
        if col in df.columns:
            save_kwargs[col] = df[col].astype(str).to_numpy(dtype=object)
    np.savez_compressed(path, **save_kwargs)


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    selected = set(args.settings)
    configs = [config for config in SETTING_CONFIGS if config.name in selected]
    manifest = []

    for config in configs:
        out_path = out_dir / f"{config.name}_tta_predictions.npz"
        if out_path.exists() and not args.overwrite:
            print(f"Skipping existing {out_path}")
            manifest.append({"setting": config.name, "path": str(out_path), "status": "exists"})
            continue

        df = _collect_setting_rows(config)
        if args.max_samples and args.max_samples > 0:
            df = df.head(args.max_samples).copy()
        print(f"Exporting {config.name}: {len(df)} unique samples -> {out_path}", flush=True)
        rotations = _infer_setting_rotations(df, config=config, args=args)
        _save_npz(out_path, df, rotations)
        manifest.append(
            {
                "setting": config.name,
                "path": str(out_path),
                "rows": int(len(df)),
                "views": list(TTA_VIEW_NAMES),
                "status": "written",
            }
        )

    (out_dir / "sourcewise_tta_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
