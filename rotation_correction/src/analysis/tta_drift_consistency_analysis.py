from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_REPO_ROOT))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from model import TokenHPE
from rotation_correction.src.analysis.experiment_settings import EXPERIMENT_TAG, REPO_ROOT, SETTING_CONFIGS
from rotation_correction.src.data_utils import (
    aflw2000_loose_crop_rgb,
    canonical_img_file,
    ensure_dir,
    infer_aflw2000_mat_path,
    rotation_matrix_column_names,
)
from rotation_correction.src.so3 import residual_rotvec_gt, so3_log_map

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None


DEFAULT_OUT_DIR = REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "tta_drift_consistency_v1"
DEFAULT_TTA_MODEL_PATH = REPO_ROOT / "weights" / "TokenHPEv1-ViTB-224_224-lyr3.tar"
DEFAULT_TTA_BIWI_NPZ = REPO_ROOT / "rotation_correction" / "runs" / "external" / "6drepnet300wlp_biwi_subject_disjoint_test" / "biwi_subset.npz"
DEFAULT_6DREPNET_REPO = Path(r"D:\Code\6DRepNet-master")
DEFAULT_6DREPNET_WEIGHTS_BIWI = Path(r"D:\Code\6DRepNet-master\weights\6DRepNet_300W_LP_BIWI.pth")
DEFAULT_6DREPNET_WEIGHTS_AFLW2000 = Path(r"D:\Code\6DRepNet-master\weights\6DRepNet_300W_LP_AFLW2000.pth")
DEFAULT_MIN_BIN_COUNT = 20
TTA_VIEW_NAMES = ("original", "crop_0.90", "brightness_0.90", "brightness_1.10")
DRIFT_VIEW_NAMES = ("brightness_0.90", "brightness_1.10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze consistency between TTA drift direction and PCR-Cali correction direction."
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--settings",
        nargs="*",
        default=[setting.name for setting in SETTING_CONFIGS],
        choices=[setting.name for setting in SETTING_CONFIGS],
    )
    parser.add_argument(
        "--per-sample",
        action="append",
        default=[],
        metavar="SETTING=PATH",
        help="Override a per-sample CSV path. Can be repeated.",
    )
    parser.add_argument("--method-prefix", default="pose_only_pcr_cali")
    parser.add_argument("--multiply-side", default="left", choices=("left", "right"))
    parser.add_argument("--num-bins", type=int, default=15)
    parser.add_argument("--min-bin-count", type=int, default=DEFAULT_MIN_BIN_COUNT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tokenhpe-model-path", default=str(DEFAULT_TTA_MODEL_PATH))
    parser.add_argument("--sixdrepnet-repo-root", dest="sixdrepnet_repo_root", default=str(DEFAULT_6DREPNET_REPO))
    parser.add_argument("--sixdrepnet-weights-biwi", default=str(DEFAULT_6DREPNET_WEIGHTS_BIWI))
    parser.add_argument("--sixdrepnet-weights-aflw2000", default=str(DEFAULT_6DREPNET_WEIGHTS_AFLW2000))
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--appearance-only", action="store_true")
    return parser.parse_args()


def _parse_overrides(items: Iterable[str]) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    valid_settings = {setting.name for setting in SETTING_CONFIGS}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--per-sample must use SETTING=PATH format, got: {item}")
        setting, path_text = item.split("=", 1)
        setting = setting.strip()
        if setting not in valid_settings:
            raise ValueError(f"Unknown setting in --per-sample: {setting}")
        overrides[setting] = Path(path_text).expanduser().resolve()
    return overrides


def _find_per_sample_by_keywords(config) -> Path | None:
    roots = (
        REPO_ROOT / "rotation_correction" / "runs" / "results",
        REPO_ROOT / "rotation_correction" / "runs" / "eval",
    )
    matches: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("per_sample.csv"):
            text = str(path.relative_to(REPO_ROOT)).lower()
            if all(keyword.lower() in text for keyword in config.search_keywords):
                matches.append(path)
    if not matches:
        return None
    matches.sort(key=lambda p: (0 if "compare" in str(p).lower() else 1, len(str(p)), str(p)))
    return matches[0]


def _resolve_per_sample_path(config, overrides: dict[str, Path]) -> Path:
    if config.name in overrides:
        path = overrides[config.name]
        if not path.exists():
            raise FileNotFoundError(f"Override per-sample CSV does not exist for {config.name}: {path}")
        return path
    for path in config.per_sample_candidates:
        if path.exists():
            return path
    found = _find_per_sample_by_keywords(config)
    if found is not None:
        return found
    searched = "\n".join(str(path) for path in config.per_sample_candidates)
    raise FileNotFoundError(f"Could not find per_sample.csv for {config.name}. Searched:\n{searched}")


def _resolve_image_col(df: pd.DataFrame) -> str:
    for candidate in ("img_path", "img_file", "image_path"):
        if candidate in df.columns:
            return candidate
    return ""


def _load_rotation_array(df: pd.DataFrame, prefix: str) -> np.ndarray:
    columns = rotation_matrix_column_names(prefix)
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for {prefix}: {missing}")
    return df[columns].to_numpy(dtype=np.float32).reshape(-1, 3, 3)


def _numeric(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce")


def _mean(values: np.ndarray) -> float:
    valid = values[np.isfinite(values)]
    return float(np.mean(valid)) if valid.size else float("nan")


def _safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, int]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask].astype(np.float64, copy=False)
    yv = y[mask].astype(np.float64, copy=False)
    n = int(len(xv))
    if n < 3 or np.nanstd(xv) < 1e-12 or np.nanstd(yv) < 1e-12:
        return float("nan"), float("nan"), float("nan"), float("nan"), n
    if scipy_stats is not None:
        pearson = scipy_stats.pearsonr(xv, yv)
        spearman = scipy_stats.spearmanr(xv, yv)
        return float(pearson.statistic), float(pearson.pvalue), float(spearman.statistic), float(spearman.pvalue), n
    pearson_r = float(np.corrcoef(xv, yv)[0, 1])
    xr = pd.Series(xv).rank(method="average").to_numpy(dtype=np.float64)
    yr = pd.Series(yv).rank(method="average").to_numpy(dtype=np.float64)
    spearman_rho = float(np.corrcoef(xr, yr)[0, 1])
    return pearson_r, float("nan"), spearman_rho, float("nan"), n


def _load_npz_image_bank(npz_path: str | Path) -> tuple[np.ndarray, dict[str, int]]:
    with np.load(npz_path, allow_pickle=True) as data:
        if "image" not in data.files:
            raise KeyError(f"{npz_path} does not contain 'image'.")
        images = np.asarray(data["image"])
        path_to_index: dict[str, int] = {}
        img_key = ""
        for candidate in ("img_file", "img_path", "image_path"):
            if candidate in data.files:
                img_key = candidate
                break
        if img_key:
            for idx, raw_path in enumerate(data[img_key]):
                path_to_index[canonical_img_file(raw_path)] = int(idx)
    return images, path_to_index


def _get_image_rgb(
    row: pd.Series,
    *,
    npz_images: np.ndarray | None,
    npz_path_to_index: dict[str, int],
    image_root: str,
    image_col: str,
    index_col: str,
) -> np.ndarray:
    if npz_images is not None:
        if image_col:
            img_key = canonical_img_file(row.get(image_col, ""))
            if img_key in npz_path_to_index:
                return np.asarray(npz_images[npz_path_to_index[img_key]])
        idx_num = pd.to_numeric(row.get(index_col), errors="coerce")
        if not pd.isna(idx_num):
            idx = int(idx_num)
            if 0 <= idx < len(npz_images):
                return np.asarray(npz_images[idx])

    if image_col:
        img_text = str(row.get(image_col, "")).strip()
        if img_text:
            img_path = Path(img_text)
            if not img_path.is_absolute() and image_root:
                img_path = Path(image_root) / img_path
            image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Failed to read image: {img_path}")
            return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    raise FileNotFoundError("Could not resolve image for sample.")


def _maybe_apply_aflw2000_crop(
    image_rgb: np.ndarray,
    row: pd.Series,
    *,
    enabled: bool,
    image_col: str,
    mat_root: str,
) -> np.ndarray:
    if not enabled:
        return image_rgb
    if not image_col:
        raise ValueError("--aflw2000-loose-crop requires an image path column.")
    img_text = str(row.get(image_col, "")).strip()
    if not img_text:
        raise ValueError("--aflw2000-loose-crop could not resolve image path.")
    mat_path = infer_aflw2000_mat_path(img_text, mat_root)
    return aflw2000_loose_crop_rgb(image_rgb, mat_path=mat_path)


def _center_crop_resize_rgb(image_rgb: np.ndarray, scale: float) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    crop_h = max(1, int(round(h * scale)))
    crop_w = max(1, int(round(w * scale)))
    y0 = max(0, (h - crop_h) // 2)
    x0 = max(0, (w - crop_w) // 2)
    crop = image_rgb[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def _brightness_rgb(image_rgb: np.ndarray, factor: float) -> np.ndarray:
    out = np.clip(image_rgb.astype(np.float32) * float(factor), 0.0, 255.0)
    return out.astype(np.uint8)


def _build_transform(resize_size: int, center_crop_size: int) -> transforms.Compose:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose(
        [
            transforms.Resize(int(resize_size)),
            transforms.CenterCrop(int(center_crop_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


def _to_batch_tensors(images_rgb: list[np.ndarray], transform_fn: transforms.Compose) -> torch.Tensor:
    tensors = []
    for image_rgb in images_rgb:
        tensors.append(transform_fn(Image.fromarray(image_rgb)))
    return torch.stack(tensors, dim=0)


def _extract_checkpoint_state(raw_state):
    if isinstance(raw_state, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in raw_state and isinstance(raw_state[key], dict):
                raw_state = raw_state[key]
                break
    if isinstance(raw_state, dict):
        return {key.replace("module.", ""): value for key, value in raw_state.items()}
    raise ValueError("Unsupported checkpoint format.")


def _load_tokenhpe_model(model_path: str, device: torch.device) -> TokenHPE:
    model = TokenHPE(num_ori_tokens=9, depth=3, heads=8, embedding="sine", dim=128).to(device)
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(model_path, map_location="cpu")
    state = _extract_checkpoint_state(checkpoint)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _prepare_sixd_model(repo_root: str, weights_path: str, device: torch.device):
    repo = Path(repo_root)
    sixd_dir = repo / "sixdrepnet"
    for path_str in (str(repo), str(sixd_dir)):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    import importlib.util

    model_spec = importlib.util.spec_from_file_location("sixdrepnet_local_model", sixd_dir / "model.py")
    if model_spec is None or model_spec.loader is None:
        raise ImportError(f"Could not load model.py from {sixd_dir}")
    model_module = importlib.util.module_from_spec(model_spec)
    model_spec.loader.exec_module(model_module)
    model = model_module.SixDRepNet(
        backbone_name="RepVGG-B1g2",
        backbone_file="",
        deploy=True,
        pretrained=False,
    ).to(device)
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location="cpu")
    state = _extract_checkpoint_state(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"Warning: 6DRepNet missing keys: {len(missing)}")
    if unexpected:
        print(f"Warning: 6DRepNet unexpected keys: {len(unexpected)}")
    model.eval()
    return model


def _load_model(setting, args: argparse.Namespace):
    if setting.backbone.lower() == "tokenhpe":
        model_path = Path(args.tokenhpe_model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"TokenHPE model not found: {model_path}")
        return _load_tokenhpe_model(str(model_path), device=torch.device(args.device))
    weights_path = Path(args.sixdrepnet_weights_biwi if setting.dataset.lower() == "biwi" else args.sixdrepnet_weights_aflw2000)
    if not weights_path.exists():
        raise FileNotFoundError(f"6DRepNet weights not found: {weights_path}")
    return _prepare_sixd_model(args.sixdrepnet_repo_root, str(weights_path), device=torch.device(args.device))


def _infer_tta_rotations(
    df: pd.DataFrame,
    *,
    setting,
    args: argparse.Namespace,
    npz_images: np.ndarray | None,
    npz_path_to_index: dict[str, int],
    image_col: str,
) -> np.ndarray:
    device = torch.device(args.device)
    model = _load_model(setting, args)
    transform_fn = _build_transform(
        250 if setting.backbone.lower() == "tokenhpe" else 256,
        224,
    )
    num_samples = len(df)
    all_rots = {name: np.zeros((num_samples, 3, 3), dtype=np.float32) for name in TTA_VIEW_NAMES}
    with torch.no_grad():
        for start in range(0, num_samples, args.batch_size):
            end = min(start + args.batch_size, num_samples)
            batch_rows = df.iloc[start:end]
            base_images: list[np.ndarray] = []
            for row in batch_rows.itertuples(index=False):
                row_s = pd.Series(row._asdict())
                base_images.append(
                    _maybe_apply_aflw2000_crop(
                        _get_image_rgb(
                            row_s,
                            npz_images=npz_images,
                            npz_path_to_index=npz_path_to_index,
                            image_root="",
                            image_col=image_col,
                            index_col="index",
                        ),
                        row_s,
                        enabled=False,
                        image_col=image_col,
                        mat_root="",
                    )
                )

            view_to_imgs = {
                "original": base_images,
                "crop_0.90": [_center_crop_resize_rgb(img, 0.90) for img in base_images],
                "brightness_0.90": [_brightness_rgb(img, 0.90) for img in base_images],
                "brightness_1.10": [_brightness_rgb(img, 1.10) for img in base_images],
            }

            for view_name in TTA_VIEW_NAMES:
                batch_tensor = _to_batch_tensors(view_to_imgs[view_name], transform_fn).to(device)
                if setting.backbone.lower() == "tokenhpe":
                    rot_pred, _ = model(batch_tensor)
                else:
                    rot_pred = model(batch_tensor)
                all_rots[view_name][start:end] = rot_pred.detach().cpu().numpy().astype(np.float32, copy=False)

    rot_stack = np.stack([all_rots[name] for name in TTA_VIEW_NAMES], axis=1)
    return rot_stack


def _project_to_so3(mats: np.ndarray) -> np.ndarray:
    out = []
    for mat in mats:
        u, _s, vt = np.linalg.svd(mat)
        r = u @ vt
        if np.linalg.det(r) < 0:
            u[:, -1] *= -1.0
            r = u @ vt
        out.append(r.astype(np.float32, copy=False))
    return np.stack(out, axis=0)


def _recompute_delta_after(
    rotation_gt: np.ndarray,
    rotation_pred: np.ndarray,
    delta_pred: np.ndarray,
    *,
    multiply_side: str,
) -> np.ndarray:
    gt_t = torch.from_numpy(rotation_gt.astype(np.float32, copy=False))
    pred_t = torch.from_numpy(rotation_pred.astype(np.float32, copy=False))
    delta_t = torch.from_numpy(delta_pred.astype(np.float32, copy=False))
    if multiply_side == "left":
        corrected = torch.matmul(so3_exp_map(delta_t), pred_t)
    else:
        corrected = torch.matmul(pred_t, so3_exp_map(delta_t))
    rel = gt_t @ corrected.transpose(-1, -2)
    return np.rad2deg(so3_log_map(rel).numpy()).astype(np.float32, copy=False)


def so3_exp_map(rotvec: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    x = theta
    x_sq = x * x
    safe_x = torch.where(x.abs() > eps, x, torch.ones_like(x))
    a = torch.where(x.abs() > eps, torch.sin(x) / safe_x, 1.0 - x_sq / 6.0 + x_sq * x_sq / 120.0)
    safe_x_sq = torch.where(x.abs() > eps, x_sq, torch.ones_like(x_sq))
    b = torch.where(x.abs() > eps, (1.0 - torch.cos(x)) / safe_x_sq, 0.5 - x_sq / 24.0 + x_sq * x_sq / 720.0)
    x0, x1, x2 = rotvec.unbind(dim=-1)
    zero = torch.zeros_like(x0)
    hat = torch.stack(
        [zero, -x2, x1, x2, zero, -x0, -x1, x0, zero],
        dim=-1,
    ).reshape(rotvec.shape[:-1] + (3, 3))
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand(rotvec.shape[:-1] + (3, 3))
    return eye + a.unsqueeze(-1) * hat + b.unsqueeze(-1) * (hat @ hat)


def _bin_edges(values: np.ndarray, num_bins: int) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Cannot build bins from all-NaN values.")
    lo, hi = np.nanpercentile(finite, [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, num_bins + 1)


def _bin_summary(
    df: pd.DataFrame,
    *,
    setting: str,
    axis_col: str,
    outcomes: list[str],
    num_bins: int,
    min_count: int,
) -> pd.DataFrame:
    values = pd.to_numeric(df[axis_col], errors="coerce").to_numpy(dtype=np.float64)
    edges = _bin_edges(values, num_bins)
    bin_index = np.digitize(values, edges, right=False) - 1
    bin_index = np.where(values == edges[-1], num_bins - 1, bin_index)
    rows = []
    for idx in range(num_bins):
        mask = (bin_index == idx) & np.isfinite(values)
        count = int(mask.sum())
        row = {
            "setting": setting,
            "pose_axis": axis_col,
            "bin_index": idx,
            "bin_left": float(edges[idx]),
            "bin_right": float(edges[idx + 1]),
            "bin_center": float((edges[idx] + edges[idx + 1]) * 0.5),
            "sample_count": count,
            "is_sparse": count < min_count,
        }
        for outcome in outcomes:
            y = pd.to_numeric(df.loc[mask, outcome], errors="coerce").to_numpy(dtype=np.float64)
            y = y[np.isfinite(y)]
            n = int(y.size)
            if n == 0:
                row[f"{outcome}_mean"] = float("nan")
                row[f"{outcome}_sem"] = float("nan")
                row[f"{outcome}_ci95"] = float("nan")
                continue
            sem = float(np.nanstd(y, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
            row[f"{outcome}_mean"] = float(np.nanmean(y))
            row[f"{outcome}_sem"] = sem
            row[f"{outcome}_ci95"] = float(1.96 * sem) if np.isfinite(sem) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_consistency_trend(
    bin_df: pd.DataFrame,
    *,
    axis_col: str,
    outcome: str,
    out_path: Path,
    title: str,
    y_label: str,
) -> None:
    valid = bin_df[bin_df["sample_count"] > 0].copy()
    if valid.empty:
        return
    plt.figure(figsize=(6.8, 4.4))
    x = valid["bin_center"].to_numpy(dtype=np.float64)
    y = valid[f"{outcome}_mean"].to_numpy(dtype=np.float64)
    ci = valid[f"{outcome}_ci95"].to_numpy(dtype=np.float64)
    plt.plot(x, y, marker="o", linewidth=2.0)
    if np.any(np.isfinite(ci)):
        plt.fill_between(x, y - ci, y + ci, alpha=0.18)
    plt.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
    plt.xlabel(axis_col.replace("_pred", " predicted"))
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def _plot_drift_vs_delta_trend(
    bin_df: pd.DataFrame,
    *,
    axis_col: str,
    out_path: Path,
    title: str,
) -> None:
    valid = bin_df[bin_df["sample_count"] > 0].copy()
    if valid.empty:
        return
    plt.figure(figsize=(6.8, 4.4))
    x = valid["bin_center"].to_numpy(dtype=np.float64)
    for outcome, label, color in (
        ("cos_drift_base", "cos(drift, base)", "#1f77b4"),
        ("cos_drift_pcr", "cos(drift, PCR)", "#ff7f0e"),
        ("cos_base_pcr", "cos(base, PCR)", "#2ca02c"),
    ):
        mean_col = f"{outcome}_mean"
        ci_col = f"{outcome}_ci95"
        y = valid[mean_col].to_numpy(dtype=np.float64)
        ci = valid[ci_col].to_numpy(dtype=np.float64)
        plt.plot(x, y, marker="o", linewidth=1.8, label=label, color=color)
        if np.any(np.isfinite(ci)):
            plt.fill_between(x, y - ci, y + ci, alpha=0.12, color=color)
    plt.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
    plt.xlabel(axis_col.replace("_pred", " predicted"))
    plt.ylabel("Cosine similarity")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def _series_metrics(values: np.ndarray) -> dict[str, float]:
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return {"mean": float("nan"), "sem": float("nan"), "ci95": float("nan")}
    sem = float(np.std(valid, ddof=1) / math.sqrt(valid.size)) if valid.size > 1 else float("nan")
    return {"mean": float(np.mean(valid)), "sem": sem, "ci95": float(1.96 * sem) if np.isfinite(sem) else float("nan")}


def _attach_ci95(bin_df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    out = bin_df.copy()
    stats = _series_metrics(out[f"{outcome}_mean"].to_numpy(dtype=np.float64))
    out[f"{outcome}_overall_mean"] = stats["mean"]
    return out


def _compute_tta_summary(
    df: pd.DataFrame,
    *,
    setting,
    args: argparse.Namespace,
    image_col: str,
) -> tuple[np.ndarray, dict[str, int]]:
    if setting.dataset.lower() == "biwi":
        npz_images, npz_path_to_index = _load_npz_image_bank(DEFAULT_TTA_BIWI_NPZ)
    else:
        npz_images, npz_path_to_index = None, {}
    stack = _infer_tta_rotations(
        df,
        setting=setting,
        args=args,
        npz_images=npz_images,
        npz_path_to_index=npz_path_to_index,
        image_col=image_col,
    )
    return stack, {"num_views": int(stack.shape[1])}


def _process_setting(
    config,
    *,
    per_sample_path: Path,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, pd.DataFrame | dict[str, str] | str]:
    df = pd.read_csv(per_sample_path).copy()
    image_col = _resolve_image_col(df)
    if "baseline_geodesic_deg" not in df.columns and "geo_err_deg" in df.columns:
        df["baseline_geodesic_deg"] = pd.to_numeric(df["geo_err_deg"], errors="coerce")
    if "baseline_yaw_abs_error" not in df.columns and "yaw_abs_error" in df.columns:
        df["baseline_yaw_abs_error"] = pd.to_numeric(df["yaw_abs_error"], errors="coerce")
    if "baseline_pitch_abs_error" not in df.columns and "pitch_abs_error" in df.columns:
        df["baseline_pitch_abs_error"] = pd.to_numeric(df["pitch_abs_error"], errors="coerce")
    if "baseline_roll_abs_error" not in df.columns and "roll_abs_error" in df.columns:
        df["baseline_roll_abs_error"] = pd.to_numeric(df["roll_abs_error"], errors="coerce")

    rotation_pred = _load_rotation_array(df, "R_pred")
    rotation_gt = _load_rotation_array(df, "R_gt")
    delta_base = residual_rotvec_gt(
        torch.from_numpy(rotation_gt.astype(np.float32, copy=False)),
        torch.from_numpy(rotation_pred.astype(np.float32, copy=False)),
        multiply_side=args.multiply_side,
    ).numpy().astype(np.float32, copy=False)

    pcr_method = args.method_prefix
    delta_cols = [f"{pcr_method}_delta_x_rad", f"{pcr_method}_delta_y_rad", f"{pcr_method}_delta_z_rad"]
    missing_delta = [col for col in delta_cols if col not in df.columns]
    if missing_delta:
        raise KeyError(f"Missing PCR delta columns for {config.name}: {missing_delta}")
    delta_pcr = np.stack(
        [
            pd.to_numeric(df[delta_cols[0]], errors="coerce").to_numpy(dtype=np.float32),
            pd.to_numeric(df[delta_cols[1]], errors="coerce").to_numpy(dtype=np.float32),
            pd.to_numeric(df[delta_cols[2]], errors="coerce").to_numpy(dtype=np.float32),
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    delta_pcr_norm = np.linalg.norm(delta_pcr, axis=1)
    df["delta_base_x_deg"] = np.rad2deg(delta_base[:, 0]).astype(np.float32, copy=False)
    df["delta_base_y_deg"] = np.rad2deg(delta_base[:, 1]).astype(np.float32, copy=False)
    df["delta_base_z_deg"] = np.rad2deg(delta_base[:, 2]).astype(np.float32, copy=False)
    df["delta_base_norm_deg"] = np.rad2deg(np.linalg.norm(delta_base, axis=1)).astype(np.float32, copy=False)
    df["delta_pcr_x_deg"] = np.rad2deg(delta_pcr[:, 0]).astype(np.float32, copy=False)
    df["delta_pcr_y_deg"] = np.rad2deg(delta_pcr[:, 1]).astype(np.float32, copy=False)
    df["delta_pcr_z_deg"] = np.rad2deg(delta_pcr[:, 2]).astype(np.float32, copy=False)
    df["delta_pcr_norm_deg"] = np.rad2deg(delta_pcr_norm).astype(np.float32, copy=False)
    df["cos_drift_base"] = np.sum(delta_pcr * delta_base, axis=1) / np.clip(
        np.linalg.norm(delta_pcr, axis=1) * np.linalg.norm(delta_base, axis=1),
        1e-12,
        None,
    )
    df["cos_drift_base"] = np.clip(df["cos_drift_base"].to_numpy(dtype=np.float64), -1.0, 1.0)
    df["negative_cos_drift_base"] = (df["cos_drift_base"] < 0.0).astype(np.int32)

    if args.multiply_side == "left":
        after_rot = torch.matmul(so3_exp_map(torch.from_numpy(delta_pcr)), torch.from_numpy(rotation_pred.astype(np.float32, copy=False)))
    else:
        after_rot = torch.matmul(torch.from_numpy(rotation_pred.astype(np.float32, copy=False)), so3_exp_map(torch.from_numpy(delta_pcr)))
    delta_after = residual_rotvec_gt(
        torch.from_numpy(rotation_gt.astype(np.float32, copy=False)),
        after_rot,
        multiply_side=args.multiply_side,
    ).numpy().astype(np.float32, copy=False)

    df["delta_after_x_deg"] = np.rad2deg(delta_after[:, 0]).astype(np.float32, copy=False)
    df["delta_after_y_deg"] = np.rad2deg(delta_after[:, 1]).astype(np.float32, copy=False)
    df["delta_after_z_deg"] = np.rad2deg(delta_after[:, 2]).astype(np.float32, copy=False)
    df["delta_after_norm_deg"] = np.rad2deg(np.linalg.norm(delta_after, axis=1)).astype(np.float32, copy=False)

    if f"{pcr_method}_geodesic_deg" in df.columns:
        df["pcr_geodesic_deg"] = pd.to_numeric(df[f"{pcr_method}_geodesic_deg"], errors="coerce")
    else:
        df["pcr_geodesic_deg"] = np.nan

    tta_stack, tta_meta = _compute_tta_summary(df, setting=config, args=args, image_col=image_col)
    drift_vectors = []
    for view_name in DRIFT_VIEW_NAMES:
        view_idx = TTA_VIEW_NAMES.index(view_name)
        view_rot = tta_stack[:, view_idx, :, :]
        drift_rot = residual_rotvec_gt(
            torch.from_numpy(view_rot.astype(np.float32, copy=False)),
            torch.from_numpy(rotation_pred.astype(np.float32, copy=False)),
            multiply_side=args.multiply_side,
        ).numpy().astype(np.float32, copy=False)
        drift_vectors.append(drift_rot)
    drift_stack = np.stack(drift_vectors, axis=1)
    drift_mean = drift_stack.mean(axis=1)
    drift_mean_norm = np.linalg.norm(drift_mean, axis=1)
    drift_mean_norm = np.clip(drift_mean_norm, 0.0, None)
    drift_norm_per_view = np.linalg.norm(drift_stack, axis=2)
    drift_vec_deg = np.rad2deg(drift_mean).astype(np.float32, copy=False)
    df["tta_drift_x_deg"] = drift_vec_deg[:, 0]
    df["tta_drift_y_deg"] = drift_vec_deg[:, 1]
    df["tta_drift_z_deg"] = drift_vec_deg[:, 2]
    df["tta_drift_norm_deg"] = np.rad2deg(drift_mean_norm).astype(np.float32, copy=False)
    df["tta_drift_norm_view_mean_deg"] = np.rad2deg(drift_norm_per_view.mean(axis=1)).astype(np.float32, copy=False)
    cos_drift_base_views = np.sum(drift_stack * delta_base[:, None, :], axis=2) / np.clip(
        drift_norm_per_view * np.linalg.norm(delta_base, axis=1)[:, None],
        1e-12,
        None,
    )
    cos_drift_pcr_views = np.sum(drift_stack * delta_pcr[:, None, :], axis=2) / np.clip(
        drift_norm_per_view * np.linalg.norm(delta_pcr, axis=1)[:, None],
        1e-12,
        None,
    )
    df["cos_drift_base"] = np.nanmean(cos_drift_base_views, axis=1)
    df["cos_drift_pcr"] = np.nanmean(cos_drift_pcr_views, axis=1)
    df["cos_drift_base"] = np.clip(df["cos_drift_base"].to_numpy(dtype=np.float64), -1.0, 1.0)
    df["cos_drift_pcr"] = np.clip(df["cos_drift_pcr"].to_numpy(dtype=np.float64), -1.0, 1.0)
    df["cos_base_pcr"] = np.sum(delta_base * delta_pcr, axis=1) / np.clip(
        np.linalg.norm(delta_base, axis=1) * np.linalg.norm(delta_pcr, axis=1),
        1e-12,
        None,
    )
    df["cos_base_pcr"] = np.clip(df["cos_base_pcr"].to_numpy(dtype=np.float64), -1.0, 1.0)
    df["tta_num_views"] = int(tta_meta["num_views"])

    df["drift_minus_pcr_cos"] = df["cos_drift_pcr"] - df["cos_drift_base"]
    df["drift_minus_base_cos"] = df["cos_drift_base"] - df["cos_base_pcr"]

    per_sample_path_out = out_dir / f"{config.name}_tta_drift_consistency_per_sample.csv"
    df.to_csv(per_sample_path_out, index=False)

    axes = ("pitch", "yaw", "roll")
    consistency_rows = []
    for axis in axes:
        factor = _numeric(df, f"{axis}_pred").to_numpy(dtype=np.float64)
        for outcome, values in (
            ("cos_drift_base", df["cos_drift_base"].to_numpy(dtype=np.float64)),
            ("cos_drift_pcr", df["cos_drift_pcr"].to_numpy(dtype=np.float64)),
            ("cos_base_pcr", df["cos_base_pcr"].to_numpy(dtype=np.float64)),
            ("drift_minus_pcr_cos", df["drift_minus_pcr_cos"].to_numpy(dtype=np.float64)),
            ("drift_minus_base_cos", df["drift_minus_base_cos"].to_numpy(dtype=np.float64)),
        ):
            pearson_r, pearson_p, spearman_rho, spearman_p, n = _safe_corr(factor, values)
            consistency_rows.append(
                {
                    "setting": config.name,
                    "display_name": config.display_name,
                    "axis": axis,
                    "outcome": outcome,
                    "pearson_r": pearson_r,
                    "pearson_p": pearson_p,
                    "spearman_rho": spearman_rho,
                    "spearman_p": spearman_p,
                    "n": n,
                }
            )

    consistency_df = pd.DataFrame(consistency_rows)
    consistency_df.to_csv(out_dir / f"{config.name}_tta_drift_consistency_correlations.csv", index=False)

    bin_tables = []
    for axis in axes:
        axis_col = f"{axis}_pred"
        bin_df = _bin_summary(
            df,
            setting=config.name,
            axis_col=axis_col,
            outcomes=["cos_drift_base", "cos_drift_pcr", "cos_base_pcr"],
            num_bins=args.num_bins,
            min_count=args.min_bin_count,
        )
        for outcome in ("cos_drift_base", "cos_drift_pcr", "cos_base_pcr"):
            bin_df[f"{outcome}_ci95"] = bin_df[f"{outcome}_ci95"].fillna(0.0)
        bin_df["axis"] = axis
        bin_tables.append(bin_df)
        if not args.skip_plots:
            _plot_consistency_trend(
                bin_df,
                axis_col=axis_col,
                outcome="cos_drift_base",
                out_path=out_dir / "figures" / "tta_drift_consistency" / f"{config.name}_{axis}_drift_vs_base_cos.png",
                title=f"{config.display_name}: {axis} drift vs base residual",
                y_label="cos(drift, base residual)",
            )
            _plot_consistency_trend(
                bin_df,
                axis_col=axis_col,
                outcome="cos_drift_pcr",
                out_path=out_dir / "figures" / "tta_drift_consistency" / f"{config.name}_{axis}_drift_vs_pcr_cos.png",
                title=f"{config.display_name}: {axis} drift vs PCR residual",
                y_label="cos(drift, PCR residual)",
            )
            _plot_drift_vs_delta_trend(
                bin_df,
                axis_col=axis_col,
                out_path=out_dir / "figures" / "tta_drift_consistency" / f"{config.name}_{axis}_drift_alignment.png",
                title=f"{config.display_name}: {axis} drift alignment",
            )

    bin_df_all = pd.concat(bin_tables, ignore_index=True) if bin_tables else pd.DataFrame()
    return {
        "per_sample": df,
        "consistency": consistency_df,
        "bins": bin_df_all,
        "setting": config.name,
        "display_name": config.display_name,
        "per_sample_path": str(per_sample_path),
    }


def _write_markdown(
    *,
    out_dir: Path,
    summary_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    bin_df: pd.DataFrame,
    used_paths: dict[str, str],
) -> None:
    lines = [
        "# TTA Drift Consistency Analysis",
        "",
        "This analysis measures whether the observed test-time pose drift is aligned with the PCR-Cali correction direction.",
        "Drift is computed from the appearance-only brightness TTA views as `Log(R_tta_mean * R_pred^T)` and compared with PCR-Cali residual `delta_pcr`.",
        "",
        "## Summary",
        "",
        "| Setting | Mean cos(drift, base) | Mean cos(drift, PCR) | Mean cos(base, PCR) | Negative drift-base rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| {row['display_name']} | {row['mean_cos_drift_base']:.4f} | {row['mean_cos_drift_pcr']:.4f} | "
            f"{row['mean_cos_base_pcr']:.4f} | {row['negative_cos_drift_base_rate']:.4f} |"
        )
    lines.extend(["", "## Correlation Snapshot", ""])
    lines.append("| Setting | Axis | Outcome | Pearson r | Spearman rho |")
    lines.append("| --- | --- | --- | ---: | ---: |")
    for _, row in corr_df.sort_values(["setting", "axis", "outcome"]).iterrows():
        lines.append(
            f"| {row['display_name']} | {row['axis']} | {row['outcome']} | {row['pearson_r']:.4f} | {row['spearman_rho']:.4f} |"
        )
    lines.extend(["", "## Notes", ""])
    lines.append("- `cos(drift, base)` > 0 means TTA drift tends to point in the same SO(3) direction as the baseline residual.")
    lines.append("- `cos(drift, PCR)` > 0 means TTA drift tends to align with the learned PCR correction direction.")
    lines.append("- The same analysis is repeated per predicted pitch/yaw/roll bin; sparse bins are marked in the CSV outputs.")
    lines.append("")
    lines.append("## Inputs")
    for setting, path in used_paths.items():
        lines.append(f"- `{setting}`: `{path}`")
    (out_dir / "tta_drift_consistency_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    ensure_dir(out_dir / "figures" / "tta_drift_consistency")
    overrides = _parse_overrides(args.per_sample)
    configs = [config for config in SETTING_CONFIGS if config.name in set(args.settings)]

    all_corr = []
    all_bins = []
    summary_rows = []
    used_paths: dict[str, str] = {}

    for config in configs:
        per_sample_path = _resolve_per_sample_path(config, overrides)
        used_paths[config.name] = str(per_sample_path)
        result = _process_setting(config, per_sample_path=per_sample_path, args=args, out_dir=out_dir)
        corr_df = result["consistency"].copy()
        bins_df = result["bins"].copy()
        df = result["per_sample"]
        all_corr.append(corr_df)
        all_bins.append(bins_df)

        summary_rows.append(
            {
                "setting": config.name,
                "display_name": config.display_name,
                "per_sample_path": str(per_sample_path),
                "n_samples": int(len(df)),
                "mean_cos_drift_base": _mean(df["cos_drift_base"].to_numpy(dtype=np.float64)),
                "mean_cos_drift_pcr": _mean(df["cos_drift_pcr"].to_numpy(dtype=np.float64)),
                "mean_cos_base_pcr": _mean(df["cos_base_pcr"].to_numpy(dtype=np.float64)),
                "negative_cos_drift_base_rate": float(np.mean(df["negative_cos_drift_base"].to_numpy(dtype=np.float64) > 0.5)),
                "mean_drift_minus_pcr_cos": _mean(df["drift_minus_pcr_cos"].to_numpy(dtype=np.float64)),
                "mean_drift_minus_base_cos": _mean(df["drift_minus_base_cos"].to_numpy(dtype=np.float64)),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("setting").reset_index(drop=True)
    corr_df = pd.concat(all_corr, ignore_index=True) if all_corr else pd.DataFrame()
    bins_df = pd.concat(all_bins, ignore_index=True) if all_bins else pd.DataFrame()

    summary_df.to_csv(out_dir / "tta_drift_consistency_summary.csv", index=False)
    corr_df.to_csv(out_dir / "tta_drift_consistency_correlations.csv", index=False)
    bins_df.to_csv(out_dir / "tta_drift_consistency_bin_trends.csv", index=False)

    meta = {
        "experiment_tag": EXPERIMENT_TAG,
        "settings": [config.name for config in configs],
        "used_paths": used_paths,
        "method_prefix": args.method_prefix,
        "multiply_side": args.multiply_side,
        "num_bins": args.num_bins,
        "min_bin_count": args.min_bin_count,
        "tta_view_names": list(TTA_VIEW_NAMES),
        "drift_view_names": list(DRIFT_VIEW_NAMES),
        "tokenhpe_model_path": args.tokenhpe_model_path,
        "sixdrepnet_repo_root": args.sixdrepnet_repo_root,
        "sixdrepnet_weights_biwi": args.sixdrepnet_weights_biwi,
        "sixdrepnet_weights_aflw2000": args.sixdrepnet_weights_aflw2000,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _write_markdown(
        out_dir=out_dir,
        summary_df=summary_df,
        corr_df=corr_df,
        bin_df=bins_df,
        used_paths=used_paths,
    )

    print("TTA drift consistency analysis complete.")
    print(f"Output directory: {out_dir}")
    for _, row in summary_df.iterrows():
        print(
            f"- {row['display_name']}: cos(drift, base)={row['mean_cos_drift_base']:.4f}, "
            f"cos(drift, PCR)={row['mean_cos_drift_pcr']:.4f}, negative drift-base={row['negative_cos_drift_base_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
