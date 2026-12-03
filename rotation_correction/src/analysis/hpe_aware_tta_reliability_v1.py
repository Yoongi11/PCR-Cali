from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from rotation_correction.src.analysis import neighbor_feature_space_calibratability_v1 as base
from rotation_correction.src.analysis.experiment_settings import (
    DEFAULT_METHOD_PREFIX,
    DEFAULT_MULTIPLY_SIDE,
    REPO_ROOT,
    SETTING_CONFIGS,
)
from rotation_correction.src.data_utils import ensure_dir, rotation_matrix_column_names
from rotation_correction.src.so3 import apply_rotation_residual, geodesic_distance_deg, so3_log_map

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    SKLEARN_AVAILABLE = False


EXPERIMENT_NAME = "hpe_aware_tta_reliability_v1"
DEFAULT_OUT_DIR = REPO_ROOT / EXPERIMENT_NAME
DEFAULT_TTA_PRED_ROOT = base.DEFAULT_TTA_PRED_ROOT
LOW_ERROR_QS = (0.25, 0.30, 0.40)
SCALING_Q = 0.30
LAMBDA_VALUES = (0.25, 0.50, 0.75, 1.00)
EPS = 1e-12

APPEARANCE_SOURCES = (
    "brightness_0.90",
    "brightness_1.10",
    "contrast_0.90",
    "contrast_1.10",
    "blur_light",
    "jpeg_compression",
)
CROP_SCALE_SOURCES = ("crop_0.90", "crop_0.95", "scale_1.05", "scale_0.95")
BOX_SHIFT_SOURCES = ("shift_left_5%", "shift_right_5%", "shift_up_5%", "shift_down_5%")
ROTATION_SOURCES = ("rotate_-5deg", "rotate_+5deg")

GROUP_DEFS: dict[str, dict[str, object]] = {
    "appearance": {"sources": APPEARANCE_SOURCES, "allow_partial": True, "kind": "requested"},
    "crop_scale": {"sources": CROP_SCALE_SOURCES, "allow_partial": True, "kind": "requested"},
    "box_shift": {"sources": BOX_SHIFT_SOURCES, "allow_partial": False, "kind": "requested"},
    "rotation_raw": {"sources": ROTATION_SOURCES, "allow_partial": False, "kind": "rotation_raw"},
    "mixed_crop_scale_box_shift": {
        "sources": CROP_SCALE_SOURCES + BOX_SHIFT_SOURCES,
        "allow_partial": False,
        "kind": "requested_mixed",
    },
    "mixed_crop_scale_box_shift_appearance": {
        "sources": CROP_SCALE_SOURCES + BOX_SHIFT_SOURCES + APPEARANCE_SOURCES,
        "allow_partial": False,
        "kind": "requested_mixed",
    },
    "mixed_crop_scale_box_shift_rotation": {
        "sources": CROP_SCALE_SOURCES + BOX_SHIFT_SOURCES + ROTATION_SOURCES,
        "allow_partial": False,
        "kind": "requires_compensated_rotation",
    },
    "mixed_available_crop_appearance": {
        "sources": ("crop_0.90", "crop_0.95") + APPEARANCE_SOURCES,
        "allow_partial": True,
        "kind": "extra_available_mixed",
    },
}

SOURCE_ALIASES = {
    "brightness_0.90": ("brightness_0.90", "brightness_0.9"),
    "brightness_1.10": ("brightness_1.10", "brightness_1.1"),
    "contrast_0.90": ("contrast_0.90", "contrast_0.9"),
    "contrast_1.10": ("contrast_1.10", "contrast_1.1"),
    "crop_0.90": ("crop_0.90", "center_crop_0.90", "center_crop_0.9"),
    "crop_0.95": ("crop_0.95", "center_crop_0.95"),
    "scale_1.05": ("scale_1.05", "scale_1.050", "scale_105"),
    "scale_0.95": ("scale_0.95", "scale_0.950", "scale_095"),
    "shift_left_5%": ("shift_left_5%", "translate_x_minus_05", "shift_left_05"),
    "shift_right_5%": ("shift_right_5%", "translate_x_plus_05", "shift_right_05"),
    "shift_up_5%": ("shift_up_5%", "translate_y_minus_05", "shift_up_05"),
    "shift_down_5%": ("shift_down_5%", "translate_y_plus_05", "shift_down_05"),
    "rotate_-5deg": ("rotate_-5deg", "rotation_-5deg", "rotate_m5deg"),
    "rotate_+5deg": ("rotate_+5deg", "rotation_+5deg", "rotate_p5deg"),
    "blur_light": ("blur_light",),
    "jpeg_compression": ("jpeg_compression", "jpeg"),
}

GROUP_FEATURE_SUFFIXES = (
    "tta_std_deg",
    "tta_range_deg",
    "drift_mean_norm_deg",
    "drift_max_norm_deg",
    "delta_pcr_norm_deg",
    "cos_drift_pcr",
    "projection_on_pcr_deg",
    "abs_projection_on_pcr_deg",
    "signed_projection_ratio",
)

EBASE_SUMMARY_COLUMNS = [
    "setting",
    "fold",
    "split",
    "tta_group",
    "feature",
    "low_error_q",
    "low_error_threshold",
    "spearman_feature_ebase",
    "pearson_feature_ebase",
    "auc_raw",
    "auc_negated",
    "best_auc",
    "best_direction",
    "bacc",
    "bacc_direction",
    "bacc_threshold",
    "threshold_source",
    "n_eval",
    "low_error_rate",
]

GAIN_SUMMARY_COLUMNS = [
    "setting",
    "fold",
    "split",
    "tta_group",
    "feature",
    "spearman_feature_gain",
    "pearson_feature_gain",
    "auc_raw",
    "auc_negated",
    "best_auc",
    "best_direction",
    "bacc",
    "bacc_direction",
    "bacc_threshold",
    "threshold_source",
    "n_eval",
    "negative_rate",
    "positive_rate",
]

SCALING_COLUMNS = [
    "setting",
    "fold",
    "split",
    "candidate_key",
    "selection_mode",
    "tta_group",
    "target",
    "strategy",
    "feature",
    "model",
    "params",
    "n_eval",
    "geo_pcr",
    "ncr_pcr",
    "geo",
    "ncr",
    "delta_geo",
    "delta_ncr",
    "mean_gain",
    "negative_damage",
    "positive_gain",
    "alpha_mean",
    "alpha_std",
    "low_alpha_count",
    "low_alpha_mean_ebase",
    "low_alpha_mean_gain_final",
    "low_alpha_mean_gain_pcr",
    "low_alpha_ncr",
]

BIN_COLUMNS = [
    "setting",
    "fold",
    "split",
    "task",
    "tta_group",
    "feature",
    "low_error_q",
    "direction",
    "bin_id",
    "bin_left",
    "bin_right",
    "count",
    "mean_score",
    "mean_ebase",
    "median_ebase",
    "low_error_rate",
    "mean_gain",
    "median_gain",
    "ncr",
    "positive_correction_rate",
]


@dataclass
class SplitBundle:
    name: str
    frame: pd.DataFrame


@dataclass
class FoldContext:
    setting: str
    display_name: str
    fold: int
    pcr_method: str
    groups: dict[str, list[str]]
    group_features: dict[str, list[str]]
    train: pd.DataFrame
    val: pd.DataFrame | None
    test: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HPE-aware TTA reliability diagnostics and soft scaling for frozen PCR-Cali."
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--tta-pred-root", default=str(DEFAULT_TTA_PRED_ROOT))
    parser.add_argument(
        "--settings",
        nargs="*",
        default=[setting.name for setting in SETTING_CONFIGS],
        choices=[setting.name for setting in SETTING_CONFIGS],
    )
    parser.add_argument("--method-prefix", default=DEFAULT_METHOD_PREFIX)
    parser.add_argument("--multiply-side", default=DEFAULT_MULTIPLY_SIDE, choices=("left", "right"))
    parser.add_argument("--num-bins", type=int, default=10)
    parser.add_argument("--top-features-per-group", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-query-samples", type=int, default=0, help="Optional smoke-test cap for val/test.")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def _json_params(params: dict) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def _finite_mean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    w = pd.to_numeric(weights, errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not mask.any():
        return float("nan")
    return float(np.sum(v[mask] * w[mask]) / np.sum(w[mask]))


def _numeric(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    return base._numeric(df, col, default)


def _safe_col(text: str) -> str:
    return (
        str(text)
        .replace(".", "p")
        .replace("-", "m")
        .replace("+", "p")
        .replace("%", "pct")
        .replace("/", "_")
        .replace(" ", "_")
    )


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    mask = np.isfinite(labels) & np.isfinite(scores)
    if int(mask.sum()) < 2:
        return float("nan")
    y = labels[mask].astype(np.int32, copy=False)
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y, scores[mask]))
    except Exception:
        return float("nan")


def _safe_bacc(labels: np.ndarray, pred: np.ndarray) -> float:
    mask = np.isfinite(labels) & np.isfinite(pred)
    if int(mask.sum()) < 2:
        return float("nan")
    y = labels[mask].astype(np.int32, copy=False)
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(balanced_accuracy_score(y, pred[mask].astype(np.int32, copy=False)))
    except Exception:
        return float("nan")


def _safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = np.asarray(x[mask], dtype=np.float64)
    yv = np.asarray(y[mask], dtype=np.float64)
    n = int(len(xv))
    if n < 3 or np.nanstd(xv) <= EPS or np.nanstd(yv) <= EPS:
        return float("nan"), float("nan"), n
    if scipy_stats is not None:
        spearman = float(scipy_stats.spearmanr(xv, yv).statistic)
        pearson = float(scipy_stats.pearsonr(xv, yv).statistic)
        return spearman, pearson, n
    pearson = float(np.corrcoef(xv, yv)[0, 1])
    xr = pd.Series(xv).rank(method="average").to_numpy(dtype=np.float64)
    yr = pd.Series(yv).rank(method="average").to_numpy(dtype=np.float64)
    spearman = float(np.corrcoef(xr, yr)[0, 1])
    return spearman, pearson, n


def _threshold_candidates(scores: np.ndarray, max_candidates: int = 21) -> np.ndarray:
    valid = np.asarray(scores, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return np.asarray([0.0], dtype=np.float64)
    unique = np.unique(valid)
    if unique.size <= max_candidates:
        mids = (unique[:-1] + unique[1:]) * 0.5
        return np.unique(np.concatenate([unique[:1] - 1e-9, mids, unique[-1:] + 1e-9, [0.0]])).astype(np.float64)
    qs = np.linspace(0.02, 0.98, max_candidates)
    return np.unique(np.nanquantile(valid, qs)).astype(np.float64)


def _select_bacc_direction_threshold(
    tune_scores: np.ndarray,
    tune_labels: np.ndarray,
) -> tuple[float, float, float]:
    best_bacc = float("nan")
    best_direction = 1.0
    best_threshold = 0.0
    for direction in (1.0, -1.0):
        oriented = np.asarray(tune_scores, dtype=np.float64) * direction
        for threshold in _threshold_candidates(oriented, max_candidates=41):
            pred = (oriented >= threshold).astype(np.int32)
            bacc = _safe_bacc(tune_labels, pred)
            if not np.isfinite(bacc):
                continue
            if (not np.isfinite(best_bacc)) or bacc > best_bacc:
                best_bacc = float(bacc)
                best_direction = float(direction)
                best_threshold = float(threshold)
    return best_bacc, best_direction, best_threshold


def _rotation_cols_present(df: pd.DataFrame, prefix: str) -> bool:
    return all(col in df.columns for col in rotation_matrix_column_names(prefix))


def _load_rotation_array(df: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = rotation_matrix_column_names(prefix)
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing rotation columns for {prefix}: {missing}")
    return df[cols].to_numpy(dtype=np.float32).reshape(-1, 3, 3)


def _source_prefix_candidates(source: str) -> tuple[str, ...]:
    aliases = SOURCE_ALIASES.get(source, (source,))
    prefixes: list[str] = []
    for alias in aliases:
        safe = _safe_col(alias)
        base_safe = base._safe_source_name(alias)
        prefixes.extend(
            [
                f"tta_{alias}_R",
                f"tta_{safe}_R",
                f"tta_{base_safe}_R",
                f"{alias}_R",
                f"{safe}_R",
                f"{base_safe}_R",
                f"R_{alias}",
                f"R_{safe}",
                f"R_{base_safe}",
            ]
        )
    return tuple(dict.fromkeys(prefixes))


def _source_available(df: pd.DataFrame, source: str) -> bool:
    if _find_source_prefix(df, source) is not None:
        return True
    if source in {"shift_left_5%", "shift_right_5%", "shift_up_5%", "shift_down_5%"}:
        raw_map = {
            "shift_left_5%": "translate_x_minus_05",
            "shift_right_5%": "translate_x_plus_05",
            "shift_up_5%": "translate_y_minus_05",
            "shift_down_5%": "translate_y_plus_05",
        }
        return _find_source_prefix(df, raw_map[source]) is not None
    return False


def _find_source_prefix(df: pd.DataFrame, source: str) -> str | None:
    for prefix in _source_prefix_candidates(source):
        if _rotation_cols_present(df, prefix):
            return prefix
    if source in {"shift_left_5%", "shift_right_5%", "shift_up_5%", "shift_down_5%"}:
        raw_map = {
            "shift_left_5%": "translate_x_minus_05",
            "shift_right_5%": "translate_x_plus_05",
            "shift_up_5%": "translate_y_minus_05",
            "shift_down_5%": "translate_y_plus_05",
        }
        return _find_source_prefix(df, raw_map[source])
    return None


def _find_original_prefix(df: pd.DataFrame) -> str | None:
    for prefix in ("tta_original_R", "original_R", "R_original", "R_pred"):
        if _rotation_cols_present(df, prefix):
            return prefix
    return None


def _load_tta_predictions(setting: str, root: Path) -> tuple[pd.DataFrame | None, tuple[str, ...], str]:
    candidates = (
        root / f"{setting}_tta_predictions.npz",
        root / f"{setting}_tta_predictions.csv",
        root / f"{setting}_tta_rotations.npz",
        root / f"{setting}_tta_rotations.csv",
        root / setting / "tta_predictions.npz",
        root / setting / "tta_predictions.csv",
    )
    wanted_sources = tuple(dict.fromkeys(sum((tuple(v["sources"]) for v in GROUP_DEFS.values()), tuple())))
    for path in candidates:
        df = base._read_tta_prediction_file(path)
        if df is None:
            continue
        original_prefix = _find_original_prefix(df)
        if original_prefix is None:
            continue
        available = tuple(source for source in wanted_sources if _source_available(df, source))
        out = df.copy()
        out["_merge_key"] = base._sample_keys(out)
        out = out.drop_duplicates("_merge_key")
        return out, available, f"sourcewise:{path}"
    return None, tuple(), "sourcewise_missing"


def _group_availability_rows(
    *,
    setting: str,
    tta_status: str,
    strict_sources: tuple[str, ...],
) -> tuple[list[dict], dict[str, list[str]]]:
    rows: list[dict] = []
    groups: dict[str, list[str]] = {}
    source_set = set(strict_sources)
    for group_name, spec in GROUP_DEFS.items():
        requested = tuple(spec["sources"])
        available = [source for source in requested if source in source_set]
        missing = [source for source in requested if source not in source_set]
        allow_partial = bool(spec.get("allow_partial", False))
        kind = str(spec.get("kind", "requested"))
        if kind == "requires_compensated_rotation":
            status = "unavailable_rotation_compensation_not_verified"
            usable = []
        elif available and (allow_partial or not missing):
            status = "available" if not missing else "partial"
            usable = available
        else:
            status = "unavailable"
            usable = []
        if group_name == "rotation_raw" and usable:
            status = "rotation_raw_not_compensated"
        groups[group_name] = usable
        rows.append(
            {
                "setting": setting,
                "tta_status": tta_status,
                "tta_group": group_name,
                "kind": kind,
                "status": status,
                "requested_sources": ",".join(requested),
                "available_sources": ",".join(available),
                "missing_sources": ",".join(missing),
                "usable_sources": ",".join(usable),
                "n_requested": int(len(requested)),
                "n_available": int(len(available)),
                "n_usable": int(len(usable)),
            }
        )
    return rows, groups


def _merge_tta(df: pd.DataFrame, tta_df: pd.DataFrame | None) -> pd.DataFrame:
    if tta_df is None:
        return df.copy()
    out = df.copy()
    out["_merge_key"] = base._sample_keys(out)
    merged = out.merge(tta_df, on="_merge_key", how="left", suffixes=("", "_tta_src"))
    return merged.drop(columns=["_merge_key"], errors="ignore")


def _cosine_and_projection(drift: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    drift = np.asarray(drift, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    drift_norm = np.linalg.norm(drift, axis=1)
    delta_norm = np.linalg.norm(delta, axis=1)
    zero = (drift_norm <= EPS) | (delta_norm <= EPS)
    cos = np.zeros(len(drift), dtype=np.float64)
    projection = np.zeros(len(drift), dtype=np.float64)
    valid = ~zero
    if valid.any():
        cos[valid] = np.sum(drift[valid] * delta[valid], axis=1) / np.clip(drift_norm[valid] * delta_norm[valid], EPS, None)
        cos[valid] = np.clip(cos[valid], -1.0, 1.0)
        projection[valid] = np.sum(drift[valid] * delta[valid], axis=1) / np.clip(delta_norm[valid], EPS, None)
    return cos, projection, zero.astype(np.float64)


def _build_group_features(df: pd.DataFrame, group_name: str, sources: list[str]) -> tuple[pd.DataFrame, list[str]]:
    out = pd.DataFrame(index=df.index)
    if not sources:
        return out, []
    original_prefix = _find_original_prefix(df)
    if original_prefix is None:
        return out, []

    r0 = _load_rotation_array(df, original_prefix)
    delta = df[["delta_pcr_x", "delta_pcr_y", "delta_pcr_z"]].to_numpy(dtype=np.float64)
    delta_norm = np.linalg.norm(delta, axis=1)
    delta_norm_deg = np.rad2deg(delta_norm)
    drift_vectors: list[np.ndarray] = []
    drift_norms: list[np.ndarray] = []
    feature_cols: list[str] = []

    for source in sources:
        prefix = _find_source_prefix(df, source)
        if prefix is None:
            continue
        rm = _load_rotation_array(df, prefix)
        rel = rm @ np.transpose(r0, (0, 2, 1))
        with torch.no_grad():
            drift = so3_log_map(torch.from_numpy(rel.astype(np.float32, copy=False))).numpy().astype(np.float64)
        cos, projection, zero = _cosine_and_projection(drift, delta)
        source_safe = _safe_col(source)
        source_cols = [
            f"{group_name}__{source_safe}_source_drift_norm_deg",
            f"{group_name}__{source_safe}_source_cos_drift_pcr",
            f"{group_name}__{source_safe}_source_projection_on_pcr_deg",
            f"{group_name}__{source_safe}_source_zero_mask",
        ]
        norm = np.linalg.norm(drift, axis=1)
        out[source_cols[0]] = np.rad2deg(norm)
        out[source_cols[1]] = cos
        out[source_cols[2]] = np.rad2deg(projection)
        out[source_cols[3]] = zero
        feature_cols.extend(source_cols[:3])
        drift_vectors.append(drift)
        drift_norms.append(norm)

    if not drift_vectors:
        return out, []

    drift_stack = np.stack(drift_vectors, axis=1)
    norm_stack = np.stack(drift_norms, axis=1)
    mean_drift = np.nanmean(drift_stack, axis=1)
    mean_norm = np.linalg.norm(mean_drift, axis=1)
    cos_mean, projection_mean, zero_mean = _cosine_and_projection(mean_drift, delta)
    drift_deg = np.rad2deg(drift_stack)
    component_std = np.nanstd(drift_deg, axis=1)
    tta_std_deg = np.linalg.norm(component_std, axis=1)
    norm_stack_deg = np.rad2deg(norm_stack)

    group_cols = [f"{group_name}_{suffix}" for suffix in GROUP_FEATURE_SUFFIXES]
    out[group_cols[0]] = tta_std_deg
    out[group_cols[1]] = np.nanmax(norm_stack_deg, axis=1) - np.nanmin(norm_stack_deg, axis=1)
    out[group_cols[2]] = np.rad2deg(mean_norm)
    out[group_cols[3]] = np.nanmax(norm_stack_deg, axis=1)
    out[group_cols[4]] = delta_norm_deg
    out[group_cols[5]] = cos_mean
    out[group_cols[6]] = np.rad2deg(projection_mean)
    out[group_cols[7]] = np.abs(out[group_cols[6]].to_numpy(dtype=np.float64))
    out[group_cols[8]] = out[group_cols[6]].to_numpy(dtype=np.float64) / np.clip(delta_norm_deg, EPS, None)
    out[f"{group_name}_mean_drift_zero_mask"] = zero_mean
    feature_cols = list(group_cols) + feature_cols
    return out, feature_cols


def _attach_tta_features(
    df: pd.DataFrame,
    *,
    tta_df: pd.DataFrame | None,
    groups: dict[str, list[str]],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    merged = _merge_tta(df, tta_df)
    parts = [df.reset_index(drop=True).copy()]
    group_features: dict[str, list[str]] = {}
    for group_name, sources in groups.items():
        features, cols = _build_group_features(merged, group_name, sources)
        if cols:
            parts.append(features.reset_index(drop=True))
        group_features[group_name] = cols
    out = pd.concat(parts, axis=1)
    return out, group_features


def _load_split(
    path: Path,
    *,
    split_name: str,
    fold: int,
    pcr_method: str,
    multiply_side: str,
    max_query_samples: int,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    if split_name in {"val", "test"} and max_query_samples and max_query_samples > 0:
        df = df.head(int(max_query_samples)).copy()
    out = base._append_required_columns(df, pcr_method=pcr_method, multiply_side=multiply_side, buffer_deg=0.1)
    out["sample_id"] = base._sample_ids(out, fold)
    out["split"] = split_name
    return out


def _active_features(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    active: list[str] = []
    for col in cols:
        if col not in df.columns:
            continue
        values = _numeric(df, col).to_numpy(dtype=np.float64)
        if np.isfinite(values).sum() >= 3 and np.nanstd(values[np.isfinite(values)]) > EPS:
            active.append(col)
    return active


def _low_error_threshold(df: pd.DataFrame, q: float) -> float:
    values = _numeric(df, "e_base").to_numpy(dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if values.size else float("nan")


def _labels_low_error(df: pd.DataFrame, threshold: float) -> np.ndarray:
    e_base = _numeric(df, "e_base").to_numpy(dtype=np.float64)
    return (e_base <= threshold).astype(np.int32)


def _labels_negative(df: pd.DataFrame) -> np.ndarray:
    g = _numeric(df, "g").to_numpy(dtype=np.float64)
    return (g < 0.0).astype(np.int32)


def _diagnose_ebase_feature(
    *,
    setting: str,
    fold: int,
    split: str,
    group_name: str,
    feature: str,
    eval_df: pd.DataFrame,
    tune_df: pd.DataFrame,
    low_error_threshold: float,
    q: float,
    threshold_source: str,
) -> dict:
    scores = _numeric(eval_df, feature).to_numpy(dtype=np.float64)
    tune_scores = _numeric(tune_df, feature).to_numpy(dtype=np.float64)
    e_base = _numeric(eval_df, "e_base").to_numpy(dtype=np.float64)
    labels = _labels_low_error(eval_df, low_error_threshold)
    tune_labels = _labels_low_error(tune_df, low_error_threshold)
    auc_raw = _safe_auc(labels, scores)
    auc_neg = _safe_auc(labels, -scores)
    best_direction = 1.0 if (np.nan_to_num(auc_raw, nan=-np.inf) >= np.nan_to_num(auc_neg, nan=-np.inf)) else -1.0
    best_auc = max(np.nan_to_num(auc_raw, nan=-np.inf), np.nan_to_num(auc_neg, nan=-np.inf))
    best_auc = float(best_auc) if np.isfinite(best_auc) else float("nan")
    bacc, bacc_direction, bacc_threshold = _select_bacc_direction_threshold(tune_scores, tune_labels)
    pred = (scores * bacc_direction >= bacc_threshold).astype(np.int32)
    eval_bacc = _safe_bacc(labels, pred)
    spearman, pearson, n = _safe_corr(scores, e_base)
    return {
        "setting": setting,
        "fold": int(fold),
        "split": split,
        "tta_group": group_name,
        "feature": feature,
        "low_error_q": float(q),
        "low_error_threshold": float(low_error_threshold),
        "spearman_feature_ebase": spearman,
        "pearson_feature_ebase": pearson,
        "auc_raw": auc_raw,
        "auc_negated": auc_neg,
        "best_auc": best_auc,
        "best_direction": best_direction,
        "bacc": eval_bacc,
        "bacc_direction": bacc_direction,
        "bacc_threshold": bacc_threshold,
        "threshold_source": threshold_source,
        "n_eval": int(n),
        "low_error_rate": float(np.mean(labels)) if len(labels) else np.nan,
    }


def _diagnose_gain_feature(
    *,
    setting: str,
    fold: int,
    split: str,
    group_name: str,
    feature: str,
    eval_df: pd.DataFrame,
    tune_df: pd.DataFrame,
    threshold_source: str,
) -> dict:
    scores = _numeric(eval_df, feature).to_numpy(dtype=np.float64)
    tune_scores = _numeric(tune_df, feature).to_numpy(dtype=np.float64)
    g = _numeric(eval_df, "g").to_numpy(dtype=np.float64)
    labels = _labels_negative(eval_df)
    tune_labels = _labels_negative(tune_df)
    auc_raw = _safe_auc(labels, scores)
    auc_neg = _safe_auc(labels, -scores)
    best_direction = 1.0 if (np.nan_to_num(auc_raw, nan=-np.inf) >= np.nan_to_num(auc_neg, nan=-np.inf)) else -1.0
    best_auc = max(np.nan_to_num(auc_raw, nan=-np.inf), np.nan_to_num(auc_neg, nan=-np.inf))
    best_auc = float(best_auc) if np.isfinite(best_auc) else float("nan")
    bacc, bacc_direction, bacc_threshold = _select_bacc_direction_threshold(tune_scores, tune_labels)
    pred = (scores * bacc_direction >= bacc_threshold).astype(np.int32)
    eval_bacc = _safe_bacc(labels, pred)
    spearman, pearson, n = _safe_corr(scores, g)
    return {
        "setting": setting,
        "fold": int(fold),
        "split": split,
        "tta_group": group_name,
        "feature": feature,
        "spearman_feature_gain": spearman,
        "pearson_feature_gain": pearson,
        "auc_raw": auc_raw,
        "auc_negated": auc_neg,
        "best_auc": best_auc,
        "best_direction": best_direction,
        "bacc": eval_bacc,
        "bacc_direction": bacc_direction,
        "bacc_threshold": bacc_threshold,
        "threshold_source": threshold_source,
        "n_eval": int(n),
        "negative_rate": float(np.mean(labels)) if len(labels) else np.nan,
        "positive_rate": float(np.mean(g > 0.0)) if len(g) else np.nan,
    }


def _bin_stats(
    *,
    setting: str,
    fold: int,
    split: str,
    task: str,
    group_name: str,
    feature: str,
    df: pd.DataFrame,
    score: np.ndarray,
    direction: float,
    low_error_threshold: float,
    q: float | None,
    num_bins: int,
) -> list[dict]:
    oriented = np.asarray(score, dtype=np.float64) * float(direction)
    valid = np.isfinite(oriented)
    if int(valid.sum()) < 3:
        return []
    try:
        bin_ids = pd.qcut(oriented[valid], q=num_bins, labels=False, duplicates="drop")
    except ValueError:
        return []
    full_bins = np.full(len(oriented), -1, dtype=np.int32)
    full_bins[np.where(valid)[0]] = np.asarray(bin_ids, dtype=np.int32)
    rows: list[dict] = []
    e_base = _numeric(df, "e_base").to_numpy(dtype=np.float64)
    g = _numeric(df, "g").to_numpy(dtype=np.float64)
    low = _labels_low_error(df, low_error_threshold) if np.isfinite(low_error_threshold) else np.zeros(len(df), dtype=np.int32)
    for bin_id in sorted(set(full_bins[full_bins >= 0].tolist())):
        mask = full_bins == bin_id
        if not mask.any():
            continue
        values = oriented[mask]
        g_v = g[mask]
        e_v = e_base[mask]
        rows.append(
            {
                "setting": setting,
                "fold": int(fold),
                "split": split,
                "task": task,
                "tta_group": group_name,
                "feature": feature,
                "low_error_q": float(q) if q is not None else np.nan,
                "direction": float(direction),
                "bin_id": int(bin_id),
                "bin_left": float(np.nanmin(values)),
                "bin_right": float(np.nanmax(values)),
                "count": int(mask.sum()),
                "mean_score": float(np.nanmean(values)),
                "mean_ebase": float(np.nanmean(e_v)),
                "median_ebase": float(np.nanmedian(e_v)),
                "low_error_rate": float(np.mean(low[mask])) if task == "ebase" else np.nan,
                "mean_gain": float(np.nanmean(g_v)),
                "median_gain": float(np.nanmedian(g_v)),
                "ncr": float(np.mean(g_v < 0.0)),
                "positive_correction_rate": float(np.mean(g_v > 0.0)),
            }
        )
    return rows


def _apply_scaled_delta(df: pd.DataFrame, alpha: np.ndarray, *, multiply_side: str) -> np.ndarray:
    r_pred = _load_rotation_array(df, "R_pred")
    r_gt = _load_rotation_array(df, "R_gt")
    delta = df[["delta_pcr_x", "delta_pcr_y", "delta_pcr_z"]].to_numpy(dtype=np.float32)
    alpha = np.asarray(alpha, dtype=np.float32)
    valid = np.isfinite(alpha)
    out = np.full(len(df), np.nan, dtype=np.float64)
    if not valid.any():
        return out
    with torch.no_grad():
        r_final, _ = apply_rotation_residual(
            torch.from_numpy(r_pred[valid].astype(np.float32, copy=False)),
            torch.from_numpy((delta[valid] * alpha[valid, None]).astype(np.float32, copy=False)),
            multiply_side=multiply_side,
        )
        geo = geodesic_distance_deg(
            r_final,
            torch.from_numpy(r_gt[valid].astype(np.float32, copy=False)),
        ).numpy()
    out[valid] = geo.astype(np.float64, copy=False)
    return out


def _scaling_metrics(
    df: pd.DataFrame,
    alpha: np.ndarray,
    *,
    multiply_side: str,
) -> tuple[dict, np.ndarray]:
    alpha = np.clip(np.asarray(alpha, dtype=np.float64), 0.0, 1.0)
    e_final = _apply_scaled_delta(df, alpha, multiply_side=multiply_side)
    e_base = _numeric(df, "e_base").to_numpy(dtype=np.float64)
    e_pcr = _numeric(df, "e_pcr").to_numpy(dtype=np.float64)
    valid = np.isfinite(e_base) & np.isfinite(e_pcr) & np.isfinite(e_final) & np.isfinite(alpha)
    if not valid.any():
        return {
            "n_eval": 0,
            "geo_pcr": np.nan,
            "ncr_pcr": np.nan,
            "geo": np.nan,
            "ncr": np.nan,
            "delta_geo": np.nan,
            "delta_ncr": np.nan,
            "mean_gain": np.nan,
            "negative_damage": np.nan,
            "positive_gain": np.nan,
            "alpha_mean": np.nan,
            "alpha_std": np.nan,
            "low_alpha_count": 0,
            "low_alpha_mean_ebase": np.nan,
            "low_alpha_mean_gain_final": np.nan,
            "low_alpha_mean_gain_pcr": np.nan,
            "low_alpha_ncr": np.nan,
        }, e_final

    base_v = e_base[valid]
    pcr_v = e_pcr[valid]
    final_v = e_final[valid]
    alpha_v = alpha[valid]
    gain_final = base_v - final_v
    gain_pcr = base_v - pcr_v
    harm = final_v > base_v
    help_mask = final_v < base_v
    low_alpha = alpha_v < 0.5
    geo_pcr = float(np.mean(pcr_v))
    ncr_pcr = float(np.mean(pcr_v > base_v))
    geo = float(np.mean(final_v))
    ncr = float(np.mean(harm))
    metrics = {
        "n_eval": int(valid.sum()),
        "geo_pcr": geo_pcr,
        "ncr_pcr": ncr_pcr,
        "geo": geo,
        "ncr": ncr,
        "delta_geo": geo - geo_pcr,
        "delta_ncr": ncr - ncr_pcr,
        "mean_gain": float(np.mean(gain_final)),
        "negative_damage": float(np.mean(final_v[harm] - base_v[harm])) if np.any(harm) else 0.0,
        "positive_gain": float(np.mean(base_v[help_mask] - final_v[help_mask])) if np.any(help_mask) else 0.0,
        "alpha_mean": float(np.mean(alpha_v)),
        "alpha_std": float(np.std(alpha_v, ddof=0)),
        "low_alpha_count": int(np.sum(low_alpha)),
        "low_alpha_mean_ebase": float(np.mean(base_v[low_alpha])) if np.any(low_alpha) else np.nan,
        "low_alpha_mean_gain_final": float(np.mean(gain_final[low_alpha])) if np.any(low_alpha) else np.nan,
        "low_alpha_mean_gain_pcr": float(np.mean(gain_pcr[low_alpha])) if np.any(low_alpha) else np.nan,
        "low_alpha_ncr": float(np.mean(harm[low_alpha])) if np.any(low_alpha) else np.nan,
    }
    return metrics, e_final


def _scaling_row(
    *,
    setting: str,
    fold: int,
    split: str,
    candidate_key: str,
    selection_mode: str,
    group_name: str,
    target: str,
    strategy: str,
    feature: str,
    model: str,
    params: dict,
    metrics: dict,
) -> dict:
    row = {col: metrics.get(col, np.nan) for col in SCALING_COLUMNS}
    row.update(
        {
            "setting": setting,
            "fold": int(fold),
            "split": split,
            "candidate_key": candidate_key,
            "selection_mode": selection_mode,
            "tta_group": group_name,
            "target": target,
            "strategy": strategy,
            "feature": feature,
            "model": model,
            "params": _json_params(params),
        }
    )
    return row


def _build_classifier(model_name: str, seed: int):
    if model_name == "logistic_regression":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_name == "random_forest":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model: {model_name}")


def _target_labels(df: pd.DataFrame, target: str, low_error_threshold: float) -> np.ndarray:
    if target == "low_error":
        return _labels_low_error(df, low_error_threshold)
    if target == "negative_correction":
        return _labels_negative(df)
    raise ValueError(f"Unknown target: {target}")


def _top_single_features(
    *,
    setting: str,
    fold: int,
    group_features: dict[str, list[str]],
    ebase_rows: pd.DataFrame,
    gain_rows: pd.DataFrame,
    top_n: int,
) -> list[tuple[str, str, str, float]]:
    selected: list[tuple[str, str, str, float]] = []
    ebase = ebase_rows[
        (ebase_rows["setting"] == setting)
        & (ebase_rows["fold"] == fold)
        & (ebase_rows["split"] == "val")
        & (np.isclose(pd.to_numeric(ebase_rows["low_error_q"], errors="coerce"), SCALING_Q))
    ].copy()
    gain = gain_rows[
        (gain_rows["setting"] == setting)
        & (gain_rows["fold"] == fold)
        & (gain_rows["split"] == "val")
    ].copy()
    for group_name, cols in group_features.items():
        if not cols:
            continue
        sub = ebase[ebase["tta_group"] == group_name].copy()
        if not sub.empty:
            sub = sub.sort_values("best_auc", ascending=False).head(int(top_n))
            for row in sub.itertuples(index=False):
                selected.append((group_name, "low_error", str(row.feature), float(row.best_direction)))
        sub = gain[gain["tta_group"] == group_name].copy()
        if not sub.empty:
            sub = sub.sort_values("best_auc", ascending=False).head(int(top_n))
            for row in sub.itertuples(index=False):
                selected.append((group_name, "negative_correction", str(row.feature), float(row.best_direction)))
    dedup: list[tuple[str, str, str, float]] = []
    seen = set()
    for item in selected:
        key = item[:3]
        if key in seen:
            continue
        seen.add(key)
        dedup.append(item)
    return dedup


def _evaluate_single_feature_scaling(
    *,
    context: FoldContext,
    feature_rows: list[tuple[str, str, str, float]],
    multiply_side: str,
) -> list[dict]:
    if context.val is None or context.val.empty:
        return []
    rows: list[dict] = []
    for group_name, target, feature, direction in feature_rows:
        if feature not in context.val.columns or feature not in context.test.columns:
            continue
        val_score = _numeric(context.val, feature).to_numpy(dtype=np.float64) * float(direction)
        test_score = _numeric(context.test, feature).to_numpy(dtype=np.float64) * float(direction)
        thresholds = _threshold_candidates(val_score, max_candidates=17)
        for lambda_value in LAMBDA_VALUES:
            best_val: tuple[float, float, float, dict] | None = None
            for threshold in thresholds:
                p_val = (val_score >= threshold).astype(np.float64)
                alpha_val = np.clip(1.0 - float(lambda_value) * p_val, 0.0, 1.0)
                metrics_val, _ = _scaling_metrics(context.val, alpha_val, multiply_side=multiply_side)
                if not np.isfinite(metrics_val["geo"]):
                    continue
                sort_key = (float(metrics_val["geo"]), float(metrics_val["ncr"]), abs(float(threshold)))
                if best_val is None or sort_key < best_val[:3]:
                    params = {
                        "direction": float(direction),
                        "lambda": float(lambda_value),
                        "threshold": float(threshold),
                        "threshold_source": "val",
                    }
                    best_val = (sort_key[0], sort_key[1], sort_key[2], params)
            if best_val is None:
                continue
            params = best_val[3]
            candidate_key = (
                f"single_feature_threshold|{target}|{group_name}|{feature}|"
                f"dir={float(direction):.0f}|lambda={float(lambda_value):.2f}"
            )
            threshold = float(params["threshold"])
            alpha_val = np.clip(1.0 - float(lambda_value) * (val_score >= threshold).astype(np.float64), 0.0, 1.0)
            alpha_test = np.clip(1.0 - float(lambda_value) * (test_score >= threshold).astype(np.float64), 0.0, 1.0)
            for split, df, alpha in (("val", context.val, alpha_val), ("test", context.test, alpha_test)):
                metrics, _ = _scaling_metrics(df, alpha, multiply_side=multiply_side)
                rows.append(
                    _scaling_row(
                        setting=context.setting,
                        fold=context.fold,
                        split=split,
                        candidate_key=candidate_key,
                        selection_mode="candidate",
                        group_name=group_name,
                        target=target,
                        strategy="single_feature_threshold",
                        feature=feature,
                        model="",
                        params=params,
                        metrics=metrics,
                    )
                )
    return rows


def _evaluate_model_scaling(
    *,
    context: FoldContext,
    multiply_side: str,
    seed: int,
) -> list[dict]:
    if not SKLEARN_AVAILABLE or context.val is None or context.val.empty:
        return []
    rows: list[dict] = []
    low_error_threshold = _low_error_threshold(context.train, SCALING_Q)
    for group_name, feature_cols in context.group_features.items():
        active = _active_features(context.train, feature_cols)
        if not active:
            continue
        x_train = context.train[active].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        x_val = context.val[active].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        x_test = context.test[active].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        for target in ("low_error", "negative_correction"):
            y_train = _target_labels(context.train, target, low_error_threshold)
            if len(np.unique(y_train[np.isfinite(y_train)])) < 2:
                continue
            for model_name in ("logistic_regression", "random_forest"):
                try:
                    clf = _build_classifier(model_name, seed + context.fold)
                    clf.fit(x_train, y_train)
                    p_val = clf.predict_proba(x_val)[:, 1].astype(np.float64)
                    p_test = clf.predict_proba(x_test)[:, 1].astype(np.float64)
                except Exception:
                    continue
                for lambda_value in LAMBDA_VALUES:
                    candidate_key = f"{model_name}|{target}|{group_name}|lambda={float(lambda_value):.2f}"
                    params = {
                        "lambda": float(lambda_value),
                        "active_features": "|".join(active),
                        "active_feature_count": int(len(active)),
                    }
                    alpha_val = np.clip(1.0 - float(lambda_value) * p_val, 0.0, 1.0)
                    alpha_test = np.clip(1.0 - float(lambda_value) * p_test, 0.0, 1.0)
                    for split, df, alpha in (("val", context.val, alpha_val), ("test", context.test, alpha_test)):
                        metrics, _ = _scaling_metrics(df, alpha, multiply_side=multiply_side)
                        rows.append(
                            _scaling_row(
                                setting=context.setting,
                                fold=context.fold,
                                split=split,
                                candidate_key=candidate_key,
                                selection_mode="candidate",
                                group_name=group_name,
                                target=target,
                                strategy=model_name,
                                feature="group_features",
                                model=model_name,
                                params=params,
                                metrics=metrics,
                            )
                        )
    return rows


def _pcr_baseline_scaling_rows(context: FoldContext, *, multiply_side: str) -> list[dict]:
    rows: list[dict] = []
    for split, df in (("val", context.val), ("test", context.test)):
        if df is None or df.empty:
            continue
        alpha = np.ones(len(df), dtype=np.float64)
        metrics, _ = _scaling_metrics(df, alpha, multiply_side=multiply_side)
        rows.append(
            _scaling_row(
                setting=context.setting,
                fold=context.fold,
                split=split,
                candidate_key="pcr_baseline",
                selection_mode="baseline",
                group_name="pcr_baseline",
                target="",
                strategy="pcr_baseline",
                feature="",
                model="",
                params={},
                metrics=metrics,
            )
        )
    return rows


def _aggregate_metric_table(df: pd.DataFrame, columns: list[str], group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict] = []
    for keys, group in df.groupby(group_cols, sort=True, dropna=False):
        row = dict(zip(group_cols, keys))
        weights = pd.to_numeric(group["n_eval"], errors="coerce").fillna(0.0)
        for col in columns:
            if col in group_cols:
                continue
            if col in {"fold", "params", "requested_sources", "available_sources", "missing_sources", "usable_sources"}:
                continue
            if col not in group.columns:
                row[col] = np.nan
                continue
            if pd.api.types.is_numeric_dtype(group[col]):
                row[col] = _weighted_mean(group[col], weights) if "n_eval" in group.columns else _finite_mean(group[col])
            else:
                vals = [str(v) for v in group[col].dropna().unique().tolist()]
                row[col] = vals[0] if len(vals) == 1 else "|".join(vals[:5])
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=columns)


def _aggregate_diagnostics(
    ebase_fold: pd.DataFrame,
    gain_fold: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ebase_group_cols = ["setting", "split", "tta_group", "feature", "low_error_q"]
    gain_group_cols = ["setting", "split", "tta_group", "feature"]
    ebase = _aggregate_metric_table(ebase_fold, [c for c in EBASE_SUMMARY_COLUMNS if c != "fold"], ebase_group_cols)
    gain = _aggregate_metric_table(gain_fold, [c for c in GAIN_SUMMARY_COLUMNS if c != "fold"], gain_group_cols)
    return ebase, gain


def _aggregate_scaling(fold_df: pd.DataFrame) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame(columns=[c for c in SCALING_COLUMNS if c != "fold"])
    group_cols = [
        "setting",
        "split",
        "candidate_key",
        "selection_mode",
        "tta_group",
        "target",
        "strategy",
        "feature",
        "model",
    ]
    rows: list[dict] = []
    for keys, group in fold_df.groupby(group_cols, sort=True, dropna=False):
        row = dict(zip(group_cols, keys))
        weights = pd.to_numeric(group["n_eval"], errors="coerce").fillna(0.0)
        row["params"] = "fold_specific" if group["params"].nunique(dropna=False) > 1 else str(group["params"].iloc[0])
        for col in SCALING_COLUMNS:
            if col in row or col in {"fold", "params"}:
                continue
            if col not in group.columns:
                row[col] = np.nan
            elif pd.api.types.is_numeric_dtype(group[col]):
                row[col] = _weighted_mean(group[col], weights)
            else:
                row[col] = str(group[col].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=[c for c in SCALING_COLUMNS if c != "fold"])


def _select_scaling_candidates(scaling_df: pd.DataFrame) -> pd.DataFrame:
    if scaling_df.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    val = scaling_df[(scaling_df["split"] == "val") & (scaling_df["strategy"] != "pcr_baseline")].copy()
    test = scaling_df[scaling_df["split"] == "test"].copy()
    for setting, group in val.groupby("setting", sort=True):
        for mode, sort_cols in (
            ("geo_primary", ["geo", "ncr"]),
            ("ncr_primary", ["ncr", "geo"]),
        ):
            candidates = group[np.isfinite(pd.to_numeric(group[sort_cols[0]], errors="coerce"))].copy()
            if candidates.empty:
                continue
            best = candidates.sort_values(sort_cols, ascending=[True, True]).iloc[0]
            match = test[(test["setting"] == setting) & (test["candidate_key"] == best["candidate_key"])].copy()
            row = best.to_dict()
            row["selection_mode"] = mode
            row["val_geo"] = float(best["geo"])
            row["val_ncr"] = float(best["ncr"])
            row["test_geo"] = float(match.iloc[0]["geo"]) if not match.empty else np.nan
            row["test_ncr"] = float(match.iloc[0]["ncr"]) if not match.empty else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def _mark_selected_rows(fold_scaling: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    if fold_scaling.empty or selected.empty:
        return fold_scaling
    out = fold_scaling.copy()
    for _, row in selected.iterrows():
        mask = (out["setting"] == row["setting"]) & (out["candidate_key"] == row["candidate_key"])
        mode = str(row["selection_mode"])
        for idx in out.index[mask]:
            current = str(out.at[idx, "selection_mode"])
            if current in {"candidate", "", "nan"}:
                out.at[idx, "selection_mode"] = mode
            elif mode not in current.split("|"):
                out.at[idx, "selection_mode"] = current + "|" + mode
    return out


def _candidate_alpha_for_context(
    context: FoldContext,
    *,
    candidate_row: pd.Series,
    split: str,
    seed: int,
) -> np.ndarray | None:
    df = context.val if split == "val" else context.test
    if df is None or df.empty:
        return None
    strategy = str(candidate_row["strategy"])
    params = json.loads(str(candidate_row["params"])) if str(candidate_row["params"]).startswith("{") else {}
    if strategy == "pcr_baseline":
        return np.ones(len(df), dtype=np.float64)
    if strategy == "single_feature_threshold":
        feature = str(candidate_row["feature"])
        if feature not in df.columns:
            return None
        direction = float(params["direction"])
        threshold = float(params["threshold"])
        lambda_value = float(params["lambda"])
        score = _numeric(df, feature).to_numpy(dtype=np.float64) * direction
        return np.clip(1.0 - lambda_value * (score >= threshold).astype(np.float64), 0.0, 1.0)
    if strategy in {"logistic_regression", "random_forest"}:
        group_name = str(candidate_row["tta_group"])
        active = _active_features(context.train, context.group_features.get(group_name, []))
        if not active:
            return None
        low_error_threshold = _low_error_threshold(context.train, SCALING_Q)
        y_train = _target_labels(context.train, str(candidate_row["target"]), low_error_threshold)
        if len(np.unique(y_train[np.isfinite(y_train)])) < 2:
            return None
        model = _build_classifier(strategy, seed + context.fold)
        x_train = context.train[active].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        x_eval = df[active].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        model.fit(x_train, y_train)
        p = model.predict_proba(x_eval)[:, 1].astype(np.float64)
        lambda_value = float(params["lambda"])
        return np.clip(1.0 - lambda_value * p, 0.0, 1.0)
    return None


def _selected_per_sample(
    contexts: list[FoldContext],
    selected_fold_rows: pd.DataFrame,
    *,
    multiply_side: str,
    seed: int,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    if selected_fold_rows.empty:
        return pd.DataFrame()
    context_by_key = {(ctx.setting, ctx.fold): ctx for ctx in contexts}
    mode_text = selected_fold_rows["selection_mode"].astype(str)
    selected = selected_fold_rows[
        (mode_text.str.contains("geo_primary", regex=False) | mode_text.str.contains("ncr_primary", regex=False))
        & (selected_fold_rows["split"] == "test")
    ].copy()
    for row in selected.itertuples(index=False):
        ctx = context_by_key.get((row.setting, int(row.fold)))
        if ctx is None:
            continue
        row_s = pd.Series(row._asdict())
        alpha = _candidate_alpha_for_context(ctx, candidate_row=row_s, split="test", seed=seed)
        if alpha is None:
            continue
        metrics, e_final = _scaling_metrics(ctx.test, alpha, multiply_side=multiply_side)
        e_base = _numeric(ctx.test, "e_base").to_numpy(dtype=np.float64)
        e_pcr = _numeric(ctx.test, "e_pcr").to_numpy(dtype=np.float64)
        rows.append(
            pd.DataFrame(
                {
                    "setting": ctx.setting,
                    "fold": ctx.fold,
                    "sample_id": ctx.test["sample_id"].astype(str).to_numpy(),
                    "selection_mode": row.selection_mode,
                    "candidate_key": row.candidate_key,
                    "strategy": row.strategy,
                    "tta_group": row.tta_group,
                    "target": row.target,
                    "alpha": alpha,
                    "e_base": e_base,
                    "g_pcr": e_base - e_pcr,
                    "e_final": e_final,
                    "g_final": e_base - e_final,
                    "n_eval_for_candidate": metrics["n_eval"],
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _plot_reliability_curves(
    *,
    ebase_summary: pd.DataFrame,
    gain_summary: pd.DataFrame,
    bin_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    if bin_df.empty:
        return
    for setting in sorted(bin_df["setting"].dropna().unique()):
        ebase_best = ebase_summary[
            (ebase_summary["setting"] == setting)
            & (ebase_summary["split"] == "test")
            & (np.isclose(pd.to_numeric(ebase_summary["low_error_q"], errors="coerce"), SCALING_Q))
        ].copy()
        if not ebase_best.empty:
            row = ebase_best.sort_values("best_auc", ascending=False).iloc[0]
            sub = bin_df[
                (bin_df["setting"] == setting)
                & (bin_df["task"] == "ebase")
                & (bin_df["split"] == "test")
                & (bin_df["tta_group"] == row["tta_group"])
                & (bin_df["feature"] == row["feature"])
                & (np.isclose(pd.to_numeric(bin_df["low_error_q"], errors="coerce"), SCALING_Q))
            ].copy()
            if not sub.empty:
                agg = sub.groupby("bin_id", as_index=False).agg(
                    mean_score=("mean_score", "mean"),
                    mean_ebase=("mean_ebase", "mean"),
                    median_ebase=("median_ebase", "mean"),
                    low_error_rate=("low_error_rate", "mean"),
                    count=("count", "sum"),
                )
                fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
                ax1.plot(agg["mean_score"], agg["mean_ebase"], marker="o", label="mean e_base", color="#4c78a8")
                ax1.plot(agg["mean_score"], agg["median_ebase"], marker="s", label="median e_base", color="#72b7b2")
                ax1.set_xlabel("oriented feature score (higher predicts low e_base)")
                ax1.set_ylabel("e_base (deg)")
                ax2 = ax1.twinx()
                ax2.plot(agg["mean_score"], agg["low_error_rate"], marker="^", label="low-error rate", color="#f58518")
                ax2.set_ylabel("low-error rate")
                ax2.set_ylim(0.0, 1.0)
                ax1.grid(True, alpha=0.25)
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="best")
                ax1.set_title(f"{setting}: {row['tta_group']} / {row['feature']}")
                fig.tight_layout()
                fig.savefig(
                    figures_dir / f"feature_vs_ebase_reliability_curve_{setting}_{row['tta_group']}_{_safe_col(row['feature'])}.png",
                    dpi=220,
                )
                plt.close(fig)

        gain_best = gain_summary[(gain_summary["setting"] == setting) & (gain_summary["split"] == "test")].copy()
        if not gain_best.empty:
            row = gain_best.sort_values("best_auc", ascending=False).iloc[0]
            sub = bin_df[
                (bin_df["setting"] == setting)
                & (bin_df["task"] == "gain")
                & (bin_df["split"] == "test")
                & (bin_df["tta_group"] == row["tta_group"])
                & (bin_df["feature"] == row["feature"])
            ].copy()
            if not sub.empty:
                agg = sub.groupby("bin_id", as_index=False).agg(
                    mean_score=("mean_score", "mean"),
                    mean_gain=("mean_gain", "mean"),
                    median_gain=("median_gain", "mean"),
                    ncr=("ncr", "mean"),
                    positive_correction_rate=("positive_correction_rate", "mean"),
                    count=("count", "sum"),
                )
                fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
                ax1.plot(agg["mean_score"], agg["mean_gain"], marker="o", label="mean gain", color="#4c78a8")
                ax1.plot(agg["mean_score"], agg["median_gain"], marker="s", label="median gain", color="#72b7b2")
                ax1.axhline(0.0, color="0.35", linewidth=0.8)
                ax1.set_xlabel("oriented feature score (higher predicts negative correction)")
                ax1.set_ylabel("gain (deg)")
                ax2 = ax1.twinx()
                ax2.plot(agg["mean_score"], agg["ncr"], marker="^", label="NCR", color="#e45756")
                ax2.plot(
                    agg["mean_score"],
                    agg["positive_correction_rate"],
                    marker="v",
                    label="positive rate",
                    color="#f58518",
                )
                ax2.set_ylabel("rate")
                ax2.set_ylim(0.0, 1.0)
                ax1.grid(True, alpha=0.25)
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="best")
                ax1.set_title(f"{setting}: {row['tta_group']} / {row['feature']}")
                fig.tight_layout()
                fig.savefig(
                    figures_dir / f"feature_vs_gain_reliability_curve_{setting}_{row['tta_group']}_{_safe_col(row['feature'])}.png",
                    dpi=220,
                )
                plt.close(fig)


def _plot_group_auc_bars(ebase_summary: pd.DataFrame, gain_summary: pd.DataFrame, figures_dir: Path) -> None:
    for setting in sorted(set(ebase_summary.get("setting", pd.Series(dtype=str))).union(gain_summary.get("setting", pd.Series(dtype=str)))):
        low = ebase_summary[
            (ebase_summary["setting"] == setting)
            & (ebase_summary["split"] == "test")
            & (np.isclose(pd.to_numeric(ebase_summary["low_error_q"], errors="coerce"), SCALING_Q))
        ].copy()
        neg = gain_summary[(gain_summary["setting"] == setting) & (gain_summary["split"] == "test")].copy()
        rows = []
        for group_name in sorted(set(low["tta_group"].dropna()).union(neg["tta_group"].dropna())):
            low_auc = low[low["tta_group"] == group_name]["best_auc"].max()
            neg_auc = neg[neg["tta_group"] == group_name]["best_auc"].max()
            rows.append({"group": group_name, "low_error_auc": low_auc, "negative_auc": neg_auc})
        if not rows:
            continue
        plot_df = pd.DataFrame(rows).sort_values("group")
        x = np.arange(len(plot_df))
        width = 0.38
        plt.figure(figsize=(max(7.0, len(plot_df) * 1.2), 4.8))
        plt.bar(x - width / 2, plot_df["low_error_auc"], width=width, label="low e_base AUC", color="#4c78a8")
        plt.bar(x + width / 2, plot_df["negative_auc"], width=width, label="negative correction AUC", color="#e45756")
        plt.axhline(0.5, color="0.35", linestyle="--", linewidth=0.8)
        plt.ylim(0.45, 1.0)
        plt.xticks(x, plot_df["group"], rotation=25, ha="right")
        plt.ylabel("best AUC")
        plt.title(f"{setting}: best feature AUC by TTA group")
        plt.grid(True, axis="y", alpha=0.25)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(figures_dir / f"tta_group_auc_bar_{setting}.png", dpi=220)
        plt.close()


def _plot_scaling_outputs(
    *,
    scaling_summary: pd.DataFrame,
    selected_df: pd.DataFrame,
    selected_sample_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    for setting in sorted(scaling_summary["setting"].dropna().unique()) if not scaling_summary.empty else []:
        test = scaling_summary[(scaling_summary["setting"] == setting) & (scaling_summary["split"] == "test")].copy()
        if test.empty:
            continue
        pcr = test[test["strategy"] == "pcr_baseline"].head(1)
        selected = selected_df[
            (selected_df["setting"] == setting)
            & (selected_df["selection_mode"].astype(str).str.contains("geo_primary", regex=False))
        ]
        bars = []
        if not pcr.empty:
            bars.append({"name": "PCR", "geo": float(pcr.iloc[0]["geo"]), "ncr": float(pcr.iloc[0]["ncr"])})
        if not selected.empty:
            key = selected.iloc[0]["candidate_key"]
            match = test[test["candidate_key"] == key].head(1)
            if not match.empty:
                bars.append({"name": "TTA reliability", "geo": float(match.iloc[0]["geo"]), "ncr": float(match.iloc[0]["ncr"])})
        if bars:
            plot_df = pd.DataFrame(bars)
            x = np.arange(len(plot_df))
            fig, ax1 = plt.subplots(figsize=(6.4, 4.5))
            ax1.bar(x - 0.18, plot_df["geo"], width=0.36, color="#4c78a8", label="Geo")
            ax1.set_ylabel("Geo (deg)")
            ax2 = ax1.twinx()
            ax2.bar(x + 0.18, plot_df["ncr"], width=0.36, color="#e45756", label="NCR")
            ax2.set_ylabel("NCR")
            ax2.set_ylim(0.0, max(0.8, float(plot_df["ncr"].max()) * 1.2))
            ax1.set_xticks(x)
            ax1.set_xticklabels(plot_df["name"], rotation=10, ha="center")
            ax1.set_title(f"{setting}: final Geo/NCR comparison")
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="best")
            ax1.grid(True, axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(figures_dir / f"final_geo_ncr_comparison_{setting}.png", dpi=220)
            plt.close(fig)

        samples = selected_sample_df[
            (selected_sample_df["setting"] == setting)
            & (selected_sample_df["selection_mode"].astype(str).str.contains("geo_primary", regex=False))
        ].copy()
        if samples.empty:
            continue
        for x_col, out_name, xlabel in (
            ("g_pcr", "alpha_vs_true_gain_scatter", "true PCR gain (deg)"),
            ("e_base", "alpha_vs_ebase_scatter", "baseline error e_base (deg)"),
        ):
            x = pd.to_numeric(samples[x_col], errors="coerce").to_numpy(dtype=np.float64)
            y = pd.to_numeric(samples["alpha"], errors="coerce").to_numpy(dtype=np.float64)
            valid = np.isfinite(x) & np.isfinite(y)
            if not valid.any():
                continue
            plt.figure(figsize=(6.8, 4.6))
            plt.scatter(x[valid], y[valid], s=9, alpha=0.32, edgecolors="none", color="#4c78a8")
            if x_col == "g_pcr":
                plt.axvline(0.0, color="0.35", linestyle="--", linewidth=0.8)
            plt.ylim(-0.02, 1.02)
            plt.xlabel(xlabel)
            plt.ylabel("alpha")
            plt.title(f"{setting}: selected TTA reliability scaling")
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(figures_dir / f"{out_name}_{setting}.png", dpi=220)
            plt.close()


def _best_group_table(
    ebase_summary: pd.DataFrame,
    gain_summary: pd.DataFrame,
    scaling_summary: pd.DataFrame,
    availability: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []
    settings = sorted(set(availability["setting"].dropna().unique()))
    for setting in settings:
        low = ebase_summary[
            (ebase_summary["setting"] == setting)
            & (ebase_summary["split"] == "test")
            & (np.isclose(pd.to_numeric(ebase_summary["low_error_q"], errors="coerce"), SCALING_Q))
        ].copy()
        neg = gain_summary[(gain_summary["setting"] == setting) & (gain_summary["split"] == "test")].copy()
        scale = scaling_summary[
            (scaling_summary["setting"] == setting)
            & (scaling_summary["split"] == "test")
            & (scaling_summary["selection_mode"].astype(str).str.contains("geo_primary", regex=False))
        ].copy()
        low_best = low.sort_values("best_auc", ascending=False).iloc[0] if not low.empty else None
        neg_best = neg.sort_values("best_auc", ascending=False).iloc[0] if not neg.empty else None
        scale_best = scale.sort_values(["geo", "ncr"], ascending=[True, True]).iloc[0] if not scale.empty else None
        rows.append(
            {
                "setting": setting,
                "best_low_error_group": "" if low_best is None else low_best["tta_group"],
                "best_low_error_feature": "" if low_best is None else low_best["feature"],
                "best_low_error_auc": np.nan if low_best is None else float(low_best["best_auc"]),
                "best_negative_group": "" if neg_best is None else neg_best["tta_group"],
                "best_negative_feature": "" if neg_best is None else neg_best["feature"],
                "best_negative_auc": np.nan if neg_best is None else float(neg_best["best_auc"]),
                "selected_scaling_group": "" if scale_best is None else scale_best["tta_group"],
                "selected_scaling_strategy": "" if scale_best is None else scale_best["strategy"],
                "selected_scaling_target": "" if scale_best is None else scale_best["target"],
                "pcr_geo": np.nan if scale_best is None else float(scale_best["geo_pcr"]),
                "pcr_ncr": np.nan if scale_best is None else float(scale_best["ncr_pcr"]),
                "scaling_geo": np.nan if scale_best is None else float(scale_best["geo"]),
                "scaling_ncr": np.nan if scale_best is None else float(scale_best["ncr"]),
                "delta_geo": np.nan if scale_best is None else float(scale_best["delta_geo"]),
                "delta_ncr": np.nan if scale_best is None else float(scale_best["delta_ncr"]),
            }
        )
    return pd.DataFrame(rows)


def _write_readme(
    *,
    out_dir: Path,
    availability: pd.DataFrame,
    ebase_summary: pd.DataFrame,
    gain_summary: pd.DataFrame,
    scaling_summary: pd.DataFrame,
    best_table: pd.DataFrame,
) -> None:
    lines = [
        "# hpe_aware_tta_reliability_v1",
        "",
        "This experiment tests whether test-time TTA response is a sample-level HPE reliability signal.",
        "It does not use TTA ensembling; TTA predictions are only converted into drift/consistency features.",
        "",
        "## Availability",
        "",
        "| setting | group | status | usable sources | missing sources |",
        "|---|---|---|---|---|",
    ]
    for _, row in availability.sort_values(["setting", "tta_group"]).iterrows():
        lines.append(
            f"| {row['setting']} | {row['tta_group']} | {row['status']} | "
            f"{row['usable_sources']} | {row['missing_sources']} |"
        )
    lines.extend(["", "Rotation TTA is reported only as raw if source-wise rotation views exist. In this run no compensated rotation source is mixed into other groups.", ""])

    lines.extend(
        [
            "## Best Signals",
            "",
            "| setting | best low-e_base signal | AUC | best negative-correction signal | AUC | selected scaling | PCR Geo/NCR | final Geo/NCR | delta Geo/NCR |",
            "|---|---|---:|---|---:|---|---|---|---|",
        ]
    )
    for _, row in best_table.sort_values("setting").iterrows():
        low = f"{row['best_low_error_group']} / {row['best_low_error_feature']}"
        neg = f"{row['best_negative_group']} / {row['best_negative_feature']}"
        scaling = f"{row['selected_scaling_strategy']} {row['selected_scaling_group']} ({row['selected_scaling_target']})"
        lines.append(
            f"| {row['setting']} | {low} | {row['best_low_error_auc']:.4f} | {neg} | "
            f"{row['best_negative_auc']:.4f} | {scaling} | {row['pcr_geo']:.4f}/{row['pcr_ncr']:.4f} | "
            f"{row['scaling_geo']:.4f}/{row['scaling_ncr']:.4f} | {row['delta_geo']:+.4f}/{row['delta_ncr']:+.4f} |"
        )

    lines.extend(["", "## Interpretation", ""])
    if not best_table.empty:
        geo_improve = best_table["delta_geo"] < 0.0
        ncr_improve = best_table["delta_ncr"] < 0.0
        lines.append(
            f"- Selected TTA reliability scaling reduces NCR in {int(ncr_improve.sum())}/{len(best_table)} settings "
            f"and improves Geo in {int(geo_improve.sum())}/{len(best_table)} settings."
        )
        for _, row in best_table.sort_values("setting").iterrows():
            if np.isfinite(row["delta_geo"]) and np.isfinite(row["delta_ncr"]):
                if row["delta_ncr"] < 0 and row["delta_geo"] > 0:
                    verdict = "conservative NCR suppression with Geo cost"
                elif row["delta_ncr"] < 0 and row["delta_geo"] <= 0:
                    verdict = "useful reliability scaling"
                elif row["delta_geo"] <= 0:
                    verdict = "Geo-oriented improvement without NCR reduction"
                else:
                    verdict = "not recommended as a final scaling rule"
                lines.append(
                    f"- {row['setting']}: {verdict} (delta Geo {row['delta_geo']:+.4f}, delta NCR {row['delta_ncr']:+.4f})."
                )

    for group in ("appearance", "crop_scale", "box_shift", "rotation_raw", "mixed_available_crop_appearance"):
        sub = gain_summary[(gain_summary["split"] == "test") & (gain_summary["tta_group"] == group)]
        if sub.empty:
            lines.append(f"- {group}: unavailable or no valid diagnostic rows.")
            continue
        auc = sub.groupby("setting")["best_auc"].max()
        lines.append(f"- {group}: mean best negative-correction AUC={auc.mean():.4f} across {len(auc)} setting(s).")

    lines.extend(
        [
            "",
            "## Leakage Control",
            "",
            "- TTA response features use only predictions available at test time: original/TTA rotations and PCR-Cali delta.",
            "- e_base, gain, and negative-correction labels are used only as train/validation targets or final evaluation labels.",
            "- Scaling candidates are selected on validation folds; test labels are not used for model/threshold selection.",
            "- Box-shift and compensated rotation are not fabricated when source-wise predictions are missing.",
            "",
        ]
    )
    out_dir.joinpath("README.md").write_text("\n".join(lines), encoding="utf-8")


def _process_fold(
    *,
    config,
    fold: int,
    train_path: Path,
    val_path: Path | None,
    test_path: Path,
    tta_df: pd.DataFrame | None,
    groups: dict[str, list[str]],
    args: argparse.Namespace,
) -> tuple[FoldContext, list[dict], list[dict], list[dict]]:
    raw_train_header = pd.read_csv(train_path, nrows=0)
    pcr_method = base._choose_pcr_method(raw_train_header, args.method_prefix)
    train_base = _load_split(
        train_path,
        split_name="train",
        fold=fold,
        pcr_method=pcr_method,
        multiply_side=args.multiply_side,
        max_query_samples=0,
    )
    val_base = (
        _load_split(
            val_path,
            split_name="val",
            fold=fold,
            pcr_method=pcr_method,
            multiply_side=args.multiply_side,
            max_query_samples=args.max_query_samples,
        )
        if val_path is not None
        else None
    )
    test_base = _load_split(
        test_path,
        split_name="test",
        fold=fold,
        pcr_method=pcr_method,
        multiply_side=args.multiply_side,
        max_query_samples=args.max_query_samples,
    )

    train, group_features_train = _attach_tta_features(train_base, tta_df=tta_df, groups=groups)
    if val_base is not None:
        val, group_features_val = _attach_tta_features(val_base, tta_df=tta_df, groups=groups)
    else:
        val, group_features_val = None, {}
    test, group_features_test = _attach_tta_features(test_base, tta_df=tta_df, groups=groups)

    group_features = {
        group_name: sorted(
            set(group_features_train.get(group_name, []))
            & (set(group_features_val.get(group_name, [])) if val is not None else set(group_features_train.get(group_name, [])))
            & set(group_features_test.get(group_name, []))
        )
        for group_name in groups
    }
    context = FoldContext(
        setting=config.name,
        display_name=config.display_name,
        fold=fold,
        pcr_method=pcr_method,
        groups=groups,
        group_features=group_features,
        train=train,
        val=val,
        test=test,
    )

    ebase_rows: list[dict] = []
    gain_rows: list[dict] = []
    bin_rows: list[dict] = []
    query_specs: list[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]] = []
    if val is not None and len(val) > 0:
        train_val = pd.concat([train, val], ignore_index=True)
        query_specs.append(("val", val, train, train, "train"))
        query_specs.append(("test", test, val, train_val, "val"))
    else:
        query_specs.append(("test", test, train, train, "train"))

    for split, eval_df, tune_df, threshold_ref_df, threshold_source in query_specs:
        for group_name, features in group_features.items():
            active = _active_features(eval_df, features)
            if not active:
                continue
            for feature in active:
                for q in LOW_ERROR_QS:
                    threshold = _low_error_threshold(threshold_ref_df, q)
                    row = _diagnose_ebase_feature(
                        setting=config.name,
                        fold=fold,
                        split=split,
                        group_name=group_name,
                        feature=feature,
                        eval_df=eval_df,
                        tune_df=tune_df,
                        low_error_threshold=threshold,
                        q=q,
                        threshold_source=threshold_source,
                    )
                    ebase_rows.append(row)
                    if q == SCALING_Q:
                        score = _numeric(eval_df, feature).to_numpy(dtype=np.float64)
                        bin_rows.extend(
                            _bin_stats(
                                setting=config.name,
                                fold=fold,
                                split=split,
                                task="ebase",
                                group_name=group_name,
                                feature=feature,
                                df=eval_df,
                                score=score,
                                direction=float(row["best_direction"]),
                                low_error_threshold=threshold,
                                q=q,
                                num_bins=args.num_bins,
                            )
                        )
                row = _diagnose_gain_feature(
                    setting=config.name,
                    fold=fold,
                    split=split,
                    group_name=group_name,
                    feature=feature,
                    eval_df=eval_df,
                    tune_df=tune_df,
                    threshold_source=threshold_source,
                )
                gain_rows.append(row)
                score = _numeric(eval_df, feature).to_numpy(dtype=np.float64)
                bin_rows.extend(
                    _bin_stats(
                        setting=config.name,
                        fold=fold,
                        split=split,
                        task="gain",
                        group_name=group_name,
                        feature=feature,
                        df=eval_df,
                        score=score,
                        direction=float(row["best_direction"]),
                        low_error_threshold=np.nan,
                        q=None,
                        num_bins=args.num_bins,
                    )
                )

    return context, ebase_rows, gain_rows, bin_rows


def main() -> None:
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn is required for hpe_aware_tta_reliability_v1.")
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    tables_dir = ensure_dir(out_dir / "tables")
    figures_dir = ensure_dir(out_dir / "figures")
    tta_pred_root = Path(args.tta_pred_root).expanduser().resolve()
    selected_settings = set(args.settings)

    availability_rows: list[dict] = []
    ebase_rows: list[dict] = []
    gain_rows: list[dict] = []
    bin_rows: list[dict] = []
    scaling_rows: list[dict] = []
    contexts: list[FoldContext] = []

    for config in [cfg for cfg in SETTING_CONFIGS if cfg.name in selected_settings]:
        tta_df, available_sources, tta_status = _load_tta_predictions(config.name, tta_pred_root)
        group_rows, groups = _group_availability_rows(
            setting=config.name,
            tta_status=tta_status,
            strict_sources=available_sources,
        )
        availability_rows.extend(group_rows)
        folds = list(base._fold_paths(config))
        if not folds:
            print(f"Skipping {config.name}: no fold paths found.")
            continue
        for fold, train_path, val_path, test_path in folds:
            print(f"Processing {config.display_name} fold {fold} ({tta_status})")
            context, fold_ebase, fold_gain, fold_bins = _process_fold(
                config=config,
                fold=fold,
                train_path=train_path,
                val_path=val_path,
                test_path=test_path,
                tta_df=tta_df,
                groups=groups,
                args=args,
            )
            contexts.append(context)
            ebase_rows.extend(fold_ebase)
            gain_rows.extend(fold_gain)
            bin_rows.extend(fold_bins)

            fold_ebase_df = pd.DataFrame(fold_ebase).reindex(columns=EBASE_SUMMARY_COLUMNS)
            fold_gain_df = pd.DataFrame(fold_gain).reindex(columns=GAIN_SUMMARY_COLUMNS)
            top_features = _top_single_features(
                setting=config.name,
                fold=fold,
                group_features=context.group_features,
                ebase_rows=fold_ebase_df,
                gain_rows=fold_gain_df,
                top_n=args.top_features_per_group,
            )
            scaling_rows.extend(_pcr_baseline_scaling_rows(context, multiply_side=args.multiply_side))
            scaling_rows.extend(
                _evaluate_single_feature_scaling(
                    context=context,
                    feature_rows=top_features,
                    multiply_side=args.multiply_side,
                )
            )
            scaling_rows.extend(
                _evaluate_model_scaling(
                    context=context,
                    multiply_side=args.multiply_side,
                    seed=args.seed,
                )
            )

    availability_df = pd.DataFrame(availability_rows)
    ebase_fold_df = pd.DataFrame(ebase_rows).reindex(columns=EBASE_SUMMARY_COLUMNS)
    gain_fold_df = pd.DataFrame(gain_rows).reindex(columns=GAIN_SUMMARY_COLUMNS)
    bin_df = pd.DataFrame(bin_rows).reindex(columns=BIN_COLUMNS)
    scaling_fold_df = pd.DataFrame(scaling_rows).reindex(columns=SCALING_COLUMNS)

    ebase_summary_df, gain_summary_df = _aggregate_diagnostics(ebase_fold_df, gain_fold_df)
    scaling_summary_df = _aggregate_scaling(scaling_fold_df)
    selected_df = _select_scaling_candidates(scaling_summary_df)
    scaling_fold_df = _mark_selected_rows(scaling_fold_df, selected_df)
    scaling_summary_df = _aggregate_scaling(scaling_fold_df)
    mode_text = scaling_fold_df["selection_mode"].astype(str)
    selected_fold_rows = scaling_fold_df[
        mode_text.str.contains("geo_primary", regex=False) | mode_text.str.contains("ncr_primary", regex=False)
    ].copy()
    selected_sample_df = _selected_per_sample(
        contexts,
        selected_fold_rows,
        multiply_side=args.multiply_side,
        seed=args.seed,
    )
    best_table_df = _best_group_table(ebase_summary_df, gain_summary_df, scaling_summary_df, availability_df)

    availability_df.to_csv(tables_dir / "tta_group_availability.csv", index=False)
    ebase_summary_df.to_csv(tables_dir / "tta_feature_vs_ebase_summary.csv", index=False)
    gain_summary_df.to_csv(tables_dir / "tta_feature_vs_gain_summary.csv", index=False)
    best_table_df.to_csv(tables_dir / "best_tta_group_by_setting.csv", index=False)
    scaling_summary_df.to_csv(tables_dir / "tta_reliability_scaling_results.csv", index=False)
    ebase_fold_df.to_csv(tables_dir / "tta_feature_vs_ebase_summary_by_fold.csv", index=False)
    gain_fold_df.to_csv(tables_dir / "tta_feature_vs_gain_summary_by_fold.csv", index=False)
    scaling_fold_df.to_csv(tables_dir / "tta_reliability_scaling_results_by_fold.csv", index=False)
    bin_df.to_csv(tables_dir / "tta_reliability_bin_stats.csv", index=False)
    selected_df.to_csv(tables_dir / "selected_scaling_candidates.csv", index=False)
    selected_sample_df.to_csv(tables_dir / "selected_scaling_per_sample.csv", index=False)

    if not args.skip_plots:
        _plot_reliability_curves(
            ebase_summary=ebase_summary_df,
            gain_summary=gain_summary_df,
            bin_df=bin_df,
            figures_dir=figures_dir,
        )
        _plot_group_auc_bars(ebase_summary_df, gain_summary_df, figures_dir)
        _plot_scaling_outputs(
            scaling_summary=scaling_summary_df,
            selected_df=selected_df,
            selected_sample_df=selected_sample_df,
            figures_dir=figures_dir,
        )

    _write_readme(
        out_dir=out_dir,
        availability=availability_df,
        ebase_summary=ebase_summary_df,
        gain_summary=gain_summary_df,
        scaling_summary=scaling_summary_df,
        best_table=best_table_df,
    )

    print("hpe_aware_tta_reliability_v1 complete.")
    if not best_table_df.empty:
        for row in best_table_df.sort_values("setting").itertuples(index=False):
            print(
                f"{row.setting}: low-e_base AUC={row.best_low_error_auc:.4f}, "
                f"negative AUC={row.best_negative_auc:.4f}, "
                f"Geo {row.pcr_geo:.4f}->{row.scaling_geo:.4f}, "
                f"NCR {row.pcr_ncr:.4f}->{row.scaling_ncr:.4f}"
            )


if __name__ == "__main__":
    main()
