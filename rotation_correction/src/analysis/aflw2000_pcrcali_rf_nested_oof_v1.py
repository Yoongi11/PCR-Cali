from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_REPO_ROOT))

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold

from rotation_correction.src.analysis import hpe_aware_tta_reliability_v1 as hpe_tta
from rotation_correction.src.analysis import negative_correction_risk_alpha_policy_v1 as alpha_policy
from rotation_correction.src.analysis import negative_correction_risk_classifier_v1 as risk_cls
from rotation_correction.src.analysis import neighbor_feature_space_calibratability_v1 as base
from rotation_correction.src.analysis.experiment_settings import DEFAULT_METHOD_PREFIX, DEFAULT_MULTIPLY_SIDE, REPO_ROOT
from rotation_correction.src.data_utils import ensure_dir
from rotation_correction.src.so3 import apply_rotation_residual, geodesic_distance_deg

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    SKLEARN_AVAILABLE = False


EXPERIMENT_NAME = "aflw2000_pcrcali_rf_nested_oof_v1"
DEFAULT_OUT_DIR = REPO_ROOT / "rotation_correction" / "runs" / "analysis" / EXPERIMENT_NAME
DEFAULT_TTA_PRED_ROOT = hpe_tta.DEFAULT_TTA_PRED_ROOT
DEFAULT_ALPHA_GRID = alpha_policy.DEFAULT_ALPHA_GRID
COMPACT_GROUP_SUFFIXES = ("tta_std_deg", "tta_range_deg", "drift_max_norm_deg")
EXCLUDED_TTA_GROUPS = {"rotation_raw", "mixed_crop_scale_box_shift_rotation"}


@dataclass(frozen=True)
class SettingConfig:
    name: str
    backbone: str
    fold_ids: tuple[int, ...]
    outer_ckpt_template: str
    split_csv_template: str | None = None
    split_csvs: dict[str, str] | None = None


@dataclass(frozen=True)
class FeatureSet:
    name: str
    tta_group: str
    feature_mode: str
    columns: tuple[str, ...]


SETTING_CONFIGS: dict[str, SettingConfig] = {
    "aflw2000_6drepnet": SettingConfig(
        name="aflw2000_6drepnet",
        backbone="6drepnet",
        fold_ids=(1, 2, 3, 4, 5),
        outer_ckpt_template="rotation_correction/runs/checkpoints/aflw2000_6drepnet_pcrcali_fold{fold}_v1/best.pt",
        split_csv_template="rotation_correction/runs/artifacts/aflw2000/6drepnet_yaw5fold_csvs_aligned/fold_{fold}/{split}.csv",
    ),
    "aflw2000_tokenhpe": SettingConfig(
        name="aflw2000_tokenhpe",
        backbone="tokenhpe",
        fold_ids=(1, 2, 3, 4, 5),
        outer_ckpt_template="rotation_correction/runs/checkpoints/aflw2000_tokenhpe_pcrcali_fold{fold}_v1/best.pt",
        split_csv_template="rotation_correction/runs/artifacts/aflw2000/tokenhpe_yaw5fold_csvs/fold_{fold}/{split}.csv",
    ),
    "biwi_tokenhpe": SettingConfig(
        name="biwi_tokenhpe",
        backbone="tokenhpe",
        fold_ids=(1,),
        outer_ckpt_template="rotation_correction/runs/checkpoints/main_pose_only_pcr_cali_v1/best.pt",
        split_csvs={
            "train": "rotation_correction/runs/artifacts/tokenhpe/main_train.csv",
            "val": "rotation_correction/runs/artifacts/tokenhpe/main_val.csv",
            "test": "rotation_correction/runs/artifacts/tokenhpe/main_test.csv",
        },
    ),
    "biwi_6drepnet": SettingConfig(
        name="biwi_6drepnet",
        backbone="6drepnet",
        fold_ids=(1,),
        outer_ckpt_template="rotation_correction/runs/checkpoints/external_6drepnet300wlp_biwi_pose_only_pcr_cali_v1/best.pt",
        split_csvs={
            "train": "rotation_correction/runs/external/6drepnet300wlp_biwi_subject_disjoint_train/per_sample.csv",
            "val": "rotation_correction/runs/external/6drepnet300wlp_biwi_subject_disjoint_val/per_sample.csv",
            "test": "rotation_correction/runs/external/6drepnet300wlp_biwi_subject_disjoint_test/per_sample.csv",
        },
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build nested OOF PCR-Cali oracle-alpha labels for AFLW2000 outer-train splits, "
            "then train one RF reliability branch per outer fold."
        )
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--tta-pred-root", default=str(DEFAULT_TTA_PRED_ROOT))
    parser.add_argument(
        "--settings",
        nargs="*",
        default=["aflw2000_6drepnet", "aflw2000_tokenhpe"],
        choices=list(SETTING_CONFIGS.keys()),
    )
    parser.add_argument("--method-prefix", default=DEFAULT_METHOD_PREFIX)
    parser.add_argument("--multiply-side", default=DEFAULT_MULTIPLY_SIDE, choices=("left", "right"))
    parser.add_argument("--alpha-grid", default=",".join(f"{v:g}" for v in DEFAULT_ALPHA_GRID))
    parser.add_argument("--alpha-clip-min", type=float, default=0.0)
    parser.add_argument("--alpha-clip-max", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-exe", default=sys.executable)
    parser.add_argument("--outer-checkpoint-root", default="", help="Current repeat feature-ablation checkpoint directory; never fall back to legacy when supplied.")
    parser.add_argument("--pcr-seed", type=int, default=20260812, help="Explicit inner PCR initialization seed; RF and split seed remain --seed.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--folds", nargs="*", type=int, default=None, help="Optional outer folds to run.")
    parser.add_argument("--inner-epochs", type=int, default=0, help="0 means reuse the outer PCR config epoch count.")
    parser.add_argument("--inner-val-frac", type=float, default=0.20)
    parser.add_argument("--include-rotation-raw", action="store_true")
    parser.add_argument("--max-inner-rows", type=int, default=0, help="Optional cap after OOF creation for RF smoke tests only.")
    parser.add_argument("--skip-train", action="store_true", help="Reuse existing inner checkpoints.")
    parser.add_argument("--skip-eval", action="store_true", help="Reuse existing inner/outer eval per_sample.csv files.")
    return parser.parse_args()


def _parse_alpha_grid(text: str) -> np.ndarray:
    values = [float(part.strip()) for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError("alpha grid cannot be empty")
    return np.asarray(sorted(set(values)), dtype=np.float64)


def _json_params(params: dict) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def _safe_name(text: str) -> str:
    return (
        str(text)
        .replace("\\", "_")
        .replace("/", "_")
        .replace(" ", "_")
        .replace(".", "p")
        .replace("+", "p")
        .replace("-", "m")
        .replace("%", "pct")
        .replace(":", "_")
    )


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _fold_paths(config: SettingConfig) -> list[tuple[int, Path, Path, Path]]:
    out: list[tuple[int, Path, Path, Path]] = []
    if config.split_csvs is not None:
        train = REPO_ROOT / config.split_csvs["train"]
        val = REPO_ROOT / config.split_csvs["val"]
        test = REPO_ROOT / config.split_csvs["test"]
        if train.exists() and val.exists() and test.exists():
            out.extend((fold, train, val, test) for fold in config.fold_ids)
        return out
    if config.split_csv_template is None:
        return out
    for fold in config.fold_ids:
        train = REPO_ROOT / config.split_csv_template.format(fold=fold, split="train")
        val = REPO_ROOT / config.split_csv_template.format(fold=fold, split="val")
        test = REPO_ROOT / config.split_csv_template.format(fold=fold, split="test")
        if train.exists() and val.exists() and test.exists():
            out.append((fold, train, val, test))
    return out


def _load_raw_split(path: Path, *, split_name: str, fold: int) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["sample_id"] = base._sample_ids(df, fold).astype(str)
    df["sample_key"] = base._sample_keys(df).astype(str)
    df["split"] = split_name
    if "baseline_geodesic_deg" not in df.columns and "geo_err_deg" in df.columns:
        df["baseline_geodesic_deg"] = pd.to_numeric(df["geo_err_deg"], errors="coerce")
    for axis in ("pitch", "yaw", "roll"):
        if f"pred_{axis}" not in df.columns and f"{axis}_pred" in df.columns:
            df[f"pred_{axis}"] = pd.to_numeric(df[f"{axis}_pred"], errors="coerce")
    return df


def _load_outer_pcr_config(outer_ckpt: Path) -> dict:
    config_path = outer_ckpt.parent / "config.json"
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "mode": "pose_only_pcr_cali",
        "architecture": "pose_conditioned_residual_field",
        "epochs": 40,
        "batch_size": 256,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "dropout": 0.1,
        "hidden_dims": [64, 64],
        "pose_hidden_dims": [32, 32],
        "gate_hidden_dims": [32],
        "identity_proj_dim": 32,
        "max_delta_deg": 12.0,
        "loss_mode": "geodesic",
        "lambda_delta": 1.0,
        "multiply_side": DEFAULT_MULTIPLY_SIDE,
    }


def _as_csv_list(value, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


def _train_inner_pcr_cmd(
    *,
    args: argparse.Namespace,
    outer_config: dict,
    train_csv: Path,
    val_csv: Path,
    out_dir: Path,
) -> list[str]:
    epochs = int(args.inner_epochs) if int(args.inner_epochs) > 0 else int(outer_config.get("epochs", 40))
    cmd = [
        args.python_exe,
        "-m",
        "rotation_correction.src.train_rotation_residual",
        "--mode",
        str(outer_config.get("mode", "pose_only_pcr_cali")),
        "--architecture",
        str(outer_config.get("architecture", "pose_conditioned_residual_field")),
        "--train-csv",
        str(train_csv),
        "--val-csv",
        str(val_csv),
        "--out-dir",
        str(out_dir),
        "--device",
        str(args.device),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(int(outer_config.get("batch_size", 256))),
        "--lr",
        str(float(outer_config.get("lr", 0.001))),
        "--weight-decay",
        str(float(outer_config.get("weight_decay", 0.0001))),
        "--dropout",
        str(float(outer_config.get("dropout", 0.1))),
        "--hidden-dims",
        _as_csv_list(outer_config.get("hidden_dims"), "64,64"),
        "--pose-hidden-dims",
        _as_csv_list(outer_config.get("pose_hidden_dims"), "32,32"),
        "--gate-hidden-dims",
        _as_csv_list(outer_config.get("gate_hidden_dims"), "32"),
        "--identity-proj-dim",
        str(int(outer_config.get("identity_proj_dim", 32))),
        "--max-delta-deg",
        str(float(outer_config.get("max_delta_deg", 12.0))),
        "--multiply-side",
        str(args.multiply_side),
        "--loss-mode",
        str(outer_config.get("loss_mode", "geodesic")),
        "--lambda-delta",
        str(float(outer_config.get("lambda_delta", 1.0))),
    ]
    cmd.extend(["--seed", str(args.pcr_seed), "--pose-feature-variant", str(outer_config.get("pose_feature_variant", "full")), "--lambda-tail", str(float(outer_config.get("lambda_tail", 0.0))), "--tail-definition", str(outer_config.get("tail_definition", "pitch30")), "--tail-gate-bce-weight", str(float(outer_config.get("tail_gate_bce_weight", 0.0))), "--harm-penalty-weight", str(float(outer_config.get("harm_penalty_weight", 0.0)))])
    base_ckpt = str(outer_config.get("base_ckpt", "") or "")
    if base_ckpt:
        cmd.extend(["--base-ckpt", base_ckpt])
    if bool(outer_config.get("pitch_balanced_loss", False)):
        cmd.append("--pitch-balanced-loss")
        for key, flag in (
            ("pitch_bin_edges", "--pitch-bin-edges"),
            ("pitch_balance_gamma", "--pitch-balance-gamma"),
            ("pitch_balance_alpha", "--pitch-balance-alpha"),
            ("pitch_balance_wmin", "--pitch-balance-wmin"),
            ("pitch_balance_wmax", "--pitch-balance-wmax"),
            ("pitch_balance_aux_threshold_deg", "--pitch-balance-aux-threshold-deg"),
            ("pitch_balance_aux_yaw_lambda", "--pitch-balance-aux-yaw-lambda"),
            ("pitch_balance_aux_roll_lambda", "--pitch-balance-aux-roll-lambda"),
            ("pitch_balance_aux_max", "--pitch-balance-aux-max"),
        ):
            if key in outer_config:
                cmd.extend([flag, str(outer_config[key])])
    return cmd


def _eval_pcr_cmd(
    *,
    args: argparse.Namespace,
    features_csv: Path,
    ckpt: Path,
    out_dir: Path,
) -> list[str]:
    return [
        args.python_exe,
        "-m",
        "rotation_correction.src.evaluate_rotation_residual",
        "--features-csv",
        str(features_csv),
        "--pose-only-pcr-cali-ckpt",
        str(ckpt),
        "--out-dir",
        str(out_dir),
        "--device",
        str(args.device),
    ]


def _yaw_strata(df: pd.DataFrame) -> pd.Series:
    if "yaw_gt" in df.columns:
        yaw = pd.to_numeric(df["yaw_gt"], errors="coerce").abs().fillna(0.0)
    elif "yaw_pred" in df.columns:
        yaw = pd.to_numeric(df["yaw_pred"], errors="coerce").abs().fillna(0.0)
    else:
        yaw = pd.Series(np.zeros(len(df)), index=df.index)
    return pd.cut(
        yaw,
        bins=[0, 15, 30, 45, 60, 90, np.inf],
        right=False,
        include_lowest=True,
        labels=["00_15", "15_30", "30_45", "45_60", "60_90", "90p"],
    ).astype(str)


def _inner_train_val_split(inner_dev: pd.DataFrame, *, seed: int, val_frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(inner_dev) < 5:
        raise RuntimeError("inner development set is too small")
    n_splits = max(2, int(round(1.0 / max(min(val_frac, 0.49), 0.05))))
    n_splits = min(n_splits, len(inner_dev))
    strata = _yaw_strata(inner_dev)
    counts = strata.value_counts()
    if counts.min() >= n_splits:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, val_idx = next(splitter.split(np.arange(len(inner_dev)), strata))
        return inner_dev.iloc[train_idx].copy(), inner_dev.iloc[val_idx].copy()
    shuffled = inner_dev.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_count = max(1, int(round(len(shuffled) * val_frac)))
    val = shuffled.head(val_count).copy()
    train = shuffled.iloc[val_count:].copy()
    if train.empty:
        train = shuffled.iloc[:-1].copy()
        val = shuffled.tail(1).copy()
    return train, val


def _append_pcr_columns(df: pd.DataFrame, *, pcr_method: str, multiply_side: str, split_name: str, fold: int) -> pd.DataFrame:
    out = base._append_required_columns(df, pcr_method=pcr_method, multiply_side=multiply_side, buffer_deg=0.1)
    if "sample_id" not in out.columns:
        out["sample_id"] = base._sample_ids(out, fold).astype(str)
    else:
        out["sample_id"] = out["sample_id"].astype(str)
    out["sample_key"] = base._sample_keys(out).astype(str)
    out["split"] = split_name
    out["delta_pcr_norm_deg"] = np.rad2deg(base._numeric(out, "delta_pcr_norm").to_numpy(dtype=np.float64))
    out["y_negative"] = (base._numeric(out, "g").to_numpy(dtype=np.float64) < 0.0).astype(np.int32)
    return out


def _oracle_alpha_and_geo(df: pd.DataFrame, *, alpha_grid: np.ndarray, multiply_side: str) -> tuple[np.ndarray, np.ndarray]:
    alpha_matrix = np.repeat(np.asarray(alpha_grid, dtype=np.float64)[:, None], len(df), axis=1)
    e_matrix = alpha_policy._apply_alpha_matrix(df, alpha_matrix, multiply_side=multiply_side)
    best_idx = np.nanargmin(e_matrix, axis=0)
    return np.asarray(alpha_grid, dtype=np.float64)[best_idx], e_matrix[best_idx, np.arange(len(df))]


def _compact_tta_columns(group_name: str, columns: Iterable[str]) -> list[str]:
    stability = {f"{group_name}_{suffix}" for suffix in COMPACT_GROUP_SUFFIXES}
    out: list[str] = []
    for col in columns:
        if col in stability:
            out.append(col)
        elif col.startswith(f"{group_name}__") and (
            col.endswith("_source_cos_drift_pcr") or col.endswith("_source_projection_on_pcr_deg")
        ):
            out.append(col)
    return out


def _common_columns(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    return [col for col in columns if col in train.columns and col in val.columns and col in test.columns]


def _build_feature_sets(
    *,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    group_features: dict[str, list[str]],
) -> tuple[list[FeatureSet], list[dict]]:
    base_cols = _common_columns(train, val, test, risk_cls.POSE_PCR_FEATURES)
    base_active = risk_cls._active_columns(train, base_cols)
    feature_sets: list[FeatureSet] = []
    manifest: list[dict] = []
    if base_active:
        feature_sets.append(FeatureSet("pose_pcr_base_only", "", "base_only", tuple(base_active)))
        manifest.append(
            {
                "feature_set": "pose_pcr_base_only",
                "tta_group": "",
                "feature_mode": "base_only",
                "feature_count": int(len(base_active)),
                "tta_feature_count": 0,
                "features": "|".join(base_active),
            }
        )
    if not base_active:
        return feature_sets, manifest

    for group_name, raw_cols in sorted(group_features.items()):
        if not raw_cols:
            continue
        common = _common_columns(train, val, test, raw_cols)
        compact = risk_cls._active_columns(train, _compact_tta_columns(group_name, common))
        if not compact:
            continue
        cols = tuple(dict.fromkeys(base_active + compact))
        feature_sets.append(FeatureSet(f"pose_pcr_{group_name}_compact_phi", group_name, "compact_phi", cols))
        manifest.append(
            {
                "feature_set": f"pose_pcr_{group_name}_compact_phi",
                "tta_group": group_name,
                "feature_mode": "compact_phi",
                "feature_count": int(len(cols)),
                "tta_feature_count": int(len(compact)),
                "features": "|".join(cols),
                "tta_features": "|".join(compact),
            }
        )
    return feature_sets, manifest


def _rf_model(seed: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "reg",
                RandomForestRegressor(
                    n_estimators=400,
                    max_depth=8,
                    min_samples_leaf=20,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _feature_matrix(df: pd.DataFrame, columns: Iterable[str]) -> np.ndarray:
    return df[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)


def _apply_alpha(df: pd.DataFrame, alpha: np.ndarray, *, multiply_side: str) -> np.ndarray:
    r_pred = base._load_rotation_array(df, "R_pred")
    r_gt = base._load_rotation_array(df, "R_gt")
    delta = df[["delta_pcr_x", "delta_pcr_y", "delta_pcr_z"]].to_numpy(dtype=np.float32)
    alpha = np.asarray(alpha, dtype=np.float32)
    with torch.no_grad():
        r_final, _ = apply_rotation_residual(
            torch.from_numpy(r_pred.astype(np.float32, copy=False)),
            torch.from_numpy((delta * alpha[:, None]).astype(np.float32, copy=False)),
            multiply_side=multiply_side,
        )
        geo = geodesic_distance_deg(r_final, torch.from_numpy(r_gt.astype(np.float32, copy=False))).numpy()
    return geo.astype(np.float64, copy=False)


def _metrics(df: pd.DataFrame, alpha: np.ndarray, *, multiply_side: str) -> tuple[dict, np.ndarray]:
    alpha = np.asarray(alpha, dtype=np.float64)
    e_final = _apply_alpha(df, alpha, multiply_side=multiply_side)
    e_base = base._numeric(df, "e_base").to_numpy(dtype=np.float64)
    e_pcr = base._numeric(df, "e_pcr").to_numpy(dtype=np.float64)
    valid = np.isfinite(e_base) & np.isfinite(e_pcr) & np.isfinite(e_final) & np.isfinite(alpha)
    if not valid.any():
        return {}, e_final
    base_v = e_base[valid]
    pcr_v = e_pcr[valid]
    final_v = e_final[valid]
    alpha_v = alpha[valid]
    gain_final = base_v - final_v
    gain_pcr = base_v - pcr_v
    out = {
        "n_eval": int(valid.sum()),
        "geo_base": float(np.mean(base_v)),
        "geo_pcr": float(np.mean(pcr_v)),
        "ncr_pcr": float(np.mean(pcr_v > base_v)),
        "mean_gain_pcr": float(np.mean(gain_pcr)),
        "geo": float(np.mean(final_v)),
        "ncr": float(np.mean(final_v > base_v)),
        "delta_geo": float(np.mean(final_v) - np.mean(pcr_v)),
        "delta_ncr": float(np.mean(final_v > base_v) - np.mean(pcr_v > base_v)),
        "mean_gain": float(np.mean(gain_final)),
        "negative_damage": float(np.mean(np.maximum(final_v - base_v, 0.0))),
        "positive_gain": float(np.mean(np.maximum(base_v - final_v, 0.0))),
        "alpha_mean": float(np.mean(alpha_v)),
        "alpha_std": float(np.std(alpha_v, ddof=0)),
        "pct_alpha_gt_1": float(np.mean(alpha_v > 1.0)),
        "pct_alpha_lt_025": float(np.mean(alpha_v < 0.25)),
    }
    return out, e_final


def _metric_row(
    *,
    setting: str,
    fold: int,
    split: str,
    feature_set: FeatureSet,
    policy: str,
    params: dict,
    metrics: dict,
) -> dict:
    row = {
        "setting": setting,
        "fold": int(fold),
        "split": split,
        "feature_set": feature_set.name,
        "tta_group": feature_set.tta_group,
        "feature_mode": feature_set.feature_mode,
        "feature_count": int(len(feature_set.columns)),
        "tta_feature_count": int(sum(col not in risk_cls.POSE_PCR_FEATURES for col in feature_set.columns)),
        "policy": policy,
        "model": "random_forest_regressor" if policy == "rf_scaled_pcrcali" else "",
        "params": _json_params(params),
        "params_key": _json_params(params),
    }
    row.update(metrics)
    return row


def _load_tta_context(setting: str, args: argparse.Namespace) -> tuple[pd.DataFrame | None, dict[str, list[str]], list[dict]]:
    tta_df, available_sources, tta_status = hpe_tta._load_tta_predictions(setting, Path(args.tta_pred_root))
    availability_rows, groups = hpe_tta._group_availability_rows(
        setting=setting,
        tta_status=tta_status,
        strict_sources=available_sources,
    )
    if not bool(args.include_rotation_raw):
        groups = {name: sources for name, sources in groups.items() if name not in EXCLUDED_TTA_GROUPS}
        for row in availability_rows:
            if row["tta_group"] in EXCLUDED_TTA_GROUPS:
                row["status"] = "excluded_rotation_raw_or_unverified_rotation"
                row["usable_sources"] = ""
                row["n_usable"] = 0
    return tta_df, groups, availability_rows


def _attach_features(
    df: pd.DataFrame,
    *,
    tta_df: pd.DataFrame | None,
    groups: dict[str, list[str]],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    out, group_features = hpe_tta._attach_tta_features(df, tta_df=tta_df, groups=groups)
    return out, group_features


def _integrity_counts(
    *,
    outer_train: pd.DataFrame,
    train_oof_raw: pd.DataFrame,
    inner_integrity_rows: list[dict],
    outer_val: pd.DataFrame,
    outer_test: pd.DataFrame,
) -> dict:
    outer_train_ids = set(outer_train["sample_id"].astype(str))
    oof_ids = train_oof_raw["sample_id"].astype(str).tolist()
    unique_oof = set(oof_ids)
    outer_val_ids = set(outer_val["sample_id"].astype(str))
    outer_test_ids = set(outer_test["sample_id"].astype(str))
    inner_train_ids = set()
    inner_val_ids = set()
    inner_heldout_ids = set()
    for row in inner_integrity_rows:
        inner_train_ids |= set(str(row.get("inner_train_ids", "")).split("|")) if row.get("inner_train_ids") else set()
        inner_val_ids |= set(str(row.get("inner_val_ids", "")).split("|")) if row.get("inner_val_ids") else set()
        inner_heldout_ids |= set(str(row.get("inner_heldout_ids", "")).split("|")) if row.get("inner_heldout_ids") else set()
    return {
        "outer_train_samples": int(len(outer_train)),
        "oof_samples": int(len(train_oof_raw)),
        "duplicate_samples": int(len(oof_ids) - len(unique_oof)),
        "missing_samples": int(len(outer_train_ids - unique_oof)),
        "extra_samples": int(len(unique_oof - outer_train_ids)),
        "outer_train_in_oof_overlap": int(len(outer_train_ids & unique_oof)),
        "set_match": int(outer_train_ids == unique_oof),
        "max_inner_train_vs_heldout_overlap": int(max([row["inner_train_vs_heldout_overlap"] for row in inner_integrity_rows] or [0])),
        "max_inner_val_vs_heldout_overlap": int(max([row["inner_val_vs_heldout_overlap"] for row in inner_integrity_rows] or [0])),
        "max_inner_train_vs_val_overlap": int(max([row["inner_train_vs_val_overlap"] for row in inner_integrity_rows] or [0])),
        "outer_val_in_inner_training": int(len(outer_val_ids & (inner_train_ids | inner_val_ids | inner_heldout_ids))),
        "outer_test_in_inner_training": int(len(outer_test_ids & (inner_train_ids | inner_val_ids | inner_heldout_ids))),
    }


def _sort_like_outer_train(train_oof: pd.DataFrame, outer_train: pd.DataFrame) -> pd.DataFrame:
    order = {sample_id: idx for idx, sample_id in enumerate(outer_train["sample_id"].astype(str))}
    out = train_oof.copy()
    out["_outer_order"] = out["sample_id"].map(order)
    out = out.sort_values("_outer_order", kind="mergesort").drop(columns=["_outer_order"]).reset_index(drop=True)
    return out


def _build_inner_oof(
    *,
    config: SettingConfig,
    fold: int,
    outer_train: pd.DataFrame,
    outer_val: pd.DataFrame,
    outer_test: pd.DataFrame,
    fold_root: Path,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    outer_ckpt = REPO_ROOT / config.outer_ckpt_template.format(fold=fold)
    outer_config = _load_outer_pcr_config(outer_ckpt)
    inner_oof_rows: list[pd.DataFrame] = []
    inner_integrity_rows: list[dict] = []

    strata = _yaw_strata(outer_train)
    counts = strata.value_counts()
    if counts.min() < 5:
        raise RuntimeError(f"Cannot build stratified inner 5-fold for {config.name} fold {fold}: strata counts={counts.to_dict()}")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(args.seed) + int(fold))

    for inner_fold, (inner_dev_idx, inner_heldout_idx) in enumerate(splitter.split(np.arange(len(outer_train)), strata), start=1):
        inner_root = ensure_dir(fold_root / f"inner_fold_{inner_fold}")
        inner_dev = outer_train.iloc[inner_dev_idx].copy()
        inner_heldout = outer_train.iloc[inner_heldout_idx].copy()
        inner_train, inner_val = _inner_train_val_split(
            inner_dev,
            seed=int(args.seed) + 1000 * int(fold) + inner_fold,
            val_frac=float(args.inner_val_frac),
        )

        train_ids = set(inner_train["sample_id"].astype(str))
        val_ids = set(inner_val["sample_id"].astype(str))
        heldout_ids = set(inner_heldout["sample_id"].astype(str))
        inner_row = {
            "setting": config.name,
            "fold": int(fold),
            "inner_fold": int(inner_fold),
            "inner_train_samples": int(len(inner_train)),
            "inner_val_samples": int(len(inner_val)),
            "inner_heldout_samples": int(len(inner_heldout)),
            "inner_train_vs_heldout_overlap": int(len(train_ids & heldout_ids)),
            "inner_val_vs_heldout_overlap": int(len(val_ids & heldout_ids)),
            "inner_train_vs_val_overlap": int(len(train_ids & val_ids)),
            "inner_train_ids": "|".join(sorted(train_ids)),
            "inner_val_ids": "|".join(sorted(val_ids)),
            "inner_heldout_ids": "|".join(sorted(heldout_ids)),
        }
        inner_integrity_rows.append(inner_row)
        if (
            inner_row["inner_train_vs_heldout_overlap"]
            or inner_row["inner_val_vs_heldout_overlap"]
            or inner_row["inner_train_vs_val_overlap"]
        ):
            raise RuntimeError(f"Inner split overlap detected: {inner_row}")

        train_csv = inner_root / "train.csv"
        val_csv = inner_root / "val.csv"
        heldout_csv = inner_root / "heldout.csv"
        inner_train.to_csv(train_csv, index=False)
        inner_val.to_csv(val_csv, index=False)
        inner_heldout.to_csv(heldout_csv, index=False)

        ckpt_dir = ensure_dir(inner_root / "checkpoint")
        ckpt_path = ckpt_dir / "best.pt"
        if not args.skip_train or not ckpt_path.exists():
            _run(
                _train_inner_pcr_cmd(
                    args=args,
                    outer_config=outer_config,
                    train_csv=train_csv,
                    val_csv=val_csv,
                    out_dir=ckpt_dir,
                )
            )

        eval_dir = ensure_dir(inner_root / "eval")
        per_sample_path = eval_dir / "per_sample.csv"
        if not args.skip_eval or not per_sample_path.exists():
            _run(_eval_pcr_cmd(args=args, features_csv=heldout_csv, ckpt=ckpt_path, out_dir=eval_dir))
        per_sample = pd.read_csv(per_sample_path)
        if "sample_id" not in per_sample.columns:
            per_sample["sample_id"] = inner_heldout["sample_id"].to_numpy()
        per_sample["sample_id"] = per_sample["sample_id"].astype(str)
        per_sample["split"] = "train_oof"
        per_sample["inner_fold"] = int(inner_fold)
        per_sample["oof_checkpoint"] = str(ckpt_path)
        inner_oof_rows.append(per_sample)

    if not inner_oof_rows:
        raise RuntimeError(f"No inner OOF rows were produced for {config.name} fold {fold}")
    train_oof_raw = pd.concat(inner_oof_rows, ignore_index=True)
    integrity = _integrity_counts(
        outer_train=outer_train,
        train_oof_raw=train_oof_raw,
        inner_integrity_rows=inner_integrity_rows,
        outer_val=outer_val,
        outer_test=outer_test,
    )
    required_zero = [
        "duplicate_samples",
        "missing_samples",
        "extra_samples",
        "max_inner_train_vs_heldout_overlap",
        "max_inner_val_vs_heldout_overlap",
        "max_inner_train_vs_val_overlap",
        "outer_val_in_inner_training",
        "outer_test_in_inner_training",
    ]
    if integrity["set_match"] != 1 or any(integrity[key] != 0 for key in required_zero):
        raise RuntimeError(f"OOF integrity check failed for {config.name} fold {fold}: {integrity}")

    train_oof = _sort_like_outer_train(train_oof_raw, outer_train)
    inner_integrity_public = pd.DataFrame(inner_integrity_rows).drop(
        columns=["inner_train_ids", "inner_val_ids", "inner_heldout_ids"],
        errors="ignore",
    )
    return train_oof, inner_integrity_public, integrity


def _eval_outer_split(
    *,
    args: argparse.Namespace,
    csv_path: Path,
    ckpt: Path,
    out_dir: Path,
) -> pd.DataFrame:
    per_sample = out_dir / "per_sample.csv"
    if not args.skip_eval or not per_sample.exists():
        ensure_dir(out_dir)
        _run(_eval_pcr_cmd(args=args, features_csv=csv_path, ckpt=ckpt, out_dir=out_dir))
    return pd.read_csv(per_sample)


def _process_fold(
    *,
    config: SettingConfig,
    fold: int,
    train_path: Path,
    val_path: Path,
    test_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
    alpha_grid: np.ndarray,
    tta_df: pd.DataFrame | None,
    groups: dict[str, list[str]],
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    fold_root = ensure_dir(out_dir / f"fold_{fold}")
    outer_train_raw = _load_raw_split(train_path, split_name="train", fold=fold)
    outer_val_raw = _load_raw_split(val_path, split_name="val", fold=fold)
    outer_test_raw = _load_raw_split(test_path, split_name="test", fold=fold)
    outer_ckpt = REPO_ROOT / config.outer_ckpt_template.format(fold=fold)
    if not outer_ckpt.exists():
        raise FileNotFoundError(f"Missing outer PCR checkpoint: {outer_ckpt}")

    train_oof_raw, inner_integrity_df, integrity = _build_inner_oof(
        config=config,
        fold=fold,
        outer_train=outer_train_raw,
        outer_val=outer_val_raw,
        outer_test=outer_test_raw,
        fold_root=fold_root,
        args=args,
    )

    train_oof = _append_pcr_columns(
        train_oof_raw,
        pcr_method=args.method_prefix,
        multiply_side=args.multiply_side,
        split_name="train_oof",
        fold=fold,
    )
    train_oof["alpha_star"], train_oof["geo_alpha_star"] = _oracle_alpha_and_geo(
        train_oof,
        alpha_grid=alpha_grid,
        multiply_side=args.multiply_side,
    )
    train_oof["alpha_star_source"] = "inner_oof_pcr_delta"
    train_oof_path = ensure_dir(fold_root / "train_oof") / "per_sample.csv"
    train_oof.to_csv(train_oof_path, index=False)
    oracle_dir = ensure_dir(fold_root / "oracle_train_oof")
    train_oof[["sample_id", "sample_key", "inner_fold", "alpha_star", "geo_alpha_star"]].to_csv(
        oracle_dir / "oracle_alpha_oof.csv",
        index=False,
    )

    val_eval = _eval_outer_split(
        args=args,
        csv_path=val_path,
        ckpt=outer_ckpt,
        out_dir=ensure_dir(fold_root / "val_results" / "base_eval"),
    )
    test_eval = _eval_outer_split(
        args=args,
        csv_path=test_path,
        ckpt=outer_ckpt,
        out_dir=ensure_dir(fold_root / "test_results" / "base_eval"),
    )
    val_base = _append_pcr_columns(
        val_eval,
        pcr_method=args.method_prefix,
        multiply_side=args.multiply_side,
        split_name="val",
        fold=fold,
    )
    test_base = _append_pcr_columns(
        test_eval,
        pcr_method=args.method_prefix,
        multiply_side=args.multiply_side,
        split_name="test",
        fold=fold,
    )
    train_feat, train_group_features = _attach_features(train_oof, tta_df=tta_df, groups=groups)
    val_feat, val_group_features = _attach_features(val_base, tta_df=tta_df, groups=groups)
    test_feat, test_group_features = _attach_features(test_base, tta_df=tta_df, groups=groups)
    group_features = {
        group_name: sorted(
            set(train_group_features.get(group_name, []))
            & set(val_group_features.get(group_name, []))
            & set(test_group_features.get(group_name, []))
        )
        for group_name in groups
    }
    feature_sets, manifest = _build_feature_sets(train=train_feat, val=val_feat, test=test_feat, group_features=group_features)
    if not feature_sets:
        raise RuntimeError(f"No RF feature sets available for {config.name} fold {fold}")
    for row in manifest:
        row.update({"setting": config.name, "fold": int(fold)})

    if args.max_inner_rows and args.max_inner_rows > 0:
        train_fit = train_feat.head(int(args.max_inner_rows)).copy()
    else:
        train_fit = train_feat
    y_train = pd.to_numeric(train_fit["alpha_star"], errors="coerce").to_numpy(dtype=np.float64)
    valid_y = np.isfinite(y_train)
    if valid_y.sum() < 10:
        raise RuntimeError(f"Too few valid OOF oracle alpha labels for {config.name} fold {fold}")

    metric_rows: list[dict] = []
    per_sample_rows: list[dict] = []
    importance_rows: list[dict] = []
    baseline_feature = FeatureSet("pcr_baseline", "", "baseline", tuple())
    oracle_feature = FeatureSet("oracle_grid_upper_bound", "", "oracle", tuple())

    eval_splits = [("train_oof", train_feat), ("val", val_feat), ("test", test_feat)]
    for split_name, frame in eval_splits:
        metrics, e_final = _metrics(frame, np.ones(len(frame), dtype=np.float64), multiply_side=args.multiply_side)
        metric_rows.append(
            _metric_row(
                setting=config.name,
                fold=fold,
                split=split_name,
                feature_set=baseline_feature,
                policy="pcr_baseline",
                params={},
                metrics=metrics,
            )
        )
        if split_name == "train_oof":
            oracle_alpha = train_feat["alpha_star"].to_numpy(dtype=np.float64)
        else:
            oracle_alpha, _oracle_geo = _oracle_alpha_and_geo(frame, alpha_grid=alpha_grid, multiply_side=args.multiply_side)
        oracle_metrics, _ = _metrics(frame, oracle_alpha, multiply_side=args.multiply_side)
        metric_rows.append(
            _metric_row(
                setting=config.name,
                fold=fold,
                split=split_name,
                feature_set=oracle_feature,
                policy="oracle_grid_upper_bound",
                params={"alpha_grid": ",".join(f"{value:g}" for value in alpha_grid)},
                metrics=oracle_metrics,
            )
        )

    rf_model_dir = ensure_dir(fold_root / "rf_model")
    for feature_set in feature_sets:
        columns = list(feature_set.columns)
        x_train = _feature_matrix(train_fit, columns)
        rf = _rf_model(int(args.seed) + int(fold))
        rf.fit(x_train[valid_y], y_train[valid_y])
        model_payload = {
            "model": rf,
            "feature_set": feature_set.name,
            "tta_group": feature_set.tta_group,
            "feature_mode": feature_set.feature_mode,
            "columns": columns,
            "alpha_clip_min": float(args.alpha_clip_min),
            "alpha_clip_max": float(args.alpha_clip_max),
        }
        with (rf_model_dir / f"{_safe_name(feature_set.name)}.pkl").open("wb") as handle:
            pickle.dump(model_payload, handle)

        if hasattr(rf.named_steps.get("reg"), "feature_importances_"):
            importances = np.asarray(rf.named_steps["reg"].feature_importances_, dtype=np.float64)
            ranked = sorted(zip(columns, importances.tolist()), key=lambda item: item[1], reverse=True)
            for rank, (feature, importance) in enumerate(ranked, start=1):
                importance_rows.append(
                    {
                        "setting": config.name,
                        "fold": int(fold),
                        "feature_set": feature_set.name,
                        "tta_group": feature_set.tta_group,
                        "feature_mode": feature_set.feature_mode,
                        "rank": int(rank),
                        "feature": feature,
                        "is_tta_feature": bool(feature not in risk_cls.POSE_PCR_FEATURES),
                        "importance": float(importance),
                    }
                )

        for split_name, frame in eval_splits:
            alpha_hat = np.clip(
                rf.predict(_feature_matrix(frame, columns)).astype(np.float64),
                float(args.alpha_clip_min),
                float(args.alpha_clip_max),
            )
            metrics, e_final = _metrics(frame, alpha_hat, multiply_side=args.multiply_side)
            metric_rows.append(
                _metric_row(
                    setting=config.name,
                    fold=fold,
                    split=split_name,
                    feature_set=feature_set,
                    policy="rf_scaled_pcrcali",
                    params={
                        "alpha_clip_min": float(args.alpha_clip_min),
                        "alpha_clip_max": float(args.alpha_clip_max),
                        "alpha_label_source": "inner_oof_pcr_delta",
                    },
                    metrics=metrics,
                )
            )
            for idx, sample_id in enumerate(frame["sample_id"].astype(str).to_numpy()):
                e_base = float(base._numeric(frame.iloc[[idx]], "e_base").iloc[0])
                e_pcr = float(base._numeric(frame.iloc[[idx]], "e_pcr").iloc[0])
                per_sample_rows.append(
                    {
                        "setting": config.name,
                        "fold": int(fold),
                        "split": split_name,
                        "sample_id": sample_id,
                        "feature_set": feature_set.name,
                        "alpha_hat": float(alpha_hat[idx]),
                        "alpha_star_train_oof": float(frame["alpha_star"].iloc[idx]) if split_name == "train_oof" else np.nan,
                        "e_base": e_base,
                        "e_pcr": e_pcr,
                        "e_final": float(e_final[idx]),
                        "gain_pcr": float(e_base - e_pcr),
                        "gain_final": float(e_base - e_final[idx]),
                    }
                )

    integrity.update({"setting": config.name, "fold": int(fold)})
    pd.DataFrame([integrity]).to_csv(fold_root / "integrity_checks.csv", index=False)
    inner_integrity_df.to_csv(fold_root / "inner_fold_integrity.csv", index=False)
    pd.DataFrame(manifest).to_csv(fold_root / "feature_manifest.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(fold_root / "summary_metrics.csv", index=False)
    pd.DataFrame(per_sample_rows).to_csv(fold_root / "per_sample_scaling.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(fold_root / "rf_feature_importance.csv", index=False)

    return metric_rows, per_sample_rows, importance_rows, [integrity], manifest


def _aggregate_metrics(fold_df: pd.DataFrame) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()
    group_cols = ["setting", "split", "feature_set", "tta_group", "feature_mode", "policy", "model", "params_key"]
    metric_cols = [
        "geo_base",
        "geo_pcr",
        "ncr_pcr",
        "mean_gain_pcr",
        "geo",
        "ncr",
        "delta_geo",
        "delta_ncr",
        "mean_gain",
        "negative_damage",
        "positive_gain",
        "alpha_mean",
        "alpha_std",
        "pct_alpha_gt_1",
        "pct_alpha_lt_025",
    ]
    rows: list[dict] = []
    for keys, group in fold_df.groupby(group_cols, sort=True, dropna=False):
        row = dict(zip(group_cols, keys))
        weights = pd.to_numeric(group["n_eval"], errors="coerce").to_numpy(dtype=np.float64)
        weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
        row["n_eval"] = int(np.sum(weights))
        row["n_folds"] = int(group["fold"].nunique())
        row["feature_count"] = int(pd.to_numeric(group["feature_count"], errors="coerce").median())
        row["tta_feature_count"] = int(pd.to_numeric(group["tta_feature_count"], errors="coerce").median())
        params_values = [str(value) for value in group.get("params", pd.Series(dtype=str)).dropna().unique()]
        row["params"] = params_values[0] if len(params_values) == 1 else "|".join(params_values)
        for col in metric_cols:
            values = pd.to_numeric(group[col], errors="coerce").to_numpy(dtype=np.float64)
            valid = np.isfinite(values) & (weights > 0)
            row[col] = float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid])) if valid.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _select_by_val(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    val = summary[(summary["split"] == "val") & (summary["policy"] == "rf_scaled_pcrcali")].copy()
    for setting, sub in val.groupby("setting", sort=True):
        candidates = {
            "geo_first": sub,
            "geo_first_ncr_not_worse": sub[sub["ncr"] <= sub["ncr_pcr"]],
            "ncr_first": sub,
            "ncr_first_geo_not_worse": sub[sub["geo"] <= sub["geo_pcr"]],
        }
        for mode, frame in candidates.items():
            if frame.empty:
                frame = sub
            if frame.empty:
                continue
            if mode.startswith("geo"):
                best = frame.sort_values(["geo", "ncr", "tta_feature_count"], ascending=[True, True, True]).iloc[0].to_dict()
            else:
                best = frame.sort_values(["ncr", "geo", "tta_feature_count"], ascending=[True, True, True]).iloc[0].to_dict()
            test = summary[
                (summary["setting"] == setting)
                & (summary["split"] == "test")
                & (summary["feature_set"] == best["feature_set"])
                & (summary["policy"] == best["policy"])
                & (summary["params_key"] == best["params_key"])
            ]
            row = {"selection_mode": mode, **best}
            if not test.empty:
                t = test.iloc[0]
                for col in (
                    "geo_base",
                    "geo_pcr",
                    "ncr_pcr",
                    "mean_gain_pcr",
                    "geo",
                    "ncr",
                    "delta_geo",
                    "delta_ncr",
                    "mean_gain",
                    "negative_damage",
                    "positive_gain",
                    "alpha_mean",
                    "alpha_std",
                    "pct_alpha_gt_1",
                    "pct_alpha_lt_025",
                    "feature_count",
                    "tta_feature_count",
                ):
                    row[f"test_{col}"] = t.get(col, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn is required.")
    args = parse_args()
    out_dir = ensure_dir(Path(args.out_dir))
    alpha_grid = _parse_alpha_grid(args.alpha_grid)

    all_metrics: list[dict] = []
    all_per_sample: list[dict] = []
    all_importance: list[dict] = []
    all_integrity: list[dict] = []
    all_manifest: list[dict] = []
    all_tta_availability: list[dict] = []

    for setting_name in args.settings:
        config = SETTING_CONFIGS[setting_name]
        if args.outer_checkpoint_root:
            tag = {"aflw2000_tokenhpe": "aflw2000_TokenHPE", "aflw2000_6drepnet": "aflw2000_6DRepNet"}.get(setting_name, setting_name)
            suffix = "_full_fold{fold}" if setting_name.startswith("aflw2000") else "_full"
            template = str(Path(args.outer_checkpoint_root).resolve() / (tag + suffix) / "best.pt")
            config = replace(config, outer_ckpt_template=template)
            for outer_fold in config.fold_ids:
                outer_config = _load_outer_pcr_config(Path(template.format(fold=outer_fold)))
                if outer_config.get("lambda_tail") != 0.0 or outer_config.get("loss_mode") != "geodesic" or outer_config.get("seed") != args.pcr_seed:
                    raise RuntimeError("Unified outer PCR protocol/seed mismatch")
        tta_df, groups, availability_rows = _load_tta_context(config.name, args)
        all_tta_availability.extend(availability_rows)
        fold_paths = _fold_paths(config)
        if args.folds:
            requested = {int(v) for v in args.folds}
            fold_paths = [item for item in fold_paths if item[0] in requested]
        if not fold_paths:
            raise RuntimeError(f"No folds to run for {config.name}")
        for fold, train_path, val_path, test_path in fold_paths:
            metric_rows, per_sample_rows, importance_rows, integrity_rows, manifest_rows = _process_fold(
                config=config,
                fold=fold,
                train_path=train_path,
                val_path=val_path,
                test_path=test_path,
                out_dir=ensure_dir(out_dir / config.name),
                args=args,
                alpha_grid=alpha_grid,
                tta_df=tta_df,
                groups=groups,
            )
            all_metrics.extend(metric_rows)
            all_per_sample.extend(per_sample_rows)
            all_importance.extend(importance_rows)
            all_integrity.extend(integrity_rows)
            all_manifest.extend(manifest_rows)

    fold_metrics = pd.DataFrame(all_metrics)
    summary = _aggregate_metrics(fold_metrics)
    selected = _select_by_val(summary)

    fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    summary.to_csv(out_dir / "summary_metrics.csv", index=False)
    selected.to_csv(out_dir / "selected_by_val.csv", index=False)
    pd.DataFrame(all_integrity).to_csv(out_dir / "integrity_checks.csv", index=False)
    pd.DataFrame(all_manifest).to_csv(out_dir / "feature_manifest.csv", index=False)
    pd.DataFrame(all_tta_availability).to_csv(out_dir / "tta_availability.csv", index=False)
    if all_per_sample:
        pd.DataFrame(all_per_sample).to_csv(out_dir / "per_sample_scaling.csv", index=False)
    if all_importance:
        pd.DataFrame(all_importance).to_csv(out_dir / "rf_feature_importance.csv", index=False)

    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "experiment": EXPERIMENT_NAME,
                "settings": args.settings,
                "folds": args.folds,
                "method_prefix": args.method_prefix,
                "multiply_side": args.multiply_side,
                "alpha_grid": alpha_grid.tolist(),
                "alpha_clip_min": float(args.alpha_clip_min),
                "alpha_clip_max": float(args.alpha_clip_max),
                "seed": int(args.seed),
                "pcr_seed": int(args.pcr_seed),
                "outer_checkpoint_root": args.outer_checkpoint_root,
                "tta_pred_root": str(args.tta_pred_root),
                "include_rotation_raw": bool(args.include_rotation_raw),
                "leakage_control": (
                    "RF train delta_pcr and alpha_star are produced from inner-heldout PCR-Cali predictions. "
                    "Outer val/test use the official outer PCR checkpoint and are never used for RF fit."
                ),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Wrote nested OOF AFLW2000 RF results to {out_dir}")


if __name__ == "__main__":
    main()
