from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import utils
from rotation_correction.src.data_utils import ensure_dir, normalize_subject_id, rotation_matrix_column_names
from rotation_correction.src.metrics import global_metrics, per_identity_summary, save_metrics_json, wrap_angle_deg_np
from rotation_correction.src.models import (
    build_rotation_residual_model,
    rotation_residual_config_from_dict,
)
from rotation_correction.src.so3 import apply_rotation_residual, geodesic_distance_deg


AXIS_TO_INDEX = {"pitch": 0, "yaw": 1, "roll": 2}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate baseline / pose-only / identity+pose rotation correction.")
    parser.add_argument("--features-csv", required=True)
    parser.add_argument("--embeddings", default="")
    parser.add_argument("--pose-only-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-feature-aug-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-moe-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-region-experts-ckpt", default="")
    parser.add_argument("--pose-only-lrpcrcali-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-pose-gate-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-feature-gate-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-feature-suppress-gate-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-tail-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-tail-dir-z-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-tail-dir-xz-ckpt", default="")
    parser.add_argument("--pose-only-pcr-cali-signed-bias-ckpt", default="")
    parser.add_argument("--pose-only-v1-ckpt", default="")
    parser.add_argument("--pose-only-size-base-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-v2-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-trig-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-sparse-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-sparse-r-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-dir-xz-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-dir-z-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-dir-zx-pr-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-pose-z-identity-x-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-x-only-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-scalar-gate-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-yaw-gate-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-yaw-bias-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-yaw-roll-gate-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-experts-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-yz-experts-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-film-ckpt", default="")
    parser.add_argument("--pose-only-size-gate-identity-film-yaw-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-poly-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-v2-ckpt", default="")
    parser.add_argument("--pose-only-coupling-gate-py-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-aux-py-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-aux-py-vec-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-aux-py-masked-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-aux-py-masked-vec-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-aux-py-add-ckpt", default="")
    parser.add_argument("--pose-only-pitch-gate-aux-py-add-masked-ckpt", default="")
    parser.add_argument("--identity-pose-ckpt", default="")
    parser.add_argument("--pose-identity-gate-ckpt", default="")
    parser.add_argument("--pose-identity-gate-idonly-ckpt", default="")
    parser.add_argument("--pose-identity-gate-idonly-3d-ckpt", default="")
    parser.add_argument("--pose-only-v1-warm-identity-gate-3d-ckpt", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    return parser.parse_args()


def _load_embeddings(path: str) -> dict[int, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        index = data["index"].astype(np.int64)
        embedding = data["embedding"].astype(np.float32)
    return {int(i): embedding[row] for row, i in enumerate(index)}


def _load_rotation_array(df: pd.DataFrame, prefix: str) -> np.ndarray:
    columns = rotation_matrix_column_names(prefix)
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for {prefix}: {missing}")
    return df[columns].to_numpy(dtype=np.float32).reshape(-1, 3, 3)


def _load_model(ckpt_path: str, device: torch.device) -> tuple[str, str, torch.nn.Module]:
    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(ckpt_path, map_location=device)
    config = rotation_residual_config_from_dict(checkpoint["config"])
    mode = str(checkpoint["mode"])
    model = build_rotation_residual_model(mode, config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    multiply_side = str(checkpoint.get("multiply_side", "left"))
    return mode, multiply_side, model


def _predict(
    df: pd.DataFrame,
    rotation_pred_np: np.ndarray,
    *,
    ckpt_path: str,
    device: torch.device,
    batch_size: int,
    embedding_by_index: dict[int, np.ndarray] | None = None,
) -> tuple[str, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    mode, multiply_side, model = _load_model(ckpt_path, device)

    rotations_out = []
    deltas_out = []
    aux_out: dict[str, list[np.ndarray]] = {}
    indices = df["index"].to_numpy(dtype=np.int64)

    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            end = min(start + batch_size, len(df))
            rotation_batch = torch.from_numpy(rotation_pred_np[start:end]).to(device)

            embedding_batch = None
            if mode in {"identity_pose", "pose_identity_gate", "pose_identity_gate_idonly", "pose_identity_gate_idonly_3d", "pose_only_v1_warm_identity_gate_3d", "pose_only_pcr_cali_feature_aug", "pose_only_pcr_cali_feature_gate", "pose_only_pcr_cali_feature_suppress_gate", "pose_only_size_gate_pose_z_identity_x", "pose_only_size_gate_identity_x_only", "pose_only_size_gate_identity_scalar_gate", "pose_only_size_gate_identity_yaw_gate", "pose_only_size_gate_identity_yaw_bias", "pose_only_size_gate_identity_yaw_roll_gate", "pose_only_size_gate_identity_experts", "pose_only_size_gate_identity_yz_experts", "pose_only_size_gate_identity_film", "pose_only_size_gate_identity_film_yaw"}:
                if not embedding_by_index:
                    raise ValueError(f"{mode} checkpoint requires --embeddings")
                emb_rows = []
                for sample_index in indices[start:end]:
                    embedding = embedding_by_index.get(int(sample_index))
                    if embedding is None:
                        raise KeyError(f"Missing embedding for index={sample_index}")
                    emb_rows.append(embedding.astype(np.float32, copy=False))
                embedding_batch = torch.from_numpy(np.stack(emb_rows, axis=0).astype(np.float32, copy=False)).to(device)
            elif mode not in {"pose_only", "pose_only_pcr_cali", "pose_only_pcr_cali_feature_aug", "pose_only_pcr_cali_moe", "pose_only_pcr_cali_region_experts", "pose_only_lrpcrcali", "pose_only_pcr_cali_pose_gate", "pose_only_pcr_cali_feature_gate", "pose_only_pcr_cali_feature_suppress_gate", "pose_only_pcr_cali_tail", "pose_only_pcr_cali_tail_dir_z", "pose_only_pcr_cali_tail_dir_xz", "pose_only_pcr_cali_signed_bias", "pose_only_v1", "pose_only_size_base", "pose_only_size_gate", "pose_only_size_gate_v2", "pose_only_size_gate_trig", "pose_only_size_gate_sparse", "pose_only_size_gate_sparse_r", "pose_only_size_gate_dir_xz", "pose_only_size_gate_dir_z", "pose_only_size_gate_dir_zx_pr", "pose_only_size_gate_pose_z_identity_x", "pose_only_size_gate_identity_x_only", "pose_only_size_gate_identity_scalar_gate", "pose_only_size_gate_identity_yaw_gate", "pose_only_size_gate_identity_yaw_bias", "pose_only_size_gate_identity_yaw_roll_gate", "pose_only_size_gate_identity_experts", "pose_only_size_gate_identity_yz_experts", "pose_only_size_gate_identity_film", "pose_only_size_gate_identity_film_yaw", "pose_only_pitch_gate", "pose_only_pitch_gate_poly", "pose_only_pitch_gate_v2", "pose_only_coupling_gate_py", "pose_only_pitch_gate_aux_py", "pose_only_pitch_gate_aux_py_vec", "pose_only_pitch_gate_aux_py_masked", "pose_only_pitch_gate_aux_py_masked_vec", "pose_only_pitch_gate_aux_py_add", "pose_only_pitch_gate_aux_py_add_masked"}:
                raise ValueError(f"Unsupported checkpoint mode: {mode}")

            if hasattr(model, "forward_with_aux"):
                delta, aux = model.forward_with_aux(rotation_batch, embedding=embedding_batch)
                for key, value in aux.items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    aux_out.setdefault(key, []).append(value.detach().cpu().numpy())
            else:
                delta = model(rotation_batch, embedding=embedding_batch)
            rotation_final, _ = apply_rotation_residual(rotation_batch, delta, multiply_side=multiply_side)
            rotations_out.append(rotation_final.detach().cpu().numpy())
            deltas_out.append(delta.detach().cpu().numpy())

    aux_np = {
        key: np.concatenate(value_list, axis=0).astype(np.float32, copy=False)
        for key, value_list in aux_out.items()
    }
    return (
        mode,
        np.concatenate(rotations_out, axis=0).astype(np.float32, copy=False),
        np.concatenate(deltas_out, axis=0).astype(np.float32, copy=False),
        aux_np,
    )


def _compute_euler_deg(rotation_np: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(rotation_np.astype(np.float32, copy=False))
    euler_rad = utils.compute_euler_angles_from_rotation_matrices(tensor, use_gpu=False)
    return (euler_rad.numpy() * (180.0 / np.pi)).astype(np.float32, copy=False)


def _compute_geodesic_deg(rotation_gt_np: np.ndarray, rotation_pred_np: np.ndarray) -> np.ndarray:
    geo = geodesic_distance_deg(
        torch.from_numpy(rotation_gt_np.astype(np.float32, copy=False)),
        torch.from_numpy(rotation_pred_np.astype(np.float32, copy=False)),
    )
    return geo.numpy().astype(np.float32, copy=False)


def _assign_rotation_columns(df: pd.DataFrame, prefix: str, rotation_np: np.ndarray) -> None:
    flat = rotation_np.reshape(rotation_np.shape[0], 9)
    for idx, column in enumerate(rotation_matrix_column_names(prefix)):
        df[column] = flat[:, idx]


def _populate_method_columns(
    df: pd.DataFrame,
    method: str,
    *,
    rotation_np: np.ndarray,
    rotation_gt_np: np.ndarray,
    euler_deg: np.ndarray | None = None,
    delta_np: np.ndarray | None = None,
    aux_np: dict[str, np.ndarray] | None = None,
    write_rotation_columns: bool,
) -> None:
    if write_rotation_columns:
        _assign_rotation_columns(df, f"{method}_R", rotation_np)

    if euler_deg is None:
        euler_deg = _compute_euler_deg(rotation_np)
    for axis, axis_index in AXIS_TO_INDEX.items():
        pred_col = f"{method}_{axis}_pred"
        df[pred_col] = euler_deg[:, axis_index]
        error = wrap_angle_deg_np(df[pred_col].to_numpy(dtype=np.float32) - df[f"{axis}_gt"].to_numpy(dtype=np.float32))
        df[f"{method}_{axis}_error"] = error
        df[f"{method}_{axis}_abs_error"] = np.abs(error)

    df[f"{method}_geodesic_deg"] = _compute_geodesic_deg(rotation_gt_np, rotation_np)

    if delta_np is not None:
        df[f"{method}_delta_x_rad"] = delta_np[:, 0]
        df[f"{method}_delta_y_rad"] = delta_np[:, 1]
        df[f"{method}_delta_z_rad"] = delta_np[:, 2]
        df[f"{method}_delta_norm_deg"] = np.linalg.norm(delta_np, axis=1) * (180.0 / math.pi)

    if aux_np:
        for key, value in aux_np.items():
            if value.ndim == 1:
                df[f"{method}_{key}"] = value
                continue
            if value.ndim != 2:
                continue
            if value.shape[1] == 1:
                df[f"{method}_{key}"] = value[:, 0]
                continue
            if value.shape[1] == 3:
                for axis_name, axis_index in zip(("x", "y", "z"), range(3)):
                    df[f"{method}_{key}_{axis_name}"] = value[:, axis_index]
                continue
            for dim_index in range(value.shape[1]):
                df[f"{method}_{key}_{dim_index}"] = value[:, dim_index]

    if method != "baseline" and "baseline_geodesic_deg" in df.columns:
        df[f"{method}_geodesic_improvement_deg"] = (
            df["baseline_geodesic_deg"].to_numpy(dtype=np.float32) - df[f"{method}_geodesic_deg"].to_numpy(dtype=np.float32)
        )


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = ensure_dir(args.out_dir)

    df = pd.read_csv(args.features_csv).copy()
    if "subject_id" in df.columns:
        df["subject_id"] = df["subject_id"].map(normalize_subject_id)
    rotation_pred_np = _load_rotation_array(df, prefix="R_pred")
    rotation_gt_np = _load_rotation_array(df, prefix="R_gt")

    baseline_euler = None
    if {"pitch_pred", "yaw_pred", "roll_pred"}.issubset(df.columns):
        baseline_euler = np.stack(
            [
                df["pitch_pred"].to_numpy(dtype=np.float32),
                df["yaw_pred"].to_numpy(dtype=np.float32),
                df["roll_pred"].to_numpy(dtype=np.float32),
            ],
            axis=1,
        )
    _populate_method_columns(
        df,
        "baseline",
        rotation_np=rotation_pred_np,
        rotation_gt_np=rotation_gt_np,
        euler_deg=baseline_euler,
        delta_np=None,
        write_rotation_columns=False,
    )

    embedding_by_index = _load_embeddings(args.embeddings) if args.embeddings else None
    methods = ["baseline"]

    if args.pose_only_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_feature_aug_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_feature_aug_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_moe_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_moe_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_region_experts_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_region_experts_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_lrpcrcali_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_lrpcrcali_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_pose_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_pose_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_feature_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_feature_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_feature_suppress_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_feature_suppress_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_tail_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_tail_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_tail_dir_z_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_tail_dir_z_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_tail_dir_xz_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_tail_dir_xz_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pcr_cali_signed_bias_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pcr_cali_signed_bias_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_v1_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_v1_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_base_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_base_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_v2_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_v2_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_trig_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_trig_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_sparse_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_sparse_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_sparse_r_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_sparse_r_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_dir_xz_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_dir_xz_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_dir_z_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_dir_z_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_dir_zx_pr_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_dir_zx_pr_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_pose_z_identity_x_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_pose_z_identity_x_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_x_only_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_x_only_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_scalar_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_scalar_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_yaw_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_yaw_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_yaw_bias_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_yaw_bias_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_yaw_roll_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_yaw_roll_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_experts_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_experts_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_yz_experts_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_yz_experts_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_film_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_film_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_size_gate_identity_film_yaw_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_size_gate_identity_film_yaw_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_poly_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_poly_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_v2_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_v2_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_coupling_gate_py_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_coupling_gate_py_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_aux_py_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_aux_py_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_aux_py_vec_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_aux_py_vec_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_aux_py_masked_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_aux_py_masked_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_aux_py_masked_vec_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_aux_py_masked_vec_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_aux_py_add_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_aux_py_add_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_pitch_gate_aux_py_add_masked_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_pitch_gate_aux_py_add_masked_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.identity_pose_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.identity_pose_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_identity_gate_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_identity_gate_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_identity_gate_idonly_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_identity_gate_idonly_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_identity_gate_idonly_3d_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_identity_gate_idonly_3d_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    if args.pose_only_v1_warm_identity_gate_3d_ckpt:
        method, rotation_final_np, delta_np, aux_np = _predict(
            df,
            rotation_pred_np,
            ckpt_path=args.pose_only_v1_warm_identity_gate_3d_ckpt,
            device=device,
            batch_size=args.batch_size,
            embedding_by_index=embedding_by_index,
        )
        _populate_method_columns(
            df,
            method,
            rotation_np=rotation_final_np,
            rotation_gt_np=rotation_gt_np,
            delta_np=delta_np,
            aux_np=aux_np,
            write_rotation_columns=True,
        )
        methods.append(method)

    per_identity_df = per_identity_summary(df, methods)
    metrics = global_metrics(df, methods, per_identity_df)

    df.to_csv(Path(out_dir) / "per_sample.csv", index=False)
    per_identity_df.to_csv(Path(out_dir) / "per_identity.csv", index=False)
    save_metrics_json(Path(out_dir) / "metrics.json", metrics)
    print(f"Wrote evaluation outputs to {out_dir}")


if __name__ == "__main__":
    main()
