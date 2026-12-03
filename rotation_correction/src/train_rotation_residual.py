from __future__ import annotations

import argparse
import json
import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import utils

from rotation_correction.src.data_utils import ensure_dir, rotation_matrix_column_names
from rotation_correction.src.models import (
    RotationResidualMLPConfig,
    build_rotation_residual_model,
)
from rotation_correction.src.so3 import apply_rotation_residual, geodesic_distance_rad_loss, residual_rotvec_gt


def parse_args():
    parser = argparse.ArgumentParser(description="Train a frozen-backbone rotation residual correction MLP.")
    parser.add_argument("--mode", choices=["pose_only", "pose_only_pcr_cali", "pose_only_pcr_cali_feature_aug", "pose_only_pcr_cali_moe", "pose_only_pcr_cali_region_experts", "pose_only_lrpcrcali", "pose_only_pcr_cali_pose_gate", "pose_only_pcr_cali_feature_gate", "pose_only_pcr_cali_feature_suppress_gate", "pose_only_pcr_cali_tail", "pose_only_pcr_cali_tail_dir_z", "pose_only_pcr_cali_tail_dir_xz", "pose_only_pcr_cali_signed_bias", "pose_only_v1", "pose_only_size_base", "pose_only_size_gate", "pose_only_size_gate_v2", "pose_only_size_gate_trig", "pose_only_size_gate_sparse", "pose_only_size_gate_sparse_r", "pose_only_size_gate_dir_xz", "pose_only_size_gate_dir_z", "pose_only_size_gate_dir_zx_pr", "pose_only_size_gate_pose_z_identity_x", "pose_only_size_gate_identity_x_only", "pose_only_size_gate_identity_scalar_gate", "pose_only_size_gate_identity_yaw_gate", "pose_only_size_gate_identity_yaw_bias", "pose_only_size_gate_identity_yaw_roll_gate", "pose_only_size_gate_identity_experts", "pose_only_size_gate_identity_yz_experts", "pose_only_size_gate_identity_film", "pose_only_size_gate_identity_film_yaw", "pose_only_pitch_gate", "pose_only_pitch_gate_poly", "pose_only_pitch_gate_v2", "pose_only_coupling_gate_py", "pose_only_pitch_gate_aux_py", "pose_only_pitch_gate_aux_py_vec", "pose_only_pitch_gate_aux_py_masked", "pose_only_pitch_gate_aux_py_masked_vec", "pose_only_pitch_gate_aux_py_add", "pose_only_pitch_gate_aux_py_add_masked", "identity_pose", "pose_identity_gate", "pose_identity_gate_idonly", "pose_identity_gate_idonly_3d", "pose_only_v1_warm_identity_gate_3d"], required=True)
    parser.add_argument("--architecture", choices=["concat_mlp", "pose_conditioned_residual_field", "pose_conditioned_residual_field_feature_aug", "pose_conditioned_residual_field_moe", "frozen_pcrcali_signed_pitch_yaw_region_experts", "pose_conditioned_residual_field_low_rank", "pose_scalar_gate", "pose_size_base", "pose_size_scalar_gate", "pose_size_vector_gate", "pose_size_trig_scalar_gate", "pose_size_sparse_scalar_gate", "pose_size_sparse_roll_scalar_gate", "pose_pitch_scalar_gate", "pose_pitch_quadratic_scalar_gate", "pose_pitch_vector_gate", "pose_pitch_yaw_scalar_gate", "identity_gated", "pose_identity_scalar_gate", "identity_only_scalar_gate", "identity_only_vector_gate", "frozen_pose_identity_vector_gate", "frozen_pose_pitch_coupling_residual_gate", "frozen_pose_pitch_coupling_vector_gate", "frozen_pose_pitch_coupling_residual_gate_masked", "frozen_pose_pitch_coupling_vector_gate_masked", "frozen_pose_pitch_coupling_additive_residual", "frozen_pose_pitch_coupling_additive_residual_masked", "frozen_pose_conditioned_residual_scalar_gate", "frozen_feature_conditioned_residual_scalar_gate", "frozen_feature_conditioned_residual_vector_gate", "frozen_axis_feature_conditioned_residual_vector_gate", "frozen_feature_conditioned_residual_suppress_gate", "frozen_pose_conditioned_tail_residual", "frozen_pcrcali_tail_direction_z_residual", "frozen_pcrcali_tail_direction_xz_residual", "frozen_pose_conditioned_signed_bias_residual", "frozen_pose_size_gate_direction_xz_residual", "frozen_pose_size_gate_direction_z_residual", "frozen_pose_size_gate_direction_zx_pr_residual", "frozen_pose_size_gate_pose_z_identity_x_residual", "frozen_pose_size_gate_identity_x_only_residual", "frozen_pose_size_gate_identity_scalar_gate", "frozen_pose_size_gate_identity_yaw_gate", "frozen_pose_size_gate_identity_yaw_bias", "frozen_pose_size_gate_identity_yaw_roll_gate", "frozen_pose_size_gate_identity_experts", "frozen_pose_size_gate_identity_yz_experts", "frozen_pose_size_gate_identity_film", "frozen_pose_size_gate_identity_film_yaw"], default="")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--train-embeddings", default="")
    parser.add_argument("--val-embeddings", default="")
    parser.add_argument("--base-ckpt", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--hidden-dims", default="128,64", help="Comma-separated head hidden sizes")
    parser.add_argument("--pose-hidden-dims", default="32,32", help="Comma-separated pose-branch hidden sizes")
    parser.add_argument("--gate-hidden-dims", default="32", help="Comma-separated gate hidden sizes")
    parser.add_argument("--gate-bias-init", type=float, default=-1.5)
    parser.add_argument("--identity-proj-dim", type=int, default=32)
    parser.add_argument("--identity-drop-prob", type=float, default=0.0)
    parser.add_argument("--max-delta-deg", type=float, default=20.0)
    parser.add_argument("--tail-max-delta-deg", type=float, default=8.0)
    parser.add_argument("--gate-residual-range", type=float, default=0.2)
    parser.add_argument("--film-modulation-scale", type=float, default=0.1)
    parser.add_argument("--alpha-mean-target", type=float, default=1.0)
    parser.add_argument("--alpha-mean-reg-weight", type=float, default=0.0)
    parser.add_argument("--moe-load-balance-weight", type=float, default=0.0)
    parser.add_argument("--moe-entropy-reg-weight", type=float, default=0.0)
    parser.add_argument("--moe-entropy-min-ratio", type=float, default=0.0)
    parser.add_argument("--gate-mask-pitch-threshold-deg", type=float, default=30.0)
    parser.add_argument("--gate-mask-slope", type=float, default=10.0)
    parser.add_argument("--low-rank-dim", type=int, default=4)
    parser.add_argument("--low-rank-use-bias", action="store_true")
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--multiply-side", choices=["left", "right"], default="left")
    parser.add_argument("--pose-feature-variant", choices=["pose", "periodic", "full"], default="full")
    parser.add_argument("--loss-mode", choices=["geodesic", "geodesic_plus_delta"], default="geodesic")
    parser.add_argument("--lambda-delta", type=float, default=1.0)
    parser.add_argument("--pitch-balanced-loss", action="store_true")
    parser.add_argument("--tail-definition", choices=["pitch30", "pitch45", "pitch30_yaw30orroll20"], default="pitch30")
    parser.add_argument("--lambda-tail", type=float, default=None, help="Ordinary PCR defaults to 0; legacy specialized modes retain 1. Explicit values take precedence.")
    parser.add_argument("--tail-hard-mask", action="store_true")
    parser.add_argument("--tail-gate-bce-weight", type=float, default=0.0)
    parser.add_argument("--harm-penalty-weight", type=float, default=0.0)
    parser.add_argument("--harm-margin-deg", type=float, default=0.0)
    parser.add_argument("--pitch-bin-edges", default="0,15,30,45,60,75,90", help="Comma-separated abs-pitch bin edges in degrees.")
    parser.add_argument("--pitch-balance-gamma", type=float, default=1.0)
    parser.add_argument("--pitch-balance-alpha", type=float, default=30.0)
    parser.add_argument("--pitch-balance-wmin", type=float, default=0.5)
    parser.add_argument("--pitch-balance-wmax", type=float, default=3.0)
    parser.add_argument("--pitch-balance-aux-threshold-deg", type=float, default=30.0)
    parser.add_argument("--pitch-balance-aux-yaw-lambda", type=float, default=0.0)
    parser.add_argument("--pitch-balance-aux-roll-lambda", type=float, default=0.0)
    parser.add_argument("--pitch-balance-aux-max", type=float, default=1.5)
    parser.add_argument(
        "--disable-embedding-normalization",
        action="store_true",
        help="Disable L2 normalization of identity embeddings before concatenation or projection.",
    )
    args = parser.parse_args()
    if args.lambda_tail is None:
        args.lambda_tail = 0.0 if args.mode == "pose_only_pcr_cali" else 1.0
    return args


def _parse_hidden_dims(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in str(text).split(",") if part.strip())


def _parse_float_list(text: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in str(text).split(",") if part.strip())


def _resolve_architecture(mode: str, architecture_arg: str) -> str:
    if architecture_arg:
        if mode == "pose_only" and architecture_arg != "concat_mlp":
            raise ValueError("pose_only mode only supports architecture=concat_mlp.")
        if mode == "pose_only_pcr_cali" and architecture_arg != "pose_conditioned_residual_field":
            raise ValueError("pose_only_pcr_cali mode only supports architecture=pose_conditioned_residual_field.")
        if mode == "pose_only_pcr_cali_feature_aug" and architecture_arg != "pose_conditioned_residual_field_feature_aug":
            raise ValueError("pose_only_pcr_cali_feature_aug mode only supports architecture=pose_conditioned_residual_field_feature_aug.")
        if mode == "pose_only_pcr_cali_moe" and architecture_arg != "pose_conditioned_residual_field_moe":
            raise ValueError("pose_only_pcr_cali_moe mode only supports architecture=pose_conditioned_residual_field_moe.")
        if mode == "pose_only_pcr_cali_region_experts" and architecture_arg != "frozen_pcrcali_signed_pitch_yaw_region_experts":
            raise ValueError("pose_only_pcr_cali_region_experts mode only supports architecture=frozen_pcrcali_signed_pitch_yaw_region_experts.")
        if mode == "pose_only_lrpcrcali" and architecture_arg != "pose_conditioned_residual_field_low_rank":
            raise ValueError("pose_only_lrpcrcali mode only supports architecture=pose_conditioned_residual_field_low_rank.")
        if mode == "pose_only_pcr_cali_pose_gate" and architecture_arg != "frozen_pose_conditioned_residual_scalar_gate":
            raise ValueError("pose_only_pcr_cali_pose_gate mode only supports architecture=frozen_pose_conditioned_residual_scalar_gate.")
        if mode == "pose_only_pcr_cali_feature_gate" and architecture_arg not in {
            "frozen_feature_conditioned_residual_scalar_gate",
            "frozen_feature_conditioned_residual_vector_gate",
            "frozen_axis_feature_conditioned_residual_vector_gate",
        }:
            raise ValueError(
                "pose_only_pcr_cali_feature_gate mode only supports architecture in "
                "{frozen_feature_conditioned_residual_scalar_gate, "
                "frozen_feature_conditioned_residual_vector_gate, "
                "frozen_axis_feature_conditioned_residual_vector_gate}."
            )
        if mode == "pose_only_pcr_cali_feature_suppress_gate" and architecture_arg != "frozen_feature_conditioned_residual_suppress_gate":
            raise ValueError("pose_only_pcr_cali_feature_suppress_gate mode only supports architecture=frozen_feature_conditioned_residual_suppress_gate.")
        if mode == "pose_only_pcr_cali_tail" and architecture_arg != "frozen_pose_conditioned_tail_residual":
            raise ValueError("pose_only_pcr_cali_tail mode only supports architecture=frozen_pose_conditioned_tail_residual.")
        if mode == "pose_only_pcr_cali_tail_dir_z" and architecture_arg != "frozen_pcrcali_tail_direction_z_residual":
            raise ValueError("pose_only_pcr_cali_tail_dir_z mode only supports architecture=frozen_pcrcali_tail_direction_z_residual.")
        if mode == "pose_only_pcr_cali_tail_dir_xz" and architecture_arg != "frozen_pcrcali_tail_direction_xz_residual":
            raise ValueError("pose_only_pcr_cali_tail_dir_xz mode only supports architecture=frozen_pcrcali_tail_direction_xz_residual.")
        if mode == "pose_only_pcr_cali_signed_bias" and architecture_arg != "frozen_pose_conditioned_signed_bias_residual":
            raise ValueError("pose_only_pcr_cali_signed_bias mode only supports architecture=frozen_pose_conditioned_signed_bias_residual.")
        if mode == "pose_only_v1" and architecture_arg != "pose_scalar_gate":
            raise ValueError("pose_only_v1 mode only supports architecture=pose_scalar_gate.")
        if mode == "pose_only_size_base" and architecture_arg != "pose_size_base":
            raise ValueError("pose_only_size_base mode only supports architecture=pose_size_base.")
        if mode == "pose_only_size_gate" and architecture_arg != "pose_size_scalar_gate":
            raise ValueError("pose_only_size_gate mode only supports architecture=pose_size_scalar_gate.")
        if mode == "pose_only_size_gate_v2" and architecture_arg != "pose_size_vector_gate":
            raise ValueError("pose_only_size_gate_v2 mode only supports architecture=pose_size_vector_gate.")
        if mode == "pose_only_size_gate_trig" and architecture_arg != "pose_size_trig_scalar_gate":
            raise ValueError("pose_only_size_gate_trig mode only supports architecture=pose_size_trig_scalar_gate.")
        if mode == "pose_only_size_gate_sparse" and architecture_arg != "pose_size_sparse_scalar_gate":
            raise ValueError("pose_only_size_gate_sparse mode only supports architecture=pose_size_sparse_scalar_gate.")
        if mode == "pose_only_size_gate_sparse_r" and architecture_arg != "pose_size_sparse_roll_scalar_gate":
            raise ValueError("pose_only_size_gate_sparse_r mode only supports architecture=pose_size_sparse_roll_scalar_gate.")
        if mode == "pose_only_size_gate_dir_xz" and architecture_arg != "frozen_pose_size_gate_direction_xz_residual":
            raise ValueError("pose_only_size_gate_dir_xz mode only supports architecture=frozen_pose_size_gate_direction_xz_residual.")
        if mode == "pose_only_size_gate_dir_z" and architecture_arg != "frozen_pose_size_gate_direction_z_residual":
            raise ValueError("pose_only_size_gate_dir_z mode only supports architecture=frozen_pose_size_gate_direction_z_residual.")
        if mode == "pose_only_size_gate_dir_zx_pr" and architecture_arg != "frozen_pose_size_gate_direction_zx_pr_residual":
            raise ValueError("pose_only_size_gate_dir_zx_pr mode only supports architecture=frozen_pose_size_gate_direction_zx_pr_residual.")
        if mode == "pose_only_size_gate_pose_z_identity_x" and architecture_arg != "frozen_pose_size_gate_pose_z_identity_x_residual":
            raise ValueError("pose_only_size_gate_pose_z_identity_x mode only supports architecture=frozen_pose_size_gate_pose_z_identity_x_residual.")
        if mode == "pose_only_size_gate_identity_x_only" and architecture_arg != "frozen_pose_size_gate_identity_x_only_residual":
            raise ValueError("pose_only_size_gate_identity_x_only mode only supports architecture=frozen_pose_size_gate_identity_x_only_residual.")
        if mode == "pose_only_size_gate_identity_scalar_gate" and architecture_arg != "frozen_pose_size_gate_identity_scalar_gate":
            raise ValueError("pose_only_size_gate_identity_scalar_gate mode only supports architecture=frozen_pose_size_gate_identity_scalar_gate.")
        if mode == "pose_only_size_gate_identity_yaw_gate" and architecture_arg != "frozen_pose_size_gate_identity_yaw_gate":
            raise ValueError("pose_only_size_gate_identity_yaw_gate mode only supports architecture=frozen_pose_size_gate_identity_yaw_gate.")
        if mode == "pose_only_size_gate_identity_yaw_bias" and architecture_arg != "frozen_pose_size_gate_identity_yaw_bias":
            raise ValueError("pose_only_size_gate_identity_yaw_bias mode only supports architecture=frozen_pose_size_gate_identity_yaw_bias.")
        if mode == "pose_only_size_gate_identity_yaw_roll_gate" and architecture_arg != "frozen_pose_size_gate_identity_yaw_roll_gate":
            raise ValueError("pose_only_size_gate_identity_yaw_roll_gate mode only supports architecture=frozen_pose_size_gate_identity_yaw_roll_gate.")
        if mode == "pose_only_size_gate_identity_experts" and architecture_arg != "frozen_pose_size_gate_identity_experts":
            raise ValueError("pose_only_size_gate_identity_experts mode only supports architecture=frozen_pose_size_gate_identity_experts.")
        if mode == "pose_only_size_gate_identity_yz_experts" and architecture_arg != "frozen_pose_size_gate_identity_yz_experts":
            raise ValueError("pose_only_size_gate_identity_yz_experts mode only supports architecture=frozen_pose_size_gate_identity_yz_experts.")
        if mode == "pose_only_size_gate_identity_film" and architecture_arg != "frozen_pose_size_gate_identity_film":
            raise ValueError("pose_only_size_gate_identity_film mode only supports architecture=frozen_pose_size_gate_identity_film.")
        if mode == "pose_only_size_gate_identity_film_yaw" and architecture_arg != "frozen_pose_size_gate_identity_film_yaw":
            raise ValueError("pose_only_size_gate_identity_film_yaw mode only supports architecture=frozen_pose_size_gate_identity_film_yaw.")
        if mode == "pose_only_pitch_gate" and architecture_arg != "pose_pitch_scalar_gate":
            raise ValueError("pose_only_pitch_gate mode only supports architecture=pose_pitch_scalar_gate.")
        if mode == "pose_only_pitch_gate_poly" and architecture_arg != "pose_pitch_quadratic_scalar_gate":
            raise ValueError("pose_only_pitch_gate_poly mode only supports architecture=pose_pitch_quadratic_scalar_gate.")
        if mode == "pose_only_pitch_gate_v2" and architecture_arg != "pose_pitch_vector_gate":
            raise ValueError("pose_only_pitch_gate_v2 mode only supports architecture=pose_pitch_vector_gate.")
        if mode == "pose_only_coupling_gate_py" and architecture_arg != "pose_pitch_yaw_scalar_gate":
            raise ValueError("pose_only_coupling_gate_py mode only supports architecture=pose_pitch_yaw_scalar_gate.")
        if mode == "pose_only_pitch_gate_aux_py" and architecture_arg != "frozen_pose_pitch_coupling_residual_gate":
            raise ValueError("pose_only_pitch_gate_aux_py mode only supports architecture=frozen_pose_pitch_coupling_residual_gate.")
        if mode == "pose_only_pitch_gate_aux_py_vec" and architecture_arg != "frozen_pose_pitch_coupling_vector_gate":
            raise ValueError("pose_only_pitch_gate_aux_py_vec mode only supports architecture=frozen_pose_pitch_coupling_vector_gate.")
        if mode == "pose_only_pitch_gate_aux_py_masked" and architecture_arg != "frozen_pose_pitch_coupling_residual_gate_masked":
            raise ValueError("pose_only_pitch_gate_aux_py_masked mode only supports architecture=frozen_pose_pitch_coupling_residual_gate_masked.")
        if mode == "pose_only_pitch_gate_aux_py_masked_vec" and architecture_arg != "frozen_pose_pitch_coupling_vector_gate_masked":
            raise ValueError("pose_only_pitch_gate_aux_py_masked_vec mode only supports architecture=frozen_pose_pitch_coupling_vector_gate_masked.")
        if mode == "pose_only_pitch_gate_aux_py_add" and architecture_arg != "frozen_pose_pitch_coupling_additive_residual":
            raise ValueError("pose_only_pitch_gate_aux_py_add mode only supports architecture=frozen_pose_pitch_coupling_additive_residual.")
        if mode == "pose_only_pitch_gate_aux_py_add_masked" and architecture_arg != "frozen_pose_pitch_coupling_additive_residual_masked":
            raise ValueError("pose_only_pitch_gate_aux_py_add_masked mode only supports architecture=frozen_pose_pitch_coupling_additive_residual_masked.")
        if mode == "identity_pose" and architecture_arg not in {"concat_mlp", "identity_gated"}:
            raise ValueError("identity_pose mode only supports concat_mlp or identity_gated.")
        if mode == "pose_identity_gate" and architecture_arg != "pose_identity_scalar_gate":
            raise ValueError("pose_identity_gate mode only supports architecture=pose_identity_scalar_gate.")
        if mode == "pose_identity_gate_idonly" and architecture_arg != "identity_only_scalar_gate":
            raise ValueError("pose_identity_gate_idonly mode only supports architecture=identity_only_scalar_gate.")
        if mode == "pose_identity_gate_idonly_3d" and architecture_arg != "identity_only_vector_gate":
            raise ValueError("pose_identity_gate_idonly_3d mode only supports architecture=identity_only_vector_gate.")
        if mode == "pose_only_v1_warm_identity_gate_3d" and architecture_arg != "frozen_pose_identity_vector_gate":
            raise ValueError("pose_only_v1_warm_identity_gate_3d mode only supports architecture=frozen_pose_identity_vector_gate.")
        return architecture_arg
    if mode == "identity_pose":
        return "identity_gated"
    if mode == "pose_only_pcr_cali":
        return "pose_conditioned_residual_field"
    if mode == "pose_only_pcr_cali_feature_aug":
        return "pose_conditioned_residual_field_feature_aug"
    if mode == "pose_only_pcr_cali_moe":
        return "pose_conditioned_residual_field_moe"
    if mode == "pose_only_pcr_cali_region_experts":
        return "frozen_pcrcali_signed_pitch_yaw_region_experts"
    if mode == "pose_only_lrpcrcali":
        return "pose_conditioned_residual_field_low_rank"
    if mode == "pose_only_pcr_cali_pose_gate":
        return "frozen_pose_conditioned_residual_scalar_gate"
    if mode == "pose_only_pcr_cali_feature_gate":
        return "frozen_feature_conditioned_residual_scalar_gate"
    if mode == "pose_only_pcr_cali_feature_suppress_gate":
        return "frozen_feature_conditioned_residual_suppress_gate"
    if mode == "pose_only_pcr_cali_tail":
        return "frozen_pose_conditioned_tail_residual"
    if mode == "pose_only_pcr_cali_tail_dir_z":
        return "frozen_pcrcali_tail_direction_z_residual"
    if mode == "pose_only_pcr_cali_tail_dir_xz":
        return "frozen_pcrcali_tail_direction_xz_residual"
    if mode == "pose_only_pcr_cali_signed_bias":
        return "frozen_pose_conditioned_signed_bias_residual"
    if mode == "pose_only_v1":
        return "pose_scalar_gate"
    if mode == "pose_only_size_base":
        return "pose_size_base"
    if mode == "pose_only_size_gate":
        return "pose_size_scalar_gate"
    if mode == "pose_only_size_gate_v2":
        return "pose_size_vector_gate"
    if mode == "pose_only_size_gate_trig":
        return "pose_size_trig_scalar_gate"
    if mode == "pose_only_size_gate_sparse":
        return "pose_size_sparse_scalar_gate"
    if mode == "pose_only_size_gate_sparse_r":
        return "pose_size_sparse_roll_scalar_gate"
    if mode == "pose_only_size_gate_dir_xz":
        return "frozen_pose_size_gate_direction_xz_residual"
    if mode == "pose_only_size_gate_dir_z":
        return "frozen_pose_size_gate_direction_z_residual"
    if mode == "pose_only_size_gate_dir_zx_pr":
        return "frozen_pose_size_gate_direction_zx_pr_residual"
    if mode == "pose_only_size_gate_pose_z_identity_x":
        return "frozen_pose_size_gate_pose_z_identity_x_residual"
    if mode == "pose_only_size_gate_identity_x_only":
        return "frozen_pose_size_gate_identity_x_only_residual"
    if mode == "pose_only_size_gate_identity_scalar_gate":
        return "frozen_pose_size_gate_identity_scalar_gate"
    if mode == "pose_only_size_gate_identity_yaw_gate":
        return "frozen_pose_size_gate_identity_yaw_gate"
    if mode == "pose_only_size_gate_identity_yaw_bias":
        return "frozen_pose_size_gate_identity_yaw_bias"
    if mode == "pose_only_size_gate_identity_yaw_roll_gate":
        return "frozen_pose_size_gate_identity_yaw_roll_gate"
    if mode == "pose_only_size_gate_identity_experts":
        return "frozen_pose_size_gate_identity_experts"
    if mode == "pose_only_size_gate_identity_yz_experts":
        return "frozen_pose_size_gate_identity_yz_experts"
    if mode == "pose_only_size_gate_identity_film":
        return "frozen_pose_size_gate_identity_film"
    if mode == "pose_only_size_gate_identity_film_yaw":
        return "frozen_pose_size_gate_identity_film_yaw"
    if mode == "pose_only_pitch_gate":
        return "pose_pitch_scalar_gate"
    if mode == "pose_only_pitch_gate_poly":
        return "pose_pitch_quadratic_scalar_gate"
    if mode == "pose_only_pitch_gate_v2":
        return "pose_pitch_vector_gate"
    if mode == "pose_only_coupling_gate_py":
        return "pose_pitch_yaw_scalar_gate"
    if mode == "pose_only_pitch_gate_aux_py":
        return "frozen_pose_pitch_coupling_residual_gate"
    if mode == "pose_only_pitch_gate_aux_py_vec":
        return "frozen_pose_pitch_coupling_vector_gate"
    if mode == "pose_only_pitch_gate_aux_py_masked":
        return "frozen_pose_pitch_coupling_residual_gate_masked"
    if mode == "pose_only_pitch_gate_aux_py_masked_vec":
        return "frozen_pose_pitch_coupling_vector_gate_masked"
    if mode == "pose_only_pitch_gate_aux_py_add":
        return "frozen_pose_pitch_coupling_additive_residual"
    if mode == "pose_only_pitch_gate_aux_py_add_masked":
        return "frozen_pose_pitch_coupling_additive_residual_masked"
    if mode == "pose_identity_gate":
        return "pose_identity_scalar_gate"
    if mode == "pose_identity_gate_idonly":
        return "identity_only_scalar_gate"
    if mode == "pose_identity_gate_idonly_3d":
        return "identity_only_vector_gate"
    if mode == "pose_only_v1_warm_identity_gate_3d":
        return "frozen_pose_identity_vector_gate"
    return "concat_mlp"


def _load_embeddings(path: str) -> dict[int, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        index = data["index"].astype(np.int64)
        embedding = data["embedding"].astype(np.float32)
    return {int(i): embedding[row] for row, i in enumerate(index)}


def _load_checkpoint(path: str, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def _load_rotation_array(df: pd.DataFrame, prefix: str) -> np.ndarray:
    columns = rotation_matrix_column_names(prefix)
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for {prefix}: {missing}")
    return df[columns].to_numpy(dtype=np.float32).reshape(-1, 3, 3)


class RotationCorrectionDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        *,
        mode: str,
        embeddings_path: str = "",
    ):
        self.df = pd.read_csv(csv_path).copy()
        self.mode = mode
        self.rotation_pred = _load_rotation_array(self.df, prefix="R_pred").astype(np.float32, copy=False)
        self.rotation_gt = _load_rotation_array(self.df, prefix="R_gt").astype(np.float32, copy=False)
        if "pitch_gt" not in self.df.columns:
            raise KeyError(f"Missing required column 'pitch_gt' in {csv_path}")
        self.pitch_gt = self.df["pitch_gt"].to_numpy(dtype=np.float32, copy=True)

        self.embedding = np.empty((len(self.df), 0), dtype=np.float32)
        if mode in {"identity_pose", "pose_identity_gate", "pose_identity_gate_idonly", "pose_identity_gate_idonly_3d", "pose_only_v1_warm_identity_gate_3d", "pose_only_pcr_cali_feature_aug", "pose_only_pcr_cali_feature_gate", "pose_only_pcr_cali_feature_suppress_gate", "pose_only_size_gate_pose_z_identity_x", "pose_only_size_gate_identity_x_only", "pose_only_size_gate_identity_scalar_gate", "pose_only_size_gate_identity_yaw_gate", "pose_only_size_gate_identity_yaw_bias", "pose_only_size_gate_identity_yaw_roll_gate", "pose_only_size_gate_identity_experts", "pose_only_size_gate_identity_yz_experts", "pose_only_size_gate_identity_film", "pose_only_size_gate_identity_film_yaw"}:
            if not embeddings_path:
                raise ValueError(f"{mode} mode requires embeddings_path.")
            embedding_by_index = _load_embeddings(embeddings_path)
            embedding_rows = []
            for row in self.df.itertuples(index=False):
                embedding = embedding_by_index.get(int(row.index))
                if embedding is None:
                    raise KeyError(f"Missing embedding for sample index={row.index} in {csv_path}")
                embedding_rows.append(embedding.astype(np.float32, copy=False))
            self.embedding = np.stack(embedding_rows, axis=0).astype(np.float32, copy=False)
        self.sample_weight = np.ones((len(self.df),), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.rotation_pred.shape[0])

    def __getitem__(self, index):
        return (
            torch.from_numpy(self.rotation_pred[index]),
            torch.from_numpy(self.rotation_gt[index]),
            torch.from_numpy(self.embedding[index]),
            torch.tensor(self.pitch_gt[index], dtype=torch.float32),
            torch.tensor(self.sample_weight[index], dtype=torch.float32),
        )


def _embedding_or_none(embedding: torch.Tensor) -> torch.Tensor | None:
    if embedding.ndim == 0 or embedding.shape[-1] == 0:
        return None
    return embedding


def _build_pitch_bin_weights(
    pitch_gt_deg: np.ndarray,
    *,
    bin_edges_deg: tuple[float, ...],
    gamma: float,
    alpha: float,
    wmin: float,
    wmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    abs_pitch = np.abs(pitch_gt_deg.astype(np.float64, copy=False))
    edges = np.asarray(bin_edges_deg, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("pitch bin edges must contain at least two values.")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("pitch bin edges must be strictly increasing.")

    bin_ids = np.digitize(abs_pitch, edges[1:-1], right=False).astype(np.int64, copy=False)
    counts = np.bincount(bin_ids, minlength=edges.size - 1).astype(np.float64, copy=False)
    mean_count = float(np.mean(counts))
    raw = np.power((mean_count + float(alpha)) / (counts + float(alpha)), float(gamma))
    raw = np.clip(raw, float(wmin), float(wmax))
    sample_weights = raw[bin_ids]
    sample_weights = sample_weights / max(np.mean(sample_weights), 1e-12)
    return sample_weights.astype(np.float32, copy=False), counts.astype(np.int64, copy=False)


def _apply_pitch_aux_yaw_roll_weights(
    base_weights: np.ndarray,
    *,
    pitch_gt_deg: np.ndarray,
    yaw_gt_deg: np.ndarray,
    roll_gt_deg: np.ndarray,
    threshold_deg: float,
    yaw_lambda: float,
    roll_lambda: float,
    aux_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    if yaw_lambda <= 0.0 and roll_lambda <= 0.0:
        aux_factor = np.ones_like(base_weights, dtype=np.float32)
        return base_weights.astype(np.float32, copy=False), aux_factor

    abs_pitch = np.abs(pitch_gt_deg.astype(np.float32, copy=False))
    abs_yaw = np.abs(yaw_gt_deg.astype(np.float32, copy=False))
    abs_roll = np.abs(roll_gt_deg.astype(np.float32, copy=False))
    active = abs_pitch >= float(threshold_deg)

    aux = 1.0 + (
        float(yaw_lambda) * (abs_yaw / 90.0) + float(roll_lambda) * (abs_roll / 90.0)
    ) * active.astype(np.float32, copy=False)
    aux = np.clip(aux, 1.0, float(aux_max)).astype(np.float32, copy=False)
    final_weights = base_weights.astype(np.float32, copy=False) * aux
    final_weights = final_weights / max(np.mean(final_weights), 1e-12)
    return final_weights.astype(np.float32, copy=False), aux


def _build_tail_mask(
    pitch_gt_deg: torch.Tensor,
    rotation_gt: torch.Tensor,
    *,
    tail_definition: str,
) -> torch.Tensor:
    pitch_abs = torch.abs(pitch_gt_deg)
    if tail_definition == "pitch30":
        return pitch_abs >= 30.0
    if tail_definition == "pitch45":
        return pitch_abs >= 45.0
    if tail_definition == "pitch30_yaw30orroll20":
        euler_rad = utils.compute_euler_angles_from_rotation_matrices(rotation_gt, use_gpu=rotation_gt.is_cuda)
        euler_deg = euler_rad * (180.0 / math.pi)
        yaw_abs = torch.abs(euler_deg[:, 1])
        roll_abs = torch.abs(euler_deg[:, 2])
        return (pitch_abs >= 30.0) & ((yaw_abs >= 30.0) | (roll_abs >= 20.0))
    raise ValueError(f"Unsupported tail_definition={tail_definition}")


def _compute_batch_metrics(
    model: torch.nn.Module,
    rotation_pred: torch.Tensor,
    rotation_gt: torch.Tensor,
    pitch_gt_deg: torch.Tensor,
    embedding: torch.Tensor | None,
    sample_weight: torch.Tensor | None,
    *,
    multiply_side: str,
    loss_mode: str,
    lambda_delta: float,
    alpha_mean_target: float,
    alpha_mean_reg_weight: float,
    moe_load_balance_weight: float,
    moe_entropy_reg_weight: float,
    moe_entropy_min_ratio: float,
    tail_definition: str,
    lambda_tail: float,
    tail_gate_bce_weight: float,
    harm_penalty_weight: float,
    harm_margin_deg: float,
) -> dict[str, torch.Tensor]:
    aux: dict[str, torch.Tensor] = {}
    if hasattr(model, "forward_with_aux"):
        delta_pred, aux = model.forward_with_aux(rotation_pred, embedding=embedding)
    else:
        delta_pred = model(rotation_pred, embedding=embedding)
    rotation_final, _ = apply_rotation_residual(rotation_pred, delta_pred, multiply_side=multiply_side)
    geodesic_rad = geodesic_distance_rad_loss(rotation_final, rotation_gt)
    if sample_weight is not None:
        sample_weight = sample_weight.to(device=geodesic_rad.device, dtype=geodesic_rad.dtype)
        geodesic_loss = (geodesic_rad * sample_weight).mean()
    else:
        geodesic_loss = geodesic_rad.mean()

    delta_loss = torch.zeros((), device=rotation_pred.device, dtype=rotation_pred.dtype)
    alpha_reg_loss = torch.zeros((), device=rotation_pred.device, dtype=rotation_pred.dtype)
    moe_lb_loss = torch.zeros((), device=rotation_pred.device, dtype=rotation_pred.dtype)
    moe_entropy_reg_loss = torch.zeros((), device=rotation_pred.device, dtype=rotation_pred.dtype)
    tail_geo_loss = torch.zeros((), device=rotation_pred.device, dtype=rotation_pred.dtype)
    tail_gate_bce_loss = torch.zeros((), device=rotation_pred.device, dtype=rotation_pred.dtype)
    tail_ratio = torch.zeros((), device=rotation_pred.device, dtype=rotation_pred.dtype)
    harm_penalty_loss = torch.zeros((), device=rotation_pred.device, dtype=rotation_pred.dtype)
    total_loss = geodesic_loss
    if loss_mode == "geodesic_plus_delta":
        delta_target = residual_rotvec_gt(rotation_gt, rotation_pred, multiply_side=multiply_side)
        delta_loss = F.smooth_l1_loss(delta_pred, delta_target)
        total_loss = geodesic_loss + float(lambda_delta) * delta_loss
    if float(alpha_mean_reg_weight) > 0.0 and "alpha" in aux:
        alpha_target = torch.full_like(aux["alpha"], float(alpha_mean_target))
        alpha_reg_loss = torch.mean((aux["alpha"] - alpha_target) ** 2)
        total_loss = total_loss + float(alpha_mean_reg_weight) * alpha_reg_loss
    if float(moe_load_balance_weight) > 0.0 and "gate_weights" in aux:
        gate_weights = aux["gate_weights"]
        mean_gate = gate_weights.mean(dim=0)
        target = torch.full_like(mean_gate, 1.0 / float(mean_gate.numel()))
        moe_lb_loss = torch.mean((mean_gate - target) ** 2)
        total_loss = total_loss + float(moe_load_balance_weight) * moe_lb_loss
    if float(moe_entropy_reg_weight) > 0.0 and "gate_weights" in aux:
        gate_weights = aux["gate_weights"]
        entropy = -(torch.clamp(gate_weights, min=1e-12) * torch.log(torch.clamp(gate_weights, min=1e-12))).sum(dim=-1)
        mean_entropy = entropy.mean()
        max_entropy = math.log(float(gate_weights.shape[-1]))
        entropy_floor = float(moe_entropy_min_ratio) * max_entropy
        moe_entropy_reg_loss = torch.relu(torch.tensor(entropy_floor, device=mean_entropy.device, dtype=mean_entropy.dtype) - mean_entropy) ** 2
        total_loss = total_loss + float(moe_entropy_reg_weight) * moe_entropy_reg_loss
    if float(lambda_tail) > 0.0:
        tail_mask = _build_tail_mask(pitch_gt_deg, rotation_gt, tail_definition=tail_definition)
        tail_ratio = tail_mask.to(dtype=rotation_pred.dtype).mean()
        if torch.any(tail_mask):
            tail_geo_loss = geodesic_rad[tail_mask].mean()
            total_loss = total_loss + float(lambda_tail) * tail_geo_loss
    gate_pred = None
    if "g_tail_soft" in aux:
        gate_pred = aux["g_tail_soft"]
    elif "g_skip" in aux:
        gate_pred = aux["g_skip"]
    if float(tail_gate_bce_weight) > 0.0 and gate_pred is not None:
        tail_mask = _build_tail_mask(pitch_gt_deg, rotation_gt, tail_definition=tail_definition)
        gate_target = tail_mask.to(dtype=rotation_pred.dtype).unsqueeze(-1)
        tail_gate_bce_loss = F.binary_cross_entropy(gate_pred, gate_target)
        total_loss = total_loss + float(tail_gate_bce_weight) * tail_gate_bce_loss
    if float(harm_penalty_weight) > 0.0:
        harm_reference_rotation = rotation_pred
        if "delta_base" in aux:
            with torch.no_grad():
                harm_reference_rotation, _ = apply_rotation_residual(rotation_pred, aux["delta_base"], multiply_side=multiply_side)
        baseline_geo_rad = geodesic_distance_rad_loss(harm_reference_rotation, rotation_gt)
        margin_rad = math.radians(float(harm_margin_deg))
        harm_penalty_loss = torch.relu(geodesic_rad - baseline_geo_rad - margin_rad).mean()
        total_loss = total_loss + float(harm_penalty_weight) * harm_penalty_loss

    return {
        "loss": total_loss,
        "geodesic_loss": geodesic_loss,
        "delta_loss": delta_loss,
        "alpha_reg_loss": alpha_reg_loss,
        "moe_lb_loss": moe_lb_loss,
        "moe_entropy_reg_loss": moe_entropy_reg_loss,
        "tail_geo_loss": tail_geo_loss,
        "tail_gate_bce_loss": tail_gate_bce_loss,
        "tail_ratio": tail_ratio,
        "harm_penalty_loss": harm_penalty_loss,
        "geodesic_deg_mean": geodesic_rad.mean() * (180.0 / math.pi),
    }


def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    multiply_side: str,
    loss_mode: str,
    lambda_delta: float,
    alpha_mean_target: float,
    alpha_mean_reg_weight: float,
    moe_load_balance_weight: float,
    moe_entropy_reg_weight: float,
    moe_entropy_min_ratio: float,
    tail_definition: str,
    lambda_tail: float,
    tail_gate_bce_weight: float,
    harm_penalty_weight: float,
    harm_margin_deg: float,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_geo_deg = 0.0
    total_delta_loss = 0.0
    total_moe_lb_loss = 0.0
    total_moe_entropy_reg_loss = 0.0
    total_tail_geo_loss = 0.0
    total_tail_gate_bce_loss = 0.0
    total_tail_ratio = 0.0
    total_harm_penalty_loss = 0.0
    seen = 0

    with torch.no_grad():
        for rotation_pred, rotation_gt, embedding, _pitch_gt, _sample_weight in loader:
            rotation_pred = rotation_pred.to(device)
            rotation_gt = rotation_gt.to(device)
            pitch_gt = _pitch_gt.to(device)
            embedding_input = _embedding_or_none(embedding)
            if embedding_input is not None:
                embedding_input = embedding_input.to(device)

            batch_metrics = _compute_batch_metrics(
                model,
                rotation_pred,
                rotation_gt,
                pitch_gt,
                embedding_input,
                None,
                multiply_side=multiply_side,
                loss_mode=loss_mode,
                lambda_delta=lambda_delta,
                alpha_mean_target=alpha_mean_target,
                alpha_mean_reg_weight=alpha_mean_reg_weight,
                moe_load_balance_weight=moe_load_balance_weight,
                moe_entropy_reg_weight=moe_entropy_reg_weight,
                moe_entropy_min_ratio=moe_entropy_min_ratio,
                tail_definition=tail_definition,
                lambda_tail=lambda_tail,
                tail_gate_bce_weight=tail_gate_bce_weight,
                harm_penalty_weight=harm_penalty_weight,
                harm_margin_deg=harm_margin_deg,
            )
            batch_size = int(rotation_pred.shape[0])
            total_loss += float(batch_metrics["loss"].item()) * batch_size
            total_geo_deg += float(batch_metrics["geodesic_deg_mean"].item()) * batch_size
            total_delta_loss += float(batch_metrics["delta_loss"].item()) * batch_size
            total_moe_lb_loss += float(batch_metrics["moe_lb_loss"].item()) * batch_size
            total_moe_entropy_reg_loss += float(batch_metrics["moe_entropy_reg_loss"].item()) * batch_size
            total_tail_geo_loss += float(batch_metrics["tail_geo_loss"].item()) * batch_size
            total_tail_gate_bce_loss += float(batch_metrics["tail_gate_bce_loss"].item()) * batch_size
            total_tail_ratio += float(batch_metrics["tail_ratio"].item()) * batch_size
            total_harm_penalty_loss += float(batch_metrics["harm_penalty_loss"].item()) * batch_size
            seen += batch_size

    if seen == 0:
        raise ValueError("Validation loader is empty.")

    return {
        "loss": total_loss / seen,
        "geodesic_deg": total_geo_deg / seen,
        "delta_loss": total_delta_loss / seen,
        "moe_lb_loss": total_moe_lb_loss / seen,
        "moe_entropy_reg_loss": total_moe_entropy_reg_loss / seen,
        "tail_geo_loss": total_tail_geo_loss / seen,
        "tail_gate_bce_loss": total_tail_gate_bce_loss / seen,
        "tail_ratio": total_tail_ratio / seen,
        "harm_penalty_loss": total_harm_penalty_loss / seen,
    }


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    out_dir = ensure_dir(args.out_dir)

    architecture = _resolve_architecture(args.mode, args.architecture)
    hidden_dims = _parse_hidden_dims(args.hidden_dims)
    pose_hidden_dims = _parse_hidden_dims(args.pose_hidden_dims)
    gate_hidden_dims = _parse_hidden_dims(args.gate_hidden_dims)
    normalize_identity_embedding = not bool(args.disable_embedding_normalization)
    base_checkpoint = None
    base_mode = ""
    base_model_config = None
    if args.mode in {"pose_only_v1_warm_identity_gate_3d", "pose_only_pcr_cali_pose_gate", "pose_only_pcr_cali_feature_gate", "pose_only_pcr_cali_feature_suppress_gate", "pose_only_pcr_cali_tail", "pose_only_pcr_cali_tail_dir_z", "pose_only_pcr_cali_tail_dir_xz", "pose_only_pcr_cali_signed_bias", "pose_only_pcr_cali_region_experts", "pose_only_pitch_gate_aux_py", "pose_only_pitch_gate_aux_py_vec", "pose_only_pitch_gate_aux_py_masked", "pose_only_pitch_gate_aux_py_masked_vec", "pose_only_pitch_gate_aux_py_add", "pose_only_pitch_gate_aux_py_add_masked", "pose_only_size_gate_dir_xz", "pose_only_size_gate_dir_z", "pose_only_size_gate_dir_zx_pr", "pose_only_size_gate_pose_z_identity_x", "pose_only_size_gate_identity_x_only", "pose_only_size_gate_identity_scalar_gate", "pose_only_size_gate_identity_yaw_gate", "pose_only_size_gate_identity_yaw_bias", "pose_only_size_gate_identity_yaw_roll_gate", "pose_only_size_gate_identity_experts", "pose_only_size_gate_identity_yz_experts", "pose_only_size_gate_identity_film", "pose_only_size_gate_identity_film_yaw"}:
        if not args.base_ckpt:
            raise ValueError(f"{args.mode} mode requires --base-ckpt.")
        base_checkpoint = _load_checkpoint(args.base_ckpt, device)
        base_mode = str(base_checkpoint["mode"])
        base_model_config = dict(base_checkpoint["config"])
        if args.mode in {"pose_only_pcr_cali_pose_gate", "pose_only_pcr_cali_feature_gate", "pose_only_pcr_cali_feature_suppress_gate"} and base_mode != "pose_only_pcr_cali":
            raise ValueError("pose_only_pcr_cali gate ablations require a pose_only_pcr_cali base checkpoint.")
        if args.mode == "pose_only_pcr_cali_tail" and base_mode != "pose_only_pcr_cali":
            raise ValueError("pose_only_pcr_cali_tail requires a pose_only_pcr_cali base checkpoint.")
        if args.mode in {"pose_only_pcr_cali_tail_dir_z", "pose_only_pcr_cali_tail_dir_xz"} and base_mode != "pose_only_pcr_cali":
            raise ValueError("pose_only_pcr_cali_tail_dir_* requires a pose_only_pcr_cali base checkpoint.")
        if args.mode == "pose_only_pcr_cali_signed_bias" and base_mode != "pose_only_pcr_cali":
            raise ValueError("pose_only_pcr_cali_signed_bias requires a pose_only_pcr_cali base checkpoint.")
        if args.mode == "pose_only_pcr_cali_region_experts" and base_mode != "pose_only_pcr_cali":
            raise ValueError("pose_only_pcr_cali_region_experts requires a pose_only_pcr_cali base checkpoint.")
        if args.mode in {"pose_only_pitch_gate_aux_py", "pose_only_pitch_gate_aux_py_vec", "pose_only_pitch_gate_aux_py_masked", "pose_only_pitch_gate_aux_py_masked_vec", "pose_only_pitch_gate_aux_py_add", "pose_only_pitch_gate_aux_py_add_masked"} and base_mode != "pose_only_pitch_gate":
            raise ValueError("pose_only_pitch_gate_aux_py requires a pose_only_pitch_gate base checkpoint.")
        if args.mode in {"pose_only_size_gate_dir_xz", "pose_only_size_gate_dir_z", "pose_only_size_gate_dir_zx_pr", "pose_only_size_gate_pose_z_identity_x", "pose_only_size_gate_identity_x_only", "pose_only_size_gate_identity_scalar_gate", "pose_only_size_gate_identity_yaw_gate", "pose_only_size_gate_identity_yaw_bias", "pose_only_size_gate_identity_yaw_roll_gate", "pose_only_size_gate_identity_experts", "pose_only_size_gate_identity_yz_experts", "pose_only_size_gate_identity_film", "pose_only_size_gate_identity_film_yaw"} and base_mode != "pose_only_size_gate":
            raise ValueError("pose_only_size_gate direction ablations require a pose_only_size_gate base checkpoint.")

    train_ds = RotationCorrectionDataset(
        args.train_csv,
        mode=args.mode,
        embeddings_path=args.train_embeddings,
    )
    val_ds = RotationCorrectionDataset(
        args.val_csv,
        mode=args.mode,
        embeddings_path=args.val_embeddings,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    pitch_weight_summary = None
    if args.pitch_balanced_loss:
        pitch_bin_edges = _parse_float_list(args.pitch_bin_edges)
        sample_weights, bin_counts = _build_pitch_bin_weights(
            train_ds.pitch_gt,
            bin_edges_deg=pitch_bin_edges,
            gamma=float(args.pitch_balance_gamma),
            alpha=float(args.pitch_balance_alpha),
            wmin=float(args.pitch_balance_wmin),
            wmax=float(args.pitch_balance_wmax),
        )
        sample_weights, aux_factor = _apply_pitch_aux_yaw_roll_weights(
            sample_weights,
            pitch_gt_deg=train_ds.pitch_gt,
            yaw_gt_deg=train_ds.df["yaw_gt"].to_numpy(dtype=np.float32, copy=False),
            roll_gt_deg=train_ds.df["roll_gt"].to_numpy(dtype=np.float32, copy=False),
            threshold_deg=float(args.pitch_balance_aux_threshold_deg),
            yaw_lambda=float(args.pitch_balance_aux_yaw_lambda),
            roll_lambda=float(args.pitch_balance_aux_roll_lambda),
            aux_max=float(args.pitch_balance_aux_max),
        )
        train_ds.sample_weight = sample_weights
        pitch_weight_summary = {
            "pitch_bin_edges_deg": list(pitch_bin_edges),
            "pitch_bin_counts": [int(v) for v in bin_counts.tolist()],
            "pitch_balance_gamma": float(args.pitch_balance_gamma),
            "pitch_balance_alpha": float(args.pitch_balance_alpha),
            "pitch_balance_wmin": float(args.pitch_balance_wmin),
            "pitch_balance_wmax": float(args.pitch_balance_wmax),
            "pitch_balance_aux_threshold_deg": float(args.pitch_balance_aux_threshold_deg),
            "pitch_balance_aux_yaw_lambda": float(args.pitch_balance_aux_yaw_lambda),
            "pitch_balance_aux_roll_lambda": float(args.pitch_balance_aux_roll_lambda),
            "pitch_balance_aux_max": float(args.pitch_balance_aux_max),
            "aux_factor_mean": float(np.mean(aux_factor)),
            "aux_factor_std": float(np.std(aux_factor)),
            "aux_factor_min": float(np.min(aux_factor)),
            "aux_factor_max": float(np.max(aux_factor)),
            "sample_weight_mean": float(np.mean(sample_weights)),
            "sample_weight_std": float(np.std(sample_weights)),
            "sample_weight_min": float(np.min(sample_weights)),
            "sample_weight_max": float(np.max(sample_weights)),
        }
        print("pitch-balanced loss enabled")
        print(f"pitch bin edges: {pitch_weight_summary['pitch_bin_edges_deg']}")
        print(f"pitch bin counts: {pitch_weight_summary['pitch_bin_counts']}")
        print(
            "aux factor stats: "
            f"mean={pitch_weight_summary['aux_factor_mean']:.4f} "
            f"std={pitch_weight_summary['aux_factor_std']:.4f} "
            f"min={pitch_weight_summary['aux_factor_min']:.4f} "
            f"max={pitch_weight_summary['aux_factor_max']:.4f}"
        )
        print(
            "sample weight stats: "
            f"mean={pitch_weight_summary['sample_weight_mean']:.4f} "
            f"std={pitch_weight_summary['sample_weight_std']:.4f} "
            f"min={pitch_weight_summary['sample_weight_min']:.4f} "
            f"max={pitch_weight_summary['sample_weight_max']:.4f}"
        )

    embedding_dim = int(train_ds.embedding.shape[1]) if train_ds.embedding.ndim == 2 else 0
    config = RotationResidualMLPConfig(
        input_dim={"pose": 3, "periodic": 9, "full": 12}[args.pose_feature_variant] + embedding_dim,
        hidden_dims=hidden_dims,
        dropout=float(args.dropout),
        max_delta_deg=float(args.max_delta_deg),
        normalize_identity_embedding=normalize_identity_embedding,
        architecture=architecture,
        identity_input_dim=embedding_dim if embedding_dim > 0 else 512,
        identity_proj_dim=int(args.identity_proj_dim),
        pose_hidden_dims=pose_hidden_dims,
        gate_hidden_dims=gate_hidden_dims,
        identity_drop_prob=float(args.identity_drop_prob),
        gate_bias_init=float(args.gate_bias_init),
        gate_residual_range=float(args.gate_residual_range),
        film_modulation_scale=float(args.film_modulation_scale),
        gate_mask_pitch_threshold_deg=float(args.gate_mask_pitch_threshold_deg),
        gate_mask_slope=float(args.gate_mask_slope),
        low_rank_dim=int(args.low_rank_dim),
        low_rank_use_bias=bool(args.low_rank_use_bias),
        num_experts=int(args.num_experts),
        tail_max_delta_deg=float(args.tail_max_delta_deg),
        tail_definition=str(args.tail_definition),
        tail_hard_mask=bool(args.tail_hard_mask),
        harm_margin_deg=float(args.harm_margin_deg),
        base_mode=base_mode,
        base_model_config=base_model_config,
        pose_feature_variant=args.pose_feature_variant,
    )
    model = build_rotation_residual_model(args.mode, config).to(device)
    if args.mode in {"pose_only_v1_warm_identity_gate_3d", "pose_only_pcr_cali_pose_gate", "pose_only_pcr_cali_feature_gate", "pose_only_pcr_cali_feature_suppress_gate", "pose_only_pcr_cali_tail", "pose_only_pcr_cali_tail_dir_z", "pose_only_pcr_cali_tail_dir_xz", "pose_only_pcr_cali_signed_bias", "pose_only_pcr_cali_region_experts", "pose_only_pitch_gate_aux_py", "pose_only_pitch_gate_aux_py_vec", "pose_only_pitch_gate_aux_py_masked", "pose_only_pitch_gate_aux_py_masked_vec", "pose_only_pitch_gate_aux_py_add", "pose_only_pitch_gate_aux_py_add_masked", "pose_only_size_gate_dir_xz", "pose_only_size_gate_dir_z", "pose_only_size_gate_dir_zx_pr", "pose_only_size_gate_pose_z_identity_x", "pose_only_size_gate_identity_x_only", "pose_only_size_gate_identity_scalar_gate", "pose_only_size_gate_identity_yaw_gate", "pose_only_size_gate_identity_yaw_bias", "pose_only_size_gate_identity_yaw_roll_gate", "pose_only_size_gate_identity_experts", "pose_only_size_gate_identity_yz_experts", "pose_only_size_gate_identity_film", "pose_only_size_gate_identity_film_yaw"}:
        model.base_model.load_state_dict(base_checkpoint["state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_geodesic_deg = float("inf")
    best_path = out_dir / "best.pt"
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_geo_deg = 0.0
        total_delta_loss = 0.0
        total_moe_lb_loss = 0.0
        total_moe_entropy_reg_loss = 0.0
        total_tail_geo_loss = 0.0
        total_tail_gate_bce_loss = 0.0
        total_harm_penalty_loss = 0.0
        seen = 0

        for rotation_pred, rotation_gt, embedding, _pitch_gt, sample_weight in train_loader:
            rotation_pred = rotation_pred.to(device)
            rotation_gt = rotation_gt.to(device)
            pitch_gt = _pitch_gt.to(device)
            embedding_input = _embedding_or_none(embedding)
            if embedding_input is not None:
                embedding_input = embedding_input.to(device)
            sample_weight_input = sample_weight.to(device) if args.pitch_balanced_loss else None

            batch_metrics = _compute_batch_metrics(
                model,
                rotation_pred,
                rotation_gt,
                pitch_gt,
                embedding_input,
                sample_weight_input,
                multiply_side=args.multiply_side,
                loss_mode=args.loss_mode,
                lambda_delta=args.lambda_delta,
                alpha_mean_target=args.alpha_mean_target,
                alpha_mean_reg_weight=args.alpha_mean_reg_weight,
                moe_load_balance_weight=args.moe_load_balance_weight,
                moe_entropy_reg_weight=args.moe_entropy_reg_weight,
                moe_entropy_min_ratio=args.moe_entropy_min_ratio,
                tail_definition=args.tail_definition,
                lambda_tail=args.lambda_tail,
                tail_gate_bce_weight=args.tail_gate_bce_weight,
                harm_penalty_weight=args.harm_penalty_weight,
                harm_margin_deg=args.harm_margin_deg,
            )

            if not torch.isfinite(batch_metrics["loss"]):
                raise RuntimeError(f"Non-finite training loss at epoch={epoch} batch_size={int(rotation_pred.shape[0])}")

            optimizer.zero_grad()
            batch_metrics["loss"].backward()
            optimizer.step()

            batch_size = int(rotation_pred.shape[0])
            total_loss += float(batch_metrics["loss"].item()) * batch_size
            total_geo_deg += float(batch_metrics["geodesic_deg_mean"].item()) * batch_size
            total_delta_loss += float(batch_metrics["delta_loss"].item()) * batch_size
            total_moe_lb_loss += float(batch_metrics["moe_lb_loss"].item()) * batch_size
            total_moe_entropy_reg_loss += float(batch_metrics["moe_entropy_reg_loss"].item()) * batch_size
            total_tail_geo_loss += float(batch_metrics["tail_geo_loss"].item()) * batch_size
            total_tail_gate_bce_loss += float(batch_metrics["tail_gate_bce_loss"].item()) * batch_size
            total_harm_penalty_loss += float(batch_metrics["harm_penalty_loss"].item()) * batch_size
            seen += batch_size

        train_loss = total_loss / max(1, seen)
        train_geo_deg = total_geo_deg / max(1, seen)
        train_delta_loss = total_delta_loss / max(1, seen)
        train_moe_lb_loss = total_moe_lb_loss / max(1, seen)
        train_moe_entropy_reg_loss = total_moe_entropy_reg_loss / max(1, seen)
        val_metrics = _evaluate(
            model,
            val_loader,
            device,
            multiply_side=args.multiply_side,
            loss_mode=args.loss_mode,
            lambda_delta=args.lambda_delta,
            alpha_mean_target=args.alpha_mean_target,
            alpha_mean_reg_weight=args.alpha_mean_reg_weight,
            moe_load_balance_weight=args.moe_load_balance_weight,
            moe_entropy_reg_weight=args.moe_entropy_reg_weight,
            moe_entropy_min_ratio=args.moe_entropy_min_ratio,
            tail_definition=args.tail_definition,
            lambda_tail=args.lambda_tail,
            tail_gate_bce_weight=args.tail_gate_bce_weight,
            harm_penalty_weight=args.harm_penalty_weight,
            harm_margin_deg=args.harm_margin_deg,
        )
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_geodesic_deg": train_geo_deg,
                "train_delta_loss": train_delta_loss,
                "train_moe_lb_loss": train_moe_lb_loss,
                "train_moe_entropy_reg_loss": train_moe_entropy_reg_loss,
                "train_tail_geo_loss": float(total_tail_geo_loss / max(1, seen)),
                "train_tail_gate_bce_loss": float(total_tail_gate_bce_loss / max(1, seen)),
                "train_harm_penalty_loss": float(total_harm_penalty_loss / max(1, seen)),
                "val_loss": val_metrics["loss"],
                "val_geodesic_deg": val_metrics["geodesic_deg"],
                "val_delta_loss": val_metrics["delta_loss"],
                "val_moe_lb_loss": val_metrics["moe_lb_loss"],
                "val_moe_entropy_reg_loss": val_metrics["moe_entropy_reg_loss"],
                "val_tail_geo_loss": val_metrics["tail_geo_loss"],
                "val_tail_gate_bce_loss": val_metrics["tail_gate_bce_loss"],
                "val_tail_ratio": val_metrics["tail_ratio"],
                "val_harm_penalty_loss": val_metrics["harm_penalty_loss"],
            }
        )
        print(
            f"epoch={epoch} "
            f"train_loss={train_loss:.5f} train_geo_deg={train_geo_deg:.4f} "
            f"val_loss={val_metrics['loss']:.5f} val_geo_deg={val_metrics['geodesic_deg']:.4f}"
        )

        if val_metrics["geodesic_deg"] < best_val_geodesic_deg:
            best_val_geodesic_deg = val_metrics["geodesic_deg"]
            torch.save(
                {
                    "mode": args.mode,
                    "multiply_side": args.multiply_side,
                    "loss_mode": args.loss_mode,
                    "lambda_delta": float(args.lambda_delta),
                    "moe_load_balance_weight": float(args.moe_load_balance_weight),
                    "moe_entropy_reg_weight": float(args.moe_entropy_reg_weight),
                    "moe_entropy_min_ratio": float(args.moe_entropy_min_ratio),
                    "tail_gate_bce_weight": float(args.tail_gate_bce_weight),
                    "harm_penalty_weight": float(args.harm_penalty_weight),
                    "harm_margin_deg": float(args.harm_margin_deg),
                    "config": {
                        "input_dim": config.input_dim,
                        "hidden_dims": list(config.hidden_dims),
                        "dropout": config.dropout,
                        "max_delta_deg": config.max_delta_deg,
                        "normalize_identity_embedding": config.normalize_identity_embedding,
                        "architecture": config.architecture,
                        "identity_input_dim": config.identity_input_dim,
                        "identity_proj_dim": config.identity_proj_dim,
                        "pose_hidden_dims": list(config.pose_hidden_dims),
                        "gate_hidden_dims": list(config.gate_hidden_dims),
                        "identity_drop_prob": config.identity_drop_prob,
                        "gate_bias_init": config.gate_bias_init,
                        "gate_residual_range": config.gate_residual_range,
                        "film_modulation_scale": config.film_modulation_scale,
                        "gate_mask_pitch_threshold_deg": config.gate_mask_pitch_threshold_deg,
                        "gate_mask_slope": config.gate_mask_slope,
                        "low_rank_dim": config.low_rank_dim,
                        "low_rank_use_bias": config.low_rank_use_bias,
                        "num_experts": config.num_experts,
                        "tail_max_delta_deg": config.tail_max_delta_deg,
                        "tail_definition": config.tail_definition,
                        "tail_hard_mask": config.tail_hard_mask,
                        "harm_margin_deg": config.harm_margin_deg,
                        "pitch_weight_summary": pitch_weight_summary,
                        "base_mode": config.base_mode,
                        "base_model_config": config.base_model_config,
                        "pose_feature_variant": config.pose_feature_variant,
                    },
                    "state_dict": model.state_dict(),
                    "best_val_geodesic_deg": best_val_geodesic_deg,
                },
                best_path,
            )

    pd.DataFrame(history_rows).to_csv(out_dir / "train_log.csv", index=False)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "mode": args.mode,
                "architecture": architecture,
                "train_csv": args.train_csv,
                "val_csv": args.val_csv,
                "train_embeddings": args.train_embeddings,
                "val_embeddings": args.val_embeddings,
                "epochs": args.epochs,
                "seed": args.seed,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "hidden_dims": list(hidden_dims),
                "pose_hidden_dims": list(pose_hidden_dims),
                "gate_hidden_dims": list(gate_hidden_dims),
                "gate_bias_init": args.gate_bias_init,
                "dropout": args.dropout,
                "identity_proj_dim": args.identity_proj_dim,
                "identity_drop_prob": args.identity_drop_prob,
                "max_delta_deg": args.max_delta_deg,
                "gate_residual_range": args.gate_residual_range,
                "film_modulation_scale": args.film_modulation_scale,
                "gate_mask_pitch_threshold_deg": args.gate_mask_pitch_threshold_deg,
                "gate_mask_slope": args.gate_mask_slope,
                "low_rank_dim": args.low_rank_dim,
                "low_rank_use_bias": bool(args.low_rank_use_bias),
                "num_experts": args.num_experts,
                "tail_max_delta_deg": args.tail_max_delta_deg,
                "pitch_balanced_loss": bool(args.pitch_balanced_loss),
                "tail_definition": args.tail_definition,
                "lambda_tail": args.lambda_tail,
                "tail_gate_bce_weight": args.tail_gate_bce_weight,
                "tail_hard_mask": bool(args.tail_hard_mask),
                "pitch_bin_edges": args.pitch_bin_edges,
                "pitch_balance_gamma": args.pitch_balance_gamma,
                "pitch_balance_alpha": args.pitch_balance_alpha,
                "pitch_balance_wmin": args.pitch_balance_wmin,
                "pitch_balance_wmax": args.pitch_balance_wmax,
                "pitch_balance_aux_threshold_deg": args.pitch_balance_aux_threshold_deg,
                "pitch_balance_aux_yaw_lambda": args.pitch_balance_aux_yaw_lambda,
                "pitch_balance_aux_roll_lambda": args.pitch_balance_aux_roll_lambda,
                "pitch_balance_aux_max": args.pitch_balance_aux_max,
                "pitch_weight_summary": pitch_weight_summary,
                "base_ckpt": args.base_ckpt,
                "base_mode": base_mode,
                "multiply_side": args.multiply_side,
                "pose_feature_variant": args.pose_feature_variant,
                "loss_mode": args.loss_mode,
                "lambda_delta": args.lambda_delta,
                "moe_load_balance_weight": args.moe_load_balance_weight,
                "moe_entropy_reg_weight": args.moe_entropy_reg_weight,
                "moe_entropy_min_ratio": args.moe_entropy_min_ratio,
                "harm_penalty_weight": args.harm_penalty_weight,
                "harm_margin_deg": args.harm_margin_deg,
                "normalize_identity_embedding": normalize_identity_embedding,
                "best_val_geodesic_deg": best_val_geodesic_deg,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Saved best checkpoint to {best_path}")


if __name__ == "__main__":
    main()
