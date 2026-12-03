from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from rotation_correction.src.so3 import apply_rotation_residual, residual_rotvec_gt


@dataclass
class RotationResidualMLPConfig:
    input_dim: int
    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.0
    max_delta_deg: float = 20.0
    normalize_identity_embedding: bool = True
    architecture: str = "concat_mlp"
    identity_input_dim: int = 512
    identity_proj_dim: int = 32
    pose_hidden_dims: tuple[int, ...] = (32, 32)
    gate_hidden_dims: tuple[int, ...] = (32,)
    identity_drop_prob: float = 0.0
    gate_bias_init: float = -1.5
    gate_residual_range: float = 0.2
    film_modulation_scale: float = 0.1
    gate_mask_pitch_threshold_deg: float = 30.0
    gate_mask_slope: float = 10.0
    low_rank_dim: int = 4
    low_rank_use_bias: bool = False
    num_experts: int = 4
    tail_max_delta_deg: float = 8.0
    tail_definition: str = "pitch30"
    tail_hard_mask: bool = False
    harm_margin_deg: float = 0.0
    base_mode: str = ""
    base_model_config: dict | None = None
    # Pose-conditioned PCR-Cali input ablation: pose (3), periodic (9), or full (12).
    pose_feature_variant: str = "full"


def _as_hidden_dims(value, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    return default


def rotation_residual_config_from_dict(config_dict: dict) -> RotationResidualMLPConfig:
    return RotationResidualMLPConfig(
        input_dim=int(config_dict["input_dim"]),
        hidden_dims=_as_hidden_dims(config_dict.get("hidden_dims"), (128, 64)),
        dropout=float(config_dict.get("dropout", 0.0)),
        max_delta_deg=float(config_dict.get("max_delta_deg", 20.0)),
        normalize_identity_embedding=bool(config_dict.get("normalize_identity_embedding", True)),
        architecture=str(config_dict.get("architecture", "concat_mlp")),
        identity_input_dim=int(config_dict.get("identity_input_dim", 512)),
        identity_proj_dim=int(config_dict.get("identity_proj_dim", 32)),
        pose_hidden_dims=_as_hidden_dims(config_dict.get("pose_hidden_dims"), (32, 32)),
        gate_hidden_dims=_as_hidden_dims(config_dict.get("gate_hidden_dims"), (32,)),
        identity_drop_prob=float(config_dict.get("identity_drop_prob", 0.0)),
        gate_bias_init=float(config_dict.get("gate_bias_init", -1.5)),
        gate_residual_range=float(config_dict.get("gate_residual_range", 0.2)),
        film_modulation_scale=float(config_dict.get("film_modulation_scale", 0.1)),
        gate_mask_pitch_threshold_deg=float(config_dict.get("gate_mask_pitch_threshold_deg", 30.0)),
        gate_mask_slope=float(config_dict.get("gate_mask_slope", 10.0)),
        low_rank_dim=int(config_dict.get("low_rank_dim", 4)),
        low_rank_use_bias=bool(config_dict.get("low_rank_use_bias", False)),
        num_experts=int(config_dict.get("num_experts", 4)),
        tail_max_delta_deg=float(config_dict.get("tail_max_delta_deg", 8.0)),
        tail_definition=str(config_dict.get("tail_definition", "pitch30")),
        tail_hard_mask=bool(config_dict.get("tail_hard_mask", False)),
        harm_margin_deg=float(config_dict.get("harm_margin_deg", 0.0)),
        base_mode=str(config_dict.get("base_mode", "")),
        base_model_config=config_dict.get("base_model_config"),
        pose_feature_variant=str(config_dict.get("pose_feature_variant", "full")),
    )


def flatten_rotation_matrix(rotation_matrix: torch.Tensor) -> torch.Tensor:
    if rotation_matrix.shape[-2:] != (3, 3):
        raise ValueError(
            f"rotation_matrix must have trailing shape (3, 3), got shape={tuple(rotation_matrix.shape)}"
        )
    return rotation_matrix.reshape(rotation_matrix.shape[:-2] + (9,))


def rotation_matrix_to_euler_xyz(rotation_matrix: torch.Tensor) -> torch.Tensor:
    if rotation_matrix.shape[-2:] != (3, 3):
        raise ValueError(
            f"rotation_matrix must have trailing shape (3, 3), got shape={tuple(rotation_matrix.shape)}"
        )

    r = rotation_matrix
    sy = torch.sqrt(torch.clamp(r[..., 0, 0] * r[..., 0, 0] + r[..., 1, 0] * r[..., 1, 0], min=1e-12))
    singular = sy < 1e-6

    x = torch.atan2(r[..., 2, 1], r[..., 2, 2])
    y = torch.atan2(-r[..., 2, 0], sy)
    z = torch.atan2(r[..., 1, 0], r[..., 0, 0])

    xs = torch.atan2(-r[..., 1, 2], r[..., 1, 1])
    ys = torch.atan2(-r[..., 2, 0], sy)
    zs = torch.zeros_like(z)

    out_x = torch.where(singular, xs, x)
    out_y = torch.where(singular, ys, y)
    out_z = torch.where(singular, zs, z)
    return torch.stack([out_x, out_y, out_z], dim=-1)


def l2_normalize_embedding(embedding: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    if embedding.ndim < 2:
        raise ValueError(f"embedding must be at least 2D, got shape={tuple(embedding.shape)}")
    norm = torch.linalg.norm(embedding, dim=-1, keepdim=True)
    return embedding / torch.clamp(norm, min=eps)


def build_correction_features(
    rotation_pred: torch.Tensor,
    *,
    embedding: torch.Tensor | None = None,
    normalize_identity_embedding: bool = True,
) -> torch.Tensor:
    pose_features = flatten_rotation_matrix(rotation_pred)
    if embedding is None:
        return pose_features
    if embedding.shape[:-1] != pose_features.shape[:-1]:
        raise ValueError(
            "embedding and rotation_pred batch shapes must match, "
            f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_features.shape[:-1])}"
        )
    if normalize_identity_embedding:
        embedding = l2_normalize_embedding(embedding)
    return torch.cat([embedding, pose_features], dim=-1)


def _make_encoder(input_dim: int, hidden_dims: tuple[int, ...], dropout: float) -> tuple[nn.Module, int]:
    if not hidden_dims:
        return nn.Identity(), input_dim

    layers = []
    in_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        in_dim = hidden_dim
    return nn.Sequential(*layers), in_dim


def _make_mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int, dropout: float) -> nn.Sequential:
    layers = []
    in_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)


def _pitch_scalar_gate_features(rotation_pred: torch.Tensor) -> torch.Tensor:
    pitch = rotation_matrix_to_euler_xyz(rotation_pred)[..., 0:1]
    return torch.cat(
        [
            pitch / math.pi,
            torch.abs(pitch) / math.pi,
            torch.sin(pitch),
            torch.cos(pitch),
        ],
        dim=-1,
    )


def _pitch_quadratic_gate_features(rotation_pred: torch.Tensor) -> torch.Tensor:
    pitch = rotation_matrix_to_euler_xyz(rotation_pred)[..., 0:1]
    pitch_abs_norm = torch.abs(pitch) / math.pi
    return torch.cat(
        [
            pitch_abs_norm,
            pitch_abs_norm * pitch_abs_norm,
            torch.sin(pitch),
            torch.cos(pitch),
        ],
        dim=-1,
    )


def _size_scalar_gate_features(rotation_pred: torch.Tensor) -> torch.Tensor:
    euler = rotation_matrix_to_euler_xyz(rotation_pred)
    pitch = euler[..., 0:1]
    yaw = euler[..., 1:2]
    roll = euler[..., 2:3]

    abs_pitch = torch.abs(pitch) / math.pi
    abs_yaw = torch.abs(yaw) / math.pi
    abs_roll = torch.abs(roll) / math.pi

    return torch.cat(
        [
            abs_pitch,
            abs_yaw,
            abs_roll,
            abs_pitch * abs_yaw,
            abs_pitch * abs_roll,
            abs_yaw * abs_roll,
        ],
        dim=-1,
    )


def _size_trig_scalar_gate_features(rotation_pred: torch.Tensor) -> torch.Tensor:
    euler = rotation_matrix_to_euler_xyz(rotation_pred)
    pitch = euler[..., 0:1]
    yaw = euler[..., 1:2]
    roll = euler[..., 2:3]

    abs_pitch = torch.abs(pitch) / math.pi
    abs_yaw = torch.abs(yaw) / math.pi
    abs_roll = torch.abs(roll) / math.pi

    return torch.cat(
        [
            abs_pitch,
            abs_yaw,
            abs_roll,
            abs_pitch * abs_yaw,
            abs_pitch * abs_roll,
            abs_yaw * abs_roll,
            torch.sin(pitch),
            torch.cos(pitch),
        ],
        dim=-1,
    )


def _size_sparse_scalar_gate_features(rotation_pred: torch.Tensor) -> torch.Tensor:
    euler = rotation_matrix_to_euler_xyz(rotation_pred)
    pitch = euler[..., 0:1]
    yaw = euler[..., 1:2]
    roll = euler[..., 2:3]

    abs_pitch = torch.abs(pitch) / math.pi
    abs_yaw = torch.abs(yaw) / math.pi
    abs_roll = torch.abs(roll) / math.pi

    return torch.cat(
        [
            abs_pitch,
            abs_pitch * abs_yaw,
            abs_pitch * abs_roll,
        ],
        dim=-1,
    )


def _size_sparse_roll_scalar_gate_features(rotation_pred: torch.Tensor) -> torch.Tensor:
    euler = rotation_matrix_to_euler_xyz(rotation_pred)
    pitch = euler[..., 0:1]
    yaw = euler[..., 1:2]
    roll = euler[..., 2:3]

    abs_pitch = torch.abs(pitch) / math.pi
    abs_yaw = torch.abs(yaw) / math.pi
    abs_roll = torch.abs(roll) / math.pi

    return torch.cat(
        [
            abs_pitch,
            abs_roll,
            abs_pitch * abs_yaw,
            abs_pitch * abs_roll,
        ],
        dim=-1,
    )


def _pose_conditioned_residual_features(rotation_pred: torch.Tensor, variant: str = "full") -> torch.Tensor:
    euler = rotation_matrix_to_euler_xyz(rotation_pred)
    pitch = euler[..., 0:1]
    yaw = euler[..., 1:2]
    roll = euler[..., 2:3]

    pose = [pitch / math.pi, yaw / math.pi, roll / math.pi]
    periodic = [torch.sin(pitch), torch.cos(pitch), torch.sin(yaw), torch.cos(yaw), torch.sin(roll), torch.cos(roll)]
    coupling = [(pitch * yaw) / (math.pi * math.pi), (pitch * roll) / (math.pi * math.pi), (yaw * roll) / (math.pi * math.pi)]
    key = str(variant).lower()
    if key == "pose":
        fields = pose
    elif key in {"periodic", "pose_periodic", "pose+periodic"}:
        fields = pose + periodic
    elif key == "full":
        fields = pose + periodic + coupling
    else:
        raise ValueError(f"Unknown pose_feature_variant={variant!r}; expected pose, periodic, or full")
    return torch.cat(fields, dim=-1)


def _signed_pose_bias_features(rotation_pred: torch.Tensor) -> torch.Tensor:
    euler = rotation_matrix_to_euler_xyz(rotation_pred)
    pitch = euler[..., 0:1]
    yaw = euler[..., 1:2]
    roll = euler[..., 2:3]
    return torch.cat(
        [
            pitch / math.pi,
            yaw / math.pi,
            roll / math.pi,
            torch.sin(pitch),
            torch.cos(pitch),
            torch.sin(yaw),
            torch.cos(yaw),
            torch.sin(roll),
            torch.cos(roll),
        ],
        dim=-1,
    )


def _tail_mask_from_rotation_pred(rotation_pred: torch.Tensor, tail_definition: str) -> torch.Tensor:
    euler_deg = rotation_matrix_to_euler_xyz(rotation_pred) * (180.0 / math.pi)
    pitch_abs = torch.abs(euler_deg[..., 0:1])
    yaw_abs = torch.abs(euler_deg[..., 1:2])
    roll_abs = torch.abs(euler_deg[..., 2:3])
    if tail_definition == "pitch30":
        return pitch_abs >= 30.0
    if tail_definition == "pitch45":
        return pitch_abs >= 45.0
    if tail_definition == "pitch30_yaw30orroll20":
        return (pitch_abs >= 30.0) & ((yaw_abs >= 30.0) | (roll_abs >= 20.0))
    raise ValueError(f"Unsupported tail_definition={tail_definition}")


def _signed_pitch_yaw_region_features(rotation_pred: torch.Tensor) -> torch.Tensor:
    euler = rotation_matrix_to_euler_xyz(rotation_pred)
    pitch = euler[..., 0:1]
    yaw = euler[..., 1:2]
    roll = euler[..., 2:3]
    return torch.cat(
        [
            pitch / math.pi,
            yaw / math.pi,
            roll / math.pi,
            torch.sin(pitch),
            torch.cos(pitch),
            torch.sin(yaw),
            torch.cos(yaw),
            (pitch * yaw) / (math.pi * math.pi),
            torch.abs(pitch) / math.pi,
            torch.abs(yaw) / math.pi,
        ],
        dim=-1,
    )


class RotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.net = _make_mlp(config.input_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, inputs: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        features = inputs
        if inputs.shape[-2:] == (3, 3):
            features = build_correction_features(
                inputs,
                embedding=embedding,
                normalize_identity_embedding=self.config.normalize_identity_embedding,
            )
        raw_delta = self.net(features)
        return self.max_delta_rad * torch.tanh(raw_delta)


class GatedIdentityRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        gate_input_dim = pose_out_dim + id_out_dim
        self.gate_encoder, gate_out_dim = _make_encoder(gate_input_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, id_out_dim)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))
        self.head = _make_mlp(pose_out_dim + id_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("identity_gated architecture requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        pose_feat = self.pose_encoder(pose_feat)
        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)

        gate_input = torch.cat([pose_feat, identity_feat], dim=-1)
        gate_hidden = self.gate_encoder(gate_input)
        gate = torch.sigmoid(self.gate_out(gate_hidden))
        fused = torch.cat([pose_feat, gate * identity_feat], dim=-1)
        raw_delta = self.head(fused)
        return self.max_delta_rad * torch.tanh(raw_delta)


class PoseScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(pose_out_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)
        gate_hidden = self.gate_encoder(pose_feat)
        alpha = torch.sigmoid(self.gate_out(gate_hidden))
        return alpha * delta


class PosePitchScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(4, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        pitch_feat = _pitch_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(pitch_feat)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return alpha * delta


class PosePitchQuadraticScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(4, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        gate_feat = _pitch_quadratic_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return alpha * delta


class PosePitchVectorGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(4, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 3)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        pitch_feat = _pitch_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(pitch_feat)
        gate = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return gate * delta


class PosePitchYawCouplingScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(10, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        euler = rotation_matrix_to_euler_xyz(rotation_pred)
        pitch = euler[..., 0:1]
        yaw = euler[..., 1:2]
        gate_feat = torch.cat(
            [
                pitch / math.pi,
                torch.abs(pitch) / math.pi,
                torch.sin(pitch),
                torch.cos(pitch),
                yaw / math.pi,
                torch.abs(yaw) / math.pi,
                torch.sin(yaw),
                torch.cos(yaw),
                (pitch * yaw) / (math.pi * math.pi),
                torch.abs(pitch * yaw) / (math.pi * math.pi),
            ],
            dim=-1,
        )
        gate_hidden = self.gate_encoder(gate_feat)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return alpha * delta


class PoseSizeScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(6, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward_with_aux(
        self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        gate_feat = _size_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        gate_raw = self.gate_out(gate_hidden)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(gate_raw)
        return alpha * delta, {"alpha": alpha, "gate_raw": gate_raw, "delta_base": delta}

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class PoseSizeBaseRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        return self.max_delta_rad * torch.tanh(raw_delta)


class PoseConditionedResidualFieldMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        self.net = _make_mlp({"pose": 3, "periodic": 9, "full": 12}[str(config.pose_feature_variant)], config.hidden_dims, output_dim=3, dropout=config.dropout)

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = _pose_conditioned_residual_features(rotation_pred, self.config.pose_feature_variant)
        raw_delta = self.net(pose_feat)
        return self.max_delta_rad * torch.tanh(raw_delta)


class PoseConditionedResidualFieldFeatureAugMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if int(config.identity_input_dim) <= 0:
            raise ValueError("pose_conditioned_residual_field_feature_aug requires feature embedding input.")
        self.net = _make_mlp(12 + int(config.identity_input_dim), config.hidden_dims, output_dim=3, dropout=config.dropout)

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("pose_conditioned_residual_field_feature_aug requires feature embedding input.")

        pose_feat = _pose_conditioned_residual_features(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding and embedding.shape[-1] > 1:
            embedding = l2_normalize_embedding(embedding)

        feat = torch.cat([pose_feat, embedding], dim=-1)
        raw_delta = self.net(feat)
        return self.max_delta_rad * torch.tanh(raw_delta)


class LowRankPoseConditionedResidualFieldMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        rank = int(config.low_rank_dim)
        if rank <= 0:
            raise ValueError(f"low_rank_dim must be positive, got {rank}")
        self.coeff_net = _make_mlp(12, config.hidden_dims, output_dim=rank, dropout=config.dropout)
        self.basis = nn.Linear(rank, 3, bias=bool(config.low_rank_use_bias))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = _pose_conditioned_residual_features(rotation_pred)
        coeff = torch.tanh(self.coeff_net(pose_feat))
        raw_delta = self.basis(coeff)
        return self.max_delta_rad * torch.tanh(raw_delta)


class MoEPoseConditionedResidualFieldMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        self.num_experts = int(config.num_experts)
        if self.num_experts <= 1:
            raise ValueError(f"num_experts must be > 1 for MoE, got {self.num_experts}")

        self.gate_net = _make_mlp(12, config.gate_hidden_dims, output_dim=self.num_experts, dropout=config.dropout)
        self.expert_nets = nn.ModuleList(
            [
                _make_mlp(12, config.hidden_dims, output_dim=3, dropout=config.dropout)
                for _ in range(self.num_experts)
            ]
        )

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = _pose_conditioned_residual_features(rotation_pred)
        gate_logits = self.gate_net(pose_feat)
        gate_weights = torch.softmax(gate_logits, dim=-1)

        expert_raw = torch.stack([expert(pose_feat) for expert in self.expert_nets], dim=1)
        mixed_raw = torch.sum(gate_weights.unsqueeze(-1) * expert_raw, dim=1)
        delta = self.max_delta_rad * torch.tanh(mixed_raw)
        return delta, {
            "gate_logits": gate_logits,
            "gate_weights": gate_weights,
            "expert_raw": expert_raw,
            "mixed_raw": mixed_raw,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPCRCalSignedPitchYawRegionExpertsMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pcrcali_signed_pitch_yaw_region_experts requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.num_experts = int(config.num_experts)
        if self.num_experts <= 1:
            raise ValueError(f"num_experts must be > 1, got {self.num_experts}")

        self.router = _make_mlp(10, config.gate_hidden_dims, output_dim=self.num_experts, dropout=config.dropout)
        self.skip_gate = _make_mlp(10, config.gate_hidden_dims, output_dim=1, dropout=config.dropout)
        self.expert_nets = nn.ModuleList(
            [_make_mlp(12, config.hidden_dims, output_dim=3, dropout=config.dropout) for _ in range(self.num_experts)]
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    @property
    def residual_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        base_pose_feat = _pose_conditioned_residual_features(rotation_pred)
        router_feat = _signed_pitch_yaw_region_features(rotation_pred)
        gate_logits = self.router(router_feat)
        gate_weights = torch.softmax(gate_logits, dim=-1)

        expert_raw = torch.stack([expert(base_pose_feat) for expert in self.expert_nets], dim=1)
        expert_mix = torch.sum(gate_weights.unsqueeze(-1) * expert_raw, dim=1)
        delta_region = self.residual_max_rad * torch.tanh(expert_mix)

        g_skip = torch.sigmoid(self.skip_gate(router_feat) + float(self.config.gate_bias_init))
        delta_final = delta_base + g_skip * delta_region
        return delta_final, {
            "delta_base": delta_base,
            "delta_region": delta_region,
            "g_skip": g_skip,
            "gate_logits": gate_logits,
            "gate_weights": gate_weights,
            "expert_raw": expert_raw,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class PoseSizeVectorGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(6, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 3)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        gate_feat = _size_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        beta = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return beta * delta


class PoseSizeTrigScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(8, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        gate_feat = _size_trig_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return alpha * delta


class PoseSizeSparseScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(3, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        gate_feat = _size_sparse_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return alpha * delta


class PoseSizeSparseRollScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(4, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        pose_feat = self.pose_encoder(flatten_rotation_matrix(rotation_pred))
        raw_delta = self.delta_head(pose_feat)
        delta = self.max_delta_rad * torch.tanh(raw_delta)

        gate_feat = _size_sparse_roll_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return alpha * delta


class PoseIdentityScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        gate_input_dim = pose_out_dim + id_out_dim
        self.gate_encoder, gate_out_dim = _make_encoder(gate_input_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("pose_identity_scalar_gate architecture requires identity embedding input.")
        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        pose_feat = self.pose_encoder(pose_feat)
        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)

        raw_delta = self.delta_head(pose_feat)
        delta_pose = self.max_delta_rad * torch.tanh(raw_delta)

        gate_input = torch.cat([pose_feat, identity_feat], dim=-1)
        gate_hidden = self.gate_encoder(gate_input)
        alpha = torch.sigmoid(self.gate_out(gate_hidden))
        return alpha * delta_pose


class PoseIdentityOnlyScalarGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(id_out_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("identity_only_scalar_gate architecture requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        pose_feat = self.pose_encoder(pose_feat)
        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)

        raw_delta = self.delta_head(pose_feat)
        delta_pose = self.max_delta_rad * torch.tanh(raw_delta)

        gate_hidden = self.gate_encoder(identity_feat)
        alpha = torch.sigmoid(self.gate_out(gate_hidden))
        return alpha * delta_pose


class PoseIdentityOnlyVectorGatedRotationResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(id_out_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 3)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def max_delta_rad(self) -> float:
        return math.radians(float(self.config.max_delta_deg))

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("identity_only_vector_gate architecture requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        pose_feat = self.pose_encoder(pose_feat)
        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)

        raw_delta = self.delta_head(pose_feat)
        delta_pose = self.max_delta_rad * torch.tanh(raw_delta)

        gate_hidden = self.gate_encoder(identity_feat)
        gate = torch.sigmoid(self.gate_out(gate_hidden))
        return gate * delta_pose


class FrozenPoseIdentityVectorResidualGateMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_identity_vector_gate requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.gate_encoder, gate_out_dim = _make_encoder(id_out_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 3)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_identity_vector_gate requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        gate_hidden = self.gate_encoder(identity_feat)
        beta = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return beta * delta_base


class FrozenPosePitchCouplingResidualGateMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_pitch_coupling_residual_gate requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.gate_encoder, gate_out_dim = _make_encoder(7, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _coupling_gate_inputs(self, rotation_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        euler = rotation_matrix_to_euler_xyz(rotation_pred)
        pitch = euler[..., 0:1]
        yaw = euler[..., 1:2]
        gate_feat = torch.cat(
            [
                torch.abs(pitch) / math.pi,
                yaw / math.pi,
                torch.abs(yaw) / math.pi,
                torch.sin(yaw),
                torch.cos(yaw),
                (pitch * yaw) / (math.pi * math.pi),
                torch.abs(pitch * yaw) / (math.pi * math.pi),
            ],
            dim=-1,
        )
        return pitch, gate_feat

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        _, gate_feat = self._coupling_gate_inputs(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        residual = float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return (1.0 + residual) * delta_base


class FrozenPosePitchCouplingVectorGateMLP(FrozenPosePitchCouplingResidualGateMLP):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__(config)
        gate_out_dim = self.gate_out.in_features
        self.gate_out = nn.Linear(gate_out_dim, 3)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        _, gate_feat = self._coupling_gate_inputs(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        beta = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return beta * delta_base


class FrozenPosePitchCouplingResidualGateMaskedMLP(FrozenPosePitchCouplingResidualGateMLP):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__(config)

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        pitch, gate_feat = self._coupling_gate_inputs(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        residual = float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))

        pitch_abs_norm = torch.abs(pitch) / math.pi
        threshold = math.radians(float(self.config.gate_mask_pitch_threshold_deg)) / math.pi
        slope = float(self.config.gate_mask_slope)
        mask = torch.sigmoid(slope * (pitch_abs_norm - threshold))
        return (1.0 + mask * residual) * delta_base


class FrozenPosePitchCouplingVectorGateMaskedMLP(FrozenPosePitchCouplingVectorGateMLP):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__(config)

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        pitch, gate_feat = self._coupling_gate_inputs(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        beta_residual = float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))

        pitch_abs_norm = torch.abs(pitch) / math.pi
        threshold = math.radians(float(self.config.gate_mask_pitch_threshold_deg)) / math.pi
        slope = float(self.config.gate_mask_slope)
        mask = torch.sigmoid(slope * (pitch_abs_norm - threshold))
        beta = 1.0 + mask * beta_residual
        return beta * delta_base


class FrozenPosePitchCouplingAdditiveResidualMLP(FrozenPosePitchCouplingResidualGateMLP):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__(config)
        gate_out_dim = self.gate_out.in_features
        self.gate_out = nn.Linear(gate_out_dim, 3)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    @property
    def residual_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        _, gate_feat = self._coupling_gate_inputs(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        delta_coup = self.residual_max_rad * torch.tanh(self.gate_out(gate_hidden))
        return delta_base + delta_coup


class FrozenPosePitchCouplingAdditiveResidualMaskedMLP(FrozenPosePitchCouplingResidualGateMLP):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__(config)
        gate_out_dim = self.gate_out.in_features
        self.gate_out = nn.Linear(gate_out_dim, 3)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    @property
    def residual_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        pitch, gate_feat = self._coupling_gate_inputs(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        delta_coup = self.residual_max_rad * torch.tanh(self.gate_out(gate_hidden))

        pitch_abs_norm = torch.abs(pitch) / math.pi
        threshold = math.radians(float(self.config.gate_mask_pitch_threshold_deg)) / math.pi
        slope = float(self.config.gate_mask_slope)
        mask = torch.sigmoid(slope * (pitch_abs_norm - threshold))
        return delta_base + mask * delta_coup


class FrozenPoseConditionedResidualScalarGateMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_conditioned_residual_scalar_gate requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.gate_encoder, gate_out_dim = _make_encoder(6, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward_with_aux(
        self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        gate_feat = _size_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        gate_raw = self.gate_out(gate_hidden)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(gate_raw)
        return alpha * delta_base, {"alpha": alpha, "gate_raw": gate_raw, "delta_base": delta_base}

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenFeatureConditionedResidualScalarGateMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_feature_conditioned_residual_scalar_gate requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.feature_encoder, feat_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.gate_encoder, gate_out_dim = _make_encoder(feat_out_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward_with_aux(
        self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_feature_conditioned_residual_scalar_gate requires feature embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        feature_feat = self.feature_encoder(embedding)
        gate_hidden = self.gate_encoder(feature_feat)
        gate_raw = self.gate_out(gate_hidden)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(gate_raw)
        return alpha * delta_base, {"alpha": alpha, "gate_raw": gate_raw, "delta_base": delta_base}

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenFeatureConditionedResidualSuppressGateMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_feature_conditioned_residual_suppress_gate requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.feature_encoder, feat_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.gate_encoder, gate_out_dim = _make_encoder(feat_out_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, 2.0)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward_with_aux(
        self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_feature_conditioned_residual_suppress_gate requires feature embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding and embedding.shape[-1] > 1:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        feature_feat = self.feature_encoder(embedding)
        gate_hidden = self.gate_encoder(feature_feat)
        gate_raw = self.gate_out(gate_hidden)
        alpha = torch.sigmoid(gate_raw)
        return alpha * delta_base, {"alpha": alpha, "gate_raw": gate_raw, "delta_base": delta_base}

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenFeatureConditionedResidualVectorGateMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_feature_conditioned_residual_vector_gate requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.feature_encoder, feat_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.gate_encoder, gate_out_dim = _make_encoder(feat_out_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 3)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward_with_aux(
        self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_feature_conditioned_residual_vector_gate requires feature embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding and embedding.shape[-1] > 1:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        feature_feat = self.feature_encoder(embedding)
        gate_hidden = self.gate_encoder(feature_feat)
        gate_raw = self.gate_out(gate_hidden)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(gate_raw)
        return alpha * delta_base, {"alpha": alpha, "gate_raw": gate_raw, "delta_base": delta_base}

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenAxisFeatureConditionedResidualVectorGateMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_axis_feature_conditioned_residual_vector_gate requires base_mode and base_model_config.")
        if config.identity_input_dim < 3:
            raise ValueError("frozen_axis_feature_conditioned_residual_vector_gate requires at least 3 feature dims.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        per_axis_input_dim = int(config.identity_input_dim) - 2
        self.feature_encoder, feat_out_dim = _make_encoder(
            per_axis_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.gate_encoder, gate_out_dim = _make_encoder(feat_out_dim, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward_with_aux(
        self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_axis_feature_conditioned_residual_vector_gate requires feature embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if embedding.shape[-1] < 3:
            raise ValueError(
                "frozen_axis_feature_conditioned_residual_vector_gate expects last 3 embedding dims to be axis features, "
                f"got embedding shape={tuple(embedding.shape)}"
            )
        if self.config.normalize_identity_embedding and embedding.shape[-1] > 1:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        shared_feat = embedding[..., :-3]
        axis_feat = embedding[..., -3:]
        per_axis_inputs = torch.stack(
            [torch.cat([shared_feat, axis_feat[..., axis_index : axis_index + 1]], dim=-1) for axis_index in range(3)],
            dim=1,
        )
        flat_inputs = per_axis_inputs.reshape(-1, per_axis_inputs.shape[-1])
        flat_feat = self.feature_encoder(flat_inputs)
        flat_hidden = self.gate_encoder(flat_feat)
        flat_gate_raw = self.gate_out(flat_hidden)
        gate_raw = flat_gate_raw.reshape(*per_axis_inputs.shape[:-1])
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(gate_raw)
        return alpha * delta_base, {"alpha": alpha, "gate_raw": gate_raw, "delta_base": delta_base}

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseConditionedTailResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_conditioned_tail_residual requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.tail_net = _make_mlp(12, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.gate_encoder, gate_out_dim = _make_encoder(6, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def tail_max_delta_rad(self) -> float:
        return math.radians(float(self.config.tail_max_delta_deg))

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward_with_aux(
        self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        pose_feat = _pose_conditioned_residual_features(rotation_pred)
        tail_raw = self.tail_net(pose_feat)
        delta_tail = self.tail_max_delta_rad * torch.tanh(tail_raw)

        gate_feat = _size_scalar_gate_features(rotation_pred)
        gate_hidden = self.gate_encoder(gate_feat)
        gate_raw = self.gate_out(gate_hidden)
        g_tail_soft = torch.sigmoid(gate_raw)
        tail_mask = _tail_mask_from_rotation_pred(rotation_pred, str(self.config.tail_definition)).to(dtype=gate_raw.dtype)
        g_tail = g_tail_soft * tail_mask if bool(self.config.tail_hard_mask) else g_tail_soft
        delta_final = delta_base + g_tail * delta_tail
        return delta_final, {
            "delta_base": delta_base,
            "delta_tail": delta_tail,
            "g_tail": g_tail,
            "g_tail_soft": g_tail_soft,
            "tail_mask": tail_mask,
            "gate_raw": gate_raw,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPCRCalTailDirectionalResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pcrcali_tail_direction residual models require base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        architecture = str(config.architecture)
        self.enable_x = architecture == "frozen_pcrcali_tail_direction_xz_residual"
        if architecture not in {
            "frozen_pcrcali_tail_direction_z_residual",
            "frozen_pcrcali_tail_direction_xz_residual",
        }:
            raise ValueError(f"Unsupported architecture for frozen pcrcali tail direction residual: {architecture}")

        if self.enable_x:
            self.dir_x_encoder, dir_x_out_dim = _make_encoder(7, config.gate_hidden_dims, config.dropout)
            self.dir_x_out = nn.Linear(dir_x_out_dim, 1)
            nn.init.zeros_(self.dir_x_out.weight)
            nn.init.zeros_(self.dir_x_out.bias)
        else:
            self.dir_x_encoder = None
            self.dir_x_out = None

        self.dir_z_encoder, dir_z_out_dim = _make_encoder(8, config.gate_hidden_dims, config.dropout)
        self.dir_z_out = nn.Linear(dir_z_out_dim, 1)
        nn.init.zeros_(self.dir_z_out.weight)
        nn.init.zeros_(self.dir_z_out.bias)

        self.gate_encoder, gate_out_dim = _make_encoder(10, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, float(config.gate_bias_init))

    @property
    def tail_max_delta_rad(self) -> float:
        return math.radians(float(self.config.tail_max_delta_deg))

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _direction_inputs(self, rotation_stage1: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        euler = rotation_matrix_to_euler_xyz(rotation_stage1)
        pitch = euler[..., 0:1]
        yaw = euler[..., 1:2]
        roll = euler[..., 2:3]

        pitch_norm = pitch / math.pi
        yaw_norm = yaw / math.pi
        roll_norm = roll / math.pi

        feat_x = None
        if self.enable_x:
            feat_x = torch.cat(
                [
                    pitch_norm,
                    roll_norm,
                    (pitch * roll) / (math.pi * math.pi),
                    torch.sin(pitch),
                    torch.cos(pitch),
                    torch.sin(roll),
                    torch.cos(roll),
                ],
                dim=-1,
            )
        feat_z = torch.cat(
            [
                roll_norm,
                yaw_norm,
                (pitch * yaw) / (math.pi * math.pi),
                (pitch * roll) / (math.pi * math.pi),
                torch.sin(roll),
                torch.cos(roll),
                torch.sin(yaw),
                torch.cos(yaw),
            ],
            dim=-1,
        )
        return feat_x, feat_z

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)
            rotation_stage1, _ = apply_rotation_residual(rotation_pred, delta_base, multiply_side="left")

        feat_x, feat_z = self._direction_inputs(rotation_stage1)
        gate_feat = _signed_pitch_yaw_region_features(rotation_stage1)
        gate_hidden = self.gate_encoder(gate_feat)
        gate_raw = self.gate_out(gate_hidden)
        g_tail_soft = torch.sigmoid(gate_raw)
        tail_mask = _tail_mask_from_rotation_pred(rotation_stage1, str(self.config.tail_definition)).to(dtype=gate_raw.dtype)
        g_tail = g_tail_soft * tail_mask if bool(self.config.tail_hard_mask) else g_tail_soft

        hidden_z = self.dir_z_encoder(feat_z)
        delta_x = torch.zeros_like(delta_base[..., 0:1])
        if self.enable_x:
            hidden_x = self.dir_x_encoder(feat_x)
            delta_x = self.tail_max_delta_rad * torch.tanh(self.dir_x_out(hidden_x))
        delta_z = self.tail_max_delta_rad * torch.tanh(self.dir_z_out(hidden_z))

        delta_dir = torch.zeros_like(delta_base)
        delta_dir[..., 0:1] = delta_x
        delta_dir[..., 2:3] = delta_z
        delta_tail = g_tail * delta_dir

        rotation_final, _ = apply_rotation_residual(rotation_stage1, delta_tail, multiply_side="left")
        delta_final = residual_rotvec_gt(rotation_final, rotation_pred, multiply_side="left")
        return delta_final, {
            "delta_base": delta_base,
            "rotation_stage1": rotation_stage1,
            "delta_dir": delta_dir,
            "delta_tail": delta_tail,
            "delta_tail_x": delta_x,
            "delta_tail_z": delta_z,
            "g_tail": g_tail,
            "g_tail_soft": g_tail_soft,
            "tail_mask": tail_mask,
            "gate_raw": gate_raw,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseConditionedSignedBiasResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_conditioned_signed_bias_residual requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.bias_net = _make_mlp(9, config.hidden_dims, output_dim=3, dropout=config.dropout)

    @property
    def bias_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward_with_aux(
        self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        bias_feat = _signed_pose_bias_features(rotation_pred)
        bias_raw = self.bias_net(bias_feat)
        delta_bias = self.bias_max_rad * torch.tanh(bias_raw)
        delta_final = delta_base + delta_bias
        return delta_final, {
            "delta_base": delta_base,
            "delta_bias": delta_bias,
            "bias_raw": bias_raw,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseSizeGateDirectionResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_size_gate_direction residual models require base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        architecture = str(config.architecture)
        self.enable_x = architecture in {
            "frozen_pose_size_gate_direction_xz_residual",
            "frozen_pose_size_gate_direction_zx_pr_residual",
        }
        self.x_pr_only = architecture == "frozen_pose_size_gate_direction_zx_pr_residual"
        if architecture not in {
            "frozen_pose_size_gate_direction_xz_residual",
            "frozen_pose_size_gate_direction_z_residual",
            "frozen_pose_size_gate_direction_zx_pr_residual",
        }:
            raise ValueError(f"Unsupported architecture for frozen size-gate direction residual: {architecture}")

        if self.enable_x:
            dir_x_input_dim = 1 if self.x_pr_only else 7
            self.dir_x_encoder, dir_x_out_dim = _make_encoder(dir_x_input_dim, config.gate_hidden_dims, config.dropout)
            self.dir_x_out = nn.Linear(dir_x_out_dim, 1)
            nn.init.zeros_(self.dir_x_out.weight)
            nn.init.zeros_(self.dir_x_out.bias)
        else:
            self.dir_x_encoder = None
            self.dir_x_out = None
        self.dir_z_encoder, dir_z_out_dim = _make_encoder(8, config.gate_hidden_dims, config.dropout)
        self.dir_z_out = nn.Linear(dir_z_out_dim, 1)
        nn.init.zeros_(self.dir_z_out.weight)
        nn.init.zeros_(self.dir_z_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    @property
    def residual_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def _direction_inputs(self, rotation_pred: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        euler = rotation_matrix_to_euler_xyz(rotation_pred)
        pitch = euler[..., 0:1]
        yaw = euler[..., 1:2]
        roll = euler[..., 2:3]

        pitch_norm = pitch / math.pi
        yaw_norm = yaw / math.pi
        roll_norm = roll / math.pi

        feat_x = None
        if self.enable_x:
            if self.x_pr_only:
                feat_x = (pitch * roll) / (math.pi * math.pi)
            else:
                feat_x = torch.cat(
                    [
                        pitch_norm,
                        roll_norm,
                        (pitch * roll) / (math.pi * math.pi),
                        torch.sin(pitch),
                        torch.cos(pitch),
                        torch.sin(roll),
                        torch.cos(roll),
                    ],
                    dim=-1,
                )
        feat_z = torch.cat(
            [
                roll_norm,
                yaw_norm,
                (pitch * yaw) / (math.pi * math.pi),
                (pitch * roll) / (math.pi * math.pi),
                torch.sin(roll),
                torch.cos(roll),
                torch.sin(yaw),
                torch.cos(yaw),
            ],
            dim=-1,
        )
        return feat_x, feat_z

    def _direction_mask(self, rotation_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        euler = rotation_matrix_to_euler_xyz(rotation_pred)
        pitch = euler[..., 0:1]
        roll = euler[..., 2:3]

        threshold = math.radians(float(self.config.gate_mask_pitch_threshold_deg)) / math.pi
        slope = float(self.config.gate_mask_slope)
        pitch_abs_norm = torch.abs(pitch) / math.pi
        roll_abs_norm = torch.abs(roll) / math.pi
        cross_abs_norm = torch.abs(pitch * roll) / (math.pi * math.pi)

        mask_x = torch.sigmoid(slope * (cross_abs_norm - threshold * threshold))
        mask_z = torch.sigmoid(slope * (roll_abs_norm - threshold))
        return mask_x, mask_z

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        del embedding
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)
            rotation_stage1, _ = apply_rotation_residual(rotation_pred, delta_base, multiply_side="left")

        feat_x, feat_z = self._direction_inputs(rotation_stage1)
        mask_x, mask_z = self._direction_mask(rotation_stage1)

        hidden_z = self.dir_z_encoder(feat_z)
        delta_x = torch.zeros_like(delta_base[..., 0:1])
        if self.enable_x:
            hidden_x = self.dir_x_encoder(feat_x)
            delta_x = self.residual_max_rad * torch.tanh(self.dir_x_out(hidden_x)) * mask_x
        delta_z = self.residual_max_rad * torch.tanh(self.dir_z_out(hidden_z)) * mask_z

        delta_dir = torch.zeros_like(delta_base)
        delta_dir[..., 0:1] = delta_x
        delta_dir[..., 2:3] = delta_z
        rotation_final, _ = apply_rotation_residual(rotation_stage1, delta_dir, multiply_side="left")
        return residual_rotvec_gt(rotation_final, rotation_pred, multiply_side="left")


class FrozenPoseSizeGatePoseZIdentityXResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_size_gate_pose_z_identity_x_residual requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.dir_x_encoder, dir_x_out_dim = _make_encoder(id_out_dim + 3, config.gate_hidden_dims, config.dropout)
        self.dir_x_out = nn.Linear(dir_x_out_dim, 1)
        nn.init.zeros_(self.dir_x_out.weight)
        nn.init.zeros_(self.dir_x_out.bias)

        self.dir_z_encoder, dir_z_out_dim = _make_encoder(8, config.gate_hidden_dims, config.dropout)
        self.dir_z_out = nn.Linear(dir_z_out_dim, 1)
        nn.init.zeros_(self.dir_z_out.weight)
        nn.init.zeros_(self.dir_z_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    @property
    def residual_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def _direction_inputs(
        self,
        rotation_stage1: torch.Tensor,
        identity_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        euler = rotation_matrix_to_euler_xyz(rotation_stage1)
        pitch = euler[..., 0:1]
        yaw = euler[..., 1:2]
        roll = euler[..., 2:3]

        pitch_norm = pitch / math.pi
        yaw_norm = yaw / math.pi
        roll_norm = roll / math.pi

        feat_x = torch.cat(
            [
                identity_feat,
                pitch_norm,
                roll_norm,
                (pitch * roll) / (math.pi * math.pi),
            ],
            dim=-1,
        )
        feat_z = torch.cat(
            [
                roll_norm,
                yaw_norm,
                (pitch * yaw) / (math.pi * math.pi),
                (pitch * roll) / (math.pi * math.pi),
                torch.sin(roll),
                torch.cos(roll),
                torch.sin(yaw),
                torch.cos(yaw),
            ],
            dim=-1,
        )
        return feat_x, feat_z

    def _direction_mask(self, rotation_stage1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        euler = rotation_matrix_to_euler_xyz(rotation_stage1)
        pitch = euler[..., 0:1]
        roll = euler[..., 2:3]

        threshold = math.radians(float(self.config.gate_mask_pitch_threshold_deg)) / math.pi
        slope = float(self.config.gate_mask_slope)
        roll_abs_norm = torch.abs(roll) / math.pi
        cross_abs_norm = torch.abs(pitch * roll) / (math.pi * math.pi)

        mask_x = torch.sigmoid(slope * (cross_abs_norm - threshold * threshold))
        mask_z = torch.sigmoid(slope * (roll_abs_norm - threshold))
        return mask_x, mask_z

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_pose_z_identity_x_residual requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)
            rotation_stage1, _ = apply_rotation_residual(rotation_pred, delta_base, multiply_side="left")

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        feat_x, feat_z = self._direction_inputs(rotation_stage1, identity_feat)
        mask_x, mask_z = self._direction_mask(rotation_stage1)

        hidden_x = self.dir_x_encoder(feat_x)
        hidden_z = self.dir_z_encoder(feat_z)
        delta_x = self.residual_max_rad * torch.tanh(self.dir_x_out(hidden_x)) * mask_x
        delta_z = self.residual_max_rad * torch.tanh(self.dir_z_out(hidden_z)) * mask_z

        delta_dir = torch.zeros_like(delta_base)
        delta_dir[..., 0:1] = delta_x
        delta_dir[..., 2:3] = delta_z
        rotation_final, _ = apply_rotation_residual(rotation_stage1, delta_dir, multiply_side="left")
        delta_total = residual_rotvec_gt(rotation_final, rotation_pred, multiply_side="left")
        return delta_total, {
            "delta_base": delta_base,
            "delta_dir": delta_dir,
            "delta_x_id": delta_x,
            "delta_z_pose": delta_z,
            "mask_x": mask_x,
            "mask_z": mask_z,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseSizeGateIdentityXOnlyResidualMLP(FrozenPoseSizeGatePoseZIdentityXResidualMLP):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__(config)

    def _direction_mask(self, rotation_stage1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del rotation_stage1
        ones = torch.ones((1, 1), device=self.dir_x_out.weight.device, dtype=self.dir_x_out.weight.dtype)
        return ones, ones

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_identity_x_only_residual requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)
            rotation_stage1, _ = apply_rotation_residual(rotation_pred, delta_base, multiply_side="left")

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        feat_x, _ = self._direction_inputs(rotation_stage1, identity_feat)
        hidden_x = self.dir_x_encoder(feat_x)
        delta_x = self.residual_max_rad * torch.tanh(self.dir_x_out(hidden_x))

        delta_dir = torch.zeros_like(delta_base)
        delta_dir[..., 0:1] = delta_x
        rotation_final, _ = apply_rotation_residual(rotation_stage1, delta_dir, multiply_side="left")
        delta_total = residual_rotvec_gt(rotation_final, rotation_pred, multiply_side="left")
        return delta_total, {
            "delta_base": delta_base,
            "delta_dir": delta_dir,
            "delta_x_id": delta_x,
        }


class FrozenPoseSizeGateIdentityScalarGateMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_size_gate_identity_scalar_gate requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.gate_encoder, gate_out_dim = _make_encoder(id_out_dim + 6, config.gate_hidden_dims, config.dropout)
        self.gate_out = nn.Linear(gate_out_dim, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_identity_scalar_gate requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        gate_input = torch.cat([identity_feat, _size_scalar_gate_features(rotation_pred)], dim=-1)
        gate_hidden = self.gate_encoder(gate_input)
        alpha = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))
        return alpha * delta_base, {"alpha": alpha, "delta_base": delta_base}

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseSizeGateIdentityYawGateMLP(FrozenPoseSizeGateIdentityScalarGateMLP):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__(config)

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_identity_yaw_gate requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        gate_input = torch.cat([identity_feat, _size_scalar_gate_features(rotation_pred)], dim=-1)
        gate_hidden = self.gate_encoder(gate_input)
        alpha_y = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))

        delta_final = delta_base.clone()
        delta_final[..., 1:2] = alpha_y * delta_base[..., 1:2]
        return delta_final, {"alpha_y": alpha_y, "delta_base": delta_base}


class FrozenPoseSizeGateIdentityYawBiasMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_size_gate_identity_yaw_bias requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.bias_encoder, bias_out_dim = _make_encoder(id_out_dim, config.gate_hidden_dims, config.dropout)
        self.bias_out = nn.Linear(bias_out_dim, 1)
        nn.init.zeros_(self.bias_out.weight)
        nn.init.zeros_(self.bias_out.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    @property
    def bias_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_identity_yaw_bias requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        bias_hidden = self.bias_encoder(identity_feat)
        bias_y = self.bias_max_rad * torch.tanh(self.bias_out(bias_hidden))

        delta_final = delta_base.clone()
        delta_final[..., 1:2] = delta_final[..., 1:2] + bias_y
        return delta_final, {"bias_y": bias_y, "delta_base": delta_base}

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseSizeGateIdentityYawRollGateMLP(FrozenPoseSizeGateIdentityScalarGateMLP):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__(config)
        gate_out_dim = self.gate_out.in_features
        self.gate_out = nn.Linear(gate_out_dim, 2)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_identity_yaw_roll_gate requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        gate_input = torch.cat([identity_feat, _size_scalar_gate_features(rotation_pred)], dim=-1)
        gate_hidden = self.gate_encoder(gate_input)
        alpha_yz = 1.0 + float(self.config.gate_residual_range) * torch.tanh(self.gate_out(gate_hidden))

        delta_final = delta_base.clone()
        delta_final[..., 1:2] = alpha_yz[..., 0:1] * delta_base[..., 1:2]
        delta_final[..., 2:3] = alpha_yz[..., 1:2] * delta_base[..., 2:3]
        return delta_final, {"alpha_yz": alpha_yz, "delta_base": delta_base}


class FrozenPoseSizeGateIdentityExpertsMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_size_gate_identity_experts requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.weight_encoder, weight_out_dim = _make_encoder(id_out_dim, config.gate_hidden_dims, config.dropout)
        self.weight_out = nn.Linear(weight_out_dim, 2)
        nn.init.zeros_(self.weight_out.weight)
        nn.init.zeros_(self.weight_out.bias)

        self.expert1_encoder, expert1_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.expert1_head = _make_mlp(expert1_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)
        self.expert2_encoder, expert2_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.expert2_head = _make_mlp(expert2_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    @property
    def expert_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_identity_experts requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        weight_hidden = self.weight_encoder(identity_feat)
        expert_weights = torch.softmax(self.weight_out(weight_hidden), dim=-1)

        expert1_feat = self.expert1_encoder(pose_feat)
        expert2_feat = self.expert2_encoder(pose_feat)
        delta_exp1 = self.expert_max_rad * torch.tanh(self.expert1_head(expert1_feat))
        delta_exp2 = self.expert_max_rad * torch.tanh(self.expert2_head(expert2_feat))

        delta_mix = (
            expert_weights[..., 0:1] * delta_exp1
            + expert_weights[..., 1:2] * delta_exp2
        )
        delta_final = delta_base + delta_mix
        return delta_final, {
            "delta_base": delta_base,
            "delta_exp1": delta_exp1,
            "delta_exp2": delta_exp2,
            "delta_mix": delta_mix,
            "expert_weights": expert_weights,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseSizeGateIdentityYZExpertsMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_size_gate_identity_yz_experts requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.weight_encoder, weight_out_dim = _make_encoder(id_out_dim, config.gate_hidden_dims, config.dropout)
        self.weight_out = nn.Linear(weight_out_dim, 2)
        nn.init.zeros_(self.weight_out.weight)
        nn.init.zeros_(self.weight_out.bias)

        self.expert_y_encoder, expert_y_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.expert_y_head = _make_mlp(expert_y_out_dim, config.hidden_dims, output_dim=1, dropout=config.dropout)
        self.expert_z_encoder, expert_z_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.expert_z_head = _make_mlp(expert_z_out_dim, config.hidden_dims, output_dim=1, dropout=config.dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    @property
    def expert_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_identity_yz_experts requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        weight_hidden = self.weight_encoder(identity_feat)
        expert_weights = torch.softmax(self.weight_out(weight_hidden), dim=-1)

        expert_y_feat = self.expert_y_encoder(pose_feat)
        expert_z_feat = self.expert_z_encoder(pose_feat)
        delta_y = self.expert_max_rad * torch.tanh(self.expert_y_head(expert_y_feat))
        delta_z = self.expert_max_rad * torch.tanh(self.expert_z_head(expert_z_feat))

        delta_final = delta_base.clone()
        delta_final[..., 1:2] = delta_final[..., 1:2] + expert_weights[..., 0:1] * delta_y
        delta_final[..., 2:3] = delta_final[..., 2:3] + expert_weights[..., 1:2] * delta_z
        return delta_final, {
            "delta_base": delta_base,
            "delta_y_exp": delta_y,
            "delta_z_exp": delta_z,
            "expert_weights": expert_weights,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseSizeGateIdentityFiLMResidualMLP(nn.Module):
    def __init__(self, config: RotationResidualMLPConfig):
        super().__init__()
        self.config = config
        if not config.base_mode or not config.base_model_config:
            raise ValueError("frozen_pose_size_gate_identity_film requires base_mode and base_model_config.")

        base_config = rotation_residual_config_from_dict(config.base_model_config)
        self.base_model = build_rotation_residual_model(config.base_mode, base_config)
        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

        self.pose_encoder, pose_out_dim = _make_encoder(9, config.pose_hidden_dims, config.dropout)
        self.identity_encoder, id_out_dim = _make_encoder(
            config.identity_input_dim,
            (64, config.identity_proj_dim),
            config.dropout,
        )
        self.film_encoder, film_out_dim = _make_encoder(id_out_dim, config.gate_hidden_dims, config.dropout)
        self.gamma_out = nn.Linear(film_out_dim, pose_out_dim)
        self.beta_out = nn.Linear(film_out_dim, pose_out_dim)
        nn.init.zeros_(self.gamma_out.weight)
        nn.init.zeros_(self.gamma_out.bias)
        nn.init.zeros_(self.beta_out.weight)
        nn.init.zeros_(self.beta_out.bias)

        self.delta_head = _make_mlp(pose_out_dim, config.hidden_dims, output_dim=3, dropout=config.dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _apply_identity_dropout(self, identity_feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.config.identity_drop_prob <= 0:
            return identity_feat
        keep_mask = (torch.rand(identity_feat.shape[0], 1, device=identity_feat.device) >= self.config.identity_drop_prob)
        return identity_feat * keep_mask.to(dtype=identity_feat.dtype)

    @property
    def residual_max_rad(self) -> float:
        return float(self.config.gate_residual_range) * math.radians(float(self.config.max_delta_deg))

    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rotation_pred.shape[-2:] != (3, 3):
            raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
        if embedding is None:
            raise ValueError("frozen_pose_size_gate_identity_film requires identity embedding input.")

        pose_feat = flatten_rotation_matrix(rotation_pred)
        if embedding.shape[:-1] != pose_feat.shape[:-1]:
            raise ValueError(
                "embedding and rotation_pred batch shapes must match, "
                f"got {tuple(embedding.shape[:-1])} vs {tuple(pose_feat.shape[:-1])}"
            )
        if self.config.normalize_identity_embedding:
            embedding = l2_normalize_embedding(embedding)

        with torch.no_grad():
            delta_base = self.base_model(rotation_pred, embedding=None)

        pose_hidden = self.pose_encoder(pose_feat)
        identity_feat = self.identity_encoder(embedding)
        identity_feat = self._apply_identity_dropout(identity_feat)
        film_hidden = self.film_encoder(identity_feat)
        gamma = self.gamma_out(film_hidden)
        beta = self.beta_out(film_hidden)

        modulation_scale = float(self.config.film_modulation_scale)
        pose_mod = (1.0 + modulation_scale * torch.tanh(gamma)) * pose_hidden + modulation_scale * beta
        delta_film = self.residual_max_rad * torch.tanh(self.delta_head(pose_mod))
        delta_final = delta_base + delta_film
        return delta_final, {
            "delta_base": delta_base,
            "delta_film": delta_film,
        }

    def forward(self, rotation_pred: torch.Tensor, *, embedding: torch.Tensor | None = None) -> torch.Tensor:
        delta, _ = self.forward_with_aux(rotation_pred, embedding=embedding)
        return delta


class FrozenPoseSizeGateIdentityFiLMYawResidualMLP(FrozenPoseSizeGateIdentityFiLMResidualMLP):
    def forward_with_aux(
        self,
        rotation_pred: torch.Tensor,
        *,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        delta_final, aux = super().forward_with_aux(rotation_pred, embedding=embedding)
        delta_base = aux["delta_base"]
        delta_film = aux["delta_film"]

        delta_y_only = torch.zeros_like(delta_film)
        delta_y_only[..., 1:2] = delta_film[..., 1:2]

        delta_out = delta_base + delta_y_only
        return delta_out, {
            "delta_base": delta_base,
            "delta_film": delta_film,
            "delta_film_y_only": delta_y_only,
        }


def build_rotation_residual_model(mode: str, config: RotationResidualMLPConfig) -> nn.Module:
    if mode == "identity_pose" and config.architecture == "identity_gated":
        return GatedIdentityRotationResidualMLP(config)
    if mode == "pose_only_pcr_cali" and config.architecture == "pose_conditioned_residual_field":
        return PoseConditionedResidualFieldMLP(config)
    if mode == "pose_only_pcr_cali_feature_aug" and config.architecture == "pose_conditioned_residual_field_feature_aug":
        return PoseConditionedResidualFieldFeatureAugMLP(config)
    if mode == "pose_only_pcr_cali_moe" and config.architecture == "pose_conditioned_residual_field_moe":
        return MoEPoseConditionedResidualFieldMLP(config)
    if mode == "pose_only_pcr_cali_region_experts" and config.architecture == "frozen_pcrcali_signed_pitch_yaw_region_experts":
        return FrozenPCRCalSignedPitchYawRegionExpertsMLP(config)
    if mode == "pose_only_lrpcrcali" and config.architecture == "pose_conditioned_residual_field_low_rank":
        return LowRankPoseConditionedResidualFieldMLP(config)
    if mode == "pose_only_v1" and config.architecture == "pose_scalar_gate":
        return PoseScalarGatedRotationResidualMLP(config)
    if mode == "pose_only_size_gate" and config.architecture == "pose_size_scalar_gate":
        return PoseSizeScalarGatedRotationResidualMLP(config)
    if mode == "pose_only_size_base" and config.architecture == "pose_size_base":
        return PoseSizeBaseRotationResidualMLP(config)
    if mode == "pose_only_size_gate_v2" and config.architecture == "pose_size_vector_gate":
        return PoseSizeVectorGatedRotationResidualMLP(config)
    if mode == "pose_only_size_gate_trig" and config.architecture == "pose_size_trig_scalar_gate":
        return PoseSizeTrigScalarGatedRotationResidualMLP(config)
    if mode == "pose_only_size_gate_sparse" and config.architecture == "pose_size_sparse_scalar_gate":
        return PoseSizeSparseScalarGatedRotationResidualMLP(config)
    if mode == "pose_only_size_gate_sparse_r" and config.architecture == "pose_size_sparse_roll_scalar_gate":
        return PoseSizeSparseRollScalarGatedRotationResidualMLP(config)
    if mode == "pose_only_pitch_gate" and config.architecture == "pose_pitch_scalar_gate":
        return PosePitchScalarGatedRotationResidualMLP(config)
    if mode == "pose_only_pitch_gate_poly" and config.architecture == "pose_pitch_quadratic_scalar_gate":
        return PosePitchQuadraticScalarGatedRotationResidualMLP(config)
    if mode == "pose_only_pitch_gate_v2" and config.architecture == "pose_pitch_vector_gate":
        return PosePitchVectorGatedRotationResidualMLP(config)
    if mode == "pose_only_coupling_gate_py" and config.architecture == "pose_pitch_yaw_scalar_gate":
        return PosePitchYawCouplingScalarGatedRotationResidualMLP(config)
    if mode == "pose_identity_gate" and config.architecture == "pose_identity_scalar_gate":
        return PoseIdentityScalarGatedRotationResidualMLP(config)
    if mode == "pose_identity_gate_idonly" and config.architecture == "identity_only_scalar_gate":
        return PoseIdentityOnlyScalarGatedRotationResidualMLP(config)
    if mode == "pose_identity_gate_idonly_3d" and config.architecture == "identity_only_vector_gate":
        return PoseIdentityOnlyVectorGatedRotationResidualMLP(config)
    if mode == "pose_only_v1_warm_identity_gate_3d" and config.architecture == "frozen_pose_identity_vector_gate":
        return FrozenPoseIdentityVectorResidualGateMLP(config)
    if mode == "pose_only_pitch_gate_aux_py" and config.architecture == "frozen_pose_pitch_coupling_residual_gate":
        return FrozenPosePitchCouplingResidualGateMLP(config)
    if mode == "pose_only_pitch_gate_aux_py_vec" and config.architecture == "frozen_pose_pitch_coupling_vector_gate":
        return FrozenPosePitchCouplingVectorGateMLP(config)
    if mode == "pose_only_pitch_gate_aux_py_masked" and config.architecture == "frozen_pose_pitch_coupling_residual_gate_masked":
        return FrozenPosePitchCouplingResidualGateMaskedMLP(config)
    if mode == "pose_only_pitch_gate_aux_py_masked_vec" and config.architecture == "frozen_pose_pitch_coupling_vector_gate_masked":
        return FrozenPosePitchCouplingVectorGateMaskedMLP(config)
    if mode == "pose_only_pitch_gate_aux_py_add" and config.architecture == "frozen_pose_pitch_coupling_additive_residual":
        return FrozenPosePitchCouplingAdditiveResidualMLP(config)
    if mode == "pose_only_pitch_gate_aux_py_add_masked" and config.architecture == "frozen_pose_pitch_coupling_additive_residual_masked":
        return FrozenPosePitchCouplingAdditiveResidualMaskedMLP(config)
    if mode == "pose_only_pcr_cali_pose_gate" and config.architecture == "frozen_pose_conditioned_residual_scalar_gate":
        return FrozenPoseConditionedResidualScalarGateMLP(config)
    if mode == "pose_only_pcr_cali_feature_gate" and config.architecture == "frozen_feature_conditioned_residual_scalar_gate":
        return FrozenFeatureConditionedResidualScalarGateMLP(config)
    if mode == "pose_only_pcr_cali_feature_gate" and config.architecture == "frozen_feature_conditioned_residual_vector_gate":
        return FrozenFeatureConditionedResidualVectorGateMLP(config)
    if mode == "pose_only_pcr_cali_feature_gate" and config.architecture == "frozen_axis_feature_conditioned_residual_vector_gate":
        return FrozenAxisFeatureConditionedResidualVectorGateMLP(config)
    if mode == "pose_only_pcr_cali_feature_suppress_gate" and config.architecture == "frozen_feature_conditioned_residual_suppress_gate":
        return FrozenFeatureConditionedResidualSuppressGateMLP(config)
    if mode == "pose_only_pcr_cali_tail" and config.architecture == "frozen_pose_conditioned_tail_residual":
        return FrozenPoseConditionedTailResidualMLP(config)
    if mode == "pose_only_pcr_cali_tail_dir_z" and config.architecture == "frozen_pcrcali_tail_direction_z_residual":
        return FrozenPCRCalTailDirectionalResidualMLP(config)
    if mode == "pose_only_pcr_cali_tail_dir_xz" and config.architecture == "frozen_pcrcali_tail_direction_xz_residual":
        return FrozenPCRCalTailDirectionalResidualMLP(config)
    if mode == "pose_only_pcr_cali_signed_bias" and config.architecture == "frozen_pose_conditioned_signed_bias_residual":
        return FrozenPoseConditionedSignedBiasResidualMLP(config)
    if mode == "pose_only_size_gate_dir_xz" and config.architecture == "frozen_pose_size_gate_direction_xz_residual":
        return FrozenPoseSizeGateDirectionResidualMLP(config)
    if mode == "pose_only_size_gate_dir_z" and config.architecture == "frozen_pose_size_gate_direction_z_residual":
        return FrozenPoseSizeGateDirectionResidualMLP(config)
    if mode == "pose_only_size_gate_dir_zx_pr" and config.architecture == "frozen_pose_size_gate_direction_zx_pr_residual":
        return FrozenPoseSizeGateDirectionResidualMLP(config)
    if mode == "pose_only_size_gate_pose_z_identity_x" and config.architecture == "frozen_pose_size_gate_pose_z_identity_x_residual":
        return FrozenPoseSizeGatePoseZIdentityXResidualMLP(config)
    if mode == "pose_only_size_gate_identity_x_only" and config.architecture == "frozen_pose_size_gate_identity_x_only_residual":
        return FrozenPoseSizeGateIdentityXOnlyResidualMLP(config)
    if mode == "pose_only_size_gate_identity_scalar_gate" and config.architecture == "frozen_pose_size_gate_identity_scalar_gate":
        return FrozenPoseSizeGateIdentityScalarGateMLP(config)
    if mode == "pose_only_size_gate_identity_yaw_gate" and config.architecture == "frozen_pose_size_gate_identity_yaw_gate":
        return FrozenPoseSizeGateIdentityYawGateMLP(config)
    if mode == "pose_only_size_gate_identity_yaw_bias" and config.architecture == "frozen_pose_size_gate_identity_yaw_bias":
        return FrozenPoseSizeGateIdentityYawBiasMLP(config)
    if mode == "pose_only_size_gate_identity_yaw_roll_gate" and config.architecture == "frozen_pose_size_gate_identity_yaw_roll_gate":
        return FrozenPoseSizeGateIdentityYawRollGateMLP(config)
    if mode == "pose_only_size_gate_identity_experts" and config.architecture == "frozen_pose_size_gate_identity_experts":
        return FrozenPoseSizeGateIdentityExpertsMLP(config)
    if mode == "pose_only_size_gate_identity_yz_experts" and config.architecture == "frozen_pose_size_gate_identity_yz_experts":
        return FrozenPoseSizeGateIdentityYZExpertsMLP(config)
    if mode == "pose_only_size_gate_identity_film" and config.architecture == "frozen_pose_size_gate_identity_film":
        return FrozenPoseSizeGateIdentityFiLMResidualMLP(config)
    if mode == "pose_only_size_gate_identity_film_yaw" and config.architecture == "frozen_pose_size_gate_identity_film_yaw":
        return FrozenPoseSizeGateIdentityFiLMYawResidualMLP(config)
    return RotationResidualMLP(config)
