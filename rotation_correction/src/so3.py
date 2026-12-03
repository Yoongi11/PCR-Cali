from __future__ import annotations

import math

import torch


def _check_last_dim_is_three(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.shape[-1] != 3:
        raise ValueError(f"{name} must have last dimension 3, got shape={tuple(tensor.shape)}")


def skew_symmetric(rotvec: torch.Tensor) -> torch.Tensor:
    _check_last_dim_is_three(rotvec, name="rotvec")
    x = rotvec[..., 0]
    y = rotvec[..., 1]
    z = rotvec[..., 2]
    zero = torch.zeros_like(x)
    return torch.stack(
        [
            zero,
            -z,
            y,
            z,
            zero,
            -x,
            -y,
            x,
            zero,
        ],
        dim=-1,
    ).reshape(rotvec.shape[:-1] + (3, 3))


def vee(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"matrix must have trailing shape (3, 3), got shape={tuple(matrix.shape)}")
    return torch.stack(
        [
            matrix[..., 2, 1],
            matrix[..., 0, 2],
            matrix[..., 1, 0],
        ],
        dim=-1,
    )


def _broadcast_identity(batch_shape: tuple[int, ...], *, device, dtype) -> torch.Tensor:
    eye = torch.eye(3, device=device, dtype=dtype)
    return eye.expand(batch_shape + (3, 3))


def _sin_over_x(x: torch.Tensor, eps: float) -> torch.Tensor:
    x_sq = x * x
    safe_x = torch.where(x.abs() > eps, x, torch.ones_like(x))
    return torch.where(
        x.abs() > eps,
        torch.sin(x) / safe_x,
        1.0 - x_sq / 6.0 + x_sq * x_sq / 120.0,
    )


def _one_minus_cos_over_x_sq(x: torch.Tensor, eps: float) -> torch.Tensor:
    x_sq = x * x
    safe_x_sq = torch.where(x.abs() > eps, x_sq, torch.ones_like(x_sq))
    return torch.where(
        x.abs() > eps,
        (1.0 - torch.cos(x)) / safe_x_sq,
        0.5 - x_sq / 24.0 + x_sq * x_sq / 720.0,
    )


def so3_exp_map(rotvec: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    _check_last_dim_is_three(rotvec, name="rotvec")
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    hat = skew_symmetric(rotvec)
    hat_sq = hat @ hat
    eye = _broadcast_identity(rotvec.shape[:-1], device=rotvec.device, dtype=rotvec.dtype)
    a = _sin_over_x(theta, eps).unsqueeze(-1)
    b = _one_minus_cos_over_x_sq(theta, eps).unsqueeze(-1)
    return eye + a * hat + b * hat_sq


def _axis_from_rotation_near_pi(rotation: torch.Tensor, eps: float) -> torch.Tensor:
    diag = torch.diagonal(rotation, dim1=-2, dim2=-1)
    axis_x = torch.sqrt(torch.clamp((diag[..., 0] + 1.0) * 0.5, min=0.0))
    axis_y = torch.sqrt(torch.clamp((diag[..., 1] + 1.0) * 0.5, min=0.0))
    axis_z = torch.sqrt(torch.clamp((diag[..., 2] + 1.0) * 0.5, min=0.0))

    axis = torch.zeros(rotation.shape[:-2] + (3,), dtype=rotation.dtype, device=rotation.device)
    max_index = torch.argmax(diag, dim=-1)

    choose_x = max_index == 0
    choose_y = max_index == 1
    choose_z = max_index == 2

    if torch.any(choose_x):
        denom = 4.0 * axis_x[choose_x] + eps
        axis[choose_x, 0] = axis_x[choose_x]
        axis[choose_x, 1] = (rotation[choose_x, 0, 1] + rotation[choose_x, 1, 0]) / denom
        axis[choose_x, 2] = (rotation[choose_x, 0, 2] + rotation[choose_x, 2, 0]) / denom

    if torch.any(choose_y):
        denom = 4.0 * axis_y[choose_y] + eps
        axis[choose_y, 0] = (rotation[choose_y, 0, 1] + rotation[choose_y, 1, 0]) / denom
        axis[choose_y, 1] = axis_y[choose_y]
        axis[choose_y, 2] = (rotation[choose_y, 1, 2] + rotation[choose_y, 2, 1]) / denom

    if torch.any(choose_z):
        denom = 4.0 * axis_z[choose_z] + eps
        axis[choose_z, 0] = (rotation[choose_z, 0, 2] + rotation[choose_z, 2, 0]) / denom
        axis[choose_z, 1] = (rotation[choose_z, 1, 2] + rotation[choose_z, 2, 1]) / denom
        axis[choose_z, 2] = axis_z[choose_z]

    axis = axis / torch.clamp(torch.linalg.norm(axis, dim=-1, keepdim=True), min=eps)
    return axis


def so3_log_map(rotation: torch.Tensor, eps: float = 1e-4, acos_eps: float = 1e-7) -> torch.Tensor:
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"rotation must have trailing shape (3, 3), got shape={tuple(rotation.shape)}")

    trace = rotation[..., 0, 0] + rotation[..., 1, 1] + rotation[..., 2, 2]
    # Keep acos away from +/-1 so the backward pass does not hit the
    # singular derivative at identity / pi neighborhoods during training.
    cos_theta = torch.clamp((trace - 1.0) * 0.5, min=-1.0 + acos_eps, max=1.0 - acos_eps)
    theta = torch.acos(cos_theta)

    skew_part = 0.5 * (rotation - rotation.transpose(-1, -2))
    base = vee(skew_part)
    scale = torch.where(
        theta.abs() > eps,
        theta / torch.clamp(torch.sin(theta), min=eps),
        1.0 + (theta * theta) / 6.0 + 7.0 * (theta**4) / 360.0,
    )
    rotvec = scale.unsqueeze(-1) * base

    near_pi = (math.pi - theta).abs() <= 1e-3
    if torch.any(near_pi):
        axis = _axis_from_rotation_near_pi(rotation[near_pi], eps)
        rotvec[near_pi] = theta[near_pi].unsqueeze(-1) * axis

    return rotvec


def apply_rotation_residual(
    rotation_pred: torch.Tensor,
    delta_rotvec: torch.Tensor,
    *,
    multiply_side: str = "left",
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rotation_pred.shape[-2:] != (3, 3):
        raise ValueError(f"rotation_pred must have trailing shape (3, 3), got shape={tuple(rotation_pred.shape)}")
    _check_last_dim_is_three(delta_rotvec, name="delta_rotvec")
    if rotation_pred.shape[:-2] != delta_rotvec.shape[:-1]:
        raise ValueError(
            "rotation_pred and delta_rotvec batch shapes must match, "
            f"got {tuple(rotation_pred.shape[:-2])} vs {tuple(delta_rotvec.shape[:-1])}"
        )

    delta_rotation = so3_exp_map(delta_rotvec, eps=eps)
    if multiply_side == "left":
        rotation_final = delta_rotation @ rotation_pred
    elif multiply_side == "right":
        rotation_final = rotation_pred @ delta_rotation
    else:
        raise ValueError(f"Unsupported multiply_side: {multiply_side}")
    return rotation_final, delta_rotation


def geodesic_distance_rad(rotation_a: torch.Tensor, rotation_b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    if rotation_a.shape[-2:] != (3, 3) or rotation_b.shape[-2:] != (3, 3):
        raise ValueError("rotation_a and rotation_b must both end with shape (3, 3)")
    rel = rotation_a.transpose(-1, -2) @ rotation_b
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = (trace - 1.0) * 0.5
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0)
    return torch.acos(cos_theta)


def geodesic_distance_deg(rotation_a: torch.Tensor, rotation_b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    return geodesic_distance_rad(rotation_a, rotation_b, eps=eps) * (180.0 / math.pi)


def geodesic_distance_rad_loss(rotation_a: torch.Tensor, rotation_b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    if rotation_a.shape[-2:] != (3, 3) or rotation_b.shape[-2:] != (3, 3):
        raise ValueError("rotation_a and rotation_b must both end with shape (3, 3)")
    rel = rotation_a.transpose(-1, -2) @ rotation_b
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = (trace - 1.0) * 0.5
    # Keep the acos input away from +1 during training so the backward pass
    # does not hit the singular derivative at acos(1).
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)
    return torch.acos(cos_theta)


def residual_rotvec_gt(
    rotation_gt: torch.Tensor,
    rotation_pred: torch.Tensor,
    *,
    multiply_side: str = "left",
    eps: float = 1e-4,
) -> torch.Tensor:
    if multiply_side == "left":
        delta_rotation = rotation_gt @ rotation_pred.transpose(-1, -2)
    elif multiply_side == "right":
        delta_rotation = rotation_pred.transpose(-1, -2) @ rotation_gt
    else:
        raise ValueError(f"Unsupported multiply_side: {multiply_side}")
    return so3_log_map(delta_rotation, eps=eps)
