from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


AXES = ("yaw", "pitch", "roll")


def wrap_angle_deg_np(values) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return (values + 180.0) % 360.0 - 180.0


def wrap_angle_deg_torch(values: torch.Tensor) -> torch.Tensor:
    return torch.remainder(values + 180.0, 360.0) - 180.0


def per_identity_summary(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for subject_id, group in df.groupby("subject_id", sort=True):
        row = {"subject_id": str(subject_id), "num_samples": int(len(group))}
        for method in methods:
            geo = group[f"{method}_geodesic_deg"].to_numpy(dtype=np.float32)
            row[f"{method}_geodesic_mean"] = float(np.mean(geo))
            row[f"{method}_geodesic_median"] = float(np.median(geo))
            for axis in AXES:
                signed = group[f"{method}_{axis}_error"].to_numpy(dtype=np.float32)
                row[f"{method}_{axis}_mean_signed_error"] = float(np.mean(signed))
                row[f"{method}_{axis}_mae"] = float(np.mean(np.abs(signed)))
            delta_norm_col = f"{method}_delta_norm_deg"
            if delta_norm_col in group.columns:
                row[f"{method}_delta_norm_deg_mean"] = float(group[delta_norm_col].mean())

        if "baseline" in methods:
            baseline_geo = row["baseline_geodesic_mean"]
            for method in methods:
                if method == "baseline":
                    continue
                row[f"{method}_geodesic_improvement_mean"] = baseline_geo - row[f"{method}_geodesic_mean"]
        rows.append(row)

    return pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)


def global_metrics(df: pd.DataFrame, methods: list[str], per_identity_df: pd.DataFrame) -> dict:
    out = {}
    baseline_geo = df["baseline_geodesic_deg"].to_numpy(dtype=np.float32) if "baseline" in methods else None

    for method in methods:
        geo = df[f"{method}_geodesic_deg"].to_numpy(dtype=np.float32)
        values = {
            "geodesic_mean": float(np.mean(geo)),
            "geodesic_median": float(np.median(geo)),
            "geodesic_p90": float(np.percentile(geo, 90)),
            "per_identity_geodesic_variance": float(per_identity_df[f"{method}_geodesic_mean"].var(ddof=0)),
        }
        for axis in AXES:
            signed = df[f"{method}_{axis}_error"].to_numpy(dtype=np.float32)
            values[f"{axis}_mae"] = float(np.mean(np.abs(signed)))
            values[f"{axis}_mean_signed_error"] = float(np.mean(signed))
        delta_norm_col = f"{method}_delta_norm_deg"
        if delta_norm_col in df.columns:
            values["delta_norm_deg_mean"] = float(df[delta_norm_col].mean())
        if baseline_geo is not None and method != "baseline":
            improvement = baseline_geo - geo
            values["geodesic_improvement_mean"] = float(np.mean(improvement))
            values["geodesic_improvement_median"] = float(np.median(improvement))
        out[method] = values

    return out


def save_metrics_json(path: str | Path, metrics: dict) -> None:
    Path(path).write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
