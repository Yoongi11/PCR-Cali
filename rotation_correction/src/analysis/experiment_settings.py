from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[3]

# One label for this frozen-PCR-Cali analysis family. Change this single value
# if the paper/report uses a different final experiment tag.
EXPERIMENT_TAG = "pcr_cali_frozen_v1"

DEFAULT_METHOD_PREFIX = "pose_only_pcr_cali"
DEFAULT_MULTIPLY_SIDE = "left"
DEFAULT_MIN_BIN_COUNT = 20
DEFAULT_AXIS_BIN_EDGES = (-90.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 90.0)
DEFAULT_VARIANCE_SHRINKAGE_AXES = "pitch,yaw,roll"
DEFAULT_VARIANCE_SHRINKAGE_BINS = 4
DEFAULT_VARIANCE_SMOOTHING_K = 50.0
DEFAULT_ALPHA_MIN = 0.20
DEFAULT_VARIANCE_LAMBDA_VALUES = "0,0.05,0.1,0.2,0.25,0.5,1.0"


@dataclass(frozen=True)
class SplitPaths:
    train: Path
    val: Path
    test: Path


@dataclass(frozen=True)
class ExperimentSetting:
    name: str
    display_name: str
    dataset: str
    backbone: str
    per_sample_candidates: tuple[Path, ...]
    feature_input_candidates: tuple[Path, ...]
    gt_analysis_candidates: tuple[Path, ...]
    fold_paths: tuple[SplitPaths, ...]
    search_keywords: tuple[str, ...]

    @property
    def input_candidates(self) -> tuple[Path, ...]:
        return self.feature_input_candidates


def _fold_paths(root: Path, fold_ids: Iterable[int]) -> tuple[SplitPaths, ...]:
    return tuple(
        SplitPaths(
            train=root / f"fold_{fold}" / "base_eval" / "train" / "per_sample.csv",
            val=root / f"fold_{fold}" / "base_eval" / "val" / "per_sample.csv",
            test=root / f"fold_{fold}" / "base_eval" / "test" / "per_sample.csv",
        )
        for fold in fold_ids
    )


SETTING_CONFIGS: tuple[ExperimentSetting, ...] = (
    ExperimentSetting(
        name="biwi_tokenhpe",
        display_name="BIWI / TokenHPE",
        dataset="BIWI",
        backbone="TokenHPE",
        per_sample_candidates=(
            REPO_ROOT / "rotation_correction" / "runs" / "eval" / "main_pose_only_pcr_cali_v1_compare" / "per_sample.csv",
            REPO_ROOT / "rotation_correction" / "runs" / "results" / "main_test" / "per_sample.csv",
        ),
        feature_input_candidates=(
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "analysis"
            / "main_tokenhpe_biwi_direction_reliability_features_v2_tta_disagreement"
            / "per_sample_with_direction_quality.csv",
            REPO_ROOT / "rotation_correction" / "runs" / "eval" / "main_pose_only_pcr_cali_v1_compare" / "per_sample.csv",
        ),
        gt_analysis_candidates=(
            REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "main_pose_only_pcr_cali_residual_structure_v1",
        ),
        fold_paths=_fold_paths(
            REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "suppress_only_gate_biwi_tokenhpe_v1" / "_prepared",
            (1,),
        ),
        search_keywords=("main", "pose", "pcr", "cali"),
    ),
    ExperimentSetting(
        name="biwi_6drepnet",
        display_name="BIWI / 6DRepNet",
        dataset="BIWI",
        backbone="6DRepNet",
        per_sample_candidates=(
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "eval"
            / "external_6drepnet300wlp_biwi_pose_only_pcr_cali_v1_compare"
            / "per_sample.csv",
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "results"
            / "external_6drepnet300wlp_biwi_pcrcali_tta_gate_v1_compare"
            / "per_sample.csv",
        ),
        feature_input_candidates=(
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "analysis"
            / "external_6drepnet300wlp_biwi_direction_reliability_features_v3_tta_disagreement"
            / "per_sample_with_direction_quality.csv",
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "eval"
            / "external_6drepnet300wlp_biwi_pose_only_pcr_cali_v1_compare"
            / "per_sample.csv",
        ),
        gt_analysis_candidates=(
            REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "external_6drepnet300wlp_biwi_pcrcali_residual_structure_v1",
        ),
        fold_paths=_fold_paths(
            REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "suppress_only_gate_biwi_6drepnet_v1" / "_prepared",
            (1,),
        ),
        search_keywords=("external", "6drepnet", "biwi", "pcr", "cali"),
    ),
    ExperimentSetting(
        name="aflw2000_tokenhpe",
        display_name="AFLW2000 / TokenHPE",
        dataset="AFLW2000",
        backbone="TokenHPE",
        per_sample_candidates=(
            REPO_ROOT / "rotation_correction" / "runs" / "results" / "aflw2000_tokenhpe_pcrcali_oof" / "per_sample.csv",
        ),
        feature_input_candidates=(
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "analysis"
            / "aflw2000_tokenhpe_direction_reliability_features_v1_tta_disagreement"
            / "per_sample_with_direction_quality.csv",
            REPO_ROOT / "rotation_correction" / "runs" / "results" / "aflw2000_tokenhpe_pcrcali_oof" / "per_sample.csv",
        ),
        gt_analysis_candidates=(
            REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "aflw2000_tokenhpe_pcrcali_residual_structure_v1",
        ),
        fold_paths=_fold_paths(
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "analysis"
            / "suppress_only_gate_aflw2000_tokenhpe_v1"
            / "_prepared",
            (1, 2, 3, 4, 5),
        ),
        search_keywords=("aflw2000", "tokenhpe", "pcrcali"),
    ),
    ExperimentSetting(
        name="aflw2000_6drepnet",
        display_name="AFLW2000 / 6DRepNet",
        dataset="AFLW2000",
        backbone="6DRepNet",
        per_sample_candidates=(
            REPO_ROOT / "rotation_correction" / "runs" / "results" / "aflw2000_6drepnet_pcrcali_oof" / "per_sample.csv",
        ),
        feature_input_candidates=(
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "analysis"
            / "aflw2000_6drepnet_direction_reliability_features_v1_tta_disagreement"
            / "per_sample_with_direction_quality.csv",
            REPO_ROOT / "rotation_correction" / "runs" / "results" / "aflw2000_6drepnet_pcrcali_oof" / "per_sample.csv",
        ),
        gt_analysis_candidates=(
            REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "aflw2000_6drepnet_pcrcali_residual_structure_v1",
        ),
        fold_paths=_fold_paths(
            REPO_ROOT
            / "rotation_correction"
            / "runs"
            / "analysis"
            / "suppress_only_gate_aflw2000_6drepnet_v1"
            / "_prepared",
            (1, 2, 3, 4, 5),
        ),
        search_keywords=("aflw2000", "6drepnet", "pcrcali"),
    ),
)

SETTING_BY_NAME = {setting.name: setting for setting in SETTING_CONFIGS}
