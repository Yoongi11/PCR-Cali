# PCR-Cali and TTA Reliability

Core experiment source for post-hoc head-pose calibration on frozen TokenHPE
and 6DRepNet predictions. This source snapshot preserves the original module
names and checkpoint compatibility. It excludes datasets, images, weights,
generated results, and unrelated plotting scripts.

## Method

PCR-Cali maps the predicted pose to a bounded three-dimensional residual using
a pose-conditioned MLP. Its full input has 12 features: three normalized Euler
angles, six sine/cosine terms, and three angle interactions. Corrections act on
the left: `R_pcr = Exp(delta) @ R_pred`.

The reliability branch learns a residual scale from training out-of-fold (OOF)
predictions: `R_final = Exp(alpha * delta) @ R_pred`. Ground truth is used to
construct training targets and evaluate errors; inference features use model
predictions and TTA responses. The nested experiment runner generates inner
OOF predictions before fitting the reliability regressor.

For each TTA group, drift is `Log(R_aug @ R_original.T)`. The standard deviation
feature is the L2 norm of the three component-wise standard deviations
(`ddof=0`). Range and maximum are computed across drift-vector norms. Alignment
features compare drift direction with the PCR residual. Angular magnitudes
reported with a `_deg` suffix are in degrees; residual components are radians.

## Install

Use Python 3.10 or newer, install PyTorch for your hardware, then run:

```bash
python -m pip install -r requirements.txt
python -m rotation_correction.src.train_rotation_residual --help
python -m rotation_correction.src.evaluate_rotation_residual --help
python -m rotation_correction.src.analysis.aflw2000_pcrcali_rf_nested_oof_v1 --help
```

Run commands from this repository root.

## Train PCR-Cali from exported predictions

Input CSVs require `R_pred_00` through `R_pred_22` and `R_gt_00` through
`R_gt_22`. Preserve image/sample identifiers and the original split protocol.
Consult the command help for additional metadata and evaluation options.

```bash
python -m rotation_correction.src.train_rotation_residual --mode pose_only_pcr_cali --architecture pose_conditioned_residual_field --train-csv data/train.csv --val-csv data/val.csv --out-dir outputs/pcr --hidden-dims 64,64 --dropout 0.1 --max-delta-deg 12 --multiply-side left --loss-mode geodesic --epochs 40 --batch-size 256 --lr 0.001
```

This is a configuration example from an inspected BIWI inner checkpoint, not
a claim that all dataset/backbone experiments share identical hyperparameters.
Restore the corresponding experiment configuration for exact reproduction.

## Experiment entry points

| Purpose | Module under `rotation_correction.src` |
|---|---|
| SO(3) geometry | `so3` |
| PCR-Cali model | `models` (`PoseConditionedResidualFieldMLP`) |
| Training / evaluation | `train_rotation_residual`, `evaluate_rotation_residual` |
| TTA perturbation inference | `analysis.export_sourcewise_tta_rotations` |
| Drift statistics and alignment | `analysis.hpe_aware_tta_reliability_v1` |
| Nested OOF reliability training | `analysis.aflw2000_pcrcali_rf_nested_oof_v1` |
| Formal TTA feature ablation | `analysis.tta_feature_ablation_442` |

The nested runner supports all four dataset/backbone settings despite its
historical AFLW-specific filename. Paths and split definitions are recorded in
its `SETTING_CONFIGS` and `analysis/experiment_settings.py`. These defaults
refer to the original experiment layout; adapt them to your exported data and
checkpoint locations before launching the full pipeline. Backbone inference
also requires the original TokenHPE/6DRepNet code and pretrained weights;
they are not bundled in this calibration source snapshot.

## Implementation and Version Information

The final framework consists of two components:

- **PCR-Cali:** A pose-conditioned residual calibration module that uses 12-dimensional pose features, including normalized angles, trigonometric terms, and pairwise interactions, to learn rotation corrections on SO(3).
- **Full Gate:** A reliability-aware correction-strength modulation mechanism that combines predicted pose features, PCR-Cali corrections, and an 11-dimensional TTA descriptor. The TTA descriptor contains three stability statistics and eight directional features extracted from four fixed augmented views. A random forest regressor predicts sample-wise correction strengths, with out-of-fold (OOF) predictions used during training.

The repository retains additional experimental and ablation scripts for reference. The configurations and procedures used to reproduce the reported results should follow the final experimental settings described in the paper.
