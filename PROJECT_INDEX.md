# Project Index

## Current Status

- Task: DCASE 2024 Task 5
- Frozen eval baseline is fixed and should remain unchanged:
  - `query_selection=all_windows_streaming`
  - `timeline_mode=global_grid`
  - `overlap_aggregation=max`
- Frozen baseline result:
  - overall `17.144%`
  - HB `80.90%`
  - PB `7.04%`
  - ME `48.48%`
- Current direction decision:
  - Pivot from `prototype-distance` optimization to `local matching / support-query interaction`

## Main Project Area

These paths remain in the main project root because they are either required to run the project, required to reproduce the frozen baseline, or part of the final evidence chain.

### Core code and configs

- `src/`
- `configs/`
- `train.py`
- `evaluate.py`
- `data_preparation.py`
- `extract_features.py`
- `debug_evidence_eval.py`
- `requirements.txt`
- `setup.cfg`
- `run.sh`

### Frozen baseline assets

- `logs/experiments/runs/baseline/2026-03-18_00-44-45/`
  - canonical baseline checkpoint location
- `baseline_result/`
- `pb_selection_gpu.log`
- `timeline_full_gpu.log`
- `ckpt/`

### Key evidence-chain audits

- `upstream_geometry_audit/`
- `pb_failure_audit/`
- `hard_negative_coverage_audit/`
- `negative_structure_audit/`
- `hardneg_falsepositive_audit/`
- `auc_margin_failure_audit/`
- `local_matching_direction_audit/`

### Key audit scripts kept in root

- `audit_upstream_geometry.py`
- `audit_pb_failure_layers.py`
- `audit_hard_negative_coverage.py`
- `audit_negative_structure.py`
- `audit_hardneg_falsepositives.py`
- `audit_auc_margin_failure.py`
- `audit_local_matching_direction.py`

## Archive Layout

Archived items were moved out of the main root to reduce clutter without losing reproducibility.

### `archive/legacy_experiments/`

- `training_intervention_runs/`
- `plasticity_audit/`
- `plasticity_control_e6_b120/`
- `plasticity_tail_e6_b120/`

These are failed or superseded training-line experiments from the prototype-distance branch.

### `archive/intermediate_diagnostics/`

- `duration_aware_audit/`
- `frontend_resolution_audit/`
- `physical_acoustic_audit/`
- `pushpull_scale_audit/`
- `sequence_loss_diagnostics/`
- `tail_objective_audit/`
- `pairwise_tail_objective_audit/`
- `worstcase_bg_objective_audit/`
- `overlap_compare_out/`
- `query_selection_out*/`
- `timeline_compare_out/`
- `debug_evidence_out/`
- `prob_comb/`

These are intermediate diagnostics or one-off outputs that are no longer the main decision path.

### `archive/legacy_logs/`

- `baseline_unused_runs/`
- `evaluations/`
- `smoke_runs/`
- `top_level/`

These preserve old logs and evaluation runs. The only baseline run intentionally left in place is:

- `logs/experiments/runs/baseline/2026-03-18_00-44-45/`

### `archive/legacy_scripts/`

Old comparison / finetune / failed-line scripts were archived here. They are still available for reference but are no longer the recommended entry point.

### `archive/legacy_notes/`

Old ad hoc notes, temporary summaries, and debugging writeups were archived here.

### `archive/oneoff_outputs/`

Temporary figures, test arrays, and quick regression outputs were moved here.

## Frozen Baseline and Key Evidence

### Frozen baseline

- Baseline run:
  - `logs/experiments/runs/baseline/2026-03-18_00-44-45/`
- Summary figures/logs:
  - `baseline_result/`
  - `pb_selection_gpu.log`

### Upstream separation evidence

- `upstream_geometry_audit/upstream_geometry_audit.json`
- `upstream_geometry_audit/upstream_geometry_summary.csv`

### PB failure / hard-negative evidence

- `pb_failure_audit/pb_failure_layers.json`
- `pb_failure_audit/full_sanity_max.json`
- `negative_structure_audit/negative_structure_audit.json`
- `hardneg_falsepositive_audit/hardneg_falsepositive_audit.json`
- `hard_negative_coverage_audit/hard_negative_proto_gtlike_coverage.json`

### Tail-failure evidence

- `auc_margin_failure_audit/auc_margin_failure_audit.json`

### Final direction decision

- `local_matching_direction_audit/local_matching_direction_merged.json`
- `local_matching_direction_audit/local_matching_direction_summary.csv`

## Why Local Matching Won

- Prototype-line objectives could improve average ranking but not the hardest tail.
- Oracle diagnostics showed the frozen representation still has headroom.
- In dead quartet, oracle often preferred `best_single_shot` or local interaction over mean prototype.
- The minimal local matching scorer was not yet production-ready, but it already touched the same headroom direction.
- Therefore the next stage should not add more prototype-loss variants; it should build a new local matching / support-query interaction scorer.

## Where To Continue Next

Recommended starting points for the next phase:

1. `audit_local_matching_direction.py`
   - frozen offline scorer comparison
2. `debug_evidence_eval.py`
   - reusable frozen dataset/model loading helpers
3. `src/models/`
   - implement the next scorer here as a new local matching branch
4. `logs/experiments/runs/baseline/2026-03-18_00-44-45/checkpoints/epoch_020_val_acc_0.98.ckpt`
   - frozen baseline initialization point

Suggested next development branch:

- Keep frozen eval unchanged.
- Build a minimal trainable local matching scorer.
- Compare it first against the same dead quartet / controls set before any full training.
