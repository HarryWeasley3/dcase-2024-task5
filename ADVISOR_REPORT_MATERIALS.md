# Advisor Report Materials

## 1. Frozen Baseline

- Fixed eval chain:
  - `query_selection=all_windows_streaming`
  - `timeline_mode=global_grid`
  - `overlap_aggregation=max`
- Result:
  - overall `17.144%`
  - HB `80.90%`
  - PB `7.04%`
  - ME `48.48%`

Key files:

- `baseline_result/`
- `pb_selection_gpu.log`
- `logs/experiments/runs/baseline/2026-03-18_00-44-45/`

## 2. Hard Errors / False Leads That Were Ruled Out

- Eval timeline / coverage / aggregation were not the main issue
- Prototype reference was not the main breakpoint
- Front-end was not the dominant factor
- Mean / worst-case / tail-topk / pairwise-tail prototype objectives were all insufficient
- Deeper plasticity alone did not fix hardest-tail reranking

Key files:

- `upstream_geometry_audit/upstream_geometry_audit.json`
- `pb_failure_audit/pb_failure_layers.json`
- `auc_margin_failure_audit/auc_margin_failure_audit.json`

## 3. Why Prototype Mainline Was Rejected

- Average ranking could improve
- Hardest tail stayed stuck
- `margin gap / margin p95 gap` would not turn into a reliable positive trend
- Even pairwise tail ranking still failed to rerank hardest PB tail

Key files:

- `auc_margin_failure_audit/auc_margin_failure_audit.json`
- `archive/intermediate_diagnostics/tail_objective_audit/tail_objective_audit.json`
- `archive/intermediate_diagnostics/pairwise_tail_objective_audit/pairwise_tail_objective_audit.json`

## 4. Why The Direction Pivoted To Local Matching

- Frozen-space oracle shows remaining headroom
- Dead quartet oracle often prefers `best_single_shot` or local interaction over mean prototype
- Minimal local matching scorer already touches part of that headroom
- Therefore the bottleneck is now scorer form, not just more prototype-loss tuning

Key files:

- `local_matching_direction_audit/local_matching_direction_merged.json`
- `local_matching_direction_audit/local_matching_direction_summary.csv`
- `audit_local_matching_direction.py`

## 5. Most Important Files To Show

1. `baseline_result/`
2. `upstream_geometry_audit/upstream_geometry_audit.json`
3. `pb_failure_audit/pb_failure_layers.json`
4. `negative_structure_audit/negative_structure_audit.json`
5. `hardneg_falsepositive_audit/hardneg_falsepositive_audit.json`
6. `auc_margin_failure_audit/auc_margin_failure_audit.json`
7. `local_matching_direction_audit/local_matching_direction_merged.json`
8. `local_matching_direction_audit/local_matching_direction_summary.csv`
9. `audit_upstream_geometry.py`
10. `audit_local_matching_direction.py`

## 6. Single Final Direction

- Decision: `B`
- Next mainline:
  - `local matching / support-query interaction`
