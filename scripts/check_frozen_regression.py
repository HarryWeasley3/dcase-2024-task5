#!/usr/bin/env python3
import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _collect_csvs(root_dir: str, pattern: str) -> Dict[str, str]:
    files = glob.glob(os.path.join(root_dir, "**", pattern), recursive=True)
    return {os.path.relpath(path, root_dir): path for path in files}


def _collect_eval_raw(root_dir: str) -> Dict[str, str]:
    return _collect_csvs(root_dir, "Eval_raw.csv")


def _collect_canonical_postproc(root_dir: str) -> Dict[str, str]:
    return _collect_csvs(root_dir, "Eval_*_canonical_postproc*.csv")


def _collect_prob_comb(root_dir: str) -> Dict[str, str]:
    return _collect_csvs(root_dir, "*.npy")


def _load_eval_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["Audiofilename", "Starttime", "Endtime"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df[required].sort_values(required).reset_index(drop=True)


def _compare_eval_csv(
    baseline_path: str,
    candidate_path: str,
    tol: float,
) -> Tuple[bool, str]:
    base = _load_eval_csv(baseline_path)
    cand = _load_eval_csv(candidate_path)
    if len(base) != len(cand):
        return False, f"row_count mismatch: baseline={len(base)} candidate={len(cand)}"
    if not base["Audiofilename"].equals(cand["Audiofilename"]):
        return False, "Audiofilename sequence mismatch after sorting"
    start_diff = (
        np.max(np.abs(base["Starttime"].to_numpy() - cand["Starttime"].to_numpy()))
        if len(base)
        else 0.0
    )
    end_diff = (
        np.max(np.abs(base["Endtime"].to_numpy() - cand["Endtime"].to_numpy()))
        if len(base)
        else 0.0
    )
    if start_diff > tol or end_diff > tol:
        return (
            False,
            f"time diff exceeds tol={tol}: rows={len(base)} "
            f"max_start_diff={start_diff:.8f}, max_end_diff={end_diff:.8f}",
        )
    return True, (
        f"OK rows={len(base)} max_start_diff={start_diff:.8f} "
        f"max_end_diff={end_diff:.8f}"
    )


def _compare_csv_collection(
    label: str,
    baseline_files: Dict[str, str],
    candidate_files: Dict[str, str],
    tol: float,
) -> int:
    failed = 0
    baseline_keys = set(baseline_files.keys())
    candidate_keys = set(candidate_files.keys())
    common = sorted(baseline_keys & candidate_keys)

    print(f"[INFO] {label} files baseline={len(baseline_keys)} candidate={len(candidate_keys)}")
    if len(common) == 0:
        print(f"[FAIL] no common {label} files found.")
        return 1

    for rel in common:
        ok, msg = _compare_eval_csv(
            baseline_path=baseline_files[rel],
            candidate_path=candidate_files[rel],
            tol=tol,
        )
        print(f"[{'OK' if ok else 'FAIL'}] {label} {rel}: {msg}")
        if not ok:
            failed += 1

    missing_in_candidate = sorted(baseline_keys - candidate_keys)
    missing_in_baseline = sorted(candidate_keys - baseline_keys)
    if missing_in_candidate:
        failed += 1
        print(f"[FAIL] missing {label} in candidate (showing up to 5): {missing_in_candidate[:5]}")
    if missing_in_baseline:
        failed += 1
        print(f"[FAIL] extra {label} in candidate (showing up to 5): {missing_in_baseline[:5]}")
    return failed


def _numeric_dict(payload: dict) -> Dict[str, float]:
    return {
        str(key): float(value)
        for key, value in payload.items()
        if isinstance(value, (float, int))
    }


def _collect_reports(root_dir: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    reports = glob.glob(os.path.join(root_dir, "**", "Evaluation_report_*.json"), recursive=True)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for path in reports:
        try:
            with open(path, "r") as f:
                payload = json.load(f)
            team_name = str(payload.get("team_name", ""))
            if not team_name:
                continue
            subset_scores = {}
            for subset_name, subset_payload in payload.get("scores_per_subset", {}).items():
                if isinstance(subset_payload, dict):
                    subset_scores[str(subset_name)] = _numeric_dict(subset_payload)
            out[team_name] = {
                "overall_scores": _numeric_dict(payload.get("overall_scores", {})),
                "scores_per_subset": subset_scores,
            }
        except Exception:
            continue
    return out


def _compare_metric_dict(
    label: str,
    baseline_metrics: Dict[str, float],
    candidate_metrics: Dict[str, float],
    tol: float,
) -> Tuple[bool, str]:
    common_metrics = sorted(set(baseline_metrics.keys()) & set(candidate_metrics.keys()))
    if len(common_metrics) == 0:
        return False, f"{label} has no common metrics"
    worst = 0.0
    worst_key = common_metrics[0]
    for key in common_metrics:
        diff = abs(baseline_metrics[key] - candidate_metrics[key])
        if diff > worst:
            worst = diff
            worst_key = key
    if worst > tol:
        return False, f"{label} diff>{tol}: {worst_key}={worst:.8f}"
    return True, f"{label} max_diff={worst:.8f} ({worst_key})"


def _compare_reports(
    baseline_reports: Dict[str, Dict[str, Dict[str, float]]],
    candidate_reports: Dict[str, Dict[str, Dict[str, float]]],
    tol: float,
) -> int:
    failed = 0
    common_teams = sorted(set(baseline_reports.keys()) & set(candidate_reports.keys()))
    if len(common_teams) == 0:
        print("[FAIL] no common evaluation report team_name found.")
        return 1

    for team_name in common_teams:
        overall_ok, overall_msg = _compare_metric_dict(
            label=f"{team_name}/overall_scores",
            baseline_metrics=baseline_reports[team_name]["overall_scores"],
            candidate_metrics=candidate_reports[team_name]["overall_scores"],
            tol=tol,
        )
        print(f"[{'OK' if overall_ok else 'FAIL'}] {overall_msg}")
        if not overall_ok:
            failed += 1

        baseline_subsets = baseline_reports[team_name]["scores_per_subset"]
        candidate_subsets = candidate_reports[team_name]["scores_per_subset"]
        common_subsets = sorted(set(baseline_subsets.keys()) & set(candidate_subsets.keys()))
        if len(common_subsets) == 0:
            print(f"[FAIL] {team_name} has no common scores_per_subset entries.")
            failed += 1
            continue
        for subset_name in common_subsets:
            subset_ok, subset_msg = _compare_metric_dict(
                label=f"{team_name}/scores_per_subset/{subset_name}",
                baseline_metrics=baseline_subsets[subset_name],
                candidate_metrics=candidate_subsets[subset_name],
                tol=tol,
            )
            print(f"[{'OK' if subset_ok else 'FAIL'}] {subset_msg}")
            if not subset_ok:
                failed += 1

        missing_subset_in_candidate = sorted(set(baseline_subsets.keys()) - set(candidate_subsets.keys()))
        missing_subset_in_baseline = sorted(set(candidate_subsets.keys()) - set(baseline_subsets.keys()))
        if missing_subset_in_candidate:
            failed += 1
            print(
                f"[FAIL] {team_name} missing subset scores in candidate: "
                f"{missing_subset_in_candidate[:5]}"
            )
        if missing_subset_in_baseline:
            failed += 1
            print(
                f"[FAIL] {team_name} extra subset scores in candidate: "
                f"{missing_subset_in_baseline[:5]}"
            )
    return failed


def _compare_prob_comb(
    baseline_files: Dict[str, str],
    candidate_files: Dict[str, str],
    tol: float,
) -> int:
    failed = 0
    baseline_prob = {
        rel: path for rel, path in baseline_files.items() if rel.startswith("prob_comb/")
    }
    candidate_prob = {
        rel: path for rel, path in candidate_files.items() if rel.startswith("prob_comb/")
    }
    common = sorted(set(baseline_prob.keys()) & set(candidate_prob.keys()))
    if len(common) == 0:
        print("[INFO] no common prob_comb/*.npy artifacts found; skipped shape check.")
        return 0

    for rel in common:
        base = np.load(baseline_prob[rel], mmap_mode="r")
        cand = np.load(candidate_prob[rel], mmap_mode="r")
        if base.shape != cand.shape:
            print(f"[FAIL] prob_comb shape mismatch {rel}: baseline={base.shape} candidate={cand.shape}")
            failed += 1
            continue
        msg = f"prob_comb shape OK {rel}: shape={base.shape}"
        if base.size == cand.size and base.size > 0:
            diff = float(np.max(np.abs(np.asarray(base) - np.asarray(cand))))
            msg += f" max_abs_diff={diff:.8f}"
            if diff > tol:
                print(f"[FAIL] {msg}")
                failed += 1
                continue
        print(f"[OK] {msg}")
    return failed


def main():
    parser = argparse.ArgumentParser(description="Minimal regression check for frozen few-shot refactor.")
    parser.add_argument("--baseline-dir", required=True, help="Reference run directory.")
    parser.add_argument("--candidate-dir", required=True, help="Refactored run directory.")
    parser.add_argument("--tol", type=float, default=1e-6, help="Absolute tolerance for time/metric diffs.")
    args = parser.parse_args()

    failed = 0
    failed += _compare_csv_collection(
        label="Eval_raw.csv",
        baseline_files=_collect_eval_raw(args.baseline_dir),
        candidate_files=_collect_eval_raw(args.candidate_dir),
        tol=float(args.tol),
    )
    failed += _compare_csv_collection(
        label="canonical_postproc_csv",
        baseline_files=_collect_canonical_postproc(args.baseline_dir),
        candidate_files=_collect_canonical_postproc(args.candidate_dir),
        tol=float(args.tol),
    )
    failed += _compare_reports(
        baseline_reports=_collect_reports(args.baseline_dir),
        candidate_reports=_collect_reports(args.candidate_dir),
        tol=float(args.tol),
    )
    failed += _compare_prob_comb(
        baseline_files=_collect_prob_comb(args.baseline_dir),
        candidate_files=_collect_prob_comb(args.candidate_dir),
        tol=float(args.tol),
    )

    if failed > 0:
        print(f"[RESULT] FAILED with {failed} issue(s).")
        sys.exit(1)
    print("[RESULT] PASSED. Frozen baseline outputs are consistent within tolerance.")


if __name__ == "__main__":
    main()
