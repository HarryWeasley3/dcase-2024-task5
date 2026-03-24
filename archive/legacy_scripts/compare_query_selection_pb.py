import argparse
import contextlib
import json
import os
import shutil
import tempfile
from collections import defaultdict
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Subset

from compare_timeline_patch import (
    clear_onset_cache,
    get_primary_key,
    run_eval_reports,
)
from debug_evidence_eval import (
    build_dataset,
    build_model,
    load_config,
    run_single_file_analysis,
)


MODES = ("head_tail_cap", "uniform_cap", "all_windows_streaming")


def write_summary(summary_path: str, payload: Dict):
    with open(summary_path, "w") as f:
        json.dump(payload, f, indent=2)


def build_index_lookup(dataset) -> Dict[str, int]:
    return {
        os.path.basename(csv_path).replace(".csv", ".wav"): idx
        for idx, csv_path in enumerate(dataset.all_csv_files)
    }


def get_subset_indices(dataset, subset_name: str) -> List[int]:
    out = []
    for idx, csv_path in enumerate(dataset.all_csv_files):
        subset = os.path.basename(os.path.dirname(csv_path))
        if subset == subset_name:
            out.append(idx)
    return out


def set_query_mode(cfg, dataset, model, mode: str, cap: int, query_batch_size_override: int = None):
    cfg.eval_param.query_selection_mode = mode
    cfg.eval_param.query_window_cap = int(cap)
    if query_batch_size_override is not None:
        cfg.eval_param.query_batch_size = int(query_batch_size_override)
    dataset.query_selection_mode = mode
    dataset.query_window_cap = int(cap)
    dataset.eval_param.query_selection_mode = mode
    dataset.eval_param.query_window_cap = int(cap)
    if query_batch_size_override is not None:
        dataset.eval_param.query_batch_size = int(query_batch_size_override)
    model.hparams.eval.query_selection_mode = mode
    model.hparams.eval.query_window_cap = int(cap)
    model.hparams.eval.timeline_mode = "global_grid"
    if query_batch_size_override is not None:
        model.hparams.eval.query_batch_size = int(query_batch_size_override)


def make_subset_gt_root(eval_root: str, subset_name: str, temp_root: str) -> str:
    subset_src = os.path.join(eval_root, subset_name)
    subset_root = os.path.join(temp_root, f"gt_only_{subset_name}")
    subset_dst = os.path.join(subset_root, subset_name)
    os.makedirs(subset_dst, exist_ok=True)
    for name in os.listdir(subset_src):
        if not name.endswith(".csv"):
            continue
        src = os.path.join(subset_src, name)
        dst = os.path.join(subset_dst, name)
        if os.path.exists(dst):
            continue
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return subset_root


def count_predictions_by_audio(store: Dict) -> Dict[str, int]:
    counts = defaultdict(int)
    for audio_name in store.get("name_list", []):
        counts[os.path.basename(audio_name)] += 1
    return dict(counts)


def run_validation_mode(
    model,
    dataset,
    cfg,
    indices: List[int],
    mode: str,
    out_root: str,
    cap: int,
    gt_root: str = None,
    query_batch_size_override: int = None,
) -> Dict:
    set_query_mode(cfg, dataset, model, mode, cap, query_batch_size_override=query_batch_size_override)
    clear_onset_cache(model)
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)

    with open(os.devnull, "w") as devnull, torch.no_grad():
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            for batch_idx, batch in enumerate(loader):
                torch.manual_seed(1234 + batch_idx)
                model.test_step(batch, batch_idx)

    primary_key = get_primary_key(model)
    pred_counts_primary = count_predictions_by_audio(model.onset_offset.get(primary_key, {}))
    primary_store = {
        primary_key: model.onset_offset.get(
            primary_key, {"name_list": [], "onset_list": [], "offset_list": []}
        )
    }
    original_eval_dir = cfg.path.eval_dir
    if gt_root is not None:
        cfg.path.eval_dir = gt_root
    try:
        # Isolate the ablation to the actual primary event stream while keeping the same
        # post-processing sweep. This avoids spending most of the runtime on legacy keys.
        reports = run_eval_reports(primary_store, cfg, out_root, mode, primary_key)
    finally:
        cfg.path.eval_dir = original_eval_dir
    clear_onset_cache(model)
    return {
        "mode": mode,
        "primary_key": primary_key,
        "reports": reports,
        "pred_counts_primary": pred_counts_primary,
    }


def summarize_mode_for_files(
    model,
    dataset,
    device,
    indices: List[int],
    mode: str,
    cap: int,
    reports: Dict,
    query_batch_size_override: int = None,
) -> List[Dict]:
    lookup = {idx: dataset.all_csv_files[idx] for idx in indices}
    best_per_audio = reports["reports"]["best_processed"]["per_audio"]
    no_post_per_audio = reports["reports"]["no_post_primary"]["per_audio"]
    pred_counts_primary = reports["pred_counts_primary"]
    rows = []
    for idx, csv_path in lookup.items():
        selection = dataset.inspect_query_selection(csv_path, mode=mode, cap=cap)
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                analysis = run_single_file_analysis(
                    model,
                    dataset,
                    csv_path,
                    device,
                    ab_mode="global_grid",
                    max_query_windows=None,
                    selection_mode=mode,
                    query_window_cap=cap,
                    query_batch_size_override=query_batch_size_override,
                )
        audio_name = os.path.basename(csv_path).replace(".csv", ".wav")
        best = best_per_audio.get(audio_name, {"TP": 0, "FP": 0, "FN": 0, "fmeasure": 0.0, "precision": 0.0, "recall": 0.0})
        raw = no_post_per_audio.get(audio_name, {"TP": 0, "FP": 0, "FN": 0, "fmeasure": 0.0, "precision": 0.0, "recall": 0.0})
        rows.append(
            {
                "audio_name": audio_name,
                "subset": selection["subset"],
                "mode": mode,
                "total_query_windows": selection["total_query_windows"],
                "selected_query_windows": selection["selected_query_windows"],
                "selection_ratio": selection["selection_ratio"],
                "query_range_sec": selection["query_range_sec"],
                "covered_intervals_sec_preview": selection["covered_intervals_sec"],
                "hole_intervals_sec_preview": selection["hole_intervals_sec"],
                "hole_interval_count": selection["hole_interval_count"],
                "gt_event_count_post5": selection["gt_event_count_post5"],
                "gt_events_covered": selection["gt_events_covered"],
                "gt_coverage_ratio": (
                    selection["gt_events_covered"] / selection["gt_event_count_post5"]
                    if selection["gt_event_count_post5"] > 0
                    else 0.0
                ),
                "gt_events_in_holes": selection["gt_events_in_holes"],
                "prob_gt_mean": analysis["prob_near_gt_vs_bg"]["near_gt"]["mean"],
                "prob_gt_max": analysis["prob_near_gt_vs_bg"]["near_gt"]["max"],
                "prob_bg_mean": analysis["prob_near_gt_vs_bg"]["background"]["mean"],
                "prob_bg_max": analysis["prob_near_gt_vs_bg"]["background"]["max"],
                "best_processed": {
                    "tp": int(best["TP"]),
                    "fp": int(best["FP"]),
                    "fn": int(best["FN"]),
                    "f1": float(best["fmeasure"]),
                    "precision": float(best["precision"]),
                    "recall": float(best["recall"]),
                },
                "no_post": {
                    "tp": int(raw["TP"]),
                    "fp": int(raw["FP"]),
                    "fn": int(raw["FN"]),
                    "f1": float(raw["fmeasure"]),
                    "precision": float(raw["precision"]),
                    "recall": float(raw["recall"]),
                },
                "zero_predictions_primary": int(pred_counts_primary.get(audio_name, 0)) == 0,
            }
        )
    return rows


def aggregate_pb_summary(rows: List[Dict], reports: Dict) -> Dict:
    total_gt = sum(row["gt_event_count_post5"] for row in rows)
    total_cov = sum(row["gt_events_covered"] for row in rows)
    zero_pred_files = [row["audio_name"] for row in rows if row["zero_predictions_primary"]]
    best_per_set = reports["reports"]["best_processed"]["per_set"].get("PB", {})
    raw_per_set = reports["reports"]["no_post_primary"]["per_set"].get("PB", {})
    return {
        "mode": reports["mode"],
        "pb_best_processed": {k: float(v) for k, v in best_per_set.items()},
        "pb_no_post": {k: float(v) for k, v in raw_per_set.items()},
        "gt_event_total": int(total_gt),
        "gt_event_covered_total": int(total_cov),
        "gt_coverage_ratio_total": float(total_cov / total_gt) if total_gt > 0 else 0.0,
        "zero_prediction_files": zero_pred_files,
    }


def pick_best_mode(pb_results: Dict[str, Dict]) -> str:
    def score(mode_name: str):
        return pb_results[mode_name]["summary"]["pb_best_processed"].get("fmeasure", 0.0)

    return max(pb_results.keys(), key=score)


def build_full_validation_delta(before_rows: Dict[str, Dict], after_rows: Dict[str, Dict]) -> List[Dict]:
    audio_names = sorted(set(before_rows.keys()) | set(after_rows.keys()))
    out = []
    for audio_name in audio_names:
        b = before_rows.get(audio_name, {"fmeasure": 0.0, "precision": 0.0, "recall": 0.0})
        a = after_rows.get(audio_name, {"fmeasure": 0.0, "precision": 0.0, "recall": 0.0})
        out.append(
            {
                "audio_name": audio_name,
                "before_f1": float(b["fmeasure"]),
                "after_f1": float(a["fmeasure"]),
                "delta_f1": float(a["fmeasure"] - b["fmeasure"]),
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--out-dir", default="query_selection_out")
    parser.add_argument("--query-window-cap", type=int, default=5000)
    parser.add_argument("--query-batch-size-override", type=int, default=None)
    parser.add_argument("--skip-full-validation", action="store_true")
    parser.add_argument("--skip-pb-only", action="store_true")
    parser.add_argument("--best-mode", default=None)
    parser.add_argument("--modes", nargs="*", default=list(MODES))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    temp_root = tempfile.mkdtemp(prefix="query_selection_", dir=args.out_dir)
    summary_path = os.path.join(args.out_dir, "query_selection_summary.json")
    summary = {"status": "failed_before_completion"}
    pb_results = {}
    try:
        cfg = load_config(args.config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset = build_dataset(cfg)
        model = build_model(cfg, device)

        pb_indices = get_subset_indices(dataset, "PB")
        if not args.skip_pb_only:
            pb_gt_root = make_subset_gt_root(cfg.path.eval_dir, "PB", temp_root)

            requested_modes = tuple(args.modes)
            for mode in requested_modes:
                mode_root = os.path.join(temp_root, f"pb_{mode}")
                os.makedirs(mode_root, exist_ok=True)
                reports = run_validation_mode(
                    model=model,
                    dataset=dataset,
                    cfg=cfg,
                    indices=pb_indices,
                    mode=mode,
                    out_root=mode_root,
                    cap=args.query_window_cap,
                    gt_root=pb_gt_root,
                    query_batch_size_override=args.query_batch_size_override,
                )
                per_file_rows = summarize_mode_for_files(
                    model=model,
                    dataset=dataset,
                    device=device,
                    indices=pb_indices,
                    mode=mode,
                    cap=args.query_window_cap,
                    reports=reports,
                    query_batch_size_override=args.query_batch_size_override,
                )
                pb_results[mode] = {
                    "summary": aggregate_pb_summary(per_file_rows, reports),
                    "per_file": per_file_rows,
                }
                write_summary(
                    summary_path,
                    {
                        "status": "partial",
                        "completed_modes": list(pb_results.keys()),
                        "pb_only": pb_results,
                        "best_mode_so_far": pick_best_mode(pb_results) if pb_results else None,
                        "temp_root": temp_root,
                        "query_batch_size_override": args.query_batch_size_override,
                    },
                )

            best_mode = pick_best_mode(pb_results)
        else:
            best_mode = args.best_mode or "head_tail_cap"

        full_validation = None
        if not args.skip_full_validation:
            all_indices = list(range(len(dataset)))
            baseline_reports = run_validation_mode(
                model=model,
                dataset=dataset,
                cfg=cfg,
                indices=all_indices,
                mode="head_tail_cap",
                out_root=os.path.join(temp_root, "full_head_tail_cap"),
                cap=args.query_window_cap,
                query_batch_size_override=args.query_batch_size_override,
            )
            best_reports = run_validation_mode(
                model=model,
                dataset=dataset,
                cfg=cfg,
                indices=all_indices,
                mode=best_mode,
                out_root=os.path.join(temp_root, f"full_{best_mode}"),
                cap=args.query_window_cap,
                query_batch_size_override=args.query_batch_size_override,
            )
            before_rows = baseline_reports["reports"]["best_processed"]["per_audio"]
            after_rows = best_reports["reports"]["best_processed"]["per_audio"]
            deltas = build_full_validation_delta(before_rows, after_rows)
            harmed_non_pb = []
            for row in deltas:
                csv_candidates = [
                    csv_path for csv_path in dataset.all_csv_files
                    if os.path.basename(csv_path).replace(".csv", ".wav") == row["audio_name"]
                ]
                subset = os.path.basename(os.path.dirname(csv_candidates[0])) if csv_candidates else "UNK"
                if subset != "PB" and row["delta_f1"] < -1e-9:
                    harmed_non_pb.append({"audio_name": row["audio_name"], "subset": subset, "delta_f1": row["delta_f1"]})
            full_validation = {
                "baseline_mode": "head_tail_cap",
                "best_mode": best_mode,
                "baseline_reports": baseline_reports["reports"],
                "best_reports": best_reports["reports"],
                "delta_table": deltas,
                "harmed_non_pb": harmed_non_pb,
            }

        summary = {
            "status": "completed",
            "pb_only": pb_results,
            "best_mode": best_mode,
            "full_validation": full_validation,
            "query_batch_size_override": args.query_batch_size_override,
        }
    except Exception as e:
        summary = {
            "status": "failed_before_completion",
            "error": repr(e),
            "pb_only": pb_results,
            "best_mode_so_far": pick_best_mode(pb_results) if pb_results else None,
            "full_validation": None,
            "temp_root": temp_root,
            "query_batch_size_override": args.query_batch_size_override,
        }
        raise
    finally:
        write_summary(summary_path, summary)
        print(f"Saved selection summary to {summary_path}")
        if summary.get("status") == "completed":
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
