import argparse
import json
import os
import shutil
import tempfile
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from debug_evidence_eval import (
    DEFAULT_FILES,
    build_dataset,
    build_gt_events_post5,
    build_model,
    load_config,
    run_single_file_analysis,
)
from src.utils.evaluation import compute_scores_from_counts, evaluate
from src.utils.post_proc import post_processing
from src.utils.post_proc_new import post_processing as post_processing_new


def get_primary_key(model) -> str:
    low = float(getattr(model.hparams.eval, "low_threshold", 0.55))
    high = float(getattr(model.hparams.eval, "high_threshold", 0.65))
    return f"{low:.2f}-{high:.2f}"


def build_index_lookup(dataset) -> Dict[str, int]:
    return {
        os.path.basename(csv_path).replace(".csv", ".wav"): idx
        for idx, csv_path in enumerate(dataset.all_csv_files)
    }


def make_single_loader(dataset, idx: int) -> DataLoader:
    return DataLoader(Subset(dataset, [idx]), batch_size=1, shuffle=False, num_workers=0)


def clear_onset_cache(model):
    model.onset_offset.clear()


def list_predictions_from_store(store: Dict, audio_name: str) -> List[Tuple[float, float]]:
    out = []
    for fname, onset, offset in zip(
        store["name_list"], store["onset_list"], store["offset_list"]
    ):
        if os.path.basename(fname) == os.path.basename(audio_name):
            out.append((float(onset), float(offset)))
    return out


def event_overlap(pred: Tuple[float, float], gt: Tuple[float, float]) -> Tuple[float, float]:
    overlap = max(0.0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = max(pred[1], gt[1]) - min(pred[0], gt[0])
    iou = overlap / union if union > 0 else 0.0
    return overlap, iou


def annotate_predictions(
    pred_events: List[Tuple[float, float]], gt_events: List[Tuple[float, float]]
) -> List[Dict]:
    rows = []
    for pred in pred_events:
        best_gt = None
        best_overlap = 0.0
        best_iou = 0.0
        for gt in gt_events:
            overlap, iou = event_overlap(pred, gt)
            if iou > best_iou or (iou == best_iou and overlap > best_overlap):
                best_gt = gt
                best_overlap = overlap
                best_iou = iou
        rows.append(
            {
                "pred_start": float(pred[0]),
                "pred_end": float(pred[1]),
                "pred_duration": float(pred[1] - pred[0]),
                "nearest_gt": [float(best_gt[0]), float(best_gt[1])] if best_gt else None,
                "overlap_sec": float(best_overlap),
                "iou": float(best_iou),
            }
        )
    return rows


def run_mainpath_single_file(
    model,
    dataset,
    idx: int,
    mode: str,
) -> Dict:
    clear_onset_cache(model)
    model.hparams.eval.timeline_mode = mode
    torch.manual_seed(1234)
    loader = make_single_loader(dataset, idx)
    batch = next(iter(loader))
    audio_name = os.path.basename(batch[2][0])
    with torch.no_grad():
        model.test_step(batch, 0)

    primary_key = get_primary_key(model)
    key = primary_key if primary_key in model.onset_offset else list(model.onset_offset.keys())[0]
    pred_events = list_predictions_from_store(model.onset_offset[key], audio_name)
    clear_onset_cache(model)

    csv_path = dataset.all_csv_files[idx]
    gt_df = pd.read_csv(csv_path, header=0, index_col=False)
    gt_events = build_gt_events_post5(gt_df)

    # Reuse the richer debug analysis to inspect the underlying flat-axis semantics.
    analysis_mode_map = {
        "legacy": "baseline",
        "legacy_flat": "baseline",
        "reconstructed": "reconstructed",
        "global_grid": "global_grid",
    }
    analysis_mode = analysis_mode_map.get(mode, "reconstructed")
    analysis = run_single_file_analysis(
        model,
        dataset,
        csv_path,
        model.device,
        ab_mode=analysis_mode,
        max_query_windows=None,
    )
    return {
        "mode": mode,
        "audio_name": audio_name,
        "subset": analysis["subset"],
        "timeline_key": key,
        "gt_events": [[float(a), float(b)] for a, b in gt_events],
        "pred_events": [[float(a), float(b)] for a, b in pred_events],
        "match": analysis["selected_logic_match"],
        "prediction_annotations": annotate_predictions(pred_events, gt_events),
        "debug": {
            "x_query_shape": analysis["x_query_shape"],
            "x_query_seq_shape_first_batch": analysis["x_query_seq_shape_first_batch"],
            "query_patch_len_sec": analysis["query_patch_len_sec"],
            "query_hop_sec": analysis["query_hop_sec"],
            "token_count_per_window": analysis["token_count_per_window"],
            "patch_stride_sec": analysis["patch_stride_sec"],
            "current_token_stride_sec": analysis["current_token_stride_sec"],
            "flat_index_preview": analysis["flat_index_preview"],
            "selected_onset_offset_preview": analysis["selected_onset_offset_preview"],
            "current_onset_offset_preview": analysis["current_onset_offset_preview"],
            "prob_stats": analysis["prob_stats"],
            "distance_stats": analysis["distance_stats"],
            "prob_near_gt_vs_bg": analysis["prob_near_gt_vs_bg"],
            "selected_time_axis_monotonic": analysis["selected_time_axis_monotonic"],
            "selected_time_axis_min_diff_sec": analysis["selected_time_axis_min_diff_sec"],
            "selected_time_axis_kind": analysis["selected_time_axis_kind"],
        },
    }


def init_prediction_store() -> Dict:
    return defaultdict(lambda: {"name_list": [], "onset_list": [], "offset_list": []})


def append_predictions(dest: Dict, onset_offset: Dict, audio_name: str):
    for key, (onsets, offsets) in onset_offset.items():
        dest[key]["name_list"].extend([audio_name] * len(onsets))
        dest[key]["onset_list"].extend([float(x) for x in onsets])
        dest[key]["offset_list"].extend([float(x) for x in offsets])


def write_prediction_csv(store: Dict, out_csv: str):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df = pd.DataFrame(
        {
            "Audiofilename": [os.path.basename(x) for x in store["name_list"]],
            "Starttime": np.array(store["onset_list"], dtype=np.float32),
            "Endtime": np.array(store["offset_list"], dtype=np.float32),
        }
    )
    if len(df) == 0:
        df = pd.DataFrame(columns=["Audiofilename", "Starttime", "Endtime"])
    df.to_csv(out_csv, index=False)


def summarize_scores(scores_dict: Dict) -> Dict[str, float]:
    return {k: float(v) for k, v in scores_dict.items()}


def score_individual_files(individual_counts: Dict[str, Dict]) -> Dict[str, Dict]:
    out = {}
    for audio_name, counts in individual_counts.items():
        scores = compute_scores_from_counts(counts)
        out[audio_name] = {
            "TP": int(counts["TP"]),
            "FP": int(counts["FP"]),
            "FN": int(counts["FN"]),
            "precision": float(scores["precision"]),
            "recall": float(scores["recall"]),
            "fmeasure": float(scores["f-measure"]),
        }
    return out


def run_eval_reports(
    pred_store_by_key: Dict,
    cfg,
    out_root: str,
    mode: str,
    primary_key: str,
) -> Dict:
    val_path = cfg.path.eval_dir
    if val_path[-1] != "/":
        val_path += "/"

    mode_root = os.path.join(out_root, mode)
    os.makedirs(mode_root, exist_ok=True)

    no_post_primary = None
    no_post_primary_file_scores = None
    best_no_post = None
    best_processed = None

    thresholds = [float(x) for x in getattr(cfg.eval_param, "postproc_thresholds", [0.2, 0.3, 0.4])]
    min_durations = [float(x) for x in getattr(cfg.eval_param, "postproc_min_durations", [0.1, 0.15, 0.2])]

    for key, store in pred_store_by_key.items():
        safe_key = str(key).replace("/", "_")
        key_root = os.path.join(mode_root, safe_key)
        os.makedirs(key_root, exist_ok=True)
        raw_csv = os.path.join(key_root, "Eval_raw.csv")
        write_prediction_csv(store, raw_csv)

        overall, indiv, per_set, per_audio = evaluate(
            raw_csv, val_path, f"{mode}_raw_{safe_key}", "VAL", key_root
        )
        no_post_result = {
            "key": str(key),
            "overall": summarize_scores(overall),
            "per_set": {k: summarize_scores(v) for k, v in per_set.items()},
            "per_audio": score_individual_files(indiv),
        }
        if str(key) == primary_key:
            no_post_primary = no_post_result
            no_post_primary_file_scores = no_post_result["per_audio"]
        if best_no_post is None or no_post_result["overall"]["fmeasure"] > best_no_post["overall"]["fmeasure"]:
            best_no_post = no_post_result

        best_for_key = None
        for threshold in thresholds:
            proc_csv = os.path.join(key_root, f"Eval_VAL_threshold_ada_postproc_{threshold}.csv")
            post_processing(val_path, raw_csv, proc_csv, threshold=threshold, min_duration_sec=0.1)
            overall_p, indiv_p, per_set_p, per_audio_p = evaluate(
                proc_csv, val_path, f"{mode}_proc_{safe_key}_{threshold}", "VAL", key_root
            )
            candidate = {
                "mode": "post_proc",
                "key": str(key),
                "param": float(threshold),
                "overall": summarize_scores(overall_p),
                "per_set": {k: summarize_scores(v) for k, v in per_set_p.items()},
                "per_audio": score_individual_files(indiv_p),
            }
            if best_for_key is None or candidate["overall"]["fmeasure"] > best_for_key["overall"]["fmeasure"]:
                best_for_key = candidate

        for threshold_length in min_durations:
            proc_csv = os.path.join(
                key_root,
                f"Eval_VAL_threshold_fix_length_postproc_{threshold_length}.csv",
            )
            post_processing_new(val_path, raw_csv, proc_csv, threshold_length=threshold_length)
            overall_p, indiv_p, per_set_p, per_audio_p = evaluate(
                proc_csv,
                val_path,
                f"{mode}_proc_new_{safe_key}_{threshold_length}",
                "VAL",
                key_root,
            )
            candidate = {
                "mode": "post_proc_new",
                "key": str(key),
                "param": float(threshold_length),
                "overall": summarize_scores(overall_p),
                "per_set": {k: summarize_scores(v) for k, v in per_set_p.items()},
                "per_audio": score_individual_files(indiv_p),
            }
            if best_for_key is None or candidate["overall"]["fmeasure"] > best_for_key["overall"]["fmeasure"]:
                best_for_key = candidate

        if best_processed is None or best_for_key["overall"]["fmeasure"] > best_processed["overall"]["fmeasure"]:
            best_processed = best_for_key

    return {
        "no_post_primary": no_post_primary,
        "best_no_post": best_no_post,
        "best_processed": best_processed,
        "no_post_primary_file_scores": no_post_primary_file_scores,
    }


def run_mode_full_validation(model, dataset, cfg, mode: str, out_root: str) -> Dict:
    clear_onset_cache(model)
    model.hparams.eval.timeline_mode = mode
    pred_store_by_key = init_prediction_store()
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            torch.manual_seed(1234 + batch_idx)
            (
                (
                    X_pos,
                    X_neg,
                    X_query,
                    X_pos_neg,
                    X_neg_neg,
                    X_query_neg,
                    hop_seg,
                    hop_seg_neg,
                    max_len,
                    neg_min_length,
                    query_window_starts,
                    query_window_starts_neg,
                ),
                strt_index_query,
                audio_name,
                seg_len,
            ) = batch

            import torch.nn.functional as F

            def pad_to_min_length(tensor, min_len=16):
                current_len = tensor.shape[-2]
                if current_len < min_len:
                    tensor = F.pad(tensor, (0, 0, 0, min_len - current_len))
                return tensor

            def transform(a, b, c):
                return pad_to_min_length(a[0, ...]), pad_to_min_length(b[0, ...]), pad_to_min_length(c[0, ...])

            X_pos, X_neg, X_query = transform(X_pos, X_neg, X_query)
            hop_seg = hop_seg[0, ...].item()
            strt_index_query = strt_index_query[0, ...].item()
            audio_name = audio_name[0]
            query_window_starts = query_window_starts[0].detach().cpu().numpy()

            onset_offset = model.evaluate_prototypes(
                X_pos,
                X_neg,
                X_query,
                hop_seg,
                strt_index_query,
                audio_name,
                query_window_starts=query_window_starts,
            )
            append_predictions(pred_store_by_key, onset_offset, audio_name)

    primary_key = get_primary_key(model)
    reports = run_eval_reports(pred_store_by_key, cfg, out_root, mode, primary_key)
    clear_onset_cache(model)
    return {
        "timeline_mode": mode,
        "primary_key": primary_key,
        "reports": reports,
    }


def diff_file_scores(before: Dict[str, Dict], after: Dict[str, Dict]) -> List[Dict]:
    rows = []
    all_files = sorted(set(before.keys()) | set(after.keys()))
    for audio_name in all_files:
        b = before.get(audio_name, {"fmeasure": 0.0, "precision": 0.0, "recall": 0.0, "TP": 0, "FP": 0, "FN": 0})
        a = after.get(audio_name, {"fmeasure": 0.0, "precision": 0.0, "recall": 0.0, "TP": 0, "FP": 0, "FN": 0})
        rows.append(
            {
                "audio_name": audio_name,
                "before_fmeasure": float(b["fmeasure"]),
                "after_fmeasure": float(a["fmeasure"]),
                "delta_fmeasure": float(a["fmeasure"] - b["fmeasure"]),
                "before_precision": float(b["precision"]),
                "after_precision": float(a["precision"]),
                "before_recall": float(b["recall"]),
                "after_recall": float(a["recall"]),
                "before_TP": int(b["TP"]),
                "after_TP": int(a["TP"]),
                "before_FP": int(b["FP"]),
                "after_FP": int(a["FP"]),
                "before_FN": int(b["FN"]),
                "after_FN": int(a["FN"]),
            }
        )
    return rows


def check_second_layer_needed(patched_reports: Dict) -> bool:
    per_set = patched_reports["reports"]["no_post_primary"]["per_set"]
    return any(per_set.get(subset, {}).get("fmeasure", 0.0) < 0.05 for subset in ("PB", "ME"))


def run_second_layer_audit(model, dataset, cfg, subset_names: Iterable[str]) -> Dict:
    csv_lookup = build_index_lookup(dataset)
    result = {}
    for csv_path in dataset.all_csv_files:
        subset = os.path.basename(os.path.dirname(csv_path))
        if subset not in subset_names:
            continue
        audio_name = os.path.basename(csv_path).replace(".csv", ".wav")
        analysis = run_single_file_analysis(
            model,
            dataset,
            csv_path,
            model.device,
            ab_mode="global_grid",
            max_query_windows=None,
        )
        result[audio_name] = {
            "subset": subset,
            "gt_event_count_post5": analysis["gt_event_count_post5"],
            "prob_stats": analysis["prob_stats"],
            "prob_near_gt_vs_bg": analysis["prob_near_gt_vs_bg"],
            "selected_logic_match": analysis["selected_logic_match"],
            "selected_onset_offset_preview": analysis["selected_onset_offset_preview"],
        }
    return result


def run_regression_check(model, dataset, files: List[str]) -> Dict:
    lookup = build_index_lookup(dataset)
    checks = []
    for mode in ("legacy", "reconstructed", "global_grid"):
        for fname in files:
            idx = lookup[fname]
            analysis_mode = "baseline" if mode == "legacy" else mode
            analysis = run_single_file_analysis(
                model,
                dataset,
                dataset.all_csv_files[idx],
                model.device,
                ab_mode=analysis_mode,
                max_query_windows=None,
            )
            monotonic = bool(analysis["selected_time_axis_monotonic"])
            onset_offset_ok = all(
                pair[0] <= pair[1] for pair in analysis["selected_onset_offset_preview"]
            )
            in_range = all(
                pair[0] >= 0.0 and pair[1] >= 0.0 and pair[1] <= float(analysis["audio_duration_sec"]) + 1e-6
                for pair in analysis["selected_onset_offset_preview"]
            )
            checks.append(
                {
                    "audio_name": fname,
                    "timeline_mode": mode,
                    "monotonic_preview": monotonic,
                    "min_selected_diff_sec": float(analysis["selected_time_axis_min_diff_sec"]),
                    "onset_le_offset": onset_offset_ok,
                    "events_in_reasonable_range": in_range,
                }
            )
    return {"checks": checks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES + ["ME2.wav"])
    parser.add_argument("--out-dir", default="timeline_compare_out")
    parser.add_argument("--skip-representatives", action="store_true")
    parser.add_argument("--skip-full-validation", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(cfg)
    model = build_model(cfg, device)
    lookup = build_index_lookup(dataset)

    representative = [f for f in args.files if f in lookup]
    wiring_snapshot = {}
    four_file_results = {}

    if representative and not args.skip_representatives:
        # Real main-path wiring verification via test_step on one representative file.
        verify_file = representative[0]
        verify_idx = lookup[verify_file]
        clear_onset_cache(model)
        model.hparams.eval.timeline_mode = "reconstructed"
        with torch.no_grad():
            batch = next(iter(make_single_loader(dataset, verify_idx)))
            model.test_step(batch, 0)
        wiring_snapshot = {
            "verify_file": verify_file,
            "timeline_mode": "reconstructed",
            "available_keys_after_test_step": list(model.onset_offset.keys()),
            "primary_key": get_primary_key(model),
            "prediction_count_primary_key": len(
                model.onset_offset.get(get_primary_key(model), {"name_list": []})["name_list"]
            ),
        }
        clear_onset_cache(model)

        for fname in representative:
            idx = lookup[fname]
            four_file_results[fname] = {
                "legacy": run_mainpath_single_file(model, dataset, idx, "legacy"),
                "reconstructed": run_mainpath_single_file(model, dataset, idx, "reconstructed"),
                "global_grid": run_mainpath_single_file(model, dataset, idx, "global_grid"),
            }

    temp_root = tempfile.mkdtemp(prefix="timeline_compare_", dir=args.out_dir)
    summary = {"status": "failed_before_completion"}
    try:
        full_validation = None
        second_layer = None
        if not args.skip_full_validation:
            legacy_full = run_mode_full_validation(model, dataset, cfg, "legacy", temp_root)
            reconstructed_full = run_mode_full_validation(model, dataset, cfg, "reconstructed", temp_root)
            global_grid_full = run_mode_full_validation(model, dataset, cfg, "global_grid", temp_root)

            recon_vs_legacy = diff_file_scores(
                legacy_full["reports"]["best_processed"]["per_audio"],
                reconstructed_full["reports"]["best_processed"]["per_audio"],
            )
            global_vs_recon = diff_file_scores(
                reconstructed_full["reports"]["best_processed"]["per_audio"],
                global_grid_full["reports"]["best_processed"]["per_audio"],
            )
            global_vs_legacy = diff_file_scores(
                legacy_full["reports"]["best_processed"]["per_audio"],
                global_grid_full["reports"]["best_processed"]["per_audio"],
            )
            file_deltas_sorted = sorted(global_vs_recon, key=lambda x: x["delta_fmeasure"], reverse=True)
            still_low = [row for row in global_grid_full["reports"]["best_processed"]["per_audio"].items() if row[1]["fmeasure"] <= 0.01]

            if check_second_layer_needed(global_grid_full):
                second_layer = run_second_layer_audit(model, dataset, cfg, ("PB", "ME"))

            full_validation = {
                "legacy": legacy_full,
                "reconstructed": reconstructed_full,
                "global_grid": global_grid_full,
                "reconstructed_minus_legacy": recon_vs_legacy,
                "global_grid_minus_reconstructed": global_vs_recon,
                "global_grid_minus_legacy": global_vs_legacy,
                "top5_global_grid_vs_reconstructed": file_deltas_sorted[:5],
                "still_near_zero": [
                    {"audio_name": audio_name, **scores}
                    for audio_name, scores in global_grid_full["reports"]["best_processed"]["per_audio"].items()
                    if scores["fmeasure"] <= 0.01
                ],
            }

        regression = run_regression_check(model, dataset, representative[:4]) if representative else {"checks": []}

        summary = {
            "patch_wiring": wiring_snapshot,
            "four_file_results": four_file_results,
            "full_validation": full_validation,
            "second_layer": second_layer,
            "regression_check": regression,
        }
    finally:
        summary_path = os.path.join(args.out_dir, "timeline_compare_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved comparison summary to {summary_path}")
        shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
