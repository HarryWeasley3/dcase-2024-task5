import argparse
import csv
import json
import os
import shutil
from typing import Dict, List, Sequence

import torch
from torch.utils.data import DataLoader

from compare_timeline_patch import (
    append_predictions,
    clear_onset_cache,
    diff_file_scores,
    get_primary_key,
    init_prediction_store,
    run_eval_reports,
)
from debug_evidence_eval import build_dataset, build_model, load_config


DEAD_QUARTET = [
    "BUK1_20181011_001004.wav",
    "BUK1_20181013_023504.wav",
    "BUK4_20161011_000804.wav",
    "BUK5_20161101_002104a.wav",
]


def set_frozen_baseline(cfg, dataset, model, query_batch_size: int, overlap_aggregation: str):
    cfg.eval_param.query_selection_mode = "all_windows_streaming"
    cfg.eval_param.overlap_aggregation = str(overlap_aggregation)
    cfg.eval_param.query_batch_size = int(query_batch_size)
    dataset.query_selection_mode = "all_windows_streaming"
    dataset.query_window_cap = int(getattr(cfg.eval_param, "query_window_cap", 5000))
    dataset.eval_param.query_selection_mode = "all_windows_streaming"
    dataset.eval_param.query_window_cap = dataset.query_window_cap
    dataset.eval_param.overlap_aggregation = str(overlap_aggregation)
    dataset.eval_param.query_batch_size = int(query_batch_size)

    model.hparams.eval.query_selection_mode = "all_windows_streaming"
    model.hparams.eval.query_window_cap = dataset.query_window_cap
    model.hparams.eval.query_batch_size = int(query_batch_size)
    model.hparams.eval.timeline_mode = "global_grid"
    model.hparams.eval.overlap_aggregation = str(overlap_aggregation)


def build_subset_lookup(dataset) -> Dict[str, str]:
    return {
        os.path.basename(csv_path).replace(".csv", ".wav"): os.path.basename(os.path.dirname(csv_path))
        for csv_path in dataset.all_csv_files
    }


def load_existing_run_from_summary(summary_path: str) -> Dict:
    with open(summary_path, "r") as f:
        payload = json.load(f)
    best_reports = payload["full_validation"]["best_reports"]
    query_batch_size = int(payload.get("query_batch_size_override", 32))
    primary_key = str(best_reports["no_post_primary"]["key"])
    return {
        "timeline_mode": "global_grid",
        "overlap_aggregation": "mean",
        "query_selection_mode": "all_windows_streaming",
        "query_batch_size": query_batch_size,
        "primary_key": primary_key,
        "reports": {
            "no_post_primary": best_reports["no_post_primary"],
            "best_no_post": best_reports["best_no_post"],
            "best_processed": best_reports["best_processed"],
        },
    }


def run_full_validation(
    model,
    dataset,
    cfg,
    device: torch.device,
    overlap_aggregation: str,
    query_batch_size: int,
    out_root: str,
) -> Dict:
    set_frozen_baseline(cfg, dataset, model, query_batch_size, overlap_aggregation)
    clear_onset_cache(model)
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

            X_pos = pad_to_min_length(X_pos[0, ...])
            X_neg = pad_to_min_length(X_neg[0, ...])
            X_query = pad_to_min_length(X_query[0, ...])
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

    reports = run_eval_reports(
        pred_store_by_key,
        cfg,
        out_root,
        mode=f"global_grid_{overlap_aggregation}_qbs{int(query_batch_size)}",
        primary_key=get_primary_key(model),
    )
    clear_onset_cache(model)
    return {
        "timeline_mode": "global_grid",
        "overlap_aggregation": str(overlap_aggregation),
        "query_selection_mode": "all_windows_streaming",
        "query_batch_size": int(query_batch_size),
        "primary_key": get_primary_key(model),
        "reports": reports,
    }


def add_subset_to_rows(rows: List[Dict], subset_lookup: Dict[str, str]) -> List[Dict]:
    out = []
    for row in rows:
        row = dict(row)
        row["subset"] = subset_lookup.get(row["audio_name"], "UNK")
        out.append(row)
    return out


def summarize_run(run: Dict) -> Dict:
    best = run["reports"]["best_processed"]
    no_post = run["reports"]["no_post_primary"]
    return {
        "settings": {
            "query_selection_mode": run["query_selection_mode"],
            "timeline_mode": run["timeline_mode"],
            "overlap_aggregation": run["overlap_aggregation"],
            "query_batch_size": run["query_batch_size"],
            "primary_key": run["primary_key"],
        },
        "best_processed": {
            "mode": best["mode"],
            "key": best["key"],
            "param": float(best["param"]),
            "overall": best["overall"],
            "per_set": best["per_set"],
        },
        "no_post_primary": {
            "key": no_post["key"],
            "overall": no_post["overall"],
            "per_set": no_post["per_set"],
        },
    }


def build_dead_quartet_status(run: Dict) -> List[Dict]:
    out = []
    for file_name in DEAD_QUARTET:
        best_scores = run["reports"]["best_processed"]["per_audio"].get(
            file_name,
            {"TP": 0, "FP": 0, "FN": 0, "precision": 0.0, "recall": 0.0, "fmeasure": 0.0},
        )
        no_post_scores = run["reports"]["no_post_primary"]["per_audio"].get(
            file_name,
            {"TP": 0, "FP": 0, "FN": 0, "precision": 0.0, "recall": 0.0, "fmeasure": 0.0},
        )
        out.append(
            {
                "audio_name": file_name,
                "best_processed": {
                    **best_scores,
                    "predicted_event_count": int(best_scores["TP"] + best_scores["FP"]),
                    "is_zero_prediction": bool((best_scores["TP"] + best_scores["FP"]) == 0),
                },
                "no_post_primary": {
                    **no_post_scores,
                    "predicted_event_count": int(no_post_scores["TP"] + no_post_scores["FP"]),
                    "is_zero_prediction": bool((no_post_scores["TP"] + no_post_scores["FP"]) == 0),
                },
            }
        )
    return out


def select_top_rows(rows: Sequence[Dict], reverse: bool, limit: int = 10) -> List[Dict]:
    filtered = [dict(row) for row in rows]
    filtered.sort(key=lambda row: (row["delta_fmeasure"], row["after_fmeasure"]), reverse=reverse)
    if reverse:
        filtered = [row for row in filtered if row["delta_fmeasure"] > 0]
    else:
        filtered = [row for row in filtered if row["delta_fmeasure"] < 0]
    return filtered[:limit]


def write_rows_csv(path: str, rows: Sequence[Dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = list(rows)
    if not rows:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["audio_name"])
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_comparison(mean_run: Dict, max_run: Dict, subset_lookup: Dict[str, str]) -> Dict:
    best_delta = add_subset_to_rows(
        diff_file_scores(
            mean_run["reports"]["best_processed"]["per_audio"],
            max_run["reports"]["best_processed"]["per_audio"],
        ),
        subset_lookup,
    )
    no_post_delta = add_subset_to_rows(
        diff_file_scores(
            mean_run["reports"]["no_post_primary"]["per_audio"],
            max_run["reports"]["no_post_primary"]["per_audio"],
        ),
        subset_lookup,
    )
    best_delta_sorted = sorted(best_delta, key=lambda row: row["delta_fmeasure"], reverse=True)
    no_post_delta_sorted = sorted(no_post_delta, key=lambda row: row["delta_fmeasure"], reverse=True)
    return {
        "mean_summary": summarize_run(mean_run),
        "max_summary": summarize_run(max_run),
        "best_processed_delta_table": best_delta_sorted,
        "no_post_delta_table": no_post_delta_sorted,
        "top_improvements_best_processed": select_top_rows(best_delta_sorted, reverse=True, limit=10),
        "top_regressions_best_processed": select_top_rows(best_delta_sorted, reverse=False, limit=10),
        "top_improvements_no_post": select_top_rows(no_post_delta_sorted, reverse=True, limit=10),
        "top_regressions_no_post": select_top_rows(no_post_delta_sorted, reverse=False, limit=10),
        "dead_quartet_status_under_max": build_dead_quartet_status(max_run),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--ckpt-path", default=None)
    parser.add_argument("--out-dir", default="overlap_compare_out")
    parser.add_argument("--main-query-batch-size", type=int, default=32)
    parser.add_argument("--robust-query-batch-sizes", type=int, nargs="*", default=[32, 64])
    parser.add_argument("--reuse-mean-summary", default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    temp_root = os.path.join(args.out_dir, "eval_runs")
    shutil.rmtree(temp_root, ignore_errors=True)
    os.makedirs(temp_root, exist_ok=True)
    summary = {"status": "failed_before_completion"}
    mean_run = None
    max_run = None
    robustness = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        cfg = load_config(args.config)
        if args.ckpt_path:
            cfg.ckpt_path = os.path.abspath(args.ckpt_path)
        dataset = build_dataset(cfg)
        subset_lookup = build_subset_lookup(dataset)
        model = build_model(cfg, device)

        if args.reuse_mean_summary:
            mean_run = load_existing_run_from_summary(args.reuse_mean_summary)
        else:
            mean_run = run_full_validation(
                model,
                dataset,
                cfg,
                device,
                overlap_aggregation="mean",
                query_batch_size=args.main_query_batch_size,
                out_root=temp_root,
            )
        max_run = run_full_validation(
            model,
            dataset,
            cfg,
            device,
            overlap_aggregation="max",
            query_batch_size=args.main_query_batch_size,
            out_root=temp_root,
        )
        mean_vs_max = build_comparison(mean_run, max_run, subset_lookup)

        for qbs in sorted(set(int(x) for x in args.robust_query_batch_sizes)):
            if qbs == int(args.main_query_batch_size):
                robustness[str(qbs)] = max_run
                continue
            cfg_r = load_config(args.config)
            dataset_r = build_dataset(cfg_r)
            model_r = build_model(cfg_r, device)
            robustness[str(qbs)] = run_full_validation(
                model_r,
                dataset_r,
                cfg_r,
                device,
                overlap_aggregation="max",
                query_batch_size=qbs,
                out_root=temp_root,
            )

        robust_pairs = {}
        if "32" in robustness and "64" in robustness:
            robust_pairs["max_qbs32_vs_qbs64"] = {
                "summary_qbs32": summarize_run(robustness["32"]),
                "summary_qbs64": summarize_run(robustness["64"]),
                "best_processed_delta_table": add_subset_to_rows(
                    diff_file_scores(
                        robustness["32"]["reports"]["best_processed"]["per_audio"],
                        robustness["64"]["reports"]["best_processed"]["per_audio"],
                    ),
                    subset_lookup,
                ),
                "no_post_delta_table": add_subset_to_rows(
                    diff_file_scores(
                        robustness["32"]["reports"]["no_post_primary"]["per_audio"],
                        robustness["64"]["reports"]["no_post_primary"]["per_audio"],
                    ),
                    subset_lookup,
                ),
            }

        comparison_dir = os.path.join(args.out_dir, "artifacts")
        write_rows_csv(
            os.path.join(comparison_dir, "mean_vs_max_best_processed_delta.csv"),
            mean_vs_max["best_processed_delta_table"],
        )
        write_rows_csv(
            os.path.join(comparison_dir, "mean_vs_max_no_post_delta.csv"),
            mean_vs_max["no_post_delta_table"],
        )
        if "max_qbs32_vs_qbs64" in robust_pairs:
            write_rows_csv(
                os.path.join(comparison_dir, "max_qbs32_vs_qbs64_best_processed_delta.csv"),
                robust_pairs["max_qbs32_vs_qbs64"]["best_processed_delta_table"],
            )
            write_rows_csv(
                os.path.join(comparison_dir, "max_qbs32_vs_qbs64_no_post_delta.csv"),
                robust_pairs["max_qbs32_vs_qbs64"]["no_post_delta_table"],
            )

        summary = {
            "status": "ok",
            "frozen_baseline": {
                "query_selection_mode": "all_windows_streaming",
                "timeline_mode": "global_grid",
                "main_query_batch_size": int(args.main_query_batch_size),
                "robust_query_batch_sizes": [int(x) for x in args.robust_query_batch_sizes],
                "supported_overlap_aggregation": ["mean", "max"],
                "reuse_mean_summary": args.reuse_mean_summary,
                "frozen_items": [
                    "coverage",
                    "timeline",
                    "threshold formal config",
                    "L2 normalize",
                    "temperature",
                    "distance definition",
                    "prototype logic",
                    "model/encoder",
                ],
            },
            "main_runs": {
                "mean": mean_run,
                "max": max_run,
            },
            "mean_vs_max_official": mean_vs_max,
            "robustness_runs_max_only": robustness,
            "robustness_comparison": robust_pairs,
        }
    finally:
        summary_path = os.path.join(args.out_dir, "overlap_compare_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved overlap comparison summary to {summary_path}")


if __name__ == "__main__":
    main()
