import argparse
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from compare_query_selection_pb import make_subset_gt_root
from debug_evidence_eval import (
    build_dataset,
    build_gt_events_post5,
    build_model,
    build_segments_debug,
    compute_event_matches,
    get_patch_kernel_frames,
    get_patch_stride_frames,
    load_config,
    pad_segments_to_min_len,
)
from src.utils.evaluation import evaluate


ZERO_PRED_FILES = [
    "BUK1_20181011_001004.wav",
    "BUK1_20181013_023504.wav",
    "BUK4_20161011_000804.wav",
    "BUK5_20161101_002104a.wav",
]

POSITIVE_CONTROL_FILES = [
    "BUK4_20171022_004304a.wav",
    "BUK5_20180921_015906a.wav",
]


@dataclass
class FileCache:
    audio_name: str
    subset: str
    csv_path: str
    query_window_starts: np.ndarray
    query_window_len_frames: int
    frame_sec: float
    patch_stride_frames: int
    patch_kernel_frames: int
    patch_stride_sec: float
    gt_events: List[Tuple[float, float]]
    audio_duration_sec: float
    d_pos_windows: np.ndarray
    d_neg_windows: np.ndarray
    margin_windows: np.ndarray
    prob_windows: np.ndarray
    token_start_sec: np.ndarray
    token_end_sec: np.ndarray
    global_start_frame: int
    global_end_frame: int
    frame_time_axis: np.ndarray
    frame_group_indices: np.ndarray
    frame_group_starts: np.ndarray
    frame_group_values: np.ndarray
    agg_mean_pre: np.ndarray
    agg_mean_post: np.ndarray
    overlap_count: np.ndarray
    low_threshold: float
    high_threshold: float
    min_event_duration: float
    median_filter_size: int
    postproc_mode: str
    postproc_param: float
    primary_key: str


def set_frozen_baseline(cfg, dataset, model, query_batch_size_override: Optional[int] = None):
    cfg.eval_param.query_selection_mode = "all_windows_streaming"
    dataset.query_selection_mode = "all_windows_streaming"
    dataset.query_window_cap = int(getattr(cfg.eval_param, "query_window_cap", 5000))
    dataset.eval_param.query_selection_mode = "all_windows_streaming"
    dataset.eval_param.query_window_cap = dataset.query_window_cap
    model.hparams.eval.query_selection_mode = "all_windows_streaming"
    model.hparams.eval.query_window_cap = dataset.query_window_cap
    model.hparams.eval.timeline_mode = "global_grid"
    if query_batch_size_override is not None:
        cfg.eval_param.query_batch_size = int(query_batch_size_override)
        dataset.eval_param.query_batch_size = int(query_batch_size_override)
        model.hparams.eval.query_batch_size = int(query_batch_size_override)


def get_primary_key(model) -> str:
    low = float(getattr(model.hparams.eval, "low_threshold", 0.55))
    high = float(getattr(model.hparams.eval, "high_threshold", 0.65))
    return f"{low:.2f}-{high:.2f}"


def build_index_lookup(dataset) -> Dict[str, int]:
    return {
        os.path.basename(csv_path).replace(".csv", ".wav"): idx
        for idx, csv_path in enumerate(dataset.all_csv_files)
    }


def read_official_postproc_choice(summary_path: str) -> Tuple[str, float]:
    fallback = ("post_proc_new", 0.2)
    if not summary_path or not os.path.exists(summary_path):
        return fallback
    try:
        with open(summary_path, "r") as f:
            payload = json.load(f)
        best = payload["full_validation"]["best_reports"]["best_processed"]
        return str(best["mode"]), float(best["param"])
    except Exception:
        return fallback


def sigmoid_logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def stats_summary(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "max": 0.0, "p95": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "p95": float(np.percentile(arr, 95)),
    }


def overlap_mask(
    span_start_sec: np.ndarray,
    span_end_sec: np.ndarray,
    interval: Tuple[float, float],
) -> np.ndarray:
    start, end = float(interval[0]), float(interval[1])
    return (span_end_sec > start) & (span_start_sec < end)


def build_gt_union_mask(
    span_start_sec: np.ndarray,
    span_end_sec: np.ndarray,
    gt_events: Sequence[Tuple[float, float]],
) -> np.ndarray:
    mask = np.zeros(len(span_start_sec), dtype=bool)
    for interval in gt_events:
        mask |= overlap_mask(span_start_sec, span_end_sec, interval)
    return mask


def any_local_peak(values: np.ndarray) -> bool:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return False
    if arr.size == 1:
        return True
    for idx, val in enumerate(arr):
        left = arr[idx - 1] if idx > 0 else -np.inf
        right = arr[idx + 1] if idx < arr.size - 1 else -np.inf
        if val >= left and val >= right:
            return True
    return False


def iou_interval(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    if overlap <= 0.0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return overlap / union if union > 0.0 else 0.0


def best_overlap_with_preds(
    gt_event: Tuple[float, float],
    pred_events: Sequence[Tuple[float, float]],
) -> Dict[str, float]:
    if not pred_events:
        return {"best_iou": 0.0, "best_overlap_sec": 0.0}
    best_iou = 0.0
    best_overlap = 0.0
    for pred in pred_events:
        overlap = max(0.0, min(pred[1], gt_event[1]) - max(pred[0], gt_event[0]))
        iou = iou_interval(gt_event, pred)
        if iou > best_iou or (iou == best_iou and overlap > best_overlap):
            best_iou = iou
            best_overlap = overlap
    return {"best_iou": float(best_iou), "best_overlap_sec": float(best_overlap)}


def append_predictions(store: Dict, audio_name: str, intervals: Sequence[Tuple[float, float]]):
    for start, end in intervals:
        store["name_list"].append(audio_name)
        store["onset_list"].append(float(start))
        store["offset_list"].append(float(end))


def write_prediction_csv(csv_path: str, pred_map: Dict[str, Sequence[Tuple[float, float]]]):
    import pandas as pd

    rows = []
    for audio_name, intervals in pred_map.items():
        for start, end in intervals:
            rows.append(
                {
                    "Audiofilename": os.path.basename(audio_name),
                    "Starttime": float(start),
                    "Endtime": float(end),
                }
            )
    df = pd.DataFrame(rows, columns=["Audiofilename", "Starttime", "Endtime"])
    if len(df) == 0:
        df = pd.DataFrame(columns=["Audiofilename", "Starttime", "Endtime"])
    df.to_csv(csv_path, index=False)


def evaluate_prediction_map(
    pred_map: Dict[str, Sequence[Tuple[float, float]]],
    cfg,
    subset_name: Optional[str] = None,
) -> Dict:
    temp_root = tempfile.mkdtemp(prefix="pb_failure_eval_")
    try:
        if subset_name is None:
            gt_root = cfg.path.eval_dir
        else:
            gt_root = make_subset_gt_root(cfg.path.eval_dir, subset_name, temp_root)
        pred_csv = os.path.join(temp_root, "Eval_raw.csv")
        write_prediction_csv(pred_csv, pred_map)
        overall, indiv, per_set, per_audio = evaluate(
            pred_csv,
            gt_root,
            "pb_failure_diag",
            "VAL",
            temp_root,
        )
        return {
            "overall": {k: float(v) for k, v in overall.items()},
            "per_set": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in per_set.items()},
            "per_audio": {
                k: {
                    "TP": int(v["TP"]),
                    "FP": int(v["FP"]),
                    "FN": int(v["FN"]),
                    **{kk: float(vv) for kk, vv in score_from_counts(v).items()},
                }
                for k, v in indiv.items()
            },
        }
    finally:
        try:
            import shutil

            shutil.rmtree(temp_root)
        except Exception:
            pass


def score_from_counts(counts: Dict[str, int]) -> Dict[str, float]:
    tp = int(counts["TP"])
    fp = int(counts["FP"])
    fn = int(counts["FN"])
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1e-5
    recall = tp / (tp + fn) if tp > 0 else 1e-5
    f1 = tp / (tp + 0.5 * (fp + fn)) if tp > 0 else 1e-5
    return {"precision": precision, "recall": recall, "fmeasure": f1}


def build_token_frame_spans(
    query_window_starts: np.ndarray,
    token_count: int,
    query_window_len_frames: int,
    patch_stride_frames: int,
    patch_kernel_frames: int,
) -> Tuple[np.ndarray, np.ndarray]:
    starts = []
    ends = []
    use_conv_geometry = patch_stride_frames > 0 and patch_kernel_frames > 0
    token_edges = None
    if not use_conv_geometry and token_count > 0:
        token_edges = np.linspace(0, query_window_len_frames, token_count + 1)
    for window_start in query_window_starts.tolist():
        for token_idx in range(token_count):
            if use_conv_geometry:
                local_start = token_idx * patch_stride_frames
                local_end = min(local_start + patch_kernel_frames, query_window_len_frames)
            else:
                local_start = int(np.floor(token_edges[token_idx]))
                local_end = int(np.ceil(token_edges[token_idx + 1]))
            if local_start >= query_window_len_frames:
                break
            local_end = max(local_end, local_start + 1)
            starts.append(int(window_start + local_start))
            ends.append(int(window_start + local_end))
    return np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def build_token_spans(
    query_window_starts: np.ndarray,
    token_count: int,
    query_window_len_frames: int,
    patch_stride_frames: int,
    patch_kernel_frames: int,
    frame_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    start_frames, end_frames = build_token_frame_spans(
        query_window_starts,
        token_count,
        query_window_len_frames,
        patch_stride_frames,
        patch_kernel_frames,
    )
    return start_frames.astype(np.float64) * frame_sec, end_frames.astype(np.float64) * frame_sec


def build_frame_contributions(
    prob_windows: np.ndarray,
    query_window_starts: np.ndarray,
    query_window_len_frames: int,
    patch_stride_frames: int,
    patch_kernel_frames: int,
) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if prob_windows.size == 0 or len(query_window_starts) == 0:
        empty_i64 = np.zeros((0,), dtype=np.int64)
        empty_f32 = np.zeros((0,), dtype=np.float32)
        return 0, 0, empty_i64, empty_i64, empty_f32, empty_i64

    query_window_starts = np.asarray(query_window_starts, dtype=np.int64).reshape(-1)
    token_start_frames, token_end_frames = build_token_frame_spans(
        query_window_starts,
        int(prob_windows.shape[1]),
        int(query_window_len_frames),
        int(patch_stride_frames),
        int(patch_kernel_frames),
    )
    global_start = int(query_window_starts.min())
    global_end = int(np.max(query_window_starts + int(query_window_len_frames)))
    global_end = max(global_end, global_start + 1)
    total_frames = global_end - global_start
    token_values = prob_windows.reshape(-1).astype(np.float32)

    rel_index_chunks = []
    value_chunks = []
    for start_frame, end_frame, token_val in zip(
        token_start_frames.tolist(),
        token_end_frames.tolist(),
        token_values.tolist(),
    ):
        rel_idx = np.arange(int(start_frame) - global_start, int(end_frame) - global_start, dtype=np.int32)
        rel_index_chunks.append(rel_idx)
        value_chunks.append(np.full(rel_idx.shape[0], float(token_val), dtype=np.float32))

    flat_indices = np.concatenate(rel_index_chunks, axis=0)
    flat_values = np.concatenate(value_chunks, axis=0)
    overlap_count = np.bincount(flat_indices, minlength=total_frames).astype(np.int64)

    order = np.argsort(flat_indices, kind="mergesort")
    sorted_indices = flat_indices[order].astype(np.int64)
    sorted_values = flat_values[order].astype(np.float32)
    group_starts = np.flatnonzero(
        np.r_[True, sorted_indices[1:] != sorted_indices[:-1]]
    ).astype(np.int64)
    group_indices = sorted_indices[group_starts].astype(np.int64)
    return global_start, global_end, group_indices, group_starts, sorted_values, overlap_count


def aggregate_from_contribs(
    total_frames: int,
    group_indices: np.ndarray,
    group_starts: np.ndarray,
    group_values: np.ndarray,
    mode: str,
    topk: int = 2,
) -> np.ndarray:
    out = np.zeros(int(total_frames), dtype=np.float32)
    if group_indices.size == 0:
        return out
    group_ends = np.r_[group_starts[1:], len(group_values)].astype(np.int64)
    if mode == "mean":
        sums = np.add.reduceat(group_values, group_starts).astype(np.float32)
        counts = (group_ends - group_starts).astype(np.float32)
        out[group_indices] = sums / counts
        return out
    if mode == "max":
        out[group_indices] = np.maximum.reduceat(group_values, group_starts).astype(np.float32)
        return out
    if mode == "topk_mean":
        for frame_idx, start_idx, end_idx in zip(
            group_indices.tolist(),
            group_starts.tolist(),
            group_ends.tolist(),
        ):
            values = group_values[int(start_idx) : int(end_idx)]
            k = max(1, min(int(topk), int(values.size)))
            top_vals = np.partition(values, values.size - k)[values.size - k :]
            out[int(frame_idx)] = float(top_vals.mean())
        return out
    raise ValueError(f"Unsupported aggregation mode: {mode}")


def median_filter_like_model(arr: np.ndarray, kernel_size: int) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32).copy()
    if kernel_size <= 1:
        return out
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    padded = np.pad(out, (pad, pad), mode="edge")
    try:
        windows = np.lib.stride_tricks.sliding_window_view(padded, kernel_size)
        return np.median(windows, axis=-1).astype(np.float32)
    except AttributeError:
        tmp = np.empty_like(out)
        for idx in range(len(out)):
            tmp[idx] = np.median(padded[idx : idx + kernel_size])
        return tmp.astype(np.float32)


def extract_low_segments(
    score: np.ndarray,
    time_axis: np.ndarray,
    offset_span_sec: float,
    low_threshold: float,
) -> List[Dict]:
    prob_thresh = np.where(score > low_threshold, 1, 0)
    changes = np.convolve(np.array([1, -1]), prob_thresh)
    onset_idx = np.where(changes == 1)[0]
    offset_idx = np.where(changes == -1)[0]
    out = []
    for on, off in zip(onset_idx.tolist(), offset_idx.tolist()):
        if on >= len(time_axis):
            continue
        off_idx = min(max(off - 1, on), len(time_axis) - 1)
        out.append(
            {
                "on_idx": int(on),
                "off_idx_exclusive": int(off),
                "onset_time": float(time_axis[on]),
                "offset_time": float(time_axis[off_idx] + offset_span_sec),
                "duration": float(time_axis[off_idx] + offset_span_sec - time_axis[on]),
                "max_prob": float(score[on:off].max()) if off > on else 0.0,
            }
        )
    return out


def run_event_extraction(
    score: np.ndarray,
    time_axis: np.ndarray,
    offset_span_sec: float,
    low_threshold: float,
    high_threshold: float,
    min_event_duration: float,
) -> Dict:
    low_segments = extract_low_segments(score, time_axis, offset_span_sec, low_threshold)
    duration_kept = []
    high_kept = []
    for seg in low_segments:
        if seg["duration"] >= min_event_duration:
            duration_kept.append(seg)
            if seg["max_prob"] >= high_threshold:
                high_kept.append((seg["onset_time"], seg["offset_time"]))
    return {
        "low_segments": low_segments,
        "duration_kept_segments": duration_kept,
        "high_kept_intervals": high_kept,
    }


def apply_postproc(intervals: Sequence[Tuple[float, float]], mode: str, param: float) -> Dict:
    if mode == "post_proc_new":
        kept = []
        removed = []
        for start, end in intervals:
            if (end - start) >= float(param):
                kept.append((float(start), float(end)))
            else:
                removed.append((float(start), float(end)))
        return {"kept": kept, "removed": removed}
    if mode == "post_proc":
        raise ValueError(
            "The current frozen baseline expects post_proc_new. "
            "If post_proc becomes the primary path, please extend this script."
        )
    return {"kept": list(intervals), "removed": []}


def per_stage_union_stats(values: np.ndarray, gt_mask: np.ndarray) -> Dict[str, Dict[str, float]]:
    return {
        "gt": stats_summary(values[gt_mask]),
        "background": stats_summary(values[~gt_mask]),
    }


def per_event_value_summary(
    values: np.ndarray,
    event_mask: np.ndarray,
    bg_values: np.ndarray,
) -> Dict:
    event_values = values[event_mask]
    bg_p95 = float(np.percentile(bg_values, 95)) if bg_values.size > 0 else 0.0
    event_stats = stats_summary(event_values)
    return {
        **event_stats,
        "local_peak_exists": bool(any_local_peak(event_values)),
        "peak_above_bg_p95": bool(event_stats["max"] > bg_p95),
        "bg_p95": bg_p95,
    }


def stage_e_reason_for_event(
    gt_event: Tuple[float, float],
    extraction: Dict,
    final_intervals: Sequence[Tuple[float, float]],
    removed_postproc: Sequence[Tuple[float, float]],
) -> Dict:
    low_overlap = [
        seg for seg in extraction["low_segments"] if iou_interval(gt_event, (seg["onset_time"], seg["offset_time"])) > 0.0
    ]
    duration_overlap = [
        seg
        for seg in extraction["duration_kept_segments"]
        if iou_interval(gt_event, (seg["onset_time"], seg["offset_time"])) > 0.0
    ]
    high_overlap = [
        interval for interval in extraction["high_kept_intervals"] if iou_interval(gt_event, interval) > 0.0
    ]
    final_overlap = [interval for interval in final_intervals if iou_interval(gt_event, interval) > 0.0]
    removed_overlap = [interval for interval in removed_postproc if iou_interval(gt_event, interval) > 0.0]

    reason = "matched"
    if not low_overlap:
        reason = "no_low_threshold_crossing"
    elif not duration_overlap:
        reason = "formed_fragment_removed_by_min_event_duration"
    elif not high_overlap:
        reason = "passed_low_but_not_high"
    elif not final_overlap and removed_overlap:
        reason = "formed_interval_removed_by_postproc"
    elif not final_overlap:
        reason = "formed_interval_but_disappeared"
    else:
        best = best_overlap_with_preds(gt_event, final_overlap)
        if best["best_iou"] < 0.3:
            reason = "formed_box_but_iou_below_0.3"
    best_final = best_overlap_with_preds(gt_event, final_overlap)
    best_high = best_overlap_with_preds(gt_event, high_overlap)
    return {
        "reason": reason,
        "low_overlap_count": int(len(low_overlap)),
        "duration_overlap_count": int(len(duration_overlap)),
        "high_overlap_count": int(len(high_overlap)),
        "postproc_overlap_count": int(len(final_overlap)),
        "removed_by_postproc_overlap_count": int(len(removed_overlap)),
        "best_high_iou": float(best_high["best_iou"]),
        "best_final_iou": float(best_final["best_iou"]),
    }


def classify_death_stage(
    event_rows: Sequence[Dict],
    low_threshold: float,
    high_threshold: float,
) -> Dict:
    low_margin = sigmoid_logit(low_threshold)
    high_margin = sigmoid_logit(high_threshold)
    unmatched = [row for row in event_rows if row["stage_e"]["reason"] != "matched"]
    if not unmatched:
        return {"death_stage": "matched", "stage_counts": {}}

    def stage_for_event(row: Dict) -> str:
        margin_max = row["stage_a"]["margin"]["max"]
        token_max = row["stage_b"]["prob_pos"]["max"]
        agg_pre_max = row["stage_c"]["agg_mean_pre"]["max"]
        agg_post_max = row["stage_d"]["agg_mean_post"]["max"]
        if margin_max < low_margin and token_max < low_threshold:
            return "raw_distance"
        if token_max < low_threshold and margin_max < high_margin:
            return "token_probability"
        if token_max >= low_threshold and agg_pre_max < low_threshold:
            return "global_grid_mean"
        if agg_pre_max >= low_threshold and agg_post_max < low_threshold:
            return "filter"
        return "threshold_event_extraction"

    counts = Counter(stage_for_event(row) for row in unmatched)
    priority = [
        "raw_distance",
        "token_probability",
        "global_grid_mean",
        "filter",
        "threshold_event_extraction",
    ]
    death_stage = max(priority, key=lambda key: (counts.get(key, 0), -priority.index(key)))
    return {"death_stage": death_stage, "stage_counts": dict(counts)}


def compute_file_cache(
    model,
    dataset,
    csv_path: str,
    device: torch.device,
    seed_base: int,
    postproc_mode: str,
    postproc_param: float,
) -> FileCache:
    seg = build_segments_debug(
        dataset,
        csv_path,
        disable_freqmask_aug=False,
        max_query_windows=None,
        selection_mode="all_windows_streaming",
        query_window_cap=dataset.query_window_cap,
    )
    x_pos = pad_segments_to_min_len(seg.x_pos, min_len=16)
    x_neg = pad_segments_to_min_len(seg.x_neg, min_len=16)
    if x_pos.shape[0] == 0 or x_neg.shape[0] == 0:
        raise RuntimeError(f"Empty support/negative set for {csv_path}")

    frame_sec = float(dataset.features.hop_mel) / float(dataset.features.sr)
    patch_stride_frames = int(get_patch_stride_frames(model))
    patch_kernel_frames = int(get_patch_kernel_frames(model))
    patch_stride_sec = patch_stride_frames * frame_sec
    q_batch_size = int(model.hparams.eval.query_batch_size)
    iterations = int(model.hparams.eval.iterations)
    samples_neg = int(model.hparams.eval.samples_neg)

    with torch.no_grad():
        x_pos_t = torch.as_tensor(x_pos, dtype=torch.float32, device=device)
        pos_proto = model.net(x_pos_t).detach().cpu().mean(dim=0)

        x_neg_t = torch.as_tensor(x_neg, dtype=torch.float32, device=device)
        prob_iter = []
        d_pos_iter = []
        d_neg_iter = []
        effective_starts_ref = None

        torch.manual_seed(int(seed_base))
        for _ in range(iterations):
            neg_indices = torch.randperm(x_neg_t.shape[0], device=device)[: min(samples_neg, x_neg_t.shape[0])]
            proto_neg = model.net(x_neg_t[neg_indices]).detach().cpu().mean(dim=0)

            prob_chunks = []
            d_pos_chunks = []
            d_neg_chunks = []
            effective_starts = []
            for start in range(0, len(seg.query_window_starts), q_batch_size):
                batch_starts = seg.query_window_starts[start : start + q_batch_size]
                x_q, valid_starts = model._load_query_patch_batch(
                    seg.audio_path,
                    batch_starts,
                    seg.seg_len,
                )
                if x_q.shape[0] == 0:
                    continue
                effective_starts.extend(valid_starts.tolist())
                x_q = x_q.to(device, non_blocking=True)
                x_query_seq = model.net(x_q, return_sequence=True)
                if x_query_seq.shape[-1] != pos_proto.shape[0] and hasattr(model.net, "proj"):
                    x_query_seq = model.net.proj(x_query_seq)
                x_query_seq = x_query_seq.detach().cpu()

                proto = torch.stack([pos_proto, proto_neg]).squeeze(0)
                dists = ((x_query_seq.unsqueeze(2) - proto.unsqueeze(0).unsqueeze(0)) ** 2).sum(-1)
                prob = torch.softmax(-dists, dim=2)
                d_pos_chunks.append(dists[:, :, 0].numpy())
                d_neg_chunks.append(dists[:, :, 1].numpy())
                prob_chunks.append(prob[:, :, 0].numpy())

            if not prob_chunks:
                raise RuntimeError(f"No query chunks produced for {csv_path}")
            if effective_starts_ref is None:
                effective_starts_ref = np.asarray(effective_starts, dtype=np.int64)
            else:
                cur = np.asarray(effective_starts, dtype=np.int64)
                if cur.shape != effective_starts_ref.shape or not np.array_equal(cur, effective_starts_ref):
                    raise RuntimeError(f"Streaming query window mismatch for {csv_path}")

            prob_iter.append(np.concatenate(prob_chunks, axis=0))
            d_pos_iter.append(np.concatenate(d_pos_chunks, axis=0))
            d_neg_iter.append(np.concatenate(d_neg_chunks, axis=0))

    prob_windows = np.mean(np.stack(prob_iter, axis=0), axis=0).astype(np.float32)
    d_pos_windows = np.mean(np.stack(d_pos_iter, axis=0), axis=0).astype(np.float32)
    d_neg_windows = np.mean(np.stack(d_neg_iter, axis=0), axis=0).astype(np.float32)
    margin_windows = (d_neg_windows - d_pos_windows).astype(np.float32)

    token_start_sec, token_end_sec = build_token_spans(
        effective_starts_ref,
        int(prob_windows.shape[1]),
        int(seg.query_window_len),
        patch_stride_frames,
        patch_kernel_frames,
        frame_sec,
    )
    (
        global_start_frame,
        global_end_frame,
        frame_group_indices,
        frame_group_starts,
        frame_group_values,
        overlap_count,
    ) = build_frame_contributions(
        prob_windows,
        effective_starts_ref,
        int(seg.query_window_len),
        patch_stride_frames,
        patch_kernel_frames,
    )
    total_frames = int(global_end_frame - global_start_frame)
    frame_time_axis = (global_start_frame + np.arange(total_frames, dtype=np.float32)) * frame_sec
    agg_mean_pre = aggregate_from_contribs(
        total_frames,
        frame_group_indices,
        frame_group_starts,
        frame_group_values,
        mode="mean",
    )
    agg_mean_check, agg_time_check, _ = model._project_probs_to_global_grid(
        prob_windows,
        query_window_starts=effective_starts_ref,
        query_window_len_frames=int(seg.query_window_len),
        patch_stride_frames=int(patch_stride_frames),
        patch_kernel_frames=int(patch_kernel_frames),
        frame_sec=float(frame_sec),
    )
    if agg_mean_pre.shape != agg_mean_check.shape or not np.allclose(agg_mean_pre, agg_mean_check, atol=1e-6):
        raise RuntimeError(f"Mean aggregation mismatch against model._project_probs_to_global_grid for {csv_path}")
    if agg_time_check.shape != frame_time_axis.shape or not np.allclose(agg_time_check, frame_time_axis, atol=1e-9):
        raise RuntimeError(f"Global-grid time axis mismatch for {csv_path}")

    median_filter_size = int(getattr(model.hparams.eval, "median_filter_size", 1))
    agg_mean_post = model._median_filter_1d(agg_mean_pre, median_filter_size)

    gt_events = build_gt_events_post5(__import__("pandas").read_csv(csv_path, header=0, index_col=False))
    audio_duration_sec = float(seg.audio_frame_count * frame_sec)
    return FileCache(
        audio_name=seg.audio_name,
        subset=seg.subset,
        csv_path=csv_path,
        query_window_starts=effective_starts_ref,
        query_window_len_frames=int(seg.query_window_len),
        frame_sec=frame_sec,
        patch_stride_frames=patch_stride_frames,
        patch_kernel_frames=patch_kernel_frames,
        patch_stride_sec=patch_stride_sec,
        gt_events=gt_events,
        audio_duration_sec=audio_duration_sec,
        d_pos_windows=d_pos_windows,
        d_neg_windows=d_neg_windows,
        margin_windows=margin_windows,
        prob_windows=prob_windows,
        token_start_sec=token_start_sec,
        token_end_sec=token_end_sec,
        global_start_frame=global_start_frame,
        global_end_frame=global_end_frame,
        frame_time_axis=frame_time_axis.astype(np.float64),
        frame_group_indices=frame_group_indices,
        frame_group_starts=frame_group_starts,
        frame_group_values=frame_group_values,
        agg_mean_pre=agg_mean_pre.astype(np.float32),
        agg_mean_post=agg_mean_post.astype(np.float32),
        overlap_count=overlap_count.astype(np.int64),
        low_threshold=float(getattr(model.hparams.eval, "low_threshold", 0.55)),
        high_threshold=float(getattr(model.hparams.eval, "high_threshold", 0.65)),
        min_event_duration=float(getattr(model.hparams.eval, "min_event_duration", 0.05)),
        median_filter_size=median_filter_size,
        postproc_mode=str(postproc_mode),
        postproc_param=float(postproc_param),
        primary_key=get_primary_key(model),
    )


def analyze_cache(cache: FileCache) -> Dict:
    token_prob = cache.prob_windows.reshape(-1)
    token_d_pos = cache.d_pos_windows.reshape(-1)
    token_d_neg = cache.d_neg_windows.reshape(-1)
    token_margin = cache.margin_windows.reshape(-1)

    token_gt_mask = build_gt_union_mask(cache.token_start_sec, cache.token_end_sec, cache.gt_events)
    frame_end_sec = cache.frame_time_axis + cache.frame_sec
    frame_gt_mask = build_gt_union_mask(cache.frame_time_axis, frame_end_sec, cache.gt_events)

    stage_a_union = {
        "d_pos": per_stage_union_stats(token_d_pos, token_gt_mask),
        "d_neg": per_stage_union_stats(token_d_neg, token_gt_mask),
        "margin": per_stage_union_stats(token_margin, token_gt_mask),
    }
    stage_b_union = {
        "prob_pos": per_stage_union_stats(token_prob, token_gt_mask),
    }
    stage_c_union = {
        "agg_mean_pre": per_stage_union_stats(cache.agg_mean_pre, frame_gt_mask),
        "overlap_count": per_stage_union_stats(cache.overlap_count, frame_gt_mask),
    }
    stage_d_union = {
        "agg_mean_post": per_stage_union_stats(cache.agg_mean_post, frame_gt_mask),
    }

    extraction = run_event_extraction(
        cache.agg_mean_post,
        cache.frame_time_axis,
        cache.frame_sec,
        cache.low_threshold,
        cache.high_threshold,
        cache.min_event_duration,
    )
    postproc = apply_postproc(
        extraction["high_kept_intervals"],
        cache.postproc_mode,
        cache.postproc_param,
    )
    final_intervals = postproc["kept"]
    final_match = compute_event_matches(final_intervals, cache.gt_events, min_iou=0.3)
    raw_match = compute_event_matches(extraction["high_kept_intervals"], cache.gt_events, min_iou=0.3)

    bg_token_prob = token_prob[~token_gt_mask]
    bg_agg_pre = cache.agg_mean_pre[~frame_gt_mask]
    bg_agg_post = cache.agg_mean_post[~frame_gt_mask]

    per_event = []
    for event_idx, gt_event in enumerate(cache.gt_events):
        token_event_mask = overlap_mask(cache.token_start_sec, cache.token_end_sec, gt_event)
        frame_event_mask = overlap_mask(cache.frame_time_axis, frame_end_sec, gt_event)
        stage_e = stage_e_reason_for_event(
            gt_event,
            extraction,
            final_intervals,
            postproc["removed"],
        )
        row = {
            "event_index": int(event_idx),
            "gt_event": [float(gt_event[0]), float(gt_event[1])],
            "stage_a": {
                "d_pos": per_event_value_summary(token_d_pos, token_event_mask, token_d_pos[~token_gt_mask]),
                "d_neg": per_event_value_summary(token_d_neg, token_event_mask, token_d_neg[~token_gt_mask]),
                "margin": per_event_value_summary(token_margin, token_event_mask, token_margin[~token_gt_mask]),
            },
            "stage_b": {
                "prob_pos": per_event_value_summary(token_prob, token_event_mask, bg_token_prob),
            },
            "stage_c": {
                "agg_mean_pre": per_event_value_summary(cache.agg_mean_pre, frame_event_mask, bg_agg_pre),
                "token_to_frame_max_ratio": (
                    float(
                        per_event_value_summary(cache.agg_mean_pre, frame_event_mask, bg_agg_pre)["max"]
                        / per_event_value_summary(token_prob, token_event_mask, bg_token_prob)["max"]
                    )
                    if per_event_value_summary(token_prob, token_event_mask, bg_token_prob)["max"] > 0
                    else 0.0
                ),
                "mean_overlap_count": (
                    float(cache.overlap_count[frame_event_mask].mean()) if np.any(frame_event_mask) else 0.0
                ),
            },
            "stage_d": {
                "agg_mean_post": per_event_value_summary(cache.agg_mean_post, frame_event_mask, bg_agg_post),
            },
            "stage_e": stage_e,
        }
        per_event.append(row)

    file_death = classify_death_stage(per_event, cache.low_threshold, cache.high_threshold)

    token_gt_max = stage_b_union["prob_pos"]["gt"]["max"]
    frame_pre_gt_max = stage_c_union["agg_mean_pre"]["gt"]["max"]
    token_bg_max = stage_b_union["prob_pos"]["background"]["max"]
    frame_pre_bg_max = stage_c_union["agg_mean_pre"]["background"]["max"]

    return {
        "audio_name": cache.audio_name,
        "subset": cache.subset,
        "csv_path": cache.csv_path,
        "audio_duration_sec": cache.audio_duration_sec,
        "primary_key": cache.primary_key,
        "thresholds": {
            "low": cache.low_threshold,
            "high": cache.high_threshold,
            "min_event_duration": cache.min_event_duration,
            "postproc_mode": cache.postproc_mode,
            "postproc_param": cache.postproc_param,
            "median_filter_size": cache.median_filter_size,
        },
        "margin_thresholds": {
            "low_margin": float(sigmoid_logit(cache.low_threshold)),
            "high_margin": float(sigmoid_logit(cache.high_threshold)),
        },
        "stage_a_union": stage_a_union,
        "stage_b_union": stage_b_union,
        "stage_c_union": stage_c_union,
        "stage_d_union": stage_d_union,
        "stage_e_file": {
            "raw_match_before_postproc": raw_match,
            "final_match_after_postproc": final_match,
            "low_segment_count": int(len(extraction["low_segments"])),
            "duration_kept_count": int(len(extraction["duration_kept_segments"])),
            "high_interval_count": int(len(extraction["high_kept_intervals"])),
            "postproc_final_count": int(len(final_intervals)),
            "postproc_removed_count": int(len(postproc["removed"])),
            "high_intervals": [[float(a), float(b)] for a, b in extraction["high_kept_intervals"]],
            "final_intervals": [[float(a), float(b)] for a, b in final_intervals],
            "removed_by_postproc": [[float(a), float(b)] for a, b in postproc["removed"]],
        },
        "peak_suppression": {
            "token_gt_max": float(token_gt_max),
            "frame_pre_gt_max": float(frame_pre_gt_max),
            "gt_max_decay_ratio": float(frame_pre_gt_max / token_gt_max) if token_gt_max > 0 else 0.0,
            "token_bg_max": float(token_bg_max),
            "frame_pre_bg_max": float(frame_pre_bg_max),
            "bg_max_decay_ratio": float(frame_pre_bg_max / token_bg_max) if token_bg_max > 0 else 0.0,
        },
        "per_event": per_event,
        "death_stage": file_death["death_stage"],
        "death_stage_counts": file_death["stage_counts"],
    }


def intervals_for_cache_with_aggregation(
    cache: FileCache,
    aggregation_mode: str,
    topk: int = 2,
    low_threshold: Optional[float] = None,
    high_threshold: Optional[float] = None,
) -> Dict:
    pre = aggregate_from_contribs(
        len(cache.frame_time_axis),
        cache.frame_group_indices,
        cache.frame_group_starts,
        cache.frame_group_values,
        mode=aggregation_mode,
        topk=topk,
    )
    post = median_filter_like_model(pre, int(cache.median_filter_size))

    low = float(cache.low_threshold if low_threshold is None else low_threshold)
    high = float(cache.high_threshold if high_threshold is None else high_threshold)
    extraction = run_event_extraction(
        post,
        cache.frame_time_axis,
        cache.frame_sec,
        low,
        high,
        cache.min_event_duration,
    )
    postproc = apply_postproc(
        extraction["high_kept_intervals"],
        cache.postproc_mode,
        cache.postproc_param,
    )
    final_intervals = postproc["kept"]
    return {
        "agg_pre": pre,
        "agg_post": post,
        "extraction": extraction,
        "postproc": postproc,
        "final_intervals": final_intervals,
        "match": compute_event_matches(final_intervals, cache.gt_events, min_iou=0.3),
        "raw_match": compute_event_matches(extraction["high_kept_intervals"], cache.gt_events, min_iou=0.3),
    }


def run_threshold_sweep(cache: FileCache, low_values: Sequence[float], high_values: Sequence[float]) -> List[Dict]:
    rows = []
    for low in low_values:
        for high in high_values:
            if high < low:
                continue
            info = intervals_for_cache_with_aggregation(
                cache,
                aggregation_mode="mean",
                topk=2,
                low_threshold=float(low),
                high_threshold=float(high),
            )
            rows.append(
                {
                    "low": float(low),
                    "high": float(high),
                    "raw_match": info["raw_match"],
                    "final_match": info["match"],
                    "high_interval_count": int(len(info["extraction"]["high_kept_intervals"])),
                    "final_interval_count": int(len(info["final_intervals"])),
                }
            )
    return rows


def run_aggregation_sweep(
    caches: Sequence[FileCache],
    aggregation_modes: Sequence[str],
    topk: int,
    cfg,
    subset_name: str = "PB",
) -> Dict:
    per_file = defaultdict(dict)
    pred_maps = {}
    for mode in aggregation_modes:
        pred_map = {}
        for cache in caches:
            info = intervals_for_cache_with_aggregation(cache, aggregation_mode=mode, topk=topk)
            pred_map[cache.audio_name] = info["final_intervals"]
            per_file[cache.audio_name][mode] = {
                "match": info["match"],
                "raw_match": info["raw_match"],
                "high_interval_count": int(len(info["extraction"]["high_kept_intervals"])),
                "final_interval_count": int(len(info["final_intervals"])),
                "gt_max_pre": float(
                    stats_summary(info["agg_pre"][build_gt_union_mask(cache.frame_time_axis, cache.frame_time_axis + cache.frame_sec, cache.gt_events)])["max"]
                ),
                "bg_max_pre": float(
                    stats_summary(info["agg_pre"][~build_gt_union_mask(cache.frame_time_axis, cache.frame_time_axis + cache.frame_sec, cache.gt_events)])["max"]
                ),
            }
        pred_maps[mode] = pred_map

    subset_eval = {
        mode: evaluate_prediction_map(pred_map, cfg, subset_name=subset_name)
        for mode, pred_map in pred_maps.items()
    }
    return {"per_file": dict(per_file), "subset_eval": subset_eval}


def full_dataset_eval_for_mode(
    model,
    dataset,
    cfg,
    device: torch.device,
    mode: str,
    topk: int,
    postproc_mode: str,
    postproc_param: float,
) -> Dict:
    lookup = build_index_lookup(dataset)
    pred_map = {}
    total = len(lookup)
    for item_idx, (audio_name, idx) in enumerate(lookup.items(), start=1):
        print(f"[audit] full sanity {item_idx}/{total}: {audio_name}", flush=True)
        csv_path = dataset.all_csv_files[idx]
        cache = compute_file_cache(
            model,
            dataset,
            csv_path,
            device,
            seed_base=1234 + idx,
            postproc_mode=postproc_mode,
            postproc_param=postproc_param,
        )
        info = intervals_for_cache_with_aggregation(cache, aggregation_mode=mode, topk=topk)
        pred_map[audio_name] = info["final_intervals"]
    return evaluate_prediction_map(pred_map, cfg, subset_name=None)


def summarize_controls(audits: Dict[str, Dict], control_files: Sequence[str]) -> Dict[str, Dict]:
    return {audio_name: audits[audio_name] for audio_name in control_files if audio_name in audits}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument(
        "--summary-path",
        default="query_selection_out_full_allwin/query_selection_summary.json",
    )
    parser.add_argument("--out", default="pb_failure_audit/pb_failure_layers.json")
    parser.add_argument("--query-batch-size", type=int, default=None)
    parser.add_argument("--agg-topk", type=int, default=2)
    parser.add_argument("--run-full-sanity", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(cfg)
    model = build_model(cfg, device)
    set_frozen_baseline(cfg, dataset, model, query_batch_size_override=args.query_batch_size)
    postproc_mode, postproc_param = read_official_postproc_choice(args.summary_path)

    target_files = ZERO_PRED_FILES + POSITIVE_CONTROL_FILES
    lookup = build_index_lookup(dataset)
    missing = [name for name in target_files if name not in lookup]
    if missing:
        raise RuntimeError(f"Missing files in dataset index: {missing}")

    caches = {}
    audits = {}
    for audio_name in target_files:
        print(f"[audit] computing cache for {audio_name}", flush=True)
        idx = lookup[audio_name]
        cache = compute_file_cache(
            model,
            dataset,
            dataset.all_csv_files[idx],
            device,
            seed_base=1234 + idx,
            postproc_mode=postproc_mode,
            postproc_param=postproc_param,
        )
        caches[audio_name] = cache
        print(f"[audit] analyzing stages for {audio_name}", flush=True)
        audits[audio_name] = analyze_cache(cache)

    print("[audit] running threshold sweeps", flush=True)
    threshold_sweeps = {
        audio_name: run_threshold_sweep(cache, low_values=[0.45, 0.50, 0.55], high_values=[0.55, 0.60, 0.65])
        for audio_name, cache in caches.items()
    }
    pb_caches = [caches[name] for name in target_files if caches[name].subset == "PB"]
    print("[audit] running aggregation sweep on PB subset", flush=True)
    agg_sweep = run_aggregation_sweep(
        pb_caches,
        aggregation_modes=["mean", "max", "topk_mean"],
        topk=int(args.agg_topk),
        cfg=cfg,
        subset_name="PB",
    )

    mean_pb = agg_sweep["subset_eval"]["mean"]["per_set"].get("PB", {})
    max_pb = agg_sweep["subset_eval"]["max"]["per_set"].get("PB", {})
    topk_pb = agg_sweep["subset_eval"]["topk_mean"]["per_set"].get("PB", {})

    ablation = None
    choose_mode = None
    mean_f1 = float(mean_pb.get("f-measure", 0.0))
    max_f1 = float(max_pb.get("f-measure", 0.0))
    topk_f1 = float(topk_pb.get("f-measure", 0.0))
    if max(max_f1, topk_f1) > mean_f1 + 0.01:
        choose_mode = "max" if max_f1 >= topk_f1 else "topk_mean"
        ablation = {
            "chosen_mode": choose_mode,
            "pb_only": agg_sweep["subset_eval"][choose_mode],
        }
        if args.run_full_sanity:
            print(f"[audit] running full sanity for {choose_mode}", flush=True)
            ablation["full_validation"] = full_dataset_eval_for_mode(
                model,
                dataset,
                cfg,
                device,
                mode=choose_mode,
                topk=int(args.agg_topk),
                postproc_mode=postproc_mode,
                postproc_param=postproc_param,
            )

    result = {
        "frozen_baseline_used": {
            "query_selection_mode": "all_windows_streaming",
            "timeline_mode": "global_grid",
            "overlap_aggregation": "mean",
            "low_threshold": float(model.hparams.eval.low_threshold),
            "high_threshold": float(model.hparams.eval.high_threshold),
            "median_filter_size": int(model.hparams.eval.median_filter_size),
            "min_event_duration": float(model.hparams.eval.min_event_duration),
            "postproc_mode": postproc_mode,
            "postproc_param": float(postproc_param),
            "l2_normalize_features": bool(getattr(model.hparams.eval, "l2_normalize_features", False)),
            "temperature_or_distance_logic_changed": False,
        },
        "zero_prediction_group": ZERO_PRED_FILES,
        "positive_controls": POSITIVE_CONTROL_FILES,
        "per_file_audit": audits,
        "positive_control_comparison": summarize_controls(audits, POSITIVE_CONTROL_FILES),
        "diagnostic_sweeps": {
            "threshold_sensitivity": threshold_sweeps,
            "aggregation": agg_sweep,
        },
        "minimal_ablation": ablation,
    }

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved layered PB audit to {args.out}")


if __name__ == "__main__":
    main()
