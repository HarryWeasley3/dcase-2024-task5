import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from debug_evidence_eval import (
    build_dataset,
    build_gt_events_post5,
    build_model,
    build_segments_debug,
    compute_event_matches,
    get_patch_stride_frames,
    intervals_from_prob_timeline_only,
    load_config,
    pad_segments_to_min_len,
)


def overlap_interval(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def iou_interval(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    overlap = overlap_interval(a, b)
    if overlap <= 0.0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return overlap / union if union > 0 else 0.0


def local_peak_exists(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    if values.size == 1:
        return True
    for i in range(values.size):
        left = values[i - 1] if i > 0 else -np.inf
        right = values[i + 1] if i < values.size - 1 else -np.inf
        if values[i] >= left and values[i] >= right:
            return True
    return False


def stats(arr: np.ndarray) -> Dict[str, float]:
    if arr.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


def nearest_prediction(gt_event: Tuple[float, float], pred_events: List[Tuple[float, float]]) -> Dict:
    if not pred_events:
        return {
            "pred": None,
            "center_gap_sec": None,
            "start_gap_sec": None,
            "end_gap_sec": None,
            "iou": 0.0,
            "overlap_sec": 0.0,
        }
    gt_center = 0.5 * (gt_event[0] + gt_event[1])
    best = None
    best_key = None
    for pred in pred_events:
        pred_center = 0.5 * (pred[0] + pred[1])
        center_gap = abs(pred_center - gt_center)
        overlap = overlap_interval(gt_event, pred)
        iou = iou_interval(gt_event, pred)
        key = (center_gap, -iou, abs(pred[0] - gt_event[0]), abs(pred[1] - gt_event[1]))
        if best is None or key < best_key:
            best_key = key
            best = {
                "pred": [float(pred[0]), float(pred[1])],
                "center_gap_sec": float(center_gap),
                "start_gap_sec": float(abs(pred[0] - gt_event[0])),
                "end_gap_sec": float(abs(pred[1] - gt_event[1])),
                "iou": float(iou),
                "overlap_sec": float(overlap),
            }
    return best


def compute_probabilities(model, seg, dataset, device: torch.device):
    frame_sec = float(dataset.features.hop_mel) / float(dataset.features.sr)
    patch_stride_frames = get_patch_stride_frames(model)
    patch_stride_sec = patch_stride_frames * frame_sec

    x_pos = pad_segments_to_min_len(seg.x_pos, min_len=16)
    x_neg = pad_segments_to_min_len(seg.x_neg, min_len=16)
    x_query = pad_segments_to_min_len(seg.x_query, min_len=16)

    with torch.no_grad():
        x_pos_t = torch.as_tensor(x_pos, dtype=torch.float32, device=device)
        pos_proto = model.net(x_pos_t).detach().cpu().mean(dim=0)

        x_neg_t = torch.as_tensor(x_neg, dtype=torch.float32, device=device)
        samples_neg = min(int(model.hparams.eval.samples_neg), x_neg_t.shape[0])
        torch.manual_seed(1234)
        neg_indices = torch.randperm(x_neg_t.shape[0], device=device)[:samples_neg]
        proto_neg = model.net(x_neg_t[neg_indices]).detach().cpu().mean(dim=0)

        q_batch_size = int(model.hparams.eval.query_batch_size)
        prob_chunks = []
        for start in range(0, x_query.shape[0], q_batch_size):
            x_q = torch.as_tensor(x_query[start : start + q_batch_size], dtype=torch.float32, device=device)
            x_query_seq = model.net(x_q, return_sequence=True)
            if x_query_seq.shape[-1] != pos_proto.shape[0] and hasattr(model.net, "proj"):
                x_query_seq = model.net.proj(x_query_seq)
            x_query_seq = x_query_seq.detach().cpu()
            proto = torch.stack([pos_proto, proto_neg]).squeeze(0)
            dists = ((x_query_seq.unsqueeze(2) - proto.unsqueeze(0).unsqueeze(0)) ** 2).sum(-1)
            prob = torch.softmax(-dists, dim=2)
            prob_chunks.append(prob[:, :, 0].numpy())

    prob_mtx = np.concatenate(prob_chunks, axis=0)
    prob_final = prob_mtx.reshape(-1).copy()
    if model.hparams.eval.median_filter_size > 1:
        prob_final = model._median_filter_1d(prob_final, int(model.hparams.eval.median_filter_size))

    token_count = int(prob_mtx.shape[1])
    reconstructed_times = []
    for window_start_frame in seg.query_window_starts:
        token_frames = window_start_frame + np.arange(token_count) * patch_stride_frames
        reconstructed_times.extend((token_frames * frame_sec).tolist())
    reconstructed_times = np.array(reconstructed_times, dtype=np.float64)

    pred_intervals = intervals_from_prob_timeline_only(
        prob_final,
        reconstructed_times.tolist(),
        patch_stride_sec,
        float(model.hparams.eval.low_threshold),
        float(model.hparams.eval.high_threshold),
        float(model.hparams.eval.min_event_duration),
    )
    return prob_final, reconstructed_times, patch_stride_sec, pred_intervals


def audit_file(model, dataset, csv_path: str, device: torch.device) -> Dict:
    seg = build_segments_debug(dataset, csv_path, disable_freqmask_aug=False, max_query_windows=None)
    prob_final, reconstructed_times, patch_stride_sec, pred_intervals = compute_probabilities(
        model, seg, dataset, device
    )
    gt_events = build_gt_events_post5(__import__("pandas").read_csv(csv_path, header=0, index_col=False))
    token_ends = reconstructed_times + patch_stride_sec

    per_event = []
    gt_mask_total = np.zeros(len(prob_final), dtype=bool)
    for gt_start, gt_end in gt_events:
        overlap_mask = (token_ends > gt_start) & (reconstructed_times < gt_end)
        gt_mask_total |= overlap_mask
        covered = bool(overlap_mask.any())
        values = prob_final[overlap_mask]
        per_event.append(
            {
                "gt_event": [float(gt_start), float(gt_end)],
                "covered_by_query_timeline": covered,
                "coverage_count": int(overlap_mask.sum()),
                "prob_stats_in_gt_overlap": stats(values),
                "local_peak_exists": bool(local_peak_exists(values)),
                "nearest_prediction": nearest_prediction((gt_start, gt_end), pred_intervals),
            }
        )

    background_values = prob_final[~gt_mask_total]
    gt_values = prob_final[gt_mask_total]
    match = compute_event_matches(pred_intervals, gt_events, min_iou=0.3)
    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "query_time_range_sec": [
            float(reconstructed_times.min()) if len(reconstructed_times) else 0.0,
            float(token_ends.max()) if len(token_ends) else 0.0,
        ],
        "gt_event_count_post5": len(gt_events),
        "selected_logic_match": match,
        "predicted_events": [[float(a), float(b)] for a, b in pred_intervals],
        "gt_region_prob_stats": stats(gt_values),
        "background_prob_stats": stats(background_values),
        "per_event": per_event,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--subset", nargs="*", default=["PB", "ME"])
    parser.add_argument("--out", default="timeline_compare_out/pb_me_coverage_audit.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(cfg)
    model = build_model(cfg, device)

    results = {}
    for csv_path in dataset.all_csv_files:
        subset = os.path.basename(os.path.dirname(csv_path))
        if subset not in args.subset:
            continue
        results[os.path.basename(csv_path).replace(".csv", ".wav")] = audit_file(
            model, dataset, csv_path, device
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved audit to {args.out}")


if __name__ == "__main__":
    main()
