import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

from audit_negative_structure import (
    cosine_to_centroid,
    max_cosine_to_set,
    nearest_event_gap_sec,
    pool_token_features,
    split_bg_by_distance,
)
from audit_pushpull_scale_failure import encode_patch_prepost
from audit_upstream_geometry import (
    DEAD_QUARTET,
    POSITIVE_CONTROLS,
    REGRESSION_CONTROLS,
    build_gt_union_mask,
    build_index_lookup,
    build_support_shot_patches,
    build_token_frame_spans,
    sample_negative_prototypes,
    score_bundle,
    set_frozen_baseline,
    sqeuclidean,
    stats_summary,
    to_builtin,
)
from debug_evidence_eval import (
    build_dataset,
    build_gt_events_post5,
    build_model,
    build_segments_debug,
    get_patch_kernel_frames,
    get_patch_stride_frames,
    load_config,
    pad_segments_to_min_len,
)


TARGET_GROUPS = {
    "dead_quartet": DEAD_QUARTET,
    "positive_controls": POSITIVE_CONTROLS,
    "regression_controls": REGRESSION_CONTROLS,
}


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    denom = np.linalg.norm(x, axis=-1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return x / denom


def centered_pairwise_similarity(vectors: np.ndarray, center: np.ndarray) -> np.ndarray:
    vec = np.asarray(vectors, dtype=np.float32)
    if vec.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    vec = vec - np.asarray(center, dtype=np.float32)[None, :]
    vec_n = l2_normalize(vec)
    sim = vec_n @ vec_n.T
    return np.asarray(sim, dtype=np.float32)


def event_overlap_duration(interval_a: Tuple[float, float], interval_b: Tuple[float, float]) -> float:
    start = max(float(interval_a[0]), float(interval_b[0]))
    end = min(float(interval_a[1]), float(interval_b[1]))
    return max(0.0, end - start)


def any_gt_overlap(interval: Tuple[float, float], gt_events: Sequence[Tuple[float, float]], min_overlap_sec: float = 1e-9) -> bool:
    for gt in gt_events:
        if event_overlap_duration(interval, gt) > float(min_overlap_sec):
            return True
    return False


def nearest_gt_gap(interval: Tuple[float, float], gt_events: Sequence[Tuple[float, float]]) -> float:
    start = float(interval[0])
    end = float(interval[1])
    gaps = []
    for onset, offset in gt_events:
        gaps.append(max(0.0, max(float(onset) - end, start - float(offset))))
    return float(min(gaps)) if gaps else 0.0


def summarize_repetition(
    item_vectors: np.ndarray,
    item_centers_sec: np.ndarray,
    center: np.ndarray,
    similarity_threshold: float = 0.92,
    min_time_gap_sec: float = 5.0,
) -> List[Dict]:
    if item_vectors.shape[0] == 0:
        return []
    sim = centered_pairwise_similarity(item_vectors, center=center)
    rows: List[Dict] = []
    for idx in range(item_vectors.shape[0]):
        other_mask = np.ones((item_vectors.shape[0],), dtype=bool)
        other_mask[idx] = False
        if not np.any(other_mask):
            rows.append(
                {
                    "max_repeat_similarity": 0.0,
                    "repeat_partner_count": 0,
                    "long_range_repeat_count": 0,
                }
            )
            continue
        other_sim = sim[idx, other_mask]
        other_time = np.abs(item_centers_sec[other_mask] - item_centers_sec[idx])
        repeat_mask = other_sim >= float(similarity_threshold)
        long_range_mask = repeat_mask & (other_time >= float(min_time_gap_sec))
        rows.append(
            {
                "max_repeat_similarity": float(other_sim.max()) if other_sim.size else 0.0,
                "repeat_partner_count": int(repeat_mask.sum()),
                "long_range_repeat_count": int(long_range_mask.sum()),
            }
        )
    return rows


def classify_item(
    distance_to_gt_sec: float,
    near_boundary: bool,
    proj_to_best_gt: float,
    frontend_to_best_gt: float,
    support_best: float,
    event_like_peak: bool,
    repeat_partner_count: int,
    long_range_repeat_count: int,
    mean_to_bg_ratio: float,
    max_to_bg_p95_ratio: float,
) -> str:
    if near_boundary or float(distance_to_gt_sec) <= 0.20:
        return "boundary_spillover"
    if (
        float(proj_to_best_gt) >= 0.78
        and float(frontend_to_best_gt) >= 0.45
        and float(support_best) >= 0.72
        and bool(event_like_peak)
        and int(long_range_repeat_count) == 0
    ):
        return "possible_unlabeled_positive"
    if (
        float(proj_to_best_gt) >= 0.60
        and float(support_best) >= 0.58
        and int(repeat_partner_count) >= 1
        and int(long_range_repeat_count) >= 1
    ):
        return "stable_confuser_pattern"
    if bool(event_like_peak) or float(max_to_bg_p95_ratio) >= 1.10 or float(mean_to_bg_ratio) >= 1.05:
        return "sparse_event_like_peak"
    return "diffuse_background_noise"


def extract_query_post_embeddings(
    model,
    seg,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    q_batch_size = int(model.hparams.eval.query_batch_size)
    token_post_chunks = []
    effective_starts = []
    with torch.no_grad():
        for start in range(0, len(seg.query_window_starts), q_batch_size):
            batch_starts = seg.query_window_starts[start : start + q_batch_size]
            x_q, valid_starts = model._load_query_patch_batch(seg.audio_path, batch_starts, seg.seg_len)
            if x_q.shape[0] == 0:
                continue
            effective_starts.extend(valid_starts.tolist())
            x_q = x_q.to(device, non_blocking=True)
            seq_post = model.net(x_q, return_sequence=True)
            seq_post = model._project_sequence_embeddings(seq_post, int(model.hparams.features.embedding_dim))
            token_post_chunks.append(seq_post.detach().cpu().numpy().astype(np.float32))
    if not token_post_chunks:
        raise RuntimeError(f"No query chunks produced for {seg.audio_name}")
    token_post = np.concatenate(token_post_chunks, axis=0)
    starts = np.asarray(effective_starts, dtype=np.int64)
    token_start_frames, token_end_frames = build_token_frame_spans(
        starts,
        int(token_post.shape[1]),
        int(seg.query_window_len),
        int(get_patch_stride_frames(model)),
        int(get_patch_kernel_frames(model)),
    )
    return {
        "token_post": token_post.reshape(-1, token_post.shape[-1]).astype(np.float32),
        "effective_query_window_starts": starts,
        "token_start_frames": token_start_frames,
        "token_end_frames": token_end_frames,
    }


def compute_eval_probabilities(
    model,
    seg,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    frame_sec = float(model.hparams.features.hop_mel) / float(model.hparams.features.sr)
    patch_stride_frames = int(get_patch_stride_frames(model))
    patch_kernel_frames = int(get_patch_kernel_frames(model))
    q_batch_size = int(model.hparams.eval.query_batch_size)

    with torch.no_grad():
        x_pos_t = torch.as_tensor(pad_segments_to_min_len(seg.x_pos, min_len=16), dtype=torch.float32, device=device)
        pos_feat = model.net(x_pos_t).detach().cpu()
        pos_proto = pos_feat.mean(dim=0)

        x_neg_t = torch.as_tensor(pad_segments_to_min_len(seg.x_neg, min_len=16), dtype=torch.float32, device=device)
        prob_comb = []
        token_prob_windows_first = None
        query_window_starts_first = None
        torch.manual_seed(1234)
        for iter_idx in range(int(model.hparams.eval.iterations)):
            samples_neg = min(int(model.hparams.eval.samples_neg), int(x_neg_t.shape[0]))
            neg_indices = torch.randperm(int(x_neg_t.shape[0]), device=device)[:samples_neg]
            proto_neg = model.net(x_neg_t[neg_indices]).detach().cpu().mean(dim=0)
            prob_pos_window_chunks = []
            effective_query_window_starts = []
            for start in range(0, len(seg.query_window_starts), q_batch_size):
                batch_starts = seg.query_window_starts[start : start + q_batch_size]
                x_q, valid_starts = model._load_query_patch_batch(seg.audio_path, batch_starts, seg.seg_len)
                if x_q.shape[0] == 0:
                    continue
                effective_query_window_starts.extend(valid_starts.tolist())
                x_q = x_q.to(device, non_blocking=True)
                x_query_seq = model.net(x_q, return_sequence=True)
                if x_query_seq.shape[-1] != pos_proto.shape[0] and hasattr(model.net, "proj"):
                    x_query_seq = model.net.proj(x_query_seq)
                x_query_seq = x_query_seq.detach().cpu()
                proto = torch.stack([pos_proto, proto_neg]).squeeze(0)
                dists = ((x_query_seq.unsqueeze(2) - proto.unsqueeze(0).unsqueeze(0)) ** 2).sum(-1)
                prob = torch.softmax(-dists, dim=2)
                prob_pos_window_chunks.append(prob[:, :, 0].numpy())
            if not prob_pos_window_chunks:
                continue
            prob_pos_windows = np.concatenate(prob_pos_window_chunks, axis=0)
            query_window_starts_iter = np.asarray(effective_query_window_starts, dtype=np.int64)
            if token_prob_windows_first is None:
                token_prob_windows_first = prob_pos_windows.copy()
                query_window_starts_first = query_window_starts_iter.copy()
            prob_iter_arr, prob_time_axis_iter, global_grid_debug = model._project_probs_to_global_grid(
                prob_pos_windows,
                query_window_starts=query_window_starts_iter,
                query_window_len_frames=int(seg.query_window_len),
                patch_stride_frames=patch_stride_frames,
                patch_kernel_frames=patch_kernel_frames,
                frame_sec=frame_sec,
            )
            prob_comb.append(prob_iter_arr.astype(np.float32))

    if not prob_comb:
        return {
            "global_grid_prob": np.zeros((0,), dtype=np.float32),
            "global_grid_times": np.zeros((0,), dtype=np.float32),
            "token_prob_windows": np.zeros((0, 0), dtype=np.float32),
            "query_window_starts": np.zeros((0,), dtype=np.int64),
        }

    global_grid_prob = np.mean(np.stack(prob_comb, axis=0), axis=0).astype(np.float32)
    median_k = int(getattr(model.hparams.eval, "median_filter_size", 1))
    global_grid_prob = model._median_filter_1d(global_grid_prob, median_k)
    global_grid_times = (
        np.arange(global_grid_prob.shape[0], dtype=np.float32) * frame_sec
        + float(global_grid_debug["grid_start_frame"]) * frame_sec
    ).astype(np.float32)
    return {
        "global_grid_prob": global_grid_prob,
        "global_grid_times": global_grid_times,
        "token_prob_windows": token_prob_windows_first.astype(np.float32),
        "query_window_starts": query_window_starts_first.astype(np.int64),
    }


def extract_non_gt_segments(
    prob: np.ndarray,
    time_axis: np.ndarray,
    gt_events: Sequence[Tuple[float, float]],
    low_threshold: float,
    topk: int,
) -> Dict[str, List[Dict]]:
    prob = np.asarray(prob, dtype=np.float32).reshape(-1)
    time_axis = np.asarray(time_axis, dtype=np.float32).reshape(-1)
    if prob.size == 0 or time_axis.size == 0:
        return {"threshold_segments": [], "top_score_peaks": []}
    frame_sec = float(time_axis[1] - time_axis[0]) if time_axis.size > 1 else 0.01
    non_gt_mask = ~build_gt_union_mask(time_axis, time_axis + frame_sec, gt_events)

    # Threshold segments outside GT.
    above = (prob > float(low_threshold)).astype(np.int32)
    changes = np.convolve(np.array([1, -1], dtype=np.int32), above, mode="full")
    onset_idx = np.where(changes == 1)[0]
    offset_idx = np.where(changes == -1)[0]
    threshold_rows = []
    for on_idx, off_idx in zip(onset_idx.tolist(), offset_idx.tolist()):
        if off_idx <= on_idx:
            continue
        interval = (float(time_axis[min(on_idx, len(time_axis) - 1)]), float(time_axis[min(off_idx - 1, len(time_axis) - 1)] + frame_sec))
        if any_gt_overlap(interval, gt_events):
            continue
        seg_slice = slice(int(on_idx), int(min(off_idx, len(prob))))
        threshold_rows.append(
            {
                "start_sec": float(interval[0]),
                "end_sec": float(interval[1]),
                "duration_sec": float(interval[1] - interval[0]),
                "peak_prob": float(prob[seg_slice].max()) if off_idx > on_idx else 0.0,
                "mean_prob": float(prob[seg_slice].mean()) if off_idx > on_idx else 0.0,
                "distance_to_gt_sec": float(nearest_gt_gap(interval, gt_events)),
                "near_boundary": bool(nearest_gt_gap(interval, gt_events) <= 0.20),
            }
        )
    threshold_rows = sorted(threshold_rows, key=lambda row: (row["peak_prob"], row["mean_prob"]), reverse=True)[: int(topk)]

    # Top score peaks outside GT even if below low threshold.
    peaks, _ = find_peaks(prob, distance=1)
    peaks = np.asarray([idx for idx in peaks.tolist() if bool(non_gt_mask[idx])], dtype=np.int64)
    if peaks.size == 0:
        peaks = np.asarray(np.where(non_gt_mask)[0].tolist(), dtype=np.int64)
    peaks = peaks[np.argsort(-prob[peaks])[: int(topk)]]
    peak_rows = []
    for idx in peaks.tolist():
        start_sec = float(time_axis[idx])
        end_sec = float(time_axis[min(idx + 1, len(time_axis) - 1)] + frame_sec)
        interval = (start_sec, end_sec)
        peak_rows.append(
            {
                "frame_index": int(idx),
                "start_sec": start_sec,
                "end_sec": end_sec,
                "peak_prob": float(prob[idx]),
                "distance_to_gt_sec": float(nearest_gt_gap(interval, gt_events)),
                "near_boundary": bool(nearest_gt_gap(interval, gt_events) <= 0.20),
            }
        )
    return {"threshold_segments": threshold_rows, "top_score_peaks": peak_rows}


def attach_segment_features(
    rows: List[Dict],
    token_start_sec: np.ndarray,
    token_end_sec: np.ndarray,
    token_post: np.ndarray,
    frontend_tokens: np.ndarray,
    post_gt: np.ndarray,
    frontend_gt: np.ndarray,
    post_center: np.ndarray,
    frontend_center: np.ndarray,
    pos_proto_post: np.ndarray,
    support_shot_post: np.ndarray,
    bg_energy_mean: float,
    bg_energy_p95: float,
    frame_energy: np.ndarray,
    fps: float,
) -> List[Dict]:
    out = []
    for row in rows:
        seg_mask = (token_end_sec > float(row["start_sec"])) & (token_start_sec < float(row["end_sec"]))
        if not np.any(seg_mask):
            out.append(row)
            continue
        post_vec = token_post[seg_mask].mean(axis=0).astype(np.float32)
        front_vec = frontend_tokens[seg_mask].mean(axis=0).astype(np.float32)
        best_support_shot = float(max_cosine_to_set(post_vec[None, :], support_shot_post, center=post_center)[0])
        s_frame = max(int(np.floor(float(row["start_sec"]) * fps)), 0)
        e_frame = min(int(np.ceil(float(row["end_sec"]) * fps)), int(frame_energy.shape[0]))
        cur_energy = frame_energy[s_frame:e_frame]
        row2 = dict(row)
        row2.update(
            {
                "frontend_to_best_gt": float(max_cosine_to_set(front_vec[None, :], frontend_gt, center=frontend_center)[0]),
                "proj_post_to_best_gt": float(max_cosine_to_set(post_vec[None, :], post_gt, center=post_center)[0]),
                "support_mean_to_segment": float(cosine_to_centroid(post_vec[None, :], pos_proto_post, center=post_center)[0]),
                "support_best_shot_to_segment": best_support_shot,
                "d_pos_proto": float(sqeuclidean(post_vec[None, :], pos_proto_post[None, :])[0]),
                "segment_mean_to_bg_mean_ratio": float(cur_energy.mean() / max(bg_energy_mean, 1e-12)) if cur_energy.size else 0.0,
                "segment_max_to_bg_p95_ratio": float(cur_energy.max() / max(bg_energy_p95, 1e-12)) if cur_energy.size else 0.0,
                "event_like_peak": bool(cur_energy.max() > bg_energy_p95) if cur_energy.size else False,
            }
        )
        out.append(row2)
    return out


def summarize_category(rows: List[Dict]) -> Dict[str, int]:
    return {str(k): int(v) for k, v in Counter(row["category"] for row in rows).items()}


def audit_one_file(
    model,
    dataset,
    csv_path: str,
    device: torch.device,
    near_threshold_sec: float,
    far_threshold_sec: float,
    topk: int,
    feature_suffix: str,
) -> Dict:
    seg = build_segments_debug(
        dataset,
        csv_path,
        disable_freqmask_aug=False,
        max_query_windows=None,
        selection_mode="all_windows_streaming",
        query_window_cap=dataset.query_window_cap,
    )
    df_eval = pd.read_csv(csv_path, header=0, index_col=False)
    gt_events = build_gt_events_post5(df_eval.copy())
    fps = float(dataset.fps)
    frame_sec = float(dataset.features.hop_mel) / float(dataset.features.sr)

    query = extract_query_post_embeddings(model, seg, device)
    token_start_frames = query["token_start_frames"]
    token_end_frames = query["token_end_frames"]
    token_start_sec = token_start_frames.astype(np.float64) * frame_sec
    token_end_sec = token_end_frames.astype(np.float64) * frame_sec
    token_gt_mask = build_gt_union_mask(token_start_sec, token_end_sec, gt_events)
    token_bg_mask = ~token_gt_mask
    bg_gap_sec = nearest_event_gap_sec(token_start_sec[token_bg_mask], token_end_sec[token_bg_mask], gt_events)
    bg_split = split_bg_by_distance(bg_gap_sec, near_threshold_sec=near_threshold_sec, far_threshold_sec=far_threshold_sec)

    feat_logmel = np.asarray(dataset._load_feature_mmap(seg.audio_path, suffix=feature_suffix), dtype=np.float32)
    frontend_tokens = pool_token_features(feat_logmel, token_start_frames, token_end_frames)
    frontend_gt = frontend_tokens[token_gt_mask]
    frontend_bg = frontend_tokens[token_bg_mask]
    post_gt = query["token_post"][token_gt_mask]
    post_bg = query["token_post"][token_bg_mask]
    frontend_center = frontend_tokens.mean(axis=0).astype(np.float32)
    post_center = query["token_post"].mean(axis=0).astype(np.float32)

    frame_energy = np.exp(np.clip(feat_logmel, -40.0, 40.0)).sum(axis=1)
    frame_gt_mask = build_gt_union_mask(np.arange(len(frame_energy)) / fps, (np.arange(len(frame_energy)) + 1) / fps, gt_events)
    bg_energy = frame_energy[~frame_gt_mask]
    bg_energy_mean = float(bg_energy.mean()) if bg_energy.size else 1.0
    bg_energy_p95 = float(np.percentile(bg_energy, 95)) if bg_energy.size else 1.0
    token_mean_energy = []
    token_max_energy = []
    for s, e in zip(token_start_frames[token_bg_mask].tolist(), token_end_frames[token_bg_mask].tolist()):
        cur = frame_energy[int(s) : int(e)]
        token_mean_energy.append(float(cur.mean()) if cur.size else 0.0)
        token_max_energy.append(float(cur.max()) if cur.size else 0.0)
    token_mean_energy = np.asarray(token_mean_energy, dtype=np.float32)
    token_max_energy = np.asarray(token_max_energy, dtype=np.float32)
    token_mean_to_bg_mean_ratio = token_mean_energy / max(bg_energy_mean, 1e-12)
    token_max_to_bg_p95_ratio = token_max_energy / max(bg_energy_p95, 1e-12)
    peak_like_mask = token_max_energy > float(bg_energy_p95)

    support_shot_patches, _ = build_support_shot_patches(dataset, csv_path, seg.seg_len, seg.hop_seg)
    stacked_support = np.concatenate(support_shot_patches, axis=0)
    support_feat = encode_patch_prepost(model, stacked_support, device)
    shot_patch_counts = [int(arr.shape[0]) for arr in support_shot_patches]
    support_post_by_shot = []
    start = 0
    for count in shot_patch_counts:
        end = start + int(count)
        support_post_by_shot.append(support_feat["clip_post"][start:end].mean(axis=0))
        start = end
    support_shot_post = np.stack(support_post_by_shot, axis=0).astype(np.float32)
    pos_proto_post = support_feat["clip_post"].mean(axis=0).astype(np.float32)

    neg_feat = encode_patch_prepost(model, pad_segments_to_min_len(seg.x_neg, min_len=16), device)
    neg_proto_iters = sample_negative_prototypes(
        neg_feat["clip_post"],
        iterations=int(model.hparams.eval.iterations),
        samples_neg=int(model.hparams.eval.samples_neg),
        seed_base=1234 + build_index_lookup(dataset)[seg.audio_name],
    )

    token_scores = score_bundle(query["token_post"], pos_proto_post, neg_proto_iters, geometry="raw_sqeuclidean")
    d_pos = token_scores["d_pos"]
    margin = token_scores["margin"]
    bg_d_pos = d_pos[token_bg_mask]
    bg_margin = margin[token_bg_mask]
    bg_post_best_gt = max_cosine_to_set(post_bg, post_gt, center=post_center)
    bg_front_best_gt = max_cosine_to_set(frontend_bg, frontend_gt, center=frontend_center)
    bg_support_best = max_cosine_to_set(post_bg, support_shot_post, center=post_center)

    far_bg_mask = np.asarray(bg_split["far_background"], dtype=bool)
    far_indices = np.where(far_bg_mask)[0]
    if far_indices.size == 0:
        far_indices = np.arange(bg_d_pos.shape[0], dtype=np.int64)
    ranked_far = far_indices[np.argsort(bg_d_pos[far_indices])[: int(topk)]]

    top_post_vectors = post_bg[ranked_far]
    top_centers = 0.5 * (token_start_sec[token_bg_mask][ranked_far] + token_end_sec[token_bg_mask][ranked_far])
    repetition_rows = summarize_repetition(top_post_vectors, top_centers, center=post_center)

    hard_bg_rows = []
    for local_rank, bg_idx in enumerate(ranked_far.tolist()):
        rep = repetition_rows[local_rank]
        row = {
            "token_index": int(bg_idx),
            "start_sec": float(token_start_sec[token_bg_mask][bg_idx]),
            "end_sec": float(token_end_sec[token_bg_mask][bg_idx]),
            "center_sec": float(top_centers[local_rank]),
            "distance_to_gt_sec": float(bg_gap_sec[bg_idx]),
            "near_boundary": bool(bg_gap_sec[bg_idx] <= float(near_threshold_sec)),
            "frontend_to_best_gt": float(bg_front_best_gt[bg_idx]),
            "proj_post_to_best_gt": float(bg_post_best_gt[bg_idx]),
            "support_best_shot_to_token": float(bg_support_best[bg_idx]),
            "d_pos_proto": float(bg_d_pos[bg_idx]),
            "margin": float(bg_margin[bg_idx]),
            "token_mean_to_bg_mean_ratio": float(token_mean_to_bg_mean_ratio[bg_idx]),
            "token_max_to_bg_p95_ratio": float(token_max_to_bg_p95_ratio[bg_idx]),
            "event_like_peak": bool(peak_like_mask[bg_idx]),
            "max_repeat_similarity": float(rep["max_repeat_similarity"]),
            "repeat_partner_count": int(rep["repeat_partner_count"]),
            "long_range_repeat_count": int(rep["long_range_repeat_count"]),
        }
        row["category"] = classify_item(
            distance_to_gt_sec=row["distance_to_gt_sec"],
            near_boundary=row["near_boundary"],
            proj_to_best_gt=row["proj_post_to_best_gt"],
            frontend_to_best_gt=row["frontend_to_best_gt"],
            support_best=row["support_best_shot_to_token"],
            event_like_peak=row["event_like_peak"],
            repeat_partner_count=row["repeat_partner_count"],
            long_range_repeat_count=row["long_range_repeat_count"],
            mean_to_bg_ratio=row["token_mean_to_bg_mean_ratio"],
            max_to_bg_p95_ratio=row["token_max_to_bg_p95_ratio"],
        )
        hard_bg_rows.append(row)

    eval_prob = compute_eval_probabilities(model, seg, device)
    fp_rows = extract_non_gt_segments(
        eval_prob["global_grid_prob"],
        eval_prob["global_grid_times"],
        gt_events,
        low_threshold=float(model.hparams.eval.low_threshold),
        topk=int(topk),
    )
    fp_rows["threshold_segments"] = attach_segment_features(
        fp_rows["threshold_segments"],
        token_start_sec=token_start_sec,
        token_end_sec=token_end_sec,
        token_post=query["token_post"],
        frontend_tokens=frontend_tokens,
        post_gt=post_gt,
        frontend_gt=frontend_gt,
        post_center=post_center,
        frontend_center=frontend_center,
        pos_proto_post=pos_proto_post,
        support_shot_post=support_shot_post,
        bg_energy_mean=bg_energy_mean,
        bg_energy_p95=bg_energy_p95,
        frame_energy=frame_energy,
        fps=fps,
    )
    fp_rows["top_score_peaks"] = attach_segment_features(
        fp_rows["top_score_peaks"],
        token_start_sec=token_start_sec,
        token_end_sec=token_end_sec,
        token_post=query["token_post"],
        frontend_tokens=frontend_tokens,
        post_gt=post_gt,
        frontend_gt=frontend_gt,
        post_center=post_center,
        frontend_center=frontend_center,
        pos_proto_post=pos_proto_post,
        support_shot_post=support_shot_post,
        bg_energy_mean=bg_energy_mean,
        bg_energy_p95=bg_energy_p95,
        frame_energy=frame_energy,
        fps=fps,
    )

    fp_vectors = []
    fp_centers = []
    for row in fp_rows["top_score_peaks"]:
        seg_mask = (token_end_sec > float(row["start_sec"])) & (token_start_sec < float(row["end_sec"]))
        if np.any(seg_mask):
            fp_vectors.append(query["token_post"][seg_mask].mean(axis=0))
            fp_centers.append(0.5 * (float(row["start_sec"]) + float(row["end_sec"])))
    fp_vectors_np = np.stack(fp_vectors, axis=0).astype(np.float32) if fp_vectors else np.zeros((0, query["token_post"].shape[-1]), dtype=np.float32)
    fp_centers_np = np.asarray(fp_centers, dtype=np.float32)
    fp_rep = summarize_repetition(fp_vectors_np, fp_centers_np, center=post_center)
    for idx, row in enumerate(fp_rows["top_score_peaks"]):
        rep = fp_rep[idx] if idx < len(fp_rep) else {"max_repeat_similarity": 0.0, "repeat_partner_count": 0, "long_range_repeat_count": 0}
        row["max_repeat_similarity"] = float(rep["max_repeat_similarity"])
        row["repeat_partner_count"] = int(rep["repeat_partner_count"])
        row["long_range_repeat_count"] = int(rep["long_range_repeat_count"])
        row["category"] = classify_item(
            distance_to_gt_sec=row["distance_to_gt_sec"],
            near_boundary=row["near_boundary"],
            proj_to_best_gt=row.get("proj_post_to_best_gt", 0.0),
            frontend_to_best_gt=row.get("frontend_to_best_gt", 0.0),
            support_best=row.get("support_best_shot_to_segment", 0.0),
            event_like_peak=row.get("event_like_peak", False),
            repeat_partner_count=row["repeat_partner_count"],
            long_range_repeat_count=row["long_range_repeat_count"],
            mean_to_bg_ratio=row.get("segment_mean_to_bg_mean_ratio", 0.0),
            max_to_bg_p95_ratio=row.get("segment_max_to_bg_p95_ratio", 0.0),
        )

    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "gt_event_count": int(len(gt_events)),
        "hard_bg_far_topk": hard_bg_rows,
        "hard_bg_far_topk_category_hist": summarize_category(hard_bg_rows),
        "final_false_positive_candidates": fp_rows,
        "top_score_peak_category_hist": summarize_category(fp_rows["top_score_peaks"]),
        "representative_manual_check_ranges": {
            "hard_bg_far_topk": [
                {
                    "start_sec": float(row["start_sec"]),
                    "end_sec": float(row["end_sec"]),
                    "category": row["category"],
                }
                for row in hard_bg_rows[: min(5, len(hard_bg_rows))]
            ],
            "top_score_peaks": [
                {
                    "start_sec": float(row["start_sec"]),
                    "end_sec": float(row["end_sec"]),
                    "category": row["category"],
                    "peak_prob": float(row["peak_prob"]),
                }
                for row in fp_rows["top_score_peaks"][: min(5, len(fp_rows["top_score_peaks"]))]
            ],
        },
    }


def group_summary(files: Dict[str, Dict]) -> Dict[str, Dict]:
    out = {}
    for group_name, names in TARGET_GROUPS.items():
        rows = [files[name] for name in names if name in files]
        if not rows:
            continue
        hard_rows = [row for item in rows for row in item["hard_bg_far_topk"]]
        fp_peak_rows = [row for item in rows for row in item["final_false_positive_candidates"]["top_score_peaks"]]
        out[group_name] = {
            "file_count": int(len(rows)),
            "hard_bg_category_hist": {str(k): int(v) for k, v in Counter(row["category"] for row in hard_rows).items()},
            "fp_peak_category_hist": {str(k): int(v) for k, v in Counter(row["category"] for row in fp_peak_rows).items()},
            "hard_bg_far_fraction": float(np.mean([row["distance_to_gt_sec"] >= 1.0 for row in hard_rows])) if hard_rows else 0.0,
            "hard_bg_near_boundary_fraction": float(np.mean([row["near_boundary"] for row in hard_rows])) if hard_rows else 0.0,
            "hard_bg_gt_like_mean": float(np.mean([row["proj_post_to_best_gt"] for row in hard_rows])) if hard_rows else 0.0,
            "hard_bg_support_like_mean": float(np.mean([row["support_best_shot_to_token"] for row in hard_rows])) if hard_rows else 0.0,
            "hard_bg_event_like_peak_fraction": float(np.mean([row["event_like_peak"] for row in hard_rows])) if hard_rows else 0.0,
            "hard_bg_repeat_fraction": float(np.mean([row["long_range_repeat_count"] >= 1 for row in hard_rows])) if hard_rows else 0.0,
            "fp_peak_gt_like_mean": float(np.mean([row.get("proj_post_to_best_gt", 0.0) for row in fp_peak_rows])) if fp_peak_rows else 0.0,
            "fp_peak_repeat_fraction": float(np.mean([row.get("long_range_repeat_count", 0) >= 1 for row in fp_peak_rows])) if fp_peak_rows else 0.0,
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--feature-suffix", default="logmel")
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--near-threshold-sec", type=float, default=0.20)
    parser.add_argument("--far-threshold-sec", type=float, default=1.00)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--out", default="hardneg_falsepositive_audit/hardneg_falsepositive_audit.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(cfg)
    model = build_model(cfg, device)
    set_frozen_baseline(cfg, dataset, model, query_batch_size_override=args.query_batch_size)

    lookup = build_index_lookup(dataset)
    files = {}
    for group_name, file_names in TARGET_GROUPS.items():
        for audio_name in file_names:
            if audio_name not in lookup:
                raise RuntimeError(f"Missing file in dataset index: {audio_name}")
            print(f"[hardneg-fp-audit] {audio_name}", flush=True)
            files[audio_name] = audit_one_file(
                model=model,
                dataset=dataset,
                csv_path=dataset.all_csv_files[lookup[audio_name]],
                device=device,
                near_threshold_sec=float(args.near_threshold_sec),
                far_threshold_sec=float(args.far_threshold_sec),
                topk=int(args.topk),
                feature_suffix=str(args.feature_suffix),
            )

    result = {
        "frozen_eval_baseline": {
            "query_selection_mode": "all_windows_streaming",
            "timeline_mode": "global_grid",
            "overlap_aggregation": "max",
            "query_batch_size": int(args.query_batch_size),
            "feature_suffix": str(args.feature_suffix),
            "near_threshold_sec": float(args.near_threshold_sec),
            "far_threshold_sec": float(args.far_threshold_sec),
            "topk": int(args.topk),
        },
        "target_groups": TARGET_GROUPS,
        "files": files,
        "group_summary": group_summary(files),
    }
    with open(args.out, "w") as f:
        json.dump(to_builtin(result), f, indent=2)
    print(f"Saved hard-negative / false-positive audit to {args.out}", flush=True)


if __name__ == "__main__":
    main()
