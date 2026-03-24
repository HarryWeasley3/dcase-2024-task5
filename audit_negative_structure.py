import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from audit_pushpull_scale_failure import encode_patch_prepost
from audit_upstream_geometry import (
    DEAD_QUARTET,
    POSITIVE_CONTROLS,
    REGRESSION_CONTROLS,
    build_gt_union_mask,
    build_index_lookup,
    build_support_shot_patches,
    build_token_frame_spans,
    roc_auc,
    sample_negative_prototypes,
    score_bundle,
    set_frozen_baseline,
    sqeuclidean,
    stats_summary,
    to_builtin,
)
from debug_evidence_eval import build_dataset, build_gt_events_post5, build_model, build_segments_debug, get_patch_kernel_frames, get_patch_stride_frames, load_config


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


def cosine_to_centroid(vectors: np.ndarray, centroid: np.ndarray, center: np.ndarray = None) -> np.ndarray:
    if vectors.size == 0:
        return np.zeros((0,), dtype=np.float32)
    vec = np.asarray(vectors, dtype=np.float32)
    cen = np.asarray(centroid, dtype=np.float32).reshape(1, -1)
    if center is not None:
        center = np.asarray(center, dtype=np.float32).reshape(1, -1)
        vec = vec - center
        cen = cen - center
    vec_n = l2_normalize(vec)
    cen_n = l2_normalize(cen)[0]
    return np.sum(vec_n * cen_n[None, :], axis=1).astype(np.float32)


def max_cosine_to_set(vectors: np.ndarray, refs: np.ndarray, chunk_size: int = 2048, center: np.ndarray = None) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    refs = np.asarray(refs, dtype=np.float32)
    if vectors.size == 0 or refs.size == 0:
        return np.zeros((vectors.shape[0],), dtype=np.float32)
    if center is not None:
        center = np.asarray(center, dtype=np.float32).reshape(1, -1)
        vectors = vectors - center
        refs = refs - center
    vec_n = l2_normalize(vectors)
    ref_n = l2_normalize(refs)
    out = np.full((vec_n.shape[0],), -1.0, dtype=np.float32)
    for start in range(0, vec_n.shape[0], int(chunk_size)):
        chunk = vec_n[start : start + int(chunk_size)]
        sim = chunk @ ref_n.T
        out[start : start + int(chunk_size)] = sim.max(axis=1).astype(np.float32)
    return out


def nearest_event_gap_sec(
    span_start_sec: np.ndarray,
    span_end_sec: np.ndarray,
    events_sec: Sequence[Tuple[float, float]],
) -> np.ndarray:
    start = np.asarray(span_start_sec, dtype=np.float64).reshape(-1)
    end = np.asarray(span_end_sec, dtype=np.float64).reshape(-1)
    gap = np.full((start.shape[0],), np.inf, dtype=np.float64)
    for onset, offset in events_sec:
        cur = np.maximum.reduce([
            np.zeros_like(start),
            float(onset) - end,
            start - float(offset),
        ])
        gap = np.minimum(gap, cur)
    return gap.astype(np.float32)


def support_intervals(df_eval: pd.DataFrame, dataset) -> List[Tuple[float, float]]:
    key = dataset.find_positive_label(df_eval)
    q_list = df_eval[key].to_numpy()
    index_sup = np.where(q_list == "POS")[0][: dataset.train_param.n_shot]
    out = []
    for index in index_sup.tolist():
        row = df_eval.iloc[index]
        out.append((float(row["Starttime"]), float(row["Endtime"])))
    return out


def pooled_feature_vector(
    feature: np.ndarray,
    start_frame: int,
    end_frame: int,
) -> np.ndarray:
    start = max(int(start_frame), 0)
    end = min(int(end_frame), int(feature.shape[0]))
    if end <= start:
        return np.zeros((feature.shape[1],), dtype=np.float32)
    return np.asarray(feature[start:end], dtype=np.float32).mean(axis=0)


def pool_token_features(
    feat_logmel: np.ndarray,
    token_start_frames: np.ndarray,
    token_end_frames: np.ndarray,
) -> np.ndarray:
    pooled = []
    for s, e in zip(token_start_frames.tolist(), token_end_frames.tolist()):
        pooled.append(pooled_feature_vector(feat_logmel, int(s), int(e)))
    if not pooled:
        return np.zeros((0, feat_logmel.shape[1]), dtype=np.float32)
    return np.stack(pooled, axis=0).astype(np.float32)


def extract_query_pre_post(
    model,
    seg,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    q_batch_size = int(model.hparams.eval.query_batch_size)
    pre_chunks = []
    post_chunks = []
    effective_starts = []
    with torch.no_grad():
        for start in range(0, len(seg.query_window_starts), q_batch_size):
            batch_starts = seg.query_window_starts[start : start + q_batch_size]
            x_q, valid_starts = model._load_query_patch_batch(seg.audio_path, batch_starts, seg.seg_len)
            if x_q.shape[0] == 0:
                continue
            effective_starts.extend(valid_starts.tolist())
            x_q = x_q.to(device, non_blocking=True)
            seq_pre = model.net(x_q, return_sequence=True)
            seq_post = model._project_sequence_embeddings(seq_pre, int(model.hparams.features.embedding_dim))
            pre_chunks.append(seq_pre.detach().cpu().numpy().astype(np.float32))
            post_chunks.append(seq_post.detach().cpu().numpy().astype(np.float32))
    if not pre_chunks:
        raise RuntimeError(f"No query chunks produced for {seg.audio_name}")
    token_pre = np.concatenate(pre_chunks, axis=0)
    token_post = np.concatenate(post_chunks, axis=0)
    starts = np.asarray(effective_starts, dtype=np.int64)
    token_start_frames, token_end_frames = build_token_frame_spans(
        starts,
        int(token_post.shape[1]),
        int(seg.query_window_len),
        int(get_patch_stride_frames(model)),
        int(get_patch_kernel_frames(model)),
    )
    return {
        "token_pre": token_pre.reshape(-1, token_pre.shape[-1]).astype(np.float32),
        "token_post": token_post.reshape(-1, token_post.shape[-1]).astype(np.float32),
        "effective_query_window_starts": starts,
        "token_start_frames": token_start_frames,
        "token_end_frames": token_end_frames,
    }


def split_bg_by_distance(
    bg_gap_sec: np.ndarray,
    near_threshold_sec: float,
    far_threshold_sec: float,
) -> Dict[str, np.ndarray]:
    bg_gap_sec = np.asarray(bg_gap_sec, dtype=np.float32)
    return {
        "near_boundary": bg_gap_sec <= float(near_threshold_sec),
        "far_background": bg_gap_sec >= float(far_threshold_sec),
        "mid_background": (bg_gap_sec > float(near_threshold_sec)) & (bg_gap_sec < float(far_threshold_sec)),
    }


def summarize_similarity_block(
    gt_vectors: np.ndarray,
    bg_vectors: np.ndarray,
    near_mask: np.ndarray,
    far_mask: np.ndarray,
    center: np.ndarray = None,
) -> Dict:
    gt_vectors = np.asarray(gt_vectors, dtype=np.float32)
    bg_vectors = np.asarray(bg_vectors, dtype=np.float32)
    if gt_vectors.size == 0:
        zero = stats_summary(np.zeros((0,), dtype=np.float32))
        return {
            "gt_to_gt_centroid": zero,
            "bg_to_gt_centroid": zero,
            "near_bg_to_gt_centroid": zero,
            "far_bg_to_gt_centroid": zero,
            "bg_to_best_gt_token": zero,
            "near_bg_to_best_gt_token": zero,
            "far_bg_to_best_gt_token": zero,
        }
    gt_centroid = gt_vectors.mean(axis=0).astype(np.float32)
    gt_to_centroid = cosine_to_centroid(gt_vectors, gt_centroid, center=center)
    bg_to_centroid = cosine_to_centroid(bg_vectors, gt_centroid, center=center)
    bg_to_best_gt = max_cosine_to_set(bg_vectors, gt_vectors, center=center)
    near_mask = np.asarray(near_mask, dtype=bool)
    far_mask = np.asarray(far_mask, dtype=bool)
    return {
        "gt_to_gt_centroid": stats_summary(gt_to_centroid),
        "bg_to_gt_centroid": stats_summary(bg_to_centroid),
        "near_bg_to_gt_centroid": stats_summary(bg_to_centroid[near_mask]),
        "far_bg_to_gt_centroid": stats_summary(bg_to_centroid[far_mask]),
        "bg_to_best_gt_token": stats_summary(bg_to_best_gt),
        "near_bg_to_best_gt_token": stats_summary(bg_to_best_gt[near_mask]),
        "far_bg_to_best_gt_token": stats_summary(bg_to_best_gt[far_mask]),
    }


def hist_counts(indices: np.ndarray, num_bins: int) -> List[int]:
    if indices.size == 0:
        return [0 for _ in range(int(num_bins))]
    counts = np.bincount(indices.astype(np.int64), minlength=int(num_bins))
    return [int(v) for v in counts.tolist()]


def topk_records(
    ranking_indices: np.ndarray,
    k: int,
    token_start_sec: np.ndarray,
    token_end_sec: np.ndarray,
    bg_gap_sec: np.ndarray,
    near_mask: np.ndarray,
    frontend_gt_centroid: np.ndarray,
    pre_gt_centroid: np.ndarray,
    post_gt_centroid: np.ndarray,
    max_post_to_gt: np.ndarray,
    d_pos_proto: np.ndarray,
    d_best_shot: np.ndarray,
    margin: np.ndarray,
    token_mean_to_bg_mean_ratio: np.ndarray,
    token_max_to_bg_p95_ratio: np.ndarray,
    peak_like_mask: np.ndarray,
) -> Tuple[List[Dict], Dict]:
    chosen = ranking_indices[: int(k)]
    rows = []
    for idx in chosen.tolist():
        rows.append(
            {
                "token_index": int(idx),
                "start_sec": float(token_start_sec[idx]),
                "end_sec": float(token_end_sec[idx]),
                "center_sec": float(0.5 * (token_start_sec[idx] + token_end_sec[idx])),
                "distance_to_gt_sec": float(bg_gap_sec[idx]),
                "near_boundary": bool(near_mask[idx]),
                "frontend_to_gt_centroid": float(frontend_gt_centroid[idx]),
                "encoder_pre_to_gt_centroid": float(pre_gt_centroid[idx]),
                "proj_post_to_gt_centroid": float(post_gt_centroid[idx]),
                "proj_post_to_best_gt": float(max_post_to_gt[idx]),
                "d_pos_proto": float(d_pos_proto[idx]),
                "d_best_shot": float(d_best_shot[idx]),
                "best_shot_gain_over_proto": float(d_pos_proto[idx] - d_best_shot[idx]),
                "margin": float(margin[idx]),
                "token_mean_to_bg_mean_ratio": float(token_mean_to_bg_mean_ratio[idx]),
                "token_max_to_bg_p95_ratio": float(token_max_to_bg_p95_ratio[idx]),
                "event_like_peak": bool(peak_like_mask[idx]),
            }
        )
    return rows, {
        "count": int(len(rows)),
        "near_boundary_fraction": float(np.mean([r["near_boundary"] for r in rows])) if rows else 0.0,
        "mean_distance_to_gt_sec": float(np.mean([r["distance_to_gt_sec"] for r in rows])) if rows else 0.0,
        "event_like_peak_fraction": float(np.mean([r["event_like_peak"] for r in rows])) if rows else 0.0,
        "mean_proj_post_to_gt_centroid": float(np.mean([r["proj_post_to_gt_centroid"] for r in rows])) if rows else 0.0,
        "mean_proj_post_to_best_gt": float(np.mean([r["proj_post_to_best_gt"] for r in rows])) if rows else 0.0,
        "mean_token_max_to_bg_p95_ratio": float(np.mean([r["token_max_to_bg_p95_ratio"] for r in rows])) if rows else 0.0,
    }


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

    query = extract_query_pre_post(model, seg, device)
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
    pre_gt = query["token_pre"][token_gt_mask]
    pre_bg = query["token_pre"][token_bg_mask]
    post_gt = query["token_post"][token_gt_mask]
    post_bg = query["token_post"][token_bg_mask]
    frontend_center = frontend_tokens.mean(axis=0).astype(np.float32)
    pre_center = query["token_pre"].mean(axis=0).astype(np.float32)
    post_center = query["token_post"].mean(axis=0).astype(np.float32)

    frontend_block = summarize_similarity_block(frontend_gt, frontend_bg, bg_split["near_boundary"], bg_split["far_background"], center=frontend_center)
    pre_block = summarize_similarity_block(pre_gt, pre_bg, bg_split["near_boundary"], bg_split["far_background"], center=pre_center)
    post_block = summarize_similarity_block(post_gt, post_bg, bg_split["near_boundary"], bg_split["far_background"], center=post_center)

    frame_energy = np.exp(np.clip(feat_logmel, -40.0, 40.0)).sum(axis=1)
    bg_energy = frame_energy[~build_gt_union_mask(np.arange(len(frame_energy)) / fps, (np.arange(len(frame_energy)) + 1) / fps, gt_events)]
    bg_energy_mean = float(bg_energy.mean()) if bg_energy.size else 1.0
    bg_energy_p95 = float(np.percentile(bg_energy, 95)) if bg_energy.size else 1.0
    token_mean_energy = []
    token_max_energy = []
    for s, e in zip(token_start_frames[token_bg_mask].tolist(), token_end_frames[token_bg_mask].tolist()):
        cur = frame_energy[int(s) : int(e)]
        if cur.size == 0:
            token_mean_energy.append(0.0)
            token_max_energy.append(0.0)
        else:
            token_mean_energy.append(float(cur.mean()))
            token_max_energy.append(float(cur.max()))
    token_mean_energy = np.asarray(token_mean_energy, dtype=np.float32)
    token_max_energy = np.asarray(token_max_energy, dtype=np.float32)
    token_mean_to_bg_mean_ratio = token_mean_energy / max(bg_energy_mean, 1e-12)
    token_max_to_bg_p95_ratio = token_max_energy / max(bg_energy_p95, 1e-12)
    peak_like_mask = token_max_energy > float(bg_energy_p95)

    support_shot_patches, support_shot_intervals = build_support_shot_patches(dataset, csv_path, seg.seg_len, seg.hop_seg)
    shot_patch_counts = [int(arr.shape[0]) for arr in support_shot_patches]
    stacked_support = np.concatenate(support_shot_patches, axis=0)
    support_features = encode_patch_prepost(model, stacked_support, device)
    support_post_by_shot = []
    start = 0
    for count in shot_patch_counts:
        end = start + int(count)
        support_post_by_shot.append(support_features["clip_post"][start:end].mean(axis=0))
        start = end
    support_shot_post = np.stack(support_post_by_shot, axis=0).astype(np.float32)
    pos_proto_post = support_features["clip_post"].mean(axis=0).astype(np.float32)
    neg_feat = encode_patch_prepost(model, seg.x_neg, device)
    neg_proto_iters = sample_negative_prototypes(
        neg_feat["clip_post"],
        iterations=int(model.hparams.eval.iterations),
        samples_neg=int(model.hparams.eval.samples_neg),
        seed_base=1234 + build_index_lookup(dataset)[seg.audio_name] if isinstance(build_index_lookup(dataset).get(seg.audio_name), int) else 1234,
    )

    token_scores = score_bundle(query["token_post"], pos_proto_post, neg_proto_iters, geometry="raw_sqeuclidean")
    d_pos = token_scores["d_pos"]
    d_neg = token_scores["d_neg"]
    margin = token_scores["margin"]
    bg_d_pos = d_pos[token_bg_mask]
    bg_margin = margin[token_bg_mask]
    bg_front_gt_centroid = cosine_to_centroid(frontend_bg, frontend_gt.mean(axis=0).astype(np.float32), center=frontend_center)
    bg_pre_gt_centroid = cosine_to_centroid(pre_bg, pre_gt.mean(axis=0).astype(np.float32), center=pre_center)
    bg_post_gt_centroid = cosine_to_centroid(post_bg, post_gt.mean(axis=0).astype(np.float32), center=post_center)
    bg_post_best_gt = max_cosine_to_set(post_bg, post_gt, center=post_center)
    bg_dists_to_shots = np.stack([sqeuclidean(post_bg, shot[None, :]) for shot in support_shot_post], axis=0)
    gt_dists_to_shots = np.stack([sqeuclidean(post_gt, shot[None, :]) for shot in support_shot_post], axis=0)
    bg_best_shot_dist = bg_dists_to_shots.min(axis=0)
    gt_best_shot_dist = gt_dists_to_shots.min(axis=0)
    bg_best_shot_idx = bg_dists_to_shots.argmin(axis=0)
    gt_best_shot_idx = gt_dists_to_shots.argmin(axis=0)
    gt_d_proto = d_pos[token_gt_mask]
    bg_d_proto = bg_d_pos
    gt_best_gain = gt_d_proto - gt_best_shot_dist
    bg_best_gain = bg_d_proto - bg_best_shot_dist

    near_mask_bg = bg_split["near_boundary"]
    far_mask_bg = bg_split["far_background"]

    rank_smallest_dpos = np.argsort(bg_d_pos)
    rank_highest_gtsim = np.argsort(-bg_post_best_gt)
    topk_dpos_rows, topk_dpos_summary = topk_records(
        rank_smallest_dpos,
        k=topk,
        token_start_sec=token_start_sec[token_bg_mask],
        token_end_sec=token_end_sec[token_bg_mask],
        bg_gap_sec=bg_gap_sec,
        near_mask=near_mask_bg,
        frontend_gt_centroid=bg_front_gt_centroid,
        pre_gt_centroid=bg_pre_gt_centroid,
        post_gt_centroid=bg_post_gt_centroid,
        max_post_to_gt=bg_post_best_gt,
        d_pos_proto=bg_d_pos,
        d_best_shot=bg_best_shot_dist,
        margin=bg_margin,
        token_mean_to_bg_mean_ratio=token_mean_to_bg_mean_ratio,
        token_max_to_bg_p95_ratio=token_max_to_bg_p95_ratio,
        peak_like_mask=peak_like_mask,
    )
    topk_gtsim_rows, topk_gtsim_summary = topk_records(
        rank_highest_gtsim,
        k=topk,
        token_start_sec=token_start_sec[token_bg_mask],
        token_end_sec=token_end_sec[token_bg_mask],
        bg_gap_sec=bg_gap_sec,
        near_mask=near_mask_bg,
        frontend_gt_centroid=bg_front_gt_centroid,
        pre_gt_centroid=bg_pre_gt_centroid,
        post_gt_centroid=bg_post_gt_centroid,
        max_post_to_gt=bg_post_best_gt,
        d_pos_proto=bg_d_pos,
        d_best_shot=bg_best_shot_dist,
        margin=bg_margin,
        token_mean_to_bg_mean_ratio=token_mean_to_bg_mean_ratio,
        token_max_to_bg_p95_ratio=token_max_to_bg_p95_ratio,
        peak_like_mask=peak_like_mask,
    )

    support_frontend = []
    for onset_sec, offset_sec in support_intervals(df_eval, dataset):
        s = int(np.floor(float(onset_sec) * fps))
        e = int(np.ceil(float(offset_sec) * fps))
        support_frontend.append(pooled_feature_vector(feat_logmel, s, e))
    support_frontend = np.stack(support_frontend, axis=0).astype(np.float32)
    support_mean_frontend = support_frontend.mean(axis=0).astype(np.float32)
    gt_to_support_front = max_cosine_to_set(frontend_gt, support_frontend, center=frontend_center)
    bg_to_support_front = max_cosine_to_set(frontend_bg, support_frontend, center=frontend_center)

    proto_auc = float(roc_auc(token_gt_mask, -d_pos))
    bestshot_all = np.zeros_like(d_pos, dtype=np.float32)
    bestshot_all[token_gt_mask] = gt_best_shot_dist.astype(np.float32)
    bestshot_all[token_bg_mask] = bg_best_shot_dist.astype(np.float32)
    bestshot_auc = float(roc_auc(token_gt_mask, -bestshot_all))

    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "feature_space": str(feature_suffix),
        "query_token_count": int(query["token_post"].shape[0]),
        "gt_token_count": int(token_gt_mask.sum()),
        "bg_token_count": int(token_bg_mask.sum()),
        "background_structure": {
            "similarity_mode": "centered_cosine_after_file_mean_subtraction",
            "near_threshold_sec": float(near_threshold_sec),
            "far_threshold_sec": float(far_threshold_sec),
            "bg_distance_to_gt_boundary_sec": stats_summary(bg_gap_sec),
            "bg_split_counts": {
                "near_boundary": int(near_mask_bg.sum()),
                "mid_background": int(bg_split["mid_background"].sum()),
                "far_background": int(far_mask_bg.sum()),
            },
            "frontend_logmel_similarity": frontend_block,
            "encoder_pre_similarity": pre_block,
            "proj_post_similarity": post_block,
            "support_frontend_consistency": {
                "gt_to_best_support_shot": stats_summary(gt_to_support_front),
                "bg_to_best_support_shot": stats_summary(bg_to_support_front),
                "support_mean_to_gt_tokens": stats_summary(cosine_to_centroid(frontend_gt, support_mean_frontend, center=frontend_center)),
                "support_mean_to_bg_tokens": stats_summary(cosine_to_centroid(frontend_bg, support_mean_frontend, center=frontend_center)),
            },
        },
        "hard_background_topk": {
            "by_smallest_d_pos_proto": {
                "k": int(topk),
                "summary": topk_dpos_summary,
                "tokens": topk_dpos_rows,
            },
            "by_highest_proj_post_similarity_to_gt": {
                "k": int(topk),
                "summary": topk_gtsim_summary,
                "tokens": topk_gtsim_rows,
            },
        },
        "prototype_reference_audit": {
            "positive_prototype_distance": {
                "gt": stats_summary(gt_d_proto),
                "background": stats_summary(bg_d_proto),
                "auc_using_neg_distance": proto_auc,
            },
            "best_single_shot_distance": {
                "gt": stats_summary(gt_best_shot_dist),
                "background": stats_summary(bg_best_shot_dist),
                "auc_using_neg_distance": bestshot_auc,
                "auc_gain_over_positive_prototype": float(bestshot_auc - proto_auc),
            },
            "best_shot_gain_over_positive_prototype": {
                "gt": stats_summary(gt_best_gain),
                "background": stats_summary(bg_best_gain),
                "gt_minus_background_mean": float(gt_best_gain.mean() - bg_best_gain.mean()) if gt_best_gain.size and bg_best_gain.size else 0.0,
            },
            "closest_support_shot_hist": {
                "gt": hist_counts(gt_best_shot_idx, support_shot_post.shape[0]),
                "background": hist_counts(bg_best_shot_idx, support_shot_post.shape[0]),
            },
            "per_shot_distance": [
                {
                    "shot_index": int(i),
                    "gt_distance": stats_summary(gt_dists_to_shots[i]),
                    "background_distance": stats_summary(bg_dists_to_shots[i]),
                }
                for i in range(int(support_shot_post.shape[0]))
            ],
        },
    }


def group_summary(files: Dict[str, Dict]) -> Dict[str, Dict]:
    out = {}
    for group_name, file_names in TARGET_GROUPS.items():
        rows = [files[name] for name in file_names if name in files]
        if not rows:
            continue
        out[group_name] = {
            "count": int(len(rows)),
            "bg_proj_similarity_to_gt_centroid_mean": float(np.mean([r["background_structure"]["proj_post_similarity"]["bg_to_gt_centroid"]["mean"] for r in rows])),
            "bg_proj_similarity_to_best_gt_p95_mean": float(np.mean([r["background_structure"]["proj_post_similarity"]["bg_to_best_gt_token"]["p95"] for r in rows])),
            "near_bg_proj_similarity_to_best_gt_mean": float(np.mean([r["background_structure"]["proj_post_similarity"]["near_bg_to_best_gt_token"]["mean"] for r in rows])),
            "far_bg_proj_similarity_to_best_gt_mean": float(np.mean([r["background_structure"]["proj_post_similarity"]["far_bg_to_best_gt_token"]["mean"] for r in rows])),
            "topk_dpos_near_boundary_fraction_mean": float(np.mean([r["hard_background_topk"]["by_smallest_d_pos_proto"]["summary"]["near_boundary_fraction"] for r in rows])),
            "topk_dpos_event_like_peak_fraction_mean": float(np.mean([r["hard_background_topk"]["by_smallest_d_pos_proto"]["summary"]["event_like_peak_fraction"] for r in rows])),
            "topk_dpos_mean_distance_to_gt_sec": float(np.mean([r["hard_background_topk"]["by_smallest_d_pos_proto"]["summary"]["mean_distance_to_gt_sec"] for r in rows])),
            "bestshot_auc_gain_mean": float(np.mean([r["prototype_reference_audit"]["best_single_shot_distance"]["auc_gain_over_positive_prototype"] for r in rows])),
            "gt_minus_bg_bestshot_gain_mean": float(np.mean([r["prototype_reference_audit"]["best_shot_gain_over_positive_prototype"]["gt_minus_background_mean"] for r in rows])),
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
    parser.add_argument("--out", default="negative_structure_audit/negative_structure_audit.json")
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
            print(f"[negative-structure-audit] {audio_name}", flush=True)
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
    print(f"Saved negative structure audit to {args.out}", flush=True)


if __name__ == "__main__":
    main()
