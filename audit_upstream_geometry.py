import argparse
import json
import math
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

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
from src.datamodules.components.test_loader_ada_seglen_better_neg_v2 import time_2_frame


DEAD_QUARTET = [
    "BUK1_20181011_001004.wav",
    "BUK1_20181013_023504.wav",
    "BUK4_20161011_000804.wav",
    "BUK5_20161101_002104a.wav",
]

POSITIVE_CONTROLS = [
    "BUK4_20171022_004304a.wav",
    "BUK5_20180921_015906a.wav",
]

REGRESSION_CONTROLS = [
    "ME1.wav",
    "file_423_487.wav",
]

GEOMETRY_GROUPS = {
    "dead_quartet": DEAD_QUARTET,
    "positive_controls": POSITIVE_CONTROLS,
    "regression_controls": REGRESSION_CONTROLS,
}


def set_frozen_baseline(cfg, dataset, model, query_batch_size_override: Optional[int] = None):
    cfg.eval_param.query_selection_mode = "all_windows_streaming"
    cfg.eval_param.overlap_aggregation = "max"
    dataset.query_selection_mode = "all_windows_streaming"
    dataset.query_window_cap = int(getattr(cfg.eval_param, "query_window_cap", 5000))
    dataset.eval_param.query_selection_mode = "all_windows_streaming"
    dataset.eval_param.query_window_cap = dataset.query_window_cap
    dataset.eval_param.overlap_aggregation = "max"
    model.hparams.eval.query_selection_mode = "all_windows_streaming"
    model.hparams.eval.query_window_cap = dataset.query_window_cap
    model.hparams.eval.timeline_mode = "global_grid"
    model.hparams.eval.overlap_aggregation = "max"
    if query_batch_size_override is not None:
        cfg.eval_param.query_batch_size = int(query_batch_size_override)
        dataset.eval_param.query_batch_size = int(query_batch_size_override)
        model.hparams.eval.query_batch_size = int(query_batch_size_override)


def build_index_lookup(dataset) -> Dict[str, int]:
    return {
        os.path.basename(csv_path).replace(".csv", ".wav"): idx
        for idx, csv_path in enumerate(dataset.all_csv_files)
    }


def stats_summary(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {
            "count": 0,
            "min": 0.0,
            "p05": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "p05": float(np.percentile(arr, 5)),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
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
    for window_start in np.asarray(query_window_starts, dtype=np.int64).tolist():
        for token_idx in range(int(token_count)):
            if use_conv_geometry:
                local_start = token_idx * int(patch_stride_frames)
                local_end = min(local_start + int(patch_kernel_frames), int(query_window_len_frames))
            else:
                local_start = int(np.floor(token_edges[token_idx]))
                local_end = int(np.ceil(token_edges[token_idx + 1]))
            if local_start >= int(query_window_len_frames):
                break
            local_end = max(local_end, local_start + 1)
            starts.append(int(window_start + local_start))
            ends.append(int(window_start + local_end))
    return np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float32)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    pos = int(labels.sum())
    neg = int((~labels).sum())
    if pos == 0 or neg == 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    rank_sum = float(ranks[labels].sum())
    auc = (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    denom = np.linalg.norm(arr, axis=-1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return arr / denom


def sqeuclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return np.sum((a - b) ** 2, axis=-1, dtype=np.float32)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = l2_normalize(a)
    b_n = l2_normalize(b)
    return 1.0 - np.sum(a_n * b_n, axis=-1)


def score_bundle(
    query_embs: np.ndarray,
    pos_proto: np.ndarray,
    neg_protos: np.ndarray,
    geometry: str,
) -> Dict[str, np.ndarray]:
    query = np.asarray(query_embs, dtype=np.float32)
    pos = np.asarray(pos_proto, dtype=np.float32)
    neg = np.asarray(neg_protos, dtype=np.float32)
    if query.ndim != 2:
        raise ValueError(f"Expected query_embs [N, D], got {query.shape}")
    if geometry == "raw_sqeuclidean":
        query_t, pos_t, neg_t = query, pos, neg

        def dist_fn(x, p):
            return sqeuclidean(x, p)

    elif geometry == "l2_sqeuclidean":
        query_t, pos_t, neg_t = l2_normalize(query), l2_normalize(pos), l2_normalize(neg)

        def dist_fn(x, p):
            return sqeuclidean(x, p)

    elif geometry == "cosine_distance":
        query_t, pos_t, neg_t = l2_normalize(query), l2_normalize(pos), l2_normalize(neg)

        def dist_fn(x, p):
            return 1.0 - np.sum(x * p, axis=-1)

    else:
        raise ValueError(f"Unsupported geometry: {geometry}")

    d_pos = dist_fn(query_t, pos_t)
    d_neg_all = np.stack([dist_fn(query_t, p) for p in neg_t], axis=0)
    d_neg = d_neg_all.mean(axis=0)
    margin = d_neg - d_pos
    return {
        "d_pos": d_pos.astype(np.float32),
        "d_neg": d_neg.astype(np.float32),
        "margin": margin.astype(np.float32),
        "d_neg_all": d_neg_all.astype(np.float32),
    }


def summarize_pos_neg(
    d_pos: np.ndarray,
    d_neg: np.ndarray,
    margin: np.ndarray,
    gt_mask: np.ndarray,
) -> Dict:
    gt_mask = np.asarray(gt_mask, dtype=bool).reshape(-1)
    bg_mask = ~gt_mask
    dpos_auc = roc_auc(gt_mask, -np.asarray(d_pos, dtype=np.float32))
    margin_auc = roc_auc(gt_mask, np.asarray(margin, dtype=np.float32))
    dneg_auc = roc_auc(gt_mask, np.asarray(d_neg, dtype=np.float32))
    gt_dpos = np.asarray(d_pos, dtype=np.float32)[gt_mask]
    bg_dpos = np.asarray(d_pos, dtype=np.float32)[bg_mask]
    gt_dneg = np.asarray(d_neg, dtype=np.float32)[gt_mask]
    bg_dneg = np.asarray(d_neg, dtype=np.float32)[bg_mask]
    gt_margin = np.asarray(margin, dtype=np.float32)[gt_mask]
    bg_margin = np.asarray(margin, dtype=np.float32)[bg_mask]
    return {
        "d_pos": {
            "gt": stats_summary(gt_dpos),
            "background": stats_summary(bg_dpos),
            "separation_gap_mean": float(bg_dpos.mean() - gt_dpos.mean()) if gt_dpos.size and bg_dpos.size else 0.0,
            "auc_using_neg_distance": float(dpos_auc),
        },
        "d_neg": {
            "gt": stats_summary(gt_dneg),
            "background": stats_summary(bg_dneg),
            "separation_gap_mean": float(gt_dneg.mean() - bg_dneg.mean()) if gt_dneg.size and bg_dneg.size else 0.0,
            "auc": float(dneg_auc),
        },
        "margin": {
            "gt": stats_summary(gt_margin),
            "background": stats_summary(bg_margin),
            "separation_gap_mean": float(gt_margin.mean() - bg_margin.mean()) if gt_margin.size and bg_margin.size else 0.0,
            "p95_gap": float(np.percentile(gt_margin, 95) - np.percentile(bg_margin, 95))
            if gt_margin.size and bg_margin.size
            else 0.0,
            "auc": float(margin_auc),
        },
    }


def init_scalar_store() -> Dict[str, List[np.ndarray]]:
    return {"mask": [], "d_pos": [], "d_neg": [], "margin": []}


def update_scalar_store(
    store: Dict[str, List[np.ndarray]],
    mask: np.ndarray,
    d_pos: np.ndarray,
    d_neg: np.ndarray,
    margin: np.ndarray,
):
    store["mask"].append(np.asarray(mask, dtype=bool).reshape(-1))
    store["d_pos"].append(np.asarray(d_pos, dtype=np.float32).reshape(-1))
    store["d_neg"].append(np.asarray(d_neg, dtype=np.float32).reshape(-1))
    store["margin"].append(np.asarray(margin, dtype=np.float32).reshape(-1))


def finalize_scalar_store(store: Dict[str, List[np.ndarray]]) -> Dict:
    mask = np.concatenate(store["mask"], axis=0) if store["mask"] else np.zeros((0,), dtype=bool)
    d_pos = np.concatenate(store["d_pos"], axis=0) if store["d_pos"] else np.zeros((0,), dtype=np.float32)
    d_neg = np.concatenate(store["d_neg"], axis=0) if store["d_neg"] else np.zeros((0,), dtype=np.float32)
    margin = np.concatenate(store["margin"], axis=0) if store["margin"] else np.zeros((0,), dtype=np.float32)
    return summarize_pos_neg(d_pos, d_neg, margin, mask)


def init_distance_store() -> Dict[str, List[np.ndarray]]:
    return {"mask": [], "distance": []}


def update_distance_store(store: Dict[str, List[np.ndarray]], mask: np.ndarray, distance: np.ndarray):
    store["mask"].append(np.asarray(mask, dtype=bool).reshape(-1))
    store["distance"].append(np.asarray(distance, dtype=np.float32).reshape(-1))


def finalize_distance_store(store: Dict[str, List[np.ndarray]]) -> Dict:
    mask = np.concatenate(store["mask"], axis=0) if store["mask"] else np.zeros((0,), dtype=bool)
    distance = np.concatenate(store["distance"], axis=0) if store["distance"] else np.zeros((0,), dtype=np.float32)
    return {
        "gt": stats_summary(distance[mask]),
        "background": stats_summary(distance[~mask]),
        "separation_gap_mean": float(distance[~mask].mean() - distance[mask].mean())
        if distance[mask].size and distance[~mask].size
        else 0.0,
        "auc_using_neg_distance": float(roc_auc(mask, -distance)),
    }


def init_event_pool(num_events: int, emb_dim: int) -> Dict[str, np.ndarray]:
    return {
        "sum": np.zeros((int(num_events), int(emb_dim)), dtype=np.float64),
        "count": np.zeros((int(num_events),), dtype=np.int64),
    }


def update_event_pool(
    pool: Dict[str, np.ndarray],
    embeddings: np.ndarray,
    span_start_sec: np.ndarray,
    span_end_sec: np.ndarray,
    gt_events: Sequence[Tuple[float, float]],
):
    if embeddings.size == 0:
        return
    emb = np.asarray(embeddings, dtype=np.float64)
    for event_idx, event in enumerate(gt_events):
        mask = overlap_mask(span_start_sec, span_end_sec, event)
        if not np.any(mask):
            continue
        pool["sum"][event_idx] += emb[mask].sum(axis=0, dtype=np.float64)
        pool["count"][event_idx] += int(mask.sum())


def finalize_event_pool(
    pool: Dict[str, np.ndarray],
    gt_events: Sequence[Tuple[float, float]],
) -> List[Dict]:
    rows = []
    for event_idx, event in enumerate(gt_events):
        count = int(pool["count"][event_idx])
        embedding = None
        if count > 0:
            embedding = pool["sum"][event_idx] / float(count)
        rows.append(
            {
                "event_index": int(event_idx),
                "gt_event": [float(event[0]), float(event[1])],
                "count": count,
                "embedding": embedding,
            }
        )
    return rows


def encode_clip_embeddings(model, arr: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        emb_dim = int(model.hparams.features.embedding_dim)
        return np.zeros((0, emb_dim), dtype=np.float32)
    arr = pad_segments_to_min_len(arr, min_len=16)
    outs = []
    with torch.no_grad():
        for start in range(0, len(arr), int(batch_size)):
            batch = torch.as_tensor(arr[start : start + int(batch_size)], dtype=torch.float32, device=device)
            emb = model.net(batch).detach().cpu().numpy().astype(np.float32)
            outs.append(emb)
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, int(model.hparams.features.embedding_dim)), dtype=np.float32)


def build_support_shot_patches(dataset, csv_path: str, seg_len: int, hop_seg: int) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
    df_eval = pd.read_csv(csv_path, header=0, index_col=False)
    key = dataset.find_positive_label(df_eval)
    q_list = df_eval[key].to_numpy()
    index_sup = np.where(q_list == "POS")[0][: dataset.train_param.n_shot]
    start_time, end_time = time_2_frame(df_eval.copy(), dataset.fps, padding=0.025)
    pcen = dataset._load_feature_mmap(csv_path.replace("csv", "wav"))
    shot_patches: List[np.ndarray] = []
    shot_intervals_sec: List[Tuple[float, float]] = []
    for index in index_sup.tolist():
        str_ind = int(start_time[index])
        end_ind = int(end_time[index])
        pos_region = pcen[str_ind:end_ind]
        cur = []
        if end_ind - str_ind > int(seg_len):
            shift = 0
            while end_ind - (str_ind + shift) > int(seg_len):
                patch = pos_region[int(shift) : int(shift) + int(seg_len)]
                patch = dataset._normalize(patch.astype(np.float32))
                cur.append(patch)
                shift += int(hop_seg)
            patch = pos_region[-int(seg_len) :]
            patch = dataset._normalize(patch.astype(np.float32))
            cur.append(patch)
        else:
            patch = pos_region
            if patch.shape[0] > 0:
                repeat_num = int(seg_len / patch.shape[0]) + 1
                patch_new = np.tile(patch, (repeat_num, 1))
                patch = patch_new[0 : int(seg_len)]
                patch = dataset._normalize(patch.astype(np.float32))
                cur.append(patch)
        if cur:
            shot_patches.append(np.stack(cur, axis=0).astype(np.float32))
            shot_intervals_sec.append((float(df_eval.iloc[index]["Starttime"]), float(df_eval.iloc[index]["Endtime"])))
    return shot_patches, shot_intervals_sec


def split_by_counts(arr: np.ndarray, counts: Sequence[int]) -> List[np.ndarray]:
    out = []
    start = 0
    for count in counts:
        end = start + int(count)
        out.append(arr[start:end])
        start = end
    return out


def sample_negative_prototypes(
    neg_embeddings: np.ndarray,
    iterations: int,
    samples_neg: int,
    seed_base: int,
) -> np.ndarray:
    neg_embeddings = np.asarray(neg_embeddings, dtype=np.float32)
    if neg_embeddings.shape[0] == 0:
        raise RuntimeError("Empty negative embeddings")
    neg_t = torch.as_tensor(neg_embeddings, dtype=torch.float32)
    protos = []
    torch.manual_seed(int(seed_base))
    for _ in range(int(iterations)):
        sample_count = min(int(samples_neg), int(neg_t.shape[0]))
        indices = torch.randperm(int(neg_t.shape[0]))[:sample_count]
        protos.append(neg_t[indices].mean(dim=0).cpu().numpy().astype(np.float32))
    return np.stack(protos, axis=0)


def extract_query_embeddings(
    model,
    seg,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    q_batch_size = int(model.hparams.eval.query_batch_size)
    clip_chunks = []
    token_chunks = []
    effective_starts = []
    with torch.no_grad():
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
            clip_emb = model.net(x_q)
            token_emb = model.net(x_q, return_sequence=True)
            if token_emb.shape[-1] != clip_emb.shape[-1] and hasattr(model.net, "proj"):
                token_emb = model.net.proj(token_emb)
            clip_chunks.append(clip_emb.detach().cpu().numpy().astype(np.float32))
            token_chunks.append(token_emb.detach().cpu().numpy().astype(np.float32))
    if not token_chunks:
        raise RuntimeError(f"No query chunks produced for {seg.audio_name}")
    clip_windows = np.concatenate(clip_chunks, axis=0)
    token_windows = np.concatenate(token_chunks, axis=0)
    starts = np.asarray(effective_starts, dtype=np.int64)
    token_start_frames, token_end_frames = build_token_frame_spans(
        starts,
        int(token_windows.shape[1]),
        int(seg.query_window_len),
        int(get_patch_stride_frames(model)),
        int(get_patch_kernel_frames(model)),
    )
    return {
        "clip_windows": clip_windows,
        "token_windows": token_windows,
        "effective_query_window_starts": starts,
        "token_start_frames": token_start_frames,
        "token_end_frames": token_end_frames,
    }


def build_frame_max_embeddings(
    token_embeddings: np.ndarray,
    token_prob: np.ndarray,
    token_start_frames: np.ndarray,
    token_end_frames: np.ndarray,
    global_start_frame: int,
    global_end_frame: int,
) -> Dict[str, np.ndarray]:
    total_frames = int(global_end_frame) - int(global_start_frame)
    if total_frames <= 0:
        return {
            "frame_embeddings": np.zeros((0, token_embeddings.shape[-1]), dtype=np.float32),
            "frame_prob": np.zeros((0,), dtype=np.float32),
            "frame_best_token_index": np.zeros((0,), dtype=np.int64),
        }
    best_prob = np.full(total_frames, -np.inf, dtype=np.float32)
    best_idx = np.full(total_frames, -1, dtype=np.int64)
    for token_idx, (start_f, end_f, prob_val) in enumerate(
        zip(token_start_frames.tolist(), token_end_frames.tolist(), np.asarray(token_prob, dtype=np.float32).tolist())
    ):
        rel_start = max(int(start_f) - int(global_start_frame), 0)
        rel_end = max(min(int(end_f) - int(global_start_frame), total_frames), rel_start + 1)
        current = best_prob[rel_start:rel_end]
        better = float(prob_val) > current
        if not np.any(better):
            continue
        best_prob_slice = current.copy()
        best_prob_slice[better] = float(prob_val)
        best_prob[rel_start:rel_end] = best_prob_slice
        idx_slice = best_idx[rel_start:rel_end].copy()
        idx_slice[better] = int(token_idx)
        best_idx[rel_start:rel_end] = idx_slice
    frame_emb = np.zeros((total_frames, token_embeddings.shape[-1]), dtype=np.float32)
    valid = best_idx >= 0
    frame_emb[valid] = token_embeddings[best_idx[valid]]
    frame_prob = np.where(valid, best_prob, 0.0).astype(np.float32)
    return {
        "frame_embeddings": frame_emb,
        "frame_prob": frame_prob,
        "frame_best_token_index": best_idx,
    }


def pool_event_embeddings(
    embeddings: np.ndarray,
    span_start_sec: np.ndarray,
    span_end_sec: np.ndarray,
    gt_events: Sequence[Tuple[float, float]],
) -> List[Dict]:
    out = []
    for event_idx, event in enumerate(gt_events):
        mask = overlap_mask(span_start_sec, span_end_sec, event)
        if np.any(mask):
            pooled = np.asarray(embeddings[mask], dtype=np.float64).mean(axis=0)
        else:
            pooled = None
        out.append(
            {
                "event_index": int(event_idx),
                "gt_event": [float(event[0]), float(event[1])],
                "count": int(mask.sum()),
                "embedding": pooled,
            }
        )
    return out


def per_shot_distance_report(
    shot_embeddings: np.ndarray,
    token_embeddings: np.ndarray,
    token_gt_mask: np.ndarray,
    window_embeddings: np.ndarray,
    window_gt_mask: np.ndarray,
) -> List[Dict]:
    rows = []
    for shot_idx in range(int(shot_embeddings.shape[0])):
        shot = shot_embeddings[shot_idx]
        token_d = sqeuclidean(np.asarray(token_embeddings, dtype=np.float32), np.asarray(shot, dtype=np.float32))
        window_d = sqeuclidean(np.asarray(window_embeddings, dtype=np.float32), np.asarray(shot, dtype=np.float32))
        rows.append(
            {
                "shot_index": int(shot_idx),
                "token_distance": {
                    "gt": stats_summary(token_d[token_gt_mask]),
                    "background": stats_summary(token_d[~token_gt_mask]),
                    "separation_gap_mean": float(token_d[~token_gt_mask].mean() - token_d[token_gt_mask].mean())
                    if token_d[token_gt_mask].size and token_d[~token_gt_mask].size
                    else 0.0,
                    "auc_using_neg_distance": float(roc_auc(token_gt_mask, -token_d)),
                },
                "window_distance": {
                    "gt": stats_summary(window_d[window_gt_mask]),
                    "background": stats_summary(window_d[~window_gt_mask]),
                    "separation_gap_mean": float(window_d[~window_gt_mask].mean() - window_d[window_gt_mask].mean())
                    if window_d[window_gt_mask].size and window_d[~window_gt_mask].size
                    else 0.0,
                    "auc_using_neg_distance": float(roc_auc(window_gt_mask, -window_d)),
                },
            }
        )
    return rows


def score_with_best_single_shot(
    query_embs: np.ndarray,
    shot_embeddings: np.ndarray,
    neg_protos: np.ndarray,
    geometry: str,
) -> Dict[str, np.ndarray]:
    query = np.asarray(query_embs, dtype=np.float32)
    shots = np.asarray(shot_embeddings, dtype=np.float32)
    negs = np.asarray(neg_protos, dtype=np.float32)
    if geometry == "raw_sqeuclidean":
        query_t, shots_t, negs_t = query, shots, negs
        shot_d = np.stack([sqeuclidean(query_t, shot) for shot in shots_t], axis=0)
        d_neg = np.stack([sqeuclidean(query_t, neg) for neg in negs_t], axis=0).mean(axis=0)
    elif geometry == "l2_sqeuclidean":
        query_t, shots_t, negs_t = l2_normalize(query), l2_normalize(shots), l2_normalize(negs)
        shot_d = np.stack([sqeuclidean(query_t, shot) for shot in shots_t], axis=0)
        d_neg = np.stack([sqeuclidean(query_t, neg) for neg in negs_t], axis=0).mean(axis=0)
    elif geometry == "cosine_distance":
        query_t, shots_t, negs_t = l2_normalize(query), l2_normalize(shots), l2_normalize(negs)
        shot_d = np.stack([1.0 - np.sum(query_t * shot, axis=-1) for shot in shots_t], axis=0)
        d_neg = np.stack([1.0 - np.sum(query_t * neg, axis=-1) for neg in negs_t], axis=0).mean(axis=0)
    else:
        raise ValueError(f"Unsupported geometry: {geometry}")
    best_shot_idx = np.argmin(shot_d, axis=0)
    d_pos = shot_d[best_shot_idx, np.arange(query.shape[0])]
    return {
        "d_pos": d_pos.astype(np.float32),
        "d_neg": d_neg.astype(np.float32),
        "margin": (d_neg - d_pos).astype(np.float32),
        "best_shot_index": best_shot_idx.astype(np.int64),
    }


def event_distance_report(
    event_pooled: List[Dict],
    impl_proto: np.ndarray,
    shot_mean_proto: np.ndarray,
    shot_embeddings: np.ndarray,
) -> List[Dict]:
    rows = []
    for row in event_pooled:
        emb = row["embedding"]
        if emb is None:
            rows.append(
                {
                    "event_index": row["event_index"],
                    "gt_event": row["gt_event"],
                    "count": row["count"],
                    "available": False,
                }
            )
            continue
        emb = np.asarray(emb, dtype=np.float32)
        shot_d = sqeuclidean(np.asarray(shot_embeddings, dtype=np.float32), emb[None, :])
        best_idx = int(np.argmin(shot_d))
        rows.append(
            {
                "event_index": row["event_index"],
                "gt_event": row["gt_event"],
                "count": row["count"],
                "available": True,
                "distance_to_impl_proto": float(sqeuclidean(emb[None, :], np.asarray(impl_proto, dtype=np.float32)[None, :])[0]),
                "distance_to_shot_mean_proto": float(sqeuclidean(emb[None, :], np.asarray(shot_mean_proto, dtype=np.float32)[None, :])[0]),
                "distance_to_each_support_shot": [float(v) for v in shot_d.tolist()],
                "best_support_shot_index": best_idx,
                "best_support_shot_distance": float(shot_d[best_idx]),
            }
        )
    return rows


def choose_negative_role(
    dpos_auc: float,
    margin_auc: float,
    dneg_gap_mean: float,
) -> Dict[str, object]:
    delta = float(margin_auc - dpos_auc)
    pos_weak = bool(dpos_auc < 0.60)
    neg_worsens = bool(delta < -0.03 or dneg_gap_mean < 0.02)
    if pos_weak and neg_worsens:
        role = "both_weak_but_pos_proto_is_primary"
    elif pos_weak:
        role = "pos_proto_cannot_pull_gt"
    elif neg_worsens:
        role = "negative_proto_further_worsens_margin"
    else:
        role = "negative_proto_not_primary"
    return {
        "d_pos_only_auc": float(dpos_auc),
        "margin_auc": float(margin_auc),
        "margin_minus_dpos_auc": float(delta),
        "d_neg_gap_mean": float(dneg_gap_mean),
        "judgement": role,
    }


def choose_alignment_judgement(
    token_margin_auc: float,
    frame_margin_auc: float,
    window_margin_auc: float,
    shotmean_margin_auc: float,
    bestshot_margin_auc: float,
) -> Dict[str, object]:
    window_gain = float(window_margin_auc - token_margin_auc)
    frame_gain = float(frame_margin_auc - token_margin_auc)
    shotmean_gain = float(shotmean_margin_auc - token_margin_auc)
    bestshot_gain = float(bestshot_margin_auc - token_margin_auc)
    if max(window_gain, frame_gain) > max(shotmean_gain, bestshot_gain) + 0.03 and max(window_gain, frame_gain) > 0.05:
        judgement = "patch_or_frame_aligned_query_is_clearer_than_token_query"
    elif bestshot_gain > max(window_gain, frame_gain) + 0.03 and bestshot_gain > 0.05:
        judgement = "mean_prototype_dilutes_support_signal"
    elif shotmean_gain > max(window_gain, frame_gain) + 0.03 and shotmean_gain > 0.05:
        judgement = "patch_weighted_proto_is_weaker_than_shot_mean_proto"
    else:
        judgement = "alignment_variants_do_not_materially_fix_separation"
    return {
        "token_margin_auc": float(token_margin_auc),
        "frame_margin_auc": float(frame_margin_auc),
        "window_margin_auc": float(window_margin_auc),
        "shotmean_token_margin_auc": float(shotmean_margin_auc),
        "bestshot_token_margin_auc": float(bestshot_margin_auc),
        "window_gain_over_token": window_gain,
        "frame_gain_over_token": frame_gain,
        "shotmean_gain_over_token": shotmean_gain,
        "bestshot_gain_over_token": bestshot_gain,
        "judgement": judgement,
    }


def choose_likely_breakage(
    support_pairwise_mean: float,
    shot_to_proto_mean: float,
    token_margin_auc: float,
    window_margin_auc: float,
    bestshot_gain: float,
    metric_gain: float,
    neg_role: str,
) -> str:
    if bestshot_gain > 0.05:
        return "prototype_construction_dilution"
    if window_margin_auc - token_margin_auc > 0.05:
        return "support_query_granularity_mismatch"
    if metric_gain > 0.05:
        return "metric_or_normalization_mismatch"
    if support_pairwise_mean > 2.5 * max(shot_to_proto_mean, 1e-8) and token_margin_auc < 0.60:
        return "support_prototype_instability"
    if neg_role == "negative_proto_further_worsens_margin":
        return "negative_proto_amplifies_already_weak_signal"
    return "query_event_representation_itself_is_not_separable"


def audit_one_file(
    model,
    dataset,
    csv_path: str,
    device: torch.device,
    seed_base: int,
) -> Dict:
    print(f"  [stage] build_segments {os.path.basename(csv_path)}", flush=True)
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
    gt_events = build_gt_events_post5(pd.read_csv(csv_path, header=0, index_col=False))

    support_shot_patches, support_shot_intervals = build_support_shot_patches(dataset, csv_path, seg.seg_len, seg.hop_seg)
    shot_patch_counts = [int(arr.shape[0]) for arr in support_shot_patches]
    if not support_shot_patches:
        raise RuntimeError(f"No support shots reconstructed for {csv_path}")
    print(f"  [stage] encode_support {seg.audio_name} shots={len(support_shot_patches)} patches={sum(shot_patch_counts)}", flush=True)
    stacked_support = np.concatenate(support_shot_patches, axis=0)
    support_patch_embeddings = encode_clip_embeddings(model, stacked_support, device)
    support_patch_embeddings_by_shot = split_by_counts(support_patch_embeddings, shot_patch_counts)
    support_shot_embeddings = np.stack(
        [emb.mean(axis=0) for emb in support_patch_embeddings_by_shot],
        axis=0,
    ).astype(np.float32)
    impl_pos_proto = support_patch_embeddings.mean(axis=0).astype(np.float32)
    shot_mean_proto = support_shot_embeddings.mean(axis=0).astype(np.float32)
    neg_patch_embeddings = encode_clip_embeddings(model, x_neg, device)
    print(f"  [stage] sample_negative {seg.audio_name} neg_patches={len(neg_patch_embeddings)}", flush=True)
    neg_proto_iters = sample_negative_prototypes(
        neg_patch_embeddings,
        iterations=int(model.hparams.eval.iterations),
        samples_neg=int(model.hparams.eval.samples_neg),
        seed_base=int(seed_base),
    )
    neg_proto_mean = neg_proto_iters.mean(axis=0).astype(np.float32)

    print(f"  [stage] encode_query {seg.audio_name} query_windows={len(seg.query_window_starts)}", flush=True)
    emb_dim = int(support_shot_embeddings.shape[-1])
    global_start_frame = int(min(seg.query_window_starts))
    global_end_frame = int(max(seg.query_window_starts) + int(seg.query_window_len))
    total_frames = int(global_end_frame - global_start_frame)
    frame_best_prob = np.full(total_frames, -np.inf, dtype=np.float32)
    frame_best_emb = np.zeros((total_frames, emb_dim), dtype=np.float32)
    q_batch_size = int(model.hparams.eval.query_batch_size)

    token_store_raw = init_scalar_store()
    window_store_raw = init_scalar_store()
    token_store_shotmean = init_scalar_store()
    token_store_bestshot = init_scalar_store()
    metric_stores = {
        "token": {geometry: init_scalar_store() for geometry in ("raw_sqeuclidean", "l2_sqeuclidean", "cosine_distance")},
        "window": {geometry: init_scalar_store() for geometry in ("raw_sqeuclidean", "l2_sqeuclidean", "cosine_distance")},
    }
    per_shot_token_store = [init_distance_store() for _ in range(int(support_shot_embeddings.shape[0]))]
    per_shot_window_store = [init_distance_store() for _ in range(int(support_shot_embeddings.shape[0]))]
    event_token_pool = init_event_pool(len(gt_events), emb_dim)
    event_window_pool = init_event_pool(len(gt_events), emb_dim)
    query_window_count = 0
    query_token_count = 0

    with torch.no_grad():
        for start in range(0, len(seg.query_window_starts), q_batch_size):
            batch_starts = seg.query_window_starts[start : start + q_batch_size]
            x_q, valid_starts = model._load_query_patch_batch(
                seg.audio_path,
                batch_starts,
                seg.seg_len,
            )
            if x_q.shape[0] == 0:
                continue
            x_q = x_q.to(device, non_blocking=True)
            clip_batch = model.net(x_q)
            token_batch = model.net(x_q, return_sequence=True)
            if token_batch.shape[-1] != clip_batch.shape[-1] and hasattr(model.net, "proj"):
                token_batch = model.net.proj(token_batch)
            clip_batch = clip_batch.detach().cpu().numpy().astype(np.float32)
            token_batch = token_batch.detach().cpu().numpy().astype(np.float32)
            valid_starts = np.asarray(valid_starts, dtype=np.int64)

            query_window_count += int(clip_batch.shape[0])
            query_token_count += int(token_batch.shape[0] * token_batch.shape[1])

            token_start_frames = build_token_frame_spans(
                valid_starts,
                int(token_batch.shape[1]),
                int(seg.query_window_len),
                patch_stride_frames,
                patch_kernel_frames,
            )[0]
            token_end_frames = build_token_frame_spans(
                valid_starts,
                int(token_batch.shape[1]),
                int(seg.query_window_len),
                patch_stride_frames,
                patch_kernel_frames,
            )[1]
            token_start_sec = token_start_frames.astype(np.float64) * frame_sec
            token_end_sec = token_end_frames.astype(np.float64) * frame_sec
            token_gt_mask = build_gt_union_mask(token_start_sec, token_end_sec, gt_events)
            token_flat = token_batch.reshape(-1, token_batch.shape[-1]).astype(np.float32)

            window_start_frames = valid_starts.astype(np.int64)
            window_end_frames = (valid_starts + int(seg.query_window_len)).astype(np.int64)
            window_start_sec = window_start_frames.astype(np.float64) * frame_sec
            window_end_sec = window_end_frames.astype(np.float64) * frame_sec
            window_gt_mask = build_gt_union_mask(window_start_sec, window_end_sec, gt_events)

            raw_tok = score_bundle(token_flat, impl_pos_proto, neg_proto_iters, geometry="raw_sqeuclidean")
            update_scalar_store(token_store_raw, token_gt_mask, raw_tok["d_pos"], raw_tok["d_neg"], raw_tok["margin"])
            update_scalar_store(metric_stores["token"]["raw_sqeuclidean"], token_gt_mask, raw_tok["d_pos"], raw_tok["d_neg"], raw_tok["margin"])

            raw_win = score_bundle(clip_batch, impl_pos_proto, neg_proto_iters, geometry="raw_sqeuclidean")
            update_scalar_store(window_store_raw, window_gt_mask, raw_win["d_pos"], raw_win["d_neg"], raw_win["margin"])
            update_scalar_store(metric_stores["window"]["raw_sqeuclidean"], window_gt_mask, raw_win["d_pos"], raw_win["d_neg"], raw_win["margin"])

            shotmean_tok = score_bundle(token_flat, shot_mean_proto, neg_proto_iters, geometry="raw_sqeuclidean")
            update_scalar_store(
                token_store_shotmean,
                token_gt_mask,
                shotmean_tok["d_pos"],
                shotmean_tok["d_neg"],
                shotmean_tok["margin"],
            )
            bestshot_tok = score_with_best_single_shot(token_flat, support_shot_embeddings, neg_proto_iters, geometry="raw_sqeuclidean")
            update_scalar_store(
                token_store_bestshot,
                token_gt_mask,
                bestshot_tok["d_pos"],
                bestshot_tok["d_neg"],
                bestshot_tok["margin"],
            )

            for geometry in ("l2_sqeuclidean", "cosine_distance"):
                tok = score_bundle(token_flat, impl_pos_proto, neg_proto_iters, geometry=geometry)
                update_scalar_store(metric_stores["token"][geometry], token_gt_mask, tok["d_pos"], tok["d_neg"], tok["margin"])
                win = score_bundle(clip_batch, impl_pos_proto, neg_proto_iters, geometry=geometry)
                update_scalar_store(metric_stores["window"][geometry], window_gt_mask, win["d_pos"], win["d_neg"], win["margin"])

            for shot_idx in range(int(support_shot_embeddings.shape[0])):
                shot = support_shot_embeddings[shot_idx].astype(np.float32)
                token_d = sqeuclidean(token_flat.astype(np.float32), shot[None, :])
                window_d = sqeuclidean(clip_batch.astype(np.float32), shot[None, :])
                update_distance_store(per_shot_token_store[shot_idx], token_gt_mask, token_d)
                update_distance_store(per_shot_window_store[shot_idx], window_gt_mask, window_d)

            update_event_pool(event_token_pool, token_flat, token_start_sec, token_end_sec, gt_events)
            update_event_pool(event_window_pool, clip_batch, window_start_sec, window_end_sec, gt_events)

            token_prob = sigmoid(raw_tok["margin"]).astype(np.float32)
            for token_idx, (start_f, end_f, prob_val) in enumerate(
                zip(token_start_frames.tolist(), token_end_frames.tolist(), token_prob.tolist())
            ):
                rel_start = max(int(start_f) - int(global_start_frame), 0)
                rel_end = max(min(int(end_f) - int(global_start_frame), total_frames), rel_start + 1)
                current = frame_best_prob[rel_start:rel_end]
                better = float(prob_val) > current
                if not np.any(better):
                    continue
                current_copy = current.copy()
                current_copy[better] = float(prob_val)
                frame_best_prob[rel_start:rel_end] = current_copy
                frame_best_emb[rel_start:rel_end][better] = token_flat[token_idx]

    token_summary_raw = finalize_scalar_store(token_store_raw)
    window_summary_raw = finalize_scalar_store(window_store_raw)
    shotmean_token_summary_raw = finalize_scalar_store(token_store_shotmean)
    bestshot_token_summary_raw = finalize_scalar_store(token_store_bestshot)
    metric_results = {
        "token": {geometry: finalize_scalar_store(store) for geometry, store in metric_stores["token"].items()},
        "window": {geometry: finalize_scalar_store(store) for geometry, store in metric_stores["window"].items()},
    }
    frame_time_axis = (global_start_frame + np.arange(total_frames, dtype=np.float32)) * frame_sec
    frame_end_sec = frame_time_axis + frame_sec
    frame_gt_mask = build_gt_union_mask(frame_time_axis, frame_end_sec, gt_events)
    frame_valid = frame_best_prob > -np.inf
    frame_embeddings = frame_best_emb
    frame_prob = np.where(frame_valid, frame_best_prob, 0.0).astype(np.float32)
    frame_raw = score_bundle(frame_embeddings, impl_pos_proto, neg_proto_iters, geometry="raw_sqeuclidean")
    frame_summary_raw = summarize_pos_neg(frame_raw["d_pos"], frame_raw["d_neg"], frame_raw["margin"], frame_gt_mask)
    per_shot = []
    for shot_idx in range(int(support_shot_embeddings.shape[0])):
        per_shot.append(
            {
                "shot_index": int(shot_idx),
                "token_distance": finalize_distance_store(per_shot_token_store[shot_idx]),
                "window_distance": finalize_distance_store(per_shot_window_store[shot_idx]),
            }
        )
    event_token_mean = finalize_event_pool(event_token_pool, gt_events)
    event_window_mean = finalize_event_pool(event_window_pool, gt_events)

    support_pairwise = []
    for i in range(int(support_shot_embeddings.shape[0])):
        for j in range(i + 1, int(support_shot_embeddings.shape[0])):
            d = float(
                sqeuclidean(
                    support_shot_embeddings[i : i + 1].astype(np.float32),
                    support_shot_embeddings[j : j + 1].astype(np.float32),
                )[0]
            )
            support_pairwise.append(d)
    shot_to_impl_proto = sqeuclidean(
        support_shot_embeddings.astype(np.float32),
        impl_pos_proto[None, :].astype(np.float32),
    )
    patch_to_impl_proto = sqeuclidean(
        support_patch_embeddings.astype(np.float32),
        impl_pos_proto[None, :].astype(np.float32),
    )
    support_patch_to_proto_by_shot = split_by_counts(patch_to_impl_proto, shot_patch_counts)
    impl_vs_shot_mean_proto = float(
        sqeuclidean(impl_pos_proto[None, :].astype(np.float32), shot_mean_proto[None, :].astype(np.float32))[0]
    )
    neg_proto_to_impl = sqeuclidean(
        neg_proto_iters.astype(np.float32),
        impl_pos_proto[None, :].astype(np.float32),
    )

    neg_role = choose_negative_role(
        dpos_auc=token_summary_raw["d_pos"]["auc_using_neg_distance"],
        margin_auc=token_summary_raw["margin"]["auc"],
        dneg_gap_mean=token_summary_raw["d_neg"]["separation_gap_mean"],
    )
    alignment = choose_alignment_judgement(
        token_margin_auc=token_summary_raw["margin"]["auc"],
        frame_margin_auc=frame_summary_raw["margin"]["auc"],
        window_margin_auc=window_summary_raw["margin"]["auc"],
        shotmean_margin_auc=shotmean_token_summary_raw["margin"]["auc"],
        bestshot_margin_auc=bestshot_token_summary_raw["margin"]["auc"],
    )
    token_metric_aucs = {
        key: float(val["margin"]["auc"])
        for key, val in metric_results["token"].items()
    }
    best_metric_gain = max(
        token_metric_aucs["l2_sqeuclidean"] - token_metric_aucs["raw_sqeuclidean"],
        token_metric_aucs["cosine_distance"] - token_metric_aucs["raw_sqeuclidean"],
    )
    likely_breakage = choose_likely_breakage(
        support_pairwise_mean=float(np.mean(support_pairwise)) if support_pairwise else 0.0,
        shot_to_proto_mean=float(np.mean(shot_to_impl_proto)) if shot_to_impl_proto.size else 0.0,
        token_margin_auc=token_summary_raw["margin"]["auc"],
        window_margin_auc=window_summary_raw["margin"]["auc"],
        bestshot_gain=alignment["bestshot_gain_over_token"],
        metric_gain=float(best_metric_gain),
        neg_role=neg_role["judgement"],
    )
    print(f"  [stage] summarize {seg.audio_name} tokens={query_token_count} windows={query_window_count} frames={len(frame_embeddings)}", flush=True)

    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "csv_path": csv_path,
        "gt_event_count": int(len(gt_events)),
        "support_patch_count": int(support_patch_embeddings.shape[0]),
        "negative_patch_count": int(neg_patch_embeddings.shape[0]),
        "query_window_count": int(query_window_count),
        "query_token_count": int(query_token_count),
        "frame_count": int(frame_embeddings.shape[0]),
        "support_geometry": {
            "support_shot_intervals_sec": [[float(a), float(b)] for a, b in support_shot_intervals],
            "shot_patch_counts": [int(v) for v in shot_patch_counts],
            "implementation_positive_prototype": {
                "definition": "mean_of_all_support_patches_current_eval_logic",
                "norm": float(np.linalg.norm(impl_pos_proto)),
            },
            "shot_mean_positive_prototype": {
                "definition": "mean_of_shot_level_embeddings_offline_diagnostic",
                "norm": float(np.linalg.norm(shot_mean_proto)),
            },
            "negative_prototype": {
                "definition": "mean_of_sampled_negative_prototypes_across_iterations",
                "iteration_count": int(neg_proto_iters.shape[0]),
                "mean_norm": float(np.linalg.norm(neg_proto_mean)),
                "distance_to_positive_proto_per_iteration": [float(v) for v in neg_proto_to_impl.tolist()],
                "distance_to_positive_proto_summary": stats_summary(neg_proto_to_impl),
            },
            "support_shot_norms": stats_summary(np.linalg.norm(support_shot_embeddings.astype(np.float64), axis=-1)),
            "support_shot_pairwise_distance": stats_summary(np.asarray(support_pairwise, dtype=np.float64)),
            "support_shot_to_impl_proto_distance": stats_summary(shot_to_impl_proto),
            "support_patch_to_impl_proto_distance": stats_summary(patch_to_impl_proto),
            "support_patch_to_impl_proto_distance_by_shot": [
                {"shot_index": int(i), "distance": stats_summary(np.asarray(vals, dtype=np.float64))}
                for i, vals in enumerate(support_patch_to_proto_by_shot)
            ],
            "impl_proto_vs_shot_mean_proto_distance": float(impl_vs_shot_mean_proto),
        },
        "current_geometry_raw": {
            "token": token_summary_raw,
            "frame_max_pick": {
                "selection_definition": "global_grid_max_consistent_score_pick_using_avg_token_prob",
                "prob_gt": stats_summary(frame_prob[frame_gt_mask]),
                "prob_background": stats_summary(frame_prob[~frame_gt_mask]),
                "distance_summary": frame_summary_raw,
            },
            "window_clip": window_summary_raw,
        },
        "support_query_alignment": {
            "current_token_vs_impl_proto": token_summary_raw,
            "frame_max_pick_vs_impl_proto": frame_summary_raw,
            "window_clip_vs_impl_proto": window_summary_raw,
            "shotmean_token_vs_shotmean_proto": shotmean_token_summary_raw,
            "best_single_shot_token": bestshot_token_summary_raw,
            "judgement": alignment,
        },
        "metric_normalization_diagnostics": metric_results,
        "negative_prototype_role": neg_role,
        "per_shot_query_distance": per_shot,
        "per_event_token_mean_to_support": event_distance_report(
            event_token_mean,
            impl_pos_proto,
            shot_mean_proto,
            support_shot_embeddings,
        ),
        "per_event_window_mean_to_support": event_distance_report(
            event_window_mean,
            impl_pos_proto,
            shot_mean_proto,
            support_shot_embeddings,
        ),
        "heuristic_likely_breakage": likely_breakage,
        "debug_counts": {
            "token_gt_count": int(token_summary_raw["margin"]["gt"]["count"]),
            "token_bg_count": int(token_summary_raw["margin"]["background"]["count"]),
            "window_gt_count": int(window_summary_raw["margin"]["gt"]["count"]),
            "window_bg_count": int(window_summary_raw["margin"]["background"]["count"]),
            "frame_gt_count": int(frame_summary_raw["margin"]["gt"]["count"]),
            "frame_bg_count": int(frame_summary_raw["margin"]["background"]["count"]),
        },
    }


def summarize_groups(file_reports: Dict[str, Dict]) -> Dict[str, Dict]:
    summary = {}
    for group_name, files in GEOMETRY_GROUPS.items():
        rows = [file_reports[name] for name in files if name in file_reports]
        if not rows:
            continue
        summary[group_name] = {
            "count": int(len(rows)),
            "token_margin_auc_raw_mean": float(np.mean([r["current_geometry_raw"]["token"]["margin"]["auc"] for r in rows])),
            "window_margin_auc_raw_mean": float(np.mean([r["current_geometry_raw"]["window_clip"]["margin"]["auc"] for r in rows])),
            "bestshot_gain_mean": float(np.mean([r["support_query_alignment"]["judgement"]["bestshot_gain_over_token"] for r in rows])),
            "window_gain_mean": float(np.mean([r["support_query_alignment"]["judgement"]["window_gain_over_token"] for r in rows])),
            "l2_gain_mean": float(
                np.mean(
                    [
                        r["metric_normalization_diagnostics"]["token"]["l2_sqeuclidean"]["margin"]["auc"]
                        - r["metric_normalization_diagnostics"]["token"]["raw_sqeuclidean"]["margin"]["auc"]
                        for r in rows
                    ]
                )
            ),
            "cosine_gain_mean": float(
                np.mean(
                    [
                        r["metric_normalization_diagnostics"]["token"]["cosine_distance"]["margin"]["auc"]
                        - r["metric_normalization_diagnostics"]["token"]["raw_sqeuclidean"]["margin"]["auc"]
                        for r in rows
                    ]
                )
            ),
            "likely_breakage_counts": dict(
                pd.Series([r["heuristic_likely_breakage"] for r in rows]).value_counts().sort_index()
            ),
        }
    return summary


def build_summary_rows(file_reports: Dict[str, Dict]) -> List[Dict]:
    rows = []
    group_lookup = {}
    for group_name, files in GEOMETRY_GROUPS.items():
        for name in files:
            group_lookup[name] = group_name
    for audio_name, report in file_reports.items():
        raw_token_auc = report["current_geometry_raw"]["token"]["margin"]["auc"]
        raw_window_auc = report["current_geometry_raw"]["window_clip"]["margin"]["auc"]
        l2_auc = report["metric_normalization_diagnostics"]["token"]["l2_sqeuclidean"]["margin"]["auc"]
        cos_auc = report["metric_normalization_diagnostics"]["token"]["cosine_distance"]["margin"]["auc"]
        rows.append(
            {
                "audio_name": audio_name,
                "group": group_lookup.get(audio_name, "other"),
                "subset": report["subset"],
                "gt_event_count": report["gt_event_count"],
                "support_patch_count": report["support_patch_count"],
                "negative_patch_count": report["negative_patch_count"],
                "query_window_count": report["query_window_count"],
                "query_token_count": report["query_token_count"],
                "support_pairwise_mean_raw": report["support_geometry"]["support_shot_pairwise_distance"]["mean"],
                "shot_to_impl_proto_mean_raw": report["support_geometry"]["support_shot_to_impl_proto_distance"]["mean"],
                "impl_vs_shot_mean_proto_raw": report["support_geometry"]["impl_proto_vs_shot_mean_proto_distance"],
                "token_margin_auc_raw": raw_token_auc,
                "frame_margin_auc_raw": report["current_geometry_raw"]["frame_max_pick"]["distance_summary"]["margin"]["auc"],
                "window_margin_auc_raw": raw_window_auc,
                "shotmean_margin_auc_raw": report["support_query_alignment"]["shotmean_token_vs_shotmean_proto"]["margin"]["auc"],
                "bestshot_margin_auc_raw": report["support_query_alignment"]["best_single_shot_token"]["margin"]["auc"],
                "l2_token_margin_auc": l2_auc,
                "cosine_token_margin_auc": cos_auc,
                "best_metric_gain": max(l2_auc - raw_token_auc, cos_auc - raw_token_auc),
                "negative_role": report["negative_prototype_role"]["judgement"],
                "likely_breakage": report["heuristic_likely_breakage"],
            }
        )
    rows.sort(key=lambda row: (row["group"], row["audio_name"]))
    return rows


def write_summary_csv(path: str, rows: Sequence[Dict]):
    import csv

    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = list(rows)
    if not rows:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["audio_name"])
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--ckpt-path", default=None)
    parser.add_argument("--out", default="upstream_geometry_audit/upstream_geometry_audit.json")
    parser.add_argument("--summary-csv", default="upstream_geometry_audit/upstream_geometry_summary.csv")
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--files", nargs="*", default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = load_config(args.config)
    if args.ckpt_path:
        cfg.ckpt_path = os.path.abspath(args.ckpt_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(cfg)
    model = build_model(cfg, device)
    set_frozen_baseline(cfg, dataset, model, query_batch_size_override=args.query_batch_size)

    lookup = build_index_lookup(dataset)
    target_files = list(args.files) if args.files else (DEAD_QUARTET + POSITIVE_CONTROLS + REGRESSION_CONTROLS)
    missing = [name for name in target_files if name not in lookup]
    if missing:
        raise RuntimeError(f"Missing files in dataset index: {missing}")

    file_reports = {}
    for audio_name in target_files:
        print(f"[upstream-audit] {audio_name}", flush=True)
        idx = lookup[audio_name]
        file_reports[audio_name] = audit_one_file(
            model=model,
            dataset=dataset,
            csv_path=dataset.all_csv_files[idx],
            device=device,
            seed_base=1234 + idx,
        )

    result = {
        "frozen_baseline_used": {
            "query_selection_mode": "all_windows_streaming",
            "timeline_mode": "global_grid",
            "overlap_aggregation": "max",
            "query_batch_size": int(model.hparams.eval.query_batch_size),
            "iterations": int(model.hparams.eval.iterations),
            "samples_neg": int(model.hparams.eval.samples_neg),
            "low_threshold": float(model.hparams.eval.low_threshold),
            "high_threshold": float(model.hparams.eval.high_threshold),
            "median_filter_size": int(model.hparams.eval.median_filter_size),
            "min_event_duration": float(model.hparams.eval.min_event_duration),
            "l2_normalize_features_formal_config": bool(getattr(model.hparams.eval, "l2_normalize_features", False)),
            "diagnostic_only": True,
        },
        "target_groups": GEOMETRY_GROUPS,
        "files": file_reports,
        "group_summary": summarize_groups(file_reports),
    }
    with open(args.out, "w") as f:
        json.dump(to_builtin(result), f, indent=2)
    summary_rows = build_summary_rows(file_reports)
    write_summary_csv(args.summary_csv, summary_rows)
    print(f"Saved upstream geometry audit to {args.out}", flush=True)
    print(f"Saved upstream geometry summary to {args.summary_csv}", flush=True)


if __name__ == "__main__":
    main()
