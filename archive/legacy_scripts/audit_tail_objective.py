import argparse
import json
import math
import os
from typing import Dict

import numpy as np
import pandas as pd
import torch

from audit_upstream_geometry import (
    DEAD_QUARTET,
    POSITIVE_CONTROLS,
    REGRESSION_CONTROLS,
    build_gt_union_mask,
    build_index_lookup,
    build_support_shot_patches,
    encode_clip_embeddings,
    extract_query_embeddings,
    sample_negative_prototypes,
    set_frozen_baseline,
)
from debug_evidence_eval import (
    build_dataset,
    build_gt_events_post5,
    build_model,
    build_segments_debug,
    load_config,
    pad_segments_to_min_len,
)
from src.utils.loss import _aggregate_background_distance, _select_background_weights, _tail_pool_distance


TARGET_GROUPS = {
    "dead_quartet": DEAD_QUARTET,
    "positive_controls": POSITIVE_CONTROLS,
    "regression_controls": REGRESSION_CONTROLS,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--ckpt-path", default="logs/experiments/runs/baseline/2026-03-18_00-44-45/checkpoints/epoch_020_val_acc_0.98.ckpt")
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--sequence-margin", type=float, default=0.2)
    parser.add_argument("--bg-strategy", default="hard_topk_proto_gtlike")
    parser.add_argument("--hard-bg-topk-ratio", type=float, default=0.25)
    parser.add_argument("--hard-bg-min-weight", type=float, default=0.5)
    parser.add_argument("--bg-aggregation", default="selector_softmax")
    parser.add_argument("--bg-softmax-temperature", type=float, default=1.0)
    parser.add_argument("--tail-topk-ratio", type=float, default=0.5)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def stats(arr):
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def topk_mean(arr, ratio, largest):
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0, 0
    k = int(math.ceil(arr.size * float(ratio)))
    k = max(1, min(int(arr.size), int(k)))
    part = np.partition(arr, -k)[-k:] if largest else np.partition(arr, k - 1)[:k]
    return float(part.mean()), int(k)


def cosine_sim_to_gt(query_embs: np.ndarray, gt_idx: np.ndarray, sel_idx: np.ndarray) -> Dict[str, float]:
    if gt_idx.size == 0 or sel_idx.size == 0:
        return {"mean": 0.0, "p95": 0.0, "max": 0.0}
    gt = query_embs[gt_idx].astype(np.float64)
    sel = query_embs[sel_idx].astype(np.float64)
    gt = gt / np.clip(np.linalg.norm(gt, axis=1, keepdims=True), 1e-12, None)
    sel = sel / np.clip(np.linalg.norm(sel, axis=1, keepdims=True), 1e-12, None)
    sims = sel @ gt.T
    best = sims.max(axis=1)
    return {"mean": float(best.mean()), "p95": float(np.percentile(best, 95)), "max": float(best.max())}


def collect_file_audit(model, dataset, csv_path, device, seed_base, args):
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
    gt_events = build_gt_events_post5(pd.read_csv(csv_path, header=0, index_col=False))
    if x_pos.shape[0] == 0 or x_neg.shape[0] == 0 or len(gt_events) == 0:
        raise RuntimeError(f"Invalid support/negative/gt set for {csv_path}")

    support_shot_patches, _ = build_support_shot_patches(dataset, csv_path, seg.seg_len, seg.hop_seg)
    shot_patch_counts = [int(arr.shape[0]) for arr in support_shot_patches]
    stacked_support = np.concatenate(support_shot_patches, axis=0)
    support_patch_embeddings = encode_clip_embeddings(model, stacked_support, device)
    if shot_patch_counts:
        pos_proto = support_patch_embeddings.mean(axis=0).astype(np.float32)
    else:
        raise RuntimeError(f"No support embeddings for {csv_path}")

    neg_patch_embeddings = encode_clip_embeddings(model, x_neg, device)
    neg_proto_iters = sample_negative_prototypes(
        neg_patch_embeddings,
        iterations=int(model.hparams.eval.iterations),
        samples_neg=int(model.hparams.eval.samples_neg),
        seed_base=int(seed_base),
    )
    neg_proto = neg_proto_iters.mean(axis=0).astype(np.float32)

    query = extract_query_embeddings(model, seg, device)
    token_windows = np.asarray(query["token_windows"], dtype=np.float32)
    token_flat = token_windows.reshape(-1, token_windows.shape[-1]).astype(np.float32)
    token_start_sec = np.asarray(query["token_start_frames"], dtype=np.float64) * (float(dataset.features.hop_mel) / float(dataset.features.sr))
    token_end_sec = np.asarray(query["token_end_frames"], dtype=np.float64) * (float(dataset.features.hop_mel) / float(dataset.features.sr))
    gt_mask = build_gt_union_mask(token_start_sec, token_end_sec, gt_events)
    bg_mask = ~gt_mask

    token_t = torch.from_numpy(token_flat).to(device=device, dtype=torch.float32)
    proto_t = torch.from_numpy(pos_proto).to(device=device, dtype=torch.float32)
    weights_pos_t = torch.from_numpy(gt_mask.astype(np.float32)).to(device=device)
    weights_bg_t = 1.0 - weights_pos_t
    dists_t = torch.sum((token_t - proto_t.unsqueeze(0)) ** 2, dim=-1)
    dists = dists_t.detach().cpu().numpy()

    pos_mean = float((dists_t * weights_pos_t).sum().detach().cpu().item() / max(weights_pos_t.sum().detach().cpu().item(), 1e-6))
    selected_bg_weights, selected_bg_scores, select_stats = _select_background_weights(
        token_t,
        weights_pos_t,
        weights_bg_t,
        dists_t,
        strategy=str(args.bg_strategy),
        hard_topk_ratio=float(args.hard_bg_topk_ratio),
        hard_bg_min_weight=float(args.hard_bg_min_weight),
    )
    bg_value, bg_stats = _aggregate_background_distance(
        selected_bg_weights,
        selected_bg_scores,
        dists_t,
        aggregation=str(args.bg_aggregation),
        softmax_temperature=float(args.bg_softmax_temperature),
    )
    pos_tail, pos_tail_stats = _tail_pool_distance(
        dists_t,
        weights_pos_t,
        largest=True,
        topk_ratio=float(args.tail_topk_ratio),
        min_hard_weight=0.5,
    )
    bg_tail, bg_tail_stats = _tail_pool_distance(
        dists_t,
        selected_bg_weights,
        largest=False,
        topk_ratio=float(args.tail_topk_ratio),
        min_hard_weight=float(args.hard_bg_min_weight),
    )

    gt_idx = np.flatnonzero(gt_mask)
    bg_idx = np.flatnonzero(bg_mask)
    sel_bg_idx = np.flatnonzero(selected_bg_weights.detach().cpu().numpy() > 1e-6)
    gt_topk_mean, gt_topk_k = topk_mean(dists[gt_idx], ratio=float(args.tail_topk_ratio), largest=True)
    bg_tail_mean, bg_tail_k = topk_mean(dists[sel_bg_idx], ratio=float(args.tail_topk_ratio), largest=False)

    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "gt_token_count": int(gt_idx.size),
        "bg_token_count": int(bg_idx.size),
        "selected_bg_count": int(sel_bg_idx.size),
        "current_objective": {
            "pos_mean_all": pos_mean,
            "bg_selected_objective": float(bg_value.detach().cpu().item()),
            "gap": float(float(bg_value.detach().cpu().item()) - pos_mean),
            "bg_effective_count": float(bg_stats["effective_count"]),
            "bg_top1_weight": float(bg_stats["top1_weight"]),
        },
        "tail_objective": {
            "pos_tail_topk": float(pos_tail.detach().cpu().item()),
            "bg_tail_topk": float(bg_tail.detach().cpu().item()),
            "gap": float(float(bg_tail.detach().cpu().item()) - float(pos_tail.detach().cpu().item())),
            "pos_tail_count": float(pos_tail_stats["tail_count"]),
            "bg_tail_count": float(bg_tail_stats["tail_count"]),
            "pos_tail_top1_weight": float(pos_tail_stats["tail_top1_weight"]),
            "bg_tail_top1_weight": float(bg_tail_stats["tail_top1_weight"]),
        },
        "tail_alignment": {
            "gt_tail_minus_mean": float(gt_topk_mean - pos_mean),
            "bg_mean_minus_tail": float(float(bg_value.detach().cpu().item()) - bg_tail_mean),
            "gt_topk_mean_direct": float(gt_topk_mean),
            "bg_tail_mean_direct": float(bg_tail_mean),
            "gt_topk_k": int(gt_topk_k),
            "bg_tail_k": int(bg_tail_k),
        },
        "selected_bg_structure": {
            "selection_candidate_count": float(select_stats["candidate_count"]),
            "selection_count": float(select_stats["selected_count"]),
            "selection_mass": float(select_stats["selected_mass"]),
            "selected_bg_d_pos": stats(dists[sel_bg_idx]),
            "selected_bg_gt_similarity_proj": cosine_sim_to_gt(token_flat, gt_idx, sel_bg_idx),
        },
        "full_token_structure": {
            "gt_d_pos": stats(dists[gt_idx]),
            "bg_d_pos": stats(dists[bg_idx]),
        },
        "prototype_norms": {
            "positive": float(np.linalg.norm(pos_proto)),
            "negative": float(np.linalg.norm(neg_proto)),
        },
    }


def group_summary(file_reports, names):
    out = {"count": len(names)}
    keys = [
        ("current_gap_mean", ("current_objective", "gap")),
        ("tail_gap_mean", ("tail_objective", "gap")),
        ("gt_tail_minus_mean", ("tail_alignment", "gt_tail_minus_mean")),
        ("bg_mean_minus_tail", ("tail_alignment", "bg_mean_minus_tail")),
        ("current_bg_effective_count", ("current_objective", "bg_effective_count")),
        ("current_bg_top1_weight", ("current_objective", "bg_top1_weight")),
        ("tail_bg_top1_weight", ("tail_objective", "bg_tail_top1_weight")),
        ("selected_bg_gt_similarity_mean", ("selected_bg_structure", "selected_bg_gt_similarity_proj", "mean")),
        ("selected_bg_dpos_mean", ("selected_bg_structure", "selected_bg_d_pos", "mean")),
    ]
    for label, path in keys:
        vals = []
        for name in names:
            cur = file_reports[name]
            for key in path:
                cur = cur[key]
            vals.append(float(cur))
        out[label] = float(np.mean(vals)) if vals else 0.0
    return out


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    cfg.ckpt_path = os.path.abspath(args.ckpt_path)
    dataset = build_dataset(cfg)
    model = build_model(cfg, device)
    set_frozen_baseline(cfg, dataset, model, query_batch_size_override=int(args.query_batch_size))
    lookup = build_index_lookup(dataset)

    files = {}
    for group_names in TARGET_GROUPS.values():
        for name in group_names:
            idx = lookup[name]
            files[name] = collect_file_audit(
                model,
                dataset,
                dataset.all_csv_files[idx],
                device,
                seed_base=2000 + int(idx),
                args=args,
            )

    group_summaries = {group: group_summary(files, names) for group, names in TARGET_GROUPS.items()}
    out = {
        "config": os.path.abspath(args.config),
        "ckpt_path": os.path.abspath(args.ckpt_path),
        "query_batch_size": int(args.query_batch_size),
        "sequence_margin": float(args.sequence_margin),
        "bg_strategy": str(args.bg_strategy),
        "hard_bg_topk_ratio": float(args.hard_bg_topk_ratio),
        "hard_bg_min_weight": float(args.hard_bg_min_weight),
        "bg_aggregation": str(args.bg_aggregation),
        "bg_softmax_temperature": float(args.bg_softmax_temperature),
        "tail_topk_ratio": float(args.tail_topk_ratio),
        "target_groups": TARGET_GROUPS,
        "files": files,
        "group_summary": group_summaries,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(group_summaries, indent=2))


if __name__ == "__main__":
    main()
