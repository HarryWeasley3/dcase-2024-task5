import argparse
import json
import os
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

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
from src.utils.loss import _select_background_weights, _select_tail_entries, _tail_pool_distance


TARGET_GROUPS = {
    "dead_quartet": DEAD_QUARTET,
    "positive_controls": POSITIVE_CONTROLS,
    "regression_controls": REGRESSION_CONTROLS,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument(
        "--ckpt-path",
        default="logs/experiments/runs/baseline/2026-03-18_00-44-45/checkpoints/epoch_020_val_acc_0.98.ckpt",
    )
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--sequence-margin", type=float, default=0.2)
    parser.add_argument("--bg-strategy", default="hard_topk_proto_gtlike")
    parser.add_argument("--hard-bg-topk-ratio", type=float, default=0.25)
    parser.add_argument("--hard-bg-min-weight", type=float, default=0.5)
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


def rank_percentiles(values: np.ndarray, higher_better: bool) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float64)
    used = arr if higher_better else -arr
    ranks = rankdata(used, method="average")
    return ranks / float(arr.size)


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
    if not shot_patch_counts:
        raise RuntimeError(f"No support embeddings for {csv_path}")
    pos_proto = support_patch_embeddings.mean(axis=0).astype(np.float32)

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
    token_start_sec = np.asarray(query["token_start_frames"], dtype=np.float64) * (
        float(dataset.features.hop_mel) / float(dataset.features.sr)
    )
    token_end_sec = np.asarray(query["token_end_frames"], dtype=np.float64) * (
        float(dataset.features.hop_mel) / float(dataset.features.sr)
    )
    gt_mask = build_gt_union_mask(token_start_sec, token_end_sec, gt_events)
    bg_mask = ~gt_mask

    token_t = torch.from_numpy(token_flat).to(device=device, dtype=torch.float32)
    proto_t = torch.from_numpy(pos_proto).to(device=device, dtype=torch.float32)
    weights_pos_t = torch.from_numpy(gt_mask.astype(np.float32)).to(device=device)
    weights_bg_t = 1.0 - weights_pos_t
    dists_t = torch.sum((token_t - proto_t.unsqueeze(0)) ** 2, dim=-1)
    dists = dists_t.detach().cpu().numpy()
    dpos_rank_pct = rank_percentiles(-dists, higher_better=True)

    selected_bg_weights, selected_bg_scores, select_stats = _select_background_weights(
        token_t,
        weights_pos_t,
        weights_bg_t,
        dists_t,
        strategy=str(args.bg_strategy),
        hard_topk_ratio=float(args.hard_bg_topk_ratio),
        hard_bg_min_weight=float(args.hard_bg_min_weight),
    )
    gt_tail_idx, gt_tail_weights, gt_tail_stats = _select_tail_entries(
        dists_t,
        weights_pos_t,
        largest=True,
        topk_ratio=float(args.tail_topk_ratio),
        min_hard_weight=0.5,
    )
    bg_tail_idx, bg_tail_weights, bg_tail_stats = _select_tail_entries(
        dists_t,
        selected_bg_weights,
        largest=False,
        topk_ratio=float(args.tail_topk_ratio),
        min_hard_weight=float(args.hard_bg_min_weight),
    )

    pos_tail_obj, _ = _tail_pool_distance(
        dists_t,
        weights_pos_t,
        largest=True,
        topk_ratio=float(args.tail_topk_ratio),
        min_hard_weight=0.5,
    )
    bg_tail_obj, _ = _tail_pool_distance(
        dists_t,
        selected_bg_weights,
        largest=False,
        topk_ratio=float(args.tail_topk_ratio),
        min_hard_weight=float(args.hard_bg_min_weight),
    )

    gt_tail_d = dists_t[gt_tail_idx]
    bg_tail_d = dists_t[bg_tail_idx]
    gt_pair_weights = gt_tail_weights / gt_tail_weights.sum().clamp_min(1e-6)
    bg_pair_weights = bg_tail_weights / bg_tail_weights.sum().clamp_min(1e-6)
    pair_weights = gt_pair_weights.unsqueeze(1) * bg_pair_weights.unsqueeze(0)
    pair_margin = bg_tail_d.unsqueeze(0) - gt_tail_d.unsqueeze(1)
    pair_hinge = F.relu(float(args.sequence_margin) - pair_margin)
    pair_margin_np = pair_margin.detach().cpu().numpy().reshape(-1)
    pair_hinge_np = pair_hinge.detach().cpu().numpy().reshape(-1)
    pair_violation = (pair_margin < float(args.sequence_margin)).float()
    pair_violation_weighted = float(torch.sum(pair_weights * pair_violation).detach().cpu().item())
    pair_hinge_weighted = float(torch.sum(pair_weights * pair_hinge).detach().cpu().item())

    gt_tail_idx_np = gt_tail_idx.detach().cpu().numpy()
    bg_tail_idx_np = bg_tail_idx.detach().cpu().numpy()
    neg_proto_t = torch.from_numpy(neg_proto).to(device=device, dtype=torch.float32)
    gt_tail_dneg = torch.sum((token_t[gt_tail_idx] - neg_proto_t.unsqueeze(0)) ** 2, dim=-1).detach().cpu().numpy()
    bg_tail_dneg = torch.sum((token_t[bg_tail_idx] - neg_proto_t.unsqueeze(0)) ** 2, dim=-1).detach().cpu().numpy()

    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "gt_token_count": int(gt_mask.sum()),
        "bg_token_count": int(bg_mask.sum()),
        "selected_bg_count": int((selected_bg_weights.detach().cpu().numpy() > 1e-6).sum()),
        "current_tail_objective": {
            "pos_tail_topk": float(pos_tail_obj.detach().cpu().item()),
            "bg_tail_topk": float(bg_tail_obj.detach().cpu().item()),
            "gap": float((bg_tail_obj - pos_tail_obj).detach().cpu().item()),
            "gt_tail_count": float(gt_tail_stats["tail_count"]),
            "bg_tail_count": float(bg_tail_stats["tail_count"]),
        },
        "pairwise_tail_objective": {
            "pair_count": int(pair_margin_np.size),
            "pair_margin": stats(pair_margin_np),
            "pair_hinge": stats(pair_hinge_np),
            "weighted_violation_fraction": float(pair_violation_weighted),
            "weighted_hinge_mean": float(pair_hinge_weighted),
            "margin_threshold": float(args.sequence_margin),
        },
        "tail_token_structure": {
            "gt_tail_d_pos": stats(gt_tail_d.detach().cpu().numpy()),
            "bg_tail_d_pos": stats(bg_tail_d.detach().cpu().numpy()),
            "gt_tail_d_neg": stats(gt_tail_dneg),
            "bg_tail_d_neg": stats(bg_tail_dneg),
            "gt_tail_dpos_rank_pct": stats(dpos_rank_pct[gt_tail_idx_np]),
            "bg_tail_dpos_rank_pct": stats(dpos_rank_pct[bg_tail_idx_np]),
        },
        "selected_bg_structure": {
            "candidate_count": float(select_stats["candidate_count"]),
            "selected_count": float(select_stats["selected_count"]),
            "selected_mass": float(select_stats["selected_mass"]),
        },
        "prototype_norms": {
            "positive": float(np.linalg.norm(pos_proto)),
            "negative": float(np.linalg.norm(neg_proto)),
        },
    }


def group_summary(file_reports, names):
    out = {"count": len(names)}
    keys = [
        ("current_tail_gap_mean", ("current_tail_objective", "gap")),
        ("pairwise_violation_fraction_mean", ("pairwise_tail_objective", "weighted_violation_fraction")),
        ("pairwise_hinge_mean", ("pairwise_tail_objective", "weighted_hinge_mean")),
        ("pairwise_margin_mean", ("pairwise_tail_objective", "pair_margin", "mean")),
        ("pairwise_margin_p95", ("pairwise_tail_objective", "pair_margin", "p95")),
        ("gt_tail_dpos_mean", ("tail_token_structure", "gt_tail_d_pos", "mean")),
        ("bg_tail_dpos_mean", ("tail_token_structure", "bg_tail_d_pos", "mean")),
        ("gt_tail_rank_p50", ("tail_token_structure", "gt_tail_dpos_rank_pct", "p50")),
        ("bg_tail_rank_p50", ("tail_token_structure", "bg_tail_dpos_rank_pct", "p50")),
        ("pair_count_mean", ("pairwise_tail_objective", "pair_count")),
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
                seed_base=3000 + int(idx),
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
