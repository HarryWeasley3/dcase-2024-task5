import argparse
import json
import math
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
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
    l2_normalize,
    sample_negative_prototypes,
    score_bundle,
    set_frozen_baseline,
    split_by_counts,
    stats_summary,
)
from debug_evidence_eval import (
    build_dataset,
    build_gt_events_post5,
    build_model,
    build_segments_debug,
    load_config,
    pad_segments_to_min_len,
)


TARGET_GROUPS = {
    "dead_quartet": DEAD_QUARTET,
    "positive_controls": POSITIVE_CONTROLS,
    "regression_controls": REGRESSION_CONTROLS,
}


DEFAULT_MODEL_VARIANTS = {
    "baseline": "logs/experiments/runs/baseline/2026-03-18_00-44-45/checkpoints/epoch_020_val_acc_0.98.ckpt",
    "proj_only": "plasticity_control_e6_b120/proj_only/proj_only.ckpt",
    "proj_last1": "plasticity_control_e6_b120/proj_last1/proj_last1.ckpt",
    "proj_last1_conservative": "plasticity_control_e6_b120/proj_last1_conservative/proj_last1_conservative.ckpt",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--out", required=True)
    parser.add_argument("--hard-bg-topk-ratio", type=float, default=0.005)
    parser.add_argument("--hard-bg-min-k", type=int, default=10)
    parser.add_argument("--hard-bg-max-k", type=int, default=64)
    return parser.parse_args()


def percentile_summary(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {
            "count": 0,
            "min": 0.0,
            "p05": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "mean": 0.0,
        }
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "p05": float(np.percentile(arr, 5)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def rank_percentiles(scores: np.ndarray, higher_better: bool = True) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float64)
    used = arr if higher_better else -arr
    ranks = rankdata(used, method="average")
    return ranks / float(arr.size)


def topk_mean(values: np.ndarray, k: int, largest: bool = True) -> float:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    k = max(1, min(int(k), int(arr.size)))
    part = np.partition(arr, -k)[-k:] if largest else np.partition(arr, k - 1)[:k]
    return float(part.mean())


def choose_hard_bg_indices(bg_mask: np.ndarray, margin: np.ndarray, ratio: float, min_k: int, max_k: int) -> np.ndarray:
    bg_idx = np.flatnonzero(np.asarray(bg_mask, dtype=bool))
    if bg_idx.size == 0:
        return np.zeros((0,), dtype=np.int64)
    hard_k = int(math.ceil(bg_idx.size * float(ratio)))
    hard_k = max(int(min_k), hard_k)
    hard_k = min(int(max_k), hard_k, int(bg_idx.size))
    bg_scores = np.asarray(margin, dtype=np.float64)[bg_idx]
    order = np.argsort(bg_scores)
    return bg_idx[order[-hard_k:]]


def cosine_to_gt(query_embs: np.ndarray, gt_mask: np.ndarray, selected_idx: np.ndarray) -> Dict[str, Dict[str, float]]:
    gt_idx = np.flatnonzero(np.asarray(gt_mask, dtype=bool))
    if gt_idx.size == 0 or selected_idx.size == 0:
        zero = percentile_summary(np.zeros((0,), dtype=np.float64))
        return {
            "max_to_any_gt": zero,
            "mean_to_gt_set": zero,
        }
    gt = l2_normalize(np.asarray(query_embs[gt_idx], dtype=np.float32))
    sel = l2_normalize(np.asarray(query_embs[selected_idx], dtype=np.float32))
    sims = sel @ gt.T
    return {
        "max_to_any_gt": percentile_summary(sims.max(axis=1)),
        "mean_to_gt_set": percentile_summary(sims.mean(axis=1)),
    }


def event_tail_report(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {"mean": 0.0, "topk_mean": 0.0, "bottomk_mean": 0.0}
    k = max(1, min(10, int(arr.size)))
    return {
        "mean": float(arr.mean()),
        "topk_mean": topk_mean(arr, k=k, largest=True),
        "bottomk_mean": topk_mean(arr, k=k, largest=False),
    }


def collect_file_geometry(
    model,
    dataset,
    csv_path: str,
    device: torch.device,
    seed_base: int,
    hard_bg_ratio: float,
    hard_bg_min_k: int,
    hard_bg_max_k: int,
) -> Dict:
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

    gt_events = build_gt_events_post5(pd.read_csv(csv_path, header=0, index_col=False))
    frame_sec = float(dataset.features.hop_mel) / float(dataset.features.sr)

    support_shot_patches, support_shot_intervals = build_support_shot_patches(dataset, csv_path, seg.seg_len, seg.hop_seg)
    shot_patch_counts = [int(arr.shape[0]) for arr in support_shot_patches]
    stacked_support = np.concatenate(support_shot_patches, axis=0)
    support_patch_embeddings = encode_clip_embeddings(model, stacked_support, device)
    support_patch_embeddings_by_shot = split_by_counts(support_patch_embeddings, shot_patch_counts)
    support_shot_embeddings = np.stack([emb.mean(axis=0) for emb in support_patch_embeddings_by_shot], axis=0).astype(np.float32)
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
    token_start_sec = np.asarray(query["token_start_frames"], dtype=np.float64) * frame_sec
    token_end_sec = np.asarray(query["token_end_frames"], dtype=np.float64) * frame_sec
    gt_mask = build_gt_union_mask(token_start_sec, token_end_sec, gt_events)
    bg_mask = ~gt_mask

    raw = score_bundle(token_flat, pos_proto, neg_proto_iters, geometry="raw_sqeuclidean")
    d_pos = np.asarray(raw["d_pos"], dtype=np.float32)
    d_neg = np.asarray(raw["d_neg"], dtype=np.float32)
    margin = np.asarray(raw["margin"], dtype=np.float32)

    hard_bg_idx = choose_hard_bg_indices(bg_mask, margin, ratio=hard_bg_ratio, min_k=hard_bg_min_k, max_k=hard_bg_max_k)
    gt_idx = np.flatnonzero(gt_mask)
    bg_idx = np.flatnonzero(bg_mask)

    margin_rank_pct = rank_percentiles(margin, higher_better=True)
    dpos_rank_pct = rank_percentiles(-d_pos, higher_better=True)

    gt_margin = margin[gt_idx]
    gt_dpos = d_pos[gt_idx]
    gt_dneg = d_neg[gt_idx]
    bg_margin = margin[bg_idx]
    bg_dpos = d_pos[bg_idx]
    bg_dneg = d_neg[bg_idx]
    hard_bg_margin = margin[hard_bg_idx]
    hard_bg_dpos = d_pos[hard_bg_idx]
    hard_bg_dneg = d_neg[hard_bg_idx]

    report = {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "csv_path": csv_path,
        "gt_event_count": int(len(gt_events)),
        "token_count": int(token_flat.shape[0]),
        "gt_token_count": int(gt_idx.size),
        "bg_token_count": int(bg_idx.size),
        "hard_bg_token_count": int(hard_bg_idx.size),
        "prototype": {
            "positive_norm": float(np.linalg.norm(pos_proto)),
            "negative_norm": float(np.linalg.norm(neg_proto)),
            "support_shot_norm": stats_summary(np.linalg.norm(support_shot_embeddings.astype(np.float64), axis=-1)),
            "support_shot_intervals_sec": [[float(a), float(b)] for a, b in support_shot_intervals],
        },
        "positive_proto_vector": pos_proto.astype(np.float32).tolist(),
        "negative_proto_vector": neg_proto.astype(np.float32).tolist(),
        "gt_distribution": {
            "d_pos": stats_summary(gt_dpos),
            "d_neg": stats_summary(gt_dneg),
            "margin": stats_summary(gt_margin),
            "margin_rank_pct": percentile_summary(margin_rank_pct[gt_idx]),
            "dpos_rank_pct": percentile_summary(dpos_rank_pct[gt_idx]),
            "margin_tail": event_tail_report(gt_margin),
        },
        "background_distribution": {
            "d_pos": stats_summary(bg_dpos),
            "d_neg": stats_summary(bg_dneg),
            "margin": stats_summary(bg_margin),
            "margin_rank_pct": percentile_summary(margin_rank_pct[bg_idx]),
            "dpos_rank_pct": percentile_summary(dpos_rank_pct[bg_idx]),
            "margin_tail": event_tail_report(bg_margin),
        },
        "hardest_bg_by_margin": {
            "definition": f"top margin BG tokens, ratio={hard_bg_ratio}, min_k={hard_bg_min_k}, max_k={hard_bg_max_k}",
            "d_pos": stats_summary(hard_bg_dpos),
            "d_neg": stats_summary(hard_bg_dneg),
            "margin": stats_summary(hard_bg_margin),
            "margin_rank_pct": percentile_summary(margin_rank_pct[hard_bg_idx]),
            "dpos_rank_pct": percentile_summary(dpos_rank_pct[hard_bg_idx]),
            "gt_similarity_proj": cosine_to_gt(token_flat, gt_mask, hard_bg_idx),
            "tail_topk_mean": {
                "margin": topk_mean(bg_margin, k=min(10, max(1, hard_bg_idx.size)), largest=True),
                "d_pos_best": topk_mean(bg_dpos, k=min(10, max(1, hard_bg_idx.size)), largest=False),
            },
        },
    }
    return report


def compare_report(current: Dict, baseline: Dict) -> Dict:
    def get(path: Sequence[str], src: Dict) -> float:
        cur = src
        for key in path:
            cur = cur[key]
        return float(cur)

    return {
        "gt_dpos_mean_delta": get(("gt_distribution", "d_pos", "mean"), current) - get(("gt_distribution", "d_pos", "mean"), baseline),
        "gt_dneg_mean_delta": get(("gt_distribution", "d_neg", "mean"), current) - get(("gt_distribution", "d_neg", "mean"), baseline),
        "gt_margin_mean_delta": get(("gt_distribution", "margin", "mean"), current) - get(("gt_distribution", "margin", "mean"), baseline),
        "gt_margin_rank_p50_delta": get(("gt_distribution", "margin_rank_pct", "p50"), current) - get(("gt_distribution", "margin_rank_pct", "p50"), baseline),
        "gt_margin_rank_p95_delta": get(("gt_distribution", "margin_rank_pct", "p95"), current) - get(("gt_distribution", "margin_rank_pct", "p95"), baseline),
        "gt_dpos_rank_p50_delta": get(("gt_distribution", "dpos_rank_pct", "p50"), current) - get(("gt_distribution", "dpos_rank_pct", "p50"), baseline),
        "bg_margin_p95_delta": get(("background_distribution", "margin", "p95"), current) - get(("background_distribution", "margin", "p95"), baseline),
        "bg_margin_max_delta": get(("background_distribution", "margin", "max"), current) - get(("background_distribution", "margin", "max"), baseline),
        "hard_bg_dpos_mean_delta": get(("hardest_bg_by_margin", "d_pos", "mean"), current) - get(("hardest_bg_by_margin", "d_pos", "mean"), baseline),
        "hard_bg_margin_mean_delta": get(("hardest_bg_by_margin", "margin", "mean"), current) - get(("hardest_bg_by_margin", "margin", "mean"), baseline),
        "hard_bg_margin_p95_delta": get(("hardest_bg_by_margin", "margin", "p95"), current) - get(("hardest_bg_by_margin", "margin", "p95"), baseline),
        "hard_bg_margin_rank_mean_delta": get(("hardest_bg_by_margin", "margin_rank_pct", "mean"), current)
        - get(("hardest_bg_by_margin", "margin_rank_pct", "mean"), baseline),
        "hard_bg_gt_sim_mean_delta": get(("hardest_bg_by_margin", "gt_similarity_proj", "max_to_any_gt", "mean"), current)
        - get(("hardest_bg_by_margin", "gt_similarity_proj", "max_to_any_gt", "mean"), baseline),
    }


def vector_drift(current: Dict, baseline: Dict) -> Dict[str, float]:
    cur_pos = np.asarray(current["positive_proto_vector"], dtype=np.float32)
    base_pos = np.asarray(baseline["positive_proto_vector"], dtype=np.float32)
    cur_neg = np.asarray(current["negative_proto_vector"], dtype=np.float32)
    base_neg = np.asarray(baseline["negative_proto_vector"], dtype=np.float32)
    pos_cos = float(np.dot(l2_normalize(cur_pos[None, :])[0], l2_normalize(base_pos[None, :])[0]))
    neg_cos = float(np.dot(l2_normalize(cur_neg[None, :])[0], l2_normalize(base_neg[None, :])[0]))
    return {
        "positive_proto_sqdist_vs_baseline": float(np.sum((cur_pos - base_pos) ** 2, dtype=np.float64)),
        "positive_proto_cosine_vs_baseline": pos_cos,
        "negative_proto_sqdist_vs_baseline": float(np.sum((cur_neg - base_neg) ** 2, dtype=np.float64)),
        "negative_proto_cosine_vs_baseline": neg_cos,
        "positive_norm_ratio_vs_baseline": float(np.linalg.norm(cur_pos) / max(np.linalg.norm(base_pos), 1e-12)),
        "negative_norm_ratio_vs_baseline": float(np.linalg.norm(cur_neg) / max(np.linalg.norm(base_neg), 1e-12)),
    }


def aggregate_group(file_reports: Dict[str, Dict], group_names: Sequence[str]) -> Dict[str, float]:
    keys = [
        "gt_dpos_mean_delta",
        "gt_dneg_mean_delta",
        "gt_margin_mean_delta",
        "gt_margin_rank_p50_delta",
        "gt_margin_rank_p95_delta",
        "gt_dpos_rank_p50_delta",
        "bg_margin_p95_delta",
        "bg_margin_max_delta",
        "hard_bg_dpos_mean_delta",
        "hard_bg_margin_mean_delta",
        "hard_bg_margin_p95_delta",
        "hard_bg_margin_rank_mean_delta",
        "hard_bg_gt_sim_mean_delta",
        "positive_proto_sqdist_vs_baseline",
        "positive_proto_cosine_vs_baseline",
        "negative_proto_sqdist_vs_baseline",
        "negative_proto_cosine_vs_baseline",
        "positive_norm_ratio_vs_baseline",
        "negative_norm_ratio_vs_baseline",
    ]
    out = {"count": len(group_names)}
    for key in keys:
        vals = [float(file_reports[name][key]) for name in group_names]
        out[key] = float(np.mean(vals)) if vals else 0.0
    return out


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_ckpt = os.path.abspath(DEFAULT_MODEL_VARIANTS["baseline"])

    variant_reports: Dict[str, Dict] = {}
    for variant, ckpt_path in DEFAULT_MODEL_VARIANTS.items():
        print(f"[variant] {variant}", flush=True)
        cfg = load_config(args.config)
        cfg.ckpt_path = os.path.abspath(ckpt_path if variant != "baseline" else baseline_ckpt)
        dataset = build_dataset(cfg)
        model = build_model(cfg, device)
        set_frozen_baseline(cfg, dataset, model, query_batch_size_override=int(args.query_batch_size))
        lookup = build_index_lookup(dataset)
        per_file = {}
        for group_idx, names in enumerate(TARGET_GROUPS.values()):
            for name in names:
                idx = lookup[name]
                csv_path = dataset.all_csv_files[idx]
                print(f"  [file] {variant} {name}", flush=True)
                rep = collect_file_geometry(
                    model,
                    dataset,
                    csv_path,
                    device,
                    seed_base=1000 + int(idx),
                    hard_bg_ratio=float(args.hard_bg_topk_ratio),
                    hard_bg_min_k=int(args.hard_bg_min_k),
                    hard_bg_max_k=int(args.hard_bg_max_k),
                )
                per_file[name] = rep
        variant_reports[variant] = per_file

    baseline_reports = variant_reports["baseline"]
    comparisons = {}
    for variant, per_file in variant_reports.items():
        comparisons[variant] = {}
        for name, rep in per_file.items():
            comparisons[variant][name] = compare_report(rep, baseline_reports[name])
            comparisons[variant][name].update(vector_drift(rep, baseline_reports[name]))

    group_summary = {}
    for variant in DEFAULT_MODEL_VARIANTS:
        group_summary[variant] = {}
        for group_name, names in TARGET_GROUPS.items():
            group_summary[variant][group_name] = aggregate_group(comparisons[variant], names)

    out = {
        "config": os.path.abspath(args.config),
        "model_variants": {k: os.path.abspath(v) for k, v in DEFAULT_MODEL_VARIANTS.items()},
        "hard_bg_topk_ratio": float(args.hard_bg_topk_ratio),
        "hard_bg_min_k": int(args.hard_bg_min_k),
        "hard_bg_max_k": int(args.hard_bg_max_k),
        "target_groups": TARGET_GROUPS,
        "per_variant_per_file": variant_reports,
        "comparisons_vs_baseline": comparisons,
        "group_summary_vs_baseline": group_summary,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(group_summary, indent=2))


if __name__ == "__main__":
    main()
