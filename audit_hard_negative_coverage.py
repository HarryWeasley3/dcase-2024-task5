import argparse
import json
import math
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from audit_negative_structure import cosine_to_centroid, max_cosine_to_set
from audit_pushpull_scale_failure import encode_patch_prepost
from audit_upstream_geometry import (
    DEAD_QUARTET,
    POSITIVE_CONTROLS,
    REGRESSION_CONTROLS,
    build_index_lookup,
    build_support_shot_patches,
    set_frozen_baseline,
    stats_summary,
    to_builtin,
)
from debug_evidence_eval import build_dataset, build_gt_events_post5, build_model, build_segments_debug, load_config
from src.utils.sequence_supervision import build_sequence_supervision_plan, resize_mask, resize_time_first_array


TARGET_GROUPS = {
    "dead_quartet": DEAD_QUARTET,
    "positive_controls": POSITIVE_CONTROLS,
    "regression_controls": REGRESSION_CONTROLS,
}


def _safe_attr(obj, name: str, default):
    return getattr(obj, name, default)


def pooled_feature_vector(feature: np.ndarray, start_frame: int, end_frame: int) -> np.ndarray:
    start = max(int(start_frame), 0)
    end = min(int(end_frame), int(feature.shape[0]))
    if end <= start:
        return np.zeros((feature.shape[1],), dtype=np.float32)
    return np.asarray(feature[start:end], dtype=np.float32).mean(axis=0)


def pool_context_tokens(context_feat: np.ndarray, token_count: int) -> np.ndarray:
    if token_count <= 0:
        return np.zeros((0, context_feat.shape[1]), dtype=np.float32)
    edges = np.linspace(0, context_feat.shape[0], num=int(token_count) + 1)
    pooled = []
    for idx in range(int(token_count)):
        s = int(np.floor(edges[idx]))
        e = int(np.ceil(edges[idx + 1]))
        e = max(e, s + 1)
        pooled.append(pooled_feature_vector(context_feat, s, e))
    return np.stack(pooled, axis=0).astype(np.float32)


def event_gap_sec(token_start_sec: np.ndarray, token_end_sec: np.ndarray, event: Tuple[float, float]) -> np.ndarray:
    start = np.asarray(token_start_sec, dtype=np.float32).reshape(-1)
    end = np.asarray(token_end_sec, dtype=np.float32).reshape(-1)
    onset = float(event[0])
    offset = float(event[1])
    return np.maximum.reduce(
        [
            np.zeros_like(start),
            onset - end,
            start - offset,
        ]
    ).astype(np.float32)


def build_context_arrays(dataset, train_param, audio_path: str, event: Tuple[float, float]):
    pcen = dataset._load_feature_mmap(audio_path)
    is_time_first = pcen.shape[0] > pcen.shape[1]
    pcen_len = int(pcen.shape[0] if is_time_first else pcen.shape[1])
    fps = float(dataset.fps)
    event_start = max(int(float(event[0]) * fps), 0)
    event_end = min(max(int(float(event[1]) * fps), event_start + 1), pcen_len)
    plan = build_sequence_supervision_plan(
        event_start=event_start,
        event_end=event_end,
        total_frames=pcen_len,
        train_param=train_param,
        fps=fps,
    )
    raw_context_len = int(plan["raw_context_frames"])
    target_len = int(plan["target_frames"])
    ctx_start = int(plan["ctx_start"])
    ctx_end = int(plan["ctx_end"])

    if is_time_first:
        x = np.array(pcen[ctx_start:ctx_end, :], dtype=np.float32)
    else:
        x = np.array(pcen[:, ctx_start:ctx_end].T, dtype=np.float32)
    if x.shape[0] < raw_context_len:
        x = np.pad(x, ((0, raw_context_len - x.shape[0]), (0, 0)))
    x = dataset._normalize(x.astype(np.float32))

    mask = np.zeros((raw_context_len,), dtype=np.float32)
    rel_start = max(event_start - ctx_start, 0)
    rel_end = min(event_end - ctx_start, raw_context_len)
    if rel_end > rel_start:
        mask[rel_start:rel_end] = 1.0
    if raw_context_len != target_len:
        x = resize_time_first_array(x, target_len)
        mask = resize_mask(mask, target_len)
    return x.astype(np.float32), mask.astype(np.float32), plan


def choose_gt_tokens(weights_pos: np.ndarray) -> np.ndarray:
    weights_pos = np.asarray(weights_pos, dtype=np.float32).reshape(-1)
    gt_mask = weights_pos > 0.5
    if int(gt_mask.sum()) > 0:
        return gt_mask
    if weights_pos.size == 0:
        return gt_mask
    take = max(1, int(math.ceil(float(weights_pos.sum()))))
    top_idx = np.argsort(-weights_pos)[:take]
    gt_mask = np.zeros_like(weights_pos, dtype=bool)
    gt_mask[top_idx] = True
    return gt_mask


def hard_bg_selection(
    seq_embeddings: np.ndarray,
    weights_pos: np.ndarray,
    weights_bg: np.ndarray,
    d_pos: np.ndarray,
    strategy: str,
    topk_ratio: float,
    min_weight: float,
) -> Dict[str, np.ndarray]:
    seq_embeddings = np.asarray(seq_embeddings, dtype=np.float32)
    weights_pos = np.asarray(weights_pos, dtype=np.float32).reshape(-1)
    weights_bg = np.asarray(weights_bg, dtype=np.float32).reshape(-1)
    d_pos = np.asarray(d_pos, dtype=np.float32).reshape(-1)
    all_mask = weights_bg > 1e-6
    candidate_mask = weights_bg > float(min_weight)
    if int(candidate_mask.sum()) == 0:
        candidate_mask = all_mask.copy()
    candidate_idx = np.flatnonzero(candidate_mask)
    if candidate_idx.size == 0:
        return {
            "all_mask": all_mask,
            "candidate_mask": candidate_mask,
            "selected_mask": np.zeros_like(all_mask, dtype=bool),
            "selected_idx": np.zeros((0,), dtype=np.int64),
        }
    k = int(math.ceil(float(candidate_idx.size) * float(topk_ratio)))
    k = max(1, min(int(candidate_idx.size), int(k)))
    if strategy == "hard_topk_proto_close":
        score = -d_pos[candidate_idx]
    elif strategy == "hard_topk_proto_gtlike":
        gt_mask = choose_gt_tokens(weights_pos)
        center = seq_embeddings.mean(axis=0).astype(np.float32)
        gt_like = max_cosine_to_set(seq_embeddings[candidate_idx], seq_embeddings[gt_mask], center=center)
        cand_d = d_pos[candidate_idx]
        cand_d_norm = (cand_d - cand_d.mean()) / (cand_d.std() + 1e-8)
        gt_like_norm = (gt_like - gt_like.mean()) / (gt_like.std() + 1e-8)
        score = (-cand_d_norm) + gt_like_norm
    else:
        raise ValueError(f"Unsupported hard-negative strategy: {strategy}")
    chosen = candidate_idx[np.argsort(-score)[:k]]
    selected_mask = np.zeros_like(all_mask, dtype=bool)
    selected_mask[chosen] = True
    return {
        "all_mask": all_mask,
        "candidate_mask": candidate_mask,
        "selected_mask": selected_mask,
        "selected_idx": chosen.astype(np.int64),
    }


def summarize_slice(values: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    return stats_summary(values[mask])


def audit_one_file(
    model,
    dataset,
    csv_path: str,
    device: torch.device,
    strategy: str,
    topk_ratio: float,
    min_weight: float,
) -> Dict:
    seg = build_segments_debug(
        dataset,
        csv_path,
        disable_freqmask_aug=False,
        max_query_windows=None,
        selection_mode="all_windows_streaming",
        query_window_cap=dataset.query_window_cap,
    )
    support_shot_patches, _ = build_support_shot_patches(dataset, csv_path, seg.seg_len, seg.hop_seg)
    stacked_support = np.concatenate(support_shot_patches, axis=0)
    support_feat = encode_patch_prepost(model, stacked_support, device)
    pos_proto = support_feat["clip_post"].mean(axis=0).astype(np.float32)

    df_eval = pd.read_csv(csv_path, header=0, index_col=False)
    gt_events = build_gt_events_post5(df_eval.copy())
    audio_path = csv_path.replace("csv", "wav")
    fps = float(dataset.fps)
    rows = []

    for event_idx, event in enumerate(gt_events):
        context_feat, context_mask, plan = build_context_arrays(dataset, dataset.train_param, audio_path, event)
        context_tensor = torch.as_tensor(context_feat[None], dtype=torch.float32, device=device)
        with torch.no_grad():
            seq_emb = model.net(context_tensor, return_sequence=True)
            seq_emb = model._project_sequence_embeddings(seq_emb, int(model.hparams.features.embedding_dim))
        seq_post = seq_emb[0].detach().cpu().numpy().astype(np.float32)
        token_count = int(seq_post.shape[0])
        token_mask = resize_mask(context_mask, token_count)
        weights_pos = np.asarray(token_mask, dtype=np.float32)
        weights_bg = 1.0 - weights_pos
        gt_mask = choose_gt_tokens(weights_pos)
        if int(gt_mask.sum()) == 0:
            continue

        d_pos = np.sum((seq_post - pos_proto[None, :]) ** 2, axis=-1).astype(np.float32)
        select = hard_bg_selection(
            seq_post,
            weights_pos,
            weights_bg,
            d_pos,
            strategy=str(strategy),
            topk_ratio=topk_ratio,
            min_weight=min_weight,
        )
        all_bg_mask = select["all_mask"]
        selected_mask = select["selected_mask"]
        if int(all_bg_mask.sum()) == 0 or int(selected_mask.sum()) == 0:
            continue

        context_center = seq_post.mean(axis=0).astype(np.float32)
        proj_bg_to_best_gt = max_cosine_to_set(seq_post[all_bg_mask], seq_post[gt_mask], center=context_center)
        frontend_tokens = pool_context_tokens(context_feat, token_count)
        frontend_center = frontend_tokens.mean(axis=0).astype(np.float32)
        frontend_bg_to_best_gt = max_cosine_to_set(frontend_tokens[all_bg_mask], frontend_tokens[gt_mask], center=frontend_center)

        token_edges = np.linspace(0.0, float(plan["raw_context_frames"]), num=token_count + 1, dtype=np.float32)
        token_start_sec = (float(plan["ctx_start"]) + token_edges[:-1]) / fps
        token_end_sec = (float(plan["ctx_start"]) + token_edges[1:]) / fps
        bg_gap = event_gap_sec(token_start_sec[all_bg_mask], token_end_sec[all_bg_mask], event)
        token_width_sec = float(plan["raw_context_frames"]) / max(float(token_count), 1.0) / fps
        near_thr = float(token_width_sec)
        far_thr = float(3.0 * token_width_sec)
        near_mask_bg = bg_gap <= near_thr
        far_mask_bg = bg_gap >= far_thr

        selected_local = selected_mask[all_bg_mask]
        rows.append(
            {
                "event_index": int(event_idx),
                "gt_event": [float(event[0]), float(event[1])],
                "raw_context_sec": float(plan["raw_context_frames"] / fps),
                "token_count": int(token_count),
                "event_token_mass": float(weights_pos.sum()),
                "background_token_mass": float(weights_bg.sum()),
                "all_bg_count": int(all_bg_mask.sum()),
                "candidate_bg_count": int(select["candidate_mask"].sum()),
                "selected_bg_count": int(selected_mask.sum()),
                "all_bg_d_pos": summarize_slice(d_pos, all_bg_mask),
                "selected_bg_d_pos": summarize_slice(d_pos, selected_mask),
                "all_bg_proj_to_best_gt": stats_summary(proj_bg_to_best_gt),
                "selected_bg_proj_to_best_gt": stats_summary(proj_bg_to_best_gt[selected_local]),
                "all_bg_frontend_to_best_gt": stats_summary(frontend_bg_to_best_gt),
                "selected_bg_frontend_to_best_gt": stats_summary(frontend_bg_to_best_gt[selected_local]),
                "all_bg_near_boundary_fraction": float(np.mean(near_mask_bg)) if near_mask_bg.size else 0.0,
                "selected_bg_near_boundary_fraction": float(np.mean(near_mask_bg[selected_local])) if int(selected_local.sum()) > 0 else 0.0,
                "all_bg_far_background_fraction": float(np.mean(far_mask_bg)) if far_mask_bg.size else 0.0,
                "selected_bg_far_background_fraction": float(np.mean(far_mask_bg[selected_local])) if int(selected_local.sum()) > 0 else 0.0,
                "selection_gain": {
                    "selected_minus_all_d_pos_mean": float(d_pos[selected_mask].mean() - d_pos[all_bg_mask].mean()),
                    "selected_minus_all_proj_to_best_gt_mean": float(proj_bg_to_best_gt[selected_local].mean() - proj_bg_to_best_gt.mean()),
                    "selected_minus_all_frontend_to_best_gt_mean": float(frontend_bg_to_best_gt[selected_local].mean() - frontend_bg_to_best_gt.mean()),
                },
            }
        )

    if not rows:
        raise RuntimeError(f"No valid sequence-event rows for {os.path.basename(csv_path)}")

    return {
        "audio_name": os.path.basename(csv_path).replace(".csv", ".wav"),
        "subset": os.path.basename(os.path.dirname(csv_path)),
        "bg_strategy": {
            "name": str(strategy),
            "topk_ratio": float(topk_ratio),
            "min_bg_weight": float(min_weight),
        },
        "events": rows,
        "summary": {
            "event_count": int(len(rows)),
            "token_count_mean": float(np.mean([r["token_count"] for r in rows])),
            "event_token_mass_mean": float(np.mean([r["event_token_mass"] for r in rows])),
            "background_token_mass_mean": float(np.mean([r["background_token_mass"] for r in rows])),
            "selected_bg_count_mean": float(np.mean([r["selected_bg_count"] for r in rows])),
            "all_bg_d_pos_mean": float(np.mean([r["all_bg_d_pos"]["mean"] for r in rows])),
            "selected_bg_d_pos_mean": float(np.mean([r["selected_bg_d_pos"]["mean"] for r in rows])),
            "all_bg_proj_to_best_gt_mean": float(np.mean([r["all_bg_proj_to_best_gt"]["mean"] for r in rows])),
            "selected_bg_proj_to_best_gt_mean": float(np.mean([r["selected_bg_proj_to_best_gt"]["mean"] for r in rows])),
            "all_bg_frontend_to_best_gt_mean": float(np.mean([r["all_bg_frontend_to_best_gt"]["mean"] for r in rows])),
            "selected_bg_frontend_to_best_gt_mean": float(np.mean([r["selected_bg_frontend_to_best_gt"]["mean"] for r in rows])),
            "all_bg_near_boundary_fraction_mean": float(np.mean([r["all_bg_near_boundary_fraction"] for r in rows])),
            "selected_bg_near_boundary_fraction_mean": float(np.mean([r["selected_bg_near_boundary_fraction"] for r in rows])),
            "all_bg_far_background_fraction_mean": float(np.mean([r["all_bg_far_background_fraction"] for r in rows])),
            "selected_bg_far_background_fraction_mean": float(np.mean([r["selected_bg_far_background_fraction"] for r in rows])),
            "selected_minus_all_d_pos_mean": float(np.mean([r["selection_gain"]["selected_minus_all_d_pos_mean"] for r in rows])),
            "selected_minus_all_proj_to_best_gt_mean": float(np.mean([r["selection_gain"]["selected_minus_all_proj_to_best_gt_mean"] for r in rows])),
            "selected_minus_all_frontend_to_best_gt_mean": float(np.mean([r["selection_gain"]["selected_minus_all_frontend_to_best_gt_mean"] for r in rows])),
        },
    }


def group_summary(files: Dict[str, Dict]) -> Dict[str, Dict]:
    out = {}
    for group_name, file_names in TARGET_GROUPS.items():
        rows = [files[name]["summary"] for name in file_names if name in files]
        if not rows:
            continue
        out[group_name] = {
            "count": int(len(rows)),
            "event_token_mass_mean": float(np.mean([r["event_token_mass_mean"] for r in rows])),
            "selected_bg_count_mean": float(np.mean([r["selected_bg_count_mean"] for r in rows])),
            "all_bg_d_pos_mean": float(np.mean([r["all_bg_d_pos_mean"] for r in rows])),
            "selected_bg_d_pos_mean": float(np.mean([r["selected_bg_d_pos_mean"] for r in rows])),
            "selected_minus_all_d_pos_mean": float(np.mean([r["selected_minus_all_d_pos_mean"] for r in rows])),
            "all_bg_proj_to_best_gt_mean": float(np.mean([r["all_bg_proj_to_best_gt_mean"] for r in rows])),
            "selected_bg_proj_to_best_gt_mean": float(np.mean([r["selected_bg_proj_to_best_gt_mean"] for r in rows])),
            "selected_minus_all_proj_to_best_gt_mean": float(np.mean([r["selected_minus_all_proj_to_best_gt_mean"] for r in rows])),
            "all_bg_frontend_to_best_gt_mean": float(np.mean([r["all_bg_frontend_to_best_gt_mean"] for r in rows])),
            "selected_bg_frontend_to_best_gt_mean": float(np.mean([r["selected_bg_frontend_to_best_gt_mean"] for r in rows])),
            "selected_minus_all_frontend_to_best_gt_mean": float(np.mean([r["selected_minus_all_frontend_to_best_gt_mean"] for r in rows])),
            "all_bg_near_boundary_fraction_mean": float(np.mean([r["all_bg_near_boundary_fraction_mean"] for r in rows])),
            "selected_bg_near_boundary_fraction_mean": float(np.mean([r["selected_bg_near_boundary_fraction_mean"] for r in rows])),
            "all_bg_far_background_fraction_mean": float(np.mean([r["all_bg_far_background_fraction_mean"] for r in rows])),
            "selected_bg_far_background_fraction_mean": float(np.mean([r["selected_bg_far_background_fraction_mean"] for r in rows])),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--sequence-context-sec", type=float, default=2.0)
    parser.add_argument("--sequence-context-mode", default="duration_aware_short")
    parser.add_argument("--sequence-short-context-scale", type=float, default=4.0)
    parser.add_argument("--sequence-min-raw-context-sec", type=float, default=0.16)
    parser.add_argument("--sequence-max-raw-context-sec", type=float, default=2.0)
    parser.add_argument("--sequence-min-background-sec", type=float, default=0.08)
    parser.add_argument("--bg-strategy", default="hard_topk_proto_gtlike")
    parser.add_argument("--hard-bg-topk-ratio", type=float, default=0.25)
    parser.add_argument("--hard-bg-min-weight", type=float, default=0.5)
    parser.add_argument("--out", default="hard_negative_coverage_audit/hard_negative_coverage.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cfg = load_config(args.config)
    OmegaConf.set_struct(cfg, False)
    cfg.train_param.sequence_event_context_sec = float(args.sequence_context_sec)
    cfg.train_param.sequence_event_context_mode = str(args.sequence_context_mode)
    cfg.train_param.sequence_event_short_context_scale = float(args.sequence_short_context_scale)
    cfg.train_param.sequence_event_min_raw_context_sec = float(args.sequence_min_raw_context_sec)
    cfg.train_param.sequence_event_max_raw_context_sec = float(args.sequence_max_raw_context_sec)
    cfg.train_param.sequence_event_min_background_sec = float(args.sequence_min_background_sec)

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
            print(f"[hard-negative-coverage] {audio_name}", flush=True)
            files[audio_name] = audit_one_file(
                model=model,
                dataset=dataset,
                csv_path=dataset.all_csv_files[lookup[audio_name]],
                device=device,
                strategy=str(args.bg_strategy),
                topk_ratio=float(args.hard_bg_topk_ratio),
                min_weight=float(args.hard_bg_min_weight),
            )

    result = {
        "frozen_eval_baseline": {
            "query_selection_mode": "all_windows_streaming",
            "timeline_mode": "global_grid",
            "overlap_aggregation": "max",
            "query_batch_size": int(args.query_batch_size),
        },
        "duration_aware_supervision": {
            "sequence_event_context_sec": float(args.sequence_context_sec),
            "sequence_event_context_mode": str(args.sequence_context_mode),
            "sequence_event_short_context_scale": float(args.sequence_short_context_scale),
            "sequence_event_min_raw_context_sec": float(args.sequence_min_raw_context_sec),
            "sequence_event_max_raw_context_sec": float(args.sequence_max_raw_context_sec),
            "sequence_event_min_background_sec": float(args.sequence_min_background_sec),
        },
        "hard_negative_strategy": {
            "name": str(args.bg_strategy),
            "hard_bg_topk_ratio": float(args.hard_bg_topk_ratio),
            "hard_bg_min_weight": float(args.hard_bg_min_weight),
        },
        "target_groups": TARGET_GROUPS,
        "files": files,
        "group_summary": group_summary(files),
    }
    with open(args.out, "w") as f:
        json.dump(to_builtin(result), f, indent=2)
    print(f"Saved hard-negative coverage audit to {args.out}", flush=True)


if __name__ == "__main__":
    main()
