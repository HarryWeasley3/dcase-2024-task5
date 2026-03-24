import argparse
import json
import os
from typing import Dict

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from audit_hard_negative_coverage import (
    TARGET_GROUPS,
    build_context_arrays,
    choose_gt_tokens,
    hard_bg_selection,
)
from audit_negative_structure import max_cosine_to_set
from audit_pushpull_scale_failure import encode_patch_prepost
from audit_upstream_geometry import (
    build_index_lookup,
    build_support_shot_patches,
    set_frozen_baseline,
    to_builtin,
)
from debug_evidence_eval import build_dataset, build_gt_events_post5, build_model, build_segments_debug, load_config


def selector_softmax_objective(
    d_pos: np.ndarray,
    selector_score: np.ndarray,
    selected_mask: np.ndarray,
    weights_bg: np.ndarray,
    temperature: float,
) -> Dict:
    d_pos = np.asarray(d_pos, dtype=np.float32).reshape(-1)
    selector_score = np.asarray(selector_score, dtype=np.float32).reshape(-1)
    selected_mask = np.asarray(selected_mask, dtype=bool).reshape(-1)
    weights_bg = np.asarray(weights_bg, dtype=np.float32).reshape(-1)
    idx = np.flatnonzero(selected_mask)
    if idx.size == 0:
        return {
            "value": 0.0,
            "top1_weight": 0.0,
            "effective_count": 0.0,
            "weights": np.zeros((0,), dtype=np.float32),
        }
    logits = selector_score[idx] / max(float(temperature), 1e-6)
    logits = logits + np.log(np.clip(weights_bg[idx], 1e-6, None))
    logits = logits - logits.max()
    attn = np.exp(logits).astype(np.float32)
    attn = attn / np.clip(attn.sum(), 1e-8, None)
    value = float(np.sum(attn * d_pos[idx], dtype=np.float32))
    effective_count = float(1.0 / np.sum(attn ** 2, dtype=np.float32))
    top1_weight = float(attn.max())
    return {
        "value": value,
        "top1_weight": top1_weight,
        "effective_count": effective_count,
        "weights": attn,
    }


def audit_one_file(
    model,
    dataset,
    csv_path: str,
    device: torch.device,
    topk_ratio: float,
    min_weight: float,
    temperature: float,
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
    rows = []

    for event_idx, event in enumerate(gt_events):
        context_feat, context_mask, _ = build_context_arrays(dataset, dataset.train_param, audio_path, event)
        context_tensor = torch.as_tensor(context_feat[None], dtype=torch.float32, device=device)
        with torch.no_grad():
            seq_emb = model.net(context_tensor, return_sequence=True)
            seq_emb = model._project_sequence_embeddings(seq_emb, int(model.hparams.features.embedding_dim))
        seq_post = seq_emb[0].detach().cpu().numpy().astype(np.float32)
        token_count = int(seq_post.shape[0])
        token_mask = np.interp(
            np.linspace(0.0, 1.0, num=token_count, dtype=np.float32),
            np.linspace(0.0, 1.0, num=len(context_mask), dtype=np.float32),
            context_mask,
        ).astype(np.float32)
        weights_pos = token_mask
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
            strategy="hard_topk_proto_gtlike",
            topk_ratio=float(topk_ratio),
            min_weight=float(min_weight),
        )
        selected_mask = select["selected_mask"]
        if int(selected_mask.sum()) == 0:
            continue

        center = seq_post.mean(axis=0).astype(np.float32)
        gt_like_full = np.zeros((token_count,), dtype=np.float32)
        gt_like_full[selected_mask] = max_cosine_to_set(seq_post[selected_mask], seq_post[gt_mask], center=center)

        selected_idx = np.flatnonzero(selected_mask)
        cand_d = d_pos[selected_idx]
        cand_gt_like = gt_like_full[selected_idx]
        cand_d_norm = (cand_d - cand_d.mean()) / (cand_d.std() + 1e-8)
        gt_like_norm = (cand_gt_like - cand_gt_like.mean()) / (cand_gt_like.std() + 1e-8)
        selector_score = np.zeros((token_count,), dtype=np.float32)
        selector_score[selected_idx] = (-cand_d_norm) + gt_like_norm

        mean_value = float(np.sum(d_pos[selected_idx] * weights_bg[selected_idx]) / np.clip(weights_bg[selected_idx].sum(), 1e-8, None))
        min_value = float(d_pos[selected_idx].min())
        softmax_obj = selector_softmax_objective(
            d_pos=d_pos,
            selector_score=selector_score,
            selected_mask=selected_mask,
            weights_bg=weights_bg,
            temperature=float(temperature),
        )
        softmax_weights = softmax_obj["weights"]
        weighted_gt_like = float(np.sum(softmax_weights * cand_gt_like, dtype=np.float32)) if softmax_weights.size else 0.0

        rows.append(
            {
                "event_index": int(event_idx),
                "gt_event": [float(event[0]), float(event[1])],
                "selected_bg_count": int(selected_idx.size),
                "selected_bg_mean_d_pos": mean_value,
                "selected_bg_min_d_pos": min_value,
                "selected_bg_softmax_d_pos": float(softmax_obj["value"]),
                "selected_bg_mean_to_min_gap": float(mean_value - min_value),
                "selected_bg_softmax_to_min_gap": float(float(softmax_obj["value"]) - min_value),
                "selected_bg_mean_gt_like": float(cand_gt_like.mean()) if cand_gt_like.size else 0.0,
                "selected_bg_softmax_gt_like": weighted_gt_like,
                "selected_bg_softmax_minus_mean_gt_like": float(weighted_gt_like - cand_gt_like.mean()) if cand_gt_like.size else 0.0,
                "selected_bg_softmax_top1_weight": float(softmax_obj["top1_weight"]),
                "selected_bg_softmax_effective_count": float(softmax_obj["effective_count"]),
            }
        )

    if not rows:
        raise RuntimeError(f"No valid rows for {os.path.basename(csv_path)}")

    return {
        "audio_name": os.path.basename(csv_path).replace(".csv", ".wav"),
        "subset": os.path.basename(os.path.dirname(csv_path)),
        "objective": {
            "selector": "hard_topk_proto_gtlike",
            "bg_aggregation_current": "mean",
            "bg_aggregation_new": "selector_softmax",
            "softmax_temperature": float(temperature),
            "hard_bg_topk_ratio": float(topk_ratio),
            "hard_bg_min_weight": float(min_weight),
        },
        "events": rows,
        "summary": {
            "event_count": int(len(rows)),
            "selected_bg_count_mean": float(np.mean([r["selected_bg_count"] for r in rows])),
            "selected_bg_mean_d_pos_mean": float(np.mean([r["selected_bg_mean_d_pos"] for r in rows])),
            "selected_bg_min_d_pos_mean": float(np.mean([r["selected_bg_min_d_pos"] for r in rows])),
            "selected_bg_softmax_d_pos_mean": float(np.mean([r["selected_bg_softmax_d_pos"] for r in rows])),
            "selected_bg_mean_to_min_gap_mean": float(np.mean([r["selected_bg_mean_to_min_gap"] for r in rows])),
            "selected_bg_softmax_to_min_gap_mean": float(np.mean([r["selected_bg_softmax_to_min_gap"] for r in rows])),
            "selected_bg_softmax_top1_weight_mean": float(np.mean([r["selected_bg_softmax_top1_weight"] for r in rows])),
            "selected_bg_softmax_effective_count_mean": float(np.mean([r["selected_bg_softmax_effective_count"] for r in rows])),
            "selected_bg_mean_gt_like_mean": float(np.mean([r["selected_bg_mean_gt_like"] for r in rows])),
            "selected_bg_softmax_gt_like_mean": float(np.mean([r["selected_bg_softmax_gt_like"] for r in rows])),
            "selected_bg_softmax_minus_mean_gt_like_mean": float(np.mean([r["selected_bg_softmax_minus_mean_gt_like"] for r in rows])),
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
            "selected_bg_count_mean": float(np.mean([r["selected_bg_count_mean"] for r in rows])),
            "selected_bg_mean_d_pos_mean": float(np.mean([r["selected_bg_mean_d_pos_mean"] for r in rows])),
            "selected_bg_min_d_pos_mean": float(np.mean([r["selected_bg_min_d_pos_mean"] for r in rows])),
            "selected_bg_softmax_d_pos_mean": float(np.mean([r["selected_bg_softmax_d_pos_mean"] for r in rows])),
            "selected_bg_mean_to_min_gap_mean": float(np.mean([r["selected_bg_mean_to_min_gap_mean"] for r in rows])),
            "selected_bg_softmax_to_min_gap_mean": float(np.mean([r["selected_bg_softmax_to_min_gap_mean"] for r in rows])),
            "selected_bg_softmax_top1_weight_mean": float(np.mean([r["selected_bg_softmax_top1_weight_mean"] for r in rows])),
            "selected_bg_softmax_effective_count_mean": float(np.mean([r["selected_bg_softmax_effective_count_mean"] for r in rows])),
            "selected_bg_mean_gt_like_mean": float(np.mean([r["selected_bg_mean_gt_like_mean"] for r in rows])),
            "selected_bg_softmax_gt_like_mean": float(np.mean([r["selected_bg_softmax_gt_like_mean"] for r in rows])),
            "selected_bg_softmax_minus_mean_gt_like_mean": float(np.mean([r["selected_bg_softmax_minus_mean_gt_like_mean"] for r in rows])),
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
    parser.add_argument("--hard-bg-topk-ratio", type=float, default=0.25)
    parser.add_argument("--hard-bg-min-weight", type=float, default=0.5)
    parser.add_argument("--softmax-temperature", type=float, default=1.0)
    parser.add_argument("--out", default="worstcase_bg_objective_audit/worstcase_bg_objective.json")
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
    for _, file_names in TARGET_GROUPS.items():
        for audio_name in file_names:
            print(f"[worstcase-bg-audit] {audio_name}", flush=True)
            files[audio_name] = audit_one_file(
                model=model,
                dataset=dataset,
                csv_path=dataset.all_csv_files[lookup[audio_name]],
                device=device,
                topk_ratio=float(args.hard_bg_topk_ratio),
                min_weight=float(args.hard_bg_min_weight),
                temperature=float(args.softmax_temperature),
            )

    result = {
        "frozen_eval_baseline": {
            "query_selection_mode": "all_windows_streaming",
            "timeline_mode": "global_grid",
            "overlap_aggregation": "max",
            "query_batch_size": int(args.query_batch_size),
        },
        "objective": {
            "selector": "hard_topk_proto_gtlike",
            "current_bg_aggregation": "mean",
            "new_bg_aggregation": "selector_softmax",
            "softmax_temperature": float(args.softmax_temperature),
            "hard_bg_topk_ratio": float(args.hard_bg_topk_ratio),
            "hard_bg_min_weight": float(args.hard_bg_min_weight),
        },
        "target_groups": TARGET_GROUPS,
        "files": files,
        "group_summary": group_summary(files),
    }
    with open(args.out, "w") as f:
        json.dump(to_builtin(result), f, indent=2)
    print(f"Saved worst-case BG objective audit to {args.out}", flush=True)


if __name__ == "__main__":
    main()
