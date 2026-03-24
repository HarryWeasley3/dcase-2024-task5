import argparse
import gc
import json
import os
from typing import Dict

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from audit_auc_margin_failure import TARGET_GROUPS
from audit_local_matching_direction import score_mean_neg, scorer_report, summarize_group, summarize_lift
from audit_upstream_geometry import (
    build_index_lookup,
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


TARGET_FILES = [name for names in TARGET_GROUPS.values() for name in names]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument(
        "--ckpt-path",
        default="logs/experiments/runs/baseline/2026-03-23_00-06-23/checkpoints/epoch_020_val_acc_0.97.ckpt",
    )
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--negative-ref-segments", type=int, default=32)
    parser.add_argument("--hard-bg-ratio", type=float, default=0.005)
    parser.add_argument("--hard-bg-min-k", type=int, default=10)
    parser.add_argument("--hard-bg-max-k", type=int, default=64)
    parser.add_argument("--files", nargs="*", default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def sqdist_to_ref(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float32)
    ref = np.asarray(ref, dtype=np.float32).reshape(1, -1)
    return np.sum((query - ref) ** 2, axis=-1, dtype=np.float32)


def project_numpy(model, arr: np.ndarray, mode: str, device: torch.device, batch_size: int = 4096) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    outs = []
    with torch.no_grad():
        for start in range(0, len(arr), int(batch_size)):
            batch = torch.as_tensor(arr[start : start + int(batch_size)], dtype=torch.float32, device=device)
            if mode == "query":
                proj = model.frame_ref_scorer.project_query(batch)
            elif mode == "reference":
                proj = model.frame_ref_scorer.project_reference(batch)
            else:
                raise ValueError(f"Unsupported mode: {mode}")
            outs.append(proj.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def encode_reference_centroid(model, arr: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    arr = pad_segments_to_min_len(arr, min_len=16)
    token_chunks = []
    with torch.no_grad():
        for start in range(0, len(arr), int(batch_size)):
            batch = torch.as_tensor(arr[start : start + int(batch_size)], dtype=torch.float32, device=device)
            clip_emb = model.net(batch)
            seq_emb = model.net(batch, return_sequence=True)
            if seq_emb.shape[-1] != clip_emb.shape[-1] and hasattr(model.net, "proj"):
                seq_emb = model.net.proj(seq_emb)
            seq_proj = model.frame_ref_scorer.project_reference(seq_emb)
            token_chunks.append(seq_proj.detach().cpu().numpy().astype(np.float32).reshape(-1, seq_proj.shape[-1]))
            del batch, clip_emb, seq_emb, seq_proj
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if not token_chunks:
        return np.zeros((int(model.hparams.features.embedding_dim),), dtype=np.float32)
    return np.concatenate(token_chunks, axis=0).mean(axis=0).astype(np.float32)


def collect_file(model, dataset, csv_path: str, device: torch.device, seed_base: int, args) -> Dict:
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

    pos_clip_embeddings = encode_clip_embeddings(model, x_pos, device)
    pos_proto = pos_clip_embeddings.mean(axis=0).astype(np.float32)
    neg_patch_embeddings = encode_clip_embeddings(model, x_neg, device)
    neg_proto_iters = sample_negative_prototypes(
        neg_patch_embeddings,
        iterations=int(model.hparams.eval.iterations),
        samples_neg=int(model.hparams.eval.samples_neg),
        seed_base=int(seed_base),
    )

    neg_ref_cap = max(1, int(args.negative_ref_segments))
    if x_neg.shape[0] > neg_ref_cap:
        rng = np.random.default_rng(int(seed_base) + 31)
        neg_sel = np.sort(rng.choice(x_neg.shape[0], size=neg_ref_cap, replace=False))
        x_neg_ref = x_neg[neg_sel]
    else:
        x_neg_ref = x_neg

    pos_ref = encode_reference_centroid(model, x_pos, device)
    neg_ref = encode_reference_centroid(model, x_neg_ref, device)

    query = extract_query_embeddings(model, seg, device)
    token_windows = np.asarray(query["token_windows"], dtype=np.float32)
    token_flat = token_windows.reshape(-1, token_windows.shape[-1]).astype(np.float32)
    token_query = project_numpy(model, token_flat, mode="query", device=device)

    token_start_frames = np.asarray(query["token_start_frames"], dtype=np.int64)
    token_end_frames = np.asarray(query["token_end_frames"], dtype=np.int64)
    frame_sec = float(dataset.features.hop_mel) / float(dataset.features.sr)
    token_start_sec = token_start_frames.astype(np.float64) * frame_sec
    token_end_sec = token_end_frames.astype(np.float64) * frame_sec
    from audit_upstream_geometry import build_gt_union_mask

    gt_mask = build_gt_union_mask(token_start_sec, token_end_sec, gt_events)
    global_start_frame = int(min(seg.query_window_starts))
    global_end_frame = int(max(seg.query_window_starts) + int(seg.query_window_len))
    frame_time_axis = (global_start_frame + np.arange(global_end_frame - global_start_frame, dtype=np.float32)) * frame_sec
    frame_end_sec = frame_time_axis + frame_sec
    frame_gt_mask = build_gt_union_mask(frame_time_axis, frame_end_sec, gt_events)

    prototype = score_mean_neg(token_flat, pos_proto, neg_proto_iters)
    frame_ref = {
        "d_pos": sqdist_to_ref(token_query, pos_ref).astype(np.float32),
        "d_neg": sqdist_to_ref(token_query, neg_ref).astype(np.float32),
    }
    frame_ref["margin"] = (frame_ref["d_neg"] - frame_ref["d_pos"]).astype(np.float32)

    reports = {
        "prototype": scorer_report(
            prototype["d_pos"],
            prototype["d_neg"],
            prototype["margin"],
            gt_mask,
            frame_gt_mask,
            token_start_frames,
            token_end_frames,
            global_start_frame,
            global_end_frame,
            args.hard_bg_ratio,
            args.hard_bg_min_k,
            args.hard_bg_max_k,
        ),
        "frame_ref_posneg": scorer_report(
            frame_ref["d_pos"],
            frame_ref["d_neg"],
            frame_ref["margin"],
            gt_mask,
            frame_gt_mask,
            token_start_frames,
            token_end_frames,
            global_start_frame,
            global_end_frame,
            args.hard_bg_ratio,
            args.hard_bg_min_k,
            args.hard_bg_max_k,
        ),
    }
    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "support_segment_count": int(x_pos.shape[0]),
        "negative_segment_count": int(x_neg.shape[0]),
        "scorers": reports,
    }


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    OmegaConf.set_struct(cfg, False)
    cfg.ckpt_path = os.path.abspath(args.ckpt_path)
    cfg.eval_param.frame_ref_enabled = True
    dataset = build_dataset(cfg)
    model = build_model(cfg, device)
    set_frozen_baseline(cfg, dataset, model, query_batch_size_override=int(args.query_batch_size))
    lookup = build_index_lookup(dataset)

    if args.files:
        target_files = list(args.files)
        target_groups = {"requested": list(target_files)}
    else:
        target_files = TARGET_FILES
        target_groups = TARGET_GROUPS

    file_reports = {}
    for audio_name in target_files:
        idx = lookup[audio_name]
        csv_path = dataset.all_csv_files[idx]
        file_reports[audio_name] = collect_file(
            model,
            dataset,
            csv_path,
            device,
            seed_base=4321 + int(idx),
            args=args,
        )

    group_summary = {}
    for group, names in target_groups.items():
        group_summary[group] = {
            "prototype": summarize_group(file_reports, names, "prototype"),
            "frame_ref_posneg": summarize_group(file_reports, names, "frame_ref_posneg"),
        }

    lift_vs_prototype = {
        "frame_ref_posneg": summarize_lift(group_summary, "prototype", "frame_ref_posneg"),
    }

    out = {
        "ckpt_path": os.path.abspath(args.ckpt_path),
        "target_groups": target_groups,
        "files": file_reports,
        "group_summary": group_summary,
        "lift_vs_prototype": lift_vs_prototype,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(args.out)


if __name__ == "__main__":
    main()
