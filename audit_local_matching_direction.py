import argparse
import gc
import json
import math
import os
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from audit_auc_margin_failure import (
    TARGET_GROUPS,
    choose_hard_bg_indices,
    event_tail_report,
    percentile_summary,
    rank_percentiles,
)
from audit_upstream_geometry import (
    DEAD_QUARTET,
    POSITIVE_CONTROLS,
    REGRESSION_CONTROLS,
    build_gt_union_mask,
    build_index_lookup,
    build_support_shot_patches,
    build_token_frame_spans,
    encode_clip_embeddings,
    extract_query_embeddings,
    sample_negative_prototypes,
    score_with_best_single_shot,
    set_frozen_baseline,
    summarize_pos_neg,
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument(
        "--ckpt-path",
        default="logs/experiments/runs/baseline/2026-03-18_00-44-45/checkpoints/epoch_020_val_acc_0.98.ckpt",
    )
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--local-topk", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--bank-chunk-size", type=int, default=2048)
    parser.add_argument("--hard-bg-ratio", type=float, default=0.005)
    parser.add_argument("--hard-bg-min-k", type=int, default=10)
    parser.add_argument("--hard-bg-max-k", type=int, default=64)
    parser.add_argument("--files", nargs="*", default=None)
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


def encode_support_representations(
    model,
    support_shot_patches: List[np.ndarray],
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, List[np.ndarray]]:
    banks: List[np.ndarray] = []
    shot_embeddings: List[np.ndarray] = []
    pos_sum = None
    pos_count = 0
    with torch.no_grad():
        for arr in support_shot_patches:
            arr = np.asarray(arr, dtype=np.float32)
            arr = pad_segments_to_min_len(arr, min_len=16)
            shot_seq_chunks = []
            clip_sum = None
            clip_count = 0
            for start in range(0, len(arr), int(batch_size)):
                batch = torch.as_tensor(arr[start : start + int(batch_size)], dtype=torch.float32, device=device)
                clip_emb = model.net(batch)
                seq_emb = model.net(batch, return_sequence=True)
                if seq_emb.shape[-1] != clip_emb.shape[-1] and hasattr(model.net, "proj"):
                    seq_emb = model.net.proj(seq_emb)
                clip_np = clip_emb.detach().cpu().numpy().astype(np.float32)
                seq_np = seq_emb.detach().cpu().numpy().astype(np.float16)
                shot_seq_chunks.append(seq_np)
                batch_sum = clip_np.sum(axis=0, dtype=np.float64)
                clip_sum = batch_sum if clip_sum is None else (clip_sum + batch_sum)
                clip_count += int(clip_np.shape[0])
                if pos_sum is None:
                    pos_sum = batch_sum.copy()
                else:
                    pos_sum += batch_sum
                pos_count += int(clip_np.shape[0])
                del batch, clip_emb, seq_emb, clip_np, seq_np
            seq = np.concatenate(shot_seq_chunks, axis=0) if shot_seq_chunks else np.zeros((0, 0, 0), dtype=np.float16)
            banks.append(seq.reshape(-1, seq.shape[-1]).astype(np.float16))
            shot_embeddings.append((clip_sum / float(max(clip_count, 1))).astype(np.float32))
            del shot_seq_chunks, seq
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    pos_proto = (pos_sum / float(max(pos_count, 1))).astype(np.float32)
    return {
        "shot_token_banks": banks,
        "shot_embeddings": shot_embeddings,
        "pos_proto": pos_proto,
    }


def score_mean_neg(
    query_embs: np.ndarray,
    pos_proto: np.ndarray,
    neg_protos: np.ndarray,
) -> Dict[str, np.ndarray]:
    query = np.asarray(query_embs, dtype=np.float32)
    pos = np.asarray(pos_proto, dtype=np.float32)
    negs = np.asarray(neg_protos, dtype=np.float32)
    d_pos = np.sum((query - pos[None, :]) ** 2, axis=-1, dtype=np.float32)
    d_neg = np.zeros((query.shape[0],), dtype=np.float32)
    for neg in negs:
        d_neg += np.sum((query - neg[None, :]) ** 2, axis=-1, dtype=np.float32)
    d_neg = d_neg / float(max(int(negs.shape[0]), 1))
    return {
        "d_pos": d_pos.astype(np.float32),
        "d_neg": d_neg.astype(np.float32),
        "margin": (d_neg - d_pos).astype(np.float32),
    }


def sqdist_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a_norm = np.sum(a * a, axis=1, keepdims=True, dtype=np.float32)
    b_norm = np.sum(b * b, axis=1, dtype=np.float32)[None, :]
    dots = a @ b.T
    out = a_norm + b_norm - (2.0 * dots)
    return np.maximum(out, 0.0).astype(np.float32, copy=False)


def local_shot_token_match_distance(
    query_tokens: np.ndarray,
    shot_token_banks: Sequence[np.ndarray],
    topk: int,
    chunk_size: int,
    bank_chunk_size: int,
) -> np.ndarray:
    query = np.asarray(query_tokens, dtype=np.float32)
    out = np.full((query.shape[0],), np.inf, dtype=np.float32)
    for start in range(0, query.shape[0], int(chunk_size)):
        q = query[start : start + int(chunk_size)]
        best = np.full((q.shape[0],), np.inf, dtype=np.float32)
        for bank in shot_token_banks:
            if bank.size == 0:
                continue
            k = max(1, min(int(topk), int(bank.shape[0])))
            best_k = np.full((q.shape[0], k), np.inf, dtype=np.float32)
            for bank_start in range(0, int(bank.shape[0]), int(bank_chunk_size)):
                bank_chunk = np.asarray(bank[bank_start : bank_start + int(bank_chunk_size)], dtype=np.float32)
                d = sqdist_matrix(q, bank_chunk)
                take_k = min(k, int(bank_chunk.shape[0]))
                part = np.partition(d, kth=take_k - 1, axis=1)[:, :take_k]
                merged = np.concatenate([best_k, part], axis=1)
                best_k = np.partition(merged, kth=k - 1, axis=1)[:, :k]
                del bank_chunk, d, part, merged
            shot_score = best_k.mean(axis=1).astype(np.float32)
            best = np.minimum(best, shot_score)
            del best_k, shot_score
        out[start : start + int(chunk_size)] = best
    return out


def local_token_oracle_distance(
    query_tokens: np.ndarray,
    shot_token_banks: Sequence[np.ndarray],
    chunk_size: int,
    bank_chunk_size: int,
) -> np.ndarray:
    query = np.asarray(query_tokens, dtype=np.float32)
    out = np.full((query.shape[0],), np.inf, dtype=np.float32)
    for start in range(0, query.shape[0], int(chunk_size)):
        q = query[start : start + int(chunk_size)]
        best = np.full((q.shape[0],), np.inf, dtype=np.float32)
        for bank in shot_token_banks:
            if bank.size == 0:
                continue
            for bank_start in range(0, int(bank.shape[0]), int(bank_chunk_size)):
                bank_chunk = np.asarray(bank[bank_start : bank_start + int(bank_chunk_size)], dtype=np.float32)
                d = sqdist_matrix(q, bank_chunk)
                best = np.minimum(best, d.min(axis=1).astype(np.float32))
                del bank_chunk, d
        out[start : start + int(chunk_size)] = best
    return out


def build_frame_scores(
    token_start_frames: np.ndarray,
    token_end_frames: np.ndarray,
    d_pos: np.ndarray,
    d_neg: np.ndarray,
    margin: np.ndarray,
    global_start_frame: int,
    global_end_frame: int,
) -> Dict[str, np.ndarray]:
    total_frames = int(global_end_frame) - int(global_start_frame)
    best_prob = np.full(total_frames, -np.inf, dtype=np.float32)
    best_idx = np.full(total_frames, -1, dtype=np.int64)
    token_prob = (1.0 / (1.0 + np.exp(-np.asarray(margin, dtype=np.float32)))).astype(np.float32)
    for token_idx, (start_f, end_f, prob_val) in enumerate(
        zip(token_start_frames.tolist(), token_end_frames.tolist(), token_prob.tolist())
    ):
        rel_start = max(int(start_f) - int(global_start_frame), 0)
        rel_end = max(min(int(end_f) - int(global_start_frame), total_frames), rel_start + 1)
        current = best_prob[rel_start:rel_end]
        better = float(prob_val) > current
        if not np.any(better):
            continue
        current_copy = current.copy()
        current_copy[better] = float(prob_val)
        best_prob[rel_start:rel_end] = current_copy
        idx_slice = best_idx[rel_start:rel_end].copy()
        idx_slice[better] = int(token_idx)
        best_idx[rel_start:rel_end] = idx_slice
    valid = best_idx >= 0
    frame_d_pos = np.zeros((total_frames,), dtype=np.float32)
    frame_d_neg = np.zeros((total_frames,), dtype=np.float32)
    frame_margin = np.zeros((total_frames,), dtype=np.float32)
    frame_d_pos[valid] = np.asarray(d_pos, dtype=np.float32)[best_idx[valid]]
    frame_d_neg[valid] = np.asarray(d_neg, dtype=np.float32)[best_idx[valid]]
    frame_margin[valid] = np.asarray(margin, dtype=np.float32)[best_idx[valid]]
    return {
        "d_pos": frame_d_pos,
        "d_neg": frame_d_neg,
        "margin": frame_margin,
        "best_token_index": best_idx,
    }


def scorer_report(
    d_pos: np.ndarray,
    d_neg: np.ndarray,
    margin: np.ndarray,
    gt_mask: np.ndarray,
    frame_gt_mask: np.ndarray,
    token_start_frames: np.ndarray,
    token_end_frames: np.ndarray,
    global_start_frame: int,
    global_end_frame: int,
    hard_bg_ratio: float,
    hard_bg_min_k: int,
    hard_bg_max_k: int,
) -> Dict:
    token_summary = summarize_pos_neg(d_pos, d_neg, margin, gt_mask)
    frame_scores = build_frame_scores(
        token_start_frames=token_start_frames,
        token_end_frames=token_end_frames,
        d_pos=d_pos,
        d_neg=d_neg,
        margin=margin,
        global_start_frame=global_start_frame,
        global_end_frame=global_end_frame,
    )
    frame_summary = summarize_pos_neg(
        frame_scores["d_pos"],
        frame_scores["d_neg"],
        frame_scores["margin"],
        frame_gt_mask,
    )
    margin_rank_pct = rank_percentiles(np.asarray(margin, dtype=np.float32), higher_better=True)
    gt_idx = np.flatnonzero(np.asarray(gt_mask, dtype=bool))
    bg_idx = np.flatnonzero(~np.asarray(gt_mask, dtype=bool))
    hard_bg_idx = choose_hard_bg_indices(
        gt_mask == 0,
        np.asarray(margin, dtype=np.float32),
        ratio=float(hard_bg_ratio),
        min_k=int(hard_bg_min_k),
        max_k=int(hard_bg_max_k),
    )
    gt_margin = np.asarray(margin, dtype=np.float32)[gt_idx]
    bg_margin = np.asarray(margin, dtype=np.float32)[bg_idx]
    hard_bg_margin = np.asarray(margin, dtype=np.float32)[hard_bg_idx]
    return {
        "token": token_summary,
        "frame": frame_summary,
        "gt_margin_tail": event_tail_report(gt_margin),
        "background_margin_tail": event_tail_report(bg_margin),
        "hardest_bg_by_margin": {
            "count": int(hard_bg_idx.size),
            "margin": stats(hard_bg_margin),
            "margin_rank_pct": percentile_summary(margin_rank_pct[hard_bg_idx]),
            "tail_topk_mean": event_tail_report(hard_bg_margin)["topk_mean"],
        },
        "gt_margin_rank_pct": percentile_summary(margin_rank_pct[gt_idx]),
    }


def choose_gt_aware_oracle(candidate_reports: Dict[str, Dict]) -> str:
    names = list(candidate_reports.keys())
    def key_fn(name: str):
        rep = candidate_reports[name]
        return (
            float(rep["token"]["margin"]["p95_gap"]),
            float(rep["token"]["margin"]["separation_gap_mean"]),
            float(rep["token"]["margin"]["auc"]),
        )
    return max(names, key=key_fn)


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

    support_shot_patches, support_shot_intervals = build_support_shot_patches(dataset, csv_path, seg.seg_len, seg.hop_seg)
    support_repr = encode_support_representations(model, support_shot_patches, device)
    support_shot_token_banks = support_repr["shot_token_banks"]
    support_shot_embeddings = np.stack(support_repr["shot_embeddings"], axis=0).astype(np.float32)
    pos_proto = support_repr["pos_proto"].astype(np.float32)

    neg_patch_embeddings = encode_clip_embeddings(model, x_neg, device)
    neg_proto_iters = sample_negative_prototypes(
        neg_patch_embeddings,
        iterations=int(model.hparams.eval.iterations),
        samples_neg=int(model.hparams.eval.samples_neg),
        seed_base=int(seed_base),
    )

    query = extract_query_embeddings(model, seg, device)
    token_windows = np.asarray(query["token_windows"], dtype=np.float32)
    token_flat = token_windows.reshape(-1, token_windows.shape[-1]).astype(np.float32)
    token_start_frames = np.asarray(query["token_start_frames"], dtype=np.int64)
    token_end_frames = np.asarray(query["token_end_frames"], dtype=np.int64)
    frame_sec = float(dataset.features.hop_mel) / float(dataset.features.sr)
    token_start_sec = token_start_frames.astype(np.float64) * frame_sec
    token_end_sec = token_end_frames.astype(np.float64) * frame_sec
    gt_mask = build_gt_union_mask(token_start_sec, token_end_sec, gt_events)

    global_start_frame = int(min(seg.query_window_starts))
    global_end_frame = int(max(seg.query_window_starts) + int(seg.query_window_len))
    frame_time_axis = (global_start_frame + np.arange(global_end_frame - global_start_frame, dtype=np.float32)) * frame_sec
    frame_end_sec = frame_time_axis + frame_sec
    frame_gt_mask = build_gt_union_mask(frame_time_axis, frame_end_sec, gt_events)

    prototype = score_mean_neg(token_flat, pos_proto, neg_proto_iters)
    best_shot = score_with_best_single_shot(token_flat, support_shot_embeddings, neg_proto_iters, geometry="raw_sqeuclidean")
    d_neg_ref = np.asarray(prototype["d_neg"], dtype=np.float32)

    local_match_dpos = local_shot_token_match_distance(
        token_flat,
        support_shot_token_banks,
        topk=int(args.local_topk),
        chunk_size=int(args.chunk_size),
        bank_chunk_size=int(args.bank_chunk_size),
    )
    local_match = {
        "d_pos": local_match_dpos.astype(np.float32),
        "d_neg": d_neg_ref.astype(np.float32),
        "margin": (d_neg_ref - local_match_dpos).astype(np.float32),
    }

    local_oracle_dpos = local_token_oracle_distance(
        token_flat,
        support_shot_token_banks,
        chunk_size=int(args.chunk_size),
        bank_chunk_size=int(args.bank_chunk_size),
    )
    local_oracle = {
        "d_pos": local_oracle_dpos.astype(np.float32),
        "d_neg": d_neg_ref.astype(np.float32),
        "margin": (d_neg_ref - local_oracle_dpos).astype(np.float32),
    }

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
        "best_single_shot": scorer_report(
            best_shot["d_pos"],
            best_shot["d_neg"],
            best_shot["margin"],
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
        "local_matching": scorer_report(
            local_match["d_pos"],
            local_match["d_neg"],
            local_match["margin"],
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
        "local_token_oracle": scorer_report(
            local_oracle["d_pos"],
            local_oracle["d_neg"],
            local_oracle["margin"],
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
    oracle_name = choose_gt_aware_oracle(reports)
    reports["gt_aware_oracle"] = reports[oracle_name]

    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "support_shot_intervals_sec": [[float(a), float(b)] for a, b in support_shot_intervals],
        "support_shot_token_counts": [int(bank.shape[0]) for bank in support_shot_token_banks],
        "oracle_choice": oracle_name,
        "scorers": reports,
    }


def summarize_group(file_reports: Dict[str, Dict], names: Sequence[str], scorer_name: str) -> Dict:
    rows = [file_reports[name]["scorers"][scorer_name] for name in names]
    return {
        "count": len(rows),
        "token_margin_auc": float(np.mean([r["token"]["margin"]["auc"] for r in rows])),
        "frame_margin_auc": float(np.mean([r["frame"]["margin"]["auc"] for r in rows])),
        "margin_gap": float(np.mean([r["token"]["margin"]["separation_gap_mean"] for r in rows])),
        "margin_p95_gap": float(np.mean([r["token"]["margin"]["p95_gap"] for r in rows])),
        "gt_topk_tail": float(np.mean([r["gt_margin_tail"]["topk_mean"] for r in rows])),
        "gt_p95_tail": float(np.mean([r["token"]["margin"]["gt"]["p95"] for r in rows])),
        "hardbg_topk_tail": float(np.mean([r["hardest_bg_by_margin"]["tail_topk_mean"] for r in rows])),
        "hardbg_p95_tail": float(np.mean([r["hardest_bg_by_margin"]["margin"]["p95"] for r in rows])),
        "hardbg_tail_rank": float(np.mean([r["hardest_bg_by_margin"]["margin_rank_pct"]["mean"] for r in rows])),
    }


def summarize_lift(group_summary: Dict[str, Dict], base: str, other: str) -> Dict[str, Dict]:
    out = {}
    for group, vals in group_summary.items():
        out[group] = {
            k: float(vals[other][k] - vals[base][k])
            for k in [
                "token_margin_auc",
                "frame_margin_auc",
                "margin_gap",
                "margin_p95_gap",
                "gt_topk_tail",
                "gt_p95_tail",
                "hardbg_topk_tail",
                "hardbg_p95_tail",
                "hardbg_tail_rank",
            ]
        }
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

    target_groups = {
        "dead_quartet": DEAD_QUARTET,
        "positive_controls": POSITIVE_CONTROLS,
        "regression_controls": REGRESSION_CONTROLS,
    }
    if args.files:
        requested = set(args.files)
        target_groups = {
            group: [name for name in names if name in requested]
            for group, names in target_groups.items()
        }
        target_groups = {group: names for group, names in target_groups.items() if names}

    files = {}
    for names in target_groups.values():
        for name in names:
            idx = lookup[name]
            files[name] = collect_file(model, dataset, dataset.all_csv_files[idx], device, 4000 + int(idx), args)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    scorer_names = ["prototype", "best_single_shot", "local_matching", "local_token_oracle", "gt_aware_oracle"]
    group_summary = {
        group: {scorer: summarize_group(files, names, scorer) for scorer in scorer_names}
        for group, names in target_groups.items()
    }
    oracle_lift_vs_prototype = {
        "best_single_shot": summarize_lift(group_summary, "prototype", "best_single_shot"),
        "local_token_oracle": summarize_lift(group_summary, "prototype", "local_token_oracle"),
        "gt_aware_oracle": summarize_lift(group_summary, "prototype", "gt_aware_oracle"),
        "local_matching": summarize_lift(group_summary, "prototype", "local_matching"),
    }

    out = {
        "config": os.path.abspath(args.config),
        "ckpt_path": os.path.abspath(args.ckpt_path),
        "query_batch_size": int(args.query_batch_size),
        "local_topk": int(args.local_topk),
        "chunk_size": int(args.chunk_size),
        "target_groups": target_groups,
        "files": files,
        "group_summary": group_summary,
        "lift_vs_prototype": oracle_lift_vs_prototype,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(group_summary, indent=2))


if __name__ == "__main__":
    main()
