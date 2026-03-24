import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from audit_upstream_geometry import (
    DEAD_QUARTET,
    GEOMETRY_GROUPS,
    POSITIVE_CONTROLS,
    REGRESSION_CONTROLS,
    build_gt_union_mask,
    build_index_lookup,
    build_support_shot_patches,
    build_token_frame_spans,
    sample_negative_prototypes,
    score_bundle,
    set_frozen_baseline,
    stats_summary,
    summarize_pos_neg,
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


TARGET_FILES = DEAD_QUARTET + POSITIVE_CONTROLS + REGRESSION_CONTROLS


def pool_clip_pre(model, seq_pre: torch.Tensor) -> torch.Tensor:
    if seq_pre.dim() != 3:
        raise ValueError(f"Expected [B, T, D] sequence tensor, got {tuple(seq_pre.shape)}")
    time_pool = getattr(model.net, "time_pool", None)
    if time_pool is not None:
        return time_pool(seq_pre.transpose(1, 2)).squeeze(-1)
    return seq_pre.mean(dim=1)


def encode_patch_prepost(
    model,
    arr: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        clip_dim = int(model.hparams.features.embedding_dim)
        seq_dim = int(getattr(model.net.proj, "in_features", clip_dim))
        return {
            "clip_pre": np.zeros((0, seq_dim), dtype=np.float32),
            "clip_post": np.zeros((0, clip_dim), dtype=np.float32),
        }
    arr = pad_segments_to_min_len(arr, min_len=16)
    clip_pre_chunks = []
    clip_post_chunks = []
    with torch.no_grad():
        for start in range(0, len(arr), int(batch_size)):
            batch = torch.as_tensor(arr[start : start + int(batch_size)], dtype=torch.float32, device=device)
            seq_pre = model.net(batch, return_sequence=True)
            clip_pre = pool_clip_pre(model, seq_pre)
            clip_post = model._project_sequence_embeddings(seq_pre, int(model.hparams.features.embedding_dim))
            clip_post = pool_clip_pre(model, clip_post)
            clip_pre_chunks.append(clip_pre.detach().cpu().numpy().astype(np.float32))
            clip_post_chunks.append(clip_post.detach().cpu().numpy().astype(np.float32))
    return {
        "clip_pre": np.concatenate(clip_pre_chunks, axis=0),
        "clip_post": np.concatenate(clip_post_chunks, axis=0),
    }


def append_store(store: Dict[str, List[np.ndarray]], key: str, arr: np.ndarray):
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return
    store.setdefault(key, []).append(arr)


def append_file_mean(store: Dict[str, List[float]], key: str, arr: np.ndarray):
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return
    store.setdefault(key, []).append(float(arr.mean()))


def module_param_norm(module: Optional[torch.nn.Module]) -> float:
    if module is None:
        return 0.0
    sq = 0.0
    for param in module.parameters():
        sq += float(param.detach().float().pow(2).sum().item())
    return float(np.sqrt(sq))


def model_param_norms(model) -> Dict[str, float]:
    proj = getattr(model.net, "proj", None)
    backbone = getattr(model.net, "backbone", None)
    out = {
        "net_proj_param_norm": module_param_norm(proj),
    }
    encoder = getattr(backbone, "encoder", None)
    if encoder is not None and hasattr(encoder, "layers") and len(encoder.layers) > 0:
        out["encoder_last_block_param_norm"] = module_param_norm(encoder.layers[-1])
        if len(encoder.layers) > 1:
            out["encoder_second_last_block_param_norm"] = module_param_norm(encoder.layers[-2])
        out["encoder_layer_norm_param_norm"] = module_param_norm(getattr(encoder, "layer_norm", None))
    else:
        out["encoder_last_block_param_norm"] = 0.0
        out["encoder_second_last_block_param_norm"] = 0.0
        out["encoder_layer_norm_param_norm"] = 0.0
    return out


def audit_one_file(
    model,
    dataset,
    csv_path: str,
    device: torch.device,
    seed_base: int,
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

    frame_sec = float(dataset.features.hop_mel) / float(dataset.features.sr)
    patch_stride_frames = int(get_patch_stride_frames(model))
    patch_kernel_frames = int(get_patch_kernel_frames(model))
    gt_events = build_gt_events_post5(pd.read_csv(csv_path, header=0, index_col=False))
    emb_dim = int(model.hparams.features.embedding_dim)

    support_shot_patches, _ = build_support_shot_patches(dataset, csv_path, seg.seg_len, seg.hop_seg)
    if not support_shot_patches:
        raise RuntimeError(f"No support shots reconstructed for {csv_path}")
    stacked_support = np.concatenate(support_shot_patches, axis=0)
    support_feat = encode_patch_prepost(model, stacked_support, device)
    neg_feat = encode_patch_prepost(model, x_neg, device)

    pos_proto_pre = support_feat["clip_pre"].mean(axis=0).astype(np.float32)
    pos_proto_post = support_feat["clip_post"].mean(axis=0).astype(np.float32)
    neg_proto_pre_iters = sample_negative_prototypes(
        neg_feat["clip_pre"],
        iterations=int(model.hparams.eval.iterations),
        samples_neg=int(model.hparams.eval.samples_neg),
        seed_base=int(seed_base),
    )
    neg_proto_post_iters = sample_negative_prototypes(
        neg_feat["clip_post"],
        iterations=int(model.hparams.eval.iterations),
        samples_neg=int(model.hparams.eval.samples_neg),
        seed_base=int(seed_base),
    )

    clip_pre_norms = []
    clip_post_norms = []
    seq_pre_norms = []
    seq_post_norms = []
    gt_token_pre_norms = []
    gt_token_post_norms = []
    bg_token_pre_norms = []
    bg_token_post_norms = []
    token_margin_raw_store = {"mask": [], "d_pos": [], "d_neg": [], "margin": []}
    token_margin_l2_store = {"mask": [], "d_pos": [], "d_neg": [], "margin": []}
    q_batch_size = int(model.hparams.eval.query_batch_size)

    with torch.no_grad():
        for start in range(0, len(seg.query_window_starts), q_batch_size):
            batch_starts = seg.query_window_starts[start : start + q_batch_size]
            x_q, valid_starts = model._load_query_patch_batch(seg.audio_path, batch_starts, seg.seg_len)
            if x_q.shape[0] == 0:
                continue
            x_q = x_q.to(device, non_blocking=True)

            seq_pre_t = model.net(x_q, return_sequence=True)
            clip_pre_t = pool_clip_pre(model, seq_pre_t)
            seq_post_t = model._project_sequence_embeddings(seq_pre_t, emb_dim)
            clip_post_t = pool_clip_pre(model, seq_post_t)

            clip_pre = clip_pre_t.detach().cpu().numpy().astype(np.float32)
            clip_post = clip_post_t.detach().cpu().numpy().astype(np.float32)
            seq_pre = seq_pre_t.detach().cpu().numpy().astype(np.float32)
            seq_post = seq_post_t.detach().cpu().numpy().astype(np.float32)
            valid_starts = np.asarray(valid_starts, dtype=np.int64)

            clip_pre_norms.append(np.linalg.norm(clip_pre.astype(np.float64), axis=-1))
            clip_post_norms.append(np.linalg.norm(clip_post.astype(np.float64), axis=-1))
            seq_pre_flat = seq_pre.reshape(-1, seq_pre.shape[-1]).astype(np.float32)
            seq_post_flat = seq_post.reshape(-1, seq_post.shape[-1]).astype(np.float32)
            seq_pre_norms.append(np.linalg.norm(seq_pre_flat.astype(np.float64), axis=-1))
            seq_post_norms.append(np.linalg.norm(seq_post_flat.astype(np.float64), axis=-1))

            token_start_frames, token_end_frames = build_token_frame_spans(
                valid_starts,
                int(seq_post.shape[1]),
                int(seg.query_window_len),
                patch_stride_frames,
                patch_kernel_frames,
            )
            token_start_sec = token_start_frames.astype(np.float64) * frame_sec
            token_end_sec = token_end_frames.astype(np.float64) * frame_sec
            token_gt_mask = build_gt_union_mask(token_start_sec, token_end_sec, gt_events)
            gt_token_pre_norms.append(np.linalg.norm(seq_pre_flat[token_gt_mask].astype(np.float64), axis=-1))
            gt_token_post_norms.append(np.linalg.norm(seq_post_flat[token_gt_mask].astype(np.float64), axis=-1))
            bg_token_pre_norms.append(np.linalg.norm(seq_pre_flat[~token_gt_mask].astype(np.float64), axis=-1))
            bg_token_post_norms.append(np.linalg.norm(seq_post_flat[~token_gt_mask].astype(np.float64), axis=-1))

            token_raw = score_bundle(seq_post_flat, pos_proto_post, neg_proto_post_iters, geometry="raw_sqeuclidean")
            token_l2 = score_bundle(seq_post_flat, pos_proto_post, neg_proto_post_iters, geometry="l2_sqeuclidean")
            for key, scores in (("raw", token_raw), ("l2", token_l2)):
                store = token_margin_raw_store if key == "raw" else token_margin_l2_store
                store["mask"].append(token_gt_mask.astype(bool))
                store["d_pos"].append(scores["d_pos"])
                store["d_neg"].append(scores["d_neg"])
                store["margin"].append(scores["margin"])

    def finalize_scalar_store(store: Dict[str, List[np.ndarray]]) -> Dict:
        mask = np.concatenate(store["mask"], axis=0) if store["mask"] else np.zeros((0,), dtype=bool)
        d_pos = np.concatenate(store["d_pos"], axis=0) if store["d_pos"] else np.zeros((0,), dtype=np.float32)
        d_neg = np.concatenate(store["d_neg"], axis=0) if store["d_neg"] else np.zeros((0,), dtype=np.float32)
        margin = np.concatenate(store["margin"], axis=0) if store["margin"] else np.zeros((0,), dtype=np.float32)
        return summarize_pos_neg(d_pos, d_neg, margin, mask)

    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "csv_path": csv_path,
        "gt_event_count": int(len(gt_events)),
        "embedding_norms": {
            "clip_pre": stats_summary(np.concatenate(clip_pre_norms, axis=0) if clip_pre_norms else np.zeros((0,), dtype=np.float32)),
            "clip_post": stats_summary(np.concatenate(clip_post_norms, axis=0) if clip_post_norms else np.zeros((0,), dtype=np.float32)),
            "seq_pre": stats_summary(np.concatenate(seq_pre_norms, axis=0) if seq_pre_norms else np.zeros((0,), dtype=np.float32)),
            "seq_post": stats_summary(np.concatenate(seq_post_norms, axis=0) if seq_post_norms else np.zeros((0,), dtype=np.float32)),
            "gt_token_pre": stats_summary(np.concatenate(gt_token_pre_norms, axis=0) if gt_token_pre_norms else np.zeros((0,), dtype=np.float32)),
            "gt_token_post": stats_summary(np.concatenate(gt_token_post_norms, axis=0) if gt_token_post_norms else np.zeros((0,), dtype=np.float32)),
            "background_token_pre": stats_summary(np.concatenate(bg_token_pre_norms, axis=0) if bg_token_pre_norms else np.zeros((0,), dtype=np.float32)),
            "background_token_post": stats_summary(np.concatenate(bg_token_post_norms, axis=0) if bg_token_post_norms else np.zeros((0,), dtype=np.float32)),
            "positive_proto_pre": stats_summary(np.asarray([np.linalg.norm(pos_proto_pre)], dtype=np.float32)),
            "positive_proto_post": stats_summary(np.asarray([np.linalg.norm(pos_proto_post)], dtype=np.float32)),
            "negative_proto_pre_iterations": stats_summary(np.linalg.norm(neg_proto_pre_iters.astype(np.float64), axis=-1)),
            "negative_proto_post_iterations": stats_summary(np.linalg.norm(neg_proto_post_iters.astype(np.float64), axis=-1)),
        },
        "geometry_raw_vs_l2": {
            "token_raw": finalize_scalar_store(token_margin_raw_store),
            "token_l2": finalize_scalar_store(token_margin_l2_store),
        },
        "prototype_scale_terms": {
            "positive_proto_post_norm": float(np.linalg.norm(pos_proto_post)),
            "negative_proto_post_norms": [float(v) for v in np.linalg.norm(neg_proto_post_iters.astype(np.float64), axis=-1).tolist()],
            "positive_proto_pre_norm": float(np.linalg.norm(pos_proto_pre)),
            "negative_proto_pre_norms": [float(v) for v in np.linalg.norm(neg_proto_pre_iters.astype(np.float64), axis=-1).tolist()],
        },
    }


def summarize_checkpoint_files(file_reports: Dict[str, Dict]) -> Dict:
    group_summary = {}
    for group_name, file_names in GEOMETRY_GROUPS.items():
        rows = [file_reports[name] for name in file_names if name in file_reports]
        if not rows:
            continue
        agg_values = defaultdict(list)
        file_means = defaultdict(list)
        raw_token_aucs = []
        l2_token_aucs = []
        for row in rows:
            norms = row["embedding_norms"]
            for key in (
                "clip_pre",
                "clip_post",
                "seq_pre",
                "seq_post",
                "gt_token_pre",
                "gt_token_post",
                "background_token_pre",
                "background_token_post",
                "negative_proto_pre_iterations",
                "negative_proto_post_iterations",
            ):
                append_store(agg_values, key, np.asarray([norms[key]["mean"]], dtype=np.float32))
                append_file_mean(file_means, key, np.asarray([norms[key]["mean"]], dtype=np.float32))
            append_store(agg_values, "positive_proto_pre", np.asarray([norms["positive_proto_pre"]["mean"]], dtype=np.float32))
            append_store(agg_values, "positive_proto_post", np.asarray([norms["positive_proto_post"]["mean"]], dtype=np.float32))
            append_file_mean(file_means, "positive_proto_pre", np.asarray([norms["positive_proto_pre"]["mean"]], dtype=np.float32))
            append_file_mean(file_means, "positive_proto_post", np.asarray([norms["positive_proto_post"]["mean"]], dtype=np.float32))

            geom = row["geometry_raw_vs_l2"]
            raw_token_aucs.append(float(geom["token_raw"]["margin"]["auc"]))
            l2_token_aucs.append(float(geom["token_l2"]["margin"]["auc"]))

        group_summary[group_name] = {
            "count": int(len(rows)),
            "embedding_norms": {
                key: {
                    "file_mean_summary": stats_summary(np.asarray(vals, dtype=np.float32)),
                }
                for key, vals in file_means.items()
            },
            "geometry_auc": {
                "token_raw_margin_auc_mean": float(np.mean(raw_token_aucs)),
                "token_l2_margin_auc_mean": float(np.mean(l2_token_aucs)),
                "token_l2_minus_raw_auc_mean": float(np.mean(np.asarray(l2_token_aucs) - np.asarray(raw_token_aucs))),
            },
        }
    return group_summary


def build_cross_checkpoint_summary(results: Dict[str, Dict]) -> Dict:
    labels = list(results.keys())
    baseline = results.get("baseline", {}).get("files", {})
    out = {
        "per_file_auc_comparison": {},
        "group_delta": {},
    }
    for audio_name in TARGET_FILES:
        file_row = {}
        for label in labels:
            files = results[label]["files"]
            if audio_name not in files:
                continue
            geom = files[audio_name]["geometry_raw_vs_l2"]
            norms = files[audio_name]["embedding_norms"]
            file_row[label] = {
                "token_raw_margin_auc": float(geom["token_raw"]["margin"]["auc"]),
                "token_l2_margin_auc": float(geom["token_l2"]["margin"]["auc"]),
                "clip_pre_norm_mean": float(norms["clip_pre"]["mean"]),
                "clip_post_norm_mean": float(norms["clip_post"]["mean"]),
                "seq_pre_norm_mean": float(norms["seq_pre"]["mean"]),
                "seq_post_norm_mean": float(norms["seq_post"]["mean"]),
                "positive_proto_post_norm": float(norms["positive_proto_post"]["mean"]),
                "negative_proto_post_norm_mean": float(norms["negative_proto_post_iterations"]["mean"]),
            }
        if audio_name in baseline:
            base_row = file_row.get("baseline")
            push_row = file_row.get("pushpull")
            if base_row and push_row:
                file_row["pushpull_vs_baseline"] = {
                    "delta_token_raw_margin_auc": float(push_row["token_raw_margin_auc"] - base_row["token_raw_margin_auc"]),
                    "delta_token_l2_margin_auc": float(push_row["token_l2_margin_auc"] - base_row["token_l2_margin_auc"]),
                    "clip_post_norm_ratio": float(push_row["clip_post_norm_mean"] / max(base_row["clip_post_norm_mean"], 1e-12)),
                    "seq_post_norm_ratio": float(push_row["seq_post_norm_mean"] / max(base_row["seq_post_norm_mean"], 1e-12)),
                    "positive_proto_post_norm_ratio": float(push_row["positive_proto_post_norm"] / max(base_row["positive_proto_post_norm"], 1e-12)),
                    "negative_proto_post_norm_ratio": float(push_row["negative_proto_post_norm_mean"] / max(base_row["negative_proto_post_norm_mean"], 1e-12)),
                }
        out["per_file_auc_comparison"][audio_name] = file_row

    for group_name, files in GEOMETRY_GROUPS.items():
        rows = []
        for name in files:
            row = out["per_file_auc_comparison"].get(name, {})
            if "pushpull_vs_baseline" in row:
                rows.append(row["pushpull_vs_baseline"])
        if not rows:
            continue
        out["group_delta"][group_name] = {
            key: float(np.mean([r[key] for r in rows]))
            for key in rows[0].keys()
        }
    return out


def choose_stabilization_judgement(results: Dict[str, Dict]) -> Dict:
    baseline = results["baseline"]
    pushpull = results["pushpull"]
    summary = {}
    for group_name in GEOMETRY_GROUPS.keys():
        if group_name not in baseline["group_summary"] or group_name not in pushpull["group_summary"]:
            continue
        base_geom = baseline["group_summary"][group_name]["geometry_auc"]
        push_geom = pushpull["group_summary"][group_name]["geometry_auc"]
        summary[group_name] = {
            "pushpull_raw_token_auc": float(push_geom["token_raw_margin_auc_mean"]),
            "pushpull_l2_token_auc": float(push_geom["token_l2_margin_auc_mean"]),
            "baseline_raw_token_auc": float(base_geom["token_raw_margin_auc_mean"]),
            "baseline_l2_token_auc": float(base_geom["token_l2_margin_auc_mean"]),
            "raw_auc_drop_vs_baseline": float(push_geom["token_raw_margin_auc_mean"] - base_geom["token_raw_margin_auc_mean"]),
            "l2_auc_drop_vs_baseline": float(push_geom["token_l2_margin_auc_mean"] - base_geom["token_l2_margin_auc_mean"]),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument(
        "--duration-aware-ckpt",
        default="training_intervention_runs/seq_event_duration_aware_e22_b200/seq_event_duration_aware_e22_b200.ckpt",
    )
    parser.add_argument(
        "--pushpull-ckpt",
        default="training_intervention_runs/seq_event_pushpull_e22_b200/seq_event_pushpull_e22_b200.ckpt",
    )
    parser.add_argument("--out", default="pushpull_scale_audit/pushpull_scale_audit.json")
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--files", nargs="*", default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cfg = load_config(args.config)
    baseline_ckpt = os.path.abspath(cfg.ckpt_path)
    ckpt_map = {
        "baseline": baseline_ckpt,
        "duration_aware": os.path.abspath(args.duration_aware_ckpt),
        "pushpull": os.path.abspath(args.pushpull_ckpt),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_files = list(args.files) if args.files else list(TARGET_FILES)
    result = {
        "frozen_eval_baseline": {
            "query_selection_mode": "all_windows_streaming",
            "timeline_mode": "global_grid",
            "overlap_aggregation": "max",
            "query_batch_size": int(args.query_batch_size),
        },
        "target_groups": GEOMETRY_GROUPS,
        "checkpoints": {},
    }

    for label, ckpt_path in ckpt_map.items():
        cfg = load_config(args.config)
        cfg.ckpt_path = ckpt_path
        dataset = build_dataset(cfg)
        model = build_model(cfg, device)
        set_frozen_baseline(cfg, dataset, model, query_batch_size_override=args.query_batch_size)
        lookup = build_index_lookup(dataset)
        file_reports = {}
        for audio_name in target_files:
            if audio_name not in lookup:
                raise RuntimeError(f"Missing file in dataset index: {audio_name}")
            print(f"[scale-audit] {label} :: {audio_name}", flush=True)
            file_reports[audio_name] = audit_one_file(
                model=model,
                dataset=dataset,
                csv_path=dataset.all_csv_files[lookup[audio_name]],
                device=device,
                seed_base=1234 + lookup[audio_name],
            )
        result["checkpoints"][label] = {
            "ckpt_path": ckpt_path,
            "parameter_norms": model_param_norms(model),
            "files": file_reports,
            "group_summary": summarize_checkpoint_files(file_reports),
        }

    result["cross_checkpoint_summary"] = build_cross_checkpoint_summary(result["checkpoints"])
    result["stabilization_judgement"] = choose_stabilization_judgement(result["checkpoints"])

    with open(args.out, "w") as f:
        json.dump(to_builtin(result), f, indent=2)
    print(f"Saved pushpull scale audit to {args.out}", flush=True)


if __name__ == "__main__":
    main()
