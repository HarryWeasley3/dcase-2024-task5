import argparse
import json
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from debug_evidence_eval import build_dataset as build_eval_dataset
from debug_evidence_eval import load_config as load_eval_config
from finetune_sequence_event import load_config as load_train_config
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

TARGET_GROUPS = {
    "dead_quartet": DEAD_QUARTET,
    "positive_controls": POSITIVE_CONTROLS,
    "regression_controls": REGRESSION_CONTROLS,
}


def stats_summary(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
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


def load_state_dict(path: str):
    ckpt = torch.load(path, map_location="cpu")
    return ckpt["state_dict"] if "state_dict" in ckpt else ckpt


def move_batch_to_device(batch, device):
    out = []
    for item in batch:
        if torch.is_tensor(item):
            out.append(item.to(device))
        else:
            out.append(item)
    return tuple(out)


def build_group_name(name: str) -> str:
    if name.startswith("net.proj."):
        return "net.proj"
    if name.startswith("net.backbone.encoder.layers."):
        layer_idx = name.split("net.backbone.encoder.layers.")[1].split(".")[0]
        return f"backbone.encoder.layers.{layer_idx}"
    if name.startswith("net.backbone.encoder.layer_norm") or name.startswith("net.backbone.layer_norm"):
        return "backbone.layer_norm"
    return "other_trainable"


def group_grad_norms(model) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = defaultdict(lambda: {"sum_sq": 0.0, "param_count": 0, "elem_count": 0})
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        grad = param.grad.detach()
        grad_sq = float(torch.sum(grad * grad).item())
        if grad_sq <= 0.0:
            continue
        group = build_group_name(name)
        out[group]["sum_sq"] += grad_sq
        out[group]["param_count"] += 1
        out[group]["elem_count"] += int(param.numel())
    for group, row in out.items():
        row["grad_norm"] = float(np.sqrt(row.pop("sum_sq")))
    return dict(out)


def merge_group_norms(rows: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    agg: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        for group, info in row.items():
            agg[group].append(float(info["grad_norm"]))
    return {group: stats_summary(vals) for group, vals in agg.items()}


def prepare_train_cfg(
    config_path: str,
    context_sec: float,
    margin: float,
    loss_weight: float,
    num_workers: int,
):
    cfg = load_train_config(config_path)
    OmegaConf.set_struct(cfg, False)
    cfg.train_param.negative_train_contrast = False
    cfg.train_param.sequence_event_loss = True
    cfg.train_param.sequence_event_context_sec = float(context_sec)
    cfg.train_param.sequence_event_margin = float(margin)
    cfg.train_param.sequence_event_loss_weight = float(loss_weight)
    cfg.datamodule.num_workers = int(num_workers)
    cfg.datamodule.pin_memory = False
    cfg.datamodule.persistent_workers = False
    return cfg


def instantiate_model(cfg, ckpt_path: str, device: torch.device):
    model = hydra.utils.instantiate(cfg.model)
    model.load_state_dict(load_state_dict(ckpt_path), strict=True)
    model.to(device)
    return model


def compute_mask_stats(model, seq_context, seq_mask):
    seq_embeddings = model.net(seq_context, return_sequence=True)
    resized_mask = seq_mask.float()
    if resized_mask.shape[1] != seq_embeddings.shape[1]:
        resized_mask = F.interpolate(
            resized_mask.unsqueeze(1),
            size=seq_embeddings.shape[1],
            mode="linear",
            align_corners=False,
        ).squeeze(1)
    resized_mask = resized_mask.clamp(0.0, 1.0)
    ambiguous = (resized_mask > 0.05) & (resized_mask < 0.95)
    return {
        "seq_token_count": [int(seq_embeddings.shape[1])] * int(seq_embeddings.shape[0]),
        "event_token_mass": [float(v) for v in resized_mask.sum(dim=1).detach().cpu().tolist()],
        "background_token_mass": [float(v) for v in (1.0 - resized_mask).sum(dim=1).detach().cpu().tolist()],
        "event_token_hard_count": [int(v) for v in (resized_mask >= 0.5).sum(dim=1).detach().cpu().tolist()],
        "background_token_hard_count": [int(v) for v in (resized_mask < 0.5).sum(dim=1).detach().cpu().tolist()],
        "ambiguous_token_ratio": [float(v) for v in ambiguous.float().mean(dim=1).detach().cpu().tolist()],
        "ambiguous_token_count": [int(v) for v in ambiguous.sum(dim=1).detach().cpu().tolist()],
    }


def compute_losses(model, batch):
    x, y, _, seq_context, seq_mask = model._unpack_train_batch(batch)
    x_out = model.forward(x)
    from src.utils.loss import prototypical_loss

    base_loss, base_acc, _ = prototypical_loss(x_out, y, model.hparams.train.n_shot)
    seq_loss, seq_stats = model._compute_sequence_event_loss(x_out, y, seq_context, seq_mask)
    return base_loss, base_acc, seq_loss, seq_stats


def extend_list_store(store: Dict[str, List[float]], payload: Dict[str, List[float]]):
    for key, values in payload.items():
        store[key].extend(values)


def audit_gradients_and_masks(
    cfg,
    init_ckpt: str,
    tuned_ckpt: str,
    device: torch.device,
    batches: int,
) -> Dict:
    datamodule = hydra.utils.instantiate(cfg.datamodule)
    loader = datamodule.train_dataloader()
    model = instantiate_model(cfg, init_ckpt, device)
    model.train()

    weight = float(cfg.train_param.sequence_event_loss_weight)
    loss_values = {"base_loss": [], "seq_loss": [], "weighted_seq_share": [], "base_acc": [], "seq_gap_mean": []}
    mask_store: Dict[str, List[float]] = defaultdict(list)
    grad_rows_base = []
    grad_rows_seq = []
    grad_rows_total = []
    seq_participating_params = set()

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= int(batches):
            break
        batch = move_batch_to_device(batch, device)

        model.zero_grad(set_to_none=True)
        base_loss, base_acc, seq_loss, seq_stats = compute_losses(model, batch)
        total_loss = base_loss + weight * seq_loss
        loss_values["base_loss"].append(float(base_loss.detach().cpu().item()))
        loss_values["seq_loss"].append(float(seq_loss.detach().cpu().item()))
        loss_values["weighted_seq_share"].append(
            float((weight * seq_loss.detach()).cpu().item() / max(total_loss.detach().cpu().item(), 1e-12))
        )
        loss_values["base_acc"].append(float(base_acc.detach().cpu().item()))
        loss_values["seq_gap_mean"].append(float(seq_stats["gap_mean"]))

        x, y, _, seq_context, seq_mask = model._unpack_train_batch(batch)
        extend_list_store(mask_store, compute_mask_stats(model, seq_context, seq_mask))

        model.zero_grad(set_to_none=True)
        base_loss_only, _, _, _ = compute_losses(model, batch)
        base_loss_only.backward()
        grad_rows_base.append(group_grad_norms(model))

        model.zero_grad(set_to_none=True)
        _, _, seq_loss_only, _ = compute_losses(model, batch)
        (weight * seq_loss_only).backward()
        current_seq_grads = group_grad_norms(model)
        grad_rows_seq.append(current_seq_grads)
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None and float(torch.sum(param.grad * param.grad).item()) > 0.0:
                seq_participating_params.add(name)

        model.zero_grad(set_to_none=True)
        total_loss_only = compute_losses(model, batch)[0] + weight * compute_losses(model, batch)[2]
        total_loss_only.backward()
        grad_rows_total.append(group_grad_norms(model))

    init_state = load_state_dict(init_ckpt)
    tuned_state = load_state_dict(tuned_ckpt)
    update_by_group: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        init_tensor = init_state[name].detach().cpu().float()
        tuned_tensor = tuned_state[name].detach().cpu().float()
        delta = tuned_tensor - init_tensor
        group = build_group_name(name)
        update_by_group[group].append((float(torch.norm(delta).item()), float(torch.norm(init_tensor).item())))

    update_report = {}
    for group, pairs in update_by_group.items():
        delta_norm = float(np.sqrt(np.sum([d * d for d, _ in pairs])))
        base_norm = float(np.sqrt(np.sum([b * b for _, b in pairs])))
        update_report[group] = {
            "param_tensor_count": int(len(pairs)),
            "delta_norm": delta_norm,
            "base_norm": base_norm,
            "relative_update_norm": float(delta_norm / max(base_norm, 1e-12)),
        }

    return {
        "loss_scale": {k: stats_summary(v) for k, v in loss_values.items()},
        "gradient_norms": {
            "base_only": merge_group_norms(grad_rows_base),
            "weighted_sequence_only": merge_group_norms(grad_rows_seq),
            "total_loss": merge_group_norms(grad_rows_total),
        },
        "sequence_loss_participating_parameters": sorted(seq_participating_params),
        "sequence_loss_participating_groups": sorted({build_group_name(name) for name in seq_participating_params}),
        "parameter_update_audit": update_report,
        "training_mask_supervision": {k: stats_summary(v) for k, v in mask_store.items()},
    }


def target_file_mask_quality(
    eval_cfg_path: str,
    train_cfg,
    init_ckpt: str,
    device: torch.device,
) -> Dict:
    cfg = load_eval_config(eval_cfg_path)
    dataset = build_eval_dataset(cfg)
    lookup = {
        os.path.basename(csv_path).replace(".csv", ".wav"): csv_path
        for csv_path in dataset.all_csv_files
    }
    model = instantiate_model(train_cfg, init_ckpt, device)
    model.eval()
    fps = float(dataset.fps)
    context_frames = int(round(float(train_cfg.train_param.sequence_event_context_sec) * fps))
    out = {}

    for name in DEAD_QUARTET + POSITIVE_CONTROLS + REGRESSION_CONTROLS:
        csv_path = lookup[name]
        df_eval = pd.read_csv(csv_path, header=0, index_col=False)
        gt_post5 = df_eval.copy()
        key = [c for c in gt_post5.columns if "Q" in c][0]
        pos_rows = np.where(gt_post5[key].to_numpy() == "POS")[0][5:]
        feat = np.asarray(dataset._load_feature_mmap(csv_path.replace(".csv", ".wav")), dtype=np.float32)
        event_stats = []
        contexts = []
        masks = []
        for idx in pos_rows.tolist():
            row = gt_post5.iloc[idx]
            onset = float(row["Starttime"])
            offset = float(row["Endtime"])
            event_start = max(int(np.floor(onset * fps)), 0)
            event_end = min(max(int(np.ceil(offset * fps)), event_start + 1), int(feat.shape[0]))
            center = (event_start + event_end) // 2
            ctx_start = center - context_frames // 2
            ctx_start = min(max(ctx_start, 0), max(int(feat.shape[0]) - context_frames, 0))
            ctx_end = min(ctx_start + context_frames, int(feat.shape[0]))
            cur = feat[ctx_start:ctx_end]
            if cur.shape[0] < context_frames:
                cur = np.pad(cur, ((0, context_frames - cur.shape[0]), (0, 0)))
            mask = np.zeros((context_frames,), dtype=np.float32)
            rel_start = max(event_start - ctx_start, 0)
            rel_end = min(event_end - ctx_start, context_frames)
            if rel_end > rel_start:
                mask[rel_start:rel_end] = 1.0
            contexts.append(cur.astype(np.float32))
            masks.append(mask)
            event_stats.append(float((event_end - event_start) / fps))

        if contexts:
            x = torch.as_tensor(np.stack(contexts, axis=0), dtype=torch.float32, device=device)
            m = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.float32, device=device)
            mask_stats = compute_mask_stats(model, x, m)
            out[name] = {
                "event_duration_sec": stats_summary(event_stats),
                **{k: stats_summary(v) for k, v in mask_stats.items()},
            }
        else:
            out[name] = {
                "event_duration_sec": stats_summary([]),
                "seq_token_count": stats_summary([]),
                "event_token_mass": stats_summary([]),
                "background_token_mass": stats_summary([]),
                "event_token_hard_count": stats_summary([]),
                "background_token_hard_count": stats_summary([]),
                "ambiguous_token_ratio": stats_summary([]),
                "ambiguous_token_count": stats_summary([]),
            }

    group_summary = {}
    for group, names in TARGET_GROUPS.items():
        group_summary[group] = {
            key: stats_summary([out[name][key]["mean"] for name in names])
            for key in [
                "seq_token_count",
                "event_token_mass",
                "background_token_mass",
                "event_token_hard_count",
                "background_token_hard_count",
                "ambiguous_token_ratio",
                "ambiguous_token_count",
            ]
        }
    return {"per_file": out, "group_summary": group_summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--eval-config", default="configs/test.yaml")
    parser.add_argument("--init-ckpt", required=True)
    parser.add_argument("--tuned-ckpt", required=True)
    parser.add_argument("--out", default="sequence_loss_diagnostics/sequence_loss_diagnostics.json")
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--context-sec", type=float, default=2.0)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--loss-weight", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    train_cfg = prepare_train_cfg(
        args.train_config,
        context_sec=float(args.context_sec),
        margin=float(args.margin),
        loss_weight=float(args.loss_weight),
        num_workers=int(args.num_workers),
    )

    gradient_report = audit_gradients_and_masks(
        train_cfg,
        init_ckpt=os.path.abspath(args.init_ckpt),
        tuned_ckpt=os.path.abspath(args.tuned_ckpt),
        device=device,
        batches=int(args.batches),
    )
    target_mask_report = target_file_mask_quality(
        eval_cfg_path=args.eval_config,
        train_cfg=train_cfg,
        init_ckpt=os.path.abspath(args.init_ckpt),
        device=device,
    )

    out = {
        "sequence_event_config": {
            "context_sec": float(args.context_sec),
            "margin": float(args.margin),
            "loss_weight": float(args.loss_weight),
            "batches": int(args.batches),
        },
        "gradient_and_update_audit": gradient_report,
        "target_file_mask_quality": target_mask_report,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved sequence loss diagnostics to {args.out}")


if __name__ == "__main__":
    main()
