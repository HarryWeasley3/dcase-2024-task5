import argparse
import copy
import json
import os
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from debug_evidence_eval import build_dataset, build_model, load_config as load_eval_config
from finetune_sequence_event import load_config as load_train_config
from src.utils.evaluation import remove_shots_from_ref
from src.utils.sequence_supervision import (
    build_sequence_supervision_plan,
    resize_mask,
    resize_time_first_array,
)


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


def slice_time_region(pcen: np.ndarray, start_frame: int, end_frame: int) -> np.ndarray:
    is_time_first = pcen.shape[0] > pcen.shape[1]
    start_frame = max(int(start_frame), 0)
    end_frame = max(int(end_frame), start_frame)
    if is_time_first:
        return np.array(pcen[start_frame:end_frame, :], dtype=np.float32)
    return np.array(pcen[:, start_frame:end_frame].T, dtype=np.float32)


def compute_mask_stats(model, seq_context: torch.Tensor, seq_mask: torch.Tensor) -> Dict[str, List[float]]:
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
    }


def prepare_rule_cfg(
    base_cfg,
    mode: str,
    context_sec: float,
    short_scale: float,
    min_raw_context_sec: float,
    max_raw_context_sec: float,
    min_background_sec: float,
):
    cfg = copy.deepcopy(base_cfg)
    OmegaConf.set_struct(cfg, False)
    cfg.train_param.sequence_event_loss = True
    cfg.train_param.sequence_event_context_sec = float(context_sec)
    cfg.train_param.sequence_event_context_mode = str(mode)
    cfg.train_param.sequence_event_short_context_scale = float(short_scale)
    cfg.train_param.sequence_event_min_raw_context_sec = float(min_raw_context_sec)
    cfg.train_param.sequence_event_max_raw_context_sec = float(max_raw_context_sec)
    cfg.train_param.sequence_event_min_background_sec = float(min_background_sec)
    return cfg


def build_file_lookup(dataset) -> Dict[str, str]:
    return {
        os.path.basename(csv_path).replace(".csv", ".wav"): csv_path
        for csv_path in dataset.all_csv_files
    }


def analyze_rule(dataset, model, train_cfg, target_files: List[str], device: torch.device) -> Dict:
    fps = float(dataset.fps)
    lookup = build_file_lookup(dataset)
    per_file = {}
    for audio_name in target_files:
        csv_path = lookup[audio_name]
        audio_path = csv_path.replace(".csv", ".wav")
        df_eval = pd.read_csv(csv_path, header=0, index_col=False)
        gt_post5 = remove_shots_from_ref(df_eval.copy(), number_shots=5)
        pos_key = [c for c in gt_post5.columns if "Q" in c][0]
        pos_rows = gt_post5[gt_post5[pos_key] == "POS"]
        feat = np.asarray(dataset._load_feature_mmap(audio_path), dtype=np.float32)
        total_frames = int(feat.shape[0] if feat.shape[0] > feat.shape[1] else feat.shape[1])

        contexts = []
        masks = []
        raw_context_frames = []
        raw_context_sec = []
        event_duration_sec = []
        event_frames_list = []
        per_event = []
        for _, row in pos_rows.iterrows():
            onset = float(row["Starttime"])
            offset = float(row["Endtime"])
            event_start = max(int(np.floor(onset * fps)), 0)
            event_end = min(max(int(np.ceil(offset * fps)), event_start + 1), total_frames)
            plan = build_sequence_supervision_plan(
                event_start=event_start,
                event_end=event_end,
                total_frames=total_frames,
                train_param=train_cfg.train_param,
                fps=fps,
            )
            x = slice_time_region(feat, plan["ctx_start"], plan["ctx_end"])
            if x.shape[0] < int(plan["raw_context_frames"]):
                x = np.pad(x, ((0, int(plan["raw_context_frames"]) - x.shape[0]), (0, 0)))

            mask = np.zeros((int(plan["raw_context_frames"]),), dtype=np.float32)
            rel_start = max(event_start - int(plan["ctx_start"]), 0)
            rel_end = min(event_end - int(plan["ctx_start"]), int(plan["raw_context_frames"]))
            if rel_end > rel_start:
                mask[rel_start:rel_end] = 1.0

            if int(plan["raw_context_frames"]) != int(plan["target_frames"]):
                x = resize_time_first_array(x, int(plan["target_frames"]))
                mask = resize_mask(mask, int(plan["target_frames"]))

            contexts.append(x.astype(np.float32, copy=False))
            masks.append(mask.astype(np.float32, copy=False))
            raw_context_frames.append(int(plan["raw_context_frames"]))
            raw_context_sec.append(float(plan["raw_context_frames"]) / fps)
            event_duration_sec.append(float(event_end - event_start) / fps)
            event_frames_list.append(int(plan["event_frames"]))
            per_event.append(
                {
                    "onset": onset,
                    "offset": offset,
                    "event_frames": int(plan["event_frames"]),
                    "raw_context_frames": int(plan["raw_context_frames"]),
                    "raw_context_sec": float(plan["raw_context_frames"]) / fps,
                    "target_frames": int(plan["target_frames"]),
                }
            )

        if contexts:
            x_tensor = torch.as_tensor(np.stack(contexts, axis=0), dtype=torch.float32, device=device)
            m_tensor = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.float32, device=device)
            mask_stats = compute_mask_stats(model, x_tensor, m_tensor)
        else:
            mask_stats = {
                "seq_token_count": [],
                "event_token_mass": [],
                "background_token_mass": [],
                "event_token_hard_count": [],
                "background_token_hard_count": [],
                "ambiguous_token_ratio": [],
            }

        enough_mass = [float(v >= 2.0) for v in mask_stats["event_token_mass"]]
        enough_hard = [float(v >= 2.0) for v in mask_stats["event_token_hard_count"]]
        per_file[audio_name] = {
            "event_duration_sec": stats_summary(event_duration_sec),
            "event_frames": stats_summary(event_frames_list),
            "raw_context_frames": stats_summary(raw_context_frames),
            "raw_context_sec": stats_summary(raw_context_sec),
            "seq_token_count": stats_summary(mask_stats["seq_token_count"]),
            "event_token_mass": stats_summary(mask_stats["event_token_mass"]),
            "background_token_mass": stats_summary(mask_stats["background_token_mass"]),
            "event_token_hard_count": stats_summary(mask_stats["event_token_hard_count"]),
            "background_token_hard_count": stats_summary(mask_stats["background_token_hard_count"]),
            "ambiguous_token_ratio": stats_summary(mask_stats["ambiguous_token_ratio"]),
            "enough_positive_token_mass_ratio": stats_summary(enough_mass),
            "enough_positive_hard_token_ratio": stats_summary(enough_hard),
            "per_event": per_event,
        }

    group_summary = {}
    for group_name, names in TARGET_GROUPS.items():
        group_summary[group_name] = {}
        for key in [
            "raw_context_frames",
            "raw_context_sec",
            "seq_token_count",
            "event_token_mass",
            "background_token_mass",
            "event_token_hard_count",
            "ambiguous_token_ratio",
            "enough_positive_token_mass_ratio",
            "enough_positive_hard_token_ratio",
        ]:
            group_summary[group_name][key] = stats_summary([per_file[name][key]["mean"] for name in names])
    return {"per_file": per_file, "group_summary": group_summary}


def build_comparison(old_report: Dict, new_report: Dict) -> Dict:
    per_file = {}
    for audio_name in old_report["per_file"].keys():
        before = old_report["per_file"][audio_name]
        after = new_report["per_file"][audio_name]
        per_file[audio_name] = {
            "event_token_mass_mean_before": float(before["event_token_mass"]["mean"]),
            "event_token_mass_mean_after": float(after["event_token_mass"]["mean"]),
            "event_token_mass_mean_delta": float(after["event_token_mass"]["mean"] - before["event_token_mass"]["mean"]),
            "event_token_hard_count_mean_before": float(before["event_token_hard_count"]["mean"]),
            "event_token_hard_count_mean_after": float(after["event_token_hard_count"]["mean"]),
            "event_token_hard_count_mean_delta": float(
                after["event_token_hard_count"]["mean"] - before["event_token_hard_count"]["mean"]
            ),
            "enough_positive_token_mass_ratio_before": float(before["enough_positive_token_mass_ratio"]["mean"]),
            "enough_positive_token_mass_ratio_after": float(after["enough_positive_token_mass_ratio"]["mean"]),
            "enough_positive_token_mass_ratio_delta": float(
                after["enough_positive_token_mass_ratio"]["mean"] - before["enough_positive_token_mass_ratio"]["mean"]
            ),
            "raw_context_frames_mean_before": float(before["raw_context_frames"]["mean"]),
            "raw_context_frames_mean_after": float(after["raw_context_frames"]["mean"]),
            "raw_context_frames_mean_delta": float(after["raw_context_frames"]["mean"] - before["raw_context_frames"]["mean"]),
        }

    group_summary = {}
    for group_name in TARGET_GROUPS.keys():
        before = old_report["group_summary"][group_name]
        after = new_report["group_summary"][group_name]
        group_summary[group_name] = {
            "event_token_mass_mean_before": float(before["event_token_mass"]["mean"]),
            "event_token_mass_mean_after": float(after["event_token_mass"]["mean"]),
            "event_token_mass_mean_delta": float(after["event_token_mass"]["mean"] - before["event_token_mass"]["mean"]),
            "event_token_hard_count_mean_before": float(before["event_token_hard_count"]["mean"]),
            "event_token_hard_count_mean_after": float(after["event_token_hard_count"]["mean"]),
            "event_token_hard_count_mean_delta": float(
                after["event_token_hard_count"]["mean"] - before["event_token_hard_count"]["mean"]
            ),
            "enough_positive_token_mass_ratio_before": float(before["enough_positive_token_mass_ratio"]["mean"]),
            "enough_positive_token_mass_ratio_after": float(after["enough_positive_token_mass_ratio"]["mean"]),
            "enough_positive_token_mass_ratio_delta": float(
                after["enough_positive_token_mass_ratio"]["mean"] - before["enough_positive_token_mass_ratio"]["mean"]
            ),
        }
    return {"per_file": per_file, "group_summary": group_summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--eval-config", default="configs/test.yaml")
    parser.add_argument("--ckpt-path", required=True)
    parser.add_argument("--out", default="duration_aware_audit/duration_aware_supervision.json")
    parser.add_argument("--context-sec", type=float, default=2.0)
    parser.add_argument("--short-context-scale", type=float, default=4.0)
    parser.add_argument("--min-raw-context-sec", type=float, default=0.16)
    parser.add_argument("--max-raw-context-sec", type=float, default=2.0)
    parser.add_argument("--min-background-sec", type=float, default=0.08)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    train_cfg = load_train_config(args.train_config)
    eval_cfg = load_eval_config(args.eval_config)
    eval_cfg.ckpt_path = os.path.abspath(args.ckpt_path)
    dataset = build_dataset(eval_cfg)
    model = build_model(eval_cfg, device)
    model.eval()

    target_files = DEAD_QUARTET + POSITIVE_CONTROLS + REGRESSION_CONTROLS
    fixed_cfg = prepare_rule_cfg(
        train_cfg,
        mode="fixed",
        context_sec=float(args.context_sec),
        short_scale=float(args.short_context_scale),
        min_raw_context_sec=float(args.min_raw_context_sec),
        max_raw_context_sec=float(args.max_raw_context_sec),
        min_background_sec=float(args.min_background_sec),
    )
    duration_cfg = prepare_rule_cfg(
        train_cfg,
        mode="duration_aware_short",
        context_sec=float(args.context_sec),
        short_scale=float(args.short_context_scale),
        min_raw_context_sec=float(args.min_raw_context_sec),
        max_raw_context_sec=float(args.max_raw_context_sec),
        min_background_sec=float(args.min_background_sec),
    )

    fixed_report = analyze_rule(dataset, model, fixed_cfg, target_files, device)
    duration_report = analyze_rule(dataset, model, duration_cfg, target_files, device)
    comparison = build_comparison(fixed_report, duration_report)

    dead_quartet_after = duration_report["group_summary"]["dead_quartet"]["enough_positive_token_mass_ratio"]["mean"]
    out = {
        "rule_old_fixed": {
            "sequence_event_context_mode": "fixed",
            "sequence_event_context_sec": float(args.context_sec),
        },
        "rule_new_duration_aware": {
            "sequence_event_context_mode": "duration_aware_short",
            "sequence_event_context_sec": float(args.context_sec),
            "sequence_event_short_context_scale": float(args.short_context_scale),
            "sequence_event_min_raw_context_sec": float(args.min_raw_context_sec),
            "sequence_event_max_raw_context_sec": float(args.max_raw_context_sec),
            "sequence_event_min_background_sec": float(args.min_background_sec),
            "expected_uncapped_event_token_mass": float(12.0 / max(float(args.short_context_scale), 1e-6)),
        },
        "old_fixed": fixed_report,
        "new_duration_aware": duration_report,
        "comparison": comparison,
        "gate": {
            "criterion": "dead_quartet mean enough_positive_token_mass_ratio > 0.5",
            "dead_quartet_enough_positive_token_mass_ratio_after": float(dead_quartet_after),
            "passed": bool(dead_quartet_after > 0.5),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved audit to {args.out}")


if __name__ == "__main__":
    main()
