import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import librosa
import numpy as np
import pandas as pd

from audit_negative_structure import cosine_to_centroid, max_cosine_to_set
from audit_physical_acoustics import (
    DEAD_QUARTET,
    POSITIVE_CONTROLS,
    REGRESSION_CONTROLS,
    support_intervals,
)
from audit_upstream_geometry import roc_auc, to_builtin
from debug_evidence_eval import build_dataset, build_gt_events_post5, load_config


TARGET_GROUPS = {
    "dead_quartet": DEAD_QUARTET,
    "positive_controls": POSITIVE_CONTROLS,
    "regression_controls": REGRESSION_CONTROLS,
}

FRONTEND_CONFIGS = {
    "logmel_base": {
        "kind": "logmel",
        "sr": 16000,
        "n_fft": 400,
        "win_length": 400,
        "hop_length": 160,
        "n_mels": 128,
        "fmin": 0,
        "fmax": 8000,
    },
    "logmel_hires": {
        "kind": "logmel",
        "sr": 16000,
        "n_fft": 256,
        "win_length": 256,
        "hop_length": 80,
        "n_mels": 128,
        "fmin": 0,
        "fmax": 8000,
    },
    "pcen_hires": {
        "kind": "pcen",
        "sr": 16000,
        "n_fft": 256,
        "win_length": 256,
        "hop_length": 80,
        "n_mels": 128,
        "fmin": 0,
        "fmax": 8000,
    },
}


def stats_summary(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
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


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    return float(np.dot(a, b) / denom)


def load_segment_feature(audio_path: str, interval: Tuple[float, float], cfg: Dict) -> Dict:
    start_sec = max(float(interval[0]), 0.0)
    end_sec = max(float(interval[1]), start_sec + 1e-3)
    duration = float(end_sec - start_sec)
    y, sr = librosa.load(audio_path, sr=int(cfg["sr"]), mono=True, offset=start_sec, duration=duration)
    if y.size == 0:
        y = np.zeros((int(cfg["n_fft"]),), dtype=np.float32)
    if y.shape[0] < int(cfg["n_fft"]):
        pad_width = int(cfg["n_fft"]) - int(y.shape[0])
        y = np.pad(y, (0, pad_width))
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=int(cfg["sr"]),
        n_fft=int(cfg["n_fft"]),
        win_length=int(cfg["win_length"]),
        hop_length=int(cfg["hop_length"]),
        n_mels=int(cfg["n_mels"]),
        fmin=float(cfg["fmin"]),
        fmax=float(cfg["fmax"]),
        power=2.0,
        center=True,
    )
    if str(cfg["kind"]) == "pcen":
        feat = librosa.pcen(mel, sr=int(cfg["sr"]), hop_length=int(cfg["hop_length"])).T.astype(np.float32)
        linear = np.maximum(feat, 0.0).astype(np.float32)
    else:
        feat = np.log(np.maximum(mel, 1e-10)).T.astype(np.float32)
        linear = mel.T.astype(np.float32)
    if feat.shape[0] == 0:
        feat = np.zeros((1, int(cfg["n_mels"])), dtype=np.float32)
        linear = np.zeros((1, int(cfg["n_mels"])), dtype=np.float32)
    return {
        "frames": feat,
        "pooled": feat.mean(axis=0).astype(np.float32),
        "energy": linear.sum(axis=1).astype(np.float32),
        "band_share": band_share(linear),
    }


def band_share(linear: np.ndarray) -> np.ndarray:
    x = np.asarray(linear, dtype=np.float32)
    if x.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    n_bins = int(x.shape[1])
    a = max(1, n_bins // 3)
    b = max(a + 1, (2 * n_bins) // 3)
    low = x[:, :a].sum(axis=1)
    mid = x[:, a:b].sum(axis=1)
    high = x[:, b:].sum(axis=1)
    bands = np.stack([low, mid, high], axis=1)
    return bands / np.maximum(bands.sum(axis=1, keepdims=True), 1e-12)


def score_similarity_auc(gt_vectors: np.ndarray, bg_vectors: np.ndarray, score_mode: str = "gt_centroid") -> Dict:
    gt_vectors = np.asarray(gt_vectors, dtype=np.float32)
    bg_vectors = np.asarray(bg_vectors, dtype=np.float32)
    if gt_vectors.size == 0 or bg_vectors.size == 0:
        return {
            "auc": 0.5,
            "gt_score": stats_summary(np.zeros((0,), dtype=np.float32)),
            "bg_score": stats_summary(np.zeros((0,), dtype=np.float32)),
            "gap_mean": 0.0,
        }
    center = np.concatenate([gt_vectors, bg_vectors], axis=0).mean(axis=0).astype(np.float32)
    if score_mode == "gt_centroid":
        centroid = gt_vectors.mean(axis=0).astype(np.float32)
        gt_score = cosine_to_centroid(gt_vectors, centroid, center=center)
        bg_score = cosine_to_centroid(bg_vectors, centroid, center=center)
    else:
        raise ValueError(f"Unsupported score_mode: {score_mode}")
    labels = np.concatenate([np.ones((gt_score.shape[0],), dtype=bool), np.zeros((bg_score.shape[0],), dtype=bool)], axis=0)
    scores = np.concatenate([gt_score, bg_score], axis=0)
    return {
        "auc": float(roc_auc(labels, scores)),
        "gt_score": stats_summary(gt_score),
        "bg_score": stats_summary(bg_score),
        "gap_mean": float(gt_score.mean() - bg_score.mean()),
    }


def support_similarity_report(
    support_pooled: np.ndarray,
    gt_pooled: np.ndarray,
    bg_pooled: np.ndarray,
) -> Dict:
    support = np.asarray(support_pooled, dtype=np.float32)
    gt = np.asarray(gt_pooled, dtype=np.float32)
    bg = np.asarray(bg_pooled, dtype=np.float32)
    if support.size == 0 or gt.size == 0 or bg.size == 0:
        return {
            "support_mean_to_gt": stats_summary(np.zeros((0,), dtype=np.float32)),
            "support_mean_to_hard_bg": stats_summary(np.zeros((0,), dtype=np.float32)),
            "hard_bg_to_best_gt": stats_summary(np.zeros((0,), dtype=np.float32)),
            "support_mean_gap": 0.0,
            "support_auc": 0.5,
        }
    support_mean = support.mean(axis=0).astype(np.float32)
    center = np.concatenate([gt, bg], axis=0).mean(axis=0).astype(np.float32)
    gt_score = cosine_to_centroid(gt, support_mean, center=center)
    bg_score = cosine_to_centroid(bg, support_mean, center=center)
    hard_bg_to_best_gt = max_cosine_to_set(bg, gt, center=center)
    labels = np.concatenate([np.ones((gt.shape[0],), dtype=bool), np.zeros((bg.shape[0],), dtype=bool)], axis=0)
    scores = np.concatenate([gt_score, bg_score], axis=0)
    return {
        "support_mean_to_gt": stats_summary(gt_score),
        "support_mean_to_hard_bg": stats_summary(bg_score),
        "hard_bg_to_best_gt": stats_summary(hard_bg_to_best_gt),
        "support_mean_gap": float(gt_score.mean() - bg_score.mean()),
        "support_auc": float(roc_auc(labels, scores)),
    }


def energy_band_report(gt_segments: List[Dict], bg_segments: List[Dict]) -> Dict:
    gt_energy = np.concatenate([item["energy"] for item in gt_segments], axis=0) if gt_segments else np.zeros((0,), dtype=np.float32)
    bg_energy = np.concatenate([item["energy"] for item in bg_segments], axis=0) if bg_segments else np.zeros((0,), dtype=np.float32)
    gt_band = np.concatenate([item["band_share"] for item in gt_segments], axis=0) if gt_segments else np.zeros((0, 3), dtype=np.float32)
    bg_band = np.concatenate([item["band_share"] for item in bg_segments], axis=0) if bg_segments else np.zeros((0, 3), dtype=np.float32)
    if gt_energy.size == 0 or bg_energy.size == 0:
        return {
            "energy_contrast_db": 0.0,
            "energy_peak_contrast_db": 0.0,
            "band_share_l1_gap": 0.0,
        }
    gt_mean = float(gt_energy.mean())
    bg_mean = float(bg_energy.mean())
    gt_p95 = float(np.percentile(gt_energy, 95))
    bg_p95 = float(np.percentile(bg_energy, 95))
    gt_band_mean = gt_band.mean(axis=0)
    bg_band_mean = bg_band.mean(axis=0)
    return {
        "energy_contrast_db": float(10.0 * np.log10(max(gt_mean, 1e-12) / max(bg_mean, 1e-12))),
        "energy_peak_contrast_db": float(10.0 * np.log10(max(gt_p95, 1e-12) / max(bg_p95, 1e-12))),
        "band_share_l1_gap": float(np.abs(gt_band_mean - bg_band_mean).sum()),
    }


def audit_one_file(dataset, csv_path: str, hard_rows: List[Dict], frontend_name: str, frontend_cfg: Dict) -> Dict:
    audio_path = csv_path.replace(".csv", ".wav")
    df_eval = pd.read_csv(csv_path, header=0, index_col=False)
    gt_events = build_gt_events_post5(df_eval.copy())
    support_events = support_intervals(df_eval, dataset)

    gt_segments = [load_segment_feature(audio_path, interval, frontend_cfg) for interval in gt_events]
    bg_intervals = [(float(row["start_sec"]), float(row["end_sec"])) for row in hard_rows]
    bg_segments = [load_segment_feature(audio_path, interval, frontend_cfg) for interval in bg_intervals]
    support_segments = [load_segment_feature(audio_path, interval, frontend_cfg) for interval in support_events]

    gt_frames = np.concatenate([item["frames"] for item in gt_segments], axis=0) if gt_segments else np.zeros((0, int(frontend_cfg["n_mels"])), dtype=np.float32)
    bg_frames = np.concatenate([item["frames"] for item in bg_segments], axis=0) if bg_segments else np.zeros((0, int(frontend_cfg["n_mels"])), dtype=np.float32)
    gt_pooled = np.stack([item["pooled"] for item in gt_segments], axis=0) if gt_segments else np.zeros((0, int(frontend_cfg["n_mels"])), dtype=np.float32)
    bg_pooled = np.stack([item["pooled"] for item in bg_segments], axis=0) if bg_segments else np.zeros((0, int(frontend_cfg["n_mels"])), dtype=np.float32)
    support_pooled = np.stack([item["pooled"] for item in support_segments], axis=0) if support_segments else np.zeros((0, int(frontend_cfg["n_mels"])), dtype=np.float32)

    return {
        "frontend": frontend_name,
        "gt_segment_count": int(len(gt_segments)),
        "hard_bg_segment_count": int(len(bg_segments)),
        "support_segment_count": int(len(support_segments)),
        "frame_level_gt_vs_hard_bg": score_similarity_auc(gt_frames, bg_frames, score_mode="gt_centroid"),
        "pooled_level_gt_vs_hard_bg": score_similarity_auc(gt_pooled, bg_pooled, score_mode="gt_centroid"),
        "support_similarity": support_similarity_report(support_pooled, gt_pooled, bg_pooled),
        "energy_band": energy_band_report(gt_segments, bg_segments),
    }


def group_summary(per_file: Dict[str, Dict]) -> Dict[str, Dict]:
    out = {}
    for frontend_name in FRONTEND_CONFIGS.keys():
        frontend_rows = {
            group_name: [
                per_file[audio_name]["frontends"][frontend_name]
                for audio_name in file_names
                if audio_name in per_file
            ]
            for group_name, file_names in TARGET_GROUPS.items()
        }
        out[frontend_name] = {}
        for group_name, rows in frontend_rows.items():
            if not rows:
                continue
            out[frontend_name][group_name] = {
                "frame_auc_mean": float(np.mean([row["frame_level_gt_vs_hard_bg"]["auc"] for row in rows])),
                "frame_gap_mean": float(np.mean([row["frame_level_gt_vs_hard_bg"]["gap_mean"] for row in rows])),
                "pooled_auc_mean": float(np.mean([row["pooled_level_gt_vs_hard_bg"]["auc"] for row in rows])),
                "support_auc_mean": float(np.mean([row["support_similarity"]["support_auc"] for row in rows])),
                "support_gap_mean": float(np.mean([row["support_similarity"]["support_mean_gap"] for row in rows])),
                "hard_bg_to_best_gt_mean": float(np.mean([row["support_similarity"]["hard_bg_to_best_gt"]["mean"] for row in rows])),
                "energy_contrast_db_mean": float(np.mean([row["energy_band"]["energy_contrast_db"] for row in rows])),
                "energy_peak_contrast_db_mean": float(np.mean([row["energy_band"]["energy_peak_contrast_db"] for row in rows])),
                "band_share_l1_gap_mean": float(np.mean([row["energy_band"]["band_share_l1_gap"] for row in rows])),
            }
    # Deltas against base.
    delta = defaultdict(dict)
    for group_name in TARGET_GROUPS.keys():
        base = out.get("logmel_base", {}).get(group_name)
        for frontend_name in ("logmel_hires", "pcen_hires"):
            cur = out.get(frontend_name, {}).get(group_name)
            if base is None or cur is None:
                continue
            delta[group_name][frontend_name] = {
                "delta_frame_auc": float(cur["frame_auc_mean"] - base["frame_auc_mean"]),
                "delta_pooled_auc": float(cur["pooled_auc_mean"] - base["pooled_auc_mean"]),
                "delta_support_auc": float(cur["support_auc_mean"] - base["support_auc_mean"]),
                "delta_energy_peak_contrast_db": float(cur["energy_peak_contrast_db_mean"] - base["energy_peak_contrast_db_mean"]),
            }
    return {"by_frontend": out, "delta_vs_logmel_base": delta}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--hardneg-audit", default="hardneg_falsepositive_audit/hardneg_falsepositive_audit.json")
    parser.add_argument("--hard-k", type=int, default=5)
    parser.add_argument("--out", default="frontend_resolution_audit/frontend_resolution_audit.json")
    args = parser.parse_args()

    with open(args.hardneg_audit, "r") as f:
        hardneg_payload = json.load(f)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cfg = load_config(args.config)
    dataset = build_dataset(cfg)
    csv_lookup = {
        os.path.basename(csv_path).replace(".csv", ".wav"): csv_path
        for csv_path in dataset.all_csv_files
    }

    files = {}
    for group_name, file_names in TARGET_GROUPS.items():
        for audio_name in file_names:
            print(f"[frontend-resolution-audit] {audio_name}", flush=True)
            hard_rows = hardneg_payload["files"][audio_name]["hard_bg_far_topk"][: int(args.hard_k)]
            per_front = {}
            for frontend_name, frontend_cfg in FRONTEND_CONFIGS.items():
                per_front[frontend_name] = audit_one_file(
                    dataset=dataset,
                    csv_path=csv_lookup[audio_name],
                    hard_rows=hard_rows,
                    frontend_name=frontend_name,
                    frontend_cfg=frontend_cfg,
                )
            files[audio_name] = {
                "subset": hardneg_payload["files"][audio_name]["subset"],
                "hard_bg_reference_count": int(len(hard_rows)),
                "hard_bg_reference_ranges": [
                    [float(row["start_sec"]), float(row["end_sec"])]
                    for row in hard_rows
                ],
                "frontends": per_front,
            }

    result = {
        "frontends": FRONTEND_CONFIGS,
        "reference_hardneg_audit": os.path.abspath(args.hardneg_audit),
        "hard_reference_topk": int(args.hard_k),
        "target_groups": TARGET_GROUPS,
        "files": files,
        "group_summary": group_summary(files),
    }
    with open(args.out, "w") as f:
        json.dump(to_builtin(result), f, indent=2)
    print(f"Saved frontend resolution audit to {args.out}", flush=True)


if __name__ == "__main__":
    main()
