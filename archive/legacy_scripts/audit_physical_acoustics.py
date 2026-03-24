import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from debug_evidence_eval import build_dataset, build_gt_events_post5, build_segments_debug, load_config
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


def set_frozen_eval_baseline(cfg, dataset):
    cfg.eval_param.query_selection_mode = "all_windows_streaming"
    cfg.eval_param.overlap_aggregation = "max"
    dataset.query_selection_mode = "all_windows_streaming"
    dataset.query_window_cap = int(getattr(cfg.eval_param, "query_window_cap", 5000))
    dataset.eval_param.query_selection_mode = "all_windows_streaming"
    dataset.eval_param.query_window_cap = dataset.query_window_cap
    dataset.eval_param.overlap_aggregation = "max"


def build_index_lookup(dataset) -> Dict[str, str]:
    return {
        os.path.basename(csv_path).replace(".csv", ".wav"): csv_path
        for csv_path in dataset.all_csv_files
    }


def band_slices(num_bins: int) -> Dict[str, slice]:
    a = max(1, num_bins // 3)
    b = max(a + 1, (2 * num_bins) // 3)
    return {
        "low": slice(0, a),
        "mid": slice(a, b),
        "high": slice(b, num_bins),
    }


def to_linear_feature(feat: np.ndarray, feature_suffix: str) -> np.ndarray:
    x = np.asarray(feat, dtype=np.float64)
    if feature_suffix == "logmel":
        return np.exp(np.clip(x, -40.0, 40.0))
    if feature_suffix == "mel":
        return np.maximum(x, 0.0)
    if feature_suffix == "pcen":
        return np.maximum(x, 0.0)
    return x


def build_frame_mask(
    start_frame: int,
    total_frames: int,
    events_sec: Sequence[Tuple[float, float]],
    fps: float,
) -> np.ndarray:
    mask = np.zeros((int(total_frames),), dtype=bool)
    for onset, offset in events_sec:
        s = max(int(np.floor(float(onset) * fps)) - int(start_frame), 0)
        e = min(int(np.ceil(float(offset) * fps)) - int(start_frame), int(total_frames))
        if e > s:
            mask[s:e] = True
    return mask


def pooled_feature_vector(
    feature: np.ndarray,
    onset_sec: float,
    offset_sec: float,
    fps: float,
) -> np.ndarray:
    start = max(int(np.floor(float(onset_sec) * fps)), 0)
    end = min(int(np.ceil(float(offset_sec) * fps)), int(feature.shape[0]))
    if end <= start:
        return np.zeros((feature.shape[1],), dtype=np.float64)
    return np.asarray(feature[start:end], dtype=np.float64).mean(axis=0)


def support_intervals(df_eval: pd.DataFrame, dataset) -> List[Tuple[float, float]]:
    key = dataset.find_positive_label(df_eval)
    q_list = df_eval[key].to_numpy()
    index_sup = np.where(q_list == "POS")[0][: dataset.train_param.n_shot]
    out = []
    for index in index_sup.tolist():
        row = df_eval.iloc[index]
        out.append((float(row["Starttime"]), float(row["Endtime"])))
    return out


def summarize_similarity_matrix(mat: np.ndarray) -> Dict[str, object]:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.size == 0:
        return {
            "matrix_shape": [0, 0],
            "global": stats_summary(arr),
            "per_support_mean": [],
            "per_support_max": [],
            "per_query_mean": [],
        }
    return {
        "matrix_shape": [int(arr.shape[0]), int(arr.shape[1])],
        "global": stats_summary(arr),
        "per_support_mean": [float(v) for v in arr.mean(axis=1)],
        "per_support_max": [float(v) for v in arr.max(axis=1)],
        "per_query_mean": [float(v) for v in arr.mean(axis=0)],
    }


def audit_one_file(dataset, csv_path: str, feature_suffix: str) -> Dict:
    seg = build_segments_debug(
        dataset,
        csv_path,
        disable_freqmask_aug=False,
        max_query_windows=None,
        selection_mode="all_windows_streaming",
        query_window_cap=dataset.query_window_cap,
    )
    audio_path = csv_path.replace(".csv", ".wav")
    df_eval = pd.read_csv(csv_path, header=0, index_col=False)
    gt_events = build_gt_events_post5(df_eval.copy())
    feat = np.asarray(dataset._load_feature_mmap(audio_path, suffix=feature_suffix), dtype=np.float64)
    feat = feat if feat.shape[0] >= feat.shape[1] else feat.T
    feat_lin = to_linear_feature(feat, feature_suffix)

    query_start_frame = int(min(seg.query_window_starts))
    query_feat = feat_lin[query_start_frame:]
    total_frames = int(query_feat.shape[0])
    fps = float(dataset.fps)
    gt_mask = build_frame_mask(query_start_frame, total_frames, gt_events, fps)
    bg_mask = ~gt_mask

    frame_energy = query_feat.sum(axis=1)
    bands = band_slices(query_feat.shape[1])
    band_energy = {
        name: query_feat[:, band].sum(axis=1)
        for name, band in bands.items()
    }
    band_total = np.stack([band_energy["low"], band_energy["mid"], band_energy["high"]], axis=1)
    band_share = band_total / np.maximum(band_total.sum(axis=1, keepdims=True), 1e-12)

    gt_energy = frame_energy[gt_mask]
    bg_energy = frame_energy[bg_mask]
    bg_mean = float(bg_energy.mean()) if bg_energy.size else 0.0
    bg_p75 = float(np.percentile(bg_energy, 75)) if bg_energy.size else 0.0
    bg_p90 = float(np.percentile(bg_energy, 90)) if bg_energy.size else 0.0
    bg_p95 = float(np.percentile(bg_energy, 95)) if bg_energy.size else 0.0
    peak_indices, _ = find_peaks(frame_energy, distance=1)
    gt_peak_mask = np.zeros_like(frame_energy, dtype=bool)
    gt_peak_mask[peak_indices] = True
    gt_peak_mask &= gt_mask
    gt_peak_energies = frame_energy[gt_peak_mask]

    bg_band_share_mean = band_share[bg_mask].mean(axis=0) if np.any(bg_mask) else np.zeros((3,), dtype=np.float64)
    band_div = np.abs(band_share - bg_band_share_mean[None, :]).sum(axis=1)
    bg_band_div_p90 = float(np.percentile(band_div[bg_mask], 90)) if np.any(bg_mask) else 0.0
    effective_mask = gt_mask & (frame_energy > bg_p75) & (band_div > bg_band_div_p90)

    support_events = support_intervals(df_eval, dataset)
    support_vecs = [
        pooled_feature_vector(feat_lin, onset, offset, fps)
        for onset, offset in support_events
    ]
    query_event_vecs = [
        pooled_feature_vector(feat_lin, onset, offset, fps)
        for onset, offset in gt_events
    ]

    sim_mat = np.zeros((len(support_vecs), len(query_event_vecs)), dtype=np.float64)
    for i, s_vec in enumerate(support_vecs):
        for j, q_vec in enumerate(query_event_vecs):
            sim_mat[i, j] = cosine_similarity(s_vec, q_vec)

    support_mean_vec = np.mean(np.stack(support_vecs, axis=0), axis=0) if support_vecs else np.zeros((feat.shape[1],), dtype=np.float64)
    support_mean_to_query = np.asarray(
        [cosine_similarity(support_mean_vec, q_vec) for q_vec in query_event_vecs],
        dtype=np.float64,
    )
    query_internal = []
    for i in range(len(query_event_vecs)):
        for j in range(i + 1, len(query_event_vecs)):
            query_internal.append(cosine_similarity(query_event_vecs[i], query_event_vecs[j]))
    support_internal = []
    for i in range(len(support_vecs)):
        for j in range(i + 1, len(support_vecs)):
            support_internal.append(cosine_similarity(support_vecs[i], support_vecs[j]))

    gt_event_lengths = []
    high_energy_ratio = []
    peak_frame_ratio = []
    effective_frame_ratio = []
    for onset, offset in gt_events:
        s = max(int(np.floor(float(onset) * fps)) - query_start_frame, 0)
        e = min(int(np.ceil(float(offset) * fps)) - query_start_frame, total_frames)
        if e <= s:
            continue
        cur = slice(s, e)
        length = int(e - s)
        gt_event_lengths.append(length / fps)
        high_energy_ratio.append(float(np.mean(frame_energy[cur] > bg_p75)) if length > 0 else 0.0)
        peak_frame_ratio.append(float(np.mean(gt_peak_mask[cur])) if length > 0 else 0.0)
        effective_frame_ratio.append(float(np.mean(effective_mask[cur])) if length > 0 else 0.0)

    band_reports = {}
    for name in ("low", "mid", "high"):
        gt_band = band_energy[name][gt_mask]
        bg_band = band_energy[name][bg_mask]
        band_reports[name] = {
            "gt": stats_summary(gt_band),
            "background": stats_summary(bg_band),
            "contrast_ratio_mean": float(gt_band.mean() / max(bg_band.mean(), 1e-12)) if gt_band.size and bg_band.size else 0.0,
            "contrast_db_mean": float(10.0 * np.log10((gt_band.mean() + 1e-12) / (bg_band.mean() + 1e-12)))
            if gt_band.size and bg_band.size
            else 0.0,
        }

    return {
        "audio_name": seg.audio_name,
        "subset": seg.subset,
        "feature_suffix": feature_suffix,
        "query_region_start_sec": float(query_start_frame / fps),
        "query_region_duration_sec": float(total_frames / fps),
        "gt_event_count": int(len(gt_events)),
        "event_vs_background_energy_contrast": {
            "gt_total_energy": stats_summary(gt_energy),
            "background_total_energy": stats_summary(bg_energy),
            "contrast_ratio_mean": float(gt_energy.mean() / max(bg_mean, 1e-12)) if gt_energy.size and bg_energy.size else 0.0,
            "contrast_db_mean": float(10.0 * np.log10((gt_energy.mean() + 1e-12) / (bg_mean + 1e-12)))
            if gt_energy.size and bg_energy.size
            else 0.0,
            "contrast_ratio_p95": float(np.percentile(gt_energy, 95) / max(bg_p95, 1e-12)) if gt_energy.size and bg_energy.size else 0.0,
            "band_energy_distribution": band_reports,
            "local_peak_energy": stats_summary(gt_peak_energies),
            "peak_to_background_mean_ratio": float(gt_peak_energies.mean() / max(bg_mean, 1e-12)) if gt_peak_energies.size and bg_energy.size else 0.0,
            "peak_to_background_p95_ratio": float(np.percentile(gt_peak_energies, 95) / max(bg_p95, 1e-12))
            if gt_peak_energies.size and bg_energy.size
            else 0.0,
        },
        "support_query_semantic_consistency": {
            "each_support_shot_vs_query_gt": summarize_similarity_matrix(sim_mat),
            "support_mean_vs_query_gt": stats_summary(support_mean_to_query),
            "best_shot_gain_over_support_mean": float(np.max(sim_mat.mean(axis=1)) - support_mean_to_query.mean())
            if sim_mat.size and support_mean_to_query.size
            else 0.0,
            "support_internal_consistency": stats_summary(np.asarray(support_internal, dtype=np.float64)),
            "query_gt_internal_consistency": stats_summary(np.asarray(query_internal, dtype=np.float64)),
        },
        "gt_box_tightness": {
            "gt_duration_sec": stats_summary(np.asarray(gt_event_lengths, dtype=np.float64)),
            "high_energy_frame_ratio": stats_summary(np.asarray(high_energy_ratio, dtype=np.float64)),
            "peak_frame_ratio": stats_summary(np.asarray(peak_frame_ratio, dtype=np.float64)),
            "effective_event_frame_ratio": stats_summary(np.asarray(effective_frame_ratio, dtype=np.float64)),
            "background_energy_thresholds": {
                "p75": bg_p75,
                "p90": bg_p90,
                "p95": bg_p95,
                "band_divergence_p90": bg_band_div_p90,
            },
        },
    }


def group_summary(rows: Sequence[Dict]) -> Dict:
    if not rows:
        return {}
    return {
        "energy_contrast_db_mean": float(np.mean([r["event_vs_background_energy_contrast"]["contrast_db_mean"] for r in rows])),
        "peak_to_bg_p95_ratio_mean": float(np.mean([r["event_vs_background_energy_contrast"]["peak_to_background_p95_ratio"] for r in rows])),
        "support_mean_to_query_mean": float(np.mean([r["support_query_semantic_consistency"]["support_mean_vs_query_gt"]["mean"] for r in rows])),
        "best_shot_gain_mean": float(np.mean([r["support_query_semantic_consistency"]["best_shot_gain_over_support_mean"] for r in rows])),
        "query_internal_consistency_mean": float(np.mean([r["support_query_semantic_consistency"]["query_gt_internal_consistency"]["mean"] for r in rows])),
        "gt_duration_mean_sec": float(np.mean([r["gt_box_tightness"]["gt_duration_sec"]["mean"] for r in rows])),
        "high_energy_ratio_mean": float(np.mean([r["gt_box_tightness"]["high_energy_frame_ratio"]["mean"] for r in rows])),
        "peak_frame_ratio_mean": float(np.mean([r["gt_box_tightness"]["peak_frame_ratio"]["mean"] for r in rows])),
        "effective_frame_ratio_mean": float(np.mean([r["gt_box_tightness"]["effective_event_frame_ratio"]["mean"] for r in rows])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--feature-suffix", default="logmel")
    parser.add_argument("--out", default="physical_acoustic_audit/physical_acoustic_audit.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset = build_dataset(cfg)
    set_frozen_eval_baseline(cfg, dataset)
    lookup = build_index_lookup(dataset)

    files = {}
    for group, names in TARGET_GROUPS.items():
        for name in names:
            csv_path = lookup[name]
            print(f"[physical-audit] {name}", flush=True)
            files[name] = audit_one_file(dataset, csv_path, feature_suffix=str(args.feature_suffix))

    summary = {
        "frozen_eval_baseline": {
            "query_selection_mode": "all_windows_streaming",
            "timeline_mode": "global_grid",
            "overlap_aggregation": "max",
            "feature_suffix": str(args.feature_suffix),
        },
        "target_groups": TARGET_GROUPS,
        "files": files,
        "group_summary": {
            group: group_summary([files[name] for name in names])
            for group, names in TARGET_GROUPS.items()
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved physical acoustic audit to {args.out}")


if __name__ == "__main__":
    main()
