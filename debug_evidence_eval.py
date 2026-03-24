import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("NUMBA_DISABLE_CACHING", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import hydra
import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir

from src.datamodules.components.test_loader_ada_seglen_better_neg_v2 import (
    PrototypeAdaSeglenBetterNegTestSetV2,
    time_2_frame,
)
from src.utils import metrics
from src.utils.evaluation import remove_shots_from_ref, select_events_with_value


DEFAULT_FILES = [
    "file_423_487.wav",  # HB non-zero
    "BUK1_20181013_023504.wav",  # PB near-zero
    "ME1.wav",  # ME zero
    "R4_cleaned recording_13-10-17.wav",  # R4 non-zero
]


@dataclass
class SegmentDebug:
    x_pos: np.ndarray
    x_neg: np.ndarray
    x_query: np.ndarray
    audio_path: str
    strt_index_query: int
    hop_seg: int
    seg_len: int
    query_window_starts: List[int]
    query_window_len: int
    query_base: int
    end_idx_neg: int
    audio_frame_count: int
    branch_info: Dict
    gt_events_post5: List[Tuple[float, float]]
    subset: str
    audio_name: str


def load_config(config_path: str):
    config_dir = os.path.abspath(os.path.dirname(config_path))
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(config_name=config_name)
    return cfg


def build_model(cfg, device: torch.device):
    model = hydra.utils.instantiate(cfg.model)
    ckpt = torch.load(cfg.ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    allowed_missing = ("local_matcher.", "frame_ref_scorer.")
    bad_missing = [k for k in missing if not k.startswith(allowed_missing)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Checkpoint load mismatch. bad_missing={bad_missing}, unexpected={list(unexpected)}"
        )
    model.eval()
    model.to(device)
    return model


def build_dataset(cfg):
    return PrototypeAdaSeglenBetterNegTestSetV2(
        cfg.path,
        cfg.features,
        cfg.train_param,
        cfg.eval_param,
    )


def get_subset_from_csv(csv_path: str) -> str:
    return os.path.basename(os.path.dirname(csv_path))


def get_patch_stride_frames(model) -> int:
    backbone = getattr(model.net, "backbone", None)
    patch_embedding = getattr(backbone, "patch_embedding", None)
    if patch_embedding is None:
        return 1
    stride = getattr(patch_embedding, "stride", None)
    if stride is None:
        return 1
    if isinstance(stride, tuple):
        return int(stride[0])
    return int(stride)


def get_patch_kernel_frames(model) -> int:
    backbone = getattr(model.net, "backbone", None)
    patch_embedding = getattr(backbone, "patch_embedding", None)
    if patch_embedding is None:
        return 1
    kernel = getattr(patch_embedding, "kernel_size", None)
    if kernel is None:
        return 1
    if isinstance(kernel, tuple):
        return int(kernel[0])
    return int(kernel)


def build_gt_events_post5(df_eval: pd.DataFrame) -> List[Tuple[float, float]]:
    gt_post5 = remove_shots_from_ref(df_eval.copy(), number_shots=5)
    pos_key = [c for c in gt_post5.columns if "Q" in c][0]
    gt_events = []
    for _, row in gt_post5.iterrows():
        if row[pos_key] == "POS":
            gt_events.append((float(row["Starttime"]), float(row["Endtime"])))
    return gt_events


def compute_query_window_starts(
    strt_indx_query: int, seg_len: int, hop_seg: int, pcen_len: int, max_samples: int = 5000
) -> Tuple[List[int], int, int]:
    query_base = max(int(strt_indx_query) - seg_len // 2, 0)
    end_idx_neg = pcen_len - 1
    starts = []
    hop_query = 0
    while end_idx_neg - (strt_indx_query + hop_query) > seg_len:
        start = max(int(strt_indx_query + hop_query) - seg_len // 2, 0)
        starts.append(start)
        hop_query += hop_seg
        if len(starts) >= max_samples:
            break
    if end_idx_neg > seg_len:
        starts.append(end_idx_neg - seg_len)
    return starts, query_base, end_idx_neg


def compute_overlap_frames(
    selected_mask: np.ndarray,
    slice_start: int,
    gt_pos_start: List[int],
    gt_pos_end: List[int],
) -> Dict[str, int]:
    overlap_frames = 0
    selected_frames = int(selected_mask.sum())
    for s, e in zip(gt_pos_start, gt_pos_end):
        s_rel = max(s - slice_start, 0)
        e_rel = max(e - slice_start, 0)
        if s_rel >= len(selected_mask):
            continue
        e_rel = min(e_rel, len(selected_mask))
        if e_rel > s_rel:
            overlap_frames += int(selected_mask[s_rel:e_rel].sum())
    return {
        "selected_frames": selected_frames,
        "overlap_positive_frames": overlap_frames,
    }


def build_segments_debug(
    dataset,
    csv_path: str,
    disable_freqmask_aug: bool = False,
    max_query_windows: Optional[int] = None,
    selection_mode: Optional[str] = None,
    query_window_cap: Optional[int] = None,
) -> SegmentDebug:
    audio_path = csv_path.replace("csv", "wav")
    df_eval = pd.read_csv(csv_path, header=0, index_col=False)
    key = dataset.find_positive_label(df_eval)
    q_list = df_eval[key].to_numpy()
    index_sup = np.where(q_list == "POS")[0][: dataset.train_param.n_shot]
    subset = get_subset_from_csv(csv_path)

    pcen = dataset._load_feature_mmap(audio_path)

    start_time_neg, end_time_neg = time_2_frame(df_eval.copy(), dataset.fps, padding=0.0)
    start_times_neg = [int(start_time_neg[index]) for index in index_sup]
    end_times_neg = [int(end_time_neg[index]) for index in index_sup]
    negative_onset_offset = []
    negative_seg_length = []
    start = 0
    for s, e in zip(start_times_neg, end_times_neg):
        end = s
        if end > start:
            negative_onset_offset.append((start, end))
            negative_seg_length.append(end - start)
        start = e

    start_time, end_time = time_2_frame(df_eval.copy(), dataset.fps, padding=0.025)
    difference = [end_time[i] - start_time[i] for i in index_sup]
    max_len = max(difference) if difference else 100

    if max_len < 8:
        seg_len = 8
    elif max_len < dataset.test_seglen_len_lim:
        seg_len = max_len
    elif max_len <= dataset.test_seglen_len_lim * 2:
        seg_len = max_len // 2
    elif max_len < 500:
        seg_len = max_len // 4
    else:
        seg_len = max_len // 8
    hop_seg = max(1, seg_len // dataset.test_hoplen_fenmu)

    labelled_neg_len = int(np.sum([b - a for a, b in negative_onset_offset]))
    neg_min_length = int(np.min(negative_seg_length)) if negative_seg_length else 0
    branch_triggered = labelled_neg_len < 435
    slice_start = int(end_time[index_sup[-1]])
    valid_len = int(pcen.shape[0])
    tail_region_len = max(valid_len - slice_start, 0)

    branch_info = {
        "subset": subset,
        "labelled_neg_len": labelled_neg_len,
        "branch_triggered": branch_triggered,
        "slice_start": slice_start,
        "tail_region_len": tail_region_len,
        "freqmask_true_count": 0,
        "freqmask_true_ratio": 0.0,
        "entered_freqmask": False,
        "neg_overlap_positive_frames": 0,
        "selected_negative_frames": 0,
        "disable_freqmask_aug": disable_freqmask_aug,
    }

    neg_pcen = None
    selected_mask_tail = None
    gt_post5 = remove_shots_from_ref(df_eval.copy(), number_shots=5)
    gt_pos_start_raw, gt_pos_end_raw = time_2_frame(gt_post5.copy(), dataset.fps, padding=0.0)

    if branch_triggered:
        if dataset.eval_param.negative_estimate == "rms":
            index = dataset.negative_onset_offset_estimate(audio_path, start_time, end_time)
        elif dataset.eval_param.negative_estimate == "freq_mask":
            branch_info["entered_freqmask"] = True
            index = dataset.negative_onset_offset_estimate_freq_mask(
                audio_path, key, start_time, end_time, neg_min_length, hop_seg
            )
        else:
            raise ValueError(f"Unsupported negative estimate {dataset.eval_param.negative_estimate}")

        index = np.asarray(index).astype(bool)
        valid_len = min(valid_len, len(index))
        if slice_start < valid_len:
            selected_mask_tail = index[slice_start:valid_len]
            branch_info["freqmask_true_count"] = int(selected_mask_tail.sum())
            if len(selected_mask_tail) > 0:
                branch_info["freqmask_true_ratio"] = float(selected_mask_tail.mean())

            overlap_stats = compute_overlap_frames(
                selected_mask_tail, slice_start, list(gt_pos_start_raw), list(gt_pos_end_raw)
            )
            branch_info["selected_negative_frames"] = overlap_stats["selected_frames"]
            branch_info["neg_overlap_positive_frames"] = overlap_stats["overlap_positive_frames"]

            if (not disable_freqmask_aug) and branch_info["freqmask_true_count"] > 0:
                tail_region = pcen[slice_start:valid_len]
                neg_pcen = tail_region[selected_mask_tail]
                if neg_pcen.shape[0] < 20:
                    neg_pcen = None

    feat_neg = []
    negative_segments_list = []
    for s_neg, e_neg in negative_onset_offset:
        if s_neg < pcen.shape[0] and e_neg <= pcen.shape[0]:
            negative_segments_list.append(pcen[s_neg:e_neg])
    if negative_segments_list:
        negative_segments = np.concatenate(negative_segments_list, axis=0)
    else:
        negative_segments = np.zeros((0, pcen.shape[1]), dtype=np.float32)
    if neg_pcen is not None:
        negative_segments = np.concatenate([negative_segments, neg_pcen], axis=0)

    current_hop = max(1, hop_seg // 2)
    max_samples = 5000
    estimated = negative_segments.shape[0] // current_hop if current_hop > 0 else 0
    if estimated > max_samples:
        current_hop = max(current_hop, negative_segments.shape[0] // max_samples)

    hop_neg = 0
    while negative_segments.shape[0] - hop_neg > seg_len:
        patch_neg = negative_segments[int(hop_neg) : int(hop_neg + seg_len)]
        patch_neg = dataset._normalize(patch_neg.astype(np.float32))
        feat_neg.append(patch_neg)
        if len(feat_neg) >= max_samples:
            break
        hop_neg += current_hop
    if len(feat_neg) == 0 and negative_segments.shape[0] >= seg_len:
        patch_neg = negative_segments[-seg_len:]
        patch_neg = dataset._normalize(patch_neg.astype(np.float32))
        feat_neg.append(patch_neg)

    feat_pos = []
    for index in index_sup:
        str_ind = int(start_time[index])
        end_ind = int(end_time[index])
        pos_region = pcen[str_ind:end_ind]
        if end_ind - str_ind > seg_len:
            shift = 0
            while end_ind - (str_ind + shift) > seg_len:
                rel_start = int(shift)
                patch_pos = pos_region[rel_start : rel_start + seg_len]
                patch_pos = dataset._normalize(patch_pos.astype(np.float32))
                feat_pos.append(patch_pos)
                shift += hop_seg
            patch_pos = pos_region[-seg_len:]
            patch_pos = dataset._normalize(patch_pos.astype(np.float32))
            feat_pos.append(patch_pos)
        else:
            patch_pos = pos_region
            if patch_pos.shape[0] == 0:
                continue
            repeat_num = int(seg_len / patch_pos.shape[0]) + 1
            patch_new = np.tile(patch_pos, (repeat_num, 1))
            patch_pos = patch_new[0:int(seg_len)]
            patch_pos = dataset._normalize(patch_pos.astype(np.float32))
            feat_pos.append(patch_pos)

    strt_indx_query = int(end_time[index_sup[-1]])
    query_base = max(int(strt_indx_query) - seg_len // 2, 0)
    end_idx_neg = int(pcen.shape[0]) - 1
    all_query_window_starts = dataset._build_all_query_window_starts(
        strt_indx_query=int(strt_indx_query),
        end_idx_neg=int(end_idx_neg),
        seg_len=int(seg_len),
        hop_seg=int(hop_seg),
    )
    query_window_starts = dataset._select_query_window_starts(
        all_query_window_starts,
        mode=selection_mode or getattr(dataset, "query_selection_mode", "head_tail_cap"),
        cap=query_window_cap if query_window_cap is not None else getattr(dataset, "query_window_cap", 5000),
    )
    if max_query_windows is not None:
        query_window_starts = query_window_starts[:max_query_windows]
    feat_query = []
    stream_all_query_windows = (
        (selection_mode or getattr(dataset, "query_selection_mode", "head_tail_cap"))
        == "all_windows_streaming"
    )
    if not stream_all_query_windows:
        for start_frame in query_window_starts:
            patch_query = pcen[start_frame : start_frame + seg_len]
            if patch_query.shape[0] < seg_len:
                continue
            patch_query = dataset._normalize(patch_query.astype(np.float32))
            feat_query.append(patch_query)

    def stack_or_empty(lst, sl):
        if not lst:
            return np.zeros((0, int(sl), 128), dtype=np.float32)
        return np.stack(lst).astype(np.float32)

    gt_events_post5 = build_gt_events_post5(df_eval)
    return SegmentDebug(
        x_pos=stack_or_empty(feat_pos, seg_len),
        x_neg=stack_or_empty(feat_neg, seg_len),
        x_query=stack_or_empty(feat_query, seg_len),
        audio_path=audio_path,
        strt_index_query=strt_indx_query,
        hop_seg=hop_seg,
        seg_len=seg_len,
        query_window_starts=query_window_starts,
        query_window_len=seg_len,
        query_base=query_base,
        end_idx_neg=end_idx_neg,
        audio_frame_count=int(pcen.shape[0]),
        branch_info=branch_info,
        gt_events_post5=gt_events_post5,
        subset=subset,
        audio_name=os.path.basename(audio_path),
    )


def pad_segments_to_min_len(arr: np.ndarray, min_len: int = 16) -> np.ndarray:
    if arr.ndim != 3:
        return arr
    cur_len = arr.shape[1]
    if cur_len >= min_len:
        return arr
    pad_width = ((0, 0), (0, min_len - cur_len), (0, 0))
    return np.pad(arr, pad_width, mode="constant")


def compute_event_matches(
    pred_events: List[Tuple[float, float]],
    gt_events: List[Tuple[float, float]],
    min_iou: float = 0.3,
) -> Dict[str, float]:
    if len(gt_events) == 0:
        return {"tp": 0, "fp": len(pred_events), "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if len(pred_events) == 0:
        return {"tp": 0, "fp": 0, "fn": len(gt_events), "precision": 0.0, "recall": 0.0, "f1": 0.0}
    ref = np.array(gt_events, dtype=np.float64).T
    est = np.array(pred_events, dtype=np.float64).T
    matches = metrics.match_events(ref, est, min_iou=min_iou)
    tp = len(matches)
    fp = len(pred_events) - tp
    fn = len(gt_events) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = tp / (tp + 0.5 * (fp + fn)) if tp > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def intervals_from_prob_current(
    prob_final: np.ndarray,
    strt_index_query: int,
    frame_sec: float,
    token_stride_sec_current: float,
    low_threshold: float,
    high_threshold: float,
    min_event_duration: float,
) -> List[Tuple[float, float]]:
    prob_thresh = np.where(prob_final > low_threshold, 1, 0)
    changes = np.convolve(np.array([1, -1]), prob_thresh)
    onset_frames = np.where(changes == 1)[0]
    offset_frames = np.where(changes == -1)[0]
    str_time_query = strt_index_query * frame_sec
    intervals = []
    for on, off in zip(onset_frames, offset_frames):
        onset_time = on * token_stride_sec_current + str_time_query
        offset_time = off * token_stride_sec_current + str_time_query
        if offset_time - onset_time < min_event_duration:
            continue
        max_prob = prob_final[on:off].max() if off > on else 0.0
        if max_prob >= high_threshold:
            intervals.append((float(onset_time), float(offset_time)))
    return intervals


def intervals_from_prob_time_axis(
    prob_final: np.ndarray,
    time_axis: List[float],
    offset_span_sec: float,
    low_threshold: float,
    high_threshold: float,
    min_event_duration: float,
) -> List[Tuple[float, float]]:
    prob_thresh = np.where(prob_final > low_threshold, 1, 0)
    changes = np.convolve(np.array([1, -1]), prob_thresh)
    onset_idx = np.where(changes == 1)[0]
    offset_idx = np.where(changes == -1)[0]
    intervals = []
    for on, off in zip(onset_idx, offset_idx):
        if on >= len(time_axis):
            continue
        off_idx = min(max(off - 1, on), len(time_axis) - 1)
        onset_time = time_axis[on]
        offset_time = time_axis[off_idx] + offset_span_sec
        if offset_time - onset_time < min_event_duration:
            continue
        max_prob = prob_final[on:off].max() if off > on else 0.0
        if max_prob >= high_threshold:
            intervals.append((float(onset_time), float(offset_time)))
    return intervals


def flatten_mapping_preview(
    query_window_starts: List[int],
    token_count: int,
    strt_index_query: int,
    frame_sec: float,
    current_token_stride_sec: float,
    patch_stride_frames: int,
    preview_n: int = 20,
) -> List[Dict]:
    rows = []
    flat_total = len(query_window_starts) * token_count
    for flat_idx in range(min(preview_n, flat_total)):
        window_idx = flat_idx // token_count
        token_idx = flat_idx % token_count
        current_time = strt_index_query * frame_sec + flat_idx * current_token_stride_sec
        reconstructed_time = (query_window_starts[window_idx] + token_idx * patch_stride_frames) * frame_sec
        rows.append(
            {
                "flat_idx": int(flat_idx),
                "window_idx": int(window_idx),
                "token_idx": int(token_idx),
                "current_time_sec": float(current_time),
                "reconstructed_time_sec": float(reconstructed_time),
            }
        )
    return rows


def split_prob_near_gt(
    prob_pos_all: np.ndarray,
    reconstructed_times: np.ndarray,
    gt_events: List[Tuple[float, float]],
) -> Dict[str, Dict[str, float]]:
    if len(prob_pos_all) == 0:
        zero_stats = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        return {"near_gt": zero_stats, "background": zero_stats}
    near_mask = np.zeros(len(prob_pos_all), dtype=bool)
    for start, end in gt_events:
        near_mask |= (reconstructed_times >= start) & (reconstructed_times <= end)

    def stats(arr):
        if arr.size == 0:
            return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        return {
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
        }

    return {
        "near_gt": stats(prob_pos_all[near_mask]),
        "background": stats(prob_pos_all[~near_mask]),
    }


def run_single_file_analysis(
    model,
    dataset,
    csv_path: str,
    device: torch.device,
    ab_mode: str = "baseline",
    max_query_windows: Optional[int] = None,
    selection_mode: Optional[str] = None,
    query_window_cap: Optional[int] = None,
    query_batch_size_override: Optional[int] = None,
) -> Dict:
    disable_freqmask_aug = ab_mode == "ab2_neg_isolation"
    seg = build_segments_debug(
        dataset,
        csv_path,
        disable_freqmask_aug=disable_freqmask_aug,
        max_query_windows=max_query_windows,
        selection_mode=selection_mode,
        query_window_cap=query_window_cap,
    )
    seg.x_pos = pad_segments_to_min_len(seg.x_pos, min_len=16)
    seg.x_neg = pad_segments_to_min_len(seg.x_neg, min_len=16)
    seg.x_query = pad_segments_to_min_len(seg.x_query, min_len=16)
    stream_all_query_windows = (
        (selection_mode or getattr(dataset, "query_selection_mode", "head_tail_cap"))
        == "all_windows_streaming"
    )
    if seg.x_pos.shape[0] == 0 or seg.x_neg.shape[0] == 0:
        raise RuntimeError(f"Empty support/negative/query set for {csv_path}")
    if (not stream_all_query_windows) and seg.x_query.shape[0] == 0:
        raise RuntimeError(f"Empty support/negative/query set for {csv_path}")

    frame_sec = float(dataset.features.hop_mel) / float(dataset.features.sr)
    patch_stride_frames = get_patch_stride_frames(model)
    patch_kernel_frames = get_patch_kernel_frames(model)
    patch_stride_sec = patch_stride_frames * frame_sec
    current_token_stride_sec = model.net.get_token_time_stride_sec(
        dataset.features.hop_mel, dataset.features.sr
    )
    q_batch_size = (
        int(query_batch_size_override)
        if query_batch_size_override is not None
        else int(model.hparams.eval.query_batch_size)
    )

    with torch.no_grad():
        x_pos_t = torch.as_tensor(seg.x_pos, dtype=torch.float32, device=device)
        pos_feat = model.net(x_pos_t).detach().cpu()
        pos_proto = pos_feat.mean(dim=0)

        x_neg_t = torch.as_tensor(seg.x_neg, dtype=torch.float32, device=device)
        samples_neg = min(int(model.hparams.eval.samples_neg), x_neg_t.shape[0])
        torch.manual_seed(1234)
        neg_indices = torch.randperm(x_neg_t.shape[0], device=device)[:samples_neg]
        neg_feat = model.net(x_neg_t[neg_indices]).detach().cpu()
        proto_neg = neg_feat.mean(dim=0)

        prob_chunks = []
        dist_pos_chunks = []
        dist_neg_chunks = []
        token_lengths = []
        first_query_seq_shape = None
        if stream_all_query_windows:
            q_iterator = range(0, len(seg.query_window_starts), q_batch_size)
        else:
            q_iterator = range(0, seg.x_query.shape[0], q_batch_size)

        for start in q_iterator:
            if stream_all_query_windows:
                batch_starts = seg.query_window_starts[start : start + q_batch_size]
                x_q, valid_starts = model._load_query_patch_batch(
                    seg.audio_path,
                    batch_starts,
                    seg.seg_len,
                )
                if x_q.shape[0] == 0:
                    continue
                x_q = x_q.to(device, non_blocking=True)
            else:
                x_q = torch.as_tensor(
                    seg.x_query[start : start + q_batch_size],
                    dtype=torch.float32,
                    device=device,
                )
            x_query_seq = model.net(x_q, return_sequence=True)
            if first_query_seq_shape is None:
                first_query_seq_shape = tuple(x_query_seq.shape)
            if x_query_seq.shape[-1] != pos_proto.shape[0] and hasattr(model.net, "proj"):
                x_query_seq = model.net.proj(x_query_seq)
            x_query_seq = x_query_seq.detach().cpu()
            token_lengths.extend([int(x_query_seq.shape[1])] * x_query_seq.shape[0])

            proto = torch.stack([pos_proto, proto_neg]).squeeze(0)
            dists = ((x_query_seq.unsqueeze(2) - proto.unsqueeze(0).unsqueeze(0)) ** 2).sum(-1)
            prob = torch.softmax(-dists, dim=2)
            prob_chunks.append(prob[:, :, 0].numpy())
            dist_pos_chunks.append(dists[:, :, 0].numpy())
            dist_neg_chunks.append(dists[:, :, 1].numpy())

    prob_mtx = np.concatenate(prob_chunks, axis=0)
    dists_pos = np.concatenate(dist_pos_chunks, axis=0)
    dists_neg = np.concatenate(dist_neg_chunks, axis=0)
    prob_flat = prob_mtx.reshape(-1).copy()
    if model.hparams.eval.median_filter_size > 1:
        prob_flat = model._median_filter_1d(prob_flat, int(model.hparams.eval.median_filter_size))

    token_count = int(prob_mtx.shape[1])
    mapping_rows = flatten_mapping_preview(
        seg.query_window_starts,
        token_count,
        seg.strt_index_query,
        frame_sec,
        current_token_stride_sec,
        patch_stride_frames,
        preview_n=20,
    )
    reconstructed_times = np.array([row["reconstructed_time_sec"] for row in flatten_mapping_preview(
        seg.query_window_starts,
        token_count,
        seg.strt_index_query,
        frame_sec,
        current_token_stride_sec,
        patch_stride_frames,
        preview_n=len(seg.query_window_starts) * token_count,
    )], dtype=np.float64)
    reconstructed_diffs = np.diff(reconstructed_times) if len(reconstructed_times) > 1 else np.array([], dtype=np.float64)
    reconstructed_monotonic = bool(
        len(reconstructed_diffs) == 0 or np.all(reconstructed_diffs >= -1e-9)
    )
    max_time_reversal = float(reconstructed_diffs.min()) if len(reconstructed_diffs) > 0 else 0.0

    global_grid_prob, global_grid_times, global_grid_debug = model._project_probs_to_global_grid(
        prob_mtx,
        query_window_starts=np.asarray(seg.query_window_starts, dtype=np.int64),
        query_window_len_frames=int(seg.query_window_len),
        patch_stride_frames=int(patch_stride_frames),
        patch_kernel_frames=int(patch_kernel_frames),
        frame_sec=float(frame_sec),
    )
    if model.hparams.eval.median_filter_size > 1:
        global_grid_prob = model._median_filter_1d(global_grid_prob, int(model.hparams.eval.median_filter_size))
    global_grid_diffs = np.diff(global_grid_times) if len(global_grid_times) > 1 else np.array([], dtype=np.float64)
    global_grid_monotonic = bool(
        len(global_grid_diffs) == 0 or np.all(global_grid_diffs >= -1e-9)
    )
    global_grid_min_diff = float(global_grid_diffs.min()) if len(global_grid_diffs) > 0 else 0.0
    current_times = (
        seg.strt_index_query * frame_sec
        + np.arange(len(prob_flat), dtype=np.float64) * current_token_stride_sec
    )

    current_intervals = intervals_from_prob_current(
        prob_flat,
        seg.strt_index_query,
        frame_sec,
        current_token_stride_sec,
        float(model.hparams.eval.low_threshold),
        float(model.hparams.eval.high_threshold),
        float(model.hparams.eval.min_event_duration),
    )

    reconstructed_intervals = intervals_from_prob_time_axis(
        prob_flat,
        reconstructed_times.tolist(),
        patch_stride_sec,
        float(model.hparams.eval.low_threshold),
        float(model.hparams.eval.high_threshold),
        float(model.hparams.eval.min_event_duration),
    )
    global_grid_intervals = intervals_from_prob_time_axis(
        global_grid_prob,
        global_grid_times.tolist(),
        frame_sec,
        float(model.hparams.eval.low_threshold),
        float(model.hparams.eval.high_threshold),
        float(model.hparams.eval.min_event_duration),
    )

    if ab_mode in {"baseline", "ab2_neg_isolation"}:
        intervals = current_intervals
        selected_axis = current_times
        selected_axis_kind = "legacy"
        selected_monotonic = True
        selected_min_diff = float(current_token_stride_sec)
        selected_prob = prob_flat
    elif ab_mode in {"reconstructed", "ab1_timeline_only"}:
        intervals = reconstructed_intervals
        selected_axis = reconstructed_times
        selected_axis_kind = "reconstructed"
        selected_monotonic = reconstructed_monotonic
        selected_min_diff = max_time_reversal
        selected_prob = prob_flat
    elif ab_mode == "global_grid":
        intervals = global_grid_intervals
        selected_axis = global_grid_times
        selected_axis_kind = "global_grid"
        selected_monotonic = global_grid_monotonic
        selected_min_diff = global_grid_min_diff
        selected_prob = global_grid_prob
    else:
        raise ValueError(f"Unsupported ab_mode: {ab_mode}")

    gt_match = compute_event_matches(intervals, seg.gt_events_post5, min_iou=0.3)
    current_match = compute_event_matches(current_intervals, seg.gt_events_post5, min_iou=0.3)
    near_bg_stats = split_prob_near_gt(np.asarray(selected_prob), np.asarray(selected_axis), seg.gt_events_post5)

    result = {
        "mode": ab_mode,
        "subset": seg.subset,
        "audio_name": seg.audio_name,
        "x_query_shape": list(seg.x_query.shape),
        "x_pos_shape": list(seg.x_pos.shape),
        "x_neg_shape": list(seg.x_neg.shape),
        "x_query_seq_shape_first_batch": list(first_query_seq_shape) if first_query_seq_shape is not None else [],
        "query_patch_len_frames": int(seg.seg_len),
        "query_patch_len_sec": float(seg.seg_len * frame_sec),
        "query_hop_frames": int(seg.hop_seg),
        "query_hop_sec": float(seg.hop_seg * frame_sec),
        "token_count_per_window": int(token_count),
        "patch_stride_frames": int(patch_stride_frames),
        "patch_kernel_frames": int(patch_kernel_frames),
        "patch_stride_sec": float(patch_stride_sec),
        "current_token_stride_sec": float(current_token_stride_sec),
        "strt_index_query_frames": int(seg.strt_index_query),
        "str_time_query_sec": float(seg.strt_index_query * frame_sec),
        "audio_duration_sec": float(seg.audio_frame_count * frame_sec),
        "prob_pos_shape_before_flatten": list(prob_mtx.shape),
        "prob_final_length": int(len(selected_prob)),
        "flat_index_preview": mapping_rows,
        "reconstructed_time_axis_monotonic": reconstructed_monotonic,
        "reconstructed_time_axis_min_diff_sec": max_time_reversal,
        "global_grid_time_axis_monotonic": global_grid_monotonic,
        "global_grid_time_axis_min_diff_sec": global_grid_min_diff,
        "global_grid_debug": global_grid_debug,
        "selected_time_axis_kind": selected_axis_kind,
        "selected_time_axis_monotonic": selected_monotonic,
        "selected_time_axis_min_diff_sec": float(selected_min_diff),
        "current_onset_offset_preview": current_intervals[:5],
        "selected_onset_offset_preview": intervals[:5],
        "gt_events_post5_preview": seg.gt_events_post5[:5],
        "gt_event_count_post5": len(seg.gt_events_post5),
        "current_logic_match": current_match,
        "selected_logic_match": gt_match,
        "branch_info": seg.branch_info,
        "distance_stats": {
            "pos_min": float(dists_pos.min()),
            "pos_max": float(dists_pos.max()),
            "pos_mean": float(dists_pos.mean()),
            "pos_std": float(dists_pos.std()),
            "neg_min": float(dists_neg.min()),
            "neg_max": float(dists_neg.max()),
            "neg_mean": float(dists_neg.mean()),
            "neg_std": float(dists_neg.std()),
        },
        "prob_stats": {
            "min": float(prob_mtx.min()),
            "max": float(prob_mtx.max()),
            "mean": float(prob_mtx.mean()),
            "std": float(prob_mtx.std()),
        },
        "prob_near_gt_vs_bg": near_bg_stats,
    }
    return result


def summarize_negative_branch(dataset) -> Dict:
    per_file = []
    subset_counter = defaultdict(lambda: {"files": 0, "triggered": 0, "avg_true_ratio_sum": 0.0, "triggered_files": []})
    for csv_path in dataset.all_csv_files:
        seg = build_segments_debug(dataset, csv_path, disable_freqmask_aug=False)
        info = seg.branch_info.copy()
        info["audio_name"] = seg.audio_name
        per_file.append(info)
        subset = seg.subset
        subset_counter[subset]["files"] += 1
        if info["branch_triggered"]:
            subset_counter[subset]["triggered"] += 1
            subset_counter[subset]["avg_true_ratio_sum"] += info["freqmask_true_ratio"]
            subset_counter[subset]["triggered_files"].append(
                {
                    "audio_name": seg.audio_name,
                    "true_ratio": info["freqmask_true_ratio"],
                    "overlap_positive_frames": info["neg_overlap_positive_frames"],
                    "selected_negative_frames": info["selected_negative_frames"],
                }
            )

    subset_summary = {}
    for subset, data in subset_counter.items():
        avg_true_ratio = (
            data["avg_true_ratio_sum"] / data["triggered"] if data["triggered"] > 0 else 0.0
        )
        suspicious = sorted(
            data["triggered_files"],
            key=lambda x: (x["overlap_positive_frames"], x["true_ratio"]),
            reverse=True,
        )
        subset_summary[subset] = {
            "file_count": data["files"],
            "triggered_count": data["triggered"],
            "avg_true_ratio": avg_true_ratio,
            "most_suspicious": suspicious[:5],
        }
    return {"per_file": per_file, "subset_summary": subset_summary}


def print_result(result: Dict):
    print("=" * 100)
    print(f"[{result['mode']}] {result['subset']} / {result['audio_name']}")
    print("=" * 100)
    print(f"X_query.shape = {tuple(result['x_query_shape'])}")
    print(f"x_query_seq.shape(first batch) = {tuple(result['x_query_seq_shape_first_batch'])}")
    print(
        f"query patch len = {result['query_patch_len_frames']} frames ({result['query_patch_len_sec']:.3f}s), "
        f"hop = {result['query_hop_frames']} frames ({result['query_hop_sec']:.3f}s)"
    )
    print(
        f"token_count={result['token_count_per_window']}, current_token_stride_sec={result['current_token_stride_sec']:.4f}, "
        f"patch_stride_sec={result['patch_stride_sec']:.4f}, strt_index_query={result['strt_index_query_frames']}, "
        f"str_time_query={result['str_time_query_sec']:.3f}s"
    )
    print(f"prob_pos shape before flatten = {tuple(result['prob_pos_shape_before_flatten'])}")
    print(f"prob_final length = {result['prob_final_length']}")
    print(
        f"selected timeline = {result['selected_time_axis_kind']}, "
        f"monotonic={result['selected_time_axis_monotonic']}, "
        f"min_diff={result['selected_time_axis_min_diff_sec']:.6f}s"
    )
    print("Flat index preview:")
    for row in result["flat_index_preview"]:
        print(
            f"  flat={row['flat_idx']:>3d} -> window={row['window_idx']:>3d}, token={row['token_idx']:>2d}, "
            f"current={row['current_time_sec']:.4f}s, reconstructed={row['reconstructed_time_sec']:.4f}s"
        )
    print(f"Current onset/offset preview: {result['current_onset_offset_preview']}")
    if result["mode"] != "baseline":
        print(f"Selected onset/offset preview: {result['selected_onset_offset_preview']}")
    print(f"GT preview: {result['gt_events_post5_preview']}")
    print(f"Current match: {result['current_logic_match']}")
    print(f"Selected match: {result['selected_logic_match']}")
    print(f"Distance stats: {json.dumps(result['distance_stats'], indent=2)}")
    print(f"Prob stats: {json.dumps(result['prob_stats'], indent=2)}")
    print(f"Prob near GT vs background: {json.dumps(result['prob_near_gt_vs_bg'], indent=2)}")
    print(f"Negative branch info: {json.dumps(result['branch_info'], indent=2)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES)
    parser.add_argument("--out-dir", default="debug_evidence_out")
    parser.add_argument("--run-ablation", action="store_true")
    parser.add_argument("--max-query-windows", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Checkpoint: {cfg.ckpt_path}")

    dataset = build_dataset(cfg)
    model = build_model(cfg, device)

    csv_lookup = {
        os.path.basename(csv_path).replace(".csv", ".wav"): csv_path
        for csv_path in dataset.all_csv_files
    }
    selected_csvs = []
    for fname in args.files:
        if fname not in csv_lookup:
            raise FileNotFoundError(f"{fname} not found in dataset")
        selected_csvs.append(csv_lookup[fname])

    all_results = {"baseline": [], "ab1_timeline_only": [], "ab2_neg_isolation": []}

    for csv_path in selected_csvs:
        baseline = run_single_file_analysis(
            model,
            dataset,
            csv_path,
            device,
            ab_mode="baseline",
            max_query_windows=args.max_query_windows,
        )
        print_result(baseline)
        all_results["baseline"].append(baseline)

        if args.run_ablation:
            ab1 = run_single_file_analysis(
                model,
                dataset,
                csv_path,
                device,
                ab_mode="ab1_timeline_only",
                max_query_windows=args.max_query_windows,
            )
            print_result(ab1)
            all_results["ab1_timeline_only"].append(ab1)

            ab2 = run_single_file_analysis(
                model,
                dataset,
                csv_path,
                device,
                ab_mode="ab2_neg_isolation",
                max_query_windows=args.max_query_windows,
            )
            print_result(ab2)
            all_results["ab2_neg_isolation"].append(ab2)

    neg_summary = summarize_negative_branch(dataset)
    all_results["negative_branch_summary"] = neg_summary

    print("=" * 100)
    print("Subset negative-branch summary")
    print("=" * 100)
    print(json.dumps(neg_summary["subset_summary"], indent=2))

    out_path = os.path.join(args.out_dir, "evidence_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved summary to {out_path}")


if __name__ == "__main__":
    main()
