import math
from typing import Dict, Tuple

import numpy as np


def _safe_attr(obj, name: str, default):
    return getattr(obj, name, default)


def sequence_target_frames(train_param, fps: float) -> int:
    context_sec = float(_safe_attr(train_param, "sequence_event_context_sec", 2.0))
    return max(40, int(round(context_sec * float(fps))))


def sequence_context_mode(train_param) -> str:
    return str(_safe_attr(train_param, "sequence_event_context_mode", "fixed"))


def duration_aware_raw_context_frames(
    event_frames: int,
    train_param,
    fps: float,
) -> int:
    event_frames = max(int(event_frames), 1)
    target_frames = sequence_target_frames(train_param, fps)
    mode = sequence_context_mode(train_param)
    if mode == "fixed":
        return int(target_frames)
    if mode != "duration_aware_short":
        raise ValueError(f"Unsupported sequence_event_context_mode: {mode}")

    scale = float(_safe_attr(train_param, "sequence_event_short_context_scale", 4.0))
    min_sec = float(_safe_attr(train_param, "sequence_event_min_raw_context_sec", 0.16))
    max_sec = float(
        _safe_attr(
            train_param,
            "sequence_event_max_raw_context_sec",
            float(target_frames) / float(fps),
        )
    )
    min_bg_sec = float(_safe_attr(train_param, "sequence_event_min_background_sec", 0.08))

    min_frames = max(int(round(min_sec * float(fps))), 1)
    max_frames = max(int(round(max_sec * float(fps))), min_frames)
    min_bg_frames = max(int(round(min_bg_sec * float(fps))), 1)

    requested = max(
        int(math.ceil(float(event_frames) * scale)),
        int(event_frames + min_bg_frames),
        min_frames,
    )
    cap_frames = min(max_frames, int(target_frames))
    requested = min(requested, cap_frames)
    requested = max(requested, min(event_frames + 1, cap_frames))
    return int(requested)


def centered_context_bounds(
    event_start: int,
    event_end: int,
    total_frames: int,
    context_frames: int,
) -> Tuple[int, int]:
    context_frames = max(int(context_frames), 1)
    total_frames = max(int(total_frames), 1)
    event_start = max(int(event_start), 0)
    event_end = min(max(int(event_end), event_start + 1), total_frames)
    center = (event_start + event_end) // 2
    ctx_start = center - context_frames // 2
    ctx_start = min(max(ctx_start, 0), max(total_frames - context_frames, 0))
    ctx_end = min(ctx_start + context_frames, total_frames)
    return int(ctx_start), int(ctx_end)


def resize_time_first_array(arr: np.ndarray, target_frames: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    target_frames = max(int(target_frames), 1)
    if arr.shape[0] == target_frames:
        return arr.astype(np.float32, copy=False)
    if arr.shape[0] <= 1:
        return np.repeat(arr.astype(np.float32, copy=False), target_frames, axis=0)
    src_x = np.linspace(0.0, 1.0, num=int(arr.shape[0]), dtype=np.float32)
    tgt_x = np.linspace(0.0, 1.0, num=target_frames, dtype=np.float32)
    out = np.empty((target_frames, int(arr.shape[1])), dtype=np.float32)
    for feat_idx in range(int(arr.shape[1])):
        out[:, feat_idx] = np.interp(tgt_x, src_x, arr[:, feat_idx]).astype(np.float32)
    return out


def resize_mask(mask: np.ndarray, target_frames: int) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.float32).reshape(-1)
    target_frames = max(int(target_frames), 1)
    if mask.shape[0] == target_frames:
        return mask.astype(np.float32, copy=False)
    if mask.shape[0] <= 1:
        return np.repeat(mask.astype(np.float32, copy=False), target_frames, axis=0)
    src_x = np.linspace(0.0, 1.0, num=int(mask.shape[0]), dtype=np.float32)
    tgt_x = np.linspace(0.0, 1.0, num=target_frames, dtype=np.float32)
    out = np.interp(tgt_x, src_x, mask).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def build_sequence_supervision_plan(
    event_start: int,
    event_end: int,
    total_frames: int,
    train_param,
    fps: float,
) -> Dict[str, int]:
    event_frames = max(int(event_end) - int(event_start), 1)
    raw_context_frames = duration_aware_raw_context_frames(event_frames, train_param, fps)
    ctx_start, ctx_end = centered_context_bounds(
        event_start=int(event_start),
        event_end=int(event_end),
        total_frames=int(total_frames),
        context_frames=int(raw_context_frames),
    )
    return {
        "event_frames": int(event_frames),
        "raw_context_frames": int(raw_context_frames),
        "target_frames": int(sequence_target_frames(train_param, fps)),
        "ctx_start": int(ctx_start),
        "ctx_end": int(ctx_end),
    }
