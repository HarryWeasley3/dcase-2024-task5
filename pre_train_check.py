import json
import os
import random
import sys
from typing import List, Tuple, Optional

import numpy as np
from omegaconf import OmegaConf


def _parse_cli_for_compose():
    config_name = "train.yaml"
    overrides = []
    args = list(sys.argv[1:])
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--config-name" and idx + 1 < len(args):
            config_name = args[idx + 1]
            idx += 2
            continue
        if arg.startswith("--config-name="):
            config_name = arg.split("=", 1)[1]
            idx += 1
            continue
        overrides.append(arg)
        idx += 1
    return config_name, overrides


def _compose_config():
    config_name, overrides = _parse_cli_for_compose()
    # Compose Hydra config in the same way as train.py
    try:
        from hydra import initialize, compose  # type: ignore
        with initialize(config_path="configs", version_base=None):
            cfg = compose(config_name=config_name, overrides=overrides)
    except TypeError:
        # Older Hydra without version_base
        from hydra import initialize, compose  # type: ignore
        with initialize(config_path="configs"):
            cfg = compose(config_name=config_name, overrides=overrides)
    # Avoid HydraConfig interpolation issues by pinning runtime cwd
    if "original_work_dir" in cfg:
        cfg.original_work_dir = os.getcwd()
    OmegaConf.resolve(cfg)
    return OmegaConf.to_container(cfg, resolve=True)


def _infer_primary_encoder_info(model_cfg):
    net_cfg = model_cfg.get("net", {}) or {}
    primary_cfg = net_cfg.get("primary_encoder")

    if primary_cfg is None and "_target_" in net_cfg:
        primary_cfg = net_cfg

    primary_target = "Unknown"
    ckpt_path = None
    if isinstance(primary_cfg, dict):
        primary_target = primary_cfg.get("_target_", "Unknown")
        ckpt_path = primary_cfg.get("checkpoint_path")

    pretrained = bool(ckpt_path) and os.path.exists(str(ckpt_path))
    return primary_target, ckpt_path, pretrained


def _get_feature_suffix(features_cfg) -> str:
    feature_types = features_cfg.get("feature_types", "")
    if not feature_types:
        return ""
    return feature_types.split("@")[0]


def _find_feature_files(base_dirs: List[str], suffix: str) -> List[str]:
    files = []
    if not suffix:
        return files
    for d in base_dirs:
        if not d or not os.path.exists(d):
            continue
        pattern = os.path.join(d, "**", f"*_{suffix}.npy")
        files.extend([p for p in glob_glob(pattern)])
    return sorted(set(files))


def _list_wavs(root_dir: str) -> List[str]:
    wavs = []
    if not root_dir or not os.path.isdir(root_dir):
        return wavs
    for root, _, files in os.walk(root_dir):
        for fname in files:
            if fname.lower().endswith(".wav"):
                wavs.append(os.path.join(root, fname))
    return wavs


def _check_offline_features(path_cfg, features_cfg) -> Tuple[int, List[str]]:
    """Return (missing_count, sample_missing_paths)."""
    use_offline = bool(features_cfg.get("use_offline_features", False))
    offline_dir = features_cfg.get("offline_feat_dir")
    if not use_offline or not offline_dir:
        return 0, []

    split_map = {
        "Training_Set": path_cfg.get("train_dir"),
        "Validation_Set": path_cfg.get("eval_dir"),
        "Test_Set": path_cfg.get("test_dir"),
    }

    missing = []
    total = 0
    for split_name, split_root in split_map.items():
        if not split_root or not os.path.isdir(split_root):
            continue
        wavs = _list_wavs(split_root)
        total += len(wavs)
        for wav_path in wavs:
            rel = os.path.relpath(wav_path, split_root)
            rel = os.path.splitext(rel)[0] + ".npy"
            feat_path = os.path.join(offline_dir, split_name, rel)
            if not os.path.exists(feat_path):
                if len(missing) < 50:
                    missing.append(feat_path)
                else:
                    missing.append("... (more missing files)")
                    return total, missing
    return total, missing


def glob_glob(pattern: str) -> List[str]:
    import glob
    return glob.glob(pattern, recursive=True)


def _sample_and_stats(
    paths: List[str],
    num_samples: int = 3,
    norm_mean: Optional[float] = None,
    norm_std: Optional[float] = None,
) -> List[Tuple[str, Tuple[int, ...], float, float, Optional[float], Optional[float]]]:
    samples = random.sample(paths, min(num_samples, len(paths)))
    stats = []
    for p in samples:
        arr = np.load(p, mmap_mode="r")
        mean = float(arr.mean())
        var = float(arr.var())
        nmean = None
        nvar = None
        if norm_mean is not None and norm_std is not None:
            arr_norm = (arr - norm_mean) / (norm_std + 1e-8)
            nmean = float(arr_norm.mean())
            nvar = float(arr_norm.var())
        stats.append((p, arr.shape, mean, var, nmean, nvar))
    return stats


def _is_normalized(mean: float, var: float) -> bool:
    return abs(mean) <= 0.1 and 0.5 <= var <= 2.0


def _get_stats_path(path_cfg) -> str:
    train_dir = path_cfg.get("train_dir")
    if train_dir:
        return os.path.join(os.path.dirname(train_dir), "norm_stats.json")
    root_dir = path_cfg.get("root_dir")
    if root_dir:
        return os.path.join(root_dir, "Development_Set", "norm_stats.json")
    return ""


def _load_norm_stats(stats_path: str, suffix: str):
    if not stats_path or not os.path.exists(stats_path):
        return None, None
    try:
        with open(stats_path, "r") as f:
            stats = json.load(f)
        entry = stats.get(suffix)
        if not entry:
            return None, None
        return float(entry.get("mean")), float(entry.get("std"))
    except Exception:
        return None, None


def main():
    cfg = _compose_config()

    errors = []

    model_cfg = cfg.get("model", {})
    model_target = model_cfg.get("_target_", "Unknown")
    primary_target, ckpt_path, pretrained = _infer_primary_encoder_info(model_cfg)

    print("Model:", model_target)
    print("Primary Encoder:", primary_target)
    print("Pretrained:", "Yes" if pretrained else "No", f"(checkpoint: {ckpt_path})")

    features_cfg = cfg.get("features", {})
    train_param = cfg.get("train_param", {})
    sr_features = features_cfg.get("sr")
    sr_train = train_param.get("sr")
    if sr_features != 16000:
        errors.append(f"features.sr is {sr_features}, expected 16000")
    if sr_train != 16000:
        errors.append(f"train_param.sr is {sr_train}, expected 16000")

    path_cfg = cfg.get("path", {})
    suffix = _get_feature_suffix(features_cfg)
    apply_global_norm = bool(features_cfg.get("apply_global_norm", False))
    print(f"apply_global_norm: {apply_global_norm}")
    stats_path = _get_stats_path(path_cfg)
    norm_mean, norm_std = None, None
    if apply_global_norm:
        norm_mean, norm_std = _load_norm_stats(stats_path, suffix)
        if norm_mean is None or norm_std is None:
            errors.append(f"Missing normalization stats for '{suffix}' at {stats_path or 'unknown path'}")
        else:
            print(f"Norm stats ({suffix}): mean={norm_mean:.6f} std={norm_std:.6f} (from {stats_path})")
    else:
        print("Global normalization disabled; skipping norm stats check.")

    feature_files = _find_feature_files(
        [path_cfg.get("train_dir"), path_cfg.get("eval_dir")],
        suffix,
    )

    total_wavs, missing_offline = _check_offline_features(path_cfg, features_cfg)
    if total_wavs > 0:
        if missing_offline:
            errors.append(
                f"Offline features missing: {len(missing_offline)} (showing up to 50)."
            )
            for m in missing_offline:
                if m.startswith("..."):
                    print(m)
                else:
                    print(f"Missing: {m}")
        else:
            print(f"Offline features check: {total_wavs} wavs matched with .npy")

    if len(feature_files) < 3:
        errors.append(f"Found only {len(feature_files)} '*_{suffix}.npy' files; expected at least 3.")
    else:
        stats = _sample_and_stats(
            feature_files,
            num_samples=3,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        for p, shape, mean, var, nmean, nvar in stats:
            print(f"Sample: {p}")
            print(f"  raw: shape={shape} mean={mean:.6f} var={var:.6f}")
            if nmean is not None and nvar is not None:
                print(f"  norm: mean={nmean:.6f} var={nvar:.6f}")
                if not _is_normalized(nmean, nvar):
                    errors.append(
                        f"Normalized feature out of range: {p} (mean={nmean:.6f}, var={nvar:.6f})"
                    )

    if errors:
        print("\nConfig Errors:")
        for e in errors:
            print(f"- {e}")
    else:
        print("\nReady to Train")


if __name__ == "__main__":
    main()
