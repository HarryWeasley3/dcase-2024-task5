import sys

sys.path.append("/vol/research/dcase2022/project/t5_open_source/DCASE_2022_Task_5")
from email.mime import audio
from re import L
from typing import Any, Dict, List, Optional, Tuple
import glob
import os

import numpy as np
import pandas as pd
from sqlalchemy import over
import torch
from pytorch_lightning import LightningModule
from torchmetrics import MaxMetric
from torchmetrics.classification.accuracy import Accuracy
from tqdm import tqdm
import librosa
import pandas as pd
import wandb
from scipy.signal import chirp, find_peaks, peak_widths, peak_prominences
import torch.nn.functional as F

from src.datamodules.components.batch_sampler import *
from src.datamodules.components.Datagenerator import *
from src.models.components.frame_ref_scorer import MinimalFrameReferenceScorer
from src.models.components.local_matcher import MinimalLocalMatcher
from src.models.components.simple_dense_net import SimpleDenseNet
import pickle

# Jinhua: pinpoint the dir of eval meta
import os
_FOLDER_PATH_ = os.path.dirname(__file__)

def save_pickle(obj, fname):
    print("Save pickle at " + fname)
    with open(fname, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(fname):
    print("Load pickle at " + fname)
    with open(fname, "rb") as f:
        res = pickle.load(f)
    return res


class PrototypeModule(LightningModule):
    """Example of LightningModule for MNIST classification.

    A LightningModule organizes your PyTorch code into 5 sections:
        - Computations (init).
        - Train loop (training_step)
        - Validation loop (validation_step)
        - Test loop (test_step)
        - Optimizers (configure_optimizers)

    Read the docs:
        https://pytorch-lightning.readthedocs.io/en/latest/common/lightning_module.html
    """

    def __init__(
        self,
        net: torch.nn.Module,
        train: dict = {},
        path: dict = {},
        eval: dict = {},
        features: dict = {},
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # it also ensures init params will be stored in ckpt.
        # NOTE: ignore the instantiated `net` (contains tensors and large state)
        # to avoid deepcopy issues with PyTorch Lightning hparams.
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.net = net
        # wandb.init()
        import torch.nn as nn

        # 【内存优化】Use Python lists instead of numpy arrays to avoid np.append memory fragmentation
        self.name_arr = []
        self.onset_arr = []
        self.offset_arr = []
        self.max_len_arr = []
        # for logging best so far validation accuracy
        self.val_acc_best = MaxMetric()
        self.fps = features.sr / features.hop_mel
        self.result = {}
        self.negative_result = {}
        self._eval_mmap_cache = {}
        self._eval_norm_stats = None
        self._audio_duration_lookup = None
        self._logged_primary_gradients = False

        # Data structure: {threshold: {"name_list": [...], "onset_list": [...], "offset_list": [...]}}
        self.onset_offset = {}
        local_rank = int(
            getattr(train, "local_matcher_rank", getattr(eval, "local_matcher_rank", 64))
        )
        local_topk = int(
            getattr(train, "local_matcher_topk", getattr(eval, "local_matcher_topk", 4))
        )
        self.local_matcher = MinimalLocalMatcher(
            embedding_dim=int(features.embedding_dim),
            rank=local_rank,
            default_topk=local_topk,
        )
        frame_ref_rank = int(
            getattr(train, "frame_ref_rank", getattr(eval, "frame_ref_rank", 64))
        )
        self.frame_ref_scorer = MinimalFrameReferenceScorer(
            embedding_dim=int(features.embedding_dim),
            rank=frame_ref_rank,
        )

    def load_state_dict(self, state_dict, strict: bool = True):
        if strict:
            state_dict = dict(state_dict)
            remapped = {}
            for key, value in list(state_dict.items()):
                if key.startswith("net.backbone."):
                    remapped_key = key.replace("net.backbone.", "net.primary_encoder.backbone.", 1)
                    remapped.setdefault(remapped_key, value)
                elif key.startswith("net.proj."):
                    remapped_key = key.replace("net.proj.", "net.primary_encoder.proj.", 1)
                    remapped.setdefault(remapped_key, value)
                elif key.startswith("net.time_pool."):
                    remapped_key = key.replace("net.time_pool.", "net.primary_encoder.time_pool.", 1)
                    remapped.setdefault(remapped_key, value)
            for remapped_key, value in remapped.items():
                if remapped_key not in state_dict:
                    state_dict[remapped_key] = value
            current_state = super().state_dict()
            for key in list(state_dict.keys()):
                if key in current_state:
                    continue
                if key.startswith("net.backbone."):
                    remapped_key = key.replace("net.backbone.", "net.primary_encoder.backbone.", 1)
                    if remapped_key in current_state:
                        del state_dict[key]
                elif key.startswith("net.proj."):
                    remapped_key = key.replace("net.proj.", "net.primary_encoder.proj.", 1)
                    if remapped_key in current_state:
                        del state_dict[key]
                elif key.startswith("net.time_pool."):
                    remapped_key = key.replace("net.time_pool.", "net.primary_encoder.time_pool.", 1)
                    if remapped_key in current_state:
                        del state_dict[key]
            for key, value in current_state.items():
                if key.startswith("frame_ref_scorer.") and key not in state_dict:
                    state_dict[key] = value
        return super().load_state_dict(state_dict, strict=strict)

    def _is_backbone_parameter_name(self, name: str) -> bool:
        if name.startswith("net.primary_encoder.backbone."):
            primary_encoder = getattr(self.net, "primary_encoder", self.net)
            return bool(getattr(primary_encoder, "uses_backbone_lr", True))
        if name.startswith("net.backbone."):
            return bool(getattr(self.net, "uses_backbone_lr", True))
        return False

    def _primary_encoder_gradient_stats(self):
        primary_encoder = getattr(self.net, "primary_encoder", self.net)
        prefix = "net.primary_encoder."
        candidates = ["backbone", "gru", "proj"]
        gradient_stats = []
        for block_name in candidates:
            target_prefix = prefix + block_name + "."
            for name, param in self.named_parameters():
                if not name.startswith(target_prefix):
                    continue
                if param.grad is None:
                    gradient_stats.append((block_name, name, None))
                else:
                    gradient_stats.append((block_name, name, float(param.grad.detach().norm().item())))
                break
        if not gradient_stats and primary_encoder is self.net:
            for name, param in self.named_parameters():
                if name.startswith("net.") and param.grad is not None:
                    gradient_stats.append(("primary", name, float(param.grad.detach().norm().item())))
                    break
        return gradient_stats

    def forward(self, x: torch.Tensor):
        # with torch.no_grad():
        # x = self.net(x)
        # return self.post_net(x)
        return self.net(x)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        """Keep test batches on CPU to avoid moving whole audio episode tensors to GPU at once.

        Training/validation keep the default Lightning behavior.
        """
        if self.trainer is not None and self.trainer.testing:
            return batch
        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    def _clear_datamodule_runtime_caches(self, split=None):
        datamodule = getattr(self.trainer, "datamodule", None)
        if datamodule is None:
            return
        clear_fn = getattr(datamodule, "clear_runtime_caches", None)
        if callable(clear_fn):
            clear_fn(split=split)

    def _load_audio_duration_lookup(self) -> Dict[str, float]:
        if self._audio_duration_lookup is not None:
            return self._audio_duration_lookup

        lookup: Dict[str, float] = {}
        metadata_csv = os.path.join(_FOLDER_PATH_, "eval_meta", "subset_meta.csv")
        if os.path.exists(metadata_csv):
            try:
                meta_table = pd.read_csv(metadata_csv, sep="\t")
                for row in meta_table.itertuples(index=False):
                    filename = str(getattr(row, "filename", ""))
                    duration = getattr(row, "duration", None)
                    if not filename:
                        continue
                    try:
                        duration = float(duration)
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(duration) or duration <= 0:
                        continue
                    lookup[filename] = duration
                    if filename.endswith(".csv"):
                        lookup[filename[:-4] + ".wav"] = duration
            except Exception as exc:
                print(f"[WARN] Failed to load evaluation durations from {metadata_csv}: {exc}")
        self._audio_duration_lookup = lookup
        return self._audio_duration_lookup

    def _get_audio_duration_sec(self, audio_name, audio_path=None) -> Optional[float]:
        lookup = self._load_audio_duration_lookup()
        candidates = []
        if audio_name:
            candidates.extend(
                [
                    os.path.basename(str(audio_name)),
                    os.path.basename(str(audio_name)).replace(".wav", ".csv"),
                ]
            )
        if audio_path:
            candidates.extend(
                [
                    os.path.basename(str(audio_path)),
                    os.path.basename(str(audio_path)).replace(".wav", ".csv"),
                ]
            )
        for key in candidates:
            normalized_keys = {
                key,
                key.replace(" ", "_"),
                key.replace("_", " "),
            }
            for normalized_key in normalized_keys:
                if normalized_key in lookup:
                    return float(lookup[normalized_key])
        if audio_path and os.path.exists(audio_path):
            try:
                duration = float(librosa.get_duration(filename=audio_path, sr=None))
                if np.isfinite(duration) and duration > 0:
                    return duration
            except Exception:
                pass
        return None

    def _sanitize_interval_pairs(
        self,
        audio_name,
        onset_values,
        offset_values,
        audio_path=None,
        merge_tolerance_sec=1e-7,
        eps=1e-8,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        onset_arr = np.asarray(onset_values, dtype=np.float64).reshape(-1)
        offset_arr = np.asarray(offset_values, dtype=np.float64).reshape(-1)
        raw_count = int(min(len(onset_arr), len(offset_arr)))
        duration_sec = self._get_audio_duration_sec(audio_name, audio_path=audio_path)
        stats: Dict[str, Any] = {
            "audio_name": os.path.basename(str(audio_name)),
            "audio_duration_sec": float(duration_sec) if duration_sec is not None else None,
            "raw_count": raw_count,
            "clipped_count": 0,
            "dropped_invalid_count": 0,
            "dropped_nonfinite_count": 0,
            "merged_count": 0,
            "clean_count": 0,
        }
        if raw_count == 0:
            return (
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                stats,
            )

        cleaned_pairs = []
        for onset, offset in zip(onset_arr[:raw_count], offset_arr[:raw_count]):
            if not np.isfinite(onset) or not np.isfinite(offset):
                stats["dropped_nonfinite_count"] += 1
                continue

            clipped_onset = max(float(onset), 0.0)
            clipped_offset = max(float(offset), 0.0)
            if duration_sec is not None:
                clipped_onset = min(clipped_onset, duration_sec)
                clipped_offset = min(clipped_offset, duration_sec)

            if abs(clipped_onset - float(onset)) > eps or abs(clipped_offset - float(offset)) > eps:
                stats["clipped_count"] += 1

            if clipped_offset <= clipped_onset + eps:
                stats["dropped_invalid_count"] += 1
                continue

            cleaned_pairs.append((clipped_onset, clipped_offset))

        if not cleaned_pairs:
            return (
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                stats,
            )

        cleaned_pairs.sort(key=lambda x: (x[0], x[1]))
        merged_pairs = [list(cleaned_pairs[0])]
        for onset, offset in cleaned_pairs[1:]:
            prev_onset, prev_offset = merged_pairs[-1]
            if onset <= prev_offset + merge_tolerance_sec:
                merged_pairs[-1][1] = max(prev_offset, offset)
            else:
                merged_pairs.append([onset, offset])

        stats["merged_count"] = int(len(cleaned_pairs) - len(merged_pairs))
        stats["clean_count"] = int(len(merged_pairs))
        clean_onset = np.asarray([pair[0] for pair in merged_pairs], dtype=np.float32)
        clean_offset = np.asarray([pair[1] for pair in merged_pairs], dtype=np.float32)
        return clean_onset, clean_offset, stats

    def _log_interval_sanitize_stats(self, scope: str, stats: Dict[str, Any]):
        if (
            stats["clipped_count"] == 0
            and stats["dropped_invalid_count"] == 0
            and stats["dropped_nonfinite_count"] == 0
            and stats["merged_count"] == 0
        ):
            return
        duration_txt = (
            f", duration={stats['audio_duration_sec']:.3f}s"
            if stats["audio_duration_sec"] is not None
            else ""
        )
        print(
            f"[sanitize:{scope}] {stats['audio_name']}: raw={stats['raw_count']} "
            f"clean={stats['clean_count']} clipped={stats['clipped_count']} "
            f"dropped_invalid={stats['dropped_invalid_count']} "
            f"dropped_nonfinite={stats['dropped_nonfinite_count']} "
            f"merged={stats['merged_count']}{duration_txt}"
        )

    def _sanitize_prediction_dataframe(
        self,
        pred_df: pd.DataFrame,
        scope: str,
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        if pred_df.empty:
            empty = pd.DataFrame(columns=["Audiofilename", "Starttime", "Endtime"])
            return empty, []

        cleaned_rows = []
        stats_list = []
        for audio_name, group in pred_df.groupby("Audiofilename", sort=False):
            clean_onset, clean_offset, stats = self._sanitize_interval_pairs(
                audio_name=audio_name,
                onset_values=group["Starttime"].to_numpy(),
                offset_values=group["Endtime"].to_numpy(),
                audio_path=None,
            )
            stats_list.append(stats)
            self._log_interval_sanitize_stats(scope, stats)
            for onset, offset in zip(clean_onset, clean_offset):
                cleaned_rows.append(
                    {
                        "Audiofilename": audio_name,
                        "Starttime": float(onset),
                        "Endtime": float(offset),
                    }
                )

        clean_df = pd.DataFrame(cleaned_rows, columns=["Audiofilename", "Starttime", "Endtime"])
        if not clean_df.empty:
            clean_df = clean_df.sort_values(["Audiofilename", "Starttime", "Endtime"]).reset_index(drop=True)
        return clean_df, stats_list

    def _sanitize_prediction_csv(self, csv_path: str, scope: str):
        if not os.path.exists(csv_path):
            return
        pred_df = pd.read_csv(csv_path)
        clean_df, _ = self._sanitize_prediction_dataframe(pred_df, scope=scope)
        clean_df.to_csv(csv_path, index=False)

    def _resolve_eval_feature_path(self, audio_path, suffix=None):
        if suffix is None:
            suffix = self.hparams.features.feature_types.split("@")[0]
        use_offline = bool(getattr(self.hparams.features, "use_offline_features", False))
        offline_feat_dir = getattr(self.hparams.features, "offline_feat_dir", None)
        if use_offline and offline_feat_dir:
            eval_dir = getattr(self.hparams.path, "eval_dir", None)
            test_dir = getattr(self.hparams.path, "test_dir", None)
            if eval_dir and audio_path.startswith(eval_dir):
                rel = os.path.relpath(audio_path, eval_dir)
                rel = os.path.splitext(rel)[0] + ".npy"
                return os.path.join(offline_feat_dir, "Validation_Set", rel)
            if test_dir and audio_path.startswith(test_dir):
                rel = os.path.relpath(audio_path, test_dir)
                rel = os.path.splitext(rel)[0] + ".npy"
                return os.path.join(offline_feat_dir, "Test_Set", rel)
        return audio_path.replace(".wav", f"_{suffix}.npy")

    def _load_eval_norm_stats(self):
        if self._eval_norm_stats is not None:
            return self._eval_norm_stats
        stats_path = None
        train_dir = getattr(self.hparams.path, "train_dir", None)
        if train_dir:
            stats_path = os.path.join(os.path.dirname(train_dir), "norm_stats.json")
        elif getattr(self.hparams.path, "root_dir", None):
            stats_path = os.path.join(self.hparams.path.root_dir, "Development_Set", "norm_stats.json")
        if stats_path and os.path.exists(stats_path):
            try:
                import json

                with open(stats_path, "r") as f:
                    stats = json.load(f)
                suffix = self.hparams.features.feature_types.split("@")[0]
                entry = stats.get(suffix)
                if entry:
                    self._eval_norm_stats = (
                        float(entry.get("mean")),
                        float(entry.get("std")),
                    )
                    return self._eval_norm_stats
            except Exception:
                pass
        self._eval_norm_stats = (None, None)
        return self._eval_norm_stats

    def _load_eval_feature_mmap(self, audio_path, suffix=None):
        feature_path = self._resolve_eval_feature_path(audio_path, suffix=suffix)
        cached = self._eval_mmap_cache.get(feature_path)
        if cached is not None:
            return cached
        if not os.path.exists(feature_path) and suffix == "mel":
            logmel_path = self._resolve_eval_feature_path(audio_path, suffix="logmel")
            if os.path.exists(logmel_path):
                data = np.exp(np.load(logmel_path, mmap_mode="r")) - 1e-8
            else:
                data = np.load(feature_path, mmap_mode="r")
        else:
            data = np.load(feature_path, mmap_mode="r")
        if data.ndim == 2 and data.shape[0] < data.shape[1]:
            data = data.T
        self._eval_mmap_cache[feature_path] = data
        return data

    def _normalize_eval_patch(self, patch):
        if not bool(getattr(self.hparams.features, "apply_global_norm", False)):
            return patch.astype(np.float32, copy=False)
        mean, std = self._load_eval_norm_stats()
        if mean is None or std is None:
            return patch.astype(np.float32, copy=False)
        return ((patch - mean) / (std + 1e-8)).astype(np.float32, copy=False)

    def _load_query_patch_batch(self, audio_path, window_starts, seg_len_frames):
        feat = self._load_eval_feature_mmap(audio_path)
        patches = []
        valid_starts = []
        window_starts = [int(s) for s in window_starts]
        if len(window_starts) > 0:
            min_start = int(min(window_starts))
            max_end = int(max(window_starts) + int(seg_len_frames))
            max_end = min(max_end, int(feat.shape[0]))
            # Read one contiguous block per mini-batch to reduce SSD random I/O during
            # streaming evaluation. The patches sliced below are numerically identical.
            feat_block = feat[min_start:max_end]
        else:
            feat_block = None
        for start_frame in window_starts:
            rel_start = int(start_frame) - int(min_start)
            rel_end = rel_start + int(seg_len_frames)
            patch = feat_block[rel_start:rel_end] if feat_block is not None else feat[0:0]
            if patch.shape[0] < seg_len_frames:
                continue
            patch = self._normalize_eval_patch(patch)
            patches.append(patch)
            valid_starts.append(int(start_frame))
        if len(patches) == 0:
            return (
                torch.zeros((0, int(seg_len_frames), int(feat.shape[1])), dtype=torch.float32),
                np.zeros((0,), dtype=np.int64),
            )
        arr = np.stack(patches, axis=0)
        if arr.shape[1] < 16:
            pad_width = ((0, 0), (0, 16 - arr.shape[1]), (0, 0))
            arr = np.pad(arr, pad_width, mode="constant")
        return torch.as_tensor(arr, dtype=torch.float32), np.asarray(valid_starts, dtype=np.int64)

    def _sequence_event_enabled(self):
        return bool(getattr(self.hparams.train, "sequence_event_loss", False))

    def _local_matcher_train_enabled(self):
        return bool(getattr(self.hparams.train, "local_matcher_train_enabled", False))

    def _local_matcher_eval_enabled(self):
        return bool(getattr(self.hparams.eval, "local_matcher_enabled", False))

    def _frame_ref_train_enabled(self):
        return bool(getattr(self.hparams.train, "frame_ref_train_enabled", False))

    def _frame_ref_eval_enabled(self):
        return bool(getattr(self.hparams.eval, "frame_ref_enabled", False))

    def _local_matcher_use_query_bg_negative(self):
        return bool(getattr(self.hparams.train, "local_matcher_use_query_bg_negative", False))

    def _frame_ref_use_query_bg_negative(self):
        return bool(getattr(self.hparams.train, "frame_ref_use_query_bg_negative", True))

    def _local_matcher_use_negative_banks(self):
        return bool(getattr(self.hparams.eval, "local_matcher_use_negative_banks", False))

    def _local_matcher_negative_bank_segments(self):
        return int(getattr(self.hparams.eval, "local_matcher_negative_bank_segments", 32))

    def _needs_sequence_context(self):
        return (
            self._sequence_event_enabled()
            or self._local_matcher_train_enabled()
            or self._frame_ref_train_enabled()
        )

    def _resize_soft_mask(self, seq_mask: torch.Tensor, seq_len: int) -> torch.Tensor:
        soft_mask = seq_mask.float()
        if soft_mask.dim() == 1:
            soft_mask = soft_mask.unsqueeze(0)
        if soft_mask.shape[1] != seq_len:
            soft_mask = F.interpolate(
                soft_mask.unsqueeze(1),
                size=seq_len,
                mode="linear",
                align_corners=False,
            ).squeeze(1)
        return soft_mask.clamp(0.0, 1.0)

    def _unpack_train_batch(self, batch):
        seq_context = None
        seq_mask = None
        if self.hparams.train.negative_train_contrast:
            (
                x,
                x_neg,
                y,
                y_neg,
                class_name,
            ) = batch
            x = torch.cat([x, x_neg], dim=0)
            y = torch.cat([y, y_neg], dim=0)
        else:
            if len(batch) == 5:
                x, y, class_name, seq_context, seq_mask = batch
            else:
                x, y, class_name = batch
        return x, y, class_name, seq_context, seq_mask

    def _project_sequence_embeddings(self, seq_emb: torch.Tensor, target_dim: int):
        if seq_emb.shape[-1] == target_dim:
            return seq_emb
        proj = getattr(self.net, "proj", None)
        if proj is not None and seq_emb.shape[-1] == proj.in_features and target_dim == proj.out_features:
            return proj(seq_emb)
        raise ValueError(
            f"Sequence embedding dim {seq_emb.shape[-1]} does not match clip dim {target_dim}, "
            "and no compatible projection head was found."
        )

    def _compute_sequence_event_loss(self, clip_embeddings, target, seq_context, seq_mask):
        from src.utils.loss import sequence_event_alignment_loss

        seq_embeddings = self.net(seq_context, return_sequence=True)
        seq_embeddings = self._project_sequence_embeddings(seq_embeddings, clip_embeddings.shape[-1])
        soft_mask = self._resize_soft_mask(seq_mask, seq_embeddings.shape[1])
        margin = float(getattr(self.hparams.train, "sequence_event_margin", 0.2))
        variant = str(getattr(self.hparams.train, "sequence_event_loss_variant", "coupled_mean"))
        push_balance_cap = float(getattr(self.hparams.train, "sequence_event_push_balance_cap", 4.0))
        normalize_embeddings = bool(getattr(self.hparams.train, "sequence_event_normalize_embeddings", False))
        bg_strategy = str(getattr(self.hparams.train, "sequence_event_bg_strategy", "all_mean"))
        hard_topk_ratio = float(getattr(self.hparams.train, "sequence_event_hard_bg_topk_ratio", 0.25))
        hard_bg_min_weight = float(getattr(self.hparams.train, "sequence_event_hard_bg_min_weight", 0.5))
        bg_aggregation = str(getattr(self.hparams.train, "sequence_event_bg_aggregation", "mean"))
        bg_softmax_temperature = float(getattr(self.hparams.train, "sequence_event_bg_softmax_temperature", 1.0))
        tail_topk_ratio = float(getattr(self.hparams.train, "sequence_event_tail_topk_ratio", 0.5))
        return sequence_event_alignment_loss(
            seq_embeddings,
            soft_mask,
            clip_embeddings,
            target,
            self.hparams.train.n_shot,
            margin=margin,
            variant=variant,
            push_balance_cap=push_balance_cap,
            normalize_embeddings=normalize_embeddings,
            bg_strategy=bg_strategy,
            hard_topk_ratio=hard_topk_ratio,
            hard_bg_min_weight=hard_bg_min_weight,
            bg_aggregation=bg_aggregation,
            bg_softmax_temperature=bg_softmax_temperature,
            tail_topk_ratio=tail_topk_ratio,
        )

    def _balanced_token_bce(self, logits: torch.Tensor, target_mask: torch.Tensor):
        target_mask = target_mask.clamp(0.0, 1.0)
        pos_w = target_mask
        bg_w = 1.0 - target_mask
        pos_mass = pos_w.sum()
        bg_mass = bg_w.sum()
        if float(pos_mass.detach().item()) <= 1e-6 or float(bg_mass.detach().item()) <= 1e-6:
            return logits.new_tensor(0.0), None
        weights = 0.5 * pos_w / pos_mass.clamp_min(1e-6) + 0.5 * bg_w / bg_mass.clamp_min(1e-6)
        bce = F.binary_cross_entropy_with_logits(logits, target_mask, reduction="none")
        loss = torch.sum(weights * bce)
        prob = torch.sigmoid(logits)
        stats = {
            "pos_prob": float((prob * pos_w).sum().detach().item() / pos_mass.detach().item()),
            "bg_prob": float((prob * bg_w).sum().detach().item() / bg_mass.detach().item()),
            "pos_logit": float((logits * pos_w).sum().detach().item() / pos_mass.detach().item()),
            "bg_logit": float((logits * bg_w).sum().detach().item() / bg_mass.detach().item()),
            "pos_dpos": 0.0,
            "bg_dpos": 0.0,
            "valid": 1.0,
        }
        return loss, stats

    def _compute_local_matcher_loss(self, episode_clips, clip_embeddings, target, seq_context, seq_mask):
        clip_seq_embeddings = self.net(episode_clips, return_sequence=True)
        clip_seq_embeddings = self._project_sequence_embeddings(
            clip_seq_embeddings,
            clip_embeddings.shape[-1],
        )
        query_seq_embeddings = self.net(seq_context, return_sequence=True)
        query_seq_embeddings = self._project_sequence_embeddings(
            query_seq_embeddings,
            clip_embeddings.shape[-1],
        )
        soft_mask = self._resize_soft_mask(seq_mask, query_seq_embeddings.shape[1])
        topk = int(getattr(self.hparams.train, "local_matcher_topk", 4))
        n_support = int(self.hparams.train.n_shot)

        classes = torch.unique(target)
        total_loss = clip_embeddings.new_tensor(0.0)
        valid_queries = 0
        pos_probs = []
        bg_probs = []
        pos_logits = []
        bg_logits = []
        pos_dpos = []
        bg_dpos = []
        pos_dneg = []
        bg_dneg = []
        for cls in classes:
            cls_idx = target.eq(cls).nonzero().squeeze(1)
            support_idx = cls_idx[:n_support]
            query_idx = cls_idx[n_support:]
            if support_idx.numel() == 0 or query_idx.numel() == 0:
                continue
            support_banks = self.local_matcher.prepare_support_banks(
                [clip_seq_embeddings[idx] for idx in support_idx],
                detach=False,
            )
            if len(support_banks) == 0:
                continue
            for qi in query_idx:
                query_tokens = self.local_matcher.project_query(query_seq_embeddings[qi])
                d_pos = self.local_matcher.distance_projected(query_tokens, support_banks, topk=topk)
                d_neg = None
                if self._local_matcher_use_query_bg_negative():
                    bg_idx = soft_mask[qi].lt(0.5).nonzero().squeeze(1)
                    if bg_idx.numel() > 0:
                        neg_source = query_seq_embeddings[qi][bg_idx].detach()
                        neg_banks = self.local_matcher.prepare_support_banks([neg_source], detach=False)
                        if len(neg_banks) > 0:
                            d_neg = self.local_matcher.distance_projected(
                                query_tokens,
                                neg_banks,
                                topk=topk,
                            )
                logits = self.local_matcher.margin_logits(d_pos=d_pos, d_neg=d_neg)
                loss_term, stats = self._balanced_token_bce(logits, soft_mask[qi])
                if stats is None:
                    continue
                pos_w = soft_mask[qi]
                bg_w = 1.0 - pos_w
                pos_mass = pos_w.sum().clamp_min(1e-6)
                bg_mass = bg_w.sum().clamp_min(1e-6)
                stats["pos_dpos"] = float((d_pos * pos_w).sum().detach().item() / pos_mass.detach().item())
                stats["bg_dpos"] = float((d_pos * bg_w).sum().detach().item() / bg_mass.detach().item())
                if d_neg is None:
                    stats["pos_dneg"] = 0.0
                    stats["bg_dneg"] = 0.0
                else:
                    stats["pos_dneg"] = float((d_neg * pos_w).sum().detach().item() / pos_mass.detach().item())
                    stats["bg_dneg"] = float((d_neg * bg_w).sum().detach().item() / bg_mass.detach().item())
                total_loss = total_loss + loss_term
                valid_queries += 1
                pos_probs.append(stats["pos_prob"])
                bg_probs.append(stats["bg_prob"])
                pos_logits.append(stats["pos_logit"])
                bg_logits.append(stats["bg_logit"])
                pos_dpos.append(stats["pos_dpos"])
                bg_dpos.append(stats["bg_dpos"])
                pos_dneg.append(stats["pos_dneg"])
                bg_dneg.append(stats["bg_dneg"])

        if valid_queries == 0:
            return clip_embeddings.new_tensor(0.0), {
                "valid_queries": 0,
                "pos_prob_mean": 0.0,
                "bg_prob_mean": 0.0,
                "prob_gap_mean": 0.0,
                "pos_logit_mean": 0.0,
                "bg_logit_mean": 0.0,
                "logit_gap_mean": 0.0,
                "pos_dpos_mean": 0.0,
                "bg_dpos_mean": 0.0,
                "dpos_gap_mean": 0.0,
                "pos_dneg_mean": 0.0,
                "bg_dneg_mean": 0.0,
                "dneg_gap_mean": 0.0,
            }

        stats = {
            "valid_queries": int(valid_queries),
            "pos_prob_mean": float(np.mean(pos_probs)),
            "bg_prob_mean": float(np.mean(bg_probs)),
            "prob_gap_mean": float(np.mean(pos_probs) - np.mean(bg_probs)),
            "pos_logit_mean": float(np.mean(pos_logits)),
            "bg_logit_mean": float(np.mean(bg_logits)),
            "logit_gap_mean": float(np.mean(pos_logits) - np.mean(bg_logits)),
            "pos_dpos_mean": float(np.mean(pos_dpos)),
            "bg_dpos_mean": float(np.mean(bg_dpos)),
            "dpos_gap_mean": float(np.mean(bg_dpos) - np.mean(pos_dpos)),
            "pos_dneg_mean": float(np.mean(pos_dneg)),
            "bg_dneg_mean": float(np.mean(bg_dneg)),
            "dneg_gap_mean": float(np.mean(pos_dneg) - np.mean(bg_dneg)),
        }
        return total_loss / valid_queries, stats

    def _compute_frame_ref_loss(self, episode_clips, clip_embeddings, target, seq_context, seq_mask):
        clip_seq_embeddings = self.net(episode_clips, return_sequence=True)
        clip_seq_embeddings = self._project_sequence_embeddings(
            clip_seq_embeddings,
            clip_embeddings.shape[-1],
        )
        query_seq_embeddings = self.net(seq_context, return_sequence=True)
        query_seq_embeddings = self._project_sequence_embeddings(
            query_seq_embeddings,
            clip_embeddings.shape[-1],
        )
        soft_mask = self._resize_soft_mask(seq_mask, query_seq_embeddings.shape[1])
        n_support = int(self.hparams.train.n_shot)

        classes = torch.unique(target)
        total_loss = clip_embeddings.new_tensor(0.0)
        valid_queries = 0
        pos_probs = []
        bg_probs = []
        pos_logits = []
        bg_logits = []
        pos_dpos = []
        bg_dpos = []
        pos_dneg = []
        bg_dneg = []
        for cls in classes:
            cls_idx = target.eq(cls).nonzero().squeeze(1)
            support_idx = cls_idx[:n_support]
            query_idx = cls_idx[n_support:]
            if support_idx.numel() == 0 or query_idx.numel() == 0:
                continue
            pos_ref = self.frame_ref_scorer.build_reference(
                [clip_seq_embeddings[idx] for idx in support_idx],
                detach=False,
            )
            if pos_ref is None:
                continue
            for qi in query_idx:
                if not self._frame_ref_use_query_bg_negative():
                    continue
                bg_idx = soft_mask[qi].lt(0.5).nonzero().squeeze(1)
                if bg_idx.numel() == 0:
                    continue
                neg_ref = self.frame_ref_scorer.build_reference(
                    [query_seq_embeddings[qi][bg_idx]],
                    detach=False,
                )
                if neg_ref is None:
                    continue
                query_tokens = self.frame_ref_scorer.project_query(query_seq_embeddings[qi])
                d_pos = self.frame_ref_scorer.distance_to_reference(query_tokens, pos_ref)
                d_neg = self.frame_ref_scorer.distance_to_reference(query_tokens, neg_ref)
                logits = self.frame_ref_scorer.margin_logits(d_pos=d_pos, d_neg=d_neg)
                loss_term, stats = self._balanced_token_bce(logits, soft_mask[qi])
                if stats is None:
                    continue
                pos_w = soft_mask[qi]
                bg_w = 1.0 - pos_w
                pos_mass = pos_w.sum().clamp_min(1e-6)
                bg_mass = bg_w.sum().clamp_min(1e-6)
                stats["pos_dpos"] = float((d_pos * pos_w).sum().detach().item() / pos_mass.detach().item())
                stats["bg_dpos"] = float((d_pos * bg_w).sum().detach().item() / bg_mass.detach().item())
                stats["pos_dneg"] = float((d_neg * pos_w).sum().detach().item() / pos_mass.detach().item())
                stats["bg_dneg"] = float((d_neg * bg_w).sum().detach().item() / bg_mass.detach().item())
                total_loss = total_loss + loss_term
                valid_queries += 1
                pos_probs.append(stats["pos_prob"])
                bg_probs.append(stats["bg_prob"])
                pos_logits.append(stats["pos_logit"])
                bg_logits.append(stats["bg_logit"])
                pos_dpos.append(stats["pos_dpos"])
                bg_dpos.append(stats["bg_dpos"])
                pos_dneg.append(stats["pos_dneg"])
                bg_dneg.append(stats["bg_dneg"])

        if valid_queries == 0:
            return clip_embeddings.new_tensor(0.0), {
                "valid_queries": 0,
                "pos_prob_mean": 0.0,
                "bg_prob_mean": 0.0,
                "prob_gap_mean": 0.0,
                "pos_logit_mean": 0.0,
                "bg_logit_mean": 0.0,
                "logit_gap_mean": 0.0,
                "pos_dpos_mean": 0.0,
                "bg_dpos_mean": 0.0,
                "dpos_gap_mean": 0.0,
                "pos_dneg_mean": 0.0,
                "bg_dneg_mean": 0.0,
                "dneg_gap_mean": 0.0,
            }

        stats = {
            "valid_queries": int(valid_queries),
            "pos_prob_mean": float(np.mean(pos_probs)),
            "bg_prob_mean": float(np.mean(bg_probs)),
            "prob_gap_mean": float(np.mean(pos_probs) - np.mean(bg_probs)),
            "pos_logit_mean": float(np.mean(pos_logits)),
            "bg_logit_mean": float(np.mean(bg_logits)),
            "logit_gap_mean": float(np.mean(pos_logits) - np.mean(bg_logits)),
            "pos_dpos_mean": float(np.mean(pos_dpos)),
            "bg_dpos_mean": float(np.mean(bg_dpos)),
            "dpos_gap_mean": float(np.mean(bg_dpos) - np.mean(pos_dpos)),
            "pos_dneg_mean": float(np.mean(pos_dneg)),
            "bg_dneg_mean": float(np.mean(bg_dneg)),
            "dneg_gap_mean": float(np.mean(pos_dneg) - np.mean(bg_dneg)),
        }
        return total_loss / valid_queries, stats

    def step(self, batch, batch_idx):
        x, y, class_name, seq_context, seq_mask = self._unpack_train_batch(batch)
        x_out = self.forward(x)

        if self.hparams.train.negative_train_contrast:
            from src.utils.loss import prototypical_loss_filter_negative as loss_fn
        else:
            from src.utils.loss import prototypical_loss as loss_fn

        tr_loss, tr_acc, tr_supcon = loss_fn(x_out, y, self.hparams.train.n_shot)
        seq_event_loss = x_out.new_tensor(0.0)
        local_matcher_loss = x_out.new_tensor(0.0)
        seq_event_stats = {
            "variant": str(getattr(self.hparams.train, "sequence_event_loss_variant", "coupled_mean")),
            "normalize_embeddings": bool(getattr(self.hparams.train, "sequence_event_normalize_embeddings", False)),
            "bg_strategy": str(getattr(self.hparams.train, "sequence_event_bg_strategy", "all_mean")),
            "hard_topk_ratio": float(getattr(self.hparams.train, "sequence_event_hard_bg_topk_ratio", 0.25)),
            "hard_bg_min_weight": float(getattr(self.hparams.train, "sequence_event_hard_bg_min_weight", 0.5)),
            "bg_aggregation": str(getattr(self.hparams.train, "sequence_event_bg_aggregation", "mean")),
            "bg_softmax_temperature": float(getattr(self.hparams.train, "sequence_event_bg_softmax_temperature", 1.0)),
            "tail_topk_ratio": float(getattr(self.hparams.train, "sequence_event_tail_topk_ratio", 0.5)),
            "valid_queries": 0,
            "pos_dist_mean": 0.0,
            "bg_dist_mean": 0.0,
            "gap_mean": 0.0,
            "pull_term_mean": 0.0,
            "push_term_mean": 0.0,
            "coupled_term_mean": 0.0,
            "push_balance_mean": 0.0,
            "pos_mass_mean": 0.0,
            "bg_mass_mean": 0.0,
            "bg_candidate_count_mean": 0.0,
            "bg_selected_count_mean": 0.0,
            "bg_selected_mass_mean": 0.0,
            "bg_selected_dist_mean": 0.0,
            "bg_objective_effective_count_mean": 0.0,
            "bg_objective_top1_weight_mean": 0.0,
            "bg_objective_min_dist_mean": 0.0,
            "pos_tail_count_mean": 0.0,
            "pos_tail_mass_mean": 0.0,
            "pos_tail_top1_weight_mean": 0.0,
            "bg_tail_count_mean": 0.0,
            "bg_tail_mass_mean": 0.0,
            "bg_tail_top1_weight_mean": 0.0,
            "pos_objective_dist_mean": 0.0,
            "bg_objective_dist_mean": 0.0,
        }
        local_matcher_stats = {
            "valid_queries": 0,
            "pos_prob_mean": 0.0,
            "bg_prob_mean": 0.0,
            "prob_gap_mean": 0.0,
            "pos_logit_mean": 0.0,
            "bg_logit_mean": 0.0,
            "logit_gap_mean": 0.0,
            "pos_dpos_mean": 0.0,
            "bg_dpos_mean": 0.0,
            "dpos_gap_mean": 0.0,
        }
        if self._needs_sequence_context() and (seq_context is None or seq_mask is None):
            raise ValueError("Sequence context/mask is required but missing from the batch.")
        if self._sequence_event_enabled():
            if seq_context is None or seq_mask is None:
                raise ValueError("sequence_event_loss is enabled, but sequence context/mask is missing from the batch.")
            seq_event_loss, seq_event_stats = self._compute_sequence_event_loss(x_out, y, seq_context, seq_mask)
        if self._local_matcher_train_enabled():
            local_matcher_loss, local_matcher_stats = self._compute_local_matcher_loss(
                x,
                x_out,
                y,
                seq_context,
                seq_mask,
            )
        elif self._frame_ref_train_enabled():
            local_matcher_loss, local_matcher_stats = self._compute_frame_ref_loss(
                x,
                x_out,
                y,
                seq_context,
                seq_mask,
            )
        return tr_loss, tr_acc, tr_supcon, seq_event_loss, seq_event_stats, local_matcher_loss, local_matcher_stats

    def training_step(self, batch: Any, batch_idx: int):
        (
            tr_loss,
            tr_acc,
            tr_supcon,
            seq_event_loss,
            seq_event_stats,
            local_matcher_loss,
            local_matcher_stats,
        ) = self.step(batch, batch_idx)
        total_loss = tr_loss + tr_supcon
        if self._sequence_event_enabled():
            seq_weight = float(getattr(self.hparams.train, "sequence_event_loss_weight", 0.1))
            total_loss = total_loss + seq_weight * seq_event_loss
        if self._local_matcher_train_enabled():
            local_weight = float(getattr(self.hparams.train, "local_matcher_loss_weight", 1.0))
            total_loss = total_loss + local_weight * local_matcher_loss
        elif self._frame_ref_train_enabled():
            local_weight = float(getattr(self.hparams.train, "frame_ref_loss_weight", 1.0))
            total_loss = total_loss + local_weight * local_matcher_loss
        cur_lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log("lr", cur_lr, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/loss", total_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/base_loss", tr_loss, on_step=True, on_epoch=True, prog_bar=False)
        self.log("train/acc", tr_acc, on_step=False, on_epoch=True, prog_bar=True)
        if self._sequence_event_enabled():
            self.log("train/seq_event_loss", seq_event_loss, on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/seq_event_gap", float(seq_event_stats["gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("train/seq_event_valid_queries", float(seq_event_stats["valid_queries"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("train/seq_event_pull", float(seq_event_stats["pull_term_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("train/seq_event_push", float(seq_event_stats["push_term_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("train/seq_event_push_balance", float(seq_event_stats["push_balance_mean"]), on_step=False, on_epoch=True, prog_bar=False)
        if self._local_matcher_train_enabled():
            self.log("train/local_matcher_loss", local_matcher_loss, on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/local_matcher_prob_gap", float(local_matcher_stats["prob_gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("train/local_matcher_dpos_gap", float(local_matcher_stats["dpos_gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("train/local_matcher_valid_queries", float(local_matcher_stats["valid_queries"]), on_step=False, on_epoch=True, prog_bar=False)
        elif self._frame_ref_train_enabled():
            self.log("train/frame_ref_loss", local_matcher_loss, on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/frame_ref_prob_gap", float(local_matcher_stats["prob_gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("train/frame_ref_dpos_gap", float(local_matcher_stats["dpos_gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("train/frame_ref_valid_queries", float(local_matcher_stats["valid_queries"]), on_step=False, on_epoch=True, prog_bar=False)
        # self.log("train/supcon", tr_supcon, on_step=False, on_epoch=True, prog_bar=True)
        return {"loss": total_loss, "acc": tr_acc}

    def validation_step(self, batch: Any, batch_idx: int):
        (
            val_loss,
            val_acc,
            val_supcon,
            seq_event_loss,
            seq_event_stats,
            local_matcher_loss,
            local_matcher_stats,
        ) = self.step(batch, batch_idx)
        total_loss = val_loss + val_supcon
        if self._sequence_event_enabled():
            seq_weight = float(getattr(self.hparams.train, "sequence_event_loss_weight", 0.1))
            total_loss = total_loss + seq_weight * seq_event_loss
        if self._local_matcher_train_enabled():
            local_weight = float(getattr(self.hparams.train, "local_matcher_loss_weight", 1.0))
            total_loss = total_loss + local_weight * local_matcher_loss
        elif self._frame_ref_train_enabled():
            local_weight = float(getattr(self.hparams.train, "frame_ref_loss_weight", 1.0))
            total_loss = total_loss + local_weight * local_matcher_loss
        self.log("val/loss", total_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("val/base_loss", val_loss, on_step=True, on_epoch=True, prog_bar=False)
        self.log("val/acc", val_acc, on_step=False, on_epoch=True, prog_bar=True)
        if self._sequence_event_enabled():
            self.log("val/seq_event_loss", seq_event_loss, on_step=True, on_epoch=True, prog_bar=False)
            self.log("val/seq_event_gap", float(seq_event_stats["gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("val/seq_event_valid_queries", float(seq_event_stats["valid_queries"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("val/seq_event_pull", float(seq_event_stats["pull_term_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("val/seq_event_push", float(seq_event_stats["push_term_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("val/seq_event_push_balance", float(seq_event_stats["push_balance_mean"]), on_step=False, on_epoch=True, prog_bar=False)
        if self._local_matcher_train_enabled():
            self.log("val/local_matcher_loss", local_matcher_loss, on_step=True, on_epoch=True, prog_bar=False)
            self.log("val/local_matcher_prob_gap", float(local_matcher_stats["prob_gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("val/local_matcher_dpos_gap", float(local_matcher_stats["dpos_gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("val/local_matcher_valid_queries", float(local_matcher_stats["valid_queries"]), on_step=False, on_epoch=True, prog_bar=False)
        elif self._frame_ref_train_enabled():
            self.log("val/frame_ref_loss", local_matcher_loss, on_step=True, on_epoch=True, prog_bar=False)
            self.log("val/frame_ref_prob_gap", float(local_matcher_stats["prob_gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("val/frame_ref_dpos_gap", float(local_matcher_stats["dpos_gap_mean"]), on_step=False, on_epoch=True, prog_bar=False)
            self.log("val/frame_ref_valid_queries", float(local_matcher_stats["valid_queries"]), on_step=False, on_epoch=True, prog_bar=False)
        # self.log("val/supcon", val_supcon, on_step=False, on_epoch=True, prog_bar=True)
        return {"val_loss": total_loss, "val_acc": val_acc}

    def test_step(self, batch: Any, batch_idx: int):
        ###############################PREPROCESS DATA###########################################
        import torch.nn.functional as F
        import torch
        
        # 1. 定义一个安全的 Padding 函数，确保时间维度至少为 16
        def pad_to_min_length(tensor, min_len=16):
            # 标准输入 shape 为 [..., Time_frames, Freq_bins]
            # 例如 [15, 128] 变成 [16, 128]
            current_len = tensor.shape[-2]
            if current_len < min_len:
                # F.pad 的 padding 从最后一个维度开始:
                # (freq_left, freq_right, time_left, time_right)
                pad_size = min_len - current_len
                tensor = F.pad(tensor, (0, 0, 0, pad_size))
            return tensor

        def transform(a, b, c):
            # a,b,c = self.feature_scale_eval(a), self.feature_scale_eval(b), self.feature_scale_eval(c)
            # 取出 batch 的第一个元素，并确保长度足够
            a_out = pad_to_min_length(a[0, ...])
            b_out = pad_to_min_length(b[0, ...])
            c_out = pad_to_min_length(c[0, ...])
            return a_out, b_out, c_out

        (
            (
                X_pos,
                X_neg,
                X_query,
                X_pos_neg,
                X_neg_neg,
                X_query_neg,
                hop_seg,
                hop_seg_neg,
                max_len,
                neg_min_length,
                query_window_starts,
                query_window_starts_neg,
            ),
            strt_index_query,
            audio_name,
            seg_len,
        ) = batch
        
        # Apply padding on CPU first; only small mini-batches are moved to GPU later.
        X_pos, X_neg, X_query = transform(X_pos, X_neg, X_query)
        if self.hparams.train.negative_seg_search:
            X_pos_neg, X_neg_neg, X_query_neg = transform(X_pos_neg, X_neg_neg, X_query_neg)
        else:
            X_pos_neg = X_neg_neg = X_query_neg = None
        
        hop_seg, hop_seg_neg, strt_index_query, max_len, neg_min_length, seg_len = (
            hop_seg[0, ...].item(),
            hop_seg_neg[0, ...].item(),
            strt_index_query[0, ...].item(),
            max_len[0, ...].item(),
            neg_min_length[0, ...].item(),
            seg_len[0, ...].item(),
        )
        query_window_starts = query_window_starts[0].detach().cpu().numpy() if torch.is_tensor(query_window_starts) else np.asarray(query_window_starts[0])
        query_window_starts_neg = (
            query_window_starts_neg[0].detach().cpu().numpy()
            if torch.is_tensor(query_window_starts_neg)
            else np.asarray(query_window_starts_neg[0])
        )
        ##########################################################################################
        
        # 后续的 evaluate_prototypes 就不再会因为特征过短而崩溃了
        padding_len = seg_len // 2
        onset_offset = self.evaluate_prototypes(
            X_pos,
            X_neg,
            X_query,
            hop_seg,
            strt_index_query,
            audio_name[0],
            query_window_starts=query_window_starts,
        )

        if self.hparams.train.negative_seg_search:
            onset_offset_neg = self.evaluate_prototypes(
                X_pos_neg,
                X_neg_neg,
                X_query_neg,
                hop_seg_neg,
                strt_index_query,
                audio_name[0],
                query_window_starts=query_window_starts_neg,
            )
        else:
            # These branches are unused when negative segment search is disabled.
            del X_pos_neg, X_neg_neg, X_query_neg

        audio_path = audio_name[0]
        audio_name = os.path.basename(audio_path)

        current_file_predictions = {}
        for k in onset_offset.keys():
            if k not in self.onset_offset.keys():
                # 【内存优化】Initialize with Python lists, NOT numpy arrays
                self.onset_offset[k] = {}
                self.onset_offset[k]["name_list"] = []
                self.onset_offset[k]["onset_list"] = []
                self.onset_offset[k]["offset_list"] = []

            if self.hparams.train.negative_seg_search:
                neg_onset_offset = []
                start = 0
                for on, off in zip(onset_offset_neg[k][0], onset_offset_neg[k][1]):
                    end = on
                    neg_onset_offset.append((start, end))
                    start = off

            # Use the detected negative samples to perform post-processing (splitting)
            if self.hparams.train.negative_seg_search:
                onset_offset[k][0], onset_offset[k][1] = self.splitting_segment(
                    [(a, b) for a, b in zip(onset_offset[k][0], onset_offset[k][1])],
                    neg_onset_offset,
                    max_len,
                )

            # Remove long segment
            if self.hparams.train.remove_long_segment:
                onset_offset[k][0], onset_offset[k][1] = self.remove_long_segment(
                    [(a, b) for a, b in zip(onset_offset[k][0], onset_offset[k][1])],
                    neg_min_length,
                    max_len,
                )

            # Use the detected negative samples to perform post-processing (merging)
            if self.hparams.train.merging_segment:
                onset_offset[k][0], onset_offset[k][1] = self.merging_segment(
                    [(a, b) for a, b in zip(onset_offset[k][0], onset_offset[k][1])],
                    neg_min_length,
                    max_len,
                )

            # Remove long segment
            if self.hparams.train.remove_long_segment:  # TODO
                onset_offset[k][0], onset_offset[k][1] = self.remove_long_segment(
                    [(a, b) for a, b in zip(onset_offset[k][0], onset_offset[k][1])],
                    neg_min_length,
                    max_len,
                )

            # Padding Tail
            if self.hparams.train.padd_tail:  # TODO
                onset_offset[k][0], onset_offset[k][1] = self.padding_tail(
                    [(a, b) for a, b in zip(onset_offset[k][0], onset_offset[k][1])],
                    padding_len / self.fps,
                )

            clean_onset, clean_offset, sanitize_stats = self._sanitize_interval_pairs(
                audio_name=audio_name,
                onset_values=onset_offset[k][0],
                offset_values=onset_offset[k][1],
                audio_path=audio_path,
            )
            self._log_interval_sanitize_stats(
                scope=f"test_step@{audio_name}@{k}",
                stats=sanitize_stats,
            )
            current_file_predictions[k] = (clean_onset, clean_offset)
            name = np.repeat(audio_name, len(clean_onset))

            # 【内存优化】Replace np.append with list.extend() to prevent memory fragmentation
            # np.append creates full copy on each call - DISASTROUS for 14min audio!
            self.onset_offset[k]["name_list"].extend(name.tolist() if isinstance(name, np.ndarray) else name)
            self.onset_offset[k]["onset_list"].extend(
                clean_onset.tolist() if isinstance(clean_onset, np.ndarray)
                else clean_onset if isinstance(clean_onset, list) else [clean_onset]
            )
            self.onset_offset[k]["offset_list"].extend(
                clean_offset.tolist() if isinstance(clean_offset, np.ndarray)
                else clean_offset if isinstance(clean_offset, list) else [clean_offset]
            )

        # 【诊断输出】Per-file prediction statistics (current file only; no cross-file accumulation)
        import sys
        expected_duration = self._get_audio_duration_sec(audio_name, audio_path=audio_path)
        for k, (current_onsets, current_offsets) in current_file_predictions.items():
            if len(current_onsets) == 0:
                continue

            print(f"\n[test_step] Event={k}, File={audio_name}, Predictions={len(current_onsets)}", file=sys.stderr)
            print(
                f"  Onset:  min={current_onsets.min():.3f}s, max={current_onsets.max():.3f}s, mean={current_onsets.mean():.3f}s",
                file=sys.stderr,
            )
            print(
                f"  Offset: min={current_offsets.min():.3f}s, max={current_offsets.max():.3f}s, mean={current_offsets.mean():.3f}s",
                file=sys.stderr,
            )

            if expected_duration is not None:
                if current_offsets.max() > expected_duration + 1e-4:
                    print(
                        f"  [ALERT] Offset exceeds audio duration: max_end={current_offsets.max():.3f}s "
                        f"> duration={expected_duration:.3f}s",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"  [OK] All prediction ends within audio duration ({expected_duration:.3f}s)",
                        file=sys.stderr,
                    )

            invalid_count = int(np.sum(current_onsets >= current_offsets))
            if invalid_count > 0:
                print(
                    f"  [ALERT] Invalid intervals found: {invalid_count} segments with start >= end",
                    file=sys.stderr,
                )
        
        # 【内存优化】Aggressive garbage collection after processing each long audio file
        # This prevents RAM accumulation during batch processing of 14+ min audios
        del onset_offset, X_pos, X_neg, X_query, audio_name, audio_path
        if self.hparams.train.negative_seg_search:
            del onset_offset_neg, X_pos_neg, X_neg_neg, X_query_neg
        
        import gc
        gc.collect()  # Force garbage collection to reclaim fragmented memory
        
        import time; time.sleep(0.1)  # TODO: remove it if CPU resource is not bottleneck
        return {}

    def convert_single_file(self, file_path, save_path):
        def get_class(fname):
            fname = os.path.basename(fname)
            if "ME" in fname:
                return "ME"
            elif "BUK" in fname:
                return "PB"
            else:
                return "HB"

        def merge_overlapping_events(det_df):
            """PSDS does not allow intersecting detections for the same class/file.

            We keep the normal validation CSVs unchanged and only sanitize the
            PSDS-format export by merging overlapping intervals within each
            (event_label, filename) group.
            """
            if det_df.empty:
                return det_df

            merged_rows = []
            for (event_label, filename), group in det_df.groupby(
                ["event_label", "filename"], sort=False
            ):
                group = group.sort_values(["onset", "offset"]).reset_index(drop=True)
                cur_onset = None
                cur_offset = None
                for row in group.itertuples(index=False):
                    onset = float(row.onset)
                    offset = float(row.offset)
                    if not np.isfinite(onset) or not np.isfinite(offset):
                        continue
                    if offset <= onset:
                        continue
                    if cur_onset is None:
                        cur_onset = onset
                        cur_offset = offset
                        continue
                    # Merge true overlaps and tiny numerical boundary collisions.
                    if onset <= cur_offset + 1e-7:
                        cur_offset = max(cur_offset, offset)
                    else:
                        merged_rows.append(
                            {
                                "event_label": event_label,
                                "onset": cur_onset,
                                "offset": cur_offset,
                                "filename": filename,
                            }
                        )
                        cur_onset = onset
                        cur_offset = offset
                if cur_onset is not None:
                    merged_rows.append(
                        {
                            "event_label": event_label,
                            "onset": cur_onset,
                            "offset": cur_offset,
                            "filename": filename,
                        }
                    )
            return pd.DataFrame(
                merged_rows, columns=["event_label", "onset", "offset", "filename"]
            )

        raw_result = pd.read_csv(file_path)
        det_rows = []
        for _, row in raw_result.iterrows():
            fname = row["Audiofilename"]
            det_rows.append(
                {
                    "event_label": "VAL@%s" % (get_class(fname)),
                    "onset": float(row["Starttime"]),
                    "offset": float(row["Endtime"]),
                    "filename": os.path.basename(fname).replace(".wav", ".csv"),
                }
            )

        det_df = pd.DataFrame(
            det_rows, columns=["event_label", "onset", "offset", "filename"]
        )
        merged_df = merge_overlapping_events(det_df)
        if len(merged_df) != len(det_df):
            print(
                f"[PSDS sanitize] {os.path.basename(file_path)}: "
                f"{len(det_df)} -> {len(merged_df)} events after merging overlaps"
            )
        merged_df.to_csv(save_path, sep="\t", index=False)

    def convert_eval_val(self):
        from glob import glob

        for file in glob("*/Eval_VAL_*.csv"):
            self.convert_single_file(
                file,
                os.path.join(os.path.dirname(file), "PSDS_" + os.path.basename(file)),
            )

    def calculate_psds(self):
        from glob import glob
        from psds_eval import PSDSEval, plot_psd_roc, plot_per_class_psd_roc

        dtc_threshold = 0.5
        gtc_threshold = 0.5
        cttc_threshold = 0.3
        alpha_ct = 0.0
        alpha_st = 0.0
        max_efpr = 100
        ground_truth_csv = os.path.join(
            _FOLDER_PATH_, "eval_meta/subset_gt.csv"
        )
        metadata_csv = os.path.join(
            _FOLDER_PATH_, "eval_meta/subset_meta.csv"
        )
        gt_table = pd.read_csv(ground_truth_csv, sep="\t")
        meta_table = pd.read_csv(metadata_csv, sep="\t")
        psds_eval = PSDSEval(
            dtc_threshold,
            gtc_threshold,
            cttc_threshold,
            ground_truth=gt_table,
            metadata=meta_table,
        )
        for file in glob("*/PSDS_Eval_*.csv"):
            det_t = pd.read_csv(os.path.join(file), sep="\t")
            psds_eval.add_operating_point(det_t)
        psds = psds_eval.psds(alpha_ct, alpha_st, max_efpr)
        print(f"\nPSDS-Score: {psds.value:.5f}")
        print("Saving pickle!")
        save_pickle(psds, "psds.pkl")
        plot_psd_roc(psds, filename="roc.png")
        tpr_vs_fpr, _, tpr_vs_efpr = psds_eval.psd_roc_curves(alpha_ct=alpha_ct)
        plot_per_class_psd_roc(
            tpr_vs_fpr,
            psds_eval.class_names,
            title="Per-class TPR-vs-FPR PSDROC",
            xlabel="FPR",
            filename="per_class_1.png",
        )
        save_pickle(tpr_vs_fpr, "tpr_vs_fpr.pkl")
        save_pickle(psds_eval.class_names, "class_names.pkl")
        plot_per_class_psd_roc(
            tpr_vs_efpr,
            psds_eval.class_names,
            title="Per-class TPR-vs-eFPR PSDROC",
            xlabel="eFPR",
            filename="per_class_2.png",
        )
        save_pickle(tpr_vs_efpr, "tpr_vs_efpr.pkl")
        self.log("psds", psds.value)

    def test_epoch_end(self, outputs: List[Any]):
        # self.split_long_segments_based_on_energy() # TODO checkout if you need this function
        import gc
        
        # 【关键诊断】Load GT first to verify alignment with predictions
        print("\n" + "="*80)
        print("【时间对齐诊断】Loading GT annotations for alignment check...")
        print("="*80)
        
        val_path = self.hparams.path.eval_dir
        if val_path[-1] != "/":
            val_path += "/"
        
        # Try to load one GT file as sample
        gt_files = glob.glob(val_path + "*.txt")
        if gt_files:
            sample_file = gt_files[0]
            print(f"\n[DEBUG] Sample GT file: {os.path.basename(sample_file)}")
            try:
                gt_sample = pd.read_csv(sample_file, sep='\t', header=0)
                if len(gt_sample) > 0 and 'Starttime' in gt_sample.columns:
                    print(f"[DEBUG] GT time range (sample):")
                    gt_times = gt_sample['Starttime'].values
                    print(f"  Min GT start: {gt_times.min():.3f}s, Max GT start: {gt_times.max():.3f}s")
                    print(f"  Sample events (first 3):")
                    for i in range(min(3, len(gt_sample))):
                        row = gt_sample.iloc[i]
                        if 'Endtime' in row.index:
                            print(f"    {row.get('event_label', 'UNK')}: [{row['Starttime']:.3f}s - {row['Endtime']:.3f}s]")
            except Exception as e:
                print(f"[DEBUG] Could not load GT sample: {e}")
        print("="*80 + "\n")
        
        canonical_results = {}
        for k in self.onset_offset.keys():
            # 【内存优化】Convert Python lists to numpy arrays ONLY at final stage (not during accumulation)
            # This avoids repeated full copies during long multi-file processing
            name_arr = np.array(self.onset_offset[k]["name_list"], dtype=object)
            onset_arr = np.array(self.onset_offset[k]["onset_list"], dtype=np.float32)
            offset_arr = np.array(self.onset_offset[k]["offset_list"], dtype=np.float32)
            
            df_out_raw = pd.DataFrame(
                {
                    "Audiofilename": [
                        os.path.basename(x) for x in name_arr
                    ],
                    "Starttime": onset_arr,
                    "Endtime": offset_arr,
                }
            )
            df_out, sanitize_stats = self._sanitize_prediction_dataframe(
                df_out_raw,
                scope=f"eval_raw@{k}",
            )
            os.makedirs(str(k), exist_ok=True)
            csv_path = "%s/Eval_raw.csv" % k
            df_out.to_csv(csv_path, index=False)
            
            # 【调试日志】Prediction Alignment Diagnosis
            print("\n" + "="*80)
            print(f"【预测对齐诊断】 Threshold: {k}")
            print("="*80)
            
            # 样例预测（前3条）
            if len(df_out) > 0:
                print("\n[DEBUG] Sample Predictions (first 3):")
                for i in range(min(3, len(df_out))):
                    row = df_out.iloc[i]
                    print(f"  {i+1}. File={row['Audiofilename']}, Start={row['Starttime']:.4f}s, End={row['Endtime']:.4f}s")
            else:
                print("[DEBUG] No predictions generated!")
            
            # 时间范围统计
            if len(onset_arr) > 0:
                starts = df_out["Starttime"].to_numpy(dtype=np.float32) if len(df_out) > 0 else np.zeros((0,), dtype=np.float32)
                ends = df_out["Endtime"].to_numpy(dtype=np.float32) if len(df_out) > 0 else np.zeros((0,), dtype=np.float32)
                print(f"\n[DEBUG] Time Range Statistics (AFTER FIX - should be in seconds):")
                if len(starts) > 0:
                    print(f"  Start times: min={starts.min():.3f}s, max={starts.max():.3f}s, mean={starts.mean():.3f}s")
                    print(f"  End times:   min={ends.min():.3f}s, max={ends.max():.3f}s, mean={ends.mean():.3f}s")
                print(f"  Total predictions: {len(df_out)}")
                duration_violations = []
                for stat in sanitize_stats:
                    duration = stat["audio_duration_sec"]
                    if duration is None:
                        continue
                    file_rows = df_out[df_out["Audiofilename"] == stat["audio_name"]]
                    if len(file_rows) == 0:
                        continue
                    file_max_end = float(file_rows["Endtime"].max())
                    if file_max_end > duration + 1e-4:
                        duration_violations.append((stat["audio_name"], file_max_end, duration))
                if duration_violations:
                    for audiofile, file_max_end, duration in duration_violations[:3]:
                        print(
                            f"\n  ❌ [ERROR] End time exceeds duration for {audiofile}: "
                            f"{file_max_end:.3f}s > {duration:.3f}s"
                        )
                    if len(duration_violations) > 3:
                        print(f"  ... and {len(duration_violations) - 3} more duration violations")
                elif len(ends) > 0:
                    print(f"\n  ✓ [OK] All prediction ends stay within per-file audio durations")
            
            # 检查非法区间
            invalid_count = 0
            for idx, (st, et) in enumerate(zip(df_out["Starttime"], df_out["Endtime"])):
                if st >= et:
                    if invalid_count < 3:  # 仅显示前3个
                        print(f"\n  ❌ [ERROR] Invalid segment {idx}: start={st:.4f} >= end={et:.4f}")
                    invalid_count += 1
            if invalid_count > 3:
                print(f"  ... and {invalid_count - 3} more invalid segments")
            
            # 标签/音频文件集合
            unique_files = df_out['Audiofilename'].unique()
            print(f"\n[DEBUG] Unique audio files in predictions: {len(unique_files)}")
            if len(unique_files) <= 5:
                for f in unique_files:
                    print(f"  - {f}")
            else:
                for f in unique_files[:3]:
                    print(f"  - {f}")
                print(f"  ... and {len(unique_files)-3} more files")
            
            print("="*80 + "\n")
            
            # 【内存优化】Explicitly delete large intermediate arrays to prevent memory fragmentation
            del name_arr, onset_arr, offset_arr, df_out_raw, df_out
            gc.collect()
            
            # Evaluate only the canonical frozen post-processing path.
            canonical_results[str(k)] = self._run_canonical_eval(alpha=k)

        print("Frozen Eval Result(s): ")
        print(canonical_results)
        final_result = next(iter(canonical_results.values())) if canonical_results else {}
        for metric_name, metric_value in final_result.items():
            self.log(str(metric_name), metric_value)
        
        # 【内存优化】Clear accumulated onset_offset data structure
        self.onset_offset.clear()
        self._clear_datamodule_runtime_caches(split="test")
        gc.collect()
        
        # New evaluation method
        self.convert_eval_val()
        self.calculate_psds()

    def on_epoch_end(self):
        # reset metrics at the end of every epoch
        pass

    def on_validation_epoch_end(self):
        # Validation can leave many small cached numpy slices/mmap handles behind.
        # Clearing them at epoch boundaries is cheaper than carrying them into the next epoch.
        self._clear_datamodule_runtime_caches(split="fit")

    def on_after_backward(self):
        if self._logged_primary_gradients:
            return
        primary_encoder = getattr(self.net, "primary_encoder", self.net)
        if primary_encoder.__class__.__name__ != "CRNNEncoder":
            return
        gradient_stats = self._primary_encoder_gradient_stats()
        if not gradient_stats:
            return
        summary_parts = []
        for block_name, param_name, grad_norm in gradient_stats:
            if grad_norm is None:
                summary_parts.append(f"{block_name}=None ({param_name})")
            else:
                summary_parts.append(f"{block_name}={grad_norm:.6e} ({param_name})")
        print("[CRNN sanity] first backward gradient norms:", " | ".join(summary_parts))
        self._logged_primary_gradients = True

    def configure_optimizers(self):
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        See examples here:
            https://pytorch-lightning.readthedocs.io/en/latest/common/lightning_module.html#configure-optimizers
        """
        backbone_lr = getattr(self.hparams.train, "backbone_lr", self.hparams.train.lr_rate)

        backbone_params = []
        head_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if self._is_backbone_parameter_name(name):
                backbone_params.append(param)
            else:
                head_params.append(param)

        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": backbone_lr})
        if head_params:
            param_groups.append({"params": head_params, "lr": self.hparams.train.lr_rate})

        optim = torch.optim.Adam(param_groups, lr=self.hparams.train.lr_rate)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer=optim,
            gamma=self.hparams.train.scheduler_gamma,
            step_size=self.hparams.train.scheduler_step_size,
        )
        return [optim], [lr_scheduler]

    # def merging_segment(self, pos_onset_offset, neg_min_length, max_len):
    #     onset, offset = [], []
    #     i = 0
    #     while(i < len(pos_onset_offset)):

    #         if(i >= len(pos_onset_offset) - 1): return onset, offset

    #         on, off = pos_onset_offset[i]
    #         on_next, off_next = pos_onset_offset[i+1]
    #         # on_next_next, off_next_next = pos_onset_offset[i+2]

    #         # if(is_all_negative(on, off)): continue
    #         # Divide big segment into small segments
    #         if((off_next-on) * self.fps < 1.2*max_len or (on_next-off) * self.fps < 0.8 * neg_min_length):
    #             onset.append(on)
    #             offset.append(off_next)
    #             while((off_next-on) * self.fps < 1.2*max_len or (on_next-off) * self.fps < 0.8 * neg_min_length):
    #                 i += 1
    #                 offset[-1] = off_next
    #                 off = off_next
    #                 on_next, off_next = pos_onset_offset[i+1]
    #             print("merge", (off_next-on) * self.fps, (on_next-off) * self.fps, max_len, neg_min_length)

    #         # Do not change this segment
    #         else:
    #             onset.append(on)
    #             offset.append(off)
    #         i += 1

    #     return onset, offset

    def merging_segment(self, pos_onset_offset, neg_min_length, max_len):
        onset, offset = [], []
        i = 0
        # fps = 1
        while i <= len(pos_onset_offset) - 1:  # TODO
            if i >= len(pos_onset_offset) - 1:
                # TODO
                on, off = pos_onset_offset[i]
                onset.append(on)
                offset.append(off)
                return onset, offset

            on, off = pos_onset_offset[i]
            on_next, off_next = pos_onset_offset[i + 1]

            if (off_next - on) * self.fps < max_len or (
                on_next - off
            ) * self.fps < 0.5 * neg_min_length:
                onset.append(on)
                offset.append(off_next)
                while (off_next - on) * self.fps < max_len or (
                    on_next - off
                ) * self.fps < 0.5 * neg_min_length:
                    i += 1
                    if not i < len(pos_onset_offset) - 1:
                        break  # TODO
                    offset[-1] = off_next
                    off = off_next
                    on_next, off_next = pos_onset_offset[i + 1]
                print(
                    "merge",
                    (off_next - on) * self.fps,
                    (on_next - off) * self.fps,
                    max_len,
                    neg_min_length,
                )
            # Do not change this segment
            else:
                onset.append(on)
                offset.append(off)
            i += 1

        return onset, offset

    def remove_long_segment(self, pos_onset_offset, neg_min_length, max_len):
        onset, offset = [], []
        i = 0
        while i < len(pos_onset_offset):
            if i >= len(pos_onset_offset) - 1:
                break
            on, off = pos_onset_offset[i]
            if (off - on) * self.fps > 2 * max_len:
                print(
                    "-remove",
                    (off - on) * self.fps,
                    max_len,
                    (off - on) * self.fps / (2 * max_len),
                )
            else:
                onset.append(on)
                offset.append(off)
            i += 1
        return onset, offset

    def padding_tail(self, pos_onset_offset, padding_len):
        onset, offset = [], []
        i = 0
        while i < len(pos_onset_offset):
            if i == 0:
                i += 1
                continue
            if i >= len(pos_onset_offset) - 1:
                break

            prev_on, prev_off = pos_onset_offset[i - 1]
            on, off = pos_onset_offset[i]
            next_on, next_off = pos_onset_offset[i + 1]

            if (
                next_on - off > 0.1 + 2 * padding_len
                and on - prev_off > 0.1 + 2 * padding_len
            ):
                onset.append(on - padding_len)
                offset.append(off + padding_len)
                print("++padding", on, off, padding_len)
            else:
                onset.append(on)
                offset.append(off)
            i += 1
        return onset, offset

    def splitting_segment(self, pos_onset_offset, neg_onset_offset, max_len):
        def merge(_onset, _offset):
            """Devide the predicted positive segment into smaller ones based on negative segment estimation

            Args:
                _onset (_type_): on set of one predicted positive segment
                _offset (_type_): off set of one predicted positive segment

            Returns:
                _type_: _description_
            """
            ret_onset, ret_offset = [], []
            breakpoints = []
            for neg_on, neg_off in neg_onset_offset:
                if neg_on > _onset and neg_off < _offset:
                    breakpoints.append((neg_on, neg_off))
                elif neg_on > _offset:
                    break
            _on = _onset
            for break_on, break_off in breakpoints:
                _off = break_on
                ret_onset.append(_on)
                ret_offset.append(_off)
                _on = break_off
            return ret_onset, ret_offset

        def is_all_negative(_onset, _offset):
            """(Abandoned) If segment is classified as negative, remove this segment

            Args:
                _onset (_type_): _description_
                _offset (_type_): _description_

            Returns:
                _type_: _description_
            """
            for neg_on, neg_off in neg_onset_offset:
                if neg_on < _onset and neg_off > _offset:
                    print("all negative")
                    return True
                elif neg_on > _offset:
                    break
            return False

        onset, offset = [], []
        for on, off in pos_onset_offset:
            # if(is_all_negative(on, off)): continue
            # Divide big segment into small segments
            if (off - on) * self.fps > max_len * 2:  # TODO hard code here
                print(
                    "> splitting",
                    (off - on) * self.fps,
                    max_len * 2,
                    (off - on) * self.fps / (max_len * 2),
                )
                new_onset, new_offset = merge(on, off)
                onset.extend(new_onset)
                offset.extend(new_offset)
            # Do not change this segment
            else:
                onset.append(on)
                offset.append(off)
        return onset, offset

    def split_long_segments_based_on_energy(self):
        print("Splitting long segmetns!!!!!!!")
        name_arr_temp, onset_arr_temp, offset_arr_temp = [], [], []
        for i in range(self.name_arr.shape[0]):
            name, max_len, onset, offset = (
                self.name_arr[i],
                self.max_len_arr[i],
                self.onset_arr[i],
                self.offset_arr[i],
            )
            # Split long segment based on their energy
            if "ML_126376" in name and (offset - onset) * self.fps > 2 * max_len:
                print((offset - onset) * self.fps / max_len)
                x, sr = librosa.load(
                    name, offset=onset, duration=offset - onset, sr=None
                )
                rms = librosa.feature.rms(y=x)
                rms = rms / np.max(rms)
                rms = rms[0, ...]
                peaks, _ = find_peaks(rms)
                _, weight, start, end = peak_widths(rms, peaks, rel_height=0.5)

                start *= 512 / sr
                end *= 512 / sr
                start += onset
                end += onset

                threshold = np.max(weight) / 2
                start = start[weight > threshold]
                end = end[weight > threshold]
                start[0] = onset
                end[-1] = offset
                for s, e in zip(start, end):
                    name_arr_temp.append(name)
                    onset_arr_temp.append(s)
                    offset_arr_temp.append(e)
            else:
                name_arr_temp.append(name)
                onset_arr_temp.append(onset)
                offset_arr_temp.append(offset)
        self.name_arr, self.onset_arr, self.offset_arr = (
            np.array(name_arr_temp),
            np.array(onset_arr_temp),
            np.array(offset_arr_temp),
        )

    def log_result(self, overall_scores, scores_per_set, scores_per_audiofile, name):
        self.log_final_result(overall_scores, name)
        self.log_result_for_each_set(scores_per_set, name)
        self.log_result_for_each_audio_file(scores_per_audiofile, name)

    def log_final_result(self, overall_scores, name="test"):
        for v in overall_scores.keys():
            overall_scores[v] = overall_scores[v].item()
        for k in overall_scores.keys():
            self.log("%s-overall_scores/%s" % (name, k), overall_scores[k])

    def log_result_for_each_set(self, scores_per_set, name="test"):
        cache = {}
        for dataset in scores_per_set.keys():
            for k in scores_per_set[dataset].keys():
                cache["%s/%s" % (k, dataset)] = scores_per_set[dataset][k]
        for k in cache.keys():
            self.log("%s-each_set_scores/%s" % (name, k), cache[k])

    def log_result_for_each_audio_file(self, scores_per_audio_file, name="test"):
        cache = {}
        for audiofile in scores_per_audio_file.keys():
            for k in scores_per_audio_file[audiofile].keys():
                cache[
                    "%s/%s" % (k, os.path.basename(audiofile))
                ] = scores_per_audio_file[audiofile][k]
        for k in cache.keys():
            self.log("%s-each_audiofile/%s" % (name, k), cache[k])

    def _evaluate_prediction_file(self, evaluation_file, dataset, team_name, save_path):
        from src.utils.evaluation import evaluate

        val_path = self.hparams.path.eval_dir
        if val_path[-1] != "/":
            val_path += "/"

        return evaluate(evaluation_file, val_path, team_name, dataset, save_path)

    def _run_canonical_eval(self, dataset="VAL", alpha=0.9):
        from src.utils.postprocessing_interface import run_postprocessing

        save_path = "%s" % alpha
        raw_evaluation_file = "%s/Eval_raw.csv" % alpha
        print("Before preprocessing: ")
        raw_scores = self._evaluate_prediction_file(
            raw_evaluation_file,
            dataset=dataset,
            team_name="Baseline_unprocessed",
            save_path=save_path,
        )
        self.log_result(
            raw_scores[0],
            scores_per_set=raw_scores[2],
            scores_per_audiofile=raw_scores[3],
            name="No_Post",
        )

        postproc_mode = str(getattr(self.hparams.eval, "postproc_mode", "post_proc_new"))
        postproc_param = float(getattr(self.hparams.eval, "postproc_param", 0.2))
        if postproc_mode in {"none", "raw"}:
            print("******************FROZEN EVAL RESULT*****************")
            print(raw_scores[0], "No_Post")
            return raw_scores[0]
        new_evaluation_file, log_name = run_postprocessing(
            mode=postproc_mode,
            val_path=self.hparams.path.eval_dir.rstrip("/") + "/",
            raw_evaluation_file=raw_evaluation_file,
            dataset=dataset,
            param=postproc_param,
            alpha=str(alpha),
        )

        self._sanitize_prediction_csv(
            new_evaluation_file,
            scope=f"postproc@{alpha}@{postproc_mode}",
        )
        post_scores = self._evaluate_prediction_file(
            new_evaluation_file,
            dataset=dataset,
            team_name=log_name,
            save_path=save_path,
        )
        print("******************FROZEN EVAL RESULT*****************")
        print(post_scores[0], f"{postproc_mode}({postproc_param:.2f})")
        self.log_result(
            post_scores[0],
            post_scores[2],
            post_scores[3],
            name=log_name,
        )
        return post_scores[0]

    def post_process_test(self, dataset="TEST", alpha=0.9):
        from src.utils.evaluation import evaluate
        from src.utils.post_proc import post_processing

        test_path = self.hparams.path.test_dir
        if test_path[-1] != "/":
            test_path += "/"

        evaluation_file = "%s/Eval_raw.csv" % alpha
        save_path = "%s" % alpha

        best_result = None
        for threshold in np.arange(0.1, 0.9, 0.1):
            print("Threshold %s" % threshold)
            team_name = "Baseline" + str(threshold)
            new_evaluation_file = "%s/Eval_%s_threshold_ada_postproc_%s.csv" % (
                alpha,
                dataset,
                threshold,
            )
            post_processing(
                test_path,
                evaluation_file,
                new_evaluation_file,
                threshold=threshold,
                min_duration_sec=0.1,
            )

    def post_process_new_test(self, dataset="TEST", alpha=0.9):
        from src.utils.evaluation import evaluate
        from src.utils.post_proc_new import post_processing

        test_path = self.hparams.path.test_dir
        if test_path[-1] != "/":
            test_path += "/"

        evaluation_file = "%s/Eval_raw.csv" % alpha
        save_path = "%s" % alpha

        best_result = None
        for threshold_length in np.arange(0.05, 0.25, 0.05):
            team_name = "Baseline" + str(threshold_length)
            print("Threshold length %s" % threshold_length)
            new_evaluation_file = "%s/Eval_%s_threshold_fix_length_postproc_%s.csv" % (
                alpha,
                dataset,
                threshold_length,
            )
            post_processing(
                test_path,
                evaluation_file,
                new_evaluation_file,
                threshold_length=threshold_length,
            )

    def post_process(self, dataset="VAL", alpha=0.9):
        from src.utils.evaluation import evaluate
        from src.utils.post_proc import post_processing

        val_path = self.hparams.path.eval_dir
        if val_path[-1] != "/":
            val_path += "/"

        evaluation_file = "%s/Eval_raw.csv" % alpha
        save_path = "%s" % alpha

        print("Before preprocessing: ")
        team_name = "Baseline_unprocessed"

        (
            overall_scores,
            individual_file_result,
            scores_per_set,
            scores_per_audiofile,
        ) = evaluate(evaluation_file, val_path, team_name, dataset, save_path)

        # if(alpha == 0.9):
        #     self.log("fmeasure_no_postprocessing", overall_scores["fmeasure"])
        #     wandb.log({"fmeasure_no_postprocessing":overall_scores["fmeasure"]})

        self.log_result(
            overall_scores,
            scores_per_set=scores_per_set,
            scores_per_audiofile=scores_per_audiofile,
            name="No_Post",
        )

        best_result = None
        thresholds = getattr(self.hparams.eval, "postproc_thresholds", None)
        if thresholds is None:
            thresholds = np.arange(0.2, 0.6, 0.1)
        thresholds = [float(x) for x in thresholds]
        for threshold in thresholds:
            print("Threshold %s" % threshold)
            team_name = "Baseline" + str(threshold)
            new_evaluation_file = "%s/Eval_%s_threshold_ada_postproc_%s.csv" % (
                alpha,
                dataset,
                threshold,
            )
            post_processing(
                val_path,
                evaluation_file,
                new_evaluation_file,
                threshold=threshold,
                min_duration_sec=0.1,
            )
            (
                overall_scores,
                individual_file_result,
                scores_per_set,
                scores_per_audiofile,
            ) = evaluate(new_evaluation_file, val_path, team_name, dataset, save_path)
            if (
                best_result is None
                or best_result[0]["fmeasure"] < overall_scores["fmeasure"]
            ):
                best_result = (
                    overall_scores,
                    individual_file_result,
                    threshold,
                    scores_per_set,
                    scores_per_audiofile,
                )
        print("******************BEST RESULT*****************")
        for k in best_result[1].keys():
            print(k, best_result[1][k])
        print(best_result[0], best_result[2])
        self.log_result(
            best_result[0],
            best_result[3],
            best_result[4],
            name="proc_thresh_minlen_%.2f" % (threshold),
        )
        return best_result[0]

    def post_process_new(self, dataset="VAL", alpha=0.9):
        from src.utils.evaluation import evaluate
        from src.utils.post_proc_new import post_processing

        val_path = self.hparams.path.eval_dir
        if val_path[-1] != "/":
            val_path += "/"

        evaluation_file = "%s/Eval_raw.csv" % alpha
        save_path = "%s" % alpha

        best_result = None
        min_durations = getattr(self.hparams.eval, "postproc_min_durations", None)
        if min_durations is None:
            min_durations = np.arange(0.05, 0.25, 0.05)
        min_durations = [float(x) for x in min_durations]
        for threshold_length in min_durations:
            team_name = "Baseline" + str(threshold_length)
            print("Threshold length %s" % threshold_length)
            new_evaluation_file = "%s/Eval_%s_threshold_fix_length_postproc_%s.csv" % (
                alpha,
                dataset,
                threshold_length,
            )
            post_processing(
                val_path,
                evaluation_file,
                new_evaluation_file,
                threshold_length=threshold_length,
            )
            (
                overall_scores,
                individual_file_result,
                scores_per_set,
                scores_per_audiofile,
            ) = evaluate(new_evaluation_file, val_path, team_name, dataset, save_path)
            if (
                best_result is None
                or best_result[0]["fmeasure"] < overall_scores["fmeasure"]
            ):
                best_result = (
                    overall_scores,
                    individual_file_result,
                    threshold_length,
                    scores_per_set,
                    scores_per_audiofile,
                )
        print("******************BEST RESULT*****************")
        for k in best_result[1].keys():
            print(k, best_result[1][k])
        print(best_result[0], best_result[2])

        # self.log_final_result(best_result[0], name="proc_by_length_%.2f" % (threshold_length))
        self.log_result(
            best_result[0],
            best_result[3],
            best_result[4],
            name="proc_by_length_%.2f" % (threshold_length),
        )
        return best_result[0]

    def get_probability(self, proto_pos, neg_proto, query_set_out):

        """Calculates the  probability of each query point belonging to either the positive or negative class
        Args:
        - x_pos : Model output for the positive class
        - neg_proto : Negative class prototype calculated from randomly chosed 100 segments across the audio file
        - query_set_out:  Model output for the first 8 samples of the query set

        Out:
        - Probabiility array for the positive class
        """

        prototypes = torch.stack([proto_pos, neg_proto]).squeeze(1)
        dists = self.euclidean_dist(query_set_out, prototypes)
        # dists = self.cosine_dist(query_set_out, prototypes)
        """  Taking inverse distance for converting distance to probabilities"""
        logits = -dists

        prob = torch.softmax(logits, dim=1)
        inverse_dist = torch.div(1.0, dists)

        # prob = torch.softmax(inverse_dist,dim=1)
        """  Probability array for positive class"""
        prob_pos = prob[:, 0]

        return prob_pos.detach().cpu().tolist()

    def get_probability_old(self, x_pos, neg_proto, query_set_out):
        """Calculates the  probability of each query point belonging to either the positive or negative class
        Args:
        - x_pos : Model output for the positive class
        - neg_proto : Negative class prototype calculated from randomly chosed 100 segments across the audio file
        - query_set_out:  Model output for the first 8 samples of the query set

        Out:
        - Probabiility array for the positive class
        """
        pos_prototype = x_pos.mean(0)
        prototypes = torch.stack([pos_prototype, neg_proto])
        dists = self.euclidean_dist(query_set_out, prototypes)
        # dists = self.cosine_dist(query_set_out,prototypes)
        """  Taking inverse distance for converting distance to probabilities"""
        inverse_dist = torch.div(1.0, dists)
        prob = torch.softmax(inverse_dist, dim=1)
        """  Probability array for positive class"""
        prob_pos = prob[:, 0]
        return prob_pos.detach().cpu().tolist()

    # def concate_mask(self, x, mask):
    #     import ipdb; ipdb.set_trace()
    #     return x

    def concate_mask(self, x, mask):
        # mask: [1, 128]
        # x: [1, 60, 148]
        pad_length = x.size(2) - mask.size(1)
        mask = F.pad(mask, (0, pad_length))
        mask = mask.unsqueeze(1).expand(x.size(0), x.size(1), -1)
        return torch.cat(
            [x.unsqueeze(1), mask.unsqueeze(1)], axis=1
        )  # concatenate on the channel dimension

    def _median_filter_1d(self, arr, kernel_size):
        if kernel_size is None or kernel_size <= 1:
            return arr
        if kernel_size % 2 == 0:
            kernel_size += 1
        pad = kernel_size // 2
        padded = np.pad(arr, (pad, pad), mode="edge")
        try:
            windows = np.lib.stride_tricks.sliding_window_view(padded, kernel_size)
            return np.median(windows, axis=-1)
        except AttributeError:
            out = np.empty_like(arr)
            for i in range(len(arr)):
                out[i] = np.median(padded[i : i + kernel_size])
            return out

    def _normalize_timeline_mode(self, timeline_mode):
        if timeline_mode == "legacy_flat":
            return "legacy"
        return timeline_mode

    def _normalize_overlap_aggregation(self, overlap_aggregation):
        if overlap_aggregation is None:
            overlap_aggregation = getattr(self.hparams.eval, "overlap_aggregation", "max")
        overlap_aggregation = str(overlap_aggregation).lower()
        if overlap_aggregation not in {"mean", "max"}:
            raise ValueError(f"Unsupported overlap_aggregation: {overlap_aggregation}")
        return overlap_aggregation

    def _build_reconstructed_time_axis(
        self,
        num_windows,
        token_count,
        query_base_frame,
        hop_seg,
        patch_stride_frames,
        frame_sec,
        query_window_starts=None,
    ):
        if num_windows <= 0 or token_count <= 0:
            return np.zeros((0,), dtype=np.float32)
        if query_window_starts is not None and len(query_window_starts) == num_windows:
            start_frames = np.asarray(query_window_starts, dtype=np.int64)
        else:
            start_frames = query_base_frame + np.arange(num_windows, dtype=np.int64) * int(hop_seg)
        axis = []
        for window_idx in range(num_windows):
            window_start_frame = int(start_frames[window_idx])
            token_frames = window_start_frame + np.arange(token_count) * patch_stride_frames
            axis.extend((token_frames * frame_sec).tolist())
        return np.asarray(axis, dtype=np.float32)

    def _project_probs_to_global_grid(
        self,
        prob_windows,
        query_window_starts,
        query_window_len_frames,
        patch_stride_frames,
        patch_kernel_frames,
        frame_sec,
        overlap_aggregation=None,
    ):
        if prob_windows.size == 0 or len(query_window_starts) == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, {"grid_start_frame": 0, "grid_end_frame": 0, "grid_coverage_ratio": 0.0}

        num_windows, token_count = prob_windows.shape
        query_window_starts = np.asarray(query_window_starts, dtype=np.int64).reshape(-1)
        if len(query_window_starts) != num_windows:
            raise ValueError(
                f"query_window_starts length mismatch: {len(query_window_starts)} vs {num_windows}"
            )

        global_start = int(np.min(query_window_starts))
        global_end = int(np.max(query_window_starts + int(query_window_len_frames)))
        global_end = max(global_end, global_start + 1)
        total_frames = global_end - global_start

        grid_count = np.zeros(total_frames, dtype=np.float64)
        aggregation = self._normalize_overlap_aggregation(overlap_aggregation)
        if aggregation == "mean":
            grid_accum = np.zeros(total_frames, dtype=np.float64)
        else:
            grid_accum = np.full(total_frames, -np.inf, dtype=np.float64)

        use_conv_geometry = patch_stride_frames > 0 and patch_kernel_frames > 0
        token_edges = None
        if not use_conv_geometry and token_count > 0:
            token_edges = np.linspace(0, query_window_len_frames, token_count + 1)

        for window_idx, window_start in enumerate(query_window_starts.tolist()):
            for token_idx in range(token_count):
                if use_conv_geometry:
                    local_start = token_idx * patch_stride_frames
                    local_end = min(local_start + patch_kernel_frames, query_window_len_frames)
                else:
                    local_start = int(np.floor(token_edges[token_idx]))
                    local_end = int(np.ceil(token_edges[token_idx + 1]))
                if local_start >= query_window_len_frames:
                    break
                local_end = max(local_end, local_start + 1)

                abs_start = int(window_start + local_start)
                abs_end = int(min(window_start + local_end, global_end))
                rel_start = max(abs_start - global_start, 0)
                rel_end = max(min(abs_end - global_start, total_frames), rel_start + 1)

                prob_val = float(prob_windows[window_idx, token_idx])
                if aggregation == "mean":
                    grid_accum[rel_start:rel_end] += prob_val
                else:
                    grid_accum[rel_start:rel_end] = np.maximum(
                        grid_accum[rel_start:rel_end], prob_val
                    )
                grid_count[rel_start:rel_end] += 1.0

        if aggregation == "mean":
            grid_prob = np.divide(
                grid_accum,
                grid_count,
                out=np.zeros_like(grid_accum, dtype=np.float64),
                where=grid_count > 0,
            ).astype(np.float32)
        else:
            grid_prob = np.where(grid_count > 0, grid_accum, 0.0).astype(np.float32)
        grid_time_axis = (global_start + np.arange(total_frames, dtype=np.float32)) * frame_sec
        coverage_ratio = float(np.mean(grid_count > 0)) if total_frames > 0 else 0.0
        return grid_prob, grid_time_axis, {
            "grid_start_frame": global_start,
            "grid_end_frame": global_end,
            "grid_coverage_ratio": coverage_ratio,
            "overlap_aggregation": aggregation,
        }

    def _encode_support_local_banks(self, pos_loader, device):
        support_banks = []
        pos_set_feat = torch.zeros(0, int(self.hparams.features.embedding_dim)).cpu()
        support_sample_count = 0
        for batch in tqdm(pos_loader):
            x, y = batch
            feat = self.net(x.to(device))
            seq_feat = self.net(x.to(device), return_sequence=True)
            if seq_feat.shape[-1] != feat.shape[-1] and hasattr(self.net, "proj"):
                seq_feat = self.net.proj(seq_feat)
            feat = feat.cpu()
            seq_feat = seq_feat.detach()

            if support_sample_count < 2:
                print(f"\n[DEBUG PROTOTYPE] Support Sample {support_sample_count}:")
                print(f"  Input shape (X_pos segment): {x.shape}  (batch_size, frames, features)")
                print(f"  Output shape (after forward): {feat.shape}  (batch_size, embedding_dim)")
                support_sample_count += 1

            feat_mean = feat.mean(dim=0).unsqueeze(0)
            pos_set_feat = torch.cat((pos_set_feat, feat_mean), dim=0)
            projected_seq = self.local_matcher.prepare_support_banks(
                [row for row in seq_feat],
                detach=True,
            )
            support_banks.extend(projected_seq)
        return pos_set_feat, support_banks

    def _encode_local_banks_from_tensor(self, segments: torch.Tensor, device, batch_size: int = 128):
        banks = []
        if segments is None or len(segments) == 0:
            return banks
        with torch.no_grad():
            for start in range(0, int(len(segments)), int(batch_size)):
                batch = segments[start : start + int(batch_size)].to(device)
                seq_feat = self.net(batch, return_sequence=True)
                if hasattr(self.net, "proj") and seq_feat.shape[-1] != int(self.hparams.features.embedding_dim):
                    seq_feat = self.net.proj(seq_feat)
                projected_seq = self.local_matcher.prepare_support_banks(
                    [row for row in seq_feat.detach()],
                    detach=True,
                )
                banks.extend(projected_seq)
        return banks

    def _encode_support_frame_reference(self, pos_loader, device):
        pos_set_feat = torch.zeros(0, int(self.hparams.features.embedding_dim)).cpu()
        seq_chunks = []
        shot_refs = []
        support_sample_count = 0
        with torch.no_grad():
            for batch in tqdm(pos_loader):
                x, y = batch
                feat = self.net(x.to(device))
                seq_feat = self.net(x.to(device), return_sequence=True)
                if seq_feat.shape[-1] != feat.shape[-1] and hasattr(self.net, "proj"):
                    seq_feat = self.net.proj(seq_feat)
                feat = feat.cpu()
                seq_feat = seq_feat.detach()

                if support_sample_count < 2:
                    print(f"\n[DEBUG FRAME REF] Support Sample {support_sample_count}:")
                    print(f"  Input shape (X_pos segment): {x.shape}  (batch_size, frames, features)")
                    print(f"  Output shape (after forward): {feat.shape}  (batch_size, embedding_dim)")
                    support_sample_count += 1

                feat_mean = feat.mean(dim=0).unsqueeze(0)
                pos_set_feat = torch.cat((pos_set_feat, feat_mean), dim=0)
                projected_rows = self.frame_ref_scorer.project_reference(seq_feat).detach()
                for row in projected_rows:
                    seq_chunks.append(row)
                    shot_refs.append(row.mean(dim=0).cpu())

        if len(seq_chunks) == 0:
            return pos_set_feat, None, []
        pos_ref = torch.cat(seq_chunks, dim=0).mean(dim=0).cpu()
        return pos_set_feat, pos_ref, shot_refs

    def _encode_frame_reference_from_tensor(self, segments: torch.Tensor, device, batch_size: int = 128):
        if segments is None or len(segments) == 0:
            return None, []
        seq_chunks = []
        shot_refs = []
        with torch.no_grad():
            for start in range(0, int(len(segments)), int(batch_size)):
                batch = segments[start : start + int(batch_size)].to(device)
                seq_feat = self.net(batch, return_sequence=True)
                if hasattr(self.net, "proj") and seq_feat.shape[-1] != int(self.hparams.features.embedding_dim):
                    seq_feat = self.net.proj(seq_feat)
                projected_rows = self.frame_ref_scorer.project_reference(seq_feat).detach()
                for row in projected_rows:
                    seq_chunks.append(row)
                    shot_refs.append(row.mean(dim=0).cpu())
        if len(seq_chunks) == 0:
            return None, []
        ref = torch.cat(seq_chunks, dim=0).mean(dim=0).cpu()
        return ref, shot_refs

    def _score_query_tokens_with_local_matcher(
        self,
        x_query_seq: torch.Tensor,
        support_banks,
        proto_neg: torch.Tensor = None,
        negative_banks=None,
    ):
        query_local = self.local_matcher.project_query(x_query_seq)
        d_pos = self.local_matcher.distance_projected(
            query_local,
            support_banks,
            topk=int(getattr(self.hparams.eval, "local_matcher_topk", self.local_matcher.default_topk)),
        )
        if self._local_matcher_use_negative_banks() and negative_banks is not None and len(negative_banks) > 0:
            d_neg = self.local_matcher.distance_projected(
                query_local,
                negative_banks,
                topk=int(getattr(self.hparams.eval, "local_matcher_topk", self.local_matcher.default_topk)),
            )
        else:
            neg_local = self.local_matcher.project_support(proto_neg.unsqueeze(0)).squeeze(0)
            d_neg = self.local_matcher.distance_to_projected_reference(query_local, neg_local)
        prob_pos = self.local_matcher.probabilities(d_pos=d_pos, d_neg=d_neg)
        return prob_pos

    def _score_query_tokens_with_frame_ref(self, x_query_seq: torch.Tensor, pos_ref: torch.Tensor, neg_ref: torch.Tensor):
        query_proj = self.frame_ref_scorer.project_query(x_query_seq)
        d_pos = self.frame_ref_scorer.distance_to_reference(query_proj, pos_ref.to(query_proj.device))
        d_neg = self.frame_ref_scorer.distance_to_reference(query_proj, neg_ref.to(query_proj.device))
        return self.frame_ref_scorer.probabilities(d_pos=d_pos, d_neg=d_neg)

    def evaluate_prototypes(
        self,
        X_pos,
        X_neg,
        X_query,
        hop_seg,
        strt_index_query=None,
        audio_name=None,
        query_window_starts=None,
    ):
        """
        Evaluate the model on query audio using prototype-based few-shot learning.
        
        If peak_filtering_enabled in eval_param config:
            - Uses median filter with kernel_size=51 (default, configurable)
            - Applies peak-based DOUBLE-THRESHOLD filtering for event detection:
              1. Low threshold (0.55): Relaxed extraction of candidate intervals
              2. High threshold (0.65): Strict peak validation - only keeps intervals with peaks >= high_threshold
              3. min_event_duration (0.05s): Filters out micro-events
            - Result: 80% F-measure, perfect recall (Recall=1.0), reduced false positives
            - Backwards compatible: also generates legacy single-threshold results
        
        If peak_filtering_enabled=False:
            - Reverts to legacy mode: simple single-threshold filtering across 0-1 in 0.05 steps
        
        Returns:
            dict: onset_offset_ret with event intervals for each threshold/configuration
        """
        # Avoid extra copies: keep tensors on CPU here and move only mini-batches to GPU.
        X_pos = torch.as_tensor(X_pos)
        Y_pos = torch.LongTensor(np.zeros(X_pos.shape[0]))
        X_neg = torch.as_tensor(X_neg)
        Y_neg = torch.LongTensor(np.zeros(X_neg.shape[0]))
        X_query = torch.as_tensor(X_query)
        Y_query = torch.LongTensor(np.zeros(X_query.shape[0]))

        # num_batch_query = len(Y_query) // self.hparams.eval.query_batch_size
        query_dataset = torch.utils.data.TensorDataset(X_query, Y_query)
        q_loader = torch.utils.data.DataLoader(
            dataset=query_dataset,
            batch_sampler=None,
            batch_size=self.hparams.eval.query_batch_size,
            shuffle=False,
        )
        # query_set_feat = torch.zeros(0, 48).cpu()
        # batch_samplr_pos = EpisodicBatchSampler(Y_pos, 2, 1, self.hparams.train.n_shot)
        pos_dataset = torch.utils.data.TensorDataset(X_pos, Y_pos)
        pos_loader = torch.utils.data.DataLoader(
            dataset=pos_dataset, batch_sampler=None
        )
        "List for storing the combined probability across all iterations"
        prob_comb = []
        emb_dim = self.hparams.features.embedding_dim
        pos_set_feat = torch.zeros(0, emb_dim).cpu()
        prob_time_axis = []

        device = self.device
        hop_mel = self.hparams.features.hop_mel
        sr = self.hparams.features.sr
        frame_sec = hop_mel / sr
        query_selection_mode = str(
            getattr(self.hparams.eval, "query_selection_mode", "all_windows_streaming")
        )
        token_stride_sec = None
        timeline_mode = self._normalize_timeline_mode(
            getattr(self.hparams.eval, "timeline_mode", "global_grid")
        )
        if hasattr(self.net, "get_token_time_stride_sec"):
            token_stride_sec = self.net.get_token_time_stride_sec(hop_mel, sr)
        patch_stride_frames = 1
        patch_kernel_frames = patch_stride_frames
        if hasattr(self.net, "backbone") and hasattr(self.net.backbone, "patch_embedding"):
            patch_embedding = self.net.backbone.patch_embedding
            stride = getattr(patch_embedding, "stride", None)
            if stride is not None:
                patch_stride_frames = int(stride[0] if isinstance(stride, tuple) else stride)
            kernel = getattr(patch_embedding, "kernel_size", None)
            if kernel is not None:
                patch_kernel_frames = int(kernel[0] if isinstance(kernel, tuple) else kernel)
        patch_stride_sec = patch_stride_frames * frame_sec
        query_seg_len_frames = int(X_query.shape[1]) if X_query.ndim >= 2 else 0
        query_base_frame = max(int(strt_index_query) - query_seg_len_frames // 2, 0)
        query_window_count = int(X_query.shape[0]) if X_query.ndim >= 1 else 0
        if query_window_starts is None or len(query_window_starts) == 0:
            query_window_starts = np.array(
                [query_base_frame + idx * int(hop_seg) for idx in range(query_window_count)],
                dtype=np.int64,
            )
        else:
            query_window_starts = np.asarray(query_window_starts, dtype=np.int64).reshape(-1)
        stream_all_query_windows = (
            query_selection_mode == "all_windows_streaming"
            and len(query_window_starts) > 0
        )
        global_grid_debug = {}
        use_local_matcher = self._local_matcher_eval_enabled()
        use_frame_ref = self._frame_ref_eval_enabled()
        print("Creating positive prototype")
        support_banks = []
        pos_ref = None
        frame_ref_shot_refs = []
        if use_local_matcher:
            pos_set_feat, support_banks = self._encode_support_local_banks(pos_loader, device)
        elif use_frame_ref:
            pos_set_feat, pos_ref, frame_ref_shot_refs = self._encode_support_frame_reference(pos_loader, device)
        else:
            support_sample_count = 0
            for batch in tqdm(pos_loader):
                x, y = batch
                feat = self.net(x.to(device))
                feat = feat.cpu()

                if support_sample_count < 2:
                    print(f"\n[DEBUG PROTOTYPE] Support Sample {support_sample_count}:")
                    print(f"  Input shape (X_pos segment): {x.shape}  (batch_size, frames, features)")
                    print(f"  Output shape (after forward): {feat.shape}  (batch_size, embedding_dim)")
                    print(f"  Token Stride configured: {token_stride_sec:.4f}s per frame" if token_stride_sec else "  Token Stride: NOT configured (will use hop_mel/sr)")
                    support_sample_count += 1

                feat_mean = feat.mean(dim=0).unsqueeze(0)
                pos_set_feat = torch.cat((pos_set_feat, feat_mean), dim=0)
        pos_proto = pos_set_feat.mean(dim=0)
        
        # 【L2 Feature Normalization】Maps embedding space to unit hypersphere
        # Fixes environment mismatch (gain, background noise) in few-shot learning
        l2_normalize = getattr(self.hparams.eval, "l2_normalize_features", False)
        if l2_normalize:
            import torch.nn.functional as F
            pos_proto = F.normalize(pos_proto.unsqueeze(0), p=2, dim=-1).squeeze(0)
            print("[L2 Normalization] Enabled - Support/Query features mapped to unit hypersphere")

        iterations = self.hparams.eval.iterations
        for i in range(iterations):
            prob_pos_iter = []
            prob_pos_window_chunks = []
            effective_query_window_starts = []
            neg_indices = torch.randperm(len(X_neg))[: self.hparams.eval.samples_neg]
            # import ipdb; ipdb.set_trace()
            X_neg_ind = X_neg[neg_indices]
            Y_neg_ind = Y_neg[neg_indices]
            # X_neg_ind = self.concate_mask(X_neg_ind, mask)
            feat_neg = self.net(X_neg_ind.to(device))
            feat_neg = feat_neg.detach().cpu()
            proto_neg = feat_neg.mean(dim=0)
            negative_banks = []
            neg_ref = None
            if use_local_matcher and self._local_matcher_use_negative_banks():
                neg_bank_cap = max(1, self._local_matcher_negative_bank_segments())
                X_neg_local = X_neg_ind[:neg_bank_cap] if len(X_neg_ind) > neg_bank_cap else X_neg_ind
                negative_banks = self._encode_local_banks_from_tensor(X_neg_local, device)
            elif use_frame_ref:
                neg_ref, _ = self._encode_frame_reference_from_tensor(X_neg_ind, device)
            print("Iteration number {}".format(i))
            if stream_all_query_windows:
                q_iterator = range(0, len(query_window_starts), self.hparams.eval.query_batch_size)
            else:
                q_iterator = q_loader
            for batch in tqdm(q_iterator):
                if stream_all_query_windows:
                    batch_starts = query_window_starts[
                        int(batch) : int(batch) + int(self.hparams.eval.query_batch_size)
                    ]
                    x_q, valid_batch_starts = self._load_query_patch_batch(
                        audio_name,
                        batch_starts,
                        query_seg_len_frames,
                    )
                    if x_q.shape[0] == 0:
                        continue
                    effective_query_window_starts.extend(valid_batch_starts.tolist())
                    x_q = x_q.to(device, non_blocking=True)
                else:
                    x_q, y_q = batch
                    x_q = x_q.to(device, non_blocking=True)
                # x_q = self.concate_mask(x_q, mask)
                x_query_seq = self.net(x_q, return_sequence=True)
                if x_query_seq.shape[-1] != pos_proto.shape[0] and hasattr(self.net, "proj"):
                    # Keep query/support in the same embedding space during test.
                    x_query_seq = self.net.proj(x_query_seq)

                # 【L2 Feature Normalization】Apply to negative prototype and query features
                if l2_normalize:
                    import torch.nn.functional as F
                    # Normalize proto_neg: (D,) → (1, D) → normalize → (D,)
                    proto_neg = F.normalize(proto_neg.unsqueeze(0), p=2, dim=-1).squeeze(0)
                    # Normalize x_query_seq: (B, T, D) → normalize over dim=-1 → (B, T, D)
                    x_query_seq = F.normalize(x_query_seq, p=2, dim=-1)

                if use_local_matcher:
                    prob_pos = self._score_query_tokens_with_local_matcher(
                        x_query_seq=x_query_seq,
                        support_banks=support_banks,
                        proto_neg=proto_neg,
                        negative_banks=negative_banks,
                    ).detach().cpu()
                elif use_frame_ref:
                    if pos_ref is None or neg_ref is None:
                        prob_pos = torch.zeros(
                            (x_query_seq.shape[0], x_query_seq.shape[1]),
                            dtype=x_query_seq.dtype,
                            device=x_query_seq.device,
                        ).detach().cpu()
                    else:
                        prob_pos = self._score_query_tokens_with_frame_ref(
                            x_query_seq=x_query_seq,
                            pos_ref=pos_ref,
                            neg_ref=neg_ref,
                        ).detach().cpu()
                else:
                    x_query_seq = x_query_seq.detach().cpu()
                    proto_neg = proto_neg.detach().cpu()
                    proto = torch.stack([pos_proto, proto_neg]).squeeze(0)  # (2, D)
                    dists = ((x_query_seq.unsqueeze(2) - proto.unsqueeze(0).unsqueeze(0)) ** 2).sum(-1)
                    prob = torch.softmax(-dists, dim=2)
                    prob_pos = prob[:, :, 0]  # (B, T)
                prob_pos_iter.extend(prob_pos.reshape(-1).tolist())
                prob_pos_window_chunks.append(prob_pos.numpy())

            if len(prob_pos_window_chunks) == 0:
                prob_iter_arr = np.zeros((0,), dtype=np.float32)
                prob_time_axis_iter = np.zeros((0,), dtype=np.float32)
            else:
                prob_pos_windows = np.concatenate(prob_pos_window_chunks, axis=0)
                query_window_starts_iter = (
                    np.asarray(effective_query_window_starts, dtype=np.int64)
                    if stream_all_query_windows
                    else query_window_starts
                )
                if timeline_mode == "global_grid":
                    prob_iter_arr, prob_time_axis_iter, global_grid_debug = self._project_probs_to_global_grid(
                        prob_pos_windows,
                        query_window_starts=query_window_starts_iter,
                        query_window_len_frames=query_seg_len_frames,
                        patch_stride_frames=patch_stride_frames,
                        patch_kernel_frames=patch_kernel_frames,
                        frame_sec=frame_sec,
                    )
                else:
                    token_count = prob_pos_windows.shape[1]
                    prob_iter_arr = prob_pos_windows.reshape(-1).astype(np.float32)
                    prob_time_axis_iter = self._build_reconstructed_time_axis(
                        num_windows=prob_pos_windows.shape[0],
                        token_count=token_count,
                        query_base_frame=query_base_frame,
                        hop_seg=int(hop_seg),
                        patch_stride_frames=patch_stride_frames,
                        frame_sec=frame_sec,
                        query_window_starts=query_window_starts_iter,
                    )

            if i == 0 and timeline_mode in {"reconstructed", "global_grid"}:
                prob_time_axis = prob_time_axis_iter.tolist()
            prob_comb.append(prob_iter_arr)

        prob_final = (
            np.mean(np.stack(prob_comb, axis=0), axis=0)
            if len(prob_comb) > 0
            else np.zeros((0,), dtype=np.float32)
        )
        median_k = getattr(self.hparams.eval, "median_filter_size", 1)
        prob_final = self._median_filter_1d(prob_final, median_k)
        prob_time_axis = np.array(prob_time_axis, dtype=np.float32)
        use_reconstructed_timeline = (
            timeline_mode in {"reconstructed", "global_grid"} and len(prob_time_axis) == len(prob_final)
        )
        time_axis_monotonic = bool(
            use_reconstructed_timeline
            and (len(prob_time_axis) <= 1 or np.all(np.diff(prob_time_axis) >= -1e-9))
        )
        # Save the probability here to perform model ensemble
        filename = os.path.basename(audio_name).split(".")[0]
        os.makedirs("prob_comb", exist_ok=True)
        np.save("prob_comb/%s.npy" % filename, np.array(prob_comb))

        # 【调试】Print token_stride_sec and related values
        print(
            f"[DEBUG evaluate_prototypes] timeline_mode={timeline_mode}, "
            f"use_reconstructed_timeline={use_reconstructed_timeline}, "
            f"time_axis_monotonic={time_axis_monotonic}, "
            f"token_stride_sec={token_stride_sec}, hop_mel={hop_mel}, sr={sr}"
        )
        if token_stride_sec is not None:
            print(f"  network had get_token_time_stride_sec(), using value: {token_stride_sec:.6f}s per frame")
        print(f"  str_time_query (audio start offset)={strt_index_query} frames × {hop_mel/sr:.6f}s = {strt_index_query * hop_mel / sr:.3f}s")
        print(
            f"  rebuilt_time_axis_len={len(prob_time_axis)}, patch_stride_sec={patch_stride_sec:.6f}, "
            f"patch_kernel_frames={patch_kernel_frames}, query_base_frame={query_base_frame}, "
            f"query_window_count={query_window_count}"
        )
        if timeline_mode == "global_grid":
            print(f"  global_grid_debug={global_grid_debug}")

        # ===== OPTION A: PEAK-BASED DOUBLE-THRESHOLD FILTERING =====
        # Use optimized parameters from validation grid search
        use_peak_filtering = getattr(self.hparams.eval, "peak_filtering_enabled", True)
        
        if use_peak_filtering:
            # Extract configuration parameters with safe defaults
            low_threshold = getattr(self.hparams.eval, "low_threshold", 0.55)
            high_threshold = getattr(self.hparams.eval, "high_threshold", 0.65)
            min_event_duration = getattr(self.hparams.eval, "min_event_duration", 0.05)
            
            # Single-threshold extraction using low_threshold
            prob_thresh = np.where(prob_final > low_threshold, 1, 0)
            
            # Convert binary mask to candidate intervals using convolution kernel
            krn = np.array([1, -1])
            changes = np.convolve(krn, prob_thresh)
            
            onset_frames = np.where(changes == 1)[0]
            offset_frames = np.where(changes == -1)[0]
            
            str_time_query = strt_index_query * hop_mel / sr
            if token_stride_sec is None:
                # 【时间转换修复】Only hop_mel/sr is the per-frame stride, NOT hop_seg * hop_mel / sr!
                # hop_seg is a segment count parameter (e.g., 27188), NOT a time factor
                # Bug: including hop_seg causes 27188× multiplication → 3700s instead of 8s
                token_stride_sec = hop_mel / sr  # Corrected frame stride in seconds
            
            # Extract candidate intervals
            candidate_intervals = []
            for onset_frame, offset_frame in zip(onset_frames, offset_frames):
                if use_reconstructed_timeline:
                    onset_idx = min(onset_frame, len(prob_time_axis) - 1)
                    offset_idx = min(max(offset_frame - 1, onset_frame), len(prob_time_axis) - 1)
                    onset_time = float(prob_time_axis[onset_idx])
                    offset_span = frame_sec if timeline_mode == "global_grid" else patch_stride_sec
                    offset_time = float(prob_time_axis[offset_idx] + offset_span)
                else:
                    onset_time = onset_frame * token_stride_sec + str_time_query
                    offset_time = offset_frame * token_stride_sec + str_time_query
                duration = offset_time - onset_time
                
                # Filter by minimum duration
                if duration >= min_event_duration:
                    candidate_intervals.append((onset_time, offset_time, onset_frame, offset_frame))
            
            # Peak-based filtering: validate each candidate interval
            filtered_intervals = []
            for onset_time, offset_time, onset_frame, offset_frame in candidate_intervals:
                # Get maximum probability in this interval
                max_prob_in_interval = prob_final[onset_frame:offset_frame].max() if offset_frame > onset_frame else 0
                
                # Keep interval only if peak exceeds high_threshold
                if max_prob_in_interval >= high_threshold:
                    filtered_intervals.append((onset_time, offset_time))
            
            # Create onset_offset_ret with both thresholds represented
            onset_offset_ret = {}
            
            # Store results for the optimal configuration
            onsets = np.array([interval[0] for interval in filtered_intervals]) if filtered_intervals else np.array([])
            offsets = np.array([interval[1] for interval in filtered_intervals]) if filtered_intervals else np.array([])
            
            # Create a composite threshold key to represent the peak-filtering config
            optimal_thresh_key = f"{low_threshold:.2f}-{high_threshold:.2f}"
            onset_offset_ret[optimal_thresh_key] = [onsets, offsets]
            
            if bool(getattr(self.hparams.eval, "export_legacy_thresholds", False)):
                # Legacy threshold sweep is kept only for ad-hoc debugging. Canonical clean
                # evaluation uses the fixed low/high threshold pair above.
                thresh_list = np.arange(0, 1, 0.05)
                for thresh in thresh_list:
                    prob_thresh_legacy = np.where(prob_final > thresh, 1, 0)
                    changes_legacy = np.convolve(krn, prob_thresh_legacy)

                    onset_frames_legacy = np.where(changes_legacy == 1)[0]
                    offset_frames_legacy = np.where(changes_legacy == -1)[0]

                    if use_reconstructed_timeline:
                        onset_legacy = []
                        offset_legacy = []
                        for on_f, off_f in zip(onset_frames_legacy, offset_frames_legacy):
                            on_idx = min(on_f, len(prob_time_axis) - 1)
                            off_idx = min(max(off_f - 1, on_f), len(prob_time_axis) - 1)
                            onset_legacy.append(float(prob_time_axis[on_idx]))
                            offset_span = frame_sec if timeline_mode == "global_grid" else patch_stride_sec
                            offset_legacy.append(float(prob_time_axis[off_idx] + offset_span))
                        onset_legacy = np.array(onset_legacy)
                        offset_legacy = np.array(offset_legacy)
                    else:
                        onset_legacy = onset_frames_legacy * token_stride_sec + str_time_query
                        offset_legacy = offset_frames_legacy * token_stride_sec + str_time_query

                    onset_offset_ret[thresh] = [onset_legacy, offset_legacy]
        
        else:
            # ===== LEGACY: SINGLE-THRESHOLD MODE (backward compatibility) =====
            thresh_list = np.arange(0, 1, 0.05)
            onset_offset_ret = {}
            for thresh in thresh_list:
                krn = np.array([1, -1])
                prob_thresh = np.where(prob_final > thresh, 1, 0)

                changes = np.convolve(krn, prob_thresh)

                onset_frames = np.where(changes == 1)[0]
                offset_frames = np.where(changes == -1)[0]

                str_time_query = strt_index_query * hop_mel / sr
                if token_stride_sec is None:
                    # 【时间转换修复】Only hop_mel/sr is the per-frame stride, NOT hop_seg * hop_mel / sr!
                    token_stride_sec = hop_mel / sr  # Corrected frame stride in seconds

                if use_reconstructed_timeline:
                    onset = []
                    offset = []
                    for on_f, off_f in zip(onset_frames, offset_frames):
                        on_idx = min(on_f, len(prob_time_axis) - 1)
                        off_idx = min(max(off_f - 1, on_f), len(prob_time_axis) - 1)
                        onset.append(float(prob_time_axis[on_idx]))
                        offset_span = frame_sec if timeline_mode == "global_grid" else patch_stride_sec
                        offset.append(float(prob_time_axis[off_idx] + offset_span))
                    onset = np.array(onset)
                    offset = np.array(offset)
                else:
                    onset = onset_frames * token_stride_sec
                    onset = onset + str_time_query

                    offset = offset_frames * token_stride_sec
                    offset = offset + str_time_query

                assert len(onset) == len(offset)
                onset_offset_ret[thresh] = [onset, offset]

        # from scipy.signal import medfilt

        # # Use median filtering
        # for thresh in thresh_list:
        #     krn = np.array([1, -1])
        #     prob_thresh = np.where(medfilt(prob_final) > thresh, 1, 0)
        #     # prob_pos_final = prob_final * prob_thresh

        #     changes = np.convolve(krn, prob_thresh)

        #     onset_frames = np.where(changes == 1)[0]
        #     offset_frames = np.where(changes == -1)[0]

        #     str_time_query = (
        #         strt_index_query * self.hparams.features.hop_mel / self.hparams.features.sr
        #     )

        #     onset = (
        #         (onset_frames)
        #         * (hop_seg)
        #         * self.hparams.features.hop_mel
        #         / self.hparams.features.sr
        #     )
        #     onset = onset + str_time_query

        #     offset = (
        #         (offset_frames)
        #         * (hop_seg)
        #         * self.hparams.features.hop_mel
        #         / self.hparams.features.sr
        #     )
        #     offset = offset + str_time_query

        #     assert len(onset) == len(offset)

        #     # Use median filtering (plus 1)
        #     onset_offset_ret[thresh+1] = [onset, offset]

        # 【内存优化】Cleanup large intermediate tensors and arrays
        # Prevents accumulation of GPU/CPU tensors across iterations
        import gc
        del prob_comb, prob_final, pos_set_feat
        gc.collect()
        
        return onset_offset_ret

    def euclidean_dist(self, x, y):
        """Compute euclidean distance between two tensors."""
        # x: N x D
        # y: M x D

        n = x.size(0)
        m = y.size(0)
        d = x.size(1)
        if d != y.size(1):
            raise Exception

        x = x.unsqueeze(1).expand(n, m, d)

        y = y.unsqueeze(0).expand(n, m, d)

        return torch.pow(x - y, 2).sum(2)

    def cosine_dist(self, x, y):
        """Compute euclidean distance between two tensors."""
        n = x.size(0)
        m = y.size(0)
        d = x.size(1)
        if d != y.size(1):
            raise Exception

        x = x.unsqueeze(1).expand(n, m, d)

        y = y.unsqueeze(0).expand(n, m, d)

        return -torch.nn.CosineSimilarity(dim=2, eps=1e-6)(x, y)


if __name__ == "__main__":

    def calculate_psds():
        from glob import glob
        from psds_eval import PSDSEval, plot_psd_roc, plot_per_class_psd_roc

        dtc_threshold = 0.5
        gtc_threshold = 0.5
        cttc_threshold = 0.3
        alpha_ct = 0.0
        alpha_st = 0.0
        max_efpr = 100
        ground_truth_csv = os.path.join(
            "/vol/research/dcase2022/project/hhlab/src/models/eval_meta/subset_gt.csv"
        )
        metadata_csv = os.path.join(
            "/vol/research/dcase2022/project/hhlab/src/models/eval_meta/subset_meta.csv"
        )
        gt_table = pd.read_csv(ground_truth_csv, sep="\t")
        meta_table = pd.read_csv(metadata_csv, sep="\t")
        psds_eval = PSDSEval(
            dtc_threshold,
            gtc_threshold,
            cttc_threshold,
            ground_truth=gt_table,
            metadata=meta_table,
        )
        for file in glob(
            "/vol/research/dcase2022/project/t5_open_source/DCASE_2022_Task_5/logs/experiments/runs/final/2022-07-05_19-25-40/*/PSDS_Eval_*.csv"
        ):
            det_t = pd.read_csv(os.path.join(file), sep="\t")
            psds_eval.add_operating_point(det_t)
            break
        psds = psds_eval.psds(alpha_ct, alpha_st, max_efpr)
        print(f"\nPSDS-Score: {psds.value:.5f}")
        print("Saving pickle!")
        save_pickle(psds, "psds.pkl")
        plot_psd_roc(psds, filename="roc.png")
        tpr_vs_fpr, _, tpr_vs_efpr = psds_eval.psd_roc_curves(alpha_ct=alpha_ct)
        plot_per_class_psd_roc(
            tpr_vs_fpr,
            psds_eval.class_names,
            title="Per-class TPR-vs-FPR PSDROC",
            xlabel="FPR",
            filename="per_class_1.png",
        )
        save_pickle(tpr_vs_fpr, "tpr_vs_fpr.pkl")
        save_pickle(psds_eval.class_names, "class_names.pkl")
        plot_per_class_psd_roc(
            tpr_vs_efpr,
            psds_eval.class_names,
            title="Per-class TPR-vs-eFPR PSDROC",
            xlabel="eFPR",
            filename="per_class_2.png",
        )
        save_pickle(tpr_vs_efpr, "tpr_vs_efpr.pkl")

    calculate_psds()
