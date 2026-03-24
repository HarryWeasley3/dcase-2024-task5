import sys

sys.path.append("/vol/research/dcase2022/project/hhlab")

import itertools as it
import os
import json
from glob import glob
from itertools import chain
import time
import h5py
import librosa
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import torch.nn as nn
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.datamodules.components.Datagenerator import Datagen_test
from src.datamodules.components.pcen import Feature_Extractor
from src.utils.sequence_supervision import (
    build_sequence_supervision_plan,
    resize_mask,
    resize_time_first_array,
    sequence_target_frames,
)

# logmel.npy: log mel spectrogram
# .npy: PCEN spectrogram


class PrototypeDynamicArrayDataSetVal(Dataset):
    def __init__(self, path: dict = {}, features: dict = {}, train_param: dict = {}):
        """_summary_
        Use the first five annotation in the validation files to construct the training dataset
        """
        self.path = path
        self.features = features
        self.train_param = train_param
        self.samples_per_cls = train_param.n_shot * 2
        self.seg_len = train_param.seg_len
        if path.test_dir is not None:
            self.fe = Feature_Extractor(
                self.features, audio_path=[path.train_dir, path.eval_dir, path.test_dir]
            )
        else:
            self.fe = Feature_Extractor(
                self.features, audio_path=[path.train_dir, path.eval_dir]
            )

        print(
            "Build the validation dataset with suffix",
            self.features.feature_types.split("@"),
        )

        self.all_csv_files = self.get_all_csv_files()

        self.length = int(3600 * 3 / self.train_param.seg_len)
        self.fps = self.features.sr / self.features.hop_mel
        self.feature_suffix = self.features.feature_types.split("@")[0]
        self.apply_global_norm = bool(getattr(self.features, "apply_global_norm", False))
        if self.apply_global_norm:
            self.norm_mean, self.norm_std = self._load_norm_stats()
        else:
            self.norm_mean, self.norm_std = None, None
        self.use_offline_features = bool(getattr(self.features, "use_offline_features", False))
        self.offline_feat_dir = getattr(self.features, "offline_feat_dir", None)
        # Do not apply SpecAugment in validation
        self.specaugment_time_mask = 0
        self.specaugment_freq_mask = 0

        self.meta = {}
        self.pcen = {}
        self.mel = {}
        self.mask = {}
        self.eval_classes = []

        # Store the un_normalized mel spectrograms
        """meta dic structure
        {
            <class-name>: {
                "info":[(<start-time>, <end-time>), ...],
                "duration": [duration1, duration2, ...]
            }
        }
        """
        self.build_meta()
        # self.build_mask()
        # self.load_mask()

        self.classes = list(self.meta.keys())
        self.classes2int = self.get_class2int()
        print("Validation: ", self.classes2int)
        self.classes_duration = self.get_class_durations()

        self.eval_class_idxs = [
            self.classes2int[x] for x in self.eval_classes if (x in self.classes)
        ]
        # Small per-class segment caches to reduce repeated random slicing.
        self._pos_seg_cache = {}
        self._neg_seg_cache = {}
        self._seg_cache_max = 3
        # Keep only a few open feature mappings per process to limit host RAM growth.
        self._mmap_cache = {}
        self._mmap_cache_order = []
        self._mmap_cache_max = 4
        if bool(getattr(self.train_param, "negative_train_contrast", False)) and self._sequence_event_enabled():
            raise ValueError("negative_train_contrast and sequence-like supervision cannot be enabled together.")

    def __len__(self):
        # Every two hours of positive data
        return self.length

    def __getitem__(self, idx):
        class_name = self.classes[idx]
        if self._sequence_event_enabled():
            segment, seq_context, seq_mask = self._get_pos_example_cached(class_name)
        else:
            segment = self._get_pos_segment_cached(class_name)
        if not self.train_param.negative_train_contrast:
            if self._sequence_event_enabled():
                return (
                    segment.astype(np.float32),
                    self.classes2int[class_name],
                    class_name,
                    seq_context.astype(np.float32),
                    seq_mask.astype(np.float32),
                )
            return segment.astype(np.float32), self.classes2int[class_name], class_name
        else:
            segment_neg = self._get_neg_segment_cached(class_name)
            # Positive segment, negative segment, positive class label, negative class label
            return (
                segment.astype(np.float32),
                segment_neg.astype(np.float32),
                self.classes2int[class_name] * 2,
                self.classes2int[class_name] * 2 + 1,
                class_name,
            )

    def _sequence_event_enabled(self):
        return bool(
            getattr(self.train_param, "sequence_event_loss", False)
            or getattr(self.train_param, "local_matcher_train_enabled", False)
            or getattr(self.train_param, "frame_ref_train_enabled", False)
        )

    def _sequence_context_frames(self):
        return sequence_target_frames(self.train_param, self.fps)

    def _slice_time_region(self, pcen, start_frame, end_frame):
        is_time_first = pcen.shape[0] > pcen.shape[1]
        start_frame = max(int(start_frame), 0)
        end_frame = max(int(end_frame), start_frame)
        if is_time_first:
            return np.array(pcen[start_frame:end_frame, :])
        return np.array(pcen[:, start_frame:end_frame]).T

    def _build_sequence_context(self, start, end, pcen):
        is_time_first = pcen.shape[0] > pcen.shape[1]
        pcen_len = int(pcen.shape[0] if is_time_first else pcen.shape[1])
        event_start = max(int(start * self.fps), 0)
        event_end = min(max(int(end * self.fps), event_start + 1), pcen_len)
        plan = build_sequence_supervision_plan(
            event_start=event_start,
            event_end=event_end,
            total_frames=pcen_len,
            train_param=self.train_param,
            fps=self.fps,
        )
        raw_context_len = int(plan["raw_context_frames"])
        target_len = int(plan["target_frames"])
        ctx_start = int(plan["ctx_start"])
        ctx_end = int(plan["ctx_end"])

        x = self._slice_time_region(pcen, ctx_start, ctx_end)
        if x.shape[0] < raw_context_len:
            x = np.pad(x, ((0, raw_context_len - x.shape[0]), (0, 0)))
        x = self._normalize(x.astype(np.float32))

        mask = np.zeros((raw_context_len,), dtype=np.float32)
        rel_start = max(event_start - ctx_start, 0)
        rel_end = min(event_end - ctx_start, raw_context_len)
        if rel_end > rel_start:
            mask[rel_start:rel_end] = 1.0
        if raw_context_len != target_len:
            x = resize_time_first_array(x, target_len)
            mask = resize_mask(mask, target_len)
        return x.astype(np.float32, copy=False), mask.astype(np.float32, copy=False)

    def _get_pos_segment_cached(self, class_name):
        # Use cached segments first to reduce small random I/O/slicing.
        buf = self._pos_seg_cache.get(class_name)
        if buf:
            return buf.pop()

        segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
        start, end = self.meta[class_name]["info"][segment_idx]
        pcen_data = self._load_feature(self.meta[class_name]["file"][segment_idx])

        buf = []
        seg_len = int(self.seg_len * self.fps)
        for _ in range(self._seg_cache_max):
            buf.append(self.select_segment(start, end, pcen_data, seg_len=seg_len, class_name=class_name))
        self._pos_seg_cache[class_name] = buf
        return buf.pop()

    def _get_pos_example_cached(self, class_name):
        buf = self._pos_seg_cache.get(class_name)
        if buf:
            return buf.pop()

        segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
        start, end = self.meta[class_name]["info"][segment_idx]
        pcen_data = self._load_feature(self.meta[class_name]["file"][segment_idx])

        buf = []
        seg_len = int(self.seg_len * self.fps)
        for _ in range(self._seg_cache_max):
            segment = self.select_segment(start, end, pcen_data, seg_len=seg_len, class_name=class_name)
            seq_context, seq_mask = self._build_sequence_context(start, end, pcen_data)
            buf.append((segment, seq_context, seq_mask))
        self._pos_seg_cache[class_name] = buf
        return buf.pop()

    def _get_neg_segment_cached(self, class_name):
        # Use cached segments first to reduce small random I/O/slicing.
        buf = self._neg_seg_cache.get(class_name)
        if buf:
            return buf.pop()

        segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
        start, end = self.meta[class_name]["neg_info"][segment_idx]
        while end - start < 0.1:
            segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
            start, end = self.meta[class_name]["neg_info"][segment_idx]

        pcen_data = self._load_feature(self.meta[class_name]["neg_file"][segment_idx])
        buf = []
        seg_len = int(self.seg_len * self.fps)
        for _ in range(self._seg_cache_max):
            buf.append(self.select_segment(start, end, pcen_data, seg_len=seg_len, class_name=class_name))
        self._neg_seg_cache[class_name] = buf
        return buf.pop()

    def load_mask(self):
        for clss in self.meta.keys():
            self.mask[clss] = np.load(
                os.path.join(self.path.mask_dir, "mask_%s.npy" % clss)
            )

    def build_mask(self):
        for file in tqdm(self.all_csv_files):
            audio_path = file.replace("csv", "wav")
            if audio_path not in self.pcen.keys():
                self.mel[audio_path] = self.fe.extract_feature(
                    audio_path, feature_types=["mel"], normalized=False
                )
        self.build_freq_energy_mask()

    def build_buffer(self):
        for file in tqdm(self.all_csv_files):
            audio_path = file.replace("csv", "wav")
            self._load_feature(audio_path)

    def calculate_feature_mean_std(self):
        unique_audio = sorted(
            {
                audio_path
                for meta in self.meta.values()
                for audio_path in meta["file"] + meta["neg_file"]
            }
        )
        A = [self._load_feature(audio_path) for audio_path in unique_audio]
        N = float(sum([i.size for i in A]))
        mean_ = sum([i.sum() for i in A]) / N
        std_ = np.sqrt(sum([((i - mean_) ** 2).sum() for i in A]) / N)
        print("Mean %s; Std %s;" % (mean_, std_))

    def select_negative(self, class_name):
        # Choose the negative
        segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
        start, end = self.meta[class_name]["neg_info"][segment_idx]

        while end - start < 0.1:
            segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
            start, end = self.meta[class_name]["neg_info"][segment_idx]

        segment = self.select_segment(
            start,
            end,
            self._load_feature(self.meta[class_name]["neg_file"][segment_idx]),
            seg_len=int(self.seg_len * self.fps),
            class_name=class_name,
        )
        return segment

    def select_positive(self, class_name):
        segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
        start, end = self.meta[class_name]["info"][segment_idx]
        segment = self.select_segment(
            start,
            end,
            self._load_feature(self.meta[class_name]["file"][segment_idx]),
            seg_len=int(self.seg_len * self.fps),
            class_name=class_name,
        )
        return segment

    def select_segment(self, start, end, pcen, seg_len=17, class_name=None):
        start, end = int(start * self.fps), int(end * self.fps)
        if start < 0:
            start = 0  # This is due to the function time_2_frame

        pcen_len = pcen.shape[0]
        if start > pcen_len:
            start = pcen_len
        if end > pcen_len:
            end = pcen_len
        if end < start:
            end = start

        total_duration = end - start
        rand_start = start

        if total_duration <= 0:
            # Fallback: take last seg_len frames or pad if too short
            x = pcen[max(pcen_len - seg_len, 0) : pcen_len]
        elif total_duration < seg_len:
            x = pcen[start:end]
            tile_times = np.ceil(seg_len / (total_duration + 1e-8))
            x = np.tile(x, (int(tile_times), 1))
            x = x[:seg_len]
        else:
            rand_start = np.random.uniform(low=start, high=end - seg_len)
            x = pcen[int(rand_start) : int(rand_start) + seg_len]

        if x.shape[0] != seg_len:
            x = np.pad(x, ((0, seg_len - x.shape[0]), (0, 0)))

        assert x.shape[0] == seg_len, "%s %s %s %s %s %s" % (
            x.shape,
            seg_len,
            start,
            end,
            rand_start,
            pcen.shape,
        )
        x = self._normalize(x.astype(np.float32))
        x = self._apply_specaugment(x)
        return x

    def _get_stats_path(self):
        train_dir = getattr(self.path, "train_dir", None)
        if train_dir:
            return os.path.join(os.path.dirname(train_dir), "norm_stats.json")
        root_dir = getattr(self.path, "root_dir", None)
        if root_dir:
            return os.path.join(root_dir, "Development_Set", "norm_stats.json")
        return None

    def _load_norm_stats(self):
        stats_path = self._get_stats_path()
        if not stats_path or not os.path.exists(stats_path):
            return None, None
        try:
            with open(stats_path, "r") as f:
                stats = json.load(f)
            entry = stats.get(self.feature_suffix)
            if not entry:
                return None, None
            return float(entry.get("mean")), float(entry.get("std"))
        except Exception:
            return None, None

    def _normalize(self, x):
        if not self.apply_global_norm:
            return x
        if self.norm_mean is None or self.norm_std is None:
            return x
        return (x - self.norm_mean) / (self.norm_std + 1e-8)

    def _resolve_feature_path(self, file_path, split="Validation_Set"):
        suffix = self.features.feature_types.split("@")[0]
        if self.use_offline_features and self.offline_feat_dir:
            base_dir = getattr(self.path, "eval_dir", None)
            if base_dir:
                rel = os.path.relpath(file_path, base_dir)
                rel = os.path.splitext(rel)[0] + ".npy"
                return os.path.join(self.offline_feat_dir, split, rel)
        return file_path.replace(".wav", f"_{suffix}.npy")

    def _cache_get(self, feature_path):
        if feature_path in self._mmap_cache:
            return self._mmap_cache[feature_path]
        return None

    def _cache_put(self, feature_path, arr):
        self._mmap_cache[feature_path] = arr
        self._mmap_cache_order.append(feature_path)
        if len(self._mmap_cache_order) > self._mmap_cache_max:
            old = self._mmap_cache_order.pop(0)
            if old in self._mmap_cache:
                del self._mmap_cache[old]

    def _load_feature(self, file_path):
        feature_path = self._resolve_feature_path(file_path, split="Validation_Set")
        cached = self._cache_get(feature_path)
        if cached is not None:
            return cached

        if self.use_offline_features and self.offline_feat_dir:
            data = np.load(feature_path, mmap_mode="r")
        else:
            data = self.fe.extract_feature(file_path)
        self._cache_put(feature_path, data)
        return data

    def _apply_specaugment(self, x):
        if self.specaugment_time_mask <= 0 and self.specaugment_freq_mask <= 0:
            return x
        t_max, f_max = x.shape
        out = x
        if self.specaugment_time_mask > 0 and t_max > 1:
            t = np.random.randint(0, min(self.specaugment_time_mask, t_max))
            t0 = np.random.randint(0, max(1, t_max - t))
            out = out.copy()
            out[t0 : t0 + t, :] = 0
        if self.specaugment_freq_mask > 0 and f_max > 1:
            f = np.random.randint(0, min(self.specaugment_freq_mask, f_max))
            f0 = np.random.randint(0, max(1, f_max - f))
            out = out.copy()
            out[:, f0 : f0 + f] = 0
        return out

    def concate_mask(self, x, mask):
        pad_length = x.shape[1] - mask.shape[0]
        mask = np.pad(mask, pad_width=(0, pad_length))
        mask = np.tile(mask[None, ...], (x.shape[0], 1))
        return np.concatenate(
            [x[None, ...], mask[None, ...]], axis=0
        )  # concatenate on the channel dimension

    def build_meta(self):
        from tqdm import tqdm

        print("Preparing meta data...")
        # Main function for building up meta data
        for file in tqdm(self.all_csv_files):
            glob_cls_name = self.get_glob_cls_name(file)

            df_pos = self.get_df_pos(file)
            start_time, end_time = self.get_time(df_pos)
            cls_list = self.get_cls_list(df_pos, glob_cls_name, start_time)
            self.update_meta(start_time, end_time, cls_list, file)

    def update_meta(self, start_time, end_time, cls_list, csv_file):
        audio_path = csv_file.replace("csv", "wav")

        for clss in set(cls_list):
            if clss in self.meta.keys():
                self.meta[clss]["neg_start_time"] = 0

        for start, end, clss in zip(start_time, end_time, cls_list):
            if csv_file in self.all_csv_files and clss not in self.eval_classes:
                self.eval_classes.append(clss)

            if clss not in self.meta.keys():
                self.meta[clss] = {}
                self.meta[clss]["neg_start_time"] = 0  # temp variable
                self.meta[clss]["info"] = []  # positive segment onset and offset
                self.meta[clss]["neg_info"] = []  # negative segment onset and offset
                self.meta[clss]["duration"] = []  # duration of positive segments
                self.meta[clss]["neg_duration"] = []  # duration of negative segments
                self.meta[clss]["total_audio_duration"] = []  # duration
                self.meta[clss]["file"] = []  # filename
                self.meta[clss]["neg_file"] = []  # filename

            self.meta[clss]["total_audio_duration"].append(
                librosa.get_duration(filename=audio_path, sr=None)
            )
            neg_start, neg_end = np.clip(
                self.meta[clss]["neg_start_time"] - 0.025, a_min=0, a_max=None
            ), np.clip(
                start + 0.025,
                a_min=None,
                a_max=self.meta[clss]["total_audio_duration"][-1],
            )
            self.meta[clss]["neg_info"].append((neg_start, neg_end))
            self.meta[clss]["neg_duration"].append(neg_end - neg_start)
            self.meta[clss]["info"].append((start, end))
            self.meta[clss]["duration"].append(end - start)
            self.meta[clss]["file"].append(audio_path)
            self.meta[clss]["neg_file"].append(audio_path)  # filename
            self.meta[clss]["neg_start_time"] = end

        # Add thess lines if the data in the validation set is sparse
        if np.sum(self.meta[clss]["neg_duration"]) < 2.0:
            print(
                "The annotated negative sample of %s is less then 2.0 seconds, use all remaining part as negative training set"
                % audio_path
            )
            neg_start, neg_end = (
                np.clip(self.meta[clss]["neg_start_time"] - 0.025, a_min=0, a_max=None),
                self.meta[clss]["total_audio_duration"][-1],
            )
            self.meta[clss]["neg_info"].append((neg_start, neg_end))
            self.meta[clss]["neg_duration"].append(neg_end - neg_start)
            self.meta[clss]["neg_file"].append(audio_path)
        # for clss in cls_list:
        #     # Add thess lines if the data in the validation set is sparse
        #     if(np.sum(self.meta[clss]["neg_duration"]) < 30.0):
        #         print("The annotated negative sample of %s is less then 30.0 seconds, use all remaining part as negative training set" % audio_path)
        #         # neg_start, neg_end = np.clip(self.meta[clss]["neg_start_time"]-0.025, a_min=0, a_max=None), self.meta[clss]["total_audio_duration"][-1]
        #         # self.meta[clss]["neg_info"].append((neg_start, neg_end))
        #         # self.meta[clss]["neg_duration"].append(neg_end - neg_start)
        #         # self.meta[clss]["info"].append(self.meta[clss]["info"][-1])
        #         # self.meta[clss]["duration"].append(self.meta[clss]["duration"][-1])
        #         # self.meta[clss]["total_audio_duration"].append(librosa.get_duration(filename=audio_path,sr=None))
        #         # self.meta[clss]["file"].append(audio_path)
        #         self.build_negative_based_on_energy(self.fe.extract_feature(audio_path,"logmel"), clss, audio_path)

    # def build_negative_based_on_energy(self, logmel, clss, audio_path):
    #     import ipdb; ipdb.set_trace()
    #     self.meta[clss]["total_audio_duration"].append(librosa.get_duration(filename=audio_path,sr=None))
    #     self.meta[clss]["file"].append(audio_path)

    def get_class_durations(self):
        durations = []
        for cls in self.classes:
            durations.append(np.sum(self.meta[cls]["duration"]))
        return durations

    def get_all_csv_files(self):
        extension = "*.csv"
        return [
            file
            for path_dir, _, _ in os.walk(self.path.eval_dir)
            for file in glob(os.path.join(path_dir, extension))
        ]

    def get_glob_cls_name(self, file):
        split_list = file.split("/")
        return split_list[-2]

    def get_df_pos(self, file):
        df = pd.read_csv(file, header=0, index_col=False)
        return df[(df == "POS").any(axis=1)]

    def get_cls_list(self, df_pos, glob_cls_name, start_time):
        # cls_list = [
        #     df_pos.columns[(df_pos == "POS").loc[index]].values
        #     for index, row in df_pos.iterrows()
        # ]
        # cls_list = list(chain.from_iterable(cls_list))
        if "Q" == df_pos.columns[3]:  # For HB
            cls_list = [glob_cls_name] * len(start_time)
        return cls_list

    def get_time(self, df):
        """Margin of 25 ms around the onset and offsets."""

        # TODO hardcode
        df.loc[:, "Starttime"] = df["Starttime"] - 0.025
        df.loc[:, "Endtime"] = df["Endtime"] + 0.025

        "Converting time to frames"

        start_time = [start for start in df["Starttime"]]
        end_time = [end for end in df["Endtime"]]

        return start_time, end_time

    def time2frame(self, t, fps):
        return int(np.floor(t * fps))

    def get_class2int(self):

        """Convert class label to integer
        Args:
        -label_array: label array
        -class_set: unique classes in label_array

        Out:
        -y: label to index values
        """
        label2indx = {label: index for index, label in enumerate(self.classes)}
        y = np.array([label2indx[label] for label in self.classes])
        return {c: idx for c, idx in zip(self.classes, y)}

    def get_freq_mask(self, info_prev, info, info_next, mel):
        # mel: [128, T]
        def get_feature(mel, start, end):
            assert np.sum(mel < 0) == 0, "The feature should have all positive values"
            if start == end:
                print("start == end", start, end)
                return None
            feat = mel[:, start:end]
            feat[:3, :] *= 0
            segment = np.mean(feat, axis=1)
            # segment = nn.MaxPool1d(kernel_size=4, stride=4)(torch.tensor(segment)[None,...]).numpy()[0,...]
            return segment / np.max(segment)

        def time2frame(s, e):
            return max(int(self.fps * s), 0), int(self.fps * e)

        def identify_changed_freq(pos_freq, neg_freq_prev, neg_freq_next):
            diff = np.abs(pos_freq - neg_freq_prev) + np.abs(pos_freq - neg_freq_next)
            diff = diff / np.max(diff)
            return pos_freq

        s_prev, e_prev = time2frame(*info_prev)
        s, e = time2frame(*info)
        s_next, e_next = time2frame(*info_next)

        current_pos_freq = get_feature(mel, s, e)
        neg_length_prev = get_feature(mel, s - min(s - e_prev, e - s), s)
        neg_length_next = get_feature(mel, e, e + min(s_next - e, e - s))

        if neg_length_prev is None:
            neg_length_prev = current_pos_freq
        if neg_length_next is None:
            neg_length_next = current_pos_freq

        return identify_changed_freq(
            current_pos_freq, neg_length_prev, neg_length_next
        )[None, ...]

    def build_freq_energy_mask(self):
        # Set feature to mel
        # With all the information from the key 'info'
        for clss in tqdm(self.meta.keys()):
            print(clss)
            self.meta[clss]["freq_mask"] = None
            for i, (s, e) in tqdm(enumerate(self.meta[clss]["info"][:50])):
                # Use the negative between each positive infomation block to construct the energy mask
                if i == 0:
                    info_prev = (0.0, 0.0)
                    info_next = (
                        self.meta[clss]["info"][i + 1]
                        if (len(self.meta[clss]["info"]) > 1)
                        else self.meta[clss]["info"][0]
                    )
                elif i == len(self.meta[clss]["info"]) - 1:
                    info_prev = self.meta[clss]["info"][i - 1]
                    total_duration = self.meta[clss]["total_audio_duration"][0]
                    info_next = (total_duration, total_duration)
                else:
                    info_prev = self.meta[clss]["info"][i - 1]
                    info_next = self.meta[clss]["info"][i + 1]

                audiofile = self.meta[clss]["file"][i]
                mel = self.mel[audiofile]
                if self.meta[clss]["freq_mask"] is None:
                    self.meta[clss]["freq_mask"] = []
                self.meta[clss]["freq_mask"].append(
                    self.get_freq_mask(info_prev, (s, e), info_next, mel.T)
                )
            self.meta[clss]["freq_mask"] = np.concatenate(
                self.meta[clss]["freq_mask"], axis=0
            )
            self.meta[clss]["freq_mask"] = np.mean(self.meta[clss]["freq_mask"], axis=0)

            plt.plot(self.meta[clss]["freq_mask"])
            plt.savefig("freq_mask/visualize_%s.png" % clss)
            np.save("freq_mask/mask_%s.npy" % clss, self.meta[clss]["freq_mask"])
            plt.close()


def main():
    import torch
    from omegaconf import OmegaConf
    from tqdm import tqdm

    from src.datamodules.components.identity_sampler import IdentityBatchSampler

    data = []

    conf = OmegaConf.load("/vol/research/dcase2022/project/hhlab/configs/train.yaml")
    dataset = PrototypeDynamicArrayDataSetVal(
        path=conf.path, features=conf.features, train_param=conf.train_param
    )
    sampler = IdentityBatchSampler(
        conf.train_param,
        dataset.eval_class_idxs,
        [],
        batch_size=conf.train_param.n_shot * 2,
        n_episode=int(
            len(dataset) / (conf.train_param.k_way * conf.train_param.n_shot * 2)
        ),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=0)
    # mean: 1.4421, std: 1.2201
    for each in tqdm(loader):
        x, x_neg, y, y_neg, class_name = each
        import ipdb

        ipdb.set_trace()


if __name__ == "__main__":
    main()
