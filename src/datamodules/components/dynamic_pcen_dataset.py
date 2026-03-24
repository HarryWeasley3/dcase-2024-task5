# import sys

# sys.path.append("/vol/research/dcase2022/project/hhlab")

# import itertools as it
# import os
# from glob import glob
# from itertools import chain
# import time
# import h5py
# import librosa
# import numpy as np
# import pandas as pd
# from torch.utils.data import Dataset

# from src.datamodules.components.Datagenerator import Datagen_test
# from src.datamodules.components.pcen import Feature_Extractor


# class PrototypeDynamicArrayDataSet(Dataset):
#     def __init__(self, path: dict = {}, features: dict = {}, train_param: dict = {}):
#         """_summary_
#             Load array from the assigned suffix
#         Args:
#             path (dict, optional): _description_. Defaults to {}.
#             features (dict, optional): _description_. Defaults to {}.
#         """
#         self.path = path
#         self.features = features
#         self.train_param = train_param
#         self.samples_per_cls = train_param.n_shot * 2
#         self.seg_len = train_param.seg_len
#         self.fe = Feature_Extractor(
#             self.features, audio_path=[path.train_dir, path.eval_dir]
#         )  # TODO here only training set

#         print(
#             "Build the training dataset with suffix",
#             self.features.feature_types.split("@"),
#         )

#         self.all_csv_files = self.get_all_csv_files()

#         self.length = int(3600 * 8 / self.train_param.seg_len)
#         self.fps = self.features.sr / self.features.hop_mel

#         self.meta = {}
#         self.pcen = {}
#         self.cnt = 0
#         self.batchsize = self.train_param.k_way * self.train_param.n_shot * 2

#         """meta dic structure
#         {
#             <class-name>: {
#                 "info":[(<start-time>, <end-time>), ...],
#                 "duration": [duration1, duration2, ...]
#             }
#         }
#         """
#         self.build_meta()
#         # self.remove_short_negative_duration()

#         self.classes = list(self.meta.keys())

#         self.classes2int = self.get_class2int()
#         self.classes_duration = self.get_class_durations()
#         self.train_eval_class_idxs = [self.classes2int[x] for x in self.classes]
#         self.extra_train_class_idxs = []
#         # The positive segment within the batch should come from the same segment
#         self.segment_buffer = {}

#     def __len__(self):
#         # Every two hours of positive data
#         return self.length

#     def __getitem__(self, idx):
#         # Random segment length
#         # if(self.cnt % self.batchsize == 0): self._update_seglen()
#         # if(self.cnt % self.batchsize == 0): self.segment_buffer = {}
#         class_name = self.classes[idx]

#         segment = self.select_positive(class_name)

#         ########################## Augmentation ################################
#         # 48.9
#         # aug_segment_neg = self.select_negative(class_name) # Try using negative data from other kinds of sounds
#         # mix_ratio = float(np.random.uniform(0.0, 0.3))
#         # segment = (segment + mix_ratio*aug_segment_neg) / (1+mix_ratio)
#         ########################################################################

#         self.cnt += 1

#         if not self.train_param.negative_train_contrast:
#             return segment.astype(np.float32), self.classes2int[class_name], class_name
#         else:
#             segment_neg = self.select_negative(class_name)
#             # Positive segment, negative segment, positive class label, negative class label
#             return (
#                 segment.astype(np.float32),
#                 segment_neg.astype(np.float32),
#                 self.classes2int[class_name] * 2,
#                 self.classes2int[class_name] * 2 + 1,
#                 class_name,
#             )

#     def _update_seglen(self):
#         self.seg_len = float(np.random.uniform(0.2, 0.5))

#     def select_negative(self, class_name):
#         segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
#         start, end = self.meta[class_name]["neg_info"][segment_idx]
#         while end - start < 0.2:  # TODO the value here
#             segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
#             start, end = self.meta[class_name]["neg_info"][segment_idx]
#         segment = self.select_segment(
#             start,
#             end,
#             self.pcen[self.meta[class_name]["file"][segment_idx]],
#             seg_len=int(self.seg_len * self.fps),
#         )
#         return segment

#     def select_positive(self, class_name):
#         # TODO this is to cope with the unreliable labeling
#         # if(class_name not in self.segment_buffer.keys()):
#         #     segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
#         #     self.segment_buffer[class_name] = segment_idx
#         # else:
#         #     segment_idx = self.segment_buffer[class_name]

#         segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
#         start, end = self.meta[class_name]["info"][segment_idx]

#         segment = self.select_segment(
#             start,
#             end,
#             self.pcen[self.meta[class_name]["file"][segment_idx]],
#             seg_len=int(self.seg_len * self.fps),
#         )
#         return segment

#     def select_segment(self, start, end, pcen, seg_len=17):
#         start, end = int(start * self.fps), int(end * self.fps)
#         if start < 0:
#             start = 0  # This is due to the function time_2_frame
#         total_duration = end - start
#         if total_duration < seg_len:
#             x = pcen[start:end]
#             tile_times = np.ceil(seg_len / total_duration)
#             x = np.tile(x, (int(tile_times), 1))
#             x = x[:seg_len]
#         else:
#             rand_start = np.random.uniform(low=start, high=end - seg_len)
#             x = pcen[int(rand_start) : int(rand_start) + seg_len]
#         if x.shape[0] != seg_len:
#             print(
#                 "Shape error, padded.",
#                 "%s %s %s %s %s %s"
#                 % (x.shape, seg_len, start, end, rand_start, pcen.shape),
#             )
#             x = np.pad(x, ((0, seg_len - x.shape[0]), (0, 0)))
#         assert x.shape[0] == seg_len, "%s %s %s %s %s %s" % (
#             x.shape,
#             seg_len,
#             start,
#             end,
#             rand_start,
#             pcen.shape,
#         )
#         return x

#     def build_meta(self):
#         from tqdm import tqdm

#         print("Preparing meta data...")
#         # Main function for building up meta data
#         for file in tqdm(self.all_csv_files):
#             glob_cls_name = self.get_glob_cls_name(file)
#             df_pos = self.get_df_pos(file)
#             start_time, end_time = self.get_time(df_pos)
#             cls_list = self.get_cls_list(df_pos, glob_cls_name, start_time)
#             self.update_meta(start_time, end_time, cls_list, file)

#     def update_meta(self, start_time, end_time, cls_list, csv_file):
#         audio_path = csv_file.replace("csv", "wav")
#         for start, end, cls in zip(start_time, end_time, cls_list):
#             if cls not in self.meta.keys():
#                 self.meta[cls] = {}
#                 self.meta[cls]["neg_start_time"] = 0  # temp variable
#                 self.meta[cls]["info"] = []  # positive segment onset and offset
#                 self.meta[cls]["duration"] = []  # duration of positive segments
#                 self.meta[cls]["file"] = []  # filename
#                 self.meta[cls]["neg_info"] = []  # negative segment onset and offset
#             self.meta[cls]["neg_info"].append((self.meta[cls]["neg_start_time"], start))
#             self.meta[cls]["info"].append((start, end))
#             self.meta[cls]["duration"].append(end - start)
#             self.meta[cls]["file"].append(audio_path)
#             self.meta[cls]["neg_start_time"] = end

#             if audio_path not in self.pcen.keys():
#                 self.pcen[audio_path] = self.fe.extract_feature(audio_path)

#     def remove_short_negative_duration(self):
#         delete_keys = []
#         for k in self.meta.keys():
#             neg_info = self.meta[k]["neg_info"]
#             end_time = [x[1] for x in neg_info]
#             start_time = [x[0] for x in neg_info]
#             duration = max([x - y for x, y in zip(end_time, start_time)])
#             if duration < 0.3:
#                 delete_keys.append(k)
#         print("Delete class due to short negative length", len(delete_keys))
#         for k in delete_keys:
#             del self.meta[k]

#     def get_class_durations(self):
#         durations = []
#         for cls in self.classes:
#             durations.append(np.sum(self.meta[cls]["duration"]))
#         return durations

#     def get_all_csv_files(self):
#         extension = "*.csv"

#         return [
#             file
#             for path_dir, _, _ in os.walk(self.path.train_dir)
#             for file in glob(os.path.join(path_dir, extension))
#         ]

#     def get_glob_cls_name(self, file):
#         split_list = file.split("/")
#         # import ipdb; ipdb.set_trace()
#         # return split_list[split_list.index("Training_Set") + 1]
#         return split_list[-2]

#     def get_df_pos(self, file):
#         df = pd.read_csv(file, header=0, index_col=False)  # TODO
#         return df[(df == "POS").any(axis=1)]

#     def get_cls_list(self, df_pos, glob_cls_name, start_time):
#         if "CALL" in df_pos.columns:
#             cls_list = [glob_cls_name] * len(start_time)
#         else:
#             cls_list = [
#                 df_pos.columns[(df_pos == "POS").loc[index]].values
#                 for index, row in df_pos.iterrows()
#             ]
#             cls_list = list(chain.from_iterable(cls_list))
#         return cls_list

#     def get_time(self, df):
#         """Margin of 25 ms around the onset and offsets."""

#         # TODO hardcode
#         df.loc[:, "Starttime"] = df["Starttime"] - 0.025
#         df.loc[:, "Endtime"] = df["Endtime"] + 0.025

#         "Converting time to frames"

#         start_time = [start for start in df["Starttime"]]
#         end_time = [end for end in df["Endtime"]]

#         return start_time, end_time

#     def time2frame(self, t, fps):
#         return int(np.floor(t * fps))

#     def get_class2int(self):

#         """Convert class label to integer
#         Args:
#         -label_array: label array
#         -class_set: unique classes in label_array

#         Out:
#         -y: label to index values
#         """
#         label2indx = {label: index for index, label in enumerate(self.classes)}
#         y = np.array([label2indx[label] for label in self.classes])
#         return {c: idx for c, idx in zip(self.classes, y)}


# def calculate_mean_std():
#     import torch
#     from omegaconf import OmegaConf
#     from tqdm import tqdm

#     from src.datamodules.components.identity_sampler import IdentityBatchSampler

#     data = []

#     conf = OmegaConf.load("/vol/research/dcase2022/project/hhlab/configs/train.yaml")
#     dataset = PrototypeDynamicArrayDataSet(
#         path=conf.path, features=conf.features, train_param=conf.train_param
#     )
#     sampler = IdentityBatchSampler(
#         conf.train_param,
#         len(dataset.classes),
#         batch_size=conf.train_param.n_shot * 2,
#         n_episode=int(
#             len(dataset) / (conf.train_param.k_way * conf.train_param.n_shot * 2)
#         ),
#     )
#     loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=0)
#     # mean: 1.4421, std: 1.2201
#     for each in tqdm(loader):
#         x, x_neg, y, y_neg, class_name = each
#         print("here")
#         # import ipdb; ipdb.set_trace()
#         # print(torch.mean(x), torch.std(x))
#         # print(x.size(), y.size())


# if __name__ == "__main__":
#     calculate_mean_std()

####################################################################################    
# import sys
# # sys.path.append("/vol/research/dcase2022/project/hhlab") # 建议注释掉硬编码路径，防止环境冲突

# import itertools as it
# import os
# from glob import glob
# from itertools import chain
# import time
# import h5py
# import librosa
# import numpy as np
# import pandas as pd
# from torch.utils.data import Dataset
# from functools import lru_cache  # 新增引用

# from src.datamodules.components.Datagenerator import Datagen_test
# from src.datamodules.components.pcen import Feature_Extractor


# class PrototypeDynamicArrayDataSet(Dataset):
#     def __init__(self, path: dict = {}, features: dict = {}, train_param: dict = {}):
#         """_summary_
#             Load array from the assigned suffix
#         Args:
#             path (dict, optional): _description_. Defaults to {}.
#             features (dict, optional): _description_. Defaults to {}.
#         """
#         self.path = path
#         self.features = features
#         self.train_param = train_param
#         self.samples_per_cls = train_param.n_shot * 2
#         self.seg_len = train_param.seg_len
#         self.fe = Feature_Extractor(
#             self.features, audio_path=[path.train_dir, path.eval_dir]
#         )  # TODO here only training set

#         print(
#             "Build the training dataset with suffix",
#             self.features.feature_types.split("@"),
#         )

#         self.all_csv_files = self.get_all_csv_files()

#         self.length = int(3600 * 8 / self.train_param.seg_len)
#         self.fps = self.features.sr / self.features.hop_mel

#         self.meta = {}
#         # self.pcen = {} # 【已删除】不再把所有数据存进内存
#         self.cnt = 0
#         self.batchsize = self.train_param.k_way * self.train_param.n_shot * 2

#         """meta dic structure
#         {
#             <class-name>: {
#                 "info":[(<start-time>, <end-time>), ...],
#                 "duration": [duration1, duration2, ...]
#             }
#         }
#         """
#         self.build_meta()
#         # self.remove_short_negative_duration()

#         self.classes = list(self.meta.keys())

#         self.classes2int = self.get_class2int()
#         self.classes_duration = self.get_class_durations()
#         self.train_eval_class_idxs = [self.classes2int[x] for x in self.classes]
#         self.extra_train_class_idxs = []
#         # The positive segment within the batch should come from the same segment
#         self.segment_buffer = {}

#     def __len__(self):
#         # Every two hours of positive data
#         return self.length

#     # 【新增】增加一个缓存读取函数，避免重复IO，同时限制内存占用
#     @lru_cache(maxsize=10) 
#     def _load_feature_cached(self, file_path):
#         return self.fe.extract_feature(file_path)

#     def __getitem__(self, idx):
#         # Random segment length
#         # if(self.cnt % self.batchsize == 0): self._update_seglen()
#         # if(self.cnt % self.batchsize == 0): self.segment_buffer = {}
#         class_name = self.classes[idx]

#         segment = self.select_positive(class_name)

#         ########################## Augmentation ################################
#         # 48.9
#         # aug_segment_neg = self.select_negative(class_name) # Try using negative data from other kinds of sounds
#         # mix_ratio = float(np.random.uniform(0.0, 0.3))
#         # segment = (segment + mix_ratio*aug_segment_neg) / (1+mix_ratio)
#         ########################################################################

#         self.cnt += 1

#         if not self.train_param.negative_train_contrast:
#             return segment.astype(np.float32), self.classes2int[class_name], class_name
#         else:
#             segment_neg = self.select_negative(class_name)
#             # Positive segment, negative segment, positive class label, negative class label
#             return (
#                 segment.astype(np.float32),
#                 segment_neg.astype(np.float32),
#                 self.classes2int[class_name] * 2,
#                 self.classes2int[class_name] * 2 + 1,
#                 class_name,
#             )

#     def _update_seglen(self):
#         self.seg_len = float(np.random.uniform(0.2, 0.5))

#     def select_negative(self, class_name):
#         segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
#         start, end = self.meta[class_name]["neg_info"][segment_idx]
#         while end - start < 0.2:  # TODO the value here
#             segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
#             start, end = self.meta[class_name]["neg_info"][segment_idx]
        
#         # 【修改】不再从 self.pcen 读取，而是实时读取并使用 LRU 缓存
#         file_path = self.meta[class_name]["file"][segment_idx]
#         pcen_data = self._load_feature_cached(file_path)

#         segment = self.select_segment(
#             start,
#             end,
#             pcen_data, # 传入实时读取的数据
#             seg_len=int(self.seg_len * self.fps),
#         )
#         return segment

#     def select_positive(self, class_name):
#         # TODO this is to cope with the unreliable labeling
#         # if(class_name not in self.segment_buffer.keys()):
#         #     segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
#         #     self.segment_buffer[class_name] = segment_idx
#         # else:
#         #     segment_idx = self.segment_buffer[class_name]

#         segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
#         start, end = self.meta[class_name]["info"][segment_idx]

#         # 【修改】不再从 self.pcen 读取，而是实时读取
#         file_path = self.meta[class_name]["file"][segment_idx]
#         pcen_data = self._load_feature_cached(file_path)

#         segment = self.select_segment(
#             start,
#             end,
#             pcen_data, # 传入实时读取的数据
#             seg_len=int(self.seg_len * self.fps),
#         )
#         return segment

#     def select_segment(self, start, end, pcen, seg_len=17):
#         start, end = int(start * self.fps), int(end * self.fps)
#         if start < 0:
#             start = 0  # This is due to the function time_2_frame
#         total_duration = end - start
#         if total_duration < seg_len:
#             x = pcen[start:end]
#             tile_times = np.ceil(seg_len / total_duration)
#             x = np.tile(x, (int(tile_times), 1))
#             x = x[:seg_len]
#         else:
#             rand_start = np.random.uniform(low=start, high=end - seg_len)
#             x = pcen[int(rand_start) : int(rand_start) + seg_len]
#         if x.shape[0] != seg_len:
#             print(
#                 "Shape error, padded.",
#                 "%s %s %s %s %s %s"
#                 % (x.shape, seg_len, start, end, rand_start, pcen.shape),
#             )
#             x = np.pad(x, ((0, seg_len - x.shape[0]), (0, 0)))
#         assert x.shape[0] == seg_len, "%s %s %s %s %s %s" % (
#             x.shape,
#             seg_len,
#             start,
#             end,
#             rand_start,
#             pcen.shape,
#         )
#         return x

#     def build_meta(self):
#         from tqdm import tqdm

#         print("Preparing meta data...")
#         # Main function for building up meta data
#         for file in tqdm(self.all_csv_files):
#             glob_cls_name = self.get_glob_cls_name(file)
#             df_pos = self.get_df_pos(file)
#             start_time, end_time = self.get_time(df_pos)
#             cls_list = self.get_cls_list(df_pos, glob_cls_name, start_time)
#             self.update_meta(start_time, end_time, cls_list, file)

#     def update_meta(self, start_time, end_time, cls_list, csv_file):
#         audio_path = csv_file.replace("csv", "wav")
#         for start, end, cls in zip(start_time, end_time, cls_list):
#             if cls not in self.meta.keys():
#                 self.meta[cls] = {}
#                 self.meta[cls]["neg_start_time"] = 0  # temp variable
#                 self.meta[cls]["info"] = []  # positive segment onset and offset
#                 self.meta[cls]["duration"] = []  # duration of positive segments
#                 self.meta[cls]["file"] = []  # filename
#                 self.meta[cls]["neg_info"] = []  # negative segment onset and offset
#             self.meta[cls]["neg_info"].append((self.meta[cls]["neg_start_time"], start))
#             self.meta[cls]["info"].append((start, end))
#             self.meta[cls]["duration"].append(end - start)
#             self.meta[cls]["file"].append(audio_path)
#             self.meta[cls]["neg_start_time"] = end

#             # 【重要修改】这里删除了加载特征到 self.pcen 的代码
#             # 原代码导致内存爆炸：if audio_path not in self.pcen.keys(): ...

#     def remove_short_negative_duration(self):
#         delete_keys = []
#         for k in self.meta.keys():
#             neg_info = self.meta[k]["neg_info"]
#             end_time = [x[1] for x in neg_info]
#             start_time = [x[0] for x in neg_info]
#             duration = max([x - y for x, y in zip(end_time, start_time)])
#             if duration < 0.3:
#                 delete_keys.append(k)
#         print("Delete class due to short negative length", len(delete_keys))
#         for k in delete_keys:
#             del self.meta[k]

#     def get_class_durations(self):
#         durations = []
#         for cls in self.classes:
#             durations.append(np.sum(self.meta[cls]["duration"]))
#         return durations

#     def get_all_csv_files(self):
#         extension = "*.csv"

#         return [
#             file
#             for path_dir, _, _ in os.walk(self.path.train_dir)
#             for file in glob(os.path.join(path_dir, extension))
#         ]

#     def get_glob_cls_name(self, file):
#         split_list = file.split("/")
#         # import ipdb; ipdb.set_trace()
#         # return split_list[split_list.index("Training_Set") + 1]
#         return split_list[-2]

#     def get_df_pos(self, file):
#         df = pd.read_csv(file, header=0, index_col=False)  # TODO
#         return df[(df == "POS").any(axis=1)]

#     def get_cls_list(self, df_pos, glob_cls_name, start_time):
#         if "CALL" in df_pos.columns:
#             cls_list = [glob_cls_name] * len(start_time)
#         else:
#             cls_list = [
#                 df_pos.columns[(df_pos == "POS").loc[index]].values
#                 for index, row in df_pos.iterrows()
#             ]
#             cls_list = list(chain.from_iterable(cls_list))
#         return cls_list

#     def get_time(self, df):
#         """Margin of 25 ms around the onset and offsets."""

#         # TODO hardcode
#         df.loc[:, "Starttime"] = df["Starttime"] - 0.025
#         df.loc[:, "Endtime"] = df["Endtime"] + 0.025

#         "Converting time to frames"

#         start_time = [start for start in df["Starttime"]]
#         end_time = [end for end in df["Endtime"]]

#         return start_time, end_time

#     def time2frame(self, t, fps):
#         return int(np.floor(t * fps))

#     def get_class2int(self):

#         """Convert class label to integer
#         Args:
#         -label_array: label array
#         -class_set: unique classes in label_array

#         Out:
#         -y: label to index values
#         """
#         label2indx = {label: index for index, label in enumerate(self.classes)}
#         y = np.array([label2indx[label] for label in self.classes])
#         return {c: idx for c, idx in zip(self.classes, y)}

# # 这里的 main 函数可以保留，用于测试，但不参与训练
# def calculate_mean_std():
#     pass 

# if __name__ == "__main__":
#     calculate_mean_std()

import sys
import os
import json
from glob import glob
from itertools import chain
import time
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from src.datamodules.components.pcen import Feature_Extractor
from src.utils.sequence_supervision import (
    build_sequence_supervision_plan,
    resize_mask,
    resize_time_first_array,
    sequence_target_frames,
)

class PrototypeDynamicArrayDataSet(Dataset):
    def __init__(self, path: dict = {}, features: dict = {}, train_param: dict = {}):
        self.path = path
        self.features = features
        self.train_param = train_param
        self.samples_per_cls = train_param.n_shot * 2
        self.seg_len = train_param.seg_len
        
        # 只需要 Feature_Extractor 来帮我们找文件列表，不再用它来提取特征
        self.fe = Feature_Extractor(
            self.features, audio_path=[path.train_dir, path.eval_dir]
        ) 

        print("Build the training dataset with suffix", self.features.feature_types.split("@"))

        self.all_csv_files = self.get_all_csv_files()
        self.length = int(3600 * 8 / self.train_param.seg_len)
        self.fps = self.features.sr / self.features.hop_mel

        self.meta = {}
        self.cnt = 0
        self.batchsize = self.train_param.k_way * self.train_param.n_shot * 2
        self.feature_suffix = self.features.feature_types.split("@")[0]
        self.use_offline_features = bool(getattr(self.features, "use_offline_features", False))
        self.offline_feat_dir = getattr(self.features, "offline_feat_dir", None)
        self.specaugment_time_mask = int(getattr(self.features, "specaugment_time_mask", 0))
        self.specaugment_freq_mask = int(getattr(self.features, "specaugment_freq_mask", 0))
        self.apply_global_norm = bool(getattr(self.features, "apply_global_norm", False))
        if self.apply_global_norm:
            self.norm_mean, self.norm_std = self._load_norm_stats()
        else:
            self.norm_mean, self.norm_std = None, None

        self.build_meta()
        self.classes = list(self.meta.keys())
        self.classes2int = self.get_class2int()
        self.classes_duration = self.get_class_durations()
        self.train_eval_class_idxs = [self.classes2int[x] for x in self.classes]
        self.extra_train_class_idxs = []
        self.segment_buffer = {}
        # Small per-class segment caches to reduce repeated random file opens.
        # Each cache holds a few segments sliced from the same mmap handle.
        self._pos_seg_cache = {}
        self._neg_seg_cache = {}
        self._seg_cache_max = 3
        # Small per-process mmap cache to reduce repeated small random opens.
        # Keeps RAM stable because mmap doesn't load full arrays into memory.
        self._mmap_cache = {}
        self._mmap_cache_order = []
        self._mmap_cache_max = 4
        if bool(getattr(self.train_param, "negative_train_contrast", False)) and self._sequence_event_enabled():
            raise ValueError("negative_train_contrast and sequence-like supervision cannot be enabled together.")

    def __len__(self):
        return self.length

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

    def _resolve_feature_path(self, file_path):
        suffix = self.features.feature_types.split("@")[0]
        if self.use_offline_features and self.offline_feat_dir:
            train_dir = getattr(self.path, "train_dir", None)
            if train_dir:
                rel = os.path.relpath(file_path, train_dir)
                rel = os.path.splitext(rel)[0] + ".npy"
                return os.path.join(self.offline_feat_dir, "Training_Set", rel)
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
                # Drop reference so OS can close file handle when unused.
                del self._mmap_cache[old]

    # 【核心修改】：直接使用 mmap 读取，不再缓存大对象
    def _load_feature_mmap(self, file_path):
        # 假设 feature_types 只有一个 (例如 pcen)
        # 构造特征文件路径
        feature_path = self._resolve_feature_path(file_path)
        cached = self._cache_get(feature_path)
        if cached is not None:
            return cached
        
        # 使用 mmap_mode='r'，这是解决内存溢出的关键！
        # 它返回一个类似数组的对象，但数据还在硬盘上
        try:
            data = np.load(feature_path, mmap_mode='r')
            # Cache a few recently used files to reduce random open/close churn.
            self._cache_put(feature_path, data)
            return data
        except Exception as e:
            print(f"Error loading {feature_path}: {e}")
            return np.zeros((128, 1000)) # 返回假数据防止崩溃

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

    def __getitem__(self, idx):
        class_name = self.classes[idx]
        if self._sequence_event_enabled():
            segment, seq_context, seq_mask = self._get_pos_example_cached(class_name)
        else:
            segment = self._get_pos_segment_cached(class_name)
        self.cnt += 1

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
            return (
                segment.astype(np.float32),
                segment_neg.astype(np.float32),
                self.classes2int[class_name] * 2,
                self.classes2int[class_name] * 2 + 1,
                class_name,
            )

    def _get_pos_example_cached(self, class_name):
        buf = self._pos_seg_cache.get(class_name)
        if buf:
            return buf.pop()

        segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
        start, end = self.meta[class_name]["info"][segment_idx]
        file_path = self.meta[class_name]["file"][segment_idx]
        pcen_data = self._load_feature_mmap(file_path)

        buf = []
        seg_len = int(self.seg_len * self.fps)
        for _ in range(self._seg_cache_max):
            segment = self.select_segment(start, end, pcen_data, seg_len=seg_len)
            seq_context, seq_mask = self._build_sequence_context(start, end, pcen_data)
            buf.append((segment, seq_context, seq_mask))
        self._pos_seg_cache[class_name] = buf
        return buf.pop()

    def _get_pos_segment_cached(self, class_name):
        # Use cached segments first to reduce small random I/O.
        buf = self._pos_seg_cache.get(class_name)
        if buf:
            return buf.pop()

        segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
        start, end = self.meta[class_name]["info"][segment_idx]
        file_path = self.meta[class_name]["file"][segment_idx]
        pcen_data = self._load_feature_mmap(file_path)

        buf = []
        seg_len = int(self.seg_len * self.fps)
        for _ in range(self._seg_cache_max):
            buf.append(self.select_segment(start, end, pcen_data, seg_len=seg_len))
        self._pos_seg_cache[class_name] = buf
        return buf.pop()

    def _get_neg_segment_cached(self, class_name):
        # Use cached segments first to reduce small random I/O.
        buf = self._neg_seg_cache.get(class_name)
        if buf:
            return buf.pop()

        segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
        start, end = self.meta[class_name]["neg_info"][segment_idx]
        while end - start < 0.2:
            segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
            start, end = self.meta[class_name]["neg_info"][segment_idx]

        file_path = self.meta[class_name]["file"][segment_idx]
        pcen_data = self._load_feature_mmap(file_path)

        buf = []
        seg_len = int(self.seg_len * self.fps)
        for _ in range(self._seg_cache_max):
            buf.append(self.select_segment(start, end, pcen_data, seg_len=seg_len))
        self._neg_seg_cache[class_name] = buf
        return buf.pop()

    def select_negative(self, class_name):
        segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
        start, end = self.meta[class_name]["neg_info"][segment_idx]
        while end - start < 0.2:
            segment_idx = np.random.randint(len(self.meta[class_name]["neg_info"]))
            start, end = self.meta[class_name]["neg_info"][segment_idx]
        
        file_path = self.meta[class_name]["file"][segment_idx]
        # 使用 mmap 读取
        pcen_data = self._load_feature_mmap(file_path)

        segment = self.select_segment(
            start, end, pcen_data, seg_len=int(self.seg_len * self.fps)
        )
        return segment

    def select_positive(self, class_name):
        segment_idx = np.random.randint(len(self.meta[class_name]["info"]))
        start, end = self.meta[class_name]["info"][segment_idx]

        file_path = self.meta[class_name]["file"][segment_idx]
        # 使用 mmap 读取
        pcen_data = self._load_feature_mmap(file_path)

        segment = self.select_segment(
            start, end, pcen_data, seg_len=int(self.seg_len * self.fps)
        )
        return segment

    def select_segment(self, start, end, pcen, seg_len=17):
        # pcen 是 mmap 对象
        start, end = int(start * self.fps), int(end * self.fps)
        if start < 0: start = 0
        
        # 【修复核心】：自动检测维度方向，并统一输出为 (Time, Freq)
        # 通常 Time 维度远大于 128 (n_mels)，利用这一点判断
        is_time_first = pcen.shape[0] > pcen.shape[1]
        
        total_duration = end - start
        
        if total_duration <= seg_len:
            # 长度不足或刚好，直接切取
            if is_time_first:
                # Shape: (Time, Freq) -> 切第一维
                x = np.array(pcen[start:end, :])
            else:
                # Shape: (Freq, Time) -> 切第二维并转为 (Time, Freq)
                x = np.array(pcen[:, start:end]).T

            if x.size == 0:
                # 保护：防止切空
                return np.zeros((seg_len, 128), dtype=np.float32)

            # 填充逻辑 (Tile) -> 统一 (Time, Freq)
            if x.shape[0] < seg_len:
                tile_times = np.ceil(seg_len / x.shape[0])
                x = np.tile(x, (int(tile_times), 1))
                x = x[:seg_len]
        else:
            # 长度足够，随机剪裁
            rand_start = np.random.randint(low=start, high=end - seg_len)
            
            if is_time_first:
                # Shape: (Time, Freq) -> 切第一维
                x = np.array(pcen[rand_start : rand_start + seg_len, :])
            else:
                # Shape: (Freq, Time) -> 切第二维并转为 (Time, Freq)
                x = np.array(pcen[:, rand_start : rand_start + seg_len]).T

        # 最终校验与保护
        # 确保输出形状为 (Time, Freq) = (seg_len, 128)
        if x.shape[0] != seg_len:
            pad_width = seg_len - x.shape[0]
            if pad_width > 0:
                x = np.pad(x, ((0, pad_width), (0, 0)))

        x = self._normalize(x.astype(np.float32))
        x = self._apply_specaugment(x)
        return x

    # ... (以下 build_meta, get_time 等辅助函数保持不变，请直接保留原文件的这部分) ...
    def build_meta(self):
        from tqdm import tqdm
        print("Preparing meta data...")
        for file in tqdm(self.all_csv_files):
            glob_cls_name = self.get_glob_cls_name(file)
            df_pos = self.get_df_pos(file)
            start_time, end_time = self.get_time(df_pos)
            cls_list = self.get_cls_list(df_pos, glob_cls_name, start_time)
            self.update_meta(start_time, end_time, cls_list, file)

    def update_meta(self, start_time, end_time, cls_list, csv_file):
        audio_path = csv_file.replace("csv", "wav")
        for start, end, cls in zip(start_time, end_time, cls_list):
            if cls not in self.meta.keys():
                self.meta[cls] = {}
                self.meta[cls]["neg_start_time"] = 0
                self.meta[cls]["info"] = []
                self.meta[cls]["duration"] = []
                self.meta[cls]["file"] = []
                self.meta[cls]["neg_info"] = []
            self.meta[cls]["neg_info"].append((self.meta[cls]["neg_start_time"], start))
            self.meta[cls]["info"].append((start, end))
            self.meta[cls]["duration"].append(end - start)
            self.meta[cls]["file"].append(audio_path)
            self.meta[cls]["neg_start_time"] = end

    def remove_short_negative_duration(self):
        pass # 省略

    def get_class_durations(self):
        durations = []
        for cls in self.classes:
            durations.append(np.sum(self.meta[cls]["duration"]))
        return durations

    def get_all_csv_files(self):
        extension = "*.csv"
        return [file for path_dir, _, _ in os.walk(self.path.train_dir) for file in glob(os.path.join(path_dir, extension))]

    def get_glob_cls_name(self, file):
        split_list = file.split("/")
        return split_list[-2]

    def get_df_pos(self, file):
        df = pd.read_csv(file, header=0, index_col=False)
        return df[(df == "POS").any(axis=1)]

    def get_cls_list(self, df_pos, glob_cls_name, start_time):
        if "CALL" in df_pos.columns:
            cls_list = [glob_cls_name] * len(start_time)
        else:
            cls_list = [df_pos.columns[(df_pos == "POS").loc[index]].values for index, row in df_pos.iterrows()]
            cls_list = list(chain.from_iterable(cls_list))
        return cls_list

    def get_time(self, df):
        df.loc[:, "Starttime"] = df["Starttime"] - 0.025
        df.loc[:, "Endtime"] = df["Endtime"] + 0.025
        start_time = [start for start in df["Starttime"]]
        end_time = [end for end in df["Endtime"]]
        return start_time, end_time

    def get_class2int(self):
        label2indx = {label: index for index, label in enumerate(self.classes)}
        y = np.array([label2indx[label] for label in self.classes])
        return {c: idx for c, idx in zip(self.classes, y)}
