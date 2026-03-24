# import numpy as np
# import os
# from glob import glob
# from tqdm import tqdm
# import torch


# def recursive_glob(path, suffix):
#     return (
#         glob(os.path.join(path, "*" + suffix))
#         + glob(os.path.join(path, "*/*" + suffix))
#         + glob(os.path.join(path, "*/*/*" + suffix))
#         + glob(os.path.join(path, "*/*/*/*" + suffix))
#         + glob(os.path.join(path, "*/*/*/*/*" + suffix))
#         + glob(os.path.join(path, "*/*/*/*/*/*" + suffix))
#     )


# class Feature_Extractor:
#     mean_std = {}

#     def __init__(self, features, audio_path=[]):
#         self.sr = features.sr
#         self.n_fft = features.n_fft
#         self.hop = features.hop_mel
#         self.n_mels = features.n_mels
#         self.fmax = features.fmax
#         self.feature_types = features.feature_types.split("@")
#         self.files = []
#         for each in audio_path:
#             if(each is not None):
#                 assert os.path.exists(each), "Path not found: %s" % each
#             print("Looking for data in: ", os.path.abspath(each))
#             data = list(recursive_glob(each, ".wav"))
#             self.files += data
#             print("Find %s audio files" % (len(data)))

#         self.files = np.random.permutation(self.files)
#         self.update_mean_std()
#         self.feature_lens = []

#     def update_mean_std(self, feature_types=None):
#         if len(list(Feature_Extractor.mean_std.keys())) != 0:
#             return
#         print("Calculating mean and std")
#         for suffix in self.feature_types if (feature_types is None) else feature_types:
#             print("Calculating: ", suffix)
#             features = []
#             for audio_path in tqdm(self.files[:1000]):
#                 feature_path = audio_path.replace(".wav", "_%s.npy" % suffix)
#                 features.append(np.load(feature_path).flatten())
#             all_data = np.concatenate(features)
#             Feature_Extractor.mean_std[suffix] = [np.mean(all_data), np.std(all_data)]
#         print(Feature_Extractor.mean_std)

#     def extract_feature(self, audio_path, feature_types=None, normalized=True):
#         features = []
#         for suffix in self.feature_types if (feature_types is None) else feature_types:
#             feature_path = audio_path.replace(".wav", "_%s.npy" % suffix)
#             if not normalized:
#                 features.append(np.load(feature_path))
#             else:
#                 mean, std = Feature_Extractor.mean_std[suffix]
#                 features.append((np.load(feature_path) - mean) / std)
#             self.feature_lens.append(features[-1].shape[1])
#         return np.concatenate(features, axis=1)

#     # def apply_mask(self, features, mask):
#     #     start = 0
#     #     import ipdb; ipdb.set_trace()
#     #     for len, suffix in zip(self.feature_lens, self.feature_types):
#     #         if(len != 128):
#     #             continue
#     #         else:
#     #             mean, std = Feature_Extractor.mean_std[suffix]
#     #             features[:, start:start +len] = (features[:, start:start +len] * std + mean) * mask
#     #             features[:, start:start +len] = (features[:, start:start +len] - mean) / std
#     #         start += len


import numpy as np
import os
import json
from glob import glob
from tqdm import tqdm
import torch


def recursive_glob(path, suffix):
    return (
        glob(os.path.join(path, "*" + suffix))
        + glob(os.path.join(path, "*/*" + suffix))
        + glob(os.path.join(path, "*/*/*" + suffix))
        + glob(os.path.join(path, "*/*/*/*" + suffix))
        + glob(os.path.join(path, "*/*/*/*/*" + suffix))
        + glob(os.path.join(path, "*/*/*/*/*/*" + suffix))
    )


class Feature_Extractor:
    mean_std = {}

    def __init__(self, features, audio_path=[]):
        self.sr = features.sr
        self.n_fft = features.n_fft
        self.hop = features.hop_mel
        self.n_mels = features.n_mels
        self.fmax = features.fmax
        self.feature_types = features.feature_types.split("@")
        self.use_offline_features = bool(getattr(features, "use_offline_features", False))
        self.offline_feat_dir = getattr(features, "offline_feat_dir", None)
        self.files = []
        for each in audio_path:
            if(each is not None):
                assert os.path.exists(each), "Path not found: %s" % each
            print("Looking for data in: ", os.path.abspath(each))
            data = list(recursive_glob(each, ".wav"))
            self.files += data
            print("Find %s audio files" % (len(data)))

        self.files = np.random.permutation(self.files)
        self.update_mean_std()
        self.feature_lens = []

    def _get_mean_std_cache_path(self, suffix):
        cache_name = (
            f"feature_stats_{suffix}_sr{self.sr}_hop{self.hop}_mels{self.n_mels}.json"
        )
        if self.use_offline_features and self.offline_feat_dir:
            return os.path.join(self.offline_feat_dir, cache_name)
        return os.path.join(os.getcwd(), ".cache", cache_name)

    def _resolve_feature_path(self, audio_path, suffix):
        if self.use_offline_features and self.offline_feat_dir:
            for split_name in ["Training_Set", "Validation_Set", "Test_Set"]:
                marker = f"{os.sep}{split_name}{os.sep}"
                if marker in audio_path:
                    split_root = audio_path.split(marker)[0] + f"{os.sep}{split_name}"
                    rel = os.path.relpath(audio_path, split_root)
                    rel = os.path.splitext(rel)[0] + ".npy"
                    return os.path.join(self.offline_feat_dir, split_name, rel)
        return audio_path.replace(".wav", "_%s.npy" % suffix)

    def update_mean_std(self, feature_types=None):
        if len(list(Feature_Extractor.mean_std.keys())) != 0:
            return
        print("Calculating mean and std (Incremental Method)")
        for suffix in self.feature_types if (feature_types is None) else feature_types:
            cache_path = self._get_mean_std_cache_path(suffix)
            if os.path.exists(cache_path):
                with open(cache_path, "r") as f:
                    cached = json.load(f)
                Feature_Extractor.mean_std[suffix] = [
                    float(cached["mean"]),
                    float(cached["std"]),
                ]
                print(f"Loaded cached Mean/Std from: {cache_path}")
                continue
            print("Calculating: ", suffix)
            
            # === 【修改开始】 ===
            # 使用流式计算（Welford方法的简化版），不再把所有数据加载到内存中
            sum_x = 0.0
            sum_x2 = 0.0
            n_elements = 0
            
            # 优化：为了启动更快，只用前 200 个文件估算即可（统计学上足够了）
            # 即使你把这里改成 [:1000]，下面的写法也不会爆内存，只是慢一点
            sample_files = self.files[:200]
            
            for audio_path in tqdm(sample_files):
                feature_path = self._resolve_feature_path(audio_path, suffix)
                if not os.path.exists(feature_path):
                    continue
                # 加载单个文件
                data = np.load(feature_path).flatten().astype(np.float64)
                
                # 累加统计量，而不是累加数据
                sum_x += np.sum(data)
                sum_x2 += np.sum(data ** 2)
                n_elements += len(data)
                
                # 循环结束，data 自动释放，不占内存

            # 计算最终的 mean 和 std
            # Var = E[X^2] - (E[X])^2
            mean = sum_x / n_elements
            variance = (sum_x2 / n_elements) - (mean ** 2)
            std = np.sqrt(variance)
            
            Feature_Extractor.mean_std[suffix] = [mean, std]
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump({"mean": float(mean), "std": float(std)}, f)
            # === 【修改结束】 ===
            
        print("Calculated Mean/Std:", Feature_Extractor.mean_std)

    def extract_feature(self, audio_path, feature_types=None, normalized=True):
        features = []
        for suffix in self.feature_types if (feature_types is None) else feature_types:
            feature_path = self._resolve_feature_path(audio_path, suffix)
            if not normalized:
                features.append(np.load(feature_path))
            else:
                mean, std = Feature_Extractor.mean_std[suffix]
                features.append((np.load(feature_path) - mean) / std)
            self.feature_lens.append(features[-1].shape[1])
        return np.concatenate(features, axis=1)
