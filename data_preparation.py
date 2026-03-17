import librosa
import numpy as np
import os
import argparse
import json
from glob import glob
from tqdm import tqdm
import gc

EPS = 1e-8
ENABLE_GLOBAL_NORM_STATS = False

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-D", "--data-dir", default="./data")
    return parser.parse_args()

def recursive_glob(path, suffix):
    """递归搜索所有子目录下的音频文件"""
    return (
        glob(os.path.join(path, "*" + suffix))
        + glob(os.path.join(path, "*/*" + suffix))
        + glob(os.path.join(path, "*/*/*" + suffix))
        + glob(os.path.join(path, "*/*/*/*" + suffix))
        + glob(os.path.join(path, "*/*/*/*/*" + suffix))
        + glob(os.path.join(path, "*/*/*/*/*/*" + suffix))
    )

class Feature_Extractor:
    def __init__(self):
        # BEATs 预训练规格：16 kHz 音频 + 128-bin log-Mel 特征
        # 参考一般 SSL 16k 配置：n_fft=400 (25 ms)，hop_length=160 (10 ms)，n_mels=128，fmax=8000
        self.sr = 16000
        self.n_fft = 400
        self.hop = 160
        self.n_mels = 128
        self.fmax = 8000

    def norm(self, y):
        return y / (np.max(np.abs(y)) + EPS)

    def extract_and_save_single(self, audio_path):
        """
        核心优化：提取一个特征，保存一个文件，立即释放内存。
        不再返回巨大的字典，防止长音频导致 Killed。
        """
        # 1. 加载音频 (只加载一次)
        y, _ = librosa.load(audio_path, sr=self.sr)
        y = self.norm(y)

        # 2. 计算 Mel 频谱图 (作为基础)
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop, 
            n_mels=self.n_mels, fmax=self.fmax
        ).astype(np.float32)
        
        # 保存 mel 和 un_normalized
        np.save(audio_path.replace(".wav", "_mel.npy"), mel_spec.T)
        np.save(audio_path.replace(".wav", "_mel_un_normalized.npy"), mel_spec.T)

        # 3. 计算 LogMel
        logmel = np.log(mel_spec + 1e-8).astype(np.float32)
        np.save(audio_path.replace(".wav", "_logmel.npy"), logmel.T)

        # 4. 计算 MFCC 和 Delta (利用已有的 logmel)
        mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=32).astype(np.float32)
        np.save(audio_path.replace(".wav", "_mfcc.npy"), mfcc.T)
        
        delta = librosa.feature.delta(mfcc).astype(np.float32)
        np.save(audio_path.replace(".wav", "_delta_mfcc.npy"), delta.T)
        
        # 释放内存
        del logmel, mfcc, delta
        
        # 5. 计算 PCEN (最耗内存，最后处理)
        pcen = librosa.core.pcen(mel_spec, sr=self.sr).astype(np.float32)
        np.save(audio_path.replace(".wav", "_pcen.npy"), pcen.T)

        # 彻底清理
        del y, mel_spec, pcen
        gc.collect()

def process(fpath, fe):
    """
    遍历文件列表并执行提取。
    修复点：传入 fe 对象，删除 os.remove 逻辑。
    """
    print(f"Total files to process: {len(fpath)}")
    error_files = []
    for file in tqdm(fpath, desc="Extracting Features"):
        try:
            # 断点续传：如果最后一个特征已存在，则跳过
            if os.path.exists(file.replace(".wav", "_pcen.npy")):
                continue
            fe.extract_and_save_single(file)
        except Exception as e:
            print(f"\nError processing {file}: {e}")
            error_files.append(file)
            continue
    print("Encountered errors in these files:", error_files)

def main(data_path: str):
    r"""数据准备主流程"""
    # 修复路径拼接中的斜杠问题
    PATH = os.path.abspath(data_path)
    
    print(f"Checking dataset in: {PATH}")
    if not os.path.exists(PATH):
        print("Error: Directory not found. Please ensure Development_Set is under your data-dir.")
        return

    # 1. 特征提取阶段
    features = ["mel", "logmel", "pcen", "mfcc", "delta_mfcc"]
    fe = Feature_Extractor()
    files = recursive_glob(PATH, ".wav")
    
    process(files, fe)

    # 2. 特征归一化阶段（已回退，避免破坏 BEATs 预训练语义）
    if ENABLE_GLOBAL_NORM_STATS:
        print("\nPreparing the (optional) normalized features stats for BEATs...")
        norm_stats = {}
        for k in features:
            print(f"Calculating stats for: {k}")

            total_sum = 0.0
            total_sq_sum = 0.0
            total_count = 0

            # 第一遍循环：增量计算均值和平方和（不加载所有数组）
            for file in tqdm(files, desc=f"Scanning {k}"):
                npy_path = file.replace(".wav", f"_{k}.npy")
                if os.path.exists(npy_path):
                    arr = np.load(npy_path)
                    total_sum += arr.sum()
                    total_sq_sum += (arr ** 2).sum()
                    total_count += arr.size
                    del arr

            if total_count == 0:
                continue

            mean = total_sum / total_count
            var = (total_sq_sum / total_count) - (mean ** 2)
            std = np.sqrt(max(var, EPS))

            print(f"[{k}] Dataset Mean: {mean:.4f}, Std: {std:.4f}")
            norm_stats[k] = {"mean": float(mean), "std": float(std)}
            gc.collect()

        print("\nAll tasks finished! Features normalization is finished!")
        # Save global normalization stats for dataset usage
        stats_path = os.path.join(PATH, "norm_stats.json")
        try:
            with open(stats_path, "w") as f:
                json.dump(norm_stats, f, indent=2)
            print(f"Saved normalization stats to {stats_path}")
        except Exception as e:
            print(f"Warning: failed to save norm stats to {stats_path}: {e}")
    else:
        print("\nGlobal normalization stats generation is disabled.")

if __name__ == "__main__":
    flags = parse_args()
    # 确保指向 Development_Set
    d_path = os.path.join(flags.data_dir, "Development_Set")
    main(d_path)
