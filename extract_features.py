import argparse
import os
from multiprocessing import get_context

import librosa
import numpy as np
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Offline log-Mel feature extraction")
    parser.add_argument(
        "--data-root",
        type=str,
        default="/home/llxxll/dcase_data/Development_Set",
        help="Root folder that contains Training_Set/Validation_Set/Test_Set",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/home/llxxll/dcase_data/Features/logmel_16k",
        help="Output root for extracted .npy features",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["Training_Set", "Validation_Set"],
        help="Dataset splits to process",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of worker processes for feature extraction",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    return parser.parse_args()


def list_wavs(root_dir):
    wavs = []
    for root, _, files in os.walk(root_dir):
        for fname in files:
            if fname.lower().endswith(".wav"):
                wavs.append(os.path.join(root, fname))
    return wavs


def _extract_one(args):
    (
        wav_path,
        out_path,
        sr,
        n_fft,
        hop_length,
        n_mels,
        fmin,
        fmax,
        overwrite,
    ) = args

    if (not overwrite) and os.path.exists(out_path):
        return True, wav_path, "skip"

    try:
        y, _ = librosa.load(wav_path, sr=sr, mono=True)
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax,
        ).astype(np.float32)
        logmel = np.log(mel + 1e-8).astype(np.float32)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.save(out_path, logmel.T)
        return True, wav_path, "ok"
    except Exception as exc:
        return False, wav_path, str(exc)


def main():
    args = parse_args()

    sr = 16000
    n_fft = 400
    hop_length = 160
    n_mels = 128
    fmin = 0
    fmax = 8000

    all_jobs = []
    for split in args.splits:
        split_root = os.path.join(args.data_root, split)
        if not os.path.isdir(split_root):
            print(f"[WARN] Split not found, skip: {split_root}")
            continue
        wavs = list_wavs(split_root)
        for wav_path in wavs:
            rel = os.path.relpath(wav_path, split_root)
            out_path = os.path.join(args.output_dir, split, rel)
            out_path = os.path.splitext(out_path)[0] + ".npy"
            all_jobs.append(
                (
                    wav_path,
                    out_path,
                    sr,
                    n_fft,
                    hop_length,
                    n_mels,
                    fmin,
                    fmax,
                    args.overwrite,
                )
            )

    if not all_jobs:
        print("No audio files found. Check --data-root and --splits.")
        return

    workers = max(1, min(args.num_workers, os.cpu_count() or 1))
    print(f"Total files: {len(all_jobs)} | workers: {workers}")
    errors = []
    with get_context("spawn").Pool(processes=workers) as pool:
        for ok, path, msg in tqdm(pool.imap_unordered(_extract_one, all_jobs), total=len(all_jobs)):
            if not ok:
                errors.append((path, msg))

    if errors:
        print(f"Completed with {len(errors)} errors.")
        for path, msg in errors[:20]:
            print(f"[ERROR] {path}: {msg}")
    else:
        print("Completed without errors.")


if __name__ == "__main__":
    main()
