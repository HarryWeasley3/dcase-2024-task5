#!/usr/bin/env python3
"""
Minimal debug visualization for feature space mismatch diagnosis.

Compares two evaluation strategies:
  - Curve A (frame-level): Query tokens with pooled Prototype using softmax(-dist²)
  - Curve B (sliding window): Sliding window with per-window pooling
  
Plots Ground Truth intervals + both probability curves for instant visual diagnosis.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import yaml
from scipy.signal import medfilt

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent))

from omegaconf import OmegaConf
import hydra


def load_checkpoint_and_config(ckpt_path: str) -> Tuple[object, dict]:
    """Load checkpoint and extract config/model."""
    from pytorch_lightning import LightningModule
    from src.models.prototype_module import PrototypeModule
    from hydra import initialize_config_dir, compose
    
    print(f"Loading checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    # Extract hyperparameters from checkpoint (contains model hparams)
    hparams = ckpt.get('hyper_parameters', {})
    print(f"Hyperparameters keys: {hparams.keys()}")
    
    # Load config using hydra with defaults
    config_dir = str(Path(__file__).parent.absolute() / 'configs')
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(config_name="test")
    
    print(f"Config model keys: {cfg.model.keys() if hasattr(cfg, 'model') else 'None'}")
    
    # Instantiate model from config
    net = hydra.utils.instantiate(cfg.model.net)
    
    # Create PrototypeModule using hparams from checkpoint
    module = PrototypeModule(
        net=net,
        train=hparams.get('train', {}),
        path=hparams.get('path', {}),
        eval=hparams.get('eval', {}),
        features=hparams.get('features', {}),
    )
    
    # Load checkpoint state
    module.load_state_dict(ckpt['state_dict'], strict=False)
    module.eval()
    
    return module, cfg


def load_features_and_labels(
    feature_path: str,
    label_csv_path: str,
    audio_name: str,
) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    Load pre-extracted .npy features and ground truth intervals (DCASE-compatible).
    
    Args:
        feature_path: Path to .npy file containing [T, 128] features
        label_csv_path: Path to CSV with onset/offset columns
        audio_name: Base name of audio (e.g., 'file_423_487', matched case-insensitively)
    
    Returns:
        (features [T, 128], ground_truth_intervals [(start, end), ...])
    """
    # Load features
    features = np.load(feature_path).astype(np.float32)
    assert features.ndim == 2 and features.shape[1] == 128, \
        f"Expected features shape [T, 128], got {features.shape}"
    print(f"Loaded features: {features.shape}")
    
    # Load ground truth using pandas for robust CSV parsing
    gt_intervals = []
    if os.path.exists(label_csv_path):
        try:
            # Read CSV with pandas (handles various encodings)
            df = pd.read_csv(label_csv_path)
            
            # Find columns with case-insensitive matching
            # Look for columns containing 'start'/'end' or 'onset'/'offset'
            col_time = None
            col_start = None
            col_end = None
            
            col_lower = {col.lower(): col for col in df.columns}
            
            # Match audio file column
            col_audio = None
            for potential in ['audiofile', 'audiofilename', 'filename', 'audio', 'file']:
                if potential in col_lower:
                    col_audio = col_lower[potential]
                    break
            
            # Match start time column
            for potential in ['starttime', 'start', 'onset', 'start_time']:
                if potential in col_lower:
                    col_start = col_lower[potential]
                    break
            
            # Match end time column
            for potential in ['endtime', 'end', 'offset', 'end_time']:
                if potential in col_lower:
                    col_end = col_lower[potential]
                    break
            
            if col_start is None or col_end is None:
                print(f"Warning: Could not find start/end time columns in CSV")
                print(f"Available columns: {list(df.columns)}")
                return features, gt_intervals
            
            print(f"Using columns: audio='{col_audio}', start='{col_start}', end='{col_end}'")
            
            # Filter rows by audio name (case-insensitive, multi-strategy matching)
            import re
            df_audio = df.iloc[0:0]  # Empty dataframe with same structure
            
            if col_audio:
                # Strategy 1: Exact match (case-insensitive)
                df_audio = df[df[col_audio].astype(str).str.contains(audio_name, case=False, na=False, regex=False)]
                
                # Strategy 2: Extract numbers and match them (e.g., file_423_487 -> 423,487)
                if len(df_audio) == 0:
                    # Extract numbers from audio_name (e.g., "file_423_487" -> "423.*487")
                    numbers = re.findall(r'\d+', audio_name)
                    if numbers:
                        pattern = '.*'.join(numbers)  # "423.*487"
                        df_audio = df[df[col_audio].astype(str).str.contains(pattern, case=False, na=False, regex=True)]
                
                # Strategy 3: Match any row if only one unique audio file
                if len(df_audio) == 0 and len(df) > 0:
                    unique_audios = df[col_audio].unique()
                    if len(unique_audios) == 1:
                        print(f"No exact match found. Using only audio file in CSV: {unique_audios[0]}")
                        df_audio = df.copy()
            else:
                df_audio = df.copy()
            
            if len(df_audio) == 0:
                df_audio = df.copy()
            
            print(f"Found {len(df_audio)} rows for audio '{audio_name}'")
            
            # Extract intervals
            for idx, row in df_audio.iterrows():
                try:
                    onset = float(row[col_start])
                    offset = float(row[col_end])
                    if onset < offset:  # Sanity check
                        gt_intervals.append((onset, offset))
                except (ValueError, TypeError):
                    pass
        
        except Exception as e:
            print(f"Warning: Failed to read CSV {label_csv_path}: {e}")
    
    # Sort by start time
    gt_intervals = sorted(gt_intervals)
    print(f"Loaded {len(gt_intervals)} ground truth intervals: {gt_intervals[:3]}..." if len(gt_intervals) > 3 else f"Loaded {len(gt_intervals)} ground truth intervals: {gt_intervals}")
    return features, gt_intervals


def extract_support_features(
    features: np.ndarray,
    gt_intervals: List[Tuple[float, float]],
    sr: int,
    hop_mel: int,
    n_support: int = 2,
) -> np.ndarray:
    """
    Extract support set features from first n ground-truth intervals.
    
    Args:
        features: [T, 128] feature matrix
        gt_intervals: List of (start_sec, end_sec) tuples
        sr, hop_mel: Sample rate and hop length for frame conversion
        n_support: Number of support samples to use
    
    Returns:
        [n_support, T_seg, 128] support features
    """
    fps = sr / hop_mel  # frames per second
    support_feats = []
    
    for i, (start_sec, end_sec) in enumerate(gt_intervals[:n_support]):
        start_frame = max(0, int(start_sec * fps))
        end_frame = min(features.shape[0], int(end_sec * fps))
        
        if end_frame > start_frame:
            seg = features[start_frame:end_frame, :]
            support_feats.append(seg)
            print(f"Support {i}: [{start_sec:.3f}s, {end_sec:.3f}s] -> frames [{start_frame}, {end_frame})")
    
    if not support_feats:
        # Fallback: use first segment
        support_feats = [features[:20, :]]
        print("Warning: No valid GT intervals, using first 20 frames as support")
    
    return support_feats


def compute_prototype(
    module: object,
    support_feats: List[np.ndarray],
    sr: int,
    hop_mel: int,
    device: str = 'cpu',
) -> torch.Tensor:
    """
    Compute prototype from support set using model forward with pooling.
    
    Args:
        module: PrototypeModule instance (has self.net)
        support_feats: List of [T_seg, 128] feature arrays
        sr, hop_mel: For logging/reference
        device: 'cpu' or 'cuda'
    
    Returns:
        [D] pooled prototype tensor
    """
    print("\n=== Computing Prototype ===")
    all_embeddings = []
    
    net = module.net
    net = net.to(device)
    net.eval()
    
    with torch.no_grad():
        for i, seg in enumerate(support_feats):
            # seg: [T_seg, 128] -> [1, T_seg, 128]
            seg_tensor = torch.from_numpy(seg).unsqueeze(0).to(device)
            
            # Forward without return_sequence -> [1, D] (already pooled)
            emb = net(seg_tensor)
            emb = emb.cpu()
            all_embeddings.append(emb)
            print(f"Support {i} embedding shape: {emb.shape}")
    
    # Average embeddings to get prototype
    all_embeddings = torch.cat(all_embeddings, dim=0)  # [n_support, D]
    prototype = all_embeddings.mean(dim=0, keepdim=True)  # [1, D]
    print(f"Final prototype shape: {prototype.shape}\n")
    
    return prototype.squeeze(0)  # [D]


def compute_prob_a_frame_level(
    module: object,
    query_features: np.ndarray,
    prototype: torch.Tensor,
    sr: int,
    hop_mel: int,
    device: str = 'cpu',
) -> np.ndarray:
    """
    Curve A: Frame-level probability using return_sequence=True.
    
    Query tokens are compared individually to the (pooled) prototype using softmax(-dist²).
    Note: backbone may downsample time, so we interpolate back to original resolution.
    
    Args:
        module: PrototypeModule instance
        query_features: [T, 128] feature matrix
        prototype: [D] tensor (pooled)
        sr, hop_mel: For computing token stride
        device: 'cpu' or 'cuda'
    
    Returns:
        [T] probability array (one per frame)
    """
    print("=== Computing Curve A (Frame-level) ===")
    net = module.net
    net = net.to(device)
    net.eval()
    
    fps = sr / hop_mel
    T_orig = query_features.shape[0]
    
    # Compute token stride for proper time alignment
    token_stride_sec = None
    if hasattr(net, "get_token_time_stride_sec"):
        token_stride_sec = net.get_token_time_stride_sec(hop_mel, sr)
        print(f"Token stride: {token_stride_sec:.6f}s ({token_stride_sec * fps:.2f} frames)")
    
    with torch.no_grad():
        # Get unpooled query features: [1, T, 128] -> [1, T_tokens, D_backbone]
        query_tensor = torch.from_numpy(query_features).unsqueeze(0).to(device)
        query_seq = net(query_tensor, return_sequence=True)  # [1, T_tokens, D_backbone]
        query_seq = query_seq.cpu()
        T_tokens = query_seq.shape[1]
        
        print(f"Query sequence shape: {query_seq.shape} (original T={T_orig}, tokens={T_tokens})")
        print(f"Prototype shape: {prototype.shape}")
        
        # Apply projection if dimensions don't match (follow source code pattern)
        if query_seq.shape[-1] != prototype.shape[0] and hasattr(net, "proj"):
            print(f"Applying proj layer: {query_seq.shape[-1]} -> {prototype.shape[0]}")
            query_seq = net.proj(query_seq.to(device)).cpu()  # Apply projection
            print(f"Query sequence after proj: {query_seq.shape}")
        
        # Compute distances for all tokens: [1, T_tokens, D]
        query_seq_expanded = query_seq.unsqueeze(2)  # [1, T_tokens, 1, D]
        prototype_expanded = prototype.unsqueeze(0).unsqueeze(0)  # [1, 1, D]
        
        # Euclidean distance squared
        dists_tokens = ((query_seq_expanded - prototype_expanded) ** 2).sum(dim=-1)  # [1, T_tokens, 1]
        dists_tokens = dists_tokens.squeeze(0).squeeze(-1)  # [T_tokens]
        
        # Create 2-class probability
        neg_dists = dists_tokens.mean()
        dist_pair = torch.stack([dists_tokens, torch.full_like(dists_tokens, neg_dists)], dim=-1)  # [T_tokens, 2]
        prob_tokens = torch.softmax(-dist_pair, dim=-1)[:, 0].numpy()  # [T_tokens]
        
        # Interpolate back to original frame resolution
        if T_tokens < T_orig:
            # Simple linear interpolation
            print(f"Interpolating from {T_tokens} tokens to {T_orig} frames...")
            token_positions = np.linspace(0, T_orig - 1, T_tokens)
            frame_positions = np.arange(T_orig)
            prob_a = np.interp(frame_positions, token_positions, prob_tokens)
        else:
            prob_a = prob_tokens[:T_orig]
        
        print(f"Curve A shape after interpolation: {prob_a.shape}")
        print(f"Curve A min/max/mean: {prob_a.min():.3f} / {prob_a.max():.3f} / {prob_a.mean():.3f}\n")
    
    return prob_a


def compute_prob_b_sliding_window(
    module: object,
    query_features: np.ndarray,
    prototype: torch.Tensor,
    sr: int,
    hop_mel: int,
    seg_len: float = 0.2,
    hop_seg: float = 0.05,
    device: str = 'cpu',
) -> np.ndarray:
    """
    Curve B: Sliding window approach with per-window pooling.
    
    Each window is pooled within the model, then distance is computed.
    Probability is assigned to the center frame of each window.
    
    Args:
        module: PrototypeModule instance
        query_features: [T, 128] feature matrix
        prototype: [D] tensor (pooled)
        sr, hop_mel: For frame conversion
        seg_len: Segment length in seconds (e.g., 0.2)
        hop_seg: Hop length in seconds (e.g., 0.05)
        device: 'cpu' or 'cuda'
    
    Returns:
        [T] probability array interpolated to frame level
    """
    print("=== Computing Curve B (Sliding Window) ===")
    fps = sr / hop_mel
    
    # Convert time to frames
    seg_len_frames = int(seg_len * fps)  # e.g., 0.2s * 100fps = 20 frames
    hop_seg_frames = int(hop_seg * fps)  # e.g., 0.05s * 100fps = 5 frames
    
    T = query_features.shape[0]
    print(f"Feature matrix: {T} frames, fps={fps}")
    print(f"seg_len={seg_len}s -> {seg_len_frames} frames")
    print(f"hop_seg={hop_seg}s -> {hop_seg_frames} frames")
    
    net = module.net
    net = net.to(device)
    net.eval()
    
    # Collect windows and their center frames
    windows = []
    center_frames = []
    
    frame_idx = 0
    while frame_idx + seg_len_frames <= T:
        start = frame_idx
        end = frame_idx + seg_len_frames
        center = (start + end) // 2
        
        windows.append(query_features[start:end, :])
        center_frames.append(center)
        
        frame_idx += hop_seg_frames
    
    print(f"Generated {len(windows)} windows")
    
    # Process windows in batches
    window_probs = []
    with torch.no_grad():
        for i, (window, center_frame) in enumerate(zip(windows, center_frames)):
            # window: [seg_len_frames, 128] -> [1, seg_len_frames, 128]
            window_tensor = torch.from_numpy(window).unsqueeze(0).to(device)
            
            # Forward without return_sequence -> [1, D] (pooled)
            emb = net(window_tensor)  # [1, D]
            emb = emb.cpu()
            
            # Compute distance
            dist = ((emb - prototype.unsqueeze(0)) ** 2).sum(dim=-1)  # [1]
            
            # Compute probability (use simple sigmoid then convert to 2-class)
            dist_pair = torch.stack([dist, torch.tensor([dist.mean().item()])], dim=-1)  # [1, 2]
            prob = torch.softmax(-dist_pair, dim=-1)  # [1, 2]
            prob_pos = prob[0, 0].item()  # scalar
            
            window_probs.append((center_frame, prob_pos))
    
    # Interpolate to frame level
    prob_b = np.ones(T) * 0.5  # Default to 0.5 (neutral)
    
    # Assign window probability to center frame
    for center_frame, prob_pos in window_probs:
        prob_b[center_frame] = prob_pos
    
    # Simple linear interpolation between windows
    for i in range(len(window_probs) - 1):
        cf1, p1 = window_probs[i]
        cf2, p2 = window_probs[i + 1]
        
        if cf2 > cf1 + 1:
            # Interpolate between frames
            interp_frames = cf2 - cf1
            for j in range(1, interp_frames):
                frame_idx = cf1 + j
                alpha = j / interp_frames
                prob_b[frame_idx] = (1 - alpha) * p1 + alpha * p2
    
    print(f"Curve B shape: {prob_b.shape}")
    print(f"Curve B min/max/mean: {prob_b.min():.3f} / {prob_b.max():.3f} / {prob_b.mean():.3f}\n")
    
    return prob_b


def plot_comparison(
    prob_a: np.ndarray,
    prob_a_smoothed: np.ndarray,
    gt_intervals: List[Tuple[float, float]],
    sr: int,
    hop_mel: int,
    output_path: str = 'debug_result.png',
) -> None:
    """
    Plot 3 subplots: Ground Truth, Raw Curve A, Smoothed Curve A (median filter validation).
    
    Visualization shows effect of median filtering on frame-level probabilities:
      - Subplot 1: Ground truth event intervals (green boxes)
      - Subplot 2: Raw frame-level probability (blue line, noisy)
      - Subplot 3: Median-filtered probability (blue line, smoothed with kernel=7)
    
    Args:
        prob_a: [T] raw frame-level probability array
        prob_a_smoothed: [T] median-filtered probability array (kernel_size=7)
        gt_intervals: List of (start_sec, end_sec)
        sr, hop_mel: For frame-to-time conversion
        output_path: Path to save figure
    """
    fps = sr / hop_mel
    T = len(prob_a)
    time_array = np.arange(T) / fps  # Convert frames to seconds
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    
    # Subplot 1: Ground Truth Events
    ax = axes[0]
    for start_sec, end_sec in gt_intervals:
        rect = Rectangle((start_sec, 0), end_sec - start_sec, 1, 
                         facecolor='green', edgecolor='darkgreen', alpha=0.6, linewidth=2)
        ax.add_patch(rect)
    ax.set_ylim([0, 1])
    ax.set_ylabel('Ground Truth', fontsize=10, fontweight='bold')
    ax.set_title('Median Filter Post-Processing Validation (Green = Event)', fontsize=12, fontweight='bold')
    ax.set_yticks([])
    ax.grid(True, alpha=0.3, axis='x')
    
    # Subplot 2: Raw Curve A (Frame-level) - NOISY
    ax = axes[1]
    ax.plot(time_array, prob_a, label='Raw (kernel=7 to be applied)', color='blue', linewidth=1, alpha=0.8)
    ax.axhline(0.5, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Threshold (0.5)')
    ax.set_ylim([0, 1])
    ax.set_ylabel('Probability', fontsize=10, fontweight='bold')
    ax.set_title('Curve A Raw: Frame-level Probability (Noisy)', fontsize=11, style='italic')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Subplot 3: Smoothed Curve A (Median-filtered) - SMOOTH
    ax = axes[2]
    ax.plot(time_array, prob_a_smoothed, label='Smoothed (medfilt kernel=7)', color='blue', linewidth=1.5, alpha=0.9)
    ax.axhline(0.5, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Threshold (0.5)')
    ax.set_ylim([0, 1])
    ax.set_ylabel('Probability', fontsize=10, fontweight='bold')
    ax.set_xlabel('Time (seconds)', fontsize=10, fontweight='bold')
    ax.set_title('Curve A Smoothed: After Median Filter (kernel=7)', fontsize=11, style='italic')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    print(f"\n✓ Figure saved to: {output_path}")
    plt.close()


def plot_peak_filtered_results(prob_smoothed: np.ndarray, gt_intervals: List[Tuple[float, float]],
                               predicted_intervals: List[Tuple[float, float]], 
                               low_threshold: float, high_threshold: float,
                               sr: int, hop_mel: int, output_path: str = 'debug_result_peakfilter.png') -> None:
    """
    Plot peak-filtered results: Ground truth + filtered probability curve with thresholds + predicted intervals.
    
    Args:
        prob_smoothed: [T] smoothed frame-level probability array
        gt_intervals: List of (start_sec, end_sec) ground truth
        predicted_intervals: List of (start_sec, end_sec) predicted intervals (after peak filtering)
        low_threshold, high_threshold: Thresholds used for filtering
        sr, hop_mel: For frame-to-time conversion
        output_path: Path to save figure
    """
    fps = sr / hop_mel
    T = len(prob_smoothed)
    time_array = np.arange(T) / fps
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    # Subplot 1: Ground Truth Events
    ax = ax1
    for start_sec, end_sec in gt_intervals:
        rect = Rectangle((start_sec, 0), end_sec - start_sec, 1, 
                         facecolor='green', edgecolor='darkgreen', alpha=0.4, linewidth=2)
        ax.add_patch(rect)
    ax.set_ylim([0, 1])
    ax.set_ylabel('Ground Truth', fontsize=10, fontweight='bold')
    ax.set_title('Ground Truth Audio Event Intervals', fontsize=12, fontweight='bold')
    ax.set_yticks([])
    ax.grid(True, alpha=0.3, axis='x')
    
    # Subplot 2: Smoothed probability with peak filtering
    ax = ax2
    ax.plot(time_array, prob_smoothed, label='Smoothed probability (medfilt kernel=51)', 
            color='blue', linewidth=1.5, alpha=0.8)
    
    # Draw threshold lines
    ax.axhline(low_threshold, color='orange', linestyle='--', linewidth=2, alpha=0.7, 
               label=f'Low threshold ({low_threshold:.2f})')
    ax.axhline(high_threshold, color='red', linestyle='--', linewidth=2, alpha=0.7, 
               label=f'High threshold ({high_threshold:.2f})')
    
    # Mark predicted intervals (after peak filtering) with semi-transparent red rectangles
    for start_sec, end_sec in predicted_intervals:
        rect = Rectangle((start_sec, 0), end_sec - start_sec, 1, 
                         facecolor='red', alpha=0.2, edgecolor='darkred', linewidth=1.5)
        ax.add_patch(rect)
    
    ax.set_ylim([0, 1])
    ax.set_ylabel('Probability', fontsize=10, fontweight='bold')
    ax.set_xlabel('Time (seconds)', fontsize=10, fontweight='bold')
    ax.set_title(f'Peak-Filtered Detections (Red=Predicted, Green=GT)', fontsize=11, style='italic')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    print(f"✓ Peak-filter figure saved to: {output_path}")
    plt.close()


def generate_dummy_test_data(feature_dir: str = '.', audio_name: str = 'test_audio'):
    """Generate minimal dummy test data for standalone testing."""
    import csv
    
    # Generate dummy features [300, 128] (30 seconds at 100 fps)
    T = 300
    features = np.random.randn(T, 128).astype(np.float32)
    feature_path = os.path.join(feature_dir, f'{audio_name}_logmel.npy')
    np.save(feature_path, features)
    print(f"Generated dummy features: {feature_path} ({features.shape})")
    
    # Generate dummy labels
    label_path = os.path.join(feature_dir, 'dummy_labels.csv')
    with open(label_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['Audiofile', 'Starttime', 'Endtime'])
        writer.writeheader()
        writer.writerow({'Audiofile': f'{audio_name}.wav', 'Starttime': '0.5', 'Endtime': '2.0'})
        writer.writerow({'Audiofile': f'{audio_name}.wav', 'Starttime': '5.0', 'Endtime': '8.5'})
        writer.writerow({'Audiofile': f'{audio_name}.wav', 'Starttime': '15.0', 'Endtime': '18.0'})
    print(f"Generated dummy labels: {label_path}")
    
    return feature_path, label_path


def main():
    parser = argparse.ArgumentParser(description='Debug visualization for feature space mismatch')
    parser.add_argument('--ckpt', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--features', type=str, default=None, help='Path to .npy feature file')
    parser.add_argument('--labels', type=str, default=None, help='Path to CSV with ground truth')
    parser.add_argument('--audio-name', type=str, default='test_audio', help='Audio base name')
    parser.add_argument('--output', type=str, default='debug_result.png', help='Output figure path')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu or cuda)')
    parser.add_argument('--generate-dummy', action='store_true', help='Generate dummy test data')
    
    args = parser.parse_args()
    
    # Generate dummy data if requested
    if args.generate_dummy:
        args.features, args.labels = generate_dummy_test_data(audio_name=args.audio_name)
    
    # If features not specified, try to find one
    if args.features is None:
        from glob import glob
        candidates = glob('**/*_logmel.npy', recursive=True) + glob('**/*.npy', recursive=True)
        if candidates:
            args.features = candidates[0]
            args.audio_name = os.path.basename(candidates[0]).replace('_logmel.npy', '')
            print(f"Auto-selected features: {args.features}")
        else:
            print("ERROR: No .npy features found. Specify with --features or use --generate-dummy")
            sys.exit(1)
    
    # If labels not specified, try to find one
    if args.labels is None:
        from glob import glob
        candidates = glob('**/*.csv', recursive=True)
        if candidates:
            args.labels = candidates[0]
            print(f"Auto-selected labels: {args.labels}")
    
    print(f"\n{'='*60}")
    print(f"Debug Visualization: Feature Space Mismatch Diagnosis")
    print(f"{'='*60}")
    print(f"Checkpoint:  {args.ckpt}")
    print(f"Features:    {args.features}")
    print(f"Labels:      {args.labels}")
    print(f"Audio:       {args.audio_name}")
    print(f"Output:      {args.output}")
    print(f"{'='*60}\n")
    
    # Load checkpoint and config
    module, cfg = load_checkpoint_and_config(args.ckpt)
    sr = cfg.features.sr
    hop_mel = cfg.features.hop_mel
    seg_len = cfg.features.seg_len
    device = args.device
    
    # Load features and labels
    features, gt_intervals = load_features_and_labels(
        args.features, args.labels, args.audio_name
    )
    
    # ===== FIX 1: TRUNCATE TO 60 SECONDS FOR MEMORY & READABILITY =====
    # Transformer attention is O(N²), so 87k frames = 7.5B parameters
    # Limit to 60 seconds (6000 frames at 100 fps) for instant diagnosis + visual clarity
    MAX_DURATION_SEC = 60
    fps = sr / hop_mel
    max_frames = int(MAX_DURATION_SEC * fps)
    
    if features.shape[0] > max_frames:
        print(f"\n⚠️  Audio is {features.shape[0] / fps / 60:.1f} minutes long.")
        print(f"Truncating to first {MAX_DURATION_SEC} seconds for memory efficiency + visualization clarity")
        print(f"  Original: {features.shape[0]} frames")
        features = features[:max_frames, :]
        print(f"  Truncated: {features.shape[0]} frames\n")
        
        # Also filter GT intervals to only include those within the truncated duration
        max_time = MAX_DURATION_SEC
        gt_intervals_orig = gt_intervals
        gt_intervals = [(s, e) for s, e in gt_intervals if s < max_time]
        
        if len(gt_intervals) < len(gt_intervals_orig):
            print(f"Filtered GT intervals: {len(gt_intervals_orig)} → {len(gt_intervals)} (removed events after {MAX_DURATION_SEC}s)\n")
    
    # Verify we have ground truth data after filtering
    if len(gt_intervals) == 0:
        print("⚠️  WARNING: No ground truth intervals loaded!")
        print("       Check: 1) CSV file exists and is readable")
        print("              2) Audio name in CSV matches --audio-name argument")
        print("              3) CSV has columns: Audiofile, Starttime, Endtime")
        print("    Script will use dummy first 20 frames as support set.\n")
    
    # Extract support set and compute prototype
    support_feats = extract_support_features(features, gt_intervals, sr, hop_mel, n_support=2)
    prototype = compute_prototype(module, support_feats, sr, hop_mel, device=device)
    
    # Compute curves
    print("Starting Frame-level evaluation...\n")
    prob_a = compute_prob_a_frame_level(module, features, prototype, sr, hop_mel, device=device)
    
    # Apply median filter post-processing (kernel_size=7)
    print("Applying median filter smoothing (kernel_size=7)...")
    prob_a_smoothed = medfilt(prob_a, kernel_size=7)
    
    # Plot
    plot_comparison(prob_a, prob_a_smoothed, gt_intervals, sr, hop_mel, output_path=args.output)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Curve A (Raw):        mean_prob={prob_a.mean():.3f}, std={prob_a.std():.3f}")
    print(f"  Curve A (Smoothed):   mean_prob={prob_a_smoothed.mean():.3f}, std={prob_a_smoothed.std():.3f}")
    print(f"  Ground truth events: {len(gt_intervals)}")
    print(f"{'='*60}\n")
    
    print("Diagnosis tips:")
    print("  ✓ If curves A and B are similar -> feature space is consistent")
    print("  ✗ If curves A and B diverge -> possible feature space mismatch")
    print("  ✓ If both align with green GT blocks -> evaluation logic is correct")
    print()
    
    # ===== ADVANCED GRID SEARCH: PEAK-BASED DOUBLE-THRESHOLD FILTERING =====
    print(f"\n{'='*60}")
    print("Option A: Peak-Based Double-Threshold Filtering")
    print(f"{'='*60}")
    
    # Use optimal kernel_size=51 from previous search
    optimal_kernel_size = 51
    prob_a_filtered = medfilt(prob_a, kernel_size=optimal_kernel_size)
    
    fps_ = sr / hop_mel
    low_thresholds = [0.55, 0.60, 0.65]
    high_thresholds = [0.65, 0.70, 0.75, 0.80]
    results_peak_filtered = []
    
    # For reference: basic single-threshold result (kernel=51, threshold=0.60)
    basic_f_measure = None
    
    for low_threshold in low_thresholds:
        for high_threshold in high_thresholds:
            if high_threshold <= low_threshold:  # Skip invalid combinations
                continue
            
            # Step 1: Extract candidate intervals using low_threshold
            pred_mask = prob_a_filtered > low_threshold
            
            # Convert mask to intervals
            candidate_intervals = []
            in_event = False
            event_start = None
            
            for frame_idx, is_event in enumerate(pred_mask):
                if is_event and not in_event:
                    event_start = frame_idx / fps_
                    in_event = True
                elif not is_event and in_event:
                    event_end = frame_idx / fps_
                    duration = event_end - event_start
                    if duration >= 0.05:
                        candidate_intervals.append((event_start, event_end))
                    in_event = False
            
            if in_event:
                event_end = len(prob_a_filtered) / fps_
                duration = event_end - event_start
                if duration >= 0.05:
                    candidate_intervals.append((event_start, event_end))
            
            # Store basic result for reference (no peak filtering)
            if low_threshold == 0.60 and high_threshold == 0.65 and basic_f_measure is None:
                tp_ref = 0
                fp_ref = len(candidate_intervals)
                fn_ref = len(gt_intervals)
                matched_gt_ref = set()
                for pred_start, pred_end in candidate_intervals:
                    best_iou = 0
                    best_gt_idx = -1
                    for gt_idx, (gt_start, gt_end) in enumerate(gt_intervals):
                        if gt_idx in matched_gt_ref:
                            continue
                        inter_start = max(pred_start, gt_start)
                        inter_end = min(pred_end, gt_end)
                        if inter_end > inter_start:
                            intersection = inter_end - inter_start
                            union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
                            iou = intersection / union if union > 0 else 0
                            if iou > best_iou:
                                best_iou = iou
                                best_gt_idx = gt_idx
                    if best_iou > 0:
                        tp_ref += 1
                        fp_ref -= 1
                        matched_gt_ref.add(best_gt_idx)
                fn_ref = len(gt_intervals) - len(matched_gt_ref)
                precision_ref = tp_ref / (tp_ref + fp_ref) if (tp_ref + fp_ref) > 0 else 0
                recall_ref = tp_ref / (tp_ref + fn_ref) if (tp_ref + fn_ref) > 0 else 0
                basic_f_measure = 2 * (precision_ref * recall_ref) / (precision_ref + recall_ref) if (precision_ref + recall_ref) > 0 else 0
            
            # Step 2: Filter intervals by peak value (high_threshold)
            filtered_intervals = []
            for start_sec, end_sec in candidate_intervals:
                start_frame = int(start_sec * fps_)
                end_frame = int(end_sec * fps_)
                
                # Get max probability in this interval
                max_prob_in_interval = prob_a_filtered[start_frame:end_frame].max() if end_frame > start_frame else 0
                
                # Keep interval if it has a significant peak
                if max_prob_in_interval >= high_threshold:
                    filtered_intervals.append((start_sec, end_sec))
            
            # Step 3: Calculate TP, FP, FN using IoU-based matching
            tp = 0
            fp = len(filtered_intervals)
            fn = len(gt_intervals)
            matched_gt = set()
            
            for pred_start, pred_end in filtered_intervals:
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, (gt_start, gt_end) in enumerate(gt_intervals):
                    if gt_idx in matched_gt:
                        continue
                    
                    inter_start = max(pred_start, gt_start)
                    inter_end = min(pred_end, gt_end)
                    
                    if inter_end > inter_start:
                        intersection = inter_end - inter_start
                        union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
                        iou = intersection / union if union > 0 else 0
                        
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = gt_idx
                
                if best_iou > 0:
                    tp += 1
                    fp -= 1
                    matched_gt.add(best_gt_idx)
            
            fn = len(gt_intervals) - len(matched_gt)
            
            # Calculate F-measure, Precision, Recall
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f_measure = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            results_peak_filtered.append((low_threshold, high_threshold, f_measure, precision, recall, tp, fp, fn))
    
    # Sort by F-measure descending
    results_peak_filtered.sort(key=lambda x: x[2], reverse=True)
    
    # Print top 5 results
    print(f"\n🏆 Top 5 Peak-Filtered Parameter Combinations (kernel_size={optimal_kernel_size}):\n")
    for rank, (low_thr, high_thr, f_measure, precision, recall, tp, fp, fn) in enumerate(results_peak_filtered[:5], 1):
        print(f"  #{rank}: low_threshold={low_thr:.2f}, high_threshold={high_thr:.2f}")
        print(f"       F-measure={f_measure:.4f} | Precision={precision:.4f} | Recall={recall:.4f}")
        print(f"       TP={tp}, FP={fp}, FN={fn}")
        print()
    
    # Select best configuration for visualization
    best_low_thr, best_high_thr, best_f_measure, best_precision, best_recall, best_tp, best_fp, best_fn = results_peak_filtered[0]
    
    # Regenerate best predicted intervals for visualization
    pred_mask_best = prob_a_filtered > best_low_thr
    best_candidate_intervals = []
    in_event = False
    event_start = None
    
    for frame_idx, is_event in enumerate(pred_mask_best):
        if is_event and not in_event:
            event_start = frame_idx / fps_
            in_event = True
        elif not is_event and in_event:
            event_end = frame_idx / fps_
            duration = event_end - event_start
            if duration >= 0.05:
                best_candidate_intervals.append((event_start, event_end))
            in_event = False
    
    if in_event:
        event_end = len(prob_a_filtered) / fps_
        duration = event_end - event_start
        if duration >= 0.05:
            best_candidate_intervals.append((event_start, event_end))
    
    # Apply peak filtering
    best_filtered_intervals = []
    for start_sec, end_sec in best_candidate_intervals:
        start_frame = int(start_sec * fps_)
        end_frame = int(end_sec * fps_)
        max_prob_in_interval = prob_a_filtered[start_frame:end_frame].max() if end_frame > start_frame else 0
        
        if max_prob_in_interval >= best_high_thr:
            best_filtered_intervals.append((start_sec, end_sec))
    
    # Generate peak-filtered visualization
    plot_peak_filtered_results(prob_a_filtered, gt_intervals, best_filtered_intervals, 
                              best_low_thr, best_high_thr, sr, hop_mel, 
                              output_path='debug_result_peakfilter.png')
    
    print(f"✨ Best configuration selected: low_threshold={best_low_thr:.2f}, high_threshold={best_high_thr:.2f}")
    if basic_f_measure is not None:
        print(f"   F-measure improvement: {basic_f_measure:.4f} (single-threshold) → {best_f_measure:.4f} (peak-filtered)")
    else:
        print(f"   Peak-filtered F-measure: {best_f_measure:.4f}")
    print(f"   Metrics: TP={best_tp}, FP={best_fp}, FN={best_fn}, Precision={best_precision:.4f}, Recall={best_recall:.4f}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
