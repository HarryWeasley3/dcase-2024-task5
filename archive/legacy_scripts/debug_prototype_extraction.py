#!/usr/bin/env python
"""
Quick debug script to test prototype extraction
"""
import sys
import os
import numpy as np
import torch
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Import datamodule
from datamodules.prototype_datamodule import PrototypeDataModule
from omegaconf import OmegaConf, DictConfig

# Create minimal config
config = DictConfig({
    'data_dir': '/home/llxxll/pyProj/dcase-t5/baselines/dcase2024_task5/data/',
    'train_param': {
        'sr': 16000,
        'seg_len': 0.2,
        'n_shot': 5,
        'k_way': 5,
        'device': 'cuda',
        'lr_rate': 0.001,
        'backbone_lr': 1.0e-05,
        'scheduler_gamma': 0.5,
        'scheduler_step_size': 10,
        'epochs': 50,
        'num_episodes': 2000,
        'adaptive_seg_len': True,
        'use_validation_first_5': False,
        'negative_train_contrast': True,
        'negative_seg_search': False,
        'merging_segment': False,
        'remove_long_segment': False,
        'padd_tail': False,
    },
    'eval_param': {
        'samples_neg': 150,
        'iterations': 3,
        'query_batch_size': 8,
        'negative_set_batch_size': 16,
        'threshold': 0.9,
        'median_filter_size': 51,
        'l2_normalize_features': False,
        'peak_filtering_enabled': True,
        'low_threshold': 0.5,
        'high_threshold': 0.6,
        'min_event_duration': 0.05,
        'postproc_thresholds': [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
        'postproc_min_durations': [0.1, 0.15, 0.2],
    },
    'path': {
        'root_dir': '/home/llxxll/dcase_data',
        'train_dir': '/home/llxxll/dcase_data/Development_Set/Training_Set',
        'eval_dir': '/home/llxxll/dcase_data/Development_Set/Validation_Set',
        'test_dir': None,
        'extra_train_dir': None,
        'mask_dir': None,
        'feat_path': '/home/llxxll/dcase_data/Features',
        'feat_train': '/home/llxxll/dcase_data/Features/feat_train',
        'feat_eval': '/home/llxxll/dcase_data/Features/feat_eval',
    },
    'features': {
        'seg_len': 0.2,
        'hop_seg': 0.05,
        'eps': 2.220446049250313e-16,
        'apply_global_norm': False,
        'offline_feat_dir': '/home/llxxll/dcase_data/Features/logmel_16k',
        'use_offline_features': True,
        'specaugment_time_mask': 0,
        'specaugment_freq_mask': 0,
        'fmax': 8000,
        'fmin': 0,
        'sr': 16000,
        'n_fft': 400,
        'n_mels': 128,
        'hop_mel': 160,
        'feature_types': 'logmel',
        'embedding_dim': 2048,
        'drop_rate': 0.1,
        'with_bias': False,
        'non_linearity': 'leaky_relu',
        'time_max_pool_dim': 4,
        'layer_4': False,
        'test_seglen_len_lim': 30,
        'test_hoplen_fenmu': 3,
    },
    'batch_size': 32,
    'num_workers': 0,
    'pin_memory': False,
    'persistent_workers': False,
})

print("Creating DataModule...")
dm = PrototypeDataModule(config)

print("Setting up data...")
dm.setup("test")

# Get test dataloader
test_loader = dm.test_dataloader()
print(f"Test loader created: {test_loader}")

# Get first batch
print("\nGetting first batch from test loader...")
batch = next(iter(test_loader))
print(f"Got batch!")

# Check if tuple or dict
if isinstance(batch, dict):
    print(f"Batch is dict with keys: {batch.keys()}")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.shape}")
        elif isinstance(v, list):
            print(f"  {k}: list of len {len(v)}")
        else:
            print(f"  {k}: {type(v)}")
elif isinstance(batch, (list, tuple)):
    print(f"Batch is {type(batch).__name__} with {len(batch)} elements:")
    for i, item in enumerate(batch):
        if isinstance(item, torch.Tensor):
            print(f"  [{i}]: {item.shape}")
        elif isinstance(item, list):
            print(f"  [{i}]: list of len {len(item)}")
        else:
            print(f"  [{i}]: {type(item)}")
else:
    print(f"Batch type: {type(batch)}")

print("\n✓ Test data loading succeeded!")
