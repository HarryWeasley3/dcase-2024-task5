#!/usr/bin/env python3
"""
Quick test script to verify median filter implementation works correctly.
"""

import numpy as np
from scipy.signal import medfilt
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Generate synthetic noisy probability data
np.random.seed(42)
T = 600  # 6 seconds at 100 fps
fps = 100

# Create noisy base signal
prob_a_raw = np.random.uniform(0.2, 0.8, T)

# Add clear peaks in the gt_intervals regions
gt_intervals = [(2.0, 3.5), (4.0, 4.5), (5.0, 5.5)]
for start_sec, end_sec in gt_intervals:
    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)
    prob_a_raw[start_frame:end_frame] = np.random.uniform(0.75, 0.95, end_frame - start_frame)

# Apply median filter (kernel_size=7)
prob_a_smoothed = medfilt(prob_a_raw, kernel_size=7)

# Create visualization identical to the modified plot_comparison()
time_array = np.arange(T) / fps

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
ax.plot(time_array, prob_a_raw, label='Raw (kernel=7 to be applied)', color='blue', linewidth=1, alpha=0.8)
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
plt.savefig('test_medfilt_result.png', dpi=100)
print("✓ Test visualization saved to: test_medfilt_result.png")
print(f"\nStatistics:")
print(f"  Raw:      mean={prob_a_raw.mean():.3f}, std={prob_a_raw.std():.3f}, min={prob_a_raw.min():.3f}, max={prob_a_raw.max():.3f}")
print(f"  Smoothed: mean={prob_a_smoothed.mean():.3f}, std={prob_a_smoothed.std():.3f}, min={prob_a_smoothed.min():.3f}, max={prob_a_smoothed.max():.3f}")
print(f"\nGround truth events: {len(gt_intervals)}")
print("✓ Median filter (kernel=7) successfully applied to synthetic noisy data!")
