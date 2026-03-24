#!/usr/bin/env python3
"""
QUICK START GUIDE FOR debug_plot.py
===================================

This script performs minimal-cost A/B diagnostic visualization to detect feature space 
mismatch in your evaluation pipeline. Execution takes ~30-60 seconds on a single audio file.

## USAGE

### Option 1: Auto-discovery (simplest)
python debug_plot.py --ckpt <your_checkpoint.ckpt>

The script will auto-find the first .npy feature file and corresponding CSV label file.

### Option 2: Explicit paths (recommended)
python debug_plot.py \\
  --ckpt logs/experiments/runs/baseline/2026-03-18_00-44-45/checkpoints/epoch_020_val_acc_0.98.ckpt \\
  --features path/to/audio_logmel.npy \\
  --labels path/to/labels.csv \\
  --audio-name audio_base_name

### Option 3: Generate dummy test data (for debugging)
python debug_plot.py \\
  --ckpt <your_checkpoint.ckpt> \\
  --generate-dummy \\
  --device cpu

## INPUT REQUIREMENTS

1. **--ckpt (required)**
   - Path to PyTorch Lightning checkpoint (.ckpt file)
   - Must contain model state_dict and hyperparameters
   - Example: logs/experiments/runs/baseline/2026-03-18_00-44-45/checkpoints/epoch_020_val_acc_0.98.ckpt

2. **--features (auto-discovered if not provided)**
   - Path to pre-extracted log-Mel features as NumPy array
   - Shape: [T, 128] (T = time frames, 128 = frequency bins)
   - Data type: float32
   - Naming convention: *_logmel.npy
   - Note: This MUST be pre-extracted offline; script does NOT extract from audio

3. **--labels (auto-discovered if not provided)**
   - CSV file with ground truth intervals
   - Required columns: Audiofile, Starttime, Endtime
   - Time in seconds (float)
   - Example:
     ```csv
     Audiofile,Starttime,Endtime
     audio.wav,0.5,2.0
     audio.wav,5.0,8.5
     ```

## OUTPUT

Generates: debug_result.png (3-subplot figure)

Subplot 1: Ground Truth - Green blocks show event intervals
Subplot 2: Curve A (Frame-level) - Probability computed using unpooled query tokens vs. pooled prototype  
Subplot 3: Curve B (Sliding window) - Probability computed per sliding window with per-window pooling

## INTERPRETATION

**What to look for:**

✓ Curves A and B are similar → Feature spaces are consistent; eval logic is working correctly
✗ Curves A and B differ significantly → Likely feature space mismatch (training vs. eval distribution)
✓ Both curves peak at green GT blocks → Evaluation logic is sound
✗ Curves don't align with GT → Different issue (may be model quality, not feature space)

**Example scenarios:**

1. **Good result**: Both curves show clean peaks aligned with GT blocks
   - Conclusion: No feature space mismatch; low F-measure likely due to model quality

2. **Mismatch suspected**: Curve A high prob everywhere, Curve B low prob; neither aligns with GT
   - Conclusion: Likely feature space distribution mismatch between training (pooled) and testing (unpooled)
   - Action: Review segment lengths, pooling strategy consistency

3. **Mismatch confirmed**: Curve A and B show opposite behaviors at same time steps
   - Conclusion: Definite feature space misalignment
   - Actions:
     a) Ensure support set features use same preprocessing as training
     b) Verify token stride matches between training and testing
     c) Check if pooling is applied uniformly to both query and support


## TECHNICAL DETAILS

**Key hyperparameters** (extracted from checkpoint or config):
- sr = 16000 Hz (sample rate)
- hop_mel = 160 (hop length for Mel-spectrogram)
- fps = sr / hop_mel = 100 frames/second (10 ms per frame)
- seg_len = 0.2s = 20 frames (support segment length)
- embedding_dim = 2048 (final embedding dimension)

**Curve A (Frame-level) computation:**
1. Load query features [T, 128]
2. Forward pass with return_sequence=True → [1, T_tokens, D_backbone]
3. Apply projection layer to match embedding dimension
4. Compute Euclidean distance squared to pooled prototype
5. Convert distances to probabilities using softmax(-dist)
6. Interpolate back to original frame resolution (if backbone downsampled)

**Curve B (Sliding window) computation:**
1. Slide a window of length seg_len=20 frames with hop_seg=5 frames
2. For each window, forward pass normally (default pooling applied)
3. Compute distance to pooled prototype
4. Convert to probability
5. Assign probability to window center frame
6. Linearly interpolate between window centers

**Prototype computation (source of truth):**
- Extract first N ground-truth positive segments as support set
- For each segment, forward pass WITHOUT return_sequence (applies pooling)
- Average all support embeddings → final prototype [D]
- This matches training-time prototype extraction exactly

## COMMON ISSUES & SOLUTIONS

**Issue: "No .npy features found"**
- Solution: Run data_preparation.py first to extract features
- Or specify explicit path with --features

**Issue: "Missing key: model"**
- Solution: Ensure test.yaml exists in configs/ directory with proper defaults

**Issue: Feature dimensions don't match (E.g. ValueError: size mismatch)**
- Solution: Verify --audio-name matches the actual audio file basename
- Ensure feature file has shape [T, 128]

**Issue: Script is slow (>2 minutes)**
- Solution: This is expected for large feature matrices (>10000 frames)
- Try with smaller audio segment or use --generate-dummy for testing

**Issue: Both curves are flat/uniform**
- Solutions:
  a) Dummy data was generated; use real features for meaningful diagnosis
  b) Prototype is trivial; ensure ground truth intervals have sufficient samples
  c) Distance scale is very small; check if model converged during training


## EXPECTED RUNTIME

- With dummy data (~300 frames): ~15-30 seconds
- With real data (~1000-3000 frames): ~30-60 seconds
- With long audio (>10000 frames): ~120+ seconds


## ADVANCED USAGE

### Diagnosing multiple audio files in batch
```bash
for wav in data/Validation_Set/audio_*.wav; do
  audio_name=$(basename "$wav" .wav)
  features="data/Validation_Set/${audio_name}_logmel.npy"
  
  python debug_plot.py \\
    --ckpt <checkpoint> \\
    --features "$features" \\
    --audio-name "$audio_name" \\
    --output "debug_${audio_name}.png"
done
```

### Using GPU for faster computation
```bash
python debug_plot.py \\
  --ckpt <checkpoint> \\
  --device cuda
```

### Custom segment and hop lengths (modify code)
Edit compute_prob_b_sliding_window() call in main():
```python
prob_b = compute_prob_b_sliding_window(module, features, prototype, sr, hop_mel, 
                                       seg_len=0.3,  # 300ms segments
                                       hop_seg=0.05,
                                       device=device)
```


## KEY IMPLEMENTATION DETAILS

The script strictly ensures three critical details match your source code:

1. **Prototype Generation (Source of Truth)**
   - Extracts from ground truth support samples
   - Uses forward pass WITH implicit pooling (return_sequence=False)
   - Takes mean across support set
   - Matches training-time prototype computation exactly

2. **Time-Frame Conversion Precision**
   - sr = 16000, hop_mel = 160 → fps = 100 frames/sec
   - frame_idx = int(time_sec * fps) for deterministic conversion
   - Handles backbone downsampling via interpolation

3. **Distance-to-Probability Mapping**
   - Euclidean distance squared: d² = Σ(query_token_i - prototype)²
   - Softmax over 2 classes: softmax(-d_dist, -d_neg)
   - Matches source code (evaluate_prototypes in prototype_module.py)
   - Uses projection layer if backbone output dimension ≠ embedding_dim

"""
