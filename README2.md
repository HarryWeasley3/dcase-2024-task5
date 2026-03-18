在训练前先进行特征预提取
```bash
python extract_features.py \
  --data-root /home/llxxll/dcase_data/Development_Set \
  --output-dir /home/llxxll/dcase_data/Features/logmel_16k \
  --splits Training_Set Validation_Set \
  --num-workers 4
```

训练
```bash
python train.py
```