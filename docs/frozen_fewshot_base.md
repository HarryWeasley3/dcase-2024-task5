# Frozen Few-Shot Base

## 1) 模块定位（当前代码）

| 模块 | 主要位置 |
|---|---|
| 数据组织 / episode 构造 | `src/datamodules/components/dynamic_pcen_dataset.py`, `src/datamodules/components/dynamic_pcen_dataset_val.py`, `src/datamodules/components/test_loader_ada_seglen_better_neg_v2.py`, `src/datamodules/prototype_datamodule.py` |
| feature extraction | `src/datamodules/components/pcen.py`, `extract_features.py`（离线特征） |
| shared encoder | `src/models/components/ssl_encoder.py`, `src/models/components/byol_a.py`, 以及 `src/models/components/frozen_backbone.py` |
| prototype / reference builder | `src/models/prototype_module.py`（`pos_proto` / `pos_ref` / negative proto/ref） |
| similarity scoring | `src/models/prototype_module.py`（prototype distance / token scoring）, `src/models/components/local_matcher.py`, `src/models/components/frame_ref_scorer.py` |
| timeline reconstruction | `src/models/prototype_module.py`（`_build_reconstructed_time_axis`, `_project_probs_to_global_grid`） |
| overlap aggregation | `src/models/prototype_module.py`（`_normalize_overlap_aggregation`, `_project_probs_to_global_grid`） |
| thresholding / event post-processing | `src/models/prototype_module.py`（threshold extraction）, `src/utils/post_proc.py`, `src/utils/post_proc_new.py`, `src/utils/postprocessing_interface.py` |
| evaluation | `src/utils/evaluation.py`, `src/models/prototype_module.py`（`_run_canonical_eval`） |

## 2) 冻结范围

冻结项（通过 `configs/frozen_fewshot_base.yaml` + `src/utils/frozen_baseline.py` 约束）：
- 数据组织：保持现有 support/negative/query 组织与 few-shot 采样路径
- 推理 timeline：`eval_param.timeline_mode=global_grid`
- overlap aggregation：`eval_param.overlap_aggregation=max`
- canonical 评估脚本与指标：继续使用 `src/utils/evaluation.py`
- baseline 主流程：`PrototypeModule` 的训练/测试主体逻辑不改

## 3) 可变范围（仅这些）

- `encoder`：主 encoder/可选次 encoder
- `fusion`：多 encoder 融合方式
- `post-processing`：`none` / `post_proc` / `post_proc_new`

相关接口：
- encoder + fusion：`src/models/components/frozen_backbone.py`, `src/models/components/fusion.py`
- post-processing：`src/utils/postprocessing_interface.py`

## 4) 运行 Frozen Baseline

训练+测试（使用 frozen 基座主配置）：

```bash
python train.py --config-name frozen_fewshot_base
```

仅测试（用 dedicated frozen test 配置）：

```bash
python test.py --config-name frozen_fewshot_test \
  ckpt_path=/abs/path/to/your.ckpt
```

## 5) 添加新 Encoder / Fusion

推荐在 `configs/frozen_fewshot_base.yaml` 里改 `frozen_variable`：

```yaml
frozen_variable:
  encoder:
    primary:
      _target_: your.encoder.Class
      # your args
    secondary:
      _target_: your.second.encoder.Class  # 单 encoder 时设为 null
      # your args
  fusion:
    _target_: src.models.components.fusion.WeightedSumFusion
    max_streams: 2
```

实现位置：
- 新 encoder：放到 `src/models/components/`，实现 `forward(x, return_sequence=...)`
- 新 fusion：放到 `src/models/components/fusion.py`（或同目录新文件），接口与 `BaseFusion` 一致

## 6) 最小回归检查（重构前后等价）

1. 用重构前代码跑一次，记录输出目录（包含 `*/Eval_raw.csv` 与评估 report json）。  
2. 用重构后 frozen 配置跑一次，得到新输出目录。  
3. 执行：

```bash
python scripts/check_frozen_regression.py \
  --baseline-dir /abs/path/to/run_before \
  --candidate-dir /abs/path/to/run_after \
  --tol 1e-6
```

判定标准：
- `Eval_raw.csv` 行数、文件名序列一致
- canonical postproc CSV 一致
- 起止时间差异在容差内（默认 `1e-6`）
- `overall_scores` 与 `scores_per_subset` 差异在容差内
- 若存在 `prob_comb/*.npy`，其 shape 一致
