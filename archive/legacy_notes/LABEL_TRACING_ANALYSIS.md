# 【标签流向深度分析】GT标签加载 → 预测生成 → 分数计算

## 1️⃣ 标签加载（Input）- Ground Truth如何进入系统

### 位置：`src/utils/evaluation.py` 第199-240行

```python
def evaluate(pred_file_path, ref_file_path, team_name, dataset, savepath, metadata=[]):
    # 【第一步】扫描验证集目录结构
    # ref_file_path 示例: /home/llxxll/dcase_data/Development_Set/Validation_Set/
    
    list_of_subsets = os.listdir(ref_file_path)  # 返回: ['HB', 'ME', 'PB']
    
    for subset in list_of_subsets:
        # 【第二步】在每个子文件夹中寻找CSV文件
        # 例如: /home/llxxll/dcase_data/Development_Set/Validation_Set/HB/*.csv
        
        gt_file_structure[dataset][subset] = [
            os.path.basename(fl)[0:-4] + ".wav"  # 【关键处理】
            # 将 "file_423_487.csv" → "file_423_487.wav"
            
            for fl in glob.glob(os.path.join(ref_file_path, subset, "*.csv"))
        ]
        
        # 构建反向映射: 音频文件名 → 对应的评估集子集
        for audiofile in gt_file_structure[dataset][subset]:
            inv_gt_file_structure[audiofile] = subset
            # 例如: inv_gt_file_structure["file_423_487.wav"] = "HB"
```

### **GT标签格式规范**
| 步骤 | 文件名格式 | 示例 |
|-----|---------|------|
| 原始CSV文件 | `{name}.csv` | `file_423_487.csv` |
| 转换后预期格式 | `{name}.wav` | `file_423_487.wav` |
| GT字段要求 | Audiofilename列 | `file_423_487.wav` |

---

## 2️⃣ 预测生成（Output）- 模型如何生成预测CSV

### 流程链路

#### 阶段A：测试数据加载 - `src/datamodules/components/test_loader_ada_seglen_better_neg_v2.py` 第837-881行

```python
def read_file(self, file):  # file 是CSV文件的完整路径
    # 示例: file = "/home/llxxll/dcase_data/Development_Set/Validation_Set/HB/file_423_487.csv"
    
    audio_path = file.replace("csv", "wav")
    # 【转换结果】audio_path = ".../HB/file_423_487.wav" (完整路径)
    
    # ... 其他处理 ...
    
    return (
        stack_trans(feat_pos, seg_len),
        stack_trans(feat_neg, seg_len),
        stack_trans(feat_query, seg_len),
        ...,
        audio_path,  # 【返回：完整路径 + .wav】
        ...
    )

def __getitem__(self, idx):
    feat_file = self.all_csv_files[idx]
    res = self.read_file(feat_file)
    # 解包...
    audio_path,  # 【此时audio_path是完整路径】
    # ...
    
    return (
        (...),  # 特征数据
        strt_index_query,
        audio_path,   # 【关键：传递给test_step】
        seg_len,
    )
```

#### 阶段B：预测循环 - `src/models/prototype_module.py` 第143-285行

```python
def test_step(self, batch: Any, batch_idx: int):
    (
        ...
    ), strt_index_query, audio_name, seg_len = batch
    
    # audio_name 此时是完整路径: "/home/.../HB/file_423_487.wav"
    
    # ... 调用evaluate_prototypes ...
    
    audio_name = os.path.basename(audio_name[0])
    # 【CRITICAL POINT】第209行：提取只有文件名部分
    # audio_name 现在变成: "file_423_487.wav"
    
    for k in onset_offset.keys():
        # 将文件名保存到内存
        name = np.repeat(audio_name, len(onset_offset[k][0]))
        
        self.onset_offset[k]["name_arr"] = np.append(
            self.onset_offset[k]["name_arr"], name
        )
        self.onset_offset[k]["onset_arr"] = np.append(...)
        self.onset_offset[k]["offset_arr"] = np.append(...)
```

#### 阶段C：CSV写入 - `src/models/prototype_module.py` 第386-405行

```python
def test_epoch_end(self, outputs: List[Any]):
    for k in self.onset_offset.keys():
        df_out = pd.DataFrame(
            {
                "Audiofilename": [
                    os.path.basename(x) 
                    # 【冗余处理】但x已经是文件名了
                    for x in self.onset_offset[k]["name_arr"]
                ],
                "Starttime": self.onset_offset[k]["onset_arr"],
                "Endtime": self.onset_offset[k]["offset_arr"],
            }
        )
        os.makedirs(str(k), exist_ok=False)
        csv_path = "%s/Eval_raw.csv" % k
        df_out.to_csv(csv_path, index=False)
        # 【OUTPUT】在目录 k/ 下生成 Eval_raw.csv
        # 其中Audiofilename列的格式为: "file_423_487.wav"
        
        # ... 后续后处理和评分 ...
```

### **预测CSV格式规范**
| 列名 | 格式 | 示例 |
|------|-----|------|
| Audiofilename | `{name}.wav` | `file_423_487.wav` |
| Starttime | float秒 | `0.123` |
| Endtime | float秒 | `0.456` |

---

## 3️⃣ 分数计算（Scoring）- 如何进行GT vs Pred比对

### 位置：`src/utils/evaluation.py` 第221-261行

```python
def evaluate(pred_file_path, ref_file_path, ...):
    # 【第一步】读取预测CSV
    pred_csv = pd.read_csv(pred_file_path, dtype=str)
    # 验证表头
    if list(pred_csv.columns) != ["Audiofilename", "Starttime", "Endtime"]:
        exit(1)  # 格式不对会直接失败！
    
    # 【第二步】按音频文件名分组预测
    pred_events_by_audiofile = dict(tuple(pred_csv.groupby("Audiofilename")))
    # 返回: {
    #   "file_423_487.wav": <DataFrame with rows for this file>,
    #   "file_97_113.wav": <DataFrame with rows for this file>,
    #   ...
    # }
    
    counts_per_audiofile = {}
    for audiofilename in list(pred_events_by_audiofile.keys()):
        # 【第三步】查表：这个预测文件是否在GT中？
        if audiofilename not in inv_gt_file_structure.keys():
            continue  # Skip if not in GT (Test set)
        
        # 【第四步】构造GT CSV的完整路径
        # inv_gt_file_structure["file_423_487.wav"] = "HB"
        subset = inv_gt_file_structure[audiofilename]
        
        gt_csv_path = os.path.join(
            ref_file_path,              # /home/.../Validation_Set/
            subset,                      # HB
            audiofilename[0:-4] + ".csv" # file_423_487.csv
        )
        # 【完整路径】/home/.../Validation_Set/HB/file_423_487.csv
        
        # 【第五步】读取对应的GT CSV
        ref_events_this_audiofile_all = pd.read_csv(
            gt_csv_path,
            dtype={"Starttime": np.float64, "Endtime": np.float64}
        )
        
        # 【第六步】移除5-shot标注
        ref_events_this_audiofile = remove_shots_from_ref(
            ref_events_this_audiofile_all, number_shots=5
        )
        
        # 【第七步】计算TP, FP, FN
        tp_count, fp_count, fn_count, total = compute_tp_fp_fn(
            pred_events_by_audiofile[audiofilename],  # 预测
            ref_events_this_audiofile                 # GT
        )
        
        counts_per_audiofile[audiofilename] = {
            "TP": tp_count,
            "FP": fp_count,
            "FN": fn_count,
            "total_n_pos_events": total,
        }
```

### **匹配流程图**

```
预测CSV                GT标签库
┌─────────────┐        ┌─────────────────┐
│ Audiofilename       │ /Validation_Set/ │
├─────────────┤        │  ├─ HB/          │
│file_423_487.wav│──┐  │  │  ├─ file_423_487.csv
│file_97_113.wav│──┼──┼──│  │  ├─ ...
│R4_cleaned...│──┤  │  │  ├─ ME/          │
│             │  │  │  │  ├─ PB/          │
└─────────────┘  │  │  └─────────────────┘
                 │  │
                 └──▶ inv_gt_file_structure
                    {
                      "file_423_487.wav": "HB",
                      "file_97_113.wav": "HB",
                      "R4_cleaned...": "ME",
                      ...
                    }
```

---

## 4️⃣ Audiofilename一致性检查

### ✅ 正确的流程（预期的）

| 环节 | Audiofilename格式 | 包含.wav? | 示例 |
|-----|-------------------|---------|------|
| GT CSV目录 | `{name}.csv` | N/A | `file_423_487.csv` |
| GT期望值 | `{name}.wav` | **✓ 是** | `file_423_487.wav` |
| Predict CSV | `{name}.wav` | **✓ 是** | `file_423_487.wav` |
| 匹配查表 | 完全相同 | **✓ 是** | `file_423_487.wav` = `file_423_487.wav` |

### ⚠️ 可能出现的问题

#### 问题A：预测CSV中缺少.wav后缀
```
Predict CSV: "file_423_487"  ← 💥 NO .wav
GT Expected: "file_423_487.wav"
结果: inv_gt_file_structure查表失败 → 跳过这条记录
```

#### 问题B：预测CSV包含目录路径前缀
```
Predict CSV: "HB/file_423_487.wav"  ← 💥 多了路径
GT Expected: "file_423_487.wav"
结果: 查表失败 → 记录被跳过
```

#### 问题C：音频文件名转换时发生错误
```
例如在test_step中：
audio_name = os.path.basename(audio_name[0])

如果audio_name[0]不是有效的路径格式：
  → audio_name仍然可能保留原值
  → 最后保存的Audiofilename可能不是预期格式
```

---

## 5️⃣ 【0分Bug诊断】

### 最可能的原因排序

| 排序 | 原因 | 表现 | 诊断方法 |
|------|-----|------|---------|
| 🔴 **1** | Audiofilename格式不匹配 | 评分函数中`inv_gt_file_structure`查表失败，所有文件被跳过 | 检查predict CSV是否有.wav后缀 |
| 🔴 **2** | CSV列名错误 | evaluate()函数在第227行直接exit(1) | 查看CSV表头是否完全为["Audiofilename", "Starttime", "Endtime"] |
| 🟡 **3** | 时间单位错误 | GT和Predict时间不在同一量级，IoU计算全为0 | 比较时间范围（GT vs Predict） |
| 🟡 **4** | 路径不存在 | GT CSV路径无法找到，FN被记为所有events | 检查ref_file_path是否正确指向/Validation_Set/ |
| 🟢 **5** | IoU阈值设置 | MIN_IOU_TH=0.3，可能真的没有足够重叠 | 计算实际IoU分布 |

---

## 6️⃣ 【立即行动】检查清单

### ✅ 步骤1：查看实际输出的predict CSV

```bash
cd /home/llxxll/pyProj/dcase-t5/baselines/dcase2024_task5

# 打开最新生成的predict CSV
head -20 logs/evaluations/runs/eval/2026-03-18_15-04-09/0.2/Eval_raw.csv
```

**需要检查的内容**：
- [ ] 第一列（Audiofilename）是否有.wav后缀？
- [ ] 是否有目录路径前缀如"HB/"？
- [ ] Starttime/Endtime是否以秒为单位（0-~50范围）？

### ✅ 步骤2：验证evaluate()函数的GT路径读取

```bash
python3 << 'EOF'
import os
import glob
import pandas as pd

ref_file_path = "/home/llxxll/dcase_data/Development_Set/Validation_Set/"

# 重现evaluate()的GT扫描逻辑
list_of_subsets = os.listdir(ref_file_path)
print("Subsets found:", list_of_subsets)

for subset in list_of_subsets:
    csv_files = glob.glob(os.path.join(ref_file_path, subset, "*.csv"))
    print(f"\n{subset}/ - Found {len(csv_files)} CSV files")
    
    gt_names = [os.path.basename(fl)[0:-4] + ".wav" for fl in csv_files]
    print(f"  Expected GT Audiofilenames (first 3):")
    for name in gt_names[:3]:
        print(f"    - {name}")
EOF
```

### ✅ 步骤3：对比predict CSV与GT期望值

```bash
python3 << 'EOF'
import pandas as pd

pred_csv = "/home/llxxll/pyProj/dcase-t5/baselines/dcase2024_task5/logs/evaluations/runs/eval/2026-03-18_15-04-09/0.2/Eval_raw.csv"

df = pd.read_csv(pred_csv)
print("Predict CSV columns:", list(df.columns))
print("\nPredicted Audiofilenames (unique, first 5):")
for name in df['Audiofilename'].unique()[:5]:
    print(f"  - {name}")

print("\n【是否有.wav后缀】")
has_wav = df['Audiofilename'].str.contains(r'\.wav$').any()
print(f"  {has_wav}")

print("\n【是否有目录路径】")
has_path = df['Audiofilename'].str.contains('/').any()
print(f"  {has_path}")
EOF
```

### ✅ 步骤4：追踪test_step中audio_name的处理

在 `src/models/prototype_module.py` 第209行添加调试输出：

```python
audio_name = os.path.basename(audio_name[0])
print(f"[DEBUG test_step] audio_name after basename: {audio_name}")  # 添加这行
```

然后重新运行测试并查看输出。

---

## 总结

**最可能的0分原因**：
1. **预测CSV的Audiofilename缺少.wav后缀** ← 最高概率
2. **CSV表头不匹配** ← 会直接报错
3. **GT路径设置错误** → evaluate()无法找到CSV文件
4. **时间秩序问题** → 导致所有IoU=0

**下一步行动**：
运行上面的4个检查步骤，报告输出结果，我会立即定位具体的问题点。
