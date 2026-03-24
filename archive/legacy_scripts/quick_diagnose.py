#!/usr/bin/env python3
"""
【快速诊断脚本】检查标签流向中的关键问题
"""

import os
import sys
import pandas as pd
import glob
import numpy as np
from pathlib import Path

def print_header(title):
    print("\n" + "="*80)
    print(f"【{title}】")
    print("="*80)

def check_predict_csv(pred_csv_path):
    """检查预测CSV的格式"""
    print_header("诊断 A：预测CSV格式检查")
    
    if not Path(pred_csv_path).exists():
        print(f"❌ 预测CSV不存在: {pred_csv_path}")
        return False
    
    # 读取并检查
    df = pd.read_csv(pred_csv_path)
    print(f"✓ 成功读取预测CSV，共 {len(df)} 行")
    
    # 检查列名
    expected_cols = ["Audiofilename", "Starttime", "Endtime"]
    actual_cols = list(df.columns)
    print(f"\n列名检查:")
    print(f"  期望: {expected_cols}")
    print(f"  实际: {actual_cols}")
    
    if actual_cols != expected_cols:
        print(f"  ❌ 列名不匹配！")
        return False
    else:
        print(f"  ✓ 列名正确")
    
    # 检查Audiofilename格式
    print(f"\nAudiofilename格式检查 (前5个):")
    for i, name in enumerate(df['Audiofilename'].unique()[:5]):
        print(f"  {i+1}. {repr(name)}")
    
    print(f"\n  统计分析:")
    has_wav = df['Audiofilename'].str.contains(r'\.wav$', na=False).sum()
    total = len(df)
    print(f"    - 包含 .wav 后缀: {has_wav}/{total} ({has_wav*100//total}%)")
    
    has_path = df['Audiofilename'].str.contains('/', na=False).sum()
    print(f"    - 包含目录路径 /: {has_path}/{total} ({has_path*100//total if total>0 else 0}%)")
    
    if has_path > 0:
        print(f"  ❌ 警告：存在包含路径的Audiofilename")
        examples = df[df['Audiofilename'].str.contains('/', na=False)]['Audiofilename'].unique()[:3]
        print(f"     示例: {examples}")
    
    # 检查时间范围
    print(f"\n时间范围检查:")
    start_min = df['Starttime'].astype(float).min()
    start_max = df['Starttime'].astype(float).max()
    end_max = df['Endtime'].astype(float).max()
    
    print(f"  Starttime: [{start_min:.3f}, {start_max:.3f}]")
    print(f"  Endtime 最大值: {end_max:.3f}")
    
    if start_max > 2000 or end_max > 2000:
        print(f"  ❌ 时间范围过大（可能是帧而非秒）")
    else:
        print(f"  ✓ 时间范围正常")
    
    return True

def check_gt_structure(ref_file_path):
    """检查GT标签库的结构"""
    print_header("诊断 B：GT标签库结构检查")
    
    if not Path(ref_file_path).exists():
        print(f"❌ 标签库路径不存在: {ref_file_path}")
        return False
    
    list_of_subsets = os.listdir(ref_file_path)
    print(f"✓ 发现子集: {list_of_subsets}")
    
    gt_file_structure = {}
    inv_gt_file_structure = {}
    
    for subset in list_of_subsets:
        subset_path = os.path.join(ref_file_path, subset)
        if not os.path.isdir(subset_path):
            continue
        
        csv_files = glob.glob(os.path.join(subset_path, "*.csv"))
        print(f"\n{subset}/ - {len(csv_files)} 个CSV文件")
        
        gt_file_structure[subset] = [
            os.path.basename(fl)[0:-4] + ".wav" for fl in csv_files
        ]
        
        for audiofile in gt_file_structure[subset]:
            inv_gt_file_structure[audiofile] = subset
        
        # 显示前3个
        for name in gt_file_structure[subset][:3]:
            print(f"    - {repr(name)}")
        if len(csv_files) > 3:
            print(f"    ... 还有 {len(csv_files)-3} 个")
    
    print(f"\n总计GT Audiofilenames: {len(inv_gt_file_structure)} 个")
    print(f"反向映射 inv_gt_file_structure (前5个):")
    for i, (name, subset) in enumerate(list(inv_gt_file_structure.items())[:5]):
        print(f"  {i+1}. {repr(name)} → {subset}")
    
    return inv_gt_file_structure

def match_predictions_to_gt(pred_csv_path, inv_gt_file_structure):
    """检查预测是否能与GT匹配"""
    print_header("诊断 C：预测-GT匹配检查")
    
    df = pd.read_csv(pred_csv_path)
    pred_filenames = set(df['Audiofilename'].unique())
    gt_filenames = set(inv_gt_file_structure.keys())
    
    print(f"预测CSV中的唯一文件数: {len(pred_filenames)}")
    print(f"GT标签库中的唯一文件数: {len(gt_filenames)}")
    
    matched = pred_filenames & gt_filenames
    only_in_pred = pred_filenames - gt_filenames
    only_in_gt = gt_filenames - pred_filenames
    
    print(f"\n匹配结果:")
    print(f"  ✓ 成功匹配: {len(matched)} 个")
    print(f"  ❌ 仅在预测中: {len(only_in_pred)} 个")
    print(f"  ⚠️  仅在GT中: {len(only_in_gt)} 个")
    
    match_rate = len(matched) / max(len(pred_filenames), len(gt_filenames)) * 100
    print(f"\n  匹配率: {match_rate:.1f}%")
    
    if len(only_in_pred) > 0:
        print(f"\n  【仅在预测中的文件】(前5个):")
        for name in list(only_in_pred)[:5]:
            print(f"    - {repr(name)}")
    
    if len(only_in_gt) > 0:
        print(f"\n  【仅在GT中的文件】(前5个):")
        for name in list(only_in_gt)[:5]:
            print(f"    - {repr(name)}")
    
    if match_rate < 50:
        print(f"\n  🚨 【严重问题】匹配率 < 50%，可能导致0分")
    
    return len(matched) > 0

def check_specific_file(pred_csv_path, inv_gt_file_structure, target_file="file_423_487.wav"):
    """针对特定文件进行深度检查"""
    print_header(f"诊断 D：特定文件深度检查 - {target_file}")
    
    df = pd.read_csv(pred_csv_path)
    
    # 在GT中查找
    if target_file in inv_gt_file_structure:
        subset = inv_gt_file_structure[target_file]
        print(f"✓ 在GT中找到: {target_file} (属于 {subset})")
    else:
        print(f"❌ 在GT中未找到: {target_file}")
        # 尝试模糊查找
        print(f"\n  尝试模糊查找...")
        base_name = target_file.replace(".wav", "")
        similar = [k for k in inv_gt_file_structure.keys() if base_name in k]
        if similar:
            print(f"  找到相似的: {similar}")
        else:
            print(f"  未找到相似的文件")
    
    # 在预测中查找
    pred_for_file = df[df['Audiofilename'] == target_file]
    if len(pred_for_file) > 0:
        print(f"\n✓ 在预测中找到: {len(pred_for_file)} 行")
        print(f"\n  预测的时间间隔 (前5个):")
        for idx, row in pred_for_file.head().iterrows():
            start = float(row['Starttime'])
            end = float(row['Endtime'])
            duration = end - start
            print(f"    [{start:.3f}s - {end:.3f}s] (时长: {duration:.3f}s)")
    else:
        print(f"\n❌ 在预测中未找到: {target_file}")
        # 尝试模糊查找
        print(f"\n  尝试模糊查找...")
        similar_preds = df[df['Audiofilename'].str.contains(target_file.replace(".wav", ""), na=False)]['Audiofilename'].unique()
        if len(similar_preds) > 0:
            print(f"  找到相似的预测: {similar_preds}")
        else:
            print(f"  未找到相似的预测")

def main():
    print("\n" + "█"*80)
    print("█  【标签流向快速诊断脚本】0分Bug深度检查")
    print("█"*80)
    
    # 配置
    pred_csv_path = input("\n请输入预测CSV文件路径: ").strip()
    ref_file_path = input("请输入GT标签库路径 (如 /home/.../Development_Set/Validation_Set): ").strip()
    
    # 执行诊断
    pred_ok = check_predict_csv(pred_csv_path)
    
    inv_gt = check_gt_structure(ref_file_path)
    
    if pred_ok and inv_gt:
        match_ok = match_predictions_to_gt(pred_csv_path, inv_gt)
        check_specific_file(pred_csv_path, inv_gt)
    
    # 最终诊断
    print_header("最终诊断总结")
    
    issues = []
    if not pred_ok:
        issues.append("预测CSV格式错误")
    if not inv_gt:
        issues.append("GT标签库结构错误或无法读取")
    
    if issues:
        print("🚨 【发现问题】:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    else:
        print("✓ 基础格式检查通过")
        print("  如果仍然0分，可能原因:")
        print("    1. 时间轴发生整体偏移（Shift）")
        print("    2. IoU阈值设置过高（MIN_IOU_TH=0.3）")
        print("    3. 峰值筛选参数需要调整")
    
    print("\n" + "█"*80 + "\n")

if __name__ == "__main__":
    main()
