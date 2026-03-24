#!/usr/bin/env python3
"""
【紧急排查脚本】预测CSV与官方标签库格式对齐检查
检查三层防火墙：文件名匹配 → 时间单位 → 时间轴偏移
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import sys

def normalize_filename(fname):
    """规范化文件名：去除路径、处理.wav后缀、统一分隔符"""
    fname = str(fname).strip()
    # 处理路径分隔符
    fname = fname.replace('\\', '/')
    # 提取最后的文件名
    if '/' in fname:
        fname = fname.split('/')[-1]
    # 统一去除.wav/.npy等后缀，保留纯名字
    if fname.endswith('.wav'):
        fname = fname[:-4]
    elif fname.endswith('.npy'):
        fname = fname[:-4]
    return fname.strip()

def check_filename_alignment(pred_df, gt_df, target_file="file_423_487"):
    """
    【检查 A】文件名完全匹配度
    """
    print("\n" + "="*80)
    print("【检查 A】文件名完全匹配度")
    print("="*80)
    
    # 提取并规范化文件名列表
    pred_files_raw = set(pred_df['Audiofilename'].unique())
    gt_files_raw = set(gt_df['Audiofilename'].unique())
    
    pred_files = set(normalize_filename(f) for f in pred_files_raw)
    gt_files = set(normalize_filename(f) for f in gt_files_raw)
    
    # 计算匹配情况
    matched = pred_files & gt_files
    only_in_pred = pred_files - gt_files
    only_in_gt = gt_files - pred_files
    
    print(f"\n预测CV中的文件数: {len(pred_files_raw)} （规范化后: {len(pred_files)}）")
    print(f"验证集标签中的文件数: {len(gt_files_raw)} （规范化后: {len(gt_files)}）")
    print(f"✓ 完全匹配的文件数: {len(matched)}")
    print(f"✗ 仅在预测CSV中: {len(only_in_pred)} 个")
    print(f"✗ 仅在验证集标签中: {len(only_in_gt)} 个")
    
    if only_in_pred:
        print(f"\n  仅在预测CSV中的文件（前5个）: {list(only_in_pred)[:5]}")
    
    if only_in_gt:
        print(f"\n  仅在验证集标签中的文件（前5个）: {list(only_in_gt)[:5]}")
    
    # 检查原始格式是否存在格式差异
    print("\n【原始格式对比】:")
    print(f"  预测CSV样本: {list(pred_files_raw)[:3]}")
    print(f"  验证集标签样本: {list(gt_files_raw)[:3]}")
    
    match_rate = len(matched) / max(len(pred_files), len(gt_files)) * 100
    print(f"\n➤ 文件名匹配度: {match_rate:.1f}%")
    
    if match_rate < 50:
        print("  ⚠️  警告：文件名匹配度过低！可能存在严重的格式差异！")
    
    return matched, pred_files, gt_files

def check_time_magnitude(pred_df, gt_df):
    """
    【检查 B】时间单位与量级诊断
    """
    print("\n" + "="*80)
    print("【检查 B】时间单位与量级诊断")
    print("="*80)
    
    # 提取预测CSV的时间列
    pred_start = pd.to_numeric(pred_df['Starttime'], errors='coerce').dropna()
    pred_end = pd.to_numeric(pred_df['Endtime'], errors='coerce').dropna()
    
    # 提取标签CSV的时间列
    gt_start = pd.to_numeric(gt_df['Starttime'], errors='coerce').dropna()
    gt_end = pd.to_numeric(gt_df['Endtime'], errors='coerce').dropna()
    
    print("\n【预测CSV时间统计】:")
    print(f"  Starttime - 最小值: {pred_start.min():.6f}s, 最大值: {pred_start.max():.6f}s")
    print(f"  Endtime   - 最小值: {pred_end.min():.6f}s, 最大值: {pred_end.max():.6f}s")
    print(f"  样本数: {len(pred_start)}")
    
    print("\n【验证集标签时间统计】:")
    print(f"  Starttime - 最小值: {gt_start.min():.6f}s, 最大值: {gt_start.max():.6f}s")
    print(f"  Endtime   - 最小值: {gt_end.min():.6f}s, 最大值: {gt_end.max():.6f}s")
    print(f"  样本数: {len(gt_start)}")
    
    # 诊断逻辑
    diagnostics = []
    
    pred_max = max(pred_start.max(), pred_end.max())
    gt_max = max(gt_start.max(), gt_end.max())
    
    if pred_max > 2000:
        diagnostics.append("⚠️  预测CSV最大时间 > 2000s！可能误把'帧索引'当成了'秒'！")
    if gt_max > 2000:
        diagnostics.append("⚠️  验证集标签最大时间 > 2000s！可能误把'帧索引'当成了'秒'！")
    
    # 检查时间间隔是否固定（指示步长换算崩了）
    pred_durations = pred_end - pred_start
    gt_durations = gt_end - gt_start
    
    pred_duration_std = pred_durations.std()
    gt_duration_std = gt_durations.std()
    
    print("\n【时间间隔分析】:")
    print(f"  预测CSV间隔 - 均值: {pred_durations.mean():.6f}s, 标准差: {pred_duration_std:.6f}s")
    print(f"  验证集标签间隔 - 均值: {gt_durations.mean():.6f}s, 标准差: {gt_duration_std:.6f}s")
    
    if pred_duration_std < 1e-5 and pred_durations.mean() > 0:
        diagnostics.append("⚠️  预测CSV间隔极其固定！可能时间秩序混乱或步长换算出错！")
    
    # 检查量级一致性
    if abs(pred_max - gt_max) > max(gt_max * 0.1, 1.0):
        diagnostics.append(f"⚠️  时间量级差异过大！预测max={pred_max:.2f}s, GT_max={gt_max:.2f}s")
    
    if diagnostics:
        print("\n【⚠️ 诊断警告】:")
        for diag in diagnostics:
            print(f"  {diag}")
    else:
        print("\n【✓ 时间量级正常】")
    
    return pred_max, gt_max, pred_durations.mean(), gt_durations.mean()

def compute_iou(interval1, interval2):
    """计算两个时间区间的IoU"""
    start1, end1 = interval1
    start2, end2 = interval2
    
    intersection_start = max(start1, start2)
    intersection_end = min(end1, end2)
    
    if intersection_end <= intersection_start:
        return 0.0  # 无重叠
    
    intersection = intersection_end - intersection_start
    union = max(end1, end2) - min(start1, start2)
    
    return intersection / union if union > 0 else 0.0

def check_overlap_analysis(pred_df, gt_df, target_file="file_423_487"):
    """
    【检查 C】空间交集（时间轴重叠）初探
    """
    print("\n" + "="*80)
    print("【检查 C】空间交集（时间轴重叠）初探")
    print("="*80)
    
    # 从两个CSV中提取目标文件的所有行
    pred_target = []
    gt_target = []
    
    for idx, row in pred_df.iterrows():
        if normalize_filename(row['Audiofilename']) == target_file:
            try:
                start = float(row['Starttime'])
                end = float(row['Endtime'])
                pred_target.append((start, end))
            except (ValueError, TypeError):
                pass
    
    for idx, row in gt_df.iterrows():
        if normalize_filename(row['Audiofilename']) == target_file:
            try:
                start = float(row['Starttime'])
                end = float(row['Endtime'])
                gt_target.append((start, end))
            except (ValueError, TypeError):
                pass
    
    print(f"\n目标文件: {target_file}")
    print(f"  预测CSV中的区间数: {len(pred_target)}")
    print(f"  验证集标签中的区间数: {len(gt_target)}")
    
    if len(pred_target) == 0:
        print(f"\n⚠️  预测CSV中找不到'{target_file}'的数据！")
        print(f"    尝试在预测CSV中查找包含'{target_file}'的记录...")
        # 尝试模糊查找
        for idx, row in pred_df.iterrows():
            fname = normalize_filename(row['Audiofilename'])
            if target_file.lower() in fname.lower() or fname.lower() in target_file.lower():
                print(f"    找到相似记录: {row['Audiofilename']}")
                break
        return
    
    if len(gt_target) == 0:
        print(f"\n⚠️  验证集标签中找不到'{target_file}'的数据！")
        return
    
    # 计算重叠
    print(f"\n【预测区间（排序后）】:")
    pred_target_sorted = sorted(pred_target)
    for i, (start, end) in enumerate(pred_target_sorted[:5], 1):
        print(f"  {i}. [{start:.3f}s, {end:.3f}s] 长度={end-start:.3f}s")
    if len(pred_target) > 5:
        print(f"  ... 还有 {len(pred_target)-5} 个")
    
    print(f"\n【GT区间（排序后）】:")
    gt_target_sorted = sorted(gt_target)
    for i, (start, end) in enumerate(gt_target_sorted[:5], 1):
        print(f"  {i}. [{start:.3f}s, {end:.3f}s] 长度={end-start:.3f}s")
    if len(gt_target) > 5:
        print(f"  ... 还有 {len(gt_target)-5} 个")
    
    # 计算IoU矩阵
    iou_count = 0
    max_iou = 0.0
    iou_pairs = []
    
    for pred_interval in pred_target:
        for gt_interval in gt_target:
            iou = compute_iou(pred_interval, gt_interval)
            if iou > 0:
                iou_count += 1
                iou_pairs.append((pred_interval, gt_interval, iou))
            max_iou = max(max_iou, iou)
    
    print(f"\n【重叠分析】:")
    print(f"  IoU > 0 的预测-GT配对数: {iou_count}")
    print(f"  最大IoU值: {max_iou:.4f}")
    
    if iou_count == 0:
        print(f"\n  ⚠️  【严重警告】NO OVERLAP DETECTED！")
        print(f"  预测时间范围: [{min(p[0] for p in pred_target):.3f}s, {max(p[1] for p in pred_target):.3f}s]")
        print(f"  GT时间范围: [{min(g[0] for g in gt_target):.3f}s, {max(g[1] for g in gt_target):.3f}s]")
        
        pred_min, pred_max = min(p[0] for p in pred_target), max(p[1] for p in pred_target)
        gt_min, gt_max = min(g[0] for g in gt_target), max(g[1] for g in gt_target)
        time_shift = pred_min - gt_min
        print(f"  时间轴全局偏移（Shift）: {time_shift:.3f}s")
        
        if abs(time_shift) > 0.05:
            print(f"  💡 诊断：很可能是时间轴发生了整体偏移！应检查时间秩序换算逻辑")
    else:
        print(f"  ✓ 存在重叠，最大IoU为 {max_iou:.4f}")
        print(f"\n  【前5个高重叠配对】:")
        iou_pairs_sorted = sorted(iou_pairs, key=lambda x: x[2], reverse=True)
        for i, (pred, gt, iou) in enumerate(iou_pairs_sorted[:5], 1):
            print(f"    {i}. Pred:[{pred[0]:.3f}, {pred[1]:.3f}] ↔ GT:[{gt[0]:.3f}, {gt[1]:.3f}] IoU={iou:.4f}")

def main():
    """主函数：执行三层防火墙检查"""
    
    # ========== 配置输入 ==========
    pred_csv_path = input("请输入预测CSV文件路径 (如 outputs/Eval_raw.csv): ").strip()
    gt_csv_path = input("请输入验证集标签文件路径 (如 data/Validation_Set.csv): ").strip()
    
    # 检查文件是否存在
    if not Path(pred_csv_path).exists():
        print(f"❌ 预测CSV文件不存在: {pred_csv_path}")
        sys.exit(1)
    
    if not Path(gt_csv_path).exists():
        print(f"❌ 验证集标签文件不存在: {gt_csv_path}")
        sys.exit(1)
    
    # ========== 读取CSV ==========
    print(f"\n正在读取预测CSV: {pred_csv_path}")
    try:
        pred_df = pd.read_csv(pred_csv_path)
        print(f"  ✓ 成功读取，共 {len(pred_df)} 行")
    except Exception as e:
        print(f"  ❌ 读取失败: {e}")
        sys.exit(1)
    
    print(f"\n正在读取验证集标签: {gt_csv_path}")
    try:
        gt_df = pd.read_csv(gt_csv_path)
        print(f"  ✓ 成功读取，共 {len(gt_df)} 行")
    except Exception as e:
        print(f"  ❌ 读取失败: {e}")
        sys.exit(1)
    
    # 验证列名
    pred_cols = set(pred_df.columns)
    gt_cols = set(gt_df.columns)
    
    print(f"\n预测CSV列: {pred_cols}")
    print(f"验证集标签列: {gt_cols}")
    
    if 'Audiofilename' not in pred_cols or 'Starttime' not in pred_cols or 'Endtime' not in pred_cols:
        print("\n❌ 预测CSV缺少必要列（Audiofilename, Starttime, Endtime）")
        sys.exit(1)
    
    if 'Audiofilename' not in gt_cols or 'Starttime' not in gt_cols or 'Endtime' not in gt_cols:
        print("\n❌ 验证集标签缺少必要列（Audiofilename, Starttime, Endtime）")
        sys.exit(1)
    
    # ========== 执行三层防火墙检查 ==========
    matched, pred_files, gt_files = check_filename_alignment(pred_df, gt_df)
    pred_time_max, gt_time_max, pred_dur_mean, gt_dur_mean = check_time_magnitude(pred_df, gt_df)
    check_overlap_analysis(pred_df, gt_df, target_file="file_423_487")
    
    # ========== 最终总结 ==========
    print("\n" + "="*80)
    print("【最终诊断总结】")
    print("="*80)
    
    issues = []
    
    file_match_rate = len(matched) / max(len(pred_files), len(gt_files)) * 100
    if file_match_rate < 50:
        issues.append(f"❌ 文件名匹配度仅 {file_match_rate:.1f}% - 严重的格式差异")
    else:
        print(f"✓ 文件名匹配度: {file_match_rate:.1f}%")
    
    if abs(pred_time_max - gt_time_max) > max(gt_time_max * 0.1, 1.0):
        issues.append(f"❌ 时间量级差异过大 (预测max={pred_time_max:.2f}s vs GT_max={gt_time_max:.2f}s)")
    else:
        print(f"✓ 时间量级一致")
    
    if issues:
        print("\n【⚠️  发现的问题】:")
        for issue in issues:
            print(f"  {issue}")
        print("\n  👉 建议: 检查时间秩序换算、帧-秒转换、文件名格式化逻辑")
    else:
        print("\n✓ 未发现格式严重问题 - 如果仍然0分，可能是阈值/IoU计算逻辑问题")
    
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()
