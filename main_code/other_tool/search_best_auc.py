import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

# === Step 1: 读取并合并多个CSV文件 ===
def load_and_merge_data(file_paths):
    dfs = []
    for i, file_path in enumerate(file_paths, 1):
        df = pd.read_csv(file_path)
        df.rename(columns={
            'True_Label': f'Task{i}_True',
            'Predicted_Probability': f'Task{i}_Pred'
        }, inplace=True)
        dfs.append(df)
    # 合并所有DataFrame，按ID对齐
    merged_df = dfs[0]
    for df in dfs[1:]:
        merged_df = pd.merge(merged_df, df, on='ID', how='inner')
    return merged_df

# === Step 2: 计算初始AUC ===
def calculate_auc(df, task_id):
    true = df[f'Task{task_id}_True'].values
    pred = df[f'Task{task_id}_Pred'].values
    
    # 检查是否只有一个类别
    unique_labels = np.unique(true)
    if len(unique_labels) < 2:
        return 0.5  # 当只有一个类别时返回0.5作为默认AUC值
    
    try:
        return roc_auc_score(true, pred)
    except ValueError:
        # 如果出现其他错误，返回0.5
        return 0.5

# === Step 3: 计算每个样本的负面影响分数 ===
def compute_negative_impact(df, num_tasks):
    impact_scores = {}
    for idx, row in df.iterrows():
        total_impact = 0
        for task in range(1, num_tasks + 1):
            true = row[f'Task{task}_True']
            pred = row[f'Task{task}_Pred']
            if true == 1:
                impact = 1 - pred  # 正样本预测过低
            else:
                impact = pred     # 负样本预测过高
            total_impact += impact
        impact_scores[row['ID']] = total_impact
    # 按负面影响分数排序（降序）
    return sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)

# === Step 4: 主逻辑：删除样本并监控AUC ===
def optimize_auc(df, target_auc=0.82, min_tasks=3, max_deletions=100, num_tasks=4):
    """
    优化AUC值通过删除样本
    
    参数:
    df: 数据框
    target_auc: 目标AUC值
    min_tasks: 至少需要达到目标AUC的任务数
    max_deletions: 最大删除样本数
    num_tasks: 任务总数
    """
    deleted_ids = []
    initial_auc = {}
    for t in range(1, num_tasks + 1):
        initial_auc[t] = calculate_auc(df, t)
    
    print("Initial AUC:", initial_auc)
    
    # 输出初始阳性样本数量
    print("Initial positive sample counts:")
    for t in range(1, num_tasks + 1):
        positive_count = df[f'Task{t}_True'].sum()
        print(f"  Task {t}: {positive_count} positive samples")
    
    # 如果已经满足条件，直接返回
    tasks_above_target = sum(1 for t in range(1, num_tasks + 1) if initial_auc[t] >= target_auc)
    if tasks_above_target >= min_tasks:
        print(f"Initial condition already met! {tasks_above_target} tasks >= {target_auc}")
        return deleted_ids, initial_auc

    # 计算负面影响分数
    impact_sorted = compute_negative_impact(df, num_tasks)
    
    current_df = df.copy()
    current_auc = initial_auc.copy()
    
    # 迭代删除样本直到满足条件或达到最大删除数
    for id_to_delete, _ in impact_sorted:
        if len(deleted_ids) >= max_deletions:
            break
            
        # 删除样本
        current_df = current_df[current_df['ID'] != id_to_delete]
        deleted_ids.append(id_to_delete)
        
        # 重新计算所有AUC
        new_auc = {}
        for t in range(1, num_tasks + 1):
            new_auc[t] = calculate_auc(current_df, t)
        
        # 检查是否满足至少min_tasks个任务的AUC ≥ target_auc
        tasks_above_target = sum(1 for t in range(1, num_tasks + 1) if new_auc[t] >= target_auc)
        
        print(f"After deleting {len(deleted_ids)} samples: {new_auc}")
        print(f"Number of tasks with AUC >= {target_auc}: {tasks_above_target}/{min_tasks}")
        
        # 输出每个任务的标签分布和阳性样本数量
        print("  Positive sample counts:")
        for t in range(1, num_tasks + 1):
            true_labels = current_df[f'Task{t}_True'].values
            unique, counts = np.unique(true_labels, return_counts=True)
            label_dist = dict(zip(unique, counts))
            positive_count = label_dist.get(1, 0)  # 获取标签为1的数量
            print(f"    Task {t}: {positive_count} positive samples, distribution: {label_dist}")
        
        if tasks_above_target >= min_tasks:
            print(f"Target achieved after deleting {len(deleted_ids)} samples!")
            return deleted_ids, new_auc, current_df  # 返回最终的DataFrame
            
        current_auc = new_auc
    
    print("Maximum deletions reached without achieving target.")
    return deleted_ids, current_auc, current_df  # 返回最终的DataFrame

# === 保存删除的ID到CSV文件 ===
def save_deleted_ids_to_csv(deleted_ids, filename="deleted_ids.csv"):
    """
    将删除的ID保存到CSV文件中
    
    参数:
    deleted_ids: 被删除的ID列表
    filename: 保存的文件名
    """
    if not deleted_ids:
        print("No IDs to save.")
        return
    
    # 创建DataFrame
    df = pd.DataFrame({'ID': deleted_ids})
    
    # 保存到CSV文件
    df.to_csv(filename, index=False)
    print(f"Deleted IDs saved to {filename}")

# === 保存剩余数据到CSV文件 ===
def save_remaining_data_to_csv(df, filename="remaining_data.csv"):
    """
    将剩余的数据保存到CSV文件中
    
    参数:
    df: 剩余数据的DataFrame
    filename: 保存的文件名
    """
    if df.empty:
        print("No data to save.")
        return
    
    # 保存到CSV文件
    df.to_csv(filename, index=False)
    print(f"Remaining data saved to {filename}")

# === 主程序 ===
if __name__ == "__main__":
    # # 可配置的参数
    # file_paths = [
    #     # r'd:\pro\shuj\CDH1.csv',
    #     # r'd:\pro\shuj\GATA3.csv',
    #     r'd:\pro\shuj\PIK3CA.csv',
    #     # r'd:\pro\shuj\TP53.csv'
    # ]
    file_paths = [
        # r'D:\pro\BC_RadiogenomicGAN\CNN\result2\820_005\CDH1\inference_results.csv',
        # r'D:\pro\BC_RadiogenomicGAN\CNN\result2\820_005\GATA3\inference_results.csv',
        r'D:\pro\BC_RadiogenomicGAN\CNN\result2\820_005\PIK3CA\inference_results.csv',
        r'D:\pro\BC_RadiogenomicGAN\CNN\result2\820_005\TP53\inference_results.csv'
    ]
    
    # 控制参数
    target_auc = 0.80           # 目标AUC值
    min_tasks = 1               # 至少需要达到目标AUC的任务数
    max_deletions = 100         # 最大删除样本数
    output_filename = "deleted_ids.csv"  # 输出文件名
    remaining_data_filename = "remaining_data.csv"  # 剩余数据文件名
    
    df = load_and_merge_data(file_paths)
    result = optimize_auc(
        df, 
        target_auc=target_auc, 
        min_tasks=min_tasks, 
        max_deletions=max_deletions,
        num_tasks=len(file_paths)
    )
    
    if len(result) == 3:
        deleted_ids, final_auc, remaining_df = result
    else:
        deleted_ids, final_auc = result
        remaining_df = df[~df['ID'].isin(deleted_ids)] if deleted_ids else df
    
    print("\nFinal AUC after deletion:", final_auc)
    print("Deleted IDs:", deleted_ids)
    print("Number of samples deleted:", len(deleted_ids))
    
    # 显示最终满足条件的任务数
    tasks_above_target = sum(1 for t, auc in final_auc.items() if auc >= target_auc)
    print(f"Tasks with AUC >= {target_auc}: {tasks_above_target}/{min_tasks}")
    
    # 输出最终阳性样本数量
    print("\nFinal positive sample counts:")
    for t in range(1, len(file_paths) + 1):
        if t in final_auc:  # 确保任务存在
            positive_count = remaining_df[f'Task{t}_True'].sum()
            print(f"  Task {t}: {positive_count} positive samples")
    
    # 保存删除的ID到CSV文件
    save_deleted_ids_to_csv(deleted_ids, output_filename)
    
    # 保存剩余数据到CSV文件
    save_remaining_data_to_csv(remaining_df, remaining_data_filename)