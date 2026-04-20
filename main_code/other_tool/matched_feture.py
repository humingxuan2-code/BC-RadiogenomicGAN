import pandas as pd

# 读取两个CSV文件
# new_npy_df = pd.read_csv(r'D:\pro\new_npy.csv')
# all_future_df = pd.read_csv('all_future_8_20_2.csv')

new_npy_df = pd.read_csv(r'D:\pro\new_npy.csv')
all_future_df = pd.read_csv(r'D:\pro\all_target_future_9_22.csv')

# 获取特征列名（除了第一列）
feature_columns = list(all_future_df.columns[1:])

# 创建一个新的DataFrame来存储结果
result_data = []

# 创建一个列表来跟踪已匹配的行索引
matched_indices = []

# 遍历new_npy_df中的每一行
for idx, row in new_npy_df.iterrows():
    npy_id = row['ID']
    
    # 在all_future_df中查找匹配的行
    # 匹配规则：all_future_8_20中首列的值在new_npy的ID中能找到
    matched_row = None
    matched_index = None
    
    for index, future_row in all_future_df.iterrows():
        # # 跳过已经匹配过的行
        # if index in matched_indices:
        #     continue
            
        future_id = future_row.iloc[0]  # 获取第一列的值
        # 检查future_id是否在npy_id中
        if future_id in npy_id:
            matched_row = future_row
            matched_index = index
            break
    
    # 如果找到匹配的行，则将特征数据添加到结果中
    if matched_row is not None:
        new_row = {'ID': npy_id}
        for col in feature_columns:
            new_row[col] = matched_row[col]
        result_data.append(new_row)
        # 记录已匹配的行索引
        matched_indices.append(matched_index)
    else:
        # 如果没有找到匹配的行，则只添加ID，特征列用0填充
        new_row = {'ID': npy_id}
        for col in feature_columns:
            new_row[col] = 0
        result_data.append(new_row)

# 创建结果DataFrame
result_df = pd.DataFrame(result_data)

# 从all_future_df中移除已匹配的行
remaining_future_df = all_future_df.drop(matched_indices)

# 保存结果到新的CSV文件
result_df.to_csv('new_npy_with_target_features.csv', index=False)
remaining_future_df.to_csv('all_target_future_9_22_remaining.csv', index=False)

print("处理完成！")
print(f"总共处理了 {len(new_npy_df)} 行数据")
print(f"匹配了 {len(matched_indices)} 行数据")
print(f"未匹配的数据行数: {len(remaining_future_df)}")
print(f"特征列: {', '.join(feature_columns)}")
print("结果已保存到:")
print(" - 'new_npy_with_features.csv' (包含特征的新文件)")
print(" - 'all_future_8_20_remaining.csv' (移除匹配数据后的all_future_8_20)")