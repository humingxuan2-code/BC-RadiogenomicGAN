import pandas as pd

# 读取两个CSV文件
# mutation_status = pd.read_csv(r'D:\pro\BC_RadiogenomicGAN\CNN\new_mutation\other\MutationStatus_all.csv')
# train_alt5 = pd.read_csv(r'D:\pro\other_file\output.csv')

mutation_status = pd.read_csv(r'D:\pro\BC_RadiogenomicGAN\CNN\new_mutation\MutationStatus_all.csv')
train_alt5 = pd.read_csv(r'D:\pro\all_future_8_20_2.csv')
# 查看列名
print("MutationStatus_all columns:", mutation_status.columns.tolist())
print("train_alt5 columns:", train_alt5.columns.tolist())

# 创建一个字典来存储ID到CDH1和GATA3的映射
mutation_dict = {}
for _, row in mutation_status.iterrows():
    mutation_dict[row['ID']] = {'TP53': row['TP53'],'PIK3CA': row['PIK3CA'],'TTN': row['TTN'],'CDH1': row['CDH1'], 'GATA3': row['GATA3']}

# 添加新的列到train_alt5
train_alt5['CDH1'] = -1
train_alt5['GATA3'] = -1

# 用于存储无法匹配的ID
unmatched_ids = []

# 遍历train_alt5的每一行，根据ID添加CDH1和GATA3的值
for index, row in train_alt5.iterrows():
    id_value = row['ID']
    if id_value in mutation_dict:
        train_alt5.at[index, 'TP53'] = mutation_dict[id_value]['TP53']
        train_alt5.at[index, 'PIK3CA'] = mutation_dict[id_value]['PIK3CA']
        train_alt5.at[index, 'TTN'] = mutation_dict[id_value]['TTN']
        train_alt5.at[index, 'CDH1'] = mutation_dict[id_value]['CDH1']
        train_alt5.at[index, 'GATA3'] = mutation_dict[id_value]['GATA3']
    else:
        unmatched_ids.append(id_value)

# 打印无法匹配的ID
if unmatched_ids:
    print("无法匹配的ID:")
    for id_value in unmatched_ids:
        print(id_value)
else:
    print("所有ID都成功匹配")

# 保存更新后的数据到新文件
train_alt5.to_csv(r'D:\pro\all_target_future_9_22.csv', index=False)
print("更新完成，结果已保存到 train_alt5_with_new_mutation.csv")