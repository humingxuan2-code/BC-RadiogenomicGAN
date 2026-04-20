import pandas as pd

# 读取CSV文件
df = pd.read_csv('new_npy.csv')

# 提取ID列中"_"之前的部分
df['ID_prefix'] = df['ID'].str.split('_').str[0]

# 去重
unique_ids = df['ID_prefix'].drop_duplicates()

# 创建新的DataFrame
result_df = pd.DataFrame({'ID': unique_ids})

# 保存到新的CSV文件
result_df.to_csv('new_npy_unique_ids.csv', index=False)

print("处理完成，唯一ID已保存到 unique_ids.csv 文件中")