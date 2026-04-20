import os

def replace_parentheses_in_filenames(directory):
    """将目录中所有文件名的全角括号替换为半角括号"""
    for filename in os.listdir(directory):
        if '（' in filename or '）' in filename:
            new_filename = filename.replace('（', '(').replace('）', ')')
            old_path = os.path.join(directory, filename)
            new_path = os.path.join(directory, new_filename)
            
            try:
                os.rename(old_path, new_path)
                print(f"已重命名: {filename} → {new_filename}")
            except Exception as e:
                print(f"重命名失败 {filename}: {e}")

# 使用示例 - 修改为你的实际目录路径
directory_path = r"D:\pro\BC_RadiogenomicGAN\rmi_data\percentile"
replace_parentheses_in_filenames(directory_path)