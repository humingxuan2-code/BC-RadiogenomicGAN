import os
import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import warnings
import matplotlib.pyplot as plt

def load_dcm_series_to_3d_npy(dcm_dir, output_npy_path, apply_modality_lut=True, apply_voi=True, normalize_type='minmax'):
    """
    从指定目录加载所有DCM文件，按空间位置排序，并保存为3D npy文件。
    
    参数:
        dcm_dir (str): 包含DCM文件的目录路径
        output_npy_path (str): 输出的.npy文件路径
        apply_modality_lut (bool): 是否应用模态LUT（默认True）
        apply_voi (bool): 是否应用VOI LUT（默认True，用于增强对比度）
    """
    
    # 获取所有DCM文件
    dcm_files = [f for f in os.listdir(dcm_dir) if f.lower().endswith('.dcm')]
    if not dcm_files:
        raise ValueError(f"目录 {dcm_dir} 中没有找到DCM文件")
    
    print(f"找到 {len(dcm_files)} 个DCM文件")
    
    dcm_datasets = []
    slice_positions = []
    
    for filename in dcm_files:
        filepath = os.path.join(dcm_dir, filename)
        try:
            ds = pydicom.dcmread(filepath, force=True)
            
            # 尝试获取切片位置
            slice_pos = None
            
            # 方法1: 使用 Image Position (Patient) 的z坐标
            if hasattr(ds, 'ImagePositionPatient') and ds.ImagePositionPatient is not None:
                slice_pos = float(ds.ImagePositionPatient[2])  # z轴位置
            # 方法2: 使用 Slice Location
            elif hasattr(ds, 'SliceLocation') and ds.SliceLocation is not None:
                slice_pos = float(ds.SliceLocation)
            else:
                # 如果都没有，按文件名排序（不推荐，但作为后备）
                slice_pos = 0.0
                warnings.warn(f"文件 {filename} 没有SliceLocation或ImagePositionPatient，位置设为0")
            
            dcm_datasets.append((ds, slice_pos, filename))
            slice_positions.append(slice_pos)
            
        except Exception as e:
            print(f"读取文件 {filename} 时出错: {e}")
            continue
    
    if not dcm_datasets:
        raise ValueError("没有成功读取任何有效的DCM文件")
    
    # 按切片位置排序（从小到大，通常是从脚到头或反之）
    dcm_datasets.sort(key=lambda x: x[1])
    
    print(f"成功读取并排序 {len(dcm_datasets)} 个切片")
    
    # 获取第一个数据集的尺寸，用于初始化3D数组
    first_ds = dcm_datasets[0][0]
    rows = first_ds.Rows
    cols = first_ds.Columns
    num_slices = len(dcm_datasets)
    
    # 创建3D数组 (slices, rows, cols)
    volume = np.zeros((num_slices, rows, cols), dtype=np.float32)
    
    # 填充3D数组
    for i, (ds, slice_pos, filename) in enumerate(dcm_datasets):
        try:
            # 获取像素数据
            pixel_array = ds.pixel_array.astype(np.float32)
            
            # 应用模态LUT（将存储值转换为真实值，如HU值）
            if apply_modality_lut and hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                pixel_array = pixel_array * ds.RescaleSlope + ds.RescaleIntercept
            
            # 应用VOI LUT（窗宽窗位调整，增强对比度）
            if apply_voi:
                pixel_array = apply_voi_lut(pixel_array, ds)
            
            # 归一化
            if normalize_type == 'minmax':
                pixel_array = normalize_minmax(pixel_array)
            elif normalize_type == 'percentile':
                pixel_array = normalize_percentile(pixel_array)
            
            volume[i, :, :] = pixel_array
            
        except Exception as e:
            print(f"处理切片 {filename} 时出错: {e}")
            # 出错时填充0
            volume[i, :, :] = 0
    
    # 保存为npy文件
    np.save(output_npy_path, volume)
    
    print(f"3D体积数据已保存到: {output_npy_path}")
    print(f"数据形状: {volume.shape}")
    print(f"数据类型: {volume.dtype}")
    print(f"值范围: [{volume.min():.2f}, {volume.max():.2f}]")
    
    return volume

def normalize_minmax(volume):
    """归一化到 [0, 1]"""
    v_min = volume.min()
    v_max = volume.max()
    return (volume - v_min) / (v_max - v_min)

def normalize_percentile(volume, pmin=1, pmax=99):
    """按百分位数裁剪后归一化"""
    vmin = np.percentile(volume, pmin)
    vmax = np.percentile(volume, pmax)
    volume_clipped = np.clip(volume, vmin, vmax)
    return (volume_clipped - vmin) / (vmax - vmin)

def visualize_npy(npy_path, slice_indices=None, axis=0, save_path=None):
    """
    可视化.npy文件中的3D数据
    
    参数:
        npy_path (str): .npy文件路径
        slice_indices (list): 要显示的切片索引列表，默认为None（自动选择一些切片）
        axis (int): 沿哪个轴显示切片，默认为0（通常是轴向）
        save_path (str): 保存图像的路径，默认为None（不保存）
    """
    # 检查文件是否存在
    if not os.path.exists(npy_path):
        raise FileNotFoundError(f"文件 {npy_path} 不存在")
    
    # 加载npy文件
    data = np.load(npy_path)
    
    print(f"数据形状: {data.shape}")
    print(f"数据类型: {data.dtype}")
    print(f"值范围: [{data.min():.2f}, {data.max():.2f}]")
    
    # 如果未指定切片索引，则自动选择一些有代表性的切片
    if slice_indices is None:
        total_slices = data.shape[axis]
        # 选择几个有代表性的切片进行显示
        slice_indices = [total_slices//4, total_slices//2, 3*total_slices//4]
        # 确保索引在有效范围内
        slice_indices = [max(0, min(idx, total_slices-1)) for idx in slice_indices]
    
    # 创建图形
    fig, axes = plt.subplots(1, len(slice_indices), figsize=(5*len(slice_indices), 5))
    
    # 如果只有一个子图，axes不是数组
    if len(slice_indices) == 1:
        axes = [axes]
    
    # 显示每个切片
    for i, slice_idx in enumerate(slice_indices):
        # 根据指定的轴获取切片
        if axis == 0:
            slice_data = data[slice_idx, :, :]
        elif axis == 1:
            slice_data = data[:, slice_idx, :]
        elif axis == 2:
            slice_data = data[:, :, slice_idx]
        else:
            raise ValueError("axis参数必须是0, 1, 或2")
        
        # 显示图像
        axes[i].imshow(slice_data, cmap='gray')
        axes[i].set_title(f'切片 {slice_idx} (轴 {axis})')
        axes[i].axis('off')
    
    plt.tight_layout()
    
    # 保存图像（如果指定了路径）
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    plt.show()
    
    return fig

def get_npy_info(npy_path):
    """
    获取指定npy文件的形状、数据类型和值范围信息
    
    参数:
        npy_path (str): .npy文件路径
        
    返回:
        dict: 包含形状、数据类型和值范围的字典
    """
    # 检查文件是否存在
    if not os.path.exists(npy_path):
        raise FileNotFoundError(f"文件 {npy_path} 不存在")
    
    # 加载npy文件
    data = np.load(npy_path)
    
    # 获取信息
    info = {
        'shape': data.shape,
        'dtype': data.dtype,
        'min_value': float(data.min()),
        'max_value': float(data.max())
    }
    
    return info

# 使用示例
if __name__ == "__main__":
    # 设置参数
    dir_path = r"C:\Users\3090-5\Desktop\新建文件夹 (3)"
    normalize_type = 'percentile' # 选择归一化方式 minmax or percentile
    save_path = r"C:\Users\3090-5\Desktop\新建文件夹 (4)"
    save_path = os.path.join(save_path, normalize_type)
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    i = 0

    dirs = os.listdir(dir_path)
    for dir in dirs:
        dic_dir = os.path.join(dir_path, dir)
        for dcm_dir in os.listdir(dic_dir):
            i += 1
            DCM_DIRECTORY = os.path.join(dic_dir,dcm_dir)
            OUTPUT_NPY_PATH = os.path.join(save_path, dir +"_"+ dcm_dir+".npy")
            load_dcm_series_to_3d_npy(
                dcm_dir=DCM_DIRECTORY,
                output_npy_path=OUTPUT_NPY_PATH,
                apply_modality_lut=False,
                apply_voi=False,  # 对于MRI，VOI可能不是必须的，但有时有助于增强对比度
                normalize_type=normalize_type
            )

    print(f"转换完成！共转换了 {i} 个文件")
    



    #以下是备注
    # DCM_DIRECTORY = r"D:\pro\108.000000-Bind154777233..293-84616"  # 修改为你的DCM文件目录
    # OUTPUT_NPY_PATH = r"D:\pro\minmax.npy"  # 输出文件名




    
    # try:
    #     volume = load_dcm_series_to_3d_npy(
    #         dcm_dir=DCM_DIRECTORY,
    #         output_npy_path=OUTPUT_NPY_PATH,
    #         apply_modality_lut=False,
    #         apply_voi=False,  # 对于MRI，VOI可能不是必须的，但有时有助于增强对比度
    #         normalize_type=normalize_type
    #     )
        
    #     print("转换完成！")
        
    # except Exception as e:
    #     print(f"错误: {e}")

    # print(get_npy_info(r"D:\pro\BC_RadiogenomicGAN\rmi_data\percentile\TCGA-AO-A0JI_101.000000-Bind1802951..56-21787.npy"))

    # Visualize default slices
    # visualize_npy("D:\pro\minmax.npy")

    # # Visualize specific slices along the axial axis
    # visualize_npy("D:\pro\minmax.npy", slice_indices=[1,10, 20, 30,40,50], axis=0)

    # # Visualize and save the image
    # visualize_npy("path/to/your/file.npy", save_path="output_visualization.png")