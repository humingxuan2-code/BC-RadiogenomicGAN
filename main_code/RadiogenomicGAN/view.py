import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ... existing code ...

class NpyToImageConverter:
    """
    将.npy文件转换为可视化图像的类
    """
    
    def __init__(self, npy_dir, output_dir, rows=4, cols=8, figsize=(64, 32)):
        """
        初始化转换器
        
        Args:
            npy_dir (str): 包含.npy文件的目录路径
            output_dir (str): 保存图像的目录路径
            rows (int): 网格行数，默认为4
            cols (int): 网格列数，默认为8
            figsize (tuple): 图像大小，默认为(64, 32)
        """
        self.npy_dir = npy_dir
        self.output_dir = output_dir
        self.rows = rows
        self.cols = cols
        self.figsize = figsize
        self.slices_per_image = rows * cols
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
    
    def convert_single_file(self, npy_path, output_path):
        """
        转换单个.npy文件为图像
        
        Args:
            npy_path (str): .npy文件路径
            output_path (str): 输出图像路径
        """
        # 加载.npy文件
        data = np.load(npy_path)
        
        # 确保数据是3D的
        if data.ndim != 3:
            raise ValueError(f"Expected 3D data, got {data.ndim}D data")
        
        # 创建图像
        fig = plt.figure(figsize=self.figsize)
        gs = gridspec.GridSpec(self.rows, self.cols)
        
        # 确定要显示的切片数量
        num_slices = min(data.shape[0], self.slices_per_image)
        
        # 显示每个切片
        for j in range(num_slices):
            ax = plt.Subplot(fig, gs[j])
            ax.imshow(data[j], cmap='gray')
            ax.set_xticks([])
            ax.set_yticks([])
            fig.add_subplot(ax)
        
        # 保存图像
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
    
    def convert_all_files(self):
        """
        转换目录中所有.npy文件为图像
        """
        # 获取所有.npy文件
        npy_files = [f for f in os.listdir(self.npy_dir) if f.endswith('.npy')]
        
        if not npy_files:
            print(f"No .npy files found in {self.npy_dir}")
            return
        
        print(f"Found {len(npy_files)} .npy files to convert")
        
        # 转换每个文件
        for i, npy_file in enumerate(npy_files):
            npy_path = os.path.join(self.npy_dir, npy_file)
            output_path = os.path.join(
                self.output_dir, 
                f"{os.path.splitext(npy_file)[0]}.png"
            )
            
            try:
                self.convert_single_file(npy_path, output_path)
                print(f"Converted {npy_file} -> {os.path.basename(output_path)}")
            except Exception as e:
                print(f"Error converting {npy_file}: {str(e)}")
        
        print(f"Conversion complete. Images saved to {self.output_dir}")


# 创建转换器实例
converter = NpyToImageConverter(
    npy_dir=r"D:\pro\BC_RadiogenomicGAN\CNN\new_image_cgan\820_005",
    output_dir="./visualization_images_820_005",
    rows=4,
    cols=8
)

# 转换所有文件
converter.convert_all_files()