import os
from collections import OrderedDict

import torch
import matplotlib.pyplot as plt

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import pandas as pd
import numpy as np
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, ToTensor, Normalize
from torchsummary import summary
from helper import *
from tqdm import trange,tqdm
from ignite.engine import *
from ignite.contrib.metrics import *
import copy
import seaborn as sns; sns.set(style='whitegrid')
from sklearn.metrics import precision_recall_curve, auc
from decimal import *
import argparse
import scipy

from model.ImageDataset import ImageDataset,transform
from model.CNN import CNN3D
from Med3D.setting import parse_opts
from Med3D.model import resnet,generate_model
import random
import math



# Seed
seed = 123
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def subtype(subtype):
    """
    将subtype字符串按逗号分割成数组，并返回一个字典，key为分割的subtype，值为索引
    """
    if not subtype:
        return {}
    
    subtypes = subtype.split(',')
    return {subtype.strip(): index for index, subtype in enumerate(subtypes)}

parser = argparse.ArgumentParser(description='CNN Training and Inference')
# parser.add_argument('--train_data', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\mutation\train_real_and_generated_without_distortion2.csv',help='Path to the training data CSV file')
# parser.add_argument('--test_data', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\mutation\test_real_and_generated_without_distortion2.csv',help='Path to the testing data CSV file')
parser.add_argument('--train_data', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\mutation\train_subtype_real_and_generated_without_distortion.csv',help='Path to the training data CSV file')
parser.add_argument('--test_data', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\mutation\test_subtype_real_and_generated_without_distortion.csv',help='Path to the testing data CSV file')
parser.add_argument('--train_image', type=str,default=r'D:\pro\BC_RadiogenomicGAN\CNN\rmi_data_real_generate', help = 'Path to the directory of training MRIs')
parser.add_argument('--test_image', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\rmi_data_real_generate',help = 'Path to the directory of testing MRIs')
# parser.add_argument('--gene', type=str, default='PIK3CA',help='Name of the gene for analysis')
parser.add_argument('--gene', type=str, default='subtype',help='Name of the gene for analysis')
parser.add_argument('--epochs', type=int, default='300', help='Number of epochs for training')
parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')  #默认4e-5
parser.add_argument('--result_dir', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\result2\real_and generated', help='save result directory')
parser.add_argument('--weight_path', type=str, default='weights.pt', help='Path to save the trained model weights')
# parser.add_argument('--weight_checkpoint', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\result\weights\', help='Path to save the trained model weights')
parser.add_argument('--num_classes', type=int, default=4, help='Number of classes for classification (default: 1 for binary)')
# parser.add_argument('--subtype_mapping', type=subtype, default='Normal,Her2,Basal,LumA,LumB', help='num_classes>2时需要定义亚型对应关系')
parser.add_argument('--subtype_mapping', type=subtype, default='Her2,Basal,LumA,LumB', help='num_classes>2时需要定义亚型对应关系')

args = parser.parse_args()
args.result_dir = os.path.join(args.result_dir, args.gene)
args.CrossEntropyLoss_Weight = [1 / math.sqrt(6),1 / math.sqrt(65),1 / math.sqrt(179),1 / math.sqrt(101)] # 用于多分类任务中不平衡样本，loss权重调整。1 / math.sqrt(14),  5best


train_data = pd.read_csv(args.train_data)
test_data = pd.read_csv(args.test_data)
train_dataset = ImageDataset(train_data, transform=transform, img_dir=args.train_image, gene = args.gene, mapping=args.subtype_mapping if args.gene == 'subtype' else None)
test_dataset = ImageDataset(test_data, transform=transform, img_dir=args.test_image, gene = args.gene, mapping=args.subtype_mapping if args.gene == 'subtype' else None)
train_loader = DataLoader(train_dataset, batch_size=8,shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=True)


os.makedirs(args.result_dir, exist_ok=True)

cnn = CNN3D(num_classes=args.num_classes)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = cnn.to(device)
# if args.weight_checkpoint is not None:
#     cnn.load_state_dict(torch.load(args.weight_checkpoint))




# Med3D
# sets = parse_opts()
# sets.resume_path = r'D:\pro\BC_RadiogenomicGAN\resnet_10_23dataset.pth'
# checkpoint = torch.load(sets.resume_path, map_location='cpu')
# model = resnet.resnet10(
#                 sample_input_W=128,
#                 sample_input_H=128,
#                 sample_input_D=32,
#                 shortcut_type='B',
#                 no_cuda=False,
#                 num_seg_classes=1)

# # 处理键名匹配问题
# state_dict = checkpoint['state_dict']

# # 创建新的state_dict，移除module.前缀并排除classifier层
# new_state_dict = {}
# for k, v in state_dict.items():
#     # 移除module.前缀
#     if k.startswith('module.'):
#         new_key = k[7:]  # 去掉'module.'前缀
#     else:
#         new_key = k
    
#     # 排除分类器层（因为我们后面会替换它）
#     if not new_key.startswith('classifier'):
#         new_state_dict[new_key] = v

# # 加载预训练权重
# try:
#     model.load_state_dict(new_state_dict, strict=False)
#     print("Pretrained weights loaded successfully")
# except RuntimeError as e:
#     print(f"Could not load pretrained weights: {e}")
#     print("Trying with strict=False...")
#     try:
#         model.load_state_dict(new_state_dict, strict=False)
#         print("Pretrained weights loaded with strict=False")
#     except Exception as e2:
#         print(f"Still failed to load: {e2}")
#         print("Continuing with randomly initialized weights.")

# class ClassificationHead(nn.Module):
#     def __init__(self, in_channels=2048, num_classes=1):
#         super(ClassificationHead, self).__init__()
#         # 全局平均池化将特征图转换为固定大小
#         self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
#         # 展平层
#         self.flatten = nn.Flatten()
#         # 全连接分类层
#         self.fc = nn.Linear(in_channels, num_classes)
#         # 激活函数
#         self.sigmoid = nn.Sigmoid() if num_classes == 1 else nn.Softmax(dim=1)
        
#     def forward(self, x):
#         # x的形状: [batch_size, channels, depth, height, width]
#         x = self.global_pool(x)      # [batch_size, channels, 1, 1, 1]
#         x = self.flatten(x)          # [batch_size, channels]
#         x = self.fc(x)               # [batch_size, num_classes]
#         x = self.sigmoid(x)          # [batch_size, num_classes]
#         return x

# # 替换分割头为分类头
# model.conv_seg = ClassificationHead(in_channels=512, num_classes=1)

# # 如果你想冻结前面的层，只训练分类头：
# for param in model.parameters():
#     param.requires_grad = False
    
# for param in model.conv_seg.parameters():
#     param.requires_grad = True

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# cnn = model.to(device)



summary(cnn,input_size=(1,32,128,128),device=device.type)

def train_val(model, params, verbose=True):

    #retrieve parameters

    epochs = params["epochs"]
    loss_function = params["f_loss"]
    opt = params["optimiser"]
    train_data = params["train"]
    test_data = params["test"]
    lr_scheduler = params["lr_change"]
    weight_path = os.path.join(args.result_dir, params['weight_path'])

    # history of loss values in each epoch
    loss_history = {"train":[], "test": []}


    #deep copy of weigts for best performign model
    best_model_wts = copy.deepcopy(model.state_dict())

    best_loss = float("inf")
    best_auc = 0

    # 创建日志文件
    log_file_path = os.path.join(args.result_dir, "training_log.txt")
    with open(log_file_path, 'w') as f:
        f.write(f"args: {vars(args)}\n")
        f.write("params:\n")
        for key, value in params.items():
            f.write(f"  {key}: {value}\n")
                             

    '''TRAIN MODEL FOR __ EPOCHS '''

    for epoch in range(epochs):

        current_lr = get_lr(opt)
        if(verbose):
            print('Epoch {}/{}, current lr={}'.format(epoch, epochs - 1, current_lr))

        '''TRAIN PROCESS'''

        model.train()
        train_loss, train_metric = loss_epoch(model, loss_function, train_data, opt, num_classes=args.num_classes)
        loss_history["train"].append(train_loss)
        print(f"train_loss: {train_loss:.4f}, train_metric: {train_metric}")

        ''' TEST PROCESS '''

        model.eval()
        with torch.no_grad():

            test_loss, test_metric = loss_epoch(model, loss_function, test_data, None, num_classes=args.num_classes)

            # loss
            # is_best_weights = test_loss < best_loss
            # if(is_best_weights):
            #     best_loss = test_loss
            #     best_model_wts = copy.deepcopy(model.state_dict())
            #     torch.save(model.state_dict(), weight_path)
            #     if (verbose):
            #         print("Copied best model weights")

            # auc
            is_best_weights =  best_auc < test_metric['f1']
            if(is_best_weights):
                best_auc = test_metric['f1']
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), weight_path)
                if (verbose):
                    print("Copied best model weights")

            loss_history["test"].append(test_loss)

            lr_scheduler.step(test_loss)
            if current_lr != get_lr(opt):
                if(verbose):
                    print("Loading best model weights")
                model.load_state_dict(best_model_wts)

            # 记录日志
            with open(log_file_path, 'a') as f:
                f.write(f"epoch:{epoch},train_loss:{train_loss:.6f},test_loss:{test_loss:.6f},auc:{test_metric['auc']:.6f},"
                        f"sensitivity:{test_metric['sensitivity']:.6f},specificity:{test_metric['specificity']:.6f},precision: {test_metric['precision']:.4f},f1: {test_metric['f1']:.4f},"
                        f"current_lr:{current_lr:.8f},is_best_weights:{is_best_weights}\n")
            if(verbose):
                print(f"train loss: {train_loss:.6f}, test loss: {test_loss:.6f},test_metric: {test_metric} ")
                print("-" * 10)

    model.load_state_dict(best_model_wts)

    return model, loss_history

# For multi-class classification, we use CrossEntropyLoss
if args.num_classes > 2:
    class_weights = torch.tensor(args.CrossEntropyLoss_Weight,device=device)
    loss = nn.CrossEntropyLoss(weight=class_weights)
else:
    if args.gene in ['CDH1','GATA3','TTN']:
        loss = nn.BCELoss(weight=torch.tensor([9]).to(device))
        print('loss weight:9')
    else:
        loss = nn.BCELoss(weight=torch.tensor([3]).to(device))
        print('loss weight:3')
# loss = nn.BCELoss(reduction='mean')
optimiser = optim.Adam(cnn.parameters(), lr = args.lr) # 默认没有权重衰减
lr_scheduler = ReduceLROnPlateau(optimiser, mode='min',factor=0.5, patience=100)

params_train={
 "train": train_loader,
 "test": test_loader,
 "epochs": args.epochs,
 "optimiser" :optimiser,
 "lr_change": lr_scheduler,
 "f_loss":loss ,
 "weight_path": args.weight_path,
 "check": False,
}

cnn,loss_hist = train_val(cnn, params_train,verbose=True)
epochs= params_train["epochs"]

loss_curve_path = os.path.join(args.result_dir, "loss_curve.png")
# 绘制训练和测试损失曲线
sns.lineplot(x=[*range(1,epochs+1)], y=loss_hist["train"], label='Training Loss')
sns.lineplot(x=[*range(1,epochs+1)], y=loss_hist["test"], label='Testing Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Testing Loss Curves')
plt.legend()
plt.savefig(loss_curve_path)
plt.clf()