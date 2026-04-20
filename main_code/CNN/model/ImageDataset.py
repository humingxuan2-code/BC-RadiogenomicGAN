'''
load in data -> non stratified 
'''
import torch
import matplotlib.pyplot as plt

import os
from collections import OrderedDict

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

class ImageDataset(Dataset):
    def __init__(self, data, transform=None, img_dir = None, has_label=True, gene = None, mapping=None):
        self.data = data
        self.transform = transform
        self.img_dir=img_dir
        self.has_label = has_label
        self.gene = gene
        self.mapping = mapping
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename = os.path.join(self.img_dir, self.data.iloc[idx]['ID']) + '.npy'
        label = self.data.iloc[idx][self.gene]
        if self.mapping:
            label = self.mapping[label]
        image = np.load(filename)
        # print(f'image.shape: {image.shape}')
        # image = scipy.ndimage.zoom(image, (32/image.shape[0], 128/image.shape[1], 128/image.shape[2]), order=1)
        # image = torch.from_numpy(image)
        # print(image.shape)
        if self.transform:
            image = self.transform(image)
        # print(image.shape)
        # print(image.shape)
        image = image.unsqueeze(0)
        label = torch.tensor(label)
        return image, label

# transform = Compose([Normalize(mean=[0.5], std=[0.5])])
transform = Compose([ToTensor(), Normalize(mean=[0.5], std=[0.5])])