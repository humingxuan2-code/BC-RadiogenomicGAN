import torch
from torch import nn




'''
CNN MODEL 

'''
class CNN3D(nn.Module):
    def __init__(self, num_classes=2):
        super(CNN3D, self).__init__()
        self.num_classes = num_classes

        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 16 * 4 * 16, 128)
        # For binary classification, we keep 1 output with sigmoid
        # For multi-class, we use num_classes with softmax
        self.fc2 = nn.Linear(128, num_classes if num_classes > 2 else 1)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 64 * 16 * 4 * 16)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        # For binary classification, apply sigmoid
        # For multi-class, we apply softmax in the loss function
        if self.num_classes <= 2:
            x = torch.sigmoid(x)
        return x