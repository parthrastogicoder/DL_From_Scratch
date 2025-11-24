import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.activation import ReLU, Softmax
from utils.normalization import BatchNorm2d
from models.base import BaseModel

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = BatchNorm2d(out_channels)
        self.relu = ReLU()
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x

class CNN(BaseModel):
    def __init__(self, in_channels, num_classes, hidden_channels=[32, 64]):
        super().__init__()
        self.layers = nn.ModuleList()
        
        curr_channels = in_channels
        for channels in hidden_channels:
            self.layers.append(ConvBlock(curr_channels, channels))
            curr_channels = channels
            
        self.flatten = nn.Flatten()
        # Assuming input 28x28 (MNIST), after 2 pools -> 7x7
        # This is hardcoded for 28x28 input for now, or we can make it dynamic
        # For simplicity, let's assume 28x28 input and 2 layers -> 7x7
        final_dim = curr_channels * 7 * 7 
        self.fc = nn.Linear(final_dim, num_classes)
        self.softmax = Softmax()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.flatten(x)
        x = self.fc(x)
        return self.softmax(x)
