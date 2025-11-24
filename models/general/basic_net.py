import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.linear import Linear
from utils.activation import ReLU, Sigmoid, Softmax
from models.base import BaseModel

class BasicNet(BaseModel):
    def __init__(self, input_dim, hidden_dims, output_dim, activation='relu', output_activation=None):
        super().__init__()
        self.layers = nn.ModuleList()
        
        # Input layer
        prev_dim = input_dim
        
        # Hidden layers
        for dim in hidden_dims:
            self.layers.append(Linear(prev_dim, dim))
            if activation == 'relu':
                self.layers.append(ReLU())
            elif activation == 'sigmoid':
                self.layers.append(Sigmoid())
            prev_dim = dim
            
        # Output layer
        self.layers.append(Linear(prev_dim, output_dim))
        
        if output_activation == 'softmax':
            self.layers.append(Softmax())
        elif output_activation == 'sigmoid':
            self.layers.append(Sigmoid())

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
