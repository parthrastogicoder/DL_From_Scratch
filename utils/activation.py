import torch
import torch.nn as nn
from .layer import Layer

class ReLU(Layer):
    def forward(self, x):
        return torch.relu(x)

class Sigmoid(Layer):
    def forward(self, x):
        return 1 / (1 + torch.exp(-x))

class Tanh(Layer):
    def forward(self, x):
        return (torch.exp(x) - torch.exp(-x)) / (torch.exp(x) + torch.exp(-x))

class Softmax(Layer):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        e_x = torch.exp(x - torch.max(x, dim=self.dim, keepdim=True)[0])
        return e_x / torch.sum(e_x, dim=self.dim, keepdim=True)

class LeakyReLU(Layer):
    def __init__(self, negative_slope=0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x):
        return torch.nn.functional.leaky_relu(x, self.negative_slope)

class GELU(Layer):
    def forward(self, x):
        return torch.nn.functional.gelu(x)
