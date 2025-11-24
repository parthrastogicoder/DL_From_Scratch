import torch
import torch.nn as nn
import math
from .layer import Layer

class Linear(Layer):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # Initialize parameters
        self.weight = nn.Parameter(torch.Tensor(input_dim, output_dim))
        self.bias = nn.Parameter(torch.Tensor(output_dim))
        self.reset_parameters()

    def reset_parameters(self):
        # Kaiming / He initialization
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # Manual implementation of linear transformation: y = xA^T + b
        # But here weight is (input_dim, output_dim) so y = x @ W + b
        return x @ self.weight + self.bias
