import torch
import torch.nn as nn
from .layer import Layer

class Dropout(Layer):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.training:
            # Create a mask with probability (1 - p) of being 1
            mask = (torch.rand_like(x) > self.p).float()
            # Scale by 1 / (1 - p) to maintain expected value
            return x * mask / (1.0 - self.p)
        else:
            return x
