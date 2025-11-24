import torch
import torch.nn as nn
from .layer import Layer

class MSELoss(Layer):
    def forward(self, pred, target):
        return torch.mean((pred - target) ** 2)

class CrossEntropyLoss(Layer):
    def forward(self, pred, target):
        # Assumes pred is raw logits, target is class indices
        # Using torch.nn.functional.cross_entropy for numerical stability
        return torch.nn.functional.cross_entropy(pred, target)

class BCELoss(Layer):
    def forward(self, pred, target):
        # Assumes pred is probability (after sigmoid), target is 0/1
        return torch.nn.functional.binary_cross_entropy(pred, target)

class L1Loss(Layer):
    def forward(self, pred, target):
        return torch.nn.functional.l1_loss(pred, target)

class NLLLoss(Layer):
    def forward(self, pred, target):
        # Assumes pred is log-probabilities
        return torch.nn.functional.nll_loss(pred, target)
