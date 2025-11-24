import torch.nn as nn
from .trainer import Trainer

class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()

    def fit(self, train_loader, val_loader=None, epochs=10, optimizer=None, criterion=None, device=None):
        trainer = Trainer(self, optimizer, criterion, device)
        return trainer.fit(train_loader, val_loader, epochs)
