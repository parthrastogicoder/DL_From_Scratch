import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.resnet import ResNet18

def test_resnet():
    print("Testing ResNet18...")
    num_classes = 10
    batch_size = 2
    
    # Input: (Batch, Channels, Height, Width) -> (2, 3, 32, 32) (CIFAR-10 style)
    x = torch.randn(batch_size, 3, 32, 32)
    
    model = ResNet18(num_classes)
    y = model(x)
    
    assert y.shape == (batch_size, num_classes)
    print("ResNet18 Passed!")

if __name__ == "__main__":
    test_resnet()
