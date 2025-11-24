import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn import CNN

def test_cnn():
    print("Testing CNN...")
    in_channels = 1
    num_classes = 10
    batch_size = 4
    
    # Input: (Batch, Channels, Height, Width) -> (4, 1, 28, 28)
    x = torch.randn(batch_size, in_channels, 28, 28)
    
    model = CNN(in_channels, num_classes)
    y = model(x)
    
    assert y.shape == (batch_size, num_classes)
    assert torch.allclose(y.sum(dim=1), torch.ones(batch_size))
    print("CNN Passed!")

if __name__ == "__main__":
    test_cnn()
