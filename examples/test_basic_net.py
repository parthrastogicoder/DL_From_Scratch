import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.basic_net import BasicNet

def test_basic_net():
    print("Testing BasicNet...")
    input_dim = 10
    hidden_dims = [32, 16]
    output_dim = 2
    batch_size = 5
    
    model = BasicNet(input_dim, hidden_dims, output_dim, activation='relu', output_activation='softmax')
    
    x = torch.randn(batch_size, input_dim)
    y = model(x)
    
    assert y.shape == (batch_size, output_dim)
    # Check softmax sum to 1
    assert torch.allclose(y.sum(dim=1), torch.ones(batch_size))
    print("BasicNet Passed!")

if __name__ == "__main__":
    test_basic_net()
