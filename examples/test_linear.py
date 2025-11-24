import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.linear import Linear

def test_linear_forward():
    print("Testing Linear Forward...")
    input_dim = 10
    output_dim = 5
    batch_size = 32
    
    layer = Linear(input_dim, output_dim)
    x = torch.randn(batch_size, input_dim)
    
    y = layer(x)
    
    assert y.shape == (batch_size, output_dim)
    print("Linear Forward Passed!")

def test_linear_backward():
    print("Testing Linear Backward...")
    input_dim = 10
    output_dim = 5
    batch_size = 32
    
    layer = Linear(input_dim, output_dim)
    x = torch.randn(batch_size, input_dim, requires_grad=True)
    
    # Forward
    y = layer(x)
    
    # Backward
    grad = torch.randn(batch_size, output_dim)
    y.backward(grad)
    
    assert x.grad.shape == (batch_size, input_dim)
    assert layer.weight.grad.shape == (input_dim, output_dim)
    assert layer.bias.grad.shape == (output_dim,)
    print("Linear Backward Passed!")

if __name__ == "__main__":
    test_linear_forward()
    test_linear_backward()
