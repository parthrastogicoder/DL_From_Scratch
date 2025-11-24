import numpy as np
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
    x = np.random.randn(batch_size, input_dim)
    
    y = layer.forward(x)
    
    assert y.shape == (batch_size, output_dim)
    print("Linear Forward Passed!")

def test_linear_backward():
    print("Testing Linear Backward...")
    input_dim = 10
    output_dim = 5
    batch_size = 32
    
    layer = Linear(input_dim, output_dim)
    x = np.random.randn(batch_size, input_dim)
    
    # Forward
    y = layer.forward(x)
    
    # Backward
    grad = np.random.randn(batch_size, output_dim)
    dx = layer.backward(grad)
    
    assert dx.shape == (batch_size, input_dim)
    assert layer.grads["W"].shape == (input_dim, output_dim)
    assert layer.grads["b"].shape == (output_dim,)
    print("Linear Backward Passed!")

if __name__ == "__main__":
    test_linear_forward()
    test_linear_backward()
