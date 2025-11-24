import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.normalization import BatchNorm1d, BatchNorm2d, LayerNorm

def test_batchnorm1d():
    print("Testing BatchNorm1d...")
    num_features = 10
    layer = BatchNorm1d(num_features)
    x = torch.randn(32, num_features)
    
    # Training mode
    layer.train()
    y = layer(x)
    
    # Output should have mean 0 and var 1 (approx)
    assert torch.allclose(y.mean(dim=0), torch.zeros(num_features), atol=1e-5)
    assert torch.allclose(y.var(dim=0, unbiased=False), torch.ones(num_features), atol=1e-5)
    
    # Eval mode
    layer.eval()
    y = layer(x)
    # Just checking it runs and returns same shape
    assert y.shape == x.shape
    print("BatchNorm1d Passed!")

def test_batchnorm2d():
    print("Testing BatchNorm2d...")
    num_features = 3
    layer = BatchNorm2d(num_features)
    x = torch.randn(32, num_features, 16, 16)
    
    layer.train()
    y = layer(x)
    
    # Check stats across N, H, W
    mean = y.mean(dim=(0, 2, 3))
    var = y.var(dim=(0, 2, 3), unbiased=False)
    
    assert torch.allclose(mean, torch.zeros(num_features), atol=1e-5)
    assert torch.allclose(var, torch.ones(num_features), atol=1e-5)
    print("BatchNorm2d Passed!")

def test_layernorm():
    print("Testing LayerNorm...")
    normalized_shape = 10
    layer = LayerNorm(normalized_shape)
    x = torch.randn(32, 10)
    
    y = layer(x)
    
    # Check stats across last dim
    mean = y.mean(dim=-1)
    var = y.var(dim=-1, unbiased=False)
    
    assert torch.allclose(mean, torch.zeros(32), atol=1e-5)
    print(f"LayerNorm var mean: {var.mean().item()}")
    print(f"LayerNorm var: {var}")
    assert torch.allclose(var, torch.ones(32), atol=1e-3)
    print("LayerNorm Passed!")

if __name__ == "__main__":
    test_batchnorm1d()
    test_batchnorm2d()
    test_layernorm()
