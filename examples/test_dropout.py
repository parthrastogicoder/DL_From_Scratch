import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dropout import Dropout

def test_dropout():
    print("Testing Dropout...")
    p = 0.5
    layer = Dropout(p=p)
    x = torch.ones(1000, 1000)
    
    # Training mode
    layer.train()
    y = layer(x)
    
    # Check that approx p fraction is zero
    zero_fraction = (y == 0).float().mean()
    print(f"Zero fraction: {zero_fraction}")
    assert torch.abs(zero_fraction - p) < 0.05
    
    # Check expected value is maintained (approx 1)
    mean_val = y.mean()
    print(f"Mean value: {mean_val}")
    assert torch.abs(mean_val - 1.0) < 0.05
    
    # Eval mode
    layer.eval()
    y = layer(x)
    assert torch.all(y == x)
    print("Dropout Passed!")

if __name__ == "__main__":
    test_dropout()
