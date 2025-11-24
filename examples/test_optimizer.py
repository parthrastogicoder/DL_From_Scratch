import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.optimizer import SGD, Adam

def test_sgd():
    print("Testing SGD...")
    # Simple optimization: min x^2
    x = torch.tensor([10.0], requires_grad=True)
    optimizer = SGD([x], lr=0.1)
    
    for _ in range(10):
        optimizer.zero_grad()
        loss = x ** 2
        loss.backward()
        optimizer.step()
    
    # x should be close to 0
    print(f"Final x (SGD): {x.item()}")
    assert torch.abs(x) < 2.0
    print("SGD Passed!")

def test_adam():
    print("Testing Adam...")
    # Simple optimization: min x^2
    x = torch.tensor([10.0], requires_grad=True)
    optimizer = Adam([x], lr=1.0)
    
    for _ in range(50):
        optimizer.zero_grad()
        loss = x ** 2
        loss.backward()
        optimizer.step()
    
    # x should be close to 0
    print(f"Final x (Adam): {x.item()}")
    assert torch.abs(x) < 1.0
    print("Adam Passed!")

if __name__ == "__main__":
    test_sgd()
    test_adam()
