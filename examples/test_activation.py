import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.activation import ReLU, Sigmoid, Tanh, Softmax

def test_relu():
    print("Testing ReLU...")
    layer = ReLU()
    x = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
    y = layer(x)
    assert torch.allclose(y, torch.tensor([0.0, 0.0, 1.0]))
    
    y.sum().backward()
    print(f"ReLU grad: {x.grad}")
    assert torch.allclose(x.grad, torch.tensor([0.0, 0.0, 1.0]))
    # PyTorch ReLU gradient at 0 is 0.
    print("ReLU Passed!")

def test_sigmoid():
    print("Testing Sigmoid...")
    layer = Sigmoid()
    x = torch.tensor([0.0], requires_grad=True)
    y = layer(x)
    assert torch.allclose(y, torch.tensor([0.5]))
    
    y.backward()
    # Sigmoid grad: y * (1 - y) = 0.5 * 0.5 = 0.25
    assert torch.allclose(x.grad, torch.tensor([0.25]))
    print("Sigmoid Passed!")

def test_tanh():
    print("Testing Tanh...")
    layer = Tanh()
    x = torch.tensor([0.0], requires_grad=True)
    y = layer(x)
    assert torch.allclose(y, torch.tensor([0.0]))
    
    y.backward()
    # Tanh grad: 1 - y^2 = 1 - 0 = 1
    assert torch.allclose(x.grad, torch.tensor([1.0]))
    print("Tanh Passed!")

def test_softmax():
    print("Testing Softmax...")
    layer = Softmax(dim=0)
    x = torch.tensor([0.0, 0.0], requires_grad=True)
    y = layer(x)
    assert torch.allclose(y, torch.tensor([0.5, 0.5]))
    
    # Gradient check is complex, just checking forward for now
    print("Softmax Passed!")

if __name__ == "__main__":
    test_relu()
    test_sigmoid()
    test_tanh()
    test_softmax()
