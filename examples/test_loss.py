import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.loss import MSELoss, CrossEntropyLoss, BCELoss

def test_mse():
    print("Testing MSELoss...")
    loss_fn = MSELoss()
    pred = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    target = torch.tensor([1.0, 2.0, 3.0])
    loss = loss_fn(pred, target)
    assert torch.allclose(loss, torch.tensor(0.0))
    
    pred = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
    target = torch.tensor([1.0, 1.0, 1.0])
    loss = loss_fn(pred, target)
    assert torch.allclose(loss, torch.tensor(1.0))
    print("MSELoss Passed!")

def test_cross_entropy():
    print("Testing CrossEntropyLoss...")
    loss_fn = CrossEntropyLoss()
    # 2 samples, 3 classes
    pred = torch.tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], requires_grad=True)
    target = torch.tensor([0, 1])
    loss = loss_fn(pred, target)
    # Loss should be close to 0
    assert loss.item() < 0.01
    print("CrossEntropyLoss Passed!")

def test_bce():
    print("Testing BCELoss...")
    loss_fn = BCELoss()
    pred = torch.tensor([0.9, 0.1], requires_grad=True)
    target = torch.tensor([1.0, 0.0])
    loss = loss_fn(pred, target)
    # -log(0.9) approx 0.105
    assert loss.item() < 0.2
    print("BCELoss Passed!")

if __name__ == "__main__":
    test_mse()
    test_cross_entropy()
    test_bce()
