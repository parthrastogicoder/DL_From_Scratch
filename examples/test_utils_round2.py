import torch
import torch.optim as optim
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.scheduler import StepLR, CosineAnnealingLR
from utils.metrics import accuracy, precision_recall_f1

def test_schedulers():
    print("Testing Schedulers...")
    model = torch.nn.Linear(10, 1)
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    
    # StepLR
    scheduler = StepLR(optimizer, step_size=2, gamma=0.1)
    lrs = []
    for _ in range(5):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]['lr'])
    
    # Expected: 0.1, 0.1, 0.01, 0.01, 0.001
    # Note: My implementation steps at the beginning of loop usually or end.
    # Let's check logic: init calls step() -> epoch 0.
    # user calls step() -> epoch 1.
    # if epoch % step_size == 0: lr * gamma.
    # epoch 0: 0.1
    # epoch 1: 0.1
    # epoch 2: 0.01
    # epoch 3: 0.01
    # epoch 4: 0.001
    print(f"StepLR LRs: {lrs}")
    assert abs(lrs[2] - 0.01) < 1e-6
    
    # Cosine
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    scheduler = CosineAnnealingLR(optimizer, T_max=10)
    scheduler.step()
    print(f"Cosine LR: {optimizer.param_groups[0]['lr']}")
    print("Schedulers Passed!")

def test_metrics():
    print("Testing Metrics...")
    # Multi-class
    pred = torch.tensor([[2.0, 0.5, 0.1], [0.1, 2.0, 0.5], [0.1, 0.5, 2.0]])
    target = torch.tensor([0, 1, 2])
    
    acc = accuracy(pred, target)
    assert acc == 1.0
    
    p, r, f1 = precision_recall_f1(pred, target)
    assert p == 1.0 and r == 1.0 and f1 == 1.0
    
    # Binary
    pred = torch.tensor([0.1, 0.9, 0.8])
    target = torch.tensor([0, 1, 0])
    # Preds: 0, 1, 1. Target: 0, 1, 0.
    # Correct: 0, 1. Incorrect: 1 (pred 1, target 0).
    # Acc: 2/3
    acc = accuracy(pred, target)
    assert abs(acc - 2/3) < 1e-6
    
    print("Metrics Passed!")

if __name__ == "__main__":
    test_schedulers()
    test_metrics()
