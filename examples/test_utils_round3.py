import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.transforms import RandomHorizontalFlip, RandomCrop, Normalize, Compose
from utils.init import xavier_uniform, kaiming_normal

def test_transforms():
    print("Testing Transforms...")
    img = torch.randn(3, 32, 32)
    
    # Flip
    flip = RandomHorizontalFlip(p=1.0)
    flipped = flip(img)
    assert flipped.shape == img.shape
    # Check if flipped correctly (simple check on first row)
    assert torch.allclose(flipped[0, 0, :], img[0, 0, :].flip(0))
    
    # Crop
    crop = RandomCrop(28, padding=4)
    cropped = crop(img)
    assert cropped.shape == (3, 28, 28)
    
    # Normalize
    norm = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    normalized = norm(img)
    assert normalized.shape == img.shape
    
    print("Transforms Passed!")

def test_init():
    print("Testing Initialization...")
    w = torch.empty(100, 100)
    
    # Xavier
    xavier_uniform(w)
    assert w.mean().abs() < 0.1
    assert w.std() > 0
    
    # Kaiming
    kaiming_normal(w)
    assert w.mean().abs() < 0.1
    assert w.std() > 0
    
    print("Initialization Passed!")

if __name__ == "__main__":
    test_transforms()
    test_init()
