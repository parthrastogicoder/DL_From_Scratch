import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.vision.unet import UNet

def test_unet():
    print("Testing U-Net...")
    x = torch.randn(2, 3, 160, 160)
    model = UNet(in_channels=3, out_channels=1)
    preds = model(x)
    assert preds.shape == (2, 1, 160, 160)
    print("U-Net Passed!")

if __name__ == "__main__":
    test_unet()
