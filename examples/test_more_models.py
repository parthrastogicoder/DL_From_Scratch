import torch
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.vision.mobilenet import MobileNet
from models.generative.cgan import cGAN

def test_mobilenet():
    print("Testing MobileNet...")
    x = torch.randn(2, 3, 224, 224)
    model = MobileNet(num_classes=10)
    preds = model(x)
    assert preds.shape == (2, 10)
    print("MobileNet Passed!")

def test_cgan():
    print("Testing cGAN...")
    latent_dim = 100
    num_classes = 10
    img_shape = (1, 28, 28)
    batch_size = 2
    
    model = cGAN(latent_dim, num_classes, img_shape)
    
    # Test Generator
    z = torch.randn(batch_size, latent_dim)
    labels = torch.randint(0, num_classes, (batch_size,))
    gen_imgs = model.generator(z, labels)
    assert gen_imgs.shape == (batch_size, *img_shape)
    
    # Test Discriminator
    validity = model.discriminator(gen_imgs, labels)
    assert validity.shape == (batch_size, 1)
    
    print("cGAN Passed!")

if __name__ == "__main__":
    test_mobilenet()
    test_cgan()
